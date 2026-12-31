const std = @import("std");

const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const links = @import("links.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Backbone = @This();

blocks: [blocks_max]Block,
count: u32,
embed: Parameters,
final: Binder.Norm,
layout: Layout,
norm: Binder.Norm,
width: u32,

const Block = struct {
    contract: Parameters,
    depthwise: Parameters,
    expand: Parameters,
    norm: Binder.Norm,
};

pub const Shape = struct {
    count: u32,
    gain: f32,
    width: u32,
};

pub const Layout = struct {
    first: Region,
    hidden: Region,
    input: Region,
    normed: Region,
    output: Region,
    second: Region,
    spatial: Region,
};

pub const blocks_max: u32 = 12;
pub const hidden_width: u32 = 2048;
pub const kernel: u32 = 7;
const norm_epsilon: f32 = 1e-6;

pub fn bind(
    backbone: *Backbone,
    binder: *Binder,
    root: []const u8,
    shape: Shape,
) Binder.Error!void {
    assert(root.len > 0);
    assert(shape.count <= blocks_max);

    var buffer: [Binder.name_bytes_max]u8 = undefined;

    backbone.count = shape.count;
    backbone.width = shape.width;

    backbone.embed = try binder.convolution(Binder.print(&buffer, "{s}.embed", .{root}), .{
        .activation = .identity,
        .inputs = shape.width,
        .kernel = kernel,
        .outputs = shape.width,
        .outputs_padded = shape.width,
    });

    binder.weights_scale(backbone.embed, shape.gain);
    backbone.norm = try binder.norm(Binder.print(&buffer, "{s}.norm", .{root}), shape.width);

    for (backbone.blocks[0..shape.count], 0..) |*block, index| {
        const name = Binder.print(&buffer, "{s}.convnext.{d}", .{ root, index });

        block.* = try block_bind(binder, name, shape.width);
    }

    const final = Binder.print(&buffer, "{s}.final_layer_norm", .{root});

    backbone.final = try binder.norm(final, shape.width);
}

fn block_bind(binder: *Binder, root: []const u8, width: u32) Binder.Error!Block {
    assert(root.len > 0);
    assert(width % 4 == 0);

    var buffer: [Binder.name_bytes_max]u8 = undefined;
    var block: Block = undefined;

    const depthwise: Binder.Depthwise = .{ .channels = width, .kernel = kernel };

    const expand: Binder.Linear = .{
        .activation = .gelu,
        .bias = .present,
        .inputs = width,
        .outputs = hidden_width,
        .outputs_padded = hidden_width,
    };

    const contract: Binder.Linear = .{
        .activation = .identity,
        .bias = .present,
        .inputs = hidden_width,
        .outputs = width,
        .outputs_padded = width,
    };

    block.depthwise = try binder.depthwise(Binder.print(&buffer, "{s}.dwconv", .{root}), depthwise);
    block.norm = try binder.norm(Binder.print(&buffer, "{s}.norm", .{root}), width);
    block.expand = try binder.linear(Binder.print(&buffer, "{s}.pwconv1", .{root}), expand);
    block.contract = try binder.linear(Binder.print(&buffer, "{s}.pwconv2", .{root}), contract);

    try binder.rows_scale(block.contract, Binder.print(&buffer, "{s}.gamma", .{root}));

    return block;
}

pub fn layout_take(backbone: *Backbone, carver: *Carver, input: Region) void {
    assert(input.channels == backbone.width);
    assert(input.height == 1);

    const stream: Carver.Sequence = .{ .channels = backbone.width, .width = input.width };

    backbone.layout = .{
        .first = carver.take(stream),
        .hidden = carver.take(.{ .channels = hidden_width, .width = input.width }),
        .input = input,
        .normed = carver.take(stream),
        .output = carver.take(stream),
        .second = carver.take(stream),
        .spatial = carver.take(stream),
    };
}

pub fn unfolded_size(backbone: *const Backbone, frames: u32) u32 {
    assert(backbone.width > 0);
    assert(frames > 0);

    return kernel * backbone.width * frames;
}

pub fn emit(backbone: *const Backbone, operations: *program.Program, scratch: Region) void {
    assert(backbone.count <= blocks_max);
    assert(scratch.size() >= backbone.unfolded_size(backbone.layout.input.width));

    const layout = &backbone.layout;
    const frames = layout.input.width;
    const columns: Carver.Sequence = .{ .channels = kernel * backbone.width, .width = frames };
    const unfolded = Carver.view(scratch, columns);

    operations.append(links.unfold_of(&.{
        .flow = .{ .input = layout.input, .output = unfolded },
        .kernel = kernel,
        .origin = -@as(i32, @divExact(kernel - 1, 2)),
    }));

    operations.append(links.pointwise_of(.{
        .input = unfolded,
        .output = layout.first,
        .parameters = backbone.embed,
    }));

    operations.append(links.norm_of(.{
        .epsilon = norm_epsilon,
        .flow = .{ .input = layout.first, .output = layout.second },
        .norm = backbone.norm,
    }));

    var current = layout.second;
    var spare = layout.first;

    for (backbone.blocks[0..backbone.count]) |*block| {
        backbone.block_emit(operations, block, .{ .input = current, .output = spare });
        std.mem.swap(Region, &current, &spare);
    }

    operations.append(links.norm_of(.{
        .epsilon = norm_epsilon,
        .flow = .{ .input = current, .output = layout.output },
        .norm = backbone.final,
    }));
}

fn block_emit(
    backbone: *const Backbone,
    operations: *program.Program,
    block: *const Block,
    flow: links.Flow,
) void {
    assert(flow.input.disjoint(flow.output.range()));
    assert(flow.input.channels == backbone.width);

    const layout = &backbone.layout;

    operations.append(.{ .depthwise = .{
        .base = undefined,
        .input = flow.input,
        .output = layout.spatial,
        .parameters = block.depthwise,
        .window = .{
            .dilation = 1,
            .groups = backbone.width,
            .kernel = kernel,
            .padding = @divExact(kernel - 1, 2),
            .stride = 1,
        },
    } });

    operations.append(links.norm_of(.{
        .epsilon = norm_epsilon,
        .flow = .{ .input = layout.spatial, .output = layout.normed },
        .norm = block.norm,
    }));

    operations.append(links.pointwise_of(.{
        .input = layout.normed,
        .output = layout.hidden,
        .parameters = block.expand,
    }));

    operations.append(links.residual_of(.{
        .link = .{ .input = layout.hidden, .output = flow.output, .parameters = block.contract },
        .residual = flow.input,
    }));
}
