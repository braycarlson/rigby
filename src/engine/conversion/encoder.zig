const std = @import("std");

const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const links = @import("links.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Encoder = @This();

blocks: [blocks_count]Block,
first: Parameters,
last: Parameters,
layout: Layout,
snake: u32,

pub const Unit = struct {
    mix: Parameters,
    mix_snake: u32,
    spread: Parameters,
    spread_snake: u32,
};

const Block = struct {
    down: Parameters,
    layout: BlockLayout,
    snake: u32,
    units: [units_count]Unit,
};

const BlockLayout = struct {
    first: Region,
    input: Region,
    output: Region,
    second: Region,
    spread: Region,
};

pub const Layout = struct {
    first: Region,
    input: Region,
    output: Region,
};

const Stage = struct {
    stride: u32,
    width: u32,
};

pub const Residing = struct {
    flow: links.Flow,
    scratch: Region,
    spread: Region,
};

pub const channels: u32 = 1024;
pub const dilations = [units_count]u32{ 1, 3, 9 };
pub const frames: u32 = 120;
pub const kernel: u32 = 7;
pub const samples: u32 = 38_400;
pub const unfolded_size: u32 = kernel * stages[0].width * samples;
pub const units_count: u32 = 3;
const blocks_count: u32 = stages.len;
const kernel_last: u32 = 3;
const name_root = "acoustic_encoder.block";
const width_first: u32 = 64;

const stages = [_]Stage{
    .{ .stride = 2, .width = 64 },
    .{ .stride = 4, .width = 128 },
    .{ .stride = 5, .width = 256 },
    .{ .stride = 8, .width = 512 },
};

comptime {
    var length = samples;

    for (stages) |stage| length = @divExact(length, stage.stride);

    assert(length == frames);
    assert(2 * stages[stages.len - 1].width == channels);
}

pub fn bind(encoder: *Encoder, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(encoder.blocks.len == stages.len);

    var buffer: [Binder.name_bytes_max]u8 = undefined;

    encoder.first = try binder.normed(name_root ++ ".0", .{
        .activation = .identity,
        .inputs = 1,
        .kernel = kernel,
        .outputs = width_first,
        .outputs_padded = width_first,
    });

    for (&encoder.blocks, stages, 1..) |*block, stage, index| {
        const root = Binder.print(&buffer, name_root ++ ".{d}.block", .{index});

        try block_bind(binder, block, root, stage);
    }

    encoder.snake = try snake_bind(binder, name_root ++ ".5.alpha", channels);

    encoder.last = try binder.normed(name_root ++ ".6", .{
        .activation = .identity,
        .inputs = channels,
        .kernel = kernel_last,
        .outputs = channels,
        .outputs_padded = channels,
    });
}

fn block_bind(binder: *Binder, block: *Block, root: []const u8, stage: Stage) Binder.Error!void {
    assert(root.len > 0);
    assert(stage.stride > 1);

    var buffer: [Binder.name_bytes_max]u8 = undefined;

    for (&block.units, 0..) |*unit, index| {
        const name = Binder.print(&buffer, "{s}.{d}.block", .{ root, index });

        unit.* = try unit_bind(binder, name, stage.width);
    }

    const snake = Binder.print(&buffer, "{s}.3.alpha", .{root});

    block.snake = try snake_bind(binder, snake, stage.width);

    const down = Binder.print(&buffer, "{s}.4", .{root});

    block.down = try binder.normed(down, .{
        .activation = .identity,
        .inputs = stage.width,
        .kernel = 2 * stage.stride,
        .outputs = 2 * stage.width,
        .outputs_padded = 2 * stage.width,
    });
}

pub fn unit_bind(binder: *Binder, root: []const u8, width: u32) Binder.Error!Unit {
    assert(root.len > 0);
    assert(width % 4 == 0);

    var buffer: [Binder.name_bytes_max]u8 = undefined;
    var unit: Unit = undefined;

    const spread_snake = Binder.print(&buffer, "{s}.0.alpha", .{root});

    unit.spread_snake = try snake_bind(binder, spread_snake, width);

    unit.spread = try binder.normed(Binder.print(&buffer, "{s}.1", .{root}), .{
        .activation = .identity,
        .inputs = width,
        .kernel = kernel,
        .outputs = width,
        .outputs_padded = width,
    });

    unit.mix_snake = try snake_bind(binder, Binder.print(&buffer, "{s}.2.alpha", .{root}), width);

    unit.mix = try binder.normed(Binder.print(&buffer, "{s}.3", .{root}), .{
        .activation = .identity,
        .inputs = width,
        .kernel = 1,
        .outputs = width,
        .outputs_padded = width,
    });

    return unit;
}

pub fn snake_bind(binder: *Binder, name: []const u8, width: u32) Binder.Error!u32 {
    assert(name.len > 0);
    assert(width > 0);

    const first = binder.reserve(2 * width);

    assert(first + 2 * width == binder.offset);

    const values = binder.slot(.{ .count = 2 * width, .first = first }) orelse return first;
    const alphas = values[0..width];
    const inverses = values[width..][0..width];

    try binder.read(name, &.{ 1, width, 1 }, alphas);

    for (alphas, inverses) |alpha, *inverse| {
        const shifted: f32 = alpha + @as(f32, 1e-9);

        if (shifted == 0) return error.ModelMismatch;

        inverse.* = 1.0 / shifted;
    }

    return first;
}

pub fn layout_take(encoder: *Encoder, carver: *Carver, input: Region) void {
    assert(input.channels == 1);
    assert(input.width == samples);

    var current = carver.take(.{ .channels = width_first, .width = samples });
    var length = samples;

    encoder.layout = .{ .first = current, .input = input, .output = undefined };

    for (&encoder.blocks, stages) |*block, stage| {
        const stream: Carver.Sequence = .{ .channels = stage.width, .width = length };

        length = @divExact(length, stage.stride);

        block.layout = .{
            .first = carver.take(stream),
            .input = current,
            .output = carver.take(.{ .channels = 2 * stage.width, .width = length }),
            .second = carver.take(stream),
            .spread = carver.take(stream),
        };

        current = block.layout.output;
    }

    encoder.layout.output = carver.take(.{ .channels = channels, .width = frames });
}

pub fn emit(encoder: *const Encoder, operations: *program.Program, scratch: Region) void {
    assert(scratch.size() >= unfolded_size);
    assert(encoder.layout.input.width == samples);

    const layout = &encoder.layout;
    const first = Carver.view(scratch, .{ .channels = kernel, .width = samples });

    operations.append(links.unfold_of(&.{
        .flow = .{ .input = layout.input, .output = first },
        .kernel = kernel,
        .origin = -@as(i32, @divExact(kernel - 1, 2)),
    }));

    operations.append(links.pointwise_of(.{
        .input = first,
        .output = layout.first,
        .parameters = encoder.first,
    }));

    for (&encoder.blocks, stages) |*block, stage| block_emit(operations, block, stage, scratch);

    const last = Carver.view(scratch, .{ .channels = kernel_last * channels, .width = frames });

    operations.append(links.unfold_of(&.{
        .flow = .{ .input = encoder.blocks[blocks_count - 1].layout.output, .output = last },
        .kernel = kernel_last,
        .origin = -1,
        .snake = encoder.snake,
    }));

    operations.append(links.pointwise_of(.{
        .input = last,
        .output = layout.output,
        .parameters = encoder.last,
    }));
}

fn block_emit(
    operations: *program.Program,
    block: *const Block,
    stage: Stage,
    scratch: Region,
) void {
    assert(block.layout.input.channels == stage.width);
    assert(scratch.size() >= unfolded_size);

    const layout = &block.layout;
    const targets = [units_count]Region{ layout.first, layout.second, layout.first };
    var current = layout.input;

    for (&block.units, dilations, targets) |*unit, dilation, target| {
        const residing: Residing = .{
            .flow = .{ .input = current, .output = target },
            .scratch = scratch,
            .spread = layout.spread,
        };

        unit_emit(operations, unit, residing, dilation);
        current = target;
    }

    const padding: i32 = @intCast(@divFloor(stage.stride + 1, 2));
    const columns = layout.output.width;

    const unfolded: Carver.Sequence = .{
        .channels = 2 * stage.stride * stage.width,
        .width = columns,
    };

    const down = Carver.view(scratch, unfolded);

    operations.append(links.unfold_of(&.{
        .flow = .{ .input = current, .output = down },
        .kernel = 2 * stage.stride,
        .origin = -padding,
        .snake = block.snake,
        .stride = stage.stride,
    }));

    operations.append(links.pointwise_of(.{
        .input = down,
        .output = layout.output,
        .parameters = block.down,
    }));
}

pub fn unit_emit(
    operations: *program.Program,
    unit: *const Unit,
    residing: Residing,
    dilation: u32,
) void {
    assert(residing.flow.input.disjoint(residing.flow.output.range()));
    assert(dilation > 0);

    const input = residing.flow.input;
    const width = input.channels;
    const unfolded: Carver.Sequence = .{ .channels = kernel * width, .width = input.width };
    const spread = Carver.view(residing.scratch, unfolded);
    const mixed = Carver.view(residing.scratch, .{ .channels = width, .width = input.width });

    operations.append(links.unfold_of(&.{
        .dilation = dilation,
        .flow = .{ .input = input, .output = spread },
        .kernel = kernel,
        .origin = -@as(i32, @intCast(@divExact(kernel - 1, 2) * dilation)),
        .snake = unit.spread_snake,
    }));

    operations.append(links.pointwise_of(.{
        .input = spread,
        .output = residing.spread,
        .parameters = unit.spread,
    }));

    operations.append(links.unfold_of(&.{
        .flow = .{ .input = residing.spread, .output = mixed },
        .kernel = 1,
        .origin = 0,
        .snake = unit.mix_snake,
    }));

    operations.append(links.residual_of(.{
        .link = .{ .input = mixed, .output = residing.flow.output, .parameters = unit.mix },
        .residual = input,
    }));
}
