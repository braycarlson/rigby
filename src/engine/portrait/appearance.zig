const std = @import("std");

const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const Extractor = @import("extractor.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const Space = Carver.Space;
const assert = std.debug.assert;

const Appearance = @This();

layers: Layers,
layout: Layout,

const Block = struct {
    first: Parameters,
    norm: Binder.Affine,
    second: Parameters,
};

const Layers = struct {
    blocks: [block_count]Block,
    downs: [2]Parameters,
    first: Parameters,
    second: Parameters,
};

const Layout = struct {
    activated: Space,
    downs: [2]Region,
    features: [2]Space,
    first: Region,
    hidden: Space,
    input: Region,
    pooled: [2]Region,
};

const Spaces = struct {
    activated: *const Space,
    hidden: *const Space,
    source: *const Space,
    target: *const Space,
};

pub const VolumeSpecification = struct {
    kernel: u32,
    output: *const Space,
    parameters: Parameters,
    residual: ?*const Space,
    sources: []const *const Space,
};

pub const block_count: u32 = 6;
pub const channels: u32 = 32;
pub const depth: u32 = 16;
const name_bytes_max: u32 = 96;

pub fn bind(appearance: *Appearance, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(channels * depth == 512);

    const layers = &appearance.layers;
    var buffer: [name_bytes_max]u8 = undefined;

    layers.first = try binder.planar("first.conv", &.{
        .activation = .relu,
        .bias = true,
        .inputs = 3,
        .kernel = 3,
        .norm = "first.norm",
        .outputs = 64,
        .outputs_padded = 64,
    });

    for (&layers.downs, 0..) |*down, index| {
        const inputs = @as(u32, 64) << @intCast(index);
        var norm_buffer: [name_bytes_max]u8 = undefined;

        down.* = try binder.planar(Binder.print(&buffer, "down_blocks.{d}.conv", .{index}), &.{
            .activation = .relu,
            .bias = true,
            .inputs = inputs,
            .kernel = 3,
            .norm = Binder.print(&norm_buffer, "down_blocks.{d}.norm", .{index}),
            .outputs = 2 * inputs,
            .outputs_padded = 2 * inputs,
        });
    }

    layers.second = try binder.planar("second", &.{
        .activation = .identity,
        .bias = true,
        .inputs = 256,
        .kernel = 1,
        .outputs = 512,
        .outputs_padded = 512,
        .output_map = .{ .channels = channels, .depth = depth, .sources = channels },
    });

    for (&layers.blocks, 0..) |*block, index| {
        block.* = try block_bind(binder, @intCast(index));
    }
}

fn block_bind(binder: *Binder, index: u32) Binder.Error!Block {
    assert(index < block_count);
    assert(channels > 0);

    var buffer: [name_bytes_max]u8 = undefined;
    var norm_buffer: [name_bytes_max]u8 = undefined;
    const name_norm = Binder.print(&buffer, "resblocks_3d.3dr{d}.norm1", .{index});
    const norm = try binder.affine(name_norm, channels);
    const name_conv = Binder.print(&buffer, "resblocks_3d.3dr{d}.conv1", .{index});

    const first = try binder.volumetric(name_conv, &.{
        .activation = .relu,
        .kernel = 3,
        .norm = Binder.print(&norm_buffer, "resblocks_3d.3dr{d}.norm2", .{index}),
        .outputs = channels,
        .outputs_padded = channels,
        .segment_count = 1,
        .segments = .{ channels, 0 },
        .sources = .{ channels, 0 },
    });

    const name_second = Binder.print(&buffer, "resblocks_3d.3dr{d}.conv2", .{index});

    const second = try binder.volumetric(name_second, &.{
        .activation = .identity,
        .kernel = 3,
        .norm = null,
        .outputs = channels,
        .outputs_padded = channels,
        .segment_count = 1,
        .segments = .{ channels, 0 },
        .sources = .{ channels, 0 },
    });

    return .{ .first = first, .norm = norm, .second = second };
}

pub fn layout_take(appearance: *Appearance, carver: *Carver, input: Region) void {
    assert(input.channels == 3);
    assert(input.height % 4 == 0);

    const layout = &appearance.layout;
    const side = input.height;

    layout.input = input;
    layout.first = carver.take(.{ .channels = 64, .side = side });
    layout.downs[0] = carver.take(.{ .channels = 128, .side = side });
    layout.pooled[0] = carver.take(.{ .channels = 128, .side = @divExact(side, 2) });
    layout.downs[1] = carver.take(.{ .channels = 256, .side = @divExact(side, 2) });

    const feature_side = @divExact(side, 4);

    layout.pooled[1] = carver.take(.{ .channels = 256, .side = feature_side });

    const box: Carver.Box = .{
        .channels = channels,
        .depth = depth,
        .pad = 1,
        .side = feature_side,
    };

    layout.features = .{ carver.volume(box), carver.volume(box) };
    layout.activated = carver.volume(box);
    layout.hidden = carver.volume(box);
}

pub fn features(appearance: *const Appearance) *const Space {
    assert(appearance.layout.features[0].channels == channels);
    assert(block_count % 2 == 0);

    return &appearance.layout.features[0];
}

pub fn emit(appearance: *const Appearance, operations: *program.Program) void {
    assert(appearance.layout.input.channels == 3);
    assert(operations.count < program.operations_max);

    const layers = &appearance.layers;
    const layout = &appearance.layout;

    operations.append(dense_of(.{
        .input = layout.input,

        .output = layout.first,

        .parameters = layers.first,
    }));

    var input = layout.first;

    for (0..2) |index| {
        operations.append(dense_of(.{
            .input = input,
            .output = layout.downs[index],
            .parameters = layers.downs[index],
        }));

        operations.append(.{ .pool = .{
            .base = undefined,
            .input = layout.downs[index],
            .output = layout.pooled[index],
        } });

        input = layout.pooled[index];
    }

    const features_first = layout.features[0].interior();

    operations.append(Extractor.pointwise_of(.{
        .input = input,

        .output = features_first,

        .parameters = layers.second,
    }));

    for (&layers.blocks, 0..) |*block, index| {
        const source = &layout.features[index % 2];
        const target = &layout.features[(index + 1) % 2];

        block_emit(operations, block, &.{
            .activated = &layout.activated,
            .hidden = &layout.hidden,
            .source = source,
            .target = target,
        });
    }
}

pub fn dense_of(projection: Carver.Projection) program.Operation {
    assert(projection.input.same_plane(projection.output.plane()));
    const channels_product = projection.input.channels * projection.output.channels;

    assert(projection.parameters.weights_count == channels_product * 9);

    var segments: [program.dense_segments_max]program.Segment = undefined;

    segments[0] = .{ .region = projection.input, .upsampled = 0 };

    return .{ .dense = .{
        .base = undefined,
        .output = projection.output,
        .parameters = projection.parameters,
        .segment_count = 1,
        .segments = segments,
    } };
}

fn block_emit(operations: *program.Program, block: *const Block, spaces: *const Spaces) void {
    assert(spaces.source.channels == channels);
    assert(spaces.target.channels == channels);

    operations.append(.{ .channel_affine = .{
        .activation = @backingInt(@import("../cpu.zig").Activation.relu),
        .base = undefined,
        .channels = channels,
        .input = spaces.source.interior(),
        .output = spaces.activated.interior(),
        .scale = block.norm.scale,
        .shift = block.norm.shift,
    } });

    operations.append(volume_of(&.{
        .kernel = 3,
        .output = spaces.hidden,
        .parameters = block.first,
        .residual = null,
        .sources = &.{spaces.activated},
    }));

    operations.append(volume_of(&.{
        .kernel = 3,
        .output = spaces.target,
        .parameters = block.second,
        .residual = spaces.source,
        .sources = &.{spaces.hidden},
    }));
}

pub fn volume_of(specification: *const VolumeSpecification) program.Operation {
    assert(specification.sources.len > 0);
    assert(specification.sources.len <= program.volume_segments_max);

    var segments: [program.volume_segments_max]program.VolumeSegment = undefined;

    for (specification.sources, 0..) |source, index| {
        assert(source.depth == specification.output.depth);

        segments[index] = source.window(specification.kernel);
    }

    const output = specification.output.first();

    return .{ .volume = .{
        .base = undefined,
        .depth = specification.output.depth,
        .kernel = specification.kernel,
        .output = output,
        .output_step = specification.output.step(),
        .parameters = specification.parameters,
        .residual = if (specification.residual) |residual| residual.first() else output,
        .residual_present = @intFromBool(specification.residual != null),
        .segment_count = @intCast(specification.sources.len),
        .segments = segments,
    } };
}
