const std = @import("std");

const Appearance = @import("appearance.zig");
const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const Extractor = @import("extractor.zig");
const motion = @import("../motion.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const Space = Carver.Space;
const assert = std.debug.assert;

const Warping = @This();

layers: Layers,
layout: Layout,

const Layers = struct {
    compress: Parameters,
    decoders: [level_count]Parameters,
    encoders: [level_count]Parameters,
    fourth: Parameters,
    last: Parameters,
    mask: Parameters,
    occlusion: Parameters,
    third: Parameters,
};

const Layout = struct {
    compressed: Space,
    convolved: [level_count]Space,
    field: Space,
    fourth: Region,
    input: Space,
    levels: [level_count]Space,
    lifted: [level_count]Space,
    mask: Space,
    occlusion: Region,
    output: Region,
    prediction: Space,
    skips: [level_count]Space,
    third: Region,
    ups: [level_count]Space,
    warped: Region,
};

pub const Inputs = struct {
    features: *const Space,
    kinematics: Region,
};

const Scaling = struct {
    source: *const Space,
    target: *const Space,
};

pub const level_count: u32 = 5;
const depth = Appearance.depth;
const encoder_outputs = [level_count]u32{ 64, 128, 256, 512, 1024 };
const occlusion_channels: u32 = 4;
const predicted: u32 = 142;
const predicted_padded: u32 = 144;
const decoder_outputs = [level_count]u32{ 512, 256, 128, 64, 32 };
const prefix_dense = "dense_motion_network";
const name_bytes_max: u32 = 128;

comptime {
    assert(motion.motion_channels == 110);
    assert(decoder_outputs[level_count - 1] + motion.motion_channels == 142);
}

fn encoder_inputs(level: u32) u32 {
    assert(level < level_count);
    assert(encoder_outputs.len == level_count);

    return if (level == 0) motion.motion_channels else encoder_outputs[level - 1];
}

fn decoder_segments(level: u32) [2]u32 {
    assert(level < level_count);
    assert(decoder_outputs.len == level_count);

    if (level == 0) return .{ encoder_outputs[level_count - 1], 0 };

    return .{ decoder_outputs[level - 1], encoder_outputs[level_count - 1 - level] };
}

pub fn bind(warping: *Warping, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(Appearance.channels == 32);

    const layers = &warping.layers;
    var buffer: [name_bytes_max]u8 = undefined;
    var norm_buffer: [name_bytes_max]u8 = undefined;

    layers.compress = try binder.volumetric(prefix_dense ++ ".compress", &.{
        .activation = .relu,
        .kernel = 1,
        .norm = prefix_dense ++ ".norm",
        .outputs = 4,
        .outputs_padded = 4,
        .segment_count = 1,
        .segments = .{ Appearance.channels, 0 },
        .sources = .{ Appearance.channels, 0 },
    });

    for (&layers.encoders, 0..) |*encoder, index| {
        const prefix = prefix_dense ++ ".hourglass.encoder.down_blocks.{d}";

        encoder.* = try binder.volumetric(Binder.print(&buffer, prefix ++ ".conv", .{index}), &.{
            .activation = .relu,
            .kernel = 3,
            .norm = Binder.print(&norm_buffer, prefix ++ ".norm", .{index}),
            .outputs = encoder_outputs[index],
            .outputs_padded = encoder_outputs[index],
            .segment_count = 1,
            .segments = .{ encoder_inputs(@intCast(index)), 0 },
            .sources = .{ encoder_inputs(@intCast(index)), 0 },
        });
    }

    for (&layers.decoders, 0..) |*decoder, index| {
        const prefix = prefix_dense ++ ".hourglass.decoder.up_blocks.{d}";
        const segments = decoder_segments(@intCast(index));

        decoder.* = try binder.volumetric(Binder.print(&buffer, prefix ++ ".conv", .{index}), &.{
            .activation = .relu,
            .kernel = 3,
            .norm = Binder.print(&norm_buffer, prefix ++ ".norm", .{index}),
            .outputs = decoder_outputs[index],
            .outputs_padded = decoder_outputs[index],
            .segment_count = if (index == 0) 1 else 2,
            .segments = segments,
            .sources = segments,
        });
    }

    try warping.tail_bind(binder);
}

fn tail_bind(warping: *Warping, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(level_count == 5);

    const layers = &warping.layers;
    const tail = [2]u32{ decoder_outputs[level_count - 1], motion.motion_channels };

    layers.last = try binder.volumetric(prefix_dense ++ ".hourglass.decoder.conv", &.{
        .activation = .relu,
        .kernel = 3,
        .norm = prefix_dense ++ ".hourglass.decoder.norm",
        .outputs = predicted,
        .outputs_padded = predicted_padded,
        .segment_count = 2,
        .segments = tail,
        .sources = tail,
    });

    layers.mask = try binder.volumetric(prefix_dense ++ ".mask", &.{
        .activation = .identity,
        .kernel = 7,
        .norm = null,
        .outputs = motion.motion_count,
        .outputs_padded = motion.mask_channels,
        .segment_count = 1,
        .segments = .{ predicted_padded, 0 },
        .sources = .{ predicted, 0 },
    });

    layers.occlusion = try binder.planar(prefix_dense ++ ".occlusion", &.{
        .activation = .sigmoid,
        .bias = true,
        .inputs = predicted_padded * depth,
        .input_map = .{ .channels = predicted_padded, .depth = depth, .sources = predicted },
        .kernel = 7,
        .outputs = 1,
        .outputs_padded = occlusion_channels,
    });

    layers.third = try binder.planar("third.conv", &.{
        .activation = .leaky_relu,
        .bias = true,
        .inputs = Appearance.channels * depth,
        .input_map = .{
            .channels = Appearance.channels,
            .depth = depth,
            .sources = Appearance.channels,
        },
        .kernel = 3,
        .norm = "third.norm",
        .outputs = 256,
        .outputs_padded = 256,
    });

    layers.fourth = try binder.planar("fourth", &.{
        .activation = .identity,
        .bias = true,
        .inputs = 256,
        .kernel = 1,
        .outputs = 256,
        .outputs_padded = 256,
    });
}

pub fn layout_take(warping: *Warping, carver: *Carver, side: u32) void {
    assert(side % (1 << level_count) == 0);
    assert(side > 0);

    const layout = &warping.layout;

    layout.compressed = carver.volume(.{ .channels = 4, .depth = depth, .pad = 0, .side = side });

    layout.input = carver.volume(.{
        .channels = motion.motion_channels,
        .depth = depth,
        .pad = 1,
        .side = side,
    });

    var level_side = side;

    for (0..level_count) |index| {
        const outputs = encoder_outputs[index];
        const pad: u32 = if (index + 1 < level_count) 1 else 0;

        layout.convolved[index] = carver.volume(.{
            .channels = outputs,
            .depth = depth,
            .pad = 0,
            .side = level_side,
        });

        level_side = @divExact(level_side, 2);

        layout.levels[index] = carver.volume(.{
            .channels = outputs,
            .depth = depth,
            .pad = pad,
            .side = level_side,
        });
    }

    warping.decoder_take(carver, level_side);
    warping.tail_take(carver, side);
}

fn decoder_take(warping: *Warping, carver: *Carver, bottom: u32) void {
    assert(bottom > 0);
    assert(level_count == 5);

    const layout = &warping.layout;
    var level_side = bottom;

    for (0..level_count) |index| {
        const segments = decoder_segments(@intCast(index));
        const last = index + 1 == level_count;

        level_side *= 2;

        layout.lifted[index] = carver.volume(.{
            .channels = segments[0],
            .depth = depth,
            .pad = 1,
            .side = level_side,
        });

        layout.skips[index] = if (index == 0) layout.lifted[index] else carver.volume(.{
            .channels = segments[1],
            .depth = depth,
            .pad = 1,
            .side = level_side,
        });

        layout.ups[index] = carver.volume(.{
            .channels = decoder_outputs[index],
            .depth = depth,
            .pad = if (last) 1 else 0,
            .side = level_side,
        });
    }
}

fn tail_take(warping: *Warping, carver: *Carver, side: u32) void {
    assert(side > 0);
    assert(level_count == 5);

    const layout = &warping.layout;

    layout.prediction = carver.volume(.{
        .channels = predicted_padded,
        .depth = depth,
        .pad = 3,
        .side = side,
    });

    layout.mask = carver.volume(.{
        .channels = motion.mask_channels,
        .depth = depth,
        .pad = 0,
        .side = side,
    });

    layout.field = carver.volume(.{ .channels = 3, .depth = depth, .pad = 0, .side = side });
    layout.occlusion = carver.take(.{ .channels = occlusion_channels, .side = side });
    layout.warped = carver.take(.{ .channels = Appearance.channels * depth, .side = side });
    layout.third = carver.take(.{ .channels = 256, .side = side });
    layout.fourth = carver.take(.{ .channels = 256, .side = side });
    layout.output = carver.take(.{ .channels = 256, .side = side });
}

pub fn emit(warping: *const Warping, operations: *program.Program, inputs: Inputs) void {
    assert(inputs.features.channels == Appearance.channels);
    assert(inputs.kinematics.size() == motion.kinematics_count);

    const layers = &warping.layers;
    const layout = &warping.layout;

    operations.append(Appearance.volume_of(&.{
        .kernel = 1,
        .output = &layout.compressed,
        .parameters = layers.compress,
        .residual = null,
        .sources = &.{inputs.features},
    }));

    operations.append(.{ .motion_input = .{
        .base = undefined,
        .depth = depth,
        .feature = layout.compressed.interior(),
        .kinematics = inputs.kinematics,
        .output = layout.input.interior(),
    } });

    warping.encoder_emit(operations);
    warping.decoder_emit(operations);
    warping.tail_emit(operations, inputs);
}

fn encoder_emit(warping: *const Warping, operations: *program.Program) void {
    assert(warping.layout.input.channels == motion.motion_channels);
    assert(operations.count < program.operations_max);

    const layout = &warping.layout;
    var source = &layout.input;

    for (0..level_count) |index| {
        operations.append(Appearance.volume_of(&.{
            .kernel = 3,
            .output = &layout.convolved[index],
            .parameters = warping.layers.encoders[index],
            .residual = null,
            .sources = &.{source},
        }));

        operations.append(.{ .pool = .{
            .base = undefined,
            .input = layout.convolved[index].interior(),
            .output = layout.levels[index].interior(),
        } });

        source = &layout.levels[index];
    }
}

fn upsample_of(scaling: Scaling) program.Operation {
    assert(scaling.source.channels == scaling.target.channels);
    assert(scaling.target.region.height == 2 * scaling.source.region.height);

    return .{ .upsample = .{
        .base = undefined,
        .input = scaling.source.interior(),
        .output = scaling.target.interior(),
    } };
}

fn decoder_emit(warping: *const Warping, operations: *program.Program) void {
    assert(warping.layout.levels[level_count - 1].channels == 1024);
    assert(operations.count < program.operations_max);

    const layout = &warping.layout;

    for (0..level_count) |index| {
        const lifted = &layout.lifted[index];

        if (index == 0) {
            operations.append(upsample_of(.{
                .source = &layout.levels[level_count - 1],
                .target = lifted,
            }));

            operations.append(Appearance.volume_of(&.{
                .kernel = 3,
                .output = &layout.ups[index],
                .parameters = warping.layers.decoders[index],
                .residual = null,
                .sources = &.{lifted},
            }));

            continue;
        }

        const skip = &layout.skips[index];

        operations.append(upsample_of(.{ .source = &layout.ups[index - 1], .target = lifted }));

        operations.append(upsample_of(.{
            .source = &layout.levels[level_count - 1 - index],
            .target = skip,
        }));

        operations.append(Appearance.volume_of(&.{
            .kernel = 3,
            .output = &layout.ups[index],
            .parameters = warping.layers.decoders[index],
            .residual = null,
            .sources = &.{ lifted, skip },
        }));
    }
}

fn tail_emit(warping: *const Warping, operations: *program.Program, inputs: Inputs) void {
    assert(inputs.kinematics.size() == motion.kinematics_count);
    assert(warping.layout.prediction.pad == 3);
    assert(operations.count < program.operations_max);

    const layers = &warping.layers;
    const layout = &warping.layout;

    operations.append(Appearance.volume_of(&.{
        .kernel = 3,
        .output = &layout.prediction,
        .parameters = layers.last,
        .residual = null,
        .sources = &.{ &layout.ups[level_count - 1], &layout.input },
    }));

    operations.append(Appearance.volume_of(&.{
        .kernel = 7,
        .output = &layout.mask,
        .parameters = layers.mask,
        .residual = null,
        .sources = &.{&layout.prediction},
    }));

    operations.append(.{ .motion_field = .{
        .base = undefined,
        .depth = depth,
        .field = layout.field.interior(),
        .kinematics = inputs.kinematics,
        .mask = layout.mask.interior(),
    } });

    warping.occlusion_emit(operations);
    warping.warp_emit(operations, inputs);
}

fn occlusion_emit(warping: *const Warping, operations: *program.Program) void {
    assert(warping.layout.occlusion.channels == occlusion_channels);
    assert(operations.count < program.operations_max);

    const layout = &warping.layout;
    var segments: [program.volume_segments_max]program.VolumeSegment = undefined;

    segments[0] = .{ .region = layout.prediction.interior(), .step = 0 };

    operations.append(.{ .volume = .{
        .base = undefined,
        .depth = 1,
        .kernel = 7,
        .output = layout.occlusion,
        .output_step = 0,
        .parameters = warping.layers.occlusion,
        .residual = layout.occlusion,
        .residual_present = 0,
        .segment_count = 1,
        .segments = segments,
    } });
}

fn warp_emit(warping: *const Warping, operations: *program.Program, inputs: Inputs) void {
    assert(inputs.kinematics.size() == motion.kinematics_count);
    assert(warping.layout.warped.channels == Appearance.channels * depth);
    assert(operations.count < program.operations_max);

    const layers = &warping.layers;
    const layout = &warping.layout;

    operations.append(.{ .volume_sample = .{
        .base = undefined,
        .depth = depth,
        .field = layout.field.interior(),
        .input = inputs.features.interior(),
        .output = layout.warped,
    } });

    operations.append(Appearance.dense_of(.{
        .input = layout.warped,

        .output = layout.third,

        .parameters = layers.third,
    }));

    operations.append(Extractor.pointwise_of(.{
        .input = layout.third,
        .output = layout.fourth,
        .parameters = layers.fourth,
    }));

    operations.append(.{ .product = .{
        .base = undefined,
        .left = layout.fourth,
        .output = layout.output,
        .right = layout.occlusion.slice(.{ .count = 1, .first = 0 }),
    } });
}

pub fn output(warping: *const Warping) Region {
    assert(warping.layout.output.channels == 256);
    assert(warping.layout.output.height > 0);

    return warping.layout.output;
}
