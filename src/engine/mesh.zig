const std = @import("std");

const Network = @import("network.zig");
const program = @import("program.zig");

const Region = program.Region;
const assert = std.debug.assert;

const Mesh = @This();

range: Network.Range,
regions: Regions,

pub const Regions = struct {
    input: Region,
    landmarks: Region,
    presence: Region,
    tongue: Region,
};

const Scratch = struct {
    filtered: Region,
    gathered: Region,
    pooled: Region,
    reduced: Region,
};

const Stage = struct {
    channels_input: u32,
    channels_output: u32,
    features: Region,
    level: u32,
};

const Bound = struct {
    expand: Network.Projection,
    filter: program.Parameters,
    reduce: Network.Projection,
};

const Pointwise = struct {
    channels_input: u32,
    channels_output: u32,
    extent: u32,
};

const Entry = struct {
    gathered: Region,
    input: Region,
};

const Ending = struct {
    features: Region,
    gathered: Region,
};

const Residual = struct {
    features: Region,
    scratch: *const Scratch,
};

const Transition = struct {
    scratch: *const Scratch,
    stage: Stage,
};

pub const extent: u32 = 256;
pub const landmark_count: u32 = 478;
pub const model_digest = "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5";
pub const model_name = "face_landmarks_detector.tflite";
const blocks_per_level: u32 = 4;
const head_kernel: u32 = 2;
const level_channels = [_]u32{ 16, 32, 64, 128, 128, 128, 128 };
const stem_channels: u32 = 16;
const stem_kernel: u32 = 3;

comptime {
    assert(level_channels[0] == stem_channels);
    assert(extent >> level_channels.len == head_kernel);
    assert(landmark_count * 3 < program.channels_max);
}

pub const weights_count = weights_count_of();

pub fn build(mesh: *Mesh, network: *Network, binder: *Network.Binder) Network.Error!void {
    assert(binder.model.operator_count > 0);
    assert(network.operations.count < program.operations_max);

    const model = binder.model;
    const landmarks = [_]i32{ 1, 1, 1, landmark_count * 3 };

    if (model.input_count != 1) return error.ModelMismatch;
    if (model.output_count != 3) return error.ModelMismatch;

    try Network.tensor_shape_verify(model, model.inputs[0], &.{ 1, extent, extent, 3 });
    try Network.tensor_shape_verify(model, model.outputs[0], &landmarks);
    try Network.tensor_shape_verify(model, model.outputs[1], &.{ 1, 1, 1, 1 });
    try Network.tensor_shape_verify(model, model.outputs[2], &.{ 1, 1 });

    const first = network.operations.count;

    try mesh.layers_build(network, binder);
    try binder.finish();

    mesh.range = network.range_since(first);
}

fn layers_build(mesh: *Mesh, network: *Network, binder: *Network.Binder) Network.Error!void {
    assert(binder.convolutions == 0);
    assert(binder.rectifiers == 0);

    const scratch = scratch_carve(network);
    const input = network.carve(.{ .channels = 3, .height = extent, .width = extent });
    var features = try stem(network, binder, .{ .gathered = scratch.gathered, .input = input });

    mesh.regions.input = input;

    for (level_channels, 0..) |channels, level| {
        for (0..blocks_per_level) |_| {
            const bound = try block_bind(network, binder, features);

            block_emit(network, .{ .features = features, .scratch = &scratch }, bound);
        }

        if (level + 1 == level_channels.len) break;

        const stage: Stage = .{
            .channels_input = channels,
            .channels_output = level_channels[level + 1],
            .features = features,
            .level = @intCast(level + 1),
        };

        const bound = try downsample_bind(network, binder, stage);

        features = downsample_emit(network, &.{ .scratch = &scratch, .stage = stage }, bound);
    }

    const ending: Ending = .{ .features = features, .gathered = scratch.gathered };

    try heads_build(mesh, network, binder, ending);
}

fn scratch_carve(network: *Network) Scratch {
    assert(level_channels.len > 1);
    assert(network.weights.len > 0);

    const half = @divExact(extent, 2);
    const quarter = @divExact(extent, 4);
    const reduced = @divExact(stem_channels, 2);
    const area = stem_kernel * stem_kernel;

    return .{
        .filtered = network.carve(.{ .channels = reduced, .height = half, .width = half }),
        .gathered = network.carve(.{ .channels = 3 * area, .height = half, .width = half }),
        .pooled = network.carve(.{
            .channels = stem_channels,
            .height = quarter,
            .width = quarter,
        }),
        .reduced = network.carve(.{ .channels = reduced, .height = half, .width = half }),
    };
}

fn stem(network: *Network, binder: *Network.Binder, entry: Entry) Network.Error!Region {
    assert(entry.input.channels == 3);
    assert(entry.input.width == extent);

    const level = @divExact(extent, 2);
    const area = stem_kernel * stem_kernel;

    const projection = try network.convolution(binder, &.{
        .channels_input = 3,
        .channels_output = stem_channels,
        .extent = level,
        .kernel = stem_kernel,
        .padding = .same,
        .stride = 2,
    });

    try network.slopes_bind(binder, .{
        .channels = stem_channels,
        .offset = projection.slopes,
        .rectifier = .prelu,
    });

    const gathered = Network.sub_region(entry.gathered, .{
        .channels = 3 * area,
        .height = level,
        .width = level,
    });

    const output = network.carve(.{ .channels = stem_channels, .height = level, .width = level });

    network.emit(.{ .patches = .{
        .base = undefined,
        .input = entry.input,
        .kernel = stem_kernel,
        .origin = 0,
        .output = gathered,
        .stride = 2,
    } });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = gathered,
        .output = output,
        .projection = projection,
        .residual = null,
    }) });

    return output;
}

fn pointwise_bind(
    network: *Network,
    binder: *Network.Binder,
    pointwise: Pointwise,
) Network.Error!Network.Projection {
    assert(pointwise.channels_input > 0);
    assert(pointwise.channels_output > 0);

    const projection = try network.convolution(binder, &.{
        .channels_input = pointwise.channels_input,
        .channels_output = pointwise.channels_output,
        .extent = pointwise.extent,
        .kernel = 1,
        .padding = .valid,
        .stride = 1,
    });

    try network.slopes_bind(binder, .{
        .channels = pointwise.channels_output,
        .offset = projection.slopes,
        .rectifier = .prelu,
    });

    return projection;
}

fn filter_bind(
    network: *Network,
    binder: *Network.Binder,
    shape: Network.Shape,
) Network.Error!program.Parameters {
    assert(shape.channels > 0);
    assert(shape.width == shape.height);

    return network.depthwise(binder, &.{
        .channels_input = shape.channels,
        .channels_output = shape.channels,
        .extent = shape.width,
        .kernel = 3,
        .padding = .same,
        .stride = 1,
    });
}

fn block_bind(network: *Network, binder: *Network.Binder, features: Region) Network.Error!Bound {
    assert(features.channels % 2 == 0);
    assert(features.width == features.height);

    const channels = features.channels;
    const half = @divExact(channels, 2);

    const reduce = try pointwise_bind(network, binder, .{
        .channels_input = channels,
        .channels_output = half,
        .extent = features.width,
    });

    const filter = try filter_bind(network, binder, .{
        .channels = half,
        .height = features.height,
        .width = features.width,
    });

    const expand = try pointwise_bind(network, binder, .{
        .channels_input = half,
        .channels_output = channels,
        .extent = features.width,
    });

    return .{ .expand = expand, .filter = filter, .reduce = reduce };
}

fn block_emit(network: *Network, residual: Residual, bound: Bound) void {
    assert(residual.features.channels % 2 == 0);
    assert(bound.filter.weights_count == @divExact(residual.features.channels, 2) * 9);

    const features = residual.features;

    const shape: Network.Shape = .{
        .channels = @divExact(features.channels, 2),
        .height = features.height,
        .width = features.width,
    };

    const reduced = Network.sub_region(residual.scratch.reduced, shape);
    const filtered = Network.sub_region(residual.scratch.filtered, shape);

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = features,
        .output = reduced,
        .projection = bound.reduce,
        .residual = null,
    }) });

    network.emit(.{ .depthwise = Network.depthwise_of(.{
        .input = reduced,
        .output = filtered,
        .parameters = bound.filter,
    }) });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = filtered,
        .output = features,
        .projection = bound.expand,
        .residual = features,
    }) });
}

fn downsample_bind(network: *Network, binder: *Network.Binder, stage: Stage) Network.Error!Bound {
    assert(stage.level > 0);
    assert(stage.channels_output >= stage.channels_input);

    const level = extent >> @intCast(stage.level + 1);
    const half = @divExact(stage.channels_output, 2);

    const reduce = try network.convolution(binder, &.{
        .channels_input = stage.channels_input,
        .channels_output = half,
        .extent = level,
        .kernel = 2,
        .padding = .valid,
        .stride = 2,
    });

    try network.slopes_bind(binder, .{
        .channels = half,
        .offset = reduce.slopes,
        .rectifier = .prelu,
    });

    const filter = try filter_bind(network, binder, .{
        .channels = half,
        .height = level,
        .width = level,
    });

    const expand = try pointwise_bind(network, binder, .{
        .channels_input = half,
        .channels_output = stage.channels_output,
        .extent = level,
    });

    return .{ .expand = expand, .filter = filter, .reduce = reduce };
}

fn downsample_emit(network: *Network, transition: *const Transition, bound: Bound) Region {
    assert(transition.stage.level > 0);
    assert(bound.reduce.parameters.weights_count > 0);

    const stage = transition.stage;
    const scratch = transition.scratch;
    const level = extent >> @intCast(stage.level + 1);
    const channels_half = @divExact(stage.channels_output, 2);
    const half: Network.Shape = .{ .channels = channels_half, .height = level, .width = level };
    const reduced = Network.sub_region(scratch.reduced, half);
    const filtered = Network.sub_region(scratch.filtered, half);

    const gathered = Network.sub_region(scratch.gathered, .{
        .channels = 4 * stage.channels_input,
        .height = level,
        .width = level,
    });

    const pooled = Network.sub_region(scratch.pooled, .{
        .channels = stage.channels_input,
        .height = level,
        .width = level,
    });

    const output = network.carve(.{
        .channels = stage.channels_output,
        .height = level,
        .width = level,
    });

    network.emit(.{ .patches = .{
        .base = undefined,
        .input = stage.features,
        .kernel = 2,
        .origin = 0,
        .output = gathered,
        .stride = 2,
    } });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = gathered,
        .output = reduced,
        .projection = bound.reduce,
        .residual = null,
    }) });

    network.emit(.{ .depthwise = Network.depthwise_of(.{
        .input = reduced,
        .output = filtered,
        .parameters = bound.filter,
    }) });

    const pooling: program.Flow = .{ .base = undefined, .input = stage.features, .output = pooled };

    network.emit(.{ .pool_max = pooling });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = filtered,
        .output = output,
        .projection = bound.expand,
        .residual = pooled,
    }) });

    return output;
}

fn heads_build(
    mesh: *Mesh,
    network: *Network,
    binder: *Network.Binder,
    ending: Ending,
) Network.Error!void {
    assert(ending.features.width == head_kernel);
    assert(ending.features.channels == level_channels[level_channels.len - 1]);

    const channels = ending.features.channels * head_kernel * head_kernel;
    const single: Network.Shape = .{ .channels = channels, .height = 1, .width = 1 };
    const gathered = Network.sub_region(ending.gathered, single);

    network.emit(.{ .patches = .{
        .base = undefined,
        .input = ending.features,
        .kernel = head_kernel,
        .origin = 0,
        .output = gathered,
        .stride = head_kernel,
    } });

    const heads = [_]u32{ 1, 1, landmark_count * 3 };
    var outputs: [heads.len]Region = undefined;

    for (heads, &outputs) |head, *output| {
        const projection = try network.convolution(binder, &.{
            .channels_input = ending.features.channels,
            .channels_output = head,
            .extent = 1,
            .kernel = head_kernel,
            .padding = .valid,
            .stride = 1,
        });

        try network.slopes_bind(binder, .{
            .channels = head,
            .offset = projection.slopes,
            .rectifier = .identity,
        });

        output.* = network.carve(.{ .channels = head, .height = 1, .width = 1 });

        network.emit(.{ .rectified = Network.rectified_of(.{
            .input = gathered,
            .output = output.*,
            .projection = projection,
            .residual = null,
        }) });
    }

    mesh.regions.tongue = outputs[0];
    mesh.regions.presence = outputs[1];
    mesh.regions.landmarks = outputs[2];
}

fn weights_count_of() u32 {
    @setEvalBranchQuota(100_000);

    const area = stem_kernel * stem_kernel;
    var total: u32 = Network.projection_count(.{ .channels = stem_channels, .columns = 3 * area });

    for (level_channels, 0..) |channels, level| {
        const half = @divExact(channels, 2);
        const reduce = Network.projection_count(.{ .channels = half, .columns = channels });
        const expand = Network.projection_count(.{ .channels = channels, .columns = half });

        total += blocks_per_level * (reduce + half * 10 + expand);

        if (level + 1 < level_channels.len) {
            const next = level_channels[level + 1];
            const middle = @divExact(next, 2);

            total += Network.projection_count(.{ .channels = middle, .columns = 4 * channels });
            total += middle * 10;
            total += Network.projection_count(.{ .channels = next, .columns = middle });
        }
    }

    const last = level_channels[level_channels.len - 1] * head_kernel * head_kernel;
    const outputs = landmark_count * 3;
    const landmarks = Network.projection_count(.{ .channels = outputs, .columns = last });

    total += 2 * Network.projection_count(.{ .channels = 1, .columns = last }) + landmarks;

    assert(total > 0);
    assert(total > landmarks);

    return total;
}
