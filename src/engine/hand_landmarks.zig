const std = @import("std");

const Network = @import("network.zig");
const cpu = @import("cpu.zig");
const program = @import("program.zig");
const tflite = @import("tflite.zig");

const Region = program.Region;
const assert = std.debug.assert;

const HandLandmarks = @This();

heads: Heads,
range: Network.Range,
regions: Regions,

pub const Regions = struct {
    features: Region,
    input: Region,
};

pub const Heads = struct {
    landmarks: program.Parameters,
    presence: program.Parameters,
};

pub const Outputs = struct {
    coordinates: [coordinate_count]f32,
    presence: f32,
};

pub const Sources = struct {
    activations: []const f32,
    weights: []const f32,
};

const Block = struct {
    expanded: u32,
    kernel: u32,
    output: u32,
    stride: u32,
};

const Scratch = struct {
    expanded: Region,
    filtered: Region,
    subsampled: Region,
};

const Entry = struct {
    gathered: Region,
    input: Region,
};

const Pass = struct {
    block: Block,
    input: Region,
    scratch: *const Scratch,
};

const Expansion = struct {
    channels: u32,
    input: Region,
    scratch: *const Scratch,
};

const Filtering = struct {
    expanded: Region,
    kernel: u32,
    scratch: *const Scratch,
    stride: u32,
};

const Pointwise = struct {
    activation: tflite.Activation,
    channels_input: u32,
    channels_output: u32,
    extent: u32,
};

pub const coordinate_count: u32 = landmark_count * 3;
pub const depth_scale: f32 = 0.4;
pub const extent: u32 = 224;
pub const landmark_count: u32 = 21;
pub const model_digest = "6acda74af3fbf40e68265c20c7394b2bad81a16a481dcd79ad7a081887c3d6b9";
pub const model_name = "hand_landmarks_detector.tflite";

const blocks = [_]Block{
    .{ .expanded = 24, .kernel = 3, .output = 16, .stride = 1 },
    .{ .expanded = 64, .kernel = 3, .output = 24, .stride = 2 },
    .{ .expanded = 144, .kernel = 3, .output = 24, .stride = 1 },
    .{ .expanded = 144, .kernel = 5, .output = 40, .stride = 2 },
    .{ .expanded = 240, .kernel = 5, .output = 40, .stride = 1 },
    .{ .expanded = 240, .kernel = 3, .output = 80, .stride = 2 },
    .{ .expanded = 480, .kernel = 3, .output = 80, .stride = 1 },
    .{ .expanded = 480, .kernel = 3, .output = 80, .stride = 1 },
    .{ .expanded = 480, .kernel = 5, .output = 112, .stride = 1 },
    .{ .expanded = 672, .kernel = 5, .output = 112, .stride = 1 },
    .{ .expanded = 672, .kernel = 5, .output = 112, .stride = 1 },
    .{ .expanded = 672, .kernel = 5, .output = 192, .stride = 2 },
    .{ .expanded = 1152, .kernel = 5, .output = 192, .stride = 1 },
    .{ .expanded = 1152, .kernel = 5, .output = 192, .stride = 1 },
    .{ .expanded = 1152, .kernel = 5, .output = 192, .stride = 1 },
};

const features_channels: u32 = 1152;
const features_extent: u32 = 7;
const features_kernel: u32 = 3;
const logit_max: f32 = 100;
const scratch_channels: u32 = 64;
const stem_channels: u32 = 24;
const stem_extent: u32 = @divExact(extent, 2);
const stem_kernel: u32 = 3;

comptime {
    const full = scratch_channels * stem_extent * stem_extent;
    const half = @divExact(full, 4);
    var level = stem_extent;

    assert(blocks[0].expanded == stem_channels);
    assert(3 * stem_kernel * stem_kernel <= scratch_channels);

    for (blocks) |block| {
        assert(block.expanded * level * level <= full);
        assert(cpu.rectified_rows(block.expanded) == block.expanded);
        assert(cpu.rectified_rows(block.output) == block.output);

        level = @divExact(level, block.stride);

        if (block.stride == 2) assert(block.expanded * level * level <= half);
    }

    assert(level == features_extent);
    assert(features_channels * level * level <= full);
}

pub const weights_count = weights_count_of();

pub fn build(
    landmarks: *HandLandmarks,
    network: *Network,
    binder: *Network.Binder,
) Network.Error!void {
    assert(binder.model.operator_count > 0);
    assert(network.operations.count < program.operations_max);

    const model = binder.model;

    if (model.input_count != 1) return error.ModelMismatch;
    if (model.output_count != 4) return error.ModelMismatch;

    try Network.tensor_shape_verify(model, model.inputs[0], &.{ 1, extent, extent, 3 });
    try Network.tensor_shape_verify(model, model.outputs[0], &.{ 1, coordinate_count });
    try Network.tensor_shape_verify(model, model.outputs[1], &.{ 1, 1 });

    const first = network.operations.count;

    try landmarks.layers_build(network, binder);
    try landmarks.heads_bind(network, model);
    try binder.finish();

    landmarks.range = network.range_since(first);
}

pub fn outputs(landmarks: *const HandLandmarks, sources: *const Sources) Outputs {
    assert(sources.activations.len >= landmarks.regions.features.offset);
    assert(landmarks.regions.features.channels == features_channels);

    const region = landmarks.regions.features;
    const plane = region.plane_size();
    const features = sources.activations[region.offset..][0..region.size()];
    const plane_count: f32 = @floatFromInt(plane);
    var pooled: [features_channels]f32 = undefined;

    for (&pooled, 0..) |*value, channel| {
        var sum: f32 = 0;

        for (features[channel * plane ..][0..plane]) |sample| {
            sum += sample;
        }

        value.* = sum / plane_count;
    }

    var result: Outputs = undefined;
    var presence: [1]f32 = undefined;
    const coordinates = Network.layer_of(sources.weights, landmarks.heads.landmarks);
    const flag = Network.layer_of(sources.weights, landmarks.heads.presence);

    cpu.dense_vector(&coordinates, &pooled, &result.coordinates);
    cpu.dense_vector(&flag, &pooled, &presence);

    result.presence = cpu.activate(.sigmoid, std.math.clamp(presence[0], -logit_max, logit_max));

    assert(result.presence >= 0);
    assert(result.presence <= 1);

    return result;
}

fn layers_build(
    landmarks: *HandLandmarks,
    network: *Network,
    binder: *Network.Binder,
) Network.Error!void {
    assert(binder.convolutions == 0);
    assert(binder.rectifiers == 0);

    const scratch = scratch_carve(network);
    const input = network.carve(.{ .channels = 3, .height = extent, .width = extent });
    var features = try stem(network, binder, .{ .gathered = scratch.expanded, .input = input });

    landmarks.regions.input = input;

    for (blocks) |block| {
        const pass: Pass = .{ .block = block, .input = features, .scratch = &scratch };

        features = try block_build(network, binder, &pass);
    }

    const ending: Expansion = .{
        .channels = features_channels,
        .input = features,
        .scratch = &scratch,
    };

    landmarks.regions.features = try tail(network, binder, ending);
}

fn scratch_carve(network: *Network) Scratch {
    assert(network.weights.len > 0);
    assert(scratch_channels <= program.channels_max);

    const full: Network.Shape = .{
        .channels = scratch_channels,
        .height = stem_extent,
        .width = stem_extent,
    };

    const half: Network.Shape = .{
        .channels = scratch_channels,
        .height = @divExact(stem_extent, 2),
        .width = @divExact(stem_extent, 2),
    };

    return .{
        .expanded = network.carve(full),
        .filtered = network.carve(full),
        .subsampled = network.carve(half),
    };
}

fn stem(network: *Network, binder: *Network.Binder, entry: Entry) Network.Error!Region {
    assert(entry.input.channels == 3);
    assert(entry.input.width == extent);

    const projection = try network.convolution(binder, &.{
        .activation = .relu6,
        .channels_input = 3,
        .channels_output = stem_channels,
        .extent = stem_extent,
        .kernel = stem_kernel,
        .padding = .same,
        .stride = 2,
    });

    const gathered = Network.sub_region(entry.gathered, .{
        .channels = 3 * stem_kernel * stem_kernel,
        .height = stem_extent,
        .width = stem_extent,
    });

    const output = network.carve(.{
        .channels = stem_channels,
        .height = stem_extent,
        .width = stem_extent,
    });

    network.emit(.{ .patches = .{
        .base = undefined,
        .input = entry.input,
        .kernel = stem_kernel,
        .origin = 0,
        .output = gathered,
        .stride = 2,
    } });

    network.emit(.{ .pointwise = Network.pointwise_of(.{
        .input = gathered,
        .output = output,
        .projection = projection,
        .residual = null,
    }) });

    return output;
}

fn block_build(network: *Network, binder: *Network.Binder, pass: *const Pass) Network.Error!Region {
    assert(pass.block.expanded >= pass.input.channels);
    assert(pass.input.width == pass.input.height);

    const block = pass.block;
    const input = pass.input;

    const expanded = try expansion(network, binder, .{
        .channels = block.expanded,
        .input = input,
        .scratch = pass.scratch,
    });

    const filtered = try filter(network, binder, .{
        .expanded = expanded,
        .kernel = block.kernel,
        .scratch = pass.scratch,
        .stride = block.stride,
    });

    const projection = try pointwise_bind(network, binder, .{
        .activation = .none,
        .channels_input = block.expanded,
        .channels_output = block.output,
        .extent = filtered.width,
    });

    const output = network.carve(.{
        .channels = block.output,
        .height = filtered.height,
        .width = filtered.width,
    });

    var residual: ?Region = null;

    if (block.stride == 1) {
        if (input.channels == block.output) residual = input;
    }

    network.emit(.{ .pointwise = Network.pointwise_of(.{
        .input = filtered,
        .output = output,
        .projection = projection,
        .residual = residual,
    }) });

    return output;
}

fn expansion(network: *Network, binder: *Network.Binder, growth: Expansion) Network.Error!Region {
    assert(growth.channels >= growth.input.channels);
    assert(growth.input.width == growth.input.height);

    const input = growth.input;

    if (growth.channels == input.channels) return input;

    const projection = try pointwise_bind(network, binder, .{
        .activation = .relu6,
        .channels_input = input.channels,
        .channels_output = growth.channels,
        .extent = input.width,
    });

    const expanded = Network.sub_region(growth.scratch.expanded, .{
        .channels = growth.channels,
        .height = input.height,
        .width = input.width,
    });

    network.emit(.{ .pointwise = Network.pointwise_of(.{
        .input = input,
        .output = expanded,
        .projection = projection,
        .residual = null,
    }) });

    return expanded;
}

fn filter(network: *Network, binder: *Network.Binder, filtering: Filtering) Network.Error!Region {
    assert(filtering.kernel % 2 == 1);
    assert(filtering.stride <= 2);

    const expanded = filtering.expanded;
    const reduced = @divExact(expanded.width, filtering.stride);

    const parameters = try network.depthwise(binder, &.{
        .activation = .relu6,
        .channels_input = expanded.channels,
        .channels_output = expanded.channels,
        .extent = reduced,
        .kernel = filtering.kernel,
        .padding = .same,
        .stride = filtering.stride,
    });

    const filtered = Network.sub_region(filtering.scratch.filtered, .{
        .channels = expanded.channels,
        .height = expanded.height,
        .width = expanded.width,
    });

    network.emit(.{ .depthwise = Network.depthwise_of(.{
        .input = expanded,
        .output = filtered,
        .parameters = parameters,
    }) });

    if (filtering.stride == 1) return filtered;

    const subsampled = Network.sub_region(filtering.scratch.subsampled, .{
        .channels = expanded.channels,
        .height = reduced,
        .width = reduced,
    });

    network.emit(.{ .patches = .{
        .base = undefined,
        .input = filtered,
        .kernel = 1,
        .origin = 1,
        .output = subsampled,
        .stride = 2,
    } });

    return subsampled;
}

fn tail(network: *Network, binder: *Network.Binder, ending: Expansion) Network.Error!Region {
    assert(ending.channels == features_channels);
    assert(ending.input.width == features_extent);

    const expanded = try expansion(network, binder, ending);

    const parameters = try network.depthwise(binder, &.{
        .activation = .relu6,
        .channels_input = features_channels,
        .channels_output = features_channels,
        .extent = features_extent,
        .kernel = features_kernel,
        .padding = .same,
        .stride = 1,
    });

    const features = network.carve(.{
        .channels = features_channels,
        .height = features_extent,
        .width = features_extent,
    });

    network.emit(.{ .depthwise = Network.depthwise_of(.{
        .input = expanded,
        .output = features,
        .parameters = parameters,
    }) });

    return features;
}

fn pointwise_bind(
    network: *Network,
    binder: *Network.Binder,
    pointwise: Pointwise,
) Network.Error!Network.Projection {
    assert(pointwise.channels_input > 0);
    assert(cpu.rectified_rows(pointwise.channels_output) == pointwise.channels_output);

    return network.convolution(binder, &.{
        .activation = pointwise.activation,
        .channels_input = pointwise.channels_input,
        .channels_output = pointwise.channels_output,
        .extent = pointwise.extent,
        .kernel = 1,
        .padding = .same,
        .stride = 1,
    });
}

fn heads_bind(
    landmarks: *HandLandmarks,
    network: *Network,
    model: *const tflite.Model,
) Network.Error!void {
    assert(model.output_count == 4);
    assert(landmarks.regions.features.channels == features_channels);

    const coordinates = try Network.output_producer(model, .{
        .kind = .fully_connected,
        .output = 0,
    });

    const logistic = try Network.output_producer(model, .{ .kind = .logistic, .output = 1 });
    const edge: Network.Edge = .{ .consumer = logistic, .kind = .fully_connected };
    const flag = try Network.producer_of(model, edge);

    _ = try Network.producer_of(model, .{ .consumer = coordinates, .kind = .mean });
    _ = try Network.producer_of(model, .{ .consumer = flag, .kind = .mean });

    landmarks.heads.landmarks = try Network.fully_connected(network, model, coordinates, .{
        .activation = .none,
        .channels_input = features_channels,
        .channels_output = coordinate_count,
    });

    landmarks.heads.presence = try Network.fully_connected(network, model, flag, .{
        .activation = .none,
        .channels_input = features_channels,
        .channels_output = 1,
    });
}

fn weights_count_of() u32 {
    @setEvalBranchQuota(100_000);

    const count = Network.projection_count;
    const stem_columns = 3 * stem_kernel * stem_kernel;
    var total: u32 = count(.{ .channels = stem_channels, .columns = stem_columns });
    var input = stem_channels;

    for (blocks) |block| {
        if (block.expanded != input) {
            total += count(.{ .channels = block.expanded, .columns = input });
        }

        total += block.expanded * (block.kernel * block.kernel + 1);
        total += count(.{ .channels = block.output, .columns = block.expanded });
        input = block.output;
    }

    total += count(.{ .channels = features_channels, .columns = input });
    total += features_channels * (features_kernel * features_kernel + 1);
    total += (coordinate_count + 1) * (features_channels + 1);

    assert(total > 0);

    return total;
}

const testing = std.testing;

test HandLandmarks {
    try testing.expectEqual(@as(u32, 63), HandLandmarks.coordinate_count);
    try testing.expectEqual(@as(u32, 224), HandLandmarks.extent);
    try testing.expect(HandLandmarks.weights_count > features_channels * coordinate_count);
}
