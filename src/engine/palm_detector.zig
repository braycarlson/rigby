const std = @import("std");

const AnchorsType = @import("anchors.zig").AnchorsType;
const Network = @import("network.zig");
const program = @import("program.zig");

const Region = program.Region;
const assert = std.debug.assert;

const PalmDetector = @This();

range: Network.Range,
regions: Regions,

pub const Regions = struct {
    classifiers: [heads_per_kind]Region,
    input: Region,
    regressors: [heads_per_kind]Region,
};

pub const Anchors = AnchorsType(.{
    .anchors_per_cell = .{ 2, 6 },
    .coordinates = 18,
    .extent = 192,
    .strides = .{ 8, 16 },
});

pub const Anchor = Anchors.Anchor;
pub const Outputs = Anchors.Outputs;
pub const Request = Anchors.Request;

const Pass = struct {
    features: Region,
    filtered: Region,
};

const Descent = struct {
    channels: u32,
    features: Region,
    filtered: Region,
};

const Lift = struct {
    channels: u32,
    input: Region,
    skip: Region,
};

const Ending = struct {
    features: Region,
    head: u32,
};

const Pyramid = struct {
    filters: [level_channels.len]Region,
    skips: [level_channels.len]Region,
};

const Projection = struct {
    channels_input: u32,
    channels_output: u32,
    extent: u32,
};

pub const anchor_count = Anchors.anchor_count;
pub const anchors_per_cell = Anchors.anchors_per_cell;
pub const cells_of = Anchors.cells_of;
pub const coordinate = Anchors.coordinate;
pub const coordinates = Anchors.coordinates;
pub const extent = Anchors.extent;
pub const heads_per_kind: u32 = 2;
pub const model_digest = "60d1bf8d70a80aba35b36290bb2a0e52e784ca2e524937d49ea80e8161a8a384";
pub const model_name = "hand_detector.tflite";
pub const score = Anchors.score;
pub const strides = Anchors.strides;
const blocks_per_level: u32 = 4;
const blocks_per_lift: u32 = 2;
const filter_area: u32 = filter_kernel * filter_kernel;
const filter_kernel: u32 = 5;
const level_channels = [_]u32{ 32, 64, 128, 256, 256 };
const lift_channels = [heads_per_kind]u32{ 128, 256 };
const stem_kernel: u32 = 5;

comptime {
    assert(anchor_count == 2016);
    assert(extent >> level_channels.len == 6);
    assert(coordinates == 4 + 2 * 7);
    assert(lift_channels[0] == level_channels[level_of(0)]);
    assert(lift_channels[1] == level_channels[level_of(1)]);
}

pub const weights_count = weights_count_of();

pub fn build(
    detector: *PalmDetector,
    network: *Network,
    binder: *Network.Binder,
) Network.Error!void {
    assert(binder.model.operator_count > 0);
    assert(network.operations.count < program.operations_max);

    const model = binder.model;

    if (model.input_count != 1) return error.ModelMismatch;
    if (model.output_count != 2) return error.ModelMismatch;

    try Network.tensor_shape_verify(model, model.inputs[0], &.{ 1, extent, extent, 3 });
    try Network.tensor_shape_verify(model, model.outputs[0], &.{ 1, anchor_count, coordinates });
    try Network.tensor_shape_verify(model, model.outputs[1], &.{ 1, anchor_count, 1 });

    const first = network.operations.count;

    try detector.layers_build(network, binder);
    try binder.finish();

    detector.range = network.range_since(first);
}

pub fn outputs(detector: *const PalmDetector, activations: []const f32) Outputs {
    assert(activations.len >= detector.regions.input.size());
    assert(detector.range.count > 0);

    var result: Outputs = undefined;

    for (0..heads_per_kind) |head| {
        const classifier = detector.regions.classifiers[head];
        const regressor = detector.regions.regressors[head];

        result.classifiers[head] = activations[classifier.offset..][0..classifier.size()];
        result.regressors[head] = activations[regressor.offset..][0..regressor.size()];
    }

    return result;
}

fn layers_build(
    detector: *PalmDetector,
    network: *Network,
    binder: *Network.Binder,
) Network.Error!void {
    assert(binder.convolutions == 0);
    assert(binder.rectifiers == 0);

    detector.regions.input = network.carve(.{ .channels = 3, .height = extent, .width = extent });

    var features = try stem(network, binder, detector.regions.input);
    var pyramid: Pyramid = undefined;

    for (level_channels, 0..) |channels, level| {
        if (level > 0) {
            const descent: Descent = .{
                .channels = channels,
                .features = features,
                .filtered = pyramid.filters[level - 1],
            };

            features = try downsample(network, binder, descent);
        }

        pyramid.filters[level] = network.carve(shape_of(features));
        pyramid.skips[level] = features;
        const pass: Pass = .{ .features = features, .filtered = pyramid.filters[level] };

        for (0..blocks_per_level) |_| {
            try block(network, binder, pass);
        }
    }

    for (0..heads_per_kind) |step| {
        const head: u32 = @intCast(heads_per_kind - 1 - step);
        const level = level_of(head);

        const lifting: Lift = .{
            .channels = lift_channels[head],
            .input = features,
            .skip = pyramid.skips[level],
        };

        features = try lift(network, binder, lifting);
        const pass: Pass = .{ .features = features, .filtered = pyramid.filters[level] };

        for (0..blocks_per_lift) |_| {
            try block(network, binder, pass);
        }

        try detector.heads_build(network, binder, .{ .features = features, .head = head });
    }
}

fn level_of(head: u32) u32 {
    assert(head < heads_per_kind);
    assert(std.math.isPowerOfTwo(strides[head]));

    const level: u32 = std.math.log2_int(u32, strides[head]) - 1;

    assert(extent >> @intCast(level + 1) == @divExact(extent, strides[head]));

    return level;
}

fn shape_of(region: Region) Network.Shape {
    assert(region.channels > 0);
    assert(region.width > 0);

    return .{ .channels = region.channels, .height = region.height, .width = region.width };
}

fn stem(network: *Network, binder: *Network.Binder, input: Region) Network.Error!Region {
    assert(input.channels == 3);
    assert(input.width == extent);

    const level = @divExact(extent, 2);
    const channels = level_channels[0];

    const projection = try network.convolution(binder, &.{
        .activation = .none,
        .channels_input = 3,
        .channels_output = channels,
        .extent = level,
        .kernel = stem_kernel,
        .padding = .same,
        .stride = 2,
    });

    try network.slopes_bind(binder, .{
        .channels = channels,
        .offset = projection.slopes,
        .rectifier = .prelu,
    });

    const gathered = network.carve(.{
        .channels = 3 * stem_kernel * stem_kernel,
        .height = level,
        .width = level,
    });

    const output = network.carve(.{ .channels = channels, .height = level, .width = level });

    network.emit(.{ .patches = .{
        .base = undefined,
        .input = input,
        .kernel = stem_kernel,
        .origin = -1,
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

fn block(network: *Network, binder: *Network.Binder, pass: Pass) Network.Error!void {
    assert(pass.features.size() == pass.filtered.size());
    assert(pass.features.disjoint(pass.filtered.range()));

    const channels = pass.features.channels;
    const level = pass.features.width;

    const filter = try network.depthwise(binder, &.{
        .activation = .none,
        .channels_input = channels,
        .channels_output = channels,
        .extent = level,
        .kernel = filter_kernel,
        .padding = .same,
        .stride = 1,
    });

    const projection = try projection_bind(network, binder, .{
        .channels_input = channels,
        .channels_output = channels,
        .extent = level,
    });

    network.emit(.{ .depthwise = Network.depthwise_of(.{
        .input = pass.features,
        .output = pass.filtered,
        .parameters = filter,
    }) });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = pass.filtered,
        .output = pass.features,
        .projection = projection,
        .residual = pass.features,
    }) });
}

fn projection_bind(
    network: *Network,
    binder: *Network.Binder,
    projection: Projection,
) Network.Error!Network.Projection {
    assert(projection.channels_input > 0);
    assert(projection.channels_output > 0);

    const result = try network.convolution(binder, &.{
        .activation = .none,
        .channels_input = projection.channels_input,
        .channels_output = projection.channels_output,
        .extent = projection.extent,
        .kernel = 1,
        .padding = .valid,
        .stride = 1,
    });

    try network.slopes_bind(binder, .{
        .channels = projection.channels_output,
        .offset = result.slopes,
        .rectifier = .prelu,
    });

    return result;
}

fn downsample(network: *Network, binder: *Network.Binder, descent: Descent) Network.Error!Region {
    assert(descent.features.size() == descent.filtered.size());
    assert(descent.channels >= descent.features.channels);

    const input = descent.features;
    const level = @divExact(input.width, 2);
    const half: Network.Shape = .{ .channels = input.channels, .height = level, .width = level };

    const filter = try network.depthwise(binder, &.{
        .activation = .none,
        .channels_input = input.channels,
        .channels_output = input.channels,
        .extent = level,
        .kernel = filter_kernel,
        .padding = .same,
        .stride = 2,
    });

    const projection = try projection_bind(network, binder, .{
        .channels_input = input.channels,
        .channels_output = descent.channels,
        .extent = level,
    });

    const subsampled = network.carve(half);
    const pooled = network.carve(half);

    const output = network.carve(.{
        .channels = descent.channels,
        .height = level,
        .width = level,
    });

    network.emit(.{ .depthwise = Network.depthwise_of(.{
        .input = input,
        .output = descent.filtered,
        .parameters = filter,
    }) });

    network.emit(.{ .patches = .{
        .base = undefined,
        .input = descent.filtered,
        .kernel = 1,
        .origin = 1,
        .output = subsampled,
        .stride = 2,
    } });

    network.emit(.{ .pool_max = .{ .base = undefined, .input = input, .output = pooled } });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = subsampled,
        .output = output,
        .projection = projection,
        .residual = pooled,
    }) });

    return output;
}

fn lift(network: *Network, binder: *Network.Binder, lifting: Lift) Network.Error!Region {
    assert(lifting.skip.width == 2 * lifting.input.width);
    assert(lifting.skip.channels == lifting.channels);

    const level = lifting.skip.width;
    const output = network.carve(shape_of(lifting.skip));

    const resized = network.carve(.{
        .channels = lifting.input.channels,
        .height = level,
        .width = level,
    });

    const projection = try projection_bind(network, binder, .{
        .channels_input = lifting.input.channels,
        .channels_output = lifting.channels,
        .extent = level,
    });

    network.emit(.{ .resize = .{
        .area = 0,
        .base = undefined,
        .input = lifting.input,
        .mode = @backingInt(program.ResizeMode.half_pixel),
        .output = resized,
        .resized_height = level,
        .resized_width = level,
        .scale = 2,
    } });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = resized,
        .output = output,
        .projection = projection,
        .residual = null,
    }) });

    network.emit(.{ .add = .{
        .base = undefined,
        .left = lifting.skip,
        .output = output,
        .right = output,
    } });

    return output;
}

fn heads_build(
    detector: *PalmDetector,
    network: *Network,
    binder: *Network.Binder,
    ending: Ending,
) Network.Error!void {
    assert(ending.head < heads_per_kind);
    assert(ending.features.channels == lift_channels[ending.head]);

    const features = ending.features;
    const scores = anchors_per_cell[ending.head];
    const counts = [2]u32{ scores, scores * coordinates };
    var heads: [counts.len]Region = undefined;

    for (counts, &heads) |count, *head| {
        const projection = try network.convolution(binder, &.{
            .activation = .none,
            .channels_input = features.channels,
            .channels_output = count,
            .extent = features.width,
            .kernel = 1,
            .padding = .same,
            .stride = 1,
        });

        try network.slopes_bind(binder, .{
            .channels = count,
            .offset = projection.slopes,
            .rectifier = .identity,
        });

        head.* = network.carve(.{
            .channels = count,
            .height = features.height,
            .width = features.width,
        });

        network.emit(.{ .rectified = Network.rectified_of(.{
            .input = features,
            .output = head.*,
            .projection = projection,
            .residual = null,
        }) });
    }

    detector.regions.classifiers[ending.head] = heads[0];
    detector.regions.regressors[ending.head] = heads[1];
}

fn weights_count_of() u32 {
    @setEvalBranchQuota(100_000);

    const count = Network.projection_count;
    const stem_columns = 3 * stem_kernel * stem_kernel;
    var total: u32 = count(.{ .channels = level_channels[0], .columns = stem_columns });

    for (level_channels, 0..) |channels, level| {
        total += blocks_per_level * pass_count(channels);

        if (level > 0) {
            const previous = level_channels[level - 1];

            total += previous * (filter_area + 1);
            total += count(.{ .channels = channels, .columns = previous });
        }
    }

    var input = level_channels[level_channels.len - 1];

    for (0..heads_per_kind) |step| {
        const head = heads_per_kind - 1 - step;
        const channels = lift_channels[head];
        const scores = anchors_per_cell[head];

        total += count(.{ .channels = channels, .columns = input });
        total += blocks_per_lift * pass_count(channels);
        total += count(.{ .channels = scores, .columns = channels });
        total += count(.{ .channels = scores * coordinates, .columns = channels });
        input = channels;
    }

    assert(total > 0);

    return total;
}

fn pass_count(channels: u32) u32 {
    assert(channels > 0);
    assert(channels <= program.channels_max);

    const projection = Network.projection_count(.{ .channels = channels, .columns = channels });
    const result = projection + channels * (filter_area + 1);

    assert(result > projection);

    return result;
}

const testing = std.testing;

test PalmDetector {
    try testing.expectEqual(@as(u32, 2016), PalmDetector.anchor_count);
    try testing.expectEqual(@as(u32, 24 * 24), PalmDetector.cells_of(0));
    try testing.expectEqual(@as(u32, 12 * 12), PalmDetector.cells_of(1));
    try testing.expectEqual(@as(u32, 2), level_of(0));
    try testing.expectEqual(@as(u32, 3), level_of(1));
}
