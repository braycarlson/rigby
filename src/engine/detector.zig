const std = @import("std");

const AnchorsType = @import("anchors.zig").AnchorsType;
const Network = @import("network.zig");
const program = @import("program.zig");

const Region = program.Region;
const assert = std.debug.assert;

const Detector = @This();

range: Network.Range,
regions: Regions,

pub const Regions = struct {
    classifiers: [heads_per_kind]Region,
    input: Region,
    regressors: [heads_per_kind]Region,
};

pub const Anchors = AnchorsType(.{
    .anchors_per_cell = .{ 2, 6 },
    .coordinates = 16,
    .extent = 128,
    .strides = .{ 8, 16 },
});

pub const Anchor = Anchors.Anchor;
pub const Outputs = Anchors.Outputs;
pub const Request = Anchors.Request;

const Block = struct {
    input: u32,
    output: u32,
    stride: u32,
};

const Head = struct {
    channels: u32,
    level: u32,
};

const Step = struct {
    block: Block,
    features: Region,
    level: u32,
};

const Bound = struct {
    filter: program.Parameters,
    projection: Network.Projection,
};

pub const anchors_per_cell = Anchors.anchors_per_cell;
pub const anchor_count = Anchors.anchor_count;
pub const cells_of = Anchors.cells_of;
pub const coordinate = Anchors.coordinate;
pub const coordinates = Anchors.coordinates;
pub const extent = Anchors.extent;
pub const heads_per_kind: u32 = 2;
pub const model_digest = "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f";
pub const model_name = "face_detector.tflite";
pub const score = Anchors.score;
pub const strides = Anchors.strides;

const blocks = [_]Block{
    .{ .input = 24, .output = 24, .stride = 1 },
    .{ .input = 24, .output = 28, .stride = 1 },
    .{ .input = 28, .output = 32, .stride = 2 },
    .{ .input = 32, .output = 36, .stride = 1 },
    .{ .input = 36, .output = 42, .stride = 1 },
    .{ .input = 42, .output = 48, .stride = 2 },
    .{ .input = 48, .output = 56, .stride = 1 },
    .{ .input = 56, .output = 64, .stride = 1 },
    .{ .input = 64, .output = 72, .stride = 1 },
    .{ .input = 72, .output = 80, .stride = 1 },
    .{ .input = 80, .output = 88, .stride = 1 },
    .{ .input = 88, .output = 96, .stride = 2 },
    .{ .input = 96, .output = 96, .stride = 1 },
    .{ .input = 96, .output = 96, .stride = 1 },
    .{ .input = 96, .output = 96, .stride = 1 },
    .{ .input = 96, .output = 96, .stride = 1 },
};

const head_blocks = [heads_per_kind]u32{ 10, 15 };
const stem_channels: u32 = 24;
const stem_kernel: u32 = 5;

comptime {
    assert(anchor_count == 896);
    assert(blocks[0].input == stem_channels);
    assert(blocks[head_blocks[1]].output == coordinates * anchors_per_cell[1]);
}

pub const weights_count = weights_count_of();

pub fn build(
    detector: *Detector,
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

fn layers_build(
    detector: *Detector,
    network: *Network,
    binder: *Network.Binder,
) Network.Error!void {
    assert(binder.convolutions == 0);
    assert(binder.rectifiers == 0);

    detector.regions.input = network.carve(.{ .channels = 3, .height = extent, .width = extent });

    var features = try stem(network, binder, detector.regions.input);
    var level: u32 = @divExact(extent, 2);
    var head: u32 = 0;

    for (blocks, 0..) |block, index| {
        if (block.stride == 2) level = @divExact(level, 2);

        const step: Step = .{ .block = block, .features = features, .level = level };

        features = block_emit(network, step, try block_bind(network, binder, step));

        if (head < heads_per_kind) {
            if (head_blocks[head] == index) {
                detector.regions.classifiers[head] = features;
                head += 1;
            }
        }
    }

    assert(head == heads_per_kind);

    try heads_build(detector, network, binder);
}

pub fn outputs(detector: *const Detector, activations: []const f32) Outputs {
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

fn stem(network: *Network, binder: *Network.Binder, input: Region) Network.Error!Region {
    assert(input.channels == 3);
    assert(input.width == extent);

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
        .rectifier = .relu,
    });

    const gathered = network.carve(.{ .channels = 3 * area, .height = level, .width = level });
    const output = network.carve(.{ .channels = stem_channels, .height = level, .width = level });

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

fn block_bind(network: *Network, binder: *Network.Binder, step: Step) Network.Error!Bound {
    assert(step.features.channels == step.block.input);
    assert(step.block.output >= step.block.input);

    const block = step.block;

    const filter = try network.depthwise(binder, &.{
        .channels_input = block.input,
        .channels_output = block.input,
        .extent = step.level,
        .kernel = 3,
        .padding = .same,
        .stride = block.stride,
    });

    const projection = try network.convolution(binder, &.{
        .channels_input = block.input,
        .channels_output = block.output,
        .extent = step.level,
        .kernel = 1,
        .padding = .valid,
        .stride = 1,
    });

    try network.slopes_bind(binder, .{
        .channels = block.output,
        .offset = projection.slopes,
        .rectifier = .relu,
    });

    return .{ .filter = filter, .projection = projection };
}

fn block_emit(network: *Network, step: Step, bound: Bound) Region {
    assert(step.features.channels == step.block.input);
    assert(bound.filter.weights_count == step.block.input * 9);

    const input = step.features;
    const block = step.block;

    const filtered = network.carve(.{
        .channels = block.input,
        .height = input.height,
        .width = input.width,
    });

    network.emit(.{ .depthwise = Network.depthwise_of(.{
        .input = input,
        .output = filtered,
        .parameters = bound.filter,
    }) });

    var pointwise_input = filtered;
    var residual = input;

    if (block.stride == 2) {
        const level: Network.Shape = .{
            .channels = block.input,
            .height = step.level,
            .width = step.level,
        };

        pointwise_input = network.carve(level);
        residual = network.carve(level);

        network.emit(.{ .patches = .{
            .base = undefined,
            .input = filtered,
            .kernel = 1,
            .origin = 1,
            .output = pointwise_input,
            .stride = 2,
        } });

        network.emit(.{ .pool_max = .{ .base = undefined, .input = input, .output = residual } });
    }

    const output = network.carve(.{
        .channels = block.output,
        .height = step.level,
        .width = step.level,
    });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = pointwise_input,
        .output = output,
        .projection = bound.projection,
        .residual = residual,
    }) });

    return output;
}

fn heads_build(
    detector: *Detector,
    network: *Network,
    binder: *Network.Binder,
) Network.Error!void {
    assert(detector.regions.classifiers[0].channels == blocks[head_blocks[0]].output);
    assert(detector.regions.classifiers[1].channels == blocks[head_blocks[1]].output);

    const features = detector.regions.classifiers;

    const heads = [_]Head{
        .{ .channels = anchors_per_cell[0], .level = 0 },
        .{ .channels = anchors_per_cell[1], .level = 1 },
        .{ .channels = anchors_per_cell[0] * coordinates, .level = 0 },
        .{ .channels = anchors_per_cell[1] * coordinates, .level = 1 },
    };

    for (heads, 0..) |head, index| {
        const input = features[head.level];

        const projection = try network.convolution(binder, &.{
            .channels_input = input.channels,
            .channels_output = head.channels,
            .extent = input.width,
            .kernel = 1,
            .padding = .same,
            .stride = 1,
        });

        try network.slopes_bind(binder, .{
            .channels = head.channels,
            .offset = projection.slopes,
            .rectifier = .identity,
        });

        const output = network.carve(.{
            .channels = head.channels,
            .height = input.height,
            .width = input.width,
        });

        network.emit(.{ .rectified = Network.rectified_of(.{
            .input = input,
            .output = output,
            .projection = projection,
            .residual = null,
        }) });

        if (index < heads_per_kind) {
            detector.regions.classifiers[head.level] = output;
        } else {
            detector.regions.regressors[head.level] = output;
        }
    }
}

fn weights_count_of() u32 {
    @setEvalBranchQuota(100_000);

    var total: u32 = Network.projection_count(.{
        .channels = stem_channels,
        .columns = 3 * stem_kernel * stem_kernel,
    });

    for (blocks) |block| {
        total += block.input * 9 + block.input;
        total += Network.projection_count(.{ .channels = block.output, .columns = block.input });
    }

    for (head_blocks, anchors_per_cell) |index, count| {
        const columns = blocks[index].output;

        total += Network.projection_count(.{ .channels = count, .columns = columns });
        total += Network.projection_count(.{ .channels = count * coordinates, .columns = columns });
    }

    assert(total > 0);

    return total;
}

const testing = std.testing;

test "anchor indices walk the cells of each head before the next head" {
    try testing.expectEqual(Anchor{ .cell = 0, .head = 0, .slot = 1 }, Anchor.of(1));
    try testing.expectEqual(Anchor{ .cell = 1, .head = 0, .slot = 0 }, Anchor.of(2));
    try testing.expectEqual(Anchor{ .cell = 255, .head = 0, .slot = 1 }, Anchor.of(511));
    try testing.expectEqual(Anchor{ .cell = 0, .head = 1, .slot = 0 }, Anchor.of(512));
    try testing.expectEqual(Anchor{ .cell = 0, .head = 1, .slot = 5 }, Anchor.of(517));
    try testing.expectEqual(Anchor{ .cell = 63, .head = 1, .slot = 5 }, Anchor.of(895));
}
