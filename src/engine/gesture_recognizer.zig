const std = @import("std");

const Network = @import("network.zig");
const cpu = @import("cpu.zig");
const program = @import("program.zig");
const tflite = @import("tflite.zig");

const assert = std.debug.assert;

const GestureRecognizer = @This();

classifier: Classifier,
embedder: Embedder,

pub const Hand = [coordinate_count]f32;
pub const Embedding = [embedding_count]f32;
pub const Probabilities = [label_count]f32;

pub const Label = enum(u8) {
    none,
    closed_fist,
    open_palm,
    pointing_up,
    thumb_down,
    thumb_up,
    victory,
    i_love_you,
};

pub const Embedder = struct {
    epsilon: f32,
    hidden: program.Parameters,
    normalizations: [residual_count]Normalization,
    output: program.Parameters,
    residuals: [residual_count]program.Parameters,
    skip: program.Parameters,
};

pub const Classifier = struct {
    normalization: Normalization,
    output: program.Parameters,
};

pub const Normalization = struct {
    scale: u32,
    shift: u32,
};

const Bound = struct {
    denses: u32,
    epsilons: u32,
    scales: u32,
    shifts: u32,
};

const Addition = struct {
    bound: *Bound,
    model: *const tflite.Model,
    operator: *const tflite.Operator,
};

pub const classifier_digest = "62a87ded76da05155f6a59c8babb4c537c138c25138b29450fb030e207a5c0e9";
pub const classifier_name = "canned_gesture_classifier.tflite";
pub const coordinate_count: u32 = landmark_count * 3;
pub const embedder_digest = "54abe78de1d1cd5e3cdaa0dab01db18e3ec7e09a76e7c3b5fa278572f7a60977";
pub const embedder_name = "gesture_embedder.tflite";
pub const embedding_count: u32 = 128;
pub const label_count: u32 = 8;
pub const landmark_count: u32 = 21;
pub const residual_count: u32 = 6;
const anchors = [_]u32{ 0, 1, 5, 9, 13, 17 };
const dense_count: u32 = residual_count + 3;

comptime {
    assert(std.enums.values(Label).len == label_count);
    assert(anchors.len < landmark_count);
    assert(dense_count > 2);
}

pub const weights_count = weights_count_of();

pub fn embedder_build(
    recognizer: *GestureRecognizer,
    network: *Network,
    model: *const tflite.Model,
) Network.Error!void {
    assert(model.operator_count > 0);
    assert(network.weights_used < network.weights.len);

    if (model.input_count != 3) return error.ModelMismatch;
    if (model.output_count != 1) return error.ModelMismatch;

    try Network.tensor_shape_verify(model, model.inputs[0], &.{ 1, landmark_count, 3 });
    try Network.tensor_shape_verify(model, model.outputs[0], &.{ 1, embedding_count });

    const embedder = &recognizer.embedder;
    var bound: Bound = .{ .denses = 0, .epsilons = 0, .scales = 0, .shifts = 0 };

    for (model.operators[0..model.operator_count]) |*operator| {
        switch (model.builtin(operator)) {
            .fully_connected => {
                if (bound.denses == dense_count) return error.ModelMismatch;

                const parameters = try Network.fully_connected(network, model, operator, .{
                    .activation = dense_activation(bound.denses),
                    .channels_input = dense_input(bound.denses),
                    .channels_output = embedding_count,
                });

                dense_place(embedder, bound.denses, parameters);
                bound.denses += 1;
            },
            .mul => {
                if (bound.scales == residual_count) return error.ModelMismatch;

                const scale = try vector_bind(network, model, operator);

                embedder.normalizations[bound.scales].scale = scale;
                bound.scales += 1;
            },
            .add => try embedder_add_bind(embedder, network, &.{
                .bound = &bound,
                .model = model,
                .operator = operator,
            }),
            else => {},
        }
    }

    if (bound.denses != dense_count) return error.ModelMismatch;
    if (bound.epsilons != 1) return error.ModelMismatch;
    if (bound.scales != residual_count) return error.ModelMismatch;
    if (bound.shifts != residual_count) return error.ModelMismatch;
}

fn embedder_add_bind(
    embedder: *Embedder,
    network: *Network,
    addition: *const Addition,
) Network.Error!void {
    assert(addition.operator.input_count <= tflite.inputs_max);
    assert(addition.bound.shifts <= residual_count);

    const model = addition.model;

    if (addition.operator.input_count != 2) return error.ModelMismatch;
    if (addition.operator.input(1) < 0) return error.ModelMismatch;

    const tensor: u32 = @intCast(addition.operator.input(1));

    if (model.producer(tensor) != null) return;

    const count = model.tensors[tensor].element_count();

    if (count == 1) {
        if (addition.bound.epsilons == 1) return error.ModelMismatch;

        var epsilon: [1]f32 = undefined;

        try model.floats(tensor, &epsilon);

        if (epsilon[0] <= 0) return error.ModelMismatch;

        embedder.epsilon = epsilon[0];
        addition.bound.epsilons += 1;

        return;
    }

    if (addition.bound.shifts == residual_count) return error.ModelMismatch;
    if (addition.operator.options != .activation) return error.ModelMismatch;
    if (addition.operator.options.activation != .relu) return error.ModelMismatch;

    const shift = try vector_bind(network, model, addition.operator);

    embedder.normalizations[addition.bound.shifts].shift = shift;
    addition.bound.shifts += 1;
}

pub fn classifier_build(
    recognizer: *GestureRecognizer,
    network: *Network,
    model: *const tflite.Model,
) Network.Error!void {
    assert(model.operator_count > 0);
    assert(network.weights_used < network.weights.len);

    if (model.input_count != 1) return error.ModelMismatch;
    if (model.output_count != 1) return error.ModelMismatch;
    if (model.operator_count != 4) return error.ModelMismatch;

    try Network.tensor_shape_verify(model, model.inputs[0], &.{ 1, embedding_count });
    try Network.tensor_shape_verify(model, model.outputs[0], &.{ 1, label_count });

    const operators = model.operators[0..model.operator_count];

    if (model.builtin(&operators[0]) != .mul) return error.ModelMismatch;
    if (model.builtin(&operators[1]) != .add) return error.ModelMismatch;
    if (operators[1].options != .activation) return error.ModelMismatch;
    if (operators[1].options.activation != .relu) return error.ModelMismatch;

    const scale = try vector_bind(network, model, &operators[0]);
    const shift = try vector_bind(network, model, &operators[1]);

    recognizer.classifier.normalization = .{ .scale = scale, .shift = shift };

    recognizer.classifier.output = try Network.fully_connected(network, model, &operators[2], .{
        .activation = .none,
        .channels_input = embedding_count,
        .channels_output = label_count,
    });
}

pub fn embed(
    recognizer: *const GestureRecognizer,
    weights: []const f32,
    hand: *const Hand,
) Embedding {
    assert(weights.len >= weights_count);
    assert(recognizer.embedder.epsilon > 0);

    const embedder = &recognizer.embedder;
    const normalized = hand_normalize(hand, embedder.epsilon);
    var skip: Embedding = undefined;
    var hidden: Embedding = undefined;
    var residual: Embedding = undefined;

    cpu.dense_vector(&Network.layer_of(weights, embedder.skip), &normalized, &skip);
    cpu.dense_vector(&Network.layer_of(weights, embedder.hidden), &normalized, &hidden);
    cpu.dense_vector(&Network.layer_of(weights, embedder.residuals[0]), &hidden, &residual);

    for (&residual, skip) |*value, addend| {
        value.* += addend;
    }

    for (embedder.residuals[1..], embedder.normalizations[0 .. residual_count - 1]) |dense, norm| {
        const activated = normalize(weights, norm, &residual);
        var update: Embedding = undefined;

        cpu.dense_vector(&Network.layer_of(weights, dense), &activated, &update);

        for (&residual, update) |*value, addend| {
            value.* += addend;
        }
    }

    const activated = normalize(weights, embedder.normalizations[residual_count - 1], &residual);
    var result: Embedding = undefined;

    cpu.dense_vector(&Network.layer_of(weights, embedder.output), &activated, &result);

    for (result) |value| {
        assert(value >= 0);
    }

    return result;
}

pub fn classify(
    recognizer: *const GestureRecognizer,
    weights: []const f32,
    embedding: *const Embedding,
) Probabilities {
    assert(weights.len >= weights_count);
    assert(recognizer.classifier.output.weights_count == label_count * embedding_count);

    const classifier = &recognizer.classifier;
    const activated = normalize(weights, classifier.normalization, embedding);
    var logits: Probabilities = undefined;

    cpu.dense_vector(&Network.layer_of(weights, classifier.output), &activated, &logits);

    const peak = std.mem.max(f32, &logits);
    var total: f32 = 0;
    var result: Probabilities = undefined;

    for (&result, logits) |*value, logit| {
        value.* = @exp(logit - peak);
        total += value.*;
    }

    assert(total >= 1);

    for (&result) |*value| {
        value.* /= total;
    }

    return result;
}

fn hand_normalize(hand: *const Hand, epsilon: f32) Hand {
    assert(epsilon > 0);
    assert(std.math.isFinite(hand[0]));

    var center: [3]f32 = @splat(0);

    for (anchors) |landmark| {
        for (&center, hand[landmark * 3 ..][0..3]) |*sum, value| {
            sum.* += value;
        }
    }

    for (&center) |*value| {
        value.* /= @floatFromInt(anchors.len);
    }

    var result: Hand = undefined;
    var low: [2]f32 = @splat(std.math.inf(f32));
    var high: [2]f32 = @splat(-std.math.inf(f32));

    for (0..landmark_count) |landmark| {
        const point = result[landmark * 3 ..][0..3];

        for (point, hand[landmark * 3 ..][0..3], center) |*value, source, middle| {
            value.* = source - middle;
        }

        for (&low, &high, point[0..2]) |*minimum, *maximum, value| {
            minimum.* = @min(minimum.*, value);
            maximum.* = @max(maximum.*, value);
        }
    }

    const scale = @max(high[0] - low[0], high[1] - low[1]) + epsilon;

    assert(scale > 0);

    for (&result) |*value| {
        value.* /= scale;
    }

    return result;
}

fn normalize(weights: []const f32, norm: Normalization, input: *const Embedding) Embedding {
    assert(norm.scale + embedding_count <= weights.len);
    assert(norm.shift + embedding_count <= weights.len);

    const scales = weights[norm.scale..][0..embedding_count];
    const shifts = weights[norm.shift..][0..embedding_count];
    var result: Embedding = undefined;

    for (&result, input, scales, shifts) |*value, source, scale, shift| {
        value.* = @max(source * scale + shift, 0);
    }

    return result;
}

fn vector_bind(
    network: *Network,
    model: *const tflite.Model,
    operator: *const tflite.Operator,
) Network.Error!u32 {
    assert(operator.input_count <= tflite.inputs_max);
    assert(model.operator_count > 0);

    if (operator.input_count != 2) return error.ModelMismatch;
    if (operator.input(1) < 0) return error.ModelMismatch;

    const tensor: u32 = @intCast(operator.input(1));

    if (model.producer(tensor) != null) return error.ModelMismatch;

    try Network.tensor_shape_verify(model, tensor, &.{embedding_count});

    return Network.constant_bind(network, model, tensor);
}

fn dense_activation(index: u32) tflite.Activation {
    assert(index < dense_count);

    if (index == 1) return .relu;
    if (index + 1 == dense_count) return .relu;

    return .none;
}

fn dense_input(index: u32) u32 {
    assert(index < dense_count);
    assert(coordinate_count < embedding_count);

    if (index < 2) return coordinate_count;

    return embedding_count;
}

fn dense_place(embedder: *Embedder, index: u32, parameters: program.Parameters) void {
    assert(index < dense_count);
    assert(parameters.weights_count == embedding_count * dense_input(index));

    if (index == 0) {
        embedder.skip = parameters;
    } else if (index == 1) {
        embedder.hidden = parameters;
    } else if (index + 1 == dense_count) {
        embedder.output = parameters;
    } else {
        embedder.residuals[index - 2] = parameters;
    }
}

fn weights_count_of() u32 {
    const entry = embedding_count * (coordinate_count + 1);
    const inner = embedding_count * (embedding_count + 1);
    const normalizations = (residual_count + 1) * 2 * embedding_count;
    const classifier = label_count * (embedding_count + 1);
    const total = 2 * entry + (residual_count + 1) * inner + normalizations + classifier;

    assert(total > entry);

    return total;
}

const testing = std.testing;

test GestureRecognizer {
    var hand: Hand = undefined;

    for (&hand, 0..) |*value, index| {
        value.* = @floatFromInt(index % 7);
    }

    var moved = hand;

    for (&moved) |*value| {
        value.* = value.* * 3 + 2;
    }

    const normalized = hand_normalize(&hand, 1e-5);
    const scaled = hand_normalize(&moved, 1e-5);

    for (normalized, scaled) |expected, actual| {
        try testing.expectApproxEqAbs(expected, actual, 1e-5);
    }

    try testing.expectEqual(@as(u32, 8), label_count);
}
