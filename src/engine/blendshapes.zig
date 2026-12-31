const std = @import("std");

const cpu = @import("cpu.zig");
const Mesh = @import("mesh.zig");
const Network = @import("network.zig");
const program = @import("program.zig");
const tflite = @import("tflite.zig");

const Region = program.Region;
const assert = std.debug.assert;

const Blendshapes = @This();

class_token: [features]f32,
range: Network.Range,
regions: Regions,
scale: f32,

pub const Regions = struct {
    points: Region,
    scores: Region,
    tokens: Region,
};

pub const Shape = enum(u8) {
    neutral,
    brow_down_left,
    brow_down_right,
    brow_inner_up,
    brow_outer_up_left,
    brow_outer_up_right,
    cheek_puff,
    cheek_squint_left,
    cheek_squint_right,
    eye_blink_left,
    eye_blink_right,
    eye_look_down_left,
    eye_look_down_right,
    eye_look_in_left,
    eye_look_in_right,
    eye_look_out_left,
    eye_look_out_right,
    eye_look_up_left,
    eye_look_up_right,
    eye_squint_left,
    eye_squint_right,
    eye_wide_left,
    eye_wide_right,
    jaw_forward,
    jaw_left,
    jaw_open,
    jaw_right,
    mouth_close,
    mouth_dimple_left,
    mouth_dimple_right,
    mouth_frown_left,
    mouth_frown_right,
    mouth_funnel,
    mouth_left,
    mouth_lower_down_left,
    mouth_lower_down_right,
    mouth_press_left,
    mouth_press_right,
    mouth_pucker,
    mouth_right,
    mouth_roll_lower,
    mouth_roll_upper,
    mouth_shrug_lower,
    mouth_shrug_upper,
    mouth_smile_left,
    mouth_smile_right,
    mouth_stretch_left,
    mouth_stretch_right,
    mouth_upper_up_left,
    mouth_upper_up_right,
    nose_sneer_left,
    nose_sneer_right,
};

pub const Scores = struct {
    values: [shape_count]f32,

    pub fn of(scores: *const Scores, shape: Shape) f32 {
        assert(@backingInt(shape) < shape_count);

        const result = scores.values[@backingInt(shape)];

        assert(result >= 0);
        assert(result <= 1);

        return result;
    }
};

const Scratch = struct {
    channel_hidden: Region,
    coordinates: Region,
    embedded: Region,
    features: Region,
    features_normalized: Region,
    normalized: Region,
    projected: Region,
    token_hidden: Region,
};

const Embedding = struct {
    points: Region,
    scratch: *const Scratch,
    tokens: Region,
};

const Block = struct {
    scratch: *const Scratch,
    tokens: Region,
};

const Norm = struct {
    input: Region,
    output: Region,
};

const Mlp = struct {
    hidden: Region,
    input: Region,
    stream: Region,
};

pub const landmark_subset = [_]u16{
    0,   1,   4,   5,   6,   7,   8,   10,  13,  14,  17,  21,  33,  37,  39,
    40,  46,  52,  53,  54,  55,  58,  61,  63,  65,  66,  67,  70,  78,  80,
    81,  82,  84,  87,  88,  91,  93,  95,  103, 105, 107, 109, 127, 132, 133,
    136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160,
    161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246,
    249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295,
    296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
    336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382,
    384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454,
    466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
};

pub const model_digest = "4f36dded049db18d76048567439b2a7f58f1daabc00d78bfe8f3ad396a2d2082";
pub const model_name = "face_blendshapes.tflite";
pub const shape_count: u32 = std.enums.values(Shape).len;
const block_count: u32 = 4;
const channel_hidden: u32 = 256;
const embedding_count: u32 = 96;
const features: u32 = 64;
const logit_bound: f32 = 100;
const point_count: u32 = landmark_subset.len;
const token_count: u32 = embedding_count + 1;
const token_hidden: u32 = 384;

const preprocessing = [_]tflite.Builtin{
    .mean,
    .sub,
    .mul,
    .sum,
    .sqrt,
    .mean,
    .div,
    .reshape,
    .strided_slice,
    .dequantize,
    .mul,
    .transpose,
};

comptime {
    assert(shape_count == 52);
    assert(point_count == 146);
    assert(landmark_subset[point_count - 1] < Mesh.landmark_count);
    assert(preprocessing[preprocessing.len - 2] == .mul);

    for (landmark_subset[1..], landmark_subset[0 .. point_count - 1]) |index, previous| {
        assert(index > previous);
    }
}

pub const weights_count = weights_count_of();

pub fn build(
    blendshapes: *Blendshapes,
    network: *Network,
    binder: *Network.Binder,
) Network.Error!void {
    assert(binder.model.operator_count > 0);
    assert(network.operations.count < program.operations_max);

    const model = binder.model;

    if (model.input_count != 1) return error.ModelMismatch;
    if (model.output_count != 1) return error.ModelMismatch;

    try Network.tensor_shape_verify(model, model.inputs[0], &.{ 1, point_count, 2 });
    try Network.tensor_shape_verify(model, model.outputs[0], &.{shape_count});

    blendshapes.scale = try scale_read(model);

    try class_token_read(model, &blendshapes.class_token);

    const first = network.operations.count;

    try blendshapes.layers_build(network, binder);
    try binder.finish();

    blendshapes.range = network.range_since(first);
}

pub fn input_write(
    blendshapes: *const Blendshapes,
    activations: []f32,
    landmarks: *const [Mesh.landmark_count]@Vector(2, f32),
) void {
    assert(blendshapes.scale > 0);
    assert(blendshapes.regions.points.size() == point_count * 2);
    assert(activations.len >= blendshapes.regions.points.offset + point_count * 2);

    const Point = @Vector(2, f32);
    const count: f32 = @floatFromInt(point_count);
    const points = activations[blendshapes.regions.points.offset..][0 .. point_count * 2];
    var centroid: Point = @splat(0);
    var distances: f32 = 0;

    for (landmark_subset) |index| {
        centroid += landmarks[index];
    }

    centroid /= @as(Point, @splat(count));

    for (landmark_subset) |index| {
        const offset = landmarks[index] - centroid;

        distances += @sqrt(@reduce(.Add, offset * offset));
    }

    const distance_mean: f32 = distances / count;
    const spread: f32 = @max(distance_mean, std.math.floatMin(f32));
    const scale: f32 = blendshapes.scale;

    for (landmark_subset, 0..) |index, slot| {
        const offset: Point = landmarks[index] - centroid;
        const horizontal: f32 = offset[0];
        const vertical: f32 = offset[1];

        points[slot * 2] = horizontal / spread * scale;
        points[slot * 2 + 1] = vertical / spread * scale;
    }

    const tokens = blendshapes.regions.tokens;

    @memcpy(activations[tokens.offset..][0..features], &blendshapes.class_token);
}

pub fn scores_read(blendshapes: *const Blendshapes, activations: []const f32) Scores {
    assert(blendshapes.regions.scores.size() == shape_count);
    assert(blendshapes.range.count > 0);
    assert(activations.len >= blendshapes.regions.scores.offset + shape_count);

    const logits = activations[blendshapes.regions.scores.offset..][0..shape_count];
    var result: Scores = undefined;

    for (&result.values, logits) |*score, logit| {
        score.* = cpu.activate(.sigmoid, std.math.clamp(logit, -logit_bound, logit_bound));
    }

    return result;
}

fn scale_read(model: *const tflite.Model) Network.Error!f32 {
    assert(model.operator_count > 0);
    assert(preprocessing.len < tflite.operators_max);

    if (model.operator_count <= preprocessing.len) return error.ModelMismatch;

    for (preprocessing, model.operators[0..preprocessing.len]) |kind, *operator| {
        if (model.builtin(operator) != kind) return error.ModelMismatch;
    }

    const scaling = &model.operators[preprocessing.len - 2];

    if (scaling.input_count != 2) return error.ModelMismatch;
    if (scaling.input(1) < 0) return error.ModelMismatch;

    var scale: [1]f32 = undefined;

    try model.floats(@intCast(scaling.input(1)), &scale);

    if (scale[0] <= 0) return error.ModelMismatch;

    return scale[0];
}

fn class_token_read(model: *const tflite.Model, class_token: *[features]f32) Network.Error!void {
    assert(model.operator_count > 0);
    assert(class_token.len == features);

    var found: ?*const tflite.Operator = null;

    for (model.operators[0..model.operator_count]) |*operator| {
        if (model.builtin(operator) != .concatenation) continue;
        if (found != null) return error.ModelMismatch;

        found = operator;
    }

    const joined = found orelse return error.ModelMismatch;

    if (joined.input_count != 2) return error.ModelMismatch;
    if (joined.input(0) < 0) return error.ModelMismatch;
    if (joined.output(0) < 0) return error.ModelMismatch;

    const source: u32 = @intCast(joined.input(0));
    const target: u32 = @intCast(joined.output(0));

    try Network.tensor_shape_verify(model, source, &.{ 1, 1, 1, features });
    try Network.tensor_shape_verify(model, target, &.{ 1, 1, token_count, features });
    try model.floats(source, class_token);
}

fn layers_build(
    blendshapes: *Blendshapes,
    network: *Network,
    binder: *Network.Binder,
) Network.Error!void {
    assert(binder.convolutions == 0);
    assert(binder.normalizations == 0);

    const points = network.carve(.{ .channels = point_count, .height = 1, .width = 2 });
    const tokens = network.carve(.{ .channels = token_count, .height = 1, .width = features });
    const scratch = scratch_carve(network);

    const embedding: Embedding = .{ .points = points, .scratch = &scratch, .tokens = tokens };

    try embedding_build(network, binder, embedding);

    for (0..block_count) |_| {
        try block_build(network, binder, .{ .scratch = &scratch, .tokens = tokens });
    }

    const scores = network.carve(.{ .channels = shape_count, .height = 1, .width = 1 });

    const class_token: Region = .{
        .channels = features,
        .height = 1,
        .offset = tokens.offset,
        .width = 1,
    };

    const head = try network.pointwise(binder, .{
        .activation = .none,
        .channels_input = features,
        .channels_output = shape_count,
        .plane = .{ .height = 1, .width = 1 },
    });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = class_token,
        .output = scores,
        .projection = head,
        .residual = null,
    }) });

    blendshapes.regions = .{ .points = points, .scores = scores, .tokens = tokens };
}

fn scratch_carve(network: *Network) Scratch {
    assert(network.weights.len > 0);
    assert(token_hidden > channel_hidden);

    return .{
        .channel_hidden = network.carve(.{
            .channels = channel_hidden,
            .height = 1,
            .width = token_count,
        }),
        .coordinates = network.carve(.{ .channels = 2, .height = 1, .width = embedding_count }),
        .embedded = network.carve(.{ .channels = features, .height = 1, .width = embedding_count }),
        .features = network.carve(.{ .channels = features, .height = 1, .width = token_count }),
        .features_normalized = network.carve(.{
            .channels = features,
            .height = 1,
            .width = token_count,
        }),
        .normalized = network.carve(.{ .channels = token_count, .height = 1, .width = features }),
        .projected = network.carve(.{ .channels = embedding_count, .height = 1, .width = 2 }),
        .token_hidden = network.carve(.{
            .channels = token_hidden,
            .height = 1,
            .width = features,
        }),
    };
}

fn embedding_build(
    network: *Network,
    binder: *Network.Binder,
    embedding: Embedding,
) Network.Error!void {
    assert(embedding.points.channels == point_count);
    assert(embedding.tokens.channels == token_count);

    const scratch = embedding.scratch;

    const projection = try network.pointwise(binder, .{
        .activation = .none,
        .channels_input = point_count,
        .channels_output = embedding_count,
        .plane = .{ .height = 1, .width = 2 },
    });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = embedding.points,
        .output = scratch.projected,
        .projection = projection,
        .residual = null,
    }) });

    network.emit(.{ .transpose = .{
        .base = undefined,
        .input = scratch.projected,
        .output = scratch.coordinates,
    } });

    const lift = try network.pointwise(binder, .{
        .activation = .none,
        .channels_input = 2,
        .channels_output = features,
        .plane = .{ .height = 1, .width = embedding_count },
    });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = scratch.coordinates,
        .output = scratch.embedded,
        .projection = lift,
        .residual = null,
    }) });

    const embedded = embedding.tokens.slice(.{ .count = embedding_count, .first = 1 });

    network.emit(.{ .transpose = .{
        .base = undefined,
        .input = scratch.embedded,
        .output = embedded,
    } });
}

fn block_build(network: *Network, binder: *Network.Binder, block: Block) Network.Error!void {
    assert(block.tokens.channels == token_count);
    assert(block.scratch.features.channels == features);

    const scratch = block.scratch;
    const tokens = block.tokens;

    try norm_build(network, binder, .{ .input = tokens, .output = scratch.normalized });

    try mlp_build(network, binder, .{
        .hidden = scratch.token_hidden,
        .input = scratch.normalized,
        .stream = tokens,
    });

    try norm_build(network, binder, .{ .input = tokens, .output = scratch.normalized });

    network.emit(.{ .transpose = .{
        .base = undefined,
        .input = scratch.normalized,
        .output = scratch.features_normalized,
    } });

    network.emit(.{ .transpose = .{
        .base = undefined,
        .input = tokens,
        .output = scratch.features,
    } });

    try mlp_build(network, binder, .{
        .hidden = scratch.channel_hidden,
        .input = scratch.features_normalized,
        .stream = scratch.features,
    });

    network.emit(.{ .transpose = .{
        .base = undefined,
        .input = scratch.features,
        .output = tokens,
    } });
}

fn norm_build(network: *Network, binder: *Network.Binder, norm: Norm) Network.Error!void {
    assert(norm.input.size() == norm.output.size());
    assert(norm.input.plane_size() == features);

    const normalization = try network.layer_norm(binder, features);

    network.emit(.{ .layer_norm = .{
        .axis = @backingInt(program.NormAxis.plane),
        .beta = 0,
        .beta_present = 0,
        .epsilon = normalization.epsilon,
        .gamma = normalization.gamma,
        .input = norm.input,
        .output = norm.output,
    } });
}

fn mlp_build(network: *Network, binder: *Network.Binder, mlp: Mlp) Network.Error!void {
    assert(mlp.input.size() == mlp.stream.size());
    assert(mlp.hidden.same_plane(mlp.input.plane()));

    const plane = mlp.input.plane();

    const expand = try network.pointwise(binder, .{
        .activation = .relu,
        .channels_input = mlp.input.channels,
        .channels_output = mlp.hidden.channels,
        .plane = plane,
    });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = mlp.input,
        .output = mlp.hidden,
        .projection = expand,
        .residual = null,
    }) });

    const contract = try network.pointwise(binder, .{
        .activation = .none,
        .channels_input = mlp.hidden.channels,
        .channels_output = mlp.stream.channels,
        .plane = plane,
    });

    network.emit(.{ .rectified = Network.rectified_of(.{
        .input = mlp.hidden,
        .output = mlp.stream,
        .projection = contract,
        .residual = mlp.stream,
    }) });
}

fn weights_count_of() u32 {
    const count = Network.projection_count;
    const project = count(.{ .channels = embedding_count, .columns = point_count });
    const lift = count(.{ .channels = features, .columns = 2 });
    const token_expand = count(.{ .channels = token_hidden, .columns = token_count });
    const token_contract = count(.{ .channels = token_count, .columns = token_hidden });
    const channel_expand = count(.{ .channels = channel_hidden, .columns = features });
    const channel_contract = count(.{ .channels = features, .columns = channel_hidden });
    const head = count(.{ .channels = shape_count, .columns = features });
    const block = token_expand + token_contract + channel_expand + channel_contract + 2 * features;
    const total = project + lift + block_count * block + head;

    assert(total > block);

    return total;
}

const testing = std.testing;

test Blendshapes {
    var activations: [point_count * 2 + token_count * features]f32 = undefined;
    var landmarks: [Mesh.landmark_count]@Vector(2, f32) = undefined;
    var prng = std.Random.DefaultPrng.init(0xb1e4);
    const random = prng.random();

    for (&landmarks) |*point| {
        point.* = .{ random.float(f32) * 300 + 100, random.float(f32) * 200 + 50 };
    }

    const blendshapes: Blendshapes = .{
        .class_token = @splat(0.25),
        .range = .{ .count = 1, .first = 0 },
        .regions = .{
            .points = .{ .channels = point_count, .height = 1, .offset = 0, .width = 2 },
            .scores = .{ .channels = shape_count, .height = 1, .offset = 0, .width = 1 },
            .tokens = .{
                .channels = token_count,
                .height = 1,
                .offset = point_count * 2,
                .width = features,
            },
        },
        .scale = 0.5,
    };

    blendshapes.input_write(&activations, &landmarks);

    var centroid: [2]f64 = .{ 0, 0 };
    var spread: f64 = 0;

    for (0..point_count) |slot| {
        const horizontal: f64 = activations[slot * 2];
        const vertical: f64 = activations[slot * 2 + 1];

        centroid[0] += horizontal;
        centroid[1] += vertical;
        spread += @sqrt(horizontal * horizontal + vertical * vertical);
    }

    const count: f64 = @floatFromInt(point_count);
    const spread_mean: f64 = spread / count;

    try testing.expectApproxEqAbs(@as(f64, 0), centroid[0] / count, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0), centroid[1] / count, 1e-6);
    try testing.expectApproxEqAbs(@as(f64, 0.5), spread_mean, 1e-6);
    try testing.expectEqual(@as(f32, 0.25), activations[point_count * 2 + features - 1]);
}

test "the input ignores where the face is and how large it is" {
    var activations: [point_count * 2 + token_count * features]f32 = undefined;
    var moved: [activations.len]f32 = undefined;
    var landmarks: [Mesh.landmark_count]@Vector(2, f32) = undefined;
    var shifted: [Mesh.landmark_count]@Vector(2, f32) = undefined;
    var prng = std.Random.DefaultPrng.init(0x5ca1);
    const random = prng.random();

    for (&landmarks, &shifted) |*point, *other| {
        point.* = .{ random.float(f32) * 300 + 100, random.float(f32) * 200 + 50 };
        other.* = point.* * @as(@Vector(2, f32), @splat(2.5)) + @Vector(2, f32){ -40, 90 };
    }

    const blendshapes: Blendshapes = .{
        .class_token = @splat(0),
        .range = .{ .count = 1, .first = 0 },
        .regions = .{
            .points = .{ .channels = point_count, .height = 1, .offset = 0, .width = 2 },
            .scores = .{ .channels = shape_count, .height = 1, .offset = 0, .width = 1 },
            .tokens = .{
                .channels = token_count,
                .height = 1,
                .offset = point_count * 2,
                .width = features,
            },
        },
        .scale = 0.5,
    };

    blendshapes.input_write(&activations, &landmarks);
    blendshapes.input_write(&moved, &shifted);

    for (activations[0 .. point_count * 2], moved[0 .. point_count * 2]) |original, other| {
        try testing.expectApproxEqAbs(original, other, 1e-5);
    }
}
