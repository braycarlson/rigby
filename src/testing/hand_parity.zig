const std = @import("std");

const Hand = @import("../hand.zig");
const engine = @import("../engine.zig");
const face_parity = @import("face_parity.zig");

const Allocator = std.mem.Allocator;
const Case = face_parity.Case;
const Comparison = face_parity.Comparison;
const GestureRecognizer = engine.GestureRecognizer;
const HandLandmarks = engine.HandLandmarks;
const PalmDetector = engine.PalmDetector;
const assert = std.debug.assert;
const testing = std.testing;

pub const palm: Case = .{
    .input = @embedFile("../engine/fixtures/hand_192x192.rgb"),
    .reference = @embedFile("../engine/fixtures/palm_outputs.f16"),
};

pub const landmarks: Case = .{
    .input = @embedFile("../engine/fixtures/hand_224x224.rgb"),
    .reference = @embedFile("../engine/fixtures/hand_landmarks_outputs.f16"),
};

pub const gesture: Case = .{
    .input = landmarks.reference,
    .reference = @embedFile("../engine/fixtures/gesture_outputs.f16"),
};

pub const bundle_path = "models/gesture_recognizer.task";

comptime {
    assert(palm.reference.len == PalmDetector.anchor_count * (PalmDetector.coordinates + 1) * 2);
    assert(landmarks.reference.len == (HandLandmarks.coordinate_count + 1) * 2);
    assert(gesture.reference.len == (GestureRecognizer.embedding_count + 8) * 2);
    assert(HandLandmarks.coordinate_count == GestureRecognizer.coordinate_count);
}

pub fn networks_create(allocator: Allocator, parts: u32) !*Hand.Networks {
    assert(parts >= 1);

    const bundle = try face_parity.model_read(allocator, bundle_path);
    defer allocator.free(bundle);

    const networks = try allocator.create(Hand.Networks);
    errdefer allocator.destroy(networks);

    const options: Hand.Networks.Options = .{
        .io = testing.io,
        .models = try Hand.Networks.Models.of(bundle),
        .parts = parts,
    };

    try networks.init(allocator, &options);

    assert(networks.network.weights_used > 0);

    return networks;
}

pub fn networks_destroy(networks: *Hand.Networks, allocator: Allocator) void {
    assert(networks.network.operations.count > 0);
    assert(networks.network.weights_used > 0);

    networks.deinit(allocator);
    allocator.destroy(networks);
}

pub fn palm_compare(outputs: *const PalmDetector.Outputs) Comparison {
    assert(outputs.classifiers[0].len > 0);
    assert(outputs.regressors[1].len > 0);

    const count = PalmDetector.anchor_count;
    const coordinates = PalmDetector.coordinates;
    var comparison: Comparison = .{ .difference_max = 0, .excess_max = -1 };

    for (0..count) |anchor| {
        const index: u32 = @intCast(anchor);

        for (0..coordinates) |coordinate| {
            const request: PalmDetector.Request = .{
                .coordinate = @intCast(coordinate),
                .index = index,
            };

            const position = index * coordinates + request.coordinate;
            const expected = face_parity.reference_value(&palm, position);

            face_parity.compare(&comparison, PalmDetector.coordinate(outputs, request), expected);
        }

        const expected = face_parity.reference_value(&palm, count * coordinates + index);

        face_parity.compare(&comparison, PalmDetector.score(outputs, index), expected);
    }

    return comparison;
}

pub fn landmarks_compare(outputs: *const Hand.Networks.Landmarks) Comparison {
    assert(outputs.presence >= 0);
    assert(outputs.presence <= 1);

    const count = HandLandmarks.coordinate_count;
    var comparison: Comparison = .{ .difference_max = 0, .excess_max = -1 };

    for (outputs.coordinates, 0..) |value, index| {
        const expected = face_parity.reference_value(&landmarks, @intCast(index));

        face_parity.compare(&comparison, value, expected);
    }

    const presence = face_parity.reference_value(&landmarks, count);

    face_parity.compare(&comparison, outputs.presence, presence);

    return comparison;
}

pub const Recognition = struct {
    embedding: GestureRecognizer.Embedding,
    probabilities: GestureRecognizer.Probabilities,
};

pub fn gesture_compare(recognition: *const Recognition) Comparison {
    const count = GestureRecognizer.embedding_count;
    var comparison: Comparison = .{ .difference_max = 0, .excess_max = -1 };

    for (recognition.embedding, 0..) |value, index| {
        const expected = face_parity.reference_value(&gesture, @intCast(index));

        face_parity.compare(&comparison, value, expected);
    }

    for (recognition.probabilities, 0..) |value, index| {
        const expected = face_parity.reference_value(&gesture, count + @as(u32, @intCast(index)));

        face_parity.compare(&comparison, value, expected);
    }

    assert(comparison.difference_max >= 0);
    assert(!std.math.isNan(comparison.excess_max));

    return comparison;
}

pub fn hand_of_reference() GestureRecognizer.Hand {
    const depth_scale: f32 = HandLandmarks.depth_scale;
    const extent: f32 = @floatFromInt(HandLandmarks.extent);
    var points: GestureRecognizer.Hand = undefined;

    for (&points, 0..) |*value, index| {
        const raw: f32 = face_parity.reference_value(&landmarks, @intCast(index));
        const depth = index % 3 == 2;

        value.* = raw / extent;

        if (depth) value.* /= depth_scale;
    }

    var result: GestureRecognizer.Hand = undefined;
    var low: [2]f32 = @splat(std.math.inf(f32));
    var high: [2]f32 = @splat(-std.math.inf(f32));

    for (0..GestureRecognizer.landmark_count) |landmark| {
        for (0..3) |axis| {
            const value = points[landmark * 3 + axis] - points[axis];

            result[landmark * 3 + axis] = value;

            if (axis < 2) {
                low[axis] = @min(low[axis], value);
                high[axis] = @max(high[axis], value);
            }
        }
    }

    const scale = @max(high[0] - low[0], high[1] - low[1]) + 1e-5;

    assert(scale > 0);

    for (&result) |*value| {
        value.* /= scale;
    }

    assert(result[0] == 0);

    return result;
}
