const std = @import("std");

const engine = @import("../engine.zig");
const Face = @import("../face.zig");
const Networks = @import("networks.zig");
const Tracker = @import("tracker.zig");

const GestureRecognizer = engine.GestureRecognizer;
const assert = std.debug.assert;

const Gesture = @This();

custom: ?u32,
embedding: Embedding,
label: Label,
score: f32,

pub const Centroid = Embedding;
pub const Centroids = [slot_count]?Centroid;
pub const Embedding = GestureRecognizer.Embedding;
pub const Label = GestureRecognizer.Label;

pub const Input = struct {
    centroids: *const Centroids,
    extent: Face.frame.Extent,
    landmarks: *const Tracker.Landmarks,
};

pub const Recording = struct {
    count: u32,
    elapsed: f32,
    slot: u32,
    sum: Embedding,
    waited: f32,

    pub const State = enum(u8) {
        waiting,
        recording,
        done,
        failed,
    };

    pub fn start(slot: u32) Recording {
        assert(slot < slot_count);
        assert(recording_seconds > 0);

        return .{ .count = 0, .elapsed = 0, .slot = slot, .sum = @splat(0), .waited = 0 };
    }

    pub fn add(recording: *Recording, embedding: *const Embedding) void {
        assert(recording.count <= recording_samples_max);
        assert(recording.elapsed <= recording_seconds);

        if (recording.count == recording_samples_max) return;

        const direction = unit_of(embedding) orelse return;

        for (&recording.sum, direction) |*total, value| {
            total.* += value;
        }

        recording.count += 1;
    }

    pub fn advance(recording: *Recording, interval: f32) void {
        assert(interval > 0);
        assert(interval < 1);

        if (recording.count == 0) {
            recording.waited = @min(recording.waited + interval, waiting_seconds);
        } else {
            recording.elapsed = @min(recording.elapsed + interval, recording_seconds);
        }
    }

    pub fn state(recording: *const Recording) State {
        assert(recording.waited <= waiting_seconds);
        assert(recording.elapsed <= recording_seconds);

        if (recording.count == 0) {
            if (recording.waited < waiting_seconds) return .waiting;

            return .failed;
        }

        if (recording.elapsed < recording_seconds) return .recording;
        if (recording.count < recording_samples_min) return .failed;

        return .done;
    }

    pub fn progress(recording: *const Recording) f32 {
        assert(recording.elapsed >= 0);
        assert(recording.elapsed <= recording_seconds);

        return recording.elapsed / recording_seconds;
    }

    pub fn centroid(recording: *const Recording) Centroid {
        assert(recording.state() == .done);
        assert(recording.count <= recording_samples_max);

        const result = unit_of(&recording.sum).?;

        assert(centroid_valid(&result));

        return result;
    }
};

const Pair = struct {
    first: *const Embedding,
    second: *const Embedding,
};

pub const none: Gesture = .{ .custom = null, .embedding = @splat(0), .label = .none, .score = 0 };

pub const recording_samples_max: u32 = 256;
pub const recording_samples_min: u32 = 10;
pub const recording_seconds: f32 = 2;
pub const similarity_min: f32 = 0.95;
pub const slot_count: u32 = 3;
pub const waiting_seconds: f32 = 10;
const spread_epsilon: f32 = 1e-5;

comptime {
    assert(recording_samples_min < recording_samples_max);
    assert(similarity_min > 0);
    assert(similarity_min < 1);
}

pub fn update(gesture: *Gesture, networks: *const Networks, input: Input) void {
    assert(input.extent.width > 0);
    assert(input.extent.height > 0);

    const hand = hand_of(input.landmarks, input.extent);
    const embedding = networks.embed(&hand);
    const probabilities = networks.classify(&embedding);
    var top: u32 = 0;

    for (probabilities, 0..) |probability, index| {
        if (probability > probabilities[top]) top = @intCast(index);
    }

    gesture.* = .{
        .custom = match(input.centroids, &embedding),
        .embedding = embedding,
        .label = @fromBackingInt(@as(u8, @intCast(top))),
        .score = probabilities[top],
    };

    assert(gesture.score >= 0);
    assert(gesture.score <= 1);
}

pub fn hand_of(
    landmarks: *const Tracker.Landmarks,
    extent: Face.frame.Extent,
) GestureRecognizer.Hand {
    assert(extent.width > 0);
    assert(std.math.isFinite(landmarks.points[0][0]));

    const size = extent.size();
    const width: f32 = size[0];
    const dimension: f32 = @max(size[0], size[1]);
    var result: GestureRecognizer.Hand = undefined;
    var low: [2]f32 = @splat(std.math.inf(f32));
    var high: [2]f32 = @splat(-std.math.inf(f32));

    for (landmarks.points, landmarks.depths, 0..) |point, depth, index| {
        const values = result[index * 3 ..][0..3];

        values[0] = (point[0] - landmarks.points[0][0]) / dimension;
        values[1] = (point[1] - landmarks.points[0][1]) / dimension;
        values[2] = (depth - landmarks.depths[0]) / width;

        for (&low, &high, values[0..2]) |*minimum, *maximum, value| {
            minimum.* = @min(minimum.*, value);
            maximum.* = @max(maximum.*, value);
        }
    }

    const spread = @max(high[0] - low[0], high[1] - low[1]) + spread_epsilon;

    for (&result) |*value| {
        value.* /= spread;
    }

    assert(result[0] == 0);

    return result;
}

pub fn match(centroids: *const Centroids, embedding: *const Embedding) ?u32 {
    assert(std.math.isFinite(embedding[0]));

    for (centroids) |*slot| {
        if (slot.*) |*centroid| assert(centroid_valid(centroid));
    }

    const direction = unit_of(embedding) orelse return null;
    var result: ?u32 = null;
    var best: f32 = similarity_min;

    for (centroids, 0..) |*slot, index| {
        if (slot.*) |*centroid| {
            const similarity = dot(.{ .first = &direction, .second = centroid });

            if (similarity >= best) {
                best = similarity;
                result = @intCast(index);
            }
        }
    }

    if (result) |index| assert(centroids[index] != null);

    return result;
}

pub fn unit_of(embedding: *const Embedding) ?Embedding {
    assert(std.math.isFinite(embedding[0]));

    const length: f32 = @sqrt(dot(.{ .first = embedding, .second = embedding }));

    if (!(length > 1e-6)) return null;

    var result: Embedding = undefined;

    for (&result, embedding) |*value, source| {
        value.* = source / length;
    }

    assert(@abs(dot(.{ .first = &result, .second = &result }) - 1) < 1e-3);

    return result;
}

pub fn centroid_valid(centroid: *const Centroid) bool {
    for (centroid) |value| {
        if (!std.math.isFinite(value)) return false;
        if (value < 0) return false;
    }

    const length = @sqrt(dot(.{ .first = centroid, .second = centroid }));

    assert(length >= 0);

    return @abs(length - 1) < 1e-3;
}

fn dot(pair: Pair) f32 {
    assert(std.math.isFinite(pair.first[0]));
    assert(std.math.isFinite(pair.second[0]));

    var result: f32 = 0;

    for (pair.first, pair.second) |left, right| {
        result += left * right;
    }

    assert(!std.math.isNan(result));

    return result;
}

const face_parity = @import("../testing/face_parity.zig");
const hand_parity = @import("../testing/hand_parity.zig");
const testing = std.testing;

fn landmarks_of_crop(region: *const Face.Tracker.Region) Tracker.Landmarks {
    assert(region.side > 0);
    assert(std.math.isFinite(region.center[0]));

    var output: Networks.Landmarks = .{ .coordinates = undefined, .presence = 1 };

    for (&output.coordinates, 0..) |*value, index| {
        value.* = face_parity.reference_value(&hand_parity.landmarks, @intCast(index));
    }

    return Tracker.landmarks_of(&output, region);
}

test Gesture {
    const center: Face.geometry.Point = .{ 1114, 550 };
    const region: Face.Tracker.Region = .{ .axis = .{ 1, 0 }, .center = center, .side = 352 };
    const landmarks = landmarks_of_crop(&region);
    const extent: Face.frame.Extent = .{ .height = 1080, .width = 1920 };
    const expected = hand_parity.hand_of_reference();
    const actual = hand_of(&landmarks, extent);

    for (expected, actual) |reference, value| {
        try testing.expectApproxEqAbs(reference, value, 3e-4);
    }
}

test "the gesture input stays in image axes, so turning the hand changes it" {
    const extent: Face.frame.Extent = .{ .height = 720, .width = 1280 };
    const center: Face.geometry.Point = .{ 640, 360 };
    const upright: Face.Tracker.Region = .{ .axis = .{ 1, 0 }, .center = center, .side = 300 };
    const angle: f32 = 0.5;
    const axis: Face.geometry.Point = .{ @cos(angle), @sin(angle) };
    const turned: Face.Tracker.Region = .{ .axis = axis, .center = center, .side = 300 };

    const first = hand_of(&landmarks_of_crop(&upright), extent);
    const second = hand_of(&landmarks_of_crop(&turned), extent);
    var difference: f32 = 0;

    for (first, second) |left, right| {
        difference = @max(difference, @abs(left - right));
    }

    try testing.expect(difference > 0.05);
    try testing.expectEqual(@as(f32, 0), second[0]);
}

test "a recording waits for a hand, averages unit embeddings, and refuses too few samples" {
    var recording: Recording = .start(1);
    var first: Embedding = @splat(0);
    var second: Embedding = @splat(0);

    first[0] = 3;
    second[1] = 0.5;

    for (0..4) |_| {
        recording.advance(recording_seconds / 4.0);
    }

    try testing.expectEqual(Recording.State.waiting, recording.state());
    try testing.expectEqual(@as(f32, 0), recording.progress());

    for (0..recording_samples_min) |index| {
        recording.add(if (index % 2 == 0) &first else &second);
        recording.advance(recording_seconds / 4.0);
    }

    try testing.expectEqual(Recording.State.done, recording.state());
    try testing.expectEqual(@as(f32, 1), recording.progress());

    const centroid = recording.centroid();
    const half = @sqrt(@as(f32, 0.5));

    try testing.expectApproxEqAbs(half, centroid[0], 1e-6);
    try testing.expectApproxEqAbs(half, centroid[1], 1e-6);
    try testing.expect(centroid_valid(&centroid));

    var short: Recording = .start(0);

    short.add(&first);

    for (0..4) |_| {
        short.advance(recording_seconds / 4.0);
    }

    try testing.expectEqual(Recording.State.failed, short.state());

    var absent: Recording = .start(2);

    for (0..20) |_| {
        absent.advance(waiting_seconds / 20.0);
    }

    try testing.expectEqual(Recording.State.failed, absent.state());
}

test "an embedding matches the closest taught slot above the similarity floor" {
    var centroids: Centroids = @splat(null);
    var near: Embedding = @splat(0);
    var far: Embedding = @splat(0);

    near[0] = 1;
    far[1] = 1;
    centroids[2] = near;
    centroids[0] = far;

    var probe: Embedding = @splat(0);

    probe[0] = 4;
    probe[1] = 0.4;

    try testing.expectEqual(@as(?u32, 2), match(&centroids, &probe));

    probe[0] = 0.4;
    probe[1] = 4;

    try testing.expectEqual(@as(?u32, 0), match(&centroids, &probe));

    probe[0] = 4;

    try testing.expectEqual(@as(?u32, null), match(&centroids, &probe));

    const silent: Embedding = @splat(0);

    try testing.expectEqual(@as(?u32, null), match(&centroids, &silent));
}

test "a centroid off the unit sphere is not valid, even if its length overflows" {
    var centroid: Centroid = @splat(0);

    centroid[0] = 1;

    try testing.expect(centroid_valid(&centroid));

    for ([_]f32{ 1.5, 1e30, -1, std.math.inf(f32), std.math.nan(f32) }) |value| {
        centroid[0] = value;

        try testing.expect(!centroid_valid(&centroid));
    }
}
