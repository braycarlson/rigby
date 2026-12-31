const std = @import("std");

const engine = @import("../engine.zig");
const Face = @import("../face.zig");
const Networks = @import("networks.zig");

const Filter = Face.Tracker.Filter;
const HandLandmarks = engine.HandLandmarks;
const PalmDetector = engine.PalmDetector;
const Point = Face.geometry.Point;
const Region = Face.Tracker.Region;
const Smoothing = Face.Tracker.Smoothing;
const assert = std.debug.assert;
const frame = Face.frame;
const geometry = Face.geometry;

const Tracker = @This();

age: u32,
filters: [landmark_count * 3]Filter,
found: bool,
fresh: bool,
interval: f32,
region: Region,
smoothed: Landmarks,
stride: u32,
workers: *engine.Workers,

pub const Error = Networks.Error;

pub const Decoder = Face.DecoderType(PalmDetector);

pub const Landmarks = struct {
    depths: [landmark_count]f32,
    points: [landmark_count]Point,
};

pub const detection_interval: u32 = 3;
pub const landmark_count: u32 = HandLandmarks.landmark_count;
pub const landmarks_rate: f32 = 15;
pub const palm_scale: f32 = 2.6;
pub const palm_shift: f32 = -0.5;
pub const presence_min: f32 = 0.5;
pub const region_scale: f32 = 2;
pub const region_shift: f32 = -0.1;
pub const side_min: f32 = 16;
pub const smoothing_beta: f32 = 80;
pub const smoothing_cutoff_derivative: f32 = 1;
pub const smoothing_cutoff_min: f32 = 0.05;
const knuckle_index: u32 = 5;
const knuckle_middle: u32 = 9;
const knuckle_ring: u32 = 13;
const palm_keypoint_middle: u32 = 2;
const palm_keypoint_wrist: u32 = 0;
const partial = [_]u32{ 0, 1, 2, 3, 5, 6, 9, 10, 13, 14, 17, 18 };
const wrist: u32 = 0;

comptime {
    assert(Decoder.keypoint_count == 7);
    assert(palm_scale > region_scale);
    assert(partial.len < landmark_count);
}

pub fn reset(tracker: *Tracker, interval: f32) void {
    assert(interval > 0);
    assert(interval < 1);

    tracker.age = detection_interval;
    tracker.found = false;
    tracker.fresh = false;
    tracker.interval = interval;
    tracker.region = .{ .axis = .{ 1, 0 }, .center = geometry.zero, .side = side_min };

    const period: f32 = 1.0 / landmarks_rate;

    tracker.stride = @intFromFloat(@max(1, @round(period / interval)));

    assert(tracker.stride >= 1);
}

pub fn update(tracker: *Tracker, networks: *Networks, source: *const frame.Frame) Error!void {
    assert(source.bytes.len == source.extent.bytes());
    assert(tracker.stride >= 1);

    tracker.fresh = false;
    tracker.age +|= 1;

    if (tracker.found) {
        if (tracker.age < tracker.stride) return;

        return tracker.landmarks_update(networks, source);
    }

    if (tracker.age < detection_interval) return;

    tracker.age = 0;

    var palm: Decoder.Detection = undefined;

    if (!try tracker.detect(networks, source, &palm)) return;

    tracker.region = region_of_palm(&palm);
    try tracker.landmarks_update(networks, source);
}

fn detect(
    tracker: *const Tracker,
    networks: *Networks,
    source: *const frame.Frame,
    found: *Decoder.Detection,
) Error!bool {
    assert(source.bytes.len == source.extent.bytes());
    assert(!tracker.found);

    const window = Decoder.Window.letterbox(source.extent);

    const planes: frame.Planes = .{
        .data = networks.palm_input(),
        .gain = 1,
        .offset = 0,
        .side = PalmDetector.extent,
    };

    frame.planes_write_parallel(source, &window.sampler(), &planes, tracker.workers);

    const outputs = try networks.detect();
    const palm = Decoder.best(&outputs, &window) orelse return false;

    found.* = palm;

    return true;
}

fn landmarks_update(
    tracker: *Tracker,
    networks: *Networks,
    source: *const frame.Frame,
) Error!void {
    assert(tracker.region.side >= side_min);
    assert(source.extent.width > 0);

    const side = HandLandmarks.extent;
    const sampler = tracker.region.sampler(side);
    const input = networks.landmarks_input();
    const planes: frame.Planes = .{ .data = input, .gain = 1, .offset = 0, .side = side };

    tracker.age = 0;
    frame.planes_write_parallel(source, &sampler, &planes, tracker.workers);

    const output = try networks.landmarks_run();

    if (output.presence < presence_min) {
        tracker.found = false;

        return;
    }

    const raw = landmarks_of(&output, &tracker.region);
    const first = !tracker.found;

    tracker.region = region_of_landmarks(&raw.points);
    tracker.smooth(&raw, first);
    tracker.found = true;
    tracker.fresh = true;
}

pub fn landmarks_of(output: *const Networks.Landmarks, region: *const Region) Landmarks {
    assert(output.presence >= presence_min);
    assert(region.side >= side_min);

    const side: f32 = @floatFromInt(HandLandmarks.extent);
    const sampler = region.sampler(HandLandmarks.extent);
    const depth_unit: f32 = side * HandLandmarks.depth_scale;
    const depth_scale: f32 = region.side / depth_unit;
    var result: Landmarks = undefined;

    for (&result.points, &result.depths, 0..) |*point, *depth, index| {
        const values = output.coordinates[index * 3 ..][0..3];

        point.* = sampler.at(.{ values[0], values[1] });
        depth.* = values[2] * depth_scale;
    }

    assert(std.math.isFinite(result.points[wrist][0]));

    return result;
}

fn smooth(tracker: *Tracker, raw: *const Landmarks, first: bool) void {
    assert(tracker.region.side >= side_min);
    assert(tracker.stride >= 1);

    const stride: f32 = @floatFromInt(tracker.stride);
    const side: f32 = tracker.region.side;

    const smoothing: Smoothing = .{
        .beta = smoothing_beta,
        .cutoff_derivative = smoothing_cutoff_derivative,
        .cutoff_min = smoothing_cutoff_min,
        .interval = tracker.interval * stride,
        .scale = side / region_scale,
    };

    for (0..landmark_count) |index| {
        const filters = tracker.filters[index * 3 ..][0..3];
        const samples = [3]f32{ raw.points[index][0], raw.points[index][1], raw.depths[index] };
        var values: [3]f32 = undefined;

        for (filters, samples, &values) |*filter, sample, *value| {
            if (first) {
                filter.reset(sample);
                value.* = sample;
            } else {
                value.* = filter.step(sample, &smoothing);
            }
        }

        tracker.smoothed.points[index] = .{ values[0], values[1] };
        tracker.smoothed.depths[index] = values[2];
    }
}

pub fn region_of_palm(palm: *const Decoder.Detection) Region {
    assert(palm.score >= Decoder.score_min);
    assert(palm.box.high[0] >= palm.box.low[0]);

    const up = direction_of(.{
        .first = palm.keypoints[palm_keypoint_wrist],
        .second = palm.keypoints[palm_keypoint_middle],
    });

    const axis = geometry.perpendicular(up);
    const normal = geometry.perpendicular(axis);
    const size = palm.box.size();
    const shift = normal * geometry.splat(palm_shift * size[1]);
    const side = @max(@max(size[0], size[1]) * palm_scale, side_min);
    const result: Region = .{ .axis = axis, .center = palm.box.center() + shift, .side = side };

    assert(result.side >= side_min);

    return result;
}

pub fn region_of_landmarks(points: *const [landmark_count]Point) Region {
    assert(std.math.isFinite(points[wrist][0]));
    assert(std.math.isFinite(points[knuckle_middle][1]));

    const knuckles = (points[knuckle_index] + points[knuckle_ring]) * geometry.half;
    const target = (knuckles + points[knuckle_middle]) * geometry.half;
    const up = direction_of(.{ .first = points[wrist], .second = target });
    const axis = geometry.perpendicular(up);
    const normal = geometry.perpendicular(axis);
    var high: Point = @splat(-std.math.floatMax(f32));
    var low: Point = @splat(std.math.floatMax(f32));

    for (partial) |index| {
        const projected: Point = .{
            geometry.dot(.{ .first = points[index], .second = axis }),
            geometry.dot(.{ .first = points[index], .second = normal }),
        };

        high = @max(high, projected);
        low = @min(low, projected);
    }

    const middle = (high + low) * geometry.half;
    const extent = high - low;
    const center = axis * geometry.splat(middle[0]) + normal * geometry.splat(middle[1]);
    const shift = normal * geometry.splat(region_shift * extent[1]);
    const side = @max(@max(extent[0], extent[1]) * region_scale, side_min);
    const result: Region = .{ .axis = axis, .center = center + shift, .side = side };

    assert(result.side >= side_min);

    return result;
}

fn direction_of(pair: geometry.Pair) Point {
    assert(std.math.isFinite(pair.first[0]));
    assert(std.math.isFinite(pair.second[0]));

    const offset = pair.second - pair.first;

    if (geometry.norm(offset) < 1e-3) return .{ 0, -1 };

    return geometry.unit(offset);
}

const testing = std.testing;

fn rotated(point: Point, angle: f32) Point {
    assert(std.math.isFinite(angle));
    assert(std.math.isFinite(point[0]));

    const cosine = @cos(angle);
    const sine = @sin(angle);

    return .{ cosine * point[0] - sine * point[1], sine * point[0] + cosine * point[1] };
}

fn palm_upright() Decoder.Detection {
    var result: Decoder.Detection = .{
        .box = .{ .high = .{ 140, 260 }, .low = .{ 60, 200 } },
        .keypoints = @splat(.{ 100, 230 }),
        .score = 0.9,
    };

    result.keypoints[palm_keypoint_wrist] = .{ 100, 255 };
    result.keypoints[palm_keypoint_middle] = .{ 100, 205 };

    return result;
}

test Tracker {
    var tracker: Tracker = undefined;

    tracker.reset(1.0 / 30.0);

    try testing.expect(!tracker.found);
    try testing.expectEqual(@as(u32, 2), tracker.stride);

    tracker.reset(1.0 / 15.0);

    try testing.expectEqual(@as(u32, 1), tracker.stride);

    const palm = palm_upright();
    const region = region_of_palm(&palm);

    try testing.expectApproxEqAbs(@as(f32, 80 * palm_scale), region.side, 1e-4);
}

test "an upright palm crops a square 2.6 times its long side, shifted half its height up" {
    const palm = palm_upright();
    const region = region_of_palm(&palm);

    try testing.expectApproxEqAbs(@as(f32, 1), region.axis[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0), region.axis[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 100), region.center[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 230 - 30), region.center[1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 80 * 2.6), region.side, 1e-4);
}

test "turning the palm's keypoints turns the crop axis by the same angle" {
    const upright = palm_upright();
    const pivot = upright.box.center();

    for ([_]f32{ -2.5, -1.0, 0.3, 1.2, 3.0 }) |angle| {
        var palm = upright;

        for (&palm.keypoints, upright.keypoints) |*keypoint, original| {
            keypoint.* = pivot + rotated(original - pivot, angle);
        }

        const region = region_of_palm(&palm);
        const shift = rotated(.{ 0, -30 }, angle);

        try testing.expectApproxEqAbs(@cos(angle), region.axis[0], 1e-5);
        try testing.expectApproxEqAbs(@sin(angle), region.axis[1], 1e-5);
        try testing.expectApproxEqAbs(pivot[0] + shift[0], region.center[0], 1e-3);
        try testing.expectApproxEqAbs(pivot[1] + shift[1], region.center[1], 1e-3);
        try testing.expectApproxEqAbs(@as(f32, 80 * 2.6), region.side, 1e-3);
    }
}

fn hand_upright() [landmark_count]Point {
    var points: [landmark_count]Point = undefined;

    for (&points, 0..) |*point, index| {
        const finger: f32 = @floatFromInt(@divFloor(index + 3, 4));
        const joint: f32 = @floatFromInt((index + 3) % 4);

        point.* = .{ 60 + 20 * finger, 300 - 25 * joint - 40 };
    }

    points[wrist] = .{ 120, 320 };

    return points;
}

test "a turned hand gives the same crop, turned about the same pivot" {
    const upright = hand_upright();
    const reference = region_of_landmarks(&upright);
    const pivot: Point = .{ 640, 360 };

    for ([_]f32{ -3.0, -0.7, 0.4, 1.9, 2.8 }) |angle| {
        var points: [landmark_count]Point = undefined;

        for (&points, upright) |*point, original| {
            point.* = pivot + rotated(original - pivot, angle);
        }

        const region = region_of_landmarks(&points);
        const center = pivot + rotated(reference.center - pivot, angle);
        const axis = rotated(reference.axis, angle);

        try testing.expectApproxEqAbs(axis[0], region.axis[0], 1e-4);
        try testing.expectApproxEqAbs(axis[1], region.axis[1], 1e-4);
        try testing.expectApproxEqAbs(center[0], region.center[0], 2e-2);
        try testing.expectApproxEqAbs(center[1], region.center[1], 2e-2);
        try testing.expectApproxEqAbs(reference.side, region.side, 2e-2);
    }
}

test "the landmark crop covers the hand twice over and keeps the fingers above the wrist" {
    const points = hand_upright();
    const region = region_of_landmarks(&points);
    const sampler = region.sampler(HandLandmarks.extent);
    const extent: f32 = @floatFromInt(HandLandmarks.extent);
    const top_left = sampler.at(.{ 0, 0 });
    const bottom_right = sampler.at(.{ extent, extent });

    try testing.expectApproxEqAbs(@as(f32, 1), region.axis[0], 1e-6);

    for (partial) |index| {
        try testing.expect(points[index][0] > top_left[0]);
        try testing.expect(points[index][1] > top_left[1]);
        try testing.expect(points[index][0] < bottom_right[0]);
        try testing.expect(points[index][1] < bottom_right[1]);
    }

    try testing.expect(sampler.at(.{ extent / 2, 0 })[1] < points[12][1]);
}

test "a degenerate palm with coincident keypoints still crops upright" {
    var palm = palm_upright();

    palm.keypoints[palm_keypoint_middle] = palm.keypoints[palm_keypoint_wrist];

    const region = region_of_palm(&palm);

    try testing.expectEqual(Point{ 1, 0 }, region.axis);
    try testing.expect(region.side >= side_min);
}
