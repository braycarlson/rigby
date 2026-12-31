const std = @import("std");

const detection = @import("detection.zig");
const engine = @import("../engine.zig");
const frame = @import("frame.zig");
const geometry = @import("geometry.zig");
const landmarks = @import("landmarks.zig");
const Networks = @import("networks.zig");

const Box = geometry.Box;
const Landmarks = landmarks.Landmarks;
const Point = geometry.Point;
const assert = std.debug.assert;

const Tracker = @This();

box: Box,
detection_age: u32,
filters: [landmarks.count * 3]Filter,
found: bool,
interval: f32,
landmarks_found: bool,
region: Region,
smoothed: Landmarks,
tracked: bool,
workers: *engine.Workers,

pub const Error = Networks.Error;

pub const Region = struct {
    axis: Point,
    center: Point,
    side: f32,

    pub fn of_detection(found: *const detection.Detection) Region {
        assert(found.score >= detection.score_min);
        assert(found.box.high[0] > found.box.low[0]);

        const size = found.box.size();
        const eyes = found.keypoints[1] - found.keypoints[0];
        const axis = if (geometry.norm(eyes) > 0) geometry.unit(eyes) else Point{ 1, 0 };

        const result: Region = .{
            .axis = axis,
            .center = found.box.center(),
            .side = @max(size[0], size[1]) * region_scale,
        };

        assert(result.side > 0);

        return result;
    }

    pub fn of_landmarks(marks: *const Landmarks) Region {
        assert(std.math.isFinite(marks.points[0][0]));
        assert(marks.points.len == landmarks.count);

        const axis = marks.axis();
        const normal = geometry.perpendicular(axis);
        var high: Point = @splat(-std.math.floatMax(f32));
        var low: Point = @splat(std.math.floatMax(f32));

        for (marks.points) |point| {
            const projected: Point = .{
                geometry.dot(.{ .first = point, .second = axis }),
                geometry.dot(.{ .first = point, .second = normal }),
            };

            high = @max(high, projected);
            low = @min(low, projected);
        }

        const middle = (high + low) * geometry.half;
        const extent = high - low;
        const center = axis * geometry.splat(middle[0]) + normal * geometry.splat(middle[1]);
        const side = @max(extent[0], extent[1]) * region_scale;
        const result: Region = .{ .axis = axis, .center = center, .side = side };

        assert(result.side > 0);

        return result;
    }

    pub fn sampler(region: *const Region, extent: u32) frame.Sampler {
        assert(region.side > 0);
        assert(@abs(geometry.norm(region.axis) - 1) < 1e-3);
        assert(extent > 0);

        const side: f32 = @floatFromInt(extent);
        const pixel: f32 = region.side / side;
        const normal = geometry.perpendicular(region.axis);
        const corner = (region.axis + normal) * geometry.splat(region.side * 0.5);

        return .{
            .origin = region.center - corner,
            .step_column = region.axis * geometry.splat(pixel),
            .step_row = normal * geometry.splat(pixel),
        };
    }
};

pub const Filter = struct {
    derivative: f32,
    value: f32,

    pub fn reset(filter: *Filter, value: f32) void {
        assert(std.math.isFinite(value));
        assert(@sizeOf(Filter) == 8);

        filter.* = .{ .derivative = 0, .value = value };
    }

    pub fn step(filter: *Filter, sample: f32, smoothing: *const Smoothing) f32 {
        assert(std.math.isFinite(sample));
        assert(smoothing.interval > 0);

        const rate: f32 = (sample - filter.value) / smoothing.interval;
        const blend = smoothing.alpha(smoothing.cutoff_derivative);

        filter.derivative += blend * (rate - filter.derivative);

        const speed: f32 = @abs(filter.derivative) / smoothing.scale;
        const cutoff = smoothing.cutoff_min + smoothing.beta * speed;

        filter.value += smoothing.alpha(cutoff) * (sample - filter.value);

        assert(std.math.isFinite(filter.value));

        return filter.value;
    }
};

pub const Smoothing = struct {
    beta: f32,
    cutoff_derivative: f32,
    cutoff_min: f32,
    interval: f32,
    scale: f32,

    pub fn alpha(smoothing: *const Smoothing, cutoff: f32) f32 {
        assert(cutoff > 0);
        assert(smoothing.interval > 0);

        const constant: f32 = 1.0 / (2 * std.math.pi * cutoff);
        const ratio: f32 = constant / smoothing.interval;
        const result: f32 = 1.0 / (1 + ratio);

        assert(result > 0);
        assert(result < 1);

        return result;
    }
};

pub const Needs = struct {
    landmarks: bool,
};

const Attempt = struct {
    found: *detection.Detection,
    window: *const detection.Window,
};

const Pass = struct {
    fresh: bool,
    smoothing: *const Smoothing,
};

pub const detection_interval_box: u32 = 3;
pub const detection_interval_tracked: u32 = 30;
pub const presence_min: f32 = 0.5;
pub const region_scale: f32 = 1.5;
pub const smoothing_beta: f32 = 20;
pub const smoothing_cutoff_derivative: f32 = 1;
pub const smoothing_cutoff_min: f32 = 1;

comptime {
    assert(detection_interval_box < detection_interval_tracked);
    assert(region_scale > 1);
}

pub fn reset(tracker: *Tracker, interval: f32) void {
    assert(interval > 0);
    assert(interval < 1);

    tracker.box = .{ .high = geometry.zero, .low = geometry.zero };
    tracker.detection_age = 0;
    tracker.found = false;
    tracker.interval = interval;
    tracker.landmarks_found = false;
    tracker.region = .{ .axis = .{ 1, 0 }, .center = geometry.zero, .side = 1 };
    tracker.tracked = false;
}

pub fn update(
    tracker: *Tracker,
    networks: *Networks,
    source: *const frame.Frame,
    needs: Needs,
) Error!void {
    assert(source.bytes.len == source.extent.bytes());
    assert(tracker.interval > 0);

    tracker.detection_age +|= 1;

    if (needs.landmarks) {
        try tracker.track(networks, source);
    } else {
        try tracker.box_track(networks, source);
    }

    if (tracker.landmarks_found) assert(tracker.found);
}

fn box_track(tracker: *Tracker, networks: *Networks, source: *const frame.Frame) Error!void {
    assert(source.extent.width > 0);
    assert(tracker.detection_age > 0);

    tracker.landmarks_found = false;
    tracker.tracked = false;

    if (tracker.found) {
        if (tracker.detection_age < detection_interval_box) return;
    }

    tracker.detection_age = 0;

    var found: detection.Detection = undefined;

    if (tracker.found) {
        const window = detection.window_near(source.extent, &tracker.box);

        if (try tracker.detect_in(networks, source, .{ .found = &found, .window = &window })) {
            tracker.box = found.box;

            return;
        }
    }

    tracker.found = try tracker.search(networks, source, &found);

    if (tracker.found) tracker.box = found.box;
}

fn track(tracker: *Tracker, networks: *Networks, source: *const frame.Frame) Error!void {
    assert(source.extent.height > 0);
    assert(tracker.detection_age > 0);

    var fresh = false;

    if (tracker.tracked) {
        if (tracker.detection_age >= detection_interval_tracked) {
            fresh = try tracker.confirm(networks, source);
        }
    } else {
        fresh = try tracker.seed(networks, source);
    }

    if (!tracker.tracked) {
        tracker.found = false;
        tracker.landmarks_found = false;

        return;
    }

    try tracker.landmarks_update(networks, source, fresh);
}

fn seed(tracker: *Tracker, networks: *Networks, source: *const frame.Frame) Error!bool {
    assert(!tracker.tracked);
    assert(source.extent.width > 0);

    var found: detection.Detection = undefined;

    tracker.detection_age = 0;

    if (!try tracker.search(networks, source, &found)) return false;

    tracker.region = Region.of_detection(&found);
    tracker.tracked = true;

    return true;
}

fn confirm(tracker: *Tracker, networks: *Networks, source: *const frame.Frame) Error!bool {
    assert(tracker.tracked);
    assert(tracker.found);

    const window = detection.window_near(source.extent, &tracker.box);
    const outputs = try tracker.detect(networks, source, &window);

    tracker.detection_age = 0;

    if (detection.confirms(&outputs, &window, &tracker.box)) return false;

    const found = detection.best(&outputs, &window) orelse return false;

    tracker.region = Region.of_detection(&found);

    return true;
}

fn search(
    tracker: *const Tracker,
    networks: *Networks,
    source: *const frame.Frame,
    found: *detection.Detection,
) Error!bool {
    assert(source.bytes.len == source.extent.bytes());
    assert(source.extent.width > 0);

    const windows = detection.windows_of(source.extent);
    var candidate: detection.Detection = undefined;
    var result = false;

    for (windows.slice()) |*window| {
        const attempt: Attempt = .{ .found = &candidate, .window = window };

        if (!try tracker.detect_in(networks, source, attempt)) continue;

        if (result) {
            if (candidate.score <= found.score) continue;
        }

        found.* = candidate;
        result = true;
    }

    if (result) assert(found.score >= detection.score_min);

    return result;
}

fn detect_in(
    tracker: *const Tracker,
    networks: *Networks,
    source: *const frame.Frame,
    attempt: Attempt,
) Error!bool {
    assert(attempt.window.scale > 0);
    assert(source.extent.width > 0);

    const outputs = try tracker.detect(networks, source, attempt.window);
    const found = detection.best(&outputs, attempt.window) orelse return false;

    attempt.found.* = found;

    return true;
}

fn detect(
    tracker: *const Tracker,
    networks: *Networks,
    source: *const frame.Frame,
    window: *const detection.Window,
) Error!engine.Detector.Outputs {
    assert(window.scale > 0);
    assert(source.bytes.len == source.extent.bytes());

    const planes: frame.Planes = .{
        .data = networks.detector_input(),
        .gain = 2,
        .offset = -1,
        .side = engine.Detector.extent,
    };

    frame.planes_write_parallel(source, &window.sampler(), &planes, tracker.workers);

    return networks.detect();
}

fn landmarks_update(
    tracker: *Tracker,
    networks: *Networks,
    source: *const frame.Frame,
    fresh: bool,
) Error!void {
    assert(tracker.tracked);
    assert(tracker.region.side > 0);

    const sampler = tracker.region.sampler(engine.Mesh.extent);
    const input = networks.mesh_input();
    const side = engine.Mesh.extent;
    const planes: frame.Planes = .{ .data = input, .gain = 1, .offset = 0, .side = side };

    frame.planes_write_parallel(source, &sampler, &planes, tracker.workers);

    const output = try networks.landmarks();
    const presence = engine.cpu.activate(.sigmoid, std.math.clamp(output.presence, -100, 100));

    if (presence < presence_min) {
        tracker.tracked = false;
        tracker.found = false;
        tracker.landmarks_found = false;

        return;
    }

    var raw: Landmarks = undefined;
    const extent: f32 = @floatFromInt(side);
    const depth_scale: f32 = tracker.region.side / extent;

    for (&raw.points, &raw.depths, 0..) |*point, *depth, index| {
        const values = output.coordinates[index * 3 ..][0..3];

        point.* = sampler.at(.{ values[0], values[1] });
        depth.* = values[2] * depth_scale;
    }

    const smoothing: Smoothing = .{
        .beta = smoothing_beta,
        .cutoff_derivative = smoothing_cutoff_derivative,
        .cutoff_min = smoothing_cutoff_min,
        .interval = tracker.interval,
        .scale = tracker.region.side,
    };

    tracker.smooth(&raw, .{ .fresh = fresh, .smoothing = &smoothing });
    tracker.region = Region.of_landmarks(&raw);
    tracker.found = true;
    tracker.landmarks_found = true;

    var oval: [landmarks.face_oval.len]Point = undefined;

    tracker.smoothed.gather(&landmarks.face_oval, &oval);
    tracker.box = Box.of_points(&oval);
}

fn smooth(tracker: *Tracker, raw: *const Landmarks, pass: Pass) void {
    assert(pass.smoothing.scale > 0);
    assert(raw.points.len == landmarks.count);

    for (0..landmarks.count) |index| {
        const filters = tracker.filters[index * 3 ..][0..3];
        const samples = [3]f32{ raw.points[index][0], raw.points[index][1], raw.depths[index] };
        var values: [3]f32 = undefined;

        for (filters, samples, &values) |*filter, sample, *value| {
            if (pass.fresh) {
                filter.reset(sample);
                value.* = sample;
            } else {
                value.* = filter.step(sample, pass.smoothing);
            }
        }

        tracker.smoothed.points[index] = .{ values[0], values[1] };
        tracker.smoothed.depths[index] = values[2];
    }
}

const testing = std.testing;

test "the region of the astronaut detection is the parity crop" {
    const found: detection.Detection = .{
        .box = .{ .high = .{ 272.347, 174.974 }, .low = .{ 178.348, 80.975 } },
        .keypoints = .{
            .{ 203.821, 100.796 },
            .{ 248.125, 107.725 },
            @splat(0),
            @splat(0),
            @splat(0),
            @splat(0),
        },
        .score = 0.92,
    };

    const region = Region.of_detection(&found);
    const angle = std.math.atan2(@as(f32, 107.725 - 100.796), 248.125 - 203.821);

    try testing.expectApproxEqAbs(@as(f32, 225.3475), region.center[0], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 127.9745), region.center[1], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 93.999 * 1.5), region.side, 1e-2);
    try testing.expectApproxEqAbs(@cos(angle), region.axis[0], 1e-5);
    try testing.expectApproxEqAbs(@sin(angle), region.axis[1], 1e-5);
}

test "the region sampler maps the crop corners onto the rotated square" {
    const region: Region = .{ .axis = .{ 0, 1 }, .center = .{ 100, 50 }, .side = 64 };
    const sampler = region.sampler(engine.Mesh.extent);
    const extent: f32 = @floatFromInt(engine.Mesh.extent);

    try testing.expectEqual(Point{ 100, 50 }, sampler.at(.{ extent / 2, extent / 2 }));
    try testing.expectEqual(Point{ 132, 18 }, sampler.at(.{ 0, 0 }));
    try testing.expectEqual(Point{ 132, 82 }, sampler.at(.{ extent, 0 }));
    try testing.expectEqual(Point{ 68, 18 }, sampler.at(.{ 0, extent }));
}

test "the landmark region frames the points in the face's own axes" {
    var marks: Landmarks = undefined;

    for (&marks.points, &marks.depths, 0..) |*point, *depth, index| {
        const turn: f32 = @floatFromInt(index);

        point.* = .{ 40 + 20 * @cos(turn), 60 + 30 * @sin(turn) };
        depth.* = 0;
    }

    marks.points[landmarks.eye_right.corner_outer] = .{ 20, 60 };
    marks.points[landmarks.eye_left.corner_outer] = .{ 60, 60 };

    const region = Region.of_landmarks(&marks);

    try testing.expectEqual(Point{ 1, 0 }, region.axis);
    try testing.expectApproxEqAbs(@as(f32, 40), region.center[0], 0.05);
    try testing.expectApproxEqAbs(@as(f32, 60), region.center[1], 0.05);
    try testing.expectApproxEqAbs(@as(f32, 60 * region_scale), region.side, 0.2);
}

test "the one euro filter cuts still jitter and follows a fast ramp closely" {
    const smoothing: Smoothing = .{
        .beta = smoothing_beta,
        .cutoff_derivative = smoothing_cutoff_derivative,
        .cutoff_min = smoothing_cutoff_min,
        .interval = 1.0 / 30.0,
        .scale = 200,
    };

    var prng = std.Random.DefaultPrng.init(0x6f6e6565);
    const random = prng.random();
    var filter: Filter = undefined;

    filter.reset(100);

    var raw_energy: f32 = 0;
    var filtered_energy: f32 = 0;

    for (0..600) |_| {
        const noise = random.floatNorm(f32);
        const value = filter.step(100 + noise, &smoothing);

        raw_energy += noise * noise;
        filtered_energy += (value - 100) * (value - 100);
    }

    try testing.expect(filtered_energy < 0.3 * raw_energy);

    filter.reset(0);

    var lag: f32 = 0;

    for (0..90) |frame_index| {
        const position: f32 = @as(f32, @floatFromInt(frame_index + 1)) * 10;

        lag = position - filter.step(position, &smoothing);
    }

    const still: f32 = smoothing.alpha(smoothing.cutoff_min);
    const still_lag: f32 = 10 * (1 - still) / still;

    try testing.expect(lag > 0);
    try testing.expect(lag < 0.25 * still_lag);
}
