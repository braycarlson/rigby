const std = @import("std");

const engine = @import("engine.zig");
const Face = @import("face.zig");

pub const Gesture = @import("hand/gesture.zig");
pub const Networks = @import("hand/networks.zig");
pub const Tracker = @import("hand/tracker.zig");

const Allocator = std.mem.Allocator;
const Point = Face.geometry.Point;
const assert = std.debug.assert;

const Hand = @This();

extent: Face.frame.Extent,
gesture: Gesture,
networks: Networks,
started: bool,
tracker: Tracker,

pub const Error = Networks.Error;

pub const Options = struct {
    io: std.Io,
    models: Networks.Models,
};

pub const SetupError = Error || engine.zip.Error || std.Io.Dir.ReadFileAllocError;

pub const SetupOptions = struct {
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    stream: Face.Stream,
};

const bundle_bytes_max: u32 = engine.onnx.model_bytes_max;

pub fn setup(hand: *Hand, options: *const SetupOptions) SetupError!void {
    assert(options.path.len > 0);
    assert(options.stream.extent.width % 2 == 0);

    const allocator = options.allocator;
    const directory = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(bundle_bytes_max);
    const bundle = try directory.readFileAlloc(options.io, options.path, allocator, limit);
    defer allocator.free(bundle);

    const models: Networks.Models = try .of(bundle);

    try hand.init(allocator, .{ .io = options.io, .models = models });
    hand.start(options.stream);

    assert(hand.started);
}

pub fn init(hand: *Hand, allocator: Allocator, options: Options) Error!void {
    assert(options.models.palm.len <= std.math.maxInt(u32));

    try hand.networks.init(allocator, &.{
        .io = options.io,
        .models = options.models,
        .parts = Face.parts_of(),
    });

    hand.tracker.workers = hand.networks.host.workers.?;
    hand.extent = .{ .height = 2, .width = 2 };
    hand.gesture = .none;
    hand.started = false;

    assert(hand.networks.network.weights_used > 0);
}

pub fn deinit(hand: *Hand, allocator: Allocator) void {
    assert(hand.extent.width > 0);
    assert(hand.networks.network.weights_used > 0);

    hand.networks.deinit(allocator);
}

pub fn start(hand: *Hand, stream: Face.Stream) void {
    assert(stream.extent.width > 0);
    assert(stream.interval > 0);

    hand.extent = stream.extent;
    hand.gesture = .none;
    hand.started = true;
    hand.tracker.reset(stream.interval);
}

pub fn process(hand: *Hand, input: []const u8, centroids: *const Gesture.Centroids) Error!void {
    assert(hand.started);
    assert(input.len == hand.extent.bytes());

    const source: Face.frame.Frame = .{ .bytes = input, .extent = hand.extent };

    try hand.tracker.update(&hand.networks, &source);

    if (!hand.tracker.found) {
        hand.gesture = .none;

        return;
    }

    if (!hand.tracker.fresh) return;

    hand.gesture.update(&hand.networks, .{
        .centroids = centroids,
        .extent = hand.extent,
        .landmarks = &hand.tracker.smoothed,
    });
}

pub fn anchor(hand: *const Hand) Point {
    assert(hand.tracker.found);
    assert(hand.started);

    const points = &hand.tracker.smoothed.points;
    var top = points[0][1];
    var sum: Point = Face.geometry.zero;

    for (points) |point| {
        top = @min(top, point[1]);
        sum += point;
    }

    const count: f32 = @floatFromInt(points.len);

    return .{ sum[0] / count, top };
}

pub fn size(hand: *const Hand) f32 {
    assert(hand.tracker.found);
    assert(hand.started);

    const points = &hand.tracker.smoothed.points;
    var low = points[0];
    var high = points[0];

    for (points[1..]) |point| {
        low = @min(low, point);
        high = @max(high, point);
    }

    const span = high - low;
    const result = @max(span[0], span[1]);

    assert(result >= 0);

    return result;
}

const testing = std.testing;

test Hand {
    const allocator = testing.allocator;
    const hand = try allocator.create(Hand);
    defer allocator.destroy(hand);

    try testing.expectError(error.ArchiveInvalid, Networks.Models.of(""));

    const empty: Networks.Models = .{
        .classifier = "",
        .embedder = "",
        .landmarks = "",
        .palm = "",
    };

    const result = hand.init(allocator, .{ .io = testing.io, .models = empty });

    try testing.expectError(error.ModelUnknown, result);
}
