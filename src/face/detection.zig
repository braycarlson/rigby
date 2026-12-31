const std = @import("std");

const DecoderType = @import("decoder.zig").DecoderType;
const engine = @import("../engine.zig");
const frame = @import("frame.zig");
const geometry = @import("geometry.zig");

const Box = geometry.Box;
const Detector = engine.Detector;
const Point = geometry.Point;
const assert = std.debug.assert;

const Decoder = DecoderType(Detector);

pub const Detection = Decoder.Detection;
pub const Window = Decoder.Window;

pub const Windows = struct {
    count: u32,
    items: [windows_max]Window,

    pub fn slice(windows: *const Windows) []const Window {
        assert(windows.count > 0);
        assert(windows.count <= windows_max);

        return windows.items[0..windows.count];
    }
};

pub const anchor_of = Decoder.anchor_of;
pub const best = Decoder.best;
pub const candidate_of = Decoder.candidate_of;
pub const confirms = Decoder.confirms;
pub const keypoint_count = Decoder.keypoint_count;
pub const overlap_min = Decoder.overlap_min;
pub const score_min = Decoder.score_min;
pub const score_of = Decoder.score_of;
pub const windows_max: u32 = 6;

comptime {
    assert(keypoint_count == 6);
    assert(Detector.extent == 128);
}

pub fn windows_of(extent: frame.Extent) Windows {
    assert(extent.width > 0);
    assert(extent.height > 0);

    var result: Windows = .{ .count = 1, .items = undefined };

    result.items[0] = Window.letterbox(extent);

    if (extent.width <= extent.height) return result;

    const travel = extent.width - extent.height;
    const spacing_max = @divFloor(extent.height, 2);
    const tiles = @min(@divFloor(travel + spacing_max - 1, spacing_max) + 1, windows_max - 1);

    for (0..tiles) |index| {
        const step: u32 = @intCast(index);
        const left = @divFloor(travel * step, tiles - 1);

        result.items[result.count] = Window.tile(extent, left);
        result.count += 1;
    }

    assert(result.count >= 3);

    return result;
}

pub fn window_near(extent: frame.Extent, box: *const Box) Window {
    assert(box.high[0] >= box.low[0]);
    assert(extent.height > 0);

    const windows = windows_of(extent);
    const size = box.size();
    const height: f32 = @floatFromInt(extent.height);

    if (windows.count == 1) return windows.items[0];
    if (@max(size[0], size[1]) > height * 0.5) return windows.items[0];

    var result = windows.items[1];

    for (windows.slice()[2..]) |*window| {
        const distance = @abs(window.center()[0] - box.center()[0]);

        if (distance < @abs(result.center()[0] - box.center()[0])) result = window.*;
    }

    assert(result.offset[0] == 0);

    return result;
}

const face_parity = @import("../testing/face_parity.zig");
const testing = std.testing;

const input_extent: f32 = @floatFromInt(Detector.extent);

const Planes = struct {
    classifiers: [Detector.heads_per_kind][]f32,
    regressors: [Detector.heads_per_kind][]f32,
};

const Storage = struct {
    classifiers_first: [2 * 256]f32,
    classifiers_second: [6 * 64]f32,
    regressors_first: [2 * 16 * 256]f32,
    regressors_second: [6 * 16 * 64]f32,

    fn planes(storage: *Storage) Planes {
        assert(storage.classifiers_first.len == 2 * Detector.cells_of(0));
        assert(storage.regressors_second.len == 6 * 16 * Detector.cells_of(1));

        return .{
            .classifiers = .{ &storage.classifiers_first, &storage.classifiers_second },
            .regressors = .{ &storage.regressors_first, &storage.regressors_second },
        };
    }
};

const Entry = struct {
    index: u32,
    logit: f32,
    values: [Detector.coordinates]f32,
};

fn entry_write(planes: *const Planes, entry: *const Entry) void {
    assert(entry.index < Detector.anchor_count);
    assert(!std.math.isNan(entry.logit));

    const anchor = Detector.Anchor.of(entry.index);
    const cells = Detector.cells_of(anchor.head);

    planes.classifiers[anchor.head][anchor.slot * cells + anchor.cell] = entry.logit;

    for (entry.values, 0..) |value, coordinate| {
        const plane = anchor.slot * Detector.coordinates + coordinate;

        planes.regressors[anchor.head][plane * cells + anchor.cell] = value;
    }
}

fn outputs_of(planes: *const Planes) Detector.Outputs {
    assert(planes.classifiers[0].len > 0);
    assert(planes.regressors[1].len > 0);

    return .{
        .classifiers = .{ planes.classifiers[0], planes.classifiers[1] },
        .regressors = .{ planes.regressors[0], planes.regressors[1] },
    };
}

fn storage_clear(storage: *Storage) Planes {
    assert(storage.classifiers_second.len == 384);
    assert(storage.regressors_first.len == 8192);

    const planes = storage.planes();

    for (planes.classifiers) |plane| @memset(plane, -10);
    for (planes.regressors) |plane| @memset(plane, 0);

    return planes;
}

test "anchors sit at the cell centers of the stride 8 and stride 16 grids" {
    try testing.expectEqual(Point{ 0.03125, 0.03125 }, anchor_of(0));
    try testing.expectEqual(Point{ 0.03125, 0.03125 }, anchor_of(1));
    try testing.expectEqual(Point{ 0.09375, 0.03125 }, anchor_of(2));
    try testing.expectEqual(Point{ 0.03125, 0.09375 }, anchor_of(32));
    try testing.expectEqual(Point{ 0.0625, 0.0625 }, anchor_of(512));
    try testing.expectEqual(Point{ 0.0625, 0.0625 }, anchor_of(517));
    try testing.expectEqual(Point{ 0.1875, 0.0625 }, anchor_of(518));
    try testing.expectEqual(Point{ 0.9375, 0.9375 }, anchor_of(895));
}

test "a candidate adds the regressed offsets to its anchor in input pixels" {
    const storage = try testing.allocator.create(Storage);
    defer testing.allocator.destroy(storage);

    var values: [Detector.coordinates]f32 = @splat(0);

    values[0] = 4;
    values[1] = -2;
    values[2] = 30;
    values[3] = 40;
    values[4] = -5;
    values[15] = 7;

    const planes = storage_clear(storage);

    entry_write(&planes, &.{ .index = 517, .logit = 3, .values = values });

    const outputs = outputs_of(&planes);
    const candidate = candidate_of(&outputs, 517);

    try testing.expectEqual(Point{ -3, -14 }, candidate.box.low);
    try testing.expectEqual(Point{ 27, 26 }, candidate.box.high);
    try testing.expectEqual(Point{ 3, 8 }, candidate.keypoints[0]);
    try testing.expectEqual(Point{ 8, 15 }, candidate.keypoints[5]);
    try testing.expectApproxEqAbs(@as(f32, 1 / (1 + @exp(@as(f32, -3)))), candidate.score, 1e-6);
}

test "overlapping candidates merge by score and a distant one is left out" {
    const storage = try testing.allocator.create(Storage);
    defer testing.allocator.destroy(storage);

    const planes = storage_clear(storage);
    var values: [Detector.coordinates]f32 = @splat(0);

    values[2] = 20;
    values[3] = 20;

    entry_write(&planes, &.{ .index = 100, .logit = @log(@as(f32, 4)), .values = values });

    values[0] = 2;

    entry_write(&planes, &.{ .index = 101, .logit = 0.5, .values = values });
    entry_write(&planes, &.{ .index = 700, .logit = 1, .values = values });

    const outputs = outputs_of(&planes);
    const window: Window = .{ .offset = .{ 0, 0 }, .origin = .{ 0, 0 }, .scale = 1 };
    const result = best(&outputs, &window).?;

    try testing.expectApproxEqAbs(@as(f32, 0.8), result.score, 1e-6);

    const first = score_of(&outputs, 100);
    const second: f32 = score_of(&outputs, 101);
    const anchor = anchor_of(100) * geometry.splat(input_extent);
    const shift = 2 * second / (first + second);

    try testing.expectApproxEqAbs(anchor[0] + shift, result.box.center()[0], 1e-4);
    try testing.expectApproxEqAbs(anchor[1], result.box.center()[1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 20), result.box.size()[0], 1e-4);
}

test "a tracked box is confirmed only by a candidate that overlaps it" {
    const storage = try testing.allocator.create(Storage);
    defer testing.allocator.destroy(storage);

    const planes = storage_clear(storage);
    var values: [Detector.coordinates]f32 = @splat(0);

    values[2] = 20;
    values[3] = 20;

    entry_write(&planes, &.{ .index = 100, .logit = 2, .values = values });
    entry_write(&planes, &.{ .index = 700, .logit = 4, .values = values });

    const outputs = outputs_of(&planes);
    const window: Window = .{ .offset = .{ 0, 28 }, .origin = .{ 0, 0 }, .scale = 0.5 };
    const near: Box = .{ .high = .{ 60, 20 }, .low = .{ 20, 0 } };
    const far: Box = .{ .high = .{ 500, 500 }, .low = .{ 400, 400 } };

    try testing.expect(confirms(&outputs, &window, &near));
    try testing.expect(!confirms(&outputs, &window, &far));
    try testing.expectEqual(@as(f32, 240), best(&outputs, &window).?.box.center()[0]);
}

test "a wide frame gets overlapping square tiles that hold any face up to half its height" {
    const extent: frame.Extent = .{ .height = 720, .width = 1280 };
    const windows = windows_of(extent);

    try testing.expectEqual(@as(u32, 4), windows.count);
    try testing.expectEqual(Point{ 0, 0 }, windows.items[1].origin);
    try testing.expectEqual(Point{ 280, 0 }, windows.items[2].origin);
    try testing.expectEqual(Point{ 560, 0 }, windows.items[3].origin);
    try testing.expectEqual(Point{ 720, 720 }, windows.items[1].frame_point(.{ 128, 128 }));

    for (0..1280 - 360) |left| {
        const low: f32 = @floatFromInt(left);
        const box: Box = .{ .high = .{ low + 360, 400 }, .low = .{ low, 40 } };
        const window = window_near(extent, &box);
        const corner = window.frame_point(.{ 0, 0 });
        const far = window.frame_point(.{ 128, 128 });

        try testing.expect(box.low[0] >= corner[0]);
        try testing.expect(box.high[0] <= far[0]);
    }

    const large: Box = .{ .high = .{ 900, 700 }, .low = .{ 400, 100 } };

    try testing.expectEqual(windows.items[0], window_near(extent, &large));
    try testing.expectEqual(@as(u32, 1), windows_of(.{ .height = 480, .width = 480 }).count);
}

test "no candidate above the threshold detects nothing" {
    const storage = try testing.allocator.create(Storage);
    defer testing.allocator.destroy(storage);

    const planes = storage_clear(storage);
    const outputs = outputs_of(&planes);
    const window = Window.letterbox(.{ .height = 720, .width = 1280 });

    try testing.expectEqual(@as(?Detection, null), best(&outputs, &window));
    try testing.expectApproxEqAbs(@as(f32, 0.1), window.scale, 1e-7);
    try testing.expectApproxEqAbs(@as(f32, 28), window.offset[1], 1e-5);
    try testing.expectEqual(Point{ 640, 360 }, window.frame_point(.{ 64, 64 }));
}

test "the astronaut decodes to the box the reference decoder found" {
    const storage = try testing.allocator.create(Storage);
    defer testing.allocator.destroy(storage);

    const planes = storage_clear(storage);
    const reference = &face_parity.detector;

    for (0..Detector.anchor_count) |anchor| {
        const index: u32 = @intCast(anchor);
        const logit = face_parity.reference_value(reference, Detector.anchor_count * 16 + index);
        var entry: Entry = .{ .index = index, .logit = logit, .values = undefined };

        for (&entry.values, 0..) |*value, coordinate| {
            const position = index * 16 + @as(u32, @intCast(coordinate));

            value.* = face_parity.reference_value(reference, position);
        }

        entry_write(&planes, &entry);
    }

    const outputs = outputs_of(&planes);
    const window = Window.letterbox(.{ .height = 512, .width = 512 });
    const result = best(&outputs, &window).?;

    try testing.expectApproxEqAbs(@as(f32, 0.92122), result.score, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 225.347), result.box.center()[0], 1e-2);
    try testing.expectApproxEqAbs(@as(f32, 127.974), result.box.center()[1], 1e-2);
    try testing.expectApproxEqAbs(@as(f32, 93.998), result.box.size()[0], 1e-2);
    try testing.expectApproxEqAbs(@as(f32, 203.821), result.keypoints[0][0], 1e-2);
    try testing.expectApproxEqAbs(@as(f32, 107.725), result.keypoints[1][1], 1e-2);
}
