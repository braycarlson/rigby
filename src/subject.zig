const std = @import("std");

const engine = @import("engine.zig");

const Extent = engine.Matting.Extent;
const assert = std.debug.assert;

const Subject = @This();

kept: [cells_max]bool,
parents: [cells_max]u16,
selected: [cells_max]bool,
sizes: [cells_max]u16,
spread: [cells_max]bool,

pub const Box = struct {
    end: [2]u32,
    first: [2]u32,

    pub fn covering(span: Span, extent: Extent) ?Box {
        assert(extent.width > 0);
        assert(extent.height > 0);
        assert(std.math.isFinite(span.low[0]));
        assert(std.math.isFinite(span.high[1]));

        const limits = [2]f32{ @floatFromInt(extent.width), @floatFromInt(extent.height) };
        var result: Box = undefined;

        for (0..2) |axis| {
            const first = std.math.clamp(@floor(span.low[axis]), 0, limits[axis]);
            const end = std.math.clamp(@ceil(span.high[axis]), 0, limits[axis]);

            if (first >= end) return null;

            result.first[axis] = @intFromFloat(first);
            result.end[axis] = @intFromFloat(end);
        }

        assert(result.end[0] <= extent.width);
        assert(result.end[1] <= extent.height);

        return result;
    }
};

pub const Buffers = struct {
    mask: []f32,
    thumbnail: []const f32,
};

pub const Frame = struct {
    buffers: Buffers,
    extent: Extent,
    face: ?Box,
};

pub const Span = struct {
    high: [2]f32,
    low: [2]f32,
};

pub const cells_max = engine.Matting.thumbnail_cells_max;
pub const dilation_cells: u32 = 3;
pub const threshold: f32 = 0.5;
const none: u16 = std.math.maxInt(u16);
const side_max = engine.Matting.thumbnail_side_max;

comptime {
    assert(cells_max < none);
    assert(cells_max == side_max * side_max);
    assert(2 * dilation_cells + 1 <= std.math.maxInt(u8));
    assert(threshold > 0);
    assert(threshold < 1);
}

pub fn reset(subject: *Subject) void {
    assert(cells_max > 0);
    assert(subject.kept.len == cells_max);

    @memset(&subject.kept, false);
}

pub fn update(subject: *Subject, frame: *const Frame) void {
    const count = frame.extent.height * frame.extent.width;

    assert(count > 0);
    assert(count <= cells_max);
    assert(frame.extent.width <= side_max);
    assert(frame.extent.height <= side_max);
    assert(frame.buffers.mask.len == count);
    assert(frame.buffers.thumbnail.len == count);

    subject.label(frame);

    @memset(subject.selected[0..count], false);

    var selected = false;

    if (frame.face) |box| selected = subject.select_box(frame, box);
    if (!selected) selected = subject.select_kept(count);
    if (!selected) subject.select_largest(count);

    subject.keep(count);
    subject.dilate_rows(frame.extent);
    subject.dilate_columns(frame);
}

fn label(subject: *Subject, frame: *const Frame) void {
    assert(frame.extent.width > 0);
    assert(frame.extent.height > 0);

    const width = frame.extent.width;

    for (0..frame.extent.height) |row| {
        for (0..width) |column| {
            const spot = [2]u32{ @intCast(column), @intCast(row) };
            const index = spot[1] * width + spot[0];

            if (frame.buffers.thumbnail[index] >= threshold) {
                subject.parents[index] = @intCast(index);
                subject.neighbors_join(frame.extent, spot);
            } else {
                subject.parents[index] = none;
            }
        }
    }
}

fn neighbors_join(subject: *Subject, extent: Extent, spot: [2]u32) void {
    assert(spot[0] < extent.width);
    assert(spot[1] < extent.height);

    const index = spot[1] * extent.width + spot[0];
    const offsets = [_][2]i64{ .{ -1, 0 }, .{ -1, -1 }, .{ 0, -1 }, .{ 1, -1 } };

    for (offsets) |offset| {
        const column = @as(i64, spot[0]) + offset[0];
        const row = @as(i64, spot[1]) + offset[1];

        if (column < 0) continue;
        if (column >= extent.width) continue;
        if (row < 0) continue;

        const neighbor: u32 = @intCast(row * extent.width + column);

        if (subject.parents[neighbor] == none) continue;

        subject.join(.{ index, neighbor });
    }
}

fn join(subject: *Subject, cells: [2]u32) void {
    assert(subject.parents[cells[0]] != none);
    assert(subject.parents[cells[1]] != none);

    const roots = [2]u16{ subject.root(cells[0]), subject.root(cells[1]) };

    if (roots[0] == roots[1]) return;

    subject.parents[@max(roots[0], roots[1])] = @min(roots[0], roots[1]);
}

fn root(subject: *Subject, index: u32) u16 {
    assert(index < cells_max);
    assert(subject.parents[index] != none);

    var current: u16 = @intCast(index);

    for (0..cells_max) |_| {
        const parent = subject.parents[current];

        if (parent == current) {
            assert(current <= index);

            return current;
        }

        const grandparent = subject.parents[parent];

        subject.parents[current] = grandparent;
        current = grandparent;
    }

    unreachable;
}

fn select_box(subject: *Subject, frame: *const Frame, box: Box) bool {
    assert(box.end[0] <= frame.extent.width);
    assert(box.end[1] <= frame.extent.height);

    var result = false;

    for (box.first[1]..box.end[1]) |row| {
        for (box.first[0]..box.end[0]) |column| {
            const index: u32 = @intCast(row * frame.extent.width + column);

            if (subject.parents[index] == none) continue;

            subject.selected[subject.root(index)] = true;
            result = true;
        }
    }

    return result;
}

fn select_kept(subject: *Subject, count: u32) bool {
    assert(count <= cells_max);
    assert(count > 0);

    var result = false;

    for (0..count) |index| {
        if (!subject.kept[index]) continue;
        if (subject.parents[index] == none) continue;

        subject.selected[subject.root(@intCast(index))] = true;
        result = true;
    }

    return result;
}

fn select_largest(subject: *Subject, count: u32) void {
    assert(count <= cells_max);
    assert(count > 0);

    var largest: u16 = none;
    var largest_size: u16 = 0;

    @memset(subject.sizes[0..count], 0);

    for (0..count) |index| {
        if (subject.parents[index] == none) continue;

        const parent = subject.root(@intCast(index));

        subject.sizes[parent] += 1;

        if (subject.sizes[parent] > largest_size) {
            largest = parent;
            largest_size = subject.sizes[parent];
        }
    }

    if (largest != none) subject.selected[largest] = true;
}

fn keep(subject: *Subject, count: u32) void {
    assert(count <= cells_max);
    assert(count > 0);

    for (0..count) |index| {
        if (subject.parents[index] == none) {
            subject.kept[index] = false;
        } else {
            subject.kept[index] = subject.selected[subject.root(@intCast(index))];
        }
    }
}

fn dilate_rows(subject: *Subject, extent: Extent) void {
    assert(extent.width <= side_max);
    assert(extent.height * extent.width <= cells_max);

    const width = extent.width;
    const reach = @min(dilation_cells, width);

    for (0..extent.height) |row| {
        const kept = subject.kept[row * width ..][0..width];
        const spread = subject.spread[row * width ..][0..width];
        var count: u32 = 0;

        for (kept[0..reach]) |cell| count += @intFromBool(cell);

        for (0..width) |column| {
            if (column + dilation_cells < width) {
                count += @intFromBool(kept[column + dilation_cells]);
            }

            spread[column] = count > 0;

            if (column >= dilation_cells) count -= @intFromBool(kept[column - dilation_cells]);
        }
    }
}

fn dilate_columns(subject: *const Subject, frame: *const Frame) void {
    assert(frame.extent.width <= side_max);
    assert(frame.buffers.mask.len == frame.extent.height * frame.extent.width);

    const width = frame.extent.width;
    const height = frame.extent.height;
    var counts_buffer: [side_max]u8 = @splat(0);
    const counts = counts_buffer[0..width];

    for (0..@min(dilation_cells, height)) |row| {
        counts_add(counts, subject.spread[row * width ..][0..width]);
    }

    for (0..height) |row| {
        if (row + dilation_cells < height) {
            counts_add(counts, subject.spread[(row + dilation_cells) * width ..][0..width]);
        }

        for (frame.buffers.mask[row * width ..][0..width], counts) |*value, count| {
            value.* = @floatFromInt(@intFromBool(count > 0));
        }

        if (row >= dilation_cells) {
            counts_remove(counts, subject.spread[(row - dilation_cells) * width ..][0..width]);
        }
    }
}

fn counts_add(counts: []u8, line: []const bool) void {
    assert(counts.len == line.len);
    assert(counts.len <= side_max);

    for (counts, line) |*count, cell| count.* += @intFromBool(cell);
}

fn counts_remove(counts: []u8, line: []const bool) void {
    assert(counts.len == line.len);
    assert(counts.len <= side_max);

    for (counts, line) |*count, cell| count.* -= @intFromBool(cell);
}

const testing = std.testing;

test Subject {
    const subject = try testing.allocator.create(Subject);
    defer testing.allocator.destroy(subject);

    var thumbnail: [12 * 8]f32 = @splat(0);
    var mask: [thumbnail.len]f32 = undefined;

    thumbnail[2 * 12 + 2] = 1;
    subject.reset();

    subject.update(&.{
        .buffers = .{ .mask = &mask, .thumbnail = &thumbnail },
        .extent = .{ .height = 8, .width = 12 },
        .face = null,
    });

    try testing.expectEqual(@as(f32, 1), mask[5 * 12 + 5]);
    try testing.expectEqual(@as(f32, 0), mask[6 * 12 + 2]);
    try testing.expectEqual(@as(f32, 0), mask[2 * 12 + 6]);
}

test "the components match a breadth-first flood fill on random grids" {
    const subject = try testing.allocator.create(Subject);
    defer testing.allocator.destroy(subject);

    var prng = std.Random.DefaultPrng.init(0x5ab1ec7);
    const random = prng.random();
    var thumbnail: [48 * 36]f32 = undefined;
    var labels: [thumbnail.len]u32 = undefined;

    for (0..200) |trial| {
        const extent: Extent = .{
            .height = random.intRangeAtMost(u32, 1, 36),
            .width = random.intRangeAtMost(u32, 1, 48),
        };

        const count = extent.height * extent.width;
        const densities = [_]f32{ 0.2, 0.45, 0.6, 0.9 };
        const density = densities[trial % densities.len];

        for (thumbnail[0..count]) |*value| {
            const draw = random.float(f32);

            value.* = if (draw < density) threshold + draw * 0.4 else draw * threshold * 0.99;
        }

        const frame: Frame = .{
            .buffers = .{ .mask = undefined, .thumbnail = thumbnail[0..count] },
            .extent = extent,
            .face = null,
        };

        subject.label(&frame);
        flood_fill(thumbnail[0..count], extent, labels[0..count]);

        try partitions_expect(subject, labels[0..count]);
    }
}

test "the dilation covers exactly the cells within reach of a kept cell" {
    const subject = try testing.allocator.create(Subject);
    defer testing.allocator.destroy(subject);

    var prng = std.Random.DefaultPrng.init(0xd11a7e);
    const random = prng.random();
    var mask: [32 * 24]f32 = undefined;

    for (0..60) |trial| {
        const extent: Extent = .{
            .height = random.intRangeAtMost(u32, 1, 24),
            .width = random.intRangeAtMost(u32, 1, 32),
        };

        const count = extent.height * extent.width;
        const densities = [_]f32{ 0, 0.01, 0.05, 0.2 };
        const density = densities[trial % densities.len];

        for (subject.kept[0..count]) |*cell| cell.* = random.float(f32) < density;

        const frame: Frame = .{
            .buffers = .{ .mask = mask[0..count], .thumbnail = &.{} },
            .extent = extent,
            .face = null,
        };

        subject.dilate_rows(extent);
        subject.dilate_columns(&frame);

        try reach_expect(subject.kept[0..count], extent, mask[0..count]);
    }
}

fn reach_expect(kept: []const bool, extent: Extent, mask: []const f32) !void {
    assert(kept.len == mask.len);
    assert(mask.len == extent.height * extent.width);

    for (mask, 0..) |value, index| {
        const column: i64 = @intCast(index % extent.width);
        const row: i64 = @intCast(@divFloor(index, extent.width));
        var covered = false;

        for (kept, 0..) |cell, near| {
            if (!cell) continue;

            const near_column: i64 = @intCast(near % extent.width);
            const near_row: i64 = @intCast(@divFloor(near, extent.width));
            const distance = @max(@abs(column - near_column), @abs(row - near_row));

            if (distance <= dilation_cells) covered = true;
        }

        try testing.expectEqual(@as(f32, @floatFromInt(@intFromBool(covered))), value);
    }
}

fn flood_fill(thumbnail: []const f32, extent: Extent, labels: []u32) void {
    assert(thumbnail.len == labels.len);
    assert(labels.len == extent.height * extent.width);

    var queue: [48 * 36]u32 = undefined;
    var label_next: u32 = 0;

    @memset(labels, std.math.maxInt(u32));

    for (thumbnail, 0..) |value, start| {
        if (value < threshold) continue;
        if (labels[start] != std.math.maxInt(u32)) continue;

        var flood: Flood = .{
            .extent = extent,
            .label = label_next,
            .labels = labels,
            .queue = &queue,
            .tail = 1,
            .thumbnail = thumbnail,
        };

        queue[0] = @intCast(start);
        labels[start] = label_next;

        var head: u32 = 0;

        while (head < flood.tail) : (head += 1) flood_visit(&flood, queue[head]);

        label_next += 1;
    }
}

const Flood = struct {
    extent: Extent,
    label: u32,
    labels: []u32,
    queue: []u32,
    tail: u32,
    thumbnail: []const f32,
};

fn flood_visit(flood: *Flood, index: u32) void {
    assert(index < flood.labels.len);
    assert(flood.labels[index] == flood.label);

    const width: i64 = flood.extent.width;
    const height: i64 = flood.extent.height;
    const row = @divFloor(@as(i64, index), width);
    const column = @mod(@as(i64, index), width);

    for ([_]i64{ -1, 0, 1 }) |row_offset| {
        for ([_]i64{ -1, 0, 1 }) |column_offset| {
            const near_row = row + row_offset;
            const near_column = column + column_offset;

            if (near_row < 0) continue;
            if (near_row >= height) continue;
            if (near_column < 0) continue;
            if (near_column >= width) continue;

            const near: u32 = @intCast(near_row * width + near_column);

            if (flood.thumbnail[near] < threshold) continue;
            if (flood.labels[near] != std.math.maxInt(u32)) continue;

            flood.labels[near] = flood.label;
            flood.queue[flood.tail] = near;
            flood.tail += 1;
        }
    }
}

fn partitions_expect(subject: *Subject, labels: []const u32) !void {
    assert(labels.len > 0);
    assert(labels.len <= 48 * 36);

    var label_of_root: [48 * 36]u32 = undefined;
    var root_of_label: [48 * 36]u16 = undefined;

    @memset(label_of_root[0..labels.len], std.math.maxInt(u32));
    @memset(root_of_label[0..labels.len], none);

    for (labels, 0..) |expected, index| {
        const on = subject.parents[index] != none;

        try testing.expectEqual(expected != std.math.maxInt(u32), on);

        if (!on) continue;

        const parent = subject.root(@intCast(index));

        if (label_of_root[parent] == std.math.maxInt(u32)) label_of_root[parent] = expected;
        if (root_of_label[expected] == none) root_of_label[expected] = parent;

        try testing.expectEqual(expected, label_of_root[parent]);
        try testing.expectEqual(parent, root_of_label[expected]);
    }
}

const scene_extent: Extent = .{ .height = 20, .width = 40 };

const Rectangle = struct {
    end: [2]u32,
    first: [2]u32,

    fn contains(rectangle: Rectangle, spot: [2]u32) bool {
        assert(spot[0] < scene_extent.width);
        assert(spot[1] < scene_extent.height);

        if (spot[0] < rectangle.first[0]) return false;
        if (spot[0] >= rectangle.end[0]) return false;
        if (spot[1] < rectangle.first[1]) return false;

        return spot[1] < rectangle.end[1];
    }
};

const near_blob: Rectangle = .{ .end = .{ 8, 15 }, .first = .{ 2, 5 } };
const far_blob: Rectangle = .{ .end = .{ 34, 18 }, .first = .{ 20, 2 } };

fn scene_write(thumbnail: []f32) void {
    assert(thumbnail.len == scene_extent.height * scene_extent.width);
    assert(near_blob.end[0] + 2 * dilation_cells < far_blob.first[0]);

    for (thumbnail, 0..) |*value, index| {
        const column: u32 = @intCast(index % scene_extent.width);
        const spot = [2]u32{ column, @intCast(@divFloor(index, scene_extent.width)) };
        const inside = near_blob.contains(spot) or far_blob.contains(spot);

        value.* = if (inside) 0.95 else 0.02;
    }
}

fn dilated_expect(mask: []const f32, blob: Rectangle) !void {
    assert(mask.len == scene_extent.height * scene_extent.width);
    assert(blob.first[0] < blob.end[0]);

    for (mask, 0..) |value, index| {
        const column: i64 = @intCast(index % scene_extent.width);
        const row: i64 = @intCast(@divFloor(index, scene_extent.width));
        const nearest_column = std.math.clamp(column, blob.first[0], blob.end[0] - 1);
        const nearest_row = std.math.clamp(row, blob.first[1], blob.end[1] - 1);
        const distance = @max(@abs(column - nearest_column), @abs(row - nearest_row));
        const expected: f32 = if (distance <= dilation_cells) 1 else 0;

        try testing.expectEqual(expected, value);
    }
}

test "the face keeps its own component, and without a face the kept one stays" {
    const subject = try testing.allocator.create(Subject);
    defer testing.allocator.destroy(subject);

    var thumbnail: [scene_extent.height * scene_extent.width]f32 = undefined;
    var mask: [thumbnail.len]f32 = undefined;

    scene_write(&thumbnail);
    subject.reset();

    const buffers: Buffers = .{ .mask = &mask, .thumbnail = &thumbnail };
    const face: Box = .{ .end = .{ 6, 8 }, .first = .{ 3, 5 } };

    subject.update(&.{ .buffers = buffers, .extent = scene_extent, .face = face });
    try dilated_expect(&mask, near_blob);

    subject.update(&.{ .buffers = buffers, .extent = scene_extent, .face = null });
    try dilated_expect(&mask, near_blob);

    const empty: Box = .{ .end = .{ 16, 4 }, .first = .{ 12, 1 } };

    subject.update(&.{ .buffers = buffers, .extent = scene_extent, .face = empty });
    try dilated_expect(&mask, near_blob);

    subject.reset();
    subject.update(&.{ .buffers = buffers, .extent = scene_extent, .face = null });
    try dilated_expect(&mask, far_blob);

    const far_face: Box = .{ .end = .{ 26, 5 }, .first = .{ 22, 2 } };

    subject.update(&.{ .buffers = buffers, .extent = scene_extent, .face = far_face });
    try dilated_expect(&mask, far_blob);
}

test "a matte with nobody in it masks every cell out" {
    const subject = try testing.allocator.create(Subject);
    defer testing.allocator.destroy(subject);

    var thumbnail: [scene_extent.height * scene_extent.width]f32 = @splat(threshold * 0.5);
    var mask: [thumbnail.len]f32 = @splat(1);
    const face: Box = .{ .end = .{ 6, 8 }, .first = .{ 3, 5 } };

    subject.reset();

    subject.update(&.{
        .buffers = .{ .mask = &mask, .thumbnail = &thumbnail },
        .extent = scene_extent,
        .face = face,
    });

    for (mask) |value| try testing.expectEqual(@as(f32, 0), value);
}

test "a span covers the cells it touches and is null outside the grid" {
    const extent: Extent = .{ .height = 10, .width = 20 };
    const inside = Box.covering(.{ .high = .{ 4.2, 3 }, .low = .{ 1.5, 0.5 } }, extent).?;

    try testing.expectEqual([2]u32{ 1, 0 }, inside.first);
    try testing.expectEqual([2]u32{ 5, 3 }, inside.end);

    const clipped = Box.covering(.{ .high = .{ 40, 4 }, .low = .{ -3, -2 } }, extent).?;

    try testing.expectEqual([2]u32{ 0, 0 }, clipped.first);
    try testing.expectEqual([2]u32{ 20, 4 }, clipped.end);

    const outside: Span = .{ .high = .{ 30, 4 }, .low = .{ 25, 1 } };

    try testing.expectEqual(@as(?Box, null), Box.covering(outside, extent));
}
