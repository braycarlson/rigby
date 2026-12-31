const std = @import("std");

const bind = @import("bind.zig");
const Matrix = @import("matrix.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const Speaker = @This();

keys: [bands][heads]Matrix,
magnitudes: Matrix,
magnitudes_transposed: Matrix,
values: [bands][heads]Matrix,

pub const Entry = struct {
    band: u32,
    frame: u32,
    head: u32,
    index: u32,
};

pub const bands: u32 = 32;
pub const bins: u32 = 257;
pub const head_size: u32 = 64;
pub const heads: u32 = 2;
pub const frames: u32 = 298;
pub const frames_enrollment: u32 = 376;
const key_shape: Matrix.Shape = .{ .columns = frames, .rows = head_size };
const magnitudes_shape: Matrix.Shape = .{ .columns = frames_enrollment, .rows = bins };
const transposed_shape: Matrix.Shape = .{ .columns = bins, .rows = frames_enrollment };
const value_shape: Matrix.Shape = .{ .columns = head_size, .rows = frames };
const head_floats: u32 = Matrix.size_of(key_shape) + Matrix.size_of(value_shape);
const magnitudes_floats: u32 = Matrix.size_of(magnitudes_shape) + Matrix.size_of(transposed_shape);
const floats: u32 = magnitudes_floats + bands * heads * head_floats;

comptime {
    assert(heads * head_size == 128);
    assert(bins == @divExact(512, 2) + 1);
}

pub fn init(speaker: *Speaker, allocator: Allocator) Allocator.Error!void {
    assert(bands > 0);
    assert(heads > 0);

    var region: bind.Region = .of(try allocator.alloc(f32, floats));

    speaker.magnitudes = region.matrix(magnitudes_shape);
    speaker.magnitudes_transposed = region.matrix(transposed_shape);

    for (&speaker.keys, &speaker.values) |*keys, *values| {
        for (keys, values) |*key, *value| {
            key.* = region.matrix(key_shape);
            value.* = region.matrix(value_shape);
        }
    }

    assert(region.used == floats);
}

pub fn magnitude_set(speaker: *const Speaker, cell: Matrix.Cell, value: f32) void {
    assert(cell.row < bins);
    assert(cell.column < frames_enrollment);
    assert(!std.math.isNan(value));

    speaker.magnitudes.set(cell, value);
    speaker.magnitudes_transposed.set(.{ .column = cell.row, .row = cell.column }, value);
}

pub fn key_set(speaker: *const Speaker, entry: Entry, value: f32) void {
    assert(entry.band < bands);
    assert(entry.head < heads);
    assert(!std.math.isNan(value));

    const cell: Matrix.Cell = .{ .column = entry.frame, .row = entry.index };

    speaker.keys[entry.band][entry.head].set(cell, value);
}

pub fn value_set(speaker: *const Speaker, entry: Entry, value: f32) void {
    assert(entry.band < bands);
    assert(entry.head < heads);
    assert(!std.math.isNan(value));

    const cell: Matrix.Cell = .{ .column = entry.index, .row = entry.frame };

    speaker.values[entry.band][entry.head].set(cell, value);
}

const testing = std.testing;

test Speaker {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();

    var speaker: Speaker = undefined;

    try speaker.init(arena.allocator());
    speaker.magnitude_set(.{ .column = 375, .row = 256 }, 0.5);
    speaker.key_set(.{ .band = 31, .frame = 297, .head = 1, .index = 63 }, 2);
    speaker.value_set(.{ .band = 31, .frame = 297, .head = 1, .index = 63 }, 3);

    const panel_last = (Matrix.panels_of(frames_enrollment) - 1) * bins * Matrix.panel_columns;
    const lane = (frames_enrollment - 1) % Matrix.panel_columns;

    try testing.expectEqual(@as(f32, 0.5), speaker.magnitudes.values[panel_last + 256 * 16 + lane]);
    try testing.expectEqual(@as(u32, frames), speaker.keys[31][1].columns);
    try testing.expectEqual(@as(u32, head_size), speaker.values[0][0].columns);
}
