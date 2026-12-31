const std = @import("std");

const assert = std.debug.assert;

bits: u64,
bytes: []const u8,
count: u32,
padding: u32,
position: u32,

const BitReader = @This();

pub const Error = error{ RestartInvalid, Truncated };

pub const bits_needed: u32 = 32;
pub const restart_marker_count: u32 = 8;
const buffer_bits: u32 = 64;
const byte_bits: u32 = 8;
const marker_end_of_image: u8 = 0xD9;
const marker_prefix: u8 = 0xFF;
const marker_restart_first: u8 = 0xD0;
const padding_max: u32 = 2 * buffer_bits;
const peek_bits_max: u32 = 16;
const stuffing: u8 = 0x00;
const word_bytes: u32 = 8;

comptime {
    assert(bits_needed + byte_bits <= buffer_bits);
    assert(padding_max > buffer_bits);
    assert(peek_bits_max < bits_needed);
    assert(restart_marker_count == 8);
    assert(word_bytes * byte_bits == buffer_bits);
}

pub fn init(bytes: []const u8, position: u32) BitReader {
    assert(bytes.len <= std.math.maxInt(u32));
    assert(position <= bytes.len);

    return .{
        .bits = 0,
        .bytes = bytes,
        .count = 0,
        .padding = 0,
        .position = position,
    };
}

pub inline fn fill(reader: *BitReader) void {
    assert(reader.count <= buffer_bits);
    assert(reader.position <= reader.bytes.len);

    if (reader.count < bits_needed) reader.refill();

    assert(reader.count >= bits_needed);
}

pub inline fn peek(reader: *const BitReader, width: u32) u32 {
    assert(width >= 1);
    assert(width <= peek_bits_max);
    assert(width <= reader.count);

    return @intCast(reader.bits >> @intCast(buffer_bits - width));
}

pub inline fn consume(reader: *BitReader, width: u32) void {
    assert(width < buffer_bits);
    assert(width <= reader.count);

    reader.bits <<= @intCast(width);
    reader.count -= width;
}

pub fn receive_extend(reader: *BitReader, size: u32) i32 {
    assert(size >= 1);
    assert(size < peek_bits_max);

    const magnitude: i32 = @intCast(reader.peek(size));
    const half = @as(i32, 1) << @intCast(size - 1);

    reader.consume(size);

    const value = if (magnitude < half) magnitude - (2 * half - 1) else magnitude;

    assert(value > -2 * half);
    assert(value < 2 * half);

    return value;
}

pub fn overrun(reader: *const BitReader) bool {
    assert(reader.count <= buffer_bits);
    assert(reader.padding <= padding_max);

    return reader.count < reader.padding;
}

pub fn restart(reader: *BitReader, marker_index: u32) Error!void {
    assert(marker_index < restart_marker_count);
    assert(reader.position <= reader.bytes.len);

    reader.bits = 0;
    reader.count = 0;
    reader.padding = 0;

    const bytes = reader.bytes;

    if (reader.position >= bytes.len) return error.Truncated;
    if (bytes[reader.position] != marker_prefix) return error.RestartInvalid;

    const code = std.mem.findNonePos(u8, bytes, reader.position, &.{marker_prefix}) orelse
        return error.Truncated;

    if (bytes[code] == marker_end_of_image) return error.Truncated;
    if (bytes[code] != marker_restart_first + marker_index) return error.RestartInvalid;

    reader.position = @intCast(code + 1);

    assert(reader.position <= bytes.len);
}

fn refill(reader: *BitReader) void {
    assert(reader.count < bits_needed);
    assert(reader.padding <= padding_max);

    if (reader.refill_word()) return;

    for (0..@divExact(buffer_bits, byte_bits)) |_| {
        if (reader.count > buffer_bits - byte_bits) break;

        const byte = reader.byte_next();

        reader.bits |= @as(u64, byte) << @intCast(buffer_bits - byte_bits - reader.count);
        reader.count += byte_bits;
    }

    assert(reader.count > buffer_bits - byte_bits);
}

fn refill_word(reader: *BitReader) bool {
    assert(reader.count < bits_needed);
    assert(reader.position <= reader.bytes.len);

    if (reader.padding > 0) return false;
    if (reader.bytes.len - reader.position < word_bytes) return false;

    const window = reader.bytes[reader.position..][0..word_bytes];
    const lanes: @Vector(word_bytes, u8) = window.*;
    const prefixes = lanes == @as(@Vector(word_bytes, u8), @splat(marker_prefix));

    if (@reduce(.Or, prefixes)) return false;

    const word = std.mem.readInt(u64, window, .big);
    const taken = @divFloor(buffer_bits - reader.count, byte_bits);
    const added = taken * byte_bits;
    const fresh = word >> @intCast(buffer_bits - added);

    reader.bits |= fresh << @intCast(buffer_bits - added - reader.count);
    reader.count += added;
    reader.position += taken;

    assert(reader.count > buffer_bits - byte_bits);
    assert(reader.position <= reader.bytes.len);

    return true;
}

fn byte_next(reader: *BitReader) u8 {
    assert(reader.position <= reader.bytes.len);
    assert(reader.count <= buffer_bits - byte_bits);

    const bytes = reader.bytes;

    if (reader.padding > 0) return reader.pad();
    if (reader.position >= bytes.len) return reader.pad();

    const byte = bytes[reader.position];

    if (byte != marker_prefix) {
        reader.position += 1;

        return byte;
    }

    const next = reader.position + 1;

    if (next >= bytes.len) return reader.pad();
    if (bytes[next] != stuffing) return reader.pad();

    reader.position += 2;

    return marker_prefix;
}

fn pad(reader: *BitReader) u8 {
    assert(reader.padding <= padding_max);
    assert(reader.position <= reader.bytes.len);

    reader.padding = @min(reader.padding + byte_bits, padding_max);

    return 0;
}

const testing = std.testing;

test "fill removes byte stuffing and stops at a marker" {
    const bytes = [_]u8{ 0x12, 0xFF, 0x00, 0x34, 0xFF, 0xD9, 0x56 };
    var reader = BitReader.init(&bytes, 0);

    reader.fill();

    try testing.expectEqual(0x12, reader.peek(8));

    reader.consume(8);

    try testing.expectEqual(0xFF34, reader.peek(16));

    reader.consume(16);

    try testing.expectEqual(4, reader.position);
    try testing.expect(!reader.overrun());

    reader.consume(1);

    try testing.expect(reader.overrun());
}

test "fill reads a word at a time and agrees with the byte path" {
    const bytes = [_]u8{ 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF, 0x10, 0x32, 0x54, 0x76 };
    var reader = BitReader.init(&bytes, 0);

    reader.fill();

    try testing.expectEqual(bytes.len - 4, reader.position);

    for (0..@divExact(bytes.len, 2)) |index| {
        const expected: u32 = std.mem.readInt(u16, bytes[2 * index ..][0..2], .big);

        reader.fill();

        try testing.expectEqual(expected, reader.peek(16));

        reader.consume(16);
    }

    try testing.expect(!reader.overrun());
}

test "receive_extend follows the EXTEND procedure of ITU T.81 F.2.2.1" {
    const expected = [_]i32{ -7, -6, -5, -4, 4, 5, 6, 7 };

    for (expected, 0..) |value, code| {
        const bytes = [_]u8{@as(u8, @intCast(code)) << 5};
        var reader = BitReader.init(&bytes, 0);

        reader.fill();

        try testing.expectEqual(value, reader.receive_extend(3));
    }
}

test "restart accepts fill bytes and rejects the wrong marker index" {
    const bytes = [_]u8{ 0xFF, 0xFF, 0xD3, 0xAB, 0xFF, 0xD9 };
    var reader = BitReader.init(&bytes, 0);

    try reader.restart(3);
    try testing.expectEqual(3, reader.position);

    reader = BitReader.init(&bytes, 0);

    try testing.expectError(error.RestartInvalid, reader.restart(2));

    reader = BitReader.init(&bytes, 3);

    try testing.expectError(error.RestartInvalid, reader.restart(3));

    reader = BitReader.init(&bytes, 4);

    try testing.expectError(error.Truncated, reader.restart(3));

    reader = BitReader.init(&bytes, bytes.len);

    try testing.expectError(error.Truncated, reader.restart(0));
}

test "padding past the end is bounded and flags an overrun" {
    const bytes = [_]u8{0xA5};
    var reader = BitReader.init(&bytes, 0);

    for (0..64) |_| {
        reader.fill();
        reader.consume(16);
    }

    try testing.expect(reader.overrun());
    try testing.expect(reader.padding <= padding_max);
    try testing.expectEqual(1, reader.position);
}
