const std = @import("std");

const chunk = @import("chunk.zig");

const assert = std.debug.assert;

const Writer = @This();

buffer: []u8,
length: u32,

pub const Error = error{
    BufferFull,
};

pub const Fields = struct {
    bit_depth: u8,
    color: u8,
    height: u32,
    interlaced: bool,
    width: u32,
};

pub const stored_block_max: u32 = 65535;
pub const stored_block_overhead: u32 = 5;
pub const stored_overhead: u32 = 6;

pub fn init(buffer: []u8) Error!Writer {
    assert(buffer.len <= chunk.bytes_max);
    assert(chunk.signature.len == 8);

    var writer: Writer = .{ .buffer = buffer, .length = 0 };

    try writer.raw(chunk.signature);

    assert(writer.length == chunk.signature.len);

    return writer;
}

pub fn written(writer: *const Writer) []const u8 {
    assert(writer.length <= writer.buffer.len);
    assert(writer.length >= chunk.signature.len);

    return writer.buffer[0..writer.length];
}

pub fn header(writer: *Writer, fields: Fields) Error!void {
    assert(fields.width >= 1);
    assert(fields.height >= 1);

    var data: [13]u8 = undefined;

    std.mem.writeInt(u32, data[0..4], fields.width, .big);
    std.mem.writeInt(u32, data[4..8], fields.height, .big);

    data[8] = fields.bit_depth;
    data[9] = fields.color;
    data[10] = 0;
    data[11] = 0;
    data[12] = @intFromBool(fields.interlaced);

    try writer.write(chunk.kind_header, &data);
}

pub fn write(writer: *Writer, kind: u32, data: []const u8) Error!void {
    assert(chunk.type_valid(kind));
    assert(data.len <= chunk.length_max);

    const start = try writer.chunk_begin(kind);

    try writer.raw(data);
    try writer.chunk_end(start);
}

pub fn stored(writer: *Writer, data: []const u8) Error!void {
    assert(data.len <= chunk.bytes_max);
    assert(writer.length <= writer.buffer.len);

    const blocks: u32 = @max(1, @divCeil(@as(u32, @intCast(data.len)), stored_block_max));
    const start = try writer.chunk_begin(chunk.kind_data);

    try writer.raw(&.{ 0x78, 0x01 });

    for (0..blocks) |block| {
        const first = block * stored_block_max;
        const part = data[first..][0..@min(stored_block_max, data.len - first)];
        const part_size: u16 = @intCast(part.len);
        var marker: [stored_block_overhead]u8 = undefined;

        marker[0] = @intFromBool(block + 1 == blocks);
        std.mem.writeInt(u16, marker[1..3], part_size, .little);
        std.mem.writeInt(u16, marker[3..5], ~part_size, .little);

        try writer.raw(&marker);
        try writer.raw(part);
    }

    try writer.integer(std.hash.Adler32.hash(data));
    try writer.chunk_end(start);

    const size = stored_overhead + blocks * stored_block_overhead + data.len;

    assert(writer.length - start == chunk.overhead + size);
}

fn chunk_begin(writer: *Writer, kind: u32) Error!u32 {
    assert(chunk.type_valid(kind));
    assert(writer.length >= chunk.signature.len);

    const start = writer.length;

    try writer.integer(0);
    try writer.integer(kind);

    assert(writer.length == start + 8);

    return start;
}

fn chunk_end(writer: *Writer, start: u32) Error!void {
    assert(start >= chunk.signature.len);
    assert(start + 8 <= writer.length);

    const size = writer.length - start - 8;

    assert(size <= chunk.length_max);

    std.mem.writeInt(u32, writer.buffer[start..][0..4], size, .big);

    try writer.integer(chunk.checksum_of(writer.buffer[start + 4 .. writer.length]));
}

fn integer(writer: *Writer, value: u32) Error!void {
    assert(writer.length <= writer.buffer.len);
    comptime assert(@TypeOf(value) == u32);

    var bytes: [4]u8 = undefined;

    std.mem.writeInt(u32, &bytes, value, .big);

    try writer.raw(&bytes);
}

fn raw(writer: *Writer, bytes: []const u8) Error!void {
    assert(writer.length <= writer.buffer.len);
    assert(bytes.len <= chunk.bytes_max);

    if (writer.buffer.len - writer.length < bytes.len) return error.BufferFull;

    @memcpy(writer.buffer[writer.length..][0..bytes.len], bytes);

    writer.length += @intCast(bytes.len);
}

const testing = std.testing;

test "a written chunk reads back with a valid checksum" {
    var buffer: [64]u8 = undefined;
    var writer = try Writer.init(&buffer);

    try writer.write(chunk.kind_end, "");

    var reader = try chunk.Reader.init(writer.written());
    const next = try reader.next();

    try testing.expectEqual(chunk.kind_end, next.chunk.kind);
}

test "a stored stream inflates back to its data" {
    var buffer: [256]u8 = undefined;
    var writer = try Writer.init(&buffer);
    const data = "rigby stored deflate blocks";

    try writer.stored(data);

    var reader = try chunk.Reader.init(writer.written());
    const next = try reader.next();
    var input: std.Io.Reader = .fixed(next.chunk.data);
    var decompress: std.compress.flate.Decompress = .init(&input, .zlib, &.{});
    var inflated: [64]u8 = undefined;
    var output: std.Io.Writer = .fixed(&inflated);
    const count = try decompress.reader.streamRemaining(&output);

    try testing.expectEqualStrings(data, inflated[0..count]);
}
