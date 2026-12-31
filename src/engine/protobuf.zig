const std = @import("std");

const assert = std.debug.assert;

pub const Error = error{
    FieldInvalid,
    LengthInvalid,
    Truncated,
    VarintOverlong,
    WireUnsupported,
};

pub const WriteError = error{
    BufferFull,
};

pub const Field = struct {
    number: u32,
    value: Value,
};

pub const Next = union(enum) {
    end,
    field: Field,
};

pub const Value = union(enum) {
    bytes: []const u8,
    fixed32: u32,
    fixed64: u64,
    varint: u64,
};

pub const Reader = struct {
    bytes: []const u8,
    offset: u32,

    pub fn init(bytes: []const u8) Reader {
        assert(bytes.len <= message_bytes_max);

        return .{ .bytes = bytes, .offset = 0 };
    }

    pub fn next(reader: *Reader) Error!Next {
        assert(reader.offset <= reader.bytes.len);
        assert(reader.bytes.len <= message_bytes_max);

        if (reader.offset == reader.bytes.len) return .end;

        const key = try reader.varint();
        const number = key >> 3;

        if (number == 0) return error.FieldInvalid;
        if (number > field_number_max) return error.FieldInvalid;

        const value: Value = switch (key & 7) {
            0 => .{ .varint = try reader.varint() },
            1 => .{ .fixed64 = try reader.fixed(u64) },
            2 => .{ .bytes = try reader.delimited() },
            5 => .{ .fixed32 = try reader.fixed(u32) },
            else => return error.WireUnsupported,
        };

        return .{ .field = .{ .number = @intCast(number), .value = value } };
    }

    pub fn varint(reader: *Reader) Error!u64 {
        assert(reader.offset <= reader.bytes.len);

        var result: u64 = 0;
        var index: u32 = 0;

        while (index < varint_bytes_max) : (index += 1) {
            if (reader.offset == reader.bytes.len) return error.Truncated;

            const byte = reader.bytes[reader.offset];

            reader.offset += 1;

            if (index == varint_bytes_max - 1) {
                if (byte > 1) return error.VarintOverlong;
            }

            const shift: u6 = @intCast(index * 7);

            result |= @as(u64, byte & 0x7f) << shift;

            if (byte & 0x80 == 0) {
                assert(result >> shift == byte);

                return result;
            }
        }

        return error.VarintOverlong;
    }

    fn fixed(reader: *Reader, comptime T: type) Error!T {
        comptime assert(T == u32 or T == u64);

        assert(reader.offset <= reader.bytes.len);

        const size = @sizeOf(T);

        if (reader.bytes.len - reader.offset < size) return error.Truncated;

        const bytes = reader.bytes[reader.offset..][0..size];

        reader.offset += size;

        return std.mem.readInt(T, bytes, .little);
    }

    fn delimited(reader: *Reader) Error![]const u8 {
        assert(reader.offset <= reader.bytes.len);

        const length = try reader.varint();

        if (length > reader.bytes.len - reader.offset) return error.LengthInvalid;

        const start = reader.offset;

        reader.offset += @intCast(length);

        assert(reader.offset <= reader.bytes.len);

        return reader.bytes[start..reader.offset];
    }
};

pub const Writer = struct {
    buffer: []u8,
    length: u32,

    pub fn init(buffer: []u8) Writer {
        assert(buffer.len > 0);
        assert(buffer.len <= message_bytes_max);

        return .{ .buffer = buffer, .length = 0 };
    }

    pub fn written(writer: *const Writer) []const u8 {
        assert(writer.length <= writer.buffer.len);
        assert(writer.buffer.len > 0);

        return writer.buffer[0..writer.length];
    }

    pub fn field(writer: *Writer, entry: *const Field) WriteError!void {
        assert(entry.number > 0);
        assert(entry.number <= field_number_max);

        const key = @as(u64, entry.number) << 3;
        const size = field_size(entry);
        const start = writer.length;

        if (writer.buffer.len - writer.length < size) return error.BufferFull;

        switch (entry.value) {
            .varint => |value| {
                writer.varint(key);
                writer.varint(value);
            },
            .fixed32 => |value| {
                var bytes: [4]u8 = undefined;

                std.mem.writeInt(u32, &bytes, value, .little);

                writer.varint(key | 5);
                writer.raw(&bytes);
            },
            .fixed64 => |value| {
                var bytes: [8]u8 = undefined;

                std.mem.writeInt(u64, &bytes, value, .little);

                writer.varint(key | 1);
                writer.raw(&bytes);
            },
            .bytes => |bytes| {
                writer.varint(key | 2);
                writer.varint(bytes.len);
                writer.raw(bytes);
            },
        }

        assert(writer.length == start + size);
    }

    fn varint(writer: *Writer, value: u64) void {
        assert(writer.length + varint_length(value) <= writer.buffer.len);

        var remaining = value;
        var index: u32 = 0;

        while (index < varint_bytes_max) : (index += 1) {
            const low: u8 = @truncate(remaining & 0x7f);

            remaining >>= 7;

            if (remaining == 0) return writer.raw(&.{low});

            writer.raw(&.{low | 0x80});
        }

        unreachable;
    }

    fn raw(writer: *Writer, bytes: []const u8) void {
        assert(writer.length + bytes.len <= writer.buffer.len);
        assert(bytes.len <= message_bytes_max);

        @memcpy(writer.buffer[writer.length..][0..bytes.len], bytes);

        writer.length += @intCast(bytes.len);
    }
};

pub const field_number_max: u32 = (1 << 29) - 1;
pub const message_bytes_max: u32 = 1 << 30;
pub const varint_bytes_max: u32 = 10;

comptime {
    assert(field_number_max > 0);
    assert(varint_bytes_max * 7 >= 64);
}

pub fn varint_length(value: u64) u32 {
    return switch (value) {
        0...(1 << 7) - 1 => 1,
        (1 << 7)...(1 << 14) - 1 => 2,
        (1 << 14)...(1 << 21) - 1 => 3,
        (1 << 21)...(1 << 28) - 1 => 4,
        (1 << 28)...(1 << 35) - 1 => 5,
        (1 << 35)...(1 << 42) - 1 => 6,
        (1 << 42)...(1 << 49) - 1 => 7,
        (1 << 49)...(1 << 56) - 1 => 8,
        (1 << 56)...(1 << 63) - 1 => 9,
        else => 10,
    };
}

fn field_size(entry: *const Field) u32 {
    assert(entry.number > 0);
    assert(entry.number <= field_number_max);

    const key_size = varint_length(@as(u64, entry.number) << 3);

    const payload_size: u64 = switch (entry.value) {
        .varint => |value| varint_length(value),
        .fixed32 => 4,
        .fixed64 => 8,
        .bytes => |bytes| varint_length(bytes.len) + bytes.len,
    };

    assert(payload_size >= 1);

    return key_size + @as(u32, @intCast(payload_size));
}

const testing = std.testing;

fn expect_field(reader: *Reader, number: u32) !Value {
    assert(number > 0);
    assert(reader.offset <= reader.bytes.len);

    const next = try reader.next();

    switch (next) {
        .end => return error.TestUnexpectedResult,
        .field => |found| {
            try testing.expectEqual(number, found.number);

            return found.value;
        },
    }
}

fn expect_end(reader: *Reader) !void {
    assert(reader.offset <= reader.bytes.len);

    const next = try reader.next();

    try testing.expectEqual(Next.end, next);
}

test "the reader decodes each wire type against hand-encoded bytes" {
    const bytes = [_]u8{
        0x08, 0x96, 0x01,
        0x12, 0x03, 'a',
        'b',  'c',  0x1d,
        0x01, 0x02, 0x03,
        0x04, 0x21, 0x08,
        0x07, 0x06, 0x05,
        0x04, 0x03, 0x02,
        0x01,
    };

    var reader = Reader.init(&bytes);
    const first = try expect_field(&reader, 1);
    const second = try expect_field(&reader, 2);
    const third = try expect_field(&reader, 3);
    const fourth = try expect_field(&reader, 4);

    try testing.expectEqual(@as(u64, 150), first.varint);
    try testing.expectEqualStrings("abc", second.bytes);
    try testing.expectEqual(@as(u32, 0x04030201), third.fixed32);
    try testing.expectEqual(@as(u64, 0x0102030405060708), fourth.fixed64);
    try expect_end(&reader);
}

test "a length past the end of the message is rejected" {
    const bytes = [_]u8{ 0x12, 0x05, 'a', 'b' };
    var reader = Reader.init(&bytes);
    const result = reader.next();

    try testing.expectError(error.LengthInvalid, result);
}

test "a varint longer than ten bytes is rejected" {
    const bytes = [_]u8{ 0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x02 };
    var reader = Reader.init(&bytes);
    const result = reader.next();

    try testing.expectError(error.VarintOverlong, result);
}

test "the largest varint decodes to every bit set" {
    const bytes = [_]u8{ 0x08, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01 };
    var reader = Reader.init(&bytes);
    const found = try expect_field(&reader, 1);
    const value: i64 = @bitCast(found.varint);

    try testing.expectEqual(std.math.maxInt(u64), found.varint);
    try testing.expectEqual(@as(i64, -1), value);
}

test "the writer round trips through the reader" {
    var storage: [64]u8 = undefined;
    var writer = Writer.init(&storage);
    const largest = std.math.maxInt(u64);

    try writer.field(&.{ .number = 1, .value = .{ .varint = 300 } });
    try writer.field(&.{ .number = 2, .value = .{ .bytes = "conv" } });
    try writer.field(&.{ .number = 5, .value = .{ .fixed32 = 0x3f800000 } });
    try writer.field(&.{ .number = 6, .value = .{ .fixed64 = 0x0102030405060708 } });
    try writer.field(&.{ .number = field_number_max, .value = .{ .varint = largest } });

    var reader = Reader.init(writer.written());
    const first = try expect_field(&reader, 1);
    const second = try expect_field(&reader, 2);
    const third = try expect_field(&reader, 5);
    const fourth = try expect_field(&reader, 6);
    const fifth = try expect_field(&reader, field_number_max);

    try testing.expectEqual(@as(u64, 300), first.varint);
    try testing.expectEqualStrings("conv", second.bytes);
    try testing.expectEqual(@as(u32, 0x3f800000), third.fixed32);
    try testing.expectEqual(@as(u64, 0x0102030405060708), fourth.fixed64);
    try testing.expectEqual(largest, fifth.varint);
    try expect_end(&reader);
}

test "the writer refuses to overrun its buffer" {
    var storage: [3]u8 = undefined;
    var writer = Writer.init(&storage);
    const entry: Field = .{ .number = 1, .value = .{ .bytes = "abc" } };

    try testing.expectError(error.BufferFull, writer.field(&entry));
    try testing.expectEqual(@as(u32, 0), writer.length);
}

test "varint lengths follow the seven bit groups" {
    try testing.expectEqual(@as(u32, 1), varint_length(0));
    try testing.expectEqual(@as(u32, 9), varint_length((1 << 63) - 1));
    try testing.expectEqual(@as(u32, 1), varint_length(127));
    try testing.expectEqual(@as(u32, 2), varint_length(128));
    try testing.expectEqual(@as(u32, 10), varint_length(std.math.maxInt(u64)));
}

test "group wire types are unsupported" {
    const bytes = [_]u8{ 0x0b, 0x0c };
    var reader = Reader.init(&bytes);
    const result = reader.next();

    try testing.expectError(error.WireUnsupported, result);
}
