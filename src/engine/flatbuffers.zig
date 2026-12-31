const std = @import("std");

const assert = std.debug.assert;

pub const Error = error{
    FieldInvalid,
    FieldMissing,
    OffsetInvalid,
    TableInvalid,
    VectorInvalid,
};

pub const WriteError = error{
    BufferFull,
};

pub const Table = struct {
    bytes: []const u8,
    position: u32,
    size: u32,
    vtable: u32,
    vtable_size: u32,

    pub fn at(bytes: []const u8, position: u32) Error!Table {
        assert(bytes.len <= buffer_bytes_max);
        assert(position <= bytes.len);

        if (bytes.len - position < 4) return error.TableInvalid;

        const distance: i64 = read(i32, bytes, position);
        const vtable_signed = @as(i64, position) - distance;

        if (vtable_signed < 0) return error.TableInvalid;
        if (vtable_signed > bytes.len - 4) return error.TableInvalid;

        const vtable: u32 = @intCast(vtable_signed);
        const vtable_size: u32 = read(u16, bytes, vtable);
        const size: u32 = read(u16, bytes, vtable + 2);

        if (vtable_size < 4) return error.TableInvalid;
        if (vtable_size % 2 != 0) return error.TableInvalid;
        if (vtable_size > bytes.len - vtable) return error.TableInvalid;
        if (size < 4) return error.TableInvalid;
        if (size > bytes.len - position) return error.TableInvalid;

        return .{
            .bytes = bytes,
            .position = position,
            .size = size,
            .vtable = vtable,
            .vtable_size = vtable_size,
        };
    }

    pub fn present(table: *const Table, field: u32) bool {
        assert(field < fields_max);
        assert(table.vtable_size >= 4);

        return table.field_offset(field) != 0;
    }

    pub fn scalar(table: *const Table, comptime T: type, field: u32, default: T) Error!T {
        comptime assert(@typeInfo(T) == .int);

        assert(field < fields_max);

        const offset = table.field_offset(field);

        if (offset == 0) return default;
        if (offset + @sizeOf(T) > table.size) return error.FieldInvalid;

        return read(T, table.bytes, table.position + offset);
    }

    pub fn child(table: *const Table, field: u32) Error!Table {
        assert(field < fields_max);
        assert(table.size >= 4);

        const target = try table.reference(field);

        return Table.at(table.bytes, target);
    }

    pub fn vector(table: *const Table, comptime T: type, field: u32) Error!Vector {
        comptime assert(@typeInfo(T) == .int);

        assert(field < fields_max);

        if (!table.present(field)) return Vector.empty(table.bytes, @sizeOf(T));

        const target = try table.reference(field);

        return Vector.at(table.bytes, .{ .element_size = @sizeOf(T), .position = target });
    }

    pub fn string(table: *const Table, field: u32) Error![]const u8 {
        assert(field < fields_max);
        assert(table.size >= 4);

        const characters = try table.vector(u8, field);

        return characters.raw();
    }

    fn field_offset(table: *const Table, field: u32) u32 {
        assert(field < fields_max);
        assert(table.vtable + table.vtable_size <= table.bytes.len);

        const slot = 4 + 2 * field;

        if (slot + 2 > table.vtable_size) return 0;

        const offset: u32 = read(u16, table.bytes, table.vtable + slot);

        assert(offset <= std.math.maxInt(u16));

        return offset;
    }

    fn reference(table: *const Table, field: u32) Error!u32 {
        assert(field < fields_max);
        assert(table.position + table.size <= table.bytes.len);

        const offset = table.field_offset(field);

        if (offset == 0) return error.FieldMissing;
        if (offset > table.size - 4) return error.FieldInvalid;

        const target = try follow(table.bytes, table.position + offset);

        assert(target > table.position);

        return target;
    }
};

pub const Vector = struct {
    bytes: []const u8,
    count: u32,
    element_size: u32,
    first: u32,

    const Location = struct {
        element_size: u32,
        position: u32,
    };

    fn at(bytes: []const u8, location: Location) Error!Vector {
        assert(location.element_size > 0);
        assert(location.position <= bytes.len);

        if (bytes.len - location.position < 4) return error.VectorInvalid;

        const count: u32 = read(u32, bytes, location.position);
        const first = location.position + 4;
        const span = @as(u64, count) * location.element_size;

        if (span > bytes.len - first) return error.VectorInvalid;

        return .{
            .bytes = bytes,
            .count = count,
            .element_size = location.element_size,
            .first = first,
        };
    }

    fn empty(bytes: []const u8, element_size: u32) Vector {
        assert(element_size > 0);
        assert(bytes.len <= buffer_bytes_max);

        return .{ .bytes = bytes, .count = 0, .element_size = element_size, .first = 0 };
    }

    pub fn scalar(vector: *const Vector, comptime T: type, index: u32) T {
        comptime assert(@typeInfo(T) == .int);

        assert(index < vector.count);
        assert(vector.element_size == @sizeOf(T));

        return read(T, vector.bytes, vector.first + index * vector.element_size);
    }

    pub fn table(vector: *const Vector, index: u32) Error!Table {
        assert(index < vector.count);
        assert(vector.element_size == 4);

        const target = try follow(vector.bytes, vector.first + index * 4);

        return Table.at(vector.bytes, target);
    }

    pub fn raw(vector: *const Vector) []const u8 {
        assert(vector.first + vector.count * vector.element_size <= vector.bytes.len);
        assert(vector.element_size > 0);

        return vector.bytes[vector.first..][0 .. vector.count * vector.element_size];
    }
};

pub const Field = struct {
    size: u32,
    value: u64,

    pub const reference: Field = .{ .size = 4, .value = 0 };
};

pub const Built = struct {
    count: u32,
    fields: [fields_max]u32,
    position: u32,

    pub fn field(built: *const Built, index: u32) u32 {
        assert(index < built.count);
        assert(built.fields[index] > built.position);

        return built.fields[index];
    }
};

pub const Offsets = struct {
    count: u32,
    position: u32,

    pub fn element(offsets: Offsets, index: u32) u32 {
        assert(index < offsets.count);
        assert(offsets.position % 4 == 0);

        return offsets.position + 4 + 4 * index;
    }
};

pub const Reference = struct {
    source: u32,
    target: u32,
};

pub const Writer = struct {
    buffer: []u8,
    length: u32,

    pub fn init(buffer: []u8) Writer {
        assert(buffer.len >= 8);
        assert(buffer.len <= buffer_bytes_max);

        @memset(buffer, 0);

        return .{ .buffer = buffer, .length = 0 };
    }

    pub fn written(writer: *const Writer) []const u8 {
        assert(writer.length <= writer.buffer.len);
        assert(writer.buffer.len > 0);

        return writer.buffer[0..writer.length];
    }

    pub fn header(writer: *Writer, identifier: *const [4]u8) WriteError!u32 {
        assert(writer.length == 0);
        assert(identifier.len == 4);

        const position = try writer.reserve(.{ .alignment = 4, .size = 8 });

        @memcpy(writer.buffer[position + 4 ..][0..4], identifier);

        return position;
    }

    pub fn table(writer: *Writer, fields: []const ?Field) WriteError!Built {
        assert(fields.len <= fields_max);
        assert(writer.length <= writer.buffer.len);

        const vtable_size: u32 = 4 + 2 * @as(u32, @intCast(fields.len));
        const vtable = try writer.reserve(.{ .alignment = 2, .size = vtable_size });
        var built: Built = .{ .count = @intCast(fields.len), .fields = @splat(0), .position = 0 };
        var size: u32 = 4;

        for (fields) |entry| {
            if (entry) |value| size = std.mem.alignForward(u32, size, value.size) + value.size;
        }

        built.position = try writer.reserve(.{ .alignment = 8, .size = size });

        const distance: i32 = @intCast(built.position - vtable);

        write(i32, writer.buffer, .{ .position = built.position, .value = distance });
        write(u16, writer.buffer, .{ .position = vtable, .value = @intCast(vtable_size) });
        write(u16, writer.buffer, .{ .position = vtable + 2, .value = @intCast(size) });

        var cursor: u32 = 4;

        for (fields, 0..) |entry, index| {
            const value = entry orelse continue;
            const slot = vtable + 4 + 2 * @as(u32, @intCast(index));

            cursor = std.mem.alignForward(u32, cursor, value.size);
            built.fields[index] = built.position + cursor;
            writer.field_store(built.position + cursor, value);
            write(u16, writer.buffer, .{ .position = slot, .value = @intCast(cursor) });
            cursor += value.size;
        }

        assert(cursor == size);

        return built;
    }

    pub fn vector(writer: *Writer, comptime T: type, values: []const T) WriteError!u32 {
        comptime assert(@typeInfo(T) == .int);

        assert(values.len <= buffer_bytes_max);

        const size: u32 = @intCast(values.len * @sizeOf(T));
        const position = try writer.reserve(.{ .alignment = 4, .size = 4 + size });

        write(u32, writer.buffer, .{ .position = position, .value = @intCast(values.len) });

        for (values, 0..) |value, index| {
            const element = position + 4 + @as(u32, @intCast(index)) * @sizeOf(T);

            write(T, writer.buffer, .{ .position = element, .value = value });
        }

        assert(writer.length == position + 4 + size);

        return position;
    }

    pub fn offsets(writer: *Writer, count: u32) WriteError!Offsets {
        assert(count <= fields_max);
        assert(writer.length <= writer.buffer.len);

        const zeros: [fields_max]u32 = @splat(0);
        const position = try writer.vector(u32, zeros[0..count]);

        return .{ .count = count, .position = position };
    }

    pub fn link(writer: *Writer, reference: Reference) void {
        assert(reference.target > reference.source);
        assert(reference.source + 4 <= writer.length);

        const distance = reference.target - reference.source;

        write(u32, writer.buffer, .{ .position = reference.source, .value = distance });
    }

    fn field_store(writer: *Writer, position: u32, entry: Field) void {
        assert(position + entry.size <= writer.length);
        assert(entry.size > 0);

        const value = entry.value;

        switch (entry.size) {
            1 => writer.buffer[position] = @truncate(value),
            2 => write(u16, writer.buffer, .{ .position = position, .value = @truncate(value) }),
            4 => write(u32, writer.buffer, .{ .position = position, .value = @truncate(value) }),
            8 => write(u64, writer.buffer, .{ .position = position, .value = value }),
            else => unreachable,
        }
    }

    fn reserve(writer: *Writer, request: Request) WriteError!u32 {
        assert(request.alignment > 0);
        assert(request.size > 0);

        const position = std.mem.alignForward(u32, writer.length, request.alignment);

        if (position > writer.buffer.len) return error.BufferFull;
        if (request.size > writer.buffer.len - position) return error.BufferFull;

        writer.length = position + request.size;

        assert(writer.length <= writer.buffer.len);

        return position;
    }
};

const Request = struct {
    alignment: u32,
    size: u32,
};

pub const buffer_bytes_max: u32 = 1 << 30;
pub const fields_max: u32 = 32;

comptime {
    assert(fields_max >= 16);
    assert(buffer_bytes_max <= std.math.maxInt(u32));
}

pub fn root(bytes: []const u8) Error!Table {
    assert(bytes.len <= buffer_bytes_max);

    if (bytes.len < 4) return error.OffsetInvalid;

    const target = try follow(bytes, 0);

    return Table.at(bytes, target);
}

pub fn identifier_matches(bytes: []const u8, identifier: *const [4]u8) bool {
    assert(bytes.len <= buffer_bytes_max);
    assert(identifier.len == 4);

    if (bytes.len < 8) return false;

    return std.mem.eql(u8, bytes[4..8], identifier);
}

fn follow(bytes: []const u8, position: u32) Error!u32 {
    assert(bytes.len <= buffer_bytes_max);
    assert(position <= bytes.len);

    if (bytes.len - position < 4) return error.OffsetInvalid;

    const distance: u32 = read(u32, bytes, position);

    if (distance > bytes.len - position) return error.OffsetInvalid;

    const target = position + distance;

    assert(target <= bytes.len);

    return target;
}

fn read(comptime T: type, bytes: []const u8, position: u32) T {
    comptime assert(@typeInfo(T) == .int);

    assert(position <= bytes.len);
    assert(bytes.len - position >= @sizeOf(T));

    return std.mem.readInt(T, bytes[position..][0..@sizeOf(T)], .little);
}

fn WriteType(comptime T: type) type {
    return struct {
        position: u32,
        value: T,
    };
}

fn write(comptime T: type, buffer: []u8, entry: WriteType(T)) void {
    comptime assert(@typeInfo(T) == .int);

    assert(entry.position <= buffer.len);
    assert(buffer.len - entry.position >= @sizeOf(T));

    std.mem.writeInt(T, buffer[entry.position..][0..@sizeOf(T)], entry.value, .little);
}

const testing = std.testing;

test "a written table reads back its scalars, string, and vector" {
    var storage: [256]u8 = undefined;
    var writer = Writer.init(&storage);
    const start = try writer.header("TEST");

    const built = try writer.table(&.{
        .{ .size = 4, .value = 7 },
        null,
        Field.reference,
        .{ .size = 1, .value = 0xfe },
        Field.reference,
    });

    writer.link(.{ .source = start, .target = built.position });
    writer.link(.{ .source = built.field(2), .target = try writer.vector(u8, "face") });
    writer.link(.{ .source = built.field(4), .target = try writer.vector(i32, &.{ 1, 128, -3 }) });

    const bytes = writer.written();
    const table = try root(bytes);

    try testing.expect(identifier_matches(bytes, "TEST"));
    try testing.expectEqual(@as(u32, 7), try table.scalar(u32, 0, 0));
    try testing.expectEqual(@as(i32, 42), try table.scalar(i32, 1, 42));
    try testing.expectEqual(@as(i8, -2), try table.scalar(i8, 3, 0));
    try testing.expectEqualStrings("face", try table.string(2));

    const values = try table.vector(i32, 4);

    try testing.expectEqual(@as(u32, 3), values.count);
    try testing.expectEqual(@as(i32, -3), values.scalar(i32, 2));
    try testing.expect(!table.present(1));
    try testing.expectEqual(@as(u32, 0), (try table.vector(i32, 1)).count);
    try testing.expectError(error.FieldMissing, table.child(1));
}

test "offsets and lengths past the end are rejected" {
    var storage: [64]u8 = undefined;
    var writer = Writer.init(&storage);
    const start = try writer.header("TEST");
    const built = try writer.table(&.{Field.reference});
    const name = try writer.vector(u8, "abc");

    writer.link(.{ .source = start, .target = built.position });
    writer.link(.{ .source = built.field(0), .target = name });

    const bytes = storage[0..writer.length];

    try testing.expectEqualStrings("abc", try (try root(bytes)).string(0));

    write(u32, &storage, .{ .position = name, .value = 1000 });

    try testing.expectError(error.VectorInvalid, (try root(bytes)).string(0));

    write(u32, &storage, .{ .position = built.field(0), .value = 0xffff_fff0 });

    try testing.expectError(error.OffsetInvalid, (try root(bytes)).string(0));

    write(u32, &storage, .{ .position = 0, .value = 28 });

    try testing.expectError(error.OffsetInvalid, root(bytes[0..8]));
    try testing.expectError(error.TableInvalid, root(bytes));
}

test "a vtable outside the buffer or smaller than its header is rejected" {
    var bytes: [16]u8 = @splat(0);

    write(u32, &bytes, .{ .position = 0, .value = 8 });
    write(i32, &bytes, .{ .position = 8, .value = 100 });

    try testing.expectError(error.TableInvalid, root(&bytes));

    write(i32, &bytes, .{ .position = 8, .value = 4 });
    write(u16, &bytes, .{ .position = 4, .value = 2 });

    try testing.expectError(error.TableInvalid, root(&bytes));

    write(u16, &bytes, .{ .position = 4, .value = 4 });
    write(u16, &bytes, .{ .position = 6, .value = 12 });

    try testing.expectError(error.TableInvalid, root(&bytes));

    write(u16, &bytes, .{ .position = 6, .value = 4 });

    const table = try root(&bytes);

    try testing.expect(!table.present(0));
    try testing.expectEqual(@as(u32, 9), try table.scalar(u32, 0, 9));
}

test "a scalar wider than its table is rejected" {
    var storage: [32]u8 = undefined;
    var writer = Writer.init(&storage);
    const start = try writer.header("TEST");
    const built = try writer.table(&.{ null, .{ .size = 2, .value = 9 } });

    writer.link(.{ .source = start, .target = built.position });

    const table = try root(writer.written());

    try testing.expectEqual(@as(u32, 6), table.size);
    try testing.expectEqual(@as(u16, 9), try table.scalar(u16, 1, 0));
    try testing.expectError(error.FieldInvalid, table.scalar(u64, 1, 0));
}
