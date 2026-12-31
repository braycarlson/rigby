const std = @import("std");

const assert = std.debug.assert;

pub const File = struct {
    alignment: u32,
    bytes: []const u8,
    data_offset: u64,
    tensor_count: u32,
    tensors_offset: u64,
    value_count: u32,

    pub const Kind = enum(u32) {
        uint8 = 0,
        int8 = 1,
        uint16 = 2,
        int16 = 3,
        uint32 = 4,
        int32 = 5,
        float32 = 6,
        boolean = 7,
        string = 8,
        array = 9,
        uint64 = 10,
        int64 = 11,
        float64 = 12,
    };

    pub const Array = struct {
        bytes: []const u8,
        count: u64,
        kind: Kind,
    };

    pub const Value = union(Kind) {
        uint8: u8,
        int8: i8,
        uint16: u16,
        int16: i16,
        uint32: u32,
        int32: i32,
        float32: f32,
        boolean: bool,
        string: []const u8,
        array: Array,
        uint64: u64,
        int64: i64,
        float64: f64,
    };

    pub const Tensor = struct {
        dimensions: [rank_max]u64,
        name: []const u8,
        rank: u32,
        values: []align(1) const f32,
    };

    pub const Tensors = struct {
        cursor: Cursor,
        file: *const File,
        remaining: u32,

        pub fn next(iterator: *Tensors) ?Tensor {
            assert(iterator.remaining <= iterator.file.tensor_count);
            assert(iterator.cursor.position <= iterator.file.data_offset);

            if (iterator.remaining == 0) return null;

            iterator.remaining -= 1;

            const alignment = iterator.file.alignment;

            const descriptor = descriptor_read(&iterator.cursor, alignment) catch |err| {
                switch (err) {
                    error.FileInvalid, error.FileUnsupported => unreachable,
                }
            };

            const start = iterator.file.data_offset + descriptor.offset;
            const data = iterator.file.bytes[start..][0 .. descriptor.element_count * 4];

            const result: Tensor = .{
                .dimensions = descriptor.dimensions,
                .name = descriptor.name,
                .rank = descriptor.rank,
                .values = std.mem.bytesAsSlice(f32, data),
            };

            assert(result.values.len == descriptor.element_count);

            return result;
        }
    };

    pub fn init(bytes: []const u8) ParseError!File {
        assert(bytes.len <= file_bytes_max);
        assert(header_size == 24);

        if (bytes.len < header_size) return error.FileInvalid;

        var cursor: Cursor = .{ .bytes = bytes, .position = 0 };

        if (try cursor.int(u32) != magic) return error.FileInvalid;
        if (try cursor.int(u32) != version) return error.FileUnsupported;

        const tensor_count = try cursor.int(u64);
        const value_count = try cursor.int(u64);

        if (tensor_count > tensors_max) return error.FileUnsupported;
        if (value_count > values_max) return error.FileUnsupported;

        const alignment = try values_check(&cursor, @intCast(value_count));
        const tensors_offset = cursor.position;
        const section: Section = .{ .alignment = alignment, .count = @intCast(tensor_count) };
        const end = try descriptors_check(&cursor, section);
        const data_offset = std.mem.alignForward(u64, end, alignment);

        if (data_offset > bytes.len) return error.FileInvalid;

        const result: File = .{
            .alignment = alignment,
            .bytes = bytes,
            .data_offset = data_offset,
            .tensor_count = @intCast(tensor_count),
            .tensors_offset = tensors_offset,
            .value_count = @intCast(value_count),
        };

        try result.extents_check();

        assert(result.data_offset % result.alignment == 0);
        assert(result.tensors_offset >= header_size);

        return result;
    }

    pub fn tensor(file: *const File, name: []const u8) Error!Tensor {
        assert(name.len > 0);
        assert(file.tensor_count <= tensors_max);

        var all = file.tensors();

        for (0..file.tensor_count) |_| {
            const candidate = all.next() orelse break;

            if (std.mem.eql(u8, candidate.name, name)) return candidate;
        }

        return error.TensorMissing;
    }

    pub fn tensors(file: *const File) Tensors {
        assert(file.tensors_offset <= file.data_offset);
        assert(file.tensor_count <= tensors_max);

        return .{
            .cursor = .{ .bytes = file.bytes, .position = file.tensors_offset },
            .file = file,
            .remaining = file.tensor_count,
        };
    }

    pub fn value(file: *const File, key: []const u8) Error!Value {
        assert(key.len > 0);
        assert(file.value_count <= values_max);

        var cursor: Cursor = .{ .bytes = file.bytes, .position = header_size };

        for (0..file.value_count) |_| {
            const entry = entry_read(&cursor) catch |err| switch (err) {
                error.FileInvalid, error.FileUnsupported => unreachable,
            };

            if (std.mem.eql(u8, entry.key, key)) {
                return value_read(&cursor, entry.kind) catch |err| switch (err) {
                    error.FileInvalid, error.FileUnsupported => unreachable,
                };
            }

            value_skip(&cursor, entry.kind) catch |err| switch (err) {
                error.FileInvalid, error.FileUnsupported => unreachable,
            };
        }

        assert(cursor.position == file.tensors_offset);

        return error.KeyMissing;
    }

    fn extents_check(file: *const File) ParseError!void {
        assert(file.data_offset <= file.bytes.len);
        assert(file.tensor_count <= tensors_max);

        var cursor: Cursor = .{ .bytes = file.bytes, .position = file.tensors_offset };
        const room = file.bytes.len - file.data_offset;

        for (0..file.tensor_count) |_| {
            const descriptor = try descriptor_read(&cursor, file.alignment);

            if (descriptor.offset > room) return error.FileInvalid;
            if (descriptor.element_count * 4 > room - descriptor.offset) return error.FileInvalid;
        }

        assert(cursor.position <= file.data_offset);
    }
};

pub const Error = ParseError || error{
    KeyMissing,
    TensorMissing,
};

pub const ParseError = error{
    FileInvalid,
    FileUnsupported,
};

const Cursor = struct {
    bytes: []const u8,
    position: u64,

    fn take(cursor: *Cursor, count: u64) ParseError![]const u8 {
        assert(cursor.position <= cursor.bytes.len);
        assert(cursor.bytes.len <= file_bytes_max);

        if (count > cursor.bytes.len - cursor.position) return error.FileInvalid;

        const result = cursor.bytes[cursor.position..][0..count];

        cursor.position += count;

        assert(cursor.position <= cursor.bytes.len);

        return result;
    }

    fn int(cursor: *Cursor, comptime T: type) ParseError!T {
        comptime assert(@typeInfo(T) == .int);
        comptime assert(@sizeOf(T) <= 8);

        const span = try cursor.take(@sizeOf(T));

        return std.mem.readInt(T, span[0..@sizeOf(T)], .little);
    }

    fn string(cursor: *Cursor, bytes_max: u32) ParseError![]const u8 {
        assert(bytes_max > 0);
        assert(bytes_max <= string_bytes_max);

        const length = try cursor.int(u64);

        if (length > bytes_max) return error.FileUnsupported;

        return cursor.take(length);
    }
};

const Section = struct {
    alignment: u32,
    count: u32,
};

const Entry = struct {
    key: []const u8,
    kind: File.Kind,
};

const Descriptor = struct {
    dimensions: [rank_max]u64,
    element_count: u64,
    name: []const u8,
    offset: u64,
    rank: u32,
};

pub const array_count_max: u64 = 1 << 20;
pub const element_count_max: u64 = 1 << 28;
pub const file_bytes_max: u64 = 1 << 32;
pub const key_bytes_max: u32 = 256;
pub const name_bytes_max: u32 = 64;
pub const rank_max: u32 = 4;
pub const string_bytes_max: u32 = 1 << 16;
pub const tensors_max: u32 = 1024;
pub const values_max: u32 = 1024;
const alignment_default: u32 = 32;
const alignment_key = "general.alignment";
const alignment_max: u32 = 1 << 16;
const header_size: u32 = 24;
const magic: u32 = 0x46554747;
const type_float32: u32 = 0;
const version: u32 = 3;

comptime {
    assert(std.math.isPowerOfTwo(alignment_default));
    assert(alignment_default <= alignment_max);
    assert(key_bytes_max <= string_bytes_max);
    assert(name_bytes_max <= string_bytes_max);
    assert(element_count_max * 4 <= file_bytes_max);
    assert(std.mem.readInt(u32, "GGUF", .little) == magic);
}

fn entry_read(cursor: *Cursor) ParseError!Entry {
    assert(cursor.position <= cursor.bytes.len);
    assert(cursor.position >= header_size);

    const key = try cursor.string(key_bytes_max);
    const kind = try kind_read(cursor);
    const result: Entry = .{ .key = key, .kind = kind };

    assert(result.key.len <= key_bytes_max);

    return result;
}

fn values_check(cursor: *Cursor, count: u32) ParseError!u32 {
    assert(count <= values_max);
    assert(cursor.position == header_size);

    var alignment = alignment_default;

    for (0..count) |_| {
        const entry = try entry_read(cursor);
        const kind = entry.kind;

        if (std.mem.eql(u8, entry.key, alignment_key)) {
            if (kind != .uint32) return error.FileInvalid;

            const position = cursor.position;
            const candidate = try cursor.int(u32);

            cursor.position = position;

            if (candidate == 0) return error.FileInvalid;
            if (!std.math.isPowerOfTwo(candidate)) return error.FileInvalid;
            if (candidate > alignment_max) return error.FileUnsupported;

            alignment = candidate;
        }

        try value_skip(cursor, kind);
    }

    assert(std.math.isPowerOfTwo(alignment));
    assert(alignment <= alignment_max);

    return alignment;
}

fn descriptors_check(cursor: *Cursor, section: Section) ParseError!u64 {
    assert(section.count <= tensors_max);
    assert(std.math.isPowerOfTwo(section.alignment));

    for (0..section.count) |_| {
        _ = try descriptor_read(cursor, section.alignment);
    }

    assert(cursor.position <= cursor.bytes.len);

    return cursor.position;
}

fn descriptor_read(cursor: *Cursor, alignment: u32) ParseError!Descriptor {
    assert(std.math.isPowerOfTwo(alignment));
    assert(cursor.position <= cursor.bytes.len);

    const name = try cursor.string(name_bytes_max);
    const rank = try cursor.int(u32);

    if (rank == 0) return error.FileInvalid;
    if (rank > rank_max) return error.FileUnsupported;

    var dimensions: [rank_max]u64 = @splat(1);
    var element_count: u64 = 1;

    for (dimensions[0..rank]) |*dimension| {
        dimension.* = try cursor.int(u64);

        if (dimension.* == 0) return error.FileInvalid;
        if (dimension.* > element_count_max) return error.FileUnsupported;

        element_count *= dimension.*;

        if (element_count > element_count_max) return error.FileUnsupported;
    }

    if (try cursor.int(u32) != type_float32) return error.FileUnsupported;

    const offset = try cursor.int(u64);

    if (offset % alignment != 0) return error.FileInvalid;

    const result: Descriptor = .{
        .dimensions = dimensions,
        .element_count = element_count,
        .name = name,
        .offset = offset,
        .rank = rank,
    };

    assert(result.element_count > 0);
    assert(result.element_count <= element_count_max);

    return result;
}

fn kind_read(cursor: *Cursor) ParseError!File.Kind {
    assert(cursor.position <= cursor.bytes.len);
    assert(@typeInfo(File.Kind).@"enum".field_names.len == 13);

    const raw = try cursor.int(u32);

    return std.enums.fromInt(File.Kind, raw) orelse error.FileInvalid;
}

fn scalar_size(kind: File.Kind) u32 {
    assert(kind != .string);
    assert(kind != .array);

    const result: u32 = switch (kind) {
        .uint8, .int8, .boolean => 1,
        .uint16, .int16 => 2,
        .uint32, .int32, .float32 => 4,
        .uint64, .int64, .float64 => 8,
        .string, .array => unreachable,
    };

    assert(std.math.isPowerOfTwo(result));

    return result;
}

fn value_skip(cursor: *Cursor, kind: File.Kind) ParseError!void {
    assert(cursor.position <= cursor.bytes.len);
    assert(@backingInt(kind) <= @backingInt(File.Kind.float64));

    switch (kind) {
        .string => _ = try cursor.string(string_bytes_max),
        .array => _ = try array_read(cursor),
        .boolean => {
            const byte = try cursor.int(u8);

            if (byte > 1) return error.FileInvalid;
        },
        else => _ = try cursor.take(scalar_size(kind)),
    }
}

fn array_read(cursor: *Cursor) ParseError!File.Array {
    assert(cursor.position <= cursor.bytes.len);
    assert(array_count_max > 0);

    const kind = try kind_read(cursor);
    const count = try cursor.int(u64);

    if (kind == .array) return error.FileUnsupported;
    if (count > array_count_max) return error.FileUnsupported;

    const start = cursor.position;

    switch (kind) {
        .string => for (0..count) |_| {
            _ = try cursor.string(string_bytes_max);
        },
        .boolean => for (0..count) |_| {
            if (try cursor.int(u8) > 1) return error.FileInvalid;
        },
        else => _ = try cursor.take(count * scalar_size(kind)),
    }

    const result: File.Array = .{
        .bytes = cursor.bytes[start..cursor.position],
        .count = count,
        .kind = kind,
    };

    assert(result.bytes.len >= result.count);

    return result;
}

fn value_read(cursor: *Cursor, kind: File.Kind) ParseError!File.Value {
    assert(cursor.position <= cursor.bytes.len);
    assert(@backingInt(kind) <= @backingInt(File.Kind.float64));

    return switch (kind) {
        .uint8 => .{ .uint8 = try cursor.int(u8) },
        .int8 => .{ .int8 = try cursor.int(i8) },
        .uint16 => .{ .uint16 = try cursor.int(u16) },
        .int16 => .{ .int16 = try cursor.int(i16) },
        .uint32 => .{ .uint32 = try cursor.int(u32) },
        .int32 => .{ .int32 = try cursor.int(i32) },
        .float32 => .{ .float32 = @bitCast(try cursor.int(u32)) },
        .boolean => .{ .boolean = try cursor.int(u8) == 1 },
        .string => .{ .string = try cursor.string(string_bytes_max) },
        .array => .{ .array = try array_read(cursor) },
        .uint64 => .{ .uint64 = try cursor.int(u64) },
        .int64 => .{ .int64 = try cursor.int(i64) },
        .float64 => .{ .float64 = @bitCast(try cursor.int(u64)) },
    };
}

const testing = std.testing;

const fixture = @embedFile("fixtures/tensors.gguf");

test File {
    const file: File = try .init(fixture);
    const matrix = try file.tensor("matrix");

    try testing.expectEqual(@as(u32, 2), matrix.rank);
    try testing.expectEqualSlices(u64, &.{ 3, 2 }, matrix.dimensions[0..matrix.rank]);
    try testing.expectEqual(@as(f32, 5), matrix.values[5]);
    try testing.expectEqualStrings("fixture", (try file.value("general.architecture")).string);
    try testing.expectError(error.TensorMissing, file.tensor("absent"));
}

test "every tensor the gguf package wrote reads back with its shape, order, and values" {
    const file: File = try .init(fixture);

    try testing.expectEqual(@as(u32, 64), file.alignment);
    try testing.expectEqual(@as(u32, 3), file.tensor_count);
    try testing.expectEqual(@as(u64, 0), file.data_offset % 64);

    var tensors = file.tensors();
    const names = [_][]const u8{ "vector", "matrix", "volume" };
    const ranks = [_]u32{ 1, 2, 4 };
    const counts = [_]u32{ 3, 6, 8 };

    for (names, ranks, counts) |name, rank, count| {
        const tensor = tensors.next() orelse return error.TestUnexpectedResult;

        try testing.expectEqualStrings(name, tensor.name);
        try testing.expectEqual(rank, tensor.rank);
        try testing.expectEqual(@as(usize, count), tensor.values.len);
    }

    const after = tensors.next();

    try testing.expect(after == null);

    const vector = try file.tensor("vector");
    const volume = try file.tensor("volume");

    for (vector.values, 0..) |sample, index| {
        try testing.expectEqual(@as(f32, @floatFromInt(index + 1)), sample);
    }

    try testing.expectEqualSlices(u64, &.{ 2, 2, 1, 2 }, &volume.dimensions);

    for (volume.values, 0..) |sample, index| {
        try testing.expectEqual(@as(f32, @floatFromInt(index)) * 0.5, sample);
    }
}

test "each metadata value reads back as the type and value the gguf package wrote" {
    const file: File = try .init(fixture);

    try testing.expectEqual(@as(u8, 200), (try file.value("fixture.uint8")).uint8);
    try testing.expectEqual(@as(i8, -3), (try file.value("fixture.int8")).int8);
    try testing.expectEqual(@as(u16, 60000), (try file.value("fixture.uint16")).uint16);
    try testing.expectEqual(@as(i16, -30000), (try file.value("fixture.int16")).int16);
    try testing.expectEqual(@as(u32, 7), (try file.value("fixture.uint32")).uint32);
    try testing.expectEqual(@as(i32, -7), (try file.value("fixture.int32")).int32);
    try testing.expectEqual(@as(f32, 0.25), (try file.value("fixture.float32")).float32);
    try testing.expect((try file.value("fixture.bool")).boolean);
    try testing.expectEqualStrings("stored text", (try file.value("fixture.string")).string);
    try testing.expectEqual(@as(u64, 1 << 40), (try file.value("fixture.uint64")).uint64);
    try testing.expectEqual(@as(i64, -12), (try file.value("fixture.int64")).int64);
    try testing.expectEqual(@as(f64, 0.125), (try file.value("fixture.float64")).float64);
    try testing.expectEqual(@as(u32, 64), (try file.value("general.alignment")).uint32);

    const integers = (try file.value("fixture.integers")).array;
    const names = (try file.value("fixture.names")).array;

    try testing.expectEqual(File.Kind.int32, integers.kind);
    try testing.expectEqual(@as(u64, 3), integers.count);
    try testing.expectEqual(@as(i32, -2), std.mem.readInt(i32, integers.bytes[4..8], .little));
    try testing.expectEqual(File.Kind.string, names.kind);
    try testing.expectEqual(@as(u64, 2), names.count);
    try testing.expectEqual(@as(usize, 8 + 5 + 8 + 6), names.bytes.len);
    try testing.expectError(error.KeyMissing, file.value("fixture.absent"));
}

test "a truncated file, a foreign magic, or another version is refused" {
    const file: File = try .init(fixture);
    const volume = try file.tensor("volume");
    const end = @intFromPtr(volume.values.ptr) + 4 * volume.values.len - @intFromPtr(fixture.ptr);

    try testing.expect(end < fixture.len);
    try testing.expectError(error.FileInvalid, File.init(""));
    try testing.expectError(error.FileInvalid, File.init(fixture[0..23]));
    try testing.expectError(error.FileInvalid, File.init(fixture[0 .. end - 1]));

    _ = try File.init(fixture[0..end]);

    var changed: [fixture.len]u8 = undefined;

    @memcpy(&changed, fixture);
    changed[0] = 'X';

    try testing.expectError(error.FileInvalid, File.init(&changed));

    @memcpy(&changed, fixture);
    std.mem.writeInt(u32, changed[4..8], 2, .little);

    try testing.expectError(error.FileUnsupported, File.init(&changed));
}

test "a tensor that is not F32, or whose data falls past the end, is refused" {
    const file: File = try .init(fixture);
    var changed: [fixture.len]u8 = undefined;

    @memcpy(&changed, fixture);

    const name = std.mem.find(u8, fixture, "volume") orelse return error.TestUnexpectedResult;
    const kind_offset = name + "volume".len + 4 + 4 * 8;

    try testing.expect(kind_offset + 12 < file.data_offset);

    std.mem.writeInt(u32, changed[kind_offset..][0..4], 1, .little);

    try testing.expectError(error.FileUnsupported, File.init(&changed));

    @memcpy(&changed, fixture);

    const offset_field = changed[kind_offset + 4 ..][0..8];

    std.mem.writeInt(u64, offset_field, fixture.len, .little);

    try testing.expectError(error.FileInvalid, File.init(&changed));

    std.mem.writeInt(u64, offset_field, 65, .little);

    try testing.expectError(error.FileInvalid, File.init(&changed));
}
