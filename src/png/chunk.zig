const std = @import("std");

const assert = std.debug.assert;

pub const Error = error{
    ChecksumInvalid,
    ChunkLengthInvalid,
    ChunkTypeInvalid,
    SignatureInvalid,
    Truncated,
};

pub const Chunk = struct {
    data: []const u8,
    kind: u32,
    offset: u32,

    pub fn critical(chunk: *const Chunk) bool {
        assert(chunk.offset >= signature.len);
        assert(type_valid(chunk.kind));

        return chunk.kind & 0x2000_0000 == 0;
    }
};

pub const Next = union(enum) {
    chunk: Chunk,
    end,
};

pub const Reader = struct {
    bytes: []const u8,
    offset: u32,

    pub fn init(bytes: []const u8) Error!Reader {
        assert(bytes.len <= bytes_max);
        assert(signature.len == 8);

        if (bytes.len < signature.len) return error.SignatureInvalid;
        if (!std.mem.eql(u8, bytes[0..signature.len], signature)) return error.SignatureInvalid;

        const reader: Reader = .{ .bytes = bytes, .offset = signature.len };

        assert(reader.offset <= reader.bytes.len);

        return reader;
    }

    pub fn next(reader: *Reader) Error!Next {
        assert(reader.offset >= signature.len);
        assert(reader.offset <= reader.bytes.len);

        const remaining = reader.bytes.len - reader.offset;

        if (remaining == 0) return .end;
        if (remaining < overhead) return error.Truncated;

        const start = reader.offset;
        const length = std.mem.readInt(u32, reader.bytes[start..][0..4], .big);

        if (length > length_max) return error.ChunkLengthInvalid;
        if (length > remaining - overhead) return error.Truncated;

        const kind = std.mem.readInt(u32, reader.bytes[start + 4 ..][0..4], .big);
        const stored = std.mem.readInt(u32, reader.bytes[start + 8 + length ..][0..4], .big);
        const computed = checksum_of(reader.bytes[start + 4 ..][0 .. 4 + length]);

        if (!type_valid(kind)) return error.ChunkTypeInvalid;
        if (computed != stored) return error.ChecksumInvalid;

        reader.offset = start + overhead + length;

        assert(reader.offset > start);
        assert(reader.offset <= reader.bytes.len);

        const data = reader.bytes[start + 8 ..][0..length];

        return .{ .chunk = .{ .data = data, .kind = kind, .offset = start } };
    }
};

pub const bytes_max: u32 = 1 << 28;
pub const kind_data = kind_of("IDAT");
pub const kind_end = kind_of("IEND");
pub const kind_header = kind_of("IHDR");
pub const kind_palette = kind_of("PLTE");
pub const kind_transparency = kind_of("tRNS");
pub const length_max: u32 = (1 << 31) - 1;
pub const overhead: u32 = 12;
pub const signature = "\x89PNG\r\n\x1a\n";

comptime {
    assert(overhead == 12);
    assert(bytes_max <= std.math.maxInt(u32) - overhead);
}

pub fn kind_of(name: *const [4]u8) u32 {
    const result = std.mem.readInt(u32, name, .big);

    assert(type_valid(result));

    return result;
}

pub fn type_valid(kind: u32) bool {
    assert(@sizeOf(@TypeOf(kind)) == 4);

    for (0..4) |index| {
        const shift: u5 = @intCast(index * 8);
        const byte: u8 = @truncate(kind >> shift);

        if (!std.ascii.isAlphabetic(byte)) return false;
    }

    return true;
}

pub fn checksum_of(bytes: []const u8) u32 {
    assert(bytes.len >= 4);
    assert(bytes.len <= bytes_max);

    return std.hash.Crc32.hash(bytes);
}

const testing = std.testing;

test "a signature alone holds no chunks" {
    var reader = try Reader.init(signature);
    const next = try reader.next();

    try testing.expectEqual(Next.end, next);
}

test "the reader yields a chunk and checks its checksum" {
    const bytes = signature ++ "\x00\x00\x00\x00IEND\xae\x42\x60\x82";
    var reader = try Reader.init(bytes);
    const next = try reader.next();

    try testing.expectEqual(kind_end, next.chunk.kind);
    try testing.expectEqual(@as(usize, 0), next.chunk.data.len);
    try testing.expect(next.chunk.critical());

    var broken = bytes.*;

    broken[broken.len - 1] ^= 1;

    var damaged = try Reader.init(&broken);
    const result = damaged.next();

    try testing.expectError(error.ChecksumInvalid, result);
}

test "a chunk longer than the bytes left is truncated" {
    const bytes = signature ++ "\x00\x00\x00\x10IDAT\x00\x00";
    var reader = try Reader.init(bytes);
    const result = reader.next();

    try testing.expectError(error.Truncated, result);
}

test "a wrong signature is refused" {
    const result = Reader.init("\x89PNG\r\n\x1a\x00");

    try testing.expectError(error.SignatureInvalid, result);
}

test "ancillary chunks have a lowercase first letter" {
    const chunk: Chunk = .{ .data = "", .kind = kind_of("tEXt"), .offset = signature.len };

    try testing.expect(!chunk.critical());
    try testing.expect(!type_valid(std.mem.readInt(u32, "ID1T", .big)));
}
