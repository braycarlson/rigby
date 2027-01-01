const std = @import("std");

const platform = @import("../platform.zig");

const assert = std.debug.assert;
const descriptor_valid = platform.interface.descriptor_valid;

const Central = std.zip.CentralDirectoryFileHeader;
const End = std.zip.EndRecord;
const End64 = std.zip.EndRecord64;
const File = std.Io.File;
const Local = std.zip.LocalFileHeader;
const Locator = std.zip.EndLocator64;

pub const Archive = struct {
    bytes: []const u8,
    listing: Listing,

    pub const Member = struct {
        data: []const u8,
        name: []const u8,
    };

    pub fn init(bytes: []const u8) Error!Archive {
        assert(bytes.len <= archive_bytes_max);
        assert(tail_bytes_max > end_size);

        const tail_offset = bytes.len - @min(bytes.len, tail_bytes_max);
        const location = try locate(bytes[tail_offset..], tail_offset);
        const offset: usize = @intCast(location.directory_offset);
        const size: usize = @intCast(location.directory_size);

        const result: Archive = .{
            .bytes = bytes,
            .listing = .{
                .bytes = bytes[offset..][0..size],
                .entry_count = location.entry_count,
                .offset = location.directory_offset,
            },
        };

        assert(result.listing.offset + result.listing.bytes.len <= bytes.len);

        return result;
    }

    pub fn member(archive: *const Archive, name: []const u8) Error![]const u8 {
        assert(archive.listing.entry_count <= entries_max);
        assert(name.len > 0);

        const entry = try archive.listing.find(name, .whole);

        return archive.data_of(&entry);
    }

    pub fn member_ending(archive: *const Archive, suffix: []const u8) Error!Member {
        assert(archive.listing.entry_count <= entries_max);
        assert(suffix.len > 0);

        const entry = try archive.listing.find(suffix, .suffix);

        return .{ .data = try archive.data_of(&entry), .name = entry.name };
    }

    fn data_of(archive: *const Archive, entry: *const Entry) Error![]const u8 {
        assert(entry.span >= central_size);
        assert(archive.listing.offset <= archive.bytes.len);

        const limit = archive.listing.offset;
        const stored = try entry.stored(limit);

        const header = header_of(Local, archive.bytes, stored.local) orelse {
            return error.ArchiveInvalid;
        };

        const extent = try stored.extent(header, limit);
        const data = archive.bytes[@intCast(extent.offset)..][0..@intCast(extent.size)];

        assert(@intFromPtr(data.ptr) >= @intFromPtr(archive.bytes.ptr));
        assert(data.len == extent.size);

        return data;
    }
};

pub const Directory = struct {
    file: File,
    io: std.Io,
    listing: Listing,

    pub const Error = ArchiveError || error{ReadFailed};

    pub const Extent = struct {
        offset: u64,
        size: u64,
    };

    pub const Member = struct {
        extent: Extent,
        name: []const u8,
    };

    pub fn read(file: File, io: std.Io, buffer: []u8) Directory.Error!Directory {
        assert(descriptor_valid(file.handle));
        assert(buffer.len >= directory_bytes_max);

        const length = file.length(io) catch return error.ReadFailed;

        if (length < end_size) return error.ArchiveInvalid;
        if (length > file_bytes_max) return error.ArchiveUnsupported;

        const tail_length: u32 = @intCast(@min(length, tail_bytes_max));
        const tail_offset = length - tail_length;
        const tail = buffer[0..tail_length];

        try read_exact(file, io, tail, tail_offset);

        const location = try locate(tail, tail_offset);
        const listing = buffer[0..@intCast(location.directory_size)];

        if (listing.len > 0) try read_exact(file, io, listing, location.directory_offset);

        const result: Directory = .{
            .file = file,
            .io = io,
            .listing = .{
                .bytes = listing,
                .entry_count = location.entry_count,
                .offset = location.directory_offset,
            },
        };

        assert(result.listing.offset + result.listing.bytes.len <= length);

        return result;
    }

    pub fn member(directory: *const Directory, name: []const u8) Directory.Error!Extent {
        assert(directory.listing.entry_count <= entries_max);
        assert(name.len > 0);

        const entry = try directory.listing.find(name, .whole);

        return directory.extent_of(&entry);
    }

    pub fn member_ending(directory: *const Directory, suffix: []const u8) Directory.Error!Member {
        assert(directory.listing.entry_count <= entries_max);
        assert(suffix.len > 0);

        const entry = try directory.listing.find(suffix, .suffix);

        return .{ .extent = try directory.extent_of(&entry), .name = entry.name };
    }

    pub fn read_at(directory: *const Directory, offset: u64, target: []u8) Directory.Error!void {
        assert(target.len > 0);
        assert(offset <= directory.listing.offset);

        if (target.len > directory.listing.offset - offset) return error.ArchiveInvalid;

        try read_exact(directory.file, directory.io, target, offset);
    }

    fn extent_of(directory: *const Directory, entry: *const Entry) Directory.Error!Extent {
        assert(entry.span >= central_size);
        assert(directory.listing.entry_count > 0);

        const limit = directory.listing.offset;
        const stored = try entry.stored(limit);
        var raw: [local_size]u8 = undefined;

        try read_exact(directory.file, directory.io, &raw, stored.local);

        const header = header_of(Local, &raw, 0) orelse return error.ArchiveInvalid;
        const extent = try stored.extent(header, limit);

        assert(extent.offset + extent.size <= limit);

        return extent;
    }
};

const ArchiveError = error{
    ArchiveInvalid,
    ArchiveUnsupported,
    MemberMissing,
};

pub const Error = ArchiveError;

const Listing = struct {
    bytes: []const u8,
    entry_count: u32,
    offset: u64,

    fn find(listing: *const Listing, key: []const u8, match: Match) ArchiveError!Entry {
        assert(listing.entry_count <= entries_max);
        assert(key.len > 0);

        var cursor: u64 = 0;

        for (0..listing.entry_count) |_| {
            const entry = try listing.entry_read(cursor);

            cursor += entry.span;

            const matched = switch (match) {
                .suffix => std.mem.endsWith(u8, entry.name, key),
                .whole => std.mem.eql(u8, entry.name, key),
            };

            if (matched) return entry;
        }

        return error.MemberMissing;
    }

    fn entry_read(listing: *const Listing, cursor: u64) ArchiveError!Entry {
        assert(cursor <= listing.bytes.len);
        assert(listing.bytes.len <= directory_bytes_max);

        if (central_size > listing.bytes.len - cursor) return error.ArchiveInvalid;

        const header = header_of(Central, listing.bytes, cursor) orelse {
            return error.ArchiveInvalid;
        };

        const lengths = @as(u64, header.filename_len) + header.extra_len + header.comment_len;
        const span = central_size + lengths;

        if (span > listing.bytes.len - cursor) return error.ArchiveInvalid;

        const name_start: usize = @intCast(cursor + central_size);
        const name = listing.bytes[name_start..][0..header.filename_len];
        const extra = listing.bytes[name_start + header.filename_len ..][0..header.extra_len];

        return .{ .extra = extra, .header = header, .name = name, .span = span };
    }
};

const Match = enum {
    suffix,
    whole,
};

const Entry = struct {
    extra: []const u8,
    header: Central,
    name: []const u8,
    span: u64,

    fn stored(entry: *const Entry, limit: u64) ArchiveError!Stored {
        assert(entry.span >= central_size);
        assert(entry.extra.len <= std.math.maxInt(u16));

        const header = &entry.header;

        if (header.compression_method != .store) return error.ArchiveUnsupported;
        if (header.flags.encrypted) return error.ArchiveUnsupported;
        if (header.disk_number != 0) return error.ArchiveUnsupported;

        var field = zip64_field(entry.extra) orelse &.{};
        const size = try widened(header.uncompressed_size, &field);
        const compressed = try widened(header.compressed_size, &field);
        const local = try widened(header.local_file_header_offset, &field);

        if (size != compressed) return error.ArchiveInvalid;
        if (limit < local_size) return error.ArchiveInvalid;
        if (local > limit - local_size) return error.ArchiveInvalid;

        return .{ .local = local, .size = size };
    }
};

const Stored = struct {
    local: u64,
    size: u64,

    fn extent(stored: Stored, header: Local, limit: u64) ArchiveError!Directory.Extent {
        assert(std.mem.eql(u8, &header.signature, &std.zip.local_file_header_sig));
        assert(limit >= local_size);
        assert(stored.local <= limit - local_size);

        const names = @as(u64, header.filename_len) + header.extra_len;
        const start = stored.local + local_size + names;

        if (start > limit) return error.ArchiveInvalid;
        if (stored.size > limit - start) return error.ArchiveInvalid;

        return .{ .offset = start, .size = stored.size };
    }
};

const Location = struct {
    directory_offset: u64,
    directory_size: u64,
    entry_count: u32,
};

const Wide = struct {
    count: u64,
    offset: u64,
    size: u64,
};

pub const comment_bytes_max: u32 = std.math.maxInt(u16);
pub const directory_bytes_max: u32 = 1 << 21;
const archive_bytes_max: u64 = std.math.maxInt(u32);
const central_size: u32 = @sizeOf(Central);
const end64_size: u32 = @sizeOf(End64);
const end_size: u32 = @sizeOf(End);
const entries_max: u32 = 4096;
const extra_fields_max: u32 = @divFloor(std.math.maxInt(u16), 4) + 1;
const file_bytes_max: u64 = 1 << 40;
const local_size: u32 = @sizeOf(Local);
const locator_size: u32 = @sizeOf(Locator);
const sentinel_16: u16 = std.math.maxInt(u16);
const sentinel_32: u32 = std.math.maxInt(u32);
const tail_bytes_max: u32 = end_size + comment_bytes_max + locator_size + end64_size;
const zip64_identifier: u16 = 1;

comptime {
    assert(central_size == 46);
    assert(end64_size == 56);
    assert(end_size == 22);
    assert(local_size == 30);
    assert(locator_size == 20);
    assert(entries_max < sentinel_16);
    assert(comment_bytes_max == sentinel_16);
    assert(archive_bytes_max > comment_bytes_max + end_size);
    assert(directory_bytes_max >= tail_bytes_max);
    assert(file_bytes_max > archive_bytes_max);
    assert(extra_fields_max * 4 > std.math.maxInt(u16));
}

fn locate(tail: []const u8, tail_offset: u64) ArchiveError!Location {
    assert(tail.len <= tail_bytes_max);
    assert(tail_offset <= file_bytes_max);

    if (tail.len < end_size) return error.ArchiveInvalid;

    const position = end_find(tail) orelse return error.ArchiveInvalid;
    const end = header_of(End, tail, position).?;

    if (end.disk_number != 0) return error.ArchiveUnsupported;
    if (end.central_directory_disk_number != 0) return error.ArchiveUnsupported;
    if (end.record_count_disk != end.record_count_total) return error.ArchiveUnsupported;

    var wide: Wide = .{
        .count = end.record_count_total,
        .offset = end.central_directory_offset,
        .size = end.central_directory_size,
    };

    var start: u64 = tail_offset + position;

    if (end.need_zip64()) {
        if (position < locator_size + end64_size) return error.ArchiveInvalid;

        const record_position = position - locator_size - end64_size;
        const record = try record64_read(tail, tail_offset, record_position);

        wide = try wide_of(end, record);
        start = tail_offset + record_position;
    }

    if (wide.count > entries_max) return error.ArchiveUnsupported;
    if (wide.size > directory_bytes_max) return error.ArchiveUnsupported;
    if (wide.offset > start) return error.ArchiveInvalid;
    if (wide.size > start - wide.offset) return error.ArchiveInvalid;

    return .{
        .directory_offset = wide.offset,
        .directory_size = wide.size,
        .entry_count = @intCast(wide.count),
    };
}

fn record64_read(tail: []const u8, tail_offset: u64, position: u32) ArchiveError!End64 {
    assert(position + end64_size + locator_size + end_size <= tail.len);
    assert(tail_offset + tail.len <= file_bytes_max);

    const locator = header_of(Locator, tail, position + end64_size) orelse {
        return error.ArchiveInvalid;
    };

    if (locator.zip64_disk_count != 0) return error.ArchiveUnsupported;
    if (locator.total_disk_count != 1) return error.ArchiveUnsupported;
    if (locator.record_file_offset != tail_offset + position) return error.ArchiveUnsupported;

    const record = header_of(End64, tail, position) orelse return error.ArchiveInvalid;

    if (record.end_record_size != end64_size - 12) return error.ArchiveUnsupported;
    if (record.disk_number != 0) return error.ArchiveUnsupported;
    if (record.central_directory_disk_number != 0) return error.ArchiveUnsupported;
    if (record.record_count_disk != record.record_count_total) return error.ArchiveUnsupported;

    return record;
}

fn wide_of(end: End, record: End64) ArchiveError!Wide {
    assert(end.need_zip64());
    assert(record.record_count_disk == record.record_count_total);

    const count = record.record_count_total;
    const offset = record.central_directory_offset;
    const size = record.central_directory_size;

    if (end.record_count_total != sentinel_16) {
        if (end.record_count_total != count) return error.ArchiveInvalid;
    }

    if (end.central_directory_offset != sentinel_32) {
        if (end.central_directory_offset != offset) return error.ArchiveInvalid;
    }

    if (end.central_directory_size != sentinel_32) {
        if (end.central_directory_size != size) return error.ArchiveInvalid;
    }

    return .{ .count = count, .offset = offset, .size = size };
}

fn widened(narrow: u32, field: *[]const u8) ArchiveError!u64 {
    assert(field.len <= std.math.maxInt(u16));

    if (narrow != sentinel_32) return narrow;
    if (field.len < 8) return error.ArchiveInvalid;

    const result = std.mem.readInt(u64, field.*[0..8], .little);

    field.* = field.*[8..];

    return result;
}

fn zip64_field(extra: []const u8) ?[]const u8 {
    assert(extra.len <= std.math.maxInt(u16));
    assert(extra_fields_max * 4 > extra.len);

    var cursor: u32 = 0;

    for (0..extra_fields_max) |_| {
        if (extra.len - cursor < 4) return null;

        const identifier = std.mem.readInt(u16, extra[cursor..][0..2], .little);
        const size = std.mem.readInt(u16, extra[cursor + 2 ..][0..2], .little);
        const start = cursor + 4;

        if (size > extra.len - start) return null;
        if (identifier == zip64_identifier) return extra[start..][0..size];

        cursor = start + size;
    }

    unreachable;
}

fn read_exact(file: File, io: std.Io, target: []u8, offset: u64) Directory.Error!void {
    assert(descriptor_valid(file.handle));
    assert(target.len > 0);
    assert(offset <= file_bytes_max);

    const count = file.readPositionalAll(io, target, offset) catch return error.ReadFailed;

    if (count != target.len) return error.ArchiveInvalid;
}

fn end_find(tail: []const u8) ?u32 {
    assert(tail.len >= end_size);
    assert(tail.len <= tail_bytes_max);

    const last: u32 = @intCast(tail.len - end_size);
    const span: u32 = @min(last, comment_bytes_max);

    for (0..span + 1) |back| {
        const position: u32 = @intCast(last - back);
        const end = header_of(End, tail, position) orelse continue;

        if (end.comment_len != back) continue;

        assert(position + end_size + end.comment_len == tail.len);

        return position;
    }

    return null;
}

fn header_of(comptime Header: type, bytes: []const u8, offset: u64) ?Header {
    comptime assert(@typeInfo(Header).@"struct".layout == .@"extern");
    assert(offset + @sizeOf(Header) <= bytes.len);

    const signature = comptime signature_of(Header);
    var reader: std.Io.Reader = .fixed(bytes[@intCast(offset)..][0..@sizeOf(Header)]);

    const header = reader.takeStruct(Header, .little) catch |err| switch (err) {
        error.EndOfStream, error.ReadFailed => unreachable,
    };

    assert(reader.seek == reader.end);

    if (!std.mem.eql(u8, &header.signature, &signature)) return null;
    return header;
}

fn signature_of(comptime Header: type) [4]u8 {
    comptime assert(@hasField(Header, "signature"));
    comptime assert(@sizeOf(@FieldType(Header, "signature")) == 4);

    return switch (Header) {
        Central => std.zip.central_file_header_sig,
        End => std.zip.end_record_sig,
        End64 => std.zip.end_record64_sig,
        Local => std.zip.local_file_header_sig,
        Locator => std.zip.end_locator64_sig,
        else => @compileError("zip: no signature is known for " ++ @typeName(Header)),
    };
}

const testing = std.testing;

const fixture = @embedFile("fixtures/stored.zip");
const fixture64 = @embedFile("fixtures/stored64.zip");

const fixture_names = [_][]const u8{
    "first.txt",
    "nested/second.bin",
    "deflated.txt",
    "absent.txt",
};

test Archive {
    const archive: Archive = try .init(fixture);
    const first = try archive.member("first.txt");

    try testing.expectEqualStrings("The first member is stored.\n", first);
}

test Directory {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    try temporary.dir.writeFile(testing.io, .{ .sub_path = "stored.zip", .data = fixture });

    const file = try temporary.dir.openFile(testing.io, "stored.zip", .{ .mode = .read_only });
    defer file.close(testing.io);

    const buffer = try testing.allocator.alloc(u8, directory_bytes_max);
    defer testing.allocator.free(buffer);

    const directory: Directory = try .read(file, testing.io, buffer);
    const extent = try directory.member("first.txt");
    var first: [28]u8 = undefined;

    try testing.expectEqual(@as(u64, first.len), extent.size);
    try directory.read_at(extent.offset, &first);
    try testing.expectEqualStrings("The first member is stored.\n", &first);
}

test "each stored member of an archive written by Python's zipfile reads back whole" {
    const archive: Archive = try .init(fixture);
    const first = try archive.member("first.txt");
    const second = try archive.member("nested/second.bin");

    try testing.expectEqualStrings("The first member is stored.\n", first);
    try testing.expectEqual(@as(usize, 256), second.len);

    for (second, 0..) |byte, index| {
        try testing.expectEqual(@as(u8, @intCast(index)), byte);
    }

    try testing.expectError(error.MemberMissing, archive.member("absent.txt"));

    const ending = try archive.member_ending("second.bin");

    try testing.expectEqualStrings("nested/second.bin", ending.name);
    try testing.expectEqual(second.ptr, ending.data.ptr);
    try testing.expectError(error.ArchiveUnsupported, archive.member("deflated.txt"));
}

test "an archive with zip64 extra fields and end records reads the same members" {
    const plain: Archive = try .init(fixture);
    const wide: Archive = try .init(fixture64);

    try testing.expectEqual(plain.listing.entry_count, wide.listing.entry_count);

    for (fixture_names) |name| {
        const expected = plain.member(name);
        const actual = wide.member(name);

        if (expected) |data| {
            try testing.expectEqualSlices(u8, data, try actual);
        } else |err| {
            try testing.expectError(err, actual);
        }
    }
}

test "an end record that defers its directory offset to the zip64 record reads back" {
    var bytes: [fixture64.len]u8 = undefined;

    @memcpy(&bytes, fixture64);

    const record = std.mem.findLast(u8, &bytes, &std.zip.end_record_sig).?;
    const offset_field = record + @offsetOf(End, "central_directory_offset");
    const size_field = record + @offsetOf(End, "central_directory_size");

    std.mem.writeInt(u32, bytes[offset_field..][0..4], sentinel_32, .little);

    const archive: Archive = try .init(&bytes);
    const second = try archive.member("nested/second.bin");

    try testing.expectEqual(@as(usize, 256), second.len);
    try testing.expectEqual(@as(u8, 255), second[255]);

    std.mem.writeInt(u32, bytes[size_field..][0..4], 7, .little);

    try testing.expectError(error.ArchiveInvalid, Archive.init(&bytes));
}

test "a truncated archive, or one whose directory points past its end, is refused" {
    try testing.expectError(error.ArchiveInvalid, Archive.init(""));
    try testing.expectError(error.ArchiveInvalid, Archive.init("PK\x05\x06"));

    const cut = fixture[0 .. fixture.len - 1];

    try testing.expectError(error.ArchiveInvalid, Archive.init(cut));

    var shifted: [fixture.len]u8 = undefined;

    @memcpy(&shifted, fixture);

    const record = std.mem.findLast(u8, &shifted, &std.zip.end_record_sig).?;
    const offset_field = record + @offsetOf(End, "central_directory_offset");

    std.mem.writeInt(u32, shifted[offset_field..][0..4], @intCast(fixture.len), .little);

    try testing.expectError(error.ArchiveInvalid, Archive.init(&shifted));
}

test "an archive ending in the longest comment the format allows is found from its end" {
    const allocator = testing.allocator;
    const record = fixture.len - end_size;
    const bytes = try allocator.alloc(u8, fixture.len + comment_bytes_max);
    defer allocator.free(bytes);

    try testing.expectEqualSlices(u8, &std.zip.end_record_sig, fixture[record..][0..4]);

    @memcpy(bytes[0..fixture.len], fixture);
    @memset(bytes[fixture.len..], 'c');

    const comment_field = bytes[record + @offsetOf(End, "comment_len") ..][0..2];

    std.mem.writeInt(u16, comment_field, comment_bytes_max, .little);

    const archive: Archive = try .init(bytes);
    const first = try archive.member("first.txt");

    try testing.expectEqualStrings("The first member is stored.\n", first);
}

test "a file read through its directory agrees with the archive in memory at every cut and flip" {
    const allocator = testing.allocator;
    const buffer = try allocator.alloc(u8, directory_bytes_max);
    defer allocator.free(buffer);

    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    var bytes: [fixture64.len]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(0x7a6964);
    const random = prng.random();

    for (0..fixture64.len + 1) |length| {
        try agreement_check(temporary.dir, buffer, fixture64[0..length]);
    }

    for (0..fixture64.len * 4) |_| {
        @memcpy(&bytes, fixture64);
        bytes[random.uintLessThan(u32, bytes.len)] = random.int(u8);

        try agreement_check(temporary.dir, buffer, &bytes);
    }
}

fn agreement_check(parent: std.Io.Dir, buffer: []u8, bytes: []const u8) !void {
    assert(parent.handle != std.Io.Dir.cwd().handle);
    assert(buffer.len >= directory_bytes_max);
    assert(bytes.len <= fixture64.len);

    try parent.writeFile(testing.io, .{ .sub_path = "case.zip", .data = bytes });

    const file = try parent.openFile(testing.io, "case.zip", .{ .mode = .read_only });
    defer file.close(testing.io);

    const archive = Archive.init(bytes);
    const directory = Directory.read(file, testing.io, buffer);

    if (archive) |*found| {
        const listing = try directory;

        try testing.expectEqual(found.listing.offset, listing.listing.offset);

        for (fixture_names) |name| try member_agreement_check(found, &listing, name);
    } else |err| {
        try testing.expectError(err, directory);
    }
}

fn member_agreement_check(
    archive: *const Archive,
    directory: *const Directory,
    name: []const u8,
) !void {
    assert(name.len > 0);
    assert(archive.listing.entry_count == directory.listing.entry_count);

    const data = archive.member(name) catch |err| {
        try testing.expectError(err, directory.member(name));

        return;
    };

    const extent = try directory.member(name);
    const offset = @intFromPtr(data.ptr) - @intFromPtr(archive.bytes.ptr);

    try testing.expectEqual(@as(u64, data.len), extent.size);
    try testing.expectEqual(@as(u64, offset), extent.offset);
}
