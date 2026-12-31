const std = @import("std");

const fuzz = @import("../testing/fuzz.zig");
const platform = @import("../platform.zig");
const zip = @import("zip.zig");

const assert = std.debug.assert;
const descriptor_valid = platform.interface.descriptor_valid;

const fixture = @embedFile("fixtures/stored.zip");
const fixture64 = @embedFile("fixtures/stored64.zip");

pub const State = struct {
    buffer: [zip.directory_bytes_max]u8,
    storage: [storage_bytes]u8,
};

const names = [_][]const u8{
    "first.txt",
    "nested/second.bin",
    "deflated.txt",
    "absent.txt",
};

pub const template_bytes_max: u32 = 2048;
const end_size: u32 = @sizeOf(std.zip.EndRecord);
const storage_bytes: u32 = template_bytes_max + zip.comment_bytes_max;

comptime {
    assert(fixture.len <= template_bytes_max);
    assert(fixture64.len <= template_bytes_max);
    assert(fixture.len >= end_size);
    assert(names.len > 0);
}

pub fn main(state: *State, arguments: fuzz.Arguments) !void {
    assert(arguments.events_max >= 1);
    assert(storage_bytes > template_bytes_max);

    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const file = try fuzz.scratch_file(io, "zip_fuzz");
    defer file.close(io);

    const storage = &state.storage;
    const template = storage[0..template_bytes_max];
    var prng = std.Random.DefaultPrng.init(arguments.seed);
    const random = prng.random();
    var event: u32 = 0;

    while (event < arguments.events_max) : (event += 1) {
        const input = switch (random.uintLessThan(u32, 8)) {
            0 => fuzz.random_bytes(random, template),
            1, 2 => commented(random, storage),
            3, 4 => fuzz.mutate(random, fixture64, template),
            else => fuzz.mutate(random, fixture, template),
        };

        check_archive(input);

        try fuzz.scratch_file_write(io, file, input);

        check_directory(.{ .buffer = &state.buffer, .file = file, .io = io }, input);
    }

    assert(event == arguments.events_max);
}

fn commented(random: std.Random, storage: []u8) []u8 {
    assert(storage.len == storage_bytes);
    assert(fixture.len + zip.comment_bytes_max <= storage.len);

    const length: u16 = if (random.boolean()) zip.comment_bytes_max else random.int(u16);
    const record = fixture.len - end_size;
    const total = fixture.len + length;

    @memcpy(storage[0..fixture.len], fixture);
    random.bytes(storage[fixture.len..total]);

    const comment_field = storage[record + @offsetOf(std.zip.EndRecord, "comment_len") ..][0..2];

    std.mem.writeInt(u16, comment_field, length, .little);

    return storage[0..total];
}

fn check_archive(input: []const u8) void {
    assert(input.len <= storage_bytes);
    assert(names.len > 0);

    const archive = zip.Archive.init(input) catch |err| switch (err) {
        error.ArchiveInvalid, error.ArchiveUnsupported, error.MemberMissing => return,
    };

    const listing_start = @intFromPtr(archive.listing.bytes.ptr) -% @intFromPtr(input.ptr);

    assert(listing_start == archive.listing.offset);
    assert(archive.listing.offset + archive.listing.bytes.len <= input.len);

    for (names) |name| {
        const data = archive.member(name) catch |err| switch (err) {
            error.ArchiveInvalid, error.ArchiveUnsupported, error.MemberMissing => continue,
        };

        const start = @intFromPtr(data.ptr) -% @intFromPtr(input.ptr);

        assert(@intFromPtr(data.ptr) >= @intFromPtr(input.ptr));
        assert(start + data.len <= archive.listing.offset);
    }
}

const Disk = struct {
    buffer: []u8,
    file: std.Io.File,
    io: std.Io,
};

fn check_directory(disk: Disk, input: []const u8) void {
    assert(disk.buffer.len >= zip.directory_bytes_max);
    assert(descriptor_valid(disk.file.handle));
    assert(input.len <= storage_bytes);

    const archive = zip.Archive.init(input);
    const directory = zip.Directory.read(disk.file, disk.io, disk.buffer);

    const found = archive catch |err| {
        if (directory) |_| unreachable else |refused| assert(refused == err);

        return;
    };

    const listing = directory catch |err| {
        std.debug.panic("the file refused what memory read: {s}", .{@errorName(err)});
    };

    assert(found.listing.offset == listing.listing.offset);
    assert(found.listing.entry_count == listing.listing.entry_count);

    for (names) |name| {
        const extent = listing.member(name);

        const data = found.member(name) catch |err| {
            if (extent) |_| unreachable else |refused| assert(refused == err);

            continue;
        };

        const offset = @intFromPtr(data.ptr) - @intFromPtr(input.ptr);

        const located = extent catch |err| {
            std.debug.panic("the file lost a member memory found: {s}", .{@errorName(err)});
        };

        assert(located.offset == offset);
        assert(located.size == data.len);
    }
}

const testing = std.testing;

test "the zip fuzzer survives a smoke run" {
    const state = try testing.allocator.create(State);
    defer testing.allocator.destroy(state);

    try main(state, .{ .events_max = fuzz.events_max_smoke, .seed = 0x7a6970 });
}
