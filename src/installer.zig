const std = @import("std");

const reincarnation = @import("reincarnation");

const model_module = @import("model.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.installer);

const Download = model_module.Model.Download;
const File = model_module.Model.File;
const SHA256 = std.crypto.hash.sha2.Sha256;

pub const MismatchError = error{
    DigestMismatch,
    SizeMismatch,
};

pub const StorageError = error{
    DiskFull,
    StorageFailed,
};

pub const TransportError = reincarnation.TransportError || error{OutOfMemory};

pub const Error = MismatchError || StorageError || TransportError;

pub const Exit = enum(u8) {
    installed = 0,
    failed = 1,
    transport = 2,
    mismatch = 3,
    disk_full = 4,
    storage = 5,

    pub fn of(err: Error) Exit {
        return switch (err) {
            error.DigestMismatch, error.SizeMismatch => .mismatch,
            error.DiskFull => .disk_full,
            error.StorageFailed => .storage,
            error.Canceled,
            error.ConnectionFailed,
            error.OutOfMemory,
            error.ResponseInvalid,
            error.StatusUnexpected,
            => .transport,
        };
    }

    pub fn message(exit: Exit) []const u8 {
        assert(exit != .installed);

        const result = switch (exit) {
            .disk_full => "There is not enough disk space for the model.",
            .failed => "The model did not install.",
            .installed => unreachable,
            .mismatch => "The download did not match the expected model, so it was discarded.",
            .storage => "The model could not be saved.",
            .transport => "The model did not download. Check the network connection.",
        };

        assert(result.len > 0);

        return result;
    }
};

const Suffix = enum {
    extract,
    part,
};

pub const argument = "--install";
const extract_suffix = ".extract";
const file_buffer_bytes: u32 = 64 * 1024;
const hash_buffer_bytes: u32 = 16 * 1024;
const name_bytes_max: u32 = model_module.limits.target_bytes_max + 16;
const part_suffix = ".part";

const staging_options: std.Io.Dir.CreateDirPathOpenOptions = .{
    .open_options = .{
        .access_sub_paths = true,
        .follow_symlinks = true,
        .iterate = false,
    },
    .permissions = .default_dir,
};

comptime {
    assert(argument.len > 2);
    assert(name_bytes_max > model_module.limits.target_bytes_max + extract_suffix.len);
    assert(name_bytes_max > model_module.limits.target_bytes_max + part_suffix.len);
}

pub fn install(
    comptime Transport: type,
    transport: *Transport,
    io: std.Io,
    directory: std.Io.Dir,
    download: *const Download,
) Error!void {
    comptime assert(@hasDecl(Transport, "fetch"));

    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(download.target.len > 0);
    assert(download.target.len <= model_module.limits.target_bytes_max);

    leftovers_delete(io, directory, download);

    errdefer leftovers_delete(io, directory, download);

    var part_buffer: [name_bytes_max]u8 = undefined;

    const part = name_of(&part_buffer, download.target, .part);

    switch (download.archive) {
        .file => {
            try fetch(Transport, transport, io, directory, part, &download.files[0]);

            directory.rename(part, directory, download.target, io) catch |err| {
                return storage_of(err);
            };
        },
        .files => try fetch_each(Transport, transport, io, directory, download),
        .tar_gzip => {
            try fetch(Transport, transport, io, directory, part, &download.files[0]);
            try unpack(io, directory, download);
        },
    }
}

pub fn remove(io: std.Io, directory: std.Io.Dir, download: *const Download) StorageError!void {
    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(download.target.len > 0);
    assert(download.files.len > 0);

    switch (download.archive) {
        .file => directory.deleteFile(io, download.target) catch |err| switch (err) {
            error.FileNotFound => {},
            else => return storage_of(err),
        },
        .files, .tar_gzip => directory.deleteTree(io, download.target) catch |err| {
            return storage_of(err);
        },
    }
}

pub fn leftovers_delete(io: std.Io, directory: std.Io.Dir, download: *const Download) void {
    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(download.target.len > 0);
    assert(download.target.len <= model_module.limits.target_bytes_max);

    var part_buffer: [name_bytes_max]u8 = undefined;
    var staging_buffer: [name_bytes_max]u8 = undefined;
    const part = name_of(&part_buffer, download.target, .part);
    const staging = name_of(&staging_buffer, download.target, .extract);

    directory.deleteFile(io, part) catch |err| switch (err) {
        error.FileNotFound => {},
        else => log.warn("{s} was not deleted: {t}", .{ part, err }),
    };

    directory.deleteTree(io, staging) catch |err| {
        log.warn("{s} was not deleted: {t}", .{ staging, err });
    };
}

pub fn part_bytes(io: std.Io, directory: std.Io.Dir, download: *const Download) u64 {
    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(download.target.len > 0);
    assert(download.files.len > 0);

    const limit = download.bytes();
    var part_buffer: [name_bytes_max]u8 = undefined;
    var staging_buffer: [name_bytes_max]u8 = undefined;

    if (download.archive != .files) {
        const part = name_of(&part_buffer, download.target, .part);

        return @min(size_of(io, directory, part), limit);
    }

    const staging = name_of(&staging_buffer, download.target, .extract);

    var staged = staging_open(io, directory, staging) catch |err| switch (err) {
        error.PartMissing => return 0,
    };

    defer staged.close(io);

    var total: u64 = 0;

    for (download.files) |file| {
        const part = name_of(&part_buffer, file.name, .part);

        total += size_of(io, staged, file.name) + size_of(io, staged, part);
    }

    return @min(total, limit);
}

fn staging_open(
    io: std.Io,
    directory: std.Io.Dir,
    name: []const u8,
) error{PartMissing}!std.Io.Dir {
    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(name.len > 0);

    const options: std.Io.Dir.OpenOptions = .{ .follow_symlinks = true, .iterate = false };

    return directory.openDir(io, name, options) catch return error.PartMissing;
}

fn size_of(io: std.Io, directory: std.Io.Dir, name: []const u8) u64 {
    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(name.len > 0);
    assert(name.len <= name_bytes_max);

    const stat = part_stat(io, directory, name) catch |err| switch (err) {
        error.PartMissing => return 0,
    };

    return stat.size;
}

fn part_stat(
    io: std.Io,
    directory: std.Io.Dir,
    name: []const u8,
) error{PartMissing}!std.Io.File.Stat {
    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(name.len > 0);

    const options: std.Io.Dir.StatFileOptions = .{ .follow_symlinks = true };

    return directory.statFile(io, name, options) catch return error.PartMissing;
}

fn fetch_each(
    comptime Transport: type,
    transport: *Transport,
    io: std.Io,
    directory: std.Io.Dir,
    download: *const Download,
) Error!void {
    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(download.archive == .files);
    assert(download.files.len <= model_module.limits.files_max);

    var staging_buffer: [name_bytes_max]u8 = undefined;
    const staging = name_of(&staging_buffer, download.target, .extract);

    {
        var staged = directory.createDirPathOpen(io, staging, staging_options) catch |err| {
            return storage_of(err);
        };

        defer staged.close(io);

        for (download.files) |*file| {
            var part_buffer: [name_bytes_max]u8 = undefined;

            const part = name_of(&part_buffer, file.name, .part);

            try fetch(Transport, transport, io, staged, part, file);

            staged.rename(part, staged, file.name, io) catch |err| return storage_of(err);
        }
    }

    directory.rename(staging, directory, download.target, io) catch |err| return storage_of(err);
}

fn fetch(
    comptime Transport: type,
    transport: *Transport,
    io: std.Io,
    directory: std.Io.Dir,
    part: []const u8,
    file_wanted: *const File,
) Error!void {
    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(std.mem.endsWith(u8, part, part_suffix));
    assert(file_wanted.url.len > 0);
    assert(file_wanted.bytes > 0);

    const options: std.Io.Dir.CreateFileOptions = .{ .truncate = true };
    const file = directory.createFile(io, part, options) catch |err| return storage_of(err);
    defer file.close(io);

    var file_buffer: [file_buffer_bytes]u8 = undefined;
    var hash_buffer: [hash_buffer_bytes]u8 = undefined;
    var file_writer = file.writer(io, &file_buffer);
    const hash_options: SHA256.Options = .{};

    var hashed: std.Io.Writer.Hashed(SHA256) = .initHasher(
        &file_writer.interface,
        .init(hash_options),
        &hash_buffer,
    );

    const request: reincarnation.Request = .{
        .bytes_max = file_wanted.bytes,
        .redirects = true,
        .url = file_wanted.url,
    };

    var response: reincarnation.Response = .empty;

    transport.fetch(&request, &hashed.writer, &response) catch |err| switch (err) {
        error.ResponseTooLarge => return error.SizeMismatch,
        error.WriteFailed => return write_failure_of(&file_writer),
        else => |failure| return failure,
    };

    hashed.writer.flush() catch return write_failure_of(&file_writer);
    file_writer.interface.flush() catch return write_failure_of(&file_writer);

    const size = file.length(io) catch |err| return storage_of(err);

    if (size != file_wanted.bytes) return error.SizeMismatch;

    var digest: [SHA256.digest_length]u8 = undefined;

    hashed.hasher.final(&digest);

    const hex = std.fmt.bytesToHex(digest, .lower);

    if (!std.mem.eql(u8, &hex, file_wanted.digest)) return error.DigestMismatch;

    file.sync(io) catch |err| return storage_of(err);
}

fn unpack(io: std.Io, directory: std.Io.Dir, download: *const Download) Error!void {
    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(download.archive == .tar_gzip);
    assert(download.target.len > 0);

    var part_buffer: [name_bytes_max]u8 = undefined;
    var staging_buffer: [name_bytes_max]u8 = undefined;
    const part = name_of(&part_buffer, download.target, .part);
    const staging = name_of(&staging_buffer, download.target, .extract);
    const part_options: std.Io.Dir.OpenFileOptions = .{ .mode = .read_only };

    {
        const file = directory.openFile(io, part, part_options) catch |err| return storage_of(err);
        defer file.close(io);

        var unpacked = directory.createDirPathOpen(io, staging, staging_options) catch |err| {
            return storage_of(err);
        };

        defer unpacked.close(io);

        var file_buffer: [file_buffer_bytes]u8 = undefined;
        var window: [std.compress.flate.max_window_len]u8 = undefined;
        var file_reader = file.reader(io, &file_buffer);
        const source = &file_reader.interface;
        var decompress: std.compress.flate.Decompress = .init(source, .gzip, &window);

        const options: std.tar.ExtractOptions = .{
            .diagnostics = null,
            .exclude_empty_directories = true,
            .mode_mode = .ignore,
            .strip_components = download.strip,
        };

        std.tar.extract(io, unpacked, &decompress.reader, options) catch |err| {
            log.err("{s} did not unpack: {t}", .{ part, err });

            return storage_of(err);
        };
    }

    directory.rename(staging, directory, download.target, io) catch |err| return storage_of(err);
    directory.deleteFile(io, part) catch |err| return storage_of(err);
}

fn name_of(buffer: *[name_bytes_max]u8, name: []const u8, suffix: Suffix) []const u8 {
    assert(name.len > 0);
    assert(name.len <= model_module.limits.target_bytes_max);

    const text = switch (suffix) {
        .extract => extract_suffix,
        .part => part_suffix,
    };

    @memcpy(buffer[0..name.len], name);
    @memcpy(buffer[name.len..][0..text.len], text);

    return buffer[0 .. name.len + text.len];
}

fn write_failure_of(file_writer: *const std.Io.File.Writer) StorageError {
    assert(file_writer.interface.buffer.len == file_buffer_bytes);

    const err = file_writer.err orelse return error.StorageFailed;

    return storage_of(err);
}

fn storage_of(err: anyerror) StorageError {
    assert(@errorName(err).len > 0);

    return switch (err) {
        error.DiskQuota, error.NoSpaceLeft => error.DiskFull,
        else => error.StorageFailed,
    };
}

const testing = std.testing;

const FakeTransport = @import("testing/fake_transport.zig");

const body_text = "the bytes of a small model\n";
const body_digest = "a766f87909308a416a1f09f28781a6db675436b73d74244b9cdc9c2295b802a5";
const archive = @embedFile("fixtures/archive.tar.gz");
const archive_digest = "4572c8ef1006c07ddffa8d1e8f8251a215897c30f16e083ae00b0759d05c9355";

const file_download: Download = .{
    .archive = .file,
    .files = &.{
        .{
            .bytes = body_text.len,
            .digest = body_digest,
            .name = "small.onnx",
            .url = "https://example.invalid/small.onnx",
        },
    },
    .strip = 0,
    .target = "small.onnx",
};

const archive_download: Download = .{
    .archive = .tar_gzip,
    .files = &.{
        .{
            .bytes = archive.len,
            .digest = archive_digest,
            .name = "unpacked.tar.gz",
            .url = "https://example.invalid/unpacked.tar.gz",
        },
    },
    .strip = 2,
    .target = "unpacked",
};

const files_download: Download = .{
    .archive = .files,
    .files = &.{
        .{
            .bytes = body_text.len,
            .digest = body_digest,
            .name = "first.onnx",
            .url = "https://example.invalid/first.onnx",
        },
        .{
            .bytes = body_text.len,
            .digest = body_digest,
            .name = "second.onnx",
            .url = "https://example.invalid/second.onnx",
        },
    },
    .strip = 0,
    .target = "pair",
};

test install {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    var transport: FakeTransport = .of(body_text);

    try install(FakeTransport, &transport, testing.io, temporary.dir, &file_download);

    const installed = try temporary.dir.readFileAlloc(
        testing.io,
        "small.onnx",
        testing.allocator,
        .limited(1024),
    );

    defer testing.allocator.free(installed);

    try testing.expectEqualStrings(body_text, installed);
    try testing.expectEqual(@as(u32, 1), transport.requests);
    try expect_no_leftovers(temporary.dir, &file_download);
}

test "a download whose digest differs from the catalog is refused and leaves nothing" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    var forged = body_text.*;

    forged[0] = 'T';

    var transport: FakeTransport = .of(&forged);

    const result = install(FakeTransport, &transport, testing.io, temporary.dir, &file_download);

    try testing.expectError(error.DigestMismatch, result);
    try expect_absent(temporary.dir, "small.onnx");
    try expect_no_leftovers(temporary.dir, &file_download);
}

test "a download longer or shorter than the catalog says is refused and leaves nothing" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    const longer = body_text ++ "!";
    const shorter = body_text[0 .. body_text.len - 1];

    for ([_][]const u8{ longer, shorter }) |body| {
        var transport: FakeTransport = .of(body);

        const result = install(
            FakeTransport,
            &transport,
            testing.io,
            temporary.dir,
            &file_download,
        );

        try testing.expectError(error.SizeMismatch, result);
        try expect_absent(temporary.dir, "small.onnx");
        try expect_no_leftovers(temporary.dir, &file_download);
    }
}

test "a transfer cut short, or refused by the server, leaves nothing" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    var cut: FakeTransport = .of(archive);

    cut.cut = @divFloor(archive.len, 2);

    const cut_result = install(FakeTransport, &cut, testing.io, temporary.dir, &archive_download);

    try testing.expectError(error.ConnectionFailed, cut_result);
    try expect_no_leftovers(temporary.dir, &archive_download);

    var refused: FakeTransport = .of(archive);

    refused.failure = error.StatusUnexpected;

    const refused_result = install(
        FakeTransport,
        &refused,
        testing.io,
        temporary.dir,
        &archive_download,
    );

    try testing.expectError(error.StatusUnexpected, refused_result);
    try expect_absent(temporary.dir, "unpacked");
    try expect_no_leftovers(temporary.dir, &archive_download);
}

test "a gzip tarball unpacks into its target with its leading directories stripped" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    var transport: FakeTransport = .of(archive);

    try install(FakeTransport, &transport, testing.io, temporary.dir, &archive_download);

    var buffer_first: [64]u8 = undefined;
    var buffer_second: [1024]u8 = undefined;
    const first = try temporary.dir.readFile(testing.io, "unpacked/first.txt", &buffer_first);
    const second = try temporary.dir.readFile(testing.io, "unpacked/second.bin", &buffer_second);

    try testing.expectEqualStrings("The first member is unpacked.\n", first);
    try testing.expectEqual(@as(usize, 768), second.len);

    for (second, 0..) |byte, index| {
        try testing.expectEqual(@as(u8, @truncate(index)), byte);
    }

    try expect_no_leftovers(temporary.dir, &archive_download);

    try remove(testing.io, temporary.dir, &archive_download);
    try expect_absent(temporary.dir, "unpacked");
}

test "leftovers from an install that was killed are cleared by the next one" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    const Options = std.Io.Dir.WriteFileOptions;
    const stale: Options = .{ .data = "stale", .sub_path = "unpacked.part" };
    const nested: Options = .{ .data = "stale", .sub_path = "unpacked.extract/old" };

    try temporary.dir.writeFile(testing.io, stale);
    try temporary.dir.createDirPath(testing.io, "unpacked.extract");
    try temporary.dir.writeFile(testing.io, nested);

    try testing.expectEqual(@as(u64, 5), part_bytes(testing.io, temporary.dir, &archive_download));

    var transport: FakeTransport = .of(archive);

    try install(FakeTransport, &transport, testing.io, temporary.dir, &archive_download);
    try expect_absent(temporary.dir, "unpacked/old");
    try expect_no_leftovers(temporary.dir, &archive_download);
    try testing.expectEqual(@as(u64, 0), part_bytes(testing.io, temporary.dir, &archive_download));
}

test "a download of several files puts each in its target folder, and a bad one leaves nothing" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    var transport: FakeTransport = .of(body_text);

    try install(FakeTransport, &transport, testing.io, temporary.dir, &files_download);

    var buffer: [64]u8 = undefined;

    for ([_][]const u8{ "pair/first.onnx", "pair/second.onnx" }) |name| {
        const installed = try temporary.dir.readFile(testing.io, name, &buffer);

        try testing.expectEqualStrings(body_text, installed);
    }

    try testing.expectEqual(@as(u32, 2), transport.requests);
    try testing.expectEqual(@as(u64, 0), part_bytes(testing.io, temporary.dir, &files_download));
    try expect_no_leftovers(temporary.dir, &files_download);
    try remove(testing.io, temporary.dir, &files_download);
    try expect_absent(temporary.dir, "pair");

    var forged = body_text.*;

    forged[0] = 'T';

    var refused: FakeTransport = .of(&forged);

    const result = install(FakeTransport, &refused, testing.io, temporary.dir, &files_download);

    try testing.expectError(error.DigestMismatch, result);
    try testing.expectEqual(@as(u32, 1), refused.requests);
    try expect_absent(temporary.dir, "pair");
    try expect_no_leftovers(temporary.dir, &files_download);
}

test "the progress of several files counts the finished ones and the one in flight" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    const Options = std.Io.Dir.WriteFileOptions;
    const finished: Options = .{ .data = body_text, .sub_path = "pair.extract/first.onnx" };
    const flight: Options = .{ .data = "partial", .sub_path = "pair.extract/second.onnx.part" };

    try testing.expectEqual(@as(u64, 0), part_bytes(testing.io, temporary.dir, &files_download));
    try temporary.dir.createDirPath(testing.io, "pair.extract");
    try temporary.dir.writeFile(testing.io, finished);
    try temporary.dir.writeFile(testing.io, flight);

    const expected = body_text.len + "partial".len;

    try testing.expectEqual(expected, part_bytes(testing.io, temporary.dir, &files_download));
}

test "every exit but installed has a message" {
    for (std.enums.values(Exit)) |exit| {
        if (exit == .installed) continue;

        try testing.expect(exit.message().len > 0);
    }

    try testing.expectEqual(Exit.mismatch, Exit.of(error.DigestMismatch));
    try testing.expectEqual(Exit.transport, Exit.of(error.ConnectionFailed));
    try testing.expectEqual(Exit.disk_full, Exit.of(error.DiskFull));
}

fn expect_absent(directory: std.Io.Dir, name: []const u8) !void {
    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(name.len > 0);

    const options: std.Io.Dir.StatFileOptions = .{ .follow_symlinks = false };
    const result = directory.statFile(testing.io, name, options);

    try testing.expectError(error.FileNotFound, result);
}

fn expect_no_leftovers(directory: std.Io.Dir, download: *const Download) !void {
    assert(directory.handle != std.Io.Dir.cwd().handle);
    assert(download.target.len > 0);

    var part_buffer: [name_bytes_max]u8 = undefined;
    var staging_buffer: [name_bytes_max]u8 = undefined;

    try expect_absent(directory, name_of(&part_buffer, download.target, .part));
    try expect_absent(directory, name_of(&staging_buffer, download.target, .extract));
}
