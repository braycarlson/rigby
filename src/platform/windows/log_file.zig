const std = @import("std");

const interface = @import("../interface.zig");
const paths = @import("paths.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.platform);

const Names = struct {
    current: []const u8,
    previous: []const u8,
};

const names: Names = .{ .current = "rigby.log", .previous = "rigby.old.log" };

comptime {
    assert(!std.mem.eql(u8, names.current, names.previous));
}

pub fn open(environment: *const std.process.Environ.Map) void {
    if (win32.GetStdHandle(win32.STD_ERROR_HANDLE)) |present| {
        if (interface.descriptor_valid(present)) return;
    }

    var buffers: [2][interface.path_bytes_max]u8 = undefined;
    const current = paths.data_directory_find(environment, &buffers[0], names.current);
    const previous = paths.data_directory_find(environment, &buffers[1], names.previous);

    if (current.len == 0) return;
    if (previous.len == 0) return;

    const file = create(&.{ .current = current, .previous = previous }) orelse return;
    const redirected = win32.SetStdHandle(win32.STD_ERROR_HANDLE, file);

    assert(redirected != win32.FALSE);

    log.info("the previous log is in {s}", .{previous});
}

fn create(files: *const Names) ?win32.HANDLE {
    assert(files.current.len > 0);
    assert(files.previous.len > 0);

    var buffers: [2]sys.PathWide = undefined;

    const target = sys.path_wide(&buffers[0], files.current) catch |err| switch (err) {
        error.Broken, error.Failed => return null,
    };

    const retired = sys.path_wide(&buffers[1], files.previous) catch |err| switch (err) {
        error.Broken, error.Failed => return null,
    };

    const moved = win32.MoveFileExW(target.ptr, retired.ptr, win32.MOVEFILE_REPLACE_EXISTING);

    const inherited: win32.SECURITY_ATTRIBUTES = .{
        .bInheritHandle = win32.TRUE,
        .lpSecurityDescriptor = null,
        .nLength = @sizeOf(win32.SECURITY_ATTRIBUTES),
    };

    const file = win32.CreateFileW(
        target.ptr,
        win32.FILE_APPEND_DATA | win32.SYNCHRONIZE,
        win32.FILE_SHARE_DELETE | win32.FILE_SHARE_READ | win32.FILE_SHARE_WRITE,
        &inherited,
        win32.OPEN_ALWAYS,
        win32.FILE_ATTRIBUTE_NORMAL,
        null,
    ) orelse return null;

    if (!interface.descriptor_valid(file)) return null;
    if (moved == win32.FALSE) log.debug("no log was there before", .{});

    return file;
}
