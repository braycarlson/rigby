const std = @import("std");

const interface = @import("../interface.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const literal = std.unicode.utf8ToUtf16LeStringLiteral;
const log = std.log.scoped(.platform);

const open_status_min: u32 = 33;
const open_verb = literal("open");

pub fn data_directory_find(
    environment: *const std.process.Environ.Map,
    buffer: []u8,
    name: []const u8,
) []const u8 {
    assert(buffer.len > name.len);
    assert(name.len > 0);

    const local = environment.get("LOCALAPPDATA") orelse return "";

    if (!std.Io.Dir.path.isAbsolute(local)) return "";

    return std.mem.print(buffer, "{s}\\rigby\\{s}", .{ local, name }) catch |err| switch (err) {
        error.NoSpaceLeft => "",
    };
}

pub fn folder_open(_: std.Io, path: []const u8) interface.FolderError!void {
    assert(path.len > 0);
    assert(std.Io.Dir.path.isAbsolute(path));

    var buffer: sys.PathWide = undefined;
    const wide = sys.path_wide(&buffer, path) catch return error.FolderUnavailable;

    for (buffer[0..wide.len]) |*unit| {
        if (unit.* == '/') unit.* = '\\';
    }

    const flags = win32.COINIT_APARTMENTTHREADED | win32.COINIT_DISABLE_OLE1DDE;
    const apartment = win32.CoInitializeEx(null, flags);
    defer if (apartment >= 0) win32.CoUninitialize();

    const status = win32.ShellExecuteW(
        null,
        open_verb,
        wide.ptr,
        null,
        null,
        win32.SW_SHOWNORMAL,
    );

    if (status >= open_status_min) return;

    log.warn("Windows could not open {s}: {d}", .{ path, status });

    return error.FolderUnavailable;
}

const testing = std.testing;

test "the data folder sits under the local application data, and is empty without it" {
    var environment: std.process.Environ.Map = .init(testing.allocator);
    defer environment.deinit();

    var buffer: [64]u8 = undefined;

    try testing.expectEqualStrings("", data_directory_find(&environment, &buffer, "models"));

    try environment.put("LOCALAPPDATA", "C:\\Users\\someone\\AppData\\Local");

    try testing.expectEqualStrings(
        "C:\\Users\\someone\\AppData\\Local\\rigby\\models",
        data_directory_find(&environment, &buffer, "models"),
    );

    var small: [8]u8 = undefined;

    try testing.expectEqualStrings("", data_directory_find(&environment, &small, "models"));
}
