const std = @import("std");

const child_module = @import("../../child.zig");
const interface = @import("../interface.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.platform);

const folder_opener = "xdg-open";

pub fn data_directory_find(
    environment: *const std.process.Environ.Map,
    buffer: []u8,
    name: []const u8,
) []const u8 {
    assert(buffer.len > name.len);
    assert(name.len > 0);

    if (environment.get("XDG_DATA_HOME")) |data| {
        if (std.Io.Dir.path.isAbsolute(data)) {
            return std.mem.print(
                buffer,
                "{s}/rigby/{s}",
                .{ data, name },
            ) catch |err| switch (err) {
                error.NoSpaceLeft => "",
            };
        }
    }

    const home = environment.get("HOME") orelse return "";

    if (!std.Io.Dir.path.isAbsolute(home)) return "";

    return std.mem.print(
        buffer,
        "{s}/.local/share/rigby/{s}",
        .{ home, name },
    ) catch |err| switch (err) {
        error.NoSpaceLeft => "",
    };
}

pub fn folder_open(io: std.Io, path: []const u8) interface.FolderError!void {
    assert(path.len > 0);
    assert(std.Io.Dir.path.isAbsolute(path));

    const argv = [_][]const u8{ folder_opener, path };

    var child = std.process.spawn(io, .{
        .argv = &argv,
        .stderr = .ignore,
        .stdin = .ignore,
        .stdout = .ignore,
    }) catch |err| {
        log.warn("{s} did not start: {t}", .{ folder_opener, err });

        return error.FolderUnavailable;
    };

    const term = child_module.reap(&child, io) catch |err| {
        return log.warn("{s} was not reaped: {t}", .{ folder_opener, err });
    };

    if (term.success()) return;

    log.warn("{s} could not open {s}: {any}", .{ folder_opener, path, term });

    return error.FolderUnavailable;
}

const testing = std.testing;

test "the data folder follows XDG_DATA_HOME, then HOME, and is empty without either" {
    var environment: std.process.Environ.Map = .init(testing.allocator);
    defer environment.deinit();

    var buffer: [64]u8 = undefined;

    try testing.expectEqualStrings("", data_directory_find(&environment, &buffer, "models"));

    try environment.put("HOME", "/home/someone");

    try testing.expectEqualStrings(
        "/home/someone/.local/share/rigby/models",
        data_directory_find(&environment, &buffer, "models"),
    );

    try environment.put("XDG_DATA_HOME", "relative");

    try testing.expectEqualStrings(
        "/home/someone/.local/share/rigby/voices",
        data_directory_find(&environment, &buffer, "voices"),
    );

    try environment.put("XDG_DATA_HOME", "/data");

    try testing.expectEqualStrings(
        "/data/rigby/voices",
        data_directory_find(&environment, &buffer, "voices"),
    );

    var small: [8]u8 = undefined;

    try testing.expectEqualStrings("", data_directory_find(&environment, &small, "voices"));
}
