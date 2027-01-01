const std = @import("std");

const interface = @import("../interface.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const descriptor_valid = interface.descriptor_valid;

const Watch = @This();

descriptor: interface.Descriptor,
source: Source,

pub const Error = error{WatchUnavailable};

pub const Events = enum {
    arrivals,
    changes,

    fn filter(events: Events) u32 {
        const names = win32.FILE_NOTIFY_CHANGE_DIR_NAME | win32.FILE_NOTIFY_CHANGE_FILE_NAME;

        const result: u32 = switch (events) {
            .arrivals => names,
            .changes => names | win32.FILE_NOTIFY_CHANGE_LAST_WRITE |
                win32.FILE_NOTIFY_CHANGE_SIZE,
        };

        assert(result & names == names);

        return result;
    }
};

const Source = union(enum) {
    cameras: win32.HCMNOTIFICATION,
    folder,
};

const drain_rounds_max: u32 = 64;

const camera_class: win32.GUID = .{
    .Data1 = 0xe5323777,
    .Data2 = 0xf976,
    .Data3 = 0x4f5b,
    .Data4 = .{ 0x9b, 0x55, 0xb9, 0x46, 0x99, 0xc4, 0x6e, 0x44 },
};

pub fn init(watch: *Watch, path: [:0]const u8, events: Events) Error!void {
    assert(path.len > 0);
    assert(std.Io.Dir.path.isAbsolute(path));

    var buffer: sys.PathWide = undefined;
    const wide = sys.path_wide(&buffer, path) catch return error.WatchUnavailable;
    const filter = events.filter();
    const change = win32.FindFirstChangeNotificationW(wide.ptr, win32.TRUE, filter);

    if (change == win32.INVALID_HANDLE_VALUE) return error.WatchUnavailable;

    watch.* = .{ .descriptor = change, .source = .folder };

    assert(descriptor_valid(watch.descriptor));
}

pub fn init_cameras(watch: *Watch) Error!void {
    const event = sys.event_open(.manual) catch return error.WatchUnavailable;
    errdefer sys.close(event);

    var filter: win32.CM_NOTIFY_FILTER = std.mem.zeroes(win32.CM_NOTIFY_FILTER);

    filter.cbSize = @sizeOf(win32.CM_NOTIFY_FILTER);
    filter.FilterType = win32.CM_NOTIFY_FILTER_TYPE_DEVICEINTERFACE;
    filter.u.DeviceInterface.ClassGuid = camera_class;

    var notification: ?win32.HCMNOTIFICATION = null;

    const status = win32.CM_Register_Notification(
        &filter,
        event,
        camera_changed,
        &notification,
    );

    if (status != win32.CR_SUCCESS) return error.WatchUnavailable;

    const registered = notification orelse return error.WatchUnavailable;

    watch.* = .{ .descriptor = event, .source = .{ .cameras = registered } };

    assert(descriptor_valid(watch.descriptor));
}

pub fn add(watch: *Watch, path: [:0]const u8, events: Events) Error!void {
    assert(descriptor_valid(watch.descriptor));
    assert(std.Io.Dir.path.isAbsolute(path));
    assert(events == .changes);
    assert(watch.source == .folder);
}

pub fn deinit(watch: *Watch) void {
    assert(descriptor_valid(watch.descriptor));

    switch (watch.source) {
        .cameras => |notification| {
            const status = win32.CM_Unregister_Notification(notification);

            assert(status == win32.CR_SUCCESS);

            sys.close(watch.descriptor);
        },
        .folder => {
            const closed = win32.FindCloseChangeNotification(watch.descriptor);

            assert(closed != win32.FALSE);
        },
    }

    watch.* = undefined;
}

pub fn drain(watch: *Watch) u32 {
    assert(descriptor_valid(watch.descriptor));
    assert(drain_rounds_max > 1);

    return switch (watch.source) {
        .cameras => @intFromBool(sys.event_take(watch.descriptor)),
        .folder => watch.folder_drain(),
    };
}

fn folder_drain(watch: *Watch) u32 {
    assert(watch.source == .folder);

    var rounds: u32 = 0;

    while (rounds < drain_rounds_max) : (rounds += 1) {
        if (!sys.ready(watch.descriptor)) break;
        if (win32.FindNextChangeNotification(watch.descriptor) == win32.FALSE) break;
    }

    assert(rounds <= drain_rounds_max);

    return rounds;
}

fn camera_changed(
    notification: ?win32.HCMNOTIFICATION,
    context: ?*anyopaque,
    action: u32,
    data: *const anyopaque,
    data_bytes: u32,
) callconv(.winapi) u32 {
    assert(context != null);
    assert(data_bytes > 0);

    _ = notification;
    _ = data;

    if (action == win32.CM_NOTIFY_ACTION_DEVICEINTERFACEARRIVAL) sys.event_signal(context.?);

    return win32.ERROR_SUCCESS;
}

const testing = std.testing;

const wait_ms: i32 = 2000;

fn folder_path(directory: std.Io.Dir, buffer: *[4096]u8) ![:0]const u8 {
    const length = try directory.realPath(testing.io, buffer[0 .. buffer.len - 1]);

    buffer[length] = 0;

    return buffer[0..length :0];
}

test "a file written, renamed, or deleted in a watched folder is seen each time" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    const directory = temporary.dir;
    var buffer: [4096]u8 = undefined;
    var watch: Watch = undefined;

    try watch.init(try folder_path(directory, &buffer), .changes);
    defer watch.deinit();

    try testing.expectEqual(@as(u32, 0), watch.drain());

    try directory.writeFile(testing.io, .{ .data = "first", .sub_path = "clip.wav" });
    try sys.wait(&.{watch.descriptor}, wait_ms);
    try testing.expect(watch.drain() > 0);

    try directory.rename("clip.wav", directory, "renamed.wav", testing.io);
    try sys.wait(&.{watch.descriptor}, wait_ms);
    try testing.expect(watch.drain() > 0);

    try directory.deleteFile(testing.io, "renamed.wav");
    try sys.wait(&.{watch.descriptor}, wait_ms);
    try testing.expect(watch.drain() > 0);
}

test "a file written in a subfolder is seen by the watch on the folder above it" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    const directory = temporary.dir;

    try directory.createDirPath(testing.io, "Celebrities");

    var buffer: [4096]u8 = undefined;
    var watch: Watch = undefined;

    try watch.init(try folder_path(directory, &buffer), .changes);
    defer watch.deinit();

    try directory.writeFile(testing.io, .{ .data = "cher", .sub_path = "Celebrities/cher.wav" });
    try sys.wait(&.{watch.descriptor}, wait_ms);
    try testing.expect(watch.drain() > 0);
}

test "a watch for cameras opens, is quiet, and closes" {
    var watch: Watch = undefined;

    try watch.init_cameras();
    defer watch.deinit();

    try testing.expectEqual(@as(u32, 0), watch.drain());
}

test "an arriving camera signals the watch and a removed one does not" {
    const event = try sys.event_open(.manual);
    defer sys.close(event);

    const data: u32 = 0;
    const removal: u32 = 1;

    _ = camera_changed(null, event, removal, &data, @sizeOf(u32));

    try testing.expect(!sys.ready(event));

    const arrival = win32.CM_NOTIFY_ACTION_DEVICEINTERFACEARRIVAL;

    _ = camera_changed(null, event, arrival, &data, @sizeOf(u32));

    try testing.expect(sys.ready(event));
}
