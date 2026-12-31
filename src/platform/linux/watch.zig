const std = @import("std");

const interface = @import("../interface.zig");

const assert = std.debug.assert;
const linux = std.os.linux;

const Watch = @This();

descriptor: interface.Descriptor,

pub const Error = error{WatchUnavailable};

pub const Events = enum {
    arrivals,
    changes,

    fn mask(events: Events) u32 {
        const result: u32 = switch (events) {
            .arrivals => linux.IN.CREATE | linux.IN.ATTRIB,
            .changes => linux.IN.CREATE | linux.IN.DELETE | linux.IN.MOVED_FROM |
                linux.IN.MOVED_TO | linux.IN.CLOSE_WRITE | linux.IN.DELETE_SELF |
                linux.IN.MOVE_SELF,
        };

        assert(result != 0);
        assert((result & linux.IN.CREATE) != 0);

        return result;
    }
};

const drain_rounds_max: u32 = 64;
const event_buffer_bytes: u32 = 4096;

pub fn init(watch: *Watch, path: [:0]const u8, events: Events) Error!void {
    assert(path.len > 0);
    assert(path[0] == '/');

    const raw = linux.inotify_init1(linux.IN.CLOEXEC | linux.IN.NONBLOCK);

    if (linux.errno(raw) != .SUCCESS) return error.WatchUnavailable;

    watch.descriptor = @intCast(raw);
    errdefer _ = linux.close(watch.descriptor);

    const added = linux.inotify_add_watch(watch.descriptor, path, events.mask());

    if (linux.errno(added) != .SUCCESS) return error.WatchUnavailable;

    assert(watch.descriptor >= 0);
}

pub fn add(watch: *Watch, path: [:0]const u8, events: Events) Error!void {
    assert(watch.descriptor >= 0);
    assert(path.len > 0);
    assert(path[0] == '/');

    const added = linux.inotify_add_watch(watch.descriptor, path, events.mask());

    if (linux.errno(added) != .SUCCESS) return error.WatchUnavailable;
}

pub fn deinit(watch: *Watch) void {
    assert(watch.descriptor >= 0);

    _ = linux.close(watch.descriptor);
    watch.descriptor = -1;
}

pub fn drain(watch: *Watch) u32 {
    assert(watch.descriptor >= 0);
    assert(event_buffer_bytes >= @sizeOf(linux.inotify_event) + linux.NAME_MAX + 1);

    var buffer: [event_buffer_bytes]u8 align(@alignOf(linux.inotify_event)) = undefined;
    var total: u32 = 0;
    var rounds: u32 = 0;

    while (rounds < drain_rounds_max) : (rounds += 1) {
        const raw = linux.read(watch.descriptor, &buffer, buffer.len);

        if (linux.errno(raw) != .SUCCESS) break;
        if (raw == 0) break;

        total += @intCast(raw);
    }

    assert(total <= drain_rounds_max * event_buffer_bytes);

    return total;
}

const testing = std.testing;

test "a file created in a watched directory makes the watch readable" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    var real_buffer: [4096]u8 = undefined;

    const real_length = try temporary.dir.realPath(
        testing.io,
        real_buffer[0 .. real_buffer.len - 1],
    );

    real_buffer[real_length] = 0;

    var watch: Watch = undefined;

    try watch.init(real_buffer[0..real_length :0], .arrivals);
    defer watch.deinit();

    try testing.expectEqual(@as(u32, 0), watch.drain());

    try temporary.dir.writeFile(testing.io, .{ .data = "", .sub_path = "video0" });

    try testing.expect(watch.drain() > 0);
    try testing.expectEqual(@as(u32, 0), watch.drain());
}

test "a file rewritten, renamed, or deleted in a folder watched for changes is seen each time" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    const directory = temporary.dir;

    try directory.writeFile(testing.io, .{ .data = "first", .sub_path = "clip.wav" });

    var real_buffer: [4096]u8 = undefined;

    const real_length = try directory.realPath(
        testing.io,
        real_buffer[0 .. real_buffer.len - 1],
    );

    real_buffer[real_length] = 0;

    var watch: Watch = undefined;

    try watch.init(real_buffer[0..real_length :0], .changes);
    defer watch.deinit();

    try testing.expectEqual(@as(u32, 0), watch.drain());

    try directory.writeFile(testing.io, .{ .data = "second", .sub_path = "clip.wav" });
    try testing.expect(watch.drain() > 0);

    try directory.rename("clip.wav", directory, "renamed.wav", testing.io);
    try testing.expect(watch.drain() > 0);

    try directory.deleteFile(testing.io, "renamed.wav");
    try testing.expect(watch.drain() > 0);
    try testing.expectEqual(@as(u32, 0), watch.drain());
}

test "a folder added to a watch reports its own changes, and an unwatched sibling stays quiet" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    const directory = temporary.dir;

    try directory.createDirPath(testing.io, "Celebrities");
    try directory.createDirPath(testing.io, "Creators");

    var real_buffer: [4096]u8 = undefined;

    const real_length = try directory.realPath(
        testing.io,
        real_buffer[0 .. real_buffer.len - 1],
    );

    real_buffer[real_length] = 0;

    var watch: Watch = undefined;

    try watch.init(real_buffer[0..real_length :0], .changes);
    defer watch.deinit();

    try testing.expectEqual(@as(u32, 0), watch.drain());

    try directory.writeFile(testing.io, .{ .data = "beast", .sub_path = "Creators/MrBeast.wav" });
    try testing.expectEqual(@as(u32, 0), watch.drain());

    var group_buffer: [4096]u8 = undefined;

    const group = try std.mem.printSentinel(
        &group_buffer,
        "{s}/Celebrities",
        .{real_buffer[0..real_length]},
        0,
    );

    try watch.add(group, .changes);

    try directory.writeFile(testing.io, .{ .data = "cher", .sub_path = "Celebrities/cher.wav" });
    try testing.expect(watch.drain() > 0);
    try testing.expectEqual(@as(u32, 0), watch.drain());
}
