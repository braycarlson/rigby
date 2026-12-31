const std = @import("std");

const camera_channel = @import("camera_channel.zig");
const com = @import("com.zig");
const frame_mailbox = @import("../../frame_mailbox.zig");
const global = @import("global.zig");
const interface = @import("../interface.zig");
const media = @import("media.zig");
const MediaDevices = @import("media_devices.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.loopback);

const Channel = camera_channel.Channel;
const Consumers = interface.Consumers;
const DeviceError = interface.DeviceError;
const Mode = interface.Mode;
const Parameters = camera_channel.Parameters;
const Path = interface.Path;
const Write = interface.Write;

const Loopback = @This();

camera: ?*media.VirtualCamera,
channel: Channel,
descriptor: ?sys.Descriptor,
devices: *const MediaDevices,
frame: sys.Descriptor,
frame_bytes: u32,
parameters: Parameters,
viewing: ?Viewing,
watching: bool,

const Viewing = struct {
    beat: u32,
    beat_ms: u64,
    section: global.Section,
    writer: frame_mailbox.Writer,

    fn stalled(viewing: *Viewing) bool {
        const beat = viewing.writer.beat();
        const now_ms = win32.GetTickCount64();

        assert(now_ms >= viewing.beat_ms);

        if (beat != viewing.beat) {
            viewing.beat = beat;
            viewing.beat_ms = now_ms;
        }

        assert(viewing.beat == beat);

        return now_ms - viewing.beat_ms > stall_ms_max;
    }
};

const stall_ms_max: u64 = 3000;

comptime {
    assert(stall_ms_max > 0);
}

pub fn init(loopback: *Loopback) void {
    loopback.camera = null;
    loopback.descriptor = null;
    loopback.frame_bytes = 0;
    loopback.viewing = null;
    loopback.watching = false;

    assert(!loopback.watching);
}

pub fn open(loopback: *Loopback, devices: *const MediaDevices, path: *const Path) DeviceError!void {
    assert(loopback.descriptor == null);
    assert(!loopback.watching);

    if (!std.mem.eql(u8, path.slice(), MediaDevices.name_own)) return error.DeviceUnavailable;

    const channel = channel_random() orelse return error.RequestFailed;
    var name: camera_channel.Name = undefined;

    const frame = global.event_create(channel.name(.frame, &name), .automatic) catch {
        return error.RequestFailed;
    };

    errdefer sys.close(frame.descriptor);

    const state = global.event_create(channel.name(.state, &name), .manual) catch {
        return error.RequestFailed;
    };

    loopback.channel = channel;
    loopback.descriptor = state.descriptor;
    loopback.devices = devices;
    loopback.frame = frame.descriptor;

    assert(loopback.camera == null);
}

pub fn close(loopback: *Loopback) void {
    assert(loopback.descriptor != null);

    loopback.viewing_drop();
    loopback.camera_drop();
    sys.close(loopback.descriptor.?);
    sys.close(loopback.frame);
    loopback.init();

    assert(loopback.descriptor == null);
}

pub fn configure(loopback: *Loopback, mode: *const Mode) DeviceError!void {
    assert(loopback.descriptor != null);
    assert(loopback.camera == null);
    assert(mode.format == .yuyv);

    const parameters: Parameters = .{
        .channel = loopback.channel,
        .format = .{ .height = mode.height, .width = mode.width },
        .interval = mode.interval,
    };

    if (!parameters.valid()) return error.FormatRejected;

    loopback.camera = try loopback.devices.virtual_create(&parameters);
    loopback.frame_bytes = parameters.format.bytes();
    loopback.parameters = parameters;

    assert(loopback.frame_bytes == interface.packed_bytes(mode));
}

pub fn watch(loopback: *Loopback) DeviceError!void {
    assert(loopback.camera != null);
    assert(!loopback.watching);

    loopback.watching = true;
}

pub fn consumers(loopback: *Loopback) DeviceError!Consumers {
    assert(loopback.camera != null);
    assert(loopback.watching);

    if (!sys.event_take(loopback.descriptor.?)) return .pending;

    loopback.viewing_drop();
    loopback.viewing_open();

    return .{ .count = @intFromBool(loopback.viewing != null) };
}

pub fn write(loopback: *Loopback, bytes: []const u8) DeviceError!Write {
    assert(bytes.len == loopback.frame_bytes);
    assert(loopback.camera != null);

    const viewing = if (loopback.viewing) |*viewing| viewing else return .written;

    if (viewing.stalled()) {
        log.warn("the camera service stopped taking pictures", .{});

        loopback.viewing_drop();
        sys.event_signal(loopback.descriptor.?);

        return .dropped;
    }

    if (!viewing.writer.write(bytes)) return .dropped;

    sys.event_signal(loopback.frame);

    return .written;
}

pub fn poll_descriptor(loopback: *const Loopback) ?sys.Descriptor {
    if (!loopback.watching) return null;

    assert(loopback.descriptor != null);

    return loopback.descriptor;
}

fn camera_drop(loopback: *Loopback) void {
    assert(loopback.viewing == null);

    const camera = loopback.camera orelse return;
    const removed = camera.vtable.remove(camera);

    if (com.failed(removed)) {
        log.warn("Windows did not remove the camera: 0x{x:0>8}", .{@as(u32, @bitCast(removed))});
    }

    com.release(camera);
    loopback.camera = null;

    assert(loopback.camera == null);
}

fn viewing_drop(loopback: *Loopback) void {
    if (loopback.viewing) |*viewing| viewing.section.close();

    loopback.viewing = null;

    assert(loopback.viewing == null);
}

fn viewing_open(loopback: *Loopback) void {
    assert(loopback.viewing == null);
    assert(loopback.parameters.valid());

    const bytes = frame_mailbox.memory_bytes(loopback.parameters.format);
    var name: camera_channel.Name = undefined;
    const picture = loopback.channel.name(.picture, &name);
    const section = global.section_open(picture, bytes) orelse return;
    var writer: frame_mailbox.Writer = undefined;

    writer.attach(section.memory, loopback.parameters.format) catch {
        section.close();

        return;
    };

    if (!writer.wanted()) {
        section.close();

        return;
    }

    loopback.viewing = .{
        .beat = writer.beat(),
        .beat_ms = win32.GetTickCount64(),
        .section = section,
        .writer = writer,
    };
}

fn channel_random() ?Channel {
    var bytes: win32.GUID = undefined;

    if (com.failed(win32.CoCreateGuid(&bytes))) return null;

    const high: u64 = bytes.Data1;
    const id = high << 32 | std.mem.readInt(u32, bytes.Data4[4..8], .little);

    if (id == 0) return null;

    assert(id >> 32 == bytes.Data1);

    return .{ .id = id };
}
