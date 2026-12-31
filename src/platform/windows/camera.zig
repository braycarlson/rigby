const std = @import("std");

const CameraReceiver = @import("camera_receiver.zig");
const com = @import("com.zig");
const interface = @import("../interface.zig");
const media = @import("media.zig");
const MediaDevices = @import("media_devices.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;

const DeviceError = interface.DeviceError;
const Frame = interface.Frame;
const GUID = win32.GUID;
const Mode = interface.Mode;
const Modes = interface.Modes;
const Path = interface.Path;
const Take = interface.Take;

const Camera = @This();

descriptor: ?sys.Descriptor,
devices: *const MediaDevices,
held: [interface.buffer_count]?Held,
offered: Modes,
path: Path,
session: ?Session,
streaming: bool,

const Held = struct {
    buffer: *media.Buffer,
    sample: *media.Sample,

    fn drop(held: *const Held) void {
        assert(@intFromPtr(held.buffer) != @intFromPtr(held.sample));
        assert(@intFromPtr(held.buffer.vtable) != @intFromPtr(held.sample.vtable));

        held.buffer.close();
        com.release(held.buffer);
        com.release(held.sample);
    }
};

const Native = union(enum) {
    end,
    format: *media.Format,
};

const Session = struct {
    reader: *media.Reader,
    receiver: *CameraReceiver,

    fn close(session: *const Session) void {
        session.receiver.stop();
        com.release(session.reader);

        const count = session.receiver.release();

        assert(count < std.math.maxInt(u32));
    }
};

const format_count_max: u32 = 512;

comptime {
    assert(format_count_max >= interface.mode_count_max);
}

pub fn init(camera: *Camera) void {
    camera.descriptor = null;
    camera.held = @splat(null);
    camera.session = null;
    camera.streaming = false;

    assert(camera.descriptor == null);
    assert(!camera.streaming);
}

pub fn open(camera: *Camera, devices: *const MediaDevices, path: *const Path) DeviceError!void {
    assert(camera.descriptor == null);
    assert(path.count() > 0);

    const descriptor = sys.event_open(.manual) catch return error.RequestFailed;
    errdefer camera.descriptor = null;
    errdefer sys.close(descriptor);

    camera.descriptor = descriptor;
    camera.devices = devices;
    camera.offered = .empty;
    camera.path = path.*;

    const session = try camera.session_open();
    defer session.close();

    try modes_read(session.reader, &camera.offered);

    assert(camera.session == null);
}

pub fn close(camera: *Camera) void {
    assert(camera.descriptor != null);

    if (camera.streaming) camera.stop();

    sys.close(camera.descriptor.?);
    camera.descriptor = null;

    assert(!camera.streaming);
}

pub fn modes(camera: *const Camera, list: *Modes) void {
    assert(camera.descriptor != null);
    assert(list.count == 0);

    list.push_slice_assume_capacity(camera.offered.slice());

    assert(list.count == camera.offered.count);
}

pub fn start(camera: *Camera, mode: *const Mode) DeviceError!void {
    assert(camera.descriptor != null);
    assert(camera.session == null);
    assert(!camera.streaming);

    const session = try camera.session_open();
    errdefer session.close();

    try format_set(session.reader, mode);

    const status = session.receiver.start(session.reader);

    if (com.failed(status)) return MediaDevices.error_of(status);

    camera.session = session;
    camera.streaming = true;

    assert(camera.session != null);
}

pub fn stop(camera: *Camera) void {
    assert(camera.streaming);
    assert(camera.session != null);

    for (&camera.held) |*slot| {
        if (slot.*) |*held| held.drop();

        slot.* = null;
    }

    camera.session.?.close();
    camera.session = null;
    camera.streaming = false;

    assert(camera.session == null);
}

pub fn take(camera: *Camera) DeviceError!Take {
    assert(camera.streaming);
    assert(camera.session != null);

    const index = camera.slot_free() orelse return .pending;

    const arrival = switch (camera.session.?.receiver.take()) {
        .arrival => |arrival| arrival,
        .failure => |status| return MediaDevices.error_of(status),
        .none => return .pending,
    };

    errdefer com.release(arrival.sample);

    var slot: com.Slot = .empty;

    media.check(arrival.sample.vtable.buffer(arrival.sample, &slot)) catch {
        return error.RequestFailed;
    };

    const buffer = slot.take(media.Buffer) orelse return error.RequestFailed;
    errdefer com.release(buffer);

    const bytes = buffer.read() catch return error.RequestFailed;

    camera.held[index] = .{ .buffer = buffer, .sample = arrival.sample };

    return .{
        .frame = .{
            .bytes = bytes,
            .index = index,
            .sequence = arrival.sequence,
            .skipped = @min(arrival.skipped, interface.buffer_count_max - 1),
        },
    };
}

pub fn give(camera: *Camera, frame: *const Frame) DeviceError!void {
    assert(camera.streaming);
    assert(frame.index < camera.held.len);

    const slot = &camera.held[frame.index];

    slot.*.?.drop();
    slot.* = null;
}

pub fn poll_descriptor(camera: *const Camera) ?sys.Descriptor {
    if (!camera.streaming) return null;

    assert(camera.descriptor != null);

    return camera.descriptor;
}

fn session_open(camera: *const Camera) DeviceError!Session {
    assert(camera.path.count() > 0);

    const receiver = CameraReceiver.init(camera.descriptor.?) catch return error.RequestFailed;
    errdefer _ = receiver.release();

    const reader = try camera.devices.reader_open(&camera.path, &receiver.callback);

    assert(receiver.reader == null);

    return .{ .reader = reader, .receiver = receiver };
}

fn slot_free(camera: *const Camera) ?u32 {
    comptime assert(interface.buffer_count > 0);

    for (&camera.held, 0..) |*slot, index| {
        if (slot.* == null) return @intCast(index);
    }

    return null;
}

fn native_at(reader: *media.Reader, index: u32) DeviceError!Native {
    assert(index < format_count_max);

    var slot: com.Slot = .empty;
    const stream = media.reader_stream_video;
    const status = reader.vtable.format_native(reader, stream, index, &slot);

    if (status == media.error_types_end) return .end;
    if (com.failed(status)) return MediaDevices.error_of(status);

    return .{ .format = slot.take(media.Format) orelse return error.RequestFailed };
}

fn format_set(reader: *media.Reader, mode: *const Mode) DeviceError!void {
    assert(mode.height > 0);
    assert(mode.width > 0);

    for (0..format_count_max) |index| {
        const format = switch (try native_at(reader, @intCast(index))) {
            .end => break,
            .format => |format| format,
        };

        defer com.release(format);

        const candidate = mode_of(.of(format)) orelse continue;

        if (!std.meta.eql(candidate, mode.*)) continue;

        const status = reader.vtable.format_set(reader, media.reader_stream_video, null, format);

        if (com.failed(status)) return MediaDevices.error_of(status);

        return;
    }

    return error.FormatRejected;
}

fn modes_read(reader: *media.Reader, list: *Modes) DeviceError!void {
    assert(list.count == 0);

    for (0..format_count_max) |index| {
        if (list.full()) break;

        const format = switch (try native_at(reader, @intCast(index))) {
            .end => break,
            .format => |format| format,
        };

        defer com.release(format);

        const mode = mode_of(.of(format)) orelse continue;

        if (!listed(list, &mode)) list.push_slot_assume_capacity().* = mode;
    }

    assert(list.count <= interface.mode_count_max);
}

fn listed(list: *const Modes, mode: *const Mode) bool {
    assert(mode.width > 0);
    assert(mode.height > 0);

    for (list.slice()) |*other| {
        if (std.meta.eql(other.*, mode.*)) return true;
    }

    return false;
}

fn mode_of(attributes: *media.Attributes) ?Mode {
    comptime assert(@bitSizeOf(@FieldType(Mode, "width")) == 32);

    const subtype = attributes.class_at(&media.key_subtype) orelse return null;
    const size = attributes.pair_at(&media.key_frame_size) orelse return null;
    const rate = attributes.pair_at(&media.key_frame_rate) orelse return null;

    const result: Mode = .{
        .format = fourcc_of(&subtype) orelse return null,
        .height = size.low,
        .interval = .{ .denominator = rate.high, .numerator = rate.low },
        .width = size.high,
    };

    if (result.height == 0) return null;
    if (result.height > interface.frame_height_max) return null;
    if (result.width == 0) return null;
    if (result.width > interface.frame_width_max) return null;
    if (result.interval.denominator == 0) return null;
    if (result.interval.numerator == 0) return null;
    if (padded(attributes, &result)) return null;

    return result;
}

fn padded(attributes: *media.Attributes, mode: *const Mode) bool {
    assert(mode.width > 0);

    const stride = attributes.unsigned_at(&media.key_stride) orelse return false;

    const line_bytes = switch (mode.format) {
        .mjpeg => return false,
        .nv12 => mode.width,
        .yuyv => mode.width * interface.packed_bytes_per_pixel,
        _ => unreachable,
    };

    assert(line_bytes >= mode.width);

    return stride != line_bytes;
}

fn fourcc_of(subtype: *const GUID) ?interface.Fourcc {
    comptime assert(media.subtype_yuy2.Data1 != media.subtype_mjpeg.Data1);

    if (subtype.eql(&media.subtype_mjpeg)) return .mjpeg;
    if (subtype.eql(&media.subtype_nv12)) return .nv12;
    if (subtype.eql(&media.subtype_yuy2)) return .yuyv;

    return null;
}
