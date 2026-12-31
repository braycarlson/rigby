const std = @import("std");

const interface = @import("../interface.zig");
const sys = @import("sys.zig");
const v4l2 = @import("v4l2.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.loopback);

const Consumers = interface.Consumers;
const DeviceError = interface.DeviceError;
const Mode = interface.Mode;
const Path = interface.Path;
const Write = interface.Write;

descriptor: ?sys.Descriptor,
frame_bytes: u32,
watching: bool,

const Loopback = @This();

pub fn init(loopback: *Loopback) void {
    loopback.descriptor = null;
    loopback.frame_bytes = 0;
    loopback.watching = false;

    assert(loopback.descriptor == null);
    assert(!loopback.watching);
}

pub fn open(loopback: *Loopback, path: *const Path) DeviceError!void {
    assert(loopback.descriptor == null);
    assert(loopback.frame_bytes == 0);

    var terminated: sys.PathTerminated = undefined;
    const path_terminated = sys.path_terminate(&terminated, path);
    const descriptor = sys.open(path_terminated, .read_write) catch |err| return error_of(err);
    errdefer sys.close(descriptor);

    var capability: v4l2.Capability = undefined;
    const request = v4l2.request_capability_query;

    sys.device_control(descriptor, request, &capability) catch |err| return error_of(err);

    const driver = v4l2.text_of(&capability.driver);

    if (!std.mem.eql(u8, driver, v4l2.driver_loopback)) return error.DeviceUnavailable;

    loopback.descriptor = descriptor;

    assert(loopback.descriptor != null);
}

pub fn close(loopback: *Loopback) void {
    assert(loopback.descriptor != null);

    sys.close(loopback.descriptor.?);
    loopback.descriptor = null;
    loopback.frame_bytes = 0;
    loopback.watching = false;

    assert(loopback.descriptor == null);
}

pub fn configure(loopback: *Loopback, mode: *const Mode) DeviceError!void {
    assert(loopback.descriptor != null);
    assert(mode.format == .yuyv);

    var format = std.mem.zeroes(v4l2.Format);

    format.buffer_type = v4l2.buffer_type_output;
    format.format.pixel.width = mode.width;
    format.format.pixel.height = mode.height;
    format.format.pixel.pixel_format = @backingInt(mode.format);
    format.format.pixel.field = v4l2.field_none;
    format.format.pixel.line_bytes = mode.width * interface.packed_bytes_per_pixel;
    format.format.pixel.image_bytes = interface.packed_bytes(mode);
    format.format.pixel.color_space = v4l2.color_space_srgb;

    const descriptor = loopback.descriptor.?;

    sys.device_control(descriptor, v4l2.request_format_set, &format) catch |err| {
        switch (err) {
            error.Invalid => return error.FormatRejected,
            else => return error_of(err),
        }
    };

    const granted = &format.format.pixel;

    if (granted.width != mode.width) return error.FormatRejected;
    if (granted.height != mode.height) return error.FormatRejected;
    if (granted.image_bytes != interface.packed_bytes(mode)) return error.FormatRejected;

    try parameters_set(descriptor, mode);

    loopback.frame_bytes = granted.image_bytes;

    assert(loopback.frame_bytes > 0);
}

pub fn watch(loopback: *Loopback) DeviceError!void {
    assert(loopback.descriptor != null);
    assert(!loopback.watching);

    var subscription = std.mem.zeroes(v4l2.EventSubscription);

    subscription.event_type = v4l2.event_client_usage;
    subscription.flags = v4l2.event_send_initial;

    const descriptor = loopback.descriptor.?;
    const request = v4l2.request_event_subscribe;

    sys.device_control(descriptor, request, &subscription) catch |err| return error_of(err);

    loopback.watching = true;

    assert(loopback.watching);
}

pub fn consumers(loopback: *Loopback) DeviceError!Consumers {
    assert(loopback.descriptor != null);
    assert(loopback.watching);

    var event = std.mem.zeroes(v4l2.Event);

    sys.device_control(loopback.descriptor.?, v4l2.request_event_dequeue, &event) catch |err| {
        switch (err) {
            error.Missing => return .pending,
            else => return error_of(err),
        }
    };

    assert(event.event_type == v4l2.event_client_usage);

    const count = std.mem.readInt(u32, event.payload[0..4], .little);

    return .{ .count = count };
}

pub fn write(loopback: *Loopback, bytes: []const u8) DeviceError!Write {
    assert(loopback.descriptor != null);
    assert(bytes.len == loopback.frame_bytes);

    const written = sys.write(loopback.descriptor.?, bytes) catch |err| {
        switch (err) {
            error.Again => return .dropped,
            else => return error_of(err),
        }
    };

    if (written != bytes.len) {
        log.warn("loopback accepted {d} of {d} bytes", .{ written, bytes.len });

        return error.RequestFailed;
    }

    return .written;
}

pub fn poll_descriptor(loopback: *const Loopback) ?sys.Descriptor {
    if (!loopback.watching) return null;

    assert(loopback.descriptor != null);

    return loopback.descriptor;
}

fn parameters_set(descriptor: sys.Descriptor, mode: *const Mode) DeviceError!void {
    assert(descriptor >= 0);
    assert(mode.interval.denominator > 0);

    var parameters = std.mem.zeroes(v4l2.StreamParameters);

    parameters.buffer_type = v4l2.buffer_type_output;
    parameters.parameters.output.time_per_frame.numerator = mode.interval.numerator;
    parameters.parameters.output.time_per_frame.denominator = mode.interval.denominator;

    sys.device_control(descriptor, v4l2.request_parameters_set, &parameters) catch |err| {
        switch (err) {
            error.Invalid => log.warn("loopback ignores frame interval requests", .{}),
            else => return error_of(err),
        }
    };
}

fn error_of(err: sys.Error) DeviceError {
    return sys.device_error_of(err);
}
