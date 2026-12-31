const std = @import("std");

const interface = @import("../interface.zig");
const sys = @import("sys.zig");
const v4l2 = @import("v4l2.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.camera);

const DeviceError = interface.DeviceError;
const Frame = interface.Frame;
const Mode = interface.Mode;
const Modes = interface.Modes;
const Path = interface.Path;
const Take = interface.Take;

buffers: [interface.buffer_count_max]sys.Mapped,
buffers_mapped: u32,
descriptor: ?sys.Descriptor,
streaming: bool,

const Dequeue = union(enum) {
    buffer: v4l2.Buffer,
    empty,
};

const Camera = @This();
pub const format_count_max: u32 = 32;
pub const interval_count_max: u32 = 16;
pub const size_count_max: u32 = 64;

comptime {
    assert(format_count_max > 0);
    assert(interval_count_max > 0);
    assert(size_count_max > 0);
}

pub fn init(camera: *Camera) void {
    camera.buffers_mapped = 0;
    camera.descriptor = null;
    camera.streaming = false;

    assert(camera.descriptor == null);
    assert(!camera.streaming);
}

pub fn open(camera: *Camera, path: *const Path) DeviceError!void {
    assert(camera.descriptor == null);
    assert(!camera.streaming);

    var terminated: sys.PathTerminated = undefined;
    const path_terminated = sys.path_terminate(&terminated, path);
    const descriptor = sys.open(path_terminated, .read_write) catch |err| return error_of(err);
    errdefer sys.close(descriptor);

    var capability: v4l2.Capability = undefined;
    const request = v4l2.request_capability_query;

    sys.device_control(descriptor, request, &capability) catch |err| return error_of(err);

    const capabilities = v4l2.device_capabilities_of(&capability);

    if (capabilities & v4l2.capability_capture == 0) return error.DeviceUnavailable;
    if (capabilities & v4l2.capability_streaming == 0) return error.DeviceUnavailable;

    camera.descriptor = descriptor;

    assert(camera.descriptor != null);
}

pub fn close(camera: *Camera) void {
    assert(camera.descriptor != null);

    if (camera.streaming) camera.stop();

    sys.close(camera.descriptor.?);
    camera.descriptor = null;

    assert(!camera.streaming);
}

pub fn modes(camera: *Camera, list: *Modes) DeviceError!void {
    assert(camera.descriptor != null);
    assert(list.count == 0);

    const descriptor = camera.descriptor.?;
    var index: u32 = 0;

    while (index < format_count_max) : (index += 1) {
        var description = std.mem.zeroes(v4l2.FormatDescription);

        description.index = index;
        description.buffer_type = v4l2.buffer_type_capture;

        sys.device_control(descriptor, v4l2.request_format_enumerate, &description) catch |err| {
            switch (err) {
                error.Invalid => break,
                else => return sys.device_error_of(err),
            }
        };

        try sizes_enumerate(descriptor, description.pixel_format, list);
    }

    assert(list.count <= interface.mode_count_max);
}

fn sizes_enumerate(
    descriptor: sys.Descriptor,
    pixel_format: u32,
    list: *Modes,
) DeviceError!void {
    assert(descriptor >= 0);
    assert(pixel_format != 0);

    var index: u32 = 0;

    while (index < size_count_max) : (index += 1) {
        var size = std.mem.zeroes(v4l2.FrameSizeEnumeration);

        size.index = index;
        size.pixel_format = pixel_format;

        sys.device_control(descriptor, v4l2.request_frame_sizes_enumerate, &size) catch |err| {
            switch (err) {
                error.Invalid => break,
                else => return sys.device_error_of(err),
            }
        };

        if (size.size_type != v4l2.size_discrete) break;

        try intervals_enumerate(descriptor, pixel_format, &size.size.discrete, list);
    }
}

fn intervals_enumerate(
    descriptor: sys.Descriptor,
    pixel_format: u32,
    size: *const v4l2.FrameSizeDiscrete,
    list: *Modes,
) DeviceError!void {
    assert(descriptor >= 0);
    assert(pixel_format != 0);

    var index: u32 = 0;

    while (index < interval_count_max) : (index += 1) {
        var interval = std.mem.zeroes(v4l2.FrameIntervalEnumeration);

        interval.index = index;
        interval.pixel_format = pixel_format;
        interval.width = size.width;
        interval.height = size.height;

        const request = v4l2.request_frame_intervals_enumerate;

        sys.device_control(descriptor, request, &interval) catch |err| {
            switch (err) {
                error.Invalid => break,
                else => return sys.device_error_of(err),
            }
        };

        if (interval.interval_type != v4l2.interval_discrete) break;
        if (list.full()) return;

        const mode: Mode = .{
            .format = @fromBackingInt(pixel_format),
            .height = size.height,
            .interval = .{
                .numerator = interval.interval.discrete.numerator,
                .denominator = interval.interval.discrete.denominator,
            },
            .width = size.width,
        };

        if (mode_valid(&mode)) list.push_slot_assume_capacity().* = mode;
    }
}

fn mode_valid(mode: *const Mode) bool {
    assert(@backingInt(mode.format) != 0);
    assert(interface.frame_width_max > 0);

    if (mode.width == 0) return false;
    if (mode.width > interface.frame_width_max) return false;
    if (mode.height == 0) return false;
    if (mode.height > interface.frame_height_max) return false;
    if (mode.interval.numerator == 0) return false;
    if (mode.interval.denominator == 0) return false;

    return true;
}

pub fn start(camera: *Camera, mode: *const Mode) DeviceError!void {
    assert(camera.descriptor != null);
    assert(!camera.streaming);
    assert(camera.buffers_mapped == 0);

    const descriptor = camera.descriptor.?;

    try format_set(descriptor, mode);
    try parameters_set(descriptor, mode);
    try camera.buffers_map(descriptor);
    errdefer camera.buffers_unmap(descriptor);

    try camera.buffers_queue(descriptor);
    try stream_switch(descriptor, v4l2.request_stream_on);

    camera.streaming = true;

    assert(camera.buffers_mapped >= 2);
}

pub fn stop(camera: *Camera) void {
    assert(camera.descriptor != null);
    assert(camera.streaming);

    const descriptor = camera.descriptor.?;

    stream_switch(descriptor, v4l2.request_stream_off) catch |err| {
        log.warn("camera stream off failed: {t}", .{err});
    };

    camera.buffers_unmap(descriptor);
    camera.streaming = false;

    assert(camera.buffers_mapped == 0);
}

pub fn take(camera: *Camera) DeviceError!Take {
    assert(camera.descriptor != null);
    assert(camera.streaming);

    var latest = switch (try camera.dequeue()) {
        .buffer => |buffer| buffer,
        .empty => return .pending,
    };

    var skipped: u32 = 0;

    while (skipped < camera.buffers_mapped) : (skipped += 1) {
        const newer = switch (try camera.dequeue()) {
            .buffer => |buffer| buffer,
            .empty => break,
        };

        try buffer_queue(camera.descriptor.?, latest.index);

        latest = newer;
    }

    assert(skipped < camera.buffers_mapped);

    const mapped = camera.buffers[latest.index];

    assert(latest.used_bytes <= mapped.len);

    return .{
        .frame = .{
            .bytes = mapped[0..latest.used_bytes],
            .index = latest.index,
            .sequence = latest.sequence,
            .skipped = skipped,
        },
    };
}

fn dequeue(camera: *Camera) DeviceError!Dequeue {
    assert(camera.descriptor != null);
    assert(camera.streaming);

    var buffer = std.mem.zeroes(v4l2.Buffer);

    buffer.buffer_type = v4l2.buffer_type_capture;
    buffer.memory = v4l2.memory_map;

    sys.device_control(camera.descriptor.?, v4l2.request_buffer_dequeue, &buffer) catch |err| {
        switch (err) {
            error.Again => return .empty,
            else => return sys.device_error_of(err),
        }
    };

    if (buffer.index >= camera.buffers_mapped) return error.RequestFailed;

    return .{ .buffer = buffer };
}

pub fn give(camera: *Camera, frame: *const Frame) DeviceError!void {
    assert(camera.descriptor != null);
    assert(camera.streaming);
    assert(frame.index < camera.buffers_mapped);

    try buffer_queue(camera.descriptor.?, frame.index);
}

pub fn poll_descriptor(camera: *const Camera) ?sys.Descriptor {
    if (!camera.streaming) return null;

    assert(camera.descriptor != null);

    return camera.descriptor;
}

fn format_set(descriptor: sys.Descriptor, mode: *const Mode) DeviceError!void {
    assert(descriptor >= 0);
    assert(mode.width > 0);

    var format = std.mem.zeroes(v4l2.Format);

    format.buffer_type = v4l2.buffer_type_capture;
    format.format.pixel.width = mode.width;
    format.format.pixel.height = mode.height;
    format.format.pixel.pixel_format = @backingInt(mode.format);
    format.format.pixel.field = v4l2.field_none;

    sys.device_control(descriptor, v4l2.request_format_set, &format) catch |err| {
        switch (err) {
            error.Invalid => return error.FormatRejected,
            else => return sys.device_error_of(err),
        }
    };

    const granted = &format.format.pixel;

    if (granted.width != mode.width) return error.FormatRejected;
    if (granted.height != mode.height) return error.FormatRejected;
    if (granted.pixel_format != @backingInt(mode.format)) return error.FormatRejected;
    if (mode.format != .nv12) return;
    if (granted.line_bytes != mode.width) return error.FormatRejected;
}

fn parameters_set(descriptor: sys.Descriptor, mode: *const Mode) DeviceError!void {
    assert(descriptor >= 0);
    assert(mode.interval.denominator > 0);

    var parameters = std.mem.zeroes(v4l2.StreamParameters);

    parameters.buffer_type = v4l2.buffer_type_capture;
    parameters.parameters.capture.time_per_frame.numerator = mode.interval.numerator;
    parameters.parameters.capture.time_per_frame.denominator = mode.interval.denominator;

    sys.device_control(descriptor, v4l2.request_parameters_set, &parameters) catch |err| {
        switch (err) {
            error.Invalid => log.warn("camera ignores frame interval requests", .{}),
            else => return sys.device_error_of(err),
        }
    };
}

fn buffers_map(camera: *Camera, descriptor: sys.Descriptor) DeviceError!void {
    assert(descriptor >= 0);
    assert(camera.buffers_mapped == 0);

    const granted = try buffers_request(descriptor, interface.buffer_count);
    errdefer camera.buffers_unmap(descriptor);

    if (granted < 2) return error.RequestFailed;
    if (granted > interface.buffer_count_max) return error.RequestFailed;

    var index: u32 = 0;

    while (index < granted) : (index += 1) {
        var buffer = std.mem.zeroes(v4l2.Buffer);

        buffer.index = index;
        buffer.buffer_type = v4l2.buffer_type_capture;
        buffer.memory = v4l2.memory_map;

        const request = v4l2.request_buffer_query;

        sys.device_control(descriptor, request, &buffer) catch |err| return error_of(err);

        const mapping: sys.Mapping = .{
            .length = buffer.length,
            .offset = buffer.location.offset,
        };

        const mapped = sys.map_shared(descriptor, mapping) catch |err| return error_of(err);

        camera.buffers[index] = mapped;
        camera.buffers_mapped += 1;
    }

    assert(camera.buffers_mapped == granted);
}

fn buffers_unmap(camera: *Camera, descriptor: sys.Descriptor) void {
    assert(descriptor >= 0);
    assert(camera.buffers_mapped <= interface.buffer_count_max);

    for (camera.buffers[0..camera.buffers_mapped]) |bytes| sys.unmap(bytes);

    camera.buffers_mapped = 0;

    buffers_release(descriptor) catch |err| log.warn("camera buffer release failed: {t}", .{err});

    assert(camera.buffers_mapped == 0);
}

fn buffers_queue(camera: *const Camera, descriptor: sys.Descriptor) DeviceError!void {
    assert(descriptor >= 0);
    assert(camera.buffers_mapped >= 2);

    var index: u32 = 0;

    while (index < camera.buffers_mapped) : (index += 1) {
        try buffer_queue(descriptor, index);
    }
}

fn buffers_request(descriptor: sys.Descriptor, count: u32) DeviceError!u32 {
    assert(descriptor >= 0);
    assert(count <= interface.buffer_count);

    var request = std.mem.zeroes(v4l2.RequestBuffers);

    request.count = count;
    request.buffer_type = v4l2.buffer_type_capture;
    request.memory = v4l2.memory_map;

    const code = v4l2.request_buffers_request;

    sys.device_control(descriptor, code, &request) catch |err| return error_of(err);

    return request.count;
}

fn buffers_release(descriptor: sys.Descriptor) DeviceError!void {
    assert(descriptor >= 0);

    const granted = try buffers_request(descriptor, 0);

    assert(granted == 0);
}

fn buffer_queue(descriptor: sys.Descriptor, index: u32) DeviceError!void {
    assert(descriptor >= 0);
    assert(index < interface.buffer_count_max);

    var buffer = std.mem.zeroes(v4l2.Buffer);

    buffer.index = index;
    buffer.buffer_type = v4l2.buffer_type_capture;
    buffer.memory = v4l2.memory_map;

    const request = v4l2.request_buffer_queue;

    sys.device_control(descriptor, request, &buffer) catch |err| return error_of(err);
}

fn stream_switch(descriptor: sys.Descriptor, request: u32) DeviceError!void {
    assert(descriptor >= 0);
    assert(request == v4l2.request_stream_on or request == v4l2.request_stream_off);

    var buffer_type: i32 = v4l2.buffer_type_capture;

    sys.device_control(descriptor, request, &buffer_type) catch |err| return error_of(err);
}

fn error_of(err: sys.Error) DeviceError {
    return sys.device_error_of(err);
}

const testing = std.testing;

test "a mode outside the frame limits is not valid" {
    const interval: interface.Interval = .{ .numerator = 1, .denominator = 30 };
    const valid: Mode = .{ .format = .yuyv, .height = 480, .interval = interval, .width = 640 };

    try testing.expect(mode_valid(&valid));

    var flat = valid;

    flat.height = 0;

    try testing.expect(!mode_valid(&flat));

    var wide = valid;

    wide.width = interface.frame_width_max + 1;

    try testing.expect(!mode_valid(&wide));

    var stalled = valid;

    stalled.interval.numerator = 0;

    try testing.expect(!mode_valid(&stalled));
}
