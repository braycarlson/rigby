const std = @import("std");

const interface = @import("interface.zig");

const assert = std.debug.assert;

const Consumers = interface.Consumers;
const DeviceError = interface.DeviceError;
const Devices = interface.Devices;
const Frame = interface.Frame;
const Interval = interface.Interval;
const Mode = interface.Mode;
const Modes = interface.Modes;
const Path = interface.Path;
const PlatformError = interface.PlatformError;
const Ready = interface.Ready;
const Requests = interface.Requests;
const Take = interface.Take;
const Write = interface.Write;

calls: [call_count]u32,
camera_opened: bool,
camera_streaming: bool,
consumer_event_ready: bool,
consumer_script: [script_count_max]u32,
consumer_script_count: u32,
consumer_script_next: u32,
camera: Camera,
fault: Fault,
frame_skipped: u32,
frames_per_session: u32,
frames_remaining: u32,
inventory: Inventory,
loopback_configured: bool,
loopback_full_period: u32,
loopback_opened: bool,
loopback_watching: bool,
outstanding: [interface.buffer_count]bool,
requests: Requests,
sequence: u32,
still: Span,
storage: [interface.buffer_count][frame_bytes]u8,
write_attempts: u32,
written: [frame_bytes]u8,
written_count: u32,

const Fake = @This();

pub const Call = enum(u8) {
    camera_close = 0,
    camera_give = 1,
    camera_modes = 2,
    camera_open = 3,
    camera_start = 4,
    camera_stop = 5,
    camera_take = 6,
    deinit = 7,
    devices_discover = 8,
    init = 9,
    loopback_close = 10,
    loopback_configure = 11,
    loopback_consumers = 12,
    loopback_open = 13,
    loopback_watch = 14,
    loopback_write = 15,
    wait = 16,
    control_signal = 17,
    control_take = 18,
    memory_remove = 19,
};

pub const Fault = struct {
    armed: ?Call,
    skips: u32,

    pub fn arm(fault: *Fault, call: Call, skips: u32) void {
        assert(skips <= fault_skips_max);

        fault.armed = call;
        fault.skips = skips;

        assert(fault.armed.? == call);
    }

    pub fn should_fail(fault: *Fault, call: Call) bool {
        const armed = fault.armed orelse return false;

        if (armed != call) return false;

        if (fault.skips > 0) {
            fault.skips -= 1;

            return false;
        }

        fault.armed = null;

        assert(fault.armed == null);

        return true;
    }
};

pub const Entry = struct {
    capture: bool,
    kind: interface.Kind,
    name: []const u8,
    path: []const u8,
};

pub const Pattern = struct {
    offset: u32,
    sequence: u32,
};

pub const Span = struct {
    count: u32,
    first: u32,
};

pub const Inventory = enum {
    camera_missing,
    complete,
    loopback_missing,
};

pub const Camera = enum {
    compressed,
    packed_only,
    planar,
};

pub const Options = struct {
    camera: Camera = .packed_only,
    consumers: []const u32 = &.{},
    fault: ?Call = null,
    fault_skips: u32 = 0,
    frame_skipped: u32 = 0,
    frames_per_session: u32 = 4,
    inventory: Inventory = .complete,
    loopback_full_period: u32 = 0,
    still: Span = .{ .count = 0, .first = 0 },
};

pub const call_count: u32 = @typeInfo(Call).@"enum".field_names.len;
pub const camera_path = "/dev/video0";
pub const fault_skips_max: u32 = 1024;
pub const frame_bytes: u32 = frame_width * frame_height * interface.packed_bytes_per_pixel;
pub const frame_height: u32 = 48;
pub const frame_width: u32 = 64;
pub const interval: Interval = .{ .numerator = 1, .denominator = 30 };
pub const loopback_path = "/dev/video10";
pub const planar_bytes: u32 = luma_bytes + @divExact(luma_bytes, 2);
pub const script_count_max: u32 = 64;

pub const modes_scripted = [_]Mode{
    .{ .format = .mjpeg, .height = 96, .interval = interval, .width = 128 },
    .{ .format = .yuyv, .height = frame_height, .interval = interval, .width = frame_width },
    .{ .format = .yuyv, .height = 24, .interval = interval, .width = 32 },
};

pub const modes_compressed = [_]Mode{
    .{ .format = .mjpeg, .height = frame_height, .interval = interval, .width = frame_width },
};

pub const modes_planar = [_]Mode{
    .{ .format = .nv12, .height = frame_height, .interval = interval, .width = frame_width },
};

pub const compressed_frame = @embedFile("../jpeg/fixtures/testsrc_422_64x48.jpg");
pub const still_pair = [4]u8{ 40, 128, 40, 128 };
const comment_header = [4]u8{ 0xFF, 0xFE, 0x00, 0x06 };
const comment_bytes: u32 = comment_header.len + @sizeOf(u32);
const compressed_length: u32 = compressed_frame.len + comment_bytes;
const luma_bytes: u32 = frame_width * frame_height;
const start_of_image = [2]u8{ 0xFF, 0xD8 };
const still_tag: u32 = std.math.maxInt(u32);

comptime {
    assert(call_count == 20);
    assert(frame_bytes % 4 == 0);
    assert(modes_scripted.len <= interface.mode_count_max);
    assert(planar_bytes <= frame_bytes);
    assert(compressed_length <= frame_bytes);
    assert(std.mem.eql(u8, compressed_frame[0..start_of_image.len], &start_of_image));
    assert(std.mem.readInt(u16, comment_header[2..4], .big) == comment_bytes - 2);

    interface.assert_backend(Fake);
}

pub fn init(fake: *Fake, options: *const Options) PlatformError!void {
    assert(options.consumers.len <= script_count_max);
    assert(options.loopback_full_period != 1);
    assert(options.fault_skips <= fault_skips_max);

    if (options.still.count > 0) {
        assert(options.still.first + options.still.count <= options.frames_per_session);
    }

    fake.calls = @splat(0);
    fake.camera = options.camera;
    fake.camera_opened = false;
    fake.camera_streaming = false;
    fake.consumer_event_ready = false;
    fake.consumer_script_count = @intCast(options.consumers.len);
    fake.consumer_script_next = 0;
    fake.fault = .{ .armed = options.fault, .skips = options.fault_skips };
    fake.frame_skipped = options.frame_skipped;
    fake.frames_per_session = options.frames_per_session;
    fake.frames_remaining = 0;
    fake.inventory = options.inventory;
    fake.loopback_configured = false;
    fake.loopback_full_period = options.loopback_full_period;
    fake.loopback_opened = false;
    fake.loopback_watching = false;
    fake.outstanding = @splat(false);
    fake.requests = .none;
    fake.sequence = 0;
    fake.still = options.still;
    fake.write_attempts = 0;
    fake.written_count = 0;

    @memcpy(fake.consumer_script[0..options.consumers.len], options.consumers);
    fake.record(.init);

    if (fake.fault.should_fail(.init)) return error.ControlUnavailable;
}

pub fn deinit(fake: *Fake) void {
    assert(!fake.camera_opened);
    assert(!fake.loopback_opened);
    assert(fake.calls[@backingInt(Call.init)] == 1);

    fake.record(.deinit);
}

pub fn devices_discover(fake: *Fake, devices: *Devices) void {
    assert(devices.count == 0);

    fake.record(.devices_discover);

    if (fake.inventory != .camera_missing) {
        const camera: Entry = .{
            .capture = true,
            .kind = .camera,
            .name = "Fake Camera",
            .path = camera_path,
        };

        device_add(devices, &camera);
    }

    if (fake.inventory != .loopback_missing) {
        const loopback: Entry = .{
            .capture = false,
            .kind = .loopback,
            .name = "Fake Loopback",
            .path = loopback_path,
        };

        device_add(devices, &loopback);
    }

    assert(devices.count <= 2);
}

pub fn camera_open(fake: *Fake, path: *const Path) DeviceError!void {
    assert(!fake.camera_opened);
    assert(std.mem.eql(u8, path.slice(), camera_path));

    fake.record(.camera_open);

    if (fake.fault.should_fail(.camera_open)) return error.DeviceUnavailable;

    fake.camera_opened = true;
}

pub fn camera_close(fake: *Fake) void {
    assert(fake.camera_opened);

    fake.record(.camera_close);

    if (fake.camera_streaming) fake.camera_stop();

    fake.camera_opened = false;
}

pub fn camera_modes(fake: *Fake, modes: *Modes) DeviceError!void {
    assert(fake.camera_opened);
    assert(modes.count == 0);

    fake.record(.camera_modes);

    if (fake.fault.should_fail(.camera_modes)) return error.RequestFailed;

    switch (fake.camera) {
        .compressed => modes.push_slice_assume_capacity(&modes_compressed),
        .packed_only => modes.push_slice_assume_capacity(&modes_scripted),
        .planar => modes.push_slice_assume_capacity(&modes_planar),
    }
}

pub fn camera_start(fake: *Fake, mode: *const Mode) DeviceError!void {
    assert(fake.camera_opened);
    assert(!fake.camera_streaming);

    switch (fake.camera) {
        .compressed => assert(mode.format == .mjpeg),
        .packed_only => assert(mode.format == .yuyv),
        .planar => assert(mode.format == .nv12),
    }

    fake.record(.camera_start);

    if (fake.fault.should_fail(.camera_start)) return error.DeviceBusy;

    fake.camera_streaming = true;
    fake.frames_remaining = fake.frames_per_session;
}

pub fn camera_stop(fake: *Fake) void {
    assert(fake.camera_streaming);
    assert(fake.outstanding_count() == 0);

    fake.record(.camera_stop);
    fake.camera_streaming = false;
    fake.frames_remaining = 0;
}

pub fn camera_take(fake: *Fake) DeviceError!Take {
    assert(fake.camera_streaming);

    fake.record(.camera_take);

    if (fake.fault.should_fail(.camera_take)) return error.DeviceLost;
    if (fake.frames_remaining == 0) return .pending;

    const index = std.mem.findScalar(bool, &fake.outstanding, false) orelse return .pending;
    const sequence = fake.sequence;
    const storage = &fake.storage[index];
    const still = fake.still_showing();

    const length = switch (fake.camera) {
        .compressed => fake.compressed_write(index, if (still) still_tag else sequence),
        .packed_only => fake.packed_write(index, still),
        .planar => fake.planar_write(index, still),
    };

    fake.outstanding[index] = true;
    fake.frames_remaining -= 1;
    fake.sequence += 1;

    return .{
        .frame = .{
            .bytes = storage[0..length],
            .index = @intCast(index),
            .sequence = sequence,
            .skipped = fake.frame_skipped,
        },
    };
}

pub fn camera_give(fake: *Fake, frame: *const Frame) DeviceError!void {
    assert(fake.camera_streaming);
    assert(fake.outstanding[frame.index]);

    fake.record(.camera_give);

    if (fake.fault.should_fail(.camera_give)) return error.DeviceLost;

    fake.outstanding[frame.index] = false;
}

pub fn loopback_open(fake: *Fake, path: *const Path) DeviceError!void {
    assert(!fake.loopback_opened);
    assert(std.mem.eql(u8, path.slice(), loopback_path));

    fake.record(.loopback_open);

    if (fake.fault.should_fail(.loopback_open)) return error.DeviceUnavailable;

    fake.loopback_opened = true;
}

pub fn loopback_close(fake: *Fake) void {
    assert(fake.loopback_opened);

    fake.record(.loopback_close);
    fake.loopback_configured = false;
    fake.loopback_opened = false;
    fake.loopback_watching = false;
}

pub fn loopback_configure(fake: *Fake, mode: *const Mode) DeviceError!void {
    assert(fake.loopback_opened);
    assert(mode.format == .yuyv);

    fake.record(.loopback_configure);

    if (fake.fault.should_fail(.loopback_configure)) return error.FormatRejected;

    fake.loopback_configured = true;
}

pub fn loopback_watch(fake: *Fake) DeviceError!void {
    assert(fake.loopback_configured);
    assert(!fake.loopback_watching);

    fake.record(.loopback_watch);

    if (fake.fault.should_fail(.loopback_watch)) return error.RequestFailed;

    fake.loopback_watching = true;
}

pub fn loopback_consumers(fake: *Fake) DeviceError!Consumers {
    assert(fake.loopback_watching);
    assert(fake.consumer_script_next <= fake.consumer_script_count);

    fake.record(.loopback_consumers);

    if (fake.fault.should_fail(.loopback_consumers)) return error.DeviceLost;
    if (!fake.consumer_event_ready) return .pending;

    assert(fake.consumer_script_next < fake.consumer_script_count);

    const count = fake.consumer_script[fake.consumer_script_next];

    fake.consumer_event_ready = false;
    fake.consumer_script_next += 1;

    return .{ .count = count };
}

pub fn loopback_write(fake: *Fake, bytes: []const u8) DeviceError!Write {
    assert(fake.loopback_configured);
    assert(bytes.len == frame_bytes);

    fake.record(.loopback_write);

    if (fake.fault.should_fail(.loopback_write)) return error.DeviceLost;

    fake.write_attempts += 1;

    const period = fake.loopback_full_period;

    if (period > 0) {
        if (fake.write_attempts % period == 0) return .dropped;
    }

    @memcpy(&fake.written, bytes);
    fake.written_count += 1;

    return .written;
}

pub fn wait(fake: *Fake) PlatformError!Ready {
    assert(!fake.consumer_event_ready);
    assert(fake.consumer_script_next <= fake.consumer_script_count);

    fake.record(.wait);

    if (fake.fault.should_fail(.wait)) return error.WaitFailed;

    const control_ready: Ready = .{ .consumers = false, .control = true, .frame = false };

    if (!fake.requests.empty()) return control_ready;

    const frame_ready: Ready = .{ .consumers = false, .control = false, .frame = true };

    if (fake.camera_streaming) {
        if (fake.frames_remaining > 0) return frame_ready;
    }

    if (fake.consumer_script_next < fake.consumer_script_count) {
        fake.consumer_event_ready = true;

        return .{ .consumers = true, .control = false, .frame = false };
    }

    fake.requests.stop = true;

    return control_ready;
}

pub fn control_signal(fake: *Fake, requests: Requests) void {
    assert(!requests.empty());
    assert(fake.requests.padding == 0);

    fake.record(.control_signal);
    fake.requests = @bitCast(@as(u8, @bitCast(fake.requests)) | @as(u8, @bitCast(requests)));
}

pub fn memory_remove(fake: *Fake, bytes: []align(interface.page_bytes) u8) void {
    assert(bytes.len > 0);
    assert(fake.calls[@backingInt(Call.init)] == 1);

    fake.record(.memory_remove);
    @memset(bytes, 0);
}

pub fn control_take(fake: *Fake) Requests {
    assert(fake.requests.padding == 0);
    assert(fake.calls[@backingInt(Call.init)] == 1);

    fake.record(.control_take);

    const result = fake.requests;

    fake.requests = .none;

    return result;
}

pub fn called(fake: *const Fake, call: Call) u32 {
    assert(fake.calls[@backingInt(Call.init)] == 1);

    return fake.calls[@backingInt(call)];
}

pub fn outstanding_count(fake: *const Fake) u32 {
    var count: u32 = 0;

    for (fake.outstanding) |taken| count += @intFromBool(taken);

    assert(count <= interface.buffer_count);

    return count;
}

pub fn pattern_byte(pattern: Pattern) u8 {
    assert(pattern.offset < frame_bytes);

    const result: u8 = @truncate(pattern.sequence *% 31 +% pattern.offset);
    const sequence_byte: u8 = @truncate(pattern.sequence *% 31);
    const offset_byte: u8 = @truncate(pattern.offset);

    assert(result == sequence_byte +% offset_byte);

    return result;
}

fn still_showing(fake: *const Fake) bool {
    assert(fake.frames_remaining > 0);
    assert(fake.frames_remaining <= fake.frames_per_session);

    const shown = fake.frames_per_session - fake.frames_remaining;

    if (shown < fake.still.first) return false;

    return shown - fake.still.first < fake.still.count;
}

fn compressed_write(fake: *Fake, index: usize, tag: u32) u32 {
    assert(index < interface.buffer_count);

    if (tag != still_tag) assert(tag == fake.sequence);

    const storage = &fake.storage[index];
    const header_end = start_of_image.len + comment_header.len;
    const comment_end = start_of_image.len + comment_bytes;

    storage[0..start_of_image.len].* = start_of_image;
    storage[start_of_image.len..header_end].* = comment_header;
    std.mem.writeInt(u32, storage[header_end..comment_end], tag, .little);
    @memcpy(storage[comment_end..compressed_length], compressed_frame[start_of_image.len..]);

    return compressed_length;
}

fn packed_write(fake: *Fake, index: usize, still: bool) u32 {
    assert(index < interface.buffer_count);
    assert(fake.sequence < still_tag);

    const storage = &fake.storage[index];

    if (still) {
        @memset(std.mem.bytesAsSlice([4]u8, storage), still_pair);

        return frame_bytes;
    }

    for (storage, 0..) |*byte, offset| {
        byte.* = pattern_byte(.{ .offset = @intCast(offset), .sequence = fake.sequence });
    }

    return frame_bytes;
}

fn planar_write(fake: *Fake, index: usize, still: bool) u32 {
    assert(index < interface.buffer_count);
    assert(fake.sequence < still_tag);

    const storage = fake.storage[index][0..planar_bytes];

    if (still) {
        @memset(storage[0..luma_bytes], still_pair[0]);
        @memset(storage[luma_bytes..], still_pair[1]);

        return planar_bytes;
    }

    for (storage, 0..) |*byte, offset| {
        byte.* = pattern_byte(.{ .offset = @intCast(offset), .sequence = fake.sequence });
    }

    return planar_bytes;
}

fn record(fake: *Fake, call: Call) void {
    const index = @backingInt(call);

    assert(index < call_count);

    fake.calls[index] += 1;
}

fn device_add(devices: *Devices, entry: *const Entry) void {
    assert(!devices.full());
    assert(entry.path.len > 0);
    assert(entry.name.len > 0);

    const device = devices.push_slot_assume_capacity();

    device.capture = entry.capture;
    device.kind = entry.kind;
    device.name = .empty;
    device.path = .empty;

    device.name.set(entry.name) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    device.path.set(entry.path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };
}
