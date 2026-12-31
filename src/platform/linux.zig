const std = @import("std");

const Camera = @import("linux/camera.zig");
const discovery = @import("linux/discovery.zig");
const interface = @import("interface.zig");
const Loopback = @import("linux/loopback.zig");
const sys = @import("linux/sys.zig");
const usage = @import("linux/usage.zig");

pub const data_directory_find = @import("linux/paths.zig").data_directory_find;
pub const folder_open = @import("linux/paths.zig").folder_open;
pub const Library = @import("linux/library.zig");
pub const Readiness = @import("linux/readiness.zig");
pub const Shared = @import("linux/shared.zig");
pub const Signals = @import("linux/signals.zig");
pub const Waiter = @import("linux/waiter.zig");
pub const Watch = @import("linux/watch.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.platform);

const Consumers = interface.Consumers;
const DeviceError = interface.DeviceError;
const Devices = interface.Devices;
const Frame = interface.Frame;
const Mode = interface.Mode;
const Modes = interface.Modes;
const Path = interface.Path;
const PlatformError = interface.PlatformError;
const Ready = interface.Ready;
const Requests = interface.Requests;
const Take = interface.Take;
const Write = interface.Write;

camera: Camera,
control_descriptor: sys.Descriptor,
loopback: Loopback,
requests: std.atomic.Value(u8),
wait_timeout_ms: i32,

const Linux = @This();

pub const Options = struct {
    wait_timeout_ms: i32 = wait_timeout_forever,
};

const PollEntries = [poll_entries_max]sys.PollEntry;
const device_directory = "/dev";
const poll_entries_max: u32 = 3;
pub const cuda_library_name = "libcuda.so.1";
pub const model_directories = [_][]const u8{
    "/usr/local/share/rigby/models",
    "/usr/share/rigby/models",
};

pub const program_self = "/proc/self/exe";

pub const service_command: ?[]const []const u8 = &.{
    "systemctl",
    "--user",
    "start",
    "rigby.service",
};

pub const wait_timeout_forever: i32 = -1;

comptime {
    assert(poll_entries_max == 3);
    assert(wait_timeout_forever < 0);

    interface.assert_backend(Linux);
}

pub fn init(linux: *Linux, options: *const Options) PlatformError!void {
    assert(options.wait_timeout_ms >= wait_timeout_forever);

    linux.camera.init();
    linux.loopback.init();
    linux.requests = .init(0);
    linux.wait_timeout_ms = options.wait_timeout_ms;
    linux.control_descriptor = sys.event_descriptor_open() catch return error.ControlUnavailable;

    assert(linux.control_descriptor >= 0);
    assert(linux.camera.descriptor == null);
}

pub fn deinit(linux: *Linux) void {
    assert(linux.camera.descriptor == null);
    assert(linux.loopback.descriptor == null);

    sys.close(linux.control_descriptor);
}

pub fn readable_wait(descriptor: interface.Descriptor, timeout_ms: i32) interface.WaitError!bool {
    assert(descriptor >= 0);
    assert(timeout_ms >= -1);

    var entries = [_]sys.PollEntry{.{ .fd = descriptor, .events = sys.poll_input, .revents = 0 }};

    _ = sys.poll(&entries, timeout_ms) catch return error.WaitFailed;

    const events = sys.poll_input | sys.poll_error | sys.poll_hangup;

    return entries[0].revents & events != 0;
}

pub fn cameras_watch(watch: *Watch) Watch.Error!void {
    assert(device_directory.len > 0);
    assert(device_directory[0] == '/');

    try watch.init(device_directory, .arrivals);
}

pub fn memory_discard(bytes: []align(std.heap.page_size_min) u8) void {
    assert(bytes.len > 0);
    assert(@intFromPtr(bytes.ptr) % std.heap.page_size_min == 0);

    const length: u64 = std.mem.alignForward(u64, bytes.len, std.heap.page_size_min);
    const raw = std.os.linux.madvise(bytes.ptr, @intCast(length), std.os.linux.MADV.DONTNEED);

    assert(std.os.linux.errno(raw) == .SUCCESS);
}

pub fn memory_release(bytes: []align(std.heap.page_size_min) u8) void {
    assert(bytes.len > 0);
    assert(@intFromPtr(bytes.ptr) % std.heap.page_size_min == 0);

    const length: u64 = std.mem.alignForward(u64, bytes.len, std.heap.page_size_min);
    const raw = std.os.linux.madvise(bytes.ptr, @intCast(length), std.os.linux.MADV.REMOVE);

    assert(std.os.linux.errno(raw) == .SUCCESS);
}

pub fn devices_restore() PlatformError!void {}

pub fn log_open(_: *const std.process.Environ.Map) void {}

pub fn process_bound(seconds: u32) PlatformError!void {
    assert(seconds > 0);
    assert(seconds <= sys.alarm_seconds_max);

    sys.signals_clear() catch return error.ControlUnavailable;
    sys.alarm_arm(seconds) catch return error.ControlUnavailable;
}

pub fn process_signals_clear() PlatformError!void {
    assert(program_self.len > 0);
    assert(sys.alarm_seconds_max > 0);

    sys.signals_clear() catch return error.ControlUnavailable;
}

pub const cpu_ticks_per_second = usage.ticks_per_second;

pub fn process_cpu_ticks(process: i32) ?u64 {
    assert(process >= 0);
    assert(usage.ticks_per_second > 0);

    return usage.process_ticks(process);
}

pub fn process_id(process: std.process.Child.Id) i32 {
    assert(process > 0);

    return process;
}

pub fn process_open(process: std.process.Child.Id) PlatformError!interface.Descriptor {
    assert(process > 0);
    assert(program_self.len > 0);

    return sys.process_open(process) catch error.ControlUnavailable;
}

pub fn pipe_open() PlatformError![2]interface.Descriptor {
    assert(program_self.len > 0);
    assert(@sizeOf(interface.Descriptor) == 4);

    return sys.pipe_open() catch error.ControlUnavailable;
}

pub fn program_resolve(
    program: []const u8,
    buffer: *interface.ProgramBuffer,
) PlatformError![]const u8 {
    assert(program.len > 0);
    assert(buffer.len == interface.program_bytes_max);

    return program;
}

pub fn process_stop(descriptor: interface.Descriptor) void {
    assert(descriptor >= 0);
    assert(program_self.len > 0);

    sys.process_stop(descriptor);
}

pub fn descriptor_close(descriptor: interface.Descriptor) void {
    assert(descriptor >= 0);
    assert(program_self.len > 0);

    sys.close(descriptor);
}

pub fn process_name_set(name: [:0]const u8) void {
    assert(name.len > 0);
    assert(name.len < sys.process_name_bytes_max);

    sys.process_name_set(name);
}

pub fn memory_remove(linux: *Linux, bytes: []align(interface.page_bytes) u8) void {
    assert(linux.control_descriptor >= 0);
    assert(bytes.len > 0);

    const raw = std.os.linux.madvise(bytes.ptr, bytes.len, std.os.linux.MADV.REMOVE);

    assert(std.os.linux.errno(raw) == .SUCCESS);
}

pub fn control_signal(linux: *Linux, requests: Requests) void {
    assert(linux.control_descriptor >= 0);
    assert(!requests.empty());

    _ = linux.requests.fetchOr(@bitCast(requests), .acq_rel);

    sys.event_signal(linux.control_descriptor) catch |err| switch (err) {
        error.Again => {},
        else => log.err("the video thread was not woken: {t}", .{err}),
    };
}

pub fn control_take(linux: *Linux) Requests {
    assert(linux.control_descriptor >= 0);

    _ = sys.event_take(linux.control_descriptor) catch |err| switch (err) {
        error.Again => {},
        else => log.err("the video control was not read: {t}", .{err}),
    };

    const result: Requests = @bitCast(linux.requests.swap(0, .acq_rel));

    assert(result.padding == 0);

    return result;
}

pub fn devices_discover(_: *Linux, devices: *Devices) void {
    assert(devices.count == 0);

    discovery.discover(devices);

    assert(devices.count <= interface.device_count_max);
}

pub fn camera_open(linux: *Linux, path: *const Path) DeviceError!void {
    assert(path.count() > 0);
    assert(linux.camera.descriptor == null);

    try linux.camera.open(path);

    assert(linux.camera.descriptor != null);
}

pub fn camera_close(linux: *Linux) void {
    assert(linux.camera.descriptor != null);

    linux.camera.close();

    assert(linux.camera.descriptor == null);
}

pub fn camera_modes(linux: *Linux, modes: *Modes) DeviceError!void {
    assert(modes.count == 0);
    assert(linux.camera.descriptor != null);

    try linux.camera.modes(modes);
}

pub fn camera_start(linux: *Linux, mode: *const Mode) DeviceError!void {
    assert(linux.camera.descriptor != null);
    assert(!linux.camera.streaming);

    try linux.camera.start(mode);

    assert(linux.camera.streaming);
}

pub fn camera_stop(linux: *Linux) void {
    assert(linux.camera.streaming);

    linux.camera.stop();

    assert(!linux.camera.streaming);
}

pub fn camera_take(linux: *Linux) DeviceError!Take {
    assert(linux.camera.streaming);

    return linux.camera.take();
}

pub fn camera_give(linux: *Linux, frame: *const Frame) DeviceError!void {
    assert(linux.camera.streaming);
    assert(frame.index < interface.buffer_count_max);

    try linux.camera.give(frame);
}

pub fn loopback_open(linux: *Linux, path: *const Path) DeviceError!void {
    assert(path.count() > 0);
    assert(linux.loopback.descriptor == null);

    try linux.loopback.open(path);

    assert(linux.loopback.descriptor != null);
}

pub fn loopback_close(linux: *Linux) void {
    assert(linux.loopback.descriptor != null);

    linux.loopback.close();

    assert(linux.loopback.descriptor == null);
}

pub fn loopback_configure(linux: *Linux, mode: *const Mode) DeviceError!void {
    assert(linux.loopback.descriptor != null);
    assert(mode.format == .yuyv);

    try linux.loopback.configure(mode);
}

pub fn loopback_watch(linux: *Linux) DeviceError!void {
    assert(linux.loopback.descriptor != null);
    assert(!linux.loopback.watching);

    try linux.loopback.watch();

    assert(linux.loopback.watching);
}

pub fn loopback_consumers(linux: *Linux) DeviceError!Consumers {
    assert(linux.loopback.watching);

    return linux.loopback.consumers();
}

pub fn loopback_write(linux: *Linux, bytes: []const u8) DeviceError!Write {
    assert(bytes.len > 0);
    assert(bytes.len == linux.loopback.frame_bytes);

    return linux.loopback.write(bytes);
}

pub fn wait(linux: *Linux) PlatformError!Ready {
    assert(linux.control_descriptor >= 0);
    assert(linux.wait_timeout_ms >= -1);

    var entries: PollEntries = undefined;
    var count: u32 = 1;

    entries[0] = .{ .fd = linux.control_descriptor, .events = sys.poll_input, .revents = 0 };

    const loopback = linux.loopback.poll_descriptor();
    const loopback_slot = slot_add(&entries, &count, loopback, sys.poll_priority);
    const camera = linux.camera.poll_descriptor();
    const camera_slot = slot_add(&entries, &count, camera, sys.poll_input);

    _ = sys.poll(entries[0..count], linux.wait_timeout_ms) catch return error.WaitFailed;

    const frame_events = sys.poll_input | sys.poll_error | sys.poll_hangup;

    return .{
        .consumers = slot_ready(entries[0..count], loopback_slot, sys.poll_priority),
        .control = slot_ready(entries[0..count], 0, sys.poll_input),
        .frame = slot_ready(entries[0..count], camera_slot, frame_events),
    };
}

fn slot_add(
    entries: *PollEntries,
    count: *u32,
    descriptor: ?sys.Descriptor,
    events: i16,
) ?u32 {
    assert(count.* > 0);
    assert(events != 0);

    if (descriptor) |open| assert(open >= 0);

    const valid = descriptor orelse return null;

    assert(count.* < poll_entries_max);

    const slot = count.*;

    entries[slot] = .{ .fd = valid, .events = events };
    count.* += 1;

    assert(entries[slot].fd == valid);

    return slot;
}

fn slot_ready(entries: []const sys.PollEntry, slot: ?u32, events: i16) bool {
    assert(entries.len > 0);
    assert(events != 0);

    if (slot) |position| assert(position < poll_entries_max);

    const index = slot orelse return false;

    assert(index < entries.len);
    assert(entries[index].revents & sys.poll_invalid == 0);

    return entries[index].revents & events != 0;
}

const testing = std.testing;

test "a wait with nothing open and a zero timeout reports nothing ready" {
    var linux: Linux = undefined;

    try linux.init(&.{ .wait_timeout_ms = 0 });
    defer linux.deinit();

    const ready = try linux.wait();

    try testing.expect(!ready.consumers);
    try testing.expect(!ready.frame);
    try testing.expect(!ready.control);
}

test "requests signalled from another thread end a wait and are taken once" {
    var linux: Linux = undefined;

    try linux.init(&.{ .wait_timeout_ms = wait_timeout_forever });
    defer linux.deinit();

    const config: std.Thread.SpawnConfig = .{ .allocator = null, .stack_size = 512 * 1024 };

    const thread = try std.Thread.spawn(
        config,
        control_signal,
        .{ &linux, Requests{ .stop = true } },
    );

    const ready = try linux.wait();

    thread.join();
    linux.control_signal(.{ .update = true });

    try testing.expect(ready.control);
    try testing.expect(!ready.frame);

    const requests = linux.control_take();

    try testing.expect(requests.stop);
    try testing.expect(requests.update);
    try testing.expect(!requests.preview);
    try testing.expect(linux.control_take().empty());
}

test "removing shared pages frees them for every mapping of the region" {
    var linux: Linux = undefined;

    try linux.init(&.{ .wait_timeout_ms = 0 });
    defer linux.deinit();

    const page = interface.page_bytes;

    var first: Shared = undefined;

    try first.create("rigby-test", 4 * page);
    defer first.deinit();

    const duplicate = std.os.linux.dup(first.descriptor);

    try testing.expectEqual(std.os.linux.E.SUCCESS, std.os.linux.errno(duplicate));

    var second: Shared = undefined;

    try second.open(@intCast(duplicate), 4 * page);
    defer second.deinit();

    first.memory[page + 7] = 0x5A;

    try testing.expectEqual(@as(u8, 0x5A), second.memory[page + 7]);

    linux.memory_remove(@alignCast(first.memory[page..]));

    try testing.expectEqual(@as(u8, 0), second.memory[page + 7]);
}

test "a descriptor is ready to read once it holds bytes or its writer closes" {
    var descriptors: [2]i32 = undefined;
    var byte: [1]u8 = .{0x5A};
    const created = std.os.linux.pipe2(&descriptors, .{ .CLOEXEC = true });

    try testing.expectEqual(std.os.linux.E.SUCCESS, std.os.linux.errno(created));
    defer _ = std.os.linux.close(descriptors[0]);

    try testing.expect(!try readable_wait(descriptors[0], 0));

    const written = std.os.linux.write(descriptors[1], &byte, 1);

    try testing.expectEqual(@as(usize, 1), written);
    try testing.expect(try readable_wait(descriptors[0], 0));

    const taken = std.os.linux.read(descriptors[0], &byte, 1);

    try testing.expectEqual(@as(usize, 1), taken);
    try testing.expect(!try readable_wait(descriptors[0], 0));

    _ = std.os.linux.close(descriptors[1]);

    try testing.expect(try readable_wait(descriptors[0], 0));
}
