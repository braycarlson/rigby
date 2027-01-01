const std = @import("std");

const Camera = @import("windows/camera.zig");
const com = @import("windows/com.zig");
const components = @import("windows/components.zig");
const EffectStore = @import("windows/effect_store.zig");
const interface = @import("interface.zig");
const Loopback = @import("windows/loopback.zig");
const MediaDevices = @import("windows/media_devices.zig");
const sys = @import("windows/sys.zig");
const usage = @import("windows/usage.zig");
const win32 = @import("windows/win32.zig");

pub const data_directory_find = @import("windows/paths.zig").data_directory_find;
pub const folder_open = @import("windows/paths.zig").folder_open;
pub const Library = @import("windows/library.zig");
pub const log_open = @import("windows/log_file.zig").open;
pub const Readiness = @import("windows/readiness.zig");
pub const Shared = @import("windows/shared.zig");
pub const Signals = @import("windows/signals.zig");
pub const Sound = @import("windows/sound.zig");
pub const Waiter = @import("windows/waiter.zig");
pub const Watch = @import("windows/watch.zig");

const assert = std.debug.assert;
const descriptor_valid = interface.descriptor_valid;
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
media_devices: ?MediaDevices,
requests: std.atomic.Value(u8),
wait_timeout_ms: i32,

const Windows = @This();

pub const Options = struct {
    wait_timeout_ms: i32 = wait_timeout_forever,
};

const bound_seconds_max: u32 = 24 * 60 * 60;
const bound_stack_bytes: u32 = 64 * 1024;
const process_name_bytes_max: u32 = 16;
const wait_entries_max: u32 = 3;
pub const cpu_ticks_per_second = usage.ticks_per_second;
pub const cuda_library_name = "nvcuda.dll";
pub const model_directories = [_][]const u8{};
pub const program_self = "rigby.exe";
pub const service_command: ?[]const []const u8 = null;
pub const wait_timeout_forever: i32 = -1;

comptime {
    assert(bound_seconds_max * std.time.ms_per_s < std.math.maxInt(u32));
    assert(wait_entries_max <= sys.wait_count_max);
    assert(wait_timeout_forever < 0);

    interface.assert_backend(Windows);
}

pub fn init(windows: *Windows, options: *const Options) PlatformError!void {
    assert(options.wait_timeout_ms >= wait_timeout_forever);

    windows.camera.init();
    windows.loopback.init();
    windows.requests = .init(0);
    windows.wait_timeout_ms = options.wait_timeout_ms;

    windows.control_descriptor = sys.event_open(.manual) catch return error.ControlUnavailable;
    windows.media_devices = @as(MediaDevices, undefined);

    windows.media_devices.?.open() catch |err| {
        log.warn("Windows has no camera support: {t}", .{err});

        windows.media_devices = null;
    };

    assert(descriptor_valid(windows.control_descriptor));
    assert(windows.camera.descriptor == null);
}

pub fn deinit(windows: *Windows) void {
    assert(windows.camera.descriptor == null);
    assert(windows.loopback.descriptor == null);

    if (windows.media_devices) |*media_devices| media_devices.close();

    windows.media_devices = null;
    sys.close(windows.control_descriptor);
}

pub fn cameras_watch(watch: *Watch) Watch.Error!void {
    try watch.init_cameras();

    assert(descriptor_valid(watch.descriptor));
}

pub fn descriptor_close(descriptor: interface.Descriptor) void {
    assert(descriptor_valid(descriptor));

    sys.close(descriptor);
}

pub fn memory_discard(bytes: []align(std.heap.page_size_min) u8) void {
    assert(bytes.len > 0);
    assert(@intFromPtr(bytes.ptr) % std.heap.page_size_min == 0);

    const length = std.mem.alignForward(u64, bytes.len, std.heap.page_size_min);
    const status = win32.DiscardVirtualMemory(bytes.ptr, length);

    assert(status == win32.ERROR_SUCCESS);
}

pub fn memory_release(bytes: []align(std.heap.page_size_min) u8) void {
    assert(bytes.len > 0);
    assert(@intFromPtr(bytes.ptr) % std.heap.page_size_min == 0);

    const length = std.mem.alignForward(u64, bytes.len, std.heap.page_size_min);
    const reset = win32.VirtualAlloc(bytes.ptr, length, win32.MEM_RESET, win32.PAGE_READWRITE);

    assert(reset != null);

    _ = win32.VirtualUnlock(bytes.ptr, length);
}

pub fn devices_restore() PlatformError!void {
    comptime assert(win32.COINIT_MULTITHREADED == 0);

    const joined = win32.CoInitializeEx(null, win32.COINIT_MULTITHREADED);

    if (com.failed(joined)) return error.ControlUnavailable;

    defer win32.CoUninitialize();

    var store: EffectStore = undefined;

    store.init() catch return error.ControlUnavailable;
    defer store.deinit();

    store.recover() catch |err| {
        log.warn("a sound device may still be off: {t}", .{err});
    };

    store.clear() catch |err| {
        log.err("a sound device still has rigby's effect: {t}", .{err});

        return error.ControlUnavailable;
    };
}

pub fn pipe_open() PlatformError![2]interface.Descriptor {
    return sys.pipe_open() catch error.ControlUnavailable;
}

pub fn process_bound(seconds: u32) PlatformError!void {
    assert(seconds > 0);
    assert(seconds <= bound_seconds_max);

    const config: std.Thread.SpawnConfig = .{ .stack_size = bound_stack_bytes };

    const thread = std.Thread.spawn(config, bound_run, .{seconds}) catch {
        return error.ControlUnavailable;
    };

    thread.detach();
}

fn bound_run(seconds: u32) void {
    assert(seconds > 0);
    assert(seconds <= bound_seconds_max);

    win32.Sleep(seconds * std.time.ms_per_s);
    process_stop(win32.GetCurrentProcess());
}

pub fn process_cpu_ticks(process: i32) ?u64 {
    assert(process >= 0);

    return usage.process_ticks(process);
}

pub fn process_id(process: std.process.Child.Id) i32 {
    const result = win32.GetProcessId(process);

    assert(result > 0);

    return @intCast(result);
}

pub fn process_name_set(name: [:0]const u8) void {
    assert(name.len > 0);
    assert(name.len < process_name_bytes_max);
}

pub fn process_open(process: std.process.Child.Id) PlatformError!interface.Descriptor {
    assert(descriptor_valid(process));

    return sys.duplicate(process) catch error.ControlUnavailable;
}

pub fn process_signals_clear() PlatformError!void {}

pub fn process_stop(descriptor: interface.Descriptor) void {
    _ = win32.TerminateProcess(descriptor, 1);
}

pub fn program_resolve(
    program: []const u8,
    buffer: *interface.ProgramBuffer,
) PlatformError![]const u8 {
    assert(program.len > 0);
    assert(buffer.len == interface.program_bytes_max);

    if (!std.mem.eql(u8, program, program_self)) return program;

    var wide: sys.PathWide = undefined;
    var length: u32 = sys.path_length_max;
    const process = win32.GetCurrentProcess();

    if (win32.QueryFullProcessImageNameW(process, 0, &wide, &length) == win32.FALSE) {
        return error.ControlUnavailable;
    }

    assert(length > 0);
    assert(length <= sys.path_length_max);

    const path = wide[0..length];

    if (std.unicode.calcWtf8Len(path) > buffer.len) return error.ControlUnavailable;

    const count = std.unicode.wtf16LeToWtf8(buffer, path);

    return buffer[0..count];
}

pub fn readable_wait(descriptor: interface.Descriptor, timeout_ms: i32) interface.WaitError!bool {
    assert(descriptor_valid(descriptor));
    assert(timeout_ms >= -1);

    return sys.pipe_wait(descriptor, timeout_ms) catch error.WaitFailed;
}

pub fn memory_remove(windows: *Windows, bytes: []align(interface.page_bytes) u8) void {
    assert(descriptor_valid(windows.control_descriptor));
    assert(bytes.len > 0);

    memory_release(bytes);
}

pub fn control_signal(windows: *Windows, requests: Requests) void {
    assert(descriptor_valid(windows.control_descriptor));
    assert(!requests.empty());

    _ = windows.requests.fetchOr(@bitCast(requests), .acq_rel);

    sys.event_signal(windows.control_descriptor);
}

pub fn control_take(windows: *Windows) Requests {
    assert(descriptor_valid(windows.control_descriptor));

    _ = sys.event_take(windows.control_descriptor);

    const result: Requests = @bitCast(windows.requests.swap(0, .acq_rel));

    assert(result.padding == 0);

    return result;
}

pub fn devices_discover(windows: *Windows, devices: *Devices) void {
    assert(devices.count == 0);

    const media_devices = if (windows.media_devices) |*media_devices| media_devices else return;

    if (components.installed(.camera)) {
        const loopback = devices.push_slot_assume_capacity();

        loopback.* = .{ .capture = true, .kind = .loopback, .name = .empty, .path = .empty };

        inline for (.{ &loopback.name, &loopback.path }) |text| {
            text.set(MediaDevices.name_own) catch |err| switch (err) {
                error.Overflow => unreachable,
            };
        }
    }

    media_devices.discover(devices) catch |err| {
        log.warn("Windows did not list its cameras: {t}", .{err});
    };

    assert(devices.count <= interface.device_count_max);
}

pub fn camera_open(windows: *Windows, path: *const Path) DeviceError!void {
    assert(path.count() > 0);
    assert(windows.camera.descriptor == null);

    const media_devices = if (windows.media_devices) |*media_devices| media_devices else {
        return error.DeviceUnavailable;
    };

    try windows.camera.open(media_devices, path);

    assert(windows.camera.descriptor != null);
}

pub fn camera_close(windows: *Windows) void {
    assert(windows.camera.descriptor != null);

    windows.camera.close();

    assert(windows.camera.descriptor == null);
}

pub fn camera_modes(windows: *Windows, modes: *Modes) DeviceError!void {
    assert(modes.count == 0);
    assert(windows.camera.descriptor != null);

    windows.camera.modes(modes);
}

pub fn camera_start(windows: *Windows, mode: *const Mode) DeviceError!void {
    assert(windows.camera.descriptor != null);
    assert(!windows.camera.streaming);

    try windows.camera.start(mode);

    assert(windows.camera.streaming);
}

pub fn camera_stop(windows: *Windows) void {
    assert(windows.camera.streaming);

    windows.camera.stop();

    assert(!windows.camera.streaming);
}

pub fn camera_take(windows: *Windows) DeviceError!Take {
    assert(windows.camera.streaming);

    return windows.camera.take();
}

pub fn camera_give(windows: *Windows, frame: *const Frame) DeviceError!void {
    assert(windows.camera.streaming);
    assert(frame.index < interface.buffer_count_max);

    try windows.camera.give(frame);
}

pub fn loopback_open(windows: *Windows, path: *const Path) DeviceError!void {
    assert(path.count() > 0);
    assert(windows.loopback.descriptor == null);

    const media_devices = if (windows.media_devices) |*media_devices| media_devices else {
        return error.DeviceUnavailable;
    };

    try windows.loopback.open(media_devices, path);

    assert(windows.loopback.descriptor != null);
}

pub fn loopback_close(windows: *Windows) void {
    assert(windows.loopback.descriptor != null);

    windows.loopback.close();

    assert(windows.loopback.descriptor == null);
}

pub fn loopback_configure(windows: *Windows, mode: *const Mode) DeviceError!void {
    assert(windows.loopback.descriptor != null);
    assert(mode.format == .yuyv);

    try windows.loopback.configure(mode);
}

pub fn loopback_watch(windows: *Windows) DeviceError!void {
    assert(windows.loopback.descriptor != null);
    assert(!windows.loopback.watching);

    try windows.loopback.watch();

    assert(windows.loopback.watching);
}

pub fn loopback_consumers(windows: *Windows) DeviceError!Consumers {
    assert(windows.loopback.watching);

    return windows.loopback.consumers();
}

pub fn loopback_write(windows: *Windows, bytes: []const u8) DeviceError!Write {
    assert(bytes.len > 0);
    assert(bytes.len == windows.loopback.frame_bytes);

    return windows.loopback.write(bytes);
}

pub fn wait(windows: *Windows) PlatformError!Ready {
    assert(descriptor_valid(windows.control_descriptor));
    assert(windows.wait_timeout_ms >= wait_timeout_forever);

    const frame = windows.camera.poll_descriptor();
    const state = windows.loopback.poll_descriptor();
    var entries: [wait_entries_max]sys.Descriptor = undefined;
    var count: u32 = 1;

    entries[0] = windows.control_descriptor;

    for ([_]?sys.Descriptor{ frame, state }) |entry| {
        entries[count] = entry orelse continue;
        count += 1;
    }

    assert(count <= wait_entries_max);

    sys.wait(entries[0..count], windows.wait_timeout_ms) catch return error.WaitFailed;

    return .{
        .consumers = if (state) |descriptor| sys.ready(descriptor) else false,
        .control = sys.ready(windows.control_descriptor),
        .frame = if (frame) |descriptor| sys.ready(descriptor) else false,
    };
}
