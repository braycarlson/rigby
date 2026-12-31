const std = @import("std");

const camera_channel = @import("camera_channel.zig");
const com = @import("com.zig");
const interface = @import("../interface.zig");
const Library = @import("library.zig");
const media = @import("media.zig");
const MediaLibrary = @import("media_library.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const literal = std.unicode.utf8ToUtf16LeStringLiteral;

const Device = interface.Device;
const DeviceError = interface.DeviceError;
const Devices = interface.Devices;
const GUID = win32.GUID;
const HRESULT = win32.HRESULT;
const Name = interface.Name;
const Path = interface.Path;

const MediaDevices = @This();

capture: Capture,
capture_library: Library,
library: MediaLibrary,
reading: Reading,
reading_library: Library,
virtual: ?Virtual,

pub const Error = error{MediaUnavailable};

const Capture = struct {
    enumerate: *const fn (*media.Attributes, *com.SlotList, *u32) callconv(.winapi) HRESULT,
    source: *const fn (*media.Attributes, *com.Slot) callconv(.winapi) HRESULT,

    pub const symbols = .{
        .enumerate = "MFEnumDeviceSources",
        .source = "MFCreateDeviceSource",
    };
};

const Reading = struct {
    reader: *const fn (
        *media.Source,
        *media.Attributes,
        *com.Slot,
    ) callconv(.winapi) HRESULT,

    pub const symbols = .{ .reader = "MFCreateSourceReaderFromMediaSource" };
};

const Virtual = struct {
    camera: *const fn (
        u32,
        u32,
        u32,
        *const u16,
        *const u16,
        ?*const GUID,
        u32,
        *com.Slot,
    ) callconv(.winapi) HRESULT,

    pub const symbols = .{ .camera = "MFCreateVirtualCamera" };
};

pub const name_own = "rigby";
const access_user: u32 = 0;
const kind_software: u32 = 0;
const lifetime_session: u32 = 0;
const replacement: u21 = 0xFFFD;
const virtual_marker = "vcamdevapi";

comptime {
    assert(access_user == 0);
    assert(lifetime_session == 0);
    assert(name_own.len <= interface.name_bytes_max);
}

pub fn open(devices: *MediaDevices) Error!void {
    const apartment = win32.CoInitializeEx(null, win32.COINIT_MULTITHREADED);

    if (com.failed(apartment)) return error.MediaUnavailable;
    errdefer win32.CoUninitialize();

    devices.library = try MediaLibrary.open();
    errdefer devices.library.close();

    devices.capture_library = Library.open("mf.dll") catch return error.MediaUnavailable;
    errdefer devices.capture_library.close();

    devices.reading_library = Library.open("mfreadwrite.dll") catch {
        return error.MediaUnavailable;
    };

    errdefer devices.reading_library.close();

    devices.capture = devices.capture_library.table(Capture) orelse {
        return error.MediaUnavailable;
    };

    devices.reading = devices.reading_library.table(Reading) orelse {
        return error.MediaUnavailable;
    };

    devices.virtual = devices.library.sensor_library.table(Virtual);
    devices.library.startup() catch return error.MediaUnavailable;

    assert(devices.capture_library.module != devices.reading_library.module);
}

pub fn close(devices: *MediaDevices) void {
    assert(devices.capture_library.module != devices.reading_library.module);

    devices.library.shutdown();
    devices.reading_library.close();
    devices.capture_library.close();
    devices.library.close();
    devices.* = undefined;
    win32.CoUninitialize();
}

pub fn discover(devices: *const MediaDevices, result: *Devices) media.Error!void {
    assert(result.count <= interface.device_count_max);

    const attributes = try devices.library.attributes_create();
    defer com.release(attributes);

    try attributes.set(&.{
        .{ .key = &media.key_source, .value = .{ .class = &media.source_video } },
    });

    var list: com.SlotList = .empty;
    var count: u32 = 0;

    try media.check(devices.capture.enumerate(attributes, &list, &count));
    defer list.free();

    for (list.slice(count)) |*slot| {
        const activation = slot.take(media.Activate) orelse continue;
        defer com.release(activation);

        if (result.full()) continue;

        const device = device_of(.of(activation)) orelse continue;

        result.push_slot_assume_capacity().* = device;
    }

    assert(result.count <= interface.device_count_max);
}

pub fn reader_open(
    devices: *const MediaDevices,
    path: *const Path,
    callback: *media.ReaderCallback,
) DeviceError!*media.Reader {
    assert(path.count() > 0);

    assert(devices.capture_library.module != devices.reading_library.module);

    const source = try devices.source_open(path);
    defer com.release(source);

    const attributes = devices.library.attributes_create() catch return error.RequestFailed;
    defer com.release(attributes);

    const unknown = com.unknown_of(callback);

    attributes.set(&.{
        .{ .key = &media.key_reader_callback, .value = .{ .object = unknown } },
        .{ .key = &media.key_reader_converters_off, .value = .{ .unsigned = 1 } },
        .{ .key = &media.key_reader_latency_low, .value = .{ .unsigned = 1 } },
    }) catch return error.RequestFailed;

    var slot: com.Slot = .empty;
    const status = devices.reading.reader(source, attributes, &slot);

    if (com.failed(status)) {
        _ = source.vtable.shutdown(source);

        return error_of(status);
    }

    return slot.take(media.Reader) orelse error.RequestFailed;
}

pub fn virtual_create(
    devices: *const MediaDevices,
    parameters: *const camera_channel.Parameters,
) DeviceError!*media.VirtualCamera {
    assert(parameters.valid());
    assert(parameters.channel != null);

    const virtual = devices.virtual orelse return error.DeviceUnavailable;
    var slot: com.Slot = .empty;

    const status = virtual.camera(
        kind_software,
        lifetime_session,
        access_user,
        @ptrCast(literal(name_own).ptr),
        @ptrCast(literal("{" ++ camera_channel.class_text ++ "}").ptr),
        null,
        0,
        &slot,
    );

    if (com.failed(status)) return error_of(status);

    const camera = slot.take(media.VirtualCamera) orelse return error.RequestFailed;
    errdefer com.release(camera);

    parameters.store(.of(camera)) catch return error.RequestFailed;

    const started = camera.vtable.start(camera, null);

    if (com.failed(started)) return error_of(started);

    return camera;
}

fn device_of(attributes: *media.Attributes) ?Device {
    comptime assert(interface.name_bytes_max < interface.path_bytes_max);

    var device: Device = .{ .capture = true, .kind = .camera, .name = .empty, .path = .empty };

    if (!path_read(attributes, &device.path)) return null;
    if (!name_read(attributes, &device.name)) return null;

    if (std.mem.startsWith(u8, device.name.slice(), name_own)) {
        if (std.ascii.findIgnoreCase(device.path.slice(), virtual_marker) != null) return null;
    }

    return device;
}

fn name_read(attributes: *media.Attributes, name: *Name) bool {
    assert(name.count() == 0);

    var text = attributes.text_at(&media.key_source_name) orelse return false;
    defer text.free();

    const units = text.slice() orelse return false;

    if (units.len == 0) return false;

    name_fill(name, units);

    assert(name.count() > 0);

    return true;
}

fn name_fill(name: *Name, units: []const u16) void {
    assert(name.count() == 0);
    assert(units.len > 0);

    var iterator = std.unicode.Wtf16LeIterator.init(units);

    for (0..units.len) |_| {
        const unit = iterator.nextCodepoint() orelse break;
        const codepoint = if (std.unicode.utf8ValidCodepoint(unit)) unit else replacement;
        var bytes: [4]u8 = undefined;

        const count = std.unicode.utf8Encode(codepoint, &bytes) catch |err| switch (err) {
            error.CodepointTooLarge, error.Utf8CannotEncodeSurrogateHalf => unreachable,
        };

        name.push(bytes[0..count]) catch |err| switch (err) {
            error.Overflow => break,
        };
    }

    assert(std.unicode.utf8ValidateSlice(name.slice()));
}

fn path_read(attributes: *media.Attributes, path: *Path) bool {
    assert(path.count() == 0);

    var text = attributes.text_at(&media.key_source_link) orelse return false;
    defer text.free();

    const units = text.slice() orelse return false;

    if (units.len == 0) return false;
    if (std.unicode.calcWtf8Len(units) > interface.path_bytes_max) return false;

    var bytes: [interface.path_bytes_max]u8 = undefined;
    const count = std.unicode.wtf16LeToWtf8(&bytes, units);

    path.set(bytes[0..count]) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    assert(path.count() > 0);

    return true;
}

fn source_open(devices: *const MediaDevices, path: *const Path) DeviceError!*media.Source {
    assert(path.count() > 0);
    assert(path.count() <= interface.path_bytes_max);

    const attributes = devices.library.attributes_create() catch return error.RequestFailed;
    defer com.release(attributes);

    attributes.set(&.{
        .{ .key = &media.key_source, .value = .{ .class = &media.source_video } },
    }) catch return error.RequestFailed;

    var link: [interface.path_bytes_max:0]u16 = undefined;
    const length = std.unicode.wtf8ToWtf16Le(&link, path.slice()) catch return error.RequestFailed;

    link[length] = 0;

    const stored = attributes.vtable.text_set(attributes, &media.key_source_link, &link[0]);

    if (com.failed(stored)) return error.RequestFailed;

    var slot: com.Slot = .empty;
    const status = devices.capture.source(attributes, &slot);

    if (com.failed(status)) return error_of(status);

    return slot.take(media.Source) orelse error.RequestFailed;
}

pub fn error_of(status: HRESULT) DeviceError {
    assert(com.failed(status));

    return switch (status) {
        com.error_denied => error.DeviceUnavailable,
        com.code(0x80070002), com.code(0x80070003) => error.DeviceLost,
        com.code(0x8007001F), com.code(0x8007048F) => error.DeviceLost,
        com.code(0x80070020), com.code(0x800700AA) => error.DeviceBusy,
        media.error_format => error.FormatRejected,
        media.error_invalidated, media.error_shutdown => error.DeviceLost,
        media.error_preempted, media.error_streaming => error.DeviceBusy,
        else => error.RequestFailed,
    };
}
