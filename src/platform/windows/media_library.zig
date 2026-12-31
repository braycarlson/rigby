const std = @import("std");

const com = @import("com.zig");
const Library = @import("library.zig");
const media = @import("media.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;

const GUID = win32.GUID;
const HRESULT = win32.HRESULT;

const MediaLibrary = @This();

base: Base,
base_library: Library,
sensor: Sensor,
sensor_library: Library,

pub const Error = error{MediaUnavailable};

const Base = struct {
    attributes: *const fn (*com.Slot, u32) callconv(.winapi) HRESULT,
    buffer: *const fn (u32, *com.Slot) callconv(.winapi) HRESULT,
    descriptor: *const fn (
        u32,
        *const *media.StreamDescriptor,
        *com.Slot,
    ) callconv(.winapi) HRESULT,
    format: *const fn (*com.Slot) callconv(.winapi) HRESULT,
    queue: *const fn (*com.Slot) callconv(.winapi) HRESULT,
    sample: *const fn (*com.Slot) callconv(.winapi) HRESULT,
    shutdown: *const fn () callconv(.winapi) HRESULT,
    startup: *const fn (u32, u32) callconv(.winapi) HRESULT,
    stream: *const fn (u32, u32, *const *media.Format, *com.Slot) callconv(.winapi) HRESULT,
    time: *const fn () callconv(.winapi) i64,

    pub const symbols = .{
        .attributes = "MFCreateAttributes",
        .buffer = "MFCreateMemoryBuffer",
        .descriptor = "MFCreatePresentationDescriptor",
        .format = "MFCreateMediaType",
        .queue = "MFCreateEventQueue",
        .sample = "MFCreateSample",
        .shutdown = "MFShutdown",
        .startup = "MFStartup",
        .stream = "MFCreateStreamDescriptor",
        .time = "MFGetSystemTime",
    };
};

const Sensor = struct {
    profile: *const fn (
        *const GUID,
        u32,
        ?*const u16,
        *com.Slot,
    ) callconv(.winapi) HRESULT,
    profiles: *const fn (*com.Slot) callconv(.winapi) HRESULT,

    pub const symbols = .{
        .profile = "MFCreateSensorProfile",
        .profiles = "MFCreateSensorProfileCollection",
    };
};

const attributes_capacity: u32 = 16;
const buffer_bytes_max: u32 = 64 * 1024 * 1024;
const formats_count: u32 = 1;
const streams_count: u32 = 1;
const version: u32 = 0x0002_0070;

pub fn open() Error!MediaLibrary {
    comptime assert(attributes_capacity > 0);

    var base = Library.open("mfplat.dll") catch return error.MediaUnavailable;
    errdefer base.close();

    var sensor = Library.open("mfsensorgroup.dll") catch return error.MediaUnavailable;
    errdefer sensor.close();

    return .{
        .base = base.table(Base) orelse return error.MediaUnavailable,
        .base_library = base,
        .sensor = sensor.table(Sensor) orelse return error.MediaUnavailable,
        .sensor_library = sensor,
    };
}

pub fn close(library: *MediaLibrary) void {
    assert(library.base_library.module != library.sensor_library.module);

    library.sensor_library.close();
    library.base_library.close();
    library.* = undefined;
}

pub fn startup(library: *const MediaLibrary) media.Error!void {
    comptime assert(version >> 16 == 2);

    assert(library.base_library.module != library.sensor_library.module);

    try media.check(library.base.startup(version, 0));
}

pub fn shutdown(library: *const MediaLibrary) void {
    assert(library.base_library.module != library.sensor_library.module);

    const status = library.base.shutdown();

    assert(!com.failed(status));
}

pub fn attributes_create(library: *const MediaLibrary) media.Error!*media.Attributes {
    comptime assert(attributes_capacity > 0);

    var slot: com.Slot = .empty;

    return made(media.Attributes, library.base.attributes(&slot, attributes_capacity), &slot);
}

pub fn buffer_create(library: *const MediaLibrary, bytes: u32) media.Error!*media.Buffer {
    assert(bytes > 0);
    assert(bytes <= buffer_bytes_max);

    var slot: com.Slot = .empty;

    return made(media.Buffer, library.base.buffer(bytes, &slot), &slot);
}

pub fn descriptor_create(
    library: *const MediaLibrary,
    stream: *media.StreamDescriptor,
) media.Error!*media.Descriptor {
    comptime assert(media.stream_only + 1 == streams_count);

    var slot: com.Slot = .empty;
    const created = library.base.descriptor(streams_count, &stream, &slot);
    const result = try made(media.Descriptor, created, &slot);
    errdefer com.release(result);

    try media.check(result.vtable.select(result, media.stream_only));

    if (!try result.selected()) return error.MediaRefused;

    return result;
}

pub fn format_create(
    library: *const MediaLibrary,
    items: []const media.Item,
) media.Error!*media.Format {
    assert(items.len > 0);
    assert(items.len <= attributes_capacity);

    var slot: com.Slot = .empty;
    const result = try made(media.Format, library.base.format(&slot), &slot);
    errdefer com.release(result);

    try media.Attributes.of(result).set(items);

    return result;
}

pub fn profiles_create(
    library: *const MediaLibrary,
    filter: [:0]const u16,
) media.Error!*media.Profiles {
    assert(filter.len > 0);
    assert(filter[filter.len] == 0);

    var slot: com.Slot = .empty;
    const result = try made(media.Profiles, library.sensor.profiles(&slot), &slot);
    errdefer com.release(result);

    const created = library.sensor.profile(&media.profile_legacy, 0, null, &slot);
    const profile = try made(media.Profile, created, &slot);
    defer com.release(profile);

    try media.check(profile.vtable.filter_add(profile, 0, filter.ptr));
    try media.check(result.vtable.add(result, profile));

    return result;
}

pub fn queue_create(library: *const MediaLibrary) media.Error!*media.Queue {
    assert(library.base_library.module != library.sensor_library.module);

    var slot: com.Slot = .empty;

    return made(media.Queue, library.base.queue(&slot), &slot);
}

pub fn sample_create(
    library: *const MediaLibrary,
    content: *media.Buffer,
) media.Error!*media.Sample {
    assert(library.base_library.module != library.sensor_library.module);

    var slot: com.Slot = .empty;
    const result = try made(media.Sample, library.base.sample(&slot), &slot);
    errdefer com.release(result);

    try media.check(result.vtable.buffer_add(result, content));

    return result;
}

pub fn stream_create(
    library: *const MediaLibrary,
    content: *media.Format,
) media.Error!*media.StreamDescriptor {
    assert(library.base_library.module != library.sensor_library.module);

    var slot: com.Slot = .empty;
    const created = library.base.stream(media.stream_only, formats_count, &content, &slot);
    const result = try made(media.StreamDescriptor, created, &slot);
    errdefer com.release(result);

    try media.check(result.vtable.handler(result, &slot));

    const handler = slot.take(media.Handler) orelse return error.MediaRefused;
    defer com.release(handler);

    try media.check(handler.vtable.format_set(handler, content));

    return result;
}

pub fn time(library: *const MediaLibrary) i64 {
    assert(library.base_library.module != library.sensor_library.module);

    const result = library.base.time();

    assert(result >= 0);

    return result;
}

fn made(comptime Interface: type, status: HRESULT, slot: *com.Slot) media.Error!*Interface {
    comptime assert(@offsetOf(Interface, "vtable") == 0);

    try media.check(status);

    const result = slot.take(Interface) orelse return error.MediaRefused;

    assert(slot.object == null);

    return result;
}
