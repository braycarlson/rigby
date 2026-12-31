const std = @import("std");

const camera_channel = @import("camera_channel.zig");
const CameraStream = @import("camera_stream.zig");
const com = @import("com.zig");
const media = @import("media.zig");
const MediaLibrary = @import("media_library.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const literal = std.unicode.utf8ToUtf16LeStringLiteral;

const GUID = win32.GUID;
const HRESULT = win32.HRESULT;
const Parameters = camera_channel.Parameters;

const CameraSource = @This();

source: media.Source,
control: media.Control,
service: media.Service,
attributes: *media.Attributes,
descriptor: *media.Descriptor,
library: MediaLibrary,
lock: sys.Lock,
parameters: Parameters,
queue: *media.Queue,
references: com.References,
selected: bool,
shut: bool,
stream: CameraStream,

pub const Error = CameraStream.Error || MediaLibrary.Error || error{OutOfMemory};

const ServiceFace = com.FaceType(CameraSource, "service");
const SourceFace = com.FaceType(CameraSource, "source");

const Events = media.ForwarderType(CameraSource, .{
    .Table = media.Generator.Table,
    .face = "source",
    .target = "queue",
});

const Refusal = media.RefusalType(CameraSource, "control");

const filter_fast = "((RES==;FRT>=30,1;SUT==))";
const filter_plain = "((RES==;FRT<=30,1;SUT==))";

const service_table: media.Service.Table = .{
    .base = ServiceFace.base,
    .service = service_get,
};

const source_table: media.Source.Table = .{
    .base = Events.table,
    .traits = traits_get,
    .descriptor = descriptor_create,
    .start = start,
    .stop = stop,
    .pause = pause,
    .shutdown = shutdown,
    .attributes = attributes_get,
    .stream_attributes = stream_attributes_get,
    .device_set = device_set,
};

pub fn init(activation: *media.Attributes) Error!*CameraSource {
    const source = try std.heap.page_allocator.create(CameraSource);
    errdefer std.heap.page_allocator.destroy(source);

    try source.build(activation);

    assert(source.references.alive());
    assert(!source.closed());

    return source;
}

fn build(source: *CameraSource, activation: *media.Attributes) Error!void {
    source.source = .{ .vtable = &source_table };
    source.control = .{ .vtable = &Refusal.table };
    source.service = .{ .vtable = &service_table };
    source.lock = .open;
    source.parameters = Parameters.load(activation) orelse .fallback;
    source.references = .one;
    source.selected = false;
    source.shut = false;

    source.library = try MediaLibrary.open();
    errdefer source.library.close();

    const library = &source.library;

    source.attributes = try attributes_create(library, activation, &source.parameters);
    errdefer com.release(source.attributes);

    source.queue = try library.queue_create();
    errdefer com.release(source.queue);

    try source.stream.init(&.{
        .library = library,
        .lock = &source.lock,
        .parameters = &source.parameters,
        .source = &source.source,
    });

    errdefer {
        source.stream.shutdown();
        source.stream.deinit();
    }

    source.descriptor = try library.descriptor_create(source.stream.descriptor);

    assert(source.parameters.valid());
    assert(source.stream.state == .stopped);
}

fn destroy(source: *CameraSource) void {
    assert(!source.references.alive());

    if (!source.shut) source.close();

    assert(source.stream.shut);

    com.release(source.descriptor);
    source.stream.deinit();
    com.release(source.queue);
    com.release(source.attributes);
    source.library.close();
    source.* = undefined;
    std.heap.page_allocator.destroy(source);
}

pub fn close(source: *CameraSource) void {
    assert(!source.shut);

    source.stream.shutdown();
    source.selected = false;
    source.shut = true;

    _ = source.queue.vtable.shutdown(source.queue);

    assert(source.stream.state == .stopped);
}

pub fn closed(source: *CameraSource) bool {
    source.lock.acquire();
    defer source.lock.release();

    assert(source.source.vtable == &source_table);

    return source.shut;
}

pub fn query(source: *CameraSource, id: *const GUID, slot: *com.Slot) HRESULT {
    assert(source.references.alive());

    slot.object = source.face(id);

    if (slot.object == null) return com.error_interface;

    const count = source.reference();

    assert(count > 1);

    return com.ok;
}

pub fn reference(source: *CameraSource) u32 {
    assert(source.source.vtable == &source_table);
    assert(source.references.alive());

    return source.references.add();
}

pub fn release(source: *CameraSource) u32 {
    assert(source.source.vtable == &source_table);
    assert(source.references.alive());

    const count = source.references.drop();

    if (count == 0) source.destroy();

    return count;
}

fn attributes_create(
    library: *const MediaLibrary,
    activation: *media.Attributes,
    parameters: *const Parameters,
) media.Error!*media.Attributes {
    assert(parameters.valid());

    const result = try library.attributes_create();
    errdefer com.release(result);

    try media.check(activation.vtable.items_copy(activation, result));

    const fast = parameters.interval.denominator > 30 * @as(u64, parameters.interval.numerator);
    const filter = if (fast) literal(filter_fast) else literal(filter_plain);
    const profiles = try library.profiles_create(filter);
    defer com.release(profiles);

    try result.set(&.{
        .{ .key = &media.key_profiles, .value = .{ .object = com.unknown_of(profiles) } },
    });

    return result;
}

fn face(source: *CameraSource, id: *const GUID) ?*const com.Object {
    assert(source.control.vtable == &Refusal.table);
    assert(source.service.vtable == &service_table);
    assert(source.source.vtable == &source_table);

    if (id.eql(&com.Unknown.id)) return @ptrCast(&source.source);
    if (id.eql(&media.Control.id)) return @ptrCast(&source.control);
    if (id.eql(&media.Generator.id)) return @ptrCast(&source.source);
    if (id.eql(&media.Service.id)) return @ptrCast(&source.service);
    if (id.eql(&media.Source.id)) return @ptrCast(&source.source);
    if (id.eql(&media.Source.id_second)) return @ptrCast(&source.source);

    return null;
}

fn select(source: *CameraSource, wanted: bool) CameraStream.Error!void {
    assert(!source.shut);
    assert(!source.stream.shut);

    if (!wanted) {
        source.selected = false;

        return source.stream.change(.stopped);
    }

    const event: media.EventKind = if (source.selected) .stream_updated else .stream_new;
    const object = com.unknown_of(&source.stream.stream);

    try source.queue.send(event, .{ .object = object });

    source.selected = true;

    try source.stream.change(.running);

    assert(source.stream.state == .running);
}

fn attributes_get(object: *media.Source, slot: ?*com.Slot) callconv(.winapi) HRESULT {
    const source = SourceFace.owner(object);

    assert(source.references.alive());
    assert(&source.source == object);

    return source.hand_out(source.attributes, slot);
}

fn descriptor_create(object: *media.Source, slot: ?*com.Slot) callconv(.winapi) HRESULT {
    const source = SourceFace.owner(object);
    const target = slot orelse return com.error_pointer;

    target.* = .empty;

    assert(target.object == null);

    source.lock.acquire();
    defer source.lock.release();

    assert(source.references.alive());

    if (source.shut) return media.error_shutdown;

    return source.descriptor.vtable.clone(source.descriptor, target);
}

fn device_set(object: *media.Source, _: ?*com.Unknown) callconv(.winapi) HRESULT {
    const source = SourceFace.owner(object);

    assert(source.references.alive());
    assert(&source.source == object);

    return com.error_unimplemented;
}

fn hand_out(source: *CameraSource, attributes: *media.Attributes, slot: ?*com.Slot) HRESULT {
    const target = slot orelse return com.error_pointer;

    target.* = .empty;

    source.lock.acquire();
    defer source.lock.release();

    assert(source.references.alive());

    if (source.shut) return media.error_shutdown;

    com.reference(attributes);

    target.object = @ptrCast(attributes);

    assert(target.object != null);

    return com.ok;
}

fn pause(object: *media.Source) callconv(.winapi) HRESULT {
    const source = SourceFace.owner(object);

    assert(source.references.alive());
    assert(&source.source == object);

    return if (source.closed()) media.error_shutdown else media.error_transition;
}

fn service_get(
    object: *media.Service,
    _: ?*const GUID,
    _: ?*const GUID,
    slot: ?*com.Slot,
) callconv(.winapi) HRESULT {
    comptime assert(@TypeOf(slot) == ?*com.Slot);

    const source = ServiceFace.owner(object);

    assert(source.references.alive());

    if (slot) |target| target.* = .empty;

    return media.error_service;
}

fn shutdown(object: *media.Source) callconv(.winapi) HRESULT {
    const source = SourceFace.owner(object);

    source.lock.acquire();
    defer source.lock.release();

    assert(source.references.alive());

    if (source.shut) return media.error_shutdown;

    source.close();

    assert(source.shut);

    return com.ok;
}

fn start(
    object: *media.Source,
    descriptor: ?*media.Descriptor,
    time_format: ?*const GUID,
    position: ?*const com.PropertyVariant,
) callconv(.winapi) HRESULT {
    const source = SourceFace.owner(object);
    const presentation = descriptor orelse return com.error_argument;

    if (position == null) return com.error_argument;

    if (time_format) |format| {
        if (!format.eql(&media.guid_null)) return media.error_time_format;
    }

    source.lock.acquire();
    defer source.lock.release();

    assert(source.references.alive());
    assert(&source.source == object);

    if (source.shut) return media.error_shutdown;

    source.launch(presentation) catch |err| switch (err) {
        error.FeedUnavailable => return com.error_memory,
        error.MediaRefused => return com.error_failed,
    };

    return com.ok;
}

fn launch(source: *CameraSource, presentation: *media.Descriptor) CameraStream.Error!void {
    assert(!source.shut);

    try source.select(try presentation.selected());

    const time: com.PropertyVariant = .of_ticks(source.library.time());

    try source.queue.send(.source_started, .{ .variant = &time });

    assert(source.selected == (source.stream.state != .stopped));
}

fn stop(object: *media.Source) callconv(.winapi) HRESULT {
    const source = SourceFace.owner(object);

    source.lock.acquire();
    defer source.lock.release();

    assert(source.references.alive());

    if (source.shut) return media.error_shutdown;

    source.halt() catch |err| switch (err) {
        error.FeedUnavailable => return com.error_memory,
        error.MediaRefused => return com.error_failed,
    };

    assert(!source.selected);

    return com.ok;
}

fn halt(source: *CameraSource) CameraStream.Error!void {
    assert(!source.shut);

    try source.select(false);

    const time: com.PropertyVariant = .of_ticks(source.library.time());

    try source.queue.send(.source_stopped, .{ .variant = &time });

    assert(source.stream.state == .stopped);
}

fn stream_attributes_get(
    object: *media.Source,
    identity: u32,
    slot: ?*com.Slot,
) callconv(.winapi) HRESULT {
    const source = SourceFace.owner(object);

    assert(source.references.alive());
    assert(&source.source == object);

    if (identity != media.stream_only) {
        if (slot) |target| target.* = .empty;

        return media.error_stream;
    }

    return source.hand_out(source.stream.attributes, slot);
}

fn traits_get(object: *media.Source, slot: ?*u32) callconv(.winapi) HRESULT {
    const source = SourceFace.owner(object);
    const target = slot orelse return com.error_pointer;

    target.* = 0;

    assert(source.references.alive());

    if (source.closed()) return media.error_shutdown;

    target.* = media.traits_live;

    assert(target.* > 0);

    return com.ok;
}
