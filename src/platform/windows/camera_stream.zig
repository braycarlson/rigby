const std = @import("std");

const camera_channel = @import("camera_channel.zig");
const CameraFeed = @import("camera_feed.zig");
const com = @import("com.zig");
const media = @import("media.zig");
const MediaLibrary = @import("media_library.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;

const GUID = win32.GUID;
const HRESULT = win32.HRESULT;
const Parameters = camera_channel.Parameters;

const CameraStream = @This();

stream: media.Stream,
control: media.Control,
attributes: *media.Attributes,
descriptor: *media.StreamDescriptor,
feed: CameraFeed,
library: *const MediaLibrary,
lock: *sys.Lock,
queue: *media.Queue,
shut: bool,
source: *media.Source,
state: State,

pub const Error = CameraFeed.Error || media.Error;

pub const Options = struct {
    library: *const MediaLibrary,
    lock: *sys.Lock,
    parameters: *const Parameters,
    source: *media.Source,
};

pub const State = enum(u32) {
    stopped = 0,
    paused = 1,
    running = 2,
};

const StreamFace = com.FaceType(CameraStream, "stream");

const Events = media.ForwarderType(CameraStream, .{
    .Table = media.Generator.Table,
    .face = "stream",
    .target = "queue",
});

const Refusal = media.RefusalType(CameraStream, "control");

const items = [_]media.Item{
    .{ .key = &media.key_category, .value = .{ .class = &media.category_capture } },
    .{ .key = &media.key_frame_sources, .value = .{ .unsigned = media.frame_source_color } },
    .{ .key = &media.key_identity, .value = .{ .unsigned = 0 } },
    .{ .key = &media.key_shared, .value = .{ .unsigned = 1 } },
};

const stream_table: media.Stream.Table = .{
    .base = Events.table,
    .source = source_get,
    .descriptor = descriptor_get,
    .request = request,
    .state_set = state_set,
    .state = state_get,
};

pub fn init(stream: *CameraStream, options: *const Options) Error!void {
    assert(options.parameters.valid());

    const library = options.library;
    const attributes = try library.attributes_create();
    errdefer com.release(attributes);

    try attributes.set(&items);

    const descriptor = try descriptor_create(library, options.parameters);
    errdefer com.release(descriptor);

    const queue = try library.queue_create();
    errdefer com.release(queue);

    try stream.feed.init(&.{
        .library = library,
        .parameters = options.parameters,
        .queue = queue,
    });

    errdefer comptime unreachable;

    stream.stream = .{ .vtable = &stream_table };
    stream.control = .{ .vtable = &Refusal.table };
    stream.attributes = attributes;
    stream.descriptor = descriptor;
    stream.library = library;
    stream.lock = options.lock;
    stream.queue = queue;
    stream.shut = false;
    stream.source = options.source;
    stream.state = .stopped;

    assert(stream.feed.thread == null);
}

pub fn deinit(stream: *CameraStream) void {
    assert(stream.shut);
    assert(stream.state == .stopped);

    stream.feed.deinit();
    com.release(stream.queue);
    com.release(stream.descriptor);
    com.release(stream.attributes);
    stream.* = undefined;
}

pub fn change(stream: *CameraStream, state: State) Error!void {
    assert(!stream.shut);

    if (state == stream.state) return;

    switch (state) {
        .stopped => stream.halt(),
        .paused, .running => {
            if (stream.state == .stopped) try stream.launch();

            stream.feed.pause(state == .paused);
        },
    }

    stream.state = state;

    const event: media.EventKind = switch (state) {
        .stopped => .stream_stopped,
        .paused => .stream_paused,
        .running => .stream_started,
    };

    const time: com.PropertyVariant = .of_ticks(stream.library.time());

    try stream.queue.send(event, .{ .variant = &time });

    assert((stream.feed.thread == null) == (stream.state == .stopped));
}

pub fn shutdown(stream: *CameraStream) void {
    assert(!stream.shut);

    if (stream.state != .stopped) stream.halt();

    stream.state = .stopped;
    stream.shut = true;

    _ = stream.queue.vtable.shutdown(stream.queue);

    assert(stream.feed.thread == null);
}

pub fn query(stream: *CameraStream, id: *const GUID, slot: *com.Slot) HRESULT {
    assert(stream.stream.vtable == &stream_table);
    assert(stream.control.vtable == &Refusal.table);

    slot.object = stream.face(id);

    if (slot.object == null) return com.error_interface;

    _ = stream.reference();

    return com.ok;
}

pub fn reference(stream: *CameraStream) u32 {
    assert(stream.stream.vtable == &stream_table);

    const unknown = com.unknown_of(stream.source);

    return unknown.vtable.reference(unknown);
}

pub fn release(stream: *CameraStream) u32 {
    assert(stream.stream.vtable == &stream_table);

    const unknown = com.unknown_of(stream.source);

    return unknown.vtable.release(unknown);
}

fn descriptor_create(
    library: *const MediaLibrary,
    parameters: *const Parameters,
) media.Error!*media.StreamDescriptor {
    assert(parameters.valid());
    assert(parameters.interval.numerator > 0);

    const bytes = parameters.format.bytes();
    const speed = parameters.rate();
    const bitrate = @divFloor(@as(u64, bytes) * 8 * speed.high, speed.low);

    const format = try library.format_create(&.{
        .{ .key = &media.key_major, .value = .{ .class = &media.major_video } },
        .{ .key = &media.key_subtype, .value = .{ .class = &media.subtype_yuy2 } },
        .{ .key = &media.key_aspect, .value = .{ .pair = .{ .high = 1, .low = 1 } } },
        .{ .key = &media.key_bitrate, .value = .{ .unsigned = std.math.lossyCast(u32, bitrate) } },
        .{ .key = &media.key_fixed, .value = .{ .unsigned = 1 } },
        .{ .key = &media.key_frame_rate, .value = .{ .pair = speed } },
        .{ .key = &media.key_frame_size, .value = .{ .pair = parameters.size() } },
        .{ .key = &media.key_independent, .value = .{ .unsigned = 1 } },
        .{ .key = &media.key_interlace, .value = .{ .unsigned = media.interlace_progressive } },
        .{ .key = &media.key_matrix, .value = .{ .unsigned = media.matrix_601 } },
        .{ .key = &media.key_primaries, .value = .{ .unsigned = media.primaries_709 } },
        .{ .key = &media.key_range, .value = .{ .unsigned = media.range_limited } },
        .{ .key = &media.key_sample_bytes, .value = .{ .unsigned = bytes } },
        .{ .key = &media.key_stride, .value = .{ .unsigned = parameters.stride() } },
        .{ .key = &media.key_transfer, .value = .{ .unsigned = media.transfer_srgb } },
    });

    defer com.release(format);

    const result = try library.stream_create(format);
    errdefer com.release(result);

    try media.Attributes.of(result).set(&items);

    return result;
}

fn face(stream: *CameraStream, id: *const GUID) ?*const com.Object {
    assert(stream.control.vtable == &Refusal.table);
    assert(stream.stream.vtable == &stream_table);

    if (id.eql(&com.Unknown.id)) return @ptrCast(&stream.stream);
    if (id.eql(&media.Control.id)) return @ptrCast(&stream.control);
    if (id.eql(&media.Generator.id)) return @ptrCast(&stream.stream);
    if (id.eql(&media.Stream.id)) return @ptrCast(&stream.stream);
    if (id.eql(&media.Stream.id_second)) return @ptrCast(&stream.stream);

    return null;
}

fn halt(stream: *CameraStream) void {
    assert(stream.state != .stopped);
    assert(stream.feed.thread != null);

    stream.feed.stop();

    const count = stream.release();

    assert(count > 0);
}

fn launch(stream: *CameraStream) Error!void {
    assert(stream.state == .stopped);
    assert(stream.feed.thread == null);

    try stream.feed.start();

    const count = stream.reference();

    assert(count > 1);
}

fn descriptor_get(object: *media.Stream, slot: ?*com.Slot) callconv(.winapi) HRESULT {
    const stream = StreamFace.owner(object);
    const target = slot orelse return com.error_pointer;

    target.* = .empty;

    stream.lock.acquire();
    defer stream.lock.release();

    assert(&stream.stream == object);

    if (stream.shut) return media.error_shutdown;

    com.reference(stream.descriptor);

    target.object = @ptrCast(stream.descriptor);

    assert(target.object != null);

    return com.ok;
}

fn request(object: *media.Stream, token: ?*com.Unknown) callconv(.winapi) HRESULT {
    comptime assert(@TypeOf(token) == ?*com.Unknown);

    const stream = StreamFace.owner(object);

    stream.lock.acquire();
    defer stream.lock.release();

    if (stream.shut) return media.error_shutdown;
    if (stream.state == .stopped) return media.error_request;

    assert(stream.feed.thread != null);

    return if (stream.feed.accept(token)) com.ok else media.error_not_accepting;
}

fn source_get(object: *media.Stream, slot: ?*com.Slot) callconv(.winapi) HRESULT {
    const stream = StreamFace.owner(object);
    const target = slot orelse return com.error_pointer;

    target.* = .empty;

    stream.lock.acquire();
    defer stream.lock.release();

    assert(&stream.stream == object);

    if (stream.shut) return media.error_shutdown;

    com.reference(stream.source);

    target.object = @ptrCast(stream.source);

    assert(target.object != null);

    return com.ok;
}

fn state_get(object: *media.Stream, slot: ?*u32) callconv(.winapi) HRESULT {
    const stream = StreamFace.owner(object);
    const target = slot orelse return com.error_pointer;

    stream.lock.acquire();
    defer stream.lock.release();

    assert(&stream.stream == object);

    if (stream.shut) return media.error_shutdown;

    target.* = @backingInt(stream.state);

    assert(target.* <= @backingInt(State.running));

    return com.ok;
}

fn state_set(object: *media.Stream, value: u32) callconv(.winapi) HRESULT {
    const stream = StreamFace.owner(object);
    const state = std.enums.fromInt(State, value) orelse return com.error_argument;

    stream.lock.acquire();
    defer stream.lock.release();

    assert(&stream.stream == object);

    if (stream.shut) return media.error_shutdown;

    stream.change(state) catch |err| switch (err) {
        error.FeedUnavailable => return com.error_memory,
        error.MediaRefused => return com.error_failed,
    };

    assert(stream.state == state);

    return com.ok;
}
