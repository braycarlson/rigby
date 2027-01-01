const std = @import("std");

const camera_channel = @import("camera_channel.zig");
const CameraSource = @import("camera_source.zig");
const com = @import("com.zig");
const frame_mailbox = @import("../../frame_mailbox.zig");
const global = @import("global.zig");
const interface = @import("../interface.zig");
const media = @import("media.zig");
const MediaLibrary = @import("media_library.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;

const GUID = win32.GUID;
const HRESULT = win32.HRESULT;
const Parameters = camera_channel.Parameters;

const CameraActivation = @This();

activate: media.Activate,
attributes: *media.Attributes,
library: MediaLibrary,
lock: sys.Lock,
references: com.References,
source: ?*CameraSource,

const ActivateFace = com.FaceType(CameraActivation, "activate");

const Store = media.ForwarderType(CameraActivation, .{
    .Table = media.Attributes.Table,
    .face = "activate",
    .target = "attributes",
});

pub const class = camera_channel.class;

const activate_table: media.Activate.Table = .{
    .base = Store.table,
    .object = object_get,
    .shutdown = object_shutdown,
    .detach = object_detach,
};

pub fn init(outer: ?*com.Unknown, id: *const GUID, slot: *com.Slot) HRESULT {
    assert(slot.object == null);

    if (outer != null) return com.error_aggregation;

    const activation = build() catch |err| return code_of(err);
    const status = activation.query(id, slot);
    const count = activation.release();

    assert(com.failed(status) == (count == 0));

    return status;
}

fn build() CameraSource.Error!*CameraActivation {
    const activation = try std.heap.page_allocator.create(CameraActivation);
    errdefer std.heap.page_allocator.destroy(activation);

    var library = try MediaLibrary.open();
    errdefer library.close();

    activation.* = .{
        .activate = .{ .vtable = &activate_table },
        .attributes = try library.attributes_create(),
        .library = library,
        .lock = .open,
        .references = .one,
        .source = null,
    };

    assert(activation.references.alive());

    return activation;
}

fn destroy(activation: *CameraActivation) void {
    assert(!activation.references.alive());

    activation.detach();

    assert(activation.source == null);

    com.release(activation.attributes);
    activation.library.close();
    activation.* = undefined;
    std.heap.page_allocator.destroy(activation);
}

pub fn query(activation: *CameraActivation, id: *const GUID, slot: *com.Slot) HRESULT {
    assert(activation.references.alive());

    slot.object = activation.face(id);

    if (slot.object == null) return com.error_interface;

    _ = activation.reference();

    return com.ok;
}

pub fn reference(activation: *CameraActivation) u32 {
    assert(activation.activate.vtable == &activate_table);

    return activation.references.add();
}

pub fn release(activation: *CameraActivation) u32 {
    assert(activation.activate.vtable == &activate_table);

    const count = activation.references.drop();

    if (count == 0) activation.destroy();

    return count;
}

fn code_of(err: CameraSource.Error) HRESULT {
    const result = switch (err) {
        error.FeedUnavailable => com.error_memory,
        error.MediaRefused => com.error_failed,
        error.MediaUnavailable => com.error_failed,
        error.OutOfMemory => com.error_memory,
    };

    assert(com.failed(result));

    return result;
}

fn detach(activation: *CameraActivation) void {
    assert(activation.activate.vtable == &activate_table);

    const source = activation.source orelse return;

    activation.source = null;

    _ = source.release();

    assert(activation.source == null);
}

fn face(activation: *CameraActivation, id: *const GUID) ?*const com.Object {
    assert(activation.activate.vtable == &activate_table);

    if (id.eql(&com.Unknown.id)) return @ptrCast(&activation.activate);
    if (id.eql(&media.Activate.id)) return @ptrCast(&activation.activate);
    if (id.eql(&media.Attributes.id)) return @ptrCast(&activation.activate);

    return null;
}

fn object_detach(object: *media.Activate) callconv(.winapi) HRESULT {
    const activation = ActivateFace.owner(object);

    activation.lock.acquire();
    defer activation.lock.release();

    assert(activation.references.alive());

    activation.detach();

    assert(activation.source == null);

    return com.ok;
}

fn object_get(
    object: *media.Activate,
    id: *const GUID,
    slot: *com.Slot,
) callconv(.winapi) HRESULT {
    const activation = ActivateFace.owner(object);

    slot.* = .empty;

    activation.lock.acquire();
    defer activation.lock.release();

    assert(activation.references.alive());

    if (activation.source) |source| {
        if (source.closed()) activation.detach();
    }

    if (activation.source == null) {
        activation.source = CameraSource.init(activation.attributes) catch |err| {
            return code_of(err);
        };
    }

    assert(activation.source != null);

    return activation.source.?.query(id, slot);
}

fn object_shutdown(object: *media.Activate) callconv(.winapi) HRESULT {
    const activation = ActivateFace.owner(object);

    activation.lock.acquire();
    defer activation.lock.release();

    assert(activation.references.alive());

    const source = activation.source orelse return com.ok;

    _ = source.source.vtable.shutdown(&source.source);

    activation.detach();

    assert(activation.source == null);

    return com.ok;
}

const testing = std.testing;

const Happening = struct {
    kind: media.EventKind,
    value: com.PropertyVariant,

    fn next(generator: *media.Generator) !Happening {
        for (0..wait_rounds_max) |_| {
            var slot: com.Slot = .empty;

            if (com.failed(generator.vtable.event(generator, event_poll, &slot))) {
                win32.Sleep(wait_round_ms);

                continue;
            }

            const event = slot.take(media.Event) orelse return error.TestUnexpectedResult;
            defer com.release(event);

            var result: Happening = undefined;

            result.value = .empty;

            try media.check(event.vtable.kind(event, &result.kind));
            try media.check(event.vtable.value(event, &result.value));

            return result;
        }

        return error.TestUnexpectedResult;
    }

    fn expect(generator: *media.Generator, kind: media.EventKind) !void {
        var happening = try next(generator);
        defer happening.value.clear();

        try testing.expectEqual(kind, happening.kind);
    }
};

const Viewer = struct {
    activation: *media.Activate,
    library: MediaLibrary,
    source: *media.Source,
    stream: *media.Stream,

    fn init(viewer: *Viewer, parameters: ?*const Parameters) !void {
        viewer.library = MediaLibrary.open() catch |err| switch (err) {
            error.MediaUnavailable => return error.SkipZigTest,
        };

        errdefer viewer.library.close();

        try viewer.library.startup();
        errdefer viewer.library.shutdown();

        const outer: ?*com.Unknown = null;
        var slot: com.Slot = .empty;

        try testing.expectEqual(com.ok, CameraActivation.init(outer, &media.Activate.id, &slot));

        viewer.activation = slot.take(media.Activate) orelse return error.TestUnexpectedResult;
        errdefer com.release(viewer.activation);

        if (parameters) |values| try values.store(media.Attributes.of(viewer.activation));

        viewer.source = try viewer.source_open();
    }

    fn deinit(viewer: *Viewer) !void {
        const source = com.unknown_of(viewer.source);
        const activation = com.unknown_of(viewer.activation);

        try testing.expect(source.vtable.release(source) > 0);
        try testing.expectEqual(com.ok, viewer.activation.vtable.shutdown(viewer.activation));
        try testing.expectEqual(@as(u32, 0), activation.vtable.release(activation));

        viewer.library.shutdown();
        viewer.library.close();
    }

    fn source_open(viewer: *Viewer) !*media.Source {
        const table = viewer.activation.vtable;
        var slot: com.Slot = .empty;

        try media.check(table.object(viewer.activation, &media.Source.id_second, &slot));

        return slot.take(media.Source) orelse error.TestUnexpectedResult;
    }

    fn start(viewer: *Viewer) !void {
        const source = viewer.source;
        var slot: com.Slot = .empty;

        try media.check(source.vtable.descriptor(source, &slot));

        const descriptor = slot.take(media.Descriptor) orelse return error.TestUnexpectedResult;
        defer com.release(descriptor);

        try media.check(source.vtable.start(source, descriptor, null, &com.PropertyVariant.empty));

        var announced = try Happening.next(@ptrCast(source));
        defer announced.value.clear();

        try testing.expectEqual(com.kind_object, announced.value.kind);

        const stream = announced.value.value.object orelse return error.TestUnexpectedResult;

        try media.check(stream.vtable.query(stream, &media.Stream.id_second, &slot));

        viewer.stream = slot.take(media.Stream) orelse return error.TestUnexpectedResult;

        com.release(viewer.stream);

        try Happening.expect(@ptrCast(viewer.stream), .stream_started);
        try Happening.expect(@ptrCast(source), .source_started);
    }

    fn picture(viewer: *Viewer, target: []u8) !void {
        const stream = viewer.stream;
        const token = try viewer.library.attributes_create();
        defer com.release(token);

        try media.check(stream.vtable.request(stream, @ptrCast(token)));

        var happening = try Happening.next(@ptrCast(stream));
        defer happening.value.clear();

        try testing.expectEqual(media.EventKind.sample, happening.kind);

        const sample: *media.Sample = @ptrCast(@constCast(happening.value.value.object.?));
        const attributes: *media.Attributes = .of(sample);
        var slot: com.Slot = .empty;

        try media.check(attributes.vtable.object(
            attributes,
            &media.key_token,
            &com.Unknown.id,
            &slot,
        ));

        const answered = slot.take(com.Unknown) orelse return error.TestUnexpectedResult;
        defer com.release(answered);

        try testing.expectEqual(@intFromPtr(token), @intFromPtr(answered));
        try media.check(sample.vtable.buffer(sample, &slot));

        const content = slot.take(media.Buffer) orelse return error.TestUnexpectedResult;
        defer com.release(content);

        var length: u32 = 0;

        try media.check(content.vtable.length(content, &length));
        try testing.expectEqual(target.len, length);

        const bytes = try content.open(length);
        defer content.close();

        @memcpy(target, bytes);
    }
};

const Writing = struct {
    frame: sys.Descriptor,
    section: global.Section,
    state: sys.Descriptor,
    writer: frame_mailbox.Writer,

    fn init(writing: *Writing, parameters: *const Parameters) !void {
        const channel = parameters.channel.?;
        const bytes = frame_mailbox.memory_bytes(parameters.format);
        var name: camera_channel.Name = undefined;

        writing.section = global.section_open(channel.name(.picture, &name), bytes) orelse {
            return error.SkipZigTest;
        };

        errdefer writing.section.close();

        try writing.writer.attach(writing.section.memory, parameters.format);

        const frame = try global.event_create(channel.name(.frame, &name), .automatic);
        errdefer sys.close(frame.descriptor);

        const state = try global.event_create(channel.name(.state, &name), .manual);
        errdefer sys.close(state.descriptor);

        try testing.expect(frame.existed);
        try testing.expect(state.existed);

        writing.frame = frame.descriptor;
        writing.state = state.descriptor;
    }

    fn deinit(writing: *Writing) void {
        sys.close(writing.state);
        sys.close(writing.frame);
        writing.section.close();
    }

    fn write(writing: *Writing, bytes: []const u8) !void {
        assert(bytes.len > 0);
        assert(writing.frame != writing.state);

        const written = writing.writer.write(bytes);

        try testing.expect(written);

        sys.event_signal(writing.frame);
    }
};

const event_poll: u32 = 1;
const wait_round_ms: u32 = 5;
const wait_rounds_max: u32 = 400;

const small: Parameters = .{
    .channel = .{ .id = 0x5249474259 },
    .format = .{ .height = 48, .width = 64 },
    .interval = .{ .denominator = 30, .numerator = 1 },
};

const Picture = [small.format.bytes()]u8;

fn picture_of(seed: u8) Picture {
    var result: Picture = undefined;

    for (&result, 0..) |*byte, index| byte.* = @truncate(index *% 31 +% seed);

    return result;
}

test "a program that opens the camera gets black first and then the frames that rigby writes" {
    var viewer: Viewer = undefined;

    try viewer.init(&small);
    try viewer.start();

    var black: Picture = undefined;
    var seen: Picture = undefined;

    interface.packed_black_fill(&black);

    for (0..2) |_| {
        try viewer.picture(&seen);
        try testing.expectEqualSlices(u8, &black, &seen);
    }

    var writing: Writing = undefined;

    try writing.init(&small);
    defer writing.deinit();

    try testing.expect(writing.writer.wanted());
    try testing.expect(sys.ready(writing.state));

    for (1..40) |round| {
        const bytes = picture_of(@truncate(round));

        try writing.write(&bytes);
        try viewer.picture(&seen);
        try testing.expectEqualSlices(u8, &bytes, &seen);
    }

    const last = picture_of(39);

    try viewer.picture(&seen);
    try testing.expectEqualSlices(u8, &last, &seen);

    try media.check(viewer.source.vtable.stop(viewer.source));
    try Happening.expect(@ptrCast(viewer.stream), .stream_stopped);
    try Happening.expect(@ptrCast(viewer.source), .source_stopped);
    try testing.expect(!writing.writer.wanted());

    try viewer.deinit();
}

test "a stopped camera refuses requests, and a closed one gives way to a new one" {
    var viewer: Viewer = undefined;

    try viewer.init(&small);
    try viewer.start();

    const source = viewer.source;
    const stream = viewer.stream;

    try testing.expectEqual(media.error_transition, source.vtable.pause(source));
    try testing.expectEqual(com.ok, source.vtable.stop(source));
    try testing.expectEqual(media.error_request, stream.vtable.request(stream, null));
    try testing.expectEqual(com.ok, stream.vtable.state_set(stream, media.state_running));
    try testing.expectEqual(com.ok, stream.vtable.request(stream, null));
    try testing.expectEqual(com.error_argument, stream.vtable.state_set(stream, 3));
    try testing.expectEqual(com.ok, source.vtable.shutdown(source));

    const token: ?*com.Unknown = null;
    var state: u32 = 0;
    var slot: com.Slot = .empty;

    try testing.expectEqual(media.error_shutdown, source.vtable.shutdown(source));
    try testing.expectEqual(media.error_shutdown, source.vtable.stop(source));
    try testing.expectEqual(media.error_shutdown, source.vtable.descriptor(source, &slot));
    try testing.expectEqual(media.error_shutdown, stream.vtable.request(stream, token));
    try testing.expectEqual(media.error_shutdown, stream.vtable.state(stream, &state));

    const next = try viewer.source_open();
    const unknown = com.unknown_of(source);

    try testing.expect(next != source);
    try testing.expectEqual(@as(u32, 0), unknown.vtable.release(unknown));

    viewer.source = next;

    try viewer.deinit();
}

test "a camera without parameters from rigby shows black at its own size" {
    var viewer: Viewer = undefined;

    try viewer.init(null);
    try viewer.start();

    const bytes = Parameters.fallback.format.bytes();
    const seen = try testing.allocator.alloc(u8, bytes);
    defer testing.allocator.free(seen);

    try viewer.picture(seen);

    for (std.mem.bytesAsSlice([4]u8, seen)) |pixels| {
        try testing.expectEqual([4]u8{ 16, 128, 16, 128 }, pixels);
    }

    try viewer.deinit();
}
