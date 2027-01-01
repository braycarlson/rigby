const std = @import("std");

const com = @import("com.zig");
const interface = @import("../interface.zig");
const media = @import("media.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;

const GUID = win32.GUID;
const HRESULT = win32.HRESULT;

const CameraReceiver = @This();

callback: media.ReaderCallback,
arrived: sys.Descriptor,
failure: ?HRESULT,
lock: sys.Lock,
newest: ?*media.Sample,
reader: ?*media.Reader,
references: com.References,
sequence: u32,
skipped: u32,

pub const Arrival = struct {
    sample: *media.Sample,
    sequence: u32,
    skipped: u32,
};

pub const Error = error{ReceiverUnavailable};

pub const Taken = union(enum) {
    arrival: Arrival,
    failure: HRESULT,
    none,
};

const CallbackFace = com.FaceType(CameraReceiver, "callback");

const callback_table: media.ReaderCallback.Table = .{
    .base = CallbackFace.base,
    .sample = sample_arrived,
    .flushed = flushed,
    .event = event_arrived,
};

pub fn init(arrived: sys.Descriptor) Error!*CameraReceiver {
    assert(interface.descriptor_valid(arrived));

    const copy = sys.duplicate(arrived) catch return error.ReceiverUnavailable;
    errdefer sys.close(copy);

    const receiver = std.heap.page_allocator.create(CameraReceiver) catch {
        return error.ReceiverUnavailable;
    };

    receiver.* = .{
        .callback = .{ .vtable = &callback_table },
        .arrived = copy,
        .failure = null,
        .lock = .open,
        .newest = null,
        .reader = null,
        .references = .one,
        .sequence = 0,
        .skipped = 0,
    };

    assert(receiver.references.alive());

    return receiver;
}

fn destroy(receiver: *CameraReceiver) void {
    assert(!receiver.references.alive());
    assert(receiver.reader == null);

    if (receiver.newest) |sample| com.release(sample);

    sys.close(receiver.arrived);
    receiver.* = undefined;
    std.heap.page_allocator.destroy(receiver);
}

pub fn start(receiver: *CameraReceiver, reader: *media.Reader) HRESULT {
    receiver.lock.acquire();
    defer receiver.lock.release();

    assert(receiver.reader == null);
    assert(receiver.failure == null);

    receiver.reader = reader;

    return request(reader);
}

pub fn stop(receiver: *CameraReceiver) void {
    receiver.lock.acquire();
    defer receiver.lock.release();

    assert(receiver.references.alive());

    if (receiver.newest) |sample| com.release(sample);

    receiver.newest = null;
    receiver.reader = null;

    sys.event_clear(receiver.arrived);

    assert(receiver.reader == null);
}

pub fn take(receiver: *CameraReceiver) Taken {
    receiver.lock.acquire();
    defer receiver.lock.release();

    assert(receiver.references.alive());

    sys.event_clear(receiver.arrived);

    if (receiver.newest) |sample| {
        const arrival: Arrival = .{
            .sample = sample,
            .sequence = receiver.sequence,
            .skipped = receiver.skipped,
        };

        receiver.newest = null;
        receiver.skipped = 0;

        if (receiver.failure != null) sys.event_signal(receiver.arrived);

        return .{ .arrival = arrival };
    }

    const failure = receiver.failure orelse return .none;

    assert(com.failed(failure));

    return .{ .failure = failure };
}

pub fn query(receiver: *CameraReceiver, id: *const GUID, slot: *com.Slot) HRESULT {
    assert(receiver.references.alive());

    const known = id.eql(&com.Unknown.id) or id.eql(&media.ReaderCallback.id);

    slot.object = if (known) @ptrCast(&receiver.callback) else null;

    if (!known) return com.error_interface;

    const count = receiver.reference();

    assert(count > 1);

    return com.ok;
}

pub fn reference(receiver: *CameraReceiver) u32 {
    assert(receiver.callback.vtable == &callback_table);
    assert(receiver.references.alive());

    return receiver.references.add();
}

pub fn release(receiver: *CameraReceiver) u32 {
    assert(receiver.callback.vtable == &callback_table);
    assert(receiver.references.alive());

    const count = receiver.references.drop();

    if (count == 0) receiver.destroy();

    return count;
}

fn accept(receiver: *CameraReceiver, sample: *media.Sample) void {
    assert(receiver.reader != null);

    com.reference(sample);

    if (receiver.newest) |older| {
        com.release(older);

        receiver.skipped +|= 1;
    }

    receiver.newest = sample;
    receiver.sequence +%= 1;

    sys.event_signal(receiver.arrived);

    assert(receiver.newest != null);
}

fn fail(receiver: *CameraReceiver, status: HRESULT) void {
    assert(com.failed(status));

    if (receiver.failure == null) receiver.failure = status;

    sys.event_signal(receiver.arrived);

    assert(receiver.failure != null);
}

fn request(reader: *media.Reader) HRESULT {
    comptime assert(media.reader_stream_video == 0xFFFFFFFC);

    return reader.vtable.read(reader, media.reader_stream_video, 0, null, null, null, null);
}

fn event_arrived(
    callback: *media.ReaderCallback,
    _: u32,
    _: ?*media.Event,
) callconv(.winapi) HRESULT {
    assert(CallbackFace.owner(callback).references.alive());

    return com.ok;
}

fn flushed(callback: *media.ReaderCallback, _: u32) callconv(.winapi) HRESULT {
    assert(CallbackFace.owner(callback).references.alive());

    return com.ok;
}

fn sample_arrived(
    callback: *media.ReaderCallback,
    status: HRESULT,
    _: u32,
    flags: u32,
    _: i64,
    sample: ?*media.Sample,
) callconv(.winapi) HRESULT {
    comptime assert(@TypeOf(sample) == ?*media.Sample);

    const ended = flags & media.reader_flags_end != 0;
    const outcome = if (ended) media.error_invalidated else status;
    const receiver = CallbackFace.owner(callback);

    receiver.lock.acquire();
    defer receiver.lock.release();

    assert(receiver.references.alive());

    if (receiver.reader == null) return com.ok;

    if (com.failed(outcome)) {
        receiver.fail(outcome);

        return com.ok;
    }

    if (sample) |next| receiver.accept(next);

    const requested = request(receiver.reader.?);

    if (com.failed(requested)) receiver.fail(requested);

    return com.ok;
}
