const std = @import("std");

const interface = @import("../interface.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;

pub const Error = error{
    Broken,
    Failed,
};

pub const Lock = struct {
    word: win32.SRWLOCK,

    pub const open: Lock = .{ .word = .{ .Ptr = null } };

    pub fn acquire(lock: *Lock) void {
        win32.AcquireSRWLockExclusive(&lock.word);

        assert(lock.word.Ptr != null);
    }

    pub fn release(lock: *Lock) void {
        assert(lock.word.Ptr != null);

        win32.ReleaseSRWLockExclusive(&lock.word);
    }
};

pub const Reset = enum {
    automatic,
    manual,
};

pub const Descriptor = win32.HANDLE;
pub const PathWide = [path_length_max:0]u16;
pub const path_length_max: u32 = 4096;
pub const wait_count_max: u32 = win32.MAXIMUM_WAIT_OBJECTS;

comptime {
    assert(Descriptor == interface.Descriptor);
    assert(path_length_max >= interface.path_bytes_max);
    assert(wait_count_max == 64);
}

pub fn close(descriptor: Descriptor) void {
    assert(interface.descriptor_valid(descriptor));

    const closed = win32.CloseHandle(descriptor);

    assert(closed != win32.FALSE);
}

pub fn duplicate(descriptor: Descriptor) Error!Descriptor {
    assert(interface.descriptor_valid(descriptor));

    const process = win32.GetCurrentProcess();
    var result: Descriptor = undefined;

    const duplicated = win32.DuplicateHandle(
        process,
        descriptor,
        process,
        &result,
        0,
        win32.FALSE,
        win32.DUPLICATE_SAME_ACCESS,
    );

    if (duplicated == win32.FALSE) return error.Failed;

    assert(result != descriptor);

    return result;
}

pub fn event_open(reset: Reset) Error!Descriptor {
    const manual = if (reset == .manual) win32.TRUE else win32.FALSE;
    const event = win32.CreateEventW(null, manual, win32.FALSE, null) orelse return error.Failed;

    assert(interface.descriptor_valid(event));
    assert(!ready(event));

    return event;
}

pub fn event_open_named(reset: Reset, name: [:0]const u16) Error!Descriptor {
    assert(name.len > 0);

    const manual = if (reset == .manual) win32.TRUE else win32.FALSE;

    const event = win32.CreateEventW(
        null,
        manual,
        win32.FALSE,
        name.ptr,
    ) orelse return error.Failed;

    assert(interface.descriptor_valid(event));

    return event;
}

pub fn event_clear(event: Descriptor) void {
    assert(interface.descriptor_valid(event));

    const cleared = win32.ResetEvent(event);

    assert(cleared != win32.FALSE);
}

pub fn event_signal(event: Descriptor) void {
    assert(interface.descriptor_valid(event));

    const signalled = win32.SetEvent(event);

    assert(signalled != win32.FALSE);
}

pub fn event_take(event: Descriptor) bool {
    assert(interface.descriptor_valid(event));

    if (!ready(event)) return false;

    event_clear(event);

    return true;
}

pub fn path_wide(buffer: *PathWide, path: []const u8) Error![:0]const u16 {
    assert(path.len > 0);
    assert(buffer.len == path_length_max);

    if (path.len > path_length_max) return error.Failed;

    const length = std.unicode.wtf8ToWtf16Le(buffer, path) catch return error.Failed;

    buffer[length] = 0;

    assert(length <= path.len);

    return buffer[0..length :0];
}

pub fn pipe_open() Error![2]Descriptor {
    var descriptors: [2]Descriptor = undefined;
    const opened = win32.CreatePipe(&descriptors[0], &descriptors[1], null, 0);

    if (opened == win32.FALSE) return error.Failed;

    assert(descriptors[0] != descriptors[1]);

    return descriptors;
}

pub fn pipe_ready(pipe: Descriptor) bool {
    assert(interface.descriptor_valid(pipe));

    var available: u32 = 0;
    const peeked = win32.PeekNamedPipe(pipe, null, 0, null, &available, null);

    if (peeked == win32.FALSE) return true;

    return available > 0;
}

pub fn pipe_wait(pipe: Descriptor, timeout_ms: i32) Error!bool {
    assert(interface.descriptor_valid(pipe));
    assert(timeout_ms >= -1);

    const event = try event_open(.manual);
    defer close(event);

    var nothing: [1]u8 = undefined;

    var overlapped: win32.OVERLAPPED = .{
        .Internal = 0,
        .InternalHigh = 0,
        .Offset = 0,
        .OffsetHigh = 0,
        .hEvent = event,
    };

    if (win32.ReadFile(pipe, &nothing, 0, null, &overlapped) != win32.FALSE) return true;

    switch (win32.GetLastError()) {
        win32.ERROR_BROKEN_PIPE => return true,
        win32.ERROR_IO_PENDING => {},
        else => return error.Failed,
    }

    try wait(&.{event}, timeout_ms);

    if (!ready(event)) _ = win32.CancelIoEx(pipe, &overlapped);

    var count: u32 = 0;
    const finished = win32.GetOverlappedResult(pipe, &overlapped, &count, win32.TRUE);

    assert(count == 0);

    if (finished != win32.FALSE) return true;

    return win32.GetLastError() == win32.ERROR_BROKEN_PIPE;
}

pub fn read_empty(pipe: Descriptor) Error!void {
    assert(interface.descriptor_valid(pipe));

    var nothing: [1]u8 = undefined;
    var count: u32 = 0;

    if (win32.ReadFile(pipe, &nothing, 0, &count, null) != win32.FALSE) return;

    return switch (win32.GetLastError()) {
        win32.ERROR_BROKEN_PIPE => error.Broken,
        else => error.Failed,
    };
}

pub fn ready(descriptor: Descriptor) bool {
    assert(interface.descriptor_valid(descriptor));

    const status = win32.WaitForSingleObject(descriptor, 0);

    assert(status != win32.WAIT_FAILED);

    return status == win32.WAIT_OBJECT_0;
}

pub fn wait(descriptors: []const Descriptor, timeout_ms: i32) Error!void {
    assert(descriptors.len > 0);
    assert(descriptors.len <= wait_count_max);
    assert(timeout_ms >= -1);

    const count: u32 = @intCast(descriptors.len);
    const milliseconds: u32 = if (timeout_ms < 0) win32.INFINITE else @intCast(timeout_ms);
    const status = win32.WaitForMultipleObjects(count, descriptors.ptr, win32.FALSE, milliseconds);

    if (status == win32.WAIT_FAILED) return error.Failed;
}

const testing = std.testing;

test "an event stays ready until it is taken, and is taken once" {
    const event = try event_open(.manual);
    defer close(event);

    const taken_early = event_take(event);

    try testing.expect(!taken_early);

    event_signal(event);
    event_signal(event);

    try testing.expect(ready(event));

    const taken_first = event_take(event);
    const taken_second = event_take(event);

    try testing.expect(taken_first);
    try testing.expect(!taken_second);
}

const Counter = struct {
    count: u32,
    lock: Lock,

    const rounds: u32 = 20_000;

    fn run(counter: *Counter) void {
        assert(counter.count <= 2 * rounds);

        for (0..rounds) |_| {
            counter.lock.acquire();
            defer counter.lock.release();

            const before = counter.count;

            std.atomic.spinLoopHint();
            counter.count = before + 1;
        }
    }
};

test "two threads never count at the same time while they hold the lock" {
    var counter: Counter = .{ .count = 0, .lock = .open };
    const thread = try std.Thread.spawn(.{ .stack_size = 64 * 1024 }, Counter.run, .{&counter});

    counter.run();
    thread.join();

    try testing.expectEqual(2 * Counter.rounds, counter.count);
}

test "a duplicate outlives the descriptor it was made from" {
    const event = try event_open(.manual);
    const copy = try duplicate(event);
    defer close(copy);

    event_signal(event);
    close(event);

    try testing.expect(ready(copy));
}
