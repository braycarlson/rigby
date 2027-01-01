const std = @import("std");

const interface = @import("../interface.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const descriptor_valid = interface.descriptor_valid;
const log = std.log.scoped(.platform);

const Readiness = @This();

descriptor: sys.Descriptor,
renewed: sys.Descriptor,
stopping: std.atomic.Value(bool),
stream: sys.Descriptor,
thread: std.Thread,

const cancel_ms: i32 = 10;
const cancel_rounds_max: u32 = 500;
const rounds_max: u64 = 1 << 48;
const stack_bytes: u32 = 64 * 1024;

comptime {
    assert(cancel_ms > 0);
    assert(cancel_rounds_max > 1);
}

pub fn init(readiness: *Readiness, stream: sys.Descriptor) interface.PlatformError!void {
    assert(descriptor_valid(stream));

    readiness.stopping = .init(false);
    readiness.stream = stream;
    readiness.descriptor = sys.event_open(.manual) catch return error.ControlUnavailable;
    errdefer sys.close(readiness.descriptor);

    readiness.renewed = sys.event_open(.manual) catch return error.ControlUnavailable;
    errdefer sys.close(readiness.renewed);

    const config: std.Thread.SpawnConfig = .{ .stack_size = stack_bytes };

    readiness.thread = std.Thread.spawn(config, run, .{readiness}) catch {
        return error.ControlUnavailable;
    };

    assert(readiness.descriptor != readiness.renewed);
}

pub fn deinit(readiness: *Readiness) void {
    assert(descriptor_valid(readiness.descriptor));
    assert(!readiness.stopping.load(.acquire));

    readiness.stopping.store(true, .release);
    sys.event_signal(readiness.renewed);

    const thread = readiness.thread.getHandle();

    for (0..cancel_rounds_max) |_| {
        _ = win32.CancelSynchronousIo(thread);

        sys.wait(&.{thread}, cancel_ms) catch |err| {
            log.err("the thread that reads the input could not be watched: {t}", .{err});

            break;
        };

        if (sys.ready(thread)) break;
    } else {
        log.err("the thread that reads the input did not stop", .{});
    }

    readiness.thread.join();
    sys.close(readiness.renewed);
    sys.close(readiness.descriptor);
    readiness.* = undefined;
}

pub fn renew(readiness: *Readiness) void {
    assert(descriptor_valid(readiness.descriptor));
    assert(!readiness.stopping.load(.acquire));

    if (!sys.event_take(readiness.descriptor)) return;

    sys.event_signal(readiness.renewed);
}

pub fn take(readiness: *Readiness) bool {
    assert(descriptor_valid(readiness.descriptor));
    assert(!readiness.stopping.load(.acquire));

    if (!sys.ready(readiness.descriptor)) return false;

    return sys.pipe_ready(readiness.stream);
}

fn run(readiness: *Readiness) void {
    assert(descriptor_valid(readiness.stream));
    assert(rounds_max > 0);

    var round: u64 = 0;

    while (round < rounds_max) : (round += 1) {
        const broken = if (sys.read_empty(readiness.stream)) false else |err| switch (err) {
            error.Broken => true,
            error.Failed => readiness.stopping.load(.acquire),
        };

        if (readiness.stopping.load(.acquire)) return;

        sys.event_signal(readiness.descriptor);

        if (broken) return;

        sys.wait(&.{readiness.renewed}, -1) catch |err| {
            return log.err("the input is no longer read: {t}", .{err});
        };

        if (readiness.stopping.load(.acquire)) return;

        sys.event_clear(readiness.renewed);
    }
}

const testing = std.testing;

const wait_ms: i32 = 5000;

fn taken_later(readiness: *Readiness) !bool {
    assert(descriptor_valid(readiness.descriptor));

    try sys.wait(&.{readiness.descriptor}, wait_ms);

    return readiness.take();
}

test "a stream is ready once it holds bytes, and again only after it is renewed" {
    const pipe = try sys.pipe_open();
    defer sys.close(pipe[0]);

    var readiness: Readiness = undefined;

    try readiness.init(pipe[0]);
    defer readiness.deinit();

    const writing: std.Io.File = .{ .flags = .{ .nonblocking = false }, .handle = pipe[1] };
    const taken_empty = readiness.take();

    try testing.expect(!taken_empty);
    try writing.writeStreamingAll(testing.io, "ab");
    try testing.expect(try taken_later(&readiness));

    const reading: std.Io.File = .{ .flags = .{ .nonblocking = false }, .handle = pipe[0] };
    var bytes: [2]u8 = undefined;
    var reader = reading.readerStreaming(testing.io, &.{});

    try reader.interface.readSliceAll(&bytes);
    try testing.expectEqualStrings("ab", &bytes);

    const taken_drained = readiness.take();

    try testing.expect(!taken_drained);

    readiness.renew();

    try testing.expect(!sys.ready(readiness.descriptor));
    try writing.writeStreamingAll(testing.io, "c");
    try testing.expect(try taken_later(&readiness));

    readiness.renew();
    writing.close(testing.io);

    try testing.expect(try taken_later(&readiness));
}

test "a stream that never receives a byte stops when it is released" {
    const pipe = try sys.pipe_open();
    defer sys.close(pipe[0]);
    defer sys.close(pipe[1]);

    var readiness: Readiness = undefined;

    try readiness.init(pipe[0]);

    const taken = readiness.take();

    readiness.deinit();

    try testing.expect(!taken);
}
