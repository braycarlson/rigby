const std = @import("std");

const interface = @import("../interface.zig");
const sys = @import("sys.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.waiter);

const Wait = interface.Wait;
const WaitError = interface.WaitError;
const Wakeup = interface.Wakeup;

const Waiter = @This();

descriptor: sys.Descriptor,

pub const Pair = struct {
    first: sys.Descriptor,
    second: ?sys.Descriptor,
};

pub const PairWakeup = struct {
    first: bool,
    second: bool,
    woken: bool,
};

const extras_max: u32 = 2;

pub fn init(waiter: *Waiter) WaitError!void {
    assert(@sizeOf(sys.Descriptor) == 4);
    assert(sys.poll_input != 0);

    waiter.descriptor = sys.event_descriptor_open() catch return error.WaitFailed;

    assert(waiter.descriptor >= 0);
}

pub fn deinit(waiter: *Waiter) void {
    assert(waiter.descriptor >= 0);

    sys.close(waiter.descriptor);
    waiter.descriptor = -1;
}

pub fn wake(waiter: *Waiter) void {
    assert(waiter.descriptor >= 0);

    sys.event_signal(waiter.descriptor) catch |err| switch (err) {
        error.Again => {},
        else => log.err("the audio thread was not woken: {t}", .{err}),
    };
}

pub fn wait(waiter: *Waiter, options: Wait) WaitError!Wakeup {
    assert(waiter.descriptor >= 0);
    assert(options.timeout_ms >= -1);

    if (options.descriptor) |descriptor| assert(descriptor >= 0);

    var extras: [1]sys.Descriptor = undefined;
    var ready: [1]bool = .{false};
    var count: u32 = 0;

    if (options.descriptor) |descriptor| {
        extras[0] = descriptor;
        count = 1;
    }

    const woken = try waiter.poll_wait(extras[0..count], ready[0..count], options.timeout_ms);

    return .{ .descriptor = ready[0], .woken = woken };
}

pub fn wait_pair(waiter: *Waiter, pair: Pair, timeout_ms: i32) WaitError!PairWakeup {
    assert(waiter.descriptor >= 0);
    assert(timeout_ms >= -1);
    assert(pair.first >= 0);

    if (pair.second) |descriptor| assert(descriptor != pair.first);

    var extras: [extras_max]sys.Descriptor = .{ pair.first, undefined };
    var ready: [extras_max]bool = .{ false, false };
    var count: u32 = 1;

    if (pair.second) |descriptor| {
        extras[1] = descriptor;
        count = 2;
    }

    const woken = try waiter.poll_wait(extras[0..count], ready[0..count], timeout_ms);

    return .{ .first = ready[0], .second = ready[1], .woken = woken };
}

fn poll_wait(
    waiter: *Waiter,
    extras: []const sys.Descriptor,
    ready: []bool,
    timeout_ms: i32,
) WaitError!bool {
    assert(extras.len <= extras_max);
    assert(extras.len == ready.len);
    assert(timeout_ms >= -1);

    var entries: [extras_max + 1]sys.PollEntry = undefined;
    const count = extras.len + 1;

    entries[0] = .{ .fd = waiter.descriptor, .events = sys.poll_input, .revents = 0 };

    for (extras, entries[1..count]) |descriptor, *entry| {
        assert(descriptor >= 0);

        entry.* = .{ .fd = descriptor, .events = sys.poll_input, .revents = 0 };
    }

    _ = sys.poll(entries[0..count], timeout_ms) catch return error.WaitFailed;

    const woken = entries[0].revents & sys.poll_input != 0;

    if (woken) {
        _ = sys.event_take(waiter.descriptor) catch |err| switch (err) {
            error.Again => {},
            else => return error.WaitFailed,
        };
    }

    const stream_events = sys.poll_input | sys.poll_error | sys.poll_hangup;

    for (ready, entries[1..count]) |*flag, entry| {
        flag.* = entry.revents & stream_events != 0;
    }

    return woken;
}

const testing = std.testing;

test "a wake from another thread ends a wait that has no timeout" {
    var waiter: Waiter = undefined;

    try waiter.init();
    defer waiter.deinit();

    const config: std.Thread.SpawnConfig = .{ .allocator = null, .stack_size = 512 * 1024 };
    const thread = try std.Thread.spawn(config, Waiter.wake, .{&waiter});
    const wakeup = try waiter.wait(.{ .descriptor = null, .timeout_ms = -1 });

    thread.join();

    try testing.expect(wakeup.woken);
    try testing.expect(!wakeup.descriptor);

    const idle = try waiter.wait(.{ .descriptor = null, .timeout_ms = 0 });

    try testing.expect(!idle.woken);
}

test "a pair wait reports each ready descriptor on its own and a wake beside them" {
    var waiter: Waiter = undefined;

    try waiter.init();
    defer waiter.deinit();

    var first: Waiter = undefined;
    var second: Waiter = undefined;

    try first.init();
    defer first.deinit();

    try second.init();
    defer second.deinit();

    const pair: Pair = .{ .first = first.descriptor, .second = second.descriptor };
    const idle = try waiter.wait_pair(pair, 0);

    try testing.expect(!idle.first);
    try testing.expect(!idle.second);
    try testing.expect(!idle.woken);

    second.wake();

    const only_second = try waiter.wait_pair(pair, -1);

    try testing.expect(!only_second.first);
    try testing.expect(only_second.second);
    try testing.expect(!only_second.woken);

    first.wake();
    waiter.wake();

    const lone: Pair = .{ .first = first.descriptor, .second = null };
    const both = try waiter.wait_pair(lone, -1);

    try testing.expect(both.first);
    try testing.expect(!both.second);
    try testing.expect(both.woken);

    const single = try waiter.wait(.{ .descriptor = first.descriptor, .timeout_ms = 0 });

    try testing.expect(single.descriptor);
    try testing.expect(!single.woken);
}

test "two wakes before a wait are taken by one wait" {
    var waiter: Waiter = undefined;

    try waiter.init();
    defer waiter.deinit();

    waiter.wake();
    waiter.wake();

    const taken: Wait = .{ .descriptor = null, .timeout_ms = 0 };

    try testing.expect((try waiter.wait(taken)).woken);
    try testing.expect(!(try waiter.wait(taken)).woken);
}
