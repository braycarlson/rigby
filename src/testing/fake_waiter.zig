const std = @import("std");

const platform = @import("../platform.zig");

const assert = std.debug.assert;
const descriptor_valid = platform.interface.descriptor_valid;

const FakeWaiter = @This();

waits: u32,
wakes: std.atomic.Value(u32),

pub fn init(waiter: *FakeWaiter) platform.interface.WaitError!void {
    assert(@sizeOf(FakeWaiter) == 8);
    assert(@alignOf(FakeWaiter) == 4);

    waiter.waits = 0;
    waiter.wakes = .init(0);
}

pub fn deinit(waiter: *FakeWaiter) void {
    assert(waiter.waits < std.math.maxInt(u32));
    assert(waiter.wakes.load(.acquire) < std.math.maxInt(u32));
}

pub fn wake(waiter: *FakeWaiter) void {
    assert(waiter.wakes.load(.acquire) < std.math.maxInt(u32));

    _ = waiter.wakes.fetchAdd(1, .acq_rel);
}

pub fn wait(
    waiter: *FakeWaiter,
    options: platform.interface.Wait,
) platform.interface.WaitError!platform.interface.Wakeup {
    assert(waiter.waits < std.math.maxInt(u32));
    assert(options.timeout_ms >= -1);

    if (options.descriptor) |descriptor| assert(descriptor_valid(descriptor));

    waiter.waits += 1;

    return .{ .descriptor = true, .woken = waiter.wakes.swap(0, .acq_rel) > 0 };
}
