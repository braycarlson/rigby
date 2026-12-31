const std = @import("std");

const interface = @import("../interface.zig");
const sys = @import("sys.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.signals);

const Signals = @This();

descriptor: sys.Descriptor,
mask_previous: sys.SignalMask,

pub fn init(signals: *Signals) interface.PlatformError!void {
    assert(@sizeOf(sys.SignalMask) > 0);
    assert(sys.signal_information_bytes == 128);

    const mask = sys.signals_block(&signals.mask_previous) catch return error.ControlUnavailable;
    errdefer sys.signals_restore(&signals.mask_previous);

    signals.descriptor = sys.signal_descriptor_open(&mask) catch return error.ControlUnavailable;

    assert(signals.descriptor >= 0);
}

pub fn deinit(signals: *Signals) void {
    assert(signals.descriptor >= 0);

    sys.close(signals.descriptor);
    sys.signals_restore(&signals.mask_previous);
    signals.descriptor = -1;
}

pub fn take(signals: *Signals) bool {
    assert(signals.descriptor >= 0);

    const signal = sys.signal_take(signals.descriptor) catch |err| switch (err) {
        error.Again => return false,
        else => {
            log.err("a signal could not be read: {t}", .{err});

            return false;
        },
    };

    assert(signal > 0);

    return true;
}

const testing = std.testing;

test "a terminate signal sent to this thread is taken from the descriptor" {
    var signals: Signals = undefined;

    try signals.init();
    defer signals.deinit();

    const taken_early = signals.take();

    try testing.expect(!taken_early);

    const raw = std.os.linux.tgkill(std.os.linux.getpid(), std.os.linux.gettid(), .TERM);

    try testing.expectEqual(std.os.linux.E.SUCCESS, std.os.linux.errno(raw));

    var entries = [_]sys.PollEntry{.{
        .fd = signals.descriptor,
        .events = sys.poll_input,
        .revents = 0,
    }};

    try testing.expectEqual(@as(u32, 1), try sys.poll(&entries, 1000));

    const taken = signals.take();
    const taken_twice = signals.take();

    try testing.expect(taken);
    try testing.expect(!taken_twice);
}
