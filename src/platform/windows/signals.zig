const std = @import("std");

const interface = @import("../interface.zig");
const sys = @import("sys.zig");

const assert = std.debug.assert;
const descriptor_valid = interface.descriptor_valid;
const literal = std.unicode.utf8ToUtf16LeStringLiteral;

const Signals = @This();

descriptor: sys.Descriptor,

pub const stop_name = literal("Local\\rigby-stop");

pub fn init(signals: *Signals) interface.PlatformError!void {
    assert(stop_name.len > 0);

    signals.descriptor = sys.event_open_named(.manual, stop_name) catch {
        return error.ControlUnavailable;
    };

    assert(descriptor_valid(signals.descriptor));
}

pub fn deinit(signals: *Signals) void {
    assert(descriptor_valid(signals.descriptor));

    sys.close(signals.descriptor);
    signals.* = undefined;
}

pub fn take(signals: *Signals) bool {
    comptime assert(@sizeOf(Signals) == @sizeOf(sys.Descriptor));

    assert(descriptor_valid(signals.descriptor));

    return sys.event_take(signals.descriptor);
}

const testing = std.testing;

test "a stop request from another process is taken once" {
    var signals: Signals = undefined;

    try signals.init();
    defer signals.deinit();

    const taken_early = signals.take();

    try testing.expect(!taken_early);

    const request = try sys.event_open_named(.manual, stop_name);
    defer sys.close(request);

    sys.event_signal(request);

    const taken_first = signals.take();
    const taken_second = signals.take();

    try testing.expect(taken_first);
    try testing.expect(!taken_second);
}
