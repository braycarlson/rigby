const std = @import("std");

const interface = @import("../interface.zig");

const assert = std.debug.assert;

const Readiness = @This();

descriptor: interface.Descriptor,

pub fn init(readiness: *Readiness, stream: interface.Descriptor) interface.PlatformError!void {
    assert(interface.descriptor_valid(stream));

    readiness.descriptor = stream;

    assert(readiness.descriptor == stream);
}

pub fn deinit(readiness: *Readiness) void {
    comptime assert(@sizeOf(Readiness) == @sizeOf(interface.Descriptor));

    assert(interface.descriptor_valid(readiness.descriptor));

    readiness.* = undefined;
}

pub fn renew(readiness: *Readiness) void {
    comptime assert(@sizeOf(Readiness) == @sizeOf(interface.Descriptor));

    assert(interface.descriptor_valid(readiness.descriptor));
}

pub fn take(readiness: *Readiness) bool {
    comptime assert(@sizeOf(Readiness) == @sizeOf(interface.Descriptor));

    assert(interface.descriptor_valid(readiness.descriptor));

    return true;
}
