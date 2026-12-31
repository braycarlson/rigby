const std = @import("std");

const audio = @import("../audio.zig");

const assert = std.debug.assert;

const FakeConverter = @This();

clips: u32,
deinits: u32,
frames: u32,
restarts: u32,
setups: u32,
wanted: bool,

pub const Status = audio.Converter.Status;
pub const frame_samples: u32 = audio.Converter.frame_samples;
pub const path_bytes_max: u32 = audio.Converter.path_bytes_max;

pub const idle: FakeConverter = .{
    .clips = 0,
    .deinits = 0,
    .frames = 0,
    .restarts = 0,
    .setups = 0,
    .wanted = false,
};

pub fn deinit(converter: *FakeConverter) void {
    assert(converter.deinits < std.math.maxInt(u32));
    assert(converter.frames <= std.math.maxInt(u32));

    converter.deinits += 1;
    converter.wanted = false;
}

pub fn setup(converter: *FakeConverter) void {
    assert(converter.deinits == 0);
    assert(converter.setups < std.math.maxInt(u32));

    converter.setups += 1;
}

pub fn want(converter: *FakeConverter, on: bool) void {
    assert(converter.deinits == 0);
    assert(converter.restarts <= std.math.maxInt(u32));

    if (on) assert(converter.setups > 0);

    converter.wanted = on;
}

pub fn clip_set(converter: *FakeConverter, path: []const u8) void {
    assert(path.len <= path_bytes_max);
    assert(converter.clips < std.math.maxInt(u32));

    converter.clips += 1;
}

pub fn status(converter: *const FakeConverter) Status {
    assert(converter.deinits <= 1);
    assert(converter.clips <= std.math.maxInt(u32));

    if (converter.wanted) return .converting;

    return .off;
}

pub fn restart(converter: *FakeConverter) void {
    assert(converter.deinits == 0);
    assert(converter.restarts < std.math.maxInt(u32));

    converter.restarts += 1;
}

pub fn process(converter: *FakeConverter, frame: *[frame_samples]f32) void {
    assert(converter.wanted);
    assert(converter.frames < std.math.maxInt(u32));

    converter.frames += 1;

    for (frame) |*sample| sample.* = -sample.*;
}
