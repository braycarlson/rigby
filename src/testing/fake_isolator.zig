const std = @import("std");

const assert = std.debug.assert;

const FakeIsolator = @This();

closes: u32,
frames: u32,
loadable: bool,
opens: u32,
queue: [latency_samples + frame_samples]f32,
resets: u32,

pub const frame_samples: u32 = 160;
pub const latency_samples: u32 = 320;

pub const loaded: FakeIsolator = .{
    .closes = 0,
    .frames = 0,
    .loadable = true,
    .opens = 0,
    .queue = @splat(0),
    .resets = 0,
};

pub const missing: FakeIsolator = .{
    .closes = 0,
    .frames = 0,
    .loadable = false,
    .opens = 0,
    .queue = @splat(0),
    .resets = 0,
};

pub fn setup(isolator: *FakeIsolator) void {
    assert(isolator.opens == isolator.closes);
    assert(isolator.opens < std.math.maxInt(u32));

    isolator.opens += 1;
}

pub fn close(isolator: *FakeIsolator) void {
    assert(isolator.closes <= isolator.opens);
    assert(isolator.closes < std.math.maxInt(u32));

    if (isolator.closes == isolator.opens) return;

    isolator.closes += 1;
}

pub fn ready(isolator: *const FakeIsolator) bool {
    assert(isolator.closes <= isolator.opens);
    assert(isolator.queue.len == latency_samples + frame_samples);

    if (!isolator.loadable) return false;

    return isolator.opens > isolator.closes;
}

pub fn reset(isolator: *FakeIsolator) void {
    assert(isolator.closes <= isolator.opens);
    assert(isolator.resets < std.math.maxInt(u32));

    isolator.resets += 1;
}

pub fn process(
    isolator: *FakeIsolator,
    input: *const [frame_samples]f32,
    output: *[frame_samples]f32,
) void {
    assert(isolator.ready());
    assert(isolator.frames < std.math.maxInt(u32));

    const queue = &isolator.queue;

    @memcpy(queue[latency_samples..], input);
    @memcpy(output, queue[0..frame_samples]);
    std.mem.copyForwards(f32, queue[0..latency_samples], queue[frame_samples..]);
    isolator.frames += 1;
}
