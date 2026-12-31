const std = @import("std");

const assert = std.debug.assert;

const FakeCanceller = @This();

closes: u32,
frames: u32,
loadable: bool,
opens: u32,
queue: [latency_samples + frame_samples]f32,
reference_energy: f32,

pub const Frame = struct {
    microphone: *const [frame_samples]f32,
    reference: *const [frame_samples]f32,
};

pub const frame_samples: u32 = 160;
pub const latency_samples: u32 = 480;

pub const loaded: FakeCanceller = .{
    .closes = 0,
    .frames = 0,
    .loadable = true,
    .opens = 0,
    .queue = @splat(0),
    .reference_energy = 0,
};

pub const missing: FakeCanceller = .{
    .closes = 0,
    .frames = 0,
    .loadable = false,
    .opens = 0,
    .queue = @splat(0),
    .reference_energy = 0,
};

pub fn setup(canceller: *FakeCanceller) void {
    assert(canceller.opens == canceller.closes);
    assert(canceller.opens < std.math.maxInt(u32));

    canceller.opens += 1;
}

pub fn close(canceller: *FakeCanceller) void {
    assert(canceller.closes <= canceller.opens);
    assert(canceller.closes < std.math.maxInt(u32));

    if (canceller.closes == canceller.opens) return;

    canceller.closes += 1;
}

pub fn ready(canceller: *const FakeCanceller) bool {
    assert(canceller.closes <= canceller.opens);
    assert(canceller.queue.len == latency_samples + frame_samples);

    if (!canceller.loadable) return false;

    return canceller.opens > canceller.closes;
}

pub fn reset(canceller: *FakeCanceller) void {
    assert(canceller.closes <= canceller.opens);
    assert(canceller.queue.len > latency_samples);

    @memset(&canceller.queue, 0);
    canceller.frames = 0;
    canceller.reference_energy = 0;
}

pub fn process(canceller: *FakeCanceller, frame: Frame, output: *[frame_samples]f32) void {
    assert(canceller.ready());
    assert(canceller.frames < std.math.maxInt(u32));

    const queue = &canceller.queue;

    @memcpy(queue[latency_samples..], frame.microphone);
    @memcpy(output, queue[0..frame_samples]);
    std.mem.copyForwards(f32, queue[0..latency_samples], queue[frame_samples..]);

    for (frame.reference) |sample| canceller.reference_energy += sample * sample;

    canceller.frames += 1;
}
