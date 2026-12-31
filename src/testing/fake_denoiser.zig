const std = @import("std");

const assert = std.debug.assert;

const FakeDenoiser = @This();

closes: u32,
frames: u32,
opens: u32,

pub const frame_size: u32 = 480;

pub fn setup(denoiser: *FakeDenoiser) void {
    assert(denoiser.opens == denoiser.closes);
    assert(denoiser.opens < std.math.maxInt(u32));

    denoiser.opens += 1;
}

pub fn close(denoiser: *FakeDenoiser) void {
    assert(denoiser.opens == denoiser.closes + 1);
    assert(denoiser.closes < std.math.maxInt(u32));

    denoiser.closes += 1;
}

pub fn reset(denoiser: *FakeDenoiser) void {
    assert(frame_size > 0);
    assert(denoiser.closes <= denoiser.opens);

    denoiser.frames = 0;
}

pub fn process(
    denoiser: *FakeDenoiser,
    frame_in: *const [frame_size]f32,
    frame_out: *[frame_size]f32,
    dry: f32,
) f32 {
    assert(@intFromPtr(frame_in) != @intFromPtr(frame_out));
    assert(denoiser.frames < std.math.maxInt(u32));
    assert(dry >= 0);
    assert(dry <= 1);

    const wet = 1 - dry;

    for (frame_out, frame_in) |*target, source| target.* = source * dry + source * 0.5 * wet;

    denoiser.frames += 1;

    return 1;
}
