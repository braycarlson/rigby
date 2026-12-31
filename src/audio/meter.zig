const std = @import("std");

const assert = std.debug.assert;

const Meter = @This();

level: f32,

pub const channels_max: u32 = 2;
pub const floor_decibels: f32 = -96;
pub const range_decibels: f32 = 60;
pub const release_decibels_per_second: f32 = 24;
pub const sample_rate: f32 = 48000;

comptime {
    assert(floor_decibels < -range_decibels);
    assert(release_decibels_per_second > 0);
}

pub fn init(meter: *Meter) void {
    assert(floor_decibels < 0);
    assert(range_decibels > 0);

    meter.level = floor_decibels;
}

pub fn update(meter: *Meter, samples: []const f32, channels: u32) void {
    assert(samples.len > 0);
    assert(channels >= 1);
    assert(channels <= channels_max);
    assert(samples.len % channels == 0);
    assert(meter.level >= floor_decibels);

    const loudness = decibels_of(samples);
    const frames: f32 = @floatFromInt(@divExact(samples.len, channels));
    const duration: f32 = frames / sample_rate;
    const released = meter.level - release_decibels_per_second * duration;

    meter.level = @max(loudness, @max(released, floor_decibels));

    assert(meter.level >= floor_decibels);
    assert(meter.level <= 0.01);
}

pub fn fraction(meter: *const Meter) f32 {
    assert(meter.level >= floor_decibels);
    assert(range_decibels > 0);

    const lifted: f32 = meter.level + range_decibels;
    const result = std.math.clamp(lifted / range_decibels, 0, 1);

    assert(result >= 0);

    return result;
}

pub fn decibels_of(samples: []const f32) f32 {
    assert(samples.len > 0);

    var energy: f64 = 0;

    for (samples) |sample| {
        const clipped = std.math.clamp(sample, -1, 1);

        energy += clipped * clipped;
    }

    const count: f64 = @floatFromInt(samples.len);
    const square_mean: f64 = energy / count;

    if (square_mean <= 0) return floor_decibels;

    const decibels: f32 = @floatCast(10 * @log10(square_mean));
    const result = @max(decibels, floor_decibels);

    assert(result <= 0.01);

    return result;
}

const testing = std.testing;

test "a half-scale sine reads its RMS level" {
    var samples: [4800]f32 = undefined;

    for (&samples, 0..) |*sample, index| {
        const time: f32 = @as(f32, @floatFromInt(index)) / sample_rate;

        sample.* = 0.5 * @sin(std.math.tau * 1000 * time);
    }

    const expected: f32 = 20 * @log10(@as(f32, 0.5) * std.math.sqrt1_2);

    try testing.expectApproxEqAbs(expected, decibels_of(&samples), 0.01);
}

test "silence reads the floor and an empty level shows nothing" {
    const samples: [480]f32 = @splat(0);
    var meter: Meter = undefined;

    meter.init();
    meter.update(&samples, 1);

    try testing.expectEqual(floor_decibels, decibels_of(&samples));
    try testing.expectEqual(@as(f32, 0), meter.fraction());
}

test "the level jumps up at once and falls at the release rate" {
    var loud: [480]f32 = @splat(0.5);
    const quiet: [480]f32 = @splat(0);
    var meter: Meter = undefined;

    meter.init();
    meter.update(&loud, 1);

    const peak = meter.level;

    try testing.expectApproxEqAbs(20 * @log10(@as(f32, 0.5)), peak, 0.01);

    for (0..10) |_| meter.update(&quiet, 1);

    try testing.expectApproxEqAbs(peak - release_decibels_per_second * 0.1, meter.level, 0.01);

    loud[0] = 0.5;
    meter.update(&loud, 1);

    try testing.expectApproxEqAbs(peak, meter.level, 0.01);
}

test "an interleaved stereo frame releases the level as long as a mono frame of the same frames" {
    const loud_mono: [480]f32 = @splat(0.5);
    const loud_stereo: [960]f32 = @splat(0.5);
    var mono: Meter = undefined;
    var stereo: Meter = undefined;

    mono.init();
    stereo.init();
    mono.update(&loud_mono, 1);
    stereo.update(&loud_stereo, 2);

    try testing.expectEqual(mono.level, stereo.level);

    const quiet_mono: [480]f32 = @splat(0);
    const quiet_stereo: [960]f32 = @splat(0);

    for (0..10) |_| {
        mono.update(&quiet_mono, 1);
        stereo.update(&quiet_stereo, 2);
    }

    const released = 20 * @log10(@as(f32, 0.5)) - release_decibels_per_second * 0.1;

    try testing.expectApproxEqAbs(released, stereo.level, 0.01);
    try testing.expectEqual(mono.level, stereo.level);
}
