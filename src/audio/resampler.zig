const std = @import("std");

const assert = std.debug.assert;

const Resampler = @This();

decimation: [tap_count - 1]f32,
interpolation: [phase_taps - 1]f32,

pub const Design = struct {
    band: f64,
    beta: f64,
};

pub const delay_samples: u32 = @divExact(tap_count - 1, 2);
pub const fullband_samples: u32 = 480;
pub const ratio: u32 = 3;
pub const wideband_samples: u32 = @divExact(fullband_samples, ratio);
const cutoff_hz: f64 = 7500;
const design_default: Design = .{ .band = cutoff_hz / (rate_hz / 2.0), .beta = 8.41 };
const phase_taps: u32 = @divExact(tap_count, ratio);
const rate_hz: f64 = 48000;
const tap_count: u32 = 261;
const taps: [tap_count]f32 = lowpass_design(tap_count, design_default);
const phases: [ratio][phase_taps]f32 = phases_split();

comptime {
    assert(tap_count % 2 == 1);
    assert(tap_count % ratio == 0);
    assert(delay_samples == 130);
    assert(wideband_samples == 160);
}

pub fn init(resampler: *Resampler) void {
    assert(resampler.decimation.len == tap_count - 1);
    assert(resampler.interpolation.len == phase_taps - 1);

    @memset(&resampler.decimation, 0);
    @memset(&resampler.interpolation, 0);
}

pub fn down(
    resampler: *Resampler,
    fullband: *const [fullband_samples]f32,
    wideband: *[wideband_samples]f32,
) void {
    assert(@intFromPtr(fullband) != @intFromPtr(wideband));
    assert(!std.math.isNan(fullband[0]));

    const history = resampler.decimation.len;
    var work: [tap_count - 1 + fullband_samples]f32 = undefined;

    @memcpy(work[0..history], &resampler.decimation);
    @memcpy(work[history..], fullband);

    for (wideband, 0..) |*sample, index| {
        const newest = history + ratio * index;
        var sum: f32 = 0;

        for (taps, 0..) |tap, offset| sum += tap * work[newest - offset];

        sample.* = sum;
    }

    @memcpy(&resampler.decimation, work[fullband_samples..]);

    assert(!std.math.isNan(wideband[wideband_samples - 1]));
}

pub fn up(
    resampler: *Resampler,
    wideband: *const [wideband_samples]f32,
    fullband: *[fullband_samples]f32,
) void {
    assert(@intFromPtr(fullband) != @intFromPtr(wideband));
    assert(!std.math.isNan(wideband[0]));

    const history = resampler.interpolation.len;
    var work: [phase_taps - 1 + wideband_samples]f32 = undefined;

    @memcpy(work[0..history], &resampler.interpolation);
    @memcpy(work[history..], wideband);

    for (0..wideband_samples) |index| {
        const newest = history + index;

        for (phases, 0..) |phase, offset| {
            var sum: f32 = 0;

            for (phase, 0..) |tap, back| sum += tap * work[newest - back];

            fullband[ratio * index + offset] = sum;
        }
    }

    @memcpy(&resampler.interpolation, work[wideband_samples..]);

    assert(!std.math.isNan(fullband[fullband_samples - 1]));
}

pub fn lowpass_design(comptime count: u32, comptime design: Design) [count]f32 {
    comptime assert(count % 2 == 1);
    comptime assert(design.band > 0);

    @setEvalBranchQuota(400_000);

    var result: [count]f32 = undefined;
    const center: f64 = @floatFromInt(@divExact(count - 1, 2));
    const normalizer: f64 = bessel(design.beta);

    for (&result, 0..) |*tap, index| {
        const position: f64 = @as(f64, @floatFromInt(index)) - center;
        const fraction: f64 = position / center;
        const window: f64 = bessel(design.beta * @sqrt(1 - fraction * fraction)) / normalizer;

        tap.* = @floatCast(design.band * sinc(design.band * position) * window);
    }

    return result;
}

fn phases_split() [ratio][phase_taps]f32 {
    comptime assert(phase_taps * ratio == tap_count);
    comptime assert(ratio > 1);

    @setEvalBranchQuota(10_000);

    var result: [ratio][phase_taps]f32 = undefined;
    const gain: f32 = @floatFromInt(ratio);

    for (&result, 0..) |*phase, offset| {
        for (phase, 0..) |*tap, index| tap.* = gain * taps[ratio * index + offset];
    }

    return result;
}

pub fn sinc(value: f64) f64 {
    assert(!std.math.isNan(value));
    assert(@abs(value) < 1e6);

    if (value == 0) return 1;

    const angle: f64 = std.math.pi * value;
    const result: f64 = @sin(angle) / angle;

    assert(@abs(result) <= 1);

    return result;
}

pub fn bessel(value: f64) f64 {
    assert(value >= 0);
    assert(value < 32);

    const half: f64 = value / 2;
    var term: f64 = 1;
    var sum: f64 = 1;

    for (1..64) |order| {
        const factor: f64 = half / @as(f64, @floatFromInt(order));

        term *= factor * factor;
        sum += term;
    }

    assert(sum >= 1);

    return sum;
}

const testing = std.testing;

const Tone = struct {
    frequency_hz: f64,
    phase: f64,
};

fn tone_fill(frame: []f32, tone: *Tone) void {
    assert(frame.len > 0);
    assert(2 * tone.frequency_hz < rate_hz);

    const step = 2 * std.math.pi * tone.frequency_hz / rate_hz;

    for (frame) |*sample| {
        sample.* = @floatCast(@sin(tone.phase));
        tone.phase += step;
    }
}

fn wideband_rms(frequency_hz: f64) !f64 {
    assert(frequency_hz > 0);
    assert(2 * frequency_hz < rate_hz);

    var resampler: Resampler = undefined;
    var tone: Tone = .{ .frequency_hz = frequency_hz, .phase = 0.3 };
    var fullband: [fullband_samples]f32 = undefined;
    var wideband: [wideband_samples]f32 = undefined;
    var energy: f64 = 0;
    var count: u32 = 0;

    resampler.init();

    for (0..24) |frame| {
        tone_fill(&fullband, &tone);
        resampler.down(&fullband, &wideband);

        if (frame < 4) continue;

        for (wideband) |sample| energy += sample * sample;

        count += wideband_samples;
    }

    const samples: f64 = @floatFromInt(count);
    const result: f64 = @sqrt(energy / samples);

    assert(result >= 0);

    return result;
}

test Resampler {
    var resampler: Resampler = undefined;
    var fullband: [fullband_samples]f32 = @splat(0.25);
    var wideband: [wideband_samples]f32 = undefined;

    resampler.init();

    for (0..2) |_| resampler.down(&fullband, &wideband);
    for (0..2) |_| resampler.up(&wideband, &fullband);

    try testing.expectApproxEqAbs(@as(f32, 0.25), wideband[wideband_samples - 1], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0.25), fullband[fullband_samples - 1], 1e-4);
}

test "a sine sweep above 8 kHz leaves the wideband output at least 80 dB down" {
    const amplitude_rms: f64 = 1.0 / @sqrt(2.0);
    var frequency_hz: f64 = 8000;
    var loudest_db: f64 = -1000;

    while (frequency_hz < 23900) : (frequency_hz += 97) {
        const rms = try wideband_rms(frequency_hz);

        loudest_db = @max(loudest_db, 20 * @log10(rms / amplitude_rms));
    }

    try testing.expect(loudest_db < -80);
}

test "a sine sweep below 7 kHz reaches the wideband output within a hundredth of a decibel" {
    const amplitude_rms: f64 = 1.0 / @sqrt(2.0);
    var frequency_hz: f64 = 50;

    while (frequency_hz < 7000) : (frequency_hz += 205) {
        const rms = try wideband_rms(frequency_hz);
        const gain_db = 20 * @log10(rms / amplitude_rms);

        try testing.expect(@abs(gain_db) < 0.01);
    }
}

test "down then up returns a band-limited signal delayed by twice the filter delay" {
    var resampler: Resampler = undefined;
    var tone: Tone = .{ .frequency_hz = 1234, .phase = 0 };
    var input: [12 * fullband_samples]f32 = undefined;
    var output: [12 * fullband_samples]f32 = undefined;
    var wideband: [wideband_samples]f32 = undefined;

    resampler.init();
    tone_fill(&input, &tone);

    for (0..12) |frame| {
        const span = frame * fullband_samples;

        resampler.down(input[span..][0..fullband_samples], &wideband);
        resampler.up(&wideband, output[span..][0..fullband_samples]);
    }

    const delay = 2 * delay_samples;

    for (4 * fullband_samples..12 * fullband_samples) |index| {
        try testing.expectApproxEqAbs(input[index - delay], output[index], 2e-4);
    }
}

test "the taps are symmetric and pass a constant with unit gain" {
    var sum: f64 = 0;

    for (taps, 0..) |tap, index| {
        try testing.expectEqual(tap, taps[tap_count - 1 - index]);

        sum += tap;
    }

    try testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-4);

    for (phases) |phase| {
        var phase_sum: f64 = 0;

        for (phase) |tap| phase_sum += tap;

        try testing.expectApproxEqAbs(@as(f64, 1), phase_sum, 1e-3);
    }
}
