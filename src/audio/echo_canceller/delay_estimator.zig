const std = @import("std");

const denoise = @import("../denoise.zig");

const Complex = denoise.fft.Complex;
const Fft = denoise.fft.FftType(transform_size);
const assert = std.debug.assert;

const DelayEstimator = @This();

accumulated: [Fft.bins]Complex,
confidence: f32,
correlation: [Fft.size]f32,
fft: Fft,
locked: bool,
microphone: [window_samples]f32,
padded: [Fft.size]f32,
reference: [window_samples]f32,
rms_max: f32,
samples_seen: u64,
shift: u32,
spectrum_microphone: [Fft.bins]Complex,
spectrum_reference: [Fft.bins]Complex,
workspace: Fft.Workspace,

pub const Block = struct {
    microphone: *const [block_samples]f32,
    reference: *const [block_samples]f32,
};

pub const block_samples: u32 = 128;
pub const lag_max: u32 = 16384;
pub const lock_samples: u64 = 56000;
pub const update_samples: u32 = 8000;
pub const window_samples: u32 = 16384;
const confidence_threshold: f32 = 8;
const gate_db: f32 = 26;
const magnitude_floor: f32 = 1e-9;
const rms_floor: f32 = 1e-12;
const transform_size: u32 = 32768;

comptime {
    assert(window_samples % block_samples == 0);
    assert(lag_max <= transform_size);
    assert(2 * window_samples == transform_size);
    assert(update_samples > block_samples);
}

pub fn init(estimator: *DelayEstimator) void {
    assert(estimator.microphone.len == window_samples);
    assert(estimator.reference.len == window_samples);

    estimator.fft.init();
    estimator.reset();
}

pub fn reset(estimator: *DelayEstimator) void {
    assert(estimator.accumulated.len == Fft.bins);
    assert(estimator.fft.bitrev[0] == 0);

    @memset(&estimator.accumulated, .{ .imaginary = 0, .real = 0 });
    @memset(&estimator.microphone, 0);
    @memset(&estimator.reference, 0);
    estimator.confidence = 0;
    estimator.locked = false;
    estimator.rms_max = rms_floor;
    estimator.samples_seen = 0;
    estimator.shift = 0;

    assert(!estimator.locked);
}

pub fn push(estimator: *DelayEstimator, block: Block) void {
    assert(estimator.samples_seen % block_samples == 0);
    assert(estimator.shift < lag_max);

    const keep = window_samples - block_samples;
    const microphone = &estimator.microphone;
    const reference = &estimator.reference;

    std.mem.copyForwards(f32, microphone[0..keep], microphone[block_samples..]);
    std.mem.copyForwards(f32, reference[0..keep], reference[block_samples..]);
    @memcpy(microphone[keep..], block.microphone);
    @memcpy(reference[keep..], block.reference);

    estimator.samples_seen += block_samples;

    if (estimator.samples_seen < window_samples) return;
    if ((estimator.samples_seen - window_samples) % update_samples >= block_samples) return;

    estimator.update();
}

fn update(estimator: *DelayEstimator) void {
    assert(estimator.samples_seen >= window_samples);
    assert(estimator.rms_max >= rms_floor);

    if (estimator.locked) return;

    var energy: f32 = 0;

    for (estimator.reference) |sample| energy += sample * sample;

    const count: f32 = @floatFromInt(window_samples);
    const rms: f32 = @sqrt(energy / count);
    const gate_exponent: f32 = -gate_db / 20.0;
    const gate: f32 = std.math.pow(f32, 10, gate_exponent);

    estimator.rms_max = @max(estimator.rms_max, rms);

    if (rms > estimator.rms_max * gate) {
        estimator.accumulate();
        estimator.correlate();
    }

    if (estimator.confidence <= confidence_threshold) return;
    if (estimator.samples_seen < lock_samples) return;

    estimator.locked = true;
}

fn accumulate(estimator: *DelayEstimator) void {
    assert(estimator.padded.len == 2 * window_samples);
    assert(estimator.spectrum_reference.len == Fft.bins);

    const fft = &estimator.fft;

    @memcpy(estimator.padded[0..window_samples], &estimator.reference);
    @memset(estimator.padded[window_samples..], 0);
    fft.real_forward(&estimator.workspace, &estimator.padded, &estimator.spectrum_reference);

    @memcpy(estimator.padded[0..window_samples], &estimator.microphone);
    @memset(estimator.padded[window_samples..], 0);
    fft.real_forward(&estimator.workspace, &estimator.padded, &estimator.spectrum_microphone);

    for (
        &estimator.accumulated,
        estimator.spectrum_microphone,
        estimator.spectrum_reference,
    ) |*sum, desired, far| {
        const real: f32 = desired.real * far.real + desired.imaginary * far.imaginary;
        const imaginary: f32 = desired.imaginary * far.real - desired.real * far.imaginary;
        const magnitude: f32 = @sqrt(real * real + imaginary * imaginary) + magnitude_floor;

        sum.real += real / magnitude;
        sum.imaginary += imaginary / magnitude;
    }

    assert(!std.math.isNan(estimator.accumulated[0].real));
}

fn correlate(estimator: *DelayEstimator) void {
    assert(estimator.correlation.len == transform_size);
    assert(lag_max <= estimator.correlation.len);

    const fft = &estimator.fft;

    fft.real_inverse(&estimator.workspace, &estimator.accumulated, &estimator.correlation);

    var best: u32 = 0;
    var peak: f32 = estimator.correlation[0];
    var magnitude_sum: f32 = 0;

    for (estimator.correlation[0..lag_max], 0..) |value, lag| {
        if (value > peak) {
            peak = value;
            best = @intCast(lag);
        }

        magnitude_sum += @abs(value);
    }

    const lag_count: f32 = @floatFromInt(lag_max);
    const mean: f32 = magnitude_sum / lag_count;

    estimator.confidence = peak / (mean + rms_floor);
    estimator.shift = if (estimator.confidence > confidence_threshold) shift_of(best) else 0;

    assert(estimator.shift < lag_max);
}

fn shift_of(lag: u32) u32 {
    assert(lag < lag_max);
    assert(block_samples > 0);

    if (lag < block_samples) return 0;

    const result = @divFloor(lag - block_samples, block_samples) * block_samples;

    assert(result % block_samples == 0);
    assert(result <= lag);

    return result;
}

const testing = std.testing;

test DelayEstimator {
    const estimator = try testing.allocator.create(DelayEstimator);
    defer testing.allocator.destroy(estimator);

    var prng = std.Random.DefaultPrng.init(0x6763632d70686174);
    const random = prng.random();
    const delay: u32 = 1000;
    var history: [delay + block_samples]f32 = @splat(0);
    var microphone: [block_samples]f32 = undefined;
    var reference: [block_samples]f32 = undefined;

    estimator.init();

    for (0..@divExact(window_samples, block_samples)) |_| {
        std.mem.copyForwards(f32, history[0..delay], history[block_samples..]);

        for (history[delay..], &reference) |*stored, *sample| {
            sample.* = random.float(f32) - 0.5;
            stored.* = sample.*;
        }

        for (&microphone, history[0..block_samples]) |*sample, earlier| sample.* = 0.5 * earlier;

        estimator.push(.{ .microphone = &microphone, .reference = &reference });
    }

    try testing.expect(estimator.confidence > confidence_threshold);
    try testing.expectEqual(shift_of(delay), estimator.shift);
    try testing.expectEqual(@as(u32, 768), estimator.shift);
    try testing.expect(!estimator.locked);
}

test "a lag shorter than one block needs no shift, and a longer one keeps a block of lead" {
    try testing.expectEqual(@as(u32, 0), shift_of(0));
    try testing.expectEqual(@as(u32, 0), shift_of(block_samples - 1));
    try testing.expectEqual(@as(u32, 0), shift_of(2 * block_samples - 1));
    try testing.expectEqual(@as(u32, block_samples), shift_of(2 * block_samples));
    try testing.expectEqual(@as(u32, 2816), shift_of(3000));
}

test "a silent reference never moves the estimate" {
    const estimator = try testing.allocator.create(DelayEstimator);
    defer testing.allocator.destroy(estimator);

    var prng = std.Random.DefaultPrng.init(0x73696c656e74);
    const random = prng.random();
    const silence: [block_samples]f32 = @splat(0);
    var microphone: [block_samples]f32 = undefined;

    estimator.init();

    for (0..3 * @divExact(window_samples, block_samples)) |_| {
        for (&microphone) |*sample| sample.* = random.float(f32) - 0.5;

        estimator.push(.{ .microphone = &microphone, .reference = &silence });
    }

    try testing.expectEqual(@as(u32, 0), estimator.shift);
    try testing.expectEqual(@as(f32, 0), estimator.confidence);
    try testing.expect(!estimator.locked);
}
