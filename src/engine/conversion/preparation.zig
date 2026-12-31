const std = @import("std");

const assert = std.debug.assert;

pub const hop: u32 = 1280;
pub const loud_floor: f64 = 0.01;
pub const rate: u32 = 16_000;
pub const voiced_least: u32 = 10;
const cutoff: f64 = 40;
const flush_level: f64 = 1e-15;
const gain_high: f64 = 10;
const gain_low: f64 = 0.1;
const quality: f64 = 0.707;
const quiet_peak: f64 = 0.1;
const quiet_floor: f64 = 1e-3;
const target: f64 = 0.2;

const Biquad = struct {
    feedback_first: f64,
    feedback_second: f64,
    forward: [3]f64,
    gain: f64,
};

pub const Buffers = struct {
    magnitudes: []f64,
    samples: []f64,
};

pub const Highpass = struct {
    biquad: Biquad,
    inputs: [2]f64,
    outputs: [2]f64,

    pub fn init(highpass: *Highpass) void {
        assert(highpass.inputs.len == 2);
        assert(highpass.outputs.len == 2);

        highpass.biquad = biquad_of();
        highpass.inputs = @splat(0);
        highpass.outputs = @splat(0);
    }

    pub fn process(highpass: *Highpass, input: f64) f64 {
        assert(!std.math.isNan(input));
        assert(highpass.biquad.gain > 1);

        const biquad = &highpass.biquad;
        const inputs = &highpass.inputs;
        const outputs = &highpass.outputs;
        const history = biquad.forward[2] * inputs[1] + biquad.forward[1] * inputs[0];
        const scaled = (history + biquad.forward[0] * input) / biquad.gain;
        const echo = outputs[1] * biquad.feedback_second;
        const value = scaled - echo - outputs[0] * biquad.feedback_first;

        inputs[1] = inputs[0];
        inputs[0] = input;
        outputs[1] = outputs[0];
        outputs[0] = value;

        return std.math.clamp(value, -1, 1);
    }

    pub fn flush(highpass: *Highpass) void {
        const residue_before = highpass.residue();

        assert(std.math.isFinite(residue_before));

        if (residue_before >= flush_level) return;

        highpass.inputs = @splat(0);
        highpass.outputs = @splat(0);

        assert(highpass.residue() == 0);
    }

    pub fn residue(highpass: *const Highpass) f64 {
        assert(!std.math.isNan(highpass.outputs[0]));
        assert(!std.math.isNan(highpass.outputs[1]));

        const inputs = @abs(highpass.inputs[0]) + @abs(highpass.inputs[1]);
        const outputs = @abs(highpass.outputs[0]) + @abs(highpass.outputs[1]);
        const result = inputs + outputs;

        assert(result >= 0);

        return result;
    }
};

pub fn prepared_length(count: u32) u32 {
    assert(count > 0);
    assert(count <= std.math.maxInt(u32) - hop);

    const result = @divFloor(count + hop - 1, hop) * hop;

    assert(result >= count);

    return result;
}

pub fn prepare(buffers: *const Buffers, output: []f32) void {
    assert(buffers.samples.len == buffers.magnitudes.len);
    assert(output.len == prepared_length(@intCast(buffers.samples.len)));

    const samples = buffers.samples;

    volume_normalize(buffers);
    highpass_apply(samples);

    for (output[0..samples.len], samples) |*value, sample| value.* = @floatCast(sample);

    @memset(output[samples.len..], 0);
}

fn volume_normalize(buffers: *const Buffers) void {
    assert(buffers.samples.len == buffers.magnitudes.len);
    assert(buffers.samples.len > 0);

    const magnitudes = buffers.magnitudes;
    const samples = buffers.samples;

    for (magnitudes, samples) |*magnitude, sample| magnitude.* = @abs(sample);

    std.mem.sortUnstable(f64, magnitudes, {}, std.sort.asc(f64));

    const largest = magnitudes[magnitudes.len - 1];

    if (largest < quiet_peak) {
        const divisor: f64 = @max(largest, quiet_floor);

        for (samples) |*sample| {
            const value: f64 = sample.*;

            sample.* = value / divisor * quiet_peak;
        }
    }

    const first = loud_first(magnitudes);
    const voiced = magnitudes[first..];

    if (voiced.len <= voiced_least) return;

    const count: f64 = @floatFromInt(voiced.len);
    const low: u32 = @intFromFloat(@floor(0.9 * count));
    const high: u32 = @intFromFloat(@floor(0.99 * count));

    assert(low < high);

    var sum: f64 = 0;

    for (voiced[low..high]) |magnitude| sum += magnitude;

    const volume: f64 = sum / @as(f64, @floatFromInt(high - low));
    const gain = gain_of(volume);
    var peak: f64 = 0;

    for (samples) |*sample| {
        sample.* *= gain;
        peak = @max(peak, @abs(sample.*));
    }

    if (peak <= 1) return;

    for (samples) |*sample| sample.* /= peak;
}

pub fn gain_of(volume: f64) f64 {
    assert(volume > 0);
    assert(gain_low < gain_high);

    const result = std.math.clamp(target / volume, gain_low, gain_high);

    assert(result >= gain_low);

    return result;
}

fn loud_first(magnitudes: []const f64) u32 {
    assert(magnitudes.len > 0);
    assert(magnitudes[0] <= magnitudes[magnitudes.len - 1]);

    var first: u32 = @intCast(magnitudes.len);

    for (magnitudes, 0..) |magnitude, index| {
        if (magnitude > loud_floor) {
            first = @intCast(index);
            break;
        }
    }

    assert(first <= magnitudes.len);

    return first;
}

fn biquad_of() Biquad {
    assert(cutoff < @as(f64, @floatFromInt(rate)) / 2);
    assert(quality > 0);

    const turn: f64 = 2 * std.math.pi;
    const omega: f64 = turn * cutoff / @as(f64, @floatFromInt(rate));
    const cosine: f64 = @cos(omega);
    const sine: f64 = @sin(omega);
    const alpha: f64 = sine / 2.0 / quality;
    const edge: f64 = (1 + cosine) / 2.0;
    const gain: f64 = 1 + alpha;

    return .{
        .feedback_first = -2 * cosine / gain,
        .feedback_second = (1 - alpha) / gain,
        .forward = .{ edge, -1 - cosine, edge },
        .gain = gain,
    };
}

fn highpass_apply(samples: []f64) void {
    assert(samples.len > 0);
    assert(samples.len <= std.math.maxInt(u32));

    var filter: Highpass = undefined;

    filter.init();

    for (samples) |*sample| sample.* = filter.process(sample.*);
}

const testing = std.testing;

test "a high-pass left in silence flushes to exact zero, where an unflushed one holds a subnormal" {
    var flushed: Highpass = undefined;
    var kept: Highpass = undefined;

    flushed.init();
    kept.init();

    _ = flushed.process(1);
    _ = kept.process(1);

    for (0..100) |_| {
        for (0..hop) |_| {
            _ = flushed.process(0);
            _ = kept.process(0);
        }

        flushed.flush();

        const left = flushed.residue();

        try testing.expect(left == 0 or left >= flush_level);
    }

    try testing.expectEqual(@as(f64, 0), flushed.residue());
    try testing.expect(kept.residue() > 0);
    try testing.expect(kept.residue() < std.math.floatMin(f64));
}
