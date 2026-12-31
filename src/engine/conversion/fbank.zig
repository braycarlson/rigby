const std = @import("std");

const audio = @import("../../audio.zig");

const assert = std.debug.assert;

const Fbank = @This();

banks: [bins][spectrum]f32,
transform: Fft,
window: [frame_length]f32,

const Fft = audio.denoise.fft.FftType(points);

pub const Workspace = struct {
    frame: [frame_length]f32,
    powers: [spectrum]f32,
    transform: Fft.Workspace,
};

pub const bins: u32 = 80;
pub const frame_length: u32 = 400;
pub const shift: u32 = 160;
const energy_floor: f32 = std.math.floatEps(f32);
const frequency_high: f32 = 8000;
const frequency_low: f32 = 20;
const mel_break: f32 = 700;
const mel_scale: f32 = 1127;
const points: u32 = 512;
const preemphasis: f32 = 0.97;
const rate: f32 = 16_000;
const spectrum: u32 = Fft.bins;
const window_power: f32 = 0.85;

comptime {
    assert(spectrum == @divExact(points, 2) + 1);
    assert(frame_length <= points);
}

pub fn frames_of(samples: u32) u32 {
    assert(samples >= frame_length);
    assert(shift > 0);

    return 1 + @divFloor(samples - frame_length, shift);
}

pub fn init(fbank: *Fbank) void {
    assert(fbank.banks.len == bins);
    assert(fbank.window.len == frame_length);

    fbank.transform.init();

    const last: f32 = @floatFromInt(frame_length - 1);
    const step: f32 = @floatCast(2.0 * std.math.pi / @as(f64, last));

    for (&fbank.window, 0..) |*weight, index| {
        const position: f32 = @floatFromInt(index);
        const hann = 0.5 - 0.5 * @cos(position * step);

        weight.* = std.math.pow(f32, hann, window_power);
    }

    banks_fill(&fbank.banks);
}

pub fn compute(
    fbank: *const Fbank,
    samples: []const f32,
    workspace: *Workspace,
    output: []f32,
) void {
    assert(samples.len >= frame_length);
    assert(output.len == frames_of(@intCast(samples.len)) * bins);

    const count = frames_of(@intCast(samples.len));

    for (0..count) |frame_index| {
        const frame: u32 = @intCast(frame_index);
        const source = samples[frame * shift ..][0..frame_length];

        fbank.powers_fill(source, workspace);

        for (fbank.banks, 0..) |bank, bin| {
            var sum: f32 = 0;

            for (bank, workspace.powers) |weight, power| sum += weight * power;

            output[frame * bins + bin] = @log(@max(sum, energy_floor));
        }
    }

    means_remove(output, count);
}

fn powers_fill(fbank: *const Fbank, source: []const f32, workspace: *Workspace) void {
    assert(source.len == frame_length);
    assert(workspace.powers.len == spectrum);

    var total: f32 = 0;

    for (source) |sample| total += sample;

    const mean = total / @as(f32, frame_length);
    const frame = &workspace.frame;

    for (frame, source) |*value, sample| value.* = sample - mean;

    var previous = frame[0];

    for (frame, fbank.window) |*value, weight| {
        const current = value.*;

        value.* = (current - preemphasis * previous) * weight;
        previous = current;
    }

    const input = &workspace.transform.input;
    const output = &workspace.transform.output;

    for (input, 0..) |*value, index| {
        const real = if (index < frame_length) frame[index] else 0;

        value.* = .{ .imaginary = 0, .real = real };
    }

    fbank.transform.forward(input, output);

    const scale: f32 = @floatFromInt(points * points);

    for (&workspace.powers, output[0..spectrum]) |*power, bin| {
        power.* = (bin.real * bin.real + bin.imaginary * bin.imaginary) * scale;
    }
}

fn means_remove(output: []f32, count: u32) void {
    assert(output.len == count * bins);
    assert(count > 0);

    for (0..bins) |bin| {
        var total: f64 = 0;

        for (0..count) |frame| total += output[frame * bins + bin];

        const mean: f32 = @floatCast(total / @as(f64, @floatFromInt(count)));

        for (0..count) |frame| output[frame * bins + bin] -= mean;
    }
}

fn mel_of(frequency: f32) f32 {
    assert(frequency >= 0);
    assert(frequency <= frequency_high);

    return mel_scale * @log(1.0 + frequency / mel_break);
}

fn banks_fill(banks: *[bins][spectrum]f32) void {
    assert(banks.len == bins);
    assert(frequency_low < frequency_high);

    const low: f64 = 1127.0 * @log(1.0 + @as(f64, frequency_low) / 700.0);
    const high: f64 = 1127.0 * @log(1.0 + @as(f64, frequency_high) / 700.0);
    const delta: f32 = @floatCast((high - low) / @as(f64, bins + 1));
    const base: f32 = @floatCast(low);
    const width: f32 = rate / @as(f32, points);

    for (banks, 0..) |*bank, index| {
        const position: f32 = @floatFromInt(index);
        const left = base + position * delta;
        const center = base + (position + 1.0) * delta;
        const right = base + (position + 2.0) * delta;

        const rise: f32 = center - left;
        const fall: f32 = right - center;

        for (bank[0 .. spectrum - 1], 0..) |*weight, bin| {
            const mel: f32 = mel_of(width * @as(f32, @floatFromInt(bin)));
            const above: f32 = mel - left;
            const below: f32 = right - mel;
            const rising = above / rise;
            const falling = below / fall;

            weight.* = @max(0, @min(rising, falling));
        }

        bank[spectrum - 1] = 0;
    }
}

const fixtures = @import("../../testing/conversion_fixtures.zig");
const preparation = @import("preparation.zig");
const testing = std.testing;

test "the fbank of the prepared clip matches torchaudio's Kaldi fbank" {
    const allocator = testing.allocator;
    const length = preparation.prepared_length(fixtures.clip_samples);

    const raw = try allocator.alloc(f64, fixtures.clip_samples);
    defer allocator.free(raw);

    const magnitudes = try allocator.alloc(f64, fixtures.clip_samples);
    defer allocator.free(magnitudes);

    const samples = try allocator.alloc(f32, length);
    defer allocator.free(samples);

    const fbank = try allocator.create(Fbank);
    defer allocator.destroy(fbank);

    const workspace = try allocator.create(Workspace);
    defer allocator.destroy(workspace);

    for (raw, 0..) |*sample, index| sample.* = fixtures.clip_sample(@intCast(index));

    preparation.prepare(&.{ .magnitudes = magnitudes, .samples = raw }, samples);
    fbank.init();

    const output = try allocator.alloc(f32, frames_of(length) * bins);
    defer allocator.free(output);

    fbank.compute(samples, workspace, output);

    const expected = fixtures.clip(.fbank);
    var range: f32 = 0;
    var worst: f32 = 0;

    try testing.expectEqual(expected.size, @as(u32, @intCast(output.len)));

    for (0..expected.values.len) |sample| range = @max(range, @abs(expected.at(@intCast(sample))));

    for (0..expected.values.len) |sample| {
        const want = expected.at(@intCast(sample));

        worst = @max(worst, @abs(output[sample * expected.stride] - want));
    }

    try testing.expect(worst / range <= 3e-4);
}
