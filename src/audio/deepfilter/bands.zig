const std = @import("std");

const denoise = @import("../denoise.zig");

const Transform = @import("transform.zig");

const Complex = denoise.fft.Complex;
const assert = std.debug.assert;

pub const Normalization = struct {
    levels: [count]f32,
    magnitudes: [filter_bins]f32,

    pub fn reset(normalization: *Normalization) void {
        assert(normalization.levels.len == count);
        assert(normalization.magnitudes.len == filter_bins);

        const levels: Ends = .{ .first = level_first, .last = level_last };
        const magnitudes: Ends = .{ .first = magnitude_first, .last = magnitude_last };

        spaced_fill(&normalization.levels, levels);
        spaced_fill(&normalization.magnitudes, magnitudes);
    }
};

const Ends = struct {
    first: f32,
    last: f32,
};

pub const count: u32 = 32;
pub const filter_bins: u32 = 96;
const bins_min: i32 = 2;
const decibel_floor: f32 = 1e-10;
const level_first: f32 = -60;
const level_last: f32 = -90;
const level_scale: f32 = 40;
const magnitude_first: f32 = 0.001;
const magnitude_last: f32 = 0.0001;
const sample_rate: u32 = 48000;
const smoothing: f32 = 0.99;
const smoothing_seconds: f64 = 1;
const widths = widths_compute();

comptime {
    assert(smoothing_derived() == smoothing);
    assert(filter_bins < Transform.bins);
}

fn smoothing_derived() f32 {
    assert(Transform.hop_size > 0);
    assert(smoothing_seconds > 0);

    const hop: f64 = @floatFromInt(Transform.hop_size);
    const rate: f64 = @floatFromInt(sample_rate);
    const decay: f64 = hop / rate / smoothing_seconds;
    const thousandths: f64 = @round(@exp(-decay) * 1000);
    const thousand: f64 = 1000;
    const result: f32 = @floatCast(thousandths / thousand);

    assert(result < 1);

    return result;
}

fn spaced_fill(values: []f32, ends: Ends) void {
    assert(values.len > 1);
    assert(ends.first != ends.last);

    const intervals: f32 = @floatFromInt(values.len - 1);
    const step = (ends.last - ends.first) / intervals;

    for (values, 0..) |*value, index| {
        const position: f32 = @floatFromInt(index);

        value.* = ends.first + position * step;
    }
}

fn erb_of(frequency: f32) f32 {
    assert(frequency >= 0);
    assert(frequency <= @as(f32, @floatFromInt(sample_rate)));

    return 9.265 * std.math.log1p(frequency / (24.7 * 9.265));
}

fn frequency_of(erb: f32) f32 {
    assert(erb >= 0);
    assert(erb < 64);

    return 24.7 * 9.265 * (@exp(erb / 9.265) - 1);
}

fn widths_compute() [count]u16 {
    @setEvalBranchQuota(100_000);

    const nyquist: f32 = @floatFromInt(@divExact(sample_rate, 2));
    const rate: f32 = @floatFromInt(sample_rate);
    const size: f32 = @floatFromInt(Transform.fft_size);
    const bin_width: f32 = rate / size;
    const erb_low: f32 = erb_of(0);
    const band_count: f32 = @floatFromInt(count);
    const step: f32 = (erb_of(nyquist) - erb_low) / band_count;
    var result: [count]u16 = undefined;
    var previous: i32 = 0;
    var over: i32 = 0;
    var total: u32 = 0;

    for (&result, 1..) |*width, band| {
        const frequency = frequency_of(erb_low + @as(f32, @floatFromInt(band)) * step);
        const edge: i32 = @intFromFloat(@round(frequency / bin_width));
        const span = edge - previous - over;

        over = if (span < bins_min) bins_min - span else 0;
        width.* = @intCast(@max(span, bins_min));
        previous = edge;
        total += width.*;
    }

    result[count - 1] += 1;
    total += 1;

    assert(total >= Transform.bins);

    result[count - 1] -= @intCast(total - Transform.bins);

    return result;
}

pub fn erb_features(
    normalization: *Normalization,
    spectrum: *const [Transform.bins]Complex,
    features: *[count]f32,
) void {
    assert(features.len == count);
    assert(spectrum.len == Transform.bins);

    var first: u32 = 0;

    for (widths, features, &normalization.levels) |width, *feature, *level| {
        const span: f32 = @floatFromInt(width);
        const scale: f32 = 1 / span;
        var power: f32 = 0;

        for (spectrum[first..][0..width]) |bin| {
            power += (bin.real * bin.real + bin.imaginary * bin.imaginary) * scale;
        }

        const decibels: f32 = @log10(power + decibel_floor) * 10;

        level.* = decibels * (1 - smoothing) + level.* * smoothing;

        const centered: f32 = decibels - level.*;

        feature.* = centered / level_scale;
        first += width;
    }

    assert(first == Transform.bins);
}

pub fn spectrum_features(
    normalization: *Normalization,
    spectrum: *const [Transform.bins]Complex,
    features: *[2 * filter_bins]f32,
) void {
    assert(features.len == 2 * filter_bins);
    assert(spectrum.len == Transform.bins);

    const real = features[0..filter_bins];
    const imaginary = features[filter_bins..];

    for (spectrum[0..filter_bins], &normalization.magnitudes, 0..) |bin, *magnitude, index| {
        const length = std.math.hypot(bin.real, bin.imaginary);

        magnitude.* = length * (1 - smoothing) + magnitude.* * smoothing;

        const root: f32 = @sqrt(magnitude.*);

        real[index] = bin.real / root;
        imaginary[index] = bin.imaginary / root;
    }
}

pub fn gains_apply(gains: *const [count]f32, spectrum: *[Transform.bins]Complex) void {
    assert(gains.len == count);
    assert(spectrum.len == Transform.bins);

    var first: u32 = 0;

    for (widths, gains) |width, gain| {
        for (spectrum[first..][0..width]) |*bin| {
            bin.real *= gain;
            bin.imaginary *= gain;
        }

        first += width;
    }

    assert(first == Transform.bins);
}

const testing = std.testing;

const Speech = @import("../../testing/speech.zig");

const half_epsilon: f32 = 1.0 / 2048.0;
const reference_features = @embedFile("fixtures/features.f16");
const reference_widths = @embedFile("fixtures/erb_widths.bin");
const tolerance: f32 = 1e-5;

comptime {
    assert(reference_widths.len == count * 2);
}

test "the band widths and edges match the reference filter bank" {
    var edge: u32 = 0;
    var edge_reference: u32 = 0;

    for (widths, 0..) |width, band| {
        const expected = std.mem.readInt(u16, reference_widths[band * 2 ..][0..2], .little);

        edge += width;
        edge_reference += expected;

        try testing.expectEqual(expected, width);
        try testing.expectEqual(edge_reference, edge);
        try testing.expect(width >= bins_min);
    }

    try testing.expectEqual(Transform.bins, edge);
}

test "the features match the reference on the synthetic signal" {
    const transform = try testing.allocator.create(Transform);
    defer testing.allocator.destroy(transform);

    const frame_count: u32 = @divExact(Speech.sample_count, Transform.hop_size) + 2;
    const feature_count = count + 2 * filter_bins;
    var normalization: Normalization = undefined;
    var speech: Speech = undefined;
    var frame: [Transform.hop_size]f32 = undefined;
    var spectrum: [Transform.bins]Complex = undefined;
    var features: [feature_count]f32 = undefined;
    var excess_max: f32 = -1;

    assert(reference_features.len == frame_count * feature_count * 2);

    transform.init();
    normalization.reset();
    speech.init();

    for (0..frame_count) |frame_index| {
        speech_frame(&speech, &frame);
        transform.analyze(&frame, &spectrum);
        erb_features(&normalization, &spectrum, features[0..count]);
        spectrum_features(&normalization, &spectrum, features[count..]);

        const base = frame_index * feature_count;

        for (features, 0..) |value, index| {
            const expected = half_at(reference_features, base + index);
            const bound = half_epsilon * @abs(expected) + tolerance;

            excess_max = @max(excess_max, @abs(value - expected) - bound);
        }
    }

    try testing.expect(excess_max <= 0);
}

fn speech_frame(speech: *Speech, frame: *[Transform.hop_size]f32) void {
    assert(frame.len == Transform.hop_size);
    assert(speech.sample_index <= Speech.sample_count);

    for (frame) |*sample| {
        if (speech.sample_index == Speech.sample_count) {
            sample.* = 0;
        } else {
            const value: f32 = @floatFromInt(speech.next());

            sample.* = value / 32768;
        }
    }
}

fn half_at(bytes: []const u8, index: usize) f32 {
    assert(index * 2 + 2 <= bytes.len);
    assert(bytes.len % 2 == 0);

    const bits = std.mem.readInt(u16, bytes[index * 2 ..][0..2], .little);
    const value: f16 = @bitCast(bits);

    assert(std.math.isFinite(value));

    return value;
}
