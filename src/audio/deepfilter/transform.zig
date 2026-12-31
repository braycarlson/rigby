const std = @import("std");

const denoise = @import("../denoise.zig");

const Complex = denoise.fft.Complex;
const Fft = denoise.fft.FftType(fft_size);
const assert = std.debug.assert;

const Transform = @This();

analysis: [hop_size]f32,
fft: Fft,
spectrum: [fft_size]Complex,
synthesis: [hop_size]f32,
transformed: [fft_size]Complex,
window: [fft_size]f32,

pub const bins: u32 = @divExact(fft_size, 2) + 1;
pub const fft_size: u32 = 960;
pub const hop_size: u32 = 480;

comptime {
    assert(Fft.size == fft_size);
    assert(fft_size == 2 * hop_size);
}

pub fn init(transform: *Transform) void {
    assert(transform.window.len == fft_size);
    assert(hop_size > 0);

    const half: f64 = @floatFromInt(hop_size);

    for (&transform.window, 0..) |*weight, index| {
        const position: f64 = @floatFromInt(index);
        const inner = @sin(0.5 * std.math.pi * (position + 0.5) / half);

        weight.* = @floatCast(@sin(0.5 * std.math.pi * inner * inner));
    }

    transform.fft.init();
    transform.reset();

    assert(transform.window[0] > 0);
}

pub fn reset(transform: *Transform) void {
    assert(transform.analysis.len == hop_size);
    assert(transform.synthesis.len == hop_size);

    @memset(&transform.analysis, 0);
    @memset(&transform.synthesis, 0);
}

pub fn analyze(
    transform: *Transform,
    frame: *const [hop_size]f32,
    spectrum: *[bins]Complex,
) void {
    assert(transform.window[0] > 0);
    assert(spectrum.len == bins);

    const earlier = transform.spectrum[0..hop_size];
    const later = transform.spectrum[hop_size..];

    for (earlier, transform.analysis, transform.window[0..hop_size]) |*value, sample, weight| {
        value.* = .{ .imaginary = 0, .real = sample * weight };
    }

    for (later, frame, transform.window[hop_size..]) |*value, sample, weight| {
        value.* = .{ .imaginary = 0, .real = sample * weight };
    }

    @memcpy(&transform.analysis, frame);
    transform.fft.forward(&transform.spectrum, &transform.transformed);
    @memcpy(spectrum, transform.transformed[0..bins]);

    assert(!std.math.isNan(spectrum[0].real));
}

pub fn synthesize(
    transform: *Transform,
    spectrum: *const [bins]Complex,
    frame: *[hop_size]f32,
) void {
    assert(transform.window[0] > 0);
    assert(frame.len == hop_size);

    const size: f32 = @floatFromInt(fft_size);

    @memcpy(transform.spectrum[0..bins], spectrum);

    for (bins..fft_size) |index| {
        const mirror = spectrum[fft_size - index];

        transform.spectrum[index] = .{ .imaginary = -mirror.imaginary, .real = mirror.real };
    }

    transform.fft.forward(&transform.spectrum, &transform.transformed);

    for (frame, transform.synthesis, 0..) |*sample, overlap, index| {
        const value = size * transform.transformed[(fft_size - index) % fft_size].real;

        sample.* = value * transform.window[index] + overlap;
    }

    for (&transform.synthesis, hop_size..) |*overlap, index| {
        const value = size * transform.transformed[fft_size - index].real;

        overlap.* = value * transform.window[index];
    }

    assert(!std.math.isNan(frame[0]));
}

const testing = std.testing;

test "analysis then synthesis returns the input one hop later" {
    const transform = try testing.allocator.create(Transform);
    defer testing.allocator.destroy(transform);

    var prng = std.Random.DefaultPrng.init(0x73746674);
    const random = prng.random();
    var frames: [6][hop_size]f32 = undefined;
    var spectrum: [bins]Complex = undefined;
    var output: [hop_size]f32 = undefined;

    transform.init();

    for (&frames, 0..) |*frame, index| {
        for (frame) |*sample| {
            sample.* = random.float(f32) * 2 - 1;
        }

        transform.analyze(frame, &spectrum);
        transform.synthesize(&spectrum, &output);

        if (index == 0) {
            for (output) |sample| try testing.expectApproxEqAbs(@as(f32, 0), sample, 1e-6);
        } else {
            for (output, frames[index - 1]) |sample, expected| {
                try testing.expectApproxEqAbs(expected, sample, 2e-6);
            }
        }
    }
}

test "the window meets the Princen-Bradley condition for half overlap" {
    const transform = try testing.allocator.create(Transform);
    defer testing.allocator.destroy(transform);

    transform.init();

    for (transform.window[0..hop_size], transform.window[hop_size..]) |first, second| {
        try testing.expectApproxEqAbs(@as(f32, 1), first * first + second * second, 1e-6);
    }
}

test "a sinusoid centred on a bin puts its energy in that bin" {
    const transform = try testing.allocator.create(Transform);
    defer testing.allocator.destroy(transform);

    var frame: [hop_size]f32 = undefined;
    var spectrum: [bins]Complex = undefined;
    const bin: u32 = 40;

    transform.init();

    for (0..2) |step| {
        for (&frame, 0..) |*sample, index| {
            const time: f32 = @floatFromInt(step * hop_size + index);
            const phase = 2 * std.math.pi * @as(f32, @floatFromInt(bin)) * time / fft_size;

            sample.* = @cos(phase);
        }

        transform.analyze(&frame, &spectrum);
    }

    var peak: u32 = 0;
    var peak_power: f32 = 0;

    for (spectrum, 0..) |value, index| {
        const power = value.real * value.real + value.imaginary * value.imaginary;

        if (power > peak_power) {
            peak = @intCast(index);
            peak_power = power;
        }
    }

    try testing.expectEqual(bin, peak);
}
