const std = @import("std");

const Binder = @import("binder.zig");
const audio = @import("../../audio.zig");

const assert = std.debug.assert;

const MelSpectrogram = @This();

filters: [bins * mels]f32,
transform: Fft,
window: [window_length]f32,

const Fft = audio.denoise.fft.FftType(points);

pub const Workspace = struct {
    magnitudes: [bins]f32,
    transform: Fft.Workspace,
};

pub const bins: u32 = Fft.bins;
pub const hop: u32 = 320;
pub const mels: u32 = 128;
pub const points: u32 = 1024;
const amplitude_floor: f32 = 1e-10;
const amplitude_offset: f32 = 1e-9;
const decibels_kept: f32 = 80;
const root = "mel_extractor.mel_extractor";
const window_first: u32 = @divExact(points - window_length, 2);
const window_length: u32 = 640;

comptime {
    assert(window_length <= points);
    assert(bins == @divExact(points, 2) + 1);
}

pub fn frames_of(samples: u32) u32 {
    assert(samples > @divExact(points, 2));
    assert(hop > 0);

    return 1 + @divFloor(samples, hop);
}

pub fn init(spectrogram: *MelSpectrogram) void {
    assert(spectrogram.transform.twiddles.len == points);

    spectrogram.transform.init();
}

pub fn bind(spectrogram: *MelSpectrogram, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(window_length > 0);

    if (binder.weights == null) return;

    try binder.read(root ++ ".mel_scale.fb", &.{ bins, mels }, &spectrogram.filters);
    try binder.read(root ++ ".spectrogram.window", &.{window_length}, &spectrogram.window);
}

pub fn compute(
    spectrogram: *const MelSpectrogram,
    samples: []const f32,
    workspace: *Workspace,
    output: []f32,
) void {
    assert(samples.len <= std.math.maxInt(u32));
    assert(output.len == mels * frames_of(@intCast(samples.len)));

    const count = frames_of(@intCast(samples.len));
    const filters = &spectrogram.filters;
    var largest: f32 = -std.math.floatMax(f32);

    for (0..count) |frame_index| {
        const frame: u32 = @intCast(frame_index);

        spectrogram.magnitudes_fill(samples, frame, workspace);

        for (0..mels) |mel| {
            var sum: f32 = 0;

            for (workspace.magnitudes, 0..) |magnitude, bin| {
                sum += filters[bin * mels + mel] * magnitude;
            }

            const value = 20 * @log10(@max(sum + amplitude_offset, amplitude_floor));

            output[mel * count + frame] = value;
            largest = @max(largest, value);
        }
    }

    const floor = largest - decibels_kept;

    for (output) |*value| value.* = @max(value.*, floor);
}

fn magnitudes_fill(
    spectrogram: *const MelSpectrogram,
    samples: []const f32,
    frame: u32,
    workspace: *Workspace,
) void {
    assert(frame < frames_of(@intCast(samples.len)));
    assert(workspace.magnitudes.len == bins);

    const window = &spectrogram.window;
    const first = @as(i64, frame) * hop - @divExact(points, 2) + window_first;
    const input = &workspace.transform.input;
    const output = &workspace.transform.output;

    for (input[0..window_length], window, 0..) |*value, weight, offset| {
        const position = first + @as(i64, @intCast(offset));
        const sample = samples[reflected(position, @intCast(samples.len))];

        value.* = .{ .imaginary = 0, .real = sample * weight };
    }

    @memset(input[window_length..], .{ .imaginary = 0, .real = 0 });

    spectrogram.transform.forward(input, output);

    const scale: f32 = @floatFromInt(points);

    for (&workspace.magnitudes, output[0..bins]) |*magnitude, bin| {
        magnitude.* = @sqrt(bin.real * bin.real + bin.imaginary * bin.imaginary) * scale;
    }
}

fn reflected(position: i64, count: u32) u32 {
    assert(position > -@as(i64, count));
    assert(position < 2 * @as(i64, count));

    const last: i64 = count - 1;
    const mirrored = if (position < 0) -position else position;
    const result: u32 = @intCast(if (mirrored > last) 2 * last - mirrored else mirrored);

    assert(result < count);

    return result;
}
