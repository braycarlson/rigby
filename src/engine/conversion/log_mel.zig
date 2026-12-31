const std = @import("std");

const audio = @import("../../audio.zig");

const assert = std.debug.assert;

const LogMel = @This();

filters: [mels][bins]f32,
transform: Fft,
window: [points]f32,

const Fft = audio.denoise.fft.FftType(points);

pub const Workspace = struct {
    powers: [bins]f32,
    transform: Fft.Workspace,
};

pub const bins: u32 = Fft.bins;
pub const frames: u32 = @divExact(samples_count, hop);
pub const hop: u32 = 160;
pub const mels: u32 = 128;
pub const points: u32 = 400;
pub const samples_count: u32 = 38_400;
const decades_kept: f32 = 8;
const frequency_high: f64 = 8000;
const power_floor: f32 = 1e-10;
const slaney_break: f64 = 1000;
const slaney_mel_break: f64 = 15;
const slaney_ratio: f64 = 6.4;
const slaney_steps: f64 = 27;

comptime {
    assert(bins == @divExact(points, 2) + 1);
    assert(samples_count % hop == 0);
}

pub fn init(log_mel: *LogMel) void {
    assert(log_mel.window.len == points);
    assert(log_mel.filters.len == mels);

    log_mel.transform.init();

    for (&log_mel.window, 0..) |*weight, index| {
        const turn = @as(f64, @floatFromInt(index)) / points;

        weight.* = @floatCast(0.5 - 0.5 * @cos(2 * std.math.pi * turn));
    }

    filters_fill(&log_mel.filters);

    assert(log_mel.window[0] == 0);
}

pub fn compute(
    log_mel: *const LogMel,
    samples: *const [samples_count]f32,
    workspace: *Workspace,
    output: *[mels * frames]f32,
) void {
    assert(log_mel.window[0] == 0);
    assert(log_mel.window[@divExact(points, 2)] == 1);

    var largest: f32 = -std.math.floatMax(f32);

    for (0..frames) |frame_index| {
        const frame: u32 = @intCast(frame_index);

        log_mel.powers_fill(samples, frame, workspace);

        for (log_mel.filters, 0..) |filter, mel| {
            var sum: f32 = 0;

            for (filter, workspace.powers) |weight, power| sum += weight * power;

            const value = @log10(@max(sum, power_floor));

            output[mel * frames + frame] = value;
            largest = @max(largest, value);
        }
    }

    const floor = largest - decades_kept;

    for (output) |*value| {
        const shifted: f32 = @max(value.*, floor) + 4;

        value.* = shifted / 4.0;
    }
}

fn powers_fill(
    log_mel: *const LogMel,
    samples: *const [samples_count]f32,
    frame: u32,
    workspace: *Workspace,
) void {
    assert(frame < frames);
    assert(workspace.powers.len == bins);

    const first = @as(i64, frame) * hop - @divExact(points, 2);
    const input = &workspace.transform.input;
    const output = &workspace.transform.output;

    for (input, log_mel.window, 0..) |*value, weight, offset| {
        const sample = samples[reflected(first + @as(i64, @intCast(offset)))];

        value.* = .{ .imaginary = 0, .real = sample * weight };
    }

    log_mel.transform.forward(input, output);

    const scale: f32 = @floatFromInt(points * points);

    for (&workspace.powers, output[0..bins]) |*power, bin| {
        power.* = (bin.real * bin.real + bin.imaginary * bin.imaginary) * scale;
    }
}

fn reflected(position: i64) u32 {
    assert(position > -@as(i64, samples_count));
    assert(position < 2 * @as(i64, samples_count));

    const last: i64 = samples_count - 1;
    const mirrored = if (position < 0) -position else position;
    const result: u32 = @intCast(if (mirrored > last) 2 * last - mirrored else mirrored);

    assert(result < samples_count);

    return result;
}

fn filters_fill(filters: *[mels][bins]f32) void {
    assert(filters.len == mels);
    assert(frequency_high > slaney_break);

    const count = mels + 2;
    const low = hertz_mel(0);
    const high = hertz_mel(frequency_high);
    const step = (high - low) / @as(f64, count - 1);
    var edges: [count]f64 = undefined;

    for (&edges, 0..) |*edge, index| {
        const mel = @as(f64, @floatFromInt(index)) * step + low;

        edge.* = mel_hertz(if (index == count - 1) high else mel);
    }

    const spacing: f64 = frequency_high / @as(f64, bins - 1);

    for (filters, 0..) |*filter, mel| {
        const left: f64 = edges[mel];
        const center: f64 = edges[mel + 1];
        const right: f64 = edges[mel + 2];
        const norm = 2.0 / (right - left);
        const rise: f64 = center - left;
        const fall: f64 = right - center;

        for (filter, 0..) |*weight, bin| {
            const frequency: f64 = @as(f64, @floatFromInt(bin)) * spacing;
            const lower: f64 = -(left - frequency);
            const upper: f64 = right - frequency;
            const falling = lower / rise;
            const rising = upper / fall;

            weight.* = @floatCast(@max(0, @min(falling, rising)) * norm);
        }
    }
}

fn hertz_mel(frequency: f64) f64 {
    assert(frequency >= 0);
    assert(frequency <= frequency_high);

    const logarithm: f64 = @log(slaney_ratio);
    const step = slaney_steps / logarithm;
    const floored: f64 = @max(frequency, 1e-10);
    const above = slaney_mel_break + @log(floored / slaney_break) * step;
    const result = if (frequency >= slaney_break) above else 3.0 * frequency / 200.0;

    assert(result >= 0);

    return result;
}

fn mel_hertz(mel: f64) f64 {
    assert(mel >= 0);
    assert(mel < 100);

    const logarithm: f64 = @log(slaney_ratio);
    const step = logarithm / slaney_steps;
    const above = slaney_break * @exp(step * (mel - slaney_mel_break));
    const result = if (mel >= slaney_mel_break) above else 200.0 * mel / 3.0;

    assert(result >= 0);

    return result;
}

const fixtures = @import("../../testing/conversion_fixtures.zig");
const testing = std.testing;

test "the log-mel matches Whisper's front end on the recorded windows" {
    const log_mel = try testing.allocator.create(LogMel);
    defer testing.allocator.destroy(log_mel);

    const workspace = try testing.allocator.create(Workspace);
    defer testing.allocator.destroy(workspace);

    const samples = try testing.allocator.create([samples_count]f32);
    defer testing.allocator.destroy(samples);

    const output = try testing.allocator.create([mels * frames]f32);
    defer testing.allocator.destroy(output);

    log_mel.init();

    for (fixtures.window_steps, 0..) |step, index| {
        fixtures.window_fill(step, samples);
        log_mel.compute(samples, workspace, output);

        const expected = fixtures.window(.log_mel, @intCast(index));

        assert(expected.size == output.len);

        for (0..expected.values.len) |sample_index| {
            const at: u32 = @intCast(sample_index);
            const actual = output[at * expected.stride];

            try testing.expectApproxEqAbs(expected.at(at), actual, 2e-5);
        }
    }
}
