const std = @import("std");

const bands = @import("bands.zig");
const fft_module = @import("fft.zig");
const Network = @import("network.zig");
const pitch = @import("pitch.zig");

const Complex = fft_module.Complex;
const Fft = fft_module.FftType(bands.window_size);
const assert = std.debug.assert;

const Denoiser = @This();

analysis: [frame_size]f32,
cepstra: [cepstra_count][bands.count]f32,
cepstra_index: u32,
fft: Fft,
filter: [2]f32,
gains_last: [bands.count]f32,
network: Network,
pitch_buffer: [pitch.buffer_size]f32,
pitch_history: pitch.History,
scratch: Scratch,
synthesis: [frame_size]f32,
tables: bands.Tables,

const Scratch = struct {
    lowpass: [pitch.lowpass_size]f32,
    noisy: [bands.frequency_size]Complex,
    pitch_spectrum: [bands.frequency_size]Complex,
    signal: [bands.window_size]f32,
    spectrum: [bands.frequency_size]Complex,
    transform_input: [Fft.size]Complex,
    transform_output: [Fft.size]Complex,
};

const Analysis = struct {
    correlations: [bands.count]f32,
    energies: [bands.count]f32,
    pitch_energies: [bands.count]f32,
};

const Ratio = struct {
    correlation: f32,
    gain: f32,
};

pub const frame_size: u32 = bands.frame_size;
pub const sample_scale: f32 = 32768;
const cepstra_count: u32 = 8;
const delta_count: u32 = 6;
const features_count: u32 = Network.features_count;
const smoothing: f32 = 0.6;
const reference = @embedFile("fixtures/synthetic.bin");
const reference_frames = [_]u32{ 2, 10, 30, 55 };
const reference_frame_count: u32 = @divExact(Speech.sample_count, frame_size);

comptime {
    assert(features_count == bands.count + 3 * delta_count + 2);
    assert(Fft.size == bands.window_size);
    assert(pitch.buffer_size > bands.window_size);
}

pub fn init(denoiser: *Denoiser) void {
    assert(denoiser.analysis.len == frame_size);
    assert(denoiser.pitch_buffer.len == pitch.buffer_size);

    @memset(&denoiser.analysis, 0);
    @memset(&denoiser.filter, 0);
    @memset(&denoiser.gains_last, 0);
    @memset(&denoiser.pitch_buffer, 0);
    @memset(&denoiser.synthesis, 0);

    for (&denoiser.cepstra) |*row| {
        @memset(row, 0);
    }

    denoiser.cepstra_index = 0;
    denoiser.pitch_history = .{ .gain = 0, .period = 0 };
    denoiser.fft.init();
    denoiser.tables.init();
    denoiser.network.init();
}

pub fn process(
    denoiser: *Denoiser,
    frame_in: *const [frame_size]f32,
    frame_out: *[frame_size]f32,
    dry: f32,
) f32 {
    assert(@intFromPtr(frame_in) != @intFromPtr(frame_out));
    assert(denoiser.cepstra_index < cepstra_count);
    assert(dry >= 0);
    assert(dry <= 1);

    var filtered: [frame_size]f32 = undefined;
    var features: [features_count]f32 = undefined;
    var analysis: Analysis = undefined;
    var probability: f32 = 0;

    for (&filtered, frame_in) |*sample, input| {
        sample.* = input * sample_scale;
    }

    highpass(&denoiser.filter, &filtered);

    const silence = denoiser.features_compute(&filtered, &features, &analysis);

    if (!silence) {
        const scratch = &denoiser.scratch;
        var gains: [bands.count]f32 = undefined;

        if (dry > 0) @memcpy(&scratch.noisy, &scratch.spectrum);

        probability = denoiser.network.compute(&features, &gains);
        denoiser.pitch_filter(&analysis, &gains);

        for (&gains, &denoiser.gains_last) |*gain, *last| {
            gain.* = @max(gain.*, smoothing * last.*);
            last.* = gain.*;
        }

        denoiser.spectrum_scale(&gains);

        if (dry > 0) fft_module.blend(&scratch.spectrum, &scratch.noisy, dry);
    }

    denoiser.synthesize(frame_out);

    assert(probability >= 0);
    assert(probability <= 1);

    return probability;
}

fn highpass(memory: *[2]f32, samples: *[frame_size]f32) void {
    assert(samples.len == frame_size);
    assert(!std.math.isNan(memory[0]));

    const feedback = [2]f64{
        @as(f32, @floatCast(@as(f64, -1.99599))),
        @as(f32, @floatCast(@as(f64, 0.99600))),
    };

    const feedforward = [2]f64{ -2, 1 };

    for (samples) |*sample| {
        const input: f64 = sample.*;
        const output: f32 = sample.* + memory[0];
        const state_first = feedforward[0] * input - feedback[0] * @as(f64, output);
        const state_second = feedforward[1] * input - feedback[1] * @as(f64, output);

        memory[0] = @floatCast(@as(f64, memory[1]) + state_first);
        memory[1] = @floatCast(state_second);
        sample.* = output;
    }
}

fn transform_forward(
    denoiser: *Denoiser,
    signal: *const [bands.window_size]f32,
    spectrum: *[bands.frequency_size]Complex,
) void {
    assert(signal.len == Fft.size);
    assert(spectrum.len == bands.frequency_size);

    const scratch = &denoiser.scratch;

    for (&scratch.transform_input, signal) |*value, sample| {
        value.* = .{ .imaginary = 0, .real = sample };
    }

    denoiser.fft.forward(&scratch.transform_input, &scratch.transform_output);

    @memcpy(spectrum, scratch.transform_output[0..bands.frequency_size]);
}

fn transform_inverse(
    denoiser: *Denoiser,
    spectrum: *const [bands.frequency_size]Complex,
    signal: *[bands.window_size]f32,
) void {
    assert(spectrum.len == bands.frequency_size);
    assert(signal.len == Fft.size);

    const scratch = &denoiser.scratch;
    const size_float: f32 = @floatFromInt(Fft.size);

    @memcpy(scratch.transform_input[0..bands.frequency_size], spectrum);

    for (bands.frequency_size..Fft.size) |index| {
        const mirror = scratch.transform_input[Fft.size - index];

        scratch.transform_input[index] = .{ .imaginary = -mirror.imaginary, .real = mirror.real };
    }

    denoiser.fft.forward(&scratch.transform_input, &scratch.transform_output);

    signal[0] = size_float * scratch.transform_output[0].real;

    for (1..Fft.size) |index| {
        signal[index] = size_float * scratch.transform_output[Fft.size - index].real;
    }
}

fn analyze(denoiser: *Denoiser, samples: *const [frame_size]f32, energies: *[bands.count]f32) void {
    assert(samples.len == frame_size);
    assert(energies.len == bands.count);

    const scratch = &denoiser.scratch;

    @memcpy(scratch.signal[0..frame_size], &denoiser.analysis);
    @memcpy(scratch.signal[frame_size..], samples);
    @memcpy(&denoiser.analysis, samples);

    denoiser.tables.window_apply(&scratch.signal);
    denoiser.transform_forward(&scratch.signal, &scratch.spectrum);
    bands.energy(&scratch.spectrum, energies);
}

fn features_compute(
    denoiser: *Denoiser,
    samples: *const [frame_size]f32,
    features: *[features_count]f32,
    analysis: *Analysis,
) bool {
    assert(samples.len == frame_size);
    assert(features.len == features_count);

    denoiser.analyze(samples, &analysis.energies);

    const period = denoiser.pitch_track(samples);

    denoiser.pitch_analyze(period, analysis);
    denoiser.pitch_features(period, analysis, features);

    var levels: [bands.count]f32 = undefined;
    const energy_total = levels_compute(&analysis.energies, &levels);

    if (@as(f64, energy_total) < 0.04) {
        @memset(features, 0);

        return true;
    }

    denoiser.tables.transform(&levels, features[0..bands.count]);
    features[0] -= 12;
    features[1] -= 4;
    denoiser.cepstra_update(features);

    return false;
}

fn pitch_track(denoiser: *Denoiser, samples: *const [frame_size]f32) u32 {
    assert(samples.len == frame_size);
    assert(denoiser.pitch_buffer.len == pitch.buffer_size);

    const keep = pitch.buffer_size - frame_size;

    std.mem.copyForwards(f32, denoiser.pitch_buffer[0..keep], denoiser.pitch_buffer[frame_size..]);
    @memcpy(denoiser.pitch_buffer[keep..], samples);

    pitch.downsample(&denoiser.pitch_buffer, &denoiser.scratch.lowpass);

    const found = pitch.search(&denoiser.scratch.lowpass);
    var period: u32 = @intCast(@as(i32, pitch.period_max) - found);
    const gain = pitch.doubling_remove(&denoiser.scratch.lowpass, &period, denoiser.pitch_history);

    denoiser.pitch_history = .{ .gain = gain, .period = period };

    assert(period >= pitch.period_min);

    return period;
}

fn pitch_analyze(denoiser: *Denoiser, period: u32, analysis: *Analysis) void {
    assert(period >= pitch.period_min);
    assert(period <= pitch.period_max + 1);

    const scratch = &denoiser.scratch;
    const first = pitch.buffer_size - bands.window_size - period;

    @memcpy(&scratch.signal, denoiser.pitch_buffer[first..][0..bands.window_size]);

    denoiser.tables.window_apply(&scratch.signal);
    denoiser.transform_forward(&scratch.signal, &scratch.pitch_spectrum);
    bands.energy(&scratch.pitch_spectrum, &analysis.pitch_energies);

    bands.correlation(
        .{ .left = &scratch.spectrum, .right = &scratch.pitch_spectrum },
        &analysis.correlations,
    );

    for (&analysis.correlations, 0..) |*correlation, band| {
        const product: f32 = analysis.energies[band] * analysis.pitch_energies[band];
        const root = @sqrt(0.001 + @as(f64, product));

        correlation.* = @floatCast(@as(f64, correlation.*) / root);
    }
}

fn pitch_features(
    denoiser: *const Denoiser,
    period: u32,
    analysis: *const Analysis,
    features: *[features_count]f32,
) void {
    assert(period >= pitch.period_min);
    assert(features.len == features_count);

    var transformed: [bands.count]f32 = undefined;
    const base = bands.count + 2 * delta_count;
    const offset: f64 = @floatFromInt(@as(i32, @intCast(period)) - 300);

    denoiser.tables.transform(&analysis.correlations, &transformed);

    @memcpy(features[base..][0..delta_count], transformed[0..delta_count]);

    features[base] = @floatCast(@as(f64, features[base]) - 1.3);
    features[base + 1] = @floatCast(@as(f64, features[base + 1]) - 0.9);
    features[bands.count + 3 * delta_count] = @floatCast(0.01 * offset);
}

fn levels_compute(energies: *const [bands.count]f32, levels: *[bands.count]f32) f32 {
    assert(energies.len == bands.count);
    assert(levels.len == bands.count);

    var level_max: f32 = -2;
    var follow: f32 = -2;
    var energy_total: f32 = 0;

    for (levels, energies) |*level, energy| {
        const raw: f32 = @floatCast(@log10(1e-2 + @as(f64, energy)));
        const inner = @max(@as(f64, follow) - 1.5, @as(f64, raw));
        const value: f32 = @floatCast(@max(@as(f64, level_max - 7), inner));

        level.* = value;
        level_max = @max(level_max, value);
        follow = @floatCast(@max(@as(f64, follow) - 1.5, @as(f64, value)));
        energy_total += energy;
    }

    assert(energy_total >= 0);

    return energy_total;
}

fn cepstra_update(denoiser: *Denoiser, features: *[features_count]f32) void {
    assert(denoiser.cepstra_index < cepstra_count);
    assert(features.len == features_count);

    const index = denoiser.cepstra_index;
    const current = &denoiser.cepstra[index];
    const previous = &denoiser.cepstra[(index + cepstra_count - 1) % cepstra_count];
    const older = &denoiser.cepstra[(index + cepstra_count - 2) % cepstra_count];

    @memcpy(current, features[0..bands.count]);

    for (0..delta_count) |band| {
        const acceleration = bands.count + delta_count + band;

        features[band] = current[band] + previous[band] + older[band];
        features[bands.count + band] = current[band] - older[band];
        features[acceleration] = current[band] - 2 * previous[band] + older[band];
    }

    denoiser.cepstra_index = (index + 1) % cepstra_count;

    const spread = denoiser.variability();
    const count: f32 = @floatFromInt(cepstra_count);
    const mean: f32 = spread / count;

    features[bands.count + 3 * delta_count + 1] = @floatCast(@as(f64, mean) - 2.1);
}

fn variability(denoiser: *const Denoiser) f32 {
    assert(denoiser.cepstra.len == cepstra_count);
    assert(denoiser.cepstra_index < cepstra_count);

    var total: f32 = 0;

    for (denoiser.cepstra, 0..) |row, index| {
        var distance_min: f32 = 1e15;

        for (denoiser.cepstra, 0..) |other, other_index| {
            var distance: f32 = 0;

            for (row, other) |value, value_other| {
                const difference = value - value_other;

                distance += difference * difference;
            }

            if (other_index != index) distance_min = @min(distance_min, distance);
        }

        total += distance_min;
    }

    assert(total >= 0);

    return total;
}

fn pitch_filter(
    denoiser: *Denoiser,
    analysis: *const Analysis,
    gains: *const [bands.count]f32,
) void {
    assert(gains.len == bands.count);
    assert(analysis.energies.len == bands.count);

    var ratios: [bands.count]f32 = undefined;
    var ratio_bins: [bands.frequency_size]f32 = undefined;

    for (&ratios, 0..) |*ratio, band| {
        const correlation = analysis.correlations[band];
        const energy: f64 = analysis.energies[band];
        const pitch_energy: f64 = analysis.pitch_energies[band];
        const share = ratio_of(.{ .correlation = correlation, .gain = gains[band] });
        const scale = @sqrt(energy / (1e-8 + pitch_energy));

        ratio.* = @floatCast(@as(f64, share) * scale);
    }

    bands.interpolate(&ratios, &ratio_bins);

    const scratch = &denoiser.scratch;

    for (&scratch.spectrum, scratch.pitch_spectrum, ratio_bins) |*bin, pitch_bin, ratio| {
        bin.real += ratio * pitch_bin.real;
        bin.imaginary += ratio * pitch_bin.imaginary;
    }

    var energies_new: [bands.count]f32 = undefined;
    var norms: [bands.count]f32 = undefined;

    bands.energy(&scratch.spectrum, &energies_new);

    for (&norms, analysis.energies, energies_new) |*norm, energy, energy_new| {
        norm.* = @floatCast(@sqrt(@as(f64, energy) / (1e-8 + @as(f64, energy_new))));
    }

    denoiser.spectrum_scale(&norms);
}

fn ratio_of(ratio: Ratio) f32 {
    assert(!std.math.isNan(ratio.correlation));
    assert(!std.math.isNan(ratio.gain));

    var value: f32 = 1;

    if (!(ratio.correlation > ratio.gain)) {
        const correlation_square = ratio.correlation * ratio.correlation;
        const gain_square = ratio.gain * ratio.gain;
        const numerator: f32 = correlation_square * (1 - gain_square);
        const denominator = 0.001 + @as(f64, gain_square * (1 - correlation_square));

        value = @floatCast(@as(f64, numerator) / denominator);
    }

    const clamped: f32 = @min(1, @max(0, value));
    const result: f32 = @floatCast(@sqrt(@as(f64, clamped)));

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

fn spectrum_scale(denoiser: *Denoiser, gains: *const [bands.count]f32) void {
    assert(gains.len == bands.count);
    assert(denoiser.scratch.spectrum.len == bands.frequency_size);

    var bins: [bands.frequency_size]f32 = undefined;

    bands.interpolate(gains, &bins);

    for (&denoiser.scratch.spectrum, bins) |*bin, gain| {
        bin.real *= gain;
        bin.imaginary *= gain;
    }
}

fn synthesize(denoiser: *Denoiser, frame_out: *[frame_size]f32) void {
    assert(frame_out.len == frame_size);
    assert(denoiser.synthesis.len == frame_size);

    const scratch = &denoiser.scratch;
    const scale: f32 = 1.0 / sample_scale;

    denoiser.transform_inverse(&scratch.spectrum, &scratch.signal);
    denoiser.tables.window_apply(&scratch.signal);

    for (frame_out, scratch.signal[0..frame_size], denoiser.synthesis) |*output, sample, overlap| {
        output.* = (sample + overlap) * scale;
    }

    @memcpy(&denoiser.synthesis, scratch.signal[frame_size..]);
}

const testing = std.testing;
const Speech = @import("../../testing/speech.zig");

const Kind = enum {
    alternating,
    clipped,
    impulses,
    noise,
    quiet,
    silence,
};

const Lockstep = struct {
    denoisers: [mix_shares.len]Denoiser,
    highpassed: [Speech.sample_count]f64,
    input: [Speech.sample_count]f32,
    outputs: [mix_shares.len][Speech.sample_count]f32,
};

const reference_crc: u32 = 0x9bc59a75;
const mix_shares = [_]f32{ 0, 1, 0.3 };
const output_bound: f32 = 4;
const tolerance_mix: f32 = 1e-6;
const tolerance_passthrough: f64 = 1e-4;

comptime {
    assert(reference.len == reference_frame_count * 12 + reference_frames.len * frame_size * 4);
}

fn reference_check(frame: u32, probability: f32, frame_out: *const [frame_size]f32) !void {
    assert(frame < reference_frame_count);
    assert(frame_out.len == frame_size);

    const vad: f32 = @bitCast(std.mem.readInt(u32, reference[frame * 4 ..][0..4], .little));
    const energy_offset = reference_frame_count * 4 + frame * 8;

    const energy_reference: f64 = @bitCast(
        std.mem.readInt(u64, reference[energy_offset..][0..8], .little),
    );

    var energy: f64 = 0;

    for (frame_out) |sample| {
        const scaled: f64 = sample * sample_scale;

        energy += scaled * scaled;
    }

    try testing.expectApproxEqAbs(vad, probability, 1e-6);
    try testing.expectApproxEqRel(energy_reference, energy, 1e-6);

    for (reference_frames, 0..) |selected, slot| {
        if (selected != frame) continue;

        const base = reference_frame_count * 12 + @as(u32, @intCast(slot)) * frame_size * 4;

        for (frame_out, 0..) |sample, index| {
            const expected: f32 = @bitCast(
                std.mem.readInt(u32, reference[base + index * 4 ..][0..4], .little),
            );

            try testing.expectApproxEqAbs(expected, sample * sample_scale, 1e-2);
        }
    }
}

test "the denoiser matches the reference implementation on the synthetic signal" {
    const denoiser = try testing.allocator.create(Denoiser);
    defer testing.allocator.destroy(denoiser);

    var speech: Speech = undefined;
    var crc = std.hash.Crc32.init();

    denoiser.init();
    speech.init();

    for (0..reference_frame_count) |frame| {
        var frame_in: [frame_size]f32 = undefined;
        var frame_out: [frame_size]f32 = undefined;

        for (&frame_in) |*sample| {
            const value = speech.next();
            var bytes: [2]u8 = undefined;
            const level: f32 = @floatFromInt(value);

            std.mem.writeInt(i16, &bytes, value, .little);
            crc.update(&bytes);
            sample.* = level / sample_scale;
        }

        const probability = denoiser.process(&frame_in, &frame_out, 0);

        try reference_check(@intCast(frame), probability, &frame_out);
    }

    try testing.expectEqual(reference_crc, crc.final());
}

fn frame_fill(random: std.Random, kind: Kind, frame: *[frame_size]f32) void {
    assert(frame.len == frame_size);
    assert(@backingInt(kind) < @typeInfo(Kind).@"enum".field_names.len);

    const level: f32 = std.math.pow(f32, 10, -6 * random.float(f32));

    for (frame, 0..) |*sample, index| {
        sample.* = switch (kind) {
            .alternating => if (index % 2 == 0) 1 else -1,
            .clipped => if (random.boolean()) 1 else -1,
            .impulses => if (random.uintLessThan(u32, 64) == 0) random.float(f32) * 2 - 1 else 0,
            .noise => level * (random.float(f32) * 2 - 1),
            .quiet => 1e-7 * (random.float(f32) * 2 - 1),
            .silence => 0,
        };
    }
}

test "random frames keep the output finite and bounded" {
    const denoiser = try testing.allocator.create(Denoiser);
    defer testing.allocator.destroy(denoiser);

    var prng = std.Random.DefaultPrng.init(0x726e6e6f);
    const random = prng.random();
    var frame_in: [frame_size]f32 = undefined;
    var frame_out: [frame_size]f32 = undefined;

    denoiser.init();

    for (0..10_000) |_| {
        const kind = random.enumValue(Kind);

        frame_fill(random, kind, &frame_in);

        const probability = denoiser.process(&frame_in, &frame_out, 0);

        try testing.expect(probability >= 0);
        try testing.expect(probability <= 1);

        for (frame_out) |sample| {
            try testing.expect(std.math.isFinite(sample));
            try testing.expect(@abs(sample) <= output_bound);
        }
    }

    @memset(&frame_in, 0);

    for (0..400) |_| {
        _ = denoiser.process(&frame_in, &frame_out, 0);
    }

    for (frame_out) |sample| {
        try testing.expect(@abs(sample) < 1e-6);
    }
}

test "silence passes through as silence" {
    const denoiser = try testing.allocator.create(Denoiser);
    defer testing.allocator.destroy(denoiser);

    const frame_in: [frame_size]f32 = @splat(0);
    var frame_out: [frame_size]f32 = undefined;

    denoiser.init();

    for (0..8) |_| {
        const probability = denoiser.process(&frame_in, &frame_out, 0);

        try testing.expectEqual(@as(f32, 0), probability);

        for (frame_out) |sample| {
            try testing.expectEqual(@as(f32, 0), sample);
        }
    }
}

fn highpass_reference(input: []const f32, output: []f64) void {
    assert(input.len == output.len);
    assert(input.len > 0);

    const feedback_first: f64 = @as(f32, -1.99599);
    const feedback_second: f64 = @as(f32, 0.996);
    var input_first: f64 = 0;
    var input_second: f64 = 0;
    var output_first: f64 = 0;
    var output_second: f64 = 0;

    for (input, output) |sample, *result| {
        const current: f64 = sample;
        const feedforward = current - 2 * input_first + input_second;
        const value = feedforward - feedback_first * output_first - feedback_second * output_second;

        input_second = input_first;
        input_first = current;
        output_second = output_first;
        output_first = value;
        result.* = value;
    }
}

test "the dry share mixes linearly, and a full share returns the high-passed input" {
    const lockstep = try testing.allocator.create(Lockstep);
    defer testing.allocator.destroy(lockstep);

    var speech: Speech = undefined;

    speech.init();

    for (&lockstep.input) |*sample| {
        const level: f32 = @floatFromInt(speech.next());

        sample.* = level / sample_scale;
    }

    for (&lockstep.denoisers) |*denoiser| denoiser.init();

    for (0..reference_frame_count) |frame| {
        const offset = frame * frame_size;
        const frame_in = lockstep.input[offset..][0..frame_size];

        for (&lockstep.denoisers, &lockstep.outputs, mix_shares) |*denoiser, *output, share| {
            _ = denoiser.process(frame_in, output[offset..][0..frame_size], share);
        }
    }

    highpass_reference(&lockstep.input, &lockstep.highpassed);

    var difference_max: f32 = 0;
    var linearity_max: f32 = 0;
    var passthrough_max: f64 = 0;

    for (0..Speech.sample_count) |index| {
        const removed = lockstep.outputs[0][index];
        const kept = lockstep.outputs[1][index];
        const mixed = lockstep.outputs[2][index];
        const expected = mix_shares[2] * kept + (1 - mix_shares[2]) * removed;
        const delayed: f64 = if (index < frame_size) 0 else lockstep.highpassed[index - frame_size];

        difference_max = @max(difference_max, @abs(kept - removed));
        linearity_max = @max(linearity_max, @abs(mixed - expected));
        passthrough_max = @max(passthrough_max, @abs(@as(f64, kept) - delayed));
    }

    try testing.expect(difference_max >= 0.01);
    try testing.expect(linearity_max <= tolerance_mix);
    try testing.expect(passthrough_max <= tolerance_passthrough);
}
