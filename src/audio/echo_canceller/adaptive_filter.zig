const std = @import("std");

const engine = @import("../../engine.zig");
const denoise = @import("../denoise.zig");

const bind = @import("bind.zig");
const Controller = @import("controller.zig");
const DelayEstimator = @import("delay_estimator.zig");

const Complex = denoise.fft.Complex;
const Fft = denoise.fft.FftType(transform_size);
const assert = std.debug.assert;
const gguf = engine.gguf;

const AdaptiveFilter = @This();

controller: Controller,
estimator: DelayEstimator,
features: Controller.Features,
fft: Fft,
filter: [partitions][bins]Complex,
gains: Controller.Gains,
partition_next: u32,
power: [partitions][bins]f32,
previous: [block_samples]f32,
reference_delay: [delay_line_samples]f32,
reference_position: u32,
ring_head: u32,
spectra: [partitions][bins]Complex,
statistics: Controller.Statistics,
steps: [partitions][bins]f32,
workspace: Fft.Workspace,

pub const Hop = struct {
    microphone: *const [hop_samples]f32,
    reference: *const [hop_samples]f32,
};

const Spectra = struct {
    echo: [bins]Complex,
    error_spectrum: [bins]Complex,
    microphone: [bins]Complex,
    power_mean: [bins]f32,
    reference: [bins]Complex,
    reference_energy: [bins]f32,
};

const Bin = struct {
    captured: Complex,
    echo: Complex,
    error_value: Complex,
    power_mean: f32,
    reference: Complex,
    reference_energy: f32,
};

pub const block_samples: u32 = DelayEstimator.block_samples;
pub const hop_samples: u32 = 2 * block_samples;
const bins: u32 = Controller.bins;
const decay: f32 = 0.999;
const delay_line_samples: u32 = DelayEstimator.lag_max + block_samples;
const division_floor: f32 = 1e-10;
const iteration_count: u32 = 2;
const log_floor: f32 = 1e-10;
const partitions: u32 = Controller.partitions;
const power_floor: f32 = 1e-12;
const power_initial: f32 = 1e3;
const similarity_floor: f32 = 1e-9;
const step_bound: f32 = 2;
const transform_size: u32 = 2 * block_samples;

comptime {
    assert(Fft.bins == bins);
    assert(partitions * block_samples == DelayEstimator.window_samples);
    assert(iteration_count >= 1);
    assert(Controller.feature_count == 10);
}

pub fn init(adaptive: *AdaptiveFilter, file: *const gguf.File) bind.Error!void {
    assert(file.tensor_count > 0);
    assert(adaptive.filter.len == partitions);

    try adaptive.controller.bind_weights(file);

    adaptive.fft.init();
    adaptive.estimator.init();
    adaptive.reset();
}

pub fn reset(adaptive: *AdaptiveFilter) void {
    assert(adaptive.power.len == partitions);
    assert(adaptive.fft.bitrev[0] == 0);

    for (&adaptive.filter, &adaptive.spectra, &adaptive.power) |*filter, *spectrum, *power| {
        @memset(filter, .{ .imaginary = 0, .real = 0 });
        @memset(spectrum, .{ .imaginary = 0, .real = 0 });
        @memset(power, power_initial);
    }

    @memset(&adaptive.previous, 0);
    @memset(&adaptive.reference_delay, 0);
    adaptive.controller.reset();
    adaptive.estimator.reset();
    adaptive.partition_next = 0;
    adaptive.reference_position = 0;
    adaptive.ring_head = 0;

    assert(adaptive.estimator.samples_seen == 0);
}

pub fn process(adaptive: *AdaptiveFilter, hop: Hop, output: *[hop_samples]f32) void {
    assert(@intFromPtr(hop.microphone) != @intFromPtr(output));
    assert(adaptive.reference_position < delay_line_samples);

    for (0..@divExact(hop_samples, block_samples)) |index| {
        const span = index * block_samples;
        const microphone = hop.microphone[span..][0..block_samples];
        const reference = hop.reference[span..][0..block_samples];
        var shifted: [block_samples]f32 = undefined;

        adaptive.estimator.push(.{ .microphone = microphone, .reference = reference });
        adaptive.reference_shift(reference, &shifted);

        const block: DelayEstimator.Block = .{ .microphone = microphone, .reference = &shifted };

        adaptive.block_process(block, output[span..][0..block_samples]);
    }

    assert(!std.math.isNan(output[hop_samples - 1]));
}

fn reference_shift(
    adaptive: *AdaptiveFilter,
    reference: *const [block_samples]f32,
    shifted: *[block_samples]f32,
) void {
    assert(adaptive.estimator.shift < DelayEstimator.lag_max);
    assert(adaptive.estimator.samples_seen >= block_samples);

    const shift = adaptive.estimator.shift;
    const position = adaptive.reference_position;
    const seen_before = adaptive.estimator.samples_seen - block_samples;

    for (reference, 0..) |sample, index| {
        adaptive.reference_delay[(position + index) % delay_line_samples] = sample;
    }

    for (shifted, 0..) |*sample, index| {
        const source = (position + index + delay_line_samples - shift) % delay_line_samples;

        sample.* = if (seen_before + index >= shift) adaptive.reference_delay[source] else 0;
    }

    adaptive.reference_position = (position + block_samples) % delay_line_samples;

    assert(adaptive.reference_position < delay_line_samples);
}

fn block_process(
    adaptive: *AdaptiveFilter,
    block: DelayEstimator.Block,
    output: *[block_samples]f32,
) void {
    assert(adaptive.ring_head < partitions);
    assert(adaptive.partition_next < partitions);

    var spectra: Spectra = undefined;
    var signal: [transform_size]f32 = undefined;

    @memcpy(signal[0..block_samples], &adaptive.previous);
    @memcpy(signal[block_samples..], block.reference);
    @memcpy(&adaptive.previous, block.reference);
    adaptive.fft.real_forward(&adaptive.workspace, &signal, &spectra.reference);

    adaptive.ring_head = (adaptive.ring_head + partitions - 1) % partitions;
    adaptive.spectra[adaptive.ring_head] = spectra.reference;

    adaptive.echo_predict(&spectra.echo);
    adaptive.error_of(block.microphone, &spectra.echo, output);
    adaptive.tail_transform(output, &spectra.error_spectrum);
    adaptive.tail_transform(block.microphone, &spectra.microphone);
    adaptive.energies(&spectra);
    adaptive.features_fill(&spectra);
    adaptive.controller.step(&adaptive.features, &adaptive.statistics, &adaptive.gains);
    adaptive.steps_update(&spectra);
    adaptive.filter_update(block.microphone, &spectra);
    adaptive.constrain();

    assert(!std.math.isNan(output[0]));
}

fn partition_spectrum(adaptive: *const AdaptiveFilter, partition: u32) *const [bins]Complex {
    assert(partition < partitions);
    assert(adaptive.ring_head < partitions);

    return &adaptive.spectra[(adaptive.ring_head + partition) % partitions];
}

fn echo_predict(adaptive: *const AdaptiveFilter, echo: *[bins]Complex) void {
    assert(echo.len == bins);
    assert(adaptive.filter.len == partitions);

    @memset(echo, .{ .imaginary = 0, .real = 0 });

    for (&adaptive.filter, 0..) |*filter, partition| {
        const spectrum = adaptive.partition_spectrum(@intCast(partition));

        for (echo, filter, spectrum) |*sum, weight, value| {
            sum.real += weight.real * value.real - weight.imaginary * value.imaginary;
            sum.imaginary += weight.real * value.imaginary + weight.imaginary * value.real;
        }
    }

    assert(!std.math.isNan(echo[0].real));
}

fn error_of(
    adaptive: *AdaptiveFilter,
    microphone: *const [block_samples]f32,
    echo: *const [bins]Complex,
    output: *[block_samples]f32,
) void {
    assert(echo.len == bins);
    assert(output.len == block_samples);

    var signal: [transform_size]f32 = undefined;

    adaptive.fft.real_inverse(&adaptive.workspace, echo, &signal);

    for (output, microphone, signal[block_samples..]) |*sample, captured, estimate| {
        sample.* = captured - estimate;
    }

    assert(!std.math.isNan(output[0]));
}

fn tail_transform(
    adaptive: *AdaptiveFilter,
    samples: *const [block_samples]f32,
    spectrum: *[bins]Complex,
) void {
    assert(samples.len == block_samples);
    assert(spectrum.len == bins);

    var signal: [transform_size]f32 = undefined;

    @memset(signal[0..block_samples], 0);
    @memcpy(signal[block_samples..], samples);
    adaptive.fft.real_forward(&adaptive.workspace, &signal, spectrum);

    assert(!std.math.isNan(spectrum[0].real));
}

fn energies(adaptive: *AdaptiveFilter, spectra: *Spectra) void {
    assert(adaptive.power.len == partitions);
    assert(spectra.reference_energy.len == bins);

    const count: f32 = @floatFromInt(partitions);

    @memset(&spectra.reference_energy, 0);
    @memset(&spectra.power_mean, 0);

    for (&adaptive.power, 0..) |*power, partition| {
        const spectrum = adaptive.partition_spectrum(@intCast(partition));

        for (&spectra.reference_energy, spectrum) |*energy, value| energy.* += energy_of(value);

        for (&spectra.power_mean, power) |*mean, value| mean.* += value;
    }

    for (&spectra.power_mean) |*mean| {
        const sum: f32 = mean.*;

        mean.* = sum / count;
    }

    for (&adaptive.filter, &adaptive.power, 0..) |*filter, *power, partition| {
        var filter_energy: f32 = 0;
        var power_sum: f32 = 0;

        for (filter, power) |weight, value| {
            filter_energy += energy_of(weight);
            power_sum += value;
        }

        adaptive.statistics.filter_energy[partition] = filter_energy;
        adaptive.statistics.power_sum[partition] = power_sum;
    }

    assert(spectra.reference_energy[0] >= 0);
    assert(spectra.power_mean[0] > 0);
}

fn features_fill(adaptive: *AdaptiveFilter, spectra: *const Spectra) void {
    assert(adaptive.features.len == bins);
    assert(spectra.reference.len == bins);

    for (&adaptive.features, 0..) |*feature, index| {
        const bin: Bin = .{
            .captured = spectra.microphone[index],
            .echo = spectra.echo[index],
            .error_value = spectra.error_spectrum[index],
            .power_mean = spectra.power_mean[index],
            .reference = spectra.reference[index],
            .reference_energy = spectra.reference_energy[index],
        };

        feature_row(&bin, feature);
    }

    assert(!std.math.isNan(adaptive.features[0][0]));
}

fn feature_row(bin: *const Bin, feature: *[Controller.feature_count]f32) void {
    assert(bin.reference_energy >= 0);
    assert(bin.power_mean > 0);

    const reference_magnitude: f32 = magnitude_of(bin.reference);
    const error_magnitude: f32 = magnitude_of(bin.error_value);
    const echo_magnitude: f32 = magnitude_of(bin.echo);
    const captured_magnitude: f32 = magnitude_of(bin.captured);

    feature[0] = @log10(reference_magnitude * reference_magnitude + log_floor);
    feature[1] = @log10(bin.reference_energy + log_floor);
    feature[2] = @log10(captured_magnitude * captured_magnitude + log_floor);
    feature[3] = @log10(error_magnitude * error_magnitude + log_floor);
    feature[4] = @log10(echo_magnitude * echo_magnitude + log_floor);
    feature[5] = @log10(bin.power_mean + log_floor);

    const dots = [4]f32{
        dot_of(.{ bin.error_value, bin.captured }),
        dot_of(.{ bin.captured, bin.echo }),
        dot_of(.{ bin.error_value, bin.echo }),
        dot_of(.{ bin.reference, bin.captured }),
    };

    const magnitudes = [4]f32{
        error_magnitude * captured_magnitude + similarity_floor,
        captured_magnitude * echo_magnitude + similarity_floor,
        error_magnitude * echo_magnitude + similarity_floor,
        reference_magnitude * captured_magnitude + similarity_floor,
    };

    for (feature[6..], dots, magnitudes) |*value, dot, magnitude| {
        const numerator: f32 = dot;
        const denominator: f32 = magnitude;

        value.* = numerator / denominator;
    }

    assert(!std.math.isNan(feature[9]));
}

fn energy_of(value: Complex) f32 {
    assert(!std.math.isNan(value.real));
    assert(!std.math.isNan(value.imaginary));

    const result: f32 = value.real * value.real + value.imaginary * value.imaginary;

    assert(result >= 0);

    return result;
}

fn magnitude_of(value: Complex) f32 {
    assert(!std.math.isNan(value.real));
    assert(!std.math.isNan(value.imaginary));

    const result: f32 = @sqrt(energy_of(value));

    assert(result >= 0);

    return result;
}

fn dot_of(pair: [2]Complex) f32 {
    assert(!std.math.isNan(pair[0].real));
    assert(!std.math.isNan(pair[1].real));

    const result: f32 = pair[0].real * pair[1].real + pair[0].imaginary * pair[1].imaginary;

    assert(!std.math.isNan(result));

    return result;
}

fn steps_update(adaptive: *AdaptiveFilter, spectra: *const Spectra) void {
    assert(adaptive.gains.bins.len == bins);
    assert(adaptive.gains.partitions.len == partitions);

    var noise: [bins]f32 = undefined;
    const count: f32 = @floatFromInt(partitions);

    for (&noise, spectra.error_spectrum) |*value, error_value| {
        const energy: f32 = energy_of(error_value);

        value.* = energy / count;
    }

    for (0..partitions) |partition| adaptive.steps_partition(spectra, &noise, @intCast(partition));

    assert(adaptive.power[0][0] >= power_floor);
}

fn steps_partition(
    adaptive: *AdaptiveFilter,
    spectra: *const Spectra,
    noise: *const [bins]f32,
    partition: u32,
) void {
    assert(partition < partitions);
    assert(noise[0] >= 0);

    const decay_squared: f32 = decay * decay;
    const gain_partition: f32 = adaptive.gains.partitions[partition];
    const power = &adaptive.power[partition];
    const steps = &adaptive.steps[partition];
    const filter = &adaptive.filter[partition];

    for (power, steps, filter, 0..) |*value, *step, weight, bin| {
        const energy: f32 = spectra.reference_energy[bin];
        const predicted: f32 = 0.5 * value.* * energy + noise[bin];
        const denominator: f32 = predicted + division_floor;
        var gain: f32 = value.* / denominator;

        gain *= adaptive.gains.bins[bin] * gain_partition;

        const bound: f32 = gain * energy;

        if (bound > step_bound) {
            const limit: f32 = step_bound / bound;

            gain *= limit;
        }

        const factor: f32 = @max(1 - 0.5 * gain * energy, 0);
        const kept: f32 = decay_squared * factor * value.*;
        const blended: f32 = kept + (1 - decay_squared) * energy_of(weight);

        value.* = @max(blended, power_floor);
        step.* = gain;
    }

    assert(power[0] >= power_floor);
}

fn filter_update(
    adaptive: *AdaptiveFilter,
    microphone: *const [block_samples]f32,
    spectra: *const Spectra,
) void {
    assert(adaptive.steps.len == partitions);
    assert(iteration_count == 2);

    var refreshed: [bins]Complex = undefined;
    var echo: [bins]Complex = undefined;
    var residual: [block_samples]f32 = undefined;

    for (0..iteration_count) |iteration| {
        const error_spectrum = if (iteration == 0) &spectra.error_spectrum else &refreshed;

        if (iteration > 0) {
            adaptive.echo_predict(&echo);
            adaptive.error_of(microphone, &echo, &residual);
            adaptive.tail_transform(&residual, &refreshed);
        }

        for (0..partitions) |partition| {
            adaptive.filter_partition(error_spectrum, @intCast(partition));
        }
    }

    assert(!std.math.isNan(adaptive.filter[0][0].real));
}

fn filter_partition(
    adaptive: *AdaptiveFilter,
    error_spectrum: *const [bins]Complex,
    partition: u32,
) void {
    assert(partition < partitions);
    assert(!std.math.isNan(error_spectrum[0].real));

    const spectrum = adaptive.partition_spectrum(partition);
    const filter = &adaptive.filter[partition];

    for (
        filter,
        adaptive.steps[partition],
        error_spectrum,
        spectrum,
    ) |*weight, step, error_value, value| {
        const real = error_value.real * value.real + error_value.imaginary * value.imaginary;
        const imaginary = error_value.imaginary * value.real - error_value.real * value.imaginary;

        weight.real += step * real;
        weight.imaginary += step * imaginary;
    }

    assert(!std.math.isNan(filter[0].real));
}

fn constrain(adaptive: *AdaptiveFilter) void {
    assert(adaptive.partition_next < partitions);
    assert(transform_size == 2 * block_samples);

    const filter = &adaptive.filter[adaptive.partition_next];
    var response: [transform_size]f32 = undefined;

    adaptive.fft.real_inverse(&adaptive.workspace, filter, &response);
    @memset(response[block_samples..], 0);
    adaptive.fft.real_forward(&adaptive.workspace, &response, filter);
    adaptive.partition_next = (adaptive.partition_next + 1) % partitions;

    assert(adaptive.partition_next < partitions);
}
