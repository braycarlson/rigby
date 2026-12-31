const std = @import("std");

const engine = @import("../../engine.zig");
const denoise = @import("../denoise.zig");

const bind = @import("bind.zig");

const Complex = denoise.fft.Complex;
const Fft = denoise.fft.FftType(window_samples);
const assert = std.debug.assert;
const gguf = engine.gguf;

const Network = @This();

alignment: Alignment,
bottleneck: Bottleneck,
decoders: Decoders,
encoders: Encoders,
fft: Fft,
mask: Mask,
power_law: f32,
scratch: Scratch,
window: [window_samples]f32,
workspace: Fft.Workspace,

pub const Windows = struct {
    microphone: *const [window_samples]f32,
    reference: *const [window_samples]f32,
};

const Encoders = struct {
    far_first: EncoderType(.{ .bins = bins, .inputs = 2, .outputs = 16 }),
    far_second: EncoderType(.{ .bins = 128, .inputs = 16, .outputs = 20 }),
    microphone_fifth: EncoderType(.{ .bins = 16, .inputs = 20, .outputs = 20 }),
    microphone_first: EncoderType(.{ .bins = bins, .inputs = 2, .outputs = 16 }),
    microphone_fourth: EncoderType(.{ .bins = 32, .inputs = 20, .outputs = 20 }),
    microphone_second: EncoderType(.{ .bins = 128, .inputs = 16, .outputs = 20 }),
    microphone_third: EncoderType(.{ .bins = 64, .inputs = 40, .outputs = 20 }),
};

const Decoders = struct {
    fifth: DecoderType(.{ .bins = 8, .channels = 20, .layer = .hidden, .outputs = 20 }),
    first: DecoderType(.{ .bins = 128, .channels = 16, .layer = .last, .outputs = mask_channels }),
    fourth: DecoderType(.{ .bins = 16, .channels = 20, .layer = .hidden, .outputs = 20 }),
    second: DecoderType(.{ .bins = 64, .channels = 20, .layer = .hidden, .outputs = 16 }),
    third: DecoderType(.{ .bins = 32, .channels = 20, .layer = .hidden, .outputs = 20 }),
};

const Scratch = struct {
    aligned: [20][64]f32,
    bottleneck: [20][8]f32,
    coefficients: [mask_channels][bins]f32,
    concatenated: [40][64]f32,
    decoded_fifth: [20][16]f32,
    decoded_fourth: [20][32]f32,
    decoded_second: [16][128]f32,
    decoded_third: [20][64]f32,
    encoded_fifth: [20][8]f32,
    encoded_first: [16][128]f32,
    encoded_fourth: [20][16]f32,
    encoded_second: [20][64]f32,
    encoded_third: [20][32]f32,
    enhanced: [2][bins]f32,
    far_features: [2][bins]f32,
    far_first: [16][128]f32,
    far_second: [20][64]f32,
    far_spectrum: [2][bins]f32,
    microphone_features: [2][bins]f32,
    microphone_spectrum: [2][bins]f32,
};

const Layer = enum {
    hidden,
    last,
};

const ConvolutionShape = struct {
    bins: u32,
    inputs: u32,
    outputs: u32,
    stride: u32,
};

const EncoderShape = struct {
    bins: u32,
    inputs: u32,
    outputs: u32,
};

const DecoderShape = struct {
    bins: u32,
    channels: u32,
    layer: Layer,
    outputs: u32,
};

const Kernel = struct {
    row: u32,
    tap: u32,
};

const Alignment = struct {
    key_bias: [heads]f32,
    key_weights: [heads * alignment_channels]f32,
    keys: [heads][lags][alignment_bins]f32,
    query_bias: [heads]f32,
    query_weights: [heads * alignment_channels]f32,
    references: [alignment_channels][lags][alignment_bins]f32,
    similarities: [heads][smooth_rows][lags + 2]f32,
    smooth_bias: [1]f32,
    smooth_weights: [heads * smooth_rows * smooth_taps]f32,

    const Encoded = struct {
        microphone: *const [alignment_channels][alignment_bins]f32,
        reference: *const [alignment_channels][alignment_bins]f32,
    };

    const Projection = struct {
        bias: *const [heads]f32,
        weights: *const [heads * alignment_channels]f32,
    };

    fn bind_weights(alignment: *Alignment, file: *const gguf.File) bind.Error!void {
        assert(file.tensor_count > 0);
        assert(alignment.keys.len == heads);

        const projection = [_]u64{ 1, 1, alignment_channels, heads };
        const smooth = [_]u64{ smooth_taps, smooth_rows, heads, 1 };

        try bind.tensor(file, "align.pconv_mic.weight", &projection, &alignment.query_weights);
        try bind.vector(file, "align.pconv_mic.bias", &alignment.query_bias);
        try bind.tensor(file, "align.pconv_ref.weight", &projection, &alignment.key_weights);
        try bind.vector(file, "align.pconv_ref.bias", &alignment.key_bias);
        try bind.tensor(file, "align.conv.1.weight", &smooth, &alignment.smooth_weights);
        try bind.vector(file, "align.conv.1.bias", &alignment.smooth_bias);
    }

    fn reset(alignment: *Alignment) void {
        assert(alignment.references.len == alignment_channels);
        assert(alignment.similarities.len == heads);

        for (&alignment.keys) |*head| {
            for (head) |*lag| @memset(lag, 0);
        }

        for (&alignment.references) |*channel| {
            for (channel) |*lag| @memset(lag, 0);
        }

        for (&alignment.similarities) |*head| {
            for (head) |*row| @memset(row, 0);
        }
    }

    fn run(
        alignment: *Alignment,
        encoded: Encoded,
        aligned: *[alignment_channels][alignment_bins]f32,
    ) void {
        assert(@intFromPtr(encoded.microphone) != @intFromPtr(encoded.reference));
        assert(!std.math.isNan(encoded.microphone[0][0]));

        var queries: [heads][alignment_bins]f32 = undefined;
        var keys: [heads][alignment_bins]f32 = undefined;

        const query_projection: Projection = .{
            .bias = &alignment.query_bias,
            .weights = &alignment.query_weights,
        };

        const key_projection: Projection = .{
            .bias = &alignment.key_bias,
            .weights = &alignment.key_weights,
        };

        project(query_projection, encoded.microphone, &queries);
        project(key_projection, encoded.reference, &keys);

        for (&alignment.keys, keys) |*head, key| head[lags - 1] = key;
        for (&alignment.references, encoded.reference) |*channel, row| channel[lags - 1] = row;

        var weights: [lags]f32 = undefined;

        alignment.similarity_fill(&queries);
        alignment.attention(&weights);

        for (aligned, &alignment.references) |*row, *channel| {
            @memset(row, 0);

            for (weights, channel) |weight, *lag| {
                for (row, lag) |*value, sample| value.* += sample * weight;
            }
        }

        assert(!std.math.isNan(aligned[0][0]));
    }

    fn similarity_fill(alignment: *Alignment, queries: *const [heads][alignment_bins]f32) void {
        assert(queries.len == heads);
        assert(alignment.similarities[0].len == smooth_rows);

        const count: f32 = @floatFromInt(alignment_bins);
        const root: f32 = @sqrt(count);
        const scale: f32 = 1 / root;

        for (&alignment.similarities, &alignment.keys, queries) |*head, *keys, *query| {
            for (head[smooth_rows - 1][1..][0..lags], keys) |*similarity, *key| {
                var sum: f32 = 0;

                for (key, query) |left, right| sum += left * right;

                similarity.* = sum * scale;
            }
        }
    }

    fn attention(alignment: *const Alignment, weights: *[lags]f32) void {
        assert(weights.len == lags);
        assert(alignment.smooth_weights.len == heads * smooth_rows * smooth_taps);

        for (weights, 0..) |*weight, lag| {
            var sum = alignment.smooth_bias[0];

            for (&alignment.similarities, 0..) |*head, head_index| {
                for (head, 0..) |*row, row_index| {
                    const start = (head_index * smooth_rows + row_index) * smooth_taps;
                    const kernel = alignment.smooth_weights[start..][0..smooth_taps];

                    for (kernel, row[lag..][0..smooth_taps]) |tap, value| sum += tap * value;
                }
            }

            weight.* = sum;
        }

        var peak = weights[0];

        for (weights[1..]) |weight| peak = @max(peak, weight);

        var total: f32 = 0;

        for (weights) |*weight| {
            weight.* = @exp(weight.* - peak);
            total += weight.*;
        }

        for (weights) |*weight| {
            const exponential: f32 = weight.*;

            weight.* = exponential / total;
        }

        assert(total >= 1);
    }

    fn shift(alignment: *Alignment) void {
        assert(lags > 1);
        assert(smooth_rows > 1);

        for (&alignment.keys) |*head| {
            for (0..lags - 1) |lag| head[lag] = head[lag + 1];
        }

        for (&alignment.references) |*channel| {
            for (0..lags - 1) |lag| channel[lag] = channel[lag + 1];
        }

        for (&alignment.similarities) |*head| {
            for (0..smooth_rows - 1) |row| head[row] = head[row + 1];
        }
    }

    fn project(
        projection: Projection,
        input: *const [alignment_channels][alignment_bins]f32,
        output: *[heads][alignment_bins]f32,
    ) void {
        assert(projection.weights.len == heads * alignment_channels);
        assert(!std.math.isNan(input[0][0]));

        for (output, projection.bias, 0..) |*row, offset, head| {
            const start = head * alignment_channels;
            const head_weights = projection.weights[start..][0..alignment_channels];

            @memset(row, offset);

            for (head_weights, input) |weight, *source| {
                for (row, source) |*value, sample| value.* += weight * sample;
            }
        }

        assert(!std.math.isNan(output[0][0]));
    }
};

const Bottleneck = struct {
    feedthrough: [input_count]f32,
    input_bias: [state_count]f32,
    input_matrix: [state_count]Complex,
    input_weights: [state_count * input_count]f32,
    output_bias: [input_count]f32,
    output_matrix: [state_count]Complex,
    output_weights: [input_count * state_count]f32,
    state: [state_count]Complex,
    state_matrix: [state_count]Complex,

    const input_count: u32 = 20 * 8;

    fn bind_weights(bottleneck: *Bottleneck, file: *const gguf.File) bind.Error!void {
        assert(file.tensor_count > 0);
        assert(bottleneck.state.len == state_count);

        const input_shape = [_]u64{ input_count, state_count };
        const output_shape = [_]u64{ state_count, input_count };
        const input_name = "bottleneck.input_proj.weight";
        const output_name = "bottleneck.output_proj.weight";

        try bind.tensor(file, input_name, &input_shape, &bottleneck.input_weights);
        try bind.vector(file, "bottleneck.input_proj.bias", &bottleneck.input_bias);
        try bind.tensor(file, output_name, &output_shape, &bottleneck.output_weights);
        try bind.vector(file, "bottleneck.output_proj.bias", &bottleneck.output_bias);
        try complex_bind(file, "bottleneck.a", &bottleneck.state_matrix);
        try complex_bind(file, "bottleneck.B", &bottleneck.input_matrix);
        try complex_bind(file, "bottleneck.C", &bottleneck.output_matrix);
        try bind.vector(file, "bottleneck.D", &bottleneck.feedthrough);
    }

    fn complex_bind(
        file: *const gguf.File,
        comptime prefix: []const u8,
        target: *[state_count]Complex,
    ) bind.Error!void {
        assert(file.tensor_count > 0);
        assert(prefix.len > 0);

        var real: [state_count]f32 = undefined;
        var imaginary: [state_count]f32 = undefined;

        try bind.vector(file, prefix ++ "_real", &real);
        try bind.vector(file, prefix ++ "_imag", &imaginary);

        for (target, real, imaginary) |*value, part_real, part_imaginary| {
            value.* = .{ .imaginary = part_imaginary, .real = part_real };
        }
    }

    fn reset(bottleneck: *Bottleneck) void {
        assert(bottleneck.state.len == state_count);
        assert(bottleneck.feedthrough.len == input_count);

        @memset(&bottleneck.state, .{ .imaginary = 0, .real = 0 });
    }

    fn run(bottleneck: *Bottleneck, input: *const [20][8]f32, output: *[20][8]f32) void {
        assert(@intFromPtr(input) != @intFromPtr(output));
        assert(!std.math.isNan(input[0][0]));

        var flat: [input_count]f32 = undefined;
        var observed: [state_count]f32 = undefined;

        for (input, 0..) |*row, channel| @memcpy(flat[channel * 8 ..][0..8], row);

        for (&observed, bottleneck.input_bias, 0..) |*value, bias, index| {
            const weights = bottleneck.input_weights[index * input_count ..][0..input_count];
            var sum = bias;

            for (weights, flat) |weight, sample| sum += weight * sample;

            value.* = bottleneck.step(sum, index);
        }

        for (output, 0..) |*row, channel| {
            for (row, 0..) |*value, bin| {
                const index = channel * 8 + bin;
                const weights = bottleneck.output_weights[index * state_count ..][0..state_count];
                var sum: f32 = 0;

                for (weights, observed) |weight, state| sum += weight * state;

                const skip = bottleneck.feedthrough[index] * flat[index];

                value.* = (sum + bottleneck.output_bias[index]) + skip;
            }
        }

        assert(!std.math.isNan(output[0][0]));
    }

    fn step(bottleneck: *Bottleneck, driven: f32, index: usize) f32 {
        assert(index < state_count);
        assert(!std.math.isNan(driven));

        const previous = bottleneck.state[index];
        const decay = bottleneck.state_matrix[index];
        const gain = bottleneck.input_matrix[index];
        const readout = bottleneck.output_matrix[index];
        const rotated_real = decay.real * previous.real - decay.imaginary * previous.imaginary;
        const rotated_imaginary = decay.real * previous.imaginary + decay.imaginary * previous.real;

        const next: Complex = .{
            .imaginary = rotated_imaginary + gain.imaginary * driven,
            .real = rotated_real + gain.real * driven,
        };

        bottleneck.state[index] = next;

        const result: f32 = readout.real * next.real - readout.imaginary * next.imaginary;

        assert(!std.math.isNan(result));

        return result;
    }
};

const Mask = struct {
    basis_imaginary: [basis_count]f32,
    basis_real: [basis_count]f32,
    window: [2][mask_rows][bins + 2]f32,

    fn bind_weights(mask: *Mask, file: *const gguf.File) bind.Error!void {
        assert(file.tensor_count > 0);
        assert(mask.window.len == 2);

        try bind.vector(file, "mask.v_real", &mask.basis_real);
        try bind.vector(file, "mask.v_imag", &mask.basis_imaginary);
    }

    fn reset(mask: *Mask) void {
        assert(mask.window[0].len == mask_rows);
        assert(mask.basis_real.len == basis_count);

        for (&mask.window) |*part| {
            for (part) |*row| @memset(row, 0);
        }
    }

    fn apply(
        mask: *Mask,
        coefficients: *const [mask_channels][bins]f32,
        spectrum: *const [2][bins]f32,
        output: *[2][bins]f32,
    ) void {
        assert(@intFromPtr(spectrum) != @intFromPtr(output));
        assert(!std.math.isNan(coefficients[0][0]));

        @memcpy(mask.window[0][mask_rows - 1][1..][0..bins], &spectrum[0]);
        @memcpy(mask.window[1][mask_rows - 1][1..][0..bins], &spectrum[1]);
        @memset(&output[0], 0);
        @memset(&output[1], 0);

        for (0..mask_rows) |row| {
            for (0..mask_taps) |tap| {
                const kernel: Kernel = .{ .row = @intCast(row), .tap = @intCast(tap) };

                mask.tap_apply(coefficients, kernel, output);
            }
        }

        assert(!std.math.isNan(output[0][0]));
    }

    fn tap_apply(
        mask: *const Mask,
        coefficients: *const [mask_channels][bins]f32,
        kernel: Kernel,
        output: *[2][bins]f32,
    ) void {
        assert(kernel.row < mask_rows);
        assert(kernel.tap < mask_taps);

        const index = kernel.row * mask_taps + kernel.tap;
        const real_source = mask.window[0][kernel.row][kernel.tap..][0..bins];
        const imaginary_source = mask.window[1][kernel.row][kernel.tap..][0..bins];
        const stride = mask_rows * mask_taps;

        for (0..bins) |bin| {
            var weight_real: f32 = 0;
            var weight_imaginary: f32 = 0;

            for (0..basis_count) |basis| {
                const coefficient = coefficients[basis * stride + index][bin];

                weight_real += coefficient * mask.basis_real[basis];
                weight_imaginary += coefficient * mask.basis_imaginary[basis];
            }

            const real = real_source[bin];
            const imaginary = imaginary_source[bin];

            output[0][bin] += weight_real * real - weight_imaginary * imaginary;
            output[1][bin] += weight_real * imaginary + weight_imaginary * real;
        }
    }

    fn shift(mask: *Mask) void {
        assert(mask_rows > 1);
        assert(mask.window.len == 2);

        for (&mask.window) |*part| {
            for (0..mask_rows - 1) |row| part[row] = part[row + 1];
        }
    }
};

pub const bins: u32 = 256;
pub const hop_samples: u32 = 256;
pub const window_samples: u32 = 512;
const alignment_bins: u32 = 64;
const alignment_channels: u32 = 20;
const basis_count: u32 = 3;
const heads: u32 = 16;
const lags: u32 = 16;
const mask_channels: u32 = basis_count * mask_rows * mask_taps;
const mask_rows: u32 = 3;
const mask_taps: u32 = 3;
const norm_epsilon: f32 = 1e-5;
const pad_left: u32 = 1;
const rows: u32 = 4;
const smooth_rows: u32 = 5;
const smooth_taps: u32 = 3;
const spectrum_floor: f32 = 1e-12;
const state_count: u32 = 80;
const taps: u32 = 4;

comptime {
    assert(window_samples == 2 * hop_samples);
    assert(Fft.bins == bins + 1);
    assert(mask_channels == 27);
    assert(pad_left == @divFloor(taps - 1, 2));
}

pub fn init(network: *Network, file: *const gguf.File) bind.Error!void {
    assert(file.tensor_count > 0);
    assert(network.window.len == window_samples);

    const power_law = try file.value("localvqe.power_law_c");

    if (power_law != .float32) return error.ModelMismatch;

    network.power_law = power_law.float32;

    try network.encoders_bind(file);
    try network.alignment.bind_weights(file);
    try network.bottleneck.bind_weights(file);
    try network.decoders_bind(file);
    try network.mask.bind_weights(file);

    network.fft.init();

    for (&network.window, 0..) |*weight, index| {
        const position: f64 = @as(f64, @floatFromInt(index)) + 0.5;
        const phase: f64 = 2 * std.math.pi * position / window_samples;

        weight.* = @floatCast(@sqrt(0.5 - 0.5 * @cos(phase)));
    }

    network.reset();

    assert(network.power_law > 0);
    assert(network.power_law < 1);
}

fn encoders_bind(network: *Network, file: *const gguf.File) bind.Error!void {
    assert(file.tensor_count > 0);
    assert(network.encoders.microphone_first.main.window.len == 2);

    const encoders = &network.encoders;

    try encoders.microphone_first.bind_weights(file, "mic_enc1");
    try encoders.microphone_second.bind_weights(file, "mic_enc2");
    try encoders.far_first.bind_weights(file, "far_enc1");
    try encoders.far_second.bind_weights(file, "far_enc2");
    try encoders.microphone_third.bind_weights(file, "mic_enc3");
    try encoders.microphone_fourth.bind_weights(file, "mic_enc4");
    try encoders.microphone_fifth.bind_weights(file, "mic_enc5");
}

fn decoders_bind(network: *Network, file: *const gguf.File) bind.Error!void {
    assert(file.tensor_count > 0);
    assert(network.decoders.first.residual.window.len == 16);

    const decoders = &network.decoders;

    try decoders.fifth.bind_weights(file, "dec5");
    try decoders.fourth.bind_weights(file, "dec4");
    try decoders.third.bind_weights(file, "dec3");
    try decoders.second.bind_weights(file, "dec2");
    try decoders.first.bind_weights(file, "dec1");
}

pub fn reset(network: *Network) void {
    assert(network.window.len == window_samples);
    assert(network.fft.bitrev[0] == 0);

    const encoders = &network.encoders;

    encoders.far_first.reset();
    encoders.far_second.reset();
    encoders.microphone_fifth.reset();
    encoders.microphone_first.reset();
    encoders.microphone_fourth.reset();
    encoders.microphone_second.reset();
    encoders.microphone_third.reset();

    const decoders = &network.decoders;

    decoders.fifth.reset();
    decoders.first.reset();
    decoders.fourth.reset();
    decoders.second.reset();
    decoders.third.reset();
    network.alignment.reset();
    network.bottleneck.reset();
    network.mask.reset();
}

pub fn process(network: *Network, windows: Windows, output: *[window_samples]f32) void {
    assert(@intFromPtr(windows.microphone) != @intFromPtr(output));
    assert(network.power_law > 0);

    const scratch = &network.scratch;

    network.analyze(windows.microphone, &scratch.microphone_spectrum);
    network.analyze(windows.reference, &scratch.far_spectrum);
    compress(network.power_law, &scratch.microphone_spectrum, &scratch.microphone_features);
    compress(network.power_law, &scratch.far_spectrum, &scratch.far_features);
    network.encode();
    network.decode();
    network.mask.apply(&scratch.coefficients, &scratch.microphone_spectrum, &scratch.enhanced);
    network.synthesize(&scratch.enhanced, output);
    network.shift();

    assert(!std.math.isNan(output[0]));
}

fn analyze(
    network: *Network,
    samples: *const [window_samples]f32,
    spectrum: *[2][bins]f32,
) void {
    assert(samples.len == window_samples);
    assert(network.window[0] > 0);

    var windowed: [window_samples]f32 = undefined;
    var transformed: [Fft.bins]Complex = undefined;

    for (&windowed, samples, network.window) |*value, sample, weight| value.* = sample * weight;

    network.fft.real_forward(&network.workspace, &windowed, &transformed);

    for (&spectrum[0], &spectrum[1], transformed[1..]) |*real, *imaginary, bin| {
        real.* = bin.real;
        imaginary.* = bin.imaginary;
    }

    assert(!std.math.isNan(spectrum[0][0]));
}

fn compress(power_law: f32, spectrum: *const [2][bins]f32, features: *[2][bins]f32) void {
    assert(power_law > 0);
    assert(power_law < 1);

    const exponent = power_law - 1;

    for (
        spectrum[0],
        spectrum[1],
        &features[0],
        &features[1],
    ) |real, imaginary, *out_real, *out_imaginary| {
        const magnitude = @sqrt(real * real + imaginary * imaginary + spectrum_floor);
        const scale = @exp(exponent * @log(magnitude));

        out_real.* = real * scale;
        out_imaginary.* = imaginary * scale;
    }

    assert(!std.math.isNan(features[0][0]));
}

fn encode(network: *Network) void {
    assert(network.scratch.concatenated.len == 2 * alignment_channels);
    assert(network.power_law > 0);

    const scratch = &network.scratch;
    const encoders = &network.encoders;

    encoders.microphone_first.run(&scratch.microphone_features, &scratch.encoded_first);
    encoders.microphone_second.run(&scratch.encoded_first, &scratch.encoded_second);
    encoders.far_first.run(&scratch.far_features, &scratch.far_first);
    encoders.far_second.run(&scratch.far_first, &scratch.far_second);

    const encoded: Alignment.Encoded = .{
        .microphone = &scratch.encoded_second,
        .reference = &scratch.far_second,
    };

    network.alignment.run(encoded, &scratch.aligned);

    @memcpy(scratch.concatenated[0..alignment_channels], &scratch.encoded_second);
    @memcpy(scratch.concatenated[alignment_channels..], &scratch.aligned);

    encoders.microphone_third.run(&scratch.concatenated, &scratch.encoded_third);
    encoders.microphone_fourth.run(&scratch.encoded_third, &scratch.encoded_fourth);
    encoders.microphone_fifth.run(&scratch.encoded_fourth, &scratch.encoded_fifth);
    network.bottleneck.run(&scratch.encoded_fifth, &scratch.bottleneck);

    assert(!std.math.isNan(scratch.bottleneck[0][0]));
}

fn decode(network: *Network) void {
    assert(network.scratch.coefficients.len == mask_channels);
    assert(network.power_law > 0);

    const scratch = &network.scratch;
    const decoders = &network.decoders;

    decoders.fifth.run(
        .{ .previous = &scratch.bottleneck, .skip = &scratch.encoded_fifth },
        &scratch.decoded_fifth,
    );

    decoders.fourth.run(
        .{ .previous = &scratch.decoded_fifth, .skip = &scratch.encoded_fourth },
        &scratch.decoded_fourth,
    );

    decoders.third.run(
        .{ .previous = &scratch.decoded_fourth, .skip = &scratch.encoded_third },
        &scratch.decoded_third,
    );

    decoders.second.run(
        .{ .previous = &scratch.decoded_third, .skip = &scratch.encoded_second },
        &scratch.decoded_second,
    );

    decoders.first.run(
        .{ .previous = &scratch.decoded_second, .skip = &scratch.encoded_first },
        &scratch.coefficients,
    );

    assert(!std.math.isNan(scratch.coefficients[0][0]));
}

fn synthesize(network: *Network, enhanced: *const [2][bins]f32, output: *[window_samples]f32) void {
    assert(network.window[0] > 0);
    assert(output.len == window_samples);

    var spectrum: [Fft.bins]Complex = undefined;
    var signal: [window_samples]f32 = undefined;

    spectrum[0] = .{ .imaginary = 0, .real = 0 };

    for (
        spectrum[1..bins],
        enhanced[0][0 .. bins - 1],
        enhanced[1][0 .. bins - 1],
    ) |*bin, real, imaginary| {
        bin.* = .{ .imaginary = imaginary, .real = real };
    }

    spectrum[bins] = .{ .imaginary = 0, .real = 2 * enhanced[0][bins - 1] };
    network.fft.real_inverse(&network.workspace, &spectrum, &signal);

    for (output, signal, network.window) |*sample, value, weight| sample.* = value * weight;

    assert(!std.math.isNan(output[0]));
}

fn shift(network: *Network) void {
    assert(network.window.len == window_samples);
    assert(network.power_law > 0);

    const encoders = &network.encoders;

    encoders.far_first.shift();
    encoders.far_second.shift();
    encoders.microphone_fifth.shift();
    encoders.microphone_first.shift();
    encoders.microphone_fourth.shift();
    encoders.microphone_second.shift();
    encoders.microphone_third.shift();

    const decoders = &network.decoders;

    decoders.fifth.shift();
    decoders.first.shift();
    decoders.fourth.shift();
    decoders.second.shift();
    decoders.third.shift();
    network.alignment.shift();
    network.mask.shift();
}

fn silu(value: f32) f32 {
    assert(!std.math.isNan(value));
    assert(!std.math.isInf(value));

    const result: f32 = value / (1 + @exp(-value));

    assert(result >= -0.28);

    return result;
}

fn NormType(comptime channels: u32) type {
    comptime assert(channels > 0);
    comptime assert(channels <= 64);

    return struct {
        bias: [channels]f32,
        weight: [channels]f32,

        const Norm = @This();

        fn bind_weights(
            norm: *Norm,
            file: *const gguf.File,
            comptime prefix: []const u8,
        ) bind.Error!void {
            assert(file.tensor_count > 0);
            assert(prefix.len > 0);

            try bind.vector(file, prefix ++ ".weight", &norm.weight);
            try bind.vector(file, prefix ++ ".bias", &norm.bias);
        }

        fn apply(
            norm: *const Norm,
            comptime width: u32,
            input: *const [channels][width]f32,
            output: *[channels][width]f32,
        ) void {
            assert(@intFromPtr(input) != @intFromPtr(output));
            assert(width > 0);

            const count: f64 = @floatFromInt(channels * width);
            var sum: f64 = 0;
            var spread: f64 = 0;

            for (input) |*row| {
                for (row) |value| sum += value;
            }

            const mean: f32 = @floatCast(sum / count);

            for (input) |*row| {
                for (row) |value| spread += (value - mean) * (value - mean);
            }

            const variance: f32 = @floatCast(spread / count);
            const deviation: f32 = @sqrt(variance + norm_epsilon);
            const scale: f32 = 1 / deviation;

            for (output, input, norm.weight, norm.bias) |*target, *source, weight, bias| {
                for (target, source) |*value, sample| {
                    value.* = (sample - mean) * scale * weight + bias;
                }
            }

            assert(!std.math.isNan(output[0][0]));
        }
    };
}

fn ConvolutionType(comptime shape: ConvolutionShape) type {
    comptime assert(shape.stride >= 1);
    comptime assert(shape.stride <= 2);

    const inputs = shape.inputs;
    const outputs = shape.outputs;
    const bins_in = shape.bins;
    const stride = shape.stride;
    const bins_out = @divExact(bins_in, stride);
    const padded = bins_in + taps - 1;

    return struct {
        bias: [outputs]f32,
        weights: [outputs * inputs * rows * taps]f32,
        window: [inputs][rows][padded]f32,

        const Convolution = @This();

        fn bind_weights(
            convolution: *Convolution,
            file: *const gguf.File,
            comptime prefix: []const u8,
        ) bind.Error!void {
            assert(file.tensor_count > 0);
            assert(prefix.len > 0);

            const dimensions = [_]u64{ taps, rows, inputs, outputs };

            try bind.tensor(file, prefix ++ ".weight", &dimensions, &convolution.weights);
            try bind.vector(file, prefix ++ ".bias", &convolution.bias);
        }

        fn reset(convolution: *Convolution) void {
            assert(convolution.window.len == inputs);
            assert(convolution.bias.len == outputs);

            for (&convolution.window) |*channel| {
                for (channel) |*row| @memset(row, 0);
            }
        }

        fn run(
            convolution: *Convolution,
            input: *const [inputs][bins_in]f32,
            output: *[outputs][bins_out]f32,
        ) void {
            assert(convolution.window.len == inputs);
            assert(!std.math.isNan(input[0][0]));

            for (&convolution.window, input) |*channel, *frame| {
                @memcpy(channel[rows - 1][pad_left..][0..bins_in], frame);
            }

            for (output, 0..) |*result, channel_out| {
                var sum: [bins_out]f32 = @splat(0);

                for (0..inputs) |channel_in| {
                    const start = (channel_out * inputs + channel_in) * rows * taps;
                    const kernel = convolution.weights[start..][0 .. rows * taps];

                    accumulate(&sum, kernel, &convolution.window[channel_in]);
                }

                for (result, sum) |*value, total| value.* = total + convolution.bias[channel_out];
            }

            assert(!std.math.isNan(output[0][0]));
        }

        fn accumulate(
            sum: *[bins_out]f32,
            kernel: *const [rows * taps]f32,
            channel: *const [rows][padded]f32,
        ) void {
            assert(kernel.len == rows * taps);
            assert(channel.len == rows);

            for (channel, 0..) |*row, row_index| {
                for (kernel[row_index * taps ..][0..taps], 0..) |weight, tap| {
                    for (sum, 0..) |*value, bin| value.* += weight * row[bin * stride + tap];
                }
            }
        }

        fn shift(convolution: *Convolution) void {
            assert(rows > 1);
            assert(convolution.window.len == inputs);

            for (&convolution.window) |*channel| {
                for (0..rows - 1) |row| channel[row] = channel[row + 1];
            }
        }
    };
}

fn EncoderType(comptime shape: EncoderShape) type {
    comptime assert(shape.bins % 2 == 0);
    comptime assert(shape.outputs > 0);

    const inputs = shape.inputs;
    const outputs = shape.outputs;
    const bins_in = shape.bins;
    const bins_out = @divExact(bins_in, 2);

    const main_shape: ConvolutionShape = .{
        .bins = bins_in,
        .inputs = inputs,
        .outputs = outputs,
        .stride = 2,
    };

    const residual_shape: ConvolutionShape = .{
        .bins = bins_out,
        .inputs = outputs,
        .outputs = outputs,
        .stride = 1,
    };

    return struct {
        hidden: [outputs][bins_out]f32,
        main: ConvolutionType(main_shape),
        main_norm: NormType(inputs),
        normalized_hidden: [outputs][bins_out]f32,
        normalized_input: [inputs][bins_in]f32,
        residual: ConvolutionType(residual_shape),
        residual_norm: NormType(outputs),

        const Encoder = @This();

        fn bind_weights(
            encoder: *Encoder,
            file: *const gguf.File,
            comptime prefix: []const u8,
        ) bind.Error!void {
            assert(file.tensor_count > 0);
            assert(prefix.len > 0);

            try encoder.main_norm.bind_weights(file, prefix ++ ".norm");
            try encoder.main.bind_weights(file, prefix ++ ".conv");
            try encoder.residual_norm.bind_weights(file, prefix ++ ".resblock.norm");
            try encoder.residual.bind_weights(file, prefix ++ ".resblock.conv");
        }

        fn reset(encoder: *Encoder) void {
            assert(encoder.hidden.len == outputs);
            assert(encoder.normalized_input.len == inputs);

            encoder.main.reset();
            encoder.residual.reset();
        }

        fn run(
            encoder: *Encoder,
            input: *const [inputs][bins_in]f32,
            output: *[outputs][bins_out]f32,
        ) void {
            assert(@intFromPtr(input) != @intFromPtr(output));
            assert(!std.math.isNan(input[0][0]));

            encoder.main_norm.apply(bins_in, input, &encoder.normalized_input);
            encoder.main.run(&encoder.normalized_input, &encoder.hidden);

            for (&encoder.hidden) |*row| {
                for (row) |*value| value.* = silu(value.*);
            }

            encoder.residual_norm.apply(bins_out, &encoder.hidden, &encoder.normalized_hidden);
            encoder.residual.run(&encoder.normalized_hidden, output);

            for (output, &encoder.hidden) |*row, *hidden| {
                for (row, hidden) |*value, shortcut| value.* = silu(value.*) + shortcut;
            }

            assert(!std.math.isNan(output[0][0]));
        }

        fn shift(encoder: *Encoder) void {
            assert(encoder.hidden.len == outputs);
            assert(encoder.normalized_hidden.len == outputs);

            encoder.main.shift();
            encoder.residual.shift();
        }
    };
}

fn DecoderType(comptime shape: DecoderShape) type {
    comptime assert(shape.channels > 0);
    comptime assert(shape.outputs > 0);

    const channels = shape.channels;
    const bins_in = shape.bins;
    const outputs = shape.outputs;

    return struct {
        deconvolution: ConvolutionType(.{
            .bins = bins_in,
            .inputs = channels,
            .outputs = 2 * outputs,
            .stride = 1,
        }),
        deconvolution_norm: NormType(channels),
        expanded: [2 * outputs][bins_in]f32,
        normalized: [channels][bins_in]f32,
        refined: [channels][bins_in]f32,
        residual: ConvolutionType(.{
            .bins = bins_in,
            .inputs = channels,
            .outputs = channels,
            .stride = 1,
        }),
        residual_norm: NormType(channels),
        skip_bias: [channels]f32,
        skip_norm: NormType(channels),
        skip_weights: [channels * channels]f32,
        summed: [channels][bins_in]f32,

        const Decoder = @This();

        const Sources = struct {
            previous: *const [channels][bins_in]f32,
            skip: *const [channels][bins_in]f32,
        };

        fn bind_weights(
            decoder: *Decoder,
            file: *const gguf.File,
            comptime prefix: []const u8,
        ) bind.Error!void {
            assert(file.tensor_count > 0);
            assert(prefix.len > 0);

            const skip = [_]u64{ 1, 1, channels, channels };

            try decoder.skip_norm.bind_weights(file, prefix ++ ".skip_norm");
            try bind.tensor(file, prefix ++ ".skip_conv.weight", &skip, &decoder.skip_weights);
            try bind.vector(file, prefix ++ ".skip_conv.bias", &decoder.skip_bias);
            try decoder.residual_norm.bind_weights(file, prefix ++ ".resblock.norm");
            try decoder.residual.bind_weights(file, prefix ++ ".resblock.conv");
            try decoder.deconvolution_norm.bind_weights(file, prefix ++ ".deconv.norm");
            try decoder.deconvolution.bind_weights(file, prefix ++ ".deconv.conv");
        }

        fn reset(decoder: *Decoder) void {
            assert(decoder.summed.len == channels);
            assert(decoder.expanded.len == 2 * outputs);

            decoder.residual.reset();
            decoder.deconvolution.reset();
        }

        fn run(decoder: *Decoder, sources: Sources, output: *[outputs][2 * bins_in]f32) void {
            assert(@intFromPtr(sources.previous) != @intFromPtr(sources.skip));
            assert(!std.math.isNan(sources.previous[0][0]));

            decoder.skip_norm.apply(bins_in, sources.skip, &decoder.normalized);
            decoder.skip_project(sources.previous);
            decoder.residual_norm.apply(bins_in, &decoder.summed, &decoder.normalized);
            decoder.residual.run(&decoder.normalized, &decoder.refined);

            for (&decoder.refined, &decoder.summed) |*row, *shortcut| {
                for (row, shortcut) |*value, sum| value.* = silu(value.*) + sum;
            }

            decoder.deconvolution_norm.apply(bins_in, &decoder.refined, &decoder.normalized);
            decoder.deconvolution.run(&decoder.normalized, &decoder.expanded);

            for (
                output,
                decoder.expanded[0..outputs],
                decoder.expanded[outputs..],
            ) |*row, *low, *high| {
                @memcpy(row[0..bins_in], low);
                @memcpy(row[bins_in..], high);
            }

            if (shape.layer == .hidden) {
                for (output) |*row| {
                    for (row) |*value| value.* = silu(value.*);
                }
            }

            assert(!std.math.isNan(output[0][0]));
        }

        fn skip_project(decoder: *Decoder, previous: *const [channels][bins_in]f32) void {
            assert(decoder.skip_weights.len == channels * channels);
            assert(!std.math.isNan(decoder.normalized[0][0]));

            for (&decoder.summed, 0..) |*row, channel_out| {
                const weights = decoder.skip_weights[channel_out * channels ..][0..channels];
                var sum: [bins_in]f32 = @splat(0);

                for (weights, &decoder.normalized) |weight, *source| {
                    for (&sum, source) |*value, sample| value.* += weight * sample;
                }

                for (row, sum, previous[channel_out]) |*value, total, shortcut| {
                    value.* = shortcut + (total + decoder.skip_bias[channel_out]);
                }
            }

            assert(!std.math.isNan(decoder.summed[0][0]));
        }

        fn shift(decoder: *Decoder) void {
            assert(decoder.summed.len == channels);
            assert(decoder.normalized.len == channels);

            decoder.residual.shift();
            decoder.deconvolution.shift();
        }
    };
}

const testing = std.testing;

test "a convolution reads its frame and the three before it, padded one bin on the left" {
    const Convolution = ConvolutionType(.{ .bins = 8, .inputs = 1, .outputs = 1, .stride = 1 });

    var convolution: Convolution = undefined;

    convolution.reset();
    convolution.bias = .{0.5};
    convolution.weights = @splat(0);
    convolution.weights[3 * taps + 1] = 1;
    convolution.weights[0 * taps + 2] = 10;

    var output: [1][8]f32 = undefined;

    for (0..rows) |frame| {
        var input: [1][8]f32 = undefined;

        for (&input[0], 0..) |*value, bin| value.* = @floatFromInt(100 * frame + bin);

        convolution.run(&input, &output);

        if (frame + 1 < rows) convolution.shift();
    }

    for (output[0], 0..) |value, bin| {
        const current: f32 = @floatFromInt(300 + bin);
        const oldest: f32 = if (bin + 1 < 8) @floatFromInt(bin + 1) else 0;

        try testing.expectEqual(0.5 + current + 10 * oldest, value);
    }
}

test "a stride of two reads every other bin of the padded row" {
    const Convolution = ConvolutionType(.{ .bins = 8, .inputs = 1, .outputs = 1, .stride = 2 });

    var convolution: Convolution = undefined;

    convolution.reset();
    convolution.bias = .{0};
    convolution.weights = @splat(0);
    convolution.weights[3 * taps + 0] = 1;

    var input: [1][8]f32 = undefined;
    var output: [1][4]f32 = undefined;

    for (&input[0], 0..) |*value, bin| value.* = @floatFromInt(bin + 1);

    convolution.run(&input, &output);

    try testing.expectEqualSlices(f32, &.{ 0, 2, 4, 6 }, &output[0]);
}

test "the group norm leaves every channel with the shared mean and spread it was given" {
    const Norm = NormType(2);

    const norm: Norm = .{ .bias = .{ 0, 3 }, .weight = .{ 1, 2 } };
    const input: [2][4]f32 = .{ .{ 1, 2, 3, 4 }, .{ 5, 6, 7, 8 } };
    var output: [2][4]f32 = undefined;

    norm.apply(4, &input, &output);

    const deviation: f32 = @sqrt(@as(f32, 5.25) + norm_epsilon);

    for (input, output, norm.weight, norm.bias) |row_in, row_out, weight, bias| {
        for (row_in, row_out) |value, normalized| {
            const expected = (value - 4.5) / deviation * weight + bias;

            try testing.expectApproxEqAbs(expected, normalized, 1e-6);
        }
    }
}

test "a mask whose current centre tap is one returns the spectrum it was given" {
    var mask: Mask = undefined;

    mask.reset();
    mask.basis_real = .{ 1, -0.5, -0.5 };
    mask.basis_imaginary = .{ 0, 0.8660254, -0.8660254 };

    var coefficients: [mask_channels][bins]f32 = undefined;

    for (&coefficients) |*row| @memset(row, 0);

    @memset(&coefficients[(mask_rows - 1) * mask_taps + 1], 1);

    var spectrum: [2][bins]f32 = undefined;

    for (&spectrum[0], &spectrum[1], 0..) |*real, *imaginary, bin| {
        real.* = @floatFromInt(bin);
        imaginary.* = -@as(f32, @floatFromInt(bin));
    }

    var output: [2][bins]f32 = undefined;

    mask.apply(&coefficients, &spectrum, &output);

    try testing.expectEqualSlices(f32, &spectrum[0], &output[0]);
    try testing.expectEqualSlices(f32, &spectrum[1], &output[1]);
}
