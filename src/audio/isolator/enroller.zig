const std = @import("std");

const engine = @import("../../engine.zig");

const bind = @import("bind.zig");
const Matrix = @import("matrix.zig");
const Pool = @import("pool.zig");
const Speaker = @import("speaker.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const cpu = engine.cpu;
const onnx = engine.onnx;

const Enroller = @This();

blocks: [blocks_count]Block,
buffers: Buffers,
filters: Filters,
keys: Keys,
stem: Layer,
transform: Matrix,

pub const samples: u32 = 48000;
const blocks_count: u32 = 3;
const branches: u32 = 7;
const channels: u32 = 512;
const epsilon_magnitude: f32 = 9.999999960041972e-13;
const epsilon_mel: f32 = 1.1920928955078125e-07;
const epsilon_normalization: f32 = 9.999999747378752e-06;
const fbank_frames: u32 = 298;
const fbank_hop: u32 = 160;
const fbank_window: u32 = 400;
const hop: u32 = 128;
const mels: u32 = 80;
const padding: u32 = 256;
const padding_max: u32 = 4;
const preemphasis: f32 = 0.9700000286102295;
const sample_scale: f32 = 32768;
const squeeze: u32 = 128;
const stem_padding: u32 = 2;
const stem_taps: u32 = 5;
const taps: u32 = 3;
const width: u32 = 64;
const window: u32 = 512;
const padded_samples: u32 = samples + 2 * padding;
const spectrum_size: u32 = 2 * Speaker.bins;
const band_shape: Matrix.Shape = .{ .columns = squeeze, .rows = channels };
const branch_shape: Matrix.Shape = .{ .columns = width, .rows = width };
const excite_shape: Matrix.Shape = .{ .columns = channels, .rows = squeeze };
const filter_shape: Matrix.Shape = .{ .columns = Speaker.bins, .rows = fbank_window };
const mel_shape: Matrix.Shape = .{ .columns = mels, .rows = Speaker.bins };
const pairs_shape: Matrix.Shape = .{ .columns = 2 * squeeze, .rows = squeeze };
const pointwise_shape: Matrix.Shape = .{ .columns = channels, .rows = channels };
const squeeze_shape: Matrix.Shape = .{ .columns = squeeze, .rows = channels };
const stem_shape: Matrix.Shape = .{ .columns = channels, .rows = mels };
const transform_shape: Matrix.Shape = .{ .columns = spectrum_size, .rows = window };
const branch_floats: u32 = taps * Matrix.size_of(branch_shape) + 3 * width;
const filters_floats: u32 = 2 * Matrix.size_of(filter_shape) + Matrix.size_of(mel_shape);
const pointwise_floats: u32 = Matrix.size_of(pointwise_shape) + 3 * channels;
const stem_floats: u32 = stem_taps * Matrix.size_of(stem_shape) + 3 * channels;

const block_floats: u32 = branches * branch_floats + 2 * pointwise_floats +
    Matrix.size_of(excite_shape) + channels + Matrix.size_of(squeeze_shape) + squeeze;

const keys_floats: u32 = Speaker.bands * (Matrix.size_of(band_shape) + squeeze) +
    Matrix.size_of(pairs_shape) + 2 * squeeze;

const weights_floats: u32 = Matrix.size_of(transform_shape) + filters_floats + stem_floats +
    blocks_count * block_floats + keys_floats;

comptime {
    assert(Speaker.frames == fbank_frames);
    assert(Speaker.frames_enrollment == @divFloor(padded_samples - window, hop) + 1);
    assert(fbank_frames == @divFloor(samples - fbank_window, fbank_hop) + 1);
    assert((branches + 1) * width == channels);
}

const Normalization = struct {
    scale: []f32,
    shift: []f32,
};

const Layer = struct {
    bias: []f32,
    normalization: Normalization,
    taps: [stem_taps]Matrix,
};

const Pointwise = struct {
    bias: []f32,
    matrix: Matrix,
    normalization: Normalization,
};

const Branch = struct {
    bias: []f32,
    normalization: Normalization,
    taps: [taps]Matrix,
};

const Block = struct {
    branches: [branches]Branch,
    dilation: u32,
    excite: Matrix,
    excite_bias: []f32,
    first: Pointwise,
    last: Pointwise,
    squeeze: Matrix,
    squeeze_bias: []f32,
};

const Filters = struct {
    imaginary: Matrix,
    mel: Matrix,
    real: Matrix,
};

const Keys = struct {
    bands: [Speaker.bands]Matrix,
    bands_bias: []f32,
    pairs: Matrix,
    pairs_bias: []f32,
};

const Buffers = struct {
    branch: []f32,
    first: []f32,
    frames: []f32,
    hidden: []f32,
    imaginary: []f32,
    mel: []f32,
    padded: []f32,
    real: []f32,
    second: []f32,
    spectrum: []f32,
    third: []f32,
};

const KeysContext = struct {
    enroller: *const Enroller,
    speaker: *Speaker,
};

pub fn init(
    enroller: *Enroller,
    allocator: Allocator,
    graph: *const onnx.Graph,
) (Allocator.Error || bind.Error)!void {
    assert(graph.tensor_count > 0);
    assert(blocks_count == 3);

    enroller.buffers = try buffers_reserve(allocator);

    var region: bind.Region = .of(try allocator.alloc(f32, weights_floats));
    const transform = try bind.source(graph, "stft.w", &.{ spectrum_size, 1, window });
    const placement = bind.transposed_of(transform_shape, 0);

    enroller.transform = bind.packed_matrix(&region, &transform, transform_shape, placement);
    enroller.filters = try filters_bind(&region, graph);
    enroller.stem = try stem_bind(&region, graph);

    inline for (0..blocks_count) |index| {
        enroller.blocks[index] = try block_bind(&region, graph, index + 2);
    }

    enroller.keys = try keys_bind(&region, graph);

    assert(region.used == weights_floats);
}

fn buffers_reserve(allocator: Allocator) Allocator.Error!Buffers {
    assert(fbank_frames > 0);
    assert(padding_max >= stem_padding);

    const rows = fbank_frames + 2 * padding_max;

    return .{
        .branch = try allocator.alloc(f32, rows * width),
        .first = try allocator.alloc(f32, fbank_frames * channels),
        .frames = try allocator.alloc(f32, fbank_frames * fbank_window),
        .hidden = try allocator.alloc(f32, fbank_frames * channels),
        .imaginary = try allocator.alloc(f32, fbank_frames * Speaker.bins),
        .mel = try allocator.alloc(f32, (fbank_frames + 2 * stem_padding) * mels),
        .padded = try allocator.alloc(f32, padded_samples),
        .real = try allocator.alloc(f32, fbank_frames * Speaker.bins),
        .second = try allocator.alloc(f32, fbank_frames * channels),
        .spectrum = try allocator.alloc(f32, Speaker.frames_enrollment * spectrum_size),
        .third = try allocator.alloc(f32, fbank_frames * channels),
    };
}

fn filters_bind(region: *bind.Region, graph: *const onnx.Graph) bind.Error!Filters {
    assert(fbank_window == 400);
    assert(mels == 80);

    const real = try bind.source(graph, "fbank.cr", &.{ fbank_window, Speaker.bins });
    const imaginary = try bind.source(graph, "fbank.ci", &.{ fbank_window, Speaker.bins });
    const mel = try bind.source(graph, "fbank.mel", &.{ Speaker.bins, mels });
    const filter_placement = bind.rows_of(filter_shape, 0);

    return .{
        .imaginary = bind.packed_matrix(region, &imaginary, filter_shape, filter_placement),
        .mel = bind.packed_matrix(region, &mel, mel_shape, bind.rows_of(mel_shape, 0)),
        .real = bind.packed_matrix(region, &real, filter_shape, filter_placement),
    };
}

fn normalization_bind(
    region: *bind.Region,
    graph: *const onnx.Graph,
    comptime prefix: []const u8,
    size: u32,
) bind.Error!Normalization {
    assert(size > 0);
    assert(prefix.len > 0);

    const scale = try bind.vector(region, graph, prefix ++ ".weight", &.{size});
    const shift = try bind.vector(region, graph, prefix ++ ".bias", &.{size});
    const mean = try bind.source(graph, prefix ++ ".running_mean", &.{size});
    const variance = try bind.source(graph, prefix ++ ".running_var", &.{size});

    for (scale, shift, 0..) |*factor, *offset, index| {
        const spread = variance.at(@intCast(index));
        if (spread < 0) return error.ModelMismatch;

        factor.* /= @sqrt(spread + epsilon_normalization);
        offset.* -= mean.at(@intCast(index)) * factor.*;
    }

    return .{ .scale = scale, .shift = shift };
}

fn convolution_taps(
    region: *bind.Region,
    from: bind.Source,
    shape: Matrix.Shape,
    comptime count: u32,
) [count]Matrix {
    comptime assert(count > 0);

    assert(shape.rows > 0);
    assert(shape.columns > 0);
    assert(from.count == count * shape.rows * shape.columns);

    var result: [count]Matrix = undefined;

    for (&result, 0..) |*tap, index| {
        const placement: bind.Placement = .{
            .column_stride = shape.rows * count,
            .offset = @intCast(index),
            .row_stride = count,
        };

        tap.* = bind.packed_matrix(region, &from, shape, placement);
    }

    return result;
}

fn stem_bind(region: *bind.Region, graph: *const onnx.Graph) bind.Error!Layer {
    assert(mels == 80);
    assert(stem_taps == 5);

    const dims = [_]i64{ channels, mels, stem_taps };
    const weights = try bind.source(graph, "spk.layer1.conv.weight", &dims);

    return .{
        .bias = try bind.vector(region, graph, "spk.layer1.conv.bias", &.{channels}),
        .normalization = try normalization_bind(region, graph, "spk.layer1.bn", channels),
        .taps = convolution_taps(region, weights, stem_shape, stem_taps),
    };
}

fn pointwise_bind(
    region: *bind.Region,
    graph: *const onnx.Graph,
    comptime prefix: []const u8,
) bind.Error!Pointwise {
    assert(prefix.len > 0);
    assert(channels == 512);

    const weights = try bind.source(graph, prefix ++ ".conv.weight", &.{ channels, channels, 1 });
    const placement = bind.transposed_of(pointwise_shape, 0);

    return .{
        .bias = try bind.vector(region, graph, prefix ++ ".conv.bias", &.{channels}),
        .matrix = bind.packed_matrix(region, &weights, pointwise_shape, placement),
        .normalization = try normalization_bind(region, graph, prefix ++ ".bn", channels),
    };
}

fn block_bind(
    region: *bind.Region,
    graph: *const onnx.Graph,
    comptime layer: u32,
) bind.Error!Block {
    comptime assert(layer >= 2);
    comptime assert(layer <= 4);

    const prefix = std.fmt.comptimePrint("spk.layer{d}.se_res2block.", .{layer});
    const exciting = try bind.source(graph, prefix ++ "3.linear2.weight", &.{ channels, squeeze });
    const squeezing = try bind.source(graph, prefix ++ "3.linear1.weight", &.{ squeeze, channels });
    const excite_placement = bind.transposed_of(excite_shape, 0);
    const squeeze_placement = bind.transposed_of(squeeze_shape, 0);

    var result: Block = .{
        .branches = undefined,
        .dilation = layer,
        .excite = bind.packed_matrix(region, &exciting, excite_shape, excite_placement),
        .excite_bias = try bind.vector(region, graph, prefix ++ "3.linear2.bias", &.{channels}),
        .first = try pointwise_bind(region, graph, prefix ++ "0"),
        .last = try pointwise_bind(region, graph, prefix ++ "2"),
        .squeeze = bind.packed_matrix(region, &squeezing, squeeze_shape, squeeze_placement),
        .squeeze_bias = try bind.vector(region, graph, prefix ++ "3.linear1.bias", &.{squeeze}),
    };

    inline for (0..branches) |index| {
        result.branches[index] = try branch_bind(region, graph, prefix ++ "1", index);
    }

    return result;
}

fn branch_bind(
    region: *bind.Region,
    graph: *const onnx.Graph,
    comptime prefix: []const u8,
    comptime index: u32,
) bind.Error!Branch {
    comptime assert(prefix.len > 0);
    comptime assert(index < branches);

    assert(width == 64);

    const convolution = std.fmt.comptimePrint("{s}.convs.{d}", .{ prefix, index });
    const normalization = std.fmt.comptimePrint("{s}.bns.{d}", .{ prefix, index });
    const weights = try bind.source(graph, convolution ++ ".weight", &.{ width, width, taps });

    return .{
        .bias = try bind.vector(region, graph, convolution ++ ".bias", &.{width}),
        .normalization = try normalization_bind(region, graph, normalization, width),
        .taps = convolution_taps(region, weights, branch_shape, taps),
    };
}

fn keys_bind(region: *bind.Region, graph: *const onnx.Graph) bind.Error!Keys {
    assert(Speaker.bands == 32);
    assert(squeeze == Speaker.heads * Speaker.head_size);

    const bands_dims = [_]i64{ Speaker.bands, channels, squeeze };
    const projections = try bind.source(graph, "onnx::MatMul_578", &bands_dims);
    const pairs = try bind.source(graph, "onnx::MatMul_579", &.{ squeeze, 2 * squeeze });
    var result: Keys = undefined;

    for (&result.bands, 0..) |*band, index| {
        const offset: u32 = @intCast(index * channels * squeeze);
        const placement = bind.rows_of(band_shape, offset);

        band.* = bind.packed_matrix(region, &projections, band_shape, placement);
    }

    result.bands_bias = try bind.vector(region, graph, "lb", &.{ Speaker.bands, 1, squeeze });
    result.pairs = bind.packed_matrix(region, &pairs, pairs_shape, bind.rows_of(pairs_shape, 0));
    result.pairs_bias = try bind.vector(region, graph, "bkv", &.{2 * squeeze});

    return result;
}

pub fn enroll(
    enroller: *Enroller,
    pool: *const Pool,
    utterance: *const [samples]f32,
    speaker: *Speaker,
) void {
    assert(utterance.len == samples);
    assert(enroller.buffers.padded.len == padded_samples);

    enroller.magnitudes_compute(pool, utterance, speaker);
    enroller.filterbank_compute(pool, utterance);
    enroller.stem_compute(pool);

    for (&enroller.blocks) |*block| enroller.block_compute(pool, block);

    const context: KeysContext = .{ .enroller = enroller, .speaker = speaker };

    pool.run(.{ .context = &context, .count = Speaker.bands, .run = keys_run });
}

fn magnitudes_compute(
    enroller: *Enroller,
    pool: *const Pool,
    utterance: *const [samples]f32,
    speaker: *Speaker,
) void {
    assert(utterance.len == samples);
    assert(padding < samples);

    const padded = enroller.buffers.padded;

    for (0..padding) |index| {
        padded[index] = utterance[padding - index];
        padded[padding + samples + index] = utterance[samples - 2 - index];
    }

    @memcpy(padded[padding..][0..samples], utterance);

    const product: Pool.Product = .{
        .input = .{ .rows = Speaker.frames_enrollment, .stride = hop, .values = padded },
        .matrix = &enroller.transform,
        .output = .{ .stride = spectrum_size, .values = enroller.buffers.spectrum },
        .product = .{ .bias = null, .mode = .assign },
    };

    pool.multiply(&product);

    for (0..Speaker.frames_enrollment) |frame| {
        const spectrum = enroller.buffers.spectrum[frame * spectrum_size ..][0..spectrum_size];
        var energy: f32 = 0;
        var magnitudes: [Speaker.bins]f32 = undefined;

        for (&magnitudes, 0..) |*magnitude, bin| {
            const real = spectrum[bin];
            const imaginary = spectrum[Speaker.bins + bin];

            magnitude.* = @sqrt(real * real + imaginary * imaginary);
            energy += magnitude.* * magnitude.*;
        }

        const norm: f32 = @max(@sqrt(energy), epsilon_magnitude);

        for (magnitudes, 0..) |magnitude, bin| {
            const cell: Matrix.Cell = .{ .column = @intCast(frame), .row = @intCast(bin) };

            speaker.magnitude_set(cell, magnitude / norm);
        }
    }
}

fn filterbank_compute(enroller: *Enroller, pool: *const Pool, utterance: *const [samples]f32) void {
    assert(utterance.len == samples);
    assert(enroller.buffers.frames.len == fbank_frames * fbank_window);

    const buffers = &enroller.buffers;

    for (0..fbank_frames) |frame| {
        const row = buffers.frames[frame * fbank_window ..][0..fbank_window];
        var total: f32 = 0;

        for (row, utterance[frame * fbank_hop ..][0..fbank_window]) |*value, sample| {
            value.* = sample * sample_scale;
            total += value.*;
        }

        const mean = total / @as(f32, fbank_window);

        for (row) |*value| value.* -= mean;

        var index: u32 = fbank_window - 1;

        while (index > 0) : (index -= 1) row[index] -= preemphasis * row[index - 1];

        row[0] -= preemphasis * row[0];
    }

    const frames: Matrix.Input = .{
        .rows = fbank_frames,
        .stride = fbank_window,
        .values = buffers.frames,
    };

    const real: Pool.Product = .{
        .input = frames,
        .matrix = &enroller.filters.real,
        .output = .{ .stride = Speaker.bins, .values = buffers.real },
        .product = .{ .bias = null, .mode = .assign },
    };

    const imaginary: Pool.Product = .{
        .input = frames,
        .matrix = &enroller.filters.imaginary,
        .output = .{ .stride = Speaker.bins, .values = buffers.imaginary },
        .product = .{ .bias = null, .mode = .assign },
    };

    pool.multiply(&real);
    pool.multiply(&imaginary);
    enroller.mel_compute();
}

fn mel_compute(enroller: *Enroller) void {
    assert(enroller.buffers.real.len == fbank_frames * Speaker.bins);
    assert(enroller.buffers.mel.len == (fbank_frames + 2 * stem_padding) * mels);

    const buffers = &enroller.buffers;

    for (buffers.real, buffers.imaginary) |*real, imaginary| {
        real.* = real.* * real.* + imaginary * imaginary;
    }

    const mel = buffers.mel[stem_padding * mels ..][0 .. fbank_frames * mels];
    const output: Matrix.Output = .{ .stride = mels, .values = mel };

    const power: Matrix.Input = .{
        .rows = fbank_frames,
        .stride = Speaker.bins,
        .values = buffers.real,
    };

    @memset(buffers.mel, 0);
    enroller.filters.mel.multiply(&power, &output, &.{ .bias = null, .mode = .assign });

    for (mel) |*value| value.* = @log(@max(value.*, epsilon_mel));

    for (0..mels) |bin| {
        var total: f32 = 0;

        for (0..fbank_frames) |frame| total += mel[frame * mels + bin];

        const mean = total / @as(f32, fbank_frames);

        for (0..fbank_frames) |frame| mel[frame * mels + bin] -= mean;
    }
}

fn stem_compute(enroller: *Enroller, pool: *const Pool) void {
    assert(enroller.buffers.hidden.len == fbank_frames * channels);
    assert(stem_taps == 2 * stem_padding + 1);

    const hidden = enroller.buffers.hidden;
    const layer = &enroller.stem;

    for (&layer.taps, 0..) |*tap, index| {
        const mode: Matrix.Mode = if (index == 0) .assign else .accumulate;

        const input: Matrix.Input = .{
            .rows = fbank_frames,
            .stride = mels,
            .values = enroller.buffers.mel[index * mels ..],
        };

        const product: Pool.Product = .{
            .input = input,
            .matrix = tap,
            .output = .{ .stride = channels, .values = hidden },
            .product = .{ .bias = if (index == 0) layer.bias else null, .mode = mode },
        };

        pool.multiply(&product);
    }

    rectify_normalize(hidden, &layer.normalization);
}

fn rectify_normalize(values: []f32, normalization: *const Normalization) void {
    assert(normalization.scale.len <= channels);
    assert(values.len >= (fbank_frames - 1) * channels + normalization.scale.len);

    const size = normalization.scale.len;

    for (0..fbank_frames) |row| {
        const line = values[row * channels ..][0..size];

        for (line, normalization.scale, normalization.shift) |*value, scale, shift| {
            value.* = @max(value.*, 0) * scale + shift;
        }
    }
}

fn block_compute(enroller: *Enroller, pool: *const Pool, block: *const Block) void {
    assert(block.dilation >= 2);
    assert(block.dilation <= padding_max);

    const buffers = &enroller.buffers;

    pointwise_compute(pool, &block.first, buffers.hidden, buffers.first);

    for (0..branches) |index| enroller.branch_compute(block, @intCast(index));

    for (0..fbank_frames) |frame| {
        const tail = frame * channels + branches * width;

        @memcpy(buffers.second[tail..][0..width], buffers.first[tail..][0..width]);
    }

    pointwise_compute(pool, &block.last, buffers.second, buffers.third);
    excite_apply(block, buffers.third);

    for (buffers.hidden, buffers.third) |*value, residual| value.* += residual;
}

fn pointwise_compute(
    pool: *const Pool,
    layer: *const Pointwise,
    input: []const f32,
    output: []f32,
) void {
    assert(input.len == fbank_frames * channels);
    assert(output.len == fbank_frames * channels);

    const product: Pool.Product = .{
        .input = .{ .rows = fbank_frames, .stride = channels, .values = input },
        .matrix = &layer.matrix,
        .output = .{ .stride = channels, .values = output },
        .product = .{ .bias = layer.bias, .mode = .assign },
    };

    pool.multiply(&product);
    rectify_normalize(output, &layer.normalization);
}

fn branch_compute(enroller: *Enroller, block: *const Block, index: u32) void {
    assert(index < branches);
    assert(block.dilation <= padding_max);

    const buffers = &enroller.buffers;
    const branch = &block.branches[index];
    const dilation = block.dilation;
    const rows = fbank_frames + 2 * dilation;
    const padded = buffers.branch[0 .. rows * width];

    @memset(padded[0 .. dilation * width], 0);
    @memset(padded[(dilation + fbank_frames) * width ..], 0);

    for (0..fbank_frames) |frame| {
        const target = padded[(dilation + frame) * width ..][0..width];
        const split = buffers.first[frame * channels + index * width ..][0..width];

        @memcpy(target, split);

        if (index > 0) {
            const previous = buffers.second[frame * channels + (index - 1) * width ..][0..width];

            for (target, previous) |*value, carried| value.* += carried;
        }
    }

    const second = buffers.second[index * width ..];
    const output: Matrix.Output = .{ .stride = channels, .values = second };

    for (&branch.taps, 0..) |*tap, tap_index| {
        const input: Matrix.Input = .{
            .rows = fbank_frames,
            .stride = width,
            .values = padded[tap_index * dilation * width ..],
        };

        const product: Matrix.Product = .{
            .bias = if (tap_index == 0) branch.bias else null,
            .mode = if (tap_index == 0) .assign else .accumulate,
        };

        tap.multiply(&input, &output, &product);
    }

    rectify_normalize(second, &branch.normalization);
}

fn excite_apply(block: *const Block, values: []f32) void {
    assert(values.len == fbank_frames * channels);
    assert(block.squeeze.rows == channels);

    var mean: [channels]f32 = @splat(0);

    for (0..fbank_frames) |frame| {
        for (&mean, values[frame * channels ..][0..channels]) |*total, value| total.* += value;
    }

    for (&mean) |*total| total.* /= @as(f32, fbank_frames);

    var squeezed: [squeeze]f32 = undefined;
    var excited: [channels]f32 = undefined;

    block.squeeze.multiply(
        &.{ .rows = 1, .stride = channels, .values = &mean },
        &.{ .stride = squeeze, .values = &squeezed },
        &.{ .bias = block.squeeze_bias, .mode = .assign },
    );

    for (&squeezed) |*value| value.* = @max(value.*, 0);

    block.excite.multiply(
        &.{ .rows = 1, .stride = squeeze, .values = &squeezed },
        &.{ .stride = channels, .values = &excited },
        &.{ .bias = block.excite_bias, .mode = .assign },
    );

    for (&excited) |*value| value.* = cpu.activate(.sigmoid, value.*);

    for (0..fbank_frames) |frame| {
        for (values[frame * channels ..][0..channels], excited) |*value, scale| value.* *= scale;
    }
}

fn keys_run(opaque_context: *const anyopaque, scratch: cpu.Scratch) void {
    assert(scratch.part.count == Speaker.bands);
    assert(scratch.part.index < Speaker.bands);

    const context: *const KeysContext = @ptrCast(@alignCast(opaque_context));
    const enroller = context.enroller;
    const keys = &enroller.keys;
    const band = scratch.part.index;
    const work = Pool.scratch_of(scratch);
    const projected = work[0 .. fbank_frames * squeeze];
    const pairs = work[fbank_frames * squeeze ..][0 .. fbank_frames * 2 * squeeze];
    const bias = keys.bands_bias[band * squeeze ..][0..squeeze];

    const hidden: Matrix.Input = .{
        .rows = fbank_frames,
        .stride = channels,
        .values = enroller.buffers.hidden,
    };

    keys.bands[band].multiply(
        &hidden,
        &.{ .stride = squeeze, .values = projected },
        &.{ .bias = bias, .mode = .assign },
    );

    keys.pairs.multiply(
        &.{ .rows = fbank_frames, .stride = squeeze, .values = projected },
        &.{ .stride = 2 * squeeze, .values = pairs },
        &.{ .bias = keys.pairs_bias, .mode = .assign },
    );

    for (0..fbank_frames) |frame| {
        const row = pairs[frame * 2 * squeeze ..][0 .. 2 * squeeze];

        for (0..Speaker.heads) |head| {
            for (0..Speaker.head_size) |index| {
                const column = head * Speaker.head_size + index;

                const entry: Speaker.Entry = .{
                    .band = band,
                    .frame = @intCast(frame),
                    .head = @intCast(head),
                    .index = @intCast(index),
                };

                context.speaker.key_set(entry, row[column]);
                context.speaker.value_set(entry, row[squeeze + column]);
            }
        }
    }
}
