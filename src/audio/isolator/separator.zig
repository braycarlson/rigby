const std = @import("std");

const engine = @import("../../engine.zig");

const bind = @import("bind.zig");
const Lstm = @import("lstm.zig");
const Matrix = @import("matrix.zig");
const Pool = @import("pool.zig");
const Speaker = @import("speaker.zig");
const vector = @import("vector.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const cpu = engine.cpu;
const onnx = engine.onnx;

const Separator = @This();

buffers: Buffers,
cell: []f32,
hidden: []f32,
weights: Weights,

pub const Error = Allocator.Error || bind.Error;

pub const Run = struct {
    count: u32,
    output: []f32,
    samples: []const f32,
};

pub const frames_max: u32 = 16;
pub const hop: u32 = 128;
pub const repeats: u32 = 6;
pub const window: u32 = 512;
const band_size: u32 = bands * features;
const bands = Speaker.bands;
const bins = Speaker.bins;
const epsilon_band: f32 = 1.1920928955078125e-07;
const epsilon_layer: f32 = 9.999999747378752e-06;
const epsilon_magnitude: f32 = 9.999999960041972e-13;
const features: u32 = 128;
const mask_hidden: u32 = 512;
const repeat_band_offset: u32 = 48;
const repeat_first = [repeats]u32{ 3672, 3749, 3826, 3903, 3980, 4057 };
const spectrum_size: u32 = 2 * bins;
const time_group: u32 = 4;
const time_parts: u32 = @divExact(bands, time_group);
const attention_shape: Matrix.Shape = .{ .columns = features, .rows = features };
const inverse_shape: Matrix.Shape = .{ .columns = window, .rows = bins };
const lstm_input_shape: Matrix.Shape = .{ .columns = Lstm.gates_size, .rows = features };

const lstm_recurrent_shape: Matrix.Shape = .{
    .columns = Lstm.gates_size,
    .rows = Lstm.hidden_size,
};

const mask_hidden_shape: Matrix.Shape = .{ .columns = mask_hidden, .rows = mask_hidden };
const mask_input_shape: Matrix.Shape = .{ .columns = mask_hidden, .rows = features };
const projection_band_shape: Matrix.Shape = .{ .columns = features, .rows = 2 * Lstm.hidden_size };
const projection_time_shape: Matrix.Shape = .{ .columns = features, .rows = Lstm.hidden_size };
const transform_shape: Matrix.Shape = .{ .columns = spectrum_size, .rows = window };

const Band = struct {
    first: u32,
    group: u32,
    index: u32,
    width: u32,
};

const Group = struct {
    count: u32,
    width: u32,
};

const groups = [_]Group{
    .{ .count = 15, .width = 3 },
    .{ .count = 10, .width = 6 },
    .{ .count = 5, .width = 16 },
    .{ .count = 1, .width = 64 },
    .{ .count = 1, .width = 8 },
};

const band_table: [bands]Band = table: {
    var result: [bands]Band = undefined;
    var band: u32 = 0;
    var first: u32 = 0;

    for (groups, 0..) |group, group_index| {
        for (0..group.count) |index| {
            result[band] = .{
                .first = first,
                .group = group_index,
                .index = index,
                .width = group.width,
            };

            band += 1;
            first += group.width;
        }
    }

    assert(band == bands);
    assert(first == bins);

    break :table result;
};

const lstm_floats: u32 = Lstm.gates_size + Matrix.size_of(lstm_input_shape) +
    Matrix.size_of(lstm_recurrent_shape);

const mask_band_floats: u32 = Matrix.size_of(mask_input_shape) +
    Matrix.size_of(mask_hidden_shape) + 2 * mask_hidden + 2 * features;

const repeat_floats: u32 = 3 * lstm_floats + Matrix.size_of(projection_band_shape) +
    Matrix.size_of(projection_time_shape) + 6 * features;

const weights_floats: u32 = floats: {
    var result: u32 = Matrix.size_of(transform_shape) + 2 * Matrix.size_of(inverse_shape) +
        2 * (Matrix.size_of(attention_shape) + features) + repeats * repeat_floats;

    for (band_table) |entry| {
        result += Matrix.size_of(band_input_shape(entry.width)) + features + 6 * entry.width;
        result += mask_band_floats + Matrix.size_of(mask_output_shape(entry.width));
        result += 4 * entry.width;
    }

    break :floats result;
};

comptime {
    assert(bands % time_group == 0);
    assert(window == 4 * hop);
    assert(Lstm.hidden_size == 2 * features);
    assert(weights_floats == 19_487_370);
}

const Dense = struct {
    bias: []f32,
    weights: Matrix,

    fn apply(dense: *const Dense, input: Matrix.Input, output: Matrix.Output) void {
        assert(input.rows > 0);
        assert(output.stride >= dense.weights.columns);

        dense.weights.multiply(&input, &output, &.{ .bias = dense.bias, .mode = .assign });
    }

    fn accumulate(dense: *const Dense, input: Matrix.Input, output: Matrix.Output) void {
        assert(input.rows > 0);
        assert(output.stride >= dense.weights.columns);

        dense.weights.multiply(&input, &output, &.{ .bias = dense.bias, .mode = .accumulate });
    }
};

const Attention = struct {
    output: Dense,
    query: Dense,
};

const BandInput = struct {
    norm: vector.Affine,
    projection: Dense,
};

const Inverse = struct {
    imaginary: Matrix,
    real: Matrix,
};

const MaskBand = struct {
    hidden: Dense,
    input: Dense,
    norm: vector.Affine,
    output: Dense,
};

const Repeat = struct {
    backward: Lstm,
    band_projection: Dense,
    forward: Lstm,
    group: vector.Affine,
    norm: vector.Affine,
    time: Lstm,
    time_projection: Dense,
};

const Weights = struct {
    attention: Attention,
    band_inputs: [bands]BandInput,
    inverse: Inverse,
    masks: [bands]MaskBand,
    repeats: [repeats]Repeat,
    transform: Matrix,
};

const Buffers = struct {
    context: []f32,
    embedding: []f32,
    estimate: []f32,
    lstm_outputs: []f32,
    magnitudes: []f32,
    normalized: []f32,
    normalized_bands: []f32,
    scores: []f32,
    spectrum: []f32,
};

const Context = struct {
    count: u32,
    repeat: u32,
    separator: *Separator,
    speaker: *const Speaker,
};

const Direction = struct {
    count: u32,
    index: u32,
};

const Head = struct {
    count: u32,
    keys: *const Matrix,
    mixed: []f32,
    query: []const f32,
    scores: []f32,
    values: *const Matrix,
};

const Layer = struct {
    bias: bind.Source,
    weights: bind.Source,
};

const LstmNames = struct {
    bias: []const u8,
    recurrent: []const u8,
    weights: []const u8,
};

const Norm = struct {
    scale: bind.Source,
    shift: bind.Source,
};

const Recurrence = struct {
    gates: []const f32,
    outputs: []f32,
    sums: []f32,
};

const direction_backward: Direction = .{ .count = 2, .index = 1 };
const direction_forward: Direction = .{ .count = 2, .index = 0 };
const direction_single: Direction = .{ .count = 1, .index = 0 };

pub fn init(separator: *Separator, allocator: Allocator, graph: *const onnx.Graph) Error!void {
    assert(graph.tensor_count > 0);
    assert(frames_max > 0);

    const state_size = repeats * bands * Lstm.hidden_size;
    var region: bind.Region = .of(try allocator.alloc(f32, weights_floats));

    separator.cell = try allocator.alloc(f32, state_size);
    separator.hidden = try allocator.alloc(f32, state_size);
    separator.buffers = try buffers_reserve(allocator);
    separator.weights.transform = try transform_bind(&region, graph);
    separator.weights.attention = try attention_bind(&region, graph);
    separator.weights.inverse = try inverse_bind(&region, graph);

    try band_inputs_bind(&separator.weights.band_inputs, &region, graph);

    inline for (0..repeats) |repeat| {
        separator.weights.repeats[repeat] = try repeat_bind(&region, graph, repeat);
    }

    try masks_bind(&separator.weights.masks, &region, graph);

    assert(region.used == weights_floats);

    separator.reset();
}

pub fn reset(separator: *Separator) void {
    assert(separator.cell.len == separator.hidden.len);
    assert(separator.cell.len == repeats * bands * Lstm.hidden_size);

    @memset(separator.cell, 0);
    @memset(separator.hidden, 0);
}

fn buffers_reserve(allocator: Allocator) Allocator.Error!Buffers {
    assert(frames_max > 0);
    assert(band_size == 4096);

    return .{
        .context = try allocator.alloc(f32, frames_max * bins),
        .embedding = try allocator.alloc(f32, frames_max * band_size),
        .estimate = try allocator.alloc(f32, frames_max * spectrum_size),
        .lstm_outputs = try allocator.alloc(f32, frames_max * bands * 2 * Lstm.hidden_size),
        .magnitudes = try allocator.alloc(f32, frames_max * bins),
        .normalized = try allocator.alloc(f32, frames_max * bins),
        .normalized_bands = try allocator.alloc(f32, frames_max * band_size),
        .scores = try allocator.alloc(f32, frames_max * Speaker.frames_enrollment),
        .spectrum = try allocator.alloc(f32, frames_max * spectrum_size),
    };
}

fn band_input_shape(width: u32) Matrix.Shape {
    assert(width > 0);
    assert(width <= bins);

    return .{ .columns = features, .rows = 3 * width };
}

fn mask_output_shape(width: u32) Matrix.Shape {
    assert(width > 0);
    assert(width <= bins);

    return .{ .columns = 4 * width, .rows = mask_hidden };
}

fn dense_bind(region: *bind.Region, layer: Layer, shape: Matrix.Shape, index: u32) Dense {
    assert(layer.weights.count >= (index + 1) * shape.rows * shape.columns);
    assert(layer.bias.count >= (index + 1) * shape.columns);

    const placement = bind.transposed_of(shape, index * shape.rows * shape.columns);
    const span: bind.Span = .{ .count = shape.columns, .offset = index * shape.columns };

    return .{
        .bias = bind.slice(region, &layer.bias, span),
        .weights = bind.packed_matrix(region, &layer.weights, shape, placement),
    };
}

fn affine_bind(region: *bind.Region, norm: Norm, span: bind.Span) vector.Affine {
    assert(span.offset + span.count <= norm.scale.count);
    assert(span.offset + span.count <= norm.shift.count);

    return .{
        .scale = bind.slice(region, &norm.scale, span),
        .shift = bind.slice(region, &norm.shift, span),
    };
}

fn transform_bind(region: *bind.Region, graph: *const onnx.Graph) bind.Error!Matrix {
    assert(window == 512);
    assert(spectrum_size == 514);

    const from = try bind.source(graph, "stft.w", &.{ spectrum_size, 1, window });
    const placement = bind.transposed_of(transform_shape, 0);

    return bind.packed_matrix(region, &from, transform_shape, placement);
}

fn inverse_bind(region: *bind.Region, graph: *const onnx.Graph) bind.Error!Inverse {
    assert(window == 512);
    assert(bins == 257);

    const real = try bind.source(graph, "istft.br", &.{ bins, window });
    const imaginary = try bind.source(graph, "istft.bi", &.{ bins, window });
    const placement = bind.rows_of(inverse_shape, 0);

    return .{
        .imaginary = bind.packed_matrix(region, &imaginary, inverse_shape, placement),
        .real = bind.packed_matrix(region, &real, inverse_shape, placement),
    };
}

fn attention_bind(region: *bind.Region, graph: *const onnx.Graph) bind.Error!Attention {
    assert(features == 128);
    assert(Speaker.heads * Speaker.head_size == features);

    const query = try bind.source(graph, "onnx::MatMul_3636", &.{ features, features });
    const output = try bind.source(graph, "onnx::MatMul_3646", &.{ features, features });
    const placement = bind.rows_of(attention_shape, 0);

    return .{
        .output = .{
            .bias = try bind.vector(region, graph, "bo", &.{features}),
            .weights = bind.packed_matrix(region, &output, attention_shape, placement),
        },
        .query = .{
            .bias = try bind.vector(region, graph, "bq", &.{features}),
            .weights = bind.packed_matrix(region, &query, attention_shape, placement),
        },
    };
}

fn band_inputs_bind(
    inputs: *[bands]BandInput,
    region: *bind.Region,
    graph: *const onnx.Graph,
) bind.Error!void {
    assert(groups.len == 5);
    assert(inputs.len == bands);

    var band: u32 = 0;

    inline for (groups, 0..) |group, group_index| {
        const count: i64 = group.count;
        const size: u32 = 3 * group.width;
        const index_text = std.fmt.comptimePrint("{d}", .{group_index});
        const shape = band_input_shape(group.width);

        const layer: Layer = .{
            .bias = try bind.source(graph, "in_c" ++ index_text, &.{ count, features, 1 }),
            .weights = try bind.source(graph, "in_w" ++ index_text, &.{ count, features, size }),
        };

        const norm: Norm = .{
            .scale = try bind.source(graph, "in_g" ++ index_text, &.{ count, size, 1 }),
            .shift = try bind.source(graph, "in_b" ++ index_text, &.{ count, size, 1 }),
        };

        for (0..group.count) |index_wide| {
            const index: u32 = @intCast(index_wide);
            const span: bind.Span = .{ .count = size, .offset = index * size };

            inputs[band] = .{
                .norm = affine_bind(region, norm, span),
                .projection = dense_bind(region, layer, shape, index),
            };

            band += 1;
        }
    }

    assert(band == bands);
}

fn name_of(comptime number: u32, comptime kind: []const u8) []const u8 {
    comptime assert(number > 0);
    comptime assert(kind.len > 0);

    return std.fmt.comptimePrint("onnx::{s}_{d}", .{ kind, number });
}

fn prefix_of(comptime repeat: u32) []const u8 {
    comptime assert(repeat < repeats);
    comptime assert(repeats == 6);

    return std.fmt.comptimePrint("t.sep_model.separator.separation.{d}.", .{repeat});
}

fn repeat_bind(
    region: *bind.Region,
    graph: *const onnx.Graph,
    comptime repeat: u32,
) bind.Error!Repeat {
    comptime assert(repeat < repeats);

    assert(graph.tensor_count > 0);

    const first = repeat_first[repeat];
    const band_first = first + repeat_band_offset;
    const prefix = comptime prefix_of(repeat);

    const band_names: LstmNames = .{
        .bias = name_of(band_first, "LSTM"),
        .recurrent = name_of(band_first + 2, "LSTM"),
        .weights = name_of(band_first + 1, "LSTM"),
    };

    const time_names: LstmNames = .{
        .bias = name_of(first + 2, "LSTM"),
        .recurrent = name_of(first + 1, "LSTM"),
        .weights = name_of(first, "LSTM"),
    };

    const band_dims = [_]i64{ features, 2 * Lstm.hidden_size };
    const time_dims = [_]i64{ Lstm.hidden_size, features };
    const band = try bind.source(graph, prefix ++ "band_comm.proj.weight", &band_dims);
    const time = try bind.source(graph, name_of(first + 3, "MatMul"), &time_dims);
    const band_placement = bind.transposed_of(projection_band_shape, 0);
    const time_placement = bind.rows_of(projection_time_shape, 0);

    return .{
        .backward = try lstm_bind(region, graph, &band_names, direction_backward),
        .band_projection = .{
            .bias = try bind.vector(region, graph, prefix ++ "band_comm.proj.bias", &.{features}),
            .weights = bind.packed_matrix(region, &band, projection_band_shape, band_placement),
        },
        .forward = try lstm_bind(region, graph, &band_names, direction_forward),
        .group = .{
            .scale = try bind.vector(region, graph, name_of(first + 4, "Mul"), &.{ features, 1 }),
            .shift = try bind.vector(region, graph, name_of(first + 5, "Add"), &.{ features, 1 }),
        },
        .norm = .{
            .scale = try bind.vector(region, graph, prefix ++ "band_rnn.norm.weight", &.{features}),
            .shift = try bind.vector(region, graph, prefix ++ "band_rnn.norm.bias", &.{features}),
        },
        .time = try lstm_bind(region, graph, &time_names, direction_single),
        .time_projection = .{
            .bias = try bind.vector(region, graph, prefix ++ "band_rnn.proj.bias", &.{features}),
            .weights = bind.packed_matrix(region, &time, projection_time_shape, time_placement),
        },
    };
}

fn lstm_bind(
    region: *bind.Region,
    graph: *const onnx.Graph,
    names: *const LstmNames,
    direction: Direction,
) bind.Error!Lstm {
    assert(direction.index < direction.count);
    assert(names.bias.len > 0);

    const gates = Lstm.gates_size;
    const directions: i64 = direction.count;
    const recurrent_dims = [_]i64{ directions, gates, Lstm.hidden_size };
    const weights = try bind.source(graph, names.weights, &.{ directions, gates, features });
    const recurrent = try bind.source(graph, names.recurrent, &recurrent_dims);
    const biases = try bind.source(graph, names.bias, &.{ directions, 2 * gates });
    const input_offset = direction.index * gates * features;
    const recurrent_offset = direction.index * gates * Lstm.hidden_size;
    const bias = region.take(gates);
    const bias_first = direction.index * 2 * gates;

    for (bias, 0..) |*element, gate| {
        const index: u32 = @intCast(gate);

        element.* = biases.at(bias_first + index) + biases.at(bias_first + gates + index);
    }

    return .{
        .bias = bias,
        .input = bind.packed_matrix(
            region,
            &weights,
            lstm_input_shape,
            bind.transposed_of(lstm_input_shape, input_offset),
        ),
        .recurrent = bind.packed_matrix(
            region,
            &recurrent,
            lstm_recurrent_shape,
            bind.transposed_of(lstm_recurrent_shape, recurrent_offset),
        ),
    };
}

fn masks_bind(
    masks: *[bands]MaskBand,
    region: *bind.Region,
    graph: *const onnx.Graph,
) bind.Error!void {
    assert(masks.len == bands);
    assert(mask_hidden == 512);

    const hidden_dims = [_]i64{ bands, mask_hidden, mask_hidden };

    const norm: Norm = .{
        .scale = try bind.source(graph, "mk_g", &.{ bands, features, 1 }),
        .shift = try bind.source(graph, "mk_b", &.{ bands, features, 1 }),
    };

    const input: Layer = .{
        .bias = try bind.source(graph, "mk_c1", &.{ bands, mask_hidden, 1 }),
        .weights = try bind.source(graph, "mk_w1", &.{ bands, mask_hidden, features }),
    };

    const hidden: Layer = .{
        .bias = try bind.source(graph, "mk_c3", &.{ bands, mask_hidden, 1 }),
        .weights = try bind.source(graph, "mk_w3", &hidden_dims),
    };

    for (masks, 0..) |*mask, band_wide| {
        const band: u32 = @intCast(band_wide);
        const span: bind.Span = .{ .count = features, .offset = band * features };

        mask.hidden = dense_bind(region, hidden, mask_hidden_shape, band);
        mask.input = dense_bind(region, input, mask_input_shape, band);
        mask.norm = affine_bind(region, norm, span);
    }

    try masks_output_bind(masks, region, graph);
}

fn masks_output_bind(
    masks: *[bands]MaskBand,
    region: *bind.Region,
    graph: *const onnx.Graph,
) bind.Error!void {
    assert(masks.len == bands);
    assert(groups.len == 5);

    var band: u32 = 0;

    inline for (groups, 0..) |group, group_index| {
        const count: i64 = group.count;
        const shape = mask_output_shape(group.width);
        const index_text = std.fmt.comptimePrint("{d}", .{group_index});
        const weights_dims = [_]i64{ count, shape.columns, mask_hidden };

        const layer: Layer = .{
            .bias = try bind.source(graph, "mk_c5_" ++ index_text, &.{ count, shape.columns, 1 }),
            .weights = try bind.source(graph, "mk_w5_" ++ index_text, &weights_dims),
        };

        for (0..group.count) |index| {
            masks[band].output = dense_bind(region, layer, shape, @intCast(index));
            band += 1;
        }
    }

    assert(band == bands);
}

pub fn run(
    separator: *Separator,
    speaker: *const Speaker,
    pool: *const Pool,
    frames: *const Run,
) void {
    assert(frames.count > 0);
    assert(frames.count <= frames_max);
    assert(frames.samples.len == (frames.count - 1) * hop + window);
    assert(frames.output.len == frames.count * window);

    const context: Context = .{
        .count = frames.count,
        .repeat = 0,
        .separator = separator,
        .speaker = speaker,
    };

    separator.transform_run(frames);
    separator.context_run(speaker, frames.count);
    pool.run(.{ .context = &context, .count = bands, .run = band_run });

    for (0..repeats) |repeat| {
        const repeated: Context = .{
            .count = frames.count,
            .repeat = @intCast(repeat),
            .separator = separator,
            .speaker = speaker,
        };

        pool.run(.{ .context = &repeated, .count = time_parts, .run = time_run });
        group_normalize(&repeated);
        pool.run(.{ .context = &repeated, .count = 2 * frames.count, .run = band_lstm_run });
        pool.run(.{ .context = &repeated, .count = frames.count, .run = band_projection_run });
    }

    pool.run(.{ .context = &context, .count = bands, .run = mask_run });
    separator.inverse_run(frames);
}

fn transform_run(separator: *Separator, frames: *const Run) void {
    assert(frames.count <= frames_max);
    assert(frames.samples.len >= (frames.count - 1) * hop + window);

    const spectrum = separator.buffers.spectrum;
    const output: Matrix.Output = .{ .stride = spectrum_size, .values = spectrum };

    const input: Matrix.Input = .{
        .rows = frames.count,
        .stride = hop,
        .values = frames.samples,
    };

    separator.weights.transform.multiply(&input, &output, &.{ .bias = null, .mode = .assign });
}

fn context_run(separator: *Separator, speaker: *const Speaker, count: u32) void {
    assert(count > 0);
    assert(count <= frames_max);

    const buffers = &separator.buffers;

    for (0..count) |frame| separator.magnitudes_normalize(@intCast(frame));

    const scores = buffers.scores[0 .. count * Speaker.frames_enrollment];
    const scored: Matrix.Output = .{ .stride = Speaker.frames_enrollment, .values = scores };

    const normalized: Matrix.Input = .{
        .rows = count,
        .stride = bins,
        .values = buffers.normalized,
    };

    speaker.magnitudes.multiply(&normalized, &scored, &.{ .bias = null, .mode = .assign });

    for (0..count) |frame| {
        vector.softmax(scores[frame * Speaker.frames_enrollment ..][0..Speaker.frames_enrollment]);
    }

    const context: Matrix.Output = .{ .stride = bins, .values = buffers.context };

    const weights: Matrix.Input = .{
        .rows = count,
        .stride = Speaker.frames_enrollment,
        .values = scores,
    };

    speaker.magnitudes_transposed.multiply(&weights, &context, &.{ .bias = null, .mode = .assign });

    for (0..count) |frame| separator.context_finish(@intCast(frame));
}

fn magnitudes_normalize(separator: *Separator, frame: u32) void {
    assert(frame < frames_max);
    assert(separator.buffers.spectrum.len >= (frame + 1) * spectrum_size);

    const buffers = &separator.buffers;
    const spectrum = buffers.spectrum[frame * spectrum_size ..][0..spectrum_size];
    const magnitudes = buffers.magnitudes[frame * bins ..][0..bins];
    const normalized = buffers.normalized[frame * bins ..][0..bins];
    var energy: f32 = 0;

    for (magnitudes, 0..) |*magnitude, bin| {
        const real = spectrum[bin];
        const imaginary = spectrum[bins + bin];

        magnitude.* = @sqrt(real * real + imaginary * imaginary);
        energy += magnitude.* * magnitude.*;
    }

    const norm: f32 = @max(@sqrt(energy), epsilon_magnitude);

    for (normalized, magnitudes) |*value, magnitude| value.* = magnitude / norm;
}

fn context_finish(separator: *Separator, frame: u32) void {
    assert(frame < frames_max);
    assert(separator.buffers.context.len >= (frame + 1) * bins);

    const buffers = &separator.buffers;
    const context = buffers.context[frame * bins ..][0..bins];
    const magnitudes = buffers.magnitudes[frame * bins ..][0..bins];
    var energy: f32 = 0;

    for (context) |value| energy += value * value;

    const norm = @sqrt(energy);
    var similarity: f32 = 0;

    for (context, magnitudes) |*value, magnitude| {
        value.* /= norm;
        similarity += magnitude * value.*;
    }

    for (context) |*value| value.* *= similarity;
}

fn context_of(opaque_context: *const anyopaque) *const Context {
    const context: *const Context = @ptrCast(@alignCast(opaque_context));

    assert(context.count > 0);
    assert(context.count <= frames_max);

    return context;
}

fn band_run(opaque_context: *const anyopaque, scratch: cpu.Scratch) void {
    assert(scratch.part.count == bands);
    assert(scratch.part.index < bands);

    const context = context_of(opaque_context);
    const separator = context.separator;
    const band = scratch.part.index;
    const entry = band_table[band];
    const size = 3 * entry.width;
    const count = context.count;
    const work = Pool.scratch_of(scratch);
    const feature = work[0 .. count * size];
    const input = &separator.weights.band_inputs[band];

    for (0..count) |frame| {
        const row = feature[frame * size ..][0..size];

        separator.band_features(@intCast(frame), entry, row);
        vector.standardize(row, epsilon_band);
        vector.affine(row, &input.norm);
    }

    const rows: Matrix.Input = .{ .rows = count, .stride = size, .values = feature };
    const embedding = separator.buffers.embedding[band * features ..];

    input.projection.apply(rows, .{ .stride = band_size, .values = embedding });
    attention_apply(context, band, work[count * size ..]);
}

fn band_features(separator: *const Separator, frame: u32, entry: Band, row: []f32) void {
    assert(frame < frames_max);
    assert(row.len == 3 * entry.width);
    assert(entry.first + entry.width <= bins);

    const spectrum = separator.buffers.spectrum[frame * spectrum_size ..][0..spectrum_size];
    const context = separator.buffers.context[frame * bins ..][0..bins];

    for (0..entry.width) |offset| {
        const bin = entry.first + offset;

        row[offset] = spectrum[bin];
        row[entry.width + offset] = spectrum[bins + bin];
        row[2 * entry.width + offset] = context[bin];
    }
}

fn attention_apply(context: *const Context, band: u32, work: []f32) void {
    assert(band < bands);
    assert(work.len >= context.count * (3 * features + Speaker.frames));

    const separator = context.separator;
    const attention = &separator.weights.attention;
    const count = context.count;
    const query = work[0 .. count * features];
    const mixed = work[count * features ..][0 .. count * features];
    const projected = work[2 * count * features ..][0 .. count * features];
    const scores = work[3 * count * features ..][0 .. count * Speaker.frames];
    const embedding = separator.buffers.embedding[band * features ..];
    const rows: Matrix.Input = .{ .rows = count, .stride = band_size, .values = embedding };

    attention.query.apply(rows, .{ .stride = features, .values = query });

    for (0..Speaker.heads) |head| {
        const offset = head * Speaker.head_size;

        head_apply(&.{
            .count = count,
            .keys = &context.speaker.keys[band][head],
            .mixed = mixed[offset..],
            .query = query[offset..],
            .scores = scores,
            .values = &context.speaker.values[band][head],
        });
    }

    const mixing: Matrix.Input = .{ .rows = count, .stride = features, .values = mixed };

    attention.output.apply(mixing, .{ .stride = features, .values = projected });

    for (0..count) |frame| {
        const row = embedding[frame * band_size ..][0..features];
        const scale = projected[frame * features ..][0..features];

        for (row, scale) |*value, factor| value.* *= factor;
    }
}

fn head_apply(head: *const Head) void {
    assert(head.count > 0);
    assert(head.scores.len >= head.count * Speaker.frames);

    const query: Matrix.Input = .{ .rows = head.count, .stride = features, .values = head.query };
    const scored: Matrix.Output = .{ .stride = Speaker.frames, .values = head.scores };
    const mixed: Matrix.Output = .{ .stride = features, .values = head.mixed };

    const weights: Matrix.Input = .{
        .rows = head.count,
        .stride = Speaker.frames,
        .values = head.scores,
    };

    head.keys.multiply(&query, &scored, &.{ .bias = null, .mode = .assign });

    for (0..head.count) |frame| {
        vector.softmax(head.scores[frame * Speaker.frames ..][0..Speaker.frames]);
    }

    head.values.multiply(&weights, &mixed, &.{ .bias = null, .mode = .assign });
}

fn time_run(opaque_context: *const anyopaque, scratch: cpu.Scratch) void {
    assert(scratch.part.count == time_parts);
    assert(scratch.part.index < scratch.part.count);

    const context = context_of(opaque_context);
    const separator = context.separator;
    const repeat = &separator.weights.repeats[context.repeat];
    const count = context.count;
    const band_first = scratch.part.index * time_group;
    const rows = time_group * count;
    const work = Pool.scratch_of(scratch);
    const normalized = work[0 .. rows * features];
    const gates = work[rows * features ..][0 .. rows * Lstm.gates_size];
    const outputs = work[rows * (features + Lstm.gates_size) ..][0 .. rows * Lstm.hidden_size];
    const sums_first = rows * (features + Lstm.gates_size + Lstm.hidden_size);
    const sums = work[sums_first..][0 .. time_group * Lstm.gates_size];

    for (0..time_group) |offset| {
        for (0..count) |frame| {
            const source_first = (frame * bands + band_first + offset) * features;
            const row = normalized[(offset * count + frame) * features ..][0..features];

            @memcpy(row, separator.buffers.embedding[source_first..][0..features]);
            vector.standardize(row, epsilon_layer);
            vector.affine(row, &repeat.norm);
        }
    }

    const input: Matrix.Input = .{ .rows = rows, .stride = features, .values = normalized };
    const output: Matrix.Output = .{ .stride = Lstm.gates_size, .values = gates };

    const recurrence: Recurrence = .{ .gates = gates, .outputs = outputs, .sums = sums };

    repeat.time.project(input, output);
    separator.time_recur(context, band_first, &recurrence);

    for (0..time_group) |offset| {
        const embedding_first = (band_first + offset) * features;
        const embedding = separator.buffers.embedding[embedding_first..];

        const hidden: Matrix.Input = .{
            .rows = count,
            .stride = Lstm.hidden_size,
            .values = outputs[offset * count * Lstm.hidden_size ..],
        };

        repeat.time_projection.accumulate(hidden, .{ .stride = band_size, .values = embedding });
    }
}

fn time_recur(
    separator: *Separator,
    context: *const Context,
    band_first: u32,
    recurrence: *const Recurrence,
) void {
    assert(band_first + time_group <= bands);
    assert(recurrence.outputs.len == time_group * context.count * Lstm.hidden_size);

    const count = context.count;
    const state_first = (context.repeat * bands + band_first) * Lstm.hidden_size;
    const state_size = time_group * Lstm.hidden_size;
    const hidden = separator.hidden[state_first..][0..state_size];
    const cell = separator.cell[state_first..][0..state_size];
    const lstm = &separator.weights.repeats[context.repeat].time;

    for (0..count) |frame| {
        const step: Lstm.Step = .{
            .cell = cell,
            .gates = recurrence.gates[frame * Lstm.gates_size ..],
            .hidden = hidden,
            .rows = time_group,
            .stride = count * Lstm.gates_size,
        };

        lstm.step(&step, recurrence.sums);

        for (0..time_group) |offset| {
            const output_first = (offset * count + frame) * Lstm.hidden_size;
            const output = recurrence.outputs[output_first..][0..Lstm.hidden_size];

            @memcpy(output, hidden[offset * Lstm.hidden_size ..][0..Lstm.hidden_size]);
        }
    }
}

fn group_normalize(context: *const Context) void {
    assert(context.repeat < repeats);
    assert(context.count <= frames_max);

    const separator = context.separator;
    const weights = &separator.weights.repeats[context.repeat];

    for (0..context.count) |frame| {
        const source = separator.buffers.embedding[frame * band_size ..][0..band_size];
        const target = separator.buffers.normalized_bands[frame * band_size ..][0..band_size];

        @memcpy(target, source);
        vector.standardize(target, epsilon_layer);

        for (0..bands) |band| vector.affine(
            target[band * features ..][0..features],
            &weights.group,
        );
    }
}

fn band_lstm_run(opaque_context: *const anyopaque, scratch: cpu.Scratch) void {
    assert(scratch.part.index < scratch.part.count);
    assert(scratch.part.count % 2 == 0);

    const context = context_of(opaque_context);
    const separator = context.separator;
    const repeat = &separator.weights.repeats[context.repeat];
    const frame = @divFloor(scratch.part.index, 2);
    const backward = scratch.part.index % 2 == 1;
    const lstm = if (backward) &repeat.backward else &repeat.forward;
    const work = Pool.scratch_of(scratch);
    const gates = work[0 .. bands * Lstm.gates_size];
    const sums = work[bands * Lstm.gates_size ..][0..Lstm.gates_size];
    const state_first = (bands + 1) * Lstm.gates_size;
    const hidden = work[state_first..][0..Lstm.hidden_size];
    const cell = work[state_first + Lstm.hidden_size ..][0..Lstm.hidden_size];
    const input = separator.buffers.normalized_bands[frame * band_size ..][0..band_size];
    const rows: Matrix.Input = .{ .rows = bands, .stride = features, .values = input };

    assert(frame < context.count);

    @memset(hidden, 0);
    @memset(cell, 0);
    lstm.project(rows, .{ .stride = Lstm.gates_size, .values = gates });

    for (0..bands) |position| {
        const index: u32 = @intCast(position);
        const band = if (backward) bands - 1 - index else index;
        const direction_offset = @intFromBool(backward) * Lstm.hidden_size;
        const output_first = (frame * bands + band) * 2 * Lstm.hidden_size + direction_offset;

        const step: Lstm.Step = .{
            .cell = cell,
            .gates = gates[band * Lstm.gates_size ..][0..Lstm.gates_size],
            .hidden = hidden,
            .rows = 1,
            .stride = Lstm.gates_size,
        };

        lstm.step(&step, sums);
        @memcpy(separator.buffers.lstm_outputs[output_first..][0..Lstm.hidden_size], hidden);
    }
}

fn band_projection_run(opaque_context: *const anyopaque, scratch: cpu.Scratch) void {
    assert(scratch.part.index < scratch.part.count);
    assert(scratch.part.count <= frames_max);

    const context = context_of(opaque_context);
    const separator = context.separator;
    const repeat = &separator.weights.repeats[context.repeat];
    const frame = scratch.part.index;
    const outputs_size = bands * 2 * Lstm.hidden_size;
    const outputs = separator.buffers.lstm_outputs[frame * outputs_size ..][0..outputs_size];
    const embedding = separator.buffers.embedding[frame * band_size ..][0..band_size];

    const input: Matrix.Input = .{
        .rows = bands,
        .stride = 2 * Lstm.hidden_size,
        .values = outputs,
    };

    repeat.band_projection.accumulate(input, .{ .stride = features, .values = embedding });
}

fn mask_run(opaque_context: *const anyopaque, scratch: cpu.Scratch) void {
    assert(scratch.part.count == bands);
    assert(scratch.part.index < bands);

    const context = context_of(opaque_context);
    const separator = context.separator;
    const band = scratch.part.index;
    const entry = band_table[band];
    const mask = &separator.weights.masks[band];
    const count = context.count;
    const work = Pool.scratch_of(scratch);
    const normalized = work[0 .. count * features];

    for (0..count) |frame| {
        const row = normalized[frame * features ..][0..features];
        const source_first = (frame * bands + band) * features;

        @memcpy(row, separator.buffers.embedding[source_first..][0..features]);
        vector.standardize(row, epsilon_band);
        vector.affine(row, &mask.norm);
    }

    const size = 4 * entry.width;
    const inner = work[count * features ..][0 .. count * mask_hidden];
    const outer = work[count * (features + mask_hidden) ..][0 .. count * mask_hidden];
    const values = work[count * (features + 2 * mask_hidden) ..][0 .. count * size];
    const rows: Matrix.Input = .{ .rows = count, .stride = features, .values = normalized };
    const inner_rows: Matrix.Input = .{ .rows = count, .stride = mask_hidden, .values = inner };
    const outer_rows: Matrix.Input = .{ .rows = count, .stride = mask_hidden, .values = outer };

    mask.input.apply(rows, .{ .stride = mask_hidden, .values = inner });
    vector.activate(.tanh, inner);
    mask.hidden.apply(inner_rows, .{ .stride = mask_hidden, .values = outer });
    vector.activate(.tanh, outer);
    mask.output.apply(outer_rows, .{ .stride = size, .values = values });

    for (0..count) |frame| {
        separator.mask_apply(@intCast(frame), entry, values[frame * size ..][0..size]);
    }
}

fn mask_apply(
    separator: *Separator,
    frame: u32,
    entry: Band,
    values: []const f32,
) void {
    assert(frame < frames_max);
    assert(values.len == 4 * entry.width);

    const width = entry.width;
    const spectrum = separator.buffers.spectrum[frame * spectrum_size ..][0..spectrum_size];
    const estimate = separator.buffers.estimate[frame * spectrum_size ..][0..spectrum_size];

    for (0..width) |offset| {
        const bin = entry.first + offset;
        const mask_real = values[offset] * sigmoid(values[2 * width + offset]);
        const mask_imaginary = values[width + offset] * sigmoid(values[3 * width + offset]);
        const real = spectrum[bin];
        const imaginary = spectrum[bins + bin];

        estimate[bin] = real * mask_real - imaginary * mask_imaginary;
        estimate[bins + bin] = real * mask_imaginary + imaginary * mask_real;
    }
}

fn sigmoid(value: f32) f32 {
    assert(!std.math.isNan(value));

    const result = cpu.activate(.sigmoid, value);

    assert(result >= 0);

    return result;
}

fn inverse_run(separator: *Separator, frames: *const Run) void {
    assert(frames.count <= frames_max);
    assert(frames.output.len == frames.count * window);

    const count = frames.count;
    const estimate = separator.buffers.estimate;
    const inverse = &separator.weights.inverse;
    const real: Matrix.Input = .{ .rows = count, .stride = spectrum_size, .values = estimate };
    const output: Matrix.Output = .{ .stride = window, .values = frames.output };

    const imaginary: Matrix.Input = .{
        .rows = count,
        .stride = spectrum_size,
        .values = estimate[bins..],
    };

    inverse.real.multiply(&real, &output, &.{ .bias = null, .mode = .assign });
    inverse.imaginary.multiply(&imaginary, &output, &.{ .bias = null, .mode = .accumulate });
}
