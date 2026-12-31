const std = @import("std");

const assert = std.debug.assert;

const Network = @This();

denoise_state: [denoise_size]f32,
noise_state: [noise_size]f32,
vad_state: [vad_size]f32,

const Activation = enum {
    relu,
    sigmoid,
    tanh,
};

const Dense = struct {
    activation: Activation,
    bias: u32,
    inputs: u32,
    neurons: u32,
    weights: u32,
};

const Gru = struct {
    bias: u32,
    inputs: u32,
    neurons: u32,
    recurrent: u32,
    weights: u32,
};

const Block = struct {
    count: u32,
    offset: u32,
};

const Column = struct {
    first: u32,
    stride: u32,
};

const Gate = struct {
    gate: u32,
    neuron: u32,
};

const Operands = struct {
    input: []const f32,
    state: []const f32,
};

const Recurrence = struct {
    reset: []const f32,
    state: []const f32,
};

pub const features_count: u32 = 42;
pub const gains_count: u32 = 22;
const denoise_size: u32 = 96;
const dense_size: u32 = 24;
const noise_size: u32 = 48;
const vad_size: u32 = 24;
const neurons_max: u32 = 128;
const tansig_count: u32 = 201;
const weights_scale: f32 = 0.00390625;
const weights = @embedFile("weights.bin");

const block_counts = [_]u32{
    1008,
    24,
    1728,
    1728,
    72,
    12960,
    6912,
    144,
    32832,
    27648,
    288,
    2112,
    22,
    24,
    1,
};

const blocks = blocks_layout();
const tansig_offset: u32 = blocks[blocks.len - 1].offset + blocks[blocks.len - 1].count;
const tansig_table = tansig_decode();

const input_dense: Dense = .{
    .activation = .tanh,
    .bias = blocks[1].offset,
    .inputs = features_count,
    .neurons = dense_size,
    .weights = blocks[0].offset,
};

const vad_gru: Gru = .{
    .bias = blocks[4].offset,
    .inputs = dense_size,
    .neurons = vad_size,
    .recurrent = blocks[3].offset,
    .weights = blocks[2].offset,
};

const noise_gru: Gru = .{
    .bias = blocks[7].offset,
    .inputs = dense_size + vad_size + features_count,
    .neurons = noise_size,
    .recurrent = blocks[6].offset,
    .weights = blocks[5].offset,
};

const denoise_gru: Gru = .{
    .bias = blocks[10].offset,
    .inputs = vad_size + noise_size + features_count,
    .neurons = denoise_size,
    .recurrent = blocks[9].offset,
    .weights = blocks[8].offset,
};

const denoise_output: Dense = .{
    .activation = .sigmoid,
    .bias = blocks[12].offset,
    .inputs = denoise_size,
    .neurons = gains_count,
    .weights = blocks[11].offset,
};

const vad_output: Dense = .{
    .activation = .sigmoid,
    .bias = blocks[14].offset,
    .inputs = vad_size,
    .neurons = 1,
    .weights = blocks[13].offset,
};

comptime {
    assert(weights.len == tansig_offset + tansig_count * 4);
    assert(input_dense.inputs * input_dense.neurons == block_counts[0]);
    assert(vad_gru.inputs * vad_gru.neurons * 3 == block_counts[2]);
    assert(noise_gru.inputs * noise_gru.neurons * 3 == block_counts[5]);
    assert(denoise_gru.inputs * denoise_gru.neurons * 3 == block_counts[8]);
    assert(denoise_output.inputs * denoise_output.neurons == block_counts[11]);
    assert(denoise_gru.inputs <= 3 * neurons_max);
    assert(weights_scale * 256 == 1);
}

pub fn init(network: *Network) void {
    assert(network.vad_state.len == vad_size);
    assert(tansig_table[0] == 0);

    @memset(&network.denoise_state, 0);
    @memset(&network.noise_state, 0);
    @memset(&network.vad_state, 0);
}

pub fn compute(
    network: *Network,
    features: *const [features_count]f32,
    gains: *[gains_count]f32,
) f32 {
    assert(features.len == features_count);
    assert(gains.len == gains_count);

    var dense_output: [dense_size]f32 = undefined;
    var vad: [1]f32 = undefined;

    dense_compute(&input_dense, features, &dense_output);
    gru_compute(&vad_gru, &network.vad_state, &dense_output);
    dense_compute(&vad_output, &network.vad_state, &vad);

    var noise_input: [noise_gru.inputs]f32 = undefined;

    @memcpy(noise_input[0..dense_size], &dense_output);
    @memcpy(noise_input[dense_size..][0..vad_size], &network.vad_state);
    @memcpy(noise_input[dense_size + vad_size ..], features);

    gru_compute(&noise_gru, &network.noise_state, &noise_input);

    var denoise_input: [denoise_gru.inputs]f32 = undefined;

    @memcpy(denoise_input[0..vad_size], &network.vad_state);
    @memcpy(denoise_input[vad_size..][0..noise_size], &network.noise_state);
    @memcpy(denoise_input[vad_size + noise_size ..], features);

    gru_compute(&denoise_gru, &network.denoise_state, &denoise_input);
    dense_compute(&denoise_output, &network.denoise_state, gains);

    assert(vad[0] >= 0);
    assert(vad[0] <= 1);

    return vad[0];
}

fn bias_of(offset: u32) f32 {
    assert(offset < tansig_offset);
    assert(weights.len > offset);

    const value: i8 = @bitCast(weights[offset]);
    const result: f32 = @floatFromInt(value);

    assert(result >= -128);
    assert(result <= 127);

    return result;
}

fn accumulate(sum: f32, column: Column, input: []const f32) f32 {
    assert(column.first + (input.len - 1) * column.stride < tansig_offset);
    assert(!std.math.isNan(sum));

    var result = sum;

    for (input, 0..) |element, index| {
        const value: i8 = @bitCast(
            weights[column.first + @as(u32, @intCast(index)) * column.stride],
        );

        result += @as(f32, @floatFromInt(value)) * element;
    }

    assert(!std.math.isNan(result));

    return result;
}

fn accumulate_gated(sum: f32, column: Column, recurrence: *const Recurrence) f32 {
    assert(column.first + (recurrence.state.len - 1) * column.stride < tansig_offset);
    assert(recurrence.reset.len == recurrence.state.len);
    assert(!std.math.isNan(sum));

    var result = sum;

    for (recurrence.state, recurrence.reset, 0..) |element, gate, index| {
        const value: i8 = @bitCast(
            weights[column.first + @as(u32, @intCast(index)) * column.stride],
        );

        result += @as(f32, @floatFromInt(value)) * element * gate;
    }

    assert(!std.math.isNan(result));

    return result;
}

fn dense_compute(layer: *const Dense, input: []const f32, output: []f32) void {
    assert(input.len == layer.inputs);
    assert(output.len == layer.neurons);

    for (output, 0..) |*value, neuron| {
        const index: u32 = @intCast(neuron);
        const column: Column = .{ .first = layer.weights + index, .stride = layer.neurons };
        const sum = accumulate(bias_of(layer.bias + index), column, input);

        value.* = weights_scale * sum;
    }

    for (output) |*value| {
        value.* = activate(layer.activation, value.*);
    }
}

fn gru_compute(layer: *const Gru, state: []f32, input: []const f32) void {
    assert(input.len == layer.inputs);
    assert(state.len == layer.neurons);

    var update: [neurons_max]f32 = undefined;
    var reset: [neurons_max]f32 = undefined;
    var hidden: [neurons_max]f32 = undefined;
    const operands: Operands = .{ .input = input, .state = state };

    for (update[0..layer.neurons], 0..) |*value, neuron| {
        const sum = gate_sum(layer, .{ .gate = 0, .neuron = @intCast(neuron) }, &operands);

        value.* = sigmoid_approximate(weights_scale * sum);
    }

    for (reset[0..layer.neurons], 0..) |*value, neuron| {
        const sum = gate_sum(layer, .{ .gate = 1, .neuron = @intCast(neuron) }, &operands);

        value.* = sigmoid_approximate(weights_scale * sum);
    }

    for (hidden[0..layer.neurons], 0..) |*value, neuron| {
        const recurrence: Recurrence = .{ .reset = reset[0..layer.neurons], .state = state };

        const sum = candidate_sum(
            layer,
            @intCast(neuron),
            &.{ .input = input, .state = state },
            &recurrence,
        );

        const candidate = relu(weights_scale * sum);

        value.* = update[neuron] * state[neuron] + (1 - update[neuron]) * candidate;
    }

    @memcpy(state, hidden[0..layer.neurons]);
}

fn gate_sum(layer: *const Gru, gate: Gate, operands: *const Operands) f32 {
    assert(gate.gate < 2);
    assert(gate.neuron < layer.neurons);
    assert(operands.input.len == layer.inputs);

    const stride = 3 * layer.neurons;
    const column = gate.gate * layer.neurons + gate.neuron;
    const bias = bias_of(layer.bias + column);

    const from_input = accumulate(
        bias,
        .{ .first = layer.weights + column, .stride = stride },
        operands.input,
    );

    const result = accumulate(
        from_input,
        .{ .first = layer.recurrent + column, .stride = stride },
        operands.state,
    );

    assert(!std.math.isNan(result));

    return result;
}

fn candidate_sum(
    layer: *const Gru,
    neuron: u32,
    operands: *const Operands,
    recurrence: *const Recurrence,
) f32 {
    assert(neuron < layer.neurons);
    assert(operands.input.len == layer.inputs);
    assert(recurrence.reset.len == layer.neurons);

    const stride = 3 * layer.neurons;
    const column = 2 * layer.neurons + neuron;
    const bias = bias_of(layer.bias + column);

    const from_input = accumulate(
        bias,
        .{ .first = layer.weights + column, .stride = stride },
        operands.input,
    );

    const result = accumulate_gated(
        from_input,
        .{ .first = layer.recurrent + column, .stride = stride },
        recurrence,
    );

    assert(!std.math.isNan(result));

    return result;
}

fn relu(value: f32) f32 {
    assert(!std.math.isNan(value));

    if (value < 0) return 0;

    return value;
}

fn activate(activation: Activation, value: f32) f32 {
    assert(!std.math.isNan(value));
    assert(@backingInt(activation) < @typeInfo(Activation).@"enum".field_names.len);

    const result = switch (activation) {
        .relu => relu(value),
        .sigmoid => sigmoid_approximate(value),
        .tanh => tansig_approximate(value),
    };

    assert(result >= -1);

    return result;
}

pub fn tansig_approximate(input: f32) f32 {
    assert(!std.math.isNan(input));

    if (!(input < 8)) return 1;
    if (!(input > -8)) return -1;

    var value = input;
    var sign: f32 = 1;

    if (value < 0) {
        value = -value;
        sign = -1;
    }

    const rounded = @floor(@as(f64, 0.5 + 25 * value));
    const index: u32 = @intFromFloat(rounded);
    const step: f32 = @floatFromInt(index);

    value -= 0.04 * step;

    var result = tansig_table[index];
    const slope = 1 - result * result;

    result = result + value * slope * (1 - result * value);

    const signed = sign * result;

    assert(signed >= -1);
    assert(signed <= 1);

    return signed;
}

pub fn sigmoid_approximate(input: f32) f32 {
    assert(!std.math.isNan(input));

    const half: f64 = 0.5;
    const scaled: f32 = @floatCast(half * @as(f64, input));
    const tanh: f64 = tansig_approximate(scaled);
    const result: f32 = @floatCast(half + half * tanh);

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

fn blocks_layout() [block_counts.len]Block {
    var result: [block_counts.len]Block = undefined;
    var offset: u32 = 0;

    for (&result, block_counts) |*block, count| {
        block.* = .{ .count = count, .offset = offset };
        offset += count;
    }

    assert(offset > 0);

    return result;
}

fn tansig_decode() [tansig_count]f32 {
    @setEvalBranchQuota(10_000);

    var table: [tansig_count]f32 = undefined;

    for (&table, 0..) |*value, index| {
        const bytes = weights[tansig_offset + index * 4 ..][0..4];

        value.* = @bitCast(std.mem.readInt(u32, bytes, .little));
    }

    assert(table[0] == 0);

    return table;
}

const testing = std.testing;

test "the table approximation of tanh stays within a thousandth" {
    var value: f32 = -9;

    while (value < 9) : (value += 0.0137) {
        try testing.expectApproxEqAbs(std.math.tanh(value), tansig_approximate(value), 1e-3);
    }
}

test "the sigmoid approximation matches the logistic function" {
    var value: f32 = -18;

    while (value < 18) : (value += 0.031) {
        const denominator: f32 = 1 + @exp(-value);
        const exact: f32 = 1 / denominator;

        try testing.expectApproxEqAbs(exact, sigmoid_approximate(value), 1e-3);
    }
}

test "the network gives gains and a voice probability within the unit range" {
    var network: Network = undefined;
    var features: [features_count]f32 = undefined;
    var gains: [gains_count]f32 = undefined;

    network.init();

    for (&features, 0..) |*value, index| {
        value.* = @as(f32, @floatFromInt(index % 7)) * 0.3 - 1;
    }

    const probability = network.compute(&features, &gains);

    try testing.expect(probability >= 0);
    try testing.expect(probability <= 1);

    for (gains) |gain| {
        try testing.expect(gain >= 0);
        try testing.expect(gain <= 1);
    }
}
