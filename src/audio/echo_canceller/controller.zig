const std = @import("std");

const engine = @import("../../engine.zig");

const bind = @import("bind.zig");

const assert = std.debug.assert;
const gguf = engine.gguf;

const Controller = @This();

bins_gru: GruType(.{ .hidden = bin_hidden, .inputs = bin_inputs }),
bins_head: HeadType(bin_hidden),
bins_norm: Norm,
global_gru: GruType(.{ .hidden = global_hidden, .inputs = feature_count }),
global_norm: Norm,
partitions_bias: [2]f32,
partitions_gru: GruType(.{ .hidden = partition_hidden, .inputs = partition_inputs }),
partitions_head: HeadType(partition_hidden),
partitions_weight: [2]f32,
state_bins: [bins][bin_hidden]f32,
state_global: [global_hidden]f32,
state_partitions: [partitions][partition_hidden]f32,

pub const Features = [bins][feature_count]f32;

pub const Gains = struct {
    bins: [bins]f32,
    partitions: [partitions]f32,
};

pub const Statistics = struct {
    filter_energy: [partitions]f32,
    power_sum: [partitions]f32,
};

const Norm = struct {
    bias: [normalized_count]f32,
    weight: [normalized_count]f32,
};

const GruShape = struct {
    hidden: u32,
    inputs: u32,
};

pub const bins: u32 = 129;
pub const feature_count: u32 = 10;
pub const partitions: u32 = 128;
const bin_hidden: u32 = 16;
const bin_inputs: u32 = feature_count + global_hidden;
const epsilon: f32 = 1e-5;
const global_hidden: u32 = 8;
const log_floor: f32 = 1e-10;
const normalized_count: u32 = 6;
const partition_hidden: u32 = 8;
const partition_inputs: u32 = 2 + global_hidden;

comptime {
    assert(normalized_count < feature_count);
    assert(bin_inputs == 18);
    assert(partition_inputs == 10);
}

pub fn bind_weights(controller: *Controller, file: *const gguf.File) bind.Error!void {
    assert(file.tensor_count > 0);
    assert(controller.state_bins.len == bins);

    try controller.global_gru.bind_weights(file, "daf.glob.gru");
    try bind.vector(file, "daf.glob.norm.ln.weight", &controller.global_norm.weight);
    try bind.vector(file, "daf.glob.norm.ln.bias", &controller.global_norm.bias);
    try controller.bins_gru.bind_weights(file, "daf.bins.gru");
    try bind.vector(file, "daf.bins.norm.ln.weight", &controller.bins_norm.weight);
    try bind.vector(file, "daf.bins.norm.ln.bias", &controller.bins_norm.bias);
    try controller.bins_head.bind_weights(file, "daf.head");
    try controller.partitions_gru.bind_weights(file, "daf.part.gru");
    try bind.vector(file, "daf.part.ln.weight", &controller.partitions_weight);
    try bind.vector(file, "daf.part.ln.bias", &controller.partitions_bias);
    try controller.partitions_head.bind_weights(file, "daf.part.head");

    controller.reset();
}

pub fn reset(controller: *Controller) void {
    assert(controller.state_global.len == global_hidden);
    assert(controller.state_partitions.len == partitions);

    @memset(&controller.state_global, 0);

    for (&controller.state_bins) |*state| @memset(state, 0);
    for (&controller.state_partitions) |*state| @memset(state, 0);
}

pub fn step(
    controller: *Controller,
    features: *const Features,
    statistics: *const Statistics,
    gains: *Gains,
) void {
    assert(features.len == bins);
    assert(statistics.filter_energy.len == partitions);

    var mean: [feature_count]f32 = @splat(0);
    var normalized: [feature_count]f32 = undefined;

    for (features) |*bin| {
        for (&mean, bin) |*sum, feature| sum.* += feature;
    }

    for (&mean) |*sum| sum.* /= @as(f32, bins);

    norm_apply(&controller.global_norm, &mean, &normalized);
    controller.global_gru.step(&normalized, &controller.state_global);

    for (features, &controller.state_bins, &gains.bins) |*bin, *state, *gain| {
        var input: [bin_inputs]f32 = undefined;

        norm_apply(&controller.bins_norm, bin, input[0..feature_count]);
        @memcpy(input[feature_count..], &controller.state_global);
        controller.bins_gru.step(&input, state);
        gain.* = controller.bins_head.gain(state);
    }

    controller.partitions_step(statistics, &gains.partitions);

    assert(gains.bins[0] >= 0);
    assert(gains.bins[0] <= 2);
}

fn partitions_step(
    controller: *Controller,
    statistics: *const Statistics,
    gains: *[partitions]f32,
) void {
    assert(statistics.power_sum.len == partitions);
    assert(gains.len == partitions);

    const count: f32 = @floatFromInt(bins);
    const weight = &controller.partitions_weight;
    const bias = &controller.partitions_bias;

    for (
        statistics.filter_energy,
        statistics.power_sum,
        &controller.state_partitions,
        gains,
    ) |energy, power, *state, *gain| {
        const energy_mean: f32 = energy / count;
        const power_mean: f32 = power / count;
        const first: f32 = @log10(energy_mean + log_floor);
        const second: f32 = @log10(power_mean + log_floor);
        const mean: f32 = 0.5 * (first + second);
        const spread: f32 = (first - mean) * (first - mean) + (second - mean) * (second - mean);
        const deviation: f32 = @sqrt(0.5 * spread + epsilon);
        const inverse: f32 = 1 / deviation;
        var input: [partition_inputs]f32 = undefined;

        input[0] = (first - mean) * inverse * weight[0] + bias[0];
        input[1] = (second - mean) * inverse * weight[1] + bias[1];
        @memcpy(input[2..], &controller.state_global);
        controller.partitions_gru.step(&input, state);
        gain.* = controller.partitions_head.gain(state);
    }

    assert(gains[0] >= 0);
    assert(gains[partitions - 1] <= 2);
}

fn norm_apply(
    norm: *const Norm,
    input: *const [feature_count]f32,
    output: *[feature_count]f32,
) void {
    assert(norm.weight.len == normalized_count);
    assert(input.len == feature_count);

    const count: f32 = @floatFromInt(normalized_count);
    const values = input[0..normalized_count];
    var mean: f32 = 0;
    var variance: f32 = 0;

    for (values) |value| mean += value;

    mean /= count;

    for (values) |value| variance += (value - mean) * (value - mean);

    variance /= count;

    const deviation: f32 = @sqrt(variance + epsilon);
    const inverse: f32 = 1 / deviation;

    for (output[0..normalized_count], values, norm.weight, norm.bias) |*out, value, scale, shift| {
        out.* = (value - mean) * inverse * scale + shift;
    }

    @memcpy(output[normalized_count..], input[normalized_count..]);
}

fn GruType(comptime shape: GruShape) type {
    comptime assert(shape.inputs > 0);
    comptime assert(shape.hidden > 0);

    const hidden = shape.hidden;
    const inputs = shape.inputs;

    return struct {
        bias_hidden: [3 * hidden]f32,
        bias_input: [3 * hidden]f32,
        weights_hidden: [3 * hidden * hidden]f32,
        weights_input: [3 * hidden * inputs]f32,

        const Gru = @This();

        fn bind_weights(
            gru: *Gru,
            file: *const gguf.File,
            comptime prefix: []const u8,
        ) bind.Error!void {
            assert(file.tensor_count > 0);
            assert(prefix.len > 0);

            const input_dimensions = [_]u64{ inputs, 3 * hidden };
            const hidden_dimensions = [_]u64{ hidden, 3 * hidden };

            try bind.tensor(file, prefix ++ ".weight_ih", &input_dimensions, &gru.weights_input);
            try bind.tensor(file, prefix ++ ".weight_hh", &hidden_dimensions, &gru.weights_hidden);
            try bind.vector(file, prefix ++ ".bias_ih", &gru.bias_input);
            try bind.vector(file, prefix ++ ".bias_hh", &gru.bias_hidden);
        }

        fn step(gru: *const Gru, input: *const [inputs]f32, state: *[hidden]f32) void {
            assert(input.len == inputs);
            assert(!std.math.isNan(state[0]));

            var gates_input: [3 * hidden]f32 = undefined;
            var gates_hidden: [3 * hidden]f32 = undefined;

            for (&gates_input, &gates_hidden, 0..) |*gate_input, *gate_hidden, gate| {
                const row_input = gru.weights_input[gate * inputs ..][0..inputs];
                const row_hidden = gru.weights_hidden[gate * hidden ..][0..hidden];
                var input_sum = gru.bias_input[gate];
                var hidden_sum = gru.bias_hidden[gate];

                for (row_input, input) |weight, value| input_sum += weight * value;
                for (row_hidden, state) |weight, value| hidden_sum += weight * value;

                gate_input.* = input_sum;
                gate_hidden.* = hidden_sum;
            }

            for (state, 0..) |*value, index| {
                const update_sum = gates_input[hidden + index] + gates_hidden[hidden + index];
                const reset_gate = sigmoid(gates_input[index] + gates_hidden[index]);
                const update_gate = sigmoid(update_sum);
                const hidden_part = reset_gate * gates_hidden[2 * hidden + index];
                const candidate = std.math.tanh(gates_input[2 * hidden + index] + hidden_part);

                value.* = (1 - update_gate) * candidate + update_gate * value.*;
            }

            assert(!std.math.isNan(state[0]));
        }
    };
}

fn HeadType(comptime hidden: u32) type {
    comptime assert(hidden > 0);
    comptime assert(hidden <= 64);

    return struct {
        bias: [1]f32,
        weight: [hidden]f32,

        const Head = @This();

        fn bind_weights(
            head: *Head,
            file: *const gguf.File,
            comptime prefix: []const u8,
        ) bind.Error!void {
            assert(file.tensor_count > 0);
            assert(prefix.len > 0);

            try bind.tensor(file, prefix ++ ".weight", &.{ hidden, 1 }, &head.weight);
            try bind.vector(file, prefix ++ ".bias", &head.bias);
        }

        fn gain(head: *const Head, state: *const [hidden]f32) f32 {
            assert(state.len == hidden);
            assert(!std.math.isNan(head.bias[0]));

            var sum = head.bias[0];

            for (head.weight, state) |weight, value| sum += weight * value;

            const result = 2 * sigmoid(sum);

            assert(result >= 0);
            assert(result <= 2);

            return result;
        }
    };
}

fn sigmoid(value: f32) f32 {
    assert(!std.math.isNan(value));
    assert(!std.math.isInf(value));

    const denominator: f32 = 1 + @exp(-value);
    const result: f32 = 1 / denominator;

    assert(result >= 0);
    assert(result <= 1);

    return result;
}
