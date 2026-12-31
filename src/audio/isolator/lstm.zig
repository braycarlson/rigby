const std = @import("std");

const engine = @import("../../engine.zig");

const Matrix = @import("matrix.zig");

const assert = std.debug.assert;
const cpu = engine.cpu;

const Lstm = @This();

bias: []f32,
input: Matrix,
recurrent: Matrix,

pub const Step = struct {
    cell: []f32,
    gates: []const f32,
    hidden: []f32,
    rows: u32,
    stride: u32,
};

const Gate = enum(u32) {
    input = 0,
    output = 1,
    forget = 2,
    candidate = 3,
};

const Gates = struct {
    projected: *const [gates_size]f32,
    summed: *const [gates_size]f32,
};

const Row = struct {
    cell: *[hidden_size]f32,
    hidden: *[hidden_size]f32,
};

pub const hidden_size: u32 = 256;
pub const gates_size: u32 = 4 * hidden_size;
const lanes = cpu.lanes;
const Lane = @Vector(lanes, f32);

comptime {
    assert(hidden_size % lanes == 0);
    assert(gates_size == 1024);
}

pub fn step(lstm: *const Lstm, state: *const Step, scratch: []f32) void {
    assert(state.rows > 0);
    assert(state.stride >= gates_size);
    assert(scratch.len >= state.rows * gates_size);
    assert(state.hidden.len == state.rows * hidden_size);
    assert(state.cell.len == state.rows * hidden_size);
    assert(state.gates.len >= (state.rows - 1) * state.stride + gates_size);
    assert(lstm.recurrent.rows == hidden_size);

    const sums = scratch[0 .. state.rows * gates_size];

    const input: Matrix.Input = .{
        .rows = state.rows,
        .stride = hidden_size,
        .values = state.hidden,
    };

    const output: Matrix.Output = .{ .stride = gates_size, .values = sums };

    lstm.recurrent.multiply(&input, &output, &.{ .bias = null, .mode = .assign });

    for (0..state.rows) |row| {
        const gates: Gates = .{
            .projected = state.gates[row * state.stride ..][0..gates_size],
            .summed = sums[row * gates_size ..][0..gates_size],
        };

        const recurrent: Row = .{
            .cell = state.cell[row * hidden_size ..][0..hidden_size],
            .hidden = state.hidden[row * hidden_size ..][0..hidden_size],
        };

        row_update(gates, recurrent);
    }
}

fn row_update(gates: Gates, row: Row) void {
    assert(gates.projected.len == gates_size);
    assert(row.cell.len == hidden_size);

    var unit: u32 = 0;

    while (unit < hidden_size) : (unit += lanes) {
        const input_gate = cpu.activate_lanes(lanes, .sigmoid, gate_of(gates, .input, unit));
        const output_gate = cpu.activate_lanes(lanes, .sigmoid, gate_of(gates, .output, unit));
        const forget_gate = cpu.activate_lanes(lanes, .sigmoid, gate_of(gates, .forget, unit));
        const candidate = cpu.activate_lanes(lanes, .tanh, gate_of(gates, .candidate, unit));
        const previous: Lane = row.cell[unit..][0..lanes].*;
        const updated = @mulAdd(Lane, forget_gate, previous, input_gate * candidate);

        row.cell[unit..][0..lanes].* = updated;
        row.hidden[unit..][0..lanes].* = output_gate * cpu.activate_lanes(lanes, .tanh, updated);
    }

    assert(unit == hidden_size);
}

fn gate_of(gates: Gates, gate: Gate, unit: u32) Lane {
    assert(unit % lanes == 0);
    assert(unit + lanes <= hidden_size);

    const first = @backingInt(gate) * hidden_size + unit;
    const projected: Lane = gates.projected[first..][0..lanes].*;
    const summed: Lane = gates.summed[first..][0..lanes].*;

    return projected + summed;
}

pub fn project(lstm: *const Lstm, input: Matrix.Input, gates: Matrix.Output) void {
    assert(input.rows > 0);
    assert(gates.stride >= gates_size);
    assert(lstm.input.columns == gates_size);

    lstm.input.multiply(&input, &gates, &.{ .bias = lstm.bias, .mode = .assign });
}

const testing = std.testing;

const Reference = struct {
    cell: [hidden_size]f64,
    hidden: [hidden_size]f64,
};

const Sources = struct {
    bias: []const f32,
    input: []const f32,
    recurrent: []const f32,
    values: []const f32,
};

fn sigmoid(value: f64) f64 {
    assert(!std.math.isNan(value));
    assert(value > -1000);

    const denominator: f64 = 1 + @exp(-value);
    const result = 1 / denominator;

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

fn state_fill(random: std.Random, values: []f32, expected: []f64) void {
    assert(values.len == expected.len);
    assert(values.len == hidden_size);

    for (values, expected) |*value, *wanted| {
        value.* = random.float(f32) - 0.5;
        wanted.* = value.*;
    }
}

fn reference_step(reference: *Reference, sources: *const Sources) void {
    assert(sources.bias.len == gates_size);
    assert(sources.recurrent.len == gates_size * hidden_size);
    assert(sources.input.len == gates_size * sources.values.len);

    const width = sources.values.len;
    var sums: [gates_size]f64 = undefined;

    for (&sums, 0..) |*sum, gate| {
        const input_row = sources.input[gate * width ..][0..width];
        const recurrent_row = sources.recurrent[gate * hidden_size ..][0..hidden_size];

        sum.* = sources.bias[gate];

        for (input_row, sources.values) |weight, value| sum.* += @as(f64, weight) * value;
        for (recurrent_row, reference.hidden) |weight, value| sum.* += @as(f64, weight) * value;
    }

    for (0..hidden_size) |unit| {
        const input_gate = sigmoid(sums[unit]);
        const output_gate = sigmoid(sums[hidden_size + unit]);
        const forget_gate = sigmoid(sums[2 * hidden_size + unit]);
        const candidate = std.math.tanh(sums[3 * hidden_size + unit]);

        reference.cell[unit] = forget_gate * reference.cell[unit] + input_gate * candidate;
        reference.hidden[unit] = output_gate * std.math.tanh(reference.cell[unit]);
    }
}

test Lstm {
    const input_size: u32 = 3;
    var prng = std.Random.DefaultPrng.init(0x6c73746d);
    const random = prng.random();
    var input_source: [gates_size * input_size]f32 = undefined;
    var recurrent_source: [gates_size * hidden_size]f32 = undefined;
    var bias: [gates_size]f32 = undefined;
    const input_shape: Matrix.Shape = .{ .columns = gates_size, .rows = input_size };
    const recurrent_shape: Matrix.Shape = .{ .columns = gates_size, .rows = hidden_size };
    var input_storage: [Matrix.size_of(input_shape)]f32 = undefined;
    var recurrent_storage: [Matrix.size_of(recurrent_shape)]f32 = undefined;

    for (&input_source) |*value| value.* = random.float(f32) - 0.5;
    for (&recurrent_source) |*value| value.* = (random.float(f32) - 0.5) * 0.1;
    for (&bias) |*value| value.* = random.float(f32) - 0.5;

    const lstm: Lstm = .{
        .bias = &bias,
        .input = .of(&input_storage, input_shape),
        .recurrent = .of(&recurrent_storage, recurrent_shape),
    };

    lstm.input.pack_transposed(&input_source);
    lstm.recurrent.pack_transposed(&recurrent_source);

    var hidden: [hidden_size]f32 = undefined;
    var cell: [hidden_size]f32 = undefined;
    var reference: Reference = undefined;

    state_fill(random, &hidden, &reference.hidden);
    state_fill(random, &cell, &reference.cell);

    const input_values = [input_size]f32{ 0.25, -0.5, 1 };
    var gates: [gates_size]f32 = undefined;
    var scratch: [gates_size]f32 = undefined;

    reference_step(&reference, &.{
        .bias = &bias,
        .input = &input_source,
        .recurrent = &recurrent_source,
        .values = &input_values,
    });

    const input: Matrix.Input = .{ .rows = 1, .stride = input_size, .values = &input_values };
    const output: Matrix.Output = .{ .stride = gates_size, .values = &gates };

    const state: Step = .{
        .cell = &cell,
        .gates = &gates,
        .hidden = &hidden,
        .rows = 1,
        .stride = gates_size,
    };

    lstm.project(input, output);
    lstm.step(&state, &scratch);

    for (hidden, reference.hidden) |actual, expected| {
        try testing.expectApproxEqAbs(expected, actual, 2e-6);
    }

    for (cell, reference.cell) |actual, expected| {
        try testing.expectApproxEqAbs(expected, actual, 2e-6);
    }
}
