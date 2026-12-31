const std = @import("std");

const engine = @import("../../engine.zig");

const assert = std.debug.assert;
const cpu = engine.cpu;

const lanes = cpu.lanes;
const Lane = @Vector(lanes, f32);

pub fn softmax(values: []f32) void {
    assert(values.len > 0);
    assert(values.len <= std.math.maxInt(u32));

    var largest: f32 = -std.math.inf(f32);

    for (values) |value| largest = @max(largest, value);

    assert(!std.math.isNan(largest));

    const whole = values.len - values.len % lanes;
    const shift: Lane = @splat(largest);
    var sums: Lane = @splat(0);
    var index: usize = 0;

    while (index < whole) : (index += lanes) {
        const exponent = cpu.exponential(lanes, @as(Lane, values[index..][0..lanes].*) - shift);

        values[index..][0..lanes].* = exponent;
        sums += exponent;
    }

    var sum: f32 = @reduce(.Add, sums);

    for (values[whole..]) |*value| {
        const exponent = cpu.exponential(1, @splat(value.* - largest));

        value.* = exponent[0];
        sum += value.*;
    }

    assert(sum >= 1);

    const scale = 1 / sum;

    for (values) |*value| value.* *= scale;
}

pub fn standardize(values: []f32, epsilon: f32) void {
    assert(values.len > 0);
    assert(epsilon > 0);

    const count: f32 = @floatFromInt(values.len);
    var total: f32 = 0;

    for (values) |value| total += value;

    const mean = total / count;
    var squares: f32 = 0;

    for (values) |value| squares += (value - mean) * (value - mean);

    const deviation: f32 = @sqrt(squares / count + epsilon);
    const scale = 1 / deviation;

    for (values) |*value| value.* = (value.* - mean) * scale;
}

pub const Affine = struct {
    scale: []const f32,
    shift: []const f32,
};

pub fn affine(values: []f32, transform: *const Affine) void {
    assert(values.len == transform.scale.len);
    assert(values.len == transform.shift.len);

    for (values, transform.scale, transform.shift) |*value, factor, offset| {
        value.* = value.* * factor + offset;
    }
}

pub fn activate(comptime activation: cpu.Activation, values: []f32) void {
    assert(values.len % lanes == 0);
    assert(values.len > 0);

    var index: usize = 0;

    while (index < values.len) : (index += lanes) {
        const lane: Lane = values[index..][0..lanes].*;

        values[index..][0..lanes].* = cpu.activate_lanes(lanes, activation, lane);
    }
}

const testing = std.testing;

test softmax {
    var values = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 1000 };

    softmax(&values);

    try testing.expectApproxEqAbs(@as(f32, 1), values[10], 1e-6);

    var small = [_]f32{ 0, @log(@as(f32, 3)) };

    softmax(&small);

    try testing.expectApproxEqAbs(@as(f32, 0.25), small[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.75), small[1], 1e-6);
}

test standardize {
    var values = [_]f32{ 1, 3 };

    standardize(&values, 1e-12);

    try testing.expectApproxEqAbs(@as(f32, -1), values[0], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1), values[1], 1e-5);

    affine(&values, &.{ .scale = &.{ 2, 3 }, .shift = &.{ 1, 1 } });

    try testing.expectApproxEqAbs(@as(f32, -1), values[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 4), values[1], 1e-4);
}
