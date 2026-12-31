const std = @import("std");

const Tensor = @import("tensor.zig");

const assert = std.debug.assert;

pub const Activation = enum(u32) {
    gelu,
    gelu_tanh,
    hard_sigmoid,
    hard_swish,
    identity,
    leaky_relu,
    leaky_relu_fifth,
    mish,
    relu,
    relu6,
    relu20,
    sigmoid,
    silu,
    tanh,
};

pub const Layer = struct {
    activation: Activation,
    bias: ?[]const f32,
    weights: []const f32,
};

pub const Geometry = struct {
    dilation: u32,
    groups: u32,
    kernel: u32,
    padding: u32,
    stride: u32,

    pub fn output_extent(geometry: *const Geometry, extent: u32) u32 {
        assert(extent > 0);
        assert(geometry.stride > 0);

        const span = geometry.dilation * (geometry.kernel - 1) + 1;
        const padded = extent + 2 * geometry.padding;

        assert(padded >= span);

        return @divFloor(padded - span, geometry.stride) + 1;
    }
};

pub const Extent = struct {
    height: u32,
    width: u32,
};

pub const Flow = struct {
    input: *const Tensor,
    output: *const Tensor,
};

pub const Excitation = struct {
    expand: *const Layer,
    squeeze: *const Layer,
};

pub const Segment = struct {
    tensor: Tensor,
    upsampled: bool,
};

pub const Scratch = struct {
    band: []f32,
    part: Part,
    samples: []Sample,
};

pub const Part = struct {
    count: u32,
    index: u32,

    pub const whole: Part = .{ .count = 1, .index = 0 };
};

pub const Span = struct {
    count: u32,
    first: u32,

    pub fn end(span: Span) u32 {
        assert(span.count > 0);
        assert(span.first <= std.math.maxInt(u32) - span.count);

        return span.first + span.count;
    }
};

pub const Area = struct {
    channels: Span,
    pixels: Span,
};

pub const Stripe = struct {
    channels: Span,
    rows: Span,
};

pub const Axis = struct {
    extent_input: u32,
    extent_resized: u32,
    scale: f32,
};

pub const Footprint = struct {
    end: u32,
    first: u32,
    high: f32,
    low: f32,

    pub fn length(footprint: Footprint) f32 {
        assert(footprint.first < footprint.end);
        assert(footprint.low < footprint.high);

        return footprint.high - footprint.low;
    }

    pub fn weight(footprint: Footprint, cell: u32) f32 {
        assert(cell >= footprint.first);
        assert(cell < footprint.end);

        const start: f32 = @floatFromInt(cell);
        const covered = @min(footprint.high, start + 1) - @max(footprint.low, start);

        assert(covered >= 0);
        assert(covered <= 1);

        return covered;
    }
};

pub const Footprints = struct {
    columns: Footprint,
    rows: Footprint,
};

pub const Sample = struct {
    first: u32,
    second: u32,
    weight_first: f32,
    weight_second: f32,
};

const Tile = struct {
    chunks: u32,
    width: u32,
};

pub const band_rows: u32 = 8;
pub const blur_radius_max: u32 = 64;
pub const block_channels: u32 = 4;
pub const tile_chunks: u32 = 3;
pub const hard_sigmoid_alpha: f32 = 0.1666666716337204;
pub const hard_sigmoid_beta: f32 = 0.5;
pub const leaky_slope: f32 = 0.01;
pub const leaky_slope_fifth: f32 = 0.2;
pub const erf_p: f32 = 0.3275911;
pub const gelu_tanh_cubic: f32 = 0.044715;
pub const gelu_tanh_scale: f32 = 0.7978845608028654;
pub const softplus_threshold: f32 = 20;
pub const lanes: u32 = 8;
const dot_width: u32 = 4 * lanes;

pub const erf_coefficients = [5]f32{
    0.254829592,
    -0.284496736,
    1.421413741,
    -1.453152027,
    1.061405429,
};

const tile_pair: Tile = .{ .chunks = 2, .width = lanes };
const tile_scalar: Tile = .{ .chunks = 1, .width = 1 };
const tile_single: Tile = .{ .chunks = 1, .width = lanes };
const tile_wide: Tile = .{ .chunks = tile_chunks, .width = lanes };

comptime {
    assert(band_rows >= 1);
    assert(block_channels >= 1);
    assert(lanes >= 2);
}

pub const Pixel = struct {
    blue: u8,
    luma: u8,
    red: u8,
};

pub const Pair = struct {
    left: [3]f32,
    right: [3]f32,
};

pub const Line = struct {
    count: u32,
    stride: u32,
};

pub fn rgb_of(pixel: Pixel) [3]f32 {
    assert(pixel.luma <= 255);
    assert(pixel.red <= 255);

    const luma: f32 = @as(f32, @floatFromInt(pixel.luma)) - 16;
    const blue: f32 = @as(f32, @floatFromInt(pixel.blue)) - 128;
    const red: f32 = @as(f32, @floatFromInt(pixel.red)) - 128;
    const scaled = luma * 1.1643835;

    const result = [3]f32{
        std.math.clamp((scaled + 1.5960268 * red) / 255, 0, 1),
        std.math.clamp((scaled - 0.3917623 * blue - 0.8129676 * red) / 255, 0, 1),
        std.math.clamp((scaled + 2.0172321 * blue) / 255, 0, 1),
    };

    assert(result[1] >= 0);

    return result;
}

pub fn pack(pair: *const Pair) [4]u8 {
    assert(pair.left[0] >= 0);
    assert(pair.right[0] <= 1);

    const luma_left = luma_of(pair.left);
    const luma_right = luma_of(pair.right);
    const red: f32 = (pair.left[0] + pair.right[0]) * 0.5;
    const green: f32 = (pair.left[1] + pair.right[1]) * 0.5;
    const blue: f32 = (pair.left[2] + pair.right[2]) * 0.5;
    const blue_difference = 128 - 37.797 * red - 74.203 * green + 112 * blue;
    const red_difference = 128 + 112 * red - 93.786 * green - 18.214 * blue;

    return .{
        byte_of(luma_left),
        byte_of(blue_difference),
        byte_of(luma_right),
        byte_of(red_difference),
    };
}

fn luma_of(color: [3]f32) f32 {
    assert(color[0] >= 0);
    assert(color[2] <= 1);

    const result = 16 + 65.481 * color[0] + 128.553 * color[1] + 24.966 * color[2];

    assert(result >= 16);

    return result;
}

fn byte_of(value: f32) u8 {
    assert(!std.math.isNan(value));

    return @intFromFloat(@round(std.math.clamp(value, 0, 255)));
}

pub fn box_line(source: []const f32, target: []f32, line: Line, radius: u32) void {
    assert(radius > 0);
    assert(radius <= blur_radius_max);
    assert(line.count > 0);
    assert(source.len >= (line.count - 1) * line.stride + 1);
    assert(target.len >= (line.count - 1) * line.stride + 1);

    const last: i64 = line.count - 1;
    const span: f32 = @floatFromInt(2 * radius + 1);
    var sum: f32 = 0;

    for (0..2 * radius + 1) |step| {
        const position = std.math.clamp(@as(i64, @intCast(step)) - radius, 0, last);

        sum += source[@as(u32, @intCast(position)) * line.stride];
    }

    for (0..line.count) |index| {
        const signed: i64 = @intCast(index);
        const leaving = std.math.clamp(signed - radius, 0, last);
        const entering = std.math.clamp(signed + radius + 1, 0, last);

        target[index * line.stride] = sum / span;
        sum += source[@as(u32, @intCast(entering)) * line.stride];
        sum -= source[@as(u32, @intCast(leaving)) * line.stride];
    }
}

pub fn LevelsType(comptime width: u32) type {
    comptime assert(width >= 1);
    comptime assert(width <= 2 * lanes);

    return struct {
        blue: @Vector(width, f32),
        luma: @Vector(width, f32),
        red: @Vector(width, f32),
    };
}

pub fn rgb_lanes(comptime width: u32, levels: LevelsType(width)) [3]@Vector(width, f32) {
    comptime assert(width >= 1);

    assert(@reduce(.And, levels.luma <= @as(@Vector(width, f32), @splat(255))));
    assert(@reduce(.And, levels.blue <= @as(@Vector(width, f32), @splat(255))));

    const Vector = @Vector(width, f32);
    const zero: Vector = @splat(0);
    const one: Vector = @splat(1);
    const luma = levels.luma - @as(Vector, @splat(16));
    const blue = levels.blue - @as(Vector, @splat(128));
    const red = levels.red - @as(Vector, @splat(128));
    const scaled = luma * @as(Vector, @splat(1.1643835));
    const red_lift = @as(Vector, @splat(1.5960268)) * red;
    const green_blue = @as(Vector, @splat(0.3917623)) * blue;
    const green_red = @as(Vector, @splat(0.8129676)) * red;
    const blue_lift = @as(Vector, @splat(2.0172321)) * blue;
    const red_scaled = (scaled + red_lift) / @as(@Vector(width, f32), @splat(255));
    const green_scaled = (scaled - green_blue - green_red) / @as(@Vector(width, f32), @splat(255));
    const blue_scaled = (scaled + blue_lift) / @as(@Vector(width, f32), @splat(255));

    return .{
        @max(zero, @min(red_scaled, one)),
        @max(zero, @min(green_scaled, one)),
        @max(zero, @min(blue_scaled, one)),
    };
}

pub fn pack_lanes(comptime width: u32, colors: [3]@Vector(width, f32)) [2 * width]u8 {
    comptime assert(width % 2 == 0);
    comptime assert(width <= 2 * lanes);

    const Vector = @Vector(width, f32);
    const Half = @Vector(@divExact(width, 2), f32);
    const half: Half = @splat(0.5);
    const even = comptime lanes_of(width, .even);
    const odd = comptime lanes_of(width, .odd);

    assert(@reduce(.And, colors[0] >= @as(Vector, @splat(0))));
    assert(@reduce(.And, colors[2] <= @as(Vector, @splat(1))));

    const luma = @as(Vector, @splat(16)) + @as(Vector, @splat(65.481)) * colors[0] +
        @as(Vector, @splat(128.553)) * colors[1] + @as(Vector, @splat(24.966)) * colors[2];

    var averages: [3]Half = undefined;

    inline for (&averages, colors) |*average, color| {
        const left: Half = @shuffle(f32, color, undefined, even);
        const right: Half = @shuffle(f32, color, undefined, odd);

        average.* = (left + right) * half;
    }

    const red = averages[0];
    const green = averages[1];
    const blue = averages[2];

    const blue_difference = @as(Half, @splat(128)) - @as(Half, @splat(37.797)) * red -
        @as(Half, @splat(74.203)) * green + @as(Half, @splat(112)) * blue;

    const red_difference = @as(Half, @splat(128)) + @as(Half, @splat(112)) * red -
        @as(Half, @splat(93.786)) * green - @as(Half, @splat(18.214)) * blue;

    const joined = comptime lanes_joined(width);
    const chroma: Vector = @shuffle(f32, blue_difference, red_difference, joined);
    const interleaved = comptime lanes_interleaved(width);

    return @shuffle(u8, byte_lanes(width, luma), byte_lanes(width, chroma), interleaved);
}

fn byte_lanes(comptime width: u32, values: @Vector(width, f32)) @Vector(width, u8) {
    comptime assert(width >= 1);

    assert(@reduce(.And, values == values));

    const Vector = @Vector(width, f32);
    const clamped = @max(@as(Vector, @splat(0)), @min(values, @as(Vector, @splat(255))));
    const result: @Vector(width, u8) = @intFromFloat(@round(clamped));

    assert(@reduce(.And, result <= @as(@Vector(width, u8), @splat(255))));

    return result;
}

const Parity = enum(u32) {
    even,
    odd,
};

fn lanes_of(comptime width: u32, comptime parity: Parity) @Vector(@divExact(width, 2), i32) {
    comptime assert(width % 2 == 0);
    comptime assert(width >= 2);

    var result: [@divExact(width, 2)]i32 = undefined;

    for (&result, 0..) |*lane, index| {
        lane.* = @intCast(2 * index + @backingInt(parity));
    }

    return result;
}

fn lanes_joined(comptime width: u32) @Vector(width, i32) {
    comptime assert(width % 2 == 0);
    comptime assert(width >= 2);

    const half = @divExact(width, 2);
    var result: [width]i32 = undefined;

    for (&result, 0..) |*lane, index| {
        const signed: i32 = @intCast(index);

        lane.* = if (index < half) signed else ~(signed - half);
    }

    return result;
}

fn lanes_interleaved(comptime width: u32) @Vector(2 * width, i32) {
    comptime assert(width % 2 == 0);
    comptime assert(width >= 2);

    const half: i32 = @divExact(width, 2);
    var result: [2 * width]i32 = undefined;

    for (0..@divExact(width, 2)) |pair| {
        const signed: i32 = @intCast(pair);

        result[pair * 4 ..][0..4].* = .{ 2 * signed, ~signed, 2 * signed + 1, ~(half + signed) };
    }

    return result;
}

pub const Pass = struct {
    line: Line,
    radius: u32,
};

pub fn box_lanes(comptime width: u32, source: []const f32, target: []f32, pass: Pass) void {
    comptime assert(width >= 1);

    assert(pass.radius > 0);
    assert(pass.radius <= blur_radius_max);
    assert(pass.line.count > 0);
    assert(source.len >= (pass.line.count - 1) * pass.line.stride + width);
    assert(target.len >= (pass.line.count - 1) * pass.line.stride + width);

    const Vector = @Vector(width, f32);
    const line = pass.line;
    const radius = pass.radius;
    const last: i64 = line.count - 1;
    const span: Vector = @splat(@floatFromInt(2 * radius + 1));
    var sum: Vector = @splat(0);

    for (0..2 * radius + 1) |step| {
        const position = std.math.clamp(@as(i64, @intCast(step)) - radius, 0, last);
        const values: Vector = source[@as(u32, @intCast(position)) * line.stride ..][0..width].*;

        sum += values;
    }

    for (0..line.count) |index| {
        const signed: i64 = @intCast(index);
        const leaving = std.math.clamp(signed - radius, 0, last);
        const entering = std.math.clamp(signed + radius + 1, 0, last);
        const added: Vector = source[@as(u32, @intCast(entering)) * line.stride ..][0..width].*;
        const removed: Vector = source[@as(u32, @intCast(leaving)) * line.stride ..][0..width].*;

        target[index * line.stride ..][0..width].* = sum / @as(@Vector(width, f32), span);
        sum += added;
        sum -= removed;
    }
}

pub fn activate(activation: Activation, value: f32) f32 {
    assert(!std.math.isNan(value));

    const result = switch (activation) {
        .gelu => @as([1]f32, gelu_lanes(1, @splat(value)))[0],
        .gelu_tanh => @as([1]f32, gelu_tanh_lanes(1, @splat(value)))[0],
        .hard_sigmoid => hard_sigmoid(value),
        .hard_swish => value * hard_sigmoid(value),
        .identity => value,
        .leaky_relu => if (value < 0) value * leaky_slope else value,
        .leaky_relu_fifth => if (value < 0) value * leaky_slope_fifth else value,
        .mish => @as([1]f32, mish_lanes(1, @splat(value)))[0],
        .relu => @max(value, 0),
        .relu6 => std.math.clamp(value, 0, 6),
        .relu20 => std.math.clamp(value, 0, 20),
        .sigmoid => @as([1]f32, activate_each(1, .sigmoid, @splat(value)))[0],
        .silu => value * @as([1]f32, activate_each(1, .sigmoid, @splat(value)))[0],
        .tanh => @as([1]f32, activate_each(1, .tanh, @splat(value)))[0],
    };

    assert(!std.math.isNan(result));

    return result;
}

fn hard_sigmoid(value: f32) f32 {
    assert(!std.math.isNan(value));

    const result = std.math.clamp(hard_sigmoid_alpha * value + hard_sigmoid_beta, 0, 1);

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

pub fn activate_lanes(
    comptime width: u32,
    activation: Activation,
    values: @Vector(width, f32),
) @Vector(width, f32) {
    comptime assert(width == 1 or width == lanes);

    assert(@reduce(.And, values == values));

    const Lane = @Vector(width, f32);
    const zero: Lane = @splat(0);
    const one: Lane = @splat(1);
    const alpha: Lane = @splat(hard_sigmoid_alpha);
    const beta: Lane = @splat(hard_sigmoid_beta);

    return switch (activation) {
        .gelu => gelu_lanes(width, values),
        .gelu_tanh => gelu_tanh_lanes(width, values),
        .hard_sigmoid => @min(@max(@mulAdd(Lane, alpha, values, beta), zero), one),
        .hard_swish => values * @min(@max(@mulAdd(Lane, alpha, values, beta), zero), one),
        .identity => values,
        .leaky_relu => @select(f32, values < zero, values * @as(Lane, @splat(leaky_slope)), values),
        .leaky_relu_fifth => @select(
            f32,
            values < zero,
            values * @as(Lane, @splat(leaky_slope_fifth)),
            values,
        ),
        .mish => mish_lanes(width, values),
        .relu => @max(values, zero),
        .relu6 => @min(@max(values, zero), @as(Lane, @splat(6))),
        .relu20 => @min(@max(values, zero), @as(Lane, @splat(20))),
        .sigmoid => activate_each(width, .sigmoid, values),
        .silu => values * activate_each(width, .sigmoid, values),
        .tanh => activate_each(width, .tanh, values),
    };
}

pub fn gelu_lanes(comptime width: u32, values: @Vector(width, f32)) @Vector(width, f32) {
    comptime assert(width >= 1);

    assert(@reduce(.And, values == values));

    const Lane = @Vector(width, f32);
    const half: Lane = @splat(0.5);
    const one: Lane = @splat(1);
    const scaled = values * @as(Lane, @splat(std.math.sqrt1_2));

    return half * values * (one + erf_lanes(width, scaled));
}

pub fn gelu_tanh_lanes(comptime width: u32, values: @Vector(width, f32)) @Vector(width, f32) {
    comptime assert(width >= 1);

    assert(@reduce(.And, values == values));

    const Lane = @Vector(width, f32);
    const cube = values * values * values;
    const inner = @mulAdd(Lane, cube, @splat(gelu_tanh_cubic), values);
    const powers = exponential(width, inner * @as(Lane, @splat(-2 * gelu_tanh_scale)));

    return values / (@as(Lane, @splat(1.0)) + powers);
}

pub fn mish_lanes(comptime width: u32, values: @Vector(width, f32)) @Vector(width, f32) {
    comptime assert(width >= 1);

    assert(@reduce(.And, values == values));

    const Lane = @Vector(width, f32);
    const threshold: Lane = @splat(softplus_threshold);
    const power = exponential(width, @min(values, threshold));
    const product = power * (power + @as(Lane, @splat(2.0)));
    const result = values * product / (product + @as(Lane, @splat(2.0)));

    return @select(f32, values > threshold, values, result);
}

pub fn erf_lanes(comptime width: u32, values: @Vector(width, f32)) @Vector(width, f32) {
    comptime assert(width >= 1);

    assert(@reduce(.And, values == values));

    const Lane = @Vector(width, f32);
    const one: Lane = @splat(1);
    const magnitude = @abs(values);
    const denominator = @mulAdd(Lane, magnitude, @splat(erf_p), one);
    const ratio = @as(Lane, @splat(1.0)) / denominator;
    var polynomial: Lane = @splat(erf_coefficients[4]);

    polynomial = @mulAdd(Lane, polynomial, ratio, @splat(erf_coefficients[3]));
    polynomial = @mulAdd(Lane, polynomial, ratio, @splat(erf_coefficients[2]));
    polynomial = @mulAdd(Lane, polynomial, ratio, @splat(erf_coefficients[1]));
    polynomial = @mulAdd(Lane, polynomial, ratio, @splat(erf_coefficients[0]));
    polynomial *= ratio;

    const decay = exponential(width, -magnitude * magnitude);
    const positive = one - polynomial * decay;
    const negative = values < @as(Lane, @splat(0));

    return @select(f32, negative, -positive, positive);
}

fn activate_each(
    comptime width: u32,
    comptime activation: Activation,
    values: @Vector(width, f32),
) @Vector(width, f32) {
    comptime assert(width == 1 or width == lanes);
    comptime assert(activation == .sigmoid or activation == .tanh);

    assert(@reduce(.And, values == values));

    const Lane = @Vector(width, f32);
    const scale: Lane = @splat(if (activation == .sigmoid) -1 else -2);
    const powers: [width]f32 = exponential(width, values * scale);
    var result: [width]f32 = undefined;

    for (&result, 0..) |*value, index| {
        const power: f32 = powers[index];
        const denominator: f32 = 1 + power;

        value.* = if (activation == .sigmoid) 1 / denominator else (1 - power) / denominator;
    }

    return result;
}

pub fn exponential(comptime width: u32, values: @Vector(width, f32)) @Vector(width, f32) {
    comptime assert(width >= 1);

    assert(@reduce(.And, values == values));

    const Lane = @Vector(width, f32);
    const Bits = @Vector(width, i32);
    const clamped = @min(@max(values, @as(Lane, @splat(-87.3))), @as(Lane, @splat(88.3)));
    const whole = @floor(@mulAdd(Lane, clamped, @splat(std.math.log2e), @splat(0.5)));
    const high = @mulAdd(Lane, whole, @splat(-0.693359375), clamped);
    const reduced = @mulAdd(Lane, whole, @splat(2.12194440e-4), high);
    var polynomial: Lane = @splat(1.9875691500e-4);

    polynomial = @mulAdd(Lane, polynomial, reduced, @splat(1.3981999507e-3));
    polynomial = @mulAdd(Lane, polynomial, reduced, @splat(8.3334519073e-3));
    polynomial = @mulAdd(Lane, polynomial, reduced, @splat(4.1665795894e-2));
    polynomial = @mulAdd(Lane, polynomial, reduced, @splat(1.6666665459e-1));
    polynomial = @mulAdd(Lane, polynomial, reduced, @splat(5.0000001201e-1));
    polynomial = @mulAdd(Lane, polynomial, reduced * reduced, reduced + @as(Lane, @splat(1)));

    const exponent: Bits = @intFromFloat(whole);
    const scale: Lane = @bitCast((exponent + @as(Bits, @splat(127))) << @splat(23));

    return polynomial * scale;
}

pub fn sample(axis: Axis, index: u32) Sample {
    assert(axis.scale > 0);
    assert(axis.extent_input > 0);
    assert(index < axis.extent_resized);

    const limit: f32 = @floatFromInt(axis.extent_input - 1);
    const position_raw = if (axis.extent_resized > 1)
        (@as(f32, @floatFromInt(index)) + 0.5) / axis.scale - 0.5
    else
        0;

    const position = std.math.clamp(position_raw, 0, limit);
    const first: u32 = @min(@as(u32, @intFromFloat(position)), axis.extent_input - 1);
    const second = @min(first + 1, axis.extent_input - 1);

    if (first == second) {
        return .{ .first = first, .second = second, .weight_first = 0.5, .weight_second = 0.5 };
    }

    const fraction = position - @as(f32, @floatFromInt(first));

    assert(fraction >= 0);
    assert(fraction <= 1);

    return .{
        .first = first,
        .second = second,
        .weight_first = 1 - fraction,
        .weight_second = fraction,
    };
}

pub const Corners = struct {
    extent_input: u32,
    extent_resized: u32,
};

pub fn sample_corners(corners: Corners, index: u32) Sample {
    assert(corners.extent_input > 0);
    assert(index < corners.extent_resized);

    const single: Sample = .{ .first = 0, .second = 0, .weight_first = 0.5, .weight_second = 0.5 };

    if (corners.extent_input == 1) return single;
    if (corners.extent_resized == 1) return single;

    const span_input: f32 = @floatFromInt(corners.extent_input - 1);
    const span_resized: f32 = @floatFromInt(corners.extent_resized - 1);
    const position = @as(f32, @floatFromInt(index)) * (span_input / span_resized);
    const limit = corners.extent_input - 1;
    const first: u32 = @min(@as(u32, @intFromFloat(position)), limit);
    const second = @min(first + 1, limit);
    const fraction = std.math.clamp(position - @as(f32, @floatFromInt(first)), 0, 1);

    assert(first <= second);
    assert(second < corners.extent_input);

    return .{
        .first = first,
        .second = second,
        .weight_first = 1 - fraction,
        .weight_second = fraction,
    };
}

pub fn resize_corners_stripe(flow: Flow, samples: []const Sample, stripe: Stripe) void {
    assert(flow.output.shape.channels == flow.input.shape.channels);
    assert(!flow.input.overlaps(flow.output.data));
    assert(samples.len == flow.output.shape.width);
    assert(stripe.channels.end() <= flow.output.shape.channels);
    assert(stripe.rows.end() <= flow.output.shape.height);

    const input = flow.input;
    const output = flow.output;

    const vertical: Corners = .{
        .extent_input = input.shape.height,
        .extent_resized = output.shape.height,
    };

    for (stripe.channels.first..stripe.channels.end()) |channel| {
        const source = input.plane(@intCast(channel));
        const target = output.plane(@intCast(channel));

        for (stripe.rows.first..stripe.rows.end()) |row| {
            const entry = sample_corners(vertical, @intCast(row));
            const upper = source[entry.first * input.shape.width ..][0..input.shape.width];
            const lower = source[entry.second * input.shape.width ..][0..input.shape.width];
            const line = target[row * output.shape.width ..][0..output.shape.width];

            for (line, samples) |*value, horizontal| {
                const top = interpolate(upper, horizontal);
                const bottom = interpolate(lower, horizontal);

                value.* = top * entry.weight_first + bottom * entry.weight_second;
            }
        }
    }
}

pub fn resize_nearest_stripe(flow: Flow, stripe: Stripe) void {
    assert(flow.output.shape.channels == flow.input.shape.channels);
    assert(!flow.input.overlaps(flow.output.data));
    assert(stripe.channels.end() <= flow.output.shape.channels);
    assert(stripe.rows.end() <= flow.output.shape.height);

    const input = flow.input.shape;
    const output = flow.output.shape;

    for (stripe.channels.first..stripe.channels.end()) |channel| {
        const source = flow.input.plane(@intCast(channel));
        const target = flow.output.plane(@intCast(channel));

        for (stripe.rows.first..stripe.rows.end()) |row| {
            const row_input = @divFloor(row * input.height, output.height);
            const line = source[row_input * input.width ..][0..input.width];

            for (target[row * output.width ..][0..output.width], 0..) |*value, column| {
                value.* = line[@divFloor(column * input.width, output.width)];
            }
        }
    }
}

pub const Stretch = struct {
    input: u32,
    resized: u32,
};

pub fn axis_stretch(stretch: Stretch) Axis {
    assert(stretch.input > 0);
    assert(stretch.resized >= stretch.input);

    const input: f32 = @floatFromInt(stretch.input);
    const resized: f32 = @floatFromInt(stretch.resized);

    return .{
        .extent_input = stretch.input,
        .extent_resized = stretch.resized,
        .scale = resized / input,
    };
}

pub fn samples_fill(axis: Axis, samples: []Sample) void {
    assert(samples.len > 0);
    assert(samples.len <= axis.extent_resized);

    for (samples, 0..) |*entry, index| {
        entry.* = sample(axis, @intCast(index));
    }
}

pub fn interpolate(row: []const f32, entry: Sample) f32 {
    assert(entry.first < row.len);
    assert(entry.second < row.len);

    return row[entry.first] * entry.weight_first + row[entry.second] * entry.weight_second;
}

pub fn resize(flow: Flow, scale: f32, samples: []Sample) void {
    assert(scale > 0);
    assert(samples.len >= flow.output.shape.width);

    const horizontal = samples[0..flow.output.shape.width];

    samples_fill(resize_axis(flow, scale), horizontal);

    const stripe: Stripe = .{
        .channels = .{ .count = flow.output.shape.channels, .first = 0 },
        .rows = .{ .count = flow.output.shape.height, .first = 0 },
    };

    resize_stripe(flow, &.{ .samples = horizontal, .scale = scale }, stripe);
}

pub fn resize_axis(flow: Flow, scale: f32) Axis {
    assert(scale > 0);
    assert(flow.output.shape.width > 0);

    return .{
        .extent_input = flow.input.shape.width,
        .extent_resized = flow.output.shape.width,
        .scale = scale,
    };
}

pub const Resampling = struct {
    samples: []const Sample,
    scale: f32,
};

pub fn resize_stripe(flow: Flow, resampling: *const Resampling, stripe: Stripe) void {
    assert(resampling.scale > 0);
    assert(flow.output.shape.channels == flow.input.shape.channels);
    assert(!flow.input.overlaps(flow.output.data));
    assert(resampling.samples.len == flow.output.shape.width);
    assert(stripe.channels.end() <= flow.output.shape.channels);
    assert(stripe.rows.end() <= flow.output.shape.height);

    const input = flow.input;
    const output = flow.output;

    const vertical_axis: Axis = .{
        .extent_input = input.shape.height,
        .extent_resized = output.shape.height,
        .scale = resampling.scale,
    };

    for (stripe.channels.first..stripe.channels.end()) |channel| {
        const source = input.plane(@intCast(channel));
        const target = output.plane(@intCast(channel));

        for (stripe.rows.first..stripe.rows.end()) |row| {
            const vertical = sample(vertical_axis, @intCast(row));
            const upper = source[vertical.first * input.shape.width ..][0..input.shape.width];
            const lower = source[vertical.second * input.shape.width ..][0..input.shape.width];
            const line = target[row * output.shape.width ..][0..output.shape.width];

            for (line, resampling.samples) |*value, entry| {
                const top = interpolate(upper, entry);
                const bottom = interpolate(lower, entry);

                value.* = top * vertical.weight_first + bottom * vertical.weight_second;
            }
        }
    }
}

pub const guided_coefficient_count: u32 = 4;
pub const guided_statistic_count: u32 = 13;
pub const guided_subsampled_count: u32 = 4;

pub fn guided_statistics(color: [3]f32, alpha: f32) [guided_statistic_count]f32 {
    assert(!std.math.isNan(alpha));
    assert(!std.math.isNan(color[0]));

    const red, const green, const blue = color;

    return .{
        red,
        green,
        blue,
        alpha,
        red * alpha,
        green * alpha,
        blue * alpha,
        red * red,
        red * green,
        red * blue,
        green * green,
        green * blue,
        blue * blue,
    };
}

pub fn guided_coefficients(
    means: *const [guided_statistic_count]f32,
    epsilon: f32,
) [guided_coefficient_count]f32 {
    assert(epsilon > 0);
    assert(!std.math.isNan(means[3]));

    const red = means[0];
    const green = means[1];
    const blue = means[2];
    const alpha = means[3];
    const cross_red = means[4] - red * alpha;
    const cross_green = means[5] - green * alpha;
    const cross_blue = means[6] - blue * alpha;
    const red_red = means[7] - red * red + epsilon;
    const red_green = means[8] - red * green;
    const red_blue = means[9] - red * blue;
    const green_green = means[10] - green * green + epsilon;
    const green_blue = means[11] - green * blue;
    const blue_blue = means[12] - blue * blue + epsilon;
    const adjugate_red_red = green_green * blue_blue - green_blue * green_blue;
    const adjugate_red_green = red_blue * green_blue - red_green * blue_blue;
    const adjugate_red_blue = red_green * green_blue - red_blue * green_green;
    const adjugate_green_green = red_red * blue_blue - red_blue * red_blue;
    const adjugate_green_blue = red_green * red_blue - red_red * green_blue;
    const adjugate_blue_blue = red_red * green_green - red_green * red_green;
    const determinant = red_red * adjugate_red_red + red_green * adjugate_red_green +
        red_blue * adjugate_red_blue;

    assert(determinant > 0);

    const inverse = 1.0 / determinant;
    const slope_red = (adjugate_red_red * cross_red + adjugate_red_green * cross_green +
        adjugate_red_blue * cross_blue) * inverse;
    const slope_green = (adjugate_red_green * cross_red + adjugate_green_green * cross_green +
        adjugate_green_blue * cross_blue) * inverse;
    const slope_blue = (adjugate_red_blue * cross_red + adjugate_green_blue * cross_green +
        adjugate_blue_blue * cross_blue) * inverse;
    const offset = alpha - (slope_red * red + slope_green * green + slope_blue * blue);

    return .{ slope_red, slope_green, slope_blue, offset };
}

pub fn footprint_of(axis: Axis, index: u32) Footprint {
    assert(axis.scale > 0);
    assert(axis.scale < 1);
    assert(index < axis.extent_resized);

    const extent: f32 = @floatFromInt(axis.extent_input);
    const step = 1.0 / axis.scale;
    const low = @min(@as(f32, @floatFromInt(index)) * step, extent - 1);
    const high = @min(low + step, extent);
    const first: u32 = @intFromFloat(low);
    const end: u32 = @min(@as(u32, @intFromFloat(@ceil(high))), axis.extent_input);

    assert(first < end);
    assert(low < high);

    return .{ .end = end, .first = first, .high = high, .low = low };
}

pub fn resize_area_stripe(flow: Flow, scale: f32, stripe: Stripe) void {
    assert(scale > 0);
    assert(scale < 1);
    assert(flow.output.shape.channels == flow.input.shape.channels);
    assert(!flow.input.overlaps(flow.output.data));
    assert(stripe.channels.end() <= flow.output.shape.channels);
    assert(stripe.rows.end() <= flow.output.shape.height);

    const input = flow.input;
    const output = flow.output;

    const vertical_axis: Axis = .{
        .extent_input = input.shape.height,
        .extent_resized = output.shape.height,
        .scale = scale,
    };

    const horizontal_axis: Axis = .{
        .extent_input = input.shape.width,
        .extent_resized = output.shape.width,
        .scale = scale,
    };

    for (stripe.channels.first..stripe.channels.end()) |channel| {
        const source = input.plane(@intCast(channel));
        const target = output.plane(@intCast(channel));

        for (stripe.rows.first..stripe.rows.end()) |row| {
            const rows = footprint_of(vertical_axis, @intCast(row));
            const line = target[row * output.shape.width ..][0..output.shape.width];

            for (line, 0..) |*value, column| {
                const footprints: Footprints = .{
                    .columns = footprint_of(horizontal_axis, @intCast(column)),
                    .rows = rows,
                };

                value.* = area_average(source, input.shape.width, &footprints);
            }
        }
    }
}

fn area_average(plane: []const f32, width: u32, footprints: *const Footprints) f32 {
    assert(footprints.rows.end * width <= plane.len);
    assert(footprints.columns.end <= width);

    const rows = footprints.rows;
    const columns = footprints.columns;
    var sum: f32 = 0;

    for (rows.first..rows.end) |row| {
        const line = plane[row * width ..][0..width];
        var across: f32 = 0;

        for (columns.first..columns.end) |column| {
            across += line[column] * columns.weight(@intCast(column));
        }

        sum += across * rows.weight(@intCast(row));
    }

    const average = sum / (rows.length() * columns.length());

    assert(!std.math.isNan(average));

    return average;
}

pub fn convolution(flow: Flow, layer: *const Layer, geometry: *const Geometry) void {
    assert(!flow.input.overlaps(flow.output.data));
    assert(flow.input.shape.channels % geometry.groups == 0);
    assert(flow.output.shape.channels % geometry.groups == 0);
    assert(flow.output.shape.height == geometry.output_extent(flow.input.shape.height));
    assert(flow.output.shape.width == geometry.output_extent(flow.input.shape.width));

    const output = flow.output;
    const per_group_input = @divExact(flow.input.shape.channels, geometry.groups);
    const per_group_output = @divExact(output.shape.channels, geometry.groups);
    const filter_size = per_group_input * geometry.kernel * geometry.kernel;

    assert(layer.weights.len == output.shape.channels * filter_size);

    for (0..output.shape.channels) |channel_output| {
        const group: u32 = @intCast(@divFloor(channel_output, per_group_output));
        const bias = if (layer.bias) |values| values[channel_output] else 0;
        const filter = layer.weights[channel_output * filter_size ..][0..filter_size];
        const target = output.plane(@intCast(channel_output));

        for (target, 0..) |*value, index| {
            const window: Window = .{
                .channel_first = group * per_group_input,
                .column = @intCast(index % output.shape.width),
                .row = @intCast(@divFloor(index, output.shape.width)),
            };

            const sum = convolution_point(flow.input, filter, geometry, window);

            value.* = activate(layer.activation, bias + sum);
        }
    }
}

const Window = struct {
    channel_first: u32,
    column: u32,
    row: u32,
};

fn convolution_point(
    input: *const Tensor,
    filter: []const f32,
    geometry: *const Geometry,
    window: Window,
) f32 {
    assert(filter.len % (geometry.kernel * geometry.kernel) == 0);
    assert(window.channel_first < input.shape.channels);

    const channel_count = @divExact(filter.len, geometry.kernel * geometry.kernel);
    const origin_row = @as(i64, window.row * geometry.stride) - geometry.padding;
    const origin_column = @as(i64, window.column * geometry.stride) - geometry.padding;
    var sum: f32 = 0;

    for (0..channel_count) |channel| {
        const source = input.plane(window.channel_first + @as(u32, @intCast(channel)));

        for (0..geometry.kernel) |kernel_row| {
            const row = origin_row + @as(i64, @intCast(kernel_row * geometry.dilation));

            if (row < 0) continue;
            if (row >= input.shape.height) continue;

            for (0..geometry.kernel) |kernel_column| {
                const reach: i64 = @intCast(kernel_column * geometry.dilation);
                const column = origin_column + reach;

                if (column < 0) continue;
                if (column >= input.shape.width) continue;

                const tap_row = channel * geometry.kernel + kernel_row;
                const tap = tap_row * geometry.kernel + kernel_column;
                const offset: usize = @intCast(row * input.shape.width + column);

                sum += filter[tap] * source[offset];
            }
        }
    }

    assert(!std.math.isNan(sum));

    return sum;
}

pub fn convolution_banded(geometry: *const Geometry) bool {
    assert(geometry.kernel > 0);
    assert(geometry.stride > 0);

    if (geometry.groups != 1) return false;
    if (geometry.dilation != 1) return false;

    return geometry.stride <= 2;
}

pub fn convolution_scratch_size(
    channels_input: u32,
    extent: Extent,
    geometry: *const Geometry,
) u32 {
    assert(channels_input > 0);
    assert(extent.width > 0);
    assert(convolution_banded(geometry));

    const rows = (band_rows - 1) * geometry.stride + geometry.kernel;
    const stride = extent.width + 2 * geometry.padding;
    const result = channels_input * rows * stride + lanes;

    assert(result > lanes);

    return result;
}

const Lattice = struct {
    channels_input: u32,
    geometry: Geometry,
    plane_size: u32,
    row_first: u32,
    stride: u32,
};

pub fn convolution_stripe(
    flow: Flow,
    layer: *const Layer,
    geometry: *const Geometry,
    scratch: []f32,
    stripe: Stripe,
) void {
    assert(convolution_banded(geometry));
    assert(!flow.input.overlaps(flow.output.data));
    assert(stripe.rows.count <= band_rows);
    assert(stripe.rows.end() <= flow.output.shape.height);
    assert(stripe.channels.end() <= flow.output.shape.channels);
    assert(stripe.channels.count % block_channels == 0);

    const input = flow.input;
    const filter_size = input.shape.channels * geometry.kernel * geometry.kernel;
    const stride = input.shape.width + 2 * geometry.padding;

    const padded: Span = .{
        .count = (stripe.rows.count - 1) * geometry.stride + geometry.kernel,
        .first = stripe.rows.first * geometry.stride,
    };

    const lattice: Lattice = .{
        .channels_input = input.shape.channels,
        .geometry = geometry.*,
        .plane_size = padded.count * stride,
        .row_first = stripe.rows.first,
        .stride = stride,
    };

    assert(layer.weights.len == flow.output.shape.channels * filter_size);
    assert(scratch.len >= lattice.channels_input * lattice.plane_size + lanes);

    for (0..input.shape.channels) |channel| {
        const target = scratch[channel * lattice.plane_size ..][0..lattice.plane_size];
        const source = input.plane(@intCast(channel));

        padded_rows_fill(source, input.shape.width, geometry, target, padded);
    }

    for (stripe.rows.first..stripe.rows.end()) |row| {
        convolution_row(flow.output, layer, &lattice, scratch, .{
            .channels = stripe.channels,
            .rows = .{ .count = 1, .first = @intCast(row) },
        });
    }
}

fn convolution_row(
    output: *const Tensor,
    layer: *const Layer,
    lattice: *const Lattice,
    scratch: []const f32,
    stripe: Stripe,
) void {
    assert(stripe.rows.count == 1);
    assert(stripe.rows.first >= lattice.row_first);
    assert(scratch.len >= lattice.channels_input * lattice.plane_size);

    const width = output.shape.width;
    const pair_count = @divFloor(width, 2 * lanes);
    const single_first = pair_count * 2 * lanes;
    const scalar_first = single_first + @divFloor(width - single_first, lanes) * lanes;
    var channel_output = stripe.channels.first;

    while (channel_output < stripe.channels.end()) : (channel_output += block_channels) {
        var cell: Cell = .{
            .channel_output = channel_output,
            .column = 0,
            .row_band = stripe.rows.first - lattice.row_first,
        };

        for (0..pair_count) |pair| {
            cell.column = @intCast(pair * 2 * lanes);

            convolution_tile(tile_pair, output, layer, lattice, scratch, cell);
        }

        if (single_first < scalar_first) {
            cell.column = single_first;

            convolution_tile(tile_single, output, layer, lattice, scratch, cell);
        }

        for (scalar_first..width) |column| {
            cell.column = @intCast(column);

            convolution_tile(tile_scalar, output, layer, lattice, scratch, cell);
        }
    }
}

fn convolution_tile(
    comptime tile: Tile,
    output: *const Tensor,
    layer: *const Layer,
    lattice: *const Lattice,
    scratch: []const f32,
    cell: Cell,
) void {
    comptime assert(tile.width == 1 or tile.width == lanes);

    assert(scratch.len >= lattice.channels_input * lattice.plane_size);
    assert(cell.column + tile.width * tile.chunks <= output.shape.width);
    assert(cell.channel_output + block_channels <= output.shape.channels);

    const Lane = @Vector(tile.width, f32);
    const geometry = lattice.geometry;
    const kernel = geometry.kernel;
    const filter_size = lattice.channels_input * kernel * kernel;
    const even_count = @divCeil(lattice.stride, 2);
    const stride: Stride = .{ .even_count = even_count, .stride = geometry.stride };
    var sums: [block_channels][tile.chunks]Lane = undefined;
    var filters: [block_channels][]const f32 = undefined;

    for (&sums, &filters, 0..) |*sum, *filter, offset| {
        const bias = if (layer.bias) |values| values[cell.channel_output + offset] else 0;

        sum.* = @splat(@splat(bias));
        filter.* = layer.weights[(cell.channel_output + offset) * filter_size ..][0..filter_size];
    }

    for (0..lattice.channels_input) |channel| {
        for (0..kernel) |kernel_row| {
            const row = cell.row_band * geometry.stride + @as(u32, @intCast(kernel_row));
            const line = scratch[channel * lattice.plane_size + row * lattice.stride ..];

            for (0..kernel) |kernel_column| {
                const reach: u32 = @intCast(kernel_column);
                const offset = tap_offset(stride, .{ .column = cell.column, .reach = reach });
                var values: [tile.chunks]Lane = undefined;

                for (&values, 0..) |*value, chunk| {
                    value.* = line[offset + chunk * tile.width ..][0..tile.width].*;
                }

                const tap = (channel * kernel + kernel_row) * kernel + kernel_column;

                taps_accumulate(tile, &sums, .{ .rows = &filters, .tap = tap }, &values);
            }
        }
    }

    const register: Register = .{
        .channels = block_channels,
        .chunks = tile.chunks,
        .layout = .rows,
        .width = tile.width,
    };

    const store: Store = .{
        .activation = layer.activation,
        .channel_output = cell.channel_output,
        .column = cell.column,
        .output = output,
        .row = cell.row_band + lattice.row_first,
    };

    tile_store(register, &store, &sums);
}

const Stride = struct {
    even_count: u32,
    stride: u32,
};

const Reach = struct {
    column: u32,
    reach: u32,
};

fn tap_offset(stride: Stride, reach: Reach) u32 {
    assert(stride.stride == 1 or stride.stride == 2);
    assert(reach.reach < stride.even_count);

    const half = @divFloor(reach.reach, 2);
    const odd = reach.reach % 2 == 1;
    const strided = if (odd) stride.even_count + reach.column + half else reach.column + half;
    const result = if (stride.stride == 1) reach.column + reach.reach else strided;

    assert(result >= reach.column);

    return result;
}

const Filters = struct {
    rows: *const [block_channels][]const f32,
    tap: usize,
};

fn taps_accumulate(
    comptime tile: Tile,
    sums: *[block_channels][tile.chunks]@Vector(tile.width, f32),
    filters: Filters,
    values: *const [tile.chunks]@Vector(tile.width, f32),
) void {
    comptime assert(tile.width == 1 or tile.width == lanes);

    assert(filters.tap < filters.rows[0].len);
    assert(filters.rows[block_channels - 1].len == filters.rows[0].len);

    const Lane = @Vector(tile.width, f32);

    for (sums, filters.rows) |*sum, filter| {
        const weight: Lane = @splat(filter[filters.tap]);

        for (sum, values) |*accumulator, value| {
            accumulator.* = @mulAdd(Lane, weight, value, accumulator.*);
        }
    }
}

fn padded_rows_fill(
    source: []const f32,
    width: u32,
    geometry: *const Geometry,
    target: []f32,
    rows: Span,
) void {
    assert(source.len % width == 0);
    assert(geometry.stride == 1 or geometry.stride == 2);

    const height: u32 = @intCast(@divExact(source.len, width));
    const stride = width + 2 * geometry.padding;
    const even_count = @divCeil(stride, 2);

    assert(target.len >= rows.count * stride);

    @memset(target[0 .. rows.count * stride], 0);

    for (0..rows.count) |index| {
        const padded_row = rows.first + @as(u32, @intCast(index));

        if (padded_row < geometry.padding) continue;
        if (padded_row - geometry.padding >= height) continue;

        const row = padded_row - geometry.padding;
        const line = target[index * stride ..][0..stride];
        const values = source[row * width ..][0..width];

        if (geometry.stride == 1) {
            @memcpy(line[geometry.padding..][0..width], values);

            continue;
        }

        deinterleave(values, line, .{ .even_count = even_count, .padding = geometry.padding });
    }
}

const Interleave = struct {
    even_count: u32,
    padding: u32,
};

fn deinterleave(values: []const f32, line: []f32, interleave: Interleave) void {
    assert(values.len + 2 * interleave.padding == line.len);
    assert(interleave.even_count == @divCeil(line.len, 2));

    const Double = @Vector(2 * lanes, f32);
    const even_lanes = comptime lanes_of(2 * lanes, .even);
    const odd_lanes = comptime lanes_of(2 * lanes, .odd);
    const width: u32 = @intCast(values.len);
    var column: u32 = interleave.padding % 2;

    for (0..column) |index| {
        const padded: u32 = @as(u32, @intCast(index)) + interleave.padding;
        const half = @divFloor(padded, 2);

        line[if (padded % 2 == 0) half else interleave.even_count + half] = values[index];
    }

    while (column + 2 * lanes <= width) : (column += 2 * lanes) {
        const pair: Double = values[column..][0 .. 2 * lanes].*;
        const half = @divExact(column + interleave.padding, 2);
        const odd_first = interleave.even_count + half;

        line[half..][0..lanes].* = @shuffle(f32, pair, undefined, even_lanes);
        line[odd_first..][0..lanes].* = @shuffle(f32, pair, undefined, odd_lanes);
    }

    for (column..width) |index| {
        const padded: u32 = @as(u32, @intCast(index)) + interleave.padding;
        const half = @divFloor(padded, 2);

        line[if (padded % 2 == 0) half else interleave.even_count + half] = values[index];
    }
}

pub fn depthwise_scratch_size(extent: Extent, padding: u32) u32 {
    assert(extent.height > 0);
    assert(padding <= 8);

    return (extent.height + 2 * padding) * (extent.width + 2 * padding) + lanes;
}

pub fn depthwise_stripe(
    flow: Flow,
    layer: *const Layer,
    geometry: *const Geometry,
    scratch: []f32,
    stripe: Stripe,
) void {
    assert(geometry.groups == flow.input.shape.channels);
    assert(flow.input.shape.channels == flow.output.shape.channels);
    assert(!flow.input.overlaps(flow.output.data));
    assert(geometry.stride == 1 or geometry.stride == 2);
    assert(stripe.channels.end() <= flow.output.shape.channels);
    assert(stripe.rows.end() <= flow.output.shape.height);

    const input = flow.input;
    const output = flow.output;
    const kernel_area = geometry.kernel * geometry.kernel;
    const reach = geometry.dilation * (geometry.kernel - 1);

    const rows: Span = .{
        .count = (stripe.rows.count - 1) * geometry.stride + reach + 1,
        .first = stripe.rows.first * geometry.stride,
    };

    const padded: Padded = .{
        .height = rows.count,
        .stride = input.shape.width + 2 * geometry.padding,
    };

    assert(layer.weights.len == input.shape.channels * kernel_area);
    assert(scratch.len >= padded.height * padded.stride + lanes);

    for (stripe.channels.first..stripe.channels.end()) |channel| {
        const filter = layer.weights[channel * kernel_area ..][0..kernel_area];
        const bias = if (layer.bias) |values| values[channel] else 0;
        const plane = output.plane(@intCast(channel));
        const source = input.plane(@intCast(channel));

        padded_rows_fill(source, input.shape.width, geometry, scratch, rows);

        for (stripe.rows.first..stripe.rows.end()) |row| {
            const line = plane[row * output.shape.width ..][0..output.shape.width];

            const taps: Taps = .{
                .bias = bias,
                .filter = filter,
                .geometry = geometry.*,
                .padded = padded,
                .row = @as(u32, @intCast(row)) - stripe.rows.first,
            };

            depthwise_row(scratch, line, layer.activation, &taps);
        }
    }
}

const Padded = struct {
    height: u32,
    stride: u32,
};

const Taps = struct {
    bias: f32,
    filter: []const f32,
    geometry: Geometry,
    padded: Padded,
    row: u32,
};

fn depthwise_row(
    scratch: []const f32,
    line: []f32,
    activation: Activation,
    taps: *const Taps,
) void {
    assert(line.len > 0);
    assert(scratch.len >= taps.padded.height * taps.padded.stride);
    assert(taps.filter.len == taps.geometry.kernel * taps.geometry.kernel);

    const strip: Strip = .{
        .activation = activation,
        .line = line,
        .scratch = scratch,
        .taps = taps,
    };

    inline for (fixed_geometries) |fixed| {
        if (fixed.matches(&taps.geometry)) return depthwise_row_fixed(fixed, &strip);
    }

    const chunk_count = @divFloor(line.len, lanes);
    var cursor: Cursor = .{ .column = 0 };

    for (0..chunk_count) |chunk| {
        cursor.column = @intCast(chunk * lanes);

        depthwise_chunk(tile_single, scratch, line, activation, taps, cursor);
    }

    for (chunk_count * lanes..line.len) |column| {
        cursor.column = @intCast(column);

        depthwise_chunk(tile_scalar, scratch, line, activation, taps, cursor);
    }
}

const Cursor = struct {
    column: u32,
};

const Strip = struct {
    activation: Activation,
    line: []f32,
    scratch: []const f32,
    taps: *const Taps,
};

const Fixed = struct {
    dilation: u32,
    kernel: u32,
    stride: u32,

    fn matches(fixed: Fixed, geometry: *const Geometry) bool {
        assert(geometry.kernel > 0);
        assert(fixed.kernel > 0);

        if (geometry.kernel != fixed.kernel) return false;
        if (geometry.stride != fixed.stride) return false;

        return geometry.dilation == fixed.dilation;
    }

    fn reach_of(fixed: Fixed, comptime parity: Parity) u32 {
        assert(fixed.kernel % 2 == 1);
        assert(fixed.stride == 2);

        var result: u32 = 0;

        for (0..fixed.kernel) |kernel_column| {
            const reach: u32 = @intCast(kernel_column * fixed.dilation);

            if (reach % 2 == @backingInt(parity)) result = @divFloor(reach, 2);
        }

        assert(2 * result <= (fixed.kernel - 1) * fixed.dilation);

        return result;
    }
};

const fixed_geometries = [_]Fixed{
    .{ .dilation = 1, .kernel = 3, .stride = 1 },
    .{ .dilation = 1, .kernel = 3, .stride = 2 },
    .{ .dilation = 1, .kernel = 5, .stride = 1 },
    .{ .dilation = 1, .kernel = 5, .stride = 2 },
    .{ .dilation = 2, .kernel = 5, .stride = 1 },
};

fn depthwise_row_fixed(comptime fixed: Fixed, strip: *const Strip) void {
    assert(strip.line.len > 0);
    assert(fixed.matches(&strip.taps.geometry));

    const width: u32 = @intCast(strip.line.len);

    if (width < lanes) {
        for (0..width) |column| depthwise_fixed(fixed, tile_scalar, strip, @intCast(column));

        return;
    }

    var column: u32 = 0;

    while (column + lanes <= width) : (column += lanes) {
        depthwise_fixed(fixed, tile_single, strip, column);
    }

    if (column < width) depthwise_fixed(fixed, tile_single, strip, width - lanes);
}

fn depthwise_fixed(
    comptime fixed: Fixed,
    comptime tile: Tile,
    strip: *const Strip,
    column: u32,
) void {
    comptime assert(tile.chunks == 1);

    const width = tile.width;

    assert(column + width <= strip.line.len);
    assert(strip.taps.filter.len == fixed.kernel * fixed.kernel);

    const Vector = @Vector(width, f32);
    const taps = strip.taps;
    const filter = taps.filter[0 .. fixed.kernel * fixed.kernel];
    const stride = taps.padded.stride;
    const reach_last = fixed.dilation * (fixed.kernel - 1);
    var sum: Vector = @splat(taps.bias);

    inline for (0..fixed.kernel) |kernel_row| {
        const row = taps.row * fixed.stride + kernel_row * fixed.dilation;
        const padded_line = strip.scratch[row * stride ..][0..stride];

        if (fixed.stride == 1) {
            const window = padded_line[column..][0 .. width + reach_last];

            inline for (0..fixed.kernel) |kernel_column| {
                const values: Vector = window[kernel_column * fixed.dilation ..][0..width].*;
                const weight: Vector = @splat(filter[kernel_row * fixed.kernel + kernel_column]);

                sum = @mulAdd(Vector, weight, values, sum);
            }
        } else {
            const even_reach = comptime fixed.reach_of(.even);
            const odd_reach = comptime fixed.reach_of(.odd);
            const even = padded_line[column..][0 .. width + even_reach];
            const odd = padded_line[@divCeil(stride, 2) + column ..][0 .. width + odd_reach];

            inline for (0..fixed.kernel) |kernel_column| {
                const reach = kernel_column * fixed.dilation;
                const half = @divFloor(reach, 2);
                const source = if (reach % 2 == 0) even else odd;
                const values: Vector = source[half..][0..width].*;
                const weight: Vector = @splat(filter[kernel_row * fixed.kernel + kernel_column]);

                sum = @mulAdd(Vector, weight, values, sum);
            }
        }
    }

    strip.line[column..][0..width].* = activate_lanes(width, strip.activation, sum);
}

fn depthwise_chunk(
    comptime tile: Tile,
    scratch: []const f32,
    line: []f32,
    activation: Activation,
    taps: *const Taps,
    cursor: Cursor,
) void {
    comptime assert(tile.chunks == 1);

    const Lane = @Vector(tile.width, f32);
    const geometry = taps.geometry;
    const even_count = @divCeil(taps.padded.stride, 2);
    const reach_last = geometry.dilation * (geometry.kernel - 1);

    assert(scratch.len >= taps.padded.height * taps.padded.stride);
    assert(cursor.column + tile.width <= line.len);
    assert(taps.row * geometry.stride + reach_last < taps.padded.height);

    var sum: Lane = @splat(taps.bias);

    for (0..geometry.kernel) |kernel_row| {
        const row = taps.row * geometry.stride + @as(u32, @intCast(kernel_row)) * geometry.dilation;
        const padded_line = scratch[row * taps.padded.stride ..][0..taps.padded.stride];

        for (0..geometry.kernel) |kernel_column| {
            const reach: u32 = @as(u32, @intCast(kernel_column)) * geometry.dilation;
            const half = @divFloor(reach, 2);
            const offset = if (geometry.stride == 1)
                cursor.column + reach
            else if (reach % 2 == 0)
                cursor.column + half
            else
                even_count + cursor.column + half;

            const values: Lane = padded_line[offset..][0..tile.width].*;
            const weight: Lane = @splat(taps.filter[kernel_row * geometry.kernel + kernel_column]);

            sum = @mulAdd(Lane, weight, values, sum);
        }
    }

    line[cursor.column..][0..tile.width].* = activate_lanes(tile.width, activation, sum);
}

pub const Layout = enum(u32) {
    panels,
    rows,
};

pub const Weights = struct {
    layout: Layout,
    values: []const f32,
};

pub const Panel = struct {
    block: u32,
    channels_input: u32,
    channels_output: u32,
    taps: u32,
};

pub fn panels_pack(source: []const f32, target: []f32, panel: Panel) void {
    assert(source.len == target.len);
    assert(source.len == panel.channels_output * panel.channels_input * panel.taps);
    assert(panel.channels_output % block_channels == 0);
    assert(panel.block == block_channels);

    const row = panel.channels_input * panel.taps;
    var channel: u32 = 0;

    while (channel < panel.channels_output) {
        const width = @min(panel.block, panel.channels_output - channel);
        const block = target[channel * row ..][0 .. width * row];

        for (0..row) |index| {
            for (block[index * width ..][0..width], 0..) |*value, offset| {
                value.* = source[(channel + offset) * row + index];
            }
        }

        channel += width;
    }

    assert(channel == panel.channels_output);
}

const Register = struct {
    channels: u32,
    chunks: u32,
    layout: Layout,
    width: u32,
};

const Stream = struct {
    area: Area,
    channels_input: u32,
    inputs: []const Tensor,
    layer: *const Layer,
    output: *const Tensor,
    residual: ?*const Tensor,
    weights: Weights,
};

pub const PointwiseArea = struct {
    area: Area,
    inputs: []const Tensor,
    layer: *const Layer,
    output: *const Tensor,
    residual: ?*const Tensor,
    weights: *const Weights,
};

pub fn pointwise_area(pointwise: *const PointwiseArea) void {
    assert(pointwise.inputs.len > 0);
    assert(pointwise.weights.values.len == pointwise.layer.weights.len);

    const area = pointwise.area;
    const output = pointwise.output;

    assert(output.shape.channels % block_channels == 0);
    assert(area.channels.first % block_channels == 0);
    assert(area.channels.count % block_channels == 0);
    assert(area.channels.end() <= output.shape.channels);
    assert(area.pixels.end() <= output.shape.plane_size());

    var channels_input: u32 = 0;

    for (pointwise.inputs) |*input| {
        assert(input.same_plane(output.shape));
        assert(!input.overlaps(output.data));

        channels_input += input.shape.channels;
    }

    assert(pointwise.layer.weights.len == output.shape.channels * channels_input);

    if (pointwise.residual) |tensor| {
        assert(tensor.shape.channels == output.shape.channels);
        assert(tensor.same_plane(output.shape));
        assert(!tensor.overlaps(output.data));
    }

    const stream: Stream = .{
        .area = area,
        .channels_input = channels_input,
        .inputs = pointwise.inputs,
        .layer = pointwise.layer,
        .output = output,
        .residual = pointwise.residual,
        .weights = pointwise.weights.*,
    };

    switch (pointwise.weights.layout) {
        inline else => |layout| pointwise_pixels(layout, &stream),
    }
}

fn pointwise_pixels(comptime layout: Layout, stream: *const Stream) void {
    assert(stream.area.pixels.count > 0);
    assert(stream.area.channels.count > 0);

    const pixels = stream.area.pixels;
    const step = tile_chunks * lanes;
    var pixel = pixels.first;

    if (pixels.count < lanes) {
        while (pixel < pixels.end()) : (pixel += 1) {
            pointwise_column(layout, tile_scalar, stream, pixel);
        }

        return;
    }

    while (pixel + step <= pixels.end()) : (pixel += step) {
        pointwise_column(layout, tile_wide, stream, pixel);
    }

    while (pixel + lanes <= pixels.end()) : (pixel += lanes) {
        pointwise_column(layout, tile_single, stream, pixel);
    }

    if (pixel < pixels.end()) pointwise_column(layout, tile_single, stream, pixels.end() - lanes);
}

fn pointwise_column(
    comptime layout: Layout,
    comptime tile: Tile,
    stream: *const Stream,
    pixel: u32,
) void {
    comptime assert(tile.width == 1 or tile.width == lanes);

    assert(pixel + tile.width * tile.chunks <= stream.area.pixels.end());
    assert(pixel >= stream.area.pixels.first);

    const register: Register = .{
        .channels = block_channels,
        .chunks = tile.chunks,
        .layout = layout,
        .width = tile.width,
    };

    const channels = stream.area.channels;
    var channel = channels.first;

    while (channel < channels.end()) : (channel += block_channels) {
        const cell: Cell = .{ .channel_output = channel, .column = pixel, .row_band = 0 };

        pointwise_tile(register, stream, cell);
    }
}

fn pointwise_tile(comptime register: Register, stream: *const Stream, cell: Cell) void {
    comptime assert(register.width == 1 or register.width == lanes);
    comptime assert(register.channels == block_channels);

    assert(cell.column + register.width * register.chunks <= stream.output.shape.plane_size());
    assert(cell.channel_output + register.channels <= stream.output.shape.channels);

    const Lane = @Vector(register.width, f32);
    const channels_input = stream.channels_input;
    const size = register.channels * channels_input;
    const block = stream.weights.values[cell.channel_output * channels_input ..][0..size];
    var sums: [register.channels][register.chunks]Lane = undefined;

    for (&sums, 0..) |*sum, offset| {
        const bias = if (stream.layer.bias) |values| values[cell.channel_output + offset] else 0;

        sum.* = @splat(@splat(bias));
    }

    var channel_input: u32 = 0;

    for (stream.inputs) |*input| {
        const plane_size = input.shape.plane_size();

        for (0..input.shape.channels) |channel| {
            const first = channel * plane_size + cell.column;
            const window = input.data[first..][0 .. register.chunks * register.width];
            var values: [register.chunks]Lane = undefined;

            inline for (&values, 0..) |*value, chunk| {
                value.* = window[chunk * register.width ..][0..register.width].*;
            }

            const line: WeightLine = .{ .block = block, .channel_input = channel_input };
            const weights = channel_weights(register, &line);

            pointwise_accumulate(register, &sums, &weights, &values);
            channel_input += 1;
        }
    }

    assert(channel_input == channels_input);

    pointwise_store(register, stream, cell, &sums);
}

const WeightLine = struct {
    block: []const f32,
    channel_input: u32,
};

fn channel_weights(comptime register: Register, line: *const WeightLine) [register.channels]f32 {
    comptime assert(register.channels == block_channels);

    assert(line.block.len % register.channels == 0);
    assert(line.channel_input < @divExact(line.block.len, register.channels));

    switch (register.layout) {
        .panels => {
            const first = line.channel_input * register.channels;

            return line.block[first..][0..register.channels].*;
        },
        .rows => {
            const channels_input = @divExact(line.block.len, register.channels);
            var result: [register.channels]f32 = undefined;

            for (&result, 0..) |*weight, offset| {
                weight.* = line.block[offset * channels_input + line.channel_input];
            }

            return result;
        },
    }
}

fn pointwise_accumulate(
    comptime register: Register,
    sums: *[register.channels][register.chunks]@Vector(register.width, f32),
    weights: *const [register.channels]f32,
    values: *const [register.chunks]@Vector(register.width, f32),
) void {
    comptime assert(register.width == 1 or register.width == lanes);
    comptime assert(weights.len == register.channels);
    comptime assert(values.len == register.chunks);
    comptime assert(sums.len == register.channels);

    const Lane = @Vector(register.width, f32);

    inline for (sums, weights) |*sum, weight_value| {
        const weight: Lane = @splat(weight_value);

        inline for (sum, values) |*accumulator, value| {
            accumulator.* = @mulAdd(Lane, weight, value, accumulator.*);
        }
    }
}

fn pointwise_store(
    comptime register: Register,
    stream: *const Stream,
    cell: Cell,
    sums: *const [register.channels][register.chunks]@Vector(register.width, f32),
) void {
    comptime assert(register.width == 1 or register.width == lanes);

    assert(cell.channel_output + register.channels <= stream.output.shape.channels);
    assert(cell.column + register.width * register.chunks <= stream.output.shape.plane_size());

    const Lane = @Vector(register.width, f32);
    const activation = stream.layer.activation;

    for (sums, 0..) |sum, offset| {
        const channel: u32 = cell.channel_output + @as(u32, @intCast(offset));

        for (sum, 0..) |accumulator, chunk| {
            const first = cell.column + @as(u32, @intCast(chunk)) * register.width;
            var result = activate_lanes(register.width, activation, accumulator);

            if (stream.residual) |residual| {
                const extra: Lane = residual.plane(channel)[first..][0..register.width].*;

                result += extra;
            }

            stream.output.plane(channel)[first..][0..register.width].* = result;
        }
    }
}

pub fn dense_scratch_size(channels_input: u32, extent: Extent) u32 {
    assert(channels_input > 0);
    assert(extent.width > 0);

    return channels_input * (band_rows + 2) * (extent.width + 2) + lanes;
}

pub fn dense_stripe(
    segments: []const Segment,
    output: *const Tensor,
    layer: *const Layer,
    weights: *const Weights,
    scratch: *const Scratch,
    stripe: Stripe,
) void {
    assert(segments.len > 0);
    assert(output.shape.channels % block_channels == 0);
    assert(scratch.samples.len >= output.shape.width);
    assert(stripe.channels.first % block_channels == 0);
    assert(stripe.channels.count % block_channels == 0);
    assert(stripe.channels.end() <= output.shape.channels);
    assert(stripe.rows.end() <= output.shape.height);

    var channels_input: u32 = 0;

    for (segments) |*segment| {
        segment_check(segment, output);

        channels_input += segment.tensor.shape.channels;
    }

    const extent: Extent = .{ .height = output.shape.height, .width = output.shape.width };

    assert(layer.weights.len == output.shape.channels * channels_input * 9);
    assert(weights.values.len == layer.weights.len);
    assert(scratch.band.len >= dense_scratch_size(channels_input, extent));

    var row_first = stripe.rows.first;

    while (row_first < stripe.rows.end()) : (row_first += band_rows) {
        const band: Band = .{
            .channels_input = channels_input,
            .height = output.shape.height,
            .row_count = @min(band_rows, stripe.rows.end() - row_first),
            .row_first = row_first,
            .stride = output.shape.width + 2,
        };

        band_fill(segments, &band, scratch);

        const sweep: Sweep = .{
            .band = &band,
            .channels = stripe.channels,
            .layer = layer,
            .output = output,
            .scratch = scratch.band,
            .weights = weights.*,
        };

        switch (weights.layout) {
            inline else => |layout| dense_rows(layout, &sweep),
        }
    }
}

fn segment_check(segment: *const Segment, output: *const Tensor) void {
    assert(!segment.tensor.overlaps(output.data));

    if (!segment.upsampled) {
        assert(segment.tensor.same_plane(output.shape));

        return;
    }

    assert(segment.tensor.shape.height * 2 >= output.shape.height);
    assert(segment.tensor.shape.width * 2 >= output.shape.width);
    assert(segment.tensor.shape.height * 2 <= output.shape.height + 1);
    assert(segment.tensor.shape.width * 2 <= output.shape.width + 1);
}

pub fn samples_prepare(segments: []const Segment, output: *const Tensor, samples: []Sample) void {
    assert(segments.len > 0);
    assert(samples.len >= output.shape.width);

    var width_input: u32 = 0;

    for (segments) |*segment| {
        if (!segment.upsampled) continue;

        if (width_input == 0) width_input = segment.tensor.shape.width;

        assert(segment.tensor.shape.width == width_input);
    }

    if (width_input == 0) return;

    const axis: Axis = .{
        .extent_input = width_input,
        .extent_resized = width_input * 2,
        .scale = 2,
    };

    samples_fill(axis, samples[0..output.shape.width]);
}

const Band = struct {
    channels_input: u32,
    height: u32,
    row_count: u32,
    row_first: u32,
    stride: u32,

    fn plane_size(band: *const Band) u32 {
        assert(band.row_count > 0);
        assert(band.row_count <= band_rows);

        return (band.row_count + 2) * band.stride;
    }
};

fn band_fill(segments: []const Segment, band: *const Band, scratch: *const Scratch) void {
    assert(segments.len > 0);
    assert(scratch.band.len >= band.channels_input * band.plane_size() + lanes);

    const width = band.stride - 2;
    const samples = scratch.samples[0..width];
    const horizontal: Horizontal = .{ .doubled = doubling_end(samples), .samples = samples };
    var channel_scratch: u32 = 0;

    for (segments) |*segment| {
        for (0..segment.tensor.shape.channels) |channel| {
            const plane_first = channel_scratch * band.plane_size();
            const plane = scratch.band[plane_first..][0..band.plane_size()];
            const source = segment.tensor.plane(@intCast(channel));

            for (0..band.row_count + 2) |row_band| {
                const padded = plane[row_band * band.stride ..][0..band.stride];
                const row: Row = .{ .band = band, .row_band = @intCast(row_band) };

                row_fill(segment, source, padded, row, &horizontal);
            }

            channel_scratch += 1;
        }
    }

    assert(channel_scratch == band.channels_input);
}

const Row = struct {
    band: *const Band,
    row_band: u32,
};

const Horizontal = struct {
    doubled: u32,
    samples: []const Sample,
};

fn row_fill(
    segment: *const Segment,
    source: []const f32,
    padded: []f32,
    row: Row,
    horizontal: *const Horizontal,
) void {
    assert(source.len == segment.tensor.shape.plane_size());
    assert(padded.len == horizontal.samples.len + 2);
    assert(row.row_band < row.band.row_count + 2);

    const row_signed = @as(i64, row.band.row_first + row.row_band) - 1;

    if (row_signed < 0) return @memset(padded, 0);
    if (row_signed >= row.band.height) return @memset(padded, 0);

    const row_output: u32 = @intCast(row_signed);
    const width_input = segment.tensor.shape.width;
    const line = padded[1..][0..horizontal.samples.len];

    padded[0] = 0;
    padded[padded.len - 1] = 0;

    if (!segment.upsampled) {
        @memcpy(line, source[row_output * width_input ..][0..width_input]);

        return;
    }

    const height_input = segment.tensor.shape.height;

    const axis: Axis = .{
        .extent_input = height_input,
        .extent_resized = height_input * 2,
        .scale = 2,
    };

    const vertical = sample(axis, row_output);

    const rows: Rows = .{
        .lower = source[vertical.second * width_input ..][0..width_input],
        .upper = source[vertical.first * width_input ..][0..width_input],
        .vertical = vertical,
    };

    upsample_row(&rows, horizontal, line);
}

const Rows = struct {
    lower: []const f32,
    upper: []const f32,
    vertical: Sample,
};

fn upsample_row(rows: *const Rows, horizontal: *const Horizontal, line: []f32) void {
    assert(line.len == horizontal.samples.len);
    assert(horizontal.doubled <= line.len);

    const width_input: u32 = @intCast(rows.upper.len);
    var column: u32 = 0;

    while (column < line.len) {
        const span: DoubledSpan = .{ .doubled = horizontal.doubled, .width_input = width_input };

        if (doubled_at(span, column)) {
            line[column..][0..lanes].* = upsample_lanes(rows, @divFloor(column, 2) - 1);
            column += lanes;

            continue;
        }

        const entry = horizontal.samples[column];
        const top = interpolate(rows.upper, entry);
        const bottom = interpolate(rows.lower, entry);

        line[column] = top * rows.vertical.weight_first + bottom * rows.vertical.weight_second;
        column += 1;
    }
}

const DoubledSpan = struct {
    doubled: u32,
    width_input: u32,
};

fn doubled_at(span: DoubledSpan, column: u32) bool {
    assert(span.doubled <= 2 * span.width_input);
    assert(span.width_input > 0);

    if (column < 2) return false;
    if (column % 2 != 0) return false;
    if (column + lanes > span.doubled) return false;

    return @divFloor(column, 2) - 1 + lanes <= span.width_input;
}

fn upsample_lanes(rows: *const Rows, base: u32) [lanes]f32 {
    assert(base + lanes <= rows.upper.len);
    assert(rows.upper.len == rows.lower.len);

    const Lane = @Vector(lanes, f32);
    const first = comptime doubling_lanes(0);
    const second = comptime doubling_lanes(1);
    const near: Lane = .{ 0.25, 0.75, 0.25, 0.75, 0.25, 0.75, 0.25, 0.75 };
    const far: Lane = .{ 0.75, 0.25, 0.75, 0.25, 0.75, 0.25, 0.75, 0.25 };
    const upper: Lane = rows.upper[base..][0..lanes].*;
    const lower: Lane = rows.lower[base..][0..lanes].*;
    const upper_first = @shuffle(f32, upper, undefined, first);
    const upper_second = @shuffle(f32, upper, undefined, second);
    const lower_first = @shuffle(f32, lower, undefined, first);
    const lower_second = @shuffle(f32, lower, undefined, second);
    const top = upper_first * near + upper_second * far;
    const bottom = lower_first * near + lower_second * far;
    const weight_first: Lane = @splat(rows.vertical.weight_first);
    const weight_second: Lane = @splat(rows.vertical.weight_second);

    return top * weight_first + bottom * weight_second;
}

fn doubling_lanes(comptime shift: u32) @Vector(lanes, i32) {
    comptime assert(shift < 2);
    comptime assert(lanes % 2 == 0);

    var result: [lanes]i32 = undefined;

    for (&result, 0..) |*lane, index| {
        lane.* = @intCast(@divFloor(index + 1, 2) + shift);
    }

    return result;
}

pub fn doubling_end(samples: []const Sample) u32 {
    assert(samples.len > 0);
    assert(samples.len <= Tensor.dimension_max);

    var column: u32 = 1;

    while (column < samples.len) : (column += 1) {
        const entry = samples[column];
        const odd = column % 2 == 1;
        const first = @divFloor(column - 1, 2);
        const near: f32 = if (odd) 0.75 else 0.25;

        if (entry.first != first) break;
        if (entry.second != first + 1) break;
        if (entry.weight_first != near) break;
        if (entry.weight_second != 1 - near) break;
    }

    assert(column <= samples.len);

    return column;
}

const Sweep = struct {
    band: *const Band,
    channels: Span,
    layer: *const Layer,
    output: *const Tensor,
    scratch: []const f32,
    weights: Weights,
};

const Cell = struct {
    channel_output: u32,
    column: u32,
    row_band: u32,
};

fn dense_rows(comptime layout: Layout, sweep: *const Sweep) void {
    assert(sweep.scratch.len >= sweep.band.channels_input * sweep.band.plane_size());
    assert(sweep.band.row_first + sweep.band.row_count <= sweep.output.shape.height);
    assert(sweep.output.shape.width + 2 == sweep.band.stride);
    assert(sweep.channels.end() <= sweep.output.shape.channels);

    const width = sweep.output.shape.width;
    const step = tile_chunks * lanes;

    for (0..sweep.band.row_count) |row_band| {
        var cell: Cell = .{ .channel_output = 0, .column = 0, .row_band = @intCast(row_band) };

        if (width < lanes) {
            while (cell.column < width) : (cell.column += 1) {
                dense_columns(layout, tile_scalar, sweep, cell);
            }

            continue;
        }

        while (cell.column + step <= width) : (cell.column += step) {
            dense_columns(layout, tile_wide, sweep, cell);
        }

        while (cell.column + lanes <= width) : (cell.column += lanes) {
            dense_columns(layout, tile_single, sweep, cell);
        }

        if (cell.column < width) {
            cell.column = width - lanes;

            dense_columns(layout, tile_single, sweep, cell);
        }
    }
}

fn dense_columns(
    comptime layout: Layout,
    comptime tile: Tile,
    sweep: *const Sweep,
    position: Cell,
) void {
    comptime assert(tile.width == 1 or tile.width == lanes);

    assert(position.column + tile.width * tile.chunks <= sweep.output.shape.width);
    assert(position.row_band < sweep.band.row_count);

    const register: Register = .{
        .channels = block_channels,
        .chunks = tile.chunks,
        .layout = layout,
        .width = tile.width,
    };

    var cell = position;

    cell.channel_output = sweep.channels.first;

    while (cell.channel_output < sweep.channels.end()) : (cell.channel_output += block_channels) {
        dense_tile(register, sweep, cell);
    }
}

fn dense_tile(comptime register: Register, sweep: *const Sweep, cell: Cell) void {
    comptime assert(register.width == 1 or register.width == lanes);
    comptime assert(register.channels * register.chunks <= block_channels * tile_chunks);

    assert(cell.column + register.width * register.chunks <= sweep.output.shape.width);
    assert(cell.row_band < sweep.band.row_count);

    const Lane = @Vector(register.width, f32);
    const band = sweep.band;
    const filter_size = band.channels_input * 9;
    const size = register.channels * filter_size;
    const block = sweep.weights.values[cell.channel_output * filter_size ..][0..size];
    var sums: [register.channels][register.chunks]Lane = undefined;

    for (&sums, 0..) |*sum, offset| {
        const bias = if (sweep.layer.bias) |values| values[cell.channel_output + offset] else 0;

        sum.* = @splat(@splat(bias));
    }

    const plane_size = band.plane_size();
    const span = register.chunks * register.width + 2;

    for (0..band.channels_input) |channel| {
        for (0..3) |kernel_row| {
            const row = (cell.row_band + kernel_row) * band.stride + cell.column;
            const window = sweep.scratch[channel * plane_size + row ..][0..span];
            const tap_first = channel * 9 + kernel_row * 3;
            const weights = kernel_weights(register, &.{ .block = block, .tap_first = tap_first });

            dense_taps(register, &sums, &weights, window);
        }
    }

    const store: Store = .{
        .activation = sweep.layer.activation,
        .channel_output = cell.channel_output,
        .column = cell.column,
        .output = sweep.output,
        .row = band.row_first + cell.row_band,
    };

    tile_store(register, &store, &sums);
}

const KernelLine = struct {
    block: []const f32,
    tap_first: usize,
};

fn kernel_weights(comptime register: Register, line: *const KernelLine) [3 * register.channels]f32 {
    comptime assert(register.channels == block_channels);

    assert(line.tap_first % 3 == 0);
    assert(line.tap_first + 3 <= @divExact(line.block.len, register.channels));

    switch (register.layout) {
        .panels => {
            const first = line.tap_first * register.channels;

            return line.block[first..][0 .. 3 * register.channels].*;
        },
        .rows => {
            const filter_size = @divExact(line.block.len, register.channels);
            var result: [3 * register.channels]f32 = undefined;

            for (0..register.channels) |offset| {
                const taps = line.block[offset * filter_size + line.tap_first ..][0..3];

                for (taps, 0..) |tap, kernel_column| {
                    result[kernel_column * register.channels + offset] = tap;
                }
            }

            return result;
        },
    }
}

fn dense_taps(
    comptime register: Register,
    sums: *[register.channels][register.chunks]@Vector(register.width, f32),
    weights: *const [3 * register.channels]f32,
    window: *const [register.chunks * register.width + 2]f32,
) void {
    comptime assert(register.width == 1 or register.width == lanes);
    comptime assert(weights.len == 3 * register.channels);
    comptime assert(window.len == register.chunks * register.width + 2);
    comptime assert(sums.len == register.channels);

    const Lane = @Vector(register.width, f32);

    inline for (0..3) |kernel_column| {
        var values: [register.chunks]Lane = undefined;

        inline for (&values, 0..) |*value, chunk| {
            value.* = window[chunk * register.width + kernel_column ..][0..register.width].*;
        }

        inline for (sums, 0..) |*sum, offset| {
            const weight: Lane = @splat(weights[kernel_column * register.channels + offset]);

            inline for (sum, values) |*accumulator, value| {
                accumulator.* = @mulAdd(Lane, weight, value, accumulator.*);
            }
        }
    }
}

const Store = struct {
    activation: Activation,
    channel_output: u32,
    column: u32,
    output: *const Tensor,
    row: u32,
};

fn tile_store(
    comptime register: Register,
    store: *const Store,
    sums: *const [register.channels][register.chunks]@Vector(register.width, f32),
) void {
    comptime assert(register.width == 1 or register.width == lanes);

    assert(store.row < store.output.shape.height);
    assert(store.channel_output + register.channels <= store.output.shape.channels);

    const output = store.output;

    for (sums, 0..) |sum, offset| {
        const plane = output.plane(store.channel_output + @as(u32, @intCast(offset)));

        for (sum, 0..) |accumulator, chunk| {
            const column = store.column + @as(u32, @intCast(chunk)) * register.width;
            const first = store.row * output.shape.width + column;
            const result = activate_lanes(register.width, store.activation, accumulator);

            plane[first..][0..register.width].* = result;
        }
    }
}

pub fn excitation(tensor: *const Tensor, layers: Excitation, scratch: []f32) void {
    assert(layers.squeeze.weights.len % tensor.shape.channels == 0);
    assert(layers.expand.weights.len == layers.squeeze.weights.len);

    const channels = tensor.shape.channels;
    const reduced: u32 = @intCast(@divExact(layers.squeeze.weights.len, channels));

    assert(scratch.len >= channels + reduced);

    const pooled = scratch[0..channels];
    const hidden = scratch[channels..][0..reduced];

    average_global(tensor, pooled);
    dense_vector(layers.squeeze, pooled, hidden);
    dense_vector(layers.expand, hidden, pooled);
    channels_scale(tensor, pooled);
}

pub fn channels_scale(tensor: *const Tensor, scales: []const f32) void {
    assert(scales.len == tensor.shape.channels);
    assert(tensor.data.len == tensor.shape.size());

    channels_scale_span(tensor, scales, .{ .count = tensor.shape.channels, .first = 0 });
}

pub fn channels_scale_span(tensor: *const Tensor, scales: []const f32, channels: Span) void {
    assert(scales.len == tensor.shape.channels);
    assert(channels.end() <= tensor.shape.channels);

    for (scales[channels.first..channels.end()], channels.first..) |scale, channel| {
        for (tensor.plane(@intCast(channel))) |*value| {
            value.* *= scale;
        }
    }
}

pub fn average_global(tensor: *const Tensor, means: []f32) void {
    assert(means.len == tensor.shape.channels);
    assert(tensor.data.len == tensor.shape.size());

    average_channels(tensor, means, .{ .count = tensor.shape.channels, .first = 0 });
}

pub fn average_channels(tensor: *const Tensor, means: []f32, channels: Span) void {
    assert(means.len == tensor.shape.channels);
    assert(channels.end() <= tensor.shape.channels);

    const count: f32 = @floatFromInt(tensor.shape.plane_size());

    for (means[channels.first..channels.end()], channels.first..) |*mean, channel| {
        const sum: f32 = sum_of(tensor.plane(@intCast(channel)));

        mean.* = sum / count;
    }
}

fn sum_of(values: []const f32) f32 {
    assert(values.len > 0);
    assert(values.len <= @as(u64, Tensor.dimension_max) * Tensor.dimension_max);

    const Lane = @Vector(lanes, f32);
    const chunk_count = @divFloor(values.len, 2 * lanes);
    var first: Lane = @splat(0);
    var second: Lane = @splat(0);

    for (0..chunk_count) |chunk| {
        const left: Lane = values[chunk * 2 * lanes ..][0..lanes].*;
        const right: Lane = values[chunk * 2 * lanes + lanes ..][0..lanes].*;

        first += left;
        second += right;
    }

    var total = @reduce(.Add, first + second);

    for (values[chunk_count * 2 * lanes ..]) |value| {
        total += value;
    }

    assert(!std.math.isNan(total));

    return total;
}

pub fn dense_vector(layer: *const Layer, input: []const f32, output: []f32) void {
    assert(layer.weights.len == input.len * output.len);
    assert(input.len > 0);

    for (output, 0..) |*value, row| {
        const weights = layer.weights[row * input.len ..][0..input.len];
        const bias: f32 = if (layer.bias) |values| values[row] else 0;

        value.* = activate(layer.activation, bias + dot(&.{ .left = weights, .right = input }));
    }
}

pub fn average_pool(flow: Flow) void {
    assert(flow.output.shape.channels == flow.input.shape.channels);
    assert(flow.output.shape.height > 0);

    const stripe: Stripe = .{
        .channels = .{ .count = flow.output.shape.channels, .first = 0 },
        .rows = .{ .count = flow.output.shape.height, .first = 0 },
    };

    average_pool_stripe(flow, stripe);
}

pub fn average_pool_stripe(flow: Flow, stripe: Stripe) void {
    assert(flow.output.shape.channels == flow.input.shape.channels);
    assert(flow.output.shape.height == @divCeil(flow.input.shape.height, 2));
    assert(flow.output.shape.width == @divCeil(flow.input.shape.width, 2));
    assert(stripe.channels.end() <= flow.output.shape.channels);
    assert(stripe.rows.end() <= flow.output.shape.height);

    const output = flow.output;
    const width = output.shape.width;

    for (stripe.channels.first..stripe.channels.end()) |channel| {
        const source = flow.input.plane(@intCast(channel));
        const target = output.plane(@intCast(channel));

        for (stripe.rows.first..stripe.rows.end()) |row| {
            for (target[row * width ..][0..width], 0..) |*value, column| {
                const point: Point = .{ .column = @intCast(column), .row = @intCast(row) };

                value.* = pool_window(source, flow.input.shape, point);
            }
        }
    }
}

const Point = struct {
    column: u32,
    row: u32,
};

fn pool_window(source: []const f32, shape: Tensor.Shape, point: Point) f32 {
    assert(source.len == shape.plane_size());
    assert(point.row * 2 < shape.height);

    const row_end = @min(point.row * 2 + 2, shape.height);
    const column_end = @min(point.column * 2 + 2, shape.width);
    const count: f32 = @floatFromInt((row_end - point.row * 2) * (column_end - point.column * 2));
    var sum: f32 = 0;

    for (point.row * 2..row_end) |row| {
        const line = source[row * shape.width ..][0..shape.width];

        for (line[point.column * 2 .. column_end]) |value| {
            sum += value;
        }
    }

    const result: f32 = sum / count;

    assert(!std.math.isNan(result));

    return result;
}

pub fn channel_mean(input: *const Tensor, output: []f32) void {
    assert(input.shape.channels > 0);
    assert(output.len == input.shape.plane_size());

    const count: f32 = @floatFromInt(input.shape.channels);

    @memset(output, 0);

    for (0..input.shape.channels) |channel| {
        for (output, input.plane(@intCast(channel))) |*sum, value| {
            sum.* += value;
        }
    }

    for (output) |*sum| {
        sum.* /= count;
    }
}

pub const Kernel = struct {
    groups: u32,
    height: u32,
    padding: u32,
    stride: u32,
    width: u32,

    pub fn output_width(kernel: *const Kernel, width: u32) u32 {
        assert(kernel.stride > 0);
        assert(width + 2 * kernel.padding >= kernel.width);

        const span = width + 2 * kernel.padding - kernel.width;
        const result = @divFloor(span, kernel.stride) + 1;

        assert(result <= width + 2 * kernel.padding);

        return result;
    }

    pub fn transposed_width(kernel: *const Kernel, width: u32) u32 {
        assert(width > 0);
        assert((width - 1) * kernel.stride + kernel.width > 2 * kernel.padding);

        return (width - 1) * kernel.stride + kernel.width - 2 * kernel.padding;
    }

    pub fn transposed_height(kernel: *const Kernel, height: u32) u32 {
        assert(height > 0);
        assert(kernel.height > 0);

        if (kernel.height == 1) return height;

        assert((height - 1) * kernel.stride + kernel.height > 2 * kernel.padding);

        return (height - 1) * kernel.stride + kernel.height - 2 * kernel.padding;
    }

    pub fn stride_vertical(kernel: *const Kernel) u32 {
        assert(kernel.height > 0);
        assert(kernel.stride > 0);

        return if (kernel.height == 1) 1 else kernel.stride;
    }

    pub fn padding_vertical(kernel: *const Kernel) u32 {
        assert(kernel.height > 0);
        assert(kernel.stride > 0);

        return if (kernel.height == 1) 0 else kernel.padding;
    }
};

pub const Recurrence = struct {
    hidden: []f32,
    input: []const f32,
    scratch: []f32,
};

pub const Grouped = struct {
    groups: u32,
    input: []const f32,
    output: []f32,
    residual: ?[]const f32,
};

const Affine = struct {
    bias: []const f32,
    output: []f32,
    vector: []const f32,
    weights: []const f32,
};

const Operands = struct {
    left: []const f32,
    right: []const f32,
};

const Scaled = struct {
    scale: f32,
    source: []const f32,
};

const Gather = struct {
    channel_output: u32,
    column: u32,
    per_group_input: u32,
    per_group_output: u32,
    row: u32,
};

pub fn convolution_causal(
    flow: Flow,
    layer: *const Layer,
    kernel: *const Kernel,
    residual: ?*const Tensor,
) void {
    if (residual) |tensor| assert(tensor.shape.size() == flow.output.shape.size());

    assert(!flow.input.overlaps(flow.output.data));
    assert(flow.input.shape.channels % kernel.groups == 0);
    assert(flow.output.shape.channels % kernel.groups == 0);
    assert(flow.output.shape.height + kernel.height == flow.input.shape.height + 1);
    assert(flow.output.shape.width == kernel.output_width(flow.input.shape.width));

    const output = flow.output;
    const per_group_input = @divExact(flow.input.shape.channels, kernel.groups);
    const per_group_output = @divExact(output.shape.channels, kernel.groups);
    const kernel_area = kernel.height * kernel.width;
    const filter_size = per_group_input * kernel_area;

    assert(layer.weights.len == output.shape.channels * filter_size);

    for (0..output.shape.channels) |channel_index| {
        const channel: u32 = @intCast(channel_index);
        const plane = output.plane(channel);
        const filter = layer.weights[channel * filter_size ..][0..filter_size];
        const channel_first = @divFloor(channel, per_group_output) * per_group_input;

        @memset(plane, if (layer.bias) |values| values[channel] else 0);

        for (filter, 0..) |weight, tap_index| {
            const within = tap_index % kernel_area;

            const tap: Tap = .{
                .channel = channel_first + @as(u32, @intCast(@divFloor(tap_index, kernel_area))),
                .column = @intCast(within % kernel.width),
                .row = @intCast(@divFloor(within, kernel.width)),
                .weight = weight,
            };

            tap_accumulate(flow, kernel, tap, plane);
        }

        for (plane, 0..) |*value, index| {
            const extra = if (residual) |tensor| tensor.plane(channel)[index] else 0;

            value.* = activate(layer.activation, value.*) + extra;
        }
    }
}

const Tap = struct {
    channel: u32,
    column: u32,
    row: u32,
    weight: f32,
};

const Columns = struct {
    end: u32,
    first: u32,
};

const Widths = struct {
    input: u32,
    output: u32,
};

fn columns_valid(kernel: *const Kernel, column: u32, widths: Widths) Columns {
    assert(column < kernel.width);
    assert(widths.input > 0);

    const reach = widths.input + kernel.padding;
    if (reach <= column) return .{ .end = 0, .first = 0 };

    const lead = if (column >= kernel.padding) 0 else kernel.padding - column;
    const first = @divFloor(lead + kernel.stride - 1, kernel.stride);
    const end = @min(@divFloor(reach - column - 1, kernel.stride) + 1, widths.output);

    assert(first * kernel.stride + column >= kernel.padding);

    return .{ .end = end, .first = @min(first, end) };
}

fn tap_accumulate(flow: Flow, kernel: *const Kernel, tap: Tap, plane: []f32) void {
    assert(tap.channel < flow.input.shape.channels);
    assert(plane.len == flow.output.shape.plane_size());
    assert(kernel.stride > 0);

    const width_input = flow.input.shape.width;
    const width = flow.output.shape.width;
    const source = flow.input.plane(tap.channel);
    const widths: Widths = .{ .input = width_input, .output = width };
    const columns = columns_valid(kernel, tap.column, widths);
    const count = columns.end - columns.first;

    if (count == 0) return;

    for (0..flow.output.shape.height) |row| {
        const line = source[(row + tap.row) * width_input ..][0..width_input];
        const target = plane[row * width ..][columns.first..columns.end];
        const start = columns.first * kernel.stride + tap.column - kernel.padding;

        if (kernel.stride == 1) {
            accumulate(target, &.{ .scale = tap.weight, .source = line[start..][0..count] });
        } else {
            for (target, 0..) |*value, offset| {
                value.* += tap.weight * line[start + offset * kernel.stride];
            }
        }
    }
}

pub fn convolution_transposed(flow: Flow, layer: *const Layer, kernel: *const Kernel) void {
    assert(!flow.input.overlaps(flow.output.data));
    assert(flow.input.shape.channels % kernel.groups == 0);
    assert(flow.output.shape.channels % kernel.groups == 0);

    const output = flow.output;
    const width_least = kernel.transposed_width(flow.input.shape.width);
    const height_least = kernel.transposed_height(flow.input.shape.height);
    const per_group_output = @divExact(output.shape.channels, kernel.groups);

    assert(output.shape.width >= width_least);
    assert(output.shape.width < width_least + kernel.stride);
    assert(output.shape.height >= height_least);
    assert(output.shape.height < height_least + kernel.stride_vertical());

    const taps = kernel.height * kernel.width;

    assert(layer.weights.len == flow.input.shape.channels * per_group_output * taps);

    const per_group_input = @divExact(flow.input.shape.channels, kernel.groups);

    for (0..output.shape.channels) |channel_index| {
        const channel: u32 = @intCast(channel_index);
        const bias = if (layer.bias) |values| values[channel] else 0;

        for (output.plane(channel), 0..) |*value, index| {
            const gather: Gather = .{
                .channel_output = channel,
                .column = @intCast(index % output.shape.width),
                .per_group_input = per_group_input,
                .per_group_output = per_group_output,
                .row = @intCast(@divFloor(index, output.shape.width)),
            };

            const sum = transposed_point(flow.input, layer.weights, kernel, &gather);

            value.* = activate(layer.activation, bias + sum);
        }
    }
}

pub const TapReach = struct {
    extent: u32,
    kernel: u32,
    offset: u32,
    stride: u32,
};

pub const TapSpan = struct {
    count: u32,
    first: u32,
    input: u32,

    pub const empty: TapSpan = .{ .count = 0, .first = 0, .input = 0 };
};

pub fn transposed_taps(reach: TapReach) TapSpan {
    assert(reach.stride > 0);
    assert(reach.kernel > 0);
    assert(reach.extent > 0);

    const first = reach.offset % reach.stride;

    if (first >= reach.kernel) return .empty;

    const input = @divExact(reach.offset - first, reach.stride);
    const span = @divFloor(reach.kernel - first - 1, reach.stride) + 1;
    const limit = @min(span, input + 1);
    const skip = if (input >= reach.extent) input - (reach.extent - 1) else 0;

    if (skip >= limit) return .empty;

    const result: TapSpan = .{
        .count = limit - skip,
        .first = first + skip * reach.stride,
        .input = input - skip,
    };

    assert(result.first + (result.count - 1) * reach.stride < reach.kernel);
    assert(result.input < reach.extent);
    assert(result.input + 1 >= result.count);

    return result;
}

fn transposed_point(
    input: *const Tensor,
    weights: []const f32,
    kernel: *const Kernel,
    gather: *const Gather,
) f32 {
    assert(gather.per_group_input * kernel.groups == input.shape.channels);
    assert(weights.len == input.shape.channels * gather.per_group_output * kernel.height *
        kernel.width);

    const width = input.shape.width;
    const taps = kernel.height * kernel.width;
    const group = @divFloor(gather.channel_output, gather.per_group_output);
    const local = gather.channel_output % gather.per_group_output;

    const rows = transposed_taps(.{
        .extent = input.shape.height,
        .kernel = kernel.height,
        .offset = gather.row + kernel.padding_vertical(),
        .stride = kernel.stride_vertical(),
    });

    const columns = transposed_taps(.{
        .extent = width,
        .kernel = kernel.width,
        .offset = gather.column + kernel.padding,
        .stride = kernel.stride,
    });

    var sum: f32 = 0;

    for (0..gather.per_group_input) |offset| {
        const channel_input = group * gather.per_group_input + @as(u32, @intCast(offset));
        const plane = input.plane(channel_input);
        const tap_first = (channel_input * gather.per_group_output + local) * taps;

        for (0..rows.count) |row_step| {
            const step: u32 = @intCast(row_step);
            const row = rows.input - step;
            const tap_row = rows.first + step * kernel.stride_vertical();
            const line = plane[row * width ..][0..width];
            const filter = weights[tap_first + tap_row * kernel.width ..][0..kernel.width];

            for (0..columns.count) |column_step| {
                const shift: u32 = @intCast(column_step);
                const tap = filter[columns.first + shift * kernel.stride];

                sum += tap * line[columns.input - shift];
            }
        }
    }

    assert(!std.math.isNan(sum));

    return sum;
}

pub const Snake = struct {
    alpha: []const f32,
    inverse: []const f32,
};

pub const Unfolding = struct {
    dilation: u32,
    kernel: u32,
    origin: i32,
    snake: ?Snake,
    stride: u32,
};

pub const Snaking = struct {
    alpha: f32,
    inverse: f32,
};

pub fn unfold(flow: Flow, unfolding: *const Unfolding) void {
    assert(flow.input.shape.height == 1);
    assert(flow.output.shape.height == 1);
    assert(flow.output.shape.channels == flow.input.shape.channels * unfolding.kernel);
    assert(!flow.input.overlaps(flow.output.data));
    assert(unfolding.stride > 0);
    assert(unfolding.dilation > 0);

    if (unfolding.snake) |snake| assert(snake.alpha.len == flow.input.shape.channels);
    if (unfolding.snake) |snake| assert(snake.inverse.len == flow.input.shape.channels);

    for (0..flow.input.shape.channels) |channel_index| {
        const channel: u32 = @intCast(channel_index);
        const source = flow.input.plane(channel);

        const snaking: ?Snaking = if (unfolding.snake) |snake| .{
            .alpha = snake.alpha[channel],
            .inverse = snake.inverse[channel],
        } else null;

        for (0..unfolding.kernel) |tap_index| {
            const tap: u32 = @intCast(tap_index);
            const target = flow.output.plane(channel * unfolding.kernel + tap);
            const shift = @as(i64, tap) * unfolding.dilation + unfolding.origin;

            for (target, 0..) |*value, column| {
                const position = @as(i64, @intCast(column)) * unfolding.stride + shift;

                value.* = unfold_sample(source, position, snaking);
            }
        }
    }
}

fn unfold_sample(source: []const f32, position: i64, snaking: ?Snaking) f32 {
    assert(source.len > 0);
    assert(source.len <= std.math.maxInt(u32));
    assert(position > std.math.minInt(i32));

    if (snaking) |coefficients| assert(coefficients.inverse != 0);

    if (position < 0) return 0;
    if (position >= source.len) return 0;

    const value = source[@intCast(position)];

    assert(!std.math.isNan(value));

    const coefficients = snaking orelse return value;
    const result = snake_apply(value, coefficients);

    assert(!std.math.isNan(result));

    return result;
}

pub fn snake_apply(value: f32, snaking: Snaking) f32 {
    assert(!std.math.isNan(value));
    assert(snaking.inverse != 0);

    const sine = @sin(snaking.alpha * value);
    const result = @mulAdd(f32, snaking.inverse, sine * sine, value);

    assert((result - value) * snaking.inverse >= 0);

    return result;
}

pub const Search = struct {
    bias: ?[]const f32,
    pool: u32,
    scores: []const f32,
    table: []const f32,
};

pub fn codebook(flow: Flow, search: *const Search, scratch: []f32) void {
    assert(flow.input.shape.height == 1);
    assert(flow.output.shape.height == 1);
    assert(search.pool > 0);
    assert(flow.input.shape.width == flow.output.shape.width * search.pool);
    assert(search.scores.len % flow.input.shape.channels == 0);

    const depth = flow.input.shape.channels;
    const width = flow.output.shape.channels;
    const entries: u32 = @intCast(@divExact(search.scores.len, depth));

    assert(search.table.len == entries * width);
    assert(scratch.len >= entries + depth);

    if (search.bias) |bias| assert(bias.len == entries);

    const scores = scratch[0..entries];
    const means = scratch[entries..][0..depth];

    for (0..flow.output.shape.width) |column_index| {
        const column: u32 = @intCast(column_index);

        codebook_means(flow.input, .{ .column = column, .pool = search.pool }, means);

        if (search.bias) |bias| @memcpy(scores, bias) else @memset(scores, 0);

        for (means, 0..) |mean, channel| {
            const row = search.scores[channel * entries ..][0..entries];

            for (scores, row) |*score, weight| score.* = @mulAdd(f32, mean, weight, score.*);
        }

        const winner: u32 = @intCast(std.mem.findMax(f32, scores));
        const entry = search.table[winner * width ..][0..width];

        for (entry, 0..) |value, channel| flow.output.plane(@intCast(channel))[column] = value;
    }
}

const Pooled = struct {
    column: u32,
    pool: u32,
};

fn codebook_means(input: *const Tensor, pooled: Pooled, means: []f32) void {
    assert(means.len == input.shape.channels);
    assert((pooled.column + 1) * pooled.pool <= input.shape.width);

    const count: f32 = @floatFromInt(pooled.pool);

    for (means, 0..) |*mean, channel| {
        const plane = input.plane(@intCast(channel));
        const window = plane[pooled.column * pooled.pool ..][0..pooled.pool];
        var sum: f32 = 0;

        for (window) |value| sum += value;

        mean.* = sum / count;
    }
}

pub const Rotation = struct {
    cosines: []const f32,
    positions: u32,
    sines: []const f32,
};

pub fn rotate(tensor: *const Tensor, rotation: *const Rotation) void {
    assert(tensor.shape.height == 1);
    assert(tensor.shape.channels % 2 == 0);
    assert(tensor.shape.width <= rotation.positions);

    const pairs = @divExact(tensor.shape.channels, 2);
    const columns = tensor.shape.width;

    assert(rotation.cosines.len == pairs * rotation.positions);
    assert(rotation.sines.len == pairs * rotation.positions);

    for (0..pairs) |pair_index| {
        const pair: u32 = @intCast(pair_index);
        const first = tensor.plane(2 * pair);
        const second = tensor.plane(2 * pair + 1);
        const cosines = rotation.cosines[pair * rotation.positions ..][0..columns];
        const sines = rotation.sines[pair * rotation.positions ..][0..columns];

        for (first, second, cosines, sines) |*real, *imaginary, cosine, sine| {
            const along = real.*;
            const across = imaginary.*;

            real.* = along * cosine - across * sine;
            imaginary.* = across * cosine + along * sine;
        }
    }
}

pub fn gru(layer: *const Layer, recurrence: *const Recurrence) void {
    assert(layer.bias != null);
    assert(recurrence.scratch.len >= 6 * recurrence.hidden.len);

    const size = recurrence.hidden.len;
    const bias = layer.bias.?;
    const input_count = 3 * size * recurrence.input.len;

    assert(bias.len == 6 * size);
    assert(layer.weights.len == input_count + 3 * size * size);

    const gates_input = recurrence.scratch[0 .. 3 * size];
    const gates_hidden = recurrence.scratch[3 * size ..][0 .. 3 * size];

    affine(&.{
        .bias = bias[0 .. 3 * size],
        .output = gates_input,
        .vector = recurrence.input,
        .weights = layer.weights[0..input_count],
    });

    affine(&.{
        .bias = bias[3 * size ..],
        .output = gates_hidden,
        .vector = recurrence.hidden,
        .weights = layer.weights[input_count..],
    });

    for (recurrence.hidden, 0..) |*state, index| {
        const update = activate(.sigmoid, gates_input[index] + gates_hidden[index]);
        const reset = activate(.sigmoid, gates_input[size + index] + gates_hidden[size + index]);
        const proposal = gates_input[2 * size + index] + reset * gates_hidden[2 * size + index];
        const candidate = activate(.tanh, proposal);

        state.* = (1 - update) * candidate + update * state.*;
    }
}

fn affine(transform: *const Affine) void {
    assert(transform.bias.len == transform.output.len);
    assert(transform.weights.len == transform.output.len * transform.vector.len);

    const columns = transform.vector.len;

    for (transform.output, transform.bias, 0..) |*value, offset, row| {
        const line = transform.weights[row * columns ..][0..columns];

        value.* = offset + dot(&.{ .left = line, .right = transform.vector });
    }
}

fn dot(operands: *const Operands) f32 {
    assert(operands.left.len == operands.right.len);
    assert(operands.left.len > 0);

    const Lane = @Vector(lanes, f32);
    const chunk_count = @divFloor(operands.left.len, 2 * lanes);
    var first: Lane = @splat(0);
    var second: Lane = @splat(0);

    for (0..chunk_count) |chunk| {
        const left = operands.left[chunk * 2 * lanes ..][0 .. 2 * lanes];
        const right = operands.right[chunk * 2 * lanes ..][0 .. 2 * lanes];
        const left_first: Lane = left[0..lanes].*;
        const left_second: Lane = left[lanes..].*;
        const right_first: Lane = right[0..lanes].*;
        const right_second: Lane = right[lanes..].*;

        first = @mulAdd(Lane, left_first, right_first, first);
        second = @mulAdd(Lane, left_second, right_second, second);
    }

    var total = @reduce(.Add, first + second);

    for (chunk_count * 2 * lanes..operands.left.len) |index| {
        total += operands.left[index] * operands.right[index];
    }

    assert(!std.math.isNan(total));

    return total;
}

fn accumulate(target: []f32, scaled: *const Scaled) void {
    assert(target.len == scaled.source.len);
    assert(!std.math.isNan(scaled.scale));

    const Lane = @Vector(lanes, f32);
    const chunk_count = @divFloor(target.len, lanes);
    const factor: Lane = @splat(scaled.scale);

    for (0..chunk_count) |chunk| {
        const values: Lane = scaled.source[chunk * lanes ..][0..lanes].*;
        const sums: Lane = target[chunk * lanes ..][0..lanes].*;

        target[chunk * lanes ..][0..lanes].* = @mulAdd(Lane, factor, values, sums);
    }

    for (chunk_count * lanes..target.len) |index| {
        target[index] += scaled.scale * scaled.source[index];
    }
}

pub fn linear_grouped(layer: *const Layer, grouped: *const Grouped) void {
    if (grouped.residual) |values| assert(values.len == grouped.output.len);
    if (layer.bias) |values| assert(values.len == grouped.output.len);

    assert(grouped.groups > 0);
    assert(grouped.input.len % grouped.groups == 0);
    assert(grouped.output.len % grouped.groups == 0);

    const input_size = @divExact(grouped.input.len, grouped.groups);
    const output_size = @divExact(grouped.output.len, grouped.groups);

    assert(layer.weights.len == grouped.groups * input_size * output_size);

    for (0..grouped.groups) |group| {
        const target = grouped.output[group * output_size ..][0..output_size];
        const source = grouped.input[group * input_size ..][0..input_size];

        if (layer.bias) |values| {
            @memcpy(target, values[group * output_size ..][0..output_size]);
        } else {
            @memset(target, 0);
        }

        for (source, 0..) |value, offset| {
            const row_first = (group * input_size + offset) * output_size;
            const row = layer.weights[row_first..][0..output_size];

            accumulate(target, &.{ .scale = value, .source = row });
        }
    }

    for (grouped.output, 0..) |*value, index| {
        const extra = if (grouped.residual) |values| values[index] else 0;

        value.* = activate(layer.activation, value.*) + extra;
    }
}

pub fn history_push(history: *const Tensor, frame: []const f32) void {
    assert(frame.len == history.shape.channels * history.shape.width);
    assert(!history.overlaps(frame));

    const width = history.shape.width;
    const kept = (history.shape.height - 1) * width;

    for (0..history.shape.channels) |channel_index| {
        const channel: u32 = @intCast(channel_index);
        const plane = history.plane(channel);

        std.mem.copyForwards(f32, plane[0..kept], plane[width..]);
        @memcpy(plane[kept..], frame[channel * width ..][0..width]);
    }
}

pub fn transpose(input: *const Tensor, output: []f32) void {
    assert(output.len == input.data.len);
    assert(!input.overlaps(output));

    const rows = input.shape.channels;

    for (0..rows) |row| {
        const line = input.plane(@intCast(row));

        for (line, 0..) |value, column| {
            output[column * rows + row] = value;
        }
    }
}

pub const Normalization = struct {
    beta: ?[]const f32,
    epsilon: f32,
    gamma: []const f32,
};

pub fn layer_norm(input: *const Tensor, output: []f32, normalization: *const Normalization) void {
    if (normalization.beta) |beta| assert(beta.len == normalization.gamma.len);

    assert(output.len == input.data.len);
    assert(!input.overlaps(output));
    assert(normalization.gamma.len == input.shape.plane_size());
    assert(normalization.epsilon > 0);

    const size = input.shape.plane_size();
    const count: f32 = @floatFromInt(size);

    for (0..input.shape.channels) |channel| {
        const values = input.plane(@intCast(channel));
        const targets = output[channel * size ..][0..size];
        var sum: f32 = 0;
        var squares: f32 = 0;

        for (values) |value| {
            sum += value;
        }

        const mean: f32 = sum / count;

        for (values) |value| {
            const centered = value - mean;

            squares += centered * centered;
        }

        const variance: f32 = squares / count;
        const scale: f32 = 1.0 / @sqrt(variance + normalization.epsilon);

        for (targets, values, normalization.gamma, 0..) |*target, value, gamma, index| {
            const shift = if (normalization.beta) |beta| beta[index] else 0;

            target.* = (value - mean) * scale * gamma + shift;
        }
    }
}

pub fn layer_norm_channels(
    input: *const Tensor,
    output: []f32,
    normalization: *const Normalization,
) void {
    if (normalization.beta) |beta| assert(beta.len == normalization.gamma.len);

    assert(output.len == input.data.len);
    assert(!input.overlaps(output));
    assert(normalization.gamma.len == input.shape.channels);
    assert(normalization.epsilon > 0);

    const size = input.shape.plane_size();
    const count: f32 = @floatFromInt(input.shape.channels);

    for (0..size) |pixel| {
        var sum: f32 = 0;
        var squares: f32 = 0;

        for (0..input.shape.channels) |channel| {
            sum += input.data[channel * size + pixel];
        }

        const mean: f32 = sum / count;

        for (0..input.shape.channels) |channel| {
            const centered = input.data[channel * size + pixel] - mean;

            squares += centered * centered;
        }

        const variance: f32 = squares / count;
        const scale: f32 = 1.0 / @sqrt(variance + normalization.epsilon);

        for (normalization.gamma, 0..) |gamma, channel| {
            const index = channel * size + pixel;
            const shift = if (normalization.beta) |beta| beta[channel] else 0;

            output[index] = (input.data[index] - mean) * scale * gamma + shift;
        }
    }
}

pub const Heads = struct {
    causal: bool,
    count: u32,
    scale: f32,
};

pub const Sequence = struct {
    cache_keys: ?*const Tensor,
    cache_values: ?*const Tensor,
    keys: *const Tensor,
    output: *const Tensor,
    queries: *const Tensor,
    values: *const Tensor,

    pub fn cached(sequence: *const Sequence) u32 {
        assert(sequence.keys.shape.plane_size() > 0);
        assert((sequence.cache_keys == null) == (sequence.cache_values == null));

        const cache = sequence.cache_keys orelse return 0;

        return cache.shape.plane_size();
    }

    pub fn length(sequence: *const Sequence) u32 {
        assert(sequence.keys.shape.plane_size() > 0);
        assert(sequence.values.shape.plane_size() == sequence.keys.shape.plane_size());

        return sequence.cached() + sequence.keys.shape.plane_size();
    }
};

pub fn attention(sequence: *const Sequence, heads: Heads, scores: []f32) void {
    assert(heads.count > 0);
    assert(heads.scale > 0);
    assert(scores.len >= sequence.length());
    assert(sequence.queries.shape.channels == sequence.keys.shape.channels);
    assert(sequence.output.shape.channels == sequence.values.shape.channels);
    assert(sequence.queries.shape.channels % heads.count == 0);
    assert(sequence.values.shape.channels % heads.count == 0);
    assert(sequence.output.shape.plane_size() == sequence.queries.shape.plane_size());
    assert(!sequence.output.overlaps(sequence.queries.data));
    assert(!sequence.output.overlaps(sequence.keys.data));
    assert(!sequence.output.overlaps(sequence.values.data));

    const queries = sequence.queries.shape.plane_size();

    if (heads.causal) assert(sequence.keys.shape.plane_size() >= queries);

    for (0..heads.count) |head| {
        for (0..queries) |query| {
            const visible = attention_visible(.{
                .causal = heads.causal,
                .length = sequence.length(),
                .queries = queries,
                .query = @intCast(query),
            });

            const lookup: Lookup = .{ .head = @intCast(head), .query = @intCast(query) };

            attention_scores(sequence, heads, lookup, scores[0..visible]);
            softmax_line(scores[0..visible]);
            attention_gather(sequence, heads, lookup, scores[0..visible]);
        }
    }
}

pub const Visibility = struct {
    causal: bool,
    length: u32,
    queries: u32,
    query: u32,
};

pub fn attention_visible(visibility: Visibility) u32 {
    assert(visibility.query < visibility.queries);
    assert(visibility.length > 0);

    if (!visibility.causal) return visibility.length;

    assert(visibility.length >= visibility.queries);

    const offset = visibility.length - visibility.queries;
    const result = offset + visibility.query + 1;

    assert(result <= visibility.length);

    return result;
}

const Lookup = struct {
    head: u32,
    query: u32,
};

fn attention_scores(sequence: *const Sequence, heads: Heads, lookup: Lookup, scores: []f32) void {
    assert(scores.len > 0);
    assert(scores.len <= sequence.length());
    assert(lookup.head < heads.count);
    assert(lookup.query < sequence.queries.shape.plane_size());

    const depth = @divExact(sequence.queries.shape.channels, heads.count);
    const queries = sequence.queries.shape.plane_size();
    const cached = sequence.cached();

    @memset(scores, 0);

    for (0..depth) |offset| {
        const channel: u32 = @intCast(lookup.head * depth + offset);
        const query = sequence.queries.data[channel * queries + lookup.query] * heads.scale;

        if (sequence.cache_keys) |cache| {
            const count = @min(cached, scores.len);

            accumulate(scores[0..count], &.{
                .scale = query,
                .source = cache.plane(channel)[0..count],
            });
        }

        if (scores.len > cached) {
            const count = scores.len - cached;

            accumulate(scores[cached..], &.{
                .scale = query,
                .source = sequence.keys.plane(channel)[0..count],
            });
        }
    }
}

fn attention_gather(
    sequence: *const Sequence,
    heads: Heads,
    lookup: Lookup,
    weights: []const f32,
) void {
    assert(weights.len > 0);
    assert(weights.len <= sequence.length());
    assert(lookup.head < heads.count);
    assert(lookup.query < sequence.output.shape.plane_size());

    const depth = @divExact(sequence.values.shape.channels, heads.count);
    const queries = sequence.output.shape.plane_size();
    const cached = sequence.cached();

    for (0..depth) |offset| {
        const channel: u32 = @intCast(lookup.head * depth + offset);
        var total: f32 = 0;

        if (sequence.cache_values) |cache| {
            const count = @min(cached, weights.len);

            if (count > 0) {
                const right = cache.plane(channel)[0..count];

                total += dot(&.{ .left = weights[0..count], .right = right });
            }
        }

        if (weights.len > cached) {
            const count = weights.len - cached;
            const right = sequence.values.plane(channel)[0..count];

            total += dot(&.{ .left = weights[cached..], .right = right });
        }

        sequence.output.data[channel * queries + lookup.query] = total;
    }
}

pub fn softmax_line(values: []f32) void {
    assert(values.len > 0);
    assert(!std.math.isNan(values[0]));

    var largest = values[0];

    for (values) |value| {
        largest = @max(largest, value);
    }

    var sum: f32 = 0;

    for (values) |*value| {
        value.* = @as([1]f32, exponential(1, @splat(value.* - largest)))[0];
        sum += value.*;
    }

    assert(sum >= 1);

    const inverse = 1 / sum;

    for (values) |*value| {
        value.* *= inverse;
    }
}

pub const Rolling = struct {
    cache: *const Tensor,
    fresh: *const Tensor,
};

pub fn attention_cache(rolling: Rolling) void {
    assert(rolling.cache.shape.channels == rolling.fresh.shape.channels);
    assert(!rolling.cache.overlaps(rolling.fresh.data));

    const size = rolling.cache.shape.plane_size();
    const count = rolling.fresh.shape.plane_size();

    for (0..rolling.cache.shape.channels) |channel_index| {
        const channel: u32 = @intCast(channel_index);
        const target = rolling.cache.plane(channel);
        const source = rolling.fresh.plane(channel);

        if (count < size) {
            std.mem.copyForwards(f32, target[0 .. size - count], target[count..]);
            @memcpy(target[size - count ..], source);
        } else {
            @memcpy(target, source[count - size ..]);
        }
    }
}

pub const depth_gap_min: f32 = 0.05;
pub const depth_near_high: f32 = 0.6;
pub const depth_near_low: f32 = 0.3;

pub const Disparity = struct {
    background: f32,
    person: f32,

    pub fn gap(disparity: Disparity) f32 {
        assert(!std.math.isNan(disparity.person));
        assert(!std.math.isNan(disparity.background));

        return disparity.person - disparity.background;
    }

    pub fn foreground(disparity: Disparity, value: f32) f32 {
        assert(!std.math.isNan(value));
        assert(!std.math.isNan(disparity.person));

        const gap_value: f32 = disparity.gap();

        if (gap_value < depth_gap_min) return 0;

        const ahead: f32 = value - disparity.person;
        const nearness: f32 = ahead / gap_value;
        const span: f32 = depth_near_high - depth_near_low;
        const offset: f32 = nearness - depth_near_low;
        const position: f32 = offset / span;
        const ramp = std.math.clamp(position, 0, 1);
        const result = ramp * ramp * (3 - 2 * ramp);

        assert(result >= 0);
        assert(result <= 1);

        return result;
    }

    pub fn far(disparity: Disparity, value: f32) f32 {
        assert(!std.math.isNan(value));
        assert(!std.math.isNan(disparity.person));

        const gap_value: f32 = disparity.gap();

        if (gap_value < depth_gap_min) return 1;

        const distance: f32 = disparity.person - value;
        const behind: f32 = distance / gap_value;
        const result = std.math.clamp(behind, 0, 1);

        assert(result >= 0);
        assert(result <= 1);

        return result;
    }
};

pub const Sums = struct {
    alpha: f64,
    count: f64,
    depth: f64,
    weighted: f64,

    pub fn disparity(sums: *const Sums) Disparity {
        assert(sums.count > 0);
        assert(sums.alpha >= 0);

        const person_weight: f64 = @max(sums.alpha, 1e-6);
        const background_weight: f64 = @max(sums.count - sums.alpha, 1e-6);
        const background_sum: f64 = sums.depth - sums.weighted;
        const weighted: f64 = sums.weighted;
        const person: f64 = weighted / person_weight;
        const background: f64 = background_sum / background_weight;

        return .{ .background = @floatCast(background), .person = @floatCast(person) };
    }
};

pub const Matte = struct {
    alpha: []const f32,
    depth: []const f32,
};

pub fn depth_sums(matte: *const Matte) Sums {
    assert(matte.alpha.len == matte.depth.len);
    assert(matte.alpha.len > 0);

    var sums: Sums = .{
        .alpha = 0,
        .count = @floatFromInt(matte.alpha.len),
        .depth = 0,
        .weighted = 0,
    };

    for (matte.alpha, matte.depth) |weight, value| {
        const clamped = std.math.clamp(weight, 0, 1);

        sums.alpha += clamped;
        sums.depth += value;
        sums.weighted += clamped * value;
    }

    return sums;
}

pub const Grid = struct {
    height: u32,
    width: u32,
};

pub const Lookup2 = struct {
    column: u32,
    row: u32,
    source: Grid,
    target: Grid,
};

pub fn grid_sample(plane: []const f32, lookup: *const Lookup2) f32 {
    assert(plane.len == lookup.source.height * lookup.source.width);
    assert(lookup.row < lookup.target.height);
    assert(lookup.column < lookup.target.width);

    const rows: Corners = .{
        .extent_input = lookup.source.height,
        .extent_resized = lookup.target.height,
    };

    const columns: Corners = .{
        .extent_input = lookup.source.width,
        .extent_resized = lookup.target.width,
    };

    const vertical = sample_corners(rows, lookup.row);
    const horizontal = sample_corners(columns, lookup.column);
    const width = lookup.source.width;
    const top = interpolate(plane[vertical.first * width ..][0..width], horizontal);
    const bottom = interpolate(plane[vertical.second * width ..][0..width], horizontal);
    const result = top * vertical.weight_first + bottom * vertical.weight_second;

    assert(!std.math.isNan(result));

    return result;
}

pub const Patching = struct {
    height: u32,
    patch: u32,
    width: u32,

    pub fn cell_of(patching: Patching, pixel: u32) u32 {
        assert(pixel < patching.height * patching.width);
        assert(patching.patch > 0);

        const row = @divFloor(pixel, patching.width);
        const column = pixel % patching.width;
        const result = (row % patching.patch) * patching.patch + column % patching.patch;

        assert(result < patching.patch * patching.patch);

        return result;
    }
};

pub fn patch_softmax(scores: []f32, patching: Patching) void {
    assert(scores.len == patching.height * patching.width);
    assert(patching.height % patching.patch == 0);
    assert(patching.width % patching.patch == 0);

    for (0..patching.patch * patching.patch) |cell_index| {
        const cell: u32 = @intCast(cell_index);
        var largest = -std.math.floatMax(f32);

        for (scores, 0..) |value, pixel| {
            if (patching.cell_of(@intCast(pixel)) == cell) largest = @max(largest, value);
        }

        var sum: f32 = 0;

        for (scores, 0..) |*value, pixel| {
            if (patching.cell_of(@intCast(pixel)) != cell) continue;

            value.* = @as([1]f32, exponential(1, @splat(value.* - largest)))[0];
            sum += value.*;
        }

        const inverse: f32 = 1.0 / sum;

        for (scores, 0..) |*value, pixel| {
            if (patching.cell_of(@intCast(pixel)) == cell) value.* *= inverse;
        }
    }
}

pub const Context = struct {
    context: *const Tensor,
    keys: *const Tensor,
    patch: u32,
    scores: []const f32,
};

pub fn patch_context(gathered: *const Context) void {
    assert(gathered.context.shape.plane_size() == gathered.patch * gathered.patch);
    assert(gathered.scores.len == gathered.keys.shape.plane_size());

    const patching: Patching = .{
        .height = gathered.keys.shape.height,
        .patch = gathered.patch,
        .width = gathered.keys.shape.width,
    };

    for (0..gathered.keys.shape.channels) |channel_index| {
        const channel: u32 = @intCast(channel_index);
        const target = gathered.context.plane(channel);

        @memset(target, 0);

        for (gathered.keys.plane(channel), gathered.scores, 0..) |key, score, pixel| {
            target[patching.cell_of(@intCast(pixel))] += key * score;
        }
    }
}

pub const Gate = struct {
    context: *const Tensor,
    output: *const Tensor,
    patch: u32,
    values: *const Tensor,
};

pub fn patch_gate(gate: *const Gate) void {
    assert(gate.output.shape.size() == gate.values.shape.size());
    assert(gate.context.shape.plane_size() == gate.patch * gate.patch);

    const patching: Patching = .{
        .height = gate.values.shape.height,
        .patch = gate.patch,
        .width = gate.values.shape.width,
    };

    for (0..gate.values.shape.channels) |channel_index| {
        const channel: u32 = @intCast(channel_index);
        const context = gate.context.plane(channel);
        const target = gate.output.plane(channel);

        for (target, gate.values.plane(channel), 0..) |*value, source, pixel| {
            value.* = source * context[patching.cell_of(@intCast(pixel))];
        }
    }
}

pub fn softmax_channels(input: *const Tensor, output: []f32) void {
    assert(output.len == input.data.len);
    assert(!input.overlaps(output));

    const size = input.shape.plane_size();

    for (0..size) |pixel| {
        var largest = -std.math.floatMax(f32);

        for (0..input.shape.channels) |channel| {
            largest = @max(largest, input.data[channel * size + pixel]);
        }

        var sum: f32 = 0;

        for (0..input.shape.channels) |channel| {
            const index = channel * size + pixel;
            const value = @as([1]f32, exponential(1, @splat(input.data[index] - largest)))[0];

            output[index] = value;
            sum += value;
        }

        const inverse: f32 = 1.0 / sum;

        for (0..input.shape.channels) |channel| output[channel * size + pixel] *= inverse;
    }
}

pub const recolor_luma_floor: f32 = 0.05;
pub const recolor_luma_low: f32 = 0.4;
pub const recolor_luma_span: f32 = 1.2;

pub const Tinting = struct {
    color: [3]f32,
    probability: f32,
    target: [3]f32,
};

pub fn recolor_pixel(tinting: *const Tinting) [3]f32 {
    assert(tinting.probability >= 0);
    assert(tinting.probability <= 1);
    assert(!std.math.isNan(tinting.color[1]));
    assert(!std.math.isNan(tinting.target[1]));

    const luma: f32 = brightness_of(tinting.color);
    const luma_target: f32 = @max(brightness_of(tinting.target), recolor_luma_floor);
    const gain: f32 = recolor_luma_low + recolor_luma_span * luma_target;
    const scale: f32 = luma / luma_target * gain;
    var result: [3]f32 = undefined;

    for (&result, tinting.color, tinting.target) |*value, original, tint| {
        value.* = original + tinting.probability * (tint * scale - original);
    }

    return result;
}

pub fn brightness_of(color: [3]f32) f32 {
    assert(!std.math.isNan(color[0]));
    assert(!std.math.isNan(color[2]));

    return 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2];
}

pub fn activate_flat(activation: Activation, input: []const f32, output: []f32) void {
    assert(input.len == output.len);
    assert(input.len > 0);

    const Lane = @Vector(lanes, f32);
    const chunk_count = @divFloor(input.len, lanes);

    for (0..chunk_count) |chunk| {
        const values: Lane = input[chunk * lanes ..][0..lanes].*;

        output[chunk * lanes ..][0..lanes].* = activate_lanes(lanes, activation, values);
    }

    for (chunk_count * lanes..input.len) |index| {
        output[index] = activate(activation, input[index]);
    }
}

pub const Copy = struct {
    addend: ?[]const f32,
    count: u32,
    input: ?*const Tensor,
    input_first: u32,
    output_first: u32,
};

pub fn plane_copy(output: *const Tensor, copy: *const Copy) void {
    if (copy.input) |source| assert(source.shape.channels == output.shape.channels);
    if (copy.input) |source| assert(copy.input_first + copy.count <= source.shape.plane_size());
    if (copy.addend) |addend| assert(addend.len == output.shape.channels * copy.count);

    assert(copy.count > 0);
    assert(copy.output_first + copy.count <= output.shape.plane_size());

    for (0..output.shape.channels) |channel_index| {
        const channel: u32 = @intCast(channel_index);
        const target = output.plane(channel)[copy.output_first..][0..copy.count];

        if (copy.input) |source| {
            @memcpy(target, source.plane(channel)[copy.input_first..][0..copy.count]);
        } else {
            @memset(target, 0);
        }

        if (copy.addend) |addend| {
            for (target, addend[channel * copy.count ..][0..copy.count]) |*value, extra| {
                value.* += extra;
            }
        }
    }
}

pub const Patch = struct {
    kernel: u32,
    origin: i32,
    stride: u32,
};

pub fn patches(flow: Flow, patch: Patch, part: Part) void {
    assert(part.index < part.count);
    assert(patch.kernel > 0);
    assert(patch.stride > 0);
    assert(flow.output.shape.channels == flow.input.shape.channels * patch.kernel * patch.kernel);
    assert(!flow.input.overlaps(flow.output.data));

    const input = flow.input;
    const output = flow.output;
    var plane: u32 = 0;

    for (0..input.shape.channels) |channel| {
        const source = input.plane(@intCast(channel));

        for (0..patch.kernel) |kernel_row| {
            for (0..patch.kernel) |kernel_column| {
                if (plane % part.count == part.index) {
                    const tap: PatchTap = .{
                        .column = @as(i64, @intCast(kernel_column)) + patch.origin,
                        .row = @as(i64, @intCast(kernel_row)) + patch.origin,
                    };

                    patch_plane(source, output.plane(plane), &.{
                        .input = input.shape,
                        .output = output.shape,
                        .stride = patch.stride,
                        .tap = tap,
                    });
                }

                plane += 1;
            }
        }
    }

    assert(plane == output.shape.channels);
}

const PatchTap = struct {
    column: i64,
    row: i64,
};

const PatchGather = struct {
    input: Tensor.Shape,
    output: Tensor.Shape,
    stride: u32,
    tap: PatchTap,
};

fn patch_plane(source: []const f32, target: []f32, gather: *const PatchGather) void {
    assert(source.len == gather.input.plane_size());
    assert(target.len == gather.output.plane_size());

    const width_input: i64 = gather.input.width;
    const width_output = gather.output.width;
    const stride: i64 = gather.stride;
    const before = @divFloor(stride - 1 - gather.tap.column, stride);
    const after = @divFloor(width_input - 1 - gather.tap.column, stride) + 1;
    const first: u32 = @intCast(std.math.clamp(before, 0, width_output));
    const last: u32 = @intCast(std.math.clamp(after, first, width_output));

    for (0..gather.output.height) |row| {
        const line = target[row * width_output ..][0..width_output];
        const row_input = @as(i64, @intCast(row)) * stride + gather.tap.row;

        if (row_input < 0) {
            @memset(line, 0);

            continue;
        }

        if (row_input >= gather.input.height) {
            @memset(line, 0);

            continue;
        }

        const base: i64 = row_input * width_input + gather.tap.column;

        @memset(line[0..first], 0);
        @memset(line[last..], 0);

        if (first == last) continue;

        const start: u32 = @intCast(base + first * stride);
        const step: u32 = gather.stride;
        const values = source[start..][0 .. (last - first - 1) * step + 1];

        for (line[first..last], 0..) |*value, column| {
            value.* = values[column * step];
        }
    }
}

pub fn pool_max(flow: Flow) void {
    assert(flow.output.shape.channels == flow.input.shape.channels);
    assert(flow.output.shape.height == @divFloor(flow.input.shape.height, 2));
    assert(flow.output.shape.width == @divFloor(flow.input.shape.width, 2));
    assert(!flow.input.overlaps(flow.output.data));

    const width_input = flow.input.shape.width;
    const width_output = flow.output.shape.width;

    for (0..flow.input.shape.channels) |channel| {
        const source = flow.input.plane(@intCast(channel));
        const target = flow.output.plane(@intCast(channel));

        for (0..flow.output.shape.height) |row| {
            const upper = source[row * 2 * width_input ..][0 .. width_output * 2];
            const lower = source[(row * 2 + 1) * width_input ..][0 .. width_output * 2];
            const line = target[row * width_output ..][0..width_output];

            for (line, 0..) |*value, column| {
                const top = @max(upper[column * 2], upper[column * 2 + 1]);
                const bottom = @max(lower[column * 2], lower[column * 2 + 1]);

                value.* = @max(top, bottom);
            }
        }
    }
}

pub const Rectifier = struct {
    bias: []const f32,
    residual: ?*const Tensor,
    slopes: []const f32,
    weights: []const f32,
};

pub fn rectified_rows(channels: u32) u32 {
    assert(channels > 0);
    assert(channels <= Tensor.channels_max);

    const rows = std.mem.alignForward(u32, channels, block_channels);

    assert(rows % block_channels == 0);

    return rows;
}

pub fn rectified(flow: Flow, rectifier: *const Rectifier, part: Part) void {
    if (rectifier.residual) |tensor| assert(tensor.shape.channels <= flow.output.shape.channels);

    assert(part.index < part.count);

    const input = flow.input;
    const output = flow.output;
    const rows = rectified_rows(output.shape.channels);

    if (rectifier.residual) |tensor| {
        assert(tensor.same_plane(output.shape));

        if (tensor.overlaps(output.data)) assert(tensor.data.ptr == output.data.ptr);
    }

    assert(input.same_plane(output.shape));
    assert(!input.overlaps(output.data));
    assert(rectifier.weights.len == rows * input.shape.channels);
    assert(rectifier.bias.len == rows);
    assert(rectifier.slopes.len == rows);

    const pixel_count = output.shape.plane_size();

    if (pixel_count == 1) {
        if (part.index == 0) rectified_dot(flow, rectifier);

        return;
    }

    const pair_count = @divFloor(pixel_count, 2 * lanes);
    const pair_first = @divFloor(pair_count * part.index, part.count);
    const pair_last = @divFloor(pair_count * (part.index + 1), part.count);
    const single_first = pair_count * 2 * lanes;
    const scalar_first = single_first + @divFloor(pixel_count - single_first, lanes) * lanes;
    const tail = part.index + 1 == part.count;
    const channels_output = output.shape.channels;

    var block: RectifiedBlock = .{
        .channel_output = 0,
        .pixel = 0,
        .residual = rectifier.residual,
    };

    while (block.channel_output < channels_output) : (block.channel_output += block_channels) {
        for (pair_first..pair_last) |pair| {
            block.pixel = @intCast(pair * 2 * lanes);

            rectified_tile(tile_pair, flow, rectifier, block);
        }

        if (tail) {
            const remainder: Tail = .{
                .block = block,
                .first = single_first,
                .last = scalar_first,
            };

            rectified_tail(&remainder, flow, rectifier);
        }
    }
}

const Tail = struct {
    block: RectifiedBlock,
    first: u32,
    last: u32,
};

fn rectified_tail(tail: *const Tail, flow: Flow, rectifier: *const Rectifier) void {
    assert(tail.first <= tail.last);
    assert(tail.last <= flow.output.shape.plane_size());

    var block = tail.block;

    if (tail.first < tail.last) {
        block.pixel = tail.first;

        rectified_tile(tile_single, flow, rectifier, block);
    }

    for (tail.last..flow.output.shape.plane_size()) |pixel| {
        block.pixel = @intCast(pixel);

        rectified_tile(tile_scalar, flow, rectifier, block);
    }
}

const RectifiedBlock = struct {
    channel_output: u32,
    pixel: u32,
    residual: ?*const Tensor,
};

fn rectified_dot(flow: Flow, rectifier: *const Rectifier) void {
    if (rectifier.residual) |tensor| assert(tensor.shape.plane_size() == 1);

    assert(flow.output.shape.plane_size() == 1);
    assert(rectifier.weights.len >= flow.output.shape.channels * flow.input.shape.channels);

    const Wide = @Vector(dot_width, f32);
    const channels_input = flow.input.shape.channels;
    const chunk_count = @divFloor(channels_input, dot_width);
    const input = flow.input.data[0..channels_input];

    for (flow.output.data, 0..) |*value, channel| {
        const row = rectifier.weights[channel * channels_input ..][0..channels_input];
        var sums: Wide = @splat(0);

        for (0..chunk_count) |chunk| {
            const first = chunk * dot_width;
            const weights: Wide = row[first..][0..dot_width].*;
            const values: Wide = input[first..][0..dot_width].*;

            sums = @mulAdd(Wide, weights, values, sums);
        }

        var sum = rectifier.bias[channel] + @reduce(.Add, sums);

        for (chunk_count * dot_width..channels_input) |index| {
            sum += row[index] * input[index];
        }

        if (rectifier.residual) |tensor| {
            if (channel < tensor.shape.channels) sum += tensor.data[channel];
        }

        value.* = if (sum > 0) sum else sum * rectifier.slopes[channel];
    }
}

fn rectified_tile(
    comptime tile: Tile,
    flow: Flow,
    rectifier: *const Rectifier,
    block: RectifiedBlock,
) void {
    comptime assert(tile.width == 1 or tile.width == lanes);

    assert(block.pixel + tile.width * tile.chunks <= flow.input.shape.plane_size());
    assert(block.channel_output + block_channels <= rectifier.bias.len);

    const Lane = @Vector(tile.width, f32);
    const input = flow.input;
    const channels_input = input.shape.channels;
    const plane_size = input.shape.plane_size();
    const data = input.data[block.pixel..];
    var sums: [block_channels][tile.chunks]Lane = undefined;
    var rows: [block_channels][]const f32 = undefined;

    for (&sums, &rows, 0..) |*sum, *row, offset| {
        const channel = block.channel_output + offset;

        sum.* = @splat(@splat(rectifier.bias[channel]));
        row.* = rectifier.weights[channel * channels_input ..][0..channels_input];
    }

    for (0..channels_input) |channel| {
        const base = channel * plane_size;
        var values: [tile.chunks]Lane = undefined;

        for (&values, 0..) |*value, chunk| {
            value.* = data[base + chunk * tile.width ..][0..tile.width].*;
        }

        for (&sums, rows) |*sum, row| {
            const weight: Lane = @splat(row[channel]);

            for (sum, values) |*accumulator, value| {
                accumulator.* = @mulAdd(Lane, weight, value, accumulator.*);
            }
        }
    }

    rectified_store(tile, flow.output, rectifier, block, &sums);
}

fn rectified_store(
    comptime tile: Tile,
    output: *const Tensor,
    rectifier: *const Rectifier,
    block: RectifiedBlock,
    sums: *const [block_channels][tile.chunks]@Vector(tile.width, f32),
) void {
    comptime assert(tile.width == 1 or tile.width == lanes);

    assert(block.channel_output < output.shape.channels);
    assert(block.pixel + tile.width * tile.chunks <= output.shape.plane_size());

    const Lane = @Vector(tile.width, f32);
    const zero: Lane = @splat(0);
    const plane_size = output.shape.plane_size();
    const target = output.data[block.pixel..];
    const residual = block.residual orelse output;
    const channels_residual = if (block.residual == null) 0 else residual.shape.channels;
    const extra = residual.data[block.pixel..];

    for (sums, 0..) |sum, offset| {
        const channel: u32 = block.channel_output + @as(u32, @intCast(offset));

        if (channel == output.shape.channels) break;

        const slope: Lane = @splat(rectifier.slopes[channel]);
        const base = channel * plane_size;

        for (sum, 0..) |accumulator, chunk| {
            const first = base + @as(u32, @intCast(chunk)) * tile.width;
            var value = accumulator;

            if (channel < channels_residual) {
                const addend: Lane = extra[first..][0..tile.width].*;

                value += addend;
            }

            target[first..][0..tile.width].* = @select(f32, value > zero, value, value * slope);
        }
    }
}

const testing = std.testing;

const Fixture = struct {
    data: [fixture_floats_max]f32,
    offset: u32,

    fn take(fixture: *Fixture, shape: Tensor.Shape) Tensor {
        assert(shape.size() > 0);
        assert(fixture.offset + shape.size() <= fixture_floats_max);

        const first = fixture.offset;

        fixture.offset += shape.size();

        return Tensor.init(fixture.data[first..][0..shape.size()], shape);
    }

    fn random_take(fixture: *Fixture, random: std.Random, shape: Tensor.Shape) Tensor {
        assert(shape.size() > 0);

        const tensor = fixture.take(shape);

        for (tensor.data) |*value| {
            value.* = random.float(f32) * 2 - 1;
        }

        return tensor;
    }
};

const fixture_floats_max: u32 = 1 << 14;

const Comparison = struct {
    actual: []const f32,
    expected: []const f32,
};

fn difference_largest(comparison: *const Comparison) f32 {
    assert(comparison.expected.len == comparison.actual.len);
    assert(comparison.expected.len > 0);

    var largest: f32 = 0;

    for (comparison.expected, comparison.actual) |left, right| {
        largest = @max(largest, @abs(left - right));
    }

    assert(largest >= 0);

    return largest;
}

fn concatenate(fixture: *Fixture, parts: []const Tensor) Tensor {
    assert(parts.len > 0);

    var channel_count: u32 = 0;

    for (parts) |part| {
        channel_count += part.shape.channels;
    }

    const shape: Tensor.Shape = .{
        .channels = channel_count,
        .height = parts[0].shape.height,
        .width = parts[0].shape.width,
    };

    const result = fixture.take(shape);
    var offset: usize = 0;

    for (parts) |part| {
        @memcpy(result.data[offset..][0..part.data.len], part.data);

        offset += part.data.len;
    }

    return result;
}

fn layer_random(fixture: *Fixture, random: std.Random, counts: Extent) Layer {
    assert(counts.width > 0);
    assert(counts.height > 0);

    const weights = fixture.random_take(
        random,
        .{ .channels = 1, .height = 1, .width = counts.width },
    );

    const bias = fixture.random_take(
        random,
        .{ .channels = 1, .height = 1, .width = counts.height },
    );

    return .{ .activation = .hard_swish, .bias = bias.data, .weights = weights.data };
}

test "pointwise matches the reference convolution over segments with a residual" {
    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    fixture.offset = 0;

    var prng = std.Random.DefaultPrng.init(0x706f696e);
    const random = prng.random();
    const first = fixture.random_take(random, .{ .channels = 3, .height = 7, .width = 9 });
    const second = fixture.random_take(random, .{ .channels = 5, .height = 7, .width = 9 });
    const residual = fixture.random_take(random, .{ .channels = 8, .height = 7, .width = 9 });
    const layer = layer_random(fixture, random, .{ .height = 8, .width = 8 * 8 });
    const output = fixture.take(.{ .channels = 8, .height = 7, .width = 9 });
    const expected = fixture.take(output.shape);
    const joined = concatenate(fixture, &.{ first, second });

    const geometry: Geometry = .{
        .dilation = 1,
        .groups = 1,
        .kernel = 1,
        .padding = 0,
        .stride = 1,
    };

    const area: Area = .{
        .channels = .{ .count = 8, .first = 0 },
        .pixels = .{ .count = 7 * 9, .first = 0 },
    };

    const rows: Weights = .{ .layout = .rows, .values = layer.weights };

    pointwise_area(&.{
        .area = area,
        .inputs = &.{ first, second },
        .layer = &layer,
        .output = &output,
        .residual = &residual,
        .weights = &rows,
    });

    convolution(.{ .input = &joined, .output = &expected }, &layer, &geometry);

    for (expected.data, residual.data) |*value, extra| {
        value.* += extra;
    }

    try testing.expect(
        difference_largest(&.{ .actual = output.data, .expected = expected.data }) < 1e-5,
    );
}

test "dense matches the reference convolution with an upsampled segment" {
    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    fixture.offset = 0;

    var prng = std.Random.DefaultPrng.init(0x64656e73);
    const random = prng.random();
    const coarse = fixture.random_take(random, .{ .channels = 2, .height = 6, .width = 10 });
    const plain = fixture.random_take(random, .{ .channels = 3, .height = 11, .width = 19 });
    const layer = layer_random(fixture, random, .{ .height = 4, .width = 4 * 5 * 9 });
    const output = fixture.take(.{ .channels = 4, .height = 11, .width = 19 });
    const expected = fixture.take(output.shape);
    const upsampled = fixture.take(.{ .channels = 2, .height = 11, .width = 19 });
    const band = fixture.take(.{ .channels = 1, .height = 1, .width = 5 * 10 * 21 + lanes });
    var samples: [32]Sample = undefined;

    const segments = [_]Segment{
        .{ .tensor = coarse, .upsampled = true },
        .{ .tensor = plain, .upsampled = false },
    };

    const stripe: Stripe = .{
        .channels = .{ .count = 4, .first = 0 },
        .rows = .{ .count = 11, .first = 0 },
    };

    const scratch: Scratch = .{ .band = band.data, .part = .whole, .samples = &samples };
    const rows: Weights = .{ .layout = .rows, .values = layer.weights };

    samples_prepare(&segments, &output, &samples);
    dense_stripe(&segments, &output, &layer, &rows, &scratch, stripe);
    resize(.{ .input = &coarse, .output = &upsampled }, 2, &samples);

    const joined = concatenate(fixture, &.{ upsampled, plain });

    const geometry: Geometry = .{
        .dilation = 1,
        .groups = 1,
        .kernel = 3,
        .padding = 1,
        .stride = 1,
    };

    convolution(.{ .input = &joined, .output = &expected }, &layer, &geometry);

    try testing.expect(
        difference_largest(&.{ .actual = output.data, .expected = expected.data }) < 1e-5,
    );
}

test "depthwise matches the reference convolution for each stride and dilation" {
    const geometries = [_]Geometry{
        .{ .dilation = 1, .groups = 3, .kernel = 3, .padding = 1, .stride = 1 },
        .{ .dilation = 1, .groups = 3, .kernel = 3, .padding = 1, .stride = 2 },
        .{ .dilation = 2, .groups = 3, .kernel = 5, .padding = 4, .stride = 1 },
        .{ .dilation = 1, .groups = 3, .kernel = 5, .padding = 2, .stride = 2 },
    };

    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    var prng = std.Random.DefaultPrng.init(0x64657074);
    const random = prng.random();

    for (geometries) |geometry| {
        fixture.offset = 0;

        const input = fixture.random_take(random, .{ .channels = 3, .height = 9, .width = 21 });
        const kernel_area = geometry.kernel * geometry.kernel;
        const layer = layer_random(fixture, random, .{ .height = 3, .width = 3 * kernel_area });

        const shape: Tensor.Shape = .{
            .channels = 3,
            .height = geometry.output_extent(9),
            .width = geometry.output_extent(21),
        };

        const output = fixture.take(shape);
        const expected = fixture.take(shape);
        const scratch = fixture.take(.{ .channels = 1, .height = 1, .width = 20 * 32 });
        const flow: Flow = .{ .input = &input, .output = &output };

        for (0..shape.height) |row| {
            const stripe: Stripe = .{
                .channels = .{ .count = 3, .first = 0 },
                .rows = .{ .count = 1, .first = @intCast(row) },
            };

            depthwise_stripe(flow, &layer, &geometry, scratch.data, stripe);
        }

        convolution(.{ .input = &input, .output = &expected }, &layer, &geometry);

        try testing.expect(
            difference_largest(&.{ .actual = output.data, .expected = expected.data }) < 1e-5,
        );
    }
}

test "resize follows the half-pixel rule when doubling" {
    var source = [_]f32{ 0, 10, 20 };
    var target: [6]f32 = undefined;
    var samples: [6]Sample = undefined;
    const input = Tensor.init(&source, .{ .channels = 1, .height = 1, .width = 3 });
    const output = Tensor.init(&target, .{ .channels = 1, .height = 1, .width = 6 });

    resize(.{ .input = &input, .output = &output }, 2, &samples);

    try testing.expectEqualSlices(f32, &.{ 0, 2.5, 7.5, 12.5, 17.5, 20 }, &target);
}

test "resize samples the expected positions when shrinking by three eighths" {
    var source = [_]f32{ 0, 1, 2, 3, 4, 5, 6, 7 };
    var target: [3]f32 = undefined;
    var samples: [3]Sample = undefined;
    const scale: f32 = 0.375;
    const input = Tensor.init(&source, .{ .channels = 1, .height = 1, .width = 8 });
    const output = Tensor.init(&target, .{ .channels = 1, .height = 1, .width = 3 });

    resize(.{ .input = &input, .output = &output }, scale, &samples);

    const first: f32 = 0.5 / scale - 0.5;
    const third: f32 = 2.5 / scale - 0.5;

    try testing.expectApproxEqAbs(first, target[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 3.5), target[1], 1e-6);
    try testing.expectApproxEqAbs(third, target[2], 1e-6);
}

const fifths_input: Tensor.Shape = .{ .channels = 2, .height = 10, .width = 20 };
const fifths_output: Tensor.Shape = .{ .channels = 2, .height = 4, .width = 8 };

const FifthsCell = struct {
    column: u32,
    row: u32,
};

fn fifths_reference(plane: []const f32, cell: FifthsCell) f32 {
    assert(plane.len == fifths_input.height * fifths_input.width);
    assert(cell.row < fifths_output.height);

    var sum: f64 = 0;

    for (0..25) |fine| {
        const fine_row = cell.row * 5 + @divFloor(fine, 5);
        const fine_column = cell.column * 5 + fine % 5;

        sum += plane[@divFloor(fine_row, 2) * fifths_input.width + @divFloor(fine_column, 2)];
    }

    const average: f32 = @floatCast(sum / 25);

    assert(!std.math.isNan(average));

    return average;
}

test "an area resize by two fifths equals doubling each pixel and averaging five by five blocks" {
    var prng = std.Random.DefaultPrng.init(0x61726561);
    const random = prng.random();
    const plane_input = fifths_input.height * fifths_input.width;
    const plane_output = fifths_output.height * fifths_output.width;
    var source: [2 * plane_input]f32 = undefined;
    var target: [2 * plane_output]f32 = undefined;

    for (&source) |*value| value.* = random.float(f32) * 2 - 1;

    const input = Tensor.init(&source, fifths_input);
    const output = Tensor.init(&target, fifths_output);

    const stripe: Stripe = .{
        .channels = .{ .count = 2, .first = 0 },
        .rows = .{ .count = fifths_output.height, .first = 0 },
    };

    resize_area_stripe(.{ .input = &input, .output = &output }, 0.4, stripe);

    for (0..2) |channel| {
        const plane = source[channel * plane_input ..][0..plane_input];

        for (0..plane_output) |position| {
            const cell: FifthsCell = .{
                .column = @intCast(position % fifths_output.width),
                .row = @intCast(@divFloor(position, fifths_output.width)),
            };

            const actual = target[channel * plane_output + position];

            try testing.expectApproxEqAbs(fifths_reference(plane, cell), actual, 1e-5);
        }
    }
}

fn guided_means(colors: []const [3]f32, alphas: []const f32) [guided_statistic_count]f32 {
    assert(colors.len == alphas.len);
    assert(colors.len > 0);

    var sums: [guided_statistic_count]f64 = @splat(0);

    for (colors, alphas) |color, alpha| {
        for (&sums, guided_statistics(color, alpha)) |*sum, value| sum.* += value;
    }

    var means: [guided_statistic_count]f32 = undefined;
    const count: f64 = @floatFromInt(colors.len);

    for (&means, sums) |*mean, sum| mean.* = @floatCast(sum / count);

    return means;
}

test "the guided coefficients recover a linear colour model by least squares" {
    var prng = std.Random.DefaultPrng.init(0x67756964);
    const random = prng.random();
    var colors: [256][3]f32 = undefined;
    var alphas: [256]f32 = undefined;
    const slopes = [3]f32{ 0.3, -0.2, 0.5 };

    for (&colors, &alphas) |*color, *alpha| {
        for (color) |*level| level.* = random.float(f32);

        alpha.* = slopes[0] * color[0] + slopes[1] * color[1] + slopes[2] * color[2] + 0.1;
    }

    const coefficients = guided_coefficients(&guided_means(&colors, &alphas), 1e-7);

    for (slopes, coefficients[0..3]) |expected, actual| {
        try testing.expectApproxEqAbs(expected, actual, 1e-3);
    }

    try testing.expectApproxEqAbs(@as(f32, 0.1), coefficients[3], 1e-3);
}

test "the guided coefficients of a constant matte are no slope and that constant" {
    var prng = std.Random.DefaultPrng.init(0x636f6e73);
    const random = prng.random();
    var colors: [64][3]f32 = undefined;
    var alphas: [64]f32 = undefined;

    for (&colors) |*color| {
        for (color) |*level| level.* = random.float(f32);
    }

    @memset(&alphas, 0.75);

    const coefficients = guided_coefficients(&guided_means(&colors, &alphas), 1e-3);

    for (coefficients[0..3]) |slope| try testing.expectApproxEqAbs(@as(f32, 0), slope, 1e-4);

    try testing.expectApproxEqAbs(@as(f32, 0.75), coefficients[3], 1e-4);
}

test "an area resize keeps a constant image constant at any scale" {
    var source: [3 * 27 * 41]f32 = undefined;
    var target: [3 * 10 * 16]f32 = undefined;

    @memset(&source, 0.625);

    const input = Tensor.init(&source, .{ .channels = 3, .height = 27, .width = 41 });
    const output = Tensor.init(&target, .{ .channels = 3, .height = 10, .width = 16 });

    const stripe: Stripe = .{
        .channels = .{ .count = 3, .first = 0 },
        .rows = .{ .count = 10, .first = 0 },
    };

    resize_area_stripe(.{ .input = &input, .output = &output }, 0.39, stripe);

    for (target) |value| try testing.expectApproxEqAbs(@as(f32, 0.625), value, 1e-6);
}

test "area footprints tile the input with weights that sum to their length" {
    const axis: Axis = .{ .extent_input = 1920, .extent_resized = 768, .scale = 0.4 };
    var high_previous: f32 = 0;

    for (0..axis.extent_resized) |index| {
        const footprint = footprint_of(axis, @intCast(index));
        var total: f32 = 0;

        for (footprint.first..footprint.end) |cell| total += footprint.weight(@intCast(cell));

        try testing.expectApproxEqAbs(high_previous, footprint.low, 1e-3);
        try testing.expectApproxEqAbs(footprint.length(), total, 1e-4);

        high_previous = footprint.high;
    }

    try testing.expectApproxEqAbs(@as(f32, 1920), high_previous, 1e-3);
}

test "average pooling divides partial windows by their own size" {
    var source = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var target: [4]f32 = undefined;
    const input = Tensor.init(&source, .{ .channels = 1, .height = 3, .width = 3 });
    const output = Tensor.init(&target, .{ .channels = 1, .height = 2, .width = 2 });

    average_pool(.{ .input = &input, .output = &output });

    try testing.expectEqualSlices(f32, &.{ 3, 4.5, 7.5, 9 }, &target);
}

test "the vector exponential stays within a few units in the last place" {
    var value: f32 = -80;

    while (value < 80) : (value += 0.37) {
        const approximate: [1]f32 = exponential(1, @splat(value));
        const exact = @exp(value);

        try testing.expect(@abs(approximate[0] - exact) <= exact * 4e-7);
    }
}

test "sigmoid and tanh agree with the standard library" {
    var value: f32 = -12;

    while (value < 12) : (value += 0.05) {
        const denominator: f32 = 1 + @exp(-value);
        const sigmoid_exact: f32 = 1 / denominator;
        const tanh_exact = std.math.tanh(value);

        try testing.expectApproxEqAbs(sigmoid_exact, activate(.sigmoid, value), 2e-7);
        try testing.expectApproxEqAbs(tanh_exact, activate(.tanh, value), 4e-7);
    }
}

test "every activation agrees between the vector and scalar paths" {
    var prng = std.Random.DefaultPrng.init(0x61637476);
    const random = prng.random();

    for (std.enums.values(Activation)) |activation| {
        var inputs: [lanes]f32 = undefined;

        for (&inputs) |*value| {
            value.* = random.float(f32) * 16 - 8;
        }

        const results: [lanes]f32 = activate_lanes(lanes, activation, inputs);

        for (inputs, results) |input, result| {
            try testing.expectApproxEqAbs(activate(activation, input), result, 1e-6);
        }
    }
}

test "unpacking and packing round trips within one level" {
    var luma: u32 = 16;

    while (luma <= 235) : (luma += 7) {
        var chroma: u32 = 16;

        while (chroma <= 240) : (chroma += 16) {
            const pixel: Pixel = .{ .blue = @intCast(chroma), .luma = @intCast(luma), .red = 128 };
            const rgb = rgb_of(pixel);
            var inside = true;

            for (rgb) |value| {
                if (value <= 0.0) inside = false;
                if (value >= 1.0) inside = false;
            }

            if (inside) {
                const packed_pair = pack(&.{ .left = rgb, .right = rgb });

                try testing.expect(@abs(@as(i32, packed_pair[0]) - @as(i32, @intCast(luma))) <= 1);

                try testing.expect(
                    @abs(@as(i32, packed_pair[1]) - @as(i32, @intCast(chroma))) <= 1,
                );
            }
        }
    }
}

test "a box pass keeps a constant line constant and conserves its sum away from the edges" {
    var source: [64]f32 = @splat(0.25);
    var target: [64]f32 = undefined;
    const line: Line = .{ .count = 64, .stride = 1 };

    box_line(&source, &target, line, 5);

    for (target) |value| {
        try testing.expectApproxEqAbs(@as(f32, 0.25), value, 1e-6);
    }

    @memset(&source, 0);
    source[32] = 11;

    box_line(&source, &target, line, 5);

    var sum: f32 = 0;

    for (target) |value| {
        sum += value;
    }

    try testing.expectApproxEqAbs(@as(f32, 11), sum, 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1), target[27], 1e-6);
    try testing.expectEqual(@as(f32, 0), target[26]);
}

test "excitation scales each channel by its gate" {
    var data = [_]f32{ 1, 3, 2, 6 };
    const tensor = Tensor.init(&data, .{ .channels = 2, .height = 1, .width = 2 });
    const squeeze_weights = [_]f32{ 1, 1 };
    const expand_weights = [_]f32{ 0.25, -0.25 };
    const squeeze: Layer = .{ .activation = .relu, .bias = null, .weights = &squeeze_weights };

    const expand: Layer = .{
        .activation = .hard_sigmoid,
        .bias = null,
        .weights = &expand_weights,
    };

    var scratch: [3]f32 = undefined;

    excitation(&tensor, .{ .expand = &expand, .squeeze = &squeeze }, &scratch);

    const hidden: f32 = 2 + 4;
    const gate_first = hard_sigmoid(hidden * 0.25);
    const gate_second = hard_sigmoid(-hidden * 0.25);

    try testing.expectEqual(@as(f32, 0.75), gate_first);

    try testing.expectEqualSlices(
        f32,
        &.{ gate_first, 3 * gate_first, 2 * gate_second, 6 * gate_second },
        &data,
    );
}

const Naive = struct {
    input: *const Tensor,
    kernel: Kernel,
    layer: *const Layer,
    residual: *const Tensor,
};

const Position = struct {
    channel: u32,
    column: u32,
    row: u32,
};

const Scatter = struct {
    channels: u32,
    input: *const Tensor,
    kernel: Kernel,
    layer: *const Layer,
    width: u32,
};

const naive_floats_max: u32 = 1024;

fn naive_padded(input: *const Tensor, padding: u32, padded: []f64) void {
    assert(padding <= 4);
    assert(padded.len >= input.shape.size() + input.shape.channels * input.shape.height * 8);

    const width = input.shape.width + 2 * padding;

    @memset(padded, 0);

    for (0..input.shape.channels * input.shape.height) |line| {
        const source = input.data[line * input.shape.width ..][0..input.shape.width];
        const target = padded[line * width + padding ..][0..input.shape.width];

        for (target, source) |*value, element| {
            value.* = element;
        }
    }
}

fn naive_causal_point(naive: *const Naive, padded: []const f64, position: Position) f64 {
    assert(position.channel < naive.residual.shape.channels);
    assert(position.row < naive.residual.shape.height);
    assert(padded.len >= naive.input.shape.size());

    const kernel = naive.kernel;
    const shape = naive.input.shape;
    const width = shape.width + 2 * kernel.padding;
    const per_group_input = @divExact(shape.channels, kernel.groups);
    const per_group_output = @divExact(naive.residual.shape.channels, kernel.groups);
    const group = @divFloor(position.channel, per_group_output);
    var sum: f64 = naive.layer.bias.?[position.channel];

    for (0..per_group_input * kernel.height) |pair| {
        const local = @divFloor(pair, kernel.height);
        const tap_row = pair % kernel.height;
        const line = (group * per_group_input + local) * shape.height + position.row + tap_row;
        const start = line * width + position.column * kernel.stride;
        const filter = (position.channel * per_group_input + local) * kernel.height + tap_row;
        const taps = naive.layer.weights[filter * kernel.width ..][0..kernel.width];

        for (padded[start..][0..kernel.width], taps) |value, tap| {
            sum += value * tap;
        }
    }

    assert(std.math.isFinite(sum));

    return sum;
}

fn naive_causal(naive: *const Naive, output: []f32) void {
    assert(output.len == naive.residual.data.len);
    assert(naive.input.shape.channels % naive.kernel.groups == 0);

    const shape = naive.residual.shape;
    var padded: [naive_floats_max]f64 = undefined;

    naive_padded(naive.input, naive.kernel.padding, &padded);

    for (output, 0..) |*value, index| {
        const position: Position = .{
            .channel = @intCast(@divFloor(index, shape.plane_size())),
            .column = @intCast(index % shape.width),
            .row = @intCast(@divFloor(index % shape.plane_size(), shape.width)),
        };

        const sum = naive_causal_point(naive, &padded, position);

        value.* = @floatCast(@max(sum, 0) + naive.residual.data[index]);
    }
}

test "the causal convolution matches a direct sum over the zero-padded input" {
    const kernels = [_]Kernel{
        .{ .groups = 2, .height = 3, .padding = 1, .stride = 1, .width = 3 },
        .{ .groups = 6, .height = 1, .padding = 1, .stride = 2, .width = 3 },
        .{ .groups = 2, .height = 5, .padding = 0, .stride = 1, .width = 1 },
        .{ .groups = 1, .height = 1, .padding = 0, .stride = 1, .width = 1 },
    };

    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    var prng = std.Random.DefaultPrng.init(0x63617573);
    const random = prng.random();

    for (kernels) |kernel| {
        fixture.offset = 0;

        const height = kernel.height + 1;
        const input = fixture.random_take(random, .{ .channels = 6, .height = height, .width = 9 });
        const channels = 4 * kernel.groups;
        const filter_size = @divExact(6, kernel.groups) * kernel.height * kernel.width;
        const counts: Extent = .{ .height = channels, .width = channels * filter_size };
        var layer = layer_random(fixture, random, counts);

        const shape: Tensor.Shape = .{
            .channels = channels,
            .height = 2,
            .width = kernel.output_width(9),
        };

        const residual = fixture.random_take(random, shape);
        const output = fixture.take(shape);
        const expected = fixture.take(shape);

        const naive: Naive = .{
            .input = &input,
            .kernel = kernel,
            .layer = &layer,
            .residual = &residual,
        };

        layer.activation = .relu;
        convolution_causal(.{ .input = &input, .output = &output }, &layer, &kernel, &residual);
        naive_causal(&naive, expected.data);

        try testing.expect(
            difference_largest(&.{ .actual = output.data, .expected = expected.data }) < 1e-5,
        );
    }
}

fn naive_scatter(scatter: *const Scatter, expected: []f64) void {
    assert(expected.len == scatter.channels * scatter.input.shape.height * scatter.width);
    assert(scatter.layer.bias != null);

    const input = scatter.input;
    const kernel = scatter.kernel;
    const plane_size = input.shape.plane_size();
    const per_group_input = @divExact(input.shape.channels, kernel.groups);
    const per_group_output = @divExact(scatter.channels, kernel.groups);
    const output_plane = input.shape.height * scatter.width;

    for (expected, 0..) |*value, index| {
        value.* = scatter.layer.bias.?[@divFloor(index, output_plane)];
    }

    for (input.data, 0..) |value, index| {
        const channel = @divFloor(index, plane_size);
        const row = @divFloor(index % plane_size, input.shape.width);
        const column = index % input.shape.width;
        const group = @divFloor(channel, per_group_input);

        for (0..per_group_output * kernel.width) |pair| {
            const local = @divFloor(pair, kernel.width);
            const tap = pair % kernel.width;
            const reach = @as(i64, @intCast(column * kernel.stride + tap)) - kernel.padding;

            if (reach < 0) continue;
            if (reach >= scatter.width) continue;

            const filter = (channel * per_group_output + local) * kernel.width;
            const weight = scatter.layer.weights[filter + tap];
            const line = (group * per_group_output + local) * input.shape.height + row;

            expected[line * scatter.width + @as(usize, @intCast(reach))] += value * weight;
        }
    }
}

test "the transposed convolution matches scattering every input through the kernel" {
    const kernels = [_]Kernel{
        .{ .groups = 4, .height = 1, .padding = 1, .stride = 2, .width = 3 },
        .{ .groups = 2, .height = 1, .padding = 0, .stride = 3, .width = 4 },
        .{ .groups = 1, .height = 1, .padding = 4, .stride = 8, .width = 16 },
        .{ .groups = 1, .height = 1, .padding = 3, .stride = 5, .width = 10 },
        .{ .groups = 4, .height = 1, .padding = 1, .stride = 2, .width = 4 },
        .{ .groups = 1, .height = 1, .padding = 0, .stride = 4, .width = 2 },
    };

    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    var prng = std.Random.DefaultPrng.init(0x7472616e);
    const random = prng.random();

    for (kernels) |kernel| {
        fixture.offset = 0;

        const input = fixture.random_take(random, .{ .channels = 4, .height = 2, .width = 7 });
        const width = kernel.transposed_width(7) + kernel.stride - 1;
        const shape: Tensor.Shape = .{ .channels = 8, .height = 2, .width = width };
        const weight_count = 4 * @divExact(8, kernel.groups) * kernel.width;
        var layer = layer_random(fixture, random, .{ .height = 8, .width = weight_count });
        const output = fixture.take(shape);
        var expected: [naive_floats_max]f64 = undefined;

        const scatter: Scatter = .{
            .channels = 8,
            .input = &input,
            .kernel = kernel,
            .layer = &layer,
            .width = width,
        };

        layer.activation = .identity;
        convolution_transposed(.{ .input = &input, .output = &output }, &layer, &kernel);
        naive_scatter(&scatter, expected[0..shape.size()]);

        for (expected[0..shape.size()], output.data) |want, have| {
            try testing.expectApproxEqAbs(want, have, 1e-5);
        }
    }
}

fn naive_gru(layer: *const Layer, input: []const f32, hidden: []f64) void {
    assert(hidden.len <= 32);
    assert(layer.weights.len == 3 * hidden.len * (input.len + hidden.len));

    const size = hidden.len;
    const bias = layer.bias.?;
    const recurrent = layer.weights[3 * size * input.len ..];
    var from_input: [3 * 32]f64 = undefined;
    var from_hidden: [3 * 32]f64 = undefined;

    for (from_input[0 .. 3 * size], from_hidden[0 .. 3 * size], 0..) |*first, *second, row| {
        first.* = bias[row];
        second.* = bias[3 * size + row];

        for (input, layer.weights[row * input.len ..][0..input.len]) |value, weight| {
            first.* += value * weight;
        }

        for (hidden, recurrent[row * size ..][0..size]) |value, weight| {
            second.* += value * weight;
        }
    }

    for (hidden, 0..) |*state, index| {
        const update = 1.0 / (1.0 + @exp(-(from_input[index] + from_hidden[index])));
        const reset = 1.0 / (1.0 + @exp(-(from_input[size + index] + from_hidden[size + index])));
        const proposal = from_input[2 * size + index] + reset * from_hidden[2 * size + index];

        state.* = (1 - update) * std.math.tanh(proposal) + update * state.*;
    }
}

test "a GRU step matches the gate equations evaluated in double precision" {
    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    fixture.offset = 0;

    var prng = std.Random.DefaultPrng.init(0x67727563);
    const random = prng.random();
    const size: u32 = 20;
    const weights_count = 3 * size * (13 + size);
    const layer = layer_random(fixture, random, .{ .height = 6 * size, .width = weights_count });
    const input = fixture.random_take(random, .{ .channels = 1, .height = 1, .width = 13 });
    const hidden = fixture.take(.{ .channels = 1, .height = 1, .width = size });
    const scratch = fixture.take(.{ .channels = 1, .height = 1, .width = 6 * size });
    var expected: [size]f64 = @splat(0);

    hidden.fill(0);

    for (0..4) |_| {
        naive_gru(&layer, input.data, &expected);
        gru(&layer, &.{ .hidden = hidden.data, .input = input.data, .scratch = scratch.data });

        for (expected, hidden.data) |want, have| {
            try testing.expectApproxEqAbs(want, have, 2e-6);
        }

        for (input.data) |*value| {
            value.* = random.float(f32) * 2 - 1;
        }
    }
}

test "a grouped linear layer matches its per-group products with the residual" {
    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    fixture.offset = 0;

    var prng = std.Random.DefaultPrng.init(0x6c696e65);
    const random = prng.random();
    const input = fixture.random_take(random, .{ .channels = 1, .height = 1, .width = 24 });
    const residual = fixture.random_take(random, .{ .channels = 1, .height = 1, .width = 20 });
    const output = fixture.take(.{ .channels = 1, .height = 1, .width = 20 });
    var layer = layer_random(fixture, random, .{ .height = 20, .width = 24 * 5 });

    layer.activation = .tanh;

    linear_grouped(&layer, &.{
        .groups = 4,
        .input = input.data,
        .output = output.data,
        .residual = residual.data,
    });

    for (output.data, 0..) |value, index| {
        const group = @divFloor(index, 5);
        var sum: f64 = layer.bias.?[index];

        for (0..6) |row| {
            const weight = layer.weights[(group * 6 + row) * 5 + index % 5];

            sum += input.data[group * 6 + row] * weight;
        }

        try testing.expectApproxEqAbs(std.math.tanh(sum) + residual.data[index], value, 1e-6);
    }
}

test "a history keeps the newest frames in arrival order" {
    var storage: [2 * 3 * 4]f32 = @splat(0);
    var frame: [2 * 4]f32 = undefined;
    const history = Tensor.init(&storage, .{ .channels = 2, .height = 3, .width = 4 });

    for (1..5) |step| {
        for (&frame, 0..) |*value, index| {
            value.* = @floatFromInt(step * 100 + index);
        }

        history_push(&history, &frame);
    }

    for (storage, 0..) |value, index| {
        const channel = @divFloor(index, 12);
        const row = @divFloor(index % 12, 4);
        const expected: f32 = @floatFromInt((row + 2) * 100 + channel * 4 + index % 4);

        try testing.expectEqual(expected, value);
    }
}

test "a transpose applied twice returns the original matrix" {
    var source: [6 * 5]f32 = undefined;
    var middle: [6 * 5]f32 = undefined;
    var result: [6 * 5]f32 = undefined;

    for (&source, 0..) |*value, index| {
        value.* = @floatFromInt(index);
    }

    const matrix = Tensor.init(&source, .{ .channels = 6, .height = 1, .width = 5 });
    const transposed = Tensor.init(&middle, .{ .channels = 5, .height = 1, .width = 6 });

    transpose(&matrix, &middle);
    transpose(&transposed, &result);

    try testing.expectEqual(source[2 * 5 + 3], middle[3 * 6 + 2]);
    try testing.expectEqualSlices(f32, &source, &result);
}

test "layer norm matches the definition in double precision and ignores shift and scale" {
    var prng = std.Random.DefaultPrng.init(0x1a7e);
    const random = prng.random();
    const shape: Tensor.Shape = .{ .channels = 5, .height = 1, .width = 64 };
    var source: [5 * 64]f32 = undefined;
    var moved: [source.len]f32 = undefined;
    var output: [source.len]f32 = undefined;
    var output_moved: [source.len]f32 = undefined;
    var gamma: [64]f32 = undefined;

    for (&source, &moved) |*value, *shifted| {
        value.* = random.floatNorm(f32) * 3 + 1;
        shifted.* = value.* * 4 - 7;
    }

    for (&gamma) |*value| {
        value.* = random.float(f32) * 2 - 0.5;
    }

    const normalization: Normalization = .{ .beta = null, .epsilon = 1e-6, .gamma = &gamma };

    layer_norm(&Tensor.init(&source, shape), &output, &normalization);
    layer_norm(&Tensor.init(&moved, shape), &output_moved, &normalization);

    for (0..shape.channels) |channel| {
        const row = source[channel * 64 ..][0..64];
        var sum: f64 = 0;
        var squares: f64 = 0;

        for (row) |value| {
            sum += value;
        }

        const mean = sum / 64;

        for (row) |value| {
            squares += (value - mean) * (value - mean);
        }

        const variance: f64 = squares / 64.0;
        const deviation: f64 = @sqrt(variance + 1e-6);

        for (row, gamma, output[channel * 64 ..][0..64]) |value, scale, actual| {
            const centered: f64 = value - mean;
            const expected: f64 = centered / deviation * scale;

            try testing.expectApproxEqAbs(expected, @as(f64, actual), 1e-5);
        }
    }

    for (output, output_moved) |actual, shifted| {
        try testing.expectApproxEqAbs(actual, shifted, 1e-4);
    }
}

test "rectified matches the reference convolution with a short residual and slopes" {
    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    fixture.offset = 0;

    var prng = std.Random.DefaultPrng.init(0x72656374);
    const random = prng.random();
    const input = fixture.random_take(random, .{ .channels = 5, .height = 7, .width = 9 });
    const residual = fixture.random_take(random, .{ .channels = 3, .height = 7, .width = 9 });
    const output = fixture.take(.{ .channels = 6, .height = 7, .width = 9 });
    const expected = fixture.take(output.shape);
    const rows = rectified_rows(6);
    const layer = layer_random(fixture, random, .{ .height = rows, .width = rows * 5 });
    const slopes = fixture.random_take(random, .{ .channels = 1, .height = 1, .width = rows });

    const rectifier: Rectifier = .{
        .bias = layer.bias.?,
        .residual = &residual,
        .slopes = slopes.data,
        .weights = layer.weights,
    };

    const reference: Layer = .{
        .activation = .identity,
        .bias = layer.bias.?[0..6],
        .weights = layer.weights[0 .. 6 * 5],
    };

    const geometry: Geometry = .{
        .dilation = 1,
        .groups = 1,
        .kernel = 1,
        .padding = 0,
        .stride = 1,
    };

    rectified(.{ .input = &input, .output = &output }, &rectifier, Part.whole);
    convolution(.{ .input = &input, .output = &expected }, &reference, &geometry);

    for (0..6) |channel| {
        for (expected.plane(@intCast(channel)), 0..) |*value, pixel| {
            if (channel < 3) value.* += residual.plane(@intCast(channel))[pixel];
            if (value.* < 0) value.* *= slopes.data[channel];
        }
    }

    try testing.expectEqual(@as(u32, 8), rows);

    try testing.expect(
        difference_largest(&.{ .actual = output.data, .expected = expected.data }) < 1e-5,
    );
}

test "patches followed by rectified equals the direct strided convolution" {
    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    fixture.offset = 0;

    var prng = std.Random.DefaultPrng.init(0x70617463);
    const random = prng.random();
    const input = fixture.random_take(random, .{ .channels = 3, .height = 9, .width = 11 });

    const geometry: Geometry = .{
        .dilation = 1,
        .groups = 1,
        .kernel = 3,
        .padding = 1,
        .stride = 2,
    };

    const shape: Tensor.Shape = .{
        .channels = 4,
        .height = geometry.output_extent(9),
        .width = geometry.output_extent(11),
    };

    const gathered = fixture.take(.{ .channels = 27, .height = 5, .width = 6 });
    const output = fixture.take(shape);

    try testing.expect(gathered.same_plane(shape));

    const expected = fixture.take(shape);
    const layer = layer_random(fixture, random, .{ .height = 4, .width = 4 * 27 });
    const ones = fixture.take(.{ .channels = 1, .height = 1, .width = 4 });

    ones.fill(1);

    const rectifier: Rectifier = .{
        .bias = layer.bias.?,
        .residual = null,
        .slopes = ones.data,
        .weights = layer.weights,
    };

    const reference: Layer = .{
        .activation = .identity,
        .bias = layer.bias,
        .weights = layer.weights,
    };

    const patch: Patch = .{ .kernel = 3, .origin = -1, .stride = 2 };

    patches(.{ .input = &input, .output = &gathered }, patch, Part.whole);
    rectified(.{ .input = &gathered, .output = &output }, &rectifier, Part.whole);
    convolution(.{ .input = &input, .output = &expected }, &reference, &geometry);

    try testing.expect(
        difference_largest(&.{ .actual = output.data, .expected = expected.data }) < 1e-5,
    );
}

test "a one-tap patch with an origin of one keeps the odd samples" {
    var source: [20]f32 = undefined;
    var target: [6]f32 = undefined;

    for (&source, 0..) |*value, index| {
        value.* = @floatFromInt(index);
    }

    const input = Tensor.init(&source, .{ .channels = 1, .height = 4, .width = 5 });
    const output = Tensor.init(&target, .{ .channels = 1, .height = 2, .width = 3 });
    const patch: Patch = .{ .kernel = 1, .origin = 1, .stride = 2 };

    patches(.{ .input = &input, .output = &output }, patch, Part.whole);

    try testing.expectEqualSlices(f32, &.{ 6, 8, 0, 16, 18, 0 }, &target);
}

test "max pooling keeps the largest value of each two by two window" {
    var source = [_]f32{ 1, -2, 3, 4, 0, 5, -6, 7, 8, 9, 2, 1, -1, 10, 3, 3, 0, 4, 2, 0 };
    var target: [4]f32 = undefined;
    const input = Tensor.init(&source, .{ .channels = 1, .height = 4, .width = 5 });
    const output = Tensor.init(&target, .{ .channels = 1, .height = 2, .width = 2 });

    pool_max(.{ .input = &input, .output = &output });

    try testing.expectEqualSlices(f32, &.{ 5, 8, 3, 10 }, &target);
}

test "rectified and patches split into parts equal the whole" {
    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    fixture.offset = 0;

    var prng = std.Random.DefaultPrng.init(0x70617274);
    const random = prng.random();
    const input = fixture.random_take(random, .{ .channels = 3, .height = 13, .width = 11 });
    const gathered = fixture.take(.{ .channels = 12, .height = 13, .width = 11 });
    const gathered_parts = fixture.take(gathered.shape);
    const output = fixture.take(.{ .channels = 5, .height = 13, .width = 11 });
    const output_parts = fixture.take(output.shape);
    const rows = rectified_rows(5);
    const layer = layer_random(fixture, random, .{ .height = rows, .width = rows * 12 });
    const slopes = fixture.random_take(random, .{ .channels = 1, .height = 1, .width = rows });
    const patch: Patch = .{ .kernel = 2, .origin = 0, .stride = 1 };

    const rectifier: Rectifier = .{
        .bias = layer.bias.?,
        .residual = null,
        .slopes = slopes.data,
        .weights = layer.weights,
    };

    patches(.{ .input = &input, .output = &gathered }, patch, Part.whole);
    rectified(.{ .input = &gathered, .output = &output }, &rectifier, Part.whole);

    for (0..3) |index| {
        const part: Part = .{ .count = 3, .index = @intCast(index) };

        patches(.{ .input = &input, .output = &gathered_parts }, patch, part);
    }

    for (0..3) |index| {
        const part: Part = .{ .count = 3, .index = @intCast(index) };

        rectified(.{ .input = &gathered_parts, .output = &output_parts }, &rectifier, part);
    }

    try testing.expectEqualSlices(f32, gathered.data, gathered_parts.data);
    try testing.expectEqualSlices(f32, output.data, output_parts.data);
}

test "the lane colour conversions equal the scalar conversions bit for bit" {
    var prng = std.Random.DefaultPrng.init(0x636f6c6f);
    const random = prng.random();

    for (0..64) |_| {
        var pixels: [lanes]Pixel = undefined;
        var channels: [3][lanes]f32 = undefined;
        var colors: [3][lanes]f32 = undefined;

        for (&pixels, 0..) |*pixel, index| {
            pixel.* = .{ .blue = random.int(u8), .luma = random.int(u8), .red = random.int(u8) };
            channels[0][index] = @floatFromInt(pixel.blue);
            channels[1][index] = @floatFromInt(pixel.luma);
            channels[2][index] = @floatFromInt(pixel.red);
        }

        const levels: LevelsType(lanes) = .{
            .blue = channels[0],
            .luma = channels[1],
            .red = channels[2],
        };

        const vectors = rgb_lanes(lanes, levels);
        const lane_colors = [3][lanes]f32{ vectors[0], vectors[1], vectors[2] };

        for (pixels, 0..) |pixel, index| {
            const expected = rgb_of(pixel);

            for (0..3) |channel| {
                try testing.expectEqual(expected[channel], lane_colors[channel][index]);

                colors[channel][index] = expected[channel];
            }
        }

        const bytes = pack_lanes(lanes, .{ colors[0], colors[1], colors[2] });

        for (0..@divExact(lanes, 2)) |pair| {
            const left = [3]f32{ colors[0][2 * pair], colors[1][2 * pair], colors[2][2 * pair] };

            const right = [3]f32{
                colors[0][2 * pair + 1],
                colors[1][2 * pair + 1],
                colors[2][2 * pair + 1],
            };

            const expected = pack(&.{ .left = left, .right = right });

            try testing.expectEqualSlices(u8, &expected, bytes[pair * 4 ..][0..4]);
        }
    }
}

test "a box pass over eight columns equals eight single-column passes" {
    const height: u32 = 23;
    const width: u32 = 11;
    var prng = std.Random.DefaultPrng.init(0x626f7863);
    const random = prng.random();
    var source: [height * width]f32 = undefined;
    var expected: [height * width]f32 = undefined;
    var actual: [height * width]f32 = undefined;

    for (&source) |*value| {
        value.* = random.float(f32);
    }

    const line: Line = .{ .count = height, .stride = width };

    for ([_]u32{ 1, 4, 9 }) |radius| {
        for (0..width) |column| {
            box_line(source[column..], expected[column..], line, radius);
        }

        const pass: Pass = .{ .line = line, .radius = radius };

        box_lanes(lanes, &source, &actual, pass);

        for (lanes..width) |column| {
            box_lanes(1, source[column..], actual[column..], pass);
        }

        try testing.expectEqualSlices(f32, &expected, &actual);
    }
}

test "the banded convolution matches the reference convolution for each stride" {
    const geometries = [_]Geometry{
        .{ .dilation = 1, .groups = 1, .kernel = 3, .padding = 1, .stride = 2 },
        .{ .dilation = 1, .groups = 1, .kernel = 3, .padding = 1, .stride = 1 },
        .{ .dilation = 1, .groups = 1, .kernel = 1, .padding = 0, .stride = 2 },
    };

    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    var prng = std.Random.DefaultPrng.init(0x7374656d);
    const random = prng.random();

    for (geometries) |geometry| {
        fixture.offset = 0;

        const input = fixture.random_take(random, .{ .channels = 3, .height = 11, .width = 37 });
        const kernel_area = geometry.kernel * geometry.kernel;
        const layer = layer_random(fixture, random, .{ .height = 8, .width = 8 * 3 * kernel_area });

        const shape: Tensor.Shape = .{
            .channels = 8,
            .height = geometry.output_extent(11),
            .width = geometry.output_extent(37),
        };

        const output = fixture.take(shape);
        const expected = fixture.take(shape);
        const extent: Extent = .{ .height = 11, .width = 37 };
        const size = convolution_scratch_size(3, extent, &geometry);
        const scratch = fixture.take(.{ .channels = 1, .height = 1, .width = size });
        var row: u32 = 0;

        while (row < shape.height) : (row += band_rows) {
            const stripe: Stripe = .{
                .channels = .{ .count = 8, .first = 0 },
                .rows = .{ .count = @min(band_rows, shape.height - row), .first = row },
            };

            const flow: Flow = .{ .input = &input, .output = &output };

            convolution_stripe(flow, &layer, &geometry, scratch.data, stripe);
        }

        convolution(.{ .input = &input, .output = &expected }, &layer, &geometry);

        try testing.expect(
            difference_largest(&.{ .actual = output.data, .expected = expected.data }) < 1e-5,
        );
    }
}

test "packed panels give the same pointwise and dense outputs as the row layout" {
    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    fixture.offset = 0;

    var prng = std.Random.DefaultPrng.init(0x70616e65);
    const random = prng.random();
    const shape: Tensor.Shape = .{ .channels = 5, .height = 3, .width = 19 };
    const input = fixture.random_take(random, shape);
    const output_shape: Tensor.Shape = .{ .channels = 12, .height = 3, .width = 19 };
    const rows_output = fixture.take(output_shape);
    const panels_output = fixture.take(output_shape);

    for ([_]u32{ 1, 9 }) |taps| {
        const counts: Extent = .{ .height = 12, .width = 12 * 5 * taps };
        const layer = layer_random(fixture, random, counts);
        const panels = fixture.take(.{ .channels = 1, .height = 1, .width = counts.width });

        const panel: Panel = .{
            .block = block_channels,
            .channels_input = 5,
            .channels_output = 12,
            .taps = taps,
        };

        panels_pack(layer.weights, panels.data, panel);

        for ([_]Layout{ .rows, .panels }) |layout| {
            const weights: Weights = .{
                .layout = layout,
                .values = if (layout == .rows) layer.weights else panels.data,
            };

            const target = if (layout == .rows) &rows_output else &panels_output;

            try layout_run(.{ .input = &input, .output = target }, &layer, &weights);
        }

        try testing.expectEqualSlices(f32, rows_output.data, panels_output.data);
    }
}

fn layout_run(flow: Flow, layer: *const Layer, weights: *const Weights) !void {
    assert(weights.values.len == layer.weights.len);
    assert(flow.output.shape.channels % block_channels == 0);

    const channels = flow.input.shape.channels * flow.output.shape.channels;
    const taps = @divExact(layer.weights.len, channels);

    if (taps == 1) {
        const area: Area = .{
            .channels = .{ .count = flow.output.shape.channels, .first = 0 },
            .pixels = .{ .count = flow.output.shape.plane_size(), .first = 0 },
        };

        return pointwise_area(&.{
            .area = area,
            .inputs = &.{flow.input.*},
            .layer = layer,
            .output = flow.output,
            .residual = null,
            .weights = weights,
        });
    }

    var band: [5 * 10 * 21 + lanes]f32 = undefined;
    var samples: [19]Sample = undefined;
    const segments = [_]Segment{.{ .tensor = flow.input.*, .upsampled = false }};

    const stripe: Stripe = .{
        .channels = .{ .count = flow.output.shape.channels, .first = 0 },
        .rows = .{ .count = flow.output.shape.height, .first = 0 },
    };

    const scratch: Scratch = .{ .band = &band, .part = .whole, .samples = &samples };

    dense_stripe(&segments, flow.output, layer, weights, &scratch, stripe);
}

test "the doubled row fill equals the scalar interpolation bit for bit" {
    var prng = std.Random.DefaultPrng.init(0x646f7562);
    const random = prng.random();
    var upper: [37]f32 = undefined;
    var lower: [37]f32 = undefined;
    var samples: [74]Sample = undefined;
    var line: [74]f32 = undefined;

    for (&upper, &lower) |*top, *bottom| {
        top.* = random.float(f32) * 2 - 1;
        bottom.* = random.float(f32) * 2 - 1;
    }

    for ([_]u32{ 74, 73 }) |width| {
        const axis: Axis = .{ .extent_input = 37, .extent_resized = 74, .scale = 2 };

        samples_fill(axis, samples[0..width]);

        const rows: Rows = .{
            .lower = &lower,
            .upper = &upper,
            .vertical = .{ .first = 0, .second = 0, .weight_first = 0.3, .weight_second = 0.7 },
        };

        const horizontal: Horizontal = .{
            .doubled = doubling_end(samples[0..width]),
            .samples = samples[0..width],
        };

        try testing.expect(horizontal.doubled >= width - 1);

        upsample_row(&rows, &horizontal, line[0..width]);

        for (line[0..width], samples[0..width]) |value, entry| {
            const top = interpolate(&upper, entry);
            const bottom = interpolate(&lower, entry);

            try testing.expectEqual(top * 0.3 + bottom * 0.7, value);
        }
    }
}

test "erf and GELU agree with published values of the error function" {
    const points = [_][2]f64{
        .{ 0.0, 0.0 },
        .{ 0.1, 0.1124629160182849 },
        .{ 0.5, 0.5204998778130465 },
        .{ 1.0, 0.8427007929497149 },
        .{ 1.5, 0.9661051464753108 },
        .{ 2.0, 0.9953222650189527 },
        .{ 3.0, 0.9999779095030014 },
    };

    for (points) |point| {
        const input: f32 = @floatCast(point[0]);
        const positive: [1]f32 = erf_lanes(1, @splat(input));
        const negative: [1]f32 = erf_lanes(1, @splat(-input));

        try testing.expectApproxEqAbs(point[1], @as(f64, positive[0]), 3e-7);
        try testing.expectApproxEqAbs(-point[1], @as(f64, negative[0]), 3e-7);

        const argument: f32 = @floatCast(point[0] * std.math.sqrt2);
        const expected = 0.5 * point[0] * std.math.sqrt2 * (1 + point[1]);

        try testing.expectApproxEqAbs(expected, @as(f64, activate(.gelu, argument)), 1e-6);
    }
}

test "the tanh GELU, Mish, and ReLU20 agree with their f64 definitions" {
    var value: f32 = -60;

    while (value < 60) : (value += 0.0625) {
        const wide: f64 = value;
        const inner = gelu_tanh_scale * (wide + gelu_tanh_cubic * wide * wide * wide);
        const gelu_tanh_exact = 0.5 * wide * (1 + std.math.tanh(inner));
        const mish_exact = wide * std.math.tanh(std.math.log1p(@exp(wide)));
        const relu20_exact = std.math.clamp(wide, 0, 20);
        const tolerance = 2e-7 * @max(@abs(wide), 1);

        try testing.expectApproxEqAbs(gelu_tanh_exact, activate(.gelu_tanh, value), tolerance);
        try testing.expectApproxEqAbs(mish_exact, activate(.mish, value), tolerance);
        try testing.expectApproxEqAbs(relu20_exact, activate(.relu20, value), 0);
    }
}

test "SiLU is the input times its sigmoid" {
    var value: f32 = -12;

    while (value < 12) : (value += 0.05) {
        const denominator: f64 = 1 + @exp(-@as(f64, value));
        const expected: f64 = value / denominator;

        try testing.expectApproxEqAbs(expected, @as(f64, activate(.silu, value)), 2e-6);
    }
}

const Tokens = struct {
    channels: u32,
    count: u32,
};

fn token_shape(tokens: Tokens) Tensor.Shape {
    assert(tokens.channels > 0);
    assert(tokens.count > 0);

    return .{ .channels = tokens.channels, .height = 1, .width = tokens.count };
}

const AttentionCase = struct {
    cached: u32,
    causal: bool,
    depth: u32,
    heads: u32,
    keys: u32,
    queries: u32,
};

fn attention_naive(case: *const AttentionCase, sequence: *const Sequence, expected: []f64) void {
    assert(case.heads > 0);
    assert(expected.len == case.heads * case.depth * case.queries);
    assert(sequence.queries.shape.channels == case.heads * case.depth);
    assert(sequence.keys.shape.plane_size() == case.keys);

    const queries = sequence.queries;
    const keys = sequence.keys;
    const values = sequence.values;
    const length = case.cached + case.keys;
    const scale = 1 / @sqrt(@as(f64, @floatFromInt(case.depth)));
    var scores: [64]f64 = undefined;

    for (0..case.heads) |head| {
        for (0..case.queries) |query| {
            const reach = length + query + 1;
            const limit = if (case.causal) reach - case.queries else length;
            var largest: f64 = -std.math.inf(f64);

            for (0..limit) |position| {
                var sum: f64 = 0;

                for (0..case.depth) |offset| {
                    const channel: u32 = @intCast(head * case.depth + offset);
                    const query_value: f64 = queries.plane(channel)[query];

                    const key_value: f64 = if (position < case.cached)
                        sequence.cache_keys.?.plane(channel)[position]
                    else
                        keys.plane(channel)[position - case.cached];

                    sum += query_value * key_value;
                }

                scores[position] = sum * scale;
                largest = @max(largest, scores[position]);
            }

            var total: f64 = 0;

            for (scores[0..limit]) |*score| {
                score.* = @exp(score.* - largest);
                total += score.*;
            }

            for (0..case.depth) |offset| {
                const channel: u32 = @intCast(head * case.depth + offset);
                var sum: f64 = 0;

                for (0..limit) |position| {
                    const value: f64 = if (position < case.cached)
                        sequence.cache_values.?.plane(channel)[position]
                    else
                        values.plane(channel)[position - case.cached];

                    sum += scores[position] / total * value;
                }

                expected[channel * case.queries + query] = sum;
            }
        }
    }
}

test "attention matches softmax over the concatenated cache and keys in double precision" {
    const cases = [_]AttentionCase{
        .{ .cached = 0, .causal = false, .depth = 8, .heads = 3, .keys = 21, .queries = 21 },
        .{ .cached = 0, .causal = true, .depth = 4, .heads = 2, .keys = 9, .queries = 9 },
        .{ .cached = 6, .causal = true, .depth = 5, .heads = 2, .keys = 4, .queries = 4 },
        .{ .cached = 3, .causal = false, .depth = 6, .heads = 1, .keys = 2, .queries = 7 },
    };

    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    var prng = std.Random.DefaultPrng.init(0x61747465);
    const random = prng.random();

    for (cases) |case| {
        try attention_case_check(fixture, random, &case);
    }
}

fn attention_case_check(fixture: *Fixture, random: std.Random, case: *const AttentionCase) !void {
    assert(case.heads > 0);
    assert(case.keys + case.cached <= 64);

    fixture.offset = 0;

    const channels = case.heads * case.depth;
    const plane_queries = token_shape(.{ .channels = channels, .count = case.queries });
    const plane_keys = token_shape(.{ .channels = channels, .count = case.keys });
    const queries = fixture.random_take(random, plane_queries);
    const keys = fixture.random_take(random, plane_keys);
    const values = fixture.random_take(random, plane_keys);
    const output = fixture.take(plane_queries);
    const cache_shape = token_shape(.{ .channels = channels, .count = @max(case.cached, 1) });
    const cache_keys = fixture.random_take(random, cache_shape);
    const cache_values = fixture.random_take(random, cache_shape);
    var expected: [naive_floats_max]f64 = undefined;
    var scores: [64]f32 = undefined;
    var before: [2][256]f32 = undefined;

    for (keys.data) |*value| value.* *= 3;

    @memcpy(before[0][0..cache_keys.data.len], cache_keys.data);
    @memcpy(before[1][0..cache_values.data.len], cache_values.data);

    const sequence: Sequence = .{
        .cache_keys = if (case.cached > 0) &cache_keys else null,
        .cache_values = if (case.cached > 0) &cache_values else null,
        .keys = &keys,
        .output = &output,
        .queries = &queries,
        .values = &values,
    };

    attention_naive(case, &sequence, expected[0..output.data.len]);

    const heads: Heads = .{
        .causal = case.causal,
        .count = case.heads,
        .scale = 1 / @sqrt(@as(f32, @floatFromInt(case.depth))),
    };

    attention(&sequence, heads, &scores);

    for (expected[0..output.data.len], output.data) |want, have| {
        try testing.expectApproxEqAbs(want, @as(f64, have), 2e-6);
    }

    if (case.cached == 0) return;

    attention_cache(.{ .cache = &cache_keys, .fresh = &keys });
    attention_cache(.{ .cache = &cache_values, .fresh = &values });

    const pairs = [2]Rolling{
        .{ .cache = &cache_keys, .fresh = &keys },
        .{ .cache = &cache_values, .fresh = &values },
    };

    for (pairs, &before) |rolling, *previous| {
        const history: Before = .{ .before = previous[0..rolling.cache.data.len], .case = case.* };

        try cache_rolled_expect(&history, rolling);
    }
}

const Before = struct {
    before: []const f32,
    case: AttentionCase,
};

fn cache_rolled_expect(history: *const Before, rolling: Rolling) !void {
    assert(history.before.len == rolling.cache.data.len);
    assert(history.case.cached == rolling.cache.shape.plane_size());

    const cached = history.case.cached;

    for (0..rolling.cache.shape.channels) |channel_index| {
        const channel: u32 = @intCast(channel_index);
        const old = history.before[channel * cached ..][0..cached];

        for (rolling.cache.plane(channel), 0..) |value, position| {
            const reach = position + history.case.keys;

            const want = if (reach < cached)
                old[reach]
            else
                rolling.fresh.plane(channel)[reach - cached];

            try testing.expectEqual(want, value);
        }
    }
}

test "the causal mask hides later keys so changing them leaves earlier outputs alone" {
    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    fixture.offset = 0;

    var prng = std.Random.DefaultPrng.init(0x63617573);
    const random = prng.random();
    const shape: Tensor.Shape = .{ .channels = 4, .height = 1, .width = 6 };
    const queries = fixture.random_take(random, shape);
    const keys = fixture.random_take(random, shape);
    const values = fixture.random_take(random, shape);
    const first = fixture.take(shape);
    const second = fixture.take(shape);
    const heads: Heads = .{ .causal = true, .count = 2, .scale = 0.5 };
    var scores: [6]f32 = undefined;

    const run_first: Sequence = .{
        .cache_keys = null,
        .cache_values = null,
        .keys = &keys,
        .output = &first,
        .queries = &queries,
        .values = &values,
    };

    attention(&run_first, heads, &scores);

    for (0..shape.channels) |channel| {
        keys.plane(@intCast(channel))[5] += 4;
        values.plane(@intCast(channel))[5] -= 4;
    }

    var run_second = run_first;

    run_second.output = &second;
    attention(&run_second, heads, &scores);

    for (0..shape.channels) |channel| {
        const before = first.plane(@intCast(channel));
        const after = second.plane(@intCast(channel));

        try testing.expectEqualSlices(f32, before[0..5], after[0..5]);
        try testing.expect(before[5] != after[5]);
    }
}

test "layer norm across channels matches the definition in double precision with a shift" {
    var prng = std.Random.DefaultPrng.init(0x6c6e6368);
    const random = prng.random();
    const shape: Tensor.Shape = .{ .channels = 24, .height = 3, .width = 5 };
    var source: [24 * 15]f32 = undefined;
    var output: [source.len]f32 = undefined;
    var gamma: [24]f32 = undefined;
    var beta: [24]f32 = undefined;

    for (&source) |*value| {
        value.* = random.floatNorm(f32) * 5 + 40;
    }

    for (&gamma, &beta) |*scale, *shift| {
        scale.* = random.float(f32) * 2 - 0.5;
        shift.* = random.float(f32) * 2 - 1;
    }

    const normalization: Normalization = .{ .beta = &beta, .epsilon = 1e-6, .gamma = &gamma };

    layer_norm_channels(&Tensor.init(&source, shape), &output, &normalization);

    for (0..15) |pixel| {
        var sum: f64 = 0;
        var squares: f64 = 0;

        for (0..24) |channel| sum += source[channel * 15 + pixel];

        const mean = sum / 24;

        for (0..24) |channel| {
            const centered = source[channel * 15 + pixel] - mean;

            squares += centered * centered;
        }

        const deviation = @sqrt(squares / 24 + 1e-6);

        for (0..24) |channel| {
            const centered: f64 = source[channel * 15 + pixel] - mean;
            const expected: f64 = centered / deviation * gamma[channel] + beta[channel];

            try testing.expectApproxEqAbs(expected, @as(f64, output[channel * 15 + pixel]), 2e-5);
        }
    }
}

const Scatter2 = struct {
    channels_input: u32,
    channels_output: u32,
    extent: Extent,
    input: *const Tensor,
    kernel: Kernel,
    layer: *const Layer,
};

fn naive_scatter_2d(scatter: *const Scatter2, expected: []f64) void {
    assert(expected.len == scatter.channels_output * scatter.extent.height * scatter.extent.width);
    assert(scatter.layer.bias != null);

    const kernel = scatter.kernel;
    const plane = scatter.extent.height * scatter.extent.width;
    const per_group_input = @divExact(scatter.channels_input, kernel.groups);
    const per_group_output = @divExact(scatter.channels_output, kernel.groups);
    const taps = kernel.height * kernel.width;
    const shape = scatter.input.shape;

    for (0..scatter.channels_output) |channel| {
        @memset(expected[channel * plane ..][0..plane], scatter.layer.bias.?[channel]);
    }

    for (0..scatter.channels_input * shape.plane_size()) |index| {
        const channel_input = @divFloor(index, shape.plane_size());
        const pixel = index % shape.plane_size();
        const row = @divFloor(pixel, shape.width);
        const column = pixel % shape.width;
        const value: f64 = scatter.input.data[index];
        const group = @divFloor(channel_input, per_group_input);

        for (0..per_group_output * taps) |entry| {
            const local = @divFloor(entry, taps);
            const tap_row = @divFloor(entry % taps, kernel.width);
            const tap_column = entry % kernel.width;
            const padding: i64 = kernel.padding;
            const target_row = @as(i64, @intCast(row * kernel.stride + tap_row)) - padding;
            const reach_column: i64 = @intCast(column * kernel.stride + tap_column);
            const target_column = reach_column - padding;

            if (target_row < 0) continue;
            if (target_row >= scatter.extent.height) continue;
            if (target_column < 0) continue;
            if (target_column >= scatter.extent.width) continue;

            const channel_output = group * per_group_output + local;
            const filter = (channel_input * per_group_output + local) * taps;
            const weight = scatter.layer.weights[filter + entry % taps];
            const cell: usize = @intCast(target_row * scatter.extent.width + target_column);

            expected[channel_output * plane + cell] += value * weight;
        }
    }
}

test "the two-dimensional transposed convolution matches scattering each input through the kernel" {
    const kernels = [_]Kernel{
        .{ .groups = 1, .height = 4, .padding = 0, .stride = 4, .width = 4 },
        .{ .groups = 2, .height = 3, .padding = 1, .stride = 2, .width = 3 },
        .{ .groups = 1, .height = 2, .padding = 0, .stride = 2, .width = 2 },
    };

    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    var prng = std.Random.DefaultPrng.init(0x74726132);
    const random = prng.random();

    for (kernels) |kernel| {
        fixture.offset = 0;

        const input = fixture.random_take(random, .{ .channels = 4, .height = 3, .width = 5 });

        const extent: Extent = .{
            .height = kernel.transposed_height(3),
            .width = kernel.transposed_width(5),
        };

        const shape: Tensor.Shape = .{
            .channels = 6,
            .height = extent.height,
            .width = extent.width,
        };

        const weight_count = 4 * @divExact(6, kernel.groups) * kernel.height * kernel.width;
        var layer = layer_random(fixture, random, .{ .height = 6, .width = weight_count });
        const output = fixture.take(shape);
        var expected: [2 * naive_floats_max]f64 = undefined;

        layer.activation = .identity;
        convolution_transposed(.{ .input = &input, .output = &output }, &layer, &kernel);

        const scatter: Scatter2 = .{
            .channels_input = 4,
            .channels_output = 6,
            .extent = extent,
            .input = &input,
            .kernel = kernel,
            .layer = &layer,
        };

        naive_scatter_2d(&scatter, expected[0..shape.size()]);

        for (expected[0..shape.size()], output.data) |want, have| {
            try testing.expectApproxEqAbs(want, @as(f64, have), 1e-5);
        }
    }
}

test "an align-corners resize reproduces a linear ramp exactly at the mapped positions" {
    var source: [2 * 5 * 7]f32 = undefined;
    var target: [2 * 9 * 4]f32 = undefined;
    var samples: [4]Sample = undefined;

    for (0..2) |channel| {
        for (0..5) |row| {
            for (0..7) |column| {
                const rise: f32 = @floatFromInt(row);
                const run: f32 = @floatFromInt(column);
                const lift: f32 = @floatFromInt(channel);

                source[channel * 35 + row * 7 + column] = 3 * rise - 2 * run + lift;
            }
        }
    }

    const input = Tensor.init(&source, .{ .channels = 2, .height = 5, .width = 7 });
    const output = Tensor.init(&target, .{ .channels = 2, .height = 9, .width = 4 });

    for (&samples, 0..) |*entry, index| {
        entry.* = sample_corners(.{ .extent_input = 7, .extent_resized = 4 }, @intCast(index));
    }

    const stripe: Stripe = .{
        .channels = .{ .count = 2, .first = 0 },
        .rows = .{ .count = 9, .first = 0 },
    };

    resize_corners_stripe(.{ .input = &input, .output = &output }, &samples, stripe);

    for (0..2) |channel| {
        for (0..9) |row| {
            for (0..4) |column| {
                const position_row = @as(f64, @floatFromInt(row)) * 4.0 / 8.0;
                const position_column = @as(f64, @floatFromInt(column)) * 6.0 / 3.0;
                const lift: f64 = @floatFromInt(channel);
                const expected = 3 * position_row - 2 * position_column + lift;
                const actual: f64 = target[channel * 36 + row * 4 + column];

                try testing.expectApproxEqAbs(expected, actual, 1e-5);
            }
        }
    }

    try testing.expectEqual(@as(f32, source[6]), target[3]);
    try testing.expectEqual(@as(f32, source[34]), target[35]);
}

test "a plane copy moves a span of every channel and adds its addend" {
    var source: [3 * 10]f32 = undefined;
    var target: [3 * 12]f32 = @splat(-1);
    var addend: [3 * 4]f32 = undefined;

    for (&source, 0..) |*value, index| value.* = @floatFromInt(index);
    for (&addend, 0..) |*value, index| value.* = 100 * @as(f32, @floatFromInt(index));

    const input = Tensor.init(&source, .{ .channels = 3, .height = 1, .width = 10 });
    const output = Tensor.init(&target, .{ .channels = 3, .height = 2, .width = 6 });

    plane_copy(&output, &.{
        .addend = &addend,
        .count = 4,
        .input = &input,
        .input_first = 5,
        .output_first = 7,
    });

    for (0..3) |channel| {
        for (0..12) |position| {
            const value = target[channel * 12 + position];
            const inside = position >= 7 and position < 11;

            if (inside) {
                const offset = position - 7;
                const copied = source[channel * 10 + 5 + offset];
                const extra = addend[channel * 4 + offset];

                try testing.expectEqual(copied + extra, value);
            } else {
                try testing.expectEqual(@as(f32, -1), value);
            }
        }
    }

    plane_copy(&output, &.{
        .addend = null,
        .count = 2,
        .input = null,
        .input_first = 0,
        .output_first = 0,
    });

    try testing.expectEqual(@as(f32, 0), target[12]);
    try testing.expectEqual(@as(f32, 0), target[13]);
    try testing.expectEqual(@as(f32, -1), target[14]);
}

test "the depth statistics recover the person and background disparity of two flat regions" {
    var alpha: [40]f32 = undefined;
    var depth: [40]f32 = undefined;

    for (&alpha, &depth, 0..) |*weight, *value, index| {
        const person = index < 10;

        weight.* = if (person) 1 else 0;
        value.* = if (person) 4 else 1;
    }

    const disparity = depth_sums(&.{ .alpha = &alpha, .depth = &depth }).disparity();

    try testing.expectApproxEqAbs(@as(f32, 4), disparity.person, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 1), disparity.background, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 3), disparity.gap(), 1e-6);

    try testing.expectEqual(@as(f32, 0), disparity.foreground(4));
    try testing.expectApproxEqAbs(@as(f32, 0), disparity.foreground(4 + 3 * depth_near_low), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 1), disparity.foreground(4 + 3 * depth_near_high), 1e-5);
    try testing.expectEqual(@as(f32, 1), disparity.foreground(9));

    const middle = disparity.foreground(4 + 1.5 * (depth_near_low + depth_near_high));

    try testing.expectApproxEqAbs(@as(f32, 0.5), middle, 1e-5);
    try testing.expectEqual(@as(f32, 0), disparity.far(4));
    try testing.expectEqual(@as(f32, 1), disparity.far(1));
    try testing.expectEqual(@as(f32, 1), disparity.far(0));
    try testing.expectApproxEqAbs(@as(f32, 0.5), disparity.far(2.5), 1e-6);

    const flat: Disparity = .{ .background = 2, .person = 2 };

    try testing.expectEqual(@as(f32, 0), flat.foreground(9));
    try testing.expectEqual(@as(f32, 1), flat.far(2));
}

test "a grid sample of a ramp lands on the align-corners position" {
    var plane: [6 * 9]f32 = undefined;

    for (&plane, 0..) |*value, index| {
        const row: f32 = @floatFromInt(@divFloor(index, 9));
        const column: f32 = @floatFromInt(index % 9);

        value.* = 5 * row + column;
    }

    for (0..11) |row| {
        for (0..17) |column| {
            const value = grid_sample(&plane, &.{
                .column = @intCast(column),
                .row = @intCast(row),
                .source = .{ .height = 6, .width = 9 },
                .target = .{ .height = 11, .width = 17 },
            });

            const position_row = @as(f32, @floatFromInt(row)) * 5.0 / 10.0;
            const position_column = @as(f32, @floatFromInt(column)) * 8.0 / 16.0;

            try testing.expectApproxEqAbs(5 * position_row + position_column, value, 1e-4);
        }
    }
}

fn unfold_reference(grid: []const f32, side: u32) [16][16]f32 {
    assert(side == 16);
    assert(grid.len == side * side);

    var nhwc: [16 * 16]f32 = undefined;

    @memcpy(&nhwc, grid);

    var result: [16][16]f32 = undefined;

    for (0..4) |a| {
        for (0..4) |b| {
            for (0..4) |d| {
                for (0..4) |e| {
                    const row = a * 4 + b;
                    const column = d * 4 + e;
                    const patch = a * 4 + d;
                    const within = b * 4 + e;

                    result[within][patch] = nhwc[row * side + column];
                }
            }
        }
    }

    return result;
}

const SoftmaxCells = struct {
    raw: *const [16][16]f32,
    soft: *const [16][16]f32,
};

fn patch_softmax_expect(cells: SoftmaxCells) !void {
    assert(cells.raw.len == 16);
    assert(cells.soft.len == 16);

    for (cells.raw, cells.soft) |raw, soft| {
        var largest: f64 = -std.math.inf(f64);

        for (raw) |value| largest = @max(largest, value);

        var total: f64 = 0;

        for (raw) |value| total += @exp(@as(f64, value) - largest);

        for (raw, soft) |value, result| {
            const expected = @exp(@as(f64, value) - largest) / total;

            try testing.expectApproxEqAbs(expected, @as(f64, result), 1e-6);
        }
    }
}

test "the patch operations equal softmax, sum, and gate over the model's unfolded layout" {
    var prng = std.Random.DefaultPrng.init(0x70617463);
    const random = prng.random();
    var scores: [256]f32 = undefined;
    var keys: [2 * 256]f32 = undefined;
    var values: [2 * 256]f32 = undefined;
    var context: [2 * 16]f32 = undefined;
    var gated: [2 * 256]f32 = undefined;

    for (&scores) |*value| value.* = random.float(f32) * 6 - 3;
    for (&keys, &values) |*key, *value| {
        key.* = random.float(f32) * 2 - 1;
        value.* = random.float(f32) * 2 - 1;
    }

    const unfolded_scores = unfold_reference(&scores, 16);
    const patching: Patching = .{ .height = 16, .patch = 4, .width = 16 };

    patch_softmax(&scores, patching);

    const softened = unfold_reference(&scores, 16);

    try patch_softmax_expect(.{ .raw = &unfolded_scores, .soft = &softened });

    const key_tensor = Tensor.init(&keys, .{ .channels = 2, .height = 16, .width = 16 });
    const value_tensor = Tensor.init(&values, .{ .channels = 2, .height = 16, .width = 16 });
    const context_tensor = Tensor.init(&context, .{ .channels = 2, .height = 1, .width = 16 });
    const gated_tensor = Tensor.init(&gated, .{ .channels = 2, .height = 16, .width = 16 });

    const context_request: Context = .{
        .context = &context_tensor,
        .keys = &key_tensor,
        .patch = 4,
        .scores = &scores,
    };

    const gate_request: Gate = .{
        .context = &context_tensor,
        .output = &gated_tensor,
        .patch = 4,
        .values = &value_tensor,
    };

    patch_context(&context_request);
    patch_gate(&gate_request);

    for (0..2) |channel| {
        const key_cells = unfold_reference(keys[channel * 256 ..][0..256], 16);
        const value_cells = unfold_reference(values[channel * 256 ..][0..256], 16);
        const gated_cells = unfold_reference(gated[channel * 256 ..][0..256], 16);

        for (0..16) |within| {
            var sum: f64 = 0;

            for (0..16) |patch| sum += @as(f64, softened[within][patch]) * key_cells[within][patch];

            try testing.expectApproxEqAbs(sum, @as(f64, context[channel * 16 + within]), 1e-5);

            for (0..16) |patch| {
                const expected = value_cells[within][patch] * context[channel * 16 + within];

                try testing.expectApproxEqAbs(expected, gated_cells[within][patch], 1e-6);
            }
        }
    }
}

test "the channel softmax sums to one per pixel and matches the definition" {
    var prng = std.Random.DefaultPrng.init(0x736f6674);
    const random = prng.random();
    var source: [6 * 12]f32 = undefined;
    var output: [source.len]f32 = undefined;

    for (&source) |*value| value.* = random.float(f32) * 20 - 10;

    softmax_channels(&Tensor.init(&source, .{ .channels = 6, .height = 3, .width = 4 }), &output);

    for (0..12) |pixel| {
        var total: f64 = 0;
        var exact: f64 = 0;

        for (0..6) |channel| {
            total += output[channel * 12 + pixel];
            exact += @exp(@as(f64, source[channel * 12 + pixel]));
        }

        try testing.expectApproxEqAbs(@as(f64, 1), total, 1e-5);

        for (0..6) |channel| {
            const expected = @exp(@as(f64, source[channel * 12 + pixel])) / exact;

            try testing.expectApproxEqAbs(expected, @as(f64, output[channel * 12 + pixel]), 1e-5);
        }
    }
}

test "recolouring keeps the pixel at probability zero and takes the target hue at one" {
    const original: [3]f32 = .{ 0.4, 0.3, 0.2 };
    const target: [3]f32 = .{ 0.9, 0.1, 0.5 };

    const kept = recolor_pixel(&.{ .color = original, .probability = 0, .target = target });

    try testing.expectEqual(original, kept);

    const full = recolor_pixel(&.{ .color = original, .probability = 1, .target = target });
    const ratio = full[0] / target[0];

    try testing.expectApproxEqAbs(ratio, full[1] / target[1], 1e-6);
    try testing.expectApproxEqAbs(ratio, full[2] / target[2], 1e-6);

    const scale = recolor_luma_low + recolor_luma_span * brightness_of(target);

    try testing.expectApproxEqAbs(brightness_of(original) * scale, brightness_of(full), 1e-6);

    const half = recolor_pixel(&.{ .color = original, .probability = 0.5, .target = target });

    for (half, original, full) |middle, start, end| {
        try testing.expectApproxEqAbs((start + end) / 2.0, middle, 1e-6);
    }
}

const UnfoldCase = struct {
    columns: u32,
    dilation: u32,
    kernel: u32,
    origin: i32,
    snake: bool,
    stride: u32,
};

const unfold_channels: u32 = 3;
const unfold_outputs: u32 = 4;
const unfold_width: u32 = 23;

test "unfolding then a product with the flattened weight matches a direct convolution" {
    const cases = [_]UnfoldCase{
        .{ .columns = 23, .dilation = 1, .kernel = 7, .origin = -3, .snake = false, .stride = 1 },
        .{ .columns = 23, .dilation = 3, .kernel = 7, .origin = -9, .snake = true, .stride = 1 },
        .{ .columns = 11, .dilation = 1, .kernel = 4, .origin = -1, .snake = true, .stride = 2 },
        .{ .columns = 12, .dilation = 1, .kernel = 3, .origin = -2, .snake = false, .stride = 2 },
        .{ .columns = 18, .dilation = 1, .kernel = 1, .origin = 5, .snake = false, .stride = 1 },
        .{ .columns = 6, .dilation = 1, .kernel = 10, .origin = -3, .snake = true, .stride = 5 },
    };

    const fixture = try testing.allocator.create(Fixture);
    defer testing.allocator.destroy(fixture);

    var prng = std.Random.DefaultPrng.init(0x756e666f);
    const random = prng.random();

    for (cases) |case| try unfold_case_check(fixture, random, &case);
}

fn unfold_case_check(fixture: *Fixture, random: std.Random, case: *const UnfoldCase) !void {
    assert(case.kernel > 0);
    assert(case.columns > 0);

    fixture.offset = 0;

    const rows = unfold_channels * case.kernel;
    const input_shape = token_shape(.{ .channels = unfold_channels, .count = unfold_width });
    const input = fixture.random_take(random, input_shape);
    const unfolded = fixture.take(token_shape(.{ .channels = rows, .count = case.columns }));
    const parameters = fixture.random_take(random, token_shape(.{ .channels = 2, .count = 3 }));
    const weights = fixture.random_take(random, token_shape(.{ .channels = 4, .count = rows }));
    var alpha: [unfold_channels]f32 = undefined;
    var inverse: [unfold_channels]f32 = undefined;

    for (input.data) |*value| value.* *= 4;

    const raws = parameters.data[0..unfold_channels];

    for (&alpha, &inverse, raws, 0..) |*scale, *reciprocal, raw, index| {
        const sign: f32 = if (index == 1) -1 else 1;

        scale.* = sign * (0.5 + 3 * @abs(raw));
        reciprocal.* = 1 / (scale.* + 1e-9);
    }

    const snake: ?Snake = if (case.snake) .{ .alpha = &alpha, .inverse = &inverse } else null;

    unfold(.{ .input = &input, .output = &unfolded }, &.{
        .dilation = case.dilation,
        .kernel = case.kernel,
        .origin = case.origin,
        .snake = snake,
        .stride = case.stride,
    });

    const direct: Convolved = .{ .alpha = &alpha, .case = case.*, .input = &input };

    for (0..unfold_outputs) |output_index| {
        const output: u32 = @intCast(output_index);
        const filter = weights.plane(output);

        for (0..case.columns) |column_index| {
            const column: u32 = @intCast(column_index);
            const expected = convolved_naive(&direct, filter, column);
            var actual: f64 = 0;

            for (filter, 0..) |weight, row| {
                actual += @as(f64, weight) * unfolded.plane(@intCast(row))[column];
            }

            try testing.expectApproxEqAbs(expected, actual, 2e-5);
        }
    }
}

const Convolved = struct {
    alpha: *const [unfold_channels]f32,
    case: UnfoldCase,
    input: *const Tensor,
};

fn convolved_naive(convolved: *const Convolved, filter: []const f32, column: u32) f64 {
    assert(filter.len == unfold_channels * convolved.case.kernel);
    assert(column < convolved.case.columns);

    const case = convolved.case;
    var sum: f64 = 0;

    for (0..unfold_channels) |channel| {
        for (0..case.kernel) |tap| {
            const reach = @as(i64, column) * case.stride + case.origin;
            const position = reach + @as(i64, @intCast(tap)) * case.dilation;

            if (position < 0) continue;
            if (position >= unfold_width) continue;

            const value: f64 = convolved.input.plane(@intCast(channel))[@intCast(position)];
            const alpha: f64 = convolved.alpha[channel];
            const sine = @sin(alpha * value);
            const lifted = if (case.snake) value + sine * sine / (alpha + 1e-9) else value;

            sum += filter[channel * case.kernel + tap] * lifted;
        }
    }

    assert(std.math.isFinite(sum));

    return sum;
}

const codebook_depth: u32 = 3;
const codebook_entries: u32 = 9;
const codebook_width: u32 = 2;
const codebook_pool: u32 = 2;
const codebook_columns: u32 = 7;

test "the codebook search takes the highest score, the first of equal scores, and its table row" {
    var prng = std.Random.DefaultPrng.init(0x636f6465);
    const random = prng.random();
    var ties: u32 = 0;

    for (0..64) |_| ties += try codebook_trial_check(random);

    try testing.expect(ties > 0);
}

fn codebook_trial_check(random: std.Random) !u32 {
    assert(codebook_pool > 0);
    assert(codebook_entries > 1);

    var input_data: [codebook_depth * codebook_columns * codebook_pool]f32 = undefined;
    var output_data: [codebook_width * codebook_columns]f32 = undefined;
    var scores: [codebook_depth * codebook_entries]f32 = undefined;
    var bias: [codebook_entries]f32 = undefined;
    var table: [codebook_entries * codebook_width]f32 = undefined;
    var scratch: [codebook_entries + codebook_depth]f32 = undefined;

    for (&input_data) |*value| value.* = @floatFromInt(random.intRangeAtMost(i32, -2, 2));
    for (&scores) |*value| value.* = @floatFromInt(random.intRangeAtMost(i32, -2, 2));
    for (&bias) |*value| value.* = @floatFromInt(random.intRangeAtMost(i32, -1, 1));
    for (&table, 0..) |*value, index| value.* = @floatFromInt(index);

    var ties: u32 = 0;

    const input_shape = token_shape(.{
        .channels = codebook_depth,
        .count = codebook_columns * codebook_pool,
    });

    const input = Tensor.init(&input_data, input_shape);

    const output_shape = token_shape(.{ .channels = codebook_width, .count = codebook_columns });
    const output = Tensor.init(&output_data, output_shape);

    const search: Search = .{
        .bias = &bias,
        .pool = codebook_pool,
        .scores = &scores,
        .table = &table,
    };

    codebook(.{ .input = &input, .output = &output }, &search, &scratch);

    for (0..codebook_columns) |column| {
        const lookup: CodebookLookup = .{
            .column = @intCast(column),
            .input = &input,
            .search = search,
        };

        const choice = codebook_naive(&lookup);

        ties += @intFromBool(choice.tied);

        for (0..codebook_width) |channel| {
            const want = table[choice.entry * codebook_width + channel];

            try testing.expectEqual(want, output.plane(@intCast(channel))[column]);
        }
    }

    assert(ties <= codebook_columns);

    return ties;
}

const CodebookChoice = struct {
    entry: u32,
    tied: bool,
};

const CodebookLookup = struct {
    column: u32,
    input: *const Tensor,
    search: Search,
};

fn codebook_naive(lookup: *const CodebookLookup) CodebookChoice {
    assert(lookup.column < codebook_columns);
    assert(lookup.search.pool == codebook_pool);

    var best: f64 = -std.math.inf(f64);
    var choice: CodebookChoice = .{ .entry = 0, .tied = false };

    for (0..codebook_entries) |entry| {
        var score: f64 = lookup.search.bias.?[entry];

        for (0..codebook_depth) |depth| {
            const window = lookup.input.plane(@intCast(depth))[lookup.column * codebook_pool ..];
            const mean = (@as(f64, window[0]) + window[1]) / 2;

            score += mean * lookup.search.scores[depth * codebook_entries + entry];
        }

        if (score == best) choice.tied = true;

        if (score > best) {
            best = score;
            choice = .{ .entry = @intCast(entry), .tied = false };
        }
    }

    return choice;
}

test "the rotation turns each channel pair by its angle at each position" {
    const pairs: u32 = 3;
    const positions: u32 = 16;
    const columns: u32 = 9;

    var prng = std.Random.DefaultPrng.init(0x726f7461);
    const random = prng.random();
    var data: [2 * pairs * columns]f32 = undefined;
    var original: [2 * pairs * columns]f32 = undefined;
    var cosines: [pairs * positions]f32 = undefined;
    var sines: [pairs * positions]f32 = undefined;

    for (&data) |*value| value.* = random.float(f32) * 4 - 2;

    @memcpy(&original, &data);

    for (0..pairs) |pair| {
        const frequency = 1 / std.math.pow(f64, 10000, @as(f64, @floatFromInt(2 * pair)) / 6);

        for (0..positions) |position| {
            const angle = @as(f64, @floatFromInt(position)) * frequency;

            cosines[pair * positions + position] = @floatCast(@cos(angle));
            sines[pair * positions + position] = @floatCast(@sin(angle));
        }
    }

    const tensor = Tensor.init(&data, token_shape(.{ .channels = 2 * pairs, .count = columns }));

    rotate(&tensor, &.{ .cosines = &cosines, .positions = positions, .sines = &sines });

    for (0..pairs) |pair| {
        const frequency = 1 / std.math.pow(f64, 10000, @as(f64, @floatFromInt(2 * pair)) / 6);

        for (0..columns) |column| {
            const angle = @as(f64, @floatFromInt(column)) * frequency;
            const along: f64 = original[2 * pair * columns + column];
            const across: f64 = original[(2 * pair + 1) * columns + column];
            const real = along * @cos(angle) - across * @sin(angle);
            const imaginary = across * @cos(angle) + along * @sin(angle);

            try testing.expectApproxEqAbs(real, data[2 * pair * columns + column], 1e-6);
            try testing.expectApproxEqAbs(imaginary, data[(2 * pair + 1) * columns + column], 1e-6);
        }
    }
}
