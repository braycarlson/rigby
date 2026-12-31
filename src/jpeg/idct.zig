const std = @import("std");

const assert = std.debug.assert;

pub const Block = [coefficient_count]i32;
pub const Multipliers = [coefficient_count]f32;
pub const Quantization = [coefficient_count]u16;
const Lanes = @Vector(block_size, f32);
const Levels = @Vector(block_size, u8);
const Mask = @Vector(block_size, i32);
pub const block_size: u32 = 8;
pub const coefficient_count: u32 = block_size * block_size;
pub const coefficient_magnitude_max: i32 = 1 << 30;
const level_max: f32 = 255.0;
const level_shift: f32 = 128.5;
pub const zigzag_natural = zigzag_build();
pub const zigzag_transposed = transposed_build();
const scale_factors = scale_factors_build();
const lanes_ceiling: Lanes = @splat(level_max);
const lanes_floor: Lanes = @splat(0.0);
const lanes_shift: Lanes = @splat(level_shift);
const rotation_common: Lanes = @splat(1.847759065);
const rotation_difference: Lanes = @splat(1.082392200);
const rotation_sum: Lanes = @splat(-2.613125930);
const sqrt2: Lanes = @splat(1.414213562);

comptime {
    assert(coefficient_count == 64);
    assert(zigzag_natural[coefficient_count - 1] == coefficient_count - 1);
    assert(zigzag_transposed[2] == 1);
    assert(scale_factors[0] == 1.0);
}

pub fn multipliers_of(quantization: *const Quantization) Multipliers {
    assert(quantization.len == coefficient_count);
    assert(std.mem.findScalar(u16, quantization, 0) == null);

    var multipliers: Multipliers = undefined;

    for (quantization, zigzag_transposed) |value, transposed| {
        const horizontal = scale_factors[@divFloor(transposed, block_size)];
        const vertical = scale_factors[transposed % block_size];
        const scale = horizontal * vertical / @as(f64, block_size);

        multipliers[transposed] = @floatCast(@as(f64, @floatFromInt(value)) * scale);
    }

    assert(multipliers[0] > 0.0);

    return multipliers;
}

pub fn transform(
    block: *const Block,
    multipliers: *const Multipliers,
    samples: []u8,
    comptime stride: u32,
) void {
    comptime assert(stride >= block_size);
    assert(samples.len >= (block_size - 1) * stride + block_size);
    assert(multipliers[0] > 0.0);

    var lanes: [block_size]Lanes = undefined;

    inline for (0..block_size) |row| {
        const coefficients: @Vector(block_size, i32) = block[row * block_size ..][0..block_size].*;
        const scale: Lanes = multipliers[row * block_size ..][0..block_size].*;

        lanes[row] = @as(Lanes, @floatFromInt(coefficients)) * scale;
    }

    pass(&lanes);
    transpose(&lanes);
    pass(&lanes);

    inline for (0..block_size) |row| {
        const clamped = @min(@max(lanes[row] + lanes_shift, lanes_floor), lanes_ceiling);
        const levels: Levels = @intFromFloat(clamped);

        samples[row * stride ..][0..block_size].* = levels;
    }
}

pub fn transform_constant(
    coefficient: i32,
    multiplier: f32,
    samples: []u8,
    comptime stride: u32,
) void {
    comptime assert(stride >= block_size);
    assert(coefficient >= -coefficient_magnitude_max);
    assert(coefficient <= coefficient_magnitude_max);
    assert(multiplier > 0.0);
    assert(samples.len >= (block_size - 1) * stride + block_size);

    const shifted = @as(f32, @floatFromInt(coefficient)) * multiplier + level_shift;
    const level: u8 = @intFromFloat(@min(@max(shifted, 0.0), level_max));
    const row: Levels = @splat(level);

    inline for (0..block_size) |index| {
        samples[index * stride ..][0..block_size].* = row;
    }
}

fn pass(lanes: *[block_size]Lanes) void {
    assert(lanes.len == block_size);

    const even_sum_04 = lanes[0] + lanes[4];
    const even_difference_04 = lanes[0] - lanes[4];
    const even_sum_26 = lanes[2] + lanes[6];
    const even_rotation_26 = (lanes[2] - lanes[6]) * sqrt2 - even_sum_26;
    const even_0 = even_sum_04 + even_sum_26;
    const even_1 = even_difference_04 + even_rotation_26;
    const even_2 = even_difference_04 - even_rotation_26;
    const even_3 = even_sum_04 - even_sum_26;
    const odd_sum_35 = lanes[5] + lanes[3];
    const odd_difference_35 = lanes[5] - lanes[3];
    const odd_sum_17 = lanes[1] + lanes[7];
    const odd_difference_17 = lanes[1] - lanes[7];
    const odd_common = (odd_difference_35 + odd_difference_17) * rotation_common;
    const odd_7 = odd_sum_17 + odd_sum_35;
    const odd_6 = odd_difference_35 * rotation_sum + odd_common - odd_7;
    const odd_5 = (odd_sum_17 - odd_sum_35) * sqrt2 - odd_6;
    const odd_4 = odd_difference_17 * rotation_difference - odd_common + odd_5;

    lanes[0] = even_0 + odd_7;
    lanes[1] = even_1 + odd_6;
    lanes[2] = even_2 + odd_5;
    lanes[3] = even_3 - odd_4;
    lanes[4] = even_3 + odd_4;
    lanes[5] = even_2 - odd_5;
    lanes[6] = even_1 - odd_6;
    lanes[7] = even_0 - odd_7;

    assert(lanes.len == block_size);
}

fn transpose(lanes: *[block_size]Lanes) void {
    assert(lanes.len == block_size);

    inline for (.{ 1, 2, 4 }) |distance| {
        const low = comptime mask_build(.{ .distance = distance, .high = false });
        const high = comptime mask_build(.{ .distance = distance, .high = true });

        inline for (0..block_size) |row| {
            if (row & distance == 0) {
                const first = lanes[row];
                const second = lanes[row + distance];

                lanes[row] = @shuffle(f32, first, second, low);
                lanes[row + distance] = @shuffle(f32, first, second, high);
            }
        }
    }

    assert(lanes.len == block_size);
}

const MaskOptions = struct {
    distance: u32,
    high: bool,
};

fn mask_build(options: MaskOptions) Mask {
    assert(std.math.isPowerOfTwo(options.distance));
    assert(options.distance < block_size);

    var mask: [block_size]i32 = undefined;

    for (0..block_size) |column| {
        const offset: i32 = @intCast(column);
        const distance: i32 = @intCast(options.distance);
        const from_second = column & options.distance != 0;

        if (options.high) {
            mask[column] = if (from_second) ~offset else offset + distance;
        } else {
            mask[column] = if (from_second) ~(offset - distance) else offset;
        }
    }

    return mask;
}

fn zigzag_build() [coefficient_count]u8 {
    var order: [coefficient_count]u8 = undefined;
    var index: u32 = 0;

    assert(order.len == coefficient_count);

    for (0..2 * block_size - 1) |diagonal| {
        const low = if (diagonal < block_size) 0 else diagonal - (block_size - 1);
        const high = if (diagonal < block_size) diagonal else block_size - 1;

        for (0..high - low + 1) |step| {
            const row = if (diagonal % 2 == 0) high - step else low + step;

            order[index] = @intCast(row * block_size + diagonal - row);
            index += 1;
        }
    }

    assert(index == coefficient_count);

    return order;
}

fn transposed_build() [coefficient_count]u8 {
    var order: [coefficient_count]u8 = undefined;

    assert(zigzag_natural[0] == 0);

    for (zigzag_natural, 0..) |natural, index| {
        order[index] = natural % block_size * block_size + @divFloor(natural, block_size);
    }

    assert(order[0] == 0);

    return order;
}

fn scale_factors_build() [block_size]f64 {
    var factors: [block_size]f64 = undefined;

    factors[0] = 1.0;

    for (1..block_size) |index| {
        const angle = @as(f64, @floatFromInt(index)) * std.math.pi / 16.0;

        factors[index] = @sqrt(2.0) * @cos(angle);
    }

    assert(factors[0] == 1.0);
    assert(factors[block_size - 1] > 0.0);

    return factors;
}

const testing = std.testing;

const Reference = struct {
    block: *const Block,
    quantization: *const Quantization,
};

fn reference_transform(reference: Reference, samples: *[coefficient_count]u8) void {
    assert(reference.block.len == coefficient_count);
    assert(samples.len == coefficient_count);

    for (0..block_size * block_size) |sample| {
        var sum: f64 = 0.0;

        for (0..coefficient_count) |frequency| {
            sum += reference_term(reference, .{
                .frequency = @intCast(frequency),
                .sample = @intCast(sample),
            });
        }

        const level = @round(sum / 4.0 + 128.0);

        samples[sample] = @intFromFloat(std.math.clamp(level, 0.0, 255.0));
    }
}

const Term = struct {
    frequency: u32,
    sample: u32,
};

fn reference_term(reference: Reference, term: Term) f64 {
    assert(term.frequency < coefficient_count);
    assert(term.sample < coefficient_count);

    const horizontal = term.frequency % block_size;
    const vertical = @divFloor(term.frequency, block_size);
    const column = term.sample % block_size;
    const row = @divFloor(term.sample, block_size);
    const zigzag = std.mem.findScalar(u8, &zigzag_natural, @intCast(term.frequency)).?;
    const coefficient: f64 = @floatFromInt(reference.block[horizontal * block_size + vertical]);
    const quantized: f64 = @floatFromInt(reference.quantization[zigzag]);
    const scale_horizontal: f64 = if (horizontal == 0) std.math.sqrt1_2 else 1.0;
    const scale_vertical: f64 = if (vertical == 0) std.math.sqrt1_2 else 1.0;
    const angle_horizontal: f64 = @floatFromInt((2 * column + 1) * horizontal);
    const angle_vertical: f64 = @floatFromInt((2 * row + 1) * vertical);
    const cosine_horizontal = @cos(angle_horizontal * std.math.pi / 16.0);
    const cosine_vertical = @cos(angle_vertical * std.math.pi / 16.0);
    const scale = scale_horizontal * scale_vertical * cosine_horizontal * cosine_vertical;
    const contribution = scale * coefficient * quantized;

    assert(@abs(contribution) <= @abs(coefficient * quantized));

    return contribution;
}

test "zigzag order matches Figure A.6 of ITU T.81" {
    const expected = [coefficient_count]u8{
        0,  1,  8,  16, 9,  2,  3,  10, 17, 24, 32, 25, 18, 11, 4,  5,
        12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6,  7,  14, 21, 28,
        35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    };

    try testing.expectEqualSlices(u8, &expected, &zigzag_natural);
}

test "transform agrees with the direct inverse DCT within one level" {
    var prng = std.Random.DefaultPrng.init(0x1DC7);
    const random = prng.random();
    var quantization: Quantization = undefined;

    for (0..200) |trial| {
        var block: Block = @splat(0);
        const dense = trial % 2 == 0;

        for (&quantization) |*value| value.* = random.intRangeAtMost(u16, 1, 40);

        for (&block, 0..) |*coefficient, index| {
            const filled = if (dense) true else index < 6;

            if (filled) coefficient.* = random.intRangeAtMost(i32, -60, 60);
        }

        block[0] = random.intRangeAtMost(i32, -64, 64);

        const multipliers = multipliers_of(&quantization);
        var actual: [coefficient_count]u8 = undefined;
        var expected: [coefficient_count]u8 = undefined;

        transform(&block, &multipliers, &actual, block_size);
        reference_transform(.{ .block = &block, .quantization = &quantization }, &expected);

        for (actual, expected) |level_actual, level_expected| {
            const difference = @abs(@as(i32, level_actual) - @as(i32, level_expected));

            try testing.expect(difference <= 1);
        }
    }
}

test "transform_constant equals transform for a block with only a DC coefficient" {
    var quantization: Quantization = @splat(1);

    for (0..64) |value| {
        quantization[0] = @intCast(value + 1);

        const multipliers = multipliers_of(&quantization);
        var block: Block = @splat(0);

        block[0] = @as(i32, @intCast(value)) * 37 - 1200;

        var full: [coefficient_count]u8 = undefined;
        var constant: [coefficient_count]u8 = undefined;

        transform(&block, &multipliers, &full, block_size);
        transform_constant(block[0], multipliers[0], &constant, block_size);

        try testing.expectEqualSlices(u8, &full, &constant);
    }
}
