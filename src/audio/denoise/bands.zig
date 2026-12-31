const std = @import("std");

const fft = @import("fft.zig");

const Complex = fft.Complex;
const assert = std.debug.assert;

pub const Tables = struct {
    cosines: [count * count]f32,
    window: [frame_size]f32,

    pub fn init(tables: *Tables) void {
        assert(tables.window.len == frame_size);
        assert(tables.cosines.len == count * count);

        const pi: f64 = std.math.pi;

        for (&tables.window, 0..) |*value, index| {
            const position: f64 = @floatFromInt(index);
            const inner = @sin(0.5 * pi * (position + 0.5) / @as(f64, frame_size));

            value.* = @floatCast(@sin(0.5 * pi * inner * inner));
        }

        for (0..count) |row| {
            for (0..count) |column| {
                tables.cosines[row * count + column] = cosine_of(
                    .{ .column = @intCast(column), .row = @intCast(row) },
                );
            }
        }
    }

    pub fn transform(tables: *const Tables, input: *const [count]f32, output: *[count]f32) void {
        assert(input.len == count);
        assert(!std.math.isNan(input[0]));

        const scale: f64 = @sqrt(2.0 / 22.0);

        for (output, 0..) |*value, row| {
            var sum: f32 = 0;

            for (input, 0..) |element, column| {
                sum += element * tables.cosines[column * count + row];
            }

            value.* = @floatCast(@as(f64, sum) * scale);
        }
    }

    pub fn window_apply(tables: *const Tables, signal: *[window_size]f32) void {
        assert(signal.len == 2 * tables.window.len);
        assert(!std.math.isNan(tables.window[0]));

        for (tables.window, 0..) |weight, index| {
            signal[index] *= weight;
            signal[window_size - 1 - index] *= weight;
        }
    }
};

const Cell = struct {
    column: u32,
    row: u32,
};

pub const count: u32 = 22;
pub const edges = [count]u32{
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    10,
    12,
    14,
    16,
    20,
    24,
    28,
    34,
    40,
    48,
    60,
    78,
    100,
};
pub const frame_size: u32 = 480;
pub const frequency_size: u32 = frame_size + 1;
pub const shift: u5 = 2;
pub const window_size: u32 = 2 * frame_size;

comptime {
    assert(edges[count - 1] << shift < frequency_size);
    assert(frame_size == 120 << shift);
}

fn cosine_of(cell: Cell) f32 {
    assert(cell.row < count);
    assert(cell.column < count);

    const row: f64 = @floatFromInt(cell.row);
    const column: f64 = @floatFromInt(cell.column);
    const angle = (row + 0.5) * column * std.math.pi / @as(f64, count);
    const value: f32 = @floatCast(@cos(angle));
    const result: f32 = if (cell.column == 0) @floatCast(@as(f64, value) * @sqrt(0.5)) else value;

    assert(result >= -1);
    assert(result <= 1);

    return result;
}

pub fn energy(spectrum: *const [frequency_size]Complex, energies: *[count]f32) void {
    assert(spectrum.len == frequency_size);
    assert(energies.len == count);

    var sums: [count]f32 = @splat(0);

    for (0..count - 1) |band| {
        const first = edges[band] << shift;
        const width = (edges[band + 1] - edges[band]) << shift;
        const width_float: f32 = @floatFromInt(width);

        for (0..width) |offset| {
            const position: f32 = @floatFromInt(offset);
            const fraction = position / width_float;
            const bin = spectrum[first + offset];
            var power = bin.real * bin.real;

            power += bin.imaginary * bin.imaginary;
            sums[band] += (1 - fraction) * power;
            sums[band + 1] += fraction * power;
        }
    }

    sums[0] *= 2;
    sums[count - 1] *= 2;
    energies.* = sums;

    assert(!(energies[0] < 0));
}

pub const Pair = struct {
    left: *const [frequency_size]Complex,
    right: *const [frequency_size]Complex,
};

pub fn correlation(pair: Pair, correlations: *[count]f32) void {
    assert(pair.left.len == frequency_size);
    assert(correlations.len == count);

    var sums: [count]f32 = @splat(0);

    for (0..count - 1) |band| {
        const first = edges[band] << shift;
        const width = (edges[band + 1] - edges[band]) << shift;
        const width_float: f32 = @floatFromInt(width);

        for (0..width) |offset| {
            const position: f32 = @floatFromInt(offset);
            const fraction = position / width_float;
            const left = pair.left[first + offset];
            const right = pair.right[first + offset];
            var product = left.real * right.real;

            product += left.imaginary * right.imaginary;
            sums[band] += (1 - fraction) * product;
            sums[band + 1] += fraction * product;
        }
    }

    sums[0] *= 2;
    sums[count - 1] *= 2;
    correlations.* = sums;
}

pub fn interpolate(gains: *const [count]f32, bins: *[frequency_size]f32) void {
    assert(gains.len == count);
    assert(bins.len == frequency_size);

    @memset(bins, 0);

    for (0..count - 1) |band| {
        const first = edges[band] << shift;
        const width = (edges[band + 1] - edges[band]) << shift;
        const width_float: f32 = @floatFromInt(width);

        for (0..width) |offset| {
            const position: f32 = @floatFromInt(offset);
            const fraction = position / width_float;

            bins[first + offset] = (1 - fraction) * gains[band] + fraction * gains[band + 1];
        }
    }

    assert(bins[frequency_size - 1] == 0);
}

const testing = std.testing;

test "the band weights split each bin's energy without loss" {
    var spectrum: [frequency_size]Complex = undefined;
    var energies: [count]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x62616e64);
    const random = prng.random();
    var total: f64 = 0;

    for (&spectrum, 0..) |*bin, index| {
        bin.* = .{ .imaginary = random.float(f32) - 0.5, .real = random.float(f32) - 0.5 };

        if (index < edges[count - 1] << shift) {
            total += bin.real * bin.real + bin.imaginary * bin.imaginary;
        }
    }

    energy(&spectrum, &energies);

    var sum: f64 = 0;

    for (energies, 0..) |value, band| {
        const interior = band > 0 and band < count - 1;
        const weight: f64 = if (interior) 1 else 0.5;

        sum += value * weight;
    }

    try testing.expectApproxEqRel(total, sum, 1e-5);
}

test "the cosine transform preserves energy" {
    const tables = try testing.allocator.create(Tables);
    defer testing.allocator.destroy(tables);

    tables.init();

    var input: [count]f32 = undefined;
    var output: [count]f32 = undefined;
    var energy_input: f64 = 0;
    var energy_output: f64 = 0;

    for (&input, 0..) |*value, index| {
        value.* = @floatFromInt(@as(i32, @intCast(index * 7 % 11)) - 5);
        energy_input += value.* * value.*;
    }

    tables.transform(&input, &output);

    for (output) |value| {
        energy_output += value * value;
    }

    try testing.expectApproxEqRel(energy_input, energy_output, 1e-5);
}

test "the window satisfies the overlap-add reconstruction condition" {
    const tables = try testing.allocator.create(Tables);
    defer testing.allocator.destroy(tables);

    tables.init();

    for (tables.window, 0..) |value, index| {
        const mirrored = tables.window[frame_size - 1 - index];

        try testing.expectApproxEqAbs(@as(f32, 1), value * value + mirrored * mirrored, 1e-6);
    }
}

test "constant band gains interpolate to constant bins and zero above the last band" {
    const gains: [count]f32 = @splat(0.75);
    var bins: [frequency_size]f32 = undefined;

    interpolate(&gains, &bins);

    for (bins, 0..) |value, index| {
        const expected: f32 = if (index < edges[count - 1] << shift) 0.75 else 0;

        try testing.expectApproxEqAbs(expected, value, 1e-6);
    }
}
