const std = @import("std");

const assert = std.debug.assert;

pub const Complex = struct {
    imaginary: f32,
    real: f32,
};

const Stage = struct {
    radix: u32,
    span: u32,
};

const Pass = struct {
    count: u32,
    span: u32,
    step: u32,
    stride: u32,
};

const Point = struct {
    base: u32,
    span: u32,
    twiddle: u32,
};

const Rotations = struct {
    first: Complex,
    second: Complex,
};

const Factoring = struct {
    radix: u32,
    remaining: u32,
};

const Outer = struct {
    differences: Rotations,
    original: Complex,
    rotations: Rotations,
    sums: Rotations,
};

pub const points_max: u32 = 1 << 16;

pub fn FftType(comptime points: u32) type {
    comptime assert(points > 1);
    comptime assert(points <= points_max);
    comptime assert(points % 2 == 0);

    return struct {
        bitrev: [size]u16,
        twiddles: [size]Complex,

        const Fft = @This();

        pub const Workspace = struct {
            input: [size]Complex,
            output: [size]Complex,
        };

        pub const bins: u32 = @divExact(points, 2) + 1;
        pub const size: u32 = points;
        const stages = stages_factor(points);
        const stage_count = stages.len;

        comptime {
            assert(stages[stage_count - 1].span == 1);
            assert(size - 1 <= std.math.maxInt(u16));

            for (stages) |stage| {
                assert(stage.radix >= 2);
                assert(stage.radix <= 5);
            }
        }

        pub fn init(fft: *Fft) void {
            assert(stage_count > 0);
            assert(fft.twiddles.len == size);

            const circle: f64 = -2 * std.math.pi;
            const step: f64 = circle / @as(f64, size);

            for (&fft.twiddles, 0..) |*twiddle, index| {
                const phase = step * @as(f64, @floatFromInt(index));
                const imaginary: f32 = @floatCast(@sin(phase));
                const real: f32 = @floatCast(@cos(phase));

                twiddle.* = .{ .imaginary = imaginary, .real = real };
            }

            for (&fft.bitrev, 0..) |*target, index| {
                target.* = digit_reverse(@intCast(index));
            }

            assert(fft.bitrev[0] == 0);
            assert(fft.bitrev[1] == stages[0].span);
        }

        fn digit_reverse(index: u32) u16 {
            assert(index < size);
            assert(stages.len > 0);

            var remaining = index;
            var result: u32 = 0;

            for (stages) |stage| {
                result += (remaining % stage.radix) * stage.span;
                remaining = @divFloor(remaining, stage.radix);
            }

            assert(remaining == 0);
            assert(result < size);

            return @intCast(result);
        }

        pub fn forward(fft: *const Fft, input: *const [size]Complex, output: *[size]Complex) void {
            assert(@intFromPtr(input) != @intFromPtr(output));
            assert(fft.bitrev[0] == 0);

            const scale: f32 = 1.0 / @as(f32, size);

            for (input, fft.bitrev) |value, target| {
                const imaginary = scale * value.imaginary;
                const real = scale * value.real;

                output[target] = .{ .imaginary = imaginary, .real = real };
            }

            var stride: [stage_count + 1]u32 = undefined;

            stride[0] = 1;

            for (stages, 0..) |stage, index| {
                stride[index + 1] = stride[index] * stage.radix;
            }

            var stage_index: u32 = stage_count;

            while (stage_index > 0) : (stage_index -= 1) {
                const index = stage_index - 1;
                const span_next: u32 = if (index == 0) 1 else stages[index - 1].span;

                const pass: Pass = .{
                    .count = stride[index],
                    .span = stages[index].span,
                    .step = span_next,
                    .stride = stride[index],
                };

                switch (stages[index].radix) {
                    2 => fft.butterfly_two(output, pass),
                    3 => fft.butterfly_three(output, pass),
                    4 => fft.butterfly_four(output, pass),
                    5 => fft.butterfly_five(output, pass),
                    else => unreachable,
                }
            }
        }

        pub fn real_forward(
            fft: *const Fft,
            workspace: *Workspace,
            signal: *const [size]f32,
            spectrum: *[bins]Complex,
        ) void {
            assert(fft.bitrev[0] == 0);
            assert(!std.math.isNan(signal[0]));

            const scale: f32 = @floatFromInt(size);

            for (&workspace.input, signal) |*value, sample| {
                value.* = .{ .imaginary = 0, .real = sample };
            }

            fft.forward(&workspace.input, &workspace.output);

            for (spectrum, workspace.output[0..bins]) |*bin, value| {
                bin.* = .{ .imaginary = scale * value.imaginary, .real = scale * value.real };
            }

            assert(!std.math.isNan(spectrum[0].real));
        }

        pub fn real_inverse(
            fft: *const Fft,
            workspace: *Workspace,
            spectrum: *const [bins]Complex,
            signal: *[size]f32,
        ) void {
            assert(fft.bitrev[0] == 0);
            assert(!std.math.isNan(spectrum[0].real));

            @memcpy(workspace.input[0..bins], spectrum);

            for (bins..size) |index| {
                const mirror = spectrum[size - index];

                workspace.input[index] = .{ .imaginary = -mirror.imaginary, .real = mirror.real };
            }

            fft.forward(&workspace.input, &workspace.output);

            for (signal, 0..) |*sample, index| {
                sample.* = workspace.output[(size - index) % size].real;
            }

            assert(!std.math.isNan(signal[0]));
        }

        fn butterfly_two(fft: *const Fft, values: *[size]Complex, pass: Pass) void {
            assert(pass.span * 2 <= size);
            assert(pass.count * pass.span * 2 <= size);

            for (0..pass.count) |block| {
                const first = block * 2 * pass.span;

                for (0..pass.span) |offset| {
                    const base = first + offset;
                    const twiddle: u32 = @intCast(offset * pass.stride);
                    const original = values[base];
                    const rotated = fft.rotate(values[base + pass.span], twiddle);

                    values[base] = .{
                        .imaginary = original.imaginary + rotated.imaginary,
                        .real = original.real + rotated.real,
                    };

                    values[base + pass.span] = .{
                        .imaginary = original.imaginary - rotated.imaginary,
                        .real = original.real - rotated.real,
                    };
                }
            }
        }

        fn butterfly_four(fft: *const Fft, values: *[size]Complex, pass: Pass) void {
            assert(pass.span * 4 <= size);
            assert(pass.count * pass.step <= size);

            if (pass.span == 1) {
                for (0..pass.count) |block| {
                    butterfly_four_unit(values[block * 4 ..][0..4]);
                }

                return;
            }

            for (0..pass.count) |block| {
                const first = block * pass.step;

                for (0..pass.span) |offset| {
                    const point: Point = .{
                        .base = @intCast(first + offset),
                        .span = pass.span,
                        .twiddle = @intCast(offset * pass.stride),
                    };

                    fft.butterfly_four_point(values, point);
                }
            }
        }

        fn butterfly_four_point(fft: *const Fft, values: *[size]Complex, point: Point) void {
            assert(point.base + 3 * point.span < size);
            assert(point.twiddle * 3 < size);

            const span = point.span;
            const base = point.base;
            const first = fft.rotate(values[base + span], point.twiddle);
            const second = fft.rotate(values[base + 2 * span], 2 * point.twiddle);
            const third = fft.rotate(values[base + 3 * span], 3 * point.twiddle);

            const five: Complex = .{
                .imaginary = values[base].imaginary - second.imaginary,
                .real = values[base].real - second.real,
            };

            values[base].imaginary += second.imaginary;
            values[base].real += second.real;

            const three: Complex = .{
                .imaginary = first.imaginary + third.imaginary,
                .real = first.real + third.real,
            };

            const four: Complex = .{
                .imaginary = first.imaginary - third.imaginary,
                .real = first.real - third.real,
            };

            values[base + 2 * span] = .{
                .imaginary = values[base].imaginary - three.imaginary,
                .real = values[base].real - three.real,
            };

            values[base].imaginary += three.imaginary;
            values[base].real += three.real;

            values[base + span] = .{
                .imaginary = five.imaginary - four.real,
                .real = five.real + four.imaginary,
            };

            values[base + 3 * span] = .{
                .imaginary = five.imaginary + four.real,
                .real = five.real - four.imaginary,
            };
        }

        fn rotate(fft: *const Fft, value: Complex, twiddle: u32) Complex {
            assert(twiddle < size);
            assert(!std.math.isNan(value.real));

            const factor = fft.twiddles[twiddle];

            return .{
                .imaginary = value.real * factor.imaginary + value.imaginary * factor.real,
                .real = value.real * factor.real - value.imaginary * factor.imaginary,
            };
        }

        fn butterfly_three(fft: *const Fft, values: *[size]Complex, pass: Pass) void {
            assert(pass.span * 3 <= size);
            assert(pass.stride * pass.span < size);

            const rotation = fft.twiddles[pass.stride * pass.span].imaginary;

            for (0..pass.count) |block| {
                const first = block * pass.step;

                for (0..pass.span) |offset| {
                    const point: Point = .{
                        .base = @intCast(first + offset),
                        .span = pass.span,
                        .twiddle = @intCast(offset * pass.stride),
                    };

                    fft.butterfly_three_point(values, point, rotation);
                }
            }
        }

        fn butterfly_three_point(
            fft: *const Fft,
            values: *[size]Complex,
            point: Point,
            rotation: f32,
        ) void {
            assert(point.base + 2 * point.span < size);
            assert(rotation < 0);

            const span = point.span;
            const base = point.base;
            const one = fft.rotate(values[base + span], point.twiddle);
            const two = fft.rotate(values[base + 2 * span], 2 * point.twiddle);

            const three: Complex = .{
                .imaginary = one.imaginary + two.imaginary,
                .real = one.real + two.real,
            };

            const difference: Complex = .{
                .imaginary = one.imaginary - two.imaginary,
                .real = one.real - two.real,
            };

            const half: f32 = 0.5;

            const middle: Complex = .{
                .imaginary = values[base].imaginary - three.imaginary * half,
                .real = values[base].real - three.real * half,
            };

            const zero: Complex = .{
                .imaginary = difference.imaginary * rotation,
                .real = difference.real * rotation,
            };

            values[base].imaginary += three.imaginary;
            values[base].real += three.real;

            values[base + 2 * span] = .{
                .imaginary = middle.imaginary - zero.real,
                .real = middle.real + zero.imaginary,
            };

            values[base + span] = .{
                .imaginary = middle.imaginary + zero.real,
                .real = middle.real - zero.imaginary,
            };
        }

        fn butterfly_five(fft: *const Fft, values: *[size]Complex, pass: Pass) void {
            assert(pass.span * 5 <= size);
            assert(pass.stride * 2 * pass.span < size);

            const rotations: Rotations = .{
                .first = fft.twiddles[pass.stride * pass.span],
                .second = fft.twiddles[pass.stride * 2 * pass.span],
            };

            for (0..pass.count) |block| {
                const first = block * pass.step;

                for (0..pass.span) |offset| {
                    const point: Point = .{
                        .base = @intCast(first + offset),
                        .span = pass.span,
                        .twiddle = @intCast(offset * pass.stride),
                    };

                    fft.butterfly_five_point(values, point, rotations);
                }
            }
        }

        fn butterfly_five_point(
            fft: *const Fft,
            values: *[size]Complex,
            point: Point,
            rotations: Rotations,
        ) void {
            assert(point.base + 4 * point.span < size);
            assert(@abs(rotations.first.real) <= 1);

            const span = point.span;
            const base = point.base;
            const original = values[base];
            const one = fft.rotate(values[base + span], point.twiddle);
            const two = fft.rotate(values[base + 2 * span], 2 * point.twiddle);
            const three = fft.rotate(values[base + 3 * span], 3 * point.twiddle);
            const four = fft.rotate(values[base + 4 * span], 4 * point.twiddle);

            const seven: Complex = .{
                .imaginary = one.imaginary + four.imaginary,
                .real = one.real + four.real,
            };

            const ten: Complex = .{
                .imaginary = one.imaginary - four.imaginary,
                .real = one.real - four.real,
            };

            const eight: Complex = .{
                .imaginary = two.imaginary + three.imaginary,
                .real = two.real + three.real,
            };

            const nine: Complex = .{
                .imaginary = two.imaginary - three.imaginary,
                .real = two.real - three.real,
            };

            values[base].imaginary += seven.imaginary + eight.imaginary;
            values[base].real += seven.real + eight.real;

            const sums: Rotations = .{ .first = seven, .second = eight };
            const differences: Rotations = .{ .first = ten, .second = nine };

            fft.butterfly_five_outer(
                values,
                point,
                &.{
                    .original = original,
                    .rotations = rotations,
                    .sums = sums,
                    .differences = differences,
                },
            );
        }

        fn butterfly_five_outer(
            fft: *const Fft,
            values: *[size]Complex,
            point: Point,
            outer: *const Outer,
        ) void {
            assert(point.base + 4 * point.span < size);
            assert(fft.twiddles[0].real == 1);
            assert(@abs(outer.rotations.second.real) <= 1);

            const span = point.span;
            const base = point.base;
            const first = outer.rotations.first;
            const second = outer.rotations.second;
            const original = outer.original;
            const seven = outer.sums.first;
            const eight = outer.sums.second;
            const ten = outer.differences.first;
            const nine = outer.differences.second;

            const five: Complex = .{
                .imaginary = original.imaginary +
                    (seven.imaginary * first.real + eight.imaginary * second.real),
                .real = original.real + (seven.real * first.real + eight.real * second.real),
            };

            const six: Complex = .{
                .imaginary = -(ten.real * first.imaginary + nine.real * second.imaginary),
                .real = ten.imaginary * first.imaginary + nine.imaginary * second.imaginary,
            };

            values[base + span] = .{
                .imaginary = five.imaginary - six.imaginary,
                .real = five.real - six.real,
            };

            values[base + 4 * span] = .{
                .imaginary = five.imaginary + six.imaginary,
                .real = five.real + six.real,
            };

            const eleven: Complex = .{
                .imaginary = original.imaginary +
                    (seven.imaginary * second.real + eight.imaginary * first.real),
                .real = original.real + (seven.real * second.real + eight.real * first.real),
            };

            const twelve: Complex = .{
                .imaginary = ten.real * second.imaginary - nine.real * first.imaginary,
                .real = nine.imaginary * first.imaginary - ten.imaginary * second.imaginary,
            };

            values[base + 2 * span] = .{
                .imaginary = eleven.imaginary + twelve.imaginary,
                .real = eleven.real + twelve.real,
            };

            values[base + 3 * span] = .{
                .imaginary = eleven.imaginary - twelve.imaginary,
                .real = eleven.real - twelve.real,
            };
        }
    };
}

fn butterfly_four_unit(block: *[4]Complex) void {
    assert(block.len == 4);
    assert(!std.math.isNan(block[0].real));

    const zero: Complex = .{
        .imaginary = block[0].imaginary - block[2].imaginary,
        .real = block[0].real - block[2].real,
    };

    block[0].imaginary += block[2].imaginary;
    block[0].real += block[2].real;

    const sum: Complex = .{
        .imaginary = block[1].imaginary + block[3].imaginary,
        .real = block[1].real + block[3].real,
    };

    block[2] = .{
        .imaginary = block[0].imaginary - sum.imaginary,
        .real = block[0].real - sum.real,
    };

    block[0].imaginary += sum.imaginary;
    block[0].real += sum.real;

    const difference: Complex = .{
        .imaginary = block[1].imaginary - block[3].imaginary,
        .real = block[1].real - block[3].real,
    };

    block[1] = .{
        .imaginary = zero.imaginary - difference.real,
        .real = zero.real + difference.imaginary,
    };

    block[3] = .{
        .imaginary = zero.imaginary + difference.real,
        .real = zero.real - difference.imaginary,
    };
}

pub fn blend(target: []Complex, source: []const Complex, share: f32) void {
    assert(target.len == source.len);
    assert(share > 0);
    assert(share <= 1);

    const remainder = 1 - share;

    for (target, source) |*bin, origin| {
        bin.* = .{
            .imaginary = origin.imaginary * share + bin.imaginary * remainder,
            .real = origin.real * share + bin.real * remainder,
        };
    }
}

fn stages_factor(comptime count: u32) [stages_count(count)]Stage {
    comptime assert(count > 1);

    var result: [stages_count(count)]Stage = undefined;
    var remaining = count;
    var radix: u32 = 4;
    var stage: u32 = 0;

    while (remaining > 1) {
        radix = radix_next(.{ .radix = radix, .remaining = remaining });
        remaining = @divExact(remaining, radix);
        result[stage] = .{ .radix = radix, .span = 0 };
        stage += 1;
    }

    std.mem.reverse(Stage, &result);

    var span = count;

    for (&result) |*entry| {
        span = @divExact(span, entry.radix);
        entry.span = span;
    }

    assert(span == 1);

    return result;
}

fn stages_count(comptime count: u32) u32 {
    comptime assert(count > 1);

    var remaining = count;
    var radix: u32 = 4;
    var stage: u32 = 0;

    while (remaining > 1) {
        radix = radix_next(.{ .radix = radix, .remaining = remaining });
        remaining = @divExact(remaining, radix);
        stage += 1;
    }

    assert(stage > 0);

    return stage;
}

fn radix_next(comptime factoring: Factoring) u32 {
    comptime assert(factoring.remaining > 1);
    comptime assert(factoring.radix >= 2);

    const remaining = factoring.remaining;
    var candidate = factoring.radix;

    while (remaining % candidate != 0) {
        candidate = switch (candidate) {
            4 => 2,
            2 => 3,
            else => candidate + 2,
        };

        if (candidate * candidate > remaining) candidate = remaining;
    }

    assert(remaining % candidate == 0);

    return candidate;
}

const testing = std.testing;

const Fft960 = FftType(960);

fn spectrum_check(comptime Fft: type, picked: []const u32, seed: u64) !f64 {
    assert(picked.len > 0);
    assert(picked.len <= Fft.size);

    const fft = try testing.allocator.create(Fft);
    defer testing.allocator.destroy(fft);

    const buffers = try testing.allocator.create([2][Fft.size]Complex);
    defer testing.allocator.destroy(buffers);

    fft.init();

    var prng = std.Random.DefaultPrng.init(seed);
    const random = prng.random();

    for (&buffers[0]) |*value| {
        value.* = .{ .imaginary = random.float(f32) * 2 - 1, .real = random.float(f32) * 2 - 1 };
    }

    fft.forward(&buffers[0], &buffers[1]);

    var difference_max: f64 = 0;
    const scale: f64 = 1.0 / @as(f64, Fft.size);

    for (picked) |bin| {
        var real: f64 = 0;
        var imaginary: f64 = 0;

        for (buffers[0], 0..) |value, index| {
            const turn: f64 = @floatFromInt(@as(u64, bin) * index % Fft.size);
            const angle = -2 * std.math.pi * turn * scale;

            real += value.real * @cos(angle) - value.imaginary * @sin(angle);
            imaginary += value.real * @sin(angle) + value.imaginary * @cos(angle);
        }

        difference_max = @max(difference_max, @abs(real * scale - buffers[1][bin].real));
        difference_max = @max(difference_max, @abs(imaginary * scale - buffers[1][bin].imaginary));
    }

    assert(std.math.isFinite(difference_max));

    return difference_max;
}

test FftType {
    const Fft = FftType(512);

    const fft = try testing.allocator.create(Fft);
    defer testing.allocator.destroy(fft);

    const workspace = try testing.allocator.create(Fft.Workspace);
    defer testing.allocator.destroy(workspace);

    var signal: [Fft.size]f32 = @splat(0);
    var spectrum: [Fft.bins]Complex = undefined;

    fft.init();
    signal[1] = 1;
    fft.real_forward(workspace, &signal, &spectrum);

    try testing.expectApproxEqAbs(@as(f32, 1), spectrum[0].real, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -1), spectrum[Fft.bins - 1].real, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0), spectrum[128].real, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, -1), spectrum[128].imaginary, 1e-6);
}

test "the plan matches the KISS FFT factorization of 960" {
    const expected = [_]Stage{
        .{ .radix = 5, .span = 192 },
        .{ .radix = 3, .span = 64 },
        .{ .radix = 4, .span = 16 },
        .{ .radix = 4, .span = 4 },
        .{ .radix = 4, .span = 1 },
    };

    try testing.expectEqualSlices(Stage, &expected, &Fft960.stages);
}

test "a power of two factors into radix four stages after one radix two stage" {
    const expected = [_]Stage{
        .{ .radix = 2, .span = 256 },
        .{ .radix = 4, .span = 64 },
        .{ .radix = 4, .span = 16 },
        .{ .radix = 4, .span = 4 },
        .{ .radix = 4, .span = 1 },
    };

    try testing.expectEqualSlices(Stage, &expected, &FftType(512).stages);
    try testing.expectEqual(@as(usize, 4), FftType(256).stages.len);
    try testing.expectEqual(@as(usize, 8), FftType(32768).stages.len);
}

test "the transform matches a direct discrete Fourier transform" {
    const picked = [_]u32{ 0, 1, 7, 160, 479, 480, 481, 959 };
    const difference_max = try spectrum_check(Fft960, &picked, 0x66667474);

    try testing.expect(difference_max < 1e-6);
}

test "every bin of the 512 and 256 point transforms matches a direct transform" {
    var picked: [512]u32 = undefined;

    for (&picked, 0..) |*bin, index| bin.* = @intCast(index);

    const wide = try spectrum_check(FftType(512), &picked, 0x353132);
    const narrow = try spectrum_check(FftType(256), picked[0..256], 0x323536);

    try testing.expect(wide < 1e-6);
    try testing.expect(narrow < 1e-6);
}

test "the 32768 point transform matches a direct transform at scattered bins" {
    const picked = [_]u32{ 0, 1, 2, 3, 255, 4096, 12345, 16383, 16384, 16385, 30000, 32767 };
    const difference_max = try spectrum_check(FftType(32768), &picked, 0x3332373638);

    try testing.expect(difference_max < 1e-6);
}

test "a real signal survives the real transform and its inverse" {
    const Fft = FftType(256);

    const fft = try testing.allocator.create(Fft);
    defer testing.allocator.destroy(fft);

    const workspace = try testing.allocator.create(Fft.Workspace);
    defer testing.allocator.destroy(workspace);

    var prng = std.Random.DefaultPrng.init(0x7265616c);
    const random = prng.random();
    var signal: [Fft.size]f32 = undefined;
    var spectrum: [Fft.bins]Complex = undefined;
    var restored: [Fft.size]f32 = undefined;

    fft.init();

    for (&signal) |*sample| sample.* = random.float(f32) * 2 - 1;

    fft.real_forward(workspace, &signal, &spectrum);
    fft.real_inverse(workspace, &spectrum, &restored);

    for (signal, restored) |expected, actual| {
        try testing.expectApproxEqAbs(expected, actual, 1e-6);
    }

    var energy_time: f64 = 0;
    var energy_frequency: f64 = 0;

    for (signal) |sample| energy_time += sample * sample;

    for (spectrum[1 .. Fft.bins - 1]) |bin| {
        energy_frequency += 2 * (bin.real * bin.real + bin.imaginary * bin.imaginary);
    }

    for ([_]Complex{ spectrum[0], spectrum[Fft.bins - 1] }) |bin| {
        energy_frequency += bin.real * bin.real + bin.imaginary * bin.imaginary;
    }

    try testing.expectApproxEqRel(energy_time, energy_frequency / Fft.size, 1e-5);
}

test "digit reversal is a permutation" {
    const fft = try testing.allocator.create(Fft960);
    defer testing.allocator.destroy(fft);

    fft.init();

    var seen: [Fft960.size]bool = @splat(false);

    for (fft.bitrev) |target| {
        try testing.expect(!seen[target]);

        seen[target] = true;
    }
}
