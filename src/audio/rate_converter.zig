const std = @import("std");

const Resampler = @import("resampler.zig");

const assert = std.debug.assert;

pub const Rates = struct {
    input: u32,
    output: u32,

    pub fn supported(rates: Rates) bool {
        if (rates.input < rate_min) return false;
        if (rates.input > rate_max) return false;
        if (rates.output < rate_min) return false;
        if (rates.output > rate_max) return false;

        const plan: Plan = .of(rates);

        return @as(u64, plan.phases) * plan.taps <= coefficients_max;
    }
};

const Plan = struct {
    phases: u32,
    step: u32,
    taps: u32,

    fn of(rates: Rates) Plan {
        assert(rates.input >= rate_min);
        assert(rates.output >= rate_min);

        const divisor = std.math.gcd(rates.input, rates.output);
        const phases = @divExact(rates.output, divisor);
        const step = @divExact(rates.input, divisor);

        const taps = if (step <= phases)
            taps_min
        else
            std.mem.alignForward(u32, @divCeil(taps_min * step, phases), lanes);

        assert(taps >= taps_min);
        assert(taps % lanes == 0);

        return .{ .phases = phases, .step = step, .taps = taps };
    }
};

pub fn RateConverterType(comptime channels: u32) type {
    comptime assert(channels > 0);
    comptime assert(channels <= 2);

    return struct {
        coefficients: [coefficients_max]f32 align(@alignOf(Lanes)),
        phase: u32,
        plan: Plan,
        skipped: u32,
        work: [channels][taps_max - 1 + block_frames]f32,

        const RateConverter = @This();

        pub fn init(converter: *RateConverter, rates: Rates) void {
            assert(rates.supported());

            converter.phase = 0;
            converter.plan = .of(rates);
            converter.skipped = 0;

            for (&converter.work) |*plane| @memset(plane, 0);

            coefficients_design(&converter.coefficients, &converter.plan);
        }

        pub fn delay_seconds(converter: *const RateConverter, rate_input: u32) f64 {
            assert(rate_input >= rate_min);
            assert(converter.plan.taps <= taps_max);

            const span = @as(u64, converter.plan.taps) * converter.plan.phases - 1;
            const rate = @as(u64, rate_input) * converter.plan.phases;
            const result = @as(f64, @floatFromInt(span)) / 2 / @as(f64, @floatFromInt(rate));

            assert(result > 0);

            return result;
        }

        pub fn input_frames_max(converter: *const RateConverter, output_frames: u32) u32 {
            assert(output_frames > 0);
            assert(output_frames <= frames_max);
            assert(converter.plan.phases > 0);

            const scaled = @as(u64, output_frames - 1) * converter.plan.step;
            const result: u32 = @intCast(@divFloor(scaled, converter.plan.phases));

            assert(converter.output_frames_max(result) <= output_frames);

            return result;
        }

        pub fn output_frames_max(converter: *const RateConverter, input_frames: u32) u32 {
            assert(input_frames <= frames_max);
            assert(converter.plan.step > 0);
            assert(converter.plan.phases > 0);

            const scaled = @as(u64, input_frames) * converter.plan.phases;
            const result: u32 = @intCast(@divCeil(scaled, converter.plan.step) + 1);

            assert(result > 0);

            return result;
        }

        pub fn convert(converter: *RateConverter, input: []const f32, output: []f32) u32 {
            assert(input.len % channels == 0);
            assert(input.len <= frames_max);

            const input_frames: u32 = @intCast(@divExact(input.len, channels));

            assert(output.len >= converter.output_frames_max(input_frames) * channels);

            var taken: u32 = 0;
            var written: u32 = 0;

            while (taken < input_frames) {
                const frames = @min(block_frames, input_frames - taken);

                converter.block_load(input[taken * channels ..][0 .. frames * channels]);
                written += converter.block_convert(frames, output[written * channels ..]);
                converter.block_shift(frames);

                taken += frames;
            }

            assert(taken == input_frames);
            assert(written <= converter.output_frames_max(input_frames));

            return written;
        }

        fn block_load(converter: *RateConverter, input: []const f32) void {
            assert(input.len % channels == 0);
            assert(input.len <= block_frames * channels);

            const frames = @divExact(input.len, channels);
            const history = converter.plan.taps - 1;

            for (&converter.work, 0..) |*plane, channel| {
                for (plane[history..][0..frames], 0..) |*sample, frame| {
                    sample.* = input[frame * channels + channel];
                }
            }
        }

        fn block_convert(converter: *RateConverter, frames: u32, output: []f32) u32 {
            assert(frames <= block_frames);
            assert(converter.phase < converter.plan.phases);
            assert(output.len >= channels);

            const plan = converter.plan;
            var frame = converter.skipped;
            var written: u32 = 0;

            while (frame < frames) : (written += 1) {
                const first = converter.phase * plan.taps;

                const filter: []const Lanes = @ptrCast(
                    @alignCast(converter.coefficients[first..][0..plan.taps]),
                );

                for (&converter.work, 0..) |*plane, channel| {
                    const window = plane[frame..][0..plan.taps];

                    output[written * channels + channel] = dot(filter, window);
                }

                converter.phase += plan.step;
                frame += @divFloor(converter.phase, plan.phases);
                converter.phase %= plan.phases;
            }

            converter.skipped = frame - frames;

            assert(written * channels <= output.len);

            return written;
        }

        fn block_shift(converter: *RateConverter, frames: u32) void {
            assert(frames <= block_frames);
            assert(converter.plan.taps <= taps_max);

            const history = converter.plan.taps - 1;

            for (&converter.work) |*plane| {
                @memmove(plane[0..history], plane[frames..][0..history]);
            }
        }
    };
}

const Lanes = @Vector(lanes, f32);

pub const rate_max: u32 = 384_000;
pub const rate_min: u32 = 8000;
const beta: f64 = 8.96;
const block_frames: u32 = 1024;
const coefficients_max: u32 = 1 << 16;
const cutoff: f64 = 0.94;
const frames_max: u32 = 1 << 24;
const lanes: u32 = 8;
const taps_max: u32 = taps_min * @divExact(rate_max, 48000);
const taps_min: u32 = 96;

comptime {
    assert(taps_min % lanes == 0);
    assert(taps_max % lanes == 0);
    assert(cutoff < 1);
    assert(frames_max * @divExact(rate_max, rate_min) < std.math.maxInt(u32));
}

fn coefficients_design(coefficients: *[coefficients_max]f32, plan: *const Plan) void {
    assert(plan.phases * plan.taps <= coefficients_max);
    assert(plan.taps <= taps_max);

    const count = plan.phases * plan.taps;
    const center = @as(f64, @floatFromInt(count - 1)) / 2;
    const band = cutoff / @as(f64, @floatFromInt(@max(plan.phases, plan.step)));
    const normalizer: f64 = Resampler.bessel(beta);

    for (0..plan.phases) |phase| {
        const filter = coefficients[phase * plan.taps ..][0..plan.taps];
        var sum: f64 = 0;

        for (filter, 0..) |*coefficient, back| {
            const index = phase + (plan.taps - 1 - back) * plan.phases;
            const position = @as(f64, @floatFromInt(index)) - center;
            const fraction = position / center;
            const window: f64 = Resampler.bessel(beta * @sqrt(@max(0, 1 - fraction * fraction)));
            const value: f64 = Resampler.sinc(band * position) * window / normalizer;

            coefficient.* = @floatCast(value);
            sum += value;
        }

        assert(sum > 0);

        for (filter) |*coefficient| coefficient.* = @floatCast(coefficient.* / sum);
    }
}

fn dot(filter: []const Lanes, window: []const f32) f32 {
    assert(filter.len > 0);
    assert(window.len == filter.len * lanes);

    var sum: Lanes = @splat(0);

    for (filter, 0..) |coefficients, index| {
        const samples: Lanes = window[index * lanes ..][0..lanes].*;

        sum += coefficients * samples;
    }

    return @reduce(.Add, sum);
}

const testing = std.testing;

const Mono = RateConverterType(1);
const Stereo = RateConverterType(2);

const test_rates = [_]u32{
    8000,
    11025,
    16000,
    22050,
    32000,
    44100,
    48000,
    88200,
    96000,
    176400,
    192000,
    352800,
    384000,
};

const Tone = struct {
    frequency: f64,
    rate: u32,

    fn at(tone: Tone, position: f64) f32 {
        assert(tone.frequency > 0);
        assert(tone.rate >= rate_min);

        const turns = position * tone.frequency / @as(f64, @floatFromInt(tone.rate));
        const result: f32 = @floatCast(0.5 * @sin(2 * std.math.pi * turns));

        assert(@abs(result) <= 0.5);

        return result;
    }

    fn fill(tone: Tone, samples: []f32) void {
        assert(samples.len > 0);
        assert(tone.frequency > 0);

        for (samples, 0..) |*sample, index| sample.* = tone.at(@floatFromInt(index));
    }
};

fn decibels(ratio: f64) f64 {
    assert(ratio >= 0);

    return 20 * std.math.log10(@max(ratio, 1e-12));
}

fn error_worst(rates: Rates, frequency: f64) !f64 {
    assert(rates.supported());
    assert(frequency > 0);

    const allocator = testing.allocator;
    const converter = try allocator.create(Mono);
    defer allocator.destroy(converter);

    converter.init(rates);

    const input = try allocator.alloc(f32, rates.input / 4);
    defer allocator.free(input);

    const output = try allocator.alloc(f32, converter.output_frames_max(@intCast(input.len)));
    defer allocator.free(output);

    const source: Tone = .{ .frequency = frequency, .rate = rates.input };
    const target: Tone = .{ .frequency = frequency, .rate = rates.output };

    source.fill(input);

    const count = converter.convert(input, output);
    const delay = converter.delay_seconds(rates.input) * @as(f64, @floatFromInt(rates.output));
    const settled: usize = @intFromFloat(@ceil(2 * delay) + 1);
    var worst: f64 = 0;

    for (output[settled..count], settled..) |sample, index| {
        const expected = target.at(@as(f64, @floatFromInt(index)) - delay);

        worst = @max(worst, @abs(sample - expected));
    }

    assert(worst >= 0);

    return worst / 0.5;
}

test "a tone arrives at the new rate with the same frequency, phase, and level" {
    for (test_rates) |rate| {
        const low: f64 = @floatFromInt(@min(rate, 48000));

        for ([_]f64{ 120, 1000, 0.4 * low }) |frequency| {
            const up = try error_worst(.{ .input = rate, .output = 48000 }, frequency);
            const down = try error_worst(.{ .input = 48000, .output = rate }, frequency);

            try testing.expect(decibels(up) < -70);
            try testing.expect(decibels(down) < -70);
        }
    }
}

test "a tone the new rate cannot hold is removed instead of folded back" {
    const allocator = testing.allocator;
    const converter = try allocator.create(Mono);
    defer allocator.destroy(converter);

    for ([_]u32{ 8000, 16000, 32000, 44100 }) |rate| {
        converter.init(.{ .input = 48000, .output = rate });

        const input = try allocator.alloc(f32, 12000);
        defer allocator.free(input);

        const output = try allocator.alloc(f32, converter.output_frames_max(12000));
        defer allocator.free(output);

        const tone: Tone = .{
            .frequency = 0.51 * @as(f64, @floatFromInt(rate)),
            .rate = 48000,
        };

        tone.fill(input);

        const count = converter.convert(input, output);
        const settled = converter.output_frames_max(converter.plan.taps);
        var peak: f64 = 0;

        for (output[settled .. count - 1]) |sample| peak = @max(peak, @abs(sample));

        try testing.expect(decibels(peak / 0.5) < -70);
    }
}

test "the output does not depend on how the input is cut into blocks" {
    const allocator = testing.allocator;
    const converter = try allocator.create(Stereo);
    defer allocator.destroy(converter);

    var generator: std.Random.DefaultPrng = .init(0xb10c);
    const random = generator.random();

    for (test_rates) |rate| {
        const rates: Rates = .{ .input = rate, .output = 48000 };
        const input = try allocator.alloc(f32, 2 * 6000);
        defer allocator.free(input);

        for (input) |*sample| sample.* = random.float(f32) * 2 - 1;

        converter.init(rates);

        const whole = try allocator.alloc(f32, 2 * converter.output_frames_max(6000));
        defer allocator.free(whole);

        const pieces = try allocator.alloc(f32, 2 * (converter.output_frames_max(6000) + 6000));
        defer allocator.free(pieces);

        const whole_count = converter.convert(input, whole);

        converter.init(rates);

        var taken: u32 = 0;
        var pieces_count: u32 = 0;

        while (taken < 6000) {
            const frames = @min(random.intRangeAtMost(u32, 1, 700), 6000 - taken);
            const piece = input[2 * taken ..][0 .. 2 * frames];

            pieces_count += converter.convert(piece, pieces[2 * pieces_count ..]);
            taken += frames;
        }

        const samples = 2 * whole_count;

        try testing.expectEqual(whole_count, pieces_count);
        try testing.expectEqualSlices(f32, whole[0..samples], pieces[0..samples]);
    }
}

test "one second in is one second out at each rate" {
    const allocator = testing.allocator;
    const converter = try allocator.create(Mono);
    defer allocator.destroy(converter);

    for (test_rates) |rate| {
        converter.init(.{ .input = rate, .output = 48000 });

        const input = try allocator.alloc(f32, rate);
        defer allocator.free(input);

        const output = try allocator.alloc(f32, converter.output_frames_max(rate));
        defer allocator.free(output);

        @memset(input, 0.25);

        try testing.expectEqual(@as(u32, 48000), converter.convert(input, output));
        try testing.expectEqual(@as(u32, 48000), converter.convert(input, output));

        for (output[0..48000]) |sample| try testing.expectApproxEqAbs(@as(f32, 0.25), sample, 1e-5);
    }
}

test "the two channels do not mix" {
    const allocator = testing.allocator;
    const mono = try allocator.create(Mono);
    defer allocator.destroy(mono);

    const stereo = try allocator.create(Stereo);
    defer allocator.destroy(stereo);

    const rates: Rates = .{ .input = 44100, .output = 48000 };

    mono.init(rates);
    stereo.init(rates);

    const tone: Tone = .{ .frequency = 1000, .rate = 44100 };
    var left: [4410]f32 = undefined;
    var pair: [2 * left.len]f32 = undefined;

    tone.fill(&left);

    for (left, 0..) |sample, index| {
        pair[2 * index] = sample;
        pair[2 * index + 1] = 0;
    }

    var alone: [6000]f32 = undefined;
    var together: [12000]f32 = undefined;

    const count = mono.convert(&left, &alone);

    try testing.expectEqual(count, stereo.convert(&pair, &together));

    for (alone[0..count], 0..) |sample, index| {
        try testing.expectEqual(sample, together[2 * index]);
        try testing.expectEqual(@as(f32, 0), together[2 * index + 1]);
    }
}

test "a rate that would need too large a table is refused" {
    try testing.expect(!(Rates{ .input = 47999, .output = 48000 }).supported());
    try testing.expect(!(Rates{ .input = 4000, .output = 48000 }).supported());
    try testing.expect(!(Rates{ .input = 48000, .output = 768_000 }).supported());

    for (test_rates) |rate| {
        try testing.expect((Rates{ .input = rate, .output = 48000 }).supported());
        try testing.expect((Rates{ .input = 48000, .output = rate }).supported());
    }
}
