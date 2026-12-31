const std = @import("std");

const Resampler = @import("resampler.zig");

const assert = std.debug.assert;

const Splitter = @This();

analysis: Resampler,
band: RingType(latency_max + 1),
gain: f32,
highpass_input: Highpass,
highpass_output: Highpass,
input_energy: f32,
latency: u32,
residual: [fullband_samples]f32,
residual_delay: RingType(Resampler.ratio * latency_max + 1),
signal: RingType(round_trip_samples + 1),
split_pending: bool,
synthesis: Resampler,

const Highpass = struct {
    history: [highpass_taps.len - 1]f32,

    fn energy(highpass: *Highpass, samples: *const [wideband_samples]f32) f32 {
        assert(highpass.history.len == highpass_taps.len - 1);
        assert(!std.math.isNan(samples[0]));

        const history = highpass.history.len;
        var work: [highpass_taps.len - 1 + wideband_samples]f32 = undefined;
        var sum: f32 = 0;

        @memcpy(work[0..history], &highpass.history);
        @memcpy(work[history..], samples);

        for (0..wideband_samples) |index| {
            var filtered: f32 = 0;

            for (highpass_taps, 0..) |tap, back| filtered += tap * work[history + index - back];

            sum += filtered * filtered;
        }

        @memcpy(&highpass.history, work[wideband_samples..]);

        assert(sum >= 0);

        return sum;
    }
};

const Energies = struct {
    input: f32,
    output: f32,
};

pub const fullband_samples: u32 = Resampler.fullband_samples;
pub const latency_max: u32 = 2048;
pub const wideband_samples: u32 = Resampler.wideband_samples;
const energy_floor: f32 = 1e-9;
const highpass_beta: f64 = 5;
const highpass_count: u32 = 31;
const highpass_taps: [highpass_count]f32 = highpass_design();
const round_trip_samples: u32 = 2 * Resampler.delay_samples;

comptime {
    assert(highpass_count % 2 == 1);
    assert(round_trip_samples == 260);
    assert(latency_max * Resampler.ratio < std.math.maxInt(u16));
}

pub fn init(splitter: *Splitter, latency: u32) void {
    assert(latency <= latency_max);
    assert(fullband_samples == Resampler.ratio * wideband_samples);

    splitter.analysis.init();
    splitter.band.init(latency);
    splitter.gain = 1;
    @memset(&splitter.highpass_input.history, 0);
    @memset(&splitter.highpass_output.history, 0);
    splitter.input_energy = 0;
    splitter.latency = latency;
    @memset(&splitter.residual, 0);
    splitter.residual_delay.init(Resampler.ratio * latency);
    splitter.signal.init(round_trip_samples);
    splitter.split_pending = false;
    splitter.synthesis.init();

    assert(splitter.gain == 1);
}

fn delay_samples(latency: u32) u32 {
    assert(latency <= latency_max);
    assert(round_trip_samples > 0);

    const result = Resampler.ratio * latency + round_trip_samples;

    assert(result >= round_trip_samples);

    return result;
}

pub fn split(
    splitter: *Splitter,
    fullband: *const [fullband_samples]f32,
    wideband: *[wideband_samples]f32,
) void {
    assert(!splitter.split_pending);
    assert(splitter.latency <= latency_max);

    var reconstruction: [fullband_samples]f32 = undefined;
    var delayed: [fullband_samples]f32 = undefined;

    splitter.analysis.down(fullband, wideband);
    splitter.analysis.up(wideband, &reconstruction);
    splitter.signal.pass(fullband, &delayed);

    for (&delayed, reconstruction) |*sample, low| sample.* -= low;

    var band_delayed: [wideband_samples]f32 = undefined;

    splitter.residual_delay.pass(&delayed, &splitter.residual);
    splitter.band.pass(wideband, &band_delayed);
    splitter.input_energy = splitter.highpass_input.energy(&band_delayed);
    splitter.split_pending = true;

    assert(splitter.input_energy >= 0);
}

pub fn merge(
    splitter: *Splitter,
    wideband: *const [wideband_samples]f32,
    fullband: *[fullband_samples]f32,
) void {
    assert(splitter.split_pending);
    assert(splitter.gain >= 0);

    const output_energy = splitter.highpass_output.energy(wideband);
    const target = gain_of(.{ .input = splitter.input_energy, .output = output_energy });
    const step = (target - splitter.gain) / @as(f32, @floatFromInt(fullband_samples));

    splitter.synthesis.up(wideband, fullband);

    for (fullband, splitter.residual, 0..) |*sample, residual, index| {
        const position: f32 = @floatFromInt(index + 1);
        const gain = splitter.gain + step * position;

        sample.* += gain * residual;
    }

    splitter.gain = target;
    splitter.split_pending = false;

    assert(splitter.gain <= 1);
}

fn gain_of(energies: Energies) f32 {
    assert(energies.input >= 0);
    assert(energies.output >= 0);

    if (energies.input <= energy_floor) return 1;

    const ratio: f32 = energies.output / energies.input;
    const result: f32 = @min(1, @sqrt(ratio));

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

fn RingType(comptime capacity: u32) type {
    comptime assert(capacity > 0);
    comptime assert(capacity <= std.math.maxInt(u16));

    return struct {
        delay: u32,
        position: u32,
        samples: [capacity]f32,

        const Ring = @This();

        fn init(ring: *Ring, delay: u32) void {
            assert(delay < capacity);
            assert(ring.samples.len == capacity);

            ring.delay = delay;
            ring.position = 0;
            @memset(&ring.samples, 0);
        }

        fn pass(ring: *Ring, input: []const f32, output: []f32) void {
            assert(input.len == output.len);
            assert(ring.position < capacity);

            for (input, output) |sample, *delayed| {
                ring.samples[ring.position] = sample;
                delayed.* = ring.samples[(ring.position + capacity - ring.delay) % capacity];
                ring.position = (ring.position + 1) % capacity;
            }

            assert(ring.position < capacity);
        }
    };
}

fn highpass_design() [highpass_count]f32 {
    comptime assert(highpass_count % 2 == 1);
    comptime assert(highpass_beta > 0);

    const design: Resampler.Design = .{ .band = 0.5, .beta = highpass_beta };
    const lowpass = Resampler.lowpass_design(highpass_count, design);
    const center = @divExact(highpass_count - 1, 2);
    var result: [highpass_count]f32 = undefined;

    for (&result, lowpass, 0..) |*tap, low, index| {
        const impulse: f32 = if (index == center) 1 else 0;

        tap.* = impulse - low;
    }

    return result;
}

const testing = std.testing;

const Echo = struct {
    queue: [latency_max + wideband_samples]f32,

    fn pass(echo: *Echo, latency: u32, input: *const [wideband_samples]f32) [wideband_samples]f32 {
        assert(latency <= latency_max);
        assert(echo.queue.len == latency_max + wideband_samples);

        var output: [wideband_samples]f32 = undefined;

        @memcpy(echo.queue[latency..][0..wideband_samples], input);
        @memcpy(&output, echo.queue[0..wideband_samples]);

        const kept = echo.queue[wideband_samples..][0..latency];

        std.mem.copyForwards(f32, echo.queue[0..latency], kept);

        return output;
    }
};

fn noise_fill(random: std.Random, frame: []f32) void {
    assert(frame.len > 0);
    assert(frame.len <= 64 * fullband_samples);

    for (frame) |*sample| sample.* = random.float(f32) - 0.5;
}

test Splitter {
    var splitter: Splitter = undefined;
    var fullband: [fullband_samples]f32 = @splat(0.5);
    var wideband: [wideband_samples]f32 = undefined;

    splitter.init(0);

    for (0..4) |_| {
        splitter.split(&fullband, &wideband);
        splitter.merge(&wideband, &fullband);
        fullband = @splat(0.5);
    }

    splitter.split(&fullband, &wideband);
    splitter.merge(&wideband, &fullband);

    try testing.expectApproxEqAbs(@as(f32, 0.5), fullband[fullband_samples - 1], 1e-5);
    try testing.expectEqual(@as(f32, 1), splitter.gain);
}

test "a stage that only delays the band returns the input delayed within 1e-4" {
    const latencies = [_]u32{ 0, 7, 160, 480, latency_max };

    for (latencies) |latency| {
        const splitter = try testing.allocator.create(Splitter);
        defer testing.allocator.destroy(splitter);

        const echo = try testing.allocator.create(Echo);
        defer testing.allocator.destroy(echo);

        var prng = std.Random.DefaultPrng.init(0x73706c69 + latency);
        const random = prng.random();
        const frames = 24 + @divFloor(3 * latency, fullband_samples);
        const delay = delay_samples(latency);
        const samples = try testing.allocator.alloc(f32, frames * fullband_samples);
        defer testing.allocator.free(samples);

        var difference_max: f32 = 0;

        splitter.init(latency);
        @memset(&echo.queue, 0);
        noise_fill(random, samples);

        for (0..frames) |frame| {
            const span = frame * fullband_samples;
            var wideband: [wideband_samples]f32 = undefined;
            var output: [fullband_samples]f32 = undefined;

            splitter.split(samples[span..][0..fullband_samples], &wideband);

            const processed = echo.pass(latency, &wideband);

            splitter.merge(&processed, &output);

            for (output, 0..) |sample, offset| {
                const index = span + offset;
                const expected = if (index >= delay) samples[index - delay] else 0;

                difference_max = @max(difference_max, @abs(sample - expected));
            }
        }

        try testing.expect(difference_max < 1e-4);
    }
}

test "the residual follows the gain the stage applied between 4 and 8 kHz" {
    const splitter = try testing.allocator.create(Splitter);
    defer testing.allocator.destroy(splitter);

    var prng = std.Random.DefaultPrng.init(0x7175696574);
    const random = prng.random();
    var input: [fullband_samples]f32 = undefined;
    var output: [fullband_samples]f32 = undefined;
    var wideband: [wideband_samples]f32 = undefined;

    splitter.init(0);

    for (0..20) |_| {
        noise_fill(random, &input);
        splitter.split(&input, &wideband);

        for (&wideband) |*sample| sample.* *= 0.25;

        splitter.merge(&wideband, &output);
    }

    try testing.expectApproxEqAbs(@as(f32, 0.25), splitter.gain, 1e-4);

    for (0..20) |_| {
        noise_fill(random, &input);
        splitter.split(&input, &wideband);
        @memset(&wideband, 0);
        splitter.merge(&wideband, &output);
    }

    var energy: f32 = 0;

    for (output) |sample| energy += sample * sample;

    try testing.expectEqual(@as(f32, 0), splitter.gain);
    try testing.expectEqual(@as(f32, 0), energy);
}

test "the high-pass filter keeps 4 to 8 kHz and rejects the band below" {
    var magnitude_low: f64 = 0;
    var magnitude_high: f64 = 0;

    for (highpass_taps, 0..) |tap, index| {
        const position: f64 = @floatFromInt(index);

        magnitude_low += tap * @cos(2 * std.math.pi * 1000.0 / 16000.0 * position);
        magnitude_high += tap * @cos(2 * std.math.pi * 8000.0 / 16000.0 * position);
    }

    try testing.expect(@abs(magnitude_low) < 0.01);
    try testing.expectApproxEqAbs(@as(f64, 1), @abs(magnitude_high), 0.01);
}
