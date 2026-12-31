const std = @import("std");

const engine = @import("../../engine.zig");

const assert = std.debug.assert;
const preparation = engine.Conversion.preparation;

const GainControl = @This();

bins: [bins_count]u32,
gain: f64,
gain_previous: f64,
history: [history_samples]u8,
observed: u64,
position: u32,
settled: bool,

pub const block_samples: u32 = 1920;
pub const history_samples: u32 = 10 * preparation.rate;
const bin_decibels: f64 = 0.25;
const bin_none: u8 = std.math.maxInt(u8);
const bins_count: u32 = 200;
const rank_high: f64 = 0.99;
const rank_low: f64 = 0.9;
const smoothing: f64 = 0.12;

comptime {
    assert(bins_count < bin_none);
    assert(history_samples > block_samples);
    assert(rank_low < rank_high);
}

pub fn init(gain_control: *GainControl) void {
    assert(gain_control.bins.len == bins_count);
    assert(gain_control.history.len == history_samples);

    gain_control.bins = @splat(0);
    gain_control.gain = 1;
    gain_control.gain_previous = 1;
    gain_control.history = @splat(bin_none);
    gain_control.observed = 0;
    gain_control.position = 0;
    gain_control.settled = false;
}

pub fn process(gain_control: *GainControl, sample: f64) f64 {
    assert(gain_control.position < block_samples);
    assert(!std.math.isNan(sample));

    gain_control.observe(sample);

    const position: f64 = @floatFromInt(gain_control.position);
    const block: f64 = @floatFromInt(block_samples);
    const change = gain_control.gain - gain_control.gain_previous;
    const gain = gain_control.gain_previous + change * (position / block);

    gain_control.position += 1;

    if (gain_control.position == block_samples) gain_control.block_finish();

    assert(gain > 0);

    return sample * gain;
}

pub fn volume(gain_control: *const GainControl) ?f64 {
    assert(gain_control.bins.len == bins_count);
    assert(rank_low < rank_high);

    var count: u64 = 0;

    for (gain_control.bins) |bin| count += bin;

    if (count <= preparation.voiced_least) return null;

    const total: f64 = @floatFromInt(count);
    const low: u64 = @intFromFloat(@floor(rank_low * total));
    const high: u64 = @intFromFloat(@floor(rank_high * total));

    assert(low < high);

    var below: u64 = 0;
    var sum: f64 = 0;

    for (gain_control.bins, 0..) |bin, index| {
        const above = below + bin;
        const first = @max(below, low);
        const last = @min(above, high);

        if (last > first) {
            const taken: f64 = @floatFromInt(last - first);

            sum += taken * center_of(@intCast(index));
        }

        below = above;
    }

    const ranks: f64 = @floatFromInt(high - low);
    const result = sum / ranks;

    assert(result > preparation.loud_floor);

    return result;
}

fn observe(gain_control: *GainControl, sample: f64) void {
    assert(gain_control.observed < std.math.maxInt(u64));
    assert(!std.math.isNan(sample));

    const slot: u32 = @intCast(gain_control.observed % history_samples);
    const leaving = gain_control.history[slot];

    if (leaving != bin_none) {
        assert(gain_control.bins[leaving] > 0);

        gain_control.bins[leaving] -= 1;
    }

    const arriving = bin_of(@abs(sample));

    gain_control.history[slot] = arriving;
    gain_control.observed += 1;

    if (arriving != bin_none) gain_control.bins[arriving] += 1;
}

fn block_finish(gain_control: *GainControl) void {
    assert(gain_control.position == block_samples);
    assert(gain_control.gain > 0);

    gain_control.position = 0;
    gain_control.gain_previous = gain_control.gain;

    const loudness = gain_control.volume() orelse return;
    const target = preparation.gain_of(loudness);

    if (!gain_control.settled) {
        gain_control.gain = target;
        gain_control.settled = true;

        return;
    }

    const current = @log(gain_control.gain);

    gain_control.gain = @exp(current + (@log(target) - current) * smoothing);

    assert(gain_control.gain > 0);
}

fn bin_of(magnitude: f64) u8 {
    assert(magnitude >= 0);
    assert(bin_decibels > 0);

    if (magnitude <= preparation.loud_floor) return bin_none;

    const decibels: f64 = 20.0 * @log10(magnitude / preparation.loud_floor);
    const index: u32 = @intFromFloat(@floor(decibels / bin_decibels));
    const result: u8 = @intCast(@min(index, bins_count - 1));

    assert(result < bins_count);

    return result;
}

fn center_of(bin: u8) f64 {
    assert(bin < bins_count);
    assert(bin_decibels > 0);

    const position: f64 = @floatFromInt(bin);
    const decibels: f64 = (position + 0.5) * bin_decibels;
    const result = preparation.loud_floor * std.math.pow(f64, 10.0, decibels / 20.0);

    assert(result > preparation.loud_floor);

    return result;
}

const testing = std.testing;
const fixtures = @import("../../testing/conversion_fixtures.zig");

fn offline_gain(samples: []const f64) !f64 {
    assert(samples.len == history_samples);
    assert(rank_low < rank_high);

    const magnitudes = try testing.allocator.alloc(f64, samples.len);
    defer testing.allocator.free(magnitudes);

    for (magnitudes, samples) |*magnitude, sample| magnitude.* = @abs(sample);

    std.mem.sortUnstable(f64, magnitudes, {}, std.sort.asc(f64));

    var first: usize = 0;

    while (first < magnitudes.len) : (first += 1) {
        if (magnitudes[first] > preparation.loud_floor) break;
    }

    const voiced = magnitudes[first..];
    const count: f64 = @floatFromInt(voiced.len);
    const low: usize = @intFromFloat(@floor(rank_low * count));
    const high: usize = @intFromFloat(@floor(rank_high * count));
    var sum: f64 = 0;

    for (voiced[low..high]) |magnitude| sum += magnitude;

    const ranks: f64 = @floatFromInt(high - low);
    const result = preparation.gain_of(sum / ranks);

    assert(result > 0);

    return result;
}

test "the running gain settles within 1 dB of the offline gain on steady speech" {
    const gain_control = try testing.allocator.create(GainControl);
    defer testing.allocator.destroy(gain_control);

    const repeats: u32 = 7;
    const length = repeats * fixtures.source_samples;

    const samples = try testing.allocator.alloc(f64, length);
    defer testing.allocator.free(samples);

    for ([_]f64{ 0.03, 0.3, 1.5 }) |level| {
        for (samples, 0..) |*sample, index| {
            const position: u32 = @intCast(index % fixtures.source_samples);

            sample.* = level * fixtures.source_sample(position);
        }

        gain_control.init();

        for (samples) |sample| _ = gain_control.process(sample);

        const expected: f64 = try offline_gain(samples[length - history_samples ..]);
        const decibels = 20.0 * @log10(gain_control.gain / expected);

        try testing.expect(@abs(decibels) < 1.0);
    }
}

test "the gain ramps across a block without a step" {
    const gain_control = try testing.allocator.create(GainControl);
    defer testing.allocator.destroy(gain_control);

    gain_control.init();

    var previous: f64 = 1;

    for (0..4 * history_samples) |index| {
        const position: f64 = @floatFromInt(index);
        const sample: f64 = 0.05 * @sin(position * 0.173);
        const gained: f64 = gain_control.process(sample);

        if (@abs(sample) <= 1e-3) continue;

        const applied: f64 = gained / sample;
        const jump = @abs(@log(applied / previous));

        try testing.expect(jump < 0.01);

        previous = applied;
    }

    try testing.expect(gain_control.settled);
    try testing.expect(gain_control.gain > 1);
}

test "silence leaves the gain where it was" {
    const gain_control = try testing.allocator.create(GainControl);
    defer testing.allocator.destroy(gain_control);

    gain_control.init();

    for (0..3 * history_samples) |_| {
        try testing.expectEqual(@as(f64, 0.001), gain_control.process(0.001));
    }

    try testing.expect(gain_control.volume() == null);
}
