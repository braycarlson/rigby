const std = @import("std");

const assert = std.debug.assert;

const Speech = @This();

noise_state: u32,
pink_rows: [pink_row_count]i32,
pink_total: i32,
resonance: [2]i32,
sample_index: u32,

const Segment = struct {
    end: u32,
    noise: Noise,
    noise_shift: u5,
    voiced: bool,
};

const Noise = enum {
    pink,
    silent,
    white,
};

pub const sample_rate: u32 = 48000;
pub const sample_count: u32 = segments[segments.len - 1].end;
const pink_row_count: u32 = 8;
const resonance_first: i32 = 31676;
const resonance_second: i32 = 15416;
const syllable_period: u32 = 8640;
const syllable_voiced: u32 = 5760;

const segments = [_]Segment{
    .{ .end = 2400, .noise = .silent, .noise_shift = 0, .voiced = false },
    .{ .end = 12000, .noise = .white, .noise_shift = 2, .voiced = true },
    .{ .end = 21600, .noise = .pink, .noise_shift = 4, .voiced = true },
    .{ .end = 28800, .noise = .white, .noise_shift = 6, .voiced = true },
};

comptime {
    assert(sample_count % 480 == 0);
    assert(syllable_voiced < syllable_period);
}

pub fn init(speech: *Speech) void {
    assert(pink_row_count > 0);
    assert(segments.len > 0);

    speech.* = .{
        .noise_state = 0x9e3779b9,
        .pink_rows = @splat(0),
        .pink_total = 0,
        .resonance = .{ 0, 0 },
        .sample_index = 0,
    };
}

pub fn next(speech: *Speech) i16 {
    assert(speech.sample_index < sample_count);
    assert(speech.noise_state != 0);

    const segment = segment_of(speech.sample_index);
    const voiced = if (segment.voiced) speech.voice() else 0;

    const noise = switch (segment.noise) {
        .pink => speech.pink() >> segment.noise_shift,
        .silent => 0,
        .white => speech.white() >> segment.noise_shift,
    };

    speech.sample_index += 1;

    const total = std.math.clamp(voiced + noise, std.math.minInt(i16), std.math.maxInt(i16));
    const sample: i16 = @intCast(total);

    assert(sample == total);

    return sample;
}

fn segment_of(index: u32) Segment {
    assert(index < sample_count);
    assert(segments.len > 0);

    for (segments) |segment| {
        if (index < segment.end) return segment;
    }

    unreachable;
}

fn voice(speech: *Speech) i32 {
    assert(speech.sample_index < sample_count);
    assert(@abs(speech.resonance[0]) < 1 << 30);

    const position = speech.sample_index % syllable_period;
    const syllable = @divFloor(speech.sample_index, syllable_period);
    const period: u32 = if (syllable % 2 == 0) 180 else 236;
    const excitation: i32 = if (speech.sample_index % period == 0) 2400 else 0;
    const feedback = resonance_first * speech.resonance[0] - resonance_second * speech.resonance[1];
    const output = excitation + (feedback >> 14);
    const previous = speech.resonance[0];

    speech.resonance = .{ output, previous };

    if (position >= syllable_voiced) return 0;

    const ramp = @min(position, syllable_voiced - position, 480);
    const result = @divFloor(output * @as(i32, @intCast(ramp)), 480);

    assert(@abs(result) <= @abs(output));

    return result;
}

fn white(speech: *Speech) i32 {
    var state = speech.noise_state;

    assert(state != 0);

    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    speech.noise_state = state;

    const value: i32 = @bitCast(state);
    const result = value >> 18;

    assert(state != 0);
    assert(@abs(result) <= 1 << 13);

    return result;
}

fn pink(speech: *Speech) i32 {
    assert(speech.sample_index < sample_count);
    assert(speech.pink_rows.len == pink_row_count);

    const counter = speech.sample_index + 1;
    const row: u32 = @min(@ctz(counter), pink_row_count - 1);
    const fresh = speech.white();

    speech.pink_total += fresh - speech.pink_rows[row];
    speech.pink_rows[row] = fresh;

    const result = speech.pink_total + speech.white();

    assert(@abs(result) <= (pink_row_count + 1) << 14);

    return result;
}

const testing = std.testing;

test "the signal is deterministic and reaches every segment kind" {
    var first: Speech = undefined;
    var second: Speech = undefined;
    var silent_count: u32 = 0;
    var peak: u32 = 0;

    first.init();
    second.init();

    for (0..sample_count) |_| {
        const value = first.next();
        const repeated = second.next();

        try testing.expectEqual(value, repeated);

        if (value == 0) silent_count += 1;

        peak = @max(peak, @abs(value));
    }

    try testing.expect(silent_count >= segments[0].end);
    try testing.expect(peak > 1000);
}
