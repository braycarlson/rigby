const std = @import("std");

const Separator = @import("separator.zig");

const assert = std.debug.assert;

const Stream = @This();

added: [window]f32,
dropped: u32,
envelope: [window]f32,
pending: [pending_max]f32,
pending_count: u32,
started: bool,

pub const hop = Separator.hop;
pub const padding: u32 = 256;
pub const pending_max: u32 = (Separator.frames_max - 1) * hop + window + hop;
pub const window = Separator.window;
const gain: f32 = -0.5;
const envelope_floor: f32 = 1e-11;
const window_squared: [window]f32 = squared: {
    @setEvalBranchQuota(20_000);

    var result: [window]f32 = undefined;

    for (&result, 0..) |*value, index| {
        const angle = 2 * std.math.pi * @as(f64, @floatFromInt(index)) / @as(f64, window);
        const hann: f32 = @floatCast(0.5 - 0.5 * @cos(angle));

        value.* = hann * hann;
    }

    break :squared result;
};

comptime {
    assert(padding < window);
    assert(pending_max >= padding + window);
}

pub fn start(stream: *Stream) void {
    assert(stream.pending.len == pending_max);
    assert(window_squared[0] == 0);

    @memset(&stream.added, 0);
    @memset(&stream.envelope, 0);
    stream.dropped = padding;
    stream.pending_count = 0;
    stream.started = false;
}

pub fn room(stream: *const Stream) u32 {
    assert(stream.pending_count <= pending_max);
    assert(pending_max > padding);

    const reserve: u32 = if (stream.started) 0 else padding;
    const result = pending_max - reserve - stream.pending_count;

    assert(result + stream.pending_count <= pending_max);

    return result;
}

pub fn push(stream: *Stream, input: []const f32) void {
    assert(input.len <= stream.room());
    assert(stream.pending_count <= pending_max);

    @memcpy(stream.pending[stream.pending_count..][0..input.len], input);
    stream.pending_count += @intCast(input.len);

    if (stream.started) return;
    if (stream.pending_count <= padding) return;

    const count = stream.pending_count;

    std.mem.copyBackwards(f32, stream.pending[padding..][0..count], stream.pending[0..count]);

    for (0..padding) |index| stream.pending[index] = stream.pending[2 * padding - index];

    stream.pending_count += padding;
    stream.started = true;

    assert(stream.pending_count <= pending_max);
}

pub fn frames(stream: *const Stream) u32 {
    assert(stream.pending_count <= pending_max);
    assert(Separator.frames_max > 0);

    if (!stream.started) return 0;
    if (stream.pending_count < window) return 0;

    const result = @min(Separator.frames_max, @divFloor(stream.pending_count - window, hop) + 1);

    assert(result >= 1);

    return result;
}

pub fn samples(stream: *const Stream, count: u32) []const f32 {
    assert(count > 0);
    assert(count <= stream.frames());

    return stream.pending[0 .. (count - 1) * hop + window];
}

pub fn finish(stream: *Stream, outputs: []const f32, output: []f32) u32 {
    assert(outputs.len % window == 0);
    assert(@divExact(outputs.len, window) <= stream.frames());
    assert(output.len >= @divExact(outputs.len, window) * hop);

    const count: u32 = @intCast(@divExact(outputs.len, window));
    var written: u32 = 0;

    for (0..count) |frame| {
        const frame_outputs = outputs[frame * window ..][0..window];

        for (&stream.added, frame_outputs) |*added, value| added.* += value;
        for (&stream.envelope, window_squared) |*envelope, square| envelope.* += square;

        const skipped = @min(stream.dropped, hop);

        for (skipped..hop) |index| {
            const envelope = stream.envelope[index];
            const divisor: f32 = if (envelope > envelope_floor) envelope else 1;

            output[written] = stream.added[index] / divisor * gain;
            written += 1;
        }

        stream.dropped -= skipped;
        std.mem.copyForwards(f32, stream.added[0 .. window - hop], stream.added[hop..]);
        std.mem.copyForwards(f32, stream.envelope[0 .. window - hop], stream.envelope[hop..]);
        @memset(stream.added[window - hop ..], 0);
        @memset(stream.envelope[window - hop ..], 0);
    }

    const consumed = count * hop;
    const remaining = stream.pending_count - consumed;
    const kept = stream.pending[consumed..][0..remaining];

    std.mem.copyForwards(f32, stream.pending[0..remaining], kept);
    stream.pending_count = remaining;

    assert(written <= count * hop);

    return written;
}

const testing = std.testing;

test Stream {
    var stream: Stream = undefined;
    var prng = std.Random.DefaultPrng.init(0x73747265);
    const random = prng.random();
    var input: [4000]f32 = undefined;
    var output: [4000]f32 = undefined;
    var frames_buffer: [Separator.frames_max * window]f32 = undefined;
    var written: u32 = 0;
    var offset: u32 = 0;
    const gain_inverse: f32 = 1.0 / gain;

    for (&input) |*value| value.* = random.float(f32) - 0.5;

    stream.start();

    while (offset < input.len) {
        const taken: u32 = @min(160, @as(u32, @intCast(input.len)) - offset);

        stream.push(input[offset..][0..taken]);
        offset += taken;

        const count = stream.frames();

        if (count == 0) continue;

        const source = stream.samples(count);

        for (0..count) |frame| {
            const target = frames_buffer[frame * window ..][0..window];
            const windowed = source[frame * hop ..][0..window];

            for (target, windowed, window_squared) |*value, sample, square| {
                value.* = sample * square * gain_inverse;
            }
        }

        written += stream.finish(frames_buffer[0 .. count * window], output[written..]);
    }

    try testing.expect(written > 3000);

    for (output[0..written], input[0..written]) |actual, expected| {
        try testing.expectApproxEqAbs(expected, actual, 1e-5);
    }
}
