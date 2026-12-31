const std = @import("std");

const assert = std.debug.assert;

const Exposure = @This();

gain: f32,
primed: bool,

pub const Frame = struct {
    bytes: []const u8,
    height: u32,
    width: u32,
};

pub const initial: Exposure = .{ .gain = 1, .primed = false };
pub const gain_max: f32 = 6;
pub const percentile: u32 = 95;
pub const smoothing: f32 = 0.2;
pub const step: u32 = 8;
pub const target: f32 = 200;
const luma_black: f32 = 16;

comptime {
    assert(gain_max >= 1);
    assert(target > luma_black);
    assert(smoothing > 0);
    assert(smoothing <= 1);
}

pub fn update(exposure: *Exposure, frame: *const Frame) f32 {
    assert(exposure.gain >= 1);
    assert(exposure.gain <= gain_max);
    assert(frame.bytes.len == @as(u64, frame.width) * frame.height * 2);

    const wanted = gain_of(level_of(frame));

    if (exposure.primed) {
        exposure.gain += smoothing * (wanted - exposure.gain);
    } else {
        exposure.gain = wanted;
        exposure.primed = true;
    }

    exposure.gain = std.math.clamp(exposure.gain, 1, gain_max);

    assert(exposure.primed);

    return exposure.gain;
}

pub fn gain_of(level: u8) f32 {
    assert(gain_max >= 1);

    const span = @max(@as(f32, @floatFromInt(level)) - luma_black, 1);
    const result = std.math.clamp((target - luma_black) * (1.0 / span), 1, gain_max);

    assert(result >= 1);

    return result;
}

pub fn level_of(frame: *const Frame) u8 {
    assert(frame.width % 2 == 0);
    assert(frame.bytes.len == @as(u64, frame.width) * frame.height * 2);

    var histogram: [256]u32 = @splat(0);
    var count: u32 = 0;
    var row: u32 = 0;

    while (row < frame.height) : (row += step) {
        const line = frame.bytes[@as(u64, row) * frame.width * 2 ..][0 .. frame.width * 2];
        var column: u32 = 0;

        while (column < frame.width) : (column += step) {
            histogram[line[column * 2]] += 1;
            count += 1;
        }
    }

    assert(count > 0);

    const rank = @max(1, @divFloor(count * percentile + 99, 100));
    var seen: u32 = 0;
    var level: u32 = 0;

    while (level < histogram.len) : (level += 1) {
        seen += histogram[level];

        if (seen >= rank) break;
    }

    assert(level < histogram.len);

    return @intCast(level);
}

const testing = std.testing;

test "a flat frame maps its luma to the gain that lifts it to the target" {
    var bytes: [64 * 48 * 2]u8 = undefined;
    const frame: Frame = .{ .bytes = &bytes, .height = 48, .width = 64 };

    const cases = [_][2]f32{ .{ 200, 1 }, .{ 235, 1 }, .{ 62, 4 }, .{ 20, gain_max } };

    for (cases) |case| {
        @memset(&bytes, @intFromFloat(case[0]));

        try testing.expectEqual(@as(u8, @intFromFloat(case[0])), level_of(&frame));
        try testing.expectApproxEqAbs(case[1], gain_of(level_of(&frame)), 1e-5);
    }
}

test "the level is the nearest-rank percentile of the sampled luma" {
    var prng = std.Random.DefaultPrng.init(0x6578706f73757265);
    const random = prng.random();
    var bytes: [96 * 72 * 2]u8 = undefined;
    var samples: [@divExact(96, step) * @divExact(72, step)]u8 = undefined;

    for (0..8) |_| {
        for (&bytes) |*byte| byte.* = random.intRangeAtMost(u8, 16, 235);

        var count: u32 = 0;

        for (0..@divExact(72, step)) |row| {
            for (0..@divExact(96, step)) |column| {
                samples[count] = bytes[(row * step * 96 + column * step) * 2];
                count += 1;
            }
        }

        std.mem.sortUnstable(u8, &samples, {}, std.sort.asc(u8));

        const rank = @divFloor(samples.len * percentile + 99, 100);
        const frame: Frame = .{ .bytes = &bytes, .height = 72, .width = 96 };

        try testing.expectEqual(samples[rank - 1], level_of(&frame));
    }
}

test "the gain settles on a steady frame and starts at the first frame's value" {
    var bytes: [32 * 16 * 2]u8 = undefined;
    const frame: Frame = .{ .bytes = &bytes, .height = 16, .width = 32 };
    var exposure: Exposure = .initial;

    @memset(&bytes, 62);

    const gain_first = exposure.update(&frame);

    try testing.expectApproxEqAbs(@as(f32, 4), gain_first, 1e-5);

    @memset(&bytes, 200);

    var previous: f32 = 4;

    for (0..60) |_| {
        const gain = exposure.update(&frame);

        try testing.expect(gain < previous);

        previous = gain;
    }

    try testing.expectApproxEqAbs(@as(f32, 1), previous, 1e-4);
}
