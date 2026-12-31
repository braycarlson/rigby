const std = @import("std");

const assert = std.debug.assert;

pub const Knee = struct {
    width_db: f32,
};

pub const Ramp = struct {
    end: f32,
    start: f32,

    pub fn at(ramp: Ramp, index: u32) f32 {
        assert(index < frame_samples);
        assert(std.math.isFinite(ramp.start));
        assert(std.math.isFinite(ramp.end));

        const count: f32 = @floatFromInt(frame_samples);
        const position: f32 = @floatFromInt(index + 1);
        const low = @min(ramp.start, ramp.end);
        const high = @max(ramp.start, ramp.end);
        const raw = ramp.start + (ramp.end - ramp.start) * (position / count);
        const result = std.math.clamp(raw, low, high);

        assert(result >= low);
        assert(result <= high);

        return result;
    }
};

pub const frame_samples: u32 = 480;
pub const sample_rate: u32 = 48000;
const decibel_scale: f32 = std.math.ln10 / 20.0;
const denormal_floor: f32 = 1e-18;

comptime {
    assert(frame_samples * 100 == sample_rate);
    assert(decibel_scale > 0);
}

pub fn gain_of(decibels: f32) f32 {
    assert(!std.math.isNan(decibels));
    assert(decibels < 100);

    return @exp(decibels * decibel_scale);
}

pub fn coefficient_of(milliseconds: f32) f32 {
    assert(milliseconds > 0);
    assert(milliseconds < 1000);

    const rate: f32 = @floatFromInt(sample_rate);
    const samples: f32 = milliseconds * rate / 1000;
    const result: f32 = @exp(-1.0 / samples);

    assert(result > 0);
    assert(result < 1);

    return result;
}

pub fn knee_of(excess_db: f32, knee: Knee) f32 {
    assert(!std.math.isNan(excess_db));
    assert(knee.width_db > 0);

    const half_db: f32 = knee.width_db * 0.5;
    const inside_db: f32 = excess_db + half_db;

    const result: f32 = if (excess_db <= -half_db)
        0
    else if (excess_db >= half_db)
        excess_db
    else
        inside_db * inside_db / (2 * knee.width_db);

    assert(result >= 0);
    assert(result <= @max(excess_db, half_db));

    return result;
}

pub fn flushed(value: f32) f32 {
    assert(!std.math.isNan(value));
    assert(denormal_floor > 0);

    if (@abs(value) < denormal_floor) return 0;

    return value;
}

const testing = std.testing;

test "a ramp ends on its target at the last sample and never overshoots on the way" {
    const ramps = [_]Ramp{
        .{ .end = 1, .start = 0 },
        .{ .end = 0, .start = 1 },
        .{ .end = -6, .start = 18 },
        .{ .end = 0.3, .start = 0.3 },
    };

    for (ramps) |ramp| {
        var previous = ramp.start;

        for (0..frame_samples) |index| {
            const value = ramp.at(@intCast(index));
            const step = value - previous;

            try testing.expect(step * (ramp.end - ramp.start) >= 0);

            previous = value;
        }

        try testing.expectApproxEqAbs(ramp.end, previous, 1e-6);
    }
}

test "the soft knee joins the flat and the straight parts of the curve without a kink" {
    const knee: Knee = .{ .width_db = 6 };
    const half_db: f32 = knee.width_db / 2;
    const step: f32 = 1e-3;

    try testing.expectEqual(@as(f32, 0), knee_of(-half_db, knee));
    try testing.expectApproxEqAbs(half_db, knee_of(half_db, knee), 1e-6);

    const below_slope = (knee_of(-half_db + step, knee) - knee_of(-half_db, knee)) / step;
    const above_slope = (knee_of(half_db, knee) - knee_of(half_db - step, knee)) / step;

    try testing.expectApproxEqAbs(@as(f32, 0), below_slope, 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 1), above_slope, 1e-3);
}

test "a one-pole coefficient decays to 1/e in its time constant, and decibels round trip" {
    for ([_]f32{ 0.5, 5, 50, 500 }) |milliseconds| {
        const coefficient = coefficient_of(milliseconds);
        const samples: u32 = @intFromFloat(@round(milliseconds * 48));
        var value: f64 = 1;

        for (0..samples) |_| value *= coefficient;

        try testing.expectApproxEqRel(@as(f64, 1.0 / std.math.e), value, 2e-3);
    }

    for ([_]f32{ -60, -6, 0, 6, 24 }) |decibels| {
        const measured = 20 * @log10(gain_of(decibels));

        try testing.expectApproxEqAbs(decibels, measured, 1e-4);
    }
}
