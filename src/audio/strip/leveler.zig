const std = @import("std");

const Stereo = @import("melos").Tune.Stereo;

const dynamics = @import("dynamics.zig");

const assert = std.debug.assert;

const Leveler = @This();

makeup_db: f32,
reduction_db: f32,

pub const frame_samples: u32 = 480;
pub const percent_max: u7 = 100;
pub const sample_rate: u32 = 48000;
const attack: f32 = dynamics.coefficient_of(10);
const knee: dynamics.Knee = .{ .width_db = 6 };
const percent_scale: f32 = @floatFromInt(percent_max);
const power_floor: f32 = 1e-12;
const ratio_max: f32 = 4;
const reduction_settled_db: f32 = 1e-4;
const release: f32 = dynamics.coefficient_of(200);
const threshold_db_min: f32 = -30;

comptime {
    assert(frame_samples * 100 == sample_rate);
    assert(dynamics.frame_samples == frame_samples);
    assert(dynamics.sample_rate == sample_rate);
    assert(attack < release);
    assert(ratio_max > 1);
    assert(threshold_db_min < -knee.width_db);
}

pub fn init(leveler: *Leveler, percent: u7) void {
    assert(percent <= percent_max);
    assert(threshold_db_min < 0);

    leveler.makeup_db = makeup_db_of(percent);
    leveler.reduction_db = 0;

    assert(leveler.idle() == (percent == 0));
}

pub fn process(leveler: *Leveler, stereo: *Stereo, percent: u7) void {
    assert(percent <= percent_max);
    assert(leveler.reduction_db >= 0);

    if (percent == 0) {
        if (leveler.idle()) return;
    }

    const makeup_db: dynamics.Ramp = .{ .end = makeup_db_of(percent), .start = leveler.makeup_db };
    var target_db: f32 = 0;

    if (percent > 0) target_db = reduction_db_of(power_db_of(stereo), percent);

    leveler.frame_apply(stereo, makeup_db, target_db);
    leveler.makeup_db = makeup_db.end;

    if (percent == 0) {
        if (leveler.reduction_db < reduction_settled_db) leveler.reduction_db = 0;
    }

    assert(stereo.finite());
}

pub fn idle(leveler: *const Leveler) bool {
    assert(leveler.makeup_db >= 0);
    assert(leveler.reduction_db >= 0);

    if (leveler.reduction_db != 0) return false;

    return leveler.makeup_db == 0;
}

fn frame_apply(leveler: *Leveler, stereo: *Stereo, makeup_db: dynamics.Ramp, target_db: f32) void {
    assert(target_db >= 0);
    assert(makeup_db.end >= 0);

    const rising = target_db > leveler.reduction_db;
    const coefficient = if (rising) attack else release;
    var distance = leveler.reduction_db - target_db;

    for (&stereo.left, &stereo.right, 0..) |*left, *right, index| {
        distance *= coefficient;

        const gain = dynamics.gain_of(makeup_db.at(@intCast(index)) - (target_db + distance));

        left.* *= gain;
        right.* *= gain;
    }

    leveler.reduction_db = @max(0, target_db + distance);

    assert(leveler.reduction_db >= 0);
}

fn reduction_db_of(level_db: f32, percent: u7) f32 {
    assert(!std.math.isNan(level_db));
    assert(percent > 0);

    const fraction = @as(f32, @floatFromInt(percent)) / percent_scale;
    const threshold_db = threshold_db_min * fraction;
    const ratio: f32 = 1 + (ratio_max - 1) * fraction;
    const over: f32 = level_db - threshold_db;
    const result: f32 = (1 - 1 / ratio) * dynamics.knee_of(over, knee);

    assert(result >= 0);
    assert(result <= @max(over, knee.width_db));

    return result;
}

fn makeup_db_of(percent: u7) f32 {
    assert(percent <= percent_max);
    assert(threshold_db_min < 0);

    if (percent == 0) return 0;

    const result = reduction_db_of(0, percent);

    assert(result > 0);
    assert(result < -threshold_db_min);

    return result;
}

fn power_db_of(stereo: *const Stereo) f32 {
    assert(stereo.left.len == frame_samples);
    assert(power_floor > 0);

    var sum: f32 = 0;

    for (stereo.left, stereo.right) |left, right| sum += left * left + right * right;

    const count: f32 = @floatFromInt(2 * frame_samples);
    const result = 10 * @log10(@max(power_floor, sum / count));

    assert(result >= -120.5);

    return result;
}

const testing = std.testing;

const Curve = struct {
    ratio: f32,
    threshold_db: f32,
};

fn curve_of(percent: u7) Curve {
    assert(percent > 0);
    assert(percent <= percent_max);

    const fraction = @as(f32, @floatFromInt(percent)) / 100;

    return .{ .ratio = 1 + 3 * fraction, .threshold_db = -30 * fraction };
}

fn static_db(curve: Curve, level_db: f32) f32 {
    assert(curve.ratio >= 1);
    assert(level_db <= 0);

    const width: f32 = 6;
    const over: f32 = level_db - curve.threshold_db;
    const inside: f32 = over + width / 2;

    const result: f32 = if (2 * over < -width)
        level_db
    else if (2 * over > width)
        curve.threshold_db + over / curve.ratio
    else
        level_db + (1 / curve.ratio - 1) * inside * inside / (2 * width);

    assert(result <= level_db);

    return result;
}

fn sine_fill(stereo: *Stereo, frame_index: u32, amplitude: f32) void {
    assert(@as(u64, frame_index + 1) * frame_samples <= 1 << 24);
    assert(amplitude > 0);
    assert(amplitude <= 1);

    for (&stereo.left, 0..) |*sample, offset| {
        const position: f32 = @floatFromInt(frame_index * frame_samples + offset);

        sample.* = amplitude * @sin(std.math.tau * 1000 * position / 48000);
    }

    stereo.right = stereo.left;
}

test "a steady level settles on the static curve, made up so full scale keeps its level" {
    var leveler: Leveler = undefined;
    var stereo: Stereo = undefined;

    for ([_]u7{ 25, 50, 100 }) |percent| {
        const curve = curve_of(percent);
        var level_db: f32 = -60;

        while (level_db <= -2) : (level_db += 2) {
            leveler.init(percent);

            for (0..100) |_| {
                stereo.left = @splat(std.math.pow(f32, 10, level_db / 20));
                stereo.right = stereo.left;
                leveler.process(&stereo, percent);
            }

            const last = stereo.left[frame_samples - 1];
            const expected_db = static_db(curve, level_db) - static_db(curve, 0);
            const measured_db = 20 * @log10(last);

            try testing.expectApproxEqAbs(expected_db, measured_db, 0.01);
            try testing.expectEqual(last, stereo.right[frame_samples - 1]);
        }
    }
}

test "the leveler narrows the gap between a loud and a quiet section and raises both" {
    var leveler: Leveler = undefined;
    var stereo: Stereo = undefined;
    var levels_db: [2]f32 = undefined;
    const curve = curve_of(100);
    const makeup_db = -static_db(curve, 0);

    leveler.init(100);

    for ([_]f32{ 0.1, 0.01 }, &levels_db, 0..) |amplitude, *level_db, section| {
        var input_energy: f64 = 0;
        var output_energy: f64 = 0;

        for (0..300) |frame_index| {
            sine_fill(&stereo, @intCast(section * 300 + frame_index), amplitude);

            const dry = stereo.left;

            leveler.process(&stereo, 100);

            if (frame_index < 280) continue;

            for (dry, stereo.left) |before, after| {
                input_energy += before * before;
                output_energy += after * after;
            }
        }

        const count: f64 = 20 * frame_samples;
        const input_db: f32 = @floatCast(10 * @log10(input_energy / count));
        const output_db: f32 = @floatCast(10 * @log10(output_energy / count));

        try testing.expectApproxEqAbs(static_db(curve, input_db) + makeup_db, output_db, 0.05);
        try testing.expect(output_db > input_db + 10);

        level_db.* = output_db;
    }

    try testing.expect(levels_db[0] - levels_db[1] < 20 - 4);
}

test "switched off, the makeup ramps away and the reduction releases until the stage is idle" {
    var leveler: Leveler = undefined;
    var stereo: Stereo = undefined;

    leveler.init(100);

    for (0..100) |frame_index| {
        sine_fill(&stereo, @intCast(frame_index), 0.5);
        leveler.process(&stereo, 100);
    }

    const release_frames: f32 = 200.0 / 10.0;
    const reduction_db: f32 = leveler.reduction_db;
    const settle_frames = release_frames * @log(reduction_db / reduction_settled_db);
    const busy_frames_max: u32 = @intFromFloat(@ceil(settle_frames) + 1);
    var busy_frames: u32 = 0;

    try testing.expect(reduction_db > 10);

    for (100..600) |frame_index| {
        var dry: Stereo = undefined;

        sine_fill(&dry, @intCast(frame_index), 0.5);
        stereo = dry;

        const was_idle = leveler.idle();

        leveler.process(&stereo, 0);

        if (was_idle) {
            try testing.expectEqual(dry, stereo);
        } else {
            busy_frames += 1;
        }
    }

    try testing.expect(leveler.idle());
    try testing.expect(busy_frames <= busy_frames_max);
    try testing.expect(busy_frames + 2 >= busy_frames_max);
}
