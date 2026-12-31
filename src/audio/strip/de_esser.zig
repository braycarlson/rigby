const std = @import("std");

const Stereo = @import("melos").Tune.Stereo;

const Biquad = @import("../biquad.zig");
const dynamics = @import("dynamics.zig");

const assert = std.debug.assert;

const DeEsser = @This();

crossovers: [channel_count]Crossover,
frequency_hz: f32,
mix: f32,
reduction_db: f32,

pub const Settings = struct {
    attack_ms: f32,
    frequency_hz: f32,
    ratio: f32,
    release_ms: f32,
    threshold_db: f32,

    pub fn active(settings: *const Settings) bool {
        assert(settings.valid());
        assert(ratio_max > 1);

        return settings.ratio > 1;
    }

    pub fn valid(settings: *const Settings) bool {
        if (!(settings.attack_ms >= attack_ms_min)) return false;
        if (!(settings.attack_ms <= attack_ms_max)) return false;
        if (!(settings.frequency_hz >= frequency_hz_min)) return false;
        if (!(settings.frequency_hz <= frequency_hz_max)) return false;
        if (!(settings.ratio >= 1)) return false;
        if (!(settings.ratio <= ratio_max)) return false;
        if (!(settings.release_ms >= release_ms_min)) return false;
        if (!(settings.release_ms <= release_ms_max)) return false;
        if (!(settings.threshold_db >= threshold_db_min)) return false;

        return settings.threshold_db <= 0;
    }
};

const Crossover = struct {
    highs: [2]Biquad,
    lows: [2]Biquad,

    fn split(crossover: *Crossover, sample: f32) Split {
        assert(std.math.isFinite(sample));
        assert(crossover.lows.len == crossover.highs.len);

        const low = crossover.lows[1].process(crossover.lows[0].process(sample));
        const high = crossover.highs[1].process(crossover.highs[0].process(sample));

        return .{ .high = high, .low = low };
    }

    fn flush(crossover: *Crossover) void {
        assert(crossover.lows.len == crossover.highs.len);
        assert(crossover.lows.len == 2);

        for (&crossover.lows, &crossover.highs) |*low, *high| {
            low.flush();
            high.flush();
        }
    }
};

const Split = struct {
    high: f32,
    low: f32,
};

const Plan = struct {
    attack: f32,
    mix: dynamics.Ramp,
    release_step_db: f32,
    slope: f32,
    threshold_db: f32,
};

pub const frame_samples: u32 = 480;
pub const sample_rate: u32 = 48000;
const attack_ms_max: f32 = 10;
const attack_ms_min: f32 = 0.1;
const channel_count: u32 = 2;
const frequency_hz_max: f32 = 12_000;
const frequency_hz_min: f32 = 2_000;
const frequency_step_max: f32 = 1.0594631;
const knee: dynamics.Knee = .{ .width_db = 6 };
const level_floor: f32 = 1e-6;
const ratio_max: f32 = 10;
const recovery_db: f32 = 6;
const release_ms_max: f32 = 120;
const release_ms_min: f32 = 10;
const threshold_db_min: f32 = -60;

comptime {
    assert(frame_samples * 100 == sample_rate);
    assert(dynamics.frame_samples == frame_samples);
    assert(dynamics.sample_rate == sample_rate);
    assert(frequency_hz_min < frequency_hz_max);
    assert(frequency_hz_max < @as(f32, @floatFromInt(sample_rate)) / 2);
    assert(attack_ms_min < attack_ms_max);
    assert(release_ms_min < release_ms_max);
    assert(frequency_step_max > 1);
}

pub fn init(de_esser: *DeEsser, settings: *const Settings) void {
    assert(settings.valid());
    assert(channel_count == 2);

    de_esser.frequency_hz = settings.frequency_hz;
    de_esser.mix = if (settings.active()) 1 else 0;
    de_esser.reduction_db = 0;

    for (&de_esser.crossovers) |*crossover| crossover.* = crossover_of(settings.frequency_hz);

    assert(de_esser.idle() == !settings.active());
}

pub fn process(de_esser: *DeEsser, stereo: *Stereo, settings: *const Settings) void {
    assert(settings.valid());
    assert(de_esser.mix >= 0);
    assert(de_esser.mix <= 1);

    const mix_target: f32 = if (settings.active()) 1 else 0;

    if (de_esser.mix == 0) {
        if (mix_target == 0) return;

        de_esser.engage(settings.frequency_hz);
    } else {
        de_esser.glide(settings.frequency_hz);
    }

    const mix: dynamics.Ramp = .{ .end = mix_target, .start = de_esser.mix };

    de_esser.frame_apply(stereo, plan_of(settings, mix));
    de_esser.mix = mix_target;

    if (mix_target == 0) de_esser.disengage();

    assert(stereo.finite());
    assert(de_esser.reduction_db >= 0);
}

pub fn idle(de_esser: *const DeEsser) bool {
    assert(de_esser.mix >= 0);
    assert(de_esser.reduction_db >= 0);

    if (de_esser.mix != 0) return false;

    assert(de_esser.reduction_db == 0);

    return true;
}

fn engage(de_esser: *DeEsser, frequency_hz: f32) void {
    assert(frequency_hz >= frequency_hz_min);
    assert(frequency_hz <= frequency_hz_max);
    assert(de_esser.mix == 0);
    assert(de_esser.reduction_db == 0);

    de_esser.frequency_hz = frequency_hz;

    for (&de_esser.crossovers) |*crossover| crossover.* = crossover_of(frequency_hz);
}

fn disengage(de_esser: *DeEsser) void {
    assert(de_esser.mix == 0);
    assert(de_esser.crossovers.len == channel_count);

    de_esser.reduction_db = 0;

    for (&de_esser.crossovers) |*crossover| {
        for (&crossover.lows, &crossover.highs) |*low, *high| {
            low.clear();
            high.clear();
        }
    }
}

fn glide(de_esser: *DeEsser, target_hz: f32) void {
    assert(target_hz >= frequency_hz_min);
    assert(de_esser.frequency_hz >= frequency_hz_min);

    if (de_esser.frequency_hz == target_hz) return;

    const ratio = target_hz / de_esser.frequency_hz;
    const step = std.math.clamp(ratio, 1.0 / frequency_step_max, frequency_step_max);
    const frequency_hz = if (step == ratio) target_hz else de_esser.frequency_hz * step;

    de_esser.frequency_hz = std.math.clamp(frequency_hz, frequency_hz_min, frequency_hz_max);

    for (&de_esser.crossovers) |*crossover| {
        for (&crossover.lows, &crossover.highs) |*low, *high| {
            low.retune(pass_of(.low_pass, de_esser.frequency_hz));
            high.retune(pass_of(.high_pass, de_esser.frequency_hz));
        }
    }
}

fn frame_apply(de_esser: *DeEsser, stereo: *Stereo, plan: Plan) void {
    assert(plan.slope >= 0);
    assert(plan.release_step_db > 0);

    var reduction_db = de_esser.reduction_db;

    for (&stereo.left, &stereo.right, 0..) |*left, *right, index| {
        const left_bands = de_esser.crossovers[0].split(left.*);
        const right_bands = de_esser.crossovers[1].split(right.*);
        const peak = @max(@abs(left_bands.high), @abs(right_bands.high));
        const over_db = level_db_of(peak) - plan.threshold_db;
        const target_db = plan.slope * dynamics.knee_of(over_db, knee);

        reduction_db = if (target_db > reduction_db)
            target_db + (reduction_db - target_db) * plan.attack
        else
            @max(target_db, reduction_db - plan.release_step_db);

        const gain = dynamics.gain_of(-reduction_db);
        const mix = plan.mix.at(@intCast(index));
        const left_wet = left_bands.low + gain * left_bands.high;
        const right_wet = right_bands.low + gain * right_bands.high;

        left.* += mix * (left_wet - left.*);
        right.* += mix * (right_wet - right.*);
    }

    for (&de_esser.crossovers) |*crossover| crossover.flush();

    de_esser.reduction_db = @max(0, reduction_db);
}

fn plan_of(settings: *const Settings, mix: dynamics.Ramp) Plan {
    assert(settings.valid());
    assert(mix.end >= 0);

    const rate: f32 = @floatFromInt(sample_rate);
    const release_samples: f32 = settings.release_ms * rate / 1000;

    const result: Plan = .{
        .attack = dynamics.coefficient_of(settings.attack_ms),
        .mix = mix,
        .release_step_db = recovery_db / release_samples,
        .slope = 1 - 1 / settings.ratio,
        .threshold_db = settings.threshold_db,
    };

    assert(result.slope >= 0);
    assert(result.slope < 1);

    return result;
}

fn level_db_of(peak: f32) f32 {
    assert(peak >= 0);
    assert(std.math.isFinite(peak));

    const result = 20 * @log10(@max(peak, level_floor));

    assert(result >= -121);

    return result;
}

fn crossover_of(frequency_hz: f32) Crossover {
    assert(frequency_hz >= frequency_hz_min);
    assert(frequency_hz <= frequency_hz_max);

    const low = Biquad.design(pass_of(.low_pass, frequency_hz));
    const high = Biquad.design(pass_of(.high_pass, frequency_hz));

    return .{ .highs = .{ high, high }, .lows = .{ low, low } };
}

fn pass_of(kind: Biquad.Kind, frequency_hz: f32) Biquad.Design {
    assert(kind == .low_pass or kind == .high_pass);
    assert(frequency_hz > 0);

    return .{
        .frequency = frequency_hz,
        .gain_db = 0,
        .kind = kind,
        .quality = Biquad.quality_butterworth,
    };
}

const testing = std.testing;

const Tone = struct {
    amplitude: f32,
    frequency: f32,
};

const Burst = struct {
    left: Tone,
    right: Tone,
};

const Span = struct {
    first: u64,
    frequency: f32,
};

const bed: Tone = .{ .amplitude = 0.25, .frequency = 300 };

const sibilant: Settings = .{
    .attack_ms = 0.5,
    .frequency_hz = 5000,
    .ratio = 8,
    .release_ms = 60,
    .threshold_db = -40,
};

const burst_frames: u32 = 40;
const burst_start_frames: u32 = 20;
const burst_measure_frames: u32 = 10;
const frames_total: u32 = burst_start_frames + burst_frames + 20;

fn tone_at(tone: Tone, position: u64) f32 {
    assert(position < @as(u64, frames_total) * frame_samples);
    assert(tone.amplitude >= 0);
    assert(tone.frequency > 0);

    const rate: f64 = @floatFromInt(sample_rate);
    const time: f64 = @as(f64, @floatFromInt(position)) / rate;
    const angle = std.math.tau * @as(f64, tone.frequency) * time;
    const result: f32 = @floatCast(tone.amplitude * @sin(angle));

    assert(@abs(result) <= tone.amplitude);

    return result;
}

fn amplitude_at(samples: []const f32, span: Span) f64 {
    assert(samples.len > 0);
    assert(span.frequency > 0);

    const rate: f64 = @floatFromInt(sample_rate);
    var real: f64 = 0;
    var imaginary: f64 = 0;

    for (samples, 0..) |sample, offset| {
        const position: f64 = @floatFromInt(span.first + offset);
        const angle = std.math.tau * @as(f64, span.frequency) * position / rate;

        real += sample * @cos(angle);
        imaginary += sample * @sin(angle);
    }

    const count: f64 = @floatFromInt(samples.len);
    const result = 2 * @sqrt(real * real + imaginary * imaginary) / count;

    assert(result >= 0);

    return result;
}

const Recording = struct {
    input: [2][burst_measure_frames * frame_samples]f32,
    output: [2][burst_measure_frames * frame_samples]f32,
};

fn burst_record(settings: *const Settings, burst: Burst, recording: *Recording) !void {
    assert(settings.valid());
    assert(burst.left.amplitude + bed.amplitude <= 1);
    assert(burst.right.amplitude + bed.amplitude <= 1);
    assert(burst_measure_frames < burst_frames);

    const de_esser = try testing.allocator.create(DeEsser);
    defer testing.allocator.destroy(de_esser);

    const measure_start = burst_start_frames + burst_frames - burst_measure_frames;
    var dry: Stereo = undefined;
    var stereo: Stereo = undefined;

    de_esser.init(settings);

    for (0..frames_total) |frame_index| {
        const sounding = frame_index >= burst_start_frames and
            frame_index < burst_start_frames + burst_frames;

        for (&dry.left, &dry.right, 0..) |*left, *right, offset| {
            const position = frame_index * frame_samples + offset;
            const left_burst = if (sounding) tone_at(burst.left, position) else 0;
            const right_burst = if (sounding) tone_at(burst.right, position) else 0;

            left.* = tone_at(bed, position) + left_burst;
            right.* = tone_at(bed, position) + right_burst;
        }

        stereo = dry;
        de_esser.process(&stereo, settings);

        if (frame_index < measure_start) continue;
        if (frame_index >= measure_start + burst_measure_frames) continue;

        const start = (frame_index - measure_start) * frame_samples;

        @memcpy(recording.input[0][start..][0..frame_samples], &dry.left);
        @memcpy(recording.input[1][start..][0..frame_samples], &dry.right);
        @memcpy(recording.output[0][start..][0..frame_samples], &stereo.left);
        @memcpy(recording.output[1][start..][0..frame_samples], &stereo.right);
    }
}

fn change_db(recording: *const Recording, channel: u32, frequency: f32) f32 {
    assert(channel < 2);
    assert(frequency > 0);

    const first: u64 = (burst_start_frames + burst_frames - burst_measure_frames) * frame_samples;
    const span: Span = .{ .first = first, .frequency = frequency };
    const before: f64 = amplitude_at(&recording.input[channel], span);
    const after: f64 = amplitude_at(&recording.output[channel], span);
    const result: f32 = @floatCast(20 * @log10(after / before));

    assert(!std.math.isNan(result));

    return result;
}

test "a 7 kHz burst over a 300 Hz tone loses at least 6 dB while the tone stays within 0.5 dB" {
    const recording = try testing.allocator.create(Recording);
    defer testing.allocator.destroy(recording);

    const burst: Tone = .{ .amplitude = 0.25, .frequency = 7000 };

    try burst_record(&sibilant, .{ .left = burst, .right = burst }, recording);

    for ([_]u32{ 0, 1 }) |channel| {
        const sibilance_db = change_db(recording, channel, 7000);
        const bed_db = change_db(recording, channel, 300);

        try testing.expect(sibilance_db < -6);
        try testing.expectApproxEqAbs(@as(f32, 0), bed_db, 0.5);
    }
}

test "a burst on the left pulls the quiet right high band down by the same gain" {
    const recording = try testing.allocator.create(Recording);
    defer testing.allocator.destroy(recording);

    const loud: Tone = .{ .amplitude = 0.25, .frequency = 7000 };
    const quiet: Tone = .{ .amplitude = 0.002, .frequency = 7000 };

    try burst_record(&sibilant, .{ .left = loud, .right = quiet }, recording);

    const left_db = change_db(recording, 0, 7000);
    const right_db = change_db(recording, 1, 7000);

    try testing.expect(left_db < -6);
    try testing.expectApproxEqAbs(left_db, right_db, 0.05);

    try burst_record(&sibilant, .{ .left = quiet, .right = quiet }, recording);

    try testing.expectApproxEqAbs(@as(f32, 0), change_db(recording, 1, 7000), 0.05);
}

test "after the burst the reduction recovers 6 dB in each release time" {
    const de_esser = try testing.allocator.create(DeEsser);
    defer testing.allocator.destroy(de_esser);

    const burst: Tone = .{ .amplitude = 0.5, .frequency = 8000 };
    const count: f32 = @floatFromInt(frame_samples);
    const per_frame_db: f32 = recovery_db * 10 / sibilant.release_ms;
    const ring_db_max = 10 * per_frame_db / count;
    var stereo: Stereo = undefined;

    de_esser.init(&sibilant);

    for (0..20) |frame_index| {
        for (&stereo.left, 0..) |*sample, offset| {
            sample.* = tone_at(burst, frame_index * frame_samples + offset);
        }

        stereo.right = stereo.left;
        de_esser.process(&stereo, &sibilant);
    }

    const peak_db: f32 = de_esser.reduction_db;
    const rounding_db = count * std.math.floatEps(f32) * peak_db;
    const frames_to_zero: u32 = @intFromFloat(@ceil(peak_db / per_frame_db) + 1);
    var reduction_db_previous = peak_db;

    try testing.expect(peak_db > 20);

    for (0..frames_to_zero) |frame_index| {
        stereo = Stereo.silent;
        de_esser.process(&stereo, &sibilant);

        const recovered_db = reduction_db_previous - de_esser.reduction_db;

        reduction_db_previous = de_esser.reduction_db;

        try testing.expect(recovered_db <= per_frame_db + rounding_db);

        if (frame_index == 0) {
            try testing.expect(recovered_db >= per_frame_db - ring_db_max);
        } else if (de_esser.reduction_db > 0) {
            try testing.expectApproxEqAbs(per_frame_db, recovered_db, rounding_db);
        } else {
            try testing.expect(recovered_db >= 0);
        }
    }

    try testing.expectEqual(@as(f32, 0), de_esser.reduction_db);
}

test "below the threshold the split bands add back to a flat response at every frequency" {
    const de_esser = try testing.allocator.create(DeEsser);
    defer testing.allocator.destroy(de_esser);

    const sweep = [_]f32{ 100, 1000, 3000, 5000, 7000, 12_000, 18_000 };
    const output = try testing.allocator.alloc(f32, 40 * frame_samples);
    defer testing.allocator.free(output);

    for (sweep) |frequency| {
        const tone: Tone = .{ .amplitude = 0.001, .frequency = frequency };
        var stereo: Stereo = undefined;

        de_esser.init(&sibilant);

        for (0..60) |frame_index| {
            for (&stereo.left, 0..) |*sample, offset| {
                sample.* = tone_at(tone, frame_index * frame_samples + offset);
            }

            stereo.right = stereo.left;
            de_esser.process(&stereo, &sibilant);

            if (frame_index < 20) continue;

            @memcpy(output[(frame_index - 20) * frame_samples ..][0..frame_samples], &stereo.left);
        }

        const span: Span = .{ .first = 20 * frame_samples, .frequency = frequency };
        const measured = amplitude_at(output, span);

        try testing.expectApproxEqAbs(@as(f64, tone.amplitude), measured, tone.amplitude * 1e-3);
        try testing.expectEqual(@as(f32, 0), de_esser.reduction_db);
    }
}

test "switching on and off crossfades over a frame, then the stage stops touching the samples" {
    const de_esser = try testing.allocator.create(DeEsser);
    defer testing.allocator.destroy(de_esser);

    const off: Settings = .{
        .attack_ms = 1,
        .frequency_hz = 6000,
        .ratio = 1,
        .release_ms = 60,
        .threshold_db = -30,
    };

    var dry: Stereo = undefined;
    var stereo: Stereo = undefined;
    var last: f32 = 0;
    var jump_max: f32 = 0;

    de_esser.init(&off);

    for (0..60) |frame_index| {
        const tone: Tone = .{ .amplitude = 0.3, .frequency = 150 };

        const settings = switch (frame_index) {
            10...29 => sibilant,
            else => off,
        };

        for (&dry.left, 0..) |*sample, offset| {
            sample.* = tone_at(tone, frame_index * frame_samples + offset);
        }

        dry.right = dry.left;
        stereo = dry;
        de_esser.process(&stereo, &settings);

        for (stereo.left) |sample| {
            jump_max = @max(jump_max, @abs(sample - last));
            last = sample;
        }

        if (frame_index >= 31) try testing.expectEqualSlices(f32, &dry.left, &stereo.left);
    }

    try testing.expect(de_esser.idle());
    try testing.expect(jump_max < 0.01);
}
