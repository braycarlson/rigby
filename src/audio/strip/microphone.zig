const std = @import("std");

const Stereo = @import("melos").Tune.Stereo;

const Biquad = @import("../biquad.zig");

const assert = std.debug.assert;

const Microphone = @This();

filters: [channel_count][side_count][section_count]Biquad,
flat_frames: [side_count][section_count]u8,
gains_db: [side_count][section_count]f32,

pub const Model = enum(u3) {
    bypass,
    dynamic,
    large_condenser,
    small_condenser,
    ribbon,
    headset,
    laptop,
};

pub const Side = struct {
    low_cut: bool,
    model: Model,
    proximity: f32,

    pub const bypass: Side = .{ .low_cut = false, .model = .bypass, .proximity = 0 };

    pub fn valid(side: Side) bool {
        if (std.math.isNan(side.proximity)) return false;
        if (side.proximity < 0) return false;

        return side.proximity <= 1;
    }
};

pub const Settings = struct {
    source: Side,
    target: Side,

    pub const bypass: Settings = .{ .source = .bypass, .target = .bypass };
};

const Pattern = enum {
    cardioid,
    figure_eight,
    omnidirectional,
};

const Character = struct {
    air_db: f32,
    body_db: f32,
    mid_db: f32,
    pattern: Pattern,
    presence_db: f32,
};

const Shape = struct {
    frequency: f32,
    kind: Biquad.Kind,
    quality: f32,
};

pub const frame_samples: u32 = 480;
pub const sample_rate: u32 = 48000;
const channel_count: u32 = 2;
const flat_frames_settled: u8 = 10;
const glide_step_db: f32 = 0.5;
const low_cut_db: f32 = -12;
const proximity_db_max: f32 = 12;
const residue_settled_max: f32 = 1e-9;
const section_count: u32 = 6;
const side_count: u32 = 2;
const side_source: u32 = 0;
const side_target: u32 = 1;

const shapes = [section_count]Shape{
    .{ .frequency = 80, .kind = .low_shelf, .quality = Biquad.quality_butterworth },
    .{ .frequency = 200, .kind = .low_shelf, .quality = 0.5 },
    .{ .frequency = 150, .kind = .low_shelf, .quality = Biquad.quality_butterworth },
    .{ .frequency = 300, .kind = .peaking, .quality = 1 },
    .{ .frequency = 4000, .kind = .peaking, .quality = 1 },
    .{ .frequency = 10_000, .kind = .high_shelf, .quality = Biquad.quality_butterworth },
};

const characters = std.EnumArray(Model, Character).init(.{
    .bypass = .{
        .air_db = 0,
        .body_db = 0,
        .mid_db = 0,
        .pattern = .omnidirectional,
        .presence_db = 0,
    },
    .dynamic = .{
        .air_db = -6,
        .body_db = -3,
        .mid_db = 1,
        .pattern = .cardioid,
        .presence_db = 4,
    },
    .large_condenser = .{
        .air_db = 3,
        .body_db = 1,
        .mid_db = 1.5,
        .pattern = .cardioid,
        .presence_db = 2,
    },
    .small_condenser = .{
        .air_db = 2,
        .body_db = -1,
        .mid_db = 0,
        .pattern = .cardioid,
        .presence_db = 1,
    },
    .ribbon = .{
        .air_db = -8,
        .body_db = 1,
        .mid_db = 2,
        .pattern = .figure_eight,
        .presence_db = -2,
    },
    .headset = .{
        .air_db = -4,
        .body_db = -6,
        .mid_db = -1,
        .pattern = .omnidirectional,
        .presence_db = 3,
    },
    .laptop = .{
        .air_db = -9,
        .body_db = -12,
        .mid_db = -3,
        .pattern = .omnidirectional,
        .presence_db = 5,
    },
});

const reaches = std.EnumArray(Pattern, f32).init(.{
    .cardioid = 1,
    .figure_eight = 1.5,
    .omnidirectional = 0,
});

comptime {
    assert(frame_samples * 100 == sample_rate);
    assert(side_source != side_target);
    assert(low_cut_db < 0);
    assert(proximity_db_max * reaches.get(.figure_eight) <= Biquad.gain_db_max);
    assert(characters.get(.bypass).pattern == .omnidirectional);
    assert(reaches.get(.omnidirectional) == 0);

    for (std.enums.values(Model)) |model| {
        const character = characters.get(model);

        assert(@abs(character.air_db) <= Biquad.gain_db_max);
        assert(@abs(character.body_db) <= Biquad.gain_db_max);
        assert(@abs(character.mid_db) <= Biquad.gain_db_max);
        assert(@abs(character.presence_db) <= Biquad.gain_db_max);
    }

    const rate: f32 = @floatFromInt(sample_rate);
    const flat_samples: f32 = @floatFromInt(flat_frames_settled * frame_samples);

    for (shapes) |shape| {
        const decay_samples = rate * 2 * shape.quality / (std.math.tau * shape.frequency);

        assert(flat_samples >= 30 * decay_samples);
    }
}

pub fn init(microphone: *Microphone, settings: Settings) void {
    assert(settings.source.valid());
    assert(settings.target.valid());

    microphone.flat_frames = @splat(@splat(0));
    microphone.gains_db = targets_of(settings);

    for (&microphone.filters) |*sides| {
        for (sides, microphone.gains_db) |*filters, gains| {
            for (filters, gains, shapes) |*filter, gain_db, shape| {
                filter.* = Biquad.design(design_of(shape, gain_db));
            }
        }
    }

    assert(microphone.idle() == std.meta.eql(microphone.gains_db, targets_of(.bypass)));
}

pub fn process(microphone: *Microphone, stereo: *Stereo, settings: Settings) void {
    assert(settings.source.valid());
    assert(settings.target.valid());

    microphone.glide(settings);

    const channels = [channel_count]*[frame_samples]f32{ &stereo.left, &stereo.right };

    for (&microphone.filters, channels) |*sides, samples| {
        for (sides, microphone.gains_db) |*filters, gains| {
            for (filters, gains) |*filter, gain_db| section_apply(filter, gain_db, samples);
        }
    }

    microphone.settle();

    assert(stereo.finite());
}

fn section_apply(filter: *Biquad, gain_db: f32, samples: *[frame_samples]f32) void {
    assert(@abs(gain_db) <= Biquad.gain_db_max);
    assert(std.math.isFinite(filter.residue()));

    if (gain_db == 0) {
        if (filter.residue() == 0) return;
    }

    for (samples) |*sample| sample.* = filter.process(sample.*);

    filter.flush();
}

pub fn idle(microphone: *const Microphone) bool {
    assert(microphone.gains_db.len == side_count);
    assert(microphone.filters.len == channel_count);

    for (microphone.gains_db) |gains| {
        for (gains) |gain_db| {
            if (gain_db != 0) return false;
        }
    }

    for (microphone.filters) |sides| {
        for (sides) |filters| {
            for (filters) |filter| {
                if (filter.residue() != 0) return false;
            }
        }
    }

    return true;
}

fn glide(microphone: *Microphone, settings: Settings) void {
    assert(settings.source.valid());
    assert(glide_step_db > 0);

    const targets = targets_of(settings);

    for (&microphone.gains_db, targets, 0..) |*gains, side_targets, side| {
        for (gains, side_targets, shapes, 0..) |*gain_db, target_db, shape, section| {
            if (gain_db.* == target_db) continue;

            const step = std.math.clamp(target_db - gain_db.*, -glide_step_db, glide_step_db);

            gain_db.* += step;

            for (&microphone.filters) |*sides| {
                sides[side][section].retune(design_of(shape, gain_db.*));
            }
        }
    }
}

fn settle(microphone: *Microphone) void {
    assert(microphone.filters.len == channel_count);
    assert(residue_settled_max > 0);

    for (&microphone.flat_frames, microphone.gains_db, 0..) |*counts, gains, side| {
        for (counts, gains, 0..) |*count, gain_db, section| {
            if (gain_db != 0) {
                count.* = 0;

                continue;
            }

            count.* = @min(flat_frames_settled, count.* + 1);

            for (&microphone.filters) |*sides| {
                const filter = &sides[side][section];

                if (count.* == flat_frames_settled) filter.clear();
                if (filter.residue() < residue_settled_max) filter.clear();
            }
        }
    }
}

fn targets_of(settings: Settings) [side_count][section_count]f32 {
    assert(settings.source.valid());
    assert(settings.target.valid());

    var result: [side_count][section_count]f32 = undefined;
    const same = std.meta.eql(settings.source, settings.target);

    result[side_source] = side_targets_of(settings.source, -1);
    result[side_target] = side_targets_of(settings.target, 1);

    for (result[side_source], result[side_target]) |source_db, target_db| {
        if (same) assert(source_db == -target_db);
    }

    return result;
}

fn side_targets_of(side: Side, sign: f32) [section_count]f32 {
    assert(side.valid());
    assert(@abs(sign) == 1);

    const character = characters.get(side.model);
    const bypassed = side.model == .bypass;
    const low_cut_target: f32 = if (bypassed) 0 else if (side.low_cut) low_cut_db else 0;
    const proximity_target = proximity_db_max * side.proximity * reaches.get(character.pattern);

    const result = [section_count]f32{
        sign * low_cut_target,
        sign * proximity_target,
        sign * character.body_db,
        sign * character.mid_db,
        sign * character.presence_db,
        sign * character.air_db,
    };

    for (result) |gain_db| assert(@abs(gain_db) <= Biquad.gain_db_max);

    return result;
}

fn design_of(shape: Shape, gain_db: f32) Biquad.Design {
    assert(shape.frequency > 0);
    assert(@abs(gain_db) <= Biquad.gain_db_max);

    return .{
        .frequency = shape.frequency,
        .gain_db = gain_db,
        .kind = shape.kind,
        .quality = shape.quality,
    };
}

const testing = std.testing;

const probe_frequencies = [_]f32{
    50,
    100,
    160,
    250,
    400,
    630,
    1000,
    1600,
    2500,
    4000,
    6300,
    10_000,
    12_500,
    16_000,
};

const probe_amplitude: f32 = 0.02;
const probe_settle_frames: u32 = 100;
const probe_measure_frames: u32 = 100;

fn probe_at(position: u64) f32 {
    assert(position < @as(u64, probe_settle_frames + probe_measure_frames) * frame_samples);
    assert(probe_frequencies.len > 0);
    assert(probe_amplitude * probe_frequencies.len < 1);

    const rate: f64 = @floatFromInt(sample_rate);
    const time: f64 = @as(f64, @floatFromInt(position)) / rate;
    var sum: f64 = 0;

    for (probe_frequencies) |frequency| sum += @sin(std.math.tau * @as(f64, frequency) * time);

    const result: f32 = @floatCast(probe_amplitude * sum);

    assert(@abs(result) < 1);

    return result;
}

fn responses_measured(settings: Settings) ![probe_frequencies.len]f32 {
    assert(settings.source.valid());
    assert(settings.target.valid());

    const microphone = try testing.allocator.create(Microphone);
    defer testing.allocator.destroy(microphone);

    const count = probe_measure_frames * frame_samples;
    const output = try testing.allocator.alloc(f32, count);
    defer testing.allocator.free(output);

    var stereo: Stereo = undefined;

    microphone.init(settings);

    for (0..probe_settle_frames + probe_measure_frames) |frame_index| {
        for (&stereo.left, &stereo.right, 0..) |*left, *right, offset| {
            left.* = probe_at(frame_index * frame_samples + offset);
            right.* = left.*;
        }

        microphone.process(&stereo, settings);

        try testing.expectEqualSlices(f32, &stereo.left, &stereo.right);

        if (frame_index < probe_settle_frames) continue;

        const start = (frame_index - probe_settle_frames) * frame_samples;

        @memcpy(output[start..][0..frame_samples], &stereo.left);
    }

    var result: [probe_frequencies.len]f32 = undefined;
    const first: u64 = probe_settle_frames * frame_samples;

    for (&result, probe_frequencies) |*response_db, frequency| {
        const amplitude: f64 = amplitude_at(output, .{ .first = first, .frequency = frequency });

        response_db.* = @floatCast(20 * @log10(amplitude / probe_amplitude));
    }

    return result;
}

const Bin = struct {
    first: u64,
    frequency: f32,
};

fn amplitude_at(samples: []const f32, bin: Bin) f64 {
    assert(samples.len > 0);
    assert(bin.frequency > 0);

    const rate: f64 = @floatFromInt(sample_rate);
    var real: f64 = 0;
    var imaginary: f64 = 0;

    for (samples, 0..) |sample, offset| {
        const position: f64 = @floatFromInt(bin.first + offset);
        const angle = std.math.tau * @as(f64, bin.frequency) * position / rate;

        real += sample * @cos(angle);
        imaginary += sample * @sin(angle);
    }

    const count: f64 = @floatFromInt(samples.len);
    const result = 2 * @sqrt(real * real + imaginary * imaginary) / count;

    assert(result >= 0);

    return result;
}

fn tilt_db(settings: Settings) !f32 {
    assert(settings.source.valid());
    assert(settings.target.valid());
    assert(probe_frequencies[1] == 100);
    assert(probe_frequencies[6] == 1000);

    const responses = try responses_measured(settings);
    const result = responses[1] - responses[6];

    assert(!std.math.isNan(result));

    return result;
}

test "a source and a target of the same model and settings cancel within 0.1 dB" {
    for (std.enums.values(Model)) |model| {
        for ([_]bool{ false, true }) |low_cut| {
            for ([_]f32{ 0, 1 }) |proximity| {
                const side: Side = .{ .low_cut = low_cut, .model = model, .proximity = proximity };
                const responses = try responses_measured(.{ .source = side, .target = side });

                for (responses) |response_db| {
                    try testing.expectApproxEqAbs(@as(f32, 0), response_db, 0.1);
                }
            }
        }
    }
}

test "each model alone colours the voice, and neutralizing it as the source undoes that" {
    for (std.enums.values(Model)) |model| {
        const side: Side = .{ .low_cut = true, .model = model, .proximity = 0.5 };
        const applied = try responses_measured(.{ .source = .bypass, .target = side });
        const neutralized = try responses_measured(.{ .source = side, .target = .bypass });
        var spread_db: f32 = 0;

        for (applied, neutralized) |applied_db, neutralized_db| {
            try testing.expectApproxEqAbs(-applied_db, neutralized_db, 0.1);

            spread_db = @max(spread_db, @abs(applied_db));
        }

        if (model == .bypass) {
            try testing.expect(spread_db < 1e-3);
        } else {
            try testing.expect(spread_db > 3);
        }
    }
}

test "proximity lifts the bass against 1 kHz, neutralizing it cuts the bass, and omni has none" {
    for ([_]Model{ .dynamic, .large_condenser, .small_condenser, .ribbon }) |model| {
        const far: Side = .{ .low_cut = false, .model = model, .proximity = 0 };
        const near: Side = .{ .low_cut = false, .model = model, .proximity = 1 };
        const lift_db = try tilt_db(.{ .source = .bypass, .target = near });
        const flat_db = try tilt_db(.{ .source = .bypass, .target = far });
        const cut_db = try tilt_db(.{ .source = near, .target = .bypass });
        const kept_db = try tilt_db(.{ .source = far, .target = .bypass });

        try testing.expect(lift_db - flat_db > 6);
        try testing.expect(cut_db - kept_db < -6);
    }

    for ([_]Model{ .headset, .laptop }) |model| {
        const far: Side = .{ .low_cut = false, .model = model, .proximity = 0 };
        const near: Side = .{ .low_cut = false, .model = model, .proximity = 1 };
        const near_db = try tilt_db(.{ .source = .bypass, .target = near });
        const far_db = try tilt_db(.{ .source = .bypass, .target = far });

        try testing.expectApproxEqAbs(far_db, near_db, 1e-4);
    }
}

test "a changed model glides, and the bypassed stage settles back to idle" {
    const microphone = try testing.allocator.create(Microphone);
    defer testing.allocator.destroy(microphone);

    const ribbon: Side = .{ .low_cut = true, .model = .ribbon, .proximity = 1 };
    const settings: Settings = .{ .source = .bypass, .target = ribbon };
    var stereo: Stereo = undefined;

    microphone.init(.bypass);

    try testing.expect(microphone.idle());

    for (0..40) |frame_index| {
        for (&stereo.left, 0..) |*sample, offset| sample.* = probe_at(frame_index * 480 + offset);

        stereo.right = stereo.left;
        microphone.process(&stereo, settings);

        const travelled: f32 = @floatFromInt(frame_index + 1);
        const gain_db = microphone.gains_db[side_target][1];

        try testing.expectEqual(@min(18, travelled * glide_step_db), gain_db);
    }

    const glide_frames_max: u32 = 18 * 2;
    var busy_frames: u32 = 0;

    for (40..140) |frame_index| {
        var dry: Stereo = undefined;

        for (&dry.left, 0..) |*sample, offset| sample.* = probe_at(frame_index * 480 + offset);

        dry.right = dry.left;
        stereo = dry;

        const was_idle = microphone.idle();

        microphone.process(&stereo, .bypass);

        if (was_idle) {
            try testing.expectEqual(dry, stereo);
        } else {
            busy_frames += 1;
        }
    }

    try testing.expect(microphone.idle());
    try testing.expect(busy_frames <= glide_frames_max + flat_frames_settled);
    try testing.expect(busy_frames >= glide_frames_max);
}
