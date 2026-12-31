const std = @import("std");

const Stereo = @import("melos").Tune.Stereo;

const dynamics = @import("dynamics.zig");

const assert = std.debug.assert;

const Saturation = @This();

blockers: [channel_count]Blocker,
compander: f32,
crunch: f32,
drive_db: f32,
envelopes: [channel_count]f32,
mix: f32,

pub const Tube = enum(u1) {
    velvet,
    crunch,
};

pub const Settings = struct {
    compander: bool,
    drive: f32,
    tube: Tube,

    pub const off: Settings = .{ .compander = false, .drive = 0, .tube = .velvet };

    pub fn valid(settings: Settings) bool {
        if (std.math.isNan(settings.drive)) return false;
        if (settings.drive < 0) return false;

        return settings.drive <= 1;
    }
};

const Blocker = struct {
    input: f32,
    output: f32,

    const rest: Blocker = .{ .input = 0, .output = 0 };

    fn apply(blocker: *Blocker, sample: f32) void {
        assert(std.math.isFinite(sample));
        assert(blocker_pole < 1);

        const result = dynamics.flushed(sample - blocker.input + blocker_pole * blocker.output);

        blocker.input = sample;
        blocker.output = result;
    }
};

const Curve = struct {
    bias: f32,
    hardness: f32,
    offset: f32,
    scale: f32,

    fn of(shape: Shape) Curve {
        assert(shape.hardness > 0);
        assert(shape.bias >= 0);

        const offset = std.math.tanh(shape.hardness * shape.bias);

        const result: Curve = .{
            .bias = shape.hardness * shape.bias,
            .hardness = shape.hardness,
            .offset = offset,
            .scale = 1.0 / (shape.hardness * (1 - offset * offset)),
        };

        assert(result.scale > 0);

        return result;
    }

    fn shaped(curve: Curve, sample: f32) f32 {
        assert(std.math.isFinite(sample));
        assert(curve.scale > 0);

        const bent = std.math.tanh(curve.hardness * sample + curve.bias);
        const result = (bent - curve.offset) * curve.scale;

        assert(std.math.isFinite(result));

        return result;
    }
};

const Shape = struct {
    bias: f32,
    hardness: f32,
};

const Shaping = struct {
    crunch: f32,
    sample: f32,
};

const Plan = struct {
    compander: dynamics.Ramp,
    crunch: dynamics.Ramp,
    drive_db: dynamics.Ramp,
    makeup: dynamics.Ramp,
    mix: dynamics.Ramp,
};

const Point = struct {
    compander: f32,
    crunch: f32,
    drive_db: f32,
    makeup: f32,
    mix: f32,
};

const Tone = struct {
    crunch: f32,
    drive_db: f32,
};

pub const frame_samples: u32 = 480;
pub const sample_rate: u32 = 48000;
const blocker_hz: f32 = 10;
const blocker_pole: f32 = 1 - std.math.tau * blocker_hz / @as(f32, @floatFromInt(sample_rate));
const channel_count: u32 = 2;
const compander_attack: f32 = dynamics.coefficient_of(10);
const compander_range_db: f32 = 24;
const compander_release: f32 = dynamics.coefficient_of(100);
const compander_slope: f32 = 0.8;
const nominal_amplitude: f32 = @sqrt(2 * nominal_power);
const nominal_db: f32 = -18;
const nominal_power: f32 = std.math.pow(f32, 10, nominal_db / 10.0);
const power_floor: f32 = 1e-12;
const quadrature_count: u32 = 32;

const curves = std.EnumArray(Tube, Curve).init(.{
    .velvet = Curve.of(.{ .bias = 0.25, .hardness = 1 }),
    .crunch = Curve.of(.{ .bias = 0.15, .hardness = 2.5 }),
});

const drive_db_max = std.EnumArray(Tube, f32).init(.{
    .velvet = 12,
    .crunch = 24,
});

comptime {
    assert(frame_samples * 100 == sample_rate);
    assert(dynamics.frame_samples == frame_samples);
    assert(dynamics.sample_rate == sample_rate);
    assert(blocker_pole > 0.99);
    assert(blocker_pole < 1);
    assert(@abs(10 * @log10(nominal_power) - nominal_db) < 1e-3);
    assert(drive_db_max.get(.velvet) < drive_db_max.get(.crunch));
    assert(curves.get(.velvet).hardness < curves.get(.crunch).hardness);
    assert(quadrature_count % 4 == 0);
}

pub fn init(saturation: *Saturation, settings: Settings) void {
    assert(settings.valid());
    assert(channel_count == 2);

    saturation.mix = if (settings.drive > 0) 1 else 0;
    saturation.rest(settings);

    assert(saturation.idle() == (settings.drive == 0));
}

pub fn process(saturation: *Saturation, stereo: *Stereo, settings: Settings) void {
    assert(settings.valid());
    assert(saturation.mix >= 0);
    assert(saturation.mix <= 1);

    const mix_target: f32 = if (settings.drive > 0) 1 else 0;

    if (saturation.mix == 0) {
        if (mix_target == 0) return;

        saturation.rest(settings);
    }

    const start: Tone = .{ .crunch = saturation.crunch, .drive_db = saturation.drive_db };
    const end: Tone = .{ .crunch = crunch_of(settings), .drive_db = drive_db_of(settings) };

    const plan: Plan = .{
        .compander = .{ .end = compander_of(settings), .start = saturation.compander },
        .crunch = .{ .end = end.crunch, .start = start.crunch },
        .drive_db = .{ .end = end.drive_db, .start = start.drive_db },
        .makeup = .{ .end = makeup_of(end), .start = makeup_of(start) },
        .mix = .{ .end = mix_target, .start = saturation.mix },
    };

    saturation.frame_apply(stereo, plan);
    saturation.compander = plan.compander.end;
    saturation.crunch = end.crunch;
    saturation.drive_db = end.drive_db;
    saturation.mix = mix_target;

    if (mix_target == 0) saturation.rest(settings);

    assert(stereo.finite());
}

pub fn idle(saturation: *const Saturation) bool {
    assert(saturation.mix >= 0);
    assert(saturation.mix <= 1);

    return saturation.mix == 0;
}

fn rest(saturation: *Saturation, settings: Settings) void {
    assert(settings.valid());
    assert(nominal_power > 0);

    saturation.blockers = @splat(Blocker.rest);
    saturation.compander = compander_of(settings);
    saturation.crunch = crunch_of(settings);
    saturation.drive_db = drive_db_of(settings);
    saturation.envelopes = @splat(nominal_power);
}

fn frame_apply(saturation: *Saturation, stereo: *Stereo, plan: Plan) void {
    assert(plan.mix.start >= 0);
    assert(plan.makeup.end >= 1);

    for (&stereo.left, &stereo.right, 0..) |*left, *right, index| {
        const position: u32 = @intCast(index);

        const point: Point = .{
            .compander = plan.compander.at(position),
            .crunch = plan.crunch.at(position),
            .drive_db = plan.drive_db.at(position),
            .makeup = plan.makeup.at(position),
            .mix = plan.mix.at(position),
        };

        left.* = saturation.sample_apply(0, left.*, &point);
        right.* = saturation.sample_apply(1, right.*, &point);
    }
}

fn sample_apply(saturation: *Saturation, channel: u32, sample: f32, point: *const Point) f32 {
    assert(channel < channel_count);
    assert(std.math.isFinite(sample));

    const envelope = &saturation.envelopes[channel];
    const power = sample * sample;
    const coefficient = if (power > envelope.*) compander_attack else compander_release;

    envelope.* = dynamics.flushed(power + (envelope.* - power) * coefficient);

    const level_db = 10 * @log10(@max(envelope.*, power_floor));
    const swing_db = (nominal_db - level_db) * compander_slope;
    const reach_db = std.math.clamp(swing_db, -compander_range_db, compander_range_db);
    const drive: f32 = dynamics.gain_of(point.drive_db + point.compander * reach_db);
    const shaped: f32 = shaped_of(.{ .crunch = point.crunch, .sample = sample * drive });

    saturation.blockers[channel].apply(shaped / drive);

    const wet = saturation.blockers[channel].output * point.makeup;
    const result = sample + point.mix * (wet - sample);

    assert(std.math.isFinite(result));

    return result;
}

fn shaped_of(shaping: Shaping) f32 {
    assert(shaping.crunch >= 0);
    assert(shaping.crunch <= 1);

    const velvet_part = if (shaping.crunch < 1) curves.get(.velvet).shaped(shaping.sample) else 0;
    const crunch_part = if (shaping.crunch > 0) curves.get(.crunch).shaped(shaping.sample) else 0;
    const result = velvet_part + (crunch_part - velvet_part) * shaping.crunch;

    assert(std.math.isFinite(result));

    return result;
}

fn makeup_of(tone: Tone) f32 {
    assert(tone.drive_db >= 0);
    assert(tone.drive_db <= drive_db_max.get(.crunch));

    const peak = nominal_amplitude * dynamics.gain_of(tone.drive_db);
    const count: f32 = @floatFromInt(quadrature_count);
    var fundamental: f32 = 0;

    for (0..quadrature_count) |index| {
        const angle = std.math.tau * (@as(f32, @floatFromInt(index)) + 0.5) / count;
        const sine = @sin(angle);

        fundamental += shaped_of(.{ .crunch = tone.crunch, .sample = peak * sine }) * sine;
    }

    fundamental *= 2 / count;

    const result = @max(1, peak / fundamental);

    assert(fundamental > 0);
    assert(result >= 1);

    return result;
}

fn compander_of(settings: Settings) f32 {
    assert(settings.valid());
    assert(compander_range_db > 0);

    return if (settings.compander) 1 else 0;
}

fn crunch_of(settings: Settings) f32 {
    assert(settings.valid());
    assert(@typeInfo(Tube).@"enum".field_names.len == 2);

    return switch (settings.tube) {
        .velvet => 0,
        .crunch => 1,
    };
}

fn drive_db_of(settings: Settings) f32 {
    assert(settings.valid());
    assert(drive_db_max.get(settings.tube) > 0);

    const result = settings.drive * drive_db_max.get(settings.tube);

    assert(result >= 0);
    assert(result <= drive_db_max.get(.crunch));

    return result;
}

const testing = std.testing;

const Sine = struct {
    amplitude: f32,
    frequency: f32,
};

const harmonic_count: u32 = 10;
const measure_frames: u32 = 20;
const settle_frames: u32 = 100;

fn sine_at(sine: Sine, position: u64) f32 {
    assert(position < @as(u64, settle_frames + measure_frames) * frame_samples);
    assert(sine.amplitude > 0);
    assert(sine.frequency > 0);

    const rate: f64 = @floatFromInt(sample_rate);
    const time: f64 = @as(f64, @floatFromInt(position)) / rate;
    const angle = std.math.tau * @as(f64, sine.frequency) * time;
    const result: f32 = @floatCast(sine.amplitude * @sin(angle));

    assert(@abs(result) <= sine.amplitude);

    return result;
}

fn power_at(samples: []const f32, frequency: f64) f64 {
    assert(samples.len > 0);
    assert(frequency > 0);

    const rate: f64 = @floatFromInt(sample_rate);
    var real: f64 = 0;
    var imaginary: f64 = 0;

    for (samples, 0..) |sample, offset| {
        const angle = std.math.tau * frequency * @as(f64, @floatFromInt(offset)) / rate;

        real += sample * @cos(angle);
        imaginary += sample * @sin(angle);
    }

    const count: f64 = @floatFromInt(samples.len);
    const denominator: f64 = count * count;
    const result = 4 * (real * real + imaginary * imaginary) / denominator;

    assert(result >= 0);

    return result;
}

fn render(settings: Settings, sine: Sine, output: []f32) !void {
    assert(settings.valid());
    assert(sine.amplitude <= 1);
    assert(output.len == measure_frames * frame_samples);

    const saturation = try testing.allocator.create(Saturation);
    defer testing.allocator.destroy(saturation);

    var stereo: Stereo = undefined;

    saturation.init(settings);

    for (0..settle_frames + measure_frames) |frame_index| {
        for (&stereo.left, 0..) |*sample, offset| {
            sample.* = sine_at(sine, frame_index * frame_samples + offset);
        }

        stereo.right = stereo.left;
        saturation.process(&stereo, settings);

        try testing.expectEqualSlices(f32, &stereo.left, &stereo.right);

        if (frame_index < settle_frames) continue;

        const start = (frame_index - settle_frames) * frame_samples;

        @memcpy(output[start..][0..frame_samples], &stereo.left);
    }
}

fn distortion_of(settings: Settings, sine: Sine) !f64 {
    assert(settings.valid());
    assert(sine.frequency * harmonic_count < 24_000);

    const output = try testing.allocator.alloc(f32, measure_frames * frame_samples);
    defer testing.allocator.free(output);

    try render(settings, sine, output);

    const fundamental = power_at(output, sine.frequency);
    var harmonics: f64 = 0;

    for (2..harmonic_count + 1) |harmonic| {
        const order: f64 = @floatFromInt(harmonic);

        harmonics += power_at(output, order * sine.frequency);
    }

    const result = @sqrt(harmonics / fundamental);

    assert(result >= 0);

    return result;
}

test "harmonic distortion rises with drive, and crunch distorts more than velvet" {
    const sine: Sine = .{ .amplitude = 0.25, .frequency = 1000 };
    var previous: std.EnumArray(Tube, f64) = .initFill(0);

    for ([_]f32{ 0.2, 0.4, 0.6, 0.8, 1 }) |drive| {
        const velvet_settings: Settings = .{ .compander = false, .drive = drive, .tube = .velvet };
        const crunch_settings: Settings = .{ .compander = false, .drive = drive, .tube = .crunch };
        const velvet = try distortion_of(velvet_settings, sine);
        const crunch = try distortion_of(crunch_settings, sine);

        try testing.expect(velvet > previous.get(.velvet));
        try testing.expect(crunch > previous.get(.crunch));
        try testing.expect(crunch > velvet);

        previous.set(.velvet, velvet);
        previous.set(.crunch, crunch);
    }

    try testing.expect(previous.get(.velvet) > 0.01);
    try testing.expect(previous.get(.crunch) > 0.1);
}

test "the compander raises the distortion of a quiet passage" {
    const quiet: Sine = .{ .amplitude = 0.005, .frequency = 1000 };

    for (std.enums.values(Tube)) |tube| {
        const plain_settings: Settings = .{ .compander = false, .drive = 0.5, .tube = tube };
        const companded_settings: Settings = .{ .compander = true, .drive = 0.5, .tube = tube };
        const plain = try distortion_of(plain_settings, quiet);
        const companded = try distortion_of(companded_settings, quiet);

        try testing.expect(companded > 5 * plain);
    }
}

test "a tone at the alignment level keeps its level at every drive" {
    const output = try testing.allocator.alloc(f32, measure_frames * frame_samples);
    defer testing.allocator.free(output);

    const nominal: Sine = .{ .amplitude = nominal_amplitude, .frequency = 1000 };

    for (std.enums.values(Tube)) |tube| {
        for ([_]f32{ 0.1, 0.5, 1 }) |drive| {
            try render(.{ .compander = false, .drive = drive, .tube = tube }, nominal, output);

            const amplitude = @sqrt(power_at(output, nominal.frequency));
            const change_db = 20 * @log10(amplitude / nominal.amplitude);

            try testing.expectApproxEqAbs(@as(f64, 0), change_db, 0.05);
        }
    }
}

test "turning the drive on and off crossfades, then the stage stops touching the samples" {
    const saturation = try testing.allocator.create(Saturation);
    defer testing.allocator.destroy(saturation);

    const sine: Sine = .{ .amplitude = 0.5, .frequency = 110 };
    const hot: Settings = .{ .compander = true, .drive = 1, .tube = .crunch };
    var dry: Stereo = undefined;
    var stereo: Stereo = undefined;
    var last: f32 = 0;
    var jump_max: f32 = 0;

    saturation.init(.off);

    for (0..60) |frame_index| {
        const settings = switch (frame_index) {
            10...29 => hot,
            else => Settings.off,
        };

        for (&dry.left, 0..) |*sample, offset| {
            sample.* = sine_at(sine, frame_index * frame_samples + offset);
        }

        dry.right = dry.left;
        stereo = dry;
        saturation.process(&stereo, settings);

        for (stereo.left) |sample| {
            jump_max = @max(jump_max, @abs(sample - last));
            last = sample;
        }

        if (frame_index >= 31) try testing.expectEqualSlices(f32, &dry.left, &stereo.left);
    }

    try testing.expect(saturation.idle());
    try testing.expect(jump_max < 0.05);
}
