const std = @import("std");

const Stereo = @import("melos").Tune.Stereo;

const Biquad = @import("biquad.zig");
const controls_module = @import("strip/controls.zig");
const DeEsser = @import("strip/de_esser.zig");
const dynamics = @import("strip/dynamics.zig");
const Leveler = @import("strip/leveler.zig");

pub const Microphone = @import("strip/microphone.zig");
pub const Saturation = @import("strip/saturation.zig");

const assert = std.debug.assert;

const Strip = @This();

bands: [band_count]Band,
ceiling: f32,
compressor_db: f32,
controls: Controls,
de_esser: DeEsser,
gain: f32,
gate_db: f32,
leveler: Leveler,
limiter: f32,
microphone: Microphone,
saturation: Saturation,

pub const Control = controls_module.Control;
pub const Controls = controls_module.Controls;
pub const Preset = controls_module.Preset;
pub const Range = controls_module.Range;
pub const Setup = controls_module.Setup;

const Band = struct {
    biquads: [2]Biquad,
    gain_db: f32,

    fn residue(band: *const Band) f32 {
        assert(band.biquads.len == 2);
        assert(@abs(band.gain_db) <= band_gain_db_max);

        const result = band.biquads[0].residue() + band.biquads[1].residue();

        assert(result >= 0);

        return result;
    }
};

const Shape = struct {
    frequency: f32,
    kind: Biquad.Kind,
    quality: f32,
};

const Level = struct {
    peak_db: f32,
    threshold_db: f32,
};

const Reduction = struct {
    fall: f32,
    rise: f32,
    start_db: f32,
    target_db: f32,
};

pub const band_count: u32 = 4;
pub const ceiling_db_min = controls_module.ceiling_db_min;
pub const controls_of = controls_module.controls_of;
pub const decibels_max = controls_module.decibels_max;
pub const frame_samples: u32 = 480;
pub const percent_max = controls_module.percent_max;
pub const preset_of = controls_module.preset_of;
pub const range_of = controls_module.range_of;
pub const sample_rate: u32 = 48000;
pub const setup_of = controls_module.setup_of;
const alignment_db: f32 = -18;
const band_gain_db_max: f32 = @floatFromInt(decibels_max);
const ceiling_count: u32 = 1 - ceiling_db_min;
const compressor_attack: f32 = dynamics.coefficient_of(5);
const compressor_ratio: f32 = 4;
const compressor_release: f32 = dynamics.coefficient_of(150);
const compressor_slope: f32 = 1 - 1.0 / compressor_ratio;
const compressor_threshold_db_max: f32 = -10;
const compressor_threshold_db_min: f32 = -40;
const gate_close: f32 = dynamics.coefficient_of(100);
const gate_open: f32 = dynamics.coefficient_of(1);
const gate_range_db: f32 = 40;
const gate_ratio: f32 = 4;
const gate_slope: f32 = gate_ratio - 1;
const gate_threshold_db_max: f32 = -30;
const gate_threshold_db_min: f32 = -80;
const glide_step_db: f32 = 0.5;
const knee: dynamics.Knee = .{ .width_db = 6 };
const level_floor_db: f32 = -120;
const limiter_release: f32 = dynamics.coefficient_of(50);
const percent_scale: f32 = @floatFromInt(percent_max);
const reduction_settled_db: f32 = 1e-4;
const residue_settled_max: f32 = 1e-9;

const shapes = [band_count]Shape{
    .{ .frequency = 120, .kind = .low_shelf, .quality = Biquad.quality_butterworth },
    .{ .frequency = 250, .kind = .peaking, .quality = 0.7 },
    .{ .frequency = 3500, .kind = .peaking, .quality = 1 },
    .{ .frequency = 8000, .kind = .high_shelf, .quality = Biquad.quality_butterworth },
};

const ceilings = ceilings: {
    var result: [ceiling_count]f32 = undefined;

    for (&result, 0..) |*ceiling, index| {
        const decibels: f64 = @floatFromInt(ceiling_db_min + @as(i32, @intCast(index)));

        ceiling.* = @floatCast(std.math.pow(f64, 10, decibels / 20.0));
    }

    break :ceilings result;
};

comptime {
    assert(frame_samples * 100 == sample_rate);
    assert(frame_samples * 100 == Biquad.sample_rate);
    assert(DeEsser.frame_samples == frame_samples);
    assert(Leveler.frame_samples == frame_samples);
    assert(Leveler.percent_max == percent_max);
    assert(Microphone.frame_samples == frame_samples);
    assert(Saturation.frame_samples == frame_samples);
    assert(Stereo.frame_samples == frame_samples);
    assert(dynamics.sample_rate == sample_rate);
    assert(compressor_threshold_db_min < compressor_threshold_db_max);
    assert(gate_threshold_db_min < gate_threshold_db_max);
    assert(ceilings[ceiling_count - 1] == 1);
    assert(ceilings[0] < ceilings[ceiling_count - 1]);

    for (shapes[0 .. band_count - 1], shapes[1..]) |lower, upper| {
        assert(lower.frequency < upper.frequency);
    }
}

comptime {
    @setEvalBranchQuota(100_000);

    assert(Controls.neutral.valid());
    assert(!DeEsser.Settings.active(&de_esser_settings_of(Controls.neutral)));
    assert(saturation_settings_of(Controls.neutral).drive == 0);
    assert(ceiling_of(Controls.neutral) < 1);

    const de_esser_controls = [_]Control{
        .de_esser_attack,
        .de_esser_frequency,
        .de_esser_ratio,
        .de_esser_release,
        .de_esser_threshold,
    };

    for ([_]bool{ false, true }) |maximum| {
        var controls = Controls.neutral;

        for (de_esser_controls) |control| {
            const range = range_of(control);

            controls.set(control, if (maximum) range.maximum else range.minimum);
        }

        assert(de_esser_settings_of(controls).valid());
    }
}

pub fn init(strip: *Strip, controls: Controls) void {
    assert(controls.valid());
    assert(shapes.len == band_count);

    const targets = targets_of(controls);

    for (&strip.bands, targets, shapes) |*band, target, shape| {
        band.gain_db = target;
        band.biquads = @splat(Biquad.design(design_of(shape, target)));
    }

    strip.ceiling = ceiling_of(controls);
    strip.compressor_db = 0;
    strip.controls = controls;
    strip.gain = dynamics.gain_of(gain_target_db(controls));
    strip.gate_db = 0;
    strip.limiter = 0;
    strip.de_esser.init(&de_esser_settings_of(controls));
    strip.leveler.init(controls.leveler_percent);
    strip.microphone.init(microphone_settings_of(controls));
    strip.saturation.init(saturation_settings_of(controls));

    assert(strip.gain > 0);
    assert(strip.idle() == (controls == Controls.neutral));
}

pub fn configure(strip: *Strip, controls: Controls) void {
    assert(controls.valid());
    assert(strip.controls.valid());

    strip.controls = controls;
}

pub fn process(strip: *Strip, stereo: *Stereo) void {
    assert(strip.controls.valid());
    assert(strip.gain > 0);

    strip.glide();

    if (strip.idle()) return;

    const ceiling_start = strip.ceiling;

    strip.stages_apply(stereo);

    const bound = @max(ceiling_start, strip.ceiling);

    for (stereo.left, stereo.right) |left, right| {
        assert(@abs(left) <= bound);
        assert(@abs(right) <= bound);
    }
}

fn stages_apply(strip: *Strip, stereo: *Stereo) void {
    assert(strip.controls.valid());
    assert(strip.gain > 0);

    strip.microphone.process(stereo, microphone_settings_of(strip.controls));
    strip.gate_apply(stereo);

    for (&strip.bands) |*band| band_apply(band, stereo);

    strip.compressor_apply(stereo);
    strip.de_esser.process(stereo, &de_esser_settings_of(strip.controls));
    strip.saturation.process(stereo, saturation_settings_of(strip.controls));
    strip.gain_apply(stereo);
    strip.leveler.process(stereo, strip.controls.leveler_percent);
    strip.limiter_apply(stereo);
    strip.settle();
}

pub fn idle(strip: *const Strip) bool {
    assert(strip.gain > 0);
    assert(strip.limiter >= 0);

    if (strip.controls != Controls.neutral) return false;
    if (strip.compressor_db != 0) return false;
    if (strip.gate_db != 0) return false;
    if (strip.gain != 1) return false;
    if (strip.limiter != 0) return false;
    if (strip.ceiling != ceiling_of(Controls.neutral)) return false;
    if (!strip.de_esser.idle()) return false;
    if (!strip.leveler.idle()) return false;
    if (!strip.microphone.idle()) return false;
    if (!strip.saturation.idle()) return false;

    for (strip.bands) |band| {
        if (band.gain_db != 0) return false;
        if (band.residue() != 0) return false;
    }

    return true;
}

fn glide(strip: *Strip) void {
    assert(strip.controls.valid());
    assert(glide_step_db > 0);

    const targets = targets_of(strip.controls);

    for (&strip.bands, targets, shapes) |*band, target, shape| {
        if (band.gain_db == target) continue;

        const step = std.math.clamp(target - band.gain_db, -glide_step_db, glide_step_db);

        band.gain_db += step;

        for (&band.biquads) |*biquad| biquad.retune(design_of(shape, band.gain_db));
    }
}

fn gate_apply(strip: *Strip, stereo: *Stereo) void {
    assert(strip.gate_db >= 0);
    assert(strip.gate_db <= gate_range_db);

    const percent = strip.controls.gate_percent;
    var target: f32 = 0;

    if (percent > 0) {
        target = gate_reduction_db(.{
            .peak_db = peak_db_of(stereo),
            .threshold_db = gate_threshold_db(percent),
        });
    }

    if (target == 0) {
        if (strip.gate_db == 0) return;
    }

    strip.gate_db = reduction_apply(stereo, .{
        .fall = gate_open,
        .rise = gate_close,
        .start_db = strip.gate_db,
        .target_db = target,
    });
}

fn band_apply(band: *Band, stereo: *Stereo) void {
    assert(@abs(band.gain_db) <= band_gain_db_max);
    assert(stereo.left.len == frame_samples);

    if (band.gain_db == 0) {
        if (band.residue() == 0) return;
    }

    for (&stereo.left) |*sample| sample.* = band.biquads[0].process(sample.*);
    for (&stereo.right) |*sample| sample.* = band.biquads[1].process(sample.*);

    for (&band.biquads) |*biquad| biquad.flush();
}

fn compressor_apply(strip: *Strip, stereo: *Stereo) void {
    assert(strip.compressor_db >= 0);
    assert(stereo.left.len == frame_samples);

    const percent = strip.controls.compression_percent;
    var target: f32 = 0;

    if (percent > 0) {
        target = compressor_reduction_db(.{
            .peak_db = peak_db_of(stereo),
            .threshold_db = compressor_threshold_db(percent),
        });
    }

    if (target == 0) {
        if (strip.compressor_db == 0) return;
    }

    strip.compressor_db = reduction_apply(stereo, .{
        .fall = compressor_release,
        .rise = compressor_attack,
        .start_db = strip.compressor_db,
        .target_db = target,
    });
}

fn reduction_apply(stereo: *Stereo, reduction: Reduction) f32 {
    assert(reduction.start_db >= 0);
    assert(reduction.target_db >= 0);

    const rising = reduction.target_db > reduction.start_db;
    const coefficient = if (rising) reduction.rise else reduction.fall;
    var distance = reduction.start_db - reduction.target_db;

    for (&stereo.left, &stereo.right) |*left, *right| {
        distance *= coefficient;

        const gain = dynamics.gain_of(-(reduction.target_db + distance));

        left.* *= gain;
        right.* *= gain;
    }

    const result = @max(0, reduction.target_db + distance);

    assert(result >= 0);

    return result;
}

fn gain_apply(strip: *Strip, stereo: *Stereo) void {
    assert(strip.gain > 0);
    assert(stereo.left.len == frame_samples);

    const start = strip.gain;
    const target = dynamics.gain_of(gain_target_db(strip.controls));
    const count: f32 = @floatFromInt(frame_samples);

    strip.gain = target;

    if (start == 1) {
        if (target == 1) return;
    }

    for (&stereo.left, &stereo.right, 1..) |*left, *right, position| {
        const fraction = @as(f32, @floatFromInt(position)) / count;
        const gain = start + (target - start) * fraction;

        left.* *= gain;
        right.* *= gain;
    }
}

fn limiter_apply(strip: *Strip, stereo: *Stereo) void {
    assert(strip.limiter >= 0);
    assert(strip.ceiling <= 1);

    const ceiling: dynamics.Ramp = .{ .end = ceiling_of(strip.controls), .start = strip.ceiling };
    var envelope: f32 = strip.limiter;

    for (&stereo.left, &stereo.right, 0..) |*left, *right, index| {
        const threshold = ceiling.at(@intCast(index));

        envelope = @max(@max(@abs(left.*), @abs(right.*)), envelope * limiter_release);

        if (envelope > threshold) {
            const scale = threshold / envelope;

            left.* = std.math.clamp(left.* * scale, -threshold, threshold);
            right.* = std.math.clamp(right.* * scale, -threshold, threshold);
        }
    }

    strip.ceiling = ceiling.end;
    strip.limiter = if (envelope > ceiling.end) envelope else 0;
}

fn settle(strip: *Strip) void {
    assert(strip.compressor_db >= 0);
    assert(strip.gate_db >= 0);

    for (&strip.bands) |*band| {
        if (band.gain_db != 0) continue;

        for (&band.biquads) |*biquad| {
            if (biquad.residue() < residue_settled_max) biquad.clear();
        }
    }

    if (strip.controls.compression_percent == 0) {
        if (strip.compressor_db < reduction_settled_db) strip.compressor_db = 0;
    }

    if (strip.controls.gate_percent == 0) {
        if (strip.gate_db < reduction_settled_db) strip.gate_db = 0;
    }
}

fn compressor_reduction_db(level: Level) f32 {
    assert(!std.math.isNan(level.peak_db));
    assert(level.threshold_db <= compressor_threshold_db_max);

    const over: f32 = level.peak_db - level.threshold_db;
    const result: f32 = compressor_slope * dynamics.knee_of(over, knee);

    assert(result >= 0);
    assert(result <= @max(over, knee.width_db));

    return result;
}

fn gate_reduction_db(level: Level) f32 {
    assert(!std.math.isNan(level.peak_db));
    assert(level.threshold_db >= gate_threshold_db_min);

    const under: f32 = level.threshold_db - level.peak_db;
    const result: f32 = @min(gate_range_db, gate_slope * dynamics.knee_of(under, knee));

    assert(result >= 0);
    assert(result <= gate_range_db);

    return result;
}

fn compressor_threshold_db(percent: u7) f32 {
    assert(percent > 0);
    assert(percent <= percent_max);

    const fraction = @as(f32, @floatFromInt(percent)) / percent_scale;
    const span = compressor_threshold_db_min - compressor_threshold_db_max;
    const result: f32 = compressor_threshold_db_max + span * fraction;

    assert(result >= compressor_threshold_db_min);
    assert(result < compressor_threshold_db_max);

    return result;
}

fn gate_threshold_db(percent: u7) f32 {
    assert(percent > 0);
    assert(percent <= percent_max);

    const fraction = @as(f32, @floatFromInt(percent)) / percent_scale;
    const span = gate_threshold_db_max - gate_threshold_db_min;
    const result: f32 = gate_threshold_db_min + span * fraction;

    assert(result > gate_threshold_db_min);
    assert(result <= gate_threshold_db_max);

    return result;
}

fn gain_target_db(controls: Controls) f32 {
    assert(controls.valid());
    assert(alignment_db < 0);

    const gain_db: f32 = @floatFromInt(controls.gain_db);
    const percent = controls.compression_percent;
    var makeup_db: f32 = 0;

    if (percent > 0) {
        makeup_db = compressor_reduction_db(.{
            .peak_db = alignment_db,
            .threshold_db = compressor_threshold_db(percent),
        });
    }

    const result: f32 = gain_db + makeup_db;

    assert(makeup_db >= 0);
    assert(result >= gain_db);

    return result;
}

fn ceiling_of(controls: Controls) f32 {
    assert(controls.ceiling_db >= ceiling_db_min);
    assert(controls.ceiling_db <= 0);

    const index: usize = @intCast(controls.ceiling_db - ceiling_db_min);
    const result = ceilings[index];

    assert(result > 0);
    assert(result <= 1);

    return result;
}

fn peak_db_of(stereo: *const Stereo) f32 {
    assert(stereo.left.len == frame_samples);
    assert(level_floor_db < 0);

    var peak: f32 = 0;

    for (stereo.left, stereo.right) |left, right| peak = @max(peak, @abs(left), @abs(right));

    const result = @max(level_floor_db, 20 * @log10(peak));

    assert(result >= level_floor_db);

    return result;
}

fn targets_of(controls: Controls) [band_count]f32 {
    assert(controls.valid());
    assert(band_count == 4);

    return .{
        @floatFromInt(controls.bass_db),
        @floatFromInt(controls.warmth_db),
        @floatFromInt(controls.presence_db),
        @floatFromInt(controls.treble_db),
    };
}

fn design_of(shape: Shape, gain_db: f32) Biquad.Design {
    assert(shape.frequency > 0);
    assert(@abs(gain_db) <= band_gain_db_max);

    return .{
        .frequency = shape.frequency,
        .gain_db = gain_db,
        .kind = shape.kind,
        .quality = shape.quality,
    };
}

fn de_esser_settings_of(controls: Controls) DeEsser.Settings {
    assert(controls.de_esser_ratio_tenths >= 10);
    assert(controls.de_esser_frequency_hundreds >= 20);

    const attack: f32 = @floatFromInt(controls.de_esser_attack_tenths);
    const frequency: f32 = @floatFromInt(controls.de_esser_frequency_hundreds);
    const ratio: f32 = @floatFromInt(controls.de_esser_ratio_tenths);

    const result: DeEsser.Settings = .{
        .attack_ms = attack / 10,
        .frequency_hz = frequency * 100,
        .ratio = ratio / 10,
        .release_ms = @floatFromInt(controls.de_esser_release_ms),
        .threshold_db = @floatFromInt(controls.de_esser_threshold_db),
    };

    assert(result.valid());

    return result;
}

fn microphone_settings_of(controls: Controls) Microphone.Settings {
    assert(controls.microphone_source_proximity_percent <= percent_max);
    assert(controls.microphone_target_proximity_percent <= percent_max);

    const source: f32 = @floatFromInt(controls.microphone_source_proximity_percent);
    const target: f32 = @floatFromInt(controls.microphone_target_proximity_percent);

    return .{
        .source = .{
            .low_cut = controls.microphone_source_low_cut,
            .model = controls.microphone_source,
            .proximity = source / percent_scale,
        },
        .target = .{
            .low_cut = controls.microphone_target_low_cut,
            .model = controls.microphone_target,
            .proximity = target / percent_scale,
        },
    };
}

fn saturation_settings_of(controls: Controls) Saturation.Settings {
    assert(controls.saturation_drive_percent <= percent_max);
    assert(percent_scale > 0);

    const drive: f32 = @floatFromInt(controls.saturation_drive_percent);

    return .{
        .compander = controls.saturation_compander,
        .drive = drive / percent_scale,
        .tube = controls.saturation_tube,
    };
}

const testing = std.testing;

const Step = struct {
    after_db: f32,
    before_db: f32,
    sample_count: u32,
};

const Link = struct {
    controls: Controls,
    left_amplitude: f32,
    right_amplitude: f32,
};

const Energies = struct {
    dry_left: f64,
    dry_right: f64,
    wet_left: f64,
    wet_right: f64,
};

const Gains = struct {
    left_db: f32,
    right_db: f32,
};

const golden_hash: u64 = 0x6b4e0dac8ed27406;
const time_tolerance_db: f32 = 0.01;

fn amplitude_of(level_db: f32) f32 {
    assert(level_db < 0);
    assert(level_db > -150);

    return std.math.pow(f32, 10, level_db / 20);
}

fn steady_fill(stereo: *Stereo, level_db: f32) void {
    assert(level_db < 0);
    assert(stereo.left.len == frame_samples);

    stereo.left = @splat(amplitude_of(level_db));
    stereo.right = stereo.left;
}

fn steady_run(strip: *Strip, level_db: f32, frame_count: u32) f32 {
    assert(frame_count > 0);
    assert(level_db < 0);

    var stereo: Stereo = undefined;

    for (0..frame_count) |_| {
        steady_fill(&stereo, level_db);
        strip.process(&stereo);
    }

    const result: f32 = 20 * @log10(stereo.left[frame_samples - 1]);

    assert(!std.math.isNan(result));
    assert(stereo.left[frame_samples - 1] == stereo.right[frame_samples - 1]);

    return result;
}

fn step_run(strip: *Strip, step: Step) f32 {
    assert(step.sample_count > 0);
    assert(step.before_db != step.after_db);

    _ = steady_run(strip, step.before_db, 400);

    var stereo: Stereo = undefined;
    var remaining = step.sample_count;

    while (remaining > frame_samples) : (remaining -= frame_samples) {
        steady_fill(&stereo, step.after_db);
        strip.process(&stereo);
    }

    steady_fill(&stereo, step.after_db);
    strip.process(&stereo);

    const result: f32 = 20 * @log10(stereo.left[remaining - 1]);

    assert(!std.math.isNan(result));

    return result;
}

fn compressor_curve(level: Level) f32 {
    assert(level.threshold_db < 0);
    assert(level.peak_db < 0);

    const width: f32 = 6;
    const ratio: f32 = 4;
    const over: f32 = level.peak_db - level.threshold_db;
    const inside: f32 = over + width / 2;

    const result: f32 = if (2 * over < -width)
        level.peak_db
    else if (2 * over > width)
        level.threshold_db + over / ratio
    else
        level.peak_db + (1 / ratio - 1) * inside * inside / (2 * width);

    assert(result <= level.peak_db);

    return result;
}

fn expander_curve(level: Level) f32 {
    assert(level.threshold_db < 0);
    assert(level.peak_db < 0);

    const width: f32 = 6;
    const ratio: f32 = 4;
    const floor_db: f32 = level.peak_db - 40;
    const over: f32 = level.peak_db - level.threshold_db;
    const inside: f32 = over - width / 2;

    const curve: f32 = if (2 * over > width)
        level.peak_db
    else if (2 * over < -width)
        level.threshold_db + ratio * over
    else
        level.peak_db - (ratio - 1) * inside * inside / (2 * width);

    const result: f32 = @max(floor_db, curve);

    assert(result >= floor_db);
    assert(result <= level.peak_db);

    return result;
}

fn tone_gain_db(strip: *Strip, frequency: f32) f32 {
    assert(frequency > 0);
    assert(frequency < 20_000);

    const rate: f64 = @floatFromInt(Biquad.sample_rate);
    const amplitude: f64 = 0.1;
    var stereo: Stereo = undefined;
    var real: f64 = 0;
    var imaginary: f64 = 0;

    for (0..200) |frame_index| {
        for (&stereo.left, 0..) |*sample, offset| {
            const position: f64 = @floatFromInt(frame_index * frame_samples + offset);
            const angle = std.math.tau * @as(f64, frequency) * position / rate;

            sample.* = @floatCast(amplitude * @sin(angle));
        }

        stereo.right = stereo.left;
        strip.process(&stereo);

        if (frame_index < 100) continue;

        for (stereo.left, 0..) |sample, offset| {
            const position: f64 = @floatFromInt(frame_index * frame_samples + offset);
            const angle = std.math.tau * @as(f64, frequency) * position / rate;

            real += sample * @cos(angle);
            imaginary += sample * @sin(angle);
        }
    }

    const count: f64 = 100 * frame_samples;
    const measured: f64 = 2 * @sqrt(real * real + imaginary * imaginary) / count;
    const result: f32 = @floatCast(20 * @log10(measured / amplitude));

    assert(!std.math.isNan(result));

    return result;
}

fn sine_fill(samples: *[frame_samples]f32, frame_index: u32, amplitude: f32) void {
    assert(@as(u64, frame_index + 1) * frame_samples <= 1 << 24);
    assert(amplitude >= 0);
    assert(amplitude <= 1);

    for (samples, 0..) |*sample, offset| {
        const position: f32 = @floatFromInt(frame_index * frame_samples + offset);

        sample.* = amplitude * @sin(std.math.tau * 1000 * position / 48000);
    }
}

fn link_run(link: Link) !Gains {
    assert(link.controls.valid());
    assert(link.right_amplitude > 0);

    var strip: Strip = undefined;
    var stereo: Stereo = undefined;
    var dry: Stereo = undefined;

    var energy: Energies = .{
        .dry_left = 0,
        .dry_right = 0,
        .wet_left = 0,
        .wet_right = 0,
    };

    strip.init(link.controls);

    for (0..150) |frame_index| {
        sine_fill(&stereo.left, @intCast(frame_index), link.left_amplitude);

        for (&stereo.right, 0..) |*sample, offset| {
            const position: f32 = @floatFromInt(frame_index * frame_samples + offset);

            sample.* = link.right_amplitude * @sin(std.math.tau * 660 * position / 48000);
        }

        dry = stereo;
        strip.process(&stereo);
    }

    for (dry.left, dry.right, stereo.left, stereo.right) |left_in, right_in, left, right| {
        energy.dry_left += left_in * left_in;
        energy.dry_right += right_in * right_in;
        energy.wet_left += left * left;
        energy.wet_right += right * right;

        if (link.left_amplitude == 0) continue;
        if (@abs(left_in) < 0.1 * link.left_amplitude) continue;
        if (@abs(right_in) < 0.1 * link.right_amplitude) continue;

        try testing.expectApproxEqRel(left * right_in, right * left_in, 1e-4);
    }

    const left_db: f32 = @floatCast(10 * @log10(energy.wet_left / @max(energy.dry_left, 1e-30)));

    return .{
        .left_db = if (link.left_amplitude > 0) left_db else 0,
        .right_db = @floatCast(10 * @log10(energy.wet_right / energy.dry_right)),
    };
}

test "a steady level settles on the static curve of the compressor, made up at -18 dBFS" {
    var strip: Strip = undefined;

    for ([_]u7{ 25, 50, 100 }) |percent| {
        const strength: f32 = @floatFromInt(percent);
        const threshold_db = -10 - 0.3 * strength;
        const makeup_db = -18 - compressor_curve(.{ .peak_db = -18, .threshold_db = threshold_db });
        var level_db: f32 = -60;

        while (level_db <= -2) : (level_db += 2) {
            var controls: Controls = .neutral;

            controls.compression_percent = percent;
            strip.init(controls);

            const level: Level = .{ .peak_db = level_db, .threshold_db = threshold_db };
            const expected_db = compressor_curve(level) + makeup_db;
            const measured_db = steady_run(&strip, level_db, 100);

            try testing.expectApproxEqAbs(expected_db, measured_db, 0.01);
        }
    }
}

test "a steady level settles on the static curve of the downward expander" {
    var strip: Strip = undefined;

    for ([_]u7{ 20, 60, 100 }) |percent| {
        const strength: f32 = @floatFromInt(percent);
        const threshold_db = -80 + strength / 2;
        var level_db: f32 = -100;

        while (level_db <= -10) : (level_db += 3) {
            var controls: Controls = .neutral;

            controls.gate_percent = percent;
            strip.init(controls);

            const level: Level = .{ .peak_db = level_db, .threshold_db = threshold_db };
            const expected_db = expander_curve(level);
            const measured_db = steady_run(&strip, level_db, 150);

            try testing.expectApproxEqAbs(expected_db, measured_db, 0.01);
        }
    }
}

test "the alignment level keeps its loudness at every compression strength" {
    var strip: Strip = undefined;
    var percent: u7 = 0;

    while (percent <= percent_max) : (percent += 5) {
        var controls: Controls = .neutral;

        controls.compression_percent = percent;
        strip.init(controls);

        try testing.expectApproxEqAbs(@as(f32, -18), steady_run(&strip, -18, 100), 0.01);
    }
}

test "a level step moves the reduction 1 - 1/e of the way in one time constant" {
    var strip: Strip = undefined;
    var controls: Controls = .neutral;
    const rise: f32 = 1 - 1.0 / std.math.e;

    controls.compression_percent = 50;
    strip.init(controls);

    const makeup_db = -18 - compressor_curve(.{ .peak_db = -18, .threshold_db = -25 });
    const loud_db = -10 - compressor_curve(.{ .peak_db = -10, .threshold_db = -25 });
    const attack: Step = .{ .after_db = -10, .before_db = -40, .sample_count = 240 };
    const release: Step = .{ .after_db = -40, .before_db = -10, .sample_count = 7200 };
    const attacked_db = -10 + makeup_db - step_run(&strip, attack);
    const released_db = -40 + makeup_db - step_run(&strip, release);

    try testing.expectApproxEqAbs(loud_db * rise, attacked_db, time_tolerance_db);
    try testing.expectApproxEqAbs(loud_db * (1 - rise), released_db, time_tolerance_db);

    controls = .neutral;
    controls.gate_percent = 60;
    strip.init(controls);

    const closing: Step = .{ .after_db = -70, .before_db = -30, .sample_count = 4800 };
    const opening: Step = .{ .after_db = -30, .before_db = -70, .sample_count = 48 };
    const closed_db = -70 - step_run(&strip, closing);
    const opened_db = -30 - step_run(&strip, opening);

    try testing.expectApproxEqAbs(gate_range_db * rise, closed_db, time_tolerance_db);
    try testing.expectApproxEqAbs(gate_range_db * (1 - rise), opened_db, time_tolerance_db);
}

test "full-scale noise with every boost at maximum never passes -1 dBFS" {
    var controls: Controls = .neutral;
    controls.bass_db = 12;
    controls.compression_percent = 100;
    controls.gain_db = 12;
    controls.presence_db = 12;
    controls.treble_db = 12;
    controls.warmth_db = 12;

    var strip: Strip = undefined;
    var prng = std.Random.DefaultPrng.init(0x6c696d69);
    const random = prng.random();
    var stereo: Stereo = undefined;
    var peak: f32 = 0;

    strip.init(controls);

    for (0..200) |_| {
        for (&stereo.left) |*sample| sample.* = random.float(f32) * 2 - 1;

        stereo.right = stereo.left;
        strip.process(&stereo);

        for (stereo.left, stereo.right) |left, right| peak = @max(peak, @abs(left), @abs(right));
    }

    const peak_db = 20 * @log10(@as(f64, peak));

    try testing.expect(peak_db <= -1 + 1e-6);
    try testing.expect(peak_db >= -1.1);
}

test "each tone control lifts its own band by its gain" {
    var strip: Strip = undefined;

    const cases = [_]struct { control: Control, frequency: f32, lift_db: f32 }{
        .{ .control = .bass, .frequency = 120, .lift_db = 3 },
        .{ .control = .warmth, .frequency = 250, .lift_db = 6 },
        .{ .control = .presence, .frequency = 3500, .lift_db = 6 },
        .{ .control = .treble, .frequency = 8000, .lift_db = 3 },
    };

    for (cases) |case| {
        var controls: Controls = .neutral;

        controls.set(case.control, 6);
        strip.init(controls);

        try testing.expectApproxEqAbs(case.lift_db, tone_gain_db(&strip, case.frequency), 0.02);
    }
}

test "a tone control glides half a decibel per frame toward its target" {
    var strip: Strip = undefined;
    var stereo: Stereo = .silent;
    var controls: Controls = .neutral;

    strip.init(controls);
    controls.bass_db = 12;
    strip.configure(controls);

    for (1..30) |count| {
        strip.process(&stereo);

        const position: f32 = @floatFromInt(count);

        try testing.expectEqual(@min(12, position * 0.5), strip.bands[0].gain_db);
    }

    controls.bass_db = -3;
    strip.configure(controls);
    strip.process(&stereo);

    try testing.expectEqual(@as(f32, 11.5), strip.bands[0].gain_db);
}

test "flat controls leave the samples untouched, and so does a preset once it settles back" {
    var strip: Strip = undefined;
    var prng = std.Random.DefaultPrng.init(0x62797061);
    const random = prng.random();
    var input: Stereo = undefined;
    var stereo: Stereo = undefined;
    var settled_frames: u32 = 0;

    strip.init(.neutral);

    for (0..1600) |frame_index| {
        if (frame_index == 20) strip.configure(controls_of(.podcast, setup_of(.neutral)));
        if (frame_index == 120) strip.configure(.neutral);

        for (&input.left) |*sample| sample.* = 0.6 * (random.float(f32) * 2 - 1);

        input.right = input.left;
        stereo = input;

        const was_idle = strip.idle();

        strip.process(&stereo);

        if (frame_index < 20) try testing.expectEqual(input, stereo);
        if (frame_index < 120) continue;

        if (was_idle) {
            try testing.expectEqual(input, stereo);

            settled_frames += 1;
        }
    }

    try testing.expect(settled_frames > 1000);
    try testing.expect(strip.idle());
}

test "each preset is found again from its own controls, and every control stays in range" {
    for (std.enums.values(Preset)) |preset| {
        const controls = controls_of(preset, setup_of(.neutral));

        try testing.expect(controls.valid());
        try testing.expectEqual(@as(?Preset, preset), preset_of(controls));
    }

    var custom = controls_of(.podcast, setup_of(.neutral));

    custom.treble_db += 1;

    try testing.expectEqual(@as(?Preset, null), preset_of(custom));
    try testing.expectEqual(@as(?Preset, .none), preset_of(.neutral));

    var outside: Controls = .neutral;

    outside.compression_percent = 101;

    try testing.expect(!outside.valid());

    outside = .neutral;
    outside.bass_db = -13;

    try testing.expect(!outside.valid());
}

test "Broadcast cuts the rumble under a voice, and Vintage darkens the top of it" {
    var strip: Strip = undefined;

    strip.init(controls_of(.broadcast, setup_of(.neutral)));

    const rumble_db = tone_gain_db(&strip, 50);
    const chest_db = tone_gain_db(&strip, 200);

    strip.init(controls_of(.vintage, setup_of(.neutral)));

    const body_db = tone_gain_db(&strip, 1000);
    const air_db = tone_gain_db(&strip, 10_000);

    try testing.expect(rumble_db < chest_db - 3);
    try testing.expect(air_db < body_db - 4);
}

test "equal channels give the old mono result" {
    var loud: Controls = .neutral;
    loud.bass_db = 12;
    loud.compression_percent = 100;
    loud.gain_db = 12;
    loud.presence_db = 12;
    loud.treble_db = 12;
    loud.warmth_db = 12;

    var strip: Strip = undefined;
    var prng = std.Random.DefaultPrng.init(0x73747270);
    const random = prng.random();
    var hasher = std.hash.Wyhash.init(0);
    var stereo: Stereo = undefined;

    strip.init(.neutral);

    for (0..480) |frame_index| {
        switch (frame_index) {
            0 => strip.configure(controls_of(.podcast, setup_of(.neutral))),
            60 => strip.configure(controls_of(.bright, setup_of(.neutral))),
            120 => strip.configure(controls_of(.warm, setup_of(.neutral))),
            180 => strip.configure(controls_of(.studio, setup_of(.neutral))),
            240 => strip.configure(controls_of(.natural, setup_of(.neutral))),
            300 => strip.configure(loud),
            360 => strip.configure(.neutral),
            else => {},
        }

        const level: f32 = if (@divFloor(frame_index, 50) % 2 == 0) 0.5 else 0.02;

        for (&stereo.left, 0..) |*sample, offset| {
            const position: f32 = @floatFromInt(frame_index * frame_samples + offset);
            const tone = @sin(std.math.tau * 330 * position / 48000);

            sample.* = level * (0.6 * tone + 0.4 * (random.float(f32) * 2 - 1));
        }

        stereo.right = stereo.left;
        strip.process(&stereo);

        try testing.expectEqualSlices(f32, &stereo.left, &stereo.right);

        hasher.update(std.mem.sliceAsBytes(&stereo.left));
    }

    try testing.expectEqual(golden_hash, hasher.final());
}

test "a loud left channel pulls a quiet right channel down by the same gain" {
    var compressed: Controls = .neutral;
    var leveled: Controls = .neutral;
    var gated: Controls = .neutral;

    compressed.compression_percent = 80;
    leveled.leveler_percent = 100;
    leveled.ceiling_db = -6;
    gated.gate_percent = 60;

    for ([_]Controls{ compressed, leveled }) |controls| {
        const linked = try link_run(.{
            .controls = controls,
            .left_amplitude = 0.5,
            .right_amplitude = 0.01,
        });

        const alone = try link_run(.{
            .controls = controls,
            .left_amplitude = 0,
            .right_amplitude = 0.01,
        });

        try testing.expectApproxEqAbs(linked.left_db, linked.right_db, 0.01);
        try testing.expect(linked.right_db < alone.right_db - 6);
    }

    const linked = try link_run(.{
        .controls = gated,
        .left_amplitude = 0.001,
        .right_amplitude = 0.0002,
    });

    try testing.expectApproxEqAbs(linked.left_db, linked.right_db, 0.01);
    try testing.expect(linked.right_db < -20);
    try testing.expect(linked.right_db > -35);
}

test "the output peak never exceeds the ceiling, and reaches it under heavy drive" {
    var strip: Strip = undefined;
    var prng = std.Random.DefaultPrng.init(0x7065616b);
    const random = prng.random();
    var stereo: Stereo = undefined;

    for ([_]i5{ -12, -6, -3, 0 }) |ceiling_db| {
        var controls: Controls = .neutral;
        var peak: f32 = 0;

        controls.ceiling_db = ceiling_db;
        controls.gain_db = 12;
        controls.leveler_percent = 100;
        strip.init(controls);

        for (0..100) |_| {
            for (&stereo.left, &stereo.right) |*left, *right| {
                left.* = random.float(f32) * 2 - 1;
                right.* = 0.5 * (random.float(f32) * 2 - 1);
            }

            strip.process(&stereo);

            for (stereo.left, stereo.right) |left, right| {
                peak = @max(peak, @abs(left), @abs(right));
            }
        }

        const ceiling = std.math.pow(f32, 10, @as(f32, @floatFromInt(ceiling_db)) / 20);

        try testing.expect(peak <= ceiling * (1 + 1e-6));
        try testing.expect(peak >= ceiling * 0.99);

        controls.ceiling_db = -9;
        strip.configure(controls);

        const lowered = std.math.pow(f32, 10, -9.0 / 20.0);

        for (0..20) |frame_index| {
            for (&stereo.left, &stereo.right) |*left, *right| {
                left.* = random.float(f32) * 2 - 1;
                right.* = left.*;
            }

            strip.process(&stereo);

            if (frame_index == 0) continue;

            for (stereo.left) |sample| try testing.expect(@abs(sample) <= lowered * (1 + 1e-6));
        }
    }
}

test "the new sections settle back to idle, and the samples then pass untouched" {
    var controls: Controls = .neutral;
    controls.ceiling_db = -6;
    controls.de_esser_ratio_tenths = 60;
    controls.leveler_percent = 50;
    controls.microphone_source = .dynamic;
    controls.microphone_source_low_cut = true;
    controls.microphone_target = .ribbon;
    controls.microphone_target_proximity_percent = 80;
    controls.saturation_compander = true;
    controls.saturation_drive_percent = 70;
    controls.saturation_tube = .crunch;

    var strip: Strip = undefined;
    var prng = std.Random.DefaultPrng.init(0x73657474);
    const random = prng.random();
    var input: Stereo = undefined;
    var stereo: Stereo = undefined;
    var settled_frames: u32 = 0;

    strip.init(.neutral);

    for (0..1000) |frame_index| {
        if (frame_index == 20) strip.configure(controls);
        if (frame_index == 120) strip.configure(.neutral);

        for (&input.left, &input.right) |*left, *right| {
            left.* = 0.4 * (random.float(f32) * 2 - 1);
            right.* = 0.4 * (random.float(f32) * 2 - 1);
        }

        stereo = input;

        const was_idle = strip.idle();

        strip.process(&stereo);

        try testing.expect(stereo.finite());

        if (frame_index < 20) try testing.expectEqual(input, stereo);
        if (frame_index < 120) continue;

        if (was_idle) {
            try testing.expectEqual(input, stereo);

            settled_frames += 1;
        }
    }

    try testing.expect(settled_frames > 600);
    try testing.expect(strip.idle());
}
