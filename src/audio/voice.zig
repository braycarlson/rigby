const std = @import("std");

const Stereo = @import("melos").Tune.Stereo;

const Biquad = @import("biquad.zig");

const assert = std.debug.assert;

const Voice = @This();

controls: Controls,
echo: Echo,
histories: [channel_count][history_samples]f32,
mixes: Mixes,
pitch: Pitch,
position: u32,
radio: [channel_count][2]Biquad,
reverb: Reverb,
robot_phase: f32,
vibrato: Vibrato,

pub const Controls = packed struct(u64) {
    echo_percent: u7,
    pitch_semitones: i5,
    radio_percent: u7,
    reverb_percent: u7,
    robot_percent: u7,
    vibrato_percent: u7,
    padding: u24 = 0,

    pub const neutral: Controls = .{
        .echo_percent = 0,
        .pitch_semitones = 0,
        .radio_percent = 0,
        .reverb_percent = 0,
        .robot_percent = 0,
        .vibrato_percent = 0,
    };

    pub fn get(controls: Controls, control: Control) i32 {
        assert(controls.valid());
        assert(@typeInfo(Control).@"enum".field_names.len == 6);

        const result: i32 = switch (control) {
            .echo => controls.echo_percent,
            .pitch => controls.pitch_semitones,
            .radio => controls.radio_percent,
            .reverb => controls.reverb_percent,
            .robot => controls.robot_percent,
            .vibrato => controls.vibrato_percent,
        };

        assert(result >= range_of(control).minimum);
        assert(result <= range_of(control).maximum);

        return result;
    }

    pub fn set(controls: *Controls, control: Control, value: i32) void {
        assert(controls.valid());

        const range = range_of(control);

        assert(value >= range.minimum);
        assert(value <= range.maximum);

        switch (control) {
            .echo => controls.echo_percent = @intCast(value),
            .pitch => controls.pitch_semitones = @intCast(value),
            .radio => controls.radio_percent = @intCast(value),
            .reverb => controls.reverb_percent = @intCast(value),
            .robot => controls.robot_percent = @intCast(value),
            .vibrato => controls.vibrato_percent = @intCast(value),
        }

        assert(controls.get(control) == value);
    }

    pub fn valid(controls: Controls) bool {
        if (controls.padding != 0) return false;
        if (@abs(controls.pitch_semitones) > semitones_max) return false;
        if (controls.echo_percent > percent_max) return false;
        if (controls.radio_percent > percent_max) return false;
        if (controls.reverb_percent > percent_max) return false;
        if (controls.robot_percent > percent_max) return false;

        return controls.vibrato_percent <= percent_max;
    }
};

pub const Control = enum(u8) {
    echo,
    pitch,
    radio,
    reverb,
    robot,
    vibrato,
};

pub const Preset = enum(u8) {
    alien,
    announcer,
    astronaut,
    cathedral,
    cave,
    chipmunk,
    cyborg,
    deeper,
    demon,
    dizzy,
    elf,
    ghost,
    giant,
    higher,
    monster,
    none,
    old_record,
    radio,
    robot,
};

pub const Range = struct {
    maximum: i32,
    minimum: i32,
};

const Mixes = std.EnumArray(Control, f32);
const Ramps = std.EnumArray(Control, Ramp);

const Ramp = struct {
    end: f32,
    start: f32,

    const off: Ramp = .{ .end = 0, .start = 0 };

    fn active(ramp: Ramp) bool {
        assert(ramp.start >= 0);
        assert(ramp.end >= 0);

        if (ramp.start > 0) return true;

        return ramp.end > 0;
    }

    fn at(ramp: Ramp, index: u32) f32 {
        assert(index < frame_samples);
        assert(ramp.start >= 0);
        assert(ramp.start <= 1);
        assert(ramp.end >= 0);
        assert(ramp.end <= 1);

        const count: f32 = @floatFromInt(frame_samples);
        const position: f32 = @floatFromInt(index + 1);
        const low = @min(ramp.start, ramp.end);
        const high = @max(ramp.start, ramp.end);
        const raw = ramp.start + (ramp.end - ramp.start) * position / count;
        const result = std.math.clamp(raw, low, high);

        assert(result >= low);
        assert(result <= high);

        return result;
    }
};

const Pitch = struct {
    delays: [2]f32,
    phases: [2]u32,
    running: bool,
    semitones: f32,
};

const Vibrato = struct {
    histories: [channel_count][vibrato_history_samples]f32,
    phase: f32,
    position: u32,
};

const Echo = struct {
    buffers: [channel_count][echo_buffer_samples]f32,
    dirty: bool,
    lowpasses: [channel_count]f32,
    position: u32,
};

const Reverb = struct {
    banks: [channel_count]Bank,
    dirty: bool,
};

const Bank = struct {
    allpass_positions: [allpass_delays.len]u32,
    allpasses: [allpass_capacity]f32,
    comb_positions: [comb_delays.len]u32,
    comb_stores: [comb_delays.len]f32,
    combs: [comb_capacity]f32,
};

const Lines = struct {
    anchor: u32,
    now: u32,
};

const Pair = struct {
    left: f32,
    right: f32,
};

const Read = struct {
    fraction: f32,
    newer: u32,
    older: u32,
};

pub const frame_samples: u32 = 480;
pub const percent_max: i32 = 100;
pub const sample_rate: u32 = 48000;
pub const semitones_max: i32 = 12;
const allpass_capacity: u32 = allpass_total + allpass_delays.len * reverb_spread_samples;
const allpass_delays = [_]u32{ 605, 480, 371, 245 };
const allpass_feedback: f32 = 0.5;
const allpass_total: u32 = sum_of(&allpass_delays);
const channel_count: u32 = 2;
const comb_capacity: u32 = comb_total + comb_delays.len * reverb_spread_samples;
const comb_delays = [_]u32{ 1215, 1293, 1390, 1476, 1548, 1623, 1695, 1760 };
const comb_total: u32 = sum_of(&comb_delays);
const delay_max: f32 = 3300;
const delay_min: f32 = 2;
const denormal_floor: f32 = 1e-18;
const echo_buffer_samples: u32 = 16384;
const echo_damping: f32 = 0.45;
const echo_delay_samples: u32 = 14400;
const echo_feedback_base: f32 = 0.3;
const echo_feedback_span: f32 = 0.3;
const echo_wet: f32 = 0.6;
const glide_step: f32 = 0.25;
const grain_samples: u32 = 1920;
const history_samples: u32 = 4096;
const radio_drive: f32 = 2;
const radio_high_pass: f32 = 300;
const radio_low_pass: f32 = 3400;
const reverb_damping: f32 = 0.25;
const reverb_dry_cut: f32 = 0.35;
const reverb_feedback: f32 = 0.86;
const reverb_input_gain: f32 = 0.015;
const reverb_spread_samples: u32 = 25;
const reverb_wet: f32 = 1.9;
const robot_frequency: f32 = 70;
const semitone_glide_step: f32 = 1.5;
const splice_length: u32 = 256;
const splice_search: u32 = 640;
const vibrato_depth_max: f32 = 90;
const vibrato_frequency: f32 = 5.5;
const vibrato_glide_step: f32 = 0.04;
const vibrato_history_samples: u32 = 256;

const grain_window = window: {
    @setEvalBranchQuota(100_000);

    var result: [grain_samples]f32 = undefined;

    for (&result, 0..) |*weight, index| {
        const share: f64 = @as(f64, @floatFromInt(index)) / @as(f64, @floatFromInt(grain_samples));
        const sine = @sin(std.math.pi * share);

        weight.* = @floatCast(sine * sine);
    }

    break :window result;
};

const preset_controls = std.EnumArray(Preset, Controls).init(.{
    .alien = controls_with(&.{ .pitch = 3, .reverb = 20, .robot = 25, .vibrato = 60 }),
    .announcer = controls_with(&.{ .echo = 50, .pitch = -2, .radio = 25, .reverb = 35 }),
    .astronaut = controls_with(&.{ .echo = 10, .radio = 85, .reverb = 20 }),
    .cathedral = controls_with(&.{ .reverb = 100 }),
    .cave = controls_with(&.{ .echo = 45, .reverb = 70 }),
    .chipmunk = controls_with(&.{ .pitch = 9 }),
    .cyborg = controls_with(&.{ .pitch = -2, .radio = 45, .robot = 55 }),
    .deeper = controls_with(&.{ .pitch = -4 }),
    .demon = controls_with(&.{ .pitch = -7, .reverb = 35, .robot = 45 }),
    .dizzy = controls_with(&.{ .echo = 20, .vibrato = 100 }),
    .elf = controls_with(&.{ .pitch = 6, .reverb = 25, .vibrato = 25 }),
    .ghost = controls_with(&.{ .echo = 30, .reverb = 85, .vibrato = 45 }),
    .giant = controls_with(&.{ .pitch = -12, .reverb = 45 }),
    .higher = controls_with(&.{ .pitch = 4 }),
    .monster = controls_with(&.{ .pitch = -8, .reverb = 30 }),
    .none = .neutral,
    .old_record = controls_with(&.{ .radio = 60, .vibrato = 25 }),
    .radio = controls_with(&.{ .radio = 100 }),
    .robot = controls_with(&.{ .robot = 100 }),
});

comptime {
    assert(frame_samples * 100 == sample_rate);
    assert(std.math.isPowerOfTwo(history_samples));
    assert(std.math.isPowerOfTwo(echo_buffer_samples));
    assert(std.math.isPowerOfTwo(vibrato_history_samples));
    assert(echo_delay_samples < echo_buffer_samples);
    assert(grain_samples % 2 == 0);
    assert(2 * vibrato_depth_max + 2 < @as(f32, @floatFromInt(vibrato_history_samples)));
    assert(radio_high_pass < radio_low_pass);
    assert(reverb_feedback < 1);
    assert(echo_feedback_base + echo_feedback_span < 1);
    assert(@bitSizeOf(Controls) == 64);
    assert(channel_count == 2);
    assert(@abs(@as(f32, @floatFromInt(reverb_spread_samples)) - 23.0 * 48000.0 / 44100.0) < 0.5);

    const reach: f32 = delay_min + @as(f32, @floatFromInt(grain_samples + splice_search + 1));
    const window: f32 = @floatFromInt(history_samples - frame_samples - splice_length - 2);

    assert(reach < delay_max);
    assert(delay_max < window);

    for (std.enums.values(Preset)) |preset| assert(preset_controls.get(preset).valid());
}

const Amounts = struct {
    echo: i32 = 0,
    pitch: i32 = 0,
    radio: i32 = 0,
    reverb: i32 = 0,
    robot: i32 = 0,
    vibrato: i32 = 0,
};

fn controls_with(amounts: *const Amounts) Controls {
    assert(@abs(amounts.pitch) <= semitones_max);
    assert(@max(amounts.echo, amounts.radio, amounts.reverb, amounts.robot) <= percent_max);
    assert(amounts.vibrato <= percent_max);

    return .{
        .echo_percent = @intCast(amounts.echo),
        .pitch_semitones = @intCast(amounts.pitch),
        .radio_percent = @intCast(amounts.radio),
        .reverb_percent = @intCast(amounts.reverb),
        .robot_percent = @intCast(amounts.robot),
        .vibrato_percent = @intCast(amounts.vibrato),
    };
}

fn sum_of(values: []const u32) u32 {
    assert(values.len > 0);
    assert(values.len <= comb_delays.len);

    var result: u32 = 0;

    for (values) |value| result += value;

    assert(result >= values.len);

    return result;
}

pub fn init(voice: *Voice, controls: Controls) void {
    assert(controls.valid());
    assert(radio_high_pass < radio_low_pass);

    voice.controls = controls;
    voice.histories = @splat(@splat(0));
    voice.mixes = .initFill(0);
    voice.position = 0;
    voice.robot_phase = 0;

    voice.pitch = .{
        .delays = @splat(delay_min),
        .phases = .{ 0, @divExact(grain_samples, 2) },
        .running = false,
        .semitones = @floatFromInt(controls.pitch_semitones),
    };

    const radio = [2]Biquad{
        Biquad.design(.{
            .frequency = radio_high_pass,
            .gain_db = 0,
            .kind = .high_pass,
            .quality = Biquad.quality_butterworth,
        }),
        Biquad.design(.{
            .frequency = radio_low_pass,
            .gain_db = 0,
            .kind = .low_pass,
            .quality = Biquad.quality_butterworth,
        }),
    };

    voice.radio = .{ radio, radio };
    voice.vibrato.histories = @splat(@splat(0));
    voice.vibrato.phase = 0;
    voice.vibrato.position = 0;
    echo_clear(&voice.echo);
    reverb_clear(&voice.reverb);

    assert(voice.idle() == (controls == Controls.neutral));
}

pub fn configure(voice: *Voice, controls: Controls) void {
    assert(controls.valid());
    assert(voice.controls.valid());

    voice.controls = controls;

    if (voice.mixes.get(.pitch) == 0) {
        voice.pitch.semitones = @floatFromInt(controls.pitch_semitones);
    }
}

pub fn idle(voice: *const Voice) bool {
    assert(voice.controls.valid());
    assert(voice.mixes.values.len == 6);

    if (voice.controls != Controls.neutral) return false;

    for (voice.mixes.values) |mix| {
        if (mix != 0) return false;
    }

    if (voice.pitch.running) return false;
    if (voice.echo.dirty) return false;
    if (voice.reverb.dirty) return false;

    for (&voice.radio) |*filters| {
        for (filters) |filter| {
            if (filter.residue() != 0) return false;
        }
    }

    return true;
}

pub fn process(voice: *Voice, stereo: *Stereo) void {
    assert(voice.controls.valid());
    assert(stereo.left.len == frame_samples);

    voice.history_write(stereo);

    const ramps = voice.glide();

    if (voice.idle()) return;

    voice.pitch_apply(stereo, ramps.get(.pitch));
    voice.vibrato_apply(stereo, ramps.get(.vibrato));
    voice.robot_apply(stereo, ramps.get(.robot));
    voice.radio_apply(stereo, ramps.get(.radio));
    voice.echo_apply(stereo, ramps.get(.echo));
    voice.reverb_apply(stereo, ramps.get(.reverb));

    assert(stereo.finite());
}

pub fn controls_of(preset: Preset) Controls {
    const result = preset_controls.get(preset);

    assert(result.valid());
    assert((preset == .none) == (result == Controls.neutral));

    return result;
}

pub fn preset_of(controls: Controls) ?Preset {
    assert(controls.valid());
    assert(controls_of(.none) == Controls.neutral);

    for (std.enums.values(Preset)) |preset| {
        if (controls_of(preset) == controls) return preset;
    }

    return null;
}

pub fn range_of(control: Control) Range {
    assert(semitones_max > 0);
    assert(percent_max > 0);

    return switch (control) {
        .pitch => .{ .maximum = semitones_max, .minimum = -semitones_max },
        .echo, .radio, .reverb, .robot, .vibrato => .{ .maximum = percent_max, .minimum = 0 },
    };
}

fn history_write(voice: *Voice, stereo: *const Stereo) void {
    assert(stereo.left.len < history_samples);
    assert(std.math.isPowerOfTwo(history_samples));

    const mask = history_samples - 1;

    for (stereo.left, stereo.right) |left, right| {
        voice.histories[0][voice.position & mask] = left;
        voice.histories[1][voice.position & mask] = right;
        voice.position +%= 1;
    }
}

fn glide(voice: *Voice) Ramps {
    assert(voice.controls.valid());
    assert(glide_step > 0);

    var ramps: Ramps = .initFill(.off);

    for (std.enums.values(Control)) |control| {
        const start = voice.mixes.get(control);
        const target = target_of(voice.controls, control);
        const step = if (control == .vibrato) vibrato_glide_step else glide_step;
        const end = start + std.math.clamp(target - start, -step, step);

        voice.mixes.set(control, end);
        ramps.set(control, .{ .end = end, .start = start });
    }

    const wanted: f32 = @floatFromInt(voice.controls.pitch_semitones);

    if (wanted != 0) {
        const change = wanted - voice.pitch.semitones;

        voice.pitch.semitones += std.math.clamp(change, -semitone_glide_step, semitone_glide_step);
    }

    return ramps;
}

fn target_of(controls: Controls, control: Control) f32 {
    assert(controls.valid());
    assert(percent_max == 100);

    if (control == .pitch) {
        return if (controls.pitch_semitones == 0) 0 else 1;
    }

    const percent: f32 = @floatFromInt(controls.get(control));
    const result = percent / 100;

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

fn ratio_of(semitones: f32) f32 {
    assert(@abs(semitones) <= semitones_max);
    assert(std.math.isFinite(semitones));

    const result = std.math.exp2(semitones / 12);

    assert(result >= 0.5 - 1e-6);
    assert(result <= 2 + 1e-6);

    return result;
}

fn delay_start_of(ratio: f32) f32 {
    assert(ratio >= 0.5 - 1e-6);
    assert(ratio <= 2 + 1e-6);

    const travel: f32 = @floatFromInt(grain_samples);
    const result = delay_min + @max(0, travel * (ratio - 1));

    assert(result >= delay_min);
    assert(result + splice_search < delay_max);

    return result;
}

fn pitch_apply(voice: *Voice, stereo: *Stereo, ramp: Ramp) void {
    assert(stereo.left.len == frame_samples);
    assert(ramp.end <= 1);

    if (!ramp.active()) {
        voice.pitch.running = false;

        return;
    }

    if (!voice.pitch.running) voice.pitch_start();

    const ratio = ratio_of(voice.pitch.semitones);
    const first = voice.position -% frame_samples;

    for (&stereo.left, &stereo.right, 0..) |*left, *right, index| {
        const now = first +% @as(u32, @intCast(index));
        const shifted = voice.pitch_sample(now, ratio);
        const mix = ramp.at(@intCast(index));

        left.* += (shifted.left - left.*) * mix;
        right.* += (shifted.right - right.*) * mix;
    }
}

fn pitch_start(voice: *Voice) void {
    assert(!voice.pitch.running);
    assert(grain_samples % 2 == 0);

    const ratio = ratio_of(voice.pitch.semitones);
    const start = delay_start_of(ratio);
    const half: f32 = @floatFromInt(@divExact(grain_samples, 2));

    voice.pitch.delays = .{ start, start + half * (1 - ratio) };
    voice.pitch.phases = .{ 0, @divExact(grain_samples, 2) };
    voice.pitch.running = true;

    assert(voice.pitch.delays[1] >= delay_min);
}

fn pitch_sample(voice: *Voice, now: u32, ratio: f32) Pair {
    assert(voice.pitch.running);
    assert(ratio > 0);
    assert(voice.position -% now <= frame_samples);

    var result: Pair = .{ .left = 0, .right = 0 };

    for (0..2) |tap| {
        const phase = voice.pitch.phases[tap];
        const delay = voice.pitch.delays[tap];
        const weight = grain_window[phase];
        const tapped = voice.history_at(now, delay);

        result.left += weight * tapped.left;
        result.right += weight * tapped.right;
        voice.pitch.delays[tap] = std.math.clamp(delay + 1 - ratio, delay_min, delay_max);

        if (phase + 1 < grain_samples) {
            voice.pitch.phases[tap] = phase + 1;
        } else {
            const lines: Lines = .{ .anchor = round_of(voice.pitch.delays[1 - tap]), .now = now };

            voice.pitch.phases[tap] = 0;
            voice.pitch.delays[tap] = voice.splice(lines, ratio);
        }
    }

    return result;
}

fn round_of(delay: f32) u32 {
    assert(delay >= delay_min);
    assert(delay <= delay_max);

    return @intFromFloat(@round(delay));
}

fn splice(voice: *const Voice, lines: Lines, ratio: f32) f32 {
    assert(lines.anchor <= round_of(delay_max));
    assert(ratio > 0);

    const base: u32 = @intFromFloat(@ceil(delay_start_of(ratio)));
    var best: u32 = base;
    var score_best: f32 = -std.math.inf(f32);
    var offset: u32 = 0;

    while (offset < splice_search) : (offset += 2) {
        const score = voice.similarity(lines, base + offset);

        if (score > score_best) {
            score_best = score;
            best = base + offset;
        }
    }

    for ([2]u32{ best -| 1, best + 1 }) |candidate| {
        if (candidate < base) continue;

        const score = voice.similarity(lines, candidate);

        if (score > score_best) {
            score_best = score;
            best = candidate;
        }
    }

    assert(best >= base);
    assert(best <= base + splice_search);

    return @floatFromInt(best);
}

fn similarity(voice: *const Voice, lines: Lines, delay: u32) f32 {
    assert(delay <= round_of(delay_max));
    assert(lines.anchor <= round_of(delay_max));

    const mask = history_samples - 1;
    var product: f32 = 0;
    var energy: f32 = 0;

    for (0..splice_length) |step| {
        const back: u32 = @intCast(step);
        const reference = voice.mid_at((lines.now -% lines.anchor -% back) & mask);
        const candidate = voice.mid_at((lines.now -% delay -% back) & mask);

        product += reference * candidate;
        energy += candidate * candidate;
    }

    const result = product / @sqrt(energy + 1e-9);

    assert(!std.math.isNan(result));

    return result;
}

fn mid_at(voice: *const Voice, index: u32) f32 {
    assert(index < history_samples);

    const result = (voice.histories[0][index] + voice.histories[1][index]) * 0.5;

    assert(std.math.isFinite(result));

    return result;
}

fn history_at(voice: *const Voice, now: u32, delay: f32) Pair {
    assert(delay >= 0);
    assert(delay <= delay_max);
    assert(voice.position -% now <= frame_samples);

    const mask = history_samples - 1;
    const whole: u32 = @intFromFloat(@floor(delay));

    const read: Read = .{
        .fraction = delay - @as(f32, @floatFromInt(whole)),
        .newer = (now -% whole) & mask,
        .older = (now -% whole -% 1) & mask,
    };

    const result: Pair = .{
        .left = read_of(&voice.histories[0], read),
        .right = read_of(&voice.histories[1], read),
    };

    assert(std.math.isFinite(result.left));
    assert(std.math.isFinite(result.right));

    return result;
}

fn read_of(history: []const f32, read: Read) f32 {
    assert(read.newer < history.len);
    assert(read.older < history.len);

    const newer = history[read.newer];
    const older = history[read.older];
    const result = newer + (older - newer) * read.fraction;

    assert(std.math.isFinite(result));

    return result;
}

fn vibrato_apply(voice: *Voice, stereo: *Stereo, ramp: Ramp) void {
    assert(stereo.left.len == frame_samples);
    assert(ramp.end <= 1);
    assert(ramp.start <= 1);

    if (!ramp.active()) return;

    const vibrato = &voice.vibrato;
    const mask = vibrato_history_samples - 1;
    const rate: f32 = @floatFromInt(sample_rate);
    const increment = std.math.tau * vibrato_frequency / rate;

    for (&stereo.left, &stereo.right, 0..) |*left, *right, index| {
        vibrato.histories[0][vibrato.position & mask] = left.*;
        vibrato.histories[1][vibrato.position & mask] = right.*;

        const depth = vibrato_depth_max * ramp.at(@intCast(index));
        const delay = @max(0, depth * (1 + @sin(vibrato.phase)));
        const whole: u32 = @intFromFloat(@floor(delay));

        assert(delay >= 0);
        assert(whole < vibrato_history_samples);

        const read: Read = .{
            .fraction = delay - @as(f32, @floatFromInt(whole)),
            .newer = (vibrato.position -% whole) & mask,
            .older = (vibrato.position -% whole -% 1) & mask,
        };

        left.* = read_of(&vibrato.histories[0], read);
        right.* = read_of(&vibrato.histories[1], read);
        vibrato.phase = @mod(vibrato.phase + increment, std.math.tau);
        vibrato.position +%= 1;
    }
}

fn robot_apply(voice: *Voice, stereo: *Stereo, ramp: Ramp) void {
    assert(stereo.left.len == frame_samples);
    assert(voice.robot_phase >= 0);
    assert(ramp.end <= 1);

    if (!ramp.active()) return;

    const rate: f32 = @floatFromInt(sample_rate);
    const increment = std.math.tau * robot_frequency / rate;

    for (&stereo.left, &stereo.right, 0..) |*left, *right, index| {
        const mix = ramp.at(@intCast(index));
        const factor = 1 - mix + mix * @sin(voice.robot_phase);

        left.* *= factor;
        right.* *= factor;
        voice.robot_phase = @mod(voice.robot_phase + increment, std.math.tau);
    }
}

fn radio_apply(voice: *Voice, stereo: *Stereo, ramp: Ramp) void {
    assert(stereo.left.len == frame_samples);
    assert(voice.radio.len == channel_count);
    assert(ramp.end <= 1);

    if (!ramp.active()) {
        for (&voice.radio) |*filters| {
            for (filters) |*filter| filter.clear();
        }

        return;
    }

    const normal: f32 = std.math.tanh(radio_drive);
    const channels = [channel_count]*[frame_samples]f32{ &stereo.left, &stereo.right };

    for (&voice.radio, channels) |*filters, samples| {
        for (samples, 0..) |*sample, index| {
            const band = filters[1].process(filters[0].process(sample.*));
            const wet: f32 = std.math.tanh(radio_drive * band) / normal;

            sample.* += (wet - sample.*) * ramp.at(@intCast(index));
        }

        for (filters) |*filter| filter.flush();
    }
}

fn echo_apply(voice: *Voice, stereo: *Stereo, ramp: Ramp) void {
    assert(stereo.left.len == frame_samples);
    assert(echo_delay_samples < echo_buffer_samples);
    assert(ramp.end <= 1);

    const echo = &voice.echo;

    if (!ramp.active()) {
        if (echo.dirty) echo_clear(echo);

        return;
    }

    const mask = echo_buffer_samples - 1;
    const channels = [channel_count]*[frame_samples]f32{ &stereo.left, &stereo.right };

    echo.dirty = true;

    for (0..frame_samples) |index| {
        const amount = ramp.at(@intCast(index));
        const feedback = echo_feedback_base + echo_feedback_span * amount;
        const delayed_index = (echo.position -% echo_delay_samples) & mask;
        const write_index = echo.position & mask;

        for (&echo.buffers, &echo.lowpasses, channels) |*buffer, *lowpass, samples| {
            const delayed = buffer[delayed_index];

            lowpass.* = flushed(lowpass.* + (delayed - lowpass.*) * echo_damping);
            buffer[write_index] = samples[index] + lowpass.* * feedback;
            samples[index] += delayed * echo_wet * amount;
        }

        echo.position +%= 1;
    }
}

fn echo_clear(echo: *Echo) void {
    assert(echo.buffers.len == channel_count);
    assert(echo_buffer_samples > 0);

    echo.buffers = @splat(@splat(0));
    echo.dirty = false;
    echo.lowpasses = @splat(0);
    echo.position = 0;
}

fn reverb_apply(voice: *Voice, stereo: *Stereo, ramp: Ramp) void {
    assert(stereo.left.len == frame_samples);
    assert(reverb_dry_cut < 1);
    assert(ramp.end <= 1);

    const reverb = &voice.reverb;

    if (!ramp.active()) {
        if (reverb.dirty) reverb_clear(reverb);

        return;
    }

    reverb.dirty = true;

    for (&stereo.left, &stereo.right, 0..) |*left, *right, index| {
        const amount = ramp.at(@intCast(index));
        const input = (left.* + right.*) * 0.5 * reverb_input_gain;
        const wet_left = reverb_sample(&reverb.banks[0], 0, input);
        const wet_right = reverb_sample(&reverb.banks[1], reverb_spread_samples, input);
        const dry = 1 - reverb_dry_cut * amount;

        left.* = left.* * dry + wet_left * reverb_wet * amount;
        right.* = right.* * dry + wet_right * reverb_wet * amount;
    }
}

fn reverb_sample(bank: *Bank, spread: u32, input: f32) f32 {
    assert(std.math.isFinite(input));
    assert(spread <= reverb_spread_samples);

    var accumulated: f32 = 0;
    var offset: u32 = 0;

    for (comb_delays, &bank.comb_positions, &bank.comb_stores) |base, *position, *store| {
        const delay = base + spread;
        const line = bank.combs[offset..][0..delay];
        const output = line[position.*];

        store.* = flushed(output * (1 - reverb_damping) + store.* * reverb_damping);
        line[position.*] = input + store.* * reverb_feedback;
        position.* = if (position.* + 1 == delay) 0 else position.* + 1;
        accumulated += output;
        offset += delay;
    }

    offset = 0;

    for (allpass_delays, &bank.allpass_positions) |base, *position| {
        const delay = base + spread;
        const line = bank.allpasses[offset..][0..delay];
        const buffered = line[position.*];

        line[position.*] = flushed(accumulated + buffered * allpass_feedback);
        position.* = if (position.* + 1 == delay) 0 else position.* + 1;
        accumulated = buffered - accumulated;
        offset += delay;
    }

    assert(std.math.isFinite(accumulated));

    return accumulated;
}

fn reverb_clear(reverb: *Reverb) void {
    assert(reverb.banks.len == channel_count);
    assert(comb_capacity > comb_total);

    for (&reverb.banks) |*bank| {
        bank.allpass_positions = @splat(0);
        bank.allpasses = @splat(0);
        bank.comb_positions = @splat(0);
        bank.comb_stores = @splat(0);
        bank.combs = @splat(0);
    }

    reverb.dirty = false;
}

fn flushed(value: f32) f32 {
    assert(!std.math.isNan(value));
    assert(denormal_floor > 0);

    if (@abs(value) < denormal_floor) return 0;

    return value;
}

const testing = std.testing;

const Tone = struct {
    amplitude: f32,
    frequency: f32,
};

const Band = struct {
    high: f32,
    low: f32,
};

const Change = struct {
    controls: Controls,
    frame_index: u32,
};

const Golden = struct {
    equal: bool,
    hash: u64,
};

fn sine_fill(samples: []f32, tone: Tone) void {
    assert(samples.len > 0);
    assert(tone.frequency > 0);
    assert(tone.amplitude <= 1);

    const rate: f32 = @floatFromInt(sample_rate);

    for (samples, 0..) |*sample, index| {
        const position: f32 = @floatFromInt(index);
        const time = position / rate;

        sample.* = tone.amplitude * @sin(std.math.tau * tone.frequency * time);
    }
}

fn power_at(samples: []const f32, frequency: f32) f64 {
    assert(samples.len > 0);
    assert(frequency > 0);

    const rate: f64 = @floatFromInt(sample_rate);
    var real: f64 = 0;
    var imaginary: f64 = 0;

    for (samples, 0..) |sample, index| {
        const position: f64 = @floatFromInt(index);
        const cycles: f64 = std.math.tau * @as(f64, frequency) * position;
        const angle = cycles / rate;

        real += sample * @cos(angle);
        imaginary += sample * @sin(angle);
    }

    const count: f64 = @floatFromInt(samples.len);
    const energy: f64 = real * real + imaginary * imaginary;
    const result = energy / (count * count);

    assert(result >= 0);

    return result;
}

fn dominant(samples: []const f32, band: Band) f32 {
    assert(band.low < band.high);
    assert(samples.len > 0);

    const coarse = peak_of(samples, .{ .band = band, .step = 4 });
    const fine: Band = .{ .high = coarse + 4, .low = @max(coarse - 4, 1) };

    return peak_of(samples, .{ .band = fine, .step = 0.5 });
}

const Scan = struct {
    band: Band,
    step: f32,
};

fn peak_of(samples: []const f32, scan: Scan) f32 {
    assert(scan.band.low < scan.band.high);
    assert(scan.step > 0);
    assert(samples.len > 0);

    var best: f32 = scan.band.low;
    var best_power: f64 = 0;
    var frequency = scan.band.low;

    while (frequency <= scan.band.high) : (frequency += scan.step) {
        const power = power_at(samples, frequency);

        if (power > best_power) {
            best_power = power;
            best = frequency;
        }
    }

    return best;
}

fn render(controls: Controls, input: []const f32, output: []f32) !void {
    assert(input.len == output.len);
    assert(input.len % frame_samples == 0);
    assert(controls.valid());

    const voice = try testing.allocator.create(Voice);
    defer testing.allocator.destroy(voice);

    var stereo: Stereo = undefined;
    var offset: usize = 0;

    voice.init(controls);

    while (offset < output.len) : (offset += frame_samples) {
        stereo.left = input[offset..][0..frame_samples].*;
        stereo.right = stereo.left;
        voice.process(&stereo);

        if (controls.reverb_percent == 0) {
            try testing.expectEqualSlices(f32, &stereo.left, &stereo.right);
        }

        output[offset..][0..frame_samples].* = stereo.left;
    }
}

fn golden_of(changes: []const Change, frame_count: u32) !Golden {
    assert(changes.len > 0);
    assert(frame_count > 0);

    const voice = try testing.allocator.create(Voice);
    defer testing.allocator.destroy(voice);

    var prng = std.Random.DefaultPrng.init(0x73746572);
    const random = prng.random();
    var hasher = std.hash.Wyhash.init(0);
    var stereo: Stereo = undefined;
    var equal = true;

    voice.init(.neutral);

    for (0..frame_count) |frame_index| {
        for (changes) |change| {
            if (change.frame_index == frame_index) voice.configure(change.controls);
        }

        for (&stereo.left, 0..) |*sample, offset| {
            const position: f32 = @floatFromInt(frame_index * frame_samples + offset);
            const tone = 0.3 * @sin(std.math.tau * 220 * position / 48000);

            sample.* = tone + 0.2 * (random.float(f32) * 2 - 1);
        }

        stereo.right = stereo.left;
        voice.process(&stereo);

        if (!std.mem.eql(f32, &stereo.left, &stereo.right)) equal = false;

        hasher.update(std.mem.sliceAsBytes(&stereo.left));
    }

    return .{ .equal = equal, .hash = hasher.final() };
}

fn rms_of(samples: []const f32) f32 {
    assert(samples.len > 0);

    var sum: f64 = 0;

    for (samples) |sample| sum += sample * sample;

    const count: f64 = @floatFromInt(samples.len);
    const result: f32 = @floatCast(@sqrt(sum / count));

    assert(result >= 0);

    return result;
}

test "the pitch shifter moves a tone by its semitones in either direction" {
    const length = 36000;
    const input = try testing.allocator.alloc(f32, length);
    defer testing.allocator.free(input);

    const output = try testing.allocator.alloc(f32, length);
    defer testing.allocator.free(output);

    sine_fill(input, .{ .amplitude = 0.5, .frequency = 220 });

    for ([_]i5{ -12, -4, 4, 7, 12 }) |semitones| {
        var controls: Controls = .neutral;

        controls.pitch_semitones = semitones;
        try render(controls, input, output);

        const ratio = std.math.exp2(@as(f32, @floatFromInt(semitones)) / 12);
        const measured = dominant(output[9600..], .{ .high = 480, .low = 90 });

        try testing.expectApproxEqAbs(220 * ratio, measured, 4);
    }
}

test "a shifted steady tone keeps its level without dips where the grains overlap" {
    const length = 48000;
    const input = try testing.allocator.alloc(f32, length);
    defer testing.allocator.free(input);

    const output = try testing.allocator.alloc(f32, length);
    defer testing.allocator.free(output);

    sine_fill(input, .{ .amplitude = 0.5, .frequency = 196 });

    const level = rms_of(input);

    for ([_]i5{ -9, -3, 5, 12 }) |semitones| {
        var controls: Controls = .neutral;

        controls.pitch_semitones = semitones;
        try render(controls, input, output);

        var block: usize = 9600;

        while (block + frame_samples <= length) : (block += frame_samples) {
            const measured: f32 = rms_of(output[block..][0..frame_samples]);
            const ratio = measured / level;

            try testing.expect(ratio > 0.84);
            try testing.expect(ratio < 1.12);
        }
    }
}

test "the robot splits a tone into two sidebands" {
    const length = 24000;
    var input: [length]f32 = undefined;
    var output: [length]f32 = undefined;

    sine_fill(&input, .{ .amplitude = 0.5, .frequency = 600 });
    try render(controls_of(.robot), &input, &output);

    const upper = power_at(output[4800..], 600 + robot_frequency);
    const lower = power_at(output[4800..], 600 - robot_frequency);
    const carrier = power_at(output[4800..], 600);

    try testing.expect(upper > 50 * carrier);
    try testing.expect(lower > 50 * carrier);
}

test "the radio filters follow their designed response" {
    const voice = try testing.allocator.create(Voice);
    defer testing.allocator.destroy(voice);

    voice.init(controls_of(.radio));

    try testing.expectEqual(voice.radio[0], voice.radio[1]);

    const high_pass = voice.radio[0][0];
    const low_pass = voice.radio[0][1];
    const passband = high_pass.magnitude(2000) * low_pass.magnitude(1000);

    try testing.expectApproxEqAbs(std.math.sqrt1_2, high_pass.magnitude(radio_high_pass), 1e-3);
    try testing.expectApproxEqAbs(std.math.sqrt1_2, low_pass.magnitude(radio_low_pass), 1e-3);
    try testing.expect(high_pass.magnitude(50) < 0.05);
    try testing.expect(low_pass.magnitude(15000) < 0.06);
    try testing.expectApproxEqAbs(@as(f32, 1), passband, 0.05);
}

test "the radio passes speech frequencies and removes rumble" {
    const length = 24000;
    var input: [length]f32 = undefined;
    var output: [length]f32 = undefined;

    sine_fill(&input, .{ .amplitude = 0.2, .frequency = 80 });
    try render(controls_of(.radio), &input, &output);

    const rumble_out = power_at(output[4800..], 80);
    const rumble_in = power_at(input[4800..], 80);

    sine_fill(&input, .{ .amplitude = 0.2, .frequency = 1000 });
    try render(controls_of(.radio), &input, &output);

    const speech_out = power_at(output[4800..], 1000);
    const speech_in = power_at(input[4800..], 1000);

    try testing.expect(rumble_out < 0.05 * rumble_in);
    try testing.expect(speech_out > 0.5 * speech_in);
}

test "an impulse echoes after the delay at the wet level, and each repeat is quieter" {
    const length = 4 * echo_delay_samples + frame_samples * 10;
    const frames = @divFloor(length, frame_samples);
    const input = try testing.allocator.alloc(f32, frames * frame_samples);
    defer testing.allocator.free(input);

    const output = try testing.allocator.alloc(f32, frames * frame_samples);
    defer testing.allocator.free(output);

    var controls: Controls = .neutral;
    const start = 10 * frame_samples;

    controls.echo_percent = 100;
    @memset(input, 0);
    input[start] = 1;
    try render(controls, input, output);

    try testing.expectApproxEqAbs(@as(f32, 1), output[start], 1e-6);
    try testing.expectApproxEqAbs(echo_wet, output[start + echo_delay_samples], 1e-5);

    var previous: f32 = echo_wet;

    for (2..4) |repeat| {
        const window = output[start + repeat * echo_delay_samples ..][0..64];
        var peak: f32 = 0;

        for (window) |sample| peak = @max(peak, @abs(sample));

        try testing.expect(peak > 0);
        try testing.expect(peak < previous);

        previous = peak;
    }
}

test "the reverb's impulse response rings out and decays to nothing" {
    const seconds = 5;
    const length = seconds * sample_rate;
    const input = try testing.allocator.alloc(f32, length);
    defer testing.allocator.free(input);

    const output = try testing.allocator.alloc(f32, length);
    defer testing.allocator.free(output);

    var controls: Controls = .neutral;

    controls.reverb_percent = 100;
    @memset(input, 0);
    input[frame_samples * 8] = 1;
    try render(controls, input, output);

    var early: f64 = 0;
    var late: f64 = 0;
    const half = @divExact(sample_rate, 2);

    for (output[frame_samples * 8 + 1 ..][0..half]) |sample| early += sample * sample;
    for (output[length - half ..]) |sample| late += sample * sample;
    for (output) |sample| try testing.expect(std.math.isFinite(sample));

    try testing.expect(early > 1e-4);
    try testing.expect(late < early * 1e-6);
}

test "neutral controls leave the samples untouched, and so does a preset once it settles back" {
    const voice = try testing.allocator.create(Voice);
    defer testing.allocator.destroy(voice);

    var prng = std.Random.DefaultPrng.init(0x766f6963);
    const random = prng.random();
    var input: Stereo = undefined;
    var stereo: Stereo = undefined;
    var settled_frames: u32 = 0;

    voice.init(.neutral);

    for (0..400) |frame_index| {
        if (frame_index == 20) voice.configure(controls_of(.cave));
        if (frame_index == 120) voice.configure(controls_of(.alien));
        if (frame_index == 220) voice.configure(.neutral);

        for (&input.left, &input.right) |*left, *right| {
            left.* = 0.6 * (random.float(f32) * 2 - 1);
            right.* = 0.6 * (random.float(f32) * 2 - 1);
        }

        stereo = input;

        const was_idle = voice.idle();

        voice.process(&stereo);

        if (frame_index < 20) try testing.expectEqual(input, stereo);
        if (frame_index < 220) continue;

        if (was_idle) {
            try testing.expectEqual(input, stereo);

            settled_frames += 1;
        }
    }

    try testing.expect(settled_frames > 150);
    try testing.expect(voice.idle());
}

test "switching an effect on or off glides, so a smooth tone never jumps" {
    const voice = try testing.allocator.create(Voice);
    defer testing.allocator.destroy(voice);

    var stereo: Stereo = undefined;
    var stream: [frame_samples * 160]f32 = undefined;
    var last: Pair = .{ .left = 0, .right = 0 };
    var jump_max: f32 = 0;

    sine_fill(&stream, .{ .amplitude = 0.5, .frequency = 110 });
    voice.init(.neutral);

    for (0..160) |frame_index| {
        switch (frame_index) {
            10 => voice.configure(controls_of(.robot)),
            40 => voice.configure(controls_of(.radio)),
            70 => voice.configure(controls_of(.chipmunk)),
            100 => voice.configure(controls_of(.monster)),
            130 => voice.configure(.neutral),
            else => {},
        }

        stereo.left = stream[frame_index * frame_samples ..][0..frame_samples].*;
        stereo.right = stereo.left;
        voice.process(&stereo);

        for (stereo.left, stereo.right) |left, right| {
            jump_max = @max(jump_max, @abs(left - last.left), @abs(right - last.right));
            last = .{ .left = left, .right = right };
        }
    }

    try testing.expect(jump_max < 0.12);
}

test "each preset is found again from its own controls, and every control stays in range" {
    for (std.enums.values(Preset)) |preset| {
        const controls = controls_of(preset);

        try testing.expect(controls.valid());
        try testing.expectEqual(@as(?Preset, preset), preset_of(controls));
    }

    var custom = controls_of(.cave);

    custom.reverb_percent += 1;

    try testing.expectEqual(@as(?Preset, null), preset_of(custom));
    try testing.expectEqual(@as(?Preset, .none), preset_of(.neutral));

    for (std.enums.values(Control)) |control| {
        const range = range_of(control);
        var controls: Controls = .neutral;

        for ([_]i32{ range.minimum, range.maximum }) |value| {
            controls.set(control, value);

            try testing.expectEqual(value, controls.get(control));
            try testing.expect(controls.valid());
        }
    }

    var outside: Controls = .neutral;

    outside.pitch_semitones = -13;

    try testing.expect(!outside.valid());

    outside = .neutral;
    outside.echo_percent = 101;

    try testing.expect(!outside.valid());
}

test "equal channels give the old mono result, and only the reverb sets them apart" {
    const echo_vibrato = controls_with(&.{ .echo = 60, .vibrato = 50 });

    const with_reverb_changes = [_]Change{
        .{ .controls = controls_of(.cave), .frame_index = 20 },
        .{ .controls = controls_of(.alien), .frame_index = 100 },
        .{ .controls = controls_of(.radio), .frame_index = 180 },
        .{ .controls = controls_of(.monster), .frame_index = 240 },
        .{ .controls = controls_of(.chipmunk), .frame_index = 320 },
        .{ .controls = .neutral, .frame_index = 400 },
    };

    const without_reverb_changes = [_]Change{
        .{ .controls = controls_of(.robot), .frame_index = 20 },
        .{ .controls = controls_of(.radio), .frame_index = 80 },
        .{ .controls = controls_of(.chipmunk), .frame_index = 140 },
        .{ .controls = echo_vibrato, .frame_index = 200 },
        .{ .controls = controls_of(.deeper), .frame_index = 280 },
        .{ .controls = .neutral, .frame_index = 340 },
    };

    const with_reverb = try golden_of(&with_reverb_changes, 480);
    const without_reverb = try golden_of(&without_reverb_changes, 400);

    try testing.expectEqual(@as(u64, 0x6a9ffd53c3af5b57), with_reverb.hash);
    try testing.expect(!with_reverb.equal);
    try testing.expectEqual(@as(u64, 0xc494ee4c38027503), without_reverb.hash);
    try testing.expect(without_reverb.equal);
}

test "the stereo reverb decorrelates the two channels of a mono source" {
    const voice = try testing.allocator.create(Voice);
    defer testing.allocator.destroy(voice);

    var controls: Controls = .neutral;
    var stereo: Stereo = undefined;
    var product: f64 = 0;
    var left_energy: f64 = 0;
    var right_energy: f64 = 0;

    controls.reverb_percent = 100;
    voice.init(controls);

    for (0..200) |frame_index| {
        stereo = Stereo.silent;

        if (frame_index == 8) {
            stereo.left[0] = 1;
            stereo.right[0] = 1;
        }

        voice.process(&stereo);

        if (frame_index < 10) continue;

        for (stereo.left, stereo.right) |left, right| {
            product += left * right;
            left_energy += left * left;
            right_energy += right * right;
        }
    }

    const correlation = product / @sqrt(left_energy * right_energy);
    const balance_db = 10 * @log10(left_energy / right_energy);

    try testing.expect(left_energy > 1e-4);
    try testing.expect(@abs(correlation) < 0.5);
    try testing.expect(@abs(balance_db) < 1);
}

test "a signal on the left alone reaches the right only through the reverb" {
    const voice = try testing.allocator.create(Voice);
    defer testing.allocator.destroy(voice);

    var prng = std.Random.DefaultPrng.init(0x6c656674);
    const random = prng.random();
    var stereo: Stereo = undefined;

    for (std.enums.values(Preset)) |preset| {
        const controls = controls_of(preset);
        var right_energy: f64 = 0;

        voice.init(.neutral);
        voice.configure(controls);

        for (0..100) |_| {
            for (&stereo.left) |*sample| sample.* = 0.5 * (random.float(f32) * 2 - 1);

            stereo.right = @splat(0);
            voice.process(&stereo);

            for (stereo.right) |sample| right_energy += sample * sample;
        }

        if (controls.reverb_percent == 0) {
            try testing.expectEqual(@as(f64, 0), right_energy);
        } else {
            try testing.expect(right_energy > 0);
        }
    }
}

test "vibrato fade-out and preset transitions into giant stay finite and bounded" {
    const voice = try testing.allocator.create(Voice);
    defer testing.allocator.destroy(voice);

    var stereo: Stereo = undefined;

    for (std.enums.values(Preset)) |from_preset| {
        const targets: []const Preset = if (controls_of(from_preset).vibrato_percent > 0)
            &.{ .giant, .radio, .none }
        else
            &.{.giant};

        for (targets) |to_preset| {
            voice.init(controls_of(from_preset));

            var peak: f32 = 0;

            for (0..45) |frame_index| {
                if (frame_index == 15) voice.configure(controls_of(to_preset));

                for (0..frame_samples) |offset| {
                    const position: f32 = @floatFromInt(frame_index * frame_samples + offset);
                    const sample = 0.3 * @sin(std.math.tau * 180 * position / 48000);

                    stereo.left[offset] = sample;
                    stereo.right[offset] = sample;
                }

                voice.process(&stereo);

                for (stereo.left, stereo.right) |left, right| {
                    try testing.expect(std.math.isFinite(left));
                    try testing.expect(std.math.isFinite(right));
                    peak = @max(peak, @abs(left), @abs(right));
                }
            }

            try testing.expect(peak < 1.5);
        }
    }

    for (1..percent_max + 1) |percent| {
        voice.init(controls_with(&.{ .vibrato = @intCast(percent) }));
        voice.configure(.neutral);

        for (0..35) |frame_index| {
            for (0..frame_samples) |offset| {
                const position: f32 = @floatFromInt(frame_index * frame_samples + offset);
                const sample = 0.4 * @sin(std.math.tau * 220 * position / 48000);

                stereo.left[offset] = sample;
                stereo.right[offset] = sample;
            }

            voice.process(&stereo);

            for (stereo.left, stereo.right) |left, right| {
                try testing.expect(@abs(left) <= 0.5);
                try testing.expect(@abs(right) <= 0.5);
            }
        }
    }
}
