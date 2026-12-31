const std = @import("std");

const Emoji = @import("emoji.zig");
const engine = @import("engine.zig");
const Face = @import("face.zig");
const Hand = @import("hand.zig");
const Overlay = @import("overlay.zig");

const Point = geometry.Point;
const Shape = Overlay.Shape;
const assert = std.debug.assert;
const geometry = Face.geometry;

const Reactions = @This();

badge_count: u32,
badges: [badges_max]Badge,
burst_anchor: Point,
float_count: u32,
floats: [floats_max]Float,
piece_count: u32,
pieces: [pieces_max]Piece,
prng: std.Random.DefaultPrng,
states: std.EnumArray(Kind, State),
wave: Wave,

pub const Kind = enum(u8) {
    thumbs_up,
    thumbs_down,
    heart,
    celebrate,
    laugh,
    raise_hand,
    wave,
};

pub const Trigger = enum(u8) {
    none,
    closed_fist,
    open_palm,
    pointing_up,
    thumb_down,
    thumb_up,
    victory,
    i_love_you,
    smile,
    surprise,
    wink,
    kiss,
    wave,
    gesture_1,
    gesture_2,
    gesture_3,

    pub fn source(trigger: Trigger) Source {
        return switch (trigger) {
            .none => .none,
            .smile, .surprise, .wink, .kiss => .face,
            .closed_fist,
            .open_palm,
            .pointing_up,
            .thumb_down,
            .thumb_up,
            .victory,
            .i_love_you,
            .wave,
            .gesture_1,
            .gesture_2,
            .gesture_3,
            => .hand,
        };
    }

    pub fn slot(trigger: Trigger) ?u32 {
        const first = @backingInt(Trigger.gesture_1);
        const value = @backingInt(trigger);

        if (value < first) return null;

        const result: u32 = value - first;

        assert(result < Hand.Gesture.slot_count);
        assert(trigger.source() == .hand);

        return result;
    }
};

pub const Source = enum {
    face,
    hand,
    none,
};

pub const Triggers = std.EnumArray(Kind, Trigger);

pub const Settings = struct {
    enabled: bool,
    triggers: Triggers,

    pub const default: Settings = .{
        .enabled = false,
        .triggers = .init(.{
            .celebrate = .victory,
            .heart = .i_love_you,
            .laugh = .none,
            .raise_hand = .open_palm,
            .thumbs_down = .thumb_down,
            .thumbs_up = .thumb_up,
            .wave = .wave,
        }),
    };

    pub fn needs(settings: *const Settings, wanted: Source) bool {
        assert(wanted != .none);

        if (!settings.enabled) return false;

        for (settings.triggers.values) |trigger| {
            if (trigger.source() == wanted) return true;
        }

        return false;
    }
};

pub const Signals = struct {
    expression: ?Expression,
    gesture: ?Gesture,
    interval: f32,

    pub const Expression = struct {
        anchor: Point,
        scores: *const engine.Blendshapes.Scores,
    };

    pub const Gesture = struct {
        anchor: Point,
        recognized: *const Hand.Gesture,
        size: f32,
    };
};

pub const Scene = struct {
    overlay: *const Overlay,
    set: *const Emoji.Set,
    target: []u8,
};

const Badge = struct {
    age: f32,
    anchor: Point,
    kind: Kind,
    pinned: bool,
    release: f32,
};

const Float = struct {
    age: f32,
    column: f32,
    drift: f32,
    emoji: Emoji.Name,
    life: f32,
    phase: f32,
    size: f32,
    tilt: f32,

    fn progress(float: *const Float) f32 {
        assert(float.life > 0);

        const result = float.age / float.life;

        assert(result <= 1);

        return result;
    }
};

const Launch = struct {
    bin: u32,
    emoji: Emoji.Name,
    order: u32,
};

const Piece = struct {
    age: f32,
    color: [3]u8,
    position: Point,
    spin: f32,
    turn: f32,
    velocity: Point,
};

const Pose = struct {
    center: Point,
    opacity: f32,
    side: f32,
    turn: f32,
};

const Span = struct {
    high: f32,
    low: f32,

    fn at(span: Span, share: f32) f32 {
        assert(span.low <= span.high);
        assert(share >= 0);
        assert(share <= 1);

        return span.low + (span.high - span.low) * share;
    }
};

const State = struct {
    armed: bool,
    cooldown: f32,
    hold: f32,
};

const Look = struct {
    opacity: f32,
    rise: f32,
    scale: f32,
};

const Motion = struct {
    holding: bool,
    swinging: bool,
    waving: bool,
};

const Step = struct {
    activity: *const std.EnumSet(Kind),
    settings: *const Settings,
    signals: *const Signals,
};

const Swing = struct {
    across: f32,
    open: bool,
    reach: f32,
};

const Wave = struct {
    direction: i8,
    extreme: f32,
    tracking: bool,
    turn_ages: [wave_turns_max]f32,
    turn_count: u32,

    const idle: Wave = .{
        .direction = 0,
        .extreme = 0,
        .tracking = false,
        .turn_ages = @splat(0),
        .turn_count = 0,
    };
};

const badge_fraction: f32 = 0.15;
const badges_max: u32 = 8;
const confidence_min: f32 = 0.6;
const cooldown_seconds: f32 = 2;
const fade_seconds: f32 = 0.7;
const float_appear_seconds: f32 = 0.12;
const float_drifts: Span = .{ .high = 0.035, .low = 0.012 };
const float_fade_seconds: f32 = 0.5;
const float_margin: f32 = 0.06;
const float_pop_seconds: f32 = 0.3;
const float_sizes: Span = .{ .high = 0.13, .low = 0.07 };
const float_speeds: Span = .{ .high = 0.62, .low = 0.38 };
const float_tilt_max: f32 = 0.3;
const floats_max: u32 = 64;
const hold_seconds: f32 = 0.4;
const kind_count: u32 = std.enums.values(Kind).len;
const lifetime_seconds: f32 = 2;
const piece_fade_seconds: f32 = 0.4;
const piece_gravity: f32 = 1.6;
const piece_length: f32 = 0.022;
const piece_lifetime_seconds: f32 = 1.6;
const piece_width: f32 = 0.009;
const pieces_max: u32 = 36;
const pop_scale: f32 = 0.3;
const pop_seconds: f32 = 0.25;
const release_seconds: f32 = 0.4;
const rise_fraction: f32 = 0.22;
const seed: u64 = 0x6d69_7261_6765;
const sway_hertz: f32 = 0.9;
const trigger_count: u32 = std.enums.values(Trigger).len;
const wave_count: u32 = 16;
const wave_seconds: f32 = 1.2;
const wave_swing_min: f32 = 0.35;
const wave_turns_max: u32 = 8;
const wave_turns_wanted: u32 = 2;
const wave_window_seconds: f32 = 1.5;

const float_life_max: f32 = (1 + float_sizes.high) / float_speeds.low;

const confetti_colors = [_][3]u8{
    .{ 0xff, 0xb2, 0x24 },
    .{ 0xe5, 0x48, 0x4d },
    .{ 0x3e, 0x63, 0xdd },
    .{ 0x30, 0xa4, 0x6c },
    .{ 0xd6, 0x40, 0x9f },
};

comptime {
    assert(kind_count < badges_max);
    assert(lifetime_seconds <= cooldown_seconds);
    assert(piece_lifetime_seconds < cooldown_seconds);
    assert(pop_seconds + fade_seconds < lifetime_seconds);
    assert(wave_count <= floats_max);
    assert(wave_count < 256);
    assert(float_speeds.low > 0);
    assert(float_appear_seconds + float_fade_seconds < (1 + float_sizes.low) / float_speeds.high);
    assert(float_margin * 2 < 1);

    assert(trigger_count - @backingInt(Trigger.gesture_1) == Hand.Gesture.slot_count);
    assert(wave_turns_wanted < wave_turns_max);

    for (std.enums.values(Hand.Gesture.Label)) |label| {
        const trigger = @field(Trigger, @tagName(label));

        assert(@backingInt(trigger) == @backingInt(label));
    }
}

pub fn emoji_of(kind: Kind) Emoji.Name {
    return switch (kind) {
        .celebrate => .party_popper,
        .heart => .red_heart,
        .laugh => .face_with_tears_of_joy,
        .raise_hand => .raised_hand,
        .thumbs_down => .thumbs_down,
        .thumbs_up => .thumbs_up,
        .wave => .waving_hand,
    };
}

pub fn reset(reactions: *Reactions) void {
    const idle: State = .{ .armed = true, .cooldown = 0, .hold = 0 };

    reactions.badge_count = 0;
    reactions.burst_anchor = geometry.zero;
    reactions.float_count = 0;
    reactions.piece_count = 0;
    reactions.prng = .init(seed);
    reactions.states = .initFill(idle);
    reactions.wave = .idle;

    assert(!reactions.visible());
}

pub fn visible(reactions: *const Reactions) bool {
    assert(reactions.badge_count <= badges_max);
    assert(reactions.piece_count <= pieces_max);
    assert(reactions.float_count <= floats_max);

    if (reactions.badge_count > 0) return true;
    if (reactions.float_count > 0) return true;

    return reactions.piece_count > 0;
}

pub fn update(reactions: *Reactions, settings: *const Settings, signals: *const Signals) void {
    assert(signals.interval > 0);
    assert(signals.interval < 1);

    var activity: std.EnumSet(Kind) = .empty;

    reactions.wave_track(signals);

    if (settings.enabled) {
        const motion = reactions.motion_of();

        for (std.enums.values(Kind)) |kind| {
            const confidence = confidence_of(settings.triggers.get(kind), signals, motion);

            if (confidence >= confidence_min) activity.insert(kind);
        }
    }

    const step: Step = .{ .activity = &activity, .settings = settings, .signals = signals };

    reactions.badges_advance(&step);
    reactions.pieces_advance(signals.interval);
    reactions.floats_advance(signals.interval);

    for (std.enums.values(Kind)) |kind| {
        if (!reactions.state_step(kind, activity.contains(kind), signals.interval)) continue;
        if (reactions.pinned(kind)) continue;

        const anchor = anchor_of(settings.triggers.get(kind), signals) orelse continue;

        reactions.fire(kind, anchor);
    }

    assert(reactions.badge_count <= badges_max);
    assert(reactions.piece_count <= pieces_max);
}

pub fn flood(reactions: *Reactions, emoji: Emoji.Name) void {
    assert(reactions.float_count <= floats_max);
    assert(wave_count <= floats_max);

    const random = reactions.prng.random();
    var bins: [wave_count]u8 = undefined;

    for (&bins, 0..) |*bin, index| bin.* = @intCast(index);

    random.shuffle(u8, &bins);

    for (bins, 0..) |bin, order| {
        const launch: Launch = .{ .bin = bin, .emoji = emoji, .order = @intCast(order) };
        const float = float_of(random, launch);

        reactions.float_add(&float);
    }

    assert(reactions.float_count >= wave_count);
    assert(reactions.float_count <= floats_max);
}

fn float_of(random: std.Random, launch: Launch) Float {
    assert(launch.bin < wave_count);
    assert(launch.order < wave_count);

    const count: f32 = @floatFromInt(wave_count);
    const bin: f32 = @floatFromInt(launch.bin);
    const order: f32 = @floatFromInt(launch.order);
    const span: f32 = 1 - 2 * float_margin;
    const size = float_sizes.at(random.float(f32));
    const speed = float_speeds.at(random.float(f32));
    const travel: f32 = 1 + size;
    const delay = (order + random.float(f32)) / count * wave_seconds;

    const result: Float = .{
        .age = -delay,
        .column = float_margin + span * (bin + random.float(f32)) / count,
        .drift = float_drifts.at(random.float(f32)),
        .emoji = launch.emoji,
        .life = travel / speed,
        .phase = std.math.tau * random.float(f32),
        .size = size,
        .tilt = float_tilt_max * (2 * random.float(f32) - 1),
    };

    assert(result.age <= 0);
    assert(result.life <= float_life_max);

    return result;
}

fn float_add(reactions: *Reactions, float: *const Float) void {
    assert(reactions.float_count <= floats_max);
    assert(float.life > 0);

    if (reactions.float_count < floats_max) {
        reactions.floats[reactions.float_count] = float.*;
        reactions.float_count += 1;
    } else {
        reactions.floats[reactions.float_nearest_end()] = float.*;
    }

    assert(reactions.float_count > 0);
}

fn float_nearest_end(reactions: *const Reactions) u32 {
    assert(reactions.float_count == floats_max);
    assert(reactions.floats[0].life > 0);

    var result: u32 = 0;
    var progress_best = reactions.floats[0].progress();

    for (reactions.floats[1..reactions.float_count], 1..) |*float, index| {
        const progress = float.progress();

        if (progress > progress_best) {
            progress_best = progress;
            result = @intCast(index);
        }
    }

    assert(result < reactions.float_count);

    return result;
}

fn floats_advance(reactions: *Reactions, interval: f32) void {
    assert(interval > 0);
    assert(reactions.float_count <= floats_max);

    var kept: u32 = 0;

    for (reactions.floats[0..reactions.float_count]) |float| {
        var next = float;

        next.age += interval;

        if (next.age >= next.life) continue;

        reactions.floats[kept] = next;
        kept += 1;
    }

    reactions.float_count = kept;
}

fn state_step(reactions: *Reactions, kind: Kind, active: bool, interval: f32) bool {
    assert(interval > 0);
    assert(interval < 1);

    const state = reactions.states.getPtr(kind);

    state.cooldown = @max(state.cooldown - interval, 0);

    if (!active) {
        state.armed = true;
        state.hold = 0;

        return false;
    }

    state.hold = @min(state.hold + interval, hold_seconds);

    if (!state.armed) return false;
    if (state.hold < hold_seconds) return false;
    if (state.cooldown > 0) return false;

    state.armed = false;
    state.cooldown = cooldown_seconds;

    return true;
}

fn pinned(reactions: *const Reactions, kind: Kind) bool {
    assert(reactions.badge_count <= badges_max);

    switch (kind) {
        .raise_hand => {},
        .celebrate, .heart, .laugh, .thumbs_down, .thumbs_up, .wave => return false,
    }

    for (reactions.badges[0..reactions.badge_count]) |*badge| {
        if (badge.pinned) {
            assert(badge.kind == .raise_hand);

            return true;
        }
    }

    return false;
}

fn confidence_of(trigger: Trigger, signals: *const Signals, motion: Motion) f32 {
    assert(signals.interval > 0);
    assert(signals.interval < 1);

    const result = switch (trigger.source()) {
        .none => 0,
        .face => if (signals.expression) |*expression| expression_of(trigger, expression) else 0,
        .hand => if (signals.gesture) |*gesture| gesture_of(trigger, gesture, motion) else 0,
    };

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

fn expression_of(trigger: Trigger, expression: *const Signals.Expression) f32 {
    assert(trigger.source() == .face);
    assert(std.math.isFinite(expression.anchor[0]));

    const scores = expression.scores;
    const blink_left = scores.of(.eye_blink_left);
    const blink_right = scores.of(.eye_blink_right);

    const result: f32 = switch (trigger) {
        .smile => (scores.of(.mouth_smile_left) + scores.of(.mouth_smile_right)) * 0.5,
        .surprise => @min(scores.of(.jaw_open), scores.of(.brow_inner_up)),
        .wink => @min(@max(blink_left, blink_right), 1 - @min(blink_left, blink_right)),
        .kiss => scores.of(.mouth_pucker),
        else => unreachable,
    };

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

fn gesture_of(trigger: Trigger, gesture: *const Signals.Gesture, motion: Motion) f32 {
    assert(trigger.source() == .hand);
    assert(std.math.isFinite(gesture.anchor[0]));

    if (trigger == .wave) return if (motion.waving) 1 else 0;

    if (trigger == .open_palm) {
        if (motion.swinging) {
            if (!motion.holding) return 0;
        }
    }

    const recognized = gesture.recognized;

    if (trigger.slot()) |slot| {
        const custom = recognized.custom orelse return 0;

        return if (custom == slot) 1 else 0;
    }

    if (recognized.custom != null) return 0;
    if (@backingInt(recognized.label) != @backingInt(trigger)) return 0;

    return recognized.score;
}

fn wave_track(reactions: *Reactions, signals: *const Signals) void {
    assert(signals.interval > 0);
    assert(reactions.wave.turn_count <= wave_turns_max);

    const wave = &reactions.wave;
    var kept: u32 = 0;

    for (wave.turn_ages[0..wave.turn_count]) |age| {
        const older = age + signals.interval;

        if (older > wave_window_seconds) continue;

        wave.turn_ages[kept] = older;
        kept += 1;
    }

    wave.turn_count = kept;

    const gesture = signals.gesture orelse {
        reactions.wave = .idle;

        return;
    };

    if (!wave.tracking) {
        wave.tracking = true;
        wave.extreme = gesture.anchor[0];

        return;
    }

    const recognized = gesture.recognized;
    var open = false;

    if (recognized.label == .open_palm) open = recognized.score >= confidence_min;

    const swing: Swing = .{
        .across = gesture.anchor[0],
        .open = open,
        .reach = wave_swing_min * gesture.size,
    };

    wave_swing(wave, swing);
}

fn wave_swing(wave: *Wave, swing: Swing) void {
    assert(wave.tracking);
    assert(swing.reach >= 0);
    assert(std.math.isFinite(swing.across));

    const across = swing.across;
    const direction: i8 = if (across > wave.extreme) 1 else -1;
    const travel = @abs(across - wave.extreme);

    if (wave.direction == 0) {
        if (travel < swing.reach) return;

        wave.direction = direction;
        wave.extreme = across;

        return;
    }

    if (direction == wave.direction) {
        wave.extreme = across;

        return;
    }

    if (travel < swing.reach) return;

    if (swing.open) {
        if (wave.turn_count < wave_turns_max) {
            wave.turn_ages[wave.turn_count] = 0;
            wave.turn_count += 1;
        }
    }

    wave.direction = direction;
    wave.extreme = across;
}

fn motion_of(reactions: *const Reactions) Motion {
    assert(reactions.wave.turn_count <= wave_turns_max);
    assert(reactions.badge_count <= badges_max);

    var holding = false;

    for (reactions.badges[0..reactions.badge_count]) |*badge| {
        if (badge.pinned) holding = true;
    }

    return .{
        .holding = holding,
        .swinging = reactions.wave.turn_count > 0,
        .waving = reactions.wave.turn_count >= wave_turns_wanted,
    };
}

fn anchor_of(trigger: Trigger, signals: *const Signals) ?Point {
    assert(signals.interval > 0);
    assert(signals.interval < 1);

    return switch (trigger.source()) {
        .none => null,
        .face => if (signals.expression) |expression| expression.anchor else null,
        .hand => if (signals.gesture) |gesture| gesture.anchor else null,
    };
}

fn fire(reactions: *Reactions, kind: Kind, anchor: Point) void {
    assert(std.math.isFinite(anchor[0]));
    assert(std.math.isFinite(anchor[1]));

    const badge: Badge = .{
        .age = 0,
        .anchor = anchor,
        .kind = kind,
        .pinned = kind == .raise_hand,
        .release = 0,
    };

    if (reactions.badge_count < badges_max) {
        reactions.badges[reactions.badge_count] = badge;
        reactions.badge_count += 1;
    } else {
        reactions.badges[reactions.oldest()] = badge;
    }

    if (kind == .celebrate) reactions.burst(anchor);
}

fn oldest(reactions: *const Reactions) u32 {
    assert(reactions.badge_count == badges_max);
    assert(reactions.badges[0].age >= 0);

    var result: u32 = 0;

    for (reactions.badges[0..reactions.badge_count], 0..) |*badge, index| {
        if (badge.age > reactions.badges[result].age) result = @intCast(index);
    }

    assert(result < reactions.badge_count);

    return result;
}

fn badges_advance(reactions: *Reactions, step: *const Step) void {
    assert(reactions.badge_count <= badges_max);
    assert(step.signals.interval > 0);

    const interval = step.signals.interval;
    var kept: u32 = 0;

    for (reactions.badges[0..reactions.badge_count]) |badge| {
        var next = badge;

        if (next.pinned) {
            next.age = @min(next.age + interval, pop_seconds);

            pin_step(&next, step);
        } else {
            next.age += interval;
        }

        if (next.age >= lifetime_seconds) continue;

        reactions.badges[kept] = next;
        kept += 1;
    }

    reactions.badge_count = kept;
}

fn pin_step(badge: *Badge, step: *const Step) void {
    assert(badge.pinned);
    assert(badge.release < release_seconds);

    if (step.activity.contains(badge.kind)) {
        const trigger = step.settings.triggers.get(badge.kind);

        if (anchor_of(trigger, step.signals)) |anchor| {
            badge.anchor = anchor;
            badge.release = 0;

            return;
        }
    }

    badge.release += step.signals.interval;

    if (badge.release >= release_seconds) badge.pinned = false;
}

fn burst(reactions: *Reactions, anchor: Point) void {
    assert(std.math.isFinite(anchor[0]));
    assert(std.math.isFinite(anchor[1]));

    const random = reactions.prng.random();

    reactions.burst_anchor = anchor;
    reactions.piece_count = pieces_max;

    for (&reactions.pieces) |*piece| {
        const angle = std.math.pi * (-5.0 / 6.0 + 2.0 / 3.0 * random.float(f32));
        const speed = 0.6 + 0.6 * random.float(f32);

        piece.* = .{
            .age = 0,
            .color = confetti_colors[random.uintLessThan(u32, confetti_colors.len)],
            .position = geometry.zero,
            .spin = -12 + 24 * random.float(f32),
            .turn = std.math.tau * random.float(f32),
            .velocity = .{ speed * @cos(angle), speed * @sin(angle) },
        };
    }
}

fn pieces_advance(reactions: *Reactions, interval: f32) void {
    assert(interval > 0);
    assert(reactions.piece_count <= pieces_max);

    var kept: u32 = 0;

    for (reactions.pieces[0..reactions.piece_count]) |piece| {
        var next = piece;

        next.age += interval;
        next.velocity[1] += piece_gravity * interval;
        next.position += next.velocity * geometry.splat(interval);
        next.turn += next.spin * interval;

        if (next.age >= piece_lifetime_seconds) continue;

        reactions.pieces[kept] = next;
        kept += 1;
    }

    reactions.piece_count = kept;
}

pub fn draw(reactions: *const Reactions, scene: *const Scene) void {
    assert(scene.target.len == scene.overlay.extent.bytes());
    assert(reactions.badge_count <= badges_max);
    assert(reactions.float_count <= floats_max);

    for (reactions.floats[0..reactions.float_count]) |*float| {
        float_draw(float, scene);
    }

    const origin = start_of(scene.overlay, reactions.burst_anchor);

    for (reactions.pieces[0..reactions.piece_count]) |*piece| {
        piece_draw(piece, scene, origin);
    }

    for (reactions.badges[0..reactions.badge_count]) |*badge| {
        badge_draw(badge, scene);
    }
}

fn float_draw(float: *const Float, scene: *const Scene) void {
    assert(float.age < float.life);
    assert(scene.target.len == scene.overlay.extent.bytes());

    const pose = pose_of(float, scene.overlay.extent) orelse return;
    const axis: Point = .{ @cos(pose.turn), @sin(pose.turn) };
    const reach = (axis + geometry.perpendicular(axis)) * geometry.splat(pose.side * 0.5);
    const sprite = scene.set.getPtrConst(float.emoji).level_of(pose.side);

    const placement: Overlay.Placement = .{
        .axis = axis,
        .origin = pose.center - reach,
        .scale = geometry.splat(pose.side),
    };

    const stamp: Overlay.Stamp = .{
        .opacity = pose.opacity,
        .placement = &placement,
        .sprite = sprite,
    };

    scene.overlay.sprite_draw(scene.target, &stamp);
}

fn pose_of(float: *const Float, extent: Face.frame.Extent) ?Pose {
    assert(float.age < float.life);
    assert(float.size > 0);
    assert(extent.height > 0);

    if (float.age < 0) return null;

    const width: f32 = @floatFromInt(extent.width);
    const height: f32 = @floatFromInt(extent.height);
    const progress = float.progress();
    const sway = float.phase + std.math.tau * sway_hertz * float.age;
    const rise = (1 + float.size * 0.5) - progress * (1 + float.size);
    const popped = std.math.clamp(float.age / float_pop_seconds, 0, 1);
    const appear = std.math.clamp(float.age / float_appear_seconds, 0, 1);
    const fade = std.math.clamp((float.life - float.age) / float_fade_seconds, 0, 1);
    const scale = pop_scale + (1 - pop_scale) * overshoot(popped);

    const result: Pose = .{
        .center = .{ float.column * width + float.drift * height * @sin(sway), rise * height },
        .opacity = appear * fade,
        .side = float.size * height * scale,
        .turn = float.tilt * @cos(sway),
    };

    assert(result.side > 0);
    assert(result.opacity <= 1);

    return result;
}

fn piece_draw(piece: *const Piece, scene: *const Scene, origin: Point) void {
    assert(piece.age < piece_lifetime_seconds);
    assert(scene.target.len == scene.overlay.extent.bytes());
    assert(std.math.isFinite(origin[0]));
    assert(std.math.isFinite(origin[1]));

    const height: f32 = @floatFromInt(scene.overlay.extent.height);
    const remaining: f32 = piece_lifetime_seconds - piece.age;
    const direction: Point = .{ @cos(piece.turn), @sin(piece.turn) };
    const reach = direction * geometry.splat(piece_length * 0.5);

    const segment: Overlay.Segment = .{
        .first = -reach,
        .radius = piece_width * 0.5,
        .second = reach,
    };

    const shape: Shape = .{
        .color = piece.color,
        .form = .{ .segment = segment },
        .opacity = std.math.clamp(remaining / piece_fade_seconds, 0, 1),
    };

    const placement: Overlay.Placement = .{
        .axis = .{ 1, 0 },
        .origin = origin + piece.position * geometry.splat(height),
        .scale = geometry.splat(height),
    };

    scene.overlay.draw(scene.target, &.{shape}, &placement);
}

fn badge_draw(badge: *const Badge, scene: *const Scene) void {
    assert(badge.age < lifetime_seconds);
    assert(scene.target.len == scene.overlay.extent.bytes());

    const height: f32 = @floatFromInt(scene.overlay.extent.height);
    const look = look_of(badge.age);
    const side: f32 = badge_fraction * height * look.scale;
    const center = start_of(scene.overlay, badge.anchor) - Point{ 0, look.rise * height };
    const sprite = scene.set.getPtrConst(emoji_of(badge.kind)).level_of(side);

    const placement: Overlay.Placement = .{
        .axis = .{ 1, 0 },
        .origin = center - geometry.splat(side * 0.5),
        .scale = geometry.splat(side),
    };

    const stamp: Overlay.Stamp = .{
        .opacity = look.opacity,
        .placement = &placement,
        .sprite = sprite,
    };

    scene.overlay.sprite_draw(scene.target, &stamp);
}

fn start_of(overlay: *const Overlay, anchor: Point) Point {
    assert(overlay.extent.width > 0);
    assert(overlay.extent.height > 0);
    assert(std.math.isFinite(anchor[0]));
    assert(std.math.isFinite(anchor[1]));

    const width: f32 = @floatFromInt(overlay.extent.width);
    const height: f32 = @floatFromInt(overlay.extent.height);
    const rest = badge_fraction * height * 0.5;
    const point = overlay.point(anchor);

    const result: Point = .{
        std.math.clamp(point[0], rest, @max(width - rest, rest)),
        @max(point[1] - rest, rest),
    };

    assert(result[0] >= rest);
    assert(result[1] >= rest);

    return result;
}

fn look_of(age: f32) Look {
    assert(age >= 0);
    assert(age < lifetime_seconds);

    const popped = std.math.clamp(age / pop_seconds, 0, 1);
    const risen: f32 = age - pop_seconds;
    const left: f32 = lifetime_seconds - age;
    const travel = std.math.clamp(risen / (lifetime_seconds - pop_seconds), 0, 1);

    const result: Look = .{
        .opacity = std.math.clamp(left / fade_seconds, 0, 1),
        .rise = rise_fraction * (1 - (1 - travel) * (1 - travel)),
        .scale = pop_scale + (1 - pop_scale) * overshoot(popped),
    };

    assert(result.opacity > 0);
    assert(result.scale > 0);

    return result;
}

fn overshoot(progress: f32) f32 {
    assert(progress >= 0);
    assert(progress <= 1);

    const back: f32 = 1.70158;
    const late = progress - 1;
    const result = 1 + (back + 1) * late * late * late + back * late * late;

    assert(result >= 0);

    return result;
}

const testing = std.testing;

const black = [4]u8{ 16, 128, 16, 128 };
const step_seconds: f32 = 0.125;
const still: Motion = .{ .holding = false, .swinging = false, .waving = false };

const TestSet = struct {
    memory: []u8,
    set: Emoji.Set,

    fn init(test_set: *TestSet) !void {
        const total = Emoji.set_bytes + Emoji.pixels_bytes + Emoji.scratch_bytes;

        test_set.memory = try testing.allocator.alloc(u8, total);
        errdefer testing.allocator.free(test_set.memory);

        try Emoji.set_decode(&test_set.set, &.{
            .pixels = test_set.memory[Emoji.set_bytes..][0..Emoji.pixels_bytes],
            .scratch = test_set.memory[Emoji.set_bytes + Emoji.pixels_bytes ..],
            .storage = test_set.memory[0..Emoji.set_bytes],
        });
    }

    fn deinit(test_set: *TestSet) void {
        assert(test_set.memory.len > Emoji.set_bytes);

        testing.allocator.free(test_set.memory);
    }
};

fn signals_of(recognized: *const Hand.Gesture) Signals {
    assert(recognized.score >= 0);
    assert(recognized.score <= 1);

    return .{
        .expression = null,
        .gesture = .{ .anchor = .{ 320, 200 }, .recognized = recognized, .size = 100 },
        .interval = step_seconds,
    };
}

fn fired_count(reactions: *const Reactions) u32 {
    assert(reactions.badge_count <= badges_max);

    var result: u32 = 0;

    for (reactions.badges[0..reactions.badge_count]) |*badge| {
        if (badge.age == 0) result += 1;
    }

    assert(result <= reactions.badge_count);

    return result;
}

fn recognized_of(label: Hand.Gesture.Label, score: f32) Hand.Gesture {
    assert(score >= 0);
    assert(score <= 1);

    var result: Hand.Gesture = .none;

    result.label = label;
    result.score = score;

    return result;
}

fn changed_within(target: []const u8, extent: Face.frame.Extent, center: Point, reach: f32) !u32 {
    assert(target.len == extent.bytes());
    assert(reach > 0);
    assert(std.math.isFinite(center[0]));
    assert(std.math.isFinite(center[1]));

    var changed: u32 = 0;

    for (0..extent.height) |row| {
        for (0..@divExact(extent.width, 2)) |pair| {
            const bytes = target[row * extent.stride() + pair * 4 ..][0..4];

            if (std.mem.eql(u8, bytes, &black)) continue;

            const spot: Point = .{ @floatFromInt(pair * 2), @floatFromInt(row) };

            changed += 1;

            try testing.expect(geometry.norm(spot - center) < reach);
        }
    }

    assert(changed <= extent.height * @divExact(extent.width, 2));

    return changed;
}

test Reactions {
    var reactions: Reactions = undefined;
    var settings: Settings = .default;
    const recognized = recognized_of(.thumb_up, 0.9);
    const signals = signals_of(&recognized);
    var fires: u32 = 0;

    reactions.reset();
    settings.enabled = true;

    for (0..8) |_| {
        reactions.update(&settings, &signals);
        fires += fired_count(&reactions);
    }

    try testing.expectEqual(@as(u32, 1), fires);
    try testing.expectEqual(Kind.thumbs_up, reactions.badges[0].kind);
    try testing.expect(reactions.visible());

    const silent: Signals = .{ .expression = null, .gesture = null, .interval = step_seconds };

    for (0..16) |_| {
        reactions.update(&settings, &silent);
    }

    try testing.expect(!reactions.visible());
}

test "a held trigger fires once, rearms on release, and waits out its cooldown" {
    var reactions: Reactions = undefined;
    var settings: Settings = .default;
    const held = recognized_of(.thumb_up, 0.9);
    const open = recognized_of(.none, 0.9);
    var fires: [4]u32 = undefined;
    var fire_count: u32 = 0;

    reactions.reset();
    settings.enabled = true;

    for (1..25) |step| {
        const recognized = if (step == 5) &open else &held;

        reactions.update(&settings, &signals_of(recognized));

        if (fired_count(&reactions) == 0) continue;
        if (fire_count == fires.len) return error.TestUnexpectedResult;

        fires[fire_count] = @intCast(step);
        fire_count += 1;
    }

    try testing.expectEqualSlices(u32, &.{ 4, 20 }, fires[0..fire_count]);
}

test "a confidence below the floor or a disabled set never fires" {
    var reactions: Reactions = undefined;
    var settings: Settings = .default;
    const doubtful = recognized_of(.thumb_up, 0.55);

    reactions.reset();
    settings.enabled = true;

    for (0..32) |_| {
        reactions.update(&settings, &signals_of(&doubtful));
    }

    try testing.expect(!reactions.visible());

    const certain = recognized_of(.thumb_up, 0.95);

    settings.enabled = false;

    for (0..32) |_| {
        reactions.update(&settings, &signals_of(&certain));
    }

    try testing.expect(!reactions.visible());
}

test "a custom gesture outranks the canned label it resembles" {
    var recognized = recognized_of(.thumb_up, 0.95);
    const signals = signals_of(&recognized);

    try testing.expectEqual(@as(f32, 0.95), confidence_of(.thumb_up, &signals, still));
    try testing.expectEqual(@as(f32, 0), confidence_of(.gesture_2, &signals, still));
    try testing.expectEqual(@as(f32, 0), confidence_of(.victory, &signals, still));

    recognized.custom = 1;

    try testing.expectEqual(@as(f32, 0), confidence_of(.thumb_up, &signals, still));
    try testing.expectEqual(@as(f32, 0), confidence_of(.gesture_1, &signals, still));
    try testing.expectEqual(@as(f32, 1), confidence_of(.gesture_2, &signals, still));
    try testing.expectEqual(@as(f32, 0), confidence_of(.smile, &signals, still));
}

test "the expression triggers read their blendshapes" {
    const Blendshape = engine.Blendshapes.Shape;
    const Entry = struct { shape: Blendshape, value: f32 };
    var scores: engine.Blendshapes.Scores = .{ .values = @splat(0) };

    const signals: Signals = .{
        .expression = .{ .anchor = .{ 100, 100 }, .scores = &scores },
        .gesture = null,
        .interval = step_seconds,
    };

    const entries = [_]Entry{
        .{ .shape = .brow_inner_up, .value = 0.4 },
        .{ .shape = .eye_blink_left, .value = 0.9 },
        .{ .shape = .eye_blink_right, .value = 0.1 },
        .{ .shape = .jaw_open, .value = 0.7 },
        .{ .shape = .mouth_pucker, .value = 0.65 },
        .{ .shape = .mouth_smile_left, .value = 0.8 },
        .{ .shape = .mouth_smile_right, .value = 0.6 },
    };

    for (entries) |entry| {
        scores.values[@backingInt(entry.shape)] = entry.value;
    }

    try testing.expectApproxEqAbs(@as(f32, 0.7), confidence_of(.smile, &signals, still), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.4), confidence_of(.surprise, &signals, still), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.9), confidence_of(.wink, &signals, still), 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0.65), confidence_of(.kiss, &signals, still), 1e-6);
    try testing.expectEqual(@as(f32, 0), confidence_of(.thumb_up, &signals, still));

    scores.values[@backingInt(Blendshape.eye_blink_right)] = 0.9;

    try testing.expectApproxEqAbs(@as(f32, 0.1), confidence_of(.wink, &signals, still), 1e-6);
}

const Sweep = struct {
    amplitude: f32,
    hertz: f32,
    label: Hand.Gesture.Label,
    seconds: f32,
};

fn swept(reactions: *Reactions, settings: *const Settings, sweep: Sweep) std.EnumSet(Kind) {
    assert(sweep.seconds > 0);
    assert(sweep.amplitude >= 0);

    const interval: f32 = 1.0 / 30.0;
    const recognized = recognized_of(sweep.label, 0.9);
    const steps: u32 = @intFromFloat(sweep.seconds / interval);
    var fired: std.EnumSet(Kind) = .empty;

    for (0..steps) |step| {
        const time = @as(f32, @floatFromInt(step)) * interval;
        const across = 320 + sweep.amplitude * @sin(std.math.tau * sweep.hertz * time);

        const signals: Signals = .{
            .expression = null,
            .gesture = .{ .anchor = .{ across, 200 }, .recognized = &recognized, .size = 100 },
            .interval = interval,
        };

        reactions.update(settings, &signals);

        for (reactions.badges[0..reactions.badge_count]) |*badge| {
            if (badge.age == 0) fired.insert(badge.kind);
        }
    }

    return fired;
}

test "an open palm swung side to side waves, and a still palm raises a hand instead" {
    var reactions: Reactions = undefined;
    var settings: Settings = .default;

    settings.enabled = true;
    reactions.reset();

    const waving = swept(&reactions, &settings, .{
        .amplitude = 60,
        .hertz = 2.5,
        .label = .open_palm,
        .seconds = 1.6,
    });

    try testing.expect(waving.contains(.wave));
    try testing.expect(!waving.contains(.raise_hand));

    reactions.reset();

    const held = swept(&reactions, &settings, .{
        .amplitude = 0,
        .hertz = 2.5,
        .label = .open_palm,
        .seconds = 1.6,
    });

    try testing.expect(held.contains(.raise_hand));
    try testing.expect(!held.contains(.wave));
}

test "a jitter, a closed fist, or a slow drift never counts as a wave" {
    var reactions: Reactions = undefined;
    var settings: Settings = .default;

    settings.enabled = true;

    const sweeps = [_]Sweep{
        .{ .amplitude = 15, .hertz = 3, .label = .open_palm, .seconds = 2 },
        .{ .amplitude = 60, .hertz = 2.5, .label = .closed_fist, .seconds = 2 },
        .{ .amplitude = 150, .hertz = 0.15, .label = .open_palm, .seconds = 2 },
    };

    for (sweeps) |sweep| {
        reactions.reset();

        const fired = swept(&reactions, &settings, sweep);

        try testing.expect(!fired.contains(.wave));
    }

    reactions.reset();

    _ = swept(&reactions, &settings, .{
        .amplitude = 60,
        .hertz = 2.5,
        .label = .open_palm,
        .seconds = 0.5,
    });

    try testing.expect(reactions.wave.turn_count > 0);

    const lost: Signals = .{ .expression = null, .gesture = null, .interval = 1.0 / 30.0 };

    reactions.update(&settings, &lost);

    try testing.expectEqual(@as(u32, 0), reactions.wave.turn_count);
}

test "raise hand stays pinned while held and drifts away after release" {
    var reactions: Reactions = undefined;
    var settings: Settings = .default;
    const palm = recognized_of(.open_palm, 0.9);
    var signals = signals_of(&palm);

    reactions.reset();
    settings.enabled = true;

    for (0..40) |step| {
        if (step == 20) signals.gesture.?.anchor = .{ 400, 180 };

        reactions.update(&settings, &signals);
    }

    try testing.expectEqual(@as(u32, 1), reactions.badge_count);
    try testing.expect(reactions.badges[0].pinned);
    try testing.expectEqual(Point{ 400, 180 }, reactions.badges[0].anchor);

    const rest = recognized_of(.none, 0.9);
    const resting = signals_of(&rest);

    for (0..2) |_| {
        reactions.update(&settings, &resting);
    }

    for (0..4) |_| {
        reactions.update(&settings, &signals);
    }

    try testing.expectEqual(@as(u32, 1), reactions.badge_count);
    try testing.expect(reactions.badges[0].pinned);

    for (0..17) |_| {
        reactions.update(&settings, &resting);
    }

    try testing.expectEqual(@as(u32, 1), reactions.badge_count);
    try testing.expect(!reactions.badges[0].pinned);

    reactions.update(&settings, &resting);

    try testing.expectEqual(@as(u32, 0), reactions.badge_count);
}

test "celebrate scatters confetti that falls under gravity and clears" {
    var reactions: Reactions = undefined;
    var twin: Reactions = undefined;
    var settings: Settings = .default;
    const victory = recognized_of(.victory, 0.9);

    reactions.reset();
    twin.reset();
    settings.enabled = true;

    for (0..4) |_| {
        reactions.update(&settings, &signals_of(&victory));
    }

    try testing.expectEqual(pieces_max, reactions.piece_count);

    twin.burst(.{ 320, 200 });

    for (twin.pieces, reactions.pieces) |expected, actual| {
        try testing.expectEqual(expected, actual);
    }

    const launched = reactions.pieces;
    const rest = recognized_of(.none, 0.9);

    for (0..4) |_| {
        reactions.update(&settings, &signals_of(&rest));
    }

    for (launched, reactions.pieces) |before, after| {
        const gained = after.velocity - before.velocity;

        try testing.expectApproxEqAbs(piece_gravity * 4 * step_seconds, gained[1], 1e-5);
        try testing.expectEqual(@as(f32, 0), gained[0]);
    }

    for (0..8) |_| {
        reactions.update(&settings, &signals_of(&rest));
    }

    try testing.expectEqual(pieces_max, reactions.piece_count);

    reactions.update(&settings, &signals_of(&rest));

    try testing.expectEqual(@as(u32, 0), reactions.piece_count);
}

test "the ninth badge replaces the oldest" {
    var reactions: Reactions = undefined;

    reactions.reset();

    for (0..badges_max) |index| {
        const offset: f32 = @floatFromInt(index);

        reactions.fire(.heart, .{ offset, 0 });
        reactions.badges[index].age = 1 - 0.1 * offset;
    }

    reactions.fire(.laugh, .{ 99, 0 });

    try testing.expectEqual(badges_max, reactions.badge_count);
    try testing.expectEqual(Kind.laugh, reactions.badges[0].kind);
    try testing.expectEqual(@as(f32, 0), reactions.badges[0].age);
    try testing.expectEqual(Kind.heart, reactions.badges[1].kind);
}

test "a badge sits above its anchor and keeps its handedness under the mirror" {
    const extent: Face.frame.Extent = .{ .height = 120, .width = 160 };
    const anchor: Point = .{ 50, 80 };
    var plain: [160 * 120 * 2]u8 = undefined;
    var reflected: [160 * 120 * 2]u8 = undefined;
    var reactions: Reactions = undefined;
    var emoji: TestSet = undefined;

    try emoji.init();
    defer emoji.deinit();

    @memset(std.mem.bytesAsSlice([4]u8, &plain), black);
    @memset(std.mem.bytesAsSlice([4]u8, &reflected), black);
    reactions.reset();

    reactions.badges[0] = .{
        .age = pop_seconds,
        .anchor = anchor,
        .kind = .thumbs_up,
        .pinned = false,
        .release = 0,
    };

    reactions.badge_count = 1;

    const straight: Overlay = .{ .crop = null, .extent = extent, .mirror = false };
    const mirror: Overlay = .{ .crop = null, .extent = extent, .mirror = true };

    reactions.draw(&.{ .overlay = &straight, .set = &emoji.set, .target = &plain });
    reactions.badges[0].anchor = .{ 160 - anchor[0], anchor[1] };
    reactions.draw(&.{ .overlay = &mirror, .set = &emoji.set, .target = &reflected });

    try testing.expectEqualSlices(u8, &plain, &reflected);

    const radius = badge_fraction * 120 * 0.5;
    const center: Point = .{ anchor[0], anchor[1] - radius };
    const changed = try changed_within(&plain, extent, center, radius + 3);

    try testing.expect(changed > 50);
}

test "a badge raised at the top corner starts whole inside the frame" {
    const extent: Face.frame.Extent = .{ .height = 120, .width = 160 };
    var target: [160 * 120 * 2]u8 = undefined;
    var reactions: Reactions = undefined;
    var emoji: TestSet = undefined;

    try emoji.init();
    defer emoji.deinit();

    @memset(std.mem.bytesAsSlice([4]u8, &target), black);
    reactions.reset();

    reactions.badges[0] = .{
        .age = pop_seconds,
        .anchor = .{ 2, 3 },
        .kind = .heart,
        .pinned = false,
        .release = 0,
    };

    reactions.badge_count = 1;

    const overlay: Overlay = .{ .crop = null, .extent = extent, .mirror = false };

    reactions.draw(&.{ .overlay = &overlay, .set = &emoji.set, .target = &target });

    const radius = badge_fraction * 120 * 0.5;
    const changed = try changed_within(&target, extent, .{ radius, radius }, radius + 3);

    try testing.expect(changed > 40);
}

test "each reaction draws its own emoji, so no two kinds look alike" {
    const extent: Face.frame.Extent = .{ .height = 120, .width = 160 };
    var frames: [kind_count][160 * 120 * 2]u8 = undefined;
    var reactions: Reactions = undefined;
    var emoji: TestSet = undefined;

    try emoji.init();
    defer emoji.deinit();

    const overlay: Overlay = .{ .crop = null, .extent = extent, .mirror = false };

    for (std.enums.values(Kind), &frames) |kind, *frame| {
        @memset(std.mem.bytesAsSlice([4]u8, frame), black);
        reactions.reset();

        reactions.badges[0] = .{
            .age = pop_seconds,
            .anchor = .{ 80, 90 },
            .kind = kind,
            .pinned = false,
            .release = 0,
        };

        reactions.badge_count = 1;
        reactions.draw(&.{ .overlay = &overlay, .set = &emoji.set, .target = frame });
    }

    for (frames[0 .. kind_count - 1], 0..) |*first, index| {
        for (frames[index + 1 ..]) |*second| {
            try testing.expect(!std.mem.eql(u8, first, second));
        }
    }
}

test "a flood launches its floats across the wave, and every one clears in time" {
    var reactions: Reactions = undefined;
    var latest: f32 = 0;

    reactions.reset();
    reactions.flood(.fire);

    try testing.expectEqual(wave_count, reactions.float_count);
    try testing.expect(reactions.visible());

    for (reactions.floats[0..reactions.float_count]) |float| {
        try testing.expectEqual(Emoji.Name.fire, float.emoji);
        try testing.expect(float.age <= 0);
        try testing.expect(float.age >= -wave_seconds);

        latest = @min(latest, float.age);
    }

    try testing.expect(latest < -wave_seconds * 0.75);

    const silent: Signals = .{ .expression = null, .gesture = null, .interval = step_seconds };
    const settings: Settings = .default;
    const steps_max: u32 = @intFromFloat(@ceil((wave_seconds + float_life_max) / step_seconds));
    var steps: u32 = 0;

    while (reactions.float_count > 0) : (steps += 1) {
        if (steps > steps_max) return error.TestUnexpectedResult;

        reactions.update(&settings, &silent);
    }

    const wave_steps: u32 = @intFromFloat(wave_seconds * (1.0 / step_seconds));

    try testing.expect(steps > wave_steps);
    try testing.expect(!reactions.visible());
}

test "every float stays in its sway band, starts below the frame, and leaves above it" {
    var reactions: Reactions = undefined;
    const extent: Face.frame.Extent = .{ .height = 720, .width = 1280 };
    const width: f32 = 1280;
    const height: f32 = 720;

    reactions.reset();

    for (0..3) |_| reactions.flood(.red_heart);

    for (reactions.floats[0..reactions.float_count]) |float| {
        var moved = float;

        moved.age = 0;

        const start = pose_of(&moved, extent).?;

        try testing.expect(start.center[1] - start.side * 0.5 >= height - 1e-3);
        try testing.expect(float.column >= float_margin);
        try testing.expect(float.column <= 1 - float_margin);

        var age: f32 = 0;
        var row_before = start.center[1];

        while (age < float.life) : (age += 0.05) {
            moved.age = age;

            const pose = pose_of(&moved, extent).?;
            const band = float.drift * height + 1e-3;

            try testing.expect(@abs(pose.center[0] - float.column * width) <= band);
            try testing.expect(pose.center[1] <= row_before);
            try testing.expect(pose.opacity >= 0);
            try testing.expect(@abs(pose.turn) <= float_tilt_max);

            row_before = pose.center[1];
        }

        moved.age = float.life - 1e-4;

        const finish = pose_of(&moved, extent).?;

        try testing.expect(finish.center[1] + float.size * height * 0.5 <= 1);
    }
}

test "floods past the limit keep the newest wave and drop the floats nearest their end" {
    var reactions: Reactions = undefined;
    const settings: Settings = .default;
    const silent: Signals = .{ .expression = null, .gesture = null, .interval = step_seconds };

    reactions.reset();

    for (0..@divExact(floats_max, wave_count)) |_| {
        reactions.flood(.thumbs_up);
        reactions.update(&settings, &silent);
    }

    try testing.expectEqual(floats_max, reactions.float_count);

    var progresses: [floats_max]f32 = undefined;

    for (&reactions.floats, &progresses) |*float, *progress| progress.* = float.progress();

    std.mem.sort(f32, &progresses, {}, std.sort.desc(f32));

    const kept_max = progresses[wave_count];

    reactions.flood(.clapping_hands);

    var newest: u32 = 0;

    for (reactions.floats[0..reactions.float_count]) |float| {
        if (float.emoji == .clapping_hands) {
            newest += 1;

            continue;
        }

        try testing.expect(float.age / float.life <= kept_max);
    }

    try testing.expectEqual(floats_max, reactions.float_count);
    try testing.expectEqual(wave_count, newest);
}

test "a float draws its emoji around its pose, and nothing before it launches" {
    const extent: Face.frame.Extent = .{ .height = 180, .width = 320 };
    var target: [320 * 180 * 2]u8 = undefined;
    var reactions: Reactions = undefined;
    var emoji: TestSet = undefined;

    try emoji.init();
    defer emoji.deinit();

    @memset(std.mem.bytesAsSlice([4]u8, &target), black);
    reactions.reset();
    reactions.flood(.party_popper);
    reactions.float_count = 1;
    reactions.floats[0].age = -0.1;
    reactions.floats[0].size = float_sizes.high;

    const overlay: Overlay = .{ .crop = null, .extent = extent, .mirror = false };
    const scene: Scene = .{ .overlay = &overlay, .set = &emoji.set, .target = &target };

    reactions.draw(&scene);

    for (std.mem.bytesAsSlice([4]u8, &target)) |pair| {
        try testing.expectEqualSlices(u8, &black, &pair);
    }

    reactions.floats[0].age = reactions.floats[0].life * 0.5;

    const pose = pose_of(&reactions.floats[0], extent).?;

    reactions.draw(&scene);

    const reach = pose.side * std.math.sqrt1_2 + 3;
    const changed = try changed_within(&target, extent, pose.center, reach);

    try testing.expect(changed > 20);
}

test "the settings ask for each signal only while a trigger reads it" {
    var settings: Settings = .default;

    try testing.expect(!settings.needs(.hand));
    try testing.expect(!settings.needs(.face));

    settings.enabled = true;

    try testing.expect(settings.needs(.hand));
    try testing.expect(!settings.needs(.face));

    settings.triggers.set(.laugh, .smile);

    try testing.expect(settings.needs(.face));

    settings.triggers = .initFill(.none);
    settings.triggers.set(.heart, .kiss);

    try testing.expect(!settings.needs(.hand));
    try testing.expect(settings.needs(.face));
}
