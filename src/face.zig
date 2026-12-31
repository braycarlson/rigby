const std = @import("std");

const engine = @import("engine.zig");

pub const AutoFrame = @import("face/auto_frame.zig");
pub const Avatar = @import("face/avatar.zig");
pub const DecoderType = @import("face/decoder.zig").DecoderType;
pub const detection = @import("face/detection.zig");
pub const frame = @import("face/frame.zig");
pub const framing = @import("face/framing.zig");
pub const geometry = @import("face/geometry.zig");
pub const landmarks = @import("face/landmarks.zig");
pub const Masks = @import("face/masks.zig");
pub const Networks = @import("face/networks.zig");
pub const SkinSmoothing = @import("face/skin_smoothing.zig");
pub const Style = @import("face/style.zig");
pub const Tracker = @import("face/tracker.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const Face = @This();

auto_frame: AutoFrame,
avatar: Avatar,
blendshapes: engine.Blendshapes.Scores,
extent: frame.Extent,
extent_max: frame.Extent,
interval: f32,
masks: Masks,
networks: Networks,
skin_map: ?SkinSmoothing.SkinMap,
skin_smoothing: SkinSmoothing,
skin_smoothing_fade: f32,
started: bool,
tracker: Tracker,
workers: *engine.Workers,
working: []u8,

pub const Error = Networks.Error;
pub const StillError = Error || error{FaceMissing};

pub const parts_max: u32 = 4;
pub const skin_smoothing_fade_seconds: f32 = 0.25;
const still_attempts: u32 = 8;

pub const Settings = struct {
    auto_frame: bool,
    auto_frame_zoom: f32,
    avatar: Avatar.Kind,
    expressions: bool,
    skin_smoothing_strength: f32,
    style: Style,

    pub fn blendshapes_needed(settings: *const Settings) bool {
        assert(settings.skin_smoothing_strength >= 0);
        assert(settings.skin_smoothing_strength <= 1);

        if (settings.avatar != .none) return true;

        return settings.expressions;
    }

    pub fn landmarks_needed(settings: *const Settings) bool {
        assert(settings.skin_smoothing_strength >= 0);
        assert(settings.skin_smoothing_strength <= 1);

        if (settings.avatar != .none) return true;
        if (settings.expressions) return true;
        if (settings.skin_smoothing_strength > 0) return true;

        return settings.style.active();
    }

    pub fn active(settings: *const Settings) bool {
        assert(settings.auto_frame_zoom >= 0);
        assert(settings.auto_frame_zoom <= 1);

        if (settings.auto_frame) return true;

        return settings.landmarks_needed();
    }

    fn valid(settings: *const Settings) bool {
        assert(@sizeOf(Settings) > 0);
        assert(std.math.isFinite(settings.auto_frame_zoom));

        const strengths = [_]f32{ settings.auto_frame_zoom, settings.skin_smoothing_strength };

        for (strengths) |strength| {
            if (strength < 0) return false;
            if (strength > 1) return false;
        }

        return true;
    }
};

pub const Options = struct {
    extent_max: frame.Extent,
    io: std.Io,
    models: Networks.Models,
};

pub const Stream = struct {
    extent: frame.Extent,
    interval: f32,
};

const Pass = struct {
    settings: *const Settings,
    source: *const frame.Frame,
    target: []u8,
};

const Fade = struct {
    fade: f32,
    found: bool,
    on: bool,
    step: f32,
};

pub const settings_default: Settings = .{
    .auto_frame = false,
    .auto_frame_zoom = 0.5,
    .avatar = .none,
    .expressions = false,
    .skin_smoothing_strength = 0,
    .style = .none,
};

comptime {
    assert(settings_default.valid());
    assert(!settings_default.active());
}

pub fn init(face: *Face, allocator: Allocator, options: Options) Error!void {
    assert(options.extent_max.width % 2 == 0);
    assert(options.extent_max.height > 0);

    const parts = parts_of();

    try face.networks.init(allocator, &.{
        .io = options.io,
        .models = options.models,
        .parts = parts,
    });

    errdefer face.networks.deinit(allocator);

    face.workers = face.networks.host.workers.?;

    try face.auto_frame.init(allocator, .{ .extent_max = options.extent_max, .parts = parts });
    errdefer face.auto_frame.deinit(allocator);

    try face.skin_smoothing.init(allocator, options.extent_max);
    errdefer face.skin_smoothing.deinit(allocator);

    face.working = try allocator.alloc(u8, options.extent_max.bytes());
    face.blendshapes = .{ .values = @splat(0) };
    face.tracker.workers = face.workers;
    face.extent = options.extent_max;
    face.extent_max = options.extent_max;
    face.interval = 1.0 / 30.0;
    face.skin_map = null;
    face.skin_smoothing_fade = 0;
    face.started = false;

    assert(face.working.len == options.extent_max.bytes());
}

pub fn deinit(face: *Face, allocator: Allocator) void {
    assert(face.working.len == face.extent_max.bytes());
    assert(face.extent_max.width > 0);

    allocator.free(face.working);
    face.skin_smoothing.deinit(allocator);
    face.auto_frame.deinit(allocator);
    face.networks.deinit(allocator);
}

pub fn parts_of() u32 {
    assert(parts_max >= 2);
    assert(parts_max <= engine.Workers.parts_max);

    const count = std.Thread.getCpuCount() catch |err| switch (err) {
        error.PermissionDenied, error.SystemResources, error.Unexpected, error.Unsupported => 2,
    };

    const result: u32 = @intCast(std.math.clamp(count, 2, parts_max));

    assert(result >= 2);

    return result;
}

pub fn start(face: *Face, stream: Stream) void {
    assert(stream.extent.width <= face.extent_max.width);
    assert(stream.extent.height <= face.extent_max.height);
    assert(stream.interval > 0);
    assert(stream.interval < 1);

    face.extent = stream.extent;
    face.interval = stream.interval;
    face.skin_smoothing_fade = 0;
    face.started = true;
    face.tracker.reset(stream.interval);
    face.auto_frame.reset(.{ .extent = stream.extent, .interval = stream.interval });
    face.avatar.reset();
}

pub fn process(face: *Face, input: []const u8, output: []u8, settings: *const Settings) Error!void {
    assert(face.started);
    assert(input.len == face.extent.bytes());
    assert(output.len == input.len);
    assert(settings.valid());

    if (!settings.active()) {
        @memcpy(output, input);
        face.start(.{ .extent = face.extent, .interval = face.interval });

        return;
    }

    const source: frame.Frame = .{ .bytes = input, .extent = face.extent };
    const needs: Tracker.Needs = .{ .landmarks = settings.landmarks_needed() };

    try face.tracker.update(&face.networks, &source, needs);

    if (face.tracker.landmarks_found) {
        if (settings.blendshapes_needed()) {
            const points = &face.tracker.smoothed.points;

            face.blendshapes = try face.networks.blendshape_scores(points);
        }
    }

    const target = if (settings.auto_frame) face.working[0..input.len] else output;

    @memcpy(target, input);

    face.skin_smoothing_fade = fade_next(.{
        .fade = face.skin_smoothing_fade,
        .found = face.tracker.landmarks_found,
        .on = settings.skin_smoothing_strength > 0 and settings.avatar == .none,
        .step = face.interval / skin_smoothing_fade_seconds,
    });

    if (face.tracker.landmarks_found) {
        face.local_apply(&source, target, settings);
    } else if (face.skin_smoothing_fade > 0) {
        const pass: Pass = .{ .settings = settings, .source = &source, .target = target };

        face.skin_smoothing_apply(&pass);
    } else {
        assert(face.skin_smoothing_fade == 0);
    }

    if (settings.auto_frame) {
        const box: ?geometry.Box = if (face.tracker.found) face.tracker.box else null;
        const working: frame.Frame = .{ .bytes = target, .extent = face.extent };

        face.auto_frame.update(.{ .face = box, .zoom = settings.auto_frame_zoom });
        face.auto_frame.render(&working, output, face.workers);
    } else {
        face.auto_frame.reset(.{ .extent = face.extent, .interval = face.interval });
    }
}

pub fn track(face: *Face, input: []const u8) Error!void {
    assert(face.started);
    assert(input.len == face.extent.bytes());

    const source: frame.Frame = .{ .bytes = input, .extent = face.extent };

    try face.tracker.update(&face.networks, &source, .{ .landmarks = false });
}

pub fn still_landmarks(face: *Face, still: *const frame.Frame) StillError!landmarks.Landmarks {
    assert(still.bytes.len == still.extent.bytes());
    assert(face.interval > 0);

    var tracker: Tracker = undefined;

    tracker.workers = face.workers;
    tracker.reset(face.interval);

    for (0..still_attempts) |_| {
        try tracker.update(&face.networks, still, .{ .landmarks = true });

        if (tracker.landmarks_found) return tracker.smoothed;
    }

    return error.FaceMissing;
}

fn local_apply(
    face: *Face,
    source: *const frame.Frame,
    target: []u8,
    settings: *const Settings,
) void {
    assert(face.tracker.landmarks_found);
    assert(target.len == source.bytes.len);

    if (settings.avatar != .none) return;

    if (settings.skin_smoothing_strength > 0) {
        face.skin_smoothing_apply(&.{ .settings = settings, .source = source, .target = target });
    }

    settings.style.lips_apply(&face.tracker.smoothed, target, face.extent);
}

fn skin_smoothing_apply(face: *Face, pass: *const Pass) void {
    assert(pass.settings.skin_smoothing_strength > 0);
    assert(face.skin_smoothing_fade > 0);

    const marks = &face.tracker.smoothed;

    face.masks.build(marks, pass.source);

    face.skin_smoothing.apply(&.{
        .extent = face.extent,
        .marks = marks,
        .masks = &face.masks,
        .skin = if (face.skin_map) |*map| map else null,
        .strength = pass.settings.skin_smoothing_strength * face.skin_smoothing_fade,
        .target = pass.target,
        .workers = face.workers,
    });
}

fn fade_next(fade: Fade) f32 {
    assert(fade.fade >= 0);
    assert(fade.fade <= 1);
    assert(fade.step > 0);

    if (!fade.on) return 0;

    const rising = @min(fade.fade + fade.step, 1);
    const falling = @max(fade.fade - fade.step, 0);
    const result = if (fade.found) rising else falling;

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

test "skin smoothing fades in over the fade time, out after a loss, and off at once" {
    const step: f32 = 1.0 / 30.0 / skin_smoothing_fade_seconds;
    var fade: f32 = 0;
    var frames: u32 = 0;

    while (fade < 1) : (frames += 1) {
        fade = fade_next(.{ .fade = fade, .found = true, .on = true, .step = step });
    }

    try std.testing.expectEqual(@as(u32, @intFromFloat(@ceil(1 / step))), frames);

    fade = fade_next(.{ .fade = fade, .found = false, .on = true, .step = step });

    try std.testing.expectApproxEqAbs(1 - step, fade, 1e-6);
    const off = fade_next(.{ .fade = fade, .found = true, .on = false, .step = step });

    try std.testing.expectEqual(@as(f32, 0), off);
}

test "a bundle whose members are empty is refused by their digests" {
    const allocator = std.testing.allocator;
    const face = try allocator.create(Face);
    defer allocator.destroy(face);

    const result = face.init(allocator, .{
        .extent_max = .{ .height = 720, .width = 1280 },
        .io = std.testing.io,
        .models = .{ .blendshapes = "", .detector = "", .mesh = "" },
    });

    try std.testing.expectError(error.ModelUnknown, result);
}
