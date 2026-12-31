const std = @import("std");

const bounded = @import("bounded");

const Emoji = @import("emoji.zig");
const engine = @import("engine.zig");
const Exposure = @import("exposure.zig");
const Face = @import("face.zig");
const FaceSession = @import("effects/face_session.zig");
const GPUProcess = @import("gpu_process.zig");
const framing = @import("face.zig").framing;
const Grade = @import("grade.zig");
const Hand = @import("hand.zig");
const model_module = @import("model.zig");
const Overlay = @import("overlay.zig");
const picture = @import("picture.zig");
const platform = @import("platform.zig");
const Reactions = @import("reactions.zig");
const Session = @import("effects/session.zig");
const Subject = @import("subject.zig");

const Allocator = std.mem.Allocator;
const Mode = platform.interface.Mode;
const Model = model_module.Model;
const assert = std.debug.assert;
const log = std.log.scoped(.effects);

const Effects = @This();

allocator: Allocator,
avatar_loaded: Path,
avatar_sprites: ?Face.Avatar.Sprites,
avatar_status: std.atomic.Value(u8),
crop_last: ?Face.AutoFrame.Crop,
depth_path: []const u8,
emoji: Emoji.Set,
emoji_memory: []align(page_bytes) u8,
emoji_ready: Emoji.Names,
exposure: Exposure,
face: FaceSession,
face_open: bool,
face_path: []const u8,
gestures: Hand.Gesture.Centroids,
gpu: bool,
gpu_busy: std.atomic.Value(u64),
gpu_child: std.atomic.Value(i32),
gpu_lost: bool,
hair_and_clothes_path: []const u8,
hand: *Hand,
hand_open: bool,
hand_path: []const u8,
image_loaded: Path,
image_status: std.atomic.Value(u8),
installed: Model.Set,
io: std.Io,
mode: Mode,
model_path: []const u8,
opened: bool,
pending: Pending,
portrait_capture: bool,
portrait_crop: []f32,
portrait_loaded: Path,
portrait_paste: [6]f32,
portrait_path: []const u8,
portrait_status: std.atomic.Value(u8),
program: []const u8,
reactions: Reactions,
reacts: Emoji.Names,
reacts_at: std.Io.Timestamp,
recording_open: bool,
reserve: picture.Reserve,
reserve_memory: []align(page_bytes) u8,
result: Result,
session: Session,
session_open: bool,
settings: Settings,
sprite_memory: []align(page_bytes) u8,

pub const Error = error{
    EmojiMalformed,
    EngineFailed,
    ReserveUnavailable,
};

pub const Background = enum {
    blur,
    color,
    image,
    none,
};

pub const Settings = struct {
    avatar_image: Path,
    avatar_photo: Path,
    background: Background,
    blur_strength: f32,
    clothes: ?[3]f32,
    color: [3]f32,
    depth: bool,
    face: Face.Settings,
    hair: ?[3]f32,
    image: Path,
    letterbox: bool,
    look: Grade.Look,
    mirror: bool,
    reactions: Reactions.Settings,
    subject_only: bool,
};

pub const ImageStatus = enum(u8) {
    absent = 0,
    failed = 1,
    loaded = 2,
    face_missing = 3,
};

pub const Path = bounded.BufferType(path_bytes_max);

const Result = union(enum) {
    none,
    ready: Ready,
    session: Submission,
};

const Ready = struct {
    bytes: []const u8,
    output: []u8,
};

const Band = struct {
    count: u32,
    first: u32,
};

const Submission = struct {
    gain: f32,
    output: []u8,
};

const Pending = struct {
    changed: std.atomic.Value(bool),
    gestures: Hand.Gesture.Centroids,
    installed: Model.Set,
    mutex: std.Io.Mutex,
    reacts: Emoji.Names,
    reacts_at: std.Io.Timestamp,
    recording: ?Hand.Gesture.Recording,
    settings: Settings,
};

pub const Options = struct {
    allocator: Allocator,
    depth_path: []const u8,
    face_path: []const u8,
    gestures: *const Hand.Gesture.Centroids,
    gpu: bool,
    hair_and_clothes_path: []const u8,
    hand_path: []const u8,
    installed: Model.Set,
    io: std.Io,
    model_path: []const u8,
    portrait_path: []const u8,
    program: []const u8,
    settings: Settings,
};

const PhotoSearch = struct {
    marks: Face.landmarks.Landmarks,
    window: picture.Window,
};

const PhotoFraming = struct {
    crop: framing.Affine,
    marks: Face.landmarks.Landmarks,
    window: picture.Window,
};

const PhotoRegion = struct {
    crop: framing.Affine,
    height: u32,
    width: u32,
    window: picture.Window,
};

const Flip = struct {
    height: u32,
    source: []const u8,
    target: []u8,
    width: u32,
};

pub const settings_default: Settings = .{
    .avatar_image = .empty,
    .avatar_photo = .empty,
    .background = .blur,
    .blur_strength = 0.6,
    .clothes = null,
    .color = .{ 0.11, 0.12, 0.13 },
    .depth = false,
    .face = Face.settings_default,
    .hair = null,
    .image = .empty,
    .letterbox = false,
    .look = .none,
    .mirror = false,
    .reactions = .default,
    .subject_only = false,
};

pub const internal_width: u32 = 480;
pub const internal_width_gpu: u32 = 768;
pub const model_bytes_max: u32 = engine.onnx.model_bytes_max;
pub const page_bytes = std.heap.page_size_min;
pub const parts_max: u32 = 8;
pub const path_bytes_max: u32 = 1024;
pub const sprite_suffixes = [_][]const u8{ "", "-talking", "-blink", "-talking-blink" };
const portrait_crop_count: u32 = 3 * framing.source_side * framing.source_side;
const portrait_region_margin: f32 = 2;
const portrait_region_side_max: u32 = 2 * framing.crop_side;
const alpha_high: f32 = 0.95;
const crop_jump: f32 = 0.05;
const alpha_low: f32 = 0.05;
const black = [4]u8{ 16, 128, 16, 128 };
const blur_radius_max: u32 = 16;
const emoji_memory_bytes: u64 = Emoji.set_bytes + Emoji.pixels_bytes + Emoji.scratch_bytes;
const letterbox_ratio: f32 = 2.39;
const reacts_fresh_nanoseconds: i96 = 1500 * std.time.ns_per_ms;
const sprite_memory_bytes: u64 = @as(u64, picture.sprite_bytes_max) * sprite_suffixes.len;
const sprite_suffix_bytes_max: u32 = "-talking-blink".len;

comptime {
    assert(alpha_low < alpha_high);
    assert(internal_width % 2 == 0);
    assert(internal_width_gpu >= internal_width);
    assert(picture.sprite_bytes_max % page_bytes == 0);

    for (sprite_suffixes) |suffix| assert(suffix.len <= sprite_suffix_bytes_max);
}

pub fn init(effects: *Effects, options: *const Options) Error!void {
    assert(options.settings.blur_strength >= 0);
    assert(options.settings.blur_strength <= 1);

    assert(!options.installed.contains(.background) or options.model_path.len > 0);
    assert(!options.installed.contains(.face) or options.face_path.len > 0);
    assert(!options.installed.contains(.gestures) or options.hand_path.len > 0);

    const alignment: std.mem.Alignment = .fromByteUnits(page_bytes);
    const length: usize = @intCast(picture.reserve_bytes);

    const memory = options.allocator.rawAlloc(length, alignment, @returnAddress()) orelse {
        return error.ReserveUnavailable;
    };

    effects.reserve_memory = @alignCast(memory[0..length]);
    errdefer options.allocator.rawFree(effects.reserve_memory, alignment, @returnAddress());

    const sprite_length: usize = @intCast(sprite_memory_bytes);

    const sprites = options.allocator.rawAlloc(sprite_length, alignment, @returnAddress()) orelse {
        return error.ReserveUnavailable;
    };

    effects.sprite_memory = @alignCast(sprites[0..sprite_length]);
    errdefer options.allocator.rawFree(effects.sprite_memory, alignment, @returnAddress());

    effects.hand = options.allocator.create(Hand) catch return error.ReserveUnavailable;
    errdefer options.allocator.destroy(effects.hand);

    effects.portrait_crop = options.allocator.alloc(f32, portrait_crop_count) catch {
        return error.ReserveUnavailable;
    };

    errdefer options.allocator.free(effects.portrait_crop);

    const emoji_length: usize = @intCast(emoji_memory_bytes);

    const emoji = options.allocator.rawAlloc(emoji_length, alignment, @returnAddress()) orelse {
        return error.ReserveUnavailable;
    };

    effects.emoji_memory = @alignCast(emoji[0..emoji_length]);
    errdefer options.allocator.rawFree(effects.emoji_memory, alignment, @returnAddress());

    effects.emoji_ready = .empty;
    effects.reserve = picture.reserve_carve(effects.reserve_memory);

    for (std.enums.values(Reactions.Kind)) |kind| {
        try effects.emoji_prepare(Reactions.emoji_of(kind));
    }

    effects.state_reset(options);

    assert(effects.reserve.file.len == picture.file_bytes_max);
}

fn emoji_prepare(effects: *Effects, name: Emoji.Name) Error!void {
    assert(effects.emoji_memory.len == emoji_memory_bytes);
    assert(@backingInt(name) < Emoji.name_count);

    if (effects.emoji_ready.contains(name)) return;

    const memory = effects.emoji_memory;
    const offset = @as(usize, @backingInt(name)) * Emoji.storage_bytes;

    const buffers: Emoji.Buffers = .{
        .pixels = memory[Emoji.set_bytes..][0..Emoji.pixels_bytes],
        .scratch = memory[Emoji.set_bytes + Emoji.pixels_bytes ..][0..Emoji.scratch_bytes],
        .storage = memory[offset..][0..Emoji.storage_bytes],
    };

    effects.emoji.getPtr(name).decode(name, &buffers) catch |err| {
        log.err("the {t} emoji did not decode: {t}", .{ name, err });

        return error.EmojiMalformed;
    };

    effects.emoji_ready.insert(name);
}

fn state_reset(effects: *Effects, options: *const Options) void {
    assert(options.settings.blur_strength <= 1);
    assert(effects.reserve_memory.len == picture.reserve_bytes);

    effects.result = .none;
    effects.allocator = options.allocator;
    effects.avatar_loaded = .empty;
    effects.avatar_sprites = null;
    effects.avatar_status = .init(@backingInt(ImageStatus.absent));
    effects.crop_last = null;
    effects.depth_path = options.depth_path;
    effects.exposure = .initial;
    effects.face = undefined;
    effects.face_open = false;
    effects.face_path = options.face_path;
    effects.gestures = options.gestures.*;
    effects.gpu = options.gpu;
    effects.gpu_busy = .init(0);
    effects.gpu_child = .init(0);
    effects.gpu_lost = false;
    effects.hair_and_clothes_path = options.hair_and_clothes_path;
    effects.hand_open = false;
    effects.hand_path = options.hand_path;
    effects.image_loaded = .empty;
    effects.image_status = .init(@backingInt(ImageStatus.absent));
    effects.installed = options.installed;
    effects.io = options.io;
    effects.mode = undefined;
    effects.model_path = options.model_path;
    effects.opened = false;
    effects.portrait_capture = false;
    effects.portrait_loaded = .empty;
    effects.portrait_paste = .{ 1, 0, 0, 0, 1, 0 };
    effects.portrait_path = options.portrait_path;
    effects.portrait_status = .init(@backingInt(ImageStatus.absent));

    effects.pending = pending_of(options);
    effects.program = options.program;
    effects.reactions.reset();
    effects.reacts = .empty;
    effects.reacts_at = .zero;
    effects.recording_open = false;
    effects.session = undefined;
    effects.session_open = false;
    effects.settings = options.settings;
    effects.settings_gate();
}

fn pending_of(options: *const Options) Pending {
    assert(options.settings.blur_strength >= 0);
    assert(options.settings.blur_strength <= 1);

    for (options.gestures) |*slot| {
        if (slot.*) |*centroid| assert(Hand.Gesture.centroid_valid(centroid));
    }

    return .{
        .changed = std.atomic.Value(bool).init(false),
        .gestures = options.gestures.*,
        .installed = options.installed,
        .mutex = .init,
        .reacts = .empty,
        .reacts_at = .zero,
        .recording = null,
        .settings = options.settings,
    };
}

pub fn deinit(effects: *Effects) void {
    assert(!effects.opened);
    assert(!effects.session_open);
    assert(!effects.face_open);
    assert(!effects.hand_open);
    assert(effects.reserve_memory.len == picture.reserve_bytes);

    const alignment: std.mem.Alignment = .fromByteUnits(page_bytes);

    effects.allocator.free(effects.portrait_crop);
    effects.allocator.destroy(effects.hand);
    effects.allocator.rawFree(effects.emoji_memory, alignment, @returnAddress());
    effects.allocator.rawFree(effects.sprite_memory, alignment, @returnAddress());
    effects.allocator.rawFree(effects.reserve_memory, alignment, @returnAddress());
}

pub fn active(effects: *const Effects) bool {
    assert(effects.settings.blur_strength <= 1);
    assert(effects.settings.image.count() <= path_bytes_max);

    if (effects.settings.mirror) return true;
    if (effects.picture_wanted()) return true;
    if (effects.face_wanted()) return true;
    if (effects.hand_wanted()) return true;
    if (effects.reacts.count() > 0) return true;
    if (effects.reactions.visible()) return true;

    return effects.matting_wanted();
}

fn picture_wanted(effects: *const Effects) bool {
    assert(@backingInt(effects.settings.look) < Grade.look_count);
    assert(effects.settings.blur_strength <= 1);

    if (effects.settings.letterbox) return true;

    return effects.settings.look != .none;
}

fn face_ready(effects: *const Effects) bool {
    assert(effects.face_path.len <= std.Io.Dir.max_path_bytes);

    const result = effects.installed.contains(.face);

    if (result) assert(effects.face_path.len > 0);

    return result;
}

fn face_wanted(effects: *const Effects) bool {
    assert(effects.settings.blur_strength <= 1);
    assert(effects.face_path.len <= std.Io.Dir.max_path_bytes);

    if (!effects.face_ready()) return false;
    if (effects.settings.face.active()) return true;

    return effects.subject_wanted();
}

fn subject_wanted(effects: *const Effects) bool {
    assert(effects.settings.blur_strength <= 1);
    assert(effects.model_path.len <= std.math.maxInt(u32));

    if (!effects.settings.subject_only) return false;

    return effects.matting_wanted();
}

fn face_update(effects: *Effects) void {
    assert(effects.opened);
    assert(effects.settings.blur_strength <= 1);

    if (effects.face_wanted()) {
        if (!effects.face_open) effects.face_start();

        return;
    }

    if (!effects.face_open) return;
    if (effects.face_ready()) return;

    effects.face.deinit();
    effects.face_open = false;
}

fn face_start(effects: *Effects) void {
    assert(effects.opened);
    assert(!effects.face_open);
    assert(effects.face_ready());

    effects.face.setup(&.{
        .allocator = effects.allocator,
        .io = effects.io,
        .path = effects.face_path,
        .stream = stream_of(&effects.mode),
    }) catch |err| {
        return log.err("the face effects are off for this session: {t}", .{err});
    };

    effects.face_open = true;
}

fn face_process(effects: *Effects, input: []const u8) []const u8 {
    assert(effects.opened);
    assert(input.len == @as(u64, effects.mode.width) * effects.mode.height * 2);

    if (!effects.face_open) return input;

    const session = &effects.face;

    if (!effects.settings.face.active()) {
        if (session.running) session.face.start(stream_of(&effects.mode));

        session.running = false;

        if (effects.subject_wanted()) effects.face_track(input);

        return input;
    }

    const output = effects.face_target(@intCast(input.len));

    session.running = true;

    session.face.process(input, output, &effects.settings.face) catch |err| {
        log.err("the face effects stop for this session after a failed frame: {t}", .{err});
        session.deinit();
        effects.face_open = false;

        return input;
    };

    return output;
}

fn face_track(effects: *Effects, input: []const u8) void {
    assert(effects.face_open);
    assert(!effects.face.running);
    assert(input.len == @as(u64, effects.mode.width) * effects.mode.height * 2);

    effects.face.face.track(input) catch |err| {
        log.err("Only me stops following the face for this session after a failed frame: {t}", .{
            err,
        });

        effects.face.deinit();
        effects.face_open = false;
    };
}

fn hand_ready(effects: *const Effects) bool {
    assert(effects.hand_path.len <= std.Io.Dir.max_path_bytes);

    const result = effects.installed.contains(.gestures);

    if (result) assert(effects.hand_path.len > 0);

    return result;
}

fn hand_wanted(effects: *const Effects) bool {
    assert(effects.hand_path.len <= std.Io.Dir.max_path_bytes);
    assert(effects.settings.blur_strength <= 1);

    if (!effects.hand_ready()) return false;
    if (effects.recording_open) return true;

    return effects.settings.reactions.needs(.hand);
}

fn hand_update(effects: *Effects) void {
    assert(effects.opened);
    assert(effects.hand_path.len <= std.Io.Dir.max_path_bytes);

    if (effects.hand_wanted()) {
        if (!effects.hand_open) effects.hand_start();

        return;
    }

    if (!effects.hand_open) return;
    if (effects.hand_ready()) return effects.hand.start(stream_of(&effects.mode));

    effects.hand_stop();
}

fn hand_start(effects: *Effects) void {
    assert(effects.opened);
    assert(!effects.hand_open);
    assert(effects.hand_ready());

    effects.hand.setup(&.{
        .allocator = effects.allocator,
        .io = effects.io,
        .path = effects.hand_path,
        .stream = stream_of(&effects.mode),
    }) catch |err| {
        return log.err("the gestures are off for this session: {t}", .{err});
    };

    effects.hand_open = true;

    log.info("the gestures run on the CPU", .{});
}

fn hand_stop(effects: *Effects) void {
    if (!effects.hand_open) return;

    assert(effects.hand.started);
    assert(effects.hand.extent.width > 0);

    effects.hand.deinit(effects.allocator);
    effects.hand_open = false;
}

fn hand_process(effects: *Effects, input: []const u8) void {
    assert(effects.opened);
    assert(input.len == @as(u64, effects.mode.width) * effects.mode.height * 2);

    if (!effects.hand_open) return;
    if (!effects.hand_wanted()) return;

    const hand = effects.hand;

    hand.process(input, &effects.gestures) catch |err| {
        log.err("the gestures stop for this session after a failed frame: {t}", .{err});

        return effects.hand_stop();
    };

    if (effects.recording_open) effects.recording_feed(hand);
}

fn recording_feed(effects: *Effects, hand: *const Hand) void {
    effects.pending.mutex.lockUncancelable(effects.io);
    defer effects.pending.mutex.unlock(effects.io);

    assert(effects.recording_open);
    assert(hand.started);

    const recording = if (effects.pending.recording) |*recording| recording else return;

    switch (recording.state()) {
        .waiting, .recording => {},
        .done, .failed => return,
    }

    if (hand.tracker.found) {
        if (hand.tracker.fresh) recording.add(&hand.gesture.embedding);
    }

    recording.advance(hand.tracker.interval);
}

fn reactions_update(effects: *Effects) void {
    assert(effects.opened);
    assert(effects.reactions.badge_count <= effects.reactions.badges.len);

    var signals: Reactions.Signals = .{
        .expression = null,
        .gesture = null,
        .interval = stream_of(&effects.mode).interval,
    };

    if (effects.face_open) {
        const face = effects.face.face;

        if (effects.settings.face.expressions) {
            if (face.tracker.landmarks_found) {
                signals.expression = .{
                    .anchor = top_of(face.tracker.box),
                    .scores = &face.blendshapes,
                };
            }
        }
    }

    if (effects.hand_open) {
        if (effects.hand_wanted()) {
            const hand = effects.hand;

            if (hand.tracker.found) {
                signals.gesture = .{
                    .anchor = hand.anchor(),
                    .recognized = &hand.gesture,
                    .size = hand.size(),
                };
            }
        }
    }

    effects.reactions.update(&effects.settings.reactions, &signals);
}

fn top_of(box: Face.geometry.Box) Face.geometry.Point {
    assert(box.high[0] >= box.low[0]);
    assert(box.high[1] >= box.low[1]);

    return .{ (box.low[0] + box.high[0]) * 0.5, box.low[1] };
}

fn stream_of(mode: *const Mode) Face.Stream {
    assert(mode.interval.denominator > 0);
    assert(mode.interval.numerator > 0);

    const numerator: f32 = @floatFromInt(mode.interval.numerator);
    const denominator: f32 = @floatFromInt(mode.interval.denominator);
    const interval = std.math.clamp(numerator / denominator, 1.0 / 240.0, 0.5);

    return .{ .extent = .{ .height = mode.height, .width = mode.width }, .interval = interval };
}

fn matting_wanted(effects: *const Effects) bool {
    assert(effects.settings.blur_strength <= 1);
    assert(effects.model_path.len <= std.math.maxInt(u32));

    if (!effects.installed.contains(.background)) return false;

    assert(effects.model_path.len > 0);

    if (effects.settings.background != .none) return true;

    if (recolor_wanted(&effects.settings)) {
        assert(effects.segmenter_ready());

        return true;
    }

    return effects.avatar_wanted();
}

fn avatar_wanted(effects: *const Effects) bool {
    assert(effects.settings.blur_strength <= 1);
    assert(effects.face_path.len <= std.Io.Dir.max_path_bytes);

    if (effects.settings.face.avatar == .none) return false;

    assert(effects.installed.contains(.background));

    return effects.face_ready();
}

fn settings_gate(effects: *Effects) void {
    assert(effects.settings.blur_strength <= 1);
    assert(effects.model_path.len <= std.math.maxInt(u32));

    if (!effects.depth_ready()) effects.settings.depth = false;

    if (!effects.segmenter_ready()) {
        effects.settings.clothes = null;
        effects.settings.hair = null;
    }

    if (effects.settings.background == .none) effects.settings.subject_only = false;

    if (effects.settings.face.avatar == .portrait) {
        if (!effects.portrait_ready()) effects.settings.face.avatar = .none;
    }

    if (effects.settings.face.avatar == .portrait) effects.settings.face.auto_frame = false;
    if (!effects.face_ready()) effects.settings.face.avatar = .none;
    if (effects.installed.contains(.background)) return;

    effects.settings.face.avatar = .none;
}

fn portrait_ready(effects: *const Effects) bool {
    assert(effects.portrait_path.len <= std.Io.Dir.max_path_bytes);
    assert(effects.model_path.len <= std.Io.Dir.max_path_bytes);

    if (!effects.gpu) return false;
    if (!effects.installed.contains(.portrait)) return false;
    if (!effects.installed.contains(.face)) return false;

    assert(effects.portrait_path.len > 0);

    return effects.installed.contains(.background);
}

fn portrait_wanted(effects: *const Effects) bool {
    assert(effects.portrait_path.len <= std.Io.Dir.max_path_bytes);
    assert(effects.settings.blur_strength <= 1);

    if (effects.settings.face.avatar != .portrait) return false;

    return effects.portrait_ready();
}

fn portrait_active(effects: *const Effects) bool {
    assert(effects.portrait_loaded.count() <= path_bytes_max);
    assert(effects.settings.blur_strength <= 1);

    if (!effects.portrait_wanted()) return false;
    if (!effects.session_open) return false;
    if (!effects.session.portrait) return false;

    return effects.portrait_status_get() == .loaded;
}

fn portrait_engine(effects: *const Effects) ?[6]f32 {
    assert(effects.portrait_loaded.count() <= path_bytes_max);
    assert(std.math.isFinite(effects.portrait_paste[0]));

    if (!effects.portrait_active()) return null;

    return effects.portrait_paste;
}

pub fn portrait_status_get(effects: *const Effects) ImageStatus {
    const value = effects.portrait_status.load(.acquire);

    assert(value <= @backingInt(ImageStatus.face_missing));

    return @fromBackingInt(value);
}

fn depth_ready(effects: *const Effects) bool {
    assert(effects.depth_path.len <= std.Io.Dir.max_path_bytes);
    assert(effects.model_path.len <= std.Io.Dir.max_path_bytes);

    if (!effects.gpu) return false;
    if (!effects.installed.contains(.depth)) return false;

    assert(effects.depth_path.len > 0);

    return effects.installed.contains(.background);
}

fn segmenter_ready(effects: *const Effects) bool {
    assert(effects.hair_and_clothes_path.len <= std.Io.Dir.max_path_bytes);
    assert(effects.model_path.len <= std.Io.Dir.max_path_bytes);

    if (!effects.gpu) return false;
    if (!effects.installed.contains(.hair_and_clothes)) return false;

    assert(effects.hair_and_clothes_path.len > 0);

    return effects.installed.contains(.background);
}

pub fn configure(effects: *Effects, settings: *const Settings) void {
    effects.pending.mutex.lockUncancelable(effects.io);
    defer effects.pending.mutex.unlock(effects.io);

    assert(settings.blur_strength >= 0);
    assert(settings.blur_strength <= 1);

    effects.pending.settings = settings.*;
    effects.pending.changed.store(true, .release);
}

pub fn installed_set(effects: *Effects, installed: Model.Set) void {
    effects.pending.mutex.lockUncancelable(effects.io);
    defer effects.pending.mutex.unlock(effects.io);

    assert(!installed.contains(.background) or effects.model_path.len > 0);
    assert(!installed.contains(.face) or effects.face_path.len > 0);
    assert(!installed.contains(.gestures) or effects.hand_path.len > 0);

    effects.pending.installed = installed;
    effects.pending.changed.store(true, .release);
}

pub fn gestures_set(effects: *Effects, gestures: *const Hand.Gesture.Centroids) void {
    effects.pending.mutex.lockUncancelable(effects.io);
    defer effects.pending.mutex.unlock(effects.io);

    for (gestures) |*slot| {
        if (slot.*) |*centroid| assert(Hand.Gesture.centroid_valid(centroid));
    }

    effects.pending.gestures = gestures.*;
    effects.pending.changed.store(true, .release);
}

pub fn react(effects: *Effects, name: Emoji.Name) void {
    effects.pending.mutex.lockUncancelable(effects.io);
    defer effects.pending.mutex.unlock(effects.io);

    assert(effects.emoji_memory.len == emoji_memory_bytes);
    assert(@backingInt(name) < Emoji.name_count);

    effects.pending.reacts.insert(name);
    effects.pending.reacts_at = std.Io.Clock.awake.now(effects.io);
    effects.pending.changed.store(true, .release);
}

pub fn recording_start(effects: *Effects, slot: u32) void {
    effects.pending.mutex.lockUncancelable(effects.io);
    defer effects.pending.mutex.unlock(effects.io);

    assert(slot < Hand.Gesture.slot_count);
    assert(effects.hand_path.len <= std.Io.Dir.max_path_bytes);

    effects.pending.recording = .start(slot);
    effects.pending.changed.store(true, .release);
}

pub fn recording_stop(effects: *Effects) void {
    effects.pending.mutex.lockUncancelable(effects.io);
    defer effects.pending.mutex.unlock(effects.io);

    assert(effects.hand_path.len <= std.Io.Dir.max_path_bytes);

    effects.pending.recording = null;
    effects.pending.changed.store(true, .release);
}

pub fn recording_get(effects: *Effects) ?Hand.Gesture.Recording {
    effects.pending.mutex.lockUncancelable(effects.io);
    defer effects.pending.mutex.unlock(effects.io);

    assert(effects.hand_path.len <= std.Io.Dir.max_path_bytes);

    const result = effects.pending.recording;

    if (result) |*recording| assert(recording.slot < Hand.Gesture.slot_count);

    return result;
}

pub fn update(effects: *Effects) void {
    assert(effects.settings.blur_strength <= 1);

    if (!effects.pending.changed.swap(false, .acq_rel)) return;

    const mirror_before = effects.settings.mirror;
    const matted_before = background_engine(&effects.settings) != .none;

    effects.pending_take();
    effects.settings_gate();

    if (!effects.opened) return;

    effects.reacts_apply();
    effects.avatar_refresh();
    effects.face_update();
    effects.hand_update();

    const wanted = effects.matting_wanted();

    if (wanted) {
        if (effects.session_open) effects.session_models_refresh();
    }

    if (wanted == effects.session_open) {
        if (!wanted) return;

        effects.session_configure();

        const matted = background_engine(&effects.settings) != .none;
        const stale = effects.settings.mirror != mirror_before or (matted and !matted_before);

        if (stale) effects.session_reset();

        return;
    }

    if (wanted) {
        effects.session_start() catch |err| {
            log.warn("the background effects stay off until the settings change: {t}", .{err});
        };
    } else {
        effects.session.deinit();
        effects.session_open = false;
        effects.gpu_publish();
    }

    assert(effects.opened);
}

fn pending_take(effects: *Effects) void {
    effects.pending.mutex.lockUncancelable(effects.io);
    defer effects.pending.mutex.unlock(effects.io);

    assert(effects.pending.settings.blur_strength >= 0);
    assert(effects.pending.settings.blur_strength <= 1);

    effects.gestures = effects.pending.gestures;
    effects.installed = effects.pending.installed;
    effects.recording_open = effects.pending.recording != null;
    effects.settings = effects.pending.settings;
    effects.reacts_take();
}

fn reacts_take(effects: *Effects) void {
    assert(effects.reacts.count() <= Emoji.name_count);
    assert(effects.pending.reacts.count() <= Emoji.name_count);

    if (effects.pending.reacts.count() == 0) return;

    effects.reacts.setUnion(effects.pending.reacts);
    effects.reacts_at = effects.pending.reacts_at;
    effects.pending.reacts = .empty;

    assert(effects.reacts.count() > 0);
}

fn reacts_apply(effects: *Effects) void {
    assert(effects.opened);
    assert(effects.reacts.count() <= Emoji.name_count);

    if (effects.reacts.count() == 0) return;

    const age = effects.reacts_at.durationTo(std.Io.Clock.awake.now(effects.io)).nanoseconds;

    if (age < reacts_fresh_nanoseconds) {
        for (std.enums.values(Emoji.Name)) |name| {
            if (!effects.reacts.contains(name)) continue;

            effects.emoji_prepare(name) catch |err| switch (err) {
                error.EmojiMalformed, error.EngineFailed, error.ReserveUnavailable => continue,
            };

            effects.reactions.flood(name);
        }
    }

    effects.reacts = .empty;

    assert(effects.reacts.count() == 0);
}

fn session_models_refresh(effects: *Effects) void {
    assert(effects.session_open);
    assert(effects.opened);

    if (!effects.session_models_stale()) return;

    effects.session.deinit();
    effects.session_open = false;
}

fn session_models_stale(effects: *const Effects) bool {
    assert(effects.session_open);
    assert(effects.opened);

    if (effects.session.backend != .gpu) return false;
    if (effects.session.depth != effects.depth_ready()) return true;
    if (effects.session.portrait != effects.portrait_wanted()) return true;

    return effects.session.segmenter != effects.segmenter_ready();
}

fn session_configure(effects: *Effects) void {
    assert(effects.session_open);
    assert(effects.matting_wanted());

    effects.portrait_refresh();

    effects.session.configure(&effects.settings, &effects.portrait_engine()) catch |err| {
        return log.warn("the GPU did not take the new settings: {t}", .{err});
    };

    effects.image_refresh();
    effects.subject_prepare();
}

fn session_reset(effects: *Effects) void {
    assert(effects.session_open);
    assert(effects.opened);

    effects.exposure = .initial;
    effects.portrait_capture = true;

    effects.session.states_reset() catch |err| {
        log.warn("the GPU did not reset its memory of past frames: {t}", .{err});
    };

    effects.subject_prepare();
}

fn crop_track(effects: *Effects) void {
    assert(effects.opened);
    assert(effects.mode.height > 0);

    const crop = effects.crop_current();

    defer effects.crop_last = crop;

    const current = crop orelse return;
    const last = effects.crop_last orelse return;

    if (!effects.session_open) return;

    const height: f32 = @floatFromInt(effects.mode.height);
    const shift = @abs(current.center - last.center);
    const change = (shift[0] + shift[1] + @abs(current.height - last.height)) / height;

    if (change > crop_jump) effects.session_reset();
}

fn face_target(effects: *const Effects, bytes: u32) []u8 {
    assert(effects.face_open);
    assert(bytes <= effects.face.frame.len);

    if (effects.session_open) {
        if (effects.session.input_slot(bytes)) |slot| return slot;
    }

    return effects.face.frame[0..bytes];
}

fn crop_current(effects: *const Effects) ?Face.AutoFrame.Crop {
    assert(effects.opened);
    assert(effects.settings.face.auto_frame_zoom <= 1);

    if (!effects.face_open) return null;
    if (!effects.settings.face.auto_frame) return null;

    return effects.face.face.auto_frame.crop;
}

fn session_start(effects: *Effects) Error!void {
    assert(effects.opened);
    assert(!effects.session_open);

    effects.session.setup(&.{
        .allocator = effects.allocator,
        .depth_path = if (effects.depth_ready()) effects.depth_path else "",
        .io = effects.io,
        .mode = &effects.mode,
        .model_path = effects.model_path,
        .portrait_path = if (effects.portrait_wanted()) effects.portrait_path else "",
        .program = if (effects.gpu_lost) "" else effects.program,
        .segmenter_path = if (effects.segmenter_ready()) effects.hair_and_clothes_path else "",
        .settings = &effects.settings,
    }) catch |err| {
        log.err("the background effects are off for this session: {t}", .{err});

        return error.EngineFailed;
    };

    effects.exposure = .initial;
    effects.gpu_lost = effects.session.backend == .host;
    effects.session_open = true;
    effects.image_loaded = .empty;
    effects.portrait_loaded = .empty;
    effects.portrait_status.store(@backingInt(ImageStatus.absent), .release);
    effects.session_configure();
    effects.gpu_publish();

    assert(effects.session_open);
}

fn gpu_publish(effects: *Effects) void {
    assert(effects.opened);
    assert(!effects.session_open or effects.session.planes.len > 0);

    const child: i32 = if (effects.session_open) switch (effects.session.backend) {
        .gpu => |gpu| gpu.child_id(),
        .host => 0,
    } else 0;

    effects.gpu_child.store(child, .release);
}

fn gpu_busy_collect(effects: *Effects) void {
    assert(effects.session_open);
    assert(effects.opened);

    switch (effects.session.backend) {
        .gpu => |gpu| _ = effects.gpu_busy.fetchAdd(gpu.busy_take(), .release),
        .host => {},
    }
}

pub fn gpu_busy_microseconds(effects: *const Effects) u64 {
    assert(@sizeOf(@TypeOf(effects.gpu_busy)) == 8);

    return effects.gpu_busy.load(.acquire);
}

pub fn gpu_child_id(effects: *const Effects) i32 {
    assert(@sizeOf(@TypeOf(effects.gpu_child)) == 4);

    return effects.gpu_child.load(.acquire);
}

fn session_fall_back(effects: *Effects, cause: anyerror) Error!Session {
    assert(effects.session_open);
    assert(effects.session.backend == .gpu);

    log.warn("the GPU failed ({t}), so the effects run on the CPU until the camera restarts", .{
        cause,
    });

    const lost = effects.session;
    const exposure = effects.exposure;

    effects.gpu_lost = true;
    effects.session_open = false;

    effects.session_start() catch |err| {
        effects.session = lost;
        effects.session_open = true;

        return err;
    };

    effects.exposure = exposure;

    assert(effects.session.backend == .host);

    return lost;
}

fn frame_recover(
    effects: *Effects,
    submission: *const Submission,
    cause: anyerror,
) Error![]const u8 {
    assert(effects.session_open);
    assert(submission.output.len == @as(u64, effects.mode.width) * effects.mode.height * 2);

    if (effects.session.backend == .host) {
        log.err("a frame failed in the background effects: {t}", .{cause});

        return error.EngineFailed;
    }

    var lost = try effects.session_fall_back(cause);
    defer lost.deinit();

    const input = lost.input_slot(@intCast(submission.output.len)).?;
    const buffers: Session.Buffers = .{ .input = input, .output = submission.output };
    const request: GPUProcess.Frame = .{ .driving = .still, .gain = submission.gain };

    effects.session.submit(&buffers, request) catch |err| {
        log.err("a frame failed in the background effects: {t}", .{err});

        return error.EngineFailed;
    };

    assert(!effects.session.waiting());

    return submission.output;
}

pub fn image_status_get(effects: *const Effects) ImageStatus {
    const value = effects.image_status.load(.acquire);

    assert(value <= @backingInt(ImageStatus.loaded));

    return @fromBackingInt(value);
}

pub fn avatar_status_get(effects: *const Effects) ImageStatus {
    const value = effects.avatar_status.load(.acquire);

    assert(value <= @backingInt(ImageStatus.loaded));

    return @fromBackingInt(value);
}

pub fn open(effects: *Effects, mode: *const Mode) Error!void {
    assert(!effects.opened);
    assert(!effects.session_open);
    assert(!effects.face_open);
    assert(effects.result == .none);

    effects.gpu_lost = false;
    effects.mode = mode.*;
    effects.opened = true;
    effects.reactions.reset();
    effects.reacts_apply();
    effects.avatar_refresh();

    if (effects.face_wanted()) effects.face_start();
    if (effects.hand_wanted()) effects.hand_start();
    if (!effects.matting_wanted()) return;

    effects.session_start() catch |err| {
        if (effects.settings.mirror) return;
        if (effects.picture_wanted()) return;
        if (effects.face_open) return;
        if (effects.hand_open) return;
        if (effects.reactions.visible()) return;

        effects.opened = false;

        return err;
    };
}

fn image_refresh(effects: *Effects) void {
    assert(effects.session_open);
    assert(effects.settings.image.count() <= path_bytes_max);

    if (effects.portrait_active()) {
        effects.image_loaded = .empty;

        return;
    }

    if (effects.settings.background != .image) return;

    const path = effects.settings.image.slice();

    if (std.mem.eql(u8, path, effects.image_loaded.slice())) return;

    effects.image_loaded.set(path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    const status: ImageStatus = if (path.len == 0) .absent else blk: {
        effects.image_load(path) catch |err| {
            if (effects.session.failed()) return;

            log.warn("the background image {s} could not be used: {t}", .{ path, err });

            break :blk .failed;
        };

        break :blk .loaded;
    };

    if (status != .loaded) effects.image_fill_color() catch |err| {
        if (effects.session.failed()) return;

        log.err("the background colour could not be written: {t}", .{err});
    };

    effects.image_status.store(@backingInt(status), .release);
}

fn driving_of(effects: *Effects) GPUProcess.Driving {
    assert(effects.opened);
    assert(effects.mode.width > 0);

    if (!effects.portrait_active()) return .still;
    if (!effects.face_open) return .still;

    const tracker = &effects.face.face.tracker;

    if (!tracker.landmarks_found) return .still;

    const crop = framing.crop_of(&tracker.smoothed, framing.driving);
    const mirror = effects.settings.mirror;
    const placed = if (mirror) framing.mirrored(&crop, effects.mode.width) else crop;
    const capture = effects.portrait_capture;

    effects.portrait_capture = false;

    return .{ .capture = capture, .crop = placed, .hold = false };
}

fn portrait_refresh(effects: *Effects) void {
    assert(effects.session_open);
    assert(effects.settings.avatar_photo.count() <= path_bytes_max);

    const wanted = effects.portrait_wanted() and effects.session.portrait;
    const path = if (wanted) effects.settings.avatar_photo.slice() else "";

    if (std.mem.eql(u8, path, effects.portrait_loaded.slice())) return;

    effects.portrait_loaded.set(path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    if (path.len == 0) {
        return effects.portrait_status.store(@backingInt(ImageStatus.absent), .release);
    }

    effects.portrait_load(path) catch |err| {
        log.warn("the portrait photo {s} could not be used: {t}", .{ path, err });

        const status: ImageStatus = switch (err) {
            error.FaceMissing => .face_missing,
            else => .failed,
        };

        return effects.portrait_status.store(@backingInt(status), .release);
    };

    effects.image_loaded = .empty;
    effects.portrait_capture = true;
    effects.portrait_status.store(@backingInt(ImageStatus.loaded), .release);
}

fn portrait_load(effects: *Effects, path: []const u8) !void {
    assert(path.len > 0);
    assert(effects.session.portrait);

    if (!effects.face_open) return error.FaceUnavailable;

    const directory = std.Io.Dir.cwd();
    const bytes = try directory.readFile(effects.io, path, effects.reserve.file);

    defer platform.Native.memory_discard(effects.reserve_memory);

    if (bytes.len == effects.reserve.file.len) return error.ImageTooLarge;

    const image = try picture.image_decode(&effects.reserve, bytes);

    defer effects.session.planes_release();

    const search = try effects.photo_search(&image);
    const mode = &effects.session.mode;

    const target: picture.Target = .{
        .height = mode.height,
        .planes = effects.session.planes,
        .width = mode.width,
    };

    const framed = photo_framing(&image, &target, &search);

    picture.fill(&image, &target, framed.window);
    try effects.session.image_send();

    const region = photo_region(&image, framed.crop, framed.window, mode.width * mode.height);
    const planes = effects.session.planes[0 .. 3 * @as(usize, region.width) * region.height];
    const source = effects.portrait_crop;

    const region_target: picture.Target = .{
        .height = region.height,
        .planes = planes,
        .width = region.width,
    };

    const sampling: framing.Sampling = .{
        .crop = region.crop,
        .height = region.height,
        .planes = planes,
        .width = region.width,
    };

    picture.fill(&image, &region_target, region.window);
    framing.sample(&sampling, source);
    try effects.session.portrait_source(source);

    effects.portrait_paste = framing.inverse(&framed.crop);
}

fn photo_search(effects: *Effects, image: *const picture.Image) !PhotoSearch {
    assert(effects.face_open);
    assert(image.width > 0);

    const mode = &effects.session.mode;
    const extent = photo_extent(image, .{ .height = mode.height, .width = mode.width });

    const target: picture.Target = .{
        .height = extent.height,
        .planes = effects.session.planes[0 .. 3 * @as(usize, extent.width) * extent.height],
        .width = extent.width,
    };

    const window = picture.window_covering(image, &target, image.middle());

    picture.fill(image, &target, window);

    return .{ .marks = try effects.photo_landmarks(&target), .window = window };
}

fn photo_framing(
    image: *const picture.Image,
    target: *const picture.Target,
    search: *const PhotoSearch,
) PhotoFraming {
    assert(image.width > 0);
    assert(search.window.scale > 0);

    const middle = Face.geometry.Box.of_points(&search.marks.points).center();
    const focus = search.window.image_of(.{ .column = middle[0], .row = middle[1] });
    const window = picture.window_covering(image, target, focus);
    const marks = landmarks_carried(search, window);

    return .{ .crop = framing.crop_of(&marks, framing.source), .marks = marks, .window = window };
}

fn photo_region(
    image: *const picture.Image,
    crop: framing.Affine,
    window: picture.Window,
    pixels_max: u32,
) PhotoRegion {
    assert(pixels_max > 0);
    assert(window.scale > 0);
    assert(crop[0] * crop[4] - crop[1] * crop[3] > 0);

    const origin: Face.geometry.Point = .{ window.column, window.row };
    const frame_scale: f32 = window.scale;
    const frame_step = Face.geometry.splat(1.0 / frame_scale);
    const grid_last: f32 = @floatFromInt(framing.crop_side - 1);
    const grid = [2]f32{ 0, grid_last };
    var low = Face.geometry.splat(std.math.floatMax(f32));
    var high = Face.geometry.splat(-std.math.floatMax(f32));

    for (grid) |column| {
        for (grid) |row| {
            const corner = framing.apply(&crop, .{ column, row });
            const point = origin + (corner + Face.geometry.half) * frame_step;

            low = @min(low, point);
            high = @max(high, point);
        }
    }

    const side: f32 = @floatFromInt(@min(portrait_region_side_max, std.math.sqrt(pixels_max)));

    assert(side > 2 * portrait_region_margin);

    const bound: Face.geometry.Point = .{ @floatFromInt(image.width), @floatFromInt(image.height) };
    const span: f32 = @max(high[0] - low[0], high[1] - low[1]);
    const usable: f32 = side - 2 * portrait_region_margin;
    const scale: f32 = usable / span;
    const margin = Face.geometry.splat(portrait_region_margin / scale);
    const start = @max(low - margin, Face.geometry.splat(0));
    const end = @min(high + margin, bound);
    const ratio: f32 = scale / frame_scale;
    const region_scale = Face.geometry.splat(scale);
    const offset = origin - start + Face.geometry.half * frame_step;
    const shift = offset * region_scale - Face.geometry.half;
    const size = (end - start) * region_scale;

    assert(start[0] < end[0]);
    assert(start[1] < end[1]);

    const result: PhotoRegion = .{
        .crop = .{
            crop[0] * ratio,
            crop[1] * ratio,
            crop[2] * ratio + shift[0],
            crop[3] * ratio,
            crop[4] * ratio,
            crop[5] * ratio + shift[1],
        },
        .height = @max(@as(u32, @intFromFloat(size[1])), 1),
        .width = @max(@as(u32, @intFromFloat(size[0])), 1),
        .window = .{ .column = start[0], .row = start[1], .scale = scale },
    };

    assert(@as(u64, result.width) * result.height <= pixels_max);

    return result;
}

fn photo_extent(image: *const picture.Image, bound: Face.frame.Extent) Face.frame.Extent {
    assert(bound.width % 2 == 0);
    assert(bound.width >= 2);

    const width: f32 = @floatFromInt(image.width);
    const height: f32 = @floatFromInt(image.height);
    const bound_width: f32 = @floatFromInt(bound.width);
    const bound_height: f32 = @floatFromInt(bound.height);
    const scale = @min(bound_width / width, bound_height / height);
    const fitted_width: u32 = @intFromFloat(@round(width * scale));
    const fitted_height: u32 = @intFromFloat(@round(height * scale));

    const result: Face.frame.Extent = .{
        .height = std.math.clamp(fitted_height, 1, bound.height),
        .width = std.math.clamp(fitted_width & ~@as(u32, 1), 2, bound.width),
    };

    assert(result.width % 2 == 0);

    return result;
}

fn landmarks_carried(search: *const PhotoSearch, to: picture.Window) Face.landmarks.Landmarks {
    assert(search.window.scale > 0);
    assert(to.scale > 0);

    const from = search.window;
    const from_scale: f32 = from.scale;
    const to_scale: f32 = to.scale;
    const depth_ratio: f32 = to_scale / from_scale;
    var result = search.marks;

    for (&result.points) |*point| {
        const carried = to.target_of(from.image_of(.{ .column = point[0], .row = point[1] }));

        point.* = .{ carried.column, carried.row };
    }

    for (&result.depths) |*depth| depth.* *= depth_ratio;

    return result;
}

fn photo_landmarks(effects: *Effects, target: *const picture.Target) !Face.landmarks.Landmarks {
    assert(effects.face_open);
    assert(target.planes.len == 3 * @as(usize, target.width) * target.height);

    const frame = effects.face.frame[0 .. @as(usize, target.width) * target.height * 2];

    framing.planes_pack(target.planes, frame, target.width);

    const extent: Face.frame.Extent = .{ .height = target.height, .width = target.width };
    const still: Face.frame.Frame = .{ .bytes = frame, .extent = extent };

    return effects.face.face.still_landmarks(&still);
}

fn image_load(effects: *Effects, path: []const u8) !void {
    assert(path.len > 0);
    assert(effects.session_open);

    const directory = std.Io.Dir.cwd();
    const bytes = try directory.readFile(effects.io, path, effects.reserve.file);

    defer platform.Native.memory_discard(effects.reserve_memory);

    if (bytes.len == effects.reserve.file.len) return error.ImageTooLarge;

    const target: picture.Target = .{
        .height = effects.session.mode.height,
        .planes = effects.session.planes,
        .width = effects.session.mode.width,
    };

    try picture.decode(&effects.reserve, bytes, &target);
    try effects.session.image_write();
}

fn avatar_refresh(effects: *Effects) void {
    assert(effects.opened);
    assert(effects.settings.avatar_image.count() <= path_bytes_max);

    const image = effects.settings.face.avatar == .image;
    const path = if (image) effects.settings.avatar_image.slice() else "";

    if (std.mem.eql(u8, path, effects.avatar_loaded.slice())) return;

    effects.avatar_unload();

    effects.avatar_loaded.set(path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    if (path.len == 0) return;

    effects.avatar_sprites = effects.sprites_load(path) catch |err| {
        log.warn("the avatar image {s} could not be used: {t}", .{ path, err });

        return effects.avatar_status.store(@backingInt(ImageStatus.failed), .release);
    };

    effects.avatar_status.store(@backingInt(ImageStatus.loaded), .release);
}

fn avatar_unload(effects: *Effects) void {
    assert(effects.sprite_memory.len == sprite_memory_bytes);
    assert(effects.avatar_loaded.count() <= path_bytes_max);

    effects.avatar_loaded = .empty;
    effects.avatar_sprites = null;
    effects.avatar_status.store(@backingInt(ImageStatus.absent), .release);
    platform.Native.memory_discard(effects.sprite_memory);
}

fn sprites_load(effects: *const Effects, path: []const u8) !Face.Avatar.Sprites {
    assert(path.len > 0);
    assert(path.len <= path_bytes_max);

    const idle = try effects.sprite_load(path, 0);

    return .{
        .blink = effects.sprite_sibling(path, 2),
        .idle = idle,
        .talking = effects.sprite_sibling(path, 1),
        .talking_blink = effects.sprite_sibling(path, 3),
    };
}

fn sprite_sibling(effects: *const Effects, path: []const u8, slot: u32) ?picture.Sprite {
    assert(path.len > 0);
    assert(slot > 0);
    assert(slot < sprite_suffixes.len);

    var buffer: [path_bytes_max + sprite_suffix_bytes_max]u8 = undefined;
    const sibling = sibling_of(&buffer, path, slot);

    return effects.sprite_load(sibling, slot) catch |err| switch (err) {
        error.FileNotFound => null,
        else => {
            log.warn("the avatar image {s} could not be used: {t}", .{ sibling, err });

            return null;
        },
    };
}

fn sibling_of(buffer: []u8, path: []const u8, slot: u32) []const u8 {
    assert(slot < sprite_suffixes.len);
    assert(buffer.len >= path.len + sprite_suffixes[slot].len);

    const extension = std.Io.Dir.path.extension(path);
    const stem = path[0 .. path.len - extension.len];
    const suffix = sprite_suffixes[slot];

    const result = std.mem.print(buffer, "{s}{s}{s}", .{ stem, suffix, extension }) catch |err| {
        switch (err) {
            error.NoSpaceLeft => unreachable,
        }
    };

    assert(result.len == path.len + suffix.len);

    return result;
}

fn sprite_load(effects: *const Effects, path: []const u8, slot: u32) !picture.Sprite {
    assert(path.len > 0);
    assert(slot < sprite_suffixes.len);

    const storage = effects.sprite_memory[slot * picture.sprite_bytes_max ..];
    const directory = std.Io.Dir.cwd();
    const bytes = try directory.readFile(effects.io, path, effects.reserve.file);

    defer platform.Native.memory_discard(effects.reserve_memory);

    if (bytes.len == effects.reserve.file.len) return error.ImageTooLarge;

    return picture.sprite_decode(&effects.reserve, bytes, storage[0..picture.sprite_bytes_max]);
}

fn image_fill_color(effects: *Effects) !void {
    assert(effects.session_open);
    assert(effects.settings.color.len == 3);

    const mode = &effects.session.mode;
    const plane_size = @as(usize, mode.width) * mode.height;
    const planes = effects.session.planes;

    for (0..3) |channel| {
        @memset(planes[channel * plane_size ..][0..plane_size], effects.settings.color[channel]);
    }

    try effects.session.image_write();
}

pub fn close(effects: *Effects) void {
    assert(effects.opened);
    assert(effects.result == .none);

    if (effects.session_open) effects.session.deinit();
    if (effects.face_open) effects.face.deinit();

    effects.hand_stop();
    effects.avatar_unload();
    effects.reactions.reset();
    effects.crop_last = null;
    effects.face_open = false;
    effects.reacts = .empty;
    effects.session_open = false;
    effects.gpu_child.store(0, .release);
    effects.opened = false;

    assert(!effects.session_open);
    assert(!effects.reactions.visible());
}

pub fn input_buffer(effects: *Effects, bytes: u32) ?[]u8 {
    assert(effects.opened);
    assert(bytes == @as(u64, effects.mode.width) * effects.mode.height * 2);

    if (!effects.session_open) return null;
    if (effects.face_open) return null;

    return effects.session.input_slot(bytes);
}

pub fn history_reset(effects: *Effects) void {
    assert(effects.opened);
    assert(effects.result == .none);

    if (effects.session_open) effects.session_reset();
}

pub fn submit(effects: *Effects, input: []const u8, output: []u8) Error!void {
    assert(input.len == output.len);
    assert(effects.opened);
    assert(effects.result == .none);

    if (effects.face_open) effects.face.face.skin_map = effects.skin_map();

    const camera = effects.face_process(input);

    effects.hand_process(input);
    effects.crop_track();
    effects.reactions_update();

    if (!effects.session_open) {
        const bytes = effects.unprocessed(camera, output);

        effects.result = .{ .ready = .{ .bytes = bytes, .output = output } };

        return;
    }

    const frame: Exposure.Frame = .{
        .bytes = camera,
        .height = effects.mode.height,
        .width = effects.mode.width,
    };

    const gain = effects.exposure.update(&frame);
    const buffers: Session.Buffers = .{ .input = camera, .output = output };
    const submission: Submission = .{ .gain = gain, .output = output };
    const request: GPUProcess.Frame = .{ .driving = effects.driving_of(), .gain = gain };

    effects.session.submit(&buffers, request) catch |err| {
        const bytes = try effects.frame_recover(&submission, err);

        effects.result = .{ .ready = .{ .bytes = bytes, .output = output } };

        return;
    };

    effects.result = .{ .session = submission };
}

pub fn waiting(effects: *const Effects) bool {
    assert(effects.opened);

    if (effects.result != .session) return false;

    return effects.session.waiting();
}

pub fn complete(effects: *Effects) Error![]const u8 {
    assert(effects.opened);
    assert(effects.result != .none);

    const result = effects.result;

    effects.result = .none;

    const ready: Ready = switch (result) {
        .none => unreachable,
        .ready => |ready| ready,
        .session => |submission| .{
            .bytes = try effects.session_complete(&submission),
            .output = submission.output,
        },
    };

    if (result == .session) effects.subject_update();

    const mode = &effects.mode;
    const drawn: Ready = .{ .bytes = effects.overlay_draw(&ready), .output = ready.output };
    const extent: Face.frame.Extent = .{ .height = mode.height, .width = mode.width };
    const finished = picture_finish(&effects.settings, extent, &drawn);

    return effects.reactions_draw(&.{ .bytes = finished, .output = ready.output });
}

fn subject_update(effects: *Effects) void {
    assert(effects.session_open);
    assert(effects.opened);

    if (effects.avatar_wanted()) return effects.session.subject_hide();
    if (!effects.settings.subject_only) return effects.session.subject_clear();

    effects.session.subject_update(effects.subject_face());
}

fn subject_prepare(effects: *Effects) void {
    assert(effects.session_open);
    assert(effects.opened);

    if (effects.avatar_wanted()) return effects.session.subject_hide();
    if (effects.settings.subject_only) return;

    effects.session.subject_clear();
}

fn subject_face(effects: *const Effects) ?Subject.Box {
    assert(effects.session_open);
    assert(effects.settings.subject_only);

    if (!effects.face_open) return null;

    const tracker = &effects.face.face.tracker;

    if (!tracker.found) return null;

    const overlay: Overlay = .{
        .crop = effects.crop_last,
        .extent = .{ .height = effects.mode.height, .width = effects.mode.width },
        .mirror = effects.settings.mirror,
    };

    return subject_box_of(&overlay, tracker.box, effects.session.thumbnail);
}

fn skin_map(effects: *const Effects) ?Face.SkinSmoothing.SkinMap {
    assert(effects.opened);
    assert(effects.face_open);

    if (!effects.session_open) return null;
    if (!effects.session.segmenter) return null;
    if (!recolor_wanted(&effects.settings)) return null;

    const gpu = switch (effects.session.backend) {
        .gpu => |value| value,
        .host => unreachable,
    };

    const thumbnail = effects.session.thumbnail;

    const overlay: Overlay = .{
        .crop = effects.crop_last,
        .extent = .{ .height = effects.mode.height, .width = effects.mode.width },
        .mirror = effects.settings.mirror,
    };

    return skin_map_of(&overlay, thumbnail, gpu.skin(thumbnail.width * thumbnail.height));
}

pub fn recolor_wanted(settings: *const Settings) bool {
    assert(settings.blur_strength >= 0);
    assert(settings.blur_strength <= 1);

    if (settings.hair != null) return true;

    return settings.clothes != null;
}

fn skin_map_of(
    overlay: *const Overlay,
    thumbnail: engine.Matting.Extent,
    values: []const f32,
) Face.SkinSmoothing.SkinMap {
    assert(values.len == thumbnail.width * thumbnail.height);
    assert(thumbnail.width <= overlay.extent.width);

    const origin = overlay.point(.{ 0, 0 });
    const unit = overlay.point(.{ 1, 1 });
    const width: f32 = @floatFromInt(overlay.extent.width);
    const height: f32 = @floatFromInt(overlay.extent.height);
    const columns: f32 = @floatFromInt(thumbnail.width);
    const rows: f32 = @floatFromInt(thumbnail.height);
    const shrink: Face.geometry.Point = .{ columns / width, rows / height };

    return .{
        .columns = thumbnail.width,
        .offset = origin * shrink,
        .rows = thumbnail.height,
        .scale = (unit - origin) * shrink,
        .values = values,
    };
}

fn subject_box_of(
    overlay: *const Overlay,
    face: Face.geometry.Box,
    thumbnail: engine.Matting.Extent,
) ?Subject.Box {
    assert(thumbnail.width <= overlay.extent.width);
    assert(thumbnail.height <= overlay.extent.height);
    assert(face.high[0] >= face.low[0]);
    assert(face.high[1] >= face.low[1]);

    const first = overlay.point(face.low);
    const second = overlay.point(face.high);
    const columns: f32 = @floatFromInt(thumbnail.width);
    const rows: f32 = @floatFromInt(thumbnail.height);
    const width: f32 = @floatFromInt(overlay.extent.width);
    const height: f32 = @floatFromInt(overlay.extent.height);
    const scale: Face.geometry.Point = .{ columns / width, rows / height };

    const span: Subject.Span = .{
        .high = @max(first, second) * scale,
        .low = @min(first, second) * scale,
    };

    return Subject.Box.covering(span, thumbnail);
}

fn session_complete(effects: *Effects, submission: *const Submission) Error![]const u8 {
    assert(effects.session_open);
    assert(submission.gain >= 1);

    const processed = effects.session.complete(submission.output) catch |err| {
        return effects.frame_recover(submission, err);
    };

    effects.gpu_busy_collect();

    assert(processed.len == submission.output.len);

    return processed;
}

fn overlay_draw(effects: *const Effects, ready: *const Ready) []const u8 {
    assert(ready.bytes.len == ready.output.len);
    assert(ready.output.len == @as(u64, effects.mode.width) * effects.mode.height * 2);

    if (!effects.face_drawn()) return ready.bytes;

    if (ready.bytes.ptr != ready.output.ptr) @memcpy(ready.output, ready.bytes);

    const overlay = effects.overlay_of();

    effects.face_draw(&overlay, ready.output);

    return ready.output;
}

fn reactions_draw(effects: *const Effects, finished: *const Ready) []const u8 {
    assert(finished.bytes.len == finished.output.len);
    assert(finished.output.len == @as(u64, effects.mode.width) * effects.mode.height * 2);

    if (!effects.reactions.visible()) return finished.bytes;

    if (finished.bytes.ptr != finished.output.ptr) @memcpy(finished.output, finished.bytes);

    for (effects.reactions.floats[0..effects.reactions.float_count]) |*float| {
        assert(effects.emoji_ready.contains(float.emoji));
    }

    const overlay = effects.overlay_of();

    const scene: Reactions.Scene = .{
        .overlay = &overlay,
        .set = &effects.emoji,
        .target = finished.output,
    };

    effects.reactions.draw(&scene);

    return finished.output;
}

fn overlay_of(effects: *const Effects) Overlay {
    assert(effects.mode.width % 2 == 0);
    assert(effects.mode.height > 0);

    return .{
        .crop = effects.crop_last,
        .extent = .{ .height = effects.mode.height, .width = effects.mode.width },
        .mirror = effects.settings.mirror,
    };
}

fn face_drawn(effects: *const Effects) bool {
    assert(effects.mode.width % 2 == 0);
    assert(effects.settings.face.auto_frame_zoom <= 1);

    if (!effects.face_open) return false;
    if (!effects.face.face.tracker.landmarks_found) return false;

    const settings = &effects.settings.face;

    return switch (settings.avatar) {
        .character, .image => true,
        .none => settings.style.drawn(),
        .portrait => false,
    };
}

fn face_draw(effects: *const Effects, overlay: *const Overlay, target: []u8) void {
    assert(effects.face_drawn());
    assert(target.len == overlay.extent.bytes());

    const settings = &effects.settings.face;
    const face = effects.face.face;

    switch (settings.avatar) {
        .character, .image => face.avatar.draw(&.{
            .interval = face.interval,
            .kind = settings.avatar,
            .lips = settings.style.lips,
            .marks = &face.tracker.smoothed,
            .overlay = overlay,
            .scores = &face.blendshapes,
            .sprites = if (effects.avatar_sprites) |*sprites| sprites else null,
            .target = target,
        }),
        .none, .portrait => {},
    }

    const styled = switch (settings.avatar) {
        .character, .none => true,
        .image, .portrait => false,
    };

    if (styled) {
        if (settings.style.drawn()) settings.style.draw(&face.tracker.smoothed, overlay, target);
    }
}

fn picture_finish(
    settings: *const Settings,
    extent: Face.frame.Extent,
    ready: *const Ready,
) []const u8 {
    assert(ready.bytes.len == ready.output.len);
    assert(ready.output.len == @as(u64, extent.width) * extent.height * 2);

    if (settings.look == .none) {
        if (!settings.letterbox) return ready.bytes;
    }

    const band = band_of(extent, settings.letterbox);
    const row_bytes = @as(usize, extent.width) * 2;
    const first = band.first * row_bytes;
    const end = first + band.count * row_bytes;
    const source = ready.bytes[first..end];
    const target = ready.output[first..end];

    if (settings.look == .none) {
        if (source.ptr != target.ptr) @memcpy(target, source);
    } else {
        const frame: Grade.Frame = .{ .height = band.count, .width = extent.width };

        Grade.of(settings.look).apply(frame, source, target);
    }

    @memset(std.mem.bytesAsSlice([4]u8, ready.output[0..first]), black);
    @memset(std.mem.bytesAsSlice([4]u8, ready.output[end..]), black);

    return ready.output;
}

fn band_of(extent: Face.frame.Extent, letterbox: bool) Band {
    assert(extent.width % 2 == 0);
    assert(extent.height > 0);

    if (!letterbox) return .{ .count = extent.height, .first = 0 };

    const width: f32 = @floatFromInt(extent.width);
    const rows: u32 = @intFromFloat(@round(width / letterbox_ratio));
    const count = @min(rows, extent.height);
    const result: Band = .{ .count = count, .first = @divFloor(extent.height - count, 2) };

    assert(result.count > 0);
    assert(result.first + result.count <= extent.height);

    return result;
}

fn unprocessed(effects: *const Effects, camera: []const u8, output: []u8) []const u8 {
    assert(camera.len == output.len);
    assert(!effects.session_open);

    if (!effects.settings.mirror) return camera;

    const mode = &effects.mode;

    yuyv_mirror(
        &.{ .height = mode.height, .source = camera, .target = output, .width = mode.width },
    );

    return output;
}

pub fn yuyv_mirror(flip: *const Flip) void {
    assert(flip.width % 2 == 0);
    assert(flip.source.len == @as(usize, flip.width) * flip.height * 2);
    assert(flip.target.len == flip.source.len);

    const row_bytes = @as(usize, flip.width) * 2;
    const pairs = @divExact(flip.width, 2);

    for (0..flip.height) |row| {
        const source = flip.source[row * row_bytes ..][0..row_bytes];
        const target = flip.target[row * row_bytes ..][0..row_bytes];

        for (0..pairs) |pair| {
            const from = source[(pairs - 1 - pair) * 4 ..][0..4];

            target[pair * 4 ..][0..4].* = .{ from[2], from[1], from[0], from[3] };
        }
    }
}

fn blur_cap_of(network_width: u32) u32 {
    assert(network_width > 0);
    assert(blur_radius_max * internal_width_gpu < 1 << 20);

    const scaled = @divFloor(blur_radius_max * network_width, internal_width);
    const result = @max(blur_radius_max, scaled);

    assert(result >= blur_radius_max);

    return result;
}

pub fn settings_engine(
    settings: *const Settings,
    network_width: u32,
    portrait: *const ?[6]f32,
) engine.Matting.Settings {
    assert(network_width > 0);

    if (portrait.*) |matrix| assert(std.math.isFinite(matrix[0]));

    const width: f32 = @floatFromInt(network_width);
    const chosen = std.math.clamp(settings.blur_strength, 0, 1);
    const strength: f32 = if (settings.background == .none) 1 else chosen;
    const reach: f32 = @round(strength * width / 30);
    const radius: u32 = @intFromFloat(reach);
    const background = background_engine(settings);

    return .{
        .alpha_high = alpha_high,
        .alpha_low = alpha_low,
        .background = background,
        .blur_radius = std.math.clamp(radius, 1, blur_cap_of(network_width)),
        .clothes = settings.clothes,
        .color = settings.color,
        .depth = settings.depth,
        .hair = settings.hair,
        .mirror = settings.mirror,
        .portrait = portrait.* != null,
        .portrait_matrix = portrait.* orelse .{ 1, 0, 0, 0, 1, 0 },
    };
}

pub fn background_engine(settings: *const Settings) engine.program.Background {
    assert(settings.blur_strength >= 0);
    assert(settings.blur_strength <= 1);

    return switch (settings.background) {
        .blur => .blur,
        .color => .color,
        .image => .image,
        .none => if (settings.face.avatar == .none) .none else .blur,
    };
}

const face_parity = @import("testing/face_parity.zig");
const testing = std.testing;

test "a YUYV row mirrors pairs and swaps the luma inside each pair" {
    const source = [_]u8{ 10, 100, 20, 200, 30, 101, 40, 201 };
    var target: [8]u8 = undefined;

    yuyv_mirror(&.{ .height = 1, .source = &source, .target = &target, .width = 4 });

    try testing.expectEqualSlices(u8, &.{ 40, 101, 30, 201, 20, 100, 10, 200 }, &target);
}

test "the skin map samples the thumbnail where the overlay puts each camera pixel" {
    const thumbnail: engine.Matting.Extent = .{ .height = 90, .width = 160 };
    var values: [90 * 160]f32 = undefined;

    for (0..90) |row| {
        for (0..160) |column| {
            const across: f32 = @floatFromInt(column);
            const down: f32 = @floatFromInt(row);

            values[row * 160 + column] = (across + 2 * down) / 400.0;
        }
    }

    const crops = [_]?Face.AutoFrame.Crop{ null, .{ .center = .{ 600, 380 }, .height = 480 } };

    for (crops) |crop| {
        for ([_]bool{ false, true }) |mirror| {
            const overlay: Overlay = .{
                .crop = crop,
                .extent = .{ .height = 720, .width = 1280 },
                .mirror = mirror,
            };

            const map = skin_map_of(&overlay, thumbnail, &values);

            for ([_][2]u32{ .{ 500, 300 }, .{ 640, 360 }, .{ 701, 433 } }) |place| {
                const center: Face.geometry.Point = .{
                    @as(f32, @floatFromInt(place[0])) + 0.5,
                    @as(f32, @floatFromInt(place[1])) + 0.5,
                };

                const framed = overlay.point(center) * Face.geometry.Point{ 0.125, 0.125 };
                const expected = (framed[0] - 0.5 + 2 * (framed[1] - 0.5)) / 400.0;

                try testing.expectApproxEqAbs(expected, map.at(place), 1e-4);
            }
        }
    }
}

test "the face box reaches the thumbnail through the mirror and the auto frame crop" {
    const thumbnail: engine.Matting.Extent = .{ .height = 90, .width = 160 };
    const face: Face.geometry.Box = .{ .high = .{ 840, 400 }, .low = .{ 640, 200 } };

    var overlay: Overlay = .{
        .crop = null,
        .extent = .{ .height = 720, .width = 1280 },
        .mirror = false,
    };

    const plain = subject_box_of(&overlay, face, thumbnail) orelse return error.TestExpectedBox;

    try testing.expectEqual([2]u32{ 80, 25 }, plain.first);
    try testing.expectEqual([2]u32{ 105, 50 }, plain.end);

    overlay.mirror = true;

    const mirrored = subject_box_of(&overlay, face, thumbnail) orelse return error.TestExpectedBox;

    try testing.expectEqual([2]u32{ 55, 25 }, mirrored.first);
    try testing.expectEqual([2]u32{ 80, 50 }, mirrored.end);

    overlay.crop = .{ .center = .{ 640, 360 }, .height = 360 };
    overlay.mirror = false;

    const near: Face.geometry.Box = .{ .high = .{ 560, 330 }, .low = .{ 480, 270 } };
    const zoomed = subject_box_of(&overlay, near, thumbnail) orelse return error.TestExpectedBox;

    try testing.expectEqual([2]u32{ 40, 22 }, zoomed.first);
    try testing.expectEqual([2]u32{ 60, 38 }, zoomed.end);

    const outside: Face.geometry.Box = .{ .high = .{ 300, 150 }, .low = .{ 100, 50 } };

    try testing.expectEqual(@as(?Subject.Box, null), subject_box_of(&overlay, outside, thumbnail));
}

test "the letterbox leaves a 2.39:1 band in the middle and nothing on a wider frame" {
    const sizes = [_]Face.frame.Extent{
        .{ .height = 720, .width = 1280 },
        .{ .height = 1080, .width = 1920 },
        .{ .height = 480, .width = 640 },
        .{ .height = 2160, .width = 3840 },
    };

    for (sizes) |extent| {
        const band = band_of(extent, true);
        const width: f32 = @floatFromInt(extent.width);
        const count: f32 = @floatFromInt(band.count);
        const below = extent.height - band.first - band.count;

        try testing.expectApproxEqAbs(@as(f32, 2.39), width / count, 0.01);
        try testing.expect(below >= band.first);
        try testing.expect(below <= band.first + 1);
        try testing.expectEqual(Band{ .count = extent.height, .first = 0 }, band_of(extent, false));
    }

    const wide: Face.frame.Extent = .{ .height = 1000, .width = 2560 };

    try testing.expectEqual(Band{ .count = 1000, .first = 0 }, band_of(wide, true));
}

test "the letterbox blacks out the bars and keeps the band, graded or not" {
    const extent: Face.frame.Extent = .{ .height = 30, .width = 64 };
    var camera: [64 * 30 * 2]u8 = undefined;
    var output: [camera.len]u8 = undefined;
    var settings = settings_default;

    for (&camera, 0..) |*byte, index| byte.* = @truncate(index *% 53 +% 7);

    settings.letterbox = true;

    const boxed = picture_finish(&settings, extent, &.{ .bytes = &camera, .output = &output });
    const band = band_of(extent, true);
    const row_bytes = 64 * 2;
    const first = band.first * row_bytes;
    const end = first + band.count * row_bytes;

    try testing.expect(band.first > 0);
    try testing.expectEqual(@as(usize, @intFromPtr(&output)), @intFromPtr(boxed.ptr));
    try testing.expectEqualSlices(u8, camera[first..end], boxed[first..end]);

    for (std.mem.bytesAsSlice([4]u8, boxed[0..first])) |pair| try testing.expectEqual(black, pair);
    for (std.mem.bytesAsSlice([4]u8, boxed[end..])) |pair| try testing.expectEqual(black, pair);

    settings.look = .noir;

    const graded = picture_finish(&settings, extent, &.{ .bytes = &camera, .output = &output });

    try testing.expect(!std.mem.eql(u8, camera[first..end], graded[first..end]));
    try testing.expectEqual(black, std.mem.bytesAsSlice([4]u8, graded[0..first])[0]);

    settings.letterbox = false;
    settings.look = .none;

    const plain = picture_finish(&settings, extent, &.{ .bytes = &camera, .output = &output });

    try testing.expectEqual(@as(usize, @intFromPtr(&camera)), @intFromPtr(plain.ptr));
}

test "an avatar over no background blurs the room as Blur does at full strength" {
    var hidden = settings_default;

    hidden.background = .none;
    hidden.blur_strength = 0.2;
    hidden.face.avatar = .character;

    var blurred = settings_default;

    blurred.background = .blur;
    blurred.blur_strength = 1;

    for ([_]u32{ internal_width, internal_width_gpu }) |width| {
        const engine_settings = settings_engine(&hidden, width, &null);

        try testing.expectEqual(settings_engine(&blurred, width, &null), engine_settings);
        try testing.expectEqual(blur_cap_of(width), engine_settings.blur_radius);
    }
}

test "Hair over no background opens the background program, which keeps the room as it is" {
    const allocator = std.heap.page_allocator;
    const effects = try allocator.create(Effects);
    defer allocator.destroy(effects);

    var settings = settings_default;

    settings.background = .none;
    settings.face.avatar = .character;
    settings.hair = .{ 0.4, 0.2, 0.6 };
    settings.subject_only = true;

    var installed: Model.Set = .empty;

    installed.insert(.background);
    installed.insert(.hair_and_clothes);

    for ([_]bool{ true, false }) |gpu| {
        try effects.init(&.{
            .allocator = allocator,
            .depth_path = "",
            .face_path = "",
            .gestures = &gestures_untaught,
            .gpu = gpu,
            .hair_and_clothes_path = "selfie_multiclass_256x256.tflite",
            .hand_path = "",
            .installed = installed,
            .io = testing.io,
            .model_path = "rvm_mobilenetv3_fp32.onnx",
            .portrait_path = "",
            .program = "",
            .settings = settings,
        });

        defer effects.deinit();

        const engine_settings = settings_engine(&effects.settings, internal_width_gpu, &null);

        try testing.expectEqual(gpu, effects.matting_wanted());
        try testing.expectEqual(gpu, effects.active());
        try testing.expectEqual(gpu, engine_settings.hair != null);
        try testing.expectEqual(Face.Avatar.Kind.none, effects.settings.face.avatar);
        try testing.expectEqual(engine.program.Background.none, engine_settings.background);
        try testing.expect(!effects.settings.subject_only);
    }
}

test "the states of an avatar picture sit beside it under its stem and extension" {
    var buffer: [path_bytes_max + sprite_suffix_bytes_max]u8 = undefined;

    try testing.expectEqualStrings("/a/bear.png", sibling_of(&buffer, "/a/bear.png", 0));
    try testing.expectEqualStrings("/a/bear-talking.png", sibling_of(&buffer, "/a/bear.png", 1));
    try testing.expectEqualStrings("/a.b/bear-blink", sibling_of(&buffer, "/a.b/bear", 2));
    try testing.expectEqualStrings("bear.v2-blink.PNG", sibling_of(&buffer, "bear.v2.PNG", 2));

    const long: [path_bytes_max]u8 = @splat('a');
    const sibling = sibling_of(&buffer, &long, 3);

    try testing.expect(std.mem.endsWith(u8, sibling, "-talking-blink"));
    try testing.expectEqual(long.len + sprite_suffix_bytes_max, sibling.len);
}

test "an avatar picture loads the states beside it and skips a broken or missing one" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    const encoded = @embedFile("png/fixtures/rgba8.png");
    const directory = temporary.dir;

    try directory.writeFile(testing.io, .{ .data = encoded, .sub_path = "bear.png" });
    try directory.writeFile(testing.io, .{ .data = encoded, .sub_path = "bear-talking.png" });
    try directory.writeFile(testing.io, .{ .data = "GIF89a", .sub_path = "bear-blink.png" });

    const allocator = std.heap.page_allocator;
    const effects = try allocator.create(Effects);
    defer allocator.destroy(effects);

    try effects.init(&.{
        .allocator = allocator,
        .depth_path = "",
        .face_path = "",
        .gestures = &gestures_untaught,
        .gpu = false,
        .hair_and_clothes_path = "",
        .hand_path = "",
        .installed = .empty,
        .io = testing.io,
        .model_path = "",
        .portrait_path = "",
        .program = "",
        .settings = settings_default,
    });

    defer effects.deinit();

    var buffer: [128]u8 = undefined;
    const folder = ".zig-cache/tmp/" ++ temporary.sub_path;
    const path = try std.mem.print(&buffer, "{s}/bear.png", .{folder});

    testing.log_level = .err;
    defer testing.log_level = .warn;

    const sprites = try effects.sprites_load(path);
    const talking = sprites.talking orelse return error.TestExpectedTalking;
    const reference = @embedFile("png/fixtures/rgba8.rgb");

    try testing.expectEqualSlices(u8, reference, sprites.idle.colors);
    try testing.expectEqualSlices(u8, reference, talking.colors);
    try testing.expect(sprites.idle.colors.ptr != talking.colors.ptr);
    try testing.expect(sprites.blink == null);
    try testing.expect(sprites.talking_blink == null);

    const absent = try std.mem.print(&buffer, "{s}/fox.png", .{folder});

    try testing.expectError(error.FileNotFound, effects.sprites_load(absent));
}

test "the character draws with no style, glasses draw over it, and a picture hides the style" {
    const allocator = std.heap.page_allocator;
    const effects = try allocator.create(Effects);
    defer allocator.destroy(effects);

    try effects.init(&.{
        .allocator = allocator,
        .depth_path = "",
        .face_path = "",
        .gestures = &gestures_untaught,
        .gpu = false,
        .hair_and_clothes_path = "",
        .hand_path = "",
        .installed = .empty,
        .io = testing.io,
        .model_path = "",
        .portrait_path = "",
        .program = "",
        .settings = settings_default,
    });

    defer effects.deinit();

    const face = try allocator.create(Face);
    defer allocator.destroy(face);

    face.avatar.reset();
    face.blendshapes = .{ .values = @splat(0) };
    face.interval = 1.0 / 30.0;
    face.tracker.landmarks_found = true;
    face.tracker.smoothed = face_parity.mesh_landmarks();
    effects.crop_last = null;
    effects.mode.height = 256;
    effects.mode.width = 256;
    effects.face.face = face;
    effects.face_open = true;
    defer effects.face_open = false;

    const frame_bytes: u32 = 256 * 256 * 2;
    const camera = try allocator.alloc(u8, frame_bytes);
    defer allocator.free(camera);

    @memset(std.mem.bytesAsSlice([4]u8, camera), .{ 126, 128, 126, 128 });
    effects.settings.face.avatar = .character;

    const plain = try allocator.alloc(u8, frame_bytes);
    defer allocator.free(plain);

    const character = effects.overlay_draw(&.{ .bytes = camera, .output = plain });

    try testing.expect(pairs_changed(&.{ .after = character, .before = camera }) > 2000);

    effects.settings.face.style.glasses = .round;

    const styled = try allocator.alloc(u8, frame_bytes);
    defer allocator.free(styled);

    const glasses = effects.overlay_draw(&.{ .bytes = camera, .output = styled });

    try testing.expect(pairs_changed(&.{ .after = glasses, .before = character }) > 50);

    effects.settings.face.avatar = .image;

    const pictured = try allocator.alloc(u8, frame_bytes);
    defer allocator.free(pictured);

    const hidden = effects.overlay_draw(&.{ .bytes = camera, .output = pictured });

    try testing.expectEqualSlices(u8, camera, hidden);
}

const Change = struct {
    after: []const u8,
    before: []const u8,
};

const gestures_untaught: Hand.Gesture.Centroids = @splat(null);

fn pairs_changed(change: *const Change) u32 {
    assert(change.before.len == change.after.len);
    assert(change.before.len % 4 == 0);

    const pairs_before = std.mem.bytesAsSlice([4]u8, change.before);
    const pairs_after = std.mem.bytesAsSlice([4]u8, change.after);
    var result: u32 = 0;

    for (pairs_before, pairs_after) |first, second| {
        if (!std.mem.eql(u8, &first, &second)) result += 1;
    }

    assert(result <= @divExact(change.before.len, 4));

    return result;
}

const Wave = struct {
    changed_most: u32,
    red_mean: f32,
    settled: bool,
};

const WaveFrames = struct {
    camera: []const u8,
    output: []u8,
};

const wave_mode: Mode = .{
    .format = .yuyv,
    .height = 240,
    .interval = .{ .denominator = 30, .numerator = 1 },
    .width = 320,
};

fn effects_bare_initialize(effects: *Effects) Error!void {
    try effects.init(&.{
        .allocator = std.heap.page_allocator,
        .depth_path = "",
        .face_path = "",
        .gestures = &gestures_untaught,
        .gpu = false,
        .hair_and_clothes_path = "",
        .hand_path = "",
        .installed = .empty,
        .io = testing.io,
        .model_path = "",
        .portrait_path = "",
        .program = "",
        .settings = settings_default,
    });

    assert(!effects.opened);
    assert(!effects.reactions.visible());
}

fn wave_watch(effects: *Effects, frames: *const WaveFrames, count: u32) Error!Wave {
    assert(frames.camera.len == frames.output.len);
    assert(count > 0);

    var changed_most: u32 = 0;
    var red_sum: u64 = 0;
    var red_count: u64 = 0;
    var settled = false;

    for (0..count) |_| {
        try effects.submit(frames.camera, frames.output);

        const bytes = try effects.complete();
        const pairs_after = std.mem.bytesAsSlice([4]u8, bytes);
        const pairs_before = std.mem.bytesAsSlice([4]u8, frames.camera);

        for (pairs_after, pairs_before) |after, before| {
            if (std.mem.eql(u8, &after, &before)) continue;

            red_sum += after[3];
            red_count += 1;
        }

        const changed = pairs_changed(&.{ .after = bytes, .before = frames.camera });

        changed_most = @max(changed_most, changed);
        settled = std.mem.eql(u8, bytes, frames.camera);
    }

    const red_total: f32 = @floatFromInt(red_sum);
    const pairs: f32 = @floatFromInt(@max(red_count, 1));

    return .{ .changed_most = changed_most, .red_mean = red_total / pairs, .settled = settled };
}

test "a React press waves its emoji up the frames, and the frames pass through once it clears" {
    const allocator = std.heap.page_allocator;
    const effects = try allocator.create(Effects);
    defer allocator.destroy(effects);

    try effects_bare_initialize(effects);
    defer effects.deinit();

    const frame_bytes = wave_mode.width * wave_mode.height * 2;
    const memory = try allocator.alloc(u8, 2 * frame_bytes);
    defer allocator.free(memory);

    const camera = memory[0..frame_bytes];

    @memset(std.mem.bytesAsSlice([4]u8, camera), .{ 126, 128, 126, 128 });

    try testing.expect(!effects.active());

    effects.react(.red_heart);
    effects.update();

    try testing.expect(effects.active());

    try effects.open(&wave_mode);
    defer effects.close();

    const frames: WaveFrames = .{ .camera = camera, .output = memory[frame_bytes..] };
    const heart = try wave_watch(effects, &frames, 150);

    try testing.expect(heart.changed_most > 200);
    try testing.expect(heart.red_mean > 150);
    try testing.expect(heart.settled);
    try testing.expect(!effects.active());

    effects.react(.fire);
    effects.update();

    const fire = try wave_watch(effects, &frames, 30);

    try testing.expect(fire.changed_most > 200);
    try testing.expect(!fire.settled);
}

test "a React press left waiting while the camera was off sends nothing when it starts" {
    const allocator = std.heap.page_allocator;
    const effects = try allocator.create(Effects);
    defer allocator.destroy(effects);

    try effects_bare_initialize(effects);
    defer effects.deinit();

    const frame_bytes = wave_mode.width * wave_mode.height * 2;
    const memory = try allocator.alloc(u8, 2 * frame_bytes);
    defer allocator.free(memory);

    const camera = memory[0..frame_bytes];

    @memset(std.mem.bytesAsSlice([4]u8, camera), .{ 126, 128, 126, 128 });

    effects.react(.thumbs_up);
    effects.update();
    effects.reacts_at = effects.reacts_at.subDuration(.{ .nanoseconds = 2 * std.time.ns_per_s });

    try effects.open(&wave_mode);
    defer effects.close();

    const frames: WaveFrames = .{ .camera = camera, .output = memory[frame_bytes..] };
    const stale = try wave_watch(effects, &frames, 30);

    try testing.expectEqual(@as(u32, 0), stale.changed_most);
    try testing.expect(!effects.active());
}

test "mirroring twice gives back the frame" {
    var source: [64 * 6 * 2]u8 = undefined;
    var once: [source.len]u8 = undefined;
    var twice: [source.len]u8 = undefined;

    for (&source, 0..) |*byte, index| byte.* = @truncate(index *% 37);

    yuyv_mirror(&.{ .height = 6, .source = &source, .target = &once, .width = 64 });
    yuyv_mirror(&.{ .height = 6, .source = &once, .target = &twice, .width = 64 });

    try testing.expectEqualSlices(u8, &source, &twice);
    try testing.expect(!std.mem.eql(u8, &source, &once));
}

test "a photo fits inside the camera frame with its own shape and an even width" {
    const bound: Face.frame.Extent = .{ .height = 1080, .width = 1920 };

    const cases = [_][4]u32{
        .{ 1086, 1448, 810, 1080 },
        .{ 3000, 2000, 1620, 1080 },
        .{ 1000, 999, 1080, 1080 },
        .{ 200, 100, 1920, 960 },
        .{ 4000, 1000, 1920, 480 },
    };

    for (cases) |case| {
        const image: picture.Image = .{
            .format = .rgb,
            .height = case[1],
            .pixels = &.{},
            .width = case[0],
        };

        const extent = photo_extent(&image, bound);

        try testing.expectEqual(case[2], extent.width);
        try testing.expectEqual(case[3], extent.height);
    }
}

test "a face near the top of a tall photo is framed whole inside the camera frame" {
    const image: picture.Image = .{ .format = .rgb, .height = 1280, .pixels = &.{}, .width = 720 };
    const target: picture.Target = .{ .height = 720, .planes = &.{}, .width = 1280 };
    const placed = face_parity.mesh_landmarks();
    const origin: Face.geometry.Point = .{ 168, 80 };
    const enlarged = Face.geometry.splat(1.5);
    const searched = Face.geometry.splat(0.5625);

    var search: PhotoSearch = .{
        .marks = placed,
        .window = .{ .column = 0, .row = 0, .scale = searched[0] },
    };

    for (&search.marks.points, &search.marks.depths) |*point, *depth| {
        point.* = (point.* * enlarged + origin) * searched;
        depth.* *= enlarged[0] * searched[0];
    }

    const framed = photo_framing(&image, &target, &search);
    const window = framed.window;
    const corner: Face.geometry.Point = .{ window.column, window.row };
    const framing_scale = Face.geometry.splat(window.scale);

    try testing.expectApproxEqAbs(@as(f32, 1280.0 / 720.0), window.scale, 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 0), window.column, 1e-3);

    for (framed.marks.points, placed.points, 0..) |point, original, index| {
        const expected = (original * enlarged + origin - corner) * framing_scale;
        const depth = placed.depths[index] * enlarged[0] * window.scale;

        try testing.expectApproxEqAbs(depth, framed.marks.depths[index], 1e-2);
        try testing.expectApproxEqAbs(expected[0], point[0], 1e-2);
        try testing.expectApproxEqAbs(expected[1], point[1], 1e-2);
        try testing.expect(point[0] >= 0);
        try testing.expect(point[0] < 1280);
        try testing.expect(point[1] >= 0);
        try testing.expect(point[1] < 720);
    }
}

test "the portrait source takes the photo above the camera frame and is black only past the photo" {
    const allocator = testing.allocator;
    const width: u32 = 300;
    const height: u32 = 600;
    const pixels = try allocator.alloc(u8, width * height * 3);
    defer allocator.free(pixels);

    for (0..height) |row| {
        const level: u8 = if (row < 200) 200 else 50;

        @memset(pixels[row * width * 3 ..][0 .. width * 3], level);
    }

    const image: picture.Image = .{
        .format = .rgb,
        .height = height,
        .pixels = pixels,
        .width = width,
    };

    const frame: picture.Target = .{ .height = 90, .planes = &.{}, .width = 160 };
    const window = picture.window_covering(&image, &frame, .{ .column = 150, .row = 350 });
    const planes = try allocator.alloc(f32, 3 * frame.width * frame.height);
    defer allocator.free(planes);

    const source = try allocator.alloc(f32, portrait_crop_count);
    defer allocator.free(source);

    const step: f32 = 80.0 / @as(f32, @floatFromInt(framing.crop_side));
    const cosine = step * @cos(std.math.degreesToRadians(@as(f32, 30)));
    const sine = step * @sin(std.math.degreesToRadians(@as(f32, 30)));
    const middle: f32 = 255.5;
    const turned_column = 80 - (cosine - sine) * middle;
    const turned_row = -20 - (sine + cosine) * middle;

    const crops = [_]framing.Affine{
        .{ step, 0, 40, 0, step, -60 },
        .{ cosine, -sine, turned_column, sine, cosine, turned_row },
        .{ step, 0, 40, 0, step, -180 },
    };

    var counts: RegionCounts = .{};

    for (crops) |crop| {
        const region = photo_region(&image, crop, window, frame.width * frame.height);
        const region_planes = planes[0 .. 3 * region.width * region.height];

        const target: picture.Target = .{
            .height = region.height,
            .planes = region_planes,
            .width = region.width,
        };

        const sampling: framing.Sampling = .{
            .crop = region.crop,
            .height = region.height,
            .planes = region_planes,
            .width = region.width,
        };

        picture.fill(&image, &target, region.window);
        framing.sample(&sampling, source);
        try photo_region_expect(&image, crop, window, source, &counts);
    }

    try testing.expect(counts.bright_above_frame > 1000);
    try testing.expect(counts.dark > 1000);
    try testing.expect(counts.outside_photo > 1000);
}

const RegionCounts = struct {
    bright_above_frame: u32 = 0,
    dark: u32 = 0,
    outside_photo: u32 = 0,
};

fn photo_region_expect(
    image: *const picture.Image,
    crop: framing.Affine,
    window: picture.Window,
    source: []const f32,
    counts: *RegionCounts,
) !void {
    assert(source.len == portrait_crop_count);
    assert(window.scale > 0);
    assert(crop[0] * crop[4] - crop[1] * crop[3] > 0);

    const side = framing.source_side;
    const frame_top = window.row;
    const width: f32 = @floatFromInt(image.width);
    const height: f32 = @floatFromInt(image.height);

    for (0..side * side) |pixel| {
        const column: f32 = @floatFromInt(pixel % side);
        const row: f32 = @floatFromInt(@divFloor(pixel, side));
        const at = framing.apply(&crop, .{ 2 * column + 0.5, 2 * row + 0.5 });
        const image_column = window.column + (at[0] + 0.5) / window.scale - 0.5;
        const image_row = window.row + (at[1] + 0.5) / window.scale - 0.5;
        const outside_rows = image_row < -4 or image_row > height + 3;
        const outside = outside_rows or image_column < -4 or image_column > width + 3;
        const inside_rows = image_row > 4 and image_row < height - 5;
        const inside = inside_rows and image_column > 4 and image_column < width - 5;
        const level = source[pixel];

        if (outside) {
            try testing.expectApproxEqAbs(@as(f32, 0), level, 1e-6);
            counts.outside_photo += 1;
            continue;
        }

        if (!inside) continue;

        if (image_row < 196) {
            try testing.expectApproxEqAbs(@as(f32, 200.0 / 255.0), level, 0.01);
            counts.bright_above_frame += @intFromBool(image_row < frame_top);
        } else if (image_row > 204) {
            try testing.expectApproxEqAbs(@as(f32, 50.0 / 255.0), level, 0.01);
            counts.dark += 1;
        } else {
            continue;
        }
    }
}
