const std = @import("std");

const Tune = @import("melos").Tune;

const audio = @import("audio.zig");
const ClipLibrary = @import("clip_library.zig");
const Effects = @import("effects.zig");
const Face = @import("face.zig");
const Grade = @import("grade.zig");
const pipeline = @import("pipeline.zig");
const Reactions = @import("reactions.zig");
const settings_module = @import("settings.zig");
const snapshot_module = @import("snapshot.zig");

const assert = std.debug.assert;

const Choice = snapshot_module.Choice;
const PaletteTarget = settings_module.PaletteTarget;
const Settings = settings_module.Settings;
const Store = settings_module.Store;

pub const Outcome = packed struct(u8) {
    audio: bool = false,
    dismiss: bool = false,
    effects: bool = false,
    reconfigure: bool = false,
    save: bool = false,
    voice_clip: bool = false,
    padding: u2 = 0,

    pub const all: Outcome = .{
        .audio = true,
        .effects = true,
        .reconfigure = true,
        .save = true,
        .voice_clip = true,
    };
};

pub const Context = struct {
    cameras: []const []const u8,
    clips: *const ClipLibrary,
    resolutions: []const pipeline.Extent,
};

pub const Error = settings_module.ProfileError || error{ ChoiceInvalid, ChoiceStale };

pub const percent_max: u32 = 100;

pub fn apply(store: *Store, choice: *const Choice, context: *const Context) Error!Outcome {
    assert(context.cameras.len <= snapshot_module.cameras_max);
    assert(context.resolutions.len <= snapshot_module.resolutions_max);

    const current = &store.current;

    switch (choice.*) {
        .appearance => |byte| return appearance_apply(store, byte),
        .avatar, .avatar_image, .avatar_photo => return avatar_apply(current, choice),
        .background => |value| {
            current.background = std.enums.fromInt(Effects.Background, value) orelse {
                return error.ChoiceInvalid;
            };

            return .{ .effects = true, .save = true };
        },
        .blur => |percent| {
            current.blur_strength = try strength_of(percent);

            return .{ .effects = true, .save = true };
        },
        .camera => |index| return camera_apply(current, index, context),
        .clothes, .hair => return recolor_apply(current, choice),
        .color => |color| return color_apply(current, color),
        .depth => |byte| {
            current.depth = snapshot_module.flag_of(byte) orelse return error.ChoiceInvalid;

            return .{ .effects = true, .save = true };
        },
        .dismiss => return .{ .dismiss = true },
        .face => |toggle| return face_apply(current, toggle),
        .glasses, .hat, .lips => return style_apply(current, choice),
        .image => |*path| return image_apply(current, path),
        .letterbox, .look, .mirror => return picture_apply(current, choice),
        .echo_cancellation,
        .noise,
        .noise_strength,
        .preset,
        .speaker,
        .tune_control,
        .tune_preset,
        .voice_control,
        .voice_conversion,
        .voice_isolation,
        .voice_preset,
        => return audio_apply(current, choice),
        .palette_favorite, .palette_recent => return palette_apply(store, choice),
        .performance_overlay => |byte| return performance_overlay_apply(store, byte),
        .profile_apply => |index| return profile_apply(store, index),
        .profile_delete => |index| return profile_delete(store, index),
        .profile_save => |*name| return profile_save(store, name),
        .reactions, .trigger => return reactions_apply(current, choice),
        .resolution => |index| return resolution_apply(current, index, context),
        .skin_smoothing => |percent| {
            current.skin_smoothing_strength = try strength_of(percent);

            return .{ .effects = true, .save = true };
        },
        .subject_only => |byte| {
            current.subject_only = snapshot_module.flag_of(byte) orelse return error.ChoiceInvalid;

            return .{ .effects = true, .save = true };
        },
        .voice_clip => |pick| return voice_clip_apply(current, pick, context.clips),
    }
}

fn appearance_apply(store: *Store, byte: u8) Error!Outcome {
    assert(store.profiles.count <= settings_module.profiles_max);
    assert(@typeInfo(settings_module.Appearance).@"enum".field_names.len == 3);

    if (byte > @backingInt(settings_module.Appearance.dark)) return error.ChoiceInvalid;

    store.appearance = @fromBackingInt(byte);

    assert(@backingInt(store.appearance) == byte);

    return .{ .save = true };
}

fn palette_apply(store: *Store, choice: *const Choice) Error!Outcome {
    assert(choice.* == .palette_favorite or choice.* == .palette_recent);
    assert(settings_module.Palettes.len == 4);

    switch (choice.*) {
        .palette_favorite => |favorite| {
            const target = std.enums.fromInt(PaletteTarget, favorite.target) orelse {
                return error.ChoiceInvalid;
            };

            const on = snapshot_module.flag_of(favorite.on) orelse return error.ChoiceInvalid;
            const palette = store.palettes.getPtr(target);

            if (on) {
                if (!palette.favorite(favorite.color)) {
                    if (palette.favorites.full()) return error.ChoiceInvalid;
                }
            }

            palette.favorite_set(favorite.color, on);

            assert(palette.favorite(favorite.color) == on);
        },
        .palette_recent => |recent| {
            const target = std.enums.fromInt(PaletteTarget, recent.target) orelse {
                return error.ChoiceInvalid;
            };

            store.palettes.getPtr(target).recent_push(recent.color);
        },
        else => unreachable,
    }

    return .{ .save = true };
}

fn performance_overlay_apply(store: *Store, byte: u8) Error!Outcome {
    assert(store.profiles.count <= settings_module.profiles_max);

    store.performance_overlay = snapshot_module.flag_of(byte) orelse return error.ChoiceInvalid;

    assert(store.performance_overlay == (byte == 1));

    return .{ .save = true };
}

fn audio_apply(current: *Settings, choice: *const Choice) Error!Outcome {
    assert(current.strip.valid());
    assert(current.noise_removal_strength <= 1);

    switch (choice.*) {
        .echo_cancellation => |byte| {
            current.echo_cancellation = snapshot_module.flag_of(byte) orelse {
                return error.ChoiceInvalid;
            };
        },
        .noise => |byte| {
            current.noise_removal = snapshot_module.flag_of(byte) orelse {
                return error.ChoiceInvalid;
            };
        },
        .noise_strength => |percent| current.noise_removal_strength = try strength_of(percent),
        .preset => |value| {
            const preset = std.enums.fromInt(audio.Strip.Preset, value) orelse {
                return error.ChoiceInvalid;
            };

            current.strip = audio.Strip.controls_of(preset, audio.Strip.setup_of(current.strip));
        },
        .speaker => |byte| {
            current.speaker_noise_removal = snapshot_module.flag_of(byte) orelse {
                return error.ChoiceInvalid;
            };
        },
        .tune_control => |change| try tune_control_apply(current, change),
        .tune_preset => |value| {
            const preset = std.enums.fromInt(Tune.Preset, value) orelse {
                return error.ChoiceInvalid;
            };

            current.tune = Tune.controls_of(preset, Tune.setup_of(&current.tune));
        },
        .voice_control => |change| try voice_control_apply(current, change),
        .voice_conversion => |byte| {
            current.voice_conversion = snapshot_module.flag_of(byte) orelse {
                return error.ChoiceInvalid;
            };
        },
        .voice_isolation => |byte| {
            current.voice_isolation = snapshot_module.flag_of(byte) orelse {
                return error.ChoiceInvalid;
            };
        },
        .voice_preset => |value| {
            const preset = std.enums.fromInt(audio.Voice.Preset, value) orelse {
                return error.ChoiceInvalid;
            };

            current.voice = audio.Voice.controls_of(preset);
            current.voice_conversion = false;
        },
        else => unreachable,
    }

    return .{ .audio = true, .save = true };
}

fn voice_control_apply(current: *Settings, change: snapshot_module.VoiceChange) Error!void {
    assert(@sizeOf(@TypeOf(change)) == 2);
    assert(current.voice.valid());

    const control = std.enums.fromInt(audio.Voice.Control, change.control) orelse {
        return error.ChoiceInvalid;
    };

    const range = audio.Voice.range_of(control);

    if (change.value < range.minimum) return error.ChoiceInvalid;
    if (change.value > range.maximum) return error.ChoiceInvalid;

    current.voice.set(control, change.value);

    assert(current.voice.valid());
}

fn tune_control_apply(current: *Settings, change: snapshot_module.TuneChange) Error!void {
    assert(@sizeOf(@TypeOf(change)) == 4);
    assert(current.tune.valid());

    const control = std.enums.fromInt(Tune.Control, change.control) orelse {
        return error.ChoiceInvalid;
    };

    const range = Tune.range_of(control);

    if (change.value < range.minimum) return error.ChoiceInvalid;
    if (change.value > range.maximum) return error.ChoiceInvalid;

    current.tune.set(control, change.value);

    if (control == .correction_key) current.tune.correction.key_detection = false;

    assert(current.tune.valid());
}

fn resolution_apply(current: *Settings, index: u32, context: *const Context) Error!Outcome {
    assert(context.resolutions.len <= snapshot_module.resolutions_max);
    assert(settings_module.resolution_valid(current.resolution));

    if (index >= context.resolutions.len) return error.ChoiceInvalid;

    current.resolution = context.resolutions[index];

    return .{ .reconfigure = true, .save = true };
}

fn camera_apply(current: *Settings, index: u32, context: *const Context) Error!Outcome {
    assert(context.cameras.len <= snapshot_module.cameras_max);
    assert(current.camera.count() <= settings_module.name_bytes_max);

    if (index >= context.cameras.len) return error.ChoiceInvalid;

    const name = context.cameras[index];

    current.camera.set(name) catch return error.ChoiceInvalid;

    return .{ .reconfigure = true, .save = true };
}

fn color_apply(current: *Settings, color: [3]u8) Outcome {
    assert(color.len == 3);
    assert(current.color.len == 3);

    current.color = color;

    return .{ .effects = true, .save = true };
}

fn face_apply(current: *Settings, toggle: snapshot_module.FaceToggle) Error!Outcome {
    assert(@sizeOf(@TypeOf(toggle)) == 2);
    assert(@typeInfo(settings_module.FaceEffect).@"enum".field_names.len == 1);
    assert(@sizeOf(@TypeOf(current.face)) == 1);

    const effect = std.enums.fromInt(settings_module.FaceEffect, toggle.effect) orelse {
        return error.ChoiceInvalid;
    };

    const on = snapshot_module.flag_of(toggle.on) orelse return error.ChoiceInvalid;

    current.face.set(effect, on);

    return .{ .effects = true, .save = true };
}

fn picture_apply(current: *Settings, choice: *const Choice) Error!Outcome {
    assert(choice.* == .letterbox or choice.* == .look or choice.* == .mirror);
    assert(@backingInt(current.look) < Grade.look_count);

    switch (choice.*) {
        .letterbox => |byte| {
            current.letterbox = snapshot_module.flag_of(byte) orelse return error.ChoiceInvalid;
        },
        .look => |value| {
            current.look = std.enums.fromInt(Grade.Look, value) orelse return error.ChoiceInvalid;
        },
        .mirror => |byte| {
            current.mirror = snapshot_module.flag_of(byte) orelse return error.ChoiceInvalid;
        },
        else => unreachable,
    }

    return .{ .effects = true, .save = true };
}

fn style_apply(current: *Settings, choice: *const Choice) Error!Outcome {
    assert(choice.* == .glasses or choice.* == .hat or choice.* == .lips);
    assert(@backingInt(current.style.hat) <= @backingInt(Face.Style.Hat.party));

    switch (choice.*) {
        .glasses => |value| {
            current.style.glasses = std.enums.fromInt(Face.Style.Glasses, value) orelse {
                return error.ChoiceInvalid;
            };
        },
        .hat => |value| {
            current.style.hat = std.enums.fromInt(Face.Style.Hat, value) orelse {
                return error.ChoiceInvalid;
            };
        },
        .lips => |lips| {
            const on = snapshot_module.flag_of(lips.on) orelse return error.ChoiceInvalid;

            current.style.lips = if (on) lips.color else null;
        },
        else => unreachable,
    }

    return .{ .effects = true, .save = true };
}

fn recolor_apply(current: *Settings, choice: *const Choice) Error!Outcome {
    assert(choice.* == .clothes or choice.* == .hair);
    assert(current.blur_strength <= 1);

    switch (choice.*) {
        .clothes => |swatch| {
            const on = snapshot_module.flag_of(swatch.on) orelse return error.ChoiceInvalid;

            current.clothes = if (on) swatch.color else null;
        },
        .hair => |swatch| {
            const on = snapshot_module.flag_of(swatch.on) orelse return error.ChoiceInvalid;

            current.hair = if (on) swatch.color else null;
        },
        else => unreachable,
    }

    return .{ .effects = true, .save = true };
}

fn reactions_apply(current: *Settings, choice: *const Choice) Error!Outcome {
    assert(choice.* == .reactions or choice.* == .trigger);
    assert(current.reactions.triggers.values.len == std.enums.values(Reactions.Kind).len);

    switch (choice.*) {
        .reactions => |byte| {
            current.reactions.enabled = snapshot_module.flag_of(byte) orelse {
                return error.ChoiceInvalid;
            };
        },
        .trigger => |change| {
            const kind = std.enums.fromInt(Reactions.Kind, change.kind) orelse {
                return error.ChoiceInvalid;
            };

            const trigger = std.enums.fromInt(Reactions.Trigger, change.trigger) orelse {
                return error.ChoiceInvalid;
            };

            current.reactions.triggers.set(kind, trigger);
        },
        else => unreachable,
    }

    return .{ .effects = true, .save = true };
}

fn avatar_apply(current: *Settings, choice: *const Choice) Error!Outcome {
    assert(choice.* == .avatar or choice.* == .avatar_image or choice.* == .avatar_photo);
    assert(current.avatar_image.count() <= settings_module.path_bytes_max);

    switch (choice.*) {
        .avatar => |value| {
            current.avatar = std.enums.fromInt(Face.Avatar.Kind, value) orelse {
                return error.ChoiceInvalid;
            };
        },
        .avatar_image => |*path| {
            if (!snapshot_module.text_valid(settings_module.Path, path)) return error.ChoiceInvalid;
            if (path.count() == 0) return error.ChoiceInvalid;

            current.avatar_image = path.*;
            current.avatar = .image;
        },
        .avatar_photo => |*path| {
            if (!snapshot_module.text_valid(settings_module.Path, path)) return error.ChoiceInvalid;
            if (path.count() == 0) return error.ChoiceInvalid;

            current.avatar_photo = path.*;
            current.avatar = .portrait;
        },
        else => unreachable,
    }

    return .{ .effects = true, .save = true };
}

fn image_apply(current: *Settings, path: *const settings_module.Path) Error!Outcome {
    assert(settings_module.Path.capacity_max == settings_module.path_bytes_max);
    assert(current.image.count() <= settings_module.path_bytes_max);

    if (!snapshot_module.text_valid(settings_module.Path, path)) return error.ChoiceInvalid;
    if (path.count() == 0) return error.ChoiceInvalid;

    current.image = path.*;
    current.background = .image;

    return .{ .effects = true, .save = true };
}

fn voice_clip_apply(
    current: *Settings,
    pick: snapshot_module.ClipPick,
    clips: *const ClipLibrary,
) Error!Outcome {
    assert(clips.count <= ClipLibrary.clips_max);
    assert(current.voice_clip.count() <= ClipLibrary.name_bytes_max);

    if (pick.generation != clips.generation) return error.ChoiceStale;
    if (pick.index >= clips.count) return error.ChoiceInvalid;

    current.voice_clip = clips.entries[pick.index].name;

    assert(clips.find(current.voice_clip.slice()) == pick.index);

    return .{ .save = true, .voice_clip = true };
}

fn profile_apply(store: *Store, index: u32) Error!Outcome {
    assert(store.profiles.count <= settings_module.profiles_max);
    assert(settings_module.profiles_max > 0);

    if (index >= store.profiles.count) return error.ChoiceInvalid;

    store.current = store.profiles.get(index).settings;

    return .all;
}

fn profile_delete(store: *Store, index: u32) Error!Outcome {
    assert(store.profiles.count <= settings_module.profiles_max);
    assert(settings_module.profiles_max > 0);

    if (index >= store.profiles.count) return error.ChoiceInvalid;

    var name: settings_module.Name = store.profiles.get(index).name;

    try store.profile_delete(name.slice());

    return .{ .save = true };
}

fn profile_save(store: *Store, name: *const settings_module.Name) Error!Outcome {
    assert(store.profiles.count <= settings_module.profiles_max);
    assert(settings_module.Name.capacity_max == settings_module.name_bytes_max);

    if (!snapshot_module.text_valid(settings_module.Name, name)) return error.ChoiceInvalid;

    try store.profile_save(name.slice());

    return .{ .save = true };
}

fn strength_of(percent: u32) Error!f32 {
    assert(percent_max == 100);

    if (percent > percent_max) return error.ChoiceInvalid;

    const value: f32 = @floatFromInt(percent);
    const result = value / percent_max;

    assert(result <= 1);

    return result;
}

fn unit_color_of(bytes: [3]u8) [3]f32 {
    assert(bytes.len == 3);
    assert(@sizeOf([3]f32) == 12);

    var result: [3]f32 = undefined;

    for (&result, bytes) |*level, byte| {
        const value: f32 = @floatFromInt(byte);

        level.* = value / 255;
    }

    assert(result[0] <= 1);
    assert(result[2] >= 0);

    return result;
}

pub fn effects_settings_of(settings: *const Settings) Effects.Settings {
    assert(settings.blur_strength >= 0);
    assert(settings.blur_strength <= 1);

    var result: Effects.Settings = .{
        .avatar_image = .empty,
        .avatar_photo = .empty,
        .background = settings.background,
        .blur_strength = settings.blur_strength,
        .clothes = if (settings.clothes) |bytes| unit_color_of(bytes) else null,
        .color = undefined,
        .depth = settings.depth,
        .face = Face.settings_default,
        .hair = if (settings.hair) |bytes| unit_color_of(bytes) else null,
        .image = .empty,
        .letterbox = settings.letterbox,
        .look = settings.look,
        .mirror = settings.mirror,
        .reactions = settings.reactions,
        .subject_only = settings.subject_only,
    };

    result.face.auto_frame = settings.face.auto_frame;
    result.face.avatar = settings.avatar;
    result.face.expressions = settings.reactions.needs(.face);
    result.face.skin_smoothing_strength = settings.skin_smoothing_strength;
    result.face.style = settings.style;

    for (&result.color, settings.color) |*level, byte| {
        const value: f32 = @floatFromInt(byte);

        level.* = value / 255;
    }

    result.image.set(settings.image.slice()) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    result.avatar_image.set(settings.avatar_image.slice()) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    result.avatar_photo.set(settings.avatar_photo.slice()) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    assert(result.image.count() == settings.image.count());
    assert(result.avatar_image.count() == settings.avatar_image.count());
    assert(result.avatar_photo.count() == settings.avatar_photo.count());

    return result;
}

pub fn audio_settings_of(settings: *const Settings) audio.pipeline.Settings {
    assert(settings.noise_removal_strength >= 0);
    assert(settings.noise_removal_strength <= 1);

    const result: audio.pipeline.Settings = .{
        .echo_cancellation = settings.echo_cancellation,
        .noise_removal = settings.noise_removal,
        .noise_removal_percent = settings_module.percent_of(settings.noise_removal_strength),
        .speaker_noise_removal = settings.speaker_noise_removal,
        .voice_conversion = settings.voice_conversion,
        .voice_isolation = settings.voice_isolation,
    };

    assert(result.valid());

    return result;
}

const testing = std.testing;

const cameras_sample = [_][]const u8{ "Anker PowerConf C200", "Integrated Camera" };

const resolutions_sample = [_]pipeline.Extent{
    .{ .height = 1080, .width = 1920 },
    .{ .height = 720, .width = 1280 },
};

const context_sample: Context = .{
    .cameras = &cameras_sample,
    .clips = &ClipLibrary.empty,
    .resolutions = &resolutions_sample,
};

const choices_refused = [_]Choice{
    .{ .blur = 101 },
    .{ .skin_smoothing = 101 },
    .{ .camera = 2 },
    .{ .resolution = 2 },
    .{ .mirror = 2 },
    .{ .letterbox = 2 },
    .{ .look = Grade.look_count },
    .{ .subject_only = 2 },
    .{ .noise = 7 },
    .{ .speaker = 255 },
    .{ .background = 9 },
    .{ .tune_preset = 200 },
    .{ .voice_preset = 200 },
    .{ .voice_conversion = 2 },
    .{ .voice_control = .{ .control = 6, .value = 0 } },
    .{ .voice_control = .{ .control = @backingInt(audio.Voice.Control.pitch), .value = 13 } },
    .{ .voice_control = .{ .control = @backingInt(audio.Voice.Control.echo), .value = -1 } },
    .{ .voice_control = .{ .control = @backingInt(audio.Voice.Control.robot), .value = 101 } },
    .{ .profile_apply = 0 },
    .{ .profile_delete = 0 },
    .{ .face = .{ .effect = std.enums.values(settings_module.FaceEffect).len, .on = 1 } },
    .{ .face = .{ .effect = 0, .on = 2 } },
    .{ .glasses = 4 },
    .{ .hat = 4 },
    .{ .avatar = 4 },
    .{ .lips = .{ .color = .{ 1, 2, 3 }, .on = 2 } },
    .{ .hair = .{ .color = .{ 1, 2, 3 }, .on = 2 } },
    .{ .clothes = .{ .color = .{ 1, 2, 3 }, .on = 3 } },
    .{ .noise_strength = 101 },
    .{ .preset = std.enums.values(audio.Strip.Preset).len },
    .{ .reactions = 2 },
    .{ .appearance = 3 },
    .{ .performance_overlay = 2 },
    .{ .palette_favorite = .{ .color = .{ 1, 2, 3 }, .on = 2, .target = 0 } },
    .{ .palette_favorite = .{ .color = .{ 1, 2, 3 }, .on = 1, .target = 4 } },
    .{ .palette_recent = .{ .color = .{ 1, 2, 3 }, .target = 4 } },
    .{ .trigger = .{ .kind = std.enums.values(Reactions.Kind).len, .trigger = 0 } },
    .{ .trigger = .{ .kind = 0, .trigger = std.enums.values(Reactions.Trigger).len } },
};

test "each choice changes its setting and names the subsystems to tell" {
    var store: Store = .empty;

    const blur = try apply(&store, &.{ .blur = 35 }, &context_sample);

    try testing.expectApproxEqAbs(@as(f32, 0.35), store.current.blur_strength, 1e-6);
    try testing.expect(blur.effects);
    try testing.expect(!blur.audio);

    const smoothing = try apply(&store, &.{ .skin_smoothing = 80 }, &context_sample);

    try testing.expectApproxEqAbs(@as(f32, 0.8), store.current.skin_smoothing_strength, 1e-6);
    try testing.expect(smoothing.effects);
    try testing.expect(smoothing.save);

    const camera = try apply(&store, &.{ .camera = 1 }, &context_sample);

    try testing.expectEqualStrings("Integrated Camera", store.current.camera.slice());
    try testing.expect(camera.reconfigure);

    _ = try apply(&store, &.{ .resolution = 0 }, &context_sample);

    try testing.expectEqual(@as(u32, 1920), store.current.resolution.width);

    const voice = try apply(
        &store,
        &.{ .voice_preset = @backingInt(audio.Voice.Preset.robot) },
        &context_sample,
    );

    try testing.expectEqual(audio.Voice.controls_of(.robot), store.current.voice);
    try testing.expect(voice.audio);
    try testing.expect(voice.save);

    const green: [3]u8 = .{ 0x00, 0xb1, 0x40 };
    const color = try apply(&store, &.{ .color = green }, &context_sample);

    try testing.expectEqual(green, store.current.color);
    try testing.expect(color.effects);
    try testing.expect(color.save);
    try testing.expect(!color.reconfigure);

    const tinted = effects_settings_of(&store.current);

    try testing.expectEqual(@as(f32, 0), tinted.color[0]);
    try testing.expectApproxEqAbs(@as(f32, 0x40) / 255, tinted.color[2], 1e-6);

    const dismiss = try apply(&store, &.{ .dismiss = 4 }, &context_sample);

    try testing.expect(dismiss.dismiss);
    try testing.expect(!dismiss.save);

    const auto_frame = @backingInt(settings_module.FaceEffect.auto_frame);
    const toggle: Choice = .{ .face = .{ .effect = auto_frame, .on = 1 } };
    const face = try apply(&store, &toggle, &context_sample);

    try testing.expect(face.effects);
    try testing.expect(face.save);
    try testing.expect(!face.audio);

    const expected: settings_module.FaceEffects = .{ .auto_frame = true };

    try testing.expectEqual(expected, store.current.face);
}

test "a hat, glasses, and lips reach the effects settings, and lips switch off" {
    var store: Store = .empty;

    const crown = @backingInt(Face.Style.Hat.crown);
    const square = @backingInt(Face.Style.Glasses.square);
    const hat = try apply(&store, &.{ .hat = crown }, &context_sample);
    const glasses = try apply(&store, &.{ .glasses = square }, &context_sample);
    const red: [3]u8 = .{ 0xb0, 0x15, 0x3a };
    const lips = try apply(&store, &.{ .lips = .{ .color = red, .on = 1 } }, &context_sample);
    const style = effects_settings_of(&store.current).face.style;

    try testing.expect(hat.effects);
    try testing.expect(glasses.save);
    try testing.expect(lips.save);
    try testing.expect(!lips.audio);
    try testing.expectEqual(Face.Style.Hat.crown, style.hat);
    try testing.expectEqual(Face.Style.Glasses.square, style.glasses);
    try testing.expectEqual(@as(?[3]u8, red), style.lips);

    _ = try apply(&store, &.{ .lips = .{ .color = red, .on = 0 } }, &context_sample);

    try testing.expectEqual(@as(?[3]u8, null), store.current.style.lips);
}

test "Depth switches on and off and reaches the effects settings" {
    var store: Store = .empty;

    const on = try apply(&store, &.{ .depth = 1 }, &context_sample);

    try testing.expect(on.effects);
    try testing.expect(on.save);
    try testing.expect(!on.audio);
    try testing.expect(effects_settings_of(&store.current).depth);

    _ = try apply(&store, &.{ .depth = 0 }, &context_sample);

    try testing.expect(!effects_settings_of(&store.current).depth);
    try testing.expectError(error.ChoiceInvalid, apply(&store, &.{ .depth = 2 }, &context_sample));
}

test "Only me switches on and off and reaches the effects settings" {
    var store: Store = .empty;

    const on = try apply(&store, &.{ .subject_only = 1 }, &context_sample);

    try testing.expect(on.effects);
    try testing.expect(on.save);
    try testing.expect(!on.audio);
    try testing.expect(effects_settings_of(&store.current).subject_only);

    _ = try apply(&store, &.{ .subject_only = 0 }, &context_sample);

    try testing.expect(!effects_settings_of(&store.current).subject_only);
}

test "a look and the letterbox reach the effects settings and switch back off" {
    var store: Store = .empty;

    const film = try apply(&store, &.{ .look = @backingInt(Grade.Look.film) }, &context_sample);
    const boxed = try apply(&store, &.{ .letterbox = 1 }, &context_sample);
    const settings = effects_settings_of(&store.current);

    try testing.expect(film.effects);
    try testing.expect(film.save);
    try testing.expect(!film.reconfigure);
    try testing.expect(boxed.effects);
    try testing.expectEqual(Grade.Look.film, settings.look);
    try testing.expect(settings.letterbox);

    _ = try apply(&store, &.{ .look = @backingInt(Grade.Look.none) }, &context_sample);
    _ = try apply(&store, &.{ .letterbox = 0 }, &context_sample);

    try testing.expectEqual(Grade.Look.none, effects_settings_of(&store.current).look);
    try testing.expect(!effects_settings_of(&store.current).letterbox);
}

test "hair and clothes colours reach the effects settings as unit colours, and switch off" {
    var store: Store = .empty;

    const purple: [3]u8 = .{ 0x66, 0x00, 0xcc };
    const hair = try apply(&store, &.{ .hair = .{ .color = purple, .on = 1 } }, &context_sample);
    const blue: [3]u8 = .{ 0x00, 0x33, 0xff };

    const clothes = try apply(
        &store,
        &.{ .clothes = .{ .color = blue, .on = 1 } },
        &context_sample,
    );

    const effects = effects_settings_of(&store.current);

    try testing.expect(hair.effects);
    try testing.expect(hair.save);
    try testing.expect(!clothes.audio);
    try testing.expectEqual(@as(?[3]u8, purple), store.current.hair);
    try testing.expectApproxEqAbs(@as(f32, 0x66) / 255, effects.hair.?[0], 1e-6);
    try testing.expectEqual(@as(f32, 1), effects.clothes.?[2]);
    try testing.expectEqual(@as(f32, 0), effects.clothes.?[0]);

    _ = try apply(&store, &.{ .hair = .{ .color = purple, .on = 0 } }, &context_sample);

    try testing.expectEqual(@as(?[3]u8, null), store.current.hair);
    try testing.expectEqual(@as(?[3]f32, null), effects_settings_of(&store.current).hair);
    try testing.expectEqual(@as(?[3]u8, blue), store.current.clothes);
}

test "out of range indexes, flags, and enums are refused without a change" {
    var store: Store = .empty;
    const before = store.current;

    for (choices_refused) |choice| {
        try testing.expectError(error.ChoiceInvalid, apply(&store, &choice, &context_sample));
    }

    try testing.expectEqual(before.blur_strength, store.current.blur_strength);
    try testing.expectEqual(before.skin_smoothing_strength, store.current.skin_smoothing_strength);
    try testing.expectEqual(before.mirror, store.current.mirror);
    try testing.expectEqual(before.letterbox, store.current.letterbox);
    try testing.expectEqual(before.look, store.current.look);
    try testing.expectEqual(before.background, store.current.background);
    try testing.expectEqual(before.face, store.current.face);
    try testing.expectEqual(before.style, store.current.style);
    try testing.expectEqual(before.avatar, store.current.avatar);
    try testing.expectEqual(before.noise_removal_strength, store.current.noise_removal_strength);
    try testing.expectEqual(before.strip, store.current.strip);
    try testing.expectEqual(before.reactions, store.current.reactions);
    try testing.expectEqual(before.voice, store.current.voice);
    try testing.expectEqual(before.voice_conversion, store.current.voice_conversion);
    try testing.expect(store.performance_overlay);

    for (std.enums.values(PaletteTarget)) |target| {
        const expected = settings_module.palettes_default.get(target);
        const actual = store.palettes.get(target);

        try testing.expectEqualSlices([3]u8, expected.favorites.slice(), actual.favorites.slice());
        try testing.expectEqualSlices([3]u8, expected.recents.slice(), actual.recents.slice());
    }
}

test "palette choices are saved, touch no effect, and refuse a seventh favorite" {
    var store: Store = .empty;
    const lips = @backingInt(PaletteTarget.lips);

    for (0..settings_module.swatches_max) |index| {
        const shade: u8 = @intCast(index);

        const outcome = try apply(
            &store,
            &.{ .palette_favorite = .{
                .color = .{ shade, shade, shade },
                .on = 1,
                .target = lips,
            } },
            &context_sample,
        );

        try testing.expect(outcome.save);
        try testing.expect(!outcome.effects);
        try testing.expect(!outcome.audio);
    }

    const seventh: Choice = .{ .palette_favorite = .{
        .color = .{ 9, 9, 9 },
        .on = 1,
        .target = lips,
    } };

    try testing.expectError(error.ChoiceInvalid, apply(&store, &seventh, &context_sample));

    const again: Choice = .{ .palette_favorite = .{
        .color = .{ 2, 2, 2 },
        .on = 1,
        .target = lips,
    } };

    _ = try apply(&store, &again, &context_sample);

    const palette = store.palettes.getPtrConst(.lips);

    try testing.expectEqual(settings_module.swatches_max, palette.favorites.count);

    const removed: Choice = .{ .palette_favorite = .{
        .color = .{ 2, 2, 2 },
        .on = 0,
        .target = lips,
    } };

    _ = try apply(&store, &removed, &context_sample);

    try testing.expect(!palette.favorite(.{ 2, 2, 2 }));
    try testing.expectEqual([3]u8{ 2, 2, 2 }, palette.recents.get(0).*);

    const recent: Choice = .{ .palette_recent = .{
        .color = .{ 0x40, 0x50, 0x60 },
        .target = @backingInt(PaletteTarget.background),
    } };

    const pushed = try apply(&store, &recent, &context_sample);

    try testing.expect(pushed.save);
    try testing.expect(!pushed.effects);

    const newest = store.palettes.getPtrConst(.background).recents.get(0).*;

    try testing.expectEqual([3]u8{ 0x40, 0x50, 0x60 }, newest);
    try testing.expectEqual(Store.empty.current.color, store.current.color);
    try testing.expectEqual(Store.empty.current.style, store.current.style);
}

test "the performance overlay switch is saved and touches no effect" {
    var store: Store = .empty;
    const before = store.current;
    const off = try apply(&store, &.{ .performance_overlay = 0 }, &context_sample);

    try testing.expect(off.save);
    try testing.expect(!off.audio);
    try testing.expect(!off.effects);
    try testing.expect(!off.reconfigure);
    try testing.expectEqual(before.mirror, store.current.mirror);
    try testing.expectEqual(before.look, store.current.look);
    try testing.expectEqual(before.background, store.current.background);
    try testing.expectEqual(before.voice_conversion, store.current.voice_conversion);
    try testing.expect(!store.performance_overlay);

    const on = try apply(&store, &.{ .performance_overlay = 1 }, &context_sample);

    try testing.expect(store.performance_overlay);
    try testing.expect(on.save);
}

test "the appearance choice is saved and touches no effect" {
    var store: Store = .empty;
    const before = store.current;

    const light = try apply(
        &store,
        &.{ .appearance = @backingInt(settings_module.Appearance.light) },
        &context_sample,
    );

    try testing.expect(light.save);
    try testing.expect(!light.audio);
    try testing.expect(!light.effects);
    try testing.expect(!light.reconfigure);
    try testing.expectEqual(before.mirror, store.current.mirror);
    try testing.expectEqual(settings_module.Appearance.light, store.appearance);

    const dark = try apply(
        &store,
        &.{ .appearance = @backingInt(settings_module.Appearance.dark) },
        &context_sample,
    );

    try testing.expect(dark.save);
    try testing.expectEqual(settings_module.Appearance.dark, store.appearance);
}

test "reactions switch, a trigger moves, and the face reads expressions only for a trigger" {
    var store: Store = .empty;

    const smile = @backingInt(Reactions.Trigger.smile);
    const laugh = @backingInt(Reactions.Kind.laugh);
    const change: Choice = .{ .trigger = .{ .kind = laugh, .trigger = smile } };
    const moved = try apply(&store, &change, &context_sample);

    try testing.expect(moved.effects);
    try testing.expect(moved.save);
    try testing.expect(!moved.audio);
    try testing.expectEqual(Reactions.Trigger.smile, store.current.reactions.triggers.get(.laugh));
    try testing.expect(!effects_settings_of(&store.current).face.expressions);

    const on = try apply(&store, &.{ .reactions = 1 }, &context_sample);
    const settings = effects_settings_of(&store.current);

    try testing.expect(on.effects);
    try testing.expect(settings.reactions.enabled);
    try testing.expect(settings.face.expressions);
    try testing.expect(settings.face.active());

    const none = @backingInt(Reactions.Trigger.none);

    _ = try apply(&store, &.{ .trigger = .{ .kind = laugh, .trigger = none } }, &context_sample);

    try testing.expect(!effects_settings_of(&store.current).face.expressions);
    try testing.expect(effects_settings_of(&store.current).reactions.enabled);

    _ = try apply(&store, &.{ .reactions = 0 }, &context_sample);

    try testing.expect(!effects_settings_of(&store.current).reactions.enabled);
}

test "the strength reaches the audio settings, and a preset sets the strip" {
    var store: Store = .empty;

    const strength = try apply(&store, &.{ .noise_strength = 35 }, &context_sample);

    try testing.expect(strength.audio);
    try testing.expect(strength.save);
    try testing.expect(!strength.effects);
    try testing.expectEqual(@as(u7, 35), audio_settings_of(&store.current).noise_removal_percent);

    const podcast = @backingInt(audio.Strip.Preset.podcast);
    const preset = try apply(&store, &.{ .preset = podcast }, &context_sample);
    const podcast_controls = audio.Strip.controls_of(.podcast, audio.Strip.setup_of(.neutral));
    const found = audio.Strip.preset_of(store.current.strip);

    try testing.expect(preset.audio);
    try testing.expectEqual(podcast_controls, store.current.strip);
    try testing.expectEqual(@as(?audio.Strip.Preset, .podcast), found);
}

test "a strip preset sets every sound control and keeps the microphone you described" {
    var store: Store = .empty;

    const headset: audio.Strip.Setup = .{
        .low_cut = true,
        .model = .headset,
        .proximity_percent = 70,
    };

    store.current.strip.set(.microphone_source, @backingInt(headset.model));
    store.current.strip.set(.microphone_source_low_cut, @intFromBool(headset.low_cut));
    store.current.strip.set(.microphone_source_proximity, headset.proximity_percent);

    const podcast = @backingInt(audio.Strip.Preset.podcast);
    const outcome = try apply(&store, &.{ .preset = podcast }, &context_sample);
    const found = audio.Strip.preset_of(store.current.strip);

    try testing.expect(outcome.audio);
    try testing.expect(outcome.save);
    try testing.expectEqual(headset, audio.Strip.setup_of(store.current.strip));
    try testing.expectEqual(audio.Strip.controls_of(.podcast, headset), store.current.strip);
    try testing.expectEqual(@as(?audio.Strip.Preset, .podcast), found);

    const none = @backingInt(audio.Strip.Preset.none);

    _ = try apply(&store, &.{ .preset = none }, &context_sample);

    const cleared = audio.Strip.preset_of(store.current.strip);

    try testing.expectEqual(headset, audio.Strip.setup_of(store.current.strip));
    try testing.expectEqual(@as(?audio.Strip.Preset, .none), cleared);
}

test "a tune preset sets every sound control and keeps the input setup" {
    var store: Store = .empty;

    const deep: snapshot_module.TuneChange = .{
        .control = @backingInt(Tune.Control.correction_input),
        .value = @backingInt(Tune.Input.low_male),
    };

    _ = try apply(&store, &.{ .tune_control = deep }, &context_sample);

    const choir = @backingInt(Tune.Preset.choir);
    const outcome = try apply(&store, &.{ .tune_preset = choir }, &context_sample);
    const setup = Tune.setup_of(&store.current.tune);
    const found = Tune.preset_of(&store.current.tune);

    try testing.expect(outcome.audio);
    try testing.expect(outcome.save);
    try testing.expectEqual(Tune.Input.low_male, setup.input);
    try testing.expectEqual(Tune.controls_of(.choir, setup), store.current.tune);
    try testing.expectEqual(@as(?Tune.Preset, .choir), found);

    const none = @backingInt(Tune.Preset.none);

    _ = try apply(&store, &.{ .tune_preset = none }, &context_sample);

    try testing.expect(!store.current.tune.active());
    try testing.expectEqual(Tune.Input.low_male, store.current.tune.correction.input);
}

test "a tune control moves one value across its whole range and turns the stage on" {
    var store: Store = .empty;

    for (std.enums.values(Tune.Control)) |control| {
        const range = Tune.range_of(control);

        for ([_]i32{ range.minimum, range.maximum }) |value| {
            const change: snapshot_module.TuneChange = .{
                .control = @backingInt(control),
                .value = @intCast(value),
            };

            const outcome = try apply(&store, &.{ .tune_control = change }, &context_sample);

            try testing.expect(outcome.audio);
            try testing.expect(outcome.save);
            try testing.expectEqual(value, store.current.tune.get(control));
        }
    }

    try testing.expect(store.current.tune.correction.enabled);
    try testing.expect(store.current.tune.active());

    const detection = @backingInt(Tune.Control.correction_key_detection);
    const auto: snapshot_module.TuneChange = .{ .control = detection, .value = 1 };

    _ = try apply(&store, &.{ .tune_control = auto }, &context_sample);

    try testing.expect(store.current.tune.correction.key_detection);

    const manual: snapshot_module.TuneChange = .{
        .control = @backingInt(Tune.Control.correction_key),
        .value = 7,
    };

    _ = try apply(&store, &.{ .tune_control = manual }, &context_sample);

    try testing.expect(!store.current.tune.correction.key_detection);
    try testing.expectEqual(Tune.Key.g_natural, store.current.tune.correction.key);

    const settled = store.current;
    const key = @backingInt(Tune.Control.correction_key);
    const past: u8 = @intCast(std.enums.values(Tune.Control).len);
    const removed = @backingInt(Tune.Control.tuning_removed);
    const retune = @backingInt(Tune.Control.correction_retune_ms);

    const refused = [_]snapshot_module.TuneChange{
        .{ .control = past, .value = 0 },
        .{ .control = retune, .value = 401 },
        .{ .control = key, .value = 12 },
        .{ .control = removed, .value = -1 },
    };

    for (refused) |change| {
        const result = apply(&store, &.{ .tune_control = change }, &context_sample);

        try testing.expectError(error.ChoiceInvalid, result);
        try testing.expectEqual(settled.tune, store.current.tune);
    }
}

test "a voice preset sets every control and leaves Disguise, and a control moves one value" {
    var store: Store = .empty;

    _ = try apply(&store, &.{ .voice_conversion = 1 }, &context_sample);

    try testing.expect(store.current.voice_conversion);
    try testing.expect(audio_settings_of(&store.current).voice_conversion);

    const cave = @backingInt(audio.Voice.Preset.cave);
    const preset = try apply(&store, &.{ .voice_preset = cave }, &context_sample);

    try testing.expect(preset.audio);
    try testing.expect(preset.save);
    try testing.expect(!store.current.voice_conversion);
    try testing.expectEqual(audio.Voice.controls_of(.cave), store.current.voice);

    for (std.enums.values(audio.Voice.Control)) |control| {
        const range = audio.Voice.range_of(control);

        for ([_]i32{ range.minimum, range.maximum }) |value| {
            const change: snapshot_module.VoiceChange = .{
                .control = @backingInt(control),
                .value = @intCast(value),
            };

            const outcome = try apply(&store, &.{ .voice_control = change }, &context_sample);

            try testing.expect(outcome.audio);
            try testing.expectEqual(value, store.current.voice.get(control));
        }
    }

    const custom = audio.Voice.preset_of(store.current.voice);

    try testing.expectEqual(@as(?audio.Voice.Preset, null), custom);
}

test "an image choice switches the background to it, and a broken path is refused" {
    var store: Store = .empty;
    var path: settings_module.Path = .empty;

    try path.set("/home/someone/Pictures/office.png");

    const outcome = try apply(&store, &.{ .image = path }, &context_sample);

    try testing.expect(outcome.effects);
    try testing.expectEqual(Effects.Background.image, store.current.background);

    try testing.expectEqualStrings(
        "/home/someone/Pictures/office.png",
        store.current.image.slice(),
    );

    var broken: settings_module.Path = .empty;

    broken.array.count = 2;
    broken.array.buffer[0] = 0xFF;
    broken.array.buffer[1] = 0xFE;

    try testing.expectError(
        error.ChoiceInvalid,
        apply(&store, &.{ .image = broken }, &context_sample),
    );
}

test "a voice clip pick names the clip it shows, and a stale or missing pick is refused" {
    var library: ClipLibrary = .empty;
    const names = [_][]const u8{ "Bob Ross.wav", "cher.wav" };

    for (library.entries[0..names.len], names, 0..) |*entry, name, index| {
        entry.* = .{
            .group = 0,
            .inode = @intCast(index),
            .label = .empty,
            .modified = 0,
            .name = .empty,
            .size = 1,
        };

        try entry.name.set(name);

        ClipLibrary.label_of(name, &entry.label);
    }

    library.count = names.len;
    library.generation = 4;

    var context = context_sample;

    context.clips = &library;

    var store: Store = .empty;
    const pick: snapshot_module.ClipPick = .{ .generation = 4, .index = 1 };
    const outcome = try apply(&store, &.{ .voice_clip = pick }, &context);

    try testing.expect(outcome.voice_clip);
    try testing.expect(outcome.save);
    try testing.expect(!outcome.audio);
    try testing.expectEqualStrings("cher.wav", store.current.voice_clip.slice());

    const stale: snapshot_module.ClipPick = .{ .generation = 3, .index = 0 };
    const missing: snapshot_module.ClipPick = .{ .generation = 4, .index = 2 };

    const stale_choice: Choice = .{ .voice_clip = stale };
    const missing_choice: Choice = .{ .voice_clip = missing };

    try testing.expectError(error.ChoiceStale, apply(&store, &stale_choice, &context));
    try testing.expectError(error.ChoiceInvalid, apply(&store, &missing_choice, &context));
    try testing.expectEqualStrings("cher.wav", store.current.voice_clip.slice());

    const empty: snapshot_module.ClipPick = .{ .generation = 0, .index = 0 };

    try testing.expectError(
        error.ChoiceInvalid,
        apply(&store, &.{ .voice_clip = empty }, &context_sample),
    );
}

test "an avatar image choice switches the avatar to it, and the kind reaches the effects" {
    var store: Store = .empty;
    var path: settings_module.Path = .empty;

    try path.set("/home/someone/Pictures/bear.png");

    const chosen = try apply(&store, &.{ .avatar_image = path }, &context_sample);
    const effects = effects_settings_of(&store.current);

    try testing.expect(chosen.effects);
    try testing.expect(chosen.save);
    try testing.expectEqual(Face.Avatar.Kind.image, effects.face.avatar);
    try testing.expectEqualStrings("/home/someone/Pictures/bear.png", effects.avatar_image.slice());

    const character = @backingInt(Face.Avatar.Kind.character);

    _ = try apply(&store, &.{ .avatar = character }, &context_sample);

    const kind = effects_settings_of(&store.current).face.avatar;

    try testing.expectEqual(Face.Avatar.Kind.character, kind);
    try testing.expectEqualStrings(path.slice(), store.current.avatar_image.slice());

    const empty: settings_module.Path = .empty;

    try testing.expectError(
        error.ChoiceInvalid,
        apply(&store, &.{ .avatar_image = empty }, &context_sample),
    );

    try testing.expectEqual(Face.Avatar.Kind.character, store.current.avatar);
}

test "profiles save, apply, and delete through choices" {
    var store: Store = .empty;
    var name: settings_module.Name = .empty;

    try name.set("Meeting");

    store.current.mirror = true;

    _ = try apply(&store, &.{ .profile_save = name }, &context_sample);

    store.current.mirror = false;

    const applied = try apply(&store, &.{ .profile_apply = 0 }, &context_sample);

    try testing.expect(store.current.mirror);
    try testing.expect(applied.audio);
    try testing.expect(applied.reconfigure);

    _ = try apply(&store, &.{ .profile_delete = 0 }, &context_sample);

    try testing.expectEqual(@as(u32, 0), store.profiles.count);
}

test "the effects and audio settings carry the stored values" {
    var settings = Settings.default;

    settings.color = .{ 255, 0, 51 };
    settings.mirror = true;
    settings.voice_conversion = true;
    settings.face.set(.auto_frame, true);
    settings.skin_smoothing_strength = 0.3;

    try settings.image.set("/tmp/beach.jpg");

    const effects = effects_settings_of(&settings);
    const sound = audio_settings_of(&settings);

    try testing.expectEqual(@as(f32, 1), effects.color[0]);
    try testing.expectApproxEqAbs(@as(f32, 0.2), effects.color[2], 1e-6);
    try testing.expect(effects.mirror);
    try testing.expectEqualStrings("/tmp/beach.jpg", effects.image.slice());
    try testing.expect(sound.voice_conversion);
    try testing.expect(effects.face.auto_frame);
    try testing.expect(!effects.face.style.active());

    const zoom = Face.settings_default.auto_frame_zoom;

    try testing.expectEqual(zoom, effects.face.auto_frame_zoom);
    try testing.expectEqual(@as(f32, 0.3), effects.face.skin_smoothing_strength);
}
