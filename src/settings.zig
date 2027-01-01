const std = @import("std");

const bounded = @import("bounded");
const toml = @import("toml");
const Tune = @import("melos").Tune;

const ClipLibrary = @import("clip_library.zig");
const Effects = @import("effects.zig");
const Face = @import("face.zig");
const Grade = @import("grade.zig");
const Hand = @import("hand.zig");
const pipeline = @import("pipeline.zig");
const Reactions = @import("reactions.zig");
const Strip = @import("audio.zig").Strip;
const Voice = @import("audio.zig").Voice;

const assert = std.debug.assert;
const log = std.log.scoped(.settings);

pub const Settings = struct {
    avatar: Face.Avatar.Kind,
    avatar_image: Path,
    avatar_photo: Path,
    background: Effects.Background,
    blur_strength: f32,
    camera: Name,
    clothes: ?[3]u8,
    color: [3]u8,
    depth: bool,
    echo_cancellation: bool,
    face: FaceEffects,
    hair: ?[3]u8,
    image: Path,
    letterbox: bool,
    look: Grade.Look,
    mirror: bool,
    noise_removal: bool,
    noise_removal_strength: f32,
    output: Name,
    reactions: Reactions.Settings,
    resolution: pipeline.Extent,
    skin_smoothing_strength: f32,
    speaker_noise_removal: bool,
    strip: Strip.Controls,
    style: Face.Style,
    subject_only: bool,
    tune: Tune.Controls,
    voice: Voice.Controls,
    voice_clip: ClipLibrary.Name,
    voice_conversion: bool,
    voice_isolation: bool,

    pub const default: Settings = .{
        .avatar = .none,
        .avatar_image = .empty,
        .avatar_photo = .empty,
        .background = .blur,
        .blur_strength = 0.6,
        .camera = .empty,
        .clothes = null,
        .color = .{ 0x1c, 0x1e, 0x21 },
        .depth = false,
        .echo_cancellation = false,
        .face = .off,
        .hair = null,
        .image = .empty,
        .letterbox = false,
        .look = .none,
        .mirror = false,
        .noise_removal = true,
        .noise_removal_strength = 1,
        .output = .empty,
        .reactions = .default,
        .resolution = pipeline.target_default,
        .skin_smoothing_strength = 0,
        .speaker_noise_removal = false,
        .strip = .neutral,
        .style = .none,
        .subject_only = false,
        .tune = .neutral,
        .voice = .neutral,
        .voice_clip = .empty,
        .voice_conversion = false,
        .voice_isolation = false,
    };
};

pub const Appearance = enum(u8) {
    system = 0,
    light = 1,
    dark = 2,
};

pub const FaceEffect = enum(u8) {
    auto_frame = 0,
};

pub const FaceEffects = struct {
    auto_frame: bool,

    pub const off: FaceEffects = .{ .auto_frame = false };

    pub fn get(effects: *const FaceEffects, effect: FaceEffect) bool {
        assert(@backingInt(effect) <= @backingInt(FaceEffect.auto_frame));
        assert(@sizeOf(FaceEffects) == 1);

        return switch (effect) {
            .auto_frame => effects.auto_frame,
        };
    }

    pub fn set(effects: *FaceEffects, effect: FaceEffect, on: bool) void {
        assert(@backingInt(effect) <= @backingInt(FaceEffect.auto_frame));
        assert(@sizeOf(FaceEffects) == 1);

        switch (effect) {
            .auto_frame => effects.auto_frame = on,
        }

        assert(effects.get(effect) == on);
    }
};

pub const PaletteTarget = enum(u8) {
    background = 0,
    clothes = 1,
    hair = 2,
    lips = 3,
};

pub const Palette = struct {
    favorites: Swatches,
    recents: Swatches,

    pub const Shown = struct {
        colors: [swatches_max][3]u8,
        count: u32,
        favorites: u32,
    };

    pub fn of_presets(presets: *const [swatches_max][3]u8) Palette {
        assert(presets.len == swatches_max);
        assert(swatches_max > 0);

        var result: Palette = .{ .favorites = .empty, .recents = .empty };

        result.recents.push_slice_assume_capacity(presets);

        assert(result.valid());

        return result;
    }

    pub fn favorite(palette: *const Palette, color: [3]u8) bool {
        assert(palette.favorites.count <= swatches_max);
        assert(palette.recents.count <= swatches_max);

        assert(
            swatch_find(palette.favorites.slice(), color) == null or
                swatch_find(palette.recents.slice(), color) == null,
        );

        return swatch_find(palette.favorites.slice(), color) != null;
    }

    pub fn favorite_set(palette: *Palette, color: [3]u8, on: bool) void {
        assert(palette.valid());
        defer assert(palette.valid());
        defer assert(palette.favorite(color) == on);

        const index = swatch_find(palette.favorites.slice(), color);

        if (on) {
            if (index != null) return;

            assert(!palette.favorites.full());

            palette.favorites.push_slot_assume_capacity().* = color;

            if (swatch_find(palette.recents.slice(), color)) |recent| {
                swatch_remove(&palette.recents, recent);
            }

            return;
        }

        const found = index orelse return;

        swatch_remove(&palette.favorites, found);
        palette.recent_push(color);
    }

    pub fn recent_push(palette: *Palette, color: [3]u8) void {
        assert(palette.valid());
        defer assert(palette.valid());
        defer assert(palette.favorite(color) or std.mem.eql(u8, &palette.recents.get(0).*, &color));

        if (palette.favorite(color)) return;

        if (swatch_find(palette.recents.slice(), color)) |index| {
            swatch_remove(&palette.recents, index);
        } else {
            if (palette.recents.full()) palette.recents.truncate(swatches_max - 1);
        }

        palette.recents.push_slot_assume_capacity().* = color;

        const items = palette.recents.slice_mutable();

        std.mem.rotate([3]u8, items, items.len - 1);
    }

    pub fn shown(palette: *const Palette) Shown {
        assert(palette.valid());
        assert(palette.favorites.count <= swatches_max);

        var result: Shown = .{
            .colors = @splat(.{ 0, 0, 0 }),
            .count = 0,
            .favorites = palette.favorites.count,
        };

        for (palette.favorites.slice()) |color| {
            result.colors[result.count] = color;
            result.count += 1;
        }

        for (palette.recents.slice()) |color| {
            if (result.count == swatches_max) break;

            result.colors[result.count] = color;
            result.count += 1;
        }

        assert(result.count <= swatches_max);
        assert(result.favorites <= result.count);

        return result;
    }

    pub fn valid(palette: *const Palette) bool {
        assert(palette.favorites.count <= swatches_max);
        assert(palette.recents.count <= swatches_max);

        const favorites = palette.favorites.slice();
        const recents = palette.recents.slice();

        for (favorites, 0..) |color, index| {
            if (swatch_find(favorites[0..index], color) != null) return false;
            if (swatch_find(recents, color) != null) return false;
        }

        for (recents, 0..) |color, index| {
            if (swatch_find(recents[0..index], color) != null) return false;
        }

        return true;
    }
};

pub const Palettes = std.EnumArray(PaletteTarget, Palette);
pub const Swatches = bounded.ArrayType([3]u8, swatches_max);

pub const palette_presets = std.EnumArray(PaletteTarget, [swatches_max][3]u8).init(.{
    .background = .{
        .{ 0x1c, 0x1e, 0x21 },
        .{ 0x80, 0x85, 0x90 },
        .{ 0xf4, 0xf4, 0xf2 },
        .{ 0x1f, 0x2f, 0x4d },
        .{ 0x00, 0xb1, 0x40 },
        .{ 0x00, 0x47, 0xbb },
    },
    .clothes = .{
        .{ 0x1f, 0x29, 0x37 },
        .{ 0xf2, 0xf0, 0xea },
        .{ 0x8b, 0x1e, 0x2d },
        .{ 0x2e, 0x6b, 0x3f },
        .{ 0x2f, 0x5f, 0xa8 },
        .{ 0xd9, 0xa2, 0x3a },
    },
    .hair = .{
        .{ 0x3b, 0x2a, 0x20 },
        .{ 0xa0, 0x52, 0x2d },
        .{ 0xd8, 0xb2, 0x6e },
        .{ 0xb4, 0xb4, 0xb8 },
        .{ 0x6a, 0x2c, 0x91 },
        .{ 0x2f, 0x6f, 0xd6 },
    },
    .lips = .{
        .{ 0xc2, 0x5b, 0x6b },
        .{ 0xb0, 0x15, 0x3a },
        .{ 0x8a, 0x1c, 0x4a },
        .{ 0xe0, 0x65, 0x4f },
        .{ 0xa8, 0x69, 0x5c },
        .{ 0x5e, 0x2a, 0x4f },
    },
});

pub const palettes_default: Palettes = .init(.{
    .background = .of_presets(palette_presets.getPtrConst(.background)),
    .clothes = .of_presets(palette_presets.getPtrConst(.clothes)),
    .hair = .of_presets(palette_presets.getPtrConst(.hair)),
    .lips = .of_presets(palette_presets.getPtrConst(.lips)),
});

pub const Profile = struct {
    name: Name,
    settings: Settings,
};

pub const Store = struct {
    appearance: Appearance,
    clip_folder: ClipLibrary.Directory,
    current: Settings,
    gestures: Hand.Gesture.Centroids,
    palettes: Palettes,
    performance_overlay: bool,
    profiles: Profiles,

    pub const empty: Store = .{
        .appearance = .system,
        .clip_folder = .empty,
        .current = .default,
        .gestures = @splat(null),
        .palettes = palettes_default,
        .performance_overlay = true,
        .profiles = .empty,
    };

    pub fn profile_apply(store: *Store, name: []const u8) ProfileError!void {
        assert(store.profiles.count <= profiles_max);
        assert(name.len <= file_bytes_max);

        const index = store.profile_find(name) orelse return error.ProfileMissing;

        store.current = store.profiles.get(index).settings;

        assert(index < store.profiles.count);
    }

    pub fn profile_delete(store: *Store, name: []const u8) ProfileError!void {
        assert(store.profiles.count <= profiles_max);
        assert(name.len <= file_bytes_max);

        const index = store.profile_find(name) orelse return error.ProfileMissing;
        const count = store.profiles.count;
        const items = store.profiles.slice_mutable();

        std.mem.copyForwards(Profile, items[index .. count - 1], items[index + 1 .. count]);
        store.profiles.truncate(count - 1);

        assert(store.profiles.count + 1 == count);
    }

    pub fn profile_save(store: *Store, name: []const u8) ProfileError!void {
        assert(store.profiles.count <= profiles_max);
        assert(name.len <= file_bytes_max);

        if (!name_valid(name)) return error.NameInvalid;

        if (store.profile_find(name)) |index| {
            store.profiles.get_mutable(index).settings = store.current;

            return;
        }

        const profile = store.profiles.push_slot() catch return error.ProfilesExhausted;

        profile.name = .empty;

        profile.name.set(name) catch |err| switch (err) {
            error.Overflow => unreachable,
        };

        profile.settings = store.current;

        assert(store.profile_find(name) != null);
    }

    fn profile_find(store: *const Store, name: []const u8) ?u32 {
        assert(store.profiles.count <= profiles_max);
        assert(name.len <= file_bytes_max);

        for (store.profiles.slice(), 0..) |*profile, index| {
            if (std.mem.eql(u8, profile.name.slice(), name)) {
                assert(index < store.profiles.count);

                return @intCast(index);
            }
        }

        return null;
    }
};

pub const Scratch = struct {
    document: Document,
    region: [region_bytes]u8,
    source: [file_bytes_max]u8,
    staging: Store,
    text: [file_bytes_max]u8,
};

pub const DecodeError = error{SettingsMalformed};
pub const EncodeError = error{SettingsTooLarge};

pub const ProfileError = error{
    NameInvalid,
    ProfileMissing,
    ProfilesExhausted,
};

pub const Name = bounded.BufferType(name_bytes_max);
pub const Path = bounded.BufferType(path_bytes_max);
pub const Profiles = bounded.ArrayType(Profile, profiles_max);

const Document = toml.DocumentType(.{
    .line_count_max = null,
    .node_count_max = 4096,
    .text_bytes_max = file_bytes_max,
});

const Background = struct {
    blur_strength: f32 = Settings.default.blur_strength,
    color: []const u8 = &color_default,
    depth: bool = Settings.default.depth,
    effect: Effects.Background = Settings.default.background,
    image: []const u8 = "",
    subject_only: bool = Settings.default.subject_only,
};

const Camera = struct {
    device: []const u8 = "",
    height: u32 = Settings.default.resolution.height,
    letterbox: bool = Settings.default.letterbox,
    look: Grade.Look = Settings.default.look,
    mirror: bool = Settings.default.mirror,
    output: []const u8 = "",
    width: u32 = Settings.default.resolution.width,
};

const FaceSection = struct {
    auto_frame: bool = Settings.default.face.auto_frame,
    avatar: Face.Avatar.Kind = Settings.default.avatar,
    avatar_image: []const u8 = "",
    avatar_photo: []const u8 = "",
    clothes: []const u8 = "",
    glasses: Face.Style.Glasses = Settings.default.style.glasses,
    hair: []const u8 = "",
    hat: Face.Style.Hat = Settings.default.style.hat,
    lips: []const u8 = "",
    skin_smoothing_strength: f32 = Settings.default.skin_smoothing_strength,
};

const Microphone = struct {
    bass_db: i32 = strip_default.bass_db,
    ceiling_db: i32 = strip_default.ceiling_db,
    compression_strength: f32 = strength_of(strip_default.compression_percent),
    de_esser_attack_tenths: i32 = strip_default.de_esser_attack_tenths,
    de_esser_frequency_hundreds: i32 = strip_default.de_esser_frequency_hundreds,
    de_esser_ratio_tenths: i32 = strip_default.de_esser_ratio_tenths,
    de_esser_release_ms: i32 = strip_default.de_esser_release_ms,
    de_esser_threshold_db: i32 = strip_default.de_esser_threshold_db,
    echo_cancellation: bool = Settings.default.echo_cancellation,
    gain_db: i32 = strip_default.gain_db,
    gate_strength: f32 = strength_of(strip_default.gate_percent),
    leveler_strength: f32 = strength_of(strip_default.leveler_percent),
    microphone_source: Strip.Microphone.Model = strip_default.microphone_source,
    microphone_source_low_cut: bool = strip_default.microphone_source_low_cut,
    microphone_source_proximity_strength: f32 =
        strength_of(strip_default.microphone_source_proximity_percent),
    microphone_target: Strip.Microphone.Model = strip_default.microphone_target,
    microphone_target_low_cut: bool = strip_default.microphone_target_low_cut,
    microphone_target_proximity_strength: f32 =
        strength_of(strip_default.microphone_target_proximity_percent),
    noise_removal: bool = Settings.default.noise_removal,
    noise_removal_strength: f32 = Settings.default.noise_removal_strength,
    presence_db: i32 = strip_default.presence_db,
    saturation_compander: bool = strip_default.saturation_compander,
    saturation_drive_strength: f32 = strength_of(strip_default.saturation_drive_percent),
    saturation_tube: Strip.Saturation.Tube = strip_default.saturation_tube,
    treble_db: i32 = strip_default.treble_db,
    voice_clip: []const u8 = "",
    voice_conversion: bool = Settings.default.voice_conversion,
    voice_echo_strength: f32 = strength_of(Settings.default.voice.echo_percent),
    voice_isolation: bool = Settings.default.voice_isolation,
    voice_pitch_semitones: i32 = Settings.default.voice.pitch_semitones,
    voice_radio_strength: f32 = strength_of(Settings.default.voice.radio_percent),
    voice_reverb_strength: f32 = strength_of(Settings.default.voice.reverb_percent),
    voice_robot_strength: f32 = strength_of(Settings.default.voice.robot_percent),
    voice_vibrato_strength: f32 = strength_of(Settings.default.voice.vibrato_percent),
    warmth_db: i32 = strip_default.warmth_db,

    const strip_default = Settings.default.strip;
};

const StripInteger = struct {
    control: Strip.Control,
    value: i32,
};

const StripStrength = struct {
    control: Strip.Control,
    strength: f32,
};

const ClipsSection = struct {
    folder: []const u8 = "",
};

const TuneSection = struct {
    aspiration_eq_frequency_hz: i32 = Tune.Controls.neutral.aspiration.eq_frequency_hz,
    aspiration_eq_gain_db: i32 = Tune.Controls.neutral.aspiration.eq_gain_db,
    aspiration_eq_quality_tenths: i32 = Tune.Controls.neutral.aspiration.eq_quality_tenths,
    aspiration_level_db: i32 = Tune.Controls.neutral.aspiration.level_db,
    backing_glide_ms: i32 = Tune.Controls.neutral.backing.glide_ms,
    backing_naturalize_percent: i32 = Tune.Controls.neutral.backing.naturalize_percent,
    backing_pitch_variation_percent: i32 = Tune.Controls.neutral.backing.pitch_variation_percent,
    backing_timing_variation_percent: i32 = Tune.Controls.neutral.backing.timing_variation_percent,
    backing_vibrato_amplitude_percent: i32 =
        Tune.Controls.neutral.backing.vibrato_amplitude_percent,
    backing_vibrato_delay_tens: i32 = Tune.Controls.neutral.backing.vibrato_delay_tens,
    backing_vibrato_pitch_cents: i32 = Tune.Controls.neutral.backing.vibrato_pitch_cents,
    backing_vibrato_rate_tenths: i32 = Tune.Controls.neutral.backing.vibrato_rate_tenths,
    character_throat_1: i32 = Tune.Controls.neutral.character.throat_1,
    character_throat_2: i32 = Tune.Controls.neutral.character.throat_2,
    character_throat_3: i32 = Tune.Controls.neutral.character.throat_3,
    character_throat_4: i32 = Tune.Controls.neutral.character.throat_4,
    choir_lead: bool = Tune.Controls.neutral.choir.lead,
    choir_level_percent: i32 = Tune.Controls.neutral.choir.level_percent,
    choir_pitch_percent: i32 = Tune.Controls.neutral.choir.pitch_percent,
    choir_singers: Tune.Singers = Tune.Controls.neutral.choir.singers,
    choir_spread_percent: i32 = Tune.Controls.neutral.choir.spread_percent,
    choir_timing_percent: i32 = Tune.Controls.neutral.choir.timing_percent,
    choir_vibrato_percent: i32 = Tune.Controls.neutral.choir.vibrato_percent,
    choir_voice_1: bool = Tune.Controls.neutral.choir.voice_1,
    choir_voice_2: bool = Tune.Controls.neutral.choir.voice_2,
    choir_voice_3: bool = Tune.Controls.neutral.choir.voice_3,
    choir_voice_4: bool = Tune.Controls.neutral.choir.voice_4,
    contour_width_1: i32 = Tune.Controls.neutral.contour.width_1,
    contour_width_2: i32 = Tune.Controls.neutral.contour.width_2,
    contour_width_3: i32 = Tune.Controls.neutral.contour.width_3,
    contour_width_4: i32 = Tune.Controls.neutral.contour.width_4,
    contour_width_5: i32 = Tune.Controls.neutral.contour.width_5,
    correction_classic: bool = Tune.Controls.neutral.correction.classic,
    correction_enabled: bool = Tune.Controls.neutral.correction.enabled,
    correction_flex_percent: i32 = Tune.Controls.neutral.correction.flex_percent,
    correction_formant: bool = Tune.Controls.neutral.correction.formant,
    correction_humanize_percent: i32 = Tune.Controls.neutral.correction.humanize_percent,
    correction_input: Tune.Input = Tune.Controls.neutral.correction.input,
    correction_key: Tune.Key = Tune.Controls.neutral.correction.key,
    correction_key_detection: bool = Tune.Controls.neutral.correction.key_detection,
    correction_low_latency: bool = Tune.Controls.neutral.correction.low_latency,
    correction_natural_vibrato_db: i32 = Tune.Controls.neutral.correction.natural_vibrato_db,
    correction_retune_ms: i32 = Tune.Controls.neutral.correction.retune_ms,
    correction_scale: Tune.Scale = Tune.Controls.neutral.correction.scale,
    correction_throat_percent: i32 = Tune.Controls.neutral.correction.throat_percent,
    correction_tracking_percent: i32 = Tune.Controls.neutral.correction.tracking_percent,
    double_level: i32 = Tune.Controls.neutral.double.level,
    double_pan: i32 = Tune.Controls.neutral.double.pan,
    double_pitch_variation_percent: i32 = Tune.Controls.neutral.double.pitch_variation_percent,
    double_timbre: i32 = Tune.Controls.neutral.double.timbre,
    double_timing_variation_percent: i32 = Tune.Controls.neutral.double.timing_variation_percent,
    double_vibrato: i32 = Tune.Controls.neutral.double.vibrato,
    harmony_chord: Tune.Chord = Tune.Controls.neutral.harmony.chord,
    harmony_chord_root: Tune.Key = Tune.Controls.neutral.harmony.chord_root,
    harmony_degree: i32 = Tune.Controls.neutral.harmony.degree,
    harmony_interval_1: i32 = Tune.Controls.neutral.harmony.interval_1,
    harmony_interval_2: i32 = Tune.Controls.neutral.harmony.interval_2,
    harmony_interval_3: i32 = Tune.Controls.neutral.harmony.interval_3,
    harmony_interval_4: i32 = Tune.Controls.neutral.harmony.interval_4,
    harmony_inversion: Tune.Inversion = Tune.Controls.neutral.harmony.inversion,
    harmony_mode: Tune.HarmonyMode = Tune.Controls.neutral.harmony.mode,
    harmony_register: i32 = Tune.Controls.neutral.harmony.register,
    harmony_spread: i32 = Tune.Controls.neutral.harmony.spread,
    lead_level: i32 = Tune.Controls.neutral.lead.level,
    lead_pan: i32 = Tune.Controls.neutral.lead.pan,
    master_attack_ms: i32 = Tune.Controls.neutral.master.attack_ms,
    master_gate_db: i32 = Tune.Controls.neutral.master.gate_db,
    master_high_cut_hundreds: i32 = Tune.Controls.neutral.master.high_cut_hundreds,
    master_low_cut_hz: i32 = Tune.Controls.neutral.master.low_cut_hz,
    master_release_ms: i32 = Tune.Controls.neutral.master.release_ms,
    master_width_percent: i32 = Tune.Controls.neutral.master.width_percent,
    motion_division: Tune.Division = Tune.Controls.neutral.motion.division,
    motion_pattern: Tune.Pattern = Tune.Controls.neutral.motion.pattern,
    motion_style: Tune.Style = Tune.Controls.neutral.motion.style,
    motion_tempo_bpm: i32 = Tune.Controls.neutral.motion.tempo_bpm,
    motion_trigger: Tune.Trigger = Tune.Controls.neutral.motion.trigger,
    mutator_alienize: bool = Tune.Controls.neutral.mutator.alienize,
    mutator_dialect_percent: i32 = Tune.Controls.neutral.mutator.dialect_percent,
    mutator_division: Tune.Division = Tune.Controls.neutral.mutator.division,
    mutator_mix_percent: i32 = Tune.Controls.neutral.mutator.mix_percent,
    mutator_mutation: i32 = Tune.Controls.neutral.mutator.mutation,
    mutator_synchronize: bool = Tune.Controls.neutral.mutator.synchronize,
    pads_x_1: i32 = Tune.Controls.neutral.pads.x_1,
    pads_x_2: i32 = Tune.Controls.neutral.pads.x_2,
    pads_x_3: i32 = Tune.Controls.neutral.pads.x_3,
    pads_x_4: i32 = Tune.Controls.neutral.pads.x_4,
    pads_y_1: i32 = Tune.Controls.neutral.pads.y_1,
    pads_y_2: i32 = Tune.Controls.neutral.pads.y_2,
    pads_y_3: i32 = Tune.Controls.neutral.pads.y_3,
    pads_y_4: i32 = Tune.Controls.neutral.pads.y_4,
    rack_effect_1: Tune.Effect = Tune.Controls.neutral.rack.effect_1,
    rack_effect_2: Tune.Effect = Tune.Controls.neutral.rack.effect_2,
    rack_effect_3: Tune.Effect = Tune.Controls.neutral.rack.effect_3,
    rack_effect_4: Tune.Effect = Tune.Controls.neutral.rack.effect_4,
    rack_gain_db: i32 = Tune.Controls.neutral.rack.gain_db,
    synth_detune_cents: i32 = Tune.Controls.neutral.synth.detune_cents,
    synth_glide_tens: i32 = Tune.Controls.neutral.synth.glide_tens,
    synth_interval_1: i32 = Tune.Controls.neutral.synth.interval_1,
    synth_interval_2: i32 = Tune.Controls.neutral.synth.interval_2,
    synth_mix_percent: i32 = Tune.Controls.neutral.synth.mix_percent,
    synth_noise_percent: i32 = Tune.Controls.neutral.synth.noise_percent,
    synth_noise_sensitivity_percent: i32 = Tune.Controls.neutral.synth.noise_sensitivity_percent,
    synth_notes: Tune.Notes = Tune.Controls.neutral.synth.notes,
    synth_octave_1: i32 = Tune.Controls.neutral.synth.octave_1,
    synth_octave_2: i32 = Tune.Controls.neutral.synth.octave_2,
    synth_wave_1: Tune.Wave = Tune.Controls.neutral.synth.wave_1,
    synth_wave_2: Tune.Wave = Tune.Controls.neutral.synth.wave_2,
    synth_width_percent: i32 = Tune.Controls.neutral.synth.width_percent,
    throat_breath_cut_hundreds: i32 = Tune.Controls.neutral.throat.breath_cut_hundreds,
    throat_breath_percent: i32 = Tune.Controls.neutral.throat.breath_percent,
    throat_glottis: Tune.Glottis = Tune.Controls.neutral.throat.glottis,
    throat_glottis_source: Tune.Glottis = Tune.Controls.neutral.throat.glottis_source,
    throat_position_2: i32 = Tune.Controls.neutral.throat.position_2,
    throat_position_3: i32 = Tune.Controls.neutral.throat.position_3,
    throat_position_4: i32 = Tune.Controls.neutral.throat.position_4,
    throat_position_5: i32 = Tune.Controls.neutral.throat.position_5,
    throat_pulse_percent: i32 = Tune.Controls.neutral.throat.pulse_percent,
    throat_width_percent: i32 = Tune.Controls.neutral.throat.width_percent,
    tuning_bypassed: i32 = Tune.Controls.neutral.tuning.bypassed,
    tuning_detune_cents: i32 = Tune.Controls.neutral.tuning.detune_cents,
    tuning_removed: i32 = Tune.Controls.neutral.tuning.removed,
    tuning_temperament: Tune.Temperament = Tune.Controls.neutral.tuning.temperament,
    tuning_transpose_semitones: i32 = Tune.Controls.neutral.tuning.transpose_semitones,
    vibrato_amplitude_percent: i32 = Tune.Controls.neutral.vibrato.amplitude_percent,
    vibrato_formant_percent: i32 = Tune.Controls.neutral.vibrato.formant_percent,
    vibrato_onset_delay_tens: i32 = Tune.Controls.neutral.vibrato.onset_delay_tens,
    vibrato_onset_rate_tens: i32 = Tune.Controls.neutral.vibrato.onset_rate_tens,
    vibrato_pitch_cents: i32 = Tune.Controls.neutral.vibrato.pitch_cents,
    vibrato_rate_tenths: i32 = Tune.Controls.neutral.vibrato.rate_tenths,
    vibrato_shape: Tune.Shape = Tune.Controls.neutral.vibrato.shape,
    vibrato_variation_percent: i32 = Tune.Controls.neutral.vibrato.variation_percent,
    vocoder_attack_ms: i32 = Tune.Controls.neutral.vocoder.attack_ms,
    vocoder_chorus_percent: i32 = Tune.Controls.neutral.vocoder.chorus_percent,
    vocoder_emphasis_percent: i32 = Tune.Controls.neutral.vocoder.emphasis_percent,
    vocoder_level_percent: i32 = Tune.Controls.neutral.vocoder.level_percent,
    vocoder_model: Tune.Model = Tune.Controls.neutral.vocoder.model,
    vocoder_release_tens: i32 = Tune.Controls.neutral.vocoder.release_tens,
    vocoder_slide_semitones: i32 = Tune.Controls.neutral.vocoder.slide_semitones,
    vocoder_smear_percent: i32 = Tune.Controls.neutral.vocoder.smear_percent,
    vocoder_stretch_percent: i32 = Tune.Controls.neutral.vocoder.stretch_percent,
    voices_level_1: i32 = Tune.Controls.neutral.voices.level_1,
    voices_level_2: i32 = Tune.Controls.neutral.voices.level_2,
    voices_level_3: i32 = Tune.Controls.neutral.voices.level_3,
    voices_level_4: i32 = Tune.Controls.neutral.voices.level_4,
    voices_pan_1: i32 = Tune.Controls.neutral.voices.pan_1,
    voices_pan_2: i32 = Tune.Controls.neutral.voices.pan_2,
    voices_pan_3: i32 = Tune.Controls.neutral.voices.pan_3,
    voices_pan_4: i32 = Tune.Controls.neutral.voices.pan_4,
};

const GesturesSection = struct {
    gesture_1: []const f32 = &.{},
    gesture_2: []const f32 = &.{},
    gesture_3: []const f32 = &.{},
};

const PaletteSection = struct {
    favorites: []const []const u8 = &.{},
    recents: ?[]const []const u8 = null,
};

const PalettesSection = struct {
    background: PaletteSection = .{},
    clothes: PaletteSection = .{},
    hair: PaletteSection = .{},
    lips: PaletteSection = .{},
};

const PaletteText = struct {
    favorites: [swatches_max][]const u8,
    hex: [2 * swatches_max][7]u8,
    recents: [swatches_max][]const u8,

    fn section_of(text: *PaletteText, palette: *const Palette) PaletteSection {
        assert(palette.valid());
        assert(text.hex.len == 2 * swatches_max);

        for (palette.favorites.slice(), 0..) |color, index| {
            text.hex[index] = color_format(color);
            text.favorites[index] = &text.hex[index];
        }

        for (palette.recents.slice(), swatches_max..) |color, index| {
            text.hex[index] = color_format(color);
            text.recents[index - swatches_max] = &text.hex[index];
        }

        return .{
            .favorites = text.favorites[0..palette.favorites.count],
            .recents = text.recents[0..palette.recents.count],
        };
    }
};

const PaletteTexts = std.EnumArray(PaletteTarget, PaletteText);

const ReactionsSection = struct {
    celebrate: Reactions.Trigger = reaction_default(.celebrate),
    enabled: bool = Settings.default.reactions.enabled,
    heart: Reactions.Trigger = reaction_default(.heart),
    laugh: Reactions.Trigger = reaction_default(.laugh),
    raise_hand: Reactions.Trigger = reaction_default(.raise_hand),
    thumbs_down: Reactions.Trigger = reaction_default(.thumbs_down),
    thumbs_up: Reactions.Trigger = reaction_default(.thumbs_up),
    wave: Reactions.Trigger = reaction_default(.wave),
};

const Speaker = struct {
    noise_removal: bool = Settings.default.speaker_noise_removal,
};

const WindowSection = struct {
    appearance: Appearance = Store.empty.appearance,
    performance_overlay: bool = Store.empty.performance_overlay,
};

const Sections = struct {
    background: *const Background,
    camera: *const Camera,
    face: *const FaceSection,
    microphone: *const Microphone,
    reactions: *const ReactionsSection,
    speaker: *const Speaker,
    tune: *const TuneSection,
};

const FileProfile = struct {
    background: Background = .{},
    camera: Camera = .{},
    face: FaceSection = .{},
    microphone: Microphone = .{},
    name: []const u8,
    reactions: ReactionsSection = .{},
    speaker: Speaker = .{},
    tune: TuneSection = .{},
};

const File = struct {
    background: Background = .{},
    camera: Camera = .{},
    clips: ClipsSection = .{},
    face: FaceSection = .{},
    gestures: GesturesSection = .{},
    microphone: Microphone = .{},
    palettes: PalettesSection = .{},
    profile: []const FileProfile = &.{},
    reactions: ReactionsSection = .{},
    speaker: Speaker = .{},
    tune: TuneSection = .{},
    window: WindowSection = .{},
};

const Colors = struct {
    background: [7]u8,
    clothes: [7]u8,
    hair: [7]u8,
    lips: [7]u8,

    fn of(settings: *const Settings) Colors {
        const lips: [7]u8 = if (settings.style.lips) |lips| color_format(lips) else @splat(0);

        const result: Colors = .{
            .background = color_format(settings.color),
            .clothes = swatch_format(settings.clothes),
            .hair = swatch_format(settings.hair),
            .lips = lips,
        };

        assert(result.background[0] == '#');
        assert((result.lips[0] == '#') == (settings.style.lips != null));
        assert((result.hair[0] == '#') == (settings.hair != null));

        return result;
    }

    fn swatch_format(color: ?[3]u8) [7]u8 {
        if (color) |channels| assert(channels.len == 3);

        const value = color orelse return @splat(0);
        const result = color_format(value);

        assert(result[0] == '#');

        return result;
    }

    fn swatch_text(text: *const [7]u8) []const u8 {
        assert(text[0] == '#' or text[0] == 0);
        assert(text.len == 7);

        if (text[0] == 0) return "";

        return text;
    }

    fn lips_text(colors: *const Colors) []const u8 {
        assert(colors.background[0] == '#');
        assert(colors.lips[0] == '#' or colors.lips[0] == 0);

        if (colors.lips[0] == 0) return "";

        return &colors.lips;
    }
};

pub const file_bytes_max: u32 = 128 * 1024;
pub const name_bytes_max: u32 = 64;
pub const path_bytes_max: u32 = 1024;
pub const profiles_max: u32 = 8;
pub const resolution_height_max: u32 = 4320;
pub const resolution_height_min: u32 = 120;
pub const resolution_width_max: u32 = 7680;
pub const resolution_width_min: u32 = 160;
pub const swatches_max: u32 = 6;
const centroid_length: u32 = @typeInfo(Hand.Gesture.Centroid).array.len;
const color_default: [7]u8 = color_format(Settings.default.color);
const hex_digits = "0123456789abcdef";
const palettes_section_bytes_max: u32 = bytes: {
    const entry_bytes: u32 = "    \"#rrggbb\",\n".len;
    const list_bytes: u32 = "favorites = [\n".len + swatches_max * entry_bytes + "]\n".len;
    const table_bytes: u32 = "\n[palettes.background]\n".len + 2 * list_bytes;

    break :bytes PaletteTexts.len * table_bytes;
};

const region_bytes: u32 = 32 * 1024;
const text_bytes_max: u32 = 3 * path_bytes_max + 2 * name_bytes_max + ClipLibrary.name_bytes_max;

const tune_section_bytes_max: u32 = bytes: {
    @setEvalBranchQuota(100_000);

    var total: u32 = "[profile.tune]\n".len;

    for (@typeInfo(TuneSection).@"struct".field_names) |name| {
        const value_bytes: u32 = switch (@typeInfo(@FieldType(TuneSection, name))) {
            .bool => "false".len,
            .@"enum" => |enumeration| tag_bytes_max(enumeration.field_names) + "\"\"".len,
            .int => "-2147483648".len,
            else => @compileError("settings: a tune key is a bool, an enum, or an integer"),
        };

        total += name.len + " = ".len + value_bytes + "\n".len;
    }

    break :bytes total;
};

comptime {
    assert(profiles_max >= 1);
    assert(file_bytes_max > (text_bytes_max + tune_section_bytes_max) * (profiles_max + 1) +
        palettes_section_bytes_max);
    assert(std.mem.eql(u8, &palette_presets.get(.background)[0], &Settings.default.color));
    assert(@typeInfo(PalettesSection).@"struct".field_names.len == PaletteTexts.len);

    for (std.enums.values(PaletteTarget)) |target| {
        assert(@hasField(PalettesSection, @tagName(target)));
        assert(palettes_default.get(target).valid());
    }
    assert(resolution_valid(Settings.default.resolution));
    assert(@typeInfo(GesturesSection).@"struct".field_names.len == Hand.Gesture.slot_count);

    for (std.enums.values(Reactions.Kind)) |kind| {
        assert(@hasField(ReactionsSection, @tagName(kind)));
    }
}

fn tag_bytes_max(comptime names: []const [:0]const u8) u32 {
    assert(names.len > 0);

    var result: u32 = 0;

    for (names) |name| result = @max(result, name.len);

    assert(result > 0);

    return result;
}

fn reaction_default(kind: Reactions.Kind) Reactions.Trigger {
    return Settings.default.reactions.triggers.get(kind);
}

pub fn decode(store: *Store, scratch: *Scratch, source: []const u8) DecodeError!void {
    assert(source.len <= file_bytes_max);
    assert(scratch.region.len == region_bytes);

    scratch.document.parse(source, .{ .version = .v1_1 }) catch |err| {
        const position = scratch.document.diagnostic();

        log.warn("settings line {d} column {d}: {s}", .{
            position.line,
            position.column,
            toml.message(err),
        });

        return error.SettingsMalformed;
    };

    var region: toml.Region = .init(&scratch.region);
    var file: File = undefined;
    var position: toml.Position = undefined;
    const options: toml.DecodeOptions = .{ .diagnostic = &position, .unknown_members = .ignored };
    const root = scratch.document.root();

    toml.decode(File, &region, &scratch.document.base, root, &file, options) catch |err| {
        log.warn("settings line {d} column {d}: {s}", .{
            position.line,
            position.column,
            toml.message(err),
        });

        return error.SettingsMalformed;
    };

    try staging_fill(&scratch.staging, &file);

    store.* = scratch.staging;

    assert(store.profiles.count == file.profile.len);
}

fn staging_fill(staging: *Store, file: *const File) DecodeError!void {
    assert(file.profile.len <= file_bytes_max);
    assert(file.background.image.len <= file_bytes_max);

    if (file.profile.len > profiles_max) {
        log.warn("the settings file has {d} profiles, over the {d} allowed", .{
            file.profile.len,
            profiles_max,
        });

        return error.SettingsMalformed;
    }

    staging.profiles = .empty;
    staging.appearance = file.window.appearance;
    staging.performance_overlay = file.window.performance_overlay;
    clip_folder_decode(&staging.clip_folder, file.clips.folder);
    gestures_decode(&staging.gestures, &file.gestures);
    palettes_decode(&staging.palettes, &file.palettes);

    try settings_decode(&staging.current, &.{
        .background = &file.background,
        .camera = &file.camera,
        .face = &file.face,
        .microphone = &file.microphone,
        .reactions = &file.reactions,
        .speaker = &file.speaker,
        .tune = &file.tune,
    });

    for (file.profile) |*entry| {
        if (!name_valid(entry.name)) {
            log.warn("the settings file has a profile with an invalid name", .{});

            return error.SettingsMalformed;
        }

        const profile = staging.profiles.push_slot_assume_capacity();

        profile.name = .empty;

        profile.name.set(entry.name) catch |err| switch (err) {
            error.Overflow => unreachable,
        };

        try settings_decode(&profile.settings, &.{
            .background = &entry.background,
            .camera = &entry.camera,
            .face = &entry.face,
            .microphone = &entry.microphone,
            .reactions = &entry.reactions,
            .speaker = &entry.speaker,
            .tune = &entry.tune,
        });
    }

    assert(staging.profiles.count == file.profile.len);
}

fn settings_decode(settings: *Settings, sections: *const Sections) DecodeError!void {
    assert(sections.background.image.len <= file_bytes_max);
    assert(sections.background.color.len <= file_bytes_max);

    try lengths_validate(sections);

    settings.* = .default;
    settings.background = sections.background.effect;
    settings.color = color_parse(sections.background.color) orelse Settings.default.color;
    settings.depth = sections.background.depth;
    settings.letterbox = sections.camera.letterbox;
    settings.look = sections.camera.look;
    settings.mirror = sections.camera.mirror;
    settings.speaker_noise_removal = sections.speaker.noise_removal;
    settings.subject_only = sections.background.subject_only;

    face_decode(settings, sections.face);
    microphone_decode(settings, sections.microphone);
    reactions_decode(&settings.reactions, sections.reactions);
    tune_decode(&settings.tune, sections.tune);

    settings.image.set(sections.background.image) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    settings.avatar_image.set(sections.face.avatar_image) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    settings.avatar_photo.set(sections.face.avatar_photo) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    settings.camera.set(sections.camera.device) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    settings.output.set(sections.camera.output) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    const strength = sections.background.blur_strength;

    if (!std.math.isNan(strength)) settings.blur_strength = std.math.clamp(strength, 0, 1);

    const camera = sections.camera;
    const resolution: pipeline.Extent = .{ .height = camera.height, .width = camera.width };

    if (resolution_valid(resolution)) settings.resolution = resolution;

    assert(settings.blur_strength >= 0);
    assert(settings.skin_smoothing_strength >= 0);
    assert(resolution_valid(settings.resolution));
}

fn lengths_validate(sections: *const Sections) DecodeError!void {
    assert(sections.face.avatar_image.len <= file_bytes_max);
    assert(sections.camera.device.len <= file_bytes_max);

    if (sections.background.image.len > path_bytes_max) {
        log.warn("the background image path is over {d} bytes", .{path_bytes_max});

        return error.SettingsMalformed;
    }

    if (sections.face.avatar_image.len > path_bytes_max) {
        log.warn("the avatar image path is over {d} bytes", .{path_bytes_max});

        return error.SettingsMalformed;
    }

    if (sections.face.avatar_photo.len > path_bytes_max) {
        log.warn("the portrait photo path is over {d} bytes", .{path_bytes_max});

        return error.SettingsMalformed;
    }

    if (sections.camera.device.len > name_bytes_max) {
        log.warn("the camera name is over {d} bytes", .{name_bytes_max});

        return error.SettingsMalformed;
    }

    if (sections.camera.output.len > name_bytes_max) {
        log.warn("the output device name is over {d} bytes", .{name_bytes_max});

        return error.SettingsMalformed;
    }
}

fn face_decode(settings: *Settings, face: *const FaceSection) void {
    assert(face.lips.len <= file_bytes_max);
    assert(settings.skin_smoothing_strength == Settings.default.skin_smoothing_strength);

    settings.avatar = face.avatar;
    settings.clothes = color_parse(face.clothes);
    settings.hair = color_parse(face.hair);

    settings.face = .{ .auto_frame = face.auto_frame };

    settings.style = .{
        .glasses = face.glasses,
        .hat = face.hat,
        .lips = color_parse(face.lips),
    };

    if (!std.math.isNan(face.skin_smoothing_strength)) {
        settings.skin_smoothing_strength = std.math.clamp(face.skin_smoothing_strength, 0, 1);
    }

    assert(settings.skin_smoothing_strength >= 0);
    assert(settings.skin_smoothing_strength <= 1);
}

fn microphone_decode(settings: *Settings, microphone: *const Microphone) void {
    assert(settings.noise_removal_strength >= 0);
    assert(settings.strip.valid());

    settings.echo_cancellation = microphone.echo_cancellation;
    settings.noise_removal = microphone.noise_removal;
    settings.voice_conversion = microphone.voice_conversion;
    settings.voice_isolation = microphone.voice_isolation;

    voice_clip_decode(&settings.voice_clip, microphone.voice_clip);

    const strength = microphone.noise_removal_strength;

    if (!std.math.isNan(strength)) settings.noise_removal_strength = std.math.clamp(strength, 0, 1);

    strip_decode(&settings.strip, microphone);
    voice_decode(&settings.voice, microphone);

    assert(settings.strip.valid());
    assert(settings.noise_removal_strength <= 1);
}

fn strip_decode(strip: *Strip.Controls, microphone: *const Microphone) void {
    assert(strip.valid());
    assert(Strip.percent_max == 100);

    const compander = @intFromBool(microphone.saturation_compander);
    const source_low_cut = @intFromBool(microphone.microphone_source_low_cut);
    const target_low_cut = @intFromBool(microphone.microphone_target_low_cut);

    const integers = [_]StripInteger{
        .{ .control = .bass, .value = microphone.bass_db },
        .{ .control = .ceiling, .value = microphone.ceiling_db },
        .{ .control = .de_esser_attack, .value = microphone.de_esser_attack_tenths },
        .{ .control = .de_esser_frequency, .value = microphone.de_esser_frequency_hundreds },
        .{ .control = .de_esser_ratio, .value = microphone.de_esser_ratio_tenths },
        .{ .control = .de_esser_release, .value = microphone.de_esser_release_ms },
        .{ .control = .de_esser_threshold, .value = microphone.de_esser_threshold_db },
        .{ .control = .gain, .value = microphone.gain_db },
        .{ .control = .microphone_source, .value = @backingInt(microphone.microphone_source) },
        .{ .control = .microphone_source_low_cut, .value = source_low_cut },
        .{ .control = .microphone_target, .value = @backingInt(microphone.microphone_target) },
        .{ .control = .microphone_target_low_cut, .value = target_low_cut },
        .{ .control = .presence, .value = microphone.presence_db },
        .{ .control = .saturation_compander, .value = compander },
        .{ .control = .saturation_tube, .value = @backingInt(microphone.saturation_tube) },
        .{ .control = .treble, .value = microphone.treble_db },
        .{ .control = .warmth, .value = microphone.warmth_db },
    };

    const strengths = [_]StripStrength{
        .{ .control = .compression, .strength = microphone.compression_strength },
        .{ .control = .gate, .strength = microphone.gate_strength },
        .{ .control = .leveler, .strength = microphone.leveler_strength },
        .{
            .control = .microphone_source_proximity,
            .strength = microphone.microphone_source_proximity_strength,
        },
        .{
            .control = .microphone_target_proximity,
            .strength = microphone.microphone_target_proximity_strength,
        },
        .{ .control = .saturation_drive, .strength = microphone.saturation_drive_strength },
    };

    comptime assert(integers.len + strengths.len == std.enums.values(Strip.Control).len);

    for (integers) |entry| {
        const range = Strip.range_of(entry.control);

        strip.set(entry.control, std.math.clamp(entry.value, range.minimum, range.maximum));
    }

    for (strengths) |entry| {
        if (std.math.isNan(entry.strength)) continue;

        strip.set(entry.control, percent_of(std.math.clamp(entry.strength, 0, 1)));
    }

    assert(strip.valid());
}

pub fn clip_folder_valid(text: []const u8) bool {
    if (text.len == 0) return false;
    if (text.len > ClipLibrary.directory_bytes_max) return false;
    if (!std.Io.Dir.path.isAbsolute(text)) return false;

    for (text) |byte| {
        if (byte < 0x20) return false;
        if (byte == 0x7f) return false;
    }

    return std.unicode.utf8ValidateSlice(text);
}

fn clip_folder_decode(clip_folder: *ClipLibrary.Directory, text: []const u8) void {
    assert(text.len <= file_bytes_max);

    clip_folder.* = .empty;

    if (text.len == 0) return;

    if (!clip_folder_valid(text)) {
        return log.warn("the settings file names a clip folder rigby cannot use", .{});
    }

    clip_folder.set(text) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    assert(clip_folder.count() == text.len);
}

fn voice_clip_decode(voice_clip: *ClipLibrary.Name, text: []const u8) void {
    assert(voice_clip.count() == 0);
    assert(text.len <= file_bytes_max);

    if (text.len == 0) return;

    if (!ClipLibrary.name_valid(text)) {
        log.warn("the voice clip is not the name of a WAV file, so none is chosen", .{});

        return;
    }

    voice_clip.set(text) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    assert(voice_clip.count() == text.len);
}

fn voice_decode(voice: *Voice.Controls, microphone: *const Microphone) void {
    assert(voice.* == Voice.Controls.neutral);
    assert(Voice.percent_max == Strip.percent_max);

    const semitones = Voice.semitones_max;
    const pitch = std.math.clamp(microphone.voice_pitch_semitones, -semitones, semitones);

    voice.pitch_semitones = @intCast(pitch);

    const echo = microphone.voice_echo_strength;
    const radio = microphone.voice_radio_strength;
    const reverb = microphone.voice_reverb_strength;
    const robot = microphone.voice_robot_strength;
    const vibrato = microphone.voice_vibrato_strength;

    if (!std.math.isNan(echo)) voice.echo_percent = percent_of(std.math.clamp(echo, 0, 1));
    if (!std.math.isNan(radio)) voice.radio_percent = percent_of(std.math.clamp(radio, 0, 1));
    if (!std.math.isNan(reverb)) voice.reverb_percent = percent_of(std.math.clamp(reverb, 0, 1));
    if (!std.math.isNan(robot)) voice.robot_percent = percent_of(std.math.clamp(robot, 0, 1));
    if (!std.math.isNan(vibrato)) voice.vibrato_percent = percent_of(std.math.clamp(vibrato, 0, 1));

    assert(voice.valid());
}

fn tune_decode(tune: *Tune.Controls, section: *const TuneSection) void {
    assert(tune.* == Tune.Controls.neutral);
    assert(@typeInfo(TuneSection).@"struct".field_names.len == std.enums.values(Tune.Control).len);

    inline for (comptime std.enums.values(Tune.Control)) |control| {
        const range = Tune.range_of(control);
        const value = tune_integer_of(@field(section, @tagName(control)));

        tune.set(control, std.math.clamp(value, range.minimum, range.maximum));
    }

    assert(tune.valid());
}

fn tune_integer_of(value: anytype) i32 {
    assert(@bitSizeOf(@TypeOf(value)) <= 32);

    return switch (@typeInfo(@TypeOf(value))) {
        .bool => @intFromBool(value),
        .@"enum" => @backingInt(value),
        .int => value,
        else => @compileError("settings: a tune key is a bool, an enum, or an integer"),
    };
}

fn tune_section_of(tune: *const Tune.Controls) TuneSection {
    assert(tune.valid());
    assert(@typeInfo(TuneSection).@"struct".field_names.len == std.enums.values(Tune.Control).len);

    var result: TuneSection = .{};

    inline for (comptime std.enums.values(Tune.Control)) |control| {
        const Field = @FieldType(TuneSection, @tagName(control));
        const value = tune.get(control);

        @field(result, @tagName(control)) = switch (@typeInfo(Field)) {
            .bool => value != 0,
            .@"enum" => |enumeration| @fromBackingInt(@as(enumeration.tag_type, @intCast(value))),
            .int => value,
            else => @compileError("settings: a tune key is a bool, an enum, or an integer"),
        };
    }

    return result;
}

fn reactions_decode(reactions: *Reactions.Settings, section: *const ReactionsSection) void {
    reactions.enabled = section.enabled;

    inline for (comptime std.enums.values(Reactions.Kind)) |kind| {
        reactions.triggers.set(kind, @field(section, @tagName(kind)));
    }

    assert(reactions.enabled == section.enabled);
    assert(reactions.triggers.get(.thumbs_up) == section.thumbs_up);
}

fn gestures_decode(gestures: *Hand.Gesture.Centroids, section: *const GesturesSection) void {
    assert(gestures.len == Hand.Gesture.slot_count);
    assert(section.gesture_1.len <= file_bytes_max);

    const slots = [_][]const f32{ section.gesture_1, section.gesture_2, section.gesture_3 };

    for (gestures, slots, 1..) |*centroid, values, number| {
        centroid.* = centroid_of(values);

        if (values.len == 0) continue;
        if (centroid.* != null) continue;

        log.warn("gesture {d} in the settings file is not a taught gesture, so it is dropped", .{
            number,
        });
    }
}

fn palettes_decode(palettes: *Palettes, section: *const PalettesSection) void {
    assert(section.background.favorites.len <= file_bytes_max);
    assert(swatches_max > 0);

    for (std.enums.values(PaletteTarget)) |target| {
        const entry = switch (target) {
            .background => &section.background,
            .clothes => &section.clothes,
            .hair => &section.hair,
            .lips => &section.lips,
        };

        palettes.set(target, palette_decode(entry, palette_presets.getPtrConst(target)));
    }
}

fn palette_decode(entry: *const PaletteSection, presets: *const [swatches_max][3]u8) Palette {
    assert(entry.favorites.len <= file_bytes_max);
    assert(presets.len == swatches_max);

    var result: Palette = .{ .favorites = .empty, .recents = .empty };

    for (entry.favorites) |text| {
        if (result.favorites.full()) break;

        const color = color_parse(text) orelse continue;

        if (result.favorite(color)) continue;

        result.favorites.push_slot_assume_capacity().* = color;
    }

    if (entry.recents) |texts| {
        for (texts) |text| {
            if (color_parse(text)) |color| palette_recent_append(&result, color);
        }
    } else {
        for (presets) |color| palette_recent_append(&result, color);
    }

    assert(result.valid());

    return result;
}

fn palette_recent_append(palette: *Palette, color: [3]u8) void {
    assert(palette.recents.count <= swatches_max);
    assert(palette.favorites.count <= swatches_max);

    defer assert(
        palette.recents.full() or
            palette.favorite(color) or
            swatch_find(palette.recents.slice(), color) != null,
    );

    if (palette.recents.full()) return;
    if (palette.favorite(color)) return;
    if (swatch_find(palette.recents.slice(), color) != null) return;

    palette.recents.push_slot_assume_capacity().* = color;
}

fn centroid_of(values: []const f32) ?Hand.Gesture.Centroid {
    assert(values.len <= file_bytes_max);
    assert(centroid_length > 0);

    if (values.len != centroid_length) return null;

    const result: Hand.Gesture.Centroid = values[0..centroid_length].*;

    if (!Hand.Gesture.centroid_valid(&result)) return null;

    return result;
}

pub fn percent_of(strength: f32) u7 {
    assert(strength >= 0);
    assert(strength <= 1);

    const result: u7 = @intFromFloat(@round(strength * 100));

    assert(result <= Strip.percent_max);

    return result;
}

fn strength_of(percent: u7) f32 {
    assert(percent <= Strip.percent_max);
    assert(Strip.percent_max == 100);

    const value: f32 = @floatFromInt(percent);
    const result = value / 100;

    assert(result <= 1);

    return result;
}

pub fn encode(store: *const Store, scratch: *Scratch) EncodeError![]const u8 {
    assert(store.profiles.count <= profiles_max);
    assert(scratch.text.len == file_bytes_max);

    var colors: [profiles_max + 1]Colors = undefined;
    var profiles: [profiles_max]FileProfile = undefined;
    var file: File = .{};

    colors[0] = .of(&store.current);
    file_sections_fill(&file, &store.current, &colors[0]);

    file.gestures = .{
        .gesture_1 = values_of(&store.gestures[0]),
        .gesture_2 = values_of(&store.gestures[1]),
        .gesture_3 = values_of(&store.gestures[2]),
    };

    for (store.profiles.slice(), 0..) |*profile, index| {
        colors[index + 1] = .of(&profile.settings);
        profiles[index] = profile_of(profile, &colors[index + 1]);
    }

    file.profile = profiles[0..store.profiles.count];
    file.clips = .{ .folder = store.clip_folder.slice() };

    var palette_texts: PaletteTexts = undefined;

    file.palettes = .{
        .background = palette_texts.getPtr(.background).section_of(
            store.palettes.getPtrConst(.background),
        ),
        .clothes = palette_texts.getPtr(.clothes).section_of(store.palettes.getPtrConst(.clothes)),
        .hair = palette_texts.getPtr(.hair).section_of(store.palettes.getPtrConst(.hair)),
        .lips = palette_texts.getPtr(.lips).section_of(store.palettes.getPtrConst(.lips)),
    };

    file.window = .{
        .appearance = store.appearance,
        .performance_overlay = store.performance_overlay,
    };

    var sink: std.Io.Writer = .fixed(&scratch.text);
    var writer: toml.Writer = undefined;

    writer.init(&sink, .{ .layout = .vertical, .strings = .auto, .version = .v1_1 });

    toml.encode(File, &writer, &file) catch return error.SettingsTooLarge;
    writer.finish();

    const text = sink.buffered();

    assert(text.len > 0);
    assert(text.len <= file_bytes_max);

    return text;
}

fn file_sections_fill(file: *File, settings: *const Settings, colors: *const Colors) void {
    assert(settings.image.count() <= path_bytes_max);
    assert(colors.background[0] == '#');

    file.background = .{
        .blur_strength = settings.blur_strength,
        .color = &colors.background,
        .depth = settings.depth,
        .effect = settings.background,
        .image = settings.image.slice(),
        .subject_only = settings.subject_only,
    };

    file.camera = .{
        .device = settings.camera.slice(),
        .height = settings.resolution.height,
        .letterbox = settings.letterbox,
        .look = settings.look,
        .mirror = settings.mirror,
        .output = settings.output.slice(),
        .width = settings.resolution.width,
    };

    file.face = .{
        .auto_frame = settings.face.auto_frame,
        .avatar = settings.avatar,
        .avatar_image = settings.avatar_image.slice(),
        .avatar_photo = settings.avatar_photo.slice(),
        .clothes = Colors.swatch_text(&colors.clothes),
        .glasses = settings.style.glasses,
        .hair = Colors.swatch_text(&colors.hair),
        .hat = settings.style.hat,
        .lips = colors.lips_text(),
        .skin_smoothing_strength = settings.skin_smoothing_strength,
    };

    file.microphone = microphone_section_of(settings);
    file.reactions = reactions_section_of(&settings.reactions);
    file.speaker = .{ .noise_removal = settings.speaker_noise_removal };
    file.tune = tune_section_of(&settings.tune);
}

fn microphone_section_of(settings: *const Settings) Microphone {
    assert(settings.strip.valid());
    assert(settings.voice.valid());

    const strip = &settings.strip;
    const voice = &settings.voice;
    const source_proximity = strength_of(strip.microphone_source_proximity_percent);
    const target_proximity = strength_of(strip.microphone_target_proximity_percent);

    return .{
        .bass_db = strip.bass_db,
        .ceiling_db = strip.ceiling_db,
        .compression_strength = strength_of(strip.compression_percent),
        .de_esser_attack_tenths = strip.de_esser_attack_tenths,
        .de_esser_frequency_hundreds = strip.de_esser_frequency_hundreds,
        .de_esser_ratio_tenths = strip.de_esser_ratio_tenths,
        .de_esser_release_ms = strip.de_esser_release_ms,
        .de_esser_threshold_db = strip.de_esser_threshold_db,
        .echo_cancellation = settings.echo_cancellation,
        .gain_db = strip.gain_db,
        .gate_strength = strength_of(strip.gate_percent),
        .leveler_strength = strength_of(strip.leveler_percent),
        .microphone_source = strip.microphone_source,
        .microphone_source_low_cut = strip.microphone_source_low_cut,
        .microphone_source_proximity_strength = source_proximity,
        .microphone_target = strip.microphone_target,
        .microphone_target_low_cut = strip.microphone_target_low_cut,
        .microphone_target_proximity_strength = target_proximity,
        .noise_removal = settings.noise_removal,
        .noise_removal_strength = settings.noise_removal_strength,
        .presence_db = strip.presence_db,
        .saturation_compander = strip.saturation_compander,
        .saturation_drive_strength = strength_of(strip.saturation_drive_percent),
        .saturation_tube = strip.saturation_tube,
        .treble_db = strip.treble_db,
        .voice_clip = settings.voice_clip.slice(),
        .voice_conversion = settings.voice_conversion,
        .voice_echo_strength = strength_of(voice.echo_percent),
        .voice_isolation = settings.voice_isolation,
        .voice_pitch_semitones = voice.pitch_semitones,
        .voice_radio_strength = strength_of(voice.radio_percent),
        .voice_reverb_strength = strength_of(voice.reverb_percent),
        .voice_robot_strength = strength_of(voice.robot_percent),
        .voice_vibrato_strength = strength_of(voice.vibrato_percent),
        .warmth_db = strip.warmth_db,
    };
}

fn reactions_section_of(reactions: *const Reactions.Settings) ReactionsSection {
    var result: ReactionsSection = .{ .enabled = reactions.enabled };

    inline for (comptime std.enums.values(Reactions.Kind)) |kind| {
        @field(result, @tagName(kind)) = reactions.triggers.get(kind);
    }

    assert(result.enabled == reactions.enabled);
    assert(result.thumbs_up == reactions.triggers.get(.thumbs_up));

    return result;
}

fn values_of(centroid: *const ?Hand.Gesture.Centroid) []const f32 {
    assert(centroid_length > 0);

    const values = if (centroid.*) |*taught| taught else return &.{};

    assert(values.len == centroid_length);

    return values;
}

fn profile_of(profile: *const Profile, colors: *const Colors) FileProfile {
    assert(name_valid(profile.name.slice()));
    assert(colors.background[0] == '#');

    var file: File = .{};

    file_sections_fill(&file, &profile.settings, colors);

    return .{
        .background = file.background,
        .camera = file.camera,
        .face = file.face,
        .microphone = file.microphone,
        .name = profile.name.slice(),
        .reactions = file.reactions,
        .speaker = file.speaker,
        .tune = file.tune,
    };
}

pub fn color_format(color: [3]u8) [7]u8 {
    assert(hex_digits.len == 16);
    assert(color.len == 3);

    var text: [7]u8 = undefined;

    text[0] = '#';

    for (color, 0..) |channel, index| {
        text[1 + index * 2] = hex_digits[channel >> 4];
        text[2 + index * 2] = hex_digits[channel & 0x0f];
    }

    assert(text[0] == '#');

    return text;
}

pub fn color_parse(text: []const u8) ?[3]u8 {
    if (text.len != 7) return null;
    if (text[0] != '#') return null;

    var color: [3]u8 = undefined;

    for (&color, 0..) |*channel, index| {
        const digits = text[1 + index * 2 ..][0..2];

        channel.* = std.fmt.parseUnsigned(u8, digits, 16) catch |err| switch (err) {
            error.InvalidCharacter, error.Overflow => return null,
        };
    }

    return color;
}

fn swatch_find(swatches: []const [3]u8, color: [3]u8) ?u32 {
    assert(swatches.len <= swatches_max);
    assert(color.len == 3);

    for (swatches, 0..) |candidate, index| {
        if (std.mem.eql(u8, &candidate, &color)) {
            const result: u32 = @intCast(index);

            assert(result < swatches_max);

            return result;
        }
    }

    return null;
}

fn swatch_remove(swatches: *Swatches, index: u32) void {
    assert(index < swatches.count);
    assert(swatches.count <= swatches_max);

    const count = swatches.count;
    const items = swatches.slice_mutable();

    std.mem.copyForwards([3]u8, items[index .. count - 1], items[index + 1 .. count]);
    swatches.truncate(count - 1);

    assert(swatches.count + 1 == count);
}

pub fn name_valid(name: []const u8) bool {
    assert(name_bytes_max > 0);

    if (name.len == 0) return false;
    if (name.len > name_bytes_max) return false;
    if (!std.unicode.utf8ValidateSlice(name)) return false;

    for (name) |byte| {
        if (byte < 0x20) return false;
        if (byte == 0x7f) return false;
    }

    return true;
}

pub fn resolution_valid(resolution: pipeline.Extent) bool {
    assert(resolution_width_min < resolution_width_max);
    assert(resolution_height_min < resolution_height_max);

    if (resolution.width < resolution_width_min) return false;
    if (resolution.width > resolution_width_max) return false;
    if (resolution.height < resolution_height_min) return false;
    if (resolution.height > resolution_height_max) return false;

    return resolution.width % 2 == 0;
}

const testing = std.testing;

fn round_trip(store: *const Store, loaded: *Store) !void {
    assert(store.profiles.count <= profiles_max);
    assert(loaded != store);

    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    const first = try testing.allocator.dupe(u8, try encode(store, scratch));
    defer testing.allocator.free(first);

    try decode(loaded, scratch, first);

    const second = try encode(loaded, scratch);

    try testing.expectEqualStrings(first, second);
}

test "the defaults survive an encode and a decode" {
    var store: Store = .empty;
    var loaded: Store = undefined;

    try round_trip(&store, &loaded);

    try testing.expectEqual(Settings.default.background, loaded.current.background);
    try testing.expectEqual(Settings.default.resolution, loaded.current.resolution);
    try testing.expectEqual(Settings.default.color, loaded.current.color);
    try testing.expectEqual(@as(u32, 0), loaded.profiles.count);
}

test "every look and the Wave reaction round trip through the file by name" {
    for (std.enums.values(Grade.Look)) |look| {
        var store: Store = .empty;
        var loaded: Store = undefined;

        store.current.look = look;

        try round_trip(&store, &loaded);
        try testing.expectEqual(look, loaded.current.look);
    }

    var store: Store = .empty;
    var loaded: Store = undefined;

    store.current.reactions.triggers.set(.wave, .open_palm);
    store.current.reactions.triggers.set(.laugh, .wave);

    try round_trip(&store, &loaded);

    const triggers = &loaded.current.reactions.triggers;

    try testing.expectEqual(Reactions.Trigger.open_palm, triggers.get(.wave));
    try testing.expectEqual(Reactions.Trigger.wave, triggers.get(.laugh));
}

test "changed settings and profiles round trip through the file" {
    var store: Store = .empty;

    store.current.background = .image;
    store.current.blur_strength = 0.25;
    store.current.skin_smoothing_strength = 0.8;
    store.current.color = .{ 0xff, 0x80, 0x01 };
    store.current.depth = true;
    store.current.letterbox = true;
    store.current.look = .film;
    store.current.mirror = true;
    store.current.resolution = .{ .height = 1080, .width = 1920 };
    store.current.subject_only = true;
    store.current.voice = Voice.controls_of(.robot);
    store.current.style = .{ .glasses = .round, .hat = .crown, .lips = .{ 0xb0, 0x15, 0x3a } };

    try store.current.image.set("/home/someone/Pictures/beach \"one\".png");
    try store.current.output.set("Bench Out");
    try store.profile_save("Meeting");

    store.current.background = .none;
    store.current.depth = false;
    store.current.face = .off;
    store.current.face.set(.auto_frame, true);
    store.current.letterbox = false;
    store.current.look = .teal_orange;
    store.current.style = .{ .glasses = .sunglasses, .hat = .none, .lips = null };
    store.current.subject_only = false;

    try store.profile_save("Streaming");

    var loaded: Store = undefined;

    try round_trip(&store, &loaded);

    try testing.expectEqual(@as(f32, 0.25), loaded.current.blur_strength);
    try testing.expectEqual(@as(f32, 0.8), loaded.current.skin_smoothing_strength);
    try testing.expectEqual([3]u8{ 0xff, 0x80, 0x01 }, loaded.current.color);
    try testing.expectEqual(Effects.Background.none, loaded.current.background);
    try testing.expectEqual(@as(u32, 2), loaded.profiles.count);
    try testing.expectEqualStrings("Streaming", loaded.profiles.get(1).name.slice());
    try testing.expectEqualStrings("Bench Out", loaded.current.output.slice());
    try testing.expectEqual(store.current.face, loaded.current.face);
    try testing.expectEqual(store.current.style, loaded.current.style);
    try testing.expect(loaded.current.face.auto_frame);
    try testing.expect(!loaded.current.subject_only);
    try testing.expect(!loaded.current.depth);
    try testing.expect(!loaded.current.letterbox);
    try testing.expectEqual(Grade.Look.teal_orange, loaded.current.look);

    try loaded.profile_apply("Meeting");

    try testing.expect(loaded.current.subject_only);
    try testing.expect(loaded.current.depth);
    try testing.expect(loaded.current.letterbox);
    try testing.expectEqual(Grade.Look.film, loaded.current.look);

    try testing.expectEqual(Effects.Background.image, loaded.current.background);
    try testing.expect(!loaded.current.face.auto_frame);
    try testing.expectEqual(Face.Style.Hat.crown, loaded.current.style.hat);
    try testing.expectEqual(@as(?[3]u8, .{ 0xb0, 0x15, 0x3a }), loaded.current.style.lips);
    try testing.expectEqualStrings(store.current.image.slice(), loaded.current.image.slice());
}

test "hair and clothes colours round trip through the file, in profiles too" {
    var store: Store = .empty;

    store.current.hair = .{ 0x6a, 0x2c, 0x91 };
    store.current.clothes = null;

    try store.profile_save("Purple");

    store.current.hair = null;
    store.current.clothes = .{ 0x12, 0x34, 0x56 };

    var loaded: Store = undefined;

    try round_trip(&store, &loaded);

    try testing.expectEqual(@as(?[3]u8, null), loaded.current.hair);
    try testing.expectEqual(@as(?[3]u8, .{ 0x12, 0x34, 0x56 }), loaded.current.clothes);

    try loaded.profile_apply("Purple");

    try testing.expectEqual(@as(?[3]u8, .{ 0x6a, 0x2c, 0x91 }), loaded.current.hair);
    try testing.expectEqual(@as(?[3]u8, null), loaded.current.clothes);
}

test "the portrait avatar and its photo round trip through the file" {
    var store: Store = .empty;
    var loaded: Store = undefined;

    store.current.avatar = .portrait;

    try store.current.avatar_photo.set("/home/someone/Pictures/portrait.jpg");
    try round_trip(&store, &loaded);

    const avatar_photo = loaded.current.avatar_photo.slice();

    try testing.expectEqual(Face.Avatar.Kind.portrait, loaded.current.avatar);
    try testing.expectEqualStrings("/home/someone/Pictures/portrait.jpg", avatar_photo);
    try testing.expectEqual(@as(u32, 0), loaded.current.avatar_image.count());
}

test "Disguise and its voice clip round trip through the file, in profiles too" {
    var store: Store = .empty;

    store.current.voice_conversion = true;

    try store.current.voice_clip.set("Voice \"one\" O'Neal.wav");
    try store.profile_save("Disguised");

    store.current.voice_conversion = false;
    store.current.voice_clip = .empty;

    var loaded: Store = undefined;

    try round_trip(&store, &loaded);
    try testing.expect(!loaded.current.voice_conversion);
    try testing.expectEqual(@as(u32, 0), loaded.current.voice_clip.count());
    try loaded.profile_apply("Disguised");

    const voice_clip = loaded.current.voice_clip.slice();

    try testing.expect(loaded.current.voice_conversion);
    try testing.expectEqualStrings("Voice \"one\" O'Neal.wav", voice_clip);
}

test "a voice clip that is not a clip name reads as none and keeps the other settings" {
    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    testing.log_level = .err;
    defer testing.log_level = .warn;

    const sources = [_][]const u8{
        "[microphone]\nvoice_clip = \"/home/someone/voices/cher.wav\"\nvoice_conversion = true\n",
        "[microphone]\nvoice_clip = \"notes.txt\"\nvoice_conversion = true\n",
        "[microphone]\nvoice_clip = \".hidden.wav\"\nvoice_conversion = true\n",
    };

    for (sources) |source| {
        var store: Store = .empty;

        try decode(&store, scratch, source);
        try testing.expect(store.current.voice_conversion);
        try testing.expectEqual(@as(u32, 0), store.current.voice_clip.count());
    }

    const stem: [ClipLibrary.name_bytes_max]u8 = @splat('a');
    var buffer: [ClipLibrary.name_bytes_max + 64]u8 = undefined;
    const long = try std.mem.print(&buffer, "[microphone]\nvoice_clip = \"{s}.wav\"\n", .{stem});

    var store: Store = .empty;

    try decode(&store, scratch, long);
    try testing.expectEqual(@as(u32, 0), store.current.voice_clip.count());
}

test "the clip folder round trips outside profiles, starts empty, and loads only an absolute path" {
    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    var store: Store = .empty;

    try testing.expectEqual(@as(u32, 0), store.clip_folder.count());

    try store.profile_save("Calls");
    try store.clip_folder.set("/home/someone/Voices");

    var loaded: Store = undefined;

    try round_trip(&store, &loaded);
    try testing.expectEqualStrings("/home/someone/Voices", loaded.clip_folder.slice());
    try loaded.profile_apply("Calls");
    try testing.expectEqualStrings("/home/someone/Voices", loaded.clip_folder.slice());

    const refused = [_][]const u8{
        "[clips]\nfolder = \"voices\"\n",
        "[clips]\nfolder = \"/home/someone/\\u0007bell\"\n",
        "[clips]\nfolder = \"\"\n",
    };

    for (refused) |text| {
        var fresh: Store = .empty;

        testing.log_level = .err;
        defer testing.log_level = .warn;

        try decode(&fresh, scratch, text);
        try testing.expectEqual(@as(u32, 0), fresh.clip_folder.count());
    }

    const long: [ClipLibrary.directory_bytes_max]u8 = @splat('a');
    const widest = "/" ++ long;

    try testing.expect(!clip_folder_valid(widest));
    try testing.expect(clip_folder_valid(widest[0..ClipLibrary.directory_bytes_max]));
    try testing.expect(clip_folder_valid("/home/someone/Voices"));
}

test "the performance overlay switch round trips, stays out of profiles, and starts on" {
    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    var store: Store = .empty;

    try testing.expect(store.performance_overlay);

    try store.profile_save("Calls");

    store.performance_overlay = false;

    var loaded: Store = undefined;

    try round_trip(&store, &loaded);
    try testing.expect(!loaded.performance_overlay);
    try loaded.profile_apply("Calls");
    try testing.expect(!loaded.performance_overlay);

    var fresh: Store = .empty;

    try decode(&fresh, scratch, "[camera]\nmirror = true\n");
    try testing.expect(fresh.performance_overlay);

    try decode(&fresh, scratch, "[window]\nperformance_overlay = false\n");
    try testing.expect(!fresh.performance_overlay);
}

test "the appearance choice round trips, stays out of profiles, and defaults to system" {
    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    var store: Store = .empty;

    try testing.expectEqual(Appearance.system, store.appearance);
    try store.profile_save("Calls");

    store.appearance = .light;

    var loaded: Store = undefined;

    try round_trip(&store, &loaded);
    try testing.expectEqual(Appearance.light, loaded.appearance);
    try loaded.profile_apply("Calls");
    try testing.expectEqual(Appearance.light, loaded.appearance);

    var fresh: Store = .empty;

    try decode(&fresh, scratch, "[camera]\nmirror = true\n");
    try testing.expectEqual(Appearance.system, fresh.appearance);

    try decode(&fresh, scratch, "[window]\nappearance = \"dark\"\n");
    try testing.expectEqual(Appearance.dark, fresh.appearance);
}

test "every voice control round trips through the file, and wild values clamp" {
    var store: Store = .empty;
    var loaded: Store = undefined;

    store.current.voice = .{
        .echo_percent = 45,
        .pitch_semitones = -7,
        .radio_percent = 10,
        .reverb_percent = 70,
        .robot_percent = 100,
        .vibrato_percent = 35,
    };

    try store.profile_save("Cave");

    store.current.voice = Voice.controls_of(.chipmunk);

    try round_trip(&store, &loaded);

    const saved = store.profiles.get(0).settings.voice;

    try testing.expectEqual(Voice.controls_of(.chipmunk), loaded.current.voice);
    try testing.expectEqual(saved, loaded.profiles.get(0).settings.voice);

    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    const source =
        \\[microphone]
        \\voice_pitch_semitones = -40
        \\voice_echo_strength = 2.5
        \\voice_reverb_strength = -1.0
        \\voice_robot_strength = nan
        \\voice_vibrato_strength = 0.333
        \\
    ;

    try decode(&loaded, scratch, source);

    try testing.expectEqual(@as(i5, -12), loaded.current.voice.pitch_semitones);
    try testing.expectEqual(@as(u7, 100), loaded.current.voice.echo_percent);
    try testing.expectEqual(@as(u7, 0), loaded.current.voice.reverb_percent);
    try testing.expectEqual(@as(u7, 0), loaded.current.voice.robot_percent);
    try testing.expectEqual(@as(u7, 33), loaded.current.voice.vibrato_percent);
    try testing.expectEqual(@as(u7, 0), loaded.current.voice.radio_percent);
    try testing.expect(!loaded.current.voice_conversion);
}

test "every tune control round trips through the file by name, and wild values clamp" {
    var store: Store = .empty;
    var prng = std.Random.DefaultPrng.init(0x7e);
    const random = prng.random();

    for (std.enums.values(Tune.Control)) |control| {
        const range = Tune.range_of(control);

        store.current.tune.set(control, random.intRangeAtMost(i32, range.minimum, range.maximum));
    }

    try store.profile_save("Hard tune");

    store.current.tune = .neutral;
    store.current.tune.correction.enabled = true;
    store.current.tune.correction.scale = .harmonic_minor;

    var loaded: Store = undefined;

    try round_trip(&store, &loaded);

    try testing.expectEqual(store.current.tune, loaded.current.tune);
    const saved = store.profiles.get(0).settings.tune;

    try testing.expectEqual(saved, loaded.profiles.get(0).settings.tune);

    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    const source =
        \\[tune]
        \\correction_enabled = true
        \\correction_key = "f_sharp"
        \\correction_retune_ms = 9000
        \\correction_throat_percent = 3
        \\tuning_detune_cents = -500
        \\tuning_removed = 70000
        \\voices_level_2 = 55
        \\
    ;

    try decode(&loaded, scratch, source);

    const tune = loaded.current.tune;

    try testing.expect(tune.correction.enabled);
    try testing.expectEqual(Tune.Key.f_sharp, tune.correction.key);
    try testing.expectEqual(@as(u9, 400), tune.correction.retune_ms);
    try testing.expectEqual(@as(u8, 50), tune.correction.throat_percent);
    try testing.expectEqual(@as(i8, -100), tune.tuning.detune_cents);
    try testing.expectEqual(@as(u12, 0xfff), tune.tuning.removed);
    try testing.expectEqual(@as(u7, 55), tune.voices.level_2);
    try testing.expectEqual(Tune.Controls.neutral.harmony, tune.harmony);
}

test "the avatar and its picture round trip through the file, in profiles too" {
    var store: Store = .empty;

    store.current.avatar = .image;

    try store.current.avatar_image.set("/home/someone/Pictures/bear \"two\".png");
    try store.profile_save("Hidden");

    store.current.avatar = .character;
    store.current.avatar_image = .empty;

    var loaded: Store = undefined;

    try round_trip(&store, &loaded);

    try testing.expectEqual(Face.Avatar.Kind.character, loaded.current.avatar);
    try testing.expectEqual(@as(u32, 0), loaded.current.avatar_image.count());

    try loaded.profile_apply("Hidden");

    const avatar_image = loaded.current.avatar_image.slice();

    try testing.expectEqual(Face.Avatar.Kind.image, loaded.current.avatar);
    try testing.expectEqualStrings("/home/someone/Pictures/bear \"two\".png", avatar_image);
}

test "the noise removal strength and the channel strip round trip through a profile" {
    var store: Store = .empty;

    store.current.noise_removal_strength = 0.35;

    store.current.strip = .{
        .bass_db = -4,
        .ceiling_db = -3,
        .compression_percent = 55,
        .de_esser_attack_tenths = 25,
        .de_esser_frequency_hundreds = 72,
        .de_esser_ratio_tenths = 40,
        .de_esser_release_ms = 90,
        .de_esser_threshold_db = -24,
        .gain_db = 3,
        .gate_percent = 30,
        .leveler_percent = 45,
        .microphone_source = .laptop,
        .microphone_source_low_cut = true,
        .microphone_source_proximity_percent = 20,
        .microphone_target = .large_condenser,
        .microphone_target_low_cut = true,
        .microphone_target_proximity_percent = 65,
        .presence_db = 7,
        .saturation_compander = true,
        .saturation_drive_percent = 35,
        .saturation_tube = .crunch,
        .treble_db = -12,
        .warmth_db = 12,
    };

    try testing.expect(store.current.strip.valid());

    for (std.enums.values(Strip.Control)) |control| {
        const neutral = Strip.Controls.neutral.get(control);

        try testing.expect(store.current.strip.get(control) != neutral);
    }

    var loaded: Store = undefined;

    try store.profile_save("Voice");
    try round_trip(&store, &loaded);

    try testing.expectEqual(@as(f32, 0.35), loaded.current.noise_removal_strength);
    try testing.expectEqual(store.current.strip, loaded.current.strip);
    try testing.expectEqual(store.current.strip, loaded.profiles.get(0).settings.strip);

    for (0..Strip.percent_max + 1) |percent| {
        const value: u7 = @intCast(percent);

        try testing.expectEqual(value, percent_of(strength_of(value)));
    }
}

test "wild channel strip values in the file clamp to their ranges" {
    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    const source =
        \\[microphone]
        \\noise_removal_strength = -2.0
        \\bass_db = 200
        \\gain_db = -40
        \\gate_strength = 3.5
        \\compression_strength = nan
        \\ceiling_db = -99
        \\de_esser_frequency_hundreds = 500
        \\leveler_strength = 7.5
        \\saturation_drive_strength = nan
        \\microphone_target = "ribbon"
        \\
    ;

    var loaded: Store = undefined;

    try decode(&loaded, scratch, source);

    try testing.expectEqual(@as(f32, 0), loaded.current.noise_removal_strength);
    try testing.expectEqual(@as(i5, 12), loaded.current.strip.bass_db);
    try testing.expectEqual(@as(i5, -12), loaded.current.strip.gain_db);
    try testing.expectEqual(@as(u7, 100), loaded.current.strip.gate_percent);
    try testing.expectEqual(@as(u7, 0), loaded.current.strip.compression_percent);
    try testing.expectEqual(@as(i5, 0), loaded.current.strip.warmth_db);
    try testing.expectEqual(@as(i5, Strip.ceiling_db_min), loaded.current.strip.ceiling_db);
    try testing.expectEqual(@as(u7, 120), loaded.current.strip.de_esser_frequency_hundreds);
    try testing.expectEqual(@as(u7, 100), loaded.current.strip.leveler_percent);
    try testing.expectEqual(@as(u7, 0), loaded.current.strip.saturation_drive_percent);
    try testing.expectEqual(Strip.Microphone.Model.ribbon, loaded.current.strip.microphone_target);
}

fn centroid_sample(seed: u32) Hand.Gesture.Centroid {
    assert(seed > 0);
    assert(centroid_length > 0);

    var raw: Hand.Gesture.Centroid = undefined;

    for (&raw, 0..) |*value, index| {
        const step: u32 = @intCast(index);

        value.* = @floatFromInt((step * seed + 3) % 11);
    }

    const result = Hand.Gesture.unit_of(&raw).?;

    assert(Hand.Gesture.centroid_valid(&result));

    return result;
}

test "reactions round trip in each profile and taught gestures stay outside them" {
    var store: Store = .empty;

    store.current.reactions.enabled = true;
    store.current.reactions.triggers.set(.laugh, .smile);
    store.current.reactions.triggers.set(.heart, .gesture_2);
    store.gestures[1] = centroid_sample(7);
    store.gestures[2] = centroid_sample(5);

    try store.profile_save("Party");

    store.current.reactions = .default;

    var loaded: Store = undefined;

    try round_trip(&store, &loaded);

    try testing.expectEqual(Reactions.Settings.default, loaded.current.reactions);
    try testing.expectEqual(@as(?Hand.Gesture.Centroid, null), loaded.gestures[0]);
    try testing.expectEqual(store.gestures[1], loaded.gestures[1]);
    try testing.expectEqual(store.gestures[2], loaded.gestures[2]);

    try loaded.profile_apply("Party");

    const reactions = loaded.current.reactions;

    try testing.expect(reactions.enabled);
    try testing.expectEqual(Reactions.Trigger.smile, reactions.triggers.get(.laugh));
    try testing.expectEqual(Reactions.Trigger.gesture_2, reactions.triggers.get(.heart));
    try testing.expectEqual(Reactions.Trigger.victory, reactions.triggers.get(.celebrate));
    try testing.expectEqual(store.gestures[1], loaded.gestures[1]);
}

test "a taught gesture of the wrong length or off the unit sphere is dropped" {
    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    const Line = struct { count: u32, name: []const u8, scale: f32 };

    const lines = [_]Line{
        .{ .count = centroid_length - 1, .name = "gesture_1", .scale = 1 },
        .{ .count = centroid_length, .name = "gesture_2", .scale = 2 },
        .{ .count = centroid_length, .name = "gesture_3", .scale = 1 },
    };

    const kept = centroid_sample(3);
    var source_buffer: [8 * 1024]u8 = undefined;
    var sink: std.Io.Writer = .fixed(&source_buffer);

    try sink.writeAll("[gestures]\n");

    for (lines) |line| {
        try sink.print("{s} = [", .{line.name});

        for (kept[0..line.count], 0..) |value, index| {
            if (index > 0) try sink.writeAll(", ");

            try sink.print("{d}", .{value * line.scale});
        }

        try sink.writeAll("]\n");
    }

    try sink.writeAll("[reactions]\nenabled = true\n");

    var store: Store = .empty;

    testing.log_level = .err;
    defer testing.log_level = .warn;

    try decode(&store, scratch, sink.buffered());

    try testing.expectEqual(@as(?Hand.Gesture.Centroid, null), store.gestures[0]);
    try testing.expectEqual(@as(?Hand.Gesture.Centroid, null), store.gestures[1]);
    try testing.expect(store.gestures[2] != null);
    try testing.expect(store.current.reactions.enabled);

    for (kept, store.gestures[2].?) |expected, actual| {
        try testing.expectApproxEqAbs(expected, actual, 1e-6);
    }
}

test "every profile and every taught gesture fit the file and the document together" {
    var store: Store = .empty;

    for (&store.gestures, 0..) |*gesture, index| {
        var dense: Hand.Gesture.Centroid = undefined;

        for (&dense, 0..) |*value, position| {
            const share: f32 = @floatFromInt(position + index + 1);

            value.* = 1 / (share * 1.0001);
        }

        gesture.* = Hand.Gesture.unit_of(&dense).?;
    }

    store.current.reactions.enabled = true;
    store.current.style.lips = .{ 0xb0, 0x15, 0x3a };

    for (&store.palettes.values, 0..) |*palette, target| {
        palette.* = .{ .favorites = .empty, .recents = .empty };

        for (0..swatches_max) |index| {
            const shade: u8 = @intCast(target * 2 * swatches_max + index);

            palette.favorites.push_slot_assume_capacity().* = .{ shade, 0x10, 0x20 };
            palette.recents.push_slot_assume_capacity().* = .{ shade, 0x30, 0x40 };
        }
    }

    const path_text: [path_bytes_max]u8 = @splat('p');
    const name_text: [name_bytes_max]u8 = @splat('n');

    try store.current.image.set(&path_text);
    try store.current.avatar_image.set(&path_text);
    try store.current.avatar_photo.set(&path_text);
    try store.current.camera.set(&name_text);
    try store.current.output.set(&name_text);

    var name_buffer: [name_bytes_max]u8 = @splat('r');

    for (0..profiles_max) |index| {
        name_buffer[name_bytes_max - 1] = '0' + @as(u8, @intCast(index));

        try store.profile_save(&name_buffer);
    }

    var loaded: Store = undefined;

    try round_trip(&store, &loaded);

    try testing.expectEqual(profiles_max, loaded.profiles.count);
    try testing.expectEqual(store.gestures, loaded.gestures);
    try testing.expect(loaded.profiles.get(profiles_max - 1).settings.reactions.enabled);

    for (std.enums.values(PaletteTarget)) |target| {
        try palette_expect(.{
            .actual = loaded.palettes.getPtrConst(target),
            .expected = store.palettes.getPtrConst(target),
        });
    }
}

test "missing keys take their defaults and unknown keys are ignored" {
    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    var store: Store = .empty;
    const source =
        \\[camera]
        \\mirror = true
        \\width = 1281
        \\future_option = 3
        \\
        \\[background]
        \\color = "not a colour"
        \\blur_strength = nan
        \\
        \\[face]
        \\clothes = "#12345"
        \\hair = "#zz0000"
        \\lips = "red"
        \\skin_smoothing = true
        \\
    ;

    try decode(&store, scratch, source);

    try testing.expect(store.current.mirror);
    try testing.expect(!store.current.letterbox);
    try testing.expectEqual(Grade.Look.none, store.current.look);
    try testing.expectEqual(Face.Style.none, store.current.style);
    try testing.expectEqual(@as(?[3]u8, null), store.current.hair);
    try testing.expectEqual(@as(?[3]u8, null), store.current.clothes);
    try testing.expectEqual(@as(f32, 0), store.current.skin_smoothing_strength);
    try testing.expectEqual(Settings.default.color, store.current.color);
    try testing.expectEqual(Settings.default.background, store.current.background);
    try testing.expectEqual(Settings.default.blur_strength, store.current.blur_strength);
    try testing.expectEqual(Settings.default.resolution, store.current.resolution);
}

test "a malformed file is refused and leaves the settings as they were" {
    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    var store: Store = .empty;

    store.current.mirror = true;

    try store.profile_save("Kept");

    testing.log_level = .err;
    defer testing.log_level = .warn;

    const sources = [_][]const u8{
        "[camera]\nmirror = 3\n",
        "[face]\nglasses = \"monocle\"\n",
        "[face]\navatar = \"robot\"\n",
        "[camera]\nlook = \"sepia\"\n",
        "[camera\n",
        "[[profile]]\nname = \"\"\n",
        "[[profile]]\nspeaker = {}\n",
        "[reactions]\nheart = \"shrug\"\n",
    };

    for (sources) |source| {
        try testing.expectError(error.SettingsMalformed, decode(&store, scratch, source));
        try testing.expect(store.current.mirror);
        try testing.expectEqual(@as(u32, 1), store.profiles.count);
    }
}

test "profiles are capped, replaced by name, and deleted in order" {
    var store: Store = .empty;
    var name_buffer: [8]u8 = undefined;

    for (0..profiles_max) |index| {
        const name = try std.mem.print(&name_buffer, "p{d}", .{index});

        try store.profile_save(name);
    }

    try testing.expectError(error.ProfilesExhausted, store.profile_save("extra"));
    try testing.expectError(error.ProfileMissing, store.profile_apply("absent"));
    try testing.expectError(error.NameInvalid, store.profile_save(""));
    try testing.expectError(error.NameInvalid, store.profile_save("tab\there"));

    store.current.mirror = true;

    try store.profile_save("p3");

    try testing.expect(store.profiles.get(3).settings.mirror);

    try store.profile_delete("p1");

    try testing.expectEqual(profiles_max - 1, store.profiles.count);
    try testing.expectEqualStrings("p0", store.profiles.get(0).name.slice());
    try testing.expectEqualStrings("p2", store.profiles.get(1).name.slice());
    try testing.expectError(error.ProfileMissing, store.profile_delete("p1"));
}

const PaletteExpectation = struct {
    actual: *const Palette,
    expected: *const Palette,
};

fn palette_expect(palettes: PaletteExpectation) !void {
    assert(palettes.expected.valid());
    assert(palettes.expected.favorites.count <= swatches_max);

    try testing.expectEqualSlices(
        [3]u8,
        palettes.expected.favorites.slice(),
        palettes.actual.favorites.slice(),
    );

    try testing.expectEqualSlices(
        [3]u8,
        palettes.expected.recents.slice(),
        palettes.actual.recents.slice(),
    );
}

test "palettes start with the presets as recents and no favorites, and round trip" {
    var store: Store = .empty;
    var loaded: Store = undefined;

    for (std.enums.values(PaletteTarget)) |target| {
        const palette = store.palettes.getPtrConst(target);

        try testing.expectEqual(@as(u32, 0), palette.favorites.count);
        try testing.expectEqualSlices([3]u8, &palette_presets.get(target), palette.recents.slice());
    }

    try round_trip(&store, &loaded);

    for (std.enums.values(PaletteTarget)) |target| {
        try palette_expect(.{
            .actual = loaded.palettes.getPtrConst(target),
            .expected = store.palettes.getPtrConst(target),
        });
    }
}

test "palettes round trip outside profiles and keep their order" {
    var store: Store = .empty;

    try store.profile_save("Calls");

    const lips = store.palettes.getPtr(.lips);

    lips.favorite_set(.{ 0x11, 0x22, 0x33 }, true);
    lips.favorite_set(palette_presets.get(.lips)[3], true);
    store.palettes.getPtr(.background).recent_push(.{ 0xfe, 0xdc, 0xba });

    var loaded: Store = undefined;

    try round_trip(&store, &loaded);

    for (std.enums.values(PaletteTarget)) |target| {
        try palette_expect(.{
            .actual = loaded.palettes.getPtrConst(target),
            .expected = store.palettes.getPtrConst(target),
        });
    }

    try loaded.profile_apply("Calls");

    try palette_expect(.{
        .actual = loaded.palettes.getPtrConst(.lips),
        .expected = store.palettes.getPtrConst(.lips),
    });
}

test "a palette entry that is not a colour is skipped, repeats collapse, and lists cap at six" {
    const scratch = try testing.allocator.create(Scratch);
    defer testing.allocator.destroy(scratch);

    var store: Store = .empty;

    const source =
        \\[palettes.hair]
        \\favorites = ["#010203", "red", "#010203", "#0a0b0c"]
        \\recents = ["#0a0b0c", "#111111", "#222222", "#12345", "#333333", "#444444",
        \\  "#555555", "#666666", "#777777"]
        \\
        \\[palettes.lips]
        \\recents = []
        \\
    ;

    try decode(&store, scratch, source);

    const hair = store.palettes.getPtrConst(.hair);
    const favorites = [_][3]u8{ .{ 1, 2, 3 }, .{ 0x0a, 0x0b, 0x0c } };

    const recents = [_][3]u8{
        .{ 0x11, 0x11, 0x11 },
        .{ 0x22, 0x22, 0x22 },
        .{ 0x33, 0x33, 0x33 },
        .{ 0x44, 0x44, 0x44 },
        .{ 0x55, 0x55, 0x55 },
        .{ 0x66, 0x66, 0x66 },
    };

    try testing.expectEqualSlices([3]u8, &favorites, hair.favorites.slice());
    try testing.expectEqualSlices([3]u8, &recents, hair.recents.slice());
    try testing.expectEqual(@as(u32, 0), store.palettes.get(.lips).recents.count);

    for ([_]PaletteTarget{ .background, .clothes }) |target| {
        const expected = palettes_default.getPtrConst(target);

        try palette_expect(.{ .actual = store.palettes.getPtrConst(target), .expected = expected });
    }
}

const PaletteModel = struct {
    favorites: [swatches_max][3]u8,
    favorite_count: u32,
    used: [palette_model_colors]?u64,
    clock: u64,

    fn init(presets: *const [swatches_max][3]u8) PaletteModel {
        var model: PaletteModel = .{
            .favorites = undefined,
            .favorite_count = 0,
            .used = @splat(null),
            .clock = swatches_max,
        };

        for (presets, 0..) |color, index| {
            model.used[palette_model_index(color).?] = swatches_max - index;
        }

        return model;
    }

    fn push(model: *PaletteModel, color: [3]u8) void {
        assert(palette_model_index(color) != null);
        assert(model.clock >= swatches_max);

        if (model.favorite_index(color) != null) return;

        model.clock += 1;
        model.used[palette_model_index(color).?] = model.clock;
        model.trim();
    }

    fn favorite_set(model: *PaletteModel, color: [3]u8, on: bool) void {
        assert(palette_model_index(color) != null);

        const found = model.favorite_index(color);

        if (on) {
            if (found != null) return;

            model.favorites[model.favorite_count] = color;
            model.favorite_count += 1;
            model.used[palette_model_index(color).?] = null;

            return;
        }

        const index = found orelse return;
        const count = model.favorite_count;

        for (index..count - 1) |slot| model.favorites[slot] = model.favorites[slot + 1];

        model.favorite_count -= 1;
        model.push(color);
    }

    fn favorite_index(model: *const PaletteModel, color: [3]u8) ?u32 {
        assert(palette_model_index(color) != null);

        for (model.favorites[0..model.favorite_count], 0..) |candidate, index| {
            if (std.mem.eql(u8, &candidate, &color)) {
                assert(model.used[palette_model_index(color).?] == null);

                return @intCast(index);
            }
        }

        return null;
    }

    fn trim(model: *PaletteModel) void {
        var kept: u32 = 0;

        for (model.used) |stamp| {
            if (stamp != null) kept += 1;
        }

        while (kept > swatches_max) : (kept -= 1) {
            var oldest: u32 = 0;
            var oldest_stamp: u64 = std.math.maxInt(u64);

            for (model.used, 0..) |stamp, index| {
                const value = stamp orelse continue;

                if (value < oldest_stamp) {
                    oldest = @intCast(index);
                    oldest_stamp = value;
                }
            }

            model.used[oldest] = null;
        }
    }

    fn recents(model: *const PaletteModel, out: *[swatches_max][3]u8) []const [3]u8 {
        var count: u32 = 0;
        var newest_below: u64 = std.math.maxInt(u64);

        while (count < swatches_max) : (count += 1) {
            var best: ?u32 = null;
            var best_stamp: u64 = 0;

            for (model.used, 0..) |stamp, index| {
                const value = stamp orelse continue;

                if (value >= newest_below) continue;

                if (best != null) {
                    if (value <= best_stamp) continue;
                }

                best = @intCast(index);
                best_stamp = value;
            }

            const found = best orelse break;

            out[count] = palette_model_color(found);
            newest_below = best_stamp;
        }

        return out[0..count];
    }
};

const palette_model_colors: u32 = 14;

fn palette_model_color(index: u32) [3]u8 {
    assert(index < palette_model_colors);

    const shade: u8 = @intCast(index);

    return .{ shade, 0x5a, 0xa5 };
}

fn palette_model_index(color: [3]u8) ?u32 {
    if (color[1] != 0x5a) return null;
    if (color[2] != 0xa5) return null;
    if (color[0] >= palette_model_colors) return null;

    return color[0];
}

fn palette_model_favorite_add(palette: *Palette, model: *PaletteModel, color: [3]u8) void {
    assert(palette_model_index(color) != null);
    assert(palette.favorites.count == model.favorite_count);

    if (!palette.favorite(color)) {
        if (palette.favorites.full()) return;
    }

    palette.favorite_set(color, true);
    model.favorite_set(color, true);
}

test "palette edits match a timestamp model of favorites and recents" {
    var prng = std.Random.DefaultPrng.init(testing.random_seed);

    const random = prng.random();

    for (0..200) |_| {
        var presets: [swatches_max][3]u8 = undefined;

        for (&presets, 0..) |*color, index| color.* = palette_model_color(@intCast(index));

        var palette: Palette = .of_presets(&presets);
        var model: PaletteModel = .init(&presets);

        for (0..64) |_| {
            const color = palette_model_color(random.uintLessThan(u32, palette_model_colors));

            switch (random.uintLessThan(u32, 3)) {
                0 => {
                    palette.recent_push(color);
                    model.push(color);
                },
                1 => palette_model_favorite_add(&palette, &model, color),
                else => {
                    palette.favorite_set(color, false);
                    model.favorite_set(color, false);
                },
            }

            var expected: [swatches_max][3]u8 = undefined;

            try testing.expect(palette.valid());
            try testing.expectEqualSlices([3]u8, model.recents(&expected), palette.recents.slice());

            try testing.expectEqualSlices(
                [3]u8,
                model.favorites[0..model.favorite_count],
                palette.favorites.slice(),
            );
        }
    }
}

test "the shown swatches put favorites first and fill the rest with recents" {
    var palette: Palette = .of_presets(palette_presets.getPtrConst(.clothes));
    const presets = palette_presets.get(.clothes);

    palette.favorite_set(presets[4], true);
    palette.favorite_set(.{ 9, 9, 9 }, true);

    const shown = palette.shown();

    try testing.expectEqual(@as(u32, 2), shown.favorites);
    try testing.expectEqual(swatches_max, shown.count);
    try testing.expectEqualSlices([3]u8, &.{ presets[4], .{ 9, 9, 9 } }, shown.colors[0..2]);
    try testing.expectEqualSlices([3]u8, &.{ presets[0], presets[1] }, shown.colors[2..4]);
    try testing.expectEqualSlices([3]u8, &.{ presets[2], presets[3] }, shown.colors[4..6]);

    palette.favorite_set(presets[4], false);

    try testing.expectEqualSlices(u8, &presets[4], palette.recents.get(0));
    try testing.expectEqual(@as(u32, 1), palette.shown().favorites);
}

test "a colour formats like std.fmt and parses back" {
    var expected: [7]u8 = undefined;

    for (0..256) |value| {
        const byte: u8 = @intCast(value);
        const color: [3]u8 = .{ byte, 255 - byte, byte / 2 };
        const text = color_format(color);

        const reference = try std.mem.print(&expected, "#{x:0>2}{x:0>2}{x:0>2}", .{
            color[0],
            color[1],
            color[2],
        });

        try testing.expectEqualStrings(reference, &text);
        try testing.expectEqual(color, color_parse(&text).?);
    }

    try testing.expectEqual(@as(?[3]u8, null), color_parse("#12345"));
    try testing.expectEqual(@as(?[3]u8, null), color_parse("123456 "));
    try testing.expectEqual(@as(?[3]u8, null), color_parse("#12345g"));
}
