const std = @import("std");

const bounded = @import("bounded");
const Tune = @import("melos").Tune;

const audio = @import("audio.zig");
const ClipLibrary = @import("clip_library.zig");
const Hand = @import("hand.zig");
const model_module = @import("model.zig");
const pipeline = @import("pipeline.zig");
const platform = @import("platform.zig");
const settings_module = @import("settings.zig");

const assert = std.debug.assert;

const Coverage = platform.interface.Coverage;
const Mode = platform.interface.Mode;

pub const Snapshot = struct {
    appearance: settings_module.Appearance,
    avatar_image: Image,
    avatar_photo: Image,
    camera_count: u32,
    camera_index: u32,
    cameras: [cameras_max]Label,
    choices_applied: u64,
    clips: Clips,
    conversion: audio.Converter.Status,
    coverage: Coverage,
    defaults: audio.pipeline.Defaults,
    generation: u64,
    gestures_taught: [Hand.Gesture.slot_count]bool,
    gpu: bool,
    image: Image,
    level: u8,
    message: Message,
    model_progress: u16,
    models: model_module.Model.States,
    monitor: bool,
    palettes: settings_module.Palettes,
    performance: Performance,
    performance_overlay: bool,
    profile_count: u32,
    profiles: [settings_module.profiles_max]Label,
    recording: Recording,
    resolution_count: u32,
    resolutions: [resolutions_max]pipeline.Extent,
    settings: settings_module.Settings,
    status: Status,
    tune: Tune.Status,

    pub const initial: Snapshot = .{
        .appearance = .system,
        .avatar_image = .absent,
        .avatar_photo = .absent,
        .camera_count = 0,
        .camera_index = 0,
        .cameras = @splat(.empty),
        .choices_applied = 0,
        .clips = .empty,
        .conversion = .off,
        .coverage = .unknown,
        .defaults = .none,
        .generation = 0,
        .gestures_taught = @splat(false),
        .gpu = false,
        .image = .absent,
        .level = 0,
        .message = .none,
        .model_progress = 0,
        .models = .initFill(.absent),
        .monitor = false,
        .palettes = settings_module.palettes_default,
        .performance = .none,
        .performance_overlay = true,
        .profile_count = 0,
        .profiles = @splat(.empty),
        .recording = .idle,
        .resolution_count = 0,
        .resolutions = @splat(.{ .height = 0, .width = 0 }),
        .settings = .default,
        .status = .idle,
        .tune = .idle,
    };
};

pub const Clips = struct {
    count: u32,
    directory: ClipLibrary.Directory,
    entry_groups: [ClipLibrary.clips_max]u8,
    generation: u32,
    group_count: u32,
    groups: [ClipLibrary.groups_max]ClipLibrary.Group,
    labels: [ClipLibrary.clips_max]ClipLibrary.Label,
    selected: ?u32,

    pub const empty: Clips = .{
        .count = 0,
        .directory = .empty,
        .entry_groups = @splat(0),
        .generation = 0,
        .group_count = 0,
        .groups = @splat(.empty),
        .labels = @splat(.empty),
        .selected = null,
    };

    pub fn fill(clips: *Clips, library: *const ClipLibrary, wanted: []const u8) void {
        assert(library.count <= ClipLibrary.clips_max);
        assert(library.group_count <= ClipLibrary.groups_max);
        assert(wanted.len <= ClipLibrary.name_bytes_max);

        const count = library.count;
        const group_count = library.group_count;

        clips.count = count;
        clips.directory = library.directory;
        clips.generation = library.generation;
        clips.group_count = group_count;
        clips.selected = library.chosen(wanted);

        for (library.entries[0..count], clips.labels[0..count], 0..) |*entry, *label, index| {
            label.* = entry.label;
            clips.entry_groups[index] = entry.group;
        }

        for (clips.labels[count..]) |*label| label.* = .empty;
        for (clips.entry_groups[count..]) |*group| group.* = 0;

        @memcpy(clips.groups[0..group_count], library.groups[0..group_count]);

        for (clips.groups[group_count..]) |*group| group.* = .empty;

        assert((clips.selected == null) == (clips.count == 0));
        assert((clips.selected orelse 0) < @max(clips.count, 1));

        for (clips.entry_groups[0..count]) |group| assert(group <= group_count);
    }
};

pub const Image = enum(u8) {
    absent = 0,
    failed = 1,
    loaded = 2,
    face_missing = 3,
};

pub const Status = enum(u8) {
    idle = 0,
    live = 1,
    missing = 2,
    shutter_closed = 3,
};

pub const Statuses = struct {
    avatar_image: Image,
    avatar_photo: Image,
    conversion: audio.Converter.Status,
    coverage: Coverage,
    image: Image,

    pub const initial: Statuses = .of(&Snapshot.initial);

    pub fn of(snapshot: *const Snapshot) Statuses {
        assert(@backingInt(snapshot.image) <= @backingInt(Image.face_missing));
        assert(@backingInt(snapshot.avatar_photo) <= @backingInt(Image.face_missing));

        return .{
            .avatar_image = snapshot.avatar_image,
            .avatar_photo = snapshot.avatar_photo,
            .conversion = snapshot.conversion,
            .coverage = snapshot.coverage,
            .image = snapshot.image,
        };
    }

    pub fn observe(noted: *Statuses, current: Statuses) ?Note {
        assert(@backingInt(current.image) <= @backingInt(Image.face_missing));
        assert(@backingInt(noted.image) <= @backingInt(Image.face_missing));

        var result: ?Note = null;

        if (current.image != noted.image) {
            if (current.image == .failed) result = .image_failed;
        }

        if (current.avatar_image != noted.avatar_image) {
            if (current.avatar_image == .failed) result = .avatar_failed;
        }

        if (current.avatar_photo != noted.avatar_photo) {
            switch (current.avatar_photo) {
                .absent, .loaded => {},
                .face_missing => result = .photo_face_missing,
                .failed => result = .photo_failed,
            }
        }

        if (current.conversion != noted.conversion) {
            switch (current.conversion) {
                .converting, .loading, .off => {},
                .clip_missing => result = .clip_missing,
                .clip_short => result = .clip_short,
                .clip_unreadable => result = .clip_failed,
                .gpu_failed => result = .conversion_failed,
                .gpu_slow => result = .conversion_slow,
            }
        }

        if (current.coverage != noted.coverage) {
            switch (current.coverage) {
                .blocked => result = .microphone_blocked,
                .covered, .unknown => {},
                .refused => result = .microphone_refused,
            }
        }

        assert(result == null or !std.meta.eql(noted.*, current));

        noted.* = current;

        return result;
    }
};

pub const Note = enum {
    avatar_failed,
    clip_failed,
    clip_missing,
    clip_short,
    conversion_failed,
    conversion_slow,
    image_failed,
    microphone_blocked,
    microphone_refused,
    photo_face_missing,
    photo_failed,

    pub fn kind(note: Note) Message.Kind {
        assert(@backingInt(note) <= @backingInt(Note.photo_failed));
        assert(@typeInfo(Note).@"enum".field_names.len == 11);

        return switch (note) {
            .clip_missing => .information,
            .avatar_failed,
            .clip_failed,
            .clip_short,
            .conversion_failed,
            .conversion_slow,
            .image_failed,
            .microphone_blocked,
            .microphone_refused,
            .photo_face_missing,
            .photo_failed,
            => .failure,
        };
    }
};

pub const Recording = struct {
    progress_permille: u16,
    slot: u8,
    state: State,

    pub const State = enum(u8) {
        idle = 0,
        waiting = 1,
        recording = 2,
        done = 3,
        failed = 4,
    };

    pub const idle: Recording = .{ .progress_permille = 0, .slot = 0, .state = .idle };

    pub fn active(recording: *const Recording) bool {
        assert(recording.slot < Hand.Gesture.slot_count);
        assert(recording.progress_permille <= 1000);

        return switch (recording.state) {
            .waiting, .recording => true,
            .idle, .done, .failed => false,
        };
    }
};

pub const Message = struct {
    generation: u64,
    kind: Kind,
    text: Text,

    pub const Kind = enum(u8) {
        failure = 0,
        information = 1,
    };

    pub const none: Message = .{ .generation = 0, .kind = .information, .text = .empty };
};

pub const Choice = union(enum) {
    appearance: u8,
    avatar: u8,
    avatar_image: settings_module.Path,
    avatar_photo: settings_module.Path,
    background: u8,
    blur: u32,
    camera: u32,
    clothes: Swatch,
    color: [3]u8,
    depth: u8,
    dismiss: u64,
    echo_cancellation: u8,
    face: FaceToggle,
    glasses: u8,
    hair: Swatch,
    hat: u8,
    image: settings_module.Path,
    letterbox: u8,
    lips: Swatch,
    look: u8,
    mirror: u8,
    noise: u8,
    noise_strength: u32,
    palette_favorite: PaletteFavorite,
    palette_recent: PaletteRecent,
    performance_overlay: u8,
    preset: u8,
    profile_apply: u32,
    profile_delete: u32,
    profile_save: settings_module.Name,
    reactions: u8,
    resolution: u32,
    skin_smoothing: u32,
    speaker: u8,
    subject_only: u8,
    trigger: TriggerChange,
    tune_control: TuneChange,
    tune_preset: u8,
    voice_clip: ClipPick,
    voice_control: VoiceChange,
    voice_conversion: u8,
    voice_isolation: u8,
    voice_preset: u8,
};

pub const Performance = struct {
    cpu_permille: u16,
    fps: u16,
    gpu_permille: u16,
    gpu_used: bool,

    pub const none: Performance = .{
        .cpu_permille = 0,
        .fps = 0,
        .gpu_permille = 0,
        .gpu_used = false,
    };
};

pub const ClipPick = struct {
    generation: u32,
    index: u32,
};

pub const DefaultDevice = struct {
    on: u8,
    route: u8,
};

pub const FaceToggle = struct {
    effect: u8,
    on: u8,
};

pub const GestureRecord = struct {
    on: u8,
    slot: u8,
};

pub const PaletteFavorite = struct {
    color: [3]u8,
    on: u8,
    target: u8,
};

pub const PaletteRecent = struct {
    color: [3]u8,
    target: u8,
};

pub const Swatch = struct {
    color: [3]u8,
    on: u8,
};

pub const TriggerChange = struct {
    kind: u8,
    trigger: u8,
};

pub const TuneChange = struct {
    control: u8,
    value: i16,
};

pub const VoiceChange = struct {
    control: u8,
    value: i8,
};

pub const Label = bounded.BufferType(label_bytes_max);
pub const Text = bounded.BufferType(text_bytes_max);

pub const cameras_max: u32 = 8;
pub const label_bytes_max: u32 = 64;
pub const resolutions_max: u32 = 8;
pub const text_bytes_max: u32 = 160;

comptime {
    assert(cameras_max <= 16);
    assert(label_bytes_max >= settings_module.name_bytes_max);
    assert(@sizeOf(Snapshot) <= 16 * 1024);
    assert(@sizeOf(Choice) <= 2 * 1024);
}

pub fn flag_of(byte: u8) ?bool {
    if (byte == 0) return false;
    if (byte == 1) return true;

    return null;
}

pub fn text_valid(comptime Buffer: type, buffer: *const Buffer) bool {
    assert(Buffer.capacity_max > 0);
    assert(@hasField(Buffer, "array"));

    if (buffer.array.count > Buffer.capacity_max) return false;

    return std.unicode.utf8ValidateSlice(buffer.array.buffer[0..buffer.array.count]);
}

pub fn resolutions_of(modes: []const Mode, resolutions: *[resolutions_max]pipeline.Extent) u32 {
    assert(modes.len <= platform.interface.mode_count_max);
    assert(resolutions.len == resolutions_max);

    var count: u32 = 0;

    const fast = for (modes) |*mode| {
        if (pipeline.mode_fast(mode)) break true;
    } else false;

    for (modes) |*mode| {
        const listed = if (fast) pipeline.mode_fast(mode) else pipeline.mode_supported(mode);

        if (!listed) continue;

        const extent: pipeline.Extent = .{ .height = mode.height, .width = mode.width };

        if (extent_seen(resolutions[0..count], extent)) continue;

        count = extent_insert(resolutions, count, extent);
    }

    assert(count <= resolutions_max);

    return count;
}

fn extent_insert(
    extents: *[resolutions_max]pipeline.Extent,
    count: u32,
    extent: pipeline.Extent,
) u32 {
    assert(count <= resolutions_max);
    assert(!extent_seen(extents[0..count], extent));

    const index = for (extents[0..count], 0..) |other, index| {
        if (extent_rank(extent) > extent_rank(other)) break index;
    } else count;

    if (index == resolutions_max) return count;

    const result = @min(count + 1, resolutions_max);

    @memmove(extents[index + 1 .. result], extents[index .. result - 1]);
    extents[index] = extent;

    assert(result >= count);

    return result;
}

fn extent_seen(extents: []const pipeline.Extent, extent: pipeline.Extent) bool {
    assert(extents.len <= resolutions_max);
    assert(extent.width > 0);

    for (extents) |seen| {
        if (seen.width != extent.width) continue;
        if (seen.height == extent.height) return true;
    }

    return false;
}

fn extent_rank(extent: pipeline.Extent) u128 {
    assert(extent.height > 0);
    assert(extent.width > 0);

    const area = @as(u64, extent.width) * extent.height;

    return @as(u128, area) << 32 | extent.width;
}

const testing = std.testing;

test "flags and texts from the window are checked before use" {
    try testing.expectEqual(@as(?bool, false), flag_of(0));
    try testing.expectEqual(@as(?bool, true), flag_of(1));
    try testing.expectEqual(@as(?bool, null), flag_of(2));

    var text: Text = .empty;

    try text.set("Camera off");
    try testing.expect(text_valid(Text, &text));

    text.array.count = text_bytes_max + 1;

    try testing.expect(!text_valid(Text, &text));

    text.array.count = 2;
    text.array.buffer[0] = 0xC3;
    text.array.buffer[1] = 0x28;

    try testing.expect(!text_valid(Text, &text));
}

test "resolutions are distinct supported extents, largest first" {
    const interval: platform.interface.Interval = .{ .denominator = 30, .numerator = 1 };

    const modes = [_]Mode{
        .{ .format = .yuyv, .height = 480, .interval = interval, .width = 640 },
        .{ .format = .mjpeg, .height = 1080, .interval = interval, .width = 1920 },
        .{ .format = .mjpeg, .height = 480, .interval = interval, .width = 640 },
        .{ .format = .mjpeg, .height = 720, .interval = interval, .width = 1280 },
        .{
            .format = @fromBackingInt(0x34363248),
            .height = 1440,
            .interval = interval,
            .width = 2560,
        },
    };

    var resolutions: [resolutions_max]pipeline.Extent = undefined;
    const count = resolutions_of(&modes, &resolutions);

    try testing.expectEqual(@as(u32, 3), count);
    try testing.expectEqual(@as(u32, 1920), resolutions[0].width);
    try testing.expectEqual(@as(u32, 1280), resolutions[1].width);
    try testing.expectEqual(@as(u32, 640), resolutions[2].width);
}

test "every listed resolution is one that choosing it gives, and the largest are listed" {
    const formats = [_]platform.interface.Fourcc{ .mjpeg, .nv12, .yuyv };
    var prng = std.Random.DefaultPrng.init(testing.random_seed);
    const random = prng.random();

    for (0..512) |_| {
        var modes: platform.interface.Modes = .empty;

        for (0..random.intRangeAtMost(u32, 1, 60)) |_| {
            modes.push_slot_assume_capacity().* = .{
                .format = formats[random.uintLessThan(u32, formats.len)],
                .height = random.intRangeAtMost(u32, 1, 9) * 120,
                .interval = .{ .denominator = random.intRangeAtMost(u32, 5, 60), .numerator = 1 },
                .width = random.intRangeAtMost(u32, 1, 8) * 160,
            };
        }

        var resolutions: [resolutions_max]pipeline.Extent = undefined;
        const listed = resolutions[0..resolutions_of(modes.slice(), &resolutions)];

        try testing.expect(listed.len > 0);

        for (listed) |extent| {
            const chosen = pipeline.mode_choose(&modes, extent).?;

            try testing.expectEqual(extent.width, chosen.width);
            try testing.expectEqual(extent.height, chosen.height);
        }

        for (modes.slice()) |*mode| {
            const extent: pipeline.Extent = .{ .height = mode.height, .width = mode.width };
            const chosen = pipeline.mode_choose(&modes, extent).?;

            if (chosen.width != extent.width) continue;
            if (chosen.height != extent.height) continue;
            if (extent_seen(listed, extent)) continue;

            const smallest = listed[listed.len - 1];

            try testing.expect(listed.len == resolutions_max);
            try testing.expect(mode.width * mode.height <= smallest.width * smallest.height);
        }
    }
}

test "a status raises its note once, on the change into it, never while it stays" {
    const images = std.enums.values(Image);
    const conversions = std.enums.values(audio.Converter.Status);
    const coverages = std.enums.values(Coverage);

    for (images) |image| {
        for (images) |photo| {
            for (conversions, 0..) |conversion, index| {
                const statuses: Statuses = .{
                    .avatar_image = image,
                    .avatar_photo = photo,
                    .conversion = conversion,
                    .coverage = coverages[index % coverages.len],
                    .image = image,
                };

                var noted = statuses;

                try testing.expectEqual(@as(?Note, null), noted.observe(statuses));
            }
        }
    }

    const Case = struct {
        conversion: audio.Converter.Status,
        note: ?Note,
    };

    const cases = [_]Case{
        .{ .conversion = .clip_missing, .note = .clip_missing },
        .{ .conversion = .clip_short, .note = .clip_short },
        .{ .conversion = .clip_unreadable, .note = .clip_failed },
        .{ .conversion = .converting, .note = null },
        .{ .conversion = .gpu_failed, .note = .conversion_failed },
        .{ .conversion = .gpu_slow, .note = .conversion_slow },
        .{ .conversion = .loading, .note = null },
    };

    for (cases) |case| {
        var noted = Statuses.initial;
        var current = Statuses.initial;

        current.conversion = case.conversion;

        try testing.expectEqual(case.note, noted.observe(current));
        try testing.expectEqual(@as(?Note, null), noted.observe(current));
    }

    for (coverages) |coverage| {
        const note: ?Note = switch (coverage) {
            .blocked => .microphone_blocked,
            .covered, .unknown => null,
            .refused => .microphone_refused,
        };

        var noted = Statuses.initial;
        var current = Statuses.initial;

        current.coverage = coverage;

        try testing.expectEqual(note, noted.observe(current));
        try testing.expectEqual(@as(?Note, null), noted.observe(current));
    }

    var failed = Statuses.initial;

    failed.image = .failed;

    var recovered = failed;

    recovered.image = .loaded;

    var together = failed;

    together.avatar_photo = .face_missing;
    together.conversion = .gpu_slow;

    var noted = Statuses.initial;
    var fresh = Statuses.initial;

    try testing.expectEqual(@as(?Note, .image_failed), noted.observe(failed));
    try testing.expectEqual(@as(?Note, null), noted.observe(recovered));
    try testing.expectEqual(@as(?Note, .image_failed), noted.observe(failed));
    try testing.expectEqual(@as(?Note, .conversion_slow), fresh.observe(together));
}

test "the clip list follows the library, and the chosen clip falls back to the first" {
    var library: ClipLibrary = .empty;
    var clips: Clips = .empty;

    clips.fill(&library, "anything.wav");

    try testing.expectEqual(@as(u32, 0), clips.count);
    try testing.expectEqual(@as(?u32, null), clips.selected);

    const names = [_][]const u8{ "Bob Ross.wav", "cher.wav", "Celebrities/julia-child.wav" };
    const groups = [_]u8{ 0, 0, 1 };

    for (library.entries[0..names.len], names, groups, 0..) |*entry, name, group, index| {
        entry.* = .{
            .group = group,
            .inode = @intCast(index),
            .label = .empty,
            .modified = 0,
            .name = .empty,
            .size = 1,
        };

        try entry.name.set(name);

        ClipLibrary.label_of(name, &entry.label);
    }

    library.groups[0] = .empty;

    try library.directory.set("/clips");
    try library.groups[0].set("Celebrities");

    library.count = names.len;
    library.generation = 7;
    library.group_count = 1;

    clips.fill(&library, "Celebrities/julia-child.wav");

    try testing.expectEqual(@as(u32, 3), clips.count);
    try testing.expectEqual(@as(u32, 7), clips.generation);
    try testing.expectEqual(@as(?u32, 2), clips.selected);
    try testing.expectEqualStrings("Bob Ross", clips.labels[0].slice());
    try testing.expectEqualStrings("Cher", clips.labels[1].slice());
    try testing.expectEqualStrings("Julia Child", clips.labels[2].slice());
    try testing.expectEqual(@as(u32, 0), clips.labels[3].count());
    try testing.expectEqualStrings("/clips", clips.directory.slice());
    try testing.expectEqual(@as(u32, 1), clips.group_count);
    try testing.expectEqualStrings("Celebrities", clips.groups[0].slice());
    try testing.expectEqualSlices(u8, &groups, clips.entry_groups[0..names.len]);

    clips.fill(&library, "gone.wav");

    try testing.expectEqual(@as(?u32, 0), clips.selected);

    library.count = 1;
    library.group_count = 0;

    clips.fill(&library, "Celebrities/julia-child.wav");

    try testing.expectEqual(@as(u32, 1), clips.count);
    try testing.expectEqual(@as(?u32, 0), clips.selected);
    try testing.expectEqual(@as(u32, 0), clips.labels[1].count());
    try testing.expectEqual(@as(u32, 0), clips.group_count);
    try testing.expectEqual(@as(u8, 0), clips.entry_groups[2]);
}

test "only the missing clip note informs, and every other note is a failure" {
    for (std.enums.values(Note)) |note| {
        const information = note.kind() == .information;

        try testing.expectEqual(note == .clip_missing, information);
    }
}
