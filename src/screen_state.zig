const std = @import("std");

const bounded = @import("bounded");
const ghost = @import("ghost");
const Tune = @import("melos").Tune;

const audio = @import("audio.zig");
const choices = @import("choices.zig");
const ClipLibrary = @import("clip_library.zig");
const Effects = @import("effects.zig");
const Emoji = @import("emoji.zig");
const Face = @import("face.zig");
const Grade = @import("grade.zig");
const Hand = @import("hand.zig");
const model_module = @import("model.zig");
const Reactions = @import("reactions.zig");
const settings_module = @import("settings.zig");
const Shutter = @import("shutter.zig");
const snapshot_module = @import("snapshot.zig");
const theme = @import("theme.zig");
const tune_panel = @import("tune_panel.zig");

const assert = std.debug.assert;
const Choice = snapshot_module.Choice;
const Color = ghost.Color;
const ColorScheme = ghost.ColorScheme;
const Command = ghost.display_list.Command;
const Gradient = ghost.display_list.Gradient;
const Palette = settings_module.Palette;
const PaletteTarget = settings_module.PaletteTarget;
const Settings = settings_module.Settings;
const Snapshot = snapshot_module.Snapshot;
const Vertex = ghost.Vertex;

pub const Model = struct {
    choices_sent: u64,
    collapsed: Sections,
    dismissed_generation: u64,
    labels: Labels,
    look_offset: u32,
    modal: Modal,
    picker: Picker,
    preview_hidden: bool,
    profile_index: u32,
    profile_name: settings_module.Name,
    profile_saved: settings_module.Name,
    settings_tab: SettingsTab,
    snapshot: Snapshot,
    swatch_hover: ?SwatchHover,
    teach_slot: u32,

    pub fn init(model: *Model) void {
        assert(snapshot_module.cameras_max > 0);
        assert(snapshot_module.resolutions_max > 0);

        model.choices_sent = 0;
        model.collapsed = .empty;
        model.dismissed_generation = 0;
        model.look_offset = 0;
        model.modal = .none;
        model.picker.open(Settings.default.color);
        model.preview_hidden = false;
        model.profile_index = 0;
        model.profile_name = .empty;
        model.profile_saved = .empty;
        model.settings_tab = .general;
        model.snapshot = .initial;
        model.swatch_hover = null;
        model.teach_slot = 0;
        model.labels.refresh(&model.snapshot);
    }

    pub fn collapsed_mask(model: *const Model) u8 {
        const result: u8 = model.collapsed.bits.mask;

        assert(@popCount(result) == model.collapsed.count());

        return result;
    }

    pub fn collapsed_restore(model: *Model, mask: u8) void {
        assert(mask <= sections_mask);

        model.collapsed.bits.mask = @intCast(mask);

        assert(model.collapsed_mask() == mask);
    }

    pub fn choice_apply(model: *Model, choice: *const Choice) void {
        assert(model.snapshot.camera_count <= snapshot_module.cameras_max);
        assert(model.snapshot.resolution_count <= snapshot_module.resolutions_max);

        model.choices_sent += 1;

        switch (choice.*) {
            .dismiss => |generation| {
                model.dismissed_generation = generation;

                if (model.snapshot.message.generation == generation) {
                    model.snapshot.message = .none;
                }

                return;
            },
            .profile_apply, .profile_delete, .profile_save => return,
            .voice_clip => |pick| {
                if (pick.generation == model.snapshot.clips.generation) {
                    if (pick.index < model.snapshot.clips.count) {
                        model.snapshot.clips.selected = pick.index;
                    }
                }

                return;
            },
            else => {},
        }

        var store: settings_module.Store = .empty;

        store.appearance = model.snapshot.appearance;
        store.current = model.snapshot.settings;
        store.palettes = model.snapshot.palettes;
        store.performance_overlay = model.snapshot.performance_overlay;

        const empty_clips: ClipLibrary = .empty;

        const context: choices.Context = .{
            .cameras = model.labels.cameras[0..model.labels.camera_count],
            .clips = &empty_clips,
            .resolutions = model.snapshot.resolutions[0..model.snapshot.resolution_count],
        };

        _ = choices.apply(&store, choice, &context) catch |err| switch (err) {
            error.ChoiceInvalid,
            error.ChoiceStale,
            error.NameInvalid,
            error.ProfileMissing,
            error.ProfilesExhausted,
            => return,
        };

        model.snapshot.appearance = store.appearance;
        model.snapshot.settings = store.current;
        model.snapshot.palettes = store.palettes;
        model.snapshot.performance_overlay = store.performance_overlay;

        if (choice.* == .camera) {
            if (choice.camera < model.snapshot.camera_count) {
                model.snapshot.camera_index = choice.camera;
            }
        }
    }

    pub fn snapshot_set(model: *Model, snapshot: *const Snapshot) void {
        assert(snapshot.camera_count <= snapshot_module.cameras_max);
        assert(snapshot.resolution_count <= snapshot_module.resolutions_max);

        const stale = snapshot.choices_applied < model.choices_sent;
        const local_appearance = model.snapshot.appearance;
        const local_settings = model.snapshot.settings;
        const local_palettes = model.snapshot.palettes;
        const local_overlay = model.snapshot.performance_overlay;
        const local_camera = model.snapshot.camera_index;
        const local_clip = model.snapshot.clips.selected;

        model.snapshot = snapshot.*;

        if (stale) {
            model.snapshot.appearance = local_appearance;
            model.snapshot.settings = local_settings;
            model.snapshot.palettes = local_palettes;
            model.snapshot.performance_overlay = local_overlay;

            if (local_camera < model.snapshot.camera_count) {
                model.snapshot.camera_index = local_camera;
            }

            if (local_clip) |index| {
                if (index < model.snapshot.clips.count) model.snapshot.clips.selected = index;
            }

            if (model.dismissed_generation != 0) {
                if (model.snapshot.message.generation == model.dismissed_generation) {
                    model.snapshot.message = .none;
                }
            }
        } else {
            model.choices_sent = snapshot.choices_applied;
        }

        model.labels.refresh(&model.snapshot);

        if (model.profile_index >= snapshot.profile_count) model.profile_index = 0;
        if (model.profile_saved.count() > 0) model.saved_select();

        if (snapshot.profile_count == 0) {
            if (model.modal == .profile_delete) model.modal = .none;
        }
    }

    pub fn teach_select(model: *Model) void {
        assert(model.teach_slot < Hand.Gesture.slot_count);
        assert(!model.snapshot.recording.active());

        for (model.snapshot.gestures_taught, 0..) |taught, slot| {
            if (taught) continue;

            model.teach_slot = @intCast(slot);

            return;
        }
    }

    pub fn profile_saving(model: *Model) void {
        assert(model.modal == .profile_save);
        assert(model.profile_name.count() > 0);

        model.profile_saved = model.profile_name;
        model.profile_name = .empty;
        model.modal = .none;
    }

    fn saved_select(model: *Model) void {
        assert(model.profile_saved.count() > 0);
        assert(model.labels.profile_count <= settings_module.profiles_max);

        const count = model.labels.profile_count;

        for (model.labels.profiles[0..count], 0..) |name, index| {
            if (!std.mem.eql(u8, name, model.profile_saved.slice())) continue;

            model.profile_index = @intCast(index);
            model.profile_saved = .empty;

            return;
        }
    }
};

pub const Modal = enum {
    none,
    color,
    color_clothes,
    color_hair,
    color_lips,
    profile_delete,
    profile_save,
    react,
    reactions,
    settings,
    style,
    teach,
};

pub const SettingsTab = enum(u8) {
    general = 0,
    models = 1,
};

pub const Hex = bounded.BufferType(7);

pub const Picker = struct {
    brightness: u32,
    color: [3]u8,
    hex: Hex,
    hue: u32,
    origin: [3]u8,
    saturation: u32,
    wheel_grabbed: bool,

    pub fn open(picker: *Picker, color: [3]u8) void {
        assert(color.len == 3);
        assert(hue_maximum < 360);

        const hsv = hsv_of(color);

        picker.hue = hue_of(hsv.hue);
        picker.saturation = percent_of(hsv.saturation);
        picker.brightness = percent_of(hsv.value);
        picker.color = color;
        picker.origin = color;
        picker.wheel_grabbed = false;
        picker.hex_write();
    }

    pub fn wheel_set(picker: *Picker, pick: WheelPick) bool {
        assert(pick.hue <= hue_maximum);
        assert(pick.saturation <= percent_maximum);

        if (picker.hue == pick.hue) {
            if (picker.saturation == pick.saturation) return false;
        }

        picker.hue = pick.hue;
        picker.saturation = pick.saturation;
        picker.channels_read();

        return true;
    }

    pub fn hex_read(picker: *Picker) bool {
        assert(picker.hex.count() <= 7);
        assert(picker.hue <= hue_maximum);

        const color = hex_parse(picker.hex.slice()) orelse return false;

        if (std.mem.eql(u8, &color, &picker.color)) return false;

        const hsv = hsv_of(color);

        if (hsv.value > 0) {
            if (hsv.saturation > 0) picker.hue = hue_of(hsv.hue);

            picker.saturation = percent_of(hsv.saturation);
        }

        picker.brightness = percent_of(hsv.value);
        picker.color = color;

        return true;
    }

    pub fn channels_read(picker: *Picker) void {
        assert(picker.saturation <= percent_maximum);
        assert(picker.brightness <= percent_maximum);

        const hue: f32 = @floatFromInt(picker.hue);
        const saturation: f32 = @floatFromInt(picker.saturation);
        const brightness: f32 = @floatFromInt(picker.brightness);
        const scale: f32 = @floatFromInt(percent_maximum);

        picker.color = rgb_of(.{
            .hue = hue,
            .saturation = saturation / scale,
            .value = brightness / scale,
        });

        picker.hex_write();
    }

    fn hex_write(picker: *Picker) void {
        assert(picker.color.len == 3);
        assert(Hex.capacity_max == 7);

        const text = settings_module.color_format(picker.color);

        picker.hex = .empty;

        picker.hex.set(&text) catch |err| switch (err) {
            error.Overflow => unreachable,
        };
    }
};

pub const HSV = struct {
    hue: f32,
    saturation: f32,
    value: f32,
};

pub const Action = union(enum) {
    choice: Choice,
    collapse: Section,
    default_device: snapshot_module.DefaultDevice,
    file_choose: FileUse,
    folder_open,
    gesture_record: snapshot_module.GestureRecord,
    modal: Modal,
    model_cancel,
    model_install: model_module.Model,
    model_remove: model_module.Model,
    monitor: bool,
    preview_hidden: bool,
    react: Emoji.Name,
    settings_tab: SettingsTab,
    swatch_hover: ?SwatchHover,
    teach_slot: u32,
};

pub const FileUse = enum {
    avatar,
    background,
    clip_folder,
    photo,
    voice_clip,
};

pub const Section = enum {
    background,
    camera,
    face,
    microphone,
    react,
    speaker,
    tune,
    voice,
};

pub const Sections = std.EnumSet(Section);

pub const Labels = struct {
    camera_count: u32,
    cameras: [snapshot_module.cameras_max][]const u8,
    clip_count: u32,
    clip_details: [clip_entries_max]ghost.ComboItemDetail,
    clip_entries: [clip_entries_max][]const u8,
    clip_entry_count: u32,
    clip_entry_of: [ClipLibrary.clips_max]u32,
    clip_of_entry: [clip_entries_max]u32,
    profile_count: u32,
    profiles: [settings_module.profiles_max][]const u8,
    resolution_bytes: [snapshot_module.resolutions_max][resolution_label_bytes]u8,
    resolution_count: u32,
    resolutions: [snapshot_module.resolutions_max][]const u8,
    tune_key: [tune_key_bytes]u8,
    tune_key_count: u32,

    fn tune_refresh(labels: *Labels, status: Tune.Status) void {
        assert(status.padding == 0);
        assert(tune_key_bytes >= 24);

        const mode = if (status.key_minor) "minor" else "major";
        const name = tune_panel.note_names[@backingInt(status.key)];

        const text = if (status.key_known)
            std.mem.print(&labels.tune_key, "Auto{s}{s} {s}", .{ note_separator, name, mode })
        else
            std.mem.print(&labels.tune_key, "Auto", .{});

        const written = text catch |err| switch (err) {
            error.NoSpaceLeft => unreachable,
        };

        labels.tune_key_count = @intCast(written.len);

        assert(labels.tune_key_count > 0);
    }

    fn clips_refresh(labels: *Labels, clips: *const snapshot_module.Clips) void {
        assert(clips.count <= ClipLibrary.clips_max);
        assert(clips.group_count <= ClipLibrary.groups_max);

        const count = clips.count;
        var entry: u32 = 0;
        var group: u8 = 0;

        for (clips.labels[0..count], clips.entry_groups[0..count], 0..) |*clip, member, index| {
            assert(member >= group);
            assert(member <= clips.group_count);

            if (member != group) {
                group = member;
                labels.clip_details[entry] = .{ .kind = .header };
                labels.clip_entries[entry] = clips.groups[group - 1].slice();
                labels.clip_of_entry[entry] = ClipLibrary.clips_max;
                entry += 1;
            }

            labels.clip_details[entry] = .{ .availability = .enabled, .kind = .item };
            labels.clip_entries[entry] = clip.slice();
            labels.clip_entry_of[index] = entry;
            labels.clip_of_entry[entry] = @intCast(index);
            entry += 1;
        }

        labels.clip_entry_count = entry;

        assert(labels.clip_entry_count <= clip_entries_max);
        assert(labels.clip_entry_count >= count);
    }

    pub fn refresh(labels: *Labels, snapshot: *const Snapshot) void {
        assert(snapshot.camera_count <= snapshot_module.cameras_max);
        assert(snapshot.profile_count <= settings_module.profiles_max);
        assert(snapshot.clips.count <= ClipLibrary.clips_max);

        if (snapshot.clips.selected) |index| assert(index < snapshot.clips.count);

        labels.camera_count = snapshot.camera_count;
        labels.clip_count = snapshot.clips.count;
        labels.profile_count = snapshot.profile_count;
        labels.resolution_count = snapshot.resolution_count;

        for (snapshot.cameras[0..snapshot.camera_count], 0..) |*camera, index| {
            labels.cameras[index] = camera.slice();
        }

        labels.clips_refresh(&snapshot.clips);
        labels.tune_refresh(snapshot.tune);

        for (snapshot.profiles[0..snapshot.profile_count], 0..) |*profile, index| {
            labels.profiles[index] = profile.slice();
        }

        for (snapshot.resolutions[0..snapshot.resolution_count], 0..) |extent, index| {
            const buffer = &labels.resolution_bytes[index];

            labels.resolutions[index] = std.mem.print(
                buffer,
                "{d} x {d}",
                .{ extent.width, extent.height },
            ) catch |err| switch (err) {
                error.NoSpaceLeft => unreachable,
            };
        }
    }
};

pub const TriggerMenu = struct {
    count: u32,
    entries: [trigger_count][]const u8,
    triggers: [trigger_count]Reactions.Trigger,

    pub fn of(
        taught: *const [Hand.Gesture.slot_count]bool,
        current: Reactions.Trigger,
    ) TriggerMenu {
        assert(taught.len == Hand.Gesture.slot_count);
        assert(trigger_labels.values.len == trigger_count);

        var menu: TriggerMenu = .{ .count = 0, .entries = undefined, .triggers = undefined };

        for (std.enums.values(Reactions.Trigger)) |trigger| {
            if (trigger.slot()) |slot| {
                if (!taught[slot]) {
                    if (trigger != current) continue;
                }
            }

            menu.entries[menu.count] = trigger_labels.get(trigger);
            menu.triggers[menu.count] = trigger;
            menu.count += 1;
        }

        assert(menu.count >= trigger_count - Hand.Gesture.slot_count);
        assert(menu.count <= trigger_count);

        return menu;
    }

    pub fn matches(menu: *const TriggerMenu, candidate: TriggerMenu) bool {
        assert(menu.count > 0);
        assert(menu.count <= trigger_count);
        assert(candidate.count > 0);
        assert(candidate.count <= trigger_count);

        if (menu.count != candidate.count) return false;

        return std.mem.eql(
            Reactions.Trigger,
            menu.triggers[0..menu.count],
            candidate.triggers[0..candidate.count],
        );
    }

    pub fn position(menu: *const TriggerMenu, trigger: Reactions.Trigger) u32 {
        assert(menu.count > 0);
        assert(menu.count <= trigger_count);

        const offered = menu.triggers[0..menu.count];
        const result: u32 = @intCast(std.mem.findScalar(Reactions.Trigger, offered, trigger).?);

        assert(menu.triggers[result] == trigger);

        return result;
    }
};

pub const TeachText = enum {
    done,
    failed,
    hidden,
    missing,
    ready,
    recording,
    shutter_closed,
    starting,
    taught,
    waiting,
};

pub const SwatchSlot = union(enum) {
    none,
    color: u32,
    custom,
};

pub const SwatchHover = struct {
    slot: SwatchSlot,
    target: PaletteTarget,
};

pub const SwatchHovered = struct {
    slot: ?SwatchSlot,
    target: PaletteTarget,
};

pub const SwatchPaint = struct {
    current: ?[3]u8,
    has_none: bool,
    hover: ?SwatchSlot,
    scheme: ColorScheme,
    shown: *const Palette.Shown,
    width: f32,
};

pub const SwatchHit = struct {
    column: f32,
    count: u32,
    has_none: bool,
    width: f32,
};

pub const SwatchPointer = struct {
    pointer: ghost.Event.DrawingAreaPointer,
    target: PaletteTarget,
    width: f32,
};

pub const swatch_commands_max: u32 = 32;

pub fn swatch_commands(
    request: *const SwatchPaint,
    out: *[swatch_commands_max]Command,
) []const Command {
    assert(request.shown.count <= settings_module.swatches_max);
    assert(request.width > 0);

    const shown = request.shown;
    const layout: SwatchLayout = .{ .count = shown.count, .has_none = request.has_none };
    const total = swatch_count(request.has_none, shown.count);
    const selected = swatch_selected(request);
    const focus: SwatchFocus = .{ .hover = request.hover, .selected = selected };
    const size: f32 = @floatFromInt(theme.swatch_size);
    const step: f32 = @floatFromInt(theme.swatch_size + theme.swatch_gap);

    const strip: SwatchStrip = .{
        .colors = theme.colors_of(request.scheme),
        .left = swatch_strip_left(request.width, total),
        .size = size,
        .top = (@as(f32, @floatFromInt(theme.row_height)) - size) * 0.5,
    };

    var count: u32 = 0;

    out[count] = .{ .render_hints = .{ .antialiasing = true } };
    count += 1;

    for (0..total) |position| {
        const slot = swatch_slot_at(layout, @intCast(position));
        const ring = swatch_ring_of(slot, &focus);
        const column = strip.left + @as(f32, @floatFromInt(position)) * step;

        count = switch (slot) {
            .none => swatch_none_draw(out, count, &strip, .{ .column = column, .ring = ring }),
            .color => |index| swatch_circle_draw(out, count, &strip, .{
                .column = column,
                .fill = swatch_of(shown.colors[index]),
                .ring = ring,
            }),
            .custom => swatch_custom_draw(out, count, &strip, .{
                .column = column,
                .fill = if (selected == .custom) swatch_of(request.current.?) else null,
                .ring = ring,
            }),
        };
    }

    if (shown.favorites > 0) {
        if (shown.favorites < shown.count) {
            const position = @intFromBool(request.has_none) + shown.favorites;
            const gap: f32 = @floatFromInt(theme.swatch_gap);
            const column = strip.left + @as(f32, @floatFromInt(position)) * step - gap * 0.5;

            out[count] = .{ .line = .{
                .from = .{ .column = column, .row = strip.top + size * 0.2 },
                .pen = .{ .brush = .{ .color = strip.colors.control_border }, .width = 1 },
                .to = .{ .column = column, .row = strip.top + size * 0.8 },
            } };

            count += 1;
        }
    }

    assert(count <= swatch_commands_max);

    return out[0..count];
}

pub fn swatch_hit(request: SwatchHit) ?SwatchSlot {
    assert(request.width > 0);
    assert(request.count <= settings_module.swatches_max);

    const total = swatch_count(request.has_none, request.count);
    const left = swatch_strip_left(request.width, total);
    const size: f32 = @floatFromInt(theme.swatch_size);
    const step: f32 = @floatFromInt(theme.swatch_size + theme.swatch_gap);

    if (request.column < left - 4) return null;

    const offset = request.column - left;
    const raw: i32 = @intFromFloat(@floor(offset / step));

    if (raw < 0) return null;

    const position: u32 = @intCast(raw);

    if (position >= total) return null;

    const within = offset - @as(f32, @floatFromInt(position)) * step;

    if (within > size + 4) return null;

    return swatch_slot_at(.{ .count = request.count, .has_none = request.has_none }, position);
}

pub fn swatch_pointer_action(model: *const Model, request: SwatchPointer) ?Action {
    assert(request.width > 0);
    assert(@backingInt(request.target) <= @backingInt(PaletteTarget.lips));

    const pointer = request.pointer;
    const shown = model.snapshot.palettes.getPtrConst(request.target).shown();

    const slot = swatch_hit(.{
        .column = pointer.position.column,
        .count = shown.count,
        .has_none = request.target != .background,
        .width = request.width,
    });

    return switch (pointer.action) {
        .press => {
            if (pointer.button != .left) return null;

            const picked = slot orelse return null;

            return swatch_press_action(model, request.target, &shown, picked);
        },
        .enter, .motion => hover_action(model, .{ .slot = slot, .target = request.target }),
        .leave => hover_action(model, .{ .slot = null, .target = request.target }),
        .release, .scroll => null,
    };
}

pub fn swatch_cursor_of(model: *const Model, target: PaletteTarget) ?ghost.Cursor {
    assert(@backingInt(target) <= @backingInt(PaletteTarget.lips));
    assert(@backingInt(model.modal) < std.enums.values(Modal).len);

    if (swatch_hover_of(model, target) == null) return null;

    return .pointer;
}

fn swatch_press_action(
    model: *const Model,
    target: PaletteTarget,
    shown: *const Palette.Shown,
    slot: SwatchSlot,
) ?Action {
    assert(shown.count <= settings_module.swatches_max);
    assert(shown.favorites <= shown.count);

    switch (slot) {
        .none => {
            assert(target != .background);

            const current = swatch_current(&model.snapshot.settings, target) orelse return null;

            return .{ .choice = swatch_choice(target, current, false) };
        },
        .color => |index| {
            assert(index < shown.count);

            return .{ .choice = swatch_choice(target, shown.colors[index], true) };
        },
        .custom => return .{ .modal = palette_modal_of(target) },
    }
}

const SwatchStrip = struct {
    colors: *const theme.Colors,
    left: f32,
    size: f32,
    top: f32,
};

const SwatchRing = enum { plain, hovered, selected };

const SwatchFocus = struct {
    hover: ?SwatchSlot,
    selected: SwatchSlot,
};

const SwatchLayout = struct {
    count: u32,
    has_none: bool,
};

fn swatch_count(has_none: bool, count: u32) u32 {
    assert(count <= settings_module.swatches_max);
    assert(settings_module.swatches_max == 6);

    const result = @as(u32, @intFromBool(has_none)) + count + 1;

    assert(result >= 1);

    return result;
}

fn swatch_slot_at(layout: SwatchLayout, position: u32) SwatchSlot {
    assert(layout.count <= settings_module.swatches_max);
    assert(position < swatch_count(layout.has_none, layout.count));

    if (layout.has_none) {
        if (position == 0) return .none;
    }

    const index = position - @intFromBool(layout.has_none);

    if (index == layout.count) return .custom;

    return .{ .color = index };
}

fn swatch_selected(request: *const SwatchPaint) SwatchSlot {
    assert(request.shown.count <= settings_module.swatches_max);

    if (!request.has_none) assert(request.current != null);

    const active = request.current orelse return .none;

    for (request.shown.colors[0..request.shown.count], 0..) |candidate, index| {
        if (std.mem.eql(u8, &candidate, &active)) return .{ .color = @intCast(index) };
    }

    return .custom;
}

fn swatch_ring_of(slot: SwatchSlot, focus: *const SwatchFocus) SwatchRing {
    assert(@sizeOf(SwatchSlot) > 0);
    assert(@typeInfo(SwatchRing).@"enum".field_names.len == 3);
    assert(swatch_slot_valid(slot));
    assert(swatch_slot_valid(focus.selected));

    if (focus.hover) |hover| assert(swatch_slot_valid(hover));

    if (std.meta.eql(slot, focus.selected)) return .selected;

    const hovered = focus.hover orelse return .plain;

    if (std.meta.eql(slot, hovered)) return .hovered;

    return .plain;
}

fn swatch_slot_valid(slot: SwatchSlot) bool {
    return switch (slot) {
        .none, .custom => true,
        .color => |index| index < settings_module.swatches_max,
    };
}

fn swatch_strip_left(width: f32, total: u32) f32 {
    assert(width > 0);
    assert(total >= 1);

    const size: f32 = @floatFromInt(theme.swatch_size);
    const gap: f32 = @floatFromInt(theme.swatch_gap);
    const ring: f32 = @floatFromInt(theme.swatch_ring_gap + theme.swatch_ring_width);
    const span = @as(f32, @floatFromInt(total)) * size +
        @as(f32, @floatFromInt(total - 1)) * gap + ring;

    const result = @max(width - span, ring);

    assert(result >= ring);

    return result;
}

const SwatchCircle = struct {
    column: f32,
    fill: Color,
    ring: SwatchRing,
};

fn swatch_circle_draw(
    out: *[swatch_commands_max]Command,
    start: u32,
    strip: *const SwatchStrip,
    circle: SwatchCircle,
) u32 {
    assert(start + 2 <= swatch_commands_max);
    assert(strip.size > 0);
    assert(circle.column >= strip.left);

    var count = start;

    out[count] = .{ .ellipse = .{
        .box = .{
            .column = circle.column,
            .height = strip.size,
            .row = strip.top,
            .width = strip.size,
        },
        .fill = .{ .color = circle.fill },
        .pen = .{
            .brush = .{ .color = strip.colors.control_border },
            .width = 1,
        },
    } };

    count += 1;

    if (circle.ring != .plain) {
        const reach: f32 = @floatFromInt(theme.swatch_ring_gap + 1);

        const ink = switch (circle.ring) {
            .plain => unreachable,
            .hovered => strip.colors.text_muted,
            .selected => strip.colors.ink,
        };

        out[count] = .{ .ellipse = .{
            .box = .{
                .column = circle.column - reach,
                .height = strip.size + reach * 2,
                .row = strip.top - reach,
                .width = strip.size + reach * 2,
            },
            .pen = .{
                .brush = .{ .color = ink },
                .width = @floatFromInt(theme.swatch_ring_width),
            },
        } };

        count += 1;
    }

    assert(count <= start + 2);

    return count;
}

const SwatchIconDraw = struct {
    column: f32,
    fill: ?Color = null,
    ring: SwatchRing,
};

fn swatch_none_draw(
    out: *[swatch_commands_max]Command,
    start: u32,
    strip: *const SwatchStrip,
    draw: SwatchIconDraw,
) u32 {
    assert(start + 3 <= swatch_commands_max);
    assert(strip.size > 0);
    assert(draw.column >= strip.left);
    assert(draw.fill == null);

    var count = swatch_circle_draw(out, start, strip, .{
        .column = draw.column,
        .fill = strip.colors.control,
        .ring = draw.ring,
    });

    const inset = strip.size * 0.28;

    out[count] = .{ .line = .{
        .from = .{ .column = draw.column + inset, .row = strip.top + strip.size - inset },
        .pen = .{
            .brush = .{ .color = strip.colors.text_muted },
            .cap = .round,
            .width = 1.8,
        },
        .to = .{ .column = draw.column + strip.size - inset, .row = strip.top + inset },
    } };

    count += 1;

    assert(count <= start + 3);

    return count;
}

fn swatch_custom_draw(
    out: *[swatch_commands_max]Command,
    start: u32,
    strip: *const SwatchStrip,
    draw: SwatchIconDraw,
) u32 {
    assert(start + 4 <= swatch_commands_max);
    assert(strip.size > 0);
    assert(draw.column >= strip.left);

    if (draw.fill != null) assert(draw.ring == .selected);

    const fill = draw.fill orelse strip.colors.control;

    var count = swatch_circle_draw(out, start, strip, .{
        .column = draw.column,
        .fill = fill,
        .ring = draw.ring,
    });

    const ink = if (draw.fill) |solid| ink_on(solid) else strip.colors.text;
    const mid_x = draw.column + strip.size * 0.5;
    const mid_y = strip.top + strip.size * 0.5;
    const arm = strip.size * 0.22;

    out[count] = .{ .line = .{
        .from = .{ .column = mid_x, .row = mid_y - arm },
        .pen = .{ .brush = .{ .color = ink }, .cap = .round, .width = 1.8 },
        .to = .{ .column = mid_x, .row = mid_y + arm },
    } };

    count += 1;

    out[count] = .{ .line = .{
        .from = .{ .column = mid_x - arm, .row = mid_y },
        .pen = .{ .brush = .{ .color = ink }, .cap = .round, .width = 1.8 },
        .to = .{ .column = mid_x + arm, .row = mid_y },
    } };

    count += 1;

    assert(count <= start + 4);

    return count;
}

fn ink_on(fill: Color) Color {
    assert(fill.alpha == 255);
    assert(@sizeOf(Color) == 4);

    const luma = @as(u32, fill.red) * 2126 + @as(u32, fill.green) * 7152 +
        @as(u32, fill.blue) * 722;

    return if (luma > 140 * 10_000) theme.day_text_strong else theme.white;
}

pub const appearances = [_][]const u8{ "System", "Light", "Dark" };
pub const avatars = [_][]const u8{ "None", "Character", "Image", "Portrait" };
pub const effects = [_][]const u8{ "None", "Blur", "Replace", "Remove" };
pub const glasses = [_][]const u8{ "None", "Round", "Square", "Sunglasses" };
pub const hats = [_][]const u8{ "None", "Party", "Crown", "Beanie" };

pub const looks = [_][]const u8{
    "None",
    "Warm",
    "Cool",
    "Film",
    "Teal & orange",
    "Faded",
    "Noir",
    "Vivid",
    "Vintage",
    "Clarendon",
    "Gingham",
    "Moon",
    "Lark",
    "Reyes",
    "Slumber",
    "Aden",
    "Perpetua",
    "Mayfair",
    "Rise",
    "Hudson",
    "Valencia",
    "X-Pro II",
    "Willow",
    "Lo-Fi",
    "Inkwell",
    "Nashville",
    "Stinson",
    "Brannan",
    "Brooklyn",
    "Toaster",
    "Walden",
    "1977",
    "Kelvin",
    "Maven",
};

pub const presets = [_][]const u8{
    "None",
    "Natural",
    "Podcast",
    "Broadcast",
    "Studio",
    "Bright",
    "Warm",
    "Vintage",
    "Custom",
};

pub const reaction_labels = std.EnumArray(Reactions.Kind, []const u8).init(.{
    .celebrate = "Celebrate",
    .heart = "Heart",
    .laugh = "Laugh",
    .raise_hand = "Raise hand",
    .thumbs_down = "Thumbs down",
    .thumbs_up = "Thumbs up",
    .wave = "Wave",
});

pub const sections = [_]Section{
    .camera,
    .react,
    .background,
    .face,
    .microphone,
    .voice,
    .tune,
    .speaker,
};

pub const settings_tabs = [_][]const u8{ "General", "Models" };

pub const trigger_labels = std.EnumArray(Reactions.Trigger, []const u8).init(.{
    .closed_fist = "Closed fist",
    .gesture_1 = "Gesture 1",
    .gesture_2 = "Gesture 2",
    .gesture_3 = "Gesture 3",
    .i_love_you = "I love you",
    .kiss = "Kiss",
    .none = "None",
    .open_palm = "Open palm",
    .pointing_up = "Pointing up",
    .smile = "Smile",
    .surprise = "Surprise",
    .thumb_down = "Thumb down",
    .thumb_up = "Thumb up",
    .victory = "Victory",
    .wave = "Wave",
    .wink = "Wink",
});

pub const react_emoji = [_]Emoji.Name{
    .thumbs_up,
    .red_heart,
    .face_with_tears_of_joy,
    .face_with_open_mouth,
    .waving_hand,
    .clapping_hands,
    .party_popper,
    .fire,
};

pub const react_picker = [_]Emoji.Name{
    .face_with_tears_of_joy,
    .rolling_on_the_floor_laughing,
    .smiling_face_with_heart_eyes,
    .star_struck,
    .smiling_face_with_sunglasses,
    .partying_face,
    .exploding_head,
    .thinking_face,
    .face_with_open_mouth,
    .face_screaming_in_fear,
    .crying_face,
    .sleeping_face,
    .eyes,
    .red_heart,
    .fire,
    .sparkles,
    .thumbs_up,
    .thumbs_down,
    .clapping_hands,
    .waving_hand,
    .raising_hands,
    .folded_hands,
    .flexed_biceps,
    .ok_hand,
    .raised_hand,
    .hundred_points,
    .party_popper,
    .birthday_cake,
    .trophy,
    .rocket,
    .light_bulb,
    .hot_beverage,
};

pub const voice_presets = [_][]const u8{
    "None",
    "Deeper",
    "Higher",
    "Chipmunk",
    "Elf",
    "Giant",
    "Monster",
    "Demon",
    "Robot",
    "Cyborg",
    "Alien",
    "Radio",
    "Astronaut",
    "Old record",
    "Announcer",
    "Cave",
    "Cathedral",
    "Ghost",
    "Dizzy",
};

pub const voices = voice_presets ++ [_][]const u8{ "Custom", "Disguise" };

pub const effect_backgrounds = [_]Effects.Background{ .none, .blur, .image, .color };
pub const glasses_order = [_]Face.Style.Glasses{ .none, .round, .square, .sunglasses };
pub const hat_order = [_]Face.Style.Hat{ .none, .party, .crown, .beanie };
pub const preset_order = [_]audio.Strip.Preset{
    .none,
    .natural,
    .podcast,
    .broadcast,
    .studio,
    .bright,
    .warm,
    .vintage,
};

pub const voice_preset_order = [_]audio.Voice.Preset{
    .none,
    .deeper,
    .higher,
    .chipmunk,
    .elf,
    .giant,
    .monster,
    .demon,
    .robot,
    .cyborg,
    .alien,
    .radio,
    .astronaut,
    .old_record,
    .announcer,
    .cave,
    .cathedral,
    .ghost,
    .dizzy,
};

pub const gesture_labels = labels: {
    var result: [Hand.Gesture.slot_count][]const u8 = undefined;

    for (&result, 0..) |*label, slot| {
        const value: u8 = @intCast(@backingInt(Reactions.Trigger.gesture_1) + slot);

        label.* = trigger_labels.get(@fromBackingInt(value));
    }

    break :labels result;
};

pub const teach_texts = std.EnumArray(TeachText, []const u8).init(.{
    .done = "Taught. Choose it for a reaction.",
    .failed = "No steady hand was seen. Try again.",
    .hidden = "Show the preview to teach a gesture.",
    .missing = "Connect a camera to teach a gesture.",
    .ready = "Make a hand shape, then press Record.",
    .recording = "Hold it still.",
    .shutter_closed = "Open the shutter to teach a gesture.",
    .starting = "The camera is starting.",
    .taught = "Taught. Record again to replace it.",
    .waiting = "Hold your hand up to the camera.",
});

pub const action_button_width: i32 = 96;
pub const attribution_bytes_max = model_module.limits.attribution_bytes_max;
pub const clip_entries_max: u32 = ClipLibrary.clips_max + ClipLibrary.groups_max;
pub const clip_rows_max: u32 = 12;
pub const gpu_missing_note = "Needs an NVIDIA GPU";
pub const hue_maximum: u32 = 359;
pub const modal_width: i32 = 400;
pub const model_note_bytes_max = model_status_bytes_max + note_separator.len +
    attribution_bytes_max;
pub const model_status_bytes_max: u32 = 16;
pub const no_entries = [_][]const u8{"None"};
pub const note_separator = " · ";
pub const percent_maximum: u32 = 100;
pub const percent_step: u32 = 5;
pub const pitch_unit = " st";
pub const profile_button_width: i32 = 76;
pub const profile_list_width: i32 = 220;
pub const resolution_label_bytes: u32 = 16;
pub const sections_mask: u8 = (1 << Sections.len) - 1;
pub const settings_width: i32 = 400;
pub const trigger_count: u32 = std.enums.values(Reactions.Trigger).len;
pub const tune_key_bytes: u32 = 32;
pub const voice_custom_index: u32 = voice_presets.len;
pub const voice_disguise_index: u32 = voice_presets.len + 1;

comptime {
    assert(percent_maximum % percent_step == 0);
    assert(effects.len == effect_backgrounds.len);
    assert(glasses.len == glasses_order.len);
    assert(hats.len == hat_order.len);
    assert(looks.len == Grade.look_count);
    assert(voice_presets.len == voice_preset_order.len);
    assert(voice_preset_order.len == std.enums.values(audio.Voice.Preset).len);
    assert(react_picker.len == Emoji.name_count);
    assert(Emoji.Names.initMany(&react_picker).count() == Emoji.name_count);
    assert(presets.len == preset_order.len + 1);
    assert(preset_order.len == std.enums.values(audio.Strip.Preset).len);
    assert(sections.len == Sections.len);
    assert(Sections.initMany(&sections).count() == Sections.len);

    for (std.enums.values(audio.Strip.Preset)) |preset| {
        assert(std.mem.findScalar(audio.Strip.Preset, &preset_order, preset) != null);
    }

    for (std.enums.values(audio.Voice.Preset)) |preset| {
        assert(std.mem.findScalar(audio.Voice.Preset, &voice_preset_order, preset) != null);
    }
}

pub fn swatch_of(channels: [3]u8) Color {
    assert(channels.len == 3);
    assert(@sizeOf(Color) == 4);

    return .{ .alpha = 255, .blue = channels[2], .green = channels[1], .red = channels[0] };
}

pub fn hsv_of(color: [3]u8) HSV {
    assert(color.len == 3);
    assert(@sizeOf(HSV) == 12);

    const red = @as(f32, @floatFromInt(color[0])) / 255;
    const green = @as(f32, @floatFromInt(color[1])) / 255;
    const blue = @as(f32, @floatFromInt(color[2])) / 255;
    const high: f32 = @max(red, @max(green, blue));
    const low: f32 = @min(red, @min(green, blue));
    const span: f32 = high - low;
    const saturation: f32 = if (high > 0) span / high else 0;
    var sector: f32 = 0;

    if (span > 0) {
        if (high == red) {
            sector = @mod((green - blue) / span, 6);
        } else if (high == green) {
            sector = (blue - red) / span + 2;
        } else {
            sector = (red - green) / span + 4;
        }
    }

    const result: HSV = .{ .hue = sector * 60, .saturation = saturation, .value = high };

    assert(result.hue >= 0);
    assert(result.hue < 360);

    return result;
}

pub fn rgb_of(hsv: HSV) [3]u8 {
    assert(hsv.saturation >= 0);
    assert(hsv.value <= 1);

    const chroma = hsv.value * hsv.saturation;
    const turn: f32 = @mod(hsv.hue, 360);
    const sector: f32 = turn / 60;
    const middle = chroma * (1 - @abs(@mod(sector, 2) - 1));
    const base = hsv.value - chroma;
    const index: u32 = @intFromFloat(@floor(sector));

    const channels: [3]f32 = switch (index) {
        0 => .{ chroma, middle, 0 },
        1 => .{ middle, chroma, 0 },
        2 => .{ 0, chroma, middle },
        3 => .{ 0, middle, chroma },
        4 => .{ middle, 0, chroma },
        else => .{ chroma, 0, middle },
    };

    var result: [3]u8 = undefined;

    for (&result, channels) |*byte, channel| {
        byte.* = @intFromFloat(@round(std.math.clamp(channel + base, 0, 1) * 255));
    }

    return result;
}

fn hex_parse(text: []const u8) ?[3]u8 {
    assert(text.len <= Hex.capacity_max);
    assert(Hex.capacity_max == 7);

    if (text.len == 7) return settings_module.color_parse(text);
    if (text.len != 6) return null;

    var prefixed: [7]u8 = undefined;

    prefixed[0] = '#';
    @memcpy(prefixed[1..], text);

    return settings_module.color_parse(&prefixed);
}

fn hue_of(degrees: f32) u32 {
    assert(degrees >= 0);
    assert(degrees < 360);

    const result: u32 = @as(u32, @intFromFloat(@round(degrees))) % 360;

    assert(result <= hue_maximum);

    return result;
}

fn percent_of(share: f32) u32 {
    assert(share >= 0);
    assert(share <= 1);

    const scale: f32 = @floatFromInt(percent_maximum);
    const result: u32 = @intFromFloat(@round(share * scale));

    assert(result <= percent_maximum);

    return result;
}

pub fn swatch_choice(target: PaletteTarget, color: [3]u8, on: bool) Choice {
    assert(color.len == 3);

    if (target == .background) assert(on);

    const swatch: snapshot_module.Swatch = .{ .color = color, .on = @intFromBool(on) };

    return switch (target) {
        .background => .{ .color = color },
        .clothes => .{ .clothes = swatch },
        .hair => .{ .hair = swatch },
        .lips => .{ .lips = swatch },
    };
}

pub fn swatch_current(settings: *const Settings, target: PaletteTarget) ?[3]u8 {
    assert(settings.blur_strength <= 1);
    assert(settings.color.len == 3);

    return switch (target) {
        .background => settings.color,
        .clothes => settings.clothes,
        .hair => settings.hair,
        .lips => settings.style.lips,
    };
}

pub fn swatch_initial(settings: *const Settings, target: PaletteTarget) [3]u8 {
    assert(settings.blur_strength <= 1);
    assert(settings_module.swatches_max > 0);

    const fallback = settings_module.palette_presets.get(target)[0];

    return swatch_current(settings, target) orelse fallback;
}

pub fn swatch_hover_of(model: *const Model, target: PaletteTarget) ?SwatchSlot {
    assert(@backingInt(target) <= @backingInt(PaletteTarget.lips));
    assert(@backingInt(model.modal) < std.enums.values(Modal).len);

    const hover = model.swatch_hover orelse return null;

    if (hover.target != target) return null;

    return hover.slot;
}

pub fn hover_action(model: *const Model, hovered: SwatchHovered) ?Action {
    assert(@backingInt(model.modal) < std.enums.values(Modal).len);
    assert(@backingInt(hovered.target) <= @backingInt(PaletteTarget.lips));

    if (hovered.slot) |slot| assert(swatch_slot_valid(slot));

    const next: ?SwatchHover = if (hovered.slot) |slot| .{
        .slot = slot,
        .target = hovered.target,
    } else null;

    if (std.meta.eql(model.swatch_hover, next)) return null;

    if (next == null) {
        const current = model.swatch_hover.?;

        if (current.target != hovered.target) return null;
    }

    return .{ .swatch_hover = next };
}

pub fn palette_modal_of(target: PaletteTarget) Modal {
    const result: Modal = switch (target) {
        .background => .color,
        .clothes => .color_clothes,
        .hair => .color_hair,
        .lips => .color_lips,
    };

    assert(palette_target_of(result) == target);

    return result;
}

pub fn palette_target_of(modal: Modal) ?PaletteTarget {
    return switch (modal) {
        .color => .background,
        .color_clothes => .clothes,
        .color_hair => .hair,
        .color_lips => .lips,
        .none,
        .profile_delete,
        .profile_save,
        .react,
        .reactions,
        .settings,
        .style,
        .teach,
        => null,
    };
}

pub fn color_modal_back(modal: Modal) Modal {
    assert(palette_target_of(.style) == null);
    assert(palette_target_of(.none) == null);

    const target = palette_target_of(modal) orelse return .none;

    return if (target == .background) .none else .style;
}

pub fn favorite_choice(model: *const Model, on: bool) ?Choice {
    assert(model.picker.color.len == 3);
    assert(@intFromBool(on) <= 1);

    const target = palette_target_of(model.modal) orelse return null;
    const palette = model.snapshot.palettes.getPtrConst(target);
    const color = model.picker.color;

    if (palette.favorite(color) == on) return null;

    if (on) {
        if (palette.favorites.full()) return null;
    }

    return .{ .palette_favorite = .{
        .color = color,
        .on = @intFromBool(on),
        .target = @backingInt(target),
    } };
}

pub fn recent_choice(model: *const Model, next: Modal) ?Choice {
    assert(@backingInt(next) < std.enums.values(Modal).len);
    assert(model.picker.color.len == 3);

    if (next == model.modal) return null;

    const target = palette_target_of(model.modal) orelse return null;

    if (std.mem.eql(u8, &model.picker.color, &model.picker.origin)) return null;

    return .{ .palette_recent = .{ .color = model.picker.color, .target = @backingInt(target) } };
}

pub const Wheel = struct {
    center: Vertex,
    radius: f32,
};

pub const WheelPick = struct {
    hue: u32,
    saturation: u32,
};

pub const WheelGradients = struct {
    hue: Gradient,
    hue_stops: [wheel_hue_stops]Gradient.Stop,
    shade: Gradient,
    shade_stops: [2]Gradient.Stop,
};

pub const WheelPaint = struct {
    picker: *const Picker,
    scheme: ColorScheme,
    wheel: Wheel,
};

pub const wheel_commands_max: u32 = 5;
pub const wheel_radius: i32 = 100;
pub const wheel_side: i32 = 2 * (wheel_radius + wheel_margin);
const wheel_hue_stops: u32 = 7;
const wheel_margin: i32 = 10;
const wheel_marker_radius: f32 = 7;
const wheel_step_coarse: u32 = 10;

pub fn wheel_of() Wheel {
    assert(wheel_radius > 0);
    assert(wheel_marker_radius + 2 < wheel_margin);

    const middle: f32 = @floatFromInt(@divExact(wheel_side, 2));

    return .{
        .center = .{ .column = middle, .row = middle },
        .radius = @floatFromInt(wheel_radius),
    };
}

pub fn wheel_key(picker: *const Picker, key: ghost.Key, coarse: bool) ?WheelPick {
    assert(picker.hue <= hue_maximum);
    assert(picker.saturation <= percent_maximum);

    const step: u32 = if (coarse) wheel_step_coarse else 1;
    const turn = hue_maximum + 1;

    const result: WheelPick = switch (key) {
        .left => .{ .hue = (picker.hue + turn - step) % turn, .saturation = picker.saturation },
        .right => .{ .hue = (picker.hue + step) % turn, .saturation = picker.saturation },
        .down => .{ .hue = picker.hue, .saturation = picker.saturation -| step },
        .up => .{
            .hue = picker.hue,
            .saturation = @min(picker.saturation + step, percent_maximum),
        },
        else => return null,
    };

    assert(result.hue <= hue_maximum);
    assert(result.saturation <= percent_maximum);

    return result;
}

pub fn wheel_pick(wheel: Wheel, point: Vertex) WheelPick {
    assert(wheel.radius > 0);
    assert(point.is_finite());

    const horizontal = point.column - wheel.center.column;
    const vertical = point.row - wheel.center.row;
    const distance = @sqrt(horizontal * horizontal + vertical * vertical);
    const share = @min(distance / wheel.radius, 1);
    var degrees = std.math.radiansToDegrees(std.math.atan2(-vertical, horizontal));

    if (degrees < 0) degrees += 360;

    const result: WheelPick = .{
        .hue = @as(u32, @intFromFloat(@round(degrees))) % 360,
        .saturation = percent_of(share),
    };

    assert(result.hue <= hue_maximum);
    assert(result.saturation <= percent_maximum);

    return result;
}

pub fn wheel_point(wheel: Wheel, pick: WheelPick) Vertex {
    assert(pick.hue <= hue_maximum);
    assert(pick.saturation <= percent_maximum);
    assert(wheel.radius > 0);

    const radians = std.math.degreesToRadians(@as(f32, @floatFromInt(pick.hue)));
    const scale: f32 = @floatFromInt(percent_maximum);
    const reach = wheel.radius * @as(f32, @floatFromInt(pick.saturation)) / scale;

    return .{
        .column = wheel.center.column + reach * @cos(radians),
        .row = wheel.center.row - reach * @sin(radians),
    };
}

pub fn wheel_commands(
    request: WheelPaint,
    gradients: *WheelGradients,
    out: *[wheel_commands_max]Command,
) []const Command {
    assert(request.wheel.radius > 0);
    assert(request.picker.brightness <= percent_maximum);

    const colors = theme.colors_of(request.scheme);
    const wheel = request.wheel;

    wheel_gradients_fill(gradients, wheel, request.picker.brightness);

    const disc: ghost.display_list.Box = .{
        .column = wheel.center.column - wheel.radius,
        .height = wheel.radius * 2,
        .row = wheel.center.row - wheel.radius,
        .width = wheel.radius * 2,
    };

    const marker = wheel_point(wheel, .{
        .hue = request.picker.hue,
        .saturation = request.picker.saturation,
    });

    const halo = wheel_marker_radius + 1.5;

    out.* = .{
        .{ .render_hints = .{ .antialiasing = true } },
        .{ .ellipse = .{ .box = disc, .fill = .{ .gradient = &gradients.hue } } },
        .{ .ellipse = .{
            .box = disc,
            .fill = .{ .gradient = &gradients.shade },
            .pen = .{ .brush = .{ .color = colors.control_border }, .width = 1 },
        } },
        .{ .ellipse = .{
            .box = .{
                .column = marker.column - halo,
                .height = halo * 2,
                .row = marker.row - halo,
                .width = halo * 2,
            },
            .pen = .{ .brush = .{ .color = theme.black.faded(110) }, .width = 1 },
        } },
        .{ .ellipse = .{
            .box = .{
                .column = marker.column - wheel_marker_radius,
                .height = wheel_marker_radius * 2,
                .row = marker.row - wheel_marker_radius,
                .width = wheel_marker_radius * 2,
            },
            .fill = .{ .color = swatch_of(request.picker.color) },
            .pen = .{ .brush = .{ .color = theme.white }, .width = 2 },
        } },
    };

    assert(gradients.hue.is_valid());
    assert(gradients.shade.is_valid());

    return out;
}

fn wheel_gradients_fill(gradients: *WheelGradients, wheel: Wheel, brightness: u32) void {
    assert(brightness <= percent_maximum);
    assert(wheel.radius > 0);

    const last: f32 = @floatFromInt(wheel_hue_stops - 1);
    const value = @as(f32, @floatFromInt(brightness)) / @as(f32, @floatFromInt(percent_maximum));
    const gray = rgb_of(.{ .hue = 0, .saturation = 0, .value = value })[0];

    for (&gradients.hue_stops, 0..) |*stop, index| {
        const position = @as(f32, @floatFromInt(index)) / last;

        stop.* = .{
            .color = swatch_of(rgb_of(.{ .hue = position * 360, .saturation = 1, .value = value })),
            .position = position,
        };
    }

    gradients.shade_stops = .{
        .{ .color = .{ .alpha = 255, .blue = gray, .green = gray, .red = gray }, .position = 0 },
        .{ .color = .{ .alpha = 0, .blue = 0, .green = 0, .red = 0 }, .position = 1 },
    };

    gradients.hue = .{
        .shape = .{ .conical = .{ .angle = 0, .center = wheel.center } },
        .stops = &gradients.hue_stops,
    };

    gradients.shade = .{
        .shape = .{ .radial = .{
            .center = wheel.center,
            .focal_point = wheel.center,
            .radius = wheel.radius,
        } },
        .stops = &gradients.shade_stops,
    };
}

pub fn recolor_shown(model: *const Model) bool {
    assert(model.snapshot.model_progress <= 1000);
    assert(model.snapshot.settings.blur_strength <= 1);

    if (!model.snapshot.gpu) return false;
    if (!model.snapshot.models.get(.background).ready()) return false;

    return model.snapshot.models.get(.hair_and_clothes).ready();
}

pub fn gpu_missing(model: *const Model, entry: model_module.Model) bool {
    assert(model.snapshot.model_progress <= 1000);
    assert(entry.label().len > 0);

    if (!entry.needs_gpu()) return false;
    if (model.snapshot.gpu) return false;

    return model.snapshot.models.get(entry) == .absent;
}

pub fn model_note_text(
    buffer: *[model_note_bytes_max]u8,
    entry: model_module.Model,
    status: []const u8,
) []const u8 {
    assert(status.len > 0);
    assert(status.len <= model_status_bytes_max);

    const printed = if (entry.attribution()) |attribution|
        std.mem.print(buffer, "{s}" ++ note_separator ++ "{s}", .{ status, attribution })
    else
        std.mem.print(buffer, "{s}", .{status});

    const result = printed catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    };

    assert(result.len >= status.len);

    return result;
}

pub fn size_text(buffer: *[8]u8, bytes: u64) []const u8 {
    assert(bytes > 0);
    assert(bytes <= model_module.limits.download_bytes_max);

    const megabytes = @max(@divFloor(bytes + 500_000, 1_000_000), 1);
    const tenths = @divFloor(bytes + 50_000_000, 100_000_000);

    const printed = if (megabytes < 1000)
        std.mem.print(buffer, "{d} MB", .{megabytes})
    else
        std.mem.print(buffer, "{d}.{d} GB", .{ @divFloor(tenths, 10), tenths % 10 });

    return printed catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    };
}

pub fn voice_text(buffer: *[8]u8, control: audio.Voice.Control, value: i32) []const u8 {
    const range = audio.Voice.range_of(control);

    assert(value >= range.minimum);
    assert(value <= range.maximum);

    if (control != .pitch) {
        if (value == 0) return "Off";
    }

    const printed = if (control != .pitch)
        std.mem.print(buffer, "{d}%", .{value})
    else if (value > 0)
        std.mem.print(buffer, "+{d}" ++ pitch_unit, .{value})
    else
        std.mem.print(buffer, "{d}" ++ pitch_unit, .{value});

    return printed catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    };
}

pub fn teach_text_of(model: *const Model) TeachText {
    assert(model.teach_slot < Hand.Gesture.slot_count);
    assert(model.snapshot.recording.slot < Hand.Gesture.slot_count);

    const recording = &model.snapshot.recording;

    switch (model.snapshot.status) {
        .live => {},
        .missing => return .missing,
        .idle => return if (model.preview_hidden) .hidden else .starting,
        .shutter_closed => return .shutter_closed,
    }

    if (recording.slot == model.teach_slot) {
        switch (recording.state) {
            .idle => {},
            .waiting => return .waiting,
            .recording => return .recording,
            .done => return .done,
            .failed => return .failed,
        }
    }

    if (model.snapshot.gestures_taught[model.teach_slot]) return .taught;

    return .ready;
}

pub fn teach_permille(model: *const Model) u16 {
    assert(model.teach_slot < Hand.Gesture.slot_count);
    assert(model.snapshot.recording.progress_permille <= 1000);

    const recording = &model.snapshot.recording;

    if (recording.slot != model.teach_slot) return 0;

    return switch (recording.state) {
        .idle, .waiting, .failed => 0,
        .recording => recording.progress_permille,
        .done => 1000,
    };
}

pub fn glasses_index(choice: Face.Style.Glasses) u32 {
    assert(glasses_order.len == glasses.len);
    assert(@backingInt(choice) < glasses_order.len);

    for (glasses_order, 0..) |candidate, index| {
        if (candidate == choice) {
            const result: u32 = @intCast(index);

            assert(result < glasses.len);

            return result;
        }
    }

    unreachable;
}

pub fn hat_index(choice: Face.Style.Hat) u32 {
    assert(hat_order.len == hats.len);
    assert(@backingInt(choice) < hat_order.len);

    for (hat_order, 0..) |candidate, index| {
        if (candidate == choice) {
            const result: u32 = @intCast(index);

            assert(result < hats.len);

            return result;
        }
    }

    unreachable;
}

pub fn default_action(route: audio.pipeline.Route, on: bool) Action {
    assert(@backingInt(route) < 2);
    assert(@intFromBool(on) <= 1);

    return .{ .default_device = .{
        .on = @intFromBool(on),
        .route = @backingInt(route),
    } };
}

pub fn empty_state_text(model: *const Model) []const u8 {
    assert(
        @backingInt(model.snapshot.status) <= @backingInt(snapshot_module.Status.shutter_closed),
    );

    assert(Shutter.label.len > 0);

    if (model.preview_hidden) return "Preview hidden";

    return switch (model.snapshot.status) {
        .idle, .live => "No preview",
        .missing => "No camera",
        .shutter_closed => Shutter.label,
    };
}

const testing = std.testing;

test "HSV and RGB round-trip across primary and neutral colours" {
    const samples = [_][3]u8{
        .{ 0, 0, 0 },
        .{ 255, 255, 255 },
        .{ 0x6c, 0x5c, 0xe7 },
        .{ 0x00, 0xb1, 0x40 },
        .{ 0xc2, 0x5b, 0x6b },
    };

    for (samples) |rgb| {
        const back = rgb_of(hsv_of(rgb));

        for (rgb, back) |before, after| {
            const diff = if (before >= after) before - after else after - before;

            try testing.expect(diff <= 1);
        }
    }
}

test "swatch hit testing maps none, every shown colour, and custom to their slots" {
    const width: f32 = 280;
    const step: f32 = @floatFromInt(theme.swatch_size + theme.swatch_gap);

    const strips = [_]struct { count: u32, has_none: bool }{
        .{ .count = 6, .has_none = true },
        .{ .count = 2, .has_none = true },
        .{ .count = 6, .has_none = false },
        .{ .count = 0, .has_none = false },
    };

    for (strips) |strip| {
        const total = @as(u32, @intFromBool(strip.has_none)) + strip.count + 1;
        const left = swatch_strip_left(width, total);

        for (0..total) |position| {
            const column = left + @as(f32, @floatFromInt(position)) * step + 12;

            const hit = swatch_hit(.{
                .column = column,
                .count = strip.count,
                .has_none = strip.has_none,
                .width = width,
            });

            const color_index = @as(i64, @intCast(position)) - @intFromBool(strip.has_none);

            const expected: SwatchSlot = if (color_index < 0)
                .none
            else if (position == total - 1)
                .custom
            else
                .{ .color = @intCast(color_index) };

            try testing.expectEqual(@as(?SwatchSlot, expected), hit);
        }

        const before = swatch_hit(.{
            .column = left - 6,
            .count = strip.count,
            .has_none = strip.has_none,
            .width = width,
        });

        const gap = swatch_hit(.{
            .column = left + @as(f32, @floatFromInt(theme.swatch_size)) + 7,
            .count = strip.count,
            .has_none = strip.has_none,
            .width = width,
        });

        try testing.expectEqual(@as(?SwatchSlot, null), before);
        try testing.expectEqual(@as(?SwatchSlot, null), gap);
    }
}

test "the selected ring beats the hover ring, and only the hovered slot lights" {
    const second: SwatchSlot = .{ .color = 2 };
    const chosen: SwatchFocus = .{ .hover = second, .selected = second };
    const hovered: SwatchFocus = .{ .hover = second, .selected = .custom };
    const idle: SwatchFocus = .{ .hover = null, .selected = .custom };
    const bare: SwatchFocus = .{ .hover = .none, .selected = .none };

    try testing.expectEqual(SwatchRing.selected, swatch_ring_of(second, &chosen));
    try testing.expectEqual(SwatchRing.hovered, swatch_ring_of(second, &hovered));
    try testing.expectEqual(SwatchRing.plain, swatch_ring_of(.{ .color = 1 }, &hovered));
    try testing.expectEqual(SwatchRing.plain, swatch_ring_of(.none, &idle));
    try testing.expectEqual(SwatchRing.selected, swatch_ring_of(.none, &bare));
}

test "the strip selects the shown colour it holds and otherwise lights custom or none" {
    const palette = settings_module.palettes_default.get(.lips);
    const shown = palette.shown();
    const lips = settings_module.palette_presets.get(.lips);

    const base: SwatchPaint = .{
        .current = null,
        .has_none = true,
        .hover = null,
        .scheme = .dark,
        .shown = &shown,
        .width = 280,
    };

    var request = base;

    try testing.expectEqual(SwatchSlot.none, swatch_selected(&request));

    for (lips[0..shown.count], 0..) |color, index| {
        request.current = color;

        try testing.expectEqual(SwatchSlot{ .color = @intCast(index) }, swatch_selected(&request));
    }

    request.current = .{ 1, 2, 3 };

    try testing.expectEqual(SwatchSlot.custom, swatch_selected(&request));
}

test "the swatch strip divides favorites from recents only when both are shown" {
    var palette = settings_module.palettes_default.get(.clothes);
    const clothes = settings_module.palette_presets.get(.clothes);
    var out: [swatch_commands_max]Command = undefined;

    const lines_none = swatch_line_count(&palette, &out);

    palette.favorite_set(clothes[3], true);

    const lines_mixed = swatch_line_count(&palette, &out);

    for (clothes) |color| {
        if (palette.favorite(color)) continue;

        palette.favorite_set(color, true);
    }

    const lines_full = swatch_line_count(&palette, &out);

    try testing.expectEqual(lines_none, lines_full);
    try testing.expectEqual(lines_none + 1, lines_mixed);
}

fn swatch_line_count(palette: *const Palette, out: *[swatch_commands_max]Command) u32 {
    const shown = palette.shown();

    const commands = swatch_commands(
        &.{
            .current = null,
            .has_none = true,
            .hover = null,
            .scheme = .light,
            .shown = &shown,
            .width = 280,
        },
        out,
    );

    var count: u32 = 0;

    for (commands) |command| {
        if (command == .line) count += 1;
    }

    assert(count <= commands.len);

    return count;
}

test "a wheel pick and the point it draws at round trip for every hue and saturation" {
    const wheel = wheel_of();

    for (0..hue_maximum + 1) |hue| {
        for (1..percent_maximum + 1) |saturation| {
            const pick: WheelPick = .{ .hue = @intCast(hue), .saturation = @intCast(saturation) };

            try testing.expectEqual(pick, wheel_pick(wheel, wheel_point(wheel, pick)));
        }
    }
}

test "the wheel puts red at three o'clock, hue climbing counterclockwise, white at the centre" {
    const wheel = wheel_of();
    const middle = wheel.center;
    const reach = wheel.radius;

    const Case = struct { column: f32, hue: u32, row: f32, saturation: u32 };

    const cases = [_]Case{
        .{ .column = reach, .hue = 0, .row = 0, .saturation = 100 },
        .{ .column = 0, .hue = 90, .row = -reach, .saturation = 100 },
        .{ .column = -reach, .hue = 180, .row = 0, .saturation = 100 },
        .{ .column = 0, .hue = 270, .row = reach * 0.5, .saturation = 50 },
        .{ .column = reach * 3, .hue = 0, .row = 0, .saturation = 100 },
        .{ .column = -middle.column, .hue = 135, .row = -middle.row, .saturation = 100 },
        .{ .column = 0, .hue = 0, .row = 0, .saturation = 0 },
    };

    for (cases) |case| {
        const point: Vertex = .{
            .column = middle.column + case.column,
            .row = middle.row + case.row,
        };

        const expected: WheelPick = .{ .hue = case.hue, .saturation = case.saturation };

        try testing.expectEqual(expected, wheel_pick(wheel, point));
    }
}

test "arrow keys turn the hue around the wheel and slide saturation along a spoke" {
    var picker: Picker = undefined;

    picker.open(.{ 255, 0, 0 });

    const Case = struct { coarse: bool, hue: u32, key: ghost.Key, saturation: u32 };

    const red_cases = [_]Case{
        .{ .coarse = false, .hue = 359, .key = .left, .saturation = 100 },
        .{ .coarse = true, .hue = 350, .key = .left, .saturation = 100 },
        .{ .coarse = false, .hue = 1, .key = .right, .saturation = 100 },
        .{ .coarse = true, .hue = 0, .key = .up, .saturation = 100 },
        .{ .coarse = true, .hue = 0, .key = .down, .saturation = 90 },
    };

    for (red_cases) |case| {
        const expected: WheelPick = .{ .hue = case.hue, .saturation = case.saturation };

        try testing.expectEqual(expected, wheel_key(&picker, case.key, case.coarse).?);
    }

    try testing.expectEqual(@as(?WheelPick, null), wheel_key(&picker, .tab, false));
    try testing.expect(picker.wheel_set(.{ .hue = 355, .saturation = 4 }));
    try testing.expect(!picker.wheel_set(.{ .hue = 355, .saturation = 4 }));

    const pale_cases = [_]Case{
        .{ .coarse = true, .hue = 5, .key = .right, .saturation = 4 },
        .{ .coarse = true, .hue = 355, .key = .down, .saturation = 0 },
    };

    for (pale_cases) |case| {
        const expected: WheelPick = .{ .hue = case.hue, .saturation = case.saturation };

        try testing.expectEqual(expected, wheel_key(&picker, case.key, case.coarse).?);
    }

    const expected = rgb_of(.{ .hue = 355, .saturation = 0.04, .value = 1 });

    try testing.expectEqualSlices(u8, &expected, &picker.color);
}

test "hover actions fire only on a change, and a leave clears only its own strip" {
    var model: Model = undefined;

    model.init();

    const lips: SwatchHover = .{ .slot = .{ .color = 1 }, .target = .lips };
    const lips_action: ?Action = .{ .swatch_hover = lips };
    const cleared: ?Action = .{ .swatch_hover = null };
    const pointer: ?ghost.Cursor = .pointer;

    const entered: SwatchHovered = .{ .slot = lips.slot, .target = .lips };
    const left_lips: SwatchHovered = .{ .slot = null, .target = .lips };
    const left_hair: SwatchHovered = .{ .slot = null, .target = .hair };

    try testing.expectEqual(lips_action, hover_action(&model, entered));
    try testing.expectEqual(@as(?Action, null), hover_action(&model, left_lips));

    model.swatch_hover = lips;

    try testing.expectEqual(@as(?Action, null), hover_action(&model, entered));
    try testing.expectEqual(@as(?Action, null), hover_action(&model, left_hair));
    try testing.expectEqual(cleared, hover_action(&model, left_lips));
    try testing.expectEqual(@as(?SwatchSlot, null), swatch_hover_of(&model, .hair));
    try testing.expectEqual(@as(?SwatchSlot, lips.slot), swatch_hover_of(&model, .lips));
    try testing.expectEqual(pointer, swatch_cursor_of(&model, .lips));
    try testing.expectEqual(@as(?ghost.Cursor, null), swatch_cursor_of(&model, .clothes));

    const custom = hover_action(&model, .{ .slot = .custom, .target = .lips }).?;

    try testing.expectEqual(SwatchSlot.custom, custom.swatch_hover.?.slot);
}

test "leaving a colour dialog records the colour as recent only when it changed" {
    var model: Model = undefined;

    model.init();
    model.modal = .color_hair;
    model.picker.open(.{ 10, 20, 30 });

    try testing.expectEqual(@as(?Choice, null), recent_choice(&model, .style));

    model.picker.hex = .empty;
    try model.picker.hex.set("#405060");
    try testing.expect(model.picker.hex_read());

    try testing.expectEqual(@as(?Choice, null), recent_choice(&model, .color_hair));

    const choice = recent_choice(&model, .style).?;

    try testing.expectEqual(@backingInt(PaletteTarget.hair), choice.palette_recent.target);
    try testing.expectEqualSlices(u8, &.{ 0x40, 0x50, 0x60 }, &choice.palette_recent.color);

    model.modal = .style;

    try testing.expectEqual(@as(?Choice, null), recent_choice(&model, .none));
    try testing.expectEqual(Modal.style, color_modal_back(.color_hair));
    try testing.expectEqual(Modal.none, color_modal_back(.color));
    try testing.expectEqual(Modal.none, color_modal_back(.settings));
}

test "the favorite switch adds and removes the picked colour and refuses a seventh" {
    var model: Model = undefined;

    model.init();
    model.modal = .color;
    model.picker.open(.{ 1, 2, 3 });

    const add = favorite_choice(&model, true).?;

    try testing.expectEqual(@as(u8, 1), add.palette_favorite.on);
    try testing.expectEqual(@backingInt(PaletteTarget.background), add.palette_favorite.target);
    try testing.expectEqual(@as(?Choice, null), favorite_choice(&model, false));

    model.choice_apply(&add);

    try testing.expect(model.snapshot.palettes.get(.background).favorite(.{ 1, 2, 3 }));
    try testing.expectEqual(@as(?Choice, null), favorite_choice(&model, true));

    const remove = favorite_choice(&model, false).?;

    try testing.expectEqual(@as(u8, 0), remove.palette_favorite.on);

    for (0..settings_module.swatches_max - 1) |index| {
        model.picker.open(.{ 200, @intCast(index), 7 });
        model.choice_apply(&favorite_choice(&model, true).?);
    }

    model.picker.open(.{ 99, 99, 99 });

    try testing.expect(model.snapshot.palettes.get(.background).favorites.full());
    try testing.expectEqual(@as(?Choice, null), favorite_choice(&model, true));

    model.modal = .style;

    try testing.expectEqual(@as(?Choice, null), favorite_choice(&model, true));
}

test "a swatch press picks its colour, none turns the colour off, and custom opens the picker" {
    var model: Model = undefined;

    model.init();
    model.snapshot.settings.style.lips = .{ 5, 6, 7 };

    const shown = model.snapshot.palettes.get(.lips).shown();

    const color = swatch_press_action(&model, .lips, &shown, .{ .color = 3 }).?;
    const none = swatch_press_action(&model, .lips, &shown, .none).?;
    const custom = swatch_press_action(&model, .lips, &shown, .custom).?;

    try testing.expectEqual(@as(u8, 1), color.choice.lips.on);
    try testing.expectEqualSlices(u8, &shown.colors[3], &color.choice.lips.color);
    try testing.expectEqual(@as(u8, 0), none.choice.lips.on);
    try testing.expectEqualSlices(u8, &.{ 5, 6, 7 }, &none.choice.lips.color);
    try testing.expectEqual(Modal.color_lips, custom.modal);

    model.snapshot.settings.style.lips = null;

    try testing.expectEqual(@as(?Action, null), swatch_press_action(&model, .lips, &shown, .none));

    const background = model.snapshot.palettes.get(.background).shown();
    const pick = swatch_press_action(&model, .background, &background, .{ .color = 0 }).?;
    const open = swatch_press_action(&model, .background, &background, .custom).?;

    try testing.expectEqualSlices(u8, &background.colors[0], &pick.choice.color);
    try testing.expectEqual(Modal.color, open.modal);
}

test "each voice menu entry names the preset it applies" {
    var buffer: [16]u8 = undefined;

    for (voice_presets, voice_preset_order) |name, preset| {
        try testing.expect(name.len <= buffer.len);

        for (name, 0..) |byte, index| {
            buffer[index] = if (byte == ' ') '_' else std.ascii.toLower(byte);
        }

        try testing.expectEqualStrings(@tagName(preset), buffer[0..name.len]);
    }
}
