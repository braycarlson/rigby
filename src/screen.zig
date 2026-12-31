const std = @import("std");

const ghost = @import("ghost");
const snapshot_options = @import("snapshot_options");

const audio = @import("audio.zig");
const Effects = @import("effects.zig");
const Emoji = @import("emoji.zig");
const Face = @import("face.zig");
const Grade = @import("grade.zig");
const jpeg = @import("jpeg.zig");
const LookSample = @import("look_sample.zig");
const modals_module = @import("modals.zig");
const model_module = @import("model.zig");
const picture_module = @import("picture.zig");
const settings_module = @import("settings.zig");
const snapshot_module = @import("snapshot.zig");
const state = @import("screen_state.zig");
const theme = @import("theme.zig");
const tune_panel = @import("tune_panel.zig");

const assert = std.debug.assert;
const Box = ghost.display_list.Box;
const Color = ghost.Color;
const ColorScheme = ghost.ColorScheme;
const Command = ghost.display_list.Command;
const Point = ghost.Point;
const Size = ghost.Size;
const Widget = ghost.Widget;

pub const Action = state.Action;
pub const FileUse = state.FileUse;
pub const Hex = state.Hex;
pub const HSV = state.HSV;
pub const Labels = state.Labels;
pub const Modal = state.Modal;
pub const Model = state.Model;
pub const Picker = state.Picker;
pub const Section = state.Section;
pub const Sections = state.Sections;
pub const SettingsTab = state.SettingsTab;
pub const avatars = state.avatars;
pub const effects = state.effects;
pub const glasses = state.glasses;
pub const hats = state.hats;
pub const hsv_of = state.hsv_of;
pub const looks = state.looks;
pub const palette_target_of = state.palette_target_of;
pub const presets = state.presets;
pub const react_emoji = state.react_emoji;
pub const react_picker = state.react_picker;
pub const reaction_labels = state.reaction_labels;
pub const recent_choice = state.recent_choice;
pub const rgb_of = state.rgb_of;
pub const sections = state.sections;
pub const settings_tabs = state.settings_tabs;
pub const settings_width = state.settings_width;
pub const swatch_choice = state.swatch_choice;
pub const swatch_initial = state.swatch_initial;
pub const trigger_labels = state.trigger_labels;
pub const voice_presets = state.voice_presets;
pub const voices = state.voices;

pub const EmojiIcon = struct {
    icon: ghost.Icon,
    images: [emoji_sides.len]ghost.Image,
    pixels: [emoji_pixels_count]u32,

    pub fn fill(emoji_icon: *EmojiIcon, emoji: *const Emoji, storage: []u8) *const ghost.Icon {
        assert(storage.len >= emoji_storage_bytes);
        assert(emoji.levels[0].width == Emoji.side_max);

        var offset: u32 = 0;

        for (emoji_sides, &emoji_icon.images) |side, *image| {
            const count = side * side;
            const sprite = emoji.scaled(side, storage[0 .. count * 4]);
            const target = emoji_icon.pixels[offset..][0..count];

            emoji_pixels_fill(&sprite, target);

            image.* = ghost.Image.init(target, .{ .height = side, .width = side });
            offset += count;
        }

        emoji_icon.icon = .{ .images = &emoji_icon.images };

        assert(offset == emoji_pixels_count);
        assert(emoji_icon.icon.is_valid());

        return &emoji_icon.icon;
    }
};

pub const capacity: ghost.Capacity = .{
    .height_max = 2400,
    .svg_layers_max = 2,
    .widgets_max = 2048,
    .width_max = 3840,
    .windows_max = 8,
};

pub const emoji_storage_bytes: u32 = emoji_side_max * emoji_side_max * 4;
pub const window_height_default: u32 = 900;
pub const window_height_min: u32 = 640;
pub const window_width_default: u32 = 1280;
pub const window_width_min: u32 = 960;

const bg_details_gap: i32 = 8;
const color_label_width: i32 = 64;
const combo_width_min: u32 = 96;
const emoji_side_max: u32 = emoji_sides[emoji_sides.len - 1];
const look_tile_commands_max: u32 = 12;
const look_tile_height: i32 = 74;
const look_tile_width: i32 = 96;
const look_tiles_max: u32 = 10;
const look_tiles_visible_min: u32 = 3;
const perf_bytes_max: u32 = 16;
const readout_line_height: f32 = 18;
const readout_margin: f32 = 14;
const readout_opacity: u8 = 140;
const readout_padding: f32 = 10;
const readout_radius: f32 = 10;
const readout_width: f32 = 112;
const stage_commands_max: u32 = 24;
const stage_gap: i32 = 12;
const swatch_width_default: i32 = 250;

const emoji_sides = [_]u32{
    theme.emoji_size_card,
    theme.emoji_size_picker,
    theme.emoji_size_card * 2,
    theme.emoji_size_picker * 2,
};

const emoji_pixels_count: u32 = count: {
    var total: u32 = 0;

    for (emoji_sides) |side| total += side * side;

    break :count total;
};

comptime {
    assert(std.sort.isSorted(u32, &emoji_sides, {}, std.sort.asc(u32)));
    assert(emoji_side_max <= Emoji.side_max);

    const clip_row_fixed_width = theme.label_width + 2 * theme.row_gap + theme.control_height;

    assert(clip_row_fixed_width + combo_width_min + 2 * theme.card_padding < state.settings_width);
}

const role_emoji_card = [_]ghost.Attribute{.{ .name = "role", .value = "emoji_card" }};
const role_muted = [_]ghost.Attribute{.{ .name = "role", .value = "muted" }};
const role_segment = [_]ghost.Attribute{.{ .name = "role", .value = "segment" }};

const role_segment_selected = [_]ghost.Attribute{
    .{ .name = "role", .value = "segment_selected" },
};

const role_segment_track = [_]ghost.Attribute{.{ .name = "role", .value = "segment_track" }};
const role_title = [_]ghost.Attribute{.{ .name = "role", .value = "title" }};

pub fn ViewType(comptime Application: type) type {
    return struct {
        accent: ?Color,
        bg_blur_buffer: [8]u8,
        bg_blur_row: Widget,
        bg_blur_slider: Widget,
        bg_blur_value: Widget,
        bg_color_row: Widget,
        bg_depth_row: Widget,
        bg_depth_toggle: Widget,
        bg_details: Widget,
        bg_image_button: Widget,
        bg_image_row: Widget,
        bg_segments: [state.effects.len]Widget,
        bg_subject_row: Widget,
        bg_subject_toggle: Widget,
        bg_swatch_commands: [state.swatch_commands_max]Command,
        bg_swatch_state: ?BgSwatchState,
        bg_swatch_width_px: i32,
        bg_swatches: Widget,
        brand_svg: Widget,
        camera_combo: Widget,
        camera_digest: u64,
        cards: [state.sections.len]Widget,
        face_auto_frame: Widget,
        face_auto_frame_row: Widget,
        face_avatar_combo: Widget,
        face_avatar_digest: u64,
        face_avatar_row: Widget,
        face_image_button: Widget,
        face_image_row: Widget,
        face_photo_button: Widget,
        face_photo_row: Widget,
        face_reactions_adjust: Widget,
        face_reactions_row: Widget,
        face_reactions_toggle: Widget,
        face_smoothing_buffer: [8]u8,
        face_smoothing_row: Widget,
        face_smoothing_slider: Widget,
        face_smoothing_value: Widget,
        face_style_button: Widget,
        face_style_row: Widget,
        icons: theme.Icons,
        letterbox_toggle: Widget,
        look_images: [Grade.look_count]?*const ghost.Image,
        look_next: Widget,
        look_previous: Widget,
        look_state: ?LookState,
        look_strip: Widget,
        look_tile_commands: [look_tiles_max][look_tile_commands_max]Command,
        look_tiles: [look_tiles_max]Widget,
        look_visible: u32,
        mic_echo: Widget,
        mic_echo_row: Widget,
        mic_isolation: Widget,
        mic_isolation_row: Widget,
        mic_level: Widget,
        mic_monitor: Widget,
        mic_noise: Widget,
        mic_strength_buffer: [8]u8,
        mic_strength_slider: Widget,
        mic_strength_value: Widget,
        mirror_toggle: Widget,
        modals: modals_module.ModalsType(Application),
        perf_buffers: [3][perf_bytes_max]u8,
        picture: ?*const ghost.Image,
        picture_revision: u64,
        preview_button: Widget,
        profile_combo: Widget,
        profile_delete: Widget,
        profile_digest: u64,
        profile_save: Widget,
        react_buttons: [state.react_emoji.len]Widget,
        react_more: Widget,
        resolution_combo: Widget,
        resolution_digest: u64,
        scheme: ColorScheme,
        settings_button: Widget,
        sidebar_scroll: Widget,
        speaker_noise: Widget,
        stage_area: Widget,
        stage_commands: [stage_commands_max]Command,
        stage_lens: [4]ghost.Vertex,
        stage_size: Size,
        stage_state: ?StageState,
        theme_button: Widget,
        toast_box: Widget,
        toast_close: Widget,
        toast_dot: Widget,
        toast_dot_color: ?ghost.Color,
        toast_dot_commands: [2]Command,
        toast_label: Widget,
        tune: tune_panel.PanelType(Application),
        voice_clip_choose: Widget,
        voice_clip_combo: Widget,
        voice_clip_digest: u64,
        voice_clip_row: Widget,
        voice_effect_combo: Widget,
        voice_effect_digest: u64,
        voice_pitch_buffer: [8]u8,
        voice_pitch_row: Widget,
        voice_pitch_slider: Widget,
        voice_pitch_value: Widget,
        voice_preset_combo: Widget,
        window: Widget,

        const View = @This();

        const ActionRowSpec = struct {
            button_text: []const u8,
            caption: []const u8,
        };

        const BgSwatchState = struct {
            color: [3]u8,
            hover: ?state.SwatchSlot,
            scheme: ColorScheme,
            shown: settings_module.Palette.Shown,
            width: i32,
        };

        const LookState = struct {
            accent: ghost.Color,
            offset: u32,
            scheme: ColorScheme,
            selected: u32,
            visible: u32,
        };

        const StageState = struct {
            performance: snapshot_module.Performance,
            performance_overlay: bool,
            picture_present: bool,
            picture_revision: u64,
            preview_hidden: bool,
            scheme: ColorScheme,
            size: Size,
            status: snapshot_module.Status,
        };

        const PercentSliderTarget = struct {
            buffer: *[8]u8,
            slider: Widget,
            strength: f32,
            value_label: Widget,
            zero_text: ?[]const u8,
        };

        const SliderRequest = struct {
            label: []const u8,
            maximum: i32,
            minimum: i32,
            step: i32,
        };

        pub fn init(
            view: *View,
            application: *Application,
            window: Widget,
            scheme: ColorScheme,
        ) !void {
            assert(application.tree.is_live(window));
            assert(@backingInt(scheme) <= @backingInt(ColorScheme.dark));

            view.accent = null;
            view.bg_swatch_state = null;
            view.bg_swatch_width_px = 0;
            view.camera_digest = 0;
            view.face_avatar_digest = 0;
            view.look_images = @splat(null);
            view.look_state = null;
            view.look_visible = 0;
            view.picture = null;
            view.picture_revision = 0;
            view.profile_digest = 0;
            view.resolution_digest = 0;
            view.scheme = scheme;
            view.stage_size = .{ .height = 700, .width = 800 };
            view.stage_state = null;
            view.toast_dot_color = null;
            view.voice_clip_digest = 0;
            view.voice_effect_digest = 0;
            view.window = window;

            try view.icons.init(scheme);
            try view.build_header(application, window);

            const body = try application.add(window, .{ .box = .{
                .orientation = .horizontal,
                .spacing = theme.sidebar_gap,
            } });

            application.stretch_set(body, 1);

            try view.build_sidebar(application, body);
            try view.build_stage(application, body);
            try view.modals.init(application, window);
        }

        pub fn scheme_set(
            view: *View,
            application: *Application,
            model: *const Model,
            scheme: ColorScheme,
        ) !void {
            assert(application.tree.is_live(view.window));
            assert(@backingInt(scheme) <= @backingInt(ColorScheme.dark));

            view.scheme = scheme;

            try view.icons.init(scheme);

            const theme_icon: theme.IconName = if (scheme == .dark) .sun else .moon;

            try application.icon_set(view.theme_button, view.icons.icon(theme_icon));
            try view.synchronize(application, model);
        }

        pub fn emoji_icon_set(
            view: *const View,
            application: *Application,
            name: Emoji.Name,
            icon: *const ghost.Icon,
        ) !void {
            assert(@backingInt(name) < Emoji.name_count);
            assert(icon.is_valid());

            for (state.react_emoji, 0..) |entry, index| {
                if (entry == name) {
                    try application.icon_set(view.react_buttons[index], icon);

                    break;
                }
            }

            try view.modals.emoji_icon_set(application, name, icon);
        }

        pub fn look_image_set(view: *View, index: u32, image: ?*const ghost.Image) void {
            assert(index < Grade.look_count);

            if (image) |given| assert(given.width > 0);

            view.look_images[index] = image;
            view.look_state = null;
        }

        pub fn picture_set(
            view: *View,
            application: *Application,
            model: *const Model,
            image: ?*const ghost.Image,
        ) !void {
            assert(application.tree.is_live(view.stage_area));

            if (image) |given| assert(given.width > 0);

            view.picture = image;
            view.picture_revision +%= 1;

            try view.paint_stage(application, model);
        }

        fn build_header(view: *View, application: *Application, window: Widget) !void {
            assert(application.tree.is_live(window));
            assert(theme.mark_size > 0);

            const header = try application.add(window, .{ .box = .{
                .orientation = .horizontal,
                .spacing = 8,
            } });

            application.size_minimum_set(header, .{ .height = theme.header_height, .width = 0 });

            view.brand_svg = try application.add(header, .{ .svg = .{
                .document = view.icons.document(.brand),
                .scaling = .fitted,
            } });

            const mark: Size = .{ .height = theme.mark_size, .width = theme.mark_size };

            application.size_minimum_set(view.brand_svg, mark);
            application.size_maximum_set(view.brand_svg, mark);

            const title = try application.add(header, .{ .label = .{ .text = "rigby" } });

            try application.properties_set(title, &role_title);
            _ = try application.add(header, .{ .spacer = .{ .stretch = 1 } });

            const caption = try application.add(header, .{ .label = .{ .text = "Profile" } });

            try application.properties_set(caption, &role_muted);

            view.profile_combo = try application.add(header, .{ .combo_box = .{
                .items = &state.no_entries,
                .search = .{},
                .selected = 0,
            } });

            application.size_minimum_set(view.profile_combo, .{
                .height = theme.control_height,
                .width = state.profile_list_width,
            });

            view.profile_save = try application.add(header, .{ .button = .{ .text = "Save" } });
            view.profile_delete = try application.add(header, .{ .button = .{ .text = "Delete" } });

            const button_size: Size = .{
                .height = theme.control_height,
                .width = state.profile_button_width,
            };

            application.size_minimum_set(view.profile_save, button_size);
            application.size_minimum_set(view.profile_delete, button_size);

            const gap = try application.add(header, .{ .spacer = .{ .stretch = 0 } });

            application.size_minimum_set(gap, .{ .height = 0, .width = 8 });

            const theme_icon: theme.IconName = if (view.scheme == .dark) .sun else .moon;

            view.theme_button = try icon_button(application, header, view.icons.icon(theme_icon));
            view.settings_button = try icon_button(application, header, view.icons.icon(.settings));
        }

        fn icon_button(
            application: *Application,
            parent: Widget,
            icon: *const ghost.Icon,
        ) !Widget {
            assert(application.tree.is_live(parent));
            assert(icon.is_valid());

            const button = try application.add(parent, .{ .button = .{
                .icon = icon,
                .size = .small,
                .text = "",
            } });

            application.size_minimum_set(button, .{
                .height = theme.control_height,
                .width = theme.control_height,
            });

            return button;
        }

        fn build_sidebar(view: *View, application: *Application, body: Widget) !void {
            assert(application.tree.is_live(body));
            assert(view.cards.len == state.sections.len);

            view.sidebar_scroll = try application.add(body, .{ .scroll_view = .{
                .horizontal_bar = .always_off,
                .vertical_bar = .as_needed,
                .widget_resizable = .resizable,
            } });

            application.size_minimum_set(view.sidebar_scroll, .{
                .height = 0,
                .width = state.settings_width,
            });

            application.size_maximum_set(view.sidebar_scroll, .{
                .height = theme.widget_extent_max,
                .width = state.settings_width,
            });

            const column = try application.add(view.sidebar_scroll, .{ .box = .{
                .margins = .{ .bottom = 4, .left = 0, .right = 6, .top = 0 },
                .orientation = .vertical,
                .spacing = theme.card_gap,
            } });

            for (state.sections) |section| {
                const card = try application.add(column, .{ .card = .{
                    .header = .{
                        .animation = .instant,
                        .expansion = .expanded,
                        .icon = view.icons.icon(section_icon(section)),
                        .status = null,
                        .title = section_title(section),
                    },
                    .margins = ghost.Margins.uniform(theme.card_padding),
                    .orientation = .vertical,
                    .spacing = theme.row_gap,
                    .variant = .outlined,
                } });

                view.cards[@backingInt(section)] = card;
            }

            try view.build_camera_card(application);
            try view.build_react_card(application);
            try view.build_background_card(application);
            try view.build_face_card(application);
            try view.build_microphone_card(application);
            try view.build_voice_card(application);
            try view.tune.init(application, view.cards[@backingInt(Section.tune)]);
            try view.build_speaker_card(application);

            _ = try application.add(column, .{ .spacer = .{ .stretch = 1 } });
        }

        fn build_camera_card(view: *View, application: *Application) !void {
            assert(state.no_entries.len == 1);
            assert(state.action_button_width > 0);

            const card = view.cards[@backingInt(Section.camera)];
            const device_row = try labelled_row(application, card, "Device");

            view.camera_combo = try application.add(device_row, .{ .combo_box = .{
                .items = &state.no_entries,
                .search = .{},
                .selected = 0,
            } });

            application.stretch_set(view.camera_combo, 1);

            application.size_minimum_set(view.camera_combo, .{
                .height = 0,
                .width = combo_width_min,
            });

            const resolution_row = try labelled_row(application, card, "Resolution");

            view.resolution_combo = try application.add(resolution_row, .{ .combo_box = .{
                .items = &state.no_entries,
                .search = .{},
                .selected = 0,
            } });

            application.stretch_set(view.resolution_combo, 1);

            const mirror = try toggle_row(application, card, "Mirror");
            const letterbox = try toggle_row(application, card, "Letterbox");

            view.mirror_toggle = mirror[1];
            view.letterbox_toggle = letterbox[1];

            const preview_row = try action_row(application, card, &.{
                .button_text = "Hide",
                .caption = "Preview",
            });

            view.preview_button = preview_row[1];
        }

        fn build_react_card(view: *View, application: *Application) !void {
            assert(state.react_emoji.len == 8);
            assert(theme.control_height > 0);

            const card = view.cards[@backingInt(Section.react)];

            const row = try application.add(card, .{ .box = .{
                .orientation = .horizontal,
                .spacing = 6,
            } });

            for (0..state.react_emoji.len) |index| {
                const button = try application.add(row, .{ .button = .{ .text = "" } });

                application.size_minimum_set(button, .{
                    .height = theme.control_height,
                    .width = theme.control_height,
                });

                try application.properties_set(button, &role_emoji_card);
                application.stretch_set(button, 1);
                view.react_buttons[index] = button;
            }

            view.react_more = try application.add(row, .{ .button = .{
                .icon = view.icons.icon(.plus),
                .size = .small,
                .text = "",
            } });

            application.size_minimum_set(view.react_more, .{
                .height = theme.control_height,
                .width = theme.control_height,
            });
        }

        fn build_background_card(view: *View, application: *Application) !void {
            assert(state.effects.len == 4);
            assert(swatch_width_default > 0);

            const card = view.cards[@backingInt(Section.background)];

            try view.build_background_segments(application, card);

            view.bg_details = try application.add(card, .{ .box = .{
                .margins = .{ .bottom = 0, .left = 0, .right = 0, .top = bg_details_gap },
                .orientation = .vertical,
                .spacing = theme.row_gap,
            } });

            const blur = try slider_row(application, view.bg_details, &.{
                .label = "Strength",
                .maximum = state.percent_maximum,
                .minimum = 0,
                .step = state.percent_step,
            });

            view.bg_blur_row = blur[0];
            view.bg_blur_slider = blur[1];
            view.bg_blur_value = blur[2];

            const image = try action_row(application, view.bg_details, &.{
                .button_text = "Choose",
                .caption = "Image",
            });

            view.bg_image_row = image[0];
            view.bg_image_button = image[1];

            view.bg_color_row = try application.add(view.bg_details, .{ .box = .{
                .orientation = .horizontal,
                .spacing = theme.row_gap,
            } });

            const color_label = try application.add(view.bg_color_row, .{ .label = .{
                .text = "Color",
            } });

            application.size_minimum_set(color_label, .{ .height = 0, .width = color_label_width });

            view.bg_swatches = try application.add(view.bg_color_row, .{ .drawing_area = .{
                .size = .{ .height = theme.row_height, .width = swatch_width_default },
                .tracking = .always,
            } });

            application.stretch_set(view.bg_swatches, 1);

            const subject = try toggle_row(application, view.bg_details, "Only me");
            const depth = try toggle_row(application, view.bg_details, "Depth");

            view.bg_subject_row = subject[0];
            view.bg_subject_toggle = subject[1];
            view.bg_depth_row = depth[0];
            view.bg_depth_toggle = depth[1];
        }

        fn build_background_segments(
            view: *View,
            application: *Application,
            card: Widget,
        ) !void {
            assert(application.tree.is_live(card));
            assert(state.effects.len == 4);

            const track = try application.add(card, .{ .box = .{
                .margins = ghost.Margins.uniform(3),
                .orientation = .horizontal,
                .spacing = 2,
            } });

            try application.properties_set(track, &role_segment_track);

            for (state.effects, 0..) |name, index| {
                const button = try application.add(track, .{ .button = .{
                    .size = .small,
                    .text = name,
                } });

                try application.properties_set(
                    button,
                    if (index == 0) &role_segment_selected else &role_segment,
                );

                application.stretch_set(button, 1);
                view.bg_segments[index] = button;
            }
        }

        fn build_face_card(view: *View, application: *Application) !void {
            assert(state.avatars.len == 4);
            assert(state.percent_maximum == 100);

            const card = view.cards[@backingInt(Section.face)];
            const auto_frame = try toggle_row(application, card, "Auto frame");

            view.face_auto_frame_row = auto_frame[0];
            view.face_auto_frame = auto_frame[1];

            view.face_avatar_row = try labelled_row(application, card, "Avatar");

            view.face_avatar_combo = try application.add(view.face_avatar_row, .{ .combo_box = .{
                .items = &state.avatars,
                .selected = 0,
            } });

            application.stretch_set(view.face_avatar_combo, 1);

            const smoothing = try slider_row(application, card, &.{
                .label = "Skin smoothing",
                .maximum = state.percent_maximum,
                .minimum = 0,
                .step = state.percent_step,
            });

            view.face_smoothing_row = smoothing[0];
            view.face_smoothing_slider = smoothing[1];
            view.face_smoothing_value = smoothing[2];

            try view.build_face_actions(application, card);
        }

        fn build_face_actions(view: *View, application: *Application, card: Widget) !void {
            assert(application.tree.is_live(card));
            assert(state.action_button_width > 0);

            const image = try action_row(application, card, &.{
                .button_text = "Choose",
                .caption = "Image",
            });

            const photo = try action_row(application, card, &.{
                .button_text = "Choose",
                .caption = "Photo",
            });

            const style = try action_row(application, card, &.{
                .button_text = "Adjust",
                .caption = "Style",
            });

            view.face_image_row = image[0];
            view.face_image_button = image[1];
            view.face_photo_row = photo[0];
            view.face_photo_button = photo[1];
            view.face_style_row = style[0];
            view.face_style_button = style[1];

            view.face_reactions_row = try labelled_row(application, card, "Reactions");
            _ = try application.add(view.face_reactions_row, .{ .spacer = .{ .stretch = 1 } });

            view.face_reactions_adjust = try application.add(view.face_reactions_row, .{
                .button = .{ .text = "Adjust", .variant = .text },
            });

            view.face_reactions_toggle = try application.add(view.face_reactions_row, .{
                .toggle_switch = .{ .state = .unchecked },
            });
        }

        fn build_microphone_card(view: *View, application: *Application) !void {
            assert(theme.meter_segments == 24);
            assert(state.percent_maximum == 100);

            const card = view.cards[@backingInt(Section.microphone)];
            const noise = try toggle_row(application, card, "Noise removal");

            view.mic_noise = noise[1];

            const strength = try slider_row(application, card, &.{
                .label = "Strength",
                .maximum = state.percent_maximum,
                .minimum = 0,
                .step = state.percent_step,
            });

            view.mic_strength_slider = strength[1];
            view.mic_strength_value = strength[2];

            const echo = try toggle_row(application, card, "Echo cancellation");
            const isolation = try toggle_row(application, card, "Voice isolation");

            view.mic_echo_row = echo[0];
            view.mic_echo = echo[1];
            view.mic_isolation_row = isolation[0];
            view.mic_isolation = isolation[1];

            const level_row = try labelled_row(application, card, "Level");

            view.mic_level = try application.add(level_row, .{ .level_meter = .{
                .critical_threshold = 220,
                .maximum = 255,
                .minimum = 0,
                .segments = theme.meter_segments,
                .value = 0,
                .warning_threshold = 175,
            } });

            application.stretch_set(view.mic_level, 1);
            application.size_minimum_set(view.mic_level, .{ .height = 14, .width = 60 });

            const monitor = try toggle_row(application, card, "Monitor");

            view.mic_monitor = monitor[1];
        }

        fn build_voice_card(view: *View, application: *Application) !void {
            assert(state.voices.len > 0);
            assert(state.presets.len > 0);

            const card = view.cards[@backingInt(Section.voice)];
            const effect_row = try labelled_row(application, card, "Effect");

            view.voice_effect_combo = try application.add(effect_row, .{ .combo_box = .{
                .items = &state.voices,
                .search = .{},
                .selected = 0,
            } });

            application.stretch_set(view.voice_effect_combo, 1);

            try view.build_voice_clip_row(application, card);

            const pitch_range = audio.Voice.range_of(.pitch);

            const pitch = try slider_row(application, card, &.{
                .label = "Pitch",
                .maximum = pitch_range.maximum,
                .minimum = pitch_range.minimum,
                .step = 1,
            });

            view.voice_pitch_row = pitch[0];
            view.voice_pitch_slider = pitch[1];
            view.voice_pitch_value = pitch[2];

            const preset_row = try labelled_row(application, card, "Preset");

            view.voice_preset_combo = try application.add(preset_row, .{ .combo_box = .{
                .items = &state.presets,
                .search = .{},
                .selected = 0,
            } });

            application.stretch_set(view.voice_preset_combo, 1);
        }

        fn build_voice_clip_row(view: *View, application: *Application, card: Widget) !void {
            assert(application.tree.is_live(card));
            assert(state.clip_rows_max > 0);

            view.voice_clip_row = try labelled_row(application, card, "Voice clip");

            view.voice_clip_combo = try application.add(view.voice_clip_row, .{ .combo_box = .{
                .items = &state.no_entries,
                .search = .{},
                .selected = 0,
                .visible_items_max = state.clip_rows_max,
            } });

            application.stretch_set(view.voice_clip_combo, 1);

            application.size_minimum_set(view.voice_clip_combo, .{
                .height = 0,
                .width = combo_width_min,
            });

            view.voice_clip_choose = try application.add(view.voice_clip_row, .{ .button = .{
                .icon = view.icons.icon(.folder),
                .size = .small,
                .text = "",
            } });

            application.size_minimum_set(view.voice_clip_choose, .{
                .height = theme.control_height,
                .width = theme.control_height,
            });
        }

        fn build_speaker_card(view: *View, application: *Application) !void {
            assert(view.cards.len == state.sections.len);
            assert(theme.row_gap > 0);

            const card = view.cards[@backingInt(Section.speaker)];
            const noise = try toggle_row(application, card, "Noise removal");

            view.speaker_noise = noise[1];
        }

        fn build_stage(view: *View, application: *Application, body: Widget) !void {
            assert(application.tree.is_live(body));
            assert(look_tiles_max >= look_tiles_visible_min);

            const stage = try application.add(body, .{ .box = .{
                .orientation = .vertical,
                .spacing = stage_gap,
            } });

            application.stretch_set(stage, 1);

            view.stage_area = try application.add(stage, .{ .drawing_area = .{
                .size = .{ .height = 240, .width = 320 },
            } });

            application.stretch_set(view.stage_area, 1);

            try view.build_toast(application, stage);
            try view.build_look_strip(application, stage);
        }

        fn build_toast(view: *View, application: *Application, stage: Widget) !void {
            assert(application.tree.is_live(stage));
            assert(theme.toast_padding > 0);

            view.toast_box = try application.add(stage, .{ .card = .{
                .margins = ghost.Margins.uniform(theme.toast_padding),
                .orientation = .horizontal,
                .spacing = 10,
                .variant = .outlined,
            } });

            application.visibility_set(view.toast_box, .hidden);

            view.toast_dot = try application.add(view.toast_box, .{ .drawing_area = .{
                .size = .{ .height = 24, .width = 10 },
            } });

            view.toast_label = try application.add(view.toast_box, .{ .label = .{
                .text = "",
                .wrap = .word,
            } });

            application.stretch_set(view.toast_label, 1);

            view.toast_close = try application.add(view.toast_box, .{ .button = .{
                .icon = view.icons.icon(.close),
                .size = .small,
                .text = "",
                .variant = .text,
            } });

            application.size_minimum_set(view.toast_close, .{ .height = 24, .width = 24 });
        }

        fn build_look_strip(view: *View, application: *Application, stage: Widget) !void {
            assert(application.tree.is_live(stage));
            assert(look_tiles_max <= Grade.look_count);

            view.look_strip = try application.add(stage, .{ .box = .{
                .orientation = .horizontal,
                .spacing = theme.tile_gap,
            } });

            _ = try application.add(view.look_strip, .{ .spacer = .{ .stretch = 1 } });

            view.look_previous = try application.add(view.look_strip, .{ .button = .{
                .icon = view.icons.icon(.chevron_left),
                .size = .small,
                .text = "",
                .variant = .text,
            } });

            application.size_minimum_set(view.look_previous, .{
                .height = look_tile_height,
                .width = theme.tile_arrow_width,
            });

            for (0..look_tiles_max) |index| {
                const tile = try application.add(view.look_strip, .{ .drawing_area = .{
                    .size = .{ .height = look_tile_height, .width = look_tile_width },
                } });

                view.look_tiles[index] = tile;
            }

            view.look_next = try application.add(view.look_strip, .{ .button = .{
                .icon = view.icons.icon(.chevron_right),
                .size = .small,
                .text = "",
                .variant = .text,
            } });

            application.size_minimum_set(view.look_next, .{
                .height = look_tile_height,
                .width = theme.tile_arrow_width,
            });

            _ = try application.add(view.look_strip, .{ .spacer = .{ .stretch = 1 } });
        }

        pub fn accent_changed(view: *const View, application: *const Application) bool {
            assert(application.tree.is_live(view.window));
            assert(application.theme.palette.highlight.is_opaque());

            const accent: ?Color = application.theme.palette.highlight;
            return !std.meta.eql(view.accent, accent);
        }

        pub fn synchronize(view: *View, application: *Application, model: *const Model) !void {
            assert(model.snapshot.camera_count <= snapshot_module.cameras_max);
            assert(model.labels.camera_count == model.snapshot.camera_count);

            view.accent = application.theme.palette.highlight;

            try view.synchronize_header(application, model);
            try view.synchronize_cards(application, model);
            try view.synchronize_camera(application, model);
            view.synchronize_react(application, model);
            try view.synchronize_background(application, model);
            try view.synchronize_face(application, model);
            try view.synchronize_microphone(application, model);
            try view.synchronize_voice(application, model);
            try view.synchronize_tune(application, model);
            view.synchronize_speaker(application, model);
            try view.paint_stage(application, model);
            try view.synchronize_toast(application, model);
            try view.synchronize_looks(application, model);
            try view.modals.synchronize(application, model, view.scheme);
        }

        fn synchronize_header(view: *View, application: *Application, model: *const Model) !void {
            assert(model.labels.profile_count <= settings_module.profiles_max);
            assert(state.no_entries.len == 1);

            const count = model.labels.profile_count;
            const entries = if (count == 0)
                state.no_entries[0..]
            else
                model.labels.profiles[0..count];

            const selected = if (count == 0) 0 else model.profile_index;

            try combo_synchronize(
                application,
                view.profile_combo,
                &view.profile_digest,
                entries,
                selected,
            );

            application.availability_set(
                view.profile_save,
                if (count < settings_module.profiles_max) .enabled else .disabled,
            );

            application.availability_set(
                view.profile_delete,
                if (count > 0) .enabled else .disabled,
            );
        }

        fn synchronize_cards(view: *View, application: *Application, model: *const Model) !void {
            assert(view.cards.len == state.sections.len);
            assert(model.snapshot.model_progress <= 1000);

            for (state.sections) |section| {
                const card = view.cards[@backingInt(section)];
                const visible = section_ready(model, section);

                application.visibility_set(card, if (visible) .visible else .hidden);

                const wanted: ghost.Expansion = if (model.collapsed.contains(section))
                    .collapsed
                else
                    .expanded;

                if (application.expansion_of(card, 0) != wanted) {
                    application.expansion_set(card, 0, wanted);
                }
            }

            application.card_status_set(
                view.cards[@backingInt(Section.tune)],
                if (model.snapshot.tune.active) .success else null,
            );

            application.card_status_set(
                view.cards[@backingInt(Section.voice)],
                voice_status(model),
            );
        }

        fn synchronize_camera(view: *View, application: *Application, model: *const Model) !void {
            assert(model.labels.camera_count <= snapshot_module.cameras_max);
            assert(model.labels.resolution_count <= snapshot_module.resolutions_max);

            const snapshot = &model.snapshot;
            const camera_count = model.labels.camera_count;
            const cameras = if (camera_count == 0)
                state.no_entries[0..]
            else
                model.labels.cameras[0..camera_count];

            const camera_selected = @min(
                snapshot.camera_index,
                @as(u32, @intCast(cameras.len - 1)),
            );

            try combo_synchronize(
                application,
                view.camera_combo,
                &view.camera_digest,
                cameras,
                camera_selected,
            );

            const resolution_count = model.labels.resolution_count;
            const resolutions = if (resolution_count == 0)
                state.no_entries[0..]
            else
                model.labels.resolutions[0..resolution_count];

            try combo_synchronize(
                application,
                view.resolution_combo,
                &view.resolution_digest,
                resolutions,
                resolution_index(snapshot),
            );

            application.check_state_set(
                view.mirror_toggle,
                if (snapshot.settings.mirror) .checked else .unchecked,
            );

            application.check_state_set(
                view.letterbox_toggle,
                if (snapshot.settings.letterbox) .checked else .unchecked,
            );

            const wanted = if (model.preview_hidden) "Show" else "Hide";

            if (!std.mem.eql(u8, application.text_of(view.preview_button), wanted)) {
                try application.text_set(view.preview_button, wanted);
            }
        }

        fn synchronize_react(
            view: *const View,
            application: *Application,
            model: *const Model,
        ) void {
            assert(view.react_buttons.len == state.react_emoji.len);
            assert(state.react_emoji.len == 8);

            const availability: ghost.Availability = if (model.snapshot.status == .live)
                .enabled
            else
                .disabled;

            for (view.react_buttons) |button| {
                application.availability_set(button, availability);
            }
        }

        fn synchronize_background(
            view: *View,
            application: *Application,
            model: *const Model,
        ) !void {
            assert(model.snapshot.settings.blur_strength >= 0);
            assert(model.snapshot.settings.blur_strength <= 1);

            const settings = &model.snapshot.settings;
            const selected = effect_index(settings.background);

            for (view.bg_segments, 0..) |button, index| {
                try application.properties_set(
                    button,
                    if (index == selected) &role_segment_selected else &role_segment,
                );
            }

            application.visibility_set(
                view.bg_details,
                if (settings.background == .none) .hidden else .visible,
            );

            application.visibility_set(
                view.bg_blur_row,
                if (settings.background == .blur) .visible else .hidden,
            );

            application.visibility_set(
                view.bg_image_row,
                if (settings.background == .image) .visible else .hidden,
            );

            application.visibility_set(
                view.bg_color_row,
                if (settings.background == .color) .visible else .hidden,
            );

            if (settings.background == .blur) {
                try percent_slider_synchronize(application, &.{
                    .buffer = &view.bg_blur_buffer,
                    .slider = view.bg_blur_slider,
                    .strength = settings.blur_strength,
                    .value_label = view.bg_blur_value,
                    .zero_text = null,
                });
            }

            try view.synchronize_background_detail(application, model);
        }

        fn synchronize_background_detail(
            view: *View,
            application: *Application,
            model: *const Model,
        ) !void {
            assert(model.snapshot.model_progress <= 1000);
            assert(model.snapshot.palettes.get(.background).valid());

            const settings = &model.snapshot.settings;

            if (settings.background == .color) {
                try view.paint_bg_swatches(application, model);
            }

            const show_subject = subject_shown(model);
            const show_depth = depth_shown(model);

            application.visibility_set(
                view.bg_subject_row,
                if (show_subject) .visible else .hidden,
            );

            application.visibility_set(view.bg_depth_row, if (show_depth) .visible else .hidden);

            application.check_state_set(
                view.bg_subject_toggle,
                if (settings.subject_only) .checked else .unchecked,
            );

            application.check_state_set(
                view.bg_depth_toggle,
                if (settings.depth) .checked else .unchecked,
            );
        }

        fn synchronize_face(view: *View, application: *Application, model: *const Model) !void {
            assert(model.snapshot.model_progress <= 1000);
            assert(state.avatars.len == 4);

            const settings = &model.snapshot.settings;
            const avatar = avatar_shown(model);
            const bg_ready = model.snapshot.models.get(.background).ready();

            application.visibility_set(
                view.face_auto_frame_row,
                if (avatar == .portrait) .hidden else .visible,
            );

            application.check_state_set(
                view.face_auto_frame,
                if (settings.face.get(.auto_frame)) .checked else .unchecked,
            );

            application.visibility_set(view.face_avatar_row, if (bg_ready) .visible else .hidden);

            const avatar_count = if (portrait_offered(model))
                state.avatars.len
            else
                state.avatars.len - 1;

            try combo_synchronize(
                application,
                view.face_avatar_combo,
                &view.face_avatar_digest,
                state.avatars[0..avatar_count],
                @backingInt(avatar),
            );

            try view.synchronize_face_local(application, model, avatar);
        }

        fn synchronize_face_local(
            view: *View,
            application: *Application,
            model: *const Model,
            avatar: Face.Avatar.Kind,
        ) !void {
            assert(@backingInt(avatar) < state.avatars.len);
            assert(model.snapshot.settings.skin_smoothing_strength <= 1);

            const settings = &model.snapshot.settings;
            const local = avatar == .none;

            application.visibility_set(view.face_smoothing_row, if (local) .visible else .hidden);

            try percent_slider_synchronize(application, &.{
                .buffer = &view.face_smoothing_buffer,
                .slider = view.face_smoothing_slider,
                .strength = settings.skin_smoothing_strength,
                .value_label = view.face_smoothing_value,
                .zero_text = "Off",
            });

            application.visibility_set(
                view.face_image_row,
                if (avatar == .image) .visible else .hidden,
            );

            application.visibility_set(
                view.face_photo_row,
                if (avatar == .portrait) .visible else .hidden,
            );

            application.visibility_set(
                view.face_style_row,
                switch (avatar) {
                    .character, .none => .visible,
                    .image, .portrait => .hidden,
                },
            );

            const gestures_ready = model.snapshot.models.get(.gestures).ready();

            application.visibility_set(
                view.face_reactions_row,
                if (gestures_ready) .visible else .hidden,
            );

            application.check_state_set(
                view.face_reactions_toggle,
                if (settings.reactions.enabled) .checked else .unchecked,
            );
        }

        fn synchronize_microphone(
            view: *View,
            application: *Application,
            model: *const Model,
        ) !void {
            assert(model.snapshot.level <= 255);
            assert(model.snapshot.settings.noise_removal_strength <= 1);

            const settings = &model.snapshot.settings;
            const models = &model.snapshot.models;

            application.check_state_set(
                view.mic_noise,
                if (settings.noise_removal) .checked else .unchecked,
            );

            application.availability_set(
                view.mic_strength_slider,
                if (settings.noise_removal) .enabled else .disabled,
            );

            try percent_slider_synchronize(application, &.{
                .buffer = &view.mic_strength_buffer,
                .slider = view.mic_strength_slider,
                .strength = settings.noise_removal_strength,
                .value_label = view.mic_strength_value,
                .zero_text = null,
            });

            application.visibility_set(
                view.mic_echo_row,
                if (models.get(.echo_cancellation).ready()) .visible else .hidden,
            );

            application.check_state_set(
                view.mic_echo,
                if (settings.echo_cancellation) .checked else .unchecked,
            );

            application.visibility_set(
                view.mic_isolation_row,
                if (models.get(.voice_isolation).ready()) .visible else .hidden,
            );

            application.check_state_set(
                view.mic_isolation,
                if (settings.voice_isolation) .checked else .unchecked,
            );

            application.value_set(view.mic_level, model.snapshot.level);

            application.check_state_set(
                view.mic_monitor,
                if (model.snapshot.monitor) .checked else .unchecked,
            );
        }

        fn synchronize_voice(view: *View, application: *Application, model: *const Model) !void {
            assert(model.snapshot.settings.voice.valid());
            assert(model.snapshot.settings.strip.valid());

            const settings = &model.snapshot.settings;
            const offered = voices_offered(model);

            try combo_synchronize(
                application,
                view.voice_effect_combo,
                &view.voice_effect_digest,
                state.voices[0..offered],
                voice_index(model),
            );

            const disguise = conversion_shown(model);

            application.visibility_set(view.voice_clip_row, if (disguise) .visible else .hidden);
            application.visibility_set(view.voice_pitch_row, if (disguise) .hidden else .visible);

            if (disguise) {
                try view.synchronize_voice_clips(application, model);
            } else {
                const pitch = settings.voice.get(.pitch);
                const text = state.voice_text(&view.voice_pitch_buffer, .pitch, pitch);

                application.value_set(view.voice_pitch_slider, pitch);
                try application.text_set(view.voice_pitch_value, text);
            }

            const preset = preset_index(settings.strip);

            if (application.selection_of(view.voice_preset_combo) != preset) {
                application.selection_set(view.voice_preset_combo, preset);
            }
        }

        fn synchronize_voice_clips(
            view: *View,
            application: *Application,
            model: *const Model,
        ) !void {
            assert(model.labels.clip_count == model.snapshot.clips.count);
            assert(model.labels.clip_entry_count <= state.clip_entries_max);

            const labels = &model.labels;
            const clips = &model.snapshot.clips;

            if (labels.clip_count == 0) {
                try combo_synchronize(
                    application,
                    view.voice_clip_combo,
                    &view.voice_clip_digest,
                    &state.no_entries,
                    0,
                );

                return;
            }

            const entries = labels.clip_entries[0..labels.clip_entry_count];
            const details = labels.clip_details[0..labels.clip_entry_count];
            const selected = labels.clip_entry_of[clips.selected orelse 0];
            const digest = clip_digest(entries, details);

            if (view.voice_clip_digest != digest) {
                try application.items_set(view.voice_clip_combo, entries);
                try application.combo_details_set(view.voice_clip_combo, details);
                view.voice_clip_digest = digest;
            }

            if (application.selection_of(view.voice_clip_combo) != selected) {
                application.selection_set(view.voice_clip_combo, selected);
            }
        }

        fn synchronize_tune(view: *View, application: *Application, model: *const Model) !void {
            assert(model.snapshot.settings.tune.valid());
            assert(model.labels.tune_key_count > 0);

            const tune_view = tune_view_of(model);

            try view.tune.synchronize(application, &tune_view);
        }

        fn synchronize_speaker(
            view: *const View,
            application: *Application,
            model: *const Model,
        ) void {
            assert(application.tree.is_live(view.speaker_noise));
            assert(model.snapshot.model_progress <= 1000);

            application.check_state_set(
                view.speaker_noise,
                if (model.snapshot.settings.speaker_noise_removal) .checked else .unchecked,
            );
        }

        fn synchronize_toast(view: *View, application: *Application, model: *const Model) !void {
            assert(model.snapshot.message.text.count() <= snapshot_module.text_bytes_max);
            assert(application.tree.is_live(view.toast_box));

            const message = &model.snapshot.message;

            if (message.generation == 0) {
                application.visibility_set(view.toast_box, .hidden);

                return;
            }

            application.visibility_set(view.toast_box, .visible);

            const colors = theme.colors_of(view.scheme);

            const dot_color = switch (message.kind) {
                .failure => colors.palette_failure.text,
                .information => application.theme.palette.highlight,
            };

            if (!std.meta.eql(view.toast_dot_color, @as(?ghost.Color, dot_color))) {
                view.toast_dot_color = dot_color;

                view.toast_dot_commands = .{
                    .{ .render_hints = .{ .antialiasing = true } },
                    .{ .ellipse = .{
                        .box = .{ .column = 1, .height = 8, .row = 8, .width = 8 },
                        .fill = .{ .color = dot_color },
                    } },
                };

                try application.commands_set(view.toast_dot, &view.toast_dot_commands);
            }

            const text = message.text.slice();

            if (!std.mem.eql(u8, application.text_of(view.toast_label), text)) {
                try application.text_set(view.toast_label, text);
            }
        }

        fn synchronize_looks(view: *View, application: *Application, model: *const Model) !void {
            assert(view.stage_size.width > 0);
            assert(@backingInt(model.snapshot.settings.look) < state.looks.len);

            const visible = look_visible_count(view.stage_size);

            view.look_visible = visible;

            if (visible < look_tiles_visible_min) {
                application.visibility_set(view.look_strip, .hidden);

                return;
            }

            application.visibility_set(view.look_strip, .visible);

            const offset_max: u32 = @intCast(state.looks.len - visible);
            const offset = @min(model.look_offset, offset_max);
            const selected: u32 = @backingInt(model.snapshot.settings.look);

            const current: LookState = .{
                .accent = application.theme.palette.highlight,
                .offset = offset,
                .scheme = view.scheme,
                .selected = selected,
                .visible = visible,
            };

            if (std.meta.eql(view.look_state, @as(?LookState, current))) return;

            view.look_state = current;

            application.availability_set(
                view.look_previous,
                if (offset > 0) .enabled else .disabled,
            );

            application.availability_set(
                view.look_next,
                if (offset < offset_max) .enabled else .disabled,
            );

            for (view.look_tiles, 0..) |tile, slot| {
                if (slot >= visible) {
                    application.visibility_set(tile, .hidden);

                    continue;
                }

                application.visibility_set(tile, .visible);

                const look_index: u32 = offset + @as(u32, @intCast(slot));

                const commands = paint_look_tile(
                    &view.look_tile_commands[slot],
                    &.{
                        .accent = application.theme.palette.highlight,
                        .image = view.look_images[look_index],
                        .name = state.looks[look_index],
                        .scheme = view.scheme,
                        .selected = look_index == selected,
                    },
                );

                try application.commands_set(tile, commands);
            }
        }

        fn stage_state_of(view: *const View, model: *const Model) StageState {
            assert(view.stage_size.width > 0);
            assert(view.stage_size.height > 0);

            const status = model.snapshot.status;
            const overlay = status == .live and model.snapshot.performance_overlay;

            return .{
                .performance = if (overlay) model.snapshot.performance else .none,
                .performance_overlay = overlay,
                .picture_present = view.picture != null,
                .picture_revision = view.picture_revision,
                .preview_hidden = model.preview_hidden,
                .scheme = view.scheme,
                .size = view.stage_size,
                .status = status,
            };
        }

        fn paint_stage(view: *View, application: *Application, model: *const Model) !void {
            assert(view.stage_size.width > 0);
            assert(view.stage_size.height > 0);

            const current = view.stage_state_of(model);

            if (std.meta.eql(view.stage_state, @as(?StageState, current))) return;

            view.stage_state = current;

            const status = model.snapshot.status;
            const colors = theme.colors_of(view.scheme);
            const width: f32 = @floatFromInt(view.stage_size.width);
            const height: f32 = @floatFromInt(view.stage_size.height);
            const radius: f32 = @floatFromInt(theme.stage_radius);
            const stage_box: Box = .{ .column = 0, .height = height, .row = 0, .width = width };
            var count: u32 = 0;

            view.stage_commands[count] = .{ .render_hints = .{
                .antialiasing = true,
                .smooth_pixmap_transform = true,
            } };

            count += 1;

            view.stage_commands[count] = .{ .rounded_rectangle = .{
                .box = stage_box,
                .fill = .{ .color = colors.stage },
                .radius = radius,
            } };

            count += 1;

            const blank = model.preview_hidden or status == .shutter_closed;
            const shown = if (blank) null else view.picture;

            if (shown) |image| {
                count = paint_picture(&view.stage_commands, count, stage_box, image, radius);
            } else {
                count = paint_empty_stage(
                    &view.stage_commands,
                    &view.stage_lens,
                    count,
                    stage_box,
                    model,
                    colors,
                );
            }

            if (status == .live) {
                if (model.snapshot.performance_overlay) {
                    const area = if (shown) |image| picture_box(stage_box, image) else stage_box;
                    const usage = model.snapshot.performance;

                    count = view.paint_performance(count, area, usage, colors);
                }
            }

            assert(count <= stage_commands_max);

            try application.commands_set(view.stage_area, view.stage_commands[0..count]);
        }

        fn paint_performance(
            view: *View,
            start: u32,
            area: Box,
            usage: snapshot_module.Performance,
            colors: *const theme.Colors,
        ) u32 {
            assert(start + 5 <= stage_commands_max);
            assert(area.width > 0);
            assert(area.height > 0);
            assert(usage.cpu_permille <= 1000);

            const lines = performance_lines(&view.perf_buffers, usage);
            const line_count: u32 = if (usage.gpu_used) 3 else 2;
            const box = readout_box(area, line_count) orelse return start;
            const fill = colors.overlay.faded(readout_opacity);
            const border = colors.border.faded(readout_opacity);
            var count = start;

            view.stage_commands[count] = .{ .rounded_rectangle = .{
                .box = box,
                .fill = .{ .color = fill },
                .pen = .{ .brush = .{ .color = border }, .width = 1 },
                .radius = readout_radius,
            } };

            count += 1;

            for (lines[0..line_count], 0..) |line, index| {
                const offset = @as(f32, @floatFromInt(index)) * readout_line_height;
                const row_top = box.row + readout_padding + offset;

                view.stage_commands[count] = .{ .text_aligned = .{
                    .box = .{
                        .column = box.column + readout_padding,
                        .height = readout_line_height,
                        .row = row_top,
                        .width = box.width - readout_padding * 2,
                    },
                    .brush = .{ .color = colors.text_strong },
                    .content = line,
                    .horizontal = .start,
                    .size = 12,
                    .vertical = .center,
                } };

                count += 1;
            }

            assert(count <= stage_commands_max);

            return count;
        }

        pub fn handle(
            view: *View,
            application: *Application,
            event: ghost.Event,
            model: *Model,
        ) ?Action {
            assert(application.tree.is_live(view.window));
            assert(@sizeOf(@TypeOf(event)) > 0);

            if (event == .drawing_area_resized) {
                if (view.handle_resize(application, event.drawing_area_resized, model)) return null;
            }

            if (view.modals.handle(application, event, model)) |action| return action;
            if (view.tune.handle(event)) |pick| return action_of_pick(pick);

            return switch (event) {
                .clicked => |widget| view.handle_click(application, widget, model),
                .toggled => |toggle| view.handle_toggle(toggle),
                .value_changed => |change| view.handle_slider(change),
                .selection_changed => |selection| view.handle_selection(selection, model),
                .expansion_changed => |change| view.handle_expansion(change),
                .drawing_area_pointer => |pointer| view.handle_pointer(application, pointer, model),
                else => null,
            };
        }

        fn handle_resize(
            view: *View,
            application: *Application,
            resized: ghost.Event.DrawingAreaResize,
            model: *const Model,
        ) bool {
            assert(application.tree.is_live(view.window));
            assert(application.tree.is_live(resized.widget));

            if (resized.widget == view.stage_area) {
                const scale = application.windows[0].scale;
                const logical_width = @max(scale.apply_inverse(resized.size.width), 1);
                const logical_height = @max(scale.apply_inverse(resized.size.height), 1);

                view.stage_size = .{ .height = logical_height, .width = logical_width };

                view.paint_stage(application, model) catch |err| {
                    std.log.scoped(.screen).debug("stage paint failed: {t}", .{err});
                };

                view.synchronize_looks(application, model) catch |err| {
                    std.log.scoped(.screen).debug("look strip sync failed: {t}", .{err});
                };

                return true;
            }

            const swatches = view.modals.swatches_resized(
                application,
                resized,
                model,
                view.scheme,
            ) catch |err| fail: {
                std.log.scoped(.screen).debug("swatch strip paint failed: {t}", .{err});

                break :fail true;
            };

            if (swatches) return true;

            if (resized.widget == view.bg_swatches) {
                const scale = application.windows[0].scale;

                view.bg_swatch_width_px = @max(scale.apply_inverse(resized.size.width), 1);

                if (model.snapshot.settings.background == .color) {
                    view.paint_bg_swatches(application, model) catch |err| {
                        std.log.scoped(.screen).debug("swatch paint failed: {t}", .{err});
                    };
                }

                return true;
            }

            return false;
        }

        fn handle_click(
            view: *View,
            application: *Application,
            widget: Widget,
            model: *Model,
        ) ?Action {
            assert(view.react_buttons.len == state.react_emoji.len);
            assert(view.bg_segments.len == state.effects.len);

            if (widget == view.profile_save) return .{ .modal = .profile_save };
            if (widget == view.profile_delete) return .{ .modal = .profile_delete };
            if (widget == view.settings_button) return .{ .modal = .settings };
            if (widget == view.theme_button) return theme_toggle_action(view.scheme);
            if (widget == view.preview_button) return .{ .preview_hidden = !model.preview_hidden };
            if (widget == view.react_more) return .{ .modal = .react };
            if (widget == view.bg_image_button) return .{ .file_choose = .background };
            if (widget == view.face_image_button) return .{ .file_choose = .avatar };
            if (widget == view.face_photo_button) return .{ .file_choose = .photo };
            if (widget == view.face_style_button) return .{ .modal = .style };
            if (widget == view.face_reactions_adjust) return .{ .modal = .reactions };
            if (widget == view.voice_clip_choose) return .{ .file_choose = .voice_clip };

            if (widget == view.toast_close) {
                if (model.snapshot.message.generation == 0) return null;

                return .{ .choice = .{ .dismiss = model.snapshot.message.generation } };
            }

            if (widget == view.look_previous) {
                if (view.look_visible == 0) return null;

                model.look_offset -|= view.look_visible;

                view.synchronize_looks(application, model) catch |err| {
                    std.log.scoped(.screen).debug("look strip sync failed: {t}", .{err});
                };

                return null;
            }

            if (widget == view.look_next) {
                if (view.look_visible == 0) return null;

                const offset_max: u32 = @intCast(state.looks.len - view.look_visible);

                model.look_offset = @min(model.look_offset + view.look_visible, offset_max);

                view.synchronize_looks(application, model) catch |err| {
                    std.log.scoped(.screen).debug("look strip sync failed: {t}", .{err});
                };

                return null;
            }

            for (view.react_buttons, state.react_emoji) |button, name| {
                if (widget == button) return .{ .react = name };
            }

            for (view.bg_segments, state.effect_backgrounds) |button, bg| {
                if (widget == button) return .{ .choice = .{ .background = @backingInt(bg) } };
            }

            return null;
        }

        fn handle_toggle(view: *const View, toggle: ghost.Event.Toggle) ?Action {
            assert(@backingInt(toggle.state) <= 2);
            assert(view.cards.len == state.sections.len);

            const on: u8 = @intFromBool(toggle.state == .checked);

            if (toggle.widget == view.mirror_toggle) return .{ .choice = .{ .mirror = on } };
            if (toggle.widget == view.letterbox_toggle) return .{ .choice = .{ .letterbox = on } };

            if (toggle.widget == view.bg_subject_toggle) {
                return .{ .choice = .{ .subject_only = on } };
            }

            if (toggle.widget == view.bg_depth_toggle) return .{ .choice = .{ .depth = on } };

            if (toggle.widget == view.face_auto_frame) {
                return face_choice(.auto_frame, on);
            }

            if (toggle.widget == view.face_reactions_toggle) {
                return .{ .choice = .{ .reactions = on } };
            }

            if (toggle.widget == view.mic_noise) return .{ .choice = .{ .noise = on } };
            if (toggle.widget == view.mic_echo) return .{ .choice = .{ .echo_cancellation = on } };

            if (toggle.widget == view.mic_isolation) {
                return .{ .choice = .{ .voice_isolation = on } };
            }

            if (toggle.widget == view.mic_monitor) return .{ .monitor = toggle.state == .checked };
            if (toggle.widget == view.speaker_noise) return .{ .choice = .{ .speaker = on } };

            return null;
        }

        fn handle_slider(view: *const View, change: ghost.Event.Value) ?Action {
            assert(change.value >= std.math.minInt(i32));
            assert(state.percent_maximum == 100);

            if (change.widget == view.bg_blur_slider) {
                return .{ .choice = .{ .blur = snap_percent(change.value) } };
            }

            if (change.widget == view.face_smoothing_slider) {
                return .{ .choice = .{ .skin_smoothing = snap_percent(change.value) } };
            }

            if (change.widget == view.mic_strength_slider) {
                return .{ .choice = .{ .noise_strength = snap_percent(change.value) } };
            }

            if (change.widget == view.voice_pitch_slider) {
                const range = audio.Voice.range_of(.pitch);

                const clamped: i8 = @intCast(std.math.clamp(
                    change.value,
                    range.minimum,
                    range.maximum,
                ));

                return .{ .choice = .{ .voice_control = .{
                    .control = @backingInt(audio.Voice.Control.pitch),
                    .value = clamped,
                } } };
            }

            return null;
        }

        fn handle_selection(
            view: *const View,
            selection: ghost.Event.Row,
            model: *const Model,
        ) ?Action {
            assert(selection.row < 1024);
            assert(model.labels.camera_count <= snapshot_module.cameras_max);

            if (selection.widget == view.profile_combo) {
                if (model.labels.profile_count == 0) return null;

                return .{ .choice = .{ .profile_apply = selection.row } };
            }

            if (selection.widget == view.camera_combo) {
                if (model.labels.camera_count == 0) return null;

                return .{ .choice = .{ .camera = selection.row } };
            }

            if (selection.widget == view.resolution_combo) {
                if (model.labels.resolution_count == 0) return null;

                return .{ .choice = .{ .resolution = selection.row } };
            }

            if (selection.widget == view.face_avatar_combo) {
                return .{ .choice = .{ .avatar = @intCast(selection.row) } };
            }

            if (selection.widget == view.voice_effect_combo) {
                if (selection.row < state.voice_preset_order.len) {
                    const preset = state.voice_preset_order[selection.row];

                    return .{ .choice = .{ .voice_preset = @backingInt(preset) } };
                }

                if (selection.row == state.voice_disguise_index) {
                    return .{ .choice = .{ .voice_conversion = 1 } };
                }

                return null;
            }

            if (selection.widget == view.voice_clip_combo) {
                if (model.labels.clip_count == 0) return null;

                const clip_index = model.labels.clip_of_entry[selection.row];

                if (clip_index >= model.labels.clip_count) return null;

                return .{ .choice = .{ .voice_clip = .{
                    .generation = model.snapshot.clips.generation,
                    .index = clip_index,
                } } };
            }

            if (selection.widget == view.voice_preset_combo) {
                if (selection.row < state.preset_order.len) {
                    const preset = state.preset_order[selection.row];

                    return .{ .choice = .{ .preset = @backingInt(preset) } };
                }
            }

            return null;
        }

        fn handle_expansion(view: *const View, change: ghost.Event.ExpansionChange) ?Action {
            assert(view.cards.len == state.sections.len);
            assert(change.item == 0);

            for (state.sections) |section| {
                if (change.widget == view.cards[@backingInt(section)]) {
                    return .{ .collapse = section };
                }
            }

            return null;
        }

        fn handle_pointer(
            view: *const View,
            application: *Application,
            pointer: ghost.Event.DrawingAreaPointer,
            model: *const Model,
        ) ?Action {
            assert(view.look_tiles.len == look_tiles_max);
            assert(pointer.position.is_finite());

            if (pointer.widget == view.bg_swatches) {
                return state.swatch_pointer_action(model, .{
                    .pointer = pointer,
                    .target = .background,
                    .width = view.bg_swatch_width(application),
                });
            }

            if (pointer.action != .press) return null;
            if (pointer.button != .left) return null;

            if (view.look_visible >= look_tiles_visible_min) {
                const offset_max: u32 = @intCast(state.looks.len - view.look_visible);
                const offset = @min(model.look_offset, offset_max);

                for (view.look_tiles[0..view.look_visible], 0..) |tile, slot| {
                    if (pointer.widget == tile) {
                        const look_index: u8 = @intCast(offset + @as(u32, @intCast(slot)));

                        return .{ .choice = .{ .look = look_index } };
                    }
                }
            }

            return null;
        }

        fn paint_bg_swatches(
            view: *View,
            application: *Application,
            model: *const Model,
        ) !void {
            assert(application.tree.is_live(view.bg_swatches));
            assert(model.snapshot.settings.background == .color);

            const width_px = view.bg_swatch_width_logical(application);

            const current: BgSwatchState = .{
                .color = model.snapshot.settings.color,
                .hover = state.swatch_hover_of(model, .background),
                .scheme = view.scheme,
                .shown = model.snapshot.palettes.getPtrConst(.background).shown(),
                .width = width_px,
            };

            if (state.swatch_cursor_of(model, .background)) |cursor| {
                application.cursor_set(view.bg_swatches, cursor);
            } else {
                application.cursor_unset(view.bg_swatches);
            }

            if (std.meta.eql(view.bg_swatch_state, @as(?BgSwatchState, current))) return;

            view.bg_swatch_state = current;

            const commands = state.swatch_commands(
                &.{
                    .current = current.color,
                    .has_none = false,
                    .hover = current.hover,
                    .scheme = current.scheme,
                    .shown = &view.bg_swatch_state.?.shown,
                    .width = @floatFromInt(width_px),
                },
                &view.bg_swatch_commands,
            );

            try application.commands_set(view.bg_swatches, commands);
        }

        fn bg_swatch_width(view: *const View, application: *Application) f32 {
            assert(application.tree.is_live(view.bg_swatches));
            assert(swatch_width_default > 0);

            const result: f32 = @floatFromInt(view.bg_swatch_width_logical(application));

            assert(result >= @as(f32, @floatFromInt(swatch_width_default)));

            return result;
        }

        fn bg_swatch_width_logical(view: *const View, application: *Application) i32 {
            assert(application.tree.is_live(view.bg_swatches));
            assert(swatch_width_default > 0);

            const scale = application.windows[0].scale;
            const rect = application.rect_of(view.bg_swatches);

            if (rect.width > 0) {
                return @max(scale.apply_inverse(rect.width), swatch_width_default);
            }

            if (view.bg_swatch_width_px > 0) {
                return @max(view.bg_swatch_width_px, swatch_width_default);
            }

            const card_rect = application.rect_of(view.cards[@backingInt(Section.background)]);

            if (card_rect.width > 0) {
                const card_logical = scale.apply_inverse(card_rect.width);
                const inner = card_logical - 2 * theme.card_padding -
                    color_label_width - theme.row_gap;

                return @max(inner, swatch_width_default);
            }

            return swatch_width_default;
        }

        fn labelled_row(
            application: *Application,
            parent: Widget,
            caption: []const u8,
        ) !Widget {
            assert(application.tree.is_live(parent));
            assert(caption.len > 0);

            const row = try application.add(parent, .{ .box = .{
                .orientation = .horizontal,
                .spacing = theme.row_gap,
            } });

            const text = try application.add(row, .{ .label = .{ .text = caption } });

            application.size_minimum_set(text, .{ .height = 0, .width = theme.label_width });

            return row;
        }

        fn toggle_row(
            application: *Application,
            parent: Widget,
            caption: []const u8,
        ) ![2]Widget {
            assert(application.tree.is_live(parent));
            assert(caption.len > 0);

            const row = try labelled_row(application, parent, caption);
            _ = try application.add(row, .{ .spacer = .{ .stretch = 1 } });

            const toggle = try application.add(row, .{ .toggle_switch = .{ .state = .unchecked } });

            return .{ row, toggle };
        }

        fn action_row(
            application: *Application,
            parent: Widget,
            specification: *const ActionRowSpec,
        ) ![2]Widget {
            assert(application.tree.is_live(parent));
            assert(specification.caption.len > 0);
            assert(specification.button_text.len > 0);

            const row = try labelled_row(application, parent, specification.caption);
            _ = try application.add(row, .{ .spacer = .{ .stretch = 1 } });

            const button = try application.add(row, .{ .button = .{
                .text = specification.button_text,
            } });

            application.size_minimum_set(button, .{
                .height = theme.control_height,
                .width = state.action_button_width,
            });

            return .{ row, button };
        }

        fn slider_row(
            application: *Application,
            parent: Widget,
            request: *const SliderRequest,
        ) ![3]Widget {
            assert(application.tree.is_live(parent));
            assert(request.minimum < request.maximum);

            const row = try labelled_row(application, parent, request.label);

            const slider = try application.add(row, .{ .slider = .{
                .maximum = request.maximum,
                .minimum = request.minimum,
                .step = request.step,
                .value = request.minimum,
            } });

            application.stretch_set(slider, 1);

            const value = try application.add(row, .{ .label = .{
                .alignment = .end,
                .text = "0%",
            } });

            try application.properties_set(value, &role_muted);

            application.size_minimum_set(value, .{
                .height = 0,
                .width = theme.slider_value_width,
            });

            application.size_maximum_set(value, .{
                .height = theme.widget_extent_max,
                .width = theme.slider_value_width,
            });

            return .{ row, slider, value };
        }

        fn combo_synchronize(
            application: *Application,
            combo: Widget,
            digest_slot: *u64,
            entries: []const []const u8,
            selected: u32,
        ) !void {
            assert(application.tree.is_live(combo));
            assert(selected < entries.len);

            const digest = items_digest(entries);

            if (digest_slot.* != digest) {
                try application.items_set(combo, entries);
                digest_slot.* = digest;
            }

            if (application.selection_of(combo) != selected) {
                application.selection_set(combo, selected);
            }
        }

        fn percent_slider_synchronize(
            application: *Application,
            target: *const PercentSliderTarget,
        ) !void {
            assert(application.tree.is_live(target.slider));
            assert(application.tree.is_live(target.value_label));
            assert(target.strength >= 0);
            assert(target.strength <= 1);

            const percent: u32 = @intFromFloat(@round(target.strength * state.percent_maximum));
            const snapped = percent - percent % state.percent_step;

            application.value_set(target.slider, @intCast(snapped));

            var caption: []const u8 = undefined;

            if (percent == 0) {
                if (target.zero_text) |label| {
                    caption = label;
                } else {
                    caption = std.mem.print(target.buffer, "{d}%", .{percent}) catch |err|
                        switch (err) {
                            error.NoSpaceLeft => unreachable,
                        };
                }
            } else {
                caption = std.mem.print(target.buffer, "{d}%", .{percent}) catch |err|
                    switch (err) {
                        error.NoSpaceLeft => unreachable,
                    };
            }

            try application.text_set(target.value_label, caption);
        }
    };
}

const LookTilePaint = struct {
    accent: Color,
    image: ?*const ghost.Image,
    name: []const u8,
    scheme: ColorScheme,
    selected: bool,
};

fn emoji_pixels_fill(sprite: *const picture_module.Sprite, target: []u32) void {
    assert(sprite.valid());
    assert(target.len == sprite.alpha.len);

    for (target, sprite.alpha, 0..) |*pixel, alpha, index| {
        const rgb = sprite.colors[index * 3 ..][0..3];

        const color: Color = .{
            .alpha = alpha,
            .blue = rgb[2],
            .green = rgb[1],
            .red = rgb[0],
        };

        assert(color.is_premultiplied());

        pixel.* = @bitCast(color);
    }
}

fn paint_look_tile(
    out: *[look_tile_commands_max]Command,
    request: *const LookTilePaint,
) []const Command {
    assert(request.name.len > 0);
    assert(@backingInt(request.scheme) <= @backingInt(ColorScheme.dark));

    const colors = theme.colors_of(request.scheme);
    const inset: f32 = 3;
    const thumb_w: f32 = @as(f32, @floatFromInt(look_tile_width)) - inset * 2;
    const thumb_h: f32 = thumb_w * 9.0 / 16.0;

    const thumb_box: ghost.display_list.Box = .{
        .column = inset,
        .height = thumb_h,
        .row = inset,
        .width = thumb_w,
    };

    var count: u32 = 0;

    out[count] = .{ .render_hints = .{
        .antialiasing = true,
        .smooth_pixmap_transform = true,
    } };

    count += 1;

    if (request.image) |image| {
        out[count] = .save;
        count += 1;
        out[count] = .{ .clip_rounded_rectangle = .{ .box = thumb_box, .radius = 7 } };
        count += 1;
        out[count] = .{ .image = .{ .box = thumb_box, .image = image } };
        count += 1;
        out[count] = .restore;
        count += 1;
    } else {
        out[count] = .{ .rounded_rectangle = .{
            .box = thumb_box,
            .fill = .{ .color = colors.control },
            .radius = 7,
        } };

        count += 1;
    }

    count = paint_look_frame(out, count, thumb_box, colors, request);

    assert(count <= look_tile_commands_max);

    return out[0..count];
}

fn paint_look_frame(
    out: *[look_tile_commands_max]Command,
    start: u32,
    thumb_box: ghost.display_list.Box,
    colors: *const theme.Colors,
    request: *const LookTilePaint,
) u32 {
    assert(start + 2 <= look_tile_commands_max);
    assert(thumb_box.width > 0);
    assert(request.name.len > 0);

    var count = start;

    if (request.selected) {
        out[count] = .{ .rounded_rectangle = .{
            .box = .{
                .column = 1,
                .height = thumb_box.height + 4,
                .row = 1,
                .width = thumb_box.width + 4,
            },
            .pen = .{ .brush = .{ .color = request.accent }, .width = 2 },
            .radius = 9,
        } };

        count += 1;
    } else {
        out[count] = .{ .rounded_rectangle = .{
            .box = thumb_box,
            .pen = .{ .brush = .{ .color = colors.border }, .width = 1 },
            .radius = 7,
        } };

        count += 1;
    }

    out[count] = .{ .text_aligned = .{
        .box = .{
            .column = 0,
            .height = @floatFromInt(theme.tile_label_height),
            .row = thumb_box.height + thumb_box.row * 2,
            .width = @floatFromInt(look_tile_width),
        },
        .brush = .{ .color = if (request.selected) colors.text_strong else colors.text_muted },
        .content = request.name,
        .elide = .end,
        .horizontal = .center,
        .size = 11,
        .vertical = .center,
    } };

    count += 1;

    assert(count <= look_tile_commands_max);

    return count;
}

fn picture_box(stage_box: Box, image: *const ghost.Image) Box {
    assert(stage_box.width > 0);
    assert(stage_box.height > 0);
    assert(image.width > 0);
    assert(image.height > 0);

    const image_width: f32 = @floatFromInt(image.width);
    const image_height: f32 = @floatFromInt(image.height);
    const scale = @min(stage_box.width / image_width, stage_box.height / image_height);
    const fit_width = image_width * scale;
    const fit_height = image_height * scale;

    return .{
        .column = stage_box.column + (stage_box.width - fit_width) * 0.5,
        .height = fit_height,
        .row = stage_box.row + (stage_box.height - fit_height) * 0.5,
        .width = fit_width,
    };
}

fn readout_box(area: Box, line_count: u32) ?Box {
    assert(area.width > 0);
    assert(area.height > 0);
    assert(line_count >= 2);
    assert(line_count <= 3);

    const lines_height = @as(f32, @floatFromInt(line_count)) * readout_line_height;
    const box_height = readout_padding * 2 + lines_height;
    const margin_horizontal = @min(readout_margin, area.width * 0.25);
    const margin_vertical = @min(readout_margin, area.height * 0.25);
    const available_width = @max(area.width - margin_horizontal * 2, 0);
    const available_height = @max(area.height - margin_vertical * 2, 0);

    if (available_width <= readout_padding * 2) return null;
    if (available_height < box_height) return null;

    const result: Box = .{
        .column = area.column + margin_horizontal,
        .height = box_height,
        .row = area.row + margin_vertical,
        .width = @min(readout_width, available_width),
    };

    assert(result.column >= area.column);
    assert(result.row >= area.row);
    assert(result.column + result.width <= area.column + area.width + 0.01);
    assert(result.row + result.height <= area.row + area.height + 0.01);

    return result;
}

fn paint_picture(
    out: *[stage_commands_max]Command,
    start: u32,
    stage_box: Box,
    image: *const ghost.Image,
    radius: f32,
) u32 {
    assert(start + 4 <= stage_commands_max);
    assert(stage_box.width > 0);
    assert(radius >= 0);
    assert(image.width > 0);

    const fit_box = picture_box(stage_box, image);
    var count = start;

    out[count] = .save;
    count += 1;
    out[count] = .{ .clip_rounded_rectangle = .{ .box = stage_box, .radius = radius } };
    count += 1;
    out[count] = .{ .image = .{ .box = fit_box, .image = image } };
    count += 1;
    out[count] = .restore;
    count += 1;

    assert(count == start + 4);

    return count;
}

fn performance_lines(
    buffers: *[3][perf_bytes_max]u8,
    usage: snapshot_module.Performance,
) [3][]const u8 {
    assert(usage.cpu_permille <= 1000);
    assert(usage.gpu_permille <= 1000);

    const cpu = .{ @divFloor(usage.cpu_permille, 10), @mod(usage.cpu_permille, 10) };
    const gpu = .{ @divFloor(usage.gpu_permille, 10), @mod(usage.gpu_permille, 10) };

    const fps_text = std.mem.print(&buffers[0], "{d} fps", .{usage.fps}) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    };

    const cpu_text = std.mem.print(
        &buffers[1],
        "CPU {d}.{d}%",
        .{ cpu[0], cpu[1] },
    ) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    };

    const gpu_text = std.mem.print(
        &buffers[2],
        "GPU {d}.{d}%",
        .{ gpu[0], gpu[1] },
    ) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    };

    return .{ fps_text, cpu_text, gpu_text };
}

fn paint_empty_stage(
    out: *[stage_commands_max]Command,
    lens: *[4]ghost.Vertex,
    start: u32,
    stage_box: ghost.display_list.Box,
    model: *const Model,
    colors: *const theme.Colors,
) u32 {
    assert(start + 5 <= stage_commands_max);
    assert(stage_box.width > 0);

    const center_x = stage_box.width * 0.5;
    const center_y = stage_box.height * 0.5;
    const left = center_x - 16;
    const top = center_y - 30;
    const slashed = if (model.preview_hidden) true else model.snapshot.status != .live;

    var count = paint_empty_camera(out, lens, start, .{
        .color = colors.text_muted,
        .left = left,
        .slashed = slashed,
        .top = top,
    });

    out[count] = .{ .text_aligned = .{
        .box = .{
            .column = 16,
            .height = 22,
            .row = center_y + 6,
            .width = @max(stage_box.width - 32, 1),
        },
        .brush = .{ .color = colors.text_muted },
        .content = state.empty_state_text(model),
        .horizontal = .center,
        .size = 13,
        .vertical = .center,
    } };

    count += 1;

    assert(count <= stage_commands_max);

    return count;
}

const EmptyCameraSpec = struct {
    color: Color,
    left: f32,
    slashed: bool,
    top: f32,
};

fn paint_empty_camera(
    out: *[stage_commands_max]Command,
    lens: *[4]ghost.Vertex,
    start: u32,
    specification: EmptyCameraSpec,
) u32 {
    assert(start + 3 <= stage_commands_max);
    assert(specification.color.alpha > 0);

    const pen: ghost.display_list.Pen = .{
        .brush = .{ .color = specification.color },
        .cap = .round,
        .join = .round,
        .width = 2.0,
    };

    var count = start;

    out[count] = .{ .rounded_rectangle = .{
        .box = .{
            .column = specification.left + 2,
            .height = 18,
            .row = specification.top + 6,
            .width = 20,
        },
        .pen = pen,
        .radius = 4,
    } };

    count += 1;

    lens.* = .{
        .{ .column = specification.left + 22, .row = specification.top + 13 },
        .{ .column = specification.left + 30, .row = specification.top + 9 },
        .{ .column = specification.left + 30, .row = specification.top + 21 },
        .{ .column = specification.left + 22, .row = specification.top + 17 },
    };

    out[count] = .{ .polygon = .{ .pen = pen, .points = lens } };
    count += 1;

    if (specification.slashed) {
        out[count] = .{ .line = .{
            .from = .{ .column = specification.left + 4, .row = specification.top + 4 },
            .pen = pen,
            .to = .{ .column = specification.left + 28, .row = specification.top + 26 },
        } };

        count += 1;
    }

    assert(count <= stage_commands_max);

    return count;
}

fn look_visible_count(stage_size: Size) u32 {
    assert(stage_size.width > 0);
    assert(stage_size.height > 0);

    const gap: i32 = @intCast(theme.tile_gap);
    const arrows: i32 = 2 * (@as(i32, @intCast(theme.tile_arrow_width)) + gap);
    const room: i32 = stage_gap + look_tile_height;

    if (stage_size.height < 3 * room) return 0;

    const fitted = @max(@divFloor(stage_size.width - arrows + gap, look_tile_width + gap), 0);
    const visible: u32 = @intCast(@min(fitted, look_tiles_max));

    if (visible < look_tiles_visible_min) return 0;

    assert(visible <= look_tiles_max);

    return visible;
}

fn items_digest(entries: []const []const u8) u64 {
    assert(entries.len <= 1024);
    assert(entries.len > 0);

    var hasher = std.hash.Wyhash.init(1);

    hasher.update(std.mem.asBytes(&entries.len));

    for (entries) |entry| {
        hasher.update(std.mem.asBytes(&entry.len));
        hasher.update(entry);
    }

    const result = hasher.final() | 1;

    assert(result != 0);

    return result;
}

fn clip_digest(entries: []const []const u8, details: []const ghost.ComboItemDetail) u64 {
    assert(entries.len == details.len);
    assert(entries.len > 0);

    var hasher = std.hash.Wyhash.init(2);

    for (entries, details) |entry, detail| {
        const kind: u8 = @backingInt(detail.kind);
        const availability: u8 = @backingInt(detail.availability);

        hasher.update(&.{ kind, availability });
        hasher.update(std.mem.asBytes(&entry.len));
        hasher.update(entry);
    }

    const result = hasher.final() | 1;

    assert(result != 0);

    return result;
}

fn section_icon(section: Section) theme.IconName {
    assert(@backingInt(section) < state.sections.len);
    assert(state.sections.len == 8);

    return switch (section) {
        .background => .background,
        .camera => .camera,
        .face => .face,
        .microphone => .microphone,
        .react => .react,
        .speaker => .speaker,
        .tune => .tune,
        .voice => .voice,
    };
}

fn section_title(section: Section) []const u8 {
    assert(@backingInt(section) < state.sections.len);
    assert(state.sections.len == 8);

    return switch (section) {
        .background => "Background",
        .camera => "Camera",
        .face => "Face",
        .microphone => "Microphone",
        .react => "React",
        .speaker => "Speaker",
        .tune => "Tune",
        .voice => "Voice",
    };
}

fn section_ready(model: *const Model, section: Section) bool {
    assert(model.snapshot.model_progress <= 1000);
    assert(state.sections.len == Sections.len);

    return switch (section) {
        .background => background_offered(model),
        .face => model.snapshot.models.get(.face).ready(),
        .camera, .microphone, .react, .speaker, .tune, .voice => true,
    };
}

fn background_offered(model: *const Model) bool {
    assert(model.snapshot.model_progress <= 1000);
    assert(model.snapshot.settings.blur_strength <= 1);

    if (portrait_shown(model)) return false;

    return model.snapshot.models.get(.background).ready();
}

fn subject_shown(model: *const Model) bool {
    assert(model.snapshot.model_progress <= 1000);
    assert(model.snapshot.settings.blur_strength <= 1);

    if (model.snapshot.settings.background == .none) return false;

    return model.snapshot.models.get(.face).ready();
}

fn depth_shown(model: *const Model) bool {
    assert(model.snapshot.model_progress <= 1000);
    assert(model.snapshot.settings.blur_strength <= 1);

    if (model.snapshot.settings.background == .none) return false;
    if (!model.snapshot.gpu) return false;

    return model.snapshot.models.get(.depth).ready();
}

fn avatar_shown(model: *const Model) Face.Avatar.Kind {
    assert(model.snapshot.model_progress <= 1000);
    assert(@backingInt(model.snapshot.settings.avatar) < state.avatars.len);

    if (!model.snapshot.models.get(.background).ready()) return .none;

    const avatar = model.snapshot.settings.avatar;

    if (avatar == .portrait) {
        if (!portrait_offered(model)) return .none;
    }

    return avatar;
}

fn portrait_shown(model: *const Model) bool {
    assert(model.snapshot.model_progress <= 1000);
    assert(@backingInt(model.snapshot.avatar_photo) <= 3);

    if (avatar_shown(model) != .portrait) return false;

    return model.snapshot.avatar_photo == .loaded;
}

fn portrait_offered(model: *const Model) bool {
    assert(model.snapshot.model_progress <= 1000);
    assert(@backingInt(Face.Avatar.Kind.portrait) == state.avatars.len - 1);

    if (!model.snapshot.gpu) return false;

    return model.snapshot.models.get(.portrait).ready();
}

fn conversion_available(model: *const Model) bool {
    assert(model.snapshot.model_progress <= 1000);
    assert(model_module.Model.voice_conversion.needs_gpu());

    if (!model.snapshot.gpu) return false;

    return model.snapshot.models.get(.voice_conversion).ready();
}

fn conversion_shown(model: *const Model) bool {
    assert(model.snapshot.model_progress <= 1000);
    assert(model.snapshot.settings.voice.valid());

    if (!model.snapshot.settings.voice_conversion) return false;

    return conversion_available(model);
}

fn voices_offered(model: *const Model) u32 {
    assert(state.voices.len == state.voice_disguise_index + 1);
    assert(std.mem.eql(u8, state.voices[state.voice_disguise_index], "Disguise"));

    const result: u32 = if (conversion_available(model)) state.voices.len else state.voices.len - 1;

    assert(result <= state.voices.len);

    return result;
}

fn voice_status(model: *const Model) ?ghost.Tone {
    assert(model.snapshot.model_progress <= 1000);
    assert(model.snapshot.settings.blur_strength <= 1);

    if (!conversion_shown(model)) return null;

    return switch (model.snapshot.conversion) {
        .converting => .success,
        .gpu_slow, .loading, .off => .warning,
        .clip_missing, .clip_short, .clip_unreadable, .gpu_failed => .critical,
    };
}

fn voice_index(model: *const Model) u32 {
    assert(state.voice_preset_order.len == state.voice_presets.len);
    assert(state.voice_custom_index == state.voice_presets.len);

    if (conversion_shown(model)) return state.voice_disguise_index;

    const preset = audio.Voice.preset_of(model.snapshot.settings.voice) orelse {
        return state.voice_custom_index;
    };

    const found = std.mem.findScalar(audio.Voice.Preset, &state.voice_preset_order, preset).?;
    const result: u32 = @intCast(found);

    assert(result < state.voice_custom_index);

    return result;
}

fn preset_index(controls: audio.Strip.Controls) u32 {
    assert(controls.valid());
    assert(state.presets.len == state.preset_order.len + 1);

    const preset = audio.Strip.preset_of(controls) orelse return state.preset_order.len;

    for (state.preset_order, 0..) |candidate, index| {
        if (candidate == preset) {
            const result: u32 = @intCast(index);

            assert(result < state.preset_order.len);

            return result;
        }
    }

    unreachable;
}

fn effect_index(background: Effects.Background) u32 {
    assert(state.effect_backgrounds.len == 4);
    assert(@typeInfo(Effects.Background).@"enum".field_names.len == 4);

    for (state.effect_backgrounds, 0..) |candidate, index| {
        if (candidate == background) {
            const result: u32 = @intCast(index);

            assert(result < state.effects.len);

            return result;
        }
    }

    unreachable;
}

fn resolution_index(snapshot: *const snapshot_module.Snapshot) u32 {
    assert(snapshot.resolution_count <= snapshot_module.resolutions_max);
    assert(snapshot.settings.resolution.width > 0);

    const wanted = snapshot.settings.resolution;

    for (snapshot.resolutions[0..snapshot.resolution_count], 0..) |extent, index| {
        if (extent.width != wanted.width) continue;

        if (extent.height == wanted.height) {
            const result: u32 = @intCast(index);

            assert(result < snapshot.resolution_count);

            return result;
        }
    }

    return 0;
}

fn snap_percent(value: i64) u32 {
    assert(value >= std.math.minInt(i32));
    assert(state.percent_maximum == 100);

    const clamped: u32 = @intCast(std.math.clamp(value, 0, state.percent_maximum));
    const result = clamped - clamped % state.percent_step;

    assert(result <= state.percent_maximum);

    return result;
}

fn face_choice(effect: settings_module.FaceEffect, on: u8) Action {
    assert(on <= 1);
    assert(@backingInt(effect) <= @backingInt(settings_module.FaceEffect.auto_frame));

    return .{ .choice = .{ .face = .{
        .effect = @backingInt(effect),
        .on = on,
    } } };
}

fn theme_toggle_action(scheme: ColorScheme) Action {
    assert(@backingInt(scheme) <= @backingInt(ColorScheme.dark));
    assert(@typeInfo(settings_module.Appearance).@"enum".field_names.len == 3);

    const next: settings_module.Appearance = if (scheme == .dark) .light else .dark;

    return .{ .choice = .{ .appearance = @backingInt(next) } };
}

fn action_of_pick(pick: tune_panel.Pick) Action {
    assert(@typeInfo(tune_panel.Pick).@"union".field_names.len == 2);

    const result: Action = switch (pick) {
        .change => |change| .{ .choice = .{ .tune_control = .{
            .control = @backingInt(change.control),
            .value = @intCast(change.value),
        } } },
        .preset => |preset| .{ .choice = .{ .tune_preset = @backingInt(preset) } },
    };

    assert(result == .choice);

    return result;
}

fn tune_view_of(model: *const Model) tune_panel.View {
    assert(model.snapshot.settings.tune.valid());
    assert(model.labels.tune_key_count > 0);

    return .{
        .controls = model.snapshot.settings.tune,
        .key_text = model.labels.tune_key[0..model.labels.tune_key_count],
    };
}

const testing = std.testing;

const test_capacity: ghost.Capacity = .{
    .height_max = window_height_default,
    .svg_layers_max = 2,
    .widgets_max = capacity.widgets_max,
    .width_max = window_width_default,
    .windows_max = 8,
};

const TestHarness = ghost.HarnessType(test_capacity);
const TestApplication = TestHarness.Application;
const TestView = ViewType(TestApplication);

const PopupTarget = struct {
    destination: []u32,
    height: u32,
    popup_slot: u8,
    width: u32,
};

const Stage = struct {
    action: ?Action,
    emoji_icons: [Emoji.name_count]EmojiIcon,
    font_storage: theme.FontStorage,
    harness: TestHarness,
    look_frames: [Grade.look_count][LookSample.frame_bytes]u8,
    look_images: [Grade.look_count]ghost.Image,
    model: Model,
    sheet: theme.Stylesheet,
    view: TestView,
    window: Widget,

    fn create(scheme: ColorScheme) !*Stage {
        assert(@backingInt(scheme) <= @backingInt(ColorScheme.dark));
        assert(window_width_default > 0);

        const stage = try testing.allocator.create(Stage);
        errdefer testing.allocator.destroy(stage);

        stage.action = null;
        stage.model.init();

        try theme.stylesheet_parse(&stage.sheet);

        const fonts = theme.fonts_load(testing.io, &stage.font_storage);

        try stage.harness.init(.{
            .color_scheme = scheme,
            .font = fonts.regular,
            .font_faces = fonts.faces,
            .palette = theme.palette_overrides,
        });

        const app = &stage.harness.application;

        stage.window = try app.window_open(.{
            .application = "rigby",
            .height = window_height_default,
            .margins = .{
                .bottom = theme.page_padding_row,
                .left = theme.page_padding_column,
                .right = theme.page_padding_column,
                .top = theme.page_padding_row,
            },
            .orientation = .vertical,
            .spacing = theme.header_gap,
            .title = "rigby",
            .width = window_width_default,
        });

        app.stylesheet_set(stage.window, &stage.sheet.base);

        try stage.view.init(app, stage.window, scheme);
        try stage.synchronize();

        return stage;
    }

    fn destroy(stage: *Stage) void {
        assert(stage.harness.application.tree.is_live(stage.window));
        assert(stage.look_frames.len == Grade.look_count);

        stage.harness.deinit();
        testing.allocator.destroy(stage);
    }

    fn looks_load(stage: *Stage) !void {
        assert(stage.look_frames.len == Grade.look_count);
        assert(stage.look_images.len == Grade.look_count);

        const decoder = try testing.allocator.create(jpeg.Decoder);
        defer testing.allocator.destroy(decoder);

        try LookSample.decode(decoder, &stage.look_frames[0]);

        const frame: Grade.Frame = .{ .height = LookSample.height, .width = LookSample.width };

        for (std.enums.values(Grade.Look)[1..], stage.look_frames[1..]) |look, *target| {
            Grade.of(look).apply(frame, &stage.look_frames[0], target);
        }

        for (&stage.look_frames, &stage.look_images, 0..) |*bytes, *image, index| {
            image.* = ghost.Image.from_yuyv(
                bytes,
                .{ .height = LookSample.height, .width = LookSample.width },
                .{ .matrix = .bt601, .range = .limited },
            ).with_cache(.{ .id = @intCast(100 + index), .revision = 1 });

            stage.view.look_image_set(@intCast(index), image);
        }
    }

    fn emojis_load(stage: *Stage) !void {
        assert(stage.emoji_icons.len == Emoji.name_count);
        assert(stage.harness.application.tree.is_live(stage.window));

        const total = Emoji.storage_bytes + Emoji.pixels_bytes + Emoji.scratch_bytes +
            emoji_storage_bytes;

        const memory = try testing.allocator.alloc(u8, total);
        defer testing.allocator.free(memory);

        const buffers: Emoji.Buffers = .{
            .pixels = memory[Emoji.storage_bytes..][0..Emoji.pixels_bytes],
            .scratch = memory[Emoji.storage_bytes + Emoji.pixels_bytes ..][0..Emoji.scratch_bytes],
            .storage = memory[0..Emoji.storage_bytes],
        };

        for (std.enums.values(Emoji.Name), &stage.emoji_icons) |name, *emoji_icon| {
            var emoji: Emoji = undefined;

            try emoji.decode(name, &buffers);

            const icon = emoji_icon.fill(&emoji, memory[memory.len - emoji_storage_bytes ..]);

            try stage.view.emoji_icon_set(&stage.harness.application, name, icon);
        }
    }

    fn synchronize(stage: *Stage) !void {
        assert(stage.harness.application.tree.is_live(stage.window));
        assert(stage.model.snapshot.model_progress <= 1000);

        try stage.view.synchronize(&stage.harness.application, &stage.model);
        try stage.pump();
    }

    fn pump(stage: *Stage) !void {
        const app = &stage.harness.application;

        assert(app.tree.is_live(stage.window));
        assert(stage.model.snapshot.model_progress <= 1000);

        try stage.harness.dispatch();
        stage.events_apply();
    }

    fn events_apply(stage: *Stage) void {
        const app = &stage.harness.application;

        assert(app.tree.is_live(stage.window));
        assert(stage.harness.events().len <= stage.harness.log.len);

        for (stage.harness.events()) |event| {
            if (stage.view.handle(app, event, &stage.model)) |picked| {
                stage.action = picked;
            }
        }
    }

    fn search_object(stage: *const Stage, popup_slot: u8) !ghost.accessibility.Object {
        const app = &stage.harness.application;

        assert(popup_slot < capacity.windows_max);
        assert(app.windows[popup_slot].state == .open);

        const field = app.combo_searches[popup_slot].field orelse return error.SearchMissing;

        return ghost.accessibility.Object.of(@backingInt(field));
    }

    fn click(stage: *Stage, target: Widget) !void {
        const app = &stage.harness.application;

        assert(app.tree.is_live(target));
        assert(app.tree.is_live(stage.window));

        const slot = app.nodes[app.tree.slot(target)].window;
        const rect = app.rect_of(target);

        const point: Point = .{
            .column = rect.column + @divFloor(rect.width, 2),
            .row = rect.row + @divFloor(rect.height, 2),
        };

        app.platform.inject(.{ .pointer_motion = .{
            .modifiers = .none,
            .position = point,
            .window = slot,
        } });

        app.platform.inject(.{ .pointer_button = .{
            .action = .press,
            .button = .left,
            .modifiers = .none,
            .position = point,
            .window = slot,
        } });

        app.platform.inject(.{ .pointer_button = .{
            .action = .release,
            .button = .left,
            .modifiers = .none,
            .position = point,
            .window = slot,
        } });

        try stage.pump();
    }

    fn snapshot_save(stage: *Stage, name: []const u8) !void {
        assert(name.len > 0);
        assert(stage.harness.snapshot.pixels.len == window_width_default * window_height_default);

        if (!snapshot_options.save) return;

        const io = testing.io;
        const app = &stage.harness.application;
        const slot = app.nodes[app.tree.slot(stage.window)].window;
        const extent = app.renderer.base.windows[slot].extent;
        const source = app.renderer.pixels_of(slot);

        assert(@as(usize, extent.width) * extent.height == source.len);

        const pixels = stage.harness.snapshot.pixels[0..source.len];

        @memcpy(pixels, source);

        if (app.windows[slot].popup) |popup_slot| {
            composite_popup(app, &.{
                .destination = pixels,
                .height = extent.height,
                .popup_slot = popup_slot,
                .width = extent.width,
            });
        }

        const image = ghost.Image.init(pixels, .{
            .height = extent.height,
            .width = extent.width,
        });

        const encoded = try ghost.png.encode(
            &image,
            &stage.harness.snapshot.encode,
            &stage.harness.snapshot.bytes,
        );

        try std.Io.Dir.cwd().createDirPath(io, snapshot_options.directory);

        var path_buffer: [512]u8 = undefined;

        const path = try std.mem.print(
            &path_buffer,
            "{s}/{s}",
            .{ snapshot_options.directory, name },
        );

        try std.Io.Dir.cwd().writeFile(io, .{ .data = encoded, .sub_path = path });
    }
};

fn composite_popup(application: *const TestApplication, target: *const PopupTarget) void {
    assert(target.popup_slot < test_capacity.windows_max);
    assert(target.destination.len == @as(usize, target.width) * target.height);

    const popup_extent = application.renderer.base.windows[target.popup_slot].extent;
    const popup_pixels = application.renderer.pixels_of(target.popup_slot);
    const popup = application.platform.windows[target.popup_slot].popup orelse return;
    const origin_column = popup.anchor.column;
    const origin_row = if (popup.side == .below)
        popup.anchor.bottom()
    else
        popup.anchor.row - @as(i32, @intCast(popup_extent.height));

    for (0..popup_extent.height) |row| {
        const target_row = origin_row + @as(i32, @intCast(row));

        if (target_row < 0) continue;
        if (target_row >= @as(i32, @intCast(target.height))) continue;

        for (0..popup_extent.width) |column| {
            const target_column = origin_column + @as(i32, @intCast(column));

            if (target_column < 0) continue;
            if (target_column >= @as(i32, @intCast(target.width))) continue;

            const source_index = row * popup_extent.width + column;
            const destination_index = @as(usize, @intCast(target_row)) * target.width +
                @as(usize, @intCast(target_column));

            target.destination[destination_index] = popup_pixels[source_index];
        }
    }
}

fn demo_snapshot() snapshot_module.Snapshot {
    assert(snapshot_module.cameras_max >= 2);
    assert(settings_module.profiles_max >= 3);

    var snapshot: snapshot_module.Snapshot = .initial;

    snapshot.status = .live;
    snapshot.camera_count = 2;

    snapshot.cameras[0].set("Logitech Brio") catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    snapshot.cameras[1].set("Integrated Camera") catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    snapshot.camera_index = 0;
    snapshot.resolution_count = 3;
    snapshot.resolutions[0] = .{ .height = 1080, .width = 1920 };
    snapshot.resolutions[1] = .{ .height = 720, .width = 1280 };
    snapshot.resolutions[2] = .{ .height = 480, .width = 640 };
    snapshot.settings.resolution = .{ .height = 1080, .width = 1920 };
    snapshot.profile_count = 3;

    snapshot.profiles[0].set("Calls") catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    snapshot.profiles[1].set("Stream") catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    snapshot.profiles[2].set("Podcast") catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    snapshot.models.set(.background, .installed);
    snapshot.models.set(.face, .installed);
    snapshot.models.set(.gestures, .installed);
    snapshot.models.set(.echo_cancellation, .installed);
    snapshot.settings.background = .blur;
    snapshot.settings.blur_strength = 0.60;
    snapshot.settings.mirror = true;
    snapshot.settings.noise_removal = true;
    snapshot.settings.noise_removal_strength = 0.75;
    snapshot.level = 135;
    snapshot.performance_overlay = false;
    snapshot.tune.active = true;
    snapshot.tune.voiced = true;
    snapshot.tune.note = 69;
    snapshot.tune.cents = 12;

    return snapshot;
}

const ClipFixture = struct {
    group: u8,
    name: []const u8,
};

const clip_groups = [_][]const u8{ "Family", "Friends", "Work" };

const clip_fixtures = [_]ClipFixture{
    .{ .group = 0, .name = "Narrator" },
    .{ .group = 1, .name = "Aunt Rosa" },
    .{ .group = 1, .name = "Grandpa Joe" },
    .{ .group = 2, .name = "Rosalind" },
    .{ .group = 2, .name = "Theo" },
    .{ .group = 3, .name = "Boss" },
    .{ .group = 3, .name = "Intern" },
};

fn clips_fill(clips: *snapshot_module.Clips) void {
    assert(clip_fixtures.len <= clips.labels.len);
    assert(clip_groups.len <= clips.groups.len);

    clips.* = .empty;
    clips.count = clip_fixtures.len;
    clips.group_count = clip_groups.len;
    clips.selected = 0;

    for (clip_groups, clips.groups[0..clip_groups.len]) |name, *group| {
        group.set(name) catch |err| switch (err) {
            error.Overflow => unreachable,
        };
    }

    for (clip_fixtures, 0..) |fixture, index| {
        assert(fixture.group <= clip_groups.len);

        clips.labels[index].set(fixture.name) catch |err| switch (err) {
            error.Overflow => unreachable,
        };

        clips.entry_groups[index] = fixture.group;
    }
}

fn widest_names_fill(snapshot: *snapshot_module.Snapshot) void {
    assert(snapshot.camera_count > 0);
    assert(snapshot.camera_index < snapshot.camera_count);

    clips_fill(&snapshot.clips);
    snapshot.gpu = true;
    snapshot.models.set(.voice_conversion, .installed);
    snapshot.settings.voice_conversion = true;

    const camera_widest: [snapshot_module.label_bytes_max]u8 = @splat('W');

    snapshot.cameras[snapshot.camera_index].set(&camera_widest) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    const Label = @TypeOf(snapshot.clips.labels[0]);
    const clip_widest: [Label.capacity_max]u8 = @splat('W');

    snapshot.clips.labels[snapshot.clips.selected.?].set(&clip_widest) catch |err| switch (err) {
        error.Overflow => unreachable,
    };
}

test "camera controls emit device, mirror, letterbox, and preview actions" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    try stage.synchronize();

    try stage.click(stage.view.mirror_toggle);
    try testing.expectEqual(@as(?Action, .{ .choice = .{ .mirror = 0 } }), stage.action);

    stage.action = null;
    try stage.click(stage.view.letterbox_toggle);
    try testing.expectEqual(@as(?Action, .{ .choice = .{ .letterbox = 1 } }), stage.action);

    stage.action = null;
    try stage.click(stage.view.preview_button);
    try testing.expectEqual(@as(?Action, .{ .preview_hidden = true }), stage.action);
}

test "background segmented buttons emit background actions" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    var snap = demo_snapshot();

    snap.settings.background = .color;
    stage.model.snapshot_set(&snap);
    try stage.synchronize();

    try stage.click(stage.view.bg_segments[0]);

    try testing.expectEqual(
        @as(?Action, .{ .choice = .{ .background = @backingInt(Effects.Background.none) } }),
        stage.action,
    );

    stage.action = null;
    try stage.click(stage.view.bg_segments[2]);

    try testing.expectEqual(
        @as(?Action, .{ .choice = .{ .background = @backingInt(Effects.Background.image) } }),
        stage.action,
    );
}

test "modals open from header and section controls and dismiss cleanly" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    try stage.synchronize();

    try stage.click(stage.view.settings_button);
    try testing.expectEqual(@as(?Action, .{ .modal = .settings }), stage.action);

    stage.action = null;
    stage.model.modal = .settings;
    try stage.synchronize();
    try stage.click(stage.view.modals.settings_done);
    try testing.expectEqual(@as(?Action, .{ .modal = .none }), stage.action);

    stage.action = null;
    stage.model.modal = .none;
    try stage.synchronize();
    try stage.click(stage.view.profile_save);
    try testing.expectEqual(@as(?Action, .{ .modal = .profile_save }), stage.action);
}

test "toast dismiss emits message generation and shutter closed shows Shutter closed" {
    const stage = try Stage.create(.light);
    defer stage.destroy();

    var snap = demo_snapshot();

    snap.status = .shutter_closed;
    snap.message.generation = 4;
    snap.message.kind = .failure;

    snap.message.text.set("Camera is busy") catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    stage.model.snapshot_set(&snap);
    try stage.synchronize();

    try testing.expectEqualStrings("Shutter closed", state.empty_state_text(&stage.model));

    try stage.click(stage.view.toast_close);
    try testing.expectEqual(@as(?Action, .{ .choice = .{ .dismiss = 4 } }), stage.action);
}

test "snapshot: dark" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    try stage.looks_load();
    try stage.emojis_load();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    try stage.synchronize();
    try stage.harness.settle();
    try stage.snapshot_save("screen_dark.png");
}

test "snapshot: light" {
    const stage = try Stage.create(.light);
    defer stage.destroy();

    try stage.looks_load();
    try stage.emojis_load();

    var snap = demo_snapshot();

    snap.status = .missing;
    snap.message.generation = 1;
    snap.message.kind = .failure;

    snap.message.text.set(
        "The background image could not be opened. Pick another PNG or JPEG file.",
    ) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    stage.model.snapshot_set(&snap);
    try stage.synchronize();
    try stage.harness.settle();
    try stage.snapshot_save("screen_light.png");
}

test "snapshot: dropdown" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    try stage.looks_load();
    try stage.emojis_load();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    try stage.synchronize();
    try stage.click(stage.view.camera_combo);
    try stage.harness.settle();
    try stage.snapshot_save("screen_dropdown.png");
}

test "snapshot: voice clip search" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    var snap = demo_snapshot();

    clips_fill(&snap.clips);
    snap.gpu = true;
    snap.models.set(.voice_conversion, .installed);
    snap.settings.voice_conversion = true;
    stage.model.snapshot_set(&snap);
    stage.model.collapsed = .initMany(&.{ .camera, .react, .background, .face, .microphone });
    try stage.synchronize();
    try stage.harness.settle();
    try stage.click(stage.view.voice_clip_combo);

    const popup_slot = stage.harness.application.windows[0].popup orelse {
        return error.PopupDidNotOpen;
    };

    try stage.harness.text_type(try stage.search_object(popup_slot), "ros");
    try stage.harness.settle();
    try stage.snapshot_save("screen_clip_search.png");
}

test "snapshot: dropdown search" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    stage.model.collapsed = .initMany(&.{ .camera, .react, .background, .face, .microphone });
    try stage.synchronize();
    try stage.harness.settle();
    try stage.click(stage.view.voice_effect_combo);

    const popup_slot = stage.harness.application.windows[0].popup orelse {
        return error.PopupDidNotOpen;
    };

    try stage.harness.text_type(try stage.search_object(popup_slot), "er");
    try stage.harness.settle();
    try stage.snapshot_save("screen_dropdown_search.png");
}

test "snapshot: modal" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    try stage.looks_load();
    try stage.emojis_load();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    stage.model.modal = .settings;
    try stage.synchronize();
    stage.harness.application.platform.advance(300 * std.time.ns_per_ms);
    try stage.harness.settle();
    try stage.snapshot_save("screen_modal.png");
}

test "snapshot: style swatches with favorites and a hovered swatch" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    var snap = demo_snapshot();

    snap.gpu = true;
    snap.models.set(.hair_and_clothes, .installed);
    snap.settings.style.lips = .{ 0xb0, 0x3a, 0x4a };
    snap.palettes.getPtr(.lips).favorite_set(.{ 0xb0, 0x3a, 0x4a }, true);
    snap.palettes.getPtr(.lips).favorite_set(.{ 0x7a, 0x2e, 0x5c }, true);
    snap.palettes.getPtr(.hair).favorite_set(.{ 0x2a, 0x1c, 0x14 }, true);
    stage.model.snapshot_set(&snap);
    stage.model.modal = .style;
    stage.model.swatch_hover = .{ .slot = .{ .color = 4 }, .target = .lips };
    try stage.synchronize();
    stage.harness.application.platform.advance(300 * std.time.ns_per_ms);
    try stage.harness.settle();
    try stage.snapshot_save("screen_style.png");
}

test "snapshot: color wheel" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    stage.model.modal = .color_clothes;
    stage.model.picker.open(.{ 0x2f, 0x6f, 0xb8 });
    try stage.synchronize();
    stage.harness.application.platform.advance(300 * std.time.ns_per_ms);
    try stage.harness.settle();
    try stage.snapshot_save("screen_color.png");
}

test "snapshot: react picker" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    try stage.emojis_load();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    stage.model.modal = .react;
    try stage.synchronize();
    stage.harness.application.platform.advance(300 * std.time.ns_per_ms);
    try stage.harness.settle();
    try stage.snapshot_save("screen_react.png");
}

test "snapshot: voice and tune cards" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    stage.model.collapsed = .initMany(&.{ .camera, .react, .background, .face, .microphone });
    try stage.synchronize();
    try stage.harness.settle();
    try stage.snapshot_save("screen_audio.png");

    stage.model.collapsed.insert(.voice);
    try stage.synchronize();
    try stage.harness.settle();
    try stage.snapshot_save("screen_tune.png");
}

test "snapshot: long camera and clip names" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    var snap = demo_snapshot();

    clips_fill(&snap.clips);
    snap.gpu = true;
    snap.models.set(.voice_conversion, .installed);
    snap.settings.voice_conversion = true;

    snap.cameras[0].set("Integrated Camera: Integrated C") catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    snap.clips.labels[0].set("Grandpa Joe telling the fishing story") catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    stage.model.snapshot_set(&snap);
    stage.model.collapsed = .initMany(&.{ .react, .background, .face, .microphone });
    try stage.synchronize();
    try stage.harness.settle();
    try stage.snapshot_save("screen_long_names.png");
}

test "the colour wheel paints the HSV colour of every point at the picked brightness" {
    const stage = try Stage.create(.light);
    defer stage.destroy();

    const snap = demo_snapshot();
    const value: f32 = 0.8;

    stage.model.snapshot_set(&snap);
    stage.model.modal = .color;
    stage.model.picker.open(state.rgb_of(.{ .hue = 300, .saturation = 0.2, .value = value }));
    try stage.synchronize();
    stage.harness.application.platform.advance(300 * std.time.ns_per_ms);
    try stage.harness.settle();

    const application = &stage.harness.application;
    const wheel = stage.view.modals.color_wheel;
    const slot = application.nodes[application.tree.slot(wheel)].window;
    const rect = application.rect_of(wheel);
    const extent = application.renderer.base.windows[slot].extent;
    const pixels = application.renderer.pixels_of(slot);
    const middle: f32 = @floatFromInt(@divExact(state.wheel_side, 2));
    const radius: f32 = @floatFromInt(state.wheel_radius);

    try testing.expectEqual(application.windows[slot].scale.apply(1), 1);
    try testing.expectEqual(state.wheel_side, rect.width);

    for ([_]f32{ 0, 60, 120, 180, 240 }) |degrees| {
        for ([_]f32{ 0.4, 0.8 }) |share| {
            const angle = std.math.degreesToRadians(degrees);
            const column: i32 = @intFromFloat(@floor(middle + radius * share * @cos(angle)));
            const row: i32 = @intFromFloat(@floor(middle - radius * share * @sin(angle)));
            const horizontal = @as(f32, @floatFromInt(column)) + 0.5 - middle;
            const vertical = @as(f32, @floatFromInt(row)) + 0.5 - middle;
            var hue = std.math.radiansToDegrees(std.math.atan2(-vertical, horizontal));

            if (hue < 0) hue += 360;

            const saturation = @sqrt(horizontal * horizontal + vertical * vertical) / radius;

            const expected = state.rgb_of(.{
                .hue = hue,
                .saturation = saturation,
                .value = value,
            });

            const index = @as(usize, @intCast(rect.row + row)) * extent.width +
                @as(usize, @intCast(rect.column + column));

            const painted: Color = @bitCast(pixels[index]);
            const channels = [3]u8{ painted.red, painted.green, painted.blue };

            for (expected, channels) |want, got| {
                const gap = @abs(@as(i32, want) - @as(i32, got));

                try testing.expect(gap <= 6);
            }
        }
    }
}

test "dragging across the colour wheel picks hue and saturation and stops on release" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    stage.model.modal = .color_hair;
    stage.model.picker.open(.{ 0x80, 0x80, 0x80 });
    try stage.synchronize();
    stage.harness.application.platform.advance(300 * std.time.ns_per_ms);
    try stage.harness.settle();

    const middle = @divExact(state.wheel_side, 2);
    const wheel = stage.view.modals.color_wheel;

    try pointer_steps(stage, wheel, &.{
        .{ .column = middle + state.wheel_radius, .kind = .motion, .row = middle },
        .{ .column = middle + state.wheel_radius, .kind = .press, .row = middle },
    });

    try testing.expect(stage.model.picker.wheel_grabbed);
    try testing.expectEqual(@as(u32, 0), stage.model.picker.hue);
    try testing.expectEqual(@as(u32, 100), stage.model.picker.saturation);

    try pointer_steps(stage, wheel, &.{
        .{ .column = middle, .kind = .motion, .row = middle - 50 },
        .{ .column = middle, .kind = .release, .row = middle - 50 },
    });

    const expected = state.rgb_of(.{ .hue = 90, .saturation = 0.5, .value = 0.5 });

    try testing.expect(!stage.model.picker.wheel_grabbed);
    try testing.expectEqual(@as(u32, 90), stage.model.picker.hue);
    try testing.expectEqual(@as(u32, 50), stage.model.picker.saturation);
    try testing.expectEqualSlices(u8, &expected, &stage.action.?.choice.hair.color);
    try testing.expectEqual(@as(u8, 1), stage.action.?.choice.hair.on);

    stage.action = null;

    try pointer_steps(stage, wheel, &.{
        .{ .column = middle - 40, .kind = .motion, .row = middle },
    });

    try testing.expectEqual(@as(?Action, null), stage.action);
    try testing.expectEqual(@as(u32, 90), stage.model.picker.hue);
}

test "hovering a style swatch lights it with a pointer cursor, and leaving clears it" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    stage.model.modal = .style;
    try stage.synchronize();
    stage.harness.application.platform.advance(300 * std.time.ns_per_ms);
    try stage.harness.settle();

    const application = &stage.harness.application;
    const lips = stage.view.modals.lips_swatches;
    const size: i32 = @intCast(theme.swatch_size);
    const gap: i32 = @intCast(theme.swatch_gap);
    const ring: i32 = @intCast(theme.swatch_ring_gap + theme.swatch_ring_width);
    const step = size + gap;
    const total: i32 = @intCast(settings_module.swatches_max + 2);
    const width = application.rect_of(lips).width;
    const left = width - (total * size + (total - 1) * gap + ring);

    try testing.expectEqual(width, stage.view.modals.swatch_widths.get(.lips));
    const middle: i32 = @intCast(@divExact(theme.row_height, 2));

    try pointer_steps(stage, lips, &.{
        .{ .column = left + step * 2 + 12, .kind = .motion, .row = middle },
    });

    const hover: state.SwatchHover = .{ .slot = .{ .color = 1 }, .target = .lips };

    try testing.expectEqual(@as(?Action, .{ .swatch_hover = hover }), stage.action);

    stage.model.swatch_hover = stage.action.?.swatch_hover;
    stage.action = null;
    try stage.synchronize();

    try testing.expectEqual(ghost.Cursor.pointer, application.cursor_of(lips).?.shape);

    try pointer_steps(stage, lips, &.{
        .{ .column = left + step * 2 + 29, .kind = .motion, .row = middle },
    });

    try testing.expectEqual(@as(?Action, .{ .swatch_hover = null }), stage.action);

    stage.model.swatch_hover = null;
    try stage.synchronize();

    try testing.expectEqual(@as(?ghost.CursorSpec, null), application.cursor_of(lips));
}

test "mouse wheel over a sidebar combo box scrolls the sidebar without changing selection" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    try stage.synchronize();
    try stage.harness.settle();

    const application = &stage.harness.application;
    const combo_rect = application.rect_of(stage.view.camera_combo);

    try testing.expectEqual(@as(?u32, 0), application.selection_of(stage.view.camera_combo));

    const scroll_before = application.scroll_offset_of(stage.view.sidebar_scroll).row;

    try testing.expectEqual(@as(i32, 0), scroll_before);

    application.platform.inject(.{ .pointer_scroll = .{
        .horizontal = 0,
        .modifiers = .none,
        .position = .{
            .column = combo_rect.column + @divFloor(combo_rect.width, 2),
            .row = combo_rect.row + @divFloor(combo_rect.height, 2),
        },
        .source = .wheel,
        .vertical = 120,
        .window = 0,
    } });

    try stage.harness.dispatch();
    application.platform.advance(200 * std.time.ns_per_ms);
    try stage.harness.dispatch();

    try testing.expectEqual(@as(?u32, 0), application.selection_of(stage.view.camera_combo));
    try testing.expect(application.scroll_offset_of(stage.view.sidebar_scroll).row > 0);
}

test "the widest clip and camera names truncate, and every sidebar control stays in the sidebar" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    var snap = demo_snapshot();

    widest_names_fill(&snap);
    stage.model.snapshot_set(&snap);
    try stage.synchronize();
    try stage.harness.settle();

    const application = &stage.harness.application;
    const sidebar_scroll = stage.view.sidebar_scroll;
    const sidebar = application.rect_of(sidebar_scroll);

    application.scroll_offset_set(sidebar_scroll, .{ .column = sidebar.width, .row = 0 });
    try testing.expectEqual(@as(i32, 0), application.scroll_offset_of(sidebar_scroll).column);

    for (stage.view.cards) |card| {
        try testing.expect(application.rect_of(card).right() <= sidebar.right());
    }

    const camera = application.rect_of(stage.view.cards[@backingInt(Section.camera)]);
    const voice = application.rect_of(stage.view.cards[@backingInt(Section.voice)]);
    const clip_combo = application.rect_of(stage.view.voice_clip_combo);
    const clip_choose = application.rect_of(stage.view.voice_clip_choose);

    try testing.expect(application.rect_of(stage.view.camera_combo).right() <= camera.right());
    try testing.expect(clip_combo.width > 0);
    try testing.expect(clip_combo.right() < clip_choose.column);
    try testing.expect(clip_choose.right() <= voice.right());
}

test "switching background to remove paints color swatches at their laid-out width immediately" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    try stage.synchronize();
    try stage.harness.settle();

    const application = &stage.harness.application;

    try testing.expectEqual(@as(i32, 0), application.rect_of(stage.view.bg_swatches).width);

    stage.model.choice_apply(&.{ .background = @backingInt(Effects.Background.color) });
    try stage.synchronize();

    const width_initial = stage.view.bg_swatch_state.?.width;

    try stage.harness.settle();

    const settled_rect = application.rect_of(stage.view.bg_swatches);
    const scale = application.windows[0].scale;
    const laid_out = scale.apply_inverse(settled_rect.width);

    try testing.expectEqual(laid_out, width_initial);
    try testing.expectEqual(laid_out, stage.view.bg_swatch_state.?.width);
}

test "optimistic choices survive stale snapshots and reconcile when core catches up" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const base = demo_snapshot();

    stage.model.snapshot_set(&base);
    stage.model.choice_apply(&.{ .blur = 80 });
    stage.model.choice_apply(&.{ .background = @backingInt(Effects.Background.color) });

    try testing.expectEqual(@as(u64, 2), stage.model.choices_sent);
    try testing.expectEqual(Effects.Background.color, stage.model.snapshot.settings.background);

    try testing.expectApproxEqAbs(
        @as(f32, 0.8),
        stage.model.snapshot.settings.blur_strength,
        0.001,
    );

    var stale = base;

    stale.generation += 1;
    stale.level = 90;
    stale.choices_applied = 1;
    stage.model.snapshot_set(&stale);

    try testing.expectEqual(@as(u8, 90), stage.model.snapshot.level);
    try testing.expectEqual(Effects.Background.color, stage.model.snapshot.settings.background);

    try testing.expectApproxEqAbs(
        @as(f32, 0.8),
        stage.model.snapshot.settings.blur_strength,
        0.001,
    );

    var current = base;

    current.generation += 2;
    current.choices_applied = 2;
    current.settings.background = .image;
    current.settings.blur_strength = 0.25;
    stage.model.snapshot_set(&current);

    try testing.expectEqual(Effects.Background.image, stage.model.snapshot.settings.background);

    try testing.expectApproxEqAbs(
        @as(f32, 0.25),
        stage.model.snapshot.settings.blur_strength,
        0.001,
    );
}

test "performance readout is translucent and sits inside the camera frame" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const pixels = try testing.allocator.alloc(u32, 240 * 120);
    defer testing.allocator.free(pixels);

    @memset(pixels, 0xFF808080);

    var snap = demo_snapshot();

    snap.performance_overlay = true;
    snap.performance = .{ .cpu_permille = 39, .fps = 30, .gpu_permille = 229, .gpu_used = true };
    stage.model.snapshot_set(&snap);
    try stage.synchronize();
    try stage.pump();

    const application = &stage.harness.application;
    const portrait = ghost.Image.init(pixels[0 .. 60 * 120], .{ .height = 120, .width = 60 });

    try stage.view.picture_set(application, &stage.model, &portrait);

    const portrait_frame = stage.view.stage_commands[4].image.box;
    const portrait_pill = stage.view.stage_commands[6].rounded_rectangle;
    const portrait_column = portrait_frame.column + readout_margin;
    const portrait_row = portrait_frame.row + readout_margin;

    try testing.expect(portrait_frame.column > readout_margin);
    try testing.expectEqual(readout_opacity, portrait_pill.fill.?.color.alpha);
    try testing.expectEqual(readout_opacity, portrait_pill.pen.?.brush.color.alpha);
    try testing.expectApproxEqAbs(portrait_column, portrait_pill.box.column, 0.01);
    try testing.expectApproxEqAbs(portrait_row, portrait_pill.box.row, 0.01);

    const wide = ghost.Image.init(pixels[0 .. 240 * 60], .{ .height = 60, .width = 240 });

    try stage.view.picture_set(application, &stage.model, &wide);

    const wide_frame = stage.view.stage_commands[4].image.box;
    const wide_pill = stage.view.stage_commands[6].rounded_rectangle;
    const wide_column = wide_frame.column + readout_margin;
    const wide_row = wide_frame.row + readout_margin;

    try testing.expect(wide_frame.row > readout_margin);
    try testing.expectApproxEqAbs(wide_column, wide_pill.box.column, 0.01);
    try testing.expectApproxEqAbs(wide_row, wide_pill.box.row, 0.01);

    const narrow = ghost.Image.init(pixels[0 .. 20 * 240], .{ .height = 240, .width = 20 });

    try stage.view.picture_set(application, &stage.model, &narrow);

    const narrow_frame = stage.view.stage_commands[4].image.box;
    const narrow_pill = stage.view.stage_commands[6].rounded_rectangle;
    const pill_right = narrow_pill.box.column + narrow_pill.box.width;
    const pill_bottom = narrow_pill.box.row + narrow_pill.box.height;
    const frame_right = narrow_frame.column + narrow_frame.width;
    const frame_bottom = narrow_frame.row + narrow_frame.height;

    try testing.expect(narrow_pill.box.column >= narrow_frame.column);
    try testing.expect(narrow_pill.box.row >= narrow_frame.row);
    try testing.expect(pill_right <= frame_right + 0.01);
    try testing.expect(pill_bottom <= frame_bottom + 0.01);
}

test "theme button and settings appearance toggle between light and dark schemes" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const application = &stage.harness.application;
    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    try stage.synchronize();

    try testing.expectEqual(theme.night, application.theme.palette.window);
    try testing.expectEqual(theme.night_surface, application.theme.palette.surface);

    const light = @backingInt(settings_module.Appearance.light);

    try stage.click(stage.view.theme_button);
    try testing.expectEqual(@as(?Action, .{ .choice = .{ .appearance = light } }), stage.action);

    try application.color_scheme_set(.light);
    try stage.view.scheme_set(application, &stage.model, .light);
    try stage.pump();

    try testing.expectEqual(theme.day, application.theme.palette.window);

    const dark = @backingInt(settings_module.Appearance.dark);

    stage.action = null;
    try stage.click(stage.view.theme_button);
    try testing.expectEqual(@as(?Action, .{ .choice = .{ .appearance = dark } }), stage.action);

    try application.color_scheme_set(.dark);
    try stage.view.scheme_set(application, &stage.model, .dark);
    try stage.pump();

    try testing.expectEqual(theme.night, application.theme.palette.window);
    try testing.expectEqual(theme.night_surface, application.theme.palette.surface);

    stage.model.modal = .settings;
    try stage.synchronize();
    application.platform.advance(300 * std.time.ns_per_ms);
    try stage.pump();

    stage.action = null;
    try stage.click(stage.view.modals.appearance_segments[light]);
    try testing.expectEqual(@as(?Action, .{ .choice = .{ .appearance = light } }), stage.action);
}

fn window_background(stage: *const Stage) ?Color {
    const application = &stage.harness.application;

    assert(application.tree.is_live(stage.window));
    assert(application.windows.len == test_capacity.windows_max);

    const slot = application.nodes[application.tree.slot(stage.window)].window;
    return application.platform.windows[slot].background;
}

fn brand_fill(stage: *Stage) Color {
    const application = &stage.harness.application;
    const rect = application.rect_of(stage.view.brand_svg);

    assert(rect.width > 0);
    assert(rect.width == rect.height);

    const slot = application.nodes[application.tree.slot(stage.window)].window;
    const width: u32 = @intCast(application.windows[slot].decoration.extent().width);
    const column: u32 = @intCast(rect.column + @divFloor(rect.width, 2));
    const row: u32 = @intCast(rect.row + @divFloor(rect.height, 8));
    const pixels = application.renderer.pixels_of(slot);

    return @bitCast(pixels[row * width + column]);
}

test "a theme refresh keeps the dark palette and an accent change leaves the brand mark" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const application = &stage.harness.application;
    const ginger = Color.rgb(0xe58a3c);

    try stage.harness.settle();
    try testing.expectEqual(theme.accent, application.theme.palette.highlight);
    try testing.expectEqual(ginger, brand_fill(stage));

    application.platform.text_scale_set(1.5);
    try stage.pump();

    try testing.expectEqual(theme.night, application.theme.palette.window);
    try testing.expectEqual(@as(?Color, theme.night), window_background(stage));
    try testing.expect(!stage.view.accent_changed(application));

    const accent = Color.rgb(0x26a269);
    var appearance = application.platform.appearance();

    appearance.accent = accent;
    application.platform.appearance_change(appearance);
    try stage.pump();

    try testing.expectEqual(accent, application.theme.palette.highlight);
    try testing.expectEqual(theme.night, application.theme.palette.window);
    try testing.expectEqual(theme.night_surface, application.theme.palette.surface);
    try testing.expectEqual(@as(?Color, theme.night), window_background(stage));
    try testing.expect(stage.view.accent_changed(application));

    try stage.synchronize();
    try stage.harness.settle();

    try testing.expect(!stage.view.accent_changed(application));
    try testing.expectEqual(ginger, brand_fill(stage));
}

test "the platform background matches the page colour across runtime scheme changes" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const application = &stage.harness.application;

    try testing.expectEqual(@as(?Color, theme.colors_of(.dark).page), window_background(stage));

    for ([_]ColorScheme{ .light, .dark }) |scheme| {
        try application.color_scheme_set(scheme);
        try stage.view.scheme_set(application, &stage.model, scheme);
        try stage.pump();

        const page = theme.colors_of(scheme).page;

        try testing.expectEqual(page, application.theme.palette.window);
        try testing.expectEqual(@as(?Color, page), window_background(stage));
    }
}

const PointerStep = struct {
    column: i32,
    kind: enum { motion, press, release },
    row: i32,
};

fn pointer_steps(stage: *Stage, target: Widget, steps: []const PointerStep) !void {
    const app = &stage.harness.application;

    assert(app.tree.is_live(target));
    assert(steps.len > 0);

    const slot = app.nodes[app.tree.slot(target)].window;
    const rect = app.rect_of(target);
    const scale = app.windows[slot].scale;

    for (steps) |step| {
        const point: Point = .{
            .column = rect.column + scale.apply(step.column),
            .row = rect.row + scale.apply(step.row),
        };

        switch (step.kind) {
            .motion => app.platform.inject(.{ .pointer_motion = .{
                .modifiers = .none,
                .position = point,
                .window = slot,
            } }),
            .press, .release => app.platform.inject(.{ .pointer_button = .{
                .action = if (step.kind == .press) .press else .release,
                .button = .left,
                .modifiers = .none,
                .position = point,
                .window = slot,
            } }),
        }
    }

    try stage.pump();
}

fn popup_row_click(stage: *Stage, popup_slot: u8, row: u32) !void {
    const app = &stage.harness.application;

    assert(popup_slot < capacity.windows_max);
    assert(app.windows[popup_slot].state == .open);
    assert(row < ghost.limits.combo_items_max);

    const popup_list = app.combo_searches[popup_slot].list orelse app.windows[popup_slot].focused.?;
    const rect = app.rect_of(popup_list);
    const scale = app.windows[popup_slot].scale;
    const padding = scale.apply(app.theme.metrics.list_padding);
    const row_height = @max(scale.apply(app.theme.metrics.row_height), 1);

    const row_point: Point = .{
        .column = rect.column + @divFloor(rect.width, 2),
        .row = rect.row + padding + @as(i32, @intCast(row)) * row_height + @divFloor(row_height, 2),
    };

    app.platform.inject(.{ .pointer_motion = .{
        .modifiers = .none,
        .position = row_point,
        .window = popup_slot,
    } });

    app.platform.inject(.{ .pointer_button = .{
        .action = .press,
        .button = .left,
        .modifiers = .none,
        .position = row_point,
        .window = popup_slot,
    } });

    app.platform.inject(.{ .pointer_button = .{
        .action = .release,
        .button = .left,
        .modifiers = .none,
        .position = row_point,
        .window = popup_slot,
    } });

    try stage.pump();
}

test "modal dropdowns stay open across live snapshot refreshes and apply chosen items" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    var snap = demo_snapshot();

    snap.models.set(.gestures, .installed);
    snap.level = 40;
    stage.model.snapshot_set(&snap);
    stage.model.modal = .reactions;
    try stage.synchronize();

    const application = &stage.harness.application;

    application.platform.advance(300 * std.time.ns_per_ms);
    try stage.pump();

    try stage.click(stage.view.modals.reaction_combos[0]);

    const popup_slot = application.windows[0].popup orelse return error.PopupDidNotOpen;

    snap.level = 120;
    stage.model.snapshot_set(&snap);
    try stage.synchronize();

    try testing.expectEqual(@as(?u8, popup_slot), application.windows[0].popup);
    try testing.expect(application.popover_is_open(stage.view.modals.reactions_dialog));

    snap.level = 200;
    snap.performance = .{ .cpu_permille = 55, .fps = 30, .gpu_permille = 180, .gpu_used = true };
    stage.model.snapshot_set(&snap);
    try stage.synchronize();

    try testing.expectEqual(@as(?u8, popup_slot), application.windows[0].popup);

    stage.action = null;
    try popup_row_click(stage, popup_slot, 1);

    try testing.expectEqual(@as(?u8, null), application.windows[0].popup);
    try testing.expect(application.popover_is_open(stage.view.modals.reactions_dialog));
    try testing.expect(stage.action != null);
}

test "every dropdown but Avatar, Glasses, and Hat filters its items as you type" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    try stage.synchronize();

    const application = &stage.harness.application;
    const view = &stage.view;

    const plain = [_]Widget{
        view.face_avatar_combo,
        view.modals.glasses_combo,
        view.modals.hat_combo,
    };

    const searchable = [_]Widget{
        view.camera_combo,
        view.profile_combo,
        view.resolution_combo,
        view.tune.key_combo,
        view.tune.preset_combo,
        view.tune.scale_combo,
        view.voice_clip_combo,
        view.voice_effect_combo,
        view.voice_preset_combo,
    };

    for (plain) |combo| try testing.expect(application.combo_search_of(combo) == null);
    for (searchable) |combo| try testing.expect(application.combo_search_of(combo) != null);

    for (view.modals.reaction_combos) |combo| {
        try testing.expect(application.combo_search_of(combo) != null);
    }

    var walk = application.tree.walk(stage.window);
    var combo_count: u32 = 0;

    for (0..capacity.widgets_max) |_| {
        const node = walk.next() orelse break;

        if (application.nodes[application.tree.slot(node)].kind() == .combo_box) combo_count += 1;
    }

    const listed: u32 = plain.len + searchable.len + view.modals.reaction_combos.len;

    try testing.expectEqual(listed, combo_count);
}

test "typing in the Effect menu narrows it to the voices that contain the text" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    stage.model.collapsed = .initMany(&.{ .camera, .react, .background, .face, .microphone });
    try stage.synchronize();
    try stage.harness.settle();
    try stage.click(stage.view.voice_effect_combo);

    const application = &stage.harness.application;
    const popup_slot = application.windows[0].popup orelse return error.PopupDidNotOpen;
    const list = application.combo_searches[popup_slot].list orelse return error.SearchMissing;
    const query = "er";

    try stage.harness.text_type(try stage.search_object(popup_slot), query);

    var matches: u32 = 0;
    var first: ?u32 = null;

    for (state.voices, 0..) |name, index| {
        if (std.ascii.findIgnoreCase(name, query) == null) continue;

        matches += 1;

        if (first == null) first = @intCast(index);
    }

    const rows = application.nodes[application.tree.slot(list)].data.list.flat().row_count();

    try testing.expect(matches > 1);
    try testing.expectEqual(matches, rows);

    stage.action = null;
    try stage.harness.key_press(try stage.search_object(popup_slot), .{ .key = .enter });
    stage.events_apply();

    const preset = state.voice_preset_order[first.?];
    const expected: Action = .{ .choice = .{ .voice_preset = @backingInt(preset) } };

    try testing.expectEqual(@as(?u8, null), application.windows[0].popup);
    try testing.expectEqual(first, application.selection_of(stage.view.voice_effect_combo));
    try testing.expectEqual(@as(?Action, expected), stage.action);
}

test "typing in the Voice clip menu keeps the matching clips under their folder headings" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    var snap = demo_snapshot();

    clips_fill(&snap.clips);
    snap.gpu = true;
    snap.models.set(.voice_conversion, .installed);
    snap.settings.voice_conversion = true;
    stage.model.snapshot_set(&snap);
    stage.model.collapsed = .initMany(&.{ .camera, .react, .background, .face, .microphone });
    try stage.synchronize();
    try stage.harness.settle();
    try stage.click(stage.view.voice_clip_combo);

    const application = &stage.harness.application;
    const popup_slot = application.windows[0].popup orelse return error.PopupDidNotOpen;
    const list = application.combo_searches[popup_slot].list orelse return error.SearchMissing;
    const query = "ros";

    try stage.harness.text_type(try stage.search_object(popup_slot), query);

    var rows_expected: u32 = 0;
    var first: ?u32 = null;
    var headings_kept: u32 = 0;

    for (0..clip_groups.len + 1) |group| {
        var group_matches: u32 = 0;

        for (clip_fixtures, 0..) |fixture, index| {
            if (fixture.group != group) continue;
            if (std.ascii.findIgnoreCase(fixture.name, query) == null) continue;

            group_matches += 1;

            if (first == null) first = @intCast(index);
        }

        rows_expected += group_matches;

        if (group > 0) {
            if (group_matches > 0) headings_kept += 1;
        }
    }

    const rows = application.nodes[application.tree.slot(list)].data.list.flat().row_count();

    try testing.expect(headings_kept > 0);
    try testing.expect(headings_kept < clip_groups.len);
    try testing.expectEqual(rows_expected + headings_kept, rows);

    stage.action = null;
    try stage.harness.key_press(try stage.search_object(popup_slot), .{ .key = .enter });
    stage.events_apply();

    const expected: Action = .{ .choice = .{ .voice_clip = .{
        .generation = snap.clips.generation,
        .index = first.?,
    } } };

    try testing.expectEqual(@as(?u8, null), application.windows[0].popup);
    try testing.expectEqual(@as(?Action, expected), stage.action);
}

test "card headers stay semibold while controls inside a card stay regular unless styled" {
    const stage = try Stage.create(.dark);
    defer stage.destroy();

    const snap = demo_snapshot();

    stage.model.snapshot_set(&snap);
    try stage.synchronize();
    try stage.harness.settle();

    const application = &stage.harness.application;
    const camera_card = stage.view.cards[@backingInt(Section.camera)];

    try testing.expectEqual(
        ghost.FontWeight.semi_bold,
        application.computed_style_of(camera_card).font.weight,
    );

    try testing.expectEqual(
        ghost.FontWeight.regular,
        application.computed_style_of(stage.view.camera_combo).font.weight,
    );

    try testing.expectEqual(
        ghost.FontWeight.medium,
        application.computed_style_of(stage.view.bg_segments[0]).font.weight,
    );

    try testing.expectEqual(
        ghost.FontWeight.semi_bold,
        application.computed_style_of(stage.view.bg_segments[1]).font.weight,
    );
}
