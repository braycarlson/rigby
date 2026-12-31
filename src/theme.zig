const std = @import("std");

const ghost = @import("ghost");

const assert = std.debug.assert;
const Color = ghost.Color;
const ColorScheme = ghost.ColorScheme;

pub const FontStorage = struct {
    faces: [face_count_max][]const u8,
    regular: [font_bytes_max]u8,
    semibold: [font_bytes_max]u8,
};

pub const Fonts = struct {
    faces: []const []const u8,
    regular: []const u8,
};

const SystemFont = struct {
    regular: []const u8,
    semibold: ?[]const u8,
};

pub const Palette = struct {
    fill: Color,
    ring: Color,
    text: Color,
};

pub const Tone = enum {
    busy,
    connected,
    failure,
    idle,
};

pub const Colors = struct {
    border: Color,
    control: Color,
    control_border: Color,
    control_hover: Color,
    control_press: Color,
    fill_disabled: Color,
    focus: Color,
    icon: Color,
    ink: Color,
    knob: Color,
    knob_disabled: Color,
    on_primary: Color,
    overlay: Color,
    page: Color,
    palette_busy: Palette,
    palette_connected: Palette,
    palette_failure: Palette,
    palette_idle: Palette,
    primary: Color,
    primary_hover: Color,
    primary_press: Color,
    recess: Color,
    scrim: Color,
    selected: Color,
    shadow: Color,
    stage: Color,
    surface: Color,
    text: Color,
    text_disabled: Color,
    text_muted: Color,
    text_soft: Color,
    text_strong: Color,
    track: Color,
    track_disabled: Color,
    track_hover: Color,
    track_press: Color,

    pub fn palette(colors: *const Colors, tone: Tone) Palette {
        assert(colors.page.alpha == 255);
        assert(colors.surface.alpha == 255);

        return switch (tone) {
            .busy => colors.palette_busy,
            .connected => colors.palette_connected,
            .failure => colors.palette_failure,
            .idle => colors.palette_idle,
        };
    }
};

pub const IconName = enum {
    background,
    brand,
    camera,
    camera_off,
    chevron_left,
    chevron_right,
    close,
    face,
    folder,
    microphone,
    moon,
    plus,
    react,
    settings,
    slash,
    speaker,
    sun,
    tune,
    voice,
};

pub const icon_svg_capacity: ghost.svg.Capacity = .{
    .nodes_max = 16,
    .properties_max = 64,
    .coordinates_max = 384,
    .text_bytes_max = 64,
    .pixels_max = 16,
};

pub const IconDocument = ghost.svg.DocumentType(icon_svg_capacity);

pub const Icons = struct {
    documents: [icon_count]IconDocument,
    icons: [icon_count]ghost.Icon,

    pub fn init(bundle: *Icons, scheme: ColorScheme) ghost.svg.Error!void {
        assert(@backingInt(scheme) <= @backingInt(ColorScheme.dark));
        assert(bundle.documents.len == icon_count);

        for (std.enums.values(IconName)) |name| {
            const index = @backingInt(name);

            try bundle.documents[index].parse(icon_source(name, scheme));

            bundle.icons[index] = .{ .vector = &bundle.documents[index].base };
        }
    }

    pub fn document(bundle: *const Icons, name: IconName) *const ghost.svg.Document {
        assert(@backingInt(name) < icon_count);
        assert(bundle.documents[@backingInt(name)].base.is_parsed());

        return &bundle.documents[@backingInt(name)].base;
    }

    pub fn icon(bundle: *const Icons, name: IconName) *const ghost.Icon {
        assert(@backingInt(name) < icon_count);
        assert(bundle.icons[@backingInt(name)].is_valid());

        return &bundle.icons[@backingInt(name)];
    }
};

pub const stylesheet_capacity = ghost.stylesheet.Capacity.of(
    stylesheet_source,
    .rules,
) catch |err| @compileError(@errorName(err));

pub const Stylesheet = ghost.StylesheetType(stylesheet_capacity);

const Tint = struct {
    base: Color,
    text: Color,
};

pub const font_bytes_max: u32 = 4 * 1024 * 1024;
pub const icon_count: u32 = @typeInfo(IconName).@"enum".field_names.len;
pub const scale_max: f32 = 4;
pub const scale_min: f32 = 1;
pub const card_gap: u32 = 14;
pub const card_padding: u32 = 18;
pub const card_title_gap: u32 = 14;
pub const control_height: u32 = 32;
pub const control_radius: u32 = 6;
pub const emoji_size_card: u32 = 24;
pub const emoji_size_picker: u32 = 32;
pub const header_gap: u32 = 16;
pub const header_height: u32 = 36;
pub const icon_size: u32 = 16;
pub const label_width: u32 = 120;
pub const mark_size: u32 = 28;
pub const meter_segments: u32 = 24;
pub const modal_padding: u32 = 22;
pub const page_height_min: u32 = 240;
pub const page_padding_column: u32 = 20;
pub const page_padding_row: u32 = 16;
pub const row_gap: u32 = 10;
pub const row_height: u32 = 32;
pub const sidebar_gap: u32 = 20;
pub const slider_value_width: u32 = 54;
pub const stage_radius: u32 = 12;
pub const swatch_gap: u32 = 10;
pub const swatch_ring_gap: u32 = 2;
pub const swatch_ring_width: u32 = 2;
pub const swatch_size: u32 = 24;
pub const tile_arrow_width: u32 = 28;
pub const tile_gap: u32 = 10;
pub const tile_label_height: u32 = 18;
pub const toast_padding: u32 = 14;
pub const widget_extent_max: u32 = 16384;
pub const accent = Color.rgb(0x3584e4);
pub const accent_focus = Color.rgb(0x62a0ea);
pub const accent_hover = Color.rgb(0x4a92e8);
pub const accent_light = Color.rgb(0x1c71d8);
pub const accent_light_hover = Color.rgb(0x2c7ee0);
pub const accent_light_press = Color.rgb(0x1760ba);
pub const accent_press = Color.rgb(0x2874d4);
pub const black = Color.rgb(0x000000);
pub const night = Color.rgb(0x18181b);
pub const night_border = Color.rgb(0x323238);
pub const night_control = Color.rgb(0x35353a);
pub const night_control_border = Color.rgb(0x414147);
pub const night_control_hover = Color.rgb(0x3e3e44);
pub const night_control_press = Color.rgb(0x4d4d54);
pub const night_fill_disabled = Color.rgb(0x34343a);
pub const night_header = Color.rgb(0x1e1e22);
pub const night_icon = Color.rgb(0xdeddda);
pub const night_knob_disabled = Color.rgb(0x7c7c84);
pub const night_overlay = Color.rgb(0x222226);
pub const night_recess = Color.rgb(0x141417);
pub const night_selected = Color.rgb(0x34343a);
pub const night_stage = Color.rgb(0x101013);
pub const night_surface = Color.rgb(0x222226);
pub const night_surface_high = Color.rgb(0x2a2a2f);
pub const night_surface_low = Color.rgb(0x1f1f23);
pub const night_text = Color.rgb(0xf2f2f4);
pub const night_text_disabled = Color.rgb(0x77767b);
pub const night_text_muted = Color.rgb(0xa4a4ac);
pub const night_text_soft = Color.rgb(0xd5d5da);
pub const night_text_strong = Color.rgb(0xffffff);
pub const night_track = Color.rgb(0x36363c);
pub const night_track_disabled = Color.rgb(0x2a2a2f);
pub const night_track_hover = Color.rgb(0x414148);
pub const night_track_press = Color.rgb(0x4e4e56);
pub const day = Color.rgb(0xfafafb);
pub const day_border = Color.rgb(0xd8d8dc);
pub const day_control = Color.rgb(0xebebed);
pub const day_control_border = Color.rgb(0xd0d0d6);
pub const day_control_hover = Color.rgb(0xe1e1e5);
pub const day_control_press = Color.rgb(0xd4d4da);
pub const day_fill_disabled = Color.rgb(0xc8c8ce);
pub const day_icon = Color.rgb(0x2e2e33);
pub const day_knob_disabled = Color.rgb(0xf3f3f6);
pub const day_recess = Color.rgb(0xebebed);
pub const day_shadow = Color.rgb(0x000006);
pub const day_stage = Color.rgb(0xe4e4e8);
pub const day_text = Color.rgb(0x2e2e33);
pub const day_text_disabled = Color.rgb(0x9a9996);
pub const day_text_muted = Color.rgb(0x5e5e66);
pub const day_text_soft = Color.rgb(0x4a4a52);
pub const day_text_strong = Color.rgb(0x000006);
pub const day_track = Color.rgb(0xdadbe1);
pub const day_track_disabled = Color.rgb(0xe9eaee);
pub const day_track_hover = Color.rgb(0xcfd0d7);
pub const day_track_press = Color.rgb(0xc4c5cd);
pub const signal_busy_dark = Color.rgb(0xf6d32d);
pub const signal_busy_light = Color.rgb(0x8a5a00);
pub const signal_failure_dark = Color.rgb(0xff7b63);
pub const signal_failure_light = Color.rgb(0xc01c28);
pub const signal_idle_dark = Color.rgb(0x9a9996);
pub const signal_idle_light = Color.rgb(0x77767b);
pub const signal_online_dark = Color.rgb(0x57e389);
pub const signal_online_light = Color.rgb(0x1b714a);
pub const white = Color.rgb(0xffffff);
const opacity_fill: u8 = 30;
const opacity_ring: u8 = 70;
const opacity_scrim_dark: u8 = 170;
const opacity_scrim_light: u8 = 110;
const opacity_shadow_dark: u8 = 150;
const opacity_shadow_light: u8 = 46;

const colors_dark: Colors = .{
    .border = night_border,
    .control = night_control,
    .control_border = night_control_border,
    .control_hover = night_control_hover,
    .control_press = night_control_press,
    .fill_disabled = night_fill_disabled,
    .focus = accent_focus,
    .icon = night_icon,
    .ink = white,
    .knob = white,
    .knob_disabled = night_knob_disabled,
    .on_primary = day_text_strong,
    .overlay = night_overlay,
    .page = night,
    .palette_busy = tint(.{ .base = signal_busy_dark, .text = signal_busy_dark }),
    .palette_connected = tint(.{ .base = signal_online_dark, .text = signal_online_dark }),
    .palette_failure = tint(.{ .base = signal_failure_dark, .text = signal_failure_dark }),
    .palette_idle = tint(.{ .base = signal_idle_dark, .text = night_text_muted }),
    .primary = accent,
    .primary_hover = accent_hover,
    .primary_press = accent_press,
    .recess = night_recess,
    .scrim = black.faded(opacity_scrim_dark),
    .selected = night_selected,
    .shadow = black.faded(opacity_shadow_dark),
    .stage = night_stage,
    .surface = night_surface,
    .text = night_text,
    .text_disabled = night_text_disabled,
    .text_muted = night_text_muted,
    .text_soft = night_text_soft,
    .text_strong = night_text_strong,
    .track = night_track,
    .track_disabled = night_track_disabled,
    .track_hover = night_track_hover,
    .track_press = night_track_press,
};

const colors_light: Colors = .{
    .border = day_border,
    .control = day_control,
    .control_border = day_control_border,
    .control_hover = day_control_hover,
    .control_press = day_control_press,
    .fill_disabled = day_fill_disabled,
    .focus = accent_light,
    .icon = day_icon,
    .ink = day_text_strong,
    .knob = white,
    .knob_disabled = day_knob_disabled,
    .on_primary = white,
    .overlay = white,
    .page = day,
    .palette_busy = tint(.{ .base = signal_busy_light, .text = signal_busy_light }),
    .palette_connected = tint(.{ .base = signal_online_light, .text = signal_online_light }),
    .palette_failure = tint(.{ .base = signal_failure_light, .text = signal_failure_light }),
    .palette_idle = tint(.{ .base = signal_idle_light, .text = day_text_muted }),
    .primary = accent_light,
    .primary_hover = accent_light_hover,
    .primary_press = accent_light_press,
    .recess = day_recess,
    .scrim = night.faded(opacity_scrim_light),
    .selected = white,
    .shadow = day_shadow.faded(opacity_shadow_light),
    .stage = day_stage,
    .surface = white,
    .text = day_text,
    .text_disabled = day_text_disabled,
    .text_muted = day_text_muted,
    .text_soft = day_text_soft,
    .text_strong = day_text_strong,
    .track = day_track,
    .track_disabled = day_track_disabled,
    .track_hover = day_track_hover,
    .track_press = day_track_press,
};

pub const palette_overrides: ghost.PaletteSchemes = .{
    .dark = .{
        .base = night_recess,
        .header = night_header,
        .surface = night_surface,
        .surface_high = night_surface_high,
        .surface_inverse = night_selected,
        .surface_low = night_surface_low,
        .tooltip = night_header,
        .window = night,
    },
};

pub const font_medium = @embedFile("font_medium");
pub const font_regular = @embedFile("font_regular");
pub const font_semibold = @embedFile("font_semibold");
pub const font_faces = [_][]const u8{ font_medium, font_semibold };

const face_count_max: u32 = 1;

const system_fonts = [_]SystemFont{
    .{ .regular = "/usr/share/fonts/adwaita-sans-fonts/AdwaitaSans-Regular.ttf", .semibold = null },
    .{ .regular = "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf", .semibold = null },
    .{ .regular = "/usr/share/fonts/google-noto-vf/NotoSans[wght].ttf", .semibold = null },
    .{ .regular = "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf", .semibold = null },
    .{ .regular = "/usr/share/fonts/noto/NotoSans-Regular.ttf", .semibold = null },
    .{ .regular = "/usr/share/fonts/google-noto/NotoSans-Regular.ttf", .semibold = null },
    .{ .regular = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", .semibold = null },
    .{ .regular = "/usr/share/fonts/TTF/DejaVuSans.ttf", .semibold = null },
    .{ .regular = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf", .semibold = null },
    .{
        .regular = "C:\\Windows\\Fonts\\segoeui.ttf",
        .semibold = "C:\\Windows\\Fonts\\seguisb.ttf",
    },
};

const stylesheet_rules =
    \\label[role="title"] {
    \\    font-size: 18px;
    \\    font-weight: 600;
    \\}
    \\label[role="modal_title"] {
    \\    font-size: 16px;
    \\    font-weight: 600;
    \\}
    \\label[role="value"] {
    \\    font-size: 14px;
    \\    font-weight: 600;
    \\}
    \\label[role="muted"] {
    \\    color: palette(placeholder-text);
    \\    font-weight: 500;
    \\}
    \\label[role="section"] {
    \\    font-weight: 600;
    \\}
    \\label[role="soft"] {
    \\    color: palette(placeholder-text);
    \\}
    \\card {
    \\    font-weight: 600;
    \\}
    \\card > * {
    \\    font-weight: 400;
    \\}
    \\box[role="segment_track"] {
    \\    background-color: palette(button);
    \\    border: 1px solid palette(mid);
    \\    border-radius: 8px;
    \\}
    \\button[role="segment"] {
    \\    background-color: transparent;
    \\    border: none;
    \\    border-radius: 6px;
    \\    color: palette(placeholder-text);
    \\    font-weight: 500;
    \\    padding: 4px 6px;
    \\}
    \\button[role="segment"]:hover {
    \\    color: palette(window-text);
    \\}
    \\button[role="segment_selected"] {
    \\    background-color: palette(base);
    \\    border: 1px solid palette(mid);
    \\    border-radius: 6px;
    \\    color: palette(window-text);
    \\    font-weight: 600;
    \\    padding: 4px 6px;
    \\}
    \\button[role="chip"] {
    \\    font-size: 11px;
    \\    padding: 2px 3px;
    \\}
    \\@media (prefers-color-scheme: dark) {
    \\    box[role="segment_track"] {
    \\        background-color: palette(window);
    \\    }
    \\    button[role="segment_selected"] {
    \\        background-color: palette(button);
    \\    }
    \\}
;

const stylesheet_emoji = std.fmt.comptimePrint(
    \\
    \\button[role="emoji_card"] {{
    \\    background-color: transparent;
    \\    border: none;
    \\    border-radius: {d}px;
    \\    icon-size: {d}px;
    \\    padding: 0px;
    \\}}
    \\button[role="emoji_card"]:hover {{
    \\    background-color: palette(button);
    \\}}
    \\button[role="emoji_picker"] {{
    \\    icon-size: {d}px;
    \\    padding: 0px;
    \\}}
, .{ control_radius, emoji_size_card, emoji_size_picker });

pub const stylesheet_source = stylesheet_rules ++ stylesheet_emoji;

const svg_open =
    "<svg xmlns='http://www.w3.org/2000/svg' width='32' height='32' viewBox='0 0 32 32'>";
const svg_close = "</svg>";

const SVGIcon = struct {
    body: []const u8,
    color_dark: []const u8,
    color_light: []const u8,
};

fn stroked_svg(comptime icon: SVGIcon, dark: bool) []const u8 {
    comptime assert(icon.color_dark.len == 7);
    comptime assert(icon.color_light.len == 7);
    comptime assert(icon.body.len > 0);

    const svg_dark = comptime svg_open ++
        "<g color='" ++ icon.color_dark ++ "' fill='none' stroke='" ++ icon.color_dark ++
        "' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'>" ++
        icon.body ++ "</g>" ++ svg_close;

    const svg_light = comptime svg_open ++
        "<g color='" ++ icon.color_light ++ "' fill='none' stroke='" ++ icon.color_light ++
        "' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'>" ++
        icon.body ++ "</g>" ++ svg_close;

    return if (dark) svg_dark else svg_light;
}

const body_background =
    "<rect x='3' y='5' width='26' height='22' rx='4'/>" ++
    "<path d='M7 22 L13 15 L17 19 L20 16 L25 22'/>" ++
    "<circle cx='21.5' cy='11.5' r='2' fill='currentColor' stroke='none'/>";

const body_camera =
    "<rect x='3' y='8' width='19' height='16' rx='4'/>" ++
    "<path d='M22 14 L29 10 L29 22 L22 18'/>";

const body_camera_off = body_camera ++ "<path d='M4 4 L28 28'/>";
const body_chevron_left = "<path d='M19 8 L11 16 L19 24'/>";
const body_chevron_right = "<path d='M13 8 L21 16 L13 24'/>";
const body_close = "<path d='M9 9 L23 23 M23 9 L9 23'/>";

const body_face =
    "<circle cx='16' cy='16' r='13'/>" ++
    "<path d='M11 12 L11 14 M21 12 L21 14 M10 20 L16 23 L22 20'/>";

const body_folder =
    "<path d='M3 7 L12 7 L15 10 L29 10 L29 26 L3 26 Z M3 14 L29 14'/>";

const body_microphone =
    "<rect x='11' y='3' width='10' height='16' rx='5'/>" ++
    "<path d='M6 13 L8 19 L12 23 L16 24 L20 23 L24 19 L26 13 M16 24 L16 29 M11 29 L21 29'/>";

const body_moon = "<path d='M25 18.5 A9.5 9.5 0 1 1 13.5 7 A8.5 8.5 0 0 0 25 18.5 Z'/>";
const body_plus = "<path d='M16 8 L16 24 M8 16 L24 16'/>";

const body_react =
    "<path d='M16 27 L6 17 L4 12 L5 8 L8 6 L12 6 L16 10 L20 6 L24 6 L27 8 L28 12 L26 17 Z'/>";

const body_settings =
    "<circle cx='16' cy='16' r='5'/>" ++
    "<path d='M14 6 L14 3 L18 3 L18 6 L21 8 L24 5 L27 8 L24 11 L26 14 L29 14 " ++
    "L29 18 L26 18 L24 21 L27 24 L24 27 L21 24 L18 26 L18 29 L14 29 L14 26 " ++
    "L11 24 L8 27 L5 24 L8 21 L6 18 L3 18 L3 14 L6 14 L8 11 L5 8 L8 5 L11 8 Z'/>";

const body_slash = "<path d='M9 23 L23 9'/>";

const body_speaker =
    "<path d='M4 12 L9 12 L15 6 L15 26 L9 20 L4 20 Z M20 11 L22 16 L20 21 M24 7 L27 16 L24 25'/>";

const body_sun =
    "<circle cx='16' cy='16' r='5'/>" ++
    "<path d='M16 4 L16 7 M16 25 L16 28 M4 16 L7 16 M25 16 L28 16 " ++
    "M7.5 7.5 L9.6 9.6 M22.4 22.4 L24.5 24.5 M24.5 7.5 L22.4 9.6 M9.6 22.4 L7.5 24.5'/>";

const body_tune =
    "<circle cx='11' cy='24' r='4'/>" ++
    "<path d='M15 24 L15 4 L22 8 L25 13 L23 18'/>";

const body_voice =
    "<path d='M8 5 L8 27 M16 5 L16 27 M24 5 L24 27'/>" ++
    "<circle cx='8' cy='20' r='3' fill='none'/>" ++
    "<circle cx='16' cy='11' r='3' fill='none'/>" ++
    "<circle cx='24' cy='17' r='3' fill='none'/>";

const icon_ink_dark = "#deddda";
const icon_ink_light = "#2e2e33";

fn ink_svg(comptime body: []const u8, comptime dark: bool) []const u8 {
    comptime assert(body.len > 0);

    return stroked_svg(
        .{
            .body = body,
            .color_dark = icon_ink_dark,
            .color_light = icon_ink_light,
        },
        dark,
    );
}

fn icon_table(comptime dark: bool) std.EnumArray(IconName, []const u8) {
    return std.EnumArray(IconName, []const u8).init(.{
        .background = ink_svg(body_background, dark),
        .brand = @embedFile("mark"),
        .camera = ink_svg(body_camera, dark),
        .camera_off = stroked_svg(
            .{
                .body = body_camera_off,
                .color_dark = "#a4a4ac",
                .color_light = "#5e5e66",
            },
            dark,
        ),
        .chevron_left = ink_svg(body_chevron_left, dark),
        .chevron_right = ink_svg(body_chevron_right, dark),
        .close = stroked_svg(
            .{
                .body = body_close,
                .color_dark = "#c0bfbc",
                .color_light = "#4a4a52",
            },
            dark,
        ),
        .face = ink_svg(body_face, dark),
        .folder = ink_svg(body_folder, dark),
        .microphone = ink_svg(body_microphone, dark),
        .moon = ink_svg(body_moon, dark),
        .plus = ink_svg(body_plus, dark),
        .react = ink_svg(body_react, dark),
        .settings = ink_svg(body_settings, dark),
        .slash = ink_svg(body_slash, dark),
        .speaker = ink_svg(body_speaker, dark),
        .sun = ink_svg(body_sun, dark),
        .tune = ink_svg(body_tune, dark),
        .voice = ink_svg(body_voice, dark),
    });
}

const icon_sources_dark = icon_table(true);
const icon_sources_light = icon_table(false);

fn icon_source(name: IconName, scheme: ColorScheme) []const u8 {
    assert(@backingInt(name) < icon_count);
    assert(@backingInt(scheme) <= @backingInt(ColorScheme.dark));

    return switch (scheme) {
        .dark => icon_sources_dark.get(name),
        .light => icon_sources_light.get(name),
    };
}

comptime {
    assert(opacity_fill < opacity_ring);
    assert(opacity_scrim_light < opacity_scrim_dark);
    assert(opacity_shadow_light < opacity_shadow_dark);
    assert(swatch_size + 2 * (swatch_ring_gap + swatch_ring_width) <= row_height);
    assert(2 * (swatch_ring_gap + swatch_ring_width) < swatch_gap);
    assert(header_height + header_gap < page_height_min);
    assert(meter_segments > 1);
}

pub fn colors_of(scheme: ColorScheme) *const Colors {
    const result = switch (scheme) {
        .dark => &colors_dark,
        .light => &colors_light,
    };

    assert(result.page.alpha == 255);
    assert(result.surface.alpha == 255);

    return result;
}

pub fn pixels(scale: f32, logical: u32) u32 {
    assert(scale >= scale_min);
    assert(scale <= scale_max);
    assert(logical <= 1 << 16);

    const result: u32 = @intFromFloat(@round(@as(f32, @floatFromInt(logical)) * scale));

    assert(result >= logical);

    return result;
}

pub fn tone_of(tone: Tone) ghost.Tone {
    assert(@backingInt(tone) <= @backingInt(Tone.idle));
    assert(@typeInfo(Tone).@"enum".field_names.len == 4);

    return switch (tone) {
        .busy => .warning,
        .connected => .success,
        .failure => .critical,
        .idle => .neutral,
    };
}

fn tint(colors: Tint) Palette {
    assert(colors.base.alpha == 255);
    assert(colors.text.alpha == 255);

    const result: Palette = .{
        .fill = colors.base.faded(opacity_fill),
        .ring = colors.base.faded(opacity_ring),
        .text = colors.text,
    };

    assert(result.fill.alpha < result.ring.alpha);

    return result;
}

pub fn fonts_load(io: std.Io, storage: *FontStorage) Fonts {
    assert(storage.regular.len == font_bytes_max);
    assert(storage.semibold.len == font_bytes_max);

    for (system_fonts) |candidate| {
        const regular = font_read(io, candidate.regular, &storage.regular) orelse continue;

        if (candidate.semibold) |path| {
            if (font_read(io, path, &storage.semibold)) |semibold| {
                storage.faces[0] = semibold;

                return .{ .faces = &storage.faces, .regular = regular };
            }
        }

        return .{ .faces = &.{}, .regular = regular };
    }

    return .{ .faces = &font_faces, .regular = font_regular };
}

fn font_read(io: std.Io, path: []const u8, buffer: []u8) ?[]const u8 {
    assert(path.len > 0);
    assert(buffer.len == font_bytes_max);

    const bytes = font_file_read(io, path, buffer) catch |err| switch (err) {
        error.FontUnreadable => return null,
    };

    if (bytes.len == 0) return null;

    assert(bytes.len <= buffer.len);

    return bytes;
}

fn font_file_read(
    io: std.Io,
    path: []const u8,
    buffer: []u8,
) error{FontUnreadable}![]const u8 {
    assert(path.len > 0);
    assert(buffer.len == font_bytes_max);

    return std.Io.Dir.cwd().readFile(io, path, buffer) catch return error.FontUnreadable;
}

pub fn stylesheet_parse(sheet: *Stylesheet) ghost.stylesheet.Error!void {
    assert(stylesheet_source.len > 0);
    assert(stylesheet_capacity.rules_max > 0);

    try sheet.parse(stylesheet_source, .rules);
}

const testing = std.testing;

const Pair = struct {
    background: Color,
    foreground: Color,
};

fn contrast(pair: Pair) f64 {
    assert(pair.background.alpha == 255);
    assert(pair.foreground.alpha > 0);

    const shown = pair.foreground.over(&pair.background);
    const top = luminance(shown);
    const bottom = luminance(pair.background);
    const result = (@max(top, bottom) + 0.05) / (@min(top, bottom) + 0.05);

    assert(result >= 1);
    assert(result <= 21);

    return result;
}

fn luminance(color: Color) f64 {
    assert(color.alpha == 255);

    const weights = [3]f64{ 0.2126, 0.7152, 0.0722 };
    const values = [3]u8{ color.red, color.green, color.blue };
    var result: f64 = 0;

    for (weights, values) |weight, value| {
        const ratio = @as(f64, @floatFromInt(value)) / 255;

        const linear = if (ratio <= 0.03928) ratio / 12.92 else std.math.pow(
            f64,
            (ratio + 0.055) / 1.055,
            2.4,
        );

        result += weight * linear;
    }

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

test "the contrast measure gives 21 for black on white and 1 for a colour on itself" {
    try testing.expectApproxEqAbs(
        @as(f64, 21),
        contrast(.{ .background = white, .foreground = black }),
        0.01,
    );

    try testing.expectApproxEqAbs(
        @as(f64, 1),
        contrast(.{ .background = night, .foreground = night }),
        0.0001,
    );
}

test "each text colour meets WCAG AA on the surface it sits on in both schemes" {
    for (std.enums.values(ColorScheme)) |scheme| {
        const colors = colors_of(scheme);

        const pairs = [_]Pair{
            .{ .background = colors.page, .foreground = colors.text_strong },
            .{ .background = colors.surface, .foreground = colors.text },
            .{ .background = colors.surface, .foreground = colors.text_muted },
            .{ .background = colors.page, .foreground = colors.text_muted },
            .{ .background = colors.primary, .foreground = colors.on_primary },
            .{ .background = colors.control, .foreground = colors.text },
            .{ .background = colors.page, .foreground = colors.palette_connected.text },
            .{ .background = colors.page, .foreground = colors.palette_failure.text },
            .{ .background = colors.page, .foreground = colors.palette_busy.text },
            .{ .background = colors.overlay, .foreground = colors.text },
            .{ .background = colors.recess, .foreground = colors.text_muted },
            .{ .background = colors.selected, .foreground = colors.text_strong },
            .{ .background = colors.stage, .foreground = colors.text_muted },
        };

        for (pairs) |pair| {
            try testing.expect(contrast(pair) >= 4.5);
        }
    }
}

test "a control part keeps 3 to 1 against what it sits on in both schemes" {
    for (std.enums.values(ColorScheme)) |scheme| {
        const colors = colors_of(scheme);

        const pairs = [_]Pair{
            .{ .background = colors.surface, .foreground = colors.primary },
            .{ .background = colors.primary, .foreground = colors.knob },
            .{ .background = colors.overlay, .foreground = colors.focus },
            .{ .background = colors.surface, .foreground = colors.focus },
            .{ .background = colors.surface, .foreground = colors.icon },
        };

        for (pairs) |pair| {
            try testing.expect(contrast(pair) >= 3);
        }
    }
}

test "the dark scheme is darker than the light scheme on every neutral" {
    const dark = colors_of(.dark);
    const light = colors_of(.light);

    try testing.expect(luminance(dark.page) < luminance(light.page));
    try testing.expect(luminance(dark.surface) < luminance(light.surface));
    try testing.expect(luminance(dark.overlay) < luminance(light.overlay));
    try testing.expect(luminance(dark.stage) < luminance(light.stage));
    try testing.expect(luminance(dark.text) > luminance(light.text));
}

test "each neutral is opaque so a disabled control never shows what lies under it" {
    for (std.enums.values(ColorScheme)) |scheme| {
        const colors = colors_of(scheme);

        const opaque_colors = [_]Color{
            colors.fill_disabled,
            colors.knob,
            colors.knob_disabled,
            colors.track,
            colors.track_disabled,
            colors.text_disabled,
            colors.overlay,
            colors.recess,
            colors.selected,
            colors.stage,
        };

        for (opaque_colors) |color| {
            try testing.expectEqual(@as(u8, 255), color.alpha);
        }
    }
}

test "the stylesheet and every vector icon parse cleanly in both schemes" {
    const sheet = try testing.allocator.create(Stylesheet);
    defer testing.allocator.destroy(sheet);

    try stylesheet_parse(sheet);
    try testing.expect(sheet.base.counts.rules > 0);

    const icons = try testing.allocator.create(Icons);
    defer testing.allocator.destroy(icons);

    for (std.enums.values(ColorScheme)) |scheme| {
        try icons.init(scheme);
    }
}

test "fonts_load always yields a non-empty regular font" {
    const storage = try testing.allocator.create(FontStorage);
    defer testing.allocator.destroy(storage);

    const loaded = fonts_load(testing.io, storage);

    try testing.expect(loaded.regular.len > 0);
}
