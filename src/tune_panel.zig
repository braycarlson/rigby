const std = @import("std");

const ghost = @import("ghost");
const Tune = @import("melos").Tune;

const theme = @import("theme.zig");

const assert = std.debug.assert;
const Control = Tune.Control;
const Controls = Tune.Controls;
const Preset = Tune.Preset;
const Widget = ghost.Widget;

pub const Change = struct {
    control: Control,
    value: i32,
};

pub const Pick = union(enum) {
    change: Change,
    preset: Preset,
};

pub const View = struct {
    controls: Controls,
    key_text: []const u8,
};

pub const key_text_bytes_max: u32 = 32;

pub const note_names = [_][]const u8{
    "C",
    "C#",
    "D",
    "Eb",
    "E",
    "F",
    "F#",
    "G",
    "Ab",
    "A",
    "Bb",
    "B",
};

pub const key_entries = [_][]const u8{"Auto"} ++ note_names;

pub const preset_order = [_]Preset{
    .none,
    .natural,
    .hard_tune,
    .pop_star,
    .breathy,
    .double,
    .duet,
    .harmony,
    .chords,
    .choir,
    .opera,
    .deep_voice,
    .vocoder,
    .synth_chord,
    .arpeggio,
    .scale_run,
    .overdrive,
    .alien,
    .backwards,
};

const preset_names = std.EnumArray(Preset, []const u8).init(.{
    .alien = "Alien",
    .arpeggio = "Arpeggio",
    .backwards = "Backwards",
    .breathy = "Breathy",
    .choir = "Choir",
    .chords = "Chords",
    .deep_voice = "Deep voice",
    .double = "Double",
    .duet = "Duet",
    .hard_tune = "Hard tune",
    .harmony = "Harmony",
    .natural = "Natural",
    .none = "None",
    .opera = "Opera",
    .overdrive = "Overdrive",
    .pop_star = "Pop star",
    .scale_run = "Scale run",
    .synth_chord = "Synth chord",
    .vocoder = "Vocoder",
});

const preset_entries = entries: {
    var result: [preset_order.len + 1][]const u8 = undefined;

    for (preset_order, 0..) |preset, index| result[index] = preset_names.get(preset);

    result[preset_order.len] = "Custom";

    break :entries result;
};

pub const scale_names = [_][]const u8{
    "Chromatic",
    "Major",
    "Minor",
    "Harmonic minor",
    "Melodic minor",
    "Dorian",
    "Phrygian",
    "Lydian",
    "Mixolydian",
    "Locrian",
    "Major pentatonic",
    "Minor pentatonic",
    "Blues",
    "Whole tone",
    "Diminished",
    "Phrygian dominant",
    "Hungarian minor",
    "Double harmonic",
};

comptime {
    assert(note_names.len == 12);
    assert(key_entries.len == note_names.len + 1);
    assert(preset_order.len == @typeInfo(Preset).@"enum".field_names.len);
    assert(preset_order[0] == .none);
    assert(Tune.range_of(.correction_enabled).maximum == 1);
    assert(Tune.range_of(.correction_key).minimum == 0);
    assert(Tune.range_of(.correction_key).maximum == note_names.len - 1);
    assert(Tune.range_of(.correction_scale).minimum == 0);
    assert(Tune.range_of(.correction_scale).maximum == scale_names.len - 1);

    for (std.enums.values(Preset)) |preset| {
        assert(std.mem.findScalar(Preset, &preset_order, preset) != null);
    }
}

pub fn preset_index(controls: *const Controls) u32 {
    assert(controls.valid());
    assert(preset_order.len < preset_entries.len);

    const preset = Tune.preset_of(controls) orelse return preset_order.len;
    const result: u32 = @intCast(std.mem.findScalar(Preset, &preset_order, preset).?);

    assert(result < preset_order.len);

    return result;
}

pub fn PanelType(comptime Application: type) type {
    return struct {
        correction_toggle: Widget,
        key_combo: Widget,
        key_items: [key_entries.len][]const u8,
        key_text_bytes: [key_text_bytes_max]u8,
        key_text_count: u32,
        preset_combo: Widget,
        scale_combo: Widget,
        scale_row: Widget,

        const Panel = @This();

        pub fn init(panel: *Panel, application: *Application, card: Widget) !void {
            assert(application.tree.is_live(card));
            assert(preset_entries.len == preset_order.len + 1);

            panel.key_items = key_entries;
            panel.key_text_count = 0;

            const preset_row = try labelled_row(application, card, "Preset");

            panel.preset_combo = try combo_add(application, preset_row, &preset_entries);

            const correction_row = try labelled_row(application, card, "Correction");

            _ = try application.add(correction_row, .{ .spacer = .{ .stretch = 1 } });

            panel.correction_toggle = try application.add(correction_row, .{ .toggle_switch = .{
                .state = .unchecked,
            } });

            const key_row = try labelled_row(application, card, "Key");

            panel.key_combo = try combo_add(application, key_row, &panel.key_items);
            panel.scale_row = try labelled_row(application, card, "Scale");
            panel.scale_combo = try combo_add(application, panel.scale_row, &scale_names);

            assert(application.tree.is_live(panel.correction_toggle));
            assert(application.tree.is_live(panel.scale_combo));
        }

        pub fn synchronize(panel: *Panel, application: *Application, view: *const View) !void {
            assert(view.controls.valid());
            assert(view.key_text.len > 0);

            const correction = view.controls.correction;

            application.selection_set(panel.preset_combo, preset_index(&view.controls));

            application.check_state_set(
                panel.correction_toggle,
                if (correction.enabled) .checked else .unchecked,
            );

            try panel.synchronize_key(application, view);
            application.selection_set(panel.scale_combo, scale_index(&view.controls));

            application.visibility_set(
                panel.scale_row,
                if (correction.key_detection) .hidden else .visible,
            );
        }

        fn synchronize_key(panel: *Panel, application: *Application, view: *const View) !void {
            assert(view.key_text.len > 0);
            assert(view.key_text.len <= panel.key_text_bytes.len);

            const shown = panel.key_text_bytes[0..panel.key_text_count];

            if (!std.mem.eql(u8, shown, view.key_text)) {
                @memcpy(panel.key_text_bytes[0..view.key_text.len], view.key_text);
                panel.key_text_count = @intCast(view.key_text.len);
                panel.key_items[0] = panel.key_text_bytes[0..panel.key_text_count];

                try application.items_set(panel.key_combo, &panel.key_items);
            }

            const correction = view.controls.correction;
            const key: u32 = @backingInt(correction.key);
            const selected: u32 = if (correction.key_detection) 0 else key + 1;

            application.selection_set(panel.key_combo, selected);
        }

        pub fn handle(panel: *const Panel, event: ghost.Event) ?Pick {
            assert(panel.key_text_count <= key_text_bytes_max);
            assert(panel.key_items.len == key_entries.len);

            return switch (event) {
                .selection_changed => |selection| panel.handle_selection(selection),
                .toggled => |toggle| panel.handle_toggle(toggle),
                else => null,
            };
        }

        fn handle_selection(panel: *const Panel, selection: ghost.Event.Row) ?Pick {
            assert(selection.row < 1024);
            assert(preset_order.len < preset_entries.len);

            if (selection.widget == panel.key_combo) return key_pick(selection.row);

            if (selection.widget == panel.preset_combo) {
                if (selection.row >= preset_order.len) return null;

                return .{ .preset = preset_order[selection.row] };
            }

            if (selection.widget == panel.scale_combo) {
                if (selection.row >= scale_names.len) return null;

                return .{ .change = .{
                    .control = .correction_scale,
                    .value = @intCast(selection.row),
                } };
            }

            return null;
        }

        fn handle_toggle(panel: *const Panel, toggle: ghost.Event.Toggle) ?Pick {
            assert(@backingInt(toggle.state) <= 2);
            assert(panel.key_items.len == key_entries.len);

            if (toggle.widget != panel.correction_toggle) return null;

            return .{ .change = .{
                .control = .correction_enabled,
                .value = @intFromBool(toggle.state == .checked),
            } };
        }

        fn combo_add(
            application: *Application,
            row: Widget,
            items: []const []const u8,
        ) !Widget {
            assert(application.tree.is_live(row));
            assert(items.len > 1);

            const combo = try application.add(row, .{ .combo_box = .{
                .items = items,
                .search = .{},
                .selected = 0,
            } });

            application.stretch_set(combo, 1);

            return combo;
        }

        fn labelled_row(application: *Application, parent: Widget, caption: []const u8) !Widget {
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
    };
}

fn key_pick(row: u32) ?Pick {
    assert(key_entries.len == note_names.len + 1);
    assert(row < 1024);

    if (row == 0) return .{ .change = .{ .control = .correction_key_detection, .value = 1 } };
    if (row >= key_entries.len) return null;

    return .{ .change = .{ .control = .correction_key, .value = @intCast(row - 1) } };
}

fn scale_index(controls: *const Controls) u32 {
    assert(controls.valid());
    assert(Tune.range_of(.correction_scale).minimum == 0);

    const result: u32 = @intCast(controls.get(.correction_scale));

    assert(result < scale_names.len);

    return result;
}

const testing = std.testing;

const test_capacity: ghost.Capacity = .{
    .height_max = 900,
    .svg_layers_max = 2,
    .widgets_max = 256,
    .width_max = 1280,
    .windows_max = 4,
};

const Harness = ghost.HarnessType(test_capacity);
const TestPanel = PanelType(Harness.Application);

const Bench = struct {
    font_storage: theme.FontStorage,
    harness: Harness,
    panel: TestPanel,
    picked: ?Pick,
    sheet: theme.Stylesheet,
    view: View,
    window: Widget,

    fn open(bench: *Bench) !void {
        assert(Controls.neutral.valid());
        assert(test_capacity.widgets_max >= 64);

        bench.picked = null;

        const fonts = theme.fonts_load(testing.io, &bench.font_storage);

        try bench.harness.init(.{
            .color_scheme = .dark,
            .font = fonts.regular,
            .font_faces = fonts.faces,
        });

        try theme.stylesheet_parse(&bench.sheet);

        const app = &bench.harness.application;

        bench.window = try app.window_open(.{
            .application = "rigby",
            .height = 900,
            .title = "rigby",
            .width = 1280,
        });

        app.stylesheet_set(bench.window, &bench.sheet.base);

        const body = try app.add(bench.window, .{ .box = .{
            .margins = ghost.Margins.uniform(20),
            .orientation = .vertical,
            .spacing = theme.row_gap,
        } });

        try bench.panel.init(app, body);

        bench.view = .{ .controls = .neutral, .key_text = "Auto" };

        try bench.refresh();
    }

    fn close(bench: *Bench) void {
        assert(bench.view.controls.valid());
        assert(bench.harness.application.tree.is_live(bench.window));

        bench.harness.deinit();
    }

    fn refresh(bench: *Bench) !void {
        const app = &bench.harness.application;

        assert(bench.view.controls.valid());
        assert(app.tree.is_live(bench.panel.preset_combo));

        try bench.panel.synchronize(app, &bench.view);
        try bench.harness.dispatch();
    }

    fn select(bench: *Bench, widget: Widget, row: u32) void {
        assert(bench.harness.application.tree.is_live(widget));
        assert(row < 1024);

        const event: ghost.Event = .{ .selection_changed = .{ .row = row, .widget = widget } };

        bench.picked = bench.panel.handle(event);
    }

    fn apply(bench: *Bench) !Change {
        const picked = bench.picked orelse return error.TestUnexpectedResult;

        assert(bench.view.controls.valid());

        if (picked != .change) return error.TestUnexpectedResult;

        bench.view.controls.set(picked.change.control, picked.change.value);
        try bench.refresh();

        return picked.change;
    }

    fn click(bench: *Bench, target: Widget) !void {
        const app = &bench.harness.application;

        assert(app.tree.is_live(target));
        assert(bench.view.controls.valid());

        const slot = app.nodes[app.tree.slot(target)].window;
        const rect = app.rect_of(target);

        const point: ghost.Point = .{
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

        try bench.harness.dispatch();

        bench.picked = null;

        for (bench.harness.events()) |event| {
            if (bench.panel.handle(event)) |pick| bench.picked = pick;
        }
    }
};

test "the card turns correction on and hides the scale while the key is found" {
    const bench = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(bench);

    try bench.open();
    defer bench.close();

    const app = &bench.harness.application;

    try bench.click(bench.panel.correction_toggle);

    const turned = try bench.apply();

    try testing.expectEqual(Control.correction_enabled, turned.control);
    try testing.expectEqual(@as(i32, 1), turned.value);
    try testing.expect(app.check_state_of(bench.panel.correction_toggle) == .checked);
    try testing.expect(app.rect_of(bench.panel.scale_row).height > 0);

    bench.view.controls = Tune.controls_of(.natural, Tune.setup_of(&Controls.neutral));

    try testing.expect(bench.view.controls.correction.key_detection);

    try bench.refresh();
    try testing.expectEqual(@as(i32, 0), app.rect_of(bench.panel.scale_row).height);
}

test "the preset menu sends the preset it shows, and shows Custom once a setting moves" {
    const bench = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(bench);

    try bench.open();
    defer bench.close();

    const setup = Tune.setup_of(&Controls.neutral);

    try testing.expectEqual(@as(u32, 0), preset_index(&bench.view.controls));

    for (preset_order, 0..) |preset, index| {
        const controls = Tune.controls_of(preset, setup);

        try testing.expectEqual(@as(u32, @intCast(index)), preset_index(&controls));
        try testing.expectEqualStrings(preset_names.get(preset), preset_entries[index]);
    }

    const choir: u32 = @intCast(std.mem.findScalar(Preset, &preset_order, .choir).?);

    bench.select(bench.panel.preset_combo, choir);

    const picked = bench.picked orelse return error.TestUnexpectedResult;

    try testing.expectEqual(Preset.choir, picked.preset);

    bench.view.controls = Tune.controls_of(.choir, setup);

    const app = &bench.harness.application;

    try bench.refresh();
    try testing.expectEqual(@as(?u32, choir), app.selection_of(bench.panel.preset_combo));

    const level = bench.view.controls.choir.level_percent;

    bench.view.controls.choir.level_percent = (level + 5) % 100;

    try bench.refresh();
    try testing.expectEqual(@as(u32, preset_order.len), preset_index(&bench.view.controls));

    try testing.expectEqual(
        @as(?u32, preset_order.len),
        app.selection_of(bench.panel.preset_combo),
    );

    bench.select(bench.panel.preset_combo, preset_order.len);

    try testing.expect(bench.picked == null);
}

test "the key menu sends Auto or the key it shows, and the scale menu the scale it shows" {
    const bench = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(bench);

    try bench.open();
    defer bench.close();

    const app = &bench.harness.application;

    for (1..key_entries.len) |row| {
        bench.select(bench.panel.key_combo, @intCast(row));

        const change = try bench.apply();

        try testing.expectEqual(Control.correction_key, change.control);
        try testing.expectEqualStrings(note_names[@intCast(change.value)], key_entries[row]);
        try testing.expectEqual(@as(?u32, @intCast(row)), app.selection_of(bench.panel.key_combo));
    }

    bench.select(bench.panel.key_combo, 0);

    const automatic = try bench.apply();

    try testing.expectEqual(Control.correction_key_detection, automatic.control);
    try testing.expectEqual(@as(i32, 1), automatic.value);
    try testing.expectEqual(@as(?u32, 0), app.selection_of(bench.panel.key_combo));

    bench.view.controls.correction.key_detection = false;

    for (0..scale_names.len) |row| {
        bench.select(bench.panel.scale_combo, @intCast(row));

        const change = try bench.apply();
        const shown = app.selection_of(bench.panel.scale_combo);

        try testing.expectEqual(Control.correction_scale, change.control);
        try testing.expectEqual(@as(?u32, @intCast(row)), shown);
    }

    bench.select(bench.panel.key_combo, key_entries.len);

    try testing.expect(bench.picked == null);

    bench.select(bench.panel.scale_combo, scale_names.len);

    try testing.expect(bench.picked == null);
}

test "the detected key names the Auto entry and the widgets fit the capacity" {
    const bench = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(bench);

    try bench.open();
    defer bench.close();

    try testing.expectEqualStrings("Auto", bench.panel.key_items[0]);

    bench.view.key_text = "Auto · A minor";

    const app = &bench.harness.application;

    try bench.refresh();
    try testing.expectEqualStrings("Auto · A minor", bench.panel.key_items[0]);
    try testing.expectEqualStrings("C", bench.panel.key_items[1]);
    try testing.expect(app.tree.count < test_capacity.widgets_max);
}
