const std = @import("std");

const ghost = @import("ghost");

const Emoji = @import("emoji.zig");
const Hand = @import("hand.zig");
const model_module = @import("model.zig");
const Reactions = @import("reactions.zig");
const settings_module = @import("settings.zig");
const state = @import("screen_state.zig");
const theme = @import("theme.zig");

const assert = std.debug.assert;
const Action = state.Action;
const ColorScheme = ghost.ColorScheme;
const Command = ghost.display_list.Command;
const Modal = state.Modal;
const Model = state.Model;
const PaletteTarget = settings_module.PaletteTarget;
const Widget = ghost.Widget;

const model_count: u32 = @typeInfo(model_module.Model).@"enum".field_names.len;
const react_cell_gap: i32 = 4;
const react_cell_side: i32 = 44;
const react_columns: i32 = 8;
const reaction_count: u32 = @typeInfo(Reactions.Kind).@"enum".field_names.len;
const style_swatch_width: i32 = 276;

const react_dialog_width: i32 = react_columns * react_cell_side +
    (react_columns - 1) * react_cell_gap + 2 * @as(i32, theme.modal_padding);

const role_emoji_picker = [_]ghost.Attribute{.{ .name = "role", .value = "emoji_picker" }};
const role_modal_title = [_]ghost.Attribute{.{ .name = "role", .value = "modal_title" }};
const role_muted = [_]ghost.Attribute{.{ .name = "role", .value = "muted" }};
const role_segment = [_]ghost.Attribute{.{ .name = "role", .value = "segment" }};

const role_segment_selected = [_]ghost.Attribute{
    .{ .name = "role", .value = "segment_selected" },
};

const role_segment_track = [_]ghost.Attribute{.{ .name = "role", .value = "segment_track" }};
const role_soft = [_]ghost.Attribute{.{ .name = "role", .value = "soft" }};

pub fn ModalsType(comptime Application: type) type {
    return struct {
        active: Modal,
        appearance_segments: [state.appearances.len]Widget,
        clip_folder_change: Widget,
        clip_folder_open: Widget,
        clothes_commands: [state.swatch_commands_max]Command,
        clothes_row: Widget,
        clothes_swatches: Widget,
        color_brightness: Widget,
        color_brightness_buffer: [8]u8,
        color_brightness_value: Widget,
        color_dialog: Widget,
        color_done: Widget,
        color_favorite: Widget,
        color_hex: Widget,
        color_hex_buffer: [8]u8,
        color_preview: Widget,
        color_preview_commands: [2]Command,
        color_wheel: Widget,
        color_wheel_commands: [state.wheel_commands_max]Command,
        color_wheel_gradients: state.WheelGradients,
        default_microphone: Widget,
        default_speaker: Widget,
        delete_cancel: Widget,
        delete_confirm: Widget,
        delete_dialog: Widget,
        delete_name: Widget,
        glasses_combo: Widget,
        hair_commands: [state.swatch_commands_max]Command,
        hair_row: Widget,
        hair_swatches: Widget,
        hat_combo: Widget,
        lips_commands: [state.swatch_commands_max]Command,
        lips_swatches: Widget,
        model_buttons: [model_count]Widget,
        model_note_buffers: [model_count][state.model_note_bytes_max]u8,
        model_notes: [model_count]Widget,
        model_progress: [model_count]Widget,
        performance_overlay: Widget,
        react_buttons: [Emoji.name_count]Widget,
        react_dialog: Widget,
        react_done: Widget,
        reaction_combos: [reaction_count]Widget,
        reaction_menus: [reaction_count]state.TriggerMenu,
        reactions_dialog: Widget,
        reactions_done: Widget,
        reactions_teach: Widget,
        save_cancel: Widget,
        save_confirm: Widget,
        save_dialog: Widget,
        save_field: Widget,
        save_field_buffer: [settings_module.name_bytes_max]u8,
        settings_dialog: Widget,
        settings_done: Widget,
        settings_stack: Widget,
        settings_tabs: [state.settings_tabs.len]Widget,
        style_dialog: Widget,
        style_done: Widget,
        swatch_widths: std.EnumArray(PaletteTarget, i32),
        teach_back: Widget,
        teach_dialog: Widget,
        teach_progress: Widget,
        teach_record: Widget,
        teach_slots: [Hand.Gesture.slot_count]Widget,
        teach_status: Widget,

        const Modals = @This();

        const ConfirmLabels = struct {
            cancel: []const u8,
            confirm: []const u8,
            variant: ghost.ButtonVariant = .filled,
        };

        const SliderRequest = struct {
            label: []const u8,
            maximum: i32,
            minimum: i32,
            step: i32,
        };

        const SwatchStrip = struct {
            commands: *[state.swatch_commands_max]Command,
            widget: Widget,
        };

        const SwatchesPaint = struct {
            scheme: ColorScheme,
            target: PaletteTarget,
        };

        pub fn init(modals: *Modals, application: *Application, window: Widget) !void {
            assert(application.tree.is_live(window));
            assert(model_count > 0);

            modals.active = .none;
            modals.swatch_widths = .initFill(style_swatch_width);
            @memset(&modals.color_hex_buffer, 0);
            @memset(&modals.save_field_buffer, 0);

            try modals.build_save(application, window);
            try modals.build_delete(application, window);
            try modals.build_settings(application, window);
            try modals.build_color(application, window);
            try modals.build_style(application, window);
            try modals.build_react(application, window);
            try modals.build_reactions(application, window);
            try modals.build_teach(application, window);
        }

        fn build_save(modals: *Modals, application: *Application, window: Widget) !void {
            assert(application.tree.is_live(window));
            assert(settings_module.name_bytes_max > 0);

            modals.save_dialog = try dialog_add(
                application,
                window,
                "Save profile",
                state.modal_width,
            );

            modals.save_field = try application.add(modals.save_dialog, .{ .text_field = .{
                .buffer = &modals.save_field_buffer,
                .length_max = settings_module.name_bytes_max,
                .placeholder = "Profile name",
            } });

            const buttons = try confirm_row(
                application,
                modals.save_dialog,
                &.{ .cancel = "Cancel", .confirm = "Save" },
            );

            modals.save_cancel = buttons[0];
            modals.save_confirm = buttons[1];
        }

        fn build_delete(modals: *Modals, application: *Application, window: Widget) !void {
            assert(application.tree.is_live(window));
            assert(state.action_button_width > 0);

            modals.delete_dialog = try dialog_add(
                application,
                window,
                "Delete profile",
                state.modal_width,
            );

            modals.delete_name = try application.add(modals.delete_dialog, .{ .label = .{
                .text = "",
            } });

            try application.properties_set(modals.delete_name, &role_soft);

            const buttons = try confirm_row(
                application,
                modals.delete_dialog,
                &.{ .cancel = "Cancel", .confirm = "Delete", .variant = .destructive },
            );

            modals.delete_cancel = buttons[0];
            modals.delete_confirm = buttons[1];
        }

        fn build_settings(modals: *Modals, application: *Application, window: Widget) !void {
            assert(application.tree.is_live(window));
            assert(state.settings_tabs.len == 2);

            modals.settings_dialog = try dialog_add(
                application,
                window,
                "Settings",
                state.modal_width,
            );

            const tabs = try application.add(modals.settings_dialog, .{ .box = .{
                .margins = ghost.Margins.uniform(3),
                .orientation = .horizontal,
                .spacing = 2,
            } });

            try application.properties_set(tabs, &role_segment_track);

            for (state.settings_tabs, 0..) |name, index| {
                const button = try application.add(tabs, .{ .button = .{
                    .size = .small,
                    .text = name,
                } });

                try application.properties_set(
                    button,
                    if (index == 0) &role_segment_selected else &role_segment,
                );

                application.stretch_set(button, 1);
                modals.settings_tabs[index] = button;
            }

            modals.settings_stack = try application.add(modals.settings_dialog, .{ .stack = .{
                .current = 0,
            } });

            try modals.build_settings_general(application);
            try modals.build_settings_models(application);

            modals.settings_done = try done_row(application, modals.settings_dialog);
        }

        fn build_settings_general(modals: *Modals, application: *Application) !void {
            assert(theme.row_gap > 0);
            assert(state.action_button_width > 0);

            const page = try application.add(modals.settings_stack, .{ .box = .{
                .orientation = .vertical,
                .spacing = theme.row_gap,
            } });

            modals.default_microphone = try toggle_row(application, page, "Default microphone");
            modals.default_speaker = try toggle_row(application, page, "Default speaker");
            modals.performance_overlay = try toggle_row(application, page, "Performance overlay");

            try modals.build_appearance_row(application, page);

            const folder_row = try labelled_row(application, page, "Clip folder");
            _ = try application.add(folder_row, .{ .spacer = .{ .stretch = 1 } });

            modals.clip_folder_change = try application.add(folder_row, .{ .button = .{
                .text = "Change",
            } });

            modals.clip_folder_open = try application.add(folder_row, .{ .button = .{
                .text = "Open",
            } });

            application.size_minimum_set(modals.clip_folder_change, .{
                .height = theme.control_height,
                .width = state.action_button_width,
            });

            application.size_minimum_set(modals.clip_folder_open, .{
                .height = theme.control_height,
                .width = state.action_button_width,
            });

            _ = try application.add(page, .{ .spacer = .{ .stretch = 1 } });
        }

        fn build_appearance_row(modals: *Modals, application: *Application, page: Widget) !void {
            assert(application.tree.is_live(page));
            assert(state.appearances.len == 3);

            const row = try labelled_row(application, page, "Appearance");

            const track = try application.add(row, .{ .box = .{
                .margins = ghost.Margins.uniform(3),
                .orientation = .horizontal,
                .spacing = 2,
            } });

            try application.properties_set(track, &role_segment_track);
            application.stretch_set(track, 1);

            for (state.appearances, 0..) |name, index| {
                const button = try application.add(track, .{ .button = .{
                    .size = .small,
                    .text = name,
                } });

                try application.properties_set(
                    button,
                    if (index == 0) &role_segment_selected else &role_segment,
                );

                application.stretch_set(button, 1);
                modals.appearance_segments[index] = button;
            }
        }

        fn build_settings_models(modals: *Modals, application: *Application) !void {
            assert(model_count > 0);
            assert(theme.row_gap > 0);

            const page = try application.add(modals.settings_stack, .{ .box = .{
                .orientation = .vertical,
                .spacing = theme.row_gap,
            } });

            for (std.enums.values(model_module.Model), 0..) |entry, index| {
                const row = try application.add(page, .{ .box = .{
                    .orientation = .horizontal,
                    .spacing = theme.row_gap,
                } });

                _ = try application.add(row, .{ .label = .{ .text = entry.label() } });

                const note = try application.add(row, .{ .label = .{
                    .alignment = .end,
                    .text = "",
                } });

                try application.properties_set(note, &role_muted);
                application.stretch_set(note, 1);

                const progress = try application.add(row, .{ .progress_bar = .{
                    .maximum = 1000,
                    .minimum = 0,
                    .value = 0,
                } });

                application.stretch_set(progress, 1);
                application.visibility_set(progress, .hidden);

                const button = try application.add(row, .{ .button = .{ .text = "Install" } });

                application.size_minimum_set(button, .{
                    .height = theme.control_height,
                    .width = state.action_button_width,
                });

                modals.model_notes[index] = note;
                modals.model_progress[index] = progress;
                modals.model_buttons[index] = button;
            }
        }

        fn build_color(modals: *Modals, application: *Application, window: Widget) !void {
            assert(application.tree.is_live(window));
            assert(state.wheel_side <= state.modal_width - 2 * theme.modal_padding);

            modals.color_dialog = try dialog_add(
                application,
                window,
                "Custom color",
                state.modal_width,
            );

            const wheel_row = try application.add(modals.color_dialog, .{ .box = .{
                .orientation = .horizontal,
                .spacing = 0,
            } });

            _ = try application.add(wheel_row, .{ .spacer = .{ .stretch = 1 } });

            modals.color_wheel = try application.add(wheel_row, .{ .drawing_area = .{
                .keys = .reported,
                .size = .{ .height = state.wheel_side, .width = state.wheel_side },
            } });

            _ = try application.add(wheel_row, .{ .spacer = .{ .stretch = 1 } });

            application.cursor_set(modals.color_wheel, .crosshair);
            try application.accessible_name_set(modals.color_wheel, "Hue and saturation");

            const brightness = try slider_row(application, modals.color_dialog, &.{
                .label = "Brightness",
                .maximum = state.percent_maximum,
                .minimum = 0,
                .step = 1,
            });

            modals.color_brightness = brightness[0];
            modals.color_brightness_value = brightness[1];

            const hex_row = try labelled_row(application, modals.color_dialog, "Hex");

            modals.color_hex = try application.add(hex_row, .{ .text_field = .{
                .buffer = &modals.color_hex_buffer,
                .length_max = 7,
                .placeholder = "#RRGGBB",
            } });

            application.stretch_set(modals.color_hex, 1);

            modals.color_preview = try application.add(hex_row, .{ .drawing_area = .{
                .size = .{ .height = theme.row_height, .width = theme.row_height },
            } });

            modals.color_favorite = try toggle_row(application, modals.color_dialog, "Favorite");
            modals.color_done = try done_row(application, modals.color_dialog);
        }

        fn build_style(modals: *Modals, application: *Application, window: Widget) !void {
            assert(application.tree.is_live(window));
            assert(state.glasses.len == 4);

            modals.style_dialog = try dialog_add(application, window, "Style", state.modal_width);

            const glasses_row = try labelled_row(application, modals.style_dialog, "Glasses");

            modals.glasses_combo = try application.add(glasses_row, .{ .combo_box = .{
                .items = &state.glasses,
                .selected = 0,
            } });

            application.stretch_set(modals.glasses_combo, 1);

            const hat_row = try labelled_row(application, modals.style_dialog, "Hat");

            modals.hat_combo = try application.add(hat_row, .{ .combo_box = .{
                .items = &state.hats,
                .selected = 0,
            } });

            application.stretch_set(modals.hat_combo, 1);

            const lips = try swatch_row_add(application, modals.style_dialog, "Lips");
            const hair = try swatch_row_add(application, modals.style_dialog, "Hair");
            const clothes = try swatch_row_add(application, modals.style_dialog, "Clothes");

            modals.lips_swatches = lips[1];
            modals.hair_row = hair[0];
            modals.hair_swatches = hair[1];
            modals.clothes_row = clothes[0];
            modals.clothes_swatches = clothes[1];
            modals.style_done = try done_row(application, modals.style_dialog);
        }

        fn build_react(modals: *Modals, application: *Application, window: Widget) !void {
            assert(application.tree.is_live(window));
            assert(Emoji.name_count == 32);

            modals.react_dialog = try dialog_add(application, window, "React", react_dialog_width);

            const grid = try application.add(modals.react_dialog, .{ .grid = .{
                .columns = react_columns,
                .spacing_horizontal = react_cell_gap,
                .spacing_vertical = react_cell_gap,
            } });

            for (0..Emoji.name_count) |index| {
                const button = try application.add(grid, .{ .button = .{ .text = "" } });

                application.size_minimum_set(button, .{
                    .height = react_cell_side,
                    .width = react_cell_side,
                });

                try application.properties_set(button, &role_emoji_picker);
                modals.react_buttons[index] = button;
            }

            modals.react_done = try done_row(application, modals.react_dialog);
        }

        fn build_reactions(modals: *Modals, application: *Application, window: Widget) !void {
            assert(application.tree.is_live(window));
            assert(reaction_count == 7);

            modals.reactions_dialog = try dialog_add(
                application,
                window,
                "Reactions",
                state.modal_width,
            );

            const empty_taught = [_]bool{ false, false, false };

            for (std.enums.values(Reactions.Kind), 0..) |kind, index| {
                modals.reaction_menus[index] = .of(&empty_taught, .none);

                const row = try labelled_row(
                    application,
                    modals.reactions_dialog,
                    state.reaction_labels.get(kind),
                );

                const menu = &modals.reaction_menus[index];

                const combo = try application.add(row, .{ .combo_box = .{
                    .items = menu.entries[0..menu.count],
                    .search = .{},
                    .selected = 0,
                } });

                application.stretch_set(combo, 1);
                modals.reaction_combos[index] = combo;
            }

            const teach_row = try labelled_row(
                application,
                modals.reactions_dialog,
                "Your gestures",
            );

            _ = try application.add(teach_row, .{ .spacer = .{ .stretch = 1 } });

            modals.reactions_teach = try application.add(teach_row, .{ .button = .{
                .text = "Teach",
            } });

            application.size_minimum_set(modals.reactions_teach, .{
                .height = theme.control_height,
                .width = state.action_button_width,
            });

            modals.reactions_done = try done_row(application, modals.reactions_dialog);
        }

        fn build_teach(modals: *Modals, application: *Application, window: Widget) !void {
            assert(application.tree.is_live(window));
            assert(Hand.Gesture.slot_count == 3);

            modals.teach_dialog = try dialog_add(
                application,
                window,
                "Teach a gesture",
                state.modal_width,
            );

            const slot_track = try application.add(modals.teach_dialog, .{ .box = .{
                .margins = ghost.Margins.uniform(3),
                .orientation = .horizontal,
                .spacing = 2,
            } });

            try application.properties_set(slot_track, &role_segment_track);

            for (state.gesture_labels, 0..) |name, index| {
                const button = try application.add(slot_track, .{ .button = .{
                    .size = .small,
                    .text = name,
                } });

                try application.properties_set(
                    button,
                    if (index == 0) &role_segment_selected else &role_segment,
                );

                application.stretch_set(button, 1);
                modals.teach_slots[index] = button;
            }

            modals.teach_status = try application.add(modals.teach_dialog, .{ .label = .{
                .text = "",
                .wrap = .word,
            } });

            try application.properties_set(modals.teach_status, &role_soft);

            modals.teach_progress = try application.add(modals.teach_dialog, .{ .progress_bar = .{
                .maximum = 1000,
                .minimum = 0,
                .value = 0,
            } });

            const buttons = try confirm_row(
                application,
                modals.teach_dialog,
                &.{ .cancel = "Back", .confirm = "Record" },
            );

            modals.teach_back = buttons[0];
            modals.teach_record = buttons[1];
        }

        pub fn emoji_icon_set(
            modals: *const Modals,
            application: *Application,
            name: Emoji.Name,
            icon: *const ghost.Icon,
        ) !void {
            assert(@backingInt(name) < Emoji.name_count);
            assert(icon.is_valid());

            for (state.react_picker, 0..) |entry, index| {
                if (entry == name) {
                    try application.icon_set(modals.react_buttons[index], icon);

                    return;
                }
            }
        }

        pub fn dialog_of(modals: *const Modals, modal: Modal) ?Widget {
            assert(@backingInt(modal) < std.enums.values(Modal).len);
            assert(modals.react_dialog != modals.save_dialog);

            return switch (modal) {
                .none => null,
                .color, .color_clothes, .color_hair, .color_lips => modals.color_dialog,
                .profile_delete => modals.delete_dialog,
                .profile_save => modals.save_dialog,
                .react => modals.react_dialog,
                .reactions => modals.reactions_dialog,
                .settings => modals.settings_dialog,
                .style => modals.style_dialog,
                .teach => modals.teach_dialog,
            };
        }

        pub fn synchronize(
            modals: *Modals,
            application: *Application,
            model: *const Model,
            scheme: ColorScheme,
        ) !void {
            assert(application.tree.is_live(modals.react_dialog));
            assert(@backingInt(scheme) <= @backingInt(ColorScheme.dark));

            if (modals.active != model.modal) {
                if (modals.dialog_of(modals.active)) |old| {
                    application.popover_close(old);
                }

                if (modals.dialog_of(model.modal)) |next| {
                    application.popover_open(next);
                }

                modals.active = model.modal;
            }

            switch (model.modal) {
                .none => {},
                .profile_save => try modals.synchronize_save(application, model),
                .profile_delete => try modals.synchronize_delete(application, model),
                .settings => try modals.synchronize_settings(application, model),
                .color, .color_clothes, .color_hair, .color_lips => {
                    try modals.synchronize_color(application, model, scheme);
                },
                .style => try modals.synchronize_style(application, model, scheme),
                .react => modals.synchronize_react(application, model),
                .reactions => try modals.synchronize_reactions(application, model),
                .teach => try modals.synchronize_teach(application, model),
            }
        }

        fn synchronize_save(modals: *Modals, application: *Application, model: *const Model) !void {
            assert(model.modal == .profile_save);
            assert(model.profile_name.count() <= settings_module.name_bytes_max);

            const wanted = model.profile_name.slice();

            if (!std.mem.eql(u8, application.text_of(modals.save_field), wanted)) {
                try application.text_set(modals.save_field, wanted);
            }

            application.availability_set(
                modals.save_confirm,
                if (wanted.len > 0) .enabled else .disabled,
            );
        }

        fn synchronize_delete(
            modals: *Modals,
            application: *Application,
            model: *const Model,
        ) !void {
            assert(model.modal == .profile_delete);
            assert(model.profile_index < model.labels.profile_count);

            const name = model.labels.profiles[model.profile_index];

            try application.text_set(modals.delete_name, name);
        }

        fn synchronize_settings(
            modals: *Modals,
            application: *Application,
            model: *const Model,
        ) !void {
            assert(model.modal == .settings);
            assert(@backingInt(model.settings_tab) < state.settings_tabs.len);

            const active: u32 = @backingInt(model.settings_tab);

            application.stack_current_set(modals.settings_stack, active);

            for (modals.settings_tabs, 0..) |button, index| {
                try application.properties_set(
                    button,
                    if (index == active) &role_segment_selected else &role_segment,
                );
            }

            const defaults = model.snapshot.defaults;

            application.check_state_set(
                modals.default_microphone,
                if (defaults.microphone) .checked else .unchecked,
            );

            application.availability_set(
                modals.default_speaker,
                if (model.snapshot.settings.speaker_noise_removal) .enabled else .disabled,
            );

            application.check_state_set(
                modals.default_speaker,
                if (defaults.speaker) .checked else .unchecked,
            );

            application.check_state_set(
                modals.performance_overlay,
                if (model.snapshot.performance_overlay) .checked else .unchecked,
            );

            const appearance: u32 = @backingInt(model.snapshot.appearance);

            for (modals.appearance_segments, 0..) |button, index| {
                try application.properties_set(
                    button,
                    if (index == appearance) &role_segment_selected else &role_segment,
                );
            }

            try modals.synchronize_models(application, model);
        }

        fn synchronize_models(
            modals: *Modals,
            application: *Application,
            model: *const Model,
        ) !void {
            assert(model.snapshot.model_progress <= 1000);
            assert(model_count > 0);

            const models = &model.snapshot.models;
            var busy = false;

            for (std.enums.values(model_module.Model)) |entry| {
                if (models.get(entry) == .installing) busy = true;
            }

            for (std.enums.values(model_module.Model), 0..) |entry, index| {
                try modals.synchronize_model_row(application, model, entry, index, busy);
            }
        }

        fn synchronize_model_row(
            modals: *Modals,
            application: *Application,
            model: *const Model,
            entry: model_module.Model,
            index: usize,
            busy: bool,
        ) !void {
            assert(index < model_count);
            assert(model.snapshot.model_progress <= 1000);

            const kind = model.snapshot.models.get(entry);
            const note = modals.model_notes[index];
            const progress = modals.model_progress[index];
            const button = modals.model_buttons[index];
            const buffer = &modals.model_note_buffers[index];

            if (kind == .system) {
                try application.text_set(note, state.model_note_text(buffer, entry, "Installed"));
                application.visibility_set(note, .visible);
                application.visibility_set(progress, .hidden);
                application.visibility_set(button, .hidden);

                return;
            }

            if (state.gpu_missing(model, entry)) {
                try application.text_set(note, state.gpu_missing_note);
                application.visibility_set(note, .visible);
                application.visibility_set(progress, .hidden);
                application.visibility_set(button, .hidden);

                return;
            }

            application.visibility_set(button, .visible);

            if (kind == .installing) {
                application.visibility_set(note, .hidden);
                application.visibility_set(progress, .visible);
                application.value_set(progress, model.snapshot.model_progress);
                try application.text_set(button, "Cancel");
                application.availability_set(button, .enabled);
                application.button_variant_set(button, .tonal);
            } else {
                var size_buffer: [8]u8 = undefined;
                const size_caption = state.size_text(&size_buffer, entry.download().bytes());

                try application.text_set(note, state.model_note_text(buffer, entry, size_caption));
                application.visibility_set(note, .visible);
                application.visibility_set(progress, .hidden);

                if (kind == .absent) {
                    try application.text_set(button, "Install");
                    application.availability_set(button, if (busy) .disabled else .enabled);
                    application.button_variant_set(button, .filled);
                } else {
                    try application.text_set(button, "Remove");
                    application.availability_set(button, .enabled);
                    application.button_variant_set(button, .tonal);
                }
            }
        }

        fn synchronize_color(
            modals: *Modals,
            application: *Application,
            model: *const Model,
            scheme: ColorScheme,
        ) !void {
            assert(model.picker.hue <= state.hue_maximum);
            assert(model.picker.brightness <= state.percent_maximum);

            const colors = theme.colors_of(scheme);
            const side: f32 = @floatFromInt(theme.row_height);

            modals.color_preview_commands = .{
                .{ .render_hints = .{ .antialiasing = true } },
                .{ .rounded_rectangle = .{
                    .box = .{ .column = 0, .height = side, .row = 0, .width = side },
                    .fill = .{ .color = state.swatch_of(model.picker.color) },
                    .pen = .{ .brush = .{ .color = colors.border }, .width = 1 },
                    .radius = @floatFromInt(theme.control_radius),
                } },
            };

            try application.commands_set(modals.color_preview, &modals.color_preview_commands);

            const wheel = state.wheel_commands(
                .{ .picker = &model.picker, .scheme = scheme, .wheel = state.wheel_of() },
                &modals.color_wheel_gradients,
                &modals.color_wheel_commands,
            );

            try application.commands_set(modals.color_wheel, wheel);

            const hex = model.picker.hex.slice();

            if (!std.mem.eql(u8, application.text_of(modals.color_hex), hex)) {
                try application.text_set(modals.color_hex, hex);
            }

            application.value_set(modals.color_brightness, @intCast(model.picker.brightness));

            const caption = std.mem.print(
                &modals.color_brightness_buffer,
                "{d}%",
                .{model.picker.brightness},
            ) catch |err| switch (err) {
                error.NoSpaceLeft => unreachable,
            };

            try application.text_set(modals.color_brightness_value, caption);

            modals.synchronize_favorite(application, model);
        }

        fn synchronize_favorite(
            modals: *const Modals,
            application: *Application,
            model: *const Model,
        ) void {
            assert(model.picker.color.len == 3);
            assert(application.tree.is_live(modals.color_favorite));

            const target = state.palette_target_of(model.modal).?;
            const palette = model.snapshot.palettes.getPtrConst(target);
            const favorite = palette.favorite(model.picker.color);
            const room = favorite or !palette.favorites.full();

            application.check_state_set(
                modals.color_favorite,
                if (favorite) .checked else .unchecked,
            );

            application.availability_set(
                modals.color_favorite,
                if (room) .enabled else .disabled,
            );
        }

        fn synchronize_style(
            modals: *Modals,
            application: *Application,
            model: *const Model,
            scheme: ColorScheme,
        ) !void {
            assert(model.modal == .style);
            assert(@backingInt(scheme) <= @backingInt(ColorScheme.dark));

            const settings = &model.snapshot.settings;
            const glasses_selected = state.glasses_index(settings.style.glasses);

            application.selection_set(modals.glasses_combo, glasses_selected);
            application.selection_set(modals.hat_combo, state.hat_index(settings.style.hat));

            const show_recolor = state.recolor_shown(model);

            application.visibility_set(modals.hair_row, if (show_recolor) .visible else .hidden);
            application.visibility_set(modals.clothes_row, if (show_recolor) .visible else .hidden);

            try modals.swatches_paint(application, model, .{ .scheme = scheme, .target = .lips });

            if (!show_recolor) return;

            for ([_]PaletteTarget{ .hair, .clothes }) |target| {
                const request: SwatchesPaint = .{ .scheme = scheme, .target = target };

                try modals.swatches_paint(application, model, request);
            }
        }

        fn swatches_paint(
            modals: *Modals,
            application: *Application,
            model: *const Model,
            request: SwatchesPaint,
        ) !void {
            assert(request.target != .background);
            assert(style_swatch_width > 0);

            const strip = modals.swatch_strip_of(request.target);
            const shown = model.snapshot.palettes.getPtrConst(request.target).shown();

            const commands = state.swatch_commands(
                &.{
                    .current = state.swatch_current(&model.snapshot.settings, request.target),
                    .has_none = true,
                    .hover = state.swatch_hover_of(model, request.target),
                    .scheme = request.scheme,
                    .shown = &shown,
                    .width = @floatFromInt(modals.swatch_widths.get(request.target)),
                },
                strip.commands,
            );

            try application.commands_set(strip.widget, commands);

            if (state.swatch_cursor_of(model, request.target)) |cursor| {
                application.cursor_set(strip.widget, cursor);
            } else {
                application.cursor_unset(strip.widget);
            }
        }

        fn swatch_strip_of(modals: *Modals, target: PaletteTarget) SwatchStrip {
            assert(target != .background);
            assert(state.swatch_commands_max > 0);

            return switch (target) {
                .background => unreachable,
                .clothes => .{
                    .commands = &modals.clothes_commands,
                    .widget = modals.clothes_swatches,
                },
                .hair => .{ .commands = &modals.hair_commands, .widget = modals.hair_swatches },
                .lips => .{ .commands = &modals.lips_commands, .widget = modals.lips_swatches },
            };
        }

        fn synchronize_react(
            modals: *const Modals,
            application: *Application,
            model: *const Model,
        ) void {
            assert(model.modal == .react);
            assert(modals.react_buttons.len == Emoji.name_count);

            const availability: ghost.Availability = if (model.snapshot.status == .live)
                .enabled
            else
                .disabled;

            for (modals.react_buttons) |button| {
                application.availability_set(button, availability);
            }
        }

        fn synchronize_reactions(
            modals: *Modals,
            application: *Application,
            model: *const Model,
        ) !void {
            assert(model.modal == .reactions);
            assert(reaction_count == 7);

            for (std.enums.values(Reactions.Kind), 0..) |kind, index| {
                const current = model.snapshot.settings.reactions.triggers.get(kind);
                const menu: state.TriggerMenu = .of(&model.snapshot.gestures_taught, current);
                const combo = modals.reaction_combos[index];

                if (!modals.reaction_menus[index].matches(menu)) {
                    modals.reaction_menus[index] = menu;

                    const stored = &modals.reaction_menus[index];

                    try application.items_set(combo, stored.entries[0..stored.count]);
                }

                const wanted = modals.reaction_menus[index].position(current);

                if (application.selection_of(combo) != wanted) {
                    application.selection_set(combo, wanted);
                }
            }
        }

        fn synchronize_teach(
            modals: *Modals,
            application: *Application,
            model: *const Model,
        ) !void {
            assert(model.modal == .teach);
            assert(model.teach_slot < Hand.Gesture.slot_count);

            const recording = &model.snapshot.recording;

            for (modals.teach_slots, 0..) |button, index| {
                try application.properties_set(
                    button,
                    if (index == model.teach_slot) &role_segment_selected else &role_segment,
                );
            }

            try application.text_set(
                modals.teach_status,
                state.teach_texts.get(state.teach_text_of(model)),
            );

            application.value_set(modals.teach_progress, state.teach_permille(model));

            const can_record = model.snapshot.status == .live and !recording.active();
            const availability: ghost.Availability = if (can_record) .enabled else .disabled;

            application.availability_set(modals.teach_record, availability);
        }

        pub fn handle(
            modals: *const Modals,
            application: *Application,
            event: ghost.Event,
            model: *Model,
        ) ?Action {
            assert(@backingInt(model.modal) < std.enums.values(Modal).len);
            assert(model.snapshot.model_progress <= 1000);

            return switch (event) {
                .clicked => |widget| modals.handle_click(widget, model),
                .toggled => |toggle| modals.handle_toggle(toggle, model),
                .value_changed => |change| modals.handle_slider(change, model),
                .selection_changed => |selection| modals.handle_selection(selection),
                .text_edited => |widget| modals.handle_text(application, widget, model),
                .return_pressed => |widget| modals.handle_return(widget, model),
                .drawing_area_key => |key| modals.handle_key(key, model),
                .drawing_area_pointer => |pointer| modals.handle_pointer(pointer, model),
                .dismissed => |dismissal| modals.handle_dismiss(dismissal.widget, model),
                else => null,
            };
        }

        fn handle_click(modals: *const Modals, widget: Widget, model: *const Model) ?Action {
            assert(model.teach_slot < Hand.Gesture.slot_count);
            assert(model_count > 0);

            if (widget == modals.save_cancel) return .{ .modal = .none };
            if (widget == modals.delete_cancel) return .{ .modal = .none };
            if (widget == modals.settings_done) return .{ .modal = .none };
            if (widget == modals.style_done) return .{ .modal = .none };
            if (widget == modals.react_done) return .{ .modal = .none };
            if (widget == modals.reactions_done) return .{ .modal = .none };
            if (widget == modals.reactions_teach) return .{ .modal = .teach };
            if (widget == modals.teach_back) return .{ .modal = .reactions };
            if (widget == modals.clip_folder_change) return .{ .file_choose = .clip_folder };
            if (widget == modals.clip_folder_open) return .folder_open;

            if (widget == modals.color_done) {
                return .{ .modal = state.color_modal_back(model.modal) };
            }

            if (widget == modals.save_confirm) {
                if (model.profile_name.count() == 0) return null;

                return .{ .choice = .{ .profile_save = model.profile_name } };
            }

            if (widget == modals.delete_confirm) {
                return .{ .choice = .{ .profile_delete = model.profile_index } };
            }

            if (widget == modals.teach_record) {
                return .{ .gesture_record = .{ .on = 1, .slot = @intCast(model.teach_slot) } };
            }

            return modals.handle_click_groups(widget, model);
        }

        fn handle_click_groups(modals: *const Modals, widget: Widget, model: *const Model) ?Action {
            assert(modals.settings_tabs.len == 2);
            assert(modals.teach_slots.len == Hand.Gesture.slot_count);

            for (modals.settings_tabs, 0..) |button, index| {
                if (widget == button) {
                    return .{ .settings_tab = @fromBackingInt(@as(u8, @intCast(index))) };
                }
            }

            for (modals.appearance_segments, 0..) |button, index| {
                if (widget == button) {
                    return .{ .choice = .{ .appearance = @intCast(index) } };
                }
            }

            for (modals.teach_slots, 0..) |button, index| {
                if (widget == button) {
                    if (model.snapshot.recording.active()) return null;

                    return .{ .teach_slot = @intCast(index) };
                }
            }

            for (modals.react_buttons, state.react_picker) |button, name| {
                if (widget == button) return .{ .react = name };
            }

            for (modals.model_buttons, std.enums.values(model_module.Model)) |button, entry| {
                if (widget == button) {
                    return switch (model.snapshot.models.get(entry)) {
                        .absent => .{ .model_install = entry },
                        .installed => .{ .model_remove = entry },
                        .installing => .model_cancel,
                        .system => null,
                    };
                }
            }

            return null;
        }

        fn handle_toggle(
            modals: *const Modals,
            toggle: ghost.Event.Toggle,
            model: *const Model,
        ) ?Action {
            assert(@backingInt(toggle.state) <= 2);
            assert(state.modal_width > 0);

            const on = toggle.state == .checked;

            if (toggle.widget == modals.color_favorite) {
                const choice = state.favorite_choice(model, on) orelse return null;

                return .{ .choice = choice };
            }

            if (toggle.widget == modals.default_microphone) {
                return state.default_action(.microphone, on);
            }

            if (toggle.widget == modals.default_speaker) {
                return state.default_action(.speaker, on);
            }

            if (toggle.widget == modals.performance_overlay) {
                return .{ .choice = .{ .performance_overlay = @intFromBool(on) } };
            }

            return null;
        }

        fn handle_slider(
            modals: *const Modals,
            change: ghost.Event.Value,
            model: *Model,
        ) ?Action {
            assert(change.value >= std.math.minInt(i32));
            assert(model.picker.hue <= state.hue_maximum);

            if (change.widget == modals.color_brightness) {
                const value: u32 = @intCast(@max(change.value, 0));

                model.picker.brightness = @min(value, state.percent_maximum);
                model.picker.channels_read();

                return color_choice_action(model);
            }

            return null;
        }

        fn handle_selection(modals: *const Modals, selection: ghost.Event.Row) ?Action {
            assert(selection.row < 1024);
            assert(reaction_count == 7);

            if (selection.widget == modals.glasses_combo) {
                return .{ .choice = .{
                    .glasses = @backingInt(state.glasses_order[selection.row]),
                } };
            }

            if (selection.widget == modals.hat_combo) {
                return .{ .choice = .{ .hat = @backingInt(state.hat_order[selection.row]) } };
            }

            for (modals.reaction_combos, std.enums.values(Reactions.Kind), 0..) |combo, kind, i| {
                if (selection.widget == combo) {
                    const trigger = modals.reaction_menus[i].triggers[selection.row];

                    return .{ .choice = .{ .trigger = .{
                        .kind = @backingInt(kind),
                        .trigger = @backingInt(trigger),
                    } } };
                }
            }

            return null;
        }

        fn handle_text(
            modals: *const Modals,
            application: *Application,
            widget: Widget,
            model: *Model,
        ) ?Action {
            assert(model.profile_name.count() <= settings_module.name_bytes_max);
            assert(model.picker.hex.count() <= 7);

            if (widget == modals.save_field) {
                const entered = application.text_of(modals.save_field);

                model.profile_name = .empty;

                if (entered.len <= settings_module.name_bytes_max) {
                    model.profile_name.set(entered) catch |err| switch (err) {
                        error.Overflow => unreachable,
                    };
                }

                application.availability_set(
                    modals.save_confirm,
                    if (model.profile_name.count() > 0) .enabled else .disabled,
                );

                return null;
            }

            if (widget == modals.color_hex) {
                const entered = application.text_of(modals.color_hex);

                if (entered.len <= state.Hex.capacity_max) {
                    model.picker.hex = .empty;

                    model.picker.hex.set(entered) catch |err| switch (err) {
                        error.Overflow => unreachable,
                    };

                    if (model.picker.hex_read()) return color_choice_action(model);
                }
            }

            return null;
        }

        fn handle_return(modals: *const Modals, widget: Widget, model: *const Model) ?Action {
            assert(model.profile_name.count() <= settings_module.name_bytes_max);
            assert(state.modal_width > 0);

            if (widget == modals.save_field) {
                if (model.profile_name.count() == 0) return null;

                return .{ .choice = .{ .profile_save = model.profile_name } };
            }

            return null;
        }

        fn handle_pointer(
            modals: *const Modals,
            pointer: ghost.Event.DrawingAreaPointer,
            model: *Model,
        ) ?Action {
            assert(style_swatch_width > 0);
            assert(state.wheel_side > 0);
            assert(pointer.position.is_finite());

            if (pointer.widget == modals.color_wheel) return wheel_action(pointer, model);

            const target = modals.swatch_target_of(pointer.widget) orelse return null;

            return state.swatch_pointer_action(model, .{
                .pointer = pointer,
                .target = target,
                .width = @floatFromInt(modals.swatch_widths.get(target)),
            });
        }

        pub fn swatches_resized(
            modals: *Modals,
            application: *Application,
            resized: ghost.Event.DrawingAreaResize,
            model: *const Model,
            scheme: ColorScheme,
        ) !bool {
            assert(application.tree.is_live(resized.widget));
            assert(@backingInt(scheme) <= @backingInt(ColorScheme.dark));

            const target = modals.swatch_target_of(resized.widget) orelse return false;
            const scale = application.windows[0].scale;
            const width = @max(scale.apply_inverse(resized.size.width), 1);

            if (modals.swatch_widths.get(target) == width) return true;

            modals.swatch_widths.set(target, width);

            if (model.modal != .style) return true;

            try modals.swatches_paint(application, model, .{ .scheme = scheme, .target = target });

            return true;
        }

        fn handle_key(
            modals: *const Modals,
            key: ghost.Event.DrawingAreaKey,
            model: *Model,
        ) ?Action {
            assert(@backingInt(model.modal) < std.enums.values(Modal).len);
            assert(model.picker.hue <= state.hue_maximum);

            if (key.widget != modals.color_wheel) return null;
            if (key.action == .release) return null;

            const pick = state.wheel_key(&model.picker, key.key, key.modifiers.shift) orelse
                return null;

            if (!model.picker.wheel_set(pick)) return null;

            return color_choice_action(model);
        }

        fn wheel_action(pointer: ghost.Event.DrawingAreaPointer, model: *Model) ?Action {
            assert(pointer.position.is_finite());
            assert(model.picker.saturation <= state.percent_maximum);

            switch (pointer.action) {
                .press => {
                    if (pointer.button != .left) return null;

                    model.picker.wheel_grabbed = true;
                },
                .motion => {
                    if (!model.picker.wheel_grabbed) return null;
                },
                .release => {
                    model.picker.wheel_grabbed = false;

                    return null;
                },
                .enter, .leave, .scroll => return null,
            }

            const pick = state.wheel_pick(state.wheel_of(), pointer.position);

            if (!model.picker.wheel_set(pick)) return null;

            return color_choice_action(model);
        }

        fn swatch_target_of(modals: *const Modals, widget: Widget) ?PaletteTarget {
            assert(modals.lips_swatches != modals.hair_swatches);
            assert(modals.hair_swatches != modals.clothes_swatches);

            if (widget == modals.lips_swatches) return .lips;
            if (widget == modals.hair_swatches) return .hair;
            if (widget == modals.clothes_swatches) return .clothes;

            return null;
        }

        fn handle_dismiss(modals: *const Modals, widget: Widget, model: *const Model) ?Action {
            assert(@backingInt(model.modal) < std.enums.values(Modal).len);
            assert(state.modal_width > 0);

            if (widget == modals.color_dialog) {
                return .{ .modal = state.color_modal_back(model.modal) };
            }

            if (widget == modals.teach_dialog) return .{ .modal = .reactions };

            const dialogs = [_]Widget{
                modals.save_dialog,
                modals.delete_dialog,
                modals.settings_dialog,
                modals.style_dialog,
                modals.react_dialog,
                modals.reactions_dialog,
            };

            for (dialogs) |dialog| {
                if (widget == dialog) return .{ .modal = .none };
            }

            return null;
        }

        fn color_choice_action(model: *const Model) ?Action {
            assert(model.picker.color.len == 3);
            assert(@backingInt(model.modal) < std.enums.values(Modal).len);

            const target = state.palette_target_of(model.modal) orelse return null;

            return .{ .choice = state.swatch_choice(target, model.picker.color, true) };
        }

        fn dialog_add(
            application: *Application,
            window: Widget,
            title: []const u8,
            width: i32,
        ) !Widget {
            assert(application.tree.is_live(window));
            assert(title.len > 0);
            assert(width >= state.modal_width);

            const dialog = try application.add(window, .{ .dialog = .{
                .margins = ghost.Margins.uniform(theme.modal_padding),
                .spacing = theme.row_gap,
                .title = title,
                .width = width,
            } });

            const heading = try application.add(dialog, .{ .label = .{ .text = title } });

            try application.properties_set(heading, &role_modal_title);

            return dialog;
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
        ) !Widget {
            assert(application.tree.is_live(parent));
            assert(caption.len > 0);

            const row = try labelled_row(application, parent, caption);

            return toggle_in(application, row);
        }

        fn toggle_in(application: *Application, row: Widget) !Widget {
            assert(application.tree.is_live(row));
            assert(theme.row_gap > 0);

            _ = try application.add(row, .{ .spacer = .{ .stretch = 1 } });

            return application.add(row, .{ .toggle_switch = .{ .state = .unchecked } });
        }

        fn slider_row(
            application: *Application,
            parent: Widget,
            request: *const SliderRequest,
        ) ![2]Widget {
            assert(application.tree.is_live(parent));
            assert(request.minimum < request.maximum);

            const row = try labelled_row(application, parent, request.label);

            return slider_in(application, row, request);
        }

        fn slider_in(
            application: *Application,
            row: Widget,
            request: *const SliderRequest,
        ) ![2]Widget {
            assert(application.tree.is_live(row));
            assert(request.minimum < request.maximum);

            const slider = try application.add(row, .{ .slider = .{
                .maximum = request.maximum,
                .minimum = request.minimum,
                .step = request.step,
                .value = request.minimum,
            } });

            application.stretch_set(slider, 1);

            const value = try application.add(row, .{ .label = .{
                .alignment = .end,
                .text = "0",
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

            return .{ slider, value };
        }

        fn swatch_row_add(
            application: *Application,
            parent: Widget,
            caption: []const u8,
        ) ![2]Widget {
            assert(application.tree.is_live(parent));
            assert(caption.len > 0);

            const row = try application.add(parent, .{ .box = .{
                .orientation = .horizontal,
                .spacing = theme.row_gap,
            } });

            const text = try application.add(row, .{ .label = .{ .text = caption } });

            application.size_minimum_set(text, .{ .height = 0, .width = 64 });

            const area = try application.add(row, .{ .drawing_area = .{
                .size = .{ .height = theme.row_height, .width = style_swatch_width },
                .tracking = .always,
            } });

            application.stretch_set(area, 1);

            return .{ row, area };
        }

        fn done_row(application: *Application, parent: Widget) !Widget {
            assert(application.tree.is_live(parent));
            assert(state.action_button_width > 0);

            const actions = try application.add(parent, .{ .box = .{
                .margins = .{ .bottom = 0, .left = 0, .right = 0, .top = 12 },
                .orientation = .horizontal,
                .spacing = theme.row_gap,
            } });

            _ = try application.add(actions, .{ .spacer = .{ .stretch = 1 } });

            const button = try application.add(actions, .{ .button = .{
                .text = "Done",
                .variant = .filled,
            } });

            application.size_minimum_set(button, .{
                .height = theme.control_height,
                .width = state.action_button_width,
            });

            return button;
        }

        fn confirm_row(
            application: *Application,
            parent: Widget,
            labels: *const ConfirmLabels,
        ) ![2]Widget {
            assert(application.tree.is_live(parent));
            assert(labels.cancel.len > 0);
            assert(labels.confirm.len > 0);

            const actions = try application.add(parent, .{ .box = .{
                .margins = .{ .bottom = 0, .left = 0, .right = 0, .top = 12 },
                .orientation = .horizontal,
                .spacing = theme.row_gap,
            } });

            _ = try application.add(actions, .{ .spacer = .{ .stretch = 1 } });

            const cancel = try application.add(actions, .{ .button = .{ .text = labels.cancel } });

            application.size_minimum_set(cancel, .{
                .height = theme.control_height,
                .width = state.action_button_width,
            });

            const confirm = try application.add(actions, .{ .button = .{
                .text = labels.confirm,
                .variant = labels.variant,
            } });

            application.size_minimum_set(confirm, .{
                .height = theme.control_height,
                .width = state.action_button_width,
            });

            return .{ cancel, confirm };
        }
    };
}
