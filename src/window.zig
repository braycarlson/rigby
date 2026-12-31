const std = @import("std");

const ghost = @import("ghost");

const channel = @import("channel.zig");
const child_module = @import("child.zig");
const ClipLibrary = @import("clip_library.zig");
const Emoji = @import("emoji.zig");
const Grade = @import("grade.zig");
const jpeg = @import("jpeg.zig");
const LookSample = @import("look_sample.zig");
const platform = @import("platform.zig");
const Preview = @import("preview.zig");
const screen = @import("screen.zig");
const settings_module = @import("settings.zig");
const theme = @import("theme.zig");
const WindowIcon = @import("window_icon.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.window);

const Allocator = std.mem.Allocator;
const Application = ghost.ApplicationType(screen.capacity, ghost.Native);
const ColorScheme = ghost.ColorScheme;
const FromWindow = channel.FromWindow;
const ToWindow = channel.ToWindow;
const View = screen.ViewType(Application);
const Widget = ghost.Widget;

const Window = @This();

appearance: settings_module.Appearance,
application: Application,
chooser_use: ?screen.FileUse,
folder_busy: std.atomic.Value(bool),
folder_directory: ClipLibrary.Directory,
font_storage: theme.FontStorage,
handle: Widget,
icon: WindowIcon,
input: std.Io.File.Reader,
input_buffer: [stream_buffer_bytes]u8,
io: std.Io,
look_tiles: LookTiles,
model: screen.Model,
output: std.Io.File.Writer,
output_buffer: [stream_buffer_bytes]u8,
output_mutex: std.Io.Mutex,
picture_generation: u32,
preview: Preview,
preview_image: ghost.Image,
react_sprites: ReactSprites,
shared: platform.Native.Shared,
sheet: theme.Stylesheet,
stdin_watch: ?ghost.DescriptorWatch,
tick_timer: ?ghost.Timer,
view: View,

pub const Environment = struct {
    environ: *const std.process.Environ,
    gnome: bool,

    pub fn of(init: *const std.process.Init) Environment {
        return .{ .environ = &init.minimal.environ, .gnome = desktop_gnome(init.environ_map) };
    }
};

const Flow = enum {
    closing,
    running,
};

const LookTiles = struct {
    frames: [Grade.look_count][LookSample.frame_bytes]u8,
    images: [Grade.look_count]ghost.Image,

    fn init(tiles: *LookTiles, allocator: Allocator, view: *View) void {
        assert(tiles.frames.len == Grade.look_count);
        assert(tiles.images.len == Grade.look_count);

        const decoder = allocator.create(jpeg.Decoder) catch |err| {
            return log.warn("the look tiles show no picture: {t}", .{err});
        };

        defer allocator.destroy(decoder);

        const sample = &tiles.frames[0];

        LookSample.decode(decoder, sample) catch |err| {
            return log.warn("the look tiles show no picture: {t}", .{err});
        };

        const frame: Grade.Frame = .{ .height = LookSample.height, .width = LookSample.width };

        for (std.enums.values(Grade.Look)[1..], tiles.frames[1..]) |look, *target| {
            Grade.of(look).apply(frame, sample, target);
        }

        for (&tiles.frames, &tiles.images, 0..) |*bytes, *image, index| {
            image.* = ghost.Image.from_yuyv(
                bytes,
                .{ .height = LookSample.height, .width = LookSample.width },
                .{ .matrix = .bt601, .range = .limited },
            ).with_cache(.{ .id = look_cache_base + @as(u64, @intCast(index)), .revision = 1 });

            view.look_image_set(@intCast(index), image);
        }
    }
};

const ReactSprites = struct {
    allocator: Allocator,
    decoded: Emoji.Names,
    icons: [Emoji.name_count]screen.EmojiIcon,
    memory: []u8,

    fn init(
        sprites: *ReactSprites,
        allocator: Allocator,
        application: *Application,
        view: *const View,
    ) void {
        assert(screen.emoji_storage_bytes > 0);
        assert(Emoji.name_count == 32);

        sprites.allocator = allocator;
        sprites.decoded = .empty;
        sprites.memory = &.{};

        const total = Emoji.storage_bytes + Emoji.pixels_bytes + Emoji.scratch_bytes +
            screen.emoji_storage_bytes;

        sprites.memory = allocator.alloc(u8, total) catch |err| {
            return log.warn("the React buttons show no emoji: {t}", .{err});
        };

        for (screen.react_emoji) |name| sprites.decode(application, view, name);
    }

    fn deinit(sprites: *ReactSprites) void {
        assert(sprites.decoded.count() <= Emoji.name_count);
        assert(screen.emoji_storage_bytes > 0);

        if (sprites.memory.len == 0) return;

        sprites.allocator.free(sprites.memory);
        sprites.memory = &.{};
    }

    fn pending(sprites: *const ReactSprites) bool {
        assert(screen.emoji_storage_bytes > 0);
        assert(sprites.decoded.count() <= Emoji.name_count);

        return sprites.memory.len > 0;
    }

    fn step(sprites: *ReactSprites, application: *Application, view: *const View) void {
        assert(sprites.pending());
        assert(sprites.decoded.count() < Emoji.name_count);

        for (std.enums.values(Emoji.Name)) |name| {
            if (sprites.decoded.contains(name)) continue;

            sprites.decode(application, view, name);

            if (sprites.decoded.count() < Emoji.name_count) return;

            break;
        }

        sprites.deinit();
    }

    fn decode(
        sprites: *ReactSprites,
        application: *Application,
        view: *const View,
        name: Emoji.Name,
    ) void {
        assert(sprites.memory.len > Emoji.storage_bytes + Emoji.pixels_bytes + Emoji.scratch_bytes);
        assert(!sprites.decoded.contains(name));

        const memory = sprites.memory;
        const slot = @backingInt(name);

        const buffers: Emoji.Buffers = .{
            .pixels = memory[Emoji.storage_bytes..][0..Emoji.pixels_bytes],
            .scratch = memory[Emoji.storage_bytes + Emoji.pixels_bytes ..][0..Emoji.scratch_bytes],
            .storage = memory[0..Emoji.storage_bytes],
        };

        sprites.decoded.insert(name);

        var emoji: Emoji = undefined;

        emoji.decode(name, &buffers) catch |err| {
            return log.warn("the {t} emoji did not decode: {t}", .{ name, err });
        };

        const storage = memory[memory.len - screen.emoji_storage_bytes ..];
        const icon = sprites.icons[slot].fill(&emoji, storage);

        view.emoji_icon_set(application, name, icon) catch |err| {
            log.warn("the {t} emoji icon was not set: {t}", .{ name, err });
        };
    }
};

const chooser_filters = [_]ghost.FileDialogOptions.Filter{
    .{ .mime_types = &.{ "image/png", "image/jpeg" }, .name = "Images" },
};
const chooser_filters_png = [_]ghost.FileDialogOptions.Filter{
    .{ .mime_types = &.{"image/png"}, .name = "PNG images" },
};
const chooser_filters_wav = [_]ghost.FileDialogOptions.Filter{
    .{ .mime_types = &.{ "audio/wav", "audio/x-wav", "audio/vnd.wave" }, .name = "WAV audio" },
};
const desktops_max: u32 = 16;
const folder_opener = "xdg-open";
const folder_stack_bytes: u32 = 256 * 1024;
const frame_interval_ns: u64 = 33 * std.time.ns_per_ms;
const look_cache_base: u64 = 100;
const messages_per_round_max: u32 = 64;
const preview_cache_id: u64 = 1;
const recording_stop: FromWindow = .{ .gesture_record = .{ .on = 0, .slot = 0 } };
const rounds_max: u64 = 1 << 48;
const stream_buffer_bytes: u32 = 32 * 1024;

comptime {
    assert(stream_buffer_bytes >= @sizeOf(ToWindow) + 8);
    assert(frame_interval_ns > 0);
    assert(screen.window_width_min <= screen.window_width_default);
    assert(screen.window_height_min <= screen.window_height_default);
    assert(screen.window_width_default <= screen.capacity.width_max);
    assert(screen.window_height_default <= screen.capacity.height_max);
}

pub fn main(
    window: *Window,
    allocator: Allocator,
    io: std.Io,
    environment: *const Environment,
) !void {
    assert(stream_buffer_bytes > 0);
    assert(frame_interval_ns > 0);

    window.io = io;
    window.input = std.Io.File.stdin().readerStreaming(io, &window.input_buffer);
    window.output = std.Io.File.stdout().writerStreaming(io, &window.output_buffer);
    window.output_mutex = .init;
    window.chooser_use = null;
    window.stdin_watch = null;
    window.tick_timer = null;

    var message: ToWindow = undefined;

    try channel.receive(ToWindow, &window.input.interface, &message);

    if (message != .start) return error.StartMissing;

    window.folder_busy = .init(false);
    window.folder_directory = .empty;

    try window.shared.open(message.start.preview_descriptor, message.start.preview_size);
    defer window.shared.deinit();

    window.preview.init(&.{ .memory = window.shared.memory, .side = .reader });

    try window.interface_build(allocator, environment, &message.start);
    defer window.interface_deinit();

    try window.send(&.{ .preview = @intFromBool(!message.start.preview_hidden) });

    window.loop();
}

fn desktop_gnome(environment: *const std.process.Environ.Map) bool {
    const desktops = environment.get("XDG_CURRENT_DESKTOP") orelse return false;
    var names = std.mem.splitScalar(u8, desktops, ':');
    var count: u32 = 0;

    while (names.next()) |name| : (count += 1) {
        assert(count <= desktops_max);

        if (count == desktops_max) return false;
        if (std.mem.eql(u8, name, "GNOME")) return true;
    }

    return false;
}

fn platform_options(gnome: bool) ghost.Native.Options {
    assert(@sizeOf(ghost.Native.Options) >= 0);
    assert(@intFromBool(gnome) <= 1);

    if (@hasField(ghost.Native.Options, "display")) {
        return .{ .display = if (gnome) .x11 else .automatic };
    }

    return .{};
}

fn interface_build(
    window: *Window,
    allocator: Allocator,
    environment: *const Environment,
    start: *const channel.Start,
) !void {
    assert(start.preview_size > 0);
    assert(start.token.count() <= channel.token_bytes_max);

    try theme.stylesheet_parse(&window.sheet);

    const fonts = theme.fonts_load(window.io, &window.font_storage);

    try window.application.init(environment.environ, .{
        .color_scheme = color_scheme_of(start.appearance),
        .font = fonts.regular,
        .font_faces = fonts.faces,
        .palette = theme.palette_overrides,
        .platform = platform_options(environment.gnome),
    });

    errdefer window.application.deinit();

    const size = extent_of(start.geometry);

    window.handle = try window.application.window_open(.{
        .application = "rigby",
        .height = @intCast(size.height),
        .icon = window.icon_decode(),
        .margins = .{
            .bottom = theme.page_padding_row,
            .left = theme.page_padding_column,
            .right = theme.page_padding_column,
            .top = theme.page_padding_row,
        },
        .orientation = .vertical,
        .spacing = theme.header_gap,
        .title = "rigby",
        .width = @intCast(size.width),
    });

    window.application.stylesheet_set(window.handle, &window.sheet.base);

    window.application.size_minimum_set(window.handle, .{
        .height = @intCast(screen.window_height_min),
        .width = @intCast(screen.window_width_min),
    });

    if (start.token.count() > 0) window.raise(start.token.slice());

    window.appearance = start.appearance;
    window.model.init();
    window.model.collapsed_restore(start.collapsed);
    window.model.preview_hidden = start.preview_hidden;
    window.model.snapshot.appearance = start.appearance;
    window.picture_generation = 0;

    const scheme: ColorScheme = window.application.color_scheme_of();

    try window.view.init(&window.application, window.handle, scheme);
    window.react_sprites.init(allocator, &window.application, &window.view);
    window.look_tiles.init(allocator, &window.view);

    try window.view.synchronize(&window.application, &window.model);

    window.stdin_watch = try window.application.descriptor_watch(window.input.file.handle);
    window.tick_timer = try window.application.timer_start(frame_interval_ns, .periodic);
}

fn icon_decode(window: *Window) ?*const ghost.Icon {
    assert(window.icon.images.len > 0);
    assert(window.icon.pixels.len > window.icon.images.len);

    return window.icon.decode() catch |err| {
        log.warn("the window icon did not decode: {t}", .{err});

        return null;
    };
}

fn interface_deinit(window: *Window) void {
    assert(window.output_buffer.len == stream_buffer_bytes);
    assert(window.input_buffer.len == stream_buffer_bytes);

    if (window.tick_timer) |timer| window.application.timer_stop(timer);
    if (window.stdin_watch) |watch| window.application.descriptor_unwatch(watch);

    window.react_sprites.deinit();
    window.application.deinit();
}

fn extent_of(geometry: ?channel.Geometry) ghost.Size {
    assert(screen.window_width_min > 0);
    assert(screen.window_height_min > 0);

    if (geometry) |given| assert(given.width > 0);

    const known = geometry orelse return .{
        .height = @intCast(screen.window_height_default),
        .width = @intCast(screen.window_width_default),
    };

    const width = std.math.clamp(
        known.width,
        screen.window_width_min,
        screen.capacity.width_max,
    );

    const height = std.math.clamp(
        known.height,
        screen.window_height_min,
        screen.capacity.height_max,
    );

    return .{ .height = @intCast(height), .width = @intCast(width) };
}

fn loop(window: *Window) void {
    assert(window.application.tree.is_live(window.handle));
    assert(rounds_max > 0);

    var round: u64 = 0;

    while (round < rounds_max) : (round += 1) {
        const flow = window.round_run() catch |err| {
            log.err("the window stopped: {t}", .{err});

            return;
        };

        switch (flow) {
            .closing => {
                window.geometry_send();

                return;
            },
            .running => {},
        }
    }

    unreachable;
}

fn round_run(window: *Window) !Flow {
    assert(window.application.tree.is_live(window.handle));
    assert(messages_per_round_max > 0);

    if (window.input.interface.bufferedLen() > 0) {
        if (try window.messages_drain() == .closing) return .closing;
    }

    try window.application.dispatch(.{ .timeout = null });

    var dirty = false;

    for (0..ghost.limits.events_max) |_| {
        const event = window.application.next() orelse break;

        switch (event) {
            .close_requested, .quit_requested => return .closing,
            .descriptor_ready => {
                if (try window.messages_drain() == .closing) return .closing;

                if (window.appearance != window.model.snapshot.appearance) {
                    try window.appearance_apply(window.model.snapshot.appearance);
                }

                dirty = true;
            },
            .timer_expired => {
                window.preview_take();

                if (window.react_sprites.pending()) {
                    window.react_sprites.step(&window.application, &window.view);
                }
            },
            .color_scheme_changed => |scheme| {
                try window.view.scheme_set(&window.application, &window.model, scheme);
            },
            .file_chosen => |choice| window.chooser_finish(choice),
            else => {
                if (window.view.handle(&window.application, event, &window.model)) |taken| {
                    try window.action_apply(taken);
                    dirty = true;
                }
            },
        }
    }

    if (window.view.accent_changed(&window.application)) dirty = true;
    if (dirty) try window.view.synchronize(&window.application, &window.model);

    return .running;
}

fn messages_drain(window: *Window) !Flow {
    assert(window.input_buffer.len == stream_buffer_bytes);
    assert(messages_per_round_max > 0);

    var count: u32 = 0;

    while (count < messages_per_round_max) : (count += 1) {
        var message: ToWindow = undefined;

        channel.receive(ToWindow, &window.input.interface, &message) catch |err| switch (err) {
            error.EndOfStream => return .closing,
            else => return err,
        };

        switch (message) {
            .close => return .closing,
            .raise => |*token| window.raise(token.slice()),
            .snapshot => |*snapshot| window.model.snapshot_set(snapshot),
            .start => return error.StartRepeated,
        }

        if (window.input.interface.bufferedLen() == 0) return .running;
    }

    return .running;
}

fn raise(window: *Window, startup_id: []const u8) void {
    assert(window.application.tree.is_live(window.handle));
    assert(startup_id.len <= channel.token_bytes_max);

    window.application.window_activate(window.handle, .{ .token = startup_id }) catch |err| {
        log.debug("the window did not ask to be raised: {t}", .{err});
    };
}

fn preview_take(window: *Window) void {
    assert(window.preview.slot_bytes > 0);
    assert(window.shared.memory.len > 0);

    if (window.model.preview_hidden) return;
    if (window.model.snapshot.status == .shutter_closed) return;

    const picture = window.preview.take() orelse return;

    window.picture_generation +%= 1;

    window.preview_image = ghost.Image.from_yuyv(
        picture.bytes,
        .{ .height = picture.height, .width = picture.width },
        .{ .matrix = .bt601, .range = .limited },
    ).with_cache(.{ .id = preview_cache_id, .revision = window.picture_generation });

    window.view.picture_set(&window.application, &window.model, &window.preview_image) catch |err| {
        log.debug("the preview frame did not paint: {t}", .{err});
    };
}

fn chooser_start(window: *Window, use: screen.FileUse) void {
    assert(window.application.tree.is_live(window.handle));
    assert(@backingInt(use) <= @backingInt(screen.FileUse.voice_clip));

    if (window.chooser_use != null) return;

    const filters: []const ghost.FileDialogOptions.Filter = switch (use) {
        .avatar => &chooser_filters_png,
        .background, .photo => &chooser_filters,
        .clip_folder => &.{},
        .voice_clip => &chooser_filters_wav,
    };

    const title = switch (use) {
        .avatar => "Avatar image",
        .background => "Background image",
        .clip_folder => "Clip folder",
        .photo => "Portrait photo",
        .voice_clip => "Voice clip",
    };

    window.chooser_use = use;

    window.application.file_dialog_open(.{
        .filters = filters,
        .mode = if (use == .clip_folder) .directory else .open,
        .parent = window.handle,
        .title = title,
    }) catch |err| {
        window.chooser_use = null;
        log.warn("the file chooser failed to open: {t}", .{err});
        window.chooser_failed();
    };
}

fn chooser_finish(window: *Window, choice: ghost.Event.FileChoice) void {
    assert(window.output_buffer.len == stream_buffer_bytes);
    assert(@backingInt(choice.status) <= @backingInt(ghost.Event.FileChoice.Status.unavailable));

    const use = window.chooser_use orelse return;

    window.chooser_use = null;

    switch (choice.status) {
        .accepted => {
            if (choice.paths.len > 0) window.file_send(choice.paths[0], use);
        },
        .cancelled => {},
        .unavailable => window.chooser_failed(),
    }
}

fn chooser_failed(window: *Window) void {
    assert(window.output_buffer.len == stream_buffer_bytes);
    assert(@sizeOf(FromWindow) <= stream_buffer_bytes);

    const message: FromWindow = .chooser_failed;

    window.send(&message) catch |err| {
        log.debug("the chooser failure was not sent: {t}", .{err});
    };
}

fn file_send(window: *Window, path: []const u8, use: screen.FileUse) void {
    assert(path.len > 0);
    assert(@backingInt(use) <= @backingInt(screen.FileUse.voice_clip));

    if (path.len > settings_module.path_bytes_max) return window.chooser_failed();

    var chosen: settings_module.Path = .empty;

    chosen.set(path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    const message: FromWindow = switch (use) {
        .avatar => .{ .choice = .{ .avatar_image = chosen } },
        .background => .{ .choice = .{ .image = chosen } },
        .clip_folder => .{ .clip_folder = chosen },
        .photo => .{ .choice = .{ .avatar_photo = chosen } },
        .voice_clip => .{ .clip_import = chosen },
    };

    window.send(&message) catch |err| {
        log.debug("the file choice was not sent: {t}", .{err});
    };
}

fn folder_open(window: *Window) void {
    assert(window.output_buffer.len == stream_buffer_bytes);
    assert(window.model.snapshot.clips.directory.count() <= ClipLibrary.directory_bytes_max);

    const directory = &window.model.snapshot.clips.directory;

    if (directory.count() == 0) return window.folder_failed();
    if (window.folder_busy.swap(true, .acq_rel)) return;

    window.folder_directory = directory.*;

    const config: std.Thread.SpawnConfig = .{ .stack_size = folder_stack_bytes };

    const thread = std.Thread.spawn(config, folder_run, .{window}) catch |err| {
        window.folder_busy.store(false, .release);
        log.warn("the clip folder did not open: {t}", .{err});

        return window.folder_failed();
    };

    thread.detach();
}

fn folder_run(window: *Window) void {
    assert(window.folder_busy.load(.acquire));
    assert(window.folder_directory.count() > 0);

    defer window.folder_busy.store(false, .release);

    const argv = [_][]const u8{ folder_opener, window.folder_directory.slice() };

    var child = std.process.spawn(window.io, .{
        .argv = &argv,
        .stderr = .ignore,
        .stdin = .ignore,
        .stdout = .ignore,
    }) catch |err| {
        log.warn("{s} did not start: {t}", .{ folder_opener, err });

        return window.folder_failed();
    };

    const term = child_module.reap(&child, window.io) catch |err| {
        return log.warn("{s} was not reaped: {t}", .{ folder_opener, err });
    };

    if (term.success()) return;

    log.warn("{s} could not open the clip folder: {any}", .{ folder_opener, term });
    window.folder_failed();
}

fn folder_failed(window: *Window) void {
    assert(window.output_buffer.len == stream_buffer_bytes);
    assert(@sizeOf(FromWindow) <= stream_buffer_bytes);

    const message: FromWindow = .folder_failed;

    window.send(&message) catch |err| {
        log.debug("the folder failure was not sent: {t}", .{err});
    };
}

fn action_apply(window: *Window, action: screen.Action) !void {
    assert(window.application.tree.is_live(window.handle));
    assert(window.model.snapshot.profile_count <= window.model.snapshot.profiles.len);

    switch (action) {
        .choice => |choice| {
            if (choice == .profile_apply) window.model.profile_index = choice.profile_apply;
            if (choice == .profile_delete) window.model.modal = .none;
            if (choice == .profile_save) window.model.profile_saving();

            window.model.choice_apply(&choice);

            if (choice == .appearance) {
                try window.appearance_apply(window.model.snapshot.appearance);
            }

            try window.send(&.{ .choice = choice });
        },
        .collapse => |section| {
            window.model.collapsed.toggle(section);

            try window.send(&.{ .collapsed = window.model.collapsed_mask() });
        },
        .default_device => |request| try window.send(&.{ .default_device = request }),
        .gesture_record => |request| try window.send(&.{ .gesture_record = request }),
        .file_choose => |use| window.chooser_start(use),
        .folder_open => window.folder_open(),
        .model_cancel => try window.send(&.model_cancel),
        .model_install => |entry| try window.send(&.{ .model_install = @backingInt(entry) }),
        .model_remove => |entry| try window.send(&.{ .model_remove = @backingInt(entry) }),
        .monitor => |on| {
            window.model.snapshot.monitor = on;

            try window.send(&.{ .monitor = @intFromBool(on) });
        },
        .preview_hidden => |hidden| {
            window.model.preview_hidden = hidden;
            try window.view.picture_set(&window.application, &window.model, null);

            try window.send(&.{ .preview = @intFromBool(!hidden) });
        },
        .react => |name| try window.react_send(name),
        .modal => |modal| try window.modal_apply(modal),
        .settings_tab => |tab| window.model.settings_tab = tab,
        .swatch_hover => |hover| window.model.swatch_hover = hover,
        .teach_slot => |slot| window.model.teach_slot = slot,
    }
}

fn color_scheme_of(appearance: settings_module.Appearance) ?ColorScheme {
    assert(@backingInt(appearance) <= @backingInt(settings_module.Appearance.dark));
    assert(@typeInfo(settings_module.Appearance).@"enum".field_names.len == 3);

    return switch (appearance) {
        .system => null,
        .light => .light,
        .dark => .dark,
    };
}

fn appearance_apply(window: *Window, appearance: settings_module.Appearance) !void {
    assert(window.application.tree.is_live(window.handle));
    assert(@backingInt(appearance) <= @backingInt(settings_module.Appearance.dark));

    if (window.appearance == appearance) return;

    window.appearance = appearance;

    try window.application.color_scheme_set(color_scheme_of(appearance));

    const scheme = window.application.color_scheme_of();

    try window.view.scheme_set(&window.application, &window.model, scheme);
}

fn modal_apply(window: *Window, modal: screen.Modal) !void {
    assert(window.application.tree.is_live(window.handle));
    assert(@backingInt(modal) < std.enums.values(screen.Modal).len);

    const teaching = window.model.modal == .teach;

    if (teaching) {
        if (modal != .teach) try window.send(&recording_stop);
    }

    if (modal == .teach) {
        if (!teaching) window.model.teach_select();
    }

    if (screen.recent_choice(&window.model, modal)) |choice| {
        window.model.choice_apply(&choice);

        try window.send(&.{ .choice = choice });
    }

    if (modal == .profile_save) window.model.profile_name = .empty;

    if (screen.palette_target_of(modal)) |target| {
        const settings = &window.model.snapshot.settings;

        window.model.picker.open(screen.swatch_initial(settings, target));
    }

    window.model.modal = modal;
    window.model.swatch_hover = null;
}

fn react_send(window: *Window, name: Emoji.Name) !void {
    assert(@backingInt(name) < Emoji.name_count);
    assert(window.application.tree.is_live(window.handle));

    try window.send(&.{ .react = @backingInt(name) });

    if (window.model.modal != .react) return;

    window.model.modal = .none;
}

fn send(window: *Window, message: *const FromWindow) !void {
    window.output_mutex.lockUncancelable(window.io);
    defer window.output_mutex.unlock(window.io);

    assert(window.output_buffer.len == stream_buffer_bytes);
    assert(@sizeOf(FromWindow) <= stream_buffer_bytes);

    try channel.send(FromWindow, &window.output.interface, message);
}

fn geometry_send(window: *Window) void {
    assert(window.application.tree.is_live(window.handle));
    assert(@sizeOf(FromWindow) <= stream_buffer_bytes);

    const rect = window.application.rect_of(window.handle);

    if (rect.width <= 0) return;
    if (rect.height <= 0) return;

    const scale = window.application.windows[0].scale;
    const width: u32 = @intCast(@max(scale.apply_inverse(rect.width), 1));
    const height: u32 = @intCast(@max(scale.apply_inverse(rect.height), 1));

    const geometry: channel.Geometry = .{
        .height = height,
        .left = 0,
        .top = 0,
        .width = width,
    };

    window.send(&.{ .geometry = geometry }) catch |err| {
        log.debug("the geometry was not sent: {t}", .{err});
    };
}
