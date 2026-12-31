const std = @import("std");

const umbra = @import("umbra");

const audio_module = @import("audio.zig");
const channel = @import("channel.zig");
const child_module = @import("child.zig");
const choices = @import("choices.zig");
const ClipLibrary = @import("clip_library.zig");
const Debounce = @import("debounce.zig");
const Effects = @import("effects.zig");
const Emoji = @import("emoji.zig");
const Hand = @import("hand.zig");
const IndicatorType = @import("indicator.zig").IndicatorType;
const installer = @import("installer.zig");
const model_module = @import("model.zig");
const model_store = @import("model_store.zig");
const performance = @import("performance.zig");
const pipeline_module = @import("pipeline.zig");
const platform = @import("platform.zig");
const Preview = @import("preview.zig");
const settings_module = @import("settings.zig");
const Shutter = @import("shutter.zig");
const snapshot_module = @import("snapshot.zig");
const UpdaterType = @import("updater.zig").UpdaterType;

const assert = std.debug.assert;
const descriptor_valid = platform.interface.descriptor_valid;
const log = std.log.scoped(.core);

const Allocator = std.mem.Allocator;
const AudioRoute = audio_module.pipeline.Route;
const FromWindow = channel.FromWindow;
const Model = model_module.Model;
const Native = platform.Native;
const Requests = platform.interface.Requests;
const Snapshot = snapshot_module.Snapshot;
const ToWindow = channel.ToWindow;

const Core = @This();

allocator: Allocator,
audio: Audio,
audio_thread: ?std.Thread,
bridge: Bridge,
clips: Clips,
collapsed: u8,
cpu_count: u32,
effects: Effects,
geometry: ?channel.Geometry,
host: Host,
indicator: Indicator,
indicator_thread: ?std.Thread,
instance: ?*const umbra.Instance,
io: std.Io,
models: ModelStore,
mutex: std.Io.Mutex,
noted: snapshot_module.Statuses,
pipeline: Pipeline,
preview: Preview,
preview_hidden: bool,
sample_last: ?performance.Sample,
scratch: settings_module.Scratch,
session: Session,
settings_debounce: Debounce,
settings_directory: Directory,
shared: Native.Shared,
shutter: Shutter,
signals: Native.Signals,
snapshot: Snapshot,
store: settings_module.Store,
updater: Updater,
video: Video,
video_thread: ?std.Thread,

pub const Options = struct {
    allocator: Allocator,
    clips_directory: []const u8,
    gpu: bool,
    instance: ?*const umbra.Instance,
    io: std.Io,
    models: model_store.Options,
    settings_directory: []const u8,
    show: bool,
    updates: bool,
};

pub const Exit = enum {
    quit,
    relaunch,
};

pub const HostRequests = packed struct(u8) {
    checked: bool = false,
    clips: bool = false,
    closed: bool = false,
    installed: bool = false,
    open: bool = false,
    quit: bool = false,
    save: bool = false,
    padding: u1 = 0,
};

const AudioBackend = struct {
    pub const Canceller = audio_module.EchoCanceller;
    pub const Converter = audio_module.Converter;
    pub const Denoiser = audio_module.Suppressor;
    pub const Isolator = audio_module.Isolator;
    pub const Mixer = platform.Mixer;
    pub const Waiter = Native.Waiter;
};

const Audio = audio_module.pipeline.PipelineType(AudioBackend);
const Indicator = IndicatorType(Core);
const ModelStore = model_store.ModelStoreType(Core);
const Pipeline = pipeline_module.PipelineType(Native, Effects);
const Updater = UpdaterType(Core);
const Directory = settings_module.Path;

const Host = struct {
    requests: std.atomic.Value(u8),
    token: channel.Token,
    waiter: Native.Waiter,
};

const Clips = struct {
    debounce: Debounce,
    directory: ClipLibrary.Directory,
    library: ClipLibrary,
    scanned: ClipLibrary,
    sent: ?ClipLibrary.Selection,
    wanted_folder: ClipLibrary.Directory,
    wanted_import: settings_module.Path,
    watch: ?Native.Watch,
};

const ClipCompare = struct {
    folder: std.Io.Dir,
    name: []const u8,
    size: u64,
    source: []const u8,
};

const ClipCopy = struct {
    name: []const u8,
    source: []const u8,
};

const ClipsWanted = struct {
    folder: ClipLibrary.Directory,
    import: settings_module.Path,
};

const Installation = struct {
    installed: Model.Set,
    model: Model,
};

const Video = struct {
    busy: bool,
    camera: settings_module.Name,
    missing: bool,
    output: settings_module.Name,
    running: bool,
    stopping: bool,
    waiter: Native.Waiter,
    watch: ?Native.Watch,
};

const Session = struct {
    camera_count: u32,
    camera_index: u32,
    cameras: [snapshot_module.cameras_max]snapshot_module.Label,
    resolution_count: u32,
    resolutions: [snapshot_module.resolutions_max]pipeline_module.Extent,

    const empty: Session = .{
        .camera_count = 0,
        .camera_index = 0,
        .cameras = @splat(.empty),
        .resolution_count = 0,
        .resolutions = @splat(.{ .height = 0, .width = 0 }),
    };
};

const Applied = struct {
    installed: Model.Set,
    outcome: choices.Outcome,
    settings: settings_module.Settings,
};

const Bridge = struct {
    child: ?std.process.Child,
    close_due: bool,
    raise_due: bool,
    raise_token: channel.Token,
    reader_buffer: [stream_buffer_bytes]u8,
    reader_thread: ?std.Thread,
    sent: Snapshot,
    signal: std.Io.Event,
    start_token: channel.Token,
    writer_buffer: [stream_buffer_bytes]u8,
    writer_thread: ?std.Thread,
};

const Work = struct {
    close: bool,
    raise: bool,
    snapshot: bool,
    token: channel.Token,
};

const Outcome = enum {
    failed,
    restart,
    shutdown,
};

const Replacement = struct {
    path: []const u8,
    temporary: []const u8,
    text: []const u8,
};

const audio_stack_bytes: u32 = 1024 * 1024;
const mixer_options: platform.Mixer.Options = .{};
const bridge_stack_bytes: u32 = 256 * 1024;
const clip_compare_bytes: u32 = 64 * 1024;
const clip_copies_max: u32 = 99;
const clip_import_bytes_max: u64 = 64 * 1024 * 1024;
const clips_quiet_ns: u64 = 250 * std.time.ns_per_ms;
const clips_wait_ns_max: u64 = 2 * std.time.ns_per_s;
const indicator_stack_bytes: u32 = 1024 * 1024;
const isolation_parts_max: u32 = 4;
const message_rounds_max: u64 = 1 << 48;
const preview_slot_bytes: u32 = 2560 * 1440 * 2;
const refresh_interval_ms: i64 = 100;
const retry_busy_ms: i32 = 5000;
const rounds_max: u64 = 1 << 48;
const settings_name = "settings.toml";
const settings_quiet_ns: u64 = 250 * std.time.ns_per_ms;
const settings_temporary = "settings.toml.tmp";
const settings_wait_ns_max: u64 = 2 * std.time.ns_per_s;
const stream_buffer_bytes: u32 = 4096;
const video_stack_bytes: u32 = 8 * 1024 * 1024;
const message_avatar_failed = "Could not use the avatar image.";
const message_background_install = "Install the background effects in Settings.";
const message_chooser_failed = "The file chooser did not open.";
const message_clip_failed = "Could not use the voice clip.";
const message_clip_folder_refused = "rigby cannot use that folder for clips.";
const message_clip_import_failed = "Could not add the voice clip to the clip folder.";
const message_clip_missing = "Add a WAV voice clip to the clip folder for Disguise.";
const message_clip_short = "The voice clip is shorter than 3 seconds.";
const message_conversion_failed = "Disguise could not start on the GPU.";
const message_conversion_slow = "Disguise is paused until the GPU can keep up.";
const message_folder_failed = "The clip folder did not open.";
const message_image_failed = "Could not use the background image.";
const message_microphone_blocked = "Windows blocks the microphone. Allow desktop apps to use it " ++
    "in the Windows privacy settings.";
const message_microphone_refused = "Windows did not start rigby on the default microphone.";
const message_model_remove_failed = "The model could not be removed.";
const message_models_folder_missing = "rigby has no folder to install models into.";
const message_photo_face_missing = "No face was found in the portrait photo.";
const message_photo_failed = "Could not use the portrait photo.";
const message_resolution_later = "The new camera settings apply when no application uses rigby.";

comptime {
    assert(preview_slot_bytes % 4 == 0);
    assert(Preview.memory_size(preview_slot_bytes) % Native.Shared.page_bytes == 0);
    assert(@sizeOf(HostRequests) == 1);
    assert(ClipLibrary.path_bytes_max <= audio_module.Converter.path_bytes_max);
    assert(clips_quiet_ns < clips_wait_ns_max);
}

pub fn init(core: *Core, options: *const Options) !void {
    assert(options.settings_directory.len <= settings_module.path_bytes_max);
    assert(options.models.directory.len <= model_store.path_bytes_max);
    assert(options.clips_directory.len <= ClipLibrary.directory_bytes_max);

    try core.signals.init();
    errdefer core.signals.deinit();

    try core.host.waiter.init();
    errdefer core.host.waiter.deinit();

    core.fields_reset(options);

    try core.updater.init(core, options.io, options.updates);
    errdefer core.updater.deinit();

    try core.models.init(core, &options.models);
    errdefer core.models.deinit();

    core.settings_load();
    core.clips_load();

    const effects_settings = choices.effects_settings_of(&core.store.current);
    const installed = core.models.installed();

    try core.effects.init(&.{
        .allocator = options.allocator,
        .depth_path = core.models.path(.depth),
        .face_path = core.models.path(.face),
        .gestures = &core.store.gestures,
        .gpu = options.gpu,
        .hair_and_clothes_path = core.models.path(.hair_and_clothes),
        .hand_path = core.models.path(.gestures),
        .installed = installed,
        .io = options.io,
        .model_path = core.models.path(.background),
        .portrait_path = core.models.path(.portrait),
        .program = Native.program_self,
        .settings = effects_settings,
    });

    errdefer core.effects.deinit();

    try core.pipeline.init(options.allocator);
    errdefer core.pipeline.deinit(options.allocator);

    try core.shutter.init(options.allocator);
    errdefer core.shutter.deinit(options.allocator);

    try core.shared.create("rigby-preview", Preview.memory_size(preview_slot_bytes));
    errdefer core.shared.deinit();

    Preview.format(core.shared.memory);
    core.preview.init(&.{ .memory = core.shared.memory, .side = .writer });

    try core.threads_start();

    core.publish();

    if (!installed.contains(.background)) {
        core.message_set(.information, message_background_install);
    }

    if (options.show) core.request(.{ .open = true });

    assert(core.video_thread != null);
    assert(core.snapshot.generation > 0);
}

fn fields_reset(core: *Core, options: *const Options) void {
    assert(options.settings_directory.len <= settings_module.path_bytes_max);
    assert(descriptor_valid(core.signals.descriptor));

    core.allocator = options.allocator;
    core.audio_thread = null;
    core.bridge.child = null;
    core.bridge.close_due = false;
    core.bridge.raise_due = false;
    core.bridge.reader_thread = null;
    core.bridge.sent = .initial;
    core.bridge.signal = .unset;
    core.bridge.writer_thread = null;
    core.clips.debounce = .init(.{ .quiet_ns = clips_quiet_ns, .wait_ns_max = clips_wait_ns_max });
    core.clips.directory = .empty;
    core.clips.library = .empty;
    core.clips.scanned = .empty;
    core.clips.sent = null;
    core.clips.wanted_folder = .empty;
    core.clips.wanted_import = .empty;
    core.clips.watch = null;
    core.collapsed = 0;

    const cpu_count = std.Thread.getCpuCount() catch |err| switch (err) {
        error.PermissionDenied, error.SystemResources, error.Unexpected, error.Unsupported => 1,
    };

    core.cpu_count = @intCast(std.math.clamp(cpu_count, 1, 1024));
    core.preview_hidden = false;
    core.sample_last = null;
    core.geometry = null;
    core.host.requests = .init(0);
    core.host.token = .empty;
    core.indicator_thread = null;
    core.instance = options.instance;
    core.io = options.io;
    core.mutex = .init;
    core.noted = .initial;
    core.session = .empty;

    core.settings_debounce = .init(.{
        .quiet_ns = settings_quiet_ns,
        .wait_ns_max = settings_wait_ns_max,
    });

    core.settings_directory = .empty;
    core.snapshot = .initial;
    core.snapshot.gpu = options.gpu;
    core.store = .empty;
    core.video.busy = false;
    core.video.camera = .empty;
    core.video.missing = false;
    core.video.output = .empty;
    core.video.running = false;
    core.video.stopping = false;
    core.video.watch = null;
    core.video_thread = null;

    core.settings_directory.set(options.settings_directory) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    core.clips.directory.set(options.clips_directory) catch |err| switch (err) {
        error.Overflow => unreachable,
    };
}

fn audio_options_of(core: *const Core) Audio.Options {
    assert(core.cpu_count >= 1);
    assert(isolation_parts_max >= 1);

    const parts = std.math.clamp(@divFloor(core.cpu_count, 2), 1, isolation_parts_max);

    const canceller = audio_module.EchoCanceller.of(.{
        .allocator = core.allocator,
        .io = core.io,
        .path = core.models.path(.echo_cancellation),
    });

    const suppressor = audio_module.Suppressor.of(.{
        .allocator = core.allocator,
        .directory = core.models.path(.noise_removal),
        .io = core.io,
    });

    const isolator = audio_module.Isolator.of(&.{
        .allocator = core.allocator,
        .io = core.io,
        .parts = parts,
        .path = core.models.path(.voice_isolation),
    });

    const converter = audio_module.Converter.of(&.{
        .allocator = core.allocator,
        .io = core.io,
        .model_path = core.models.path(.voice_conversion),
        .parts = parts,
        .program = Native.program_self,
    });

    return .{
        .canceller = canceller,
        .converter = converter,
        .denoiser = suppressor,
        .isolator = isolator,
        .mixer = mixer_options,
        .settings = core.audio_settings_of(&core.store.current, core.models.installed()),
        .strip = core.store.current.strip,
        .tune = core.store.current.tune,
        .voice = core.store.current.voice,
    };
}

fn threads_start(core: *Core) !void {
    assert(core.video_thread == null);
    assert(core.audio_thread == null);

    try core.video.waiter.init();
    errdefer core.video.waiter.deinit();

    var watch: Native.Watch = undefined;

    if (Native.cameras_watch(&watch)) {
        core.video.watch = watch;
    } else |err| {
        log.warn("rigby cannot watch for new cameras: {t}", .{err});
    }

    try core.audio.init(audio_options_of(core));
    errdefer core.audio.deinit();

    core.clip_send();

    const audio_config: std.Thread.SpawnConfig = .{ .stack_size = audio_stack_bytes };

    core.audio_thread = try std.Thread.spawn(audio_config, Audio.run, .{&core.audio});
    errdefer core.audio_stop();

    const video_config: std.Thread.SpawnConfig = .{ .stack_size = video_stack_bytes };

    core.video_thread = try std.Thread.spawn(video_config, video_run, .{core});

    const indicator_config: std.Thread.SpawnConfig = .{ .stack_size = indicator_stack_bytes };

    core.indicator.prepare();

    core.indicator_thread = std.Thread.spawn(indicator_config, Indicator.main, .{
        &core.indicator,
        core.io,
        core,
    }) catch |err| blk: {
        log.warn("the tray icon did not start: {t}", .{err});

        break :blk null;
    };

    assert(core.audio_thread != null);
}

pub fn deinit(core: *Core) void {
    assert(core.video_thread != null);
    assert(core.audio_thread != null);

    core.updater.deinit();

    if (core.bridge.child != null) core.window_close();

    core.settings_flush();

    if (core.indicator_thread) |thread| {
        core.indicator.stop(core.io);
        thread.join();
    }

    core.video_request(.{ .stop = true });
    core.video_thread.?.join();
    core.video_thread = null;
    core.audio_stop();
    core.audio.deinit();
    core.models.deinit();

    if (core.video.watch) |*watch| watch.deinit();
    if (core.clips.watch) |*watch| watch.deinit();

    core.video.waiter.deinit();
    core.shared.deinit();
    core.shutter.deinit(core.allocator);
    core.pipeline.deinit(core.allocator);
    core.effects.deinit();
    core.host.waiter.deinit();
    core.signals.deinit();
}

fn audio_stop(core: *Core) void {
    assert(core.audio_thread != null);
    assert(audio_stack_bytes > 0);

    core.audio.stop();
    core.audio_thread.?.join();
    core.audio_thread = null;
}

pub fn run(core: *Core) Exit {
    assert(core.video_thread != null);
    assert(descriptor_valid(core.signals.descriptor));

    var round: u64 = 0;

    while (round < rounds_max) : (round += 1) {
        const timeout = core.wait_timeout_ms();
        const watch: ?Native.Watch = core.clips.watch;

        const pair: Native.Waiter.Pair = .{
            .first = core.signals.descriptor,
            .second = if (watch) |found| found.descriptor else null,
        };

        const wakeup = core.host.waiter.wait_pair(pair, timeout) catch |err| {
            log.err("rigby stopped waiting for requests: {t}", .{err});

            return .quit;
        };

        if (wakeup.first) {
            if (core.signals.take()) return .quit;
        }

        if (wakeup.second) core.clips_note();

        const requests: HostRequests = @bitCast(core.host.requests.swap(0, .acq_rel));

        if (requests.quit) return .quit;
        if (requests.closed) core.window_reap();
        if (requests.open) core.window_open();
        if (requests.checked) core.updater.reap();
        if (requests.clips) core.clips_wanted_apply();
        if (requests.installed) core.models_reap();

        core.clips_settle();
        core.settings_settle();
        core.updater.step();

        if (core.relaunch_due()) return .relaunch;
    }

    unreachable;
}

pub fn model_installed(core: *Core) void {
    assert(descriptor_valid(core.signals.descriptor));
    assert(descriptor_valid(core.host.waiter.descriptor));

    core.request(.{ .installed = true });
}

pub fn update_checked(core: *Core) void {
    assert(descriptor_valid(core.signals.descriptor));
    assert(descriptor_valid(core.host.waiter.descriptor));

    core.request(.{ .checked = true });
}

fn relaunch_due(core: *Core) bool {
    assert(descriptor_valid(core.signals.descriptor));
    assert(core.shared.memory.len > 0);

    if (!core.updater.installed()) return false;
    if (core.bridge.child != null) return false;
    if (core.audio.routes_wanted_count() > 0) return false;

    return !core.camera_live();
}

fn camera_live(core: *Core) bool {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.video_thread != null);

    return core.status_of() == .live;
}

pub fn request(core: *Core, requests: HostRequests) void {
    assert(requests.padding == 0);
    assert(@as(u8, @bitCast(requests)) != 0);

    _ = core.host.requests.fetchOr(@bitCast(requests), .acq_rel);
    core.host.waiter.wake();
}

pub fn request_open(core: *Core, token: []const u8) void {
    assert(token.len <= channel.token_bytes_max);
    assert(descriptor_valid(core.signals.descriptor));

    core.host_token_set(token);
    core.request(.{ .open = true });
}

fn host_token_set(core: *Core, token: []const u8) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(token.len <= channel.token_bytes_max);

    core.host.token.set(token) catch |err| switch (err) {
        error.Overflow => unreachable,
    };
}

pub fn request_path(core: *Core, buffer: *[umbra.limits.path_bytes_max]u8) ?[]const u8 {
    assert(buffer.len == umbra.limits.path_bytes_max);
    assert(descriptor_valid(core.signals.descriptor));

    const instance = core.instance orelse return null;

    return instance.request_path(buffer);
}

pub fn request_take(core: *Core) void {
    assert(descriptor_valid(core.signals.descriptor));
    assert(channel.token_bytes_max >= umbra.Instance.token_bytes_max);

    const instance = core.instance orelse return;

    var token: umbra.Instance.Token = undefined;

    const taken = instance.take(core.io, &token) catch |err| {
        log.warn("an open request could not be read: {t}", .{err});

        return;
    };

    if (!taken) return;

    const length = @min(token.length, channel.token_bytes_max);

    core.request_open(token.bytes[0..length]);
}

pub fn request_quit(core: *Core) void {
    assert(descriptor_valid(core.signals.descriptor));
    assert(core.video_thread != null);

    core.request(.{ .quit = true });
}

fn video_run(core: *Core) void {
    assert(core.video_thread == null or descriptor_valid(core.video.waiter.descriptor));
    assert(video_stack_bytes > 0);

    var round: u64 = 0;

    while (round < rounds_max) : (round += 1) {
        switch (core.video_session()) {
            .failed => if (!core.video_wait()) return,
            .restart => {},
            .shutdown => return,
        }
    }

    unreachable;
}

fn video_session(core: *Core) Outcome {
    assert(!core.video.running);
    assert(descriptor_valid(core.video.waiter.descriptor));

    var options: Pipeline.Options = undefined;

    core.video_options(&options);

    core.pipeline.open(&options) catch |err| {
        log.warn("the camera is unavailable: {t}", .{err});
        core.video_failed(err);

        return .failed;
    };

    defer core.pipeline.close();

    if (!core.video_enter()) return .shutdown;

    const status = core.pipeline.run() catch |err| {
        core.video_leave();
        log.warn("the camera stopped: {t}", .{err});

        return .failed;
    };

    core.video_leave();

    return switch (status) {
        .restart => .restart,
        .running => unreachable,
        .shutdown => .shutdown,
    };
}

fn video_options(core: *Core, options: *Pipeline.Options) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.store.current.camera.count() <= settings_module.name_bytes_max);
    assert(!core.video.running);

    core.video.camera = core.store.current.camera;
    core.video.output = core.store.current.output;

    options.* = .{
        .camera = core.video.camera.slice(),
        .io = core.io,
        .output = core.video.output.slice(),
        .platform = .{ .wait_timeout_ms = Native.wait_timeout_forever },
        .preview = &core.preview,
        .processor = &core.effects,
        .shutter = &core.shutter,
        .target = core.store.current.resolution,
    };
}

fn video_enter(core: *Core) bool {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(!core.video.running);
    assert(core.pipeline.devices.count > 0);

    if (core.video.stopping) return false;

    core.video.busy = false;
    core.video.missing = false;
    core.video.running = true;
    core.session_record();
    core.publish_locked();

    if (core.preview.wanted()) core.pipeline.platform.control_signal(.{ .preview = true });

    assert(core.video.running);

    return true;
}

fn video_leave(core: *Core) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.video.running);
    assert(core.pipeline.output.len > 0);

    core.video.running = false;
    core.publish_locked();
}

fn video_failed(core: *Core, err: pipeline_module.Error) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(!core.video.running);
    assert(@errorName(err).len > 0);

    core.video.busy = switch (err) {
        error.DeviceBusy => true,
        else => false,
    };

    core.video.missing = !core.video.busy;
    core.publish_locked();
}

fn video_wait(core: *Core) bool {
    assert(!core.video.running);
    assert(descriptor_valid(core.video.waiter.descriptor));

    const wait: platform.interface.Wait = .{
        .descriptor = if (core.video.watch) |*watch| watch.descriptor else null,
        .timeout_ms = if (core.video.busy) retry_busy_ms else -1,
    };

    _ = core.video.waiter.wait(wait) catch |err| {
        log.err("the video thread stopped waiting: {t}", .{err});

        return false;
    };

    if (core.video.watch) |*watch| _ = watch.drain();

    return !core.video_stopping();
}

fn video_stopping(core: *Core) bool {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(!core.video.running);

    return core.video.stopping;
}

fn video_request(core: *Core, requests: Requests) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(!requests.empty());
    assert(descriptor_valid(core.video.waiter.descriptor));

    core.video_request_locked(requests);
}

fn video_request_locked(core: *Core, requests: Requests) void {
    assert(!requests.empty());
    assert(descriptor_valid(core.video.waiter.descriptor));

    if (requests.stop) core.video.stopping = true;

    if (core.video.running) {
        core.pipeline.platform.control_signal(requests);
    } else {
        core.video.waiter.wake();
    }
}

fn session_record(core: *Core) void {
    assert(core.video.running);
    assert(core.pipeline.modes.count > 0);

    var session: Session = .empty;

    for (core.pipeline.devices.slice()) |*device| {
        if (std.mem.eql(u8, device.path.slice(), core.pipeline.loopback.path.slice())) continue;
        if (!device.capture) continue;
        if (session.camera_count == snapshot_module.cameras_max) break;

        const label = &session.cameras[session.camera_count];

        label.set(device.name.slice()) catch |err| switch (err) {
            error.Overflow => unreachable,
        };

        if (std.mem.eql(u8, device.path.slice(), core.pipeline.camera.path.slice())) {
            session.camera_index = session.camera_count;
        }

        session.camera_count += 1;
    }

    session.resolution_count = snapshot_module.resolutions_of(
        core.pipeline.modes.slice(),
        &session.resolutions,
    );

    core.session = session;

    assert(core.session.camera_index < @max(core.session.camera_count, 1));
}

fn publish(core: *Core) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.audio_thread != null);
    assert(core.video_thread != null);

    core.publish_locked();
}

fn publish_locked(core: *Core) void {
    assert(core.snapshot.generation < std.math.maxInt(u64));
    assert(core.store.profiles.count <= settings_module.profiles_max);

    const snapshot = &core.snapshot;

    snapshot.generation += 1;
    snapshot.settings = core.store.current;
    snapshot.camera_count = core.session.camera_count;
    snapshot.camera_index = core.session.camera_index;
    snapshot.cameras = core.session.cameras;
    snapshot.resolution_count = core.session.resolution_count;
    snapshot.resolutions = core.session.resolutions;
    snapshot.profile_count = core.store.profiles.count;
    snapshot.gestures_taught = taught_of(&core.store.gestures);
    snapshot.appearance = core.store.appearance;
    snapshot.palettes = core.store.palettes;
    snapshot.performance_overlay = core.store.performance_overlay;
    snapshot.clips.fill(&core.clips.library, core.store.current.voice_clip.slice());

    for (core.store.profiles.slice(), 0..) |*profile, index| {
        snapshot.profiles[index].set(profile.name.slice()) catch |err| switch (err) {
            error.Overflow => unreachable,
        };
    }

    core.live_update();
    core.bridge.signal.set(core.io);
}

fn taught_of(gestures: *const Hand.Gesture.Centroids) [Hand.Gesture.slot_count]bool {
    var result: [Hand.Gesture.slot_count]bool = undefined;

    for (&result, gestures) |*taught, *gesture| {
        if (gesture.*) |*centroid| assert(Hand.Gesture.centroid_valid(centroid));

        taught.* = gesture.* != null;
    }

    return result;
}

fn live_update(core: *Core) void {
    assert(core.snapshot.generation > 0);
    assert(core.session.camera_count <= snapshot_module.cameras_max);

    const snapshot = &core.snapshot;

    snapshot.avatar_image = @fromBackingInt(@backingInt(core.effects.avatar_status_get()));
    snapshot.avatar_photo = @fromBackingInt(@backingInt(core.effects.portrait_status_get()));
    snapshot.conversion = core.audio.converter_status();
    snapshot.coverage = core.audio.microphone_coverage();
    snapshot.defaults = core.audio.defaults();
    snapshot.level = @intFromFloat(@round(core.audio.level(.microphone) * 255));
    snapshot.model_progress = core.models.progress_permille();
    snapshot.models = core.models.states;
    snapshot.monitor = core.audio.monitoring();
    snapshot.image = @fromBackingInt(@backingInt(core.effects.image_status_get()));
    snapshot.status = core.status_of();
    snapshot.tune = core.audio.tune_status(.microphone);
}

fn status_of(core: *const Core) snapshot_module.Status {
    assert(core.session.camera_count <= snapshot_module.cameras_max);
    assert(descriptor_valid(core.video.waiter.descriptor));

    if (core.video.missing) return .missing;
    if (!core.video.running) return .idle;

    const still = core.pipeline.observed.still.load(.acquire);

    return switch (core.pipeline.observed.state_get()) {
        .idle => .idle,
        .streaming => if (still) .shutter_closed else .live,
    };
}

fn live_refresh(core: *Core) void {
    assert(core.snapshot.generation > 0);
    assert(core.bridge.child != null);

    const previous = .{
        .avatar_image = core.snapshot.avatar_image,
        .avatar_photo = core.snapshot.avatar_photo,
        .conversion = core.snapshot.conversion,
        .coverage = core.snapshot.coverage,
        .defaults = core.snapshot.defaults,
        .image = core.snapshot.image,
        .level = core.snapshot.level,
        .model_progress = core.snapshot.model_progress,
        .models = core.snapshot.models,
        .monitor = core.snapshot.monitor,
        .performance = core.snapshot.performance,
        .recording = core.snapshot.recording,
        .status = core.snapshot.status,
        .tune = core.snapshot.tune,
    };

    core.live_update();
    core.performance_refresh();
    core.recording_refresh();

    const snapshot = &core.snapshot;
    var changed = snapshot.level != previous.level;

    if (snapshot.status != previous.status) changed = true;
    if (snapshot.image != previous.image) changed = true;
    if (snapshot.avatar_image != previous.avatar_image) changed = true;
    if (snapshot.avatar_photo != previous.avatar_photo) changed = true;
    if (snapshot.conversion != previous.conversion) changed = true;
    if (snapshot.coverage != previous.coverage) changed = true;
    if (snapshot.defaults != previous.defaults) changed = true;
    if (snapshot.monitor != previous.monitor) changed = true;
    if (snapshot.tune != previous.tune) changed = true;
    if (snapshot.model_progress != previous.model_progress) changed = true;
    if (!std.meta.eql(snapshot.models, previous.models)) changed = true;
    if (!std.meta.eql(snapshot.performance, previous.performance)) changed = true;
    if (!std.meta.eql(snapshot.recording, previous.recording)) changed = true;
    if (changed) snapshot.generation += 1;

    core.note_raise();
}

fn note_raise(core: *Core) void {
    assert(core.snapshot.generation > 0);
    assert(core.bridge.child != null);

    const note = core.noted.observe(.of(&core.snapshot));

    if (note) |shown| core.message_set_locked(shown.kind(), note_text(shown));
}

fn note_text(note: snapshot_module.Note) []const u8 {
    const result = switch (note) {
        .avatar_failed => message_avatar_failed,
        .clip_failed => message_clip_failed,
        .clip_missing => message_clip_missing,
        .clip_short => message_clip_short,
        .conversion_failed => message_conversion_failed,
        .conversion_slow => message_conversion_slow,
        .image_failed => message_image_failed,
        .microphone_blocked => message_microphone_blocked,
        .microphone_refused => message_microphone_refused,
        .photo_face_missing => message_photo_face_missing,
        .photo_failed => message_photo_failed,
    };

    assert(result.len > 0);
    assert(result.len <= snapshot_module.Text.capacity_max);

    return result;
}

fn recording_refresh(core: *Core) void {
    assert(core.snapshot.generation > 0);
    assert(core.bridge.child != null);

    if (!core.snapshot.recording.active()) return;

    const recording = core.effects.recording_get() orelse return;
    const state = recording.state();

    core.snapshot.recording = .{
        .progress_permille = @intFromFloat(@round(recording.progress() * 1000)),
        .slot = @intCast(recording.slot),
        .state = switch (state) {
            .waiting => .waiting,
            .recording => .recording,
            .done => .done,
            .failed => .failed,
        },
    };

    switch (state) {
        .waiting, .recording => return,
        .done => core.gesture_learn(recording.slot, &recording.centroid()),
        .failed => {},
    }

    core.effects.recording_stop();
    core.video_request_locked(.{ .update = true });
}

fn gesture_learn(core: *Core, slot: u32, centroid: *const Hand.Gesture.Centroid) void {
    assert(slot < Hand.Gesture.slot_count);
    assert(Hand.Gesture.centroid_valid(centroid));

    core.store.gestures[slot] = centroid.*;
    core.settings_save_schedule_locked();
    core.effects.gestures_set(&core.store.gestures);
    core.snapshot.gestures_taught = taught_of(&core.store.gestures);

    assert(core.snapshot.gestures_taught[slot]);
}

fn performance_refresh(core: *Core) void {
    assert(core.bridge.child != null);
    assert(core.cpu_count > 0);

    const now = std.Io.Clock.awake.now(core.io);
    const nanoseconds: u64 = @intCast(@max(now.nanoseconds, 0));

    if (core.sample_last) |*last| {
        if (nanoseconds -| last.nanoseconds < performance.interval_nanoseconds) return;
    }

    const sample = core.sample_take(nanoseconds);

    if (core.sample_last) |*last| {
        core.snapshot.performance = performance.performance_of(&.{
            .cpus = core.cpu_count,
            .current = &sample,
            .previous = last,
            .ticks_per_second = Native.cpu_ticks_per_second,
        });
    }

    core.sample_last = sample;
}

fn sample_take(core: *const Core, nanoseconds: u64) performance.Sample {
    assert(core.bridge.child != null);
    assert(nanoseconds > 0);

    const child = core.effects.gpu_child_id();
    const gpu: i32 = if (child > 0) child else performance.absent;

    const window: i32 = if (core.bridge.child.?.id) |process|
        Native.process_id(process)
    else
        performance.absent;

    const ids = [performance.process_count]i32{ performance.self, window, gpu };
    var processes: [performance.process_count]performance.Process = undefined;

    for (&processes, ids) |*process, id| {
        process.* = .{ .id = performance.absent, .ticks = 0 };

        if (id == performance.absent) continue;

        const ticks = Native.process_cpu_ticks(id) orelse continue;

        process.* = .{ .id = id, .ticks = ticks };
    }

    return .{
        .delivered = core.pipeline.observed.delivered.load(.acquire),
        .gpu_busy_microseconds = core.effects.gpu_busy_microseconds(),
        .gpu_used = gpu != performance.absent,
        .nanoseconds = nanoseconds,
        .processes = processes,
    };
}

fn message_set(core: *Core, kind: snapshot_module.Message.Kind, text: []const u8) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(text.len > 0);
    assert(text.len <= snapshot_module.text_bytes_max);

    core.message_set_locked(kind, text);
}

fn message_set_locked(core: *Core, kind: snapshot_module.Message.Kind, text: []const u8) void {
    assert(text.len > 0);
    assert(text.len <= snapshot_module.text_bytes_max);

    const message = &core.snapshot.message;

    message.generation = core.snapshot.generation + 1;
    message.kind = kind;
    message.text = .empty;

    message.text.set(text) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    core.publish_locked();
}

fn settings_load(core: *Core) void {
    assert(core.settings_directory.count() <= settings_module.path_bytes_max);
    assert(core.store.profiles.count == 0);

    var path_buffer: [settings_module.path_bytes_max + 32]u8 = undefined;

    const path = core.settings_path(&path_buffer, settings_name) orelse return;
    const directory = std.Io.Dir.cwd();

    const source = directory.readFile(core.io, path, &core.scratch.source) catch |err| {
        switch (err) {
            error.FileNotFound => {},
            else => log.warn("{s} was not read: {t}", .{ path, err }),
        }

        return;
    };

    if (source.len == core.scratch.source.len) {
        log.warn("{s} is larger than {d} bytes, so rigby uses its defaults", .{
            path,
            settings_module.file_bytes_max,
        });

        return;
    }

    settings_module.decode(&core.store, &core.scratch, source) catch {
        log.warn("{s} is malformed, so rigby uses its defaults", .{path});
    };
}

fn settings_save_schedule_locked(core: *Core) void {
    assert(core.store.profiles.count <= settings_module.profiles_max);
    assert(core.settings_directory.count() <= settings_module.path_bytes_max);

    core.settings_debounce.note(core.clock_ns());
    core.request(.{ .save = true });
}

fn settings_settle(core: *Core) void {
    assert(descriptor_valid(core.signals.descriptor));
    assert(core.settings_directory.count() <= settings_module.path_bytes_max);

    if (core.settings_ready()) core.settings_flush();
}

fn settings_ready(core: *Core) bool {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    return core.settings_debounce.ready(core.clock_ns());
}

fn settings_flush(core: *Core) void {
    assert(core.settings_directory.count() <= settings_module.path_bytes_max);
    assert(descriptor_valid(core.signals.descriptor));

    var path_buffer: [settings_module.path_bytes_max + 32]u8 = undefined;
    var temporary_buffer: [settings_module.path_bytes_max + 32]u8 = undefined;

    const text = core.settings_encode() orelse return;
    const path = core.settings_path(&path_buffer, settings_name) orelse return;
    const temporary = core.settings_path(&temporary_buffer, settings_temporary) orelse return;

    core.file_replace(&.{ .path = path, .temporary = temporary, .text = text }) catch |err| {
        log.err("the settings were not saved to {s}: {t}", .{ path, err });
    };
}

fn settings_encode(core: *Core) ?[]const u8 {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.store.profiles.count <= settings_module.profiles_max);

    if (core.settings_debounce.due_ns() == null) return null;

    core.settings_debounce.clear();

    if (core.settings_directory.count() == 0) return null;

    return settings_module.encode(&core.store, &core.scratch) catch |err| {
        log.err("the settings were not encoded: {t}", .{err});

        return null;
    };
}

fn file_replace(core: *Core, replacement: *const Replacement) !void {
    assert(replacement.text.len > 0);
    assert(replacement.path.len > 0);

    const directory = std.Io.Dir.cwd();

    try directory.createDirPath(core.io, core.settings_directory.slice());

    {
        const options: std.Io.Dir.CreateFileOptions = .{ .truncate = true };
        const file = try directory.createFile(core.io, replacement.temporary, options);
        defer file.close(core.io);

        try file.writeStreamingAll(core.io, replacement.text);
        try file.sync(core.io);
    }

    try directory.rename(replacement.temporary, directory, replacement.path, core.io);
}

fn settings_path(core: *const Core, buffer: []u8, name: []const u8) ?[]const u8 {
    assert(name.len > 0);
    assert(buffer.len > name.len);

    const directory = core.settings_directory.slice();

    if (directory.len == 0) return null;

    return std.mem.print(buffer, "{s}/{s}", .{ directory, name }) catch |err| switch (err) {
        error.NoSpaceLeft => null,
    };
}

fn window_open(core: *Core) void {
    assert(descriptor_valid(core.signals.descriptor));
    assert(core.shared.memory.len > 0);

    if (core.bridge.child != null) return core.window_raise();

    core.window_prepare();
    core.clips_refresh();
    core.window_spawn();
}

fn window_raise(core: *Core) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.bridge.child != null);

    core.bridge.raise_token = core.host.token;
    core.bridge.raise_due = true;
    core.host.token = .empty;
    core.bridge.signal.set(core.io);
}

fn window_prepare(core: *Core) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.bridge.child == null);

    core.bridge.start_token = core.host.token;
    core.bridge.close_due = false;
    core.bridge.raise_due = false;
    core.host.token = .empty;
}

fn window_spawn(core: *Core) void {
    assert(core.bridge.child == null);
    assert(core.bridge.reader_thread == null);

    const argv = [_][]const u8{ Native.program_self, channel.window_argument };

    const preview_file: std.Io.File = .{
        .flags = .{ .nonblocking = false },
        .handle = core.shared.descriptor,
    };

    core.bridge.child = child_module.spawn(core.io, &.{
        .argv = &argv,
        .inherit_files = &.{preview_file},
        .stderr = .inherit,
        .stdin = .pipe,
        .stdout = .pipe,
    }) catch |err| {
        log.err("the window did not start: {t}", .{err});

        return;
    };

    core.choices_reset();
    core.bridge.signal.reset();
    core.bridge.sent = .initial;
    core.audio.meter(true);

    const config: std.Thread.SpawnConfig = .{ .stack_size = bridge_stack_bytes };

    core.bridge.writer_thread = std.Thread.spawn(
        config,
        writer_run,
        .{core},
    ) catch |err| switch (err) {
        error.LockedMemoryLimitExceeded,
        error.OutOfMemory,
        error.SystemResources,
        error.ThreadQuotaExceeded,
        error.Unexpected,
        => null,
    };

    core.bridge.reader_thread = std.Thread.spawn(
        config,
        reader_run,
        .{core},
    ) catch |err| switch (err) {
        error.LockedMemoryLimitExceeded,
        error.OutOfMemory,
        error.SystemResources,
        error.ThreadQuotaExceeded,
        error.Unexpected,
        => null,
    };

    if (core.bridge.writer_thread == null) return core.window_failed();
    if (core.bridge.reader_thread == null) return core.window_failed();
}

fn choices_reset(core: *Core) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.bridge.child != null);

    core.snapshot.choices_applied = 0;
}

fn window_failed(core: *Core) void {
    assert(core.bridge.child != null);
    assert(descriptor_valid(core.signals.descriptor));

    log.err("the window threads did not start", .{});
    core.window_close();
}

fn window_close(core: *Core) void {
    assert(core.bridge.child != null);
    assert(descriptor_valid(core.signals.descriptor));

    core.close_request();

    if (core.bridge.writer_thread) |thread| thread.join();

    core.bridge.writer_thread = null;
    core.bridge.child.?.kill(core.io);
    core.window_reap();
}

fn close_request(core: *Core) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.bridge.child != null);

    core.bridge.close_due = true;
    core.bridge.signal.set(core.io);
}

fn window_reap(core: *Core) void {
    assert(descriptor_valid(core.signals.descriptor));

    if (core.bridge.child == null) return;

    core.close_request();

    if (core.bridge.writer_thread) |thread| thread.join();
    if (core.bridge.reader_thread) |thread| thread.join();

    var child = core.bridge.child.?;

    if (child.id != null) {
        _ = child_module.reap(&child, core.io) catch |err| {
            log.warn("the window process was not reaped: {t}", .{err});
        };
    }

    core.bridge.child = null;
    core.bridge.reader_thread = null;
    core.bridge.writer_thread = null;
    core.preview_set(false);
    core.audio.meter(false);
    core.window_state_reset();
    core.settings_flush();

    assert(core.bridge.child == null);
}

fn window_state_reset(core: *Core) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.bridge.child == null);

    core.sample_last = null;
    core.snapshot.performance = .none;
    core.recording_end();
}

fn preview_set(core: *Core, on: bool) void {
    assert(core.shared.memory.len > 0);
    assert(core.preview.slot_bytes > 0);

    if (core.preview.wanted() == on) return;

    core.preview.want(on);
    core.video_request(.{ .preview = true });
}

fn writer_run(core: *Core) void {
    assert(core.bridge.child != null);
    assert(core.bridge.child.?.stdin != null);

    const input = core.bridge.child.?.stdin.?;

    var file_writer = input.writerStreaming(core.io, &core.bridge.writer_buffer);
    const writer = &file_writer.interface;
    const start = core.start_of();

    channel.send(ToWindow, writer, &.{ .start = start }) catch |err| {
        log.warn("the window did not take its start: {t}", .{err});

        return;
    };

    var round: u64 = 0;

    while (round < message_rounds_max) : (round += 1) {
        if (!core.signal_wait()) return;
        if (!core.writer_round(writer)) return;
    }

    unreachable;
}

fn signal_wait(core: *Core) bool {
    const timeout: std.Io.Timeout = .{
        .duration = .{ .clock = .awake, .raw = .fromMilliseconds(refresh_interval_ms) },
    };

    core.bridge.signal.waitTimeout(core.io, timeout) catch |err| switch (err) {
        error.Timeout => {},
        error.Canceled => return false,
    };

    core.bridge.signal.reset();

    assert(core.bridge.child != null);

    return true;
}

fn writer_round(core: *Core, writer: *std.Io.Writer) bool {
    assert(core.bridge.child != null);
    assert(stream_buffer_bytes > 0);

    const work = core.work_take();

    if (work.close) {
        channel.send(ToWindow, writer, &.close) catch |err| {
            log.debug("the window had already gone: {t}", .{err});
        };

        return false;
    }

    if (work.snapshot) {
        channel.send(
            ToWindow,
            writer,
            &.{ .snapshot = core.bridge.sent },
        ) catch |err| switch (err) {
            error.WriteFailed => return false,
        };
    }

    if (work.raise) {
        channel.send(ToWindow, writer, &.{ .raise = work.token }) catch |err| switch (err) {
            error.WriteFailed => return false,
        };
    }

    return true;
}

fn work_take(core: *Core) Work {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.bridge.child != null);
    assert(core.snapshot.generation >= core.bridge.sent.generation);

    core.live_refresh();

    const work: Work = .{
        .close = core.bridge.close_due,
        .raise = core.bridge.raise_due,
        .snapshot = core.snapshot.generation != core.bridge.sent.generation,
        .token = core.bridge.raise_token,
    };

    if (work.snapshot) core.bridge.sent = core.snapshot;

    core.bridge.raise_due = false;

    return work;
}

fn start_of(core: *Core) channel.Start {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(descriptor_valid(core.shared.descriptor));
    assert(core.shared.memory.len > 0);

    return .{
        .appearance = core.store.appearance,
        .collapsed = core.collapsed,
        .geometry = core.geometry,
        .preview_descriptor = platform.interface.descriptor_encode(core.shared.descriptor),
        .preview_hidden = core.preview_hidden,
        .preview_size = core.shared.memory.len,
        .token = core.bridge.start_token,
    };
}

fn reader_run(core: *Core) void {
    assert(core.bridge.child != null);
    assert(core.bridge.child.?.stdout != null);

    const output = core.bridge.child.?.stdout.?;

    var file_reader = output.readerStreaming(core.io, &core.bridge.reader_buffer);
    var round: u64 = 0;

    while (round < message_rounds_max) : (round += 1) {
        var message: FromWindow = undefined;

        channel.receive(FromWindow, &file_reader.interface, &message) catch |err| switch (err) {
            error.EndOfStream => break,
            else => {
                log.warn("the window sent an unreadable message: {t}", .{err});

                break;
            },
        };

        core.window_apply(&message);
    }

    core.request(.{ .closed = true });
}

fn window_apply(core: *Core, message: *const FromWindow) void {
    assert(core.bridge.child != null);
    assert(core.shared.memory.len > 0);

    switch (message.*) {
        .choice => |*choice| core.choice_take(choice),
        .chooser_failed => core.message_set(.failure, message_chooser_failed),
        .clip_folder => |*path| core.clip_folder_want(path.slice()),
        .clip_import => |*path| core.clip_import_want(path.slice()),
        .folder_failed => core.message_set(.failure, message_folder_failed),
        .collapsed => |collapsed| core.collapsed_set(collapsed),
        .default_device => |wanted| {
            const route = std.enums.fromInt(AudioRoute, wanted.route) orelse return;
            const on = snapshot_module.flag_of(wanted.on) orelse return;

            core.audio.default_set(route, on);
        },
        .geometry => |*geometry| {
            if (geometry.width == 0) return;
            if (geometry.height == 0) return;

            core.geometry_set(geometry);
        },
        .gesture_record => |*wanted| core.gesture_record(wanted),
        .model_cancel => core.model_cancel(),
        .model_install => |byte| {
            const model = std.enums.fromInt(Model, byte) orelse return;

            core.model_install(model);
        },
        .model_remove => |byte| {
            const model = std.enums.fromInt(Model, byte) orelse return;

            core.model_remove(model);
        },
        .monitor => |byte| {
            const on = snapshot_module.flag_of(byte) orelse return;

            core.audio.monitor(on);
        },
        .preview => |byte| {
            const on = snapshot_module.flag_of(byte) orelse return;

            core.preview_hidden_set(!on);
            core.preview_set(on);
        },
        .react => |byte| {
            const name = std.enums.fromInt(Emoji.Name, byte) orelse return;

            core.react(name);
        },
    }
}

fn collapsed_set(core: *Core, collapsed: u8) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.bridge.child != null);

    core.collapsed = collapsed;
}

fn geometry_set(core: *Core, geometry: *const channel.Geometry) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(geometry.width > 0);
    assert(geometry.height > 0);

    core.geometry = geometry.*;
}

fn model_cancel(core: *Core) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(descriptor_valid(core.models.waiter.descriptor));

    core.models.cancel();
}

fn preview_hidden_set(core: *Core, hidden: bool) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.bridge.child != null);

    core.preview_hidden = hidden;
}

fn react(core: *Core, name: Emoji.Name) void {
    assert(core.bridge.child != null);
    assert(@backingInt(name) < Emoji.name_count);

    core.effects.react(name);
    core.video_request(.{ .update = true });
}

fn gesture_record(core: *Core, wanted: *const snapshot_module.GestureRecord) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.bridge.child != null);
    assert(core.snapshot.generation > 0);

    const on = snapshot_module.flag_of(wanted.on) orelse return;

    if (wanted.slot >= Hand.Gesture.slot_count) return;
    if (on) return core.recording_begin(wanted.slot);

    core.recording_end();
}

fn recording_begin(core: *Core, slot: u32) void {
    assert(slot < Hand.Gesture.slot_count);
    assert(core.snapshot.generation > 0);

    if (!core.models.installed().contains(.gestures)) return;

    core.effects.recording_start(slot);

    core.snapshot.recording = .{
        .progress_permille = 0,
        .slot = @intCast(slot),
        .state = .waiting,
    };

    core.snapshot.generation += 1;
    core.bridge.signal.set(core.io);
    core.video_request_locked(.{ .update = true });
}

fn recording_end(core: *Core) void {
    assert(core.snapshot.generation > 0);
    assert(descriptor_valid(core.video.waiter.descriptor));

    if (core.snapshot.recording.state == .idle) return;

    core.effects.recording_stop();
    core.snapshot.recording = .idle;
    core.snapshot.generation += 1;
    core.bridge.signal.set(core.io);
    core.video_request_locked(.{ .update = true });
}

fn model_install(core: *Core, model: Model) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.bridge.child != null);
    assert(descriptor_valid(core.models.waiter.descriptor));

    core.models.install(model) catch |err| {
        const text = switch (err) {
            error.DirectoryMissing => message_models_folder_missing,
            error.ThreadFailed => installer.Exit.failed.message(),
        };

        return core.message_set_locked(.failure, text);
    };

    core.publish_locked();
}

fn model_remove(core: *Core, model: Model) void {
    assert(core.bridge.child != null);
    assert(descriptor_valid(core.models.waiter.descriptor));

    const installed = core.model_delete(model) orelse return;

    core.models_apply(model, installed);
}

fn model_delete(core: *Core, model: Model) ?Model.Set {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.snapshot.generation > 0);

    core.models.remove(model) catch |err| {
        log.warn("the {s} model was not removed: {t}", .{ model.label(), err });
        core.message_set_locked(.failure, message_model_remove_failed);

        return null;
    };

    const installed = core.models.installed();

    core.publish_locked();

    return installed;
}

fn models_reap(core: *Core) void {
    assert(descriptor_valid(core.signals.descriptor));
    assert(descriptor_valid(core.models.waiter.descriptor));

    const installation = core.installation_take() orelse return;

    core.models_apply(installation.model, installation.installed);
}

fn installation_take(core: *Core) ?Installation {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.snapshot.generation > 0);

    const reaped = core.models.reap() orelse return null;
    const installed = core.models.installed();
    const exit = reaped.exit orelse .installed;
    const succeeded = reaped.exit != null and exit == .installed;

    if (exit != .installed) core.message_set_locked(.failure, exit.message());
    if (succeeded) core.hint_dismiss(reaped.model);

    core.publish_locked();

    if (!succeeded) return null;

    return .{ .installed = installed, .model = reaped.model };
}

fn hint_dismiss(core: *Core, model: Model) void {
    assert(core.snapshot.generation > 0);
    assert(core.snapshot.message.text.count() <= snapshot_module.text_bytes_max);

    if (model != .background) return;

    const text = core.snapshot.message.text.slice();

    if (std.mem.eql(u8, text, message_background_install)) core.snapshot.message = .none;
}

fn models_apply(core: *Core, model: Model, installed: Model.Set) void {
    assert(descriptor_valid(core.video.waiter.descriptor));
    assert(installed.count() <= std.enums.values(Model).len);

    switch (model) {
        .background, .depth, .face, .gestures, .hair_and_clothes, .portrait => {
            core.effects.installed_set(installed);
            core.video_request(.{ .update = true });
        },
        .echo_cancellation => core.audio.canceller_reload(),
        .noise_removal => core.audio.denoiser_reload(),
        .voice_isolation => core.audio.isolator_reload(),
        .voice_conversion => core.audio_reconfigure(installed),
    }
}

fn audio_reconfigure(core: *Core, installed: Model.Set) void {
    assert(installed.count() <= std.enums.values(Model).len);
    assert(core.snapshot.generation > 0);

    const settings = core.settings_get();

    core.audio.configure(core.audio_settings_of(&settings, installed));
}

fn settings_get(core: *Core) settings_module.Settings {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    return core.store.current;
}

fn audio_settings_of(
    core: *const Core,
    settings: *const settings_module.Settings,
    installed: Model.Set,
) audio_module.pipeline.Settings {
    assert(installed.count() <= std.enums.values(Model).len);
    assert(settings.noise_removal_strength <= 1);

    var result = choices.audio_settings_of(settings);

    if (!result.voice_conversion) return result;
    if (!core.snapshot.gpu) result.voice_conversion = false;
    if (!installed.contains(.voice_conversion)) result.voice_conversion = false;

    assert(result.valid());

    return result;
}

fn choice_take(core: *Core, choice: *const snapshot_module.Choice) void {
    const applied = core.choice_apply(choice) catch |err| {
        log.warn("the window sent a choice rigby refused: {t}", .{err});

        return;
    };

    core.outcome_apply(applied.outcome, &applied.settings, applied.installed);
}

fn choice_apply(core: *Core, choice: *const snapshot_module.Choice) choices.Error!Applied {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.store.profiles.count <= settings_module.profiles_max);
    assert(core.session.camera_count <= snapshot_module.cameras_max);

    var cameras: [snapshot_module.cameras_max][]const u8 = undefined;

    for (core.session.cameras[0..core.session.camera_count], 0..) |*camera, index| {
        cameras[index] = camera.slice();
    }

    const context: choices.Context = .{
        .cameras = cameras[0..core.session.camera_count],
        .clips = &core.clips.library,
        .resolutions = core.session.resolutions[0..core.session.resolution_count],
    };

    const outcome = choices.apply(&core.store, choice, &context) catch |err| {
        core.snapshot.choices_applied += 1;
        core.publish_locked();

        return err;
    };

    core.snapshot.choices_applied += 1;

    if (outcome.dismiss) core.message_dismiss(choice.dismiss);
    if (outcome.save) core.settings_save_schedule_locked();
    if (outcome.reconfigure) core.reconfigure_note();
    if (outcome.voice_clip) core.clip_send_locked();

    const applied: Applied = .{
        .installed = core.models.installed(),
        .outcome = outcome,
        .settings = core.store.current,
    };

    core.publish_locked();

    return applied;
}

fn outcome_apply(
    core: *Core,
    outcome: choices.Outcome,
    settings: *const settings_module.Settings,
    installed: Model.Set,
) void {
    assert(outcome.padding == 0);
    assert(settings.blur_strength <= 1);
    assert(installed.count() <= std.enums.values(Model).len);

    if (outcome.effects) {
        const effects = choices.effects_settings_of(settings);

        core.effects.configure(&effects);
        core.video_request(.{ .update = true });
    }

    if (outcome.audio) {
        core.audio.voice_configure(settings.voice);
        core.audio.tune_configure(&settings.tune);
        core.audio.strip_configure(settings.strip);
        core.audio.configure(core.audio_settings_of(settings, installed));
    }

    if (outcome.reconfigure) core.video_request(.{ .reconfigure = true });
}

fn wait_timeout_ms(core: *Core) i32 {
    assert(descriptor_valid(core.signals.descriptor));
    assert(descriptor_valid(core.host.waiter.descriptor));

    const updater = core.updater.timeout_ms();
    const clips = core.clips.debounce.timeout_ms(core.clock_ns());
    const settings = core.settings_timeout_ms();

    return timeout_earliest(&.{ updater, clips, settings });
}

fn settings_timeout_ms(core: *Core) i32 {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    return core.settings_debounce.timeout_ms(core.clock_ns());
}

fn timeout_earliest(timeouts: []const i32) i32 {
    assert(timeouts.len > 0);
    assert(timeouts.len <= 8);

    var result: i32 = -1;

    for (timeouts) |timeout| {
        assert(timeout >= -1);

        if (timeout < 0) continue;
        if (result < 0) {
            result = timeout;
        } else {
            result = @min(result, timeout);
        }
    }

    return result;
}

fn clips_note(core: *Core) void {
    assert(core.clips.watch != null);
    assert(descriptor_valid(core.signals.descriptor));

    const clips = &core.clips;

    if (clips.watch.?.drain() == 0) {
        log.warn("the clip folder watch failed, so rigby rereads it when the window opens", .{});
        clips.watch.?.deinit();
        clips.watch = null;

        return;
    }

    clips.debounce.note(core.clock_ns());
}

fn clips_settle(core: *Core) void {
    assert(descriptor_valid(core.signals.descriptor));
    assert(core.clips.directory.count() <= ClipLibrary.directory_bytes_max);

    if (!core.clips.debounce.ready(core.clock_ns())) return;

    core.clips_refresh();
}

fn clock_ns(core: *const Core) u64 {
    const now = std.Io.Clock.awake.now(core.io);
    const result: u64 = @intCast(@max(now.nanoseconds, 0));

    assert(result > 0);

    return result;
}

fn clips_refresh(core: *Core) void {
    assert(descriptor_valid(core.signals.descriptor));
    assert(core.clips.directory.count() <= ClipLibrary.directory_bytes_max);

    core.clips_scan();
    core.clips_adopt();
}

fn clips_adopt(core: *Core) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(core.clips.scanned.count <= ClipLibrary.clips_max);

    if (!core.clips.library.adopt(&core.clips.scanned)) return;

    core.publish_locked();
    core.clip_send_locked();
}

fn clips_load(core: *Core) void {
    assert(core.store.clip_folder.count() <= ClipLibrary.directory_bytes_max);
    assert(core.clips.library.count == 0);

    if (core.store.clip_folder.count() > 0) core.clips.directory = core.store.clip_folder;

    core.clips_scan();

    _ = core.clips.library.adopt(&core.clips.scanned);
}

fn clips_scan(core: *Core) void {
    assert(core.clips.directory.count() <= ClipLibrary.directory_bytes_max);
    assert(core.clips.scanned.count <= ClipLibrary.clips_max);

    const clips = &core.clips;
    const directory = clips.directory.slice();

    clips.debounce.clear();
    clips.scanned.count = 0;

    if (directory.len == 0) return;

    core.clips_watch_open();

    clips.scanned.scan(core.io, directory) catch |err| switch (err) {
        error.DirectoryUnreadable => assert(clips.scanned.count == 0),
    };

    core.clips_watch_groups();
}

fn clips_watch_groups(core: *Core) void {
    assert(core.clips.scanned.group_count <= ClipLibrary.groups_max);
    assert(core.clips.directory.count() > 0);

    const clips = &core.clips;

    if (clips.watch == null) return;

    const directory = clips.directory.slice();

    for (clips.scanned.groups[0..clips.scanned.group_count]) |*group| {
        var buffer: [ClipLibrary.path_bytes_max + 1]u8 = undefined;
        const parts = .{ directory, group.slice() };

        const path = std.mem.printSentinel(&buffer, "{s}/{s}", parts, 0) catch |err| switch (err) {
            error.NoSpaceLeft => unreachable,
        };

        clips.watch.?.add(path, .changes) catch |err| {
            log.warn("rigby cannot watch the clip folder {s}: {t}", .{ path, err });
        };
    }
}

fn clip_folder_want(core: *Core, path: []const u8) void {
    assert(path.len <= settings_module.path_bytes_max);
    assert(descriptor_valid(core.signals.descriptor));

    if (!settings_module.clip_folder_valid(path)) {
        log.warn("the window sent a clip folder rigby cannot use", .{});

        return core.message_set(.failure, message_clip_folder_refused);
    }

    core.wanted_folder_set(path);
    core.request(.{ .clips = true });
}

fn wanted_folder_set(core: *Core, path: []const u8) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(settings_module.clip_folder_valid(path));

    core.clips.wanted_folder.set(path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };
}

fn clip_import_want(core: *Core, path: []const u8) void {
    assert(path.len <= settings_module.path_bytes_max);
    assert(descriptor_valid(core.signals.descriptor));

    if (!std.Io.Dir.path.isAbsolute(path)) {
        log.warn("the window sent a voice clip path that is not absolute", .{});

        return core.message_set(.failure, message_clip_import_failed);
    }

    core.wanted_import_set(path);
    core.request(.{ .clips = true });
}

fn wanted_import_set(core: *Core, path: []const u8) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(path.len <= settings_module.path_bytes_max);
    assert(std.Io.Dir.path.isAbsolute(path));

    core.clips.wanted_import.set(path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };
}

fn clips_wanted_apply(core: *Core) void {
    assert(descriptor_valid(core.signals.descriptor));
    assert(core.clips.directory.count() <= ClipLibrary.directory_bytes_max);

    const wanted = core.clips_wanted_take();

    if (wanted.folder.count() > 0) core.clip_folder_set(wanted.folder.slice());
    if (wanted.import.count() > 0) core.clip_import(wanted.import.slice());
}

fn clips_wanted_take(core: *Core) ClipsWanted {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    const wanted: ClipsWanted = .{
        .folder = core.clips.wanted_folder,
        .import = core.clips.wanted_import,
    };

    core.clips.wanted_folder = .empty;
    core.clips.wanted_import = .empty;

    return wanted;
}

fn clip_folder_set(core: *Core, path: []const u8) void {
    assert(settings_module.clip_folder_valid(path));
    assert(path.len <= ClipLibrary.directory_bytes_max);

    core.clip_folder_store(path);
    core.clips_refresh();

    log.info("the clip folder is now {s}", .{path});
}

fn clip_folder_store(core: *Core, path: []const u8) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(path.len <= ClipLibrary.directory_bytes_max);

    core.clips.directory.set(path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    core.store.clip_folder = core.clips.directory;
    core.settings_save_schedule_locked();
}

fn clip_import(core: *Core, path: []const u8) void {
    assert(path.len > 0);
    assert(std.Io.Dir.path.isAbsolute(path));

    const directory = core.clips.directory.slice();
    var inside: ClipLibrary.Name = .empty;

    if (core.clip_relative(path, &inside)) {
        core.clips_refresh();

        return core.clip_select(inside.slice());
    }

    const name = std.Io.Dir.path.basename(path);

    if (directory.len == 0) return core.clip_import_refuse(path);
    if (!ClipLibrary.file_name_valid(name)) return core.clip_import_refuse(path);

    var target: ClipLibrary.Name = .empty;

    core.clip_copy(&.{ .name = name, .source = path }, &target) catch |err| {
        log.warn("the voice clip {s} was not added: {t}", .{ path, err });

        return core.message_set(.failure, message_clip_import_failed);
    };

    core.clips_refresh();
    core.clip_select(target.slice());
}

fn clip_import_refuse(core: *Core, path: []const u8) void {
    assert(path.len > 0);
    assert(path.len <= settings_module.path_bytes_max);

    log.warn("the voice clip {s} is not a WAV file rigby can add", .{path});
    core.message_set(.failure, message_clip_import_failed);
}

fn clip_relative(core: *const Core, path: []const u8, name: *ClipLibrary.Name) bool {
    assert(core.clips.directory.count() <= ClipLibrary.directory_bytes_max);
    assert(path.len > 0);

    const directory = core.clips.directory.slice();

    if (directory.len == 0) return false;
    if (path.len <= directory.len + 1) return false;
    if (!std.mem.startsWith(u8, path, directory)) return false;
    if (!std.Io.Dir.path.isSep(path[directory.len])) return false;

    const relative = path[directory.len + 1 ..];

    if (relative.len > ClipLibrary.name_bytes_max) return false;

    var buffer: [ClipLibrary.name_bytes_max]u8 = undefined;
    const spelled = buffer[0..relative.len];

    for (spelled, relative) |*target, byte| {
        target.* = if (std.Io.Dir.path.isSep(byte)) '/' else byte;
    }

    if (!ClipLibrary.name_valid(spelled)) return false;

    name.set(spelled) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    return true;
}

fn clip_copy(core: *Core, copy: *const ClipCopy, target: *ClipLibrary.Name) !void {
    assert(std.Io.Dir.path.isAbsolute(copy.source));
    assert(ClipLibrary.file_name_valid(copy.name));
    assert(core.clips.directory.count() > 0);

    const cwd = std.Io.Dir.cwd();
    const stat = try cwd.statFile(core.io, copy.source, .{ .follow_symlinks = true });

    if (stat.kind != .file) return error.ClipNotFile;
    if (stat.size > clip_import_bytes_max) return error.ClipTooLarge;

    const folder_options: std.Io.Dir.OpenOptions = .{
        .access_sub_paths = true,
        .follow_symlinks = true,
        .iterate = false,
    };

    const folder = try cwd.openDir(core.io, core.clips.directory.slice(), folder_options);
    defer folder.close(core.io);

    const stem = copy.name[0 .. copy.name.len - ".wav".len];

    const options: std.Io.Dir.CopyFileOptions = .{
        .make_path = false,
        .permissions = null,
        .replace = false,
    };

    for (0..clip_copies_max) |attempt| {
        target.* = .empty;

        if (attempt == 0) {
            try target.set(copy.name);
        } else {
            try target.print("{s} {d}.wav", .{ stem, attempt + 1 });
        }

        if (!ClipLibrary.file_name_valid(target.slice())) return error.ClipNamesExhausted;

        const name = target.slice();

        cwd.copyFile(copy.source, folder, name, core.io, options) catch |err| switch (err) {
            error.PathAlreadyExists => {
                const compare: ClipCompare = .{
                    .folder = folder,
                    .name = name,
                    .size = stat.size,
                    .source = copy.source,
                };

                if (try core.clip_same(&compare)) return;

                continue;
            },
            else => return err,
        };

        return;
    }

    return error.ClipNamesExhausted;
}

fn clip_same(core: *Core, compare: *const ClipCompare) !bool {
    assert(compare.size <= clip_import_bytes_max);
    assert(descriptor_valid(compare.folder.handle));
    assert(compare.name.len > 0);
    assert(std.Io.Dir.path.isAbsolute(compare.source));

    const stat_options: std.Io.Dir.StatFileOptions = .{ .follow_symlinks = true };
    const existing = try compare.folder.statFile(core.io, compare.name, stat_options);

    if (existing.kind != .file) return false;
    if (existing.size != compare.size) return false;

    const read_options: std.Io.Dir.OpenFileOptions = .{ .mode = .read_only };

    const source = try std.Io.Dir.cwd().openFile(core.io, compare.source, read_options);
    defer source.close(core.io);

    const target = try compare.folder.openFile(core.io, compare.name, read_options);
    defer target.close(core.io);

    var source_bytes: [clip_compare_bytes]u8 = undefined;
    var target_bytes: [clip_compare_bytes]u8 = undefined;
    const chunks_max = @divFloor(clip_import_bytes_max, clip_compare_bytes) + 1;
    var offset: u64 = 0;

    for (0..chunks_max) |_| {
        if (offset >= compare.size) return true;

        const source_count = try source.readPositionalAll(core.io, &source_bytes, offset);
        const target_count = try target.readPositionalAll(core.io, &target_bytes, offset);

        if (source_count != target_count) return false;
        if (source_count == 0) return false;

        const source_chunk = source_bytes[0..source_count];
        const target_chunk = target_bytes[0..target_count];

        if (!std.mem.eql(u8, source_chunk, target_chunk)) return false;

        offset += source_count;
    }

    unreachable;
}

fn clip_select(core: *Core, name: []const u8) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    assert(ClipLibrary.name_valid(name));
    assert(core.clips.library.count <= ClipLibrary.clips_max);

    if (core.clips.library.find(name) == null) {
        log.warn("the voice clip {s} is not in the clip folder's menu", .{name});

        return core.message_set_locked(.failure, message_clip_import_failed);
    }

    core.store.current.voice_clip.set(name) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    core.settings_save_schedule_locked();
    core.publish_locked();
    core.clip_send_locked();
}

fn clips_watch_open(core: *Core) void {
    assert(core.clips.directory.count() > 0);
    assert(std.Io.Dir.path.isAbsolute(core.clips.directory.slice()));

    const clips = &core.clips;
    const directory = clips.directory.slice();

    if (clips.watch) |*watch| watch.deinit();

    clips.watch = null;

    std.Io.Dir.cwd().createDirPath(core.io, directory) catch |err| {
        return log.warn("the clip folder {s} was not created: {t}", .{ directory, err });
    };

    var terminated: [ClipLibrary.directory_bytes_max + 1]u8 = undefined;

    @memcpy(terminated[0..directory.len], directory);
    terminated[directory.len] = 0;

    var watch: Native.Watch = undefined;

    watch.init(terminated[0..directory.len :0], .changes) catch |err| {
        return log.warn("rigby cannot watch the clip folder {s}: {t}", .{ directory, err });
    };

    clips.watch = watch;
}

fn clip_send(core: *Core) void {
    core.mutex.lockUncancelable(core.io);
    defer core.mutex.unlock(core.io);

    core.clip_send_locked();
}

fn clip_send_locked(core: *Core) void {
    assert(core.clips.library.count <= ClipLibrary.clips_max);
    assert(core.store.current.voice_clip.count() <= ClipLibrary.name_bytes_max);

    var selection: ClipLibrary.Selection = undefined;

    core.clips.library.selection_of(core.store.current.voice_clip.slice(), &selection);

    if (core.clips.sent) |*sent| {
        if (ClipLibrary.Selection.same({}, sent, &selection)) return;
    }

    core.clips.sent = selection;
    core.audio.converter_clip_set(selection.path.slice());
}

fn message_dismiss(core: *Core, generation: u64) void {
    assert(generation <= core.snapshot.generation + 1);
    assert(core.snapshot.generation > 0);

    if (core.snapshot.message.generation != generation) return;

    core.snapshot.message = .none;
}

fn reconfigure_note(core: *Core) void {
    assert(core.snapshot.generation > 0);
    assert(core.session.camera_count <= snapshot_module.cameras_max);

    if (!core.video.running) return;
    if (core.pipeline.observed.consumers.load(.acquire) == 0) return;

    core.message_set_locked(.information, message_resolution_later);
}
