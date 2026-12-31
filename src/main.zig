const std = @import("std");

const manifest = @import("manifest");
const reincarnation = @import("reincarnation");
const umbra = @import("umbra");

const audio = @import("audio.zig");
const channel = @import("channel.zig");
const child_module = @import("child.zig");
const ClipLibrary = @import("clip_library.zig");
const Core = @import("core.zig");
const engine = @import("engine.zig");
const GPUProcess = @import("gpu_process.zig");
const installer = @import("installer.zig");
const model_module = @import("model.zig");
const model_store = @import("model_store.zig");
const platform = @import("platform.zig");
const UpdateSchedule = @import("update_schedule.zig");
const updater = @import("updater.zig");
const Window = @import("window.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.rigby);

const Model = model_module.Model;

pub const std_options: std.Options = .{ .signal_stack_size = null };

const Mode = enum {
    background,
    gpu,
    install,
    launch,
    probe,
    update,
    voice,
    window,
};

const Primary = struct {
    instance: ?*const umbra.Instance,
    show: bool,
};

const Storage = struct {
    clips: [ClipLibrary.directory_bytes_max]u8,
    core: Core,
    gpu: GPUProcess.Storage,
    instance: umbra.Instance,
    models: [model_store.path_bytes_max]u8,
    program: reincarnation.Program,
    settings: [umbra.limits.path_bytes_max]u8,
    state: [umbra.limits.path_bytes_max]u8,
    transport: reincarnation.HTTP,
    voice: audio.Converter.Process.Storage,
    window: Window,

    fn create() error{OutOfMemory}!*Storage {
        const pages = std.heap.page_allocator;

        const memory = pages.rawAlloc(@sizeOf(Storage), .of(Storage), @returnAddress()) orelse {
            return error.OutOfMemory;
        };

        assert(std.mem.isAligned(@intFromPtr(memory), @alignOf(Storage)));

        return @ptrCast(@alignCast(memory));
    }
};

const activation_variable = "XDG_ACTIVATION_TOKEN";
const application_name = "rigby";
const background_argument = "--background";
const clips_directory_name = "voices";
const development_directory = "models";
const exit_failure: u8 = 1;
const exit_reserved_first: u8 = 126;
const install_seconds_max: u32 = 4 * 60 * 60;
const models_directory_name = "models";
const service_unit = "rigby.service";
const startup_variable = "DESKTOP_STARTUP_ID";
const update_key = "f4d76e4d6440e98e0b5c9c473d1be799ac5afd1de5b7b3f66126509db45300b8";
const update_releases = "https://github.com/braycarlson/rigby/releases";
const update_seconds_max: u32 = 15 * 60;

const update_settings: reincarnation.Settings = .{
    .key = update_key,
    .name = application_name,
    .releases = update_releases,
    .version = manifest.version,
};

const system_directories = [_][]const u8{
    "/usr/local/share/rigby/models",
    "/usr/share/rigby/models",
};

comptime {
    assert(install_seconds_max > 0);
    assert(service_unit.len > 0);
    assert(update_key.len == 64);
}

pub fn main(init: std.process.Init) u8 {
    assert(init.minimal.args.vector.len > 0);

    const storage = Storage.create() catch |err| switch (err) {
        error.OutOfMemory => return exit_failure,
    };

    defer std.heap.page_allocator.destroy(storage);

    const mode = mode_of(init.minimal.args);

    const status: u8 = switch (mode) {
        .install => @backingInt(install(storage, &init)),
        .probe => probe(&init),
        .update => @backingInt(update(storage, &init, manifest.version)),
        .background, .gpu, .launch, .voice, .window => status: {
            const exit = run(storage, &init, mode) catch |err| {
                log.err("rigby stopped: {t}", .{err});

                break :status exit_failure;
            };

            break :status switch (exit) {
                .quit => 0,
                .relaunch => relaunch(&storage.program, manifest.version),
            };
        },
    };

    assert(status < exit_reserved_first);

    return status;
}

fn run(storage: *Storage, init: *const std.process.Init, mode: Mode) !Core.Exit {
    assert(init.minimal.args.vector.len > 0);
    assert(mode == mode_of(init.minimal.args));
    assert(mode != .probe);

    switch (mode) {
        .background => return background(storage, init),
        .gpu => {
            child_prepare();

            try GPUProcess.main(&storage.gpu, init.io, std.heap.page_allocator);
        },
        .launch => return launch(storage, init),
        .install, .probe, .update => unreachable,
        .voice => {
            child_prepare();

            try audio.Converter.Process.main(&storage.voice, init.io, std.heap.page_allocator);
        },
        .window => {
            child_prepare();

            const environment: Window.Environment = .of(init);

            try storage.window.main(std.heap.page_allocator, init.io, &environment);
        },
    }

    return .quit;
}

fn child_prepare() void {
    assert(application_name.len > 0);
    assert(application_name.len < 16);

    platform.Native.process_name_set(application_name);

    platform.Native.process_signals_clear() catch |err| {
        log.warn("rigby cannot clear the signal mask it inherited: {t}", .{err});
    };
}

fn mode_of(arguments: std.process.Args) Mode {
    assert(arguments.vector.len > 0);
    assert(background_argument.len > 2);

    if (arguments.vector.len < 2) return .launch;

    const argument = std.mem.span(arguments.vector[1]);

    if (std.mem.eql(u8, argument, background_argument)) return .background;
    if (std.mem.eql(u8, argument, reincarnation.probe_argument)) return .probe;
    if (std.mem.eql(u8, argument, GPUProcess.argument)) return .gpu;
    if (std.mem.eql(u8, argument, installer.argument)) return .install;
    if (std.mem.eql(u8, argument, updater.argument)) return .update;
    if (std.mem.eql(u8, argument, audio.Converter.Process.argument)) return .voice;
    if (std.mem.eql(u8, argument, channel.window_argument)) return .window;

    return .launch;
}

fn background(storage: *Storage, init: *const std.process.Init) !Core.Exit {
    assert(init.minimal.args.vector.len > 1);
    assert(std.mem.eql(u8, std.mem.span(init.minimal.args.vector[1]), background_argument));

    const instance = instance_find(storage, init.io) orelse {
        return primary(storage, init, .{ .instance = null, .show = false });
    };

    if (!try instance.claim(init.io)) return .quit;

    defer instance.release(init.io);

    return primary(storage, init, .{ .instance = instance, .show = false });
}

fn launch(storage: *Storage, init: *const std.process.Init) !Core.Exit {
    assert(init.minimal.args.vector.len > 0);
    assert(service_unit.len > 0);

    const instance = instance_find(storage, init.io) orelse {
        return primary(storage, init, .{ .instance = null, .show = true });
    };

    try instance.request(init.io, activation_token(init.environ_map));

    if (!try instance.claim(init.io)) return .quit;

    instance.release(init.io);

    if (service_start(init.io)) return .quit;
    if (!try instance.claim(init.io)) return .quit;

    defer instance.release(init.io);

    return primary(storage, init, .{ .instance = instance, .show = true });
}

fn probe(init: *const std.process.Init) u8 {
    assert(manifest.version.len > 0);
    assert(reincarnation.probe_argument.len > 0);

    version_print(init.io) catch |err| switch (err) {
        error.OutputFailed => return exit_failure,
    };

    return 0;
}

fn version_print(io: std.Io) error{OutputFailed}!void {
    const stdout = std.Io.File.stdout();

    stdout.writeStreamingAll(io, manifest.version ++ "\n") catch return error.OutputFailed;
}

fn install(storage: *Storage, init: *const std.process.Init) installer.Exit {
    assert(init.minimal.args.vector.len > 1);
    assert(install_seconds_max > 0);

    const arguments = init.minimal.args.vector;

    if (arguments.len != 4) return .failed;

    const model = std.meta.stringToEnum(Model, std.mem.span(arguments[2])) orelse return .failed;
    const folder = std.mem.span(arguments[3]);

    if (!std.Io.Dir.path.isAbsolute(folder)) return .failed;

    return install_run(storage, init, model, folder);
}

fn install_run(
    storage: *Storage,
    init: *const std.process.Init,
    model: Model,
    folder: []const u8,
) installer.Exit {
    assert(init.minimal.args.vector.len == 4);
    assert(std.Io.Dir.path.isAbsolute(folder));

    platform.Native.process_name_set(application_name);

    platform.Native.process_bound(install_seconds_max) catch |err| {
        log.err("the install cannot bound its time: {t}", .{err});

        return .failed;
    };

    const options: std.Io.Dir.CreateDirPathOpenOptions = .{
        .open_options = .{
            .access_sub_paths = true,
            .follow_symlinks = true,
            .iterate = false,
        },
        .permissions = .default_dir,
    };

    var directory = std.Io.Dir.cwd().createDirPathOpen(init.io, folder, options) catch |err| {
        log.err("{s} could not be created: {t}", .{ folder, err });

        return .storage;
    };

    defer directory.close(init.io);

    const transport_options: reincarnation.HTTP.Options = .{};

    storage.transport.init(init.io, &transport_options);
    defer storage.transport.deinit();

    const download = model.download();

    installer.install(
        reincarnation.HTTP,
        &storage.transport,
        init.io,
        directory,
        download,
    ) catch |err| {
        log.err("the {s} model did not install: {t}", .{ model.label(), err });

        return .of(err);
    };

    log.info("the {s} model is installed in {s}", .{ model.label(), folder });

    return .installed;
}

fn update(storage: *Storage, init: *const std.process.Init, version: []const u8) updater.Exit {
    assert(update_seconds_max > 0);
    assert(version.len > 0);

    if (!UpdateSchedule.version_released(version)) {
        log.err("rigby {s} is a development build, so it does not update itself", .{version});

        return .failed;
    }

    platform.Native.process_name_set(application_name);

    platform.Native.process_bound(update_seconds_max) catch |err| {
        log.err("the update check cannot bound its time: {t}", .{err});

        return .failed;
    };

    const program = &storage.program;

    program.init(init.io, &update_settings, .{ .executable = null }) catch |err| {
        log.err("rigby cannot update itself: {t}", .{err});

        return .failed;
    };

    const outcome = program.update() catch |err| {
        const diagnostic = &program.diagnostic;
        const url = diagnostic.url.slice();

        log.err("rigby did not update: {t} at {s} ({d})", .{ err, url, diagnostic.status });

        return .failed;
    };

    return outcome_report(outcome);
}

fn outcome_report(outcome: reincarnation.Program.Outcome) updater.Exit {
    assert(@backingInt(updater.Exit.installed) == 0);
    assert(@backingInt(updater.Exit.current) == 2);

    switch (outcome) {
        .current => |version| {
            const numbers = .{ version.major, version.minor, version.patch };

            log.info("rigby {d}.{d}.{d} is the newest release", numbers);

            return .current;
        },
        .installed => |version| {
            const numbers = .{ version.major, version.minor, version.patch };

            log.info("rigby {d}.{d}.{d} is installed and starts when rigby is idle", numbers);

            return .installed;
        },
    }
}

fn relaunch(program: *reincarnation.Program, version: []const u8) u8 {
    assert(UpdateSchedule.version_released(version));
    assert(background_argument.len > 2);

    log.info("rigby restarts into the installed update", .{});

    const failure = program.relaunch(&.{background_argument});

    log.err("rigby did not restart into the update: {t}", .{failure});

    return exit_failure;
}

fn updates_prepare(program: *reincarnation.Program, io: std.Io, version: []const u8) bool {
    assert(update_settings.name.len > 0);
    assert(version.len > 0);

    if (!UpdateSchedule.version_released(version)) return false;

    program.init(io, &update_settings, .{ .executable = null }) catch |err| {
        log.warn("rigby cannot update itself, so it keeps this version: {t}", .{err});

        return false;
    };

    return true;
}

fn primary(storage: *Storage, init: *const std.process.Init, options: Primary) !Core.Exit {
    if (options.instance) |claimed| assert(claimed.lock != null);

    const environment = init.environ_map;
    const settings_directory = settings_directory_find(init.io, &storage.settings);
    const clips_directory = data_directory_find(environment, &storage.clips, clips_directory_name);

    const models_directory = data_directory_find(
        environment,
        &storage.models,
        models_directory_name,
    );

    const updates = updates_prepare(&storage.program, init.io, manifest.version);

    log.info("rigby {s} started", .{manifest.version});

    const gpu = engine.cuda.probe();

    log.info("an NVIDIA GPU is {s}", .{if (gpu) "present" else "absent"});

    try storage.core.init(&.{
        .allocator = std.heap.page_allocator,
        .clips_directory = clips_directory,
        .gpu = gpu,
        .instance = options.instance,
        .io = init.io,
        .models = .{
            .development = development_directory,
            .directory = models_directory,
            .io = init.io,
            .system = &system_directories,
        },
        .settings_directory = settings_directory,
        .show = options.show,
        .updates = updates,
    });

    defer storage.core.deinit();

    return storage.core.run();
}

fn data_directory_find(
    environment: *const std.process.Environ.Map,
    buffer: []u8,
    name: []const u8,
) []const u8 {
    assert(buffer.len > application_name.len + name.len);
    assert(name.len > 0);

    if (environment.get("XDG_DATA_HOME")) |data| {
        if (std.Io.Dir.path.isAbsolute(data)) {
            return std.mem.print(
                buffer,
                "{s}/rigby/{s}",
                .{ data, name },
            ) catch |err| switch (err) {
                error.NoSpaceLeft => "",
            };
        }
    }

    const home = environment.get("HOME") orelse return "";

    if (!std.Io.Dir.path.isAbsolute(home)) return "";

    return std.mem.print(
        buffer,
        "{s}/.local/share/rigby/{s}",
        .{ home, name },
    ) catch |err| switch (err) {
        error.NoSpaceLeft => "",
    };
}

fn settings_directory_find(io: std.Io, buffer: *[umbra.limits.path_bytes_max]u8) []const u8 {
    assert(buffer.len == umbra.limits.path_bytes_max);
    assert(application_name.len > 0);

    const directory = umbra.App.config_dir(io, buffer, application_name) catch |err| {
        log.warn("rigby has no folder for its settings, so it does not save them: {t}", .{err});

        return "";
    };

    assert(directory.len <= umbra.limits.path_bytes_max);

    return directory;
}

fn activation_token(environment: *const std.process.Environ.Map) []const u8 {
    assert(activation_variable.len > 0);
    assert(umbra.Instance.token_bytes_max > 0);

    assert(startup_variable.len > 0);

    const wayland = environment.get(activation_variable);
    const token = wayland orelse environment.get(startup_variable) orelse "";

    if (token.len > umbra.Instance.token_bytes_max) return "";

    return token;
}

fn instance_find(storage: *Storage, io: std.Io) ?*umbra.Instance {
    assert(application_name.len > 0);

    const directory = umbra.App.state_dir(io, &storage.state, application_name) catch |err| {
        log.warn("rigby has no folder for its state, so it runs alone: {t}", .{err});

        return null;
    };

    storage.instance.init(directory) catch |err| {
        log.warn("rigby's state folder is too long, so it runs alone: {t}", .{err});

        return null;
    };

    assert(storage.instance.lock == null);

    return &storage.instance;
}

fn service_start(io: std.Io) bool {
    assert(std.mem.endsWith(u8, service_unit, ".service"));
    assert(service_unit.len > ".service".len);

    var child = service_spawn(io) catch |err| switch (err) {
        error.ServiceUnavailable => return false,
    };

    const term = child_module.reap(&child, io) catch |err| switch (err) {
        error.AccessDenied, error.Canceled, error.Unexpected => return false,
    };

    return switch (term) {
        .exited => |code| code == 0,
        else => false,
    };
}

fn service_spawn(io: std.Io) error{ServiceUnavailable}!std.process.Child {
    const argv = [_][]const u8{ "systemctl", "--user", "start", service_unit };

    return std.process.spawn(io, .{
        .argv = &argv,
        .stderr = .ignore,
        .stdin = .ignore,
        .stdout = .ignore,
    }) catch return error.ServiceUnavailable;
}
