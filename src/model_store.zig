const std = @import("std");

const bounded = @import("bounded");

const child = @import("child.zig");
const installer = @import("installer.zig");
const model_module = @import("model.zig");
const platform = @import("platform.zig");

const assert = std.debug.assert;
const descriptor_valid = platform.interface.descriptor_valid;
const log = std.log.scoped(.models);

const Model = model_module.Model;
const Native = platform.Native;

pub const Path = bounded.BufferType(path_bytes_max);

pub const InstallError = error{
    DirectoryMissing,
    ThreadFailed,
};

pub const Options = struct {
    development: []const u8,
    directory: []const u8,
    io: std.Io,
    system: []const []const u8,
};

pub const Reaped = struct {
    exit: ?installer.Exit,
    model: Model,
};

pub const path_bytes_max: u32 = 1024;
const stack_bytes: u32 = 256 * 1024;

comptime {
    assert(stack_bytes >= 64 * 1024);
    assert(path_bytes_max > model_module.limits.target_bytes_max);
}

pub fn ModelStoreType(comptime Host: type) type {
    comptime assert(@hasDecl(Host, "model_installed"));

    return struct {
        directory: Path,
        host: *Host,
        installing: ?Model,
        io: std.Io,
        paths: std.EnumArray(Model, Path),
        result: std.atomic.Value(u8),
        states: Model.States,
        stopping: std.atomic.Value(bool),
        thread: ?std.Thread,
        waiter: Native.Waiter,

        const ModelStore = @This();

        pub fn init(
            store: *ModelStore,
            host: *Host,
            options: *const Options,
        ) platform.interface.WaitError!void {
            assert(options.development.len > 0);
            assert(options.system.len <= 4);

            try store.waiter.init();

            store.directory = .empty;
            store.host = host;
            store.installing = null;
            store.io = options.io;
            store.paths = .initFill(.empty);
            store.result = .init(@backingInt(installer.Exit.failed));
            store.states = .initFill(.absent);
            store.stopping = .init(false);
            store.thread = null;

            store.directory.push(options.directory) catch {
                log.warn("the folder for models is too long, so models cannot be installed", .{});
            };

            for (std.enums.values(Model)) |model| {
                const location = store.paths.getPtr(model);
                const state = locate(options, model, location);

                store.states.set(model, state);
            }

            assert(descriptor_valid(store.waiter.descriptor));
        }

        pub fn deinit(store: *ModelStore) void {
            assert(descriptor_valid(store.waiter.descriptor));

            if (store.thread != null) {
                store.cancel();

                _ = store.reap();
            }

            store.waiter.deinit();

            assert(store.thread == null);
        }

        pub fn install(store: *ModelStore, model: Model) InstallError!void {
            assert(descriptor_valid(store.waiter.descriptor));

            if (store.installing != null) return;
            if (store.states.get(model) != .absent) return;
            if (store.directory.count() == 0) return error.DirectoryMissing;

            assert(store.thread == null);

            store.installing = model;
            store.result.store(@backingInt(installer.Exit.failed), .release);
            store.states.set(model, .installing);
            store.stopping.store(false, .release);

            const config: std.Thread.SpawnConfig = .{ .stack_size = stack_bytes };

            store.thread = std.Thread.spawn(config, run, .{store}) catch |err| {
                log.warn("the install of {t} did not start: {t}", .{ model, err });

                store.installing = null;
                store.states.set(model, .absent);

                return error.ThreadFailed;
            };

            assert(store.states.get(model) == .installing);
        }

        pub fn cancel(store: *ModelStore) void {
            assert(descriptor_valid(store.waiter.descriptor));

            if (store.thread == null) return;

            store.stopping.store(true, .release);
            store.waiter.wake();
        }

        pub fn reap(store: *ModelStore) ?Reaped {
            assert(descriptor_valid(store.waiter.descriptor));

            const thread = store.thread orelse return null;

            thread.join();
            store.thread = null;

            const model = store.installing.?;
            const canceled = store.stopping.load(.acquire);
            const exit: installer.Exit = @fromBackingInt(store.result.load(.acquire));

            store.installing = null;
            store.stopping.store(false, .release);

            if (!canceled) {
                if (exit == .installed) {
                    store.states.set(model, .installed);

                    return .{ .exit = .installed, .model = model };
                }
            }

            store.states.set(model, .absent);
            store.leftovers_delete(model);

            return .{ .exit = if (canceled) null else exit, .model = model };
        }

        pub fn remove(store: *ModelStore, model: Model) installer.StorageError!void {
            assert(descriptor_valid(store.waiter.descriptor));

            if (store.states.get(model) != .installed) return;

            assert(store.directory.count() > 0);

            var directory = store.directory_open() catch |err| {
                log.warn("the folder for models did not open: {t}", .{err});

                return error.StorageFailed;
            };

            defer directory.close(store.io);

            try installer.remove(store.io, directory, model.download());

            store.states.set(model, .absent);
        }

        pub fn progress_permille(store: *const ModelStore) u16 {
            assert(descriptor_valid(store.waiter.descriptor));

            const model = store.installing orelse return 0;

            var directory = store.directory_reach() catch |err| switch (err) {
                error.DirectoryUnreachable => return 0,
            };

            defer directory.close(store.io);

            const total = model.download().bytes();
            const bytes = installer.part_bytes(store.io, directory, model.download());
            const result: u16 = @intCast(@divFloor(bytes * 1000, total));

            assert(result <= 1000);

            return result;
        }

        pub fn installed(store: *const ModelStore) Model.Set {
            assert(descriptor_valid(store.waiter.descriptor));

            var result: Model.Set = .empty;

            for (std.enums.values(Model)) |model| {
                if (store.states.get(model).ready()) result.insert(model);
            }

            assert(result.count() <= std.enums.values(Model).len);

            return result;
        }

        pub fn path(store: *const ModelStore, model: Model) []const u8 {
            assert(descriptor_valid(store.waiter.descriptor));

            const result = store.paths.getPtrConst(model).slice();

            if (store.states.get(model).ready()) assert(result.len > 0);

            return result;
        }

        fn run(store: *ModelStore) void {
            assert(store.installing != null);
            assert(store.directory.count() > 0);

            const model = store.installing.?;

            const argv = [_][]const u8{
                Native.program_self,
                installer.argument,
                @tagName(model),
                store.directory.slice(),
            };

            const supervision: child.Supervision = .{
                .name = "model install",
                .stopping = &store.stopping,
                .waiter = &store.waiter,
            };

            const term = child.run(store.io, &argv, &supervision);
            const exit: installer.Exit = if (term) |ended| exit_of(ended) else .failed;

            store.result.store(@backingInt(exit), .release);
            store.host.model_installed();
        }

        fn leftovers_delete(store: *const ModelStore, model: Model) void {
            assert(store.thread == null);
            assert(store.directory.count() > 0);

            var directory = store.directory_reach() catch |err| switch (err) {
                error.DirectoryUnreachable => return,
            };

            defer directory.close(store.io);

            installer.leftovers_delete(store.io, directory, model.download());
        }

        fn directory_reach(store: *const ModelStore) error{DirectoryUnreachable}!std.Io.Dir {
            return store.directory_open() catch return error.DirectoryUnreachable;
        }

        fn directory_open(store: *const ModelStore) std.Io.Dir.OpenError!std.Io.Dir {
            assert(descriptor_valid(store.waiter.descriptor));
            assert(store.directory.count() > 0);

            const options: std.Io.Dir.OpenOptions = .{
                .access_sub_paths = true,
                .follow_symlinks = true,
                .iterate = false,
            };

            return std.Io.Dir.cwd().openDir(store.io, store.directory.slice(), options);
        }
    };
}

fn exit_of(term: std.process.Child.Term) installer.Exit {
    assert(@backingInt(installer.Exit.installed) == 0);
    assert(@typeInfo(installer.Exit).@"enum".field_names.len > 1);

    return switch (term) {
        .exited => |code| std.enums.fromInt(installer.Exit, code) orelse .failed,
        else => .failed,
    };
}

fn locate(options: *const Options, model: Model, path: *Path) Model.State {
    assert(options.development.len > 0);
    assert(path.count() == 0);

    var candidate: Path = .empty;

    if (join(&candidate, options.development, model)) {
        if (exists(options.io, candidate.slice())) {
            path.* = candidate;

            return .system;
        }
    }

    const user = join(&candidate, options.directory, model);
    const user_found = user and exists(options.io, candidate.slice());

    if (user) path.* = candidate;

    for (options.system) |system| {
        if (!join(&candidate, system, model)) continue;
        if (!exists(options.io, candidate.slice())) continue;
        if (!user_found) path.* = candidate;

        return .system;
    }

    return if (user_found) .installed else .absent;
}

fn join(path: *Path, directory: []const u8, model: Model) bool {
    assert(model.download().target.len > 0);
    assert(std.mem.findScalar(u8, model.download().target, '/') == null);

    path.clear();

    if (directory.len == 0) return false;

    path.print("{s}/{s}", .{ directory, model.download().target }) catch {
        path.clear();

        return false;
    };

    return true;
}

fn exists(io: std.Io, path: []const u8) bool {
    assert(path.len > 0);
    assert(path.len <= path_bytes_max);

    access_check(io, path) catch |err| switch (err) {
        error.FileUnreadable => return false,
    };

    return true;
}

fn access_check(io: std.Io, path: []const u8) error{FileUnreadable}!void {
    assert(path.len > 0);

    std.Io.Dir.cwd().access(io, path, .{ .read = true }) catch return error.FileUnreadable;
}

const testing = std.testing;

const Layout = struct {
    buffers: [3][256]u8,
    development: []const u8,
    system: []const u8,
    user: []const u8,
};

fn layout_create(temporary: *const testing.TmpDir, layout: *Layout) !void {
    assert(temporary.sub_path.len > 0);
    assert(layout.buffers.len == 3);

    const root = ".zig-cache/tmp/" ++ temporary.sub_path;

    layout.development = try std.mem.print(&layout.buffers[0], "{s}/development", .{root});
    layout.system = try std.mem.print(&layout.buffers[1], "{s}/system", .{root});
    layout.user = try std.mem.print(&layout.buffers[2], "{s}/user", .{root});

    for ([_][]const u8{ "development", "system", "user" }) |name| {
        try temporary.dir.createDirPath(testing.io, name);
    }
}

fn place(temporary: *const testing.TmpDir, directory: []const u8, model: Model) !void {
    assert(directory.len > 0);
    assert(model.download().target.len > 0);

    var buffer: [256]u8 = undefined;

    const name = try std.mem.print(&buffer, "{s}/{s}", .{ directory, model.download().target });

    try temporary.dir.writeFile(testing.io, .{ .data = "weights", .sub_path = name });
}

test "a copy outside the user folder is the system's, and a user copy alone is removable" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    var layout: Layout = undefined;

    try layout_create(&temporary, &layout);
    try place(&temporary, "user", .background);
    try place(&temporary, "system", .face);
    try place(&temporary, "user", .face);

    const systems = [_][]const u8{layout.system};

    const options: Options = .{
        .development = layout.development,
        .directory = layout.user,
        .io = testing.io,
        .system = &systems,
    };

    var paths: [3]Path = @splat(.empty);

    const background = locate(&options, .background, &paths[0]);
    const face = locate(&options, .face, &paths[1]);
    const noise = locate(&options, .noise_removal, &paths[2]);

    try testing.expectEqual(Model.State.installed, background);
    try testing.expectEqual(Model.State.system, face);
    try testing.expectEqual(Model.State.absent, noise);
    try testing.expect(std.mem.endsWith(u8, paths[0].slice(), "/user/rvm_mobilenetv3_fp32.onnx"));
    try testing.expect(std.mem.endsWith(u8, paths[1].slice(), "/user/face_landmarker.task"));
    try testing.expect(std.mem.endsWith(u8, paths[2].slice(), "/user/deepfilternet3"));
}

test "a development copy wins, and without a user folder a missing model has no path" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    var layout: Layout = undefined;

    try layout_create(&temporary, &layout);
    try place(&temporary, "development", .face);
    try place(&temporary, "user", .face);
    try place(&temporary, "system", .noise_removal);

    const systems = [_][]const u8{layout.system};

    const options: Options = .{
        .development = layout.development,
        .directory = "",
        .io = testing.io,
        .system = &systems,
    };

    var paths: [3]Path = @splat(.empty);

    const background = locate(&options, .background, &paths[0]);
    const face = locate(&options, .face, &paths[1]);
    const noise = locate(&options, .noise_removal, &paths[2]);

    try testing.expectEqual(Model.State.absent, background);
    try testing.expectEqual(Model.State.system, face);
    try testing.expectEqual(Model.State.system, noise);
    try testing.expectEqual(@as(u32, 0), paths[0].count());
    try testing.expect(std.mem.endsWith(u8, paths[1].slice(), "/development/face_landmarker.task"));
    try testing.expect(std.mem.endsWith(u8, paths[2].slice(), "/system/deepfilternet3"));
}
