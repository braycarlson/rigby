const std = @import("std");

const platform = @import("platform.zig");

const assert = std.debug.assert;
const descriptor_valid = platform.interface.descriptor_valid;
const log = std.log.scoped(.child);

const Child = std.process.Child;
const Native = platform.Native;

pub const SpawnError = platform.interface.PlatformError || std.process.SpawnError;

pub const Supervision = struct {
    name: []const u8,
    stopping: *const std.atomic.Value(bool),
    waiter: *Native.Waiter,
};

const arguments_max: u32 = 4;
const wait_rounds_max: u32 = 1 << 20;

pub fn run(
    io: std.Io,
    argv: []const []const u8,
    supervision: *const Supervision,
) ?Child.Term {
    assert(argv.len > 0);
    assert(descriptor_valid(supervision.waiter.descriptor));

    const name = supervision.name;

    var child = spawn(io, &.{
        .argv = argv,
        .stderr = .inherit,
        .stdin = .inherit,
        .stdout = .inherit,
    }) catch |err| {
        log.warn("the {s} did not start: {t}", .{ name, err });

        return null;
    };

    const process = child.id orelse unreachable;

    const descriptor = Native.process_open(process) catch |err| {
        log.warn("the {s} cannot be watched, so it stops: {t}", .{ name, err });
        child.kill(io);

        return null;
    };

    defer Native.descriptor_close(descriptor);

    const stopped = wait(descriptor, supervision);

    const term = reap(&child, io) catch |err| {
        log.warn("the {s} was not reaped: {t}", .{ name, err });

        return null;
    };

    if (stopped) return null;

    return term;
}

pub fn spawn(io: std.Io, options: *const std.process.SpawnOptions) SpawnError!Child {
    assert(options.argv.len > 0);
    assert(options.argv.len <= arguments_max);

    const count = options.argv.len;
    var argv: [arguments_max][]const u8 = undefined;
    var buffer: platform.interface.ProgramBuffer = undefined;
    var resolved = options.*;

    argv[0] = try Native.program_resolve(options.argv[0], &buffer);
    @memcpy(argv[1..count], options.argv[1..]);
    resolved.argv = argv[0..count];

    return std.process.spawn(io, resolved);
}

pub fn reap(child: *Child, io: std.Io) Child.WaitError!Child.Term {
    const term = try child.wait(io);

    assert(child.id == null);
    assert(child.stdin == null);

    return term;
}

fn wait(descriptor: platform.interface.Descriptor, supervision: *const Supervision) bool {
    assert(descriptor_valid(descriptor));
    assert(supervision.name.len > 0);

    const options: platform.interface.Wait = .{ .descriptor = descriptor, .timeout_ms = -1 };

    for (0..wait_rounds_max) |_| {
        const wakeup = supervision.waiter.wait(options) catch |err| {
            log.err("the {s} could not be watched: {t}", .{ supervision.name, err });
            Native.process_stop(descriptor);

            return true;
        };

        if (wakeup.descriptor) return false;

        if (supervision.stopping.load(.acquire)) {
            Native.process_stop(descriptor);

            return true;
        }
    }

    Native.process_stop(descriptor);

    return true;
}
