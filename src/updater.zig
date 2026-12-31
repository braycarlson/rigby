const std = @import("std");

const child = @import("child.zig");
const platform = @import("platform.zig");
const UpdateSchedule = @import("update_schedule.zig");

const assert = std.debug.assert;
const descriptor_valid = platform.interface.descriptor_valid;
const log = std.log.scoped(.updater);

const Native = platform.Native;

pub const Exit = enum(u8) {
    installed = 0,
    failed = 1,
    current = 2,
};

pub const argument = "--update";
const stack_bytes: u32 = 256 * 1024;

comptime {
    assert(argument.len > 2);
    assert(stack_bytes >= 64 * 1024);
}

pub fn UpdaterType(comptime Host: type) type {
    comptime assert(@hasDecl(Host, "update_checked"));

    return struct {
        host: *Host,
        io: std.Io,
        result: std.atomic.Value(u8),
        schedule: UpdateSchedule,
        stopping: std.atomic.Value(bool),
        thread: ?std.Thread,
        waiter: Native.Waiter,

        const Updater = @This();

        pub fn init(
            updater: *Updater,
            host: *Host,
            io: std.Io,
            enabled: bool,
        ) platform.interface.PlatformError!void {
            assert(argument.len > 0);
            assert(stack_bytes > 0);

            try updater.waiter.init();

            updater.host = host;
            updater.io = io;
            updater.result = .init(@backingInt(UpdateSchedule.Result.failed));
            updater.schedule = .init(enabled, now_ms(io));
            updater.stopping = .init(false);
            updater.thread = null;

            assert(descriptor_valid(updater.waiter.descriptor));
        }

        pub fn deinit(updater: *Updater) void {
            assert(descriptor_valid(updater.waiter.descriptor));
            assert(!updater.stopping.load(.acquire));

            if (updater.thread) |thread| {
                updater.stopping.store(true, .release);
                updater.waiter.wake();
                thread.join();
                updater.thread = null;
            }

            updater.waiter.deinit();
        }

        pub fn timeout_ms(updater: *const Updater) i32 {
            assert(descriptor_valid(updater.waiter.descriptor));

            const result = updater.schedule.timeout_ms(now_ms(updater.io));

            assert(result >= -1);

            return result;
        }

        pub fn installed(updater: *const Updater) bool {
            assert(descriptor_valid(updater.waiter.descriptor));

            if (updater.schedule.installed()) assert(updater.thread == null);

            return updater.schedule.installed();
        }

        pub fn step(updater: *Updater) void {
            assert(descriptor_valid(updater.waiter.descriptor));

            if (!updater.schedule.check_due(now_ms(updater.io))) return;

            assert(updater.thread == null);

            updater.schedule.check_start();

            const config: std.Thread.SpawnConfig = .{ .stack_size = stack_bytes };

            updater.thread = std.Thread.spawn(config, run, .{updater}) catch |err| {
                log.warn("the update check did not start: {t}", .{err});
                updater.schedule.check_finish(.failed, now_ms(updater.io));

                return;
            };
        }

        pub fn reap(updater: *Updater) void {
            assert(descriptor_valid(updater.waiter.descriptor));

            const thread = updater.thread orelse return;

            thread.join();
            updater.thread = null;

            const result: UpdateSchedule.Result = @fromBackingInt(updater.result.load(.acquire));

            updater.schedule.check_finish(result, now_ms(updater.io));

            assert(updater.thread == null);
        }

        fn run(updater: *Updater) void {
            assert(descriptor_valid(updater.waiter.descriptor));
            assert(argument.len > 0);

            const result = updater.check();

            updater.result.store(@backingInt(result), .release);
            updater.host.update_checked();
        }

        fn check(updater: *Updater) UpdateSchedule.Result {
            assert(descriptor_valid(updater.waiter.descriptor));
            assert(Native.program_self.len > 0);

            const argv = [_][]const u8{ Native.program_self, argument };

            const supervision: child.Supervision = .{
                .name = "update check",
                .stopping = &updater.stopping,
                .waiter = &updater.waiter,
            };

            const term = child.run(updater.io, &argv, &supervision) orelse return .failed;

            return result_of(term);
        }
    };
}

fn result_of(term: std.process.Child.Term) UpdateSchedule.Result {
    assert(@backingInt(Exit.installed) == 0);
    assert(@backingInt(Exit.current) == 2);

    return switch (term) {
        .exited => |code| switch (code) {
            @backingInt(Exit.installed) => .installed,
            @backingInt(Exit.current) => .current,
            else => .failed,
        },
        else => .failed,
    };
}

fn now_ms(io: std.Io) i64 {
    assert(UpdateSchedule.interval_ms > 0);

    const result = std.Io.Clock.awake.now(io).toMilliseconds();

    assert(result >= 0);

    return result;
}
