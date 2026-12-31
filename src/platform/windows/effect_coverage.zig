const std = @import("std");

const mantra = @import("mantra");

const com = @import("com.zig");
const components = @import("components.zig");
const EffectStore = @import("effect_store.zig");
const interface = @import("../interface.zig");
const sys = @import("sys.zig");
const wasapi = @import("wasapi.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const descriptor_valid = interface.descriptor_valid;
const log = std.log.scoped(.sound);
const testing = std.testing;

const Coverage = interface.Coverage;
const Direction = mantra.Direction;

const EffectCoverage = @This();

due: sys.Descriptor,
sides: std.enums.EnumArray(Direction, Side),
state: sys.Descriptor,
stop: sys.Descriptor,
thread: std.Thread,

pub const Error = error{CoverageUnavailable};

const Side = struct {
    coverage: std.atomic.Value(u8),
    wanted: std.atomic.Value(bool),

    fn publish(side: *Side, value: Coverage) bool {
        assert(side.wanted.load(.acquire));

        const previous = side.coverage.swap(@backingInt(value), .acq_rel);

        assert(previous <= @backingInt(Coverage.refused));

        return previous != @backingInt(value);
    }
};

const directions = [_]Direction{ .capture, .render };
const pause_blocked_ms: i32 = 3000;
const pause_forever_ms: i32 = -1;
const rounds_max: u64 = 1 << 48;
const stack_bytes: u32 = 512 * 1024;

comptime {
    assert(stack_bytes > @sizeOf(EffectStore));
    assert(pause_blocked_ms > 0);
}

pub fn init(coverage: *EffectCoverage, state: sys.Descriptor) Error!void {
    assert(descriptor_valid(state));

    const due = sys.event_open(.automatic) catch return error.CoverageUnavailable;
    errdefer sys.close(due);

    const stop = sys.event_open(.manual) catch return error.CoverageUnavailable;
    errdefer sys.close(stop);

    coverage.due = due;
    coverage.state = state;
    coverage.stop = stop;

    coverage.sides = .initFill(.{
        .coverage = .init(@backingInt(Coverage.unknown)),
        .wanted = .init(false),
    });

    const config: std.Thread.SpawnConfig = .{ .stack_size = stack_bytes };

    coverage.thread = std.Thread.spawn(config, run, .{coverage}) catch {
        return error.CoverageUnavailable;
    };

    assert(coverage.due != coverage.stop);
}

pub fn deinit(coverage: *EffectCoverage) void {
    assert(coverage.due != coverage.stop);

    sys.event_signal(coverage.stop);
    coverage.thread.join();

    assert(sys.ready(coverage.stop));

    sys.close(coverage.stop);
    sys.close(coverage.due);
    coverage.* = undefined;
}

pub fn want(coverage: *EffectCoverage, direction: Direction) void {
    assert(direction.is_valid());
    assert(coverage.due != coverage.stop);

    coverage.sides.getPtr(direction).wanted.store(true, .release);

    sys.event_signal(coverage.due);
}

pub fn of(coverage: *const EffectCoverage, direction: Direction) Coverage {
    assert(direction.is_valid());

    const result = coverage.sides.getPtrConst(direction).coverage.load(.acquire);

    assert(result <= @backingInt(Coverage.refused));

    return @fromBackingInt(result);
}

fn run(coverage: *EffectCoverage) void {
    assert(coverage.due != coverage.stop);

    if (com.failed(win32.CoInitializeEx(null, win32.COINIT_MULTITHREADED))) {
        return log.err("COM is unavailable, so new microphones stay without rigby", .{});
    }

    defer win32.CoUninitialize();

    var store: EffectStore = undefined;

    store.init() catch |err| {
        return log.err("new microphones stay without rigby: {t}", .{err});
    };

    defer store.deinit();

    store.recover() catch |err| log.warn("a microphone may still be off: {t}", .{err});

    if (!components.installed(.sound)) {
        store.clear() catch |err| log.err("a microphone may not open: {t}", .{err});
    }

    for (0..rounds_max) |_| {
        sys.wait(&.{ coverage.stop, coverage.due }, coverage.pause_ms()) catch |err| {
            return log.err("new microphones are no longer noticed: {t}", .{err});
        };

        if (sys.ready(coverage.stop)) return;

        coverage.refresh(&store);
    }

    unreachable;
}

fn refresh(coverage: *EffectCoverage, store: *EffectStore) void {
    comptime assert(@backingInt(wasapi.Flow.capture) != @backingInt(wasapi.Flow.render));

    assert(coverage.due != coverage.stop);

    if (!components.installed(.sound)) return;

    var changed = false;

    for (directions) |direction| {
        const side = coverage.sides.getPtr(direction);

        if (!side.wanted.load(.acquire)) continue;

        const flow: wasapi.Flow = switch (direction) {
            .capture => .capture,
            .render => .render,
        };

        store.cover(flow) catch |err| {
            log.warn("the {t} devices are hidden: {t}", .{ direction, err });
        };

        if (side.publish(store.coverage(flow))) changed = true;
    }

    if (changed) sys.event_signal(coverage.state);
}

fn pause_ms(coverage: *const EffectCoverage) i32 {
    comptime assert(pause_forever_ms < 0);

    assert(coverage.due != coverage.stop);

    for (directions) |direction| {
        if (!coverage.sides.getPtrConst(direction).wanted.load(.acquire)) continue;
        if (coverage.of(direction) == .blocked) return pause_blocked_ms;
    }

    return pause_forever_ms;
}

test "only a blocked device that is wanted is tried again without an event" {
    var coverage: EffectCoverage = undefined;

    coverage.due = try sys.event_open(.automatic);
    defer sys.close(coverage.due);

    coverage.stop = try sys.event_open(.manual);
    defer sys.close(coverage.stop);

    for (std.enums.values(Coverage)) |value| {
        for ([_]bool{ false, true }) |wanted| {
            for (directions) |direction| {
                coverage.sides = .initFill(.{
                    .coverage = .init(@backingInt(Coverage.covered)),
                    .wanted = .init(true),
                });

                coverage.sides.set(direction, .{
                    .coverage = .init(@backingInt(value)),
                    .wanted = .init(wanted),
                });

                const tried = coverage.pause_ms() > 0;

                try testing.expectEqual(wanted and value == .blocked, tried);
            }
        }
    }
}
