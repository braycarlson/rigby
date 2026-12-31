const std = @import("std");

const snapshot_module = @import("snapshot.zig");

const assert = std.debug.assert;

const Performance = snapshot_module.Performance;

pub const Process = struct {
    id: i32,
    ticks: u64,
};

pub const Sample = struct {
    delivered: u64,
    gpu_busy_microseconds: u64,
    gpu_used: bool,
    nanoseconds: u64,
    processes: [process_count]Process,
};

pub const Pair = struct {
    cpus: u32,
    current: *const Sample,
    previous: *const Sample,
    ticks_per_second: u64,
};

pub const absent: i32 = -1;
pub const interval_nanoseconds: u64 = std.time.ns_per_s;
pub const process_count: u32 = 3;
pub const self: i32 = 0;
const microseconds_per_second: f64 = std.time.us_per_s;
const nanoseconds_per_second: f64 = std.time.ns_per_s;
const permille_max: f64 = 1000;

pub fn performance_of(pair: *const Pair) Performance {
    assert(pair.cpus > 0);
    assert(pair.ticks_per_second > 0);
    assert(pair.current.nanoseconds > pair.previous.nanoseconds);

    const current = pair.current;
    const previous = pair.previous;
    const elapsed: f64 = @floatFromInt(current.nanoseconds - previous.nanoseconds);
    const seconds: f64 = elapsed / nanoseconds_per_second;
    const delivered = growth_of(.{ .after = current.delivered, .before = previous.delivered });
    const frames: f64 = @floatFromInt(delivered);

    const busy_total = growth_of(.{
        .after = current.gpu_busy_microseconds,
        .before = previous.gpu_busy_microseconds,
    });

    const busy: f64 = @floatFromInt(busy_total);
    const ticks: f64 = @floatFromInt(busy_ticks(pair));
    const rate: f64 = @floatFromInt(pair.ticks_per_second);
    const cpus: f64 = @floatFromInt(pair.cpus);
    const cpu_seconds: f64 = ticks / rate;
    const busy_seconds: f64 = busy / microseconds_per_second;
    const fps: f64 = frames / seconds;
    const cpu_share: f64 = cpu_seconds / seconds / cpus;
    const gpu_share: f64 = busy_seconds / seconds;

    const result: Performance = .{
        .cpu_permille = permille_of(cpu_share),
        .fps = @intFromFloat(@round(std.math.clamp(fps, 0, std.math.maxInt(u16)))),
        .gpu_permille = permille_of(gpu_share),
        .gpu_used = current.gpu_used,
    };

    assert(result.cpu_permille <= permille_max);
    assert(result.gpu_permille <= permille_max);

    return result;
}

const Growth = struct {
    after: u64,
    before: u64,
};

fn growth_of(growth: Growth) u64 {
    assert(growth.after <= std.math.maxInt(u64));
    assert(growth.before <= std.math.maxInt(u64));

    const restarted = growth.after < growth.before;
    const result = if (restarted) growth.after else growth.after - growth.before;

    assert(result <= growth.after);

    return result;
}

fn busy_ticks(pair: *const Pair) u64 {
    assert(pair.previous.processes.len == process_count);
    assert(pair.current.processes.len == process_count);

    var result: u64 = 0;
    var total: u64 = 0;

    for (pair.current.processes) |now| {
        if (now.id == absent) continue;

        total += now.ticks;

        for (pair.previous.processes) |before| {
            if (before.id != now.id) continue;
            if (now.ticks >= before.ticks) result += now.ticks - before.ticks;
        }
    }

    assert(result <= total);

    return result;
}

fn permille_of(share: f64) u16 {
    assert(!std.math.isNan(share));
    assert(permille_max == 1000);

    const scaled = std.math.clamp(share * permille_max, 0, permille_max);
    const result: u16 = @intFromFloat(@round(scaled));

    assert(result <= 1000);

    return result;
}

const testing = std.testing;

const Shape = struct {
    delivered: u64,
    processes: [process_count]Process,
    seconds: u64,
};

fn sample_of(shape: *const Shape) Sample {
    assert(shape.seconds > 0);
    assert(shape.delivered < 1 << 40);

    return .{
        .delivered = shape.delivered,
        .gpu_busy_microseconds = 0,
        .gpu_used = false,
        .nanoseconds = shape.seconds * std.time.ns_per_s,
        .processes = shape.processes,
    };
}

test "two seconds of 60 frames, 40 ticks on 8 CPUs, and 300 ms of kernels read 30, 2.5%, and 15%" {
    const none: Process = .{ .id = absent, .ticks = 0 };
    const started: Process = .{ .id = self, .ticks = 500 };
    const ended: Process = .{ .id = self, .ticks = 540 };
    const first = [process_count]Process{ started, none, none };
    const second = [process_count]Process{ ended, none, none };
    var previous = sample_of(&.{ .delivered = 1000, .processes = first, .seconds = 5 });
    var current = sample_of(&.{ .delivered = 1060, .processes = second, .seconds = 7 });

    previous.gpu_busy_microseconds = 2_000_000;
    current.gpu_busy_microseconds = 2_300_000;
    current.gpu_used = true;

    const result = performance_of(&.{
        .cpus = 8,
        .current = &current,
        .previous = &previous,
        .ticks_per_second = 100,
    });

    try testing.expectEqual(@as(u16, 30), result.fps);
    try testing.expectEqual(@as(u16, 25), result.cpu_permille);
    try testing.expectEqual(@as(u16, 150), result.gpu_permille);
    try testing.expect(result.gpu_used);
}

test "a child that appears or leaves between samples adds only the time both samples saw" {
    const before = [process_count]Process{
        .{ .id = self, .ticks = 100 },
        .{ .id = 4100, .ticks = 50 },
        .{ .id = 4200, .ticks = 900 },
    };

    const after = [process_count]Process{
        .{ .id = self, .ticks = 110 },
        .{ .id = 4100, .ticks = 70 },
        .{ .id = 4300, .ticks = 5000 },
    };

    const previous = sample_of(&.{ .delivered = 0, .processes = before, .seconds = 1 });
    const current = sample_of(&.{ .delivered = 0, .processes = after, .seconds = 2 });

    const result = performance_of(&.{
        .cpus = 1,
        .current = &current,
        .previous = &previous,
        .ticks_per_second = 100,
    });

    try testing.expectEqual(@as(u16, 300), result.cpu_permille);
}

test "a counter that restarted counts from zero instead of going negative" {
    const none: Process = .{ .id = absent, .ticks = 0 };
    const processes = [process_count]Process{ none, none, none };
    const previous = sample_of(&.{ .delivered = 9000, .processes = processes, .seconds = 1 });
    const current = sample_of(&.{ .delivered = 24, .processes = processes, .seconds = 2 });

    const result = performance_of(&.{
        .cpus = 4,
        .current = &current,
        .previous = &previous,
        .ticks_per_second = 100,
    });

    try testing.expectEqual(@as(u16, 24), result.fps);
    try testing.expectEqual(@as(u16, 0), result.cpu_permille);
}
