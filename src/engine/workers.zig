const std = @import("std");

const cpu = @import("cpu.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const Workers = @This();

bands: [parts_max][]f32,
count: std.atomic.Value(u32),
done: std.atomic.Value(u32),
epoch: std.atomic.Value(u32),
io: std.Io,
parts: u32,
samples: [parts_max][]cpu.Sample,
sleepers: std.atomic.Value(u32),
stopping: std.atomic.Value(bool),
task: Task,
threads: [parts_max - 1]std.Thread,
ticket: std.atomic.Value(u64),
waiting: std.atomic.Value(bool),

pub const Error = Allocator.Error || std.Thread.SpawnError;

pub const Options = struct {
    band_size: u32,
    io: std.Io,
    parts: u32,
    samples_size: u32,
};

pub const Run = *const fn (*const anyopaque, cpu.Scratch) void;

pub const Job = union(enum) {
    chunks: Chunks,
    rows: Rows,
};

pub const Chunks = struct {
    context: *const anyopaque,
    count: u32,
    run: Run,
};

pub const Rows = struct {
    context: *const anyopaque,
    run: Run,
};

const Task = struct {
    context: *const anyopaque,
    run: Run,
};

const Lease = struct {
    generation: u64,
    thread: u32,
};

const Release = struct {
    count: u32,
    generation: u64,
};

pub const chunks_max: u32 = 1 << 16;
pub const parts_max: u32 = 16;
pub const stack_bytes: u32 = 512 * 1024;
const chunk_bits: u6 = 24;
const chunk_mask: u64 = (1 << chunk_bits) - 1;
const generation_limit: u64 = 1 << 40;
const rounds_max: u64 = 1 << 48;
const spins_max: u32 = 2048;

comptime {
    assert(parts_max >= 2);
    assert(stack_bytes >= 64 * 1024);
    assert(chunks_max <= chunk_mask);
    assert(generation_limit << chunk_bits == 0);
    assert(spins_max > 0);
}

pub fn init(workers: *Workers, allocator: Allocator, options: Options) Error!void {
    assert(options.parts >= 2);
    assert(options.parts <= parts_max);

    workers.count = .init(0);
    workers.done = .init(0);
    workers.epoch = .init(0);
    workers.io = options.io;
    workers.parts = options.parts;
    workers.sleepers = .init(0);
    workers.stopping = .init(false);
    workers.task = undefined;
    workers.ticket = .init(0);
    workers.waiting = .init(false);

    var allocated: u32 = 0;
    errdefer workers.scratch_free(allocator, allocated);

    while (allocated < options.parts) : (allocated += 1) {
        workers.bands[allocated] = try allocator.alloc(f32, options.band_size);
        errdefer allocator.free(workers.bands[allocated]);

        workers.samples[allocated] = try allocator.alloc(cpu.Sample, options.samples_size);
    }

    var spawned: u32 = 0;
    errdefer workers.threads_stop(spawned);

    while (spawned < options.parts - 1) : (spawned += 1) {
        const config: std.Thread.SpawnConfig = .{ .allocator = null, .stack_size = stack_bytes };

        workers.threads[spawned] = try std.Thread.spawn(
            config,
            worker_run,
            .{ workers, spawned + 1 },
        );
    }

    assert(spawned == options.parts - 1);
}

pub fn deinit(workers: *Workers, allocator: Allocator) void {
    assert(workers.parts >= 2);
    assert(workers.done.load(.acquire) == workers.count.load(.acquire));

    workers.threads_stop(workers.parts - 1);
    workers.scratch_free(allocator, workers.parts);
}

pub fn run(workers: *Workers, job: *const Job) void {
    assert(workers.done.load(.acquire) == workers.count.load(.acquire));
    assert(!workers.stopping.load(.acquire));

    const chunks: Chunks = switch (job.*) {
        .chunks => |chunks| chunks,
        .rows => |rows| .{ .context = rows.context, .count = workers.parts, .run = rows.run },
    };

    assert(chunks.count > 0);
    assert(chunks.count <= chunks_max);

    const generation = (workers.ticket.load(.monotonic) >> chunk_bits) + 1;

    workers.task = .{ .context = chunks.context, .run = chunks.run };
    workers.count.store(chunks.count, .monotonic);
    workers.done.store(0, .monotonic);
    workers.publish(.{ .count = chunks.count, .generation = generation });
    workers.claim(.{ .generation = generation, .thread = 0 });
    workers.finish_wait(chunks.count);

    assert(workers.done.load(.acquire) == chunks.count);
}

fn publish(workers: *Workers, release: Release) void {
    assert(release.generation > workers.ticket.load(.monotonic) >> chunk_bits);
    assert(release.generation < generation_limit);
    assert(release.count <= chunks_max);

    workers.ticket.store(release.generation << chunk_bits | release.count, .seq_cst);
    workers.epoch.store(@truncate(release.generation), .seq_cst);

    if (workers.sleepers.load(.seq_cst) > 0) {
        workers.io.futexWake(u32, &workers.epoch.raw, workers.parts - 1);
    }
}

fn claim(workers: *Workers, lease: Lease) void {
    assert(lease.thread < workers.parts);
    assert(lease.generation > 0);

    var rounds: u64 = 0;

    while (rounds < rounds_max) : (rounds += 1) {
        const ticket = workers.ticket.load(.acquire);

        if (ticket >> chunk_bits != lease.generation) return;

        const remaining: u32 = @intCast(ticket & chunk_mask);

        if (remaining == 0) return;
        if (workers.ticket.cmpxchgWeak(ticket, ticket - 1, .acq_rel, .monotonic) != null) continue;

        const count = workers.count.load(.monotonic);

        assert(remaining <= count);

        workers.chunk_run(lease.thread, .{ .count = count, .index = count - remaining });
    }

    unreachable;
}

fn chunk_run(workers: *Workers, thread: u32, part: cpu.Part) void {
    assert(thread < workers.parts);
    assert(part.index < part.count);

    const task = workers.task;

    const scratch: cpu.Scratch = .{
        .band = workers.bands[thread],
        .part = part,
        .samples = workers.samples[thread],
    };

    task.run(task.context, scratch);

    const finished = workers.done.fetchAdd(1, .seq_cst) + 1;

    assert(finished <= part.count);

    if (finished == part.count) {
        if (workers.waiting.load(.seq_cst)) workers.io.futexWake(u32, &workers.done.raw, 1);
    }
}

fn finish_wait(workers: *Workers, count: u32) void {
    assert(count > 0);
    assert(count <= chunks_max);

    for (0..spins_max) |_| {
        if (workers.done.load(.acquire) == count) return;

        std.atomic.spinLoopHint();
    }

    var rounds: u64 = 0;

    while (rounds < rounds_max) : (rounds += 1) {
        if (workers.finish_sleep(count)) return;
    }

    unreachable;
}

fn finish_sleep(workers: *Workers, count: u32) bool {
    workers.waiting.store(true, .seq_cst);

    const finished = workers.done.load(.seq_cst);

    if (finished == count) {
        workers.waiting.store(false, .seq_cst);

        return true;
    }

    workers.io.futexWaitUncancelable(u32, &workers.done.raw, finished);

    assert(finished < count);
    assert(workers.waiting.load(.monotonic));

    return false;
}

fn worker_run(workers: *Workers, thread: u32) void {
    assert(thread > 0);
    assert(thread < workers.parts);

    var seen: u64 = 0;
    var rounds: u64 = 0;

    while (rounds < rounds_max) : (rounds += 1) {
        const generation = workers.generation_wait(seen);

        if (workers.stopping.load(.acquire)) return;

        workers.claim(.{ .generation = generation, .thread = thread });
        seen = generation;
    }

    unreachable;
}

fn generation_wait(workers: *Workers, seen: u64) u64 {
    assert(seen < generation_limit);
    assert(workers.parts >= 2);

    for (0..spins_max) |_| {
        const generation = workers.ticket.load(.acquire) >> chunk_bits;

        assert(generation >= seen);

        if (generation != seen) return generation;

        std.atomic.spinLoopHint();
    }

    var rounds: u64 = 0;

    while (rounds < rounds_max) : (rounds += 1) {
        if (workers.generation_sleep(seen)) |generation| return generation;
    }

    unreachable;
}

fn generation_sleep(workers: *Workers, seen: u64) ?u64 {
    _ = workers.sleepers.fetchAdd(1, .seq_cst);
    defer _ = workers.sleepers.fetchSub(1, .seq_cst);

    const generation = workers.generation_load();

    if (generation != seen) return generation;

    workers.io.futexWaitUncancelable(u32, &workers.epoch.raw, @truncate(generation));

    assert(workers.sleepers.load(.monotonic) > 0);
    assert(workers.ticket.load(.monotonic) >> chunk_bits >= generation);

    return null;
}

fn generation_load(workers: *const Workers) u64 {
    const result = workers.ticket.load(.seq_cst) >> chunk_bits;

    assert(result < generation_limit);

    return result;
}

fn threads_stop(workers: *Workers, count: u32) void {
    assert(count < parts_max);
    assert(workers.done.load(.acquire) == workers.count.load(.acquire));

    const generation = (workers.ticket.load(.monotonic) >> chunk_bits) + 1;

    workers.stopping.store(true, .seq_cst);
    workers.count.store(0, .monotonic);
    workers.done.store(0, .monotonic);
    workers.publish(.{ .count = 0, .generation = generation });

    for (workers.threads[0..count]) |thread| {
        thread.join();
    }
}

fn scratch_free(workers: *Workers, allocator: Allocator, count: u32) void {
    assert(count <= parts_max);
    assert(workers.parts <= parts_max);

    for (workers.bands[0..count], workers.samples[0..count]) |band, samples| {
        allocator.free(band);
        allocator.free(samples);
    }
}

const testing = std.testing;

const Tally = struct {
    counts: [chunk_count_test]std.atomic.Value(u32),
    parts: [chunk_count_test]u32,
};

const chunk_count_test: u32 = 97;

fn tally_run(context: *const anyopaque, scratch: cpu.Scratch) void {
    assert(scratch.part.index < scratch.part.count);
    assert(scratch.part.count <= chunk_count_test);

    const tally: *Tally = @ptrCast(@alignCast(@constCast(context)));

    _ = tally.counts[scratch.part.index].fetchAdd(1, .monotonic);
    tally.parts[scratch.part.index] = scratch.part.count;
}

test "every chunk of every job runs exactly once whatever the part count" {
    for ([_]u32{ 2, 3, 5, 16 }) |parts| {
        const workers = try testing.allocator.create(Workers);
        defer testing.allocator.destroy(workers);

        const options: Options = .{
            .band_size = 1,
            .io = testing.io,
            .parts = parts,
            .samples_size = 1,
        };

        try workers.init(testing.allocator, options);
        defer workers.deinit(testing.allocator);

        for (0..200) |round| {
            var tally: Tally = undefined;

            for (&tally.counts) |*count| count.* = .init(0);

            const count: u32 = @intCast(1 + round % chunk_count_test);

            workers.run(&.{ .chunks = .{ .context = &tally, .count = count, .run = tally_run } });

            for (tally.counts[0..count], tally.parts[0..count]) |*seen, part_count| {
                try testing.expectEqual(@as(u32, 1), seen.load(.monotonic));
                try testing.expectEqual(count, part_count);
            }

            for (tally.counts[count..]) |*seen| {
                try testing.expectEqual(@as(u32, 0), seen.load(.monotonic));
            }
        }
    }
}

test "a rows job calls each part index once" {
    const workers = try testing.allocator.create(Workers);
    defer testing.allocator.destroy(workers);

    const options: Options = .{ .band_size = 1, .io = testing.io, .parts = 6, .samples_size = 1 };

    try workers.init(testing.allocator, options);
    defer workers.deinit(testing.allocator);

    var tally: Tally = undefined;

    for (&tally.counts) |*count| count.* = .init(0);

    workers.run(&.{ .rows = .{ .context = &tally, .run = tally_run } });

    for (tally.counts[0..6], tally.parts[0..6]) |*seen, part_count| {
        try testing.expectEqual(@as(u32, 1), seen.load(.monotonic));
        try testing.expectEqual(@as(u32, 6), part_count);
    }

    try testing.expectEqual(@as(u32, 0), tally.counts[6].load(.monotonic));
}
