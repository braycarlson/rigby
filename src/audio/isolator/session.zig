const std = @import("std");

const engine = @import("../../engine.zig");

const bind = @import("bind.zig");
const Enroller = @import("enroller.zig");
const Enrollment = @import("enrollment.zig");
const Pool = @import("pool.zig");
const Separator = @import("separator.zig");
const Speaker = @import("speaker.zig");
const Stream = @import("stream.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const log = std.log.scoped(.audio);
const onnx = engine.onnx;
const Workers = engine.Workers;

const Session = @This();

input: []f32,
input_end: std.atomic.Value(u64),
isolated: []f32,
isolated_end: std.atomic.Value(u64),
isolated_start: std.atomic.Value(u64),
loaded: std.atomic.Value(bool),
segment: std.atomic.Value(u32),
sleeping: std.atomic.Value(bool),
stopping: std.atomic.Value(bool),
wake: std.atomic.Value(u32),
fade: f32,
written: u64,
arena: std.heap.ArenaAllocator,
enroller: Enroller,
enrollment: Enrollment,
listened: u64,
locked: bool,
options: Options,
output: []f32,
outputs: []f32,
pool: Pool,
position: u64,
produced: u64,
scratch: []f32,
segment_seen: u32,
separator: Separator,
speaker: Speaker,
stream: Stream,
thread: ?std.Thread,
workers: ?*Workers,

pub const Options = struct {
    allocator: Allocator,
    directory: []const u8,
    io: std.Io,
    parts: u32,
};

pub const Error = Allocator.Error || bind.Error || onnx.Error || Workers.Error ||
    std.Io.Dir.OpenError || std.Io.Dir.ReadFileAllocError || error{ModelUnknown};

pub const File = struct {
    bytes: u32,
    digest: *const [64]u8,
    name: []const u8,
};

const Span = struct {
    end: u64,
    first: u64,
};

pub const files = [_]File{
    .{
        .bytes = 77_788_950,
        .digest = "11093eda6001794ffa03cd018dc343b12848fc739a2f151e26530e0a66f9659a",
        .name = "chunk.onnx",
    },
    .{
        .bytes = 21_023_799,
        .digest = "81f305c9b7a32f13d1401f53bb4c6301826a607c9e807e60912f36ef1b9fae29",
        .name = "enroll.onnx",
    },
};

pub const frame_samples: u32 = Enrollment.frame_samples;
pub const latency_samples: u32 = 5 * frame_samples;
pub const warm_samples: u32 = 3000 * frame_samples;
const fade_samples: u32 = frame_samples;
const history_samples: u32 = 6000 * frame_samples;
const input_capacity: u32 = 1 << 20;
const isolated_capacity: u32 = 1 << 14;

comptime {
    assert(warm_samples < history_samples);
    assert(history_samples + 64 * 1024 <= input_capacity);
    assert(latency_samples + frame_samples < isolated_capacity);
    assert(std.math.isPowerOfTwo(input_capacity));
    assert(std.math.isPowerOfTwo(isolated_capacity));

    for (4..8) |chunk| {
        const end = chunk * frame_samples;

        assert(end + 2 * frame_samples <= emitted_end(end) + latency_samples);
    }
}

fn main(session: *Session) void {
    assert(session.options.directory.len > 0);
    assert(!session.loaded.load(.acquire));

    session.init() catch |err| switch (err) {
        error.FileNotFound => {
            return log.info("voice isolation waits until its model is installed", .{});
        },
        else => return log.warn("voice isolation is off: its model did not load: {t}", .{err}),
    };

    session.loaded.store(true, .release);

    var rounds: u64 = 0;

    while (rounds < std.math.maxInt(u64)) : (rounds += 1) {
        if (session.stopping.load(.acquire)) return;

        session.drain();
        session.idle_wait();
    }
}

fn emitted_end(input_end: u64) u64 {
    assert(input_end >= Stream.padding + 2 * Stream.hop);
    assert(Stream.padding % Stream.hop == 0);

    return @divFloor(input_end - Stream.padding, Stream.hop) * Stream.hop - Stream.hop;
}

pub fn start(session: *Session, options: *const Options) std.Thread.SpawnError!void {
    assert(options.directory.len > 0);
    assert(options.parts >= 1);

    session.loaded = .init(false);
    session.options = options.*;
    session.sleeping = .init(false);
    session.stopping = .init(false);
    session.thread = null;
    session.wake = .init(0);

    const config: std.Thread.SpawnConfig = .{
        .allocator = null,
        .stack_size = Workers.stack_bytes,
    };

    session.thread = try std.Thread.spawn(config, main, .{session});
}

fn init(session: *Session) Error!void {
    assert(session.options.directory.len > 0);
    assert(!session.loaded.load(.acquire));

    session.arena = .init(session.options.allocator);
    errdefer session.arena.deinit();

    session.workers = null;

    try models_load(session);
    try buffers_reserve(session);

    session.input_end = .init(0);
    session.isolated_end = .init(0);
    session.isolated_start = .init(0);
    session.segment = .init(0);
    session.fade = 0;
    session.written = 0;
    session.listened = 0;
    session.locked = false;
    session.position = 0;
    session.produced = 0;
    session.segment_seen = 0;
    session.enrollment.start();
}

pub fn deinit(session: *Session) void {
    assert(session.thread == null);
    assert(session.loaded.load(.acquire));

    if (session.workers) |workers| {
        workers.deinit(session.options.allocator);
        session.options.allocator.destroy(workers);
        session.workers = null;
    }

    session.arena.deinit();
}

pub fn stop(session: *Session) void {
    assert(session.options.directory.len > 0);
    assert(session.options.parts >= 1);

    session.stopping.store(true, .seq_cst);
    session.notify();

    if (session.thread) |thread| thread.join();

    session.thread = null;
}

fn models_load(session: *Session) Error!void {
    assert(session.options.directory.len > 0);
    assert(session.options.parts >= 1);

    const options = session.options;
    const arena = session.arena.allocator();
    const graph = try options.allocator.create(onnx.Graph);
    defer options.allocator.destroy(graph);

    const open_options: std.Io.Dir.OpenOptions = .{
        .access_sub_paths = true,
        .follow_symlinks = true,
        .iterate = false,
    };

    var directory = try std.Io.Dir.cwd().openDir(options.io, options.directory, open_options);
    defer directory.close(options.io);

    for (files) |file| {
        const limit: std.Io.Limit = .limited(file.bytes + 1);
        const allocator = options.allocator;
        const bytes = try directory.readFileAlloc(options.io, file.name, allocator, limit);
        defer allocator.free(bytes);

        if (bytes.len != file.bytes) return error.ModelUnknown;

        engine.Network.digest_verify(bytes, file.digest) catch return error.ModelUnknown;
        try graph.parse(bytes);

        if (std.mem.eql(u8, file.name, "chunk.onnx")) {
            try session.separator.init(arena, graph);
        } else {
            try session.enroller.init(arena, graph);
        }
    }
}

fn buffers_reserve(session: *Session) Error!void {
    assert(session.options.parts >= 1);
    assert(session.workers == null);

    const arena = session.arena.allocator();

    try session.speaker.init(arena);

    session.input = try arena.alloc(f32, input_capacity);
    session.isolated = try arena.alloc(f32, isolated_capacity);
    session.output = try arena.alloc(f32, Separator.frames_max * Stream.hop);
    session.outputs = try arena.alloc(f32, Separator.frames_max * Stream.window);
    session.scratch = try arena.alloc(f32, Pool.scratch_floats);
    session.stream.start();

    @memset(session.input, 0);
    @memset(session.isolated, 0);

    if (session.options.parts >= 2) {
        const allocator = session.options.allocator;
        const workers = try allocator.create(Workers);
        errdefer allocator.destroy(workers);

        try workers.init(allocator, .{
            .band_size = Pool.scratch_floats,
            .io = session.options.io,
            .parts = session.options.parts,
            .samples_size = 0,
        });

        session.workers = workers;
    }

    session.pool = .{ .scratch = session.scratch, .workers = session.workers };
}

fn idle_wait(session: *Session) void {
    assert(session.loaded.load(.acquire));
    assert(session.listened % frame_samples == 0);

    if (session.input_end.load(.acquire) != session.consumed()) return;

    session.wake_wait();
}

fn wake_wait(session: *Session) void {
    const seen = session.wake.load(.seq_cst);

    session.sleeping.store(true, .seq_cst);
    defer session.sleeping.store(false, .seq_cst);

    if (session.input_end.load(.seq_cst) != session.consumed()) return;
    if (session.stopping.load(.seq_cst)) return;

    session.options.io.futexWaitUncancelable(u32, &session.wake.raw, seen);

    assert(session.sleeping.load(.monotonic));
}

fn consumed(session: *const Session) u64 {
    assert(session.listened % frame_samples == 0);
    assert(session.position <= session.input_end.load(.acquire));

    return if (session.locked) session.position else session.listened;
}

fn notify(session: *Session) void {
    assert(session.options.parts >= 1);
    assert(session.options.directory.len > 0);

    _ = session.wake.fetchAdd(1, .seq_cst);

    if (session.sleeping.load(.seq_cst)) {
        session.options.io.futexWake(u32, &session.wake.raw, 1);
    }
}

fn drain(session: *Session) void {
    assert(session.loaded.load(.acquire));
    assert(session.listened % frame_samples == 0);

    const segment = session.segment.load(.acquire);

    if (segment != session.segment_seen) {
        session.segment_seen = segment;

        if (session.locked) session.stream_start(session.input_end.load(.acquire));
    }

    if (!session.locked) session.listen();
    if (session.locked) session.isolate();
}

fn listen(session: *Session) void {
    assert(!session.locked);
    assert(!session.enrollment.complete());

    const end = session.input_end.load(.acquire);
    const oldest = end -| history_samples;

    session.listened = @max(session.listened, oldest);

    while (session.listened + frame_samples <= end) {
        var frame: [frame_samples]f32 = undefined;

        session.input_copy(session.listened, &frame);
        session.enrollment.update(&frame);
        session.listened += frame_samples;

        if (session.enrollment.complete()) break;
    }

    if (!session.enrollment.complete()) return;

    const utterance = &session.enrollment.utterance;

    session.enroller.enroll(&session.pool, utterance, &session.speaker);
    session.locked = true;
    session.stream_start(@max(oldest, session.listened -| warm_samples));
}

fn stream_start(session: *Session, position: u64) void {
    assert(session.locked);
    assert(position % frame_samples == 0);
    assert(position <= session.input_end.load(.acquire));

    session.stream.start();
    session.position = position;
    session.produced = position;
    session.isolated_start.store(position, .release);
    session.isolated_end.store(position, .release);
}

fn isolate(session: *Session) void {
    assert(session.locked);
    assert(session.produced <= session.position);

    var rounds: u64 = 0;

    while (rounds < input_capacity) : (rounds += 1) {
        if (session.stopping.load(.acquire)) return;
        if (session.segment.load(.acquire) != session.segment_seen) return;

        const end = session.input_end.load(.acquire);

        if (end - session.position > history_samples) {
            log.warn("voice isolation fell behind by {d} samples", .{end - session.position});
            session.stream_start(end);

            return;
        }

        const taken: u32 = @intCast(@min(session.stream.room(), end - session.position));

        if (taken > 0) {
            var chunk: [Stream.pending_max]f32 = undefined;

            session.input_copy(session.position, chunk[0..taken]);
            session.stream.push(chunk[0..taken]);
            session.position += taken;
        }

        const count = session.stream.frames();

        if (count == 0) return;

        session.batch_run(count);
    }
}

fn batch_run(session: *Session, count: u32) void {
    assert(count > 0);
    assert(count <= Separator.frames_max);

    const outputs = session.outputs[0 .. count * Stream.window];

    session.separator.run(&session.speaker, &session.pool, &.{
        .count = count,
        .output = outputs,
        .samples = session.stream.samples(count),
    });

    const written = session.stream.finish(outputs, session.output);

    for (session.output[0..written], 0..) |sample, index| {
        const position = session.produced + index;

        session.isolated[@intCast(position & (isolated_capacity - 1))] = sample;
    }

    session.produced += written;
    session.isolated_end.store(session.produced, .release);
}

fn input_copy(session: *const Session, position: u64, target: []f32) void {
    assert(target.len <= input_capacity);
    assert(position + target.len <= session.input_end.load(.acquire));

    for (target, 0..) |*sample, index| {
        sample.* = session.input[@intCast((position + index) & (input_capacity - 1))];
    }
}

pub fn process(
    session: *Session,
    input: *const [frame_samples]f32,
    output: *[frame_samples]f32,
) void {
    assert(session.loaded.load(.acquire));
    assert(session.written == session.input_end.load(.monotonic));

    for (input, 0..) |sample, index| {
        session.input[@intCast((session.written + index) & (input_capacity - 1))] = sample;
    }

    session.written += frame_samples;
    session.input_end.store(session.written, .release);
    session.notify();

    const span: Span = .{
        .end = session.isolated_end.load(.acquire),
        .first = session.isolated_start.load(.acquire),
    };

    for (output, 0..) |*sample, index| {
        const now = session.written - frame_samples + index;

        if (now < latency_samples) {
            sample.* = 0;
            continue;
        }

        const position = now - latency_samples;
        const raw = session.input[@intCast(position & (input_capacity - 1))];

        const isolated = session.isolated_at(position, span) orelse {
            session.fade = 0;
            sample.* = raw;
            continue;
        };

        session.fade = @min(1, session.fade + 1.0 / @as(f32, fade_samples));
        sample.* = raw + (isolated - raw) * session.fade;
    }
}

fn isolated_at(session: *const Session, position: u64, span: Span) ?f32 {
    assert(span.end <= session.written);
    assert(position < session.written);

    if (position < span.first) return null;
    if (position >= span.end) return null;

    assert(span.end - position <= isolated_capacity);

    return session.isolated[@intCast(position & (isolated_capacity - 1))];
}

pub fn restart(session: *Session) void {
    assert(session.options.directory.len > 0);
    assert(session.fade >= 0);

    session.fade = 0;
    _ = session.segment.fetchAdd(1, .release);
    session.notify();
}

const testing = std.testing;

test "a span torn between a restart's two stores reads as empty, never as stale output" {
    const session = try testing.allocator.create(Session);
    defer testing.allocator.destroy(session);

    const isolated = try testing.allocator.alloc(f32, isolated_capacity);
    defer testing.allocator.free(isolated);

    for (isolated, 0..) |*sample, index| sample.* = @floatFromInt(index);

    session.isolated = isolated;
    session.written = 9_600;

    const torn: Span = .{ .end = 4_800, .first = 6_400 };
    const whole: Span = .{ .end = 6_400, .first = 4_800 };

    for (0..session.written) |position| {
        try testing.expect(session.isolated_at(position, torn) == null);

        const inside = position >= whole.first and position < whole.end;
        const expected: ?f32 = if (inside) @floatFromInt(position) else null;

        try testing.expectEqual(expected, session.isolated_at(position, whole));
    }
}
