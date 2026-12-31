const std = @import("std");

const Session = @import("isolator/session.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const log = std.log.scoped(.audio);

const Isolator = @This();

allocator: Allocator,
io: std.Io,
parts: u32,
path: []const u8,
session: ?*Session,

pub const Options = struct {
    allocator: Allocator,
    io: std.Io,
    parts: u32,
    path: []const u8,
};

const Started = struct {
    session: *Session,

    fn init(started: *Started, isolator: *const Isolator) StartError!void {
        assert(isolator.path.len > 0);
        assert(isolator.session == null);

        const allocator = isolator.allocator;
        const session = try allocator.create(Session);
        errdefer allocator.destroy(session);

        try session.start(&.{
            .allocator = allocator,
            .directory = isolator.path,
            .io = isolator.io,
            .parts = isolator.parts,
        });

        started.session = session;
    }
};

const StartError = Allocator.Error || std.Thread.SpawnError;

pub const File = Session.File;

pub const files = Session.files;
pub const frame_samples: u32 = Session.frame_samples;
pub const latency_samples: u32 = Session.latency_samples;

comptime {
    assert(frame_samples == 160);
    assert(files.len == 2);
}

pub fn of(options: *const Options) Isolator {
    assert(options.path.len <= std.Io.Dir.max_path_bytes);
    assert(options.parts >= 1);

    return .{
        .allocator = options.allocator,
        .io = options.io,
        .parts = options.parts,
        .path = options.path,
        .session = null,
    };
}

pub fn setup(isolator: *Isolator) void {
    assert(isolator.session == null);
    assert(isolator.path.len <= std.Io.Dir.max_path_bytes);

    if (isolator.path.len == 0) return;

    var started: Started = undefined;

    started.init(isolator) catch |err| {
        return log.warn("voice isolation is off: it did not start: {t}", .{err});
    };

    isolator.session = started.session;

    assert(isolator.session != null);
}

pub fn close(isolator: *Isolator) void {
    assert(isolator.path.len <= std.Io.Dir.max_path_bytes);

    const session = isolator.session orelse return;

    session.stop();

    if (session.loaded.load(.acquire)) session.deinit();

    isolator.allocator.destroy(session);
    isolator.session = null;

    assert(!isolator.ready());
}

pub fn ready(isolator: *const Isolator) bool {
    assert(isolator.path.len <= std.Io.Dir.max_path_bytes);
    assert(isolator.parts >= 1);

    const session = isolator.session orelse return false;

    return session.loaded.load(.acquire);
}

pub fn reset(isolator: *Isolator) void {
    assert(isolator.path.len <= std.Io.Dir.max_path_bytes);
    assert(isolator.parts >= 1);

    if (!isolator.ready()) return;

    isolator.session.?.restart();
}

pub fn process(
    isolator: *Isolator,
    input: *const [frame_samples]f32,
    output: *[frame_samples]f32,
) void {
    assert(isolator.ready());
    assert(@intFromPtr(input) != @intFromPtr(output));

    isolator.session.?.process(input, output);
}

const testing = std.testing;
const Enrollment = @import("isolator/enrollment.zig");
const parity = @import("isolator/parity.zig");

fn isolated_wait(session: *const Session) !void {
    assert(session.loaded.load(.acquire));
    assert(latency_samples > 2 * frame_samples);

    const wanted = session.written - (latency_samples - 2 * frame_samples);

    for (0..parity.wait_rounds_max) |_| {
        if (session.isolated_end.load(.acquire) >= wanted) return;

        try testing.io.sleep(.fromMicroseconds(200), .awake);
    }

    return error.Timeout;
}

fn expected_compute(
    session: *Session,
    audio: *const [parity.detector_samples]f32,
    expected: []f32,
) !void {
    assert(expected.len == audio.len);
    assert(session.thread == null);

    const enrollment = try testing.allocator.create(Enrollment);
    defer testing.allocator.destroy(enrollment);

    enrollment.start();

    for (0..parity.detector_lock_frame + 1) |index| {
        enrollment.update(audio[index * frame_samples ..][0..frame_samples]);
    }

    try testing.expect(enrollment.complete());

    const isolated = try testing.allocator.alloc(f32, audio.len);
    defer testing.allocator.free(isolated);

    session.enroller.enroll(&session.pool, &enrollment.utterance, &session.speaker);

    const written = parity.separate(session, audio, isolated);
    const start = (parity.detector_lock_frame + 1) * frame_samples;

    try testing.expect(written + latency_samples >= audio.len);

    for (expected, 0..) |*sample, now| {
        if (now < latency_samples) {
            sample.* = 0;
            continue;
        }

        const raw = audio[now - latency_samples];
        const ramp: f32 = @floatFromInt(now -| start + 1);
        const fade: f32 = if (now < start) 0 else @min(1, ramp / @as(f32, frame_samples));

        sample.* = raw + (isolated[now - latency_samples] - raw) * fade;
    }
}

test Isolator {
    const audio = try testing.allocator.create([parity.detector_samples]f32);
    defer testing.allocator.destroy(audio);

    const output = try testing.allocator.alloc(f32, audio.len);
    defer testing.allocator.free(output);

    const expected = try testing.allocator.alloc(f32, audio.len);
    defer testing.allocator.free(expected);

    parity.detector_signal(audio);

    var isolator: Isolator = .of(&.{
        .allocator = testing.allocator,
        .io = testing.io,
        .parts = 2,
        .path = parity.model_directory,
    });

    isolator.setup();
    defer isolator.close();

    try parity.ready_wait(&isolator);

    const session = isolator.session.?;

    for (0..@divExact(audio.len, frame_samples)) |frame| {
        const input = audio[frame * frame_samples ..][0..frame_samples];

        isolator.process(input, output[frame * frame_samples ..][0..frame_samples]);

        if (frame >= parity.detector_lock_frame) try isolated_wait(session);
    }

    session.stop();

    try expected_compute(session, audio, expected);

    for (expected, output) |wanted, produced| {
        try testing.expectApproxEqAbs(wanted, produced, 1e-5);
    }
}
