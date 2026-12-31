const std = @import("std");

const Resampler = @import("resampler.zig");
const session_module = @import("converter/session.zig");

const Allocator = std.mem.Allocator;
const Session = session_module.SessionType(Process);
const assert = std.debug.assert;
const log = std.log.scoped(.audio);

const Converter = @This();

allocator: Allocator,
io: std.Io,
model_path: []const u8,
parts: u32,
program: []const u8,
reported: std.atomic.Value(Status),
request: Request,
resampler: Resampler,
session: ?*Session,

pub const Options = struct {
    allocator: Allocator,
    io: std.Io,
    model_path: []const u8,
    parts: u32,
    program: []const u8,
};

pub const Process = @import("converter/process.zig");
pub const Request = session_module.Request;
pub const Status = session_module.Status;

const Started = struct {
    session: *Session,

    fn init(started: *Started, converter: *Converter) StartError!void {
        assert(converter.model_path.len > 0);
        assert(converter.session == null);

        const allocator = converter.allocator;
        const session = try allocator.create(Session);
        errdefer allocator.destroy(session);

        try session.start(&.{
            .io = converter.io,
            .model_path = converter.model_path,
            .parts = converter.parts,
            .program = converter.program,
            .request = &converter.request,
            .status = &converter.reported,
        });

        started.session = session;
    }
};

const StartError = Allocator.Error || std.Thread.SpawnError;

pub const frame_samples: u32 = Resampler.fullband_samples;
pub const path_bytes_max: u32 = Process.path_bytes_max;
const wideband_samples: u32 = Resampler.wideband_samples;

comptime {
    assert(frame_samples == 480);
    assert(session_module.wideband_samples == wideband_samples);
}

pub fn of(options: *const Options) Converter {
    assert(options.model_path.len <= Process.path_bytes_max);
    assert(options.parts >= 1);

    var converter: Converter = .{
        .allocator = options.allocator,
        .io = options.io,
        .model_path = options.model_path,
        .parts = options.parts,
        .program = options.program,
        .reported = std.atomic.Value(Status).init(.off),
        .request = .empty,
        .resampler = undefined,
        .session = null,
    };

    converter.resampler.init();

    return converter;
}

pub fn deinit(converter: *Converter) void {
    assert(converter.parts >= 1);
    assert(converter.model_path.len <= Process.path_bytes_max);

    const session = converter.session orelse return;

    session.stop();
    converter.allocator.destroy(session);
    converter.session = null;
}

pub fn setup(converter: *Converter) void {
    assert(converter.parts >= 1);
    assert(converter.model_path.len <= Process.path_bytes_max);

    if (converter.session != null) return;
    if (converter.model_path.len == 0) return log.warn("voice conversion has no model", .{});

    var started: Started = undefined;

    started.init(converter) catch |err| {
        converter.reported.store(.gpu_failed, .release);

        return log.warn("voice conversion is off: it did not start: {t}", .{err});
    };

    converter.session = started.session;
}

pub fn want(converter: *Converter, on: bool) void {
    assert(converter.parts >= 1);
    assert(converter.model_path.len <= Process.path_bytes_max);

    const session = converter.session orelse return;

    session.want(on);
}

pub fn clip_set(converter: *Converter, path: []const u8) void {
    converter.request.mutex.lockUncancelable(converter.io);
    defer converter.request.mutex.unlock(converter.io);

    assert(path.len <= Process.path_bytes_max);
    assert(converter.parts >= 1);

    converter.request.path.set(path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    _ = converter.request.generation.fetchAdd(1, .release);
}

pub fn status(converter: *const Converter) Status {
    assert(converter.parts >= 1);
    assert(converter.model_path.len <= Process.path_bytes_max);

    return converter.reported.load(.acquire);
}

pub fn restart(converter: *Converter) void {
    assert(converter.parts >= 1);
    assert(converter.model_path.len <= Process.path_bytes_max);

    converter.resampler.init();

    const session = converter.session orelse return;

    session.restart();
}

pub fn process(converter: *Converter, frame: *[frame_samples]f32) void {
    assert(converter.parts >= 1);
    assert(!std.math.isNan(frame[0]));

    var input: [wideband_samples]f32 = undefined;
    var output: [wideband_samples]f32 = @splat(0);

    converter.resampler.down(frame, &input);

    if (converter.session) |session| session.process(&input, &output);

    converter.resampler.up(&output, frame);
}

const testing = std.testing;

test "a converter that has not started passes silence, never the dry input" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    var converter: Converter = .of(&.{
        .allocator = testing.allocator,
        .io = testing.io,
        .model_path = "",
        .parts = 1,
        .program = "rigby",
    });

    defer converter.deinit();

    converter.setup();
    converter.want(true);
    converter.clip_set("clip.wav");
    converter.restart();

    try testing.expect(converter.session == null);
    try testing.expectEqual(Status.off, converter.status());

    var frame: [frame_samples]f32 = undefined;

    for (0..50) |block| {
        for (&frame, 0..) |*sample, index| {
            const time: f32 = @floatFromInt(block * frame_samples + index);

            sample.* = 0.5 * @sin(time * 0.0577);
        }

        converter.process(&frame);

        for (frame) |sample| try testing.expectEqual(@as(f32, 0), sample);
    }
}

test "a new clip path bumps the request generation once per choice" {
    var converter: Converter = .of(&.{
        .allocator = testing.allocator,
        .io = testing.io,
        .model_path = "",
        .parts = 1,
        .program = "rigby",
    });

    defer converter.deinit();

    const before = converter.request.generation.load(.acquire);

    converter.clip_set("first.wav");
    converter.clip_set("second.wav");

    try testing.expectEqual(before + 2, converter.request.generation.load(.acquire));
    try testing.expectEqualStrings("second.wav", converter.request.path.slice());

    converter.clip_set("");

    try testing.expectEqual(@as(u32, 0), converter.request.path.count());
}
