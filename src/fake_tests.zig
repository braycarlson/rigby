const std = @import("std");

const FakeEffects = @import("testing/fake_effects.zig");
const jpeg = @import("jpeg.zig");
const pipeline_module = @import("pipeline.zig");
const platform = @import("platform.zig");
const Shutter = @import("shutter.zig");

const Fake = platform.Fake;
const Pipeline = pipeline_module.PipelineType(Fake, FakeEffects);
const State = pipeline_module.State;
const assert = std.debug.assert;
const testing = std.testing;

test {
    _ = @import("platform/fake.zig");
    _ = @import("testing/fake_denoiser.zig");
    _ = @import("testing/fake_effects.zig");
    _ = @import("testing/fake_waiter.zig");
}

const fake_target: pipeline_module.Extent = .{
    .height = Fake.frame_height,
    .width = Fake.frame_width,
};
const effects_off: FakeEffects.Options = .{ .enabled = false, .failure = null };

fn options_of(platform_options: Fake.Options, effects: *FakeEffects) Pipeline.Options {
    assert(platform_options.consumers.len <= Fake.script_count_max);
    assert(fake_target.width == Fake.frame_width);
    assert(effects.opens == 0);

    return .{
        .camera = "",
        .io = testing.io,
        .output = "",
        .platform = platform_options,
        .preview = null,
        .processor = effects,
        .shutter = null,
        .target = fake_target,
    };
}

fn session_open(pipeline: *Pipeline, options: *const Pipeline.Options) !void {
    assert(options.target.height == Fake.frame_height);
    assert(options.target.width == Fake.frame_width);

    try pipeline.init(testing.allocator);
    errdefer pipeline.deinit(testing.allocator);

    try pipeline.open(options);
}

fn session_close(pipeline: *Pipeline) void {
    assert(pipeline.output.len >= Fake.frame_bytes);

    pipeline.close();
    pipeline.deinit(testing.allocator);
}

fn conserved(pipeline: *const Pipeline) !void {
    const counters = &pipeline.counters;

    try testing.expectEqual(
        counters.frames_taken,
        counters.frames_written + counters.frames_dropped,
    );

    try testing.expectEqual(counters.frames_written, pipeline.observed.delivered.load(.acquire));
    try testing.expectEqual(@as(u32, 0), pipeline.platform.outstanding_count());
}

test "the camera stays off until a consumer arrives" {
    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    try session_open(&pipeline, &options_of(.{ .consumers = &.{0} }, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u32, 0), pipeline.platform.called(.camera_start));
    try testing.expectEqual(@as(u32, 1), pipeline.platform.written_count);
    try testing.expectEqual(State.idle, pipeline.state);
    try conserved(&pipeline);
}

test "a consumer starts the camera once and its departure stops it" {
    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    try session_open(
        &pipeline,
        &options_of(.{ .consumers = &.{ 0, 1, 0 }, .frames_per_session = 5 }, &effects),
    );

    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u32, 1), pipeline.platform.called(.camera_start));
    try testing.expectEqual(@as(u32, 1), pipeline.platform.called(.camera_stop));
    try testing.expectEqual(@as(u64, 5), pipeline.counters.frames_written);
    try testing.expectEqual(@as(u32, 8), pipeline.platform.written_count);
    try testing.expectEqual(State.idle, pipeline.state);
    try conserved(&pipeline);
}

test "each consumer session starts and stops the camera exactly once" {
    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    try session_open(
        &pipeline,
        &options_of(.{ .consumers = &.{ 1, 0, 1, 0, 1, 0 } }, &effects),
    );

    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u32, 3), pipeline.platform.called(.camera_start));
    try testing.expectEqual(@as(u32, 3), pipeline.platform.called(.camera_stop));
    try testing.expectEqual(@as(u64, 12), pipeline.counters.frames_written);
    try conserved(&pipeline);
}

test "frames reach the loopback device byte for byte" {
    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    try session_open(
        &pipeline,
        &options_of(.{ .consumers = &.{1}, .frames_per_session = 3 }, &effects),
    );

    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    for (pipeline.platform.written, 0..) |byte, offset| {
        const expected = Fake.pattern_byte(.{ .offset = @intCast(offset), .sequence = 2 });

        try testing.expectEqual(expected, byte);
    }
}

fn expect_black(pipeline: *const Pipeline) !void {
    for (pipeline.platform.written, 0..) |byte, offset| {
        const expected: u8 = if (offset % 2 == 0) 16 else 128;

        try testing.expectEqual(expected, byte);
    }
}

test "an arriving consumer gets a fresh black frame before the camera delivers" {
    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    try session_open(
        &pipeline,
        &options_of(.{ .consumers = &.{1}, .frames_per_session = 0 }, &effects),
    );

    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u32, 2), pipeline.platform.written_count);
    try testing.expectEqual(@as(u64, 0), pipeline.counters.frames_written);
    try expect_black(&pipeline);
}

test "a departing consumer leaves a black frame rather than its last camera frame" {
    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    try session_open(
        &pipeline,
        &options_of(.{ .consumers = &.{ 1, 0 }, .frames_per_session = 3 }, &effects),
    );

    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u64, 3), pipeline.counters.frames_written);
    try testing.expectEqual(@as(u32, 6), pipeline.platform.written_count);
    try expect_black(&pipeline);
}

test "a full loopback queue drops frames and every buffer comes back" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    const options: Fake.Options = .{
        .consumers = &.{ 1, 0 },
        .frames_per_session = 9,
        .loopback_full_period = 3,
    };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u64, 9), pipeline.counters.frames_taken);
    try testing.expectEqual(@as(u64, 3), pipeline.counters.frames_dropped);
    try testing.expectEqual(@as(u64, 6), pipeline.counters.frames_written);
    try conserved(&pipeline);
}

test "a busy camera leaves the pipeline idle without an error" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    try session_open(
        &pipeline,
        &options_of(.{ .consumers = &.{ 1, 0 }, .fault = .camera_start }, &effects),
    );

    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u64, 0), pipeline.counters.camera_starts);
    try testing.expectEqual(@as(u64, 0), pipeline.counters.frames_taken);
    try testing.expectEqual(State.idle, pipeline.state);
}

test "a lost camera ends the run and still releases the device" {
    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    try session_open(
        &pipeline,
        &options_of(.{ .consumers = &.{1}, .fault = .camera_take }, &effects),
    );

    defer session_close(&pipeline);

    try testing.expectError(error.DeviceLost, pipeline.run());
    try testing.expectEqual(State.streaming, pipeline.state);
    try conserved(&pipeline);
}

test "a lost camera leaves a black frame rather than its last camera frame" {
    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    const options: Fake.Options = .{
        .consumers = &.{1},
        .fault = .camera_take,
        .fault_skips = 2,
    };

    try session_open(&pipeline, &options_of(options, &effects));

    const lost = pipeline.run();

    session_close(&pipeline);

    try testing.expectError(error.DeviceLost, lost);
    try testing.expectEqual(@as(u64, 2), pipeline.counters.frames_written);
    try expect_black(&pipeline);
}

test "a lost loopback during a frame still returns the buffer to the camera" {
    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    const options: Fake.Options = .{
        .consumers = &.{1},
        .fault = .loopback_write,
        .fault_skips = 2,
    };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectError(error.DeviceLost, pipeline.run());
    try testing.expectEqual(@as(u64, 1), pipeline.counters.frames_dropped);
    try conserved(&pipeline);
}

test "a failed wait ends the run with its error" {
    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    try session_open(&pipeline, &options_of(.{ .fault = .wait }, &effects));
    defer session_close(&pipeline);

    try testing.expectError(error.WaitFailed, pipeline.run());
}

test "a missing device fails setup before anything is opened" {
    const cases = [_]struct { Fake.Inventory, pipeline_module.Error }{
        .{ .camera_missing, error.CameraMissing },
        .{ .loopback_missing, error.LoopbackMissing },
    };

    for (cases) |case| {
        var pipeline: Pipeline = undefined;
        var effects: FakeEffects = undefined;

        effects.init(effects_off);

        const result = session_open(
            &pipeline,
            &options_of(.{ .inventory = case[0] }, &effects),
        );

        try testing.expectError(case[1], result);
    }
}

test "every fault during setup unwinds what setup had opened" {
    const cases = [_]struct { Fake.Call, pipeline_module.Error }{
        .{ .init, error.ControlUnavailable },
        .{ .camera_open, error.DeviceUnavailable },
        .{ .camera_modes, error.RequestFailed },
        .{ .loopback_open, error.DeviceUnavailable },
        .{ .loopback_configure, error.FormatRejected },
        .{ .loopback_write, error.DeviceLost },
        .{ .loopback_watch, error.RequestFailed },
    };

    for (cases) |case| {
        var pipeline: Pipeline = undefined;
        var effects: FakeEffects = undefined;

        effects.init(effects_off);

        const result = session_open(
            &pipeline,
            &options_of(.{ .fault = case[0] }, &effects),
        );

        try testing.expectError(case[1], result);
        try testing.expect(!pipeline.platform.camera_opened);
        try testing.expect(!pipeline.platform.loopback_opened);
    }
}

test "a session that ends leaves no frame in the memory it used" {
    var pipeline: Pipeline = undefined;
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    try pipeline.init(testing.allocator);
    defer pipeline.deinit(testing.allocator);

    try pipeline.open(&options_of(.{ .consumers = &.{1}, .frames_per_session = 3 }, &effects));

    const status = pipeline.run();
    const used = pipeline.memory[0 .. 3 * pipeline.output.len];
    const written = !std.mem.allEqual(u8, used, 0);

    pipeline.close();

    try testing.expectEqual(pipeline_module.Status.shutdown, try status);
    try testing.expect(written);
    try testing.expect(std.mem.allEqual(u8, used, 0));
}

test "a session that fails to open leaves no frame in the memory it used" {
    const cases = [_]struct { Fake.Call, pipeline_module.Error }{
        .{ .loopback_open, error.DeviceUnavailable },
        .{ .loopback_watch, error.RequestFailed },
    };

    for (cases) |case| {
        var pipeline: Pipeline = undefined;
        var effects: FakeEffects = undefined;

        effects.init(effects_off);

        try pipeline.init(testing.allocator);
        defer pipeline.deinit(testing.allocator);

        const result = pipeline.open(&options_of(.{ .fault = case[0] }, &effects));
        const used = pipeline.memory[0 .. 3 * pipeline.output.len];

        try testing.expectError(case[1], result);
        try testing.expect(used.len >= 3 * Fake.frame_bytes);
        try testing.expect(std.mem.allEqual(u8, used, 0));
    }
}

test "compressed frames are decoded before they reach the loopback" {
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    var pipeline: Pipeline = undefined;

    const options: Fake.Options = .{
        .camera = .compressed,
        .consumers = &.{1},
        .frames_per_session = 2,
    };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(platform.interface.Fourcc.mjpeg, pipeline.mode.format);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    var decoder: jpeg.Decoder = undefined;
    var expected: [Fake.frame_bytes]u8 = undefined;
    const image = try decoder.decode(Fake.compressed_frame, &expected);

    try testing.expectEqual(Fake.frame_width, image.width);
    try testing.expectEqual(@as(u64, 2), pipeline.counters.frames_written);
    try testing.expectEqualSlices(u8, &expected, &pipeline.platform.written);
    try conserved(&pipeline);
}

test "an active processor transforms every frame of its session" {
    var effects: FakeEffects = undefined;

    effects.init(.{ .enabled = true, .failure = null });

    var pipeline: Pipeline = undefined;
    const options: Fake.Options = .{ .consumers = &.{1}, .frames_per_session = 3 };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u32, 1), effects.opens);
    try testing.expectEqual(@as(u32, 3), effects.processes);
    try testing.expectEqual(@as(u64, 3), pipeline.counters.frames_processed);

    for (pipeline.platform.written, 0..) |byte, offset| {
        const original = Fake.pattern_byte(.{ .offset = @intCast(offset), .sequence = 2 });

        try testing.expectEqual(255 - original, byte);
    }

    try conserved(&pipeline);
}

test "each session opens and closes the processor once" {
    var effects: FakeEffects = undefined;

    effects.init(.{ .enabled = true, .failure = null });

    var pipeline: Pipeline = undefined;
    const options: Fake.Options = .{ .consumers = &.{ 1, 0, 1, 0 }, .frames_per_session = 2 };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u32, 2), effects.opens);
    try testing.expectEqual(@as(u32, 2), effects.closes);
    try testing.expect(!pipeline.effects_open);
    try expect_black(&pipeline);
}

test "a processor change made before the camera starts applies to its first session" {
    var effects: FakeEffects = undefined;

    effects.init(effects_off);
    effects.enabled_pending = true;

    var pipeline: Pipeline = undefined;
    const options: Fake.Options = .{ .consumers = &.{1}, .frames_per_session = 3 };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u32, 1), effects.opens);
    try testing.expectEqual(@as(u64, 3), pipeline.counters.frames_processed);
    try conserved(&pipeline);
}

test "a processor that fails to open lets the frames pass through" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    var effects: FakeEffects = undefined;

    effects.init(.{ .enabled = true, .failure = .open });

    var pipeline: Pipeline = undefined;
    const options: Fake.Options = .{ .consumers = &.{1}, .frames_per_session = 2 };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u32, 0), effects.processes);
    try testing.expectEqual(@as(u64, 2), pipeline.counters.frames_written);

    for (pipeline.platform.written, 0..) |byte, offset| {
        try testing.expectEqual(
            Fake.pattern_byte(.{ .offset = @intCast(offset), .sequence = 1 }),
            byte,
        );
    }
}

test "a processor that fails mid-session is closed and the frame passes through" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    var effects: FakeEffects = undefined;

    effects.init(.{ .enabled = true, .failure = .process });

    var pipeline: Pipeline = undefined;
    const options: Fake.Options = .{ .consumers = &.{1}, .frames_per_session = 3 };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u32, 1), effects.processes);
    try testing.expectEqual(@as(u32, 1), effects.closes);
    try testing.expectEqual(@as(u64, 0), pipeline.counters.frames_processed);
    try testing.expectEqual(@as(u64, 3), pipeline.counters.frames_written);
    try testing.expect(!pipeline.effects_open);
}

test "frames waiting behind one in flight are decoded during its flight and delivered next" {
    var decoder: jpeg.Decoder = undefined;
    var decoded: [Fake.frame_bytes]u8 = undefined;

    _ = try decoder.decode(Fake.compressed_frame, &decoded);

    for ([_]bool{ false, true }) |overlap| {
        var effects: FakeEffects = undefined;

        effects.init(.{ .enabled = true, .failure = null });
        effects.overlap = overlap;

        var pipeline: Pipeline = undefined;

        const options: Fake.Options = .{
            .camera = .compressed,
            .consumers = &.{1},
            .frames_per_session = 4,
        };

        try session_open(&pipeline, &options_of(options, &effects));
        defer session_close(&pipeline);

        try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

        const ahead: u64 = if (overlap) 3 else 0;

        try testing.expectEqual(ahead, pipeline.counters.frames_ahead);
        try testing.expectEqual(@as(u64, 4), pipeline.counters.frames_written);
        try testing.expectEqual(@as(u64, 4), pipeline.counters.frames_processed);
        try testing.expectEqual(@as(u32, 4), effects.processes);

        for (pipeline.platform.written, decoded) |actual, original| {
            try testing.expectEqual(255 - original, actual);
        }

        try conserved(&pipeline);
    }
}

test "a processor that fails with a frame in flight drops that frame and the rest pass through" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    var effects: FakeEffects = undefined;

    effects.init(.{ .enabled = true, .failure = .complete });
    effects.overlap = true;

    var pipeline: Pipeline = undefined;

    const options: Fake.Options = .{
        .camera = .compressed,
        .consumers = &.{1},
        .frames_per_session = 4,
    };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    var decoder: jpeg.Decoder = undefined;
    var expected: [Fake.frame_bytes]u8 = undefined;

    _ = try decoder.decode(Fake.compressed_frame, &expected);

    try testing.expectEqual(@as(u32, 1), effects.processes);
    try testing.expectEqual(@as(u32, 1), effects.closes);
    try testing.expectEqual(@as(u64, 0), pipeline.counters.frames_processed);
    try testing.expectEqual(@as(u64, 1), pipeline.counters.frames_dropped);
    try testing.expectEqual(@as(u64, 3), pipeline.counters.frames_written);
    try testing.expectEqualSlices(u8, &expected, &pipeline.platform.written);
    try testing.expect(!pipeline.effects_open);
    try conserved(&pipeline);
}

test "frames the camera skipped are counted apart from the frames taken" {
    var effects: FakeEffects = undefined;

    effects.init(effects_off);

    var pipeline: Pipeline = undefined;

    const options: Fake.Options = .{
        .consumers = &.{1},
        .frame_skipped = 2,
        .frames_per_session = 3,
    };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u64, 3), pipeline.counters.frames_taken);
    try testing.expectEqual(@as(u64, 6), pipeline.counters.frames_skipped);
    try conserved(&pipeline);
}

test "a picture the camera repeats gives way to the shutter frame until it changes again" {
    var effects: FakeEffects = undefined;

    effects.init(.{ .enabled = true, .failure = null });

    const still: Fake.Span = .{ .count = pipeline_module.still_frames_min + 4, .first = 3 };
    const frames_count = still.first + still.count + 3;
    var pipeline: Pipeline = undefined;

    const options: Fake.Options = .{
        .consumers = &.{1},
        .frames_per_session = frames_count,
        .still = still,
    };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    const passed = still.count - (pipeline_module.still_frames_min - 1);
    const repeated = pipeline_module.still_frames_min - 2;
    const processed = frames_count - passed - repeated;

    try testing.expectEqual(@as(u64, passed), pipeline.counters.frames_still);
    try testing.expectEqual(@as(u64, repeated), pipeline.counters.frames_repeated);
    try testing.expectEqual(@as(u64, processed), pipeline.counters.frames_processed);
    try testing.expectEqual(processed, effects.processes);
    try testing.expectEqual(@as(u32, 1), effects.history_resets);

    for (pipeline.platform.written, 0..) |byte, offset| {
        const pattern: Fake.Pattern = .{ .offset = @intCast(offset), .sequence = frames_count - 1 };

        try testing.expectEqual(255 - Fake.pattern_byte(pattern), byte);
    }

    try conserved(&pipeline);
}

test "a session that ends on a repeated picture leaves rigby's shutter frame on the loopback" {
    const allocator = testing.allocator;
    const shutter = try allocator.create(Shutter);
    defer allocator.destroy(shutter);

    try shutter.init(allocator);
    defer shutter.deinit(allocator);

    var effects: FakeEffects = undefined;

    effects.init(.{ .enabled = true, .failure = null });

    const still: Fake.Span = .{ .count = pipeline_module.still_frames_min + 2, .first = 2 };
    var pipeline: Pipeline = undefined;

    const platform_options: Fake.Options = .{
        .consumers = &.{1},
        .frames_per_session = still.first + still.count,
        .still = still,
    };

    var options = options_of(platform_options, &effects);

    options.shutter = shutter;

    try session_open(&pipeline, &options);
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    const repeated: u64 = pipeline_module.still_frames_min - 2;
    var expected: [Fake.frame_bytes]u8 = undefined;

    try shutter.render(.{ .height = Fake.frame_height, .width = Fake.frame_width }, &expected);
    try testing.expectEqual(@as(u64, 3), pipeline.counters.frames_still);
    try testing.expectEqual(repeated, pipeline.counters.frames_repeated);
    try testing.expectEqual(@as(u32, 0), effects.history_resets);
    try testing.expectEqualSlices(u8, &expected, &pipeline.platform.written);
    try testing.expect(!std.mem.eql(u8, &Fake.still_pair, pipeline.platform.written[0..4]));
    try conserved(&pipeline);
}

test "a session that starts on the picture the last one ended on shows the shutter frame at once" {
    var effects: FakeEffects = undefined;

    effects.init(.{ .enabled = true, .failure = null });

    const frames_count = pipeline_module.still_frames_min + 2;
    const still: Fake.Span = .{ .count = frames_count, .first = 0 };
    var pipeline: Pipeline = undefined;

    const options: Fake.Options = .{
        .consumers = &.{ 1, 0, 1 },
        .frames_per_session = frames_count,
        .still = still,
    };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    const passed_first = frames_count - (pipeline_module.still_frames_min - 1);
    const passed: u64 = passed_first + frames_count;

    try testing.expectEqual(@as(u32, 2), pipeline.platform.called(.camera_start));
    try testing.expectEqual(passed, pipeline.counters.frames_still);
    try testing.expectEqual(@as(u32, 1), effects.processes);
    try testing.expectEqual(@as(u32, 0), effects.history_resets);
    try expect_black(&pipeline);
    try conserved(&pipeline);
}

test "frames skipped between two identical frames count toward a repeated picture" {
    var effects: FakeEffects = undefined;

    effects.init(.{ .enabled = true, .failure = null });

    const still: Fake.Span = .{ .count = 6, .first = 2 };
    var pipeline: Pipeline = undefined;

    const options: Fake.Options = .{
        .consumers = &.{1},
        .frame_skipped = 2,
        .frames_per_session = still.first + still.count,
        .still = still,
    };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u64, 3), pipeline.counters.frames_still);
    try testing.expectEqual(@as(u64, 2), pipeline.counters.frames_repeated);
    try testing.expectEqual(@as(u32, 3), effects.processes);
    try conserved(&pipeline);
}

test "a camera picture that keeps changing never passes a frame through as still" {
    var effects: FakeEffects = undefined;

    effects.init(.{ .enabled = true, .failure = null });

    const frames_count = 3 * pipeline_module.still_frames_min;
    var pipeline: Pipeline = undefined;
    const options: Fake.Options = .{ .consumers = &.{1}, .frames_per_session = frames_count };

    try session_open(&pipeline, &options_of(options, &effects));
    defer session_close(&pipeline);

    try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

    try testing.expectEqual(@as(u64, 0), pipeline.counters.frames_still);
    try testing.expectEqual(@as(u64, frames_count), pipeline.counters.frames_processed);
    try testing.expectEqual(@as(u32, 0), effects.history_resets);
    try conserved(&pipeline);
}

test "a compressed picture repeated behind a frame in flight gives way to the shutter frame" {
    var decoder: jpeg.Decoder = undefined;
    var decoded: [Fake.frame_bytes]u8 = undefined;

    _ = try decoder.decode(Fake.compressed_frame, &decoded);

    const still: Fake.Span = .{ .count = pipeline_module.still_frames_min + 2, .first = 1 };

    for ([_]bool{ false, true }) |overlap| {
        for ([_]u32{ 0, 2 }) |after| {
            var effects: FakeEffects = undefined;

            effects.init(.{ .enabled = true, .failure = null });
            effects.overlap = overlap;

            const frames_count = still.first + still.count + after;
            var pipeline: Pipeline = undefined;

            const options: Fake.Options = .{
                .camera = .compressed,
                .consumers = &.{1},
                .frames_per_session = frames_count,
                .still = still,
            };

            try session_open(&pipeline, &options_of(options, &effects));
            defer session_close(&pipeline);

            try testing.expectEqual(pipeline_module.Status.shutdown, try pipeline.run());

            try compressed_still_expect(&.{
                .after = after,
                .decoded = &decoded,
                .effects = &effects,
                .frames_count = frames_count,
                .pipeline = &pipeline,
            });
        }
    }
}

const StillCase = struct {
    after: u32,
    decoded: *const [Fake.frame_bytes]u8,
    effects: *const FakeEffects,
    frames_count: u32,
    pipeline: *const Pipeline,
};

fn compressed_still_expect(case: *const StillCase) !void {
    assert(case.pipeline.mode.format == .mjpeg);
    assert(case.effects.opens == 1);
    assert(case.after < case.frames_count);

    const resumed = case.after > 0;
    const counters = &case.pipeline.counters;
    const repeated = pipeline_module.still_frames_min - 2;

    try testing.expectEqual(@as(u64, case.frames_count), counters.frames_taken);
    try testing.expectEqual(@as(u64, 3), counters.frames_still);
    try testing.expectEqual(@as(u64, repeated), counters.frames_repeated);
    try testing.expectEqual(case.frames_count - 3 - repeated, case.effects.processes);
    try testing.expectEqual(@as(u32, @intFromBool(resumed)), case.effects.history_resets);
    try conserved(case.pipeline);

    if (!resumed) return expect_black(case.pipeline);

    for (case.pipeline.platform.written, case.decoded) |actual, original| {
        try testing.expectEqual(255 - original, actual);
    }
}

const audio = @import("audio.zig");
const mantra = @import("mantra");
const Tune = @import("melos").Tune;
const FakeCanceller = @import("testing/fake_canceller.zig");
const FakeConverter = @import("testing/fake_converter.zig");
const FakeDenoiser = @import("testing/fake_denoiser.zig");
const FakeIsolator = @import("testing/fake_isolator.zig");
const FakeWaiter = @import("testing/fake_waiter.zig");

const AudioBackend = struct {
    pub const Canceller = FakeCanceller;
    pub const Converter = FakeConverter;
    pub const Denoiser = FakeDenoiser;
    pub const Isolator = FakeIsolator;
    pub const Mixer = mantra.MixerType(mantra.Fake);
    pub const Waiter = FakeWaiter;
};

const Audio = audio.pipeline.PipelineType(AudioBackend);
const AudioSettings = audio.pipeline.Settings;
const DeviceID = mantra.Device.Id;

const audio_quiet: AudioSettings = .{
    .echo_cancellation = false,
    .noise_removal = false,
    .noise_removal_percent = 100,
    .speaker_noise_removal = false,
    .voice_conversion = false,
    .voice_isolation = false,
};

const audio_denoised: AudioSettings = .{
    .echo_cancellation = false,
    .noise_removal = true,
    .noise_removal_percent = 100,
    .speaker_noise_removal = false,
    .voice_conversion = false,
    .voice_isolation = false,
};

const audio_speaker: AudioSettings = .{
    .echo_cancellation = false,
    .noise_removal = false,
    .noise_removal_percent = 100,
    .speaker_noise_removal = true,
    .voice_conversion = false,
    .voice_isolation = false,
};

const canceller_fake: FakeCanceller = .loaded;
const denoiser_fake: FakeDenoiser = .{ .closes = 0, .frames = 0, .opens = 0 };
const isolator_fake: FakeIsolator = .loaded;
const mixer_healthy: mantra.Fake.Options = .{ .fault = null };

const Passage = struct {
    listener: mantra.Stream.Handle,
    pipeline: *Audio,
    speaker: mantra.Stream.Handle,
};

fn healthy_of(settings: AudioSettings) Audio.Options {
    assert(!settings.voice_conversion);
    assert(mixer_healthy.fault == null);

    return .{
        .canceller = canceller_fake,
        .converter = .idle,
        .denoiser = denoiser_fake,
        .isolator = isolator_fake,
        .mixer = mixer_healthy,
        .settings = settings,
        .strip = .neutral,
        .tune = .neutral,
        .voice = .neutral,
    };
}

fn audio_create(options: Audio.Options) !*Audio {
    assert(!options.settings.voice_conversion);

    const pipeline = try testing.allocator.create(Audio);
    errdefer testing.allocator.destroy(pipeline);

    try pipeline.init(options);

    assert(!pipeline.streaming());

    return pipeline;
}

fn audio_destroy(pipeline: *Audio) void {
    assert(!pipeline.streaming());

    pipeline.deinit();
    testing.allocator.destroy(pipeline);
}

fn stream_of(
    mixer: *AudioBackend.Mixer,
    direction: mantra.Direction,
    device: []const u8,
    channels: u8,
) !mantra.Stream.Handle {
    assert(device.len > 0);
    assert(direction.is_valid());
    assert(channels >= 1);
    assert(channels <= mantra.limits.stream_channels_max);

    return mixer.open_stream(&.{
        .channels = channels,
        .device = device,
        .direction = direction,
        .name = "test",
    });
}

fn module_drop(mixer: *AudioBackend.Mixer, module: mantra.Module) void {
    assert(@backingInt(module) != std.math.maxInt(u32));
    assert(@backingInt(module) >= mantra.Fake.module_index_first);

    mixer.unload_module(module) catch |err| {
        std.debug.panic("the test module did not unload: {t}", .{err});
    };
}

fn speaker_exists(mixer: *AudioBackend.Mixer) !bool {
    const speaker = try DeviceID.init(.render, audio.pipeline.speaker_sink);

    assert(speaker.is_valid());

    _ = mixer.get_state(&speaker) catch |err| switch (err) {
        error.DeviceUnknown => return false,
        else => |failure| return failure,
    };

    return true;
}

fn passage_expect(passage: Passage) !void {
    assert(passage.listener != passage.speaker);

    const mixer = &passage.pipeline.mixer;
    const spoken: [960]f32 = @splat(0.5);

    try testing.expect(passage.pipeline.streaming());
    try testing.expectEqual(@as(u32, 960), try mixer.write_stream(passage.speaker, &spoken));
    try passage.pipeline.step();

    var heard: [2 * 960]f32 = undefined;

    try testing.expectEqual(@as(u32, 2 * 960), mixer.read_stream(passage.listener, &heard));

    for (heard) |sample| try testing.expectEqual(@as(f32, 0.25), sample);
}

test "the virtual microphone carries processed audio only while an application records it" {
    const pipeline = try audio_create(healthy_of(audio_denoised));
    defer audio_destroy(pipeline);

    try pipeline.open();
    defer pipeline.close();

    const mixer = &pipeline.mixer;
    const microphone = try mixer.load_module("module-null-sink", "sink_name=test_microphone");
    defer module_drop(mixer, microphone);

    try mixer.set_default(&try DeviceID.init(.capture, "test_microphone.monitor"));
    try pipeline.step();
    try testing.expect(!pipeline.streaming());

    const voice = try stream_of(mixer, .render, "test_microphone", 1);
    const application = try stream_of(mixer, .capture, audio.pipeline.microphone_source, 2);

    try pipeline.step();
    try testing.expectEqualStrings("test_microphone.monitor", pipeline.chosen.slice());
    try passage_expect(.{ .listener = application, .pipeline = pipeline, .speaker = voice });
    try testing.expect(pipeline.level(.microphone) > 0.5);

    const denoiser = &pipeline.paths[@backingInt(audio.pipeline.Route.microphone)].chain.denoiser;

    try testing.expectEqual(@as(u32, 1), denoiser.opens);
    try testing.expectEqual(@as(u32, 0), denoiser.closes);
    try mixer.close_stream(voice);
    try mixer.close_stream(application);
    try pipeline.step();
    try testing.expect(!pipeline.streaming());
    try testing.expectEqual(@as(f32, 0), pipeline.level(.microphone));
    try testing.expectEqual(@as(u32, 1), denoiser.closes);
}

test "the speaker route follows its setting and an application playing into it" {
    const pipeline = try audio_create(healthy_of(audio_quiet));
    defer audio_destroy(pipeline);

    try pipeline.open();
    defer pipeline.close();

    const mixer = &pipeline.mixer;
    const speakers = try mixer.load_module("module-null-sink", "sink_name=test_speakers");
    defer module_drop(mixer, speakers);

    try mixer.set_default(&try DeviceID.init(.render, "test_speakers"));
    try testing.expect(!try speaker_exists(mixer));

    pipeline.configure(audio_speaker);

    try pipeline.step();
    try testing.expect(try speaker_exists(mixer));
    try testing.expect(!pipeline.streaming());

    const call = try stream_of(mixer, .render, audio.pipeline.speaker_sink, 1);
    const listener = try stream_of(mixer, .capture, "test_speakers.monitor", 2);

    try pipeline.step();
    try passage_expect(.{ .listener = listener, .pipeline = pipeline, .speaker = call });

    pipeline.configure(audio_quiet);

    try pipeline.step();
    try testing.expect(!pipeline.streaming());
    try testing.expect(!try speaker_exists(mixer));
    try mixer.close_stream(call);
    try mixer.close_stream(listener);
}

test "metering runs the microphone path with no application recording" {
    const pipeline = try audio_create(healthy_of(audio_quiet));
    defer audio_destroy(pipeline);

    try pipeline.open();
    defer pipeline.close();

    try pipeline.step();
    try testing.expect(!pipeline.streaming());
    try testing.expectEqual(@as(u32, 0), pipeline.routes_wanted_count());

    pipeline.meter(true);

    try pipeline.step();
    try testing.expect(pipeline.streaming());
    try testing.expectEqual(@as(u32, 1), pipeline.routes_wanted_count());

    pipeline.meter(false);

    try pipeline.step();
    try testing.expect(!pipeline.streaming());
    try testing.expectEqual(@as(u32, 0), pipeline.routes_wanted_count());
}

test "monitoring plays the processed microphone on the real output and follows the default" {
    const pipeline = try audio_create(healthy_of(audio_denoised));
    defer audio_destroy(pipeline);

    try pipeline.open();
    defer pipeline.close();

    const mixer = &pipeline.mixer;
    const microphone = try mixer.load_module("module-null-sink", "sink_name=test_microphone");
    defer module_drop(mixer, microphone);

    const speakers = try mixer.load_module("module-null-sink", "sink_name=test_speakers");
    defer module_drop(mixer, speakers);

    const headphones = try mixer.load_module("module-null-sink", "sink_name=test_headphones");
    defer module_drop(mixer, headphones);

    try mixer.set_default(&try DeviceID.init(.capture, "test_microphone.monitor"));
    try mixer.set_default(&try DeviceID.init(.render, "test_speakers"));
    try pipeline.step();
    try testing.expect(!pipeline.streaming());
    try testing.expect(!pipeline.monitoring());

    const voice = try stream_of(mixer, .render, "test_microphone", 1);
    const room = try stream_of(mixer, .capture, "test_speakers.monitor", 2);

    pipeline.monitor(true);

    try pipeline.step();
    try testing.expect(pipeline.monitoring());
    try testing.expectEqualStrings("test_speakers", pipeline.monitor_device.slice());
    try passage_expect(.{ .listener = room, .pipeline = pipeline, .speaker = voice });

    try mixer.set_default(&try DeviceID.init(.render, "test_headphones"));
    mixer.platform.emit(.default_changed, .render);
    try pipeline.step();
    try testing.expectEqualStrings("test_headphones", pipeline.monitor_device.slice());

    const ears = try stream_of(mixer, .capture, "test_headphones.monitor", 2);

    try passage_expect(.{ .listener = ears, .pipeline = pipeline, .speaker = voice });

    var stale: [960]f32 = undefined;

    try testing.expectEqual(@as(u32, 0), mixer.read_stream(room, &stale));

    pipeline.monitor(false);

    try pipeline.step();
    try testing.expect(!pipeline.monitoring());
    try testing.expect(!pipeline.streaming());
    try testing.expectEqual(@as(?mantra.Stream.Handle, null), pipeline.monitor_stream);
    try mixer.close_stream(voice);
    try mixer.close_stream(room);
    try mixer.close_stream(ears);
}

test "an application recording the virtual microphone keeps the route wanted with no device" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    const pipeline = try audio_create(healthy_of(audio_quiet));
    defer audio_destroy(pipeline);

    try pipeline.open();
    defer pipeline.close();

    const mixer = &pipeline.mixer;

    mixer.platform.remove(&try DeviceID.init(.capture, "fake-capture-0"));
    mixer.platform.remove(&try DeviceID.init(.capture, "fake-capture-1"));

    try pipeline.step();
    try testing.expectEqual(@as(u32, 0), pipeline.routes_wanted_count());

    const application = try stream_of(mixer, .capture, audio.pipeline.microphone_source, 2);

    try pipeline.step();
    try testing.expect(!pipeline.streaming());
    try testing.expectEqual(@as(u32, 1), pipeline.routes_wanted_count());
    try mixer.close_stream(application);
    try pipeline.step();
    try testing.expectEqual(@as(u32, 0), pipeline.routes_wanted_count());
}

test "a default device that rigby owns is passed over for a real one" {
    const pipeline = try audio_create(healthy_of(audio_quiet));
    defer audio_destroy(pipeline);

    try pipeline.open();
    defer pipeline.close();

    const mixer = &pipeline.mixer;

    try mixer.set_default(&try DeviceID.init(.capture, audio.pipeline.microphone_source));

    const application = try stream_of(mixer, .capture, audio.pipeline.microphone_source, 2);

    try testing.expect(pipeline.waiter.wakes.load(.acquire) > 0);
    try pipeline.step();
    try testing.expectEqualStrings("fake-capture-0", pipeline.chosen.slice());
    try mixer.close_stream(application);
    try pipeline.step();
    try testing.expect(!pipeline.streaming());
}

test "the default switch hands the system microphone to rigby and back to the one it replaced" {
    const handover: Handover = .{
        .before = "fake-capture-1",
        .channels = 2,
        .direction = .capture,
        .route = .microphone,
        .virtual = audio.pipeline.microphone_source,
    };

    try handover_check(&handover);
}

test "the default switch hands the system speaker to rigby and back to the one it replaced" {
    const handover: Handover = .{
        .before = "fake-render-1",
        .channels = 1,
        .direction = .render,
        .route = .speaker,
        .virtual = audio.pipeline.speaker_sink,
    };

    try handover_check(&handover);
}

const Handover = struct {
    before: []const u8,
    channels: u8,
    direction: mantra.Direction,
    route: audio.pipeline.Route,
    virtual: []const u8,
};

fn handover_check(handover: *const Handover) !void {
    assert(handover.before.len > 0);
    assert(std.mem.startsWith(u8, handover.virtual, "rigby_"));

    const pipeline = try audio_create(healthy_of(audio_speaker));
    defer audio_destroy(pipeline);

    try pipeline.open();
    defer pipeline.close();

    const mixer = &pipeline.mixer;

    try mixer.set_default(&try DeviceID.init(handover.direction, handover.before));
    mixer.platform.emit(.default_changed, null);
    try pipeline.step();
    try testing.expect(!held_of(pipeline.defaults(), handover.route));

    pipeline.default_set(handover.route, true);
    try pipeline.step();

    const taken = try mixer.default(handover.direction);

    try testing.expectEqualStrings(handover.virtual, taken.slice());
    try testing.expect(held_of(pipeline.defaults(), handover.route));

    const application = try stream_of(
        mixer,
        handover.direction,
        handover.virtual,
        handover.channels,
    );

    try pipeline.step();
    try testing.expectEqualStrings(handover.before, pipeline.chosen.slice());
    try mixer.close_stream(application);
    try pipeline.step();

    pipeline.default_set(handover.route, false);
    try pipeline.step();

    const released = try mixer.default(handover.direction);

    try testing.expectEqualStrings(handover.before, released.slice());
    try testing.expect(!held_of(pipeline.defaults(), handover.route));
}

fn held_of(defaults: audio.pipeline.Defaults, route: audio.pipeline.Route) bool {
    assert(defaults.padding == 0);
    assert(@backingInt(route) < 2);

    return switch (route) {
        .microphone => defaults.microphone,
        .speaker => defaults.speaker,
    };
}

test "the default switches follow a default changed outside rigby" {
    const pipeline = try audio_create(healthy_of(audio_speaker));
    defer audio_destroy(pipeline);

    try pipeline.open();
    defer pipeline.close();

    const mixer = &pipeline.mixer;

    try pipeline.step();
    try testing.expectEqual(audio.pipeline.Defaults.none, pipeline.defaults());
    try mixer.set_default(&try DeviceID.init(.capture, audio.pipeline.microphone_source));
    try mixer.set_default(&try DeviceID.init(.render, audio.pipeline.speaker_sink));
    try testing.expectEqual(audio.pipeline.Defaults.none, pipeline.defaults());

    mixer.platform.emit(.default_changed, null);
    try pipeline.step();

    try testing.expect(pipeline.defaults().microphone);
    try testing.expect(pipeline.defaults().speaker);
    try mixer.set_default(&try DeviceID.init(.capture, "fake-capture-0"));

    mixer.platform.emit(.default_changed, null);
    try pipeline.step();

    try testing.expect(!pipeline.defaults().microphone);
    try testing.expect(pipeline.defaults().speaker);
}

test "a default request for a missing speaker or a device rigby does not hold changes nothing" {
    const pipeline = try audio_create(healthy_of(audio_quiet));
    defer audio_destroy(pipeline);

    try pipeline.open();
    defer pipeline.close();

    testing.log_level = .err;
    defer testing.log_level = .warn;

    const mixer = &pipeline.mixer;

    pipeline.default_set(.speaker, true);
    try pipeline.step();

    const render = try mixer.default(.render);

    try testing.expectEqualStrings("fake-render-0", render.slice());
    try testing.expect(!pipeline.defaults().speaker);

    pipeline.default_set(.microphone, false);
    try pipeline.step();

    const capture = try mixer.default(.capture);

    try testing.expectEqualStrings("fake-capture-0", capture.slice());
    try testing.expect(!pipeline.defaults().microphone);
}

test "endpoints left from an earlier run are taken over and unloaded with the rest" {
    const pipeline = try audio_create(healthy_of(audio_quiet));
    defer audio_destroy(pipeline);

    const mixer = &pipeline.mixer;

    try mixer.init(mixer_healthy);
    defer mixer.deinit();

    const stale_arguments = "sink_name=" ++ audio.pipeline.microphone_sink;
    const stale = try mixer.load_module("module-null-sink", stale_arguments);

    try pipeline.attach();
    try testing.expectEqual(@as(?mantra.Module, stale), pipeline.loaded[0]);
    try testing.expect(pipeline.loaded[1] != null);
    try testing.expect(pipeline.loaded[1] != stale);

    pipeline.detach();

    const sink = try DeviceID.init(.render, audio.pipeline.microphone_sink);
    const source = try DeviceID.init(.capture, audio.pipeline.microphone_source);

    try testing.expectError(error.DeviceUnknown, mixer.get_state(&sink));
    try testing.expectError(error.DeviceUnknown, mixer.get_state(&source));
    try testing.expectError(error.ModuleRefused, mixer.unload_module(stale));

    for (pipeline.loaded) |module| try testing.expectEqual(@as(?mantra.Module, null), module);
}

test "an endpoint no module owns is used as it is and never unloaded" {
    const pipeline = try audio_create(healthy_of(audio_quiet));
    defer audio_destroy(pipeline);

    const mixer = &pipeline.mixer;

    try mixer.init(mixer_healthy);
    defer mixer.deinit();

    const monitor = audio.pipeline.microphone_sink ++ mantra.Fake.monitor_suffix;

    mixer.platform.add(.render, audio.pipeline.microphone_sink, "Native Sink");
    mixer.platform.add(.capture, monitor, "Native Sink Monitor");

    try pipeline.attach();
    try testing.expectEqual(@as(?mantra.Module, null), pipeline.loaded[0]);

    pipeline.detach();

    const sink = try DeviceID.init(.render, audio.pipeline.microphone_sink);

    _ = try mixer.get_state(&sink);

    try testing.expectEqual(mantra.Owner.none, try mixer.get_owner(&sink));
}

test "a sound server that refuses a step unwinds what the open had done" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    for ([_]mantra.Fake.Call{ .init, .modules_load, .events_subscribe }) |call| {
        const options: Audio.Options = .{
            .canceller = canceller_fake,
            .converter = .idle,
            .denoiser = denoiser_fake,
            .isolator = isolator_fake,
            .mixer = .{ .fault = call },
            .settings = audio_quiet,
            .strip = .neutral,
            .tune = .neutral,
            .voice = .neutral,
        };

        const pipeline = try audio_create(options);
        defer audio_destroy(pipeline);

        try testing.expect(std.meta.isError(pipeline.open()));

        for (pipeline.loaded) |module| try testing.expectEqual(@as(?mantra.Module, null), module);
    }
}

test "the strip and the tune reach the microphone chain and spare the speaker" {
    const pipeline = try audio_create(healthy_of(audio_speaker));
    defer audio_destroy(pipeline);

    try pipeline.open();
    defer pipeline.close();

    const strip = strip_extreme(true);
    const tune = Tune.controls_of(.choir, Tune.setup_of(&Tune.Controls.neutral));

    pipeline.strip_configure(strip);
    pipeline.tune_configure(&tune);

    try pipeline.step();

    const microphone = &pipeline.paths[@backingInt(audio.pipeline.Route.microphone)].chain;
    const speaker = &pipeline.paths[@backingInt(audio.pipeline.Route.speaker)].chain;

    try testing.expectEqual(strip, microphone.strip.controls);
    try testing.expectEqual(tune, microphone.tune.controls);
    try testing.expectEqual(audio.Strip.Controls.neutral, speaker.strip.controls);
    try testing.expectEqual(Tune.Controls.neutral, speaker.tune.controls);

    pipeline.strip_configure(.neutral);

    try pipeline.step();
    try testing.expectEqual(audio.Strip.Controls.neutral, microphone.strip.controls);
    try testing.expectEqual(tune, microphone.tune.controls);
}

fn strip_extreme(maximum: bool) audio.Strip.Controls {
    assert(audio.Strip.Controls.neutral.valid());
    assert(audio.Strip.decibels_max > 0);

    var controls: audio.Strip.Controls = .neutral;

    for (std.enums.values(audio.Strip.Control)) |control| {
        const range = audio.Strip.range_of(control);

        controls.set(control, if (maximum) range.maximum else range.minimum);
    }

    assert(controls.valid());

    return controls;
}

const RoundTrip = struct {
    conversion: bool,
    noise: bool,
    percents: []const u7,
    speaker: bool,
};

fn settings_round_trip(round_trip: *const RoundTrip) !void {
    assert(round_trip.percents.len > 0);
    assert(round_trip.percents.len <= 100);

    for (round_trip.percents) |percent| {
        for ([_]bool{ false, true }) |echo| {
            for ([_]bool{ false, true }) |isolation| {
                const settings: AudioSettings = .{
                    .echo_cancellation = echo,
                    .noise_removal = round_trip.noise,
                    .noise_removal_percent = percent,
                    .speaker_noise_removal = round_trip.speaker,
                    .voice_conversion = round_trip.conversion,
                    .voice_isolation = isolation,
                };

                const bits = audio.pipeline.settings_pack(settings);

                try testing.expectEqual(settings, audio.pipeline.settings_unpack(bits));
            }
        }
    }
}

test "settings pack into one word and unpack to the same values" {
    const percents = [_]u7{ 0, 37, 100 };

    for ([_]bool{ false, true }) |conversion| {
        for ([_]bool{ false, true }) |noise| {
            for ([_]bool{ false, true }) |speaker| {
                try settings_round_trip(&.{
                    .conversion = conversion,
                    .noise = noise,
                    .percents = &percents,
                    .speaker = speaker,
                });
            }
        }
    }

    const conversion_bit: u64 = 1 << 9;
    const echo_bit: u64 = 1 << 10;
    const isolation_bit: u64 = 1 << 11;
    const quiet = audio.pipeline.settings_pack(audio_quiet);
    var conversion_only = audio_quiet;
    var echo_only = audio_quiet;
    var isolation_only = audio_quiet;

    conversion_only.voice_conversion = true;
    echo_only.echo_cancellation = true;
    isolation_only.voice_isolation = true;

    const packed_conversion = audio.pipeline.settings_pack(conversion_only);

    try testing.expectEqual(quiet | conversion_bit, packed_conversion);
    try testing.expectEqual(quiet | echo_bit, audio.pipeline.settings_pack(echo_only));
    try testing.expectEqual(quiet | isolation_bit, audio.pipeline.settings_pack(isolation_only));

    try testing.expectEqual(@as(i32, -12), strip_extreme(false).get(.treble));
    try testing.expectEqual(@as(i32, 100), strip_extreme(true).get(.gate));
}
