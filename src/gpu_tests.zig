const std = @import("std");

const Effects = @import("effects.zig");
const engine = @import("engine.zig");
const GPUProcess = @import("gpu_process.zig");
const VoiceProcess = @import("audio/converter/process.zig");
const conversion_fixtures = @import("testing/conversion_fixtures.zig");
const conversion_parity = @import("testing/conversion_parity.zig");
const depth_parity = @import("testing/depth_parity.zig");
const operation_parity = @import("testing/operation_parity.zig");
const parity = @import("testing/parity.zig");
const platform = @import("platform.zig");
const portrait_parity = @import("testing/portrait_parity.zig");
const program_options = @import("program_options");
const segmenter_parity = @import("testing/segmenter_parity.zig");

const Device = engine.Device;
const assert = std.debug.assert;
const testing = std.testing;

const half: Device.Options = .{ .io = testing.io, .parts = 1, .precision = .half };
const short_clip = "src/audio/converter/fixtures/pcm16.wav";
const single: Device.Options = .{ .io = testing.io, .parts = 1, .precision = .single };
const voice_clip = "src/engine/fixtures/conversion/clip.wav";

test "the single precision GPU runs attention, layer norm, and the new operations like the CPU" {
    assert(single.precision == .single);
    assert(single.parts == 1);

    try operation_parity.agree(Device, single, 1e-4);
}

test "the half precision GPU runs attention, layer norm, and the new operations like the CPU" {
    assert(half.precision == .half);
    assert(half.parts == 1);

    try operation_parity.agree(Device, half, 1.5e-2);
}

test "the GPU runs volume convolutions over every depth like the CPU" {
    assert(half.precision == .half);
    assert(single.precision == .single);

    try operation_parity.volumes_agree(Device, single, 1e-4);
    try operation_parity.volumes_agree(Device, half, 1.5e-2);
}

test "the single precision GPU X-VC network matches the transcription on every recorded step" {
    assert(single.precision == .single);
    assert(conversion_parity.tolerance > 0);

    const report = try conversion_parity.check(Device, single);

    try conversion_parity.expect_within(&report);
}

test "the voice process converts each window as the device does inside this process" {
    const allocator = testing.allocator;
    const loaded = try conversion_parity.Loaded.open(allocator);
    defer loaded.close(allocator);

    const device = try allocator.create(Device);
    defer allocator.destroy(device);

    try device.init(allocator, loaded.conversion.executable(), single);
    defer device.deinit(allocator);

    try loaded.conversion.clip_load(Device, device, loaded.result);

    const voice = try allocator.create(VoiceProcess);
    defer allocator.destroy(voice);

    const cancel: std.atomic.Value(bool) = .init(false);

    const ready = try voice.init(&.{
        .cancel = &cancel,
        .io = testing.io,
        .model_path = "models/xvc.pt",
        .parts = conversion_parity.conditioning_parts,
        .program = program_options.program,
    });

    defer voice.deinit();

    try testing.expect(ready.step_microseconds > 0);
    try testing.expect(ready.step_microseconds <= VoiceProcess.busy_max);

    try testing.expectEqual(VoiceProcess.Outcome.clip_short, try voice.clip_load(short_clip));
    try testing.expectEqual(VoiceProcess.Outcome.loaded, try voice.clip_load(voice_clip));

    for (0..conversion_fixtures.steps_count) |index| {
        const step: u32 = @intCast(index);

        conversion_fixtures.window_fill(step, voice.window());

        const busy = try voice.step();
        const expected = try loaded.step_run(Device, device, step);
        const difference = conversion_parity.kept_difference(voice.kept(), &expected);

        try testing.expect(busy > 0);
        try testing.expect(difference <= conversion_parity.tolerance);
    }
}

test "the single precision GPU portrait networks match the PyTorch reference on the astronaut" {
    assert(single.precision == .single);
    assert(portrait_parity.options.effects);

    const variant: portrait_parity.Variant = .{ .precision = .single, .segmenter = null };
    const report = try portrait_parity.check(Device, single, &variant);

    try portrait_parity.expect_within(&report, .single);
}

test "the half precision GPU portrait networks match the PyTorch reference on the astronaut" {
    assert(half.precision == .half);
    assert(portrait_parity.options.effects);

    const variant: portrait_parity.Variant = .{ .precision = .half, .segmenter = null };
    const report = try portrait_parity.check(Device, half, &variant);

    try portrait_parity.expect_within(&report, .half);
}

test "the half precision GPU portrait networks match PyTorch with the segmenter loaded too" {
    assert(half.precision == .half);
    assert(portrait_parity.options.effects);

    const segmenter_model = try segmenter_parity.model_read(testing.allocator);
    defer testing.allocator.free(segmenter_model);

    const report = try portrait_parity.check(Device, half, &.{
        .precision = .half,
        .segmenter = segmenter_model,
    });

    try portrait_parity.expect_within(&report, .half);
}

test "the single precision GPU depth network matches ONNX Runtime on the astronaut" {
    assert(single.precision == .single);
    assert(depth_parity.options.effects);

    try depth_parity.check(Device, single, depth_parity.tolerance);
}

test "the half precision GPU depth network matches ONNX Runtime on the astronaut" {
    assert(half.precision == .half);
    assert(depth_parity.options.effects);

    try depth_parity.check(Device, half, depth_parity.tolerance_half);
}

test "the single precision GPU and the CPU produce the same frame with depth" {
    assert(single.precision == .single);
    assert(parity.levels_max > 0);

    try depth_parity.effects_agree(Device, single, depth_parity.agreement_single);
}

test "the half precision GPU and the CPU produce the same frame with depth" {
    assert(half.precision == .half);
    assert(parity.levels_max > 0);

    try depth_parity.effects_agree(Device, half, depth_parity.agreement_half);
}

test "the single precision GPU segmenter matches LiteRT on the astronaut" {
    assert(single.precision == .single);
    assert(segmenter_parity.tolerance > 0);

    try segmenter_parity.check(Device, single, segmenter_parity.tolerance);
}

test "the half precision GPU segmenter matches LiteRT on the astronaut" {
    assert(half.precision == .half);
    assert(segmenter_parity.tolerance_half > 0);

    try segmenter_parity.check(Device, half, segmenter_parity.tolerance_half);
}

test "the GPU recolours the hair the segmenter finds and nothing while Hair is unset" {
    assert(half.precision == .half);
    assert(half.parts == 1);

    try segmenter_parity.recolor_follows_hair(Device, half, &.{ .depth = null, .portrait = null });
}

test "with no background the GPU program skips the network and gives the camera frame back" {
    assert(single.precision == .single);
    assert(half.precision == .half);

    try parity.effects_none_keeps_frame(Device, single);
    try parity.effects_none_keeps_frame(Device, half);
}

test "the GPU program without the operations a background skips gives the whole program's frame" {
    assert(single.precision == .single);
    assert(half.precision == .half);

    try parity.effects_active_matches_whole(Device, single);
    try parity.effects_active_matches_whole(Device, half);
}

test "with no background the GPU recolours the hair and keeps the rest as the camera gave it" {
    assert(single.precision == .single);
    assert(half.precision == .half);

    try segmenter_parity.recolor_keeps_room(Device, single);
    try segmenter_parity.recolor_keeps_room(Device, half);
}

test "the GPU recolours the hair with Depth loaded beside the segmenter" {
    assert(half.precision == .half);
    assert(depth_parity.model_path.len > 0);

    const depth_model = try depth_parity.model_read(testing.allocator);
    defer testing.allocator.free(depth_model);

    try segmenter_parity.recolor_follows_hair(Device, half, &.{ .depth = depth_model });
}

test "the GPU recolours the hair with Depth and Portrait loaded beside the segmenter" {
    assert(half.precision == .half);
    assert(depth_parity.model_path.len > 0);

    const allocator = testing.allocator;
    const depth_model = try depth_parity.model_read(allocator);
    defer allocator.free(depth_model);

    var models: portrait_parity.Models = undefined;

    try models.read(allocator);
    defer models.free(allocator);

    const networks: segmenter_parity.Networks = .{
        .depth = depth_model,
        .portrait = models.portrait(),
    };

    try segmenter_parity.recolor_follows_hair(Device, half, &networks);
}

test "the single precision GPU network matches ONNX Runtime over two recurrent frames" {
    assert(parity.recurrent.frames == 2);
    assert(parity.recurrent.states);

    try parity.check_with(Device, &parity.recurrent, single, parity.tolerance);
}

test "the single precision GPU refiner matches ONNX Runtime at a fractional ratio" {
    assert(parity.refined.ratio < 1);
    assert(!parity.refined.states);

    try parity.check_with(Device, &parity.refined, single, parity.tolerance);
}

test "the half precision GPU network matches ONNX Runtime over two recurrent frames" {
    assert(parity.recurrent.frames == 2);
    assert(parity.recurrent.states);

    try parity.check_with(Device, &parity.recurrent, half, parity.tolerance_half);
}

test "the half precision GPU refiner matches ONNX Runtime at a fractional ratio" {
    assert(parity.refined.ratio < 1);
    assert(!parity.refined.states);

    try parity.check_with(Device, &parity.refined, half, parity.tolerance_half);
}

test "the single precision GPU and the CPU produce the same effects frame" {
    assert(parity.refined.width % 2 == 0);
    assert(parity.levels_max > 0);

    try parity.effects_agree_with(engine.Host, Device, single, parity.levels_max);
}

test "the half precision GPU and the CPU produce the same effects frame" {
    assert(parity.refined.width % 2 == 0);
    assert(parity.levels_max > 0);

    try parity.effects_agree_with(engine.Host, Device, half, parity.levels_max);
}

test "the GPU and the CPU agree on a dark frame lifted by the exposure gain" {
    assert(parity.refined.width % 2 == 0);
    assert(parity.refined.height > 0);

    try parity.effects_agree_gain(engine.Host, engine.Device, .{ .darkening = 3, .gain = 3 });
}

test "the GPU and the CPU agree on a frame the exposure gain lifts past full scale" {
    assert(parity.refined.width % 2 == 0);
    assert(parity.refined.height > 0);

    try parity.effects_agree_gain(engine.Host, engine.Device, .{ .darkening = 1, .gain = 3 });
}

test "the GPU background effects leave the opaque person as the camera captured them" {
    assert(parity.opaque_gains.len > 0);
    assert(half.precision == .half);

    try parity.effects_keep_opaque(engine.Device, half);
    try parity.effects_keep_opaque(engine.Device, single);
}

test "the GPU removes the person Only me leaves out, keeps the other, and an empty mask hides all" {
    assert(parity.subject_options.width == 2 * parity.refined.width);
    assert(half.precision == .half);

    try parity.subject_removes(engine.Device, half);
    try parity.subject_removes(engine.Device, single);
}

test "the GPU follows a settings change between frames" {
    assert(parity.refined.width % 2 == 0);
    assert(single.precision == .single);

    try parity.effects_settings_follow(single);
    try parity.effects_settings_follow(half);
}

const process_options: engine.Matting.Options = .{
    .effects = true,
    .guided = true,
    .height = 72,
    .ratio = 0.375,
    .width = 96,
};

const process_settings: engine.Matting.Settings = .{
    .alpha_high = 0.95,
    .alpha_low = 0.05,
    .background = .blur,
    .blur_radius = 4,
    .clothes = null,
    .color = .{ 0.1, 0.1, 0.1 },
    .depth = false,
    .hair = null,
    .mirror = true,
    .portrait = false,
    .portrait_matrix = .{ 1, 0, 0, 0, 1, 0 },
};

fn scene_fill(frame: []u8, seed: u64) void {
    assert(frame.len % 4 == 0);
    assert(frame.len > 0);
    assert(seed < 1 << 32);

    var prng = std.Random.DefaultPrng.init(seed);
    const random = prng.random();

    for (0..@divExact(frame.len, 4)) |pair| {
        const level: u8 = @intCast(16 + (pair * 7 + seed) % 200);

        frame[pair * 4 ..][0..4].* = .{
            level,
            random.intRangeAtMost(u8, 16, 240),
            level +| random.uintLessThan(u8, 16),
            random.intRangeAtMost(u8, 16, 240),
        };
    }
}

const Pair = struct {
    first: []const u8,
    second: []const u8,
};

fn difference_max(pair: *const Pair) u8 {
    assert(pair.first.len == pair.second.len);
    assert(pair.first.len > 0);

    var result: u8 = 0;

    for (pair.first, pair.second) |one, other| {
        result = @max(result, @max(one, other) - @min(one, other));
    }

    assert((result == 0) == std.mem.eql(u8, pair.first, pair.second));

    return result;
}

test "the GPU process gives the frames the device gives inside this process" {
    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(engine.Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &process_options);
    defer matting.deinit(allocator);

    matting.settings_apply(&process_settings);

    const device = try allocator.create(engine.Device);
    defer allocator.destroy(device);

    try device.init(allocator, matting.executable(), .{ .io = testing.io, .parts = 1 });
    defer device.deinit(allocator);

    try device.states_reset(matting);

    const gpu = try allocator.create(GPUProcess);
    defer allocator.destroy(gpu);

    try gpu.init(&.{
        .depth_path = "",
        .height = process_options.height,
        .io = testing.io,
        .model_path = parity.model_path,
        .portrait_path = "",
        .program = program_options.program,
        .ratio = process_options.ratio,
        .width = process_options.width,
    });

    defer gpu.deinit(testing.io);

    try gpu.settings_apply(process_settings);

    const frames = matting.regions.frames.?;
    const size = frames.input.size() * @sizeOf(f32);
    const buffers = try allocator.alloc(u8, 2 * size);
    defer allocator.free(buffers);

    const input = buffers[0..size];
    const expected = buffers[size..][0..size];

    for (0..4) |frame| {
        if (frame == 3) {
            try device.states_reset(matting);
            try gpu.states_reset();
        }

        scene_fill(input, frame);

        try device.write_bytes(frames.input, input);
        try device.run(matting.operations.slice());
        try device.read_bytes(frames.output, expected);

        try gpu.submit(input, &.{ .driving = .still, .gain = 1 });

        const actual = try gpu.complete();

        try testing.expect(difference_max(&.{ .first = expected, .second = actual }) <= 1);
        try testing.expect(!std.mem.eql(u8, input, actual));
    }
}

test "the GPU process takes Only me's mask and returns the thumbnail the device gives" {
    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(engine.Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &parity.subject_options);
    defer matting.deinit(allocator);

    matting.settings_apply(&parity.subject_settings);

    const device = try allocator.create(engine.Device);
    defer allocator.destroy(device);

    try device.init(allocator, matting.executable(), .{ .io = testing.io, .parts = 1 });
    defer device.deinit(allocator);

    try device.states_reset(matting);

    const gpu = try allocator.create(GPUProcess);
    defer allocator.destroy(gpu);

    try gpu.init(&.{
        .depth_path = "",
        .height = parity.subject_options.height,
        .io = testing.io,
        .model_path = parity.model_path,
        .portrait_path = "",
        .program = program_options.program,
        .ratio = parity.subject_options.ratio,
        .width = parity.subject_options.width,
    });

    defer gpu.deinit(testing.io);

    try gpu.settings_apply(parity.subject_settings);
    try subject_frames_compare(&.{ .device = device, .gpu = gpu, .matting = matting });
}

const Pipelines = struct {
    device: *engine.Device,
    gpu: *GPUProcess,
    matting: *const engine.Matting,
};

const removed_columns: u32 = 80;

fn subject_frames_compare(pipelines: *const Pipelines) !void {
    assert(pipelines.gpu.child_id() > 0);
    assert(pipelines.matting.regions.frames != null);

    const allocator = testing.allocator;
    const frames = pipelines.matting.regions.frames.?;
    const operations = pipelines.matting.operations.slice();
    const size = frames.input.size() * @sizeOf(f32);
    const count = frames.subject.size();
    const bytes = try allocator.alloc(u8, 3 * size);
    defer allocator.free(bytes);

    const values = try allocator.alloc(f32, 2 * count);
    defer allocator.free(values);

    const input = bytes[0..size];
    const expected = bytes[size..][0..size];
    const first = bytes[2 * size ..][0..size];

    try parity.pair_yuyv(input);
    mask_left_fill(values[0..count], frames.subject.width);

    for (0..3) |frame| {
        if (frame == 1) {
            try pipelines.device.write(frames.subject, values[0..count]);
            @memcpy(pipelines.gpu.subject_mask(count), values[0..count]);
        }

        if (frame == 2) {
            try pipelines.device.states_reset(pipelines.matting);
            try pipelines.gpu.states_reset();
        }

        try pipelines.device.write_bytes(frames.input, input);
        try pipelines.device.run(operations);
        try pipelines.device.read_bytes(frames.output, expected);
        try pipelines.device.read(frames.thumbnail, values[count..]);
        try pipelines.gpu.submit(input, &.{ .driving = .still, .gain = 1 });

        const actual = try pipelines.gpu.complete();

        try testing.expect(difference_max(&.{ .first = expected, .second = actual }) <= 1);
        try testing.expectEqual(frame == 1, left_uniform(actual, frames.output.width));

        for (values[count..], pipelines.gpu.thumbnail(count)) |device_value, process_value| {
            try testing.expectApproxEqAbs(device_value, process_value, 1e-3);
        }

        if (frame == 0) @memcpy(first, actual);
        if (frame == 2) try testing.expectEqualSlices(u8, first, actual);
    }
}

fn mask_left_fill(mask: []f32, width: u32) void {
    assert(width % 2 == 0);
    assert(mask.len % width == 0);

    for (mask, 0..) |*value, index| {
        const column: u32 = @intCast(index % width);

        value.* = if (column < @divExact(width, 2)) 0 else 1;
    }
}

fn left_uniform(frame: []const u8, width: u32) bool {
    assert(width > removed_columns);
    assert(frame.len % (2 * width) == 0);

    const pairs = @divExact(removed_columns, 2);
    const reference = frame[0..4];

    for (0..@divExact(frame.len, 2 * width)) |row| {
        const line = frame[row * 2 * width ..][0 .. 4 * pairs];

        for (0..pairs) |pair| {
            if (!std.mem.eql(u8, line[pair * 4 ..][0..4], reference)) return false;
        }
    }

    return true;
}

test "the GPU process reports each frame's kernel time, shorter than the frame's round trip" {
    const allocator = testing.allocator;
    const gpu = try allocator.create(GPUProcess);
    defer allocator.destroy(gpu);

    try gpu.init(&.{
        .depth_path = "",
        .height = process_options.height,
        .io = testing.io,
        .model_path = parity.model_path,
        .portrait_path = "",
        .program = program_options.program,
        .ratio = process_options.ratio,
        .width = process_options.width,
    });

    defer gpu.deinit(testing.io);

    try gpu.settings_apply(process_settings);
    try testing.expectEqual(@as(u64, 0), gpu.busy_take());
    try testing.expect(gpu.child_id() > 0);

    const size = @as(usize, process_options.width) * process_options.height * 2;
    const input = try allocator.alloc(u8, size);
    defer allocator.free(input);

    for (0..3) |frame| {
        scene_fill(input, frame);

        const start = std.Io.Clock.awake.now(testing.io);

        try gpu.submit(input, &.{ .driving = .still, .gain = 1 });

        _ = try gpu.complete();

        const round_trip = start.durationTo(std.Io.Clock.awake.now(testing.io)).nanoseconds;
        const busy = gpu.busy_take();

        try testing.expect(busy > 0);
        try testing.expect(busy * std.time.ns_per_us < round_trip);
    }
}

test "a GPU process without its model reports that the GPU is unavailable" {
    const gpu = try testing.allocator.create(GPUProcess);
    defer testing.allocator.destroy(gpu);

    testing.log_level = .err;
    defer testing.log_level = .warn;

    const result = gpu.init(&.{
        .depth_path = "",
        .height = process_options.height,
        .io = testing.io,
        .model_path = "models/absent.onnx",
        .portrait_path = "",
        .program = program_options.program,
        .ratio = process_options.ratio,
        .width = process_options.width,
    });

    try testing.expectError(error.GPUUnavailable, result);
}

test "the effects move to the CPU when the GPU process dies between frames" {
    assert(loss_mode.width == process_options.width);
    assert(GPUProcess.answer_timeout_ms > 0);

    try effects_survive(.exited);
}

test "the effects move to the CPU when the GPU process dies during a frame" {
    assert(loss_mode.width == process_options.width);
    assert(GPUProcess.answer_timeout_ms > 0);

    try effects_survive(.exited_during_frame);
}

test "the effects move to the CPU when the GPU process stops answering" {
    assert(loss_mode.width == process_options.width);
    assert(GPUProcess.answer_timeout_ms > 0);

    try effects_survive(.stalled);
}

const Loss = enum {
    exited,
    exited_during_frame,
    stalled,
};

const loss_mode: platform.interface.Mode = .{
    .format = .yuyv,
    .height = process_options.height,
    .interval = .{ .denominator = 30, .numerator = 1 },
    .width = process_options.width,
};

fn effects_survive(loss: Loss) !void {
    const allocator = testing.allocator;
    const effects = try allocator.create(Effects);
    defer allocator.destroy(effects);

    try effects_open(effects, program_options.program);
    defer effects_close(effects);

    const reference = try allocator.create(Effects);
    defer allocator.destroy(reference);

    try effects_open(reference, "");
    defer effects_close(reference);

    try testing.expect(effects.session.backend == .gpu);
    try testing.expect(reference.session.backend == .host);

    const bytes = @as(usize, loss_mode.width) * loss_mode.height * 2;
    const buffers = try allocator.alloc(u8, 4 * bytes);
    defer allocator.free(buffers);

    const before = buffers[0..bytes];
    const after = buffers[bytes..][0..bytes];
    const output = buffers[2 * bytes ..][0..bytes];

    scene_tint(before, 1);
    scene_tint(after, 2);

    for (0..2) |_| _ = try frame_run(effects, before, output);

    const child = effects.session.backend.gpu.child.id.?;

    testing.log_level = .err;
    defer testing.log_level = .warn;

    if (loss == .exited) {
        var changed = Effects.settings_default;

        changed.blur_strength = 0.3;

        try process_end(child);

        effects.configure(&changed);
        effects.update();
        reference.configure(&changed);
        reference.update();
    } else {
        try process_signal(child, .STOP);
    }

    try effects.submit(after, output);

    if (loss == .exited_during_frame) try process_end(child);

    const recovered = try effects.complete();
    const expected = buffers[3 * bytes ..][0..bytes];

    try testing.expect(effects.session.backend == .host);
    try testing.expectEqualSlices(u8, try frame_run(reference, after, expected), recovered);

    for (0..2) |_| {
        const actual = try frame_run(effects, after, output);
        const wanted = try frame_run(reference, after, expected);

        try testing.expectEqualSlices(u8, wanted, actual);
    }
}

const portrait_mode: platform.interface.Mode = .{
    .format = .yuyv,
    .height = 256,
    .interval = .{ .denominator = 30, .numerator = 1 },
    .width = 256,
};

test "Hair over no background recolours the hair through the GPU process and keeps the rest" {
    const allocator = testing.allocator;
    const effects = try allocator.create(Effects);
    defer allocator.destroy(effects);

    var settings = Effects.settings_default;

    settings.background = .none;
    settings.hair = .{ 0.9, 0.1, 0.6 };

    try recolor_open(effects, &settings);
    defer effects_close(effects);

    try testing.expect(effects.session.backend == .gpu);
    try testing.expect(effects.session.segmenter);

    const bytes = @as(usize, portrait_mode.width) * portrait_mode.height * 2;
    const buffers = try allocator.alloc(u8, 2 * bytes);
    defer allocator.free(buffers);

    const input = buffers[0..bytes];

    segmenter_parity.portrait_frame(input);

    const tinted = try frame_run(effects, input, buffers[bytes..]);

    try segmenter_parity.changes_expect(&.{ .plain = input, .tinted = tinted });
}

test "turning a background back on after None with Hair set resets the memory of earlier frames" {
    const allocator = testing.allocator;
    const bytes = @as(usize, portrait_mode.width) * portrait_mode.height * 2;
    const buffers = try allocator.alloc(u8, 5 * bytes);
    defer allocator.free(buffers);

    const input = buffers[0..bytes];
    const scratch = buffers[bytes..][0..bytes];
    var settings = Effects.settings_default;

    settings.hair = .{ 0.9, 0.1, 0.6 };

    const first = try allocator.create(Effects);
    defer allocator.destroy(first);

    try recolor_open(first, &settings);
    defer effects_close(first);

    for (0..3) |index| {
        scene_tint(input, index);
        _ = try frame_run(first, input, scratch);
    }

    segmenter_parity.portrait_frame(input);

    const carried = buffers[2 * bytes ..][0..bytes];

    @memcpy(carried, try frame_run(first, input, scratch));

    settings.background = .none;
    first.configure(&settings);
    first.update();
    _ = try frame_run(first, input, scratch);

    settings.background = .blur;
    first.configure(&settings);
    first.update();

    const resumed = buffers[3 * bytes ..][0..bytes];

    @memcpy(resumed, try frame_run(first, input, scratch));

    const second = try allocator.create(Effects);
    defer allocator.destroy(second);

    try recolor_open(second, &settings);
    defer effects_close(second);

    const fresh = buffers[4 * bytes ..][0..bytes];

    @memcpy(fresh, try frame_run(second, input, scratch));

    try testing.expect(!std.mem.eql(u8, fresh, carried));
    try testing.expectEqualSlices(u8, fresh, resumed);
}

fn recolor_open(effects: *Effects, settings: *const Effects.Settings) !void {
    assert(settings.hair != null);
    assert(program_options.program.len > 0);

    try effects.init(&.{
        .allocator = testing.allocator,
        .depth_path = "",
        .face_path = "",
        .gestures = &.{ null, null, null },
        .gpu = true,
        .hair_and_clothes_path = segmenter_parity.model_path,
        .hand_path = "",
        .installed = .initMany(&.{ .background, .hair_and_clothes }),
        .io = testing.io,
        .model_path = parity.model_path,
        .portrait_path = "",
        .program = program_options.program,
        .settings = settings.*,
    });

    errdefer effects.deinit();

    try effects.open(&portrait_mode);
}

fn effects_open(effects: *Effects, program: []const u8) !void {
    assert(program.len < std.Io.Dir.max_path_bytes);
    assert(parity.model_path.len > 0);

    try effects.init(&.{
        .allocator = testing.allocator,
        .depth_path = "",
        .face_path = "",
        .gestures = &.{ null, null, null },
        .gpu = true,
        .hair_and_clothes_path = "",
        .hand_path = "",
        .installed = .initOne(.background),
        .io = testing.io,
        .model_path = parity.model_path,
        .portrait_path = "",
        .program = program,
        .settings = Effects.settings_default,
    });

    errdefer effects.deinit();

    try effects.open(&loss_mode);
}

fn effects_close(effects: *Effects) void {
    assert(effects.opened);
    assert(effects.result == .none);

    effects.close();
    effects.deinit();
}

fn frame_run(effects: *Effects, input: []const u8, output: []u8) ![]const u8 {
    assert(input.len == output.len);
    assert(effects.opened);

    try effects.submit(input, output);

    return effects.complete();
}

fn process_signal(process: i32, signal: std.os.linux.SIG) !void {
    assert(process > 0);
    assert(process != std.os.linux.getpid());
    assert(signal == .KILL or signal == .STOP);

    const sent = std.os.linux.kill(process, signal);

    try testing.expectEqual(std.os.linux.E.SUCCESS, std.os.linux.errno(sent));
}

fn process_end(process: i32) !void {
    assert(process > 0);
    assert(process != std.os.linux.getpid());

    var information: std.os.linux.siginfo_t = undefined;
    const flags = std.os.linux.W.EXITED | std.os.linux.W.NOWAIT;

    try process_signal(process, .KILL);

    const waited = std.os.linux.waitid(.PID, process, &information, flags, null);

    try testing.expectEqual(std.os.linux.E.SUCCESS, std.os.linux.errno(waited));
}

fn scene_tint(frame: []u8, seed: u64) void {
    assert(frame.len % 4 == 0);
    assert(frame.len > 0);

    var prng = std.Random.DefaultPrng.init(seed);
    const random = prng.random();

    for (0..@divExact(frame.len, 4)) |pair| {
        const level: u8 = @intCast(16 + pair * 7 % 200);

        frame[pair * 4 ..][0..4].* = .{
            level,
            random.intRangeAtMost(u8, 16, 240),
            level,
            random.intRangeAtMost(u8, 16, 240),
        };
    }
}
