const std = @import("std");

const engine = @import("../engine.zig");
const parity = @import("parity.zig");

const Allocator = std.mem.Allocator;
const Matting = engine.Matting;
const Portrait = engine.Portrait;
const Segmenter = engine.Segmenter;
const assert = std.debug.assert;
const testing = std.testing;

pub const model_path = "models/selfie_multiclass_256x256.tflite";
pub const model_bytes_max: u32 = 32 << 20;
pub const tolerance: f32 = 4e-3;
pub const tolerance_half: f32 = 3e-2;

const portrait = @embedFile("../engine/fixtures/segmenter_256x256.rgb");
const reference = @embedFile("../engine/fixtures/segmenter_classes.u8");
const plane = Segmenter.extent * Segmenter.extent;

comptime {
    assert(portrait.len == 3 * plane);
    assert(reference.len == Segmenter.class_count * plane);
}

pub fn model_read(allocator: Allocator) ![]u8 {
    assert(model_path.len > 0);
    assert(model_bytes_max > 0);

    const directory = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(model_bytes_max);

    const model = directory.readFileAlloc(testing.io, model_path, allocator, limit) catch |err| {
        std.log.err("the segmenter tests read {s}; run `just models` for it", .{model_path});

        return err;
    };

    assert(model.len > 0);

    return model;
}

pub fn check(comptime Executor: type, executor_options: Executor.Options, bound: f32) !void {
    assert(bound > 0);
    assert(executor_options.parts >= 1);

    const allocator = testing.allocator;
    const model = try model_read(allocator);
    defer allocator.free(model);

    const segmenter = try allocator.create(Segmenter);
    defer allocator.destroy(segmenter);

    try segmenter.init(allocator, model);
    defer segmenter.deinit(allocator);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    standalone(matting, segmenter);

    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), executor_options);
    defer executor.deinit(allocator);

    const values = try allocator.alloc(f32, Segmenter.class_count * plane);
    defer allocator.free(values);

    for (values[0 .. 3 * plane], portrait) |*value, byte| {
        value.* = @as(f32, @floatFromInt(byte)) / 255;
    }

    try executor.write(segmenter.input, values[0 .. 3 * plane]);
    try executor.run(matting.operations.slice());
    try executor.read(segmenter.classes, values);

    var largest: f32 = 0;

    for (values, reference) |value, byte| {
        const want = @as(f32, @floatFromInt(byte)) / 255;

        largest = @max(largest, @abs(value - want));
    }

    try testing.expect(largest <= bound);
}

pub fn standalone(matting: *Matting, segmenter: *const Segmenter) void {
    assert(segmenter.operations.count > 0);
    assert(segmenter.activation_size > 0);

    matting.active = segmenter.operations;
    matting.activation_size = segmenter.activation_size;
    matting.depth = null;
    matting.layers = undefined;
    matting.operations = segmenter.operations;
    matting.plan = undefined;
    matting.segmenter = null;
    matting.stages = null;
    matting.weights = segmenter.weights;

    const input = segmenter.input;

    matting.regions = .{
        .alpha = input,
        .coefficient_a = input,
        .coefficient_b = input,
        .foreground = input,
        .frames = null,
        .skin = null,
        .source = input,
        .states = .{ input, input, input, input },
    };
}

pub const Networks = struct {
    depth: ?[]const u8 = null,
    portrait: ?Portrait.Models = null,
};

pub fn recolor_follows_hair(
    comptime Executor: type,
    executor_options: Executor.Options,
    networks: *const Networks,
) !void {
    assert(executor_options.parts >= 1);
    assert(reference.len == Segmenter.class_count * plane);

    if (networks.depth) |bytes| assert(bytes.len > 0);
    if (networks.portrait) |models| assert(models.appearance.len > 0);

    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    const segmenter_model = try model_read(allocator);
    defer allocator.free(segmenter_model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    var options = effects_options;

    options.depth = networks.depth;
    options.portrait = networks.portrait;
    options.segmenter = segmenter_model;

    try matting.init(allocator, model, &options);
    defer matting.deinit(allocator);

    const without = try allocator.create(Matting);
    defer allocator.destroy(without);

    options.segmenter = null;

    try without.init(allocator, model, &options);
    defer without.deinit(allocator);

    const frames = matting.regions.frames.?;
    const size = frames.output.size() * @sizeOf(f32);
    const buffers = try allocator.alloc(u8, 4 * size);
    defer allocator.free(buffers);

    parity.portrait_pack(buffers[0..size], portrait);

    var settings = parity.effects_settings_of(.blur);

    settings.mirror = false;
    matting.settings_apply(&settings);
    without.settings_apply(&settings);

    const plain_count = matting.active.count;
    const input = buffers[0..size];
    const plain = buffers[size..][0..size];
    const unloaded = buffers[3 * size ..][0..size];

    try testing.expectEqual(without.active.count, plain_count);
    try frame_run(Executor, matting, &.{ .input = input, .output = plain }, executor_options);
    try frame_run(Executor, without, &.{ .input = input, .output = unloaded }, executor_options);
    try testing.expectEqualSlices(u8, unloaded, plain);

    settings.hair = .{ 0.9, 0.1, 0.6 };
    matting.settings_apply(&settings);

    const tinted = buffers[2 * size ..][0..size];

    try testing.expect(matting.active.count > plain_count);
    try frame_run(Executor, matting, &.{ .input = input, .output = tinted }, executor_options);
    try changes_expect(&.{ .plain = plain, .tinted = tinted });
}

pub fn recolor_keeps_room(comptime Executor: type, executor_options: Executor.Options) !void {
    assert(executor_options.parts >= 1);
    assert(reference.len == Segmenter.class_count * plane);

    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    const segmenter_model = try model_read(allocator);
    defer allocator.free(segmenter_model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    var options = effects_options;

    options.segmenter = segmenter_model;

    try matting.init(allocator, model, &options);
    defer matting.deinit(allocator);

    const frames = matting.regions.frames.?;
    const size = frames.output.size() * @sizeOf(f32);
    const buffers = try allocator.alloc(u8, 3 * size);
    defer allocator.free(buffers);

    const input = buffers[0..size];
    const plain = buffers[size..][0..size];

    parity.portrait_pack(input, portrait);

    var settings = parity.effects_settings_of(.none);

    settings.mirror = false;
    matting.settings_apply(&settings);

    try frame_run(Executor, matting, &.{ .input = input, .output = plain }, executor_options);
    try testing.expect(parity.difference_peak(&.{ .actual = plain, .expected = input }) <= 1);

    const tinted = buffers[2 * size ..][0..size];

    settings.hair = .{ 0.9, 0.1, 0.6 };
    matting.settings_apply(&settings);

    try frame_run(Executor, matting, &.{ .input = input, .output = tinted }, executor_options);
    try changes_expect(&.{ .plain = plain, .tinted = tinted });
}

pub fn portrait_frame(bytes: []u8) void {
    assert(bytes.len * 3 == portrait.len * 2);
    assert(portrait.len == 3 * plane);

    parity.portrait_pack(bytes, portrait);
}

pub const Outputs = struct {
    plain: []const u8,
    tinted: []const u8,
};

pub fn changes_expect(outputs: *const Outputs) !void {
    assert(outputs.plain.len == outputs.tinted.len);
    assert(outputs.plain.len == plane * 2);

    const plain = outputs.plain;
    const tinted = outputs.tinted;

    var changed: u32 = 0;
    var in_hair: u32 = 0;
    const hair = @backingInt(Segmenter.Class.hair);

    for (0..plane) |pixel| {
        const pair = @divFloor(pixel, 2) * 4;
        const chroma = if (pixel % 2 == 0) pair + 1 else pair + 3;
        const before = plain[chroma];
        const after = tinted[chroma];

        if (@max(before, after) - @min(before, after) <= 8) continue;

        changed += 1;

        if (reference[hair * plane + pixel] >= 51) in_hair += 1;
    }

    try testing.expect(changed > 500);
    try testing.expect(in_hair * 10 >= changed * 8);
}

const effects_options: Matting.Options = .{
    .effects = true,
    .guided = true,
    .height = Segmenter.extent,
    .ratio = 0.5,
    .width = Segmenter.extent,
};

const Frame = struct {
    input: []const u8,
    output: []u8,
};

fn frame_run(
    comptime Executor: type,
    matting: *const Matting,
    frame: *const Frame,
    executor_options: Executor.Options,
) !void {
    assert(executor_options.parts >= 1);
    assert(frame.input.len == frame.output.len);

    const allocator = testing.allocator;
    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), executor_options);
    defer executor.deinit(allocator);

    const frames = matting.regions.frames.?;

    try executor.write_bytes(frames.input, frame.input);
    try executor.run(matting.program_active());
    try executor.read_bytes(frames.output, frame.output);
}
