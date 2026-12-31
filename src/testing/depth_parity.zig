const std = @import("std");

const engine = @import("../engine.zig");
const parity = @import("parity.zig");

const Allocator = std.mem.Allocator;
const Depth = engine.Depth;
const Matting = engine.Matting;
const assert = std.debug.assert;
const testing = std.testing;

pub const model_path = "models/depth_anything_v2_small.onnx";
pub const tolerance: f32 = 3e-4;
pub const tolerance_half: f32 = 3e-2;

const portrait = @embedFile("../engine/fixtures/depth_266x266.rgb");
const reference = @embedFile("../engine/fixtures/depth_outputs.f16");
const plane = Depth.extent * Depth.extent;

comptime {
    assert(portrait.len == 3 * plane);
    assert(reference.len == 2 * plane);
}

pub const options: Matting.Options = .{
    .depth = null,
    .effects = true,
    .guided = false,
    .height = 72,
    .ratio = 1,
    .width = 96,
};

const effects_options: Matting.Options = .{
    .depth = null,
    .effects = true,
    .guided = true,
    .height = Depth.extent,
    .ratio = 0.5,
    .width = Depth.extent,
};

pub fn model_read(allocator: Allocator) ![]u8 {
    assert(model_path.len > 0);
    assert(engine.onnx.model_bytes_max > 0);

    const directory = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(engine.onnx.model_bytes_max);

    const model = directory.readFileAlloc(testing.io, model_path, allocator, limit) catch |err| {
        std.log.err("the depth tests read {s}; run `just models` to download it", .{model_path});

        return err;
    };

    assert(model.len > 0);

    return model;
}

pub const Span = struct {
    count: u32,
    first: u32,
};

pub fn network_span(matting: *const Matting) Span {
    assert(matting.depth != null);
    assert(matting.operations.count > 0);

    const depth = &matting.depth.?;
    var first: ?u32 = null;
    var last: ?u32 = null;

    for (matting.operations.slice(), 0..) |*operation, index| {
        switch (operation.*) {
            .normalize => |flow| {
                if (std.meta.eql(flow.input, depth.input)) first = @intCast(index);
            },
            .convolution => |convolution| {
                if (std.meta.eql(convolution.output, depth.output)) last = @intCast(index);
            },
            else => {},
        }
    }

    const start = first.?;
    const end = last.? + 1;

    assert(start < end);

    return .{ .count = end - start, .first = start };
}

pub fn check(comptime Executor: type, executor_options: Executor.Options, bound: f32) !void {
    assert(bound > 0);
    assert(executor_options.parts >= 1);

    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    const depth_model = try model_read(allocator);
    defer allocator.free(depth_model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    var with_depth = options;

    with_depth.depth = depth_model;

    try matting.init(allocator, model, &with_depth);
    defer matting.deinit(allocator);

    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), executor_options);
    defer executor.deinit(allocator);

    const values = try allocator.alloc(f32, 3 * plane);
    defer allocator.free(values);

    for (values, portrait) |*value, byte| value.* = @as(f32, @floatFromInt(byte)) / 255;

    const depth = &matting.depth.?;
    const span = network_span(matting);

    try executor.write(depth.input, values);
    try executor.run(matting.operations.operations[span.first..][0..span.count]);
    try executor.read(depth.output, values[0..plane]);

    try output_expect(values[0..plane], bound);
}

fn output_expect(actual: []const f32, bound: f32) !void {
    assert(actual.len == plane);
    assert(bound > 0);

    var range: f32 = 0;

    for (0..plane) |index| range = @max(range, reference_at(index));

    var excess: f32 = 0;

    for (actual, 0..) |value, index| {
        const want = reference_at(index);
        const allowed = 0.5 * ulp_half(want) + bound * range;

        excess = @max(excess, @abs(value - want) - allowed);
    }

    try testing.expect(range > 1);
    try testing.expect(excess <= 0);
}

fn reference_at(index: usize) f32 {
    assert(index < plane);
    assert(reference.len == 2 * plane);

    const bits = std.mem.readInt(u16, reference[index * 2 ..][0..2], .little);
    const result: f32 = @floatCast(@as(f16, @bitCast(bits)));

    assert(std.math.isFinite(result));

    return result;
}

fn ulp_half(value: f32) f32 {
    assert(!std.math.isNan(value));
    assert(@abs(value) < std.math.floatMax(f16));

    const magnitude = @max(@abs(value), std.math.floatMin(f16));
    const exponent = @floor(std.math.log2(magnitude));
    const result = std.math.pow(f32, 2, exponent - 10);

    assert(result > 0);

    return result;
}

pub const Agreement = struct {
    levels: u8,
    outlier_levels: u8,
    outliers_max: u32,
};

pub const agreement_exact: Agreement = .{ .levels = 0, .outlier_levels = 0, .outliers_max = 0 };
pub const agreement_single: Agreement = .{ .levels = 2, .outlier_levels = 2, .outliers_max = 0 };
pub const agreement_half: Agreement = .{ .levels = 2, .outlier_levels = 16, .outliers_max = 16 };

pub fn effects_agree(comptime Second: type, second: Second.Options, agreement: Agreement) !void {
    assert(agreement.outlier_levels >= agreement.levels);
    assert(second.parts >= 1);

    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    const depth_model = try model_read(allocator);
    defer allocator.free(depth_model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    var with_depth = effects_options;

    with_depth.depth = depth_model;

    try matting.init(allocator, model, &with_depth);
    defer matting.deinit(allocator);

    const frames = matting.regions.frames.?;
    const size = frames.output.size() * @sizeOf(f32);
    const buffers = try allocator.alloc(u8, 4 * size);
    defer allocator.free(buffers);

    parity.portrait_pack(buffers[0..size], portrait);

    var settings = parity.effects_settings_of(.blur);

    matting.settings_apply(&settings);

    const plain_count = matting.active.count;
    const host: engine.Host.Options = .{ .io = testing.io, .parts = 1 };
    const input = buffers[0..size];
    const plain = buffers[size..][0..size];

    try frame_run(engine.Host, matting, &.{ .input = input, .output = plain }, host);

    settings.depth = true;
    matting.settings_apply(&settings);

    try testing.expect(matting.active.count > plain_count);

    const outputs = buffers[2 * size ..][0 .. 2 * size];

    try frame_run(engine.Host, matting, &.{ .input = input, .output = outputs[0..size] }, host);
    try frame_run(Second, matting, &.{ .input = input, .output = outputs[size..] }, second);

    try testing.expect(!std.mem.eql(u8, plain, outputs[0..size]));
    try agreement_expect(&.{ .left = outputs[0..size], .right = outputs[size..] }, agreement);
}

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
    assert(matting.regions.frames != null);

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

const Pair = struct {
    left: []const u8,
    right: []const u8,
};

fn agreement_expect(pair: *const Pair, agreement: Agreement) !void {
    assert(pair.left.len == pair.right.len);
    assert(agreement.outlier_levels >= agreement.levels);

    const left = pair.left;
    const right = pair.right;

    var outliers: u32 = 0;
    var largest: u8 = 0;

    for (left, right) |first, second| {
        const difference = @max(first, second) - @min(first, second);

        largest = @max(largest, difference);

        if (difference > agreement.levels) outliers += 1;
    }

    try testing.expect(largest <= agreement.outlier_levels);
    try testing.expect(outliers <= agreement.outliers_max);
}
