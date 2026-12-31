const std = @import("std");

const engine = @import("../engine.zig");
const parity = @import("parity.zig");

const Allocator = std.mem.Allocator;
const Matting = engine.Matting;
const Portrait = engine.Portrait;
const assert = std.debug.assert;
const motion = engine.motion;
const testing = std.testing;

pub const extent: u32 = 128;
pub const tolerance_half_mean: f32 = 5e-3;
pub const tolerance: f32 = 3e-4;
pub const tolerance_half: f32 = 3e-2;

const source = @embedFile("../engine/fixtures/portrait_source_128x128.rgb");
const reference = @embedFile("../engine/fixtures/portrait_reference_128x128.rgb");
const driving = @embedFile("../engine/fixtures/portrait_driving_128x128.rgb");
const outputs = @embedFile("../engine/fixtures/portrait_outputs.f16");
const plane = extent * extent;
const image_count = 3 * 4 * plane;
const heads_offset: u32 = 0;
const source_offset: u32 = 3 * motion.heads.count;
const driven_offset: u32 = source_offset + motion.point_values;
const image_offset: u32 = driven_offset + motion.point_values;
const model_bytes_max: u32 = 256 << 20;

const model_names = [_][]const u8{
    "appearance_feature_extractor.pth",
    "spade_generator.pth",
    "motion_extractor.pth",
    "stitching_retargeting_module.pth",
    "warping_module.pth",
};

comptime {
    assert(source.len == 3 * plane);
    assert(reference.len == 3 * plane);
    assert(driving.len == 3 * plane);
    assert(outputs.len == 2 * (image_offset + image_count));
    assert(driven_offset == source_offset + motion.point_values);
    assert(motion.kinematics_count == 2 * motion.point_values);
}

pub const Precision = enum {
    half,
    single,
};

pub const options: Matting.Options = .{
    .effects = true,
    .guided = false,
    .height = 72,
    .portrait_extent = extent,
    .ratio = 1,
    .width = 96,
};

pub const Models = struct {
    bytes: [model_names.len][]u8,

    pub fn read(models: *Models, allocator: Allocator) !void {
        assert(model_names.len == 5);
        assert(model_bytes_max > 0);

        const directory = std.Io.Dir.cwd();
        var count: u32 = 0;

        errdefer for (models.bytes[0..count]) |bytes| allocator.free(bytes);

        for (&models.bytes, model_names) |*bytes, name| {
            var buffer: [96]u8 = undefined;
            const path = try std.mem.print(&buffer, "models/liveportrait/{s}", .{name});
            const limit: std.Io.Limit = .limited(model_bytes_max);

            bytes.* = directory.readFileAlloc(testing.io, path, allocator, limit) catch |err| {
                const message = "the portrait tests read {s}; run `just models` to download it";

                std.log.err(message, .{path});

                return err;
            };

            count += 1;
        }
    }

    pub fn free(models: *Models, allocator: Allocator) void {
        assert(models.bytes.len == model_names.len);
        assert(models.bytes[0].len > 0);

        for (models.bytes) |bytes| allocator.free(bytes);
    }

    pub fn portrait(models: *const Models) Portrait.Models {
        assert(models.bytes[0].len > 0);
        assert(models.bytes[4].len > 0);

        return .{
            .appearance = models.bytes[0],
            .generator = models.bytes[1],
            .motion = models.bytes[2],
            .stitching = models.bytes[3],
            .warping = models.bytes[4],
        };
    }
};

pub const Report = struct {
    driven: f32,
    heads: [3]f32,
    image: f32,
    image_mean: f32,
    rendered: ?f32,
    source: f32,
};

pub const Variant = struct {
    precision: Precision,
    segmenter: ?[]const u8,
};

pub fn check(
    comptime Executor: type,
    executor_options: Executor.Options,
    variant: *const Variant,
) !Report {
    assert(executor_options.parts >= 1);
    assert(tolerance < tolerance_half);

    if (variant.segmenter) |bytes| assert(bytes.len > 0);

    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    var models: Models = undefined;

    try models.read(allocator);
    defer models.free(allocator);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    var with_portrait = options;

    with_portrait.portrait = models.portrait();
    with_portrait.segmenter = variant.segmenter;

    try matting.init(allocator, model, &with_portrait);
    defer matting.deinit(allocator);

    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), executor_options);
    defer executor.deinit(allocator);

    return run(Executor, executor, matting, variant.precision);
}

fn run(
    comptime Executor: type,
    executor: *Executor,
    matting: *const Matting,
    precision: Precision,
) !Report {
    assert(matting.portrait != null);
    assert(matting.portrait_spans != null);

    const portrait = &matting.portrait.?;
    const spans = matting.portrait_spans.?;
    const operations = &matting.operations.operations;
    const allocator = testing.allocator;
    const values = try allocator.alloc(f32, image_count);
    defer allocator.free(values);

    var report: Report = undefined;

    try image_write(Executor, executor, portrait.regions.image, source, values);
    try executor.run(operations[spans.source.first..][0..spans.source.count]);

    report.heads[0] = try heads_error(Executor, executor, portrait, 0);

    report.source = try kinematics_error(Executor, executor, portrait, .{
        .count = motion.point_values,
        .first = 0,
        .offset = source_offset,
    });

    try flags_write(Executor, executor, portrait.regions.state, 1);
    try image_write(Executor, executor, portrait.regions.image, reference, values);
    try executor.run(operations[spans.frame.first..][0..spans.frame.count]);

    report.heads[1] = try heads_error(Executor, executor, portrait, 1);

    try flags_write(Executor, executor, portrait.regions.state, 0);
    try image_write(Executor, executor, portrait.regions.image, driving, values);
    try executor.run(operations[spans.frame.first..][0..spans.frame.count]);

    report.heads[2] = try heads_error(Executor, executor, portrait, 2);

    report.driven = try kinematics_error(Executor, executor, portrait, .{
        .count = motion.point_values,
        .first = motion.point_values,
        .offset = driven_offset,
    });

    try executor.read(portrait.output(), values);

    report.image = compared(values, image_offset);
    report.image_mean = error_mean(values, image_offset);

    report.rendered = switch (precision) {
        .half => try rendered_error(Executor, executor, matting, values),
        .single => null,
    };

    return report;
}

fn rendered_error(
    comptime Executor: type,
    executor: *Executor,
    matting: *const Matting,
    values: []f32,
) !f32 {
    assert(values.len == image_count);
    assert(matting.portrait_spans != null);

    const spans = matting.portrait_spans.?;
    const frame = matting.operations.operations[spans.frame.first..][0..spans.frame.count];
    var split: usize = 0;

    for (frame, 0..) |*operation, index| {
        if (operation.* == .keypoints) split = index + 1;
    }

    assert(split > 0);
    assert(split < frame.len);

    var kinematics: [motion.kinematics_count]f32 = undefined;

    for (&kinematics, 0..) |*value, index| {
        value.* = expected_at(source_offset + @as(u32, @intCast(index)));
    }

    const portrait = &matting.portrait.?;

    try executor.run(frame[0..split]);
    try executor.write(portrait.regions.kinematics, &kinematics);
    try executor.run(frame[split..]);
    try executor.read(portrait.output(), values);

    return compared(values, image_offset);
}

fn image_write(
    comptime Executor: type,
    executor: *Executor,
    region: engine.program.Region,
    bytes: []const u8,
    values: []f32,
) !void {
    assert(bytes.len == 3 * plane);
    assert(region.size() == bytes.len);
    assert(values.len >= bytes.len);

    for (values[0..bytes.len], bytes) |*value, byte| value.* = @as(f32, @floatFromInt(byte)) / 255;

    try executor.write(region, values[0..bytes.len]);
}

fn flags_write(
    comptime Executor: type,
    executor: *Executor,
    region: engine.program.Region,
    capture: f32,
) !void {
    assert(region.size() == motion.state.count);
    assert(capture == 0 or capture == 1);

    var state: [motion.state.count]f32 = undefined;

    try executor.read(region, &state);

    state[motion.state.capture] = capture;
    state[motion.state.hold] = 0;

    try executor.write(region, &state);
}

fn heads_error(
    comptime Executor: type,
    executor: *Executor,
    portrait: *const Portrait,
    index: u32,
) !f32 {
    assert(index < 3);
    assert(portrait.heads().size() == motion.heads.count);

    var heads: [motion.heads.count]f32 = undefined;

    try executor.read(portrait.heads(), &heads);

    const result = compared(&heads, heads_offset + index * motion.heads.count);

    assert(result >= 0);

    return result;
}

const Slice = struct {
    count: u32,
    first: u32,
    offset: u32,
};

fn kinematics_error(
    comptime Executor: type,
    executor: *Executor,
    portrait: *const Portrait,
    slice: Slice,
) !f32 {
    assert(slice.first + slice.count <= motion.kinematics_count);
    assert(slice.count > 0);

    var kinematics: [motion.kinematics_count]f32 = undefined;

    try executor.read(portrait.regions.kinematics, &kinematics);

    return compared(kinematics[slice.first..][0..slice.count], slice.offset);
}

fn compared(actual: []const f32, offset: u32) f32 {
    assert(actual.len > 0);
    assert(offset + actual.len <= image_offset + image_count);

    var range: f32 = 0;

    for (0..actual.len) |index| {
        range = @max(range, @abs(expected_at(offset + @as(u32, @intCast(index)))));
    }

    var worst: f32 = 0;

    for (actual, 0..) |value, index| {
        const want = expected_at(offset + @as(u32, @intCast(index)));
        const allowed = 0.5 * ulp_half(want);

        worst = @max(worst, (@abs(value - want) - allowed) / @max(range, 1e-6));
    }

    assert(std.math.isFinite(worst));

    return worst;
}

fn error_mean(actual: []const f32, offset: u32) f32 {
    assert(actual.len > 0);
    assert(offset + actual.len <= image_offset + image_count);

    var total: f64 = 0;

    for (actual, 0..) |value, index| {
        total += @abs(value - expected_at(offset + @as(u32, @intCast(index))));
    }

    const result: f32 = @floatCast(total / @as(f64, @floatFromInt(actual.len)));

    assert(result >= 0);

    return result;
}

fn expected_at(index: u32) f32 {
    assert(index < image_offset + image_count);
    assert(outputs.len == 2 * (image_offset + image_count));

    const bits = std.mem.readInt(u16, outputs[index * 2 ..][0..2], .little);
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

pub fn expect_within(report: *const Report, precision: Precision) !void {
    assert(report.heads.len == 3);
    assert(tolerance_half_mean < tolerance_half);

    const bound = switch (precision) {
        .half => tolerance_half,
        .single => tolerance,
    };

    for (report.heads) |value| try testing.expect(value <= bound);

    try testing.expect(report.source <= bound);
    try testing.expect(report.driven <= bound);

    switch (precision) {
        .half => {
            try testing.expect(report.rendered.? <= tolerance_half);
            try testing.expect(report.image_mean <= tolerance_half_mean);
        },
        .single => try testing.expect(report.image <= tolerance),
    }
}
