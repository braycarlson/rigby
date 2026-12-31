const std = @import("std");

const engine = @import("../engine.zig");
const Subject = @import("../subject.zig");

const Allocator = std.mem.Allocator;
const Matting = engine.Matting;
const Region = engine.program.Region;
const program = engine.program;
const assert = std.debug.assert;
const testing = std.testing;

pub const Case = struct {
    frames: u32,
    height: u32,
    portrait: []const u8,
    ratio: f32,
    reference: []const u8,
    states: bool,
    width: u32,
};

pub const recurrent: Case = .{
    .frames = 2,
    .height = 48,
    .portrait = @embedFile("../engine/fixtures/portrait_64x48.rgb"),
    .ratio = 1,
    .reference = @embedFile("../engine/fixtures/rvm_recurrent.f16"),
    .states = true,
    .width = 64,
};

pub const refined: Case = .{
    .frames = 1,
    .height = 72,
    .portrait = @embedFile("../engine/fixtures/portrait_96x72.rgb"),
    .ratio = 0.375,
    .reference = @embedFile("../engine/fixtures/rvm_refined.f16"),
    .states = false,
    .width = 96,
};

pub const model_bytes_max: u32 = 32 << 20;
pub const model_path = "models/rvm_mobilenetv3_fp32.onnx";
pub const levels_max: u8 = 2;
pub const tolerance: f32 = 3e-4;
pub const tolerance_half: f32 = 3e-2;

pub fn model_read(allocator: Allocator) ![]u8 {
    assert(model_bytes_max > 0);
    assert(model_path.len > 0);

    const directory = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(model_bytes_max);

    const model = directory.readFileAlloc(testing.io, model_path, allocator, limit) catch |err| {
        std.log.err("the parity tests read {s}; run `just models` to download it", .{model_path});

        return err;
    };

    assert(model.len > 0);

    return model;
}

pub fn check(comptime Executor: type, case: *const Case, parts: u32) !void {
    assert(parts >= 1);
    assert(parts <= engine.Workers.parts_max);

    try check_with(Executor, case, .{ .io = testing.io, .parts = parts }, tolerance);
}

pub fn check_with(
    comptime Executor: type,
    case: *const Case,
    options: Executor.Options,
    bound: f32,
) !void {
    assert(bound > 0);
    assert(options.parts >= 1);

    assert(case.frames >= 1);
    assert(case.portrait.len == 3 * case.height * case.width);

    const allocator = testing.allocator;
    const model = try model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(
        allocator,
        model,
        &.{
            .effects = false,
            .guided = false,
            .height = case.height,
            .ratio = case.ratio,
            .width = case.width,
        },
    );

    defer matting.deinit(allocator);

    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), options);
    defer executor.deinit(allocator);

    try source_write(executor, matting.regions.source, case.portrait);

    for (0..case.frames) |_| {
        try executor.run(matting.operations.slice());
    }

    var reference: Reference = .{ .bound = bound, .bytes = case.reference, .offset = 0 };
    const regions = matting.regions;

    try reference.expect(executor, regions.foreground);
    try reference.expect(executor, regions.alpha);

    if (case.states) {
        for (regions.states) |region| {
            try reference.expect(executor, region);
        }
    }

    try testing.expectEqual(reference.bytes.len, reference.offset);
}

fn source_write(executor: anytype, region: Region, portrait: []const u8) !void {
    comptime assert(@typeInfo(@TypeOf(executor)) == .pointer);

    assert(portrait.len == region.size());
    assert(region.channels == 3);

    const values = try testing.allocator.alloc(f32, region.size());
    defer testing.allocator.free(values);

    for (values, portrait) |*value, byte| {
        const level: f32 = @floatFromInt(byte);

        value.* = level / 255;
    }

    try executor.write(region, values);
}

const Reference = struct {
    bound: f32,
    bytes: []const u8,
    offset: u32,

    fn expect(reference: *Reference, executor: anytype, region: Region) !void {
        comptime assert(@typeInfo(@TypeOf(executor)) == .pointer);

        assert(region.size() > 0);
        assert(reference.offset + region.size() * 2 <= reference.bytes.len);

        const values = try testing.allocator.alloc(f32, region.size());
        defer testing.allocator.free(values);

        try executor.read(region, values);

        var difference_max: f32 = 0;

        for (values, 0..) |value, index| {
            const bytes = reference.bytes[reference.offset + index * 2 ..][0..2];
            const bits = std.mem.readInt(u16, bytes, .little);
            const expected: f32 = @floatCast(@as(f16, @bitCast(bits)));

            difference_max = @max(difference_max, @abs(value - expected));
        }

        reference.offset += region.size() * 2;

        if (difference_max >= reference.bound) {
            std.log.err(
                "region at {d}: largest difference {e}",
                .{ region.offset, difference_max },
            );
        }

        try testing.expect(difference_max < reference.bound);
    }
};

pub fn effects_agree(comptime First: type, comptime Second: type) !void {
    comptime assert(First != Second);

    try effects_agree_with(First, Second, .{ .io = testing.io, .parts = 1 }, levels_max);
}

pub fn effects_agree_with(
    comptime First: type,
    comptime Second: type,
    second: Second.Options,
    levels: u8,
) !void {
    comptime assert(First != Second);

    assert(levels > 0);
    assert(second.parts >= 1);

    const allocator = testing.allocator;
    const model = try model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &effects_options);
    defer matting.deinit(allocator);

    matting.settings_apply(&effects_settings_of(.blur));

    const frames = matting.regions.frames.?;
    const size = frames.output.size() * @sizeOf(f32);
    const buffers = try allocator.alloc(u8, 3 * size);
    defer allocator.free(buffers);

    portrait_yuyv(buffers[0..size], refined.portrait);

    const first: First.Options = .{ .io = testing.io, .parts = 1 };

    try effects_run(First, matting, buffers[0..size], buffers[size..][0..size], first);
    try effects_run(Second, matting, buffers[0..size], buffers[2 * size ..][0..size], second);

    var difference_max: u8 = 0;

    for (buffers[size..][0..size], buffers[2 * size ..][0..size]) |left, right| {
        difference_max = @max(difference_max, @max(left, right) - @min(left, right));
    }

    if (difference_max > levels) std.log.err("largest byte difference {d}", .{difference_max});

    try testing.expect(difference_max <= levels);
}

pub const Lift = struct {
    darkening: f32,
    gain: f32,
};

pub fn effects_agree_gain(comptime First: type, comptime Second: type, lift: Lift) !void {
    comptime assert(First != Second);

    assert(lift.darkening >= 1);
    assert(lift.gain > 1);

    const allocator = testing.allocator;
    const model = try model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &effects_options);
    defer matting.deinit(allocator);

    matting.settings_apply(&effects_settings_of(.blur));

    const frames = matting.regions.frames.?;
    const size = frames.output.size() * @sizeOf(f32);
    const buffers = try allocator.alloc(u8, 3 * size);
    defer allocator.free(buffers);

    portrait_yuyv(buffers[0..size], refined.portrait);

    for (buffers[0..size], 0..) |*byte, index| {
        const level: f32 = @floatFromInt(byte.*);
        const middle: f32 = if (index % 2 == 0) 16 else 128;

        byte.* = @intFromFloat(@round(middle + (level - middle) / lift.darkening));
    }

    const options: Run = .{ .gain = lift.gain, .parts = 1 };

    try effects_run_with(First, matting, buffers[0..size], buffers[size..][0..size], options);
    try effects_run_with(Second, matting, buffers[0..size], buffers[2 * size ..][0..size], options);

    var difference_max: u8 = 0;

    for (buffers[size..][0..size], buffers[2 * size ..][0..size]) |left, right| {
        difference_max = @max(difference_max, @max(left, right) - @min(left, right));
    }

    try testing.expect(difference_max <= levels_max);
}

const Run = struct {
    gain: f32,
    parts: u32,
};

pub const opaque_gains = [_]f32{ 1, 3 };

pub fn effects_keep_opaque(comptime Executor: type, options: Executor.Options) !void {
    assert(options.parts >= 1);
    assert(opaque_gains.len > 0);

    const allocator = testing.allocator;
    const model = try model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &effects_options);
    defer matting.deinit(allocator);

    var settings = effects_settings_of(.color);

    settings.mirror = false;
    matting.settings_apply(&settings);

    const frames = matting.regions.frames.?;
    const size = frames.output.size() * @sizeOf(f32);
    const bytes = try allocator.alloc(u8, 2 * size);
    defer allocator.free(bytes);

    const ones = try allocator.alloc(f32, matting.regions.alpha.plane_size());
    defer allocator.free(ones);

    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), options);
    defer executor.deinit(allocator);

    @memset(ones, 1);
    portrait_pack(bytes[0..size], refined.portrait);

    const operations = matting.operations.slice();
    const composite = operations[(matting.stages orelse unreachable).composite..][0..1];

    assert(composite[0] == .composite);

    for (opaque_gains) |gain| {
        try executor.exposure_set(gain);
        try executor.write_bytes(frames.input, bytes[0..size]);
        try executor.run(operations);
        try executor.write(matting.regions.alpha, ones);
        try executor.run(composite);
        try executor.read_bytes(frames.output, bytes[size..]);

        var difference_max: u8 = 0;

        for (bytes[0..size], bytes[size..]) |expected, actual| {
            difference_max = @max(difference_max, @max(expected, actual) - @min(expected, actual));
        }

        if (difference_max > 1) {
            std.log.err("largest byte difference {d} at gain {d}", .{ difference_max, gain });
        }

        try testing.expect(difference_max <= 1);
    }
}

pub fn effects_none_keeps_frame(comptime Executor: type, options: Executor.Options) !void {
    assert(options.parts >= 1);
    assert(opaque_gains.len > 0);

    const allocator = testing.allocator;
    const model = try model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &effects_options);
    defer matting.deinit(allocator);

    const frames = matting.regions.frames.?;
    const size = frames.output.size() * @sizeOf(f32);
    const bytes = try allocator.alloc(u8, 2 * size);
    defer allocator.free(bytes);

    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), options);
    defer executor.deinit(allocator);

    portrait_pack(bytes[0..size], refined.portrait);

    var settings = effects_settings_of(.blur);

    settings.mirror = false;
    matting.settings_apply(&settings);

    try executor.write_bytes(frames.input, bytes[0..size]);
    try executor.run(matting.program_active());
    try executor.read_bytes(frames.output, bytes[size..]);

    const comparison: Comparison = .{ .actual = bytes[size..], .expected = bytes[0..size] };

    try testing.expect(difference_peak(&comparison) > 1);

    const blurred_count = matting.active.count;

    settings.background = .none;
    matting.settings_apply(&settings);

    try testing.expect(matting.active.count < blurred_count);

    for (opaque_gains) |gain| {
        try executor.exposure_set(gain);
        try executor.write_bytes(frames.input, bytes[0..size]);
        try executor.run(matting.program_active());
        try executor.read_bytes(frames.output, bytes[size..]);
        try testing.expect(difference_peak(&comparison) <= 1);
    }
}

pub fn effects_active_matches_whole(comptime Executor: type, options: Executor.Options) !void {
    assert(options.parts >= 1);
    assert(@hasDecl(Executor, "run"));

    const allocator = testing.allocator;
    const model = try model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &effects_options);
    defer matting.deinit(allocator);

    const frames = matting.regions.frames.?;
    const size = frames.output.size() * @sizeOf(f32);
    const buffers = try allocator.alloc(u8, 3 * size);
    defer allocator.free(buffers);

    const input = buffers[0..size];
    const whole = buffers[size..][0..size];
    const active = buffers[2 * size ..][0..size];

    portrait_pack(input, refined.portrait);

    for ([_]program.Background{ .blur, .color, .none }) |background| {
        matting.settings_apply(&effects_settings_of(background));

        try testing.expect(matting.active.count <= matting.operations.count);
        try effects_run(Executor, matting, input, whole, options);
        try effects_active_run(Executor, matting, input, active, options);
        try testing.expectEqualSlices(u8, whole, active);
    }
}

fn effects_active_run(
    comptime Executor: type,
    matting: *const Matting,
    input: []const u8,
    output: []u8,
    options: Executor.Options,
) !void {
    assert(input.len == output.len);
    assert(matting.regions.frames != null);
    assert(options.parts >= 1);

    const allocator = testing.allocator;
    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), options);
    defer executor.deinit(allocator);

    const frames = matting.regions.frames.?;

    try executor.write_bytes(frames.input, input);
    try executor.run(matting.program_active());
    try executor.read_bytes(frames.output, output);
}

pub const Comparison = struct {
    actual: []const u8,
    expected: []const u8,
};

pub fn difference_peak(comparison: *const Comparison) u8 {
    assert(comparison.actual.len == comparison.expected.len);
    assert(comparison.expected.len > 0);

    var result: u8 = 0;

    for (comparison.expected, comparison.actual) |left, right| {
        result = @max(result, @max(left, right) - @min(left, right));
    }

    assert((result == 0) == std.mem.eql(u8, comparison.expected, comparison.actual));

    return result;
}

fn effects_run_with(
    comptime Executor: type,
    matting: *const Matting,
    input: []const u8,
    output: []u8,
    run: Run,
) !void {
    assert(input.len == output.len);
    assert(run.gain >= 1);

    const allocator = testing.allocator;
    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), .{ .io = testing.io, .parts = run.parts });
    defer executor.deinit(allocator);

    const frames = matting.regions.frames.?;

    try executor.exposure_set(run.gain);
    try executor.write_bytes(frames.input, input);
    try executor.run(matting.operations.slice());
    try executor.read_bytes(frames.output, output);
}

pub fn network_parts_agree(comptime Executor: type, parts: u32) !void {
    assert(parts > 1);
    assert(parts <= engine.Workers.parts_max);

    const allocator = testing.allocator;
    const model = try model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    const case = &recurrent;

    try matting.init(
        allocator,
        model,
        &.{
            .effects = false,
            .guided = false,
            .height = case.height,
            .ratio = case.ratio,
            .width = case.width,
        },
    );

    defer matting.deinit(allocator);

    const size = outputs_size(matting);
    const values = try allocator.alloc(f32, 2 * size);
    defer allocator.free(values);

    try network_outputs(Executor, matting, &.{ .parts = 1, .values = values[0..size] });
    try network_outputs(Executor, matting, &.{ .parts = parts, .values = values[size..] });

    const single = std.mem.sliceAsBytes(values[0..size]);
    const several = std.mem.sliceAsBytes(values[size..]);

    try testing.expectEqualSlices(u8, single, several);
}

fn outputs_size(matting: *const Matting) u32 {
    assert(matting.regions.states.len > 0);
    assert(matting.regions.alpha.size() > 0);

    var size = matting.regions.foreground.size() + matting.regions.alpha.size();

    for (matting.regions.states) |region| {
        size += region.size();
    }

    assert(size > matting.regions.alpha.size());

    return size;
}

const Outputs = struct {
    parts: u32,
    values: []f32,
};

fn network_outputs(
    comptime Executor: type,
    matting: *const Matting,
    outputs: *const Outputs,
) !void {
    assert(outputs.parts >= 1);
    assert(outputs.values.len == outputs_size(matting));

    const allocator = testing.allocator;
    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    const options: Executor.Options = .{ .io = testing.io, .parts = outputs.parts };

    try executor.init(allocator, matting.executable(), options);
    defer executor.deinit(allocator);

    try source_write(executor, matting.regions.source, recurrent.portrait);

    for (0..recurrent.frames) |_| {
        try executor.run(matting.operations.slice());
    }

    const regions = matting.regions;
    var offset: u32 = 0;

    for ([_]Region{ regions.foreground, regions.alpha } ++ regions.states) |region| {
        try executor.read(region, outputs.values[offset..][0..region.size()]);
        offset += region.size();
    }

    assert(offset == outputs.values.len);
}

pub fn effects_parts_agree(comptime Executor: type, parts: u32) !void {
    assert(parts > 1);
    assert(@hasDecl(Executor, "run"));

    const allocator = testing.allocator;
    const model = try model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &effects_options);
    defer matting.deinit(allocator);

    const frames = matting.regions.frames.?;
    const size = frames.output.size() * @sizeOf(f32);
    const buffers = try allocator.alloc(u8, 3 * size);
    defer allocator.free(buffers);

    portrait_yuyv(buffers[0..size], refined.portrait);

    for ([_]program.Background{ .blur, .color }) |kind| {
        matting.settings_apply(&effects_settings_of(kind));

        const single: Executor.Options = .{ .io = testing.io, .parts = 1 };
        const split: Executor.Options = .{ .io = testing.io, .parts = parts };

        try effects_run(Executor, matting, buffers[0..size], buffers[size..][0..size], single);
        try effects_run(Executor, matting, buffers[0..size], buffers[2 * size ..][0..size], split);
        try testing.expectEqualSlices(u8, buffers[size..][0..size], buffers[2 * size ..][0..size]);
    }
}

pub fn effects_settings_follow(options: engine.Device.Options) !void {
    assert(options.parts >= 1);
    assert(@hasDecl(engine.Device, "states_reset"));

    const Executor = engine.Device;
    const allocator = testing.allocator;
    const model = try model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &effects_options);
    defer matting.deinit(allocator);

    const frames = matting.regions.frames.?;
    const size = frames.output.size() * @sizeOf(f32);
    const buffers = try allocator.alloc(u8, 4 * size);
    defer allocator.free(buffers);

    const input = buffers[0..size];

    portrait_yuyv(input, refined.portrait);
    matting.settings_apply(&effects_settings_of(.blur));

    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), options);
    defer executor.deinit(allocator);

    const blurred = buffers[size..][0..size];

    try executor.write_bytes(frames.input, input);
    try executor.run(matting.operations.slice());
    try executor.read_bytes(frames.output, blurred);

    matting.settings_apply(&effects_settings_of(.color));

    const changed = buffers[2 * size ..][0..size];
    const fresh = buffers[3 * size ..][0..size];

    try executor.states_reset(matting);
    try executor.run(matting.operations.slice());
    try executor.read_bytes(frames.output, changed);
    try effects_run(Executor, matting, input, fresh, options);

    try testing.expect(!std.mem.eql(u8, blurred, changed));
    try testing.expectEqualSlices(u8, fresh, changed);
}

pub const subject_options: Matting.Options = .{
    .effects = true,
    .guided = true,
    .height = refined.height,
    .ratio = 1,
    .width = 2 * refined.width,
};

pub const subject_settings: Matting.Settings = .{
    .alpha_high = 0.95,
    .alpha_low = 0.05,
    .background = .color,
    .blur_radius = 4,
    .clothes = null,
    .color = .{ 0.1, 0.1, 0.1 },
    .depth = false,
    .hair = null,
    .mirror = false,
    .portrait = false,
    .portrait_matrix = .{ 1, 0, 0, 0, 1, 0 },
};

pub fn subject_removes(comptime Executor: type, options: Executor.Options) !void {
    assert(options.parts >= 1);
    assert(subject_options.width == 2 * refined.width);

    const allocator = testing.allocator;
    const model = try model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &subject_options);
    defer matting.deinit(allocator);

    matting.settings_apply(&subject_settings);

    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), options);
    defer executor.deinit(allocator);

    const size = matting.regions.frames.?.output.size() * @sizeOf(f32);
    const buffers = try allocator.alloc(u8, 6 * size);
    defer allocator.free(buffers);

    const frames: SubjectFrames = .{
        .again = buffers[3 * size ..][0..size],
        .background = buffers[4 * size ..][0..size],
        .full = buffers[size..][0..size],
        .hidden = buffers[5 * size ..][0..size],
        .input = buffers[0..size],
        .masked = buffers[2 * size ..][0..size],
    };

    const extent = Matting.thumbnail_of(&subject_options);
    const count = extent.height * extent.width;
    const values = try allocator.alloc(f32, 2 * count);
    defer allocator.free(values);

    const cells: SubjectCells = .{
        .extent = extent,
        .mask = values[0..count],
        .thumbnail = values[count..],
    };

    try pair_yuyv(frames.input);
    try subject_frames_run(executor, matting, &frames, &cells);
    try subject_expect(&frames, &cells);
}

const SubjectFrames = struct {
    again: []u8,
    background: []u8,
    full: []u8,
    hidden: []u8,
    input: []u8,
    masked: []u8,
};

const SubjectCells = struct {
    extent: Matting.Extent,
    mask: []f32,
    thumbnail: []f32,
};

const Reach = enum {
    boundary,
    kept,
    removed,
};

const Tally = struct {
    shown: u32,
    total: u32,
};

const face_pixels: Subject.Span = .{ .high = .{ 147, 29 }, .low = .{ 130, 10 } };
const subject_frame_count: u32 = 3;
const subject_reach_cells: i64 = 6;

fn subject_frames_run(
    executor: anytype,
    matting: *const Matting,
    frames: *const SubjectFrames,
    cells: *const SubjectCells,
) !void {
    comptime assert(@typeInfo(@TypeOf(executor)) == .pointer);

    assert(frames.input.len == frames.full.len);
    assert(cells.mask.len == cells.thumbnail.len);

    const regions = matting.regions.frames.?;
    const operations = matting.operations.slice();

    try executor.write_bytes(regions.input, frames.input);
    try frames_run(executor, operations);
    try executor.read_bytes(regions.output, frames.full);
    try executor.read(regions.thumbnail, cells.thumbnail);

    const subject = try testing.allocator.create(Subject);
    defer testing.allocator.destroy(subject);

    subject.reset();

    subject.update(&.{
        .buffers = .{ .mask = cells.mask, .thumbnail = cells.thumbnail },
        .extent = cells.extent,
        .face = face_cells_of(cells.extent),
    });

    try executor_reset(executor, matting);
    try executor.write(regions.subject, cells.mask);
    try frames_run(executor, operations);
    try executor.read_bytes(regions.output, frames.masked);

    try executor_reset(executor, matting);
    try frames_run(executor, operations);
    try executor.read_bytes(regions.output, frames.again);

    const zeros = try testing.allocator.alloc(f32, matting.regions.alpha.plane_size());
    defer testing.allocator.free(zeros);

    const composite = operations[(matting.stages orelse unreachable).composite..][0..1];

    @memset(zeros, 0);

    try executor.write(matting.regions.alpha, zeros);
    try executor.run(composite);
    try executor.read_bytes(regions.output, frames.background);

    try executor_reset(executor, matting);
    try executor.write(regions.subject, zeros[0..cells.mask.len]);
    try frames_run(executor, operations);
    try executor.read_bytes(regions.output, frames.hidden);
}

fn frames_run(executor: anytype, operations: []const program.Operation) !void {
    comptime assert(@typeInfo(@TypeOf(executor)) == .pointer);

    assert(operations.len > 0);
    assert(subject_frame_count > 1);

    for (0..subject_frame_count) |_| {
        try executor.run(operations);
    }
}

fn subject_expect(frames: *const SubjectFrames, cells: *const SubjectCells) !void {
    assert(frames.masked.len == frames.full.len);
    assert(cells.mask.len == cells.extent.height * cells.extent.width);

    try testing.expectEqualSlices(u8, frames.full, frames.again);
    try testing.expectEqualSlices(u8, frames.background, frames.hidden);

    const width: f32 = @floatFromInt(subject_options.width);
    const columns: f32 = @floatFromInt(cells.extent.width);
    const scale: f32 = columns / width;
    var removed: Tally = .{ .shown = 0, .total = 0 };
    var kept: Tally = .{ .shown = 0, .total = 0 };

    for (0..@divExact(frames.full.len, 4)) |pair| {
        const group = frames.full[pair * 4 ..][0..4];
        const background = frames.background[pair * 4 ..][0..4];
        const masked = frames.masked[pair * 4 ..][0..4];
        const shown = !std.mem.eql(u8, group, background);
        const pixel = pair * 2 + 1;
        const column: f32 = @floatFromInt(pixel % subject_options.width);
        const row: f32 = @floatFromInt(@divFloor(pixel, subject_options.width));
        const cell = [2]i64{ @intFromFloat(column * scale), @intFromFloat(row * scale) };

        switch (reach_of(cells, cell)) {
            .boundary => {},
            .kept => {
                try testing.expectEqualSlices(u8, group, masked);
                kept.total += 1;
                kept.shown += @intFromBool(shown);
            },
            .removed => {
                try testing.expectEqualSlices(u8, background, masked);
                removed.total += 1;
                removed.shown += @intFromBool(shown);
            },
        }
    }

    try testing.expect(kept.shown > 0);
    try testing.expect(kept.shown * 4 >= kept.total);
    try testing.expect(removed.shown > 0);
    try testing.expect(removed.shown * 4 >= removed.total);
}

fn reach_of(cells: *const SubjectCells, center: [2]i64) Reach {
    assert(center[0] >= 0);
    assert(center[1] >= 0);

    const width: i64 = cells.extent.width;
    const height: i64 = cells.extent.height;
    var ones: u32 = 0;
    var zeros: u32 = 0;

    for (0..2 * subject_reach_cells + 1) |row_step| {
        const row = center[1] - subject_reach_cells + @as(i64, @intCast(row_step));

        if (row < 0) continue;
        if (row >= height) continue;

        for (0..2 * subject_reach_cells + 1) |column_step| {
            const column = center[0] - subject_reach_cells + @as(i64, @intCast(column_step));

            if (column < 0) continue;
            if (column >= width) continue;

            const value = cells.mask[@intCast(row * width + column)];

            assert(value == 0 or value == 1);

            ones += @intFromBool(value == 1);
            zeros += @intFromBool(value == 0);
        }
    }

    assert(ones + zeros > 0);

    if (zeros == 0) return .kept;
    if (ones == 0) return .removed;

    return .boundary;
}

fn face_cells_of(extent: Matting.Extent) ?Subject.Box {
    assert(extent.width > 0);
    assert(extent.width <= subject_options.width);

    const width: f32 = @floatFromInt(subject_options.width);
    const columns: f32 = @floatFromInt(extent.width);
    const scale: @Vector(2, f32) = @splat(columns / width);
    const high: @Vector(2, f32) = face_pixels.high;
    const low: @Vector(2, f32) = face_pixels.low;

    return Subject.Box.covering(.{ .high = high * scale, .low = low * scale }, extent);
}

fn executor_reset(executor: anytype, matting: *const Matting) !void {
    comptime assert(@typeInfo(@TypeOf(executor)) == .pointer);

    assert(matting.regions.states.len > 0);
    assert(matting.regions.frames != null);

    if (@TypeOf(executor) == *engine.Host) {
        executor.states_reset(matting);
    } else {
        try executor.states_reset(matting);
    }
}

pub fn pair_yuyv(bytes: []u8) !void {
    assert(bytes.len == 2 * subject_options.width * subject_options.height);
    assert(refined.portrait.len == 3 * refined.width * refined.height);

    const wide = try testing.allocator.alloc(u8, 2 * refined.portrait.len);
    defer testing.allocator.free(wide);

    for (0..3 * refined.height) |row| {
        const source = refined.portrait[row * refined.width ..][0..refined.width];
        const target = wide[row * 2 * refined.width ..][0 .. 2 * refined.width];

        @memcpy(target[0..refined.width], source);
        @memcpy(target[refined.width..], source);
    }

    portrait_pack(bytes, wide);
}

pub const effects_options: Matting.Options = .{
    .effects = true,
    .guided = true,
    .height = 72,
    .ratio = 0.375,
    .width = 96,
};

pub fn effects_settings_of(background: program.Background) Matting.Settings {
    assert(@typeInfo(program.Background).@"enum".field_names.len == 4);
    assert(background != .image);

    return .{
        .alpha_high = 0.95,
        .alpha_low = 0.05,
        .background = background,
        .blur_radius = 4,
        .clothes = null,
        .color = .{ 0.1, 0.1, 0.1 },
        .depth = false,
        .hair = null,
        .mirror = true,
        .portrait = false,
        .portrait_matrix = .{ 1, 0, 0, 0, 1, 0 },
    };
}

fn effects_run(
    comptime Executor: type,
    matting: *const Matting,
    input: []const u8,
    output: []u8,
    options: Executor.Options,
) !void {
    assert(input.len == output.len);
    assert(matting.regions.frames != null);
    assert(options.parts >= 1);

    const allocator = testing.allocator;
    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), options);
    defer executor.deinit(allocator);

    const frames = matting.regions.frames.?;

    try executor.write_bytes(frames.input, input);
    try executor.run(matting.operations.slice());
    try executor.read_bytes(frames.output, output);
}

pub fn portrait_pack(bytes: []u8, portrait: []const u8) void {
    assert(bytes.len * 3 == portrait.len * 2);
    assert(portrait.len % 3 == 0);

    const plane = @divExact(portrait.len, 3);

    for (0..@divExact(plane, 2)) |pair| {
        var color: [3]f32 = undefined;

        for (&color, 0..) |*channel, index| {
            const left: f32 = @floatFromInt(portrait[index * plane + pair * 2]);
            const right: f32 = @floatFromInt(portrait[index * plane + pair * 2 + 1]);
            const sum: f32 = left + right;

            channel.* = sum / 510;
        }

        bytes[pair * 4 ..][0..4].* = engine.cpu.pack(&.{ .left = color, .right = color });
    }
}

pub fn portrait_yuyv(bytes: []u8, portrait: []const u8) void {
    assert(bytes.len * 3 == portrait.len * 2);
    assert(portrait.len % 3 == 0);

    const plane = @divExact(portrait.len, 3);

    for (0..@divExact(plane, 2)) |pair| {
        const left = pair * 2;
        const right = left + 1;
        const luma_left = 16 + @divFloor(@as(u32, portrait[left]) * 219, 255);
        const luma_right = 16 + @divFloor(@as(u32, portrait[right]) * 219, 255);
        const blue = 16 + @divFloor(@as(u32, portrait[2 * plane + left]) * 224, 255);
        const red = 16 + @divFloor(@as(u32, portrait[left]) * 224, 255);

        bytes[pair * 4 ..][0..4].* = .{
            @intCast(luma_left),
            @intCast(blue),
            @intCast(luma_right),
            @intCast(red),
        };
    }
}
