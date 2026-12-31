const std = @import("std");

const Effects = @import("effects.zig");
const engine = @import("engine.zig");
const Exposure = @import("exposure.zig");

const Allocator = std.mem.Allocator;
const Composite = engine.program.Composite;
const Matting = engine.Matting;
const assert = std.debug.assert;
const log = std.log.scoped(.evaluation);

pub const Error = error{
    ArgumentsInvalid,
    FrameTruncated,
    FramesTooMany,
    InternalWidthUnreachable,
};

pub const Executor = enum {
    cpu,
    gpu,
};

pub const Options = struct {
    executor: Executor,
    height: u32,
    input: []const u8,
    internal_width: u32,
    output: []const u8,
    width: u32,
};

const Backend = union(enum) {
    device: *engine.Device,
    host: *engine.Host,
};

const Buffers = struct {
    alpha_bytes: []u8,
    alphas: []f32,
    frame_input: []u8,
    frame_output: []u8,
};

const Session = struct {
    buffers: *const Buffers,
    composite: *const Composite,
    io: std.Io,
    matting: *const Matting,
};

const Streams = struct {
    input: std.Io.File,
    output: std.Io.File,
};

const Summary = struct {
    frames: u32,
    nanoseconds_maximum: u64,
    nanoseconds_total: u64,
};

const arguments_count: u32 = 7;
const extent_max: u32 = 4096;
const frames_max: u32 = 1 << 20;
const model_path = "models/rvm_mobilenetv3_fp32.onnx";
const reader_bytes: u32 = 1 << 16;
const usage = "usage: evaluation <input> <output> <cpu|gpu> <internal width> <width> <height>\n";

comptime {
    assert(arguments_count == @typeInfo(Options).@"struct".field_names.len + 1);
    assert(Effects.parts_max >= 1);
    assert(Effects.parts_max <= engine.Workers.parts_max);
    assert(extent_max % 2 == 0);
    assert(frames_max > 0);
    assert(model_path.len > 0);
    assert(reader_bytes > 0);
}

pub fn main(init: std.process.Init) !void {
    assert(init.minimal.args.vector.len > 0);

    const arguments = try init.minimal.args.toSlice(init.arena.allocator());

    assert(arguments.len == init.minimal.args.vector.len);

    const options = options_parse(arguments) catch |err| {
        std.debug.print("{s}", .{usage});

        return err;
    };

    var evaluation: Evaluation = undefined;

    try evaluation.init(init.gpa, init.io, &options);
    defer evaluation.deinit(init.gpa);

    summary_log(&try evaluation.run());
}

const Evaluation = struct {
    backend: Backend,
    buffers: Buffers,
    matting: *Matting,
    session: Session,
    streams: Streams,

    fn init(
        evaluation: *Evaluation,
        allocator: Allocator,
        io: std.Io,
        options: *const Options,
    ) !void {
        assert(options.internal_width <= options.width);
        assert(options.width % 2 == 0);

        evaluation.matting = try matting_create(allocator, io, options);
        errdefer matting_destroy(evaluation.matting, allocator);

        const matting = evaluation.matting;
        const internal_width = matting.extent(0).width;
        if (internal_width != options.internal_width) return error.InternalWidthUnreachable;

        const settings = Effects.settings_engine(&Effects.settings_default, internal_width, &null);

        matting.settings_apply(&settings);

        evaluation.backend = try backend_create(allocator, io, matting, options.executor);
        errdefer backend_destroy(evaluation.backend, allocator);

        try buffers_allocate(&evaluation.buffers, allocator, matting);
        errdefer buffers_free(&evaluation.buffers, allocator);

        evaluation.streams = try streams_open(io, options);

        evaluation.session = .{
            .buffers = &evaluation.buffers,
            .composite = composite_of(matting),
            .io = io,
            .matting = matting,
        };
    }

    fn deinit(evaluation: *Evaluation, allocator: Allocator) void {
        assert(evaluation.session.matting == evaluation.matting);
        assert(evaluation.buffers.frame_input.len > 0);

        evaluation.streams.output.close(evaluation.session.io);
        evaluation.streams.input.close(evaluation.session.io);
        buffers_free(&evaluation.buffers, allocator);
        backend_destroy(evaluation.backend, allocator);
        matting_destroy(evaluation.matting, allocator);
    }

    fn run(evaluation: *const Evaluation) !Summary {
        assert(evaluation.session.buffers == &evaluation.buffers);
        assert(evaluation.session.matting == evaluation.matting);

        const session = &evaluation.session;

        const result = switch (evaluation.backend) {
            .device => |device| try frames_evaluate(device, session, evaluation.streams),
            .host => |host| try frames_evaluate(host, session, evaluation.streams),
        };

        assert(result.frames <= frames_max);

        return result;
    }
};

pub fn options_parse(arguments: []const [:0]const u8) Error!Options {
    assert(arguments.len <= std.math.maxInt(u32));

    if (arguments.len != arguments_count) return error.ArgumentsInvalid;

    const executor = std.meta.stringToEnum(Executor, arguments[3]) orelse {
        return error.ArgumentsInvalid;
    };

    const result: Options = .{
        .executor = executor,
        .height = try extent_parse(arguments[6]),
        .input = arguments[1],
        .internal_width = try extent_parse(arguments[4]),
        .output = arguments[2],
        .width = try extent_parse(arguments[5]),
    };

    if (result.width % 2 != 0) return error.ArgumentsInvalid;
    if (result.internal_width > result.width) return error.ArgumentsInvalid;

    assert(result.height > 0);
    assert(result.internal_width > 0);

    return result;
}

fn extent_parse(text: []const u8) Error!u32 {
    assert(text.len <= std.math.maxInt(u32));

    const result = std.fmt.parseUnsigned(u32, text, 10) catch return error.ArgumentsInvalid;
    if (result == 0) return error.ArgumentsInvalid;
    if (result > extent_max) return error.ArgumentsInvalid;

    assert(result <= extent_max);

    return result;
}

fn matting_create(allocator: Allocator, io: std.Io, options: *const Options) !*Matting {
    assert(options.width > 0);
    assert(options.height > 0);

    const directory = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(Effects.model_bytes_max);
    const model = try directory.readFileAlloc(io, model_path, allocator, limit);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    errdefer allocator.destroy(matting);

    try matting.init(allocator, model, &.{
        .effects = true,
        .guided = options.executor == .gpu,
        .height = options.height,
        .ratio = ratio_of(options),
        .width = options.width,
    });

    assert(matting.regions.frames != null);

    return matting;
}

fn matting_destroy(matting: *Matting, allocator: Allocator) void {
    assert(matting.regions.frames != null);
    assert(matting.operations.count > 0);

    matting.deinit(allocator);
    allocator.destroy(matting);
}

fn ratio_of(options: *const Options) f32 {
    assert(options.internal_width > 0);
    assert(options.internal_width <= options.width);

    const internal: f32 = @floatFromInt(options.internal_width);
    const full: f32 = @floatFromInt(options.width);
    const result = internal / full;

    assert(result > 0);
    assert(result <= 1);

    return result;
}

fn backend_create(
    allocator: Allocator,
    io: std.Io,
    matting: *const Matting,
    executor: Executor,
) !Backend {
    assert(matting.regions.frames != null);
    assert(matting.activation_size > 0);

    switch (executor) {
        .cpu => {
            const host = try allocator.create(engine.Host);
            errdefer allocator.destroy(host);

            try host.init(allocator, matting.executable(), .{ .io = io, .parts = parts_of() });

            return .{ .host = host };
        },
        .gpu => {
            const device = try allocator.create(engine.Device);
            errdefer allocator.destroy(device);

            try device.init(allocator, matting.executable(), .{ .io = io, .parts = 1 });

            return .{ .device = device };
        },
    }
}

fn backend_destroy(backend: Backend, allocator: Allocator) void {
    switch (backend) {
        .device => |device| {
            assert(device.activation_size > 0);
            assert(device.weights_count > 0);

            device.deinit(allocator);
            allocator.destroy(device);
        },
        .host => |host| {
            assert(host.activations.len > 0);
            assert(host.weights.len > 0);

            host.deinit(allocator);
            allocator.destroy(host);
        },
    }
}

fn parts_of() u32 {
    const count = std.Thread.getCpuCount() catch |err| switch (err) {
        error.PermissionDenied, error.SystemResources, error.Unexpected, error.Unsupported => 1,
    };

    assert(count >= 1);

    const result: u32 = @intCast(@min(count, Effects.parts_max));

    assert(result >= 1);
    assert(result <= Effects.parts_max);

    return result;
}

fn buffers_allocate(buffers: *Buffers, allocator: Allocator, matting: *const Matting) !void {
    assert(matting.regions.frames != null);
    assert(matting.regions.alpha.channels == 1);

    const frames = matting.regions.frames.?;
    const frame_bytes = frames.input.size() * @sizeOf(f32);
    const pixel_count = matting.regions.alpha.plane_size();

    buffers.frame_input = try allocator.alloc(u8, frame_bytes);
    errdefer allocator.free(buffers.frame_input);

    buffers.frame_output = try allocator.alloc(u8, frame_bytes);
    errdefer allocator.free(buffers.frame_output);

    buffers.alphas = try allocator.alloc(f32, pixel_count);
    errdefer allocator.free(buffers.alphas);

    buffers.alpha_bytes = try allocator.alloc(u8, pixel_count);

    assert(buffers.frame_input.len == 2 * buffers.alpha_bytes.len);
}

fn buffers_free(buffers: *Buffers, allocator: Allocator) void {
    assert(buffers.alphas.len == buffers.alpha_bytes.len);
    assert(buffers.frame_input.len == buffers.frame_output.len);

    allocator.free(buffers.alpha_bytes);
    allocator.free(buffers.alphas);
    allocator.free(buffers.frame_output);
    allocator.free(buffers.frame_input);
}

fn streams_open(io: std.Io, options: *const Options) !Streams {
    assert(options.input.len > 0);
    assert(options.output.len > 0);

    const directory = std.Io.Dir.cwd();
    const input_options: std.Io.Dir.OpenFileOptions = .{ .mode = .read_only };
    const input = try directory.openFile(io, options.input, input_options);
    errdefer input.close(io);

    const output_options: std.Io.Dir.CreateFileOptions = .{ .truncate = true };
    const output = try directory.createFile(io, options.output, output_options);

    assert(input.handle != output.handle);

    return .{ .input = input, .output = output };
}

fn composite_of(matting: *const Matting) *const Composite {
    assert(matting.regions.frames != null);
    assert(matting.operations.count > 0);

    for (matting.operations.slice()) |*operation| {
        switch (operation.*) {
            .composite => |*composite| return composite,
            else => {},
        }
    }

    unreachable;
}

fn frames_evaluate(executor: anytype, session: *const Session, streams: Streams) !Summary {
    comptime assert(@typeInfo(@TypeOf(executor)) == .pointer);

    assert(session.buffers.frame_input.len > 0);
    assert(streams.input.handle != streams.output.handle);

    const buffers = session.buffers;
    const image = session.matting.regions.frames.?.image;
    var buffer: [reader_bytes]u8 = undefined;
    var reader = streams.input.readerStreaming(session.io, &buffer);
    var summary: Summary = .{ .frames = 0, .nanoseconds_maximum = 0, .nanoseconds_total = 0 };
    var exposure: Exposure = .initial;

    for (0..frames_max) |_| {
        const length = try reader.interface.readSliceShort(buffers.frame_input);
        if (length == 0) return summary;
        if (length < buffers.frame_input.len) return error.FrameTruncated;

        const frame: Exposure.Frame = .{
            .bytes = buffers.frame_input,
            .height = image.height,
            .width = image.width,
        };

        try exposure_apply(executor, exposure.update(&frame));

        const nanoseconds = try frame_evaluate(executor, session);

        summary.frames += 1;
        summary.nanoseconds_maximum = @max(summary.nanoseconds_maximum, nanoseconds);
        summary.nanoseconds_total += nanoseconds;

        try streams.output.writeStreamingAll(session.io, buffers.alpha_bytes);
        try streams.output.writeStreamingAll(session.io, buffers.frame_output);
    }

    return error.FramesTooMany;
}

fn exposure_apply(executor: anytype, gain: f32) !void {
    comptime assert(@typeInfo(@TypeOf(executor)) == .pointer);

    assert(gain >= 1);

    try executor.exposure_set(gain);
}

fn frame_evaluate(executor: anytype, session: *const Session) !u64 {
    comptime assert(@typeInfo(@TypeOf(executor)) == .pointer);

    assert(session.matting.regions.frames != null);

    const matting = session.matting;
    const frames = matting.regions.frames.?;
    const buffers = session.buffers;
    const start: std.Io.Clock.Timestamp = .now(session.io, .awake);

    try executor.write_bytes(frames.input, buffers.frame_input);
    try executor.run(matting.operations.slice());
    try executor.read_bytes(frames.output, buffers.frame_output);

    const elapsed = start.untilNow(session.io);

    try executor.read(matting.regions.alpha, buffers.alphas);

    alpha_quantize(session.composite, buffers.alphas, buffers.alpha_bytes);

    const result: u64 = @intCast(elapsed.raw.nanoseconds);

    assert(result < std.math.maxInt(u64));

    return result;
}

fn alpha_quantize(composite: *const Composite, alphas: []const f32, bytes: []u8) void {
    assert(alphas.len == bytes.len);
    assert(composite.alpha_low < composite.alpha_high);

    const span: f32 = composite.alpha_high - composite.alpha_low;

    for (alphas, bytes) |alpha_raw, *byte| {
        const lifted: f32 = alpha_raw - composite.alpha_low;
        const ramp = lifted / span;
        const alpha = std.math.clamp(ramp, 0, 1);

        byte.* = @intFromFloat(@round(alpha * 255));
    }
}

fn summary_log(summary: *const Summary) void {
    assert(summary.nanoseconds_maximum <= summary.nanoseconds_total);
    assert(summary.frames <= frames_max);

    const frames: f64 = @floatFromInt(@max(summary.frames, 1));
    const total: f64 = @floatFromInt(summary.nanoseconds_total);
    const maximum: f64 = @floatFromInt(summary.nanoseconds_maximum);
    const values = .{ summary.frames, total / frames / 1e6, maximum / 1e6 };

    log.info("{d} frames, {d:.3} ms per frame on average, {d:.3} ms at most", values);
}

const parity = @import("testing/parity.zig");
const testing = std.testing;

const coverage_tolerance: f32 = 1.0 / 219.0 + 0.5 / 255.0 + 1e-4;

test "the arguments parse into options, and an extent rigby cannot run is refused" {
    const valid = [_][:0]const u8{ "evaluation", "in", "out", "gpu", "640", "1920", "1080" };
    const options = try options_parse(&valid);

    try testing.expectEqual(Executor.gpu, options.executor);
    try testing.expectEqual(@as(u32, 640), options.internal_width);
    try testing.expectEqual(@as(u32, 1920), options.width);
    try testing.expectEqual(@as(u32, 1080), options.height);
    try testing.expectEqualStrings("in", options.input);
    try testing.expectEqualStrings("out", options.output);

    const refused = [_][7][:0]const u8{
        .{ "evaluation", "in", "out", "tpu", "480", "1920", "1080" },
        .{ "evaluation", "in", "out", "cpu", "1922", "1920", "1080" },
        .{ "evaluation", "in", "out", "cpu", "480", "1921", "1080" },
        .{ "evaluation", "in", "out", "cpu", "0", "1920", "1080" },
        .{ "evaluation", "in", "out", "cpu", "480", "1920", "-1" },
        .{ "evaluation", "in", "out", "cpu", "480", "8192", "1080" },
    };

    for (&refused) |*arguments| {
        try testing.expectError(error.ArgumentsInvalid, options_parse(arguments));
    }

    try testing.expectError(error.ArgumentsInvalid, options_parse(valid[0..6]));
}

test "the alpha written beside a frame is the alpha the composite blends with" {
    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &.{
        .effects = true,
        .guided = true,
        .height = parity.refined.height,
        .ratio = parity.refined.ratio,
        .width = parity.refined.width,
    });

    defer matting.deinit(allocator);

    const host = try allocator.create(engine.Host);
    defer allocator.destroy(host);

    try host.init(allocator, matting.executable(), .{ .io = testing.io, .parts = 1 });
    defer host.deinit(allocator);

    var buffers: Buffers = undefined;

    try buffers_allocate(&buffers, allocator, matting);
    defer buffers_free(&buffers, allocator);

    const black = try allocator.alloc(u8, buffers.frame_output.len + buffers.alpha_bytes.len);
    defer allocator.free(black);

    portrait_write(buffers.frame_input);

    try backdrop_evaluate(host, matting, &buffers, .{ 0, 0, 0 });

    @memcpy(black[0..buffers.frame_output.len], buffers.frame_output);
    @memcpy(black[buffers.frame_output.len..], buffers.alpha_bytes);

    try backdrop_evaluate(host, matting, &buffers, .{ 1, 1, 1 });

    try testing.expectEqualSlices(u8, black[buffers.frame_output.len..], buffers.alpha_bytes);
    try coverage_expect(&buffers, black[0..buffers.frame_output.len]);
}

fn backdrop_evaluate(
    host: *engine.Host,
    matting: *Matting,
    buffers: *const Buffers,
    color: [3]f32,
) !void {
    assert(buffers.frame_input.len > 0);
    assert(color[0] <= 1);

    var settings = Effects.settings_default;
    settings.background = .color;
    settings.color = color;

    matting.settings_apply(&Effects.settings_engine(&settings, matting.extent(0).width, &null));
    host.states_reset(matting);

    const session: Session = .{
        .buffers = buffers,
        .composite = composite_of(matting),
        .io = testing.io,
        .matting = matting,
    };

    _ = try frame_evaluate(host, &session);
}

fn coverage_expect(buffers: *const Buffers, black: []const u8) !void {
    assert(black.len == buffers.frame_output.len);
    assert(buffers.alpha_bytes.len * 2 == black.len);

    var partial: u32 = 0;

    for (buffers.alpha_bytes, 0..) |byte, pixel| {
        const luma_black: f32 = @floatFromInt(black[pixel * 2]);
        const luma_white: f32 = @floatFromInt(buffers.frame_output[pixel * 2]);
        const difference: f32 = luma_white - luma_black;
        const uncovered: f32 = difference / 219;
        const level: f32 = @floatFromInt(byte);
        const written: f32 = level / 255;

        try testing.expect(@abs(1 - uncovered - written) <= coverage_tolerance);

        if (byte > 0) {
            if (byte < 255) partial += 1;
        }
    }

    try testing.expect(partial > 0);
}

fn portrait_write(frame: []u8) void {
    assert(frame.len * 3 == parity.refined.portrait.len * 2);
    assert(frame.len % 4 == 0);

    const portrait = parity.refined.portrait;
    const plane = @divExact(portrait.len, 3);

    for (0..@divExact(plane, 2)) |pair| {
        const colors: engine.cpu.Pair = .{
            .left = portrait_color(portrait, @intCast(pair * 2)),
            .right = portrait_color(portrait, @intCast(pair * 2 + 1)),
        };

        frame[pair * 4 ..][0..4].* = engine.cpu.pack(&colors);
    }
}

fn portrait_color(portrait: []const u8, pixel: u32) [3]f32 {
    assert(portrait.len % 3 == 0);
    assert(pixel < @divExact(portrait.len, 3));

    const plane: u32 = @intCast(@divExact(portrait.len, 3));
    var result: [3]f32 = undefined;

    for (&result, 0..) |*value, channel| {
        const level: f32 = @floatFromInt(portrait[@as(u32, @intCast(channel)) * plane + pixel]);

        value.* = level / 255;
    }

    return result;
}
