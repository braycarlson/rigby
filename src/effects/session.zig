const std = @import("std");

const Effects = @import("../effects.zig");
const engine = @import("../engine.zig");
const GPUProcess = @import("../gpu_process.zig");
const platform = @import("../platform.zig");
const Subject = @import("../subject.zig");

const Allocator = std.mem.Allocator;
const Mode = platform.interface.Mode;
const assert = std.debug.assert;
const log = std.log.scoped(.effects);

const Session = @This();

allocator: Allocator,
backend: Backend,
depth: bool,
io: std.Io,
mode: Mode,
network_width: u32,
planes: []align(page_bytes) f32,
portrait: bool,
segmenter: bool,
subject: *Subject,
thumbnail: engine.Matting.Extent,

pub const Error = Allocator.Error || engine.Host.Error || engine.Matting.Error ||
    std.Io.Dir.ReadFileAllocError;

pub const Buffers = struct {
    input: []const u8,
    output: []u8,
};

pub const Options = struct {
    allocator: Allocator,
    depth_path: []const u8,
    io: std.Io,
    mode: *const Mode,
    model_path: []const u8,
    portrait_path: []const u8,
    program: []const u8,
    segmenter_path: []const u8,
    settings: *const Effects.Settings,
};

const Backend = union(enum) {
    gpu: *GPUProcess,
    host: Host,
};

const Host = struct {
    executor: *engine.Host,
    matting: *engine.Matting,
};

const Network = struct {
    guided: bool,
    width: u32,
};

const Scale = struct {
    internal: u32,
    width: u32,
};

const page_bytes = std.heap.page_size_min;

pub fn setup(session: *Session, options: *const Options) Error!void {
    assert(options.mode.width % 2 == 0);
    assert(options.model_path.len > 0);

    session.allocator = options.allocator;
    session.io = options.io;
    session.mode = options.mode.*;
    session.subject = try options.allocator.create(Subject);
    errdefer options.allocator.destroy(session.subject);

    session.subject.reset();

    const gpu: Network = .{ .guided = true, .width = Effects.internal_width_gpu };

    if (session.gpu_start(options, matting_options_of(options.mode, gpu))) return;

    const host: Network = .{ .guided = false, .width = Effects.internal_width };

    try session.host_start(options, matting_options_of(options.mode, host));
}

fn gpu_start(session: *Session, options: *const Options, matting: engine.Matting.Options) bool {
    assert(matting.width == session.mode.width);
    assert(matting.ratio > 0);

    if (options.program.len == 0) return false;

    session.network_width = engine.Matting.extent_of(&matting, 0).width;
    session.thumbnail = engine.Matting.thumbnail_of(&matting);

    const allocator = options.allocator;

    const gpu = allocator.create(GPUProcess) catch |err| switch (err) {
        error.OutOfMemory => return false,
    };

    gpu.init(&.{
        .depth_path = options.depth_path,
        .height = matting.height,
        .io = options.io,
        .model_path = options.model_path,
        .portrait_path = options.portrait_path,
        .program = options.program,
        .ratio = matting.ratio,
        .segmenter_path = options.segmenter_path,
        .width = matting.width,
    }) catch |err| {
        allocator.destroy(gpu);
        log.warn("the GPU is unavailable ({t}), so the effects run on the CPU", .{err});

        return false;
    };

    const settings = Effects.settings_engine(options.settings, session.network_width, &null);

    gpu.settings_apply(settings) catch |err| {
        gpu.deinit(options.io);
        allocator.destroy(gpu);
        log.warn("the GPU refused its settings ({t}), so the effects run on the CPU", .{err});

        return false;
    };

    const pixels = @as(usize, matting.width) * matting.height;

    session.backend = .{ .gpu = gpu };
    session.depth = options.depth_path.len > 0;
    session.planes = gpu.planes()[0 .. 3 * pixels];
    session.portrait = options.portrait_path.len > 0;
    session.segmenter = options.segmenter_path.len > 0;

    log.info("the background effects run on the GPU", .{});

    return true;
}

fn host_start(
    session: *Session,
    options: *const Options,
    matting_options: engine.Matting.Options,
) Error!void {
    assert(matting_options.width == session.mode.width);
    assert(options.model_path.len > 0);

    session.depth = false;
    session.network_width = engine.Matting.extent_of(&matting_options, 0).width;
    session.portrait = false;
    session.segmenter = false;
    session.thumbnail = engine.Matting.thumbnail_of(&matting_options);

    const allocator = options.allocator;
    const directory = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(Effects.model_bytes_max);
    const model = try directory.readFileAlloc(options.io, options.model_path, allocator, limit);
    defer allocator.free(model);

    const matting = try allocator.create(engine.Matting);
    errdefer allocator.destroy(matting);

    try matting.init(allocator, model, &matting_options);
    errdefer matting.deinit(allocator);

    const settings = Effects.settings_engine(options.settings, session.network_width, &null);

    matting.settings_apply(&settings);

    const executor = try allocator.create(engine.Host);
    errdefer allocator.destroy(executor);

    const executor_options: engine.Host.Options = .{ .io = options.io, .parts = parts_of() };

    try executor.init(allocator, matting.executable(), executor_options);
    errdefer executor.deinit(allocator);

    const frames = matting.regions.frames.?;

    assert(frames.image.width == matting_options.width);
    assert(frames.image.height == matting_options.height);

    session.planes = try allocator.alignedAlloc(
        f32,
        .fromByteUnits(page_bytes),
        frames.image.size(),
    );

    session.backend = .{ .host = .{ .executor = executor, .matting = matting } };
    executor.states_reset(matting);
}

pub fn deinit(session: *Session) void {
    assert(session.planes.len > 0);
    assert(session.network_width > 0);

    const allocator = session.allocator;

    allocator.destroy(session.subject);

    switch (session.backend) {
        .gpu => |gpu| {
            gpu.deinit(session.io);
            allocator.destroy(gpu);
        },
        .host => |host| {
            allocator.free(session.planes);
            host.executor.deinit(allocator);
            allocator.destroy(host.executor);
            host.matting.deinit(allocator);
            allocator.destroy(host.matting);
        },
    }
}

pub fn configure(
    session: *const Session,
    settings: *const Effects.Settings,
    portrait: *const ?[6]f32,
) !void {
    assert(session.network_width > 0);

    if (Effects.background_engine(settings) == .none) assert(Effects.recolor_wanted(settings));
    if (portrait.* != null) assert(session.portrait);

    const engine_settings = Effects.settings_engine(settings, session.network_width, portrait);

    switch (session.backend) {
        .gpu => |gpu| try gpu.settings_apply(engine_settings),
        .host => |host| host.matting.settings_apply(&engine_settings),
    }
}

pub fn image_send(session: *const Session) !void {
    assert(session.planes.len == 3 * @as(usize, session.mode.width) * session.mode.height);
    assert(session.planes.len > 0);

    switch (session.backend) {
        .gpu => |gpu| try gpu.image_write(),
        .host => |host| {
            try host.executor.write(host.matting.regions.frames.?.image, session.planes);
        },
    }
}

pub fn image_write(session: *const Session) !void {
    assert(session.planes.len == 3 * @as(usize, session.mode.width) * session.mode.height);
    assert(session.planes.len > 0);

    try session.image_send();
    session.planes_release();
}

pub fn planes_release(session: *const Session) void {
    assert(session.planes.len > 0);
    assert(session.planes.len % 3 == 0);

    const bytes = std.mem.sliceAsBytes(session.planes);

    switch (session.backend) {
        .gpu => platform.Native.memory_release(bytes),
        .host => platform.Native.memory_discard(bytes),
    }
}

pub fn states_reset(session: *const Session) !void {
    assert(session.planes.len > 0);
    assert(session.network_width > 0);

    session.subject.reset();

    switch (session.backend) {
        .gpu => |gpu| try gpu.states_reset(),
        .host => |host| host.executor.states_reset(host.matting),
    }
}

pub fn subject_update(session: *const Session, face: ?Subject.Box) void {
    assert(session.thumbnail.height > 0);

    if (face) |box| assert(box.end[0] <= session.thumbnail.width);

    session.subject.update(&.{
        .buffers = session.subject_buffers(),
        .extent = session.thumbnail,
        .face = face,
    });
}

pub fn subject_clear(session: *const Session) void {
    assert(session.thumbnail.width > 0);
    assert(session.thumbnail.height > 0);

    @memset(session.subject_buffers().mask, 1);
    session.subject.reset();
}

pub fn subject_hide(session: *const Session) void {
    assert(session.thumbnail.width > 0);
    assert(session.thumbnail.height > 0);

    @memset(session.subject_buffers().mask, 0);
    session.subject.reset();
}

fn subject_buffers(session: *const Session) Subject.Buffers {
    assert(session.thumbnail.width > 0);
    assert(session.thumbnail.height > 0);

    const count = session.thumbnail.height * session.thumbnail.width;

    const result: Subject.Buffers = switch (session.backend) {
        .gpu => |gpu| .{ .mask = gpu.subject_mask(count), .thumbnail = gpu.thumbnail(count) },
        .host => |host| .{
            .mask = host.executor.data(host.matting.regions.frames.?.subject),
            .thumbnail = host.executor.data(host.matting.regions.frames.?.thumbnail),
        },
    };

    assert(result.mask.len == count);
    assert(result.thumbnail.len == count);

    return result;
}

pub fn failed(session: *const Session) bool {
    assert(session.planes.len > 0);
    assert(session.network_width > 0);

    return switch (session.backend) {
        .gpu => |gpu| gpu.failed,
        .host => false,
    };
}

pub fn input_slot(session: *const Session, bytes: u32) ?[]u8 {
    assert(bytes == @as(usize, session.mode.width) * session.mode.height * 2);
    assert(session.planes.len > 0);

    return switch (session.backend) {
        .gpu => |gpu| gpu.input_slot(bytes),
        .host => null,
    };
}

pub fn submit(session: *const Session, buffers: *const Buffers, frame: GPUProcess.Frame) !void {
    assert(buffers.input.len == buffers.output.len);
    assert(buffers.input.len == @as(usize, session.mode.width) * session.mode.height * 2);
    assert(frame.gain >= 1);

    switch (session.backend) {
        .gpu => |gpu| try gpu.submit(buffers.input, &frame),
        .host => |host| {
            try host.executor.exposure_set(frame.gain);
            try run(host.executor, host.matting, buffers);
        },
    }
}

pub fn portrait_source(session: *const Session, crop: []const f32) !void {
    assert(session.portrait);
    assert(crop.len <= session.planes.len);

    const gpu = switch (session.backend) {
        .gpu => |gpu| gpu,
        .host => unreachable,
    };

    @memcpy(session.planes[0..crop.len], crop);
    try gpu.portrait_source();
}

pub fn complete(session: *const Session, output: []u8) ![]const u8 {
    assert(output.len == @as(usize, session.mode.width) * session.mode.height * 2);
    assert(session.planes.len > 0);

    return switch (session.backend) {
        .gpu => |gpu| gpu.complete(),
        .host => output,
    };
}

pub fn waiting(session: *const Session) bool {
    assert(session.planes.len > 0);
    assert(session.network_width > 0);

    return switch (session.backend) {
        .gpu => |gpu| gpu.pending_bytes > 0,
        .host => false,
    };
}

fn run(executor: anytype, matting: *const engine.Matting, buffers: *const Buffers) !void {
    comptime assert(@typeInfo(@TypeOf(executor)) == .pointer);

    const frames = matting.regions.frames.?;

    assert(buffers.input.len == frames.input.size() * @sizeOf(f32));

    try executor.write_bytes(frames.input, buffers.input);
    try executor.run(matting.program_active());
    try executor.read_bytes(frames.output, buffers.output);
}

fn parts_of() u32 {
    assert(engine.Workers.parts_max >= Effects.parts_max);

    const count = std.Thread.getCpuCount() catch |err| switch (err) {
        error.PermissionDenied, error.SystemResources, error.Unexpected, error.Unsupported => 1,
    };

    const parts: u32 = @intCast(@min(count, Effects.parts_max));

    assert(parts >= 1);

    return parts;
}

fn matting_options_of(mode: *const Mode, network: Network) engine.Matting.Options {
    assert(mode.width % 2 == 0);
    assert(network.width % 2 == 0);

    const internal = network.width;
    const scale: Scale = .{ .internal = internal, .width = mode.width };

    const result: engine.Matting.Options = .{
        .effects = true,
        .guided = network.guided,
        .height = mode.height,
        .ratio = if (mode.width <= internal) 1 else ratio_of(scale),
        .width = mode.width,
    };

    assert(result.ratio <= 1);

    return result;
}

fn ratio_of(scale: Scale) f32 {
    assert(scale.width > scale.internal);
    assert(scale.internal > 0);

    const internal: f32 = @floatFromInt(scale.internal);
    const full: f32 = @floatFromInt(scale.width);
    const result = internal / full;

    assert(result < 1);

    return result;
}
