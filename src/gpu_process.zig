const std = @import("std");

const bounded = @import("bounded");

const channel = @import("channel.zig");
const child_module = @import("child.zig");
const engine = @import("engine.zig");
const platform = @import("platform.zig");

const Allocator = std.mem.Allocator;
const Shared = platform.Native.Shared;
const assert = std.debug.assert;
const descriptor_decode = platform.interface.descriptor_decode;
const descriptor_valid = platform.interface.descriptor_valid;
const log = std.log.scoped(.gpu);

const GPUProcess = @This();

busy_microseconds: u64,
child: std.process.Child,
failed: bool,
input: std.Io.File.Reader,
input_buffer: [buffer_bytes]u8,
layout: Layout,
output: std.Io.File.Writer,
output_buffer: [buffer_bytes]u8,
pending_bytes: u32,
shared: Shared,

pub const Error = error{
    GPUFailed,
    GPUTimeout,
    GPUUnavailable,
};

pub const Path = bounded.BufferType(path_bytes_max);

pub const Start = struct {
    depth: Path,
    descriptor: u64,
    height: u32,
    model: Path,
    portrait: Path,
    ratio: f32,
    segmenter: Path,
    size: u64,
    width: u32,
};

pub const ToGPU = union(enum) {
    frame: Frame,
    image,
    portrait_source,
    reset,
    settings: engine.Matting.Settings,
    start: Start,
};

pub const FromGPU = union(enum) {
    done: Done,
    failed: Reason,
    ready: Ready,
};

pub const Done = struct {
    busy_microseconds: u32,
};

pub const Ready = struct {
    capability: u32,
    precision: engine.Device.Precision,
};

pub const Reason = bounded.BufferType(reason_bytes_max);

pub const Frame = struct {
    driving: Driving,
    gain: f32,
};

pub const Driving = struct {
    capture: bool,
    crop: [6]f32,
    hold: bool,

    pub const still: Driving = .{ .capture = false, .crop = .{ 1, 0, 0, 0, 1, 0 }, .hold = true };
};

pub const Options = struct {
    depth_path: []const u8,
    height: u32,
    io: std.Io,
    model_path: []const u8,
    portrait_path: []const u8,
    program: []const u8,
    ratio: f32,
    segmenter_path: []const u8 = "",
    width: u32,
};

pub const Layout = struct {
    frame_bytes: u64,
    planes_bytes: u64,

    pub fn of(extent: engine.Matting.Extent) Layout {
        assert(extent.width % 2 == 0);
        assert(extent.height > 0);

        const pixels: u64 = @as(u64, extent.width) * extent.height;

        return .{
            .frame_bytes = std.mem.alignForward(u64, pixels * 2, Shared.page_bytes),
            .planes_bytes = std.mem.alignForward(u64, pixels * 3 * @sizeOf(f32), Shared.page_bytes),
        };
    }

    pub fn size(layout: Layout) u64 {
        assert(layout.frame_bytes % Shared.page_bytes == 0);
        assert(layout.planes_bytes % Shared.page_bytes == 0);

        return 2 * layout.frame_bytes + subject_bytes + layout.planes_bytes;
    }
};

const Server = struct {
    device: engine.Device,
    layout: Layout,
    locked: bool,
    matting: engine.Matting,
    shared: Shared,
    timer: engine.Device.Timer,

    fn init(server: *Server, allocator: Allocator, io: std.Io, start_message: *const Start) !void {
        assert(start_message.height > 0);
        assert(start_message.width % 2 == 0);

        server.layout = .of(.{ .height = start_message.height, .width = start_message.width });

        if (server.layout.size() != start_message.size) return error.LayoutMismatch;

        try server.shared.open(descriptor_decode(start_message.descriptor), start_message.size);
        errdefer server.shared.deinit();

        const directory = std.Io.Dir.cwd();
        const limit: std.Io.Limit = .limited(engine.onnx.model_bytes_max);
        const path = start_message.model.slice();
        const model = try directory.readFileAlloc(io, path, allocator, limit);
        defer allocator.free(model);

        const depth_path = start_message.depth.slice();

        const depth: ?[]u8 = if (depth_path.len == 0)
            null
        else
            try directory.readFileAlloc(io, depth_path, allocator, limit);

        defer if (depth) |bytes| allocator.free(bytes);

        const segmenter_path = start_message.segmenter.slice();

        const segmenter: ?[]u8 = if (segmenter_path.len == 0)
            null
        else
            try directory.readFileAlloc(io, segmenter_path, allocator, limit);

        defer if (segmenter) |bytes| allocator.free(bytes);

        var portrait_files: [engine.Portrait.file_names.len][]u8 = undefined;
        const portrait_path = start_message.portrait.slice();
        const portrait_count = try portrait_read(allocator, io, portrait_path, &portrait_files);

        defer for (portrait_files[0..portrait_count]) |bytes| allocator.free(bytes);

        const portrait: ?engine.Portrait.Models = if (portrait_count == 0)
            null
        else
            .of(&portrait_files);

        try server.matting.init(allocator, model, &.{
            .depth = depth,
            .effects = true,
            .guided = true,
            .height = start_message.height,
            .portrait = portrait,
            .ratio = start_message.ratio,
            .segmenter = segmenter,
            .width = start_message.width,
        });

        errdefer server.matting.deinit(allocator);

        try server.device.init(allocator, server.matting.executable(), .{ .io = io, .parts = 1 });
        errdefer server.device.deinit(allocator);

        try server.device.states_reset(&server.matting);
        server.matting.weights_release(allocator);
        server.locked = server.frames_lock();
        errdefer server.frames_unlock();

        server.timer = try server.device.timer_create();
    }

    fn deinit(server: *Server, allocator: Allocator) void {
        assert(server.shared.memory.len == server.layout.size());
        assert(server.matting.activation_size > 0);

        server.device.timer_destroy(server.timer);
        server.frames_unlock();
        server.device.deinit(allocator);
        server.matting.deinit(allocator);
        server.shared.deinit();
    }

    fn frame_run(server: *Server, request: *const Frame) !u32 {
        assert(request.gain >= 1);
        assert(server.matting.regions.frames != null);

        const frames = server.matting.regions.frames.?;
        const memory = server.shared.memory;
        const frame_bytes = frames.input.size() * @sizeOf(f32);
        const section = subject_section(memory, server.layout);
        const count = frames.subject.size();

        if (server.matting.portrait) |*portrait| {
            try server.driving_write(portrait, &request.driving);
        }

        try server.device.exposure_set(request.gain);
        try server.device.write_bytes(frames.input, memory[0..frame_bytes]);
        try server.device.write(frames.subject, section[0..count]);
        try server.device.timer_start(server.timer);
        try server.device.run(server.matting.program_active());
        try server.device.timer_stop(server.timer);

        const output = memory[server.layout.frame_bytes..][0..frame_bytes];

        try server.device.read_bytes(frames.output, output);
        try server.device.read(frames.thumbnail, section[cells_max..][0..count]);

        if (server.matting.regions.skin) |skin_region| {
            assert(skin_region.size() == count);

            try server.device.read(skin_region, section[2 * cells_max ..][0..count]);
        }

        const milliseconds = try server.device.timer_elapsed(server.timer);
        const limit: f32 = @floatFromInt(busy_max);
        const microseconds = @round(std.math.clamp(milliseconds * 1000, 0, limit));
        const result: u32 = @intFromFloat(microseconds);

        assert(result <= busy_max);

        return result;
    }

    fn driving_write(
        server: *Server,
        portrait: *const engine.Portrait,
        driving: *const Driving,
    ) !void {
        assert(portrait.regions.crop.size() == 6);
        assert(std.math.isFinite(driving.crop[0]));

        const flags = portrait.regions.state.slice(.{
            .count = 2,
            .first = engine.motion.state.capture,
        });

        const values = [2]f32{ flag_of(driving.capture), flag_of(driving.hold) };

        try server.device.write(portrait.regions.crop, &driving.crop);
        try server.device.write(flags, &values);
    }

    fn source_run(server: *Server) !void {
        assert(server.matting.portrait != null);
        assert(server.matting.portrait_spans != null);

        const portrait = &server.matting.portrait.?;
        const spans = server.matting.portrait_spans.?;
        const image = portrait.regions.image;
        const values = gpu_planes(server.shared.memory, server.layout)[0..image.size()];
        const operations = &server.matting.operations.operations;

        try server.device.write(image, values);
        try server.device.run(operations[spans.source.first..][0..spans.source.count]);
        try server.device.synchronize();
    }

    fn frames_lock(server: *const Server) bool {
        assert(server.shared.memory.len == server.layout.size());

        server.device.host_register(server.frames_memory()) catch |err| {
            log.warn("the driver did not page-lock the frame memory: {t}", .{err});

            return false;
        };

        return true;
    }

    fn frames_unlock(server: *Server) void {
        assert(server.shared.memory.len == server.layout.size());

        if (server.locked) server.device.host_unregister(server.frames_memory());

        server.locked = false;

        assert(!server.locked);
    }

    fn frames_memory(server: *const Server) []u8 {
        assert(server.shared.memory.len == server.layout.size());
        assert(server.layout.frame_bytes % Shared.page_bytes == 0);

        return server.shared.memory[0 .. 2 * server.layout.frame_bytes];
    }

    fn handle(server: *Server, message: *const ToGPU) !u32 {
        assert(server.shared.memory.len == server.layout.size());
        assert(server.matting.regions.frames != null);

        var busy: u32 = 0;

        switch (message.*) {
            .frame => |request| busy = try server.frame_run(&request),
            .image => {
                const image = server.matting.regions.frames.?.image;
                const values = gpu_planes(server.shared.memory, server.layout)[0..image.size()];

                try server.device.write(image, values);
            },
            .portrait_source => {
                if (server.matting.portrait == null) return error.PortraitMissing;

                try server.source_run();
            },
            .reset => try server.device.states_reset(&server.matting),
            .settings => |settings| server.matting.settings_apply(&settings),
            .start => return error.StartRepeated,
        }

        assert(busy <= busy_max);

        return busy;
    }
};

pub const Storage = struct {
    input_buffer: [buffer_bytes]u8,
    output_buffer: [buffer_bytes]u8,
    server: Server,
};

pub const answer_timeout_ms: i32 = 2000;
pub const argument = "--gpu";
pub const path_bytes_max: u32 = 1024;
pub const reason_bytes_max: u32 = 64;
pub const start_timeout_ms: i32 = 60_000;
const buffer_bytes: u32 = 4096;
const cells_max = engine.Matting.thumbnail_cells_max;
const subject_bytes = std.mem.alignForward(u64, 3 * cells_max * @sizeOf(f32), Shared.page_bytes);
const Planes = []align(Shared.page_bytes) f32;
const busy_max: u32 = 1_000_000;
const busy_total_max: u64 = 1 << 62;
const requests_max: u64 = 1 << 48;

comptime {
    assert(@sizeOf(ToGPU) <= buffer_bytes * 2);
    assert(@sizeOf(engine.Matting.Settings) < buffer_bytes);
    assert(answer_timeout_ms > 0);
    assert(start_timeout_ms >= answer_timeout_ms);
}

pub fn main(storage: *Storage, io: std.Io, allocator: Allocator) !void {
    assert(argument.len > 2);
    assert(buffer_bytes > 0);

    const server = &storage.server;
    var input = std.Io.File.stdin().readerStreaming(io, &storage.input_buffer);
    var output = std.Io.File.stdout().writerStreaming(io, &storage.output_buffer);
    var message: ToGPU = undefined;

    try channel.receive(ToGPU, &input.interface, &message);

    if (message != .start) return error.StartMissing;

    server.init(allocator, io, &message.start) catch |err| {
        _ = try answer_send(&output, &failure_of(err));

        return;
    };

    defer server.deinit(allocator);

    const ready: Ready = .{
        .capability = server.device.capability,
        .precision = server.device.precision,
    };

    if (!try answer_send(&output, &.{ .ready = ready })) return;

    try serve_loop(server, &input.interface, &output);
}

pub fn init(gpu: *GPUProcess, options: *const Options) Error!void {
    assert(options.model_path.len > 0);
    assert(options.width % 2 == 0);

    if (options.model_path.len > path_bytes_max) return error.GPUUnavailable;
    if (options.depth_path.len > path_bytes_max) return error.GPUUnavailable;
    if (options.segmenter_path.len > path_bytes_max) return error.GPUUnavailable;
    if (options.portrait_path.len > path_bytes_max) return error.GPUUnavailable;

    gpu.busy_microseconds = 0;
    gpu.failed = false;
    gpu.layout = .of(.{ .height = options.height, .width = options.width });
    gpu.pending_bytes = 0;

    gpu.shared.create("rigby-gpu", gpu.layout.size()) catch return error.GPUUnavailable;
    errdefer gpu.shared.deinit();

    @memset(subject_section(gpu.shared.memory, gpu.layout)[0..cells_max], 1);
    @memset(subject_section(gpu.shared.memory, gpu.layout)[2 * cells_max ..][0..cells_max], 1);

    try gpu.spawn(options.io, options.program);
    errdefer gpu.reap(options.io);

    var model: Path = .empty;
    var depth: Path = .empty;
    var segmenter: Path = .empty;
    var portrait: Path = .empty;

    model.set(options.model_path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    depth.set(options.depth_path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    segmenter.set(options.segmenter_path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    portrait.set(options.portrait_path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    const message: ToGPU = .{
        .start = .{
            .depth = depth,
            .descriptor = platform.interface.descriptor_encode(gpu.shared.descriptor),
            .height = options.height,
            .model = model,
            .portrait = portrait,
            .ratio = options.ratio,
            .segmenter = segmenter,
            .size = gpu.layout.size(),
            .width = options.width,
        },
    };

    gpu.call(&message, start_timeout_ms) catch return error.GPUUnavailable;
}

fn spawn(gpu: *GPUProcess, io: std.Io, program: []const u8) Error!void {
    assert(descriptor_valid(gpu.shared.descriptor));
    assert(program.len > 0);

    const argv = [_][]const u8{ program, argument };

    const shared_file: std.Io.File = .{
        .flags = .{ .nonblocking = false },
        .handle = gpu.shared.descriptor,
    };

    gpu.child = child_module.spawn(io, &.{
        .argv = &argv,
        .inherit_files = &.{shared_file},
        .stderr = .inherit,
        .stdin = .pipe,
        .stdout = .pipe,
    }) catch return error.GPUUnavailable;

    gpu.input = gpu.child.stdout.?.readerStreaming(io, &gpu.input_buffer);
    gpu.output = gpu.child.stdin.?.writerStreaming(io, &gpu.output_buffer);
}

pub fn deinit(gpu: *GPUProcess, io: std.Io) void {
    assert(descriptor_valid(gpu.shared.descriptor));
    assert(gpu.layout.frame_bytes > 0);

    gpu.reap(io);
    gpu.shared.deinit();
}

fn reap(gpu: *GPUProcess, io: std.Io) void {
    assert(gpu.child.stdin != null);
    assert(gpu.child.stdout != null);

    if (gpu.failed) gpu.kill();

    gpu.child.stdin.?.close(io);
    gpu.child.stdin = null;

    _ = child_module.reap(&gpu.child, io) catch |err| {
        log.warn("the GPU process was not reaped: {t}", .{err});
    };
}

fn kill(gpu: *const GPUProcess) void {
    assert(gpu.failed);
    assert(gpu.child.id != null);

    const descriptor = platform.Native.process_open(gpu.child.id.?) catch |err| {
        return log.warn("the GPU process could not be stopped: {t}", .{err});
    };

    defer platform.Native.descriptor_close(descriptor);

    platform.Native.process_stop(descriptor);
}

pub fn planes(gpu: *const GPUProcess) []align(Shared.page_bytes) f32 {
    assert(gpu.shared.memory.len == gpu.layout.size());
    assert(gpu.layout.planes_bytes > 0);

    return gpu_planes(gpu.shared.memory, gpu.layout);
}

pub fn settings_apply(gpu: *GPUProcess, settings: engine.Matting.Settings) Error!void {
    assert(settings.alpha_low < settings.alpha_high);
    assert(settings.blur_radius > 0);

    try gpu.call(&.{ .settings = settings }, answer_timeout_ms);
}

pub fn image_write(gpu: *GPUProcess) Error!void {
    assert(gpu.layout.planes_bytes > 0);
    assert(gpu.shared.memory.len == gpu.layout.size());

    try gpu.call(&.image, answer_timeout_ms);
}

pub fn portrait_source(gpu: *GPUProcess) Error!void {
    assert(gpu.layout.planes_bytes > 0);
    assert(gpu.shared.memory.len == gpu.layout.size());

    try gpu.call(&.portrait_source, start_timeout_ms);
}

pub fn states_reset(gpu: *GPUProcess) Error!void {
    assert(gpu.layout.frame_bytes > 0);
    assert(gpu.shared.memory.len == gpu.layout.size());

    @memset(subject_section(gpu.shared.memory, gpu.layout)[0..cells_max], 1);

    try gpu.call(&.reset, answer_timeout_ms);
}

pub fn subject_mask(gpu: *const GPUProcess, count: u32) []f32 {
    assert(count > 0);
    assert(count <= cells_max);
    assert(gpu.pending_bytes == 0);

    return subject_section(gpu.shared.memory, gpu.layout)[0..count];
}

pub fn skin(gpu: *const GPUProcess, count: u32) []const f32 {
    assert(count > 0);
    assert(count <= cells_max);
    assert(gpu.pending_bytes == 0);

    return subject_section(gpu.shared.memory, gpu.layout)[2 * cells_max ..][0..count];
}

pub fn thumbnail(gpu: *const GPUProcess, count: u32) []const f32 {
    assert(count > 0);
    assert(count <= cells_max);
    assert(gpu.pending_bytes == 0);

    return subject_section(gpu.shared.memory, gpu.layout)[cells_max..][0..count];
}

pub fn input_slot(gpu: *const GPUProcess, bytes: u32) []u8 {
    assert(bytes > 0);
    assert(bytes <= gpu.layout.frame_bytes);
    assert(gpu.pending_bytes == 0);

    return gpu.shared.memory[0..bytes];
}

pub fn submit(gpu: *GPUProcess, input: []const u8, frame: *const Frame) Error!void {
    assert(input.len > 0);
    assert(input.len <= gpu.layout.frame_bytes);
    assert(frame.gain >= 1);
    assert(gpu.pending_bytes == 0);

    const memory = gpu.shared.memory;

    if (input.ptr != memory.ptr) @memcpy(memory[0..input.len], input);

    try gpu.send(&.{ .frame = frame.* });

    gpu.pending_bytes = @intCast(input.len);
}

pub fn complete(gpu: *GPUProcess) Error![]const u8 {
    assert(gpu.pending_bytes > 0);
    assert(gpu.pending_bytes <= gpu.layout.frame_bytes);

    const bytes = gpu.pending_bytes;

    gpu.pending_bytes = 0;

    try gpu.answer_receive(answer_timeout_ms);

    return gpu.shared.memory[gpu.layout.frame_bytes..][0..bytes];
}

pub fn busy_take(gpu: *GPUProcess) u64 {
    assert(gpu.busy_microseconds < busy_total_max);
    assert(gpu.layout.frame_bytes > 0);

    const result = gpu.busy_microseconds;

    gpu.busy_microseconds = 0;

    return result;
}

pub fn child_id(gpu: *const GPUProcess) i32 {
    assert(gpu.child.stdin != null);
    assert(gpu.layout.frame_bytes > 0);

    const child = gpu.child.id orelse return 0;
    const result = platform.Native.process_id(child);

    assert(result > 0);

    return result;
}

fn call(gpu: *GPUProcess, message: *const ToGPU, timeout_ms: i32) Error!void {
    assert(gpu.child.stdin != null);
    assert(gpu.pending_bytes == 0);
    assert(timeout_ms > 0);

    try gpu.send(message);
    try gpu.answer_receive(timeout_ms);
}

fn send(gpu: *GPUProcess, message: *const ToGPU) Error!void {
    assert(gpu.child.stdin != null);
    assert(gpu.pending_bytes == 0);

    if (gpu.failed) return error.GPUFailed;

    channel.send(ToGPU, &gpu.output.interface, message) catch {
        gpu.failed = true;

        return error.GPUFailed;
    };
}

fn answer_receive(gpu: *GPUProcess, timeout_ms: i32) Error!void {
    assert(gpu.child.stdout != null);
    assert(gpu.pending_bytes == 0);
    assert(timeout_ms > 0);

    errdefer gpu.failed = true;

    try gpu.answer_wait(timeout_ms);

    var answer: FromGPU = undefined;

    channel.receive(FromGPU, &gpu.input.interface, &answer) catch return error.GPUFailed;

    switch (answer) {
        .done => |done| gpu.busy_microseconds += done.busy_microseconds,
        .ready => |ready| log.info("the GPU kernels use {t} precision (compute capability {d})", .{
            ready.precision,
            ready.capability,
        }),
        .failed => |*reason| {
            log.warn("the GPU process failed: {s}", .{reason.slice()});

            return error.GPUFailed;
        },
    }
}

fn answer_wait(gpu: *const GPUProcess, timeout_ms: i32) Error!void {
    assert(gpu.child.stdout != null);
    assert(timeout_ms > 0);

    if (gpu.input.interface.bufferedLen() > 0) return;

    const descriptor = gpu.child.stdout.?.handle;

    const readable = platform.Native.readable_wait(descriptor, timeout_ms) catch {
        return error.GPUFailed;
    };

    if (readable) return;

    log.warn("the GPU process gave no answer within {d} ms", .{timeout_ms});

    return error.GPUTimeout;
}

fn flag_of(value: bool) f32 {
    const result: f32 = @floatFromInt(@intFromBool(value));

    assert(result == 0 or result == 1);

    return result;
}

fn portrait_read(
    allocator: Allocator,
    io: std.Io,
    directory_path: []const u8,
    files: *[engine.Portrait.file_names.len][]u8,
) !u32 {
    assert(directory_path.len <= path_bytes_max);
    assert(files.len == engine.Portrait.file_names.len);

    if (directory_path.len == 0) return 0;

    const directory = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(engine.Portrait.file_bytes_max);
    var count: u32 = 0;

    errdefer for (files[0..count]) |bytes| allocator.free(bytes);

    for (files, engine.Portrait.file_names) |*bytes, name| {
        var buffer: [path_bytes_max + 64]u8 = undefined;
        const path = try std.mem.print(&buffer, "{s}/{s}", .{ directory_path, name });

        bytes.* = try directory.readFileAlloc(io, path, allocator, limit);
        count += 1;
    }

    assert(count == files.len);

    return count;
}

fn gpu_planes(memory: []align(Shared.page_bytes) u8, layout: Layout) Planes {
    assert(memory.len == layout.size());
    assert(layout.frame_bytes % Shared.page_bytes == 0);

    const offset = 2 * layout.frame_bytes + subject_bytes;
    const bytes: []align(Shared.page_bytes) u8 = @alignCast(memory[offset..]);

    return std.mem.bytesAsSlice(f32, bytes);
}

fn subject_section(memory: []align(Shared.page_bytes) u8, layout: Layout) Planes {
    assert(memory.len == layout.size());
    assert(subject_bytes % Shared.page_bytes == 0);

    const offset = 2 * layout.frame_bytes;
    const bytes: []align(Shared.page_bytes) u8 = @alignCast(memory[offset..][0..subject_bytes]);
    const result = std.mem.bytesAsSlice(f32, bytes);

    assert(result.len >= 3 * cells_max);

    return result;
}

fn serve_loop(server: *Server, reader: *std.Io.Reader, output: *std.Io.File.Writer) !void {
    assert(server.shared.memory.len == server.layout.size());
    assert(server.layout.frame_bytes > 0);

    var requests: u64 = 0;

    while (requests < requests_max) : (requests += 1) {
        var message: ToGPU = undefined;

        channel.receive(ToGPU, reader, &message) catch |err| switch (err) {
            error.EndOfStream => return,
            else => return err,
        };

        const busy = server.handle(&message) catch |err| {
            _ = try answer_send(output, &failure_of(err));

            return;
        };

        if (!try answer_send(output, &.{ .done = .{ .busy_microseconds = busy } })) return;
    }
}

fn answer_send(output: *std.Io.File.Writer, answer: *const FromGPU) !bool {
    assert(output.interface.buffer.len == buffer_bytes);
    assert(@backingInt(answer.*) < @typeInfo(FromGPU).@"union".field_names.len);

    channel.send(FromGPU, &output.interface, answer) catch |err| {
        const cause = output.err orelse return err;

        switch (cause) {
            error.BrokenPipe => return false,
            else => return err,
        }
    };

    return true;
}

fn failure_of(err: anyerror) FromGPU {
    assert(@errorName(err).len > 0);
    assert(reason_bytes_max >= 16);

    const name = @errorName(err);
    var reason: Reason = .empty;

    reason.set(name[0..@min(name.len, reason_bytes_max)]) catch |overflow| switch (overflow) {
        error.Overflow => unreachable,
    };

    return .{ .failed = reason };
}

const testing = std.testing;

test "an answer reaches a parent that reads, and a parent that has gone ends the loop quietly" {
    const open = try platform.Native.pipe_open();
    defer platform.Native.descriptor_close(open[0]);
    defer platform.Native.descriptor_close(open[1]);

    var buffer: [buffer_bytes]u8 = undefined;
    const writing: std.Io.File = .{ .handle = open[1], .flags = .{ .nonblocking = false } };
    var output = writing.writerStreaming(testing.io, &buffer);
    const answer: FromGPU = .{ .done = .{ .busy_microseconds = 1234 } };

    try testing.expect(try answer_send(&output, &answer));

    var reading_buffer: [buffer_bytes]u8 = undefined;
    const reading: std.Io.File = .{ .handle = open[0], .flags = .{ .nonblocking = false } };
    var input = reading.readerStreaming(testing.io, &reading_buffer);
    var received: FromGPU = undefined;

    try channel.receive(FromGPU, &input.interface, &received);
    try testing.expectEqual(@as(u32, 1234), received.done.busy_microseconds);

    const closed = try platform.Native.pipe_open();
    defer platform.Native.descriptor_close(closed[1]);

    platform.Native.descriptor_close(closed[0]);

    const orphaned: std.Io.File = .{ .handle = closed[1], .flags = .{ .nonblocking = false } };
    var gone = orphaned.writerStreaming(testing.io, &buffer);

    try testing.expect(!try answer_send(&gone, &answer));
}
