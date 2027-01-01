const std = @import("std");

const bounded = @import("bounded");

const channel = @import("../../channel.zig");
const child_module = @import("../../child.zig");
const engine = @import("../../engine.zig");
const platform = @import("../../platform.zig");

const Clip = @import("clip.zig");

const Allocator = std.mem.Allocator;
const Conditioning = engine.Conversion.Conditioning;
const Conversion = engine.Conversion;
const LogMel = engine.Conversion.LogMel;
const Shared = platform.Native.Shared;
const assert = std.debug.assert;
const descriptor_valid = platform.interface.descriptor_valid;
const log = std.log.scoped(.audio);
const testing = std.testing;

const Process = @This();

cancel: *const std.atomic.Value(bool),
child: std.process.Child,
failed: bool,
input: std.Io.File.Reader,
input_buffer: [buffer_bytes]u8,
io: std.Io,
output: std.Io.File.Writer,
output_buffer: [buffer_bytes]u8,
shared: Shared,

pub const Error = error{
    VoiceCancelled,
    VoiceFailed,
    VoiceTimeout,
    VoiceUnavailable,
};

pub const Path = bounded.BufferType(path_bytes_max);
pub const Reason = bounded.BufferType(reason_bytes_max);

pub const Options = struct {
    cancel: *const std.atomic.Value(bool),
    io: std.Io,
    model_path: []const u8,
    parts: u32,
    program: []const u8,
};

pub const Start = struct {
    descriptor: u64,
    model: Path,
    parts: u32,
    size: u64,
};

pub const ToVoice = union(enum) {
    clip: Path,
    start: Start,
    step,
};

pub const FromVoice = union(enum) {
    clip: Outcome,
    done: Done,
    failed: Reason,
    ready: Ready,
};

pub const Done = struct {
    busy_microseconds: u32,
};

pub const Ready = struct {
    capability: u32,
    step_microseconds: u32,
};

pub const Outcome = enum(u8) {
    clip_short,
    clip_unreadable,
    loaded,
};

const Front = struct {
    log_mel: LogMel,
    mels: [LogMel.mels * LogMel.frames]f32,
    outputs: [Conversion.Decoder.outputs_padded * kept_samples]f32,
    workspace: LogMel.Workspace,
};

const Clipping = struct {
    clip: Clip,
    loaded: bool,
    result: Conditioning.Result,
    workspace: Conditioning.Workspace,
};

const Server = struct {
    allocator: Allocator,
    clip_memory: []align(page_bytes) u8,
    clipping: Clipping,
    conditioning: Conditioning,
    conversion: Conversion,
    device: engine.Device,
    front: Front,
    host: engine.Host,
    io: std.Io,
    parts: u32,
    shared: Shared,
    timer: engine.Device.Timer,

    fn init(server: *Server, allocator: Allocator, start: *const Start) !void {
        assert(start.model.count() > 0);
        assert(start.parts >= 1);

        if (start.size != shared_bytes) return error.LayoutMismatch;

        server.allocator = allocator;
        server.clipping.loaded = false;
        server.parts = start.parts;

        const descriptor = platform.interface.descriptor_decode(start.descriptor);

        try server.shared.open(descriptor, start.size);
        errdefer server.shared.deinit();

        try server.networks_load(start.model.slice());
        errdefer server.conditioning.deinit(allocator);
        errdefer server.conversion.deinit(allocator);

        try server.clip_memory_reserve();
        errdefer allocator.rawFree(server.clip_memory, page_alignment, @returnAddress());

        const options: engine.Device.Options = .{
            .io = server.io,
            .parts = 1,
            .precision = .single,
        };

        try server.device.init(allocator, server.conversion.executable(), options);
        errdefer server.device.deinit(allocator);

        server.conversion.weights_release(allocator);
        server.front.log_mel.init();
        server.timer = try server.device.timer_create();
    }

    fn deinit(server: *Server) void {
        assert(server.shared.memory.len == shared_bytes);
        assert(server.conversion.operations.count > 0);

        server.device.timer_destroy(server.timer);
        server.device.deinit(server.allocator);
        server.allocator.rawFree(server.clip_memory, page_alignment, @returnAddress());
        server.conditioning.deinit(server.allocator);
        server.conversion.deinit(server.allocator);
        server.shared.deinit();
    }

    fn networks_load(server: *Server, path: []const u8) !void {
        assert(path.len > 0);
        assert(path.len <= path_bytes_max);

        const allocator = server.allocator;
        const file = try std.Io.Dir.cwd().openFile(server.io, path, open_options);
        defer file.close(server.io);

        const buffer = try allocator.alloc(u8, engine.Checkpoint.file_buffer_bytes_min);
        defer allocator.free(buffer);

        const checkpoint = try allocator.create(engine.Checkpoint);
        defer allocator.destroy(checkpoint);

        try checkpoint.init(allocator);
        defer checkpoint.deinit(allocator);

        try checkpoint.parse_file(file, server.io, buffer);

        const source: Conversion.Source = .{ .buffer = buffer, .checkpoint = checkpoint };

        try server.conversion.init(allocator, source);
        errdefer server.conversion.deinit(allocator);

        try server.conditioning.init(allocator, source);
    }

    fn clip_memory_reserve(server: *Server) Allocator.Error!void {
        assert(server.parts >= 1);
        assert(server.parts <= engine.Workers.parts_max);

        const conditioning = &server.conditioning;

        conditioning.emit(Conditioning.samples_max);

        const bytes = engine.Host.memory_bytes(&conditioning.executable(), server.parts);
        const length: usize = @intCast(bytes);

        const memory = server.allocator.rawAlloc(length, page_alignment, @returnAddress()) orelse {
            return error.OutOfMemory;
        };

        server.clip_memory = @alignCast(memory[0..length]);
    }

    fn warm(server: *Server) !u32 {
        assert(server.conversion.operations.count > 0);
        assert(warm_runs % 2 == 1);

        var timings: [warm_runs]u32 = undefined;

        try server.device.run(server.conversion.operations.slice());
        try server.device.synchronize();

        for (&timings) |*timing| timing.* = try server.timed_run();

        std.mem.sortUnstable(u32, &timings, {}, std.sort.asc(u32));

        return timings[@divFloor(warm_runs, 2)];
    }

    fn timed_run(server: *Server) !u32 {
        assert(server.conversion.operations.count > 0);
        assert(busy_max > 0);

        try server.device.timer_start(server.timer);
        try server.device.run(server.conversion.operations.slice());
        try server.device.timer_stop(server.timer);

        const milliseconds = try server.device.timer_elapsed(server.timer);
        const limit: f32 = @floatFromInt(busy_max);
        const microseconds = @round(std.math.clamp(milliseconds * 1000, 0, limit));
        const result: u32 = @intFromFloat(microseconds);

        assert(result <= busy_max);

        return result;
    }

    fn clip_load(server: *Server, path: []const u8) !Outcome {
        assert(path.len > 0);
        assert(path.len <= path_bytes_max);

        const clipping = &server.clipping;

        clipping.loaded = false;

        switch (clip_read(server.io, &clipping.clip, path)) {
            .clip_short => return .clip_short,
            .clip_unreadable => return .clip_unreadable,
            .loaded => {},
        }

        try server.conditioned_run(clipping.clip.slice());

        const frames = clipping.result.lengths.spectrogram_frames;

        server.conversion.emit(frames);
        try server.conversion.clip_load(engine.Device, &server.device, &clipping.result);
        clipping.loaded = true;

        return .loaded;
    }

    fn conditioned_run(server: *Server, samples: []const f64) !void {
        assert(samples.len >= Conditioning.samples_min);
        assert(samples.len <= Conditioning.samples_max);

        const conditioning = &server.conditioning;
        const clipping = &server.clipping;

        conditioning.emit(@intCast(samples.len));

        const host: *engine.Host = &server.host;
        const options: engine.Host.Options = .{ .io = server.io, .parts = server.parts };
        var fixed: std.heap.FixedBufferAllocator = .init(server.clip_memory);
        const allocator = fixed.allocator();

        defer platform.Native.memory_discard(server.clip_memory);

        try host.init(allocator, conditioning.executable(), options);
        defer host.deinit(allocator);

        try conditioning.run(engine.Host, host, samples, &clipping.workspace, &clipping.result);
    }

    fn step_run(server: *Server) !u32 {
        assert(server.shared.memory.len == shared_bytes);
        assert(server.conversion.operations.count > 0);

        if (!server.clipping.loaded) return error.ClipMissing;

        const regions = server.conversion.regions;
        const front = &server.front;
        const samples = window_of(server.shared.memory);

        front.log_mel.compute(samples, &front.workspace, &front.mels);

        try server.device.write(regions.log_mel, &front.mels);
        try server.device.write(regions.window, samples);

        const busy = try server.timed_run();

        try server.device.read(server.conversion.decoder.layout.output, &front.outputs);
        @memcpy(kept_of(server.shared.memory), front.outputs[0..kept_samples]);

        return busy;
    }

    fn handle(server: *Server, message: *const ToVoice) !FromVoice {
        assert(server.shared.memory.len == shared_bytes);
        assert(server.conversion.operations.count > 0);

        switch (message.*) {
            .clip => |*path| return .{ .clip = try server.clip_load(path.slice()) },
            .start => return error.StartRepeated,
            .step => {
                const busy = try server.step_run();

                return .{ .done = .{ .busy_microseconds = busy } };
            },
        }
    }
};

pub const Storage = struct {
    input_buffer: [buffer_bytes]u8,
    output_buffer: [buffer_bytes]u8,
    server: Server,
};

pub const argument = "--voice";
pub const busy_max: u32 = 1_000_000;
pub const kept_samples: u32 = Conversion.Decoder.kept_samples;
pub const path_bytes_max: u32 = 1024;
pub const window_samples: u32 = LogMel.samples_count;
const answer_timeout_ms: i32 = 2000;
const buffer_bytes: u32 = 4096;
const clip_timeout_ms: i32 = 120_000;
const kept_bytes = std.mem.alignForward(u64, kept_samples * @sizeOf(f32), Shared.page_bytes);
const open_options: std.Io.Dir.OpenFileOptions = .{ .mode = .read_only };
const page_alignment: std.mem.Alignment = .fromByteUnits(page_bytes);
const page_bytes = std.heap.page_size_min;
const reason_bytes_max: u32 = 64;
const requests_max: u64 = 1 << 48;
const shared_bytes = window_bytes + kept_bytes;
const slice_ms: i32 = 50;
const start_timeout_ms: i32 = 600_000;
const warm_runs: u32 = 5;
const window_bytes = std.mem.alignForward(u64, window_samples * @sizeOf(f32), Shared.page_bytes);

comptime {
    assert(@sizeOf(ToVoice) <= buffer_bytes);
    assert(@sizeOf(FromVoice) <= buffer_bytes);
    assert(buffer_bytes >= Clip.reader_buffer_bytes_min);
    assert(answer_timeout_ms > slice_ms);
    assert(clip_timeout_ms > answer_timeout_ms);
    assert(start_timeout_ms > clip_timeout_ms);
}

pub fn main(storage: *Storage, io: std.Io, allocator: Allocator) !void {
    assert(argument.len > 2);
    assert(buffer_bytes > 0);

    const server = &storage.server;
    var input = std.Io.File.stdin().readerStreaming(io, &storage.input_buffer);
    var output = std.Io.File.stdout().writerStreaming(io, &storage.output_buffer);
    var message: ToVoice = undefined;

    try channel.receive(ToVoice, &input.interface, &message);

    if (message != .start) return error.StartMissing;

    server.io = io;

    server.init(allocator, &message.start) catch |err| {
        _ = try answer_send(&output, &failure_of(err));

        return;
    };

    defer server.deinit();

    const step_microseconds = server.warm() catch |err| {
        _ = try answer_send(&output, &failure_of(err));

        return;
    };

    const ready: Ready = .{
        .capability = server.device.capability,
        .step_microseconds = step_microseconds,
    };

    if (!try answer_send(&output, &.{ .ready = ready })) return;

    try serve_loop(server, &input.interface, &output);
}

pub fn init(process: *Process, options: *const Options) Error!Ready {
    assert(options.model_path.len > 0);
    assert(options.parts >= 1);

    if (options.model_path.len > path_bytes_max) return error.VoiceUnavailable;

    process.cancel = options.cancel;
    process.failed = false;
    process.io = options.io;

    process.shared.create("rigby-voice", shared_bytes) catch return error.VoiceUnavailable;
    errdefer process.shared.deinit();

    try process.spawn(options.program);
    errdefer process.reap();

    var model: Path = .empty;

    model.set(options.model_path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    const start: Start = .{
        .descriptor = platform.interface.descriptor_encode(process.shared.descriptor),
        .model = model,
        .parts = options.parts,
        .size = shared_bytes,
    };

    try process.send(&.{ .start = start });

    const answer = try process.answer_receive(start_timeout_ms);

    if (answer != .ready) return process.unexpected(answer);

    return answer.ready;
}

pub fn deinit(process: *Process) void {
    assert(descriptor_valid(process.shared.descriptor));
    assert(process.shared.memory.len == shared_bytes);

    process.reap();
    process.shared.deinit();
}

pub fn clip_load(process: *Process, path: []const u8) Error!Outcome {
    assert(path.len > 0);
    assert(process.child.stdin != null);

    var clip: Path = .empty;

    clip.set(path) catch |err| switch (err) {
        error.Overflow => return .clip_unreadable,
    };

    try process.send(&.{ .clip = clip });

    const answer = try process.answer_receive(clip_timeout_ms);

    return switch (answer) {
        .clip => |outcome| outcome,
        .done, .failed, .ready => process.unexpected(answer),
    };
}

pub fn step(process: *Process) Error!u32 {
    assert(process.child.stdin != null);
    assert(process.shared.memory.len == shared_bytes);

    try process.send(&.step);

    const answer = try process.answer_receive(answer_timeout_ms);

    if (answer != .done) return process.unexpected(answer);

    const result = @min(answer.done.busy_microseconds, busy_max);

    assert(result <= busy_max);

    return result;
}

pub fn window(process: *const Process) *[window_samples]f32 {
    assert(process.shared.memory.len == shared_bytes);
    assert(window_bytes >= window_samples * @sizeOf(f32));

    return window_of(process.shared.memory);
}

pub fn kept(process: *const Process) *const [kept_samples]f32 {
    assert(process.shared.memory.len == shared_bytes);
    assert(kept_bytes >= kept_samples * @sizeOf(f32));

    return kept_of(process.shared.memory);
}

fn window_of(memory: []align(Shared.page_bytes) u8) *[window_samples]f32 {
    assert(memory.len == shared_bytes);
    assert(window_bytes % Shared.page_bytes == 0);

    const bytes: []align(Shared.page_bytes) u8 = memory[0..window_bytes];

    return std.mem.bytesAsSlice(f32, bytes)[0..window_samples];
}

fn kept_of(memory: []align(Shared.page_bytes) u8) *[kept_samples]f32 {
    assert(memory.len == shared_bytes);
    assert(kept_bytes % Shared.page_bytes == 0);

    const bytes: []align(Shared.page_bytes) u8 = @alignCast(memory[window_bytes..][0..kept_bytes]);

    return std.mem.bytesAsSlice(f32, bytes)[0..kept_samples];
}

fn spawn(process: *Process, program: []const u8) Error!void {
    assert(descriptor_valid(process.shared.descriptor));
    assert(program.len > 0);

    const argv = [_][]const u8{ program, argument };

    const shared_file: std.Io.File = .{
        .flags = .{ .nonblocking = false },
        .handle = process.shared.descriptor,
    };

    process.child = child_module.spawn(process.io, &.{
        .argv = &argv,
        .inherit_files = &.{shared_file},
        .stderr = .inherit,
        .stdin = .pipe,
        .stdout = .pipe,
    }) catch return error.VoiceUnavailable;

    process.input = process.child.stdout.?.readerStreaming(process.io, &process.input_buffer);
    process.output = process.child.stdin.?.writerStreaming(process.io, &process.output_buffer);
}

fn reap(process: *Process) void {
    assert(process.child.stdin != null);
    assert(process.child.stdout != null);

    if (process.failed) process.kill();

    process.child.stdin.?.close(process.io);
    process.child.stdin = null;

    _ = child_module.reap(&process.child, process.io) catch |err| {
        log.warn("the voice process was not reaped: {t}", .{err});
    };
}

fn kill(process: *const Process) void {
    assert(process.failed);
    assert(process.child.id != null);

    const descriptor = platform.Native.process_open(process.child.id.?) catch |err| {
        return log.warn("the voice process could not be stopped: {t}", .{err});
    };

    defer platform.Native.descriptor_close(descriptor);

    platform.Native.process_stop(descriptor);
}

fn send(process: *Process, message: *const ToVoice) Error!void {
    assert(process.child.stdin != null);
    assert(@backingInt(message.*) < @typeInfo(ToVoice).@"union".field_names.len);

    if (process.failed) return error.VoiceFailed;

    channel.send(ToVoice, &process.output.interface, message) catch {
        process.failed = true;

        return error.VoiceFailed;
    };
}

fn answer_receive(process: *Process, timeout_ms: i32) Error!FromVoice {
    assert(process.child.stdout != null);
    assert(timeout_ms > slice_ms);

    errdefer process.failed = true;

    try process.answer_wait(timeout_ms);

    var answer: FromVoice = undefined;

    channel.receive(FromVoice, &process.input.interface, &answer) catch return error.VoiceFailed;

    if (answer == .failed) {
        log.warn("the voice process failed: {s}", .{answer.failed.slice()});

        return error.VoiceFailed;
    }

    return answer;
}

fn answer_wait(process: *const Process, timeout_ms: i32) Error!void {
    assert(process.child.stdout != null);
    assert(timeout_ms > slice_ms);

    if (process.input.interface.bufferedLen() > 0) return;

    const descriptor = process.child.stdout.?.handle;
    var waited: i32 = 0;

    while (waited < timeout_ms) : (waited += slice_ms) {
        if (process.cancel.load(.acquire)) return error.VoiceCancelled;

        const readable = platform.Native.readable_wait(descriptor, slice_ms) catch {
            return error.VoiceFailed;
        };

        if (readable) return;
    }

    log.warn("the voice process gave no answer within {d} ms", .{timeout_ms});

    return error.VoiceTimeout;
}

fn unexpected(process: *Process, answer: FromVoice) Error {
    assert(process.child.stdin != null);
    assert(answer != .failed);

    process.failed = true;
    log.warn("the voice process answered out of turn: {t}", .{answer});

    return error.VoiceFailed;
}

fn serve_loop(server: *Server, reader: *std.Io.Reader, output: *std.Io.File.Writer) !void {
    assert(server.shared.memory.len == shared_bytes);
    assert(requests_max > 0);

    var requests: u64 = 0;

    while (requests < requests_max) : (requests += 1) {
        var message: ToVoice = undefined;

        channel.receive(ToVoice, reader, &message) catch |err| switch (err) {
            error.EndOfStream => return,
            else => return err,
        };

        const answer = server.handle(&message) catch |err| {
            _ = try answer_send(output, &failure_of(err));

            return;
        };

        if (!try answer_send(output, &answer)) return;
    }
}

fn answer_send(output: *std.Io.File.Writer, answer: *const FromVoice) !bool {
    assert(output.interface.buffer.len == buffer_bytes);
    assert(@backingInt(answer.*) < @typeInfo(FromVoice).@"union".field_names.len);

    channel.send(FromVoice, &output.interface, answer) catch |err| {
        const cause = output.err orelse return err;

        switch (cause) {
            error.BrokenPipe => return false,
            else => return err,
        }
    };

    return true;
}

fn clip_read(io: std.Io, clip: *Clip, path: []const u8) Outcome {
    assert(path.len > 0);
    assert(path.len <= path_bytes_max);

    const file = std.Io.Dir.cwd().openFile(io, path, open_options) catch |err| {
        log.warn("the voice clip {s} could not be used: {t}", .{ path, err });

        return .clip_unreadable;
    };

    defer file.close(io);

    var buffer: [buffer_bytes]u8 = undefined;
    var reader = file.reader(io, &buffer);

    clip.decode(&reader.interface) catch |err| switch (err) {
        error.ClipShort => return .clip_short,
        error.ClipMalformed, error.ClipUnsupported, error.ReadFailed => {
            log.warn("the voice clip {s} could not be used: {t}", .{ path, err });

            return .clip_unreadable;
        },
    };

    return .loaded;
}

fn failure_of(err: anyerror) FromVoice {
    assert(@errorName(err).len > 0);
    assert(reason_bytes_max >= 16);

    const name = @errorName(err);
    var reason: Reason = .empty;

    reason.set(name[0..@min(name.len, reason_bytes_max)]) catch |overflow| switch (overflow) {
        error.Overflow => unreachable,
    };

    return .{ .failed = reason };
}

test "a clip that is missing, unsupported, or short is refused before the GPU sees it" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    const Case = struct {
        outcome: Outcome,
        path: []const u8,
    };

    const cases = [_]Case{
        .{ .outcome = .clip_unreadable, .path = "src/audio/converter/fixtures/missing.wav" },
        .{ .outcome = .clip_unreadable, .path = "src/audio/converter/fixtures/adpcm.wav" },
        .{ .outcome = .clip_short, .path = "src/audio/converter/fixtures/pcm16.wav" },
        .{ .outcome = .loaded, .path = "src/engine/fixtures/conversion/clip.wav" },
    };

    const clip = try testing.allocator.create(Clip);
    defer testing.allocator.destroy(clip);

    for (cases) |case| {
        try testing.expectEqual(case.outcome, clip_read(testing.io, clip, case.path));
    }

    try testing.expect(clip.slice().len >= Clip.samples_min);
}
