const std = @import("std");

const Histogram = @import("histogram.zig");
const jpeg = @import("jpeg.zig");
const nv12 = @import("nv12.zig");
const platform = @import("platform.zig");
const Preview = @import("preview.zig");
const Shutter = @import("shutter.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.pipeline);

const interface = platform.interface;

const Allocator = std.mem.Allocator;
const Device = interface.Device;
const DeviceError = interface.DeviceError;
const Devices = interface.Devices;
const Frame = interface.Frame;
const Interval = interface.Interval;
const Kind = interface.Kind;
const Mode = interface.Mode;
const Modes = interface.Modes;
const PlatformError = interface.PlatformError;
const Requests = interface.Requests;
const Write = interface.Write;

pub const SetupError = error{
    CameraMissing,
    LoopbackMissing,
    ModeUnsupported,
};

pub const Error = DeviceError || PlatformError || SetupError;

pub const Counters = struct {
    camera_starts: u64,
    camera_stops: u64,
    frames_ahead: u64,
    frames_dropped: u64,
    frames_processed: u64,
    frames_repeated: u64,
    frames_skipped: u64,
    frames_still: u64,
    frames_taken: u64,
    frames_written: u64,
};

pub const State = enum {
    idle,
    streaming,
};

pub const Timings = struct {
    decode: Histogram,
    deliver: Histogram,
    process: Histogram,

    pub const empty: Timings = .{ .decode = .empty, .deliver = .empty, .process = .empty };
};

pub const Status = enum {
    restart,
    running,
    shutdown,
};

pub const Observed = struct {
    consumers: std.atomic.Value(u32),
    delivered: std.atomic.Value(u64),
    state: std.atomic.Value(u8),
    still: std.atomic.Value(bool),

    pub const initial: Observed = .{
        .consumers = .init(0),
        .delivered = .init(0),
        .state = .init(0),
        .still = .init(false),
    };

    pub fn state_get(observed: *const Observed) State {
        const value = observed.state.load(.acquire);

        assert(value <= @backingInt(State.streaming));

        return @fromBackingInt(@as(u1, @intCast(value)));
    }
};

pub const Extent = struct {
    height: u32,
    width: u32,
};

pub const CameraChoice = struct {
    name: []const u8,
    output: ?*const Device,
};

pub const Contest = struct {
    candidate: *const Mode,
    incumbent: *const Mode,
    target: Extent,
};

pub const Repetition = enum {
    new,
    repeated,
    still,
};

pub const Still = struct {
    digest: u64,
    run: u32,
    shown: bool,

    pub const initial: Still = .{ .digest = 0, .run = 0, .shown = false };

    pub fn observe(still: *Still, frame: *const Frame) Repetition {
        assert(still.run <= still_frames_min);
        assert(frame.skipped < interface.buffer_count_max);

        if (frame.bytes.len == 0) {
            still.digest = 0;
            still.run = 0;

            return .new;
        }

        const digest = std.hash.XxHash3.hash(0, frame.bytes);
        const repeated = still.run > 0 and digest == still.digest;
        const run = if (repeated) still.run + 1 + frame.skipped else 1;

        still.digest = digest;
        still.run = @min(run, still_frames_min);

        assert(still.run >= 1);
        assert(still.run <= still_frames_min);

        if (still.run == still_frames_min) return .still;
        if (still.run > 1) return .repeated;

        return .new;
    }
};

const IntervalContest = struct {
    candidate: *const Interval,
    incumbent: *const Interval,
};

pub const ahead_chain_max: u32 = 8;
pub const consumer_events_drain_max: u32 = 16;
pub const frame_rate_target: u32 = 30;
pub const options_bytes_max: u32 = 128;
pub const output_name_default = "rigby";
pub const output_alignment: std.mem.Alignment = .fromByteUnits(std.heap.page_size_min);
pub const placeholder_fill = interface.packed_black_fill;
pub const step_count_max: u64 = 1 << 48;
pub const still_frames_min: u32 = 8;
pub const target_default: Extent = .{ .height = 720, .width = 1280 };
const buffers_count: u32 = 3;
const frame_bytes_max: u32 = interface.frame_width_max * interface.frame_height_max *
    interface.packed_bytes_per_pixel;

const memory_bytes: u32 = buffers_count * frame_bytes_max;
const rate_tolerance_per_mille: u32 = 2;

comptime {
    assert(ahead_chain_max >= 2);
    assert(consumer_events_drain_max > 0);
    assert(frame_rate_target > 0);
    assert(memory_bytes % output_alignment.toByteUnits() == 0);
    assert(rate_tolerance_per_mille < 1000);
    assert(step_count_max > 0);
    assert(still_frames_min >= 2);
    assert(still_frames_min <= frame_rate_target);
    assert(target_default.width % 2 == 0);
}

pub fn PipelineType(comptime Platform: type, comptime Processor: type) type {
    return struct {
        ahead: ?Ahead,
        camera: Device,
        consumers: u32,
        counters: Counters,
        decoded: []u8,
        decoder: jpeg.Decoder,
        devices: Devices,
        effects_open: bool,
        io: std.Io,
        loopback: Device,
        memory: []align(output_alignment.toByteUnits()) u8,
        mode: Mode,
        modes: Modes,
        observed: Observed,
        output: []u8,
        platform: Platform,
        preview: ?*Preview,
        preview_active: bool,
        processor: *Processor,
        processor_failed: bool,
        restart_pending: bool,
        shutter_frame: []u8,
        state: State,
        still: Still,
        timings: Timings,

        const Pipeline = @This();

        const Ahead = struct {
            decoded: bool,
            frame: Frame,
            repetition: Repetition,
            start: std.Io.Timestamp,
        };

        const Delivery = struct {
            ahead: bool,
            picture: []const u8,
            still: bool,
        };

        pub const Options = struct {
            camera: []const u8,
            io: std.Io,
            output: []const u8,
            platform: Platform.Options,
            preview: ?*Preview,
            processor: *Processor,
            shutter: ?*Shutter,
            target: Extent,
        };

        pub fn init(pipeline: *Pipeline, allocator: Allocator) Allocator.Error!void {
            const memory = allocator.rawAlloc(
                memory_bytes,
                output_alignment,
                @returnAddress(),
            ) orelse {
                return error.OutOfMemory;
            };

            assert(output_alignment.check(@intFromPtr(memory)));

            pipeline.memory = @alignCast(memory[0..memory_bytes]);
        }

        pub fn deinit(pipeline: *Pipeline, allocator: Allocator) void {
            assert(pipeline.memory.len == memory_bytes);
            assert(output_alignment.check(@intFromPtr(pipeline.memory.ptr)));

            allocator.rawFree(pipeline.memory, output_alignment, @returnAddress());
        }

        pub fn open(pipeline: *Pipeline, options: *const Options) Error!void {
            assert(@sizeOf(Options) <= options_bytes_max);
            assert(options.target.width % 2 == 0);

            errdefer platform.Native.memory_discard(pipeline.memory);

            try pipeline.platform.init(&options.platform);
            errdefer pipeline.platform.deinit();

            pipeline.ahead = null;
            pipeline.consumers = 0;
            pipeline.counters = std.mem.zeroes(Counters);
            pipeline.devices = .empty;
            pipeline.effects_open = false;
            pipeline.io = options.io;
            pipeline.modes = .empty;
            pipeline.observed = .initial;
            pipeline.preview = options.preview;
            pipeline.preview_active = false;
            pipeline.processor = options.processor;
            pipeline.processor_failed = false;
            pipeline.restart_pending = false;
            pipeline.state = .idle;
            pipeline.still = .initial;
            pipeline.timings = .empty;

            pipeline.observe();
            pipeline.platform.devices_discover(&pipeline.devices);

            const output = output_choose(&pipeline.devices, options.output);
            const choice: CameraChoice = .{ .name = options.camera, .output = output };
            const chosen = camera_choose(&pipeline.devices, &choice);
            const camera = chosen orelse return error.CameraMissing;
            const loopback = output orelse return error.LoopbackMissing;

            pipeline.camera = camera.*;
            pipeline.loopback = loopback.*;

            try pipeline.platform.camera_open(&camera.path);
            errdefer pipeline.platform.camera_close();

            try pipeline.platform.camera_modes(&pipeline.modes);

            const target = options.target;

            pipeline.mode = mode_choose(
                &pipeline.modes,
                target,
            ) orelse return error.ModeUnsupported;

            pipeline.buffers_split();
            pipeline.shutter_prepare(options.shutter);

            try pipeline.platform.loopback_open(&loopback.path);
            errdefer pipeline.platform.loopback_close();

            try pipeline.loopback_prepare();

            pipeline.route_log();

            assert(pipeline.state == .idle);
            assert(pipeline.output.len >= interface.packed_bytes(&pipeline.mode));
        }

        fn route_log(pipeline: *const Pipeline) void {
            assert(pipeline.loopback.kind == .loopback);

            if (pipeline.camera.kind == .loopback) assert(pipeline.camera.capture);

            log.info("{s} at {s} feeds {s} at {s} with {d}x{d} {t} frames", .{
                pipeline.camera.name.slice(),
                pipeline.camera.path.slice(),
                pipeline.loopback.name.slice(),
                pipeline.loopback.path.slice(),
                pipeline.mode.width,
                pipeline.mode.height,
                pipeline.mode.format,
            });
        }

        pub fn close(pipeline: *Pipeline) void {
            assert(pipeline.output.len > 0);

            pipeline.invariants_check();

            if (pipeline.state == .streaming) pipeline.camera_release();

            pipeline.platform.loopback_close();
            pipeline.platform.camera_close();
            pipeline.platform.deinit();
            platform.Native.memory_discard(pipeline.memory);

            assert(pipeline.state == .idle);
            assert(!pipeline.effects_open);
        }

        fn camera_release(pipeline: *Pipeline) void {
            assert(pipeline.state == .streaming);
            assert(pipeline.ahead == null);

            pipeline.camera_stop();

            pipeline.placeholder_write() catch |err| {
                log.warn("the black frame did not reach the loopback device: {t}", .{err});
            };
        }

        pub fn run(pipeline: *Pipeline) Error!Status {
            assert(pipeline.state == .idle);
            assert(pipeline.output.len > 0);

            var steps: u64 = 0;

            while (steps < step_count_max) : (steps += 1) {
                const status = try pipeline.step();

                switch (status) {
                    .running => {},
                    .restart, .shutdown => {
                        pipeline.invariants_check();

                        return status;
                    },
                }
            }

            unreachable;
        }

        pub fn step(pipeline: *Pipeline) Error!Status {
            assert(pipeline.output.len > 0);

            pipeline.invariants_check();

            const ready = try pipeline.platform.wait();

            if (ready.control) {
                const requests = pipeline.platform.control_take();

                if (requests.stop) return .shutdown;

                try pipeline.control_apply(requests);
            }

            if (ready.consumers) try pipeline.consumers_update();
            if (ready.frame) try pipeline.frame_forward();
            if (pipeline.restart_due()) return .restart;

            pipeline.invariants_check();

            return .running;
        }

        fn control_apply(pipeline: *Pipeline, requests: Requests) Error!void {
            assert(!requests.stop);
            assert(requests.padding == 0);

            if (requests.update) pipeline.processor_update();
            if (requests.reconfigure) pipeline.restart_pending = true;
            if (requests.preview) try pipeline.demand_apply();
        }

        fn processor_update(pipeline: *Pipeline) void {
            assert(pipeline.output.len > 0);

            pipeline.processor.update();

            if (pipeline.state != .streaming) return;

            const active = pipeline.processor.active();

            if (active == pipeline.effects_open) return;

            if (active) {
                pipeline.effects_start();
            } else {
                pipeline.processor.close();
                pipeline.effects_open = false;
            }

            if (pipeline.effects_open) assert(active);
        }

        fn restart_due(pipeline: *const Pipeline) bool {
            assert(pipeline.output.len > 0);

            if (!pipeline.restart_pending) return false;

            return pipeline.consumers == 0;
        }

        fn demanded(pipeline: *const Pipeline) bool {
            assert(pipeline.output.len > 0);

            if (pipeline.consumers > 0) return true;

            const preview = pipeline.preview orelse return false;

            return preview.wanted();
        }

        fn demand_apply(pipeline: *Pipeline) Error!void {
            assert(pipeline.output.len > 0);

            pipeline.preview_settle();

            switch (pipeline.state) {
                .idle => if (pipeline.demanded()) try pipeline.camera_start(),
                .streaming => if (!pipeline.demanded()) try pipeline.session_end(),
            }

            pipeline.observe();

            if (pipeline.state == .streaming) assert(pipeline.demanded());
        }

        fn preview_settle(pipeline: *Pipeline) void {
            assert(pipeline.output.len > 0);

            const preview = pipeline.preview orelse return;
            const wanted = preview.wanted();

            if (pipeline.preview_active) {
                if (!wanted) pipeline.platform.memory_remove(preview.slots_memory());
            }

            pipeline.preview_active = wanted;

            assert(pipeline.preview_active == preview.wanted() or !pipeline.preview_active);
        }

        fn observe(pipeline: *Pipeline) void {
            assert(pipeline.consumers < std.math.maxInt(u32));

            pipeline.observed.consumers.store(pipeline.consumers, .release);
            pipeline.observed.state.store(@backingInt(pipeline.state), .release);

            assert(pipeline.observed.state_get() == pipeline.state);
        }

        fn loopback_prepare(pipeline: *Pipeline) Error!void {
            assert(pipeline.state == .idle);
            assert(pipeline.output.len > 0);

            const output = output_mode(&pipeline.mode);

            try pipeline.platform.loopback_configure(&output);
            try pipeline.placeholder_write();
            try pipeline.platform.loopback_watch();
        }

        fn placeholder_write(pipeline: *Pipeline) DeviceError!void {
            assert(pipeline.state == .idle);
            assert(pipeline.output.len >= interface.packed_bytes(&pipeline.mode));

            const placeholder = pipeline.output[0..interface.packed_bytes(&pipeline.mode)];

            placeholder_fill(placeholder);

            switch (try pipeline.platform.loopback_write(placeholder)) {
                .dropped => log.warn("the loopback device refused the placeholder frame", .{}),
                .written => {},
            }
        }

        fn buffers_split(pipeline: *Pipeline) void {
            assert(pipeline.modes.count > 0);
            assert(pipeline.memory.len == memory_bytes);

            const bytes = output_bytes_max(&pipeline.modes);

            pipeline.output = pipeline.memory[0..bytes];
            pipeline.decoded = pipeline.memory[bytes..][0..bytes];
            pipeline.shutter_frame = pipeline.memory[2 * bytes ..][0..bytes];

            assert(pipeline.output.len >= interface.packed_bytes(&pipeline.mode));
        }

        fn shutter_prepare(pipeline: *Pipeline, shutter: ?*Shutter) void {
            assert(pipeline.state == .idle);
            assert(pipeline.shutter_frame.len >= interface.packed_bytes(&pipeline.mode));

            if (shutter) |renderer| assert(renderer.pixels.len > 0);

            const target = pipeline.shutter_frame[0..interface.packed_bytes(&pipeline.mode)];

            placeholder_fill(target);

            const renderer = shutter orelse return;

            const extent: Shutter.Extent = .{
                .height = pipeline.mode.height,
                .width = pipeline.mode.width,
            };

            renderer.render(extent, target) catch |err| {
                log.warn("the frame for a closed shutter stays black: {t}", .{err});

                placeholder_fill(target);
            };
        }

        fn consumers_update(pipeline: *Pipeline) Error!void {
            var drained: u32 = 0;

            while (drained < consumer_events_drain_max) : (drained += 1) {
                switch (try pipeline.platform.loopback_consumers()) {
                    .count => |count| pipeline.consumers = count,
                    .pending => break,
                }
            }

            assert(drained <= consumer_events_drain_max);

            try pipeline.demand_apply();
        }

        fn camera_start(pipeline: *Pipeline) Error!void {
            assert(pipeline.state == .idle);
            assert(pipeline.demanded());

            try pipeline.placeholder_write();

            pipeline.platform.camera_start(&pipeline.mode) catch |err| switch (err) {
                error.DeviceBusy => {
                    log.warn("the camera is busy, so the consumer gets no frames", .{});

                    return;
                },
                else => return err,
            };

            pipeline.state = .streaming;
            pipeline.counters.camera_starts += 1;
            pipeline.still.shown = false;
            pipeline.timings = .empty;
            pipeline.observed.still.store(false, .release);
            log.info("the camera started", .{});

            pipeline.effects_start();
        }

        fn effects_start(pipeline: *Pipeline) void {
            assert(pipeline.state == .streaming);
            assert(!pipeline.effects_open);

            pipeline.processor.update();

            if (!pipeline.processor.active()) return;

            pipeline.processor.open(&pipeline.mode) catch {
                log.warn("the frames pass through without effects for this session", .{});

                return;
            };

            pipeline.effects_open = true;
        }

        fn session_end(pipeline: *Pipeline) DeviceError!void {
            assert(pipeline.state == .streaming);
            assert(!pipeline.demanded());

            pipeline.camera_stop();

            try pipeline.placeholder_write();
        }

        fn camera_stop(pipeline: *Pipeline) void {
            assert(pipeline.state == .streaming);

            if (pipeline.effects_open) {
                pipeline.processor.close();
                pipeline.effects_open = false;
            }

            pipeline.platform.camera_stop();
            pipeline.state = .idle;
            pipeline.counters.camera_stops += 1;
            log.info("the camera stopped", .{});
            timings_log(&pipeline.timings);

            assert(pipeline.counters.camera_stops == pipeline.counters.camera_starts);
        }

        fn elapsed_of(pipeline: *const Pipeline, start: std.Io.Timestamp) u32 {
            assert(start.nanoseconds >= 0);
            assert(pipeline.state == .streaming);

            const nanoseconds = start.durationTo(std.Io.Clock.awake.now(pipeline.io)).nanoseconds;

            assert(nanoseconds >= 0);

            const microseconds: u32 = @intCast(
                @min(@divTrunc(nanoseconds, std.time.ns_per_us), Histogram.value_max),
            );

            assert(microseconds <= Histogram.value_max);

            return microseconds;
        }

        fn frame_forward(pipeline: *Pipeline) Error!void {
            const counters = &pipeline.counters;

            assert(counters.frames_taken == counters.frames_written + counters.frames_dropped);
            assert(pipeline.ahead == null);

            if (pipeline.state != .streaming) return;

            const frame = switch (try pipeline.platform.camera_take()) {
                .frame => |frame| frame,
                .pending => return,
            };

            assert(frame.index < interface.buffer_count_max);
            assert(frame.skipped < interface.buffer_count_max);

            errdefer pipeline.ahead_release();

            const start = std.Io.Clock.awake.now(pipeline.io);
            const write = pipeline.frame_deliver(&frame);

            pipeline.timings.deliver.record(pipeline.elapsed_of(start));

            try pipeline.platform.camera_give(&frame);

            counters.frames_taken += 1;
            counters.frames_skipped += frame.skipped;

            try pipeline.write_count(write);
            try pipeline.ahead_forward();

            assert(pipeline.ahead == null);
        }

        fn ahead_forward(pipeline: *Pipeline) Error!void {
            assert(pipeline.state == .streaming);
            assert(!pipeline.processor_failed);

            const counters = &pipeline.counters;
            const bytes = interface.packed_bytes(&pipeline.mode);
            var chain: u32 = 1;

            while (pipeline.ahead) |ahead| : (chain += 1) {
                assert(chain < ahead_chain_max);
                assert(ahead.frame.index < interface.buffer_count_max);

                pipeline.ahead = null;

                const still = ahead.repetition == .still;
                const picture = if (still) pipeline.shutter_frame else pipeline.decoded;

                const delivery: Delivery = .{
                    .ahead = chain + 1 < ahead_chain_max,
                    .picture = picture[0..bytes],
                    .still = still,
                };

                const write = if (ahead.decoded) pipeline.picture_deliver(&delivery) else .dropped;

                pipeline.timings.deliver.record(pipeline.elapsed_of(ahead.start));

                try pipeline.platform.camera_give(&ahead.frame);

                counters.frames_taken += 1;
                counters.frames_skipped += ahead.frame.skipped;

                try pipeline.write_count(write);

                counters.frames_ahead += 1;

                if (ahead.repetition == .repeated) counters.frames_repeated += 1;
            }

            assert(chain <= ahead_chain_max);
        }

        fn ahead_release(pipeline: *Pipeline) void {
            assert(pipeline.state == .streaming);

            const ahead = pipeline.ahead orelse return;

            pipeline.ahead = null;

            pipeline.platform.camera_give(&ahead.frame) catch |err| {
                log.debug("a frame decoded ahead did not go back to the camera: {t}", .{err});
            };
        }

        fn write_count(pipeline: *Pipeline, write: DeviceError!Write) DeviceError!void {
            const counters = &pipeline.counters;

            assert(counters.frames_taken > counters.frames_written + counters.frames_dropped);

            const outcome = write catch |err| {
                counters.frames_dropped += 1;

                return err;
            };

            switch (outcome) {
                .dropped => counters.frames_dropped += 1,
                .written => {
                    counters.frames_written += 1;
                    _ = pipeline.observed.delivered.fetchAdd(1, .release);
                },
            }
        }

        fn frame_deliver(pipeline: *Pipeline, frame: *const Frame) DeviceError!Write {
            assert(pipeline.state == .streaming);
            assert(frame.index < interface.buffer_count_max);

            const bytes = interface.packed_bytes(&pipeline.mode);

            switch (pipeline.still.observe(frame)) {
                .new => {},
                .repeated => {
                    pipeline.counters.frames_repeated += 1;

                    return .dropped;
                },
                .still => {
                    const delivery: Delivery = .{
                        .ahead = true,
                        .picture = pipeline.shutter_frame[0..bytes],
                        .still = true,
                    };

                    return pipeline.picture_deliver(&delivery);
                },
            }

            const picture: []const u8 = switch (pipeline.mode.format) {
                .yuyv => if (frame.bytes.len < bytes) return .dropped else frame.bytes[0..bytes],
                .mjpeg, .nv12 => decoded: {
                    const target = pipeline.decode_target(bytes);

                    break :decoded pipeline.frame_decode(frame, target) orelse return .dropped;
                },
                _ => unreachable,
            };

            return pipeline.picture_deliver(
                &.{ .ahead = true, .picture = picture, .still = false },
            );
        }

        fn picture_deliver(pipeline: *Pipeline, delivery: *const Delivery) DeviceError!Write {
            assert(delivery.picture.len == interface.packed_bytes(&pipeline.mode));
            assert(pipeline.ahead == null);

            defer if (pipeline.processor_failed) pipeline.processor_failure_close();

            const output = pipeline.frame_process(delivery) orelse return .dropped;

            if (!delivery.still) pipeline.preview_publish(output);

            return pipeline.platform.loopback_write(output);
        }

        fn processor_failure_close(pipeline: *Pipeline) void {
            assert(pipeline.processor_failed);
            assert(pipeline.effects_open);

            log.warn("the frames pass through without effects for the rest of this session", .{});

            pipeline.processor.close();
            pipeline.effects_open = false;
            pipeline.processor_failed = false;
        }

        fn preview_publish(pipeline: *Pipeline, bytes: []const u8) void {
            assert(bytes.len == interface.packed_bytes(&pipeline.mode));
            assert(pipeline.state == .streaming);

            const preview = pipeline.preview orelse return;

            if (!preview.wanted()) return;
            if (bytes.len > preview.slot_bytes) return;

            const picture: Preview.Picture = .{
                .bytes = bytes,
                .generation = 0,
                .height = pipeline.mode.height,
                .width = pipeline.mode.width,
            };

            preview.publish(&picture);
        }

        fn decode_target(pipeline: *Pipeline, bytes: u32) []u8 {
            assert(bytes == interface.packed_bytes(&pipeline.mode));
            assert(pipeline.decoded.len >= bytes);

            if (pipeline.effects_open) {
                if (pipeline.processor.input_buffer(bytes)) |slot| return slot;
            }

            return pipeline.decoded[0..bytes];
        }

        fn frame_decode(pipeline: *Pipeline, frame: *const Frame, target: []u8) ?[]const u8 {
            assert(pipeline.mode.format != .yuyv);
            assert(target.len == interface.packed_bytes(&pipeline.mode));

            const start = std.Io.Clock.awake.now(pipeline.io);

            const decoded = switch (pipeline.mode.format) {
                .mjpeg => pipeline.frame_decompress(frame, target),
                .nv12 => pipeline.frame_pack(frame, target),
                .yuyv, _ => unreachable,
            };

            if (!decoded) return null;

            pipeline.timings.decode.record(pipeline.elapsed_of(start));

            return target;
        }

        fn frame_decompress(pipeline: *Pipeline, frame: *const Frame, target: []u8) bool {
            assert(pipeline.mode.format == .mjpeg);
            assert(target.len == interface.packed_bytes(&pipeline.mode));

            const image = pipeline.decoder.decode(frame.bytes, target) catch |err| {
                log.debug("frame {d} failed to decode: {t}", .{ frame.sequence, err });

                return false;
            };

            if (image.width != pipeline.mode.width) return false;

            return image.height == pipeline.mode.height;
        }

        fn frame_pack(pipeline: *const Pipeline, frame: *const Frame, target: []u8) bool {
            assert(pipeline.mode.format == .nv12);
            assert(target.len == interface.packed_bytes(&pipeline.mode));

            const mode = &pipeline.mode;
            const extent: nv12.Extent = .{ .height = mode.height, .width = mode.width };

            if (frame.bytes.len < nv12.frame_bytes(extent)) return false;

            nv12.pack(frame.bytes, target, extent);

            return true;
        }

        fn frame_process(pipeline: *Pipeline, delivery: *const Delivery) ?[]const u8 {
            assert(delivery.picture.len == interface.packed_bytes(&pipeline.mode));
            assert(pipeline.output.len >= delivery.picture.len);

            const picture = delivery.picture;

            pipeline.still_show(delivery.still);

            if (delivery.still) return picture;
            if (!pipeline.effects_open) return picture;

            const target = pipeline.output[0..picture.len];
            const start = std.Io.Clock.awake.now(pipeline.io);

            pipeline.processor.submit(picture, target) catch {
                pipeline.processor_failed = true;

                return picture;
            };

            const overlap = delivery.ahead and pipeline.processor.waiting();
            const taken = if (overlap) pipeline.decode_ahead() else false;

            const result = pipeline.processor.complete() catch {
                pipeline.processor_failed = true;

                return null;
            };

            assert(result.len == picture.len);

            pipeline.counters.frames_processed += 1;

            if (!taken) pipeline.timings.process.record(pipeline.elapsed_of(start));

            return result;
        }

        fn still_show(pipeline: *Pipeline, still: bool) void {
            assert(pipeline.state == .streaming);
            assert(pipeline.ahead == null);

            defer pipeline.still.shown = still;

            if (still) pipeline.counters.frames_still += 1;
            if (still == pipeline.still.shown) return;

            pipeline.observed.still.store(still, .release);

            if (still) {
                log.info("the camera repeats one picture, so the effects pause", .{});

                return;
            }

            log.info("the camera picture changes again, so the effects resume", .{});

            if (pipeline.effects_open) pipeline.processor.history_reset();
        }

        fn decode_ahead(pipeline: *Pipeline) bool {
            assert(pipeline.ahead == null);
            assert(pipeline.state == .streaming);

            if (pipeline.mode.format == .yuyv) return false;

            const take = pipeline.platform.camera_take() catch |err| {
                log.debug("the camera gave no frame while the effects ran: {t}", .{err});

                return false;
            };

            const frame = switch (take) {
                .frame => |frame| frame,
                .pending => return false,
            };

            assert(frame.index < interface.buffer_count_max);
            assert(frame.skipped < interface.buffer_count_max);

            const start = std.Io.Clock.awake.now(pipeline.io);
            const bytes = interface.packed_bytes(&pipeline.mode);
            const repetition = pipeline.still.observe(&frame);
            const target = pipeline.decoded[0..bytes];

            const decoded = switch (repetition) {
                .new => pipeline.frame_decode(&frame, target) != null,
                .repeated => false,
                .still => true,
            };

            pipeline.ahead = .{
                .decoded = decoded,
                .frame = frame,
                .repetition = repetition,
                .start = start,
            };

            return true;
        }

        fn invariants_check(pipeline: *const Pipeline) void {
            const counters = &pipeline.counters;
            const forwarded = counters.frames_written + counters.frames_dropped;

            assert(forwarded == counters.frames_taken);
            assert(counters.frames_processed + counters.frames_still <= counters.frames_taken);
            assert(counters.frames_repeated <= counters.frames_dropped);
            assert(counters.frames_ahead <= counters.frames_taken);
            assert(pipeline.ahead == null);
            assert(!pipeline.processor_failed);

            switch (pipeline.state) {
                .idle => assert(counters.camera_starts == counters.camera_stops),
                .streaming => assert(counters.camera_starts == counters.camera_stops + 1),
            }

            if (pipeline.effects_open) assert(pipeline.state == .streaming);
        }
    };
}

pub fn camera_choose(devices: *const Devices, choice: *const CameraChoice) ?*const Device {
    assert(devices.count <= interface.device_count_max);
    assert(choice.name.len <= interface.name_bytes_max);

    if (choice.output) |device| assert(device.kind == .loopback);

    if (choice.name.len > 0) {
        for (devices.slice()) |*device| {
            if (device == choice.output) continue;
            if (!device.capture) continue;
            if (std.mem.eql(u8, device.name.slice(), choice.name)) return device;
        }
    }

    return device_choose(devices, .camera);
}

pub fn output_choose(devices: *const Devices, name: []const u8) ?*const Device {
    assert(devices.count <= interface.device_count_max);
    assert(name.len <= interface.name_bytes_max);

    const wanted = if (name.len == 0) output_name_default else name;

    for (devices.slice()) |*device| {
        if (device.kind != .loopback) continue;
        if (std.mem.eql(u8, device.name.slice(), wanted)) return device;
    }

    return device_choose(devices, .loopback);
}

fn timings_log(timings: *const Timings) void {
    assert(timings.deliver.total >= timings.process.total);
    assert(timings.deliver.total >= timings.decode.total);

    if (timings.deliver.total == 0) return;

    log.info(
        "{d} frames in ms at p50 and p99: decode {d:.2} {d:.2}, effects {d:.2} {d:.2}, " ++
            "delivery {d:.2} {d:.2}",
        .{
            timings.deliver.total,
            milliseconds_of(timings.decode.quantile(500)),
            milliseconds_of(timings.decode.quantile(990)),
            milliseconds_of(timings.process.quantile(500)),
            milliseconds_of(timings.process.quantile(990)),
            milliseconds_of(timings.deliver.quantile(500)),
            milliseconds_of(timings.deliver.quantile(990)),
        },
    );
}

fn milliseconds_of(microseconds: u32) f64 {
    assert(microseconds <= Histogram.value_max);
    assert(std.time.us_per_ms == 1000);

    return @as(f64, @floatFromInt(microseconds)) / std.time.us_per_ms;
}

pub fn device_choose(devices: *const Devices, kind: Kind) ?*const Device {
    assert(devices.count <= interface.device_count_max);

    var result: ?*const Device = null;

    for (devices.slice()) |*device| {
        if (device.kind == kind) {
            result = device;

            break;
        }
    }

    if (result) |device| assert(device.kind == kind);

    return result;
}

pub fn mode_choose(modes: *const Modes, target: Extent) ?Mode {
    assert(modes.count <= interface.mode_count_max);
    assert(target.width > 0);

    var best: ?Mode = null;

    for (modes.slice()) |*mode| {
        if (!mode_supported(mode)) continue;

        if (best) |*incumbent| {
            const contest: Contest = .{
                .candidate = mode,
                .incumbent = incumbent,
                .target = target,
            };

            if (mode_better(&contest)) best = mode.*;
        } else {
            best = mode.*;
        }
    }

    if (best) |*chosen| assert(mode_supported(chosen));

    return best;
}

pub fn mode_supported(mode: *const Mode) bool {
    assert(mode.width > 0);
    assert(mode.height > 0);

    if (mode.width % 2 != 0) return false;

    return switch (mode.format) {
        .mjpeg, .yuyv => true,
        .nv12 => mode.height % 2 == 0,
        _ => false,
    };
}

pub fn mode_fast(mode: *const Mode) bool {
    assert(mode.width > 0);
    assert(mode.interval.denominator > 0);

    if (!mode_supported(mode)) return false;

    return rate_reaches(&mode.interval, frame_rate_target);
}

pub fn mode_better(contest: *const Contest) bool {
    assert(contest.candidate != contest.incumbent);
    assert(contest.target.height > 0);

    const candidate = contest.candidate;
    const incumbent = contest.incumbent;
    const candidate_fast = rate_reaches(&candidate.interval, frame_rate_target);
    const incumbent_fast = rate_reaches(&incumbent.interval, frame_rate_target);

    if (candidate_fast != incumbent_fast) return candidate_fast;

    const candidate_fits = fits(candidate, contest.target);
    const incumbent_fits = fits(incumbent, contest.target);

    if (candidate_fits != incumbent_fits) return candidate_fits;

    const candidate_area = area(candidate);
    const incumbent_area = area(incumbent);

    if (candidate_area != incumbent_area) {
        if (candidate_fits) return candidate_area > incumbent_area;

        return candidate_area < incumbent_area;
    }

    if (candidate.format != incumbent.format) {
        return decoding_cost(candidate.format) < decoding_cost(incumbent.format);
    }

    return interval_shorter(
        .{ .candidate = &candidate.interval, .incumbent = &incumbent.interval },
    );
}

pub fn output_bytes_max(modes: *const Modes) u32 {
    assert(modes.count > 0);

    var result: u32 = 0;

    for (modes.slice()) |*mode| {
        if (!mode_supported(mode)) continue;

        result = @max(result, interface.packed_bytes(mode));
    }

    assert(result > 0);

    return result;
}

pub fn output_mode(mode: *const Mode) Mode {
    assert(mode_supported(mode));
    assert(mode.width % 2 == 0);

    var result = mode.*;

    result.format = .yuyv;

    return result;
}

fn fits(mode: *const Mode, target: Extent) bool {
    assert(mode.width > 0);
    assert(target.width > 0);

    if (mode.width > target.width) return false;

    return mode.height <= target.height;
}

fn area(mode: *const Mode) u64 {
    assert(mode.width > 0);
    assert(mode.height > 0);

    return @as(u64, mode.width) * mode.height;
}

fn decoding_cost(format: interface.Fourcc) u32 {
    assert(@backingInt(format) != 0);

    const result: u32 = switch (format) {
        .yuyv => 0,
        .nv12 => 1,
        .mjpeg => 2,
        _ => unreachable,
    };

    assert(result < 3);

    return result;
}

fn rate_reaches(interval: *const Interval, rate: u32) bool {
    assert(interval.denominator > 0);
    assert(rate > 0);

    const given = @as(u64, interval.denominator) * (1000 + rate_tolerance_per_mille);
    const needed = @as(u64, interval.numerator) * rate * 1000;

    return needed <= given;
}

fn interval_shorter(contest: IntervalContest) bool {
    assert(contest.candidate.denominator > 0);
    assert(contest.incumbent.denominator > 0);

    const candidate = contest.candidate;
    const incumbent = contest.incumbent;
    const candidate_scaled = @as(u64, candidate.numerator) * incumbent.denominator;
    const incumbent_scaled = @as(u64, incumbent.numerator) * candidate.denominator;

    return candidate_scaled < incumbent_scaled;
}

const testing = std.testing;

const Shape = struct {
    format: interface.Fourcc,
    height: u32,
    rate: u32,
    width: u32,
};

fn mode_make(shape: Shape) Mode {
    assert(shape.width > 0);
    assert(shape.height > 0);
    assert(shape.rate > 0);
    assert(@backingInt(shape.format) != 0);

    return .{
        .format = shape.format,
        .height = shape.height,
        .interval = .{ .numerator = 1, .denominator = shape.rate },
        .width = shape.width,
    };
}

fn modes_make(entries: []const Mode) Modes {
    assert(entries.len <= interface.mode_count_max);

    var modes: Modes = .empty;

    modes.push_slice_assume_capacity(entries);

    assert(modes.count == entries.len);

    return modes;
}

test "a mode that reaches the target rate beats a larger slower mode" {
    const modes = modes_make(&.{
        mode_make(.{ .format = .yuyv, .height = 720, .rate = 10, .width = 1280 }),
        mode_make(.{ .format = .yuyv, .height = 480, .rate = 30, .width = 640 }),
        mode_make(.{ .format = .yuyv, .height = 240, .rate = 30, .width = 320 }),
    });

    const chosen = mode_choose(&modes, target_default).?;

    try testing.expectEqual(@as(u32, 640), chosen.width);
    try testing.expectEqual(@as(u32, 480), chosen.height);
}

test "a compressed mode at the target beats a smaller packed mode" {
    const modes = modes_make(&.{
        mode_make(.{ .format = .yuyv, .height = 480, .rate = 30, .width = 640 }),
        mode_make(.{ .format = .mjpeg, .height = 720, .rate = 30, .width = 1280 }),
        mode_make(.{ .format = .mjpeg, .height = 1080, .rate = 30, .width = 1920 }),
    });

    const chosen = mode_choose(&modes, target_default).?;

    try testing.expectEqual(interface.Fourcc.mjpeg, chosen.format);
    try testing.expectEqual(@as(u32, 1280), chosen.width);
}

test "a packed mode beats a compressed mode of the same size" {
    const modes = modes_make(&.{
        mode_make(.{ .format = .mjpeg, .height = 480, .rate = 30, .width = 640 }),
        mode_make(.{ .format = .yuyv, .height = 480, .rate = 30, .width = 640 }),
    });

    const chosen = mode_choose(&modes, .{ .height = 480, .width = 640 }).?;

    try testing.expectEqual(interface.Fourcc.yuyv, chosen.format);
}

test "a planar mode costs more than a packed mode and less than a compressed mode" {
    const shapes = [_]Shape{
        .{ .format = .yuyv, .height = 480, .rate = 30, .width = 640 },
        .{ .format = .nv12, .height = 480, .rate = 30, .width = 640 },
        .{ .format = .mjpeg, .height = 480, .rate = 30, .width = 640 },
    };

    for (shapes[0 .. shapes.len - 1], shapes[1..]) |cheaper, dearer| {
        const modes = modes_make(&.{ mode_make(dearer), mode_make(cheaper) });
        const chosen = mode_choose(&modes, .{ .height = 480, .width = 640 }).?;

        try testing.expectEqual(cheaper.format, chosen.format);
    }

    const odd = mode_make(.{ .format = .nv12, .height = 481, .rate = 30, .width = 640 });

    try testing.expect(!mode_supported(&odd));
}

test "the broadcast rates count as the whole rates they stand for" {
    const rates = [_]struct { denominator: u32, fast: bool, numerator: u32 }{
        .{ .denominator = 30, .fast = true, .numerator = 1 },
        .{ .denominator = 30_000, .fast = true, .numerator = 1001 },
        .{ .denominator = 60_000, .fast = true, .numerator = 1001 },
        .{ .denominator = 10_000_000, .fast = true, .numerator = 333_333 },
        .{ .denominator = 10_000_000, .fast = true, .numerator = 333_667 },
        .{ .denominator = 29, .fast = false, .numerator = 1 },
        .{ .denominator = 25, .fast = false, .numerator = 1 },
        .{ .denominator = 24_000, .fast = false, .numerator = 1001 },
    };

    for (rates) |rate| {
        var mode = mode_make(.{ .format = .yuyv, .height = 480, .rate = 30, .width = 640 });

        mode.interval = .{ .denominator = rate.denominator, .numerator = rate.numerator };

        try testing.expectEqual(rate.fast, mode_fast(&mode));
    }
}

test "the smallest mode above the target wins when nothing fits" {
    const modes = modes_make(&.{
        mode_make(.{ .format = .mjpeg, .height = 1080, .rate = 30, .width = 1920 }),
        mode_make(.{ .format = .mjpeg, .height = 1440, .rate = 30, .width = 2560 }),
    });

    const chosen = mode_choose(&modes, target_default).?;

    try testing.expectEqual(@as(u32, 1920), chosen.width);
}

test "a camera without a supported mode has no mode to choose" {
    const shape: Shape = .{ .format = .yuyv, .height = 720, .rate = 30, .width = 1281 };
    const modes = modes_make(&.{mode_make(shape)});

    try testing.expectEqual(@as(?Mode, null), mode_choose(&modes, target_default));
}

test "the chosen mode dominates every supported mode under an independent ordering" {
    var prng = std.Random.DefaultPrng.init(0x6d697261);
    const random = prng.random();
    var round: u32 = 0;

    while (round < 256) : (round += 1) {
        var modes: Modes = .empty;
        const count = random.intRangeAtMost(u32, 1, 12);

        const target: Extent = .{
            .height = random.intRangeAtMost(u32, 1, 8) * 120,
            .width = random.intRangeAtMost(u32, 1, 8) * 160,
        };

        for (0..count) |_| {
            const format: interface.Fourcc = if (random.boolean()) .yuyv else .mjpeg;

            modes.push_slot_assume_capacity().* = mode_make(.{
                .format = format,
                .height = random.intRangeAtMost(u32, 1, 8) * 120,
                .rate = random.intRangeAtMost(u32, 5, 60),
                .width = random.intRangeAtMost(u32, 1, 8) * 160,
            });
        }

        try expect_dominant(&modes, mode_choose(&modes, target), target);
    }
}

fn expect_dominant(modes: *const Modes, chosen: ?Mode, target: Extent) !void {
    if (chosen) |mode| assert(mode_supported(&mode));

    assert(modes.count > 0);
    assert(target.width > 0);

    const best = chosen orelse return error.TestUnexpectedResult;
    const best_score = score_of(&best, target);

    for (modes.slice()) |*mode| {
        const score = score_of(mode, target);

        try testing.expect(!score_beats(&.{ .best = best_score, .score = score }));
    }
}

const Score = struct {
    area: f64,
    fast: u1,
    fit: u1,
    packed_format: u1,
    rate: f64,
};

fn score_of(mode: *const Mode, target: Extent) Score {
    assert(mode.interval.numerator > 0);
    assert(mode.width > 0);

    const denominator: f64 = @floatFromInt(mode.interval.denominator);
    const numerator: f64 = @floatFromInt(mode.interval.numerator);
    const rate = denominator / numerator;
    const fit = mode.width <= target.width and mode.height <= target.height;

    return .{
        .area = @as(f64, @floatFromInt(mode.width)) * @as(f64, @floatFromInt(mode.height)),
        .fast = @intFromBool(rate >= @as(f64, frame_rate_target)),
        .fit = @intFromBool(fit),
        .packed_format = @intFromBool(mode.format == .yuyv),
        .rate = rate,
    };
}

const Ranking = struct {
    best: Score,
    score: Score,
};

fn score_beats(ranking: *const Ranking) bool {
    assert(ranking.score.rate > 0);
    assert(ranking.best.rate > 0);

    const score = ranking.score;
    const best = ranking.best;

    if (score.fast != best.fast) return score.fast > best.fast;
    if (score.fit != best.fit) return score.fit > best.fit;

    if (score.area != best.area) {
        if (score.fit == 1) return score.area > best.area;

        return score.area < best.area;
    }

    if (score.packed_format != best.packed_format) return score.packed_format > best.packed_format;

    return score.rate > best.rate;
}

test output_bytes_max {
    const modes = modes_make(&.{
        mode_make(.{ .format = .yuyv, .height = 480, .rate = 30, .width = 640 }),
        mode_make(.{ .format = .mjpeg, .height = 1440, .rate = 30, .width = 2560 }),
    });

    try testing.expectEqual(@as(u32, 2560 * 1440 * 2), output_bytes_max(&modes));
}

fn frame_of(bytes: []const u8, skipped: u32) Frame {
    assert(bytes.len % 4 == 0);
    assert(skipped < interface.buffer_count_max);

    return .{ .bytes = bytes, .index = 0, .sequence = 0, .skipped = skipped };
}

test Still {
    const first = [_]u8{ 16, 128, 16, 128 };
    const second = [_]u8{ 16, 128, 17, 128 };
    const empty = [_]u8{};
    var still: Still = .initial;

    try testing.expectEqual(Repetition.new, still.observe(&frame_of(&first, 0)));

    for (2..still_frames_min) |_| {
        try testing.expectEqual(Repetition.repeated, still.observe(&frame_of(&first, 0)));
    }

    try testing.expectEqual(Repetition.still, still.observe(&frame_of(&first, 0)));
    try testing.expectEqual(Repetition.still, still.observe(&frame_of(&first, 3)));
    try testing.expectEqual(Repetition.new, still.observe(&frame_of(&second, 0)));
    try testing.expectEqual(Repetition.new, still.observe(&frame_of(&empty, 0)));
    try testing.expectEqual(Repetition.new, still.observe(&frame_of(&second, 3)));

    const gap = frame_of(&second, still_frames_min - 3);

    try testing.expectEqual(Repetition.repeated, still.observe(&gap));
    try testing.expectEqual(Repetition.still, still.observe(&frame_of(&second, 0)));
    try testing.expectEqual(Repetition.new, still.observe(&frame_of(&first, 0)));
}

test placeholder_fill {
    var bytes: [16]u8 = undefined;

    placeholder_fill(&bytes);

    for (bytes, 0..) |byte, index| {
        const expected: u8 = if (index % 2 == 0) 16 else 128;

        try testing.expectEqual(expected, byte);
    }
}

test device_choose {
    var devices: Devices = .empty;
    const camera = devices.push_slot_assume_capacity();

    camera.capture = true;
    camera.kind = .camera;
    camera.name = .empty;
    camera.path = .empty;

    try camera.path.set("/dev/video0");
    try testing.expectEqual(@as(?*const Device, null), device_choose(&devices, .loopback));
    try testing.expectEqual(@as(?*const Device, camera), device_choose(&devices, .camera));
}

const Feeding = enum {
    fed,
    idle,
};

fn camera_add(devices: *Devices, name: []const u8) !*const Device {
    assert(name.len > 0);
    assert(!devices.full());

    return device_add(devices, &.{ .capture = true, .kind = .camera, .name = name });
}

fn loopback_add(devices: *Devices, name: []const u8, feeding: Feeding) !*const Device {
    assert(name.len > 0);
    assert(!devices.full());

    return device_add(devices, &.{ .capture = feeding == .fed, .kind = .loopback, .name = name });
}

const Added = struct {
    capture: bool,
    kind: Kind,
    name: []const u8,
};

fn device_add(devices: *Devices, added: *const Added) !*const Device {
    assert(added.name.len > 0);
    assert(!devices.full());

    const device = devices.push_slot_assume_capacity();

    device.capture = added.capture;
    device.kind = added.kind;
    device.name = .empty;
    device.path = .empty;

    try device.name.set(added.name);
    try device.path.print("/dev/video{d}", .{devices.count - 1});

    return device;
}

test "the output is the loopback device named rigby unless the settings name another" {
    var devices: Devices = .empty;

    const camera = try camera_add(&devices, "Anker PowerConf C200");
    const obs = try loopback_add(&devices, "OBS Virtual Camera", .fed);
    const rigby = try loopback_add(&devices, output_name_default, .idle);
    const bench = try loopback_add(&devices, "Bench Out", .idle);

    try testing.expectEqual(@as(?*const Device, rigby), output_choose(&devices, ""));
    try testing.expectEqual(@as(?*const Device, bench), output_choose(&devices, "Bench Out"));
    try testing.expectEqual(@as(?*const Device, obs), output_choose(&devices, "Absent"));

    const unnamed: CameraChoice = .{ .name = "", .output = rigby };

    try testing.expectEqual(@as(?*const Device, camera), camera_choose(&devices, &unnamed));
}

test "a loopback device is a camera only by name and never the output it feeds" {
    var devices: Devices = .empty;

    const camera = try camera_add(&devices, "Anker PowerConf C200");
    const input = try loopback_add(&devices, "Bench In", .fed);
    const output = try loopback_add(&devices, output_name_default, .fed);
    const chosen = camera_choose(&devices, &.{ .name = "Bench In", .output = output });
    const own: CameraChoice = .{ .name = "rigby", .output = output };
    const absent: CameraChoice = .{ .name = "Absent", .output = null };
    const unnamed: CameraChoice = .{ .name = "", .output = null };

    try testing.expectEqual(@as(?*const Device, input), chosen);
    try testing.expectEqual(@as(?*const Device, camera), camera_choose(&devices, &own));
    try testing.expectEqual(@as(?*const Device, camera), camera_choose(&devices, &absent));
    try testing.expectEqual(@as(?*const Device, camera), camera_choose(&devices, &unnamed));
}

test "a named loopback device that nothing feeds gives way to the first real camera" {
    var devices: Devices = .empty;

    const output = try loopback_add(&devices, output_name_default, .idle);
    const idle = try loopback_add(&devices, "Bench In", .idle);
    const camera = try camera_add(&devices, "Anker PowerConf C200");
    const chosen = camera_choose(&devices, &.{ .name = "Bench In", .output = output });

    try testing.expect(idle != camera);
    try testing.expectEqual(@as(?*const Device, camera), chosen);
}
