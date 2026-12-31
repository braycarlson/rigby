const std = @import("std");

const FakeEffects = @import("testing/fake_effects.zig");
const pipeline_module = @import("pipeline.zig");
const platform = @import("platform.zig");
const sys = @import("platform/linux/sys.zig");
const v4l2 = @import("platform/linux/v4l2.zig");

const assert = std.debug.assert;

const Linux = platform.Native;
const Pipeline = pipeline_module.PipelineType(Linux, FakeEffects);
const interface = platform.interface;
const testing = std.testing;

test {
    _ = @import("platform/linux.zig");
}

const frames_streamed_count: u32 = 30;
const frames_served_count: u64 = 10;
const steps_max: u32 = 600;
const packed_target: pipeline_module.Extent = .{ .height = 480, .width = 640 };
const wait_timeout_ms: i32 = 2000;

comptime {
    assert(frames_streamed_count < steps_max);
    assert(frames_served_count < steps_max);
}

const Delivery = union(enum) {
    frame: u32,
    pending,
};

const Consumer = struct {
    buffers: [interface.buffer_count_max]sys.Mapped,
    buffers_mapped: u32,
    descriptor: sys.Descriptor,

    fn open(consumer: *Consumer, path: *const interface.Path) !void {
        var terminated: sys.PathTerminated = undefined;
        const path_terminated = sys.path_terminate(&terminated, path);
        const descriptor = try sys.open(path_terminated, .read_write);
        errdefer sys.close(descriptor);

        var request = std.mem.zeroes(v4l2.RequestBuffers);

        request.count = interface.buffer_count;
        request.buffer_type = v4l2.buffer_type_capture;
        request.memory = v4l2.memory_map;

        try sys.device_control(descriptor, v4l2.request_buffers_request, &request);
        try testing.expect(request.count > 0);
        try testing.expect(request.count <= interface.buffer_count_max);

        consumer.buffers_mapped = request.count;

        for (consumer.buffers[0..consumer.buffers_mapped], 0..) |*bytes, index| {
            var buffer = buffer_make(@intCast(index));

            try sys.device_control(descriptor, v4l2.request_buffer_query, &buffer);

            const mapping: sys.Mapping = .{
                .length = buffer.length,
                .offset = buffer.location.offset,
            };

            bytes.* = try sys.map_shared(descriptor, mapping);

            try sys.device_control(descriptor, v4l2.request_buffer_queue, &buffer);
        }

        var buffer_type: i32 = v4l2.buffer_type_capture;

        try sys.device_control(descriptor, v4l2.request_stream_on, &buffer_type);

        consumer.descriptor = descriptor;

        assert(consumer.descriptor >= 0);
    }

    fn close(consumer: *Consumer) void {
        assert(consumer.descriptor >= 0);

        var buffer_type: i32 = v4l2.buffer_type_capture;

        sys.device_control(consumer.descriptor, v4l2.request_stream_off, &buffer_type) catch |err| {
            std.debug.print("consumer stream off failed: {t}\n", .{err});
        };

        for (consumer.buffers[0..consumer.buffers_mapped]) |bytes| sys.unmap(bytes);

        sys.close(consumer.descriptor);
    }

    fn take(consumer: *Consumer) !Delivery {
        assert(consumer.descriptor >= 0);

        var buffer = buffer_make(0);
        const request = v4l2.request_buffer_dequeue;

        sys.device_control(consumer.descriptor, request, &buffer) catch |err| {
            switch (err) {
                error.Again => return .pending,
                else => return err,
            }
        };

        assert(buffer.index < consumer.buffers_mapped);

        try sys.device_control(consumer.descriptor, v4l2.request_buffer_queue, &buffer);

        return .{ .frame = buffer.used_bytes };
    }
};

fn buffer_make(index: u32) v4l2.Buffer {
    assert(index < interface.buffer_count_max);

    var buffer = std.mem.zeroes(v4l2.Buffer);

    buffer.index = index;
    buffer.buffer_type = v4l2.buffer_type_capture;
    buffer.memory = v4l2.memory_map;

    return buffer;
}

fn consumers_next(linux: *Linux) !u32 {
    var attempts: u32 = 0;

    while (attempts < steps_max) : (attempts += 1) {
        const ready = try linux.wait();

        if (!ready.consumers) continue;

        switch (try linux.loopback_consumers()) {
            .count => |count| return count,
            .pending => {},
        }
    }

    return error.ConsumerEventMissing;
}

test "discovery finds a camera and a loopback device" {
    var linux: Linux = undefined;

    try linux.init(&.{ .wait_timeout_ms = wait_timeout_ms });
    defer linux.deinit();

    var devices: interface.Devices = .empty;

    linux.devices_discover(&devices);

    try testing.expect(pipeline_module.device_choose(&devices, .camera) != null);
    try testing.expect(pipeline_module.output_choose(&devices, "") != null);
}

test "the camera streams frames with rising sequence numbers" {
    var linux: Linux = undefined;

    try linux.init(&.{ .wait_timeout_ms = wait_timeout_ms });
    defer linux.deinit();

    var devices: interface.Devices = .empty;

    linux.devices_discover(&devices);

    const camera = pipeline_module.device_choose(&devices, .camera).?;

    try linux.camera_open(&camera.path);
    defer linux.camera_close();

    var modes: interface.Modes = .empty;

    try linux.camera_modes(&modes);

    const mode = pipeline_module.mode_choose(&modes, packed_target).?;

    try testing.expectEqual(interface.Fourcc.yuyv, mode.format);

    try linux.camera_start(&mode);

    var received: u32 = 0;
    var previous: ?u32 = null;
    var attempts: u32 = 0;

    while (attempts < steps_max) : (attempts += 1) {
        if (received == frames_streamed_count) break;
        if (!(try linux.wait()).frame) continue;

        const frame = switch (try linux.camera_take()) {
            .frame => |frame| frame,
            .pending => continue,
        };

        if (previous) |sequence| try testing.expect(frame.sequence > sequence);

        try testing.expect(frame.bytes.len >= interface.packed_bytes(&mode));
        try linux.camera_give(&frame);

        previous = frame.sequence;
        received += 1;
    }

    try testing.expectEqual(frames_streamed_count, received);
}

test "a consumer moves the client usage count to one and back to zero" {
    var linux: Linux = undefined;

    try linux.init(&.{ .wait_timeout_ms = wait_timeout_ms });
    defer linux.deinit();

    var devices: interface.Devices = .empty;

    linux.devices_discover(&devices);

    const loopback = pipeline_module.output_choose(&devices, "").?;

    const mode: interface.Mode = .{
        .format = .yuyv,
        .height = 240,
        .interval = .{ .numerator = 1, .denominator = 30 },
        .width = 320,
    };

    var placeholder: [320 * 240 * 2]u8 = undefined;

    pipeline_module.placeholder_fill(&placeholder);

    try linux.loopback_open(&loopback.path);
    defer linux.loopback_close();

    try linux.loopback_configure(&mode);
    try testing.expectEqual(interface.Write.written, try linux.loopback_write(&placeholder));
    try linux.loopback_watch();
    try testing.expectEqual(@as(u32, 0), try consumers_next(&linux));

    var consumer: Consumer = undefined;

    try consumer.open(&loopback.path);
    try testing.expectEqual(@as(u32, 1), try consumers_next(&linux));

    consumer.close();

    try testing.expectEqual(@as(u32, 0), try consumers_next(&linux));
}

test "the pipeline serves a consumer and stops the camera after it leaves" {
    var effects: FakeEffects = undefined;

    effects.init(.{ .enabled = false, .failure = null });

    var pipeline: Pipeline = undefined;

    try pipeline.init(testing.allocator);
    defer pipeline.deinit(testing.allocator);

    try pipeline.open(&.{
        .camera = "",
        .io = testing.io,
        .output = "",
        .platform = .{ .wait_timeout_ms = wait_timeout_ms },
        .preview = null,
        .processor = &effects,
        .shutter = null,
        .target = pipeline_module.target_default,
    });

    defer pipeline.close();

    const loopback = &pipeline.loopback;
    const frame_bytes = interface.packed_bytes(&pipeline.mode);
    var consumer: Consumer = undefined;

    try consumer.open(&loopback.path);

    var received: u32 = 0;
    var steps: u32 = 0;

    while (steps < steps_max) : (steps += 1) {
        _ = try pipeline.step();

        switch (try consumer.take()) {
            .frame => |used| {
                try testing.expectEqual(frame_bytes, used);

                received += 1;
            },
            .pending => {},
        }

        if (received == 0) continue;
        if (pipeline.counters.frames_written >= frames_served_count) break;
    }

    consumer.close();

    try testing.expect(received > 0);
    try testing.expectEqual(pipeline_module.State.streaming, pipeline.state);

    steps = 0;

    while (steps < steps_max) : (steps += 1) {
        if (pipeline.state == .idle) break;

        _ = try pipeline.step();
    }

    try testing.expectEqual(pipeline_module.State.idle, pipeline.state);
    try testing.expectEqual(@as(u64, 1), pipeline.counters.camera_stops);
}
