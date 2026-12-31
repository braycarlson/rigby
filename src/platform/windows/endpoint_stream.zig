const std = @import("std");

const mantra = @import("mantra");

const com = @import("com.zig");
const effect_mixer = @import("../../effect_mixer.zig");
const sys = @import("sys.zig");
const wasapi = @import("wasapi.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.sound);

const EndpointStream = @This();

channels: u32,
client: *wasapi.Client,
failed: bool,
overflows: u32,
ring: Ring,
service: Service,
silence: ?Silence,
underflows: u32,

pub const Error = effect_mixer.StreamError;

pub const Hold = struct {
    client: *wasapi.Client,

    pub fn open(device: *wasapi.Device, kind: Kind) Error!Hold {
        assert(kind != .loopback);

        const client = try client_open(device, &.{
            .channels = 1,
            .event = null,
            .kind = kind,
        });

        errdefer com.release(client);

        try check(client.vtable.start(client));

        return .{ .client = client };
    }

    pub fn alive(hold: *const Hold) bool {
        comptime assert(@offsetOf(Hold, "client") == 0);
        comptime assert(@sizeOf(Hold) == @sizeOf(usize));

        var padding: u32 = 0;

        return !com.failed(hold.client.vtable.padding(hold.client, &padding));
    }

    pub fn close(hold: *Hold) void {
        comptime assert(@sizeOf(Hold) == @sizeOf(usize));

        stop(hold.client);
        com.release(hold.client);
        hold.* = undefined;
    }
};

pub const Kind = enum {
    capture,
    loopback,
    render,

    fn flags(kind: Kind) u32 {
        const shared = wasapi.flag_convert | wasapi.flag_quality;

        const result = switch (kind) {
            .capture, .render => shared,
            .loopback => shared | wasapi.flag_loopback,
        };

        assert(result & shared == shared);
        assert(result & wasapi.flag_event == 0);

        return result;
    }
};

pub const Options = struct {
    channels: u32,
    event: ?sys.Descriptor,
    kind: Kind,
};

const Service = union(enum) {
    capture: *wasapi.CaptureClient,
    render: *wasapi.RenderClient,
};

const Silence = struct {
    client: *wasapi.Client,
    render: *wasapi.RenderClient,
};

const Ring = struct {
    read: u64,
    samples: [ring_samples]f32,
    write: u64,

    fn init(ring: *Ring) void {
        ring.read = 0;
        ring.write = 0;

        assert(ring.count() == 0);
        assert(ring.space() == ring_samples);
    }

    fn count(ring: *const Ring) u32 {
        assert(ring.write >= ring.read);

        const result: u32 = @intCast(ring.write - ring.read);

        assert(result <= ring_samples);

        return result;
    }

    fn space(ring: *const Ring) u32 {
        const result = ring_samples - ring.count();

        assert(result <= ring_samples);

        return result;
    }

    fn drop(ring: *Ring, samples: u32) void {
        assert(samples > 0);
        assert(samples <= ring.count());

        ring.read += samples;
    }

    fn push(ring: *Ring, samples: []const f32) u32 {
        assert(samples.len <= std.math.maxInt(u32));

        const accepted: u32 = @intCast(@min(samples.len, ring.space()));

        for (samples[0..accepted]) |sample| {
            ring.samples[@intCast(ring.write % ring_samples)] = sample;
            ring.write += 1;
        }

        assert(accepted <= samples.len);

        return accepted;
    }

    fn push_silence(ring: *Ring, samples: u32) u32 {
        assert(samples > 0);

        const accepted = @min(samples, ring.space());

        for (0..accepted) |_| {
            ring.samples[@intCast(ring.write % ring_samples)] = 0;
            ring.write += 1;
        }

        assert(accepted <= samples);

        return accepted;
    }

    fn pop(ring: *Ring, samples: []f32) u32 {
        assert(samples.len <= std.math.maxInt(u32));

        const taken: u32 = @intCast(@min(samples.len, ring.count()));

        for (samples[0..taken]) |*sample| {
            sample.* = ring.samples[@intCast(ring.read % ring_samples)];
            ring.read += 1;
        }

        assert(taken <= samples.len);

        return taken;
    }
};

const backlog_frames: u32 = 2880;
const backlog_frames_max: u32 = 9600;
const buffer_ms: i64 = 40;
const packets_max: u32 = 256;
const rate: u32 = 48000;
const ring_samples: u32 = 1 << 15;

comptime {
    assert(backlog_frames < backlog_frames_max);
    assert(2 * backlog_frames_max < ring_samples);
}

pub fn open(
    stream: *EndpointStream,
    device: *wasapi.Device,
    options: *const Options,
) Error!void {
    assert(options.channels > 0);
    assert(options.channels <= 2);

    const client = try client_open(device, options);
    errdefer com.release(client);

    const service: Service = switch (options.kind) {
        .capture, .loopback => .{ .capture = try service_open(client, wasapi.CaptureClient) },
        .render => .{ .render = try service_open(client, wasapi.RenderClient) },
    };

    errdefer service_release(service);

    const silence = if (options.kind == .loopback) try silence_open(device, options) else null;
    errdefer if (silence) |value| silence_release(&value);

    stream.channels = options.channels;
    stream.client = client;
    stream.failed = false;
    stream.overflows = 0;
    stream.ring.init();
    stream.service = service;
    stream.silence = silence;
    stream.underflows = 0;

    if (options.kind == .render) {
        const frames = @divExact(backlog_frames, 2);
        const accepted = stream.ring.push_silence(frames * options.channels);

        assert(accepted == frames * options.channels);

        try stream.render_push();
    }

    if (silence) |value| {
        try silence_push(&value);
        try check(value.client.vtable.start(value.client));
    }

    try check(client.vtable.start(client));

    assert(!stream.failed);
}

pub fn close(stream: *EndpointStream) void {
    assert(stream.channels > 0);
    assert(stream.channels <= 2);

    stop(stream.client);

    if (stream.silence) |value| {
        stop(value.client);
        silence_release(&value);
    }

    service_release(stream.service);
    com.release(stream.client);
    stream.* = undefined;
}

pub fn status(stream: *const EndpointStream) mantra.Stream.Status {
    assert(stream.channels > 0);
    assert(stream.channels <= 2);

    return .{
        .available = stream.ring.count(),
        .killed = stream.failed,
        .overflows = stream.overflows,
        .requested = stream.ring.space(),
        .underflows = stream.underflows,
    };
}

pub fn pump(stream: *EndpointStream) void {
    assert(stream.channels > 0);
    assert(stream.channels <= 2);

    if (stream.failed) return;

    stream.transfer() catch |err| {
        log.warn("a sound device stopped: {t}", .{err});

        stream.failed = true;
    };
}

pub fn read(stream: *EndpointStream, samples: []f32) u32 {
    assert(stream.service == .capture);
    assert(samples.len % stream.channels == 0);

    const result = stream.ring.pop(samples);

    assert(result <= samples.len);

    return result;
}

pub fn write(stream: *EndpointStream, samples: []const f32) void {
    assert(stream.service == .render);
    assert(samples.len % stream.channels == 0);

    const accepted = stream.ring.push(samples);

    if (accepted < samples.len) stream.overflows += 1;

    const queued = @divFloor(stream.ring.count(), stream.channels);

    if (queued > backlog_frames_max) {
        stream.overflows += 1;
        stream.ring.drop((queued - backlog_frames) * stream.channels);
    }

    stream.pump();
}

fn transfer(stream: *EndpointStream) Error!void {
    assert(!stream.failed);
    assert(stream.channels > 0);

    if (stream.silence) |value| try silence_push(&value);

    switch (stream.service) {
        .capture => |capture| try stream.capture_pull(capture),
        .render => try stream.render_push(),
    }
}

fn capture_pull(stream: *EndpointStream, capture: *wasapi.CaptureClient) Error!void {
    assert(stream.service == .capture);
    assert(stream.channels > 0);

    for (0..packets_max) |_| {
        var frames: u32 = 0;

        try check(capture.vtable.next(capture, &frames));

        if (frames == 0) return;

        var buffer: wasapi.Buffer = .empty;
        var flags: u32 = 0;

        try check(capture.vtable.take(capture, &buffer, &frames, &flags, null, null));

        if (frames == 0) return;

        const count = frames * stream.channels;
        const silent = flags & wasapi.buffer_silent != 0;
        const samples = if (silent) null else buffer.slice(count);

        const accepted = if (samples) |heard|
            stream.ring.push(heard)
        else
            stream.ring.push_silence(count);

        if (accepted < count) stream.overflows += 1;

        try check(capture.vtable.give(capture, frames));
    }
}

fn render_push(stream: *EndpointStream) Error!void {
    assert(stream.service == .render);
    assert(stream.channels > 0);

    const render = stream.service.render;
    const free = try frames_free(stream.client);
    const queued = @divFloor(stream.ring.count(), stream.channels);

    if (free == 0) return;

    if (queued == 0) {
        stream.underflows += 1;

        return;
    }

    const frames = @min(free, queued);
    var buffer: wasapi.Buffer = .empty;

    try check(render.vtable.take(render, frames, &buffer));

    const samples = buffer.slice(frames * stream.channels) orelse return error.DeviceUnknown;
    const count = stream.ring.pop(samples);

    assert(count == samples.len);

    try check(render.vtable.give(render, frames, 0));
}

fn client_open(device: *wasapi.Device, options: *const Options) Error!*wasapi.Client {
    assert(options.channels > 0);
    assert(buffer_ms > 0);

    var slot: com.Slot = .empty;

    try check(device.vtable.activate(device, &wasapi.Client.id, com.context_all, null, &slot));

    const client = slot.take(wasapi.Client) orelse return error.DeviceUnknown;
    errdefer com.release(client);

    const format: wasapi.Format = .float(@intCast(options.channels), rate);
    const flags = options.kind.flags();

    try check(client.vtable.initialize(
        client,
        wasapi.share_mode_shared,
        if (options.event == null) flags else flags | wasapi.flag_event,
        buffer_ms * wasapi.ticks_per_ms,
        0,
        &format,
        null,
    ));

    if (options.event) |event| try check(client.vtable.event_set(client, event));

    return client;
}

fn service_open(client: *wasapi.Client, comptime Interface: type) Error!*Interface {
    comptime assert(@hasField(Interface, "vtable"));
    comptime assert(@hasDecl(Interface, "id"));

    var slot: com.Slot = .empty;

    try check(client.vtable.service(client, &Interface.id, &slot));

    return slot.take(Interface) orelse error.DeviceUnknown;
}

fn service_release(service: Service) void {
    comptime assert(@offsetOf(wasapi.CaptureClient, "vtable") == 0);
    comptime assert(@offsetOf(wasapi.RenderClient, "vtable") == 0);

    switch (service) {
        .capture => |capture| com.release(capture),
        .render => |render| com.release(render),
    }
}

fn silence_open(device: *wasapi.Device, options: *const Options) Error!Silence {
    assert(options.kind == .loopback);
    assert(options.channels > 0);

    const client = try client_open(device, &.{
        .channels = options.channels,
        .event = options.event,
        .kind = .render,
    });

    errdefer com.release(client);

    return .{
        .client = client,
        .render = try service_open(client, wasapi.RenderClient),
    };
}

fn silence_push(silence: *const Silence) Error!void {
    const frames = try frames_free(silence.client);
    const render = silence.render;

    if (frames == 0) return;

    var buffer: wasapi.Buffer = .empty;

    try check(render.vtable.take(render, frames, &buffer));

    assert(buffer.samples != null);

    try check(render.vtable.give(render, frames, wasapi.buffer_silent));
}

fn silence_release(silence: *const Silence) void {
    assert(@intFromPtr(silence.client) != @intFromPtr(silence.render));

    com.release(silence.render);
    com.release(silence.client);
}

fn stop(client: *wasapi.Client) void {
    const result = client.vtable.stop(client);

    if (com.failed(result)) log.debug("a sound device was already gone: {x}", .{result});
}

fn frames_free(client: *wasapi.Client) Error!u32 {
    var capacity: u32 = 0;
    var padding: u32 = 0;

    try check(client.vtable.buffer_frames(client, &capacity));
    try check(client.vtable.padding(client, &padding));

    assert(capacity > 0);
    assert(padding <= capacity);

    return capacity - padding;
}

fn check(result: win32.HRESULT) Error!void {
    comptime assert(com.failed(wasapi.error_service_missing));
    comptime assert(!com.failed(com.ok));

    if (!com.failed(result)) return;

    return switch (result) {
        com.error_denied => error.AccessDenied,
        wasapi.error_service_missing => error.ServiceUnavailable,
        else => error.DeviceUnknown,
    };
}

const testing = std.testing;

test "the ring returns samples in order, refuses what does not fit, and wraps around" {
    const ring = try testing.allocator.create(Ring);
    defer testing.allocator.destroy(ring);

    ring.init();

    var generator: std.Random.DefaultPrng = .init(0x41a6);
    const random = generator.random();
    var buffer: [4096]f32 = undefined;
    var given: u32 = 0;
    var taken: u32 = 0;

    for (0..2000) |_| {
        const offered = random.uintAtMost(u32, buffer.len);

        for (buffer[0..offered], given..) |*sample, index| {
            sample.* = @floatFromInt(index % (1 << 20));
        }

        const space = ring.space();
        const accepted = ring.push(buffer[0..offered]);

        try testing.expectEqual(@min(offered, space), accepted);

        given += accepted;

        const wanted = random.uintAtMost(u32, buffer.len);
        const count = ring.pop(buffer[0..wanted]);

        for (buffer[0..count], taken..) |sample, index| {
            try testing.expectEqual(@as(f32, @floatFromInt(index % (1 << 20))), sample);
        }

        taken += count;

        try testing.expectEqual(given - taken, ring.count());
    }

    try testing.expect(given > ring_samples);
}
