const std = @import("std");

const camera_channel = @import("camera_channel.zig");
const com = @import("com.zig");
const frame_mailbox = @import("../../frame_mailbox.zig");
const global = @import("global.zig");
const interface = @import("../interface.zig");
const media = @import("media.zig");
const MediaLibrary = @import("media_library.zig");
const sys = @import("sys.zig");

const assert = std.debug.assert;

const Parameters = camera_channel.Parameters;

const CameraFeed = @This();

arrived: sys.Descriptor,
library: *const MediaLibrary,
link: ?Link,
parameters: *const Parameters,
paused: std.atomic.Value(bool),
queue: *media.Queue,
requests: Requests,
stopped: sys.Descriptor,
thread: ?std.Thread,

pub const Error = error{FeedUnavailable};

pub const Options = struct {
    library: *const MediaLibrary,
    parameters: *const Parameters,
    queue: *media.Queue,
};

const Link = struct {
    frame: sys.Descriptor,
    reader: frame_mailbox.Reader,
    section: global.Section,
    state: sys.Descriptor,

    fn init(link: *Link, parameters: *const Parameters) global.Error!void {
        assert(parameters.valid());

        const channel = parameters.channel orelse return error.ObjectUnavailable;
        const bytes = frame_mailbox.memory_bytes(parameters.format);
        var name: camera_channel.Name = undefined;

        const section = try global.section_create(channel.name(.picture, &name), bytes);
        errdefer section.close();

        const frame = try global.event_create(channel.name(.frame, &name), .automatic);
        errdefer sys.close(frame.descriptor);

        const state = try global.event_create(channel.name(.state, &name), .manual);
        errdefer comptime unreachable;

        link.frame = frame.descriptor;
        link.section = section;
        link.state = state.descriptor;
        link.reader.open(section.memory, parameters.format);

        sys.event_signal(link.state);
    }

    fn deinit(link: *Link) void {
        assert(link.frame != link.state);
        assert(link.reader.memory.ptr == link.section.memory.ptr);

        link.reader.close();
        sys.event_signal(link.state);
        sys.close(link.state);
        sys.close(link.frame);
        link.section.close();
        link.* = undefined;
    }
};

const Pace = struct {
    delivered: i64,
    fresh: bool,

    fn due(pace: *const Pace, now: i64) bool {
        assert(pace.delivered <= now);

        if (pace.fresh) return true;

        return now - pace.delivered >= repeat_ticks;
    }

    fn remaining_ms(pace: *const Pace, now: i64) i32 {
        assert(pace.delivered <= now);

        const elapsed_ms = @divFloor(now - pace.delivered, ticks_per_ms);

        if (elapsed_ms >= repeat_ms) return 0;

        const result: i32 = @intCast(repeat_ms - elapsed_ms);

        assert(result > 0);

        return result;
    }
};

const Request = struct {
    token: ?*com.Unknown,

    fn release(request: *const Request) void {
        comptime assert(@sizeOf(Request) == @sizeOf(usize));

        if (request.token) |token| com.release(token);
    }
};

const Requests = struct {
    count: u32,
    first: u32,
    items: [requests_max]Request,
    lock: sys.Lock,

    const empty: Requests = .{ .count = 0, .first = 0, .items = undefined, .lock = .open };

    fn add(requests: *Requests, request: Request) bool {
        requests.lock.acquire();
        defer requests.lock.release();

        assert(requests.first < requests_max);
        assert(requests.count <= requests_max);

        if (requests.count == requests_max) return false;

        if (request.token) |token| com.reference(token);

        requests.items[(requests.first + requests.count) % requests_max] = request;
        requests.count += 1;

        return true;
    }

    fn drain(requests: *Requests) void {
        for (0..requests_max) |_| {
            const request = requests.take() orelse break;

            request.release();
        }

        assert(!requests.waiting());
    }

    fn take(requests: *Requests) ?Request {
        requests.lock.acquire();
        defer requests.lock.release();

        assert(requests.first < requests_max);
        assert(requests.count <= requests_max);

        if (requests.count == 0) return null;

        const result = requests.items[requests.first];

        requests.count -= 1;
        requests.first = (requests.first + 1) % requests_max;

        return result;
    }

    fn waiting(requests: *Requests) bool {
        requests.lock.acquire();
        defer requests.lock.release();

        assert(requests.count <= requests_max);

        return requests.count > 0;
    }
};

pub const requests_max: u32 = 16;
const descriptors_max: u32 = 3;
const repeat_ms: u32 = 250;
const repeat_ticks: i64 = repeat_ms * ticks_per_ms;
const rounds_max: u64 = 1 << 48;
const stack_bytes: u32 = 128 * 1024;
const ticks_per_ms: i64 = @divExact(media.ticks_per_second, std.time.ms_per_s);

comptime {
    assert(repeat_ms > 0);
    assert(requests_max > 1);
    assert(rounds_max > 0);
    assert(ticks_per_ms > 0);
}

pub fn init(feed: *CameraFeed, options: *const Options) Error!void {
    assert(options.parameters.valid());

    const arrived = sys.event_open(.automatic) catch return error.FeedUnavailable;
    errdefer sys.close(arrived);

    const stopped = sys.event_open(.manual) catch return error.FeedUnavailable;
    errdefer comptime unreachable;

    feed.* = .{
        .arrived = arrived,
        .library = options.library,
        .link = null,
        .parameters = options.parameters,
        .paused = .init(false),
        .queue = options.queue,
        .requests = .empty,
        .stopped = stopped,
        .thread = null,
    };

    assert(feed.arrived != feed.stopped);
}

pub fn deinit(feed: *CameraFeed) void {
    assert(feed.thread == null);
    assert(feed.link == null);

    sys.close(feed.stopped);
    sys.close(feed.arrived);
    feed.* = undefined;
}

pub fn accept(feed: *CameraFeed, token: ?*com.Unknown) bool {
    assert(feed.thread != null);

    if (!feed.requests.add(.{ .token = token })) return false;

    sys.event_signal(feed.arrived);

    return true;
}

pub fn pause(feed: *CameraFeed, paused: bool) void {
    assert(feed.thread != null);

    feed.paused.store(paused, .release);
    sys.event_signal(feed.arrived);
}

pub fn start(feed: *CameraFeed) Error!void {
    assert(feed.thread == null);
    assert(feed.link == null);

    sys.event_clear(feed.stopped);
    feed.link = @as(Link, undefined);

    feed.link.?.init(feed.parameters) catch |err| switch (err) {
        error.ObjectUnavailable => feed.link = null,
    };

    const config: std.Thread.SpawnConfig = .{ .stack_size = stack_bytes };

    feed.thread = std.Thread.spawn(config, run, .{feed}) catch {
        feed.link_drop();

        return error.FeedUnavailable;
    };

    assert(feed.thread != null);
}

pub fn stop(feed: *CameraFeed) void {
    assert(feed.thread != null);

    sys.event_signal(feed.stopped);
    feed.thread.?.join();
    feed.thread = null;
    feed.requests.drain();
    feed.link_drop();

    assert(feed.link == null);
}

fn link_drop(feed: *CameraFeed) void {
    assert(feed.thread == null);

    if (feed.link) |*link| link.deinit();

    feed.link = null;

    assert(feed.link == null);
}

fn run(feed: *CameraFeed) void {
    assert(feed.arrived != feed.stopped);
    assert(feed.parameters.valid());

    var pace: Pace = .{ .delivered = 0, .fresh = false };

    for (0..rounds_max) |_| {
        const running = feed.round(&pace) catch |err| switch (err) {
            error.MediaRefused => {
                feed.queue.send_failure(com.error_failed);

                return;
            },
        };

        if (!running) return;
    }
}

fn round(feed: *CameraFeed, pace: *Pace) media.Error!bool {
    assert(pace.delivered >= 0);

    try feed.wait(pace);

    if (sys.ready(feed.stopped)) return false;

    if (feed.link) |*link| {
        link.reader.pulse();

        if (link.reader.take()) pace.fresh = true;
    }

    const now = feed.library.time();

    if (!pace.due(now)) return true;
    if (feed.paused.load(.acquire)) return true;

    const next = feed.requests.take() orelse return true;
    defer next.release();

    try feed.deliver(&next, now);

    assert(now >= pace.delivered);

    pace.* = .{ .delivered = now, .fresh = false };

    return true;
}

fn wait(feed: *CameraFeed, pace: *const Pace) media.Error!void {
    assert(pace.delivered >= 0);

    var descriptors: [descriptors_max]sys.Descriptor = undefined;
    var count: u32 = 2;

    descriptors[0] = feed.stopped;
    descriptors[1] = feed.arrived;

    if (feed.link) |*link| {
        descriptors[count] = link.frame;
        count += 1;
    }

    assert(count <= descriptors_max);

    const idle = feed.paused.load(.acquire) or !feed.requests.waiting();
    const timeout_ms: i32 = if (idle) repeat_ms else pace.remaining_ms(feed.library.time());

    sys.wait(descriptors[0..count], timeout_ms) catch return error.MediaRefused;
}

fn deliver(feed: *CameraFeed, answered: *const Request, now: i64) media.Error!void {
    assert(feed.parameters.valid());
    assert(now > 0);

    const bytes = feed.parameters.format.bytes();
    const content = try feed.library.buffer_create(bytes);
    defer com.release(content);

    const target = try content.open(bytes);

    if (feed.link) |*link| {
        @memcpy(target, link.reader.picture());
    } else {
        interface.packed_black_fill(target);
    }

    content.close();

    const sample = try feed.library.sample_create(content);
    defer com.release(sample);

    try media.check(sample.vtable.time_set(sample, now));
    try media.check(sample.vtable.duration_set(sample, feed.parameters.duration()));

    if (answered.token) |token| {
        try media.Attributes.of(sample).set(&.{
            .{ .key = &media.key_token, .value = .{ .object = token } },
        });
    }

    try feed.queue.send(.sample, .{ .object = com.unknown_of(sample) });
}
