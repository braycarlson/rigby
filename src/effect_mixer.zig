const std = @import("std");

const mantra = @import("mantra");

const audio = @import("audio.zig");
const duplex = @import("duplex.zig");
const EffectLink = @import("effect_link.zig");
const platform = @import("platform.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.mixer);

const CapacityError = mantra.CapacityError;
const Coverage = platform.interface.Coverage;
const Device = mantra.Device;
const Direction = mantra.Direction;
const PlatformError = mantra.PlatformError;
const RequestError = mantra.RequestError;
const Stream = mantra.Stream;

pub const StreamError = error{
    AccessDenied,
    DeviceUnknown,
    ServiceUnavailable,
};

pub const Target = struct {
    id: Device.Id,
    kind: Kind,

    pub const Kind = enum {
        endpoint,
        microphone,
        monitor,
        speaker,

        fn direction(kind: Kind, stream: Direction) Direction {
            assert(stream.is_valid());

            const result: Direction = switch (kind) {
                .endpoint => stream,
                .microphone => .capture,
                .monitor, .speaker => .render,
            };

            assert(result.is_valid());

            return result;
        }
    };

    fn of(options: *const Stream.Options) (CapacityError || RequestError)!Target {
        const name = options.device;

        assert(name.len > 0);
        assert(options.is_valid());

        const suffixes = [_]struct { kind: Kind, text: []const u8 }{
            .{ .kind = .microphone, .text = audio.pipeline.effect_microphone_suffix },
            .{ .kind = .monitor, .text = audio.pipeline.monitor_suffix },
            .{ .kind = .speaker, .text = audio.pipeline.effect_speaker_suffix },
        };

        for (suffixes) |suffix| {
            if (!std.mem.endsWith(u8, name, suffix.text)) continue;

            const id = name[0 .. name.len - suffix.text.len];
            const direction = suffix.kind.direction(options.direction);

            return .{ .id = try Device.Id.init(direction, id), .kind = suffix.kind };
        }

        return .{ .id = try Device.Id.init(options.direction, name), .kind = .endpoint };
    }
};

pub fn EffectMixerType(comptime Platform: type) type {
    comptime assert(@hasDecl(Platform, "Descriptor"));
    comptime assert(@hasDecl(Platform, "Endpoint"));
    comptime assert(@hasDecl(Platform, "Hold"));
    comptime assert(@hasDecl(Platform, "Options"));

    return struct {
        held: ?Held,
        links: [link_count_max]Link,
        platform: Platform,
        slots: [slot_count_max]Slot,

        const Mixer = @This();

        pub const Descriptor = Platform.Descriptor;
        pub const Options = Platform.Options;

        const Held = struct {
            hold: Platform.Hold,
            id: Device.Id,
        };

        const Link = struct {
            duplex: EffectLink,
            id: Device.Id,
            input: bool,
            output: bool,

            fn open(link: *const Link) bool {
                return link.input or link.output;
            }
        };

        const Slot = union(enum) {
            endpoint: Platform.Endpoint,
            input: u8,
            output: u8,
            vacant,
        };

        pub const capabilities: mantra.Capabilities = .{
            .modules = false,
            .states = true,
            .streams = true,
        };

        pub fn init(mixer: *Mixer, options: Options) PlatformError!void {
            comptime assert(slot_count_max > 2 * link_count_max);
            comptime assert(@sizeOf(@TypeOf(options)) <= 16);

            try mixer.platform.init(&options);

            mixer.held = null;

            for (&mixer.links) |*link| {
                link.input = false;
                link.output = false;
            }

            for (&mixer.slots) |*slot| slot.* = .vacant;

            assert(!mixer.is_subscribed());
        }

        pub fn deinit(mixer: *Mixer) void {
            assert(!mixer.is_subscribed());

            for (&mixer.links) |*link| assert(!link.open());
            for (&mixer.slots) |*slot| assert(slot.* == .vacant);

            mixer.hold_end();
            mixer.platform.deinit();
        }

        pub fn enumerate(
            mixer: *Mixer,
            list: *Device.List,
            direction: Direction,
        ) (CapacityError || PlatformError)!void {
            assert(direction.is_valid());
            assert(list.count == 0);

            try mixer.platform.enumerate(list, direction);

            for (list.slice()) |*device| assert(device.id.direction == direction);
        }

        pub fn default(
            mixer: *Mixer,
            direction: Direction,
        ) (CapacityError || PlatformError || RequestError)!Device.Id {
            assert(direction.is_valid());

            const result = try mixer.platform.default(direction);

            assert(result.is_valid());
            assert(result.direction == direction);

            return result;
        }

        pub fn get_state(
            mixer: *Mixer,
            id: *const Device.Id,
        ) (PlatformError || RequestError)!Device.State {
            comptime assert(capabilities.states);

            assert(id.is_valid());

            const region = mixer.platform.region_of(id) orelse return .unknown;

            return if (duplex.running(region)) .running else .idle;
        }

        pub fn cover(mixer: *Mixer, direction: Direction) void {
            comptime assert(capabilities.states);

            assert(direction.is_valid());

            mixer.platform.cover(direction);
        }

        pub fn coverage(mixer: *Mixer, direction: Direction) Coverage {
            comptime assert(capabilities.states);

            assert(direction.is_valid());

            return mixer.platform.coverage_of(direction);
        }

        pub fn decline(mixer: *Mixer, id: *const Device.Id) void {
            comptime assert(capabilities.states);

            assert(id.is_valid());

            const region = mixer.platform.region_of(id) orelse return;

            duplex.decline(region);
        }

        pub fn hold(mixer: *Mixer, id: *const Device.Id) void {
            assert(id.is_valid());
            assert(id.direction == .capture);

            if (mixer.is_held(id)) {
                if (mixer.held.?.hold.alive()) return;
            }

            mixer.hold_end();

            const opened = mixer.platform.hold_open(id) catch |err| {
                return log.warn("the microphone {s} did not start: {t}", .{ id.slice(), err });
            };

            mixer.held = .{ .hold = opened, .id = id.* };

            assert(mixer.is_held(id));
        }

        pub fn hold_end(mixer: *Mixer) void {
            const held = if (mixer.held) |*value| value else return;

            assert(held.id.is_valid());

            held.hold.close();
            mixer.held = null;

            assert(mixer.held == null);
        }

        pub fn is_held(mixer: *const Mixer, id: *const Device.Id) bool {
            assert(id.is_valid());

            const held = if (mixer.held) |*value| value else return false;

            assert(held.id.direction == .capture);

            return held.id.eql(id);
        }

        pub fn leave(mixer: *Mixer) void {
            comptime assert(capabilities.states);

            assert(mixer.is_subscribed());

            mixer.platform.regions_decline();
        }

        pub fn subscribe(
            mixer: *Mixer,
            comptime Owner: type,
            owner: *Owner,
            comptime callback: fn (*Owner, Device.Event, ?Direction) void,
        ) PlatformError!void {
            assert(!mixer.is_subscribed());

            try mixer.platform.subscribe(Owner, owner, callback);

            assert(mixer.is_subscribed());
        }

        pub fn unsubscribe(mixer: *Mixer) void {
            assert(mixer.is_subscribed());

            mixer.platform.unsubscribe();

            assert(!mixer.is_subscribed());
        }

        pub fn is_subscribed(mixer: *Mixer) bool {
            return mixer.platform.is_subscribed();
        }

        pub fn open_stream(
            mixer: *Mixer,
            options: *const Stream.Options,
        ) (CapacityError || PlatformError || RequestError)!Stream.Handle {
            assert(options.is_valid());

            const target = try Target.of(options);

            const index = for (&mixer.slots, 0..) |*slot, index| {
                if (slot.* == .vacant) break index;
            } else return error.StreamsExhausted;

            const slot = &mixer.slots[index];

            switch (target.kind) {
                .endpoint, .monitor => {
                    slot.* = .{ .endpoint = undefined };
                    errdefer slot.* = .vacant;

                    try mixer.platform.endpoint_open(&slot.endpoint, &target, options);
                },
                .microphone, .speaker => slot.* = try mixer.link_open(&target, options.direction),
            }

            assert(slot.* != .vacant);

            return @fromBackingInt(@as(u8, @intCast(index)));
        }

        pub fn close_stream(mixer: *Mixer, handle: Stream.Handle) PlatformError!void {
            comptime assert(capabilities.streams);

            assert(@backingInt(handle) < slot_count_max);

            const slot = mixer.slot_of(handle);

            switch (slot.*) {
                .endpoint => |*endpoint| endpoint.close(),
                .input => |index| mixer.link_close(index, .capture),
                .output => |index| mixer.link_close(index, .render),
                .vacant => unreachable,
            }

            slot.* = .vacant;

            assert(slot.* == .vacant);
        }

        pub fn pump_streams(mixer: *Mixer) PlatformError!void {
            comptime assert(capabilities.streams);

            assert(mixer.slots.len == slot_count_max);

            for (&mixer.slots) |*slot| {
                switch (slot.*) {
                    .endpoint => |*endpoint| endpoint.pump(),
                    .input, .output, .vacant => {},
                }
            }
        }

        pub fn read_stream(mixer: *Mixer, handle: Stream.Handle, samples: []f32) u32 {
            assert(@backingInt(handle) < slot_count_max);
            assert(samples.len > 0);

            const slot = mixer.slot_of(handle);

            const result = switch (slot.*) {
                .endpoint => |*endpoint| endpoint.read(samples),
                .input => |index| mixer.links[index].duplex.read(samples),
                .output, .vacant => unreachable,
            };

            assert(result <= samples.len);

            return result;
        }

        pub fn write_stream(
            mixer: *Mixer,
            handle: Stream.Handle,
            samples: []const f32,
        ) PlatformError!u32 {
            assert(@backingInt(handle) < slot_count_max);
            assert(samples.len <= mantra.limits.stream_ring_samples);

            const slot = mixer.slot_of(handle);

            switch (slot.*) {
                .endpoint => |*endpoint| endpoint.write(samples),
                .input, .vacant => unreachable,
                .output => |index| mixer.links[index].duplex.write(samples),
            }

            return @intCast(samples.len);
        }

        pub fn get_stream_status(mixer: *Mixer, handle: Stream.Handle) Stream.Status {
            comptime assert(capabilities.streams);

            assert(@backingInt(handle) < slot_count_max);

            const slot = mixer.slot_of(handle);

            return switch (slot.*) {
                .endpoint => |*endpoint| endpoint.status(),
                .input, .output => |index| .{
                    .available = 0,
                    .killed = !mixer.links[index].duplex.live(),
                    .overflows = 0,
                    .requested = 0,
                    .underflows = mixer.links[index].duplex.starved,
                },
                .vacant => unreachable,
            };
        }

        pub fn get_stream_descriptor(mixer: *Mixer) ?Descriptor {
            assert(mixer.slots.len == slot_count_max);

            return mixer.platform.descriptor();
        }

        fn slot_of(mixer: *Mixer, handle: Stream.Handle) *Slot {
            assert(@backingInt(handle) < slot_count_max);

            const slot = &mixer.slots[@backingInt(handle)];

            assert(slot.* != .vacant);

            return slot;
        }

        fn link_open(mixer: *Mixer, target: *const Target, half: Direction) RequestError!Slot {
            assert(half.is_valid());
            assert(target.kind == .microphone or target.kind == .speaker);

            const index = try mixer.link_index(&target.id);
            const link = &mixer.links[index];

            if (!link.open()) try mixer.link_attach(link, &target.id);

            switch (half) {
                .capture => {
                    assert(!link.input);
                    link.input = true;

                    return .{ .input = index };
                },
                .render => {
                    assert(!link.output);
                    link.output = true;

                    return .{ .output = index };
                },
            }
        }

        fn link_attach(mixer: *Mixer, link: *Link, id: *const Device.Id) RequestError!void {
            assert(!link.open());
            assert(id.is_valid());

            const region = mixer.platform.region_of(id) orelse return error.DeviceUnknown;

            const direction: EffectLink.Direction = switch (id.direction) {
                .capture => .capture,
                .render => .render,
            };

            link.duplex.attach(region, direction) catch |err| {
                log.warn("the effect on {s} refused rigby: {t}", .{ id.slice(), err });
                duplex.decline(region);

                return error.DeviceUnknown;
            };

            link.id = id.*;
            mixer.platform.region_pin(id, true);
        }

        fn link_index(mixer: *Mixer, id: *const Device.Id) RequestError!u8 {
            assert(id.is_valid());
            assert(mixer.links.len == link_count_max);

            var vacant: ?u8 = null;

            for (&mixer.links, 0..) |*link, index| {
                if (!link.open()) {
                    if (vacant == null) vacant = @intCast(index);

                    continue;
                }

                if (link.id.eql(id)) return @intCast(index);
            }

            return vacant orelse error.DeviceUnknown;
        }

        fn link_close(mixer: *Mixer, index: u8, half: Direction) void {
            assert(index < link_count_max);

            const link = &mixer.links[index];

            assert(link.open());

            switch (half) {
                .capture => link.input = false,
                .render => link.output = false,
            }

            if (link.open()) return;

            link.duplex.detach();
            mixer.platform.region_pin(&link.id, false);
        }
    };
}

const link_count_max: u32 = 2;
const slot_count_max: u32 = mantra.limits.stream_count_max;

const testing = std.testing;

test "a stream name says which part of a device it means" {
    const id = "{0.0.1.00000000}.{5b5c1d6c-39aa-4e21-9d5c-0a1b2c3d4e5f}";

    const cases = [_]struct { kind: Target.Kind, name: []const u8, side: Direction }{
        .{ .kind = .endpoint, .name = id, .side = .render },
        .{ .kind = .microphone, .name = id ++ ".microphone", .side = .capture },
        .{ .kind = .monitor, .name = id ++ ".monitor", .side = .render },
        .{ .kind = .speaker, .name = id ++ ".speaker", .side = .render },
    };

    for (cases) |case| {
        const target = try Target.of(&.{
            .channels = 1,
            .device = case.name,
            .direction = .render,
            .name = "test",
        });

        try testing.expectEqual(case.kind, target.kind);
        try testing.expectEqual(case.side, target.id.direction);
        try testing.expectEqualStrings(id, target.id.slice());
    }
}
