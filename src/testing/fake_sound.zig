const std = @import("std");

const mantra = @import("mantra");

const duplex = @import("../duplex.zig");
const effect_mixer = @import("../effect_mixer.zig");
const platform = @import("../platform.zig");

const assert = std.debug.assert;

const CapacityError = mantra.CapacityError;
const Coverage = platform.interface.Coverage;
const Device = mantra.Device;
const Direction = mantra.Direction;
const PlatformError = mantra.PlatformError;
const RequestError = mantra.RequestError;
const Stream = mantra.Stream;
const StreamError = effect_mixer.StreamError;

const FakeSound = @This();

coverage: std.enums.EnumArray(Direction, Coverage),
covered: std.enums.EnumArray(Direction, bool),
devices: [device_count]FakeDevice,
input: [samples_max]f32,
listener: ?Listener,
output: [samples_max]f32,
present: bool,

pub const Descriptor = platform.interface.Descriptor;

pub const Options = struct {
    rate: u32,
};

pub const Name = enum(u8) {
    microphone = 0,
    microphone_second = 1,
    speaker = 2,
    speaker_second = 3,

    pub fn direction(name: Name) Direction {
        const result: Direction = switch (name) {
            .microphone, .microphone_second => .capture,
            .speaker, .speaker_second => .render,
        };

        assert(result.is_valid());

        return result;
    }

    pub fn id(name: Name) Device.Id {
        const result = Device.Id.init(name.direction(), @tagName(name)) catch |err| {
            std.debug.panic("the fake device name is refused: {t}", .{err});
        };

        assert(result.is_valid());
        assert(result.direction == name.direction());

        return result;
    }
};

pub const FakeDevice = struct {
    effect: duplex.Effect,
    endpoints: std.enums.EnumArray(effect_mixer.Target.Kind, u32),
    format: duplex.Format,
    generation: u32,
    holds: u32,
    installed: bool,
    is_default: bool,
    locked: bool,
    name: Name,
    programs: u32,
    region: duplex.Region align(64),
    written: u32,
};

pub const Hold = struct {
    device: *FakeDevice,
    generation: u32,

    pub fn alive(hold: *const Hold) bool {
        assert(hold.device.name.direction() == .capture);
        assert(hold.generation <= hold.device.generation);

        return hold.generation == hold.device.generation;
    }

    pub fn close(hold: *Hold) void {
        assert(hold.device.name.direction() == .capture);

        if (hold.alive()) {
            assert(hold.device.holds > 0);

            hold.device.holds -= 1;
        }

        hold.* = undefined;
    }
};

pub const Endpoint = struct {
    device: *FakeDevice,
    kind: effect_mixer.Target.Kind,

    pub fn close(endpoint: *Endpoint) void {
        assert(endpoint.kind != .microphone);

        const count = endpoint.device.endpoints.getPtr(endpoint.kind);

        assert(count.* > 0);

        count.* -= 1;
        endpoint.* = undefined;
    }

    pub fn pump(endpoint: *Endpoint) void {
        assert(endpoint.kind != .microphone);
        assert(endpoint.device.endpoints.get(endpoint.kind) > 0);
    }

    pub fn read(endpoint: *Endpoint, samples: []f32) u32 {
        assert(samples.len > 0);
        assert(endpoint.device.endpoints.get(endpoint.kind) > 0);

        return 0;
    }

    pub fn write(endpoint: *Endpoint, samples: []const f32) void {
        assert(endpoint.kind == .endpoint);
        assert(samples.len % channels == 0);

        endpoint.device.written += @intCast(samples.len);
    }

    pub fn status(endpoint: *const Endpoint) Stream.Status {
        assert(endpoint.kind != .microphone);
        assert(endpoint.device.endpoints.get(endpoint.kind) > 0);

        return .{
            .available = 0,
            .killed = false,
            .overflows = 0,
            .requested = 0,
            .underflows = 0,
        };
    }
};

const Listener = struct {
    context: *anyopaque,
    invoke: *const fn (*anyopaque, Device.Event) void,
};

const channels: u32 = 2;
const device_count = @typeInfo(Name).@"enum".field_names.len;
const samples_max: u32 = 4096;

pub fn init(sound: *FakeSound, options: *const Options) PlatformError!void {
    assert(options.rate >= duplex.rate_min);
    assert(@divFloor(options.rate, 100) * channels <= samples_max);

    sound.coverage = .initFill(.unknown);
    sound.covered = .initFill(false);
    sound.listener = null;
    sound.present = true;

    for (&sound.devices, 0..) |*device, index| {
        const name: Name = @fromBackingInt(@as(u8, @intCast(index)));

        device.is_default = name == .microphone or name == .speaker;
        device.name = name;
        device.endpoints = .initFill(0);

        device.format = .{
            .channels = channels,
            .frames_max = @divFloor(options.rate, 100),
            .rate = options.rate,
        };

        device.generation = 0;
        device.holds = 0;
        device.installed = true;
        device.locked = false;
        device.programs = 0;
        device.region = std.mem.zeroes(duplex.Region);
        device.written = 0;
    }
}

pub fn deinit(sound: *FakeSound) void {
    assert(sound.listener == null);
    assert(sound.present);

    for (&sound.devices) |*device| {
        assert(device.holds == 0);

        for (std.enums.values(effect_mixer.Target.Kind)) |kind| {
            assert(device.endpoints.get(kind) == 0);
        }
    }

    sound.present = false;
}

pub fn enumerate(
    sound: *FakeSound,
    list: *Device.List,
    direction: Direction,
) (CapacityError || PlatformError)!void {
    assert(direction.is_valid());
    assert(list.count == 0);

    for (&sound.devices) |*device| {
        if (device.name.direction() != direction) continue;

        const id = device.name.id();
        const options: Device.Options = .{ .is_default = device.is_default, .state = .unknown };

        try list.append(.init(id, @tagName(device.name), options));
    }
}

pub fn default(
    sound: *FakeSound,
    direction: Direction,
) (CapacityError || PlatformError || RequestError)!Device.Id {
    assert(direction.is_valid());
    assert(sound.present);

    for (&sound.devices) |*device| {
        if (device.name.direction() != direction) continue;
        if (device.is_default) return device.name.id();
    }

    return error.DefaultMissing;
}

pub fn subscribe(
    sound: *FakeSound,
    comptime Owner: type,
    owner: *Owner,
    comptime callback: fn (*Owner, Device.Event, ?Direction) void,
) PlatformError!void {
    assert(sound.listener == null);
    assert(sound.present);

    const Relay = struct {
        fn invoke(context: *anyopaque, event: Device.Event) void {
            const target: *Owner = @ptrCast(@alignCast(context));

            callback(target, event, null);
        }
    };

    sound.listener = .{ .context = owner, .invoke = Relay.invoke };
}

pub fn unsubscribe(sound: *FakeSound) void {
    assert(sound.is_subscribed());

    sound.listener = null;

    assert(!sound.is_subscribed());
}

pub fn is_subscribed(sound: *FakeSound) bool {
    assert(sound.present);

    return sound.listener != null;
}

pub fn descriptor(sound: *FakeSound) Descriptor {
    assert(sound.present);

    return platform.interface.descriptor_decode(3);
}

pub fn cover(sound: *FakeSound, direction: Direction) void {
    assert(direction.is_valid());
    assert(sound.present);

    sound.covered.set(direction, true);
}

pub fn coverage_of(sound: *FakeSound, direction: Direction) Coverage {
    assert(direction.is_valid());
    assert(sound.present);

    return sound.coverage.get(direction);
}

pub fn coverage_set(sound: *FakeSound, direction: Direction, coverage: Coverage) void {
    assert(sound.covered.get(direction));
    assert(sound.coverage.get(direction) != coverage);

    sound.coverage.set(direction, coverage);
    sound.notify(.state_changed);
}

pub fn region_of(sound: *FakeSound, id: *const Device.Id) ?*duplex.Region {
    assert(id.is_valid());
    assert(sound.present);

    const found = sound.device_of(id) orelse return null;

    return if (found.installed) &found.region else null;
}

pub fn region_pin(sound: *FakeSound, id: *const Device.Id, pinned: bool) void {
    assert(id.is_valid());

    const found = sound.device_of(id) orelse unreachable;

    assert(found.installed);

    if (pinned) assert(found.locked);
}

pub fn regions_decline(sound: *FakeSound) void {
    assert(sound.present);
    assert(sound.is_subscribed());

    for (&sound.devices) |*device| duplex.decline(&device.region);
}

pub fn hold_open(sound: *FakeSound, id: *const Device.Id) StreamError!Hold {
    assert(id.is_valid());
    assert(id.direction == .capture);

    const found = sound.device_of(id) orelse return error.DeviceUnknown;

    found.holds += 1;

    return .{ .device = found, .generation = found.generation };
}

pub fn endpoint_open(
    sound: *FakeSound,
    endpoint: *Endpoint,
    target: *const effect_mixer.Target,
    options: *const Stream.Options,
) StreamError!void {
    assert(options.is_valid());
    assert(target.kind == .endpoint or target.kind == .monitor);

    const found = sound.device_of(&target.id) orelse return error.DeviceUnknown;

    found.endpoints.getPtr(target.kind).* += 1;
    endpoint.* = .{ .device = found, .kind = target.kind };
}

pub fn device_named(sound: *FakeSound, name: Name) *FakeDevice {
    assert(@backingInt(name) < device_count);

    const result = &sound.devices[@backingInt(name)];

    assert(result.name == name);

    return result;
}

pub fn default_set(sound: *FakeSound, name: Name) void {
    assert(!sound.device_named(name).is_default);

    for (&sound.devices) |*other| {
        if (other.name.direction() == name.direction()) other.is_default = other.name == name;
    }

    assert(sound.device_named(name).is_default);

    sound.notify(.default_changed);
}

pub fn program_start(sound: *FakeSound, name: Name) void {
    const found = sound.device_named(name);

    assert(found.programs < std.math.maxInt(u32));

    found.programs += 1;

    assert(found.programs > 0);
}

pub fn program_stop(sound: *FakeSound, name: Name) void {
    const found = sound.device_named(name);

    assert(found.programs > 0);
    assert(found.locked or !found.installed);

    found.programs -= 1;
}

pub fn restart(sound: *FakeSound, name: Name) void {
    const found = sound.device_named(name);

    assert(found.generation < std.math.maxInt(u32));
    assert(found.name.direction() == .capture);

    found.generation += 1;
    found.holds = 0;

    sound.settle();
    sound.notify(.state_changed);
}

pub fn settle(sound: *FakeSound) void {
    assert(sound.present);

    for (&sound.devices) |*other| {
        const wanted = other.installed and other.holds + other.programs > 0;

        if (wanted == other.locked) continue;

        other.locked = wanted;

        if (wanted) {
            const options: duplex.Lock = .{ .expected = sound.present, .format = other.format };

            other.effect.lock(&other.region, &options);
        } else {
            other.effect.unlock();
        }

        sound.notify(.state_changed);
    }

    for (&sound.devices) |*other| assert(other.locked == duplex.running(&other.region));
}

pub fn period(sound: *FakeSound, name: Name, level: f32) []const f32 {
    const found = sound.device_named(name);
    const count = found.format.frames_max * found.format.channels;

    assert(found.locked);
    assert(count <= samples_max);
    assert(@abs(level) <= 1);

    @memset(sound.input[0..count], level);

    const block: duplex.Block = .{
        .input = sound.input[0..count],
        .output = sound.output[0..count],
    };

    _ = found.effect.process(&block);

    return sound.output[0..count];
}

fn device_of(sound: *FakeSound, id: *const Device.Id) ?*FakeDevice {
    assert(id.is_valid());
    assert(sound.present);

    const name = std.meta.stringToEnum(Name, id.slice()) orelse return null;

    if (name.direction() != id.direction) return null;

    return sound.device_named(name);
}

fn notify(sound: *FakeSound, event: Device.Event) void {
    assert(event.is_valid());
    assert(sound.present);

    const listener = sound.listener orelse return;

    listener.invoke(listener.context, event);
}
