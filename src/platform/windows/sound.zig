const std = @import("std");

const mantra = @import("mantra");

const com = @import("com.zig");
const duplex = @import("../../duplex.zig");
const EffectCoverage = @import("effect_coverage.zig");
const effect_mixer = @import("../../effect_mixer.zig");
const effect_objects = @import("effect_objects.zig");
const Effects = @import("effects.zig");
const EndpointStream = @import("endpoint_stream.zig");
const interface = @import("../interface.zig");
const sys = @import("sys.zig");
const wasapi = @import("wasapi.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const literal = std.unicode.utf8ToUtf16LeStringLiteral;
const log = std.log.scoped(.sound);

const CapacityError = mantra.CapacityError;
const Coverage = interface.Coverage;
const Device = mantra.Device;
const Direction = mantra.Direction;
const Identity = effect_objects.Identity;
const PlatformError = mantra.PlatformError;
const RequestError = mantra.RequestError;
const Stream = mantra.Stream;
const StreamError = effect_mixer.StreamError;

const Sound = @This();

base: mantra.Mixer,
coverage: EffectCoverage,
effects: Effects,
enumerator: *wasapi.DeviceEnumerator,
task: ?win32.HANDLE,

pub const Descriptor = sys.Descriptor;
pub const Endpoint = EndpointStream;
pub const Hold = EndpointStream.Hold;
pub const Options = mantra.Mixer.Options;

pub fn init(sound: *Sound, options: *const Options) PlatformError!void {
    comptime assert(!mantra.Mixer.capabilities.streams);
    comptime assert(!mantra.Mixer.capabilities.modules);

    try sound.base.init(options.*);
    errdefer sound.base.deinit();

    sound.effects.init() catch |err| {
        switch (err) {
            error.EffectsOwned => log.warn("another user's rigby has the microphone", .{}),
            error.EffectsUnavailable => log.warn("the effect's events did not open", .{}),
        }

        return error.ServiceUnavailable;
    };

    errdefer sound.effects.deinit();

    sound.enumerator = com.create(
        wasapi.DeviceEnumerator,
        &wasapi.DeviceEnumerator.class,
    ) orelse return error.ServiceUnavailable;

    errdefer com.release(sound.enumerator);

    sound.coverage.init(sound.effects.events.state) catch |err| switch (err) {
        error.CoverageUnavailable => return error.ServiceUnavailable,
    };

    var index: u32 = 0;

    sound.task = win32.AvSetMmThreadCharacteristicsW(literal("Pro Audio"), &index);

    if (sound.task == null) log.warn("the audio thread runs without a raised priority", .{});

    assert(!sound.is_subscribed());
}

pub fn deinit(sound: *Sound) void {
    assert(!sound.is_subscribed());

    if (sound.task) |task| {
        const reverted = win32.AvRevertMmThreadCharacteristics(task);

        assert(reverted != win32.FALSE);
    }

    sound.coverage.deinit();
    com.release(sound.enumerator);
    sound.effects.deinit();
    sound.base.deinit();
}

pub fn cover(sound: *Sound, direction: Direction) void {
    assert(direction.is_valid());

    sound.coverage.want(direction);
}

pub fn coverage_of(sound: *Sound, direction: Direction) Coverage {
    comptime assert(@sizeOf(Coverage) == @sizeOf(u8));

    assert(direction.is_valid());

    return sound.coverage.of(direction);
}

pub fn enumerate(
    sound: *Sound,
    list: *Device.List,
    direction: Direction,
) (CapacityError || PlatformError)!void {
    assert(direction.is_valid());
    assert(list.count == 0);

    return sound.base.enumerate(list, direction);
}

pub fn default(
    sound: *Sound,
    direction: Direction,
) (CapacityError || PlatformError || RequestError)!Device.Id {
    assert(direction.is_valid());

    const result = try sound.base.default(direction);

    assert(result.direction == direction);

    return result;
}

pub fn subscribe(
    sound: *Sound,
    comptime Owner: type,
    owner: *Owner,
    comptime callback: fn (*Owner, Device.Event, ?Direction) void,
) PlatformError!void {
    assert(!sound.is_subscribed());
    assert(!sound.effects.watching());

    const Relay = struct {
        fn invoke(target: *Owner) void {
            comptime assert(@typeInfo(Owner) == .@"struct");

            callback(target, .state_changed, null);
        }
    };

    try sound.base.subscribe(Owner, owner, callback);
    errdefer sound.base.unsubscribe();

    sound.effects.watch(Owner, owner, Relay.invoke) catch |err| switch (err) {
        error.EffectsOwned, error.EffectsUnavailable => return error.ThreadSpawnFailed,
    };

    assert(sound.is_subscribed());
}

pub fn unsubscribe(sound: *Sound) void {
    assert(sound.is_subscribed());

    sound.effects.unwatch();
    sound.base.unsubscribe();

    assert(!sound.is_subscribed());
}

pub fn is_subscribed(sound: *Sound) bool {
    const result = sound.base.is_subscribed();

    assert(sound.effects.watching() == result);

    return result;
}

pub fn descriptor(sound: *Sound) Descriptor {
    const events = &sound.effects.events;

    assert(events.audio != events.state);
    assert(events.audio != events.stop);

    return events.audio;
}

pub fn region_of(sound: *Sound, id: *const Device.Id) ?*duplex.Region {
    assert(id.is_valid());

    const identity = Identity.of(id.slice()) orelse return null;

    assert(identity.valid());

    return sound.effects.region_of(&identity);
}

pub fn region_pin(sound: *Sound, id: *const Device.Id, pinned: bool) void {
    assert(id.is_valid());

    const identity = Identity.of(id.slice()) orelse unreachable;

    assert(identity.valid());

    sound.effects.pin(&identity, pinned);
}

pub fn regions_decline(sound: *Sound) void {
    assert(sound.is_subscribed());
    assert(sound.effects.watching());

    sound.effects.decline_all();
}

pub fn hold_open(sound: *Sound, id: *const Device.Id) StreamError!Hold {
    assert(id.is_valid());
    assert(id.direction == .capture);

    const device = try sound.device_open(id);
    defer com.release(device);

    return Hold.open(device, .capture);
}

pub fn endpoint_open(
    sound: *Sound,
    endpoint: *Endpoint,
    target: *const effect_mixer.Target,
    options: *const Stream.Options,
) StreamError!void {
    assert(options.is_valid());
    assert(target.kind == .endpoint or target.kind == .monitor);

    const device = try sound.device_open(&target.id);
    defer com.release(device);

    const kind: EndpointStream.Kind = switch (options.direction) {
        .capture => if (target.kind == .monitor) .loopback else .capture,
        .render => .render,
    };

    try endpoint.open(device, &.{
        .channels = options.channels,
        .event = sound.descriptor(),
        .kind = kind,
    });
}

fn device_open(sound: *Sound, id: *const Device.Id) StreamError!*wasapi.Device {
    comptime assert(sys.path_length_max >= mantra.limits.id_bytes_max);

    assert(id.is_valid());

    var buffer: sys.PathWide = undefined;
    var slot: com.Slot = .empty;
    const text = sys.path_wide(&buffer, id.slice()) catch return error.DeviceUnknown;
    const status = sound.enumerator.vtable.device(sound.enumerator, text.ptr, &slot);

    if (com.failed(status)) return error.DeviceUnknown;

    return slot.take(wasapi.Device) orelse error.DeviceUnknown;
}
