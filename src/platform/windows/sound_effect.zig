const std = @import("std");

const apo = @import("apo.zig");
const com = @import("com.zig");
const duplex = @import("../../duplex.zig");
const effect_objects = @import("effect_objects.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;

const GUID = win32.GUID;
const HRESULT = win32.HRESULT;
const Identity = effect_objects.Identity;
const Section = effect_objects.Section;

const SoundEffect = @This();

inner: com.Unknown,
object: apo.Object,
realtime: apo.Realtime,
configuration: apo.Configuration,
effects: apo.SystemEffects,
outer: *com.Unknown,
channels: u32,
identity: ?Identity,
link: ?Link,
references: std.atomic.Value(u32),

const Link = struct {
    audio: sys.Descriptor,
    effect: duplex.Effect,
    section: Section,
    state: sys.Descriptor,

    fn init(
        link: *Link,
        identity: *const Identity,
        format: duplex.Format,
    ) effect_objects.Error!void {
        assert(format.valid());
        assert(identity.valid());

        const section = try Section.open_shared(identity);
        errdefer section.close();

        const audio = try effect_objects.event_open(.audio);
        errdefer sys.close(audio.descriptor);

        const state = try effect_objects.event_open(.state);
        errdefer comptime unreachable;

        link.audio = audio.descriptor;
        link.section = section;
        link.state = state.descriptor;

        link.effect.lock(section.region, &.{
            .expected = effect_objects.present(),
            .format = format,
        });

        sys.event_signal(link.state);
    }

    fn deinit(link: *Link) void {
        assert(link.audio != link.state);
        assert(link.effect.region == link.section.region);

        link.effect.unlock();
        sys.event_signal(link.state);
        sys.close(link.state);
        sys.close(link.audio);
        link.section.close();
        link.* = undefined;
    }

    fn process(link: *Link, block: *const duplex.Block) void {
        assert(block.output.len > 0);
        assert(link.effect.region == link.section.region);

        switch (link.effect.process(block)) {
            .exchanged => sys.event_signal(link.audio),
            .idle => {},
            .stalled => sys.event_signal(link.state),
        }
    }
};

pub const class = com.guid(class_text);

pub const class_text = std.fmt.comptimePrint(
    "8F2C5A64-3B1D-4E0A-9C47-7269676279{X:0>2}",
    .{duplex.version},
);

const name = std.unicode.utf8ToUtf16LeStringLiteral("rigby sound effect");

const ConfigurationFace = com.FaceType(SoundEffect, "configuration");
const EffectsFace = com.FaceType(SoundEffect, "effects");
const InnerFace = com.FaceType(SoundEffect, "inner");
const ObjectFace = com.FaceType(SoundEffect, "object");
const RealtimeFace = com.FaceType(SoundEffect, "realtime");

const configuration_table: apo.Configuration.Table = .{
    .base = ConfigurationFace.base,
    .lock = lock,
    .unlock = unlock,
};

const effects_table: apo.SystemEffects.Table = .{
    .base = EffectsFace.base,
    .list = effects_list,
};

const inner_table: com.UnknownTable = .{
    .query = inner_query,
    .reference = inner_reference,
    .release = inner_release,
};

const object_table: apo.Object.Table = .{
    .base = ObjectFace.base,
    .reset = reset,
    .latency = latency,
    .registration = registration,
    .initialize = initialize,
    .input_supported = supported,
    .output_supported = supported,
    .input_channels = input_channels,
};

const realtime_table: apo.Realtime.Table = .{
    .base = RealtimeFace.base,
    .process = process,
    .input_frames = frames_same,
    .output_frames = frames_same,
};

comptime {
    assert(name.len < @typeInfo(@FieldType(apo.Registration, "name")).array.len);
    assert(duplex.version > 0);
    assert(duplex.version <= std.math.maxInt(u8));
}

pub fn init(outer: ?*com.Unknown, id: *const GUID, slot: *com.Slot) HRESULT {
    assert(slot.object == null);

    const effect = std.heap.page_allocator.create(SoundEffect) catch |err| switch (err) {
        error.OutOfMemory => return com.error_memory,
    };

    effect.* = .{
        .inner = .{ .vtable = &inner_table },
        .object = .{ .vtable = &object_table },
        .realtime = .{ .vtable = &realtime_table },
        .configuration = .{ .vtable = &configuration_table },
        .effects = .{ .vtable = &effects_table },
        .outer = outer orelse &effect.inner,
        .channels = 0,
        .identity = null,
        .link = null,
        .references = .init(1),
    };

    assert(effect.alive());

    const status = inner_query(&effect.inner, id, slot);

    _ = inner_release(&effect.inner);

    return status;
}

pub fn query(effect: *SoundEffect, id: *const GUID, slot: *com.Slot) HRESULT {
    assert(effect.alive());
    assert(!id.eql(&class));

    return effect.outer.vtable.query(effect.outer, id, slot);
}

pub fn reference(effect: *SoundEffect) u32 {
    assert(effect.alive());

    const count = effect.outer.vtable.reference(effect.outer);

    assert(count > 0);

    return count;
}

pub fn release(effect: *SoundEffect) u32 {
    assert(effect.alive());
    assert(effect.inner.vtable == &inner_table);

    return effect.outer.vtable.release(effect.outer);
}

fn alive(effect: *const SoundEffect) bool {
    comptime assert(@offsetOf(SoundEffect, "references") % @alignOf(u32) == 0);

    assert(effect.object.vtable == &object_table);

    return effect.references.load(.acquire) > 0;
}

fn inner_query(
    inner: *const com.Unknown,
    id: *const GUID,
    slot: *com.Slot,
) callconv(.winapi) HRESULT {
    const effect = InnerFace.owner(inner);

    assert(effect.alive());

    if (id.eql(&com.Unknown.id)) {
        slot.object = @ptrCast(inner);

        _ = inner_reference(inner);

        return com.ok;
    }

    slot.object = effect.face(id);

    if (slot.object == null) return com.error_interface;

    _ = effect.reference();

    return com.ok;
}

fn inner_reference(inner: *const com.Unknown) callconv(.winapi) u32 {
    const before = InnerFace.owner(inner).references.fetchAdd(1, .acq_rel);

    assert(before > 0);
    assert(before < std.math.maxInt(u32));

    return before + 1;
}

fn inner_release(inner: *const com.Unknown) callconv(.winapi) u32 {
    const effect = InnerFace.owner(inner);

    assert(effect.alive());

    const before = effect.references.fetchSub(1, .acq_rel);

    assert(before > 0);

    if (before > 1) return before - 1;

    effect.link_drop();
    std.heap.page_allocator.destroy(effect);

    return 0;
}

fn face(effect: *SoundEffect, id: *const GUID) ?*const com.Object {
    assert(effect.alive());
    assert(!id.eql(&com.Unknown.id));

    if (id.eql(&apo.Configuration.id)) return @ptrCast(&effect.configuration);
    if (id.eql(&apo.Object.id)) return @ptrCast(&effect.object);
    if (id.eql(&apo.Realtime.id)) return @ptrCast(&effect.realtime);
    if (id.eql(&apo.SystemEffects.id)) return @ptrCast(&effect.effects);
    if (id.eql(&apo.SystemEffects.id_second)) return @ptrCast(&effect.effects);

    return null;
}

fn reset(object: *apo.Object) callconv(.winapi) HRESULT {
    const effect = ObjectFace.owner(object);

    assert(effect.alive());
    assert(object == &effect.object);

    return com.ok;
}

fn latency(object: *apo.Object, ticks: *i64) callconv(.winapi) HRESULT {
    const effect = ObjectFace.owner(object);

    assert(effect.alive());
    assert(object == &effect.object);

    ticks.* = 0;

    return com.ok;
}

fn registration(object: *apo.Object, slot: *apo.RegistrationSlot) callconv(.winapi) HRESULT {
    const effect = ObjectFace.owner(object);

    assert(effect.alive());
    assert(object == &effect.object);

    slot.registration = null;

    const memory = win32.CoTaskMemAlloc(@sizeOf(apo.Registration)) orelse {
        return com.error_memory;
    };

    const properties: *apo.Registration = @ptrCast(@alignCast(memory));

    properties.* = .{
        .class = class,
        .flags = apo.flags_default,
        .name = @splat(0),
        .copyright = @splat(0),
        .major = duplex.version,
        .minor = 0,
        .inputs_min = 1,
        .inputs_max = 1,
        .outputs_min = 1,
        .outputs_max = 1,
        .instances_max = std.math.maxInt(u32),
        .interface_count = 1,
        .interfaces = .{apo.Object.id},
    };

    @memcpy(properties.name[0..name.len], name);
    @memcpy(properties.copyright[0..name.len], name);

    slot.registration = properties;

    return com.ok;
}

fn initialize(
    object: *apo.Object,
    size: u32,
    initialization: ?*const apo.Initialization,
) callconv(.winapi) HRESULT {
    const effect = ObjectFace.owner(object);

    assert(effect.alive());
    assert(effect.link == null);

    if (size < @sizeOf(apo.Initialization)) return com.ok;

    const values = initialization orelse return com.ok;

    if (values.endpoint) |endpoint| effect.identity = identity_of(endpoint);

    return com.ok;
}

fn identity_of(endpoint: *com.PropertyStore) ?Identity {
    comptime assert(apo.key_endpoint_identity.id == 4);

    var value: com.PropertyVariant = .empty;

    const status = endpoint.vtable.get(endpoint, &apo.key_endpoint_identity, &value);
    defer value.clear();

    if (com.failed(status)) return null;
    if (value.kind != com.kind_text) return null;

    const text = value.value.text orelse return null;
    const result = Identity.of_wide(std.mem.span(text)) orelse return null;

    assert(result.valid());

    return result;
}

fn supported(
    object: *apo.Object,
    opposite: ?*apo.MediaType,
    requested: *apo.MediaType,
    slot: *com.Slot,
) callconv(.winapi) HRESULT {
    assert(ObjectFace.owner(object).alive());

    slot.* = .empty;

    var format: apo.Format = undefined;

    if (requested.vtable.uncompressed(requested, &format) != com.ok) {
        return apo.error_format_unsupported;
    }

    const other = opposite orelse {
        if (!format.subtype.eql(&apo.subtype_float)) return apo.error_format_unsupported;

        return answer(requested, com.ok, slot);
    };

    var wanted: apo.Format = undefined;

    if (other.vtable.uncompressed(other, &wanted) != com.ok) return apo.error_format_unsupported;

    const same = std.mem.eql(u8, std.mem.asBytes(&wanted), std.mem.asBytes(&format));

    return answer(other, if (same) com.ok else com.no, slot);
}

fn answer(media: *apo.MediaType, status: HRESULT, slot: *com.Slot) HRESULT {
    assert(!com.failed(status));
    assert(slot.object == null);

    _ = media.vtable.base.reference(@ptrCast(media));

    slot.object = @ptrCast(media);

    return status;
}

fn input_channels(object: *apo.Object, count: *u32) callconv(.winapi) HRESULT {
    const effect = ObjectFace.owner(object);

    assert(effect.alive());
    assert(effect.link == null or effect.channels > 0);

    count.* = effect.channels;

    return com.ok;
}

fn lock(
    configuration: *apo.Configuration,
    input_count: u32,
    inputs: *const apo.ConnectionList,
    output_count: u32,
    _: *const apo.ConnectionList,
) callconv(.winapi) HRESULT {
    const effect = ConfigurationFace.owner(configuration);

    assert(effect.alive());

    if (input_count != 1) return apo.error_format_unsupported;
    if (output_count != 1) return apo.error_format_unsupported;

    const media = inputs.first.format orelse return apo.error_format_unsupported;
    var format: apo.Format = undefined;

    if (media.vtable.uncompressed(media, &format) != com.ok) return apo.error_format_unsupported;
    if (format.channels == 0) return apo.error_format_unsupported;

    effect.link_drop();
    effect.channels = format.channels;
    effect.link_open(&format, inputs.first.frames_max);

    assert(effect.channels > 0);

    return com.ok;
}

fn unlock(configuration: *apo.Configuration) callconv(.winapi) HRESULT {
    const effect = ConfigurationFace.owner(configuration);

    assert(effect.alive());

    effect.link_drop();

    assert(effect.link == null);

    return com.ok;
}

fn link_open(effect: *SoundEffect, format: *const apo.Format, frames_max: u32) void {
    assert(effect.link == null);
    assert(effect.channels == format.channels);

    const identity = if (effect.identity) |*value| value else return;

    if (!(format.rate >= duplex.rate_min)) return;
    if (!(format.rate <= duplex.rate_max)) return;

    const shared: duplex.Format = .{
        .channels = format.channels,
        .frames_max = frames_max,
        .rate = @intFromFloat(@round(format.rate)),
    };

    if (!shared.valid()) return;

    effect.link = @as(Link, undefined);

    effect.link.?.init(identity, shared) catch |err| switch (err) {
        error.ObjectUnavailable => effect.link = null,
    };
}

fn link_drop(effect: *SoundEffect) void {
    comptime assert(@typeInfo(@FieldType(SoundEffect, "link")) == .optional);

    if (effect.link) |*link| link.deinit();

    effect.link = null;

    assert(effect.link == null);
}

fn process(
    realtime: *apo.Realtime,
    _: u32,
    inputs: *const apo.PropertyList,
    _: u32,
    outputs: *const apo.PropertyList,
) callconv(.winapi) void {
    const effect = RealtimeFace.owner(realtime);

    assert(effect.alive());
    assert(realtime == &effect.realtime);

    const input = inputs.first;
    const output = outputs.first;
    const count = input.frames * effect.channels;

    output.frames = input.frames;
    output.content = apo.content_valid;

    if (count == 0) return;

    const target = output.slice(count) orelse return;
    const source = if (input.content == apo.content_valid) input.slice(count) else null;
    const block: duplex.Block = .{ .input = source, .output = target };

    if (effect.link) |*link| return link.process(&block);

    if (source) |samples| @memmove(target, samples) else @memset(target, 0);
}

fn frames_same(realtime: *apo.Realtime, count: u32) callconv(.winapi) u32 {
    const effect = RealtimeFace.owner(realtime);

    assert(effect.alive());
    assert(realtime == &effect.realtime);

    return count;
}

fn effects_list(
    effects: *apo.SystemEffects,
    slot: *com.Slot,
    count: *u32,
    _: ?win32.HANDLE,
) callconv(.winapi) HRESULT {
    const effect = EffectsFace.owner(effects);

    assert(effect.alive());
    assert(effects == &effect.effects);

    slot.* = .empty;
    count.* = 0;

    return com.ok;
}
