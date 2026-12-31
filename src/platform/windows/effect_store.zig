const std = @import("std");

const com = @import("com.zig");
const duplex = @import("../../duplex.zig");
const effect_objects = @import("effect_objects.zig");
const effect_slots = @import("../../effect_slots.zig");
const EndpointStream = @import("endpoint_stream.zig");
const interface = @import("../interface.zig");
const sound_effect = @import("sound_effect.zig");
const wasapi = @import("wasapi.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.sound);

const Class = effect_slots.Class;
const Classes = effect_slots.Classes;
const Company = effect_slots.Company;
const Coverage = interface.Coverage;
const Endpoint = effect_slots.Endpoint;
const Hold = EndpointStream.Hold;
const Identity = effect_objects.Identity;
const Plan = effect_slots.Plan;
const Property = effect_slots.Property;
const Section = effect_objects.Section;

const EffectStore = @This();

attempts: [attempt_entries_max]?Attempt,
enumerator: *wasapi.DeviceEnumerator,
policy: *wasapi.PolicyConfig,

pub const Error = error{
    EffectRefused,
    EffectsExhausted,
    StoreRefused,
    StoreUnreadable,
};

const Attachment = struct {
    company: Company,
    flow: wasapi.Flow,
};

const Attempt = struct {
    count: u32,
    coverage: Coverage,
    identity: Identity,
};

const Entry = struct {
    id: com.Text,
    state: u32,

    fn open(device: *wasapi.Device) ?Entry {
        var result: Entry = .{ .id = .empty, .state = 0 };

        if (com.failed(device.vtable.id(device, &result.id))) return null;
        if (result.id.slice() == null) return null;

        if (com.failed(device.vtable.state(device, &result.state))) {
            result.close();

            return null;
        }

        assert(result.name().len > 0);

        return result;
    }

    fn close(entry: *Entry) void {
        assert(entry.name().len > 0);

        entry.id.free();
        entry.* = undefined;
    }

    fn active(entry: *const Entry) bool {
        assert(entry.state & ~wasapi.device_states == 0);

        return entry.state == wasapi.device_state_active;
    }

    fn identity(entry: *const Entry) ?Identity {
        const text = entry.name();

        assert(text.len > 0);

        if (text.len < Identity.length) return null;

        const result = Identity.of_wide(text[text.len - Identity.length ..]) orelse return null;

        assert(result.valid());

        return result;
    }

    fn name(entry: *const Entry) [:0]const u16 {
        const result = entry.id.slice() orelse unreachable;

        assert(result[result.len] == 0);

        return result;
    }
};

const Trial = struct {
    identity: Identity,
    section: ?Section,
    session: ?u32,

    fn init(identity: *const Identity) Trial {
        assert(identity.valid());

        return .{ .identity = identity.*, .section = null, .session = null };
    }

    fn init_restart(identity: *const Identity) Trial {
        assert(identity.valid());

        const section = Section.open(identity);

        return .{
            .identity = identity.*,
            .section = section,
            .session = if (section) |value| duplex.session_of(value.region) else null,
        };
    }

    fn deinit(trial: *Trial) void {
        assert(trial.identity.valid());

        if (trial.section) |value| value.close();

        trial.* = undefined;
    }

    fn passed(trial: *const Trial) bool {
        assert(trial.identity.valid());

        const section = Section.open(&trial.identity) orelse return false;
        defer section.close();

        if (!duplex.running(section.region)) return false;

        const session = trial.session orelse return true;

        return duplex.session_of(section.region) != session;
    }
};

const Walk = struct {
    collection: *wasapi.DeviceCollection,
    count: u32,

    fn open(
        enumerator: *wasapi.DeviceEnumerator,
        flow: wasapi.Flow,
        states: u32,
    ) Error!Walk {
        comptime assert(endpoint_count_max > 0);

        assert(states & ~wasapi.device_states == 0);

        var slot: com.Slot = .empty;
        const status = enumerator.vtable.endpoints(enumerator, flow, states, &slot);

        if (com.failed(status)) return error.StoreUnreadable;

        const collection = slot.take(wasapi.DeviceCollection) orelse return error.StoreUnreadable;
        errdefer com.release(collection);

        var count: u32 = 0;

        if (com.failed(collection.vtable.count(collection, &count))) return error.StoreUnreadable;

        return .{ .collection = collection, .count = @min(count, endpoint_count_max) };
    }

    fn close(walk: *Walk) void {
        assert(walk.count <= endpoint_count_max);

        com.release(walk.collection);
        walk.* = undefined;
    }

    fn at(walk: *const Walk, index: u32) ?Entry {
        assert(index < walk.count);
        assert(walk.count <= endpoint_count_max);

        var slot: com.Slot = .empty;

        if (com.failed(walk.collection.vtable.item(walk.collection, index, &slot))) return null;

        const device = slot.take(wasapi.Device) orelse return null;
        defer com.release(device);

        return Entry.open(device);
    }
};

const Side = enum {
    current,
    saved,
};

const attempt_count_max: u32 = 2;
const attempt_entries_max: u32 = 64;
const class = Class.of("{" ++ sound_effect.class_text ++ "}").?;
const endpoint_count_max: u32 = 256;
const format_effects = com.guid("D04E05A6-594B-4FB6-A80D-01AF5EED7D1D");
const format_modes = com.guid("D3993A3F-99C2-4402-B5EC-A92A0367664B");
const format_own = com.guid("8F2C5A64-3B1D-4E0A-9C47-726967627900");
const key_phase: com.PropertyKey = .{ .format = format_own, .id = 100 };
const key_post_mix: com.PropertyKey = .{ .format = format_effects, .id = 2 };
const key_pre_mix: com.PropertyKey = .{ .format = format_effects, .id = 1 };
const key_restart: com.PropertyKey = .{ .format = format_own, .id = 50 };

const keys_staged = [_]com.PropertyKey{
    .{ .format = format_effects, .id = 6 },
    .{ .format = format_effects, .id = 13 },
    .{ .format = format_effects, .id = 14 },
};

const number_max: u32 = @backingInt(effect_slots.Phase.alone_settled);
const show_attempts_max: u32 = 10;
const show_pause_ms: u32 = 100;
const trial_attempts_max: u32 = 50;
const trial_pause_ms: u32 = 20;

comptime {
    assert(attempt_count_max > 0);
    assert(class.length == Identity.length);
    assert(com.TextList.count_max >= Classes.count_max);
    assert(com.TextList.length_max >= Class.length_max);
    assert(show_attempts_max * show_pause_ms <= 1000);
    assert(trial_attempts_max * trial_pause_ms <= 1000);
}

pub fn init(store: *EffectStore) Error!void {
    comptime assert(attempt_entries_max > 0);

    const enumerator = com.create(
        wasapi.DeviceEnumerator,
        &wasapi.DeviceEnumerator.class,
    ) orelse return error.StoreRefused;

    errdefer com.release(enumerator);

    store.* = .{
        .attempts = @splat(null),
        .enumerator = enumerator,
        .policy = com.create(
            wasapi.PolicyConfig,
            &wasapi.PolicyConfig.class,
        ) orelse return error.StoreRefused,
    };

    assert(store.attempts[0] == null);
}

pub fn deinit(store: *EffectStore) void {
    assert(@intFromPtr(store.policy) != @intFromPtr(store.enumerator));

    com.release(store.policy);
    com.release(store.enumerator);
    store.* = undefined;
}

pub fn cover(store: *EffectStore, flow: wasapi.Flow) Error!void {
    comptime assert(endpoint_count_max > attempt_entries_max);

    assert(flow != .all);

    var walk = try Walk.open(store.enumerator, flow, wasapi.device_state_active);
    defer walk.close();

    for (0..walk.count) |index| {
        var entry = walk.at(@intCast(index)) orelse continue;
        defer entry.close();

        const identity = entry.identity() orelse continue;
        const attempt = store.attempt_of(&identity) orelse continue;

        if (attempt.count == attempt_count_max) continue;

        store.attach(&entry, attempt, flow) catch |err| {
            if (attempt.coverage == .unknown) attempt.coverage = .refused;

            log.warn("{s} did not take rigby's effect: {t}", .{ &identity.text, err });
        };
    }
}

pub fn coverage(store: *EffectStore, flow: wasapi.Flow) Coverage {
    comptime assert(attempt_entries_max > 0);

    assert(flow != .all);

    var slot: com.Slot = .empty;
    const enumerator = store.enumerator;
    const status = enumerator.vtable.endpoint_default(enumerator, flow, .console, &slot);

    if (com.failed(status)) return .unknown;

    const device = slot.take(wasapi.Device) orelse return .unknown;
    defer com.release(device);

    var entry = Entry.open(device) orelse return .unknown;
    defer entry.close();

    const identity = entry.identity() orelse return .unknown;
    const attempt = store.attempt_of(&identity) orelse return .unknown;

    return attempt.coverage;
}

pub fn clear(store: *EffectStore) Error!void {
    comptime assert(endpoint_count_max > 0);

    var walk = try Walk.open(store.enumerator, .all, wasapi.device_states);
    defer walk.close();

    var failure: ?Error = null;

    for (0..walk.count) |index| {
        var entry = walk.at(@intCast(index)) orelse continue;
        defer entry.close();

        store.detach(&entry) catch |err| {
            failure = err;
        };
    }

    if (failure) |err| return err;
}

pub fn recover(store: *EffectStore) Error!void {
    comptime assert(wasapi.device_state_disabled != wasapi.device_state_active);

    var walk = try Walk.open(store.enumerator, .all, wasapi.device_state_disabled);
    defer walk.close();

    for (0..walk.count) |index| {
        var entry = walk.at(@intCast(index)) orelse continue;
        defer entry.close();

        if (try store.number_read(entry.name(), &key_restart) == 0) continue;

        try store.show(entry.name());
    }
}

fn attempt_of(store: *EffectStore, identity: *const Identity) ?*Attempt {
    assert(identity.valid());
    assert(store.attempts.len == attempt_entries_max);

    for (&store.attempts) |*slot| {
        if (slot.*) |*attempt| {
            if (attempt.identity.eql(identity)) return attempt;

            continue;
        }

        slot.* = .{ .count = 0, .coverage = .unknown, .identity = identity.* };

        return &slot.*.?;
    }

    return null;
}

fn attach(
    store: *EffectStore,
    entry: *const Entry,
    attempt: *Attempt,
    flow: wasapi.Flow,
) Error!void {
    assert(attempt.count < attempt_count_max);
    assert(entry.active());

    var endpoint: Endpoint = undefined;

    try store.endpoint_read(entry.name(), &endpoint);

    if (endpoint.attached(&class)) {
        if (attempt.coverage == .covered) return;

        var trial: Trial = .init(&attempt.identity);
        defer trial.deinit();

        attempt.coverage = store.trial_run(entry, &trial, flow);

        if (attempt.coverage == .covered) return;
    }

    if (endpoint.phase == .absent) {
        attempt.coverage = store.access(entry, flow);

        if (attempt.coverage != .covered) return;
    }

    attempt.count += 1;

    for ([_]Company{ .shared, .alone }) |company| {
        attempt.coverage = try store.attach_with(entry, &endpoint, &.{
            .company = company,
            .flow = flow,
        });

        if (attempt.coverage == .covered) {
            const settled = @backingInt(endpoint.phase.settle());

            return store.number_write(entry.name(), &key_phase, settled);
        }

        if (endpoint.current.get(.endpoints).count == 1) break;
    }

    try store.detach(entry);

    return error.EffectRefused;
}

fn access(store: *EffectStore, entry: *const Entry, flow: wasapi.Flow) Coverage {
    assert(entry.active());
    assert(flow != .all);

    var hold = store.hold_open(entry, flow) catch |err| return switch (err) {
        error.AccessDenied => .blocked,
        error.DeviceUnknown, error.ServiceUnavailable => .unknown,
    };

    hold.close();

    return .covered;
}

fn attach_with(
    store: *EffectStore,
    entry: *const Entry,
    endpoint: *Endpoint,
    attachment: *const Attachment,
) Error!Coverage {
    assert(entry.active());
    assert(attachment.flow != .all);

    const identity = entry.identity() orelse unreachable;
    var plan: Plan = undefined;

    try endpoint.attach(&class, attachment.company, &plan);
    try store.plan_write(entry.name(), &plan);

    for (plan.slice()) |*step| endpoint.apply(step);

    var trial: Trial = .init_restart(&identity);
    defer trial.deinit();

    try store.restart(entry.name());

    return store.trial_run(entry, &trial, attachment.flow);
}

fn trial_run(
    store: *EffectStore,
    entry: *const Entry,
    trial: *const Trial,
    flow: wasapi.Flow,
) Coverage {
    assert(flow != .all);
    assert(trial.identity.valid());

    var hold = store.hold_open(entry, flow) catch |err| return switch (err) {
        error.AccessDenied => .blocked,
        error.DeviceUnknown, error.ServiceUnavailable => .refused,
    };

    defer hold.close();

    for (0..trial_attempts_max) |attempt| {
        if (attempt > 0) win32.Sleep(trial_pause_ms);
        if (trial.passed()) return .covered;
    }

    return .refused;
}

fn hold_open(
    store: *EffectStore,
    entry: *const Entry,
    flow: wasapi.Flow,
) EndpointStream.Error!Hold {
    assert(entry.active());
    assert(flow != .all);

    var slot: com.Slot = .empty;
    const enumerator = store.enumerator;
    const status = enumerator.vtable.device(enumerator, entry.name().ptr, &slot);

    if (com.failed(status)) return error.DeviceUnknown;

    const device = slot.take(wasapi.Device) orelse return error.DeviceUnknown;
    defer com.release(device);

    return Hold.open(device, if (flow == .capture) .capture else .render);
}

fn detach(store: *EffectStore, entry: *const Entry) Error!void {
    assert(entry.name().len > 0);

    var endpoint: Endpoint = undefined;
    var plan: Plan = undefined;

    try store.endpoint_read(entry.name(), &endpoint);

    endpoint.detach(&class, &plan);

    if (plan.count == 0) return;

    assert(endpoint.phase != .absent);

    try store.plan_write(entry.name(), &plan);

    if (entry.active()) try store.restart(entry.name());
}

fn restart(store: *EffectStore, id: [:0]const u16) Error!void {
    comptime assert(key_restart.id != key_phase.id);

    assert(id.len > 0);

    try store.number_write(id, &key_restart, 1);

    const hidden = store.policy.vtable.endpoint_visible_set(store.policy, id.ptr, win32.FALSE);

    if (com.failed(hidden)) {
        try store.number_write(id, &key_restart, 0);

        return error.StoreRefused;
    }

    try store.show(id);
}

fn show(store: *EffectStore, id: [:0]const u16) Error!void {
    assert(id.len > 0);

    for (0..show_attempts_max) |attempt| {
        if (attempt > 0) win32.Sleep(show_pause_ms);

        const policy = store.policy;
        const status = policy.vtable.endpoint_visible_set(policy, id.ptr, win32.TRUE);

        if (!com.failed(status)) return store.number_write(id, &key_restart, 0);
    }

    return error.StoreRefused;
}

fn endpoint_read(
    store: *EffectStore,
    id: [:0]const u16,
    endpoint: *Endpoint,
) Error!void {
    assert(id.len > 0);

    endpoint.* = .empty;

    for (effect_slots.properties) |property| {
        const single = property.single();
        const current = try store.classes_read(id, &key_of(property, .current), single);
        const saved = try store.classes_read(id, &key_of(property, .saved), single);

        endpoint.current.set(property, &current);
        endpoint.saved.set(property, &saved);
    }

    endpoint.post_mix = try store.classes_read(id, &key_post_mix, true);
    endpoint.pre_mix = try store.classes_read(id, &key_pre_mix, true);

    for (&keys_staged) |*key| {
        const classes = try store.classes_read(id, key, false);

        if (classes.count > 0) endpoint.staged = true;
    }

    const phase = try store.number_read(id, &key_phase);

    endpoint.phase = std.enums.fromInt(effect_slots.Phase, phase) orelse {
        return error.StoreUnreadable;
    };

    assert(endpoint.pre_mix.count <= 1);
}

fn plan_write(
    store: *EffectStore,
    id: [:0]const u16,
    plan: *const Plan,
) Error!void {
    assert(id.len > 0);
    assert(id[id.len] == 0);

    for (plan.slice()) |*step| {
        switch (step.*) {
            .current => |*value| {
                try store.classes_write(id, &key_of(value.property, .current), value);
            },
            .phase => |phase| try store.number_write(id, &key_phase, @backingInt(phase)),
            .saved => |*value| {
                try store.classes_write(id, &key_of(value.property, .saved), value);
            },
        }
    }
}

fn key_of(property: Property, side: Side) com.PropertyKey {
    const format = switch (property) {
        .endpoint, .endpoints, .stream => format_effects,
        .endpoint_modes, .stream_modes => format_modes,
    };

    const id: u32 = switch (property) {
        .endpoint, .endpoint_modes => 7,
        .endpoints => 15,
        .stream, .stream_modes => 5,
    };

    const base: u32 = switch (property) {
        .endpoint, .endpoints, .stream => 100,
        .endpoint_modes, .stream_modes => 200,
    };

    assert(id < base);

    return switch (side) {
        .current => .{ .format = format, .id = id },
        .saved => .{ .format = format_own, .id = base + id },
    };
}

fn classes_read(
    store: *EffectStore,
    id: [:0]const u16,
    key: *const com.PropertyKey,
    single: bool,
) Error!Classes {
    assert(id.len > 0);

    var value: com.PropertyVariant = .empty;
    defer value.clear();

    try store.value_read(id, key, &value);

    const count = value.text_count() orelse return error.StoreUnreadable;

    if (count > Classes.count_max) return error.EffectsExhausted;

    var result: Classes = .empty;

    for (0..count) |index| {
        const text = value.text_at(@intCast(index)) orelse return error.StoreUnreadable;

        if (text.len == 0) continue;

        try result.append(&try class_parse(text));
    }

    if (single) {
        if (result.count > 1) return error.StoreUnreadable;
    }

    assert(key.id > 0);
    assert(result.count <= count);

    return result;
}

fn class_parse(text: []const u16) Error!Class {
    assert(text.len > 0);

    var bytes: [Class.length_max]u8 = undefined;

    if (text.len > bytes.len) return error.StoreUnreadable;

    for (text, bytes[0..text.len]) |unit, *byte| {
        byte.* = std.math.cast(u8, unit) orelse return error.StoreUnreadable;

        if (!std.ascii.isPrint(byte.*)) return error.StoreUnreadable;
    }

    const result = Class.of(bytes[0..text.len]) orelse unreachable;

    assert(result.length == text.len);

    return result;
}

fn classes_write(
    store: *EffectStore,
    id: [:0]const u16,
    key: *const com.PropertyKey,
    value: *const effect_slots.Step.Value,
) Error!void {
    assert(id.len > 0);
    assert(value.classes.count <= Classes.count_max);

    if (value.classes.count == 0) return store.value_write(id, key, &.empty);

    var texts: com.TextList = undefined;

    texts.init();

    for (value.classes.slice()) |*item| texts.append(item.slice());

    if (value.property.single()) {
        return store.value_write(id, key, &.of_text(texts.first()));
    }

    return store.value_write(id, key, &.of_texts(texts.slice()));
}

fn number_read(
    store: *EffectStore,
    id: [:0]const u16,
    key: *const com.PropertyKey,
) Error!u32 {
    assert(id.len > 0);
    assert(key.format.eql(&format_own));

    var value: com.PropertyVariant = .empty;
    defer value.clear();

    try store.value_read(id, key, &value);

    return switch (value.kind) {
        com.kind_empty => 0,
        com.kind_unsigned => value.value.unsigned,
        else => error.StoreUnreadable,
    };
}

fn number_write(
    store: *EffectStore,
    id: [:0]const u16,
    key: *const com.PropertyKey,
    number: u32,
) Error!void {
    assert(id.len > 0);
    assert(key.format.eql(&format_own));
    assert(number <= number_max);

    const value: com.PropertyVariant = if (number == 0) .empty else .of_unsigned(number);

    return store.value_write(id, key, &value);
}

fn value_read(
    store: *EffectStore,
    id: [:0]const u16,
    key: *const com.PropertyKey,
    value: *com.PropertyVariant,
) Error!void {
    assert(id.len > 0);
    assert(value.kind == com.kind_empty);

    const policy = store.policy;
    const status = policy.vtable.property(policy, id.ptr, win32.TRUE, key, value);

    if (status == com.error_missing) return;

    if (com.failed(status)) {
        log.debug("property {d} is unreadable: {x}", .{ key.id, status });

        return error.StoreUnreadable;
    }
}

fn value_write(
    store: *EffectStore,
    id: [:0]const u16,
    key: *const com.PropertyKey,
    value: *const com.PropertyVariant,
) Error!void {
    assert(id.len > 0);
    assert(key.id > 0);

    var written = value.*;

    const policy = store.policy;
    const status = policy.vtable.property_set(policy, id.ptr, win32.TRUE, key, &written);

    if (com.failed(status)) {
        log.debug("property {d} was refused: {x}", .{ key.id, status });

        return error.StoreRefused;
    }
}

const testing = std.testing;

test "every property has its own key, and a saved one stays out of Windows' own" {
    var keys: [2 * effect_slots.properties.len]com.PropertyKey = undefined;

    for (effect_slots.properties, 0..) |property, index| {
        keys[2 * index] = key_of(property, .current);
        keys[2 * index + 1] = key_of(property, .saved);

        try testing.expect(!keys[2 * index].format.eql(&format_own));
        try testing.expect(keys[2 * index + 1].format.eql(&format_own));
    }

    for (&keys, 0..) |*key, index| {
        try testing.expect(!std.meta.eql(key.*, key_phase));
        try testing.expect(!std.meta.eql(key.*, key_restart));

        for (keys[0..index]) |*other| try testing.expect(!std.meta.eql(key.*, other.*));
    }
}
