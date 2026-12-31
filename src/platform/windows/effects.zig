const std = @import("std");

const mantra = @import("mantra");

const duplex = @import("../../duplex.zig");
const effect_objects = @import("effect_objects.zig");
const sys = @import("sys.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.sound);

const Identity = effect_objects.Identity;
const Section = effect_objects.Section;

const Effects = @This();

entries: [entry_count_max]?Entry,
events: Events,
present: sys.Descriptor,
watcher: ?std.Thread,

pub const Error = error{
    EffectsOwned,
    EffectsUnavailable,
};

const Entry = struct {
    identity: Identity,
    pinned: bool,
    section: Section,
};

const Events = struct {
    audio: sys.Descriptor,
    state: sys.Descriptor,
    stop: sys.Descriptor,
};

const entry_count_max: u32 = 64;
const rounds_max: u64 = 1 << 48;
const watcher_stack_bytes: u32 = 256 * 1024;

comptime {
    assert(entry_count_max >= 2 * mantra.limits.device_count_max);
}

pub fn init(effects: *Effects) Error!void {
    const present = effect_objects.event_open(.present) catch return error.EffectsUnavailable;
    errdefer sys.close(present.descriptor);

    if (present.existed) return error.EffectsOwned;

    const audio = effect_objects.event_open(.audio) catch return error.EffectsUnavailable;
    errdefer sys.close(audio.descriptor);

    const state = effect_objects.event_open(.state) catch return error.EffectsUnavailable;
    errdefer sys.close(state.descriptor);

    const stop = sys.event_open(.manual) catch return error.EffectsUnavailable;

    effects.* = .{
        .entries = @splat(null),
        .events = .{ .audio = audio.descriptor, .state = state.descriptor, .stop = stop },
        .present = present.descriptor,
        .watcher = null,
    };

    assert(!effects.watching());
    assert(effects.events.audio != effects.events.state);
}

pub fn deinit(effects: *Effects) void {
    assert(!effects.watching());

    for (&effects.entries) |*slot| {
        const entry = slot.* orelse continue;

        assert(!entry.pinned);

        entry.section.close();
        slot.* = null;
    }

    sys.close(effects.present);
    sys.close(effects.events.stop);
    sys.close(effects.events.state);
    sys.close(effects.events.audio);
    effects.* = undefined;
}

pub fn watch(
    effects: *Effects,
    comptime Owner: type,
    owner: *Owner,
    comptime callback: fn (*Owner) void,
) Error!void {
    assert(!effects.watching());
    assert(!sys.ready(effects.events.stop));

    const config: std.Thread.SpawnConfig = .{ .stack_size = watcher_stack_bytes };
    const run = WatcherType(Owner, callback).run;
    const arguments = .{ owner, &effects.events };

    effects.watcher = std.Thread.spawn(config, run, arguments) catch {
        return error.EffectsUnavailable;
    };

    assert(effects.watching());
}

pub fn unwatch(effects: *Effects) void {
    const watcher = effects.watcher orelse return;

    sys.event_signal(effects.events.stop);
    watcher.join();
    sys.event_clear(effects.events.stop);

    effects.watcher = null;

    assert(!effects.watching());
    assert(!sys.ready(effects.events.stop));
}

pub fn watching(effects: *const Effects) bool {
    comptime assert(entry_count_max > 0);

    return effects.watcher != null;
}

pub fn decline_all(effects: *Effects) void {
    assert(effects.entries.len == entry_count_max);

    for (&effects.entries) |*slot| {
        const entry = slot.* orelse continue;

        duplex.decline(entry.section.region);
    }
}

pub fn pin(effects: *Effects, identity: *const Identity, pinned: bool) void {
    assert(identity.valid());

    const entry = effects.entry_of(identity) orelse unreachable;

    assert(entry.pinned != pinned);

    entry.pinned = pinned;
}

pub fn region_of(effects: *Effects, identity: *const Identity) ?*duplex.Region {
    assert(identity.valid());

    if (effects.entry_of(identity)) |entry| return entry.section.region;

    const index = effects.index_free() orelse return null;
    const section = Section.open(identity) orelse return null;

    assert(effects.entries[index] == null);

    effects.entries[index] = .{ .identity = identity.*, .pinned = false, .section = section };

    return section.region;
}

fn entry_of(effects: *Effects, identity: *const Identity) ?*Entry {
    assert(effects.entries.len == entry_count_max);

    for (&effects.entries) |*slot| {
        const entry = if (slot.*) |*value| value else continue;

        if (entry.identity.eql(identity)) return entry;
    }

    return null;
}

fn index_free(effects: *Effects) ?u32 {
    assert(effects.entries.len == entry_count_max);

    for (&effects.entries, 0..) |*slot, index| {
        if (slot.* == null) return @intCast(index);
    }

    for (&effects.entries, 0..) |*slot, index| {
        const entry = &slot.*.?;

        if (entry.pinned) continue;
        if (duplex.running(entry.section.region)) continue;

        entry.section.close();
        slot.* = null;

        return @intCast(index);
    }

    return null;
}

fn WatcherType(comptime Owner: type, comptime callback: fn (*Owner) void) type {
    comptime assert(@typeInfo(Owner) == .@"struct");

    return struct {
        fn run(owner: *Owner, events: *const Events) void {
            assert(events.stop != events.state);
            assert(events.stop != events.audio);

            const wanted = [_]sys.Descriptor{ events.stop, events.state };

            for (0..rounds_max) |_| {
                sys.wait(&wanted, -1) catch |err| {
                    return log.err("the effects are no longer watched: {t}", .{err});
                };

                if (sys.ready(events.stop)) return;

                callback(owner);
            }

            unreachable;
        }
    };
}

const testing = std.testing;

const Counter = struct {
    count: std.atomic.Value(u32),
    descriptor: sys.Descriptor,

    fn add(counter: *Counter) void {
        const before = counter.count.fetchAdd(1, .acq_rel);

        assert(before < std.math.maxInt(u32));

        sys.event_signal(counter.descriptor);
    }
};

test "a state signal reaches the watcher, and a second rigby is refused" {
    var effects: Effects = undefined;

    try effects.init();
    defer effects.deinit();

    var second: Effects = undefined;

    try testing.expectError(error.EffectsOwned, second.init());
    try testing.expect(effect_objects.present());

    const called = try sys.event_open(.automatic);
    defer sys.close(called);

    var counter: Counter = .{ .count = .init(0), .descriptor = called };

    try effects.watch(Counter, &counter, Counter.add);
    defer effects.unwatch();

    for (1..4) |round| {
        sys.event_signal(effects.events.state);
        try sys.wait(&.{called}, 5000);

        try testing.expectEqual(@as(u32, @intCast(round)), counter.count.load(.acquire));
    }
}

test "an effect's memory is found by its endpoint, and an unknown endpoint has none" {
    var effects: Effects = undefined;

    try effects.init();
    defer effects.deinit();

    const identity = Identity.of("{5b5c1d6c-39aa-4e21-9d5c-0a1b2c3d4e5f}").?;

    try testing.expect(effects.region_of(&identity) == null);

    const section = Section.open_shared(&identity) catch |err| switch (err) {
        error.ObjectUnavailable => return error.SkipZigTest,
    };

    defer section.close();

    const region = effects.region_of(&identity) orelse return error.TestUnexpectedResult;

    section.region.rate = 44100;

    try testing.expectEqual(@as(u32, 44100), region.rate);
    try testing.expectEqual(region, effects.region_of(&identity).?);
    try testing.expect(!duplex.running(region));
}
