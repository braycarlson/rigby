const std = @import("std");

const platform = @import("../platform.zig");

const assert = std.debug.assert;

const FakeEffects = @This();

closes: u32,
enabled: bool,
enabled_pending: ?bool,
failure: ?Failure,
history_resets: u32,
opened: bool,
opens: u32,
overlap: bool,
pending: ?[]const u8,
processes: u32,
updates: u32,

pub const Error = error{
    EngineFailed,
};

pub const Failure = enum {
    complete,
    open,
    process,
};

pub const Options = struct {
    enabled: bool,
    failure: ?Failure,
};

pub fn init(effects: *FakeEffects, options: Options) void {
    assert(@sizeOf(Options) > 0);

    if (options.failure != null) assert(options.enabled);

    effects.closes = 0;
    effects.enabled = options.enabled;
    effects.enabled_pending = null;
    effects.failure = options.failure;
    effects.history_resets = 0;
    effects.opened = false;
    effects.opens = 0;
    effects.overlap = false;
    effects.pending = null;
    effects.processes = 0;
    effects.updates = 0;
}

pub fn update(effects: *FakeEffects) void {
    assert(effects.opens >= effects.closes);
    assert(effects.updates < std.math.maxInt(u32));

    effects.updates += 1;

    if (effects.enabled_pending) |enabled| effects.enabled = enabled;

    effects.enabled_pending = null;
}

pub fn active(effects: *const FakeEffects) bool {
    assert(effects.opens >= effects.closes);

    return effects.enabled;
}

pub fn open(effects: *FakeEffects, mode: *const platform.interface.Mode) Error!void {
    assert(!effects.opened);
    assert(mode.width % 2 == 0);

    effects.opens += 1;

    if (effects.failure == .open) return error.EngineFailed;

    effects.opened = true;
}

pub fn close(effects: *FakeEffects) void {
    assert(effects.opened);
    assert(effects.opens > effects.closes);
    assert(effects.enabled);

    effects.closes += 1;
    effects.opened = false;
}

pub fn input_buffer(effects: *FakeEffects, bytes: u32) ?[]u8 {
    assert(effects.opened);
    assert(bytes > 0);

    return null;
}

pub fn history_reset(effects: *FakeEffects) void {
    assert(effects.opened);
    assert(effects.pending == null);

    effects.history_resets += 1;
}

pub fn submit(effects: *FakeEffects, input: []const u8, output: []u8) Error!void {
    assert(effects.opened);
    assert(input.len == output.len);
    assert(effects.pending == null);

    effects.processes += 1;

    if (effects.failure == .process) return error.EngineFailed;

    for (output, input) |*target, source| {
        target.* = 255 - source;
    }

    effects.pending = output;
}

pub fn waiting(effects: *const FakeEffects) bool {
    assert(effects.opened);

    return effects.overlap and effects.pending != null;
}

pub fn complete(effects: *FakeEffects) Error![]const u8 {
    assert(effects.opened);
    assert(effects.pending != null);

    const result = effects.pending.?;

    effects.pending = null;

    if (effects.failure == .complete) return error.EngineFailed;

    return result;
}
