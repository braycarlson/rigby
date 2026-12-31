const std = @import("std");

const assert = std.debug.assert;

const UpdateSchedule = @This();

due_ms: i64,
phase: Phase,

pub const Phase = enum {
    checking,
    disabled,
    installed,
    waiting,
};

pub const Result = enum(u8) {
    current,
    failed,
    installed,
};

pub const delay_ms_first: i64 = 5 * 60 * 1000;
pub const idle_poll_ms: i32 = 60 * 1000;
pub const interval_ms: i64 = 6 * 60 * 60 * 1000;
pub const version_bytes_max: u32 = 64;

comptime {
    assert(interval_ms <= std.math.maxInt(i32));
    assert(idle_poll_ms < delay_ms_first);
    assert(delay_ms_first < interval_ms);
}

pub fn init(enabled: bool, now_ms: i64) UpdateSchedule {
    assert(now_ms >= 0);
    assert(delay_ms_first > 0);

    if (!enabled) return .{ .due_ms = 0, .phase = .disabled };

    return .{ .due_ms = now_ms + delay_ms_first, .phase = .waiting };
}

pub fn timeout_ms(schedule: *const UpdateSchedule, now_ms: i64) i32 {
    assert(now_ms >= 0);
    assert(schedule.due_ms >= 0);

    return switch (schedule.phase) {
        .checking, .disabled => -1,
        .installed => idle_poll_ms,
        .waiting => @intCast(std.math.clamp(schedule.due_ms - now_ms, 0, interval_ms)),
    };
}

pub fn check_due(schedule: *const UpdateSchedule, now_ms: i64) bool {
    assert(now_ms >= 0);
    assert(schedule.due_ms >= 0);

    if (schedule.phase != .waiting) return false;

    return now_ms >= schedule.due_ms;
}

pub fn check_start(schedule: *UpdateSchedule) void {
    assert(schedule.phase == .waiting);
    assert(schedule.due_ms > 0);

    schedule.phase = .checking;
}

pub fn check_finish(schedule: *UpdateSchedule, result: Result, now_ms: i64) void {
    assert(schedule.phase == .checking);
    assert(now_ms >= 0);

    switch (result) {
        .installed => schedule.phase = .installed,
        .current, .failed => {
            schedule.phase = .waiting;
            schedule.due_ms = now_ms + interval_ms;
        },
    }

    assert(schedule.phase != .checking);
}

pub fn version_released(text: []const u8) bool {
    assert(text.len > 0);
    assert(text.len <= version_bytes_max);

    const version = std.SemanticVersion.parse(text) catch |err| switch (err) {
        error.InvalidVersion, error.Overflow => return false,
    };

    if (version.pre != null) return false;

    return version.build == null;
}

pub fn installed(schedule: *const UpdateSchedule) bool {
    assert(schedule.due_ms >= 0);
    assert(schedule.phase != .disabled or schedule.due_ms == 0);

    return schedule.phase == .installed;
}

const testing = std.testing;

test "a disabled schedule never checks and never wakes the host" {
    const schedule = init(false, 1000);

    try testing.expectEqual(@as(i32, -1), schedule.timeout_ms(1000));
    try testing.expect(!schedule.check_due(1000 + interval_ms * 4));
    try testing.expect(!schedule.installed());
}

test "the first check waits, and a finished check waits a full interval" {
    var schedule = init(true, 1000);

    try testing.expectEqual(@as(i32, @intCast(delay_ms_first)), schedule.timeout_ms(1000));
    try testing.expect(!schedule.check_due(1000 + delay_ms_first - 1));
    try testing.expect(schedule.check_due(1000 + delay_ms_first));
    try testing.expectEqual(@as(i32, 0), schedule.timeout_ms(1000 + delay_ms_first + 5));

    schedule.check_start();

    try testing.expectEqual(@as(i32, -1), schedule.timeout_ms(2000));
    try testing.expect(!schedule.check_due(1000 + interval_ms * 2));

    schedule.check_finish(.failed, 5000);

    try testing.expect(!schedule.check_due(5000 + interval_ms - 1));
    try testing.expect(schedule.check_due(5000 + interval_ms));
    try testing.expect(!schedule.installed());
}

test "an installed update stops checking and polls for idle" {
    var schedule = init(true, 0);

    schedule.check_start();
    schedule.check_finish(.installed, 10);

    try testing.expect(schedule.installed());
    try testing.expectEqual(idle_poll_ms, schedule.timeout_ms(10));
    try testing.expect(!schedule.check_due(interval_ms * 8));
}

test version_released {
    try testing.expect(version_released("0.1.0"));
    try testing.expect(!version_released("0.1.0-dev"));
    try testing.expect(!version_released("0.1.0+build"));
    try testing.expect(!version_released("development"));
}
