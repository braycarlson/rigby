const std = @import("std");

const sys = @import("sys.zig");

const assert = std.debug.assert;

pub const ticks_per_second: u64 = 100;
const path_bytes_max: u32 = 32;
const stat_bytes_max: u32 = 1024;
const stat_fields_used: u32 = 13;
const system_field: u32 = 12;
const user_field: u32 = 11;

comptime {
    assert(user_field + 1 == system_field);
    assert(system_field < stat_fields_used);
}

pub fn process_ticks(process: i32) ?u64 {
    assert(process >= 0);
    assert(stat_bytes_max >= 64);

    var buffer: [stat_bytes_max]u8 = undefined;

    const stat = stat_read(&buffer, process) catch |err| switch (err) {
        error.ProcessMissing => return null,
    };

    return stat_parse(stat);
}

fn stat_read(buffer: *[stat_bytes_max]u8, process: i32) error{ProcessMissing}![]const u8 {
    assert(process >= 0);

    var path_buffer: [path_bytes_max]u8 = undefined;
    const path = path_of(&path_buffer, process);
    const descriptor = sys.open(path, .read_only) catch return error.ProcessMissing;
    defer sys.close(descriptor);

    const length = sys.read(descriptor, buffer) catch return error.ProcessMissing;

    return buffer[0..length];
}

fn path_of(buffer: *[path_bytes_max]u8, process: i32) [:0]const u8 {
    assert(process >= 0);
    assert(buffer.len >= "/proc/2147483647/stat".len + 1);

    if (process == 0) return "/proc/self/stat";

    const printed = std.fmt.bufPrintSentinel(buffer, "/proc/{d}/stat", .{process}, 0);

    return printed catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    };
}

pub fn stat_parse(stat: []const u8) ?u64 {
    assert(stat.len <= stat_bytes_max);
    assert(stat_fields_used > system_field);

    const name_end = std.mem.findScalarLast(u8, stat, ')') orelse return null;
    var fields = std.mem.tokenizeScalar(u8, stat[name_end + 1 ..], ' ');
    var user: u64 = 0;

    for (0..stat_fields_used) |index| {
        const field = fields.next() orelse return null;

        if (index == user_field) {
            user = std.fmt.parseUnsigned(u64, field, 10) catch |err| switch (err) {
                error.InvalidCharacter, error.Overflow => return null,
            };
        }

        if (index == system_field) {
            const system = std.fmt.parseUnsigned(u64, field, 10) catch |err| switch (err) {
                error.InvalidCharacter, error.Overflow => return null,
            };

            const result = user + system;

            assert(result >= user);

            return result;
        }
    }

    unreachable;
}

const testing = std.testing;

test "the user and system ticks follow the last parenthesis of the command name" {
    const plain = "4242 (rigby) S 1 4242 4242 0 -1 4194560 900 0 0 0 731 268 0 0 20 0 5 0 99";
    const tricky = "77 (a) b (c)) R 1 77 77 0 -1 0 0 0 0 0 12 30 0 0 20 0 1 0 5";

    try testing.expectEqual(@as(?u64, 731 + 268), stat_parse(plain));
    try testing.expectEqual(@as(?u64, 12 + 30), stat_parse(tricky));
}

test "a stat line that is cut short or garbled gives no ticks" {
    try testing.expectEqual(@as(?u64, null), stat_parse("12 (x) S 1 2 3"));
    try testing.expectEqual(@as(?u64, null), stat_parse("no parenthesis at all"));
    try testing.expectEqual(@as(?u64, null), stat_parse("9 (x) S 1 9 9 0 -1 0 0 0 0 0 a b"));
}

test "this process uses CPU time that only grows while it works" {
    const before = process_ticks(0) orelse return error.TestUnexpectedResult;
    var sum: u64 = 0;

    for (0..50_000_000) |index| sum +%= index *% index;

    std.mem.doNotOptimizeAway(sum);

    const after = process_ticks(0) orelse return error.TestUnexpectedResult;

    try testing.expect(after > before);
    try testing.expectEqual(@as(?u64, null), process_ticks(std.math.maxInt(i32)));
}
