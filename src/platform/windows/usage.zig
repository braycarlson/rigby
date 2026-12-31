const std = @import("std");

const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;

pub const ticks_per_second: u64 = 10_000_000;

comptime {
    assert(ticks_per_second * 100 == std.time.ns_per_s);
    assert(@sizeOf(win32.FILETIME) == @sizeOf(u64));
}

pub fn process_ticks(process: i32) ?u64 {
    assert(process >= 0);

    if (process == 0) return times_of(win32.GetCurrentProcess());

    const descriptor = win32.OpenProcess(
        win32.PROCESS_QUERY_LIMITED_INFORMATION,
        win32.FALSE,
        @intCast(process),
    ) orelse return null;

    defer sys.close(descriptor);

    return times_of(descriptor);
}

fn times_of(process: sys.Descriptor) ?u64 {
    var created: win32.FILETIME = undefined;
    var exited: win32.FILETIME = undefined;
    var kernel: win32.FILETIME = undefined;
    var user: win32.FILETIME = undefined;

    const known = win32.GetProcessTimes(process, &created, &exited, &kernel, &user);

    if (known == win32.FALSE) return null;

    const kernel_ticks = time_ticks(&kernel);
    const user_ticks = time_ticks(&user);

    assert(kernel_ticks <= std.math.maxInt(i64));
    assert(user_ticks <= std.math.maxInt(i64));

    return kernel_ticks + user_ticks;
}

fn time_ticks(time: *const win32.FILETIME) u64 {
    const high: u64 = time.dwHighDateTime;
    const result = high << 32 | time.dwLowDateTime;

    assert(result >> 32 == high);
    assert(result % (1 << 32) == time.dwLowDateTime);

    return result;
}

const testing = std.testing;

test "this process uses CPU time that only grows while it works" {
    const before = process_ticks(0) orelse return error.TestUnexpectedResult;
    var sum: u64 = 0;

    for (0..200_000_000) |index| {
        sum +%= index *% index;
        std.mem.doNotOptimizeAway(sum);
    }

    const after = process_ticks(0) orelse return error.TestUnexpectedResult;

    try testing.expect(after > before);
    try testing.expectEqual(@as(?u64, null), process_ticks(std.math.maxInt(i32)));
}

test time_ticks {
    const time: win32.FILETIME = .{ .dwHighDateTime = 2, .dwLowDateTime = 7 };

    try testing.expectEqual(@as(u64, 2 * (1 << 32) + 7), time_ticks(&time));
}
