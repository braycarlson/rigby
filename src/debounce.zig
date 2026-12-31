const std = @import("std");

const assert = std.debug.assert;

const Debounce = @This();

noted_ns_first: ?u64,
noted_ns_last: u64,
quiet_ns: u64,
wait_ns_max: u64,

pub const Options = struct {
    quiet_ns: u64,
    wait_ns_max: u64,
};

pub fn init(options: Options) Debounce {
    assert(options.quiet_ns > 0);
    assert(options.quiet_ns < options.wait_ns_max);

    return .{
        .noted_ns_first = null,
        .noted_ns_last = 0,
        .quiet_ns = options.quiet_ns,
        .wait_ns_max = options.wait_ns_max,
    };
}

pub fn note(debounce: *Debounce, now_ns: u64) void {
    assert(debounce.quiet_ns < debounce.wait_ns_max);
    assert(now_ns >= debounce.noted_ns_last);

    debounce.noted_ns_last = now_ns;

    if (debounce.noted_ns_first == null) debounce.noted_ns_first = now_ns;

    assert(debounce.noted_ns_last >= debounce.noted_ns_first.?);
}

pub fn clear(debounce: *Debounce) void {
    assert(debounce.quiet_ns < debounce.wait_ns_max);

    debounce.noted_ns_first = null;

    assert(debounce.due_ns() == null);
}

pub fn due_ns(debounce: *const Debounce) ?u64 {
    assert(debounce.quiet_ns < debounce.wait_ns_max);

    const first = debounce.noted_ns_first orelse return null;
    const quiet = debounce.noted_ns_last + debounce.quiet_ns;
    const result = @min(quiet, first + debounce.wait_ns_max);

    assert(result >= first + debounce.quiet_ns);
    assert(result <= first + debounce.wait_ns_max);

    return result;
}

pub fn ready(debounce: *const Debounce, now_ns: u64) bool {
    assert(debounce.quiet_ns < debounce.wait_ns_max);
    assert(now_ns >= debounce.noted_ns_last);

    const due = debounce.due_ns() orelse return false;

    return now_ns >= due;
}

pub fn timeout_ms(debounce: *const Debounce, now_ns: u64) i32 {
    assert(debounce.quiet_ns < debounce.wait_ns_max);
    assert(now_ns >= debounce.noted_ns_last);

    const due = debounce.due_ns() orelse return -1;
    const remaining_ms = @divCeil(due -| now_ns, std.time.ns_per_ms);
    const wait_ms_max = @divCeil(debounce.wait_ns_max, std.time.ns_per_ms);
    const result: i32 = @intCast(@min(remaining_ms, wait_ms_max, std.math.maxInt(i32)));

    assert(result >= 0);

    return result;
}

const testing = std.testing;

const options_sample: Options = .{
    .quiet_ns = 250 * std.time.ns_per_ms,
    .wait_ns_max = 2 * std.time.ns_per_s,
};

test "an idle debounce is never ready and never wakes the host" {
    const debounce = init(options_sample);

    try testing.expectEqual(@as(?u64, null), debounce.due_ns());
    try testing.expect(!debounce.ready(10 * std.time.ns_per_s));
    try testing.expectEqual(@as(i32, -1), debounce.timeout_ms(10 * std.time.ns_per_s));
}

test "one change is ready once the folder has been quiet, and clearing makes it idle" {
    var debounce = init(options_sample);
    const start: u64 = 7 * std.time.ns_per_s;

    debounce.note(start);

    try testing.expectEqual(@as(i32, 250), debounce.timeout_ms(start));
    try testing.expectEqual(@as(i32, 1), debounce.timeout_ms(start + 249 * std.time.ns_per_ms + 1));
    try testing.expect(!debounce.ready(start + 250 * std.time.ns_per_ms - 1));
    try testing.expect(debounce.ready(start + 250 * std.time.ns_per_ms));
    try testing.expectEqual(@as(i32, 0), debounce.timeout_ms(start + std.time.ns_per_s));

    debounce.clear();

    try testing.expect(!debounce.ready(start + std.time.ns_per_s));
    try testing.expectEqual(@as(i32, -1), debounce.timeout_ms(start + std.time.ns_per_s));
}

test "changes that never stop are still ready by the longest wait after the first" {
    var debounce = init(options_sample);
    const start: u64 = std.time.ns_per_s;
    const step: u64 = 100 * std.time.ns_per_ms;
    var now = start;

    while (now < start + 5 * std.time.ns_per_s) : (now += step) {
        if (debounce.ready(now)) break;

        debounce.note(now);
    }

    try testing.expectEqual(start + options_sample.wait_ns_max, now);
}

test "a random stream of changes is ready after the quiet time and no later than the wait" {
    var prng: std.Random.DefaultPrng = .init(0x0dd5_eed5);
    const random = prng.random();

    for (0..200) |_| {
        var debounce = init(options_sample);
        const start = random.uintAtMost(u64, std.time.ns_per_s);
        var now = start;
        var notes: u32 = 0;

        while (notes < 64) : (notes += 1) {
            debounce.note(now);

            const due = debounce.due_ns().?;

            try testing.expect(due >= now);
            try testing.expect(due <= start + options_sample.wait_ns_max);
            try testing.expect(due >= start + options_sample.quiet_ns);
            try testing.expect(!debounce.ready(due - 1));
            try testing.expect(debounce.ready(due));

            const timeout: u64 = @intCast(debounce.timeout_ms(now));

            try testing.expect(now + timeout * std.time.ns_per_ms >= due);
            try testing.expect(now + (timeout -| 1) * std.time.ns_per_ms < due);

            now += random.uintAtMost(u64, 300 * std.time.ns_per_ms);

            if (debounce.ready(now)) break;
        }
    }
}
