const std = @import("std");

const assert = std.debug.assert;

const Histogram = @This();

counts: [bucket_count]u32,
total: u64,

pub const empty: Histogram = .{ .counts = @splat(0), .total = 0 };
pub const value_bits: u5 = 24;
pub const value_max: u32 = (1 << value_bits) - 1;
const sub_bits: u5 = 5;
const sub_count: u32 = 1 << sub_bits;
const bucket_count: u32 = sub_count * (value_bits - sub_bits + 1);

comptime {
    assert(sub_bits < value_bits);
    assert(bucket_count == 640);
}

pub fn record(histogram: *Histogram, value: u32) void {
    assert(value <= value_max);
    assert(histogram.total < std.math.maxInt(u64));

    const index = index_of(value);

    histogram.counts[index] +|= 1;
    histogram.total += 1;

    assert(histogram.counts[index] > 0);
}

pub fn quantile(histogram: *const Histogram, per_mille: u32) u32 {
    assert(per_mille <= 1000);
    assert(histogram.total < @divFloor(std.math.maxInt(u64), 1000));

    if (histogram.total == 0) return 0;

    const rank = @max(1, std.math.divCeil(u64, histogram.total * per_mille, 1000) catch {
        unreachable;
    });

    var seen: u64 = 0;
    var index: u32 = 0;

    while (index < bucket_count) : (index += 1) {
        seen += histogram.counts[index];

        if (seen >= rank) break;
    }

    assert(index < bucket_count);

    const result = lower_of(index);

    assert(result <= value_max);

    return result;
}

pub fn index_of(value: u32) u32 {
    assert(value <= value_max);
    assert(sub_count == 32);

    if (value < sub_count) return value;

    const shift: u5 = @intCast(31 - @clz(value) - sub_bits);
    const index = (@as(u32, shift) + 1) * sub_count + (value >> shift) - sub_count;

    assert(index < bucket_count);

    return index;
}

pub fn lower_of(index: u32) u32 {
    assert(index < bucket_count);
    assert(sub_count == 32);

    if (index < sub_count) return index;

    const shift: u5 = @intCast(@divFloor(index, sub_count) - 1);
    const lower = (index % sub_count + sub_count) << shift;

    assert(index_of(lower) == index);

    return lower;
}

const testing = std.testing;

test "every value falls in the bucket whose bounds hold it, within one part in 32" {
    var value: u32 = 0;

    while (value <= value_max) : (value += 1 + @divFloor(value, 97)) {
        const index = index_of(value);
        const lower = lower_of(index);

        try testing.expect(lower <= value);
        try testing.expect(value - lower <= @divFloor(lower, sub_count));

        if (index + 1 < bucket_count) try testing.expect(value < lower_of(index + 1));
    }

    try testing.expectEqual(bucket_count - 1, index_of(value_max));
}

test "quantiles agree with the sorted samples they summarise" {
    var random = std.Random.DefaultPrng.init(0x6869_7374_6f67_7261);
    var samples: [4001]u32 = undefined;
    var histogram: Histogram = .empty;

    for (&samples) |*sample| {
        const magnitude = random.random().uintLessThan(u5, 22);

        sample.* = random.random().uintLessThan(u32, @as(u32, 2) << magnitude);
        histogram.record(sample.*);
    }

    std.mem.sortUnstable(u32, &samples, {}, std.sort.asc(u32));

    const fractions = [_]u32{ 1, 10, 500, 900, 990, 999, 1000 };

    const count: u64 = samples.len;

    for (fractions) |per_mille| {
        const rank = @max(1, @divFloor(count * per_mille + 999, 1000));
        const exact = samples[@intCast(rank - 1)];
        const reported = histogram.quantile(per_mille);

        try testing.expectEqual(lower_of(index_of(exact)), reported);
    }
}

test "an empty histogram reports zero and the largest value lands in the last bucket" {
    var histogram: Histogram = .empty;

    try testing.expectEqual(@as(u32, 0), histogram.quantile(500));

    histogram.record(value_max);

    try testing.expectEqual(lower_of(bucket_count - 1), histogram.quantile(1000));
    try testing.expectEqual(lower_of(bucket_count - 1), histogram.quantile(0));
}
