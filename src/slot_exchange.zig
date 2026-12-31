const std = @import("std");

const assert = std.debug.assert;

pub const Arrangement = struct {
    fresh: bool,
    middle: u32,
    writer: u32,

    pub const initial: Arrangement = .{ .fresh = false, .middle = 1, .writer = 0 };

    pub fn decode(raw: u32) ?Arrangement {
        if (raw & ~word_mask != 0) return null;

        const middle = raw & slot_mask;
        const writer = raw >> writer_shift & slot_mask;

        if (middle >= slot_count) return null;
        if (writer >= slot_count) return null;
        if (middle == writer) return null;

        const result: Arrangement = .{
            .fresh = raw & fresh_bit != 0,
            .middle = middle,
            .writer = writer,
        };

        assert(result.encode() == raw);

        return result;
    }

    pub fn encode(arrangement: Arrangement) u32 {
        assert(arrangement.middle < slot_count);
        assert(arrangement.writer < slot_count);
        assert(arrangement.middle != arrangement.writer);

        const fresh: u32 = if (arrangement.fresh) fresh_bit else 0;
        const result = arrangement.middle | fresh | arrangement.writer << writer_shift;

        assert(result & ~word_mask == 0);

        return result;
    }

    pub fn reader(arrangement: Arrangement) u32 {
        assert(arrangement.middle != arrangement.writer);
        assert(arrangement.middle + arrangement.writer <= slot_sum);

        const result = slot_sum - arrangement.middle - arrangement.writer;

        assert(result != arrangement.middle);
        assert(result != arrangement.writer);

        return result;
    }
};

pub const Side = enum {
    reader,
    writer,
};

pub const Taken = union(enum) {
    lost,
    none,
    slot: u32,
};

pub const Word = std.atomic.Value(u32);
pub const slot_count: u32 = 3;
const attempts_max: u32 = 64;
const fresh_bit: u32 = 1 << 8;
const slot_mask: u32 = 0xff;
const slot_sum: u32 = 0 + 1 + 2;
const word_mask: u32 = slot_mask | fresh_bit | slot_mask << writer_shift;
const writer_shift: u5 = 16;

comptime {
    assert(slot_count == 3);
    assert(slot_sum == @divExact(slot_count * (slot_count - 1), 2));
    assert(fresh_bit > slot_mask);
    assert(@as(u32, 1) << writer_shift > fresh_bit);
}

pub fn give(word: *Word, owned: u32) ?u32 {
    comptime assert(attempts_max > 1);

    assert(owned < slot_count);

    var raw = word.load(.acquire);

    for (0..attempts_max) |_| {
        const current = Arrangement.decode(raw) orelse return null;

        if (current.writer != owned) return null;

        const next: Arrangement = .{ .fresh = true, .middle = owned, .writer = current.middle };

        raw = word.cmpxchgStrong(raw, next.encode(), .acq_rel, .acquire) orelse {
            return current.middle;
        };
    }

    return null;
}

pub fn reset(word: *Word) void {
    comptime assert(!Arrangement.initial.fresh);

    word.store(Arrangement.initial.encode(), .release);
}

pub fn slot_of(word: *const Word, side: Side) ?u32 {
    const current = Arrangement.decode(word.load(.acquire)) orelse return null;

    const result = switch (side) {
        .reader => current.reader(),
        .writer => current.writer,
    };

    assert(result < slot_count);
    assert(result != current.middle);

    return result;
}

pub fn take(word: *Word, owned: u32) Taken {
    comptime assert(attempts_max > 1);

    assert(owned < slot_count);

    var raw = word.load(.acquire);

    for (0..attempts_max) |_| {
        const current = Arrangement.decode(raw) orelse return .lost;

        if (current.reader() != owned) return .lost;
        if (!current.fresh) return .none;

        const next: Arrangement = .{ .fresh = false, .middle = owned, .writer = current.writer };

        raw = word.cmpxchgStrong(raw, next.encode(), .acq_rel, .acquire) orelse {
            return .{ .slot = current.middle };
        };
    }

    return .lost;
}

const testing = std.testing;

test "every arrangement of the slots survives a round trip, and no other word is one" {
    var valid_count: u32 = 0;

    for (0..1 << 18) |low| {
        const raw: u32 = @intCast(low);
        const arrangement = Arrangement.decode(raw) orelse continue;

        valid_count += 1;

        try testing.expectEqual(raw, arrangement.encode());
        try testing.expect(arrangement.reader() < slot_count);
    }

    try testing.expectEqual(@as(u32, 2 * 3 * 2), valid_count);
    try testing.expect(Arrangement.decode(1 << 31) == null);
    try testing.expect(Arrangement.decode(1 << 24 | 1) == null);
}

test "a slot is given and taken once, and the wrong owner is refused" {
    var word: Word = undefined;

    reset(&word);

    const writer = slot_of(&word, .writer).?;
    const reader = slot_of(&word, .reader).?;

    const early = take(&word, reader);
    const writer_next = give(&word, writer).?;
    const given_twice = give(&word, writer);

    try testing.expectEqual(Taken.none, early);
    try testing.expect(writer_next != writer);
    try testing.expect(writer_next != reader);
    try testing.expectEqual(@as(?u32, null), given_twice);

    const stranger = take(&word, writer_next);
    const taken = take(&word, reader);
    const taken_twice = take(&word, writer);

    try testing.expectEqual(Taken.lost, stranger);
    try testing.expectEqual(Taken{ .slot = writer }, taken);
    try testing.expectEqual(Taken.none, taken_twice);

    word.store(std.math.maxInt(u32), .release);

    const taken_broken = take(&word, writer);
    const given_broken = give(&word, writer_next);

    try testing.expectEqual(Taken.lost, taken_broken);
    try testing.expectEqual(@as(?u32, null), given_broken);
    try testing.expectEqual(@as(?u32, null), slot_of(&word, .reader));
}
