const std = @import("std");

const slot_exchange = @import("slot_exchange.zig");

const assert = std.debug.assert;

const Preview = @This();

header: *Header,
owned: u32,
slot_bytes: u32,
slots: []u8,

pub const Header = extern struct {
    exchange: slot_exchange.Word,
    frames: [slot_count]Frame,
    generation: std.atomic.Value(u64),
    wanted: std.atomic.Value(u32),
};

pub const Frame = extern struct {
    generation: u64,
    height: u32,
    width: u32,
};

pub const Picture = struct {
    bytes: []const u8,
    generation: u64,
    height: u32,
    width: u32,
};

pub const Side = slot_exchange.Side;

pub const Options = struct {
    memory: []align(header_alignment) u8,
    side: Side,
};

pub const slot_count: u32 = slot_exchange.slot_count;
pub const header_bytes: u32 = 4096;
const header_alignment = 4096;
const slot_mask: u32 = 0xff;

comptime {
    assert(@sizeOf(Header) <= header_bytes);
    assert(slot_count == 3);
    assert(slot_mask > slot_count);
}

pub fn memory_size(slot_bytes: u32) u64 {
    assert(slot_bytes > 0);
    assert(slot_bytes % 4 == 0);

    const result = @as(u64, header_bytes) + @as(u64, slot_count) * slot_bytes;

    assert(result > header_bytes);

    return result;
}

pub fn format(memory: []align(header_alignment) u8) void {
    assert(memory.len > header_bytes);
    assert(@intFromPtr(memory.ptr) % header_alignment == 0);

    const header: *Header = @ptrCast(memory.ptr);

    header.frames = @splat(.{ .generation = 0, .height = 0, .width = 0 });
    header.generation = .init(0);
    header.wanted = .init(0);

    slot_exchange.reset(&header.exchange);

    assert(slot_exchange.slot_of(&header.exchange, .reader) == 2);
}

pub fn init(preview: *Preview, options: *const Options) void {
    assert(options.memory.len > header_bytes);
    assert((options.memory.len - header_bytes) % slot_count == 0);

    preview.header = @ptrCast(options.memory.ptr);
    preview.slots = options.memory[header_bytes..];
    preview.slot_bytes = @intCast(@divExact(preview.slots.len, slot_count));

    preview.owned = slot_exchange.slot_of(
        &preview.header.exchange,
        options.side,
    ) orelse unreachable;

    assert(preview.owned < slot_count);
}

pub fn slots_memory(preview: *const Preview) []align(header_alignment) u8 {
    assert(preview.slots.len == @as(u64, slot_count) * preview.slot_bytes);
    assert(@intFromPtr(preview.slots.ptr) % header_alignment == 0);

    return @alignCast(preview.slots);
}

pub fn wanted(preview: *const Preview) bool {
    const value = preview.header.wanted.load(.acquire);

    assert(value <= 1);

    return value == 1;
}

pub fn want(preview: *Preview, on: bool) void {
    assert(preview.slot_bytes > 0);
    assert(preview.owned < slot_count);

    preview.header.wanted.store(@intFromBool(on), .release);
}

pub fn publish(preview: *Preview, picture: *const Picture) void {
    assert(picture.bytes.len == @as(u64, picture.width) * picture.height * 2);
    assert(picture.bytes.len <= preview.slot_bytes);

    const written = preview.owned;

    @memcpy(preview.slot_bytes_of(written)[0..picture.bytes.len], picture.bytes);

    const generation = preview.header.generation.fetchAdd(1, .acq_rel) + 1;

    preview.header.frames[written] = .{
        .generation = generation,
        .height = picture.height,
        .width = picture.width,
    };

    preview.owned = slot_exchange.give(&preview.header.exchange, written) orelse unreachable;

    assert(preview.owned < slot_count);
    assert(preview.owned != written);
}

pub fn take(preview: *Preview) ?Picture {
    assert(preview.owned < slot_count);
    assert(preview.slot_bytes > 0);

    switch (slot_exchange.take(&preview.header.exchange, preview.owned)) {
        .lost => unreachable,
        .none => return null,
        .slot => |slot| preview.owned = slot,
    }

    return preview.picture_of(preview.owned);
}

fn picture_of(preview: *const Preview, index: u32) Picture {
    assert(index < slot_count);
    assert(index == preview.owned);

    const frame = preview.header.frames[index];
    const length = @as(u64, frame.width) * frame.height * 2;

    assert(length <= preview.slot_bytes);
    assert(frame.generation > 0);

    return .{
        .bytes = preview.slot_bytes_of(index)[0..@intCast(length)],
        .generation = frame.generation,
        .height = frame.height,
        .width = frame.width,
    };
}

fn slot_bytes_of(preview: *const Preview, index: u32) []u8 {
    assert(index < slot_count);
    assert(preview.slots.len == @as(u64, slot_count) * preview.slot_bytes);

    return preview.slots[index * preview.slot_bytes ..][0..preview.slot_bytes];
}

const testing = std.testing;

const Pair = struct {
    memory: []align(header_alignment) u8,
    reader: Preview,
    writer: Preview,

    fn init(pair: *Pair, slot_bytes: u32) !void {
        assert(slot_bytes % 4 == 0);
        assert(slot_bytes > 0);

        const length: u64 = memory_size(slot_bytes);

        pair.memory = try testing.allocator.alignedAlloc(
            u8,
            .fromByteUnits(header_alignment),
            length,
        );

        format(pair.memory);
        pair.writer.init(&.{ .memory = pair.memory, .side = .writer });
        pair.reader.init(&.{ .memory = pair.memory, .side = .reader });
    }

    fn deinit(pair: *Pair) void {
        assert(pair.memory.len > header_bytes);

        testing.allocator.free(pair.memory);
    }
};

fn picture_of_bytes(bytes: []const u8, generation: u64) Picture {
    assert(bytes.len == 8);
    assert(generation < std.math.maxInt(u64));

    return .{ .bytes = bytes, .generation = generation, .height = 1, .width = 4 };
}

fn slots_distinct(pair: *const Pair) !void {
    assert(pair.memory.len > header_bytes);
    assert(pair.writer.slot_bytes == pair.reader.slot_bytes);

    const middle = pair.writer.header.exchange.load(.acquire) & slot_mask;

    try testing.expect(pair.writer.owned != pair.reader.owned);
    try testing.expect(pair.writer.owned != middle);
    try testing.expect(pair.reader.owned != middle);
}

test "a reader sees nothing until a frame is published and then only the newest" {
    var pair: Pair = undefined;

    try pair.init(64);
    defer pair.deinit();

    const taken_early = pair.reader.take();

    try testing.expectEqual(@as(?Picture, null), taken_early);

    const first: [8]u8 = @splat(1);
    const second: [8]u8 = @splat(2);

    pair.writer.publish(&picture_of_bytes(&first, 0));
    pair.writer.publish(&picture_of_bytes(&second, 0));

    const taken = pair.reader.take().?;

    try testing.expectEqualSlices(u8, &second, taken.bytes);
    try testing.expectEqual(@as(u64, 2), taken.generation);

    const taken_twice = pair.reader.take();

    try testing.expectEqual(@as(?Picture, null), taken_twice);
}

test "the three slots stay distinct across any order of publishes and takes" {
    var pair: Pair = undefined;

    try pair.init(64);
    defer pair.deinit();

    var random = std.Random.DefaultPrng.init(0x6d697261);
    var bytes: [8]u8 = undefined;
    var seen_last: u64 = 0;
    var published: u64 = 0;

    for (0..10_000) |_| {
        if (random.random().boolean()) {
            published += 1;
            bytes = @splat(@truncate(published));
            pair.writer.publish(&picture_of_bytes(&bytes, published));
        } else {
            if (pair.reader.take()) |picture| {
                try testing.expect(picture.generation > seen_last);
                try testing.expectEqual(@as(u8, @truncate(picture.generation)), picture.bytes[0]);

                seen_last = picture.generation;
            }
        }

        try slots_distinct(&pair);
    }

    try testing.expect(published > 0);
}

test "a reader that replaces a lost one takes the free slot wherever the ring stands" {
    var pair: Pair = undefined;

    try pair.init(64);
    defer pair.deinit();

    var random = std.Random.DefaultPrng.init(0x72696e67);
    var bytes: [8]u8 = undefined;
    var seen_last: u64 = 0;
    var published: u64 = 0;
    var replaced: u64 = 0;

    for (0..10_000) |_| {
        switch (random.random().uintLessThan(u32, 8)) {
            0 => {
                replaced += 1;
                pair.reader.init(&.{ .memory = pair.memory, .side = .reader });
            },
            1...4 => {
                published += 1;
                bytes = @splat(@truncate(published));
                pair.writer.publish(&picture_of_bytes(&bytes, published));
            },
            else => if (pair.reader.take()) |picture| {
                try testing.expect(picture.generation > seen_last);
                try testing.expectEqual(@as(u8, @truncate(picture.generation)), picture.bytes[0]);

                seen_last = picture.generation;
            },
        }

        try slots_distinct(&pair);
    }

    try testing.expect(published > 0);
    try testing.expect(replaced > 0);
}

test "the reader's wish is visible to the writer" {
    var pair: Pair = undefined;

    try pair.init(64);
    defer pair.deinit();

    try testing.expect(!pair.writer.wanted());

    pair.reader.want(true);

    try testing.expect(pair.writer.wanted());

    pair.reader.want(false);

    try testing.expect(!pair.writer.wanted());
}
