const std = @import("std");

const platform = @import("platform.zig");
const slot_exchange = @import("slot_exchange.zig");

const assert = std.debug.assert;
const interface = platform.interface;

pub const AttachError = error{
    FormatRejected,
    VersionMismatch,
};

pub const Format = extern struct {
    height: u32,
    width: u32,

    pub fn bytes(format: Format) u32 {
        assert(format.valid());

        const result = format.height * format.width * interface.packed_bytes_per_pixel;

        assert(result % 4 == 0);

        return result;
    }

    pub fn eql(format: Format, other: Format) bool {
        comptime assert(@sizeOf(Format) == @sizeOf(u64));

        if (format.height != other.height) return false;

        return format.width == other.width;
    }

    pub fn valid(format: Format) bool {
        if (format.height == 0) return false;
        if (format.height > interface.frame_height_max) return false;
        if (format.width == 0) return false;
        if (format.width > interface.frame_width_max) return false;

        return format.width % 2 == 0;
    }
};

pub const Header = extern struct {
    version: std.atomic.Value(u32),
    height: std.atomic.Value(u32),
    width: std.atomic.Value(u32),
    beat: std.atomic.Value(u32),
    exchange: slot_exchange.Word,
    wanted: std.atomic.Value(u32),
};

pub const Memory = []align(header_bytes) u8;

pub const Reader = struct {
    format: Format,
    memory: Memory,
    owned: u32,

    pub fn open(reader: *Reader, memory: Memory, format: Format) void {
        assert(memory.len == memory_bytes(format));

        reader.* = .{ .format = format, .memory = memory, .owned = 0 };
        reader.reset();

        const header = header_of(memory);

        header.height.store(format.height, .monotonic);
        header.width.store(format.width, .monotonic);
        header.version.store(version, .monotonic);
        header.wanted.store(1, .release);

        assert(reader.picture().len == format.bytes());
    }

    pub fn close(reader: *Reader) void {
        assert(reader.memory.len > header_bytes);

        header_of(reader.memory).wanted.store(0, .release);
        reader.* = undefined;
    }

    pub fn picture(reader: *const Reader) []const u8 {
        assert(reader.owned < slot_exchange.slot_count);

        return slot_at(reader.memory, reader.format, reader.owned);
    }

    pub fn pulse(reader: *Reader) void {
        assert(reader.memory.len > header_bytes);

        _ = header_of(reader.memory).beat.fetchAdd(1, .acq_rel);
    }

    pub fn take(reader: *Reader) bool {
        assert(reader.owned < slot_exchange.slot_count);

        switch (slot_exchange.take(&header_of(reader.memory).exchange, reader.owned)) {
            .lost => {
                reader.reset();

                return false;
            },
            .none => return false,
            .slot => |slot| {
                assert(slot != reader.owned);

                reader.owned = slot;

                return true;
            },
        }
    }

    fn reset(reader: *Reader) void {
        const exchange = &header_of(reader.memory).exchange;

        slot_exchange.reset(exchange);
        reader.owned = slot_exchange.Arrangement.initial.reader();

        interface.packed_black_fill(slot_at(reader.memory, reader.format, reader.owned));

        assert(reader.owned < slot_exchange.slot_count);
    }
};

pub const Writer = struct {
    format: Format,
    memory: Memory,

    pub fn attach(writer: *Writer, memory: Memory, format: Format) AttachError!void {
        assert(memory.len == memory_bytes(format));

        const header = header_of(memory);

        if (header.version.load(.acquire) != version) return error.VersionMismatch;
        if (header.height.load(.acquire) != format.height) return error.FormatRejected;
        if (header.width.load(.acquire) != format.width) return error.FormatRejected;

        writer.* = .{ .format = format, .memory = memory };

        assert(writer.format.bytes() < memory.len);
    }

    pub fn beat(writer: *const Writer) u32 {
        assert(writer.memory.len > header_bytes);

        return header_of(writer.memory).beat.load(.acquire);
    }

    pub fn wanted(writer: *const Writer) bool {
        assert(writer.memory.len > header_bytes);

        return header_of(writer.memory).wanted.load(.acquire) != 0;
    }

    pub fn write(writer: *Writer, bytes: []const u8) bool {
        assert(bytes.len == writer.format.bytes());

        const exchange = &header_of(writer.memory).exchange;
        const owned = slot_exchange.slot_of(exchange, .writer) orelse return false;

        @memcpy(slot_at(writer.memory, writer.format, owned), bytes);

        const next = slot_exchange.give(exchange, owned) orelse return false;

        assert(next != owned);

        return true;
    }
};

pub const header_bytes: u32 = 4096;
pub const version: u32 = 1;

const slots_bytes_max: u64 = @as(u64, slot_exchange.slot_count) *
    interface.frame_height_max * interface.frame_width_max * interface.packed_bytes_per_pixel;

comptime {
    assert(@sizeOf(Header) <= header_bytes);
    assert(header_bytes + slots_bytes_max <= std.math.maxInt(u32));
    assert(version > 0);
    assert(version <= std.math.maxInt(u8));
}

pub fn memory_bytes(format: Format) u32 {
    assert(format.valid());

    const result = std.mem.alignForward(
        u32,
        header_bytes + slot_exchange.slot_count * format.bytes(),
        header_bytes,
    );

    assert(result > header_bytes);

    return result;
}

fn header_of(memory: Memory) *Header {
    comptime assert(@alignOf(Header) <= header_bytes);

    assert(memory.len > header_bytes);

    return @ptrCast(memory.ptr);
}

fn slot_at(memory: Memory, format: Format, slot: u32) []u8 {
    assert(slot < slot_exchange.slot_count);
    assert(memory.len == memory_bytes(format));

    const bytes = format.bytes();

    return memory[header_bytes + slot * bytes ..][0..bytes];
}

const testing = std.testing;

const Pair = struct {
    format: Format,
    memory: Memory,
    reader: Reader,
    writer: Writer,

    fn init(pair: *Pair, format: Format) !void {
        assert(format.valid());

        pair.format = format;

        pair.memory = try testing.allocator.alignedAlloc(
            u8,
            .fromByteUnits(header_bytes),
            memory_bytes(format),
        );

        errdefer testing.allocator.free(pair.memory);

        @memset(pair.memory, 0xAA);
        pair.reader.open(pair.memory, format);
        try pair.writer.attach(pair.memory, format);
    }

    fn deinit(pair: *Pair) void {
        assert(pair.memory.len > header_bytes);

        testing.allocator.free(pair.memory);
    }
};

fn picture_even(bytes: []const u8) ?u8 {
    assert(bytes.len > 0);

    for (bytes) |byte| {
        if (byte != bytes[0]) return null;
    }

    return bytes[0];
}

test "a reader starts with a black picture and then gets the newest one once" {
    var pair: Pair = undefined;

    try pair.init(.{ .height = 2, .width = 4 });
    defer pair.deinit();

    const black = [_]u8{ 16, 128, 16, 128, 16, 128, 16, 128 };
    const taken_early = pair.reader.take();

    try testing.expect(!taken_early);
    try testing.expectEqualSlices(u8, &black, pair.reader.picture()[0..8]);
    try testing.expect(pair.writer.wanted());

    for ([_]u8{ 1, 2 }) |value| {
        const bytes: [16]u8 = @splat(value);
        const written = pair.writer.write(&bytes);

        try testing.expect(written);
    }

    const taken = pair.reader.take();
    const taken_twice = pair.reader.take();

    try testing.expect(taken);
    try testing.expect(!taken_twice);
    try testing.expectEqual(@as(?u8, 2), picture_even(pair.reader.picture()));

    for ([_]u8{ 3, 4, 5 }) |value| {
        const bytes: [16]u8 = @splat(value);
        const written = pair.writer.write(&bytes);

        try testing.expect(written);
        try testing.expectEqual(@as(?u8, 2), picture_even(pair.reader.picture()));
    }

    pair.reader.pulse();

    try testing.expectEqual(@as(u32, 0xAAAAAAAA + 1), pair.writer.beat());

    pair.reader.close();

    try testing.expect(!pair.writer.wanted());
}

test "a writer refuses memory that was made for another size or version" {
    var pair: Pair = undefined;
    const format: Format = .{ .height = 4, .width = 2 };
    const turned: Format = .{ .height = 2, .width = 4 };

    try pair.init(format);
    defer pair.deinit();

    var writer: Writer = undefined;

    try testing.expect(!format.eql(turned));
    try testing.expectError(error.FormatRejected, writer.attach(pair.memory, turned));

    header_of(pair.memory).version.store(version + 1, .release);

    try testing.expectError(error.VersionMismatch, writer.attach(pair.memory, format));
}

test "whatever a stranger writes to the memory, the reader recovers and the next frame arrives" {
    var pair: Pair = undefined;

    try pair.init(.{ .height = 2, .width = 2 });
    defer pair.deinit();

    var prng: std.Random.DefaultPrng = .init(testing.random_seed);
    const random = prng.random();
    var direct_count: u32 = 0;
    var repaired_count: u32 = 0;

    for (0..20_000) |round| {
        const header = header_of(pair.memory);

        switch (random.uintLessThan(u32, 4)) {
            0 => header.exchange.store(random.int(u32), .release),
            1 => header.exchange.store(random.int(u32) & 0x3_01_03, .release),
            2 => random.bytes(pair.memory[0..header_bytes]),
            else => {},
        }

        const bytes: [8]u8 = @splat(@truncate(round));
        const written = pair.writer.write(&bytes);
        const taken = pair.reader.take();
        const direct = written and taken;

        if (direct) {
            direct_count += 1;
        } else {
            const written_again = pair.writer.write(&bytes);
            const taken_again = pair.reader.take();

            try testing.expect(written_again);
            try testing.expect(taken_again);

            repaired_count += 1;
        }

        try testing.expectEqual(@as(?u8, @truncate(round)), picture_even(pair.reader.picture()));
    }

    try testing.expect(direct_count > 0);
    try testing.expect(repaired_count > 0);
}

const Race = struct {
    pair: Pair,
    stop: std.atomic.Value(bool),
    written: u32,

    const format: Format = .{ .height = 64, .width = 64 };
    const frame_count: u32 = 4000;
    const rounds_max: u64 = 1 << 40;

    fn write(race: *Race) void {
        assert(race.written == 0);
        assert(race.pair.format.eql(format));

        var bytes: [format.bytes()]u8 = undefined;

        for (0..frame_count) |index| {
            @memset(&bytes, @truncate(index));

            race.written += @intFromBool(race.pair.writer.write(&bytes));
        }

        race.stop.store(true, .release);
    }
};

test "a picture that is read while frames keep coming is never a mix of two" {
    var race: Race = .{ .pair = undefined, .stop = .init(false), .written = 0 };

    try race.pair.init(Race.format);
    defer race.pair.deinit();

    const thread = try std.Thread.spawn(.{ .stack_size = 512 * 1024 }, Race.write, .{&race});
    var taken: u32 = 0;
    var torn: u32 = 0;

    for (0..Race.rounds_max) |_| {
        if (race.stop.load(.acquire)) break;
        if (!race.pair.reader.take()) continue;

        taken += 1;
        torn += @intFromBool(picture_even(race.pair.reader.picture()) == null);
    }

    thread.join();

    try testing.expectEqual(Race.frame_count, race.written);
    try testing.expectEqual(@as(u32, 0), torn);
    try testing.expect(taken > 0);
}
