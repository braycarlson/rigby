const std = @import("std");

const BitReader = @import("bit_reader.zig");

const assert = std.debug.assert;

bounds: [code_length_max + 1]u32,
lookup: [lookup_count]u32,
offsets: [code_length_max + 1]i32,
value_count: u32,
values: [symbol_count_max]u8,

const HuffmanTable = @This();

pub const Coded = struct {
    symbol: u8,
    value: i32,
};

pub const Definition = struct {
    counts: [code_length_max]u8,
    values: []const u8,
};

pub const BuildError = error{HuffmanTableInvalid};
pub const DecodeError = error{HuffmanCodeInvalid};

const Run = struct {
    code: u32,
    count: u32,
    index: u32,
    length: u32,
};

const Window = struct {
    length: u32,
    symbol: u8,
    tail: u32,
};

pub const class_ac: u32 = 1;
pub const class_count: u32 = 2;
pub const class_dc: u32 = 0;
pub const code_length_max: u32 = 16;
pub const identifier_count: u32 = 4;
pub const symbol_count_max: u32 = 256;
const entry_complete: u32 = 1 << 15;
const entry_consumed_mask: u32 = 0x1F;
const entry_consumed_shift: u5 = 8;
const entry_value_shift: u5 = 16;
const lookup_bits: u32 = 10;
const lookup_count: u32 = 1 << lookup_bits;
const size_mask: u8 = 0x0F;

comptime {
    assert(lookup_bits < code_length_max);
    assert(code_length_max <= BitReader.bits_needed);
    assert(symbol_count_max == 256);
    assert(class_dc < class_count);
    assert(class_ac < class_count);
}

pub const defaults = defaults_build();

pub const definitions_default = [class_count][2]Definition{
    .{
        .{
            .counts = .{ 0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0 },
            .values = &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 },
        },
        .{
            .counts = .{ 0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0 },
            .values = &.{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 },
        },
    },
    .{
        .{
            .counts = .{ 0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D },
            .values = &values_ac_luminance,
        },
        .{
            .counts = .{ 0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 0x77 },
            .values = &values_ac_chrominance,
        },
    },
};

const values_ac_luminance = [_]u8{
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
    0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
    0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
    0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
};

const values_ac_chrominance = [_]u8{
    0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
    0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
    0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
    0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
    0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
    0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
    0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
    0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
    0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
    0xF9, 0xFA,
};

pub fn counts_total(counts: *const [code_length_max]u8) u32 {
    assert(counts.len == code_length_max);

    var total: u32 = 0;

    for (counts) |count| total += count;

    assert(total <= code_length_max * std.math.maxInt(u8));

    return total;
}

pub fn build(table: *HuffmanTable, definition: *const Definition) BuildError!void {
    assert(definition.values.len <= symbol_count_max);
    assert(definition.values.len == counts_total(&definition.counts));

    @memset(&table.lookup, 0);
    @memcpy(table.values[0..definition.values.len], definition.values);

    table.value_count = @intCast(definition.values.len);
    table.bounds[0] = 0;
    table.offsets[0] = 0;

    var code: u32 = 0;
    var index: u32 = 0;

    for (definition.counts, 1..) |count, length| {
        if (code + count > @as(u32, 1) << @intCast(length)) return error.HuffmanTableInvalid;

        table.offsets[length] = @as(i32, @intCast(index)) - @as(i32, @intCast(code));

        if (length <= lookup_bits) table.lookup_fill(.{
            .code = code,
            .count = count,
            .index = index,
            .length = @intCast(length),
        });

        code += count;
        index += count;
        table.bounds[length] = code << @intCast(code_length_max - length);
        code <<= 1;
    }

    assert(index == table.value_count);
}

pub inline fn decode_coefficient(table: *const HuffmanTable, reader: *BitReader) DecodeError!Coded {
    assert(reader.count >= BitReader.bits_needed);
    assert(table.value_count <= symbol_count_max);

    const entry = table.lookup[reader.peek(lookup_bits)];

    reader.consume(entry >> entry_consumed_shift & entry_consumed_mask);

    if (entry & entry_complete != 0) {
        const value: i16 = @bitCast(@as(u16, @truncate(entry >> entry_value_shift)));

        return .{ .symbol = @truncate(entry), .value = value };
    }

    if (entry != 0) return coded_extend(reader, @truncate(entry));

    const index = try table.decode_long(reader);

    return coded_extend(reader, table.values[index]);
}

fn coded_extend(reader: *BitReader, symbol: u8) Coded {
    assert(reader.count >= symbol & size_mask);
    assert(reader.count >= BitReader.bits_needed - code_length_max);

    const size = symbol & size_mask;

    if (size == 0) return .{ .symbol = symbol, .value = 0 };

    return .{ .symbol = symbol, .value = reader.receive_extend(size) };
}

fn lookup_fill(table: *HuffmanTable, run: Run) void {
    assert(run.length >= 1);
    assert(run.length <= lookup_bits);

    const tail_bits = lookup_bits - run.length;
    const span = @as(u32, 1) << @intCast(tail_bits);

    for (0..run.count) |offset| {
        const first = (run.code + @as(u32, @intCast(offset))) * span;
        const symbol = table.values[run.index + offset];

        for (table.lookup[first..][0..span], 0..) |*entry, tail| {
            entry.* = entry_of(.{ .length = run.length, .symbol = symbol, .tail = @intCast(tail) });
        }
    }

    assert((run.code + run.count) * span <= lookup_count);
}

fn entry_of(window: Window) u32 {
    assert(window.length >= 1);
    assert(window.length <= lookup_bits);

    const size: u32 = window.symbol & size_mask;
    const tail_bits = lookup_bits - window.length;

    if (size > tail_bits) {
        const partial = window.length << entry_consumed_shift | window.symbol;

        assert(partial & entry_complete == 0);

        return partial;
    }

    var value: i32 = 0;

    if (size > 0) {
        const magnitude: i32 = @intCast(window.tail >> @intCast(tail_bits - size));
        const half = @as(i32, 1) << @intCast(size - 1);

        value = if (magnitude < half) magnitude - (2 * half - 1) else magnitude;
    }

    const bits: u16 = @bitCast(@as(i16, @intCast(value)));
    const consumed = window.length + size;

    assert(consumed <= lookup_bits);

    const fields = entry_complete | consumed << entry_consumed_shift | window.symbol;
    const complete = @as(u32, bits) << entry_value_shift | fields;

    assert(complete & entry_complete != 0);

    return complete;
}

fn decode_long(table: *const HuffmanTable, reader: *BitReader) DecodeError!u32 {
    assert(reader.count >= code_length_max);
    assert(table.bounds.len == code_length_max + 1);

    const code = reader.peek(code_length_max);

    for (lookup_bits + 1..code_length_max + 1) |length| {
        if (code < table.bounds[length]) {
            const prefix: i32 = @intCast(code >> @intCast(code_length_max - length));
            const index: u32 = @intCast(prefix + table.offsets[length]);

            reader.consume(@intCast(length));

            assert(index < table.value_count);

            return index;
        }
    }

    return error.HuffmanCodeInvalid;
}

fn defaults_build() [class_count][2]HuffmanTable {
    @setEvalBranchQuota(200_000);

    var tables: [class_count][2]HuffmanTable = undefined;

    for (definitions_default, 0..) |definitions, class| {
        for (definitions, 0..) |definition, identifier| {
            tables[class][identifier].build(&definition) catch |err| @compileError(@errorName(err));
        }
    }

    return tables;
}

const testing = std.testing;

const Code = struct {
    bits: u32,
    length: u32,
};

fn codes_canonical(definition: *const Definition, codes: *[symbol_count_max]Code) u32 {
    assert(definition.values.len <= symbol_count_max);
    assert(codes.len == symbol_count_max);

    var code: u32 = 0;
    var index: u32 = 0;

    for (definition.counts, 1..) |count, length| {
        for (0..count) |_| {
            codes[index] = .{ .bits = code, .length = @intCast(length) };
            code += 1;
            index += 1;
        }

        code <<= 1;
    }

    assert(index == definition.values.len);

    return index;
}

fn code_stuff(code: Code, buffer: *[8]u8) []const u8 {
    assert(code.length >= 1);
    assert(code.length <= code_length_max);

    const shift: u5 = @intCast(32 - code.length);
    const word = (code.bits << shift) | ((@as(u32, 1) << shift) - 1);
    var length: u32 = 0;

    for (0..4) |index| {
        const byte: u8 = @truncate(word >> @intCast(24 - 8 * index));

        buffer[length] = byte;
        length += 1;

        if (byte == 0xFF) {
            buffer[length] = 0x00;
            length += 1;
        }
    }

    assert(length <= buffer.len);

    return buffer[0..length];
}

test "Annex K tables match the tables libjpeg-turbo writes" {
    const bytes = @embedFile("fixtures/testsrc_422_64x48.jpg");
    var found: u32 = 0;
    var position: u32 = 2;

    for (0..bytes.len) |_| {
        const marker = bytes[position + 1];
        const length = std.mem.readInt(u16, bytes[position + 2 ..][0..2], .big);

        if (marker == 0xDA) break;

        if (marker == 0xC4) {
            const segment = bytes[position + 4 .. position + 2 + length];
            const definition = &definitions_default[segment[0] >> 4][segment[0] & 15];
            const total = counts_total(segment[1..17]);

            try testing.expectEqualSlices(u8, &definition.counts, segment[1..17]);
            try testing.expectEqualSlices(u8, definition.values, segment[17..][0..total]);

            found += 1;
        }

        position += 2 + length;
    }

    try testing.expectEqual(4, found);
}

test "decode_coefficient returns each symbol for its canonical code" {
    for (0..class_count) |class| {
        for (0..2) |identifier| {
            const definition = &definitions_default[class][identifier];
            const table = &defaults[class][identifier];
            var codes: [symbol_count_max]Code = undefined;
            const count = codes_canonical(definition, &codes);

            for (codes[0..count], definition.values) |code, symbol| {
                var buffer: [8]u8 = undefined;
                var reader = BitReader.init(code_stuff(code, &buffer), 0);

                reader.fill();

                const before = reader.count;
                const coded = try table.decode_coefficient(&reader);
                const size = symbol & size_mask;
                const ones = (@as(i32, 1) << @intCast(size)) - 1;

                try testing.expectEqual(symbol, coded.symbol);
                try testing.expectEqual(ones, coded.value);
                try testing.expectEqual(before - code.length - size, reader.count);
            }
        }
    }
}

test "build rejects an oversubscribed table" {
    var table: HuffmanTable = undefined;

    const definition: Definition = .{
        .counts = .{ 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        .values = &.{ 1, 2, 3 },
    };

    try testing.expectError(error.HuffmanTableInvalid, table.build(&definition));
}

test "decode rejects a code the table does not define" {
    var table: HuffmanTable = undefined;

    const definition: Definition = .{
        .counts = .{ 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 },
        .values = &.{7},
    };

    const bytes = [_]u8{ 0xFF, 0x00, 0xFF, 0x00, 0xFF, 0x00 };
    var reader = BitReader.init(&bytes, 0);

    try table.build(&definition);

    reader.fill();

    try testing.expectError(error.HuffmanCodeInvalid, table.decode_coefficient(&reader));
}
