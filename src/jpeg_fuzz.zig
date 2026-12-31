const std = @import("std");

const fuzz = @import("testing/fuzz.zig");
const jpeg = @import("jpeg.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.jpeg_fuzz);

const Decoder = jpeg.Decoder;

const Mutation = enum {
    bit_flip,
    byte_set,
    marker_field,
    prefix_insert,
    span_copy,
    span_delete,
    truncate,
};

const Outcome = union(enum) {
    decoded,
    failed: jpeg.Error,
};

const Outputs = struct {
    first: []u8,
    second: []u8,
};

pub const State = struct {
    decoder: Decoder,
    first: [output_bytes_max]u8,
    input: [input_bytes_max]u8,
    second: [output_bytes_max]u8,
};

const Tally = struct {
    decoded: u32,
    failed: [error_names.len]u32,
};

const error_names = @typeInfo(jpeg.Error).error_set.error_names.?;

const seeds = [_][]const u8{
    @embedFile("jpeg/fixtures/camera_420_320x240.jpg"),
    @embedFile("jpeg/fixtures/cmyk_64x48.jpg"),
    @embedFile("jpeg/fixtures/ffmpeg_422_96x64.jpg"),
    @embedFile("jpeg/fixtures/progressive_64x48.jpg"),
    @embedFile("jpeg/fixtures/testsrc_420_37x29.jpg"),
    @embedFile("jpeg/fixtures/testsrc_420_restart_rows_80x64.jpg"),
    @embedFile("jpeg/fixtures/testsrc_420_tables_omitted_96x64.jpg"),
    @embedFile("jpeg/fixtures/testsrc_422_33x17.jpg"),
    @embedFile("jpeg/fixtures/testsrc_422_restart_64x48.jpg"),
    @embedFile("jpeg/fixtures/testsrc_422_sixteen_bit_48x32.jpg"),
    @embedFile("jpeg/fixtures/testsrc_422_tall_48x32.jpg"),
    @embedFile("jpeg/fixtures/testsrc_440_wide_48x32.jpg"),
    @embedFile("jpeg/fixtures/testsrc_444_48x32.jpg"),
    @embedFile("jpeg/fixtures/testsrc_gray_37x29.jpg"),
};

const canary: u8 = 0xFF;
const chroma_limited_max: u8 = 240;
const field_span_max: u32 = 16;
const input_bytes_max: u32 = 64 * 1024;
const level_limited_min: u8 = 16;
const luma_limited_max: u8 = 235;
const mutations_max: u32 = 8;
const output_bytes_max: u32 = 320 * 240 * 2;
const span_bytes_max: u32 = 256;
const values_interesting = [_]u8{
    0x00,
    0x01,
    0x02,
    0x03,
    0x08,
    0x10,
    0x11,
    0x12,
    0x21,
    0x22,
    0x41,
    0xFF,
};

comptime {
    assert(canary > chroma_limited_max);
    assert(input_bytes_max > span_bytes_max);
    assert(mutations_max >= 1);

    for (seeds) |seed| assert(seed.len + mutations_max * span_bytes_max <= input_bytes_max);
}

pub fn main(state: *State, arguments: fuzz.Arguments) !void {
    assert(arguments.events_max >= 1);
    assert(seeds.len > 0);

    var prng = std.Random.DefaultPrng.init(arguments.seed);
    const random = prng.random();
    const outputs: Outputs = .{ .first = &state.first, .second = &state.second };
    const weights = fuzz.random_enum_weights(random, Mutation);
    var tally: Tally = .{ .decoded = 0, .failed = @splat(0) };

    for (seeds) |seed| _ = try event_check(&state.decoder, seed, &outputs);

    for (0..arguments.events_max) |_| {
        const bytes = input_mutate(random, weights, &state.input);

        switch (try event_check(&state.decoder, bytes, &outputs)) {
            .decoded => tally.decoded += 1,
            .failed => |err| tally.failed[error_index(err)] += 1,
        }
    }

    tally_report(&tally, arguments.events_max);
}

fn event_check(decoder: *Decoder, bytes: []const u8, outputs: *const Outputs) !Outcome {
    assert(bytes.len <= input_bytes_max);
    assert(outputs.first.len == outputs.second.len);

    @memset(outputs.first, canary);
    @memset(outputs.second, canary);

    const first = decoder.decode(bytes, outputs.first);
    const diagnostic_first = decoder.diagnostic;
    const second = decoder.decode(bytes, outputs.second);

    try std.testing.expectEqualSlices(u8, outputs.first, outputs.second);

    const image = first catch |err| {
        try std.testing.expectError(err, second);
        try std.testing.expect(diagnostic_first <= bytes.len);
        try std.testing.expectEqual(diagnostic_first, decoder.diagnostic);

        return .{ .failed = err };
    };

    try std.testing.expectEqual(image, try second);
    try image_check(image, outputs.first);

    return .decoded;
}

fn image_check(image: Decoder.Image, output: []const u8) !void {
    assert(image.width >= 1);
    assert(image.height >= 1);

    const length = @divFloor(image.width + 1, 2) * 4 * image.height;

    try std.testing.expect(image.width <= jpeg.limits.width_max);
    try std.testing.expect(image.height <= jpeg.limits.height_max);
    try std.testing.expect(length <= output.len);

    for (output[0..length], 0..) |level, index| {
        const ceiling = if (index % 2 == 0) luma_limited_max else chroma_limited_max;

        try std.testing.expect(level >= level_limited_min);
        try std.testing.expect(level <= ceiling);
    }

    const untouched = std.mem.findNone(u8, output[length..], &.{canary});

    try std.testing.expectEqual(null, untouched);
}

fn input_mutate(random: std.Random, weights: fuzz.EnumWeightsType(Mutation), input: []u8) []u8 {
    assert(input.len == input_bytes_max);
    assert(std.mem.max(u32, &weights) > 0);

    const seed = fuzz.random_from_slice(random, []const u8, &seeds);
    var length: u32 = @intCast(seed.len);

    @memcpy(input[0..length], seed);

    for (0..random.uintAtMost(u32, mutations_max)) |_| {
        const mutation = fuzz.random_enum_weighted(random, Mutation, weights);

        length = mutation_apply(random, mutation, &.{ .buffer = input, .length = length });
    }

    assert(length <= input.len);

    return input[0..length];
}

const Input = struct {
    buffer: []u8,
    length: u32,
};

fn mutation_apply(random: std.Random, mutation: Mutation, input: *const Input) u32 {
    assert(input.buffer.len == input_bytes_max);
    assert(input.length <= input.buffer.len);

    const length = input.length;
    const bytes = input.buffer[0..length];

    if (length < 2) return length;

    const position = random.uintLessThan(u32, length);

    const result = switch (mutation) {
        .bit_flip => flipped: {
            bytes[position] ^= @as(u8, 1) << random.int(u3);

            break :flipped length;
        },
        .byte_set => set: {
            bytes[position] = byte_random(random);

            break :set length;
        },
        .marker_field => field: {
            field_mutate(random, bytes);

            break :field length;
        },
        .prefix_insert => span_insert(input.buffer, .{
            .length = length,
            .position = position,
            .span = 1 + random.uintLessThan(u32, 4),
        }),
        .span_copy => copied: {
            span_copy(random, bytes);

            break :copied length;
        },
        .span_delete => span_delete(random, bytes),
        .truncate => position,
    };

    assert(result <= input.buffer.len);

    return result;
}

fn byte_random(random: std.Random) u8 {
    assert(values_interesting.len > 0);
    assert(values_interesting[values_interesting.len - 1] == canary);

    if (random.boolean()) return fuzz.random_from_slice(random, u8, &values_interesting);

    return random.int(u8);
}

fn field_mutate(random: std.Random, bytes: []u8) void {
    assert(bytes.len >= 2);
    assert(bytes.len <= input_bytes_max);

    const start = random.uintLessThan(u32, @intCast(bytes.len));

    for (start..bytes.len - 1) |index| {
        if (bytes[index] != 0xFF) continue;
        if (bytes[index + 1] == 0x00) continue;
        if (bytes[index + 1] == 0xFF) continue;

        const offset = index + 1 + random.uintAtMost(u32, field_span_max);

        if (offset < bytes.len) bytes[offset] = byte_random(random);

        return;
    }
}

const Insertion = struct {
    length: u32,
    position: u32,
    span: u32,
};

fn span_insert(buffer: []u8, insertion: Insertion) u32 {
    assert(insertion.position < insertion.length);
    assert(insertion.length <= buffer.len);

    if (insertion.length + insertion.span > buffer.len) return insertion.length;

    const tail = buffer[insertion.position..insertion.length];
    const grown = insertion.length + insertion.span;

    std.mem.copyBackwards(u8, buffer[insertion.position + insertion.span ..][0..tail.len], tail);
    @memset(buffer[insertion.position..][0..insertion.span], 0xFF);

    assert(grown <= buffer.len);

    return grown;
}

fn span_copy(random: std.Random, bytes: []u8) void {
    assert(bytes.len >= 2);
    assert(bytes.len <= input_bytes_max);

    const length: u32 = @intCast(bytes.len);
    const span = 1 + random.uintLessThan(u32, @min(span_bytes_max, length - 1));
    const source = random.uintAtMost(u32, length - span);
    const target = random.uintAtMost(u32, length - span);

    if (source < target) {
        std.mem.copyBackwards(u8, bytes[target..][0..span], bytes[source..][0..span]);
    } else {
        std.mem.copyForwards(u8, bytes[target..][0..span], bytes[source..][0..span]);
    }
}

fn span_delete(random: std.Random, bytes: []u8) u32 {
    assert(bytes.len >= 2);
    assert(bytes.len <= input_bytes_max);

    const length: u32 = @intCast(bytes.len);
    const span = 1 + random.uintLessThan(u32, @min(span_bytes_max, length - 1));
    const start = random.uintAtMost(u32, length - span);

    std.mem.copyForwards(u8, bytes[start .. length - span], bytes[start + span .. length]);

    assert(span < length);

    return length - span;
}

fn error_index(err: jpeg.Error) u32 {
    assert(error_names.len > 0);

    switch (err) {
        inline else => |known| {
            const index = comptime name_index(@errorName(known));

            assert(index < error_names.len);

            return index;
        },
    }
}

fn name_index(comptime name: []const u8) u32 {
    comptime assert(name.len > 0);
    comptime assert(error_names.len > 0);

    for (error_names, 0..) |entry, index| {
        if (std.mem.eql(u8, entry, name)) return index;
    }

    unreachable;
}

fn tally_report(tally: *const Tally, events: u32) void {
    var failed: u32 = 0;

    for (tally.failed) |count| failed += count;

    assert(tally.decoded + failed == events);

    log.info("events={d} decoded={d} failed={d}", .{ events, tally.decoded, failed });

    inline for (error_names, 0..) |entry, index| {
        if (tally.failed[index] > 0) log.info("{s}={d}", .{ entry, tally.failed[index] });
    }
}

const testing = std.testing;

test "jpeg fuzzer survives a fixed seed" {
    const state = try testing.allocator.create(State);
    defer testing.allocator.destroy(state);

    try main(state, .{ .events_max = fuzz.events_max_smoke, .seed = 123 });
}
