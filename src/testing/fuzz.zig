const std = @import("std");

const platform = @import("../platform.zig");

const assert = std.debug.assert;
const descriptor_valid = platform.interface.descriptor_valid;

pub const Arguments = struct {
    seed: u64,
    events_max: u32,
};

pub const Error = error{
    InvalidSeed,
};

pub const events_max_default: u32 = 4096;
pub const events_max_smoke: u32 = 64;
pub const weight_max: u32 = 100;
pub const field_count_max: u32 = 64;
pub const commit_hash_length: u8 = 40;
pub const mutations_max: u32 = 16;
const scratch_directory = ".zig-cache/tmp";

comptime {
    assert(events_max_smoke >= 1);
    assert(events_max_smoke < events_max_default);
    assert(weight_max >= 1);
    assert(field_count_max >= 1);
    assert(commit_hash_length == 40);
    assert(mutations_max >= 1);
}

pub fn parse_seed(text: []const u8) Error!u64 {
    assert(std.mem.findScalar(u8, text, 0) == null);

    if (text.len == commit_hash_length) {
        const hash = std.fmt.parseUnsigned(u160, text, 16) catch return Error.InvalidSeed;
        const seed: u64 = @truncate(hash);
        var digits: [20]u8 = undefined;
        const length = std.fmt.printInt(&digits, seed, 10, .lower, .{ .fill = '0' });
        const decimal = digits[0..length];
        const printed = std.fmt.parseUnsigned(u64, decimal, 10) catch return Error.InvalidSeed;

        assert(printed == seed);

        return seed;
    }

    return std.fmt.parseUnsigned(u64, text, 10) catch return Error.InvalidSeed;
}

pub fn random_seed(io: std.Io) u64 {
    var bytes: [8]u8 = undefined;

    io.random(&bytes);

    return std.mem.readInt(u64, &bytes, .little);
}

pub fn random_int_exponential(random: std.Random, comptime T: type, mean: T) T {
    comptime assert(@typeInfo(T) == .int);
    comptime assert(@typeInfo(T).int.signedness == .unsigned);
    assert(mean > 0);

    const uniform = random.float(f64);

    assert(uniform >= 0.0);
    assert(uniform < 1.0);

    const scale: f64 = @floatFromInt(mean);
    const exponential = -@log(1.0 - uniform) * scale;
    const bound: f64 = @floatFromInt(std.math.maxInt(T));

    if (exponential <= 0.0) return 0;
    if (exponential >= bound) return std.math.maxInt(T);

    const result: T = @intFromFloat(exponential);

    assert(result <= std.math.maxInt(T));

    return result;
}

pub fn EnumWeightsType(comptime Enum: type) type {
    const count = @typeInfo(Enum).@"enum".field_names.len;

    comptime assert(count > 0);
    comptime assert(count <= field_count_max);

    return [count]u32;
}

pub fn random_enum_weights(random: std.Random, comptime Enum: type) EnumWeightsType(Enum) {
    const count = @typeInfo(Enum).@"enum".field_names.len;

    comptime assert(count > 0);
    comptime assert(count <= field_count_max);

    var weights: EnumWeightsType(Enum) = @splat(0);
    var total: u32 = 0;
    var index: u32 = 0;

    while (index < count) : (index += 1) {
        assert(index < count);

        if (random.boolean()) {
            weights[index] = random.intRangeAtMost(u32, 1, weight_max);
            total += weights[index];
        }
    }

    assert(index == count);
    assert(total <= weight_max * count);

    if (total == 0) {
        const forced = random.uintLessThan(u32, count);

        assert(forced < count);

        weights[forced] = random.intRangeAtMost(u32, 1, weight_max);
        total = weights[forced];
    }

    assert(total > 0);

    return weights;
}

pub fn random_enum_weighted(
    random: std.Random,
    comptime Enum: type,
    weights: EnumWeightsType(Enum),
) Enum {
    assert(weight_total(&weights) <= weight_max * weights.len);

    const values = std.enums.values(Enum);

    comptime assert(values.len > 0);
    comptime assert(values.len <= field_count_max);

    const total = weight_total(&weights);

    assert(total > 0);

    var choice = random.uintLessThan(u32, total);
    var index: u32 = 0;

    while (index < values.len) : (index += 1) {
        assert(index < values.len);

        if (choice < weights[index]) return values[index];

        choice -= weights[index];
    }

    unreachable;
}

pub fn random_enum_uniform(random: std.Random, comptime Enum: type) Enum {
    const values = std.enums.values(Enum);

    comptime assert(values.len > 0);
    comptime assert(values.len <= field_count_max);

    const index = random.uintLessThan(u32, values.len);

    assert(index < values.len);

    return values[index];
}

pub fn random_from_slice(random: std.Random, comptime T: type, items: []const T) T {
    assert(items.len > 0);

    assert(items.len <= std.math.maxInt(u32));

    const index = random.uintLessThan(u32, @intCast(items.len));

    assert(index < items.len);

    return items[index];
}

pub fn scratch_file(io: std.Io, name: []const u8) ScratchFileError!std.Io.File {
    assert(name.len > 0);
    assert(name.len <= 64);

    const options: std.Io.Dir.CreateDirPathOpenOptions = .{
        .open_options = .{ .access_sub_paths = true, .follow_symlinks = true, .iterate = false },
        .permissions = .default_dir,
    };

    var directory = try std.Io.Dir.cwd().createDirPathOpen(io, scratch_directory, options);
    defer directory.close(io);

    var suffix: [8]u8 = undefined;
    var path_buffer: [96]u8 = undefined;

    io.random(&suffix);

    const unique = std.mem.print(
        &path_buffer,
        "{s}-{x}",
        .{ name, std.mem.readInt(u64, &suffix, .little) },
    ) catch return error.NameTooLong;

    const file = try directory.createFile(io, unique, .{
        .exclusive = true,
        .read = true,
        .truncate = true,
    });

    errdefer file.close(io);

    try directory.deleteFile(io, unique);

    return file;
}

pub const ScratchFileError = std.Io.Dir.CreateDirPathOpenError ||
    std.Io.File.OpenError ||
    std.Io.Dir.DeleteFileError;

pub fn scratch_file_write(io: std.Io, file: std.Io.File, bytes: []const u8) ScratchWriteError!void {
    assert(descriptor_valid(file.handle));
    assert(bytes.len <= std.math.maxInt(u32));

    try file.setLength(io, bytes.len);

    if (bytes.len > 0) try file.writePositionalAll(io, bytes, 0);
}

pub const ScratchWriteError = std.Io.File.SetLengthError || std.Io.File.WritePositionalError;

pub fn random_bytes(random: std.Random, buffer: []u8) []u8 {
    assert(buffer.len > 0);
    assert(buffer.len < std.math.maxInt(u32));

    const length = random.uintAtMost(u32, @intCast(buffer.len));

    random.bytes(buffer[0..length]);

    assert(length <= buffer.len);

    return buffer[0..length];
}

fn weight_total(weights: []const u32) u32 {
    assert(weights.len > 0);
    assert(weights.len <= field_count_max);

    var total: u32 = 0;
    var index: u32 = 0;

    while (index < weights.len) : (index += 1) {
        assert(index < weights.len);
        assert(total <= weight_max * field_count_max);

        total += weights[index];
    }

    assert(index == weights.len);
    assert(total <= weight_max * field_count_max);

    return total;
}

pub fn mutate(random: std.Random, source: []const u8, buffer: []u8) []u8 {
    assert(source.len <= buffer.len);
    assert(buffer.len > 0);
    assert(buffer.len <= std.math.maxInt(u32));

    @memcpy(buffer[0..source.len], source);

    var length: u32 = @intCast(source.len);
    const count = random.intRangeAtMost(u32, 1, mutations_max);
    var index: u32 = 0;

    while (index < count) : (index += 1) {
        length = mutate_once(random, buffer, length);
    }

    assert(length <= buffer.len);

    return buffer[0..length];
}

fn mutate_once(random: std.Random, buffer: []u8, length: u32) u32 {
    assert(length <= buffer.len);
    assert(buffer.len > 0);

    if (length == 0) {
        buffer[0] = random.int(u8);

        return 1;
    }

    const position = random.uintLessThan(u32, length);

    switch (random.uintLessThan(u32, 4)) {
        0 => buffer[position] ^= @as(u8, 1) << random.int(u3),
        1 => buffer[position] = random.int(u8),
        2 => return position,
        else => return grow(random, buffer, length),
    }

    return length;
}

fn grow(random: std.Random, buffer: []u8, length: u32) u32 {
    assert(length > 0);
    assert(length <= buffer.len);

    if (length == buffer.len) return length;

    const room: u32 = @intCast(buffer.len - length);
    const extra = random.uintAtMost(u32, @min(room, 64));
    const result = length + extra;

    random.bytes(buffer[length..result]);

    assert(result <= buffer.len);

    return result;
}

const testing = std.testing;

const Operation = enum {
    first,
    second,
    third,
};

test "parse_seed decimal" {
    try testing.expectEqual(@as(u64, 12345), try parse_seed("12345"));
    try testing.expectEqual(@as(u64, 0), try parse_seed("0"));
}

test "parse_seed commit hash" {
    const hash = "0123456789abcdef0123456789abcdef01234567";

    comptime assert(hash.len == commit_hash_length);

    try testing.expectEqual(@as(u64, 0x89abcdef01234567), try parse_seed(hash));
}

test "parse_seed rejects garbage" {
    try testing.expectError(Error.InvalidSeed, parse_seed(""));
    try testing.expectError(Error.InvalidSeed, parse_seed("not_a_number"));
    try testing.expectError(Error.InvalidSeed, parse_seed("-1"));
}

test "random_int_exponential stays within bounds" {
    var prng = std.Random.DefaultPrng.init(42);
    const random = prng.random();
    var total: u64 = 0;
    var event: u32 = 0;

    while (event < 1000) : (event += 1) {
        const value = random_int_exponential(random, u8, 10);

        total += value;
    }

    assert(event == 1000);

    try testing.expect(total > 0);
}

test "random_enum_weights always leaves one variant reachable" {
    var prng = std.Random.DefaultPrng.init(42);
    const random = prng.random();
    var event: u32 = 0;

    while (event < 1000) : (event += 1) {
        const weights = random_enum_weights(random, Operation);
        const total = weight_total(&weights);

        try testing.expect(total > 0);

        const value = random_enum_weighted(random, Operation, weights);

        try testing.expect(weights[@backingInt(value)] > 0);
    }

    assert(event == 1000);
}

test "random_enum_weighted respects zero weights" {
    var prng = std.Random.DefaultPrng.init(42);
    const random = prng.random();
    const weights = EnumWeightsType(Operation){ 0, 7, 0 };
    var event: u32 = 0;

    while (event < 100) : (event += 1) {
        try testing.expectEqual(Operation.second, random_enum_weighted(random, Operation, weights));
    }

    assert(event == 100);
}

test "random_enum_uniform reaches every variant" {
    var prng = std.Random.DefaultPrng.init(42);
    const random = prng.random();
    var seen: [3]bool = @splat(false);
    var event: u32 = 0;

    while (event < 1000) : (event += 1) {
        seen[@backingInt(random_enum_uniform(random, Operation))] = true;
    }

    assert(event == 1000);

    try testing.expect(seen[0]);
    try testing.expect(seen[1]);
    try testing.expect(seen[2]);
}

test "random_from_slice stays in range" {
    var prng = std.Random.DefaultPrng.init(42);
    const random = prng.random();
    const items = [_]u8{ 10, 20, 30 };
    var event: u32 = 0;

    while (event < 100) : (event += 1) {
        const value = random_from_slice(random, u8, &items);

        try testing.expect(value == 10 or value == 20 or value == 30);
    }

    assert(event == 100);
}

test "random_bytes never exceeds the buffer" {
    var prng = std.Random.DefaultPrng.init(42);
    const random = prng.random();
    var buffer: [32]u8 = undefined;
    var event: u32 = 0;

    while (event < 100) : (event += 1) {
        const filled = random_bytes(random, &buffer);

        try testing.expect(filled.len <= buffer.len);
    }
}

test "a mutation never writes past the buffer" {
    var prng = std.Random.DefaultPrng.init(0x6d75);
    const random = prng.random();
    var buffer: [96]u8 = undefined;
    const source = "rigby fuzz source";
    var round: u32 = 0;

    while (round < 512) : (round += 1) {
        const mutated = mutate(random, source, &buffer);

        try testing.expect(mutated.len <= buffer.len);
    }
}

test "two scratch files with the same name stay isolated" {
    const first = try scratch_file(testing.io, "shared");
    defer first.close(testing.io);

    const second = try scratch_file(testing.io, "shared");
    defer second.close(testing.io);

    try scratch_file_write(testing.io, first, "alpha");
    try scratch_file_write(testing.io, second, "omega");

    var read_first: [5]u8 = undefined;
    var read_second: [5]u8 = undefined;

    try testing.expectEqual(@as(usize, 5), try first.readPositionalAll(testing.io, &read_first, 0));

    const read_bytes = try second.readPositionalAll(testing.io, &read_second, 0);

    try testing.expectEqual(@as(usize, 5), read_bytes);
    try testing.expectEqualStrings("alpha", &read_first);
    try testing.expectEqualStrings("omega", &read_second);
}
