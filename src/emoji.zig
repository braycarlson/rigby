const std = @import("std");

const picture = @import("picture.zig");
const png = @import("png.zig");

const assert = std.debug.assert;

const Emoji = @This();

levels: [level_count]picture.Sprite,

pub const Name = enum(u8) {
    birthday_cake,
    clapping_hands,
    crying_face,
    exploding_head,
    eyes,
    face_screaming_in_fear,
    face_with_open_mouth,
    face_with_tears_of_joy,
    fire,
    flexed_biceps,
    folded_hands,
    hot_beverage,
    hundred_points,
    light_bulb,
    ok_hand,
    party_popper,
    partying_face,
    raised_hand,
    raising_hands,
    red_heart,
    rocket,
    rolling_on_the_floor_laughing,
    sleeping_face,
    smiling_face_with_heart_eyes,
    smiling_face_with_sunglasses,
    sparkles,
    star_struck,
    thinking_face,
    thumbs_down,
    thumbs_up,
    trophy,
    waving_hand,
};

pub const Names = std.EnumSet(Name);
pub const Set = std.EnumArray(Name, Emoji);

pub const Error = png.Error || error{EmojiMalformed};

pub const Buffers = struct {
    pixels: []u8,
    scratch: []u8,
    storage: []u8,
};

pub const level_count: u32 = 5;
pub const name_count: u32 = std.enums.values(Name).len;
pub const side_max: u32 = 256;
pub const side_min: u32 = side_max >> (level_count - 1);
pub const pixels_bytes: u32 = side_max * side_max * 4;
pub const scratch_bytes: u32 = 320 * 1024;
pub const storage_bytes: u32 = storage_of();
pub const set_bytes: u32 = name_count * storage_bytes;

comptime {
    assert(std.math.isPowerOfTwo(side_max));
    assert(side_min >= 8);
    assert(pixels_bytes <= picture.sprite_bytes_max);
    assert(scratch_bytes > side_max * (1 + side_max * 4));
}

fn storage_of() u32 {
    var total: u32 = 0;

    for (0..level_count) |level| {
        const side = side_max >> @intCast(level);

        total += side * side * 4;
    }

    assert(total > pixels_bytes);

    return total;
}

pub fn png_of(name: Name) []const u8 {
    const result: []const u8 = switch (name) {
        .birthday_cake => @embedFile("emoji_birthday_cake"),
        .clapping_hands => @embedFile("emoji_clapping_hands"),
        .crying_face => @embedFile("emoji_crying_face"),
        .exploding_head => @embedFile("emoji_exploding_head"),
        .eyes => @embedFile("emoji_eyes"),
        .face_screaming_in_fear => @embedFile("emoji_face_screaming_in_fear"),
        .face_with_open_mouth => @embedFile("emoji_face_with_open_mouth"),
        .face_with_tears_of_joy => @embedFile("emoji_face_with_tears_of_joy"),
        .fire => @embedFile("emoji_fire"),
        .flexed_biceps => @embedFile("emoji_flexed_biceps"),
        .folded_hands => @embedFile("emoji_folded_hands"),
        .hot_beverage => @embedFile("emoji_hot_beverage"),
        .hundred_points => @embedFile("emoji_hundred_points"),
        .light_bulb => @embedFile("emoji_light_bulb"),
        .ok_hand => @embedFile("emoji_ok_hand"),
        .party_popper => @embedFile("emoji_party_popper"),
        .partying_face => @embedFile("emoji_partying_face"),
        .raised_hand => @embedFile("emoji_raised_hand"),
        .raising_hands => @embedFile("emoji_raising_hands"),
        .red_heart => @embedFile("emoji_red_heart"),
        .rocket => @embedFile("emoji_rocket"),
        .rolling_on_the_floor_laughing => @embedFile("emoji_rolling_on_the_floor_laughing"),
        .sleeping_face => @embedFile("emoji_sleeping_face"),
        .smiling_face_with_heart_eyes => @embedFile("emoji_smiling_face_with_heart_eyes"),
        .smiling_face_with_sunglasses => @embedFile("emoji_smiling_face_with_sunglasses"),
        .sparkles => @embedFile("emoji_sparkles"),
        .star_struck => @embedFile("emoji_star_struck"),
        .thinking_face => @embedFile("emoji_thinking_face"),
        .thumbs_down => @embedFile("emoji_thumbs_down"),
        .thumbs_up => @embedFile("emoji_thumbs_up"),
        .trophy => @embedFile("emoji_trophy"),
        .waving_hand => @embedFile("emoji_waving_hand"),
    };

    assert(std.mem.startsWith(u8, result, "\x89PNG"));
    assert(result.len <= png.limits.bytes_max);

    return result;
}

pub fn decode(emoji: *Emoji, name: Name, buffers: *const Buffers) Error!void {
    assert(buffers.storage.len == storage_bytes);
    assert(buffers.pixels.len >= pixels_bytes);

    const bytes = png_of(name);
    const header = try png.header(bytes);

    if (header.width != side_max) return error.EmojiMalformed;
    if (header.height != side_max) return error.EmojiMalformed;
    if (header.scratch_size > buffers.scratch.len) return error.EmojiMalformed;

    const count = side_max * side_max;
    const colors = buffers.pixels[0 .. count * 3];
    const alpha = buffers.pixels[count * 3 ..][0..count];

    try png.decode(bytes, &.{
        .output_alpha = alpha,
        .output_rgb = colors,
        .scratch = buffers.scratch[0..header.scratch_size],
    });

    const decoded: picture.Sprite = .{
        .alpha = alpha,
        .colors = colors,
        .height = side_max,
        .width = side_max,
    };

    emoji.levels_build(&decoded, buffers.storage);

    assert(emoji.levels[0].width == side_max);
    assert(emoji.levels[level_count - 1].width == side_min);
}

fn levels_build(emoji: *Emoji, decoded: *const picture.Sprite, storage: []u8) void {
    assert(decoded.width == side_max);
    assert(storage.len == storage_bytes);

    var offset: u32 = 0;
    var source = decoded;

    for (&emoji.levels, 0..) |*level, index| {
        const side = side_max >> @intCast(index);
        const bytes = side * side * 4;
        const scale: f32 = if (index == 0) 1 else 0.5;

        level.* = picture.sprite_scaled(source, scale, storage[offset..][0..bytes]);
        source = level;
        offset += bytes;

        assert(level.width == side);
        assert(level.height == side);
    }

    assert(offset == storage_bytes);
}

pub fn set_decode(set: *Set, buffers: *const Buffers) Error!void {
    assert(buffers.storage.len == set_bytes);
    assert(buffers.pixels.len >= pixels_bytes);

    for (std.enums.values(Name), 0..) |name, index| {
        const storage = buffers.storage[index * storage_bytes ..][0..storage_bytes];

        try set.getPtr(name).decode(name, &.{
            .pixels = buffers.pixels,
            .scratch = buffers.scratch,
            .storage = storage,
        });
    }
}

pub fn level_of(emoji: *const Emoji, side: f32) *const picture.Sprite {
    assert(side > 0);
    assert(std.math.isFinite(side));

    var result = &emoji.levels[0];

    for (emoji.levels[1..]) |*level| {
        const level_side: f32 = @floatFromInt(level.width);

        if (level_side < side) break;

        result = level;
    }

    assert(result.valid());
    assert(result.width == result.height);

    return result;
}

pub fn scaled(emoji: *const Emoji, side: u32, storage: []u8) picture.Sprite {
    assert(side >= 1);
    assert(side <= side_max);
    assert(storage.len >= side * side * 4);

    const source = emoji.level_of(@floatFromInt(side));
    const scale = @as(f32, @floatFromInt(side)) / @as(f32, @floatFromInt(source.width));
    const result = picture.sprite_scaled(source, scale, storage);

    assert(result.width == side);
    assert(result.height == side);

    return result;
}

const testing = std.testing;

const TestBuffers = struct {
    memory: []u8,

    fn init(buffers: *TestBuffers) !void {
        buffers.memory = try testing.allocator.alloc(u8, set_bytes + pixels_bytes + scratch_bytes);
    }

    fn deinit(buffers: *TestBuffers) void {
        assert(buffers.memory.len == set_bytes + pixels_bytes + scratch_bytes);

        testing.allocator.free(buffers.memory);
    }

    fn set_buffers(buffers: *const TestBuffers) Buffers {
        assert(buffers.memory.len == set_bytes + pixels_bytes + scratch_bytes);

        return .{
            .pixels = buffers.memory[set_bytes..][0..pixels_bytes],
            .scratch = buffers.memory[set_bytes + pixels_bytes ..][0..scratch_bytes],
            .storage = buffers.memory[0..set_bytes],
        };
    }
};

fn alpha_mean(sprite: *const picture.Sprite) f64 {
    assert(sprite.valid());
    assert(sprite.alpha.len > 0);

    var sum: u64 = 0;

    for (sprite.alpha) |level| sum += level;

    const count: f64 = @floatFromInt(sprite.alpha.len);
    const result = @as(f64, @floatFromInt(sum)) / count;

    assert(result >= 0);
    assert(result <= 255);

    return result;
}

fn premultiplied(sprite: *const picture.Sprite) bool {
    assert(sprite.valid());

    for (sprite.alpha, 0..) |level, index| {
        for (sprite.colors[index * 3 ..][0..3]) |channel| {
            if (channel > level) return false;
        }
    }

    return true;
}

test Emoji {
    var buffers: TestBuffers = undefined;

    try buffers.init();
    defer buffers.deinit();

    var set: Set = undefined;

    try set_decode(&set, &buffers.set_buffers());

    for (std.enums.values(Name)) |name| {
        const header = try png.header(png_of(name));
        const full = &set.getPtrConst(name).levels[0];
        var opaque_count: u32 = 0;

        for (full.alpha) |level| {
            if (level == 255) opaque_count += 1;
        }

        try testing.expect(header.scratch_size <= scratch_bytes);
        try testing.expectEqual(side_max, full.width);
        try testing.expect(premultiplied(full));
        try testing.expectEqual(@as(u8, 0), full.alpha[0]);
        try testing.expectEqual(@as(u8, 0), full.alpha[full.alpha.len - 1]);
        try testing.expect(opaque_count > @divFloor(side_max * side_max, 5));
    }
}

test "each level halves the side and keeps the coverage, premultiplied all the way down" {
    var buffers: TestBuffers = undefined;

    try buffers.init();
    defer buffers.deinit();

    var set: Set = undefined;

    try set_decode(&set, &buffers.set_buffers());

    for (std.enums.values(Name)) |name| {
        const levels = &set.getPtrConst(name).levels;

        for (levels[1..], levels[0 .. level_count - 1]) |*smaller, *larger| {
            try testing.expectEqual(@divExact(larger.width, 2), smaller.width);
            try testing.expectEqual(@divExact(larger.height, 2), smaller.height);
            try testing.expect(premultiplied(smaller));
            try testing.expectApproxEqAbs(alpha_mean(larger), alpha_mean(smaller), 0.5);
        }
    }
}

test "the level for a size is the smallest one at least that large" {
    var buffers: TestBuffers = undefined;

    try buffers.init();
    defer buffers.deinit();

    var emoji: Emoji = undefined;
    const all = buffers.set_buffers();

    try emoji.decode(.red_heart, &.{
        .pixels = all.pixels,
        .scratch = all.scratch,
        .storage = all.storage[0..storage_bytes],
    });

    const Case = struct { side: f32, wanted: u32 };

    const cases = [_]Case{
        .{ .side = 1000, .wanted = 256 },
        .{ .side = 256, .wanted = 256 },
        .{ .side = 200, .wanted = 256 },
        .{ .side = 128, .wanted = 128 },
        .{ .side = 64.5, .wanted = 128 },
        .{ .side = 33, .wanted = 64 },
        .{ .side = 16, .wanted = 16 },
        .{ .side = 0.5, .wanted = 16 },
    };

    for (cases) |case| {
        try testing.expectEqual(case.wanted, emoji.level_of(case.side).width);
    }
}

test "an emoji scaled to any side keeps its coverage and stays premultiplied" {
    var buffers: TestBuffers = undefined;

    try buffers.init();
    defer buffers.deinit();

    var emoji: Emoji = undefined;
    const all = buffers.set_buffers();

    try emoji.decode(.party_popper, &.{
        .pixels = all.pixels,
        .scratch = all.scratch,
        .storage = all.storage[0..storage_bytes],
    });

    const target = all.storage[storage_bytes..][0 .. side_max * side_max * 4];
    const coverage = alpha_mean(&emoji.levels[0]);

    for ([_]u32{ 256, 200, 96, 44, 37, 16, 9 }) |side| {
        const sprite = emoji.scaled(side, target);

        try testing.expectEqual(side, sprite.width);
        try testing.expect(premultiplied(&sprite));
        try testing.expectApproxEqAbs(coverage, alpha_mean(&sprite), 1.5);
    }
}
