const std = @import("std");

const ghost = @import("ghost");

const assert = std.debug.assert;

const WindowIcon = @This();

images: [sides.len]ghost.Image,
pixels: [pixel_count]u32,
scratch: ghost.ico.Scratch,
value: ghost.Icon,

const sides = [_]u32{ 16, 20, 24, 32, 40, 48, 64, 128, 256 };

const pixel_count: u32 = blk: {
    var result: u32 = 0;

    for (sides) |side| {
        result += side * side;
    }

    break :blk result;
};

comptime {
    assert(sides.len <= ghost.ico.images_max);
    assert(pixel_count > sides[sides.len - 1] * sides[sides.len - 1]);
}

pub fn decode(icon: *WindowIcon) !*const ghost.Icon {
    assert(icon.images.len == sides.len);
    assert(icon.pixels.len == pixel_count);

    const decoded = try ghost.ico.decode_images(@embedFile("window_icon"), &.{
        .images = &icon.images,
        .pixels = &icon.pixels,
        .scratch = &icon.scratch,
    });

    assert(decoded.len == sides.len);

    for (decoded, sides) |*image, side| {
        assert(image.width == side);
        assert(image.height == side);
    }

    icon.value = .{ .images = decoded };

    return &icon.value;
}

const testing = std.testing;

test "the window icon decodes to one image for each side" {
    const icon = try testing.allocator.create(WindowIcon);
    defer testing.allocator.destroy(icon);

    const value = try icon.decode();

    try testing.expect(value.is_valid());
    try testing.expectEqual(sides.len, value.images.len);

    for (value.images, sides) |*image, side| {
        try testing.expectEqual(side, image.width);
        try testing.expectEqual(side, image.height);
    }
}
