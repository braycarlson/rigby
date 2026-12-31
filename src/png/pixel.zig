const std = @import("std");

const Image = @import("image.zig");

const assert = std.debug.assert;

pub const Error = error{
    PaletteIndexInvalid,
};

pub const Source = struct {
    extent: Image.Extent,
    rows: []const u8,
};

pub const Target = struct {
    alpha: ?[]u8,
    output: []u8,
    pass: Image.Pass,
};

const Layout = struct {
    color: Image.Color,
    depth: u8,
};

const Line = struct {
    bytes: []const u8,
    column: u32,
};

pub fn convert(image: *const Image, source: Source, target: *const Target) Error!void {
    assert(target.output.len == image.width * image.height * 3);
    assert(source.extent.width >= 1);
    assert(source.extent.height >= 1);

    if (target.alpha) |alpha| assert(alpha.len == image.width * image.height);

    switch (image.color) {
        inline else => |color| switch (image.bit_depth) {
            inline 1, 2, 4, 8, 16 => |depth| {
                if (comptime Image.depth_valid(color, depth)) {
                    const layout: Layout = .{ .color = color, .depth = depth };

                    return rows_convert(layout, image, source, target);
                } else {
                    unreachable;
                }
            },
            else => unreachable,
        },
    }
}

fn rows_convert(
    comptime layout: Layout,
    image: *const Image,
    source: Source,
    target: *const Target,
) Error!void {
    comptime assert(Image.depth_valid(layout.color, layout.depth));

    assert(source.extent.width <= image.width);
    assert(target.pass.column_step >= 1);

    const row_size = image.row_size(source.extent.width);
    const stride = row_size + 1;
    const line_size = image.width * 3;

    assert(source.rows.len == source.extent.height * stride);

    for (0..source.extent.height) |row| {
        const bytes = source.rows[row * stride + 1 ..][0..row_size];
        const output_row = target.pass.row_first + row * target.pass.row_step;
        const output_line = target.output[output_row * line_size ..][0..line_size];

        for (0..source.extent.width) |column| {
            const line: Line = .{ .bytes = bytes, .column = @intCast(column) };
            const output_column = target.pass.column_first + line.column * target.pass.column_step;
            const value = try pixel_of(layout, image, &line);

            output_line[output_column * 3 ..][0..3].* = value[0..3].*;

            if (target.alpha) |alpha| alpha[output_row * image.width + output_column] = value[3];
        }
    }
}

fn pixel_of(comptime layout: Layout, image: *const Image, line: *const Line) Error![4]u8 {
    comptime assert(Image.depth_valid(layout.color, layout.depth));

    assert(image.color == layout.color);
    assert(line.column < image.width);

    const depth = layout.depth;
    const raw = samples_of(layout, line);

    return switch (layout.color) {
        .gray => gray_of(depth, image, raw[0]),
        .rgb => rgb_of(depth, image, raw[0..3].*),
        .palette => palette_of(image, raw[0]),
        .gray_alpha => blend(@splat(level_of(depth, raw[0])), level_of(depth, raw[1])),
        .rgba => blend(levels_of(depth, raw[0..3].*), level_of(depth, raw[3])),
    };
}

fn samples_of(comptime layout: Layout, line: *const Line) [4]u16 {
    comptime assert(Image.depth_valid(layout.color, layout.depth));

    const channels = comptime Image.channel_count(layout.color);
    const mask = (1 << layout.depth) - 1;

    assert((line.column + 1) * channels * layout.depth <= line.bytes.len * 8);

    var raw: [4]u16 = @splat(0);

    for (raw[0..channels], 0..) |*value, channel| {
        const bit = (line.column * channels + channel) * layout.depth;
        const byte = line.bytes[@divFloor(bit, 8)];

        value.* = switch (layout.depth) {
            16 => std.mem.readInt(u16, line.bytes[@divFloor(bit, 8)..][0..2], .big),
            8 => byte,
            else => (byte >> @as(u3, @intCast(8 - layout.depth - bit % 8))) & mask,
        };

        assert(value.* <= mask);
    }

    return raw;
}

fn gray_of(comptime depth: u8, image: *const Image, raw: u16) [4]u8 {
    assert(image.color == .gray);
    assert(raw < @as(u32, 1) << depth);

    if (image.transparency_present) {
        if (raw == image.transparency_key[0]) return @splat(0);
    }

    return blend(@splat(level_of(depth, raw)), 255);
}

fn rgb_of(comptime depth: u8, image: *const Image, raw: [3]u16) [4]u8 {
    assert(image.color == .rgb);
    assert(std.mem.max(u16, &raw) < @as(u32, 1) << depth);

    if (image.transparency_present) {
        if (std.mem.eql(u16, &raw, &image.transparency_key)) return @splat(0);
    }

    return blend(levels_of(depth, raw), 255);
}

fn palette_of(image: *const Image, index: u16) Error![4]u8 {
    assert(image.color == .palette);
    assert(index < Image.palette_count_max);

    if (index >= image.palette_count) return error.PaletteIndexInvalid;

    return blend(image.palette[index], image.palette_alphas[index]);
}

fn levels_of(comptime depth: u8, raw: [3]u16) [3]u8 {
    comptime assert(depth >= 8);

    assert(std.mem.max(u16, &raw) < @as(u32, 1) << depth);

    return .{ level_of(depth, raw[0]), level_of(depth, raw[1]), level_of(depth, raw[2]) };
}

fn level_of(comptime depth: u8, raw: u16) u8 {
    comptime assert(depth >= 1);
    comptime assert(depth <= 16);

    assert(raw < @as(u32, 1) << depth);

    const result: u8 = switch (depth) {
        1 => @intCast(raw * 255),
        2 => @intCast(raw * 85),
        4 => @intCast(raw * 17),
        8 => @intCast(raw),
        16 => @intCast(raw >> 8),
        else => comptime unreachable,
    };

    if (raw == 0) assert(result == 0);

    return result;
}

fn blend(colors: [3]u8, alpha: u8) [4]u8 {
    comptime assert(@TypeOf(colors) == [3]u8);
    comptime assert(@TypeOf(alpha) == u8);

    var result: [4]u8 = undefined;

    for (result[0..3], colors) |*value, color| {
        value.* = @intCast(@divFloor(@as(u16, color) * alpha + 127, 255));

        assert(value.* <= color);
    }

    result[3] = alpha;

    if (alpha == 255) assert(std.mem.eql(u8, result[0..3], &colors));
    if (alpha == 0) assert(std.mem.allEqual(u8, &result, 0));

    return result;
}

const testing = std.testing;

test "packed samples read most significant bits first" {
    const bytes = [_]u8{ 0b1011_0010, 0b0100_0000 };
    const layout: Layout = .{ .color = .gray, .depth = 2 };
    const expected = [_]u16{ 2, 3, 0, 2, 1 };

    for (expected, 0..) |value, column| {
        const raw = samples_of(layout, &.{ .bytes = &bytes, .column = @intCast(column) });

        try testing.expectEqual(value, raw[0]);
    }
}

test "sixteen bit samples read big endian and reduce to their high byte" {
    const bytes = [_]u8{ 0xAB, 0xCD, 0x01, 0x02, 0xFF, 0x00 };
    const layout: Layout = .{ .color = .rgb, .depth = 16 };
    const raw = samples_of(layout, &.{ .bytes = &bytes, .column = 0 });

    try testing.expectEqualSlices(u16, &.{ 0xABCD, 0x0102, 0xFF00, 0 }, &raw);
    try testing.expectEqualSlices(u8, &.{ 0xAB, 0x01, 0xFF }, &levels_of(16, raw[0..3].*));
}

test "low depths scale to the full eight bit range" {
    try testing.expectEqual(@as(u8, 255), level_of(1, 1));
    try testing.expectEqual(@as(u8, 170), level_of(2, 2));
    try testing.expectEqual(@as(u8, 255), level_of(4, 15));
    try testing.expectEqual(@as(u8, 0xAB), level_of(16, 0xABCD));
}

test "blending over black rounds to the nearest level" {
    try testing.expectEqualSlices(u8, &.{ 255, 128, 0, 255 }, &blend(.{ 255, 128, 0 }, 255));
    try testing.expectEqualSlices(u8, &.{ 0, 0, 0, 0 }, &blend(.{ 255, 128, 9 }, 0));
    try testing.expectEqualSlices(u8, &.{ 128, 64, 2, 128 }, &blend(.{ 255, 128, 3 }, 128));
}
