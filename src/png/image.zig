const std = @import("std");

const chunk = @import("chunk.zig");

const assert = std.debug.assert;

const Image = @This();

bit_depth: u8,
color: Color,
data_end: u32,
data_size: u32,
data_start: u32,
height: u32,
interlaced: bool,
palette: [palette_count_max][3]u8,
palette_alphas: [palette_count_max]u8,
palette_count: u32,
transparency_key: [3]u16,
transparency_present: bool,
width: u32,

pub const Color = enum(u8) {
    gray = 0,
    rgb = 2,
    palette = 3,
    gray_alpha = 4,
    rgba = 6,
};

pub const SyntaxError = chunk.Error || error{
    ChunkOrderInvalid,
    DataMissing,
    HeaderInvalid,
    PaletteInvalid,
    PaletteMissing,
    TransparencyInvalid,
};

pub const UnsupportedError = error{
    ChunkUnsupported,
    DimensionsUnsupported,
};

pub const Error = SyntaxError || UnsupportedError;

pub const Extent = struct {
    height: u32,
    width: u32,
};

pub const Pass = struct {
    column_first: u32,
    column_step: u32,
    row_first: u32,
    row_step: u32,
};

const Stage = enum {
    after_data,
    before_data,
    data,
    start,
};

pub const height_max: u32 = 8192;
pub const inflated_size_max: u32 = pixels_max * 8 + height_max * 8;
pub const palette_count_max: u32 = 256;
pub const pixels_max: u32 = 1 << 25;
pub const width_max: u32 = 8192;

pub const passes_adam7 = [_]Pass{
    .{ .column_first = 0, .column_step = 8, .row_first = 0, .row_step = 8 },
    .{ .column_first = 4, .column_step = 8, .row_first = 0, .row_step = 8 },
    .{ .column_first = 0, .column_step = 4, .row_first = 4, .row_step = 8 },
    .{ .column_first = 2, .column_step = 4, .row_first = 0, .row_step = 4 },
    .{ .column_first = 0, .column_step = 2, .row_first = 2, .row_step = 4 },
    .{ .column_first = 1, .column_step = 2, .row_first = 0, .row_step = 2 },
    .{ .column_first = 0, .column_step = 1, .row_first = 1, .row_step = 2 },
};

pub const passes_single = [_]Pass{
    .{ .column_first = 0, .column_step = 1, .row_first = 0, .row_step = 1 },
};

const empty: Image = .{
    .bit_depth = 0,
    .color = .gray,
    .data_end = 0,
    .data_size = 0,
    .data_start = 0,
    .height = 0,
    .interlaced = false,
    .palette = @splat(.{ 0, 0, 0 }),
    .palette_alphas = @splat(255),
    .palette_count = 0,
    .transparency_key = @splat(0),
    .transparency_present = false,
    .width = 0,
};

comptime {
    assert(width_max * height_max >= pixels_max);
    assert(@as(u64, chunk.bytes_max) + inflated_size_max < std.math.maxInt(u32));
    assert(palette_count_max == 1 << 8);
}

pub fn parse(image: *Image, bytes: []const u8) Error!void {
    assert(bytes.len <= chunk.bytes_max);
    assert(chunk.overhead > 0);

    var reader = try chunk.Reader.init(bytes);
    var stage: Stage = .start;

    image.* = empty;

    for (0..@divFloor(bytes.len, chunk.overhead) + 1) |_| {
        const current = switch (try reader.next()) {
            .chunk => |found| found,
            .end => return error.Truncated,
        };

        if (current.kind == chunk.kind_end) return image.finish(stage, &current);

        stage = try image.accept(stage, &current);
    }

    unreachable;
}

fn finish(image: *const Image, stage: Stage, current: *const chunk.Chunk) Error!void {
    assert(current.kind == chunk.kind_end);
    assert(current.offset >= chunk.signature.len);

    if (current.data.len != 0) return error.ChunkLengthInvalid;

    switch (stage) {
        .start => return error.ChunkOrderInvalid,
        .before_data => return error.DataMissing,
        .after_data, .data => {},
    }

    if (image.data_size == 0) return error.DataMissing;

    assert(image.width > 0);
    assert(image.data_end > image.data_start);
}

fn accept(image: *Image, stage: Stage, current: *const chunk.Chunk) Error!Stage {
    assert(current.kind != chunk.kind_end);
    assert(current.offset >= chunk.signature.len);

    if (current.kind == chunk.kind_header) {
        if (stage != .start) return error.ChunkOrderInvalid;

        try image.header_parse(current.data);

        return .before_data;
    }

    if (stage == .start) return error.ChunkOrderInvalid;
    if (current.kind == chunk.kind_data) return image.data_accept(stage, current);

    if (current.kind == chunk.kind_palette) {
        if (stage != .before_data) return error.ChunkOrderInvalid;

        try image.palette_parse(current.data);

        return stage;
    }

    if (current.kind == chunk.kind_transparency) {
        if (stage != .before_data) return error.ChunkOrderInvalid;

        try image.transparency_parse(current.data);

        return stage;
    }

    if (current.critical()) return error.ChunkUnsupported;
    if (stage == .data) return .after_data;

    return stage;
}

fn data_accept(image: *Image, stage: Stage, current: *const chunk.Chunk) Error!Stage {
    assert(current.kind == chunk.kind_data);
    assert(stage != .start);

    switch (stage) {
        .after_data => return error.ChunkOrderInvalid,
        .before_data => {
            if (image.color == .palette) {
                if (image.palette_count == 0) return error.PaletteMissing;
            }

            image.data_start = current.offset;
        },
        .data => {},
        .start => unreachable,
    }

    const size: u32 = @intCast(current.data.len);

    image.data_size += size;
    image.data_end = current.offset + chunk.overhead + size;

    assert(image.data_end <= chunk.bytes_max);
    assert(image.data_size < image.data_end);

    return .data;
}

fn header_parse(image: *Image, data: []const u8) Error!void {
    assert(image.width == 0);
    assert(image.data_size == 0);

    if (data.len != 13) return error.HeaderInvalid;

    const width = std.mem.readInt(u32, data[0..4], .big);
    const height = std.mem.readInt(u32, data[4..8], .big);

    if (width == 0) return error.HeaderInvalid;
    if (height == 0) return error.HeaderInvalid;
    if (width > chunk.length_max) return error.HeaderInvalid;
    if (height > chunk.length_max) return error.HeaderInvalid;
    if (width > width_max) return error.DimensionsUnsupported;
    if (height > height_max) return error.DimensionsUnsupported;
    if (width * height > pixels_max) return error.DimensionsUnsupported;
    if (data[10] != 0) return error.HeaderInvalid;
    if (data[11] != 0) return error.HeaderInvalid;
    if (data[12] > 1) return error.HeaderInvalid;

    const color = color_of(data[9]) orelse return error.HeaderInvalid;
    const bit_depth = data[8];

    if (!depth_valid(color, bit_depth)) return error.HeaderInvalid;

    image.bit_depth = bit_depth;
    image.color = color;
    image.height = height;
    image.interlaced = data[12] == 1;
    image.width = width;

    assert(image.pixel_step() >= 1);
    assert(image.inflated_size() <= inflated_size_max);
}

fn color_of(value: u8) ?Color {
    const color: ?Color = switch (value) {
        0 => .gray,
        2 => .rgb,
        3 => .palette,
        4 => .gray_alpha,
        6 => .rgba,
        else => null,
    };

    if (color) |known| assert(@backingInt(known) == value);
    if (value > @backingInt(Color.rgba)) assert(color == null);

    return color;
}

pub fn depth_valid(color: Color, bit_depth: u8) bool {
    if (bit_depth == 0) return false;
    if (bit_depth > 16) return false;
    if (!std.math.isPowerOfTwo(bit_depth)) return false;

    return switch (color) {
        .gray => true,
        .palette => bit_depth <= 8,
        .gray_alpha, .rgb, .rgba => bit_depth >= 8,
    };
}

fn palette_parse(image: *Image, data: []const u8) Error!void {
    assert(image.width > 0);
    assert(image.data_size == 0);

    switch (image.color) {
        .gray, .gray_alpha => return error.PaletteInvalid,
        .palette, .rgb, .rgba => {},
    }

    if (image.palette_count > 0) return error.ChunkOrderInvalid;
    if (data.len == 0) return error.PaletteInvalid;
    if (data.len % 3 != 0) return error.PaletteInvalid;
    if (data.len > palette_count_max * 3) return error.PaletteInvalid;

    const count: u32 = @intCast(@divExact(data.len, 3));

    if (image.color == .palette) {
        if (count > @as(u32, 1) << @intCast(image.bit_depth)) return error.PaletteInvalid;
    }

    for (image.palette[0..count], 0..) |*entry, index| {
        entry.* = data[index * 3 ..][0..3].*;
    }

    image.palette_count = count;

    assert(image.palette_count >= 1);
    assert(image.palette_count <= palette_count_max);
}

fn transparency_parse(image: *Image, data: []const u8) Error!void {
    assert(image.width > 0);
    assert(image.data_size == 0);

    if (data.len > palette_count_max) return error.TransparencyInvalid;
    if (image.transparency_present) return error.ChunkOrderInvalid;

    switch (image.color) {
        .gray_alpha, .rgba => return error.TransparencyInvalid,
        .palette => {
            if (image.palette_count == 0) return error.ChunkOrderInvalid;
            if (data.len > image.palette_count) return error.TransparencyInvalid;

            @memcpy(image.palette_alphas[0..data.len], data);
        },
        .gray, .rgb => try image.key_parse(data),
    }

    image.transparency_present = true;
}

fn key_parse(image: *Image, data: []const u8) Error!void {
    assert(image.color == .gray or image.color == .rgb);
    assert(image.bit_depth >= 1);
    assert(data.len <= palette_count_max);

    if (data.len != channel_count(image.color) * 2) return error.TransparencyInvalid;

    const level_max: u32 = (@as(u32, 1) << @intCast(image.bit_depth)) - 1;

    for (image.transparency_key[0..@divExact(data.len, 2)], 0..) |*value, index| {
        value.* = std.mem.readInt(u16, data[index * 2 ..][0..2], .big);

        if (value.* > level_max) return error.TransparencyInvalid;
    }
}

pub fn channel_count(color: Color) u32 {
    const count: u32 = switch (color) {
        .gray, .palette => 1,
        .gray_alpha => 2,
        .rgb => 3,
        .rgba => 4,
    };

    assert(count >= 1);
    assert(count <= 4);

    return count;
}

pub fn pixel_step(image: *const Image) u32 {
    assert(image.bit_depth >= 1);
    assert(image.bit_depth <= 16);

    const bits = channel_count(image.color) * image.bit_depth;
    const step = @max(1, @divFloor(bits, 8));

    assert(step <= 8);

    return step;
}

pub fn row_size(image: *const Image, width: u32) u32 {
    assert(width >= 1);
    assert(width <= image.width);

    const bits = width * channel_count(image.color) * image.bit_depth;
    const size = @divCeil(bits, 8);

    assert(size <= width * 8);

    return size;
}

pub fn pass_extent(image: *const Image, pass: Pass) Extent {
    assert(pass.column_step >= 1);
    assert(pass.row_step >= 1);

    const width = if (image.width > pass.column_first)
        @divCeil(image.width - pass.column_first, pass.column_step)
    else
        0;

    const height = if (image.height > pass.row_first)
        @divCeil(image.height - pass.row_first, pass.row_step)
    else
        0;

    assert(width <= image.width);
    assert(height <= image.height);

    return .{ .height = height, .width = width };
}

pub fn passes(image: *const Image) []const Pass {
    assert(image.width >= 1);
    assert(image.height >= 1);

    if (image.interlaced) return &passes_adam7;

    return &passes_single;
}

pub fn inflated_size(image: *const Image) u32 {
    assert(image.width >= 1);
    assert(image.height >= 1);

    var total: u64 = 0;

    for (image.passes()) |pass| {
        const extent = image.pass_extent(pass);

        if (extent.width == 0) continue;
        if (extent.height == 0) continue;

        total += @as(u64, extent.height) * (image.row_size(extent.width) + 1);
    }

    assert(total > 0);
    assert(total <= inflated_size_max);

    return @intCast(total);
}

const testing = std.testing;

fn sample_of(color: Color, bit_depth: u8) Image {
    assert(depth_valid(color, bit_depth));
    assert(bit_depth <= 16);

    var image = empty;

    image.bit_depth = bit_depth;
    image.color = color;
    image.height = 17;
    image.width = 23;

    return image;
}

test "rows pack their bits and round up to whole bytes" {
    const gray = sample_of(.gray, 1);
    const rgba = sample_of(.rgba, 16);

    try testing.expectEqual(@as(u32, 3), gray.row_size(23));
    try testing.expectEqual(@as(u32, 1), gray.pixel_step());
    try testing.expectEqual(@as(u32, 23 * 8), rgba.row_size(23));
    try testing.expectEqual(@as(u32, 8), rgba.pixel_step());
}

test "the seven interlaced passes cover every pixel exactly once" {
    var image = sample_of(.rgb, 8);
    var covered: [17 * 23]u8 = @splat(0);

    image.interlaced = true;

    for (image.passes()) |pass| {
        const extent = image.pass_extent(pass);

        for (0..extent.height) |row| {
            for (0..extent.width) |column| {
                const target_row = pass.row_first + row * pass.row_step;
                const target_column = pass.column_first + column * pass.column_step;

                covered[target_row * 23 + target_column] += 1;
            }
        }
    }

    for (covered) |count| try testing.expectEqual(@as(u8, 1), count);
}

test "an interlaced image smaller than a block skips its empty passes" {
    var image = sample_of(.rgba, 8);

    image.height = 1;
    image.interlaced = true;
    image.width = 1;

    try testing.expectEqual(@as(u32, 5), image.inflated_size());
}

test "only the depths the specification lists are valid for each colour" {
    try testing.expect(depth_valid(.gray, 2));
    try testing.expect(!depth_valid(.rgb, 4));
    try testing.expect(!depth_valid(.palette, 16));
    try testing.expect(depth_valid(.rgba, 16));
    try testing.expectEqual(@as(?Color, null), color_of(5));
    try testing.expectEqual(@as(?Color, .gray_alpha), color_of(4));
}
