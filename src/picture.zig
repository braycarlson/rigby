const std = @import("std");

const jpeg = @import("jpeg.zig");
const png = @import("png.zig");

const assert = std.debug.assert;

pub const Reserve = struct {
    file: []u8,
    pixels: []u8,
    scratch: []u8,
};

pub const Target = struct {
    height: u32,
    planes: []f32,
    width: u32,
};

pub const Sprite = struct {
    alpha: []const u8,
    colors: []const u8,
    height: u32,
    width: u32,

    pub fn valid(sprite: *const Sprite) bool {
        assert(sprite.width <= png.limits.width_max);
        assert(sprite.height <= png.limits.height_max);

        const pixels = @as(u64, sprite.width) * sprite.height;

        if (pixels == 0) return false;
        if (sprite.alpha.len != pixels) return false;

        return sprite.colors.len == pixels * 3;
    }
};

pub const Error = png.Error || jpeg.Error || error{
    ImageTooLarge,
    ImageUnsupported,
};

const Format = enum {
    rgb,
    yuyv,
};

pub const Image = struct {
    format: Format,
    height: u32,
    pixels: []const u8,
    width: u32,

    fn stride(image: *const Image) u32 {
        assert(image.width > 0);
        assert(image.width <= png.limits.width_max);

        return switch (image.format) {
            .rgb => image.width * 3,
            .yuyv => @divFloor(image.width + 1, 2) * 4,
        };
    }

    pub fn middle(image: *const Image) Point {
        assert(image.width > 0);
        assert(image.height > 0);

        return .{
            .column = @as(f32, @floatFromInt(image.width)) * 0.5,
            .row = @as(f32, @floatFromInt(image.height)) * 0.5,
        };
    }
};

pub const Point = struct {
    column: f32,
    row: f32,
};

pub const Window = struct {
    column: f32,
    row: f32,
    scale: f32,

    pub fn image_of(window: Window, point: Point) Point {
        assert(window.scale > 0);
        assert(std.math.isFinite(point.column));

        return .{
            .column = window.column + point.column / window.scale,
            .row = window.row + point.row / window.scale,
        };
    }

    pub fn target_of(window: Window, point: Point) Point {
        assert(window.scale > 0);
        assert(std.math.isFinite(point.column));

        return .{
            .column = (point.column - window.column) * window.scale,
            .row = (point.row - window.row) * window.scale,
        };
    }
};

const Position = struct {
    column: u32,
    row: u32,
};

const Interval = struct {
    high: f32,
    low: f32,

    fn weight(interval: Interval, cell: u32) f32 {
        assert(interval.low < interval.high);
        assert(@as(f32, @floatFromInt(cell)) < interval.high);

        const start: f32 = @floatFromInt(cell);
        const covered = @min(interval.high, start + 1) - @max(interval.low, start);

        return @max(covered, 0);
    }

    fn cells(interval: Interval, extent: u32) Cells {
        assert(interval.low >= 0);
        assert(extent > 0);

        const first: u32 = @min(@as(u32, @intFromFloat(@floor(interval.low))), extent - 1);
        const end: u32 = @min(@as(u32, @intFromFloat(@ceil(interval.high))), extent);

        return .{ .end = @max(end, first + 1), .first = first };
    }
};

const Cells = struct {
    end: u32,
    first: u32,
};

const Box = struct {
    columns: Interval,
    rows: Interval,
};

const Yuv = struct {
    blue: u8,
    luma: u8,
    red: u8,
};

pub const file_bytes_max: u32 = 32 << 20;
pub const pixels_max: u32 = 1 << 25;
pub const pixel_bytes_max: u32 = pixels_max * 3;
pub const reserve_bytes: u64 = @as(u64, file_bytes_max) + pixel_bytes_max + scratch_bytes_max;
pub const scratch_bytes_max: u32 = 160 << 20;
pub const sprite_side_max: u32 = 1024;
pub const sprite_bytes_max: u32 = sprite_side_max * sprite_side_max * 4;

comptime {
    assert(pixel_bytes_max >= jpeg.limits.output_bytes_max);
    assert(pixels_max == jpeg.limits.pixels_max);
    assert(pixels_max == png.limits.pixels_max);
    assert(file_bytes_max <= png.limits.bytes_max);
    assert(file_bytes_max <= jpeg.limits.bytes_max);
    assert(sprite_bytes_max <= pixel_bytes_max);
}

pub fn reserve_carve(memory: []u8) Reserve {
    assert(memory.len == reserve_bytes);
    assert(file_bytes_max > 0);

    const result: Reserve = .{
        .file = memory[0..file_bytes_max],
        .pixels = memory[file_bytes_max..][0..pixel_bytes_max],
        .scratch = memory[file_bytes_max + pixel_bytes_max ..][0..scratch_bytes_max],
    };

    assert(result.scratch.len == scratch_bytes_max);

    return result;
}

pub fn decode(reserve: *const Reserve, bytes: []const u8, target: *const Target) Error!void {
    assert(bytes.len <= reserve.file.len);
    assert(target.planes.len == @as(u64, target.width) * target.height * 3);

    const image = try image_decode(reserve, bytes);

    cover_fill(&image, target);
}

pub fn fill(image: *const Image, target: *const Target, window: Window) void {
    assert(target.planes.len == @as(u64, target.width) * target.height * 3);
    assert(window.scale > 0);

    const image_width: f32 = @floatFromInt(image.width);
    const image_height: f32 = @floatFromInt(image.height);
    const plane_size = @as(usize, target.width) * target.height;
    const step = 1.0 / window.scale;

    assert(window.column >= 0);
    assert(window.column < image_width);
    assert(window.row >= 0);
    assert(window.row < image_height);

    for (0..target.height) |row| {
        const row_position: f32 = @floatFromInt(row);
        const image_row = window.row + (row_position + 0.5) / window.scale - 0.5;
        const row_low = @max(window.row + row_position * step, 0);
        const rows: Interval = .{ .high = @min(row_low + step, image_height), .low = row_low };

        for (0..target.width) |column| {
            const column_position: f32 = @floatFromInt(column);
            const image_column = window.column + (column_position + 0.5) / window.scale - 0.5;
            const column_low = @max(window.column + column_position * step, 0);
            const column_high = @min(column_low + step, image_width);
            const columns: Interval = .{ .high = column_high, .low = column_low };
            const point: Point = .{ .column = image_column, .row = image_row };
            const box: Box = .{ .columns = columns, .rows = rows };
            const color = if (window.scale < 1) area(image, box) else bilinear(image, point);
            const index = row * target.width + column;

            for (0..3) |channel| target.planes[channel * plane_size + index] = color[channel];
        }
    }
}

pub fn image_decode(reserve: *const Reserve, bytes: []const u8) Error!Image {
    assert(bytes.len <= reserve.file.len);
    assert(reserve.pixels.len <= pixel_bytes_max);

    if (std.mem.startsWith(u8, bytes, "\x89PNG")) return png_decode(reserve, bytes);
    if (!std.mem.startsWith(u8, bytes, "\xff\xd8")) return error.ImageUnsupported;

    var decoder: jpeg.Decoder = undefined;
    const decoded = try decoder.decode(bytes, reserve.pixels);

    var result: Image = .{
        .format = .yuyv,
        .height = decoded.height,
        .pixels = reserve.pixels,
        .width = decoded.width,
    };

    result.pixels = reserve.pixels[0 .. result.stride() * result.height];

    return result;
}

pub fn window_covering(image: *const Image, target: *const Target, focus: Point) Window {
    assert(std.math.isFinite(focus.column));
    assert(std.math.isFinite(focus.row));

    const image_width: f32 = @floatFromInt(image.width);
    const image_height: f32 = @floatFromInt(image.height);
    const target_width: f32 = @floatFromInt(target.width);
    const target_height: f32 = @floatFromInt(target.height);
    const scale = @max(target_width / image_width, target_height / image_height);
    const span_column = target_width / scale;
    const span_row = target_height / scale;
    const column_last = @max(image_width - span_column, 0);
    const row_last = @max(image_height - span_row, 0);

    const result: Window = .{
        .column = std.math.clamp(focus.column - span_column * 0.5, 0, column_last),
        .row = std.math.clamp(focus.row - span_row * 0.5, 0, row_last),
        .scale = scale,
    };

    assert(result.scale > 0);

    return result;
}

fn png_decode(reserve: *const Reserve, bytes: []const u8) Error!Image {
    assert(bytes.len <= png.limits.bytes_max);
    assert(reserve.pixels.len <= pixel_bytes_max);

    const header = try png.header(bytes);
    const pixels = @as(u64, header.width) * header.height;

    if (pixels > pixels_max) return error.ImageTooLarge;
    if (pixels * 3 > reserve.pixels.len) return error.ImageTooLarge;
    if (header.scratch_size > reserve.scratch.len) return error.ImageTooLarge;

    const rgb = reserve.pixels[0..@intCast(pixels * 3)];

    try png.decode(bytes, &.{
        .output_alpha = null,
        .output_rgb = rgb,
        .scratch = reserve.scratch[0..header.scratch_size],
    });

    return .{ .format = .rgb, .height = header.height, .pixels = rgb, .width = header.width };
}

pub fn sprite_decode(reserve: *const Reserve, bytes: []const u8, storage: []u8) Error!Sprite {
    assert(bytes.len <= reserve.file.len);
    assert(storage.len == sprite_bytes_max);

    if (!std.mem.startsWith(u8, bytes, "\x89PNG")) return error.ImageUnsupported;

    const header = try png.header(bytes);
    const pixels = @as(u64, header.width) * header.height;

    if (pixels * 4 > reserve.pixels.len) return error.ImageTooLarge;
    if (header.scratch_size > reserve.scratch.len) return error.ImageTooLarge;

    const count: u32 = @intCast(pixels);
    const colors = reserve.pixels[0 .. count * 3];
    const alpha = reserve.pixels[count * 3 ..][0..count];

    try png.decode(bytes, &.{
        .output_alpha = alpha,
        .output_rgb = colors,
        .scratch = reserve.scratch[0..header.scratch_size],
    });

    const decoded: Sprite = .{
        .alpha = alpha,
        .colors = colors,
        .height = header.height,
        .width = header.width,
    };

    const result = sprite_fit(&decoded, storage);

    assert(result.valid());
    assert(@max(result.width, result.height) <= sprite_side_max);

    return result;
}

fn sprite_fit(source: *const Sprite, storage: []u8) Sprite {
    assert(source.valid());
    assert(storage.len == sprite_bytes_max);

    const side_max: f32 = @floatFromInt(sprite_side_max);
    const side: f32 = @floatFromInt(@max(source.width, source.height));

    return sprite_scaled(source, @min(1, side_max / side), storage);
}

pub fn sprite_scaled(source: *const Sprite, scale: f32, storage: []u8) Sprite {
    assert(source.valid());
    assert(scale > 0);
    assert(scale <= 1);

    const width = extent_scaled(source.width, scale);
    const height = extent_scaled(source.height, scale);
    const count = width * height;

    assert(storage.len >= count * 4);

    const colors = storage[0 .. count * 3];
    const alpha = storage[count * 3 ..][0..count];

    if (scale == 1) {
        @memcpy(colors, source.colors);
        @memcpy(alpha, source.alpha);
    } else {
        for (0..height) |row| {
            for (0..width) |column| {
                const position: Position = .{ .column = @intCast(column), .row = @intCast(row) };
                const value = sprite_area(source, box_of(position, scale, source));
                const index = row * width + column;

                for (colors[index * 3 ..][0..3], value[0..3]) |*byte, level| {
                    byte.* = byte_of(level);
                }

                alpha[index] = byte_of(value[3]);
            }
        }
    }

    const result: Sprite = .{ .alpha = alpha, .colors = colors, .height = height, .width = width };

    assert(result.valid());

    return result;
}

fn extent_scaled(extent: u32, scale: f32) u32 {
    assert(extent > 0);
    assert(scale > 0);
    assert(scale <= 1);

    const scaled: f32 = @round(@as(f32, @floatFromInt(extent)) * scale);
    const result: u32 = @max(1, @as(u32, @intFromFloat(scaled)));

    assert(result <= extent);

    return result;
}

fn box_of(position: Position, scale: f32, source: *const Sprite) Box {
    assert(scale > 0);
    assert(scale < 1);
    assert(position.column < source.width);
    assert(position.row < source.height);

    const step: f32 = 1 / scale;
    const column: f32 = @floatFromInt(position.column);
    const row: f32 = @floatFromInt(position.row);
    const width: f32 = @floatFromInt(source.width);
    const height: f32 = @floatFromInt(source.height);
    const column_low = @min(column * step, width - 1);
    const row_low = @min(row * step, height - 1);

    return .{
        .columns = .{ .high = @min(column_low + step, width), .low = column_low },
        .rows = .{ .high = @min(row_low + step, height), .low = row_low },
    };
}

fn sprite_area(source: *const Sprite, box: Box) [4]f32 {
    assert(box.columns.high <= @as(f32, @floatFromInt(source.width)));
    assert(box.rows.high <= @as(f32, @floatFromInt(source.height)));

    const columns = box.columns.cells(source.width);
    const rows = box.rows.cells(source.height);
    var sum: [4]f32 = @splat(0);
    var total: f32 = 0;

    for (rows.first..rows.end) |row| {
        const weight_row = box.rows.weight(@intCast(row));

        for (columns.first..columns.end) |column| {
            const weight = weight_row * box.columns.weight(@intCast(column));
            const index = row * source.width + column;
            const pixel = source.colors[index * 3 ..][0..3];
            const levels = [4]u8{ pixel[0], pixel[1], pixel[2], source.alpha[index] };

            for (&sum, levels) |*accumulated, level| accumulated.* += level_of(level) * weight;

            total += weight;
        }
    }

    assert(total > 0);

    var result: [4]f32 = undefined;

    for (&result, sum) |*value, accumulated| value.* = accumulated / total;

    assert(result[3] <= 1);

    return result;
}

fn byte_of(level: f32) u8 {
    assert(level >= 0);
    assert(level <= 1 + 1e-6);

    const result: u8 = @intFromFloat(@round(@min(level, 1) * 255));

    assert(@abs(level_of(result) - @min(level, 1)) <= 0.5 / 255.0 + 1e-6);

    return result;
}

fn cover_fill(image: *const Image, target: *const Target) void {
    assert(image.width > 0);
    assert(target.width > 0);

    fill(image, target, window_covering(image, target, image.middle()));
}

fn area(source: *const Image, box: Box) [3]f32 {
    assert(box.columns.high <= @as(f32, @floatFromInt(source.width)));
    assert(box.rows.high <= @as(f32, @floatFromInt(source.height)));

    const columns = box.columns.cells(source.width);
    const rows = box.rows.cells(source.height);
    var sum: [3]f32 = @splat(0);
    var total: f32 = 0;

    for (rows.first..rows.end) |row| {
        const weight_row = box.rows.weight(@intCast(row));

        for (columns.first..columns.end) |column| {
            const weight = weight_row * box.columns.weight(@intCast(column));
            const color = sample(source, .{ .column = @intCast(column), .row = @intCast(row) });

            for (&sum, color) |*accumulated, level| accumulated.* += level * weight;

            total += weight;
        }
    }

    assert(total > 0);

    var result: [3]f32 = undefined;

    for (&result, sum) |*value, accumulated| value.* = accumulated / total;

    return result;
}

fn bilinear(source: *const Image, point: Point) [3]f32 {
    assert(!std.math.isNan(point.column));
    assert(!std.math.isNan(point.row));

    const column_last: f32 = @floatFromInt(source.width - 1);
    const row_last: f32 = @floatFromInt(source.height - 1);
    const column = std.math.clamp(point.column, 0, column_last);
    const row = std.math.clamp(point.row, 0, row_last);
    const left: u32 = @intFromFloat(@floor(column));
    const top: u32 = @intFromFloat(@floor(row));
    const right = @min(left + 1, source.width - 1);
    const bottom = @min(top + 1, source.height - 1);
    const across = column - @as(f32, @floatFromInt(left));
    const down = row - @as(f32, @floatFromInt(top));
    const top_left = sample(source, .{ .column = left, .row = top });
    const top_right = sample(source, .{ .column = right, .row = top });
    const bottom_left = sample(source, .{ .column = left, .row = bottom });
    const bottom_right = sample(source, .{ .column = right, .row = bottom });

    var result: [3]f32 = undefined;

    for (&result, 0..) |*value, channel| {
        const upper = top_left[channel] * (1 - across) + top_right[channel] * across;
        const lower = bottom_left[channel] * (1 - across) + bottom_right[channel] * across;

        value.* = upper * (1 - down) + lower * down;
    }

    assert(result[0] >= 0);

    return result;
}

fn sample(source: *const Image, position: Position) [3]f32 {
    assert(position.column < source.width);
    assert(position.row < source.height);

    const line = source.pixels[position.row * source.stride() ..];

    switch (source.format) {
        .rgb => {
            const pixel = line[position.column * 3 ..][0..3];

            return .{ level_of(pixel[0]), level_of(pixel[1]), level_of(pixel[2]) };
        },
        .yuyv => {
            const pair = line[(position.column & ~@as(u32, 1)) * 2 ..][0..4];
            const luma = if (position.column % 2 == 0) pair[0] else pair[2];

            return rgb_of_yuv(.{ .blue = pair[1], .luma = luma, .red = pair[3] });
        },
    }
}

fn level_of(byte: u8) f32 {
    const value: f32 = @floatFromInt(byte);
    const result = value / 255;

    assert(result <= 1);

    return result;
}

fn rgb_of_yuv(yuv: Yuv) [3]f32 {
    assert(yuv.luma <= 255);
    assert(yuv.blue <= 255);

    const luma_scale: f32 = 255.0 / 219.0;
    const chroma_scale: f32 = 255.0 / 224.0;
    const luma = (@as(f32, @floatFromInt(yuv.luma)) - 16) * luma_scale;
    const blue = (@as(f32, @floatFromInt(yuv.blue)) - 128) * chroma_scale;
    const red = (@as(f32, @floatFromInt(yuv.red)) - 128) * chroma_scale;
    const full: f32 = 255;

    const result: [3]f32 = .{
        std.math.clamp((luma + 1.402 * red) / full, 0, 1),
        std.math.clamp((luma - 0.344136 * blue - 0.714136 * red) / full, 0, 1),
        std.math.clamp((luma + 1.772 * blue) / full, 0, 1),
    };

    assert(result[2] >= 0);

    return result;
}

const testing = std.testing;

const fixture_encoded = @embedFile("png/fixtures/rgb8.png");
const fixture_pixels = @embedFile("png/fixtures/rgb8.rgb");

test "a picture at the target size lands on the planes unchanged" {
    const rgb = [_]u8{ 0, 51, 102, 153, 204, 255, 10, 20, 30, 40, 50, 60 };
    const source: Image = .{ .format = .rgb, .height = 2, .pixels = &rgb, .width = 2 };
    var planes: [12]f32 = undefined;
    const target: Target = .{ .height = 2, .planes = &planes, .width = 2 };

    cover_fill(&source, &target);

    for (0..4) |pixel| {
        for (0..3) |channel| {
            const expected: f32 = @as(f32, @floatFromInt(rgb[pixel * 3 + channel])) / 255;

            try testing.expectApproxEqAbs(expected, planes[channel * 4 + pixel], 1e-6);
        }
    }
}

test "a wider picture is cropped to its centre and a smaller one is stretched to cover" {
    const columns = [_]u8{ 10, 10, 10, 20, 20, 20, 30, 30, 30, 40, 40, 40 };
    const wide: Image = .{ .format = .rgb, .height = 1, .pixels = &columns, .width = 4 };
    var narrow: [6]f32 = undefined;

    cover_fill(&wide, &.{ .height = 1, .planes = &narrow, .width = 2 });

    try testing.expectApproxEqAbs(@as(f32, 20.0 / 255.0), narrow[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 30.0 / 255.0), narrow[1], 1e-6);

    const pair = [_]u8{ 0, 0, 0, 255, 255, 255 };
    const small: Image = .{ .format = .rgb, .height = 1, .pixels = &pair, .width = 2 };
    var large: [12]f32 = undefined;

    cover_fill(&small, &.{ .height = 1, .planes = &large, .width = 4 });

    const expected = [_]f32{ 0, 0.25, 0.75, 1 };

    for (expected, large[0..4]) |want, got| try testing.expectApproxEqAbs(want, got, 1e-6);
}

test "a picture halved in each direction becomes the mean of each two by two block" {
    var prng = std.Random.DefaultPrng.init(0x70696374);
    const random = prng.random();
    var rgb: [8 * 4 * 3]u8 = undefined;
    var planes: [4 * 2 * 3]f32 = undefined;

    random.bytes(&rgb);

    const source: Image = .{ .format = .rgb, .height = 4, .pixels = &rgb, .width = 8 };

    cover_fill(&source, &.{ .height = 2, .planes = &planes, .width = 4 });

    for (0..2) |row| {
        for (0..4) |column| {
            for (0..3) |channel| {
                var sum: f32 = 0;

                for ([_][2]usize{ .{ 0, 0 }, .{ 0, 1 }, .{ 1, 0 }, .{ 1, 1 } }) |offset| {
                    const pixel = (row * 2 + offset[0]) * 8 + column * 2 + offset[1];

                    sum += @floatFromInt(rgb[pixel * 3 + channel]);
                }

                const actual = planes[channel * 8 + row * 4 + column];

                try testing.expectApproxEqAbs(sum / (4.0 * 255.0), actual, 1e-5);
            }
        }
    }
}

test "a shrunken picture of one colour keeps that colour everywhere" {
    var rgb: [37 * 23 * 3]u8 = undefined;
    var planes: [11 * 7 * 3]f32 = undefined;

    for (0..37 * 23) |pixel| rgb[pixel * 3 ..][0..3].* = .{ 40, 120, 200 };

    const source: Image = .{ .format = .rgb, .height = 23, .pixels = &rgb, .width = 37 };

    cover_fill(&source, &.{ .height = 7, .planes = &planes, .width = 11 });

    for (0..3) |channel| {
        const expected = level_of(rgb[channel]);

        for (planes[channel * 77 ..][0..77]) |value| {
            try testing.expectApproxEqAbs(expected, value, 1e-5);
        }
    }
}

test "a PNG fixture decodes to its reference levels" {
    const header = try png.header(fixture_encoded);
    const plane_size = header.width * header.height;
    const buffers = try testing.allocator.alloc(u8, plane_size * 3 + header.scratch_size);
    defer testing.allocator.free(buffers);

    const planes = try testing.allocator.alloc(f32, plane_size * 3);
    defer testing.allocator.free(planes);

    var file: [fixture_encoded.len]u8 = undefined;

    const reserve: Reserve = .{
        .file = &file,
        .pixels = buffers[0 .. plane_size * 3],
        .scratch = buffers[plane_size * 3 ..],
    };

    const target: Target = .{ .height = header.height, .planes = planes, .width = header.width };

    try decode(&reserve, fixture_encoded, &target);

    for (0..plane_size) |pixel| {
        for (0..3) |channel| {
            const byte = fixture_pixels[pixel * 3 + channel];
            const expected: f32 = @as(f32, @floatFromInt(byte)) / 255;

            try testing.expectApproxEqAbs(expected, planes[channel * plane_size + pixel], 1e-6);
        }
    }
}

test "neutral YUYV converts to grey and an unknown signature is refused" {
    const grey = rgb_of_yuv(.{ .blue = 128, .luma = 126, .red = 128 });

    try testing.expectApproxEqAbs(grey[0], grey[1], 1e-6);
    try testing.expectApproxEqAbs(grey[1], grey[2], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 110.0 / 219.0), grey[0], 1e-5);

    var file: [16]u8 = undefined;
    var pixels: [16]u8 = undefined;
    var scratch: [16]u8 = undefined;
    var planes: [3]f32 = undefined;
    const reserve: Reserve = .{ .file = &file, .pixels = &pixels, .scratch = &scratch };
    const target: Target = .{ .height = 1, .planes = &planes, .width = 1 };

    try testing.expectError(error.ImageUnsupported, decode(&reserve, "GIF89a", &target));
}

test "a YUYV picture of odd width keeps each row's level in every column" {
    const width: u32 = 5;
    const height: u32 = 3;
    const stride: u32 = 12;
    const plane_size = width * height;
    var pixels: [stride * height]u8 = undefined;
    var planes: [plane_size * 3]f32 = undefined;

    for (0..height) |row| {
        const luma: u8 = @intCast(40 + 60 * row);

        for (0..@divExact(stride, 4)) |pair| {
            pixels[row * stride + pair * 4 ..][0..4].* = .{ luma, 128, luma, 128 };
        }
    }

    const source: Image = .{ .format = .yuyv, .height = height, .pixels = &pixels, .width = width };

    cover_fill(&source, &.{ .height = height, .planes = &planes, .width = width });

    for (0..3) |channel| {
        for (0..height) |row| {
            const expected: f32 = @as(f32, @floatFromInt(24 + 60 * row)) / 219;
            const levels = planes[channel * plane_size + row * width ..][0..width];

            for (levels) |level| try testing.expectApproxEqAbs(expected, level, 1e-5);
        }
    }
}

test "a covering window centres its focus and stays inside the picture" {
    var pixels: [10 * 40 * 3]u8 = undefined;
    var planes: [16 * 9 * 3]f32 = undefined;

    for (0..40) |row| @memset(pixels[row * 30 ..][0..30], if (row < 20) 0 else 255);

    const tall: Image = .{ .format = .rgb, .height = 40, .pixels = &pixels, .width = 10 };
    const target: Target = .{ .height = 9, .planes = &planes, .width = 16 };
    const top = window_covering(&tall, &target, .{ .column = 5, .row = 1 });
    const middle = window_covering(&tall, &target, .{ .column = 5, .row = 20 });
    const bottom = window_covering(&tall, &target, .{ .column = 9, .row = 39 });

    try testing.expectApproxEqAbs(@as(f32, 1.6), middle.scale, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0), top.row, 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 20 - 9.0 / 1.6 / 2.0), middle.row, 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 40 - 9.0 / 1.6), bottom.row, 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 0), bottom.column, 1e-6);

    fill(&tall, &target, top);

    for (planes) |level| try testing.expectApproxEqAbs(@as(f32, 0), level, 1e-6);

    fill(&tall, &target, bottom);

    for (planes) |level| try testing.expectApproxEqAbs(@as(f32, 1), level, 1e-6);
}

test "a point carried into a window and back returns to where it started" {
    const window: Window = .{ .column = 12.5, .row = 3.25, .scale = 0.375 };

    const points = [_]Point{
        .{ .column = 0, .row = 0 },
        .{ .column = 17.75, .row = 401 },
        .{ .column = -3, .row = 2.5 },
    };

    const corner = window.image_of(.{ .column = 0, .row = 0 });

    try testing.expectEqual(window.column, corner.column);
    try testing.expectEqual(window.row, corner.row);

    for (points) |point| {
        const returned = window.target_of(window.image_of(point));

        try testing.expectApproxEqAbs(point.column, returned.column, 1e-4);
        try testing.expectApproxEqAbs(point.row, returned.row, 1e-4);
    }
}

test "a sprite from a PNG keeps its premultiplied colours and its opacity" {
    const encoded = @embedFile("png/fixtures/rgba8.png");
    const reference = @embedFile("png/fixtures/rgba8.rgb");
    const header = try png.header(encoded);
    const pixels = header.width * header.height;
    const buffers = try testing.allocator.alloc(u8, pixels * 4 + header.scratch_size);
    defer testing.allocator.free(buffers);

    const storage = try testing.allocator.alloc(u8, sprite_bytes_max);
    defer testing.allocator.free(storage);

    var file: [encoded.len]u8 = undefined;

    const reserve: Reserve = .{
        .file = &file,
        .pixels = buffers[0 .. pixels * 4],
        .scratch = buffers[pixels * 4 ..],
    };

    const sprite = try sprite_decode(&reserve, encoded, storage);
    var translucent: u32 = 0;

    try testing.expectEqual(header.width, sprite.width);
    try testing.expectEqual(header.height, sprite.height);
    try testing.expectEqualSlices(u8, reference, sprite.colors);

    for (sprite.alpha, 0..) |level, index| {
        for (sprite.colors[index * 3 ..][0..3]) |channel| try testing.expect(channel <= level);

        if (level < 255) translucent += 1;
    }

    try testing.expect(translucent > 0);
    try testing.expectError(error.ImageUnsupported, sprite_decode(&reserve, "GIF89a", storage));
}

test "a sprite over the side limit shrinks to the mean of each block and keeps its aspect" {
    const width: u32 = 2 * sprite_side_max;
    const height: u32 = 6;
    const colors = try testing.allocator.alloc(u8, width * height * 3);
    defer testing.allocator.free(colors);

    const alpha = try testing.allocator.alloc(u8, width * height);
    defer testing.allocator.free(alpha);

    const storage = try testing.allocator.alloc(u8, sprite_bytes_max);
    defer testing.allocator.free(storage);

    var prng = std.Random.DefaultPrng.init(0x73707269);

    prng.random().bytes(colors);
    prng.random().bytes(alpha);

    const source: Sprite = .{ .alpha = alpha, .colors = colors, .height = height, .width = width };
    const fitted = sprite_fit(&source, storage);

    try testing.expectEqual(sprite_side_max, fitted.width);
    try testing.expectEqual(height / 2, fitted.height);

    for (0..fitted.height) |row| {
        for (0..fitted.width) |column| {
            var sums: [4]u32 = @splat(0);

            for ([_][2]u32{ .{ 0, 0 }, .{ 0, 1 }, .{ 1, 0 }, .{ 1, 1 } }) |offset| {
                const index = (row * 2 + offset[0]) * width + column * 2 + offset[1];

                for (sums[0..3], colors[index * 3 ..][0..3]) |*sum, level| sum.* += level;

                sums[3] += alpha[index];
            }

            const index = row * fitted.width + column;
            const actual = fitted.colors[index * 3 ..][0..3].* ++ [1]u8{fitted.alpha[index]};

            for (sums, actual) |sum, level| {
                const mean: f32 = @as(f32, @floatFromInt(sum)) / 4;

                try testing.expectApproxEqAbs(mean, @as(f32, @floatFromInt(level)), 0.51);
            }
        }
    }
}

test "a sprite of one colour shrunk by an uneven ratio keeps that colour everywhere" {
    const width: u32 = 1500;
    const height: u32 = 11;
    const colors = try testing.allocator.alloc(u8, width * height * 3);
    defer testing.allocator.free(colors);

    const alpha = try testing.allocator.alloc(u8, width * height);
    defer testing.allocator.free(alpha);

    const storage = try testing.allocator.alloc(u8, sprite_bytes_max);
    defer testing.allocator.free(storage);

    for (0..width * height) |pixel| colors[pixel * 3 ..][0..3].* = .{ 30, 90, 150 };

    @memset(alpha, 180);

    const source: Sprite = .{ .alpha = alpha, .colors = colors, .height = height, .width = width };
    const fitted = sprite_fit(&source, storage);

    try testing.expectEqual(sprite_side_max, fitted.width);
    try testing.expectEqual(@as(u32, 8), fitted.height);
    try testing.expect(std.mem.allEqual(u8, fitted.alpha, 180));

    for (0..fitted.width * fitted.height) |pixel| {
        try testing.expectEqualSlices(u8, &.{ 30, 90, 150 }, fitted.colors[pixel * 3 ..][0..3]);
    }
}
