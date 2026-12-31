const std = @import("std");

const Frame = @import("frame.zig");
const idct = @import("idct.zig");

const assert = std.debug.assert;

const Sampling = Frame.Sampling;

pub const Planes = [Frame.component_count_max][plane_bytes]u8;

pub const Geometry = struct {
    height: u32,
    mcu_height: u32,
    mcu_width: u32,
    stride: u32,
    width: u32,
};

pub const Origin = struct {
    column: u32,
    row: u32,
};

pub const Target = struct {
    geometry: *const Geometry,
    output: []u8,
};

pub const pair_bytes: u32 = 4;
pub const plane_stride: u32 = Frame.factor_max * idct.block_size;
const chroma_neutral: u8 = 128;
const plane_bytes: u32 = plane_stride * plane_stride;

comptime {
    assert(plane_stride == 16);
    assert(pair_bytes == 4);
}

pub fn stride_of(width: u32) u32 {
    assert(width >= 1);
    assert(width <= Frame.width_max);

    return @divFloor(width + 1, 2) * pair_bytes;
}

pub fn luma_limited(comptime lanes: u32, levels: @Vector(lanes, u8)) @Vector(lanes, u8) {
    comptime assert(lanes >= 1);
    comptime assert(@TypeOf(levels) == @Vector(lanes, u8));

    const Wide = @Vector(lanes, u16);
    const scaled = @as(Wide, levels) * @as(Wide, @splat(219)) + @as(Wide, @splat(128));
    const quotient = (scaled + @as(Wide, @splat(1)) + (scaled >> @splat(8))) >> @splat(8);

    return @intCast(quotient + @as(Wide, @splat(16)));
}

pub fn chroma_limited(comptime lanes: u32, levels: @Vector(lanes, u8)) @Vector(lanes, u8) {
    comptime assert(lanes >= 1);
    comptime assert(@TypeOf(levels) == @Vector(lanes, u8));

    const Wide = @Vector(lanes, u16);
    const scaled = @as(Wide, levels) * @as(Wide, @splat(224)) + @as(Wide, @splat(4095));
    const quotient = (scaled + @as(Wide, @splat(1)) + (scaled >> @splat(8))) >> @splat(8);

    return @intCast(quotient);
}

pub fn store(
    comptime sampling: Sampling,
    planes: *const Planes,
    target: *const Target,
    origin: Origin,
) void {
    assert(origin.column < target.geometry.width);
    assert(origin.row < target.geometry.height);
    assert(target.output.len == target.geometry.stride * target.geometry.height);

    const geometry = target.geometry;

    const region: Region = .{
        .columns = @min(geometry.mcu_width, geometry.width - origin.column),
        .origin = origin,
        .rows = @min(geometry.mcu_height, geometry.height - origin.row),
    };

    if (region.columns < geometry.mcu_width) return store_partial(sampling, planes, target, region);
    if (region.rows < geometry.mcu_height) return store_partial(sampling, planes, target, region);

    if (geometry.mcu_width == plane_stride) {
        store_full(@divExact(plane_stride, 2), sampling, planes, target, region);
    } else {
        store_full(@divExact(idct.block_size, 2), sampling, planes, target, region);
    }
}

const Region = struct {
    columns: u32,
    origin: Origin,
    rows: u32,
};

fn store_full(
    comptime pairs: u32,
    comptime sampling: Sampling,
    planes: *const Planes,
    target: *const Target,
    region: Region,
) void {
    assert(region.columns == 2 * pairs);
    assert(region.rows <= plane_stride);
    assert(target.output.len >= (region.origin.row + region.rows) * target.geometry.stride);

    const stride = target.geometry.stride;
    const column_bytes = @divExact(region.origin.column, 2) * pair_bytes;

    for (0..region.rows) |row| {
        const chroma_start = @divFloor(row, sampling.vertical_ratio()) * plane_stride;
        const start = (region.origin.row + row) * stride + column_bytes;

        const source: Source = .{
            .blue = planes[1][chroma_start..],
            .luma = planes[0][row * plane_stride ..],
            .red = planes[2][chroma_start..],
        };

        target.output[start..][0 .. pairs * pair_bytes].* = row_pack(pairs, sampling, &source);
    }
}

const Source = struct {
    blue: []const u8,
    luma: []const u8,
    red: []const u8,
};

fn row_pack(
    comptime pairs: u32,
    comptime sampling: Sampling,
    source: *const Source,
) [pairs * pair_bytes]u8 {
    comptime assert(pairs >= 1);
    assert(source.luma.len >= 2 * pairs);
    assert(source.blue.len >= pairs);

    const luma: @Vector(2 * pairs, u8) = source.luma[0 .. 2 * pairs].*;
    const blue = chroma_limited(pairs, chroma_gather(pairs, sampling, source.blue));
    const red = chroma_limited(pairs, chroma_gather(pairs, sampling, source.red));
    const chroma = @shuffle(u8, blue, red, interleave_mask(pairs));

    return @shuffle(u8, luma_limited(2 * pairs, luma), chroma, interleave_mask(2 * pairs));
}

fn chroma_gather(
    comptime pairs: u32,
    comptime sampling: Sampling,
    samples: []const u8,
) @Vector(pairs, u8) {
    comptime assert(pairs >= 1);
    assert(samples.len >= pairs);

    if (sampling == .gray) return @splat(chroma_neutral);
    if (sampling.horizontal_ratio() == 2) return samples[0..pairs].*;

    const Wide = @Vector(pairs, u16);
    const wide: @Vector(2 * pairs, u8) = samples[0 .. 2 * pairs].*;
    const even: Wide = @shuffle(u8, wide, undefined, stride_mask(.{ .count = pairs, .start = 0 }));
    const odd: Wide = @shuffle(u8, wide, undefined, stride_mask(.{ .count = pairs, .start = 1 }));

    return @intCast((even + odd + @as(Wide, @splat(1))) >> @splat(1));
}

fn store_partial(
    comptime sampling: Sampling,
    planes: *const Planes,
    target: *const Target,
    region: Region,
) void {
    assert(region.columns >= 1);
    assert(region.rows >= 1);
    assert(target.output.len >= (region.origin.row + region.rows) * target.geometry.stride);

    const stride = target.geometry.stride;
    const pairs = @divFloor(region.columns + 1, 2);
    const column_bytes = @divExact(region.origin.column, 2) * pair_bytes;

    for (0..region.rows) |row| {
        const chroma_start = @divFloor(row, sampling.vertical_ratio()) * plane_stride;
        const start = (region.origin.row + row) * stride + column_bytes;

        for (0..pairs) |pair| {
            const columns: Columns = .{
                .first = @intCast(2 * pair),
                .pair = @intCast(pair),
                .second = @intCast(@min(2 * pair + 1, region.columns - 1)),
            };

            const samples: Samples = .{
                .blue = chroma_sample(sampling, planes[1][chroma_start..], columns),
                .luma = planes[0][row * plane_stride ..],
                .red = chroma_sample(sampling, planes[2][chroma_start..], columns),
            };

            const destination = target.output[start + pair * pair_bytes ..][0..pair_bytes];

            destination.* = pair_pack(&samples, columns);
        }
    }
}

const Columns = struct {
    first: u32,
    pair: u32,
    second: u32,
};

const Samples = struct {
    blue: u8,
    luma: []const u8,
    red: u8,
};

fn pair_pack(samples: *const Samples, columns: Columns) [pair_bytes]u8 {
    assert(columns.second < samples.luma.len);
    assert(columns.first <= columns.second);

    return .{
        luma_limited(1, @splat(samples.luma[columns.first]))[0],
        chroma_limited(1, @splat(samples.blue))[0],
        luma_limited(1, @splat(samples.luma[columns.second]))[0],
        chroma_limited(1, @splat(samples.red))[0],
    };
}

fn chroma_sample(comptime sampling: Sampling, samples: []const u8, columns: Columns) u8 {
    assert(columns.second >= columns.first);
    assert(columns.second < samples.len);

    if (sampling == .gray) return chroma_neutral;
    if (sampling.horizontal_ratio() == 2) return samples[columns.pair];

    const sum = @as(u16, samples[columns.first]) + samples[columns.second] + 1;
    const average: u8 = @intCast(sum >> 1);

    assert(average >= @min(samples[columns.first], samples[columns.second]));
    assert(average <= @max(samples[columns.first], samples[columns.second]));

    return average;
}

fn interleave_mask(comptime count: u32) @Vector(2 * count, i32) {
    comptime assert(count >= 1);
    comptime assert(count <= plane_stride);

    var mask: [2 * count]i32 = undefined;

    for (0..count) |index| {
        const lane: i32 = @intCast(index);

        mask[2 * index] = lane;
        mask[2 * index + 1] = ~lane;
    }

    return mask;
}

const StrideMask = struct {
    count: u32,
    start: u32,
};

fn stride_mask(comptime options: StrideMask) @Vector(options.count, i32) {
    comptime assert(options.count >= 1);
    comptime assert(options.start < 2);

    var mask: [options.count]i32 = undefined;

    for (0..options.count) |index| {
        mask[index] = @intCast(2 * index + options.start);
    }

    return mask;
}

const testing = std.testing;

test "range conversion matches BT.601 limited range rounding for every level" {
    for (0..256) |level| {
        const value: i32 = @intCast(level);
        const luma_expected = 16 + @divFloor(2 * 219 * value + 255, 510);
        const chroma_expected = 128 + @divFloor((value - 128) * 448 + 255, 510);

        try testing.expectEqual(luma_expected, luma_limited(1, @splat(@intCast(level)))[0]);
        try testing.expectEqual(chroma_expected, chroma_limited(1, @splat(@intCast(level)))[0]);
    }

    try testing.expectEqual(16, luma_limited(1, @splat(0))[0]);
    try testing.expectEqual(235, luma_limited(1, @splat(255))[0]);
    try testing.expectEqual(16, chroma_limited(1, @splat(0))[0]);
    try testing.expectEqual(240, chroma_limited(1, @splat(255))[0]);
}

test "store packs a full MCU exactly as the partial path does" {
    var prng = std.Random.DefaultPrng.init(0x7A7A);
    const random = prng.random();
    const samplings = [_]Sampling{ .gray, .yuv420, .yuv422, .yuv440, .yuv444 };

    inline for (samplings) |sampling| {
        inline for (.{ 8, 16 }) |mcu_width| {
            var planes: Planes = undefined;
            var full: [plane_stride * mcu_width * 2]u8 = undefined;
            var partial: [plane_stride * mcu_width * 2]u8 = undefined;

            const geometry: Geometry = .{
                .height = plane_stride,
                .mcu_height = plane_stride,
                .mcu_width = mcu_width,
                .stride = mcu_width * 2,
                .width = mcu_width,
            };

            const origin: Origin = .{ .column = 0, .row = 0 };

            const region: Region = .{
                .columns = mcu_width,
                .origin = origin,
                .rows = plane_stride,
            };

            const target_full: Target = .{ .geometry = &geometry, .output = &full };
            const target_partial: Target = .{ .geometry = &geometry, .output = &partial };

            random.bytes(std.mem.asBytes(&planes));

            store(sampling, &planes, &target_full, origin);
            store_partial(sampling, &planes, &target_partial, region);

            try testing.expectEqualSlices(u8, &partial, &full);
        }
    }
}

test "store duplicates the last column of an odd width" {
    var planes: Planes = @splat(@splat(0));
    var output: [pair_bytes]u8 = undefined;

    const geometry: Geometry = .{
        .height = 1,
        .mcu_height = 8,
        .mcu_width = 16,
        .stride = 4,
        .width = 1,
    };

    planes[0][0] = 255;
    planes[0][1] = 0;
    planes[1][0] = 255;
    planes[2][0] = 0;

    const target: Target = .{ .geometry = &geometry, .output = &output };

    store(.yuv420, &planes, &target, .{ .column = 0, .row = 0 });

    try testing.expectEqualSlices(u8, &.{ 235, 240, 235, 16 }, &output);
}
