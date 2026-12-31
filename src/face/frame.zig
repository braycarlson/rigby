const std = @import("std");

const engine = @import("../engine.zig");
const geometry = @import("geometry.zig");

const Point = geometry.Point;
const assert = std.debug.assert;

pub const Extent = struct {
    height: u32,
    width: u32,

    pub fn bytes(extent: Extent) u32 {
        assert(extent.width % 2 == 0);
        assert(extent.height > 0);

        return extent.height * extent.stride();
    }

    pub fn stride(extent: Extent) u32 {
        assert(extent.width % 2 == 0);
        assert(extent.width > 0);

        return extent.width * 2;
    }

    pub fn size(extent: Extent) Point {
        assert(extent.width > 0);
        assert(extent.height > 0);

        return .{ @floatFromInt(extent.width), @floatFromInt(extent.height) };
    }
};

pub const Color = struct {
    blue: f32,
    luma: f32,
    red: f32,
};

pub const Frame = struct {
    bytes: []const u8,
    extent: Extent,

    pub fn sample(frame: *const Frame, point: Point) Color {
        assert(frame.bytes.len == frame.extent.bytes());
        assert(std.math.isFinite(point[0]));

        const chroma = frame.chroma_at(point);

        return .{ .blue = chroma[0], .luma = frame.luma_at(point), .red = chroma[1] };
    }

    pub fn luma_at(frame: *const Frame, point: Point) f32 {
        assert(frame.bytes.len == frame.extent.bytes());
        assert(std.math.isFinite(point[1]));

        const rows = taps_of(.{ .count = frame.extent.height, .position = point[1] - 0.5 });
        const columns = taps_of(.{ .count = frame.extent.width, .position = point[0] - 0.5 });
        const pair = frame.rows_of(rows);

        const result = blend(.{
            .first = line_sample(&.{ .bytes = pair[0], .taps = columns, .offsets = .{ 0, 2 } }),
            .second = line_sample(&.{ .bytes = pair[1], .taps = columns, .offsets = .{ 0, 2 } }),
            .weight = rows.weight,
        });

        assert(result >= 0);

        return result;
    }

    pub fn chroma_at(frame: *const Frame, point: Point) [2]f32 {
        assert(frame.bytes.len == frame.extent.bytes());
        assert(std.math.isFinite(point[0]));

        const pairs = @divExact(frame.extent.width, 2);
        const rows = taps_of(.{ .count = frame.extent.height, .position = point[1] - 0.5 });
        const columns = taps_of(.{ .count = pairs, .position = point[0] * 0.5 - 0.5 });
        const pair = frame.rows_of(rows);
        var result: [2]f32 = undefined;

        for (&result, [2]u32{ 1, 3 }) |*value, offset| {
            const offsets = [2]u32{ offset, 4 };

            value.* = blend(.{
                .first = line_sample(&.{ .bytes = pair[0], .taps = columns, .offsets = offsets }),
                .second = line_sample(&.{ .bytes = pair[1], .taps = columns, .offsets = offsets }),
                .weight = rows.weight,
            });
        }

        assert(result[0] >= 0);

        return result;
    }

    fn rows_of(frame: *const Frame, rows: Taps) [2][]const u8 {
        assert(rows.second < frame.extent.height);
        assert(rows.first <= rows.second);

        const stride = frame.extent.stride();

        return .{
            frame.bytes[rows.first * stride ..][0..stride],
            frame.bytes[rows.second * stride ..][0..stride],
        };
    }

    pub fn color_at(frame: *const Frame, point: Point) [3]f32 {
        assert(frame.bytes.len == frame.extent.bytes());
        assert(std.math.isFinite(point[0]));

        if (!frame.contains(point)) return black;

        const color = frame.interior_sample(point) orelse frame.sample(point);

        return rgb_of(color);
    }

    fn interior_sample(frame: *const Frame, point: Point) ?Color {
        assert(frame.bytes.len == frame.extent.bytes());
        assert(std.math.isFinite(point[1]));

        const size = frame.extent.size();
        const luma_x: f32 = point[0] - 0.5;
        const luma_y: f32 = point[1] - 0.5;
        const chroma_x: f32 = point[0] * 0.5 - 0.5;

        if (luma_x < 0) return null;
        if (luma_y < 0) return null;
        if (chroma_x < 0) return null;
        if (luma_x >= size[0] - 1) return null;
        if (luma_y >= size[1] - 1) return null;
        if (chroma_x >= size[0] * 0.5 - 1) return null;

        const column: u32 = @intFromFloat(luma_x);
        const row: u32 = @intFromFloat(luma_y);
        const pair: u32 = @intFromFloat(chroma_x);
        const stride = frame.extent.stride();
        const rows = frame.bytes[row * stride ..][0 .. 2 * stride];
        const luma = rows[column * 2 ..][0..4];
        const luma_below = rows[stride + column * 2 ..][0..4];
        const chroma = rows[pair * 4 ..][0..8];
        const chroma_below = rows[stride + pair * 4 ..][0..8];
        const across: f32 = luma_x - @as(f32, @floatFromInt(column));
        const down: f32 = luma_y - @as(f32, @floatFromInt(row));
        const chroma_across: f32 = chroma_x - @as(f32, @floatFromInt(pair));
        const blue = [4]u8{ chroma[1], chroma[5], chroma_below[1], chroma_below[5] };
        const red = [4]u8{ chroma[3], chroma[7], chroma_below[3], chroma_below[7] };
        const chroma_weights: Point = .{ chroma_across, down };

        return .{
            .blue = quad(blue, chroma_weights),
            .luma = quad(.{ luma[0], luma[2], luma_below[0], luma_below[2] }, .{ across, down }),
            .red = quad(red, chroma_weights),
        };
    }

    pub fn contains(frame: *const Frame, point: Point) bool {
        assert(frame.extent.width > 0);
        assert(std.math.isFinite(point[0]));

        const size = frame.extent.size();

        if (point[0] < 0) return false;
        if (point[1] < 0) return false;
        if (point[0] >= size[0]) return false;

        return point[1] < size[1];
    }
};

pub const Taps = struct {
    first: u32,
    second: u32,
    weight: f32,
};

const Axis = struct {
    count: u32,
    position: f32,
};

const Line = struct {
    bytes: []const u8,
    offsets: [2]u32,
    taps: Taps,
};

const Blend = struct {
    first: f32,
    second: f32,
    weight: f32,
};

pub const Sampler = struct {
    origin: Point,
    step_column: Point,
    step_row: Point,

    pub fn at(sampler: *const Sampler, position: Point) Point {
        assert(std.math.isFinite(position[0]));
        assert(std.math.isFinite(sampler.origin[0]));

        const column = sampler.step_column * geometry.splat(position[0]);
        const row = sampler.step_row * geometry.splat(position[1]);

        return sampler.origin + column + row;
    }
};

pub const Planes = struct {
    data: []f32,
    gain: f32,
    offset: f32,
    side: u32,
};

fn quad(values: [4]u8, weights: Point) f32 {
    assert(values.len == 4);
    assert(weights[0] >= 0);
    assert(weights[1] < 1);

    const levels: @Vector(4, f32) = .{
        @floatFromInt(values[0]),
        @floatFromInt(values[1]),
        @floatFromInt(values[2]),
        @floatFromInt(values[3]),
    };

    const top = levels[0] + (levels[1] - levels[0]) * weights[0];
    const bottom = levels[2] + (levels[3] - levels[2]) * weights[0];
    const result = top + (bottom - top) * weights[1];

    assert(result >= 0);

    return result;
}

pub fn center_of(cell: [2]u32) Point {
    assert(cell[0] <= std.math.maxInt(u24));
    assert(cell[1] <= std.math.maxInt(u24));

    const column: f32 = @floatFromInt(cell[0]);
    const row: f32 = @floatFromInt(cell[1]);

    return .{ column + 0.5, row + 0.5 };
}

pub fn taps_of(axis: Axis) Taps {
    assert(axis.count > 0);
    assert(std.math.isFinite(axis.position));

    const last: f32 = @floatFromInt(axis.count - 1);
    const position = std.math.clamp(axis.position, 0, last);
    const floor = @floor(position);
    const first: u32 = @intFromFloat(floor);
    const second = @min(first + 1, axis.count - 1);
    const result: Taps = .{ .first = first, .second = second, .weight = position - floor };

    assert(result.weight >= 0);
    assert(result.weight < 1);

    return result;
}

fn line_sample(line: *const Line) f32 {
    assert(line.taps.second * line.offsets[1] + line.offsets[0] < line.bytes.len);
    assert(line.offsets[1] > 0);

    const step = line.offsets[1];
    const first: f32 = @floatFromInt(line.bytes[line.taps.first * step + line.offsets[0]]);
    const second: f32 = @floatFromInt(line.bytes[line.taps.second * step + line.offsets[0]]);

    return blend(.{ .first = first, .second = second, .weight = line.taps.weight });
}

fn blend(values: Blend) f32 {
    assert(values.weight >= 0);
    assert(values.weight <= 1);

    return values.first + (values.second - values.first) * values.weight;
}

pub fn planes_write(frame: *const Frame, sampler: *const Sampler, planes: *const Planes) void {
    assert(planes.data.len == 3 * planes.side * planes.side);
    assert(frame.bytes.len == frame.extent.bytes());

    const task: PlanesTask = .{ .frame = frame, .planes = planes.*, .sampler = sampler };

    planes_rows(&task, .{ .first = 0, .last = planes.side });
}

pub fn planes_write_parallel(
    frame: *const Frame,
    sampler: *const Sampler,
    planes: *const Planes,
    workers: *engine.Workers,
) void {
    assert(planes.data.len == 3 * planes.side * planes.side);
    assert(workers.parts >= 2);

    const task: PlanesTask = .{ .frame = frame, .planes = planes.*, .sampler = sampler };

    workers.run(&.{ .rows = .{ .context = &task, .run = planes_write_parallel_part } });
}

const PlanesTask = struct {
    frame: *const Frame,
    planes: Planes,
    sampler: *const Sampler,
};

fn planes_write_parallel_part(context: *const anyopaque, scratch: engine.cpu.Scratch) void {
    assert(scratch.part.index < scratch.part.count);
    assert(scratch.part.count <= engine.Workers.parts_max);

    const task: *const PlanesTask = @ptrCast(@alignCast(context));

    planes_rows(task, engine.Host.block_of(task.planes.side, scratch.part));
}

fn planes_rows(task: *const PlanesTask, band: engine.Host.Block) void {
    assert(band.last <= task.planes.side);
    assert(std.math.isFinite(task.sampler.origin[0]));

    const frame = task.frame;
    const planes = task.planes;
    const sampler = task.sampler;
    const area = planes.side * planes.side;
    const red = planes.data[0..area];
    const green = planes.data[area..][0..area];
    const blue = planes.data[2 * area ..][0..area];

    for (band.first..band.last) |row| {
        const start = sampler.at(.{ 0.5, @as(f32, @floatFromInt(row)) + 0.5 });
        const line = row * planes.side;

        for (0..planes.side) |column| {
            const step = sampler.step_column * geometry.splat(@floatFromInt(column));
            const color = frame.color_at(start + step);

            red[line + column] = color[0] * planes.gain + planes.offset;
            green[line + column] = color[1] * planes.gain + planes.offset;
            blue[line + column] = color[2] * planes.gain + planes.offset;
        }
    }
}

pub const width_max: u32 = 4096;

const black = [3]f32{ 0, 0, 0 };

comptime {
    assert(width_max % 2 == 0);
    assert(black.len == 3);
}

fn rgb_of(color: Color) [3]f32 {
    assert(color.luma >= 0);
    assert(color.luma <= 255);

    const luma: f32 = (color.luma - 16) * 1.1643835;
    const blue: f32 = color.blue - 128;
    const red: f32 = color.red - 128;

    const result = [3]f32{
        std.math.clamp((luma + 1.5960268 * red) / 255.0, 0, 1),
        std.math.clamp((luma - 0.3917623 * blue - 0.8129676 * red) / 255.0, 0, 1),
        std.math.clamp((luma + 2.0172321 * blue) / 255.0, 0, 1),
    };

    assert(result[1] >= 0);

    return result;
}

const testing = std.testing;

fn ramp_frame(storage: []u8, extent: Extent) Frame {
    assert(storage.len == extent.bytes());
    assert(extent.width <= 64);

    for (0..extent.height) |row| {
        for (0..@divExact(extent.width, 2)) |pair| {
            const cell = storage[row * extent.stride() + pair * 4 ..][0..4];
            const base: u8 = @intCast(16 + row * 10 + pair * 8);

            cell.* = .{ base, @intCast(100 + pair), base + 4, @intCast(150 + row) };
        }
    }

    return .{ .bytes = storage, .extent = extent };
}

test "bilinear sampling returns pixels at their centers and averages between them" {
    const extent: Extent = .{ .height = 3, .width = 8 };
    var storage: [48]u8 = undefined;
    const frame = ramp_frame(&storage, extent);
    const center = frame.sample(.{ 2.5, 1.5 });

    try testing.expectEqual(@as(f32, 16 + 10 + 8), center.luma);
    try testing.expectEqual(@as(f32, 100.75), center.blue);
    try testing.expectEqual(@as(f32, 151), center.red);

    const between = frame.sample(.{ 3, 1.5 });

    try testing.expectEqual(@as(f32, (16 + 10 + 8 + 4 + 16 + 10 + 8) / 2.0), between.luma);
    try testing.expectEqual(@as(f32, 101), between.blue);

    const vertical = frame.sample(.{ 0.5, 1 });

    try testing.expectEqual(@as(f32, (16 + 16 + 10) / 2.0), vertical.luma);
    try testing.expectEqual(@as(f32, 150.5), vertical.red);
}

test "sampling past the edges repeats the border pixels" {
    const extent: Extent = .{ .height = 3, .width = 8 };
    var storage: [48]u8 = undefined;
    const frame = ramp_frame(&storage, extent);

    try testing.expectEqual(@as(f32, 16), frame.sample(.{ -4, -4 }).luma);
    try testing.expectEqual(@as(f32, 16 + 20 + 24 + 4), frame.sample(.{ 20, 20 }).luma);
    try testing.expect(!frame.contains(.{ 8, 1 }));
    try testing.expect(frame.contains(.{ 7.9, 2.9 }));
}

test "the planes writer converts gray and fills outside the frame with black" {
    const extent: Extent = .{ .height = 2, .width = 2 };
    var storage = [_]u8{ 126, 128, 126, 128, 126, 128, 126, 128 };
    var data: [3 * 4 * 4]f32 = undefined;
    const frame: Frame = .{ .bytes = &storage, .extent = extent };

    const sampler: Sampler = .{
        .origin = .{ -1, -1 },
        .step_column = .{ 1, 0 },
        .step_row = .{ 0, 1 },
    };

    planes_write(&frame, &sampler, &.{ .data = &data, .gain = 2, .offset = -1, .side = 4 });

    const scaled: f32 = 110 * 1.1643835;
    const gray: f32 = scaled / 255 * 2 - 1;

    try testing.expectEqual(@as(f32, -1), data[0]);
    try testing.expectApproxEqAbs(gray, data[5], 1e-6);
    try testing.expectApproxEqAbs(gray, data[16 + 6], 1e-6);
    try testing.expectApproxEqAbs(gray, data[32 + 10], 1e-6);
    try testing.expectEqual(@as(f32, -1), data[32 + 15]);
}
