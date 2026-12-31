const std = @import("std");

const engine = @import("../engine.zig");
const frame = @import("frame.zig");
const geometry = @import("geometry.zig");
const landmarks = @import("landmarks.zig");
const Masks = @import("masks.zig");

const Allocator = std.mem.Allocator;
const Landmarks = landmarks.Landmarks;
const Point = geometry.Point;
const Ramp = geometry.Ramp;
const assert = std.debug.assert;

const SkinSmoothing = @This();

accumulator: []f32,
blue: []f32,
columns: []frame.Taps,
guide: []f32,
luma: []u8,
mean: []f32,
red: []f32,
scratch: []f32,
square: []f32,
weight: []f32,

pub const Request = struct {
    extent: frame.Extent,
    marks: *const Landmarks,
    masks: *const Masks,
    skin: ?*const SkinMap = null,
    strength: f32,
    target: []u8,
    workers: *engine.Workers,

    fn skin_at(request: *const Request, place: [2]u32, weight: f32) f32 {
        assert(weight >= 0);
        assert(place[0] < request.extent.width);

        const map = request.skin orelse return weight;

        if (weight <= 0) return weight;

        const result = weight * map.at(place);

        assert(result <= weight);

        return result;
    }
};

pub const SkinMap = struct {
    columns: u32,
    offset: Point,
    rows: u32,
    scale: Point,
    values: []const f32,

    pub fn at(map: *const SkinMap, place: [2]u32) f32 {
        assert(map.values.len == map.columns * map.rows);
        assert(map.columns >= 1);
        assert(place[0] < frame.width_max);
        assert(place[1] < frame.width_max);

        const center: Point = .{
            @as(f32, @floatFromInt(place[0])) + 0.5,
            @as(f32, @floatFromInt(place[1])) + 0.5,
        };

        const mapped = center * map.scale + map.offset - geometry.splat(0.5);
        const limit: Point = .{ @floatFromInt(map.columns), @floatFromInt(map.rows) };

        if (mapped[0] < -0.5) return 1;
        if (mapped[1] < -0.5) return 1;
        if (mapped[0] > limit[0] - 0.5) return 1;
        if (mapped[1] > limit[1] - 0.5) return 1;

        const columns = frame.taps_of(.{ .count = map.columns, .position = mapped[0] });
        const rows = frame.taps_of(.{ .count = map.rows, .position = mapped[1] });
        const top = map.values[rows.first * map.columns ..][0..map.columns];
        const bottom = map.values[rows.second * map.columns ..][0..map.columns];
        const left = columns.first;
        const right = columns.second;
        const upper = lerp(.{ .from = top[left], .to = top[right] }, columns.weight);
        const lower = lerp(.{ .from = bottom[left], .to = bottom[right] }, columns.weight);
        const result = std.math.clamp(lerp(.{ .from = upper, .to = lower }, rows.weight), 0, 1);

        assert(result >= 0);
        assert(result <= 1);

        return result;
    }
};

pub const Grid = struct {
    columns: u32,
    rows: u32,

    fn size(grid: Grid) u32 {
        assert(grid.columns > 0);
        assert(grid.rows > 0);

        return grid.columns * grid.rows;
    }
};

const Endpoints = struct {
    from: f32,
    to: f32,
};

const Region = struct {
    factor: u32,
    grid: Grid,
    low: [2]u32,
    radius: u32,
    radius_chroma: u32,
};

const Quotient = struct {
    denominator: u32,
    numerator: u32,
};

const Grids = struct {
    blue: []f32,
    guide: []f32,
    mean: []f32,
    red: []f32,
    scratch: []f32,
    square: []f32,
    weight: []f32,
};

const Copy = struct {
    bytes: []const u8,
    columns: u32,
    low: [2]u32,
    rows: u32,

    fn at(copy: *const Copy, place: Place) f32 {
        assert(copy.columns > 0);
        assert(place.column <= copy.low[0] + copy.columns);

        const column = std.math.clamp(place.column, copy.low[0], copy.low[0] + copy.columns - 1);
        const row = std.math.clamp(place.row, copy.low[1], copy.low[1] + copy.rows - 1);
        const index = (row - copy.low[1]) * copy.columns + (column - copy.low[0]);
        const result: f32 = @floatFromInt(copy.bytes[index]);

        assert(result <= 255);

        return result;
    }

    fn detail(copy: *const Copy, place: Place) f32 {
        assert(place.column >= copy.low[0]);
        assert(place.row >= copy.low[1]);

        const left = place.column -| 1;
        const right = place.column + 1;
        const up = place.row -| 1;
        const down = place.row + 1;

        const corners = copy.at(.{ .column = left, .row = up }) +
            copy.at(.{ .column = right, .row = up }) +
            copy.at(.{ .column = left, .row = down }) +
            copy.at(.{ .column = right, .row = down });

        const sides = copy.at(.{ .column = place.column, .row = up }) +
            copy.at(.{ .column = place.column, .row = down }) +
            copy.at(.{ .column = left, .row = place.row }) +
            copy.at(.{ .column = right, .row = place.row });

        const center = copy.at(place);
        const result = center - (corners + 2 * sides + 4 * center) / 16.0;

        assert(@abs(result) <= 255);

        return result;
    }
};

const Cell = struct {
    high: [2]u32,
    low: [2]u32,
};

const Coefficients = struct {
    blue: []const f32,
    columns: []const frame.Taps,
    copy: Copy,
    offsets: []const f32,
    red: []const f32,
    region: Region,
    slopes: []const f32,
};

const Smoothing = struct {
    coefficients: Coefficients,
    request: Request,
};

const Place = struct {
    column: u32,
    row: u32,
};

const Pixel = struct {
    amount: f32,
    line: []u8,
    lookup: *const Lookup,
    place: Place,
};

const Lookup = struct {
    columns: frame.Taps,
    grid: Grid,
    rows: frame.Taps,
};

pub const Box = struct {
    accumulator: []f32,
    grid: Grid,
    radius: u32,
    scratch: []f32,
    source: []const f32,
    target: []f32,

    const Buffers = struct {
        source: []const f32,
        target: []f32,
    };

    fn with(filter: *const Box, buffers: *const Buffers) Box {
        assert(buffers.source.len == filter.grid.size());
        assert(buffers.target.len == filter.grid.size());

        var result = filter.*;

        result.source = buffers.source;
        result.target = buffers.target;

        return result;
    }

    fn with_radius(filter: *const Box, radius: u32) Box {
        assert(radius > 0);
        assert(filter.radius > 0);

        var result = filter.*;

        result.radius = radius;

        return result;
    }
};

const Ring = struct {
    columns: [2]u32,
    rows: [3][]f32,
    source: []const u8,
    stride: u32,

    fn load(ring: *Ring, row: u32) void {
        assert(row * ring.stride < ring.source.len);
        assert(ring.columns[1] > ring.columns[0]);

        const line = ring.source[row * ring.stride ..][0..ring.stride];
        const target = ring.rows[row % 3];

        for (target, ring.columns[0]..) |*value, column| {
            value.* = @floatFromInt(line[column * 2]);
        }
    }
};

const Sharpening = struct {
    amount: f32,
    masks: *const Masks,
    polygon: geometry.Polygon,
    ramp: Ramp,

    fn skin_of(sharpening: *const Sharpening, row: *const Masks.Row, column: u32) f32 {
        assert(sharpening.masks.high[0] >= sharpening.masks.low[0]);
        assert(column < frame.width_max);

        const masks = sharpening.masks;

        if (column < masks.low[0]) return 0;
        if (column > masks.high[0]) return 0;

        return row.at(masks.column_at(column)).skin;
    }
};

const Output = struct {
    line: []u8,
    row: u32,
};

pub const chroma_amount: f32 = 0.6;
pub const coring_threshold: f32 = 2;
pub const eye_margin: f32 = 0.08;
pub const radius_scale: f32 = 0.015;
pub const region_side_max: u32 = 384;
pub const sharpen_amount: f32 = 0.6;
pub const texture_keep: f32 = 0.5;
pub const variance_edge: f32 = 100;
const buffer_size: u32 = region_side_max * region_side_max;
const chroma_middle: f32 = 128;
const luma_middle: f32 = 128;
const weight_floor: f32 = 1e-3;

comptime {
    assert(region_side_max >= 64);
    assert(variance_edge > 0);
    assert(texture_keep <= 1);
    assert(chroma_amount <= 1);
}

pub fn init(smoothing: *SkinSmoothing, allocator: Allocator, extent_max: frame.Extent) !void {
    assert(extent_max.width <= frame.width_max);
    assert(extent_max.height > 0);

    smoothing.guide = try allocator.alloc(f32, buffer_size);
    errdefer allocator.free(smoothing.guide);

    smoothing.mean = try allocator.alloc(f32, buffer_size);
    errdefer allocator.free(smoothing.mean);

    smoothing.square = try allocator.alloc(f32, buffer_size);
    errdefer allocator.free(smoothing.square);

    smoothing.scratch = try allocator.alloc(f32, buffer_size);
    errdefer allocator.free(smoothing.scratch);

    smoothing.blue = try allocator.alloc(f32, buffer_size);
    errdefer allocator.free(smoothing.blue);

    smoothing.red = try allocator.alloc(f32, buffer_size);
    errdefer allocator.free(smoothing.red);

    smoothing.weight = try allocator.alloc(f32, buffer_size);
    errdefer allocator.free(smoothing.weight);

    smoothing.luma = try allocator.alloc(u8, extent_max.width * extent_max.height);
    errdefer allocator.free(smoothing.luma);

    smoothing.accumulator = try allocator.alloc(f32, region_side_max);
    errdefer allocator.free(smoothing.accumulator);

    smoothing.columns = try allocator.alloc(frame.Taps, frame.width_max);
}

pub fn deinit(smoothing: *SkinSmoothing, allocator: Allocator) void {
    assert(smoothing.guide.len == buffer_size);
    assert(smoothing.scratch.len == buffer_size);

    allocator.free(smoothing.columns);
    allocator.free(smoothing.accumulator);
    allocator.free(smoothing.luma);
    allocator.free(smoothing.weight);
    allocator.free(smoothing.red);
    allocator.free(smoothing.blue);
    allocator.free(smoothing.scratch);
    allocator.free(smoothing.square);
    allocator.free(smoothing.mean);
    allocator.free(smoothing.guide);
}

pub fn apply(smoothing: *SkinSmoothing, request: *const Request) void {
    assert(request.target.len == request.extent.bytes());
    assert(request.strength >= 0);
    assert(request.strength <= 1);

    if (request.strength == 0) return;

    smoothing.smooth(request);

    for (landmarks.eyes) |eye| {
        smoothing.sharpen(request, eye);
    }
}

fn lerp(endpoints: Endpoints, weight: f32) f32 {
    assert(weight >= 0);
    assert(weight <= 1);
    assert(!std.math.isNan(endpoints.from));
    assert(!std.math.isNan(endpoints.to));

    return endpoints.from + weight * (endpoints.to - endpoints.from);
}

fn region_of(masks: *const Masks) Region {
    assert(masks.high[0] >= masks.low[0]);
    assert(masks.high[1] >= masks.low[1]);

    const width = masks.high[0] - masks.low[0] + 1;
    const height = masks.high[1] - masks.low[1] + 1;
    const extent_max = @max(width, height);
    const factor = @max(1, ceiling(.{ .denominator = region_side_max, .numerator = extent_max }));
    const reach: f32 = @max(2, @round(radius_scale * masks.face_size));
    const scaled: f32 = @round(reach / @as(f32, @floatFromInt(factor)));
    const radius: u32 = @intFromFloat(@max(1, scaled));

    const result: Region = .{
        .factor = factor,
        .grid = .{
            .columns = ceiling(.{ .denominator = factor, .numerator = width }),
            .rows = ceiling(.{ .denominator = factor, .numerator = height }),
        },
        .low = masks.low,
        .radius = radius,
        .radius_chroma = 3 * radius,
    };

    assert(result.grid.columns <= region_side_max);
    assert(result.grid.rows <= region_side_max);

    return result;
}

fn ceiling(quotient: Quotient) u32 {
    assert(quotient.denominator > 0);
    assert(quotient.numerator <= std.math.maxInt(u32) - quotient.denominator);

    const result = @divFloor(quotient.numerator + quotient.denominator - 1, quotient.denominator);

    assert(result * quotient.denominator >= quotient.numerator);

    return result;
}

fn grids_of(smoothing: *const SkinSmoothing, region: *const Region) Grids {
    assert(region.grid.size() <= buffer_size);
    assert(smoothing.guide.len == buffer_size);

    const size = region.grid.size();

    return .{
        .blue = smoothing.blue[0..size],
        .guide = smoothing.guide[0..size],
        .mean = smoothing.mean[0..size],
        .red = smoothing.red[0..size],
        .scratch = smoothing.scratch[0..size],
        .square = smoothing.square[0..size],
        .weight = smoothing.weight[0..size],
    };
}

fn smooth(smoothing: *SkinSmoothing, request: *const Request) void {
    assert(request.masks.columns >= 2);
    assert(smoothing.guide.len == buffer_size);

    const region = region_of(request.masks);
    const grids = grids_of(smoothing, &region);
    const copy = smoothing.luma_copy(request);

    grids_fill(&grids, request, &region);

    const filter: Box = .{
        .accumulator = smoothing.accumulator,
        .grid = region.grid,
        .radius = region.radius_chroma,
        .scratch = grids.scratch,
        .source = grids.weight,
        .target = grids.weight,
    };

    chroma_even(&grids, &filter);
    luma_coefficients(&grids, &filter.with_radius(region.radius));

    const factor: f32 = @floatFromInt(region.factor);
    const width = request.masks.high[0] - region.low[0] + 1;

    for (smoothing.columns[0..width], 0..) |*taps, column| {
        const offset: f32 = @as(f32, @floatFromInt(column)) + 0.5;
        const position = offset / factor - 0.5;

        taps.* = frame.taps_of(.{ .count = region.grid.columns, .position = position });
    }

    const task: Smoothing = .{
        .coefficients = .{
            .blue = grids.blue,
            .columns = smoothing.columns[0..width],
            .copy = copy,
            .offsets = grids.square,
            .red = grids.red,
            .region = region,
            .slopes = grids.mean,
        },
        .request = request.*,
    };

    request.workers.run(&.{ .rows = .{ .context = &task, .run = smooth_part } });
}

fn luma_copy(smoothing: *SkinSmoothing, request: *const Request) Copy {
    assert(request.target.len == request.extent.bytes());
    assert(request.masks.high[0] < request.extent.width);

    const masks = request.masks;
    const columns = masks.high[0] - masks.low[0] + 1;
    const rows = masks.high[1] - masks.low[1] + 1;
    const stride = request.extent.stride();

    assert(columns * rows <= smoothing.luma.len);

    for (0..rows) |row| {
        const line = request.target[(masks.low[1] + row) * stride ..][0..stride];
        const target = smoothing.luma[row * columns ..][0..columns];

        for (target, masks.low[0]..) |*value, column| value.* = line[column * 2];
    }

    return .{
        .bytes = smoothing.luma[0 .. columns * rows],
        .columns = columns,
        .low = masks.low,
        .rows = rows,
    };
}

fn grids_fill(grids: *const Grids, request: *const Request, region: *const Region) void {
    assert(grids.guide.len == region.grid.size());
    assert(request.target.len == request.extent.bytes());
    assert(region.factor >= 1);

    const masks = request.masks;
    var row_weights: Masks.Row = undefined;

    for (0..region.grid.rows) |row| {
        const row_first = region.low[1] + @as(u32, @intCast(row)) * region.factor;
        const row_last = @min(row_first + region.factor - 1, masks.high[1]);

        masks.row_of(@divFloor(row_first + row_last, 2), &row_weights);

        for (0..region.grid.columns) |column| {
            const column_first = region.low[0] + @as(u32, @intCast(column)) * region.factor;
            const column_last = @min(column_first + region.factor - 1, masks.high[0]);

            const cell: Cell = .{
                .high = .{ column_last, row_last },
                .low = .{ column_first, row_first },
            };

            const sums = cell_sums(request, &cell);
            const index = row * region.grid.columns + column;
            const center = masks.column_at(@divFloor(column_first + column_last, 2));

            const cell_center = [2]u32{
                @divFloor(column_first + column_last, 2),
                @divFloor(row_first + row_last, 2),
            };

            grids.guide[index] = sums.luma - luma_middle;
            grids.blue[index] = sums.blue - chroma_middle;
            grids.red[index] = sums.red - chroma_middle;
            grids.weight[index] = request.skin_at(cell_center, row_weights.at(center).skin);
        }
    }
}

fn cell_sums(request: *const Request, cell: *const Cell) frame.Color {
    assert(request.target.len == request.extent.bytes());
    assert(cell.high[0] >= cell.low[0]);
    assert(cell.high[1] >= cell.low[1]);

    const stride = request.extent.stride();
    var luma: f32 = 0;
    var blue: f32 = 0;
    var red: f32 = 0;

    for (cell.low[1]..cell.high[1] + 1) |source_row| {
        const line = request.target[source_row * stride ..][0..stride];

        for (cell.low[0]..cell.high[0] + 1) |source_column| {
            const pair = (source_column & ~@as(usize, 1)) * 2;

            luma += @floatFromInt(line[source_column * 2]);
            blue += @floatFromInt(line[pair + 1]);
            red += @floatFromInt(line[pair + 3]);
        }
    }

    const area = (cell.high[1] - cell.low[1] + 1) * (cell.high[0] - cell.low[0] + 1);
    const count: f32 = @floatFromInt(area);

    return .{ .blue = blue / count, .luma = luma / count, .red = red / count };
}

fn chroma_even(grids: *const Grids, filter: *const Box) void {
    assert(grids.blue.len == grids.weight.len);
    assert(filter.radius > 0);

    for (0..grids.weight.len) |index| {
        const skin = grids.weight[index];

        grids.mean[index] = grids.blue[index] * skin;
        grids.square[index] = grids.red[index] * skin;
    }

    box(&filter.with(&.{ .source = grids.mean, .target = grids.mean }));
    box(&filter.with(&.{ .source = grids.square, .target = grids.square }));
    box(&filter.with(&.{ .source = grids.weight, .target = grids.weight }));

    for (0..grids.weight.len) |index| {
        const skin = grids.weight[index];

        if (skin <= weight_floor) continue;

        const inverse = 1.0 / skin;

        grids.blue[index] = grids.mean[index] * inverse;
        grids.red[index] = grids.square[index] * inverse;
    }
}

fn luma_coefficients(grids: *const Grids, filter: *const Box) void {
    assert(grids.guide.len == grids.mean.len);
    assert(filter.radius > 0);

    for (grids.square, grids.guide) |*value, level| {
        value.* = level * level;
    }

    box(&filter.with(&.{ .source = grids.guide, .target = grids.mean }));
    box(&filter.with(&.{ .source = grids.square, .target = grids.square }));

    for (grids.mean, grids.square) |*slope, *offset| {
        const average: f32 = slope.*;
        const variance: f32 = @max(offset.* - average * average, 0);
        const weight: f32 = variance / (variance + variance_edge);

        slope.* = weight;
        offset.* = (1 - weight) * average;
    }

    box(&filter.with(&.{ .source = grids.mean, .target = grids.mean }));
    box(&filter.with(&.{ .source = grids.square, .target = grids.square }));
}

fn smooth_part(context: *const anyopaque, scratch: engine.cpu.Scratch) void {
    assert(scratch.part.index < scratch.part.count);
    assert(scratch.part.count <= engine.Workers.parts_max);

    const task: *const Smoothing = @ptrCast(@alignCast(context));
    const masks = task.request.masks;
    const band = engine.Host.block_of(masks.high[1] - masks.low[1] + 1, scratch.part);

    smooth_write(task, .{ .first = masks.low[1] + band.first, .last = masks.low[1] + band.last });
}

fn smooth_write(task: *const Smoothing, rows_band: engine.Host.Block) void {
    assert(task.request.target.len == task.request.extent.bytes());
    assert(rows_band.last <= task.request.masks.high[1] + 1);

    const request = task.request;
    const coefficients = &task.coefficients;

    assert(coefficients.slopes.len == coefficients.region.grid.size());
    assert(coefficients.offsets.len == coefficients.slopes.len);

    const masks = request.masks;
    const region = coefficients.region;
    const stride = request.extent.stride();
    const factor: f32 = @floatFromInt(region.factor);
    var row_weights: Masks.Row = undefined;

    for (rows_band.first..rows_band.last) |row| {
        masks.row_of(@intCast(row), &row_weights);

        const line = request.target[row * stride ..][0..stride];
        const offset_row: f32 = @as(f32, @floatFromInt(row - region.low[1])) + 0.5;
        const position_row = offset_row / factor - 0.5;
        const rows = frame.taps_of(.{ .count = region.grid.rows, .position = position_row });

        for (masks.low[0]..masks.high[0] + 1) |column| {
            const place = [2]u32{ @intCast(column), @intCast(row) };
            const landmark = row_weights.at(masks.column_at(@intCast(column))).skin;
            const skin = request.skin_at(place, landmark);

            if (skin <= 0) continue;

            const lookup: Lookup = .{
                .columns = coefficients.columns[column - region.low[0]],
                .grid = region.grid,
                .rows = rows,
            };

            pixel_write(coefficients, &.{
                .amount = request.strength * skin,
                .line = line,
                .lookup = &lookup,
                .place = .{ .column = @intCast(column), .row = @intCast(row) },
            });
        }
    }
}

fn pixel_write(coefficients: *const Coefficients, pixel: *const Pixel) void {
    assert(pixel.amount > 0);
    assert(pixel.amount <= 1);

    const column = pixel.place.column;
    const slope = bilinear(coefficients.slopes, pixel.lookup);
    const offset = bilinear(coefficients.offsets, pixel.lookup);
    const luma = coefficients.copy.at(pixel.place);
    const base = slope * (luma - luma_middle) + offset + luma_middle;
    const detail = cored(coefficients.copy.detail(pixel.place));
    const smoothed = base + texture_keep * (1 - slope) * detail;
    const value = luma + pixel.amount * (smoothed - luma);

    pixel.line[column * 2] = byte_of(value);

    if (column % 2 != 0) return;

    const pair = column * 2;
    const blue = bilinear(coefficients.blue, pixel.lookup) + chroma_middle;
    const red = bilinear(coefficients.red, pixel.lookup) + chroma_middle;
    const blue_old: f32 = @floatFromInt(pixel.line[pair + 1]);
    const red_old: f32 = @floatFromInt(pixel.line[pair + 3]);
    const chroma = pixel.amount * chroma_amount;

    pixel.line[pair + 1] = byte_of(blue_old + chroma * (blue - blue_old));
    pixel.line[pair + 3] = byte_of(red_old + chroma * (red - red_old));
}

fn cored(value: f32) f32 {
    assert(coring_threshold >= 0);
    assert(std.math.isFinite(value));

    const magnitude = @max(@abs(value) - coring_threshold, 0);
    const result = std.math.copysign(magnitude, value);

    assert(@abs(result) <= @abs(value));

    return result;
}

fn byte_of(value: f32) u8 {
    assert(std.math.isFinite(value));
    assert(@abs(value) < 1 << 16);

    return @intFromFloat(@round(std.math.clamp(value, 0, 255)));
}

fn bilinear(values: []const f32, lookup: *const Lookup) f32 {
    assert(values.len == lookup.grid.size());
    assert(lookup.rows.second < lookup.grid.rows);

    const columns = lookup.grid.columns;
    const near = lookup.columns.first;
    const far = lookup.columns.second;
    const upper = values[lookup.rows.first * columns ..][0..columns];
    const lower = values[lookup.rows.second * columns ..][0..columns];
    const top = upper[near] + (upper[far] - upper[near]) * lookup.columns.weight;
    const bottom = lower[near] + (lower[far] - lower[near]) * lookup.columns.weight;
    const result = top + (bottom - top) * lookup.rows.weight;

    assert(std.math.isFinite(result));

    return result;
}

pub fn box(filter: *const Box) void {
    assert(filter.source.len == filter.grid.size());
    assert(filter.target.len == filter.grid.size());
    assert(filter.scratch.len >= filter.grid.size());
    assert(filter.accumulator.len >= filter.grid.columns);
    assert(filter.radius > 0);

    const columns = filter.grid.columns;

    for (0..filter.grid.rows) |row| {
        const source = filter.source[row * columns ..][0..columns];
        const target = filter.scratch[row * columns ..][0..columns];

        box_line(source, target, filter.radius);
    }

    box_columns(filter);
}

fn box_line(source: []const f32, target: []f32, radius: u32) void {
    assert(source.len == target.len);
    assert(source.len > 0);
    assert(radius > 0);

    const count: u32 = @intCast(source.len);
    var sum: f32 = 0;

    for (source[0 .. @min(radius, count - 1) + 1]) |value| sum += value;

    for (target, 0..) |*value, index| {
        const position: u32 = @intCast(index);
        const low = position -| radius;
        const high = @min(position + radius, count - 1);
        const span: f32 = @floatFromInt(high - low + 1);

        value.* = sum / span;

        if (position + radius + 1 < count) sum += source[position + radius + 1];
        if (position >= radius) sum -= source[position - radius];
    }
}

fn box_columns(filter: *const Box) void {
    assert(filter.accumulator.len >= filter.grid.columns);
    assert(filter.radius > 0);

    const columns = filter.grid.columns;
    const rows = filter.grid.rows;
    const accumulator = filter.accumulator[0..columns];

    @memset(accumulator, 0);

    for (0..@min(filter.radius, rows - 1) + 1) |row| {
        const line = filter.scratch[row * columns ..][0..columns];

        for (accumulator, line) |*sum, value| sum.* += value;
    }

    for (0..rows) |index| {
        const row: u32 = @intCast(index);
        const low = row -| filter.radius;
        const high = @min(row + filter.radius, rows - 1);
        const span: f32 = @floatFromInt(high - low + 1);
        const target = filter.target[row * columns ..][0..columns];

        for (target, accumulator) |*value, sum| value.* = sum / span;

        if (row + filter.radius + 1 < rows) {
            const entering = filter.scratch[(row + filter.radius + 1) * columns ..][0..columns];

            for (accumulator, entering) |*sum, value| sum.* += value;
        }

        if (row >= filter.radius) {
            const leaving = filter.scratch[(row - filter.radius) * columns ..][0..columns];

            for (accumulator, leaving) |*sum, value| sum.* -= value;
        }
    }
}

fn sharpen(smoothing: *SkinSmoothing, request: *const Request, eye: *const landmarks.Eye) void {
    assert(eye.contour.len == landmarks.eye_contour_count);
    assert(smoothing.scratch.len >= 3 * (request.extent.width + 2));

    var contour: [landmarks.eye_contour_count]Point = undefined;

    request.marks.gather(eye.contour, &contour);

    const margin = eye_margin * request.marks.eye_shape(eye).width;
    const bounds = geometry.Box.of_points(&contour).grown(margin);
    const limit = request.extent.size() - geometry.splat(2);
    const low = @min(@max(@floor(bounds.low), geometry.splat(1)), limit);
    const high = @min(@max(@ceil(bounds.high), low), limit);
    const first: [2]u32 = .{ @intFromFloat(low[0]), @intFromFloat(low[1]) };
    const last: [2]u32 = .{ @intFromFloat(high[0]), @intFromFloat(high[1]) };
    const span = last[0] - first[0] + 3;

    var ring: Ring = .{
        .columns = .{ first[0] - 1, last[0] + 2 },
        .rows = .{
            smoothing.scratch[0..span],
            smoothing.scratch[span..][0..span],
            smoothing.scratch[2 * span ..][0..span],
        },
        .source = request.target,
        .stride = request.extent.stride(),
    };

    for (first[1] - 1..first[1] + 2) |row| ring.load(@intCast(row));

    const sharpening: Sharpening = .{
        .amount = sharpen_amount * request.strength,
        .masks = request.masks,
        .polygon = .{ .points = &contour },
        .ramp = .{ .high = 0, .low = -@max(margin, 1) },
    };

    for (first[1]..last[1] + 1) |row| {
        const line = request.target[row * ring.stride ..][0..ring.stride];

        sharpen_row(&ring, &sharpening, &.{ .line = line, .row = @intCast(row) });

        if (row + 2 <= last[1] + 1) ring.load(@intCast(row + 2));
    }
}

fn sharpen_row(ring: *const Ring, sharpening: *const Sharpening, output: *const Output) void {
    assert(output.row >= 1);
    assert(output.line.len == ring.stride);

    const masks = sharpening.masks;
    const masked = output.row >= masks.low[1] and output.row <= masks.high[1];
    var row_weights: Masks.Row = undefined;

    if (masked) masks.row_of(output.row, &row_weights);

    const above = ring.rows[(output.row - 1) % 3];
    const current = ring.rows[output.row % 3];
    const below = ring.rows[(output.row + 1) % 3];
    const count = current.len - 2;

    for (0..count) |index| {
        const column: u32 = ring.columns[0] + 1 + @as(u32, @intCast(index));
        const point = frame.center_of(.{ column, output.row });
        const inside = sharpening.ramp.at(sharpening.polygon.distance_signed(point));
        const skin = if (masked) sharpening.skin_of(&row_weights, column) else 0;
        const weight = inside * (1 - skin);

        if (weight <= 0) continue;

        const middle = current[index..][0..3];
        const top = above[index..][0..3];
        const bottom = below[index..][0..3];
        const center: f32 = middle[1];
        const outer: f32 = top[0] + top[2] + bottom[0] + bottom[2];
        const sides: f32 = top[1] + bottom[1] + middle[0] + middle[2];
        const blur: f32 = (outer + 2 * sides + 4 * center) / 16.0;
        const detail = cored(center - blur);

        output.line[column * 2] = byte_of(center + sharpening.amount * weight * detail);
    }
}

const face_parity = @import("../testing/face_parity.zig");
const testing = std.testing;

const Scene = struct {
    bytes: [256 * 256 * 2]u8,
    marks: Landmarks,
    masks: Masks,
    smoothing: SkinSmoothing,
    workers: *engine.Workers,

    const extent: frame.Extent = .{ .height = 256, .width = 256 };

    fn create() !*Scene {
        const scene = try testing.allocator.create(Scene);
        errdefer testing.allocator.destroy(scene);

        scene.marks = face_parity.mesh_landmarks();

        @memset(&scene.bytes, 128);

        const source: frame.Frame = .{ .bytes = &scene.bytes, .extent = extent };

        scene.masks.build(&scene.marks, &source);

        try scene.smoothing.init(testing.allocator, extent);
        errdefer scene.smoothing.deinit(testing.allocator);

        scene.workers = try testing.allocator.create(engine.Workers);
        errdefer testing.allocator.destroy(scene.workers);

        const options: engine.Workers.Options = .{
            .band_size = 1,
            .io = testing.io,
            .parts = 3,
            .samples_size = 1,
        };

        try scene.workers.init(testing.allocator, options);

        return scene;
    }

    fn destroy(scene: *Scene) void {
        scene.workers.deinit(testing.allocator);
        testing.allocator.destroy(scene.workers);
        scene.smoothing.deinit(testing.allocator);
        testing.allocator.destroy(scene);
    }

    fn request(scene: *Scene) Request {
        assert(scene.masks.columns >= 2);
        assert(scene.bytes.len == extent.bytes());

        return .{
            .extent = extent,
            .marks = &scene.marks,
            .masks = &scene.masks,
            .strength = 1,
            .target = &scene.bytes,
            .workers = scene.workers,
        };
    }

    fn fill(scene: *Scene, level_of: *const fn ([2]u32) f32) void {
        assert(scene.bytes.len == extent.bytes());
        assert(extent.width % 2 == 0);

        for (0..extent.height) |row| {
            for (0..extent.width) |column| {
                const offset = (row * extent.width + column) * 2;
                const level = level_of(.{ @intCast(column), @intCast(row) });

                scene.bytes[offset] = byte_of(level);
                scene.bytes[offset + 1] = 128;
            }
        }
    }

    fn luma(scene: *const Scene, cell: [2]u32) f32 {
        assert(cell[0] < extent.width);
        assert(cell[1] < extent.height);

        return @floatFromInt(scene.bytes[(cell[1] * extent.width + cell[0]) * 2]);
    }

    fn blue(scene: *const Scene, cell: [2]u32) f32 {
        assert(cell[0] < extent.width);
        assert(cell[1] < extent.height);

        const pair = cell[0] & ~@as(u32, 1);
        const result: f32 = @floatFromInt(scene.bytes[(cell[1] * extent.width + pair) * 2 + 1]);

        assert(result <= 255);

        return result;
    }

    fn skin(scene: *const Scene, cell: [2]u32) f32 {
        assert(cell[0] >= scene.masks.low[0]);
        assert(cell[1] >= scene.masks.low[1]);

        var row: Masks.Row = undefined;

        scene.masks.row_of(cell[1], &row);

        return row.at(&scene.masks.column_of(cell[0])).skin;
    }
};

const Statistics = struct {
    mean: f32,
    variance: f32,
};

const Block = struct {
    high: [2]u32,
    low: [2]u32,
};

const Sample = *const fn (*const Scene, [2]u32) f32;

fn statistics_of(scene: *const Scene, block: Block, sample: Sample) Statistics {
    assert(block.high[0] > block.low[0]);
    assert(block.high[1] > block.low[1]);

    var sum: f32 = 0;
    var squares: f32 = 0;
    var count: f32 = 0;

    for (block.low[1]..block.high[1]) |row| {
        for (block.low[0]..block.high[0]) |column| {
            const value = sample(scene, .{ @intCast(column), @intCast(row) });

            sum += value;
            squares += value * value;
            count += 1;
        }
    }

    const mean = sum / count;

    return .{ .mean = mean, .variance = squares / count - mean * mean };
}

fn detail_energy(scene: *const Scene, block: Block) f32 {
    assert(block.high[0] > block.low[0] + 2);
    assert(block.high[1] > block.low[1] + 2);

    var energy: f32 = 0;

    for (block.low[1] + 1..block.high[1] - 1) |row| {
        for (block.low[0] + 1..block.high[0] - 1) |column| {
            const across: u32 = @intCast(column);
            const down: u32 = @intCast(row);
            const sides = scene.luma(.{ across - 1, down }) + scene.luma(.{ across + 1, down }) +
                scene.luma(.{ across, down - 1 }) + scene.luma(.{ across, down + 1 });
            const detail = scene.luma(.{ across, down }) - sides / 4.0;

            energy += detail * detail;
        }
    }

    assert(std.math.isFinite(energy));

    return energy;
}

test "the box filter equals the direct mean over the clipped window" {
    const grid: Grid = .{ .columns = 9, .rows = 7 };
    var source: [63]f32 = undefined;
    var target: [63]f32 = undefined;
    var scratch: [63]f32 = undefined;
    var accumulator: [9]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x626f7865);

    for (&source) |*value| value.* = prng.random().float(f32) * 50;

    box(&.{
        .accumulator = &accumulator,
        .grid = grid,
        .radius = 2,
        .scratch = &scratch,
        .source = &source,
        .target = &target,
    });

    for (0..7) |row| {
        for (0..9) |column| {
            var sum: f32 = 0;
            var count: f32 = 0;

            for (row -| 2..@min(row + 2, 6) + 1) |inner_row| {
                for (column -| 2..@min(column + 2, 8) + 1) |inner_column| {
                    sum += source[inner_row * 9 + inner_column];
                    count += 1;
                }
            }

            try testing.expectApproxEqAbs(sum / count, target[row * 9 + column], 1e-4);
        }
    }
}

test "coring shrinks a value toward zero by the threshold and keeps its sign" {
    try testing.expectEqual(@as(f32, 2), coring_threshold);
    try testing.expectEqual(@as(f32, 3), cored(5));
    try testing.expectEqual(@as(f32, -3), cored(-5));
    try testing.expectEqual(@as(f32, 0), cored(1.5));
    try testing.expectEqual(@as(f32, 0), cored(-2));
}

test "skin smoothing smooths noise on flat skin and keeps a hard edge" {
    const scene = try Scene.create();
    defer scene.destroy();

    var prng = std.Random.DefaultPrng.init(0x736b696e);
    const random = prng.random();

    for (0..Scene.extent.height) |row| {
        for (0..Scene.extent.width) |column| {
            const level: f32 = if (column < 90) 110 else 170;
            const noisy = level + 4 * random.floatNorm(f32);
            const offset = (row * Scene.extent.width + column) * 2;

            scene.bytes[offset] = @intFromFloat(@round(std.math.clamp(noisy, 0, 255)));
            scene.bytes[offset + 1] = 128;
        }
    }

    for ([_][2]u32{ .{ 70, 110 }, .{ 84, 130 }, .{ 96, 110 }, .{ 110, 130 } }) |cell| {
        try testing.expect(scene.skin(cell) > 0.99);
    }

    const flat: Block = .{ .high = .{ 84, 130 }, .low = .{ 70, 110 } };
    const dark: Block = .{ .high = .{ 89, 130 }, .low = .{ 86, 110 } };
    const bright: Block = .{ .high = .{ 94, 130 }, .low = .{ 91, 110 } };
    const flat_before = statistics_of(scene, flat, Scene.luma);
    const dark_before = statistics_of(scene, dark, Scene.luma);
    const bright_before = statistics_of(scene, bright, Scene.luma);

    scene.smoothing.apply(&scene.request());

    const flat_after = statistics_of(scene, flat, Scene.luma);
    const dark_after = statistics_of(scene, dark, Scene.luma);
    const bright_after = statistics_of(scene, bright, Scene.luma);

    try testing.expect(flat_after.variance < 0.4 * flat_before.variance);
    try testing.expectApproxEqAbs(flat_before.mean, flat_after.mean, 1);

    const step_before = bright_before.mean - dark_before.mean;
    const step_after = bright_after.mean - dark_after.mean;

    try testing.expect(step_before > 55);
    try testing.expect(step_after > 0.9 * step_before);
}

fn pores(cell: [2]u32) f32 {
    assert(cell[0] < Scene.extent.width);
    assert(cell[1] < Scene.extent.height);

    const texture: f32 = if ((cell[0] + cell[1]) % 2 == 0) 10 else -10;
    const result = 140 + texture;

    assert(result >= 0);

    return result;
}

test "skin smoothing keeps part of the pore texture that a plain guided filter flattens" {
    const scene = try Scene.create();
    defer scene.destroy();

    scene.fill(pores);

    const textured: Block = .{ .high = .{ 112, 140 }, .low = .{ 96, 124 } };
    const energy_before = detail_energy(scene, textured);
    const slope = 100.0 / (100.0 + variance_edge);

    try testing.expect(scene.skin(.{ 104, 132 }) > 0.99);

    scene.smoothing.apply(&scene.request());

    const energy_after = detail_energy(scene, textured);

    try testing.expect(energy_after > 1.2 * slope * slope * energy_before);
    try testing.expect(energy_after < 0.9 * energy_before);
}

fn flat_skin(cell: [2]u32) f32 {
    assert(cell[0] < Scene.extent.width);
    assert(cell[1] < Scene.extent.height);

    return 140;
}

test "skin smoothing evens blotchy chroma on the skin and leaves it alone elsewhere" {
    const scene = try Scene.create();
    defer scene.destroy();

    scene.fill(flat_skin);

    for (0..Scene.extent.height) |row| {
        for (0..@divExact(Scene.extent.width, 2)) |pair| {
            const blotch = (@divFloor(pair, 5) + @divFloor(row, 10)) % 2 == 0;
            const offset = (row * Scene.extent.width + pair * 2) * 2;

            scene.bytes[offset + 1] = if (blotch) 140 else 116;
        }
    }

    const cheek: Block = .{ .high = .{ 84, 140 }, .low = .{ 64, 110 } };
    const before = statistics_of(scene, cheek, Scene.blue);
    const corner = scene.blue(.{ 4, 4 });

    scene.smoothing.apply(&scene.request());

    const after = statistics_of(scene, cheek, Scene.blue);

    try testing.expect(scene.skin(.{ 74, 125 }) > 0.99);
    try testing.expect(after.variance < 0.4 * before.variance);
    try testing.expectApproxEqAbs(before.mean, after.mean, 2);
    try testing.expectEqual(corner, scene.blue(.{ 4, 4 }));
}

test "skin smoothing leaves a flat face unchanged" {
    const scene = try Scene.create();
    defer scene.destroy();

    for (0..Scene.extent.height * Scene.extent.width) |pixel| {
        scene.bytes[pixel * 2] = 140;
        scene.bytes[pixel * 2 + 1] = 128;
    }

    const original = scene.bytes;

    scene.smoothing.apply(&scene.request());

    try testing.expectEqualSlices(u8, &original, &scene.bytes);
}

test "sharpening adds the cored unsharp overshoot at an edge inside the eye" {
    const scene = try Scene.create();
    defer scene.destroy();

    const iris = scene.marks.points[landmarks.eye_right.iris_center];
    const edge: u32 = @intFromFloat(@round(iris[0]));
    const row: u32 = @intFromFloat(@round(iris[1]));

    for (0..Scene.extent.height) |line| {
        for (0..Scene.extent.width) |column| {
            const offset = (line * Scene.extent.width + column) * 2;

            scene.bytes[offset] = if (column < edge) 60 else 160;
            scene.bytes[offset + 1] = 128;
        }
    }

    scene.smoothing.sharpen(&scene.request(), &landmarks.eye_right);

    const detail_dark: f32 = 60 - (3 * 60 + 160) / 4.0;
    const detail_bright: f32 = 160 - (60 + 3 * 160) / 4.0;
    const dark = 60 + sharpen_amount * (detail_dark + coring_threshold);
    const bright = 160 + sharpen_amount * (detail_bright - coring_threshold);

    try testing.expectEqual(@round(dark), scene.luma(.{ edge - 1, row }));
    try testing.expectEqual(@round(bright), scene.luma(.{ edge, row }));
    try testing.expectEqual(@as(f32, 60), scene.luma(.{ edge - 3, row }));
    try testing.expectEqual(@as(f32, 160), scene.luma(.{ edge + 2, row }));
}

test "sharpening stays off the skin below the eye and ignores noise under the threshold" {
    const scene = try Scene.create();
    defer scene.destroy();

    const eye = &landmarks.eye_right;
    const shape = scene.marks.eye_shape(eye);
    const lower = scene.marks.points[eye.lid_lower];
    const below: u32 = @intFromFloat(@round(lower[1] + 0.2 * shape.width));
    const iris = scene.marks.points[eye.iris_center];
    const column: u32 = @intFromFloat(@round(iris[0]));
    const center: u32 = @intFromFloat(@round(iris[1]));

    for (0..Scene.extent.height) |line| {
        for (0..Scene.extent.width) |pixel| {
            const offset = (line * Scene.extent.width + pixel) * 2;
            const ripple: u8 = if ((line + pixel) % 2 == 0) 1 else 0;

            scene.bytes[offset] = if (pixel < column) 60 else 160;
            scene.bytes[offset] += if (line == center) ripple else 0;
            scene.bytes[offset + 1] = 128;
        }
    }

    const original = scene.bytes;

    scene.smoothing.sharpen(&scene.request(), eye);

    for (column - 3..column + 3) |pixel| {
        const offset = (below * Scene.extent.width + pixel) * 2;

        try testing.expectEqual(original[offset], scene.bytes[offset]);
    }

    try testing.expectEqual(
        original[(center * Scene.extent.width + column - 3) * 2],
        scene.bytes[(center * Scene.extent.width + column - 3) * 2],
    );
}

test "the skin map reproduces a linear ramp and reads one outside its extent" {
    var values: [8 * 4]f32 = undefined;

    for (0..4) |row| {
        for (0..8) |column| {
            const across: f32 = @floatFromInt(column);
            const down: f32 = @floatFromInt(row);

            values[row * 8 + column] = 0.05 * across + 0.1 * down;
        }
    }

    const map: SkinMap = .{
        .columns = 8,
        .offset = .{ 0, 0 },
        .rows = 4,
        .scale = .{ 0.25, 0.25 },
        .values = &values,
    };

    for ([_][2]u32{ .{ 2, 2 }, .{ 9, 5 }, .{ 17, 10 }, .{ 29, 13 } }) |place| {
        const across = (@as(f32, @floatFromInt(place[0])) + 0.5) * 0.25 - 0.5;
        const down = (@as(f32, @floatFromInt(place[1])) + 0.5) * 0.25 - 0.5;

        try testing.expectApproxEqAbs(0.05 * across + 0.1 * down, map.at(place), 1e-5);
    }

    try testing.expectEqual(@as(f32, 1), map.at(.{ 40, 2 }));
    try testing.expectEqual(@as(f32, 1), map.at(.{ 3, 30 }));
}

fn noise_fill(scene: *Scene, seed: u64) void {
    assert(scene.bytes.len == Scene.extent.bytes());
    assert(seed > 0);

    var prng = std.Random.DefaultPrng.init(seed);
    const random = prng.random();

    for (0..Scene.extent.height * Scene.extent.width) |pixel| {
        const noisy = 140 + 6 * random.floatNorm(f32);

        scene.bytes[pixel * 2] = @intFromFloat(@round(std.math.clamp(noisy, 0, 255)));
        scene.bytes[pixel * 2 + 1] = 128;
    }
}

test "a skin map of ones changes nothing, and a zero half leaves that half to the eyes alone" {
    const scene = try Scene.create();
    defer scene.destroy();

    noise_fill(scene, 0x6d6170);

    const original = scene.bytes;
    const plain = try testing.allocator.create([Scene.extent.width * Scene.extent.height * 2]u8);
    defer testing.allocator.destroy(plain);

    scene.smoothing.apply(&scene.request());
    plain.* = scene.bytes;

    var values: [16 * 16]f32 = @splat(1);

    const map: SkinMap = .{
        .columns = 16,
        .offset = .{ 0, 0 },
        .rows = 16,
        .scale = .{ 1.0 / 16.0, 1.0 / 16.0 },
        .values = &values,
    };

    var request = scene.request();

    request.skin = &map;
    scene.bytes = original;
    scene.smoothing.apply(&request);

    try testing.expectEqualSlices(u8, plain, &scene.bytes);

    @memset(&values, 0);
    scene.bytes = original;
    scene.smoothing.apply(&request);
    plain.* = scene.bytes;

    for (0..16) |row| @memset(values[row * 16 ..][8..16], 1);

    scene.bytes = original;
    scene.smoothing.apply(&request);

    var changed_right: u32 = 0;

    for (0..Scene.extent.height) |row| {
        for (0..Scene.extent.width) |column| {
            const offset = (row * Scene.extent.width + column) * 2;

            if (column < 120) {
                try testing.expectEqual(plain[offset], scene.bytes[offset]);
            } else if (column >= 136) {
                if (scene.bytes[offset] != original[offset]) changed_right += 1;
            } else {
                assert(column >= 120);
            }
        }
    }

    try testing.expect(changed_right > 1000);
}
