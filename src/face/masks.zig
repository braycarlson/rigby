const std = @import("std");

const frame = @import("frame.zig");
const geometry = @import("geometry.zig");
const landmarks = @import("landmarks.zig");

const Box = geometry.Box;
const Landmarks = landmarks.Landmarks;
const Point = geometry.Point;
const Ramp = geometry.Ramp;
const assert = std.debug.assert;

const Masks = @This();

cell: f32,
column_taps: [frame.width_max]Column,
columns: u32,
face: [nodes_max]f32,
face_size: f32,
high: [2]u32,
low: [2]u32,
origin: Point,
rows: u32,
skin: [nodes_max]f32,

pub const Row = struct {
    face: [side_max + 1]f32,
    skin: [side_max + 1]f32,

    pub fn at(row: *const Row, sample: *const Column) Weights {
        assert(sample.first < side_max);
        assert(sample.weight <= 1);

        const faces = row.face[sample.first..][0..2];
        const skins = row.skin[sample.first..][0..2];

        return .{
            .face = faces[0] + (faces[1] - faces[0]) * sample.weight,
            .skin = skins[0] + (skins[1] - skins[0]) * sample.weight,
        };
    }
};

pub const Column = struct {
    first: u32,
    weight: f32,
};

pub const Weights = struct {
    face: f32,
    skin: f32,
};

const Feature = struct {
    bounds: Box,
    polygon: geometry.Polygon,
};

const Fill = struct {
    marks: *const Landmarks,
    oval: []const Point,
    raised: []const Point,
    source: *const frame.Frame,
};

const Outline = struct {
    face: Ramp,
    feature: Ramp,
    features: []const Feature,
    oval: geometry.Polygon,
    raised: geometry.Polygon,
    upright: bool,
};

const Span = struct {
    cell: f32,
    span: f32,
};

pub const face_feather: f32 = 0.08;
pub const feature_feather: f32 = 0.05;
pub const forehead_reach: f32 = 0.25;
pub const side_max: u32 = 48;
pub const skin_chroma: Ramp = .{ .high = 20, .low = 10 };
pub const skin_luma: Ramp = .{ .high = 0.65, .low = 0.4 };

const nodes_max: u32 = side_max * side_max;
const features_count: u32 = 5;
const reference_level_min: f32 = 4;
const skin_reference_min: f32 = 0.9;

comptime {
    assert(side_max >= 8);
    assert(face_feather > feature_feather);
    assert(skin_luma.high < 1);
}

pub fn build(masks: *Masks, marks: *const Landmarks, source: *const frame.Frame) void {
    assert(source.extent.width > 0);
    assert(source.extent.width <= frame.width_max);
    assert(std.math.isFinite(marks.points[0][0]));

    const extent = source.extent;
    var oval: [landmarks.face_oval.len]Point = undefined;
    var raised: [landmarks.face_oval.len]Point = undefined;

    marks.gather(&landmarks.face_oval, &oval);
    forehead_raise(marks, &oval, &raised);

    const size = Box.of_points(&oval).size();

    masks.face_size = @sqrt(@max(size[0], 1) * @max(size[1], 1));

    const covered = Box.of_points(&raised).grown(2);
    const frame_high = extent.size() - geometry.splat(1);
    const low = @min(@max(@floor(covered.low), geometry.zero), frame_high);
    const high = @min(@max(@ceil(covered.high), low), frame_high);
    const span = high - low;
    const span_max: f32 = @max(@max(span[0], span[1]), 1);
    const intervals: f32 = @floatFromInt(side_max - 1);

    masks.cell = span_max / intervals;
    masks.origin = low;
    masks.low = .{ @intFromFloat(low[0]), @intFromFloat(low[1]) };
    masks.high = .{ @intFromFloat(high[0]), @intFromFloat(high[1]) };
    masks.columns = nodes_of(.{ .cell = masks.cell, .span = span[0] });
    masks.rows = nodes_of(.{ .cell = masks.cell, .span = span[1] });

    masks.nodes_fill(&.{ .marks = marks, .oval = &oval, .raised = &raised, .source = source });

    for (masks.column_taps[0 .. masks.high[0] - masks.low[0] + 1], masks.low[0]..) |*taps, column| {
        taps.* = masks.column_of(@intCast(column));
    }

    assert(masks.columns <= side_max);
    assert(masks.rows <= side_max);
}

pub fn column_at(masks: *const Masks, column: u32) *const Column {
    assert(column >= masks.low[0]);
    assert(column <= masks.high[0]);

    return &masks.column_taps[column - masks.low[0]];
}

fn nodes_of(request: Span) u32 {
    assert(request.cell > 0);
    assert(request.span >= 0);

    const count: f32 = @ceil(request.span / request.cell) + 1;
    const result: u32 = @intFromFloat(std.math.clamp(count, 2, @as(f32, @floatFromInt(side_max))));

    assert(result >= 2);

    return result;
}

fn forehead_raise(marks: *const Landmarks, oval: []const Point, raised: []Point) void {
    assert(oval.len == raised.len);
    assert(oval.len == landmarks.face_oval.len);

    const points = &marks.points;
    const up = marks.up();
    const outer_right = points[landmarks.eye_right.corner_outer];
    const outer_left = points[landmarks.eye_left.corner_outer];
    const eyes = (outer_right + outer_left) * geometry.half;
    const top = points[landmarks.forehead];
    const crown: f32 = geometry.dot(.{ .first = top - eyes, .second = up });
    const length: f32 = geometry.dot(.{ .first = top - points[landmarks.chin], .second = up });
    const reach = forehead_reach * @max(length, 0);

    for (raised, oval) |*point, original| {
        const height: f32 = geometry.dot(.{ .first = original - eyes, .second = up });
        const rise = if (crown > 0) std.math.clamp(height / crown, 0, 1) else 0;

        point.* = original + up * geometry.splat(reach * rise * rise);
    }
}

fn nodes_fill(masks: *Masks, fill: *const Fill) void {
    assert(masks.columns <= side_max);
    assert(fill.oval.len == landmarks.face_oval.len);

    var eye_right: [landmarks.eye_contour_count]Point = undefined;
    var eye_left: [landmarks.eye_contour_count]Point = undefined;
    var brow_right: [landmarks.brow_right.len]Point = undefined;
    var brow_left: [landmarks.brow_left.len]Point = undefined;
    var lips: [landmarks.lips.len]Point = undefined;

    fill.marks.gather(landmarks.eye_right.contour, &eye_right);
    fill.marks.gather(landmarks.eye_left.contour, &eye_left);
    fill.marks.gather(&landmarks.brow_right, &brow_right);
    fill.marks.gather(&landmarks.brow_left, &brow_left);
    fill.marks.gather(&landmarks.lips, &lips);

    const reach = feature_feather * masks.face_size;

    const outlines = [features_count][]const Point{
        &eye_right,
        &eye_left,
        &brow_right,
        &brow_left,
        &lips,
    };

    var features: [features_count]Feature = undefined;

    for (&features, outlines) |*feature, outline| {
        const bounds = Box.of_points(outline).grown(reach);

        feature.* = .{ .bounds = bounds, .polygon = .{ .points = outline } };
    }

    const outline: Outline = .{
        .face = .{ .high = face_feather * masks.face_size, .low = 0 },
        .feature = .{ .high = 0, .low = -reach },
        .features = &features,
        .oval = .{ .points = fill.oval },
        .raised = .{ .points = fill.raised },
        .upright = fill.marks.up()[1] <= 0,
    };

    const reference = masks.oval_fill(&outline, fill.source) orelse return;

    masks.forehead_fill(&outline, fill.source, &reference);
}

fn oval_fill(masks: *Masks, outline: *const Outline, source: *const frame.Frame) ?frame.Color {
    assert(masks.rows <= side_max);
    assert(outline.features.len == features_count);

    var sum: frame.Color = .{ .blue = 0, .luma = 0, .red = 0 };
    var count: f32 = 0;

    for (0..masks.rows) |row| {
        for (0..masks.columns) |column| {
            const index = row * side_max + column;
            const point = masks.node_at(.{ @intCast(column), @intCast(row) });
            const face = outline.face.at(outline.oval.distance_signed(point));
            const exclusion = exclusion_of(outline.features, point, outline.feature);
            const skin = face * (1 - exclusion);

            masks.face[index] = face;
            masks.skin[index] = skin;

            if (skin < skin_reference_min) continue;

            const color = source.sample(point);

            sum.blue += color.blue;
            sum.luma += color.luma;
            sum.red += color.red;
            count += 1;
        }
    }

    if (count == 0) return null;

    const share: f32 = 1 / count;

    const result: frame.Color = .{
        .blue = sum.blue * share,
        .luma = sum.luma * share,
        .red = sum.red * share,
    };

    if (result.luma < 16 + reference_level_min) return null;

    return result;
}

fn forehead_fill(
    masks: *Masks,
    outline: *const Outline,
    source: *const frame.Frame,
    reference: *const frame.Color,
) void {
    assert(masks.rows <= side_max);
    assert(reference.luma >= 16 + reference_level_min);

    var gates: [side_max]f32 = @splat(1);

    for (0..masks.rows) |step| {
        const row = if (outline.upright) masks.rows - 1 - step else step;

        for (0..masks.columns) |column| {
            const index = row * side_max + column;
            const point = masks.node_at(.{ @intCast(column), @intCast(row) });
            const raised = outline.face.at(outline.raised.distance_signed(point));
            const extra = raised - masks.face[index];

            if (extra <= 0) continue;

            gates[column] = @min(gates[column], skin_likelihood(source.sample(point), reference));

            const face = masks.face[index] + extra * gates[column];
            const exclusion = exclusion_of(outline.features, point, outline.feature);

            masks.face[index] = face;
            masks.skin[index] = face * (1 - exclusion);
        }
    }
}

fn node_at(masks: *const Masks, node: [2]u32) Point {
    assert(node[0] < masks.columns);
    assert(node[1] < masks.rows);

    const position: Point = .{ @floatFromInt(node[0]), @floatFromInt(node[1]) };

    return masks.origin + position * geometry.splat(masks.cell);
}

fn skin_likelihood(color: frame.Color, reference: *const frame.Color) f32 {
    assert(reference.luma >= 16 + reference_level_min);
    assert(std.math.isFinite(color.luma));

    const chroma: Point = .{ color.blue - reference.blue, color.red - reference.red };
    const distance = geometry.norm(chroma);
    const level: f32 = @max(color.luma - 16, 0);
    const reference_level: f32 = reference.luma - 16;
    const ratio: f32 = level / reference_level;
    const result = (1 - skin_chroma.at(distance)) * skin_luma.at(ratio);

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

fn exclusion_of(features: []const Feature, point: Point, ramp: Ramp) f32 {
    assert(features.len == features_count);
    assert(ramp.high > ramp.low);
    assert(std.math.isFinite(point[0]));

    var result: f32 = 0;

    for (features) |*feature| {
        const inside_low = @reduce(.And, point >= feature.bounds.low);
        const inside_high = @reduce(.And, point <= feature.bounds.high);

        if (!inside_low) continue;
        if (!inside_high) continue;

        result = @max(result, ramp.at(feature.polygon.distance_signed(point)));
    }

    assert(result <= 1);

    return result;
}

pub fn row_of(masks: *const Masks, row: u32, target: *Row) void {
    assert(row >= masks.low[1]);
    assert(row <= masks.high[1]);

    const offset: f32 = @as(f32, @floatFromInt(row)) + 0.5 - masks.origin[1];
    const taps = frame.taps_of(.{ .count = masks.rows, .position = offset / masks.cell });

    for (&target.face, &target.skin, 0..) |*face, *skin, column| {
        const clamped = @min(column, masks.columns - 1);
        const upper = taps.first * side_max + clamped;
        const lower = taps.second * side_max + clamped;

        face.* = masks.face[upper] + (masks.face[lower] - masks.face[upper]) * taps.weight;
        skin.* = masks.skin[upper] + (masks.skin[lower] - masks.skin[upper]) * taps.weight;
    }
}

pub fn column_of(masks: *const Masks, column: u32) Column {
    assert(column >= masks.low[0]);
    assert(column <= masks.high[0]);

    const offset: f32 = @as(f32, @floatFromInt(column)) + 0.5 - masks.origin[0];
    const taps = frame.taps_of(.{ .count = masks.columns, .position = offset / masks.cell });

    return .{ .first = taps.first, .weight = taps.weight };
}

const face_parity = @import("../testing/face_parity.zig");
const testing = std.testing;

test "the masks cover the face oval and exclude the eyes, brows, and lips" {
    const marks = face_parity.mesh_landmarks();
    const masks = try testing.allocator.create(Masks);
    defer testing.allocator.destroy(masks);

    var pixels: [256 * 256 * 2]u8 = undefined;

    @memset(&pixels, 128);

    const source: frame.Frame = .{ .bytes = &pixels, .extent = .{ .height = 256, .width = 256 } };

    masks.build(&marks, &source);

    const nose = weights_at(masks, marks.points[4]);

    try testing.expect(nose.face > 0.99);

    const side = marks.points[landmarks.cheek_right] * geometry.splat(0.3);
    const cheek = weights_at(masks, side + marks.points[4] * geometry.splat(0.7));

    try testing.expect(cheek.skin > 0.99);

    const iris = weights_at(masks, marks.points[landmarks.eye_right.iris_center]);

    try testing.expect(iris.face > 0.99);
    try testing.expect(iris.skin < 0.01);

    const mouth = weights_at(masks, (marks.points[13] + marks.points[14]) * geometry.half);

    try testing.expect(mouth.skin < 0.01);
    try testing.expectEqual(@as(f32, 0), weights_at(masks, .{ 4, 4 }).face);
}

test "the forehead above the oval joins the masks where it is skin and stays out where it is hair" {
    const masks = try testing.allocator.create(Masks);
    defer testing.allocator.destroy(masks);

    const pixels = try testing.allocator.create([256 * 256 * 2]u8);
    defer testing.allocator.destroy(pixels);

    const marks = face_parity.mesh_landmarks();
    const source: frame.Frame = .{ .bytes = pixels, .extent = .{ .height = 256, .width = 256 } };
    const up = marks.up();
    const top = marks.points[landmarks.forehead];
    const chin = marks.points[landmarks.chin];
    const length: f32 = geometry.dot(.{ .first = top - chin, .second = up });
    const probe = top + up * geometry.splat(0.12 * length);
    const skin: Paint = .{ .blue = 107, .luma = 155, .red = 152 };

    assert(@reduce(.And, probe >= geometry.splat(1)));

    paint(pixels, &marks, .{ .above = skin, .below = skin });
    masks.build(&marks, &source);

    try testing.expect(weights_at(masks, probe).face > 0.9);
    try testing.expect(weights_at(masks, probe).skin > 0.9);
    try testing.expect(weights_at(masks, marks.points[4]).face > 0.99);

    const hairs = [_]Paint{
        .{ .blue = 121, .luma = 54, .red = 137 },
        .{ .blue = 128, .luma = 170, .red = 128 },
    };

    for (hairs) |hair| {
        paint(pixels, &marks, .{ .above = hair, .below = skin });
        masks.build(&marks, &source);

        try testing.expectEqual(@as(f32, 0), weights_at(masks, probe).face);
        try testing.expect(weights_at(masks, marks.points[4]).face > 0.99);
    }
}

const Paint = struct {
    blue: u8,
    luma: u8,
    red: u8,
};

const Halves = struct {
    above: Paint,
    below: Paint,
};

fn paint(pixels: *[256 * 256 * 2]u8, marks: *const Landmarks, halves: Halves) void {
    assert(halves.above.luma >= 16);
    assert(halves.below.luma >= 16);

    const up = marks.up();
    const top = marks.points[landmarks.forehead];

    for (0..256) |row| {
        for (0..256) |column| {
            const point = frame.center_of(.{ @intCast(column), @intCast(row) });
            const height: f32 = geometry.dot(.{ .first = point - top, .second = up });
            const color = if (height > 0) halves.above else halves.below;
            const offset = (row * 256 + column) * 2;

            pixels[offset] = color.luma;
            pixels[offset + 1] = if (column % 2 == 0) color.blue else color.red;
        }
    }
}

fn weights_at(masks: *const Masks, point: Point) Weights {
    assert(std.math.isFinite(point[0]));
    assert(masks.columns >= 2);

    var row: Row = undefined;
    const cell: [2]u32 = .{ @intFromFloat(point[0]), @intFromFloat(point[1]) };
    const column: u32 = std.math.clamp(cell[0], masks.low[0], masks.high[0]);
    const line: u32 = std.math.clamp(cell[1], masks.low[1], masks.high[1]);

    masks.row_of(line, &row);

    return row.at(&masks.column_of(column));
}
