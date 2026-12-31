const std = @import("std");

const assert = std.debug.assert;

pub const Point = @Vector(2, f32);

pub const Box = struct {
    high: Point,
    low: Point,

    pub fn center(box: Box) Point {
        assert(box.high[0] >= box.low[0]);
        assert(box.high[1] >= box.low[1]);

        return (box.high + box.low) * half;
    }

    pub fn size(box: Box) Point {
        assert(box.high[0] >= box.low[0]);
        assert(box.high[1] >= box.low[1]);

        return box.high - box.low;
    }

    pub fn of_points(points: []const Point) Box {
        assert(points.len > 0);
        assert(points.len <= polygon_points_max);

        var result: Box = .{ .high = points[0], .low = points[0] };

        for (points[1..]) |point| {
            result.high = @max(result.high, point);
            result.low = @min(result.low, point);
        }

        assert(result.high[0] >= result.low[0]);

        return result;
    }

    pub fn grown(box: Box, margin: f32) Box {
        assert(margin >= 0);
        assert(box.high[0] >= box.low[0]);

        const step: Point = @splat(margin);

        return .{ .high = box.high + step, .low = box.low - step };
    }

    pub fn overlap(box: Box, other: *const Box) f32 {
        assert(box.high[0] >= box.low[0]);
        assert(other.high[0] >= other.low[0]);

        const extent = @max(@min(box.high, other.high) - @max(box.low, other.low), zero);
        const shared: f32 = extent[0] * extent[1];
        const sizes = box.size() * other.size();
        const union_area: f32 = sizes[0] + sizes[1] - shared;

        if (union_area <= 0) return 0;

        const result: f32 = shared / union_area;

        assert(result >= 0);
        assert(result <= 1 + 1e-6);

        return result;
    }
};

pub const Ramp = struct {
    high: f32,
    low: f32,

    pub fn at(ramp: Ramp, value: f32) f32 {
        assert(ramp.high > ramp.low);
        assert(!std.math.isNan(value));

        const offset: f32 = value - ramp.low;
        const span: f32 = ramp.high - ramp.low;
        const position = std.math.clamp(offset / span, 0, 1);
        const result = position * position * (3 - 2 * position);

        assert(result >= 0);
        assert(result <= 1);

        return result;
    }

    pub fn slope_max(ramp: Ramp) f32 {
        assert(ramp.high > ramp.low);
        assert(std.math.isFinite(ramp.low));

        return 1.5 / (ramp.high - ramp.low);
    }
};

pub const Polygon = struct {
    points: []const Point,

    pub fn distance_signed(polygon: Polygon, point: Point) f32 {
        assert(polygon.points.len >= 3);
        assert(polygon.points.len <= polygon_points_max);
        assert(std.math.isFinite(point[0]));
        assert(std.math.isFinite(point[1]));

        var distance_squared: f32 = std.math.floatMax(f32);
        var inside = false;
        var previous = polygon.points[polygon.points.len - 1];

        for (polygon.points) |current| {
            const segment: Segment = .{ .first = previous, .point = point, .second = current };

            distance_squared = @min(distance_squared, segment_distance_squared(&segment));

            const straddles = (previous[1] > point[1]) != (current[1] > point[1]);

            if (straddles) {
                const rise: f32 = point[1] - previous[1];
                const span: f32 = current[1] - previous[1];
                const crossing = previous[0] + rise / span * (current[0] - previous[0]);

                if (point[0] < crossing) inside = !inside;
            }

            previous = current;
        }

        const distance = @sqrt(distance_squared);

        assert(distance >= 0);

        return if (inside) distance else -distance;
    }
};

pub const Pair = struct {
    first: Point,
    second: Point,
};

pub const Segment = struct {
    first: Point,
    point: Point,
    second: Point,
};

pub const half: Point = @splat(0.5);
pub const polygon_points_max: u32 = 512;
pub const zero: Point = @splat(0);

pub fn norm(point: Point) f32 {
    assert(std.math.isFinite(point[0]));
    assert(std.math.isFinite(point[1]));

    const result = @sqrt(@reduce(.Add, point * point));

    assert(result >= 0);

    return result;
}

pub fn dot(pair: Pair) f32 {
    assert(std.math.isFinite(pair.first[0]));
    assert(std.math.isFinite(pair.second[0]));

    return @reduce(.Add, pair.first * pair.second);
}

pub fn cross(pair: Pair) f32 {
    assert(std.math.isFinite(pair.first[1]));
    assert(std.math.isFinite(pair.second[1]));

    return pair.first[0] * pair.second[1] - pair.first[1] * pair.second[0];
}

pub fn unit(point: Point) Point {
    assert(std.math.isFinite(point[0]));
    assert(std.math.isFinite(point[1]));

    const magnitude: f32 = norm(point);

    assert(magnitude > 0);

    const result = point * splat(1 / magnitude);

    assert(@abs(norm(result) - 1) < 1e-3);

    return result;
}

pub fn perpendicular(point: Point) Point {
    assert(std.math.isFinite(point[0]));
    assert(std.math.isFinite(point[1]));

    return .{ -point[1], point[0] };
}

pub fn splat(value: f32) Point {
    assert(std.math.isFinite(value));
    assert(!std.math.isNan(value));

    return @splat(value);
}

pub fn segment_distance_squared(segment: *const Segment) f32 {
    assert(std.math.isFinite(segment.point[0]));
    assert(std.math.isFinite(segment.first[0]));

    const edge = segment.second - segment.first;
    const offset = segment.point - segment.first;
    const edge_squared: f32 = @reduce(.Add, edge * edge);
    const projection: f32 = @reduce(.Add, offset * edge);
    const along: f32 = if (edge_squared > 0) projection / edge_squared else 0;
    const closest = segment.first + edge * splat(std.math.clamp(along, 0, 1));
    const gap = segment.point - closest;
    const result = @reduce(.Add, gap * gap);

    assert(result >= 0);

    return result;
}

const testing = std.testing;

fn square(side: f32) [4]Point {
    assert(side > 0);
    assert(std.math.isFinite(side));

    return .{ .{ 0, 0 }, .{ side, 0 }, .{ side, side }, .{ 0, side } };
}

test "the signed distance is positive inside a square and negative outside" {
    const points = square(10);
    const polygon: Polygon = .{ .points = &points };

    try testing.expectApproxEqAbs(@as(f32, 3), polygon.distance_signed(.{ 3, 5 }), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, 5), polygon.distance_signed(.{ 5, 5 }), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, -2), polygon.distance_signed(.{ 12, 5 }), 1e-5);
    try testing.expectApproxEqAbs(@as(f32, -5), polygon.distance_signed(.{ 13, 14 }), 1e-5);
}

test "the overlap of two boxes is their intersection over their union" {
    const first: Box = .{ .high = .{ 4, 4 }, .low = .{ 0, 0 } };
    const second: Box = .{ .high = .{ 6, 4 }, .low = .{ 2, 0 } };
    const apart: Box = .{ .high = .{ 9, 9 }, .low = .{ 8, 8 } };

    try testing.expectApproxEqAbs(@as(f32, 8.0 / 24.0), first.overlap(&second), 1e-6);
    try testing.expectEqual(@as(f32, 0), first.overlap(&apart));
    try testing.expectApproxEqAbs(@as(f32, 1), first.overlap(&first), 1e-6);
}

test "the ramp is a smoothstep with its steepest slope at the middle" {
    const ramp: Ramp = .{ .high = 3, .low = 1 };

    try testing.expectEqual(@as(f32, 0), ramp.at(0));
    try testing.expectEqual(@as(f32, 0.5), ramp.at(2));
    try testing.expectEqual(@as(f32, 1), ramp.at(4));

    const step: f32 = 1e-3;
    const rise: f32 = ramp.at(2 + step) - ramp.at(2 - step);
    const slope = rise / (2 * step);

    try testing.expectApproxEqAbs(ramp.slope_max(), slope, 1e-3);
}
