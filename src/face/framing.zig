const std = @import("std");

const engine = @import("../engine.zig");
const geometry = @import("geometry.zig");
const landmarks = @import("landmarks.zig");

const Landmarks = landmarks.Landmarks;
const Point = geometry.Point;
const assert = std.debug.assert;

pub const Affine = [6]f32;

pub const Framing = struct {
    scale: f32,
    shift: f32,
};

pub const source: Framing = .{ .scale = 2.3, .shift = -0.125 };
pub const driving: Framing = .{ .scale = 2.2, .shift = -0.1 };
pub const crop_side: u32 = 512;
pub const source_side: u32 = 256;
const mouth_right: u16 = 61;
const mouth_left: u16 = 291;

pub fn crop_of(marks: *const Landmarks, framing: Framing) Affine {
    assert(framing.scale > 0);
    assert(@abs(framing.shift) < 1);

    const points = &marks.points;
    const right = landmarks.eye_right;
    const left = landmarks.eye_left;
    const eye_right = (points[right.corner_inner] + points[right.corner_outer]) * geometry.half;
    const eye_left = (points[left.corner_inner] + points[left.corner_outer]) * geometry.half;
    const eyes = (eye_right + eye_left) * geometry.half;
    const mouth = (points[mouth_right] + points[mouth_left]) * geometry.half;
    const down = axis_of(mouth - eyes);
    const across: Point = .{ down[1], -down[0] };
    const extent = extent_of(marks, .{ .across = across, .down = down });
    const size = extent.high - extent.low;
    const side = @max(size[0], size[1]) * framing.scale;
    const middle = (extent.high + extent.low) * geometry.half;
    const offset = middle[1] + framing.shift * side;
    const center = across * @as(Point, @splat(middle[0])) + down * @as(Point, @splat(offset));
    const step = side / @as(f32, @floatFromInt(crop_side));
    const half_side: f32 = @as(f32, @floatFromInt(crop_side)) / 2;

    assert(side > 0);

    return .{
        across[0] * step,
        down[0] * step,
        center[0] - (across[0] + down[0]) * step * half_side,
        across[1] * step,
        down[1] * step,
        center[1] - (across[1] + down[1]) * step * half_side,
    };
}

fn axis_of(vector: Point) Point {
    assert(std.math.isFinite(vector[0]));
    assert(std.math.isFinite(vector[1]));

    const length: f32 = geometry.norm(vector);

    if (length <= 1e-3) return .{ 0, 1 };

    const scale = 1.0 / length;

    return vector * @as(Point, @splat(scale));
}

const Extent = struct {
    high: Point,
    low: Point,
};

const Axes = struct {
    across: Point,
    down: Point,
};

fn extent_of(marks: *const Landmarks, axes: Axes) Extent {
    assert(@abs(geometry.norm(axes.across) - 1) < 1e-3);
    assert(@abs(geometry.norm(axes.down) - 1) < 1e-3);

    var low: Point = @splat(std.math.floatMax(f32));
    var high: Point = @splat(-std.math.floatMax(f32));

    for (landmarks.face_oval) |index| {
        const projected = project(marks.points[index], axes);

        low = @min(low, projected);
        high = @max(high, projected);
    }

    var brow_top: f32 = std.math.floatMax(f32);

    for (landmarks.brow_left ++ landmarks.brow_right) |index| {
        brow_top = @min(brow_top, project(marks.points[index], axes)[1]);
    }

    low[1] = @max(low[1], brow_top);

    assert(high[0] > low[0]);
    assert(high[1] > low[1]);

    return .{ .high = high, .low = low };
}

fn project(point: Point, axes: Axes) Point {
    assert(std.math.isFinite(point[0]));
    assert(std.math.isFinite(point[1]));
    assert(std.math.isFinite(axes.across[0]));
    assert(std.math.isFinite(axes.down[1]));

    return .{
        geometry.dot(.{ .first = point, .second = axes.across }),
        geometry.dot(.{ .first = point, .second = axes.down }),
    };
}

pub fn mirrored(affine: *const Affine, width: u32) Affine {
    assert(width > 0);
    assert(std.math.isFinite(affine[0]));

    const last: f32 = @floatFromInt(width - 1);
    const grid_last: f32 = @floatFromInt(crop_side - 1);

    return .{
        affine[0],
        -affine[1],
        last - grid_last * affine[0] - affine[2],
        -affine[3],
        affine[4],
        grid_last * affine[3] + affine[5],
    };
}

pub fn inverse(affine: *const Affine) Affine {
    assert(std.math.isFinite(affine[0]));
    assert(std.math.isFinite(affine[4]));

    const determinant: f32 = affine[0] * affine[4] - affine[1] * affine[3];

    assert(@abs(determinant) > 1e-12);

    const scale = 1.0 / determinant;
    const row_first = [2]f32{ affine[4] * scale, -affine[1] * scale };
    const row_second = [2]f32{ -affine[3] * scale, affine[0] * scale };
    const shift_first = -(row_first[0] * affine[2] + row_first[1] * affine[5]);
    const shift_second = -(row_second[0] * affine[2] + row_second[1] * affine[5]);

    return .{ row_first[0], row_first[1], shift_first, row_second[0], row_second[1], shift_second };
}

pub fn apply(affine: *const Affine, point: Point) Point {
    assert(std.math.isFinite(point[0]));
    assert(std.math.isFinite(affine[0]));

    return .{
        affine[0] * point[0] + affine[1] * point[1] + affine[2],
        affine[3] * point[0] + affine[4] * point[1] + affine[5],
    };
}

pub const Sampling = struct {
    crop: Affine,
    height: u32,
    planes: []const f32,
    width: u32,
};

pub fn sample(sampling: *const Sampling, target: []f32) void {
    assert(target.len == 3 * source_side * source_side);
    assert(sampling.planes.len == 3 * @as(usize, sampling.width) * sampling.height);

    const plane = @as(usize, sampling.width) * sampling.height;
    const side_plane = source_side * source_side;

    for (0..side_plane) |pixel| {
        const column: f32 = @floatFromInt(pixel % source_side);
        const row: f32 = @floatFromInt(@divFloor(pixel, source_side));
        var sums: [3]f32 = @splat(0);

        for (0..4) |index| {
            const point: Point = .{
                2 * column + @as(f32, @floatFromInt(index & 1)),
                2 * row + @as(f32, @floatFromInt(index >> 1)),
            };

            const position = apply(&sampling.crop, point);
            const at = [2]f32{ position[0], position[1] };

            const extent: engine.motion.Plane = .{
                .height = sampling.height,
                .width = sampling.width,
            };

            const taps = engine.motion.bilinear_of(at, extent);

            for (&sums, 0..) |*sum, channel| {
                const values = sampling.planes[channel * plane ..][0..plane];

                for (taps.indices, taps.weights) |tap, weight| sum.* += weight * values[tap];
            }
        }

        for (sums, 0..) |sum, channel| target[channel * side_plane + pixel] = sum * 0.25;
    }
}

pub fn planes_pack(planes: []const f32, bytes: []u8, width: u32) void {
    assert(bytes.len % 4 == 0);
    assert(width % 2 == 0);

    const plane = @divExact(bytes.len, 2);

    assert(planes.len == 3 * plane);

    for (0..@divExact(plane, 2)) |pair| {
        const left = color_at(planes, 2 * pair);
        const right = color_at(planes, 2 * pair + 1);

        bytes[pair * 4 ..][0..4].* = engine.cpu.pack(&.{ .left = left, .right = right });
    }
}

fn color_at(planes: []const f32, pixel: usize) [3]f32 {
    assert(planes.len % 3 == 0);

    const plane = @divExact(planes.len, 3);

    assert(pixel < plane);

    return .{
        std.math.clamp(planes[pixel], 0, 1),
        std.math.clamp(planes[plane + pixel], 0, 1),
        std.math.clamp(planes[2 * plane + pixel], 0, 1),
    };
}

const testing = std.testing;

test "an affine and its inverse round-trip a point" {
    const affine: Affine = .{ 0.8, -0.3, 40, 0.25, 1.1, -12 };
    const back = inverse(&affine);
    const point: Point = .{ 123.5, 77.25 };
    const round = apply(&back, apply(&affine, point));

    try testing.expectApproxEqAbs(point[0], round[0], 1e-3);
    try testing.expectApproxEqAbs(point[1], round[1], 1e-3);
}

test "the mirrored crop of a mirrored frame is the original crop flipped left to right" {
    const width: u32 = 64;
    const height: u32 = 48;
    const plane = width * height;
    const side_plane = source_side * source_side;
    const allocator = testing.allocator;
    const planes = try allocator.alloc(f32, 3 * plane);
    defer allocator.free(planes);

    const flipped = try allocator.alloc(f32, 3 * plane);
    defer allocator.free(flipped);

    for (0..3) |channel| {
        for (0..height) |row| {
            for (0..width) |column| {
                const across: f32 = @floatFromInt(column);
                const down: f32 = @floatFromInt(row);
                const tint: f32 = @floatFromInt(channel);
                const value = @sin(0.3 * across + 0.17 * down + tint) + 0.01 * across * across;
                const at = channel * plane + row * width;

                planes[at + column] = value;
                flipped[at + width - 1 - column] = value;
            }
        }
    }

    const crop: Affine = .{ 0.05, 0.012, 10, -0.009, 0.05, 9 };
    const straight = try allocator.alloc(f32, 3 * side_plane);
    defer allocator.free(straight);

    const turned = try allocator.alloc(f32, 3 * side_plane);
    defer allocator.free(turned);

    sample(&.{ .crop = crop, .height = height, .planes = planes, .width = width }, straight);

    const mirror_crop = mirrored(&crop, width);

    sample(&.{ .crop = mirror_crop, .height = height, .planes = flipped, .width = width }, turned);

    for (0..3) |channel| {
        for (0..source_side) |row| {
            for (0..source_side) |column| {
                const first = channel * side_plane + row * source_side;
                const want = straight[first + source_side - 1 - column];

                try testing.expectApproxEqAbs(want, turned[first + column], 1e-4);
            }
        }
    }

    const twice = mirrored(&mirror_crop, width);

    for (crop, twice) |want, have| try testing.expectApproxEqAbs(want, have, 1e-4);
}

fn upright_marks() Landmarks {
    var marks: Landmarks = undefined;

    @memset(&marks.points, .{ 640, 360 });
    @memset(&marks.depths, 0);

    for (landmarks.face_oval, 0..) |index, step| {
        const angle = 2 * std.math.pi * @as(f32, @floatFromInt(step)) / landmarks.face_oval.len;

        marks.points[index] = .{ 640 + 100 * @cos(angle), 360 + 100 * @sin(angle) };
    }

    for (landmarks.brow_left ++ landmarks.brow_right) |index| marks.points[index] = .{ 640, 300 };

    marks.points[landmarks.eye_right.corner_inner] = .{ 620, 330 };
    marks.points[landmarks.eye_right.corner_outer] = .{ 600, 330 };
    marks.points[landmarks.eye_left.corner_inner] = .{ 660, 330 };
    marks.points[landmarks.eye_left.corner_outer] = .{ 680, 330 };
    marks.points[mouth_right] = .{ 610, 420 };
    marks.points[mouth_left] = .{ 670, 420 };

    return marks;
}

test "an upright face is cropped square around its oval, raised by the framing's shift" {
    const marks = upright_marks();
    const crop = crop_of(&marks, source);
    const middle = apply(&crop, .{ 256, 256 });
    const corner = apply(&crop, .{ 512, 512 });
    const origin = apply(&crop, .{ 0, 0 });

    try testing.expectApproxEqAbs(@as(f32, 640), middle[0], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 380 - 0.125 * 460), middle[1], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 460), corner[0] - origin[0], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 460), corner[1] - origin[1], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 0), crop[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0), crop[3], 1e-6);
}

test "rotating the face rotates its crop by the same angle about the same center" {
    const upright = upright_marks();
    const angle: f32 = 0.4;
    const center: Point = .{ 640, 360 };

    const rotation: Affine = .{
        @cos(angle),
        -@sin(angle),
        center[0] - @cos(angle) * center[0] + @sin(angle) * center[1],
        @sin(angle),
        @cos(angle),
        center[1] - @sin(angle) * center[0] - @cos(angle) * center[1],
    };

    var turned: Landmarks = upright;

    for (&turned.points, upright.points) |*point, original| point.* = apply(&rotation, original);

    const crop = crop_of(&upright, driving);
    const crop_turned = crop_of(&turned, driving);
    const probes = [_]Point{ .{ 0, 0 }, .{ 511, 0 }, .{ 256, 256 }, .{ 0, 511 }, .{ 400, 90 } };

    for (probes) |probe| {
        const want = apply(&rotation, apply(&crop, probe));
        const have = apply(&crop_turned, probe);

        try testing.expectApproxEqAbs(want[0], have[0], 1e-2);
        try testing.expectApproxEqAbs(want[1], have[1], 1e-2);
    }
}

test "sampling a flat frame inside the crop returns its color" {
    const width: u32 = 1280;
    const height: u32 = 720;
    const plane = width * height;
    const planes = try testing.allocator.alloc(f32, 3 * plane);
    defer testing.allocator.free(planes);

    var target: [3 * source_side * source_side]f32 = undefined;
    const colors = [3]f32{ 0.25, 0.5, 0.75 };

    for (colors, 0..) |color, channel| @memset(planes[channel * plane ..][0..plane], color);

    const marks = upright_marks();
    const side_plane = source_side * source_side;

    const sampling: Sampling = .{
        .crop = crop_of(&marks, source),
        .height = height,
        .planes = planes,
        .width = width,
    };

    sample(&sampling, &target);

    for (colors, 0..) |color, channel| {
        for (target[channel * side_plane ..][0..side_plane]) |value| {
            try testing.expectApproxEqAbs(color, value, 1e-5);
        }
    }
}
