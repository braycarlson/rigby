const std = @import("std");

const cpu = @import("cpu.zig");

const assert = std.debug.assert;

pub const Points = [point_values]f32;

pub const Pose = struct {
    canonical: Points,
    expression: Points,
    rotation: [9]f32,
    scale: f32,
    shift: [3]f32,
};

pub const Extent = struct {
    depth: u32,
    height: u32,
    width: u32,

    pub fn size(extent: Extent) u32 {
        assert(extent.depth > 1);
        assert(extent.height > 1);
        assert(extent.width > 1);

        return extent.depth * extent.height * extent.width;
    }
};

pub const Voxel = struct {
    column: u32,
    depth: u32,
    row: u32,
};

pub const Corners = struct {
    indices: [8]u32,
    weights: [8]f32,
};

pub const heads = struct {
    pub const canonical: u32 = 0;
    pub const count: u32 = 328;
    pub const expression: u32 = 265;
    pub const pitch: u32 = 64;
    pub const roll: u32 = 196;
    pub const scale: u32 = 63;
    pub const shift: u32 = 262;
    pub const yaw: u32 = 130;
};

pub const state = struct {
    pub const capture: u32 = 278;
    pub const count: u32 = 344;
    pub const driven: u32 = 281;
    pub const hold: u32 = 279;
    pub const reference: u32 = 139;
    pub const reference_present: u32 = 280;
    pub const source: u32 = 0;
};

pub const pose_values: u32 = 2 * point_values + 9 + 1 + 3;
pub const bin_count: u32 = 66;
pub const kinematics_count: u32 = 2 * point_values;
pub const keypoint_count: u32 = 21;
pub const mask_channels: u32 = std.mem.alignForward(u32, motion_count, 4);
pub const motion_count: u32 = keypoint_count + 1;
pub const motion_channels: u32 = 5 * motion_count;
pub const point_values: u32 = 3 * keypoint_count;
pub const stitch_count: u32 = point_values + 2;
pub const variance: f32 = 0.01;
const degrees_scale: f32 = 3;
const feather_divisor: f32 = 32;
const degrees_offset: f32 = 97.5;

comptime {
    assert(heads.canonical + point_values == heads.scale);
    assert(heads.scale + 1 == heads.pitch);
    assert(heads.pitch + bin_count == heads.yaw);
    assert(heads.yaw + bin_count == heads.roll);
    assert(heads.roll + bin_count == heads.shift);
    assert(heads.shift + 3 == heads.expression);
    assert(heads.expression + point_values == heads.count);
    assert(state.source + pose_values == state.reference);
    assert(state.reference + pose_values == state.capture);
    assert(state.capture + 1 == state.hold);
    assert(state.hold + 1 == state.reference_present);
    assert(state.reference_present + 1 == state.driven);
    assert(state.driven + point_values == state.count);
}

pub fn pose_of(values: *const [heads.count]f32) Pose {
    assert(values.len == heads.count);
    assert(!std.math.isNan(values[heads.scale]));

    const pitch = degrees_of(values[heads.pitch..][0..bin_count]);
    const yaw = degrees_of(values[heads.yaw..][0..bin_count]);
    const roll = degrees_of(values[heads.roll..][0..bin_count]);

    return .{
        .canonical = values[heads.canonical..][0..point_values].*,
        .expression = values[heads.expression..][0..point_values].*,
        .rotation = rotation_of(.{ pitch, yaw, roll }),
        .scale = values[heads.scale],
        .shift = values[heads.shift..][0..3].*,
    };
}

pub fn degrees_of(bins: *const [bin_count]f32) f32 {
    assert(bins.len == bin_count);
    assert(!std.math.isNan(bins[0]));

    var largest = bins[0];

    for (bins[1..]) |value| largest = @max(largest, value);

    var total: f32 = 0;
    var weighted: f32 = 0;

    for (bins, 0..) |value, index| {
        const weight = exponential(value - largest);

        total += weight;
        weighted += weight * @as(f32, @floatFromInt(index));
    }

    assert(total >= 1);

    return weighted / total * degrees_scale - degrees_offset;
}

pub fn rotation_of(angles: [3]f32) [9]f32 {
    assert(@abs(angles[0]) <= 180);
    assert(@abs(angles[1]) <= 180);

    const radians = std.math.pi / 180.0;
    const pitch_sine = sine(angles[0] * radians);
    const pitch_cosine = cosine(angles[0] * radians);
    const yaw_sine = sine(angles[1] * radians);
    const yaw_cosine = cosine(angles[1] * radians);
    const roll_sine = sine(angles[2] * radians);
    const roll_cosine = cosine(angles[2] * radians);

    const product = [9]f32{
        roll_cosine * yaw_cosine,
        roll_cosine * yaw_sine * pitch_sine - roll_sine * pitch_cosine,
        roll_cosine * yaw_sine * pitch_cosine + roll_sine * pitch_sine,
        roll_sine * yaw_cosine,
        roll_sine * yaw_sine * pitch_sine + roll_cosine * pitch_cosine,
        roll_sine * yaw_sine * pitch_cosine - roll_cosine * pitch_sine,
        -yaw_sine,
        yaw_cosine * pitch_sine,
        yaw_cosine * pitch_cosine,
    };

    return transpose(&product);
}

fn transpose(matrix: *const [9]f32) [9]f32 {
    assert(matrix.len == 9);
    assert(!std.math.isNan(matrix[0]));

    return .{
        matrix[0], matrix[3], matrix[6],
        matrix[1], matrix[4], matrix[7],
        matrix[2], matrix[5], matrix[8],
    };
}

const Factors = struct {
    left: [9]f32,
    right: [9]f32,
};

fn multiply(factors: *const Factors) [9]f32 {
    assert(!std.math.isNan(factors.left[0]));
    assert(!std.math.isNan(factors.right[0]));

    var result: [9]f32 = undefined;

    for (0..3) |row| {
        for (0..3) |column| {
            var sum: f32 = 0;

            for (0..3) |inner| {
                sum += factors.left[row * 3 + inner] * factors.right[inner * 3 + column];
            }

            result[row * 3 + column] = sum;
        }
    }

    return result;
}

pub fn transformed(pose: *const Pose) Points {
    assert(!std.math.isNan(pose.scale));
    assert(pose.canonical.len == point_values);

    return placed(&.{
        .canonical = &pose.canonical,
        .expression = &pose.expression,
        .rotation = pose.rotation,
        .scale = pose.scale,
        .shift = .{ pose.shift[0], pose.shift[1], 0 },
    });
}

const Arrangement = struct {
    canonical: *const Points,
    expression: *const Points,
    rotation: [9]f32,
    scale: f32,
    shift: [3]f32,
};

fn placed(arrangement: *const Arrangement) Points {
    assert(arrangement.canonical.len == point_values);
    assert(!std.math.isNan(arrangement.scale));
    assert(!std.math.isNan(arrangement.rotation[0]));

    var result: Points = undefined;

    for (0..keypoint_count) |point| {
        const source = arrangement.canonical[point * 3 ..][0..3];

        for (0..3) |axis| {
            var sum = arrangement.expression[point * 3 + axis];

            for (0..3) |inner| sum += source[inner] * arrangement.rotation[inner * 3 + axis];

            result[point * 3 + axis] = arrangement.scale * sum + arrangement.shift[axis];
        }
    }

    return result;
}

pub const Motion = struct {
    driving: *const Pose,
    reference: *const Pose,
    source: *const Pose,
};

pub fn driven(motion: *const Motion) Points {
    assert(motion.reference.scale != 0);
    assert(!std.math.isNan(motion.driving.scale));
    assert(!std.math.isNan(motion.source.scale));

    const source = motion.source;
    const reference = motion.reference;
    const driving = motion.driving;
    const back = transpose(&reference.rotation);
    const driving_scale: f32 = driving.scale;
    const reference_scale: f32 = reference.scale;
    const growth = driving_scale / reference_scale;
    const relative = multiply(&.{ .left = driving.rotation, .right = back });
    const rotation = multiply(&.{ .left = relative, .right = source.rotation });
    var expression: Points = undefined;

    for (&expression, 0..) |*value, index| {
        const change = driving.expression[index] - reference.expression[index];

        value.* = source.expression[index] + change;
    }

    return placed(&.{
        .canonical = &source.canonical,
        .expression = &expression,
        .rotation = rotation,
        .scale = source.scale * growth,
        .shift = .{
            source.shift[0] + (driving.shift[0] - reference.shift[0]),
            source.shift[1] + (driving.shift[1] - reference.shift[1]),
            0,
        },
    });
}

pub fn stitched(points: *const Points, delta: *const [stitch_count]f32) Points {
    assert(points.len == point_values);
    assert(delta.len == stitch_count);

    var result: Points = undefined;

    for (0..keypoint_count) |point| {
        for (0..3) |axis| {
            const index = point * 3 + axis;
            const shift = if (axis < 2) delta[point_values + axis] else 0;

            result[index] = points[index] + delta[index] + shift;
        }
    }

    return result;
}

pub fn pose_store(pose: *const Pose, target: *[pose_values]f32) void {
    assert(target.len == pose_values);
    assert(!std.math.isNan(pose.scale));

    target[0..point_values].* = pose.canonical;
    target[point_values..][0..9].* = pose.rotation;
    target[point_values + 9 ..][0..point_values].* = pose.expression;
    target[2 * point_values + 9] = pose.scale;
    target[2 * point_values + 10 ..][0..3].* = pose.shift;
}

pub fn pose_load(source: *const [pose_values]f32) Pose {
    assert(source.len == pose_values);
    assert(!std.math.isNan(source[2 * point_values + 9]));

    return .{
        .canonical = source[0..point_values].*,
        .expression = source[point_values + 9 ..][0..point_values].*,
        .rotation = source[point_values..][0..9].*,
        .scale = source[2 * point_values + 9],
        .shift = source[2 * point_values + 10 ..][0..3].*,
    };
}

pub const Step = struct {
    count: u32,
    index: u32,
};

pub fn coordinate(step: Step) f32 {
    assert(step.count > 1);
    assert(step.index < step.count);

    const position: f32 = @floatFromInt(step.index);
    const last: f32 = @floatFromInt(step.count - 1);
    const result = 2 * (position / last) - 1;

    assert(@abs(result) <= 1);

    return result;
}

pub fn grid_of(voxel: Voxel, extent: Extent) [3]f32 {
    assert(voxel.depth < extent.depth);
    assert(voxel.row < extent.height);

    return .{
        coordinate(.{ .count = extent.width, .index = voxel.column }),
        coordinate(.{ .count = extent.height, .index = voxel.row }),
        coordinate(.{ .count = extent.depth, .index = voxel.depth }),
    };
}

pub const Heat = struct {
    driving: [3]f32,
    grid: [3]f32,
    source: [3]f32,
};

pub fn heat_of(heat: *const Heat) f32 {
    assert(!std.math.isNan(heat.grid[0]));
    assert(!std.math.isNan(heat.driving[0]));
    assert(!std.math.isNan(heat.source[0]));

    var near: f32 = 0;
    var far: f32 = 0;

    for (0..3) |axis| {
        const toward_driving = heat.grid[axis] - heat.driving[axis];
        const toward_source = heat.grid[axis] - heat.source[axis];

        near += toward_driving * toward_driving;
        far += toward_source * toward_source;
    }

    const result = exponential(-0.5 * near / variance) - exponential(-0.5 * far / variance);

    assert(@abs(result) <= 1);

    return result;
}

pub fn corners_of(position: [3]f32, extent: Extent) Corners {
    assert(extent.depth > 1);
    assert(extent.width > 1);
    assert(!std.math.isNan(position[0]));

    const sizes = [3]u32{ extent.width, extent.height, extent.depth };
    var lows: [3]i32 = undefined;
    var fractions: [3]f32 = undefined;

    for (0..3) |axis| {
        const span: f32 = @floatFromInt(sizes[axis]);
        const clamped = std.math.clamp(position[axis], -4, 4);
        const pixel = ((clamped + 1) * span - 1) * 0.5;
        const floor = @floor(pixel);

        lows[axis] = @intFromFloat(floor);
        fractions[axis] = pixel - floor;
    }

    var corners: Corners = undefined;

    for (0..8) |corner| {
        var weight: f32 = 1;
        var index: i64 = 0;
        var inside = true;

        for (0..3) |order| {
            const axis = 2 - order;
            const high = (corner >> @intCast(axis)) & 1 == 1;
            const at = lows[axis] + @intFromBool(high);
            const size: i32 = @intCast(sizes[axis]);

            weight *= if (high) fractions[axis] else 1 - fractions[axis];
            inside = inside and at >= 0 and at < size;
            index = index * size + std.math.clamp(at, 0, size - 1);
        }

        corners.indices[corner] = @intCast(index);
        corners.weights[corner] = if (inside) weight else 0;
    }

    return corners;
}

pub fn exponential(value: f32) f32 {
    assert(!std.math.isNan(value));

    const result: [1]f32 = cpu.exponential(1, @splat(value));

    assert(result[0] >= 0);

    return result[0];
}

pub fn sine(radians: f32) f32 {
    assert(@abs(radians) <= std.math.pi);

    const square = radians * radians;
    var series: f32 = -1.0 / 39916800.0;

    series = series * square + 1.0 / 362880.0;
    series = series * square - 1.0 / 5040.0;
    series = series * square + 1.0 / 120.0;
    series = series * square - 1.0 / 6.0;
    series = series * square + 1.0;

    const result = radians * series;

    assert(@abs(result) <= 1.0001);

    return result;
}

pub fn cosine(radians: f32) f32 {
    assert(@abs(radians) <= std.math.pi);

    const square = radians * radians;
    var series: f32 = 1.0 / 479001600.0;

    series = series * square - 1.0 / 3628800.0;
    series = series * square + 1.0 / 40320.0;
    series = series * square - 1.0 / 720.0;
    series = series * square + 1.0 / 24.0;
    series = series * square - 0.5;
    series = series * square + 1.0;

    assert(@abs(series) <= 1);

    return series;
}

pub const Bilinear = struct {
    indices: [4]u32,
    weights: [4]f32,
};

pub const Plane = struct {
    height: u32,
    width: u32,
};

pub fn bilinear_of(position: [2]f32, plane: Plane) Bilinear {
    assert(plane.width > 0);
    assert(plane.height > 0);
    assert(!std.math.isNan(position[0]));

    const sizes = [2]i32{ @intCast(plane.width), @intCast(plane.height) };
    var lows: [2]i32 = undefined;
    var fractions: [2]f32 = undefined;

    for (0..2) |axis| {
        const extent: f32 = @floatFromInt(sizes[axis]);
        const clamped = std.math.clamp(position[axis], -2, extent + 1);
        const floor = @floor(clamped);

        lows[axis] = @intFromFloat(floor);
        fractions[axis] = clamped - floor;
    }

    var result: Bilinear = undefined;

    for (0..4) |corner| {
        const column = lows[0] + @as(i32, @intCast(corner & 1));
        const row = lows[1] + @as(i32, @intCast(corner >> 1));
        const inside = column >= 0 and column < sizes[0] and row >= 0 and row < sizes[1];
        const weight_x = if (corner & 1 == 1) fractions[0] else 1 - fractions[0];
        const weight_y = if (corner >> 1 == 1) fractions[1] else 1 - fractions[1];
        const clamped_column = std.math.clamp(column, 0, sizes[0] - 1);
        const clamped_row = std.math.clamp(row, 0, sizes[1] - 1);

        result.indices[corner] = @intCast(clamped_row * sizes[0] + clamped_column);
        result.weights[corner] = if (inside) weight_x * weight_y else 0;
    }

    return result;
}

pub fn affine_apply(matrix: *const [6]f32, point: [2]f32) [2]f32 {
    assert(!std.math.isNan(matrix[0]));
    assert(!std.math.isNan(point[0]));

    return .{
        matrix[0] * point[0] + matrix[1] * point[1] + matrix[2],
        matrix[3] * point[0] + matrix[4] * point[1] + matrix[5],
    };
}

pub fn feather_of(position: [2]f32, side: u32) f32 {
    assert(side > 0);
    assert(!std.math.isNan(position[0]));

    const last: f32 = @floatFromInt(side - 1);
    const width: f32 = @as(f32, @floatFromInt(side)) / feather_divisor;
    const near = @min(@min(position[0], last - position[0]), @min(position[1], last - position[1]));
    const ramp = std.math.clamp(near / width, 0, 1);
    const result = ramp * ramp * (3 - 2 * ramp);

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

pub const Sampled = struct {
    heat: f32,
    position: [3]f32,
};

pub fn motion_values(grid: [3]f32, kinematics: *const [kinematics_count]f32, point: u32) Sampled {
    assert(point < motion_count);
    assert(!std.math.isNan(grid[0]));

    if (point == 0) return .{ .heat = 0, .position = grid };

    const source = kinematics[(point - 1) * 3 ..][0..3].*;
    const driving = kinematics[point_values + (point - 1) * 3 ..][0..3].*;

    return .{
        .heat = heat_of(&.{ .driving = driving, .grid = grid, .source = source }),
        .position = .{
            grid[0] + (source[0] - driving[0]),
            grid[1] + (source[1] - driving[1]),
            grid[2] + (source[2] - driving[2]),
        },
    };
}

pub fn field_of(
    grid: [3]f32,
    kinematics: *const [kinematics_count]f32,
    logits: *const [motion_count]f32,
) [3]f32 {
    assert(logits.len == motion_count);
    assert(!std.math.isNan(logits[0]));
    assert(!std.math.isNan(grid[0]));

    var largest = logits[0];

    for (logits[1..]) |value| largest = @max(largest, value);

    var weights: [motion_count]f32 = undefined;
    var total: f32 = 0;

    for (&weights, logits) |*weight, value| {
        weight.* = exponential(value - largest);
        total += weight.*;
    }

    assert(total >= 1);

    var result: [3]f32 = @splat(0);

    for (weights, 0..) |weight, point| {
        const position = motion_values(grid, kinematics, @intCast(point)).position;

        for (0..3) |axis| result[axis] += weight / total * position[axis];
    }

    return result;
}

pub fn source_apply(
    values: *const [heads.count]f32,
    target: *[state.count]f32,
    kinematics: *[kinematics_count]f32,
) void {
    assert(values.len == heads.count);
    assert(target.len == state.count);

    const pose = pose_of(values);
    const points = transformed(&pose);

    pose_store(&pose, target[state.source..][0..pose_values]);

    kinematics[0..point_values].* = points;
    kinematics[point_values..][0..point_values].* = points;
    target[state.driven..][0..point_values].* = points;
    target[state.reference_present] = 0;
}

pub fn drive_apply(
    values: *const [heads.count]f32,
    target: *[state.count]f32,
    kinematics: *const [kinematics_count]f32,
    stitch: *[kinematics_count]f32,
) void {
    assert(values.len == heads.count);
    assert(target.len == state.count);

    const pose = pose_of(values);

    if (target[state.capture] >= 0.5) {
        pose_store(&pose, target[state.reference..][0..pose_values]);
        target[state.reference_present] = 1;
    }

    const present = target[state.reference_present] >= 0.5;

    if (present) {
        const held = target[state.hold] >= 0.5;

        if (!held) {
            const source = pose_load(target[state.source..][0..pose_values]);
            const reference = pose_load(target[state.reference..][0..pose_values]);

            const motion: Motion = .{
                .driving = &pose,
                .reference = &reference,
                .source = &source,
            };

            target[state.driven..][0..point_values].* = driven(&motion);
        }
    }

    stitch[0..point_values].* = kinematics[0..point_values].*;
    stitch[point_values..][0..point_values].* = target[state.driven..][0..point_values].*;
}

pub fn stitch_apply(
    delta: *const [stitch_count]f32,
    target: *const [state.count]f32,
    kinematics: *[kinematics_count]f32,
) void {
    assert(delta.len == stitch_count);
    assert(target.len == state.count);

    const points = target[state.driven..][0..point_values];

    kinematics[point_values..][0..point_values].* = stitched(points, delta);
}

const testing = std.testing;

test "the series sine and cosine match the library within a millionth over a head's range" {
    for (0..361) |step| {
        const angle = (@as(f32, @floatFromInt(step)) - 180) / 180 * 1.75;

        try testing.expectApproxEqAbs(@sin(angle), sine(angle), 1e-6);
        try testing.expectApproxEqAbs(@cos(angle), cosine(angle), 1e-6);
    }
}

test "a rotation is orthonormal and undoes itself through its transpose" {
    const rotation = rotation_of(.{ 12.5, -30, 7 });
    const identity = multiply(&.{ .left = rotation, .right = transpose(&rotation) });

    for (identity, 0..) |value, index| {
        const expected: f32 = if (index % 4 == 0) 1 else 0;

        try testing.expectApproxEqAbs(expected, value, 1e-5);
    }
}

test "driving with the reference itself reproduces the source keypoints" {
    var values: [heads.count]f32 = undefined;

    for (&values, 0..) |*value, index| value.* = @sin(@as(f32, @floatFromInt(index)) * 0.37);

    values[heads.scale] = 1.3;

    const source = pose_of(&values);

    for (&values, 0..) |*value, index| value.* = @cos(@as(f32, @floatFromInt(index)) * 0.23);

    values[heads.scale] = 0.8;

    const reference = pose_of(&values);
    const expected = transformed(&source);
    const actual = driven(&.{ .driving = &reference, .reference = &reference, .source = &source });

    for (expected, actual) |want, have| try testing.expectApproxEqAbs(want, have, 1e-5);
}

test "trilinear corners weigh to one inside the volume and drop outside it" {
    const extent: Extent = .{ .depth = 4, .height = 5, .width = 6 };
    const inside = corners_of(.{ 0.1, -0.3, 0.2 }, extent);
    var total: f32 = 0;

    for (inside.weights) |weight| total += weight;

    try testing.expectApproxEqAbs(@as(f32, 1), total, 1e-6);

    const outside = corners_of(.{ 3, 0, 0 }, extent);

    for (outside.weights) |weight| try testing.expectEqual(@as(f32, 0), weight);
}
