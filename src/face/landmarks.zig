const std = @import("std");

const engine = @import("../engine.zig");
const geometry = @import("geometry.zig");

const Point = geometry.Point;
const assert = std.debug.assert;

pub const Landmarks = struct {
    depths: [count]f32,
    points: [count]Point,

    pub fn gather(landmarks: *const Landmarks, indices: []const u16, target: []Point) void {
        assert(indices.len == target.len);
        assert(indices.len <= geometry.polygon_points_max);

        for (target, indices) |*point, index| {
            point.* = landmarks.points[index];
        }
    }

    pub fn axis(landmarks: *const Landmarks) Point {
        assert(std.math.isFinite(landmarks.points[eye_right.corner_outer][0]));
        assert(std.math.isFinite(landmarks.points[eye_left.corner_outer][0]));

        const outer_right = landmarks.points[eye_right.corner_outer];
        const outer_left = landmarks.points[eye_left.corner_outer];

        return geometry.unit(outer_left - outer_right);
    }

    pub fn pose(landmarks: *const Landmarks) Pose {
        assert(std.math.isFinite(landmarks.depths[cheek_left]));
        assert(std.math.isFinite(landmarks.depths[chin]));

        const horizontal = landmarks.axis();
        const vertical = geometry.perpendicular(horizontal);
        const across = landmarks.points[cheek_left] - landmarks.points[cheek_right];
        const down = landmarks.points[chin] - landmarks.points[forehead];
        const yaw_depth = landmarks.depths[cheek_left] - landmarks.depths[cheek_right];
        const pitch_depth = landmarks.depths[chin] - landmarks.depths[forehead];
        const across_extent = geometry.dot(.{ .first = across, .second = horizontal });
        const down_extent = geometry.dot(.{ .first = down, .second = vertical });

        const result: Pose = .{
            .pitch = std.math.atan2(pitch_depth, down_extent),
            .yaw = std.math.atan2(yaw_depth, across_extent),
        };

        assert(@abs(result.yaw) <= std.math.pi);
        assert(@abs(result.pitch) <= std.math.pi);

        return result;
    }

    pub fn eye_shape(landmarks: *const Landmarks, eye: *const Eye) Shape {
        assert(eye.contour.len == eye_contour_count);
        assert(eye.iris_ring[0] < count);

        const points = &landmarks.points;
        const center = (points[eye.corner_inner] + points[eye.corner_outer]) * geometry.half;
        const width: f32 = geometry.norm(points[eye.corner_inner] - points[eye.corner_outer]);
        const gap: f32 = geometry.norm(points[eye.lid_upper] - points[eye.lid_lower]);
        var radius: f32 = 0;

        for (eye.iris_ring) |index| {
            radius += geometry.norm(points[index] - points[eye.iris_center]) * 0.25;
        }

        assert(width > 0);

        const openness: f32 = gap / width;

        return .{
            .center = center,
            .iris = points[eye.iris_center],
            .iris_radius = radius,
            .openness = openness,
            .width = width,
        };
    }

    pub fn up(landmarks: *const Landmarks) Point {
        assert(std.math.isFinite(landmarks.points[chin][0]));
        assert(std.math.isFinite(landmarks.points[forehead][0]));

        const across = geometry.perpendicular(landmarks.axis());
        const down = landmarks.points[chin] - landmarks.points[forehead];
        const downward = geometry.dot(.{ .first = across, .second = down }) > 0;
        const result = if (downward) -across else across;

        assert(@abs(geometry.norm(result) - 1) < 1e-3);

        return result;
    }
};

pub const Pose = struct {
    pitch: f32,
    yaw: f32,
};

pub const Shape = struct {
    center: Point,
    iris: Point,
    iris_radius: f32,
    openness: f32,
    width: f32,
};

pub const Eye = struct {
    contour: []const u16,
    corner_inner: u16,
    corner_outer: u16,
    iris_center: u16,
    iris_ring: [4]u16,
    lid_lower: u16,
    lid_upper: u16,
};

pub const count: u32 = engine.Mesh.landmark_count;
pub const eye_contour_count: u32 = 16;

pub const eye_right: Eye = .{
    .contour = &.{ 33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7 },
    .corner_inner = 133,
    .corner_outer = 33,
    .iris_center = 468,
    .iris_ring = .{ 469, 470, 471, 472 },
    .lid_lower = 145,
    .lid_upper = 159,
};

pub const eye_left: Eye = .{
    .contour = &.{ 362, 398, 384, 385, 386, 387, 388, 466, 263, 249, 390, 373, 374, 380, 381, 382 },
    .corner_inner = 362,
    .corner_outer = 263,
    .iris_center = 473,
    .iris_ring = .{ 474, 475, 476, 477 },
    .lid_lower = 374,
    .lid_upper = 386,
};

pub const eyes = [2]*const Eye{ &eye_right, &eye_left };

pub const brow_left = [_]u16{ 276, 283, 282, 295, 285, 336, 296, 334, 293, 300 };
pub const brow_right = [_]u16{ 46, 53, 52, 65, 55, 107, 66, 105, 63, 70 };

pub const face_oval = [_]u16{
    10,  338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58,  132, 93,  234, 127, 162, 21,  54,  103, 67,  109,
};

pub const lips = [_]u16{
    61,  185, 40,  39,  37,  0,  267, 269, 270, 409,
    291, 375, 321, 405, 314, 17, 84,  181, 91,  146,
};

pub const lips_inner = [_]u16{
    78,  191, 80,  81,  82,  13, 312, 311, 310, 415,
    308, 324, 318, 402, 317, 14, 87,  178, 88,  95,
};

pub const cheek_left: u16 = 454;
pub const cheek_right: u16 = 234;
pub const chin: u16 = 152;
pub const forehead: u16 = 10;

comptime {
    assert(eye_right.contour.len == eye_contour_count);
    assert(eye_left.contour.len == eye_contour_count);
    assert(face_oval.len <= geometry.polygon_points_max);
    assert(eye_left.iris_ring[3] < count);
}

const face_parity = @import("../testing/face_parity.zig");
const testing = std.testing;

fn polygon_contains(landmarks: *const Landmarks, indices: []const u16, point: Point) bool {
    assert(indices.len >= 3);
    assert(indices.len <= 64);
    assert(std.math.isFinite(point[0]));
    assert(std.math.isFinite(landmarks.points[indices[0]][0]));

    var storage: [64]Point = undefined;
    const points = storage[0..indices.len];

    landmarks.gather(indices, points);

    const polygon: geometry.Polygon = .{ .points = points };

    return polygon.distance_signed(point) > 0;
}

test "each iris of the recorded mesh lies inside its own eye and not the other" {
    const landmarks = face_parity.mesh_landmarks();
    const right = landmarks.points[eye_right.iris_center];
    const left = landmarks.points[eye_left.iris_center];

    try testing.expect(polygon_contains(&landmarks, eye_right.contour, right));
    try testing.expect(polygon_contains(&landmarks, eye_left.contour, left));
    try testing.expect(!polygon_contains(&landmarks, eye_right.contour, left));
    try testing.expect(!polygon_contains(&landmarks, eye_left.contour, right));
}

test "the feature outlines of the recorded mesh enclose their cores inside the face oval" {
    const landmarks = face_parity.mesh_landmarks();
    const points = &landmarks.points;

    const Core = struct {
        feature: []const u16,
        point: Point,
    };

    const cores = [_]Core{
        .{ .feature = eye_right.contour, .point = centroid(&landmarks, eye_right.contour) },
        .{ .feature = eye_left.contour, .point = centroid(&landmarks, eye_left.contour) },
        .{ .feature = &lips, .point = centroid(&landmarks, &lips) },
        .{ .feature = &brow_right, .point = (points[52] + points[105]) * geometry.half },
        .{ .feature = &brow_left, .point = (points[282] + points[334]) * geometry.half },
    };

    for (cores) |core| {
        try testing.expect(polygon_contains(&landmarks, core.feature, core.point));
        try testing.expect(polygon_contains(&landmarks, &face_oval, core.point));
    }

    try testing.expect(points[brow_right[0]][1] < points[eye_right.corner_outer][1]);
    try testing.expect(points[lips[0]][1] > points[eye_right.corner_outer][1]);
}

fn centroid(landmarks: *const Landmarks, indices: []const u16) Point {
    assert(indices.len > 0);
    assert(indices.len <= geometry.polygon_points_max);

    var sum: Point = geometry.zero;

    for (indices) |index| {
        sum += landmarks.points[index];
    }

    const share: f32 = @floatFromInt(indices.len);

    return sum * geometry.splat(1 / share);
}

test "the recorded mesh has open eyes, a frontal pose, and irises of a human size" {
    const landmarks = face_parity.mesh_landmarks();
    const head = landmarks.pose();

    try testing.expect(@abs(head.yaw) < std.math.degreesToRadians(5));
    try testing.expect(@abs(head.pitch) < std.math.degreesToRadians(15));

    for (eyes) |eye| {
        const shape = landmarks.eye_shape(eye);

        try testing.expect(shape.openness > 0.25);
        try testing.expect(shape.iris_radius > 0.15 * shape.width);
        try testing.expect(shape.iris_radius < 0.3 * shape.width);
    }
}

test "the pose of a rotated synthetic head recovers its yaw and pitch" {
    var landmarks: Landmarks = undefined;
    const yaw: f32 = std.math.degreesToRadians(20);
    const pitch: f32 = std.math.degreesToRadians(-12);

    const marks = [_]u16{
        eye_right.corner_outer,
        eye_left.corner_outer,
        cheek_right,
        cheek_left,
        forehead,
        chin,
    };

    const heads = [_][3]f32{
        .{ -45, -10, 30 },
        .{ 45, -10, 30 },
        .{ -75, 5, 60 },
        .{ 75, 5, 60 },
        .{ 0, -95, 25 },
        .{ 0, 95, 25 },
    };

    for (marks, heads) |index, head| {
        const turned = [3]f32{
            head[0] * @cos(yaw) - head[2] * @sin(yaw),
            head[1],
            head[0] * @sin(yaw) + head[2] * @cos(yaw),
        };

        const tilted = [3]f32{
            turned[0],
            turned[1] * @cos(pitch) - turned[2] * @sin(pitch),
            turned[1] * @sin(pitch) + turned[2] * @cos(pitch),
        };

        landmarks.points[index] = .{ tilted[0] + 300, tilted[1] + 200 };
        landmarks.depths[index] = tilted[2];
    }

    const result = landmarks.pose();

    try testing.expectApproxEqAbs(yaw, result.yaw, std.math.degreesToRadians(2.5));
    try testing.expectApproxEqAbs(pitch, result.pitch, std.math.degreesToRadians(2.5));
}
