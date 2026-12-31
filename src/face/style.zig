const std = @import("std");

const engine = @import("../engine.zig");
const frame = @import("frame.zig");
const geometry = @import("geometry.zig");
const landmarks = @import("landmarks.zig");
const Overlay = @import("../overlay.zig");

const Landmarks = landmarks.Landmarks;
const Point = geometry.Point;
const Shape = Overlay.Shape;
const assert = std.debug.assert;

const Style = @This();

glasses: Glasses,
hat: Hat,
lips: ?[3]u8,

pub const Glasses = enum(u8) {
    none = 0,
    round = 1,
    square = 2,
    sunglasses = 3,
};

pub const Hat = enum(u8) {
    beanie = 0,
    crown = 1,
    none = 2,
    party = 3,
};

const Eye = struct {
    depth: f32,
    point: Point,
};

pub const Head = struct {
    crown: Overlay.Placement,
    eyes: Overlay.Placement,
};

const Tint = struct {
    chroma: [2]f32,
    feather: f32,
    inner: []const Point,
    outer: []const Point,
};

pub const none: Style = .{ .glasses = .none, .hat = .none, .lips = null };
const band_ink = [3]u8{ 0xd9, 0xa9, 0x1a };
const cuff_ink = [3]u8{ 0xb2, 0x3a, 0x48 };
const dot_ink = [3]u8{ 0xff, 0xd1, 0x66 };
const frame_ink = [3]u8{ 0x1c, 0x1c, 0x1e };
const glare_ink = [3]u8{ 0xff, 0xff, 0xff };
const gold_ink = [3]u8{ 0xf4, 0xc4, 0x30 };
const knit_ink = [3]u8{ 0xd1, 0x49, 0x5b };
const lens_ink = [3]u8{ 0xd6, 0xe6, 0xf0 };
const lens_round: Overlay.Circle = .{ .center = .{ 0.5, 0.04 }, .radius = 0.36, .stroke = 0 };
const lips_feather: f32 = 0.04;
const lips_opacity: f32 = 0.65;
const party_ink = [3]u8{ 0xef, 0x47, 0x6f };
const pearl_ink = [3]u8{ 0xff, 0xf3, 0xd6 };
const rib_ink = [3]u8{ 0x96, 0x30, 0x3d };
const rim_round: Overlay.Circle = .{ .center = .{ 0.5, 0.04 }, .radius = 0.36, .stroke = 0.045 };
const ruby_ink = [3]u8{ 0xe6, 0x39, 0x46 };
const sapphire_ink = [3]u8{ 0x1d, 0x70, 0xb8 };
const shade_ink = [3]u8{ 0x16, 0x18, 0x1b };
const span_min: f32 = 8;
const squash_min: f32 = 0.3;
const wool_ink = [3]u8{ 0xf4, 0xef, 0xe6 };

const arm_round: Overlay.Segment = .{
    .first = .{ 0.86, -0.02 },
    .radius = 0.024,
    .second = .{ 1.06, -0.06 },
};

const bridge_round: Overlay.Segment = .{
    .first = .{ 0.14, -0.02 },
    .radius = 0.022,
    .second = .{ 0, -0.075 },
};

const glasses_round = mirrored(&.{
    .{ .color = lens_ink, .form = .{ .circle = lens_round }, .opacity = 0.1 },
    .{ .color = frame_ink, .form = .{ .circle = rim_round }, .opacity = 1 },
    .{ .color = frame_ink, .form = .{ .segment = arm_round }, .opacity = 1 },
    .{ .color = frame_ink, .form = .{ .segment = bridge_round }, .opacity = 1 },
});

const lens_square: Overlay.Box = .{
    .center = .{ 0.5, 0.03 },
    .half = .{ 0.37, 0.25 },
    .radius = 0.1,
    .stroke = 0,
};

const rim_square: Overlay.Box = .{
    .center = lens_square.center,
    .half = lens_square.half,
    .radius = lens_square.radius,
    .stroke = 0.07,
};

const arm_square: Overlay.Segment = .{
    .first = .{ 0.87, -0.1 },
    .radius = 0.035,
    .second = .{ 1.07, -0.12 },
};

const bridge_square: Overlay.Segment = .{
    .first = .{ 0.13, -0.08 },
    .radius = 0.035,
    .second = .{ 0, -0.09 },
};

const glasses_square = mirrored(&.{
    .{ .color = lens_ink, .form = .{ .box = lens_square }, .opacity = 0.1 },
    .{ .color = frame_ink, .form = .{ .box = rim_square }, .opacity = 1 },
    .{ .color = frame_ink, .form = .{ .segment = arm_square }, .opacity = 1 },
    .{ .color = frame_ink, .form = .{ .segment = bridge_square }, .opacity = 1 },
});

const lens_shade: Overlay.Box = .{
    .center = .{ 0.5, 0.05 },
    .half = .{ 0.38, 0.27 },
    .radius = 0.14,
    .stroke = 0,
};

const rim_shade: Overlay.Box = .{
    .center = lens_shade.center,
    .half = lens_shade.half,
    .radius = lens_shade.radius,
    .stroke = 0.05,
};

const glare_shade: Overlay.Segment = .{
    .first = .{ 0.34, -0.1 },
    .radius = 0.03,
    .second = .{ 0.5, -0.15 },
};

const arm_shade: Overlay.Segment = .{
    .first = .{ 0.88, -0.1 },
    .radius = 0.035,
    .second = .{ 1.07, -0.12 },
};

const bridge_shade: Overlay.Segment = .{
    .first = .{ 0.12, -0.1 },
    .radius = 0.035,
    .second = .{ 0, -0.11 },
};

const glasses_sunglasses = mirrored(&.{
    .{ .color = shade_ink, .form = .{ .box = lens_shade }, .opacity = 0.9 },
    .{ .color = frame_ink, .form = .{ .box = rim_shade }, .opacity = 1 },
    .{ .color = glare_ink, .form = .{ .segment = glare_shade }, .opacity = 0.25 },
    .{ .color = frame_ink, .form = .{ .segment = arm_shade }, .opacity = 1 },
    .{ .color = frame_ink, .form = .{ .segment = bridge_shade }, .opacity = 1 },
});

const party_cone = [_]Point{
    .{ 0, -3.3 },
    .{ 0.6, -1.7 },
    .{ 0.52, -1.65 },
    .{ 0.3, -1.613 },
    .{ 0, -1.6 },
    .{ -0.3, -1.613 },
    .{ -0.52, -1.65 },
    .{ -0.6, -1.7 },
};

const hat_party = [_]Shape{
    .{ .color = party_ink, .form = .{ .polygon = &party_cone }, .opacity = 1 },
    .{ .color = dot_ink, .form = disc(.{ 0, -2.75 }, 0.075), .opacity = 1 },
    .{ .color = dot_ink, .form = disc(.{ 0.17, -2.35 }, 0.085), .opacity = 1 },
    .{ .color = dot_ink, .form = disc(.{ -0.2, -2.15 }, 0.085), .opacity = 1 },
    .{ .color = dot_ink, .form = disc(.{ 0.3, -1.95 }, 0.09), .opacity = 1 },
    .{ .color = dot_ink, .form = disc(.{ -0.33, -1.85 }, 0.09), .opacity = 1 },
    .{ .color = dot_ink, .form = disc(.{ 0.02, -1.78 }, 0.08), .opacity = 1 },
    .{ .color = dot_ink, .form = disc(.{ 0, -3.3 }, 0.15), .opacity = 1 },
};

const crown_body = [_]Point{
    .{ -0.9, -1.38 },
    .{ 0.9, -1.38 },
    .{ 0.9, -2 },
    .{ 0.68, -1.72 },
    .{ 0.45, -2.1 },
    .{ 0.22, -1.72 },
    .{ 0, -2.22 },
    .{ -0.22, -1.72 },
    .{ -0.45, -2.1 },
    .{ -0.68, -1.72 },
    .{ -0.9, -2 },
};

const crown_band: Overlay.Box = .{
    .center = .{ 0, -1.5 },
    .half = .{ 0.9, 0.12 },
    .radius = 0.03,
    .stroke = 0,
};

const hat_crown = [_]Shape{
    .{ .color = gold_ink, .form = .{ .polygon = &crown_body }, .opacity = 1 },
    .{ .color = band_ink, .form = .{ .box = crown_band }, .opacity = 1 },
    .{ .color = ruby_ink, .form = disc(.{ 0, -1.5 }, 0.075), .opacity = 1 },
    .{ .color = pearl_ink, .form = disc(.{ 0, -2.22 }, 0.06), .opacity = 1 },
} ++ mirrored(&.{
    .{ .color = sapphire_ink, .form = disc(.{ 0.5, -1.5 }, 0.06), .opacity = 1 },
    .{ .color = pearl_ink, .form = disc(.{ 0.45, -2.1 }, 0.055), .opacity = 1 },
    .{ .color = pearl_ink, .form = disc(.{ 0.9, -2 }, 0.05), .opacity = 1 },
});

const beanie_cuff: Overlay.Box = .{
    .center = .{ 0, -0.8 },
    .half = .{ 1.2, 0.21 },
    .radius = 0.1,
    .stroke = 0,
};

const beanie_dome: Overlay.Box = .{
    .center = .{ 0, -1.4 },
    .half = .{ 1.12, 0.78 },
    .radius = 0.78,
    .stroke = 0,
};

const hat_beanie = [_]Shape{
    .{ .color = knit_ink, .form = .{ .box = beanie_dome }, .opacity = 1 },
    .{ .color = cuff_ink, .form = .{ .box = beanie_cuff }, .opacity = 1 },
    rib(0),
} ++ mirrored(&.{ rib(0.22), rib(0.44), rib(0.66), rib(0.88), rib(1.08) }) ++ [_]Shape{
    .{ .color = wool_ink, .form = disc(.{ 0, -2.22 }, 0.27), .opacity = 1 },
};

comptime {
    assert(glasses_round.len <= Overlay.shapes_max);
    assert(glasses_square.len <= Overlay.shapes_max);
    assert(glasses_sunglasses.len <= Overlay.shapes_max);
    assert(hat_beanie.len <= Overlay.shapes_max);
    assert(hat_crown.len <= Overlay.shapes_max);
    assert(hat_party.len <= Overlay.shapes_max);
    assert(lips_opacity > 0);
    assert(lips_opacity <= 1);
    assert(!none.active());
}

fn disc(center: Point, radius: f32) Overlay.Form {
    assert(radius > 0);
    assert(std.math.isFinite(center[0]));

    return .{ .circle = .{ .center = center, .radius = radius, .stroke = 0 } };
}

fn rib(column: f32) Shape {
    assert(column >= 0);
    assert(column < 1.2);

    const segment: Overlay.Segment = .{
        .first = .{ column, -0.95 },
        .radius = 0.02,
        .second = .{ column, -0.65 },
    };

    return .{ .color = rib_ink, .form = .{ .segment = segment }, .opacity = 1 };
}

fn mirrored(comptime shapes: []const Shape) [2 * shapes.len]Shape {
    assert(shapes.len > 0);
    assert(2 * shapes.len <= Overlay.shapes_max);

    var result: [2 * shapes.len]Shape = undefined;

    for (shapes, 0..) |shape, index| {
        result[index] = shape;
        result[shapes.len + index] = mirror_of(shape);
    }

    return result;
}

fn mirror_of(shape: Shape) Shape {
    assert(shape.opacity > 0);
    assert(shape.form != .polygon);

    var result = shape;

    switch (result.form) {
        .box => |*box| box.center[0] = -box.center[0],
        .circle => |*circle| circle.center[0] = -circle.center[0],
        .polygon => unreachable,
        .segment => |*segment| {
            segment.first[0] = -segment.first[0];
            segment.second[0] = -segment.second[0];
        },
    }

    return result;
}

pub fn active(style: *const Style) bool {
    assert(@backingInt(style.glasses) <= @backingInt(Glasses.sunglasses));
    assert(@backingInt(style.hat) <= @backingInt(Hat.party));

    if (style.lips != null) return true;

    return style.drawn();
}

pub fn drawn(style: *const Style) bool {
    assert(@backingInt(style.glasses) <= @backingInt(Glasses.sunglasses));
    assert(@backingInt(style.hat) <= @backingInt(Hat.party));

    if (style.glasses != .none) return true;

    return style.hat != .none;
}

pub fn draw(
    style: *const Style,
    marks: *const Landmarks,
    overlay: *const Overlay,
    target: []u8,
) void {
    assert(style.drawn());
    assert(target.len == overlay.extent.bytes());

    const head = head_of(marks, overlay) orelse return;

    if (hat_shapes(style.hat)) |shapes| overlay.draw(target, shapes, &head.crown);
    if (glasses_shapes(style.glasses)) |shapes| overlay.draw(target, shapes, &head.eyes);
}

fn hat_shapes(hat: Hat) ?[]const Shape {
    assert(@backingInt(hat) <= @backingInt(Hat.party));
    assert(hat_party.len > 0);

    return switch (hat) {
        .beanie => &hat_beanie,
        .crown => &hat_crown,
        .none => null,
        .party => &hat_party,
    };
}

fn glasses_shapes(glasses: Glasses) ?[]const Shape {
    assert(@backingInt(glasses) <= @backingInt(Glasses.sunglasses));
    assert(glasses_round.len > 0);

    return switch (glasses) {
        .none => null,
        .round => &glasses_round,
        .square => &glasses_square,
        .sunglasses => &glasses_sunglasses,
    };
}

pub fn head_of(marks: *const Landmarks, overlay: *const Overlay) ?Head {
    assert(std.math.isFinite(marks.points[landmarks.cheek_left][0]));
    assert(overlay.extent.width > 0);

    const right = eye_of(marks, &landmarks.eye_right);
    const left = eye_of(marks, &landmarks.eye_left);
    const right_output = overlay.point(right.point);
    const left_output = overlay.point(left.point);
    const span = left_output - right_output;
    const projected: f32 = geometry.norm(span);
    const flat: f32 = geometry.norm(left.point - right.point);
    const depth: f32 = left.depth - right.depth;
    const scale = @sqrt(flat * flat + depth * depth) * overlay.zoom();

    if (scale < span_min) return null;
    if (projected < squash_min * scale) return null;

    const direction: f32 = if (overlay.mirror) -1 else 1;
    const axis = geometry.unit(span) * geometry.splat(direction);
    const center = (left_output + right_output) * geometry.half;
    const cheeks = marks.points[landmarks.cheek_left] + marks.points[landmarks.cheek_right];
    const offset = overlay.point(cheeks * geometry.half) - center;
    const shift: f32 = geometry.dot(.{ .first = offset, .second = axis });

    const result: Head = .{
        .crown = .{
            .axis = axis,
            .origin = center + axis * geometry.splat(shift),
            .scale = .{ scale, scale },
        },
        .eyes = .{ .axis = axis, .origin = center, .scale = .{ projected, scale } },
    };

    assert(result.eyes.scale[0] <= result.eyes.scale[1] * (1 + 1e-3));

    return result;
}

fn eye_of(marks: *const Landmarks, eye: *const landmarks.Eye) Eye {
    assert(eye.corner_inner < landmarks.count);
    assert(eye.corner_outer < landmarks.count);

    const inner = marks.points[eye.corner_inner];
    const outer = marks.points[eye.corner_outer];
    const depth = (marks.depths[eye.corner_inner] + marks.depths[eye.corner_outer]) * 0.5;

    return .{ .depth = depth, .point = (inner + outer) * geometry.half };
}

pub fn lips_apply(
    style: *const Style,
    marks: *const Landmarks,
    target: []u8,
    extent: frame.Extent,
) void {
    assert(target.len == extent.bytes());
    assert(std.math.isFinite(marks.points[landmarks.lips[0]][0]));

    const color = style.lips orelse return;
    var ink: [3]f32 = undefined;
    var outer: [landmarks.lips.len]Point = undefined;
    var inner: [landmarks.lips_inner.len]Point = undefined;

    marks.gather(&landmarks.lips, &outer);
    marks.gather(&landmarks.lips_inner, &inner);

    for (&ink, color) |*channel, byte| {
        channel.* = @as(f32, @floatFromInt(byte)) / 255;
    }

    const encoded = engine.cpu.pack(&.{ .left = ink, .right = ink });
    const reach = geometry.Box.of_points(&outer);
    const feather = @max(1, reach.size()[0] * lips_feather);
    const covered = reach.grown(feather);
    const size = extent.size();
    const first = @min(@max(@floor(covered.low), geometry.zero), size);
    const end = @min(@max(@ceil(covered.high), geometry.zero), size);

    const tint: Tint = .{
        .chroma = .{ @floatFromInt(encoded[1]), @floatFromInt(encoded[3]) },
        .feather = feather,
        .inner = &inner,
        .outer = &outer,
    };

    const stride = extent.stride();
    const pair_first: u32 = @intFromFloat(@floor(first[0] * 0.5));
    const pair_end: u32 = @intFromFloat(@ceil(end[0] * 0.5));
    const row_first: u32 = @intFromFloat(first[1]);
    const row_end: u32 = @intFromFloat(end[1]);

    for (row_first..row_end) |row| {
        const line = target[row * stride ..][0..stride];

        for (pair_first..pair_end) |pair| {
            const spot = [2]u32{ @intCast(pair * 2), @intCast(row) };

            tint_pair(&tint, line[pair * 4 ..][0..4], spot);
        }
    }
}

fn tint_pair(tint: *const Tint, bytes: *[4]u8, spot: [2]u32) void {
    assert(spot[0] % 2 == 0);
    assert(tint.feather >= 1);

    var share: f32 = 0;

    for (0..2) |side| {
        const center: Point = .{
            @as(f32, @floatFromInt(spot[0] + side)) + 0.5,
            @as(f32, @floatFromInt(spot[1])) + 0.5,
        };

        share += lips_coverage(tint, center) * 0.5;
    }

    if (share == 0) return;

    const amount = share * lips_opacity;

    for ([2]u32{ 1, 3 }, tint.chroma) |index, target| {
        const value: f32 = @floatFromInt(bytes[index]);
        const moved = value + (target - value) * amount;

        bytes[index] = @intFromFloat(std.math.clamp(@round(moved), 0, 255));
    }
}

fn lips_coverage(tint: *const Tint, center: Point) f32 {
    assert(tint.outer.len >= 3);
    assert(tint.inner.len >= 3);
    assert(std.math.isFinite(center[0]));

    const ramp: geometry.Ramp = .{ .high = tint.feather, .low = -tint.feather };
    const outer = ramp.at((geometry.Polygon{ .points = tint.outer }).distance_signed(center));

    if (outer == 0) return 0;

    const inner = ramp.at((geometry.Polygon{ .points = tint.inner }).distance_signed(center));
    const result = outer * (1 - inner);

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

const face_parity = @import("../testing/face_parity.zig");
const testing = std.testing;

const grey = [4]u8{ 126, 128, 126, 128 };

test Style {
    const glasses: Style = .{ .glasses = .round, .hat = .none, .lips = null };
    const lips: Style = .{ .glasses = .none, .hat = .none, .lips = .{ 0xb0, 0x15, 0x3a } };

    try testing.expect(!Style.none.active());
    try testing.expect(glasses.drawn());
    try testing.expect(lips.active());
    try testing.expect(!lips.drawn());
}

fn scene_landmarks(scale: f32, origin: Point) Landmarks {
    assert(scale > 0);
    assert(std.math.isFinite(origin[0]));

    var result = face_parity.mesh_landmarks();

    for (&result.points, &result.depths) |*point, *depth| {
        point.* = point.* * geometry.splat(scale) + origin;
        depth.* *= scale;
    }

    return result;
}

test "glasses and a crown drawn into a mirrored frame are the reflection of the plain frame" {
    const extent: frame.Extent = .{ .height = 320, .width = 320 };
    const plain = try testing.allocator.alloc(u8, extent.bytes());
    defer testing.allocator.free(plain);

    const reflected = try testing.allocator.alloc(u8, extent.bytes());
    defer testing.allocator.free(reflected);

    const marks = scene_landmarks(0.75, .{ 64, 112 });
    const style: Style = .{ .glasses = .round, .hat = .crown, .lips = null };

    @memset(std.mem.bytesAsSlice([4]u8, plain), grey);
    @memset(std.mem.bytesAsSlice([4]u8, reflected), grey);

    style.draw(&marks, &.{ .crop = null, .extent = extent, .mirror = false }, plain);
    style.draw(&marks, &.{ .crop = null, .extent = extent, .mirror = true }, reflected);

    const pairs = @divExact(extent.width, 2);
    var changed: u32 = 0;

    for (0..extent.height) |row| {
        const line = plain[row * extent.stride() ..][0..extent.stride()];
        const other = reflected[row * extent.stride() ..][0..extent.stride()];

        for (0..pairs) |pair| {
            const left = line[pair * 4 ..][0..4];
            const right = other[(pairs - 1 - pair) * 4 ..][0..4];
            const swapped = [4]u8{ right[2], right[1], right[0], right[3] };

            for (left, swapped) |expected, actual| {
                try testing.expect(@abs(@as(i32, expected) - actual) <= 1);
            }

            if (!std.mem.eql(u8, left, &grey)) changed += 1;
        }
    }

    try testing.expect(changed > 1000);
}

test "a face too small or turned too far draws nothing" {
    const extent: frame.Extent = .{ .height = 240, .width = 320 };
    const bytes = try testing.allocator.alloc(u8, extent.bytes());
    defer testing.allocator.free(bytes);

    const overlay: Overlay = .{ .crop = null, .extent = extent, .mirror = false };
    const style: Style = .{ .glasses = .square, .hat = .party, .lips = null };
    const small = scene_landmarks(0.05, .{ 150, 150 });
    var turned = scene_landmarks(0.75, .{ 64, 40 });
    const middle = turned.points[landmarks.forehead][0];

    for (&turned.points, &turned.depths) |*point, *depth| {
        const offset = point[0] - middle;

        point[0] = middle + offset * 0.2;
        depth.* = offset * 0.98;
    }

    for ([_]*const Landmarks{ &small, &turned }) |marks| {
        @memset(std.mem.bytesAsSlice([4]u8, bytes), grey);
        style.draw(marks, &overlay, bytes);

        for (0..@divExact(bytes.len, 4)) |pair| {
            try testing.expectEqualSlices(u8, &grey, bytes[pair * 4 ..][0..4]);
        }
    }
}

fn polygon_inside(points: []const Point, point: Point) bool {
    assert(points.len >= 3);
    assert(std.math.isFinite(point[0]));

    var inside = false;
    var previous = points[points.len - 1];

    for (points) |current| {
        const crosses = (current[1] > point[1]) != (previous[1] > point[1]);

        if (crosses) {
            const rise: f32 = previous[1] - current[1];
            const height: f32 = point[1] - current[1];
            const share: f32 = height / rise;
            const column = current[0] + share * (previous[0] - current[0]);

            if (point[0] < column) inside = !inside;
        }

        previous = current;
    }

    return inside;
}

fn polygon_edge_distance(points: []const Point, point: Point) f32 {
    assert(points.len >= 3);
    assert(std.math.isFinite(point[1]));

    var result = std.math.inf(f32);
    var previous = points[points.len - 1];

    for (points) |current| {
        const edge = current - previous;
        const offset = point - previous;
        const length: f32 = edge[0] * edge[0] + edge[1] * edge[1];
        const along: f32 = offset[0] * edge[0] + offset[1] * edge[1];
        const projection: f32 = if (length > 0) along / length else 0;
        const nearest = previous + edge * geometry.splat(std.math.clamp(projection, 0, 1));
        const away = point - nearest;

        result = @min(result, @sqrt(away[0] * away[0] + away[1] * away[1]));
        previous = current;
    }

    assert(std.math.isFinite(result));

    return result;
}

const Region = enum { band, opening, outside, unclear };

const Outline = struct {
    inner: []const Point,
    margin: f32,
    outer: []const Point,
};

fn region_of(outline: *const Outline, point: Point) Region {
    assert(outline.outer.len == landmarks.lips.len);
    assert(outline.margin > 1);
    assert(std.math.isFinite(point[0]));

    const outer = outline.outer;
    const inner = outline.inner;
    const margin = outline.margin;
    const outer_clear = polygon_edge_distance(outer, point) > margin;
    const inner_clear = polygon_edge_distance(inner, point) > margin;

    if (!outer_clear) return .unclear;
    if (!polygon_inside(outer, point)) return .outside;
    if (!inner_clear) return .unclear;
    if (polygon_inside(inner, point)) return .opening;

    return .band;
}

test "the lip tint moves only the chroma inside the lips by its opacity and keeps the luma" {
    const extent: frame.Extent = .{ .height = 512, .width = 512 };
    const bytes = try testing.allocator.alloc(u8, extent.bytes());
    defer testing.allocator.free(bytes);

    const skin = [4]u8{ 150, 110, 150, 150 };
    const red = [3]u8{ 0xb0, 0x15, 0x3a };
    const marks = scene_landmarks(2, .{ 0, 0 });
    var outer: [landmarks.lips.len]Point = undefined;
    var inner: [landmarks.lips_inner.len]Point = undefined;

    marks.gather(&landmarks.lips, &outer);
    marks.gather(&landmarks.lips_inner, &inner);

    const width = geometry.Box.of_points(&outer).size()[0];
    const margin = @max(1, width * lips_feather) + 0.25;
    const outline: Outline = .{ .inner = &inner, .margin = margin, .outer = &outer };

    @memset(std.mem.bytesAsSlice([4]u8, bytes), skin);

    const style: Style = .{ .glasses = .none, .hat = .none, .lips = red };

    style.lips_apply(&marks, bytes, extent);

    var ink: [3]f32 = undefined;

    for (&ink, red) |*channel, byte| {
        channel.* = @as(f32, @floatFromInt(byte)) / 255;
    }

    const target = engine.cpu.pack(&.{ .left = ink, .right = ink });
    var counts = std.enums.EnumArray(Region, u32).initFill(0);

    for (0..extent.height) |row| {
        for (0..@divExact(extent.width, 2)) |pair| {
            const pixels = bytes[row * extent.stride() + pair * 4 ..][0..4];
            const left: Point = .{ @floatFromInt(pair * 2), @floatFromInt(row) };
            const region = region_of(&outline, left + Point{ 0.5, 0.5 });
            const region_right = region_of(&outline, left + Point{ 1.5, 0.5 });

            try testing.expectEqual(skin[0], pixels[0]);
            try testing.expectEqual(skin[2], pixels[2]);

            if (region != region_right) continue;

            counts.getPtr(region).* += 1;

            for ([2]u32{ 1, 3 }) |index| {
                const before: f32 = @floatFromInt(skin[index]);
                const goal: f32 = @floatFromInt(target[index]);
                const moved = @round(before + (goal - before) * lips_opacity);
                const actual: f32 = @floatFromInt(pixels[index]);

                switch (region) {
                    .band => try testing.expect(@abs(actual - moved) <= 1),
                    .opening, .outside => try testing.expectEqual(skin[index], pixels[index]),
                    .unclear => {},
                }
            }
        }
    }

    try testing.expect(counts.get(.band) > 50);
    try testing.expect(counts.get(.opening) > 10);
    try testing.expect(counts.get(.outside) > 10000);
}
