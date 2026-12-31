const std = @import("std");

const engine = @import("engine.zig");
const Face = @import("face.zig");
const picture = @import("picture.zig");

const Point = geometry.Point;
const assert = std.debug.assert;
const cpu = engine.cpu;
const geometry = Face.geometry;

const Overlay = @This();

crop: ?Face.AutoFrame.Crop,
extent: Face.frame.Extent,
mirror: bool,

pub const Shape = struct {
    color: [3]u8,
    form: Form,
    opacity: f32,
};

pub const Form = union(enum) {
    box: Box,
    circle: Circle,
    polygon: []const Point,
    segment: Segment,
};

pub const Box = struct {
    center: Point,
    half: Point,
    radius: f32,
    stroke: f32,
};

pub const Circle = struct {
    center: Point,
    radius: f32,
    stroke: f32,
};

pub const Segment = struct {
    first: Point,
    radius: f32,
    second: Point,
};

pub const Placement = struct {
    axis: Point,
    origin: Point,
    scale: Point,

    fn output_of(placement: *const Placement, local: Point) Point {
        assert(placement.scale[0] > 0);
        assert(placement.scale[1] > 0);
        assert(std.math.isFinite(local[0]));

        const down = geometry.perpendicular(placement.axis);
        const across = placement.axis * geometry.splat(local[0] * placement.scale[0]);
        const along = down * geometry.splat(local[1] * placement.scale[1]);

        return placement.origin + across + along;
    }

    fn local_of(placement: *const Placement, output: Point) Point {
        assert(placement.scale[0] > 0);
        assert(placement.scale[1] > 0);
        assert(std.math.isFinite(output[0]));

        const offset = output - placement.origin;
        const down = geometry.perpendicular(placement.axis);
        const across: f32 = geometry.dot(.{ .first = offset, .second = placement.axis });
        const along: f32 = geometry.dot(.{ .first = offset, .second = down });

        return .{ across / placement.scale[0], along / placement.scale[1] };
    }
};

const Bounds = struct {
    end: [2]u32,
    first: [2]u32,

    const none: Bounds = .{ .end = .{ 0, 0 }, .first = .{ extent_max, extent_max } };

    fn contains(bounds: Bounds, spot: [2]u32) bool {
        assert(spot[0] < extent_max);
        assert(spot[1] < extent_max);

        if (spot[0] < bounds.first[0]) return false;
        if (spot[0] >= bounds.end[0]) return false;
        if (spot[1] < bounds.first[1]) return false;

        return spot[1] < bounds.end[1];
    }

    fn empty(bounds: Bounds) bool {
        assert(bounds.end[0] <= extent_max);
        assert(bounds.end[1] <= extent_max);

        if (bounds.first[0] >= bounds.end[0]) return true;

        return bounds.first[1] >= bounds.end[1];
    }

    fn merge(bounds: *Bounds, other: Bounds) void {
        assert(bounds.end[0] <= extent_max);
        assert(other.end[0] <= extent_max);

        if (other.empty()) return;

        const Pair = @Vector(2, u32);

        bounds.end = @max(@as(Pair, bounds.end), @as(Pair, other.end));
        bounds.first = @min(@as(Pair, bounds.first), @as(Pair, other.first));
    }
};

const Pass = struct {
    bounds: []const Bounds,
    inks: []const [3]f32,
    pixels: f32,
    placement: *const Placement,
    shapes: []const Shape,
};

const Stroke = struct {
    distance: f32,
    width: f32,
};

pub const Stamp = struct {
    opacity: f32,
    placement: *const Placement,
    sprite: *const picture.Sprite,
};

pub const shapes_max: u32 = 32;
const extent_max: u32 = 1 << 16;

const sprite_frame: Form = .{
    .box = .{ .center = .{ 0.5, 0.5 }, .half = .{ 0.5, 0.5 }, .radius = 0, .stroke = 0 },
};

comptime {
    assert(Face.frame.width_max < extent_max);
    assert(shapes_max <= 64);
}

pub fn point(overlay: *const Overlay, camera: Point) Point {
    assert(std.math.isFinite(camera[0]));
    assert(std.math.isFinite(camera[1]));

    const framed = if (overlay.crop) |crop| crop_apply(crop, overlay.extent, camera) else camera;

    if (!overlay.mirror) return framed;

    const width: f32 = @floatFromInt(overlay.extent.width);

    return .{ width - framed[0], framed[1] };
}

fn crop_apply(crop: Face.AutoFrame.Crop, extent: Face.frame.Extent, camera: Point) Point {
    assert(crop.height > 0);
    assert(extent.height > 0);
    assert(std.math.isFinite(camera[0]));

    const height: f32 = @floatFromInt(extent.height);
    const span: Point = .{ crop.width(extent), crop.height };
    const corner = crop.center - span * geometry.half;
    const scale: f32 = height / crop.height;

    return (camera - corner) * geometry.splat(scale);
}

pub fn zoom(overlay: *const Overlay) f32 {
    assert(overlay.extent.height > 0);
    assert(overlay.extent.width > 0);

    const crop = overlay.crop orelse return 1;
    const height: f32 = @floatFromInt(overlay.extent.height);
    const result = height / crop.height;

    assert(result > 0);

    return result;
}

pub fn draw(
    overlay: *const Overlay,
    target: []u8,
    shapes: []const Shape,
    placement: *const Placement,
) void {
    assert(target.len == overlay.extent.bytes());
    assert(shapes.len <= shapes_max);
    assert(@abs(geometry.norm(placement.axis) - 1) < 1e-3);

    var bounds: [shapes_max]Bounds = undefined;
    var inks: [shapes_max][3]f32 = undefined;
    var total: Bounds = .none;

    for (shapes, bounds[0..shapes.len], inks[0..shapes.len]) |*shape, *bound, *ink| {
        bound.* = overlay.bounds_of(&shape.form, placement);
        total.merge(bound.*);

        for (ink, shape.color) |*channel, byte| {
            channel.* = @as(f32, @floatFromInt(byte)) / 255;
        }
    }

    if (total.empty()) return;

    const pass: Pass = .{
        .bounds = bounds[0..shapes.len],
        .inks = inks[0..shapes.len],
        .pixels = @min(placement.scale[0], placement.scale[1]),
        .placement = placement,
        .shapes = shapes,
    };

    const stride = overlay.extent.stride();
    const pair_first = @divFloor(total.first[0], 2);
    const pair_end = @divFloor(total.end[0] + 1, 2);

    for (total.first[1]..total.end[1]) |row| {
        const line = target[row * stride ..][0..stride];

        for (pair_first..pair_end) |pair| {
            const spot = [2]u32{ @intCast(pair * 2), @intCast(row) };

            pair_draw(&pass, line[pair * 4 ..][0..4], spot);
        }
    }
}

pub fn sprite_draw(overlay: *const Overlay, target: []u8, stamp: *const Stamp) void {
    assert(target.len == overlay.extent.bytes());
    assert(stamp.sprite.valid());
    assert(stamp.opacity >= 0);
    assert(stamp.opacity <= 1);
    assert(@abs(geometry.norm(stamp.placement.axis) - 1) < 1e-3);

    if (stamp.opacity == 0) return;

    const bounds = overlay.bounds_of(&sprite_frame, stamp.placement);

    if (bounds.empty()) return;

    const stride = overlay.extent.stride();
    const pair_first = @divFloor(bounds.first[0], 2);
    const pair_end = @divFloor(bounds.end[0] + 1, 2);

    for (bounds.first[1]..bounds.end[1]) |row| {
        const line = target[row * stride ..][0..stride];

        for (pair_first..pair_end) |pair| {
            const spot = [2]u32{ @intCast(pair * 2), @intCast(row) };

            sprite_pair(stamp, line[pair * 4 ..][0..4], spot);
        }
    }
}

fn sprite_pair(stamp: *const Stamp, bytes: *[4]u8, spot: [2]u32) void {
    assert(spot[0] % 2 == 0);
    assert(stamp.sprite.valid());

    var samples: [2][4]f32 = undefined;
    var touched = false;

    for (&samples, 0..) |*value, side| {
        const center: Point = .{
            @as(f32, @floatFromInt(spot[0] + side)) + 0.5,
            @as(f32, @floatFromInt(spot[1])) + 0.5,
        };

        value.* = texel_of(stamp.sprite, stamp.placement.local_of(center));

        for (value) |*channel| channel.* *= stamp.opacity;

        if (value[3] > 0) touched = true;
    }

    if (!touched) return;

    var colors = [2][3]f32{
        cpu.rgb_of(.{ .blue = bytes[1], .luma = bytes[0], .red = bytes[3] }),
        cpu.rgb_of(.{ .blue = bytes[1], .luma = bytes[2], .red = bytes[3] }),
    };

    for (&colors, samples) |*color, value| {
        for (color, value[0..3]) |*channel, premultiplied| {
            channel.* = std.math.clamp(premultiplied + (1 - value[3]) * channel.*, 0, 1);
        }
    }

    bytes.* = cpu.pack(&.{ .left = colors[0], .right = colors[1] });
}

fn texel_of(sprite: *const picture.Sprite, local: Point) [4]f32 {
    assert(sprite.valid());
    assert(std.math.isFinite(local[0]));

    if (local[0] < 0) return @splat(0);
    if (local[0] >= 1) return @splat(0);
    if (local[1] < 0) return @splat(0);
    if (local[1] >= 1) return @splat(0);

    const width: f32 = @floatFromInt(sprite.width);
    const height: f32 = @floatFromInt(sprite.height);
    const column = std.math.clamp(local[0] * width - 0.5, 0, width - 1);
    const row = std.math.clamp(local[1] * height - 0.5, 0, height - 1);
    const left: u32 = @intFromFloat(@floor(column));
    const top: u32 = @intFromFloat(@floor(row));
    const across = column - @as(f32, @floatFromInt(left));
    const down = row - @as(f32, @floatFromInt(top));
    const right = @min(left + 1, sprite.width - 1);
    const bottom = @min(top + 1, sprite.height - 1);

    const taps = [4]u32{
        top * sprite.width + left,
        top * sprite.width + right,
        bottom * sprite.width + left,
        bottom * sprite.width + right,
    };

    const weights = [4]f32{
        (1 - across) * (1 - down),
        across * (1 - down),
        (1 - across) * down,
        across * down,
    };

    var result: [4]f32 = @splat(0);

    for (taps, weights) |tap, weight| {
        const pixel = sprite.colors[tap * 3 ..][0..3];
        const levels = [4]u8{ pixel[0], pixel[1], pixel[2], sprite.alpha[tap] };

        for (&result, levels) |*value, level| {
            const amount: f32 = @floatFromInt(level);
            const share: f32 = amount / 255;

            value.* += share * weight;
        }
    }

    assert(result[3] <= 1 + 1e-5);

    return result;
}

fn bounds_of(overlay: *const Overlay, form: *const Form, placement: *const Placement) Bounds {
    assert(overlay.extent.width % 2 == 0);
    assert(placement.scale[0] > 0);

    const local = local_box(form);

    const corners = [4]Point{
        local.low,
        .{ local.high[0], local.low[1] },
        local.high,
        .{ local.low[0], local.high[1] },
    };

    var low = placement.output_of(corners[0]);
    var high = low;

    for (corners[1..]) |corner| {
        const mapped = placement.output_of(corner);

        low = @min(low, mapped);
        high = @max(high, mapped);
    }

    const size = overlay.extent.size();
    const margin = geometry.splat(1);
    const first = @min(@max(@floor(low) - margin, geometry.zero), size);
    const end = @min(@max(@ceil(high) + margin, geometry.zero), size);

    const result: Bounds = .{
        .end = .{ @intFromFloat(end[0]), @intFromFloat(end[1]) },
        .first = .{ @intFromFloat(first[0]), @intFromFloat(first[1]) },
    };

    assert(result.end[0] <= overlay.extent.width);
    assert(result.end[1] <= overlay.extent.height);

    return result;
}

fn local_box(form: *const Form) geometry.Box {
    assert(std.math.isFinite(shape_reach(form)));
    assert(shape_reach(form) >= 0);

    const reach = geometry.splat(shape_reach(form));

    const box: geometry.Box = switch (form.*) {
        .box => |box| .{ .high = box.center + box.half, .low = box.center - box.half },
        .circle => |circle| .{ .high = circle.center, .low = circle.center },
        .polygon => |points| .of_points(points),
        .segment => |segment| .of_points(&.{ segment.first, segment.second }),
    };

    return .{ .high = box.high + reach, .low = box.low - reach };
}

fn shape_reach(form: *const Form) f32 {
    assert(@sizeOf(Form) > 0);
    assert(geometry.polygon_points_max > 0);

    const result: f32 = switch (form.*) {
        .box => |box| box.stroke * 0.5,
        .circle => |circle| circle.radius + circle.stroke * 0.5,
        .polygon => 0,
        .segment => |segment| segment.radius,
    };

    assert(result >= 0);

    return result;
}

fn pair_draw(pass: *const Pass, bytes: *[4]u8, spot: [2]u32) void {
    assert(spot[0] % 2 == 0);
    assert(pass.shapes.len == pass.bounds.len);

    var alphas: [shapes_max][2]f32 = undefined;
    var touched = false;

    for (0..2) |side| {
        const column = spot[0] + @as(u32, @intCast(side));

        const center: Point = .{
            @as(f32, @floatFromInt(column)) + 0.5,
            @as(f32, @floatFromInt(spot[1])) + 0.5,
        };

        const local = pass.placement.local_of(center);

        for (pass.shapes, pass.bounds, alphas[0..pass.shapes.len]) |*shape, bound, *alpha| {
            const inside = bound.contains(.{ column, spot[1] });
            const covered = if (inside) coverage_of(&shape.form, local, pass.pixels) else 0;

            alpha[side] = covered * shape.opacity;

            if (alpha[side] > 0) touched = true;
        }
    }

    if (!touched) return;

    var colors = [2][3]f32{
        cpu.rgb_of(.{ .blue = bytes[1], .luma = bytes[0], .red = bytes[3] }),
        cpu.rgb_of(.{ .blue = bytes[1], .luma = bytes[2], .red = bytes[3] }),
    };

    for (pass.inks, alphas[0..pass.shapes.len]) |ink, alpha| {
        for (&colors, alpha) |*color, share| {
            for (color, ink) |*channel, value| {
                channel.* += (value - channel.*) * share;
            }
        }
    }

    bytes.* = cpu.pack(&.{ .left = colors[0], .right = colors[1] });
}

fn coverage_of(form: *const Form, local: Point, pixels: f32) f32 {
    assert(pixels > 0);
    assert(std.math.isFinite(local[0]));

    const distance = distance_of(form, local);
    const result = std.math.clamp(0.5 - distance * pixels, 0, 1);

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

fn distance_of(form: *const Form, local: Point) f32 {
    assert(std.math.isFinite(local[0]));
    assert(std.math.isFinite(local[1]));

    return switch (form.*) {
        .box => |box| box_distance(&box, local),
        .circle => |circle| {
            const distance = geometry.norm(local - circle.center) - circle.radius;

            return stroked(.{ .distance = distance, .width = circle.stroke });
        },
        .polygon => |points| -(geometry.Polygon{ .points = points }).distance_signed(local),
        .segment => |segment| segment_distance(&segment, local),
    };
}

fn box_distance(box: *const Box, local: Point) f32 {
    assert(box.radius >= 0);
    assert(box.radius <= @min(box.half[0], box.half[1]));
    assert(std.math.isFinite(local[0]));

    const reach = @abs(local - box.center) - box.half + geometry.splat(box.radius);
    const outside = geometry.norm(@max(reach, geometry.zero));
    const inside = @min(@max(reach[0], reach[1]), 0);
    const result = stroked(.{ .distance = outside + inside - box.radius, .width = box.stroke });

    assert(!std.math.isNan(result));

    return result;
}

fn segment_distance(segment: *const Segment, local: Point) f32 {
    assert(segment.radius > 0);
    assert(std.math.isFinite(local[0]));

    const squared = geometry.segment_distance_squared(
        &.{ .first = segment.first, .point = local, .second = segment.second },
    );

    const result = @sqrt(squared) - segment.radius;

    assert(result >= -segment.radius);

    return result;
}

fn stroked(stroke: Stroke) f32 {
    assert(stroke.width >= 0);
    assert(!std.math.isNan(stroke.distance));

    if (stroke.width == 0) return stroke.distance;

    const result = @abs(stroke.distance) - stroke.width * 0.5;

    assert(result >= -stroke.width * 0.5);

    return result;
}

const testing = std.testing;

const black = [4]u8{ 16, 128, 16, 128 };

test Overlay {
    var bytes: [8 * 4 * 2]u8 = undefined;

    @memset(std.mem.bytesAsSlice([4]u8, &bytes), black);

    const extent: Face.frame.Extent = .{ .height = 4, .width = 8 };
    const overlay: Overlay = .{ .crop = null, .extent = extent, .mirror = false };
    const placement: Placement = .{ .axis = .{ 1, 0 }, .origin = .{ 4, 2 }, .scale = .{ 1, 1 } };
    const dot: Circle = .{ .center = .{ 0, 0 }, .radius = 1.5, .stroke = 0 };
    const white: Shape = .{ .color = .{ 255, 255, 255 }, .form = .{ .circle = dot }, .opacity = 1 };

    overlay.draw(&bytes, &.{white}, &placement);

    try testing.expect(bytes[2 * 16 + 2 * 4] > 200);
    try testing.expectEqual(@as(u8, 16), bytes[0]);
}

fn coverage_sum(bytes: []const u8, extent: Face.frame.Extent, columns: [2]u32) f32 {
    assert(bytes.len == extent.bytes());
    assert(columns[0] % 2 == 0);
    assert(columns[1] <= extent.width);

    var result: f32 = 0;

    for (0..extent.height) |row| {
        for (@divExact(columns[0], 2)..@divFloor(columns[1], 2)) |pair| {
            const pixels = bytes[row * extent.stride() + pair * 4 ..][0..4];

            for ([2]u8{ pixels[0], pixels[2] }) |luma| {
                const color = cpu.rgb_of(.{ .blue = pixels[1], .luma = luma, .red = pixels[3] });
                const sum: f32 = color[0] + color[1] + color[2];

                result += sum / 3;
            }
        }
    }

    const area: f32 = @floatFromInt((columns[1] - columns[0]) * extent.height);

    assert(result <= area);

    return result;
}

test "opaque shapes cover their own areas and leave everything beyond their reach alone" {
    const extent: Face.frame.Extent = .{ .height = 96, .width = 192 };
    var bytes: [192 * 96 * 2]u8 = undefined;

    @memset(std.mem.bytesAsSlice([4]u8, &bytes), black);

    const box: Box = .{ .center = .{ 0, 0 }, .half = .{ 20, 14 }, .radius = 6, .stroke = 0 };
    const circle: Circle = .{ .center = .{ -64, 0 }, .radius = 18, .stroke = 0 };
    const triangle = [_]Point{ .{ 48, 20 }, .{ 80, 20 }, .{ 64, -20 } };
    const white = [3]u8{ 255, 255, 255 };

    const shapes = [_]Shape{
        .{ .color = white, .form = .{ .circle = circle }, .opacity = 1 },
        .{ .color = white, .form = .{ .box = box }, .opacity = 1 },
        .{ .color = white, .form = .{ .polygon = &triangle }, .opacity = 1 },
    };

    const overlay: Overlay = .{ .crop = null, .extent = extent, .mirror = false };
    const placement: Placement = .{ .axis = .{ 1, 0 }, .origin = .{ 96, 48 }, .scale = .{ 1, 1 } };

    overlay.draw(&bytes, &shapes, &placement);

    const box_area = 4 * 20 * 14 - (4 - std.math.pi) * 6 * 6;
    const circle_area = std.math.pi * 18 * 18;
    const triangle_area = @abs((80 - 48) * (-20 - 20) - (64 - 48) * (20 - 20)) / 2.0;

    try testing.expectApproxEqAbs(circle_area, coverage_sum(&bytes, extent, .{ 0, 64 }), 1.5);
    try testing.expectApproxEqAbs(box_area, coverage_sum(&bytes, extent, .{ 64, 130 }), 1.5);
    try testing.expectApproxEqAbs(triangle_area, coverage_sum(&bytes, extent, .{ 130, 192 }), 1.5);

    for (bytes[0 .. 25 * extent.stride()]) |byte| {
        try testing.expect(byte == 16 or byte == 128);
    }
}

test "a placement maps local points out and back, and an opaque shape keeps its color" {
    const extent: Face.frame.Extent = .{ .height = 80, .width = 96 };
    var bytes: [96 * 80 * 2]u8 = undefined;

    @memset(std.mem.bytesAsSlice([4]u8, &bytes), black);

    const placement: Placement = .{
        .axis = geometry.unit(.{ 4, 3 }),
        .origin = .{ 48, 40 },
        .scale = .{ 6, 4 },
    };

    for ([_]Point{ .{ 0, 0 }, .{ 1, -2 }, .{ -3.5, 0.25 }, .{ 2, 2 } }) |local| {
        const back = placement.local_of(placement.output_of(local));

        try testing.expectApproxEqAbs(local[0], back[0], 1e-5);
        try testing.expectApproxEqAbs(local[1], back[1], 1e-5);
    }

    const sapphire = [3]u8{ 0x1d, 0x70, 0xb8 };

    const shape: Shape = .{
        .color = sapphire,
        .form = .{ .box = .{ .center = .{ 0, 0 }, .half = .{ 2, 2 }, .radius = 0, .stroke = 0 } },
        .opacity = 1,
    };

    const overlay: Overlay = .{ .crop = null, .extent = extent, .mirror = false };

    overlay.draw(&bytes, &.{shape}, &placement);

    const center = bytes[40 * extent.stride() + 24 * 4 ..][0..4];
    const color = cpu.rgb_of(.{ .blue = center[1], .luma = center[0], .red = center[3] });

    for (color, sapphire) |channel, byte| {
        try testing.expectApproxEqAbs(@as(f32, @floatFromInt(byte)) / 255, channel, 3.0 / 255.0);
    }

    try testing.expectEqualSlices(u8, &black, bytes[0..4]);
    try testing.expectEqualSlices(u8, &black, bytes[bytes.len - 4 ..]);
}

test "the mirror reflects a camera point, and a crop puts its center at the frame center" {
    const extent: Face.frame.Extent = .{ .height = 480, .width = 640 };
    const plain: Overlay = .{ .crop = null, .extent = extent, .mirror = false };
    const mirrored: Overlay = .{ .crop = null, .extent = extent, .mirror = true };

    for ([_]Point{ .{ 0, 0 }, .{ 100.25, 30 }, .{ 639, 479 } }) |camera| {
        const reflected = mirrored.point(camera);

        try testing.expectEqual(640 - plain.point(camera)[0], reflected[0]);
        try testing.expectEqual(camera[1], reflected[1]);
    }

    const crop: Face.AutoFrame.Crop = .{ .center = .{ 300, 200 }, .height = 240 };
    const framed: Overlay = .{ .crop = crop, .extent = extent, .mirror = false };
    const moved = framed.point(crop.center + Point{ 10, -5 });

    try testing.expectEqual(@as(f32, 2), framed.zoom());
    try testing.expectEqual(Point{ 320, 240 }, framed.point(crop.center));
    try testing.expectApproxEqAbs(@as(f32, 340), moved[0], 1e-4);
    try testing.expectApproxEqAbs(@as(f32, 230), moved[1], 1e-4);
    try testing.expectEqual(@as(f32, 1), plain.zoom());
}

const Layers = struct {
    alpha: []const u8,
    colors: []const u8,
};

fn sprite_test_of(layers: *const Layers, width: u32) picture.Sprite {
    assert(layers.alpha.len % width == 0);
    assert(layers.colors.len == layers.alpha.len * 3);

    const result: picture.Sprite = .{
        .alpha = layers.alpha,
        .colors = layers.colors,
        .height = @intCast(@divExact(layers.alpha.len, width)),
        .width = width,
    };

    assert(result.valid());

    return result;
}

test "an opaque sprite at its own size lands on the frame and nothing around it moves" {
    const extent: Face.frame.Extent = .{ .height = 8, .width = 8 };
    var bytes: [8 * 8 * 2]u8 = undefined;

    @memset(std.mem.bytesAsSlice([4]u8, &bytes), black);

    const colors = [_]u8{
        0xe6, 0x39, 0x46, 0xe6, 0x39, 0x46, 0x1d, 0x70, 0xb8, 0x1d, 0x70, 0xb8,
        0xf4, 0xc4, 0x30, 0xf4, 0xc4, 0x30, 0x2a, 0x9d, 0x8f, 0x2a, 0x9d, 0x8f,
    };

    const alpha: [8]u8 = @splat(255);
    const sprite = sprite_test_of(&.{ .alpha = &alpha, .colors = &colors }, 4);
    const overlay: Overlay = .{ .crop = null, .extent = extent, .mirror = false };
    const placement: Placement = .{ .axis = .{ 1, 0 }, .origin = .{ 2, 3 }, .scale = .{ 4, 2 } };

    overlay.sprite_draw(&bytes, &.{ .opacity = 1, .placement = &placement, .sprite = &sprite });

    for (0..extent.height) |row| {
        for (0..@divExact(extent.width, 2)) |pair| {
            const pixels = bytes[row * extent.stride() + pair * 4 ..][0..4];
            const inside = row >= 3 and row < 5 and pair >= 1 and pair < 3;

            if (!inside) {
                try testing.expectEqualSlices(u8, &black, pixels);

                continue;
            }

            const texel = ((row - 3) * 4 + (pair - 1) * 2) * 3;
            const color = cpu.rgb_of(.{ .blue = pixels[1], .luma = pixels[0], .red = pixels[3] });

            for (color, colors[texel..][0..3]) |channel, byte| {
                const expected: f32 = @as(f32, @floatFromInt(byte)) / 255;

                try testing.expectApproxEqAbs(expected, channel, 3.0 / 255.0);
            }
        }
    }
}

test "a translucent sprite mixes with the frame by its opacity and a clear one leaves it alone" {
    const extent: Face.frame.Extent = .{ .height = 4, .width = 4 };
    const grey = [4]u8{ 126, 128, 126, 128 };
    var bytes: [4 * 4 * 2]u8 = undefined;

    @memset(std.mem.bytesAsSlice([4]u8, &bytes), grey);

    const white = [3]f32{ 1, 1, 1 };
    const opacity: f32 = 0.4;
    const level: u8 = @intFromFloat(@round(opacity * 255));
    const colors: [16 * 3]u8 = @splat(level);
    const alpha: [16]u8 = @splat(level);
    const sprite = sprite_test_of(&.{ .alpha = &alpha, .colors = &colors }, 4);
    const overlay: Overlay = .{ .crop = null, .extent = extent, .mirror = false };
    const placement: Placement = .{ .axis = .{ 1, 0 }, .origin = .{ 0, 0 }, .scale = .{ 4, 4 } };
    const before = cpu.rgb_of(.{ .blue = grey[1], .luma = grey[0], .red = grey[3] });

    overlay.sprite_draw(&bytes, &.{ .opacity = 1, .placement = &placement, .sprite = &sprite });

    for (std.mem.bytesAsSlice([4]u8, &bytes)) |pair| {
        const color = cpu.rgb_of(.{ .blue = pair[1], .luma = pair[0], .red = pair[3] });

        for (color, before, white) |channel, under, over| {
            const shown: f32 = @as(f32, @floatFromInt(level)) / 255;
            const expected = over * shown + under * (1 - shown);

            try testing.expectApproxEqAbs(expected, channel, 3.0 / 255.0);
        }
    }

    const clear: [16]u8 = @splat(0);
    const nothing: [16 * 3]u8 = @splat(0);
    const invisible = sprite_test_of(&.{ .alpha = &clear, .colors = &nothing }, 4);
    const hidden: Stamp = .{ .opacity = 1, .placement = &placement, .sprite = &invisible };
    var untouched: [4 * 4 * 2]u8 = undefined;

    @memset(std.mem.bytesAsSlice([4]u8, &untouched), grey);
    overlay.sprite_draw(&untouched, &hidden);

    for (std.mem.bytesAsSlice([4]u8, &untouched)) |pair| {
        try testing.expectEqualSlices(u8, &grey, &pair);
    }
}

test "a stamp's opacity scales how much of the sprite reaches the frame, and zero leaves it alone" {
    const extent: Face.frame.Extent = .{ .height = 4, .width = 4 };
    const grey = [4]u8{ 126, 128, 126, 128 };
    const colors: [16 * 3]u8 = @splat(255);
    const alpha: [16]u8 = @splat(255);
    const sprite = sprite_test_of(&.{ .alpha = &alpha, .colors = &colors }, 4);
    const overlay: Overlay = .{ .crop = null, .extent = extent, .mirror = false };
    const placement: Placement = .{ .axis = .{ 1, 0 }, .origin = .{ 0, 0 }, .scale = .{ 4, 4 } };
    const before = cpu.rgb_of(.{ .blue = grey[1], .luma = grey[0], .red = grey[3] });

    for ([_]f32{ 0, 0.25, 0.6, 1 }) |opacity| {
        var bytes: [4 * 4 * 2]u8 = undefined;
        const stamp: Stamp = .{ .opacity = opacity, .placement = &placement, .sprite = &sprite };

        @memset(std.mem.bytesAsSlice([4]u8, &bytes), grey);
        overlay.sprite_draw(&bytes, &stamp);

        for (std.mem.bytesAsSlice([4]u8, &bytes)) |pair| {
            if (opacity == 0) try testing.expectEqualSlices(u8, &grey, &pair);

            const color = cpu.rgb_of(.{ .blue = pair[1], .luma = pair[0], .red = pair[3] });

            for (color, before) |channel, under| {
                const expected = under + (1 - under) * opacity;

                try testing.expectApproxEqAbs(expected, channel, 3.0 / 255.0);
            }
        }
    }
}
