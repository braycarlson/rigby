const std = @import("std");

const engine = @import("../engine.zig");
const frame = @import("frame.zig");
const geometry = @import("geometry.zig");
const landmarks = @import("landmarks.zig");
const Overlay = @import("../overlay.zig");
const picture = @import("../picture.zig");
const Style = @import("style.zig");

const Blendshape = engine.Blendshapes.Shape;
const Landmarks = landmarks.Landmarks;
const Point = geometry.Point;
const Ramp = geometry.Ramp;
const Scores = engine.Blendshapes.Scores;
const Shape = Overlay.Shape;
const assert = std.debug.assert;

const Avatar = @This();

talking_hold: f32,

pub const Kind = enum(u8) {
    none = 0,
    character = 1,
    image = 2,
    portrait = 3,
};

pub const Sprites = struct {
    blink: ?picture.Sprite,
    idle: picture.Sprite,
    talking: ?picture.Sprite,
    talking_blink: ?picture.Sprite,
};

pub const Request = struct {
    interval: f32,
    kind: Kind,
    lips: ?[3]u8,
    marks: *const Landmarks,
    overlay: *const Overlay,
    scores: *const Scores,
    sprites: ?*const Sprites,
    target: []u8,
};

const Eye = struct {
    brow_down: f32,
    brow_outer_up: f32,
    gaze: Point,
    openness: f32,
};

const Expression = struct {
    brow_inner_up: f32,
    eyes: [2]Eye,
    frown: f32,
    jaw_open: f32,
    pucker: f32,
    smile: f32,
};

const Side = struct {
    blink: Blendshape,
    brow_down: Blendshape,
    brow_outer_up: Blendshape,
    look_down: Blendshape,
    look_in: Blendshape,
    look_out: Blendshape,
    look_up: Blendshape,
    wide: Blendshape,
};

const State = struct {
    blink: bool,
    talking: bool,
};

const Brow = struct {
    column: f32,
    inner_up: f32,
};

const Slab = struct {
    center: Point,
    color: [3]u8,
    half: Point,
    radius: f32,
};

const Disc = struct {
    center: Point,
    color: [3]u8,
    radius: f32,
};

const blink_closed: f32 = 0.5;
const blink_ramp: Ramp = .{ .high = 0.6, .low = 0.25 };
const blush_ink = [3]u8{ 0xf0, 0x86, 0x86 };
const brow_ink = [3]u8{ 0x5a, 0x36, 0x22 };
const character_count: u32 = 20;
const cream_ink = [3]u8{ 0xf3, 0xdc, 0xb8 };
const eye_half_height: f32 = 0.32;
const eye_half_height_min: f32 = 0.012;
const eye_half_width: f32 = 0.26;
const fur_ink = [3]u8{ 0xc0, 0x84, 0x50 };
const lash_ink = [3]u8{ 0x2a, 0x1c, 0x15 };
const mouth_center: f32 = 1.13;
const mouth_edge_count: u32 = 11;
const mouth_ink = [3]u8{ 0x6a, 0x22, 0x2e };
const mouth_point_count: u32 = 2 * mouth_edge_count - 2;
const mouth_shape: u32 = character_count - 1;
const nose_ink = [3]u8{ 0x3a, 0x25, 0x1b };
const pink_ink = [3]u8{ 0xf0, 0xa4, 0x9c };
const sprite_anchor: Point = .{ 0.5, 0.38 };
const sprite_width_eyes: f32 = 4.5;
const talking_hold_seconds: f32 = 0.25;
const talking_open: f32 = 0.2;
const white_ink = [3]u8{ 0xff, 0xff, 0xff };

const side_left: Side = .{
    .blink = .eye_blink_left,
    .brow_down = .brow_down_left,
    .brow_outer_up = .brow_outer_up_left,
    .look_down = .eye_look_down_left,
    .look_in = .eye_look_in_left,
    .look_out = .eye_look_out_left,
    .look_up = .eye_look_up_left,
    .wide = .eye_wide_left,
};

const side_right: Side = .{
    .blink = .eye_blink_right,
    .brow_down = .brow_down_right,
    .brow_outer_up = .brow_outer_up_right,
    .look_down = .eye_look_down_right,
    .look_in = .eye_look_in_right,
    .look_out = .eye_look_out_right,
    .look_up = .eye_look_up_right,
    .wide = .eye_wide_right,
};

const sides_mirrored = [2]Side{ side_left, side_right };
const sides_plain = [2]Side{ side_right, side_left };

const ears = [_]Shape{
    disc(.{ .center = .{ -1.4, -1.3 }, .color = fur_ink, .radius = 0.55 }),
    disc(.{ .center = .{ 1.4, -1.3 }, .color = fur_ink, .radius = 0.55 }),
    disc(.{ .center = .{ -1.4, -1.3 }, .color = pink_ink, .radius = 0.3 }),
    disc(.{ .center = .{ 1.4, -1.3 }, .color = pink_ink, .radius = 0.3 }),
};

const skull = slab(.{
    .center = .{ 0, 0.2 },
    .color = fur_ink,
    .half = .{ 1.8, 1.7 },
    .radius = 1.5,
});

const muzzle = slab(.{
    .center = .{ 0, 1 },
    .color = cream_ink,
    .half = .{ 0.72, 0.52 },
    .radius = 0.52,
});

const nose = slab(.{
    .center = .{ 0, 0.68 },
    .color = nose_ink,
    .half = .{ 0.16, 0.1 },
    .radius = 0.1,
});

const body = [_]Shape{
    slab(.{ .center = .{ 0, 3.9 }, .color = fur_ink, .half = .{ 2.5, 2 }, .radius = 1.3 }),
    disc(.{ .center = .{ 0, 4.2 }, .color = cream_ink, .radius = 1.3 }),
};

comptime {
    assert(character_count <= Overlay.shapes_max);
    assert(mouth_point_count >= 3);
    assert(mouth_point_count <= geometry.polygon_points_max);
    assert(eye_half_height_min < eye_half_height);
    assert(blink_ramp.low < blink_closed);
    assert(blink_closed < blink_ramp.high);
}

pub fn reset(avatar: *Avatar) void {
    assert(talking_hold_seconds > 0);
    assert(talking_open > 0);

    avatar.talking_hold = 0;
}

pub fn draw(avatar: *Avatar, request: *const Request) void {
    assert(request.kind != .none);
    assert(request.interval > 0);
    assert(request.target.len == request.overlay.extent.bytes());

    const head = Style.head_of(request.marks, request.overlay) orelse return;

    switch (request.kind) {
        .none => unreachable,
        .character => character_draw(request, &head),
        .image => {
            const talking = avatar.talking_update(request.scores, request.interval);
            const sprites = request.sprites orelse return;
            const blink = blink_of(request.scores) > blink_closed;
            const sprite = sprite_of(sprites, .{ .blink = blink, .talking = talking });
            const placement = sprite_placement(&head, sprite);

            const stamp: Overlay.Stamp = .{
                .opacity = 1,
                .placement = &placement,
                .sprite = sprite,
            };

            request.overlay.sprite_draw(request.target, &stamp);
        },
        .portrait => {},
    }
}

fn talking_update(avatar: *Avatar, scores: *const Scores, interval: f32) bool {
    assert(interval > 0);
    assert(avatar.talking_hold >= 0);

    if (scores.of(.jaw_open) >= talking_open) {
        avatar.talking_hold = talking_hold_seconds;
    } else {
        avatar.talking_hold = @max(avatar.talking_hold - interval, 0);
    }

    assert(avatar.talking_hold <= talking_hold_seconds);

    return avatar.talking_hold > 0;
}

fn blink_of(scores: *const Scores) f32 {
    assert(scores.values.len == engine.Blendshapes.shape_count);
    assert(blink_closed > 0);

    return @max(scores.of(.eye_blink_left), scores.of(.eye_blink_right));
}

fn sprite_of(sprites: *const Sprites, state: State) *const picture.Sprite {
    assert(sprites.idle.valid());
    assert(@sizeOf(State) == 2);

    if (state.talking) {
        if (state.blink) {
            if (sprites.talking_blink) |*sprite| return sprite;
        }

        if (sprites.talking) |*sprite| return sprite;
    }

    if (state.blink) {
        if (sprites.blink) |*sprite| return sprite;
    }

    return &sprites.idle;
}

fn sprite_placement(head: *const Style.Head, sprite: *const picture.Sprite) Overlay.Placement {
    assert(sprite.valid());
    assert(head.crown.scale[0] > 0);

    const columns: f32 = @floatFromInt(sprite.width);
    const rows: f32 = @floatFromInt(sprite.height);
    const width = head.crown.scale[0] * sprite_width_eyes;
    const height = width * rows / columns;
    const axis = head.eyes.axis;
    const down = geometry.perpendicular(axis);
    const across = axis * geometry.splat(sprite_anchor[0] * width);
    const along = down * geometry.splat(sprite_anchor[1] * height);

    const result: Overlay.Placement = .{
        .axis = axis,
        .origin = head.eyes.origin - across - along,
        .scale = .{ width, height },
    };

    assert(result.scale[1] > 0);

    return result;
}

fn character_draw(request: *const Request, head: *const Style.Head) void {
    assert(request.kind == .character);
    assert(head.eyes.scale[1] > 0);

    const expression = expression_of(request.scores, request.overlay.mirror);
    var mouth: [mouth_point_count]Point = undefined;
    var shapes: [character_count]Shape = undefined;

    character_build(&expression, &mouth, &shapes);

    if (request.lips) |color| shapes[mouth_shape].color = color;

    const upright: Overlay.Placement = .{
        .axis = .{ 1, 0 },
        .origin = head.eyes.origin,
        .scale = head.crown.scale,
    };

    request.overlay.draw(request.target, &body, &upright);
    request.overlay.draw(request.target, &shapes, &head.eyes);
}

fn expression_of(scores: *const Scores, mirror: bool) Expression {
    assert(scores.values.len == engine.Blendshapes.shape_count);
    assert(@sizeOf(Side) == 8);

    const sides = if (mirror) sides_mirrored else sides_plain;
    const outward = [2]f32{ -1, 1 };
    var result: Expression = undefined;

    for (&result.eyes, sides, outward) |*eye, side, direction| {
        const look_across = scores.of(side.look_out) - scores.of(side.look_in);
        const look_down = scores.of(side.look_down) - scores.of(side.look_up);
        const open = 1 - blink_ramp.at(scores.of(side.blink));

        eye.* = .{
            .brow_down = scores.of(side.brow_down),
            .brow_outer_up = scores.of(side.brow_outer_up),
            .gaze = .{ look_across * direction, look_down },
            .openness = open * (1 + 0.25 * scores.of(side.wide)),
        };
    }

    result.brow_inner_up = scores.of(.brow_inner_up);
    result.frown = (scores.of(.mouth_frown_left) + scores.of(.mouth_frown_right)) * 0.5;
    result.jaw_open = scores.of(.jaw_open);
    result.pucker = @max(scores.of(.mouth_pucker), scores.of(.mouth_funnel));
    result.smile = (scores.of(.mouth_smile_left) + scores.of(.mouth_smile_right)) * 0.5;

    assert(result.smile <= 1);

    return result;
}

fn character_build(
    expression: *const Expression,
    mouth: *[mouth_point_count]Point,
    shapes: *[character_count]Shape,
) void {
    assert(expression.jaw_open >= 0);
    assert(expression.smile >= 0);

    const blush: f32 = 0.3 + 0.45 * expression.smile;

    shapes[0..4].* = ears;
    shapes[4] = skull;
    shapes[5] = muzzle;
    shapes[6] = blush_of(.{ -1.15, 0.85 }, blush);
    shapes[7] = blush_of(.{ 1.15, 0.85 }, blush);

    for (expression.eyes, [2]f32{ -0.5, 0.5 }, 0..) |eye, column, index| {
        const brow_inner_up = expression.brow_inner_up;

        eye_build(&eye, column, shapes[8 + index * 4 ..][0..4]);
        shapes[16 + index] = brow_of(&eye, .{ .column = column, .inner_up = brow_inner_up });
    }

    mouth_build(expression, mouth);

    shapes[18] = nose;
    shapes[mouth_shape] = .{ .color = mouth_ink, .form = .{ .polygon = mouth }, .opacity = 1 };
}

fn blush_of(center: Point, opacity: f32) Shape {
    assert(opacity > 0);
    assert(opacity <= 1);
    assert(@abs(center[0]) > 0.5 + eye_half_width);

    var result = disc(.{ .center = center, .color = blush_ink, .radius = 0.28 });

    result.opacity = opacity;

    return result;
}

fn eye_build(eye: *const Eye, column: f32, shapes: *[4]Shape) void {
    assert(eye.openness >= 0);
    assert(@abs(column) == 0.5);

    const height = @max(eye_half_height * eye.openness, eye_half_height_min);
    const center: Point = .{ column, 0 };
    const shown = std.math.clamp((height - eye_half_height_min) / 0.04, 0, 1);
    const reach: Point = .{ eye_half_width - 0.12, @max(height - 0.12, 0) };
    const pupil = center + std.math.clamp(eye.gaze * Point{ 0.12, 0.1 }, -reach, reach);
    const pupil_radius = @min(0.15, height);
    const glint_center = pupil + Point{ 0.055, -0.065 };

    const lash: Overlay.Box = .{
        .center = center,
        .half = .{ eye_half_width + 0.045, height + 0.045 },
        .radius = @min(eye_half_width, height) + 0.045,
        .stroke = 0,
    };

    const white: Overlay.Box = .{
        .center = center,
        .half = .{ eye_half_width, height },
        .radius = @min(eye_half_width, height),
        .stroke = 0,
    };

    shapes[0] = .{ .color = lash_ink, .form = .{ .box = lash }, .opacity = 1 };
    shapes[1] = .{ .color = white_ink, .form = .{ .box = white }, .opacity = shown };
    shapes[2] = disc(.{ .center = pupil, .color = lash_ink, .radius = pupil_radius });
    shapes[2].opacity = shown;
    shapes[3] = disc(.{ .center = glint_center, .color = white_ink, .radius = 0.045 });
    shapes[3].opacity = shown;
}

fn brow_of(eye: *const Eye, brow: Brow) Shape {
    assert(@abs(brow.column) == 0.5);
    assert(brow.inner_up >= 0);

    const outward: f32 = if (brow.column < 0) -1 else 1;
    const inner_row = -0.48 - 0.22 * brow.inner_up + 0.12 * eye.brow_down;
    const outer_row = -0.5 - 0.18 * eye.brow_outer_up + 0.04 * eye.brow_down;

    const segment: Overlay.Segment = .{
        .first = .{ 0.24 * outward, inner_row },
        .radius = 0.065,
        .second = .{ 0.78 * outward, outer_row },
    };

    return .{ .color = brow_ink, .form = .{ .segment = segment }, .opacity = 1 };
}

fn mouth_build(expression: *const Expression, mouth: *[mouth_point_count]Point) void {
    assert(expression.pucker >= 0);
    assert(expression.frown >= 0);

    const width = 0.34 * (1 + 0.55 * expression.smile - 0.45 * expression.pucker);
    const curve = 0.22 * expression.smile - 0.15 * expression.frown;
    const thickness = 0.055 + 0.55 * expression.jaw_open + 0.16 * expression.pucker;
    const last: f32 = @floatFromInt(mouth_edge_count - 1);

    for (0..mouth_edge_count) |index| {
        const step: f32 = @floatFromInt(index);
        const share = -1 + 2 * step / last;
        const middle = mouth_center - curve * (share * share - 0.5);
        const rim = @sqrt(@max(1 - share * share, 0));

        mouth[index] = .{ share * width, middle - 0.25 * thickness * rim };
    }

    for (1..mouth_edge_count - 1) |index| {
        const step: f32 = @floatFromInt(mouth_edge_count - 1 - index);
        const share = -1 + 2 * step / last;
        const middle = mouth_center - curve * (share * share - 0.5);
        const rim = @sqrt(1 - share * share);

        mouth[mouth_edge_count - 1 + index] = .{ share * width, middle + 0.75 * thickness * rim };
    }

    assert(width > 0);
}

fn slab(part: Slab) Shape {
    assert(part.radius <= @min(part.half[0], part.half[1]));
    assert(part.radius >= 0);

    const box: Overlay.Box = .{
        .center = part.center,
        .half = part.half,
        .radius = part.radius,
        .stroke = 0,
    };

    return .{ .color = part.color, .form = .{ .box = box }, .opacity = 1 };
}

fn disc(part: Disc) Shape {
    assert(part.radius > 0);
    assert(std.math.isFinite(part.center[0]));

    const circle: Overlay.Circle = .{ .center = part.center, .radius = part.radius, .stroke = 0 };

    return .{ .color = part.color, .form = .{ .circle = circle }, .opacity = 1 };
}

const testing = std.testing;
const face_parity = @import("../testing/face_parity.zig");

const Scene = struct {
    bytes: [extent.bytes()]u8,

    const extent: frame.Extent = .{ .height = 256, .width = 256 };
    const grey = [4]u8{ 126, 128, 126, 128 };

    fn clear(scene: *Scene) void {
        assert(scene.bytes.len == extent.bytes());
        assert(scene.bytes.len % 4 == 0);

        @memset(std.mem.bytesAsSlice([4]u8, &scene.bytes), grey);
    }

    fn count(scene: *const Scene, color: [3]u8) u32 {
        assert(scene.bytes.len == extent.bytes());
        assert(color.len == 3);

        var result: u32 = 0;

        for (std.mem.bytesAsSlice([4]u8, &scene.bytes)) |pair| {
            for ([2]u8{ pair[0], pair[2] }) |luma| {
                const rgb = engine.cpu.rgb_of(.{ .blue = pair[1], .luma = luma, .red = pair[3] });
                var near = true;

                for (rgb, color) |channel, byte| {
                    const level: f32 = @as(f32, @floatFromInt(byte)) / 255;

                    if (@abs(channel - level) > 0.06) near = false;
                }

                if (near) result += 1;
            }
        }

        assert(result <= extent.width * extent.height);

        return result;
    }
};

fn scene_draw(scene: *Scene, kind: Kind, scores: *const Scores) void {
    assert(kind != .none);
    assert(scores.values.len == engine.Blendshapes.shape_count);

    const marks = face_parity.mesh_landmarks();
    const overlay: Overlay = .{ .crop = null, .extent = Scene.extent, .mirror = false };
    var avatar: Avatar = undefined;

    const request: Request = .{
        .interval = 1.0 / 30.0,
        .kind = kind,
        .lips = null,
        .marks = &marks,
        .overlay = &overlay,
        .scores = scores,
        .sprites = null,
        .target = &scene.bytes,
    };

    avatar.reset();
    scene.clear();
    avatar.draw(&request);
}

const Flat = struct {
    alpha: [4]u8,
    colors: [12]u8,

    fn of(color: [3]u8) Flat {
        assert(color.len == 3);
        assert(@sizeOf(Flat) == 16);

        return .{ .alpha = @splat(255), .colors = color ++ color ++ color ++ color };
    }

    fn sprite(flat: *const Flat) picture.Sprite {
        assert(flat.alpha[0] == 255);
        assert(flat.colors.len == 12);

        return .{ .alpha = &flat.alpha, .colors = &flat.colors, .height = 2, .width = 2 };
    }
};

const Shown = struct {
    avatar: *Avatar,
    jaw_open: f32,
    blink: f32,
    sprites: *const Sprites,
};

fn shown_color(scene: *Scene, shown: *const Shown) [3]f32 {
    assert(shown.jaw_open >= 0);
    assert(shown.blink >= 0);

    const marks = face_parity.mesh_landmarks();
    const overlay: Overlay = .{ .crop = null, .extent = Scene.extent, .mirror = false };
    var scores: Scores = .{ .values = @splat(0) };

    scores.values[@backingInt(Blendshape.jaw_open)] = shown.jaw_open;
    scores.values[@backingInt(Blendshape.eye_blink_left)] = shown.blink;

    const request: Request = .{
        .interval = 1.0 / 30.0,
        .kind = .image,
        .lips = null,
        .marks = &marks,
        .overlay = &overlay,
        .scores = &scores,
        .sprites = shown.sprites,
        .target = &scene.bytes,
    };

    scene.clear();
    shown.avatar.draw(&request);

    const head = Style.head_of(&marks, &overlay).?;
    const column: u32 = @intFromFloat(head.eyes.origin[0]);
    const row: u32 = @intFromFloat(head.eyes.origin[1]);
    const pair = scene.bytes[row * Scene.extent.stride() + (column & ~@as(u32, 1)) * 2 ..][0..4];

    return engine.cpu.rgb_of(.{ .blue = pair[1], .luma = pair[0], .red = pair[3] });
}

test "the picture talks while the jaw is open, holds briefly after, and blinks with the eyes" {
    const scene = try testing.allocator.create(Scene);
    defer testing.allocator.destroy(scene);

    const idle = Flat.of(.{ 0xff, 0, 0 });
    const talking = Flat.of(.{ 0, 0xff, 0 });
    const blink = Flat.of(.{ 0, 0, 0xff });
    const talking_blink = Flat.of(.{ 0xff, 0xff, 0 });

    var sprites: Sprites = .{
        .blink = blink.sprite(),
        .idle = idle.sprite(),
        .talking = talking.sprite(),
        .talking_blink = talking_blink.sprite(),
    };

    var avatar: Avatar = undefined;

    avatar.reset();

    const quiet: Shown = .{ .avatar = &avatar, .blink = 0, .jaw_open = 0, .sprites = &sprites };
    var open = quiet;
    var winking = quiet;
    var both = quiet;

    open.jaw_open = 0.5;
    winking.blink = 0.9;
    both.blink = 0.9;
    both.jaw_open = 0.5;

    try testing.expect(shown_color(scene, &quiet)[0] > 0.9);
    try testing.expect(shown_color(scene, &open)[1] > 0.9);
    try testing.expect(shown_color(scene, &quiet)[1] > 0.9);

    for (0..8) |_| _ = shown_color(scene, &quiet);

    try testing.expect(shown_color(scene, &quiet)[0] > 0.9);
    try testing.expect(shown_color(scene, &winking)[2] > 0.9);

    const yellow = shown_color(scene, &both);

    try testing.expect(yellow[0] > 0.9);
    try testing.expect(yellow[1] > 0.9);

    sprites.talking_blink = null;

    try testing.expect(shown_color(scene, &both)[1] > 0.9);
    try testing.expect(shown_color(scene, &both)[0] < 0.1);

    sprites = .{ .blink = null, .idle = idle.sprite(), .talking = null, .talking_blink = null };

    try testing.expect(shown_color(scene, &both)[0] > 0.9);
}

test Avatar {
    const scene = try testing.allocator.create(Scene);
    defer testing.allocator.destroy(scene);

    const neutral: Scores = .{ .values = @splat(0) };

    scene_draw(scene, .character, &neutral);

    try testing.expect(scene.count(fur_ink) > 4000);
    try testing.expect(scene.count(white_ink) > 50);
}

test "a blink hides the whites of the eyes and an open jaw grows the mouth" {
    const scene = try testing.allocator.create(Scene);
    defer testing.allocator.destroy(scene);

    var scores: Scores = .{ .values = @splat(0) };

    scene_draw(scene, .character, &scores);

    const whites_open = scene.count(white_ink);
    const mouth_closed = scene.count(mouth_ink);

    try testing.expect(whites_open > 100);
    try testing.expect(mouth_closed > 0);

    scores.values[@backingInt(Blendshape.eye_blink_left)] = 0.9;
    scores.values[@backingInt(Blendshape.eye_blink_right)] = 0.9;
    scene_draw(scene, .character, &scores);

    const whites_closed = scene.count(white_ink);

    scores = .{ .values = @splat(0) };
    scores.values[@backingInt(Blendshape.jaw_open)] = 0.8;
    scene_draw(scene, .character, &scores);

    const mouth_open = scene.count(mouth_ink);

    try testing.expect(whites_closed * 20 < whites_open);
    try testing.expect(mouth_open > 3 * mouth_closed);
}
