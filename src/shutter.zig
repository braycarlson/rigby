const std = @import("std");

const ghost = @import("ghost");

const engine = @import("engine.zig");
const theme = @import("theme.zig");

const Allocator = std.mem.Allocator;
const Color = ghost.Color;
const assert = std.debug.assert;

const Shutter = @This();

document: *Document,
faces: *ghost.Faces,
pixels: []u32,
scratch: *ghost.svg.Scratch,

pub const Extent = struct {
    height: u32,
    width: u32,
};

pub const Error = ghost.svg.Error;
pub const InitError = ghost.Face.Error || Allocator.Error;

const Document = ghost.svg.DocumentType(.{
    .nodes_max = 16,
    .properties_max = 64,
    .coordinates_max = 128,
    .text_bytes_max = 128,
    .pixels_max = 16,
});

const Placement = struct {
    column: u32,
    composition: Extent,
    extent: Extent,
    row: u32,
};

pub const label = "Shutter closed";
pub const rows_per_scale: u32 = 360;
const composition_height_max: u32 = 400;
const composition_width_max: u32 = 640;
const group_logical: u32 = 3 * theme.icon_size + theme.card_title_gap + 13 + 8;

const muted_hex = std.fmt.comptimePrint(
    "#{x:0>2}{x:0>2}{x:0>2}",
    .{ theme.night_text_muted.red, theme.night_text_muted.green, theme.night_text_muted.blue },
);

const scale_whole_max: u32 = @intFromFloat(theme.scale_max);

const stage_hex = std.fmt.comptimePrint(
    "#{x:0>2}{x:0>2}{x:0>2}",
    .{ theme.night_stage.red, theme.night_stage.green, theme.night_stage.blue },
);

const svg_bytes_max: u32 = 1024;

const svg_template =
    "<svg xmlns='http://www.w3.org/2000/svg' width='{d}' height='{d}' " ++
    "viewBox='0 0 {d:.2} {d:.2}'>" ++
    "<rect width='{d:.2}' height='{d:.2}' fill='" ++ stage_hex ++ "'/>" ++
    "<g transform='translate({d:.2},{d:.2}) scale({d:.4})' fill='none' " ++
    "stroke='" ++ muted_hex ++ "' stroke-width='2.4' stroke-linecap='round' " ++
    "stroke-linejoin='round'>" ++
    "<rect x='3' y='8' width='19' height='16' rx='4'/>" ++
    "<path d='M22 14 L29 10 L29 22 L22 18 M4 4 L28 28'/>" ++
    "</g>" ++
    "<text x='{d:.2}' y='{d:.2}' text-anchor='middle' font-size='13' fill='" ++
    muted_hex ++ "'>" ++
    label ++ "</text></svg>";

comptime {
    assert(composition_width_max % 2 == 0);
    assert(group_logical * scale_whole_max <= composition_height_max);
    assert(label.len > 0);
}

pub fn init(shutter: *Shutter, allocator: Allocator) InitError!void {
    assert(composition_width_max * composition_height_max > 0);
    assert(svg_bytes_max >= 512);

    const face = try ghost.Face.init(@embedFile("font_medium"), &.{
        .axes = &.{},
        .collection_index = 0,
        .named_instance = 0,
        .stretch = null,
        .weight = null,
    });

    shutter.faces = try allocator.create(ghost.Faces);
    errdefer allocator.destroy(shutter.faces);

    shutter.faces.init(&face);

    shutter.document = try allocator.create(Document);
    errdefer allocator.destroy(shutter.document);

    shutter.scratch = try allocator.create(ghost.svg.Scratch);
    errdefer allocator.destroy(shutter.scratch);

    shutter.pixels = try allocator.alloc(u32, composition_width_max * composition_height_max);

    assert(shutter.pixels.len == composition_width_max * composition_height_max);
}

pub fn deinit(shutter: *Shutter, allocator: Allocator) void {
    assert(shutter.pixels.len == composition_width_max * composition_height_max);
    assert(composition_width_max > 0);

    allocator.free(shutter.pixels);
    allocator.destroy(shutter.scratch);
    allocator.destroy(shutter.document);
    allocator.destroy(shutter.faces);
}

pub fn render(shutter: *Shutter, extent: Extent, target: []u8) Error!void {
    assert(extent.width % 2 == 0);
    assert(target.len == @as(usize, extent.width) * extent.height * 2);

    const scale = scale_of(extent.height);

    const composition: Extent = .{
        .height = @min(extent.height, composition_height_max),
        .width = @min(extent.width, composition_width_max),
    };

    const stage = try shutter.composition_draw(composition, scale);

    const placement: Placement = .{
        .column = @divFloor(extent.width - composition.width, 4) * 2,
        .composition = composition,
        .extent = extent,
        .row = @divFloor(extent.height - composition.height, 2),
    };

    frame_fill(target, stage);
    shutter.composition_copy(&placement, target);
}

fn composition_draw(shutter: *Shutter, composition: Extent, scale: f32) Error!Color {
    assert(composition.width <= composition_width_max);
    assert(composition.height <= composition_height_max);
    assert(scale >= theme.scale_min);
    assert(scale <= theme.scale_max);

    const view_width: f32 = @as(f32, @floatFromInt(composition.width)) / scale;
    const view_height: f32 = @as(f32, @floatFromInt(composition.height)) / scale;
    const icon_side: f32 = @floatFromInt(theme.icon_size * 3);
    const gap: f32 = @floatFromInt(theme.card_title_gap);
    const text_height: f32 = 13;
    const group_height: f32 = icon_side + gap + text_height;
    const top: f32 = (view_height - group_height) * 0.5;
    const icon_left: f32 = (view_width - icon_side) * 0.5;
    const icon_scale: f32 = icon_side / 32.0;
    const text_x: f32 = view_width * 0.5;
    const text_y: f32 = top + icon_side + gap + text_height * 0.82;
    var buffer: [svg_bytes_max]u8 = undefined;

    const printed = std.mem.print(
        &buffer,
        svg_template,
        .{
            composition.width,
            composition.height,
            view_width,
            view_height,
            view_width,
            view_height,
            icon_left,
            top,
            icon_scale,
            text_x,
            text_y,
        },
    ) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    };

    try shutter.document.parse(printed);

    const pixels = shutter.pixels[0 .. composition.width * composition.height];

    const image = ghost.Image.init(pixels, .{
        .height = composition.height,
        .width = composition.width,
    });

    const fonts: ghost.svg.Fonts = .{ .faces = shutter.faces };

    shutter.document.render(shutter.scratch, image, .{
        .fonts = &fonts,
        .scaling = .stretched,
    });

    const stage = theme.night_stage;

    assert(stage.alpha == 255);

    return stage;
}

fn composition_copy(shutter: *const Shutter, placement: *const Placement, target: []u8) void {
    assert(placement.column % 2 == 0);
    assert(placement.column + placement.composition.width <= placement.extent.width);
    assert(placement.row + placement.composition.height <= placement.extent.height);
    assert(target.len == @as(usize, placement.extent.width) * placement.extent.height * 2);

    const composition = placement.composition;
    const stride = @as(usize, placement.extent.width) * 2;
    const pairs = @divExact(composition.width, 2);

    for (0..composition.height) |row| {
        const source = shutter.pixels[row * composition.width ..][0..composition.width];
        const offset = (placement.row + row) * stride + @as(usize, placement.column) * 2;
        const line = target[offset..][0 .. pairs * 4];

        for (0..pairs) |pair| {
            const left = unit_of(@bitCast(source[pair * 2]));
            const right = unit_of(@bitCast(source[pair * 2 + 1]));

            line[pair * 4 ..][0..4].* = engine.cpu.pack(&.{ .left = left, .right = right });
        }
    }
}

fn frame_fill(target: []u8, color: Color) void {
    assert(target.len % 4 == 0);
    assert(color.alpha == 255);

    const unit = unit_of(color);
    const pair = engine.cpu.pack(&.{ .left = unit, .right = unit });

    @memset(std.mem.bytesAsSlice([4]u8, target), pair);
}

fn unit_of(color: Color) [3]f32 {
    assert(@sizeOf(Color) == 4);
    assert(color.alpha > 0);

    const scale: f32 = 1.0 / 255.0;

    return .{
        @as(f32, @floatFromInt(color.red)) * scale,
        @as(f32, @floatFromInt(color.green)) * scale,
        @as(f32, @floatFromInt(color.blue)) * scale,
    };
}

fn scale_of(height: u32) f32 {
    assert(height > 0);
    assert(rows_per_scale > 0);

    const rows: f32 = @floatFromInt(height);
    const unit: f32 = @floatFromInt(rows_per_scale);
    const result = std.math.clamp(rows / unit, theme.scale_min, theme.scale_max);

    assert(result >= theme.scale_min);
    assert(result <= theme.scale_max);

    return result;
}

const testing = std.testing;

const Drawn = struct {
    bottom: u32,
    count: u32,
    left: u32,
    luma_max: u8,
    right: u32,
    top: u32,
};

fn drawn_of(frame: []const u8, extent: Extent, background: [4]u8) Drawn {
    assert(frame.len == @as(usize, extent.width) * extent.height * 2);
    assert(extent.width % 2 == 0);
    assert(background[0] >= 16);

    var result: Drawn = .{
        .bottom = 0,
        .count = 0,
        .left = extent.width,
        .luma_max = 0,
        .right = 0,
        .top = extent.height,
    };

    for (0..extent.height) |row| {
        for (0..extent.width) |column| {
            const luma = frame[(row * extent.width + column) * 2];

            result.luma_max = @max(result.luma_max, luma);

            if (luma <= background[0] + 4) continue;

            result.count += 1;
            result.left = @min(result.left, @as(u32, @intCast(column)));
            result.right = @max(result.right, @as(u32, @intCast(column)));
            result.top = @min(result.top, @as(u32, @intCast(row)));
            result.bottom = @max(result.bottom, @as(u32, @intCast(row)));
        }
    }

    return result;
}

test "the shutter frame centres the camera-off icon and label on the stage colour at any size" {
    const allocator = testing.allocator;
    const shutter = try allocator.create(Shutter);
    defer allocator.destroy(shutter);

    try shutter.init(allocator);
    defer shutter.deinit(allocator);

    const stage = unit_of(theme.night_stage);
    const muted = unit_of(theme.night_text_muted);
    const background = engine.cpu.pack(&.{ .left = stage, .right = stage });
    const ink = engine.cpu.pack(&.{ .left = muted, .right = muted });
    const sizes = [_]Extent{ .{ .height = 480, .width = 640 }, .{ .height = 1080, .width = 1920 } };
    var heights: [sizes.len]u32 = undefined;

    for (sizes, &heights) |extent, *height| {
        const frame = try allocator.alloc(u8, @as(usize, extent.width) * extent.height * 2);
        defer allocator.free(frame);

        try shutter.render(extent, frame);

        const drawn = drawn_of(frame, extent, background);

        try testing.expectEqual(background, frame[0..4].*);
        try testing.expectEqual(background, frame[frame.len - 4 ..][0..4].*);
        try testing.expect(drawn.count > 500);
        try testing.expect(drawn.luma_max <= ink[0] + 1);
        try testing.expect(drawn.luma_max + 2 >= ink[0]);

        const middle_column = @divFloor(drawn.left + drawn.right, 2);
        const middle_row = @divFloor(drawn.top + drawn.bottom, 2);
        const column_offset = @as(i64, middle_column) - @divExact(extent.width, 2);
        const row_offset = @as(i64, middle_row) - @divExact(extent.height, 2);

        try testing.expect(@abs(column_offset) <= 4);
        try testing.expect(@abs(row_offset) <= @divFloor(extent.height, 20));

        height.* = drawn.bottom - drawn.top;
    }

    const tall: f32 = @floatFromInt(heights[1]);
    const short: f32 = @floatFromInt(heights[0]);
    const scale_tall: f32 = scale_of(sizes[1].height);
    const scale_short: f32 = scale_of(sizes[0].height);

    try testing.expectApproxEqRel(scale_tall / scale_short, tall / short, 0.1);
}
