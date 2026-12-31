const std = @import("std");

const engine = @import("engine.zig");
const png = @import("png.zig");

const assert = std.debug.assert;
const testing = std.testing;

const Grade = @This();

chroma: [2][2]i16,
curve: [256]u8,
shading: Shading,
tints: [256][2]i8,

pub const Look = enum(u8) {
    none = 0,
    warm = 1,
    cool = 2,
    film = 3,
    teal_orange = 4,
    faded = 5,
    noir = 6,
    vivid = 7,
    vintage = 8,
    clarendon = 9,
    gingham = 10,
    moon = 11,
    lark = 12,
    reyes = 13,
    slumber = 14,
    aden = 15,
    perpetua = 16,
    mayfair = 17,
    rise = 18,
    hudson = 19,
    valencia = 20,
    x_pro_ii = 21,
    willow = 22,
    lo_fi = 23,
    inkwell = 24,
    nashville = 25,
    stinson = 26,
    brannan = 27,
    brooklyn = 28,
    toaster = 29,
    walden = 30,
    @"1977" = 31,
    kelvin = 32,
    maven = 33,
};

pub const Frame = struct {
    height: u32,
    width: u32,
};

const Line = struct {
    frame: Frame,
    row: u32,
    source: []const u8,
    target: []u8,
};

const Reach = struct {
    center: [2]f32,
    scale: f32,
};

const Recipe = struct {
    black: f32,
    contrast: f32,
    gamma: f32,
    highlights: [2]f32,
    hue: f32 = 0,
    midtones: [2]f32,
    saturation: f32,
    shadows: [2]f32,
    vignette: Vignette = .none,
    white: f32,
};

const Shading = struct {
    active: bool,
    center: [2]f32,
    darkness: i32,
    edges: [edge_steps]u16,
    protection: [256]u16,
    shape: Shape,
    tint: [2]i32,
};

const Shade = struct {
    darkness: i32,
    weight: i32,
};

const Shape = enum {
    radial,
    vertical,
};

const Vignette = struct {
    center: [2]f32,
    darkness: f32,
    protection: f32,
    radius: f32,
    shape: Shape,
    tint: [2]f32,

    const none: Vignette = .{
        .center = .{ 0.5, 0.5 },
        .darkness = 0,
        .protection = 0,
        .radius = 0,
        .shape = .radial,
        .tint = .{ 0, 0 },
    };

    fn active(vignette: *const Vignette) bool {
        assert(vignette.darkness >= 0);
        assert(vignette.darkness <= 1);

        if (vignette.darkness > 0) return true;
        if (vignette.tint[0] != 0) return true;

        return vignette.tint[1] != 0;
    }
};

pub const look_count = std.enums.values(Look).len;
const amber = [3]f32{ 1, 0.62, 0.22 };
const azure = [3]f32{ 0.2, 0.5, 1 };
const black_min: f32 = -0.6;
const chroma_centered_max: i32 = 768;
const chroma_high: i32 = 240;
const chroma_low: i32 = 16;
const chroma_range: f32 = 112;
const chroma_unit: i32 = 256;
const chroma_weight_max: i32 = 640;
const edge_steps: u32 = 256;
const luma_black: f32 = 16;
const luma_high: i32 = 235;
const luma_low: i32 = 16;
const luma_range: f32 = 219;
const neutral = [2]f32{ 0, 0 };
const orange = [3]f32{ 1, 0.48, 0.12 };
const radians_per_degree: f32 = std.math.pi / 180.0;
const saturation_max: f32 = 2.5;
const shade_unit: i32 = 256;
const teal = [3]f32{ 0, 0.55, 0.62 };
const tint_max: u8 = 64;
const white_max: f32 = 1.6;
const yellow = [3]f32{ 1, 0.86, 0.45 };

const grades = grades: {
    @setEvalBranchQuota(20_000_000);

    var result: [look_count - 1]Grade = undefined;

    for (std.enums.values(Look)[1..], &result) |look, *grade| grade.* = grade_of(&recipe_of(look));

    break :grades result;
};

const recipe_1977: Recipe = .{
    .black = 0.175,
    .contrast = -0.025,
    .gamma = 1.015,
    .highlights = .{ 0.007, 0.011 },
    .hue = -0.522,
    .midtones = .{ 0.016, 0.097 },
    .saturation = 1.232,
    .shadows = .{ 0.072, 0.235 },
    .vignette = .none,
    .white = 1.163,
};

const recipe_aden: Recipe = .{
    .black = 0.045,
    .contrast = 0.066,
    .gamma = 0.9,
    .highlights = .{ 0.013, 0.006 },
    .hue = -21.164,
    .midtones = .{ -0.024, 0.063 },
    .saturation = 0.835,
    .shadows = .{ 0.011, -0.009 },
    .vignette = .none,
    .white = 1.016,
};

const recipe_brannan: Recipe = .{
    .black = -0.052,
    .contrast = 0.281,
    .gamma = 0.88,
    .highlights = .{ -0.072, 0.072 },
    .hue = 1.798,
    .midtones = .{ -0.17, 0.071 },
    .saturation = 0.498,
    .shadows = .{ 0.134, 0.124 },
    .vignette = .none,
    .white = 1.182,
};

const recipe_brooklyn: Recipe = .{
    .black = 0.033,
    .contrast = 0.638,
    .gamma = 0.671,
    .highlights = .{ 0.065, 0.037 },
    .hue = -0.183,
    .midtones = .{ -0.113, -0.161 },
    .saturation = 1.1,
    .shadows = .{ 0.018, 0.012 },
    .vignette = .{
        .center = .{ 0.5, 0.5 },
        .darkness = 0,
        .protection = 0,
        .radius = 0.705,
        .shape = .radial,
        .tint = .{ 0.06, 0.124 },
    },
    .white = 0.979,
};

const recipe_clarendon: Recipe = .{
    .black = -0.095,
    .contrast = 0.136,
    .gamma = 0.925,
    .highlights = .{ 0.04, 0.015 },
    .hue = -0.7,
    .midtones = .{ 0.095, -0.145 },
    .saturation = 1.761,
    .shadows = .{ -0.01, 0.011 },
    .vignette = .none,
    .white = 1.083,
};

const recipe_cool: Recipe = .{
    .black = 0.01,
    .contrast = 0.18,
    .gamma = 1,
    .highlights = tint_of(azure, 0.02),
    .midtones = tint_of(azure, 0.04),
    .saturation = 0.92,
    .shadows = tint_of(azure, 0.06),
    .white = 0.99,
};

const recipe_faded: Recipe = .{
    .black = 0.1,
    .contrast = -0.1,
    .gamma = 0.95,
    .highlights = tint_of(yellow, 0.06),
    .midtones = neutral,
    .saturation = 0.72,
    .shadows = tint_of(azure, 0.04),
    .white = 0.93,
};

const recipe_film: Recipe = .{
    .black = 0.05,
    .contrast = 0.3,
    .gamma = 1.02,
    .highlights = tint_of(amber, 0.05),
    .midtones = neutral,
    .saturation = 0.9,
    .shadows = tint_of(teal, 0.05),
    .white = 0.96,
};

const recipe_gingham: Recipe = .{
    .black = -0.036,
    .contrast = 0.044,
    .gamma = 0.55,
    .highlights = .{ 0.011, -0.001 },
    .hue = -11.34,
    .midtones = .{ 0.086, 0.007 },
    .saturation = 0.992,
    .shadows = .{ 0.017, -0.02 },
    .vignette = .none,
    .white = 1.043,
};

const recipe_hudson: Recipe = .{
    .black = 0.057,
    .contrast = -0.016,
    .gamma = 1.025,
    .highlights = .{ 0.188, -0.055 },
    .hue = -0.773,
    .midtones = .{ 0.065, 0 },
    .saturation = 1.104,
    .shadows = .{ 0.013, -0.01 },
    .vignette = .{
        .center = .{ 0.5, 0.5 },
        .darkness = 0.294,
        .protection = 0,
        .radius = 0.49,
        .shape = .radial,
        .tint = .{ -0.023, 0.023 },
    },
    .white = 0.98,
};

const recipe_inkwell: Recipe = .{
    .black = -0.061,
    .contrast = 0.244,
    .gamma = 0.885,
    .highlights = .{ 0, 0 },
    .hue = 0,
    .midtones = .{ 0, 0 },
    .saturation = 0,
    .shadows = .{ 0, 0 },
    .vignette = .none,
    .white = 1.156,
};

const recipe_kelvin: Recipe = .{
    .black = 0.016,
    .contrast = -0.733,
    .gamma = 1.414,
    .highlights = .{ 0.199, -0.092 },
    .hue = -2.735,
    .midtones = .{ -0.548, 0.55 },
    .saturation = 1.336,
    .shadows = .{ -0.135, 0.008 },
    .vignette = .none,
    .white = 1.506,
};

const recipe_lark: Recipe = .{
    .black = 0.061,
    .contrast = 0.248,
    .gamma = 0.92,
    .highlights = .{ 0.093, -0.021 },
    .hue = -0.371,
    .midtones = .{ 0.066, -0.009 },
    .saturation = 1.11,
    .shadows = .{ 0.004, -0.004 },
    .vignette = .none,
    .white = 1.038,
};

const recipe_lo_fi: Recipe = .{
    .black = -0.213,
    .contrast = 0.041,
    .gamma = 1.037,
    .highlights = .{ -0.014, 0.012 },
    .hue = -0.37,
    .midtones = .{ 0.051, -0.007 },
    .saturation = 1.669,
    .shadows = .{ -0.056, 0 },
    .vignette = .{
        .center = .{ 0.5, 0.5 },
        .darkness = 0.663,
        .protection = 0.636,
        .radius = 0.698,
        .shape = .radial,
        .tint = .{ -0.079, -0.017 },
    },
    .white = 1.241,
};

const recipe_maven: Recipe = .{
    .black = 0.036,
    .contrast = 0.017,
    .gamma = 1.035,
    .highlights = .{ -0.089, 0.077 },
    .hue = 0.527,
    .midtones = .{ -0.11, -0.064 },
    .saturation = 0.85,
    .shadows = .{ 0.005, 0.01 },
    .vignette = .none,
    .white = 0.972,
};

const recipe_mayfair: Recipe = .{
    .black = -0.069,
    .contrast = -0.001,
    .gamma = 0.881,
    .highlights = .{ -0.005, 0.03 },
    .hue = 0.123,
    .midtones = .{ 0.066, 0.085 },
    .saturation = 1.585,
    .shadows = .{ -0.021, -0.001 },
    .vignette = .{
        .center = .{ 0.4, 0.4 },
        .darkness = 1,
        .protection = 0.802,
        .radius = 0.176,
        .shape = .radial,
        .tint = .{ -0.017, -0.043 },
    },
    .white = 1.129,
};

const recipe_moon: Recipe = .{
    .black = 0.167,
    .contrast = 0.99,
    .gamma = 0.895,
    .highlights = .{ 0, 0 },
    .hue = 0,
    .midtones = .{ 0, 0 },
    .saturation = 0,
    .shadows = .{ 0, 0 },
    .vignette = .none,
    .white = 1.014,
};

const recipe_nashville: Recipe = .{
    .black = 0.016,
    .contrast = 0.43,
    .gamma = 0.902,
    .highlights = .{ -0.261, 0.188 },
    .hue = 1.508,
    .midtones = .{ 0.065, -0.054 },
    .saturation = 0.871,
    .shadows = .{ 0.194, -0.081 },
    .vignette = .none,
    .white = 1.022,
};

const recipe_noir: Recipe = .{
    .black = 0,
    .contrast = 0.5,
    .gamma = 1.05,
    .highlights = neutral,
    .midtones = neutral,
    .saturation = 0,
    .shadows = neutral,
    .white = 1,
};

const recipe_perpetua: Recipe = .{
    .black = -0.006,
    .contrast = 0.003,
    .gamma = 0.983,
    .highlights = .{ 0.04, -0.08 },
    .hue = -0.411,
    .midtones = .{ 0.021, -0.152 },
    .saturation = 0.984,
    .shadows = .{ 0.042, -0.067 },
    .vignette = .{
        .center = .{ 0.5, 0.5 },
        .darkness = 0,
        .protection = 0,
        .radius = 0.021,
        .shape = .vertical,
        .tint = .{ -0.103, 0.181 },
    },
    .white = 0.998,
};

const recipe_reyes: Recipe = .{
    .black = 0.092,
    .contrast = 0.171,
    .gamma = 0.771,
    .highlights = .{ -0.021, 0.027 },
    .hue = 0.414,
    .midtones = .{ -0.083, 0.054 },
    .saturation = 0.52,
    .shadows = .{ -0.011, 0.013 },
    .vignette = .none,
    .white = 1.004,
};

const recipe_rise: Recipe = .{
    .black = 0.039,
    .contrast = 0.332,
    .gamma = 0.785,
    .highlights = .{ -0.067, 0.066 },
    .hue = 0.717,
    .midtones = .{ -0.113, 0.065 },
    .saturation = 0.698,
    .shadows = .{ 0.003, -0.003 },
    .vignette = .{
        .center = .{ 0.5, 0.5 },
        .darkness = 0.467,
        .protection = 0.349,
        .radius = 0.475,
        .shape = .radial,
        .tint = .{ 0.025, -0.015 },
    },
    .white = 0.989,
};

const recipe_slumber: Recipe = .{
    .black = 0.054,
    .contrast = 0.057,
    .gamma = 1.119,
    .highlights = .{ -0.028, 0.018 },
    .hue = 1.587,
    .midtones = .{ -0.084, 0.003 },
    .saturation = 0.624,
    .shadows = .{ -0.032, 0.048 },
    .vignette = .none,
    .white = 1.041,
};

const recipe_stinson: Recipe = .{
    .black = 0.144,
    .contrast = 0.006,
    .gamma = 0.946,
    .highlights = .{ 0.005, -0.005 },
    .hue = 0.071,
    .midtones = .{ -0.03, 0.042 },
    .saturation = 0.721,
    .shadows = .{ -0.006, 0.016 },
    .vignette = .none,
    .white = 1.004,
};

const recipe_teal_orange: Recipe = .{
    .black = 0,
    .contrast = 0.32,
    .gamma = 1,
    .highlights = tint_of(orange, 0.08),
    .midtones = tint_of(orange, 0.02),
    .saturation = 1.12,
    .shadows = tint_of(teal, 0.12),
    .white = 1,
};

const recipe_toaster: Recipe = .{
    .black = 0.15,
    .contrast = 0.593,
    .gamma = 0.788,
    .highlights = .{ 0.005, -0.047 },
    .hue = -0.119,
    .midtones = .{ -0.207, 0.224 },
    .saturation = 1.217,
    .shadows = .{ -0.339, 0.346 },
    .vignette = .{
        .center = .{ 0.5, 0.5 },
        .darkness = 0.437,
        .protection = 0.829,
        .radius = 0.073,
        .shape = .radial,
        .tint = .{ 0.338, -0.037 },
    },
    .white = 1.029,
};

const recipe_valencia: Recipe = .{
    .black = 0.004,
    .contrast = 0.071,
    .gamma = 0.936,
    .highlights = .{ -0.085, -0.061 },
    .hue = 0.343,
    .midtones = .{ -0.036, -0.024 },
    .saturation = 0.852,
    .shadows = .{ 0.082, 0.109 },
    .vignette = .none,
    .white = 1.062,
};

const recipe_vintage: Recipe = .{
    .black = 0.06,
    .contrast = 0.2,
    .gamma = 1,
    .highlights = tint_of(yellow, 0.06),
    .midtones = tint_of(amber, 0.07),
    .saturation = 0.6,
    .shadows = tint_of(amber, 0.03),
    .white = 0.95,
};

const recipe_vivid: Recipe = .{
    .black = 0,
    .contrast = 0.28,
    .gamma = 0.97,
    .highlights = neutral,
    .midtones = tint_of(amber, 0.01),
    .saturation = 1.38,
    .shadows = neutral,
    .white = 1,
};

const recipe_walden: Recipe = .{
    .black = 0.077,
    .contrast = 0.013,
    .gamma = 0.974,
    .highlights = .{ -0.121, 0.096 },
    .hue = -10.465,
    .midtones = .{ 0.027, -0.058 },
    .saturation = 1.062,
    .shadows = .{ 0.2, -0.153 },
    .vignette = .none,
    .white = 1.153,
};

const recipe_warm: Recipe = .{
    .black = 0.01,
    .contrast = 0.12,
    .gamma = 0.95,
    .highlights = tint_of(amber, 0.07),
    .midtones = tint_of(amber, 0.05),
    .saturation = 1.08,
    .shadows = tint_of(amber, 0.01),
    .white = 1,
};

const recipe_willow: Recipe = .{
    .black = 0.02,
    .contrast = 0.003,
    .gamma = 0.994,
    .highlights = .{ -0.01, 0.019 },
    .hue = 0,
    .midtones = .{ -0.009, 0.019 },
    .saturation = 0,
    .shadows = .{ -0.01, 0.019 },
    .vignette = .none,
    .white = 0.875,
};

const recipe_x_pro_ii: Recipe = .{
    .black = -0.058,
    .contrast = 0.27,
    .gamma = 1.093,
    .highlights = .{ -0.113, 0.075 },
    .hue = -0.449,
    .midtones = .{ 0.03, 0.021 },
    .saturation = 0.919,
    .shadows = .{ -0.036, 0.004 },
    .vignette = .{
        .center = .{ 0.5, 0.5 },
        .darkness = 1,
        .protection = 0.815,
        .radius = 0.423,
        .shape = .radial,
        .tint = .{ 0.04, -0.072 },
    },
    .white = 1.059,
};

comptime {
    assert(@backingInt(Look.none) == 0);
    assert(look_count == grades.len + 1);
    assert(chroma_low < 128);
    assert(chroma_high > 128);
    assert(edge_steps > 1);
    assert(@as(f32, tint_max) >= chroma_range * 0.55);
}

pub fn of(look: Look) *const Grade {
    assert(look != .none);
    assert(@backingInt(look) < look_count);

    const result = &grades[@backingInt(look) - 1];

    for (result.chroma) |row| {
        for (row) |weight| assert(@abs(weight) <= chroma_weight_max);
    }

    return result;
}

pub fn apply(grade: *const Grade, frame: Frame, source: []const u8, target: []u8) void {
    assert(source.len == target.len);
    assert(source.len == @as(u64, frame.width) * frame.height * 2);
    assert(frame.width % 2 == 0);

    if (!grade.shading.active) return grade.pairs_grade(source, target);

    const row_bytes = @as(usize, frame.width) * 2;

    for (0..frame.height) |row| {
        const start = row * row_bytes;

        const line: Line = .{
            .frame = frame,
            .row = @intCast(row),
            .source = source[start..][0..row_bytes],
            .target = target[start..][0..row_bytes],
        };

        grade.line_shade(&line);
    }
}

fn pairs_grade(grade: *const Grade, source: []const u8, target: []u8) void {
    assert(source.len == target.len);
    assert(source.len % 4 == 0);

    const inputs = std.mem.bytesAsSlice([4]u8, source);
    const outputs = std.mem.bytesAsSlice([4]u8, target);

    for (inputs, outputs) |*input, *output| output.* = grade.pair_of(input);
}

fn line_shade(grade: *const Grade, line: *const Line) void {
    assert(line.source.len == line.target.len);
    assert(line.row < line.frame.height);

    const shading = &grade.shading;
    const inputs = std.mem.bytesAsSlice([4]u8, line.source);
    const outputs = std.mem.bytesAsSlice([4]u8, line.target);
    const down: f32 = @as(f32, @floatFromInt(line.row)) + 0.5;

    switch (shading.shape) {
        .vertical => {
            const height: f32 = @floatFromInt(line.frame.height);
            const edge = shading.edges[step_of(down / height)];

            for (inputs, outputs) |*input, *output| output.* = grade.shade(input, edge);
        },
        .radial => {
            const reach = reach_of(shading, line.frame);
            const offset = down - reach.center[1];
            const offset_squared = offset * offset;

            for (inputs, outputs, 0..) |*input, *output, pair| {
                const across = @as(f32, @floatFromInt(pair * 2 + 1)) - reach.center[0];
                const share = (across * across + offset_squared) * reach.scale;

                output.* = grade.shade(input, shading.edges[step_of(share)]);
            }
        },
    }
}

fn reach_of(shading: *const Shading, frame: Frame) Reach {
    assert(frame.width > 0);
    assert(frame.height > 0);

    const width: f32 = @floatFromInt(frame.width);
    const height: f32 = @floatFromInt(frame.height);
    const center = [2]f32{ shading.center[0] * width, shading.center[1] * height };
    const across = @max(center[0], width - center[0]);
    const down = @max(center[1], height - center[1]);
    const reach_squared: f32 = across * across + down * down;
    const result: Reach = .{ .center = center, .scale = 1.0 / reach_squared };

    assert(result.scale > 0);

    return result;
}

fn step_of(share: f32) u32 {
    assert(share >= 0);
    assert(!std.math.isNan(share));

    const last: f32 = @floatFromInt(edge_steps - 1);
    const result: u32 = @intFromFloat(@min(share, 1) * last + 0.5);

    assert(result < edge_steps);

    return result;
}

fn pair_of(grade: *const Grade, input: *const [4]u8) [4]u8 {
    assert(grade.curve[0] >= luma_low);
    assert(@abs(grade.chroma[0][0]) <= chroma_weight_max);

    const pair = input.*;
    const luma: u9 = @as(u9, pair[0]) + pair[2] + 1;
    const tint = grade.tints[luma >> 1];
    const blue: i32 = @as(i32, pair[1]) - 128;
    const red: i32 = @as(i32, pair[3]) - 128;
    const matrix = &grade.chroma;
    const half = @divExact(chroma_unit, 2);
    const turned_blue = (@as(i32, matrix[0][0]) * blue + @as(i32, matrix[0][1]) * red + half) >> 8;
    const turned_red = (@as(i32, matrix[1][0]) * blue + @as(i32, matrix[1][1]) * red + half) >> 8;

    return .{
        grade.curve[pair[0]],
        chroma_clamped(turned_blue + tint[0]),
        grade.curve[pair[2]],
        chroma_clamped(turned_red + tint[1]),
    };
}

fn chroma_clamped(centered: i32) u8 {
    assert(centered >= -chroma_centered_max);
    assert(centered <= chroma_centered_max);

    const result: u8 = @intCast(std.math.clamp(128 + centered, chroma_low, chroma_high));

    assert(result >= chroma_low);
    assert(result <= chroma_high);

    return result;
}

fn shade(grade: *const Grade, input: *const [4]u8, edge: u16) [4]u8 {
    assert(edge <= shade_unit);
    assert(grade.shading.active);

    const pair = input.*;
    const graded = grade.pair_of(&pair);

    if (edge == 0) return graded;

    const shading = &grade.shading;
    const average: u8 = @intCast((@as(u9, pair[0]) + pair[2] + 1) >> 1);
    const darkness = shading.darkness;
    const left: Shade = .{ .darkness = darkness, .weight = weight_of(shading, edge, pair[0]) };
    const middle: Shade = .{ .darkness = darkness, .weight = weight_of(shading, edge, average) };
    const right: Shade = .{ .darkness = darkness, .weight = weight_of(shading, edge, pair[2]) };

    return .{
        luma_shaded(graded[0], left),
        chroma_shaded(graded[1], middle, shading.tint[0]),
        luma_shaded(graded[2], right),
        chroma_shaded(graded[3], middle, shading.tint[1]),
    };
}

fn weight_of(shading: *const Shading, edge: u16, level: u8) i32 {
    assert(edge <= shade_unit);
    assert(shading.protection[level] <= shade_unit);

    const protection = shading.protection[level];
    const result = (@as(i32, edge) * protection + @divExact(shade_unit, 2)) >> 8;

    assert(result >= 0);
    assert(result <= shade_unit);

    return result;
}

fn luma_shaded(level: u8, amount: Shade) u8 {
    assert(level >= luma_low);
    assert(amount.weight >= 0);
    assert(amount.weight <= shade_unit);
    assert(amount.darkness >= 0);
    assert(amount.darkness <= shade_unit);

    const half = @divExact(shade_unit, 2);
    const kept = shade_unit - ((amount.darkness * amount.weight + half) >> 8);
    const shaded = luma_low + (((@as(i32, level) - luma_low) * kept + half) >> 8);
    const result: u8 = @intCast(std.math.clamp(shaded, luma_low, luma_high));

    assert(result >= luma_low);
    assert(result <= luma_high);

    return result;
}

fn chroma_shaded(level: u8, amount: Shade, tint: i32) u8 {
    assert(level >= chroma_low);
    assert(amount.weight <= shade_unit);
    assert(amount.darkness <= shade_unit);
    assert(@abs(tint) <= tint_max);

    const half = @divExact(shade_unit, 2);
    const kept = shade_unit - ((amount.darkness * amount.weight + half) >> 8);
    const centered = @as(i32, level) - 128;
    const shaded = (centered * kept + tint * amount.weight + half) >> 8;

    return chroma_clamped(shaded);
}

fn recipe_of(look: Look) Recipe {
    assert(look != .none);
    assert(@backingInt(look) < look_count);

    return switch (look) {
        .none => unreachable,
        .@"1977" => recipe_1977,
        .aden => recipe_aden,
        .brannan => recipe_brannan,
        .brooklyn => recipe_brooklyn,
        .clarendon => recipe_clarendon,
        .cool => recipe_cool,
        .faded => recipe_faded,
        .film => recipe_film,
        .gingham => recipe_gingham,
        .hudson => recipe_hudson,
        .inkwell => recipe_inkwell,
        .kelvin => recipe_kelvin,
        .lark => recipe_lark,
        .lo_fi => recipe_lo_fi,
        .maven => recipe_maven,
        .mayfair => recipe_mayfair,
        .moon => recipe_moon,
        .nashville => recipe_nashville,
        .noir => recipe_noir,
        .perpetua => recipe_perpetua,
        .reyes => recipe_reyes,
        .rise => recipe_rise,
        .slumber => recipe_slumber,
        .stinson => recipe_stinson,
        .teal_orange => recipe_teal_orange,
        .toaster => recipe_toaster,
        .valencia => recipe_valencia,
        .vintage => recipe_vintage,
        .vivid => recipe_vivid,
        .walden => recipe_walden,
        .warm => recipe_warm,
        .willow => recipe_willow,
        .x_pro_ii => recipe_x_pro_ii,
    };
}

fn tint_of(color: [3]f32, amount: f32) [2]f32 {
    assert(@reduce(.Min, @as(@Vector(3, f32), color)) >= 0);
    assert(@reduce(.Max, @as(@Vector(3, f32), color)) <= 1);
    assert(amount >= 0);
    assert(amount <= 0.5);

    const blue: f32 = -0.168736 * color[0] - 0.331264 * color[1] + 0.5 * color[2];
    const red: f32 = 0.5 * color[0] - 0.418688 * color[1] - 0.081312 * color[2];
    const length: f32 = @sqrt(blue * blue + red * red);

    assert(length > 0);

    const scale: f32 = amount / length;

    return .{ scale * blue, scale * red };
}

fn grade_of(recipe: *const Recipe) Grade {
    assert(recipe.black < recipe.white);
    assert(recipe.saturation >= 0);

    var result: Grade = undefined;

    for (&result.curve, &result.tints, 0..) |*level, *tint, index| {
        const tone = tone_of(@intCast(index));

        level.* = level_of(recipe, tone);
        tint.* = tints_of(recipe, tone);
    }

    result.chroma = chroma_of(recipe);
    result.shading = shading_of(&recipe.vignette);

    return result;
}

fn tone_of(index: u32) f32 {
    assert(index < 256);
    assert(luma_range > 0);

    const offset: f32 = @as(f32, @floatFromInt(index)) - luma_black;
    const result = std.math.clamp(offset / luma_range, 0, 1);

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

fn chroma_of(recipe: *const Recipe) [2][2]i16 {
    assert(recipe.saturation <= saturation_max);
    assert(@abs(recipe.hue) <= 180);

    const angle = recipe.hue * radians_per_degree;
    const unit: f32 = @floatFromInt(chroma_unit);
    const cosine: i16 = @intFromFloat(@round(@cos(angle) * recipe.saturation * unit));
    const sine: i16 = @intFromFloat(@round(@sin(angle) * recipe.saturation * unit));
    const result = [2][2]i16{ .{ cosine, -sine }, .{ sine, cosine } };

    assert(@abs(cosine) <= chroma_weight_max);
    assert(@abs(sine) <= chroma_weight_max);

    return result;
}

fn shading_of(vignette: *const Vignette) Shading {
    assert(vignette.radius >= 0);
    assert(vignette.radius < 1);
    assert(vignette.protection >= 0);
    assert(vignette.protection <= 1);

    const unit: f32 = @floatFromInt(shade_unit);

    var result: Shading = .{
        .active = vignette.active(),
        .center = vignette.center,
        .darkness = @intFromFloat(@round(vignette.darkness * unit)),
        .edges = undefined,
        .protection = undefined,
        .shape = vignette.shape,
        .tint = .{
            @intFromFloat(@round(vignette.tint[0] * chroma_range)),
            @intFromFloat(@round(vignette.tint[1] * chroma_range)),
        },
    };

    for (&result.edges, 0..) |*edge, index| edge.* = edge_of(vignette, @intCast(index));

    for (&result.protection, 0..) |*weight, index| {
        const kept = 1 - vignette.protection * tone_of(@intCast(index));

        weight.* = @intFromFloat(@round(kept * unit));
    }

    assert(@abs(result.tint[0]) <= tint_max);
    assert(@abs(result.tint[1]) <= tint_max);

    return result;
}

fn edge_of(vignette: *const Vignette, index: u32) u16 {
    assert(index < edge_steps);
    assert(vignette.radius < 1);

    const share = @as(f32, @floatFromInt(index)) / @as(f32, @floatFromInt(edge_steps - 1));

    const distance = switch (vignette.shape) {
        .radial => @sqrt(share),
        .vertical => share,
    };

    const beyond: f32 = distance - vignette.radius;
    const span: f32 = 1 - vignette.radius;
    const ramp = std.math.clamp(beyond / span, 0, 1);
    const unit: f32 = @floatFromInt(shade_unit);
    const result: u16 = @intFromFloat(@round(ramp * unit));

    assert(result <= shade_unit);

    return result;
}

fn level_of(recipe: *const Recipe, tone: f32) u8 {
    assert(tone >= 0);
    assert(tone <= 1);
    assert(recipe.gamma > 0);
    assert(recipe.contrast >= -1);
    assert(recipe.contrast <= 1);

    const powered = std.math.pow(f32, tone, recipe.gamma);
    const smooth = powered * powered * (3 - 2 * powered);
    const contrasted = std.math.clamp(powered + recipe.contrast * (smooth - powered), 0, 1);
    const output = std.math.clamp(recipe.black + (recipe.white - recipe.black) * contrasted, 0, 1);
    const result: u8 = @intFromFloat(@round(luma_black + luma_range * output));

    assert(result >= 16);
    assert(result <= 235);

    return result;
}

fn tints_of(recipe: *const Recipe, tone: f32) [2]i8 {
    assert(tone >= 0);
    assert(tone <= 1);
    assert(recipe.white <= white_max);
    assert(recipe.black >= black_min);

    const shadow = (1 - tone) * (1 - tone);
    const midtone = 2 * tone * (1 - tone);
    const highlight = tone * tone;
    var result: [2]i8 = undefined;

    for (&result, 0..) |*channel, axis| {
        const shadows = shadow * recipe.shadows[axis];
        const midtones = midtone * recipe.midtones[axis];
        const highlights = highlight * recipe.highlights[axis];

        channel.* = @intFromFloat(@round(chroma_range * (shadows + midtones + highlights)));

        assert(@abs(channel.*) <= tint_max);
    }

    return result;
}

const Reference = struct {
    look: Look,
    png: []const u8,
};

const chart_band_rows: u32 = 12;
const chart_height: u32 = 36;
const chart_pixels: u32 = chart_width * chart_height;
const chart_saturations = [3]f64{ 0, 0.45, 0.9 };
const chart_width: u32 = 64;
const chart_frame: Frame = .{ .height = chart_height, .width = chart_width };
const reference_error_max: f32 = 10;

const references = [_]Reference{
    .{ .look = .@"1977", .png = @embedFile("grade/fixtures/1977.png") },
    .{ .look = .aden, .png = @embedFile("grade/fixtures/aden.png") },
    .{ .look = .brannan, .png = @embedFile("grade/fixtures/brannan.png") },
    .{ .look = .brooklyn, .png = @embedFile("grade/fixtures/brooklyn.png") },
    .{ .look = .clarendon, .png = @embedFile("grade/fixtures/clarendon.png") },
    .{ .look = .gingham, .png = @embedFile("grade/fixtures/gingham.png") },
    .{ .look = .hudson, .png = @embedFile("grade/fixtures/hudson.png") },
    .{ .look = .inkwell, .png = @embedFile("grade/fixtures/inkwell.png") },
    .{ .look = .kelvin, .png = @embedFile("grade/fixtures/kelvin.png") },
    .{ .look = .lark, .png = @embedFile("grade/fixtures/lark.png") },
    .{ .look = .lo_fi, .png = @embedFile("grade/fixtures/lo_fi.png") },
    .{ .look = .maven, .png = @embedFile("grade/fixtures/maven.png") },
    .{ .look = .mayfair, .png = @embedFile("grade/fixtures/mayfair.png") },
    .{ .look = .moon, .png = @embedFile("grade/fixtures/moon.png") },
    .{ .look = .nashville, .png = @embedFile("grade/fixtures/nashville.png") },
    .{ .look = .perpetua, .png = @embedFile("grade/fixtures/perpetua.png") },
    .{ .look = .reyes, .png = @embedFile("grade/fixtures/reyes.png") },
    .{ .look = .rise, .png = @embedFile("grade/fixtures/rise.png") },
    .{ .look = .slumber, .png = @embedFile("grade/fixtures/slumber.png") },
    .{ .look = .stinson, .png = @embedFile("grade/fixtures/stinson.png") },
    .{ .look = .toaster, .png = @embedFile("grade/fixtures/toaster.png") },
    .{ .look = .valencia, .png = @embedFile("grade/fixtures/valencia.png") },
    .{ .look = .walden, .png = @embedFile("grade/fixtures/walden.png") },
    .{ .look = .willow, .png = @embedFile("grade/fixtures/willow.png") },
    .{ .look = .x_pro_ii, .png = @embedFile("grade/fixtures/x_pro_ii.png") },
};

const identity: Recipe = .{
    .black = 0,
    .contrast = 0,
    .gamma = 1,
    .highlights = neutral,
    .midtones = neutral,
    .saturation = 1,
    .shadows = neutral,
    .white = 1,
};

test Grade {
    const camera = [_]u8{ 120, 110, 140, 150, 16, 128, 16, 128 };
    var output: [camera.len]u8 = undefined;

    Grade.of(.film).apply(.{ .height = 1, .width = 4 }, &camera, &output);

    try testing.expect(output[0] < output[2]);
    try testing.expect(output[4] > 16);
}

test "every look keeps the order of tones and stays in the legal range" {
    for (std.enums.values(Look)[1..]) |look| {
        const grade = Grade.of(look);

        for (grade.curve[1..], grade.curve[0..255]) |level, below| {
            try testing.expect(level >= below);
        }

        try testing.expect(grade.curve[0] >= 16);
        try testing.expect(grade.curve[255] <= 235);
        try testing.expect(grade.curve[235] > grade.curve[16] + 150);

        var camera: [256 * 4]u8 = undefined;
        var output: [camera.len]u8 = undefined;

        for (std.mem.bytesAsSlice([4]u8, &camera), 0..) |*pair, index| {
            const level: u8 = @intCast(index);

            pair.* = .{ level, level, 255 - level, 255 - level };
        }

        grade.apply(.{ .height = 16, .width = 32 }, &camera, &output);

        for (std.mem.bytesAsSlice([4]u8, &output)) |pair| {
            try testing.expect(pair[1] >= 16);
            try testing.expect(pair[1] <= 240);
            try testing.expect(pair[3] >= 16);
            try testing.expect(pair[3] <= 240);
        }
    }
}

test "each look moves grey the way its name says" {
    const dark = rgb_after(.teal_orange, 60);
    const light = rgb_after(.teal_orange, 190);

    try testing.expect(dark[2] > dark[0]);
    try testing.expect(dark[1] > dark[0]);
    try testing.expect(light[0] > light[2]);

    const warm = rgb_after(.warm, 126);
    const cool = rgb_after(.cool, 126);

    try testing.expect(warm[0] > warm[2] + 0.02);
    try testing.expect(cool[2] > cool[0] + 0.02);

    const film_black = rgb_after(.film, 16);
    const faded_black = rgb_after(.faded, 16);
    const faded_white = rgb_after(.faded, 235);

    try testing.expect(film_black[1] > 0.02);
    try testing.expect(faded_black[1] > film_black[1]);
    try testing.expect(faded_white[1] < 0.97);

    const vintage = rgb_after(.vintage, 126);
    const vintage_black = rgb_after(.vintage, 16);

    try testing.expect(vintage[0] > vintage[2] + 0.04);
    try testing.expect(vintage_black[1] > 0.02);
}

test "vivid pushes a colour away from grey and vintage pulls it toward grey" {
    const blue = [_]u8{ 82, 200, 82, 110 };
    const chroma_before = chroma_distance(&blue);
    var graded: [4]u8 = undefined;

    Grade.of(.vivid).apply(pair_frame, &blue, &graded);

    try testing.expect(chroma_distance(&graded) > chroma_before * 1.25);

    Grade.of(.vintage).apply(pair_frame, &blue, &graded);

    try testing.expect(chroma_distance(&graded) < chroma_before * 0.8);
}

const pair_frame: Frame = .{ .height = 1, .width = 2 };

fn chroma_distance(pair: *const [4]u8) f32 {
    assert(pair[1] >= chroma_low);
    assert(pair[3] >= chroma_low);

    const blue: f32 = @as(f32, @floatFromInt(pair[1])) - 128;
    const red: f32 = @as(f32, @floatFromInt(pair[3])) - 128;
    const result = @sqrt(blue * blue + red * red);

    assert(result >= @max(@abs(blue), @abs(red)));

    return result;
}

test "noir leaves no colour and the others keep it" {
    var prng = std.Random.DefaultPrng.init(0x6e01);
    const random = prng.random();
    var camera: [64 * 4]u8 = undefined;
    var output: [camera.len]u8 = undefined;

    random.bytes(&camera);
    Grade.of(.noir).apply(.{ .height = 4, .width = 32 }, &camera, &output);

    for (std.mem.bytesAsSlice([4]u8, &output)) |pair| {
        try testing.expectEqual(@as(u8, 128), pair[1]);
        try testing.expectEqual(@as(u8, 128), pair[3]);
    }

    const red = [_]u8{ 82, 90, 82, 240 };
    var graded: [4]u8 = undefined;

    Grade.of(.teal_orange).apply(pair_frame, &red, &graded);

    try testing.expect(graded[3] > 200);

    Grade.of(.faded).apply(pair_frame, &red, &graded);

    try testing.expect(graded[3] < 225);
    try testing.expect(graded[3] > 160);
}

test "grading in place matches grading into another buffer" {
    var prng = std.Random.DefaultPrng.init(0x9a3d);
    const random = prng.random();
    var camera: [512 * 4]u8 = undefined;
    var output: [camera.len]u8 = undefined;
    var in_place: [camera.len]u8 = undefined;
    const frame: Frame = .{ .height = 16, .width = 64 };

    for (std.enums.values(Look)[1..]) |look| {
        random.bytes(&camera);
        in_place = camera;

        Grade.of(look).apply(frame, &camera, &output);
        Grade.of(look).apply(frame, &in_place, &in_place);

        try testing.expectEqualSlices(u8, &output, &in_place);
    }
}

test "a hue rotation turns the chroma by its angle and saturation scales its length" {
    const camera = [_]u8{ 126, 188, 126, 128 };
    var graded: [4]u8 = undefined;
    var recipe = identity;

    recipe.hue = 90;
    grade_of(&recipe).apply(pair_frame, &camera, &graded);

    try testing.expectApproxEqAbs(@as(f32, 128), @as(f32, @floatFromInt(graded[1])), 1);
    try testing.expectApproxEqAbs(@as(f32, 188), @as(f32, @floatFromInt(graded[3])), 1);

    recipe.hue = -90;
    grade_of(&recipe).apply(pair_frame, &camera, &graded);

    try testing.expectApproxEqAbs(@as(f32, 68), @as(f32, @floatFromInt(graded[3])), 1);

    recipe.hue = 0;
    recipe.saturation = 0.5;
    grade_of(&recipe).apply(pair_frame, &camera, &graded);

    try testing.expectApproxEqAbs(@as(f32, 158), @as(f32, @floatFromInt(graded[1])), 1);
    try testing.expectEqual(@as(u8, 126), graded[0]);
}

test "a vignette darkens toward its edge, keeps the middle, and spares protected highlights" {
    var recipe = identity;

    recipe.vignette = .{
        .center = .{ 0.5, 0.5 },
        .darkness = 0.6,
        .protection = 0,
        .radius = 0.5,
        .shape = .radial,
        .tint = .{ 0, 0 },
    };

    const grey = shaded_by(&recipe, 126);
    const middle = grey[18 * @divExact(chart_width, 2) + 16];
    const corner = grey[0];
    const across: f32 = 1 - 32;
    const down: f32 = 0.5 - 18;
    const distance = @sqrt(across * across + down * down) / @sqrt(32.0 * 32.0 + 18.0 * 18.0);
    const ramp = std.math.clamp((distance - 0.5) / 0.5, 0, 1);
    const expected = 16 + 110 * (1 - 0.6 * ramp);

    try testing.expectEqual(@as(u8, 126), middle[0]);
    try testing.expectApproxEqAbs(expected, @as(f32, @floatFromInt(corner[0])), 1.5);
    try testing.expect(corner[0] < middle[0]);

    recipe.vignette.protection = 1;

    const white = shaded_by(&recipe, 235);
    const dark = shaded_by(&recipe, 40);

    try testing.expectEqual(@as(u8, 235), white[0][0]);
    try testing.expect(dark[0][0] < 40);

    recipe.vignette.protection = 0;
    recipe.vignette.shape = .vertical;

    const vertical = shaded_by(&recipe, 126);
    const last = (chart_height - 1) * @divExact(chart_width, 2);

    try testing.expectEqual(@as(u8, 126), vertical[0][0]);
    try testing.expectEqual(vertical[last][0], vertical[last + 5][0]);
    try testing.expect(vertical[last][0] < 126);
}

fn shaded_by(recipe: *const Recipe, level: u8) [@divExact(chart_pixels, 2)][4]u8 {
    assert(level >= 16);
    assert(recipe.vignette.active());

    var camera: [@divExact(chart_pixels, 2)][4]u8 = undefined;
    var output: [camera.len][4]u8 = undefined;

    const source = std.mem.sliceAsBytes(&camera);
    const target = std.mem.sliceAsBytes(&output);

    @memset(&camera, .{ level, 128, level, 128 });
    grade_of(recipe).apply(chart_frame, source, target);

    return output;
}

test "each Instagram-style look lands nearest the CSSgram filter it is named after" {
    const allocator = testing.allocator;
    const targets = try allocator.alloc([chart_pixels][3]f32, references.len);
    defer allocator.free(targets);

    for (references, targets) |reference, *target| try reference_decode(reference.png, target);

    const chart = chart_of();
    var camera: [chart_pixels * 2]u8 = undefined;
    var graded: [camera.len]u8 = undefined;
    var plain: [chart_pixels][3]f32 = undefined;
    var looked: [chart_pixels][3]f32 = undefined;

    yuyv_from(&chart, &camera);
    rgb_from(&camera, &plain);

    for (references, targets) |reference, *own| {
        Grade.of(reference.look).apply(chart_frame, &camera, &graded);
        rgb_from(&graded, &looked);

        const distance = distance_of(.{ .graded = &looked, .reference = own });

        try testing.expect(distance < reference_error_max);
        try testing.expect(distance < distance_of(.{ .graded = &plain, .reference = own }));

        for (targets) |*other| {
            if (other == own) continue;

            try testing.expect(distance < distance_of(.{ .graded = &looked, .reference = other }));
        }
    }
}

fn reference_decode(bytes: []const u8, target: *[chart_pixels][3]f32) !void {
    assert(bytes.len > 8);
    assert(target.len == chart_pixels);

    const header = try png.header(bytes);

    try testing.expectEqual(chart_width, header.width);
    try testing.expectEqual(chart_height, header.height);

    const scratch = try testing.allocator.alloc(u8, header.scratch_size);
    defer testing.allocator.free(scratch);

    var levels: [chart_pixels * 3]u8 = undefined;

    try png.decode(bytes, &.{ .output_alpha = null, .output_rgb = &levels, .scratch = scratch });

    for (target, 0..) |*pixel, index| {
        for (pixel, levels[index * 3 ..][0..3]) |*channel, level| {
            channel.* = @as(f32, @floatFromInt(level)) / 255;
        }
    }
}

fn chart_of() [chart_pixels][3]u8 {
    var result: [chart_pixels][3]u8 = undefined;

    for (0..chart_height) |row| {
        const saturation = chart_saturations[@divFloor(row, chart_band_rows)];
        const step: f64 = @floatFromInt(row % chart_band_rows);
        const value = 0.08 + 0.88 * step / @as(f64, @floatFromInt(chart_band_rows - 1));

        for (0..chart_width) |column| {
            const hue = @as(f64, @floatFromInt(column)) / @as(f64, @floatFromInt(chart_width));
            const color = rgb_of_hsv(&.{ .hue = hue, .saturation = saturation, .value = value });

            for (&result[row * chart_width + column], color) |*level, channel| {
                level.* = @intFromFloat(@floor(255 * channel + 0.5));
            }
        }
    }

    return result;
}

const HSV = struct {
    hue: f64,
    saturation: f64,
    value: f64,
};

fn rgb_of_hsv(color: *const HSV) [3]f64 {
    assert(color.hue >= 0);
    assert(color.hue < 1);
    assert(color.saturation >= 0);
    assert(color.saturation <= 1);
    assert(color.value >= 0);
    assert(color.value <= 1);

    const hue = color.hue;
    const saturation = color.saturation;
    const value = color.value;
    const sector = @floor(hue * 6);
    const fraction = hue * 6 - sector;
    const low = value * (1 - saturation);
    const falling = value * (1 - saturation * fraction);
    const rising = value * (1 - saturation * (1 - fraction));
    const index: u32 = @intFromFloat(sector);

    return switch (index % 6) {
        0 => .{ value, rising, low },
        1 => .{ falling, value, low },
        2 => .{ low, value, rising },
        3 => .{ low, falling, value },
        4 => .{ rising, low, value },
        5 => .{ value, low, falling },
        else => unreachable,
    };
}

fn yuyv_from(chart: *const [chart_pixels][3]u8, camera: *[chart_pixels * 2]u8) void {
    assert(chart_width % 2 == 0);
    assert(camera.len == chart_pixels * 2);

    for (std.mem.bytesAsSlice([4]u8, camera), 0..) |*pair, index| {
        const left = chart[index * 2];
        const right = chart[index * 2 + 1];

        pair.* = engine.cpu.pack(&.{ .left = unit_of(left), .right = unit_of(right) });
    }
}

fn unit_of(levels: [3]u8) [3]f32 {
    assert(levels.len == 3);
    assert(@sizeOf([3]f32) == 12);

    return .{
        @as(f32, @floatFromInt(levels[0])) / 255,
        @as(f32, @floatFromInt(levels[1])) / 255,
        @as(f32, @floatFromInt(levels[2])) / 255,
    };
}

fn rgb_from(camera: *const [chart_pixels * 2]u8, target: *[chart_pixels][3]f32) void {
    assert(camera.len == target.len * 2);
    assert(chart_width % 2 == 0);

    for (std.mem.bytesAsSlice([4]u8, camera), 0..) |pair, index| {
        const left: engine.cpu.Pixel = .{ .blue = pair[1], .luma = pair[0], .red = pair[3] };
        const right: engine.cpu.Pixel = .{ .blue = pair[1], .luma = pair[2], .red = pair[3] };

        target[index * 2] = engine.cpu.rgb_of(left);
        target[index * 2 + 1] = engine.cpu.rgb_of(right);
    }
}

const Compared = struct {
    graded: *const [chart_pixels][3]f32,
    reference: *const [chart_pixels][3]f32,
};

fn distance_of(compared: Compared) f32 {
    assert(compared.graded.len == compared.reference.len);
    assert(compared.graded.len > 0);

    var sum: f32 = 0;

    for (compared.graded, compared.reference) |one, other| {
        for (one, other) |channel, against| sum += @abs(channel - against);
    }

    const result = sum / @as(f32, @floatFromInt(compared.graded.len * 3)) * 255;

    assert(result >= 0);

    return result;
}

fn rgb_after(look: Look, level: u8) [3]f32 {
    assert(look != .none);
    assert(level >= 16);

    const grey = [_]u8{ level, 128, level, 128 };
    var output: [4]u8 = undefined;

    Grade.of(look).apply(pair_frame, &grey, &output);

    return engine.cpu.rgb_of(.{ .blue = output[1], .luma = output[0], .red = output[3] });
}
