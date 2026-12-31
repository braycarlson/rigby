const std = @import("std");

const assert = std.debug.assert;

pub const Fixture = struct {
    encoded: []const u8,
    name: []const u8,
    pixels: []const u8,
};

const names = [_][]const u8{
    "gray1",
    "gray1_adam7",
    "gray2",
    "gray2_adam7",
    "gray2_key",
    "gray4",
    "gray4_adam7",
    "gray4_narrow",
    "gray8",
    "gray8_adam7",
    "gray8_key",
    "gray16",
    "gray16_adam7",
    "gray16_key",
    "gray_alpha8",
    "gray_alpha8_adam7",
    "gray_alpha16",
    "gray_alpha16_adam7",
    "palette1",
    "palette1_adam7",
    "palette1_small_adam7",
    "palette2",
    "palette2_adam7",
    "palette4",
    "palette4_adam7",
    "palette4_alpha",
    "palette8",
    "palette8_adam7",
    "palette8_alpha_adam7",
    "pillow_palette",
    "pillow_rgba_optimized",
    "rgb8",
    "rgb8_adam7",
    "rgb8_adaptive_adam7",
    "rgb8_key",
    "rgb16",
    "rgb16_adam7",
    "rgb16_key",
    "rgba8",
    "rgba8_adam7",
    "rgba8_adaptive",
    "rgba8_tiny_adam7",
    "rgba16",
    "rgba16_adam7",
};

pub const encoded_size_max: u32 = 4096;

pub const all = all: {
    var result: [names.len]Fixture = undefined;

    for (&result, names) |*fixture, name| {
        fixture.* = .{
            .encoded = @embedFile("fixtures/" ++ name ++ ".png"),
            .name = name,
            .pixels = @embedFile("fixtures/" ++ name ++ ".rgb"),
        };

        assert(fixture.encoded.len <= encoded_size_max);
        assert(fixture.pixels.len % 3 == 0);
    }

    break :all result;
};
