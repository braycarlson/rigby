const std = @import("std");

pub const Decoder = @import("jpeg/decoder.zig");

pub const CapacityError = Decoder.CapacityError;
pub const Error = Decoder.Error;
pub const SyntaxError = Decoder.SyntaxError;
pub const UnsupportedError = Decoder.UnsupportedError;

pub const limits = struct {
    pub const bytes_max: u32 = Decoder.bytes_max;
    pub const height_max: u32 = Decoder.height_max;
    pub const output_bytes_max: u32 = Decoder.output_bytes_max;
    pub const pixels_max: u32 = Decoder.pixels_max;
    pub const width_max: u32 = Decoder.width_max;
};

test Decoder {
    const bytes = @embedFile("jpeg/fixtures/testsrc_422_64x48.jpg");
    var output: [64 * 2 * 48]u8 = undefined;
    var decoder: Decoder = undefined;
    const image = try decoder.decode(bytes, &output);

    try std.testing.expectEqual(64, image.width);
    try std.testing.expectEqual(48, image.height);
    try std.testing.expectEqual(.yuv422, image.sampling);
}
