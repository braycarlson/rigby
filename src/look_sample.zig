const std = @import("std");

const jpeg = @import("jpeg.zig");

const assert = std.debug.assert;

pub const Error = jpeg.Error || error{SampleMalformed};

pub const frame_bytes: u32 = width * height * 2;
pub const height: u32 = 144;
pub const width: u32 = 256;
const bytes = @embedFile("look_sample");

comptime {
    assert(width % 2 == 0);
    assert(frame_bytes <= jpeg.limits.output_bytes_max);
}

pub fn decode(decoder: *jpeg.Decoder, target: *[frame_bytes]u8) Error!void {
    assert(target.len == frame_bytes);
    assert(std.mem.startsWith(u8, bytes, "\xff\xd8"));

    const image = try decoder.decode(bytes, target);

    if (image.width != width) return error.SampleMalformed;
    if (image.height != height) return error.SampleMalformed;
}

const testing = std.testing;

test decode {
    const decoder = try testing.allocator.create(jpeg.Decoder);
    defer testing.allocator.destroy(decoder);

    var frame: [frame_bytes]u8 = undefined;

    try decode(decoder, &frame);

    var luma_sum: u64 = 0;
    var blue_sum: u64 = 0;
    var red_sum: u64 = 0;
    var bright: u32 = 0;
    var dark: u32 = 0;

    for (std.mem.bytesAsSlice([4]u8, &frame)) |pair| {
        luma_sum += @as(u64, pair[0]) + pair[2];
        blue_sum += pair[1];
        red_sum += pair[3];

        for ([2]u8{ pair[0], pair[2] }) |luma| {
            if (luma > 200) bright += 1;
            if (luma < 40) dark += 1;
        }
    }

    const pairs: u64 = @divExact(frame_bytes, 4);

    try testing.expect(@divFloor(blue_sum, pairs) < 115);
    try testing.expect(@divFloor(red_sum, pairs) < 126);
    try testing.expect(@divFloor(luma_sum, pairs * 2) > 80);
    try testing.expect(@divFloor(luma_sum, pairs * 2) < 140);
    try testing.expect(bright > 150);
    try testing.expect(dark > 500);
}
