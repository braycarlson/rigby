const std = @import("std");

const assert = std.debug.assert;

pub const Extent = struct {
    height: u32,
    width: u32,

    pub fn valid(extent: Extent) bool {
        if (extent.height == 0) return false;
        if (extent.height > side_max) return false;
        if (extent.height % 2 != 0) return false;
        if (extent.width == 0) return false;
        if (extent.width > side_max) return false;

        assert(extent.height >= 2);

        return extent.width % 2 == 0;
    }
};

pub const side_max: u32 = 8192;
const lanes: u32 = 32;

comptime {
    assert(lanes % 2 == 0);
    assert(side_max % 2 == 0);
}

pub fn frame_bytes(extent: Extent) u32 {
    assert(extent.valid());

    const luma_bytes = extent.height * extent.width;

    assert(luma_bytes % 4 == 0);

    return luma_bytes + @divExact(luma_bytes, 2);
}

pub fn pack(source: []const u8, target: []u8, extent: Extent) void {
    assert(source.len >= frame_bytes(extent));
    assert(target.len == 2 * extent.height * extent.width);

    const width = extent.width;
    const chroma = source[extent.height * width ..];

    for (0..extent.height) |row| {
        const line: Line = .{
            .chroma = chroma[@divFloor(row, 2) * width ..][0..width],
            .luma = source[row * width ..][0..width],
            .target = target[2 * row * width ..][0 .. 2 * width],
        };

        line.pack();
    }
}

const Line = struct {
    chroma: []const u8,
    luma: []const u8,
    target: []u8,

    fn pack(line: *const Line) void {
        assert(line.chroma.len == line.luma.len);
        assert(line.target.len == 2 * line.luma.len);

        const whole = line.luma.len - line.luma.len % lanes;
        var column: usize = 0;

        while (column < whole) : (column += lanes) {
            const luma: @Vector(lanes, u8) = line.luma[column..][0..lanes].*;
            const chroma: @Vector(lanes, u8) = line.chroma[column..][0..lanes].*;

            line.target[2 * column ..][0 .. 2 * lanes].* = std.simd.interlace(.{ luma, chroma });
        }

        for (line.luma[whole..], line.chroma[whole..], whole..) |luma, chroma, index| {
            line.target[2 * index] = luma;
            line.target[2 * index + 1] = chroma;
        }
    }
};

const testing = std.testing;

test pack {
    const source = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8, 100, 200, 101, 201 };
    var target: [16]u8 = undefined;

    pack(&source, &target, .{ .height = 2, .width = 4 });

    const expected = [_]u8{ 1, 100, 2, 200, 3, 101, 4, 201, 5, 100, 6, 200, 7, 101, 8, 201 };

    try testing.expectEqualSlices(u8, &expected, &target);
}

test "the planes come back out of a packed frame of any size" {
    var prng = std.Random.DefaultPrng.init(testing.random_seed);
    const random = prng.random();
    var source: [96 * 200 * 3 / 2]u8 = undefined;
    var target: [96 * 200 * 2]u8 = undefined;

    for (0..64) |_| {
        const extent: Extent = .{
            .height = 2 * random.intRangeAtMost(u32, 1, 48),
            .width = 2 * random.intRangeAtMost(u32, 1, 100),
        };

        const pixels = extent.height * extent.width;
        const bytes = source[0..frame_bytes(extent)];

        random.bytes(bytes);
        pack(bytes, target[0 .. 2 * pixels], extent);

        for (0..pixels) |index| {
            const row = @divFloor(index, extent.width);
            const column = index % extent.width;
            const chroma = pixels + @divFloor(row, 2) * extent.width + column;

            try testing.expectEqual(bytes[index], target[2 * index]);
            try testing.expectEqual(bytes[chroma], target[2 * index + 1]);
        }
    }
}

test "an extent with an odd side or no pixels is invalid" {
    try testing.expect(Extent.valid(.{ .height = 2, .width = 2 }));
    try testing.expect(!Extent.valid(.{ .height = 3, .width = 2 }));
    try testing.expect(!Extent.valid(.{ .height = 2, .width = 3 }));
    try testing.expect(!Extent.valid(.{ .height = 0, .width = 2 }));
    try testing.expect(!Extent.valid(.{ .height = 2, .width = 0 }));
    try testing.expect(!Extent.valid(.{ .height = side_max + 2, .width = 2 }));
}
