const std = @import("std");

const chunk = @import("png/chunk.zig");
const filter = @import("png/filter.zig");
const fixtures = @import("png/fixtures.zig");
const Image = @import("png/image.zig");
const pixel = @import("png/pixel.zig");
const Writer = @import("png/writer.zig");

const assert = std.debug.assert;

pub const Buffers = struct {
    output_alpha: ?[]u8,
    output_rgb: []u8,
    scratch: []u8,
};

pub const CapacityError = error{
    OutputTooSmall,
    ScratchTooSmall,
};

pub const Error = CapacityError || SyntaxError || UnsupportedError;

pub const Header = struct {
    height: u32,
    scratch_size: u32,
    width: u32,
};

pub const SyntaxError = Image.SyntaxError || filter.Error || pixel.Error || error{
    CompressionInvalid,
    DataExcess,
    DataTruncated,
};

pub const UnsupportedError = Image.UnsupportedError;

pub const limits = struct {
    pub const bytes_max: u32 = chunk.bytes_max;
    pub const height_max: u32 = Image.height_max;
    pub const pixels_max: u32 = Image.pixels_max;
    pub const width_max: u32 = Image.width_max;
};

const inflate_slack_size: u32 = 1;

comptime {
    assert(@as(u64, limits.bytes_max) + Image.inflated_size_max + inflate_slack_size < 1 << 32);
    assert(@as(u64, limits.pixels_max) * 3 < 1 << 32);
}

pub fn header(bytes: []const u8) Error!Header {
    assert(bytes.len <= limits.bytes_max);

    var image: Image = undefined;

    try image.parse(bytes);

    const result: Header = .{
        .height = image.height,
        .scratch_size = scratch_size_of(&image),
        .width = image.width,
    };

    assert(result.width <= limits.width_max);
    assert(result.height <= limits.height_max);

    return result;
}

pub fn decode(bytes: []const u8, buffers: *const Buffers) Error!void {
    assert(bytes.len <= limits.bytes_max);

    var image: Image = undefined;

    try image.parse(bytes);

    const inflated_size = image.inflated_size();
    const pixels = image.width * image.height;
    const output_size = pixels * 3;

    if (buffers.scratch.len < scratch_size_of(&image)) return error.ScratchTooSmall;
    if (buffers.output_rgb.len < output_size) return error.OutputTooSmall;

    if (buffers.output_alpha) |alpha| {
        if (alpha.len < pixels) return error.OutputTooSmall;
    }

    const compressed = buffers.scratch[0..image.data_size];
    const inflated = buffers.scratch[image.data_size..][0 .. inflated_size + inflate_slack_size];

    assert(compressed.len + inflated.len == scratch_size_of(&image));
    assert(output_size <= limits.pixels_max * 3);

    data_gather(&image, bytes, compressed);

    try inflate(compressed, inflated);

    const output_alpha = if (buffers.output_alpha) |alpha| alpha[0..pixels] else null;

    try rows_reconstruct(&image, &.{
        .output_alpha = output_alpha,
        .output_rgb = buffers.output_rgb[0..output_size],
        .scratch = inflated[0..inflated_size],
    });
}

fn scratch_size_of(image: *const Image) u32 {
    assert(image.data_size >= 1);
    assert(image.data_size <= limits.bytes_max);

    const size = image.data_size + image.inflated_size() + inflate_slack_size;

    assert(size > image.data_size + inflate_slack_size);

    return size;
}

fn data_gather(image: *const Image, bytes: []const u8, compressed: []u8) void {
    assert(compressed.len == image.data_size);
    assert(image.data_end <= bytes.len);

    var offset = image.data_start;
    var copied: u32 = 0;

    for (0..@divFloor(bytes.len, chunk.overhead) + 1) |_| {
        if (offset == image.data_end) break;

        const size = std.mem.readInt(u32, bytes[offset..][0..4], .big);
        const kind = std.mem.readInt(u32, bytes[offset + 4 ..][0..4], .big);

        assert(kind == chunk.kind_data);

        @memcpy(compressed[copied..][0..size], bytes[offset + 8 ..][0..size]);

        copied += size;
        offset += chunk.overhead + size;
    }

    assert(offset == image.data_end);
    assert(copied == image.data_size);
}

fn inflate(compressed: []const u8, inflated: []u8) Error!void {
    assert(compressed.len >= 1);
    assert(inflated.len > inflate_slack_size);

    var input: std.Io.Reader = .fixed(compressed);
    var decompress: std.compress.flate.Decompress = .init(&input, .zlib, &.{});
    var writer: std.Io.Writer = .fixed(inflated);
    const expected_size = inflated.len - inflate_slack_size;

    for (0..compressed.len + 2) |_| {
        _ = decompress.reader.stream(&writer, .unlimited) catch |err| switch (err) {
            error.EndOfStream => {
                const produced = writer.buffered();
                const checksum = decompress.container_metadata.zlib.adler;

                if (produced.len < expected_size) return error.DataTruncated;
                if (produced.len > expected_size) return error.DataExcess;
                if (std.hash.Adler32.hash(produced) != checksum) return error.CompressionInvalid;

                return;
            },
            error.ReadFailed => return error.CompressionInvalid,
            error.WriteFailed => return error.DataExcess,
        };
    }

    return error.CompressionInvalid;
}

fn rows_reconstruct(image: *const Image, buffers: *const Buffers) Error!void {
    assert(buffers.scratch.len == image.inflated_size());
    assert(buffers.output_rgb.len == image.width * image.height * 3);

    if (buffers.output_alpha) |alpha| assert(alpha.len == image.width * image.height);

    const step = image.pixel_step();
    var offset: u32 = 0;

    assert(step <= filter.step_max);

    for (image.passes()) |pass| {
        const extent = image.pass_extent(pass);

        if (extent.width == 0) continue;
        if (extent.height == 0) continue;

        const row_size = image.row_size(extent.width);
        const size = extent.height * (row_size + 1);
        const rows = buffers.scratch[offset..][0..size];
        const geometry: filter.Rows = .{ .count = extent.height, .size = row_size, .step = step };
        const source: pixel.Source = .{ .extent = extent, .rows = rows };

        const target: pixel.Target = .{
            .alpha = buffers.output_alpha,
            .output = buffers.output_rgb,
            .pass = pass,
        };

        try filter.reconstruct(rows, geometry);
        try pixel.convert(image, source, &target);

        offset += size;
    }

    assert(offset == buffers.scratch.len);
}

const testing = std.testing;

test header {
    const bytes = @embedFile("png/fixtures/rgb8.png");
    const image = try header(bytes);

    try testing.expectEqual(@as(u32, 23), image.width);
    try testing.expectEqual(@as(u32, 17), image.height);
    try testing.expect(image.scratch_size > 23 * 17 * 3);
}

test decode {
    const bytes = @embedFile("png/fixtures/rgb8.png");
    const image = try header(bytes);
    const scratch = try testing.allocator.alloc(u8, image.scratch_size);
    defer testing.allocator.free(scratch);

    var output_rgb: [23 * 17 * 3]u8 = undefined;

    try decode(bytes, &.{
        .output_alpha = null,
        .output_rgb = &output_rgb,
        .scratch = scratch,
    });

    try testing.expectEqualSlices(u8, @embedFile("png/fixtures/rgb8.rgb"), &output_rgb);
}

fn fixture_check(fixture: *const fixtures.Fixture) !void {
    assert(fixture.encoded.len > chunk.signature.len);
    assert(fixture.pixels.len % 3 == 0);

    const image = try header(fixture.encoded);
    const scratch = try testing.allocator.alloc(u8, image.scratch_size);
    defer testing.allocator.free(scratch);

    const output_rgb = try testing.allocator.alloc(u8, fixture.pixels.len);
    defer testing.allocator.free(output_rgb);

    try testing.expectEqual(fixture.pixels.len, image.width * image.height * 3);

    try decode(fixture.encoded, &.{
        .output_alpha = null,
        .output_rgb = output_rgb,
        .scratch = scratch,
    });

    try testing.expectEqualSlices(u8, fixture.pixels, output_rgb);
}

test "every fixture decodes to the pixels of its reference decode" {
    try testing.expect(fixtures.all.len > 0);

    for (&fixtures.all) |*fixture| {
        fixture_check(fixture) catch |err| {
            std.debug.print("fixture {s} failed: {t}\n", .{ fixture.name, err });

            return err;
        };
    }
}

fn sample_decode(bytes: []const u8) Error!void {
    assert(bytes.len >= chunk.signature.len);
    assert(bytes.len <= fixtures.encoded_size_max);

    var output_rgb: [4096]u8 = undefined;
    var scratch: [4096]u8 = undefined;

    _ = try header(bytes);

    return decode(bytes, &.{
        .output_alpha = null,
        .output_rgb = &output_rgb,
        .scratch = &scratch,
    });
}

const Sample = struct {
    buffer: [512]u8,
    writer: Writer,

    fn start(sample: *Sample, fields: Writer.Fields) !void {
        assert(fields.width >= 1);
        assert(fields.height >= 1);

        sample.writer = try Writer.init(&sample.buffer);

        try sample.writer.header(fields);
    }

    fn finish(sample: *Sample) ![]const u8 {
        assert(sample.writer.length > chunk.signature.len);
        assert(sample.writer.length <= sample.buffer.len);

        try sample.writer.write(chunk.kind_end, "");

        return sample.writer.written();
    }
};

const gray_fields: Writer.Fields = .{
    .bit_depth = 8,
    .color = 0,
    .height = 2,
    .interlaced = false,
    .width = 2,
};

const gray_pixels = [_]u8{ 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4 };

const palette_fields: Writer.Fields = .{
    .bit_depth = 8,
    .color = 3,
    .height = 1,
    .interlaced = false,
    .width = 2,
};

test "a damaged checksum, a cut file, and a wrong signature are refused" {
    const bytes = @embedFile("png/fixtures/gray8.png");
    var damaged = bytes.*;

    damaged[chunk.signature.len + 8] ^= 0x40;

    try testing.expectError(error.ChecksumInvalid, sample_decode(&damaged));
    try testing.expectError(error.Truncated, sample_decode(bytes[0 .. bytes.len - 5]));
    try testing.expectError(error.SignatureInvalid, sample_decode(bytes[1..]));
}

test "an unknown chunk is skipped when ancillary and refused when critical" {
    var sample: Sample = undefined;
    var output_rgb: [gray_pixels.len]u8 = undefined;
    var scratch: [64]u8 = undefined;

    try sample.start(gray_fields);
    try sample.writer.write(chunk.kind_of("veRy"), "skipped");
    try sample.writer.stored(&.{ 0, 1, 2, 0, 3, 4 });

    try decode(try sample.finish(), &.{
        .output_alpha = null,
        .output_rgb = &output_rgb,
        .scratch = &scratch,
    });

    try testing.expectEqualSlices(u8, &gray_pixels, &output_rgb);

    try sample.start(gray_fields);
    try sample.writer.write(chunk.kind_of("MIRA"), "");
    try sample.writer.stored(&.{ 0, 1, 2, 0, 3, 4 });
    try testing.expectError(error.ChunkUnsupported, sample_decode(try sample.finish()));
}

test "image data that is short, long, damaged, or wrongly filtered is refused" {
    var sample: Sample = undefined;

    try sample.start(gray_fields);
    try sample.writer.stored(&.{ 0, 1, 2, 0, 3 });
    try testing.expectError(error.DataTruncated, sample_decode(try sample.finish()));

    try sample.start(gray_fields);
    try sample.writer.stored(&.{ 0, 1, 2, 0, 3, 4, 5 });
    try testing.expectError(error.DataExcess, sample_decode(try sample.finish()));

    try sample.start(gray_fields);
    try sample.writer.stored(&.{ 0, 1, 2, 0, 3, 4, 5, 6 });
    try testing.expectError(error.DataExcess, sample_decode(try sample.finish()));

    try sample.start(gray_fields);
    try sample.writer.write(chunk.kind_data, &.{ 0x78, 0x01, 0x07 });
    try testing.expectError(error.CompressionInvalid, sample_decode(try sample.finish()));

    try sample.start(gray_fields);
    try sample.writer.stored(&.{ 0, 1, 2, 7, 3, 4 });
    try testing.expectError(error.FilterInvalid, sample_decode(try sample.finish()));
}

test "an empty stored block after the last row still decodes" {
    var sample: Sample = undefined;
    var output_rgb: [gray_pixels.len]u8 = undefined;
    var scratch: [64]u8 = undefined;
    var checksum: [4]u8 = undefined;
    const rows = [_]u8{ 0, 1, 2, 0, 3, 4 };
    const block_first = [_]u8{ 0x78, 0x01, 0x00, rows.len, 0, ~@as(u8, rows.len), 0xFF };
    const block_last = [_]u8{ 0x01, 0, 0, 0xFF, 0xFF };

    std.mem.writeInt(u32, &checksum, std.hash.Adler32.hash(&rows), .big);

    try sample.start(gray_fields);
    try sample.writer.write(chunk.kind_data, &(block_first ++ rows ++ block_last ++ checksum));

    try decode(try sample.finish(), &.{
        .output_alpha = null,
        .output_rgb = &output_rgb,
        .scratch = &scratch,
    });

    try testing.expectEqualSlices(u8, &gray_pixels, &output_rgb);
}

test "the alpha plane holds each pixel's opacity and the colors come premultiplied" {
    var sample: Sample = undefined;
    var output_rgb: [gray_pixels.len]u8 = undefined;
    var output_alpha: [4]u8 = undefined;
    var scratch: [64]u8 = undefined;
    const samples = [_]u8{ 200, 100, 50, 255, 200, 100, 50, 128, 10, 20, 30, 0 };

    const rgba_fields: Writer.Fields = .{
        .bit_depth = 8,
        .color = 6,
        .height = 1,
        .interlaced = false,
        .width = 3,
    };

    try sample.start(rgba_fields);
    try sample.writer.stored(&([_]u8{0} ++ samples));

    const buffers: Buffers = .{
        .output_alpha = output_alpha[0..3],
        .output_rgb = output_rgb[0..9],
        .scratch = &scratch,
    };

    try decode(try sample.finish(), &buffers);

    for (0..3) |index| {
        const alpha = samples[index * 4 + 3];

        try testing.expectEqual(alpha, output_alpha[index]);

        for (0..3) |channel| {
            const color: f32 = @floatFromInt(samples[index * 4 + channel]);
            const opacity: f32 = @floatFromInt(alpha);
            const expected: u8 = @intFromFloat(@round(color * opacity / 255));

            try testing.expectEqual(expected, output_rgb[index * 3 + channel]);
        }
    }

    try sample.start(gray_fields);
    try sample.writer.write(chunk.kind_of("tRNS"), &.{ 0, 2 });
    try sample.writer.stored(&.{ 0, 1, 2, 0, 3, 4 });

    const keyed: Buffers = .{
        .output_alpha = &output_alpha,
        .output_rgb = &output_rgb,
        .scratch = &scratch,
    };

    const short: Buffers = .{
        .output_alpha = output_alpha[0..3],
        .output_rgb = &output_rgb,
        .scratch = &scratch,
    };

    try decode(try sample.finish(), &keyed);
    try testing.expectEqualSlices(u8, &.{ 255, 0, 255, 255 }, &output_alpha);
    try testing.expectEqualSlices(u8, &.{ 1, 1, 1, 0, 0, 0, 3, 3, 3, 4, 4, 4 }, &output_rgb);
    try testing.expectError(error.OutputTooSmall, decode(try sample.finish(), &short));
}

test "palette images need a palette that covers every index" {
    var sample: Sample = undefined;

    try sample.start(palette_fields);
    try sample.writer.stored(&.{ 0, 0, 0 });
    try testing.expectError(error.PaletteMissing, sample_decode(try sample.finish()));

    try sample.start(palette_fields);
    try sample.writer.write(chunk.kind_palette, &.{ 10, 20, 30 });
    try sample.writer.stored(&.{ 0, 0, 1 });
    try testing.expectError(error.PaletteIndexInvalid, sample_decode(try sample.finish()));

    try sample.start(palette_fields);
    try sample.writer.write(chunk.kind_palette, &.{ 10, 20, 30, 40, 50, 60 });
    try sample.writer.write(chunk.kind_transparency, &.{ 0, 1, 2 });
    try sample.writer.stored(&.{ 0, 0, 1 });
    try testing.expectError(error.TransparencyInvalid, sample_decode(try sample.finish()));
}

test "a header with an impossible depth or an oversized image is refused" {
    var sample: Sample = undefined;

    try sample.start(.{ .bit_depth = 3, .color = 0, .height = 1, .interlaced = false, .width = 1 });
    try sample.writer.stored(&.{ 0, 0 });
    try testing.expectError(error.HeaderInvalid, sample_decode(try sample.finish()));

    try sample.start(.{
        .bit_depth = 8,
        .color = 2,
        .height = limits.height_max,
        .interlaced = false,
        .width = limits.width_max,
    });

    try sample.writer.stored(&.{ 0, 0 });
    try testing.expectError(error.DimensionsUnsupported, sample_decode(try sample.finish()));
}

test "image data that is split, empty, or missing is refused" {
    var sample: Sample = undefined;

    try sample.start(gray_fields);
    try sample.writer.stored(&.{ 0, 1, 2 });
    try sample.writer.write(chunk.kind_of("tEXt"), "a");
    try sample.writer.stored(&.{ 0, 3, 4 });
    try testing.expectError(error.ChunkOrderInvalid, sample_decode(try sample.finish()));

    try sample.start(gray_fields);
    try sample.writer.write(chunk.kind_data, "");
    try testing.expectError(error.DataMissing, sample_decode(try sample.finish()));

    try sample.start(gray_fields);
    try testing.expectError(error.DataMissing, sample_decode(try sample.finish()));
}

test "buffers smaller than the header asks for are refused" {
    const bytes = @embedFile("png/fixtures/rgb8.png");
    const image = try header(bytes);
    var output_rgb: [23 * 17 * 3]u8 = undefined;
    var scratch: [8192]u8 = undefined;

    try testing.expect(image.scratch_size <= scratch.len);

    const scratch_short = decode(bytes, &.{
        .output_alpha = null,
        .output_rgb = &output_rgb,
        .scratch = scratch[0 .. image.scratch_size - 1],
    });

    const output_short = decode(bytes, &.{
        .output_alpha = null,
        .output_rgb = output_rgb[0 .. output_rgb.len - 1],
        .scratch = &scratch,
    });

    try testing.expectError(error.ScratchTooSmall, scratch_short);
    try testing.expectError(error.OutputTooSmall, output_short);
}
