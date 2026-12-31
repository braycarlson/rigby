const std = @import("std");

const BitReader = @import("bit_reader.zig");
const Frame = @import("frame.zig");
const HuffmanTable = @import("huffman_table.zig");
const idct = @import("idct.zig");
const yuyv = @import("yuyv.zig");

const assert = std.debug.assert;

block: idct.Block,
diagnostic: u32,
frame: Frame,
planes: yuyv.Planes,
predictors: [Frame.component_count_max]i32,
reader: BitReader,

const Decoder = @This();

pub const Image = struct {
    height: u32,
    sampling: Sampling,
    width: u32,
};

pub const Sampling = Frame.Sampling;

pub const CapacityError = error{OutputTooSmall};

pub const SyntaxError = error{
    CoefficientInvalid,
    DimensionsInvalid,
    HuffmanCodeInvalid,
    HuffmanTableInvalid,
    HuffmanTableMissing,
    MarkerInvalid,
    QuantizationTableInvalid,
    QuantizationTableMissing,
    RestartInvalid,
    SegmentInvalid,
    Truncated,
};

pub const UnsupportedError = error{
    ArithmeticUnsupported,
    ComponentsUnsupported,
    DimensionsUnsupported,
    HierarchicalUnsupported,
    LosslessUnsupported,
    PrecisionUnsupported,
    ProgressiveUnsupported,
    SamplingUnsupported,
    ScanUnsupported,
};

pub const Error = CapacityError || SyntaxError || UnsupportedError;

const Placement = struct {
    component: u32,
    offset: u32,
};

pub const bytes_max: u32 = 1 << 30;
pub const height_max: u32 = Frame.height_max;
pub const output_bytes_max: u32 = 2 * (pixels_max + height_max);
pub const pixels_max: u32 = Frame.pixels_max;
pub const width_max: u32 = Frame.width_max;
const blocks_per_component_max = Frame.blocks_per_component_max;
const category_dc_max: u32 = 11;
const predictor_magnitude_max: i32 = blocks_per_component_max * ((1 << category_dc_max) - 1);
const run_zeros: u32 = 15;
const run_zeros_length: u32 = 16;
const size_mask: u8 = 0x0F;

comptime {
    assert(bytes_max <= std.math.maxInt(u32));
    assert(predictor_magnitude_max <= idct.coefficient_magnitude_max);
    assert(run_zeros_length == run_zeros + 1);
}

pub fn decode(decoder: *Decoder, bytes: []const u8, output: []u8) Error!Image {
    assert(bytes.len <= bytes_max);
    assert(output.len <= std.math.maxInt(u32));

    decoder.diagnostic = 0;
    decoder.reader = BitReader.init(bytes, 0);

    errdefer decoder.diagnostic = @max(decoder.frame.position, decoder.reader.position);

    try decoder.frame.parse(bytes);

    const frame = &decoder.frame;
    const stride = yuyv.stride_of(frame.width);
    const length = stride * frame.height;

    if (output.len < length) return error.OutputTooSmall;

    decoder.reader = BitReader.init(bytes, frame.position);
    decoder.predictors = @splat(0);
    decoder.block = @splat(0);

    const geometry: yuyv.Geometry = .{
        .height = frame.height,
        .mcu_height = frame.mcu_height,
        .mcu_width = frame.mcu_width,
        .stride = stride,
        .width = frame.width,
    };

    const target: yuyv.Target = .{ .geometry = &geometry, .output = output[0..length] };

    switch (frame.sampling) {
        inline else => |sampling| try decoder.scan_decode(sampling, target),
    }

    return .{ .height = frame.height, .sampling = frame.sampling, .width = frame.width };
}

fn scan_decode(
    decoder: *Decoder,
    comptime sampling: Sampling,
    target: yuyv.Target,
) SyntaxError!void {
    assert(decoder.frame.sampling == sampling);
    assert(decoder.frame.mcu_columns >= 1);
    assert(target.output.len == target.geometry.stride * target.geometry.height);

    const frame = &decoder.frame;
    var mcu_index: u32 = 0;

    for (0..frame.mcu_rows) |row| {
        for (0..frame.mcu_columns) |column| {
            try decoder.restart_check(mcu_index);
            try decoder.mcu_decode();

            yuyv.store(sampling, &decoder.planes, &target, .{
                .column = @intCast(column * frame.mcu_width),
                .row = @intCast(row * frame.mcu_height),
            });

            mcu_index += 1;
        }

        if (decoder.reader.overrun()) return error.Truncated;
    }

    assert(mcu_index == frame.mcu_rows * frame.mcu_columns);
}

fn restart_check(decoder: *Decoder, mcu_index: u32) SyntaxError!void {
    assert(mcu_index < decoder.frame.mcu_rows * decoder.frame.mcu_columns);
    assert(decoder.frame.restart_interval <= std.math.maxInt(u16));

    const interval = decoder.frame.restart_interval;

    if (interval == 0) return;
    if (mcu_index == 0) return;
    if (mcu_index % interval != 0) return;
    if (decoder.reader.overrun()) return error.Truncated;

    const marker_index = (@divExact(mcu_index, interval) - 1) % BitReader.restart_marker_count;

    try decoder.reader.restart(marker_index);

    decoder.predictors = @splat(0);

    assert(decoder.reader.count == 0);
}

fn mcu_decode(decoder: *Decoder) SyntaxError!void {
    assert(decoder.frame.component_count >= 1);
    assert(decoder.frame.component_count <= Frame.component_count_max);

    const frame = &decoder.frame;
    const row_bytes = idct.block_size * yuyv.plane_stride;

    for (frame.components[0..frame.component_count], 0..) |*component, index| {
        for (0..component.vertical) |vertical| {
            for (0..component.horizontal) |horizontal| {
                const offset = vertical * row_bytes + horizontal * idct.block_size;

                try decoder.block_decode(.{
                    .component = @intCast(index),
                    .offset = @intCast(offset),
                });
            }
        }
    }
}

fn block_decode(decoder: *Decoder, placement: Placement) SyntaxError!void {
    assert(placement.component < decoder.frame.component_count);
    assert(placement.offset < yuyv.plane_stride * yuyv.plane_stride);

    const frame = &decoder.frame;
    const component = &frame.components[placement.component];
    const table_dc = &frame.huffman_tables[HuffmanTable.class_dc][component.table_dc];
    const predictor = &decoder.predictors[placement.component];

    decoder.reader.fill();

    const difference = try table_dc.decode_coefficient(&decoder.reader);

    if (difference.symbol > category_dc_max) return error.CoefficientInvalid;

    predictor.* += difference.value;
    decoder.block[0] = predictor.*;

    assert(predictor.* >= -predictor_magnitude_max);
    assert(predictor.* <= predictor_magnitude_max);

    const table_ac = &frame.huffman_tables[HuffmanTable.class_ac][component.table_ac];
    const last = try coefficients_decode(&decoder.reader, table_ac, &decoder.block);
    const multipliers = &frame.multipliers[component.quantization];
    const samples = decoder.planes[placement.component][placement.offset..];

    if (last == 0) {
        idct.transform_constant(decoder.block[0], multipliers[0], samples, yuyv.plane_stride);
    } else {
        idct.transform(&decoder.block, multipliers, samples, yuyv.plane_stride);
    }

    decoder.block = @splat(0);
}

fn coefficients_decode(
    reader: *BitReader,
    table: *const HuffmanTable,
    block: *idct.Block,
) SyntaxError!u32 {
    assert(table.value_count <= HuffmanTable.symbol_count_max);
    assert(block.len == idct.coefficient_count);

    var index: u32 = 1;
    var last: u32 = 0;

    for (1..idct.coefficient_count) |_| {
        if (index >= idct.coefficient_count) break;

        reader.fill();

        const coded = try table.decode_coefficient(reader);
        const run = coded.symbol >> 4;
        const size = coded.symbol & size_mask;

        if (size == 0) {
            if (run != run_zeros) break;

            index += run_zeros_length;
            continue;
        }

        index += run;

        if (index >= idct.coefficient_count) return error.CoefficientInvalid;

        block[idct.zigzag_transposed[index]] = coded.value;
        last = index;
        index += 1;
    }

    if (index > idct.coefficient_count) return error.CoefficientInvalid;

    assert(last < idct.coefficient_count);

    return last;
}

const testing = std.testing;

const Golden = struct {
    expected: []const u8,
    image: Image,
    jpeg: []const u8,
};

const difference_max: u8 = 2;
const golden_bytes_max: u32 = 320 * 240 * 2;

const goldens = [_]Golden{
    golden("camera_420_320x240", .{ .height = 240, .sampling = .yuv420, .width = 320 }),
    golden("ffmpeg_422_96x64", .{ .height = 64, .sampling = .yuv422, .width = 96 }),
    golden("testsrc_420_16x4112", .{ .height = 4112, .sampling = .yuv420, .width = 16 }),
    golden("testsrc_420_37x29", .{ .height = 29, .sampling = .yuv420, .width = 37 }),
    golden("testsrc_420_q100_160x120", .{ .height = 120, .sampling = .yuv420, .width = 160 }),
    golden("testsrc_420_restart_rows_80x64", .{ .height = 64, .sampling = .yuv420, .width = 80 }),
    golden("testsrc_420_tables_omitted_96x64", .{ .height = 64, .sampling = .yuv420, .width = 96 }),
    golden("testsrc_422_33x17", .{ .height = 17, .sampling = .yuv422, .width = 33 }),
    golden("testsrc_422_64x48", .{ .height = 48, .sampling = .yuv422, .width = 64 }),
    golden("testsrc_422_optimized_64x48", .{ .height = 48, .sampling = .yuv422, .width = 64 }),
    golden("testsrc_422_restart_64x48", .{ .height = 48, .sampling = .yuv422, .width = 64 }),
    golden("testsrc_422_sixteen_bit_48x32", .{ .height = 32, .sampling = .yuv422, .width = 48 }),
    golden("testsrc_422_tables_omitted_64x48", .{ .height = 48, .sampling = .yuv422, .width = 64 }),
    golden("testsrc_422_tall_48x32", .{ .height = 32, .sampling = .yuv422, .width = 48 }),
    golden("testsrc_440_48x32", .{ .height = 32, .sampling = .yuv440, .width = 48 }),
    golden("testsrc_440_wide_48x32", .{ .height = 32, .sampling = .yuv440, .width = 48 }),
    golden("testsrc_444_48x32", .{ .height = 32, .sampling = .yuv444, .width = 48 }),
    golden("testsrc_gray_37x29", .{ .height = 29, .sampling = .gray, .width = 37 }),
};

fn golden(comptime name: []const u8, image: Image) Golden {
    comptime assert(name.len > 0);
    assert(image.width >= 1);
    assert(image.height >= 1);

    return .{
        .expected = @embedFile("fixtures/" ++ name ++ ".yuyv.gz"),
        .image = image,
        .jpeg = @embedFile("fixtures/" ++ name ++ ".jpg"),
    };
}

fn expected_read(entry: *const Golden, buffer: []u8) ![]const u8 {
    assert(buffer.len >= golden_bytes_max);
    assert(entry.expected.len > 0);

    var input: std.Io.Reader = .fixed(entry.expected);
    var decompress: std.compress.flate.Decompress = .init(&input, .gzip, &.{});
    var writer: std.Io.Writer = .fixed(buffer);
    const length = try decompress.reader.streamRemaining(&writer);

    assert(length <= buffer.len);

    return buffer[0..length];
}

const Comparison = struct {
    actual: []const u8,
    expected: []const u8,
};

fn difference_largest(comparison: *const Comparison) u8 {
    assert(comparison.actual.len == comparison.expected.len);
    assert(comparison.actual.len > 0);

    var largest: u8 = 0;

    for (comparison.actual, comparison.expected) |actual, expected| {
        largest = @max(largest, @max(actual, expected) - @min(actual, expected));
    }

    assert((largest == 0) == std.mem.eql(u8, comparison.actual, comparison.expected));

    return largest;
}

test "decode matches the ffmpeg reference within two levels on every fixture" {
    const decoder = try testing.allocator.create(Decoder);
    defer testing.allocator.destroy(decoder);

    const output = try testing.allocator.alloc(u8, golden_bytes_max);
    defer testing.allocator.free(output);

    const buffer = try testing.allocator.alloc(u8, golden_bytes_max);
    defer testing.allocator.free(buffer);

    for (&goldens) |*entry| {
        const image = try decoder.decode(entry.jpeg, output);
        const expected = try expected_read(entry, buffer);
        const length = yuyv.stride_of(image.width) * image.height;
        const comparison: Comparison = .{ .actual = output[0..length], .expected = expected };

        try testing.expectEqual(entry.image, image);
        try testing.expectEqual(expected.len, length);
        try testing.expect(difference_largest(&comparison) <= difference_max);
    }
}

test "decode gives the same output when the decoder is reused" {
    const decoder = try testing.allocator.create(Decoder);
    defer testing.allocator.destroy(decoder);

    const first = try testing.allocator.alloc(u8, golden_bytes_max);
    defer testing.allocator.free(first);

    const second = try testing.allocator.alloc(u8, golden_bytes_max);
    defer testing.allocator.free(second);

    for (&goldens, 0..) |*entry, index| {
        const other = &goldens[(index + 1) % goldens.len];
        const image = try decoder.decode(entry.jpeg, first);
        const length = yuyv.stride_of(image.width) * image.height;

        _ = try decoder.decode(other.jpeg, second);

        try testing.expectEqual(image, try decoder.decode(entry.jpeg, second));
        try testing.expectEqualSlices(u8, first[0..length], second[0..length]);
    }
}

const Patch = struct {
    marker: u8,
    offset: u32,
    value: u8,
};

const Case = struct {
    expected: Error,
    patch: Patch,
};

const cases_rejected = [_]Case{
    .{
        .expected = error.ArithmeticUnsupported,
        .patch = .{ .marker = 0xC0, .offset = 1, .value = 0xC9 },
    },
    .{
        .expected = error.LosslessUnsupported,
        .patch = .{ .marker = 0xC0, .offset = 1, .value = 0xC3 },
    },
    .{
        .expected = error.HierarchicalUnsupported,
        .patch = .{ .marker = 0xC0, .offset = 1, .value = 0xC5 },
    },
    .{
        .expected = error.PrecisionUnsupported,
        .patch = .{ .marker = 0xC0, .offset = 4, .value = 12 },
    },
    .{
        .expected = error.DimensionsUnsupported,
        .patch = .{ .marker = 0xC0, .offset = 6, .value = 0 },
    },
    .{
        .expected = error.DimensionsUnsupported,
        .patch = .{ .marker = 0xC0, .offset = 7, .value = 0x20 },
    },
    .{
        .expected = error.DimensionsInvalid,
        .patch = .{ .marker = 0xC0, .offset = 8, .value = 0 },
    },
    .{
        .expected = error.ComponentsUnsupported,
        .patch = .{ .marker = 0xC0, .offset = 9, .value = 2 },
    },
    .{
        .expected = error.SamplingUnsupported,
        .patch = .{ .marker = 0xC0, .offset = 11, .value = 0x41 },
    },
    .{
        .expected = error.SamplingUnsupported,
        .patch = .{ .marker = 0xC0, .offset = 14, .value = 0x22 },
    },
    .{
        .expected = error.SegmentInvalid,
        .patch = .{ .marker = 0xC0, .offset = 12, .value = 4 },
    },
    .{
        .expected = error.MarkerInvalid,
        .patch = .{ .marker = 0xD8, .offset = 1, .value = 0xD9 },
    },
    .{
        .expected = error.QuantizationTableInvalid,
        .patch = .{ .marker = 0xDB, .offset = 5, .value = 0 },
    },
    .{
        .expected = error.QuantizationTableInvalid,
        .patch = .{ .marker = 0xDB, .offset = 4, .value = 0x20 },
    },
    .{
        .expected = error.HuffmanTableInvalid,
        .patch = .{ .marker = 0xC4, .offset = 4, .value = 0x20 },
    },
    .{
        .expected = error.HuffmanTableMissing,
        .patch = .{ .marker = 0xDA, .offset = 6, .value = 0x20 },
    },
    .{
        .expected = error.ScanUnsupported,
        .patch = .{ .marker = 0xDA, .offset = 4, .value = 1 },
    },
    .{
        .expected = error.ScanUnsupported,
        .patch = .{ .marker = 0xDA, .offset = 5, .value = 9 },
    },
};

fn patched(source: []const u8, patch: Patch, buffer: []u8) []const u8 {
    assert(buffer.len >= source.len);
    assert(patch.offset < source.len);

    const found = std.mem.find(u8, source, &.{ 0xFF, patch.marker }).?;
    const copy = buffer[0..source.len];

    @memcpy(copy, source);

    copy[found + patch.offset] = patch.value;

    return copy;
}

fn expect_decode_error(expected: Error, bytes: []const u8) !void {
    assert(bytes.len <= bytes_max);
    assert(@errorName(expected).len > 0);

    const decoder = try testing.allocator.create(Decoder);
    defer testing.allocator.destroy(decoder);

    const output = try testing.allocator.alloc(u8, golden_bytes_max);
    defer testing.allocator.free(output);

    try testing.expectError(expected, decoder.decode(bytes, output));
    try testing.expect(decoder.diagnostic <= bytes.len);
}

test "decode names each unsupported process and layout" {
    const base = @embedFile("fixtures/testsrc_422_64x48.jpg");
    const progressive = @embedFile("fixtures/progressive_64x48.jpg");
    const cmyk = @embedFile("fixtures/cmyk_64x48.jpg");
    var buffer: [base.len]u8 = undefined;

    for (cases_rejected) |case| {
        try expect_decode_error(case.expected, patched(base, case.patch, &buffer));
    }

    try expect_decode_error(error.ProgressiveUnsupported, progressive);
    try expect_decode_error(error.ComponentsUnsupported, cmyk);
}

test "decode refuses a frame over the pixel or block bound while each side fits" {
    const base = @embedFile("fixtures/testsrc_422_64x48.jpg");
    const start = std.mem.find(u8, base, &.{ 0xFF, 0xC0 }).?;
    var buffer: [base.len]u8 = undefined;

    @memcpy(&buffer, base);
    std.mem.writeInt(u16, buffer[start + 5 ..][0..2], 7984, .big);
    std.mem.writeInt(u16, buffer[start + 7 ..][0..2], 8000, .big);

    try expect_decode_error(error.DimensionsUnsupported, &buffer);

    std.mem.writeInt(u16, buffer[start + 5 ..][0..2], 4194, .big);

    try expect_decode_error(error.DimensionsUnsupported, &buffer);

    std.mem.writeInt(u16, buffer[start + 5 ..][0..2], 4192, .big);

    try expect_decode_error(error.OutputTooSmall, &buffer);
}

test "decode rejects a damaged stream" {
    const base = @embedFile("fixtures/testsrc_422_restart_64x48.jpg");
    const scan = std.mem.find(u8, base, &.{ 0xFF, 0xDA }).?;
    const restart = std.mem.findPos(u8, base, scan, &.{ 0xFF, 0xD0 }).?;
    var buffer: [base.len]u8 = undefined;

    @memcpy(&buffer, base);
    buffer[restart + 1] = 0xD1;

    try expect_decode_error(error.RestartInvalid, &buffer);
    try expect_decode_error(error.Truncated, base[0 .. scan - 3]);
    try expect_decode_error(error.Truncated, base[0..@divFloor(scan + base.len, 2)]);
    try expect_decode_error(error.Truncated, base[0..1]);
    try expect_decode_error(error.MarkerInvalid, &.{ 0x00, 0x00 });
}

test "decode reports an output buffer smaller than the image" {
    const bytes = @embedFile("fixtures/testsrc_422_33x17.jpg");
    const length = comptime yuyv.stride_of(33) * 17;
    var output: [length]u8 = undefined;
    var decoder: Decoder = undefined;

    try testing.expectError(error.OutputTooSmall, decoder.decode(bytes, output[0 .. length - 1]));

    const image = try decoder.decode(bytes, &output);

    try testing.expectEqual(33, image.width);
    try testing.expectEqual(17, image.height);
}
