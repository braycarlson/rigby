const std = @import("std");

const HuffmanTable = @import("huffman_table.zig");
const idct = @import("idct.zig");

const assert = std.debug.assert;

bytes: []const u8,
component_count: u32,
components: [component_count_max]Component,
height: u32,
huffman_defined: [HuffmanTable.class_count][HuffmanTable.identifier_count]bool,
huffman_tables: [HuffmanTable.class_count][HuffmanTable.identifier_count]HuffmanTable,
mcu_columns: u32,
mcu_height: u32,
mcu_rows: u32,
mcu_width: u32,
multipliers: [quantization_count]idct.Multipliers,
position: u32,
quantization_defined: [quantization_count]bool,
restart_interval: u32,
sampling: Sampling,
seen: bool,
width: u32,

const Frame = @This();

pub const Component = struct {
    horizontal: u32,
    identifier: u8,
    quantization: u32,
    table_ac: u32,
    table_dc: u32,
    vertical: u32,
};

pub const Sampling = enum {
    gray,
    yuv420,
    yuv422,
    yuv440,
    yuv444,

    pub fn horizontal_ratio(sampling: Sampling) u32 {
        return switch (sampling) {
            .yuv420, .yuv422 => 2,
            .gray, .yuv440, .yuv444 => 1,
        };
    }

    pub fn vertical_ratio(sampling: Sampling) u32 {
        return switch (sampling) {
            .yuv420, .yuv440 => 2,
            .gray, .yuv422, .yuv444 => 1,
        };
    }
};

pub const Error = error{
    ArithmeticUnsupported,
    ComponentsUnsupported,
    DimensionsInvalid,
    DimensionsUnsupported,
    HierarchicalUnsupported,
    HuffmanTableInvalid,
    HuffmanTableMissing,
    LosslessUnsupported,
    MarkerInvalid,
    PrecisionUnsupported,
    ProgressiveUnsupported,
    QuantizationTableInvalid,
    QuantizationTableMissing,
    SamplingUnsupported,
    ScanUnsupported,
    SegmentInvalid,
    Truncated,
};

pub const blocks_per_component_max: u32 = @divExact(pixels_max, idct.coefficient_count);
pub const component_count_max: u32 = 3;
pub const factor_max: u32 = 2;
pub const height_max: u32 = 8192;
pub const pixels_max: u32 = 1 << 25;
pub const width_max: u32 = 8192;
const huffman_header_bytes: u32 = 1 + HuffmanTable.code_length_max;
const length_bytes: u32 = 2;
const precision_bits: u8 = 8;
const quantization_count: u32 = 4;
const marker_application_first: u8 = 0xE0;
const marker_application_last: u8 = 0xEF;
const marker_arithmetic_conditioning: u8 = 0xCC;
const marker_comment: u8 = 0xFE;
const marker_end_of_image: u8 = 0xD9;
const marker_expand_reference: u8 = 0xDF;
const marker_extension_first: u8 = 0xF0;
const marker_extension_last: u8 = 0xFD;
const marker_hierarchical_progression: u8 = 0xDE;
const marker_huffman_tables: u8 = 0xC4;
const marker_prefix: u8 = 0xFF;
const marker_quantization_tables: u8 = 0xDB;
const marker_restart_interval: u8 = 0xDD;
const marker_start_of_image: u8 = 0xD8;
const marker_start_of_scan: u8 = 0xDA;
const marker_temporary: u8 = 0x01;

comptime {
    assert(factor_max * idct.block_size <= 16);
    assert(component_count_max == 3);
    assert(width_max <= std.math.maxInt(u16));
    assert(height_max <= std.math.maxInt(u16));
    assert(pixels_max < width_max * height_max);
}

pub fn parse(frame: *Frame, bytes: []const u8) Error!void {
    assert(bytes.len <= std.math.maxInt(u32));

    frame.reset(bytes);

    if (bytes.len < length_bytes) return error.Truncated;
    if (bytes[0] != marker_prefix) return error.MarkerInvalid;
    if (bytes[1] != marker_start_of_image) return error.MarkerInvalid;

    frame.position = length_bytes;

    for (0..bytes.len) |_| {
        const marker = try frame.marker_read();

        if (marker == marker_start_of_scan) return frame.scan_header_read();

        try frame.segment_read(marker);
    }

    return error.Truncated;
}

fn reset(frame: *Frame, bytes: []const u8) void {
    assert(bytes.len <= std.math.maxInt(u32));
    assert(HuffmanTable.defaults[0].len == 2);

    frame.bytes = bytes;
    frame.component_count = 0;
    frame.height = 0;
    frame.position = 0;
    frame.quantization_defined = @splat(false);
    frame.restart_interval = 0;
    frame.seen = false;
    frame.width = 0;

    for (0..HuffmanTable.class_count) |class| {
        frame.huffman_tables[class][0..2].* = HuffmanTable.defaults[class];
        frame.huffman_defined[class] = .{ true, true, false, false };
    }
}

fn marker_read(frame: *Frame) Error!u8 {
    assert(frame.position <= frame.bytes.len);
    assert(frame.position >= length_bytes);

    const bytes = frame.bytes;

    if (frame.position >= bytes.len) return error.Truncated;
    if (bytes[frame.position] != marker_prefix) return error.MarkerInvalid;

    const code = std.mem.findNonePos(u8, bytes, frame.position, &.{marker_prefix}) orelse
        return error.Truncated;

    frame.position = @intCast(code + 1);

    if (bytes[code] == 0) return error.MarkerInvalid;

    return bytes[code];
}

fn segment_read(frame: *Frame, marker: u8) Error!void {
    assert(marker != marker_prefix);
    assert(marker != marker_start_of_scan);

    switch (marker) {
        0xC0, 0xC1 => return frame.frame_header_read(),
        0xC2 => return error.ProgressiveUnsupported,
        0xC3 => return error.LosslessUnsupported,
        0xC5...0xC7, marker_hierarchical_progression, marker_expand_reference => {
            return error.HierarchicalUnsupported;
        },
        0xC9...0xCB, 0xCD...0xCF, marker_arithmetic_conditioning => {
            return error.ArithmeticUnsupported;
        },
        marker_huffman_tables => return frame.huffman_tables_read(),
        marker_quantization_tables => return frame.quantization_tables_read(),
        marker_restart_interval => return frame.restart_interval_read(),
        marker_end_of_image => return error.Truncated,
        marker_temporary => return,
        marker_application_first...marker_application_last,
        marker_extension_first...marker_extension_last,
        marker_comment,
        => {
            _ = try frame.segment_take();
        },
        else => return error.MarkerInvalid,
    }
}

fn segment_take(frame: *Frame) Error![]const u8 {
    assert(frame.position <= frame.bytes.len);
    assert(frame.position >= length_bytes);

    const bytes = frame.bytes;
    const remaining = bytes.len - frame.position;

    if (remaining < length_bytes) return error.Truncated;

    const length = std.mem.readInt(u16, bytes[frame.position..][0..length_bytes], .big);

    if (length < length_bytes) return error.SegmentInvalid;
    if (remaining < length) return error.Truncated;

    const payload = bytes[frame.position + length_bytes .. frame.position + length];

    frame.position += length;

    assert(frame.position <= bytes.len);

    return payload;
}

fn quantization_tables_read(frame: *Frame) Error!void {
    assert(frame.position <= frame.bytes.len);

    var rest = try frame.segment_take();

    for (0..rest.len) |_| {
        if (rest.len == 0) return;

        const precision = rest[0] >> 4;
        const identifier = rest[0] & 15;

        if (precision > 1) return error.QuantizationTableInvalid;
        if (identifier >= quantization_count) return error.QuantizationTableInvalid;

        const size = idct.coefficient_count * (@as(u32, precision) + 1);

        if (rest.len < 1 + size) return error.SegmentInvalid;

        var values: idct.Quantization = undefined;

        for (&values, 0..) |*value, index| {
            value.* = if (precision == 0)
                rest[1 + index]
            else
                std.mem.readInt(u16, rest[1 + 2 * index ..][0..2], .big);
        }

        if (std.mem.findScalar(u16, &values, 0) != null) return error.QuantizationTableInvalid;

        frame.multipliers[identifier] = idct.multipliers_of(&values);
        frame.quantization_defined[identifier] = true;
        rest = rest[1 + size ..];
    }

    assert(rest.len == 0);
}

fn huffman_tables_read(frame: *Frame) Error!void {
    assert(frame.position <= frame.bytes.len);

    var rest = try frame.segment_take();

    for (0..rest.len) |_| {
        if (rest.len == 0) return;
        if (rest.len < huffman_header_bytes) return error.SegmentInvalid;

        const class = rest[0] >> 4;
        const identifier = rest[0] & 15;

        if (class >= HuffmanTable.class_count) return error.HuffmanTableInvalid;
        if (identifier >= HuffmanTable.identifier_count) return error.HuffmanTableInvalid;

        const total = HuffmanTable.counts_total(rest[1..huffman_header_bytes]);

        if (total > HuffmanTable.symbol_count_max) return error.HuffmanTableInvalid;
        if (rest.len < huffman_header_bytes + total) return error.SegmentInvalid;

        const definition: HuffmanTable.Definition = .{
            .counts = rest[1..huffman_header_bytes].*,
            .values = rest[huffman_header_bytes..][0..total],
        };

        try frame.huffman_tables[class][identifier].build(&definition);

        frame.huffman_defined[class][identifier] = true;
        rest = rest[huffman_header_bytes + total ..];
    }

    assert(rest.len == 0);
}

fn restart_interval_read(frame: *Frame) Error!void {
    assert(frame.position <= frame.bytes.len);

    const payload = try frame.segment_take();

    if (payload.len != 2) return error.SegmentInvalid;

    frame.restart_interval = std.mem.readInt(u16, payload[0..2], .big);

    assert(frame.restart_interval <= std.math.maxInt(u16));
    assert(frame.position <= frame.bytes.len);
}

fn frame_header_read(frame: *Frame) Error!void {
    assert(frame.position <= frame.bytes.len);

    if (frame.seen) return error.MarkerInvalid;

    const payload = try frame.segment_take();

    if (payload.len < 6) return error.SegmentInvalid;
    if (payload[0] != precision_bits) return error.PrecisionUnsupported;

    const count = payload[5];

    if (count != 1) {
        if (count != component_count_max) return error.ComponentsUnsupported;
    }

    if (payload.len != 6 + 3 * @as(u32, count)) return error.SegmentInvalid;

    frame.height = std.mem.readInt(u16, payload[1..3], .big);
    frame.width = std.mem.readInt(u16, payload[3..5], .big);

    if (frame.width == 0) return error.DimensionsInvalid;
    if (frame.height == 0) return error.DimensionsUnsupported;
    if (frame.width > width_max) return error.DimensionsUnsupported;
    if (frame.height > height_max) return error.DimensionsUnsupported;
    if (frame.width * frame.height > pixels_max) return error.DimensionsUnsupported;

    for (0..count) |index| {
        try frame.component_read(payload[6 + 3 * index ..][0..3], @intCast(index));
    }

    frame.component_count = count;
    frame.seen = true;

    try frame.geometry_derive();

    assert(frame.mcu_columns * frame.mcu_width >= frame.width);
}

fn component_read(frame: *Frame, fields: *const [3]u8, index: u32) Error!void {
    assert(index < component_count_max);
    assert(fields.len == 3);

    const horizontal = fields[1] >> 4;
    const vertical = fields[1] & 15;

    if (horizontal < 1) return error.SamplingUnsupported;
    if (horizontal > factor_max) return error.SamplingUnsupported;
    if (vertical < 1) return error.SamplingUnsupported;
    if (vertical > factor_max) return error.SamplingUnsupported;
    if (fields[2] >= quantization_count) return error.SegmentInvalid;

    for (frame.components[0..index]) |component| {
        if (component.identifier == fields[0]) return error.SegmentInvalid;
    }

    frame.components[index] = .{
        .horizontal = horizontal,
        .identifier = fields[0],
        .quantization = fields[2],
        .table_ac = 0,
        .table_dc = 0,
        .vertical = vertical,
    };

    assert(frame.components[index].horizontal <= factor_max);
    assert(frame.components[index].vertical <= factor_max);
}

fn geometry_derive(frame: *Frame) Error!void {
    assert(frame.seen);
    assert(frame.component_count >= 1);

    if (frame.component_count == 1) {
        frame.components[0].horizontal = 1;
        frame.components[0].vertical = 1;
        frame.sampling = .gray;
    } else {
        frame.sampling = try frame.sampling_classify();
    }

    frame.mcu_width = idct.block_size * frame.components[0].horizontal;
    frame.mcu_height = idct.block_size * frame.components[0].vertical;
    frame.mcu_columns = @divFloor(frame.width + frame.mcu_width - 1, frame.mcu_width);
    frame.mcu_rows = @divFloor(frame.height + frame.mcu_height - 1, frame.mcu_height);

    assert(frame.mcu_columns * frame.mcu_width >= frame.width);

    assert(frame.mcu_rows * frame.mcu_height >= frame.height);

    const luma = &frame.components[0];
    const blocks = frame.mcu_columns * frame.mcu_rows * luma.horizontal * luma.vertical;

    if (blocks > blocks_per_component_max) return error.DimensionsUnsupported;
}

fn sampling_classify(frame: *const Frame) Error!Sampling {
    assert(frame.component_count == component_count_max);

    const luma = frame.components[0];
    const blue = frame.components[1];
    const red = frame.components[2];

    if (blue.horizontal != red.horizontal) return error.SamplingUnsupported;
    if (blue.vertical != red.vertical) return error.SamplingUnsupported;
    if (blue.horizontal > luma.horizontal) return error.SamplingUnsupported;
    if (blue.vertical > luma.vertical) return error.SamplingUnsupported;

    const horizontal = @divExact(luma.horizontal, blue.horizontal);
    const vertical = @divExact(luma.vertical, blue.vertical);

    assert(horizontal <= factor_max);
    assert(vertical <= factor_max);

    if (horizontal == 2) return if (vertical == 2) .yuv420 else .yuv422;

    return if (vertical == 2) .yuv440 else .yuv444;
}

fn scan_header_read(frame: *Frame) Error!void {
    assert(frame.position <= frame.bytes.len);

    if (!frame.seen) return error.MarkerInvalid;

    const payload = try frame.segment_take();

    if (payload.len < 1) return error.SegmentInvalid;
    if (payload[0] != frame.component_count) return error.ScanUnsupported;
    if (payload.len != 1 + 2 * frame.component_count + 3) return error.SegmentInvalid;

    for (frame.components[0..frame.component_count], 0..) |*component, index| {
        const selector = payload[1 + 2 * index];
        const tables = payload[2 + 2 * index];

        if (selector != component.identifier) return error.ScanUnsupported;

        component.table_dc = tables >> 4;
        component.table_ac = tables & 15;

        try frame.tables_check(component);
    }

    assert(frame.position <= frame.bytes.len);
}

fn tables_check(frame: *const Frame, component: *const Component) Error!void {
    assert(component.quantization < quantization_count);
    assert(frame.seen);

    if (component.table_dc >= HuffmanTable.identifier_count) return error.SegmentInvalid;
    if (component.table_ac >= HuffmanTable.identifier_count) return error.SegmentInvalid;

    const defined_dc = frame.huffman_defined[HuffmanTable.class_dc];
    const defined_ac = frame.huffman_defined[HuffmanTable.class_ac];

    if (!defined_dc[component.table_dc]) return error.HuffmanTableMissing;
    if (!defined_ac[component.table_ac]) return error.HuffmanTableMissing;
    if (!frame.quantization_defined[component.quantization]) return error.QuantizationTableMissing;

    assert(frame.multipliers[component.quantization][0] > 0.0);
}
