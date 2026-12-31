const std = @import("std");

const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const Encoder = @import("encoder.zig");
const links = @import("links.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Quantizer = @This();

inward: Parameters,
layout: Layout,
outward: Parameters,
scores: u32,
table: u32,

pub const Layout = struct {
    input: Region,
    output: Region,
    projected: Region,
    rows: Region,
};

pub const depth: u32 = 8;
pub const entries: u32 = 16_384;
const name_root = "acoustic_quantizer";

pub fn bind(quantizer: *Quantizer, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(depth % 4 == 0);

    quantizer.inward = try binder.normed(name_root ++ ".in_project", .{
        .activation = .identity,
        .inputs = Encoder.channels,
        .kernel = 1,
        .outputs = depth,
        .outputs_padded = depth,
    });

    quantizer.outward = try binder.normed(name_root ++ ".out_project", .{
        .activation = .identity,
        .inputs = depth,
        .kernel = 1,
        .outputs = Encoder.channels,
        .outputs_padded = Encoder.channels,
    });

    quantizer.scores = binder.reserve(depth * entries);
    quantizer.table = binder.reserve(entries * depth);

    const count = depth * entries;
    const columns = binder.slot(.{ .count = count, .first = quantizer.scores }) orelse return;
    const rows = binder.slot(.{ .count = count, .first = quantizer.table }).?;

    try binder.read(name_root ++ ".codebook.weight", &.{ entries, depth }, rows);

    for (0..entries) |entry| {
        const row = rows[entry * depth ..][0..depth];
        var squares: f32 = 0;

        for (row) |value| squares += value * value;

        const norm: f32 = @max(@sqrt(squares), 1e-12);

        for (row, 0..) |value, channel| {
            const component: f32 = value;

            columns[channel * entries + entry] = component / norm;
        }
    }
}

pub fn layout_take(quantizer: *Quantizer, carver: *Carver, input: Region) void {
    assert(input.channels == Encoder.channels);
    assert(input.width == Encoder.frames);

    const column: Carver.Sequence = .{ .channels = depth, .width = Encoder.frames };

    quantizer.layout = .{
        .input = input,
        .output = carver.take(.{ .channels = Encoder.channels, .width = Encoder.frames }),
        .projected = carver.take(column),
        .rows = carver.take(column),
    };
}

pub fn search_emit(quantizer: *const Quantizer, operations: *program.Program) void {
    assert(quantizer.layout.projected.channels == depth);
    assert(quantizer.layout.rows.channels == depth);

    const layout = &quantizer.layout;

    operations.append(links.pointwise_of(.{
        .input = layout.input,
        .output = layout.projected,
        .parameters = quantizer.inward,
    }));

    operations.append(.{ .codebook = .{
        .base = undefined,
        .bias = 0,
        .bias_present = 0,
        .entries = entries,
        .input = layout.projected,
        .output = layout.rows,
        .pool = 1,
        .scores = quantizer.scores,
        .table = quantizer.table,
    } });
}

pub fn dequantize_emit(quantizer: *const Quantizer, operations: *program.Program) void {
    assert(quantizer.layout.rows.channels == depth);
    assert(quantizer.outward.weights_count == depth * quantizer.layout.output.channels);

    const layout = &quantizer.layout;

    operations.append(links.pointwise_of(.{
        .input = layout.rows,
        .output = layout.output,
        .parameters = quantizer.outward,
    }));
}
