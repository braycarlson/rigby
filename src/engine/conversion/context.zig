const std = @import("std");

const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const MelSpectrogram = @import("mel_spectrogram.zig");
const Positional = @import("positional.zig");
const links = @import("links.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Context = @This();

embed: Parameters,
layout: Layout,
norm: Binder.Norm,
positional: Positional,
projection: Parameters,
rotation: u32,

pub const Layout = struct {
    embedded: Region,
    hidden: Region,
    input: Region,
    normed: Region,
    output: Region,
    positions: Region,
    projected: Region,
    unfolded: Region,
};

pub const frames_max: u32 = 1001;
pub const norm_epsilon: f32 = 1e-6;
pub const rotated_channels: u32 = 64;
pub const width: u32 = Positional.width;
const pairs: u32 = @divExact(rotated_channels, 2);
const root = "acoustic_converter";
const sinusoid_base: f64 = 10_000;
const sinusoid_position_last: u32 = 1023;

const projection_names = [3][]const u8{
    root ++ ".transformer_blocks.0.attn.to_q_c",
    root ++ ".transformer_blocks.0.attn.to_k_c",
    root ++ ".transformer_blocks.0.attn.to_v_c",
};

pub fn bind(context: *Context, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(projection_names.len == 3);

    context.embed = try binder.linear(root ++ ".input_embed.linear_cond", .{
        .activation = .identity,
        .bias = .present,
        .inputs = MelSpectrogram.mels,
        .outputs = width,
        .outputs_padded = width,
    });

    try context.positional.bind(binder, root ++ ".input_embed.conv_pos_embed_cond");

    context.norm = try binder.norm(root ++ ".transformer_blocks.0.attn_norm_c", width);

    context.projection = try binder.stacked(&.{
        .inputs = width,
        .names = &projection_names,
        .outputs = width,
    });

    context.rotation = try rotation_bind(binder, frames_max);
}

pub fn rotation_bind(binder: *Binder, positions: u32) Binder.Error!u32 {
    assert(positions > 0);
    assert(binder.offset < std.math.maxInt(u32));

    const count = pairs * positions;
    const table = binder.reserve(2 * count);

    assert(table + 2 * count == binder.offset);

    const values = binder.slot(.{ .count = 2 * count, .first = table }) orelse return table;
    const inverse = binder.scratch[0..pairs];

    try binder.read(root ++ ".rotary_embed.inv_freq", &.{pairs}, inverse);

    for (inverse, 0..) |frequency, pair| {
        for (0..positions) |position| {
            const angle: f32 = @as(f32, @floatFromInt(position)) * frequency;

            values[pair * positions + position] = @floatCast(@cos(@as(f64, angle)));
            values[count + pair * positions + position] = @floatCast(@sin(@as(f64, angle)));
        }
    }

    return table;
}

pub fn rotary_of(tensor: Region, table: u32) program.Operation {
    assert(table > 0);
    assert(tensor.channels == rotated_channels);
    assert(tensor.width <= frames_max);

    return .{ .rotary = .{
        .base = undefined,
        .positions = frames_max,
        .table = table,
        .tensor = tensor,
    } };
}

pub fn layout_take(context: *Context, carver: *Carver, frames: u32) void {
    assert(frames > 0);
    assert(frames <= frames_max);

    const stream: Carver.Sequence = .{ .channels = width, .width = frames };

    context.layout = .{
        .embedded = carver.take(stream),
        .hidden = carver.take(stream),
        .input = carver.take(.{ .channels = MelSpectrogram.mels, .width = frames }),
        .normed = carver.take(stream),
        .output = carver.take(stream),
        .positions = carver.take(stream),
        .projected = carver.take(.{ .channels = 3 * width, .width = frames }),
        .unfolded = carver.take(.{ .channels = Positional.unfolded_channels, .width = frames }),
    };
}

pub fn emit(context: *const Context, operations: *program.Program) void {
    assert(context.layout.output.channels == width);
    assert(context.layout.output.width <= frames_max);

    const layout = &context.layout;

    operations.append(links.residual_of(.{
        .link = .{ .input = layout.input, .output = layout.embedded, .parameters = context.embed },
        .residual = layout.positions,
    }));

    context.positional.emit(operations, .{
        .hidden = layout.hidden,
        .input = layout.embedded,
        .output = layout.output,
        .unfolded = layout.unfolded,
    });

    operations.append(links.norm_of(.{
        .epsilon = norm_epsilon,
        .flow = .{ .input = layout.output, .output = layout.normed },
        .norm = context.norm,
    }));

    operations.append(links.pointwise_of(.{
        .input = layout.normed,
        .output = layout.projected,
        .parameters = context.projection,
    }));

    for ([2]u32{ 0, width }) |first| {
        const head = layout.projected.slice(.{ .count = rotated_channels, .first = first });

        operations.append(rotary_of(head, context.rotation));
    }
}

pub fn positions_fill(frames: u32, output: []f32) void {
    assert(frames > 0);
    assert(output.len == width * frames);

    const half = @divExact(width, 2);

    for (0..half) |index| {
        const exponent: f32 = @as(f32, @floatFromInt(2 * index)) / @as(f32, width);
        const power: f32 = @floatCast(std.math.pow(f64, sinusoid_base, exponent));
        const frequency: f32 = 1.0 / power;

        for (0..frames) |frame| {
            const position: f32 = @floatFromInt(@min(frame, sinusoid_position_last));
            const angle: f64 = position * frequency;

            output[index * frames + frame] = @floatCast(@cos(angle));
            output[(half + index) * frames + frame] = @floatCast(@sin(angle));
        }
    }
}
