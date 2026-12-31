const std = @import("std");

const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const Encoder = @import("encoder.zig");
const links = @import("links.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Decoder = @This();

blocks: [stages.len]Block,
first: Parameters,
last: Parameters,
layout: Layout,
snake_last: u32,

const Block = struct {
    layout: BlockLayout,
    snake: u32,
    units: [Encoder.units_count]Encoder.Unit,
    upsample: Parameters,
};

const BlockLayout = struct {
    first: Region,
    input: Region,
    phases: Region,
    second: Region,
    spread: Region,
    upsampled: Region,
};

pub const Layout = struct {
    first: Region,
    input: Region,
    output: Region,
};

pub const crop_frames: u32 = 96;
pub const hop: u32 = 320;
pub const kept_first: u32 = 34_560 - hop * crop_frames;
pub const kept_samples: u32 = 2240;
pub const outputs_padded: u32 = 4;
pub const unfolded_size: u32 = Encoder.kernel * width_last * hop * frames_decoded;
const frames_decoded: u32 = Encoder.frames - crop_frames;
const kernel_last: u32 = 7;
const root = "acoustic_decoder.model";
const width_first: u32 = 1536;
const width_last: u32 = 96;

const stages = [_]Binder.Upsampler{
    .{ .inputs = 1536, .kernel = 16, .outputs = 768, .stride = 8 },
    .{ .inputs = 768, .kernel = 11, .outputs = 384, .stride = 5 },
    .{ .inputs = 384, .kernel = 8, .outputs = 192, .stride = 4 },
    .{ .inputs = 192, .kernel = 4, .outputs = 96, .stride = 2 },
};

comptime {
    var length: u32 = 1;

    for (stages) |stage| length *= stage.stride;

    assert(length == hop);
    assert(stages[0].inputs == width_first);
    assert(stages[stages.len - 1].outputs == width_last);
    assert(kept_first + kept_samples <= hop * frames_decoded);
}

pub fn bind(decoder: *Decoder, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(decoder.blocks.len == stages.len);

    var buffer: [Binder.name_bytes_max]u8 = undefined;

    decoder.first = try binder.normed(root ++ ".0", .{
        .activation = .identity,
        .inputs = Encoder.channels,
        .kernel = Encoder.kernel,
        .outputs = width_first,
        .outputs_padded = width_first,
    });

    for (&decoder.blocks, stages, 1..) |*block, stage, number| {
        const snake = Binder.print(&buffer, root ++ ".{d}.block.0.alpha", .{number});

        block.snake = try Encoder.snake_bind(binder, snake, stage.inputs);

        const upsample = Binder.print(&buffer, root ++ ".{d}.block.1", .{number});

        block.upsample = try binder.polyphase(upsample, stage);

        for (&block.units, 2..) |*unit, index| {
            const name = Binder.print(&buffer, root ++ ".{d}.block.{d}.block", .{ number, index });

            unit.* = try Encoder.unit_bind(binder, name, stage.outputs);
        }
    }

    decoder.snake_last = try Encoder.snake_bind(binder, root ++ ".5.alpha", width_last);

    decoder.last = try binder.normed(root ++ ".6", .{
        .activation = .tanh,
        .inputs = width_last,
        .kernel = kernel_last,
        .outputs = 1,
        .outputs_padded = outputs_padded,
    });
}

pub fn layout_take(decoder: *Decoder, carver: *Carver, input: Region) void {
    assert(input.channels == Encoder.channels);
    assert(input.width == Encoder.frames);

    const first = carver.take(.{ .channels = width_first, .width = frames_decoded });
    var current = first;

    for (&decoder.blocks, stages) |*block, stage| {
        const length = stage.stride * current.width;
        const stream: Carver.Sequence = .{ .channels = stage.outputs, .width = length };

        block.layout = .{
            .first = carver.take(stream),
            .input = current,
            .phases = carver.take(.{ .channels = stage.rows(), .width = current.width }),
            .second = carver.take(stream),
            .spread = carver.take(stream),
            .upsampled = carver.take(stream),
        };

        current = block.layout.first;
    }

    decoder.layout = .{
        .first = first,
        .input = input,
        .output = carver.take(.{ .channels = outputs_padded, .width = kept_samples }),
    };
}

pub fn emit(decoder: *const Decoder, operations: *program.Program, scratch: Region) void {
    assert(scratch.size() >= unfolded_size);
    assert(decoder.layout.first.width == frames_decoded);

    const layout = &decoder.layout;

    const columns = Carver.view(scratch, .{
        .channels = Encoder.kernel * Encoder.channels,
        .width = frames_decoded,
    });

    operations.append(links.unfold_of(&.{
        .flow = .{ .input = layout.input, .output = columns },
        .kernel = Encoder.kernel,
        .origin = @as(i32, crop_frames - @divExact(Encoder.kernel - 1, 2)),
    }));

    operations.append(links.pointwise_of(.{
        .input = columns,
        .output = layout.first,
        .parameters = decoder.first,
    }));

    for (&decoder.blocks, stages) |*block, stage| block_emit(operations, block, stage, scratch);

    const last = decoder.blocks[stages.len - 1].layout.first;

    const unfolded: Carver.Sequence = .{
        .channels = kernel_last * width_last,
        .width = kept_samples,
    };

    const window = Carver.view(scratch, unfolded);

    operations.append(links.unfold_of(&.{
        .flow = .{ .input = last, .output = window },
        .kernel = kernel_last,
        .origin = @as(i32, kept_first - @divExact(kernel_last - 1, 2)),
        .snake = decoder.snake_last,
    }));

    operations.append(links.pointwise_of(.{
        .input = window,
        .output = layout.output,
        .parameters = decoder.last,
    }));
}

fn block_emit(
    operations: *program.Program,
    block: *const Block,
    stage: Binder.Upsampler,
    scratch: Region,
) void {
    assert(block.layout.input.channels == stage.inputs);
    assert(block.layout.upsampled.width == stage.stride * block.layout.input.width);
    assert(scratch.size() >= stage.length() * block.layout.input.width);

    const layout = &block.layout;
    const targets = [Encoder.units_count]Region{ layout.first, layout.second, layout.first };

    const columns = Carver.view(scratch, .{
        .channels = stage.length(),
        .width = layout.input.width,
    });

    operations.append(links.unfold_of(&.{
        .flow = .{ .input = layout.input, .output = columns },
        .kernel = stage.taps(),
        .origin = stage.origin(),
        .snake = block.snake,
    }));

    operations.append(links.pointwise_of(.{
        .input = columns,
        .output = layout.phases,
        .parameters = block.upsample,
    }));

    operations.append(links.shuffle_of(.{ .input = layout.phases, .output = layout.upsampled }));

    var current = layout.upsampled;

    for (&block.units, Encoder.dilations, targets) |*unit, dilation, target| {
        const residing: Encoder.Residing = .{
            .flow = .{ .input = current, .output = target },
            .scratch = scratch,
            .spread = layout.spread,
        };

        Encoder.unit_emit(operations, unit, residing, dilation);
        current = target;
    }
}
