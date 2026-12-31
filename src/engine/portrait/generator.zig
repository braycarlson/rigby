const std = @import("std");

const Appearance = @import("appearance.zig");
const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const Extractor = @import("extractor.zig");
const cpu = @import("../cpu.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Generator = @This();

layers: Layers,
layout: Layout,

const Modulation = struct {
    pair: Parameters,
    shared: Parameters,
};

const Block = struct {
    first: Parameters,
    norm_first: Modulation,
    norm_second: Modulation,
    norm_shortcut: Modulation,
    second: Parameters,
    shortcut: Parameters,
};

const Layers = struct {
    blocks: [block_count]Block,
    entry: Parameters,
    image: Parameters,
};

const Scratch = struct {
    activated: Region,
    hidden: Region,
    modulation: Region,
    normalized: Region,
    shortcut: Region,
    transformed: Region,
};

const Layout = struct {
    image: Region,
    input: Region,
    lifted: [2]Region,
    output_activated: Region,
    output_raw: Region,
    scratch: [3]Scratch,
    segments: [3]Region,
    states: [2]Region,
    ups: [2]Region,
};

const Modulated = struct {
    activation: cpu.Activation,
    input: Region,
    modulation: *const Modulation,
    output: Region,
    scratch: *const Scratch,
    segment: Region,
};

const Residual = struct {
    input: Region,
    output: Region,
    scratch: *const Scratch,
    segment: Region,
    shortcut: Region,
};

pub const block_count: u32 = 8;
const middle_count: u32 = 6;
const widths = [block_count + 1]u32{ 512, 512, 512, 512, 512, 512, 512, 256, 64 };
const name_bytes_max: u32 = 96;

comptime {
    assert(middle_count + 2 == block_count);
    assert(widths[block_count] == 64);
}

fn block_name(buffer: []u8, index: u32) []const u8 {
    assert(index < block_count);
    assert(buffer.len >= 16);

    if (index < middle_count) return Binder.print(buffer, "G_middle_{d}", .{index});

    return Binder.print(buffer, "up_{d}", .{index - middle_count});
}

pub fn bind(generator: *Generator, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(widths.len == block_count + 1);

    const layers = &generator.layers;

    layers.entry = try binder.planar("fc", &.{
        .activation = .identity,
        .bias = true,
        .inputs = 256,
        .kernel = 3,
        .outputs = 512,
        .outputs_padded = 512,
    });

    for (&layers.blocks, 0..) |*block, index| {
        var buffer: [name_bytes_max]u8 = undefined;

        block.* = try block_bind(binder, block_name(&buffer, @intCast(index)), @intCast(index));
    }

    layers.image = try binder.planar("conv_img.0", &.{
        .activation = .identity,
        .bias = true,
        .inputs = 64,
        .kernel = 3,
        .outputs = 12,
        .outputs_padded = 12,
    });
}

fn block_bind(binder: *Binder, prefix: []const u8, index: u32) Binder.Error!Block {
    assert(prefix.len > 0);
    assert(index < block_count);

    var buffer: [name_bytes_max]u8 = undefined;
    const inputs = widths[index];
    const outputs = widths[index + 1];
    const middle = @min(inputs, outputs);
    var block: Block = undefined;

    const norm_first = Binder.print(&buffer, "{s}.norm_0", .{prefix});

    block.norm_first = try modulation_bind(binder, norm_first, inputs);

    block.first = try binder.planar(Binder.print(&buffer, "{s}.conv_0", .{prefix}), &.{
        .activation = .identity,
        .bias = true,
        .inputs = inputs,
        .kernel = 3,
        .outputs = middle,
        .outputs_padded = middle,
        .spectral = true,
    });

    const norm_second = Binder.print(&buffer, "{s}.norm_1", .{prefix});

    block.norm_second = try modulation_bind(binder, norm_second, middle);

    block.second = try binder.planar(Binder.print(&buffer, "{s}.conv_1", .{prefix}), &.{
        .activation = .identity,
        .bias = true,
        .inputs = middle,
        .kernel = 3,
        .outputs = outputs,
        .outputs_padded = outputs,
        .spectral = true,
    });

    if (inputs == outputs) return block;

    const norm_shortcut = Binder.print(&buffer, "{s}.norm_s", .{prefix});

    block.norm_shortcut = try modulation_bind(binder, norm_shortcut, inputs);

    block.shortcut = try binder.planar(Binder.print(&buffer, "{s}.conv_s", .{prefix}), &.{
        .activation = .identity,
        .bias = false,
        .inputs = inputs,
        .kernel = 1,
        .outputs = outputs,
        .outputs_padded = outputs,
        .spectral = true,
    });

    return block;
}

fn modulation_bind(binder: *Binder, prefix: []const u8, channels: u32) Binder.Error!Modulation {
    assert(prefix.len > 0);
    assert(channels > 0);

    var buffer: [name_bytes_max]u8 = undefined;

    const shared = try binder.planar(Binder.print(&buffer, "{s}.mlp_shared.0", .{prefix}), &.{
        .activation = .relu,
        .bias = true,
        .inputs = 256,
        .kernel = 3,
        .outputs = 128,
        .outputs_padded = 128,
    });

    return .{ .pair = try binder.modulation(prefix, channels), .shared = shared };
}

pub fn layout_take(generator: *Generator, carver: *Carver, input: Region) void {
    assert(input.channels == 256);
    assert(input.height == input.width);

    const layout = &generator.layout;
    const side = input.height;

    layout.input = input;
    layout.segments[0] = input;
    layout.segments[1] = carver.take(.{ .channels = 256, .side = 2 * side });
    layout.segments[2] = carver.take(.{ .channels = 256, .side = 4 * side });

    layout.states = .{
        carver.take(.{ .channels = 512, .side = side }),
        carver.take(.{ .channels = 512, .side = side }),
    };

    layout.lifted = .{
        carver.take(.{ .channels = 512, .side = 2 * side }),
        carver.take(.{ .channels = 256, .side = 4 * side }),
    };

    layout.ups = .{
        carver.take(.{ .channels = 256, .side = 2 * side }),
        carver.take(.{ .channels = 64, .side = 4 * side }),
    };

    for (&layout.scratch, 0..) |*scratch, level| {
        const channels: u32 = if (level == 0) 512 else widths[middle_count + level - 1];
        const level_side = side << @intCast(level);

        scratch.* = .{
            .activated = carver.take(.{ .channels = channels, .side = level_side }),
            .hidden = carver.take(.{ .channels = 128, .side = level_side }),
            .modulation = carver.take(.{ .channels = 2 * channels, .side = level_side }),
            .normalized = carver.take(.{ .channels = channels, .side = level_side }),
            .shortcut = carver.take(.{
                .channels = widths[middle_count + level],
                .side = level_side,
            }),
            .transformed = carver.take(.{ .channels = channels, .side = level_side }),
        };
    }

    layout.output_activated = carver.take(.{ .channels = 64, .side = 4 * side });
    layout.output_raw = carver.take(.{ .channels = 12, .side = 4 * side });
    layout.image = carver.take(.{ .channels = 3, .side = 8 * side });
}

pub fn emit(generator: *const Generator, operations: *program.Program) void {
    assert(generator.layout.input.channels == 256);
    assert(operations.count < program.operations_max);

    const layers = &generator.layers;
    const layout = &generator.layout;

    operations.append(upsample_of(.{ .input = layout.segments[0], .output = layout.segments[1] }));
    operations.append(upsample_of(.{ .input = layout.segments[1], .output = layout.segments[2] }));

    operations.append(Appearance.dense_of(.{
        .input = layout.input,
        .output = layout.states[0],
        .parameters = layers.entry,
    }));

    var current = layout.states[0];

    for (0..middle_count) |index| {
        const next = layout.states[(index + 1) % 2];

        generator.middle_emit(operations, @intCast(index), .{ .input = current, .output = next });
        current = next;
    }

    for (0..2) |up| {
        operations.append(upsample_of(.{ .input = current, .output = layout.lifted[up] }));

        generator.up_emit(operations, @intCast(up), .{
            .input = layout.lifted[up],
            .output = layout.ups[up],
        });

        current = layout.ups[up];
    }

    operations.append(.{ .activate = .{
        .activation = @backingInt(cpu.Activation.leaky_relu_fifth),
        .base = undefined,
        .input = current,
        .output = layout.output_activated,
    } });

    const activated = layout.output_activated;

    const projection = Appearance.dense_of(.{
        .input = activated,
        .output = layout.output_raw,
        .parameters = layers.image,
    });

    operations.append(projection);

    operations.append(.{ .pixel_shuffle = .{
        .activation = @backingInt(cpu.Activation.sigmoid),
        .base = undefined,
        .input = layout.output_raw,
        .output = layout.image,
    } });
}

fn upsample_of(flow: Carver.Flow) program.Operation {
    assert(flow.input.channels == flow.output.channels);
    assert(flow.output.height == 2 * flow.input.height);

    return .{ .upsample = .{ .base = undefined, .input = flow.input, .output = flow.output } };
}

fn modulate_emit(operations: *program.Program, modulated: Modulated) void {
    assert(modulated.input.size() == modulated.output.size());
    assert(modulated.segment.same_plane(modulated.input.plane()));

    const scratch = modulated.scratch;
    const channels = modulated.input.channels;
    const pair = scratch.modulation.slice(.{ .count = 2 * channels, .first = 0 });

    const shared = modulated.modulation.shared;

    operations.append(Appearance.dense_of(.{
        .input = modulated.segment,

        .output = scratch.hidden,

        .parameters = shared,
    }));

    operations.append(Appearance.dense_of(.{
        .input = scratch.hidden,
        .output = pair,
        .parameters = modulated.modulation.pair,
    }));

    operations.append(.{ .instance_modulate = .{
        .activation = @backingInt(modulated.activation),
        .base = undefined,
        .epsilon = 1e-5,
        .input = modulated.input,
        .modulation = pair,
        .output = modulated.output,
    } });
}

fn middle_emit(
    generator: *const Generator,
    operations: *program.Program,
    index: u32,
    flow: Carver.Flow,
) void {
    assert(index < middle_count);
    assert(flow.input.disjoint(flow.output.range()));

    const block = &generator.layers.blocks[index];
    const scratch = &generator.layout.scratch[0];
    const segment = generator.layout.segments[0];

    generator.residual_emit(operations, block, .{
        .input = flow.input,
        .output = flow.output,
        .scratch = scratch,
        .segment = segment,
        .shortcut = flow.input,
    });
}

fn residual_emit(
    generator: *const Generator,
    operations: *program.Program,
    block: *const Block,
    residual: Residual,
) void {
    assert(residual.input.same_plane(residual.segment.plane()));
    assert(generator.layout.input.channels == 256);

    const scratch = residual.scratch;
    const middle = residual.input.channels;
    const middle_count_block = block_middle(block, residual);
    const transformed = scratch.transformed.slice(.{ .count = middle_count_block, .first = 0 });

    const normalized_second = scratch.normalized.slice(.{
        .count = transformed.channels,
        .first = 0,
    });

    modulate_emit(operations, .{
        .activation = .leaky_relu_fifth,
        .input = residual.input,
        .modulation = &block.norm_first,
        .output = scratch.activated.slice(.{ .count = middle, .first = 0 }),
        .scratch = scratch,
        .segment = residual.segment,
    });

    operations.append(Appearance.dense_of(.{
        .input = scratch.activated.slice(.{ .count = middle, .first = 0 }),
        .output = transformed,
        .parameters = block.first,
    }));

    modulate_emit(operations, .{
        .activation = .leaky_relu_fifth,
        .input = transformed,
        .modulation = &block.norm_second,
        .output = normalized_second,
        .scratch = scratch,
        .segment = residual.segment,
    });

    operations.append(Appearance.dense_of(.{
        .input = normalized_second,

        .output = residual.output,

        .parameters = block.second,
    }));

    operations.append(.{ .add = .{
        .base = undefined,
        .left = residual.output,
        .output = residual.output,
        .right = residual.shortcut,
    } });
}

fn block_middle(block: *const Block, residual: Residual) u32 {
    assert(block.first.weights_count % 9 == 0);
    assert(residual.input.channels > 0);

    return @divExact(block.first.weights_count, residual.input.channels * 9);
}

fn up_emit(
    generator: *const Generator,
    operations: *program.Program,
    up: u32,
    flow: Carver.Flow,
) void {
    assert(up < 2);
    assert(flow.input.same_plane(flow.output.plane()));

    const block = &generator.layers.blocks[middle_count + up];
    const scratch = &generator.layout.scratch[up + 1];
    const segment = generator.layout.segments[up + 1];

    modulate_emit(operations, .{
        .activation = .identity,
        .input = flow.input,
        .modulation = &block.norm_shortcut,
        .output = scratch.normalized,
        .scratch = scratch,
        .segment = segment,
    });

    operations.append(Extractor.pointwise_of(.{
        .input = scratch.normalized,

        .output = scratch.shortcut,

        .parameters = block.shortcut,
    }));

    generator.residual_emit(operations, block, .{
        .input = flow.input,
        .output = flow.output,
        .scratch = scratch,
        .segment = segment,
        .shortcut = scratch.shortcut,
    });
}

pub fn image(generator: *const Generator) Region {
    assert(generator.layout.image.channels == 3);
    assert(generator.layout.image.height > 0);

    return generator.layout.image;
}
