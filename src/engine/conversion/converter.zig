const std = @import("std");

const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const Context = @import("context.zig");
const Positional = @import("positional.zig");
const cpu = @import("../cpu.zig");
const links = @import("links.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Converter = @This();

blocks: [blocks_count]Block,
input: Parameters,
layout: Layout,
modulation: u32,
output: Parameters,
positional: Positional,
rotation: u32,
zeros: u32,

const Block = struct {
    feed: FeedForward,
    out: Parameters,
    projection: Parameters,
    source: ?Source,
    update: ?Update,
};

const Source = struct {
    norm: Binder.Norm,
    projection: Parameters,
};

const Update = struct {
    feed: FeedForward,
    norm: Binder.Norm,
    out: Parameters,
};

const FeedForward = struct {
    contract: Parameters,
    expand: Parameters,
};

const Turn = struct {
    context: Region,
    frames: u32,
    index: u32,
};

const Joint = struct {
    context: Region,
    output: Region,
    queries: Region,
};

const Gating = struct {
    gate: u32,
    input: Region,
    parameters: Parameters,
};

pub const ContextLayout = struct {
    attended: Region,
    first: Region,
    hidden: Region,
    initial: Region,
    middle: Region,
    normed: Region,
    projected: Region,
    projected_initial: Region,
};

pub const Layout = struct {
    attended: Region,
    context: ContextLayout,
    embedded: Region,
    hidden: Region,
    input: Region,
    normed: Region,
    output: Region,
    positional_hidden: Region,
    projected: Region,
    stream: Region,
    update: Region,
};

const Updating = struct {
    context: Region,
    turn: Turn,
};

pub const blocks_count: u32 = 6;
pub const block_modulation: u32 = 6 * width;
pub const frames: u32 = 120;
pub const inputs: u32 = 1024;
pub const modulation_size: u32 = blocks_count * block_modulation + 2 * width;
pub const outputs: u32 = 1024;
pub const unfolded_size: u32 = Positional.unfolded_channels * frames;
pub const width: u32 = Context.width;
const heads: u32 = 8;
const hidden_width: u32 = 2048;
const root = "acoustic_converter";
const scale: f32 = 0.125;

const linear_width: Binder.Linear = .{
    .activation = .identity,
    .bias = .present,
    .inputs = width,
    .outputs = width,
    .outputs_padded = width,
};

pub fn bind(converter: *Converter, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(converter.blocks.len == blocks_count);

    converter.input = try binder.linear(root ++ ".input_embed.linear_x", .{
        .activation = .identity,
        .bias = .present,
        .inputs = inputs,
        .outputs = width,
        .outputs_padded = width,
    });

    try converter.positional.bind(binder, root ++ ".input_embed.conv_pos_embed_x");

    for (&converter.blocks, 0..) |*block, index| block.* = try block_bind(binder, @intCast(index));

    converter.output = try binder.linear(root ++ ".proj_out", .{
        .activation = .identity,
        .bias = .present,
        .inputs = width,
        .outputs = outputs,
        .outputs_padded = outputs,
    });

    converter.rotation = try Context.rotation_bind(binder, Context.frames_max);
    converter.zeros = binder.filled(width, 0);
}

pub fn modulation_reserve(converter: *Converter, binder: *Binder) void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(modulation_size > 0);

    converter.modulation = binder.filled(modulation_size, 0);
}

fn block_bind(binder: *Binder, index: u32) Binder.Error!Block {
    assert(index < blocks_count);
    assert(hidden_width > width);

    var buffer: [Binder.name_bytes_max]u8 = undefined;
    const path = Binder.print(&buffer, root ++ ".transformer_blocks.{d}", .{index});
    var block: Block = undefined;
    var name: [Binder.name_bytes_max]u8 = undefined;

    block.projection = try projection_bind(binder, path, &.{ "to_q", "to_k", "to_v" });
    block.out = try binder.linear(Binder.print(&name, "{s}.attn.to_out.0", .{path}), linear_width);
    block.feed = try feed_bind(binder, Binder.print(&name, "{s}.ff_x", .{path}));
    block.source = null;
    block.update = null;

    const last = index == blocks_count - 1;

    if (index > 0) {
        const keyed: []const []const u8 = &.{ "to_k_c", "to_v_c" };
        const queried: []const []const u8 = &.{ "to_q_c", "to_k_c", "to_v_c" };
        const suffixes = if (last) keyed else queried;
        const norm = try binder.norm(Binder.print(&name, "{s}.attn_norm_c", .{path}), width);

        block.source = .{ .norm = norm, .projection = try projection_bind(binder, path, suffixes) };
    }

    if (!last) block.update = try update_bind(binder, path);

    return block;
}

fn update_bind(binder: *Binder, path: []const u8) Binder.Error!Update {
    assert(path.len > 0);
    assert(width % 4 == 0);

    var name: [Binder.name_bytes_max]u8 = undefined;
    const feed = try feed_bind(binder, Binder.print(&name, "{s}.ff_c", .{path}));
    const norm = try binder.norm(Binder.print(&name, "{s}.ff_norm_c", .{path}), width);
    const out = try binder.linear(Binder.print(&name, "{s}.attn.to_out_c", .{path}), linear_width);

    return .{ .feed = feed, .norm = norm, .out = out };
}

fn projection_bind(
    binder: *Binder,
    path: []const u8,
    suffixes: []const []const u8,
) Binder.Error!Parameters {
    assert(path.len > 0);
    assert(suffixes.len > 0);
    assert(suffixes.len <= 3);

    var storage: [3][Binder.name_bytes_max]u8 = undefined;
    var names: [3][]const u8 = undefined;

    for (suffixes, 0..) |suffix, index| {
        names[index] = Binder.print(&storage[index], "{s}.attn.{s}", .{ path, suffix });
    }

    return binder.stacked(&.{ .inputs = width, .names = names[0..suffixes.len], .outputs = width });
}

fn feed_bind(binder: *Binder, path: []const u8) Binder.Error!FeedForward {
    assert(path.len > 0);
    assert(hidden_width % 4 == 0);

    var name: [Binder.name_bytes_max]u8 = undefined;

    const expand = try binder.linear(Binder.print(&name, "{s}.ff.0.0", .{path}), .{
        .activation = .gelu_tanh,
        .bias = .present,
        .inputs = width,
        .outputs = hidden_width,
        .outputs_padded = hidden_width,
    });

    const contract = try binder.linear(Binder.print(&name, "{s}.ff.1", .{path}), .{
        .activation = .identity,
        .bias = .present,
        .inputs = hidden_width,
        .outputs = width,
        .outputs_padded = width,
    });

    return .{ .contract = contract, .expand = expand };
}

pub fn layout_take(converter: *Converter, carver: *Carver, input: Region) void {
    assert(input.channels == inputs);
    assert(input.width == frames);

    const stream: Carver.Sequence = .{ .channels = width, .width = frames };
    const context: Carver.Sequence = .{ .channels = width, .width = Context.frames_max };
    const joined: Carver.Sequence = .{ .channels = 3 * width, .width = Context.frames_max };

    converter.layout = .{
        .attended = carver.take(stream),
        .context = .{
            .attended = carver.take(context),
            .first = carver.take(context),
            .hidden = carver.take(.{ .channels = hidden_width, .width = Context.frames_max }),
            .initial = carver.take(context),
            .middle = carver.take(context),
            .normed = carver.take(context),
            .projected = carver.take(joined),
            .projected_initial = carver.take(joined),
        },
        .embedded = carver.take(stream),
        .hidden = carver.take(.{ .channels = hidden_width, .width = frames }),
        .input = input,
        .normed = carver.take(stream),
        .output = carver.take(.{ .channels = outputs, .width = frames }),
        .positional_hidden = carver.take(stream),
        .projected = carver.take(.{ .channels = 3 * width, .width = frames }),
        .stream = carver.take(stream),
        .update = carver.take(stream),
    };
}

pub fn narrowed(region: Region, count: u32) Region {
    assert(region.height == 1);
    assert(count <= region.width);

    return .{ .channels = region.channels, .height = 1, .offset = region.offset, .width = count };
}

pub fn emit(
    converter: *const Converter,
    operations: *program.Program,
    scratch: Region,
    context_frames: u32,
) void {
    assert(context_frames > 0);
    assert(context_frames <= Context.frames_max);
    assert(scratch.size() >= unfolded_size);

    const layout = &converter.layout;
    const columns: Carver.Sequence = .{ .channels = Positional.unfolded_channels, .width = frames };
    const unfolded = Carver.view(scratch, columns);
    const output_norm = converter.modulation + blocks_count * block_modulation;

    operations.append(links.pointwise_of(.{
        .input = layout.input,
        .output = layout.embedded,
        .parameters = converter.input,
    }));

    converter.positional.emit(operations, .{
        .hidden = layout.positional_hidden,
        .input = layout.embedded,
        .output = layout.stream,
        .unfolded = unfolded,
    });

    var context = narrowed(layout.context.initial, context_frames);

    for (&converter.blocks, 0..) |*block, index| {
        const turn: Turn = .{
            .context = context,
            .frames = context_frames,
            .index = @intCast(index),
        };

        context = converter.block_emit(operations, block, turn);
    }

    operations.append(links.norm_of(.{
        .epsilon = Context.norm_epsilon,
        .flow = .{ .input = layout.stream, .output = layout.normed },
        .norm = .{ .beta = output_norm + width, .gamma = output_norm },
    }));

    operations.append(links.pointwise_of(.{
        .input = layout.normed,
        .output = layout.output,
        .parameters = converter.output,
    }));
}

fn block_emit(
    converter: *const Converter,
    operations: *program.Program,
    block: *const Block,
    turn: Turn,
) Region {
    assert(turn.index < blocks_count);
    assert(turn.context.width == turn.frames);

    const layout = &converter.layout;
    const base = converter.modulation + turn.index * block_modulation;

    operations.append(links.norm_of(.{
        .epsilon = Context.norm_epsilon,
        .flow = .{ .input = layout.stream, .output = layout.normed },
        .norm = .{ .beta = base, .gamma = base + width },
    }));

    operations.append(links.pointwise_of(.{
        .input = layout.normed,
        .output = layout.projected,
        .parameters = block.projection,
    }));

    for ([2]u32{ 0, width }) |first| {
        const head = layout.projected.slice(.{ .count = Context.rotated_channels, .first = first });

        operations.append(Context.rotary_of(head, converter.rotation));
    }

    const context = converter.context_project(operations, block, turn);
    const queries = layout.projected.slice(.{ .count = width, .first = 0 });

    operations.append(converter.attention_of(.{
        .context = context,
        .output = layout.attended,
        .queries = queries,
    }));

    const next = if (block.update) |*update| converter.context_update(operations, update, .{
        .context = context,
        .turn = turn,
    }) else turn.context;

    converter.gated_emit(operations, .{
        .gate = base + 2 * width,
        .input = layout.attended,
        .parameters = block.out,
    });

    converter.feed_emit(operations, block, base);

    return next;
}

fn feed_emit(
    converter: *const Converter,
    operations: *program.Program,
    block: *const Block,
    base: u32,
) void {
    assert(base >= converter.modulation);
    assert(base + block_modulation <= converter.modulation + modulation_size);

    const layout = &converter.layout;

    operations.append(links.norm_of(.{
        .epsilon = Context.norm_epsilon,
        .flow = .{ .input = layout.stream, .output = layout.normed },
        .norm = .{ .beta = base + 3 * width, .gamma = base + 4 * width },
    }));

    operations.append(links.pointwise_of(.{
        .input = layout.normed,
        .output = layout.hidden,
        .parameters = block.feed.expand,
    }));

    converter.gated_emit(operations, .{
        .gate = base + 5 * width,
        .input = layout.hidden,
        .parameters = block.feed.contract,
    });
}

fn context_project(
    converter: *const Converter,
    operations: *program.Program,
    block: *const Block,
    turn: Turn,
) Region {
    assert(turn.frames > 0);
    assert(turn.frames <= Context.frames_max);

    const layout = &converter.layout.context;
    const source = block.source orelse return narrowed(layout.projected_initial, turn.frames);
    const projected = narrowed(layout.projected, turn.frames);
    const normed = narrowed(layout.normed, turn.frames);
    const queried = block.update != null;
    const keyed = projected.slice(.{ .count = 2 * width, .first = width });
    const target = if (queried) projected else keyed;

    operations.append(links.norm_of(.{
        .epsilon = Context.norm_epsilon,
        .flow = .{ .input = turn.context, .output = normed },
        .norm = source.norm,
    }));

    operations.append(links.pointwise_of(.{
        .input = normed,
        .output = target,
        .parameters = source.projection,
    }));

    const key = projected.slice(.{ .count = Context.rotated_channels, .first = width });
    const query = projected.slice(.{ .count = Context.rotated_channels, .first = 0 });

    if (queried) operations.append(Context.rotary_of(query, converter.rotation));

    operations.append(Context.rotary_of(key, converter.rotation));

    return projected;
}

fn context_update(
    converter: *const Converter,
    operations: *program.Program,
    update: *const Update,
    updating: Updating,
) Region {
    assert(updating.context.channels == 3 * width);
    assert(updating.turn.index < blocks_count - 1);

    const layout = &converter.layout.context;
    const count = updating.turn.frames;
    const attended = narrowed(layout.attended, count);
    const middle = narrowed(layout.middle, count);
    const normed = narrowed(layout.normed, count);
    const hidden = narrowed(layout.hidden, count);
    const first = narrowed(layout.first, count);

    operations.append(converter.attention_of(.{
        .context = updating.context,
        .output = attended,
        .queries = updating.context.slice(.{ .count = width, .first = 0 }),
    }));

    operations.append(links.residual_of(.{
        .link = .{ .input = attended, .output = middle, .parameters = update.out },
        .residual = updating.turn.context,
    }));

    operations.append(links.norm_of(.{
        .epsilon = Context.norm_epsilon,
        .flow = .{ .input = middle, .output = normed },
        .norm = update.norm,
    }));

    operations.append(links.pointwise_of(.{
        .input = normed,
        .output = hidden,
        .parameters = update.feed.expand,
    }));

    operations.append(links.residual_of(.{
        .link = .{ .input = hidden, .output = first, .parameters = update.feed.contract },
        .residual = middle,
    }));

    return first;
}

fn gated_emit(converter: *const Converter, operations: *program.Program, gating: Gating) void {
    assert(gating.parameters.bias_count == width);
    assert(gating.gate >= converter.modulation);

    const layout = &converter.layout;

    operations.append(links.pointwise_of(.{
        .input = gating.input,
        .output = layout.update,
        .parameters = gating.parameters,
    }));

    operations.append(.{ .channel_affine = .{
        .activation = @backingInt(cpu.Activation.identity),
        .base = undefined,
        .channels = width,
        .input = layout.update,
        .output = layout.update,
        .scale = gating.gate,
        .shift = converter.zeros,
    } });

    const accumulating: links.Flow = .{ .input = layout.stream, .output = layout.stream };

    operations.append(links.add_of(accumulating, layout.update));
}

fn attention_of(converter: *const Converter, joint: Joint) program.Operation {
    assert(joint.context.channels == 3 * width);
    assert(joint.queries.channels == width);

    const projected = converter.layout.projected;

    return .{ .attention = .{
        .base = undefined,
        .cache_keys = joint.context.slice(.{ .count = width, .first = width }),
        .cache_present = 1,
        .cache_roll = 0,
        .cache_values = joint.context.slice(.{ .count = width, .first = 2 * width }),
        .causal = 0,
        .heads = heads,
        .keys = projected.slice(.{ .count = width, .first = width }),
        .output = joint.output,
        .queries = joint.queries,
        .scale = scale,
        .values = projected.slice(.{ .count = width, .first = 2 * width }),
    } };
}

pub fn modulation_values(
    modulation: *const [modulation_size]f32,
    values: *[modulation_size]f32,
) void {
    assert(modulation.len == values.len);
    assert(block_modulation == 6 * width);

    for (values, modulation, 0..) |*value, source, index| {
        value.* = if (scale_holds(@intCast(index))) 1 + source else source;
    }
}

fn scale_holds(index: u32) bool {
    assert(index < modulation_size);
    assert(blocks_count > 0);

    const output_first = blocks_count * block_modulation;

    if (index >= output_first) return index < output_first + width;

    const chunk = @divFloor(index % block_modulation, width);

    if (chunk == 1) return true;

    return chunk == 4;
}
