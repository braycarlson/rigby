const std = @import("std");

const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const cpu = @import("../cpu.zig");
const links = @import("links.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Tokenizer = @This();

codebook: Codebook,
first: Parameters,
layers: [layer_count]Layer,
layout: Layout,
positions: u32,
second: Parameters,

pub const Codebook = struct {
    bias: u32,
    scores: u32,
    table: u32,
};

const Layer = struct {
    attention_norm: Binder.Norm,
    contract: Parameters,
    expand: Parameters,
    fused: Parameters,
    mlp_norm: Binder.Norm,
    projection: Parameters,
};

pub const Layout = struct {
    attended: Region,
    first: Region,
    fused: Region,
    hidden: Region,
    input: Region,
    normed: Region,
    residual: Region,
    second: Region,
    semantic: Region,
    stream: Region,
};

pub const entries: u32 = 16_384;
pub const frames: u32 = 120;
pub const mels: u32 = 128;
pub const mel_frames: u32 = 240;
pub const pool: u32 = 4;
pub const tokens: u32 = @divExact(frames, pool);
pub const width: u32 = 1280;
pub const unfolded_size: u32 = 3 * width * frames;
const attention_scale: f32 = 0.125;
const heads: u32 = 20;
const hidden_width: u32 = 4 * width;
const layer_count: u32 = 16;
const norm_epsilon: f32 = 1e-5;
const positions_count: u32 = 1500;
const name_root = "semantic_encoder.encoder";

comptime {
    assert(width % heads == 0);
    assert(mel_frames == 2 * frames);
    assert(frames <= program.attention_keys_max);
}

pub fn bind(tokenizer: *Tokenizer, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(tokenizer.layers.len == layer_count);

    tokenizer.first = try binder.convolution(name_root ++ ".conv1", .{
        .activation = .gelu,
        .inputs = mels,
        .kernel = 3,
        .outputs = width,
        .outputs_padded = width,
    });

    tokenizer.second = try binder.convolution(name_root ++ ".conv2", .{
        .activation = .gelu,
        .inputs = width,
        .kernel = 3,
        .outputs = width,
        .outputs_padded = width,
    });

    tokenizer.positions = try positions_bind(binder);

    for (&tokenizer.layers, 0..) |*layer, index| layer.* = try layer_bind(binder, @intCast(index));

    tokenizer.codebook = try codebook_bind(binder);
}

fn positions_bind(binder: *Binder) Binder.Error!u32 {
    assert(binder.offset < std.math.maxInt(u32));
    assert(frames <= positions_count);

    const first = binder.reserve(width * frames);

    assert(first + width * frames == binder.offset);

    const target = binder.slot(.{ .count = width * frames, .first = first }) orelse return first;
    const rows = binder.scratch[0 .. positions_count * width];

    try binder.read(name_root ++ ".embed_positions.weight", &.{ positions_count, width }, rows);

    for (0..width) |channel| {
        for (0..frames) |frame| {
            target[channel * frames + frame] = rows[frame * width + channel];
        }
    }

    return first;
}

fn layer_bind(binder: *Binder, index: u32) Binder.Error!Layer {
    assert(index < layer_count);
    assert(binder.offset < std.math.maxInt(u32));

    var root_buffer: [Binder.name_bytes_max]u8 = undefined;
    var buffer: [Binder.name_bytes_max]u8 = undefined;
    const root = Binder.print(&root_buffer, name_root ++ ".layers.{d}", .{index});
    var layer: Layer = undefined;

    const square: Binder.Linear = .{
        .activation = .identity,
        .bias = .present,
        .inputs = width,
        .outputs = width,
        .outputs_padded = width,
    };

    const attention_norm = Binder.print(&buffer, "{s}.self_attn_layer_norm", .{root});

    layer.attention_norm = try binder.norm(attention_norm, width);
    layer.fused = try fused_bind(binder, root);

    const projection = Binder.print(&buffer, "{s}.self_attn.out_proj", .{root});

    layer.projection = try binder.linear(projection, square);

    const mlp_norm = Binder.print(&buffer, "{s}.final_layer_norm", .{root});

    layer.mlp_norm = try binder.norm(mlp_norm, width);

    const expand: Binder.Linear = .{
        .activation = .gelu,
        .bias = .present,
        .inputs = width,
        .outputs = hidden_width,
        .outputs_padded = hidden_width,
    };

    const contract: Binder.Linear = .{
        .activation = .identity,
        .bias = .present,
        .inputs = hidden_width,
        .outputs = width,
        .outputs_padded = width,
    };

    layer.expand = try binder.linear(Binder.print(&buffer, "{s}.fc1", .{root}), expand);
    layer.contract = try binder.linear(Binder.print(&buffer, "{s}.fc2", .{root}), contract);

    return layer;
}

fn fused_bind(binder: *Binder, root: []const u8) Binder.Error!Parameters {
    assert(root.len > 0);
    assert(binder.offset < std.math.maxInt(u32));

    const count = 3 * width * width;
    const weights = binder.reserve(count);
    const bias = binder.reserve(3 * width);

    const parameters: Parameters = .{
        .activation = @backingInt(cpu.Activation.identity),
        .bias = bias,
        .bias_count = 3 * width,
        .weights = weights,
        .weights_count = count,
    };

    const target = binder.slot(.{ .count = count, .first = weights }) orelse return parameters;
    const biases = binder.slot(.{ .count = 3 * width, .first = bias }).?;
    const names = [3][]const u8{ "q_proj", "k_proj", "v_proj" };
    var buffer: [Binder.name_bytes_max]u8 = undefined;

    @memset(biases, 0);

    for (names, 0..) |projection, index| {
        const rows = target[index * width * width ..][0 .. width * width];
        const name = Binder.print(&buffer, "{s}.self_attn.{s}.weight", .{ root, projection });

        try binder.read(name, &.{ width, width }, rows);
    }

    for ([2]u32{ 0, 2 }) |index| {
        const projection = names[index];
        const name = Binder.print(&buffer, "{s}.self_attn.{s}.bias", .{ root, projection });

        try binder.read(name, &.{width}, biases[index * width ..][0..width]);
    }

    return parameters;
}

fn codebook_bind(binder: *Binder) Binder.Error!Codebook {
    assert(binder.offset < std.math.maxInt(u32));
    assert(entries > 0);

    const scores = binder.reserve(width * entries);
    const bias = binder.reserve(entries);
    const table = binder.reserve(entries * width);
    const result: Codebook = .{ .bias = bias, .scores = scores, .table = table };
    const rows = binder.slot(.{ .count = entries * width, .first = table }) orelse return result;
    const columns = binder.slot(.{ .count = width * entries, .first = scores }).?;
    const halves = binder.slot(.{ .count = entries, .first = bias }).?;

    try binder.read(name_root ++ ".codebook.weight", &.{ entries, width }, rows);

    for (halves, 0..) |*half, entry| {
        const row = rows[entry * width ..][0..width];
        var squares: f64 = 0;

        for (row, 0..) |value, channel| {
            columns[channel * entries + entry] = value;
            squares += @as(f64, value) * value;
        }

        half.* = @floatCast(-squares / 2);
    }

    return result;
}

pub fn layout_take(tokenizer: *Tokenizer, carver: *Carver, input: Region) void {
    assert(input.channels == mels);
    assert(input.width == mel_frames);

    const stream: Carver.Sequence = .{ .channels = width, .width = frames };

    tokenizer.layout = .{
        .attended = carver.take(stream),
        .first = carver.take(.{ .channels = width, .width = mel_frames }),
        .fused = carver.take(.{ .channels = 3 * width, .width = frames }),
        .hidden = carver.take(.{ .channels = hidden_width, .width = frames }),
        .input = input,
        .normed = carver.take(stream),
        .residual = carver.take(stream),
        .second = carver.take(stream),
        .semantic = carver.take(.{ .channels = width, .width = tokens }),
        .stream = carver.take(stream),
    };
}

pub fn emit(tokenizer: *const Tokenizer, operations: *program.Program, scratch: Region) void {
    assert(scratch.size() >= unfolded_size);
    assert(tokenizer.layout.input.channels == mels);

    const layout = &tokenizer.layout;
    const near = Carver.view(scratch, .{ .channels = 3 * mels, .width = mel_frames });
    const strided = Carver.view(scratch, .{ .channels = 3 * width, .width = frames });

    operations.append(links.unfold_of(&.{
        .flow = .{ .input = layout.input, .output = near },
        .kernel = 3,
        .origin = -2,
    }));

    operations.append(links.pointwise_of(.{
        .input = near,
        .output = layout.first,
        .parameters = tokenizer.first,
    }));

    operations.append(links.unfold_of(&.{
        .flow = .{ .input = layout.first, .output = strided },
        .kernel = 3,
        .origin = -2,
        .stride = 2,
    }));

    operations.append(links.pointwise_of(.{
        .input = strided,
        .output = layout.second,
        .parameters = tokenizer.second,
    }));

    operations.append(.{ .plane_copy = .{
        .addend = tokenizer.positions,
        .addend_present = 1,
        .base = undefined,
        .count = frames,
        .input = layout.second,
        .input_first = 0,
        .input_present = 1,
        .output = layout.stream,
        .output_first = 0,
    } });

    for (&tokenizer.layers) |*layer| layer_emit(layout, operations, layer);

    operations.append(.{ .codebook = .{
        .base = undefined,
        .bias = tokenizer.codebook.bias,
        .bias_present = 1,
        .entries = entries,
        .input = layout.stream,
        .output = layout.semantic,
        .pool = pool,
        .scores = tokenizer.codebook.scores,
        .table = tokenizer.codebook.table,
    } });
}

fn layer_emit(layout: *const Layout, operations: *program.Program, layer: *const Layer) void {
    assert(layout.fused.channels == 3 * width);
    assert(layer.fused.weights_count == 3 * width * width);

    operations.append(links.norm_of(.{
        .epsilon = norm_epsilon,
        .flow = .{ .input = layout.stream, .output = layout.normed },
        .norm = layer.attention_norm,
    }));

    operations.append(links.pointwise_of(.{
        .input = layout.normed,
        .output = layout.fused,
        .parameters = layer.fused,
    }));

    operations.append(.{ .attention = .{
        .base = undefined,
        .cache_keys = layout.fused,
        .cache_present = 0,
        .cache_roll = 0,
        .cache_values = layout.fused,
        .causal = 0,
        .heads = heads,
        .keys = layout.fused.slice(.{ .count = width, .first = width }),
        .output = layout.attended,
        .queries = layout.fused.slice(.{ .count = width, .first = 0 }),
        .scale = attention_scale,
        .values = layout.fused.slice(.{ .count = width, .first = 2 * width }),
    } });

    operations.append(links.residual_of(.{
        .link = .{
            .input = layout.attended,
            .output = layout.residual,
            .parameters = layer.projection,
        },
        .residual = layout.stream,
    }));

    operations.append(links.norm_of(.{
        .epsilon = norm_epsilon,
        .flow = .{ .input = layout.residual, .output = layout.normed },
        .norm = layer.mlp_norm,
    }));

    operations.append(links.pointwise_of(.{
        .input = layout.normed,
        .output = layout.hidden,
        .parameters = layer.expand,
    }));

    operations.append(links.residual_of(.{
        .link = .{
            .input = layout.hidden,
            .output = layout.stream,
            .parameters = layer.contract,
        },
        .residual = layout.residual,
    }));
}
