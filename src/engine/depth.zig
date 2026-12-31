const std = @import("std");

const cpu = @import("cpu.zig");
const onnx = @import("onnx.zig");
const program = @import("program.zig");

const Allocator = std.mem.Allocator;
const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Depth = @This();

input: Region,
layers: Layers,
layout: Layout,
output: Region,

pub const Error = onnx.Error || error{
    ModelMismatch,
    ModelUnknown,
    OutOfMemory,
};

pub const Binding = struct {
    offset: u32,
    weights: []f32,
};

const Norm = struct {
    beta: u32,
    gamma: u32,
};

const Block = struct {
    contract: Parameters,
    expand: Parameters,
    norm_attention: Norm,
    norm_mlp: Norm,
    projection: Parameters,
    qkv: Parameters,
};

const Unit = struct {
    first: Parameters,
    second: Parameters,
};

const Fusion = struct {
    output: Parameters,
    units: [2]Unit,
};

const Layers = struct {
    blocks: [block_count]Block,
    class: u32,
    fusions: [readout_count]Fusion,
    head: [3]Parameters,
    norm: Norm,
    patch: Parameters,
    position: u32,
    projects: [readout_count]Parameters,
    resamples: [readout_count]Parameters,
    scratch: [readout_count]Parameters,
};

const Units = struct {
    first: Region,
    rectified: Region,
    second: Region,
};

const Level = struct {
    merged: Region,
    path: Region,
    refined: Region,
    resized: Region,
    skip: Region,
    units: Units,
};

const Layout = struct {
    attended: Region,
    fused: Region,
    grid: Region,
    head_first: Region,
    head_resized: Region,
    head_second: Region,
    hidden: Region,
    levels: [readout_count]Level,
    normalized: Region,
    normed: Region,
    patches: Region,
    projected: [readout_count]Region,
    reduced: Region,
    resampled: [readout_count]Region,
    residual: Region,
    scratch: [readout_count]Region,
    tokens: Region,
};

const Carver = struct {
    offset: u32,

    fn take(carver: *Carver, shape: Shape) Region {
        assert(shape.channels > 0);
        assert(shape.height * shape.width > 0);

        const region: Region = .{
            .channels = shape.channels,
            .height = shape.height,
            .offset = carver.offset,
            .width = shape.width,
        };

        carver.offset += region.size();

        assert(carver.offset > region.offset);

        return region;
    }

    fn square(carver: *Carver, square_shape: Square) Region {
        assert(square_shape.channels > 0);
        assert(square_shape.side > 0);

        const shape: Shape = .{
            .channels = square_shape.channels,
            .height = square_shape.side,
            .width = square_shape.side,
        };

        return carver.take(shape);
    }
};

const Shape = struct {
    channels: u32,
    height: u32,
    width: u32,
};

const Square = struct {
    channels: u32,
    side: u32,
};

const Residual = struct {
    input: Region,
    output: Region,
    units: Units,
};

const Link = struct {
    input: Region,
    output: Region,
    parameters: Parameters,
};

const Skip = struct {
    link: Link,
    residual: Region,
};

const Flow = struct {
    input: Region,
    output: Region,
};

const Binder = struct {
    graph: *const onnx.Graph,
    offset: u32,
    used: u32,
    weights: []f32,

    fn reserve(binder: *Binder, count: u32) u32 {
        assert(count > 0);
        assert(binder.used + count <= binder.weights.len);

        const result = binder.offset + binder.used;

        binder.used += count;

        assert(result >= binder.offset);

        return result;
    }

    fn local(binder: *Binder, slot: Slot) []f32 {
        assert(slot.offset >= binder.offset);
        assert(slot.offset - binder.offset + slot.count <= binder.used);

        return binder.weights[slot.offset - binder.offset ..][0..slot.count];
    }

    fn floats(binder: *Binder, name: []const u8, dims: []const i64) Error!u32 {
        assert(name.len > 0);
        assert(dims.len > 0);

        const tensor = try initializer(binder.graph, name);

        try dims_verify(tensor, dims);

        const count: u32 = @intCast(tensor.element_count().?);
        const offset = binder.reserve(count);

        try floats_read(tensor, binder.local(.{ .count = count, .offset = offset }));

        return offset;
    }

    fn norm_bind(binder: *Binder, prefix: []const u8) Error!Norm {
        assert(prefix.len > 0);
        assert(prefix.len < name_bytes_max);

        var buffer: [name_bytes_max]u8 = undefined;
        const weight = try name_print(&buffer, "{s}.weight", .{prefix});
        const gamma = try binder.floats(weight, &.{features});
        const bias = try name_print(&buffer, "{s}.bias", .{prefix});
        const beta = try binder.floats(bias, &.{features});

        return .{ .beta = beta, .gamma = gamma };
    }

    fn convolution_bind(binder: *Binder, convolution: *const Convolution) Error!Parameters {
        assert(convolution.inputs > 0);
        assert(convolution.outputs > 0);

        var buffer: [name_bytes_max]u8 = undefined;
        const kernel: i64 = convolution.kernel;
        const inputs: i64 = convolution.inputs;
        const outputs: i64 = convolution.outputs;

        const dims: [4]i64 = if (convolution.transposed)
            .{ inputs, outputs, kernel, kernel }
        else
            .{ outputs, inputs, kernel, kernel };

        const weight = try name_print(&buffer, "{s}.weight", .{convolution.name});

        const weights = try binder.floats(weight, &dims);
        const area = convolution.kernel * convolution.kernel;
        const count = convolution.inputs * convolution.outputs * area;
        var bias: u32 = 0;

        if (convolution.bias) {
            const name = try name_print(&buffer, "{s}.bias", .{convolution.name});

            bias = try binder.floats(name, &.{outputs});
        }

        return .{
            .activation = @backingInt(convolution.activation),
            .bias = bias,
            .bias_count = if (convolution.bias) convolution.outputs else 0,
            .weights = weights,
            .weights_count = count,
        };
    }

    fn linear_bind(binder: *Binder, linear: *const Linear) Error!Parameters {
        assert(linear.inputs > 0);
        assert(linear.outputs > 0);

        const graph = binder.graph;
        const bias_value = graph.value_lookup(linear.bias) orelse return error.ModelMismatch;
        const sum = consumer_of(graph, bias_value, .add) orelse return error.ModelMismatch;
        const product_value = if (sum.inputs[0] == bias_value) sum.inputs[1] else sum.inputs[0];
        const product = producer_of(graph, product_value) orelse return error.ModelMismatch;

        if (product.operation != .matrix_multiply) return error.ModelMismatch;
        if (product.input_count != 2) return error.ModelMismatch;

        const matrix_value = product.inputs[1];
        const tensor_index = graph.value_tensors[matrix_value] orelse return error.ModelMismatch;
        const matrix = &graph.tensors[tensor_index];

        try dims_verify(matrix, &.{ linear.inputs, linear.outputs });

        const count = linear.inputs * linear.outputs;
        const weights = binder.reserve(count);
        const bias = try binder.floats(linear.bias, &.{linear.outputs});

        const matrix_target = binder.local(.{ .count = count, .offset = weights });

        try matrix_read(matrix, matrix_target, linear.inputs);
        try binder.layer_scale(linear, .{ .bias = bias, .weights = weights });

        return .{
            .activation = @backingInt(linear.activation),
            .bias = bias,
            .bias_count = linear.outputs,
            .weights = weights,
            .weights_count = count,
        };
    }

    fn layer_scale(binder: *Binder, linear: *const Linear, offsets: Offsets) Error!void {
        assert(linear.outputs > 0);
        assert(offsets.weights != offsets.bias);

        const name = linear.scale orelse return;
        const tensor = try initializer(binder.graph, name);

        try dims_verify(tensor, &.{linear.outputs});

        var gamma: [features]f32 = undefined;

        try floats_read(tensor, gamma[0..linear.outputs]);

        const weights = binder.local(.{
            .count = linear.inputs * linear.outputs,
            .offset = offsets.weights,
        });

        const bias = binder.local(.{ .count = linear.outputs, .offset = offsets.bias });

        for (bias, gamma[0..linear.outputs], 0..) |*value, scale, row| {
            value.* *= scale;

            for (weights[row * linear.inputs ..][0..linear.inputs]) |*weight| weight.* *= scale;
        }
    }

    fn block_bind(binder: *Binder, index: u32) Error!Block {
        assert(index < block_count);
        assert(binder.used > 0);

        var names: BlockNames = undefined;

        try names.fill(index);

        const norm_attention = try binder.norm_bind(names.slice(.norm_attention));

        const qkv = try binder.linear_bind(&linear_of(&.{
            .bias = names.slice(.qkv),
            .inputs = features,
            .outputs = 3 * features,
        }));

        var projection = linear_of(&.{
            .bias = names.slice(.projection),
            .inputs = features,
            .outputs = features,
        });

        projection.scale = names.slice(.scale_attention);

        const projection_parameters = try binder.linear_bind(&projection);
        const norm_mlp = try binder.norm_bind(names.slice(.norm_mlp));

        var expand = linear_of(&.{
            .bias = names.slice(.expand),
            .inputs = features,
            .outputs = hidden_features,
        });

        expand.activation = .gelu;

        const expand_parameters = try binder.linear_bind(&expand);

        var contract = linear_of(&.{
            .bias = names.slice(.contract),
            .inputs = hidden_features,
            .outputs = features,
        });

        contract.scale = names.slice(.scale_mlp);

        return .{
            .contract = try binder.linear_bind(&contract),
            .expand = expand_parameters,
            .norm_attention = norm_attention,
            .norm_mlp = norm_mlp,
            .projection = projection_parameters,
            .qkv = qkv,
        };
    }

    fn embedding_bind(binder: *Binder, layers: *Layers) Error!void {
        assert(binder.used == 0);
        assert(binder.weights.len == weights_count);

        layers.patch = try binder.convolution_bind(&.{
            .activation = .identity,
            .bias = true,
            .inputs = 3,
            .kernel = patch_side,
            .name = "pretrained.patch_embed.proj",
            .outputs = features,
            .transposed = false,
        });

        layers.position = binder.reserve(features * grid_tokens);
        layers.class = binder.reserve(features);

        const position = binder.local(.{
            .count = features * grid_tokens,
            .offset = layers.position,
        });

        try position_bind(binder.graph, position);

        const class = binder.local(.{ .count = features, .offset = layers.class });

        try class_bind(binder.graph, class);
    }

    fn head_bind(binder: *Binder, layers: *Layers) Error!void {
        assert(binder.used > 0);
        assert(readout_channels.len == readout_count);

        for (readout_channels, 0..) |channels, index_readout| {
            const index: u32 = @intCast(index_readout);

            try binder.readout_bind(layers, .{ .channels = channels, .index = index });
        }

        for (&layers.fusions, 0..) |*fusion, index| {
            fusion.* = try binder.fusion_bind(@intCast(index));
        }

        const first = convolution_of(&.{
            .inputs = features_scratch,
            .kernel = 3,
            .name = head_names[0],
            .outputs = features_head,
        });

        var second = convolution_of(&.{
            .inputs = features_head,
            .kernel = 3,
            .name = head_names[1],
            .outputs = features_head,
        });

        var third = convolution_of(&.{
            .inputs = features_head,
            .kernel = 1,
            .name = head_names[2],
            .outputs = 1,
        });

        second.activation = .relu;
        third.activation = .relu;

        layers.head[0] = try binder.convolution_bind(&first);
        layers.head[1] = try binder.convolution_bind(&second);
        layers.head[2] = try binder.convolution_bind(&third);
    }

    fn readout_bind(binder: *Binder, layers: *Layers, readout: Readout) Error!void {
        assert(readout.index < readout_count);
        assert(readout.channels > 0);

        const index = readout.index;
        const channels = readout.channels;
        var buffer: [name_bytes_max]u8 = undefined;
        const projects = try name_print(&buffer, "depth_head.projects.{d}", .{index});

        layers.projects[index] = try binder.convolution_bind(
            &convolution_of(&.{
                .inputs = features,
                .kernel = 1,
                .name = projects,
                .outputs = channels,
            }),
        );

        const resample = try name_print(&buffer, "depth_head.resize_layers.{d}", .{index});

        layers.resamples[index] = switch (index) {
            0 => try binder.convolution_bind(&transposed_of(&.{
                .inputs = channels,
                .kernel = 4,
                .name = resample,
                .outputs = channels,
            })),
            1 => try binder.convolution_bind(&transposed_of(&.{
                .inputs = channels,
                .kernel = 2,
                .name = resample,
                .outputs = channels,
            })),
            2 => layers.projects[index],
            3 => try binder.convolution_bind(&convolution_of(&.{
                .inputs = channels,
                .kernel = 3,
                .name = resample,
                .outputs = channels,
            })),
            else => unreachable,
        };

        const scratch = try name_print(&buffer, "depth_head.scratch.layer{d}_rn", .{index + 1});

        var specification = convolution_of(&.{
            .inputs = channels,
            .kernel = 3,
            .name = scratch,
            .outputs = features_scratch,
        });

        specification.bias = false;
        layers.scratch[index] = try binder.convolution_bind(&specification);
    }

    fn fusion_bind(binder: *Binder, index: u32) Error!Fusion {
        assert(index < readout_count);
        assert(binder.used > 0);

        var fusion: Fusion = undefined;
        var buffer: [name_bytes_max]u8 = undefined;
        const level = index + 1;
        const deepest = level == readout_count;

        fusion.units[0] = if (deepest) unit_unused else try binder.unit_bind(.{
            .level = level,
            .unit = 1,
        });

        fusion.units[1] = try binder.unit_bind(.{ .level = level, .unit = 2 });

        const prefix = "depth_head.scratch.refinenet{d}.out_conv";
        const output = try name_print(&buffer, prefix, .{level});

        const specification = convolution_of(&.{
            .inputs = features_scratch,
            .kernel = 1,
            .name = output,
            .outputs = features_scratch,
        });

        fusion.output = try binder.convolution_bind(&specification);

        return fusion;
    }

    fn unit_bind(binder: *Binder, place: UnitPlace) Error!Unit {
        assert(place.level >= 1);
        assert(place.level <= readout_count);
        assert(place.unit == 1 or place.unit == 2);

        const level = place.level;
        const unit = place.unit;
        var buffer: [name_bytes_max]u8 = undefined;
        const prefix = "depth_head.scratch.refinenet{d}.resConfUnit{d}.conv{d}";
        const name_one = try name_print(&buffer, prefix, .{ level, unit, 1 });
        var convolution_one = scratch_of(name_one);

        convolution_one.activation = .relu;

        const parameters_one = try binder.convolution_bind(&convolution_one);
        const name_two = try name_print(&buffer, prefix, .{ level, unit, 2 });
        const parameters_two = try binder.convolution_bind(&scratch_of(name_two));

        return .{ .first = parameters_one, .second = parameters_two };
    }
};

const Slot = struct {
    count: u32,
    offset: u32,
};

const UnitPlace = struct {
    level: u32,
    unit: u32,
};

const Readout = struct {
    channels: u32,
    index: u32,
};

const BlockName = enum {
    contract,
    expand,
    norm_attention,
    norm_mlp,
    projection,
    qkv,
    scale_attention,
    scale_mlp,

    fn suffix(name: BlockName) []const u8 {
        const result = switch (name) {
            .contract => "mlp.fc2.bias",
            .expand => "mlp.fc1.bias",
            .norm_attention => "norm1",
            .norm_mlp => "norm2",
            .projection => "attn.proj.bias",
            .qkv => "attn.qkv.bias",
            .scale_attention => "ls1.gamma",
            .scale_mlp => "ls2.gamma",
        };

        assert(result.len > 0);
        assert(result.len < name_bytes_max);

        return result;
    }
};

const BlockNames = struct {
    buffers: [count][name_bytes_max]u8,
    lengths: [count]u32,

    const count = @typeInfo(BlockName).@"enum".field_names.len;

    fn fill(names: *BlockNames, index: u32) Error!void {
        assert(index < block_count);
        assert(count > 0);

        for (std.enums.values(BlockName)) |name| {
            const slot = @backingInt(name);
            const format = "pretrained.blocks.{d}.{s}";
            const text = try name_print(&names.buffers[slot], format, .{ index, name.suffix() });

            names.lengths[slot] = @intCast(text.len);
        }
    }

    fn slice(names: *const BlockNames, name: BlockName) []const u8 {
        const slot = @backingInt(name);

        assert(names.lengths[slot] > 0);
        assert(names.lengths[slot] <= name_bytes_max);

        return names.buffers[slot][0..names.lengths[slot]];
    }
};

const Projection = struct {
    bias: []const u8,
    inputs: u32,
    outputs: u32,
};

const Convolution = struct {
    activation: cpu.Activation,
    bias: bool,
    inputs: u32,
    kernel: u32,
    name: []const u8,
    outputs: u32,
    transposed: bool,
};

const Linear = struct {
    activation: cpu.Activation,
    bias: []const u8,
    inputs: u32,
    outputs: u32,
    scale: ?[]const u8,
};

const Offsets = struct {
    bias: u32,
    weights: u32,
};

const Layer = struct {
    inputs: u32,
    kernel: u32,
    name: []const u8,
    outputs: u32,
};

const Taps = struct {
    indices: [4]u32,
    weights: [4]f64,
};

const patch_window: program.Window = .{
    .dilation = 1,
    .groups = 1,
    .kernel = patch_side,
    .padding = 0,
    .stride = patch_side,
};

pub const extent: u32 = 266;
pub const model_digest = "afb6a5c28f3b6bf1618c6e43f02073ef9dfdc70e937502d51603e57b0a1df10c";
pub const weights_count: u32 = weights_total();
const attention_scale: f32 = 0.125;
const block_count: u32 = 12;
const features: u32 = 384;
const features_head: u32 = 32;
const features_scratch: u32 = 64;
const grid_side: u32 = @divExact(extent, patch_side);
const grid_tokens: u32 = grid_side * grid_side;
const heads: u32 = 6;
const hidden_features: u32 = 4 * features;
const norm_epsilon: f32 = 1e-6;
const patch_side: u32 = 14;
const position_side: u32 = 37;
const readout_blocks = [readout_count]u32{ 2, 5, 8, 11 };
const readout_channels = [readout_count]u32{ 48, 96, 192, 384 };
const readout_count: u32 = 4;
const tokens_count: u32 = grid_tokens + 1;
const cubic_coefficient: f64 = -0.75;

const unit_unused: Unit = .{
    .first = parameters_none,
    .second = parameters_none,
};

const parameters_none: Parameters = .{
    .activation = 0,
    .bias = 0,
    .bias_count = 0,
    .weights = 0,
    .weights_count = 0,
};

const head_names = [3][]const u8{
    "depth_head.scratch.output_conv1",
    "depth_head.scratch.output_conv2.0",
    "depth_head.scratch.output_conv2.2",
};

const name_bytes_max: u32 = 96;

comptime {
    assert(grid_side == 19);
    assert(features % heads == 0);
    assert(tokens_count <= program.attention_keys_max);
    assert(readout_blocks[readout_count - 1] == block_count - 1);
    assert(hidden_features <= program.channels_max);
}

pub fn init(
    depth: *Depth,
    allocator: Allocator,
    model: []const u8,
    binding: *const Binding,
) Error!void {
    assert(model.len > 0);
    assert(binding.weights.len == weights_count);

    try digest_verify(model);

    const graph = try allocator.create(onnx.Graph);
    defer allocator.destroy(graph);

    try graph.parse(model);
    try constants_verify(graph);

    var binder: Binder = .{
        .graph = graph,
        .offset = binding.offset,
        .used = 0,
        .weights = binding.weights,
    };

    try binder.embedding_bind(&depth.layers);

    for (&depth.layers.blocks, 0..) |*block, index| {
        block.* = try binder.block_bind(@intCast(index));
    }

    depth.layers.norm = try binder.norm_bind("pretrained.norm");

    try binder.head_bind(&depth.layers);

    if (binder.used != weights_count) return error.ModelMismatch;

    depth.input = undefined;
    depth.layout = undefined;
    depth.output = undefined;
}

pub fn layout_take(depth: *Depth, offset: u32) u32 {
    assert(depth.layers.patch.weights_count > 0);
    assert(offset < @divFloor(std.math.maxInt(u32), 2));

    var carver: Carver = .{ .offset = offset };
    const tokens = tokens_of(features);

    depth.input = carver.square(.{ .channels = 3, .side = extent });
    depth.layout.normalized = carver.square(.{ .channels = 3, .side = extent });
    depth.layout.patches = carver.square(.{ .channels = features, .side = grid_side });
    depth.layout.tokens = carver.take(tokens);
    depth.layout.residual = carver.take(tokens);
    depth.layout.normed = carver.take(tokens);
    depth.layout.attended = carver.take(tokens);
    depth.layout.fused = carver.take(tokens_of(3 * features));
    depth.layout.hidden = carver.take(tokens_of(hidden_features));
    depth.layout.grid = carver.square(.{ .channels = features, .side = grid_side });
    depth.layout.reduced = carver.square(.{ .channels = features, .side = grid_side });

    layout_readouts(&depth.layout, &carver);

    for (&depth.layout.levels, 0..) |*level, index| {
        level.* = level_take(&carver, @intCast(index));
    }

    depth.layout.head_first = carver.square(.{
        .channels = features_head,
        .side = side_of_level(0) * 2,
    });

    depth.layout.head_resized = carver.square(.{ .channels = features_head, .side = extent });
    depth.layout.head_second = carver.square(.{ .channels = features_head, .side = extent });
    depth.output = carver.square(.{ .channels = 1, .side = extent });

    return carver.offset;
}

fn layout_readouts(layout: *Layout, carver: *Carver) void {
    assert(carver.offset > 0);
    assert(readout_channels.len == readout_count);

    for (readout_channels, 0..) |channels, index| {
        const side = side_of_level(@intCast(index));

        layout.projected[index] = carver.square(.{ .channels = channels, .side = grid_side });
        const reused = index == 2;

        const own = carver.square(.{ .channels = channels, .side = side });

        layout.resampled[index] = if (reused) layout.projected[index] else own;
        layout.scratch[index] = carver.square(.{ .channels = features_scratch, .side = side });
    }
}

fn level_take(carver: *Carver, index: u32) Level {
    assert(index < readout_count);
    assert(carver.offset > 0);

    const side = side_of_level(index);
    const target = if (index == 0) 2 * side else side_of_level(index - 1);

    return .{
        .merged = carver.square(.{ .channels = features_scratch, .side = side }),
        .path = carver.square(.{ .channels = features_scratch, .side = target }),
        .refined = carver.square(.{ .channels = features_scratch, .side = side }),
        .resized = carver.square(.{ .channels = features_scratch, .side = target }),
        .skip = carver.square(.{ .channels = features_scratch, .side = side }),
        .units = .{
            .first = carver.square(.{ .channels = features_scratch, .side = side }),
            .rectified = carver.square(.{ .channels = features_scratch, .side = side }),
            .second = carver.square(.{ .channels = features_scratch, .side = side }),
        },
    };
}

fn side_of_level(index: u32) u32 {
    assert(index < readout_count);
    assert(grid_side > 2);

    const result: u32 = switch (index) {
        0 => 4 * grid_side,
        1 => 2 * grid_side,
        2 => grid_side,
        3 => @divFloor(grid_side - 1, 2) + 1,
        else => unreachable,
    };

    assert(result > 0);

    return result;
}

fn tokens_of(channels: u32) Shape {
    assert(channels > 0);
    assert(channels <= program.channels_max);

    return .{ .channels = channels, .height = 1, .width = tokens_count };
}

pub fn emit(depth: *const Depth, operations: *program.Program) void {
    assert(depth.input.channels == 3);
    assert(depth.output.channels == 1);

    const layout = &depth.layout;

    operations.append(.{ .normalize = .{
        .base = undefined,
        .input = depth.input,
        .output = layout.normalized,
    } });

    operations.append(.{ .convolution = .{
        .base = undefined,
        .input = layout.normalized,
        .output = layout.patches,
        .parameters = depth.layers.patch,
        .window = patch_window,
    } });

    tokens_emit(depth, operations);

    var readout: u32 = 0;

    for (0..block_count) |index| {
        block_emit(depth, operations, @intCast(index));

        if (index == readout_blocks[readout]) {
            readout_emit(depth, operations, readout);
            readout += 1;
        }
    }

    assert(readout == readout_count);

    fusions_emit(depth, operations);
    head_emit(depth, operations);
}

fn tokens_emit(depth: *const Depth, operations: *program.Program) void {
    assert(depth.layout.tokens.plane_size() == tokens_count);
    assert(depth.layout.patches.plane_size() == grid_tokens);

    const layout = &depth.layout;

    operations.append(.{ .plane_copy = .{
        .addend = depth.layers.position,
        .addend_present = 1,
        .base = undefined,
        .count = grid_tokens,
        .input = layout.patches,
        .input_first = 0,
        .input_present = 1,
        .output = layout.tokens,
        .output_first = 0,
    } });

    operations.append(.{ .plane_copy = .{
        .addend = depth.layers.class,
        .addend_present = 1,
        .base = undefined,
        .count = 1,
        .input = layout.tokens,
        .input_first = 0,
        .input_present = 0,
        .output = layout.tokens,
        .output_first = grid_tokens,
    } });
}

fn block_emit(depth: *const Depth, operations: *program.Program, index: u32) void {
    assert(index < block_count);
    assert(depth.layout.fused.channels == 3 * features);

    const layout = &depth.layout;
    const block = &depth.layers.blocks[index];

    operations.append(norm_of(block.norm_attention, .{
        .input = layout.tokens,
        .output = layout.normed,
    }));

    operations.append(pointwise_of(.{
        .input = layout.normed,
        .output = layout.fused,
        .parameters = block.qkv,
    }));

    operations.append(.{ .attention = .{
        .base = undefined,
        .cache_keys = layout.fused,
        .cache_present = 0,
        .cache_roll = 0,
        .cache_values = layout.fused,
        .causal = 0,
        .heads = heads,
        .keys = layout.fused.slice(.{ .count = features, .first = features }),
        .output = layout.attended,
        .queries = layout.fused.slice(.{ .count = features, .first = 0 }),
        .scale = attention_scale,
        .values = layout.fused.slice(.{ .count = features, .first = 2 * features }),
    } });

    operations.append(residual_of(.{
        .link = .{
            .input = layout.attended,
            .output = layout.residual,
            .parameters = block.projection,
        },
        .residual = layout.tokens,
    }));

    operations.append(norm_of(block.norm_mlp, .{
        .input = layout.residual,
        .output = layout.normed,
    }));

    operations.append(pointwise_of(.{
        .input = layout.normed,
        .output = layout.hidden,
        .parameters = block.expand,
    }));

    operations.append(residual_of(.{
        .link = .{
            .input = layout.hidden,
            .output = layout.tokens,
            .parameters = block.contract,
        },
        .residual = layout.residual,
    }));
}

fn readout_emit(depth: *const Depth, operations: *program.Program, readout: u32) void {
    assert(readout < readout_count);
    assert(depth.layout.grid.plane_size() == grid_tokens);

    const layout = &depth.layout;

    operations.append(norm_of(depth.layers.norm, .{
        .input = layout.tokens,
        .output = layout.normed,
    }));

    operations.append(.{ .plane_copy = .{
        .addend = 0,
        .addend_present = 0,
        .base = undefined,
        .count = grid_tokens,
        .input = layout.normed,
        .input_first = 0,
        .input_present = 1,
        .output = layout.grid,
        .output_first = 0,
    } });

    const projected = layout.projected[readout];
    const resampled = layout.resampled[readout];
    const parameters = depth.layers.resamples[readout];

    operations.append(pointwise_of(.{
        .input = layout.grid,
        .output = projected,
        .parameters = depth.layers.projects[readout],
    }));

    const resample: ?program.Operation = switch (readout) {
        0, 1 => .{ .convolution_transposed = .{
            .input = projected,
            .kernel = transposed_kernel(readout),
            .output = resampled,
            .parameters = parameters,
        } },
        2 => null,
        3 => dense_of(.{ .input = projected, .output = layout.reduced, .parameters = parameters }),
        else => unreachable,
    };

    if (resample) |operation| operations.append(operation);

    if (readout == 3) {
        operations.append(.{ .resize = .{
            .area = 0,
            .base = undefined,
            .mode = @backingInt(program.ResizeMode.corners),
            .input = layout.reduced,
            .output = resampled,
            .resized_height = resampled.height,
            .resized_width = resampled.width,
            .scale = 1,
        } });
    }

    operations.append(dense_of(.{
        .input = resampled,
        .output = layout.scratch[readout],
        .parameters = depth.layers.scratch[readout],
    }));
}

fn transposed_kernel(readout: u32) program.Kernel {
    assert(readout < 2);
    assert(side_of_level(readout) % grid_side == 0);

    const side = @divExact(side_of_level(readout), grid_side);

    return .{ .groups = 1, .height = side, .padding = 0, .stride = side, .width = side };
}

fn fusions_emit(depth: *const Depth, operations: *program.Program) void {
    assert(depth.layers.fusions.len == readout_count);
    assert(depth.layout.levels.len == readout_count);

    var level: u32 = readout_count;

    while (level > 0) : (level -= 1) {
        fusion_emit(depth, operations, level - 1);
    }
}

fn fusion_emit(depth: *const Depth, operations: *program.Program, index: u32) void {
    assert(index < readout_count);
    assert(depth.layout.scratch[index].channels == features_scratch);

    const level = &depth.layout.levels[index];
    const fusion = &depth.layers.fusions[index];
    var refined_input = depth.layout.scratch[index];

    if (index + 1 < readout_count) {
        const below = depth.layout.levels[index + 1].path;

        unit_emit(operations, fusion.units[0], .{
            .input = refined_input,
            .output = level.skip,
            .units = level.units,
        });

        operations.append(.{ .add = .{
            .base = undefined,
            .left = below,
            .output = level.merged,
            .right = level.skip,
        } });

        refined_input = level.merged;
    }

    unit_emit(operations, fusion.units[1], .{
        .input = refined_input,
        .output = level.refined,
        .units = level.units,
    });

    operations.append(.{ .resize = .{
        .area = 0,
        .base = undefined,
        .mode = @backingInt(program.ResizeMode.corners),
        .input = level.refined,
        .output = level.resized,
        .resized_height = level.resized.height,
        .resized_width = level.resized.width,
        .scale = 1,
    } });

    operations.append(pointwise_of(.{
        .input = level.resized,
        .output = level.path,
        .parameters = fusion.output,
    }));
}

fn unit_emit(operations: *program.Program, unit: Unit, residual: Residual) void {
    assert(residual.input.same_plane(residual.output.plane()));
    assert(residual.units.first.same_plane(residual.input.plane()));
    assert(unit.first.weights_count == unit.second.weights_count);

    const units = residual.units;

    operations.append(.{ .activate = .{
        .activation = @backingInt(cpu.Activation.relu),
        .base = undefined,
        .input = residual.input,
        .output = units.rectified,
    } });

    operations.append(dense_of(.{
        .input = units.rectified,
        .output = units.first,
        .parameters = unit.first,
    }));

    operations.append(dense_of(.{
        .input = units.first,
        .output = units.second,
        .parameters = unit.second,
    }));

    operations.append(.{ .add = .{
        .base = undefined,
        .left = units.second,
        .output = residual.output,
        .right = residual.input,
    } });
}

fn head_emit(depth: *const Depth, operations: *program.Program) void {
    assert(depth.layout.head_resized.width == extent);
    assert(depth.output.width == extent);

    const layout = &depth.layout;
    const head = &depth.layers.head;

    operations.append(dense_of(.{
        .input = layout.levels[0].path,
        .output = layout.head_first,
        .parameters = head[0],
    }));

    operations.append(.{ .resize = .{
        .area = 0,
        .base = undefined,
        .mode = @backingInt(program.ResizeMode.corners),
        .input = layout.head_first,
        .output = layout.head_resized,
        .resized_height = extent,
        .resized_width = extent,
        .scale = 1,
    } });

    operations.append(dense_of(.{
        .input = layout.head_resized,
        .output = layout.head_second,
        .parameters = head[1],
    }));

    operations.append(.{ .convolution = .{
        .base = undefined,
        .input = layout.head_second,
        .output = depth.output,
        .parameters = head[2],
        .window = .{ .dilation = 1, .groups = 1, .kernel = 1, .padding = 0, .stride = 1 },
    } });
}

fn pointwise_of(link: Link) program.Operation {
    assert(link.input.same_plane(link.output.plane()));
    assert(link.parameters.weights_count == link.input.channels * link.output.channels);

    return .{ .pointwise = .{
        .base = undefined,
        .input_count = 1,
        .inputs = @splat(link.input),
        .output = link.output,
        .parameters = link.parameters,
        .residual = link.output,
        .residual_present = 0,
    } };
}

fn residual_of(skip: Skip) program.Operation {
    assert(skip.residual.size() == skip.link.output.size());
    assert(skip.residual.disjoint(skip.link.output.range()));

    var operation = pointwise_of(skip.link);

    operation.pointwise.residual = skip.residual;
    operation.pointwise.residual_present = 1;

    return operation;
}

fn dense_of(link: Link) program.Operation {
    assert(link.input.same_plane(link.output.plane()));
    assert(link.parameters.weights_count == 9 * link.input.channels * link.output.channels);

    var segments: [program.dense_segments_max]program.Segment = undefined;

    segments[0] = .{ .region = link.input, .upsampled = 0 };

    return .{ .dense = .{
        .base = undefined,
        .output = link.output,
        .parameters = link.parameters,
        .segment_count = 1,
        .segments = segments,
    } };
}

fn norm_of(norm: Norm, flow: Flow) program.Operation {
    assert(flow.input.size() == flow.output.size());
    assert(flow.input.disjoint(flow.output.range()));
    assert(norm.beta != norm.gamma);

    return .{ .layer_norm = .{
        .axis = @backingInt(program.NormAxis.channels),
        .beta = norm.beta,
        .beta_present = 1,
        .epsilon = norm_epsilon,
        .gamma = norm.gamma,
        .input = flow.input,
        .output = flow.output,
    } };
}

fn linear_of(projection: *const Projection) Linear {
    assert(projection.bias.len > 0);
    assert(projection.inputs > 0);
    assert(projection.outputs > 0);

    return .{
        .activation = .identity,
        .bias = projection.bias,
        .inputs = projection.inputs,
        .outputs = projection.outputs,
        .scale = null,
    };
}

fn name_print(buffer: []u8, comptime format: []const u8, arguments: anytype) Error![]const u8 {
    comptime assert(@typeInfo(@TypeOf(arguments)) == .@"struct");

    assert(buffer.len > 0);
    assert(format.len > 0);

    return std.mem.print(buffer, format, arguments) catch error.ModelMismatch;
}

fn convolution_of(layer: *const Layer) Convolution {
    assert(layer.name.len > 0);
    assert(layer.kernel > 0);
    assert(layer.inputs > 0);
    assert(layer.outputs > 0);

    return .{
        .activation = .identity,
        .bias = true,
        .inputs = layer.inputs,
        .kernel = layer.kernel,
        .name = layer.name,
        .outputs = layer.outputs,
        .transposed = false,
    };
}

fn scratch_of(name: []const u8) Convolution {
    assert(name.len > 0);
    assert(features_scratch > 0);

    return convolution_of(&.{
        .inputs = features_scratch,
        .kernel = 3,
        .name = name,
        .outputs = features_scratch,
    });
}

fn transposed_of(layer: *const Layer) Convolution {
    assert(layer.kernel > 1);
    assert(layer.inputs == layer.outputs);

    var result = convolution_of(layer);

    result.transposed = true;

    return result;
}

fn digest_verify(model: []const u8) Error!void {
    assert(model.len > 0);
    assert(model_digest.len == 64);

    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    const hash_options: std.crypto.hash.sha2.Sha256.Options = .{};

    std.crypto.hash.sha2.Sha256.hash(model, &digest, hash_options);

    const hex = std.fmt.bytesToHex(digest, .lower);

    if (!std.mem.eql(u8, &hex, model_digest)) return error.ModelUnknown;
}

fn constants_verify(graph: *const onnx.Graph) Error!void {
    assert(graph.node_count > 0);
    assert(graph.tensor_count > 0);

    var epsilon: [1]f32 = undefined;
    var scale: [1]f32 = undefined;

    try floats_read(try initializer(graph, "/blocks.0/norm1/Constant_1_output_0"), &epsilon);
    try floats_read(try initializer(graph, "/blocks.0/attn/Constant_6_output_0"), &scale);

    if (epsilon[0] != norm_epsilon) return error.ModelMismatch;
    if (scale[0] != attention_scale) return error.ModelMismatch;
    if (graph.value_lookup("pretrained.blocks.12.norm1.weight") != null) return error.ModelMismatch;
}

fn initializer(graph: *const onnx.Graph, name: []const u8) Error!*const onnx.Tensor {
    assert(name.len > 0);
    assert(graph.value_count > 0);

    const value = graph.value_lookup(name) orelse return error.ModelMismatch;
    const index = graph.value_tensors[value] orelse return error.ModelMismatch;

    return &graph.tensors[index];
}

fn dims_verify(tensor: *const onnx.Tensor, dims: []const i64) Error!void {
    assert(dims.len > 0);
    assert(dims.len <= onnx.rank_max);

    if (!std.mem.eql(i64, tensor.dims[0..tensor.rank], dims)) return error.ModelMismatch;
}

fn floats_read(tensor: *const onnx.Tensor, target: []f32) Error!void {
    assert(target.len > 0);
    assert(tensor.rank <= onnx.rank_max);

    if (tensor.data_type != .float) return error.ModelMismatch;
    if (tensor.encoding != .raw) return error.ModelMismatch;
    if (tensor.bytes.len != target.len * @sizeOf(f32)) return error.ModelMismatch;

    for (target, 0..) |*element, position| {
        const bits = std.mem.readInt(u32, tensor.bytes[position * 4 ..][0..4], .little);

        element.* = @bitCast(bits);

        if (!std.math.isFinite(element.*)) return error.ModelMismatch;
    }
}

fn matrix_read(tensor: *const onnx.Tensor, target: []f32, inputs: u32) Error!void {
    assert(target.len % inputs == 0);
    assert(inputs > 0);

    if (tensor.data_type != .float) return error.ModelMismatch;
    if (tensor.encoding != .raw) return error.ModelMismatch;
    if (tensor.bytes.len != target.len * @sizeOf(f32)) return error.ModelMismatch;

    const outputs = @divExact(target.len, inputs);

    for (0..inputs) |row| {
        for (0..outputs) |column| {
            const position = row * outputs + column;
            const bits = std.mem.readInt(u32, tensor.bytes[position * 4 ..][0..4], .little);
            const value: f32 = @bitCast(bits);

            if (!std.math.isFinite(value)) return error.ModelMismatch;

            target[column * inputs + row] = value;
        }
    }
}

fn consumer_of(
    graph: *const onnx.Graph,
    value: onnx.Value,
    operation: onnx.Operation,
) ?*const onnx.Node {
    assert(value < graph.value_count);
    assert(graph.node_count > 0);

    for (graph.nodes[0..graph.node_count]) |*node| {
        if (node.operation != operation) continue;

        for (node.inputs[0..node.input_count]) |input| {
            if (input == value) return node;
        }
    }

    return null;
}

fn producer_of(graph: *const onnx.Graph, value: onnx.Value) ?*const onnx.Node {
    assert(value < graph.value_count);
    assert(graph.node_count > 0);

    for (graph.nodes[0..graph.node_count]) |*node| {
        for (node.outputs[0..node.output_count]) |output| {
            if (output == value) return node;
        }
    }

    return null;
}

fn position_bind(graph: *const onnx.Graph, target: []f32) Error!void {
    assert(target.len == features * grid_tokens);
    assert(graph.node_count > 0);

    var node: ?*const onnx.Node = null;

    for (graph.nodes[0..graph.node_count]) |*candidate| {
        if (candidate.operation != .resize) continue;

        const mode = graph.attribute(candidate, "mode") orelse continue;

        if (std.mem.eql(u8, mode.string, "cubic")) {
            node = candidate;

            break;
        }
    }

    const resize = node orelse return error.ModelMismatch;
    const coefficient = graph.attribute(resize, "cubic_coeff_a") orelse return error.ModelMismatch;
    const transform_name = "coordinate_transformation_mode";
    const transform = graph.attribute(resize, transform_name) orelse return error.ModelMismatch;

    if (coefficient.float != cubic_coefficient) return error.ModelMismatch;
    if (!std.mem.eql(u8, transform.string, "half_pixel")) return error.ModelMismatch;

    const index = graph.value_tensors[resize.inputs[0]] orelse return error.ModelMismatch;
    const grid = &graph.tensors[index];

    try dims_verify(grid, &.{ 1, features, position_side, position_side });

    var source: [position_side * position_side]f32 = undefined;

    for (0..features) |channel| {
        try plane_read(grid, @intCast(channel), &source);
        bicubic(&source, target[channel * grid_tokens ..][0..grid_tokens]);
    }
}

fn plane_read(tensor: *const onnx.Tensor, channel: u32, target: []f32) Error!void {
    assert(target.len == position_side * position_side);
    assert(channel < features);

    if (tensor.data_type != .float) return error.ModelMismatch;
    if (tensor.encoding != .raw) return error.ModelMismatch;

    const first = channel * target.len * @sizeOf(f32);

    if (tensor.bytes.len < first + target.len * @sizeOf(f32)) return error.ModelMismatch;

    for (target, 0..) |*element, position| {
        const bits = std.mem.readInt(u32, tensor.bytes[first + position * 4 ..][0..4], .little);

        element.* = @bitCast(bits);

        if (!std.math.isFinite(element.*)) return error.ModelMismatch;
    }
}

pub fn bicubic(source: *const [position_side * position_side]f32, target: []f32) void {
    assert(target.len == grid_tokens);
    assert(source.len == position_side * position_side);

    var taps: [grid_side]Taps = undefined;

    for (&taps, 0..) |*tap, index| tap.* = taps_of(@intCast(index));

    for (0..grid_side) |row| {
        for (0..grid_side) |column| {
            var sum: f64 = 0;

            for (taps[row].indices, taps[row].weights) |source_row, weight_row| {
                for (taps[column].indices, taps[column].weights) |source_column, weight_column| {
                    const value = source[source_row * position_side + source_column];

                    sum += weight_row * weight_column * value;
                }
            }

            target[row * grid_side + column] = @floatCast(sum);
        }
    }
}

fn taps_of(index: u32) Taps {
    assert(index < grid_side);
    assert(position_side > 4);

    const scale: f64 = @as(f64, @floatFromInt(grid_side)) / @as(f64, @floatFromInt(position_side));
    const position = (@as(f64, @floatFromInt(index)) + 0.5) / scale - 0.5;
    const base = @floor(position);
    const fraction = position - base;
    var taps: Taps = undefined;

    for (0..4) |offset| {
        const distance = fraction + 1 - @as(f64, @floatFromInt(offset));
        const raw = base - 1 + @as(f64, @floatFromInt(offset));
        const clamped = std.math.clamp(raw, 0, @as(f64, position_side - 1));

        taps.indices[offset] = @intFromFloat(clamped);
        taps.weights[offset] = cubic_weight(distance);
    }

    return taps;
}

fn cubic_weight(distance: f64) f64 {
    assert(!std.math.isNan(distance));
    assert(cubic_coefficient < 0);

    const magnitude = @abs(distance);
    const near = ((cubic_coefficient + 2) * magnitude - (cubic_coefficient + 3)) * magnitude *
        magnitude + 1;
    const far_inner = (cubic_coefficient * magnitude - 5 * cubic_coefficient) * magnitude;
    const far = (far_inner + 8 * cubic_coefficient) * magnitude - 4 * cubic_coefficient;
    const result = if (magnitude <= 1) near else if (magnitude < 2) far else 0;

    assert(result >= -1);
    assert(result <= 1);

    return result;
}

fn class_bind(graph: *const onnx.Graph, target: []f32) Error!void {
    assert(target.len == features);
    assert(graph.node_count > 0);

    const token = try initializer(graph, "pretrained.cls_token");

    try dims_verify(token, &.{ 1, 1, features });
    try floats_read(token, target);

    for (graph.nodes[0..graph.node_count]) |*node| {
        if (node.operation != .concat) continue;
        if (node.input_count != 2) continue;

        const index = graph.value_tensors[node.inputs[0]] orelse continue;
        const position = &graph.tensors[index];

        if (!std.mem.eql(i64, position.dims[0..position.rank], &.{ 1, 1, features })) continue;

        var values: [features]f32 = undefined;

        try floats_read(position, &values);

        for (target, values) |*value, extra| value.* += extra;

        return;
    }

    return error.ModelMismatch;
}

fn weights_total() u32 {
    @setEvalBranchQuota(10_000);

    const scratch = features_scratch * features_scratch * 9 + features_scratch;
    const attention = 3 * features * features + 3 * features + features * features + features;
    const mlp = 2 * hidden_features * features + hidden_features + features;
    const block = 4 * features + attention + mlp;
    var total: u32 = features * 3 * patch_side * patch_side + features;

    total += features * grid_tokens + features;
    total += block_count * block + 2 * features;

    for (readout_channels, 0..) |channels, index| {
        total += channels * features + channels;
        total += features_scratch * channels * 9;

        total += switch (index) {
            0 => channels * channels * 16 + channels,
            1 => channels * channels * 4 + channels,
            2 => 0,
            3 => channels * channels * 9 + channels,
            else => unreachable,
        };
    }

    total += 2 * scratch + features_scratch * features_scratch + features_scratch;
    total += 3 * (4 * scratch + features_scratch * features_scratch + features_scratch);
    total += features_head * features_scratch * 9 + features_head;
    total += features_head * features_head * 9 + features_head;
    total += features_head + 1;

    assert(total > features * features * block_count);

    return total;
}

const testing = std.testing;

test "the bicubic taps of the position grid match the Keys kernel at a = -0.75" {
    for (0..grid_side) |index| {
        const taps = taps_of(@intCast(index));
        var sum: f64 = 0;

        for (taps.weights) |weight| sum += weight;

        try testing.expectApproxEqAbs(@as(f64, 1), sum, 1e-12);
    }

    try testing.expectEqual(@as(f64, 1), cubic_weight(0));
    try testing.expectEqual(@as(f64, 0), cubic_weight(1));
    try testing.expectEqual(@as(f64, 0), cubic_weight(2));
    try testing.expectApproxEqAbs(@as(f64, -0.09375), cubic_weight(1.5), 1e-12);

    var ramp: [position_side * position_side]f32 = undefined;
    var resized: [grid_tokens]f32 = undefined;

    for (&ramp, 0..) |*value, position| value.* = @floatFromInt(position % position_side);

    bicubic(&ramp, &resized);

    const center = taps_of(9);
    const expected: f64 = 18;

    try testing.expectEqual(@as(u32, 18), center.indices[1]);
    try testing.expectApproxEqAbs(expected, @as(f64, resized[9 * grid_side + 9]), 1e-4);
}
