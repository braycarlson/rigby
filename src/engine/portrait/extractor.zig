const std = @import("std");

const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const cpu = @import("../cpu.zig");
const motion = @import("../motion.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Extractor = @This();

layers: Layers,
layout: Layout,

const Norm = struct {
    beta: u32,
    gamma: u32,
};

const Block = struct {
    contract: Parameters,
    depthwise: Parameters,
    expand: Parameters,
    norm: Norm,
    response: Norm,
};

const Layers = struct {
    blocks: [block_count]Block,
    downsamples: [stage_count - 1]Parameters,
    downsample_norms: [stage_count - 1]Norm,
    head: Parameters,
    head_norm: Norm,
    stem: Parameters,
    stem_norm: Norm,
};

const Stage = struct {
    activated: Region,
    expanded: Region,
    filtered: Region,
    normalized: Region,
    responded: Region,
    scratch: Region,
    states: [2]Region,
};

const Layout = struct {
    heads: Region,
    input: Region,
    pooled: Region,
    pooled_normalized: Region,
    reduced: Region,
    stages: [stage_count]Stage,
    stem: Region,
};

pub const stage_count: u32 = 4;
pub const block_count: u32 = 18;
const depths = [stage_count]u32{ 3, 3, 9, 3 };
const dims = [stage_count]u32{ 96, 192, 384, 768 };
const epsilon: f32 = 1e-6;
const name_bytes_max: u32 = 96;

const head_names = [_][]const u8{
    "fc_kp",
    "fc_scale",
    "fc_pitch",
    "fc_yaw",
    "fc_roll",
    "fc_t",
    "fc_exp",
};

const head_sizes = [_]u32{
    motion.point_values,
    1,
    motion.bin_count,
    motion.bin_count,
    motion.bin_count,
    3,
    motion.point_values,
};

comptime {
    var total: u32 = 0;

    for (depths) |depth| total += depth;
    for (head_sizes) |size| assert(size > 0);

    assert(total == block_count);
    assert(head_names.len == head_sizes.len);
}

pub fn bind(extractor: *Extractor, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(dims.len == stage_count);

    var buffer: [name_bytes_max]u8 = undefined;
    const layers = &extractor.layers;

    layers.stem = try binder.planar("detector.downsample_layers.0.0", &.{
        .activation = .identity,
        .bias = true,
        .inputs = 3,
        .kernel = 4,
        .outputs = dims[0],
        .outputs_padded = dims[0],
    });

    layers.stem_norm = try norm_bind(binder, "detector.downsample_layers.0.1", dims[0]);

    var block: u32 = 0;

    for (0..stage_count) |stage| {
        if (stage > 0) {
            const prefix = Binder.print(&buffer, "detector.downsample_layers.{d}", .{stage});

            try extractor.downsample_bind(binder, prefix, @intCast(stage));
        }

        for (0..depths[stage]) |index| {
            const prefix = Binder.print(&buffer, "detector.stages.{d}.{d}", .{ stage, index });

            layers.blocks[block] = try block_bind(binder, prefix, dims[stage]);
            block += 1;
        }
    }

    assert(block == block_count);

    layers.head_norm = try norm_bind(binder, "detector.norm", dims[stage_count - 1]);
    layers.head = try head_bind(binder);
}

fn downsample_bind(
    extractor: *Extractor,
    binder: *Binder,
    prefix: []const u8,
    stage: u32,
) Binder.Error!void {
    assert(prefix.len > 0);
    assert(stage >= 1);
    assert(stage < stage_count);

    var buffer: [name_bytes_max]u8 = undefined;
    const layers = &extractor.layers;
    const norm_name = Binder.print(&buffer, "{s}.0", .{prefix});

    layers.downsample_norms[stage - 1] = try norm_bind(binder, norm_name, dims[stage - 1]);

    layers.downsamples[stage - 1] = try binder.planar(Binder.print(&buffer, "{s}.1", .{prefix}), &.{
        .activation = .identity,
        .bias = true,
        .inputs = dims[stage - 1],
        .kernel = 2,
        .outputs = dims[stage],
        .outputs_padded = dims[stage],
    });
}

fn norm_bind(binder: *Binder, prefix: []const u8, channels: u32) Binder.Error!Norm {
    assert(prefix.len > 0);
    assert(channels > 0);

    var buffer: [name_bytes_max]u8 = undefined;
    const gamma = try binder.vector(Binder.print(&buffer, "{s}.weight", .{prefix}), channels);
    const beta = try binder.vector(Binder.print(&buffer, "{s}.bias", .{prefix}), channels);

    return .{ .beta = beta, .gamma = gamma };
}

fn block_bind(binder: *Binder, prefix: []const u8, channels: u32) Binder.Error!Block {
    assert(prefix.len > 0);
    assert(channels > 0);

    var buffer: [name_bytes_max]u8 = undefined;

    const depthwise = try binder.planar(Binder.print(&buffer, "{s}.dwconv", .{prefix}), &.{
        .activation = .identity,
        .bias = true,
        .inputs = 1,
        .kernel = 7,
        .outputs = channels,
        .outputs_padded = channels,
    });

    const norm = try norm_bind(binder, Binder.print(&buffer, "{s}.norm", .{prefix}), channels);

    const expand = try binder.planar(Binder.print(&buffer, "{s}.pwconv1", .{prefix}), &.{
        .activation = .gelu,
        .bias = true,
        .inputs = channels,
        .kernel = 1,
        .linear = true,
        .outputs = 4 * channels,
        .outputs_padded = 4 * channels,
    });

    const response_shape = [4]u32{ 1, 1, 1, 4 * channels };

    const gamma_name = Binder.print(&buffer, "{s}.grn.gamma", .{prefix});
    const gamma = try binder.vector_flat(gamma_name, &response_shape);
    const beta_name = Binder.print(&buffer, "{s}.grn.beta", .{prefix});
    const beta = try binder.vector_flat(beta_name, &response_shape);
    const response: Norm = .{ .beta = beta, .gamma = gamma };

    const contract = try binder.planar(Binder.print(&buffer, "{s}.pwconv2", .{prefix}), &.{
        .activation = .identity,
        .bias = true,
        .inputs = 4 * channels,
        .kernel = 1,
        .linear = true,
        .outputs = channels,
        .outputs_padded = channels,
    });

    return .{
        .contract = contract,
        .depthwise = depthwise,
        .expand = expand,
        .norm = norm,
        .response = response,
    };
}

fn head_bind(binder: *Binder) Binder.Error!Parameters {
    assert(head_names.len == head_sizes.len);
    assert(motion.heads.count % 4 == 0);

    var buffer: [name_bytes_max]u8 = undefined;
    const inputs = dims[stage_count - 1];
    const weights = binder.reserve(motion.heads.count * inputs);
    const bias = binder.reserve(motion.heads.count);

    const parameters: Parameters = .{
        .activation = @backingInt(cpu.Activation.identity),
        .bias = bias,
        .bias_count = motion.heads.count,
        .weights = weights,
        .weights_count = motion.heads.count * inputs,
    };

    const all_weights = binder.weights orelse return parameters;
    var row: u32 = 0;

    for (head_names, head_sizes) |name, size| {
        const weight_name = Binder.print(&buffer, "detector.{s}.weight", .{name});
        const weight = try binder.tensor(weight_name, &.{ size, inputs });

        weight.floats_read(all_weights[weights + row * inputs ..][0 .. size * inputs]);

        const bias_name = Binder.print(&buffer, "detector.{s}.bias", .{name});
        const values = try binder.tensor(bias_name, &.{size});

        values.floats_read(all_weights[bias + row ..][0..size]);
        row += size;
    }

    assert(row == motion.heads.count);

    return parameters;
}

pub fn layout_take(extractor: *Extractor, carver: *Carver, input: Region) void {
    assert(input.channels == 3);
    assert(input.height == input.width);

    const layout = &extractor.layout;
    var side = @divExact(input.height, 4);

    layout.input = input;
    layout.stem = carver.take(.{ .channels = dims[0], .side = side });

    for (&layout.stages, 0..) |*stage, index| {
        if (index > 0) side = @divExact(side, 2);

        const channels = dims[index];

        stage.* = .{
            .activated = carver.take(.{ .channels = channels, .side = side }),
            .expanded = carver.take(.{ .channels = 4 * channels, .side = side }),
            .filtered = carver.take(.{ .channels = channels, .side = side }),
            .normalized = carver.take(.{ .channels = channels, .side = side }),
            .responded = carver.take(.{ .channels = 4 * channels, .side = side }),
            .scratch = carver.take(.{ .channels = 4 * channels + 1, .side = 1 }),
            .states = .{
                carver.take(.{ .channels = channels, .side = side }),
                carver.take(.{ .channels = channels, .side = side }),
            },
        };
    }

    const last = dims[stage_count - 1];

    layout.reduced = carver.take(.{ .channels = last, .side = side });
    layout.pooled = carver.take(.{ .channels = last, .side = 1 });
    layout.pooled_normalized = carver.take(.{ .channels = last, .side = 1 });
    layout.heads = carver.take(.{ .channels = motion.heads.count, .side = 1 });
}

pub fn emit(extractor: *const Extractor, operations: *program.Program) void {
    assert(extractor.layout.input.channels == 3);
    assert(operations.count < program.operations_max);

    const layers = &extractor.layers;
    const layout = &extractor.layout;

    operations.append(.{ .convolution = .{
        .base = undefined,
        .input = layout.input,
        .output = layout.stem,
        .parameters = layers.stem,
        .window = .{ .dilation = 1, .groups = 1, .kernel = 4, .padding = 0, .stride = 4 },
    } });

    operations.append(norm_of(layers.stem_norm, .{
        .input = layout.stem,

        .output = layout.stages[0].states[0],
    }));

    var block: u32 = 0;
    var current = layout.stages[0].states[0];

    for (0..stage_count) |stage| {
        const regions = &layout.stages[stage];

        if (stage > 0) {
            const flow: Flow = .{ .input = current, .output = regions.states[0] };

            extractor.downsample_emit(operations, @intCast(stage), flow);
            current = flow.output;
        }

        for (0..depths[stage]) |index| {
            const next = regions.states[(index + 1) % 2];

            const flow: Flow = .{ .input = current, .output = next };

            block_emit(operations, &layers.blocks[block], regions, flow);
            current = next;
            block += 1;
        }
    }

    extractor.head_emit(operations, current);
}

fn norm_of(norm: Norm, flow: Flow) program.Operation {
    assert(norm.gamma != norm.beta);
    assert(flow.input.size() == flow.output.size());
    assert(flow.input.disjoint(flow.output.range()));

    return .{ .layer_norm = .{
        .axis = @backingInt(program.NormAxis.channels),
        .beta = norm.beta,
        .beta_present = 1,
        .epsilon = epsilon,
        .gamma = norm.gamma,
        .input = flow.input,
        .output = flow.output,
    } };
}

const Flow = Carver.Flow;

fn downsample_emit(
    extractor: *const Extractor,
    operations: *program.Program,
    stage: u32,
    flow: Flow,
) void {
    assert(flow.input.disjoint(flow.output.range()));
    assert(stage >= 1);
    assert(stage < stage_count);

    const layers = &extractor.layers;
    const scratch = extractor.layout.stages[stage - 1].normalized;

    operations.append(norm_of(layers.downsample_norms[stage - 1], .{
        .input = flow.input,

        .output = scratch,
    }));

    operations.append(.{ .convolution = .{
        .base = undefined,
        .input = scratch,
        .output = flow.output,
        .parameters = layers.downsamples[stage - 1],
        .window = .{ .dilation = 1, .groups = 1, .kernel = 2, .padding = 0, .stride = 2 },
    } });
}

fn block_emit(
    operations: *program.Program,
    block: *const Block,
    regions: *const Stage,
    flow: Flow,
) void {
    assert(flow.input.size() == flow.output.size());
    assert(flow.input.disjoint(flow.output.range()));

    operations.append(.{ .depthwise = .{
        .base = undefined,
        .input = flow.input,
        .output = regions.filtered,
        .parameters = block.depthwise,
        .window = .{
            .dilation = 1,
            .groups = flow.input.channels,
            .kernel = 7,
            .padding = 3,
            .stride = 1,
        },
    } });

    operations.append(norm_of(block.norm, .{
        .input = regions.filtered,

        .output = regions.normalized,
    }));

    operations.append(pointwise_of(.{
        .input = regions.normalized,
        .output = regions.expanded,
        .parameters = block.expand,
    }));

    operations.append(.{ .response_norm = .{
        .base = undefined,
        .beta = block.response.beta,
        .epsilon = epsilon,
        .gamma = block.response.gamma,
        .input = regions.expanded,
        .output = regions.responded,
        .scratch = regions.scratch,
    } });

    var contract = pointwise_of(.{
        .input = regions.responded,

        .output = flow.output,

        .parameters = block.contract,
    });

    contract.pointwise.residual = flow.input;
    contract.pointwise.residual_present = 1;

    operations.append(contract);
}

pub fn pointwise_of(projection: Carver.Projection) program.Operation {
    assert(projection.input.same_plane(projection.output.plane()));
    const channels_product = projection.input.channels * projection.output.channels;

    assert(projection.parameters.weights_count == channels_product);

    var inputs: [program.pointwise_inputs_max]Region = undefined;

    inputs[0] = projection.input;

    return .{ .pointwise = .{
        .base = undefined,
        .input_count = 1,
        .inputs = inputs,
        .output = projection.output,
        .parameters = projection.parameters,
        .residual = projection.output,
        .residual_present = 0,
    } };
}

fn head_emit(extractor: *const Extractor, operations: *program.Program, input: Region) void {
    assert(input.channels == dims[stage_count - 1]);
    assert(input.height == input.width);

    const layout = &extractor.layout;
    const scale = 1 / @as(f32, @floatFromInt(input.height));

    operations.append(.{ .resize = .{
        .area = 1,
        .base = undefined,
        .input = input,
        .mode = @backingInt(program.ResizeMode.half_pixel),
        .output = layout.pooled,
        .resized_height = 1,
        .resized_width = 1,
        .scale = scale,
    } });

    operations.append(norm_of(extractor.layers.head_norm, .{
        .input = layout.pooled,

        .output = layout.pooled_normalized,
    }));

    operations.append(pointwise_of(.{
        .input = layout.pooled_normalized,
        .output = layout.heads,
        .parameters = extractor.layers.head,
    }));
}
