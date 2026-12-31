const std = @import("std");

const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const cpu = @import("../cpu.zig");
const links = @import("links.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const SpeakerEncoder = @This();

downsamples: [junctions_count]Parameters,
fusions: [junctions_count]Fusion,
layers: [stages]Layer,
layout: Layout,
negation: Negation,
projection: Parameters,
stem: Parameters,

const Block = struct {
    convolutions: [2]Parameters,
    expand: Parameters,
    fusion: ?Fusion,
    reduce: Parameters,
    shortcut: ?Parameters,
};

const Fusion = struct {
    expand: Parameters,
    squeeze: Parameters,
};

const Layer = struct {
    blocks: [blocks_max]Block,
    layout: LayerLayout,
};

const LayerLayout = struct {
    input: Region,
    joined: Region,
    mixed: Region,
    mixing: ?Mixing,
    output: Region,
    reduced: Region,
    shortcut: Region,
    spare: Region,
};

const Mixing = struct {
    attention: Region,
    squeezed: Region,
};

const Junction = struct {
    downsampled: Region,
    mixing: Mixing,
    output: Region,
};

const Joining = struct {
    first: Region,
    output: Region,
    second: Region,
};

const Negation = struct {
    scale: u32,
    shift: u32,
};

const Names = struct {
    convolution: []const u8,
    norm: ?[]const u8,
};

const Shape = struct {
    blocks: u32,
    fused: bool,
    inputs: u32,
    planes: u32,
    stride: u32,
};

const Step = struct {
    flow: links.Flow,
    layout: *const LayerLayout,
    stride: u32,
};

pub const Inputs = struct {
    fused: []const f32,
    weights: []const f32,
};

pub const Layout = struct {
    features: Region,
    junctions: [junctions_count]Junction,
    output: Region,
    stem: Region,
};

pub const bins: u32 = 80;
pub const embedding_size: u32 = 192;
const blocks_max: u32 = 6;
const junction_names = [junctions_count][]const u8{ "12", "123", "1234" };
const junctions_count: u32 = stages - 1;
const negation_channels: u32 = 512;
const pooled_rows: u32 = 512 * 10;
const root = "speaker_encoder.model";
const stages: u32 = 4;
const statistics_size: u32 = 2 * pooled_rows;
const stem_channels: u32 = 32;
const variance_floor: f64 = 1e-8;

const scale_names = [2]Names{
    .{ .convolution = "convs.0", .norm = "bns.0" },
    .{ .convolution = "convs.1", .norm = "bns.1" },
};

const shapes = [stages]Shape{
    .{ .blocks = 3, .fused = false, .inputs = 32, .planes = 32, .stride = 1 },
    .{ .blocks = 4, .fused = false, .inputs = 64, .planes = 64, .stride = 2 },
    .{ .blocks = 6, .fused = true, .inputs = 128, .planes = 128, .stride = 2 },
    .{ .blocks = 3, .fused = true, .inputs = 256, .planes = 256, .stride = 2 },
};

const square: program.Window = .{
    .dilation = 1,
    .groups = 1,
    .kernel = 3,
    .padding = 1,
    .stride = 1,
};

pub fn bind(encoder: *SpeakerEncoder, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(encoder.layers.len == shapes.len);

    var buffer: [Binder.name_bytes_max]u8 = undefined;

    encoder.stem = try folded_bind(binder, root, &.{ .convolution = "conv1", .norm = "bn1" }, .{
        .activation = .relu,
        .bias = .absent,
        .inputs = 1,
        .kernel = 3,
        .norm = null,
        .outputs = stem_channels,
    });

    for (&encoder.layers, shapes, 1..) |*layer, shape, number| {
        for (layer.blocks[0..shape.blocks], 0..) |*block, index| {
            const name = Binder.print(&buffer, root ++ ".layer{d}.{d}", .{ number, index });

            block.* = try block_bind(binder, name, &shape, @intCast(index));
        }
    }

    for (&encoder.downsamples, &encoder.fusions, 0..) |*downsample, *fusion, index| {
        const channels = 2 * shapes[index].planes;
        const name = Binder.print(&buffer, root ++ ".layer{d}_downsample", .{index + 1});

        downsample.* = try binder.folded(name, &.{
            .activation = .identity,
            .bias = .absent,
            .inputs = channels,
            .kernel = 3,
            .norm = null,
            .outputs = 2 * channels,
        });

        const junction = Binder.print(&buffer, root ++ ".fuse_mode{s}", .{junction_names[index]});

        fusion.* = try fusion_bind(binder, junction, 2 * channels);
    }

    try encoder.tail_bind(binder);
}

fn tail_bind(encoder: *SpeakerEncoder, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(negation_channels >= 2 * shapes[stages - 1].planes);

    encoder.negation = .{
        .scale = binder.filled(negation_channels, -1),
        .shift = binder.filled(negation_channels, 0),
    };

    encoder.projection = try binder.linear(root ++ ".seg_1", .{
        .activation = .identity,
        .bias = .present,
        .inputs = statistics_size,
        .outputs = embedding_size,
        .outputs_padded = embedding_size,
    });
}

fn block_bind(
    binder: *Binder,
    path: []const u8,
    shape: *const Shape,
    index: u32,
) Binder.Error!Block {
    assert(path.len > 0);
    assert(index < shape.blocks);
    assert(shape.planes % 8 == 0);

    const inputs = if (index == 0) shape.inputs else 2 * shape.planes;
    const stride = if (index == 0) shape.stride else 1;
    const half = @divExact(shape.planes, 2);
    var block: Block = undefined;
    var buffer: [Binder.name_bytes_max]u8 = undefined;

    block.reduce = try folded_bind(binder, path, &.{ .convolution = "conv1", .norm = "bn1" }, .{
        .activation = .relu20,
        .bias = .absent,
        .inputs = inputs,
        .kernel = 1,
        .norm = null,
        .outputs = shape.planes,
    });

    for (&block.convolutions, scale_names) |*convolution, names| {
        convolution.* = try folded_bind(binder, path, &names, .{
            .activation = .relu20,
            .bias = .absent,
            .inputs = half,
            .kernel = 3,
            .norm = null,
            .outputs = half,
        });
    }

    block.expand = try folded_bind(binder, path, &.{ .convolution = "conv3", .norm = "bn3" }, .{
        .activation = .identity,
        .bias = .absent,
        .inputs = shape.planes,
        .kernel = 1,
        .norm = null,
        .outputs = 2 * shape.planes,
    });

    const shortcut: Names = .{ .convolution = "shortcut.0", .norm = "shortcut.1" };
    const needed = stride != 1 or inputs != 2 * shape.planes;

    block.shortcut = if (needed) try folded_bind(binder, path, &shortcut, .{
        .activation = .identity,
        .bias = .absent,
        .inputs = inputs,
        .kernel = 1,
        .norm = null,
        .outputs = 2 * shape.planes,
    }) else null;

    const fusion = Binder.print(&buffer, "{s}.fuse_models.0", .{path});

    block.fusion = if (shape.fused) try fusion_bind(binder, fusion, half) else null;

    return block;
}

fn fusion_bind(binder: *Binder, path: []const u8, channels: u32) Binder.Error!Fusion {
    assert(path.len > 0);
    assert(channels % 4 == 0);

    const reduced = @divExact(channels, 4);
    const squeezing: Names = .{ .convolution = "local_att.0", .norm = "local_att.1" };
    const expanding: Names = .{ .convolution = "local_att.3", .norm = "local_att.4" };

    const squeeze = try folded_bind(binder, path, &squeezing, .{
        .activation = .silu,
        .bias = .present,
        .inputs = 2 * channels,
        .kernel = 1,
        .norm = null,
        .outputs = reduced,
    });

    const expand = try folded_bind(binder, path, &expanding, .{
        .activation = .tanh,
        .bias = .present,
        .inputs = reduced,
        .kernel = 1,
        .norm = null,
        .outputs = channels,
    });

    return .{ .expand = expand, .squeeze = squeeze };
}

fn folded_bind(
    binder: *Binder,
    path: []const u8,
    names: *const Names,
    specification: Binder.Folded,
) Binder.Error!Parameters {
    assert(path.len > 0);
    assert(names.convolution.len > 0);
    assert(specification.norm == null);

    var convolution: [Binder.name_bytes_max]u8 = undefined;
    var norm: [Binder.name_bytes_max]u8 = undefined;
    var resolved = specification;

    if (names.norm) |suffix| resolved.norm = Binder.print(&norm, "{s}.{s}", .{ path, suffix });

    const name = Binder.print(&convolution, "{s}.{s}", .{ path, names.convolution });

    return binder.folded(name, &resolved);
}

pub fn layout_take(encoder: *SpeakerEncoder, carver: *Carver, frames: u32) void {
    assert(frames > 0);
    assert(encoder.layers.len == shapes.len);

    const features = carver.take_plane(.{ .channels = 1, .height = bins, .width = frames });
    const stem = carver.take_plane(.{ .channels = stem_channels, .height = bins, .width = frames });
    var plane: program.Plane = .{ .height = bins, .width = frames };
    var input = stem;

    for (&encoder.layers, shapes) |*layer, shape| {
        plane = strided(plane, shape.stride);
        layer.layout.input = input;
        layer.layout.output = carver.take_plane(planar(2 * shape.planes, plane));
        input = layer.layout.output;
    }

    for (&encoder.layout.junctions, encoder.layers[1..]) |*junction, *layer| {
        const output = layer.layout.output;

        junction.downsampled = carver.take_plane(planar(output.channels, output.plane()));
        junction.output = carver.take_plane(planar(output.channels, output.plane()));
    }

    carver.offset = encoder.scratch_take(carver.offset);

    encoder.layout.features = features;
    encoder.layout.output = encoder.layout.junctions[junctions_count - 1].output;
    encoder.layout.stem = stem;

    assert(encoder.layout.output.width >= 2);
}

fn scratch_take(encoder: *SpeakerEncoder, first: u32) u32 {
    assert(first > 0);
    assert(encoder.layers.len == shapes.len);

    var end = first;

    for (&encoder.layers, shapes) |*layer, shape| {
        var zone: Carver = .{ .offset = first };
        const plane = layer.layout.output.plane();
        const layout = &layer.layout;

        layout.joined = zone.take_plane(planar(shape.planes, plane));
        layout.mixed = zone.take_plane(planar(@divExact(shape.planes, 2), plane));
        layout.reduced = zone.take_plane(planar(shape.planes, plane));
        layout.shortcut = zone.take_plane(planar(2 * shape.planes, plane));
        layout.spare = zone.take_plane(planar(2 * shape.planes, plane));
        layout.mixing = if (shape.fused) mixing_take(&zone, layout.mixed) else null;
        end = @max(end, zone.offset);
    }

    for (&encoder.layout.junctions) |*junction| {
        var zone: Carver = .{ .offset = first };

        junction.mixing = mixing_take(&zone, junction.output);
        end = @max(end, zone.offset);
    }

    return end;
}

fn mixing_take(zone: *Carver, mixed: Region) Mixing {
    assert(mixed.channels % 4 == 0);
    assert(mixed.size() > 0);

    return .{
        .attention = zone.take_plane(planar(mixed.channels, mixed.plane())),
        .squeezed = zone.take_plane(planar(@divExact(mixed.channels, 4), mixed.plane())),
    };
}

fn planar(channels: u32, plane: program.Plane) Carver.Plane {
    assert(channels > 0);
    assert(plane.height > 0);

    return .{ .channels = channels, .height = plane.height, .width = plane.width };
}

fn strided(plane: program.Plane, stride: u32) program.Plane {
    assert(stride > 0);
    assert(plane.width > 0);

    const window: program.Window = .{
        .dilation = 1,
        .groups = 1,
        .kernel = 1,
        .padding = 0,
        .stride = stride,
    };

    return .{
        .height = window.output_extent(plane.height),
        .width = window.output_extent(plane.width),
    };
}

pub fn emit(encoder: *const SpeakerEncoder, operations: *program.Program) void {
    assert(encoder.layout.stem.channels == stem_channels);
    assert(encoder.layout.features.height == bins);

    const layout = &encoder.layout;
    const stem: links.Flow = .{ .input = layout.features, .output = layout.stem };

    operations.append(convolution_of(stem, encoder.stem, square));

    for (&encoder.layers, shapes, 0..) |*layer, shape, index| {
        encoder.layer_emit(operations, layer, &shape);

        if (index > 0) encoder.junction_emit(operations, @intCast(index - 1));
    }
}

fn layer_emit(
    encoder: *const SpeakerEncoder,
    operations: *program.Program,
    layer: *const Layer,
    shape: *const Shape,
) void {
    assert(shape.blocks > 0);
    assert(shape.blocks <= blocks_max);

    const layout = &layer.layout;
    var input = layout.input;

    for (layer.blocks[0..shape.blocks], 0..) |*block, index| {
        const remaining = shape.blocks - 1 - @as(u32, @intCast(index));
        const output = if (remaining % 2 == 0) layout.output else layout.spare;

        encoder.block_emit(operations, block, .{
            .flow = .{ .input = input, .output = output },
            .layout = layout,
            .stride = if (index == 0) shape.stride else 1,
        });

        input = output;
    }
}

fn block_emit(
    encoder: *const SpeakerEncoder,
    operations: *program.Program,
    block: *const Block,
    step: Step,
) void {
    assert(step.flow.input.disjoint(step.flow.output.range()));
    assert(step.layout.reduced.channels % 2 == 0);

    const layout = step.layout;
    const half = @divExact(layout.reduced.channels, 2);
    const first = layout.reduced.slice(.{ .count = half, .first = 0 });
    const second = layout.reduced.slice(.{ .count = half, .first = half });
    const part = layout.joined.slice(.{ .count = half, .first = 0 });
    const tail = layout.joined.slice(.{ .count = half, .first = half });

    const reducing: links.Link = .{
        .input = step.flow.input,
        .output = layout.reduced,
        .parameters = block.reduce,
    };

    operations.append(projection_of(reducing, step.stride));
    operations.append(square_of(.{ .input = first, .output = part }, block.convolutions[0]));

    if (block.fusion) |*fusion| {
        const joining: Joining = .{ .first = part, .output = layout.mixed, .second = second };

        encoder.fusion_emit(operations, fusion, joining, layout.mixing.?);
    } else {
        operations.append(links.add_of(.{ .input = part, .output = layout.mixed }, second));
    }

    operations.append(square_of(.{ .input = layout.mixed, .output = tail }, block.convolutions[1]));

    const residual = if (block.shortcut) |shortcut| residual: {
        const link: links.Link = .{
            .input = step.flow.input,
            .output = layout.shortcut,
            .parameters = shortcut,
        };

        operations.append(projection_of(link, step.stride));

        break :residual layout.shortcut;
    } else step.flow.input;

    operations.append(links.residual_of(.{
        .link = .{ .input = layout.joined, .output = step.flow.output, .parameters = block.expand },
        .residual = residual,
    }));

    const clamping: links.Flow = .{ .input = step.flow.output, .output = step.flow.output };

    operations.append(links.activate_of(clamping, .relu20));
}

fn junction_emit(encoder: *const SpeakerEncoder, operations: *program.Program, index: u32) void {
    assert(index < junctions_count);
    assert(encoder.layers.len == junctions_count + 1);

    const junctions = &encoder.layout.junctions;
    const junction = &junctions[index];
    const source = if (index == 0) encoder.layers[0].layout.output else junctions[index - 1].output;
    const flow: links.Flow = .{ .input = source, .output = junction.downsampled };

    const downsample: program.Window = .{
        .dilation = 1,
        .groups = 1,
        .kernel = 3,
        .padding = 1,
        .stride = 2,
    };

    operations.append(convolution_of(flow, encoder.downsamples[index], downsample));

    const joining: Joining = .{
        .first = encoder.layers[index + 1].layout.output,
        .output = junction.output,
        .second = junction.downsampled,
    };

    encoder.fusion_emit(operations, &encoder.fusions[index], joining, junction.mixing);
}

fn fusion_emit(
    encoder: *const SpeakerEncoder,
    operations: *program.Program,
    fusion: *const Fusion,
    joining: Joining,
    mixing: Mixing,
) void {
    assert(joining.first.size() == joining.second.size());
    assert(joining.first.channels <= negation_channels);
    assert(mixing.attention.size() == joining.first.size());

    var inputs: [program.pointwise_inputs_max]Region = @splat(joining.first);

    inputs[1] = joining.second;

    operations.append(.{ .pointwise = .{
        .base = undefined,
        .input_count = 2,
        .inputs = inputs,
        .output = mixing.squeezed,
        .parameters = fusion.squeeze,
        .residual = mixing.squeezed,
        .residual_present = 0,
    } });

    operations.append(links.pointwise_of(.{
        .input = mixing.squeezed,
        .output = mixing.attention,
        .parameters = fusion.expand,
    }));

    const summing: links.Flow = .{ .input = joining.first, .output = joining.output };

    operations.append(links.add_of(summing, joining.second));

    operations.append(.{ .channel_affine = .{
        .activation = @backingInt(cpu.Activation.identity),
        .base = undefined,
        .channels = joining.second.channels,
        .input = joining.second,
        .output = joining.second,
        .scale = encoder.negation.scale,
        .shift = encoder.negation.shift,
    } });

    const differencing: links.Flow = .{ .input = joining.first, .output = joining.second };

    operations.append(links.add_of(differencing, joining.second));

    operations.append(.{ .product = .{
        .base = undefined,
        .left = mixing.attention,
        .output = joining.second,
        .right = joining.second,
    } });

    const accumulating: links.Flow = .{ .input = joining.output, .output = joining.output };

    operations.append(links.add_of(accumulating, joining.second));
}

fn projection_of(link: links.Link, stride: u32) program.Operation {
    assert(stride > 0);
    assert(link.parameters.weights_count == link.input.channels * link.output.channels);

    if (stride == 1) return links.pointwise_of(link);

    const window: program.Window = .{
        .dilation = 1,
        .groups = 1,
        .kernel = 1,
        .padding = 0,
        .stride = stride,
    };

    return convolution_of(.{ .input = link.input, .output = link.output }, link.parameters, window);
}

fn square_of(flow: links.Flow, parameters: Parameters) program.Operation {
    assert(flow.input.channels == flow.output.channels);
    assert(parameters.weights_count > 0);

    return convolution_of(flow, parameters, square);
}

fn convolution_of(
    flow: links.Flow,
    parameters: Parameters,
    window: program.Window,
) program.Operation {
    assert(flow.input.disjoint(flow.output.range()));
    assert(parameters.weights_count > 0);
    assert(window.output_extent(flow.input.width) == flow.output.width);

    return .{ .convolution = .{
        .base = undefined,
        .input = flow.input,
        .output = flow.output,
        .parameters = parameters,
        .window = window,
    } };
}

pub fn embed(
    encoder: *const SpeakerEncoder,
    inputs: *const Inputs,
    embedding: *[embedding_size]f32,
) void {
    assert(inputs.fused.len == encoder.layout.output.size());
    assert(inputs.weights.len >= encoder.projection.weights + encoder.projection.weights_count);
    assert(encoder.layout.output.channels * encoder.layout.output.height == pooled_rows);

    const fused = inputs.fused;
    const weights = inputs.weights;

    var statistics: [statistics_size]f32 = undefined;
    const width = encoder.layout.output.width;
    const count: f64 = @floatFromInt(width);

    for (0..pooled_rows) |row| {
        const values = fused[row * width ..][0..width];
        var total: f64 = 0;
        var squares: f64 = 0;

        for (values) |value| total += value;

        const mean = total / count;

        for (values) |value| squares += (value - mean) * (value - mean);

        statistics[row] = @floatCast(mean);
        statistics[pooled_rows + row] = @floatCast(@sqrt(squares / (count - 1) + variance_floor));
    }

    const projection = encoder.projection;
    const matrix = weights[projection.weights..][0..projection.weights_count];
    const biases = weights[projection.bias..][0..projection.bias_count];

    for (embedding, biases, 0..) |*value, bias, index| {
        const row = matrix[index * statistics_size ..][0..statistics_size];
        var sum: f64 = bias;

        for (row, statistics) |weight, statistic| sum += @as(f64, weight) * statistic;

        value.* = @floatCast(sum);
    }
}
