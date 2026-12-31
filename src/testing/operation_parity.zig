const std = @import("std");

const engine = @import("../engine.zig");

const Allocator = std.mem.Allocator;
const Matting = engine.Matting;
const Region = engine.program.Region;
const program = engine.program;
const assert = std.debug.assert;
const testing = std.testing;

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
};

const Shape = struct {
    channels: u32,
    height: u32,
    width: u32,
};

const Weights = struct {
    random: std.Random,
    used: u32,
    values: []f32,

    fn take(weights: *Weights, count: u32, scale: f32) u32 {
        assert(count > 0);
        assert(scale > 0);
        assert(weights.used + count <= weights.values.len);

        const first = weights.used;

        for (weights.values[first..][0..count]) |*value| {
            value.* = (weights.random.float(f32) * 2 - 1) * scale;
        }

        weights.used += count;

        return first;
    }

    fn parameters(weights: *Weights, layer: Layer) program.Parameters {
        assert(layer.inputs > 0);
        assert(layer.outputs > 0);

        assert(layer.outputs % layer.groups == 0);

        const count = layer.inputs * @divExact(layer.outputs, layer.groups) * layer.taps;
        const scale = 1 / @sqrt(@as(f32, @floatFromInt(layer.inputs * layer.taps)));

        return .{
            .activation = @backingInt(layer.activation),
            .bias = weights.take(layer.outputs, 0.2),
            .bias_count = layer.outputs,
            .weights = weights.take(count, scale),
            .weights_count = count,
        };
    }
};

const Layer = struct {
    activation: engine.cpu.Activation,
    groups: u32,
    inputs: u32,
    outputs: u32,
    taps: u32,
};

pub const Outputs = struct {
    regions: [outputs_max]Region,
    count: u32,
    written: u32,
};

const outputs_max: u32 = 48;
const written_count: u32 = 16;
const tokens: u32 = 37;
const weights_capacity: u32 = 1 << 16;

pub fn build(matting: *Matting, allocator: Allocator, outputs: *Outputs) !void {
    var prng = std.Random.DefaultPrng.init(0x6f706572);
    var carver: Carver = .{ .offset = 0 };

    var weights: Weights = .{
        .random = prng.random(),
        .used = 0,
        .values = try allocator.alloc(f32, weights_capacity),
    };

    errdefer allocator.free(weights.values);

    matting.operations = .empty;
    outputs.count = 0;

    const input = carver.take(.{ .channels = 8, .height = 1, .width = tokens });
    const head = layout_head(matting, &carver, &weights, input);

    try layout_cases(matting, &carver, &weights, outputs);

    for (head) |region| {
        outputs.regions[outputs.count] = region;
        outputs.count += 1;
    }

    matting.activation_size = carver.offset;
    matting.weights = weights.values;
    matting.layers = undefined;
    matting.plan = undefined;
    matting.segmenter = null;
    matting.stages = null;

    matting.regions = .{
        .alpha = input,
        .coefficient_a = input,
        .coefficient_b = input,
        .foreground = input,
        .frames = null,
        .skin = null,
        .source = input,
        .states = .{ head[4], head[5], head[4], head[5] },
    };

    assert(matting.operations.count > 0);
    assert(outputs.count <= outputs_max);
}

fn layout_head(matting: *Matting, carver: *Carver, weights: *Weights, input: Region) [6]Region {
    assert(input.channels == 8);
    assert(matting.operations.count == 0);

    const hidden = carver.take(.{ .channels = 16, .height = 1, .width = tokens });
    const normed = carver.take(.{ .channels = 16, .height = 1, .width = tokens });
    const fused = carver.take(.{ .channels = 48, .height = 1, .width = tokens });

    const expand = weights.parameters(.{
        .activation = .gelu,
        .groups = 1,
        .inputs = 8,
        .outputs = 16,
        .taps = 1,
    });

    matting.operations.append(.{ .pointwise = pointwise_of(.{
        .input = input,
        .output = hidden,
        .parameters = expand,
    }) });

    matting.operations.append(.{ .layer_norm = .{
        .axis = @backingInt(program.NormAxis.channels),
        .beta = weights.take(16, 0.5),
        .beta_present = 1,
        .epsilon = 1e-6,
        .gamma = weights.take(16, 1),
        .input = hidden,
        .output = normed,
    } });

    const fuse = weights.parameters(.{
        .activation = .identity,
        .groups = 1,
        .inputs = 16,
        .outputs = 48,
        .taps = 1,
    });

    matting.operations.append(.{ .pointwise = pointwise_of(.{
        .input = normed,
        .output = fused,
        .parameters = fuse,
    }) });

    const attended = layout_attention(matting, carver, fused);

    return .{ hidden, normed, attended[0], attended[1], attended[2], attended[3] };
}

fn layout_attention(matting: *Matting, carver: *Carver, fused: Region) [4]Region {
    assert(fused.channels == 48);
    assert(matting.operations.count > 0);

    const attended = carver.take(.{ .channels = 16, .height = 1, .width = tokens });
    const cache_keys = carver.take(.{ .channels = 16, .height = 1, .width = 5 });
    const cache_values = carver.take(.{ .channels = 16, .height = 1, .width = 5 });
    const causal = carver.take(.{ .channels = 16, .height = 1, .width = tokens });
    const queries = fused.slice(.{ .count = 16, .first = 0 });
    const keys = fused.slice(.{ .count = 16, .first = 16 });
    const values = fused.slice(.{ .count = 16, .first = 32 });

    matting.operations.append(.{ .attention = .{
        .base = undefined,
        .cache_keys = keys,
        .cache_present = 0,
        .cache_roll = 0,
        .cache_values = values,
        .causal = 0,
        .heads = 2,
        .keys = keys,
        .output = attended,
        .queries = queries,
        .scale = 1.0 / @sqrt(8.0),
        .values = values,
    } });

    matting.operations.append(.{ .attention = .{
        .base = undefined,
        .cache_keys = cache_keys,
        .cache_present = 1,
        .cache_roll = 1,
        .cache_values = cache_values,
        .causal = 1,
        .heads = 4,
        .keys = keys,
        .output = causal,
        .queries = queries,
        .scale = 0.5,
        .values = values,
    } });

    return .{ attended, causal, cache_keys, cache_values };
}

fn layout_tail(matting: *Matting, carver: *Carver, weights: *Weights, outputs: *Outputs) !void {
    assert(matting.operations.count > 0);
    assert(outputs.count == 0);

    const grid = carver.take(.{ .channels = 4, .height = 3, .width = 5 });
    const lifted = carver.take(.{ .channels = 4, .height = 3, .width = 5 });
    const summed = carver.take(.{ .channels = 4, .height = 3, .width = 5 });

    matting.operations.append(.{ .plane_copy = .{
        .addend = weights.take(4 * 15, 1),
        .addend_present = 1,
        .base = undefined,
        .count = 15,
        .input = grid,
        .input_first = 0,
        .input_present = 0,
        .output = grid,
        .output_first = 0,
    } });

    matting.operations.append(.{ .activate = .{
        .activation = @backingInt(engine.cpu.Activation.silu),
        .base = undefined,
        .input = grid,
        .output = lifted,
    } });

    matting.operations.append(.{ .add = .{
        .base = undefined,
        .left = grid,
        .output = summed,
        .right = lifted,
    } });

    for ([_]Region{ grid, lifted, summed }) |region| {
        outputs.regions[outputs.count] = region;
        outputs.count += 1;
    }
}

fn layout_copies(matting: *Matting, carver: *Carver, weights: *Weights, outputs: *Outputs) !void {
    assert(matting.operations.count > 0);
    assert(outputs.count > 0);

    const summed = outputs.regions[outputs.count - 1];
    const quadrupled = carver.take(.{ .channels = 4, .height = 12, .width = 20 });
    const doubled = carver.take(.{ .channels = 4, .height = 24, .width = 40 });
    const resized = carver.take(.{ .channels = 4, .height = 7, .width = 9 });
    const spliced = carver.take(.{ .channels = 4, .height = 2, .width = 9 });

    matting.operations.append(.{ .convolution_transposed = .{
        .input = summed,
        .kernel = .{ .groups = 1, .height = 4, .padding = 0, .stride = 4, .width = 4 },
        .output = quadrupled,
        .parameters = weights.parameters(.{
            .activation = .relu,
            .groups = 1,
            .inputs = 4,
            .outputs = 4,
            .taps = 16,
        }),
    } });

    matting.operations.append(.{ .convolution_transposed = .{
        .input = quadrupled,
        .kernel = .{ .groups = 2, .height = 2, .padding = 0, .stride = 2, .width = 2 },
        .output = doubled,
        .parameters = weights.parameters(.{
            .activation = .identity,
            .groups = 2,
            .inputs = 4,
            .outputs = 4,
            .taps = 4,
        }),
    } });

    matting.operations.append(.{ .resize = .{
        .area = 0,
        .base = undefined,
        .mode = @backingInt(program.ResizeMode.corners),
        .input = doubled,
        .output = resized,
        .resized_height = 7,
        .resized_width = 9,
        .scale = 1,
    } });

    matting.operations.append(.{ .plane_copy = .{
        .addend = 0,
        .addend_present = 0,
        .base = undefined,
        .count = 11,
        .input = resized,
        .input_first = 30,
        .input_present = 1,
        .output = spliced,
        .output_first = 4,
    } });

    for ([_]Region{ quadrupled, doubled, resized, spliced }) |region| {
        outputs.regions[outputs.count] = region;
        outputs.count += 1;
    }
}

const Projection = struct {
    input: Region,
    output: Region,
    parameters: program.Parameters,
};

fn layout_depth(matting: *Matting, carver: *Carver, outputs: *Outputs) void {
    assert(outputs.count >= 4);
    assert(outputs.count + 4 <= outputs_max);

    const quadrupled = outputs.regions[outputs.count - 4];
    const doubled = outputs.regions[outputs.count - 3];
    const depth = doubled.slice(.{ .count = 1, .first = 0 });
    const statistics = carver.take(.{ .channels = 1, .height = 1, .width = 2 });
    const matte = carver.take(.{ .channels = 1, .height = 5, .width = 7 });
    const far = carver.take(.{ .channels = 4, .height = 5, .width = 7 });
    const near = carver.take(.{ .channels = 4, .height = 5, .width = 7 });

    matting.operations.append(corners_of(.{ .input = doubled, .output = far }));
    matting.operations.append(corners_of(.{ .input = quadrupled, .output = near }));

    matting.operations.append(.{ .activate = .{
        .activation = @backingInt(engine.cpu.Activation.sigmoid),
        .base = undefined,
        .input = far.slice(.{ .count = 1, .first = 0 }),
        .output = matte,
    } });

    matting.operations.append(.{ .depth_statistics = .{
        .alpha = matte,
        .base = undefined,
        .depth = far.slice(.{ .count = 1, .first = 0 }),
        .statistics = statistics,
    } });

    matting.operations.append(.{ .depth_foreground = .{
        .alpha = matte,
        .base = undefined,
        .depth = depth,
        .statistics = statistics,
    } });

    matting.operations.append(.{ .depth_blur = .{
        .base = undefined,
        .depth = depth,
        .far = far,
        .near = near,
        .statistics = statistics,
    } });

    for ([_]Region{ statistics, matte, far, near }) |region| {
        outputs.regions[outputs.count] = region;
        outputs.count += 1;
    }
}

const Pair = struct {
    input: Region,
    output: Region,
};

fn layout_patches(matting: *Matting, carver: *Carver, outputs: *Outputs) void {
    assert(outputs.count >= 4);
    assert(outputs.count + 6 <= outputs_max);

    const source = outputs.regions[outputs.count - 6];
    const scores = carver.take(.{ .channels = 1, .height = 8, .width = 8 });
    const keys = carver.take(.{ .channels = 4, .height = 8, .width = 8 });
    const context = carver.take(.{ .channels = 4, .height = 1, .width = 16 });
    const gated = carver.take(.{ .channels = 4, .height = 8, .width = 8 });
    const first = source.slice(.{ .count = 1, .first = 0 });

    const patch_softmax: program.PatchSoftmax = .{
        .base = undefined,
        .patch = 4,
        .scores = scores,
    };

    matting.operations.append(corners_of(.{ .input = first, .output = scores }));
    matting.operations.append(corners_of(.{ .input = source, .output = keys }));
    matting.operations.append(.{ .patch_softmax = patch_softmax });

    matting.operations.append(.{ .patch_context = .{
        .base = undefined,
        .context = context,
        .keys = keys,
        .patch = 4,
        .scores = scores,
    } });

    matting.operations.append(.{ .patch_gate = .{
        .base = undefined,
        .context = context,
        .output = gated,
        .patch = 4,
        .values = keys,
    } });

    for ([_]Region{ scores, context, gated }) |region| {
        outputs.regions[outputs.count] = region;
        outputs.count += 1;
    }

    layout_classes(matting, carver, outputs);
}

fn layout_classes(matting: *Matting, carver: *Carver, outputs: *Outputs) void {
    assert(outputs.count >= 7);
    assert(outputs.count + 2 <= outputs_max);

    const near = outputs.regions[outputs.count - 4];
    const classes = carver.take(.{ .channels = 4, .height = 5, .width = 7 });
    const enlarged = carver.take(.{ .channels = 4, .height = 10, .width = 14 });
    const softmax: program.Flow = .{ .base = undefined, .input = near, .output = classes };

    matting.operations.append(.{ .softmax = softmax });

    matting.operations.append(.{ .resize = .{
        .area = 0,
        .base = undefined,
        .input = classes,
        .mode = @backingInt(program.ResizeMode.nearest),
        .output = enlarged,
        .resized_height = 10,
        .resized_width = 14,
        .scale = 2,
    } });

    const tint: program.Tint = .{ .channel = 1, .color = .{ 0.8, 0.2, 0.4 }, .present = 1 };
    const absent: program.Tint = .{ .channel = 3, .color = .{ 0.1, 0.9, 0.1 }, .present = 0 };

    matting.operations.append(.{ .recolor = .{
        .base = undefined,
        .classes = classes,
        .colors = .{ tint, absent },
        .image = enlarged.slice(.{ .count = 3, .first = 1 }),
    } });

    for ([_]Region{ classes, enlarged }) |region| {
        outputs.regions[outputs.count] = region;
        outputs.count += 1;
    }
}

fn layout_cases(matting: *Matting, carver: *Carver, weights: *Weights, outputs: *Outputs) !void {
    assert(outputs.count == 0);
    assert(matting.operations.count > 0);

    try layout_tail(matting, carver, weights, outputs);
    try layout_copies(matting, carver, weights, outputs);
    layout_depth(matting, carver, outputs);
    layout_patches(matting, carver, outputs);
    layout_split(matting, carver, weights, outputs);
    layout_audio(matting, carver, weights, outputs);
}

fn layout_split(matting: *Matting, carver: *Carver, weights: *Weights, outputs: *Outputs) void {
    assert(outputs.count + 1 <= outputs_max);
    assert(matting.operations.count > 0);

    const first = carver.take(.{ .channels = 200, .height = 1, .width = 24 });
    const second = carver.take(.{ .channels = 72, .height = 1, .width = 24 });
    const skip = carver.take(.{ .channels = 32, .height = 1, .width = 24 });
    const split = carver.take(.{ .channels = 32, .height = 1, .width = 24 });

    _ = filled(matting, weights, first, 1);
    _ = filled(matting, weights, second, 1);
    _ = filled(matting, weights, skip, 1);

    const parameters = weights.parameters(.{
        .activation = .silu,
        .groups = 1,
        .inputs = first.channels + second.channels,
        .outputs = split.channels,
        .taps = 1,
    });

    matting.operations.append(.{ .pointwise = .{
        .base = undefined,
        .input_count = 2,
        .inputs = .{ first, second, first },
        .output = split,
        .parameters = parameters,
        .residual = skip,
        .residual_present = 1,
    } });

    output_add(outputs, split);
}

fn layout_audio(matting: *Matting, carver: *Carver, weights: *Weights, outputs: *Outputs) void {
    assert(outputs.count + 16 <= outputs_max);
    assert(matting.operations.count > 0);

    layout_activate(matting, carver, weights, outputs);
    layout_unfold(matting, carver, weights, outputs);
    layout_codebook(matting, carver, weights, outputs);
    layout_rotary(matting, carver, weights, outputs);
    layout_context(matting, carver, weights, outputs);
    layout_written(matting, carver, weights, outputs);
}

fn output_add(outputs: *Outputs, region: Region) void {
    assert(outputs.count < outputs_max);
    assert(region.size() > 0);

    outputs.regions[outputs.count] = region;
    outputs.count += 1;
}

fn filled(matting: *Matting, weights: *Weights, region: Region, scale: f32) u32 {
    assert(region.size() > 0);
    assert(scale > 0);

    const addend = weights.take(region.size(), scale);

    matting.operations.append(.{ .plane_copy = .{
        .addend = addend,
        .addend_present = 1,
        .base = undefined,
        .count = region.plane_size(),
        .input = region,
        .input_first = 0,
        .input_present = 0,
        .output = region,
        .output_first = 0,
    } });

    return addend;
}

fn layout_activate(matting: *Matting, carver: *Carver, weights: *Weights, outputs: *Outputs) void {
    assert(outputs.count + 3 <= outputs_max);
    assert(matting.operations.count > 0);

    const spread = carver.take(.{ .channels = 3, .height = 1, .width = 40 });
    const activations = [_]engine.cpu.Activation{ .gelu_tanh, .mish, .relu20 };

    _ = filled(matting, weights, spread, 30);

    for (activations) |activation| {
        const activated = carver.take(.{ .channels = 3, .height = 1, .width = 40 });

        matting.operations.append(.{ .activate = .{
            .activation = @backingInt(activation),
            .base = undefined,
            .input = spread,
            .output = activated,
        } });

        output_add(outputs, activated);
    }
}

fn layout_unfold(matting: *Matting, carver: *Carver, weights: *Weights, outputs: *Outputs) void {
    assert(outputs.count + 3 <= outputs_max);
    assert(matting.operations.count > 0);

    const signal = carver.take(.{ .channels = 4, .height = 1, .width = 29 });
    const unfolded = carver.take(.{ .channels = 28, .height = 1, .width = 29 });
    const strided = carver.take(.{ .channels = 16, .height = 1, .width = 13 });
    const convolved = carver.take(.{ .channels = 8, .height = 1, .width = 29 });
    const snake = weights.take(8, 1);

    _ = filled(matting, weights, signal, 2);

    const alphas = weights.values[snake..][0..4];
    const inverses = weights.values[snake + 4 ..][0..4];

    for (alphas, inverses, 0..) |*alpha, *inverse, index| {
        const sign: f32 = if (index == 1) -1 else 1;

        alpha.* = sign * (0.5 + 3 * @abs(alpha.*));
        inverse.* = 1 / (alpha.* + 1e-9);
    }

    matting.operations.append(.{ .unfold = .{
        .base = undefined,
        .dilation = 3,
        .input = signal,
        .kernel = 7,
        .origin = -9,
        .output = unfolded,
        .snake = snake,
        .snake_present = 1,
        .stride = 1,
    } });

    matting.operations.append(.{ .unfold = .{
        .base = undefined,
        .dilation = 1,
        .input = signal,
        .kernel = 4,
        .origin = 1,
        .output = strided,
        .snake = 0,
        .snake_present = 0,
        .stride = 2,
    } });

    const projection = weights.parameters(.{
        .activation = .identity,
        .groups = 1,
        .inputs = 28,
        .outputs = 8,
        .taps = 1,
    });

    matting.operations.append(.{ .pointwise = pointwise_of(.{
        .input = unfolded,
        .output = convolved,
        .parameters = projection,
    }) });

    for ([_]Region{ unfolded, strided, convolved }) |region| output_add(outputs, region);
}

const codebook_depth: u32 = 6;
const codebook_entries: u32 = 40;
const codebook_width: u32 = 5;
const codebook_columns = [_]u32{ 5, 12, 31, 0, 39, 5, 20, 31, 7 };
const codebook_twin: u32 = 31;
const codebook_original: u32 = 5;

fn layout_codebook(matting: *Matting, carver: *Carver, weights: *Weights, outputs: *Outputs) void {
    assert(outputs.count + 1 <= outputs_max);
    assert(codebook_original < codebook_twin);

    const columns: u32 = codebook_columns.len;
    const codes = carver.take(.{ .channels = codebook_depth, .height = 1, .width = 2 * columns });
    const chosen = carver.take(.{ .channels = codebook_width, .height = 1, .width = columns });
    const addend = filled(matting, weights, codes, 1);
    const scores = weights.take(codebook_depth * codebook_entries, 1);
    const bias = weights.take(codebook_entries, 1);
    const table = weights.take(codebook_entries * codebook_width, 1);
    const values = weights.values;

    for (values[scores..][0 .. codebook_depth * codebook_entries]) |*value| {
        value.* = @round(value.* * 8.0) / 4.0;
    }

    for (0..codebook_depth) |depth| {
        const row = values[scores + depth * codebook_entries ..][0..codebook_entries];

        row[codebook_twin] = row[codebook_original];
    }

    for (values[bias..][0..codebook_entries], 0..) |*value, entry| {
        var square: f32 = 0;

        for (0..codebook_depth) |depth| {
            const component = values[scores + depth * codebook_entries + entry];

            square += component * component;
        }

        value.* = -square / 2;
    }

    for (codebook_columns, 0..) |entry, column| {
        for (0..codebook_depth) |depth| {
            const center = values[scores + depth * codebook_entries + entry];
            const line = values[addend + depth * 2 * columns ..][0 .. 2 * columns];

            line[2 * column] = center + 0.25;
            line[2 * column + 1] = center - 0.25;
        }
    }

    matting.operations.append(.{ .codebook = .{
        .base = undefined,
        .bias = bias,
        .bias_present = 1,
        .entries = codebook_entries,
        .input = codes,
        .output = chosen,
        .pool = 2,
        .scores = scores,
        .table = table,
    } });

    output_add(outputs, chosen);
}

fn layout_rotary(matting: *Matting, carver: *Carver, weights: *Weights, outputs: *Outputs) void {
    assert(outputs.count + 1 <= outputs_max);
    assert(matting.operations.count > 0);

    const pairs: u32 = 3;
    const positions: u32 = 16;
    const turned = carver.take(.{ .channels = 2 * pairs, .height = 1, .width = 11 });
    const table = weights.take(2 * pairs * positions, 1);

    _ = filled(matting, weights, turned, 2);

    for (0..pairs) |pair| {
        const exponent = @as(f64, @floatFromInt(2 * pair)) / (2 * pairs);
        const frequency = 1 / std.math.pow(f64, 10000, exponent);

        for (0..positions) |position| {
            const angle = @as(f64, @floatFromInt(position)) * frequency;
            const slot = table + @as(u32, @intCast(pair * positions + position));

            weights.values[slot] = @floatCast(@cos(angle));
            weights.values[slot + pairs * positions] = @floatCast(@sin(angle));
        }
    }

    matting.operations.append(.{ .rotary = .{
        .base = undefined,
        .positions = positions,
        .table = table,
        .tensor = turned,
    } });

    output_add(outputs, turned);
}

fn layout_context(matting: *Matting, carver: *Carver, weights: *Weights, outputs: *Outputs) void {
    assert(outputs.count + 4 <= outputs_max);
    assert(matting.operations.count > 0);

    const fused = carver.take(.{ .channels = 24, .height = 1, .width = 6 });
    const context_keys = carver.take(.{ .channels = 8, .height = 1, .width = 10 });
    const context_values = carver.take(.{ .channels = 8, .height = 1, .width = 10 });
    const context_queries = carver.take(.{ .channels = 8, .height = 1, .width = 10 });
    const attended = carver.take(.{ .channels = 8, .height = 1, .width = 6 });
    const answered = carver.take(.{ .channels = 8, .height = 1, .width = 10 });

    for ([_]Region{ fused, context_keys, context_values, context_queries }) |region| {
        _ = filled(matting, weights, region, 1);
    }

    const sides = [_]Pair{
        .{ .input = fused.slice(.{ .count = 8, .first = 0 }), .output = attended },
        .{ .input = context_queries, .output = answered },
    };

    for (sides) |side| {
        matting.operations.append(.{ .attention = .{
            .base = undefined,
            .cache_keys = context_keys,
            .cache_present = 1,
            .cache_roll = 0,
            .cache_values = context_values,
            .causal = 0,
            .heads = 2,
            .keys = fused.slice(.{ .count = 8, .first = 8 }),
            .output = side.output,
            .queries = side.input,
            .scale = 0.35,
            .values = fused.slice(.{ .count = 8, .first = 16 }),
        } });
    }

    for ([_]Region{ attended, answered, context_keys, context_values }) |region| {
        output_add(outputs, region);
    }
}

fn layout_written(matting: *Matting, carver: *Carver, weights: *Weights, outputs: *Outputs) void {
    assert(outputs.count + 1 <= outputs_max);
    assert(written_count == 16);

    const source = carver.take(.{ .channels = 8, .height = 1, .width = 7 });
    const normed = carver.take(.{ .channels = 8, .height = 1, .width = 7 });

    _ = filled(matting, weights, source, 1.5);

    const gamma = weights.take(written_count, 1);

    matting.operations.append(.{ .layer_norm = .{
        .axis = @backingInt(program.NormAxis.channels),
        .beta = gamma + 8,
        .beta_present = 1,
        .epsilon = 1e-6,
        .gamma = gamma,
        .input = source,
        .output = normed,
    } });

    outputs.written = gamma;
    output_add(outputs, normed);
}

fn corners_of(pair: Pair) program.Operation {
    assert(pair.input.channels == pair.output.channels);
    assert(pair.output.size() > 0);

    return .{ .resize = .{
        .area = 0,
        .base = undefined,
        .mode = @backingInt(program.ResizeMode.corners),
        .input = pair.input,
        .output = pair.output,
        .resized_height = pair.output.height,
        .resized_width = pair.output.width,
        .scale = 1,
    } };
}

fn pointwise_of(projection: Projection) program.Pointwise {
    assert(projection.input.same_plane(projection.output.plane()));
    assert(projection.parameters.weights_count ==
        projection.input.channels * projection.output.channels);

    return .{
        .base = undefined,
        .input_count = 1,
        .inputs = @splat(projection.input),
        .output = projection.output,
        .parameters = projection.parameters,
        .residual = projection.output,
        .residual_present = 0,
    };
}

pub fn agree(comptime Executor: type, options: Executor.Options, tolerance: f32) !void {
    assert(options.parts >= 1);
    assert(tolerance > 0);

    const allocator = testing.allocator;
    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    var outputs: Outputs = undefined;

    try build(matting, allocator, &outputs);
    defer allocator.free(matting.weights);

    const host = try allocator.create(engine.Host);
    defer allocator.destroy(host);

    try host.init(allocator, matting.executable(), .{ .io = testing.io, .parts = 1 });
    defer host.deinit(allocator);

    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), options);
    defer executor.deinit(allocator);

    const values = try allocator.alloc(f32, matting.activation_size);
    defer allocator.free(values);

    var prng = std.Random.DefaultPrng.init(0x696e7075);
    const random = prng.random();
    const input = matting.regions.source;

    for (values[0..input.size()]) |*value| value.* = random.float(f32) * 4 - 2;

    try host.write(input, values[0..input.size()]);
    try executor.write(input, values[0..input.size()]);

    for (values[0..written_count]) |*value| value.* = random.float(f32) * 3 - 1;

    try host.weights_write(outputs.written, values[0..written_count]);
    try executor.weights_write(outputs.written, values[0..written_count]);

    for (outputs.regions[outputs.count - 2 .. outputs.count]) |cache| {
        for (values[0..cache.size()]) |*value| value.* = random.float(f32) * 2 - 1;

        try host.write(cache, values[0..cache.size()]);
        try executor.write(cache, values[0..cache.size()]);
    }

    try host.run(matting.operations.slice());
    try executor.run(matting.operations.slice());

    try outputs_compare(host, executor, &outputs, &.{ .tolerance = tolerance, .values = values });
}

const Comparison = struct {
    tolerance: f32,
    values: []f32,
};

fn outputs_compare(
    host: *const engine.Host,
    executor: anytype,
    outputs: *const Outputs,
    comparison: *const Comparison,
) !void {
    comptime assert(@typeInfo(@TypeOf(executor)) == .pointer);

    assert(outputs.count > 0);
    assert(comparison.tolerance > 0);

    for (outputs.regions[0..outputs.count], 0..) |region, index| {
        const expected = host.data(region);
        const actual = comparison.values[0..region.size()];

        try executor.read(region, actual);

        var largest: f32 = 0;
        var scale: f32 = 0;

        for (expected, actual) |want, have| {
            largest = @max(largest, @abs(want - have));
            scale = @max(scale, @abs(want));
        }

        if (largest > comparison.tolerance * @max(scale, 1)) {
            const message = "output {d}: difference {e} over scale {e}\n";

            std.debug.print(message, .{ index, largest, scale });

            return error.TestExpectedApproxEqAbs;
        }
    }
}

const Appearance = engine.Portrait.Appearance;
const VolumeCarver = engine.Portrait.Carver;

const volume_side: u32 = 10;
const volume_depth: u32 = 4;
const flat_side: u32 = 8;

const Volumes = struct {
    inputs: [5]Region,
    outputs: [4]Region,
};

const VolumeSpaces = struct {
    first: VolumeCarver.Space,
    flat_input: Region,
    flat_output: Region,
    flat_residual: Region,
    masked: VolumeCarver.Space,
    occluded: Region,
    planar: Region,
    residual: VolumeCarver.Space,
    second: VolumeCarver.Space,
    summed: VolumeCarver.Space,
    wide: VolumeCarver.Space,
};

const Layering = struct {
    channels: u32,
    pad: u32,
};

fn volume_box(layering: Layering) VolumeCarver.Box {
    assert(layering.channels > 0);
    assert(layering.pad <= 3);

    return .{
        .channels = layering.channels,
        .depth = volume_depth,
        .pad = layering.pad,
        .side = volume_side,
    };
}

fn volumes_build(matting: *Matting, allocator: Allocator, volumes: *Volumes) !void {
    var prng = std.Random.DefaultPrng.init(0x766f6c75);
    var carver: VolumeCarver = .{ .offset = 0 };

    var weights: Weights = .{
        .random = prng.random(),
        .used = 0,
        .values = try allocator.alloc(f32, weights_capacity * 4),
    };

    errdefer allocator.free(weights.values);

    const spaces: VolumeSpaces = .{
        .first = carver.volume(volume_box(.{ .channels = 12, .pad = 1 })),
        .flat_input = carver.take(.{ .channels = 40, .side = flat_side }),
        .flat_output = carver.take(.{ .channels = 24, .side = flat_side }),
        .flat_residual = carver.take(.{ .channels = 24, .side = flat_side }),
        .masked = carver.volume(volume_box(.{ .channels = 24, .pad = 0 })),
        .occluded = carver.take(.{ .channels = 4, .side = volume_side }),
        .planar = carver.take(.{ .channels = 40, .side = volume_side }),
        .residual = carver.volume(volume_box(.{ .channels = 16, .pad = 1 })),
        .second = carver.volume(volume_box(.{ .channels = 8, .pad = 1 })),
        .summed = carver.volume(volume_box(.{ .channels = 16, .pad = 1 })),
        .wide = carver.volume(volume_box(.{ .channels = 8, .pad = 3 })),
    };

    matting.operations = .empty;

    volumes_append(matting, &weights, &spaces);
    volumes_matting(matting, carver.offset, weights.values, spaces.planar);

    volumes.* = .{
        .inputs = .{
            spaces.first.interior(),
            spaces.second.interior(),
            spaces.wide.interior(),
            spaces.flat_input,
            spaces.flat_residual,
        },
        .outputs = .{
            spaces.summed.interior(),
            spaces.masked.interior(),
            spaces.occluded,
            spaces.flat_output,
        },
    };
}

fn volumes_append(matting: *Matting, weights: *Weights, spaces: *const VolumeSpaces) void {
    assert(matting.operations.count == 0);
    assert(spaces.summed.depth == volume_depth);

    matting.operations.append(Appearance.volume_of(&.{
        .kernel = 3,
        .output = &spaces.summed,
        .parameters = weights.parameters(.{
            .activation = .relu,
            .groups = 1,
            .inputs = 3 * 20,
            .outputs = 16,
            .taps = 9,
        }),
        .residual = &spaces.residual,
        .sources = &.{ &spaces.first, &spaces.second },
    }));

    matting.operations.append(Appearance.volume_of(&.{
        .kernel = 7,
        .output = &spaces.masked,
        .parameters = weights.parameters(.{
            .activation = .identity,
            .groups = 1,
            .inputs = 7 * 8,
            .outputs = 24,
            .taps = 49,
        }),
        .residual = null,
        .sources = &.{&spaces.wide},
    }));

    var segments: [program.volume_segments_max]program.VolumeSegment = undefined;

    segments[0] = .{ .region = spaces.planar, .step = 0 };

    matting.operations.append(.{ .volume = .{
        .base = undefined,
        .depth = 1,
        .kernel = 7,
        .output = spaces.occluded,
        .output_step = 0,
        .parameters = weights.parameters(.{
            .activation = .sigmoid,
            .groups = 1,
            .inputs = 40,
            .outputs = 4,
            .taps = 49,
        }),
        .residual = spaces.occluded,
        .residual_present = 0,
        .segment_count = 1,
        .segments = segments,
    } });

    flat_append(matting, weights, spaces);
}

fn flat_append(matting: *Matting, weights: *Weights, spaces: *const VolumeSpaces) void {
    assert(spaces.flat_output.width < 32);
    assert(spaces.flat_output.plane_size() % 32 == 0);

    var flat = pointwise_of(.{
        .input = spaces.flat_input,
        .output = spaces.flat_output,
        .parameters = weights.parameters(.{
            .activation = .identity,
            .groups = 1,
            .inputs = 40,
            .outputs = 24,
            .taps = 1,
        }),
    });

    flat.residual = spaces.flat_residual;
    flat.residual_present = 1;

    matting.operations.append(.{ .pointwise = flat });
}

fn volumes_matting(matting: *Matting, size: u32, weights: []f32, dummy: Region) void {
    assert(size > 0);
    assert(weights.len > 0);
    assert(dummy.size() > 0);

    matting.activation_size = size;
    matting.weights = weights;
    matting.layers = undefined;
    matting.plan = undefined;
    matting.stages = null;
    matting.depth = null;
    matting.portrait = null;
    matting.portrait_spans = null;
    matting.segmenter = null;

    matting.regions = .{
        .alpha = dummy,
        .coefficient_a = dummy,
        .coefficient_b = dummy,
        .foreground = dummy,
        .frames = null,
        .skin = null,
        .source = dummy,
        .states = .{ dummy, dummy, dummy, dummy },
    };
}

pub fn volumes_agree(comptime Executor: type, options: Executor.Options, tolerance: f32) !void {
    assert(options.parts >= 1);
    assert(tolerance > 0);

    const allocator = testing.allocator;
    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    var volumes: Volumes = undefined;

    try volumes_build(matting, allocator, &volumes);
    defer allocator.free(matting.weights);

    const host = try allocator.create(engine.Host);
    defer allocator.destroy(host);

    try host.init(allocator, matting.executable(), .{ .io = testing.io, .parts = 1 });
    defer host.deinit(allocator);

    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, matting.executable(), options);
    defer executor.deinit(allocator);

    try volumes_run(Executor, executor, host, &.{
        .matting = matting,
        .tolerance = tolerance,
        .volumes = &volumes,
    });
}

const VolumeRun = struct {
    matting: *const Matting,
    tolerance: f32,
    volumes: *const Volumes,
};

fn volumes_run(
    comptime Executor: type,
    executor: *Executor,
    host: *engine.Host,
    run: *const VolumeRun,
) !void {
    assert(run.tolerance > 0);
    assert(run.volumes.inputs.len > 0);

    const allocator = testing.allocator;
    const matting = run.matting;
    const values = try allocator.alloc(f32, matting.activation_size);
    defer allocator.free(values);

    var prng = std.Random.DefaultPrng.init(0x696e7076);
    const random = prng.random();
    const size = matting.activation_size;
    const everything: Region = .{ .channels = 1, .height = 1, .offset = 0, .width = size };

    @memset(values, 0);

    try host.write(everything, values);
    try executor.write(everything, values);

    for (run.volumes.inputs) |input| {
        for (values[0..input.size()]) |*value| value.* = random.float(f32) * 2 - 1;

        try host.write(input, values[0..input.size()]);
        try executor.write(input, values[0..input.size()]);
    }

    const residual = matting.operations.operations[0].volume.residual;

    const residual_span: Region = .{
        .channels = residual.channels * volume_depth,
        .height = residual.height,
        .offset = residual.offset,
        .width = residual.width,
    };

    for (values[0..residual_span.size()]) |*value| value.* = random.float(f32) * 2 - 1;

    try host.write(residual_span, values[0..residual_span.size()]);
    try executor.write(residual_span, values[0..residual_span.size()]);

    try host.run(matting.operations.slice());
    try executor.run(matting.operations.slice());

    var outputs: Outputs = .{ .count = 0, .regions = undefined, .written = 0 };

    for (run.volumes.outputs) |region| {
        outputs.regions[outputs.count] = region;
        outputs.count += 1;
    }

    const comparison: Comparison = .{ .tolerance = run.tolerance, .values = values };

    try outputs_compare(host, executor, &outputs, &comparison);
}
