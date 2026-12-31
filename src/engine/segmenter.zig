const std = @import("std");

const cpu = @import("cpu.zig");
const program = @import("program.zig");
const tflite = @import("tflite.zig");

const Allocator = std.mem.Allocator;
const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Segmenter = @This();

activation_size: u32,
classes: Region,
input: Region,
operations: program.Program,
weights: []f32,
weights_count: u32,

pub const Error = tflite.Error || error{
    ModelMismatch,
    ModelUnknown,
    OutOfMemory,
};

pub const Class = enum(u32) {
    background,
    hair,
    body_skin,
    face_skin,
    clothes,
    others,
};

pub const Shift = struct {
    activations: u32,
    weights: u32,
};

const FieldKind = enum {
    inputs,
    other,
    parameters,
    region,
    segments,
};

const Carver = struct {
    offset: u32,

    fn take(carver: *Carver, shape: Shape) Region {
        assert(shape.channels > 0);
        assert(shape.side > 0);

        const region: Region = .{
            .channels = shape.channels,
            .height = shape.side,
            .offset = carver.offset,
            .width = shape.side,
        };

        carver.offset += region.size();

        assert(carver.offset > region.offset);

        return region;
    }
};

const Shape = struct {
    channels: u32,
    side: u32,
};

const Expect = struct {
    activation: tflite.Activation,
    kernel: u32,
    stride: u32,
};

const Builder = struct {
    carver: Carver,
    cursor: u32,
    model: *const tflite.Model,
    operations: *program.Program,
    used: u32,
    weights: []f32,

    fn build(builder: *Builder, segmenter: *Segmenter) Error!void {
        assert(builder.cursor == 0);
        assert(builder.operations.count == 0);

        segmenter.input = builder.carver.take(.{ .channels = 3, .side = extent });

        const normalized = builder.carver.take(.{ .channels = 3, .side = extent });

        try builder.normalize(.{ .input = segmenter.input, .output = normalized });

        const encoded = try builder.encoder(normalized);
        const merged = try builder.decoder(encoded);

        segmenter.classes = try builder.head(merged);
    }

    fn reserve(builder: *Builder, count: u32) u32 {
        assert(count > 0);
        assert(builder.used + count <= builder.weights.len);

        const result = builder.used;

        builder.used += count;

        assert(builder.used > result);

        return result;
    }

    fn next(builder: *Builder, kind: tflite.Builtin) Error!*const tflite.Operator {
        assert(builder.cursor <= builder.model.operator_count);
        assert(builder.model.operator_count <= tflite.operators_max);

        if (builder.cursor == builder.model.operator_count) return error.ModelMismatch;

        const operator = &builder.model.operators[builder.cursor];

        builder.cursor += 1;

        if (builder.model.builtin(operator) != kind) return error.ModelMismatch;

        return operator;
    }

    fn skip(builder: *Builder, kinds: []const tflite.Builtin) Error!void {
        assert(kinds.len > 0);
        assert(kinds.len <= 8);

        for (kinds) |kind| _ = try builder.next(kind);
    }

    fn constant(builder: *Builder, operator: *const tflite.Operator, input: u32) Error!u32 {
        assert(input < tflite.inputs_max);
        assert(operator.input_count <= tflite.inputs_max);

        if (input >= operator.input_count) return error.ModelMismatch;

        const tensor = operator.input(input);

        if (tensor < 0) return error.ModelMismatch;

        const index: u32 = @intCast(tensor);

        assert(index < builder.model.tensor_count);

        return index;
    }

    fn floats(builder: *Builder, tensor: u32, expected: []const i32) Error!u32 {
        assert(tensor < builder.model.tensor_count);
        assert(expected.len > 0);

        if (!builder.model.tensors[tensor].shape_equals(expected)) return error.ModelMismatch;

        const count = builder.model.tensors[tensor].element_count();
        const offset = builder.reserve(count);

        try builder.model.floats(tensor, builder.weights[offset..][0..count]);

        return offset;
    }

    fn window_check(
        builder: *Builder,
        operator: *const tflite.Operator,
        expect: Expect,
    ) Error!void {
        assert(expect.kernel > 0);
        assert(builder.model.operator_count > 0);

        const window = switch (operator.options) {
            .window => |value| value,
            else => return error.ModelMismatch,
        };

        const stride: i32 = @intCast(expect.stride);

        if (window.activation != expect.activation) return error.ModelMismatch;
        if (window.stride_height != stride) return error.ModelMismatch;
        if (window.stride_width != stride) return error.ModelMismatch;
        if (window.dilation_height != 1) return error.ModelMismatch;
        if (window.dilation_width != 1) return error.ModelMismatch;
    }

    fn normalize(builder: *Builder, pair: Pair) Error!void {
        assert(pair.input.channels == 3);
        assert(pair.output.channels == 3);

        const weights = builder.reserve(3);
        const bias = builder.reserve(3);

        @memset(builder.weights[weights..][0..3], 2);
        @memset(builder.weights[bias..][0..3], -1);

        builder.operations.append(.{ .depthwise = .{
            .base = undefined,
            .input = pair.input,
            .output = pair.output,
            .parameters = .{
                .activation = @backingInt(cpu.Activation.identity),
                .bias = bias,
                .bias_count = 3,
                .weights = weights,
                .weights_count = 3,
            },
            .window = depthwise_window(.{ .kernel = 1, .stride = 1 }, 3),
        } });
    }

    fn convolution(builder: *Builder, link: Link) Error!Region {
        assert(link.input.channels > 0);
        assert(link.outputs > 0);

        const operator = try builder.next(.convolution);

        try builder.window_check(operator, .{
            .activation = link.activation,
            .kernel = link.kernel,
            .stride = link.stride,
        });

        const side = @divExact(link.input.height, link.stride);
        const output = builder.carver.take(.{ .channels = link.outputs, .side = side });
        const parameters = try builder.convolution_weights(operator, link);
        const pair: Pair = .{ .input = link.input, .output = output };

        const operation: program.Operation = switch (form_of(link)) {
            .dense => dense_of(pair, parameters),
            .generic => .{ .convolution = .{
                .base = undefined,
                .input = link.input,
                .output = output,
                .parameters = parameters,
                .window = window_of(.{ .kernel = link.kernel, .stride = link.stride }),
            } },
            .pointwise => pointwise_of(pair, parameters),
        };

        builder.operations.append(operation);

        return output;
    }

    fn convolution_weights(
        builder: *Builder,
        operator: *const tflite.Operator,
        link: Link,
    ) Error!Parameters {
        assert(link.kernel > 0);
        assert(link.outputs > 0);

        const inputs = link.input.channels;
        const area = link.kernel * link.kernel;
        const count = link.outputs * inputs * area;
        const kernel: i32 = @intCast(link.kernel);
        const shape = [4]i32{ @intCast(link.outputs), kernel, kernel, @intCast(inputs) };
        const source = try builder.floats(try builder.constant(operator, 1), &shape);
        const weights = builder.reserve(count);

        for (0..link.outputs) |output| {
            for (0..area) |tap| {
                for (0..inputs) |input| {
                    const from = source + (output * area + tap) * inputs + input;

                    builder.weights[weights + (output * inputs + input) * area + tap] =
                        builder.weights[from];
                }
            }
        }

        const bias_tensor = try builder.constant(operator, 2);
        const bias = try builder.floats(bias_tensor, &.{@intCast(link.outputs)});

        return parameters_of(.{
            .activation = activation_of(link.activation),
            .bias = bias,
            .bias_count = link.outputs,
            .weights = weights,
            .weights_count = count,
        });
    }

    fn depthwise(builder: *Builder, link: Link) Error!Region {
        assert(link.input.channels == link.outputs);
        assert(link.kernel == 1 or link.kernel == 3);

        const operator = try builder.next(.depthwise);

        try builder.window_check(operator, .{
            .activation = link.activation,
            .kernel = link.kernel,
            .stride = link.stride,
        });

        const channels = link.outputs;
        const area = link.kernel * link.kernel;
        const kernel: i32 = @intCast(link.kernel);
        const shape = [4]i32{ 1, kernel, kernel, @intCast(channels) };
        const source = try builder.floats(try builder.constant(operator, 1), &shape);
        const weights = builder.reserve(channels * area);

        for (0..area) |tap| {
            for (0..channels) |channel| {
                builder.weights[weights + channel * area + tap] =
                    builder.weights[source + tap * channels + channel];
            }
        }

        const bias = try builder.floats(try builder.constant(operator, 2), &.{@intCast(channels)});
        const side = @divExact(link.input.height, link.stride);
        const output = builder.carver.take(.{ .channels = channels, .side = side });

        builder.operations.append(.{ .depthwise = .{
            .base = undefined,
            .input = link.input,
            .output = output,
            .parameters = parameters_of(.{
                .activation = activation_of(link.activation),
                .bias = bias,
                .bias_count = channels,
                .weights = weights,
                .weights_count = channels * area,
            }),
            .window = depthwise_window(.{ .kernel = link.kernel, .stride = link.stride }, channels),
        } });

        return output;
    }

    fn affine(builder: *Builder, input: Region) Error!Region {
        assert(input.channels > 0);
        assert(input.size() > 0);

        const multiply = try builder.next(.mul);
        const channels: i32 = @intCast(input.channels);
        const weights = try builder.floats(try builder.constant(multiply, 1), &.{channels});
        const shift = try builder.next(.add);
        const bias = try builder.floats(try builder.constant(shift, 1), &.{channels});
        const output = builder.carver.take(.{ .channels = input.channels, .side = input.height });

        builder.operations.append(.{ .depthwise = .{
            .base = undefined,
            .input = input,
            .output = output,
            .parameters = parameters_of(.{
                .activation = @backingInt(cpu.Activation.identity),
                .bias = bias,
                .bias_count = input.channels,
                .weights = weights,
                .weights_count = input.channels,
            }),
            .window = depthwise_window(.{ .kernel = 1, .stride = 1 }, input.channels),
        } });

        return output;
    }

    fn add(builder: *Builder, addends: Addends) Error!Region {
        assert(addends.left.size() == addends.right.size());
        assert(addends.left.disjoint(addends.right.range()));

        _ = try builder.next(.add);

        const left = addends.left;
        const output = builder.carver.take(.{ .channels = left.channels, .side = left.height });

        builder.operations.append(.{ .add = .{
            .base = undefined,
            .left = left,
            .output = output,
            .right = addends.right,
        } });

        return output;
    }

    fn encoder(builder: *Builder, input: Region) Error!Encoded {
        assert(input.height == extent);
        assert(builder.cursor == 0);

        const stem = try builder.convolution(link_of(input, 16, relu_stem));
        const skip_128 = try builder.lateral(stem);
        const first = try builder.inverted(stem, block_first);
        const second = try builder.inverted(first, block_second);
        const third_body = try builder.inverted(second, block_third);
        const third = try builder.add(.{ .left = third_body, .right = second });
        const skip_64 = try builder.lateral(third);
        const fourth = try builder.inverted(third, block_fourth);
        const vit_32 = try builder.transformer(fourth, transformer_wide);
        const fifth = try builder.convolution(link_of(vit_32, 256, flat));
        const skip_32 = try builder.lateral(fifth);
        const sixth = try builder.inverted(fifth, block_sixth);
        const vit_16 = try builder.transformer(sixth, transformer_deep);

        return .{ .deep = vit_16, .skip_128 = skip_128, .skip_32 = skip_32, .skip_64 = skip_64 };
    }

    fn lateral(builder: *Builder, input: Region) Error!Region {
        assert(input.channels > 0);
        assert(input.height * 16 >= extent);

        const scaled = try builder.depthwise(link_of(input, input.channels, flat));

        return builder.convolution(link_of(scaled, 64, flat));
    }

    fn inverted(builder: *Builder, input: Region, block: Inverted) Error!Region {
        assert(block.expansion > input.channels);
        assert(block.stride == 1 or block.stride == 2);

        const spatial: Expect = .{ .activation = .relu, .kernel = 3, .stride = block.stride };
        const expanded = try builder.convolution(link_of(input, block.expansion, relu_point));
        const filtered = try builder.depthwise(link_of(expanded, block.expansion, spatial));

        return builder.convolution(link_of(filtered, block.output, flat));
    }

    fn transformer(builder: *Builder, input: Region, block: Transformer) Error!Region {
        assert(block.layers > 0);
        assert(input.height % patch_side == 0);

        const local = try builder.convolution(link_of(input, block.width, relu_spatial));
        var tokens = try builder.convolution(link_of(local, block.width, relu_point));

        try builder.skip(&.{ .reshape, .transpose, .reshape, .transpose });

        for (0..block.layers) |_| {
            tokens = try builder.layer(tokens, block.hidden);
        }

        try builder.skip(&.{ .transpose, .reshape, .transpose, .reshape });

        return tokens;
    }

    fn layer(builder: *Builder, tokens: Region, hidden: u32) Error!Region {
        assert(hidden > tokens.channels);
        assert(tokens.height % patch_side == 0);

        const normed = try builder.affine(tokens);
        const contracted = try builder.feed_forward(normed, hidden);
        const attended = try builder.attention(.{ .normed = normed, .tokens = tokens });

        return builder.add(.{ .left = contracted, .right = attended });
    }

    fn feed_forward(builder: *Builder, normed: Region, hidden: u32) Error!Region {
        assert(hidden > normed.channels);
        assert(normed.size() > 0);

        const expanded = try builder.convolution(link_of(normed, hidden, flat));

        return builder.convolution(link_of(expanded, normed.channels, flat));
    }

    fn attention(builder: *Builder, residual: Residual) Error!Region {
        assert(residual.normed.same_plane(residual.tokens.plane()));
        assert(residual.normed.channels == residual.tokens.channels);

        const normed = residual.normed;
        const tokens = residual.tokens;

        const width = tokens.channels;
        const scores = try builder.convolution(link_of(normed, 1, flat));

        try builder.skip(&.{ .reshape, .softmax, .reshape });

        builder.operations.append(.{ .patch_softmax = .{
            .base = undefined,
            .patch = patch_side,
            .scores = scores,
        } });

        const keys = try builder.convolution(link_of(normed, width, flat));

        try builder.skip(&.{ .mul, .sum });

        const context = builder.carver.take(.{ .channels = width, .side = patch_side });

        builder.operations.append(.{ .patch_context = .{
            .base = undefined,
            .context = flat_context(context),
            .keys = keys,
            .patch = patch_side,
            .scores = scores,
        } });

        const values = try builder.convolution(link_of(normed, width, relu_point));

        try builder.skip(&.{.mul});

        const gated = builder.carver.take(.{ .channels = width, .side = tokens.height });

        builder.operations.append(.{ .patch_gate = .{
            .base = undefined,
            .context = flat_context(context),
            .output = gated,
            .patch = patch_side,
            .values = values,
        } });

        const projected = try builder.convolution(link_of(gated, width, flat));

        return builder.add(.{ .left = projected, .right = tokens });
    }

    fn decoder(builder: *Builder, encoded: Encoded) Error!Region {
        assert(encoded.deep.height * 8 == encoded.skip_128.height);
        assert(encoded.skip_128.channels == 64);

        const deep = try builder.convolution(link_of(encoded.deep, 384, flat));
        var path = try builder.lateral(deep);
        const skips = [_]Region{ encoded.skip_32, encoded.skip_64, encoded.skip_128 };
        var heads: [4]Region = undefined;

        heads[0] = try builder.branch(path);

        for (skips, 1..) |skip_region, index| {
            const upsampled = try builder.nearest(path, skip_region.height);

            path = try builder.add(.{ .left = upsampled, .right = skip_region });
            heads[index] = try builder.branch(path);
        }

        var merged = heads[3];

        for ([_]usize{ 2, 1, 0 }) |index| {
            merged = try builder.add(.{ .left = merged, .right = heads[index] });
        }

        return merged;
    }

    fn branch(builder: *Builder, path: Region) Error!Region {
        assert(path.channels == 64);
        assert(path.height <= extent);

        const filtered = try builder.depthwise(link_of(path, 64, flat_spatial));
        const projected = try builder.convolution(link_of(filtered, 64, flat));

        if (projected.height == extent_half) return projected;

        _ = try builder.next(.resize_bilinear);

        const resized = builder.carver.take(.{ .channels = 64, .side = extent_half });

        builder.operations.append(.{ .resize = .{
            .area = 0,
            .base = undefined,
            .input = projected,
            .mode = @backingInt(program.ResizeMode.half_pixel),
            .output = resized,
            .resized_height = resized.height,
            .resized_width = resized.width,
            .scale = @floatFromInt(@divExact(resized.height, projected.height)),
        } });

        return resized;
    }

    fn nearest(builder: *Builder, input: Region, side: u32) Error!Region {
        assert(side == 2 * input.height);
        assert(input.channels > 0);

        _ = try builder.next(.resize_nearest_neighbor);

        const output = builder.carver.take(.{ .channels = input.channels, .side = side });

        builder.operations.append(.{ .resize = .{
            .area = 0,
            .base = undefined,
            .input = input,
            .mode = @backingInt(program.ResizeMode.nearest),
            .output = output,
            .resized_height = side,
            .resized_width = side,
            .scale = 2,
        } });

        return output;
    }

    fn head(builder: *Builder, merged: Region) Error!Region {
        assert(merged.channels == 64);
        assert(merged.height == extent_half);

        var path = try builder.depthwise(link_of(merged, 64, relu_spatial));

        path = try builder.convolution(link_of(path, 32, relu_point));

        for (0..4) |_| {
            path = try builder.depthwise(link_of(path, 32, relu_spatial));
            path = try builder.convolution(link_of(path, 32, relu_point));
        }

        const enlarged = try builder.transposed(path);
        const logits = try builder.convolution(link_of(enlarged, class_count, flat));
        const classes = builder.carver.take(.{ .channels = class_count, .side = extent });

        const softmax: program.Flow = .{ .base = undefined, .input = logits, .output = classes };

        builder.operations.append(.{ .softmax = softmax });

        return classes;
    }

    fn transposed(builder: *Builder, input: Region) Error!Region {
        assert(input.channels == 32);
        assert(input.height == extent_half);

        const operator = try builder.next(.transpose_conv);
        const channels = input.channels;
        const shape = [4]i32{ @intCast(channels), 2, 2, @intCast(channels) };
        const source = try builder.floats(try builder.constant(operator, 1), &shape);
        const weights = builder.reserve(channels * channels * 4);

        for (0..channels) |output| {
            for (0..4) |tap| {
                for (0..channels) |channel| {
                    const from = source + (output * 4 + tap) * channels + channel;

                    builder.weights[weights + (channel * channels + output) * 4 + tap] =
                        builder.weights[from];
                }
            }
        }

        const bias = try builder.floats(try builder.constant(operator, 3), &.{@intCast(channels)});
        const output = builder.carver.take(.{ .channels = channels, .side = extent });

        builder.operations.append(.{ .convolution_transposed = .{
            .input = input,
            .kernel = .{ .groups = 1, .height = 2, .padding = 0, .stride = 2, .width = 2 },
            .output = output,
            .parameters = parameters_of(.{
                .activation = @backingInt(cpu.Activation.identity),
                .bias = bias,
                .bias_count = channels,
                .weights = weights,
                .weights_count = channels * channels * 4,
            }),
        } });

        return output;
    }
};

const Addends = struct {
    left: Region,
    right: Region,
};

const Residual = struct {
    normed: Region,
    tokens: Region,
};

const Footprint = struct {
    kernel: u32,
    stride: u32,
};

const Pair = struct {
    input: Region,
    output: Region,
};

const Encoded = struct {
    deep: Region,
    skip_128: Region,
    skip_32: Region,
    skip_64: Region,
};

const Inverted = struct {
    expansion: u32,
    output: u32,
    stride: u32,
};

const Transformer = struct {
    hidden: u32,
    layers: u32,
    width: u32,
};

const Link = struct {
    activation: tflite.Activation,
    input: Region,
    kernel: u32,
    outputs: u32,
    stride: u32,
};

const Form = enum {
    dense,
    generic,
    pointwise,
};

pub const class_count: u32 = @typeInfo(Class).@"enum".field_names.len;
pub const extent: u32 = 256;
const extent_half: u32 = @divExact(extent, 2);
pub const model_digest = "c6748b1253a99067ef71f7e26ca71096cd449baefa8f101900ea23016507e0e0";
const patch_side: u32 = 4;
const weights_floats_max: u32 = 1 << 23;
const block_first: Inverted = .{ .expansion = 96, .output = 64, .stride = 1 };
const block_second: Inverted = .{ .expansion = 384, .output = 128, .stride = 2 };
const block_third: Inverted = .{ .expansion = 768, .output = 128, .stride = 1 };
const block_fourth: Inverted = .{ .expansion = 768, .output = 256, .stride = 2 };
const block_sixth: Inverted = .{ .expansion = 1536, .output = 384, .stride = 2 };
const transformer_deep: Transformer = .{ .hidden = 384, .layers = 4, .width = 192 };
const transformer_wide: Transformer = .{ .hidden = 256, .layers = 2, .width = 128 };
const flat: Expect = .{ .activation = .none, .kernel = 1, .stride = 1 };
const flat_spatial: Expect = .{ .activation = .none, .kernel = 3, .stride = 1 };
const relu_point: Expect = .{ .activation = .relu, .kernel = 1, .stride = 1 };
const relu_spatial: Expect = .{ .activation = .relu, .kernel = 3, .stride = 1 };
const relu_stem: Expect = .{ .activation = .relu, .kernel = 3, .stride = 2 };

comptime {
    assert(class_count == 6);
    assert(extent % 16 == 0);
}

pub fn init(segmenter: *Segmenter, allocator: Allocator, model_bytes: []const u8) Error!void {
    assert(model_bytes.len > 0);
    assert(model_bytes.len <= tflite.elements_max);

    try digest_verify(model_bytes);

    const model = try allocator.create(tflite.Model);
    defer allocator.destroy(model);

    try model.parse(model_bytes);

    const weights = try allocator.alloc(f32, weights_floats_max);
    defer allocator.free(weights);

    segmenter.operations = .empty;

    var builder: Builder = .{
        .carver = .{ .offset = 0 },
        .cursor = 0,
        .model = model,
        .operations = &segmenter.operations,
        .used = 0,
        .weights = weights,
    };

    try builder.build(segmenter);

    if (builder.cursor != model.operator_count) return error.ModelMismatch;

    segmenter.activation_size = builder.carver.offset;
    segmenter.weights = try allocator.dupe(f32, weights[0..builder.used]);
    segmenter.weights_count = builder.used;
}

pub fn deinit(segmenter: *Segmenter, allocator: Allocator) void {
    assert(segmenter.weights.len > 0);
    assert(segmenter.operations.count > 0);

    allocator.free(segmenter.weights);
}

pub fn emit(segmenter: *const Segmenter, operations: *program.Program, shift: Shift) void {
    assert(segmenter.operations.count > 0);
    assert(operations.count + segmenter.operations.count <= program.operations_max);
    assert(shift.activations <= std.math.maxInt(u32) - segmenter.activation_size);

    for (segmenter.operations.slice()) |operation| {
        var moved = operation;

        relocate(&moved, shift);
        operations.append(moved);
    }
}

pub fn region_shift(region: Region, shift: Shift) Region {
    assert(region.size() > 0);
    assert(shift.activations < std.math.maxInt(u32) - region.offset);

    var result = region;

    result.offset += shift.activations;

    return result;
}

fn relocate(operation: *program.Operation, shift: Shift) void {
    assert(@backingInt(operation.*) < @typeInfo(program.Operation).@"union".field_names.len);
    assert(shift.weights < @divFloor(std.math.maxInt(u32), 2));

    switch (operation.*) {
        inline .add,
        .convolution,
        .convolution_transposed,
        .dense,
        .depthwise,
        .patch_context,
        .patch_gate,
        .patch_softmax,
        .pointwise,
        .resize,
        .softmax,
        => |*payload| fields_shift(payload, shift),
        else => unreachable,
    }
}

fn field_kind(comptime Field: type) FieldKind {
    comptime assert(@sizeOf(Field) > 0);
    comptime assert(@sizeOf(Region) > 0);

    if (Field == Region) return .region;
    if (Field == Parameters) return .parameters;
    if (Field == [program.pointwise_inputs_max]Region) return .inputs;
    if (Field == [program.dense_segments_max]program.Segment) return .segments;

    return .other;
}

fn fields_shift(payload: anytype, shift: Shift) void {
    assert(@sizeOf(@TypeOf(payload.*)) > 0);
    assert(shift.weights < @divFloor(std.math.maxInt(u32), 2));

    const Payload = @TypeOf(payload.*);

    comptime assert(@typeInfo(@TypeOf(payload)) == .pointer);
    comptime assert(@typeInfo(Payload) == .@"struct");

    inline for (@typeInfo(Payload).@"struct".field_names) |name| {
        const field = &@field(payload.*, name);

        switch (comptime field_kind(@TypeOf(field.*))) {
            .inputs => for (field) |*region| {
                region.offset += shift.activations;
            },
            .other => {},
            .parameters => {
                field.weights += shift.weights;
                field.bias += shift.weights;
            },
            .region => field.offset += shift.activations,
            .segments => for (field) |*segment| {
                segment.region.offset += shift.activations;
            },
        }
    }
}

fn link_of(input: Region, outputs: u32, expect: Expect) Link {
    assert(input.size() > 0);
    assert(outputs > 0);
    assert(expect.kernel > 0);
    assert(expect.stride > 0);

    return .{
        .activation = expect.activation,
        .input = input,
        .kernel = expect.kernel,
        .outputs = outputs,
        .stride = expect.stride,
    };
}

fn flat_context(context: Region) Region {
    assert(context.height == patch_side);
    assert(context.width == patch_side);

    return .{
        .channels = context.channels,
        .height = 1,
        .offset = context.offset,
        .width = patch_side * patch_side,
    };
}

fn depthwise_window(footprint: Footprint, channels: u32) program.Window {
    assert(channels > 0);
    assert(footprint.kernel > 0);

    var window = window_of(footprint);

    window.groups = channels;

    return window;
}

fn window_of(footprint: Footprint) program.Window {
    assert(footprint.kernel > 0);
    assert(footprint.stride > 0);

    const kernel = footprint.kernel;
    const stride = footprint.stride;
    const padding: u32 = if (stride == 1) @divFloor(kernel, 2) else 0;

    return .{ .dilation = 1, .groups = 1, .kernel = kernel, .padding = padding, .stride = stride };
}

fn form_of(link: Link) Form {
    assert(link.kernel > 0);
    assert(link.outputs > 0);

    if (link.outputs % cpu.block_channels != 0) return .generic;
    if (link.kernel == 1) return .pointwise;
    if (link.kernel != 3) return .generic;
    if (link.stride != 1) return .generic;

    return .dense;
}

fn activation_of(activation: tflite.Activation) u32 {
    assert(@backingInt(activation) >= 0);

    const result: cpu.Activation = switch (activation) {
        .none => .identity,
        .relu => .relu,
        .relu6 => .relu6,
        _ => unreachable,
    };

    return @backingInt(result);
}

fn parameters_of(parameters: Parameters) Parameters {
    assert(parameters.weights_count > 0);
    assert(parameters.bias_count > 0);

    return parameters;
}

fn pointwise_of(pair: Pair, parameters: Parameters) program.Operation {
    assert(pair.input.same_plane(pair.output.plane()));
    assert(parameters.weights_count == pair.input.channels * pair.output.channels);

    const input = pair.input;
    const output = pair.output;

    return .{ .pointwise = .{
        .base = undefined,
        .input_count = 1,
        .inputs = @splat(input),
        .output = output,
        .parameters = parameters,
        .residual = output,
        .residual_present = 0,
    } };
}

fn dense_of(pair: Pair, parameters: Parameters) program.Operation {
    assert(pair.input.same_plane(pair.output.plane()));
    assert(parameters.weights_count == 9 * pair.input.channels * pair.output.channels);

    const input = pair.input;
    const output = pair.output;

    var segments: [program.dense_segments_max]program.Segment = undefined;

    for (&segments) |*segment| segment.* = .{ .region = input, .upsampled = 0 };

    return .{ .dense = .{
        .base = undefined,
        .output = output,
        .parameters = parameters,
        .segment_count = 1,
        .segments = segments,
    } };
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
