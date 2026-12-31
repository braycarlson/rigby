const std = @import("std");

const cpu = @import("cpu.zig");
const program = @import("program.zig");
const tflite = @import("tflite.zig");

const Allocator = std.mem.Allocator;
const Region = program.Region;
const assert = std.debug.assert;

const Network = @This();

activation_size: u32,
operations: program.Program,
weights: []f32,
weights_used: u32,

pub const Error = tflite.Error || error{
    ModelMismatch,
    ModelUnknown,
    OutOfMemory,
};

pub const Shape = struct {
    channels: u32,
    height: u32,
    width: u32,
};

pub const Range = struct {
    count: u32,
    first: u32,
};

pub const Rectifier = enum {
    identity,
    prelu,
    relu,
};

pub const Convolution = struct {
    activation: tflite.Activation = .none,
    channels_input: u32,
    channels_output: u32,
    extent: u32,
    kernel: u32,
    padding: tflite.Padding,
    stride: u32,

    fn columns(specification: *const Convolution) u32 {
        assert(specification.kernel > 0);
        assert(specification.channels_input > 0);

        return specification.channels_input * specification.kernel * specification.kernel;
    }
};

pub const Projection = struct {
    parameters: program.Parameters,
    slopes: u32,
};

pub const Binder = struct {
    convolutions: u32,
    model: *const tflite.Model,
    normalizations: u32,
    rectifiers: u32,
    scratch: []f32,

    pub fn init(model: *const tflite.Model, scratch: []f32) Binder {
        assert(model.operator_count > 0);
        assert(scratch.len > 0);

        return .{
            .convolutions = 0,
            .model = model,
            .normalizations = 0,
            .rectifiers = 0,
            .scratch = scratch,
        };
    }

    pub fn finish(binder: *Binder) Error!void {
        assert(binder.convolutions <= binder.model.operator_count);
        assert(binder.rectifiers <= binder.model.operator_count);

        if (binder.next(&.{ .cursor = .convolutions, .kinds = &convolution_kinds }) != null) {
            return error.ModelMismatch;
        }

        if (binder.next(&.{ .cursor = .normalizations, .kinds = &normalization_kinds }) != null) {
            return error.ModelMismatch;
        }

        if (binder.next(&.{ .cursor = .rectifiers, .kinds = &rectifier_kinds }) != null) {
            return error.ModelMismatch;
        }
    }

    fn next(binder: *Binder, search: *const Search) ?*const tflite.Operator {
        assert(search.kinds.len > 0);
        assert(binder.model.operator_count <= tflite.operators_max);

        const model = binder.model;

        const cursor = switch (search.cursor) {
            .convolutions => &binder.convolutions,
            .normalizations => &binder.normalizations,
            .rectifiers => &binder.rectifiers,
        };

        while (cursor.* < model.operator_count) {
            const operator = &model.operators[cursor.*];

            cursor.* += 1;

            for (search.kinds) |kind| {
                if (model.builtin(operator) == kind) return operator;
            }
        }

        return null;
    }
};

const Cursor = enum {
    convolutions,
    normalizations,
    rectifiers,
};

const Search = struct {
    cursor: Cursor,
    kinds: []const tflite.Builtin,
};

pub const Pointwise = struct {
    activation: tflite.Activation,
    channels_input: u32,
    channels_output: u32,
    plane: program.Plane,
};

pub const Normalization = struct {
    epsilon: f32,
    gamma: u32,
};

pub const Edge = struct {
    consumer: *const tflite.Operator,
    kind: tflite.Builtin,
};

pub const Ending = struct {
    kind: tflite.Builtin,
    output: u32,
};

const Consumer = struct {
    first: u32,
    kind: tflite.Builtin,
    producer: *const tflite.Operator,
};

pub const Slopes = struct {
    channels: u32,
    offset: u32,
    rectifier: Rectifier,
};

pub const Link = struct {
    input: Region,
    output: Region,
    projection: Network.Projection,
    residual: ?Region,
};

pub const Filter = struct {
    input: Region,
    output: Region,
    parameters: program.Parameters,
};

pub const Dense = struct {
    activation: tflite.Activation,
    channels_input: u32,
    channels_output: u32,
};

pub const Count = struct {
    channels: u32,
    columns: u32,
};

const Expected = struct {
    activation: tflite.Activation,
    padding: tflite.Padding,
    stride: u32,
};

const convolution_kinds = [_]tflite.Builtin{ .convolution, .depthwise };
const normalization_kinds = [_]tflite.Builtin{.rsqrt};
const rectifier_kinds = [_]tflite.Builtin{ .prelu, .relu };

pub fn init(network: *Network, allocator: Allocator, weights_capacity: u32) Error!void {
    assert(weights_capacity > 0);
    assert(weights_capacity <= tflite.elements_max);

    network.weights = try allocator.alloc(f32, weights_capacity);

    @memset(network.weights, 0);

    network.activation_size = 0;
    network.operations = .empty;
    network.weights_used = 0;
}

pub fn deinit(network: *Network, allocator: Allocator) void {
    assert(network.weights.len > 0);
    assert(network.weights_used <= network.weights.len);

    allocator.free(network.weights);
}

pub fn executable(network: *const Network) program.Executable {
    assert(network.activation_size > 0);
    assert(network.weights_used <= network.weights.len);

    return .{
        .activation_size = network.activation_size,
        .frames = null,
        .operations = network.operations.slice(),
        .weights = network.weights,
    };
}

pub fn carve(network: *Network, shape: Shape) Region {
    assert(shape.channels > 0);
    assert(shape.channels <= program.channels_max);

    const region: Region = .{
        .channels = shape.channels,
        .height = shape.height,
        .offset = network.activation_size,
        .width = shape.width,
    };

    network.activation_size += region.size();

    assert(network.activation_size > region.offset);

    return region;
}

pub fn sub_region(container: Region, shape: Shape) Region {
    assert(shape.channels * shape.height * shape.width <= container.size());
    assert(shape.channels > 0);
    assert(shape.width > 0);

    return .{
        .channels = shape.channels,
        .height = shape.height,
        .offset = container.offset,
        .width = shape.width,
    };
}

pub fn emit(network: *Network, operation: program.Operation) void {
    assert(network.operations.count < program.operations_max);
    assert(@backingInt(operation) < @typeInfo(program.Operation).@"union".field_names.len);

    network.operations.append(operation);
}

pub fn range_since(network: *const Network, first: u32) Range {
    assert(first < network.operations.count);
    assert(network.operations.count <= program.operations_max);

    return .{ .count = network.operations.count - first, .first = first };
}

pub fn slice(network: *const Network, range: Range) []const program.Operation {
    assert(range.count > 0);
    assert(range.first + range.count <= network.operations.count);

    return network.operations.operations[range.first..][0..range.count];
}

pub fn convolution(
    network: *Network,
    binder: *Binder,
    specification: *const Convolution,
) Error!Projection {
    assert(specification.channels_output > 0);
    assert(specification.stride > 0);

    const operator = binder.next(&.{ .cursor = .convolutions, .kinds = &convolution_kinds }) orelse
        return error.ModelMismatch;

    if (binder.model.builtin(operator) != .convolution) return error.ModelMismatch;

    try window_verify(binder.model, operator, specification);

    const kernel = specification.kernel;
    const columns = specification.columns();
    const rows = cpu.rectified_rows(specification.channels_output);
    const weights = network.reserve(rows * columns);
    const bias = network.reserve(rows);

    assert(specification.channels_output * columns <= binder.scratch.len);

    const source = binder.scratch[0 .. specification.channels_output * columns];

    try binder.model.floats(try tensor_index(operator, 1), source);

    const area = kernel * kernel;

    for (0..specification.channels_output) |output| {
        for (0..area) |tap| {
            const from = (output * area + tap) * specification.channels_input;

            for (source[from..][0..specification.channels_input], 0..) |value, input| {
                network.weights[weights + output * columns + input * area + tap] = value;
            }
        }
    }

    const biases = network.weights[bias..][0..specification.channels_output];

    try binder.model.floats(try tensor_index(operator, 2), biases);

    return .{
        .parameters = .{
            .activation = activation_of(specification.activation),
            .bias = bias,
            .bias_count = rows,
            .weights = weights,
            .weights_count = rows * columns,
        },
        .slopes = network.reserve(rows),
    };
}

pub fn pointwise(network: *Network, binder: *Binder, specification: Pointwise) Error!Projection {
    assert(specification.channels_input > 0);
    assert(specification.channels_output > 0);

    const operator = binder.next(&.{ .cursor = .convolutions, .kinds = &convolution_kinds }) orelse
        return error.ModelMismatch;

    if (binder.model.builtin(operator) != .convolution) return error.ModelMismatch;

    try pointwise_verify(binder.model, operator, &specification);

    const channels = specification.channels_output;
    const columns = specification.channels_input;
    const rows = cpu.rectified_rows(channels);
    const weights = network.reserve(rows * columns);
    const bias = network.reserve(rows);
    const slopes = network.reserve(rows);
    const kernel = network.weights[weights..][0 .. channels * columns];

    try binder.model.floats(try tensor_index(operator, 1), kernel);
    try binder.model.floats(try tensor_index(operator, 2), network.weights[bias..][0..channels]);

    const slope: f32 = switch (specification.activation) {
        .none => 1,
        .relu => 0,
        .relu6, _ => unreachable,
    };

    @memset(network.weights[slopes..][0..rows], slope);

    return .{
        .parameters = .{
            .activation = @backingInt(cpu.Activation.identity),
            .bias = bias,
            .bias_count = rows,
            .weights = weights,
            .weights_count = rows * columns,
        },
        .slopes = slopes,
    };
}

pub fn layer_norm(network: *Network, binder: *Binder, channels: u32) Error!Normalization {
    assert(channels > 0);
    assert(channels <= program.channels_max);

    const model = binder.model;

    const root = binder.next(&.{ .cursor = .normalizations, .kinds = &normalization_kinds }) orelse
        return error.ModelMismatch;

    const sum = try producer_of(model, .{ .consumer = root, .kind = .add });
    const variance = try producer_of(model, .{ .consumer = sum, .kind = .mean });

    _ = try producer_of(model, .{ .consumer = variance, .kind = .squared_difference });

    const product = consumer_find(model, .{
        .first = binder.normalizations,
        .kind = .mul,
        .producer = root,
    }) orelse return error.ModelMismatch;

    var epsilon: [1]f32 = undefined;

    try binder.model.floats(try tensor_index(sum, 1), &epsilon);

    if (epsilon[0] <= 0) return error.ModelMismatch;

    const gamma = network.reserve(channels);
    const scales = try tensor_index(product, 1);

    try tensor_shape_verify(model, scales, &.{@intCast(channels)});
    try binder.model.floats(scales, network.weights[gamma..][0..channels]);

    return .{ .epsilon = epsilon[0], .gamma = gamma };
}

pub fn output_producer(model: *const tflite.Model, ending: Ending) Error!*const tflite.Operator {
    assert(ending.output < model.output_count);
    assert(model.output_count <= tflite.graph_outputs_max);

    const index = model.producer(model.outputs[ending.output]) orelse
        return error.ModelMismatch;

    const result = &model.operators[index];

    if (model.builtin(result) != ending.kind) return error.ModelMismatch;

    return result;
}

pub fn producer_of(model: *const tflite.Model, edge: Edge) Error!*const tflite.Operator {
    assert(edge.consumer.code < model.code_count);
    assert(model.operator_count <= tflite.operators_max);

    const index = model.producer(try tensor_index(edge.consumer, 0)) orelse
        return error.ModelMismatch;

    const result = &model.operators[index];

    if (model.builtin(result) != edge.kind) return error.ModelMismatch;

    return result;
}

fn consumer_find(model: *const tflite.Model, consumer: Consumer) ?*const tflite.Operator {
    assert(consumer.first <= model.operator_count);
    assert(consumer.producer.output_count == 1);

    const tensor = consumer.producer.output(0);

    for (model.operators[consumer.first..model.operator_count]) |*operator| {
        if (model.builtin(operator) != consumer.kind) continue;
        if (operator.input_count == 0) continue;
        if (operator.input(0) == tensor) return operator;
    }

    return null;
}

pub fn depthwise(
    network: *Network,
    binder: *Binder,
    specification: *const Convolution,
) Error!program.Parameters {
    assert(specification.channels_input == specification.channels_output);
    assert(specification.kernel % 2 == 1);

    const operator = binder.next(&.{ .cursor = .convolutions, .kinds = &convolution_kinds }) orelse
        return error.ModelMismatch;

    if (binder.model.builtin(operator) != .depthwise) return error.ModelMismatch;

    try window_verify(binder.model, operator, specification);

    const channels = specification.channels_output;
    const area = specification.kernel * specification.kernel;
    const weights = network.reserve(channels * area);
    const bias = network.reserve(channels);
    const source = binder.scratch[0 .. channels * area];

    try binder.model.floats(try tensor_index(operator, 1), source);
    try binder.model.floats(try tensor_index(operator, 2), network.weights[bias..][0..channels]);

    for (0..area) |tap| {
        for (0..channels) |channel| {
            network.weights[weights + channel * area + tap] = source[tap * channels + channel];
        }
    }

    return .{
        .activation = activation_of(specification.activation),
        .bias = bias,
        .bias_count = channels,
        .weights = weights,
        .weights_count = channels * area,
    };
}

pub fn slopes_bind(network: *Network, binder: *Binder, slopes: Slopes) Error!void {
    assert(slopes.channels > 0);
    assert(slopes.offset + slopes.channels <= network.weights_used);

    const values = network.weights[slopes.offset..][0..slopes.channels];

    if (slopes.rectifier == .identity) {
        @memset(values, 1);

        return;
    }

    const operator = binder.next(&.{ .cursor = .rectifiers, .kinds = &rectifier_kinds }) orelse
        return error.ModelMismatch;

    switch (binder.model.builtin(operator)) {
        .relu => {
            if (slopes.rectifier != .relu) return error.ModelMismatch;

            @memset(values, 0);
        },
        .prelu => {
            if (slopes.rectifier != .prelu) return error.ModelMismatch;

            const alpha = try tensor_index(operator, 1);
            const expected = [_]i32{ 1, 1, @intCast(slopes.channels) };

            if (!binder.model.tensors[alpha].shape_equals(&expected)) return error.ModelMismatch;

            try binder.model.floats(alpha, values);
        },
        else => return error.ModelMismatch,
    }
}

pub fn rectified_of(link: Link) program.Rectified {
    assert(link.input.same_plane(link.output.plane()));
    assert(link.projection.parameters.weights_count > 0);
    assert(link.projection.parameters.activation == @backingInt(cpu.Activation.identity));

    return .{
        .base = undefined,
        .input = link.input,
        .output = link.output,
        .parameters = link.projection.parameters,
        .residual = link.residual orelse link.output,
        .residual_present = @intFromBool(link.residual != null),
        .slopes = link.projection.slopes,
    };
}

pub fn pointwise_of(link: Link) program.Pointwise {
    assert(link.input.same_plane(link.output.plane()));
    assert(link.projection.parameters.weights_count == link.output.channels * link.input.channels);

    var result: program.Pointwise = .{
        .base = undefined,
        .input_count = 1,
        .inputs = undefined,
        .output = link.output,
        .parameters = link.projection.parameters,
        .residual = link.residual orelse link.output,
        .residual_present = @intFromBool(link.residual != null),
    };

    result.inputs[0] = link.input;

    return result;
}

pub fn depthwise_of(filter: Filter) program.Convolution {
    assert(filter.input.channels == filter.output.channels);
    assert(filter.input.same_plane(filter.output.plane()));

    const area = @divExact(filter.parameters.weights_count, filter.input.channels);
    const kernel: u32 = std.math.sqrt(area);

    assert(kernel * kernel == area);
    assert(kernel % 2 == 1);

    return .{
        .base = undefined,
        .input = filter.input,
        .output = filter.output,
        .parameters = filter.parameters,
        .window = .{
            .dilation = 1,
            .groups = filter.input.channels,
            .kernel = kernel,
            .padding = @divExact(kernel - 1, 2),
            .stride = 1,
        },
    };
}

pub fn fully_connected(
    network: *Network,
    model: *const tflite.Model,
    operator: *const tflite.Operator,
    dense: Dense,
) Error!program.Parameters {
    assert(dense.channels_input > 0);
    assert(dense.channels_output > 0);

    if (model.builtin(operator) != .fully_connected) return error.ModelMismatch;
    if (operator.output_count != 1) return error.ModelMismatch;
    if (operator.output(0) < 0) return error.ModelMismatch;

    const activation: tflite.Activation = switch (operator.options) {
        .activation => |value| value,
        .none => .none,
        .other, .window => return error.ModelMismatch,
    };

    if (activation != dense.activation) return error.ModelMismatch;

    const input: i32 = @intCast(dense.channels_input);
    const output: i32 = @intCast(dense.channels_output);
    const kernel = try tensor_index(operator, 1);
    const biases = try tensor_index(operator, 2);

    try tensor_shape_verify(model, kernel, &.{ output, input });
    try tensor_shape_verify(model, biases, &.{output});
    try tensor_shape_verify(model, @intCast(operator.output(0)), &.{ 1, output });

    const count = dense.channels_output * dense.channels_input;
    const weights = network.reserve(count);
    const bias = network.reserve(dense.channels_output);

    try model.floats(kernel, network.weights[weights..][0..count]);
    try model.floats(biases, network.weights[bias..][0..dense.channels_output]);

    return .{
        .activation = activation_of(dense.activation),
        .bias = bias,
        .bias_count = dense.channels_output,
        .weights = weights,
        .weights_count = count,
    };
}

pub fn constant_bind(network: *Network, model: *const tflite.Model, tensor: u32) Error!u32 {
    assert(tensor < model.tensor_count);
    assert(network.weights_used <= network.weights.len);

    const count = model.tensors[tensor].element_count();

    if (count == 0) return error.ModelMismatch;

    const offset = network.reserve(count);

    try model.floats(tensor, network.weights[offset..][0..count]);

    return offset;
}

pub fn layer_of(weights: []const f32, parameters: program.Parameters) cpu.Layer {
    assert(parameters.weights + parameters.weights_count <= weights.len);
    assert(parameters.bias + parameters.bias_count <= weights.len);

    return .{
        .activation = @fromBackingInt(parameters.activation),
        .bias = weights[parameters.bias..][0..parameters.bias_count],
        .weights = weights[parameters.weights..][0..parameters.weights_count],
    };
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

pub fn projection_count(count: Count) u32 {
    assert(count.columns > 0);
    assert(count.channels > 0);

    const rows = cpu.rectified_rows(count.channels);
    const total = rows * count.columns + 2 * rows;

    assert(total > count.columns);

    return total;
}

pub fn digest_verify(model: []const u8, digest: *const [64]u8) Error!void {
    assert(model.len <= std.math.maxInt(u32));
    assert(std.mem.findNone(u8, digest, "0123456789abcdef") == null);
    assert(digest.len == 64);

    var hash: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;
    const hash_options: std.crypto.hash.sha2.Sha256.Options = .{};

    std.crypto.hash.sha2.Sha256.hash(model, &hash, hash_options);

    const hex = std.fmt.bytesToHex(hash, .lower);

    if (!std.mem.eql(u8, &hex, digest)) return error.ModelUnknown;
}

pub fn tensor_shape_verify(
    model: *const tflite.Model,
    tensor: u32,
    expected: []const i32,
) Error!void {
    assert(tensor < model.tensor_count);
    assert(expected.len > 0);

    if (!model.tensors[tensor].shape_equals(expected)) return error.ModelMismatch;
}

fn reserve(network: *Network, count: u32) u32 {
    assert(count > 0);
    assert(network.weights_used + count <= network.weights.len);

    const offset = network.weights_used;

    network.weights_used += count;

    return offset;
}

fn tensor_index(operator: *const tflite.Operator, input: u32) Error!u32 {
    assert(input < tflite.inputs_max);
    assert(operator.input_count <= tflite.inputs_max);

    if (input >= operator.input_count) return error.ModelMismatch;

    const tensor = operator.input(input);

    if (tensor < 0) return error.ModelMismatch;

    const index: u32 = @intCast(tensor);

    assert(index < tflite.tensors_max);

    return index;
}

fn options_verify(operator: *const tflite.Operator, expected: Expected) Error!tflite.Window {
    assert(expected.stride > 0);
    assert(operator.output_count <= tflite.outputs_max);

    const window = switch (operator.options) {
        .window => |value| value,
        else => return error.ModelMismatch,
    };

    const stride: i32 = @intCast(expected.stride);

    if (window.activation != expected.activation) return error.ModelMismatch;
    if (window.dilation_height != 1) return error.ModelMismatch;
    if (window.dilation_width != 1) return error.ModelMismatch;
    if (window.padding != expected.padding) return error.ModelMismatch;
    if (window.stride_height != stride) return error.ModelMismatch;
    if (window.stride_width != stride) return error.ModelMismatch;
    if (operator.output_count != 1) return error.ModelMismatch;
    if (operator.output(0) < 0) return error.ModelMismatch;

    return window;
}

fn pointwise_verify(
    model: *const tflite.Model,
    operator: *const tflite.Operator,
    specification: *const Pointwise,
) Error!void {
    assert(operator.code < model.code_count);
    assert(specification.plane.height > 0);

    _ = try options_verify(operator, .{
        .activation = specification.activation,
        .padding = .valid,
        .stride = 1,
    });

    const input: i32 = @intCast(specification.channels_input);
    const output: i32 = @intCast(specification.channels_output);
    const height: i32 = @intCast(specification.plane.height);
    const width: i32 = @intCast(specification.plane.width);

    try tensor_shape_verify(model, try tensor_index(operator, 0), &.{ 1, height, width, input });
    try tensor_shape_verify(model, try tensor_index(operator, 1), &.{ output, 1, 1, input });
    try tensor_shape_verify(model, try tensor_index(operator, 2), &.{output});
    try tensor_shape_verify(model, @intCast(operator.output(0)), &.{ 1, height, width, output });
}

fn window_verify(
    model: *const tflite.Model,
    operator: *const tflite.Operator,
    specification: *const Convolution,
) Error!void {
    assert(operator.code < model.code_count);
    assert(specification.kernel > 0);

    const window = try options_verify(operator, .{
        .activation = specification.activation,
        .padding = specification.padding,
        .stride = specification.stride,
    });

    const kernel: i32 = @intCast(specification.kernel);
    const input: i32 = @intCast(specification.channels_input);
    const output: i32 = @intCast(specification.channels_output);
    const extent: i32 = @intCast(specification.extent);
    const depthwise_kind = model.builtin(operator) == .depthwise;
    const weights_depthwise = [_]i32{ 1, kernel, kernel, output };
    const weights_dense = [_]i32{ output, kernel, kernel, input };
    const weights: []const i32 = if (depthwise_kind) &weights_depthwise else &weights_dense;

    if (window.multiplier != 1) {
        if (depthwise_kind) return error.ModelMismatch;
    }

    try tensor_shape_verify(model, try tensor_index(operator, 1), weights);
    try tensor_shape_verify(model, try tensor_index(operator, 2), &.{output});
    try tensor_shape_verify(model, @intCast(operator.output(0)), &.{ 1, extent, extent, output });
}
