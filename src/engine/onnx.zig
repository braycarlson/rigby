const std = @import("std");

const protobuf = @import("protobuf.zig");

const assert = std.debug.assert;

pub const Error = protobuf.Error || error{
    AttributesExhausted,
    DimensionsExhausted,
    ExternalDataUnsupported,
    GraphEmpty,
    GraphMissing,
    InputsExhausted,
    NodesExhausted,
    OperatorUnsupported,
    OutputsExhausted,
    TensorsExhausted,
    ValuesExhausted,
};

pub const DataType = enum(i32) {
    undefined = 0,
    float = 1,
    int64 = 7,
    _,
};

pub const Operation = enum {
    add,
    average_pool,
    batch_normalization,
    cast,
    clip,
    concat,
    constant,
    constant_of_shape,
    conv,
    conv_transpose,
    div,
    einsum,
    equal,
    erf,
    expand,
    gather,
    gemm,
    global_average_pool,
    gru,
    hard_sigmoid,
    instance_normalization,
    layer_normalization,
    log,
    lp_normalization,
    lstm,
    matrix_multiply,
    mul,
    pad,
    pow,
    reduce_l2,
    reduce_mean,
    reduce_sum,
    relu,
    reshape,
    resize,
    shape,
    sigmoid,
    slice,
    softmax,
    split,
    sqrt,
    squeeze,
    sub,
    tanh,
    transpose,
    unsqueeze,
    where,
};

pub const Encoding = enum {
    float_packed,
    int64_packed,
    raw,
    small,
};

pub const Tensor = struct {
    bytes: []const u8,
    data_type: DataType,
    dims: [rank_max]i64,
    encoding: Encoding,
    rank: u8,
    small: [small_values_max]i64,
    small_count: u8,

    pub fn element_count(tensor: *const Tensor) ?u64 {
        assert(tensor.rank <= rank_max);

        var count: u64 = 1;

        for (tensor.dims[0..tensor.rank]) |dimension| {
            if (dimension < 0) return null;

            count = std.math.mul(u64, count, @intCast(dimension)) catch |err| switch (err) {
                error.Overflow => return null,
            };
        }

        assert(count > 0 or std.mem.findScalar(i64, tensor.dims[0..tensor.rank], 0) != null);

        return count;
    }
};

pub const Attribute = struct {
    float: f32,
    int: i64,
    ints: [attribute_ints_max]i64,
    ints_count: u8,
    name: []const u8,
    string: []const u8,
    tensor: ?u16,
};

pub const Node = struct {
    attribute_count: u8,
    attribute_first: u16,
    input_count: u8,
    inputs: [inputs_max]Value,
    operation: Operation,
    output_count: u8,
    outputs: [outputs_max]Value,
};

pub const Value = u16;

pub const Graph = struct {
    attribute_count: u16,
    attributes: [attributes_max]Attribute,
    input_count: u8,
    inputs: [graph_inputs_max]Value,
    node_count: u16,
    nodes: [nodes_max]Node,
    opset: i64,
    output_count: u8,
    outputs: [graph_outputs_max]Value,
    tensor_count: u16,
    tensors: [tensors_max]Tensor,
    unsupported: []const u8,
    value_count: u16,
    value_names: [values_max][]const u8,
    value_tensors: [values_max]?u16,

    pub fn parse(graph: *Graph, model: []const u8) Error!void {
        assert(model.len <= protobuf.message_bytes_max);
        assert(model.len <= model_bytes_max);

        graph.attribute_count = 0;
        graph.input_count = 0;
        graph.node_count = 0;
        graph.opset = 0;
        graph.output_count = 0;
        graph.tensor_count = 0;
        graph.unsupported = "";
        graph.value_count = 0;

        _ = try graph.value_find("");

        var reader = protobuf.Reader.init(model);
        var graph_bytes: ?[]const u8 = null;
        var fields: u64 = 0;

        while (fields <= model.len) : (fields += 1) {
            const field = switch (try reader.next()) {
                .end => break,
                .field => |field| field,
            };

            switch (field.number) {
                7 => graph_bytes = try field_bytes(field),
                8 => graph.opset = try opset_of(try field_bytes(field)),
                else => {},
            }
        }

        assert(reader.offset == model.len);

        try graph.graph_parse(graph_bytes orelse return error.GraphMissing);

        if (graph.node_count == 0) return error.GraphEmpty;
    }

    pub fn value_find(graph: *Graph, name: []const u8) Error!Value {
        assert(graph.value_count <= values_max);
        assert(name.len <= protobuf.message_bytes_max);

        if (graph.value_lookup(name)) |value| return value;
        if (graph.value_count == values_max) return error.ValuesExhausted;

        const value: Value = graph.value_count;

        graph.value_names[value] = name;
        graph.value_tensors[value] = null;
        graph.value_count += 1;

        assert(value < graph.value_count);

        return value;
    }

    pub fn value_lookup(graph: *const Graph, name: []const u8) ?Value {
        assert(graph.value_count <= values_max);
        assert(name.len <= protobuf.message_bytes_max);

        for (graph.value_names[0..graph.value_count], 0..) |existing, index| {
            if (std.mem.eql(u8, existing, name)) return @intCast(index);
        }

        return null;
    }

    pub fn attribute(graph: *const Graph, node: *const Node, name: []const u8) ?*const Attribute {
        assert(name.len > 0);
        assert(node.attribute_first + node.attribute_count <= graph.attribute_count);

        const first = node.attribute_first;

        for (graph.attributes[first .. first + node.attribute_count]) |*candidate| {
            if (std.mem.eql(u8, candidate.name, name)) return candidate;
        }

        return null;
    }

    fn graph_parse(graph: *Graph, bytes: []const u8) Error!void {
        assert(bytes.len <= protobuf.message_bytes_max);

        var reader = protobuf.Reader.init(bytes);
        var fields: u64 = 0;

        while (fields <= bytes.len) : (fields += 1) {
            const field = switch (try reader.next()) {
                .end => break,
                .field => |field| field,
            };

            switch (field.number) {
                1 => try graph.node_parse(try field_bytes(field)),
                5 => try graph.initializer_parse(try field_bytes(field)),
                11 => try graph.io_parse(try field_bytes(field), .input),
                12 => try graph.io_parse(try field_bytes(field), .output),
                else => {},
            }
        }

        assert(reader.offset == bytes.len);
    }

    fn initializer_parse(graph: *Graph, bytes: []const u8) Error!void {
        assert(bytes.len <= protobuf.message_bytes_max);

        var name: []const u8 = "";
        const index = try graph.tensor_parse(bytes, &name);
        const value = try graph.value_find(name);

        graph.value_tensors[value] = index;

        assert(index < graph.tensor_count);
    }

    fn io_parse(graph: *Graph, bytes: []const u8, direction: Direction) Error!void {
        assert(bytes.len <= protobuf.message_bytes_max);

        var reader = protobuf.Reader.init(bytes);
        var name: []const u8 = "";
        var fields: u64 = 0;

        while (fields <= bytes.len) : (fields += 1) {
            const field = switch (try reader.next()) {
                .end => break,
                .field => |field| field,
            };

            if (field.number == 1) name = try field_bytes(field);
        }

        assert(reader.offset == bytes.len);

        const value = try graph.value_find(name);

        switch (direction) {
            .input => {
                if (graph.input_count == graph_inputs_max) return error.InputsExhausted;

                graph.inputs[graph.input_count] = value;
                graph.input_count += 1;
            },
            .output => {
                if (graph.output_count == graph_outputs_max) return error.OutputsExhausted;

                graph.outputs[graph.output_count] = value;
                graph.output_count += 1;
            },
        }
    }

    fn node_parse(graph: *Graph, bytes: []const u8) Error!void {
        assert(bytes.len <= protobuf.message_bytes_max);

        if (graph.node_count == nodes_max) return error.NodesExhausted;

        const node = &graph.nodes[graph.node_count];

        node.attribute_count = 0;
        node.attribute_first = graph.attribute_count;
        node.input_count = 0;
        node.output_count = 0;

        var reader = protobuf.Reader.init(bytes);
        var operator: []const u8 = "";
        var fields: u64 = 0;

        while (fields <= bytes.len) : (fields += 1) {
            const field = switch (try reader.next()) {
                .end => break,
                .field => |field| field,
            };

            switch (field.number) {
                1 => try graph.node_input_add(node, try field_bytes(field)),
                2 => try graph.node_output_add(node, try field_bytes(field)),
                4 => operator = try field_bytes(field),
                5 => try graph.attribute_parse(node, try field_bytes(field)),
                else => {},
            }
        }

        assert(reader.offset == bytes.len);

        node.operation = operation_of(operator) orelse {
            graph.unsupported = operator;

            return error.OperatorUnsupported;
        };

        graph.node_count += 1;
    }

    fn node_input_add(graph: *Graph, node: *Node, name: []const u8) Error!void {
        assert(node.input_count <= inputs_max);
        assert(name.len <= protobuf.message_bytes_max);

        if (node.input_count == inputs_max) return error.InputsExhausted;

        node.inputs[node.input_count] = try graph.value_find(name);
        node.input_count += 1;
    }

    fn node_output_add(graph: *Graph, node: *Node, name: []const u8) Error!void {
        assert(node.output_count <= outputs_max);
        assert(name.len <= protobuf.message_bytes_max);

        if (node.output_count == outputs_max) return error.OutputsExhausted;

        node.outputs[node.output_count] = try graph.value_find(name);
        node.output_count += 1;
    }

    fn attribute_parse(graph: *Graph, node: *Node, bytes: []const u8) Error!void {
        assert(bytes.len <= protobuf.message_bytes_max);

        if (graph.attribute_count == attributes_max) return error.AttributesExhausted;
        if (node.attribute_count == std.math.maxInt(u8)) return error.AttributesExhausted;

        const entry = &graph.attributes[graph.attribute_count];

        entry.* = .{
            .float = 0,
            .int = 0,
            .ints = undefined,
            .ints_count = 0,
            .name = "",
            .string = "",
            .tensor = null,
        };

        var reader = protobuf.Reader.init(bytes);
        var fields: u64 = 0;

        while (fields <= bytes.len) : (fields += 1) {
            const field = switch (try reader.next()) {
                .end => break,
                .field => |field| field,
            };

            try graph.attribute_field(entry, field);
        }

        assert(reader.offset == bytes.len);

        graph.attribute_count += 1;
        node.attribute_count += 1;
    }

    fn attribute_field(graph: *Graph, entry: *Attribute, field: protobuf.Field) Error!void {
        assert(field.number > 0);
        assert(entry.ints_count <= attribute_ints_max);

        switch (field.number) {
            1 => entry.name = try field_bytes(field),
            2 => entry.float = @bitCast(try field_fixed32(field)),
            3 => entry.int = @bitCast(try field_varint(field)),
            4 => entry.string = try field_bytes(field),
            5 => {
                var ignored: []const u8 = "";

                entry.tensor = try graph.tensor_parse(try field_bytes(field), &ignored);
            },
            8 => try ints_append(entry, field),
            else => {},
        }
    }

    fn tensor_parse(graph: *Graph, bytes: []const u8, name: *[]const u8) Error!u16 {
        assert(bytes.len <= protobuf.message_bytes_max);

        if (graph.tensor_count == tensors_max) return error.TensorsExhausted;

        const index = graph.tensor_count;
        const tensor = &graph.tensors[index];

        tensor.* = .{
            .bytes = "",
            .data_type = .undefined,
            .dims = undefined,
            .encoding = .small,
            .rank = 0,
            .small = undefined,
            .small_count = 0,
        };

        var reader = protobuf.Reader.init(bytes);
        var fields: u64 = 0;

        while (fields <= bytes.len) : (fields += 1) {
            const field = switch (try reader.next()) {
                .end => break,
                .field => |field| field,
            };

            try tensor_field(tensor, field, name);
        }

        assert(reader.offset == bytes.len);

        graph.tensor_count += 1;

        return index;
    }
};

const Direction = enum {
    input,
    output,
};

pub const attribute_ints_max: u32 = 8;
pub const attributes_max: u32 = 2048;
pub const graph_inputs_max: u32 = 16;
pub const graph_outputs_max: u32 = 16;
pub const inputs_max: u32 = 8;
pub const model_bytes_max: u32 = 128 << 20;
pub const nodes_max: u32 = 1024;
pub const outputs_max: u32 = 8;
pub const rank_max: u32 = 8;
pub const small_values_max: u32 = 16;
pub const tensors_max: u32 = 1024;
pub const values_max: u32 = 2048;

const operation_names = [_]struct { []const u8, Operation }{
    .{ "Add", .add },
    .{ "AveragePool", .average_pool },
    .{ "BatchNormalization", .batch_normalization },
    .{ "Cast", .cast },
    .{ "Clip", .clip },
    .{ "Concat", .concat },
    .{ "Constant", .constant },
    .{ "ConstantOfShape", .constant_of_shape },
    .{ "Conv", .conv },
    .{ "ConvTranspose", .conv_transpose },
    .{ "Div", .div },
    .{ "Einsum", .einsum },
    .{ "Equal", .equal },
    .{ "Erf", .erf },
    .{ "Expand", .expand },
    .{ "Gather", .gather },
    .{ "Gemm", .gemm },
    .{ "GlobalAveragePool", .global_average_pool },
    .{ "GRU", .gru },
    .{ "HardSigmoid", .hard_sigmoid },
    .{ "InstanceNormalization", .instance_normalization },
    .{ "LayerNormalization", .layer_normalization },
    .{ "Log", .log },
    .{ "LpNormalization", .lp_normalization },
    .{ "LSTM", .lstm },
    .{ "MatMul", .matrix_multiply },
    .{ "Mul", .mul },
    .{ "Pad", .pad },
    .{ "Pow", .pow },
    .{ "ReduceL2", .reduce_l2 },
    .{ "ReduceMean", .reduce_mean },
    .{ "ReduceSum", .reduce_sum },
    .{ "Relu", .relu },
    .{ "Reshape", .reshape },
    .{ "Resize", .resize },
    .{ "Shape", .shape },
    .{ "Sigmoid", .sigmoid },
    .{ "Slice", .slice },
    .{ "Softmax", .softmax },
    .{ "Split", .split },
    .{ "Sqrt", .sqrt },
    .{ "Squeeze", .squeeze },
    .{ "Sub", .sub },
    .{ "Tanh", .tanh },
    .{ "Transpose", .transpose },
    .{ "Unsqueeze", .unsqueeze },
    .{ "Where", .where },
};

comptime {
    assert(operation_names.len == @typeInfo(Operation).@"enum".field_names.len);
    assert(values_max <= std.math.maxInt(Value));
    assert(tensors_max <= std.math.maxInt(u16));
    assert(attributes_max <= std.math.maxInt(u16));
    assert(nodes_max <= std.math.maxInt(u16));
    assert(model_bytes_max <= protobuf.message_bytes_max);
}

pub fn operation_of(name: []const u8) ?Operation {
    assert(name.len <= protobuf.message_bytes_max);

    for (operation_names) |entry| {
        if (std.mem.eql(u8, entry[0], name)) return entry[1];
    }

    return null;
}

fn tensor_field(tensor: *Tensor, field: protobuf.Field, name: *[]const u8) Error!void {
    assert(field.number > 0);
    assert(tensor.rank <= rank_max);

    switch (field.number) {
        1 => try dims_append(tensor, field),
        2 => {
            const wide: i64 = @bitCast(try field_varint(field));
            const narrowed: i32 = @truncate(wide);

            tensor.data_type = @fromBackingInt(narrowed);
        },
        4 => try values_append(tensor, field, .float_packed),
        7 => try values_append(tensor, field, .int64_packed),
        8 => name.* = try field_bytes(field),
        9 => {
            tensor.bytes = try field_bytes(field);
            tensor.encoding = .raw;
        },
        13 => return error.ExternalDataUnsupported,
        else => {},
    }
}

fn dims_append(tensor: *Tensor, field: protobuf.Field) Error!void {
    assert(field.number == 1);

    switch (field.value) {
        .varint => |value| {
            if (tensor.rank == rank_max) return error.DimensionsExhausted;

            tensor.dims[tensor.rank] = @bitCast(value);
            tensor.rank += 1;
        },
        .bytes => |bytes| {
            var reader = protobuf.Reader.init(bytes);
            var count: u32 = 0;

            while (count <= rank_max) : (count += 1) {
                if (reader.offset == bytes.len) return;
                if (tensor.rank == rank_max) return error.DimensionsExhausted;

                tensor.dims[tensor.rank] = @bitCast(try reader.varint());
                tensor.rank += 1;
            }

            return error.DimensionsExhausted;
        },
        else => return error.WireUnsupported,
    }
}

fn values_append(tensor: *Tensor, field: protobuf.Field, packed_encoding: Encoding) Error!void {
    assert(field.number == 4 or field.number == 7);
    assert(packed_encoding != .raw);

    const value: i64 = switch (field.value) {
        .bytes => |bytes| {
            tensor.bytes = bytes;
            tensor.encoding = packed_encoding;

            return;
        },
        .varint => |raw| @bitCast(raw),
        .fixed32 => |raw| raw,
        else => return error.WireUnsupported,
    };

    if (tensor.small_count == small_values_max) return error.DimensionsExhausted;

    tensor.small[tensor.small_count] = value;
    tensor.small_count += 1;
    tensor.encoding = .small;

    assert(tensor.small_count <= small_values_max);
}

fn ints_append(entry: *Attribute, field: protobuf.Field) Error!void {
    assert(field.number == 8);

    switch (field.value) {
        .varint => |value| {
            if (entry.ints_count == attribute_ints_max) return error.AttributesExhausted;

            entry.ints[entry.ints_count] = @bitCast(value);
            entry.ints_count += 1;
        },
        .bytes => |bytes| {
            var reader = protobuf.Reader.init(bytes);
            var count: u32 = 0;

            while (count <= attribute_ints_max) : (count += 1) {
                if (reader.offset == bytes.len) return;
                if (entry.ints_count == attribute_ints_max) return error.AttributesExhausted;

                entry.ints[entry.ints_count] = @bitCast(try reader.varint());
                entry.ints_count += 1;
            }

            return error.AttributesExhausted;
        },
        else => return error.WireUnsupported,
    }
}

fn opset_of(bytes: []const u8) Error!i64 {
    assert(bytes.len <= protobuf.message_bytes_max);

    var reader = protobuf.Reader.init(bytes);
    var domain: []const u8 = "";
    var version: i64 = 0;
    var fields: u64 = 0;

    while (fields <= bytes.len) : (fields += 1) {
        const field = switch (try reader.next()) {
            .end => break,
            .field => |field| field,
        };

        switch (field.number) {
            1 => domain = try field_bytes(field),
            2 => version = @bitCast(try field_varint(field)),
            else => {},
        }
    }

    assert(reader.offset == bytes.len);

    if (domain.len > 0) return 0;

    return version;
}

fn field_bytes(field: protobuf.Field) Error![]const u8 {
    assert(field.number > 0);
    assert(field.number <= protobuf.field_number_max);

    return switch (field.value) {
        .bytes => |bytes| bytes,
        else => error.WireUnsupported,
    };
}

fn field_varint(field: protobuf.Field) Error!u64 {
    assert(field.number > 0);
    assert(field.number <= protobuf.field_number_max);

    return switch (field.value) {
        .varint => |value| value,
        else => error.WireUnsupported,
    };
}

fn field_fixed32(field: protobuf.Field) Error!u32 {
    assert(field.number > 0);
    assert(field.number <= protobuf.field_number_max);

    return switch (field.value) {
        .fixed32 => |value| value,
        else => error.WireUnsupported,
    };
}

const testing = std.testing;

const Sample = struct {
    attribute: [64]u8,
    graph: [512]u8,
    initializer: [128]u8,
    input: [16]u8,
    model: [768]u8,
    node: [192]u8,
    opset: [16]u8,
    output: [16]u8,
};

const Parts = struct {
    initializer: []const u8,
    node: []const u8,
};

const split_outputs = [_][]const u8{ "y", "b", "c", "d", "e", "f", "g", "h", "i" };

comptime {
    assert(split_outputs.len == outputs_max + 1);
}

fn delimited_field(number: u32, bytes: []const u8) protobuf.Field {
    assert(number > 0);
    assert(bytes.len <= protobuf.message_bytes_max);

    return .{ .number = number, .value = .{ .bytes = bytes } };
}

fn varint_field(number: u32, value: u64) protobuf.Field {
    assert(number > 0);
    assert(protobuf.varint_length(value) <= protobuf.varint_bytes_max);

    return .{ .number = number, .value = .{ .varint = value } };
}

fn sample_build(sample: *Sample, operator: []const u8) ![]const u8 {
    assert(operator.len > 0);
    assert(operator.len <= 32);

    var attribute = protobuf.Writer.init(&sample.attribute);

    try attribute.field(&delimited_field(1, "kernel_shape"));
    try attribute.field(&varint_field(8, 3));
    try attribute.field(&varint_field(8, 3));

    var node = protobuf.Writer.init(&sample.node);

    try node.field(&delimited_field(1, "x"));
    try node.field(&delimited_field(1, "w"));
    try node.field(&delimited_field(2, "y"));
    try node.field(&delimited_field(4, operator));
    try node.field(&delimited_field(5, attribute.written()));

    var initializer = protobuf.Writer.init(&sample.initializer);
    const weights: [36]u8 = @splat(0);

    for ([_]u64{ 1, 1, 3, 3 }) |dimension| {
        try initializer.field(&varint_field(1, dimension));
    }

    try initializer.field(&varint_field(2, 1));
    try initializer.field(&delimited_field(8, "w"));
    try initializer.field(&delimited_field(9, &weights));

    return sample_finish(
        sample,
        &.{ .initializer = initializer.written(), .node = node.written() },
    );
}

fn sample_finish(sample: *Sample, parts: *const Parts) ![]const u8 {
    assert(parts.node.len > 0);
    assert(parts.initializer.len > 0);

    var input = protobuf.Writer.init(&sample.input);
    var output = protobuf.Writer.init(&sample.output);

    try input.field(&delimited_field(1, "x"));
    try output.field(&delimited_field(1, "y"));

    var graph = protobuf.Writer.init(&sample.graph);

    try graph.field(&delimited_field(1, parts.node));
    try graph.field(&delimited_field(5, parts.initializer));
    try graph.field(&delimited_field(11, input.written()));
    try graph.field(&delimited_field(12, output.written()));

    var opset = protobuf.Writer.init(&sample.opset);

    try opset.field(&varint_field(2, 12));

    var model = protobuf.Writer.init(&sample.model);

    try model.field(&varint_field(1, 6));
    try model.field(&delimited_field(7, graph.written()));
    try model.field(&delimited_field(8, opset.written()));

    return model.written();
}

fn split_build(sample: *Sample, count: u32) ![]const u8 {
    assert(count > 0);
    assert(count <= split_outputs.len);

    var node = protobuf.Writer.init(&sample.node);

    try node.field(&delimited_field(1, "x"));

    for (split_outputs[0..count]) |name| try node.field(&delimited_field(2, name));

    try node.field(&delimited_field(4, "Split"));

    var initializer = protobuf.Writer.init(&sample.initializer);
    const weights: [4]u8 = @splat(0);

    try initializer.field(&varint_field(1, 1));
    try initializer.field(&varint_field(2, 1));
    try initializer.field(&delimited_field(8, "w"));
    try initializer.field(&delimited_field(9, &weights));

    return sample_finish(
        sample,
        &.{ .initializer = initializer.written(), .node = node.written() },
    );
}

test "a node keeps outputs_max outputs in order and refuses one more" {
    const graph = try testing.allocator.create(Graph);
    defer testing.allocator.destroy(graph);

    var fits: Sample = undefined;

    try graph.parse(try split_build(&fits, outputs_max));

    const node = &graph.nodes[0];
    const last = node.outputs[outputs_max - 1];

    try testing.expectEqual(Operation.split, node.operation);
    try testing.expectEqual(outputs_max, node.output_count);
    try testing.expectEqualStrings("y", graph.value_names[node.outputs[0]]);
    try testing.expectEqualStrings("h", graph.value_names[last]);

    var overflows: Sample = undefined;
    const overflow = graph.parse(try split_build(&overflows, outputs_max + 1));

    try testing.expectError(error.OutputsExhausted, overflow);
}

test "a hand-encoded model parses into its node, attribute, and initializer" {
    var sample: Sample = undefined;
    const model = try sample_build(&sample, "Conv");
    const graph = try testing.allocator.create(Graph);
    defer testing.allocator.destroy(graph);

    try graph.parse(model);

    try testing.expectEqual(@as(i64, 12), graph.opset);
    try testing.expectEqual(@as(u16, 1), graph.node_count);
    try testing.expectEqual(Operation.conv, graph.nodes[0].operation);
    try testing.expectEqual(@as(u8, 2), graph.nodes[0].input_count);

    const kernel = graph.attribute(&graph.nodes[0], "kernel_shape").?;

    try testing.expectEqualSlices(i64, &.{ 3, 3 }, kernel.ints[0..kernel.ints_count]);
    try testing.expect(graph.attribute(&graph.nodes[0], "strides") == null);

    const weight = graph.value_tensors[graph.nodes[0].inputs[1]].?;
    const tensor = &graph.tensors[weight];

    try testing.expectEqual(DataType.float, tensor.data_type);
    try testing.expectEqual(Encoding.raw, tensor.encoding);
    try testing.expectEqual(@as(?u64, 9), tensor.element_count());
    try testing.expectEqualStrings("x", graph.value_names[graph.inputs[0]]);
    try testing.expectEqualStrings("y", graph.value_names[graph.outputs[0]]);
}

test "an operator outside the supported set names itself" {
    var sample: Sample = undefined;
    const model = try sample_build(&sample, "NonMaxSuppression");
    const graph = try testing.allocator.create(Graph);
    defer testing.allocator.destroy(graph);

    const result = graph.parse(model);

    try testing.expectError(error.OperatorUnsupported, result);
    try testing.expectEqualStrings("NonMaxSuppression", graph.unsupported);
}

test "a model without a graph is rejected" {
    var storage: [16]u8 = undefined;
    var writer = protobuf.Writer.init(&storage);

    try writer.field(&varint_field(1, 6));

    const graph = try testing.allocator.create(Graph);
    defer testing.allocator.destroy(graph);

    try testing.expectError(error.GraphMissing, graph.parse(writer.written()));
}

test "an overflowing tensor shape has no element count" {
    var tensor: Tensor = undefined;

    tensor.rank = 3;
    tensor.dims[0] = 1 << 40;
    tensor.dims[1] = 1 << 40;
    tensor.dims[2] = 2;

    try testing.expectEqual(@as(?u64, null), tensor.element_count());

    tensor.dims[1] = -1;

    try testing.expectEqual(@as(?u64, null), tensor.element_count());
}

test "every operator name maps to one operation and every operation has one name" {
    var seen: std.EnumSet(Operation) = .empty;

    for (operation_names) |entry| {
        try testing.expectEqual(entry[1], operation_of(entry[0]).?);
        try testing.expect(!seen.contains(entry[1]));

        seen.insert(entry[1]);
    }

    try testing.expectEqual(@typeInfo(Operation).@"enum".field_names.len, seen.count());
    try testing.expectEqual(@as(?Operation, null), operation_of("erf"));
    try testing.expectEqual(Operation.layer_normalization, operation_of("LayerNormalization").?);
}
