const std = @import("std");

const flatbuffers = @import("flatbuffers.zig");

const assert = std.debug.assert;

pub const ConstantError = error{
    ConstantMissing,
    ShapeInvalid,
};

pub const Error = flatbuffers.Error || error{
    BuffersExhausted,
    CodesExhausted,
    ConstantMissing,
    ExternalDataUnsupported,
    IdentifierMismatch,
    InputsExhausted,
    OperatorsExhausted,
    OutputsExhausted,
    RankUnsupported,
    ReferenceInvalid,
    ShapeInvalid,
    SubgraphsUnsupported,
    TensorsExhausted,
    VersionUnsupported,
};

pub const Builtin = enum(i32) {
    add = 0,
    concatenation = 2,
    convolution = 3,
    depthwise = 4,
    dequantize = 6,
    fully_connected = 9,
    logistic = 14,
    pool_max = 17,
    mul = 18,
    relu = 19,
    reshape = 22,
    resize_bilinear = 23,
    softmax = 25,
    pad = 34,
    transpose = 39,
    mean = 40,
    sub = 41,
    div = 42,
    strided_slice = 45,
    prelu = 54,
    transpose_conv = 67,
    sum = 74,
    sqrt = 75,
    rsqrt = 76,
    resize_nearest_neighbor = 97,
    squared_difference = 99,
    _,
};

pub const Element = enum(i8) {
    float32 = 0,
    float16 = 1,
    int32 = 2,
    _,
};

pub const Padding = enum(i8) {
    same = 0,
    valid = 1,
    _,
};

pub const Activation = enum(i8) {
    none = 0,
    relu = 1,
    relu6 = 3,
    _,
};

pub const Code = struct {
    builtin: Builtin,
    custom: bool,
    version: i32,
};

pub const Tensor = struct {
    buffer: u32,
    element: Element,
    name: []const u8,
    rank: u8,
    shape: [rank_max]i32,

    pub fn element_count(tensor: *const Tensor) u32 {
        assert(tensor.rank <= rank_max);

        var count: u32 = 1;

        for (tensor.shape[0..tensor.rank]) |dimension| {
            assert(dimension >= 0);

            count *= @intCast(dimension);
        }

        assert(count <= elements_max);

        return count;
    }

    pub fn shape_equals(tensor: *const Tensor, expected: []const i32) bool {
        assert(expected.len <= rank_max);
        assert(tensor.rank <= rank_max);

        return std.mem.eql(i32, tensor.shape[0..tensor.rank], expected);
    }
};

pub const Window = struct {
    activation: Activation,
    dilation_height: i32,
    dilation_width: i32,
    filter_height: i32,
    filter_width: i32,
    multiplier: i32,
    padding: Padding,
    stride_height: i32,
    stride_width: i32,
};

pub const Options = union(enum) {
    activation: Activation,
    none,
    other: u8,
    window: Window,
};

pub const Operator = struct {
    code: u16,
    input_count: u8,
    inputs: [inputs_max]i32,
    options: Options,
    output_count: u8,
    outputs: [outputs_max]i32,

    pub fn input(operator: *const Operator, index: u32) i32 {
        assert(index < operator.input_count);
        assert(operator.input_count <= inputs_max);

        return operator.inputs[index];
    }

    pub fn output(operator: *const Operator, index: u32) i32 {
        assert(index < operator.output_count);
        assert(operator.output_count <= outputs_max);

        return operator.outputs[index];
    }
};

pub const Model = struct {
    buffer_count: u32,
    buffers: [buffers_max][]const u8,
    code_count: u32,
    codes: [codes_max]Code,
    description: []const u8,
    input_count: u32,
    inputs: [graph_inputs_max]u32,
    operator_count: u32,
    operators: [operators_max]Operator,
    output_count: u32,
    outputs: [graph_outputs_max]u32,
    producers: [tensors_max]u16,
    tensor_count: u32,
    tensors: [tensors_max]Tensor,

    pub fn parse(model: *Model, bytes: []const u8) Error!void {
        assert(bytes.len <= flatbuffers.buffer_bytes_max);

        model.buffer_count = 0;
        model.code_count = 0;
        model.description = "";
        model.input_count = 0;
        model.operator_count = 0;
        model.output_count = 0;
        model.tensor_count = 0;

        if (!flatbuffers.identifier_matches(bytes, identifier)) return error.IdentifierMismatch;

        const root = try flatbuffers.root(bytes);

        if (try root.scalar(u32, 0, 0) != schema_version) return error.VersionUnsupported;

        model.description = try root.string(3);

        try model.codes_parse(&root);
        try model.buffers_parse(&root);

        const subgraphs = try root.vector(u32, 2);

        if (subgraphs.count != 1) return error.SubgraphsUnsupported;

        const subgraph = try subgraphs.table(0);

        try model.tensors_parse(&subgraph);
        try model.operators_parse(&subgraph);
        try model.graph_ends_parse(&subgraph);

        assert(model.tensor_count <= tensors_max);
        assert(model.operator_count <= operators_max);
    }

    pub fn builtin(model: *const Model, operator: *const Operator) Builtin {
        assert(operator.code < model.code_count);
        assert(model.code_count <= codes_max);

        return model.codes[operator.code].builtin;
    }

    pub fn producer(model: *const Model, tensor: u32) ?u32 {
        assert(tensor < model.tensor_count);
        assert(model.operator_count <= operators_max);

        const operator = model.producers[tensor];

        if (operator == producer_none) return null;

        assert(operator < model.operator_count);

        return operator;
    }

    pub fn floats(model: *const Model, tensor: u32, target: []f32) ConstantError!void {
        assert(tensor < model.tensor_count);
        assert(target.len <= elements_max);

        if (model.tensors[tensor].element_count() != target.len) return error.ShapeInvalid;

        const source = &model.tensors[try model.constant_source(tensor)];
        const bytes = model.buffers[source.buffer];

        switch (source.element) {
            .float32 => {
                if (bytes.len != target.len * 4) return error.ConstantMissing;

                for (target, 0..) |*value, index| {
                    const bits = std.mem.readInt(u32, bytes[index * 4 ..][0..4], .little);

                    value.* = @bitCast(bits);
                }
            },
            .float16 => {
                if (bytes.len != target.len * 2) return error.ConstantMissing;

                for (target, 0..) |*value, index| {
                    const bits = std.mem.readInt(u16, bytes[index * 2 ..][0..2], .little);
                    const half: f16 = @bitCast(bits);

                    value.* = half;
                }
            },
            else => return error.ConstantMissing,
        }

        for (target) |value| {
            if (!std.math.isFinite(value)) return error.ConstantMissing;
        }
    }

    fn constant_source(model: *const Model, tensor: u32) error{ConstantMissing}!u32 {
        assert(tensor < model.tensor_count);
        assert(model.tensors[tensor].buffer < model.buffer_count);

        if (model.buffers[model.tensors[tensor].buffer].len > 0) return tensor;

        const index = model.producer(tensor) orelse return error.ConstantMissing;
        const operator = &model.operators[index];

        if (model.builtin(operator) != .dequantize) return error.ConstantMissing;
        if (operator.input_count != 1) return error.ConstantMissing;

        const source = operator.input(0);

        if (source < 0) return error.ConstantMissing;

        const source_index: u32 = @intCast(source);

        if (model.buffers[model.tensors[source_index].buffer].len == 0) {
            return error.ConstantMissing;
        }

        assert(source_index < model.tensor_count);

        return source_index;
    }

    fn codes_parse(model: *Model, root: *const flatbuffers.Table) Error!void {
        assert(model.code_count == 0);
        assert(root.size >= 4);

        const codes = try root.vector(u32, 1);

        if (codes.count > codes_max) return error.CodesExhausted;

        for (0..codes.count) |index| {
            const entry = try codes.table(@intCast(index));
            const deprecated: i32 = try entry.scalar(i8, 0, 0);
            const current = try entry.scalar(i32, 3, 0);

            model.codes[index] = .{
                .builtin = @fromBackingInt(@max(deprecated, current)),
                .custom = entry.present(1),
                .version = try entry.scalar(i32, 2, 1),
            };
        }

        model.code_count = codes.count;
    }

    fn buffers_parse(model: *Model, root: *const flatbuffers.Table) Error!void {
        assert(model.buffer_count == 0);
        assert(root.size >= 4);

        const buffers = try root.vector(u32, 4);

        if (buffers.count > buffers_max) return error.BuffersExhausted;

        for (0..buffers.count) |index| {
            const entry = try buffers.table(@intCast(index));
            const data = try entry.vector(u8, 0);

            if (try entry.scalar(u64, 1, 0) > 1) return error.ExternalDataUnsupported;
            if (try entry.scalar(u64, 2, 0) > 0) return error.ExternalDataUnsupported;

            model.buffers[index] = data.raw();
        }

        model.buffer_count = buffers.count;
    }

    fn tensors_parse(model: *Model, subgraph: *const flatbuffers.Table) Error!void {
        assert(model.tensor_count == 0);
        assert(model.buffer_count <= buffers_max);

        const tensors = try subgraph.vector(u32, 0);

        if (tensors.count > tensors_max) return error.TensorsExhausted;

        for (0..tensors.count) |index| {
            const entry = try tensors.table(@intCast(index));
            const tensor = &model.tensors[index];
            const shape = try entry.vector(i32, 0);

            if (shape.count > rank_max) return error.RankUnsupported;

            tensor.buffer = try entry.scalar(u32, 2, 0);
            tensor.element = @fromBackingInt(try entry.scalar(i8, 1, 0));
            tensor.name = try entry.string(3);
            tensor.rank = @intCast(shape.count);

            if (tensor.buffer >= model.buffer_count) return error.ReferenceInvalid;

            try shape_parse(tensor, &shape);

            model.producers[index] = producer_none;
        }

        model.tensor_count = tensors.count;
    }

    fn operators_parse(model: *Model, subgraph: *const flatbuffers.Table) Error!void {
        assert(model.operator_count == 0);
        assert(model.tensor_count <= tensors_max);

        const operators = try subgraph.vector(u32, 3);

        if (operators.count > operators_max) return error.OperatorsExhausted;

        for (0..operators.count) |index| {
            const entry = try operators.table(@intCast(index));
            const operator = &model.operators[index];
            const code = try entry.scalar(u32, 0, 0);

            if (code >= model.code_count) return error.ReferenceInvalid;

            operator.code = @intCast(code);
            operator.options = try options_parse(&entry);

            try model.references_parse(&entry, operator);

            for (operator.outputs[0..operator.output_count]) |tensor| {
                if (tensor < 0) return error.ReferenceInvalid;

                model.producers[@intCast(tensor)] = @intCast(index);
            }
        }

        model.operator_count = operators.count;
    }

    fn references_parse(
        model: *const Model,
        entry: *const flatbuffers.Table,
        operator: *Operator,
    ) Error!void {
        assert(model.tensor_count <= tensors_max);
        assert(entry.size >= 4);

        const inputs = try entry.vector(i32, 1);
        const outputs = try entry.vector(i32, 2);

        if (inputs.count > inputs_max) return error.InputsExhausted;
        if (outputs.count > outputs_max) return error.OutputsExhausted;

        operator.input_count = @intCast(inputs.count);
        operator.output_count = @intCast(outputs.count);

        for (0..inputs.count) |index| {
            operator.inputs[index] = try model.reference(&inputs, @intCast(index));
        }

        for (0..outputs.count) |index| {
            operator.outputs[index] = try model.reference(&outputs, @intCast(index));
        }
    }

    fn reference(model: *const Model, vector: *const flatbuffers.Vector, index: u32) Error!i32 {
        assert(index < vector.count);
        assert(model.tensor_count <= tensors_max);

        const tensor = vector.scalar(i32, index);

        if (tensor == -1) return tensor;
        if (tensor < 0) return error.ReferenceInvalid;
        if (tensor >= model.tensor_count) return error.ReferenceInvalid;

        return tensor;
    }

    fn graph_ends_parse(model: *Model, subgraph: *const flatbuffers.Table) Error!void {
        assert(model.input_count == 0);
        assert(model.output_count == 0);

        const inputs = try subgraph.vector(i32, 1);
        const outputs = try subgraph.vector(i32, 2);

        if (inputs.count > graph_inputs_max) return error.InputsExhausted;
        if (outputs.count > graph_outputs_max) return error.OutputsExhausted;

        for (0..inputs.count) |index| {
            const tensor = try model.reference(&inputs, @intCast(index));

            if (tensor < 0) return error.ReferenceInvalid;

            model.inputs[index] = @intCast(tensor);
        }

        for (0..outputs.count) |index| {
            const tensor = try model.reference(&outputs, @intCast(index));

            if (tensor < 0) return error.ReferenceInvalid;

            model.outputs[index] = @intCast(tensor);
        }

        model.input_count = inputs.count;
        model.output_count = outputs.count;
    }
};

pub const buffers_max: u32 = 1024;
pub const codes_max: u32 = 32;
pub const elements_max: u32 = 1 << 26;
pub const graph_inputs_max: u32 = 8;
pub const graph_outputs_max: u32 = 8;
pub const identifier = "TFL3";
pub const inputs_max: u32 = 4;
pub const operators_max: u32 = 512;
pub const outputs_max: u32 = 3;
pub const rank_max: u32 = 4;
pub const schema_version: u32 = 3;
pub const tensors_max: u32 = 1024;
const producer_none: u16 = std.math.maxInt(u16);
const option_add: u8 = 11;
const option_concatenation: u8 = 10;
const option_convolution: u8 = 1;
const option_depthwise: u8 = 2;
const option_fully_connected: u8 = 8;
const option_pool: u8 = 5;

comptime {
    assert(operators_max < producer_none);
    assert(tensors_max <= std.math.maxInt(i32));
    assert(identifier.len == 4);
}

fn shape_parse(tensor: *Tensor, shape: *const flatbuffers.Vector) Error!void {
    assert(shape.count <= rank_max);
    assert(shape.element_size == 4);

    var count: u64 = 1;

    for (0..shape.count) |index| {
        const dimension = shape.scalar(i32, @intCast(index));

        if (dimension < 0) return error.ShapeInvalid;

        count *= @intCast(dimension);

        if (count > elements_max) return error.ShapeInvalid;

        tensor.shape[index] = dimension;
    }

    assert(count <= elements_max);
}

fn options_parse(entry: *const flatbuffers.Table) Error!Options {
    assert(entry.size >= 4);
    assert(entry.vtable_size >= 4);

    const kind = try entry.scalar(u8, 3, 0);

    if (kind == 0) return .none;

    const table = try entry.child(4);

    const result: Options = switch (kind) {
        option_convolution => .{ .window = try convolution_parse(&table) },
        option_depthwise => .{ .window = try depthwise_parse(&table) },
        option_pool => .{ .window = try pool_parse(&table) },
        option_add => .{ .activation = @fromBackingInt(try table.scalar(i8, 0, 0)) },
        option_concatenation => .{ .activation = @fromBackingInt(try table.scalar(i8, 1, 0)) },
        option_fully_connected => .{ .activation = @fromBackingInt(try table.scalar(i8, 0, 0)) },
        else => .{ .other = kind },
    };

    return result;
}

fn convolution_parse(table: *const flatbuffers.Table) Error!Window {
    assert(table.size >= 4);
    assert(table.vtable_size >= 4);

    return .{
        .activation = @fromBackingInt(try table.scalar(i8, 3, 0)),
        .dilation_height = try table.scalar(i32, 5, 1),
        .dilation_width = try table.scalar(i32, 4, 1),
        .filter_height = 0,
        .filter_width = 0,
        .multiplier = 1,
        .padding = @fromBackingInt(try table.scalar(i8, 0, 0)),
        .stride_height = try table.scalar(i32, 2, 0),
        .stride_width = try table.scalar(i32, 1, 0),
    };
}

fn depthwise_parse(table: *const flatbuffers.Table) Error!Window {
    assert(table.size >= 4);
    assert(table.vtable_size >= 4);

    return .{
        .activation = @fromBackingInt(try table.scalar(i8, 4, 0)),
        .dilation_height = try table.scalar(i32, 6, 1),
        .dilation_width = try table.scalar(i32, 5, 1),
        .filter_height = 0,
        .filter_width = 0,
        .multiplier = try table.scalar(i32, 3, 0),
        .padding = @fromBackingInt(try table.scalar(i8, 0, 0)),
        .stride_height = try table.scalar(i32, 2, 0),
        .stride_width = try table.scalar(i32, 1, 0),
    };
}

fn pool_parse(table: *const flatbuffers.Table) Error!Window {
    assert(table.size >= 4);
    assert(table.vtable_size >= 4);

    return .{
        .activation = @fromBackingInt(try table.scalar(i8, 5, 0)),
        .dilation_height = 1,
        .dilation_width = 1,
        .filter_height = try table.scalar(i32, 4, 0),
        .filter_width = try table.scalar(i32, 3, 0),
        .multiplier = 1,
        .padding = @fromBackingInt(try table.scalar(i8, 0, 0)),
        .stride_height = try table.scalar(i32, 2, 0),
        .stride_width = try table.scalar(i32, 1, 0),
    };
}

const testing = std.testing;

test "a buffer without the TFLite identifier is refused" {
    const model = try testing.allocator.create(Model);
    defer testing.allocator.destroy(model);

    const bytes = [_]u8{ 8, 0, 0, 0, 'T', 'F', 'L', '2', 0, 0, 0, 0 };

    try testing.expectError(error.IdentifierMismatch, model.parse(&bytes));
    try testing.expectError(error.IdentifierMismatch, model.parse(bytes[0..6]));
}
