const std = @import("std");

const flatbuffers = @import("flatbuffers.zig");
const fuzz = @import("../testing/fuzz.zig");
const tflite = @import("tflite.zig");

const Field = flatbuffers.Field;
const Writer = flatbuffers.Writer;
const assert = std.debug.assert;

const Code = struct {
    builtin: tflite.Builtin,
};

pub const State = struct {
    model: tflite.Model,
};

const TensorEntry = struct {
    buffer: u32,
    element: tflite.Element,
    name: []const u8,
    shape: []const i32,
};

const OperatorEntry = struct {
    code: u32,
    inputs: []const i32,
    options: bool,
    outputs: []const i32,
};

const codes = [_]Code{
    .{ .builtin = .dequantize },
    .{ .builtin = .convolution },
};

const tensor_entries = [_]TensorEntry{
    .{ .buffer = 0, .element = .float32, .name = "input", .shape = &.{ 1, 4, 4, 1 } },
    .{ .buffer = 1, .element = .float16, .name = "half", .shape = &.{ 1, 1, 1, 1 } },
    .{ .buffer = 0, .element = .float32, .name = "kernel", .shape = &.{ 1, 1, 1, 1 } },
    .{ .buffer = 2, .element = .float32, .name = "bias", .shape = &.{1} },
    .{ .buffer = 0, .element = .float32, .name = "output", .shape = &.{ 1, 4, 4, 1 } },
};

const operator_entries = [_]OperatorEntry{
    .{ .code = 0, .inputs = &.{1}, .options = false, .outputs = &.{2} },
    .{ .code = 1, .inputs = &.{ 0, 2, 3 }, .options = true, .outputs = &.{4} },
};

const buffer_payloads = [_][]const u8{
    "",
    &.{ 0x00, 0x38 },
    &.{ 0x00, 0x00, 0x80, 0x3f },
};

const buffer_fields = [_]?Field{
    Field.reference,
    .{ .size = 8, .value = 0 },
    .{ .size = 8, .value = 0 },
};

pub const template_bytes_max: u32 = 2048;
const constant_elements_max: u32 = 64;

comptime {
    assert(codes.len < tflite.codes_max);
    assert(tensor_entries.len < tflite.tensors_max);
    assert(buffer_payloads.len < tflite.buffers_max);
}

pub fn main(state: *State, arguments: fuzz.Arguments) !void {
    assert(arguments.events_max >= 1);

    const model = &state.model;
    var template: [template_bytes_max]u8 = undefined;
    var storage: [template_bytes_max]u8 = undefined;
    const bytes = try template_build(&template);
    var prng = std.Random.DefaultPrng.init(arguments.seed);
    const random = prng.random();
    var event: u32 = 0;

    try model.parse(bytes);

    assert(model.operator_count == operator_entries.len);

    while (event < arguments.events_max) : (event += 1) {
        const input = if (random.uintLessThan(u32, 8) == 0)
            fuzz.random_bytes(random, &storage)
        else
            fuzz.mutate(random, bytes, &storage);

        check_parse(model, input);
    }

    assert(event == arguments.events_max);
}

fn check_parse(model: *tflite.Model, input: []const u8) void {
    assert(input.len <= template_bytes_max);

    model_parse(model, input) catch |err| switch (err) {
        error.InputRefused => return,
    };

    assert(model.code_count <= tflite.codes_max);
    assert(model.tensor_count <= tflite.tensors_max);
    assert(model.operator_count <= tflite.operators_max);

    for (model.tensors[0..model.tensor_count], 0..) |*tensor, index| {
        assert(tensor.buffer < model.buffer_count);
        assert(tensor.element_count() <= tflite.elements_max);

        if (model.producer(@intCast(index))) |operator| assert(operator < model.operator_count);
    }

    for (model.operators[0..model.operator_count]) |*operator| {
        assert(operator.code < model.code_count);

        for (operator.inputs[0..operator.input_count]) |tensor| {
            assert(tensor < @as(i64, model.tensor_count));
        }
    }

    for (model.buffers[0..model.buffer_count]) |buffer| {
        if (buffer.len > 0) assert(@intFromPtr(buffer.ptr) >= @intFromPtr(input.ptr));
    }

    check_constants(model);
}

fn model_parse(model: *tflite.Model, input: []const u8) error{InputRefused}!void {
    assert(input.len <= template_bytes_max);

    model.parse(input) catch return error.InputRefused;
}

fn check_constants(model: *const tflite.Model) void {
    assert(model.tensor_count <= tflite.tensors_max);
    assert(constant_elements_max > 0);

    var values: [constant_elements_max]f32 = undefined;

    for (model.tensors[0..model.tensor_count], 0..) |*tensor, index| {
        const count = tensor.element_count();

        if (count > constant_elements_max) continue;

        model.floats(@intCast(index), values[0..count]) catch |err| switch (err) {
            error.ConstantMissing, error.ShapeInvalid => continue,
        };

        for (values[0..count]) |value| assert(std.math.isFinite(value));
    }
}

pub fn template_build(storage: []u8) ![]const u8 {
    assert(storage.len >= template_bytes_max);
    assert(codes.len > 0);

    var writer = Writer.init(storage);
    const start = try writer.header(tflite.identifier);

    const model = try writer.table(&.{
        .{ .size = 4, .value = tflite.schema_version },
        Field.reference,
        Field.reference,
        Field.reference,
        Field.reference,
    });

    writer.link(.{ .source = start, .target = model.position });
    writer.link(.{ .source = model.field(1), .target = try codes_build(&writer) });
    writer.link(.{ .source = model.field(3), .target = try writer.vector(u8, "template") });
    writer.link(.{ .source = model.field(4), .target = try buffers_build(&writer) });

    const subgraphs = try writer.offsets(1);

    writer.link(.{ .source = model.field(2), .target = subgraphs.position });
    writer.link(.{ .source = subgraphs.element(0), .target = try subgraph_build(&writer) });

    return writer.written();
}

fn codes_build(writer: *Writer) !u32 {
    assert(codes.len > 0);
    assert(writer.length > 0);

    const vector = try writer.offsets(codes.len);

    for (codes, 0..) |code, index| {
        const value: u64 = @intCast(@backingInt(code.builtin));

        const table = try writer.table(&.{
            .{ .size = 1, .value = value },
            null,
            .{ .size = 4, .value = 1 },
            .{ .size = 4, .value = value },
        });

        writer.link(.{ .source = vector.element(@intCast(index)), .target = table.position });
    }

    return vector.position;
}

fn buffers_build(writer: *Writer) !u32 {
    assert(buffer_payloads.len > 0);
    assert(writer.length > 0);

    const vector = try writer.offsets(buffer_payloads.len);

    for (buffer_payloads, 0..) |payload, index| {
        const fields: []const ?Field = if (payload.len == 0) &.{} else &buffer_fields;
        const table = try writer.table(fields);

        writer.link(.{ .source = vector.element(@intCast(index)), .target = table.position });

        if (payload.len > 0) {
            writer.link(.{ .source = table.field(0), .target = try writer.vector(u8, payload) });
        }
    }

    return vector.position;
}

fn subgraph_build(writer: *Writer) !u32 {
    assert(tensor_entries.len > 0);
    assert(operator_entries.len > 0);

    const subgraph = try writer.table(&.{
        Field.reference,
        Field.reference,
        Field.reference,
        Field.reference,
    });

    const tensors = try writer.offsets(tensor_entries.len);

    for (tensor_entries, 0..) |entry, index| {
        const tensor = try tensor_build(writer, &entry);

        writer.link(.{ .source = tensors.element(@intCast(index)), .target = tensor });
    }

    const operators = try writer.offsets(operator_entries.len);

    for (operator_entries, 0..) |entry, index| {
        const operator = try operator_build(writer, &entry);

        writer.link(.{ .source = operators.element(@intCast(index)), .target = operator });
    }

    writer.link(.{ .source = subgraph.field(0), .target = tensors.position });
    writer.link(.{ .source = subgraph.field(1), .target = try writer.vector(i32, &.{0}) });
    writer.link(.{ .source = subgraph.field(2), .target = try writer.vector(i32, &.{4}) });
    writer.link(.{ .source = subgraph.field(3), .target = operators.position });

    return subgraph.position;
}

fn tensor_build(writer: *Writer, entry: *const TensorEntry) !u32 {
    assert(entry.shape.len <= tflite.rank_max);
    assert(entry.name.len > 0);

    const element_value: u64 = @intCast(@as(u8, @bitCast(@backingInt(entry.element))));

    const table = try writer.table(&.{
        Field.reference,
        .{ .size = 1, .value = element_value },
        .{ .size = 4, .value = entry.buffer },
        Field.reference,
    });

    writer.link(.{ .source = table.field(0), .target = try writer.vector(i32, entry.shape) });
    writer.link(.{ .source = table.field(3), .target = try writer.vector(u8, entry.name) });

    return table.position;
}

fn operator_build(writer: *Writer, entry: *const OperatorEntry) !u32 {
    assert(entry.inputs.len <= tflite.inputs_max);
    assert(entry.outputs.len <= tflite.outputs_max);

    const kind: u64 = if (entry.options) 1 else 0;

    const table = try writer.table(&.{
        .{ .size = 4, .value = entry.code },
        Field.reference,
        Field.reference,
        .{ .size = 1, .value = kind },
        if (entry.options) Field.reference else null,
    });

    writer.link(.{ .source = table.field(1), .target = try writer.vector(i32, entry.inputs) });
    writer.link(.{ .source = table.field(2), .target = try writer.vector(i32, entry.outputs) });

    if (entry.options) {
        const options = try writer.table(&.{
            .{ .size = 1, .value = 1 },
            .{ .size = 4, .value = 1 },
            .{ .size = 4, .value = 2 },
            .{ .size = 1, .value = 1 },
        });

        writer.link(.{ .source = table.field(4), .target = options.position });
    }

    return table.position;
}

const testing = std.testing;

test "the template parses into its codes, tensors, operators, and constants" {
    const model = try testing.allocator.create(tflite.Model);
    defer testing.allocator.destroy(model);

    var storage: [template_bytes_max]u8 = undefined;

    try model.parse(try template_build(&storage));

    try testing.expectEqualStrings("template", model.description);
    try testing.expectEqual(@as(u32, 2), model.code_count);
    try testing.expectEqual(tflite.Builtin.convolution, model.builtin(&model.operators[1]));
    try testing.expectEqual(@as(u32, 5), model.tensor_count);
    try testing.expectEqual(@as(u32, 16), model.tensors[4].element_count());
    try testing.expectEqualStrings("kernel", model.tensors[2].name);
    try testing.expectEqual(@as(?u32, 0), model.producer(2));
    try testing.expectEqual(@as(?u32, null), model.producer(0));
    try testing.expectEqual(@as(u32, 0), model.inputs[0]);
    try testing.expectEqual(@as(u32, 4), model.outputs[0]);

    const window = model.operators[1].options.window;

    try testing.expectEqual(tflite.Padding.valid, window.padding);
    try testing.expectEqual(@as(i32, 2), window.stride_height);
    try testing.expectEqual(@as(i32, 1), window.stride_width);
    try testing.expectEqual(tflite.Activation.relu, window.activation);
    try testing.expectEqual(@as(i32, 1), window.dilation_height);

    var kernel: [1]f32 = undefined;
    var bias: [1]f32 = undefined;

    try model.floats(2, &kernel);
    try model.floats(3, &bias);

    try testing.expectEqual(@as(f32, 0.5), kernel[0]);
    try testing.expectEqual(@as(f32, 1), bias[0]);

    var wrong: [2]f32 = undefined;
    var input: [16]f32 = undefined;

    try testing.expectError(error.ShapeInvalid, model.floats(2, &wrong));
    try testing.expectError(error.ConstantMissing, model.floats(0, &input));
}

test "the TFLite fuzzer survives a smoke run" {
    const state = try testing.allocator.create(State);
    defer testing.allocator.destroy(state);

    try main(state, .{ .events_max = fuzz.events_max_smoke, .seed = 0x74666c74 });
}
