const std = @import("std");

const fuzz = @import("../testing/fuzz.zig");
const onnx = @import("onnx.zig");
const protobuf = @import("protobuf.zig");

const assert = std.debug.assert;

pub const State = struct {
    graph: onnx.Graph,
};

const Template = struct {
    attribute: [96]u8,
    graph: [1536]u8,
    initializer: [192]u8,
    model: [2048]u8,
    node: [384]u8,
    scratch: [128]u8,
};

const Naming = struct {
    attribute: []const u8,
    operator: []const u8,
};

pub const model_bytes_max: u32 = 4096;
const split_outputs = [_][]const u8{ "s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7" };

comptime {
    assert(model_bytes_max >= @sizeOf(@FieldType(Template, "model")));
    assert(split_outputs.len == onnx.outputs_max);
}

pub fn main(state: *State, arguments: fuzz.Arguments) !void {
    assert(arguments.events_max >= 1);

    const graph = &state.graph;
    var template: Template = undefined;
    const model = try template_build(&template);
    var prng = std.Random.DefaultPrng.init(arguments.seed);
    const random = prng.random();
    var storage: [model_bytes_max]u8 = undefined;
    var event: u32 = 0;

    try graph.parse(model);

    assert(graph.node_count == 3);

    while (event < arguments.events_max) : (event += 1) {
        const input = if (random.uintLessThan(u32, 8) == 0)
            fuzz.random_bytes(random, &storage)
        else
            fuzz.mutate(random, model, &storage);

        check_parse(graph, input);
        check_reader(input);
    }

    assert(event == arguments.events_max);
}

fn check_parse(graph: *onnx.Graph, input: []const u8) void {
    assert(input.len <= model_bytes_max);

    graph_parse(graph, input) catch |err| switch (err) {
        error.InputRefused => return,
    };

    assert(graph.node_count > 0);
    assert(graph.node_count <= onnx.nodes_max);
    assert(graph.value_count <= onnx.values_max);
    assert(graph.attribute_count <= onnx.attributes_max);

    for (graph.nodes[0..graph.node_count]) |*node| {
        assert(node.attribute_first + node.attribute_count <= graph.attribute_count);

        for (node.inputs[0..node.input_count]) |value| {
            assert(value < graph.value_count);
        }

        assert(node.output_count <= onnx.outputs_max);

        for (node.outputs[0..node.output_count]) |value| {
            assert(value < graph.value_count);
        }
    }

    for (graph.tensors[0..graph.tensor_count]) |*tensor| {
        assert(tensor.rank <= onnx.rank_max);

        if (tensor.bytes.len > 0) assert(@intFromPtr(tensor.bytes.ptr) >= @intFromPtr(input.ptr));
    }
}

fn graph_parse(graph: *onnx.Graph, input: []const u8) error{InputRefused}!void {
    assert(input.len <= model_bytes_max);

    graph.parse(input) catch return error.InputRefused;
}

fn check_reader(input: []const u8) void {
    assert(input.len <= model_bytes_max);

    var reader = protobuf.Reader.init(input);
    var fields: u32 = 0;

    while (fields <= input.len) : (fields += 1) {
        const next = reader.next() catch |err| switch (err) {
            error.FieldInvalid,
            error.LengthInvalid,
            error.Truncated,
            error.VarintOverlong,
            error.WireUnsupported,
            => return,
        };

        switch (next) {
            .end => break,
            .field => |field| {
                assert(field.number > 0);
                assert(reader.offset <= input.len);
            },
        }
    }

    assert(reader.offset == input.len);
}

fn delimited_field(number: u32, bytes: []const u8) protobuf.Field {
    assert(number > 0);
    assert(bytes.len <= model_bytes_max);

    return .{ .number = number, .value = .{ .bytes = bytes } };
}

fn varint_field(number: u32, value: u64) protobuf.Field {
    assert(number > 0);
    assert(protobuf.varint_length(value) <= protobuf.varint_bytes_max);

    return .{ .number = number, .value = .{ .varint = value } };
}

fn template_build(template: *Template) ![]const u8 {
    assert(template.model.len > template.graph.len);

    var graph = protobuf.Writer.init(&template.graph);
    const naming: Naming = .{ .attribute = "kernel_shape", .operator = "Conv" };
    const convolution = try node_build(template, &naming);

    try graph.field(&delimited_field(1, convolution));

    const resize = try node_build(template, &.{ .attribute = "mode", .operator = "Resize" });

    try graph.field(&delimited_field(1, resize));
    try graph.field(&delimited_field(1, try split_build(template)));
    try graph.field(&delimited_field(5, try initializer_build(template)));

    var input = protobuf.Writer.init(&template.scratch);

    try input.field(&delimited_field(1, "x"));
    try graph.field(&delimited_field(11, input.written()));

    var model = protobuf.Writer.init(&template.model);

    try model.field(&varint_field(1, 6));
    try model.field(&delimited_field(7, graph.written()));

    var opset = protobuf.Writer.init(&template.scratch);

    try opset.field(&varint_field(2, 12));
    try model.field(&delimited_field(8, opset.written()));

    return model.written();
}

fn node_build(template: *Template, naming: *const Naming) ![]const u8 {
    assert(naming.operator.len > 0);
    assert(naming.attribute.len > 0);

    var attribute = protobuf.Writer.init(&template.attribute);

    try attribute.field(&delimited_field(1, naming.attribute));
    try attribute.field(&.{ .number = 2, .value = .{ .fixed32 = 0x3f000000 } });
    try attribute.field(&varint_field(3, 2));
    try attribute.field(&delimited_field(4, "linear"));
    try attribute.field(&delimited_field(8, &.{ 3, 3 }));

    var node = protobuf.Writer.init(&template.node);

    try node.field(&delimited_field(1, "x"));
    try node.field(&delimited_field(1, "w"));
    try node.field(&delimited_field(2, "y"));
    try node.field(&delimited_field(4, naming.operator));
    try node.field(&delimited_field(5, attribute.written()));

    return node.written();
}

fn initializer_build(template: *Template) ![]const u8 {
    assert(template.initializer.len > 64);

    var initializer = protobuf.Writer.init(&template.initializer);
    const weights: [36]u8 = @splat(0x3f);

    try initializer.field(&delimited_field(1, &.{ 1, 1, 3, 3 }));
    try initializer.field(&varint_field(2, 1));
    try initializer.field(&delimited_field(4, weights[0..8]));
    try initializer.field(&varint_field(7, 5));
    try initializer.field(&delimited_field(8, "w"));
    try initializer.field(&delimited_field(9, &weights));

    return initializer.written();
}

fn split_build(template: *Template) ![]const u8 {
    assert(template.node.len >= 64);
    assert(split_outputs.len == onnx.outputs_max);

    var node = protobuf.Writer.init(&template.node);

    try node.field(&delimited_field(1, "y"));

    for (split_outputs) |name| try node.field(&delimited_field(2, name));

    try node.field(&delimited_field(4, "Split"));

    return node.written();
}

const testing = std.testing;

test "the ONNX fuzzer survives a smoke run" {
    const state = try testing.allocator.create(State);
    defer testing.allocator.destroy(state);

    try main(state, .{ .events_max = fuzz.events_max_smoke, .seed = 0x6f6e6e78 });
}
