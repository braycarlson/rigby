const std = @import("std");

const engine = @import("../../engine.zig");

const cpu = engine.cpu;
const onnx = engine.onnx;
const program = engine.program;

const Allocator = std.mem.Allocator;
const Region = program.Region;
const assert = std.debug.assert;

const Network = @This();

activation_size: u32,
layers: [layer_count]program.Parameters,
programs: [file_count]program.Program,
regions: Regions,
weights: []f32,

pub const Error = onnx.Error || ReadError || error{
    ModelMismatch,
    ModelUnknown,
};

const ReadError = Allocator.Error || std.Io.Dir.OpenError || std.Io.Dir.ReadFileAllocError;

pub const Options = struct {
    directory: []const u8,
    io: std.Io,
};

pub const File = enum(u8) {
    encoder = 0,
    erb_decoder = 1,
    df_decoder = 2,
};

pub const Regions = struct {
    coefficients: Region,
    embedding: Region,
    erb_pathway: [erb_levels]Region,
    gains: Region,
    input_erb: Region,
    input_spectrum: Region,
    snr: Region,
    spectrum_pathway: Region,
};

const Kind = enum {
    convolution,
    convolution_transposed,
    einsum,
    gru,
    matrix,
};

const Specification = struct {
    activation: cpu.Activation,
    bias: bool,
    groups: u32,
    input: u32,
    kernel_height: u32,
    kernel_width: u32,
    kind: Kind,
    output: u32,
    padding: u32,
    stride: u32,

    fn weight_count(specification: *const Specification) u32 {
        assert(specification.groups > 0);
        assert(specification.input % specification.groups == 0);

        const kernel_area = specification.kernel_height * specification.kernel_width;

        const count = switch (specification.kind) {
            .convolution, .convolution_transposed => specification.output * kernel_area *
                @divExact(specification.input, specification.groups),
            .einsum => @divExact(specification.input * specification.output, specification.groups),
            .gru => 3 * specification.output * (specification.input + specification.output),
            .matrix => specification.input * specification.output,
        };

        assert(count > 0);

        return count;
    }

    fn bias_count(specification: *const Specification) u32 {
        assert(specification.output > 0);
        assert(specification.groups > 0);

        const per_output: u32 = if (specification.kind == .gru) 6 else 1;
        const result: u32 = if (specification.bias) per_output * specification.output else 0;

        assert(result <= 6 * specification.output);

        return result;
    }

    fn kernel(specification: *const Specification) program.Kernel {
        assert(specification.kernel_height > 0);
        assert(specification.stride > 0);

        return .{
            .groups = specification.groups,
            .height = specification.kernel_height,
            .padding = specification.padding,
            .stride = specification.stride,
            .width = specification.kernel_width,
        };
    }
};

const Convolution = struct {
    activation: cpu.Activation,
    bias: bool,
    groups: u32,
    height: u32,
    input: u32,
    output: u32,
    padding: u32,
    stride: u32,
    width: u32,
};

const Einsum = struct {
    activation: cpu.Activation,
    groups: u32,
    input: u32,
    output: u32,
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

        return region;
    }
};

const Shape = struct {
    channels: u32,
    height: u32,
    width: u32,
};

const Flow = struct {
    input: Region,
    output: Region,
};

const Connection = struct {
    input: Region,
    output: Region,
    residual: ?Region,
};

const Builder = struct {
    carver: Carver,
    cursor: u32,
    gates: Region,
    network: *Network,
    planes: Region,
    target: *program.Program,

    fn take(builder: *Builder, shape: Shape) Region {
        assert(shape.channels > 0);
        assert(builder.carver.offset > 0);

        return builder.carver.take(shape);
    }

    fn layer(builder: *Builder, kind: Kind) program.Parameters {
        assert(builder.cursor < layer_count);
        assert(specifications[builder.cursor].kind == kind);

        const parameters = builder.network.layers[builder.cursor];

        builder.cursor += 1;

        return parameters;
    }

    fn skip(builder: *Builder, kind: Kind) void {
        assert(builder.cursor < layer_count);
        assert(specifications[builder.cursor].kind == kind);

        builder.cursor += 1;
    }

    fn emit(builder: *Builder, operation: program.Operation) void {
        assert(builder.target.count < program.operations_max);
        assert(builder.cursor <= layer_count);
        assert(@backingInt(operation) < @typeInfo(program.Operation).@"union".field_names.len);

        builder.target.append(operation);
    }

    fn scratch(builder: *const Builder, shape: Shape) Region {
        assert(shape.channels * shape.height * shape.width <= builder.planes.size());
        assert(shape.channels > 0);

        return .{
            .channels = shape.channels,
            .height = shape.height,
            .offset = builder.planes.offset,
            .width = shape.width,
        };
    }

    fn causal(builder: *Builder, connection: Connection) void {
        if (connection.residual) |region| assert(region.size() == connection.output.size());

        assert(connection.input.disjoint(connection.output.range()));

        const specification = &specifications[builder.cursor];
        const kernel = specification.kernel();

        assert(connection.input.channels == specification.input);
        assert(connection.output.channels == specification.output);
        assert(connection.input.height == kernel.height + connection.output.height - 1);
        assert(connection.input.width + 2 * kernel.padding >= kernel.width);

        builder.emit(.{ .convolution_causal = .{
            .input = connection.input,
            .kernel = kernel,
            .output = connection.output,
            .parameters = builder.layer(.convolution),
            .residual = connection.residual orelse connection.output,
            .residual_present = @intFromBool(connection.residual != null),
        } });
    }

    fn pointwise(builder: *Builder, flow: Flow) void {
        const specification = &specifications[builder.cursor];

        assert(specification.kernel_width == 1);
        assert(specification.groups == 1);
        assert(flow.input.same_plane(flow.output.plane()));

        var operation: program.Pointwise = .{
            .base = undefined,
            .input_count = 1,
            .inputs = undefined,
            .output = flow.output,
            .parameters = builder.layer(.convolution),
            .residual = flow.output,
            .residual_present = 0,
        };

        operation.inputs[0] = flow.input;
        builder.emit(.{ .pointwise = operation });
    }

    fn separable(builder: *Builder, flow: Flow) void {
        const stride = specifications[builder.cursor].stride;

        assert(flow.input.channels == channels);
        assert(flow.output.width * stride == flow.input.width);

        const shape: Shape = .{ .channels = channels, .height = 1, .width = flow.output.width };
        const filtered = builder.scratch(shape);

        builder.causal(.{ .input = flow.input, .output = filtered, .residual = null });
        builder.pointwise(.{ .input = filtered, .output = flow.output });
    }

    fn transposed(builder: *Builder, flow: Flow) void {
        const specification = &specifications[builder.cursor];

        assert(flow.input.channels == specification.input);
        assert(flow.output.width == flow.input.width * specification.stride);

        builder.emit(.{ .convolution_transposed = .{
            .input = flow.input,
            .kernel = specification.kernel(),
            .output = flow.output,
            .parameters = builder.layer(.convolution_transposed),
        } });
    }

    fn linear(builder: *Builder, connection: Connection) void {
        const specification = &specifications[builder.cursor];
        const kind = specification.kind;

        assert(connection.input.size() == specification.input);
        assert(connection.output.size() == specification.output);

        builder.emit(.{ .linear_grouped = .{
            .groups = specification.groups,
            .input = connection.input,
            .output = connection.output,
            .parameters = builder.layer(kind),
            .residual = connection.residual orelse connection.output,
            .residual_present = @intFromBool(connection.residual != null),
        } });
    }

    fn recurrent(builder: *Builder, flow: Flow) void {
        const specification = &specifications[builder.cursor];

        assert(flow.input.size() == specification.input);
        assert(flow.output.size() == specification.output);

        builder.emit(.{ .gru = .{
            .hidden = flow.output,
            .input = flow.input,
            .parameters = builder.layer(.gru),
            .scratch = builder.gates,
        } });
    }

    fn transpose(builder: *Builder, flow: Flow) void {
        assert(flow.input.size() == flow.output.size());
        assert(flow.input.disjoint(flow.output.range()));

        const operation: program.Flow = .{
            .base = undefined,
            .input = flow.input,
            .output = flow.output,
        };

        builder.emit(.{ .transpose = operation });
    }
};

const Binding = struct {
    index: u32,
    offset: u32,
};

const Range = struct {
    count: u32,
    first: Binding,
};

const Target = struct {
    bias: []f32,
    specification: *const Specification,
    weights: []f32,
};

const Expected = struct {
    dims: []const i64,
    target: []f32,
};

pub const coefficient_count: u32 = 2 * filter_order * filter_bins;
pub const erb_bands: u32 = 32;
pub const filter_bins: u32 = 96;
pub const filter_order: u32 = 5;
const channels: u32 = 64;
const einsum_equation = "btgi,gih->btgh";
const embedding_size: u32 = channels * @divExact(erb_bands, 4);
const erb_levels: u32 = 4;
const file_count: u32 = @typeInfo(File).@"enum".field_names.len;
const file_names = [file_count][]const u8{ "enc.onnx", "erb_dec.onnx", "df_dec.onnx" };
const hidden_size: u32 = 256;
const history_input: u32 = 3;
const history_pathway: u32 = 5;
const layer_count: u32 = specifications.len;
const layer_counts = [file_count]u32{ 16, 15, 8 };
const model_bytes_max: u32 = 16 << 20;
const weights_size = weights_count();

const file_digests = [file_count]*const [64]u8{
    "7c5399d3da8a50ebef1c1a0ae421b33376aa5e45d0e92df16da7e83c9c131916",
    "ab669a1d10afe20911728b33053a452071042317a90581092b325da7b2f9d895",
    "23114ce3b0f6464b763ee62f7bb8aab6b2a129a21eabd5bcfe59413db05f278a",
};

const specifications = [_]Specification{
    convolution_of(&.{
        .activation = .relu,
        .bias = true,
        .groups = 1,
        .height = 3,
        .input = 1,
        .output = channels,
        .padding = 1,
        .stride = 1,
        .width = 3,
    }),
    depthwise_of(2),
    pointwise_of(.relu),
    depthwise_of(2),
    pointwise_of(.relu),
    depthwise_of(1),
    pointwise_of(.relu),
    convolution_of(&.{
        .activation = .identity,
        .bias = false,
        .groups = 2,
        .height = 3,
        .input = 2,
        .output = channels,
        .padding = 1,
        .stride = 1,
        .width = 3,
    }),
    pointwise_of(.relu),
    depthwise_of(2),
    pointwise_of(.relu),
    einsum_of(.{
        .activation = .relu,
        .groups = 32,
        .input = 3072,
        .output = embedding_size,
    }),
    einsum_of(.{
        .activation = .relu,
        .groups = 16,
        .input = embedding_size,
        .output = hidden_size,
    }),
    gru_of(hidden_size),
    einsum_of(.{
        .activation = .relu,
        .groups = 16,
        .input = hidden_size,
        .output = embedding_size,
    }),
    matrix_of(embedding_size),
    einsum_of(.{
        .activation = .relu,
        .groups = 16,
        .input = embedding_size,
        .output = hidden_size,
    }),
    gru_of(hidden_size),
    gru_of(hidden_size),
    einsum_of(.{
        .activation = .relu,
        .groups = 16,
        .input = hidden_size,
        .output = embedding_size,
    }),
    scaling_of(),
    depthwise_of(1),
    pointwise_of(.relu),
    scaling_of(),
    transposed_of(),
    pointwise_of(.relu),
    scaling_of(),
    transposed_of(),
    pointwise_of(.relu),
    scaling_of(),
    convolution_of(&.{
        .activation = .sigmoid,
        .bias = true,
        .groups = 1,
        .height = 1,
        .input = channels,
        .output = 1,
        .padding = 1,
        .stride = 1,
        .width = 3,
    }),
    einsum_of(.{
        .activation = .relu,
        .groups = 8,
        .input = embedding_size,
        .output = hidden_size,
    }),
    gru_of(hidden_size),
    gru_of(hidden_size),
    einsum_of(.{
        .activation = .identity,
        .groups = 16,
        .input = embedding_size,
        .output = hidden_size,
    }),
    convolution_of(&.{
        .activation = .identity,
        .bias = false,
        .groups = 2,
        .height = history_pathway,
        .input = channels,
        .output = 2 * filter_order,
        .padding = 0,
        .stride = 1,
        .width = 1,
    }),
    convolution_of(&.{
        .activation = .relu,
        .bias = true,
        .groups = 1,
        .height = 1,
        .input = 2 * filter_order,
        .output = 2 * filter_order,
        .padding = 0,
        .stride = 1,
        .width = 1,
    }),
    matrix_of(hidden_size),
    einsum_of(.{
        .activation = .tanh,
        .groups = 16,
        .input = hidden_size,
        .output = coefficient_count,
    }),
};

comptime {
    assert(layer_counts[0] + layer_counts[1] + layer_counts[2] == specifications.len);
    assert(embedding_size == 512);
    assert(coefficient_count == 960);
    assert(file_names.len == file_digests.len);
}

fn convolution_of(convolution: *const Convolution) Specification {
    assert(convolution.input % convolution.groups == 0);
    assert(convolution.output % convolution.groups == 0);

    return .{
        .activation = convolution.activation,
        .bias = convolution.bias,
        .groups = convolution.groups,
        .input = convolution.input,
        .kernel_height = convolution.height,
        .kernel_width = convolution.width,
        .kind = .convolution,
        .output = convolution.output,
        .padding = convolution.padding,
        .stride = convolution.stride,
    };
}

fn depthwise_of(stride: u32) Specification {
    assert(stride >= 1);
    assert(stride <= 2);

    return convolution_of(&.{
        .activation = .identity,
        .bias = false,
        .groups = channels,
        .height = 1,
        .input = channels,
        .output = channels,
        .padding = 1,
        .stride = stride,
        .width = 3,
    });
}

fn pointwise_of(activation: cpu.Activation) Specification {
    assert(activation != .hard_swish);
    assert(channels % 4 == 0);

    return convolution_of(&.{
        .activation = activation,
        .bias = true,
        .groups = 1,
        .height = 1,
        .input = channels,
        .output = channels,
        .padding = 0,
        .stride = 1,
        .width = 1,
    });
}

fn scaling_of() Specification {
    assert(channels > 0);
    assert(channels % 4 == 0);

    return convolution_of(&.{
        .activation = .relu,
        .bias = true,
        .groups = channels,
        .height = 1,
        .input = channels,
        .output = channels,
        .padding = 0,
        .stride = 1,
        .width = 1,
    });
}

fn transposed_of() Specification {
    assert(channels > 0);
    assert(channels % 4 == 0);

    var specification = convolution_of(&.{
        .activation = .identity,
        .bias = false,
        .groups = channels,
        .height = 1,
        .input = channels,
        .output = channels,
        .padding = 1,
        .stride = 2,
        .width = 3,
    });

    specification.kind = .convolution_transposed;

    return specification;
}

fn einsum_of(einsum: Einsum) Specification {
    assert(einsum.input % einsum.groups == 0);
    assert(einsum.output % einsum.groups == 0);

    return .{
        .activation = einsum.activation,
        .bias = false,
        .groups = einsum.groups,
        .input = einsum.input,
        .kernel_height = 1,
        .kernel_width = 1,
        .kind = .einsum,
        .output = einsum.output,
        .padding = 0,
        .stride = 1,
    };
}

fn gru_of(size: u32) Specification {
    assert(size > 0);
    assert(size % 8 == 0);

    return .{
        .activation = .identity,
        .bias = true,
        .groups = 1,
        .input = size,
        .kernel_height = 1,
        .kernel_width = 1,
        .kind = .gru,
        .output = size,
        .padding = 0,
        .stride = 1,
    };
}

fn matrix_of(input: u32) Specification {
    assert(input > 0);
    assert(input % 8 == 0);

    return .{
        .activation = .sigmoid,
        .bias = true,
        .groups = 1,
        .input = input,
        .kernel_height = 1,
        .kernel_width = 1,
        .kind = .matrix,
        .output = 1,
        .padding = 0,
        .stride = 1,
    };
}

fn weights_count() u32 {
    @setEvalBranchQuota(100_000);

    var total: u32 = 0;

    for (&specifications) |*specification| {
        total += specification.weight_count() + specification.bias_count();
    }

    assert(total > 0);

    return total;
}

pub fn init(network: *Network, allocator: Allocator, options: Options) Error!void {
    assert(options.directory.len > 0);
    assert(weights_size > 0);

    network.weights = try allocator.alloc(f32, weights_size);
    errdefer allocator.free(network.weights);

    const graph = try allocator.create(onnx.Graph);
    defer allocator.destroy(graph);

    const open_options: std.Io.Dir.OpenOptions = .{
        .access_sub_paths = true,
        .follow_symlinks = true,
        .iterate = false,
    };

    var directory = try std.Io.Dir.cwd().openDir(options.io, options.directory, open_options);
    defer directory.close(options.io);

    var binding: Binding = .{ .index = 0, .offset = 0 };

    for (file_names, file_digests, layer_counts) |name, digest, count| {
        const limit: std.Io.Limit = .limited(model_bytes_max);
        const model = try directory.readFileAlloc(options.io, name, allocator, limit);
        defer allocator.free(model);

        try model_verify(model, digest);
        try graph.parse(model);

        binding = try network.layers_bind(graph, .{ .count = count, .first = binding });
    }

    assert(binding.index == layer_count);
    assert(binding.offset == weights_size);

    network.programs_build();
}

pub fn deinit(network: *Network, allocator: Allocator) void {
    assert(network.weights.len == weights_size);
    assert(network.activation_size > 0);

    allocator.free(network.weights);
}

fn model_verify(model: []const u8, expected: *const [64]u8) Error!void {
    assert(model.len <= model_bytes_max);
    assert(std.mem.findNone(u8, expected, "0123456789abcdef") == null);
    assert(expected.len == 64);

    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;

    const hash_options: std.crypto.hash.sha2.Sha256.Options = .{};

    std.crypto.hash.sha2.Sha256.hash(model, &digest, hash_options);

    const hex = std.fmt.bytesToHex(digest, .lower);

    if (!std.mem.eql(u8, &hex, expected)) return error.ModelUnknown;
}

fn layers_bind(network: *Network, graph: *const onnx.Graph, range: Range) Error!Binding {
    assert(graph.node_count > 0);
    assert(range.first.index + range.count <= layer_count);

    var binding = range.first;

    for (graph.nodes[0..graph.node_count]) |*node| {
        if (kind_of(node.operation) == null) continue;
        if (binding.index == range.first.index + range.count) return error.ModelMismatch;

        binding.offset = try network.layer_bind(graph, node, binding);
        binding.index += 1;
    }

    if (binding.index != range.first.index + range.count) return error.ModelMismatch;

    return binding;
}

fn kind_of(operation: onnx.Operation) ?Kind {
    assert(@typeInfo(onnx.Operation).@"enum".field_names.len > 0);
    assert(@typeInfo(Kind).@"enum".field_names.len == 5);

    return switch (operation) {
        .conv => .convolution,
        .conv_transpose => .convolution_transposed,
        .einsum => .einsum,
        .gru => .gru,
        .matrix_multiply => .matrix,
        else => null,
    };
}

fn layer_bind(
    network: *Network,
    graph: *const onnx.Graph,
    node: *const onnx.Node,
    binding: Binding,
) Error!u32 {
    assert(binding.index < layer_count);
    assert(binding.offset < weights_size);

    const specification = &specifications[binding.index];

    if (kind_of(node.operation) != specification.kind) return error.ModelMismatch;

    const weight_count = specification.weight_count();
    const bias_count = specification.bias_count();
    const bias_first = binding.offset + weight_count;

    const target: Target = .{
        .bias = network.weights[bias_first..][0..bias_count],
        .specification = specification,
        .weights = network.weights[binding.offset..][0..weight_count],
    };

    switch (specification.kind) {
        .convolution, .convolution_transposed => try convolution_bind(graph, node, &target),
        .einsum => try einsum_bind(graph, node, &target),
        .gru => try gru_bind(graph, node, &target),
        .matrix => try matrix_bind(graph, node, &target),
    }

    network.layers[binding.index] = .{
        .activation = @backingInt(specification.activation),
        .bias = bias_first,
        .bias_count = bias_count,
        .weights = binding.offset,
        .weights_count = weight_count,
    };

    const offset_next = bias_first + bias_count;

    assert(offset_next <= weights_size);

    return offset_next;
}

fn convolution_bind(
    graph: *const onnx.Graph,
    node: *const onnx.Node,
    target: *const Target,
) Error!void {
    assert(target.weights.len == target.specification.weight_count());
    assert(kind_of(node.operation) == target.specification.kind);

    const specification = target.specification;
    const height: i64 = specification.kernel_height;
    const width: i64 = specification.kernel_width;
    const padding: i64 = specification.padding;
    const stride: i64 = specification.stride;

    if (!ints_match(graph, node, "kernel_shape", &.{ height, width })) return error.ModelMismatch;
    if (!ints_match(graph, node, "strides", &.{ 1, stride })) return error.ModelMismatch;
    if (!ints_match(graph, node, "pads", &.{ 0, padding, 0, padding })) return error.ModelMismatch;
    if (!ints_match(graph, node, "dilations", &.{ 1, 1 })) return error.ModelMismatch;

    const transposed = specification.kind == .convolution_transposed;

    if (transposed) {
        const output_padding = [2]i64{ 0, stride - 1 };

        if (!ints_match(graph, node, "output_padding", &output_padding)) return error.ModelMismatch;
    }

    const group = if (graph.attribute(node, "group")) |entry| entry.int else 1;
    const biased = node.input_count == 3;

    if (group != specification.groups) return error.ModelMismatch;
    if (biased != specification.bias) return error.ModelMismatch;

    try tensor_copy(graph, node.inputs[1], &.{
        .dims = &convolution_dims(specification),
        .target = target.weights,
    });

    if (!biased) return;

    const output: i64 = specification.output;

    try tensor_copy(graph, node.inputs[2], &.{ .dims = &.{output}, .target = target.bias });
}

fn convolution_dims(specification: *const Specification) [4]i64 {
    assert(specification.groups > 0);
    assert(specification.output % specification.groups == 0);

    const groups: i64 = specification.groups;
    const input: i64 = specification.input;
    const output: i64 = specification.output;
    const height: i64 = specification.kernel_height;
    const width: i64 = specification.kernel_width;

    if (specification.kind == .convolution_transposed) {
        return .{ input, @divExact(output, groups), height, width };
    }

    assert(specification.kind == .convolution);

    return .{ output, @divExact(input, groups), height, width };
}

fn einsum_bind(graph: *const onnx.Graph, node: *const onnx.Node, target: *const Target) Error!void {
    assert(node.operation == .einsum);
    assert(target.bias.len == 0);

    const entry = graph.attribute(node, "equation") orelse return error.ModelMismatch;
    if (!std.mem.eql(u8, entry.string, einsum_equation)) return error.ModelMismatch;
    if (node.input_count != 2) return error.ModelMismatch;

    const specification = target.specification;
    const groups: i64 = specification.groups;
    const input: i64 = @divExact(specification.input, specification.groups);
    const output: i64 = @divExact(specification.output, specification.groups);
    const dims = [3]i64{ groups, input, output };

    try tensor_copy(graph, node.inputs[1], &.{ .dims = &dims, .target = target.weights });
}

fn gru_bind(graph: *const onnx.Graph, node: *const onnx.Node, target: *const Target) Error!void {
    assert(node.operation == .gru);
    assert(target.bias.len == 6 * target.specification.output);

    const size: i64 = target.specification.output;
    const hidden = graph.attribute(node, "hidden_size") orelse return error.ModelMismatch;
    const linear = graph.attribute(node, "linear_before_reset") orelse return error.ModelMismatch;

    if (hidden.int != size) return error.ModelMismatch;
    if (linear.int != 1) return error.ModelMismatch;
    if (node.input_count < 4) return error.ModelMismatch;

    if (graph.attribute(node, "direction")) |entry| {
        if (!std.mem.eql(u8, entry.string, "forward")) return error.ModelMismatch;
    }

    const input: i64 = target.specification.input;
    const input_count: u32 = @intCast(3 * size * input);
    const input_dims = [3]i64{ 1, 3 * size, input };
    const recurrent_dims = [3]i64{ 1, 3 * size, size };
    const bias_dims = [2]i64{ 1, 6 * size };

    try tensor_copy(graph, node.inputs[1], &.{
        .dims = &input_dims,
        .target = target.weights[0..input_count],
    });

    try tensor_copy(graph, node.inputs[2], &.{
        .dims = &recurrent_dims,
        .target = target.weights[input_count..],
    });

    try tensor_copy(graph, node.inputs[3], &.{ .dims = &bias_dims, .target = target.bias });
}

fn matrix_bind(graph: *const onnx.Graph, node: *const onnx.Node, target: *const Target) Error!void {
    assert(node.operation == .matrix_multiply);
    assert(target.bias.len == target.specification.output);

    if (node.input_count != 2) return error.ModelMismatch;
    if (node.output_count != 1) return error.ModelMismatch;

    const product = node.outputs[0];
    const addition = consumer_of(graph, product) orelse return error.ModelMismatch;
    if (addition.operation != .add) return error.ModelMismatch;
    if (addition.input_count != 2) return error.ModelMismatch;

    const input: i64 = target.specification.input;
    const output: i64 = target.specification.output;
    const bias = if (addition.inputs[0] == product) addition.inputs[1] else addition.inputs[0];
    const weights: Expected = .{ .dims = &.{ input, output }, .target = target.weights };

    try tensor_copy(graph, node.inputs[1], &weights);
    try tensor_copy(graph, bias, &.{ .dims = &.{output}, .target = target.bias });
}

fn consumer_of(graph: *const onnx.Graph, value: onnx.Value) ?*const onnx.Node {
    assert(value < graph.value_count);
    assert(graph.node_count > 0);

    for (graph.nodes[0..graph.node_count]) |*node| {
        for (node.inputs[0..node.input_count]) |input| {
            if (input == value) return node;
        }
    }

    return null;
}

fn tensor_of(graph: *const onnx.Graph, value: onnx.Value) ?*const onnx.Tensor {
    assert(value < graph.value_count);
    assert(graph.node_count > 0);

    if (graph.value_tensors[value]) |index| return &graph.tensors[index];

    for (graph.nodes[0..graph.node_count]) |*node| {
        if (node.operation != .constant) continue;
        if (node.output_count != 1) continue;
        if (node.outputs[0] != value) continue;

        const entry = graph.attribute(node, "value") orelse return null;
        const index = entry.tensor orelse return null;

        return &graph.tensors[index];
    }

    return null;
}

fn tensor_copy(graph: *const onnx.Graph, value: onnx.Value, expected: *const Expected) Error!void {
    assert(value < graph.value_count);
    assert(expected.target.len > 0);

    const tensor = tensor_of(graph, value) orelse return error.ModelMismatch;
    const count = tensor.element_count() orelse return error.ModelMismatch;

    if (tensor.data_type != .float) return error.ModelMismatch;
    if (tensor.encoding != .raw) return error.ModelMismatch;
    if (count != expected.target.len) return error.ModelMismatch;
    if (tensor.bytes.len != expected.target.len * @sizeOf(f32)) return error.ModelMismatch;
    if (!std.mem.eql(i64, tensor.dims[0..tensor.rank], expected.dims)) return error.ModelMismatch;

    for (expected.target, 0..) |*element, position| {
        const bits = std.mem.readInt(u32, tensor.bytes[position * 4 ..][0..4], .little);

        element.* = @bitCast(bits);

        if (!std.math.isFinite(element.*)) return error.ModelMismatch;
    }
}

fn ints_match(
    graph: *const onnx.Graph,
    node: *const onnx.Node,
    name: []const u8,
    expected: []const i64,
) bool {
    assert(name.len > 0);
    assert(expected.len > 0);
    assert(expected.len <= onnx.attribute_ints_max);

    const entry = graph.attribute(node, name) orelse return false;

    return std.mem.eql(i64, entry.ints[0..entry.ints_count], expected);
}

fn vector(size: u32) Shape {
    assert(size > 0);
    assert(size <= 1 << 16);

    return .{ .channels = 1, .height = 1, .width = size };
}

fn planes_of(width: u32) Shape {
    assert(width > 0);
    assert(width <= filter_bins);

    return .{ .channels = channels, .height = 1, .width = width };
}

fn programs_build(network: *Network) void {
    assert(network.weights.len == weights_size);
    assert(network.layers.len == layer_count);

    var carver: Carver = .{ .offset = 0 };
    const planes = carver.take(planes_of(filter_bins));
    const gates = carver.take(vector(6 * hidden_size));

    var builder: Builder = .{
        .carver = carver,
        .cursor = 0,
        .gates = gates,
        .network = network,
        .planes = planes,
        .target = &network.programs[@backingInt(File.encoder)],
    };

    const spectrum: Shape = .{ .channels = 2, .height = 1, .width = filter_bins };

    network.regions.input_erb = builder.take(vector(erb_bands));
    network.regions.input_spectrum = builder.take(spectrum);

    for (&network.programs) |*operations| {
        operations.* = .empty;
    }

    encoder_build(&builder);

    assert(builder.cursor == layer_counts[0]);

    builder.target = &network.programs[@backingInt(File.erb_decoder)];
    erb_decoder_build(&builder);

    assert(builder.cursor == layer_counts[0] + layer_counts[1]);

    builder.target = &network.programs[@backingInt(File.df_decoder)];
    df_decoder_build(&builder);

    assert(builder.cursor == layer_count);

    network.activation_size = builder.carver.offset;
}

fn encoder_build(builder: *Builder) void {
    assert(builder.cursor == 0);
    assert(builder.network.regions.input_erb.size() == erb_bands);

    const regions = &builder.network.regions;
    const erb_shape: Shape = .{ .channels = 1, .height = history_input, .width = erb_bands };
    const spectrum_shape: Shape = .{ .channels = 2, .height = history_input, .width = filter_bins };
    const erb_history = builder.take(erb_shape);
    const spectrum_history = builder.take(spectrum_shape);

    builder.emit(.{ .history = .{ .frame = regions.input_erb, .history = erb_history } });
    builder.emit(.{ .history = .{ .frame = regions.input_spectrum, .history = spectrum_history } });

    regions.erb_pathway[0] = builder.take(planes_of(erb_bands));
    builder.causal(.{ .input = erb_history, .output = regions.erb_pathway[0], .residual = null });

    for (1..erb_levels) |level| {
        const input = regions.erb_pathway[level - 1];
        const stride = specifications[builder.cursor].stride;

        regions.erb_pathway[level] = builder.take(planes_of(@divExact(input.width, stride)));
        builder.separable(.{ .input = input, .output = regions.erb_pathway[level] });
    }

    const grouped = builder.scratch(planes_of(filter_bins));

    regions.spectrum_pathway = builder.take(planes_of(filter_bins));
    builder.causal(.{ .input = spectrum_history, .output = grouped, .residual = null });
    builder.pointwise(.{ .input = grouped, .output = regions.spectrum_pathway });

    const reduced = builder.take(planes_of(@divExact(filter_bins, 2)));

    builder.separable(.{ .input = regions.spectrum_pathway, .output = reduced });
    embedding_build(builder, reduced);
}

fn embedding_build(builder: *Builder, reduced: Region) void {
    assert(reduced.channels == channels);
    assert(reduced.width == @divExact(filter_bins, 2));

    const regions = &builder.network.regions;
    const pathway = regions.erb_pathway[erb_levels - 1];
    const flattened = builder.take(vector(reduced.size()));
    const pathway_flattened = builder.take(vector(pathway.size()));
    const combined = builder.take(vector(embedding_size));

    builder.transpose(.{ .input = reduced, .output = flattened });
    builder.transpose(.{ .input = pathway, .output = pathway_flattened });
    builder.linear(.{ .input = flattened, .output = combined, .residual = pathway_flattened });

    const squeezed = builder.take(vector(hidden_size));
    const hidden = builder.take(vector(hidden_size));

    builder.linear(.{ .input = combined, .output = squeezed, .residual = null });
    builder.recurrent(.{ .input = squeezed, .output = hidden });

    regions.embedding = builder.take(vector(embedding_size));
    regions.snr = builder.take(vector(1));

    builder.linear(.{ .input = hidden, .output = regions.embedding, .residual = null });
    builder.linear(.{ .input = regions.embedding, .output = regions.snr, .residual = null });
}

fn stack_build(builder: *Builder, embedding: Region) Region {
    assert(embedding.size() == embedding_size);
    assert(specifications[builder.cursor].kind == .einsum);

    const squeezed = builder.take(vector(hidden_size));
    const first = builder.take(vector(hidden_size));
    const second = builder.take(vector(hidden_size));

    builder.linear(.{ .input = embedding, .output = squeezed, .residual = null });
    builder.recurrent(.{ .input = squeezed, .output = first });
    builder.recurrent(.{ .input = first, .output = second });

    assert(second.size() == hidden_size);

    return second;
}

fn erb_decoder_build(builder: *Builder) void {
    assert(builder.network.regions.embedding.size() == embedding_size);
    assert(builder.cursor == layer_counts[0]);

    const deepest = builder.network.regions.erb_pathway[erb_levels - 1];
    const hidden = stack_build(builder, builder.network.regions.embedding);
    const expanded = builder.take(vector(embedding_size));
    const planes = builder.take(planes_of(deepest.width));

    const rows: Region = .{
        .channels = deepest.width,
        .height = 1,
        .offset = expanded.offset,
        .width = channels,
    };

    assert(rows.size() == expanded.size());

    builder.linear(.{ .input = hidden, .output = expanded, .residual = null });
    builder.transpose(.{ .input = rows, .output = planes });
    erb_levels_build(builder, planes);
}

fn erb_levels_build(builder: *Builder, deepest: Region) void {
    assert(deepest.channels == channels);
    assert(deepest.same_plane(builder.network.regions.erb_pathway[erb_levels - 1].plane()));

    const regions = &builder.network.regions;
    var upsampled = deepest;

    for (0..erb_levels - 1) |step| {
        const pathway = regions.erb_pathway[erb_levels - 1 - step];
        const combined = builder.take(planes_of(pathway.width));
        const next = builder.take(planes_of(regions.erb_pathway[erb_levels - 2 - step].width));

        builder.causal(.{ .input = pathway, .output = combined, .residual = upsampled });

        if (next.width == combined.width) {
            builder.separable(.{ .input = combined, .output = next });
        } else {
            const widened = builder.scratch(planes_of(next.width));

            builder.transposed(.{ .input = combined, .output = widened });
            builder.pointwise(.{ .input = widened, .output = next });
        }

        upsampled = next;
    }

    const finest = builder.take(planes_of(erb_bands));

    regions.gains = builder.take(vector(erb_bands));
    builder.causal(.{ .input = regions.erb_pathway[0], .output = finest, .residual = upsampled });
    builder.causal(.{ .input = finest, .output = regions.gains, .residual = null });
}

fn df_decoder_build(builder: *Builder) void {
    assert(builder.network.regions.spectrum_pathway.size() == channels * filter_bins);
    assert(builder.cursor == layer_counts[0] + layer_counts[1]);

    const regions = &builder.network.regions;
    const hidden = stack_build(builder, regions.embedding);
    const context = builder.take(vector(hidden_size));

    builder.linear(.{ .input = regions.embedding, .output = context, .residual = hidden });

    const flattened = pathway_build(builder);

    builder.skip(.matrix);
    regions.coefficients = builder.take(vector(coefficient_count));
    builder.linear(.{ .input = context, .output = regions.coefficients, .residual = flattened });
}

fn pathway_build(builder: *Builder) Region {
    assert(builder.network.regions.spectrum_pathway.channels == channels);
    assert(specifications[builder.cursor].kernel_height == history_pathway);

    const history_shape: Shape = .{
        .channels = channels,
        .height = history_pathway,
        .width = filter_bins,
    };

    const taps_shape: Shape = .{ .channels = 2 * filter_order, .height = 1, .width = filter_bins };
    const history = builder.take(history_shape);
    const taps = builder.take(taps_shape);
    const projected = builder.take(taps_shape);
    const flattened = builder.take(vector(coefficient_count));
    const frame = builder.network.regions.spectrum_pathway;

    builder.emit(.{ .history = .{ .frame = frame, .history = history } });
    builder.causal(.{ .input = history, .output = taps, .residual = null });
    builder.causal(.{ .input = taps, .output = projected, .residual = null });
    builder.transpose(.{ .input = projected, .output = flattened });

    assert(flattened.size() == coefficient_count);

    return flattened;
}
