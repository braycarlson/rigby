const std = @import("std");

const Binder = @import("binder.zig");
const cpu = @import("../cpu.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

pub const Link = struct {
    input: Region,
    output: Region,
    parameters: Parameters,
};

pub const Skip = struct {
    link: Link,
    residual: Region,
};

pub const Flow = struct {
    input: Region,
    output: Region,
};

pub const Normal = struct {
    epsilon: f32,
    flow: Flow,
    norm: Binder.Norm,
};

pub const Unfolding = struct {
    dilation: u32 = 1,
    flow: Flow,
    kernel: u32,
    origin: i32,
    snake: ?u32 = null,
    stride: u32 = 1,
};

pub fn pointwise_of(link: Link) program.Operation {
    assert(link.input.same_plane(link.output.plane()));
    assert(link.parameters.weights_count == link.input.channels * link.output.channels);

    return .{ .pointwise = .{
        .base = undefined,
        .input_count = 1,
        .inputs = @splat(link.input),
        .output = link.output,
        .parameters = link.parameters,
        .residual = link.output,
        .residual_present = 0,
    } };
}

pub fn residual_of(skip: Skip) program.Operation {
    assert(skip.residual.size() == skip.link.output.size());
    assert(skip.residual.disjoint(skip.link.output.range()));

    var operation = pointwise_of(skip.link);

    operation.pointwise.residual = skip.residual;
    operation.pointwise.residual_present = 1;

    return operation;
}

pub fn norm_of(normal: Normal) program.Operation {
    assert(normal.flow.input.size() == normal.flow.output.size());
    assert(normal.epsilon > 0);

    return .{ .layer_norm = .{
        .axis = @backingInt(program.NormAxis.channels),
        .beta = normal.norm.beta,
        .beta_present = 1,
        .epsilon = normal.epsilon,
        .gamma = normal.norm.gamma,
        .input = normal.flow.input,
        .output = normal.flow.output,
    } };
}

pub fn unfold_of(unfolding: *const Unfolding) program.Operation {
    assert(unfolding.kernel > 0);
    assert(unfolding.flow.output.channels == unfolding.flow.input.channels * unfolding.kernel);

    return .{ .unfold = .{
        .base = undefined,
        .dilation = unfolding.dilation,
        .input = unfolding.flow.input,
        .kernel = unfolding.kernel,
        .origin = unfolding.origin,
        .output = unfolding.flow.output,
        .snake = unfolding.snake orelse 0,
        .snake_present = @intFromBool(unfolding.snake != null),
        .stride = unfolding.stride,
    } };
}

pub fn add_of(flow: Flow, addend: Region) program.Operation {
    assert(flow.input.size() == flow.output.size());
    assert(addend.size() == flow.output.size());

    return .{ .add = .{
        .base = undefined,
        .left = flow.input,
        .output = flow.output,
        .right = addend,
    } };
}

pub fn activate_of(flow: Flow, activation: cpu.Activation) program.Operation {
    assert(flow.input.size() == flow.output.size());
    assert(activation != .identity);

    return .{ .activate = .{
        .activation = @backingInt(activation),
        .base = undefined,
        .input = flow.input,
        .output = flow.output,
    } };
}

pub fn shuffle_of(flow: Flow) program.Operation {
    assert(flow.input.size() == flow.output.size());
    assert(flow.input.disjoint(flow.output.range()));

    const shuffle: program.Shuffle = .{
        .activation = @backingInt(cpu.Activation.identity),
        .base = undefined,
        .input = flow.input,
        .output = flow.output,
    };

    const upscale = shuffle.factors();

    assert(upscale.height * upscale.width > 1);

    return .{ .pixel_shuffle = shuffle };
}
