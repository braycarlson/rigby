const std = @import("std");

const Checkpoint = @import("../checkpoint.zig");
const cpu = @import("../cpu.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const assert = std.debug.assert;

const Binder = @This();

buffer: []u8,
checkpoint: ?*const Checkpoint,
offset: u32,
scratch: []f32,
weights: ?[]f32,

pub const Error = Checkpoint.Error || error{ModelMismatch};

pub const Norm = struct {
    beta: u32,
    gamma: u32,
};

pub const Bias = enum {
    absent,
    present,
};

pub const Linear = struct {
    activation: cpu.Activation,
    bias: Bias,
    inputs: u32,
    outputs: u32,
    outputs_padded: u32,
};

pub const Convolution = struct {
    activation: cpu.Activation,
    inputs: u32,
    kernel: u32,
    outputs: u32,
    outputs_padded: u32,
};

pub const Transposed = struct {
    groups: u32,
    inputs: u32,
    kernel: u32,
    outputs: u32,
    scale: f32,
};

pub const Upsampler = struct {
    inputs: u32,
    kernel: u32,
    outputs: u32,
    stride: u32,

    pub const PhaseTap = struct {
        phase: u32,
        tap: u32,
    };

    fn taps_phase(upsampler: Upsampler) u32 {
        assert(upsampler.kernel > 0);
        assert(upsampler.stride > 0);

        return @divCeil(upsampler.kernel, upsampler.stride);
    }

    pub fn kernel_index(upsampler: Upsampler, phase_tap: PhaseTap) ?u32 {
        assert(phase_tap.phase < upsampler.stride);
        assert(phase_tap.tap < upsampler.taps());

        const shifted = phase_tap.phase + upsampler.padding();
        const shift = @divFloor(shifted, upsampler.stride);
        const index = @as(i64, shift + upsampler.taps_phase()) - 1 - phase_tap.tap;

        if (index < 0) return null;

        const result: u32 = @intCast(index * upsampler.stride + shifted % upsampler.stride);

        if (result >= upsampler.kernel) return null;

        assert(result % upsampler.stride == shifted % upsampler.stride);

        return result;
    }

    pub fn length(upsampler: Upsampler) u32 {
        assert(upsampler.inputs > 0);

        return upsampler.inputs * upsampler.taps();
    }

    pub fn origin(upsampler: Upsampler) i32 {
        assert(upsampler.kernel >= upsampler.stride);

        const result = 1 - @as(i32, @intCast(upsampler.taps_phase()));

        assert(result <= 0);

        return result;
    }

    pub fn padding(upsampler: Upsampler) u32 {
        assert(upsampler.stride > 0);
        assert(upsampler.kernel >= upsampler.stride);

        return @divExact(upsampler.kernel - upsampler.stride, 2);
    }

    pub fn rows(upsampler: Upsampler) u32 {
        assert(upsampler.outputs > 0);
        assert(upsampler.stride > 0);

        return upsampler.outputs * upsampler.stride;
    }

    pub fn taps(upsampler: Upsampler) u32 {
        assert(upsampler.stride > 0);
        assert(upsampler.kernel >= upsampler.stride);

        const shift_max = @divFloor(upsampler.stride - 1 + upsampler.padding(), upsampler.stride);
        const result = upsampler.taps_phase() + shift_max;

        assert(result >= upsampler.taps_phase());

        return result;
    }
};

pub const Folded = struct {
    activation: cpu.Activation,
    bias: Bias,
    inputs: u32,
    kernel: u32,
    norm: ?[]const u8,
    outputs: u32,
};

pub const Stacked = struct {
    inputs: u32,
    names: []const []const u8,
    outputs: u32,
};

pub const Source = struct {
    buffer: []u8,
    checkpoint: *const Checkpoint,
};

pub const Depthwise = struct {
    channels: u32,
    kernel: u32,
};

const Rows = struct {
    count: u32,
    length: u32,
};

const Factored = struct {
    dims: [3]u32,
    name: []const u8,
};

pub const name_bytes_max: u32 = 160;
const norm_epsilon: f64 = 1e-5;
const parametrized = ".parametrizations.weight.original";
const prefix = "generator.";

pub fn counting() Binder {
    return .{
        .buffer = &.{},
        .checkpoint = null,
        .offset = 0,
        .scratch = &.{},
        .weights = null,
    };
}

pub fn reserve(binder: *Binder, count: u32) u32 {
    assert(count > 0);
    assert(binder.offset <= std.math.maxInt(u32) - count);

    const first = binder.offset;

    binder.offset += count;

    if (binder.weights) |weights| assert(binder.offset <= weights.len);

    return first;
}

pub fn slot(binder: *const Binder, span: program.Span) ?[]f32 {
    assert(span.count > 0);
    assert(span.first + span.count <= binder.offset);

    const weights = binder.weights orelse return null;

    return weights[span.first..][0..span.count];
}

pub fn biases_slot(binder: *const Binder, parameters: Parameters) ?[]f32 {
    assert(parameters.bias_count > 0);
    assert(parameters.bias + parameters.bias_count <= binder.offset);

    return binder.slot(.{ .count = parameters.bias_count, .first = parameters.bias });
}

pub fn weights_slot(binder: *const Binder, parameters: Parameters) ?[]f32 {
    assert(parameters.weights_count > 0);
    assert(parameters.weights + parameters.weights_count <= binder.offset);

    return binder.slot(.{ .count = parameters.weights_count, .first = parameters.weights });
}

pub fn print(buffer: []u8, comptime format: []const u8, arguments: anytype) []const u8 {
    comptime assert(@typeInfo(@TypeOf(arguments)) == .@"struct");

    assert(buffer.len > 0);
    assert(format.len > 0);

    return std.mem.print(buffer, format, arguments) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    };
}

pub fn tensor(binder: *const Binder, name: []const u8, dims: []const u32) Error!Checkpoint.Tensor {
    assert(name.len > 0);
    assert(dims.len <= Checkpoint.rank_max);

    var buffer: [name_bytes_max + prefix.len]u8 = undefined;
    const full = print(&buffer, "{s}{s}", .{ prefix, name });
    const checkpoint = binder.checkpoint.?;

    const found = checkpoint.tensor(full) orelse {
        std.log.err("the voice conversion model has no tensor {s}", .{full});

        return error.ModelMismatch;
    };

    if (found.rank != dims.len) return error.ModelMismatch;
    if (!std.mem.eql(u32, found.shape[0..found.rank], dims)) return error.ModelMismatch;

    return found;
}

pub fn read(binder: *const Binder, name: []const u8, dims: []const u32, target: []f32) Error!void {
    assert(name.len > 0);
    assert(dims.len <= Checkpoint.rank_max);
    assert(target.len > 0);

    const found = try binder.tensor(name, dims);

    if (found.count() != target.len) return error.ModelMismatch;

    try binder.checkpoint.?.read(&found, binder.buffer, target);
}

pub fn vector(binder: *Binder, name: []const u8, count: u32) Error!u32 {
    assert(name.len > 0);
    assert(count > 0);

    const first = binder.reserve(count);
    const target = binder.slot(.{ .count = count, .first = first }) orelse return first;

    try binder.read(name, &.{count}, target);

    return first;
}

pub fn norm(binder: *Binder, name: []const u8, channels: u32) Error!Norm {
    assert(name.len > 0);
    assert(channels > 0);

    var buffer: [name_bytes_max]u8 = undefined;
    const gamma = try binder.vector(print(&buffer, "{s}.weight", .{name}), channels);
    const beta = try binder.vector(print(&buffer, "{s}.bias", .{name}), channels);

    return .{ .beta = beta, .gamma = gamma };
}

pub fn linear(binder: *Binder, name: []const u8, specification: Linear) Error!Parameters {
    assert(name.len > 0);
    assert(specification.outputs_padded >= specification.outputs);

    const outputs = specification.outputs;

    const parameters = binder.parameters_reserve(specification.activation, .{
        .count = specification.outputs_padded,
        .length = specification.inputs,
    });

    const weights = binder.weights_slot(parameters) orelse {
        return parameters;
    };

    const biases = binder.biases_slot(parameters).?;
    var buffer: [name_bytes_max]u8 = undefined;
    const rows = weights[0 .. outputs * specification.inputs];

    @memset(weights, 0);
    @memset(biases, 0);

    const weight_name = print(&buffer, "{s}.weight", .{name});

    try binder.read(weight_name, &.{ outputs, specification.inputs }, rows);

    if (specification.bias == .present) {
        try binder.read(print(&buffer, "{s}.bias", .{name}), &.{outputs}, biases[0..outputs]);
    }

    return parameters;
}

pub fn convolution(binder: *Binder, name: []const u8, specification: Convolution) Error!Parameters {
    assert(name.len > 0);
    assert(specification.kernel > 0);

    const outputs = specification.outputs;
    const dims = [3]u32{ outputs, specification.inputs, specification.kernel };
    const length = specification.inputs * specification.kernel;

    const parameters = binder.parameters_reserve(specification.activation, .{
        .count = specification.outputs_padded,
        .length = length,
    });

    const weights = binder.weights_slot(parameters) orelse {
        return parameters;
    };

    const biases = binder.biases_slot(parameters).?;
    var buffer: [name_bytes_max]u8 = undefined;

    @memset(weights, 0);
    @memset(biases, 0);

    try binder.read(print(&buffer, "{s}.weight", .{name}), &dims, weights[0 .. outputs * length]);
    try binder.read(print(&buffer, "{s}.bias", .{name}), &.{outputs}, biases[0..outputs]);

    return parameters;
}

pub fn normed(binder: *Binder, name: []const u8, specification: Convolution) Error!Parameters {
    assert(name.len > 0);
    assert(specification.kernel > 0);

    const outputs = specification.outputs;
    const length = specification.inputs * specification.kernel;

    const parameters = binder.parameters_reserve(specification.activation, .{
        .count = specification.outputs_padded,
        .length = length,
    });

    const weights = binder.weights_slot(parameters) orelse {
        return parameters;
    };

    const biases = binder.biases_slot(parameters).?;
    var buffer: [name_bytes_max]u8 = undefined;
    const dims = [3]u32{ outputs, specification.inputs, specification.kernel };

    @memset(weights, 0);
    @memset(biases, 0);

    try binder.normed_read(&.{ .dims = dims, .name = name }, weights[0 .. outputs * length]);
    try binder.read(print(&buffer, "{s}.bias", .{name}), &.{outputs}, biases[0..outputs]);

    return parameters;
}

pub fn transposed(
    binder: *Binder,
    name: []const u8,
    specification: *const Transposed,
) Error!Parameters {
    assert(name.len > 0);
    assert(specification.outputs % specification.groups == 0);

    const per_group = @divExact(specification.outputs, specification.groups);
    const length = per_group * specification.kernel;
    const count = specification.inputs * length;
    const weights = binder.reserve(count);
    const bias = binder.reserve(specification.outputs);

    const parameters: Parameters = .{
        .activation = @backingInt(cpu.Activation.identity),
        .bias = bias,
        .bias_count = specification.outputs,
        .weights = weights,
        .weights_count = count,
    };

    const target = binder.slot(.{ .count = count, .first = weights }) orelse return parameters;
    const biases = binder.slot(.{ .count = specification.outputs, .first = bias }).?;
    var buffer: [name_bytes_max]u8 = undefined;
    const dims = [3]u32{ specification.inputs, per_group, specification.kernel };

    try binder.read(print(&buffer, "{s}.weight", .{name}), &dims, target);
    try binder.read(print(&buffer, "{s}.bias", .{name}), &.{specification.outputs}, biases);

    for (target) |*value| value.* *= specification.scale;
    for (biases) |*value| value.* *= specification.scale;

    return parameters;
}

pub fn polyphase(binder: *Binder, name: []const u8, upsampler: Upsampler) Error!Parameters {
    assert(name.len > 0);
    assert(upsampler.rows() % 4 == 0);

    const parameters = binder.parameters_reserve(.identity, .{
        .count = upsampler.rows(),
        .length = upsampler.length(),
    });

    if (binder.weights == null) return parameters;

    try binder.polyphase_read(name, upsampler, parameters);

    return parameters;
}

fn polyphase_read(
    binder: *const Binder,
    name: []const u8,
    upsampler: Upsampler,
    parameters: Parameters,
) Error!void {
    assert(name.len > 0);
    assert(parameters.bias_count == upsampler.rows());

    const inputs = upsampler.inputs;
    const outputs = upsampler.outputs;
    const kernel = upsampler.kernel;
    const dims = [3]u32{ inputs, outputs, kernel };
    var direction: [name_bytes_max]u8 = undefined;
    const direction_name = print(&direction, "{s}" ++ parametrized ++ "1", .{name});
    const stored = try binder.tensor(direction_name, &dims);

    const magnitudes = binder.scratch[0..inputs];
    var magnitude: [name_bytes_max]u8 = undefined;
    const magnitude_name = print(&magnitude, "{s}" ++ parametrized ++ "0", .{name});

    try binder.read(magnitude_name, &.{ inputs, 1, 1 }, magnitudes);

    const bias = binder.scratch[inputs..][0..outputs];
    var buffer: [name_bytes_max]u8 = undefined;

    try binder.read(print(&buffer, "{s}.bias", .{name}), &.{outputs}, bias);

    polyphase_biases(upsampler.stride, bias, binder.biases_slot(parameters).?);

    const row_length = outputs * kernel;
    const kernels = binder.scratch[inputs + outputs ..][0..row_length];
    const weights = binder.weights_slot(parameters).?;

    for (magnitudes, 0..) |gain, input| {
        const first: u32 = @intCast(input * row_length);

        try binder.checkpoint.?.read_part(&stored, first, binder.buffer, kernels);
        try row_normalize(kernels, gain);

        polyphase_place(upsampler, @intCast(input), kernels, weights);
    }
}

fn polyphase_place(upsampler: Upsampler, input: u32, kernels: []const f32, weights: []f32) void {
    assert(input < upsampler.inputs);
    assert(kernels.len == upsampler.outputs * upsampler.kernel);
    assert(weights.len == upsampler.rows() * upsampler.length());

    const kernel = upsampler.kernel;
    const length = upsampler.length();
    const stride = upsampler.stride;
    const taps = upsampler.taps();

    for (0..stride) |phase_index| {
        const phase: u32 = @intCast(phase_index);

        for (0..taps) |tap_index| {
            const tap: u32 = @intCast(tap_index);
            const index = upsampler.kernel_index(.{ .phase = phase, .tap = tap });
            const column = input * taps + tap;

            for (0..upsampler.outputs) |output| {
                const row = output * stride + phase;
                const value = if (index) |position| kernels[output * kernel + position] else 0;

                weights[row * length + column] = value;
            }
        }
    }
}

fn polyphase_biases(stride: u32, bias: []const f32, biases: []f32) void {
    assert(stride > 0);
    assert(biases.len == bias.len * stride);

    for (biases, 0..) |*value, row| value.* = bias[@divFloor(row, stride)];
}

fn row_normalize(values: []f32, gain: f32) Error!void {
    assert(values.len > 0);
    assert(std.math.isFinite(gain));

    var squares: f64 = 0;

    for (values) |value| squares += @as(f64, value) * value;

    if (squares == 0) return error.ModelMismatch;

    const measured: f64 = @sqrt(squares);
    const scale = @as(f64, gain) / measured;

    for (values) |*value| value.* = @floatCast(value.* * scale);
}

pub fn stacked(binder: *Binder, specification: *const Stacked) Error!Parameters {
    assert(specification.names.len > 0);
    assert(specification.outputs % 4 == 0);

    const count: u32 = @intCast(specification.names.len);
    const block = specification.outputs * specification.inputs;

    const parameters = binder.parameters_reserve(.identity, .{
        .count = count * specification.outputs,
        .length = specification.inputs,
    });

    const weights = binder.weights_slot(parameters) orelse {
        return parameters;
    };

    const biases = binder.biases_slot(parameters).?;
    const dims = [2]u32{ specification.outputs, specification.inputs };
    var buffer: [name_bytes_max]u8 = undefined;

    for (specification.names, 0..) |name, index| {
        const rows = weights[index * block ..][0..block];
        const offsets = biases[index * specification.outputs ..][0..specification.outputs];

        try binder.read(print(&buffer, "{s}.weight", .{name}), &dims, rows);
        try binder.read(print(&buffer, "{s}.bias", .{name}), &.{specification.outputs}, offsets);
    }

    return parameters;
}

pub fn folded(binder: *Binder, name: []const u8, specification: *const Folded) Error!Parameters {
    assert(name.len > 0);
    assert(specification.kernel > 0);

    const rows = specification.outputs;
    const area = specification.kernel * specification.kernel;

    const parameters = binder.parameters_reserve(specification.activation, .{
        .count = rows,
        .length = specification.inputs * area,
    });

    const weights = binder.weights_slot(parameters) orelse {
        return parameters;
    };

    const biases = binder.biases_slot(parameters).?;
    const dims = [4]u32{ rows, specification.inputs, specification.kernel, specification.kernel };
    var buffer: [name_bytes_max]u8 = undefined;

    try binder.read(print(&buffer, "{s}.weight", .{name}), &dims, weights);

    switch (specification.bias) {
        .absent => @memset(biases, 0),
        .present => try binder.read(print(&buffer, "{s}.bias", .{name}), &.{rows}, biases),
    }

    const batch_norm = specification.norm orelse return parameters;

    try binder.norm_fold(batch_norm, parameters);

    return parameters;
}

fn norm_fold(binder: *const Binder, name: []const u8, parameters: Parameters) Error!void {
    assert(name.len > 0);
    assert(parameters.weights_count % parameters.bias_count == 0);

    const rows = parameters.bias_count;
    const length = @divExact(parameters.weights_count, rows);
    const weights = binder.weights_slot(parameters).?;
    const biases = binder.biases_slot(parameters).?;
    const gamma = binder.scratch[0..rows];
    const beta = binder.scratch[rows..][0..rows];
    const mean = binder.scratch[2 * rows ..][0..rows];
    const variance = binder.scratch[3 * rows ..][0..rows];
    var buffer: [name_bytes_max]u8 = undefined;

    try binder.read(print(&buffer, "{s}.weight", .{name}), &.{rows}, gamma);
    try binder.read(print(&buffer, "{s}.bias", .{name}), &.{rows}, beta);
    try binder.read(print(&buffer, "{s}.running_mean", .{name}), &.{rows}, mean);
    try binder.read(print(&buffer, "{s}.running_var", .{name}), &.{rows}, variance);

    for (0..rows) |row| {
        const scale = @as(f64, gamma[row]) / @sqrt(@as(f64, variance[row]) + norm_epsilon);
        const shifted = (@as(f64, biases[row]) - mean[row]) * scale + beta[row];

        for (weights[row * length ..][0..length]) |*value| value.* = @floatCast(value.* * scale);

        biases[row] = @floatCast(shifted);
    }
}

pub fn weights_scale(binder: *const Binder, parameters: Parameters, gain: f32) void {
    assert(parameters.weights_count > 0);
    assert(std.math.isFinite(gain));

    const weights = binder.weights_slot(parameters) orelse return;

    for (weights) |*value| value.* *= gain;
}

pub fn filled(binder: *Binder, count: u32, value: f32) u32 {
    assert(count > 0);
    assert(std.math.isFinite(value));

    const first = binder.reserve(count);
    const target = binder.slot(.{ .count = count, .first = first }) orelse return first;

    @memset(target, value);

    return first;
}

pub fn depthwise(binder: *Binder, name: []const u8, shape: Depthwise) Error!Parameters {
    assert(name.len > 0);
    assert(shape.kernel % 2 == 1);

    const area = shape.kernel * shape.kernel;
    const count = shape.channels * area;
    const weights = binder.reserve(count);
    const bias = binder.reserve(shape.channels);

    const parameters: Parameters = .{
        .activation = @backingInt(cpu.Activation.identity),
        .bias = bias,
        .bias_count = shape.channels,
        .weights = weights,
        .weights_count = count,
    };

    const target = binder.slot(.{ .count = count, .first = weights }) orelse return parameters;
    const biases = binder.slot(.{ .count = shape.channels, .first = bias }).?;
    const taps = binder.scratch[0 .. shape.channels * shape.kernel];
    const middle = @divExact(shape.kernel - 1, 2) * shape.kernel;
    var buffer: [name_bytes_max]u8 = undefined;

    const weight_name = print(&buffer, "{s}.weight", .{name});

    try binder.read(weight_name, &.{ shape.channels, 1, shape.kernel }, taps);
    try binder.read(print(&buffer, "{s}.bias", .{name}), &.{shape.channels}, biases);

    @memset(target, 0);

    for (0..shape.channels) |channel| {
        const row = target[channel * area + middle ..][0..shape.kernel];

        @memcpy(row, taps[channel * shape.kernel ..][0..shape.kernel]);
    }

    return parameters;
}

pub fn rows_scale(binder: *const Binder, parameters: Parameters, name: []const u8) Error!void {
    assert(name.len > 0);
    assert(parameters.weights_count % parameters.bias_count == 0);

    const weights = binder.weights_slot(parameters) orelse return;
    const biases = binder.biases_slot(parameters).?;
    const rows = parameters.bias_count;
    const length = @divExact(parameters.weights_count, rows);
    const scales = binder.scratch[0..rows];

    try binder.read(name, &.{rows}, scales);

    for (scales, 0..) |scale, row| {
        for (weights[row * length ..][0..length]) |*value| value.* *= scale;

        biases[row] *= scale;
    }
}

fn parameters_reserve(binder: *Binder, activation: cpu.Activation, rows: Rows) Parameters {
    assert(rows.count > 0);
    assert(rows.length > 0);

    const count = rows.count * rows.length;
    const weights = binder.reserve(count);
    const bias = binder.reserve(rows.count);

    return .{
        .activation = @backingInt(activation),
        .bias = bias,
        .bias_count = rows.count,
        .weights = weights,
        .weights_count = count,
    };
}

fn normed_read(binder: *const Binder, factored: *const Factored, target: []f32) Error!void {
    assert(factored.name.len > 0);
    assert(target.len == factored.dims[0] * factored.dims[1] * factored.dims[2]);

    const rows = factored.dims[0];
    const length = factored.dims[1] * factored.dims[2];
    const magnitudes = binder.scratch[0..rows];
    var direction: [name_bytes_max]u8 = undefined;
    var magnitude: [name_bytes_max]u8 = undefined;
    const direction_name = print(&direction, "{s}" ++ parametrized ++ "1", .{factored.name});
    const magnitude_name = print(&magnitude, "{s}" ++ parametrized ++ "0", .{factored.name});

    try binder.read(direction_name, &factored.dims, target);
    try binder.read(magnitude_name, &.{ rows, 1, 1 }, magnitudes);

    for (magnitudes, 0..) |gain, row| {
        try row_normalize(target[row * length ..][0..length], gain);
    }
}

const Trial = struct {
    bias: []const f32,
    biases: []const f32,
    inputs: []const f32,
    kernels: []const f32,
    upsampler: Upsampler,
    weights: []const f32,
    width: u32,
};

const Sample = struct {
    output: u32,
    time: u32,
};

fn transposed_value(trial: *const Trial, sample: Sample) f64 {
    assert(sample.output < trial.upsampler.outputs);
    assert(sample.time < trial.upsampler.stride * trial.width);

    const upsampler = trial.upsampler;
    var sum: f64 = trial.bias[sample.output];

    for (0..upsampler.inputs) |input| {
        const filter = input * upsampler.outputs + sample.output;
        const kernel_row = trial.kernels[filter * upsampler.kernel ..];

        for (0..upsampler.kernel) |tap| {
            const shifted = @as(i64, sample.time) + upsampler.padding() - @as(i64, @intCast(tap));

            if (@mod(shifted, upsampler.stride) != 0) continue;

            const position = @divExact(shifted, upsampler.stride);

            if (position < 0) continue;
            if (position >= trial.width) continue;

            const value = trial.inputs[input * trial.width + @as(usize, @intCast(position))];

            sum += @as(f64, kernel_row[tap]) * value;
        }
    }

    assert(std.math.isFinite(sum));

    return sum;
}

fn polyphase_value(trial: *const Trial, sample: Sample) f64 {
    assert(sample.output < trial.upsampler.outputs);
    assert(sample.time < trial.upsampler.stride * trial.width);

    const upsampler = trial.upsampler;
    const taps = upsampler.taps();
    const row = sample.output * upsampler.stride + sample.time % upsampler.stride;
    const column = @divFloor(sample.time, upsampler.stride);
    var sum: f64 = trial.biases[row];

    for (0..upsampler.inputs) |input| {
        for (0..taps) |tap| {
            const position = @as(i64, column) + upsampler.origin() + @as(i64, @intCast(tap));

            if (position < 0) continue;
            if (position >= trial.width) continue;

            const weight = trial.weights[row * upsampler.length() + input * taps + tap];
            const value = trial.inputs[input * trial.width + @as(usize, @intCast(position))];

            sum += @as(f64, weight) * value;
        }
    }

    assert(std.math.isFinite(sum));

    return sum;
}

fn polyphase_check(upsampler: Upsampler, random: std.Random) !u32 {
    assert(upsampler.inputs <= 3);
    assert(upsampler.outputs <= 3);

    const width: u32 = 5;
    const row_length = upsampler.outputs * upsampler.kernel;
    var kernels: [3 * 3 * 16]f32 = undefined;
    var inputs: [3 * width]f32 = undefined;
    var bias: [3]f32 = undefined;
    var weights: [3 * 8 * 3 * 4]f32 = undefined;
    var biases: [3 * 8]f32 = undefined;

    for (&kernels) |*value| value.* = random.float(f32) * 2 - 1;
    for (&inputs) |*value| value.* = random.float(f32) * 2 - 1;
    for (&bias) |*value| value.* = random.float(f32) * 2 - 1;

    const placed = weights[0 .. upsampler.rows() * upsampler.length()];
    const replicated = biases[0..upsampler.rows()];

    for (0..upsampler.inputs) |input| {
        const row = kernels[input * row_length ..][0..row_length];

        polyphase_place(upsampler, @intCast(input), row, placed);
    }

    polyphase_biases(upsampler.stride, bias[0..upsampler.outputs], replicated);

    const trial: Trial = .{
        .bias = &bias,
        .biases = replicated,
        .inputs = &inputs,
        .kernels = &kernels,
        .upsampler = upsampler,
        .weights = placed,
        .width = width,
    };

    var checked: u32 = 0;

    for (0..upsampler.outputs) |output| {
        for (0..upsampler.stride * width) |time| {
            const sample: Sample = .{ .output = @intCast(output), .time = @intCast(time) };
            const expected = transposed_value(&trial, sample);
            const actual = polyphase_value(&trial, sample);

            try std.testing.expectApproxEqAbs(expected, actual, 1e-9);

            checked += 1;
        }
    }

    assert(checked == upsampler.outputs * upsampler.stride * width);

    return checked;
}

test "a polyphase upsampler computes the transposed convolution it stands in for" {
    const upsamplers = [_]Upsampler{
        .{ .inputs = 3, .kernel = 16, .outputs = 2, .stride = 8 },
        .{ .inputs = 2, .kernel = 11, .outputs = 3, .stride = 5 },
        .{ .inputs = 2, .kernel = 8, .outputs = 2, .stride = 4 },
        .{ .inputs = 3, .kernel = 4, .outputs = 2, .stride = 2 },
        .{ .inputs = 2, .kernel = 7, .outputs = 2, .stride = 3 },
        .{ .inputs = 2, .kernel = 6, .outputs = 1, .stride = 2 },
        .{ .inputs = 1, .kernel = 5, .outputs = 2, .stride = 5 },
        .{ .inputs = 2, .kernel = 3, .outputs = 3, .stride = 1 },
    };

    var prng: std.Random.DefaultPrng = .init(0x5eed);
    var checked: u32 = 0;

    for (upsamplers) |upsampler| checked += try polyphase_check(upsampler, prng.random());

    try std.testing.expect(checked > 8 * upsamplers.len);
}
