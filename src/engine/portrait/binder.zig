const std = @import("std");

const Checkpoint = @import("../checkpoint.zig");
const cpu = @import("../cpu.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const assert = std.debug.assert;

const Binder = @This();

checkpoint: ?*const Checkpoint,
offset: u32,
weights: ?[]f32,

pub const Error = error{ModelMismatch};

pub const Mapping = struct {
    channels: u32,
    depth: u32,
    sources: u32,

    fn source_of(mapping: Mapping, index: u32) ?u32 {
        assert(index < mapping.channels * mapping.depth);
        assert(mapping.sources <= mapping.channels);

        const channel = index % mapping.channels;

        if (channel >= mapping.sources) return null;

        const result = channel * mapping.depth + @divFloor(index, mapping.channels);

        assert(result < mapping.sources * mapping.depth);

        return result;
    }
};

pub const Planar = struct {
    activation: cpu.Activation,
    bias: bool,
    bias_shift: f32 = 0,
    inputs: u32,
    input_map: ?Mapping = null,
    kernel: u32,
    linear: bool = false,
    norm: ?[]const u8 = null,
    outputs: u32,
    outputs_padded: u32,
    output_map: ?Mapping = null,
    spectral: bool = false,
};

pub const Volumetric = struct {
    activation: cpu.Activation,
    kernel: u32,
    norm: ?[]const u8,
    outputs: u32,
    outputs_padded: u32,
    segment_count: u32,
    segments: [program.volume_segments_max]u32,
    sources: [program.volume_segments_max]u32,
};

pub const Affine = struct {
    scale: u32,
    shift: u32,
};

const Fold = struct {
    scale: f32,
    shift: f32,
};

const Span = struct {
    count: u32,
    first: u32,
};

const Slots = struct {
    biases: []f32,
    weights: []f32,
};

const Statistic = struct {
    channel: u32,
    channels: u32,
};

const Row = struct {
    cursor: u32,
    fold: Fold,
    output: u32,
};

const name_bytes_max: u32 = 160;
const norm_epsilon: f32 = 1e-5;
const rank_max: u32 = 5;

pub fn counting() Binder {
    return .{ .checkpoint = null, .offset = 0, .weights = null };
}

pub fn reserve(binder: *Binder, count: u32) u32 {
    assert(count > 0);
    assert(binder.offset <= std.math.maxInt(u32) - count);

    const first = binder.offset;

    binder.offset += count;

    if (binder.weights) |weights| assert(binder.offset <= weights.len);

    return first;
}

fn target(binder: *const Binder, span: Span) ?[]f32 {
    assert(span.count > 0);
    assert(span.first + span.count <= binder.offset);

    const weights = binder.weights orelse return null;

    return weights[span.first..][0..span.count];
}

pub fn tensor(binder: *const Binder, name: []const u8, dims: []const u32) Error!Checkpoint.Tensor {
    assert(name.len > 0);
    assert(dims.len <= rank_max);

    const checkpoint = binder.checkpoint.?;

    const found = checkpoint.tensor(name) orelse {
        std.log.err("the portrait model has no tensor {s}", .{name});

        return error.ModelMismatch;
    };

    if (found.rank != dims.len) return error.ModelMismatch;
    if (!std.mem.eql(u32, found.shape[0..found.rank], dims)) return error.ModelMismatch;

    return found;
}

pub fn print(buffer: []u8, comptime format: []const u8, arguments: anytype) []const u8 {
    comptime assert(@typeInfo(@TypeOf(arguments)) == .@"struct");

    assert(buffer.len > 0);
    assert(format.len > 0);

    return std.mem.print(buffer, format, arguments) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    };
}

pub fn vector(binder: *Binder, name: []const u8, count: u32) Error!u32 {
    assert(name.len > 0);
    assert(count > 0);

    const first = binder.reserve(count);
    const slot = binder.target(.{ .count = count, .first = first }) orelse return first;
    const found = try binder.tensor(name, &.{count});

    found.floats_read(slot);

    return first;
}

pub fn vector_flat(binder: *Binder, name: []const u8, dims: []const u32) Error!u32 {
    assert(name.len > 0);
    assert(dims.len > 0);

    var count: u32 = 1;

    for (dims) |extent| count *= extent;

    const first = binder.reserve(count);
    const slot = binder.target(.{ .count = count, .first = first }) orelse return first;
    const found = try binder.tensor(name, dims);

    found.floats_read(slot);

    return first;
}

pub fn affine(binder: *Binder, prefix: []const u8, channels: u32) Error!Affine {
    assert(prefix.len > 0);
    assert(channels > 0);

    const scale = binder.reserve(channels);
    const shift = binder.reserve(channels);
    const result: Affine = .{ .scale = scale, .shift = shift };
    const scales = binder.target(.{ .count = channels, .first = scale }) orelse return result;
    const shifts = binder.target(.{ .count = channels, .first = shift }).?;

    for (scales, shifts, 0..) |*scale_value, *shift_value, channel| {
        const statistic: Statistic = .{ .channel = @intCast(channel), .channels = channels };
        const fold = try binder.fold_of(prefix, statistic);

        scale_value.* = fold.scale;
        shift_value.* = fold.shift;
    }

    return result;
}

fn fold_of(binder: *const Binder, prefix: []const u8, statistic: Statistic) Error!Fold {
    assert(statistic.channel < statistic.channels);
    assert(prefix.len > 0);

    var buffer: [name_bytes_max]u8 = undefined;
    const channels = statistic.channels;
    const channel = statistic.channel;
    const gamma = try binder.tensor(print(&buffer, "{s}.weight", .{prefix}), &.{channels});
    const beta = try binder.tensor(print(&buffer, "{s}.bias", .{prefix}), &.{channels});
    const mean = try binder.tensor(print(&buffer, "{s}.running_mean", .{prefix}), &.{channels});
    const variance = try binder.tensor(print(&buffer, "{s}.running_var", .{prefix}), &.{channels});
    const deviation: f32 = @sqrt(variance.value(channel) + norm_epsilon);
    const weight: f32 = gamma.value(channel);
    const scale: f32 = weight / deviation;

    return .{ .scale = scale, .shift = beta.value(channel) - mean.value(channel) * scale };
}

pub fn planar(binder: *Binder, prefix: []const u8, specification: *const Planar) Error!Parameters {
    assert(prefix.len > 0);
    assert(specification.outputs_padded >= specification.outputs);
    assert(specification.kernel > 0);

    const taps = specification.kernel * specification.kernel;
    const padded = specification.outputs_padded;
    const count = padded * specification.inputs * taps;
    const weights = binder.reserve(count);
    const bias = binder.reserve(padded);

    const parameters: Parameters = .{
        .activation = @backingInt(specification.activation),
        .bias = bias,
        .bias_count = padded,
        .weights = weights,
        .weights_count = count,
    };

    const slot = binder.target(.{ .count = count, .first = weights }) orelse return parameters;
    const biases = binder.target(.{ .count = padded, .first = bias }).?;

    @memset(slot, 0);
    @memset(biases, 0);

    try binder.planar_fill(prefix, specification, &.{ .biases = biases, .weights = slot });

    return parameters;
}

fn planar_fill(
    binder: *const Binder,
    prefix: []const u8,
    specification: *const Planar,
    slots: *const Slots,
) Error!void {
    assert(prefix.len > 0);
    assert(slots.biases.len == specification.outputs_padded);

    const taps = specification.kernel * specification.kernel;

    assert(slots.weights.len == specification.outputs_padded * specification.inputs * taps);

    var buffer: [name_bytes_max]u8 = undefined;
    const suffix = if (specification.spectral) "weight_orig" else "weight";
    const weight_name = print(&buffer, "{s}.{s}", .{ prefix, suffix });
    const map = specification.input_map;
    const sources = if (map) |found| found.sources * found.depth else specification.inputs;
    const kernel = specification.kernel;
    const dims = [4]u32{ specification.outputs, sources, kernel, kernel };
    const rank: u32 = if (specification.linear) 2 else 4;
    const weight = try binder.planar_weight(weight_name, dims, rank);
    var divisor: f32 = 1;

    if (specification.spectral) divisor = try binder.spectral_sigma(prefix, weight, specification);

    for (0..specification.outputs) |output_index| {
        const output: u32 = @intCast(output_index);
        const output_map = specification.output_map;
        const source_output = if (output_map) |found| found.source_of(output).? else output;
        const fold = try binder.output_fold(specification, source_output);
        const bias = try binder.bias_of(prefix, specification, source_output);
        const scale: f32 = fold.scale / divisor;

        slots.biases[output] = bias * fold.scale + fold.shift + specification.bias_shift;

        for (0..specification.inputs) |input_index| {
            const input: u32 = @intCast(input_index);
            const mapped = if (map) |found| found.source_of(input) else input;
            const source_input = mapped orelse continue;
            const row_first = (source_output * sources + source_input) * taps;
            const slot_first = (output * specification.inputs + input) * taps;

            for (0..taps) |tap| {
                const value = weight.value(row_first + @as(u32, @intCast(tap)));

                slots.weights[slot_first + tap] = value * scale;
            }
        }
    }
}

fn planar_weight(
    binder: *const Binder,
    name: []const u8,
    dims: [4]u32,
    rank: u32,
) Error!Checkpoint.Tensor {
    assert(name.len > 0);
    assert(rank == 2 or rank == 4);
    assert(dims[0] > 0);

    if (rank == 2) return binder.tensor(name, dims[0..2]);

    return binder.tensor(name, &dims);
}

fn output_fold(binder: *const Binder, specification: *const Planar, output: u32) Error!Fold {
    assert(output < specification.outputs);
    assert(specification.outputs > 0);

    const prefix = specification.norm orelse return .{ .scale = 1, .shift = 0 };
    const statistic: Statistic = .{ .channel = output, .channels = specification.outputs };

    return binder.fold_of(prefix, statistic);
}

fn bias_of(
    binder: *const Binder,
    prefix: []const u8,
    specification: *const Planar,
    output: u32,
) Error!f32 {
    assert(output < specification.outputs);
    assert(prefix.len > 0);

    if (!specification.bias) return 0;

    var buffer: [name_bytes_max]u8 = undefined;
    const name = print(&buffer, "{s}.bias", .{prefix});
    const bias = try binder.tensor(name, &.{specification.outputs});

    return bias.value(output);
}

fn spectral_sigma(
    binder: *const Binder,
    prefix: []const u8,
    weight: Checkpoint.Tensor,
    specification: *const Planar,
) Error!f32 {
    assert(prefix.len > 0);
    assert(specification.spectral);
    assert(weight.rank == 4);

    var buffer: [name_bytes_max]u8 = undefined;
    const outputs = specification.outputs;
    const columns = specification.inputs * specification.kernel * specification.kernel;
    const left = try binder.tensor(print(&buffer, "{s}.weight_u", .{prefix}), &.{outputs});
    const right = try binder.tensor(print(&buffer, "{s}.weight_v", .{prefix}), &.{columns});
    var sigma: f64 = 0;

    for (0..outputs) |row| {
        var product: f64 = 0;

        for (0..columns) |column| {
            const at: u32 = @intCast(row * columns + column);

            product += @as(f64, weight.value(at)) * right.value(@intCast(column));
        }

        sigma += product * left.value(@intCast(row));
    }

    assert(sigma > 0);

    return @floatCast(sigma);
}

pub fn modulation(binder: *Binder, prefix: []const u8, channels: u32) Error!Parameters {
    assert(prefix.len > 0);
    assert(channels > 0);

    const inputs: u32 = 128;
    const taps: u32 = 9;
    const count = 2 * channels * inputs * taps;
    const weights = binder.reserve(count);
    const bias = binder.reserve(2 * channels);

    const parameters: Parameters = .{
        .activation = @backingInt(cpu.Activation.identity),
        .bias = bias,
        .bias_count = 2 * channels,
        .weights = weights,
        .weights_count = count,
    };

    const slot = binder.target(.{ .count = count, .first = weights }) orelse return parameters;
    const biases = binder.target(.{ .count = 2 * channels, .first = bias }).?;
    var buffer: [name_bytes_max]u8 = undefined;
    const half = channels * inputs * taps;

    const specification: Planar = .{
        .activation = .identity,
        .bias = true,
        .bias_shift = 1,
        .inputs = inputs,
        .kernel = 3,
        .outputs = channels,
        .outputs_padded = channels,
    };

    var shifted = specification;

    shifted.bias_shift = 0;

    const gamma = print(&buffer, "{s}.mlp_gamma", .{prefix});
    const gamma_slots: Slots = .{ .biases = biases[0..channels], .weights = slot[0..half] };

    try binder.planar_fill(gamma, &specification, &gamma_slots);

    const beta = print(&buffer, "{s}.mlp_beta", .{prefix});
    const beta_slots: Slots = .{ .biases = biases[channels..], .weights = slot[half..] };

    try binder.planar_fill(beta, &shifted, &beta_slots);

    return parameters;
}

pub fn volumetric(
    binder: *Binder,
    prefix: []const u8,
    specification: *const Volumetric,
) Error!Parameters {
    assert(prefix.len > 0);
    assert(specification.segment_count > 0);
    assert(specification.segment_count <= program.volume_segments_max);

    var inputs: u32 = 0;

    for (specification.segments[0..specification.segment_count]) |channels| inputs += channels;

    const taps = specification.kernel * specification.kernel;
    const padded = specification.outputs_padded;
    const count = padded * inputs * specification.kernel * taps;
    const weights = binder.reserve(count);
    const bias = binder.reserve(padded);

    const parameters: Parameters = .{
        .activation = @backingInt(specification.activation),
        .bias = bias,
        .bias_count = padded,
        .weights = weights,
        .weights_count = count,
    };

    const slot = binder.target(.{ .count = count, .first = weights }) orelse return parameters;
    const biases = binder.target(.{ .count = padded, .first = bias }).?;

    @memset(slot, 0);
    @memset(biases, 0);

    try binder.volumetric_fill(prefix, specification, &.{ .biases = biases, .weights = slot });

    return parameters;
}

fn volumetric_fill(
    binder: *const Binder,
    prefix: []const u8,
    specification: *const Volumetric,
    slots: *const Slots,
) Error!void {
    assert(prefix.len > 0);
    assert(slots.biases.len == specification.outputs_padded);

    var buffer: [name_bytes_max]u8 = undefined;
    var sources: u32 = 0;

    for (specification.sources[0..specification.segment_count]) |channels| sources += channels;

    const kernel = specification.kernel;
    const outputs = specification.outputs;
    const dims = [5]u32{ outputs, sources, kernel, kernel, kernel };
    const weight = try binder.tensor(print(&buffer, "{s}.weight", .{prefix}), &dims);
    const bias = try binder.tensor(print(&buffer, "{s}.bias", .{prefix}), &.{outputs});
    const row: u32 = @intCast(@divExact(slots.weights.len, specification.outputs_padded));

    for (0..outputs) |output_index| {
        const output: u32 = @intCast(output_index);

        const fold: Fold = if (specification.norm) |norm|
            try binder.fold_of(norm, .{ .channel = output, .channels = outputs })
        else
            .{ .scale = 1, .shift = 0 };

        slots.biases[output] = bias.value(output) * fold.scale + fold.shift;

        const cursor = volumetric_row(weight, specification, slots.weights, .{
            .cursor = output * row,
            .fold = fold,
            .output = output,
        });

        assert(cursor == (output + 1) * row);
    }
}

fn volumetric_row(
    weight: Checkpoint.Tensor,
    specification: *const Volumetric,
    slot: []f32,
    start: Row,
) u32 {
    assert(weight.rank == 5);
    assert(start.output < specification.outputs);
    assert(slot.len > start.cursor);

    const kernel = specification.kernel;
    const taps = kernel * kernel;
    const segments = specification.segments[0..specification.segment_count];
    const presents = specification.sources[0..specification.segment_count];
    var sources: u32 = 0;

    for (presents) |present| sources += present;

    var cursor = start.cursor;
    var first: u32 = 0;

    for (segments, presents) |channels, present| {
        for (0..kernel) |depth_index| {
            const depth: u32 = @intCast(depth_index);

            for (0..channels) |channel| {
                defer cursor += taps;

                if (channel >= present) continue;

                const input: u32 = first + @as(u32, @intCast(channel));
                const base = ((start.output * sources + input) * kernel + depth) * taps;
                const values = slot[cursor..][0..taps];

                for (values, 0..) |*value, tap| {
                    value.* = weight.value(base + @as(u32, @intCast(tap))) * start.fold.scale;
                }
            }
        }

        first += present;
    }

    assert(cursor <= slot.len);

    return cursor;
}
