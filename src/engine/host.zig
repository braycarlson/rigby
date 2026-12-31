const std = @import("std");

const cpu = @import("cpu.zig");
const Matting = @import("matting.zig");
const motion = @import("motion.zig");
const program = @import("program.zig");
const Tensor = @import("tensor.zig");
const Workers = @import("workers.zig");

const Allocator = std.mem.Allocator;
const Region = program.Region;
const assert = std.debug.assert;

const Host = @This();

activations: []f32,
band: []f32,
gain: f32,
panels: ?[]f32,
panels_end: u32,
samples: []cpu.Sample,
weights: []f32,
workers: ?*Workers,

pub const Error = Workers.Error;

pub const Options = struct {
    io: std.Io,
    parts: u32,
};

const blur_weight_min: f32 = 0.02;
const dense_group_channels: u32 = 16;
const dense_rows: u32 = 4;
const elements_per_chunk: u32 = 1 << 14;
const lines_max: u32 = 1 << 16;
const patches_chunks_max: u32 = 64;
const plane_rows: u32 = 32;
const pointwise_group_floats: u32 = 1 << 12;
const pointwise_macs_per_chunk: u32 = 1 << 19;
const rectified_pairs_per_chunk: u32 = 32;
const refine_rows: u32 = 24;
const response_channels_max: u32 = 1 << 12;
const stage_lines: u32 = 16;
const grid_planes_max: u32 = 8;
const row_none: u32 = std.math.maxInt(u32);

const Needs = struct {
    band: u32,
    samples: u32,
};

pub const Arena = struct {
    activations: []f32,
    weights: []f32,
};

pub const Block = struct {
    first: u32,
    last: u32,
};

const Packing = struct {
    panel: cpu.Panel,
    parameters: program.Parameters,
};

const Fusion = struct {
    operation: *const program.Operation,
    successor: *const program.Operation,
};

const Phase = enum(u32) {
    means,
    scales,
    whole,
};

const Task = struct {
    host: *const Host,
    next: ?*const program.Operation,
    operation: *const program.Operation,
    phase: Phase,
};

const Domain = struct {
    channels: u32,
    lines: u32,
};

const Tiling = struct {
    domain: Domain,
    group_size: u32,
    line_size: u32,

    fn count(tiling: Tiling) u32 {
        assert(tiling.group_size > 0);
        assert(tiling.line_size > 0);

        const groups = @divCeil(tiling.domain.channels, tiling.group_size);
        const result = groups * @divCeil(tiling.domain.lines, tiling.line_size);

        assert(result > 0);

        return result;
    }

    fn stripe(tiling: Tiling, index: u32) cpu.Stripe {
        assert(index < tiling.count());
        assert(tiling.domain.lines > 0);

        const bands = @divCeil(tiling.domain.lines, tiling.line_size);
        const channel_first = @divFloor(index, bands) * tiling.group_size;
        const line_first = (index % bands) * tiling.line_size;

        return .{
            .channels = .{
                .count = @min(tiling.group_size, tiling.domain.channels - channel_first),
                .first = channel_first,
            },
            .rows = .{
                .count = @min(tiling.line_size, tiling.domain.lines - line_first),
                .first = line_first,
            },
        };
    }
};

const Segments = struct {
    items: [program.dense_segments_max]cpu.Segment,
};

const GuidedCell = struct {
    column: u32,
    row: u32,
};

const GuidedBlock = struct {
    alpha: f32,
    color: [3]f32,
};

const RefineView = struct {
    alpha: []f32,
    ceiling: f32,
    foreground: [3][]f32,
    source: [3][]const f32,
    width: u32,
};

const Spot = struct {
    column: u32,
    row: u32,
};

const Grid = struct {
    height: u32,
    plane_count: u32,
    planes: [grid_planes_max][]const f32,
    width: u32,
};

const Lines = struct {
    grid: *const Grid,
    horizontal: []const cpu.Sample,
    rows: [2]u32,
    values: []f32,
    width: u32,

    fn init(grid: *const Grid, horizontal: []const cpu.Sample, band: []f32) Lines {
        assert(horizontal.len > 0);
        assert(horizontal.len <= lines_max);

        const width: u32 = @intCast(horizontal.len);
        const size = 2 * grid.plane_count * width;

        assert(band.len >= size);

        return .{
            .grid = grid,
            .horizontal = horizontal,
            .rows = .{ row_none, row_none },
            .values = band[0..size],
            .width = width,
        };
    }

    fn fetch(lines: *Lines, row: u32) u32 {
        assert(row < lines.grid.height);
        assert(lines.values.len == 2 * lines.grid.plane_count * lines.width);

        const slot = row % 2;

        if (lines.rows[slot] != row) {
            lines.fill(row);
            lines.rows[slot] = row;
        }

        assert(lines.rows[slot] == row);

        return slot;
    }

    fn fill(lines: *const Lines, row: u32) void {
        assert(row < lines.grid.height);
        assert(lines.horizontal.len == lines.width);

        const grid = lines.grid;
        const width = lines.width;
        const slot = row % 2;

        for (grid.planes[0..grid.plane_count], 0..) |plane, index| {
            const source = plane[row * grid.width ..][0..grid.width];
            const first = (slot * grid.plane_count + @as(u32, @intCast(index))) * width;

            for (lines.values[first..][0..width], lines.horizontal) |*value, entry| {
                value.* = cpu.interpolate(source, entry);
            }
        }
    }

    fn mix(lines: *Lines, vertical: cpu.Sample) Mix {
        assert(vertical.first <= vertical.second);
        assert(vertical.second < lines.grid.height);

        const upper = lines.fetch(vertical.first);
        const lower = lines.fetch(vertical.second);
        const width = lines.width;
        const plane_count = lines.grid.plane_count;

        var result: Mix = .{
            .lower = undefined,
            .upper = undefined,
            .weight_first = vertical.weight_first,
            .weight_second = vertical.weight_second,
            .width = width,
        };

        for (0..plane_count) |plane| {
            const upper_first = (upper * plane_count + @as(u32, @intCast(plane))) * width;
            const lower_first = (lower * plane_count + @as(u32, @intCast(plane))) * width;

            result.upper[plane] = lines.values[upper_first..][0..width];
            result.lower[plane] = lines.values[lower_first..][0..width];
        }

        return result;
    }
};

const Tap = struct {
    column: u32,
    plane: u32,
};

const Mix = struct {
    lower: [grid_planes_max][]const f32,
    upper: [grid_planes_max][]const f32,
    weight_first: f32,
    weight_second: f32,
    width: u32,

    fn at(mix: *const Mix, comptime width: u32, tap: Tap) @Vector(width, f32) {
        comptime assert(width >= 1);

        assert(tap.plane < grid_planes_max);
        assert(tap.column + width <= mix.width);

        const Vector = @Vector(width, f32);
        const top: Vector = mix.upper[tap.plane][tap.column..][0..width].*;
        const bottom: Vector = mix.lower[tap.plane][tap.column..][0..width].*;
        const first: Vector = @splat(mix.weight_first);
        const second: Vector = @splat(mix.weight_second);

        return top * first + bottom * second;
    }
};

const UnpackView = struct {
    bytes: []const u8,
    gain: f32,
    mirror: bool,
    planes: [3][]f32,
    width: u32,
};

const Component = enum(u32) {
    luma = 0,
    blue = 1,
    red = 3,
};

const MaskView = struct {
    alphas: []const f32,
    images: [3][]const f32,
    outputs: [4][]f32,
    width: u32,
};

const Columns = struct {
    first: u32,
    last: u32,
};

const Box = struct {
    source: []const f32,
    target: []f32,
};

const CompositeView = struct {
    alpha: []const f32,
    alpha_low: f32,
    bytes: []u8,
    color: [3]f32,
    foreground: [3][]const f32,
    image: [3][]const f32,
    inverse: f32,
    source: [3][]const f32,
    span: f32,
    width: u32,
};

const CompositeRow = struct {
    index: u32,
    mix: ?*const Mix,
};

const Pasting = struct {
    face: []const f32,
    image: []const f32,
    operation: *const program.Paste,
};

const Lookup = struct {
    channel: u32,
    channels: u32,
    plane: u32,
};

pub fn init(
    host: *Host,
    allocator: Allocator,
    executable: program.Executable,
    options: Options,
) Error!void {
    assert(options.parts >= 1);
    assert(options.parts <= Workers.parts_max);

    assert(executable.activation_size > 0);
    assert(executable.weights.len > 0);
    assert(executable.operations.len > 0);

    const operations = executable.operations;
    const needs = needs_of(operations);

    host.activations = try allocator.alloc(f32, executable.activation_size);
    errdefer allocator.free(host.activations);

    host.band = try allocator.alloc(f32, needs.band);
    errdefer allocator.free(host.band);

    host.samples = try allocator.alloc(cpu.Sample, needs.samples);
    errdefer allocator.free(host.samples);

    host.gain = 1;
    host.panels = null;
    host.panels_end = 0;
    host.weights = executable.weights;
    host.workers = null;

    @memset(host.activations, 0);

    if (executable.frames) |frames| @memset(host.data(frames.subject), 1);

    if (panels_wanted(operations)) {
        const panels = try allocator.alloc(f32, executable.weights.len);
        errdefer allocator.free(panels);

        host.panels_end = panels_fill(operations, executable.weights, panels);
        host.panels = panels;
    }

    errdefer if (host.panels) |panels| allocator.free(panels);

    if (options.parts > 1) {
        const workers = try allocator.create(Workers);
        errdefer allocator.destroy(workers);

        try workers.init(allocator, .{
            .band_size = needs.band,
            .io = options.io,
            .parts = options.parts,
            .samples_size = needs.samples,
        });

        host.workers = workers;
    }
}

pub fn memory_bytes(executable: *const program.Executable, parts: u32) u64 {
    assert(executable.activation_size > 0);
    assert(executable.weights.len > 0);
    assert(parts >= 1);
    assert(parts <= Workers.parts_max);

    const needs = needs_of(executable.operations);
    const scratch = array_bytes(f32, needs.band) + array_bytes(cpu.Sample, needs.samples);
    var total = array_bytes(f32, executable.activation_size) + scratch;

    if (panels_wanted(executable.operations)) {
        total += array_bytes(f32, executable.weights.len);
    }

    if (parts > 1) total += array_bytes(Workers, 1) + parts * scratch;

    return std.mem.alignForward(u64, total, std.heap.page_size_min);
}

fn array_bytes(comptime Item: type, count: u64) u64 {
    comptime assert(@alignOf(Item) <= @alignOf(Workers));

    assert(count > 0);

    return std.mem.alignForward(u64, count * @sizeOf(Item), @alignOf(Workers));
}

pub fn bare(arena: *const Arena) Host {
    assert(arena.activations.len > 0);
    assert(arena.weights.len > 0);

    return .{
        .activations = arena.activations,
        .band = &.{},
        .gain = 1,
        .panels = null,
        .panels_end = 0,
        .samples = &.{},
        .weights = arena.weights,
        .workers = null,
    };
}

fn panels_wanted(operations: []const program.Operation) bool {
    assert(operations.len > 0);
    assert(operations.len <= program.operations_max);

    for (operations) |*operation| {
        if (operation.* == .dense) return true;
        if (operation.* == .pointwise) return true;
        if (operation.* == .volume) return true;
    }

    return false;
}

fn panels_fill(operations: []const program.Operation, weights: []const f32, panels: []f32) u32 {
    assert(weights.len == panels.len);
    assert(operations.len > 0);

    var end: u32 = 0;

    @memset(panels, 0);

    for (operations) |*operation| {
        const shape: Packing = switch (operation.*) {
            .dense => |*arguments| .{
                .parameters = arguments.parameters,
                .panel = .{
                    .block = cpu.block_channels,
                    .channels_input = dense_channels_input(arguments),
                    .channels_output = arguments.output.channels,
                    .taps = 9,
                },
            },
            .pointwise => |*arguments| .{
                .parameters = arguments.parameters,
                .panel = .{
                    .block = cpu.block_channels,
                    .channels_input = pointwise_channels_input(arguments),
                    .channels_output = arguments.output.channels,
                    .taps = 1,
                },
            },
            .volume => |*arguments| packing: {
                if (arguments.kernel == 7) continue;

                break :packing .{
                    .parameters = arguments.parameters,
                    .panel = .{
                        .block = cpu.block_channels,
                        .channels_input = volume_channels_input(arguments),
                        .channels_output = arguments.output.channels,
                        .taps = arguments.kernel * arguments.kernel,
                    },
                };
            },
            else => continue,
        };

        const first = shape.parameters.weights;
        const count = shape.parameters.weights_count;

        cpu.panels_pack(weights[first..][0..count], panels[first..][0..count], shape.panel);
        end = @max(end, first + count);
    }

    assert(end <= weights.len);

    return end;
}

fn dense_channels_input(operation: *const program.Dense) u32 {
    assert(operation.segment_count > 0);
    assert(operation.segment_count <= program.dense_segments_max);

    var channels: u32 = 0;

    for (operation.segments[0..operation.segment_count]) |segment| {
        channels += segment.region.channels;
    }

    assert(channels > 0);

    return channels;
}

fn pointwise_channels_input(operation: *const program.Pointwise) u32 {
    assert(operation.input_count > 0);
    assert(operation.input_count <= program.pointwise_inputs_max);

    var channels: u32 = 0;

    for (operation.inputs[0..operation.input_count]) |region| {
        channels += region.channels;
    }

    assert(channels > 0);

    return channels;
}

fn volume_channels_input(operation: *const program.Volume) u32 {
    assert(operation.segment_count > 0);
    assert(operation.segment_count <= program.volume_segments_max);

    var channels: u32 = 0;

    for (operation.segments[0..operation.segment_count]) |segment| {
        channels += segment.region.channels;
    }

    assert(channels > 0);

    return channels;
}

fn weights_of(host: *const Host, parameters: program.Parameters) cpu.Weights {
    assert(parameters.weights + parameters.weights_count <= host.weights.len);
    assert(parameters.weights_count > 0);

    const first = parameters.weights;
    const count = parameters.weights_count;

    if (host.panels) |panels| return .{ .layout = .panels, .values = panels[first..][0..count] };

    return .{ .layout = .rows, .values = host.weights[first..][0..count] };
}

pub fn deinit(host: *Host, allocator: Allocator) void {
    assert(host.activations.len > 0);
    assert(host.band.len > 0);

    if (host.workers) |workers| {
        workers.deinit(allocator);
        allocator.destroy(workers);
    }

    if (host.panels) |panels| allocator.free(panels);

    allocator.free(host.samples);
    allocator.free(host.band);
    allocator.free(host.activations);
}

pub fn data(host: *const Host, region: Region) []f32 {
    assert(region.offset + region.size() <= host.activations.len);
    assert(region.size() > 0);
    assert(host.weights.len > 0);

    return host.activations[region.offset..][0..region.size()];
}

pub fn weights_write(host: *const Host, first: u32, values: []const f32) Error!void {
    assert(values.len > 0);
    assert(first >= host.panels_end);
    assert(first + values.len <= host.weights.len);

    @memcpy(host.weights[first..][0..values.len], values);
}

pub fn write(host: *const Host, region: Region, values: []const f32) Error!void {
    assert(values.len == region.size());
    assert(region.offset + region.size() <= host.activations.len);

    @memcpy(host.data(region), values);
}

pub fn read(host: *const Host, region: Region, values: []f32) Error!void {
    assert(values.len == region.size());
    assert(region.offset + region.size() <= host.activations.len);

    @memcpy(values, host.data(region));
}

pub fn exposure_set(host: *Host, gain: f32) Error!void {
    assert(gain >= 1);
    assert(std.math.isFinite(gain));

    host.gain = gain;
}

pub fn write_bytes(host: *const Host, region: Region, bytes: []const u8) Error!void {
    assert(bytes.len == region.size() * @sizeOf(f32));
    assert(region.offset + region.size() <= host.activations.len);

    @memcpy(std.mem.sliceAsBytes(host.data(region)), bytes);
}

pub fn read_bytes(host: *const Host, region: Region, bytes: []u8) Error!void {
    assert(bytes.len == region.size() * @sizeOf(f32));
    assert(region.offset + region.size() <= host.activations.len);

    @memcpy(bytes, std.mem.sliceAsBytes(host.data(region)));
}

pub fn states_reset(host: *const Host, matting: *const Matting) void {
    assert(matting.regions.states.len > 0);
    assert(host.activations.len == matting.activation_size);

    for (matting.regions.states) |region| {
        @memset(host.data(region), 0);
    }

    if (matting.regions.frames) |frames| @memset(host.data(frames.subject), 1);
}

pub fn run(host: *const Host, operations: []const program.Operation) Error!void {
    assert(operations.len > 0);
    assert(operations.len <= program.operations_max);

    var index: usize = 0;

    while (index < operations.len) : (index += 1) {
        const operation = &operations[index];
        const next = if (index + 1 < operations.len) &operations[index + 1] else null;

        if (fusion_of(operation, next)) |successor| {
            host.fused(.{ .operation = operation, .successor = successor });
            index += 1;
        } else {
            host.execute(operation);
        }
    }
}

fn fusion_of(
    operation: *const program.Operation,
    next: ?*const program.Operation,
) ?*const program.Operation {
    assert(@backingInt(operation.*) < @typeInfo(program.Operation).@"union".field_names.len);

    if (next) |successor| assert(successor != operation);

    const successor = next orelse return null;

    const fusable = switch (operation.*) {
        .dense => |*arguments| switch (successor.*) {
            .recurrent_reset => |*step| std.meta.eql(step.gates, arguments.output),
            .recurrent_update => |*step| std.meta.eql(step.candidate, arguments.output),
            else => false,
        },
        .depthwise => |*arguments| switch (successor.*) {
            .excitation => |*step| excitation_fusable(step, arguments),
            else => false,
        },
        else => false,
    };

    return if (fusable) successor else null;
}

fn excitation_fusable(step: *const program.Excitation, filter: *const program.Convolution) bool {
    assert(step.tensor.size() > 0);
    assert(filter.output.size() > 0);

    if (!std.meta.eql(step.tensor, filter.output)) return false;

    return depthwise_tiling(filter.output).line_size == filter.output.height;
}

fn recurrent_step(operation: *const program.Operation) bool {
    assert(@backingInt(operation.*) < @typeInfo(program.Operation).@"union".field_names.len);
    assert(program.operations_max > 0);

    return switch (operation.*) {
        .recurrent_reset, .recurrent_update => true,
        else => false,
    };
}

fn fused(host: *const Host, fusion: Fusion) void {
    assert(fusion_of(fusion.operation, fusion.successor) != null);
    assert(host.activations.len > 0);

    const operation = fusion.operation;
    const successor = fusion.successor;

    host.prepare(operation);
    host.dispatch(&.{ .host = host, .next = successor, .operation = operation, .phase = .whole });

    if (successor.* == .excitation) host.excitation_finish(successor, &successor.excitation);
}

pub fn execute(host: *const Host, operation: *const program.Operation) void {
    assert(host.activations.len > 0);
    assert(host.weights.len > 0);

    switch (operation.*) {
        .activate => |*arguments| host.activate(arguments),
        .add => |*arguments| host.add(arguments),
        .attention => |*arguments| host.attention(arguments),
        .channel_affine => |*arguments| host.channel_affine(arguments),
        .codebook => |*arguments| host.codebook(arguments),
        .convolution_causal => |*arguments| host.convolution_causal(arguments),
        .crop => |*arguments| host.crop(arguments),
        .convolution_transposed => |*arguments| host.convolution_transposed(arguments),
        .depth_blur => |*arguments| host.depth_blur(arguments),
        .depth_foreground => |*arguments| host.depth_foreground(arguments),
        .depth_statistics => |*arguments| host.depth_statistics(arguments),
        .excitation => |*arguments| host.excitation(operation, arguments),
        .gate => |*arguments| host.gate(operation, arguments),
        .gru => |*arguments| host.gru(arguments),
        .history => |*arguments| host.history(arguments),
        .instance_modulate => |*arguments| host.instance_modulate(arguments),
        .keypoints => |*arguments| host.keypoints(arguments),
        .layer_norm => |*arguments| host.layer_norm(arguments),
        .linear_grouped => |*arguments| host.linear_grouped(arguments),
        .motion_field => |*arguments| host.motion_field(arguments),
        .motion_input => |*arguments| host.motion_input(arguments),
        .paste => |*arguments| host.paste(arguments),
        .patch_context => |*arguments| host.patch_context(arguments),
        .patch_gate => |*arguments| host.patch_gate(arguments),
        .patch_softmax => |*arguments| host.patch_softmax(arguments),
        .pixel_shuffle => |*arguments| host.pixel_shuffle(arguments),
        .plane_copy => |*arguments| host.plane_copy(arguments),
        .pool_max => |*arguments| host.pool_max(arguments),
        .recolor => |*arguments| host.recolor(arguments),
        .response_norm => |*arguments| host.response_norm(arguments),
        .rotary => |*arguments| host.rotary(arguments),
        .softmax => |*arguments| host.softmax(arguments),
        .transpose => |*arguments| host.transpose(arguments),
        .unfold => |*arguments| host.unfold(arguments),
        .upsample => |*arguments| host.upsample(arguments),
        .volume => |*arguments| host.volume(arguments),
        .volume_sample => |*arguments| host.volume_sample(arguments),
        else => host.dispatch_whole(operation),
    }
}

fn dispatch_whole(host: *const Host, operation: *const program.Operation) void {
    assert(host.activations.len > 0);
    assert(host.weights.len > 0);

    host.prepare(operation);
    host.dispatch(&.{ .host = host, .next = null, .operation = operation, .phase = .whole });
}

fn dispatch(host: *const Host, task: *const Task) void {
    assert(task.host == host);
    assert(host.activations.len > 0);

    const count = chunks_of(task);

    assert(count > 0);
    assert(count <= Workers.chunks_max);

    if (count > 1) {
        if (host.workers) |workers| {
            const chunks: Workers.Chunks = .{ .context = task, .count = count, .run = task_run };

            return workers.run(&.{ .chunks = chunks });
        }
    }

    for (0..count) |index| {
        const scratch: cpu.Scratch = .{
            .band = host.band,
            .part = .{ .count = count, .index = @intCast(index) },
            .samples = host.samples,
        };

        host.chunk_execute(task, scratch);
    }
}

fn task_run(context: *const anyopaque, scratch: cpu.Scratch) void {
    assert(scratch.part.index < scratch.part.count);
    assert(scratch.part.count <= Workers.chunks_max);

    const task: *const Task = @ptrCast(@alignCast(context));

    task.host.chunk_execute(task, scratch);
}

fn chunk_execute(host: *const Host, task: *const Task, scratch: cpu.Scratch) void {
    assert(scratch.part.index < scratch.part.count);
    assert(scratch.part.count == chunks_of(task));

    const part = scratch.part;

    switch (task.operation.*) {
        .blur => |*arguments| host.blur(arguments, part),
        .channel_mean => |*arguments| host.channel_mean(arguments, part),
        .composite => |*arguments| host.composite(arguments, scratch),
        .convolution => |*arguments| host.convolution(arguments, scratch),
        .covariance => |*arguments| host.covariance(arguments, part),
        .dense => |*arguments| host.dense(arguments, task.next, scratch),
        .depthwise => |*arguments| host.depthwise(arguments, task.next, scratch),
        .excitation => |*arguments| host.excitation_chunk(arguments, task.phase, part),
        .gate => |*arguments| host.gate_chunk(arguments, task.phase, part),
        .guided_apply => |*arguments| host.guided_apply(arguments, part),
        .guided_gather => |*arguments| host.guided_gather(arguments, part),
        .guided_solve => |*arguments| host.guided_solve(arguments, part),
        .mask => |*arguments| host.mask(arguments, part),
        .normalize => |*arguments| host.normalize(arguments, part),
        .offset => |*arguments| host.offset(arguments, part),
        .patches => |*arguments| host.patches(arguments, part),
        .pointwise => |*arguments| host.pointwise(arguments, part),
        .pool => |*arguments| host.pool(arguments, part),
        .product => |*arguments| host.product(arguments, part),
        .recurrent_reset => |*arguments| host.recurrent_reset(arguments, part),
        .recurrent_update => |*arguments| host.recurrent_update(arguments, part),
        .rectified => |*arguments| host.rectified(arguments, part),
        .refine => |*arguments| host.refine(arguments, scratch),
        .resize => |*arguments| host.resize(arguments, part),
        .unpack => |*arguments| host.unpack(arguments, part),
        .activate,
        .add,
        .attention,
        .channel_affine,
        .codebook,
        .convolution_causal,
        .convolution_transposed,
        .crop,
        .depth_blur,
        .depth_foreground,
        .depth_statistics,
        .gru,
        .history,
        .instance_modulate,
        .keypoints,
        .layer_norm,
        .linear_grouped,
        .motion_field,
        .motion_input,
        .paste,
        .patch_context,
        .patch_gate,
        .patch_softmax,
        .pixel_shuffle,
        .plane_copy,
        .pool_max,
        .recolor,
        .response_norm,
        .rotary,
        .softmax,
        .transpose,
        .unfold,
        .upsample,
        .volume,
        .volume_sample,
        => unreachable,
    }
}

fn chunks_of(task: *const Task) u32 {
    assert(@backingInt(task.phase) < @typeInfo(Phase).@"enum".field_names.len);
    assert(task.host.activations.len > 0);

    const result: u32 = switch (task.operation.*) {
        .blur => |*arguments| blur_chunks(arguments),
        .channel_mean => |*arguments| rows_tiling(arguments.output, plane_rows).count(),
        .composite => |*arguments| refine_chunks(arguments.alpha.height),
        .convolution => |*arguments| convolution_tiling(arguments).count(),
        .covariance => |*arguments| flat_chunks(arguments.cross.size()),
        .dense => |*arguments| dense_tiling(arguments).count(),
        .depthwise => |*arguments| depthwise_tiling(arguments.output).count(),
        .excitation => |*arguments| groups_tiling(arguments.tensor).count(),
        .gate => |*arguments| gate_chunks(arguments, task.phase),
        .guided_apply => |*arguments| line_chunks(arguments.alpha.height),
        .guided_gather => |*arguments| line_chunks(arguments.subsampled.height),
        .guided_solve => |*arguments| flat_chunks(arguments.coefficients.plane_size()),
        .mask => |*arguments| line_chunks(arguments.alpha.height),
        .normalize => |*arguments| rows_tiling(arguments.output, plane_rows).count(),
        .offset => |*arguments| flat_chunks(arguments.offset.size()),
        .patches => |*arguments| @min(arguments.output.channels, patches_chunks_max),
        .pointwise => |*arguments| pointwise_tiling(arguments).count(),
        .pool => |*arguments| rows_tiling(arguments.output, plane_rows).count(),
        .product => |*arguments| flat_chunks(arguments.output.size()),
        .recurrent_reset => |*arguments| flat_chunks(arguments.reset.size()),
        .recurrent_update => |*arguments| flat_chunks(arguments.hidden.size()),
        .rectified => |*arguments| rectified_chunks(arguments.output),
        .refine => |*arguments| refine_chunks(arguments.source.height),
        .resize => |*arguments| rows_tiling(arguments.output, stage_lines).count(),
        .unpack => |*arguments| line_chunks(arguments.output.height),
        else => unreachable,
    };

    assert(result > 0);
    assert(result <= Workers.chunks_max);

    return result;
}

fn blur_chunks(operation: *const program.Blur) u32 {
    assert(operation.horizontal <= 1);
    assert(operation.input.size() > 0);

    const lines = if (operation.horizontal == 1) operation.input.height else operation.input.width;

    return line_chunks(lines);
}

fn flat_chunks(size: u32) u32 {
    assert(size > 0);
    assert(elements_per_chunk > 0);

    const result = @divCeil(size, elements_per_chunk);

    assert(result <= Workers.chunks_max);

    return result;
}

fn line_chunks(lines: u32) u32 {
    assert(lines > 0);
    assert(lines <= lines_max);

    return @divCeil(lines, stage_lines);
}

fn refine_chunks(rows: u32) u32 {
    assert(rows > 0);
    assert(rows <= lines_max);

    return @divCeil(rows, refine_rows);
}

fn rows_tiling(region: Region, rows: u32) Tiling {
    assert(region.size() > 0);
    assert(rows > 0);

    return .{
        .domain = .{ .channels = region.channels, .lines = region.height },
        .group_size = 1,
        .line_size = rows,
    };
}

fn gate_chunks(operation: *const program.Gate, phase: Phase) u32 {
    assert(operation.features.size() > 0);
    assert(operation.target.size() > 0);

    const region = if (phase == .means) operation.features else operation.target;

    return groups_tiling(region).count();
}

fn groups_tiling(region: Region) Tiling {
    assert(region.size() > 0);
    assert(region.channels > 0);

    return .{
        .domain = .{ .channels = region.channels, .lines = 1 },
        .group_size = @max(1, @divFloor(elements_per_chunk, region.plane_size())),
        .line_size = 1,
    };
}

fn flat_span(size: u32, part: cpu.Part) cpu.Span {
    assert(size > 0);
    assert(part.index < part.count);

    const first = part.index * elements_per_chunk;

    assert(first < size);

    return .{ .count = @min(elements_per_chunk, size - first), .first = first };
}

fn convolution_tiling(operation: *const program.Convolution) Tiling {
    assert(operation.output.size() > 0);
    assert(operation.window.kernel > 0);

    const banded = convolution_banded(operation);

    return .{
        .domain = .{ .channels = operation.output.channels, .lines = operation.output.height },
        .group_size = operation.output.channels,
        .line_size = if (banded) cpu.band_rows else operation.output.height,
    };
}

fn dense_tiling(operation: *const program.Dense) Tiling {
    comptime assert(dense_rows <= cpu.band_rows);

    assert(operation.output.channels % cpu.block_channels == 0);
    assert(operation.output.size() > 0);

    return .{
        .domain = .{ .channels = operation.output.channels, .lines = operation.output.height },
        .group_size = @min(dense_group_channels, operation.output.channels),
        .line_size = dense_rows,
    };
}

fn depthwise_tiling(output: Region) Tiling {
    assert(output.size() > 0);
    assert(output.width > 0);

    const plane = output.plane_size();
    const small = plane < elements_per_chunk;
    const rows = @max(1, @divFloor(elements_per_chunk, output.width));

    return .{
        .domain = .{ .channels = output.channels, .lines = output.height },
        .group_size = if (small) @divFloor(elements_per_chunk, plane) else 1,
        .line_size = if (small) output.height else rows,
    };
}

fn pointwise_tiling(operation: *const program.Pointwise) Tiling {
    assert(operation.input_count > 0);
    assert(operation.output.channels % cpu.block_channels == 0);

    const channels_input = pointwise_channels_input(operation);
    const fitted = @divFloor(pointwise_group_floats, channels_input);
    const group = @max(cpu.block_channels, std.mem.alignBackward(u32, fitted, cpu.block_channels));
    const group_size = @min(group, operation.output.channels);
    const pixels = @divFloor(pointwise_macs_per_chunk, group_size * channels_input);
    const span = std.mem.alignForward(u32, @max(pixels, 2 * cpu.lanes), 2 * cpu.lanes);

    const domain: Domain = .{
        .channels = operation.output.channels,
        .lines = operation.output.plane_size(),
    };

    return .{ .domain = domain, .group_size = group_size, .line_size = span };
}

fn rectified_chunks(output: Region) u32 {
    assert(output.size() > 0);
    assert(rectified_pairs_per_chunk > 0);

    const pairs = @divFloor(output.plane_size(), 2 * cpu.lanes);
    const bands = @divCeil(pairs, rectified_pairs_per_chunk);
    const result = std.math.clamp(bands, 1, patches_chunks_max);

    assert(result >= 1);

    return result;
}

fn prepare(host: *const Host, operation: *const program.Operation) void {
    assert(host.activations.len > 0);
    assert(host.weights.len > 0);

    switch (operation.*) {
        .composite => |*arguments| host.stretch_prepare(.{
            .input = arguments.blurred.width,
            .resized = arguments.alpha.width,
        }),
        .dense => |*arguments| host.dense_prepare(arguments),
        .refine => |*arguments| host.stretch_prepare(.{
            .input = arguments.slope.width,
            .resized = arguments.source.width,
        }),
        .resize => |*arguments| {
            const input = host.tensor(arguments.input);
            const output = host.tensor(arguments.output);
            const flow: cpu.Flow = .{ .input = &input, .output = &output };

            assert(host.samples.len >= output.shape.width);

            if (arguments.mode == @backingInt(program.ResizeMode.corners)) {
                const corners: cpu.Corners = .{
                    .extent_input = input.shape.width,
                    .extent_resized = output.shape.width,
                };

                for (host.samples[0..output.shape.width], 0..) |*entry, index| {
                    entry.* = cpu.sample_corners(corners, @intCast(index));
                }

                return;
            }

            const axis = cpu.resize_axis(flow, arguments.scale);

            cpu.samples_fill(axis, host.samples[0..output.shape.width]);
        },
        else => {},
    }
}

fn stretch_prepare(host: *const Host, stretch: cpu.Stretch) void {
    assert(host.samples.len >= stretch.resized);
    assert(stretch.input > 0);

    cpu.samples_fill(cpu.axis_stretch(stretch), host.samples[0..stretch.resized]);
}

fn dense_prepare(host: *const Host, operation: *const program.Dense) void {
    assert(operation.segment_count > 0);
    assert(host.samples.len >= operation.output.width);

    const segments = host.segments_of(operation);
    const output = host.tensor(operation.output);

    cpu.samples_prepare(segments.items[0..operation.segment_count], &output, host.samples);
}

pub fn block_of(total: u32, part: cpu.Part) Block {
    assert(part.count > 0);
    assert(part.index < part.count);
    assert(total <= lines_max);

    const first: u32 = @intCast(@divFloor(@as(u64, total) * part.index, part.count));
    const last: u32 = @intCast(@divFloor(@as(u64, total) * (part.index + 1), part.count));

    assert(first <= last);
    assert(last <= total);

    return .{ .first = first, .last = last };
}

fn tensor(host: *const Host, region: Region) Tensor {
    assert(region.offset + region.size() <= host.activations.len);
    assert(region.channels > 0);
    assert(region.channels <= program.channels_max);

    const shape: Tensor.Shape = .{
        .channels = region.channels,
        .height = region.height,
        .width = region.width,
    };

    return Tensor.init(host.data(region), shape);
}

fn layer(host: *const Host, parameters: program.Parameters) cpu.Layer {
    assert(parameters.weights + parameters.weights_count <= host.weights.len);
    assert(parameters.bias + parameters.bias_count <= host.weights.len);

    const bias: ?[]const f32 = if (parameters.bias_count > 0)
        host.weights[parameters.bias..][0..parameters.bias_count]
    else
        null;

    return .{
        .activation = @fromBackingInt(parameters.activation),
        .bias = bias,
        .weights = host.weights[parameters.weights..][0..parameters.weights_count],
    };
}

fn geometry_of(window: program.Window) cpu.Geometry {
    assert(window.kernel > 0);
    assert(window.stride > 0);

    return .{
        .dilation = window.dilation,
        .groups = window.groups,
        .kernel = window.kernel,
        .padding = window.padding,
        .stride = window.stride,
    };
}

fn pool(host: *const Host, flow: *const program.Flow, part: cpu.Part) void {
    assert(flow.input.channels == flow.output.channels);
    assert(part.index < part.count);

    const input = host.tensor(flow.input);
    const output = host.tensor(flow.output);
    const stripe = rows_tiling(flow.output, plane_rows).stripe(part.index);

    cpu.average_pool_stripe(.{ .input = &input, .output = &output }, stripe);
}

fn pool_max(host: *const Host, flow: *const program.Flow) void {
    const input = host.tensor(flow.input);
    const output = host.tensor(flow.output);

    assert(input.shape.channels == output.shape.channels);
    assert(flow.input.disjoint(flow.output.range()));

    cpu.pool_max(.{ .input = &input, .output = &output });
}

fn patches(host: *const Host, operation: *const program.Patches, part: cpu.Part) void {
    const input = host.tensor(operation.input);
    const output = host.tensor(operation.output);

    assert(operation.kernel > 0);
    assert(operation.input.disjoint(operation.output.range()));
    assert(part.index < part.count);

    const patch: cpu.Patch = .{
        .kernel = operation.kernel,
        .origin = operation.origin,
        .stride = operation.stride,
    };

    cpu.patches(.{ .input = &input, .output = &output }, patch, part);
}

fn rectified(host: *const Host, operation: *const program.Rectified, part: cpu.Part) void {
    const parameters = operation.parameters;
    const rows = cpu.rectified_rows(operation.output.channels);

    assert(parameters.bias_count == rows);
    assert(parameters.weights_count == rows * operation.input.channels);
    assert(operation.slopes + rows <= host.weights.len);
    assert(part.index < part.count);

    const input = host.tensor(operation.input);
    const output = host.tensor(operation.output);
    const residual = host.tensor(operation.residual);
    const present = operation.residual_present == 1;

    const rectifier: cpu.Rectifier = .{
        .bias = host.weights[parameters.bias..][0..rows],
        .residual = if (present) &residual else null,
        .slopes = host.weights[operation.slopes..][0..rows],
        .weights = host.weights[parameters.weights..][0..parameters.weights_count],
    };

    cpu.rectified(.{ .input = &input, .output = &output }, &rectifier, part);
}

fn channel_mean(host: *const Host, flow: *const program.Flow, part: cpu.Part) void {
    assert(flow.output.channels == 1);
    assert(flow.input.same_plane(flow.output.plane()));
    assert(part.index < part.count);

    const input = host.tensor(flow.input);
    const rows = rows_tiling(flow.output, plane_rows).stripe(part.index).rows;
    const first = rows.first * flow.output.width;
    const pixels = host.data(flow.output)[first..][0 .. rows.count * flow.output.width];
    const count: f32 = @floatFromInt(input.shape.channels);

    @memset(pixels, 0);

    for (0..input.shape.channels) |channel| {
        const values = input.plane(@intCast(channel))[first..][0..pixels.len];

        for (pixels, values) |*sum, value| {
            sum.* += value;
        }
    }

    for (pixels) |*sum| {
        sum.* /= count;
    }
}

fn convolution(
    host: *const Host,
    operation: *const program.Convolution,
    scratch: cpu.Scratch,
) void {
    const input = host.tensor(operation.input);
    const output = host.tensor(operation.output);
    const layer_value = host.layer(operation.parameters);
    const geometry = geometry_of(operation.window);
    const flow: cpu.Flow = .{ .input = &input, .output = &output };

    assert(operation.input.disjoint(operation.output.range()));
    assert(scratch.part.index < scratch.part.count);

    if (!convolution_banded(operation)) return cpu.convolution(flow, &layer_value, &geometry);

    const stripe = convolution_tiling(operation).stripe(scratch.part.index);

    cpu.convolution_stripe(flow, &layer_value, &geometry, scratch.band, stripe);
}

fn depthwise(
    host: *const Host,
    operation: *const program.Convolution,
    next: ?*const program.Operation,
    scratch: cpu.Scratch,
) void {
    assert(operation.input.disjoint(operation.output.range()));
    assert(scratch.part.index < scratch.part.count);

    if (next) |successor| assert(successor.* == .excitation);

    const input = host.tensor(operation.input);
    const output = host.tensor(operation.output);
    const layer_value = host.layer(operation.parameters);
    const geometry = geometry_of(operation.window);
    const stripe = depthwise_tiling(operation.output).stripe(scratch.part.index);
    const flow: cpu.Flow = .{ .input = &input, .output = &output };

    cpu.depthwise_stripe(flow, &layer_value, &geometry, scratch.band, stripe);

    const successor = next orelse return;
    const pooled = host.data(successor.excitation.scratch)[0..output.shape.channels];

    assert(stripe.rows.count == operation.output.height);

    cpu.average_channels(&output, pooled, stripe.channels);
}

fn pointwise(host: *const Host, operation: *const program.Pointwise, part: cpu.Part) void {
    assert(operation.input_count > 0);
    assert(operation.input_count <= program.pointwise_inputs_max);
    assert(part.index < part.count);

    var inputs: [program.pointwise_inputs_max]Tensor = undefined;

    for (operation.inputs[0..operation.input_count], 0..) |region, index| {
        inputs[index] = host.tensor(region);
    }

    const output = host.tensor(operation.output);
    const layer_value = host.layer(operation.parameters);
    const residual = host.tensor(operation.residual);
    const present = operation.residual_present == 1;
    const stripe = pointwise_tiling(operation).stripe(part.index);
    const area: cpu.Area = .{ .channels = stripe.channels, .pixels = stripe.rows };

    cpu.pointwise_area(&.{
        .area = area,
        .inputs = inputs[0..operation.input_count],
        .layer = &layer_value,
        .output = &output,
        .residual = if (present) &residual else null,
        .weights = &host.weights_of(operation.parameters),
    });
}

fn segments_of(host: *const Host, operation: *const program.Dense) Segments {
    assert(operation.segment_count > 0);
    assert(operation.segment_count <= program.dense_segments_max);

    var segments: Segments = .{ .items = undefined };

    for (operation.segments[0..operation.segment_count], 0..) |segment, index| {
        segments.items[index] = .{
            .tensor = host.tensor(segment.region),
            .upsampled = segment.upsampled == 1,
        };
    }

    return segments;
}

fn dense(
    host: *const Host,
    operation: *const program.Dense,
    next: ?*const program.Operation,
    scratch: cpu.Scratch,
) void {
    assert(operation.segment_count > 0);
    assert(scratch.part.index < scratch.part.count);

    if (next) |successor| assert(recurrent_step(successor));

    const segments = host.segments_of(operation);
    const output = host.tensor(operation.output);
    const layer_value = host.layer(operation.parameters);
    const stripe = dense_tiling(operation).stripe(scratch.part.index);

    const shared: cpu.Scratch = .{
        .band = scratch.band,
        .part = scratch.part,
        .samples = host.samples,
    };

    cpu.dense_stripe(
        segments.items[0..operation.segment_count],
        &output,
        &layer_value,
        &host.weights_of(operation.parameters),
        &shared,
        stripe,
    );

    const successor = next orelse return;

    switch (successor.*) {
        .recurrent_reset => |*step| host.reset_stripe(step, stripe),
        .recurrent_update => |*step| host.update_stripe(step, stripe),
        else => unreachable,
    }
}

fn reset_stripe(host: *const Host, operation: *const program.Recurrent, stripe: cpu.Stripe) void {
    assert(operation.gates.channels == 2 * operation.hidden.channels);
    assert(stripe.channels.end() <= operation.gates.channels);

    const channels = operation.hidden.channels;

    if (stripe.channels.first >= channels) return;

    const gates = host.tensor(operation.gates);
    const hidden = host.tensor(operation.hidden);
    const reset = host.tensor(operation.reset);
    const width = operation.hidden.width;
    const first = stripe.rows.first * width;
    const count = stripe.rows.count * width;

    for (stripe.channels.first..@min(stripe.channels.end(), channels)) |channel| {
        const values = reset.plane(@intCast(channel))[first..][0..count];
        const resets = gates.plane(@intCast(channel))[first..][0..count];
        const previous = hidden.plane(@intCast(channel))[first..][0..count];

        for (values, resets, previous) |*value, gate_value, state| {
            value.* = gate_value * state;
        }
    }
}

fn update_stripe(host: *const Host, operation: *const program.Recurrent, stripe: cpu.Stripe) void {
    assert(operation.gates.channels == 2 * operation.hidden.channels);
    assert(stripe.channels.end() <= operation.candidate.channels);

    const channels = operation.hidden.channels;
    const gates = host.tensor(operation.gates);
    const hidden = host.tensor(operation.hidden);
    const candidate = host.tensor(operation.candidate);
    const width = operation.hidden.width;
    const first = stripe.rows.first * width;
    const count = stripe.rows.count * width;

    for (stripe.channels.first..stripe.channels.end()) |channel| {
        const states = hidden.plane(@intCast(channel))[first..][0..count];
        const updates = gates.plane(@intCast(channels + channel))[first..][0..count];
        const proposals = candidate.plane(@intCast(channel))[first..][0..count];

        for (states, updates, proposals) |*value, update, proposal| {
            value.* = (1 - update) * value.* + update * proposal;
        }
    }
}

fn excitation(
    host: *const Host,
    operation: *const program.Operation,
    arguments: *const program.Excitation,
) void {
    assert(operation.* == .excitation);
    assert(arguments.scratch.size() >= 2 * arguments.tensor.channels);

    host.dispatch(&.{ .host = host, .next = null, .operation = operation, .phase = .means });
    host.excitation_finish(operation, arguments);
}

fn excitation_finish(
    host: *const Host,
    operation: *const program.Operation,
    arguments: *const program.Excitation,
) void {
    assert(operation.* == .excitation);
    assert(arguments.scratch.disjoint(arguments.tensor.range()));

    const squeeze = host.layer(arguments.squeeze);
    const expand = host.layer(arguments.expand);
    const channels = arguments.tensor.channels;
    const reduced: u32 = @intCast(@divExact(squeeze.weights.len, channels));
    const scratch = host.data(arguments.scratch);
    const pooled = scratch[0..channels];
    const hidden = scratch[channels..][0..reduced];

    cpu.dense_vector(&squeeze, pooled, hidden);
    cpu.dense_vector(&expand, hidden, pooled);
    host.dispatch(&.{ .host = host, .next = null, .operation = operation, .phase = .scales });
}

fn excitation_chunk(
    host: *const Host,
    operation: *const program.Excitation,
    phase: Phase,
    part: cpu.Part,
) void {
    assert(phase != .whole);
    assert(part.index < part.count);

    const target = host.tensor(operation.tensor);
    const pooled = host.data(operation.scratch)[0..target.shape.channels];
    const stripe = groups_tiling(operation.tensor).stripe(part.index);

    switch (phase) {
        .means => cpu.average_channels(&target, pooled, stripe.channels),
        .scales => cpu.channels_scale_span(&target, pooled, stripe.channels),
        .whole => unreachable,
    }
}

fn gate(
    host: *const Host,
    operation: *const program.Operation,
    arguments: *const program.Gate,
) void {
    assert(operation.* == .gate);
    assert(arguments.scratch.size() >= arguments.features.channels + arguments.target.channels);

    const layer_value = host.layer(arguments.parameters);
    const scratch = host.data(arguments.scratch);
    const pooled = scratch[0..arguments.features.channels];
    const scales = scratch[arguments.features.channels..][0..arguments.target.channels];

    host.dispatch(&.{ .host = host, .next = null, .operation = operation, .phase = .means });
    cpu.dense_vector(&layer_value, pooled, scales);
    host.dispatch(&.{ .host = host, .next = null, .operation = operation, .phase = .scales });
}

fn gate_chunk(
    host: *const Host,
    operation: *const program.Gate,
    phase: Phase,
    part: cpu.Part,
) void {
    assert(phase != .whole);
    assert(part.index < part.count);

    const features = host.tensor(operation.features);
    const scratch = host.data(operation.scratch);

    switch (phase) {
        .means => {
            const stripe = groups_tiling(operation.features).stripe(part.index);
            const pooled = scratch[0..features.shape.channels];

            cpu.average_channels(&features, pooled, stripe.channels);
        },
        .scales => {
            const target = host.tensor(operation.target);
            const stripe = groups_tiling(operation.target).stripe(part.index);
            const scales = scratch[features.shape.channels..][0..target.shape.channels];

            cpu.channels_scale_span(&target, scales, stripe.channels);
        },
        .whole => unreachable,
    }
}

fn normalize(host: *const Host, flow: *const program.Flow, part: cpu.Part) void {
    assert(flow.input.channels == 3);
    assert(flow.output.channels == 3);
    assert(part.index < part.count);

    const input = host.tensor(flow.input);
    const output = host.tensor(flow.output);
    const stripe = rows_tiling(flow.output, plane_rows).stripe(part.index);
    const width = flow.output.width;
    const first = stripe.rows.first * width;
    const count = stripe.rows.count * width;

    for (stripe.channels.first..stripe.channels.end()) |channel| {
        const mean: f32 = program.normalize_mean[channel];
        const deviation: f32 = program.normalize_deviation[channel];
        const targets = output.plane(@intCast(channel))[first..][0..count];
        const sources = input.plane(@intCast(channel))[first..][0..count];

        for (targets, sources) |*value, raw| {
            const centered: f32 = raw - mean;

            value.* = centered / deviation;
        }
    }
}

fn product(host: *const Host, operation: *const program.Product, part: cpu.Part) void {
    assert(operation.output.disjoint(operation.left.range()));
    assert(part.index < part.count);
    assert(operation.left.size() == operation.output.size());

    const span = flat_span(operation.output.size(), part);
    const output = host.data(operation.output)[span.first..span.end()];
    const left = host.data(operation.left)[span.first..span.end()];

    if (operation.right.size() == operation.output.size()) {
        const right = host.data(operation.right)[span.first..span.end()];

        for (output, left, right) |*value, left_value, right_value| {
            value.* = left_value * right_value;
        }

        return;
    }

    assert(operation.right.channels == 1);
    assert(operation.right.same_plane(operation.output.plane()));

    const right = host.data(operation.right);
    const plane = operation.output.plane_size();

    for (output, left, span.first..) |*value, left_value, index| {
        value.* = left_value * right[index % plane];
    }
}

fn covariance(host: *const Host, operation: *const program.Covariance, part: cpu.Part) void {
    assert(operation.guide.size() == operation.cross.size());
    assert(part.index < part.count);
    assert(operation.target.size() == operation.cross.size());

    const span = flat_span(operation.cross.size(), part);
    const cross = host.data(operation.cross)[span.first..span.end()];
    const guides = host.data(operation.guide)[span.first..span.end()];
    const targets = host.data(operation.target)[span.first..span.end()];

    for (cross, guides, targets) |*value, guide, target| {
        value.* -= guide * target;
    }
}

fn guided_gather(host: *const Host, operation: *const program.GuidedGather, part: cpu.Part) void {
    assert(operation.subsampled.channels == cpu.guided_subsampled_count);
    assert(operation.image.same_plane(operation.alpha.plane()));
    assert(part.index < part.count);

    const subsampled = host.tensor(operation.subsampled);
    const image = host.tensor(operation.image);
    const alphas = host.data(operation.alpha);
    const rows = block_of(operation.subsampled.height, part);
    const width = operation.subsampled.width;

    for (rows.first..rows.last) |row| {
        for (0..width) |column| {
            const cell: GuidedCell = .{ .column = @intCast(column), .row = @intCast(row) };
            const block = guided_block(&image, alphas, cell);
            const index = row * width + column;

            for (block.color, 0..) |level, channel| {
                subsampled.plane(@intCast(channel))[index] = level;
            }

            subsampled.plane(3)[index] = block.alpha;
        }
    }
}

fn guided_block(image: *const Tensor, alphas: []const f32, cell: GuidedCell) GuidedBlock {
    assert(alphas.len == image.shape.height * image.shape.width);
    assert(cell.row * 2 < image.shape.height);

    const row_end = @min(cell.row * 2 + 2, image.shape.height);
    const column_end = @min(cell.column * 2 + 2, image.shape.width);
    var block: GuidedBlock = .{ .alpha = 0, .color = @splat(0) };
    var count: f32 = 0;

    for (cell.row * 2..row_end) |row| {
        for (cell.column * 2..column_end) |column| {
            const index = row * image.shape.width + column;

            for (&block.color, 0..) |*level, channel| {
                level.* += image.plane(@intCast(channel))[index];
            }

            block.alpha += alphas[index];
            count += 1;
        }
    }

    assert(count > 0);

    for (&block.color) |*level| level.* /= count;

    block.alpha /= count;

    return block;
}

fn guided_solve(host: *const Host, operation: *const program.GuidedSolve, part: cpu.Part) void {
    assert(operation.subsampled.same_plane(operation.coefficients.plane()));
    assert(operation.epsilon > 0);
    assert(part.index < part.count);

    const subsampled = host.tensor(operation.subsampled);
    const coefficients = host.tensor(operation.coefficients);
    const span = flat_span(operation.coefficients.plane_size(), part);
    const epsilon = operation.epsilon * host.gain * host.gain;
    const width = operation.subsampled.width;

    for (span.first..span.end()) |index| {
        const cell: GuidedCell = .{
            .column = @intCast(index % width),
            .row = @intCast(@divFloor(index, width)),
        };

        const means = guided_window(&subsampled, cell, operation.radius);
        const values = cpu.guided_coefficients(&means, epsilon);

        for (values, 0..) |value, channel| coefficients.plane(@intCast(channel))[index] = value;
    }
}

fn guided_window(
    subsampled: *const Tensor,
    cell: GuidedCell,
    radius: u32,
) [cpu.guided_statistic_count]f32 {
    assert(subsampled.shape.channels == cpu.guided_subsampled_count);
    assert(cell.row < subsampled.shape.height);
    assert(radius > 0);

    const height = subsampled.shape.height;
    const width = subsampled.shape.width;
    const row_end = @min(cell.row + radius + 1, height);
    const column_end = @min(cell.column + radius + 1, width);
    var sums: [cpu.guided_statistic_count]f32 = @splat(0);
    var count: f32 = 0;

    for (cell.row -| radius..row_end) |row| {
        for (cell.column -| radius..column_end) |column| {
            const index = row * width + column;

            const color: [3]f32 = .{
                subsampled.plane(0)[index],
                subsampled.plane(1)[index],
                subsampled.plane(2)[index],
            };

            const values = cpu.guided_statistics(color, subsampled.plane(3)[index]);

            for (&sums, values) |*sum, value| sum.* += value;

            count += 1;
        }
    }

    assert(count > 0);

    for (&sums) |*sum| sum.* /= count;

    return sums;
}

fn guided_apply(host: *const Host, operation: *const program.GuidedApply, part: cpu.Part) void {
    assert(operation.coefficients.channels == cpu.guided_coefficient_count);
    assert(operation.image.same_plane(operation.alpha.plane()));
    assert(part.index < part.count);

    const coefficients = host.tensor(operation.coefficients);
    const image = host.tensor(operation.image);
    const alphas = host.data(operation.alpha);
    const rows = block_of(operation.alpha.height, part);
    const width = operation.alpha.width;

    const vertical_axis = cpu.axis_stretch(
        .{ .input = operation.coefficients.height, .resized = operation.alpha.height },
    );

    const horizontal_axis = cpu.axis_stretch(
        .{ .input = operation.coefficients.width, .resized = width },
    );

    for (rows.first..rows.last) |row| {
        const vertical = cpu.sample(vertical_axis, @intCast(row));

        for (0..width) |column| {
            const horizontal = cpu.sample(horizontal_axis, @intCast(column));
            const index = row * width + column;
            var value: f32 = 0;

            for (0..cpu.guided_coefficient_count) |channel| {
                const plane = coefficients.plane(@intCast(channel));
                const upper = plane[vertical.first * operation.coefficients.width ..];
                const lower = plane[vertical.second * operation.coefficients.width ..];
                const top = upper[horizontal.first] * horizontal.weight_first +
                    upper[horizontal.second] * horizontal.weight_second;
                const bottom = lower[horizontal.first] * horizontal.weight_first +
                    lower[horizontal.second] * horizontal.weight_second;
                const mixed = top * vertical.weight_first + bottom * vertical.weight_second;
                const guide = if (channel < 3) image.plane(@intCast(channel))[index] else 1;

                value += mixed * guide;
            }

            alphas[index] = std.math.clamp(value, 0, 1);
        }
    }
}

fn offset(host: *const Host, operation: *const program.Offset, part: cpu.Part) void {
    assert(operation.slope.size() == operation.offset.size());
    assert(part.index < part.count);
    assert(operation.guide.size() == operation.offset.size());

    const span = flat_span(operation.offset.size(), part);
    const offsets = host.data(operation.offset)[span.first..span.end()];
    const targets = host.data(operation.target)[span.first..span.end()];
    const slopes = host.data(operation.slope)[span.first..span.end()];
    const guides = host.data(operation.guide)[span.first..span.end()];

    for (offsets, targets, slopes, guides) |*value, target, slope, guide| {
        value.* = target - slope * guide;
    }
}

fn recurrent_reset(host: *const Host, operation: *const program.Recurrent, part: cpu.Part) void {
    assert(operation.gates.channels == 2 * operation.hidden.channels);
    assert(part.index < part.count);
    assert(operation.reset.size() == operation.hidden.size());

    const span = flat_span(operation.reset.size(), part);
    const resets = host.data(operation.gates)[span.first..span.end()];
    const hidden = host.data(operation.hidden)[span.first..span.end()];
    const values = host.data(operation.reset)[span.first..span.end()];

    for (values, resets, hidden) |*value, reset, previous| {
        value.* = reset * previous;
    }
}

fn recurrent_update(host: *const Host, operation: *const program.Recurrent, part: cpu.Part) void {
    assert(operation.gates.channels == 2 * operation.hidden.channels);
    assert(part.index < part.count);
    assert(operation.candidate.size() == operation.hidden.size());

    const size = operation.hidden.size();
    const span = flat_span(size, part);
    const updates = host.data(operation.gates)[size..][span.first..span.end()];
    const candidates = host.data(operation.candidate)[span.first..span.end()];
    const hidden = host.data(operation.hidden)[span.first..span.end()];

    for (hidden, updates, candidates) |*value, update, proposal| {
        value.* = (1 - update) * value.* + update * proposal;
    }
}

fn resize(host: *const Host, operation: *const program.Resize, part: cpu.Part) void {
    assert(part.index < part.count);

    const input = host.tensor(operation.input);
    const output = host.tensor(operation.output);

    assert(operation.scale > 0);
    assert(host.samples.len >= output.shape.width);
    assert(operation.resized_height == operation.output.height);
    assert(operation.resized_width == operation.output.width);

    const stripe = rows_tiling(operation.output, stage_lines).stripe(part.index);
    const flow: cpu.Flow = .{ .input = &input, .output = &output };

    const mode: program.ResizeMode = @fromBackingInt(operation.mode);

    switch (mode) {
        .corners => {
            assert(operation.area == 0);

            return cpu.resize_corners_stripe(flow, host.samples[0..output.shape.width], stripe);
        },
        .half_pixel => {},
        .nearest => return cpu.resize_nearest_stripe(flow, stripe),
    }

    if (operation.area == 1) return cpu.resize_area_stripe(flow, operation.scale, stripe);

    const resampling: cpu.Resampling = .{
        .samples = host.samples[0..output.shape.width],
        .scale = operation.scale,
    };

    cpu.resize_stripe(flow, &resampling, stripe);
}

fn refine(host: *const Host, operation: *const program.Refine, scratch: cpu.Scratch) void {
    assert(operation.source.same_plane(operation.alpha.plane()));
    assert(operation.slope.same_plane(operation.offset.plane()));
    assert(scratch.part.index < scratch.part.count);

    const rows = block_of(operation.source.height, scratch.part);

    if (rows.first == rows.last) return;

    const width = operation.source.width;
    const grid = host.grid_of(&.{ operation.slope, operation.offset });
    var lines: Lines = .init(&grid, host.samples[0..width], scratch.band);
    const view = host.refine_view(operation);

    const vertical_axis = cpu.axis_stretch(
        .{ .input = operation.slope.height, .resized = operation.source.height },
    );

    for (rows.first..rows.last) |row| {
        const mix = lines.mix(cpu.sample(vertical_axis, @intCast(row)));

        refine_row(&view, &mix, @intCast(row));
    }
}

fn refine_view(host: *const Host, operation: *const program.Refine) RefineView {
    assert(operation.foreground.channels == 3);
    assert(operation.source.channels == 3);

    const source = host.tensor(operation.source);
    const foreground = host.tensor(operation.foreground);

    return .{
        .alpha = host.data(operation.alpha),
        .ceiling = host.gain,
        .foreground = .{ foreground.plane(0), foreground.plane(1), foreground.plane(2) },
        .source = .{ source.plane(0), source.plane(1), source.plane(2) },
        .width = operation.source.width,
    };
}

fn refine_row(view: *const RefineView, mix: *const Mix, row: u32) void {
    assert((row + 1) * view.width <= view.alpha.len);
    assert(mix.width == view.width);

    const chunk_count = @divFloor(view.width, cpu.lanes);

    for (0..chunk_count) |chunk| {
        refine_chunk(cpu.lanes, view, mix, .{ .column = @intCast(chunk * cpu.lanes), .row = row });
    }

    for (chunk_count * cpu.lanes..view.width) |column| {
        refine_chunk(1, view, mix, .{ .column = @intCast(column), .row = row });
    }
}

fn refine_chunk(comptime width: u32, view: *const RefineView, mix: *const Mix, spot: Spot) void {
    comptime assert(width == 1 or width == cpu.lanes);

    assert(spot.column + width <= view.width);
    assert(mix.width == view.width);

    const Vector = @Vector(width, f32);
    const zero: Vector = @splat(0);
    const one: Vector = @splat(1);
    const ceiling: Vector = @splat(view.ceiling);
    const pixel = spot.row * view.width + spot.column;
    const red: Vector = view.source[0][pixel..][0..width].*;
    const green: Vector = view.source[1][pixel..][0..width].*;
    const blue: Vector = view.source[2][pixel..][0..width].*;
    const sum = red + green + blue;
    const gray = sum / @as(@Vector(width, f32), @splat(3));
    const guide = [4]Vector{ red, green, blue, gray };

    inline for (0..3) |channel| {
        const slope = mix.at(width, .{ .column = spot.column, .plane = channel });
        const offset_value = mix.at(width, .{ .column = spot.column, .plane = 4 + channel });
        const result = slope * guide[channel] + offset_value;
        const lifted = result + guide[channel];

        view.foreground[channel][pixel..][0..width].* = @max(zero, @min(lifted, ceiling));
    }

    const slope = mix.at(width, .{ .column = spot.column, .plane = 3 });
    const offset_value = mix.at(width, .{ .column = spot.column, .plane = 7 });
    const result = slope * guide[3] + offset_value;

    view.alpha[pixel..][0..width].* = @max(zero, @min(result, one));
}

fn grid_of(host: *const Host, regions: []const Region) Grid {
    assert(regions.len > 0);
    assert(regions.len <= 2);

    var grid: Grid = .{
        .height = regions[0].height,
        .plane_count = 0,
        .planes = undefined,
        .width = regions[0].width,
    };

    for (regions) |region| {
        const view = host.tensor(region);

        assert(region.same_plane(regions[0].plane()));

        for (0..region.channels) |channel| {
            assert(grid.plane_count < grid_planes_max);

            grid.planes[grid.plane_count] = view.plane(@intCast(channel));
            grid.plane_count += 1;
        }
    }

    return grid;
}

fn lines_size(width: u32) u32 {
    assert(width > 0);
    assert(width <= lines_max);

    return 2 * grid_planes_max * width;
}

fn unpack(host: *const Host, operation: *const program.Unpack, part: cpu.Part) void {
    assert(operation.output.channels == 3);
    assert(operation.frame.size() * 2 == operation.output.plane_size());
    assert(part.index < part.count);

    const output = host.tensor(operation.output);

    const view: UnpackView = .{
        .bytes = std.mem.sliceAsBytes(host.data(operation.frame)),
        .gain = host.gain,
        .mirror = operation.mirror == 1,
        .planes = .{ output.plane(0), output.plane(1), output.plane(2) },
        .width = operation.output.width,
    };

    const rows = block_of(operation.output.height, part);
    const chunk_count = @divFloor(view.width, cpu.lanes);

    for (rows.first..rows.last) |row| {
        for (0..chunk_count) |chunk| {
            const spot: Spot = .{ .column = @intCast(chunk * cpu.lanes), .row = @intCast(row) };

            unpack_chunk(cpu.lanes, &view, spot);
        }

        for (0..@divExact(view.width - chunk_count * cpu.lanes, 2)) |pair| {
            const column = chunk_count * cpu.lanes + pair * 2;

            unpack_chunk(2, &view, .{ .column = @intCast(column), .row = @intCast(row) });
        }
    }
}

fn unpack_chunk(comptime width: u32, view: *const UnpackView, spot: Spot) void {
    comptime assert(width % 2 == 0);

    assert(spot.column + width <= view.width);
    assert(view.width % 2 == 0);

    const pixel = spot.row * view.width + spot.column;
    const bytes: @Vector(2 * width, u8) = view.bytes[pixel * 2 ..][0 .. 2 * width].*;

    const levels: cpu.LevelsType(width) = .{
        .blue = @floatFromInt(@shuffle(u8, bytes, undefined, chroma_lanes(width, .blue))),
        .luma = @floatFromInt(@shuffle(u8, bytes, undefined, chroma_lanes(width, .luma))),
        .red = @floatFromInt(@shuffle(u8, bytes, undefined, chroma_lanes(width, .red))),
    };

    const gain: @Vector(width, f32) = @splat(view.gain);
    const unscaled = cpu.rgb_lanes(width, levels);
    const colors = .{ unscaled[0] * gain, unscaled[1] * gain, unscaled[2] * gain };

    if (!view.mirror) {
        inline for (view.planes, colors) |plane, color| plane[pixel..][0..width].* = color;

        return;
    }

    const reversed = comptime reversed_lanes(width);
    const target = spot.row * view.width + view.width - spot.column - width;

    inline for (view.planes, colors) |plane, color| {
        plane[target..][0..width].* = @shuffle(f32, color, undefined, reversed);
    }
}

fn chroma_lanes(comptime width: u32, comptime component: Component) @Vector(width, i32) {
    comptime assert(width % 2 == 0);
    comptime assert(width >= 2);

    const byte: i32 = @intCast(@backingInt(component));
    var result: [width]i32 = undefined;

    for (&result, 0..) |*lane, index| {
        const pair: i32 = @intCast(@divFloor(index, 2));
        const within: i32 = @intCast(index % 2);

        lane.* = if (component == .luma) 4 * pair + 2 * within else 4 * pair + byte;
    }

    return result;
}

fn reversed_lanes(comptime width: u32) @Vector(width, i32) {
    comptime assert(width >= 1);
    comptime assert(width <= 2 * cpu.lanes);

    var result: [width]i32 = undefined;

    for (&result, 0..) |*lane, index| {
        lane.* = @intCast(width - 1 - index);
    }

    return result;
}

fn mask(host: *const Host, operation: *const program.Mask, part: cpu.Part) void {
    assert(operation.image.channels == 3);
    assert(operation.output.channels == 4);
    assert(part.index < part.count);

    const image = host.tensor(operation.image);
    const output = host.tensor(operation.output);
    const alphas = host.data(operation.alpha);
    const width = operation.alpha.width;
    const rows = block_of(operation.alpha.height, part);
    const chunk_count = @divFloor(width, cpu.lanes);

    assert(alphas.len == operation.alpha.plane_size());

    const view: MaskView = .{
        .alphas = alphas,
        .images = .{ image.plane(0), image.plane(1), image.plane(2) },
        .outputs = .{ output.plane(0), output.plane(1), output.plane(2), output.plane(3) },
        .width = width,
    };

    for (rows.first..rows.last) |row| {
        for (0..chunk_count) |chunk| {
            const spot: Spot = .{ .column = @intCast(chunk * cpu.lanes), .row = @intCast(row) };

            mask_chunk(cpu.lanes, &view, spot);
        }

        for (chunk_count * cpu.lanes..width) |column| {
            mask_chunk(1, &view, .{ .column = @intCast(column), .row = @intCast(row) });
        }
    }
}

fn mask_chunk(comptime width: u32, view: *const MaskView, spot: Spot) void {
    comptime assert(width == 1 or width == cpu.lanes);

    assert(spot.column + width <= view.width);
    assert(view.outputs[3].len == view.alphas.len);

    const Vector = @Vector(width, f32);
    const zero: Vector = @splat(0);
    const one: Vector = @splat(1);
    const pixel = spot.row * view.width + spot.column;
    const alpha: Vector = view.alphas[pixel..][0..width].*;
    const clear = one - @max(zero, @min(alpha, one));
    const weight = clear * clear * clear;

    inline for (view.images, view.outputs[0..3]) |image, output| {
        const values: Vector = image[pixel..][0..width].*;

        output[pixel..][0..width].* = values * weight;
    }

    view.outputs[3][pixel..][0..width].* = weight;
}

fn blur(host: *const Host, operation: *const program.Blur, part: cpu.Part) void {
    assert(operation.input.same_plane(operation.output.plane()));
    assert(operation.input.disjoint(operation.output.range()));
    assert(part.index < part.count);

    const input = host.tensor(operation.input);
    const output = host.tensor(operation.output);
    const horizontal = operation.horizontal == 1;
    const width = operation.input.width;
    const line_count = if (horizontal) operation.input.height else width;
    const lines = block_of(line_count, part);

    for (0..operation.input.channels) |channel| {
        const source = input.plane(@intCast(channel));
        const target = output.plane(@intCast(channel));

        if (horizontal) {
            const pass: cpu.Pass = .{
                .line = .{ .count = width, .stride = 1 },
                .radius = operation.radius,
            };

            for (lines.first..lines.last) |index| {
                const first = index * width;

                cpu.box_lanes(1, source[first..], target[first..], pass);
            }

            continue;
        }

        const pass: cpu.Pass = .{
            .line = .{ .count = operation.input.height, .stride = width },
            .radius = operation.radius,
        };

        const columns: Columns = .{ .first = lines.first, .last = lines.last };

        blur_columns(&.{ .source = source, .target = target }, pass, columns);
    }
}

fn blur_columns(box: *const Box, pass: cpu.Pass, columns: Columns) void {
    assert(columns.first <= columns.last);
    assert(columns.last <= pass.line.stride);
    assert(box.source.len == box.target.len);
    assert(pass.radius > 0);

    var column = columns.first;

    while (column + cpu.lanes <= columns.last) : (column += cpu.lanes) {
        cpu.box_lanes(cpu.lanes, box.source[column..], box.target[column..], pass);
    }

    while (column < columns.last) : (column += 1) {
        cpu.box_lanes(1, box.source[column..], box.target[column..], pass);
    }
}

fn composite(host: *const Host, operation: *const program.Composite, scratch: cpu.Scratch) void {
    assert(operation.alpha_low < operation.alpha_high);
    assert(operation.frame.size() * 2 == operation.alpha.plane_size());
    assert(operation.background < @typeInfo(program.Background).@"enum".field_names.len);
    assert(scratch.part.index < scratch.part.count);

    const rows = block_of(operation.alpha.height, scratch.part);

    if (rows.first == rows.last) return;

    const view = host.composite_view(operation);
    const kind: program.Background = @fromBackingInt(operation.background);

    if (kind != .blur) {
        for (rows.first..rows.last) |row| {
            switch (kind) {
                inline .color, .image, .none => |tag| {
                    composite_row(tag, &view, .{ .index = @intCast(row), .mix = null });
                },
                .blur => unreachable,
            }
        }

        return;
    }

    const grid = host.grid_of(&.{operation.blurred});
    var lines: Lines = .init(&grid, host.samples[0..view.width], scratch.band);

    const vertical_axis = cpu.axis_stretch(.{
        .input = operation.blurred.height,
        .resized = operation.alpha.height,
    });

    for (rows.first..rows.last) |row| {
        const mix = lines.mix(cpu.sample(vertical_axis, @intCast(row)));

        composite_row(.blur, &view, .{ .index = @intCast(row), .mix = &mix });
    }
}

fn composite_view(host: *const Host, operation: *const program.Composite) CompositeView {
    assert(operation.foreground.channels == 3);
    assert(operation.image.channels == 3);
    assert(operation.source.channels == 3);

    const foreground = host.tensor(operation.foreground);
    const image = host.tensor(operation.image);
    const source = host.tensor(operation.source);

    return .{
        .alpha = host.data(operation.alpha),
        .alpha_low = operation.alpha_low,
        .bytes = std.mem.sliceAsBytes(host.data(operation.frame)),
        .color = operation.color,
        .foreground = .{ foreground.plane(0), foreground.plane(1), foreground.plane(2) },
        .image = .{ image.plane(0), image.plane(1), image.plane(2) },
        .inverse = 1.0 / host.gain,
        .source = .{ source.plane(0), source.plane(1), source.plane(2) },
        .span = operation.alpha_high - operation.alpha_low,
        .width = operation.alpha.width,
    };
}

fn composite_row(
    comptime kind: program.Background,
    view: *const CompositeView,
    row: CompositeRow,
) void {
    assert(view.width % 2 == 0);
    assert((row.index + 1) * view.width <= view.alpha.len);
    assert((row.mix != null) == (kind == .blur));

    const chunk_count = @divFloor(view.width, cpu.lanes);

    for (0..chunk_count) |chunk| {
        const spot: Spot = .{ .column = @intCast(chunk * cpu.lanes), .row = row.index };

        composite_chunk(cpu.lanes, kind, view, row.mix, spot);
    }

    for (0..@divExact(view.width - chunk_count * cpu.lanes, 2)) |pair| {
        const column = chunk_count * cpu.lanes + pair * 2;
        const spot: Spot = .{ .column = @intCast(column), .row = row.index };

        composite_chunk(2, kind, view, row.mix, spot);
    }
}

fn composite_chunk(
    comptime width: u32,
    comptime kind: program.Background,
    view: *const CompositeView,
    mix: ?*const Mix,
    spot: Spot,
) void {
    comptime assert(width % 2 == 0);

    assert(spot.column + width <= view.width);
    assert(view.span > 0);
    assert((mix != null) == (kind == .blur));

    const pixel = spot.row * view.width + spot.column;

    const colors = switch (kind) {
        .none => camera_colors(width, view, spot),
        .blur, .color, .image => matted_colors(width, kind, view, mix, spot),
    };

    view.bytes[pixel * 2 ..][0 .. 2 * width].* = cpu.pack_lanes(width, colors);
}

fn camera_colors(
    comptime width: u32,
    view: *const CompositeView,
    spot: Spot,
) [3]@Vector(width, f32) {
    comptime assert(width % 2 == 0);

    assert(spot.column + width <= view.width);
    assert(view.inverse > 0);

    const pixel = spot.row * view.width + spot.column;
    const Vector = @Vector(width, f32);
    const zero: Vector = @splat(0);
    const one: Vector = @splat(1);
    const inverse: Vector = @splat(view.inverse);
    var colors: [3]Vector = undefined;

    inline for (&colors, 0..) |*color, channel| {
        const camera: Vector = view.source[channel][pixel..][0..width].*;

        color.* = @max(zero, @min(camera * inverse, one));
    }

    return colors;
}

fn matted_colors(
    comptime width: u32,
    comptime kind: program.Background,
    view: *const CompositeView,
    mix: ?*const Mix,
    spot: Spot,
) [3]@Vector(width, f32) {
    comptime assert(kind != .none);

    assert(spot.column + width <= view.width);
    assert(view.span > 0);
    assert((mix != null) == (kind == .blur));

    const Vector = @Vector(width, f32);
    const zero: Vector = @splat(0);
    const one: Vector = @splat(1);
    const pixel = spot.row * view.width + spot.column;
    const raw: Vector = view.alpha[pixel..][0..width].*;
    const lifted = raw - @as(Vector, @splat(view.alpha_low));
    const ramp = lifted / @as(@Vector(width, f32), @splat(view.span));
    const alpha = @max(zero, @min(ramp, one));
    const backdrop = backdrop_of(width, kind, view, mix, spot);
    var colors: [3]Vector = undefined;

    const inverse: Vector = @splat(view.inverse);

    inline for (&colors, 0..) |*color, channel| {
        const estimate: Vector = view.foreground[channel][pixel..][0..width].*;
        const camera: Vector = view.source[channel][pixel..][0..width].*;
        const front = (estimate + alpha * (camera - estimate)) * inverse;
        const back = backdrop[channel];

        color.* = @max(zero, @min(alpha * front + (one - alpha) * back, one));
    }

    return colors;
}

fn backdrop_of(
    comptime width: u32,
    comptime kind: program.Background,
    view: *const CompositeView,
    mix: ?*const Mix,
    spot: Spot,
) [3]@Vector(width, f32) {
    comptime assert(width >= 1);

    assert(spot.column + width <= view.width);
    assert((mix != null) == (kind == .blur));

    const Vector = @Vector(width, f32);
    const pixel = spot.row * view.width + spot.column;

    switch (kind) {
        .color => return .{ @splat(view.color[0]), @splat(view.color[1]), @splat(view.color[2]) },
        .image => return .{
            view.image[0][pixel..][0..width].*,
            view.image[1][pixel..][0..width].*,
            view.image[2][pixel..][0..width].*,
        },
        .blur => {
            const blurred = mix.?;
            const zero: Vector = @splat(0);
            const one: Vector = @splat(1);
            const floor: Vector = @splat(blur_weight_min);
            const weight = @max(blurred.at(width, .{ .column = spot.column, .plane = 3 }), floor);
            const inverse: Vector = @splat(view.inverse);
            var result: [3]Vector = undefined;

            inline for (&result, 0..) |*value, channel| {
                const tap: Tap = .{ .column = spot.column, .plane = channel };
                const sum = blurred.at(width, tap);

                value.* = @max(zero, @min(sum / @as(@Vector(width, f32), weight) * inverse, one));
            }

            return result;
        },
        .none => unreachable,
    }
}

fn kernel_of(kernel: program.Kernel) cpu.Kernel {
    assert(kernel.groups > 0);
    assert(kernel.stride > 0);

    return .{
        .groups = kernel.groups,
        .height = kernel.height,
        .padding = kernel.padding,
        .stride = kernel.stride,
        .width = kernel.width,
    };
}

fn convolution_causal(host: *const Host, operation: *const program.ConvolutionCausal) void {
    const input = host.tensor(operation.input);
    const output = host.tensor(operation.output);
    const layer_value = host.layer(operation.parameters);
    const residual = host.tensor(operation.residual);
    const present = operation.residual_present == 1;

    assert(operation.input.disjoint(operation.output.range()));

    if (present) assert(operation.residual.disjoint(operation.output.range()));

    cpu.convolution_causal(
        .{ .input = &input, .output = &output },
        &layer_value,
        &kernel_of(operation.kernel),
        if (present) &residual else null,
    );
}

fn convolution_transposed(host: *const Host, operation: *const program.ConvolutionTransposed) void {
    const input = host.tensor(operation.input);
    const output = host.tensor(operation.output);
    const layer_value = host.layer(operation.parameters);

    assert(operation.input.disjoint(operation.output.range()));
    assert(operation.kernel.height > 0);

    cpu.convolution_transposed(
        .{ .input = &input, .output = &output },
        &layer_value,
        &kernel_of(operation.kernel),
    );
}

fn gru(host: *const Host, operation: *const program.Gru) void {
    const layer_value = host.layer(operation.parameters);

    assert(operation.hidden.disjoint(operation.input.range()));
    assert(operation.scratch.disjoint(operation.hidden.range()));
    assert(operation.scratch.disjoint(operation.input.range()));

    cpu.gru(&layer_value, &.{
        .hidden = host.data(operation.hidden),
        .input = host.data(operation.input),
        .scratch = host.data(operation.scratch),
    });
}

fn history(host: *const Host, operation: *const program.History) void {
    const frames = host.tensor(operation.history);

    assert(operation.history.disjoint(operation.frame.range()));
    assert(operation.frame.channels == operation.history.channels);
    assert(operation.frame.height == 1);
    assert(operation.frame.width == operation.history.width);

    cpu.history_push(&frames, host.data(operation.frame));
}

fn linear_grouped(host: *const Host, operation: *const program.LinearGrouped) void {
    const layer_value = host.layer(operation.parameters);
    const present = operation.residual_present == 1;

    assert(operation.input.disjoint(operation.output.range()));

    if (present) assert(operation.residual.disjoint(operation.output.range()));

    cpu.linear_grouped(&layer_value, &.{
        .groups = operation.groups,
        .input = host.data(operation.input),
        .output = host.data(operation.output),
        .residual = if (present) host.data(operation.residual) else null,
    });
}

fn layer_norm(host: *const Host, operation: *const program.LayerNorm) void {
    const input = host.tensor(operation.input);
    const axis: program.NormAxis = @fromBackingInt(operation.axis);

    const count = switch (axis) {
        .channels => operation.input.channels,
        .plane => operation.input.plane_size(),
    };

    assert(operation.input.disjoint(operation.output.range()));
    assert(operation.input.size() == operation.output.size());
    assert(operation.gamma + count <= host.weights.len);

    if (operation.beta_present == 1) assert(operation.beta + count <= host.weights.len);

    const normalization: cpu.Normalization = .{
        .beta = if (operation.beta_present == 1) host.weights[operation.beta..][0..count] else null,
        .epsilon = operation.epsilon,
        .gamma = host.weights[operation.gamma..][0..count],
    };

    switch (axis) {
        .channels => cpu.layer_norm_channels(&input, host.data(operation.output), &normalization),
        .plane => cpu.layer_norm(&input, host.data(operation.output), &normalization),
    }
}

fn patch_softmax(host: *const Host, operation: *const program.PatchSoftmax) void {
    assert(operation.scores.channels == 1);
    assert(operation.patch > 0);

    cpu.patch_softmax(host.data(operation.scores), .{
        .height = operation.scores.height,
        .patch = operation.patch,
        .width = operation.scores.width,
    });
}

fn patch_context(host: *const Host, operation: *const program.PatchContext) void {
    assert(operation.scores.channels == 1);
    assert(operation.context.channels == operation.keys.channels);

    const context = host.tensor(operation.context);
    const keys = host.tensor(operation.keys);

    cpu.patch_context(&.{
        .context = &context,
        .keys = &keys,
        .patch = operation.patch,
        .scores = host.data(operation.scores),
    });
}

fn patch_gate(host: *const Host, operation: *const program.PatchGate) void {
    assert(operation.values.size() == operation.output.size());
    assert(operation.context.channels == operation.values.channels);

    const context = host.tensor(operation.context);
    const output = host.tensor(operation.output);
    const values = host.tensor(operation.values);

    cpu.patch_gate(&.{
        .context = &context,
        .output = &output,
        .patch = operation.patch,
        .values = &values,
    });
}

fn softmax(host: *const Host, flow: *const program.Flow) void {
    assert(flow.input.size() == flow.output.size());
    assert(flow.input.disjoint(flow.output.range()));

    const input = host.tensor(flow.input);

    cpu.softmax_channels(&input, host.data(flow.output));
}

fn recolor(host: *const Host, operation: *const program.Recolor) void {
    assert(operation.image.channels == 3);
    assert(operation.classes.channels > 1);

    const image = host.data(operation.image);
    const classes = host.data(operation.classes);
    const plane = operation.image.plane_size();
    const class_plane = operation.classes.plane_size();

    for (0..plane) |pixel_index| {
        const pixel: u32 = @intCast(pixel_index);
        var color: [3]f32 = .{ image[pixel], image[plane + pixel], image[2 * plane + pixel] };

        for (operation.colors) |tint| {
            if (tint.present == 0) continue;

            const class = classes[tint.channel * class_plane ..][0..class_plane];

            const probability = cpu.grid_sample(class, &.{
                .column = pixel % operation.image.width,
                .row = @divFloor(pixel, operation.image.width),
                .source = extent_of(operation.classes),
                .target = extent_of(operation.image),
            });

            const clamped = std.math.clamp(probability, 0, 1);

            const tinting: cpu.Tinting = .{
                .color = color,
                .probability = clamped,
                .target = tint.color,
            };

            color = cpu.recolor_pixel(&tinting);
        }

        for (color, 0..) |value, channel| image[channel * plane + pixel] = value;
    }
}

fn disparity_of(host: *const Host, statistics: Region) cpu.Disparity {
    assert(statistics.size() == 2);
    assert(statistics.offset + 2 <= host.activations.len);

    const values = host.data(statistics);

    return .{ .background = values[1], .person = values[0] };
}

fn depth_statistics(host: *const Host, operation: *const program.DepthStatistics) void {
    assert(operation.alpha.size() == operation.depth.size());
    assert(operation.statistics.size() == 2);

    const sums = cpu.depth_sums(&.{
        .alpha = host.data(operation.alpha),
        .depth = host.data(operation.depth),
    });

    const disparity = sums.disparity();
    const values = host.data(operation.statistics);

    values[0] = disparity.person;
    values[1] = disparity.background;
}

fn extent_of(region: Region) cpu.Grid {
    assert(region.height > 0);
    assert(region.width > 0);

    return .{ .height = region.height, .width = region.width };
}

fn depth_foreground(host: *const Host, operation: *const program.DepthForeground) void {
    assert(operation.alpha.channels == 1);
    assert(operation.depth.channels == 1);

    const disparity = host.disparity_of(operation.statistics);
    const alpha = host.data(operation.alpha);
    const depth = host.data(operation.depth);

    for (alpha, 0..) |*value, index| {
        const value_depth = cpu.grid_sample(depth, &.{
            .column = @intCast(index % operation.alpha.width),
            .row = @intCast(@divFloor(index, operation.alpha.width)),
            .source = extent_of(operation.depth),
            .target = extent_of(operation.alpha),
        });

        value.* = @max(value.*, disparity.foreground(value_depth));
    }
}

fn depth_blur(host: *const Host, operation: *const program.DepthBlur) void {
    assert(operation.far.size() == operation.near.size());
    assert(operation.depth.channels == 1);

    const disparity = host.disparity_of(operation.statistics);
    const far = host.data(operation.far);
    const near = host.data(operation.near);
    const depth = host.data(operation.depth);
    const plane = operation.far.plane_size();

    for (far, near, 0..) |*value, close, index| {
        const pixel = index % plane;

        const value_depth = cpu.grid_sample(depth, &.{
            .column = @intCast(pixel % operation.far.width),
            .row = @intCast(@divFloor(pixel, operation.far.width)),
            .source = extent_of(operation.depth),
            .target = extent_of(operation.far),
        });

        const weight = disparity.far(value_depth);

        value.* = close + weight * (value.* - close);
    }
}

fn attention_length(operation: *const program.Attention) u32 {
    assert(operation.keys.plane_size() == operation.values.plane_size());
    assert(operation.cache_present <= 1);
    assert(operation.cache_roll <= operation.cache_present);

    const cached = if (operation.cache_present == 1) operation.cache_keys.plane_size() else 0;
    const result = cached + operation.keys.plane_size();

    assert(result <= program.attention_keys_max);

    return result;
}

fn attention(host: *const Host, operation: *const program.Attention) void {
    assert(host.band.len >= attention_length(operation));
    assert(operation.output.disjoint(operation.queries.range()));
    assert(operation.output.disjoint(operation.keys.range()));
    assert(operation.output.disjoint(operation.values.range()));

    const queries = host.tensor(operation.queries);
    const keys = host.tensor(operation.keys);
    const values = host.tensor(operation.values);
    const output = host.tensor(operation.output);
    const cache_keys = host.tensor(operation.cache_keys);
    const cache_values = host.tensor(operation.cache_values);
    const cached = operation.cache_present == 1;

    const sequence: cpu.Sequence = .{
        .cache_keys = if (cached) &cache_keys else null,
        .cache_values = if (cached) &cache_values else null,
        .keys = &keys,
        .output = &output,
        .queries = &queries,
        .values = &values,
    };

    const heads: cpu.Heads = .{
        .causal = operation.causal == 1,
        .count = operation.heads,
        .scale = operation.scale,
    };

    cpu.attention(&sequence, heads, host.band);

    if (!cached) return;
    if (operation.cache_roll == 0) return;

    cpu.attention_cache(.{ .cache = &cache_keys, .fresh = &keys });
    cpu.attention_cache(.{ .cache = &cache_values, .fresh = &values });
}

fn codebook(host: *const Host, operation: *const program.Codebook) void {
    assert(operation.entries > 0);
    assert(operation.bias_present <= 1);
    assert(operation.input.disjoint(operation.output.range()));
    assert(host.band.len >= operation.entries + operation.input.channels);

    const entries = operation.entries;
    const depth = operation.input.channels;
    const width = operation.output.channels;
    const input = host.tensor(operation.input);
    const output = host.tensor(operation.output);
    const present = operation.bias_present == 1;

    const search: cpu.Search = .{
        .bias = if (present) host.weights[operation.bias..][0..entries] else null,
        .pool = operation.pool,
        .scores = host.weights[operation.scores..][0 .. depth * entries],
        .table = host.weights[operation.table..][0 .. entries * width],
    };

    cpu.codebook(.{ .input = &input, .output = &output }, &search, host.band);
}

fn rotary(host: *const Host, operation: *const program.Rotary) void {
    assert(operation.tensor.channels % 2 == 0);
    assert(operation.tensor.width <= operation.positions);

    const rotated = host.tensor(operation.tensor);
    const count = @divExact(operation.tensor.channels, 2) * operation.positions;

    cpu.rotate(&rotated, &.{
        .cosines = host.weights[operation.table..][0..count],
        .positions = operation.positions,
        .sines = host.weights[operation.table + count ..][0..count],
    });
}

fn unfold(host: *const Host, operation: *const program.Unfold) void {
    assert(operation.kernel > 0);
    assert(operation.snake_present <= 1);
    assert(operation.input.disjoint(operation.output.range()));

    const channels = operation.input.channels;
    const input = host.tensor(operation.input);
    const output = host.tensor(operation.output);

    const snake: ?cpu.Snake = if (operation.snake_present == 1) .{
        .alpha = host.weights[operation.snake..][0..channels],
        .inverse = host.weights[operation.snake + channels ..][0..channels],
    } else null;

    cpu.unfold(.{ .input = &input, .output = &output }, &.{
        .dilation = operation.dilation,
        .kernel = operation.kernel,
        .origin = operation.origin,
        .snake = snake,
        .stride = operation.stride,
    });
}

fn activate(host: *const Host, operation: *const program.Activate) void {
    assert(operation.input.size() == operation.output.size());
    assert(operation.activation < @typeInfo(cpu.Activation).@"enum".field_names.len);

    const activation: cpu.Activation = @fromBackingInt(operation.activation);

    cpu.activate_flat(activation, host.data(operation.input), host.data(operation.output));
}

fn add(host: *const Host, operation: *const program.Product) void {
    assert(operation.left.size() == operation.output.size());
    assert(operation.right.size() == operation.output.size());

    const output = host.data(operation.output);
    const left = host.data(operation.left);
    const right = host.data(operation.right);

    for (output, left, right) |*value, left_value, right_value| {
        value.* = left_value + right_value;
    }
}

fn plane_copy(host: *const Host, operation: *const program.PlaneCopy) void {
    assert(operation.count > 0);
    assert(operation.output_first + operation.count <= operation.output.plane_size());

    const present = operation.input_present == 1;
    const input = host.tensor(operation.input);
    const output = host.tensor(operation.output);
    const addend_count = operation.output.channels * operation.count;

    if (present) assert(operation.input.disjoint(operation.output.range()));
    if (operation.addend_present == 1) assert(operation.addend + addend_count <= host.weights.len);

    cpu.plane_copy(&output, &.{
        .addend = if (operation.addend_present == 1)
            host.weights[operation.addend..][0..addend_count]
        else
            null,
        .count = operation.count,
        .input = if (present) &input else null,
        .input_first = operation.input_first,
        .output_first = operation.output_first,
    });
}

fn transpose(host: *const Host, flow: *const program.Flow) void {
    const input = host.tensor(flow.input);

    assert(flow.input.disjoint(flow.output.range()));
    assert(flow.input.size() == flow.output.size());

    cpu.transpose(&input, host.data(flow.output));
}

fn volume(host: *const Host, operation: *const program.Volume) void {
    assert(operation.depth > 0);
    assert(operation.kernel == 1 or operation.kernel == 3 or operation.kernel == 7);

    for (0..operation.depth) |index| {
        const depth: u32 = @intCast(index);
        const part = operation.part(depth);

        host.dispatch_whole(&part);

        if (operation.residual_present == 0) continue;
        if (operation.kernel == 1) continue;

        const distance = depth * operation.output_step;
        const output = host.data(operation.output.shifted(distance));
        const residual = host.data(operation.residual.shifted(distance));

        for (output, residual) |*value, addend| value.* += addend;
    }
}

fn crop(host: *const Host, operation: *const program.Crop) void {
    assert(operation.input.channels == 3);
    assert(operation.output.channels == 3);
    assert(operation.matrix.size() == 6);

    const matrix = host.data(operation.matrix)[0..6].*;
    const input = host.data(operation.input);
    const output = host.data(operation.output);
    const plane = operation.output.plane_size();
    const plane_input = operation.input.plane_size();

    for (0..plane) |pixel| {
        const column: f32 = @floatFromInt(pixel % operation.output.width);
        const row: f32 = @floatFromInt(@divFloor(pixel, operation.output.width));
        var sums: [3]f32 = @splat(0);

        for (0..4) |sample| {
            const point = [2]f32{
                2 * column + @as(f32, @floatFromInt(sample & 1)),
                2 * row + @as(f32, @floatFromInt(sample >> 1)),
            };

            const position = motion.affine_apply(&matrix, point);
            const source = operation.input;
            const extent: motion.Plane = .{ .height = source.height, .width = source.width };
            const taps = motion.bilinear_of(position, extent);

            for (&sums, 0..) |*sum, channel| {
                for (taps.indices, taps.weights) |index, weight| {
                    sum.* += weight * input[channel * plane_input + index];
                }
            }
        }

        for (sums, 0..) |sum, channel| output[channel * plane + pixel] = sum * 0.25;
    }
}

fn paste(host: *const Host, operation: *const program.Paste) void {
    assert(operation.face.channels == 3);
    assert(operation.image.channels == 3);
    assert(operation.frame.size() * 2 == operation.image.plane_size());

    const bytes = std.mem.sliceAsBytes(host.data(operation.frame));

    const pasting: Pasting = .{
        .face = host.data(operation.face),
        .image = host.data(operation.image),
        .operation = operation,
    };

    for (0..@divExact(operation.image.plane_size(), 2)) |pair| {
        const left = pasted_color(&pasting, 2 * pair);
        const right = pasted_color(&pasting, 2 * pair + 1);

        bytes[pair * 4 ..][0..4].* = cpu.pack(&.{ .left = left, .right = right });
    }
}

fn pasted_color(pasting: *const Pasting, pixel: usize) [3]f32 {
    assert(pixel < pasting.operation.image.plane_size());
    assert(pasting.face.len == pasting.operation.face.size());

    const operation = pasting.operation;
    const width = operation.image.width;
    const point = [2]f32{ @floatFromInt(pixel % width), @floatFromInt(@divFloor(pixel, width)) };
    const position = motion.affine_apply(&operation.matrix, point);
    const side = operation.face.width;
    const taps = motion.bilinear_of(position, .{ .height = operation.face.height, .width = side });
    const feather = motion.feather_of(position, side);
    const plane_face = operation.face.plane_size();
    const plane_image = operation.image.plane_size();
    var color: [3]f32 = undefined;

    for (&color, 0..) |*value, channel| {
        var sample: f32 = 0;

        for (taps.indices, taps.weights) |index, weight| {
            sample += weight * pasting.face[channel * plane_face + index];
        }

        const base = pasting.image[channel * plane_image + pixel];

        value.* = std.math.clamp(base + feather * (sample - base), 0, 1);
    }

    return color;
}

fn channel_affine(host: *const Host, operation: *const program.ChannelAffine) void {
    assert(operation.input.size() == operation.output.size());
    assert(operation.input.channels % operation.channels == 0);

    const activation: cpu.Activation = @fromBackingInt(operation.activation);
    const input = host.data(operation.input);
    const output = host.data(operation.output);
    const plane = operation.input.plane_size();
    const scale = host.weights[operation.scale..][0..operation.channels];
    const shift = host.weights[operation.shift..][0..operation.channels];

    for (output, input, 0..) |*value, source, index| {
        const channel = @divFloor(index, plane) % operation.channels;

        value.* = cpu.activate(activation, @mulAdd(f32, source, scale[channel], shift[channel]));
    }
}

fn upsample(host: *const Host, flow: *const program.Flow) void {
    assert(flow.output.channels == flow.input.channels);
    assert(flow.output.height == 2 * flow.input.height);
    assert(flow.output.width == 2 * flow.input.width);

    const input = host.data(flow.input);
    const output = host.data(flow.output);
    const width = flow.output.width;
    const plane = flow.output.plane_size();

    for (output, 0..) |*value, index| {
        const channel = @divFloor(index, plane);
        const row = @divFloor(index % plane, width);
        const column = index % width;
        const source = channel * flow.input.plane_size() + @divFloor(row, 2) * flow.input.width +
            @divFloor(column, 2);

        value.* = input[source];
    }
}

fn instance_modulate(host: *const Host, operation: *const program.Modulate) void {
    assert(operation.modulation.channels == 2 * operation.input.channels);
    assert(operation.input.size() == operation.output.size());

    const activation: cpu.Activation = @fromBackingInt(operation.activation);
    const plane = operation.input.plane_size();
    const input = host.data(operation.input);
    const output = host.data(operation.output);
    const modulation = host.data(operation.modulation);
    const channels = operation.input.channels;
    const count: f32 = @floatFromInt(plane);

    for (0..channels) |channel| {
        const values = input[channel * plane ..][0..plane];
        var sum: f32 = 0;

        for (values) |value| sum += value;

        const mean = sum / count;
        var spread: f32 = 0;

        for (values) |value| spread += (value - mean) * (value - mean);

        const deviation: f32 = @sqrt(spread / count + operation.epsilon);
        const scale = 1.0 / deviation;
        const gamma = modulation[channel * plane ..][0..plane];
        const beta = modulation[(channels + channel) * plane ..][0..plane];
        const target = output[channel * plane ..][0..plane];

        for (target, values, gamma, beta) |*value, source, weight, bias| {
            value.* = cpu.activate(activation, @mulAdd(f32, (source - mean) * scale, weight, bias));
        }
    }
}

fn pixel_shuffle(host: *const Host, operation: *const program.Shuffle) void {
    assert(operation.input.size() == operation.output.size());
    assert(operation.input.disjoint(operation.output.range()));

    const activation: cpu.Activation = @fromBackingInt(operation.activation);
    const input = host.data(operation.input);
    const output = host.data(operation.output);

    for (output, 0..) |*value, index| {
        value.* = cpu.activate(activation, input[operation.source(@intCast(index))]);
    }
}

fn response_norm(host: *const Host, operation: *const program.ResponseNorm) void {
    assert(operation.input.size() == operation.output.size());
    assert(operation.input.channels <= response_channels_max);

    const plane = operation.input.plane_size();
    const channels = operation.input.channels;
    const input = host.data(operation.input);
    const output = host.data(operation.output);
    var norms: [response_channels_max]f32 = undefined;
    var total: f32 = 0;

    for (0..channels) |channel| {
        var sum: f32 = 0;

        for (input[channel * plane ..][0..plane]) |value| sum += value * value;

        norms[channel] = @sqrt(sum);
        total += norms[channel];
    }

    const mean = total / @as(f32, @floatFromInt(channels));

    for (0..channels) |channel| {
        const norm: f32 = norms[channel];
        const ratio = norm / (mean + operation.epsilon);
        const gamma = host.weights[operation.gamma + channel];
        const beta = host.weights[operation.beta + channel];
        const source = input[channel * plane ..][0..plane];

        for (output[channel * plane ..][0..plane], source) |*value, x| {
            value.* = gamma * (x * ratio) + beta + x;
        }
    }
}

fn kinematics_of(host: *const Host, region: Region) *[motion.kinematics_count]f32 {
    assert(region.size() == motion.kinematics_count);
    assert(region.offset + region.size() <= host.activations.len);

    return host.data(region)[0..motion.kinematics_count];
}

fn extent_of_volume(region: Region, depth: u32) motion.Extent {
    assert(depth > 1);
    assert(region.size() > 0);

    return .{ .depth = depth, .height = region.height, .width = region.width };
}

fn motion_input(host: *const Host, operation: *const program.MotionInput) void {
    assert(operation.output.channels == operation.depth * motion.motion_channels);
    assert(operation.feature.channels == operation.depth * 4);

    const extent = extent_of_volume(operation.output, operation.depth);
    const kinematics = host.kinematics_of(operation.kinematics);
    const feature = host.data(operation.feature);
    const output = host.data(operation.output);
    const plane = operation.output.plane_size();

    for (0..extent.size()) |index| {
        const depth: u32 = @intCast(@divFloor(index, plane));
        const pixel: u32 = @intCast(index % plane);

        const voxel: motion.Voxel = .{
            .column = pixel % extent.width,
            .depth = depth,
            .row = @divFloor(pixel, extent.width),
        };

        const grid = motion.grid_of(voxel, extent);
        const base = depth * motion.motion_channels;

        for (0..motion.motion_count) |point| {
            const values = motion.motion_values(grid, kinematics, @intCast(point));
            const corners = motion.corners_of(values.position, extent);

            output[(base + point * 5) * plane + pixel] = values.heat;

            for (0..4) |channel| {
                const sample = volume_value(feature, corners, .{
                    .channel = @intCast(channel),
                    .channels = 4,
                    .plane = plane,
                });

                output[(base + point * 5 + 1 + channel) * plane + pixel] = sample;
            }
        }
    }
}

fn volume_value(values: []const f32, corners: motion.Corners, lookup: Lookup) f32 {
    assert(lookup.channel < lookup.channels);
    assert(lookup.plane > 0);
    assert(values.len >= lookup.channels * lookup.plane);
    assert(corners.weights.len == 8);

    var result: f32 = 0;

    for (corners.indices, corners.weights) |index, weight| {
        const depth = @divFloor(index, lookup.plane);
        const pixel = index % lookup.plane;
        const at = (depth * lookup.channels + lookup.channel) * lookup.plane + pixel;

        result += weight * values[at];
    }

    assert(!std.math.isNan(result));

    return result;
}

fn motion_field(host: *const Host, operation: *const program.MotionField) void {
    assert(operation.mask.channels == operation.depth * motion.mask_channels);
    assert(operation.field.channels == operation.depth * 3);

    const extent = extent_of_volume(operation.field, operation.depth);
    const kinematics = host.kinematics_of(operation.kinematics);
    const masks = host.data(operation.mask);
    const field = host.data(operation.field);
    const plane = operation.field.plane_size();

    for (0..extent.size()) |index| {
        const depth: u32 = @intCast(@divFloor(index, plane));
        const pixel: u32 = @intCast(index % plane);
        var logits: [motion.motion_count]f32 = undefined;

        for (&logits, 0..) |*logit, point| {
            logit.* = masks[(depth * motion.mask_channels + point) * plane + pixel];
        }

        const voxel: motion.Voxel = .{
            .column = pixel % extent.width,
            .depth = depth,
            .row = @divFloor(pixel, extent.width),
        };

        const position = motion.field_of(motion.grid_of(voxel, extent), kinematics, &logits);

        for (position, 0..) |value, axis| field[(depth * 3 + axis) * plane + pixel] = value;
    }
}

fn volume_sample(host: *const Host, operation: *const program.VolumeSample) void {
    assert(operation.field.channels == operation.depth * 3);
    assert(operation.input.size() == operation.output.size());

    const extent = extent_of_volume(operation.field, operation.depth);
    const channels = @divExact(operation.input.channels, operation.depth);
    const field = host.data(operation.field);
    const input = host.data(operation.input);
    const output = host.data(operation.output);
    const plane = operation.field.plane_size();

    for (0..extent.size()) |index| {
        const depth: u32 = @intCast(@divFloor(index, plane));
        const pixel: u32 = @intCast(index % plane);

        const position = [3]f32{
            field[(depth * 3) * plane + pixel],
            field[(depth * 3 + 1) * plane + pixel],
            field[(depth * 3 + 2) * plane + pixel],
        };

        const corners = motion.corners_of(position, extent);

        for (0..channels) |channel| {
            const lookup: Lookup = .{
                .channel = @intCast(channel),
                .channels = channels,
                .plane = plane,
            };

            const at = (depth * channels + channel) * plane + pixel;

            output[at] = volume_value(input, corners, lookup);
        }
    }
}

fn keypoints(host: *const Host, operation: *const program.Keypoints) void {
    assert(operation.state.size() == motion.state.count);
    assert(operation.mode < @typeInfo(program.KeypointsMode).@"enum".field_names.len);

    const state = host.data(operation.state)[0..motion.state.count];
    const kinematics = host.kinematics_of(operation.kinematics);
    const input = host.data(operation.input);
    const mode: program.KeypointsMode = @fromBackingInt(operation.mode);

    switch (mode) {
        .source => motion.source_apply(input[0..motion.heads.count], state, kinematics),
        .drive => {
            const stitch = host.data(operation.stitch)[0..motion.kinematics_count];

            motion.drive_apply(input[0..motion.heads.count], state, kinematics, stitch);
        },
        .stitch => motion.stitch_apply(input[0..motion.stitch_count], state, kinematics),
    }
}

fn needs_of(operations: []const program.Operation) Needs {
    assert(operations.len > 0);
    assert(operations.len <= program.operations_max);

    var needs: Needs = .{ .band = 1, .samples = 1 };

    for (operations) |*operation| {
        const need = need_of(operation);

        needs.band = @max(needs.band, need.band);
        needs.samples = @max(needs.samples, need.samples);
    }

    assert(needs.band > 0);
    assert(needs.samples > 0);

    return needs;
}

fn need_of(operation: *const program.Operation) Needs {
    assert(@backingInt(operation.*) < @typeInfo(program.Operation).@"union".field_names.len);
    assert(lines_max > 0);

    const result: Needs = switch (operation.*) {
        .composite => |*arguments| .{
            .band = lines_size(arguments.alpha.width),
            .samples = arguments.alpha.width,
        },
        .convolution => |*arguments| convolution_needs(arguments),
        .dense => |*arguments| dense_needs(arguments),
        .depthwise => |*arguments| .{
            .band = cpu.depthwise_scratch_size(
                .{ .height = arguments.input.height, .width = arguments.input.width },
                arguments.window.padding,
            ),
            .samples = 1,
        },
        .refine => |*arguments| .{
            .band = lines_size(arguments.source.width),
            .samples = arguments.source.width,
        },
        .attention => |*arguments| .{ .band = attention_length(arguments), .samples = 1 },
        .codebook => |*arguments| .{
            .band = arguments.entries + arguments.input.channels,
            .samples = 1,
        },
        .resize => |*arguments| .{ .band = 1, .samples = arguments.output.width },
        .volume => |*arguments| volume_needs(arguments),
        else => .{ .band = 1, .samples = 1 },
    };

    assert(result.band > 0);

    return result;
}

fn volume_needs(operation: *const program.Volume) Needs {
    assert(operation.depth > 0);
    assert(operation.segment_count > 0);

    const part = operation.part(0);

    return switch (part) {
        .convolution => |*arguments| convolution_needs(arguments),
        .dense => |*arguments| dense_needs(arguments),
        else => .{ .band = 1, .samples = 1 },
    };
}

fn convolution_banded(operation: *const program.Convolution) bool {
    assert(operation.output.channels > 0);
    assert(operation.window.kernel > 0);

    if (operation.output.channels % cpu.block_channels != 0) return false;

    return cpu.convolution_banded(&geometry_of(operation.window));
}

fn convolution_needs(operation: *const program.Convolution) Needs {
    assert(operation.input.size() > 0);
    assert(operation.window.kernel > 0);

    const geometry = geometry_of(operation.window);

    if (!convolution_banded(operation)) return .{ .band = 1, .samples = 1 };

    const extent: cpu.Extent = .{
        .height = operation.input.height,
        .width = operation.input.width,
    };

    return .{
        .band = cpu.convolution_scratch_size(operation.input.channels, extent, &geometry),
        .samples = 1,
    };
}

fn dense_needs(operation: *const program.Dense) Needs {
    assert(operation.segment_count > 0);
    assert(operation.segment_count <= program.dense_segments_max);

    const channels = dense_channels_input(operation);

    const extent: cpu.Extent = .{
        .height = operation.output.height,
        .width = operation.output.width,
    };

    return .{
        .band = cpu.dense_scratch_size(channels, extent),
        .samples = operation.output.width,
    };
}

const testing = std.testing;

const Bench = struct {
    activations: [bench_floats]f32,
    host: Host,
    samples: [bench_width]cpu.Sample,
    weights: [1]f32,

    fn init(bench: *Bench) void {
        assert(bench_width % 2 == 0);
        assert(bench_height > 0);

        @memset(&bench.activations, 0);

        bench.weights = .{0};

        bench.host = .{
            .activations = &bench.activations,
            .band = bench.activations[0..1],
            .gain = 1,
            .panels = null,
            .panels_end = 0,
            .samples = &bench.samples,
            .weights = &bench.weights,
            .workers = null,
        };
    }
};

const bench_height: u32 = 6;
const bench_width: u32 = 8;
const bench_plane: u32 = bench_height * bench_width;
const bench_floats: u32 = 16 * bench_plane;

const Slot = struct {
    channels: u32,
    first: u32,
};

fn bench_region(slot: Slot) Region {
    assert(slot.channels > 0);
    assert(slot.first + slot.channels * bench_plane <= bench_floats);

    return .{
        .channels = slot.channels,
        .height = bench_height,
        .offset = slot.first,
        .width = bench_width,
    };
}

fn bench_frame(first: u32) Region {
    assert(first + @divExact(bench_plane, 2) <= bench_floats);
    assert(first % bench_plane == 0);

    return .{ .channels = 1, .height = 1, .offset = first, .width = @divExact(bench_plane, 2) };
}

fn bench_pattern(bytes: []u8) void {
    assert(bytes.len == bench_plane * 2);
    assert(bytes.len % 4 == 0);

    for (0..@divExact(bytes.len, 4)) |pair| {
        const step: f32 = @floatFromInt(pair % 7);
        const color = [3]f32{ 0.15 + step * 0.1, 0.8 - step * 0.08, 0.3 + step * 0.05 };

        bytes[pair * 4 ..][0..4].* = cpu.pack(&.{ .left = color, .right = color });
    }
}

const Planes = struct {
    alpha: Region,
    foreground: Region,
    frame: Region,
    source: Region,
};

fn bench_composite(planes: Planes) program.Composite {
    assert(planes.foreground.channels == 3);
    assert(planes.alpha.channels == 1);
    assert(planes.frame.size() * 2 == planes.alpha.plane_size());

    return .{
        .alpha = planes.alpha,
        .alpha_high = 1,
        .alpha_low = 0,
        .background = @backingInt(program.Background.color),
        .base = undefined,
        .blurred = bench_region(.{ .channels = 1, .first = 14 * bench_plane }),
        .color = .{ 0.25, 0.5, 0.75 },
        .foreground = planes.foreground,
        .frame = planes.frame,
        .image = planes.foreground,
        .source = planes.source,
    };
}

test "unpacking and compositing an opaque frame gives the frame back" {
    const bench = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(bench);

    bench.init();

    const input = bench_frame(0);
    const output = bench_frame(bench_plane);
    const source = bench_region(.{ .channels = 3, .first = 2 * bench_plane });
    const alpha = bench_region(.{ .channels = 1, .first = 5 * bench_plane });
    var bytes: [bench_plane * 2]u8 = undefined;
    var result: [bench_plane * 2]u8 = undefined;

    bench_pattern(&bytes);
    @memset(bench.host.data(alpha), 1);

    try bench.host.write_bytes(input, &bytes);

    const operations = [_]program.Operation{
        .{ .unpack = .{ .base = undefined, .frame = input, .mirror = 0, .output = source } },
        .{ .composite = bench_composite(
            .{ .alpha = alpha, .foreground = source, .frame = output, .source = source },
        ) },
    };

    try bench.host.run(&operations);
    try bench.host.read_bytes(output, &result);

    for (bytes, result) |expected, actual| {
        try testing.expect(@abs(@as(i32, expected) - @as(i32, actual)) <= 2);
    }
}

test "a gain applied while unpacking comes back out of the composite" {
    const bench = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(bench);

    bench.init();

    const input = bench_frame(0);
    const output = bench_frame(bench_plane);
    const source = bench_region(.{ .channels = 3, .first = 2 * bench_plane });
    const alpha = bench_region(.{ .channels = 1, .first = 5 * bench_plane });
    var bytes: [bench_plane * 2]u8 = undefined;

    bench_pattern(&bytes);
    @memset(bench.host.data(alpha), 1);

    try bench.host.write_bytes(input, &bytes);
    try bench.host.exposure_set(3);

    const operations = [_]program.Operation{
        .{ .unpack = .{ .base = undefined, .frame = input, .mirror = 0, .output = source } },
        .{ .composite = bench_composite(
            .{ .alpha = alpha, .foreground = source, .frame = output, .source = source },
        ) },
    };

    try bench.host.run(&operations);

    const lifted = bench.host.data(source);

    try testing.expect(std.mem.max(f32, lifted) > 1);

    var result: [bench_plane * 2]u8 = undefined;

    try bench.host.read_bytes(output, &result);

    for (bytes, result) |expected, actual| {
        try testing.expect(@abs(@as(i32, expected) - @as(i32, actual)) <= 2);
    }
}

test "no background gives the unpacked frame back whatever the matte and the gain" {
    const bench = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(bench);

    bench.init();

    const input = bench_frame(0);
    const output = bench_frame(bench_plane);
    const source = bench_region(.{ .channels = 3, .first = 2 * bench_plane });
    const alpha = bench_region(.{ .channels = 1, .first = 5 * bench_plane });
    const estimate = bench_region(.{ .channels = 3, .first = 6 * bench_plane });
    var bytes: [bench_plane * 2]u8 = undefined;

    bench_pattern(&bytes);
    @memset(bench.host.data(alpha), 0);
    @memset(bench.host.data(estimate), 0.9);

    try bench.host.write_bytes(input, &bytes);
    try bench.host.exposure_set(3);

    const planes: Planes = .{
        .alpha = alpha,
        .foreground = estimate,
        .frame = output,
        .source = source,
    };

    var blend = bench_composite(planes);
    var replaced: u32 = 0;

    for ([_]program.Background{ .none, .color }) |kind| {
        blend.background = @backingInt(kind);

        const operations = [_]program.Operation{
            .{ .unpack = .{ .base = undefined, .frame = input, .mirror = 0, .output = source } },
            .{ .composite = blend },
        };

        var result: [bench_plane * 2]u8 = undefined;

        try bench.host.run(&operations);
        try bench.host.read_bytes(output, &result);

        for (bytes, result) |expected, actual| {
            const kept = @abs(@as(i32, expected) - @as(i32, actual)) <= 2;

            switch (kind) {
                .none => try testing.expect(kept),
                .color => replaced += @intFromBool(!kept),
                .blur, .image => unreachable,
            }
        }
    }

    try testing.expect(replaced > bench_plane);
}

test "an opaque matte shows the camera wherever the foreground estimate differs" {
    const bench = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(bench);

    bench.init();

    const input = bench_frame(0);
    const source = bench_region(.{ .channels = 3, .first = 2 * bench_plane });
    const alpha = bench_region(.{ .channels = 1, .first = 5 * bench_plane });
    const estimate = bench_region(.{ .channels = 3, .first = 6 * bench_plane });
    var bytes: [bench_plane * 2]u8 = undefined;

    bench_pattern(&bytes);
    @memset(bench.host.data(alpha), 1);
    @memset(bench.host.data(estimate), 0.9);

    try bench.host.write_bytes(input, &bytes);
    try bench.host.exposure_set(3);

    const output = bench_frame(bench_plane);

    const planes: Planes = .{
        .alpha = alpha,
        .foreground = estimate,
        .frame = output,
        .source = source,
    };

    const operations = [_]program.Operation{
        .{ .unpack = .{ .base = undefined, .frame = input, .mirror = 0, .output = source } },
        .{ .composite = bench_composite(planes) },
    };

    try bench.host.run(&operations);

    var result: [bench_plane * 2]u8 = undefined;

    try bench.host.read_bytes(output, &result);

    for (bytes, result) |expected, actual| {
        try testing.expect(@abs(@as(i32, expected) - @as(i32, actual)) <= 2);
    }
}

test "the blur mask weights each pixel by the cube of its transparency" {
    const bench = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(bench);

    bench.init();

    const alpha = bench_region(.{ .channels = 1, .first = 0 });
    const image = bench_region(.{ .channels = 3, .first = bench_plane });
    const output = bench_region(.{ .channels = 4, .first = 4 * bench_plane });
    const alphas = [_]f32{ -0.5, 0, 0.25, 0.5, 0.75, 1, 1.5, 0.1 };

    for (bench.host.data(alpha), 0..) |*value, index| value.* = alphas[index % alphas.len];
    for (bench.host.data(image), 0..) |*value, index| value.* = @floatFromInt(index % 5);

    const operations = [_]program.Operation{
        .{ .mask = .{ .alpha = alpha, .base = undefined, .image = image, .output = output } },
    };

    try bench.host.run(&operations);

    const result = bench.host.tensor(output);
    const pixels = bench.host.tensor(image);

    for (bench.host.data(alpha), 0..) |value, pixel| {
        const clear = 1 - std.math.clamp(value, 0, 1);
        const weight = clear * clear * clear;

        try testing.expectEqual(weight, result.plane(3)[pixel]);

        for (0..3) |channel| {
            const expected = pixels.plane(@intCast(channel))[pixel] * weight;

            try testing.expectEqual(expected, result.plane(@intCast(channel))[pixel]);
        }
    }
}

test "a mirrored frame swaps each pair and reverses the row" {
    const bench = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(bench);

    bench.init();

    const input = bench_frame(0);
    const output = bench_frame(bench_plane);
    const source = bench_region(.{ .channels = 3, .first = 2 * bench_plane });
    const alpha = bench_region(.{ .channels = 1, .first = 5 * bench_plane });
    var bytes: [bench_plane * 2]u8 = undefined;
    var result: [bench_plane * 2]u8 = undefined;

    bench_pattern(&bytes);
    @memset(bench.host.data(alpha), 1);

    try bench.host.write_bytes(input, &bytes);

    const operations = [_]program.Operation{
        .{ .unpack = .{ .base = undefined, .frame = input, .mirror = 1, .output = source } },
        .{ .composite = bench_composite(
            .{ .alpha = alpha, .foreground = source, .frame = output, .source = source },
        ) },
    };

    try bench.host.run(&operations);
    try bench.host.read_bytes(output, &result);

    const pairs = @divExact(bench_width, 2);

    for (0..bench_height) |row| {
        for (0..pairs) |pair| {
            const original = bytes[(row * pairs + pair) * 4 ..][0..4];
            const flipped = result[(row * pairs + pairs - 1 - pair) * 4 ..][0..4];

            try testing.expect(@abs(@as(i32, original[0]) - @as(i32, flipped[2])) <= 2);
            try testing.expect(@abs(@as(i32, original[2]) - @as(i32, flipped[0])) <= 2);
        }
    }
}

test "a transparent matte shows the background colour everywhere" {
    const bench = try testing.allocator.create(Bench);
    defer testing.allocator.destroy(bench);

    bench.init();

    const output = bench_frame(bench_plane);
    const source = bench_region(.{ .channels = 3, .first = 2 * bench_plane });
    const alpha = bench_region(.{ .channels = 1, .first = 5 * bench_plane });
    var result: [bench_plane * 2]u8 = undefined;

    const planes: Planes = .{
        .alpha = alpha,
        .foreground = source,
        .frame = output,
        .source = source,
    };

    const operations = [_]program.Operation{.{ .composite = bench_composite(planes) }};

    @memset(bench.host.data(source), 1);

    try bench.host.run(&operations);
    try bench.host.read_bytes(output, &result);

    const expected = cpu.pack(&.{ .left = .{ 0.25, 0.5, 0.75 }, .right = .{ 0.25, 0.5, 0.75 } });

    for (0..@divExact(bench_plane, 2)) |pair| {
        try testing.expectEqualSlices(u8, &expected, result[pair * 4 ..][0..4]);
    }
}

const scene_coarse_height: u32 = 3;
const scene_coarse_width: u32 = 9;
const scene_height: u32 = 7;
const scene_width: u32 = 22;
const scene_coarse_plane: u32 = scene_coarse_height * scene_coarse_width;
const scene_plane: u32 = scene_height * scene_width;
const scene_floats: u32 = 10 * scene_plane + 12 * scene_coarse_plane + @divExact(scene_plane, 2);

const SceneRegions = struct {
    alpha: Region,
    blurred: Region,
    foreground: Region,
    frame: Region,
    image: Region,
    offset: Region,
    slope: Region,
    source: Region,
};

const Scene = struct {
    activations: [scene_floats]f32,
    band: [2 * grid_planes_max * scene_width]f32,
    host: Host,
    regions: SceneRegions,
    samples: [scene_width]cpu.Sample,
    weights: [1]f32,

    fn init(scene: *Scene, seed: u64) void {
        assert(scene_width % 2 == 0);
        assert(scene_width > 2 * cpu.lanes);

        var prng = std.Random.DefaultPrng.init(seed);
        const random = prng.random();
        var carver: u32 = 0;

        for (&scene.activations) |*value| {
            value.* = random.float(f32);
        }

        scene.regions = .{
            .alpha = scene_carve(&carver, .{ .channels = 1, .coarse = false }),
            .blurred = scene_carve(&carver, .{ .channels = 4, .coarse = true }),
            .foreground = scene_carve(&carver, .{ .channels = 3, .coarse = false }),
            .frame = scene_frame(&carver),
            .image = scene_carve(&carver, .{ .channels = 3, .coarse = false }),
            .offset = scene_carve(&carver, .{ .channels = 4, .coarse = true }),
            .slope = scene_carve(&carver, .{ .channels = 4, .coarse = true }),
            .source = scene_carve(&carver, .{ .channels = 3, .coarse = false }),
        };

        assert(carver == scene_floats);

        scene.weights = .{0};

        scene.host = .{
            .activations = &scene.activations,
            .band = &scene.band,
            .gain = 1,
            .panels = null,
            .panels_end = 0,
            .samples = &scene.samples,
            .weights = &scene.weights,
            .workers = null,
        };
    }
};

const Carving = struct {
    channels: u32,
    coarse: bool,
};

fn scene_carve(carver: *u32, carving: Carving) Region {
    assert(carving.channels > 0);
    assert(carving.channels <= 4);

    const region: Region = .{
        .channels = carving.channels,
        .height = if (carving.coarse) scene_coarse_height else scene_height,
        .offset = carver.*,
        .width = if (carving.coarse) scene_coarse_width else scene_width,
    };

    carver.* += region.size();

    return region;
}

fn scene_frame(carver: *u32) Region {
    assert(scene_plane % 2 == 0);
    assert(carver.* < scene_floats);

    const region: Region = .{
        .channels = 1,
        .height = 1,
        .offset = carver.*,
        .width = @divExact(scene_plane, 2),
    };

    carver.* += region.size();

    return region;
}

const Taps = struct {
    horizontal: cpu.Sample,
    vertical: cpu.Sample,
};

fn scene_taps(spot: Spot) Taps {
    assert(spot.row < scene_height);
    assert(spot.column < scene_width);

    const vertical: cpu.Stretch = .{ .input = scene_coarse_height, .resized = scene_height };
    const horizontal: cpu.Stretch = .{ .input = scene_coarse_width, .resized = scene_width };
    const vertical_axis = cpu.axis_stretch(vertical);
    const horizontal_axis = cpu.axis_stretch(horizontal);

    return .{
        .horizontal = cpu.sample(horizontal_axis, spot.column),
        .vertical = cpu.sample(vertical_axis, spot.row),
    };
}

fn reference_coefficient(host: *const Host, region: Region, channel: u32, taps: Taps) f32 {
    assert(channel < region.channels);
    assert(taps.vertical.second < region.height);

    const plane = host.tensor(region).plane(channel);
    const width = region.width;
    const upper = plane[taps.vertical.first * width ..][0..width];
    const lower = plane[taps.vertical.second * width ..][0..width];
    const top = cpu.interpolate(upper, taps.horizontal);
    const bottom = cpu.interpolate(lower, taps.horizontal);
    const result = top * taps.vertical.weight_first + bottom * taps.vertical.weight_second;

    assert(!std.math.isNan(result));

    return result;
}

const Refined = struct {
    alpha: []f32,
    foreground: []f32,
};

fn reference_refine(scene: *const Scene, refined: *const Refined) void {
    assert(refined.foreground.len == 3 * scene_plane);
    assert(refined.alpha.len == scene_plane);

    const host = &scene.host;
    const regions = scene.regions;
    const source = host.tensor(regions.source);

    for (0..scene_plane) |pixel| {
        const row: u32 = @intCast(@divFloor(pixel, scene_width));
        const taps = scene_taps(.{ .column = @intCast(pixel % scene_width), .row = row });
        const red = source.plane(0)[pixel];
        const green = source.plane(1)[pixel];
        const blue = source.plane(2)[pixel];
        const sum: f32 = red + green + blue;
        const guide = [4]f32{ red, green, blue, sum / 3 };

        for (guide, 0..) |value, index| {
            const channel: u32 = @intCast(index);
            const slope = reference_coefficient(host, regions.slope, channel, taps);
            const offset_value = reference_coefficient(host, regions.offset, channel, taps);
            const result = slope * value + offset_value;

            if (channel < 3) {
                const lifted = std.math.clamp(result + value, 0, host.gain);

                refined.foreground[channel * scene_plane + pixel] = lifted;
            } else {
                refined.alpha[pixel] = std.math.clamp(result, 0, 1);
            }
        }
    }
}

fn reference_color(scene: *const Scene, operation: *const program.Composite, pixel: u32) [3]f32 {
    assert(pixel < scene_plane);
    assert(operation.alpha_low < operation.alpha_high);

    const host = &scene.host;
    const kind: program.Background = @fromBackingInt(operation.background);

    if (kind == .none) return reference_camera(scene, operation, pixel);

    const spot: Spot = .{ .column = pixel % scene_width, .row = @divFloor(pixel, scene_width) };
    const taps = scene_taps(spot);
    const span: f32 = operation.alpha_high - operation.alpha_low;
    const lifted: f32 = host.data(operation.alpha)[pixel] - operation.alpha_low;
    const alpha = std.math.clamp(lifted / span, 0, 1);
    const coverage = reference_coefficient(host, operation.blurred, 3, taps);
    const weight: f32 = @max(coverage, blur_weight_min);
    var result: [3]f32 = undefined;

    for (&result, 0..) |*value, channel| {
        const blurred = reference_coefficient(host, operation.blurred, @intCast(channel), taps);

        const back = switch (kind) {
            .blur => std.math.clamp(blurred / weight, 0, 1),
            .color => operation.color[channel],
            .image => host.tensor(operation.image).plane(@intCast(channel))[pixel],
            .none => unreachable,
        };

        const estimate = host.tensor(operation.foreground).plane(@intCast(channel))[pixel];
        const camera = host.tensor(operation.source).plane(@intCast(channel))[pixel];
        const front = (estimate + alpha * (camera - estimate)) * (1.0 / host.gain);

        value.* = std.math.clamp(alpha * front + (1 - alpha) * back, 0, 1);
    }

    return result;
}

fn reference_camera(scene: *const Scene, operation: *const program.Composite, pixel: u32) [3]f32 {
    assert(pixel < scene_plane);
    assert(operation.background == @backingInt(program.Background.none));

    const host = &scene.host;
    const source = host.tensor(operation.source);
    var result: [3]f32 = undefined;

    for (&result, 0..) |*value, channel| {
        const camera = source.plane(@intCast(channel))[pixel];

        value.* = std.math.clamp(camera * (1.0 / host.gain), 0, 1);
    }

    return result;
}

test "the refine row loop equals the per-pixel bilinear reference bit for bit" {
    const scene = try testing.allocator.create(Scene);
    defer testing.allocator.destroy(scene);

    scene.init(0x72656669);

    var foreground: [3 * scene_plane]f32 = undefined;
    var alpha: [scene_plane]f32 = undefined;
    const regions = scene.regions;

    reference_refine(scene, &.{ .alpha = &alpha, .foreground = &foreground });

    const operations = [_]program.Operation{.{ .refine = .{
        .alpha = regions.alpha,
        .base = undefined,
        .foreground = regions.foreground,
        .offset = regions.offset,
        .slope = regions.slope,
        .source = regions.source,
    } }};

    try scene.host.run(&operations);
    try testing.expectEqualSlices(f32, &foreground, scene.host.data(regions.foreground));
    try testing.expectEqualSlices(f32, &alpha, scene.host.data(regions.alpha));
}

test "the refined foreground keeps highlights that the gain lifts past full scale" {
    const scene = try testing.allocator.create(Scene);
    defer testing.allocator.destroy(scene);

    scene.init(0x6c696674);

    const regions = scene.regions;
    const gain: f32 = 3;

    try scene.host.exposure_set(gain);

    for (scene.host.data(regions.source)) |*value| value.* *= gain;

    @memset(scene.host.data(regions.slope), 0);
    @memset(scene.host.data(regions.offset), 0);

    const operations = [_]program.Operation{.{ .refine = .{
        .alpha = regions.alpha,
        .base = undefined,
        .foreground = regions.foreground,
        .offset = regions.offset,
        .slope = regions.slope,
        .source = regions.source,
    } }};

    try scene.host.run(&operations);

    const source = scene.host.data(regions.source);

    try testing.expect(std.mem.max(f32, source) > 1);
    try testing.expectEqualSlices(f32, source, scene.host.data(regions.foreground));
}

test "the composite row loop equals the per-pair reference for every background" {
    const scene = try testing.allocator.create(Scene);
    defer testing.allocator.destroy(scene);

    scene.init(0x636f6d70);

    const regions = scene.regions;

    for (std.enums.values(program.Background)) |kind| {
        const operation: program.Composite = .{
            .alpha = regions.alpha,
            .alpha_high = 0.95,
            .alpha_low = 0.05,
            .background = @backingInt(kind),
            .base = undefined,
            .blurred = regions.blurred,
            .color = .{ 0.2, 0.4, 0.6 },
            .foreground = regions.foreground,
            .frame = regions.frame,
            .image = regions.image,
            .source = regions.source,
        };

        try scene.host.run(&.{.{ .composite = operation }});

        const bytes = std.mem.sliceAsBytes(scene.host.data(regions.frame));

        for (0..@divExact(scene_plane, 2)) |pair| {
            const left = reference_color(scene, &operation, @intCast(2 * pair));
            const right = reference_color(scene, &operation, @intCast(2 * pair + 1));
            const expected = cpu.pack(&.{ .left = left, .right = right });

            try testing.expectEqualSlices(u8, &expected, bytes[pair * 4 ..][0..4]);
        }
    }
}

test "the unpack row loop equals the per-pixel conversion with and without the mirror" {
    const scene = try testing.allocator.create(Scene);
    defer testing.allocator.destroy(scene);

    scene.init(0x756e7061);

    const regions = scene.regions;
    const bytes = std.mem.sliceAsBytes(scene.host.data(regions.frame));

    for (bytes, 0..) |*byte, index| {
        byte.* = @truncate(index *% 89 +% 17);
    }

    for ([_]u32{ 0, 1 }) |mirror| {
        const operation: program.Unpack = .{
            .base = undefined,
            .frame = regions.frame,
            .mirror = mirror,
            .output = regions.source,
        };

        try scene.host.run(&.{.{ .unpack = operation }});

        const output = scene.host.tensor(regions.source);

        for (0..scene_plane) |pixel| {
            const pair = bytes[@divFloor(pixel, 2) * 4 ..][0..4];
            const luma = pair[2 * (pixel % 2)];
            const rgb = cpu.rgb_of(.{ .blue = pair[1], .luma = luma, .red = pair[3] });
            const column = pixel % scene_width;
            const flipped = pixel - column + scene_width - 1 - column;
            const target = if (mirror == 1) flipped else pixel;

            for (rgb, 0..) |value, channel| {
                try testing.expectEqual(value, output.plane(@intCast(channel))[target]);
            }
        }
    }
}

const sequence_cached: u32 = 7;
const sequence_channels: u32 = sequence_heads * sequence_depth;
const sequence_depth: u32 = 3;
const sequence_heads: u32 = 2;
const sequence_keys: u32 = 5;
const sequence_queries: u32 = 4;

const Sequenced = struct {
    cache_keys: Region,
    cache_values: Region,
    keys: Region,
    output: Region,
    queries: Region,
    values: Region,
};

const Snapshot = struct {
    before: []const f32,
    regions: Sequenced,
};

const Cell = struct {
    channel: u32,
    column: u32,
};

const Attended = struct {
    head: u32,
    query: u32,
};

const Stream = enum {
    keys,
    values,
};

test "an attention whose cache does not roll reads the cache and leaves it as it was" {
    var carved: u32 = 0;

    const regions: Sequenced = .{
        .cache_keys = sequence_take(&carved, sequence_cached),
        .cache_values = sequence_take(&carved, sequence_cached),
        .keys = sequence_take(&carved, sequence_keys),
        .output = sequence_take(&carved, sequence_queries),
        .queries = sequence_take(&carved, sequence_queries),
        .values = sequence_take(&carved, sequence_keys),
    };

    const operations = [_]program.Operation{.{ .attention = .{
        .base = undefined,
        .cache_keys = regions.cache_keys,
        .cache_present = 1,
        .cache_roll = 0,
        .cache_values = regions.cache_values,
        .causal = 0,
        .heads = sequence_heads,
        .keys = regions.keys,
        .output = regions.output,
        .queries = regions.queries,
        .scale = 1 / @sqrt(@as(f32, sequence_depth)),
        .values = regions.values,
    } }};

    var weights = [_]f32{0};

    const executable: program.Executable = .{
        .activation_size = carved,
        .frames = null,
        .operations = &operations,
        .weights = &weights,
    };

    var host: Host = undefined;

    try host.init(testing.allocator, executable, .{ .io = testing.io, .parts = 1 });
    defer host.deinit(testing.allocator);

    var prng = std.Random.DefaultPrng.init(0x726f6c6c);
    const random = prng.random();

    for (host.activations) |*value| value.* = random.float(f32) * 2 - 1;

    const before = try testing.allocator.dupe(f32, host.activations);
    defer testing.allocator.free(before);

    try host.run(&operations);

    for ([_]Region{ regions.cache_keys, regions.cache_values }) |cache| {
        const kept = before[cache.offset..][0..cache.size()];

        try testing.expectEqualSlices(f32, kept, host.data(cache));
    }

    const snapshot: Snapshot = .{ .before = before, .regions = regions };

    for (0..sequence_heads) |head| {
        for (0..sequence_queries) |query| {
            const place: Attended = .{ .head = @intCast(head), .query = @intCast(query) };

            try sequence_expect(snapshot, host.data(regions.output), place);
        }
    }
}

fn sequence_take(carved: *u32, width: u32) Region {
    assert(width > 0);
    assert(carved.* <= std.math.maxInt(u32) - sequence_channels * width);

    const region: Region = .{
        .channels = sequence_channels,
        .height = 1,
        .offset = carved.*,
        .width = width,
    };

    carved.* += region.size();

    return region;
}

fn sequence_expect(snapshot: Snapshot, output: []const f32, place: Attended) !void {
    assert(output.len == snapshot.regions.output.size());
    assert(place.head < sequence_heads);
    assert(place.query < sequence_queries);

    const scale = 1 / @sqrt(@as(f64, sequence_depth));
    var scores: [sequence_cached + sequence_keys]f64 = undefined;
    var largest: f64 = -std.math.inf(f64);

    for (&scores, 0..) |*score, position| {
        var sum: f64 = 0;

        for (0..sequence_depth) |lane| {
            const channel: u32 = @intCast(place.head * sequence_depth + lane);
            const asked: Cell = .{ .channel = channel, .column = place.query };
            const keyed: Cell = .{ .channel = channel, .column = @intCast(position) };
            const query = snapshot_read(snapshot, snapshot.regions.queries, asked);

            sum += query * snapshot_context(snapshot, .keys, keyed);
        }

        score.* = sum * scale;
        largest = @max(largest, score.*);
    }

    var total: f64 = 0;

    for (&scores) |*score| {
        score.* = @exp(score.* - largest);
        total += score.*;
    }

    for (0..sequence_depth) |lane| {
        const channel: u32 = @intCast(place.head * sequence_depth + lane);
        var expected: f64 = 0;

        for (scores, 0..) |score, position| {
            const valued: Cell = .{ .channel = channel, .column = @intCast(position) };

            expected += score / total * snapshot_context(snapshot, .values, valued);
        }

        const actual: f64 = output[channel * sequence_queries + place.query];

        try testing.expectApproxEqAbs(expected, actual, 2e-6);
    }
}

fn snapshot_read(snapshot: Snapshot, region: Region, cell: Cell) f64 {
    assert(cell.channel < region.channels);
    assert(cell.column < region.width);
    assert(region.offset + region.size() <= snapshot.before.len);

    const value: f64 = snapshot.before[region.offset + cell.channel * region.width + cell.column];

    assert(std.math.isFinite(value));

    return value;
}

fn snapshot_context(snapshot: Snapshot, stream: Stream, cell: Cell) f64 {
    assert(snapshot.before.len > 0);
    assert(cell.channel < sequence_channels);
    assert(cell.column < sequence_cached + sequence_keys);

    const regions = snapshot.regions;

    const sources: [2]Region = switch (stream) {
        .keys => .{ regions.cache_keys, regions.keys },
        .values => .{ regions.cache_values, regions.values },
    };

    const cached = cell.column < sequence_cached;
    const source = if (cached) sources[0] else sources[1];
    const column = if (cached) cell.column else cell.column - sequence_cached;
    const value = snapshot_read(snapshot, source, .{ .channel = cell.channel, .column = column });

    assert(std.math.isFinite(value));

    return value;
}

test "a buffer of memory_bytes holds everything that init allocates" {
    const channels: u32 = 4;
    const input: Region = .{ .channels = channels, .height = 3, .offset = 0, .width = 5 };

    const output: Region = .{
        .channels = channels,
        .height = 3,
        .offset = input.size(),
        .width = 5,
    };

    const operations = [_]program.Operation{.{ .pointwise = .{
        .base = undefined,
        .input_count = 1,
        .inputs = @splat(input),
        .output = output,
        .parameters = .{
            .activation = @backingInt(cpu.Activation.identity),
            .bias = 0,
            .bias_count = 0,
            .weights = 0,
            .weights_count = channels * channels,
        },
        .residual = output,
        .residual_present = 0,
    } }};

    var weights: [channels * channels]f32 = @splat(1);

    const executable: program.Executable = .{
        .activation_size = input.size() + output.size(),
        .frames = null,
        .operations = &operations,
        .weights = &weights,
    };

    for ([_]u32{ 1, 2, 5 }) |parts| {
        const bytes = memory_bytes(&executable, parts);

        const memory = try testing.allocator.alignedAlloc(
            u8,
            .fromByteUnits(std.heap.page_size_min),
            @intCast(bytes),
        );

        defer testing.allocator.free(memory);

        var fixed: std.heap.FixedBufferAllocator = .init(memory);
        var host: Host = undefined;

        try host.init(fixed.allocator(), executable, .{ .io = testing.io, .parts = parts });
        defer host.deinit(fixed.allocator());

        try testing.expect(host.panels != null);
        try testing.expect(memory.len - fixed.end_index < 2 * std.heap.page_size_min);
    }
}

test "weights written after init reach the layer norm that reads them" {
    const channels: u32 = 4;
    const width: u32 = 5;
    const input: Region = .{ .channels = channels, .height = 1, .offset = 0, .width = width };

    const output: Region = .{
        .channels = channels,
        .height = 1,
        .offset = channels * width,
        .width = width,
    };

    const operations = [_]program.Operation{.{ .layer_norm = .{
        .axis = @backingInt(program.NormAxis.channels),
        .beta = channels,
        .beta_present = 1,
        .epsilon = 1e-5,
        .gamma = 0,
        .input = input,
        .output = output,
    } }};

    var weights = [_]f32{ 1, 1, 1, 1, 0, 0, 0, 0 };

    const executable: program.Executable = .{
        .activation_size = 2 * channels * width,
        .frames = null,
        .operations = &operations,
        .weights = &weights,
    };

    var host: Host = undefined;

    try host.init(testing.allocator, executable, .{ .io = testing.io, .parts = 1 });
    defer host.deinit(testing.allocator);

    var prng = std.Random.DefaultPrng.init(0x7765696768);
    const random = prng.random();
    const gamma = [_]f32{ 0.5, -1.5, 2, 0.25 };
    const beta = [_]f32{ 1, -2, 0.5, 3 };

    for (host.data(input)) |*value| value.* = random.float(f32) * 4 - 2;

    try host.weights_write(0, &gamma);
    try host.weights_write(channels, &beta);
    try host.run(&operations);

    try normalized_expect(&.{
        .beta = &beta,
        .gamma = &gamma,
        .input = host.data(input),
        .output = host.data(output),
    });
}

const Normalized = struct {
    beta: []const f32,
    gamma: []const f32,
    input: []const f32,
    output: []const f32,
};

fn normalized_expect(normalized: *const Normalized) !void {
    assert(normalized.gamma.len == normalized.beta.len);
    assert(normalized.input.len == normalized.output.len);
    assert(normalized.input.len % normalized.gamma.len == 0);

    const channels: u32 = @intCast(normalized.gamma.len);
    const width: u32 = @intCast(@divExact(normalized.input.len, normalized.gamma.len));
    const count: f64 = @floatFromInt(channels);

    for (0..width) |column| {
        var mean: f64 = 0;
        var variance: f64 = 0;

        for (0..channels) |channel| mean += normalized.input[channel * width + column];

        mean /= count;

        for (0..channels) |channel| {
            const centered = normalized.input[channel * width + column] - mean;

            variance += centered * centered;
        }

        variance /= count;

        for (0..channels) |channel| {
            const centered = normalized.input[channel * width + column] - mean;
            const scaled = centered / @sqrt(variance + 1e-5) * normalized.gamma[channel];
            const actual: f64 = normalized.output[channel * width + column];

            try testing.expectApproxEqAbs(scaled + normalized.beta[channel], actual, 2e-6);
        }
    }
}
