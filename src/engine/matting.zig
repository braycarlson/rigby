const std = @import("std");

const cpu = @import("cpu.zig");
const Depth = @import("depth.zig");
const onnx = @import("onnx.zig");
const Portrait = @import("portrait.zig");
const program = @import("program.zig");
const Segmenter = @import("segmenter.zig");

const Allocator = std.mem.Allocator;
const Frames = program.Frames;
const Region = program.Region;
const assert = std.debug.assert;

const Matting = @This();

active: program.Program,
activation_size: u32,
depth: ?Depth,
layers: [layer_count]program.Parameters,
operations: program.Program,
plan: Plan,
portrait: ?Portrait,
portrait_spans: ?PortraitSpans,
regions: Regions,
segmenter: ?Segmenter,
stages: ?Stages,
weights: []f32,

pub const Error = onnx.Error || Portrait.Error || error{
    ModelMismatch,
    ModelUnknown,
    OutOfMemory,
};

pub const Options = struct {
    depth: ?[]const u8 = null,
    effects: bool,
    guided: bool,
    height: u32,
    portrait: ?Portrait.Models = null,
    portrait_extent: u32 = Portrait.extent_default,
    ratio: f32,
    segmenter: ?[]const u8 = null,
    width: u32,
};

pub const PortraitSpans = struct {
    crop: u32,
    frame: Span,
    paste: u32,
    source: Span,
};

pub const Regions = struct {
    alpha: Region,
    coefficient_a: Region,
    coefficient_b: Region,
    foreground: Region,
    frames: ?Frames,
    skin: ?Region,
    source: Region,
    states: [recurrent_channels.len]Region,
};

pub const Settings = struct {
    alpha_high: f32,
    alpha_low: f32,
    background: program.Background,
    blur_radius: u32,
    clothes: ?[3]f32,
    color: [3]f32,
    depth: bool,
    hair: ?[3]f32,
    mirror: bool,
    portrait: bool,
    portrait_matrix: [6]f32,
};

const Stages = struct {
    backdrop: Span,
    blurs: [2 * program.blur_passes]u32,
    composite: u32,
    depth: ?DepthStages,
    network: Span,
    segmenter: ?SegmenterStages,
    unpack: u32,
};

const Spans = struct {
    depth: ?Span,
    network: Span,
};

const SegmenterStages = struct {
    network: Span,
    recolor: u32,
};

const SegmenterLayout = struct {
    guided: Guided,
    offset: u32,
    refined: Region,
    skin: Region,
    wide: ?Region,
};

const DepthStages = struct {
    lens: Span,
    lens_blurs: [2 * program.blur_passes]u32,
    network: Span,
};

pub const Span = struct {
    count: u32,
    first: u32,

    pub fn end(span: Span) u32 {
        assert(span.count > 0);
        assert(span.first < program.operations_max);

        return span.first + span.count;
    }

    fn contains(span: Span, index: u32) bool {
        assert(span.count > 0);
        assert(index < program.operations_max);

        if (index < span.first) return false;

        return index < span.end();
    }
};

const DepthLayout = struct {
    alpha: Region,
    blur_near: Region,
    blur_spare: Region,
    statistics: Region,
    wide: ?Region,
};

pub const Extent = struct {
    height: u32,
    width: u32,
};

const Placement = struct {
    channels: u32,
    level: u32,
};

const Plan = struct {
    levels: [level_count]Extent,
    ratio: f32,
    source: Extent,

    fn init(options: *const Options) Plan {
        assert(options.ratio > 0);
        assert(options.ratio <= 1);

        const height_scaled = @as(f32, @floatFromInt(options.height)) * options.ratio;
        const width_scaled = @as(f32, @floatFromInt(options.width)) * options.ratio;

        var plan: Plan = .{
            .levels = undefined,
            .ratio = options.ratio,
            .source = .{ .height = options.height, .width = options.width },
        };

        plan.levels[0] = .{
            .height = @intFromFloat(height_scaled),
            .width = @intFromFloat(width_scaled),
        };

        for (1..level_count) |level| {
            const previous = plan.levels[level - 1];

            plan.levels[level] = .{
                .height = @divCeil(previous.height, 2),
                .width = @divCeil(previous.width, 2),
            };
        }

        assert(plan.levels[0].height > 0);
        assert(plan.levels[0].width > 0);

        return plan;
    }

    fn region(plan: *const Plan, carver: *Carver, placement: Placement) Region {
        assert(placement.channels > 0);
        assert(placement.level < level_count);

        const level_extent = plan.levels[placement.level];

        return carver.take(.{
            .channels = placement.channels,
            .height = level_extent.height,
            .offset = 0,
            .width = level_extent.width,
        });
    }

    fn thumbnail(plan: *const Plan) Extent {
        assert(plan.levels[0].height > 0);
        assert(plan.levels[0].width > 0);

        const level = plan.levels[0];
        const side = @max(level.height, level.width);

        if (side <= thumbnail_side_max) return level;

        const result: Extent = .{
            .height = @divCeil(level.height * thumbnail_side_max, side),
            .width = @divCeil(level.width * thumbnail_side_max, side),
        };

        assert(result.height <= thumbnail_side_max);
        assert(result.width <= thumbnail_side_max);

        return result;
    }

    fn thumbnail_scale(plan: *const Plan) f32 {
        assert(plan.levels[0].height > 0);
        assert(plan.levels[0].width > 0);

        const level = plan.levels[0];
        const side: f32 = @floatFromInt(@max(level.height, level.width));
        const side_max: f32 = @floatFromInt(thumbnail_side_max);
        const result = @min(1, side_max / side);

        assert(result > 0);
        assert(result <= 1);

        return result;
    }

    fn scratch_size(plan: *const Plan) u32 {
        assert(plan.levels[0].height > 0);

        var size: u32 = 3 * plan.levels[0].height * plan.levels[0].width;
        var level: u32 = 1;

        for (blocks) |block| {
            if (block.expansion != block.input) {
                size = @max(size, block.expansion * plan.plane_size(level));
            }

            if (block.stride == 2) level += 1;
        }

        for (recurrent_channels, 1..) |channels, recurrent_level| {
            size = @max(size, 4 * channels * plan.plane_size(@intCast(recurrent_level)));
        }

        assert(level == level_count - 1);
        assert(size >= 3 * plan.plane_size(0));

        return size;
    }

    fn filtered_size(plan: *const Plan) u32 {
        assert(plan.levels[0].height > 0);

        var size: u32 = 0;
        var level: u32 = 1;

        for (blocks) |block| {
            if (block.stride == 2) level += 1;

            size = @max(size, block.expansion * plan.plane_size(level));
        }

        assert(size > 0);

        return size;
    }

    fn plane_size(plan: *const Plan, level: u32) u32 {
        assert(level < level_count);
        assert(plan.levels[level].height > 0);

        return plan.levels[level].height * plan.levels[level].width;
    }
};

const Carver = struct {
    offset: u32,

    fn take(carver: *Carver, shape: Region) Region {
        assert(shape.offset == 0);
        assert(shape.size() > 0);

        const result: Region = .{
            .channels = shape.channels,
            .height = shape.height,
            .offset = carver.offset,
            .width = shape.width,
        };

        carver.offset += shape.size();

        return result;
    }

    fn take_flat(carver: *Carver, size: u32) Region {
        assert(size > 0);
        assert(carver.offset <= std.math.maxInt(u32) - size);

        return carver.take(.{ .channels = 1, .height = 1, .offset = 0, .width = size });
    }
};

const Layout = struct {
    aspp: Region,
    base: Region,
    blocks: [blocks.len]Region,
    coefficient_a: Region,
    coefficient_b: Region,
    cross_mean: Region,
    decoded: [decoder_levels.len]Region,
    features: Region,
    filtered: Region,
    guide_mean: Region,
    hidden: Region,
    hidden_first: Region,
    pooled: [level_count - 2]Region,
    product: Region,
    projection: Region,
    scratch: Region,
    square_mean: Region,
    states: [recurrent_channels.len]Region,
    stem: Region,
    target_mean: Region,
    vector: Region,
    source: Region,
    foreground: Region,
    alpha: Region,
    frames: ?Frames,
    blur_first: Region,
    blur_second: Region,
    subject_base: Region,
    guided: ?Guided,
    depth: ?DepthLayout,
    segmenter: ?SegmenterLayout,
};

const Guided = struct {
    coefficients: Region,
    scratch: Region,
    subsampled: Region,
};

const Builder = struct {
    cursor: u32,
    layout: *const Layout,
    matting: *Matting,

    fn layer(builder: *Builder) program.Parameters {
        assert(builder.cursor < layer_count);
        assert(builder.matting.weights.len >= weights_size);

        const parameters = builder.matting.layers[builder.cursor];

        builder.cursor += 1;

        return parameters;
    }

    fn emit(builder: *Builder, operation: program.Operation) void {
        assert(builder.matting.operations.count < program.operations_max);
        assert(builder.cursor <= layer_count);
        assert(@backingInt(operation) < @typeInfo(program.Operation).@"union".field_names.len);

        builder.matting.operations.append(operation);
    }
};

const Block = struct {
    activation: cpu.Activation,
    dilation: u32,
    excitation: u32,
    expansion: u32,
    input: u32,
    kernel: u32,
    output: u32,
    stride: u32,

    fn window(block: *const Block) program.Window {
        assert(block.kernel % 2 == 1);
        assert(block.dilation >= 1);

        return .{
            .dilation = block.dilation,
            .groups = block.expansion,
            .kernel = block.kernel,
            .padding = @divExact(block.dilation * (block.kernel - 1), 2),
            .stride = block.stride,
        };
    }

    fn residual(block: *const Block) bool {
        assert(block.stride == 1 or block.stride == 2);

        if (block.stride != 1) return false;

        return block.input == block.output;
    }
};

const Connection = struct {
    activation: cpu.Activation,
    bias: bool,
    input: u32,
    output: u32,
};

const Specification = struct {
    activation: cpu.Activation,
    bias: bool,
    channels_input: u32,
    channels_output: u32,
    window: program.Window,

    fn weight_count(specification: *const Specification) u32 {
        assert(specification.channels_input % specification.window.groups == 0);

        const per_group = @divExact(specification.channels_input, specification.window.groups);
        const kernel_area = specification.window.kernel * specification.window.kernel;
        const count = specification.channels_output * per_group * kernel_area;

        assert(count > 0);

        return count;
    }

    fn parameter_count(specification: *const Specification) u32 {
        assert(specification.channels_output > 0);

        const bias_count: u32 = if (specification.bias) specification.channels_output else 0;
        const count = specification.weight_count() + bias_count;

        assert(count >= bias_count);

        return count;
    }
};

const SpecificationList = struct {
    count: u32,
    items: [layer_count]Specification,

    fn append(list: *SpecificationList, specification: Specification) void {
        assert(list.count < layer_count);
        assert(specification.channels_output > 0);

        list.items[list.count] = specification;
        list.count += 1;
    }
};

const DecoderLevel = struct {
    channels: u32,
    input: u32,
};

const Pair = struct {
    input: Region,
    output: Region,
};

const Shape = struct {
    channels: u32,
    height: u32,
    width: u32,

    fn of(region: Region) Shape {
        assert(region.size() > 0);
        assert(region.channels > 0);

        return .{ .channels = region.channels, .height = region.height, .width = region.width };
    }

    fn size(shape: Shape) u32 {
        assert(shape.channels > 0);
        assert(shape.height > 0);

        return shape.channels * shape.height * shape.width;
    }
};

const Binding = struct {
    index: u32,
    offset: u32,
};

const TensorCopy = struct {
    specification: ?*const Specification,
    target: []f32,
    value: onnx.Value,
};

const blocks = [_]Block{
    .{
        .activation = .relu,
        .dilation = 1,
        .excitation = 0,
        .expansion = 16,
        .input = 16,
        .kernel = 3,
        .output = 16,
        .stride = 1,
    },
    .{
        .activation = .relu,
        .dilation = 1,
        .excitation = 0,
        .expansion = 64,
        .input = 16,
        .kernel = 3,
        .output = 24,
        .stride = 2,
    },
    .{
        .activation = .relu,
        .dilation = 1,
        .excitation = 0,
        .expansion = 72,
        .input = 24,
        .kernel = 3,
        .output = 24,
        .stride = 1,
    },
    .{
        .activation = .relu,
        .dilation = 1,
        .excitation = 24,
        .expansion = 72,
        .input = 24,
        .kernel = 5,
        .output = 40,
        .stride = 2,
    },
    .{
        .activation = .relu,
        .dilation = 1,
        .excitation = 32,
        .expansion = 120,
        .input = 40,
        .kernel = 5,
        .output = 40,
        .stride = 1,
    },
    .{
        .activation = .relu,
        .dilation = 1,
        .excitation = 32,
        .expansion = 120,
        .input = 40,
        .kernel = 5,
        .output = 40,
        .stride = 1,
    },
    .{
        .activation = .hard_swish,
        .dilation = 1,
        .excitation = 0,
        .expansion = 240,
        .input = 40,
        .kernel = 3,
        .output = 80,
        .stride = 2,
    },
    .{
        .activation = .hard_swish,
        .dilation = 1,
        .excitation = 0,
        .expansion = 200,
        .input = 80,
        .kernel = 3,
        .output = 80,
        .stride = 1,
    },
    .{
        .activation = .hard_swish,
        .dilation = 1,
        .excitation = 0,
        .expansion = 184,
        .input = 80,
        .kernel = 3,
        .output = 80,
        .stride = 1,
    },
    .{
        .activation = .hard_swish,
        .dilation = 1,
        .excitation = 0,
        .expansion = 184,
        .input = 80,
        .kernel = 3,
        .output = 80,
        .stride = 1,
    },
    .{
        .activation = .hard_swish,
        .dilation = 1,
        .excitation = 120,
        .expansion = 480,
        .input = 80,
        .kernel = 3,
        .output = 112,
        .stride = 1,
    },
    .{
        .activation = .hard_swish,
        .dilation = 1,
        .excitation = 168,
        .expansion = 672,
        .input = 112,
        .kernel = 3,
        .output = 112,
        .stride = 1,
    },
    .{
        .activation = .hard_swish,
        .dilation = 2,
        .excitation = 168,
        .expansion = 672,
        .input = 112,
        .kernel = 5,
        .output = 160,
        .stride = 1,
    },
    .{
        .activation = .hard_swish,
        .dilation = 2,
        .excitation = 240,
        .expansion = 960,
        .input = 160,
        .kernel = 5,
        .output = 160,
        .stride = 1,
    },
    .{
        .activation = .hard_swish,
        .dilation = 2,
        .excitation = 240,
        .expansion = 960,
        .input = 160,
        .kernel = 5,
        .output = 160,
        .stride = 1,
    },
};

const decoder_levels = [_]DecoderLevel{
    .{ .channels = 32, .input = 40 + 16 + 3 },
    .{ .channels = 40, .input = 80 + 24 + 3 },
    .{ .channels = 80, .input = 128 + 40 + 3 },
};

const head_connections = [_]Connection{
    .{ .activation = .hard_swish, .bias = true, .input = 160, .output = features_channels },
    .{ .activation = .relu, .bias = true, .input = features_channels, .output = aspp_channels },
    .{ .activation = .sigmoid, .bias = false, .input = features_channels, .output = aspp_channels },
};

const output_connections = [_]Connection{
    .{ .activation = .relu, .bias = true, .input = decode_zero_input, .output = 16 },
    .{ .activation = .relu, .bias = true, .input = 16, .output = 16 },
};

const projection_connection: Connection = .{
    .activation = .identity,
    .bias = true,
    .input = 16,
    .output = 4,
};

const refiner_connections = [_]Connection{
    .{ .activation = .relu, .bias = true, .input = 24, .output = refiner_channels },
    .{ .activation = .relu, .bias = true, .input = refiner_channels, .output = refiner_channels },
    .{ .activation = .identity, .bias = true, .input = refiner_channels, .output = 4 },
};

const stem_specification: Specification = .{
    .activation = .hard_swish,
    .bias = true,
    .channels_input = 3,
    .channels_output = 16,
    .window = stem_window,
};

const box_window: program.Window = .{
    .dilation = 1,
    .groups = 4,
    .kernel = 3,
    .padding = 1,
    .stride = 1,
};

const dense_window: program.Window = .{
    .dilation = 1,
    .groups = 1,
    .kernel = 3,
    .padding = 1,
    .stride = 1,
};

const pointwise_window: program.Window = .{
    .dilation = 1,
    .groups = 1,
    .kernel = 1,
    .padding = 0,
    .stride = 1,
};

const stem_window: program.Window = .{
    .dilation = 1,
    .groups = 1,
    .kernel = 3,
    .padding = 1,
    .stride = 2,
};

pub const area_ratio_min: f32 = 1.0 / 3.0;
pub const lens_divisor: u32 = 4;
pub const guided_epsilon: f32 = 1e-3;
pub const guided_radius: u32 = 2;
pub const guided_subsampling: u32 = 2;
const aspp_channels: u32 = 128;
const decode_zero_channels: u32 = 16;
const decode_zero_input: u32 = 32 + 3;
const features_channels: u32 = 960;
const layer_count: u32 = 85;
const level_count: u32 = 5;
pub const model_digest = "88d4531297118f595bf2fd60f6f566aec2e559393802d1f436c380f0cbbd2828";
pub const thumbnail_cells_max = thumbnail_side_max * thumbnail_side_max;
pub const thumbnail_side_max: u32 = 192;
const recurrent_channels = [_]u32{ 16, 20, 40, 64 };
const refiner_channels: u32 = 16;
const skip_blocks = [_]u32{ 0, 2, 5 };
const specifications = specifications_build();
const vector_size: u32 = 2048;
const weights_size = weights_count();
const recolored_classes = [program.recolor_targets]Segmenter.Class{ .hair, .clothes };

comptime {
    assert(area_ratio_min > 0);
    assert(area_ratio_min < 1);
    assert(guided_epsilon > 0);
    assert(guided_radius > 0);
    assert(guided_subsampling == 2);
    assert(decoder_levels.len == recurrent_channels.len - 1);
    assert(skip_blocks.len == decoder_levels.len);
    assert(blocks[blocks.len - 1].output * 6 == features_channels);
    assert(refiner_channels == decode_zero_channels);
    assert(features_channels + aspp_channels <= vector_size);

    for (decoder_levels, 0..) |entry, index| {
        assert(entry.channels == recurrent_channels[index] * 2);
    }

    for (blocks) |block| {
        assert(block.expansion + block.excitation <= vector_size);
    }
}

pub fn init(
    matting: *Matting,
    allocator: Allocator,
    model: []const u8,
    options: *const Options,
) Error!void {
    assert(model.len <= onnx.model_bytes_max);
    assert(options.height > 0);
    assert(options.width > 0);

    try model_verify(model);

    const graph = try allocator.create(onnx.Graph);
    defer allocator.destroy(graph);

    try graph.parse(model);

    try matting.segmenter_load(allocator, options);
    errdefer if (matting.segmenter) |*segmenter| allocator.free(segmenter.weights);

    const depth_count: u32 = if (options.depth == null) 0 else Depth.weights_count;
    const segmenter_count = matting.segmenter_weights();
    const portrait_count: u32 = if (options.portrait == null) 0 else Portrait.weights_total();
    const count = weights_size + depth_count + segmenter_count + portrait_count;

    matting.weights = try allocator.alloc(f32, count);
    errdefer allocator.free(matting.weights);

    try matting.layers_bind(graph);
    try matting.depth_bind(allocator, options);
    matting.segmenter_place(allocator, weights_size + depth_count);
    try matting.portrait_bind(allocator, options, weights_size + depth_count + segmenter_count);

    matting.plan = .init(options);

    var carver: Carver = .{ .offset = 0 };
    var layout = layout_build(&matting.plan, &carver);

    if (options.effects) layout_frames(&matting.plan, &carver, &layout);
    if (options.guided) layout_guided(&matting.plan, &carver, &layout);
    if (matting.depth) |*depth| layout_depth(matting.plan.levels[0], depth, &carver, &layout);

    if (matting.segmenter) |*segmenter| {
        layout_segmenter(&matting.plan, segmenter, &carver, &layout);
    }

    if (matting.portrait) |*portrait| {
        const placement: Portrait.Placement = .{
            .extent = options.portrait_extent,
            .offset = carver.offset,
        };

        carver.offset = portrait.layout_take(placement);
    }

    matting.activation_size = carver.offset;
    matting.regions_take(&layout);
    matting.operations = .empty;
    matting.stages = null;

    var builder: Builder = .{ .cursor = 0, .layout = &layout, .matting = matting };

    builder_run(&builder);

    assert(builder.cursor == layer_count);

    matting.portrait_emit();
    matting.active_initial();
}

fn portrait_bind(
    matting: *Matting,
    allocator: Allocator,
    options: *const Options,
    offset: u32,
) Error!void {
    assert(matting.weights.len >= offset);
    assert(options.width > 0);

    matting.portrait = null;
    matting.portrait_spans = null;

    const models = options.portrait orelse return;

    if (!options.effects) return error.ModelMismatch;

    var portrait: Portrait = undefined;

    try portrait.init(allocator, &models, &.{ .offset = offset, .weights = matting.weights });

    matting.portrait = portrait;
}

fn portrait_emit(matting: *Matting) void {
    assert(matting.operations.count > 0);
    assert(matting.portrait_spans == null);

    const portrait = &(matting.portrait orelse return);
    const frames = matting.regions.frames.?;
    const source_first = matting.operations.count;

    portrait.emit_source(&matting.operations);

    const crop = matting.operations.count;

    matting.operations.append(.{ .crop = .{
        .base = undefined,
        .input = matting.regions.source,
        .matrix = portrait.regions.crop,
        .output = portrait.regions.image,
    } });

    const frame_first = matting.operations.count;

    portrait.emit_frame(&matting.operations);

    const frame_end = matting.operations.count;

    matting.operations.append(.{ .paste = .{
        .base = undefined,
        .face = portrait.output(),
        .frame = frames.output,
        .image = frames.image,
        .matrix = .{ 1, 0, 0, 0, 1, 0 },
    } });

    matting.portrait_spans = .{
        .crop = crop,
        .frame = .{ .count = frame_end - frame_first, .first = frame_first },
        .paste = frame_end,
        .source = .{ .count = crop - source_first, .first = source_first },
    };
}

fn active_initial(matting: *Matting) void {
    assert(matting.operations.count > 0);
    assert(matting.operations.count <= program.operations_max);

    matting.active = .empty;

    for (matting.operations.slice(), 0..) |operation, index| {
        if (matting.portrait_skipped(@intCast(index), false)) continue;

        matting.active.append(operation);
    }

    assert(matting.active.count > 0);
}

fn portrait_skipped(matting: *const Matting, index: u32, enabled: bool) bool {
    assert(index < program.operations_max);
    assert(matting.operations.count > 0);

    const spans = matting.portrait_spans orelse return false;
    const stages = matting.stages orelse return true;

    if (spans.source.contains(index)) return true;
    if (index == stages.unpack) return false;

    const own = spans.frame.contains(index) or index == spans.crop or index == spans.paste;

    return own != enabled;
}

fn segmenter_load(matting: *Matting, allocator: Allocator, options: *const Options) Error!void {
    assert(options.width > 0);
    assert(options.height > 0);

    matting.segmenter = null;

    const segmenter_model = options.segmenter orelse return;

    if (!options.effects) return error.ModelMismatch;

    var segmenter: Segmenter = undefined;

    segmenter.init(allocator, segmenter_model) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.ModelUnknown => return error.ModelUnknown,
        else => return error.ModelMismatch,
    };

    matting.segmenter = segmenter;
}

fn segmenter_weights(matting: *const Matting) u32 {
    assert(weights_size > 0);
    assert(Depth.weights_count > 0);

    const segmenter = matting.segmenter orelse return 0;
    const result: u32 = @intCast(segmenter.weights.len);

    assert(result > 0);

    return result;
}

fn segmenter_place(matting: *Matting, allocator: Allocator, offset: u32) void {
    assert(offset >= weights_size);
    assert(matting.weights.len >= offset);

    const segmenter = &(matting.segmenter orelse return);
    const count = segmenter.weights.len;

    @memcpy(matting.weights[offset..][0..count], segmenter.weights);
    allocator.free(segmenter.weights);

    segmenter.weights = &.{};
}

fn depth_bind(matting: *Matting, allocator: Allocator, options: *const Options) Error!void {
    assert(matting.weights.len >= weights_size);
    assert(options.width > 0);

    matting.depth = null;

    const depth_model = options.depth orelse return;

    if (!options.effects) return error.ModelMismatch;

    var depth: Depth = undefined;

    try depth.init(allocator, depth_model, &.{
        .offset = weights_size,
        .weights = matting.weights[weights_size..][0..Depth.weights_count],
    });

    matting.depth = depth;
}

fn regions_take(matting: *Matting, layout: *const Layout) void {
    assert(layout.source.size() > 0);
    assert(matting.activation_size > 0);

    matting.regions = .{
        .alpha = layout.alpha,
        .coefficient_a = layout.coefficient_a,
        .coefficient_b = layout.coefficient_b,
        .foreground = layout.foreground,
        .frames = layout.frames,
        .skin = if (layout.segmenter) |segmenter| segmenter.skin else null,
        .source = layout.source,
        .states = layout.states,
    };
}

fn layout_depth(level: Extent, depth: *Depth, carver: *Carver, layout: *Layout) void {
    assert(layout.frames != null);
    assert(level.height > 0);

    const side = @min(level.height, level.width);
    var wide: ?Region = null;

    if (side > Depth.extent) {
        const scale_wide = @as(f32, @floatFromInt(Depth.extent)) / @as(f32, @floatFromInt(side));

        wide = carver.take(.{
            .channels = 3,
            .height = @max(Depth.extent, wide_extent(level.height, scale_wide)),
            .offset = 0,
            .width = @max(Depth.extent, wide_extent(level.width, scale_wide)),
        });
    }

    carver.offset = depth.layout_take(carver.offset);

    const input_side = Depth.extent;

    const square: Region = .{
        .channels = 1,
        .height = input_side,
        .offset = 0,
        .width = input_side,
    };

    const blurred: Region = .{ .channels = 4, .height = 1, .offset = 0, .width = 1 };

    layout.depth = .{
        .alpha = carver.take(square),
        .blur_near = carver.take(level_region(blurred, level)),
        .blur_spare = carver.take(level_region(blurred, level)),
        .statistics = carver.take(.{ .channels = 1, .height = 1, .offset = 0, .width = 2 }),
        .wide = wide,
    };
}

fn level_region(shape: Region, level: Extent) Region {
    assert(shape.channels > 0);
    assert(level.width > 0);

    return .{
        .channels = shape.channels,
        .height = level.height,
        .offset = 0,
        .width = level.width,
    };
}

fn layout_segmenter(
    plan: *const Plan,
    segmenter: *const Segmenter,
    carver: *Carver,
    layout: *Layout,
) void {
    assert(layout.frames != null);
    assert(segmenter.activation_size > 0);

    const level = plan.levels[0];
    const thumbnail = plan.thumbnail();
    const offset = carver.offset;

    carver.offset += segmenter.activation_size;

    const guided_regions = layout.guided orelse guided_take(plan, carver);

    layout.segmenter = .{
        .guided = guided_regions,
        .offset = offset,
        .refined = carver.take(.{
            .channels = program.recolor_targets,
            .height = plan.source.height,
            .offset = 0,
            .width = plan.source.width,
        }),
        .skin = carver.take(.{
            .channels = 1,
            .height = thumbnail.height,
            .offset = 0,
            .width = thumbnail.width,
        }),
        .wide = wide_take(level, Segmenter.extent, carver),
    };
}

fn wide_take(level: Extent, side_target: u32, carver: *Carver) ?Region {
    assert(level.height > 0);
    assert(side_target > 0);

    const side = @min(level.height, level.width);

    if (side <= side_target) return null;

    const scale = @as(f32, @floatFromInt(side_target)) / @as(f32, @floatFromInt(side));

    return carver.take(.{
        .channels = 3,
        .height = @max(side_target, wide_extent(level.height, scale)),
        .offset = 0,
        .width = @max(side_target, wide_extent(level.width, scale)),
    });
}

fn wide_extent(extent_input: u32, scale: f32) u32 {
    assert(extent_input > 0);
    assert(scale > 0);

    const scaled = @as(f32, @floatFromInt(extent_input)) * scale;
    const result: u32 = @intFromFloat(@floor(scaled));

    assert(result <= extent_input);

    return result;
}

pub fn executable(matting: *const Matting) program.Executable {
    assert(matting.activation_size > 0);
    assert(matting.operations.count > 0);

    return .{
        .activation_size = matting.activation_size,
        .frames = matting.regions.frames,
        .operations = matting.operations.slice(),
        .weights = matting.weights,
    };
}

pub fn program_active(matting: *const Matting) []const program.Operation {
    assert(matting.operations.count > 0);
    assert(matting.active.count <= matting.operations.count);

    return matting.active.slice();
}

pub fn deinit(matting: *Matting, allocator: Allocator) void {
    assert(matting.weights.len == matting.weights_total() or matting.weights.len == 0);
    assert(matting.operations.count > 0);

    allocator.free(matting.weights);
}

pub fn weights_release(matting: *Matting, allocator: Allocator) void {
    assert(matting.weights.len == matting.weights_total());
    assert(matting.operations.count > 0);

    allocator.free(matting.weights);
    matting.weights = &.{};

    assert(matting.weights.len == 0);
}

fn weights_total(matting: *const Matting) u32 {
    assert(weights_size > 0);
    assert(Depth.weights_count > 0);

    const depth_count: u32 = if (matting.depth == null) 0 else Depth.weights_count;
    const segmenter_count: u32 = if (matting.segmenter) |segmenter| segmenter.weights_count else 0;
    const portrait_count: u32 = if (matting.portrait == null) 0 else Portrait.weights_total();
    const result = weights_size + depth_count + segmenter_count + portrait_count;

    assert(result >= weights_size);

    return result;
}

pub fn extent_of(options: *const Options, level: u32) Extent {
    assert(level < level_count);
    assert(options.width > 0);

    const plan: Plan = .init(options);

    return plan.levels[level];
}

pub fn thumbnail_of(options: *const Options) Extent {
    assert(options.width > 0);
    assert(options.height > 0);

    const plan: Plan = .init(options);

    return plan.thumbnail();
}

pub fn extent(matting: *const Matting, level: u32) Extent {
    assert(level < level_count);
    assert(matting.plan.levels[level].height > 0);

    return matting.plan.levels[level];
}

fn builder_run(builder: *Builder) void {
    assert(builder.cursor == 0);
    assert(builder.matting.operations.count == 0);

    const frames = builder.layout.frames;
    var unpack_index: u32 = 0;

    if (frames) |regions| {
        unpack_index = builder.matting.operations.count;

        builder.emit(.{ .unpack = .{
            .base = undefined,
            .frame = regions.input,
            .mirror = 0,
            .output = builder.layout.source,
        } });
    }

    downsample(builder);

    const network = network_build(builder);

    stages_place(builder, network, unpack_index);
}

fn network_build(builder: *Builder) Span {
    assert(builder.cursor == 0);
    assert(builder.matting.operations.count > 0);

    const first = builder.matting.operations.count;

    encode(builder);
    aspp(builder);
    decode(builder);
    refiner_build(builder);

    const result: Span = .{ .count = builder.matting.operations.count - first, .first = first };

    assert(result.count > 0);
    assert(builder.cursor == layer_count);

    return result;
}

fn refiner_build(builder: *Builder) void {
    assert(builder.cursor > 0);
    assert(builder.cursor < layer_count);

    const frames = builder.layout.frames;

    if (frames) |regions| subject_gather(builder, regions);

    coefficients(builder);

    if (frames != null) {
        subject_apply(builder, builder.layout.coefficient_a.slice(.{ .count = 1, .first = 3 }));
        subject_apply(builder, builder.layout.coefficient_b.slice(.{ .count = 1, .first = 3 }));
    }

    refine(builder);

    if (builder.layout.guided) |regions| guided(builder, regions);
}

fn stages_place(builder: *Builder, network: Span, unpack: u32) void {
    assert(network.count > 0);
    assert(unpack < network.first);
    assert(builder.matting.stages == null);

    const regions = builder.layout.frames orelse return;
    const depth = if (builder.layout.depth) |layout| depth_build(builder, layout) else null;
    const segmenter_layout = builder.layout.segmenter;
    const segmented = if (segmenter_layout) |layout| segmenter_build(builder, layout) else null;
    var stages = stages_build(builder, regions, &.{ .depth = depth, .network = network });

    if (segmented) |span| stages.segmenter = recolor_place(builder, span, &stages);

    stages.unpack = unpack;
    builder.matting.stages = stages;
}

fn segmenter_build(builder: *Builder, regions: SegmenterLayout) Span {
    assert(builder.matting.segmenter != null);
    assert(builder.layout.frames != null);
    assert(regions.skin.channels == 1);
    assert(regions.refined.channels == program.recolor_targets);

    const layout = builder.layout;
    const segmenter = &builder.matting.segmenter.?;
    const first = builder.matting.operations.count;
    const color = layout.base.slice(.{ .count = 3, .first = 0 });

    const shift: Segmenter.Shift = .{
        .activations = regions.offset,
        .weights = weights_size + if (builder.matting.depth == null) 0 else Depth.weights_count,
    };

    const input = Segmenter.region_shift(segmenter.input, shift);
    const classes = Segmenter.region_shift(segmenter.classes, shift);

    squash_emit(builder, .{ .input = color, .output = input }, regions.wide);
    segmenter.emit(&builder.matting.operations, shift);

    const skin = @backingInt(Segmenter.Class.face_skin);

    builder.emit(corners_of(.{
        .input = classes.slice(.{ .count = 1, .first = skin }),
        .output = regions.skin,
    }));

    for (recolored_classes, 0..) |class, index| {
        const target = regions.refined.slice(.{ .count = 1, .first = @intCast(index) });

        builder.emit(corners_of(.{
            .input = classes.slice(.{ .count = 1, .first = @backingInt(class) }),
            .output = target,
        }));

        guided_refine(builder, regions.guided, target);
    }

    return .{ .count = builder.matting.operations.count - first, .first = first };
}

fn squash_emit(builder: *Builder, pair: Pair, wide: ?Region) void {
    assert(pair.input.channels == 3);
    assert(pair.output.channels == 3);

    if (wide) |region| assert(region.channels == 3);

    if (wide) |region| {
        const side_wide: f32 = @floatFromInt(@min(region.height, region.width));
        const side_input: f32 = @floatFromInt(@min(pair.input.height, pair.input.width));

        builder.emit(.{ .resize = .{
            .area = 1,
            .base = undefined,
            .input = pair.input,
            .mode = @backingInt(program.ResizeMode.half_pixel),
            .output = region,
            .resized_height = region.height,
            .resized_width = region.width,
            .scale = side_wide / side_input,
        } });
    }

    builder.emit(corners_of(.{ .input = wide orelse pair.input, .output = pair.output }));
}

fn recolor_place(builder: *Builder, network: Span, stages: *Stages) SegmenterStages {
    assert(builder.matting.segmenter != null);
    assert(network.count > 0);

    const operations = &builder.matting.operations;
    const composite = operations.operations[stages.composite];
    const recolor = stages.composite;
    const tint: program.Tint = .{ .channel = 0, .color = @splat(0), .present = 0 };

    operations.operations[recolor] = .{ .recolor = .{
        .base = undefined,
        .classes = builder.layout.segmenter.?.refined,
        .colors = .{ tint, tint },
        .image = builder.layout.source,
    } };

    stages.composite = operations.count;
    builder.emit(composite);

    return .{ .network = network, .recolor = recolor };
}

fn depth_build(builder: *Builder, regions: DepthLayout) Span {
    assert(builder.matting.depth != null);
    assert(builder.layout.frames != null);
    assert(regions.statistics.size() == 2);

    const layout = builder.layout;
    const depth = &builder.matting.depth.?;
    const first = builder.matting.operations.count;
    const color = layout.base.slice(.{ .count = 3, .first = 0 });
    const projected_alpha = layout.projection.slice(.{ .count = 1, .first = 3 });

    if (regions.wide) |wide| {
        builder.emit(.{ .resize = .{
            .area = 1,
            .base = undefined,
            .mode = @backingInt(program.ResizeMode.half_pixel),
            .input = color,
            .output = wide,
            .resized_height = wide.height,
            .resized_width = wide.width,
            .scale = @as(f32, @floatFromInt(@min(wide.height, wide.width))) /
                @as(f32, @floatFromInt(@min(color.height, color.width))),
        } });
    }

    builder.emit(corners_of(.{ .input = regions.wide orelse color, .output = depth.input }));
    depth.emit(&builder.matting.operations);
    builder.emit(corners_of(.{ .input = projected_alpha, .output = regions.alpha }));

    builder.emit(.{ .depth_statistics = .{
        .alpha = regions.alpha,
        .base = undefined,
        .depth = depth.output,
        .statistics = regions.statistics,
    } });

    for ([_]Region{ projected_alpha, layout.alpha }) |alpha| {
        builder.emit(.{ .depth_foreground = .{
            .alpha = alpha,
            .base = undefined,
            .depth = depth.output,
            .statistics = regions.statistics,
        } });
    }

    return .{ .count = builder.matting.operations.count - first, .first = first };
}

fn corners_of(pair: Pair) program.Operation {
    assert(pair.input.channels == pair.output.channels);
    assert(pair.output.size() > 0);

    return .{ .resize = .{
        .area = 0,
        .base = undefined,
        .mode = @backingInt(program.ResizeMode.corners),
        .input = pair.input,
        .output = pair.output,
        .resized_height = pair.output.height,
        .resized_width = pair.output.width,
        .scale = 1,
    } };
}

fn lens_build(builder: *Builder, network: Span) DepthStages {
    assert(builder.layout.depth != null);
    assert(network.count > 0);

    const layout = builder.layout;
    const regions = layout.depth.?;
    const operations = &builder.matting.operations;
    const first = operations.count;
    var stages: DepthStages = .{ .lens = undefined, .lens_blurs = undefined, .network = network };

    builder.emit(.{ .mask = .{
        .alpha = layout.projection.slice(.{ .count = 1, .first = 3 }),
        .base = undefined,
        .image = layout.base.slice(.{ .count = 3, .first = 0 }),
        .output = regions.blur_near,
    } });

    for (&stages.lens_blurs, 0..) |*index, pass| {
        const horizontal = pass % 2 == 0;

        index.* = operations.count;

        builder.emit(.{ .blur = .{
            .base = undefined,
            .horizontal = @intFromBool(horizontal),
            .input = if (horizontal) regions.blur_near else regions.blur_spare,
            .output = if (horizontal) regions.blur_spare else regions.blur_near,
            .radius = 1,
        } });
    }

    builder.emit(.{ .depth_blur = .{
        .base = undefined,
        .depth = builder.matting.depth.?.output,
        .far = layout.blur_first,
        .near = regions.blur_near,
        .statistics = regions.statistics,
    } });

    stages.lens = .{ .count = operations.count - first, .first = first };

    return stages;
}

fn subject_gather(builder: *Builder, frames: Frames) void {
    assert(frames.subject.size() == frames.thumbnail.size());
    assert(builder.layout.projection.channels == 4);

    const layout = builder.layout;
    const alpha = layout.projection.slice(.{ .count = 1, .first = 3 });
    const scale: f32 = builder.matting.plan.thumbnail_scale();
    const enlargement: f32 = 1 / scale;

    builder.emit(.{ .resize = .{
        .area = @intFromBool(scale < 1),
        .base = undefined,
        .mode = @backingInt(program.ResizeMode.half_pixel),
        .input = alpha,
        .output = frames.thumbnail,
        .resized_height = frames.thumbnail.height,
        .resized_width = frames.thumbnail.width,
        .scale = scale,
    } });

    builder.emit(.{ .resize = .{
        .area = 0,
        .base = undefined,
        .mode = @backingInt(program.ResizeMode.half_pixel),
        .input = frames.subject,
        .output = layout.subject_base,
        .resized_height = layout.subject_base.height,
        .resized_width = layout.subject_base.width,
        .scale = enlargement,
    } });

    subject_apply(builder, alpha);
}

fn subject_apply(builder: *Builder, target: Region) void {
    assert(target.channels == 1);
    assert(target.size() == builder.layout.subject_base.size());

    const product: program.Product = .{
        .base = undefined,
        .left = builder.layout.subject_base,
        .output = target,
        .right = target,
    };

    builder.emit(.{ .product = product });
}

fn guided(builder: *Builder, regions: Guided) void {
    assert(regions.subsampled.same_plane(regions.coefficients.plane()));
    assert(builder.layout.alpha.same_plane(builder.layout.source.plane()));

    guided_refine(builder, regions, builder.layout.alpha);
}

fn guided_refine(builder: *Builder, regions: Guided, target: Region) void {
    assert(regions.subsampled.same_plane(regions.coefficients.plane()));
    assert(target.same_plane(builder.layout.source.plane()));
    assert(target.channels == 1);

    const layout = builder.layout;

    builder.emit(.{ .guided_gather = .{
        .alpha = target,
        .base = undefined,
        .image = layout.source,
        .subsampled = regions.subsampled,
    } });

    builder.emit(.{ .guided_solve = .{
        .base = undefined,
        .coefficients = regions.coefficients,
        .epsilon = guided_epsilon,
        .radius = guided_radius,
        .subsampled = regions.subsampled,
    } });

    box_passes(builder, .{ .input = regions.coefficients, .output = regions.scratch });

    builder.emit(.{ .guided_apply = .{
        .alpha = target,
        .base = undefined,
        .coefficients = regions.coefficients,
        .image = layout.source,
    } });
}

fn box_passes(builder: *Builder, pair: Pair) void {
    assert(pair.input.same_plane(pair.output.plane()));
    assert(pair.input.channels == pair.output.channels);

    builder.emit(.{ .blur = .{
        .base = undefined,
        .horizontal = 1,
        .input = pair.input,
        .output = pair.output,
        .radius = guided_radius,
    } });

    builder.emit(.{ .blur = .{
        .base = undefined,
        .horizontal = 0,
        .input = pair.output,
        .output = pair.input,
        .radius = guided_radius,
    } });
}

fn stages_build(builder: *Builder, frames: Frames, spans: *const Spans) Stages {
    if (spans.depth) |span| assert(span.count > 0);

    assert(spans.network.count > 0);
    assert(frames.input.size() == frames.output.size());
    assert(frames.image.channels == 3);

    const layout = builder.layout;
    const operations = &builder.matting.operations;
    const backdrop_first = operations.count;

    var stages: Stages = .{
        .backdrop = undefined,
        .blurs = undefined,
        .composite = 0,
        .depth = null,
        .network = spans.network,
        .segmenter = null,
        .unpack = 0,
    };

    assert(builder.cursor == layer_count);
    assert(layout.blur_first.same_plane(layout.base.plane()));

    builder.emit(.{ .mask = .{
        .alpha = layout.projection.slice(.{ .count = 1, .first = 3 }),
        .base = undefined,
        .image = layout.base.slice(.{ .count = 3, .first = 0 }),
        .output = layout.blur_first,
    } });

    for (&stages.blurs, 0..) |*index, pass| {
        const horizontal = pass % 2 == 0;

        index.* = operations.count;

        builder.emit(.{ .blur = .{
            .base = undefined,
            .horizontal = @intFromBool(horizontal),
            .input = if (horizontal) layout.blur_first else layout.blur_second,
            .output = if (horizontal) layout.blur_second else layout.blur_first,
            .radius = 1,
        } });
    }

    stages.backdrop = .{ .count = operations.count - backdrop_first, .first = backdrop_first };

    if (spans.depth) |span| stages.depth = lens_build(builder, span);

    stages.composite = operations.count;

    builder.emit(.{ .composite = .{
        .alpha = layout.alpha,
        .alpha_high = 1,
        .alpha_low = 0,
        .background = @backingInt(program.Background.blur),
        .base = undefined,
        .blurred = layout.blur_first,
        .color = @splat(0),
        .foreground = layout.foreground,
        .frame = frames.output,
        .image = frames.image,
        .source = layout.source,
    } });

    return stages;
}

pub fn settings_apply(matting: *Matting, settings: *const Settings) void {
    assert(settings.alpha_low < settings.alpha_high);
    assert(settings.blur_radius > 0);

    const stages = matting.stages orelse unreachable;
    const operations = &matting.operations.operations;

    operations[stages.unpack].unpack.mirror = @intFromBool(settings.mirror);

    for (stages.blurs) |index| {
        operations[index].blur.radius = settings.blur_radius;
    }

    const composite = &operations[stages.composite].composite;

    composite.alpha_high = settings.alpha_high;
    composite.alpha_low = settings.alpha_low;
    composite.background = @backingInt(settings.background);
    composite.color = settings.color;

    if (matting.portrait_spans) |spans| {
        operations[spans.paste].paste.matrix = settings.portrait_matrix;
    }

    if (stages.depth) |depth| {
        for (depth.lens_blurs) |index| {
            operations[index].blur.radius = @max(1, @divFloor(settings.blur_radius, lens_divisor));
        }
    }

    if (stages.segmenter) |segmenter| {
        const colors = &operations[segmenter.recolor].recolor.colors;

        colors[0] = tint_of(settings.hair, 0);
        colors[1] = tint_of(settings.clothes, 1);
    }

    matting.active_build(settings);
}

fn tint_of(color: ?[3]f32, channel: u32) program.Tint {
    assert(channel < program.recolor_targets);
    assert(recolored_classes.len == program.recolor_targets);

    if (color) |value| assert(value.len == 3);

    const value = color orelse return .{ .channel = channel, .color = @splat(0), .present = 0 };

    return .{ .channel = channel, .color = value, .present = 1 };
}

fn active_build(matting: *Matting, settings: *const Settings) void {
    assert(matting.operations.count > 0);
    assert(matting.stages != null);
    assert(settings.blur_radius > 0);

    matting.active = .empty;

    const stages = matting.stages.?;

    for (matting.operations.slice(), 0..) |operation, index| {
        if (matting.portrait_skipped(@intCast(index), settings.portrait)) continue;

        if (!settings.portrait) {
            if (skipped(&stages, settings, @intCast(index))) continue;
        }

        matting.active.append(operation);
    }

    assert(matting.active.count > 0);
}

fn skipped(stages: *const Stages, settings: *const Settings, index: u32) bool {
    assert(index < program.operations_max);
    assert(settings.blur_radius > 0);
    assert(stages.composite < program.operations_max);

    if (stages.segmenter) |segmenter| {
        const recoloring = settings.hair != null or settings.clothes != null;

        if (segmenter.network.contains(index)) return !recoloring;
        if (segmenter.recolor == index) return !recoloring;
    }

    const blurred = settings.background == .blur;
    const matted = settings.background != .none;
    const sensed = settings.depth and matted;

    if (stages.network.contains(index)) return !matted;
    if (stages.backdrop.contains(index)) return !blurred;

    const depth = stages.depth orelse return false;

    if (depth.network.contains(index)) return !sensed;
    if (!depth.lens.contains(index)) return false;
    if (!settings.depth) return true;

    return !blurred;
}

fn downsample(builder: *Builder) void {
    const layout = builder.layout;
    const small = layout.base.slice(.{ .count = 3, .first = 0 });
    const mean = layout.base.slice(.{ .count = 1, .first = 3 });

    assert(small.same_plane(layout.base.plane()));

    const ratio = builder.matting.plan.ratio;
    const averaged = ratio >= area_ratio_min and ratio < 1;

    builder.emit(.{ .resize = .{
        .area = @intFromBool(layout.frames != null and averaged),
        .base = undefined,
        .mode = @backingInt(program.ResizeMode.half_pixel),
        .input = layout.source,
        .output = small,
        .resized_height = small.height,
        .resized_width = small.width,
        .scale = builder.matting.plan.ratio,
    } });

    builder.emit(.{ .channel_mean = .{ .base = undefined, .input = small, .output = mean } });

    builder.emit(
        .{ .pool = .{ .base = undefined, .input = small, .output = layout.pooled[0] } },
    );

    for (1..layout.pooled.len) |index| {
        const flow: program.Flow = .{
            .base = undefined,
            .input = layout.pooled[index - 1],
            .output = layout.pooled[index],
        };

        builder.emit(.{ .pool = flow });
    }
}

fn encode(builder: *Builder) void {
    const layout = builder.layout;
    const small = layout.base.slice(.{ .count = 3, .first = 0 });
    const normalized = sub_region(layout.scratch, .of(small));

    assert(builder.cursor == 0);

    builder.emit(.{ .normalize = .{ .base = undefined, .input = small, .output = normalized } });

    builder.emit(.{ .convolution = .{
        .base = undefined,
        .input = normalized,
        .output = layout.stem,
        .parameters = builder.layer(),
        .window = stem_window,
    } });

    for (blocks, 0..) |block, index| {
        const input = if (index == 0) layout.stem else layout.blocks[index - 1];

        block_build(builder, &block, .{ .input = input, .output = layout.blocks[index] });
    }

    const last = layout.blocks[blocks.len - 1];

    builder.emit(.{ .pointwise = pointwise_of(&.{last}, layout.features, builder.layer()) });
}

fn block_build(builder: *Builder, block: *const Block, pair: Pair) void {
    assert(pair.input.channels == block.input);
    assert(pair.output.channels == block.output);

    const layout = builder.layout;
    const window = block.window();
    var expanded = pair.input;

    if (block.expansion != block.input) {
        expanded = sub_region(layout.scratch, .{
            .channels = block.expansion,
            .height = pair.input.height,
            .width = pair.input.width,
        });

        builder.emit(.{ .pointwise = pointwise_of(&.{pair.input}, expanded, builder.layer()) });
    }

    const filtered = sub_region(layout.filtered, .{
        .channels = block.expansion,
        .height = window.output_extent(pair.input.height),
        .width = window.output_extent(pair.input.width),
    });

    builder.emit(.{ .depthwise = .{
        .base = undefined,
        .input = expanded,
        .output = filtered,
        .parameters = builder.layer(),
        .window = window,
    } });

    if (block.excitation > 0) {
        const squeeze = builder.layer();
        const expand = builder.layer();

        builder.emit(.{ .excitation = .{
            .base = undefined,
            .expand = expand,
            .scratch = layout.vector,
            .squeeze = squeeze,
            .tensor = filtered,
        } });
    }

    var projection = pointwise_of(&.{filtered}, pair.output, builder.layer());

    if (block.residual()) {
        projection.residual = pair.input;
        projection.residual_present = 1;
    }

    builder.emit(.{ .pointwise = projection });
}

fn aspp(builder: *Builder) void {
    const layout = builder.layout;

    assert(layout.aspp.channels == aspp_channels);
    assert(layout.features.channels == features_channels);

    builder.emit(.{ .pointwise = pointwise_of(&.{layout.features}, layout.aspp, builder.layer()) });

    builder.emit(.{ .gate = .{
        .base = undefined,
        .features = layout.features,
        .parameters = builder.layer(),
        .scratch = layout.vector,
        .target = layout.aspp,
    } });
}

fn decode(builder: *Builder) void {
    const layout = builder.layout;
    const half = @divExact(aspp_channels, 2);
    var kept = layout.aspp.slice(.{ .count = half, .first = 0 });

    assert(layout.aspp.channels == aspp_channels);

    recurrent(
        builder,
        layout.aspp.slice(.{ .count = half, .first = half }),
        recurrent_channels.len - 1,
    );

    var level: u32 = decoder_levels.len;

    while (level > 0) : (level -= 1) {
        const index = level - 1;
        const decoded = layout.decoded[index];
        const channels_half = @divExact(decoder_levels[index].channels, 2);

        const segments = [_]program.Segment{
            .{ .region = kept, .upsampled = 1 },
            .{ .region = layout.states[index + 1], .upsampled = 1 },
            .{ .region = layout.blocks[skip_blocks[index]], .upsampled = 0 },
            .{ .region = layout.pooled[index], .upsampled = 0 },
        };

        builder.emit(.{ .dense = dense_of(&segments, decoded, builder.layer()) });

        recurrent(
            builder,
            decoded.slice(.{ .count = channels_half, .first = channels_half }),
            index,
        );

        kept = decoded.slice(.{ .count = channels_half, .first = 0 });
    }

    const finest = [_]program.Segment{
        .{ .region = kept, .upsampled = 1 },
        .{ .region = layout.states[0], .upsampled = 1 },
        .{ .region = layout.base.slice(.{ .count = 3, .first = 0 }), .upsampled = 0 },
    };

    const hidden = [_]program.Segment{.{ .region = layout.hidden_first, .upsampled = 0 }};

    builder.emit(.{ .dense = dense_of(&finest, layout.hidden_first, builder.layer()) });
    builder.emit(.{ .dense = dense_of(&hidden, layout.hidden, builder.layer()) });

    builder.emit(
        .{ .pointwise = pointwise_of(&.{layout.hidden}, layout.projection, builder.layer()) },
    );
}

fn recurrent(builder: *Builder, input: Region, index: u32) void {
    assert(index < recurrent_channels.len);
    assert(input.channels == recurrent_channels[index]);

    const hidden = builder.layout.states[index];
    const shape: Shape = .of(hidden);

    const gates = sub_region(builder.layout.scratch, .{
        .channels = 2 * hidden.channels,
        .height = hidden.height,
        .width = hidden.width,
    });

    const reset = sub_region_after(builder.layout.scratch, gates.range(), shape);
    const candidate = sub_region_after(builder.layout.scratch, reset.range(), shape);

    const gate_segments = [_]program.Segment{
        .{ .region = input, .upsampled = 0 },
        .{ .region = hidden, .upsampled = 0 },
    };

    const candidate_segments = [_]program.Segment{
        .{ .region = input, .upsampled = 0 },
        .{ .region = reset, .upsampled = 0 },
    };

    const step: program.Recurrent = .{
        .base = undefined,
        .candidate = candidate,
        .gates = gates,
        .hidden = hidden,
        .reset = reset,
    };

    builder.emit(.{ .dense = dense_of(&gate_segments, gates, builder.layer()) });
    builder.emit(.{ .recurrent_reset = step });
    builder.emit(.{ .dense = dense_of(&candidate_segments, candidate, builder.layer()) });
    builder.emit(.{ .recurrent_update = step });
}

fn coefficients(builder: *Builder) void {
    const layout = builder.layout;

    assert(layout.projection.channels == 4);
    assert(layout.base.channels == 4);

    const guide_pair: Pair = .{ .input = layout.base, .output = layout.guide_mean };

    builder.emit(.{ .depthwise = box_of(guide_pair, builder.layer()) });

    const target_pair: Pair = .{ .input = layout.projection, .output = layout.target_mean };

    builder.emit(.{ .depthwise = box_of(target_pair, builder.layer()) });

    builder.emit(.{ .product = .{
        .base = undefined,
        .left = layout.base,
        .output = layout.product,
        .right = layout.projection,
    } });

    const cross_pair: Pair = .{ .input = layout.product, .output = layout.cross_mean };

    builder.emit(.{ .depthwise = box_of(cross_pair, builder.layer()) });

    builder.emit(.{ .product = .{
        .base = undefined,
        .left = layout.base,
        .output = layout.product,
        .right = layout.base,
    } });

    const square_pair: Pair = .{ .input = layout.product, .output = layout.square_mean };

    builder.emit(.{ .depthwise = box_of(square_pair, builder.layer()) });

    builder.emit(.{ .covariance = .{
        .base = undefined,
        .cross = layout.cross_mean,
        .guide = layout.guide_mean,
        .target = layout.target_mean,
    } });

    builder.emit(.{ .covariance = .{
        .base = undefined,
        .cross = layout.square_mean,
        .guide = layout.guide_mean,
        .target = layout.guide_mean,
    } });

    coefficients_solve(builder);
}

fn coefficients_solve(builder: *Builder) void {
    const layout = builder.layout;
    const statistics = [_]Region{ layout.cross_mean, layout.square_mean, layout.hidden };

    assert(builder.cursor + refiner_connections.len == layer_count);
    assert(layout.coefficient_a.channels == 4);

    builder.emit(.{ .pointwise = pointwise_of(&statistics, layout.hidden_first, builder.layer()) });

    builder.emit(
        .{ .pointwise = pointwise_of(&.{layout.hidden_first}, layout.hidden, builder.layer()) },
    );

    builder.emit(
        .{ .pointwise = pointwise_of(&.{layout.hidden}, layout.coefficient_a, builder.layer()) },
    );

    builder.emit(.{ .offset = .{
        .base = undefined,
        .guide = layout.guide_mean,
        .offset = layout.coefficient_b,
        .slope = layout.coefficient_a,
        .target = layout.target_mean,
    } });
}

fn refine(builder: *Builder) void {
    const layout = builder.layout;

    assert(builder.cursor == layer_count);
    assert(layout.source.same_plane(layout.alpha.plane()));

    builder.emit(.{ .refine = .{
        .alpha = layout.alpha,
        .base = undefined,
        .foreground = layout.foreground,
        .offset = layout.coefficient_b,
        .slope = layout.coefficient_a,
        .source = layout.source,
    } });
}

fn pointwise_of(
    inputs: []const Region,
    output: Region,
    parameters: program.Parameters,
) program.Pointwise {
    assert(inputs.len > 0);
    assert(inputs.len <= program.pointwise_inputs_max);

    var result: program.Pointwise = .{
        .base = undefined,
        .input_count = @intCast(inputs.len),
        .inputs = undefined,
        .output = output,
        .parameters = parameters,
        .residual = output,
        .residual_present = 0,
    };

    @memcpy(result.inputs[0..inputs.len], inputs);

    return result;
}

fn dense_of(
    segments: []const program.Segment,
    output: Region,
    parameters: program.Parameters,
) program.Dense {
    assert(segments.len > 0);
    assert(segments.len <= program.dense_segments_max);

    var result: program.Dense = .{
        .base = undefined,
        .output = output,
        .parameters = parameters,
        .segment_count = @intCast(segments.len),
        .segments = undefined,
    };

    @memcpy(result.segments[0..segments.len], segments);

    return result;
}

fn box_of(pair: Pair, parameters: program.Parameters) program.Convolution {
    assert(pair.input.channels == box_window.groups);
    assert(pair.output.channels == box_window.groups);
    assert(parameters.weights_count == box_window.groups * 9);

    return .{
        .base = undefined,
        .input = pair.input,
        .output = pair.output,
        .parameters = parameters,
        .window = box_window,
    };
}

fn sub_region(container: Region, shape: Shape) Region {
    assert(shape.size() > 0);
    assert(shape.size() <= container.size());

    return .{
        .channels = shape.channels,
        .height = shape.height,
        .offset = container.offset,
        .width = shape.width,
    };
}

fn sub_region_after(container: Region, previous: program.Range, shape: Shape) Region {
    assert(shape.size() > 0);
    assert(previous.offset + previous.size + shape.size() <= container.offset + container.size());

    return .{
        .channels = shape.channels,
        .height = shape.height,
        .offset = previous.offset + previous.size,
        .width = shape.width,
    };
}

fn layout_build(plan: *const Plan, carver: *Carver) Layout {
    assert(plan.levels[0].height > 0);
    assert(carver.offset == 0);

    var layout: Layout = undefined;

    layout.depth = null;
    layout.segmenter = null;
    layout.frames = null;
    layout.guided = null;
    layout.subject_base = undefined;

    var level: u32 = 1;

    layout.base = plan.region(carver, .{ .channels = 4, .level = 0 });
    layout.stem = plan.region(carver, .{ .channels = 16, .level = 1 });

    for (blocks, 0..) |block, index| {
        if (block.stride == 2) level += 1;

        layout.blocks[index] = plan.region(carver, .{ .channels = block.output, .level = level });
    }

    layout.features = plan.region(carver, .{ .channels = features_channels, .level = level });
    layout.aspp = plan.region(carver, .{ .channels = aspp_channels, .level = level });

    for (&layout.pooled, 1..) |*region, pooled_level| {
        region.* = plan.region(carver, .{ .channels = 3, .level = @intCast(pooled_level) });
    }

    for (&layout.states, recurrent_channels, 1..) |*region, channels, state_level| {
        region.* = plan.region(carver, .{ .channels = channels, .level = @intCast(state_level) });
    }

    for (&layout.decoded, decoder_levels, 1..) |*region, entry, decoded_level| {
        const placement: Placement = .{
            .channels = entry.channels,
            .level = @intCast(decoded_level),
        };

        region.* = plan.region(carver, placement);
    }

    layout_refiner(plan, carver, &layout);

    layout.scratch = carver.take_flat(plan.scratch_size());
    layout.filtered = carver.take_flat(plan.filtered_size());
    layout.vector = carver.take_flat(vector_size);

    return layout;
}

fn layout_frames(plan: *const Plan, carver: *Carver, layout: *Layout) void {
    assert(plan.source.width % 2 == 0);
    assert(carver.offset > 0);

    const pixel_count = plan.source.height * plan.source.width;

    const image: Region = .{
        .channels = 3,
        .height = plan.source.height,
        .offset = 0,
        .width = plan.source.width,
    };

    const thumbnail = plan.thumbnail();

    const cells: Region = .{
        .channels = 1,
        .height = thumbnail.height,
        .offset = 0,
        .width = thumbnail.width,
    };

    layout.frames = .{
        .image = carver.take(image),
        .input = carver.take_flat(@divExact(pixel_count, 2)),
        .output = carver.take_flat(@divExact(pixel_count, 2)),
        .subject = carver.take(cells),
        .thumbnail = carver.take(cells),
    };

    layout.blur_first = plan.region(carver, .{ .channels = 4, .level = 0 });
    layout.blur_second = plan.region(carver, .{ .channels = 4, .level = 0 });
    layout.subject_base = plan.region(carver, .{ .channels = 1, .level = 0 });
}

fn layout_guided(plan: *const Plan, carver: *Carver, layout: *Layout) void {
    assert(layout.frames != null);
    assert(carver.offset > 0);

    layout.guided = guided_take(plan, carver);
}

fn guided_take(plan: *const Plan, carver: *Carver) Guided {
    assert(plan.source.height > 0);
    assert(carver.offset > 0);

    const shape: Region = .{
        .channels = cpu.guided_coefficient_count,
        .height = @divCeil(plan.source.height, guided_subsampling),
        .offset = 0,
        .width = @divCeil(plan.source.width, guided_subsampling),
    };

    comptime assert(cpu.guided_subsampled_count == cpu.guided_coefficient_count);

    return .{
        .coefficients = carver.take(shape),
        .scratch = carver.take(shape),
        .subsampled = carver.take(shape),
    };
}

fn layout_refiner(plan: *const Plan, carver: *Carver, layout: *Layout) void {
    assert(plan.levels[0].height > 0);
    assert(carver.offset > 0);

    const hidden: Placement = .{ .channels = decode_zero_channels, .level = 0 };
    const guide: Placement = .{ .channels = 4, .level = 0 };

    layout.hidden_first = plan.region(carver, hidden);
    layout.hidden = plan.region(carver, hidden);
    layout.projection = plan.region(carver, guide);
    layout.guide_mean = plan.region(carver, guide);
    layout.target_mean = plan.region(carver, guide);
    layout.cross_mean = plan.region(carver, guide);
    layout.square_mean = plan.region(carver, guide);
    layout.product = plan.region(carver, guide);
    layout.coefficient_a = plan.region(carver, guide);
    layout.coefficient_b = plan.region(carver, guide);

    const source: Region = .{
        .channels = 3,
        .height = plan.source.height,
        .offset = 0,
        .width = plan.source.width,
    };

    layout.source = carver.take(source);
    layout.foreground = carver.take(source);

    layout.alpha = carver.take(
        .{ .channels = 1, .height = source.height, .offset = 0, .width = source.width },
    );
}

fn model_verify(model: []const u8) Error!void {
    assert(model.len <= onnx.model_bytes_max);
    assert(model_digest.len == 64);

    var digest: [std.crypto.hash.sha2.Sha256.digest_length]u8 = undefined;

    const hash_options: std.crypto.hash.sha2.Sha256.Options = .{};

    std.crypto.hash.sha2.Sha256.hash(model, &digest, hash_options);

    const hex = std.fmt.bytesToHex(digest, .lower);

    if (!std.mem.eql(u8, &hex, model_digest)) return error.ModelUnknown;
}

fn layers_bind(matting: *Matting, graph: *const onnx.Graph) Error!void {
    assert(graph.node_count > 0);
    assert(matting.weights.len >= weights_size);

    var offset: u32 = 0;
    var index: u32 = 0;

    for (graph.nodes[0..graph.node_count]) |*node| {
        if (node.operation != .conv) continue;
        if (index == layer_count) return error.ModelMismatch;

        offset = try matting.layer_bind(graph, node, .{ .index = index, .offset = offset });
        index += 1;
    }

    if (index != layer_count) return error.ModelMismatch;

    assert(offset == weights_size);
}

fn layer_bind(
    matting: *Matting,
    graph: *const onnx.Graph,
    node: *const onnx.Node,
    binding: Binding,
) Error!u32 {
    assert(node.operation == .conv);
    assert(binding.index < layer_count);

    const specification = &specifications[binding.index];
    const has_bias = node.input_count == 3;

    try geometry_verify(graph, node, specification);

    if (has_bias != specification.bias) return error.ModelMismatch;

    const weight_count = specification.weight_count();
    const weights = matting.weights[binding.offset..][0..weight_count];

    try tensor_copy(graph, &.{
        .specification = specification,
        .target = weights,
        .value = node.inputs[1],
    });

    const bias_first = binding.offset + weight_count;
    var bias_count: u32 = 0;

    if (has_bias) {
        const values = matting.weights[bias_first..][0..specification.channels_output];

        try tensor_copy(graph, &.{
            .specification = null,
            .target = values,
            .value = node.inputs[2],
        });

        bias_count = specification.channels_output;
    }

    matting.layers[binding.index] = .{
        .activation = @backingInt(specification.activation),
        .bias = bias_first,
        .bias_count = bias_count,
        .weights = binding.offset,
        .weights_count = weight_count,
    };

    const offset_next = binding.offset + specification.parameter_count();

    assert(offset_next <= weights_size);

    return offset_next;
}

fn geometry_verify(
    graph: *const onnx.Graph,
    node: *const onnx.Node,
    specification: *const Specification,
) Error!void {
    assert(node.operation == .conv);
    assert(specification.window.kernel > 0);

    const window = specification.window;
    const kernel: i64 = window.kernel;
    const stride: i64 = window.stride;
    const dilation: i64 = window.dilation;
    const padding: i64 = window.padding;
    const pads = [4]i64{ padding, padding, padding, padding };

    if (!ints_match(graph, node, "kernel_shape", &.{ kernel, kernel })) return error.ModelMismatch;
    if (!ints_match(graph, node, "strides", &.{ stride, stride })) return error.ModelMismatch;
    if (!ints_match(graph, node, "dilations", &.{ dilation, dilation })) return error.ModelMismatch;
    if (!ints_match(graph, node, "pads", &pads)) return error.ModelMismatch;

    const group = if (graph.attribute(node, "group")) |entry| entry.int else 1;

    if (group != window.groups) return error.ModelMismatch;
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

fn tensor_copy(graph: *const onnx.Graph, copy: *const TensorCopy) Error!void {
    if (copy.specification) |expected| assert(expected.channels_output > 0);

    assert(copy.value < graph.value_count);
    assert(copy.target.len > 0);

    const target = copy.target;
    const index = graph.value_tensors[copy.value] orelse return error.ModelMismatch;
    const tensor = &graph.tensors[index];
    const count = tensor.element_count() orelse return error.ModelMismatch;

    if (tensor.data_type != .float) return error.ModelMismatch;
    if (tensor.encoding != .raw) return error.ModelMismatch;
    if (count != target.len) return error.ModelMismatch;
    if (tensor.bytes.len != target.len * @sizeOf(f32)) return error.ModelMismatch;

    if (copy.specification) |expected| {
        const kernel: i64 = expected.window.kernel;
        const per_group: i64 = @divExact(expected.channels_input, expected.window.groups);
        const dims = [4]i64{ expected.channels_output, per_group, kernel, kernel };

        if (!std.mem.eql(i64, tensor.dims[0..tensor.rank], &dims)) return error.ModelMismatch;
    }

    for (target, 0..) |*element, position| {
        const bits = std.mem.readInt(u32, tensor.bytes[position * 4 ..][0..4], .little);

        element.* = @bitCast(bits);

        if (!std.math.isFinite(element.*)) return error.ModelMismatch;
    }
}

fn specifications_build() [layer_count]Specification {
    @setEvalBranchQuota(100_000);

    var list: SpecificationList = .{ .count = 0, .items = undefined };

    list.append(stem_specification);

    for (blocks) |block| {
        block_specifications(&list, &block);
    }

    for (head_connections) |connection| {
        list.append(pointwise_specification(connection));
    }

    recurrent_specifications(&list, recurrent_channels[recurrent_channels.len - 1]);

    var level: u32 = decoder_levels.len;

    while (level > 0) : (level -= 1) {
        const entry = decoder_levels[level - 1];

        const fusion: Connection = .{
            .activation = .relu,
            .bias = true,
            .input = entry.input,
            .output = entry.channels,
        };

        list.append(dense_specification(fusion));
        recurrent_specifications(&list, @divExact(entry.channels, 2));
    }

    for (output_connections) |connection| {
        list.append(dense_specification(connection));
    }

    list.append(pointwise_specification(projection_connection));
    refiner_specifications(&list);

    assert(list.count == layer_count);

    return list.items;
}

fn block_specifications(list: *SpecificationList, block: *const Block) void {
    assert(block.expansion >= block.input);
    assert(block.output > 0);

    if (block.expansion != block.input) {
        const expansion: Connection = .{
            .activation = block.activation,
            .bias = true,
            .input = block.input,
            .output = block.expansion,
        };

        list.append(pointwise_specification(expansion));
    }

    list.append(.{
        .activation = block.activation,
        .bias = true,
        .channels_input = block.expansion,
        .channels_output = block.expansion,
        .window = block.window(),
    });

    if (block.excitation > 0) {
        const squeeze: Connection = .{
            .activation = .relu,
            .bias = true,
            .input = block.expansion,
            .output = block.excitation,
        };

        const expand: Connection = .{
            .activation = .hard_sigmoid,
            .bias = true,
            .input = block.excitation,
            .output = block.expansion,
        };

        list.append(pointwise_specification(squeeze));
        list.append(pointwise_specification(expand));
    }

    const projection: Connection = .{
        .activation = .identity,
        .bias = true,
        .input = block.expansion,
        .output = block.output,
    };

    list.append(pointwise_specification(projection));
}

fn recurrent_specifications(list: *SpecificationList, channels: u32) void {
    assert(channels > 0);
    assert(list.count + 2 <= layer_count);

    const gate: Connection = .{
        .activation = .sigmoid,
        .bias = true,
        .input = 2 * channels,
        .output = 2 * channels,
    };

    const candidate: Connection = .{
        .activation = .tanh,
        .bias = true,
        .input = 2 * channels,
        .output = channels,
    };

    list.append(dense_specification(gate));
    list.append(dense_specification(candidate));
}

fn refiner_specifications(list: *SpecificationList) void {
    assert(list.count + 4 + refiner_connections.len == layer_count);
    assert(box_window.groups == 4);

    for (0..4) |_| {
        list.append(.{
            .activation = .identity,
            .bias = false,
            .channels_input = 4,
            .channels_output = 4,
            .window = box_window,
        });
    }

    for (refiner_connections) |connection| {
        list.append(pointwise_specification(connection));
    }
}

fn pointwise_specification(connection: Connection) Specification {
    assert(connection.input > 0);
    assert(connection.output > 0);

    return .{
        .activation = connection.activation,
        .bias = connection.bias,
        .channels_input = connection.input,
        .channels_output = connection.output,
        .window = pointwise_window,
    };
}

fn dense_specification(connection: Connection) Specification {
    assert(connection.input > 0);
    assert(connection.output > 0);

    return .{
        .activation = connection.activation,
        .bias = connection.bias,
        .channels_input = connection.input,
        .channels_output = connection.output,
        .window = dense_window,
    };
}

fn weights_count() u32 {
    @setEvalBranchQuota(100_000);

    var total: u32 = 0;

    for (&specifications) |*specification| {
        total += specification.parameter_count();
    }

    assert(total > 0);

    return total;
}
