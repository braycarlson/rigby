const std = @import("std");

const assert = std.debug.assert;

pub const Region = extern struct {
    channels: u32,
    height: u32,
    offset: u32,
    width: u32,

    pub fn plane_size(region: Region) u32 {
        assert(region.height > 0);
        assert(region.width > 0);

        return region.height * region.width;
    }

    pub fn size(region: Region) u32 {
        assert(region.channels > 0);
        assert(region.channels <= channels_max);

        return region.channels * region.plane_size();
    }

    pub fn slice(region: Region, span: Span) Region {
        assert(span.count > 0);
        assert(span.first + span.count <= region.channels);

        return .{
            .channels = span.count,
            .height = region.height,
            .offset = region.offset + span.first * region.plane_size(),
            .width = region.width,
        };
    }

    pub fn plane(region: Region) Plane {
        assert(region.height > 0);
        assert(region.width > 0);

        return .{ .height = region.height, .width = region.width };
    }

    pub fn range(region: Region) Range {
        assert(region.size() > 0);
        assert(region.offset <= std.math.maxInt(u32) - region.size());

        return .{ .offset = region.offset, .size = region.size() };
    }

    pub fn same_plane(region: Region, other: Plane) bool {
        assert(region.size() > 0);
        assert(other.height > 0);

        if (region.height != other.height) return false;

        return region.width == other.width;
    }

    pub fn shifted(region: Region, distance: u32) Region {
        assert(region.size() > 0);
        assert(region.offset <= std.math.maxInt(u32) - distance);

        var result = region;

        result.offset += distance;

        return result;
    }

    pub fn disjoint(region: Region, other: Range) bool {
        assert(region.size() > 0);
        assert(other.size > 0);

        if (region.offset + region.size() <= other.offset) return true;

        return other.offset + other.size <= region.offset;
    }
};

pub const Plane = struct {
    height: u32,
    width: u32,
};

pub const Range = struct {
    offset: u32,
    size: u32,
};

pub const Span = struct {
    count: u32,
    first: u32,
};

pub const Parameters = extern struct {
    activation: u32,
    bias: u32,
    bias_count: u32,
    weights: u32,
    weights_count: u32,
};

pub const Window = extern struct {
    dilation: u32,
    groups: u32,
    kernel: u32,
    padding: u32,
    stride: u32,

    pub fn output_extent(window: *const Window, extent: u32) u32 {
        assert(extent > 0);
        assert(window.stride > 0);

        const span = window.dilation * (window.kernel - 1) + 1;
        const padded = extent + 2 * window.padding;

        assert(padded >= span);

        return @divFloor(padded - span, window.stride) + 1;
    }
};

pub const Base = extern struct {
    activations: u64,
    activations_count: u32,
    weights_count: u32,
    weights: u64,
};

pub const Segment = extern struct {
    region: Region,
    upsampled: u32,
};

pub const Convolution = extern struct {
    base: Base,
    input: Region,
    output: Region,
    parameters: Parameters,
    window: Window,
};

pub const Pointwise = extern struct {
    base: Base,
    input_count: u32,
    inputs: [pointwise_inputs_max]Region,
    output: Region,
    parameters: Parameters,
    residual: Region,
    residual_present: u32,
};

pub const Dense = extern struct {
    base: Base,
    output: Region,
    parameters: Parameters,
    segment_count: u32,
    segments: [dense_segments_max]Segment,
};

pub const Excitation = extern struct {
    base: Base,
    expand: Parameters,
    scratch: Region,
    squeeze: Parameters,
    tensor: Region,
};

pub const Gate = extern struct {
    base: Base,
    features: Region,
    parameters: Parameters,
    scratch: Region,
    target: Region,
};

pub const Flow = extern struct {
    base: Base,
    input: Region,
    output: Region,
};

pub const ResizeMode = enum(u32) {
    corners,
    half_pixel,
    nearest,
};

pub const Resize = extern struct {
    area: u32,
    base: Base,
    input: Region,
    mode: u32,
    output: Region,
    resized_height: u32,
    resized_width: u32,
    scale: f32,
};

pub const Product = extern struct {
    base: Base,
    left: Region,
    output: Region,
    right: Region,
};

pub const Recurrent = extern struct {
    base: Base,
    candidate: Region,
    gates: Region,
    hidden: Region,
    reset: Region,
};

pub const Covariance = extern struct {
    base: Base,
    cross: Region,
    guide: Region,
    target: Region,
};

pub const GuidedApply = extern struct {
    alpha: Region,
    base: Base,
    coefficients: Region,
    image: Region,
};

pub const GuidedGather = extern struct {
    alpha: Region,
    base: Base,
    image: Region,
    subsampled: Region,
};

pub const GuidedSolve = extern struct {
    base: Base,
    coefficients: Region,
    epsilon: f32,
    radius: u32,
    subsampled: Region,
};

pub const Offset = extern struct {
    base: Base,
    guide: Region,
    offset: Region,
    slope: Region,
    target: Region,
};

pub const Refine = extern struct {
    base: Base,
    alpha: Region,
    foreground: Region,
    offset: Region,
    slope: Region,
    source: Region,
};

pub const Unpack = extern struct {
    base: Base,
    frame: Region,
    mirror: u32,
    output: Region,
};

pub const Mask = extern struct {
    alpha: Region,
    base: Base,
    image: Region,
    output: Region,
};

pub const Blur = extern struct {
    base: Base,
    horizontal: u32,
    input: Region,
    output: Region,
    radius: u32,
};

pub const Background = enum(u32) {
    blur,
    color,
    image,
    none,
};

pub const Composite = extern struct {
    alpha: Region,
    alpha_high: f32,
    alpha_low: f32,
    background: u32,
    base: Base,
    blurred: Region,
    color: [3]f32,
    foreground: Region,
    frame: Region,
    image: Region,
    source: Region,
};

pub const Reduce = extern struct {
    base: Base,
    input: Region,
    output: Region,
};

pub const Linear = extern struct {
    base: Base,
    input: Region,
    output: Region,
    parameters: Parameters,
};

pub const Scale = extern struct {
    base: Base,
    scales: Region,
    tensor: Region,
};

pub const Kernel = extern struct {
    groups: u32,
    height: u32,
    padding: u32,
    stride: u32,
    width: u32,
};

pub const ConvolutionCausal = extern struct {
    input: Region,
    kernel: Kernel,
    output: Region,
    parameters: Parameters,
    residual: Region,
    residual_present: u32,
};

pub const ConvolutionTransposed = extern struct {
    input: Region,
    kernel: Kernel,
    output: Region,
    parameters: Parameters,
};

pub const Gru = extern struct {
    hidden: Region,
    input: Region,
    parameters: Parameters,
    scratch: Region,
};

pub const History = extern struct {
    frame: Region,
    history: Region,
};

pub const NormAxis = enum(u32) {
    channels,
    plane,
};

pub const LayerNorm = extern struct {
    axis: u32,
    beta: u32,
    beta_present: u32,
    epsilon: f32,
    gamma: u32,
    input: Region,
    output: Region,
};

pub const Attention = extern struct {
    base: Base,
    cache_keys: Region,
    cache_present: u32,
    cache_roll: u32,
    cache_values: Region,
    causal: u32,
    heads: u32,
    keys: Region,
    output: Region,
    queries: Region,
    scale: f32,
    values: Region,
};

pub const DepthStatistics = extern struct {
    alpha: Region,
    base: Base,
    depth: Region,
    statistics: Region,
};

pub const DepthForeground = extern struct {
    alpha: Region,
    base: Base,
    depth: Region,
    statistics: Region,
};

pub const DepthBlur = extern struct {
    base: Base,
    depth: Region,
    far: Region,
    near: Region,
    statistics: Region,
};

pub const PatchSoftmax = extern struct {
    base: Base,
    patch: u32,
    scores: Region,
};

pub const PatchContext = extern struct {
    base: Base,
    context: Region,
    keys: Region,
    patch: u32,
    scores: Region,
};

pub const PatchGate = extern struct {
    base: Base,
    context: Region,
    output: Region,
    patch: u32,
    values: Region,
};

pub const Recolor = extern struct {
    base: Base,
    classes: Region,
    colors: [recolor_targets]Tint,
    image: Region,
};

pub const Tint = extern struct {
    channel: u32,
    color: [3]f32,
    present: u32,
};

pub const Activate = extern struct {
    activation: u32,
    base: Base,
    input: Region,
    output: Region,
};

pub const PlaneCopy = extern struct {
    addend: u32,
    addend_present: u32,
    base: Base,
    count: u32,
    input: Region,
    input_first: u32,
    input_present: u32,
    output: Region,
    output_first: u32,
};

pub const LinearGrouped = extern struct {
    groups: u32,
    input: Region,
    output: Region,
    parameters: Parameters,
    residual: Region,
    residual_present: u32,
};

pub const Patches = extern struct {
    base: Base,
    input: Region,
    kernel: u32,
    origin: i32,
    output: Region,
    stride: u32,
};

pub const Rectified = extern struct {
    base: Base,
    input: Region,
    output: Region,
    parameters: Parameters,
    residual: Region,
    residual_present: u32,
    slopes: u32,
};

pub const VolumeSegment = extern struct {
    region: Region,
    step: u32,
};

pub const Volume = extern struct {
    base: Base,
    depth: u32,
    kernel: u32,
    output: Region,
    output_step: u32,
    parameters: Parameters,
    residual: Region,
    residual_present: u32,
    segment_count: u32,
    segments: [volume_segments_max]VolumeSegment,

    pub fn part(operation: *const Volume, depth: u32) Operation {
        assert(depth < operation.depth);
        assert(operation.segment_count > 0);

        const output = operation.output.shifted(depth * operation.output_step);
        const segments = operation.segments[0..operation.segment_count];

        switch (operation.kernel) {
            1 => {
                var inputs: [pointwise_inputs_max]Region = undefined;

                for (segments, 0..) |segment, index| {
                    inputs[index] = segment.region.shifted(depth * segment.step);
                }

                return .{ .pointwise = .{
                    .base = undefined,
                    .input_count = operation.segment_count,
                    .inputs = inputs,
                    .output = output,
                    .parameters = operation.parameters,
                    .residual = operation.residual.shifted(depth * operation.output_step),
                    .residual_present = operation.residual_present,
                } };
            },
            3 => {
                var parts: [dense_segments_max]Segment = undefined;

                for (segments, 0..) |segment, index| {
                    parts[index] = .{
                        .region = segment.region.shifted(depth * segment.step),
                        .upsampled = 0,
                    };
                }

                return .{ .dense = .{
                    .base = undefined,
                    .output = output,
                    .parameters = operation.parameters,
                    .segment_count = operation.segment_count,
                    .segments = parts,
                } };
            },
            else => {
                assert(operation.kernel == 7);
                assert(operation.segment_count == 1);

                return .{ .convolution = .{
                    .base = undefined,
                    .input = segments[0].region.shifted(depth * segments[0].step),
                    .output = output,
                    .parameters = operation.parameters,
                    .window = volume_window,
                } };
            },
        }
    }
};

pub const ChannelAffine = extern struct {
    activation: u32,
    base: Base,
    channels: u32,
    input: Region,
    output: Region,
    scale: u32,
    shift: u32,
};

pub const Modulate = extern struct {
    activation: u32,
    base: Base,
    epsilon: f32,
    input: Region,
    modulation: Region,
    output: Region,
};

pub const Shuffle = extern struct {
    activation: u32,
    base: Base,
    input: Region,
    output: Region,

    pub const Factors = struct {
        height: u32,
        width: u32,
    };

    pub fn factors(shuffle: *const Shuffle) Factors {
        assert(shuffle.input.height > 0);
        assert(shuffle.input.width > 0);

        const result: Factors = .{
            .height = @divExact(shuffle.output.height, shuffle.input.height),
            .width = @divExact(shuffle.output.width, shuffle.input.width),
        };

        assert(result.height > 0);
        assert(result.width > 0);
        assert(shuffle.input.channels == shuffle.output.channels * result.height * result.width);

        return result;
    }

    pub fn source(shuffle: *const Shuffle, index: u32) u32 {
        assert(index < shuffle.output.size());

        const upscale = shuffle.factors();
        const plane = shuffle.output.plane_size();
        const channel = @divFloor(index, plane);
        const row = @divFloor(index % plane, shuffle.output.width);
        const column = index % shuffle.output.width;
        const phase = (row % upscale.height) * upscale.width + column % upscale.width;
        const plane_offset = @divFloor(row, upscale.height) * shuffle.input.width +
            @divFloor(column, upscale.width);
        const input_channel = channel * upscale.height * upscale.width + phase;
        const result = input_channel * shuffle.input.plane_size() + plane_offset;

        assert(result < shuffle.input.size());

        return result;
    }
};

pub const ResponseNorm = extern struct {
    base: Base,
    beta: u32,
    epsilon: f32,
    gamma: u32,
    input: Region,
    output: Region,
    scratch: Region,
};

pub const MotionInput = extern struct {
    base: Base,
    depth: u32,
    feature: Region,
    kinematics: Region,
    output: Region,
};

pub const MotionField = extern struct {
    base: Base,
    depth: u32,
    field: Region,
    kinematics: Region,
    mask: Region,
};

pub const VolumeSample = extern struct {
    base: Base,
    depth: u32,
    field: Region,
    input: Region,
    output: Region,
};

pub const Crop = extern struct {
    base: Base,
    input: Region,
    matrix: Region,
    output: Region,
};

pub const Paste = extern struct {
    base: Base,
    face: Region,
    frame: Region,
    image: Region,
    matrix: [6]f32,
};

pub const KeypointsMode = enum(u32) {
    drive,
    source,
    stitch,
};

pub const Keypoints = extern struct {
    base: Base,
    input: Region,
    kinematics: Region,
    mode: u32,
    state: Region,
    stitch: Region,
};

pub const Codebook = extern struct {
    base: Base,
    bias: u32,
    bias_present: u32,
    entries: u32,
    input: Region,
    output: Region,
    pool: u32,
    scores: u32,
    table: u32,
};

pub const Rotary = extern struct {
    base: Base,
    positions: u32,
    table: u32,
    tensor: Region,
};

pub const Unfold = extern struct {
    base: Base,
    dilation: u32,
    input: Region,
    kernel: u32,
    origin: i32,
    output: Region,
    snake: u32,
    snake_present: u32,
    stride: u32,
};

pub const Frames = struct {
    image: Region,
    input: Region,
    output: Region,
    subject: Region,
    thumbnail: Region,
};

pub const Executable = struct {
    activation_size: u32,
    frames: ?Frames,
    operations: []const Operation,
    weights: []f32,
};

pub const Operation = union(enum) {
    activate: Activate,
    add: Product,
    attention: Attention,
    blur: Blur,
    channel_affine: ChannelAffine,
    channel_mean: Flow,
    codebook: Codebook,
    composite: Composite,
    convolution: Convolution,
    convolution_causal: ConvolutionCausal,
    convolution_transposed: ConvolutionTransposed,
    covariance: Covariance,
    crop: Crop,
    dense: Dense,
    depth_blur: DepthBlur,
    depth_foreground: DepthForeground,
    depth_statistics: DepthStatistics,
    depthwise: Convolution,
    excitation: Excitation,
    gate: Gate,
    gru: Gru,
    guided_apply: GuidedApply,
    guided_gather: GuidedGather,
    guided_solve: GuidedSolve,
    history: History,
    instance_modulate: Modulate,
    keypoints: Keypoints,
    layer_norm: LayerNorm,
    linear_grouped: LinearGrouped,
    mask: Mask,
    motion_field: MotionField,
    motion_input: MotionInput,
    normalize: Flow,
    offset: Offset,
    paste: Paste,
    patch_context: PatchContext,
    patch_gate: PatchGate,
    patch_softmax: PatchSoftmax,
    patches: Patches,
    pixel_shuffle: Shuffle,
    plane_copy: PlaneCopy,
    pointwise: Pointwise,
    pool: Flow,
    pool_max: Flow,
    product: Product,
    recolor: Recolor,
    recurrent_reset: Recurrent,
    recurrent_update: Recurrent,
    rectified: Rectified,
    refine: Refine,
    resize: Resize,
    response_norm: ResponseNorm,
    rotary: Rotary,
    softmax: Flow,
    transpose: Flow,
    unfold: Unfold,
    unpack: Unpack,
    upsample: Flow,
    volume: Volume,
    volume_sample: VolumeSample,

    pub fn host_only(operation: *const Operation) bool {
        assert(@backingInt(operation.*) < @typeInfo(Operation).@"union".field_names.len);

        return switch (operation.*) {
            .convolution_causal,
            .gru,
            .history,
            .linear_grouped,
            .patches,
            .pool_max,
            .rectified,
            .transpose,
            => true,
            else => false,
        };
    }
};

pub const Program = struct {
    count: u32,
    operations: [operations_max]Operation,

    pub const empty: Program = .{ .count = 0, .operations = undefined };

    pub fn append(program: *Program, operation: Operation) void {
        assert(program.count < operations_max);
        assert(@backingInt(operation) < @typeInfo(Operation).@"union".field_names.len);

        program.operations[program.count] = operation;
        program.count += 1;
    }

    pub fn slice(program: *const Program) []const Operation {
        assert(program.count <= operations_max);
        assert(program.count > 0);

        return program.operations[0..program.count];
    }
};

pub const channels_max: u32 = 1 << 15;
pub const attention_keys_max: u32 = 2048;
pub const blur_passes: u32 = 3;
pub const dense_segments_max: u32 = 4;
pub const normalize_deviation = [3]f32{ 0.229, 0.224, 0.225 };
pub const normalize_mean = [3]f32{ 0.485, 0.456, 0.406 };
pub const operations_max: u32 = 1024;
pub const pointwise_inputs_max: u32 = 3;
pub const recolor_targets: u32 = 2;
pub const volume_segments_max: u32 = 2;

pub const volume_window: Window = .{
    .dilation = 1,
    .groups = 1,
    .kernel = 7,
    .padding = 3,
    .stride = 1,
};

pub const program_bytes_max: u32 = 384 << 10;

comptime {
    assert(blur_passes >= 1);
    assert(@sizeOf(Composite) <= 4096);
    assert(@sizeOf(Region) == 16);
    assert(@sizeOf(Base) == 24);
    assert(@sizeOf(Dense) <= 4096);
    assert(@sizeOf(Pointwise) <= 4096);
    assert(@sizeOf(Rectified) <= 4096);
    assert(@sizeOf(Attention) <= 4096);
    assert(@sizeOf(Volume) <= 4096);
    assert(@sizeOf(Program) <= program_bytes_max);
}

const testing = std.testing;

test "a channel slice moves the offset by whole planes" {
    const region: Region = .{ .channels = 8, .height = 3, .offset = 100, .width = 5 };
    const middle = region.slice(.{ .count = 2, .first = 3 });

    try testing.expectEqual(@as(u32, 100 + 3 * 15), middle.offset);
    try testing.expectEqual(@as(u32, 2), middle.channels);
    try testing.expect(!middle.disjoint(region.range()));
}

test "regions that touch end to end are disjoint" {
    const first: Region = .{ .channels = 1, .height = 2, .offset = 0, .width = 2 };
    const second: Region = .{ .channels = 1, .height = 2, .offset = 4, .width = 2 };
    const overlapping: Region = .{ .channels = 1, .height = 2, .offset = 3, .width = 2 };

    try testing.expect(first.disjoint(second.range()));
    try testing.expect(!first.disjoint(overlapping.range()));
}

test "a shuffle reads every input element once, from where the inverse placement puts it" {
    const factors_tried = [_]Shuffle.Factors{
        .{ .height = 2, .width = 2 },
        .{ .height = 1, .width = 5 },
        .{ .height = 3, .width = 1 },
    };

    for (factors_tried) |upscale| {
        const phases = upscale.height * upscale.width;
        const input: Region = .{ .channels = 2 * phases, .height = 3, .offset = 0, .width = 4 };

        const output: Region = .{
            .channels = 2,
            .height = 3 * upscale.height,
            .offset = input.size(),
            .width = 4 * upscale.width,
        };

        const shuffle: Shuffle = .{
            .activation = 0,
            .base = undefined,
            .input = input,
            .output = output,
        };

        var visited: [2 * 6 * 3 * 4]bool = @splat(false);

        for (0..input.size()) |index| {
            const channel = @divFloor(index, input.plane_size());
            const row = @divFloor(index % input.plane_size(), input.width);
            const column = index % input.width;
            const phase = channel % phases;
            const target_row = row * upscale.height + @divFloor(phase, upscale.width);
            const target_column = column * upscale.width + phase % upscale.width;
            const target_plane = @divFloor(channel, phases) * output.plane_size();
            const target = target_plane + target_row * output.width + target_column;

            try testing.expectEqual(index, shuffle.source(@intCast(target)));
            try testing.expect(!visited[target]);

            visited[target] = true;
        }

        try testing.expect(std.mem.allEqual(bool, visited[0..output.size()], true));
    }
}
