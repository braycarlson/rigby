const std = @import("std");

const program = @import("program.zig");

const Region = program.Region;
const assert = std.debug.assert;

pub const Reduce = extern struct {
    activations: u64,
    input: Region,
    output: u64,
};

pub const Codebook = extern struct {
    partials: u64,
    search: program.Codebook,
};

pub const Linear = extern struct {
    activation: u32,
    bias: u64,
    input: u64,
    input_count: u32,
    output: u64,
    output_count: u32,
    weights: u64,
};

pub const Gate = extern struct {
    activation: u32,
    activations: u64,
    bias: u64,
    input: u64,
    input_count: u32,
    tensor: Region,
    weights: u64,
};

pub const Unpack = extern struct {
    activations: u64,
    exposure: u64,
    frame: u64,
    frame_size: u32,
    mirror: u32,
    output: Region,
};

pub const GuidedSolve = extern struct {
    base: program.Base,
    coefficients: Region,
    epsilon: f32,
    exposure: u64,
    radius: u32,
    subsampled: Region,
};

pub const Refine = extern struct {
    alpha: Region,
    base: program.Base,
    exposure: u64,
    foreground: Region,
    offset: Region,
    slope: Region,
    source: Region,
};

pub const Composite = extern struct {
    alpha: Region,
    alpha_high: f32,
    alpha_low: f32,
    background: u32,
    base: program.Base,
    blurred: Region,
    color: [3]f32,
    exposure: u64,
    foreground: Region,
    frame: u64,
    frame_size: u32,
    image: Region,
    source: Region,
};

pub const Paste = extern struct {
    base: program.Base,
    face: Region,
    frame: u64,
    frame_size: u32,
    image: Region,
    matrix: [6]f32,
};

pub const LayerNorm = extern struct {
    axis: u32,
    base: program.Base,
    beta: u32,
    beta_present: u32,
    epsilon: f32,
    gamma: u32,
    input: Region,
    output: Region,
};

pub const ConvolutionTransposed = extern struct {
    base: program.Base,
    input: Region,
    kernel: program.Kernel,
    output: Region,
    parameters: program.Parameters,
};

pub const Inputs = extern struct {
    channels: u32,
    count: u32,
    firsts: [inputs_max]u32,
    regions: [inputs_max]Region,
    upsampled: [inputs_max]u32,
};

pub const Depths = extern struct {
    count: u32,
    output_step: u32,
    steps: [inputs_max]u32,

    pub const single: Depths = .{ .count = 1, .output_step = 0, .steps = @splat(0) };
};

pub const Dense = extern struct {
    activation: u32,
    activations: u64,
    bias: u64,
    channels_padded: u32,
    depths: Depths,
    inputs: Inputs,
    output: Region,
    weights: u64,
};

pub const Pointwise = extern struct {
    activation: u32,
    activations: u64,
    bias: u64,
    channels_padded: u32,
    inputs: Inputs,
    output: Region,
    partials: u64,
    residual: Region,
    residual_present: u32,
    splits: u32,
    weights: u64,
};

pub const DenseTile = struct {
    channels: u32,
    prefetch: bool,
    rows: u32,
    warps_channel: u32,

    pub fn block_channels(tile: DenseTile) u32 {
        assert(tile.channels % 4 == 0);
        assert(warps % tile.warps_channel == 0);

        return tile.warps_channel * tile.channels;
    }

    pub fn block_rows(tile: DenseTile) u32 {
        assert(tile.rows > 0);
        assert(warps % tile.warps_channel == 0);

        return @divExact(warps, tile.warps_channel) * tile.rows;
    }
};

pub const PointwiseTile = struct {
    channels: u32,
    pixels: u32,
    prefetch: bool,
    stage: u32,
    warps_channel: u32,

    pub fn block_channels(tile: *const PointwiseTile) u32 {
        assert(tile.channels % 4 == 0);
        assert(warps % tile.warps_channel == 0);

        return tile.warps_channel * tile.channels;
    }

    pub fn block_pixels(tile: *const PointwiseTile) u32 {
        assert(tile.pixels > 0);
        assert(warps % tile.warps_channel == 0);

        return @divExact(warps, tile.warps_channel) * lanes * tile.pixels;
    }
};

pub const TensorTile = struct {
    groups: u32,
    prefetch: bool,
    tiles: u32,
    warps_channel: u32,

    pub fn block_channels(tile: TensorTile) u32 {
        assert(tile.tiles > 0);
        assert(warps % tile.warps_channel == 0);

        return tile.warps_channel * tile.tiles * tensor_channels;
    }

    pub fn block_groups(tile: TensorTile) u32 {
        assert(tile.groups > 0);
        assert(warps % tile.warps_channel == 0);

        return @divExact(warps, tile.warps_channel) * tile.groups;
    }
};

pub const tensor_tiles = [_]TensorTile{
    .{ .groups = 2, .prefetch = false, .tiles = 1, .warps_channel = 1 },
    .{ .groups = 1, .prefetch = false, .tiles = 1, .warps_channel = 1 },
    .{ .groups = 1, .prefetch = true, .tiles = 1, .warps_channel = 2 },
    .{ .groups = 1, .prefetch = true, .tiles = 2, .warps_channel = 2 },
    .{ .groups = 1, .prefetch = true, .tiles = 1, .warps_channel = 4 },
    .{ .groups = 1, .prefetch = true, .tiles = 2, .warps_channel = 4 },
};

pub const dense_tiles = [_]DenseTile{
    .{ .channels = 8, .prefetch = false, .rows = 4, .warps_channel = 2 },
    .{ .channels = 4, .prefetch = false, .rows = 4, .warps_channel = 2 },
    .{ .channels = 8, .prefetch = true, .rows = 2, .warps_channel = 2 },
    .{ .channels = 8, .prefetch = true, .rows = 2, .warps_channel = 4 },
    .{ .channels = 4, .prefetch = true, .rows = 1, .warps_channel = 4 },
};

pub const pointwise_tiles = [_]PointwiseTile{
    .{ .channels = 4, .pixels = 4, .prefetch = false, .stage = 8, .warps_channel = 1 },
    .{ .channels = 8, .pixels = 4, .prefetch = false, .stage = 8, .warps_channel = 2 },
    .{ .channels = 8, .pixels = 2, .prefetch = true, .stage = 16, .warps_channel = 4 },
    .{ .channels = 8, .pixels = 1, .prefetch = true, .stage = 16, .warps_channel = 4 },
};

pub const blur_segment: u32 = 16;
pub const codebook_columns: u32 = 32;
pub const codebook_depth: u32 = 128;
pub const codebook_entries_max: u32 = 1 << 24;
pub const dense_stage: u32 = 8;
pub const tensor_channels: u32 = 16;
pub const tensor_stage: u32 = 16;
pub const tensor_pixels: u32 = 8;
pub const inputs_max: u32 = 4;
pub const lanes: u32 = 32;
pub const splits_max: u32 = 16;
pub const tile_columns: u32 = lanes;
pub const warps: u32 = 4;
pub const block_threads: u32 = warps * lanes;

comptime {
    assert(inputs_max >= program.dense_segments_max);
    assert(inputs_max >= program.pointwise_inputs_max);
    assert(block_threads == 128);
    assert(dense_tiles.len <= 8);
    assert(pointwise_tiles.len <= 8);
    assert(splits_max >= 1);
}
