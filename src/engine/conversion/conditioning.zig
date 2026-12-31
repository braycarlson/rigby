const std = @import("std");

const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const Checkpoint = @import("../checkpoint.zig");
const preparation = @import("preparation.zig");
const program = @import("../program.zig");

pub const Context = @import("context.zig");
pub const Fbank = @import("fbank.zig");
pub const MelSpectrogram = @import("mel_spectrogram.zig");
pub const SpeakerEncoder = @import("speaker_encoder.zig");

const Allocator = std.mem.Allocator;
const Parameters = program.Parameters;
const assert = std.debug.assert;

const Conditioning = @This();

activation_size: u32,
context: Context,
fbank: Fbank,
lengths: Lengths,
modulations: [blocks + 1]Parameters,
operations: program.Program,
speaker_encoder: SpeakerEncoder,
spectrogram: MelSpectrogram,
weights: []f32,

pub const Error = Binder.Error || Allocator.Error;

pub const Lengths = struct {
    frames: u32,
    samples: u32,
    spectrogram_frames: u32,
};

pub const Workspace = struct {
    fbank: Fbank.Workspace,
    features: [Fbank.bins * fbank_frames_max]f32,
    fused: [fused_size_max]f32,
    magnitudes: [samples_max]f64,
    positions: [Context.width * Context.frames_max]f32,
    prepared: [samples_max]f32,
    samples: [samples_max]f64,
    spectrogram: MelSpectrogram.Workspace,
    transposed: [Fbank.bins * fbank_frames_max]f32,
};

pub const Result = struct {
    context: [Context.width * Context.frames_max]f32,
    lengths: Lengths,
    modulation: [modulation_size]f32,
    projected: [3 * Context.width * Context.frames_max]f32,
    speaker: [SpeakerEncoder.embedding_size]f32,
    spectrogram: [MelSpectrogram.mels * Context.frames_max]f32,
};

pub const blocks: u32 = 6;
pub const modulation_size: u32 = blocks * block_modulation + output_modulation;
pub const samples_max: u32 = 320_000;
pub const samples_min: u32 = 48_000;
const binder_scratch_count: u32 = 4 * 1024;
const block_modulation: u32 = 6 * Context.width;
const fbank_frames_max: u32 = 1 + @divFloor(samples_max - Fbank.frame_length, Fbank.shift);
const fused_size_max: u32 = 512 * 10 * 250;
const output_modulation: u32 = 2 * Context.width;
const root = "acoustic_converter";

comptime {
    assert(samples_max % preparation.hop == 0);
    assert(1 + @divFloor(samples_max, MelSpectrogram.hop) == Context.frames_max);
}

pub fn init(conditioning: *Conditioning, allocator: Allocator, source: Binder.Source) Error!void {
    assert(source.buffer.len >= Checkpoint.file_buffer_bytes_min);
    assert(source.checkpoint.tensor_count > 0);

    var counting = Binder.counting();

    try conditioning.bind(&counting);

    const weights = try allocator.alloc(f32, counting.offset);
    errdefer allocator.free(weights);

    const scratch = try allocator.alloc(f32, binder_scratch_count);
    defer allocator.free(scratch);

    var binder: Binder = .{
        .buffer = source.buffer,
        .checkpoint = source.checkpoint,
        .offset = 0,
        .scratch = scratch,
        .weights = weights,
    };

    try conditioning.bind(&binder);

    assert(binder.offset == counting.offset);

    conditioning.weights = weights;
    conditioning.activation_size = 0;
    conditioning.operations = .empty;
    conditioning.fbank.init();
    conditioning.spectrogram.init();
}

pub fn deinit(conditioning: *Conditioning, allocator: Allocator) void {
    assert(conditioning.weights.len > 0);
    assert(conditioning.modulations.len == blocks + 1);

    allocator.free(conditioning.weights);
}

fn bind(conditioning: *Conditioning, binder: *Binder) Binder.Error!void {
    assert(binder.offset == 0);
    assert(binder.weights == null or binder.scratch.len >= binder_scratch_count);

    var buffer: [Binder.name_bytes_max]u8 = undefined;

    try conditioning.speaker_encoder.bind(binder);
    try conditioning.context.bind(binder);
    try conditioning.spectrogram.bind(binder);

    for (conditioning.modulations[0..blocks], 0..) |*modulation, index| {
        const format = root ++ ".transformer_blocks.{d}.attn_norm_x.linear";
        const name = Binder.print(&buffer, format, .{index});

        modulation.* = try binder.linear(name, .{
            .activation = .identity,
            .bias = .present,
            .inputs = SpeakerEncoder.embedding_size,
            .outputs = block_modulation,
            .outputs_padded = block_modulation,
        });
    }

    conditioning.modulations[blocks] = try binder.linear(root ++ ".norm_out.linear", .{
        .activation = .identity,
        .bias = .present,
        .inputs = SpeakerEncoder.embedding_size,
        .outputs = output_modulation,
        .outputs_padded = output_modulation,
    });
}

pub fn lengths_of(samples: u32) Lengths {
    assert(samples >= samples_min);
    assert(samples <= samples_max);

    const prepared = preparation.prepared_length(samples);

    return .{
        .frames = Fbank.frames_of(prepared),
        .samples = prepared,
        .spectrogram_frames = MelSpectrogram.frames_of(prepared),
    };
}

pub fn emit(conditioning: *Conditioning, samples: u32) void {
    assert(samples >= samples_min);
    assert(samples <= samples_max);

    const lengths = lengths_of(samples);
    var carver: Carver = .{ .offset = 0 };

    conditioning.lengths = lengths;
    conditioning.speaker_encoder.layout_take(&carver, lengths.frames);
    conditioning.context.layout_take(&carver, lengths.spectrogram_frames);
    conditioning.activation_size = carver.offset;
    conditioning.operations = .empty;
    conditioning.speaker_encoder.emit(&conditioning.operations);
    conditioning.context.emit(&conditioning.operations);

    assert(conditioning.speaker_encoder.layout.output.size() <= fused_size_max);
}

pub fn executable(conditioning: *const Conditioning) program.Executable {
    assert(conditioning.activation_size > 0);
    assert(conditioning.operations.count > 0);

    return .{
        .activation_size = conditioning.activation_size,
        .frames = null,
        .operations = conditioning.operations.slice(),
        .weights = conditioning.weights,
    };
}

pub fn run(
    conditioning: *const Conditioning,
    comptime Executor: type,
    executor: *Executor,
    clip: []const f64,
    workspace: *Workspace,
    result: *Result,
) Executor.Error!void {
    assert(clip.len >= samples_min);
    assert(lengths_of(@intCast(clip.len)).samples == conditioning.lengths.samples);

    const lengths = conditioning.lengths;
    const samples = workspace.samples[0..clip.len];
    const magnitudes = workspace.magnitudes[0..clip.len];
    const prepared = workspace.prepared[0..lengths.samples];

    @memcpy(samples, clip);
    preparation.prepare(&.{ .magnitudes = magnitudes, .samples = samples }, prepared);
    conditioning.inputs_compute(prepared, workspace, result);

    const encoder = &conditioning.speaker_encoder;
    const context = &conditioning.context;
    const stream_size = Context.width * lengths.spectrogram_frames;
    const features = workspace.transposed[0 .. Fbank.bins * lengths.frames];
    const spectrogram = result.spectrogram[0 .. MelSpectrogram.mels * lengths.spectrogram_frames];
    const fused = workspace.fused[0..encoder.layout.output.size()];

    try executor.write(encoder.layout.features, features);
    try executor.write(context.layout.input, spectrogram);
    try executor.write(context.layout.positions, workspace.positions[0..stream_size]);
    try executor.run(conditioning.operations.slice());
    try executor.read(encoder.layout.output, fused);
    try executor.read(context.layout.output, result.context[0..stream_size]);
    try executor.read(context.layout.projected, result.projected[0 .. 3 * stream_size]);

    encoder.embed(&.{ .fused = fused, .weights = conditioning.weights }, &result.speaker);
    conditioning.modulation_compute(&result.speaker, &result.modulation);
    result.lengths = lengths;
}

fn inputs_compute(
    conditioning: *const Conditioning,
    prepared: []const f32,
    workspace: *Workspace,
    result: *Result,
) void {
    assert(prepared.len == conditioning.lengths.samples);
    assert(conditioning.lengths.frames > 0);

    const lengths = conditioning.lengths;
    const features = workspace.features[0 .. Fbank.bins * lengths.frames];
    const transposed = workspace.transposed[0 .. Fbank.bins * lengths.frames];
    const spectrogram = result.spectrogram[0 .. MelSpectrogram.mels * lengths.spectrogram_frames];
    const positions = workspace.positions[0 .. Context.width * lengths.spectrogram_frames];

    conditioning.fbank.compute(prepared, &workspace.fbank, features);

    for (0..lengths.frames) |frame| {
        for (0..Fbank.bins) |bin| {
            transposed[bin * lengths.frames + frame] = features[frame * Fbank.bins + bin];
        }
    }

    conditioning.spectrogram.compute(prepared, &workspace.spectrogram, spectrogram);
    Context.positions_fill(lengths.spectrogram_frames, positions);
}

fn modulation_compute(
    conditioning: *const Conditioning,
    speaker: *const [SpeakerEncoder.embedding_size]f32,
    modulation: *[modulation_size]f32,
) void {
    assert(modulation.len == modulation_size);
    assert(conditioning.weights.len > 0);

    var activated: [SpeakerEncoder.embedding_size]f32 = undefined;
    var offset: u32 = 0;

    for (&activated, speaker) |*value, source| {
        const input: f32 = source;
        const denominator: f32 = 1 + @exp(-input);

        value.* = input / denominator;
    }

    for (conditioning.modulations) |parameters| {
        const matrix = conditioning.weights[parameters.weights..][0..parameters.weights_count];
        const biases = conditioning.weights[parameters.bias..][0..parameters.bias_count];
        const outputs = modulation[offset..][0..parameters.bias_count];

        for (outputs, biases, 0..) |*value, bias, row| {
            const weights = matrix[row * activated.len ..][0..activated.len];
            var sum: f64 = bias;

            for (weights, activated) |weight, input| sum += @as(f64, weight) * input;

            value.* = @floatCast(sum);
        }

        offset += parameters.bias_count;
    }

    assert(offset == modulation_size);
}

const Host = @import("../host.zig");
const testing = std.testing;

test "no clip needs more executor memory than the longest one" {
    const conditioning = try testing.allocator.create(Conditioning);
    defer testing.allocator.destroy(conditioning);

    const parts: u32 = 4;
    var counting = Binder.counting();
    var weights = [_]f32{0};

    try conditioning.bind(&counting);

    conditioning.weights = &weights;
    conditioning.emit(samples_max);

    const longest = Host.memory_bytes(&conditioning.executable(), parts);

    for (0..64) |step| {
        const range = samples_max - samples_min;
        const samples: u32 = @intCast(samples_min + @divFloor(step * range, 63));

        conditioning.emit(samples);

        const bytes = Host.memory_bytes(&conditioning.executable(), parts);

        try testing.expect(bytes <= longest);
    }
}
