const std = @import("std");

const AdapterType = @import("conversion/adapter.zig").AdapterType;
const Binder = @import("conversion/binder.zig");
const Carver = @import("conversion/carver.zig");
const Checkpoint = @import("checkpoint.zig");
const program = @import("program.zig");

const Allocator = std.mem.Allocator;
const Region = program.Region;
const assert = std.debug.assert;

pub const Conditioning = @import("conversion/conditioning.zig");
pub const Converter = @import("conversion/converter.zig");
pub const Decoder = @import("conversion/decoder.zig");
pub const Encoder = @import("conversion/encoder.zig");
pub const LogMel = @import("conversion/log_mel.zig");
pub const Quantizer = @import("conversion/quantizer.zig");
pub const Tokenizer = @import("conversion/tokenizer.zig");
pub const preparation = @import("conversion/preparation.zig");

pub const Adapter = AdapterType(.{
    .blocks = 12,
    .frames = Encoder.frames,
    .inputs = Tokenizer.width,
    .outputs = Encoder.channels,
    .ratio = 2,
    .root = "semantic_adapter",
    .stage_blocks = 2,
    .stages = 2,
    .width = 384,
});

pub const Prenet = AdapterType(.{
    .blocks = 12,
    .frames = Encoder.frames,
    .inputs = Adapter.outputs + Encoder.channels,
    .outputs = Encoder.channels,
    .ratio = 1,
    .root = "prenet",
    .stage_blocks = 2,
    .stages = 2,
    .width = 768,
});

const Conversion = @This();

activation_size: u32,
adapter: Adapter,
context_frames: u32,
converter: Converter,
decoder: Decoder,
encoder: Encoder,
operations: program.Program,
prenet: Prenet,
quantizer: Quantizer,
regions: Regions,
spans: Spans,
tokenizer: Tokenizer,
weights: []f32,
weights_count: u32,

pub const Error = Binder.Error || Allocator.Error;

pub const Regions = struct {
    log_mel: Region,
    scratch: Region,
    window: Region,
};

pub const Span = struct {
    count: u32,
    first: u32,
};

pub const Spans = struct {
    adapter: Span,
    converter: Span,
    decoder: Span,
    dequantizer: Span,
    encoder: Span,
    prenet: Span,
    quantizer: Span,
    tokenizer: Span,
};

pub const Source = Binder.Source;

const binder_scratch_count: u32 = 1500 * Tokenizer.width;
const scratch_size: u32 = @max(
    Tokenizer.unfolded_size,
    Adapter.unfolded_size,
    Encoder.unfolded_size,
    Prenet.unfolded_size,
    Converter.unfolded_size,
    Decoder.unfolded_size,
);

comptime {
    assert(Converter.modulation_size == Conditioning.modulation_size);
    assert(Converter.frames == Encoder.frames);
}

pub fn init(conversion: *Conversion, allocator: Allocator, source: Source) Error!void {
    assert(source.buffer.len >= Checkpoint.file_buffer_bytes_min);
    assert(source.checkpoint.tensor_count > 0);

    var counting = Binder.counting();

    try conversion.bind(&counting);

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

    try conversion.bind(&binder);

    assert(binder.offset == counting.offset);

    conversion.weights = weights;
    conversion.weights_count = @intCast(weights.len);
    conversion.layout_take();
    conversion.emit(Conditioning.Context.frames_max);
}

pub fn deinit(conversion: *Conversion, allocator: Allocator) void {
    assert(conversion.weights_count > 0);
    assert(conversion.operations.count > 0);

    allocator.free(conversion.weights);
}

pub fn weights_release(conversion: *Conversion, allocator: Allocator) void {
    assert(conversion.weights.len == conversion.weights_count);
    assert(conversion.weights_count > 0);

    allocator.free(conversion.weights);
    conversion.weights = &.{};

    assert(conversion.weights.len == 0);
}

pub fn executable(conversion: *const Conversion) program.Executable {
    assert(conversion.activation_size > 0);
    assert(conversion.operations.count > 0);
    assert(conversion.weights.len == conversion.weights_count);

    return .{
        .activation_size = conversion.activation_size,
        .frames = null,
        .operations = conversion.operations.slice(),
        .weights = conversion.weights,
    };
}

fn bind(conversion: *Conversion, binder: *Binder) Binder.Error!void {
    assert(binder.offset == 0);
    assert(binder.weights == null or binder.scratch.len >= binder_scratch_count);

    try conversion.tokenizer.bind(binder);
    try conversion.adapter.bind(binder);
    try conversion.encoder.bind(binder);
    try conversion.quantizer.bind(binder);
    try conversion.prenet.bind(binder);
    try conversion.converter.bind(binder);
    try conversion.decoder.bind(binder);

    conversion.converter.modulation_reserve(binder);
}

fn layout_take(conversion: *Conversion) void {
    assert(conversion.weights.len > 0);
    assert(scratch_size > 0);

    var carver: Carver = .{ .offset = 0 };

    conversion.regions = .{
        .log_mel = carver.take(.{ .channels = LogMel.mels, .width = LogMel.frames }),
        .scratch = carver.take(.{ .channels = 1, .width = scratch_size }),
        .window = carver.take(.{ .channels = 1, .width = Encoder.samples }),
    };

    conversion.tokenizer.layout_take(&carver, conversion.regions.log_mel);
    conversion.adapter.layout_take(&carver, &.{conversion.tokenizer.layout.semantic});
    conversion.encoder.layout_take(&carver, conversion.regions.window);
    conversion.quantizer.layout_take(&carver, conversion.encoder.layout.output);

    const joined = [2]Region{
        conversion.adapter.layout.output,
        conversion.quantizer.layout.output,
    };

    conversion.prenet.layout_take(&carver, &joined);
    conversion.converter.layout_take(&carver, conversion.prenet.layout.output);
    conversion.decoder.layout_take(&carver, conversion.converter.layout.output);
    conversion.activation_size = carver.offset;

    assert(conversion.activation_size > scratch_size);
}

pub fn emit(conversion: *Conversion, context_frames: u32) void {
    assert(conversion.activation_size > 0);
    assert(conversion.regions.scratch.size() == scratch_size);
    assert(context_frames <= Conditioning.Context.frames_max);

    const operations = &conversion.operations;
    const scratch = conversion.regions.scratch;
    const spans = &conversion.spans;

    operations.* = .empty;
    spans.tokenizer.first = operations.count;
    conversion.tokenizer.emit(operations, scratch);
    spans.tokenizer.count = operations.count - spans.tokenizer.first;
    spans.adapter.first = operations.count;
    conversion.adapter.emit(operations, scratch);
    spans.adapter.count = operations.count - spans.adapter.first;
    spans.encoder.first = operations.count;
    conversion.encoder.emit(operations, scratch);
    spans.encoder.count = operations.count - spans.encoder.first;
    spans.quantizer.first = operations.count;
    conversion.quantizer.search_emit(operations);
    spans.quantizer.count = operations.count - spans.quantizer.first;
    spans.dequantizer.first = operations.count;
    conversion.quantizer.dequantize_emit(operations);
    spans.dequantizer.count = operations.count - spans.dequantizer.first;
    spans.prenet.first = operations.count;
    conversion.prenet.emit(operations, scratch);
    spans.prenet.count = operations.count - spans.prenet.first;
    spans.converter.first = operations.count;
    conversion.converter.emit(operations, scratch, context_frames);
    spans.converter.count = operations.count - spans.converter.first;
    spans.decoder.first = operations.count;
    conversion.decoder.emit(operations, scratch);
    spans.decoder.count = operations.count - spans.decoder.first;
    conversion.context_frames = context_frames;

    assert(operations.count > 0);
}

pub fn clip_load(
    conversion: *const Conversion,
    comptime Executor: type,
    executor: *Executor,
    result: *const Conditioning.Result,
) Executor.Error!void {
    assert(result.lengths.spectrogram_frames == conversion.context_frames);
    assert(conversion.converter.modulation + Converter.modulation_size <= conversion.weights_count);

    const layout = &conversion.converter.layout.context;
    const count = conversion.context_frames;
    const stream = Conditioning.Context.width * count;
    var values: [Converter.modulation_size]f32 = undefined;

    Converter.modulation_values(&result.modulation, &values);

    const initial = Converter.narrowed(layout.initial, count);
    const projected = Converter.narrowed(layout.projected_initial, count);

    try executor.weights_write(conversion.converter.modulation, &values);
    try executor.write(initial, result.context[0..stream]);
    try executor.write(projected, result.projected[0 .. 3 * stream]);
}
