const std = @import("std");

const engine = @import("../engine.zig");

const bands = @import("deepfilter/bands.zig");
const Network = @import("deepfilter/network.zig");
const Transform = @import("deepfilter/transform.zig");
const denoise = @import("denoise.zig");

const Allocator = std.mem.Allocator;
const Complex = denoise.fft.Complex;
const assert = std.debug.assert;

const DeepFilter = @This();

activations: []f32,
host: engine.Host,
network: Network,
normalization: bands.Normalization,
primed: u32,
spectra: [spectra_count][Transform.bins]Complex,
spectrum: [Transform.bins]Complex,
step: u32,
transform: Transform,

pub const Error = Network.Error;
pub const Options = Network.Options;

pub const frame_size: u32 = Transform.hop_size;
const delay: u32 = Transform.fft_size - Transform.hop_size + lookahead * frame_size;
const lookahead: u32 = 2;
const spectra_count: u32 = Network.filter_order;
const reference_enhanced = @embedFile("deepfilter/fixtures/enhanced.f16");
const reference_features = @embedFile("deepfilter/fixtures/features.f16");
const reference_limited = @embedFile("deepfilter/fixtures/enhanced_limited.f16");
const clip_frames: u32 = @divExact(Speech.sample_count, frame_size);
const stream_frames: u32 = clip_frames + lookahead;
const feature_count: u32 = bands.count + 2 * bands.filter_bins;

comptime {
    assert(frame_size == 480);
    assert(spectra_count == 2 * lookahead + 1);
    assert(bands.filter_bins == Network.filter_bins);
    assert(bands.count == Network.erb_bands);
}

pub fn init(filter: *DeepFilter, allocator: Allocator, options: Options) Error!void {
    assert(options.directory.len > 0);
    assert(spectra_count > lookahead);

    try filter.network.init(allocator, options);
    errdefer filter.network.deinit(allocator);

    filter.activations = try allocator.alloc(f32, filter.network.activation_size);
    errdefer allocator.free(filter.activations);

    const arena: engine.Host.Arena = .{
        .activations = filter.activations,
        .weights = filter.network.weights,
    };

    filter.host = .bare(&arena);
    filter.transform.init();
    filter.reset();

    assert(filter.primed == 0);
}

pub fn deinit(filter: *DeepFilter, allocator: Allocator) void {
    assert(filter.activations.len == filter.network.activation_size);
    assert(filter.step < spectra_count);

    allocator.free(filter.activations);
    filter.network.deinit(allocator);
}

pub fn reset(filter: *DeepFilter) void {
    assert(filter.activations.len == filter.network.activation_size);
    assert(filter.spectra.len == spectra_count);

    @memset(filter.activations, 0);

    for (&filter.spectra) |*spectrum| {
        @memset(spectrum, .{ .imaginary = 0, .real = 0 });
    }

    filter.normalization.reset();
    filter.transform.reset();
    filter.primed = 0;
    filter.step = 0;
}

pub fn process(
    filter: *DeepFilter,
    frame_in: *const [frame_size]f32,
    frame_out: *[frame_size]f32,
    dry: f32,
) f32 {
    assert(@intFromPtr(frame_in) != @intFromPtr(frame_out));
    assert(filter.step < spectra_count);
    assert(dry >= 0);
    assert(dry <= 1);

    const regions = &filter.network.regions;
    const step = filter.step;
    const current = &filter.spectra[step];
    const erb = filter.host.data(regions.input_erb)[0..bands.count];
    const spectrum = filter.host.data(regions.input_spectrum)[0 .. 2 * bands.filter_bins];

    filter.transform.analyze(frame_in, current);
    bands.erb_features(&filter.normalization, current, erb);
    bands.spectrum_features(&filter.normalization, current, spectrum);
    filter.step = (step + 1) % spectra_count;

    if (filter.primed < lookahead) {
        filter.primed += 1;
        @memset(frame_out, 0);

        return 0;
    }

    for (&filter.network.programs) |*operations| {
        for (operations.slice()) |*operation| filter.host.execute(operation);
    }

    filter.enhance(step, dry);
    filter.transform.synthesize(&filter.spectrum, frame_out);

    const snr = filter.host.data(regions.snr)[0];

    assert(snr >= 0);
    assert(snr <= 1);

    return snr;
}

fn enhance(filter: *DeepFilter, step: u32, dry: f32) void {
    assert(step < spectra_count);
    assert(filter.primed == lookahead);
    assert(dry >= 0);

    const regions = &filter.network.regions;
    const gains = filter.host.data(regions.gains)[0..bands.count];
    const coefficients = filter.host.data(regions.coefficients);
    const target = (step + spectra_count - lookahead) % spectra_count;

    @memcpy(&filter.spectrum, &filter.spectra[target]);
    bands.gains_apply(gains, &filter.spectrum);

    for (filter.spectrum[0..bands.filter_bins], 0..) |*bin, frequency| {
        const taps = coefficients[frequency * 2 * spectra_count ..][0 .. 2 * spectra_count];
        var real: f32 = 0;
        var imaginary: f32 = 0;

        for (0..spectra_count) |order| {
            const sample = filter.spectra[(step + 1 + order) % spectra_count][frequency];
            const tap_real = taps[2 * order];
            const tap_imaginary = taps[2 * order + 1];

            real += sample.real * tap_real - sample.imaginary * tap_imaginary;
            imaginary += sample.real * tap_imaginary + sample.imaginary * tap_real;
        }

        bin.* = .{ .imaginary = imaginary, .real = real };
    }

    if (dry > 0) denoise.fft.blend(&filter.spectrum, &filter.spectra[target], dry);
}

const testing = std.testing;
const Region = engine.program.Region;
const Speech = @import("../testing/speech.zig");

const model_directory = "models/deepfilternet3";
const reference_network = @embedFile("deepfilter/fixtures/network.f16");
const mix_shares = [_]f32{ 0, 1, 0.3 };
const stream_samples: u32 = stream_frames * frame_size;
const step_count: u32 = 1 + bands.count + Network.coefficient_count;
const attenuation_limit_db: f32 = 12;
const half_epsilon: f32 = 1.0 / 2048.0;
const tolerance_audio: f32 = 1e-5;
const tolerance_mix: f32 = 1e-6;
const tolerance_network: f32 = 5e-5;
const tolerance_passthrough: f32 = 2e-6;
const tolerance_snr: f32 = 2e-4;

comptime {
    assert(reference_enhanced.len == Speech.sample_count * 2);
    assert(reference_limited.len == Speech.sample_count * 2);
    assert(reference_features.len == stream_frames * feature_count * 2);
    assert(delay % frame_size == 0);
}

const Comparison = struct {
    actual: f32,
    expected: f32,
    tolerance: f32,
};

const Runs = struct {
    input: [stream_samples]f32,
    outputs: [mix_shares.len][stream_samples]f32,
};

fn half_at(bytes: []const u8, index: usize) f32 {
    assert(index * 2 + 2 <= bytes.len);
    assert(bytes.len % 2 == 0);

    const bits = std.mem.readInt(u16, bytes[index * 2 ..][0..2], .little);
    const value: f16 = @bitCast(bits);

    assert(std.math.isFinite(value));

    return value;
}

fn excess_of(comparison: Comparison) f32 {
    assert(!std.math.isNan(comparison.actual));
    assert(comparison.tolerance > 0);

    const bound = half_epsilon * @abs(comparison.expected) + comparison.tolerance;
    const result = @abs(comparison.actual - comparison.expected) - bound;

    assert(!std.math.isNan(result));

    return result;
}

fn clip_frame(speech: *Speech, frame: *[frame_size]f32) void {
    assert(frame.len == frame_size);
    assert(speech.sample_index <= Speech.sample_count);

    for (frame) |*sample| {
        if (speech.sample_index == Speech.sample_count) {
            sample.* = 0;
        } else {
            const value: f32 = @floatFromInt(speech.next());

            sample.* = value / 32768;
        }
    }
}

fn filter_create() !*DeepFilter {
    const filter = try testing.allocator.create(DeepFilter);
    errdefer testing.allocator.destroy(filter);

    try filter.init(testing.allocator, .{ .directory = model_directory, .io = testing.io });

    return filter;
}

fn filter_destroy(filter: *DeepFilter) void {
    assert(filter.activations.len > 0);
    assert(filter.network.weights.len > 0);

    filter.deinit(testing.allocator);
    testing.allocator.destroy(filter);
}

fn stream_excess(filter: *DeepFilter, reference: []const u8, dry: f32) !f32 {
    assert(reference.len == Speech.sample_count * 2);
    assert(dry >= 0);

    const shift = @divExact(delay, frame_size);
    var speech: Speech = undefined;
    var frame_in: [frame_size]f32 = undefined;
    var frame_out: [frame_size]f32 = undefined;
    var excess_max: f32 = -1;

    speech.init();

    for (0..stream_frames) |frame_index| {
        clip_frame(&speech, &frame_in);

        const snr = filter.process(&frame_in, &frame_out, dry);

        try testing.expect(snr >= 0);
        try testing.expect(snr <= 1);

        if (frame_index < lookahead) {
            for (frame_out) |sample| try testing.expectEqual(@as(f32, 0), sample);
        }

        if (frame_index < shift) continue;

        const first = (frame_index - shift) * frame_size;

        for (frame_out, 0..) |sample, offset| {
            const expected = half_at(reference, first + offset);

            const comparison: Comparison = .{
                .actual = sample,
                .expected = expected,
                .tolerance = tolerance_audio,
            };

            excess_max = @max(excess_max, excess_of(comparison));
        }
    }

    return excess_max;
}

test "the streaming filter matches upstream's enhancement of the synthetic signal" {
    const filter = try filter_create();
    defer filter_destroy(filter);

    try testing.expect(try stream_excess(filter, reference_enhanced, 0) <= 0);
}

test "the dry share matches upstream's attenuation limit" {
    const filter = try filter_create();
    defer filter_destroy(filter);

    const dry = std.math.pow(f32, 10, @as(f32, -attenuation_limit_db) / 20);

    try testing.expect(try stream_excess(filter, reference_limited, dry) <= 0);
}

test "the dry share mixes linearly, and a full share returns the input after the delay" {
    const filter = try filter_create();
    defer filter_destroy(filter);

    const runs = try testing.allocator.create(Runs);
    defer testing.allocator.destroy(runs);

    var speech: Speech = undefined;

    speech.init();

    for (0..stream_frames) |frame_index| {
        clip_frame(&speech, runs.input[frame_index * frame_size ..][0..frame_size]);
    }

    for (mix_shares, &runs.outputs) |share, *output| {
        filter.reset();

        for (0..stream_frames) |frame_index| {
            const offset = frame_index * frame_size;
            const frame_in = runs.input[offset..][0..frame_size];
            const frame_out = output[offset..][0..frame_size];

            _ = filter.process(frame_in, frame_out, share);
        }
    }

    var difference_max: f32 = 0;
    var linearity_max: f32 = 0;
    var passthrough_max: f32 = 0;

    for (0..stream_samples) |index| {
        const removed = runs.outputs[0][index];
        const kept = runs.outputs[1][index];
        const mixed = runs.outputs[2][index];
        const expected = mix_shares[2] * kept + (1 - mix_shares[2]) * removed;
        const delayed = if (index < delay) 0 else runs.input[index - delay];

        difference_max = @max(difference_max, @abs(kept - removed));
        linearity_max = @max(linearity_max, @abs(mixed - expected));
        passthrough_max = @max(passthrough_max, @abs(kept - delayed));
    }

    try testing.expect(difference_max >= 0.01);
    try testing.expect(linearity_max <= tolerance_mix);
    try testing.expect(passthrough_max <= tolerance_passthrough);
}

test "the networks match ONNX Runtime on the recorded features" {
    const filter = try filter_create();
    defer filter_destroy(filter);

    const regions = &filter.network.regions;
    var excess_max: f32 = -1;

    for (0..stream_frames) |frame_index| {
        const features = frame_index * feature_count;
        const erb = filter.host.data(regions.input_erb);
        const spectrum = filter.host.data(regions.input_spectrum);

        for (erb, 0..) |*value, index| value.* = half_at(reference_features, features + index);

        for (spectrum, bands.count..) |*value, index| {
            value.* = half_at(reference_features, features + index);
        }

        for (&filter.network.programs) |*operations| {
            for (operations.slice()) |*operation| filter.host.execute(operation);
        }

        const step = frame_index * step_count;
        const snr = filter.host.data(regions.snr)[0] * 50 - 15;

        const comparison: Comparison = .{
            .actual = snr,
            .expected = half_at(reference_network, step),
            .tolerance = tolerance_snr,
        };

        excess_max = @max(excess_max, excess_of(comparison));

        const outputs = [_]Region{ regions.gains, regions.coefficients };
        const excess = region_excess(filter, &outputs, step + 1);

        excess_max = @max(excess_max, excess);
    }

    const planes = [_]Region{
        regions.erb_pathway[0],
        regions.erb_pathway[1],
        regions.erb_pathway[2],
        regions.erb_pathway[3],
        regions.embedding,
        regions.spectrum_pathway,
    };

    const last = stream_frames * step_count;

    excess_max = @max(excess_max, region_excess(filter, &planes, last));

    try testing.expect(excess_max <= 0);
}

fn region_excess(filter: *const DeepFilter, regions: []const Region, first: usize) f32 {
    assert(regions.len > 0);
    assert(first < reference_network.len);

    var excess_max: f32 = -1;
    var index = first;

    for (regions) |region| {
        for (filter.host.data(region)) |value| {
            const expected = half_at(reference_network, index);

            const comparison: Comparison = .{
                .actual = value,
                .expected = expected,
                .tolerance = tolerance_network,
            };

            excess_max = @max(excess_max, excess_of(comparison));
            index += 1;
        }
    }

    return excess_max;
}

test "a reset replays the clip exactly while a second filter runs beside it" {
    const first = try filter_create();
    defer filter_destroy(first);

    const second = try filter_create();
    defer filter_destroy(second);

    const outputs = try testing.allocator.alloc(f32, stream_frames * frame_size);
    defer testing.allocator.free(outputs);

    var prng = std.Random.DefaultPrng.init(0x64666e33);
    const random = prng.random();
    var frame_in: [frame_size]f32 = undefined;
    var frame_noise: [frame_size]f32 = undefined;
    var frame_out: [frame_size]f32 = undefined;
    var frame_discarded: [frame_size]f32 = undefined;

    for (0..2) |round| {
        var speech: Speech = undefined;

        speech.init();
        first.reset();

        for (0..stream_frames) |frame_index| {
            const slot = outputs[frame_index * frame_size ..][0..frame_size];

            clip_frame(&speech, &frame_in);

            for (&frame_noise) |*sample| sample.* = random.float(f32) - 0.5;

            _ = first.process(&frame_in, &frame_out, 0);
            _ = second.process(&frame_noise, &frame_discarded, 0);

            if (round == 0) @memcpy(slot, &frame_out);
            if (round == 1) try testing.expectEqualSlices(f32, slot, &frame_out);
        }
    }
}

test "random frames keep the output finite and the estimate within range" {
    const filter = try filter_create();
    defer filter_destroy(filter);

    var prng = std.Random.DefaultPrng.init(0x72616e64);
    const random = prng.random();
    var frame_in: [frame_size]f32 = undefined;
    var frame_out: [frame_size]f32 = undefined;

    for (0..400) |round| {
        const level: f32 = std.math.pow(f32, 10, -6 * random.float(f32));
        const silent = round % 50 < 10;

        for (&frame_in) |*sample| {
            sample.* = if (silent) 0 else level * (random.float(f32) * 2 - 1);
        }

        const snr = filter.process(&frame_in, &frame_out, 0);

        try testing.expect(snr >= 0);
        try testing.expect(snr <= 1);

        for (frame_out) |sample| {
            try testing.expect(std.math.isFinite(sample));
            try testing.expect(@abs(sample) <= 4);
        }
    }
}

test "a model directory with a different file is refused" {
    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    try temporary.dir.writeFile(testing.io, .{ .data = "\x08\x06", .sub_path = "enc.onnx" });

    var path_buffer: [4096]u8 = undefined;
    const path_length = try temporary.dir.realPath(testing.io, &path_buffer);
    const options: Options = .{ .directory = path_buffer[0..path_length], .io = testing.io };
    const filter = try testing.allocator.create(DeepFilter);
    defer testing.allocator.destroy(filter);

    try testing.expectError(error.ModelUnknown, filter.init(testing.allocator, options));
}
