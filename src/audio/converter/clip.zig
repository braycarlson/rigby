const std = @import("std");

const engine = @import("../../engine.zig");

const assert = std.debug.assert;
const Conditioning = engine.Conversion.Conditioning;

const Clip = @This();

count: u32,
resampler: Resampler,
samples: [samples_max]f64,

pub const Error = error{
    ClipMalformed,
    ClipShort,
    ClipUnsupported,
    ReadFailed,
};

const Encoding = enum {
    float32,
    float64,
    pcm16,
    pcm24,
    pcm32,
    pcm8,

    fn floating(encoding: Encoding) bool {
        assert(@backingInt(encoding) <= @backingInt(Encoding.pcm8));

        return switch (encoding) {
            .float32, .float64 => true,
            .pcm16, .pcm24, .pcm32, .pcm8 => false,
        };
    }

    fn bytes(encoding: Encoding) u32 {
        const result: u32 = switch (encoding) {
            .float32, .pcm32 => 4,
            .float64 => 8,
            .pcm16 => 2,
            .pcm24 => 3,
            .pcm8 => 1,
        };

        assert(result >= 1);
        assert(result <= 8);

        return result;
    }
};

const Format = struct {
    block_bytes: u32,
    channels: u32,
    encoding: Encoding,
    rate: u32,
};

const Header = struct {
    data_bytes: ?u64,
    format: Format,
};

const Ratio = struct {
    decimation: u32,
    interpolation: u32,
};

const Tag = enum(u16) {
    extensible = 0xfffe,
    float = 3,
    pcm = 1,
    _,
};

const Resampler = struct {
    filter: [taps_max]f64,
    history: [history_capacity]f64,
    produced: u32,
    ratio: Ratio,
    reach: u32,
    received: u64,

    fn start(resampler: *Resampler, ratio: Ratio) void {
        assert(ratio.decimation >= 1);
        assert(@max(ratio.decimation, ratio.interpolation) <= factor_max);

        resampler.produced = 0;
        resampler.ratio = ratio;
        resampler.reach = reach_factor * @max(ratio.decimation, ratio.interpolation);
        resampler.received = 0;
        resampler.filter_design();

        assert(2 * resampler.reach + 1 <= taps_max);
        assert(resampler.span() <= history_capacity);
    }

    fn span(resampler: *const Resampler) u32 {
        assert(resampler.reach > 0);
        assert(resampler.ratio.interpolation >= 1);

        return @divFloor(2 * resampler.reach, resampler.ratio.interpolation) + 2;
    }

    fn inputs_needed(resampler: *const Resampler, outputs: u32) u64 {
        assert(outputs > 0);
        assert(resampler.ratio.interpolation >= 1);

        const position = @as(u64, outputs) * resampler.ratio.decimation + resampler.reach;
        const result = @divFloor(position, resampler.ratio.interpolation) + 2;

        assert(result * resampler.ratio.interpolation > position);

        return result;
    }

    fn filter_design(resampler: *Resampler) void {
        assert(resampler.reach > 0);
        assert(2 * resampler.reach + 1 <= taps_max);

        const widest = @max(resampler.ratio.decimation, resampler.ratio.interpolation);
        const count = 2 * resampler.reach + 1;
        const taps = resampler.filter[0..count];

        if (widest == 1) {
            @memset(taps, 0);
            taps[resampler.reach] = 1;

            return;
        }

        const reach: f64 = @floatFromInt(resampler.reach);
        const cutoff: f64 = 1.0 / @as(f64, @floatFromInt(widest));
        var sum: f64 = 0;

        for (taps, 0..) |*tap, index| {
            const offset: f64 = @as(f64, @floatFromInt(index)) - reach;

            tap.* = cutoff * sinc(cutoff * offset) * kaiser(offset / reach);
            sum += tap.*;
        }

        const interpolation: f64 = @floatFromInt(resampler.ratio.interpolation);
        const scale = interpolation / sum;

        for (taps) |*tap| tap.* *= scale;

        assert(sum > 0);
    }

    fn push(resampler: *Resampler, sample: f64, output: []f64) void {
        assert(resampler.produced < output.len);
        assert(std.math.isFinite(sample));

        const slot = resampler.received % history_capacity;

        resampler.history[@intCast(slot)] = sample;
        resampler.received += 1;

        for (0..resampler.ratio.interpolation + 1) |_| {
            if (resampler.produced == output.len) return;
            if (!resampler.ready()) return;

            output[resampler.produced] = resampler.output_next();
            resampler.produced += 1;
        }

        assert(!resampler.ready() or resampler.produced == output.len);
    }

    fn ready(resampler: *const Resampler) bool {
        assert(resampler.ratio.interpolation >= 1);
        assert(resampler.reach > 0);

        const position = @as(u64, resampler.produced) * resampler.ratio.decimation;

        return position + resampler.reach < resampler.received * resampler.ratio.interpolation;
    }

    fn finish(resampler: *Resampler, output: []f64) void {
        assert(resampler.produced <= output.len);
        assert(resampler.ratio.decimation >= 1);

        const decimation = resampler.ratio.decimation;
        const scaled_length = resampler.received * resampler.ratio.interpolation;
        const total = @divFloor(scaled_length + decimation - 1, decimation);
        const end: u32 = @intCast(@min(total, output.len));

        while (resampler.produced < end) : (resampler.produced += 1) {
            output[resampler.produced] = resampler.output_next();
        }

        assert(resampler.produced >= end);
    }

    fn output_next(resampler: *const Resampler) f64 {
        assert(resampler.received > 0);
        assert(resampler.span() <= history_capacity);

        const interpolation: i64 = resampler.ratio.interpolation;
        const reach: i64 = resampler.reach;
        const position = @as(i64, resampler.produced) * resampler.ratio.decimation;
        const newest: i64 = @intCast(resampler.received - 1);
        const first = @max(0, @divFloor(position - reach + interpolation - 1, interpolation));
        const last = @min(newest, @divFloor(position + reach, interpolation));
        var sum: f64 = 0;
        var input = first;

        while (input <= last) : (input += 1) {
            const tap: u32 = @intCast(position - input * interpolation + reach);
            const value = resampler.history[@intCast(@mod(input, history_capacity))];

            sum += value * resampler.filter[tap];
        }

        assert(last - first < history_capacity);
        assert(!std.math.isNan(sum));

        return sum;
    }
};

pub const rate: u32 = 16_000;
pub const reader_buffer_bytes_min: u32 = channels_max * 8;
pub const samples_max: u32 = Conditioning.samples_max;
pub const samples_min: u32 = Conditioning.samples_min;
const channels_max: u32 = 64;
const chunks_max: u32 = 64;
const data_bytes_open: u32 = 0xffff_ffff;
const factor_max: u32 = 1000;
const format_bytes_max: u32 = 40;
const format_bytes_min: u32 = 16;
const history_capacity: u32 = 512;
const kaiser_beta: f64 = 5.0;
const rate_max: u32 = 384_000;
const rate_min: u32 = 8_000;
const reach_factor: u32 = 10;
const taps_max: u32 = 2 * reach_factor * factor_max + 1;

const subformat_suffix = [14]u8{
    0x00,
    0x00,
    0x00,
    0x00,
    0x10,
    0x00,
    0x80,
    0x00,
    0x00,
    0xaa,
    0x00,
    0x38,
    0x9b,
    0x71,
};

comptime {
    assert(2 * reach_factor * @divExact(rate_max, rate) + 2 <= history_capacity);
    assert(samples_min < samples_max);
    assert(rate_min < rate);
    assert(rate < rate_max);
}

pub fn decode(clip: *Clip, reader: *std.Io.Reader) Error!void {
    assert(reader.seek <= reader.end);
    assert(clip.samples.len == samples_max);

    try clip.samples_read(reader);

    if (clip.count < samples_min) return error.ClipShort;

    assert(clip.count <= samples_max);
}

pub fn slice(clip: *const Clip) []const f64 {
    assert(clip.count >= samples_min);
    assert(clip.count <= samples_max);

    return clip.samples[0..clip.count];
}

fn samples_read(clip: *Clip, reader: *std.Io.Reader) Error!void {
    assert(reader.seek <= reader.end);
    assert(clip.samples.len == samples_max);

    const header = try header_read(reader);
    const ratio = try ratio_of(header.format.rate);

    clip.resampler.start(ratio);
    try clip.frames_read(reader, &header);
    clip.resampler.finish(&clip.samples);
    clip.count = clip.resampler.produced;

    assert(clip.count <= samples_max);
}

fn frames_read(clip: *Clip, reader: *std.Io.Reader, header: *const Header) Error!void {
    assert(header.format.block_bytes >= header.format.encoding.bytes());
    assert(clip.resampler.received == 0);

    const format = header.format;
    const needed = clip.resampler.inputs_needed(samples_max);
    const declared = if (header.data_bytes) |size| @divFloor(size, format.block_bytes) else needed;
    const frames = @min(declared, needed);
    var frame: u64 = 0;

    while (frame < frames) : (frame += 1) {
        const bytes = reader.take(format.block_bytes) catch |err| switch (err) {
            error.EndOfStream => break,
            error.ReadFailed => return error.ReadFailed,
        };

        const sample = sample_of(format.encoding, bytes[0..format.encoding.bytes()]);

        if (!std.math.isFinite(sample)) return error.ClipMalformed;

        clip.resampler.push(sample, &clip.samples);

        if (clip.resampler.produced == samples_max) break;
    }

    assert(clip.resampler.received <= frames);
}

fn header_read(reader: *std.Io.Reader) Error!Header {
    assert(reader.seek <= reader.end);
    assert(chunks_max > 0);

    const riff = try array_take(reader, 12);

    if (!std.mem.eql(u8, riff[0..4], "RIFF")) return error.ClipMalformed;
    if (!std.mem.eql(u8, riff[8..12], "WAVE")) return error.ClipMalformed;

    var format: ?Format = null;

    for (0..chunks_max) |_| {
        const chunk = try array_take(reader, 8);
        const size = std.mem.readInt(u32, chunk[4..8], .little);

        if (std.mem.eql(u8, chunk[0..4], "data")) {
            const found = format orelse return error.ClipMalformed;
            const data_bytes: ?u64 = if (size == data_bytes_open) null else size;

            return .{ .data_bytes = data_bytes, .format = found };
        }

        if (std.mem.eql(u8, chunk[0..4], "fmt ")) {
            format = try format_read(reader, size);
        } else {
            try skip(reader, @as(u64, size) + size % 2);
        }
    }

    return error.ClipMalformed;
}

fn format_read(reader: *std.Io.Reader, size: u32) Error!Format {
    assert(format_bytes_min <= format_bytes_max);
    assert(reader.seek <= reader.end);

    if (size < format_bytes_min) return error.ClipMalformed;

    var bytes: [format_bytes_max]u8 = @splat(0);
    const kept = @min(size, format_bytes_max);

    reader.readSliceAll(bytes[0..kept]) catch |err| switch (err) {
        error.EndOfStream => return error.ClipMalformed,
        error.ReadFailed => return error.ReadFailed,
    };

    try skip(reader, @as(u64, size - kept) + size % 2);

    return format_parse(bytes[0..kept]);
}

fn format_parse(bytes: []const u8) Error!Format {
    assert(bytes.len >= format_bytes_min);
    assert(bytes.len <= format_bytes_max);

    const channels = std.mem.readInt(u16, bytes[2..4], .little);
    const sample_rate = std.mem.readInt(u32, bytes[4..8], .little);
    const bits = std.mem.readInt(u16, bytes[14..16], .little);

    if (bits == 0) return error.ClipMalformed;
    if (channels == 0) return error.ClipMalformed;
    if (channels > channels_max) return error.ClipUnsupported;
    if (sample_rate < rate_min) return error.ClipUnsupported;
    if (sample_rate > rate_max) return error.ClipUnsupported;

    const declared: Tag = @fromBackingInt(@intCast(std.mem.readInt(u16, bytes[0..2], .little)));
    const tag = if (declared == .extensible) try subformat_of(bytes) else declared;
    const encoding = encoding_of(tag, bits) orelse return error.ClipUnsupported;
    const block_bytes = std.mem.readInt(u16, bytes[12..14], .little);

    if (block_bytes != channels * encoding.bytes()) return error.ClipMalformed;

    return .{
        .block_bytes = block_bytes,
        .channels = channels,
        .encoding = encoding,
        .rate = sample_rate,
    };
}

fn subformat_of(bytes: []const u8) Error!Tag {
    assert(bytes.len >= format_bytes_min);
    assert(subformat_suffix.len == 14);

    if (bytes.len < format_bytes_max) return error.ClipMalformed;
    if (!std.mem.eql(u8, bytes[26..40], &subformat_suffix)) return error.ClipUnsupported;

    const result: Tag = @fromBackingInt(@intCast(std.mem.readInt(u16, bytes[24..26], .little)));

    if (result == .extensible) return error.ClipMalformed;

    return result;
}

fn encoding_of(tag: Tag, bits: u16) ?Encoding {
    assert(tag != .extensible);
    assert(bits > 0);

    if (tag == .float) {
        if (bits == 32) return .float32;
        if (bits == 64) return .float64;

        return null;
    }

    if (tag != .pcm) return null;
    if (bits == 8) return .pcm8;
    if (bits == 16) return .pcm16;
    if (bits == 24) return .pcm24;
    if (bits == 32) return .pcm32;

    return null;
}

fn sample_of(encoding: Encoding, bytes: []const u8) f64 {
    assert(bytes.len == encoding.bytes());
    assert(bytes.len >= 1);

    const result: f64 = switch (encoding) {
        .float32 => single: {
            const bits = std.mem.readInt(u32, bytes[0..4], .little);
            const value: f32 = @bitCast(bits);

            break :single value;
        },
        .float64 => @bitCast(std.mem.readInt(u64, bytes[0..8], .little)),
        .pcm16 => scaled(std.mem.readInt(i16, bytes[0..2], .little), 32_768.0),
        .pcm24 => scaled(std.mem.readInt(i24, bytes[0..3], .little), 8_388_608.0),
        .pcm32 => scaled(std.mem.readInt(i32, bytes[0..4], .little), 2_147_483_648.0),
        .pcm8 => scaled(@as(i32, bytes[0]) - 128, 128.0),
    };

    assert(encoding.floating() or @abs(result) <= 1.0);

    return result;
}

fn scaled(value: i64, full_scale: f64) f64 {
    assert(full_scale >= 128.0);
    assert(value >= std.math.minInt(i32));

    const sample: f64 = @floatFromInt(value);

    assert(@abs(sample) <= full_scale);

    const result = sample / full_scale;

    assert(@abs(result) <= 1.0);

    return result;
}

fn ratio_of(sample_rate: u32) Error!Ratio {
    assert(sample_rate >= rate_min);
    assert(sample_rate <= rate_max);

    const divisor = std.math.gcd(rate, sample_rate);

    const result: Ratio = .{
        .decimation = @divExact(sample_rate, divisor),
        .interpolation = @divExact(rate, divisor),
    };

    if (@max(result.decimation, result.interpolation) > factor_max) return error.ClipUnsupported;

    return result;
}

fn array_take(reader: *std.Io.Reader, comptime count: u32) Error!*[count]u8 {
    assert(reader.seek <= reader.end);
    assert(count > 0);

    return reader.takeArray(count) catch |err| switch (err) {
        error.EndOfStream => error.ClipMalformed,
        error.ReadFailed => error.ReadFailed,
    };
}

fn skip(reader: *std.Io.Reader, count: u64) Error!void {
    assert(count <= std.math.maxInt(u32) + 1);
    assert(reader.seek <= reader.end);

    reader.discardAll64(count) catch |err| switch (err) {
        error.EndOfStream => return error.ClipMalformed,
        error.ReadFailed => return error.ReadFailed,
    };
}

fn sinc(value: f64) f64 {
    assert(std.math.isFinite(value));
    assert(@abs(value) <= taps_max);

    if (value == 0) return 1;

    const angle: f64 = std.math.pi * value;
    const sine: f64 = @sin(angle);
    const result: f64 = sine / angle;

    assert(@abs(result) <= 1.0 + 1e-12);

    return result;
}

fn kaiser(position: f64) f64 {
    assert(position >= -1.0);
    assert(position <= 1.0);

    const inner = @max(0.0, 1.0 - position * position);
    const window: f64 = bessel_first(kaiser_beta * @sqrt(inner));
    const peak: f64 = bessel_first(kaiser_beta);
    const result: f64 = window / peak;

    assert(result >= 0);
    assert(result <= 1.0 + 1e-12);

    return result;
}

fn bessel_first(value: f64) f64 {
    assert(value >= 0);
    assert(value <= 100);

    const half = value / 2.0;
    var term: f64 = 1;
    var sum: f64 = 1;

    for (1..64) |index| {
        const order: f64 = @floatFromInt(index);
        const factor = half / order;

        term *= factor * factor;
        sum += term;

        if (term < sum * 1e-17) break;
    }

    assert(sum >= 1);

    return sum;
}

const testing = std.testing;
const fixtures = @import("../../testing/conversion_fixtures.zig");

const fixture_rate: u32 = 16_000;
const fixture_frames: u32 = 400;

fn fixture_first(index: u32) f64 {
    assert(index < fixture_frames);
    assert(fixture_rate == rate);

    const pi: f64 = std.math.pi;
    const position: f64 = @floatFromInt(index);
    const sample_rate: f64 = @floatFromInt(fixture_rate);
    const low = 0.6 * @sin(2.0 * pi * 440.0 * position / sample_rate);
    const high = 0.25 * @sin(2.0 * pi * 3000.0 * position / sample_rate + 0.5);
    const result = low + high;

    assert(@abs(result) <= 0.85 + 1e-12);

    return result;
}

fn fixture_read(clip: *Clip, bytes: []const u8) Error!void {
    assert(bytes.len > 0);
    assert(clip.samples.len == samples_max);

    var reader: std.Io.Reader = .fixed(bytes);

    try clip.samples_read(&reader);
}

fn fixture_expect(clip: *const Clip, tolerance: f64) !void {
    assert(tolerance > 0);
    assert(tolerance < 0.1);

    try testing.expectEqual(fixture_frames, clip.count);

    for (clip.samples[0..clip.count], 0..) |sample, index| {
        try testing.expectApproxEqAbs(fixture_first(@intCast(index)), sample, tolerance);
    }
}

test "every supported encoding decodes the first channel of a file written by the fixture tool" {
    const clip = try testing.allocator.create(Clip);
    defer testing.allocator.destroy(clip);

    const Case = struct {
        bytes: []const u8,
        tolerance: f64,
    };

    const cases = [_]Case{
        .{ .bytes = @embedFile("fixtures/pcm8.wav"), .tolerance = 2.0 / 128.0 },
        .{ .bytes = @embedFile("fixtures/pcm16.wav"), .tolerance = 2.0 / 32_768.0 },
        .{ .bytes = @embedFile("fixtures/pcm24.wav"), .tolerance = 2.0 / 8_388_608.0 },
        .{ .bytes = @embedFile("fixtures/pcm32.wav"), .tolerance = 1e-9 },
        .{ .bytes = @embedFile("fixtures/float32.wav"), .tolerance = 1e-7 },
        .{ .bytes = @embedFile("fixtures/float64.wav"), .tolerance = 1e-15 },
        .{ .bytes = @embedFile("fixtures/extensible24.wav"), .tolerance = 2.0 / 8_388_608.0 },
        .{ .bytes = @embedFile("fixtures/extensible_float.wav"), .tolerance = 1e-7 },
        .{ .bytes = @embedFile("fixtures/chunks.wav"), .tolerance = 2.0 / 32_768.0 },
    };

    for (cases) |case| {
        try fixture_read(clip, case.bytes);
        try fixture_expect(clip, case.tolerance);
    }
}

test "an unsupported encoding, a broken header, and a short clip are refused" {
    const clip = try testing.allocator.create(Clip);
    defer testing.allocator.destroy(clip);

    const adpcm = @embedFile("fixtures/adpcm.wav");
    const pcm = @embedFile("fixtures/pcm16.wav");

    try testing.expectError(error.ClipUnsupported, fixture_read(clip, adpcm));
    try testing.expectError(error.ClipMalformed, fixture_read(clip, pcm[0..30]));
    try testing.expectError(error.ClipMalformed, fixture_read(clip, "RIFX" ++ pcm[4..]));

    var reader: std.Io.Reader = .fixed(pcm);

    try testing.expectError(error.ClipShort, clip.decode(&reader));
}

test "the transcription's clip decodes to the samples the fixtures hold" {
    const clip = try testing.allocator.create(Clip);
    defer testing.allocator.destroy(clip);

    var reader: std.Io.Reader = .fixed(@embedFile("../../engine/fixtures/conversion/clip.wav"));

    try clip.decode(&reader);
    try testing.expectEqual(fixtures.clip_samples, clip.count);

    for (clip.slice(), 0..) |sample, index| {
        const expected: f64 = fixtures.clip_sample(@intCast(index));

        try testing.expectEqual(expected, sample);
    }
}

const Wave = struct {
    bytes: []u8,

    fn of(allocator: std.mem.Allocator, sample_rate: u32, values: []const f32) !Wave {
        assert(sample_rate >= rate_min);
        assert(values.len > 0);

        const data_bytes: u32 = @intCast(4 * values.len);
        const bytes = try allocator.alloc(u8, 44 + data_bytes);
        var writer: std.Io.Writer = .fixed(bytes);

        try writer.writeAll("RIFF");
        try writer.writeInt(u32, 36 + data_bytes, .little);
        try writer.writeAll("WAVEfmt ");
        try writer.writeInt(u32, 16, .little);
        try writer.writeInt(u16, @backingInt(Tag.float), .little);
        try writer.writeInt(u16, 1, .little);
        try writer.writeInt(u32, sample_rate, .little);
        try writer.writeInt(u32, 4 * sample_rate, .little);
        try writer.writeInt(u16, 4, .little);
        try writer.writeInt(u16, 32, .little);
        try writer.writeAll("data");
        try writer.writeInt(u32, data_bytes, .little);

        for (values) |value| try writer.writeInt(u32, @bitCast(value), .little);

        assert(writer.end == bytes.len);

        return .{ .bytes = bytes };
    }
};

fn sine_fill(values: []f32, sample_rate: u32, frequency: f64) void {
    assert(values.len > 0);
    assert(sample_rate >= rate_min);
    assert(frequency > 0);

    for (values, 0..) |*value, index| {
        const time = @as(f64, @floatFromInt(index)) / @as(f64, @floatFromInt(sample_rate));

        value.* = @floatCast(0.5 * @sin(2.0 * std.math.pi * frequency * time));
    }
}

fn amplitude_of(samples: []const f64, frequency: f64) f64 {
    assert(samples.len > 0);
    assert(frequency > 0);

    var sine: f64 = 0;
    var cosine: f64 = 0;

    for (samples, 0..) |sample, index| {
        const time = @as(f64, @floatFromInt(index)) / @as(f64, @floatFromInt(rate));
        const angle = 2.0 * std.math.pi * frequency * time;

        sine += sample * @sin(angle);
        cosine += sample * @cos(angle);
    }

    const count: f64 = @floatFromInt(samples.len);
    const magnitude: f64 = 2.0 * @sqrt(sine * sine + cosine * cosine);
    const result: f64 = magnitude / count;

    assert(result >= 0);

    return result;
}

fn resampled(clip: *Clip, sample_rate: u32, frequency: f64) ![]const f64 {
    assert(sample_rate >= rate_min);
    assert(frequency > 0);

    const count = 4 * sample_rate;
    const values = try testing.allocator.alloc(f32, count);
    defer testing.allocator.free(values);

    sine_fill(values, sample_rate, frequency);

    const wave = try Wave.of(testing.allocator, sample_rate, values);
    defer testing.allocator.free(wave.bytes);

    var reader: std.Io.Reader = .fixed(wave.bytes);

    try clip.decode(&reader);
    try testing.expectEqual(4 * rate, clip.count);

    return clip.samples[rate .. 3 * rate];
}

test "the resampler keeps the passband within 0.1 dB and rejects the stopband by 45 dB" {
    const clip = try testing.allocator.create(Clip);
    defer testing.allocator.destroy(clip);

    for ([_]u32{ 8_000, 22_050, 44_100, 48_000, 96_000 }) |sample_rate| {
        for ([_]f64{ 100, 1_000, 3_000, 6_000 }) |frequency| {
            if (2.0 * frequency >= @as(f64, @floatFromInt(sample_rate))) continue;

            const middle = try resampled(clip, sample_rate, frequency);
            const decibels = 20.0 * @log10(amplitude_of(middle, frequency) / 0.5);

            try testing.expect(@abs(decibels) < 0.1);
        }

        for ([_]f64{ 10_000, 15_000 }) |frequency| {
            if (2.0 * frequency >= @as(f64, @floatFromInt(sample_rate))) continue;

            const middle = try resampled(clip, sample_rate, frequency);
            var energy: f64 = 0;

            for (middle) |sample| energy += sample * sample;

            const count: f64 = @floatFromInt(middle.len);
            const level = @sqrt(2.0 * energy / count) / 0.5;

            try testing.expect(20.0 * @log10(level) < -45.0);
        }
    }
}

fn reference_at(samples: []const f64, ratio: Ratio, index: u32) f64 {
    assert(samples.len > 0);
    assert(ratio.decimation >= 1);
    assert(@as(u64, index) * ratio.decimation < samples.len * ratio.interpolation);

    const widest: f64 = @floatFromInt(@max(ratio.decimation, ratio.interpolation));
    const reach: f64 = reach_factor * widest;
    const cutoff = 1.0 / widest;
    const interpolation: f64 = @floatFromInt(ratio.interpolation);
    const position = @as(f64, @floatFromInt(index)) * @as(f64, @floatFromInt(ratio.decimation));
    var weights: f64 = 0;
    var offset = -reach;

    while (offset <= reach) : (offset += 1) {
        weights += cutoff * sinc(cutoff * offset) * kaiser(offset / reach);
    }

    var sum: f64 = 0;

    for (samples, 0..) |sample, input| {
        const time = position - @as(f64, @floatFromInt(input)) * interpolation;

        if (@abs(time) > reach) continue;

        sum += sample * cutoff * sinc(cutoff * time) * kaiser(time / reach);
    }

    assert(weights > 0);

    const result: f64 = sum * interpolation / weights;

    assert(std.math.isFinite(result));

    return result;
}

test "the resampler matches a windowed sinc evaluated directly at each output time" {
    const clip = try testing.allocator.create(Clip);
    defer testing.allocator.destroy(clip);

    var prng: std.Random.DefaultPrng = .init(0x5eed);
    const random = prng.random();
    var input: [3_000]f64 = undefined;

    for (&input) |*sample| sample.* = random.float(f64) - 0.5;

    for ([_]u32{ 8_000, 22_050, 44_100, 48_000 }) |sample_rate| {
        const ratio = try ratio_of(sample_rate);
        var output: [1_000]f64 = undefined;

        clip.resampler.start(ratio);

        for (input) |sample| {
            if (clip.resampler.produced == output.len) break;

            clip.resampler.push(sample, &output);
        }

        clip.resampler.finish(&output);

        const produced = clip.resampler.produced;
        const received: usize = @intCast(clip.resampler.received);

        try testing.expect(produced > 100);

        for ([_]u32{ 0, 1, 7, 50, @divFloor(produced, 2), produced - 1 }) |index| {
            const expected = reference_at(input[0..received], ratio, index);

            try testing.expectApproxEqAbs(expected, output[index], 1e-12);
        }
    }
}

test "a long clip keeps its first twenty seconds" {
    const clip = try testing.allocator.create(Clip);
    defer testing.allocator.destroy(clip);

    const values = try testing.allocator.alloc(f32, 21 * 48_000);
    defer testing.allocator.free(values);

    sine_fill(values, 48_000, 440);

    const wave = try Wave.of(testing.allocator, 48_000, values);
    defer testing.allocator.free(wave.bytes);

    var reader: std.Io.Reader = .fixed(wave.bytes);

    try clip.decode(&reader);
    try testing.expectEqual(samples_max, clip.count);
    try testing.expect(clip.resampler.received < values.len);
}
