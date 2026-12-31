const std = @import("std");

const engine = @import("../engine.zig");

const bind = @import("echo_canceller/bind.zig");
const Cascade = @import("echo_canceller/cascade.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const gguf = engine.gguf;
const log = std.log.scoped(.audio);

const EchoCanceller = @This();

allocator: Allocator,
cascade: ?*Cascade,
io: std.Io,
path: []const u8,

pub const Error = Allocator.Error || ReadError || bind.Error || error{ModelUnknown};

const ReadError = std.Io.Dir.ReadFileAllocError;

pub const Frame = Cascade.Frame;

pub const Options = struct {
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
};

const Session = struct {
    cascade: *Cascade,

    fn init(session: *Session, canceller: *const EchoCanceller) Error!void {
        assert(canceller.path.len > 0);
        assert(canceller.cascade == null);

        const allocator = canceller.allocator;
        const limit: std.Io.Limit = .limited(model_bytes + 1);
        const directory = std.Io.Dir.cwd();
        const bytes = try directory.readFileAlloc(canceller.io, canceller.path, allocator, limit);
        defer allocator.free(bytes);

        if (bytes.len != model_bytes) return error.ModelUnknown;

        engine.Network.digest_verify(bytes, model_digest) catch return error.ModelUnknown;

        const file: gguf.File = try .init(bytes);

        session.cascade = try allocator.create(Cascade);
        errdefer allocator.destroy(session.cascade);

        try session.cascade.init(&file);
    }
};

pub const frame_samples: u32 = Cascade.frame_samples;
pub const latency_samples: u32 = Cascade.latency_samples;
pub const model_bytes: u32 = 2_924_224;
pub const model_digest = "b6e43138588a83bfe903ab5e143b4020b91c1e1629f5a575ac5855ff0003c731";

comptime {
    assert(frame_samples == 160);
    assert(latency_samples % frame_samples == 0);
}

pub fn of(options: Options) EchoCanceller {
    assert(options.path.len <= std.Io.Dir.max_path_bytes);
    assert(frame_samples > 0);

    return .{
        .allocator = options.allocator,
        .cascade = null,
        .io = options.io,
        .path = options.path,
    };
}

pub fn setup(canceller: *EchoCanceller) void {
    assert(canceller.cascade == null);
    assert(canceller.path.len <= std.Io.Dir.max_path_bytes);

    if (canceller.path.len == 0) return;

    var session: Session = undefined;

    session.init(canceller) catch |err| switch (err) {
        error.FileNotFound => {
            return log.info("echo cancellation waits until its model is installed", .{});
        },
        else => return log.warn("echo cancellation is off: its model did not load: {t}", .{err}),
    };

    canceller.cascade = session.cascade;

    assert(canceller.cascade != null);
}

pub fn close(canceller: *EchoCanceller) void {
    assert(canceller.path.len <= std.Io.Dir.max_path_bytes);

    const cascade = canceller.cascade orelse return;

    canceller.allocator.destroy(cascade);
    canceller.cascade = null;

    assert(!canceller.ready());
}

pub fn ready(canceller: *const EchoCanceller) bool {
    assert(canceller.path.len <= std.Io.Dir.max_path_bytes);

    return canceller.cascade != null;
}

pub fn reset(canceller: *EchoCanceller) void {
    assert(canceller.path.len <= std.Io.Dir.max_path_bytes);

    const cascade = canceller.cascade orelse return;

    cascade.reset();
}

pub fn process(canceller: *EchoCanceller, frame: Frame, output: *[frame_samples]f32) void {
    assert(canceller.ready());
    assert(@intFromPtr(frame.microphone) != @intFromPtr(output));

    canceller.cascade.?.process(frame, output);
}

const testing = std.testing;

const AdaptiveFilter = @import("echo_canceller/adaptive_filter.zig");
const DelayEstimator = @import("echo_canceller/delay_estimator.zig");

const Fixture = struct {
    digest: *const [64]u8,
    name: []const u8,
};

const fixture_input = Fixture{
    .digest = "ae2f5ee94445b05b9d7b9f0de38f0dc2cd286f47c3bbd0b863540ac937642ab2",
    .name = "regression_input.f32",
};

const fixture_prime = Fixture{
    .digest = "2d80fcac30fe3ae5eca185bed5e43c40202a468a75a45c1fc8e99c35af4d4c13",
    .name = "regression_input_prime.f32",
};

const fixture_cascade = Fixture{
    .digest = "71a2f74731b595d19056566e04a5238c7f7fecc91a2837eac9075b5435378bf0",
    .name = "localvqe-v1.4-aec-200K-f32.out.f32",
};

const fixture_filter = Fixture{
    .digest = "90b0a9aecfc51120de1ec2546ba961850b99dd564fd3781a8e251438c51cf65c",
    .name = "localvqe-v1.4-aec-2.7K-f32.out.f32",
};

const fixture_filter_primed = Fixture{
    .digest = "e3e554fc0e182586805180d0ccd44f6ffd28a2492aac62bae8686b9f935977bf",
    .name = "localvqe-v1.4-aec-2.7K-f32.prime.out.f32",
};

const Clip = struct {
    microphone: []const f32,
    reference: []const f32,
};

const Comparison = struct {
    actual: []const f32,
    expected: []const f32,
};

const Reduction = struct {
    microphone: []const f32,
    output: []const f32,
};

const Spans = struct {
    count: u32,
    reductions: [energy_spans_max]f32,

    fn slice(spans: *const Spans) []const f32 {
        assert(spans.count <= energy_spans_max);
        assert(spans.count > 0);

        return spans.reductions[0..spans.count];
    }
};

const energy_span_samples: u32 = 4000;
const energy_spans_max: u32 = 32;
const energy_tolerance_db: f32 = 0.25;
const exact_samples: u32 = 3 * DelayEstimator.block_samples;
const fixture_directory = "src/audio/echo_canceller/fixtures/";
const model_path = "models/localvqe-v1.4-aec-200K-f32.gguf";
const prime_delay_samples: u32 = 3000;
const settled_spans: u32 = @divExact(2 * 16000, energy_span_samples);
const synthetic_samples: u32 = 6 * 16000;
const tolerance_absolute: f32 = 1e-3;
const tolerance_relative: f32 = 1e-2;

fn fixture_read(fixture: *const Fixture) ![]f32 {
    assert(fixture.name.len > 0);
    assert(fixture.digest.len == 64);

    const allocator = testing.allocator;
    const limit: std.Io.Limit = .limited(1 << 20);
    const directory = std.Io.Dir.cwd();
    const path = try std.mem.concat(allocator, u8, &.{ fixture_directory, fixture.name });
    defer allocator.free(path);

    const bytes = try directory.readFileAlloc(testing.io, path, allocator, limit);
    defer allocator.free(bytes);

    try engine.Network.digest_verify(bytes, fixture.digest);

    const samples = try allocator.alloc(f32, @divExact(bytes.len, 4));

    for (samples, 0..) |*sample, index| {
        sample.* = @bitCast(std.mem.readInt(u32, bytes[4 * index ..][0..4], .little));
    }

    return samples;
}

fn clip_of(samples: []const f32) Clip {
    assert(samples.len % 2 == 0);
    assert(samples.len > 0);

    const half = @divExact(samples.len, 2);

    return .{ .microphone = samples[0..half], .reference = samples[half..] };
}

fn model_file_read(allocator: Allocator) ![]u8 {
    assert(model_path.len > 0);
    assert(model_bytes > 0);

    const limit: std.Io.Limit = .limited(model_bytes + 1);

    return std.Io.Dir.cwd().readFileAlloc(testing.io, model_path, allocator, limit);
}

fn energy_spans(reduction: *const Reduction) Spans {
    assert(reduction.output.len <= reduction.microphone.len);
    assert(reduction.output.len >= energy_span_samples);

    const count: u32 = @intCast(@divFloor(reduction.output.len, energy_span_samples));
    var result: Spans = .{ .count = count, .reductions = undefined };

    assert(result.count <= energy_spans_max);

    for (result.reductions[0..result.count], 0..) |*value, span| {
        var energy_output: f64 = 0;
        var energy_microphone: f64 = 0;

        for (0..energy_span_samples) |offset| {
            const index = span * energy_span_samples + offset;
            const output = reduction.output[index];
            const microphone = reduction.microphone[index];

            energy_output += output * output;
            energy_microphone += microphone * microphone;
        }

        const ratio: f64 = energy_microphone / energy_output;

        value.* = @floatCast(10 * @log10(ratio));
    }

    return result;
}

fn spans_match(comparison: *const Comparison, microphone: []const f32) !void {
    assert(comparison.expected.len >= comparison.actual.len);
    assert(comparison.actual.len <= microphone.len);

    const expected = comparison.expected[0..comparison.actual.len];
    const wanted = energy_spans(&.{ .microphone = microphone, .output = expected });
    const produced = energy_spans(&.{ .microphone = microphone, .output = comparison.actual });

    for (wanted.slice(), produced.slice()) |reduction_wanted, reduction_produced| {
        try testing.expectApproxEqAbs(reduction_wanted, reduction_produced, energy_tolerance_db);
    }
}

fn within_tolerance(comparison: *const Comparison) !void {
    assert(comparison.expected.len == comparison.actual.len);
    assert(comparison.expected.len > 0);

    var violations: u32 = 0;

    for (comparison.expected, comparison.actual) |wanted, produced| {
        const limit = tolerance_absolute + tolerance_relative * @abs(wanted);

        if (@abs(wanted - produced) > limit) violations += 1;
    }

    try testing.expectEqual(@as(u32, 0), violations);
}

fn synthetic_fill(samples: []f32) void {
    assert(samples.len == 2 * synthetic_samples);
    assert(prime_delay_samples + 211 < synthetic_samples);

    const microphone = samples[0..synthetic_samples];
    const reference = samples[synthetic_samples..];

    const echoes = [_]struct { delay: u32, gain: f32 }{
        .{ .delay = prime_delay_samples, .gain = 0.6 },
        .{ .delay = prime_delay_samples + 53, .gain = 0.25 },
        .{ .delay = prime_delay_samples + 211, .gain = 0.12 },
    };

    var prng = std.Random.DefaultPrng.init(20260614);
    const random = prng.random();

    for (reference) |*sample| sample.* = 0.3 * random.floatNorm(f32);
    for (microphone) |*sample| sample.* = 0.02 * random.floatNorm(f32);

    for (echoes) |echo| {
        const source = reference[0 .. synthetic_samples - echo.delay];

        for (microphone[echo.delay..], source) |*sample, far| {
            sample.* += echo.gain * far;
        }
    }
}

fn cascade_create(allocator: Allocator) !*Cascade {
    assert(model_path.len > 0);
    assert(Cascade.hop_samples == AdaptiveFilter.hop_samples);

    const bytes = try model_file_read(allocator);
    defer allocator.free(bytes);

    const file: gguf.File = try .init(bytes);
    const cascade = try allocator.create(Cascade);
    errdefer allocator.destroy(cascade);

    try cascade.init(&file);

    return cascade;
}

fn filter_create(allocator: Allocator) !*AdaptiveFilter {
    assert(model_path.len > 0);
    assert(AdaptiveFilter.hop_samples > 0);

    const bytes = try model_file_read(allocator);
    defer allocator.free(bytes);

    const file: gguf.File = try .init(bytes);
    const filter = try allocator.create(AdaptiveFilter);
    errdefer allocator.destroy(filter);

    try filter.init(&file);

    return filter;
}

fn filter_run(allocator: Allocator, filter: *AdaptiveFilter, clip: *const Clip) ![]f32 {
    assert(clip.microphone.len == clip.reference.len);
    assert(clip.microphone.len >= AdaptiveFilter.hop_samples);

    const hop = AdaptiveFilter.hop_samples;
    const hops = @divFloor(clip.microphone.len, hop);
    const result = try allocator.alloc(f32, hops * hop);

    for (0..hops) |index| {
        const span = index * hop;

        const pair: AdaptiveFilter.Hop = .{
            .microphone = clip.microphone[span..][0..hop],
            .reference = clip.reference[span..][0..hop],
        };

        filter.process(pair, result[span..][0..hop]);
    }

    return result;
}

fn primed(filter: *AdaptiveFilter, clip: *const Clip) void {
    assert(clip.microphone.len == clip.reference.len);
    assert(filter.estimator.samples_seen == 0);

    const block = DelayEstimator.block_samples;
    const estimator = &filter.estimator;
    var best_confidence: f32 = 0;
    var best_shift: u32 = 0;

    for (0..@divFloor(clip.microphone.len, block)) |index| {
        const microphone = clip.microphone[index * block ..][0..block];
        const reference = clip.reference[index * block ..][0..block];
        const before = estimator.confidence;

        estimator.locked = false;
        estimator.push(.{ .microphone = microphone, .reference = reference });

        if (estimator.confidence == before) continue;
        if (estimator.confidence <= best_confidence) continue;

        best_confidence = estimator.confidence;
        best_shift = estimator.shift;
    }

    filter.reset();

    if (best_confidence <= 8) return;

    estimator.shift = best_shift;
    estimator.locked = true;
}

test EchoCanceller {
    var canceller: EchoCanceller = .of(.{
        .allocator = testing.allocator,
        .io = testing.io,
        .path = model_path,
    });

    canceller.setup();
    defer canceller.close();

    try testing.expect(canceller.ready());

    const silence: [frame_samples]f32 = @splat(0);
    var output: [frame_samples]f32 = undefined;

    for (0..8) |_| canceller.process(.{ .microphone = &silence, .reference = &silence }, &output);

    try testing.expectEqualSlices(f32, &silence, &output);
}

test "the residual echo suppressor matches LocalVQE's output given LocalVQE's filter output" {
    const allocator = testing.allocator;
    const samples = try fixture_read(&fixture_input);
    defer allocator.free(samples);

    const filtered = try fixture_read(&fixture_filter);
    defer allocator.free(filtered);

    const expected = try fixture_read(&fixture_cascade);
    defer allocator.free(expected);

    const cascade = try cascade_create(allocator);
    defer allocator.destroy(cascade);

    const clip = clip_of(samples);
    const hop = Cascade.hop_samples;
    const hops = @divFloor(clip.microphone.len, hop);
    const actual = try allocator.alloc(f32, hops * hop);
    defer allocator.free(actual);

    for (0..hops) |index| {
        const span = index * hop;
        const cleaned = filtered[span..][0..hop];
        var estimate: [hop]f32 = undefined;

        for (&estimate, clip.microphone[span..][0..hop], cleaned) |*value, captured, remaining| {
            value.* = captured - remaining;
        }

        const filtered_hop: Cascade.Filtered = .{ .cleaned = cleaned, .estimate = &estimate };

        cascade.residual_suppress(filtered_hop, actual[span..][0..hop]);
    }

    try testing.expectEqual(clip.microphone.len, expected.len);
    try within_tolerance(&.{ .actual = actual, .expected = expected[0 .. hops * hop] });

    for (expected[hops * hop ..]) |sample| try testing.expectEqual(@as(f32, 0), sample);
}

test "the adaptive filter matches LocalVQE's front end until its trajectory splits" {
    const allocator = testing.allocator;
    const samples = try fixture_read(&fixture_input);
    defer allocator.free(samples);

    const expected = try fixture_read(&fixture_filter);
    defer allocator.free(expected);

    const filter = try filter_create(allocator);
    defer allocator.destroy(filter);

    const clip = clip_of(samples);
    const actual = try filter_run(allocator, filter, &clip);
    defer allocator.free(actual);

    for (expected[0..exact_samples], actual[0..exact_samples]) |wanted, produced| {
        try testing.expectApproxEqAbs(wanted, produced, 1e-5);
    }

    try spans_match(&.{ .actual = actual, .expected = expected }, clip.microphone);
}

test "the delay estimator finds the prime clip's 3000 sample echo at its first update" {
    const allocator = testing.allocator;
    const samples = try fixture_read(&fixture_prime);
    defer allocator.free(samples);

    const estimator = try allocator.create(DelayEstimator);
    defer allocator.destroy(estimator);

    const clip = clip_of(samples);
    const block = DelayEstimator.block_samples;

    estimator.init();

    for (0..@divExact(DelayEstimator.window_samples, block)) |index| {
        const microphone = clip.microphone[index * block ..][0..block];
        const reference = clip.reference[index * block ..][0..block];

        estimator.push(.{ .microphone = microphone, .reference = reference });
    }

    const lead = prime_delay_samples - block;

    try testing.expect(estimator.confidence > 8);
    try testing.expectEqual(@divFloor(lead, block) * block, estimator.shift);
}

test "the primed adaptive filter removes the prime clip's echo as LocalVQE's front end does" {
    const allocator = testing.allocator;
    const samples = try fixture_read(&fixture_prime);
    defer allocator.free(samples);

    const expected = try fixture_read(&fixture_filter_primed);
    defer allocator.free(expected);

    const filter = try filter_create(allocator);
    defer allocator.destroy(filter);

    const clip = clip_of(samples);

    primed(filter, &clip);

    try testing.expect(filter.estimator.locked);
    try testing.expectEqual(@as(u32, 2816), filter.estimator.shift);

    const actual = try filter_run(allocator, filter, &clip);
    defer allocator.free(actual);

    try spans_match(&.{ .actual = actual, .expected = expected }, clip.microphone);
}

test "the cascade removes a synthetic echo once its delay estimate locks" {
    const allocator = testing.allocator;
    const cascade = try cascade_create(allocator);
    defer allocator.destroy(cascade);

    const samples = try allocator.alloc(f32, 2 * synthetic_samples);
    defer allocator.free(samples);

    synthetic_fill(samples);

    const clip = clip_of(samples);
    const hop = Cascade.hop_samples;
    const hops = @divFloor(clip.microphone.len, hop);
    const actual = try allocator.alloc(f32, hops * hop);
    defer allocator.free(actual);

    for (0..hops) |index| {
        const span = index * hop;

        const pair: AdaptiveFilter.Hop = .{
            .microphone = clip.microphone[span..][0..hop],
            .reference = clip.reference[span..][0..hop],
        };

        cascade.hop_process(pair, actual[span..][0..hop]);
    }

    const reduction: Reduction = .{
        .microphone = clip.microphone[0 .. actual.len - hop],
        .output = actual[hop..],
    };

    const spans = energy_spans(&reduction);
    const reductions = spans.slice();
    const settled = reductions[reductions.len - settled_spans ..];

    try testing.expect(cascade.filter.estimator.locked);
    try testing.expectEqual(@as(u32, 2816), cascade.filter.estimator.shift);

    for (settled) |value| try testing.expect(value > 15);
}

test "the reader's tensor list is the one the gguf package lists for the model" {
    const allocator = testing.allocator;
    const bytes = try model_file_read(allocator);
    defer allocator.free(bytes);

    const listing = try std.Io.Dir.cwd().readFileAlloc(
        testing.io,
        fixture_directory ++ "tensors.txt",
        allocator,
        .limited(1 << 16),
    );

    defer allocator.free(listing);

    const file: gguf.File = try .init(bytes);
    var tensors = file.tensors();
    var lines = std.mem.tokenizeScalar(u8, listing, '\n');
    var count: u32 = 0;

    for (0..file.tensor_count) |_| {
        const tensor = tensors.next() orelse return error.TestUnexpectedResult;
        const line = lines.next() orelse return error.TestUnexpectedResult;
        const offset = @intFromPtr(tensor.values.ptr) - @intFromPtr(bytes.ptr);

        try listing_line_check(line, &tensor, offset);

        count += 1;
    }

    const lines_left = lines.next();

    try testing.expectEqual(@as(u32, 159), count);
    try testing.expect(lines_left == null);
}

fn listing_line_check(line: []const u8, tensor: *const gguf.File.Tensor, offset: u64) !void {
    assert(line.len > 0);
    assert(tensor.rank > 0);
    assert(offset > 0);

    var fields = std.mem.tokenizeScalar(u8, line, ' ');
    const name = fields.next() orelse return error.TestUnexpectedResult;
    const shape = fields.next() orelse return error.TestUnexpectedResult;
    const listed = fields.next() orelse return error.TestUnexpectedResult;
    var extents = std.mem.tokenizeScalar(u8, shape, ',');

    try testing.expectEqualStrings(name, tensor.name);
    try testing.expectEqual(try std.fmt.parseUnsigned(u64, listed, 10), offset);

    for (tensor.dimensions[0..tensor.rank]) |dimension| {
        const extent = extents.next() orelse return error.TestUnexpectedResult;

        try testing.expectEqual(try std.fmt.parseUnsigned(u64, extent, 10), dimension);
    }

    const extents_left = extents.next();

    try testing.expect(extents_left == null);
}

test "a model file with another digest is refused and leaves echo cancellation off" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    var canceller: EchoCanceller = .of(.{
        .allocator = testing.allocator,
        .io = testing.io,
        .path = fixture_directory ++ fixture_input.name,
    });

    canceller.setup();

    try testing.expect(!canceller.ready());

    var session: Session = undefined;

    try testing.expectError(error.ModelUnknown, session.init(&canceller));

    canceller.close();
}
