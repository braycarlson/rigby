const std = @import("std");

const DeepFilter = @import("deepfilter.zig");
const denoise = @import("denoise.zig");

const Allocator = std.mem.Allocator;
const Rnnoise = denoise.Denoiser;
const assert = std.debug.assert;
const log = std.log.scoped(.audio);

const Suppressor = @This();

allocator: Allocator,
deepfilter: ?*DeepFilter,
directory: []const u8,
io: std.Io,
rnnoise: Rnnoise,

pub const Error = Allocator.Error || DeepFilter.Error;

pub const Options = struct {
    allocator: Allocator,
    directory: []const u8,
    io: std.Io,
};

const Session = struct {
    filter: *DeepFilter,

    fn init(session: *Session, suppressor: *const Suppressor) Error!void {
        assert(suppressor.directory.len > 0);
        assert(suppressor.deepfilter == null);

        const allocator = suppressor.allocator;

        session.filter = try allocator.create(DeepFilter);
        errdefer allocator.destroy(session.filter);

        try session.filter.init(
            allocator,
            .{ .directory = suppressor.directory, .io = suppressor.io },
        );
    }
};

pub const frame_size: u32 = Rnnoise.frame_size;

comptime {
    assert(DeepFilter.frame_size == Rnnoise.frame_size);
    assert(frame_size == 480);
}

pub fn of(options: Options) Suppressor {
    assert(options.directory.len <= std.Io.Dir.max_path_bytes);
    assert(frame_size > 0);

    return .{
        .allocator = options.allocator,
        .deepfilter = null,
        .directory = options.directory,
        .io = options.io,
        .rnnoise = undefined,
    };
}

pub fn setup(suppressor: *Suppressor) void {
    assert(suppressor.deepfilter == null);
    assert(suppressor.directory.len <= std.Io.Dir.max_path_bytes);

    if (suppressor.directory.len == 0) return;

    var session: Session = undefined;

    session.init(suppressor) catch |err| switch (err) {
        error.FileNotFound => {
            return log.info("noise removal uses RNNoise until DeepFilterNet3 is installed", .{});
        },
        else => {
            return log.warn("noise removal uses RNNoise: DeepFilterNet3 did not load: {t}", .{err});
        },
    };

    suppressor.deepfilter = session.filter;

    assert(suppressor.deepfilter != null);
}

pub fn close(suppressor: *Suppressor) void {
    assert(suppressor.directory.len <= std.Io.Dir.max_path_bytes);

    const filter = suppressor.deepfilter orelse return;

    filter.deinit(suppressor.allocator);
    suppressor.allocator.destroy(filter);
    suppressor.deepfilter = null;

    assert(suppressor.deepfilter == null);
}

pub fn reset(suppressor: *Suppressor) void {
    assert(suppressor.directory.len <= std.Io.Dir.max_path_bytes);

    if (suppressor.deepfilter) |filter| filter.reset();

    suppressor.rnnoise.init();
}

pub fn process(
    suppressor: *Suppressor,
    frame_in: *const [frame_size]f32,
    frame_out: *[frame_size]f32,
    dry: f32,
) f32 {
    assert(@intFromPtr(frame_in) != @intFromPtr(frame_out));
    assert(dry >= 0);
    assert(dry <= 1);
    assert(suppressor.directory.len <= std.Io.Dir.max_path_bytes);

    const filter = suppressor.deepfilter orelse {
        return suppressor.rnnoise.process(frame_in, frame_out, dry);
    };

    const result = filter.process(frame_in, frame_out, dry);

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

const testing = std.testing;

fn tone_of(frame: *[frame_size]f32, index: u32) void {
    assert(frame.len == frame_size);
    assert(index < 1 << 16);

    var random = std.Random.DefaultPrng.init(@as(u64, 0x7375707072657373) +% index);

    for (frame, 0..) |*sample, position| {
        const time: f32 = @floatFromInt(index * frame_size + position);
        const noise: f32 = random.random().float(f32) - 0.5;

        sample.* = 0.3 * @sin(time * 0.06) + 0.05 * noise;
    }
}

test "without a model directory the suppressor is RNNoise, frame for frame" {
    const reference = try testing.allocator.create(Rnnoise);
    defer testing.allocator.destroy(reference);

    const suppressor = try testing.allocator.create(Suppressor);
    defer testing.allocator.destroy(suppressor);

    suppressor.* = of(.{ .allocator = testing.allocator, .directory = "", .io = testing.io });
    suppressor.setup();
    suppressor.reset();
    reference.init();

    try testing.expectEqual(@as(?*DeepFilter, null), suppressor.deepfilter);

    var input: [frame_size]f32 = undefined;
    var expected: [frame_size]f32 = undefined;
    var actual: [frame_size]f32 = undefined;

    for (0..12) |index| {
        tone_of(&input, @intCast(index));

        const probability_expected = reference.process(&input, &expected, 0);
        const probability_actual = suppressor.process(&input, &actual, 0);

        try testing.expectEqual(probability_expected, probability_actual);
        try testing.expectEqualSlices(f32, &expected, &actual);
    }

    suppressor.close();
}

test "a model directory that does not load falls back to RNNoise without leaking" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    const suppressor = try testing.allocator.create(Suppressor);
    defer testing.allocator.destroy(suppressor);

    const directory = "zig-cache-missing/deepfilternet3";

    suppressor.* = of(
        .{ .allocator = testing.allocator, .directory = directory, .io = testing.io },
    );

    suppressor.setup();
    suppressor.reset();

    try testing.expectEqual(@as(?*DeepFilter, null), suppressor.deepfilter);

    var input: [frame_size]f32 = undefined;
    var output: [frame_size]f32 = undefined;

    tone_of(&input, 0);

    const probability = suppressor.process(&input, &output, 0);

    try testing.expect(probability >= 0);
    try testing.expect(probability <= 1);

    suppressor.close();
}
