const std = @import("std");

const assert = std.debug.assert;

pub const Format = struct {
    channels: u32,
    frames_max: u32,
    rate: u32,

    pub fn valid(format: Format) bool {
        if (format.channels == 0) return false;
        if (format.channels > channels_max) return false;
        if (format.frames_max == 0) return false;
        if (format.frames_max > @divFloor(block_samples_max, format.channels)) return false;
        if (format.rate < rate_min) return false;

        return format.rate <= rate_max;
    }

    pub fn frames_of(format: Format, milliseconds: u32) u32 {
        assert(format.valid());
        assert(milliseconds > 0);

        return @intCast(@divFloor(@as(u64, format.rate) * milliseconds, std.time.ms_per_s));
    }
};

pub const Ring = extern struct {
    read_index: u64 align(line_bytes),
    write_index: u64 align(line_bytes),
    samples: [ring_samples]f32 align(line_bytes),

    fn copy_in(ring: *Ring, start: u64, samples: []const f32) void {
        assert(samples.len <= ring_samples);
        assert(start < ring_samples);

        const first = @min(samples.len, ring_samples - start);

        @memcpy(ring.samples[start..][0..first], samples[0..first]);
        @memcpy(ring.samples[0 .. samples.len - first], samples[first..]);
    }

    fn copy_out(ring: *const Ring, start: u64, samples: []f32) void {
        assert(samples.len <= ring_samples);
        assert(start < ring_samples);

        const first = @min(samples.len, ring_samples - start);

        @memcpy(samples[0..first], ring.samples[start..][0..first]);
        @memcpy(samples[first..], ring.samples[0 .. samples.len - first]);
    }

    fn silence_in(ring: *Ring, start: u64, count: u32) void {
        assert(count <= ring_samples);
        assert(start < ring_samples);

        const first = @min(count, ring_samples - start);

        @memset(ring.samples[start..][0..first], 0);
        @memset(ring.samples[0 .. count - first], 0);
    }
};

pub const Region = extern struct {
    version: u32,
    session: u32,
    channels: u32,
    frames_max: u32,
    rate: u32,
    starved: u32,
    attachment: u32 align(line_bytes),
    declined: u32,
    raw: Ring,
    processed: Ring,
};

pub const Block = struct {
    input: ?[]const f32,
    output: []f32,
};

pub const Outcome = enum {
    exchanged,
    idle,
    stalled,
};

pub const Lock = struct {
    expected: bool,
    format: Format,
};

pub const Effect = struct {
    format: Format,
    grace_frames: u32,
    joined: bool,
    processed_read: u64,
    quiet: bool,
    raw_write: u64,
    region: *Region,
    session: u32,

    pub fn lock(effect: *Effect, region: *Region, options: *const Lock) void {
        assert(options.format.valid());
        assert(@intFromPtr(region) % line_bytes == 0);

        effect.* = .{
            .format = options.format,
            .grace_frames = if (options.expected) options.format.frames_of(grace_ms) else 0,
            .joined = false,
            .processed_read = @atomicLoad(u64, &region.processed.read_index, .acquire),
            .quiet = true,
            .raw_write = @atomicLoad(u64, &region.raw.write_index, .acquire),
            .region = region,
            .session = session_next(@atomicLoad(u32, &region.session, .acquire)),
        };

        @atomicStore(u32, &region.version, version, .monotonic);
        @atomicStore(u32, &region.channels, options.format.channels, .monotonic);
        @atomicStore(u32, &region.frames_max, options.format.frames_max, .monotonic);
        @atomicStore(u32, &region.rate, options.format.rate, .monotonic);
        @atomicStore(u32, &region.starved, 0, .monotonic);
        @atomicStore(u32, &region.session, effect.session, .release);

        assert(session_running(effect.session));
    }

    pub fn unlock(effect: *Effect) void {
        assert(session_running(effect.session));
        assert(effect.format.valid());

        const session = &effect.region.session;
        const ended = effect.session +% 1;

        _ = @cmpxchgStrong(u32, session, effect.session, ended, .acq_rel, .acquire);

        effect.* = undefined;
    }

    pub fn attached(effect: *const Effect) bool {
        assert(session_running(effect.session));
        assert(effect.format.valid());

        return @atomicLoad(u32, &effect.region.attachment, .acquire) == effect.session;
    }

    pub fn process(effect: *Effect, block: *const Block) Outcome {
        assert(block.output.len % effect.format.channels == 0);
        if (block.input) |input| assert(input.len == block.output.len);

        if (block.output.len > block_samples_max) {
            effect.pass(block);

            return .idle;
        }

        if (!effect.attached()) {
            if (effect.joined) effect.grace_frames = effect.format.frames_of(grace_ms);

            effect.joined = false;
            effect.wait(block);

            return .idle;
        }

        effect.grace_frames = 0;
        effect.joined = true;

        if (!effect.raw_give(block)) return effect.stall(block);
        if (!effect.processed_take(block)) return effect.stall(block);

        return .exchanged;
    }

    fn raw_give(effect: *Effect, block: *const Block) bool {
        assert(block.output.len <= block_samples_max);
        assert(session_running(effect.session));

        const ring = &effect.region.raw;
        const count: u32 = @intCast(block.output.len);
        const backlog = effect.raw_write -% @atomicLoad(u64, &ring.read_index, .acquire);
        const limit = effect.format.frames_of(stall_ms) * effect.format.channels;

        if (backlog > @min(limit, ring_samples - count)) return false;

        if (block.input) |input| {
            ring.copy_in(effect.raw_write % ring_samples, input);
        } else {
            ring.silence_in(effect.raw_write % ring_samples, count);
        }

        effect.raw_write +%= count;
        @atomicStore(u64, &ring.write_index, effect.raw_write, .release);

        return true;
    }

    fn processed_take(effect: *Effect, block: *const Block) bool {
        assert(block.output.len <= block_samples_max);
        assert(session_running(effect.session));

        const channels = effect.format.channels;
        const ring = &effect.region.processed;
        const available = @atomicLoad(u64, &ring.write_index, .acquire) -% effect.processed_read;

        if (available > ring_samples) return false;

        const wanted = @divExact(block.output.len, channels);
        const frames: u32 = @intCast(@min(@divFloor(available, channels), wanted));
        const count = frames * channels;
        const played = block.output[0..count];

        ring.copy_out(effect.processed_read % ring_samples, played);
        sanitize(played);
        @memset(block.output[count..], 0);

        if (effect.quiet) fade(played, channels, .in);

        effect.quiet = count < block.output.len;

        if (effect.quiet) {
            const missing: u32 = @intCast(wanted - frames);

            fade(played, channels, .out);
            _ = @atomicRmw(u32, &effect.region.starved, .Add, missing, .monotonic);
        }

        effect.processed_read +%= count;
        @atomicStore(u64, &ring.read_index, effect.processed_read, .release);

        return true;
    }

    fn stall(effect: *Effect, block: *const Block) Outcome {
        assert(session_running(effect.session));
        assert(effect.grace_frames == 0);

        const session = &effect.region.session;
        const next = session_next(effect.session);

        _ = @cmpxchgStrong(u32, session, effect.session, next, .acq_rel, .acquire);

        effect.grace_frames = effect.format.frames_of(grace_ms);
        effect.joined = false;
        effect.session = next;
        effect.wait(block);

        return .stalled;
    }

    fn wait(effect: *Effect, block: *const Block) void {
        assert(session_running(effect.session));
        assert(effect.format.valid());

        const refused = @atomicLoad(u32, &effect.region.declined, .acquire);

        if (refused == effect.session) effect.grace_frames = 0;
        if (effect.grace_frames == 0) return effect.pass(block);

        const frames: u32 = @intCast(@divExact(block.output.len, effect.format.channels));

        @memset(block.output, 0);

        effect.grace_frames -|= frames;
        effect.quiet = true;
    }

    fn pass(effect: *Effect, block: *const Block) void {
        assert(block.output.len % effect.format.channels == 0);
        assert(effect.format.valid());

        const input = block.input orelse {
            @memset(block.output, 0);
            effect.quiet = true;

            return;
        };

        @memmove(block.output, input);

        if (effect.quiet) fade(block.output, effect.format.channels, .in);

        effect.quiet = false;
    }
};

pub const AttachError = error{
    EffectIdle,
    FormatRejected,
    VersionMismatch,
};

pub const Program = struct {
    format: Format,
    processed_write: u64,
    raw_read: u64,
    region: *Region,
    session: u32,

    pub fn attach(program: *Program, region: *Region, cushion_ms: u32) AttachError!void {
        assert(cushion_ms > 0);
        assert(@intFromPtr(region) % line_bytes == 0);

        const session = @atomicLoad(u32, &region.session, .acquire);
        const format = try format_of(region);

        if (!session_running(session)) return error.EffectIdle;

        const frames = format.frames_max + format.frames_of(cushion_ms);
        const cushion = @min(frames * format.channels, @divExact(ring_samples, 2));
        const processed_read = @atomicLoad(u64, &region.processed.read_index, .acquire);

        program.* = .{
            .format = format,
            .processed_write = processed_read +% cushion,
            .raw_read = @atomicLoad(u64, &region.raw.write_index, .acquire),
            .region = region,
            .session = session,
        };

        region.processed.silence_in(processed_read % ring_samples, cushion);

        _ = @cmpxchgStrong(u32, &region.declined, session, 0, .acq_rel, .acquire);

        @atomicStore(u64, &region.raw.read_index, program.raw_read, .release);
        @atomicStore(u64, &region.processed.write_index, program.processed_write, .release);
        @atomicStore(u32, &region.attachment, session, .release);

        assert(cushion % format.channels == 0);
    }

    pub fn detach(program: *Program) void {
        assert(session_running(program.session));
        assert(program.format.valid());

        const attachment = &program.region.attachment;

        _ = @cmpxchgStrong(u32, attachment, program.session, 0, .acq_rel, .acquire);

        program.* = undefined;
    }

    pub fn live(program: *const Program) bool {
        assert(session_running(program.session));
        assert(program.format.valid());

        return @atomicLoad(u32, &program.region.session, .acquire) == program.session;
    }

    pub fn latency_frames(program: *const Program) u32 {
        assert(session_running(program.session));
        assert(program.format.valid());

        const ring = &program.region.processed;
        const used = program.processed_write -% @atomicLoad(u64, &ring.read_index, .acquire);
        const count: u32 = @intCast(@min(used, ring_samples));
        const result = @divFloor(count, program.format.channels);

        assert(result * program.format.channels <= count);

        return result;
    }

    pub fn starved(program: *const Program) u32 {
        assert(session_running(program.session));
        assert(program.format.valid());

        return @atomicLoad(u32, &program.region.starved, .monotonic);
    }

    pub fn read(program: *Program, samples: []f32) u32 {
        assert(samples.len <= ring_samples);
        assert(program.format.valid());

        const channels = program.format.channels;
        const ring = &program.region.raw;
        const available = @atomicLoad(u64, &ring.write_index, .acquire) -% program.raw_read;

        if (available > ring_samples) return 0;

        const frames: u32 = @intCast(@divFloor(@min(available, samples.len), channels));
        const count = frames * channels;

        ring.copy_out(program.raw_read % ring_samples, samples[0..count]);

        program.raw_read +%= count;
        @atomicStore(u64, &ring.read_index, program.raw_read, .release);

        assert(count <= samples.len);

        return count;
    }

    pub fn write(program: *Program, samples: []const f32) u32 {
        assert(samples.len % program.format.channels == 0);
        assert(program.format.valid());

        const channels = program.format.channels;
        const ring = &program.region.processed;
        const used = program.processed_write -% @atomicLoad(u64, &ring.read_index, .acquire);

        if (used > ring_samples) return 0;

        const space = ring_samples - used;
        const frames: u32 = @intCast(@divFloor(@min(space, samples.len), channels));
        const count = frames * channels;

        ring.copy_in(program.processed_write % ring_samples, samples[0..count]);

        program.processed_write +%= count;
        @atomicStore(u64, &ring.write_index, program.processed_write, .release);

        assert(count <= samples.len);

        return count;
    }
};

const Fade = enum {
    in,
    out,
};

pub const channels_max: u32 = 8;
pub const grace_ms: u32 = 3000;
pub const rate_max: u32 = 384_000;
pub const rate_min: u32 = 8000;
pub const ring_samples: u32 = 1 << 17;
pub const stall_ms: u32 = 250;
pub const version: u32 = 1;
const block_samples_max: u32 = @divExact(ring_samples, 4);
const fade_frames: u32 = 64;
const line_bytes: u32 = 64;
const sample_max: f32 = 8;

comptime {
    assert(std.math.isPowerOfTwo(ring_samples));
    assert(grace_ms > stall_ms);
    assert(rate_min < rate_max);
    assert(@offsetOf(Region, "version") == 0);
    assert(@offsetOf(Region, "attachment") == line_bytes);
    assert(@offsetOf(Region, "raw") % line_bytes == 0);
    assert(@sizeOf(Ring) == ring_samples * @sizeOf(f32) + 2 * line_bytes);
}

pub fn decline(region: *Region) void {
    assert(@intFromPtr(region) % line_bytes == 0);
    assert(ring_samples > 0);

    const session = @atomicLoad(u32, &region.session, .acquire);

    @atomicStore(u32, &region.declined, session, .release);
}

pub fn format_of(region: *const Region) AttachError!Format {
    assert(@intFromPtr(region) % line_bytes == 0);
    assert(ring_samples > 0);

    if (@atomicLoad(u32, &region.version, .acquire) != version) return error.VersionMismatch;
    if (!running(region)) return error.EffectIdle;

    const format: Format = .{
        .channels = @atomicLoad(u32, &region.channels, .monotonic),
        .frames_max = @atomicLoad(u32, &region.frames_max, .monotonic),
        .rate = @atomicLoad(u32, &region.rate, .monotonic),
    };

    if (!format.valid()) return error.FormatRejected;

    return format;
}

pub fn running(region: *const Region) bool {
    assert(@intFromPtr(region) % line_bytes == 0);
    assert(ring_samples > 0);

    if (@atomicLoad(u32, &region.version, .acquire) != version) return false;

    return session_running(@atomicLoad(u32, &region.session, .acquire));
}

pub fn session_of(region: *const Region) u32 {
    assert(@intFromPtr(region) % line_bytes == 0);
    assert(ring_samples > 0);

    return @atomicLoad(u32, &region.session, .acquire);
}

fn fade(samples: []f32, channels: u32, direction: Fade) void {
    assert(channels > 0);
    assert(samples.len % channels == 0);

    const frames = @divExact(samples.len, channels);
    const length = @min(frames, fade_frames);

    for (0..length) |step| {
        const gain = @as(f32, @floatFromInt(step)) / @as(f32, @floatFromInt(length));

        const frame = switch (direction) {
            .in => step,
            .out => frames - 1 - step,
        };

        for (samples[frame * channels ..][0..channels]) |*sample| sample.* *= gain;
    }
}

fn sanitize(samples: []f32) void {
    assert(samples.len <= ring_samples);
    assert(sample_max > 1);

    for (samples) |*sample| {
        const plausible = @abs(sample.*) <= sample_max;

        sample.* = if (plausible) sample.* else 0;
    }
}

fn session_next(session: u32) u32 {
    const result = if (session % 2 == 0) session +% 1 else session +% 2;

    assert(session_running(result));
    assert(result != session);

    return result;
}

fn session_running(session: u32) bool {
    return session % 2 == 1;
}

const testing = std.testing;

const Bench = struct {
    effect: Effect,
    generated: u32,
    input: [bench_samples]f32,
    output: [bench_samples]f32,
    program: Program,
    region: Region align(line_bytes),
    scratch: [ring_samples]f32,

    fn create(format: *const Format, expected: bool) !*Bench {
        const bench = try testing.allocator.create(Bench);

        bench.generated = 0;
        bench.region = std.mem.zeroes(Region);
        bench.effect.lock(&bench.region, &.{ .expected = expected, .format = format.* });

        return bench;
    }

    fn step(bench: *Bench, frames: u32) Outcome {
        assert(frames > 0);
        assert(frames <= bench.effect.format.frames_max);

        const count = frames * bench.effect.format.channels;
        const input = bench.input[0..count];

        for (input) |*sample| {
            bench.generated += 1;
            sample.* = value_of(bench.generated);
        }

        return bench.effect.process(&.{ .input = input, .output = bench.output[0..count] });
    }

    fn play(bench: *Bench, frames: u32) !u32 {
        const quiet = bench.effect.quiet;
        const start = bench.effect.processed_read;

        try testing.expectEqual(Outcome.exchanged, bench.step(frames));

        const count: u32 = @intCast(bench.effect.processed_read - start);
        const exact = !quiet and !bench.effect.quiet;
        const output = bench.output[0 .. frames * bench.effect.format.channels];

        for (output[0..count], start..) |sample, position| {
            const expected = bench.answer_at(position);

            if (exact) {
                try testing.expectEqual(expected, sample);
            } else {
                try testing.expect(@abs(sample) <= @abs(expected));
                try testing.expect(sample * expected >= 0);
            }
        }

        for (output[count..]) |sample| try testing.expectEqual(@as(f32, 0), sample);

        const silent = frames - @divExact(count, bench.effect.format.channels);

        assert(silent <= frames);

        return silent;
    }

    fn answer_at(bench: *const Bench, position: u64) f32 {
        assert(position < bench.effect.processed_read);

        const format = bench.effect.format;
        const cushion = (format.frames_max + format.frames_of(bench_cushion_ms)) * format.channels;
        const result = if (position < cushion) 0 else -value_of(@intCast(position - cushion + 1));

        assert(result <= 0);

        return result;
    }

    fn answer(bench: *Bench) void {
        const count = bench.program.read(&bench.scratch);
        const samples = bench.scratch[0..count];

        for (samples) |*sample| sample.* = -sample.*;

        const written = bench.program.write(samples);

        assert(written == count);
    }
};

const bench_samples: u32 = 4096;
const bench_cushion_ms: u32 = 10;
const generated_span: u32 = 1 << 20;
const stereo: Format = .{ .channels = 2, .frames_max = 480, .rate = 48000 };

fn value_of(index: u32) f32 {
    assert(index > 0);

    return @as(f32, @floatFromInt(index % generated_span + 1)) / generated_span;
}

test "the program's answer reaches the output in order, one cushion after the input" {
    const bench = try Bench.create(&stereo, true);
    defer testing.allocator.destroy(bench);

    try bench.program.attach(&bench.region, bench_cushion_ms);

    const cushion_blocks = 2;

    for (0..200) |round| {
        try testing.expectEqual(Outcome.exchanged, bench.step(stereo.frames_max));

        bench.answer();

        const output = bench.output[0 .. stereo.frames_max * stereo.channels];

        if (round < cushion_blocks) {
            for (output) |sample| try testing.expectEqual(@as(f32, 0), sample);

            continue;
        }

        const first: u32 = @intCast((round - cushion_blocks) * output.len + 1);

        for (output, first..) |sample, index| {
            try testing.expectEqual(-value_of(@intCast(index)), sample);
        }
    }

    try testing.expectEqual(@as(u32, 0), bench.region.starved);
}

test "a late program costs silence, never a lost, repeated, or reordered sample" {
    for ([_]u64{ 1, 2, 3, 4, 5, 6, 7, 8 }) |seed| {
        const bench = try Bench.create(&stereo, true);
        defer testing.allocator.destroy(bench);

        var generator: std.Random.DefaultPrng = .init(seed);
        const random = generator.random();

        try bench.program.attach(&bench.region, bench_cushion_ms);

        const cushion = bench.program.latency_frames();
        var silent: u32 = 0;

        for (0..400) |_| {
            silent += try bench.play(random.intRangeAtMost(u32, 1, stereo.frames_max));

            if (random.boolean()) bench.answer();
        }

        bench.answer();

        try testing.expect(silent > 0);
        try testing.expectEqual(silent, bench.region.starved);
        try testing.expectEqual(cushion + silent, bench.program.latency_frames());
    }
}

test "a program that stops is dropped after a quarter second, then the voice returns" {
    const bench = try Bench.create(&stereo, true);
    defer testing.allocator.destroy(bench);

    try bench.program.attach(&bench.region, bench_cushion_ms);

    const blocks = for (0..100) |block| {
        if (bench.step(stereo.frames_max) == .stalled) break block;

        try testing.expect(bench.program.live());
    } else return error.TestUnexpectedResult;

    try testing.expect(!bench.program.live());
    try testing.expect(blocks * 10 >= stall_ms);
    try testing.expect(blocks * 10 <= stall_ms + 20);

    const samples = stereo.frames_max * stereo.channels;
    var quiet: u32 = 1;

    while (quiet < 1000) : (quiet += 1) {
        try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));

        if (bench.output[samples - 1] != 0) break;

        for (bench.output[0..samples]) |sample| try testing.expectEqual(@as(f32, 0), sample);
    }

    try testing.expectEqual(@divExact(grace_ms, 10), quiet);

    const edge = fade_frames * stereo.channels;

    try testing.expectEqualSlices(f32, bench.input[edge..samples], bench.output[edge..samples]);
}

test "a program that returns in time takes over again without the voice being heard" {
    const bench = try Bench.create(&stereo, true);
    defer testing.allocator.destroy(bench);

    try bench.program.attach(&bench.region, bench_cushion_ms);

    for (0..100) |_| {
        if (bench.step(stereo.frames_max) == .stalled) break;
    } else return error.TestUnexpectedResult;

    for (0..20) |_| {
        try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));

        for (bench.output[0..960]) |sample| try testing.expectEqual(@as(f32, 0), sample);
    }

    try bench.program.attach(&bench.region, bench_cushion_ms);

    for (0..50) |_| {
        try testing.expectEqual(Outcome.exchanged, bench.step(stereo.frames_max));

        bench.answer();

        for (bench.output[0..960]) |sample| try testing.expect(sample <= 0);
    }
}

test "without rigby, or once rigby declines, the voice passes untouched" {
    const bench = try Bench.create(&stereo, false);
    defer testing.allocator.destroy(bench);

    try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));
    try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));
    try testing.expectEqualSlices(f32, bench.input[0..960], bench.output[0..960]);

    try bench.program.attach(&bench.region, bench_cushion_ms);
    try testing.expectEqual(Outcome.exchanged, bench.step(stereo.frames_max));

    decline(&bench.region);
    bench.program.detach();

    try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));
    try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));
    try testing.expectEqualSlices(f32, bench.input[0..960], bench.output[0..960]);

    bench.effect.unlock();
    bench.effect.lock(&bench.region, &.{ .expected = true, .format = stereo });

    try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));
    try testing.expectEqual(@as(f32, 0), bench.output[959]);

    decline(&bench.region);

    try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));
    try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));
    try testing.expectEqualSlices(f32, bench.input[0..960], bench.output[0..960]);

    try bench.program.attach(&bench.region, bench_cushion_ms);
    try testing.expectEqual(Outcome.exchanged, bench.step(stereo.frames_max));

    bench.program.detach();

    try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));
    try testing.expectEqual(@as(f32, 0), bench.output[959]);
}

test "a program that detaches without declining leaves silence until it returns" {
    const bench = try Bench.create(&stereo, false);
    defer testing.allocator.destroy(bench);

    try bench.program.attach(&bench.region, bench_cushion_ms);
    try testing.expectEqual(Outcome.exchanged, bench.step(stereo.frames_max));

    bench.program.detach();

    for (0..@divExact(grace_ms, 10)) |_| {
        try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));

        for (bench.output[0..960]) |sample| try testing.expectEqual(@as(f32, 0), sample);
    }

    try testing.expectEqual(Outcome.idle, bench.step(stereo.frames_max));
    try testing.expect(bench.output[959] != 0);

    try bench.program.attach(&bench.region, bench_cushion_ms);
    try testing.expectEqual(Outcome.exchanged, bench.step(stereo.frames_max));
}

test "a silent block reaches the program as zeros" {
    const bench = try Bench.create(&stereo, true);
    defer testing.allocator.destroy(bench);

    try bench.program.attach(&bench.region, bench_cushion_ms);

    _ = bench.step(stereo.frames_max);

    const block: Block = .{ .input = null, .output = bench.output[0..960] };

    try testing.expectEqual(Outcome.exchanged, bench.effect.process(&block));
    try testing.expectEqual(@as(u32, 1920), bench.program.read(&bench.scratch));
    try testing.expectEqual(value_of(960), bench.scratch[959]);

    for (bench.scratch[960..1920]) |sample| try testing.expectEqual(@as(f32, 0), sample);
}

test "each recording is a new session, and an old attachment does not carry into it" {
    const mono: Format = .{ .channels = 1, .frames_max = 441, .rate = 44100 };
    const bench = try Bench.create(&stereo, true);
    defer testing.allocator.destroy(bench);

    try testing.expect(running(&bench.region));
    try bench.program.attach(&bench.region, bench_cushion_ms);

    bench.effect.unlock();

    try testing.expect(!running(&bench.region));
    try testing.expect(!bench.program.live());

    const again = bench.program.attach(&bench.region, bench_cushion_ms);

    try testing.expectError(error.EffectIdle, again);

    bench.effect.lock(&bench.region, &.{ .expected = true, .format = mono });

    try testing.expect(!bench.effect.attached());
    try bench.program.attach(&bench.region, bench_cushion_ms);
    try testing.expect(bench.effect.attached());
    try testing.expectEqual(mono, bench.program.format);

    const second = bench.program.session;

    bench.effect.lock(&bench.region, &.{ .expected = true, .format = mono });

    try testing.expect(bench.effect.session != second);
    try testing.expect(!bench.program.live());

    bench.region.version = version + 1;

    try testing.expect(!running(&bench.region));

    try testing.expectError(
        error.VersionMismatch,
        bench.program.attach(&bench.region, bench_cushion_ms),
    );
}

test "nothing written into the region can harm the effect or put noise beyond the limit" {
    var generator: std.Random.DefaultPrng = .init(0x5eed);
    const random = generator.random();

    const bench = try Bench.create(&stereo, true);
    defer testing.allocator.destroy(bench);

    for (0..3000) |_| {
        const region = &bench.region;
        const wild = random.int(u64);

        switch (random.uintLessThan(u32, 8)) {
            0 => region.attachment = random.int(u32),
            1 => region.attachment = bench.effect.session,
            2 => region.raw.read_index = wild,
            3 => region.processed.write_index = wild,
            4 => region.processed.write_index = bench.effect.processed_read +% wild % 4096,
            5 => region.session = random.int(u32),
            6 => region.declined = bench.effect.session,
            else => {
                const start = random.uintLessThan(u32, ring_samples - 64);

                random.bytes(std.mem.sliceAsBytes(region.processed.samples[start..][0..64]));
            },
        }

        _ = bench.step(random.intRangeAtMost(u32, 1, stereo.frames_max));

        for (bench.output[0..960]) |sample| try testing.expect(@abs(sample) <= sample_max);
    }
}

const Race = struct {
    bench: *Bench,
    finished: std.atomic.Value(bool),

    fn run(race: *Race) void {
        assert(race.bench.effect.format.valid());

        for (0..1 << 40) |_| {
            if (race.finished.load(.acquire)) return;

            race.bench.answer();
            std.atomic.spinLoopHint();
        }

        unreachable;
    }
};

test "the two sides keep every sample in order while they run on two threads" {
    const bench = try Bench.create(&stereo, true);
    defer testing.allocator.destroy(bench);

    try bench.program.attach(&bench.region, bench_cushion_ms);

    var race: Race = .{ .bench = bench, .finished = .init(false) };
    const config: std.Thread.SpawnConfig = .{ .allocator = null, .stack_size = 512 * 1024 };
    const thread = try std.Thread.spawn(config, Race.run, .{&race});
    defer thread.join();
    defer race.finished.store(true, .release);

    var blocks: u32 = 0;

    while (blocks < 4000) : (blocks += 1) {
        const written = &bench.region.processed.write_index;
        var spins: u32 = 0;

        while (@atomicLoad(u64, written, .acquire) == bench.effect.processed_read) {
            if (spins == 1_000_000_000) return error.TestUnexpectedResult;

            spins += 1;
            std.atomic.spinLoopHint();
        }

        _ = try bench.play(@divExact(stereo.frames_max, 4));
    }

    try testing.expect(blocks > 100);
}
