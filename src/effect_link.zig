const std = @import("std");

const audio = @import("audio.zig");
const duplex = @import("duplex.zig");

const assert = std.debug.assert;
const rate_converter = audio.rate_converter;

const Capture = rate_converter.RateConverterType(1);
const Render = rate_converter.RateConverterType(render_channels);

capture: Capture,
converted: [render_channels * chunk_effect_frames_max]f32,
cushion_frames: u32,
direction: Direction,
excess_frames: u32,
mapped: [duplex.channels_max * chunk_effect_frames_max]f32,
mono: [raw_samples_max]f32,
program: duplex.Program,
raw: [raw_samples_max]f32,
render: Render,
shortened: [render_channels * chunk_frames]f32,
starved: u32,
window: Window,

const EffectLink = @This();

pub const Direction = enum {
    capture,
    render,
};

const Spread = struct {
    channels: u32,
    direction: Direction,
};

const Window = struct {
    frames: u32,
    margin_min: u32,

    const empty: Window = .{ .frames = 0, .margin_min = std.math.maxInt(u32) };
};

pub const rate: u32 = 48000;
pub const render_channels: u32 = 2;
const chunk_effect_frames_max: u32 = chunk_frames * @divExact(rate_converter.rate_max, rate) + 1;
const chunk_frames: u32 = 480;
const cushion_ms: u32 = 10;
const cushion_ms_max: u32 = 100;
const cushion_uneven_ms: u32 = 10;
const raw_samples_max: u32 = 16384;
const slack_ms: u32 = 5;
const window_frames: u32 = @divExact(rate, std.time.ms_per_s) * window_ms;
const window_ms: u32 = 3000;

comptime {
    assert(duplex.rate_max == rate_converter.rate_max);
    assert(duplex.rate_min == rate_converter.rate_min);
    assert(cushion_ms + cushion_uneven_ms < cushion_ms_max);
    assert(cushion_ms_max < duplex.stall_ms);
}

pub fn attach(
    link: *EffectLink,
    region: *duplex.Region,
    direction: Direction,
) duplex.AttachError!void {
    assert(cushion_ms > 0);
    assert(window_ms > cushion_ms_max);

    const format = try duplex.format_of(region);
    const captured: rate_converter.Rates = .{ .input = format.rate, .output = rate };
    const rendered: rate_converter.Rates = .{ .input = rate, .output = format.rate };

    if (!captured.supported()) return error.FormatRejected;
    if (!rendered.supported()) return error.FormatRejected;

    try link.program.attach(region, cushion_ms_of(&format));
    errdefer link.program.detach();

    if (!std.meta.eql(format, link.program.format)) return error.EffectIdle;

    link.capture.init(captured);
    link.cushion_frames = link.cushion_base();
    link.direction = direction;
    link.excess_frames = 0;
    link.render.init(rendered);
    link.starved = link.program.starved();
    link.window = .empty;
}

pub fn detach(link: *EffectLink) void {
    assert(link.program.format.valid());
    assert(link.cushion_frames >= link.cushion_base());

    link.program.detach();
}

pub fn live(link: *const EffectLink) bool {
    assert(link.program.format.valid());
    assert(link.cushion_frames >= link.cushion_base());

    return link.program.live();
}

pub fn delay_ms(link: *const EffectLink) u32 {
    const format = link.program.format;
    const frames: u64 = link.program.latency_frames();

    assert(format.valid());
    assert(frames <= duplex.ring_samples);

    return @intCast(@divFloor(frames * std.time.ms_per_s, format.rate));
}

pub fn read(link: *EffectLink, samples: []f32) u32 {
    assert(samples.len > 0);
    assert(link.program.format.valid());

    const format = link.program.format;
    const wanted: u32 = @intCast(@min(samples.len, raw_samples_max));
    const direct = format.rate == rate;
    const convertible = if (direct) wanted else link.capture.input_frames_max(wanted);
    const frames_max = @min(convertible, @divFloor(raw_samples_max, format.channels));
    const count = link.program.read(link.raw[0 .. frames_max * format.channels]);
    const frames = @divExact(count, format.channels);

    if (frames == 0) return 0;

    const mono = link.mono[0..frames];

    mix_down(link.raw[0..count], format.channels, mono);

    if (!direct) return link.capture.convert(mono, samples);

    @memcpy(samples[0..frames], mono);

    assert(frames <= wanted);

    return frames;
}

pub fn write(link: *EffectLink, samples: []const f32) void {
    assert(samples.len % render_channels == 0);
    assert(link.program.format.valid());

    link.margin_track(@intCast(@divExact(samples.len, render_channels)));

    var taken: usize = 0;

    while (taken < samples.len) {
        const count = @min(samples.len - taken, link.shortened.len);

        link.chunk_write(link.chunk_shorten(samples[taken..][0..count]));

        taken += count;
    }

    assert(taken == samples.len);
}

fn cushion_base(link: *const EffectLink) u32 {
    const format = link.program.format;

    assert(format.valid());
    assert(cushion_ms > 0);

    return format.frames_of(cushion_ms_of(&format));
}

fn cushion_ms_of(format: *const duplex.Format) u32 {
    assert(format.valid());
    assert(cushion_uneven_ms > 0);

    const even = format.rate == rate and format.frames_max % chunk_frames == 0;
    const result = if (even) cushion_ms else cushion_ms + cushion_uneven_ms;

    assert(result < cushion_ms_max);

    return result;
}

fn margin_track(link: *EffectLink, frames: u32) void {
    const base = link.cushion_base();
    const format = link.program.format;
    const starved = link.program.starved();

    assert(frames <= duplex.ring_samples);
    assert(link.cushion_frames >= base);
    assert(format.valid());

    if (starved != link.starved) {
        const missing = starved -% link.starved;
        const limit = format.frames_of(cushion_ms_max);

        link.cushion_frames = @min(link.cushion_frames +| missing, limit);
        link.excess_frames = 0;
        link.starved = starved;
        link.window = .empty;

        return;
    }

    link.window.frames += frames;
    link.window.margin_min = @min(link.window.margin_min, link.program.latency_frames());

    if (link.window.frames < window_frames) return;

    const limit = link.cushion_frames + format.frames_of(slack_ms);
    const excess: u64 = if (link.window.margin_min > limit)
        link.window.margin_min - link.cushion_frames
    else
        0;

    link.excess_frames = @intCast(@divFloor(excess * rate, format.rate));
    link.window = .empty;

    const raised = link.cushion_frames - base;

    link.cushion_frames -= @min(raised, @divFloor(raised, 4) + format.frames_of(1));
}

fn chunk_shorten(link: *EffectLink, chunk: []const f32) []const f32 {
    assert(chunk.len > 0);
    assert(chunk.len <= link.shortened.len);

    const frames: u32 = @intCast(@divExact(chunk.len, render_channels));
    const removed = @min(link.excess_frames, frames / 4);

    if (removed == 0) return chunk;

    const kept = frames - removed;
    const shift = removed * render_channels;

    for (0..kept) |frame| {
        const later = @as(f32, @floatFromInt(frame)) / @as(f32, @floatFromInt(kept));

        for (0..render_channels) |channel| {
            const index = frame * render_channels + channel;

            link.shortened[index] = (1 - later) * chunk[index] + later * chunk[index + shift];
        }
    }

    link.excess_frames -= removed;

    return link.shortened[0 .. kept * render_channels];
}

fn chunk_write(link: *EffectLink, chunk: []const f32) void {
    assert(chunk.len <= link.shortened.len);
    assert(chunk.len % render_channels == 0);

    const format = link.program.format;

    const stereo = if (format.rate == rate) chunk else converted: {
        const frames = link.render.convert(chunk, &link.converted);

        break :converted link.converted[0 .. frames * render_channels];
    };

    const frames = @divExact(stereo.len, render_channels);
    const mapped = link.mapped[0 .. frames * format.channels];

    spread(stereo, mapped, .{ .channels = format.channels, .direction = link.direction });

    _ = link.program.write(mapped);
}

fn mix_down(samples: []const f32, channels: u32, mono: []f32) void {
    assert(channels > 0);
    assert(samples.len == mono.len * channels);

    const gain = 1 / @as(f32, @floatFromInt(channels));

    for (mono, 0..) |*sample, frame| {
        var sum: f32 = 0;

        for (samples[frame * channels ..][0..channels]) |value| sum += value;

        sample.* = sum * gain;
    }
}

fn spread(stereo: []const f32, samples: []f32, options: Spread) void {
    const channels = options.channels;

    assert(channels > 0);
    assert(samples.len * render_channels == stereo.len * channels);

    for (0..@divExact(stereo.len, render_channels)) |frame| {
        const left = stereo[frame * render_channels];
        const right = stereo[frame * render_channels + 1];
        const target = samples[frame * channels ..][0..channels];
        const pair = channels == 2 or (channels > 2 and options.direction == .render);

        if (pair) {
            target[0] = left;
            target[1] = right;
            @memset(target[2..], 0);
        } else {
            @memset(target, (left + right) / 2);
        }
    }
}

const testing = std.testing;

const Bench = struct {
    chain: [render_channels * chunk_frames]f32,
    chain_frames: u32,
    effect: duplex.Effect,
    input: [duplex.channels_max * bench_frames_max]f32,
    link: EffectLink,
    output: [duplex.channels_max * bench_frames_max]f32,
    position: u32,
    region: duplex.Region align(64),
    tone: []f32,

    fn create(format: *const duplex.Format, direction: Direction) !*Bench {
        const bench = try testing.allocator.create(Bench);
        errdefer testing.allocator.destroy(bench);

        bench.tone = try testing.allocator.alloc(f32, format.rate);
        errdefer testing.allocator.free(bench.tone);

        tone_fill(bench.tone);

        bench.chain_frames = 0;
        bench.position = 0;
        bench.region = std.mem.zeroes(duplex.Region);
        bench.effect.lock(&bench.region, &.{ .expected = true, .format = format.* });

        try bench.link.attach(&bench.region, direction);

        return bench;
    }

    fn destroy(bench: *Bench) void {
        testing.allocator.free(bench.tone);
        testing.allocator.destroy(bench);
    }

    fn step(bench: *Bench) !void {
        const format = bench.effect.format;
        const count = format.frames_max * format.channels;

        for (0..format.frames_max) |_| {
            const frame = bench.position % format.frames_max;
            const value = bench.tone[bench.position % format.rate];

            @memset(bench.input[frame * format.channels ..][0..format.channels], value);

            bench.position += 1;
        }

        const block: duplex.Block = .{
            .input = bench.input[0..count],
            .output = bench.output[0..count],
        };

        try testing.expectEqual(duplex.Outcome.exchanged, bench.effect.process(&block));
    }

    fn answer(bench: *Bench) void {
        var scratch: [4 * chunk_frames]f32 = undefined;

        for (0..64) |_| {
            const count = bench.link.read(&scratch);

            if (count == 0) break;

            for (scratch[0..count]) |sample| {
                bench.chain[bench.chain_frames * render_channels] = sample;
                bench.chain[bench.chain_frames * render_channels + 1] = sample;
                bench.chain_frames += 1;

                if (bench.chain_frames < chunk_frames) continue;

                bench.link.write(&bench.chain);
                bench.chain_frames = 0;
            }
        }
    }

    fn delay_measure(bench: *Bench) !f64 {
        const format = bench.effect.format;
        const start = bench.position - format.frames_max;
        var best: f32 = std.math.inf(f32);
        var delay: u32 = 0;

        for (0..format.rate / 4) |candidate| {
            var worst: f32 = 0;

            for (0..format.frames_max) |frame| {
                const expected = bench.tone[(start + frame - candidate) % format.rate];

                worst = @max(worst, @abs(expected - bench.output[frame * format.channels]));

                if (worst >= best) break;
            }

            if (worst >= best) continue;

            best = worst;
            delay = @intCast(candidate);
        }

        try testing.expect(best < 0.02);

        return milliseconds_of(.{ .count = delay, .rate = format.rate });
    }
};

const bench_frames_max: u32 = 3840;

const bench_formats = [_]duplex.Format{
    .{ .channels = 1, .frames_max = 80, .rate = 8000 },
    .{ .channels = 1, .frames_max = 160, .rate = 16000 },
    .{ .channels = 2, .frames_max = 441, .rate = 44100 },
    .{ .channels = 1, .frames_max = 480, .rate = 48000 },
    .{ .channels = 2, .frames_max = 480, .rate = 48000 },
    .{ .channels = 4, .frames_max = 480, .rate = 48000 },
    .{ .channels = 8, .frames_max = 480, .rate = 48000 },
    .{ .channels = 2, .frames_max = 960, .rate = 96000 },
    .{ .channels = 2, .frames_max = 1920, .rate = 192000 },
};

const Frames = struct {
    count: u32,
    rate: u32,
};

fn milliseconds_of(frames: Frames) f64 {
    assert(frames.rate > 0);
    assert(frames.count <= frames.rate);

    const count: f64 = @floatFromInt(frames.count);
    const frames_per_second: f64 = @floatFromInt(frames.rate);
    const result = count * std.time.ms_per_s / frames_per_second;

    assert(result >= 0);

    return result;
}

fn tone_fill(tone: []f32) void {
    assert(tone.len >= duplex.rate_min);

    for (tone, 0..) |*sample, index| {
        const turns = @as(f64, @floatFromInt(index)) / @as(f64, @floatFromInt(tone.len));
        var sum: f64 = 0;

        for ([_]f64{ 45, 113, 317 }) |frequency| sum += @sin(2 * std.math.pi * frequency * turns);

        sample.* = @floatCast(0.2 * sum);
    }
}

test "a voice makes the round trip at each format without a gap, as late as designed" {
    for (bench_formats) |format| {
        const bench = try Bench.create(&format, .capture);
        defer bench.destroy();

        for (0..300) |_| {
            try bench.step();
            bench.answer();
        }

        const delay = try bench.delay_measure();
        const direct = format.rate == rate;
        const taps: Frames = .{ .count = 96, .rate = @min(format.rate, rate) };
        const designed: f64 = if (direct) 20 else 30 + milliseconds_of(taps);

        try testing.expect(delay > designed - 0.5);
        try testing.expect(delay < designed + 0.5);
        try testing.expectEqual(@as(u32, 0), bench.link.program.starved());
    }
}

test "the delay a stall adds is worked off again, and the voice stays intact" {
    for ([_]duplex.Format{
        .{ .channels = 1, .frames_max = 160, .rate = 16000 },
        .{ .channels = 2, .frames_max = 441, .rate = 44100 },
        .{ .channels = 2, .frames_max = 480, .rate = 48000 },
    }) |format| {
        const bench = try Bench.create(&format, .capture);
        defer bench.destroy();

        for (0..100) |_| {
            try bench.step();
            bench.answer();
        }

        const before = try bench.delay_measure();

        for (0..15) |_| try bench.step();

        for (0..50) |_| {
            bench.answer();
            try bench.step();
        }

        const during = try bench.delay_measure();

        for (0..4500) |_| {
            bench.answer();
            try bench.step();
        }

        const after = try bench.delay_measure();

        try testing.expect(during > before + 50);
        try testing.expect(after < before + 2 * slack_ms + 1);
        try testing.expect(bench.link.live());
    }
}

test "a rigby that is often a little late settles without further gaps" {
    const format: duplex.Format = .{ .channels = 2, .frames_max = 480, .rate = 48000 };
    const bench = try Bench.create(&format, .capture);
    defer bench.destroy();

    var generator: std.Random.DefaultPrng = .init(0x1a7e);
    const random = generator.random();
    var gaps_early: u32 = 0;

    for (0..60) |round| {
        for (0..100) |_| {
            const late = random.uintLessThan(u32, 5);

            for (0..late) |_| try bench.step();

            bench.answer();
        }

        if (round == 29) gaps_early = bench.link.program.starved();
    }

    const gaps_late = bench.link.program.starved() - gaps_early;

    try testing.expect(gaps_early > 0);
    try testing.expect(gaps_late < gaps_early);
    try testing.expect(bench.link.delay_ms() < cushion_ms_max + 60);
}

test "a microphone gets the voice on each channel, and a speaker only on the first two" {
    const stereo = [_]f32{ 0.5, 0.25, -0.5, 0.75 };
    var one: [2]f32 = undefined;
    var two: [4]f32 = undefined;
    var four: [8]f32 = undefined;

    spread(&stereo, &one, .{ .channels = 1, .direction = .capture });
    try testing.expectEqualSlices(f32, &.{ 0.375, 0.125 }, &one);

    spread(&stereo, &two, .{ .channels = 2, .direction = .capture });
    try testing.expectEqualSlices(f32, &stereo, &two);

    spread(&stereo, &four, .{ .channels = 4, .direction = .capture });
    try testing.expectEqualSlices(f32, &@as([4]f32, @splat(0.375)), four[0..4]);
    try testing.expectEqualSlices(f32, &@as([4]f32, @splat(0.125)), four[4..]);

    spread(&stereo, &four, .{ .channels = 4, .direction = .render });
    try testing.expectEqualSlices(f32, &.{ 0.5, 0.25, 0, 0, -0.5, 0.75, 0, 0 }, &four);

    var mono: [2]f32 = undefined;

    mix_down(&four, 4, &mono);
    try testing.expectEqualSlices(f32, &.{ 0.1875, 0.0625 }, &mono);
}

test "a format rigby cannot convert is refused, and the effect keeps passing the voice" {
    const format: duplex.Format = .{ .channels = 1, .frames_max = 480, .rate = 47999 };
    const region = try testing.allocator.create([1]duplex.Region);
    defer testing.allocator.destroy(region);

    region[0] = std.mem.zeroes(duplex.Region);

    const link = try testing.allocator.create(EffectLink);
    defer testing.allocator.destroy(link);

    var effect: duplex.Effect = undefined;

    effect.lock(&region[0], &.{ .expected = false, .format = format });

    try testing.expectError(error.FormatRejected, link.attach(&region[0], .capture));
    try testing.expect(!effect.attached());
}
