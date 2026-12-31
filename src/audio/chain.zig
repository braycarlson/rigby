const std = @import("std");

const Tune = @import("melos").Tune;

const Meter = @import("meter.zig");
const Resampler = @import("resampler.zig");
const Splitter = @import("splitter.zig");
const Strip = @import("strip.zig");
const Voice = @import("voice.zig");

const assert = std.debug.assert;

pub const Counters = struct {
    frames_dropped: u64,
    frames_processed: u64,
    reference_samples_dropped: u64,
    reference_samples_missing: u64,
};

pub const Options = struct {
    conversion: bool,
    denoise: bool,
    echo_cancellation: bool,
    strength_percent: u7,
    strip: Strip.Controls,
    tune: Tune.Controls,
    voice: Voice.Controls,
    voice_isolation: bool,
};

pub const channels: u32 = 2;
pub const frame_samples: u32 = Voice.frame_samples;
pub const output_frames_max: u32 = 4;
pub const output_samples_max: u32 = output_frames_max * stereo_samples;
pub const reference_samples_max: u32 = 16 * frame_samples;
pub const strength_percent_max: u7 = 100;
const stereo_samples: u32 = channels * frame_samples;
const wideband_samples: u32 = Resampler.wideband_samples;

comptime {
    assert(output_frames_max >= 2);
    assert(channels == Meter.channels_max);
    assert(frame_samples == 480);
    assert(Strip.frame_samples == frame_samples);
    assert(Tune.frame_samples == frame_samples);
    assert(Resampler.fullband_samples == frame_samples);
}

pub fn ChainType(comptime Backend: type) type {
    const Canceller = Backend.Canceller;
    const Converter = Backend.Converter;
    const Denoiser = Backend.Denoiser;
    const Isolator = Backend.Isolator;

    comptime assert(@hasDecl(Canceller, "latency_samples"));
    comptime assert(@hasDecl(Canceller, "ready"));
    comptime assert(Canceller.frame_samples == wideband_samples);
    comptime assert(@hasDecl(Isolator, "latency_samples"));
    comptime assert(@hasDecl(Isolator, "ready"));
    comptime assert(Isolator.frame_samples == wideband_samples);
    comptime assert(Canceller.latency_samples + Isolator.latency_samples <= Splitter.latency_max);
    comptime assert(Canceller.latency_samples > 0);
    comptime assert(@hasDecl(Converter, "deinit"));
    comptime assert(@hasDecl(Converter, "process"));
    comptime assert(@hasDecl(Converter, "restart"));
    comptime assert(@hasDecl(Converter, "setup"));
    comptime assert(@hasDecl(Converter, "want"));
    comptime assert(Converter.frame_samples == frame_samples);
    comptime assert(Isolator.latency_samples > 0);
    comptime assert(@hasDecl(Denoiser, "close"));
    comptime assert(@hasDecl(Denoiser, "process"));
    comptime assert(@hasDecl(Denoiser, "reset"));
    comptime assert(@hasDecl(Denoiser, "setup"));
    comptime assert(Denoiser.frame_size == frame_samples);

    return struct {
        canceller: Canceller,
        cleaned: [wideband_samples]f32,
        conversion: bool,
        converter: Converter,
        counters: Counters,
        decimator: Resampler,
        denoise: bool,
        denoiser: Denoiser,
        dry: f32,
        echo_cancellation: bool,
        echo_running: bool,
        input: [frame_samples]f32,
        input_count: u32,
        isolated: [wideband_samples]f32,
        isolation_running: bool,
        isolator: Isolator,
        merged: [frame_samples]f32,
        meter: Meter,
        opened: bool,
        output: [output_samples_max]f32,
        output_count: u32,
        reference: Reference,
        reference_open: bool,
        splitter: Splitter,
        splitter_latency: u32,
        strip: Strip,
        tune: Tune,
        voice: Voice,
        voice_isolation: bool,

        const Chain = @This();

        pub const Parts = struct {
            canceller: Canceller,
            converter: Converter,
            denoiser: Denoiser,
            isolator: Isolator,
        };

        const Section = struct {
            echo: bool,
            isolation: bool,
        };

        pub fn init(chain: *Chain, options: Options, parts: Parts) void {
            assert(options.strength_percent <= strength_percent_max);
            assert(options.strip.valid());
            assert(options.tune.valid());
            assert(options.voice.valid());
            assert(output_samples_max % stereo_samples == 0);
            assert(!parts.canceller.ready());
            assert(!parts.isolator.ready());

            chain.canceller = parts.canceller;
            chain.conversion = options.conversion;
            chain.converter = parts.converter;

            chain.counters = .{
                .frames_dropped = 0,
                .frames_processed = 0,
                .reference_samples_dropped = 0,
                .reference_samples_missing = 0,
            };

            chain.denoise = options.denoise;
            chain.denoiser = parts.denoiser;
            chain.denoiser.reset();
            chain.dry = dry_of(options.strength_percent);
            chain.echo_cancellation = options.echo_cancellation;
            chain.echo_running = false;
            chain.input_count = 0;
            chain.isolation_running = false;
            chain.isolator = parts.isolator;
            chain.meter.init();
            chain.opened = false;
            chain.output_count = 0;
            chain.reference.clear();
            chain.reference_open = false;
            chain.splitter_latency = 0;
            chain.strip.init(options.strip);
            chain.tune.init(&options.tune);
            chain.voice.init(options.voice);
            chain.voice_isolation = options.voice_isolation;

            if (options.conversion) {
                chain.converter.setup();
                chain.converter.want(true);
            }

            assert(chain.pending().len == 0);
        }

        pub fn deinit(chain: *Chain) void {
            assert(!chain.opened);
            assert(chain.input_count < frame_samples);

            chain.converter.deinit();
        }

        pub fn open(chain: *Chain) void {
            assert(!chain.opened);
            assert(chain.input_count < frame_samples);

            if (chain.denoise) chain.denoiser.setup();
            if (chain.echo_cancellation) chain.canceller.setup();
            if (chain.voice_isolation) chain.isolator.setup();

            chain.opened = true;
            chain.reset();

            assert(chain.opened);
        }

        pub fn close(chain: *Chain) void {
            assert(chain.opened);
            assert(chain.input_count < frame_samples);

            if (chain.denoise) chain.denoiser.close();
            if (chain.echo_cancellation) chain.canceller.close();
            if (chain.voice_isolation) chain.isolator.close();

            chain.opened = false;
            chain.reference_open = false;
        }

        pub fn configure(chain: *Chain, options: Options) void {
            assert(options.strength_percent <= strength_percent_max);
            assert(options.strip.valid());
            assert(options.tune.valid());
            assert(options.voice.valid());
            assert(chain.input_count < frame_samples);
            assert(chain.output_count <= output_samples_max);

            if (chain.opened) chain.denoise_switch(options.denoise);
            if (chain.opened) chain.canceller_switch(options.echo_cancellation);
            if (chain.opened) chain.isolator_switch(options.voice_isolation);

            chain.denoise = options.denoise;
            chain.dry = dry_of(options.strength_percent);
            chain.echo_cancellation = options.echo_cancellation;
            chain.strip.configure(options.strip);
            chain.tune.configure(&options.tune);
            chain.voice.configure(options.voice);
            chain.voice_isolation = options.voice_isolation;

            if (chain.conversion != options.conversion) chain.conversion_switch(options.conversion);

            assert(chain.conversion == options.conversion);
            assert(chain.tune.controls == options.tune);
            assert(chain.voice.controls == options.voice);
        }

        fn conversion_switch(chain: *Chain, conversion: bool) void {
            assert(chain.conversion != conversion);
            assert(chain.input_count < frame_samples);

            if (conversion) chain.converter.setup();

            chain.converter.want(conversion);

            if (conversion) chain.converter.restart();

            chain.voice.init(chain.voice.controls);
            chain.conversion = conversion;
        }

        pub fn denoiser_reload(chain: *Chain) void {
            assert(chain.input_count < frame_samples);
            assert(chain.output_count <= output_samples_max);

            if (!chain.opened) return;
            if (!chain.denoise) return;

            chain.denoiser.close();
            chain.denoiser.setup();
            chain.denoiser.reset();
        }

        pub fn canceller_reload(chain: *Chain) void {
            assert(chain.input_count < frame_samples);
            assert(chain.output_count <= output_samples_max);

            if (!chain.opened) return;
            if (!chain.echo_cancellation) return;

            chain.canceller.close();
            chain.canceller.setup();
            chain.echo_running = false;
        }

        pub fn isolator_reload(chain: *Chain) void {
            assert(chain.input_count < frame_samples);
            assert(chain.output_count <= output_samples_max);

            if (!chain.opened) return;
            if (!chain.voice_isolation) return;

            chain.isolator.close();
            chain.isolator.setup();
            chain.isolation_running = false;
        }

        fn denoise_switch(chain: *Chain, denoise: bool) void {
            assert(chain.opened);
            assert(chain.input_count < frame_samples);

            if (denoise == chain.denoise) return;

            if (denoise) {
                chain.denoiser.setup();
                chain.denoiser.reset();
            } else {
                chain.denoiser.close();
            }
        }

        fn canceller_switch(chain: *Chain, echo_cancellation: bool) void {
            assert(chain.opened);
            assert(chain.input_count < frame_samples);

            if (echo_cancellation == chain.echo_cancellation) return;

            if (echo_cancellation) {
                chain.canceller.setup();
            } else {
                chain.canceller.close();
            }

            chain.echo_running = false;
        }

        fn isolator_switch(chain: *Chain, voice_isolation: bool) void {
            assert(chain.opened);
            assert(chain.input_count < frame_samples);

            if (voice_isolation == chain.voice_isolation) return;

            if (voice_isolation) {
                chain.isolator.setup();
            } else {
                chain.isolator.close();
            }

            chain.isolation_running = false;
        }

        pub fn echo_ready(chain: *const Chain) bool {
            assert(chain.input_count <= frame_samples);
            assert(chain.output_count <= output_samples_max);

            if (!chain.opened) return false;
            if (!chain.echo_cancellation) return false;

            return chain.canceller.ready();
        }

        fn isolation_ready(chain: *const Chain) bool {
            assert(chain.input_count <= frame_samples);
            assert(chain.output_count <= output_samples_max);

            if (!chain.opened) return false;
            if (!chain.voice_isolation) return false;

            return chain.isolator.ready();
        }

        pub fn reference_start(chain: *Chain) void {
            assert(chain.opened);
            assert(!chain.reference_open);

            chain.reference.clear();
            chain.reference_open = true;
            chain.echo_running = false;

            assert(chain.reference.count == 0);
        }

        pub fn reference_stop(chain: *Chain) void {
            assert(chain.input_count < frame_samples);
            assert(chain.output_count <= output_samples_max);

            chain.reference_open = false;
            chain.reference.clear();
        }

        pub fn reference_push(chain: *Chain, samples: []const f32) void {
            assert(samples.len <= std.math.maxInt(u32));
            assert(chain.reference.count <= reference_samples_max);

            if (!chain.reference_open) return;

            chain.counters.reference_samples_dropped += chain.reference.push(samples);

            assert(chain.reference.count <= reference_samples_max);
        }

        pub fn reset(chain: *Chain) void {
            assert(chain.input_count < frame_samples);
            assert(chain.output_count <= output_samples_max);

            chain.denoiser.reset();
            chain.echo_running = false;
            chain.input_count = 0;
            chain.isolation_running = false;
            chain.meter.init();
            chain.output_count = 0;
            chain.reference.clear();
            chain.splitter_latency = 0;
            chain.strip.init(chain.strip.controls);

            const tune_controls = chain.tune.controls;

            chain.tune.init(&tune_controls);
            chain.voice.init(chain.voice.controls);
            chain.converter.restart();

            assert(chain.pending().len == 0);
        }

        pub fn push(chain: *Chain, samples: []const f32) void {
            assert(chain.input_count < frame_samples);
            assert(samples.len <= std.math.maxInt(u32));

            var offset: u32 = 0;
            const count: u32 = @intCast(samples.len);

            while (offset < count) {
                const room = frame_samples - chain.input_count;
                const taken = @min(room, count - offset);

                @memcpy(chain.input[chain.input_count..][0..taken], samples[offset..][0..taken]);
                chain.input_count += taken;
                offset += taken;

                if (chain.input_count == frame_samples) chain.frame_finish();
            }

            assert(offset == count);
            assert(chain.input_count < frame_samples);
        }

        pub fn pending(chain: *const Chain) []const f32 {
            assert(chain.output_count <= output_samples_max);

            return chain.output[0..chain.output_count];
        }

        pub fn consume(chain: *Chain, count: u32) void {
            assert(count <= chain.output_count);
            assert(count % channels == 0);

            const left = chain.output_count - count;
            const output = chain.output[0..chain.output_count];

            std.mem.copyForwards(f32, output[0..left], output[count..]);
            chain.output_count = left;

            assert(chain.output_count <= output_samples_max);
        }

        pub fn level(chain: *const Chain) f32 {
            const result = chain.meter.fraction();

            assert(result >= 0);
            assert(result <= 1);

            return result;
        }

        pub fn tune_status(chain: *const Chain) Tune.Status {
            const result = chain.tune.status;

            assert(result.padding == 0);
            assert(!result.active or chain.tune.running);

            return result;
        }

        fn frame_finish(chain: *Chain) void {
            assert(chain.input_count == frame_samples);
            assert(chain.output_count <= output_samples_max);

            if (chain.output_count + stereo_samples > output_samples_max) {
                chain.consume(chain.output_count + stereo_samples - output_samples_max);
                chain.counters.frames_dropped += 1;
            }

            assert(chain.output_count + stereo_samples <= output_samples_max);

            var mono: [frame_samples]f32 = undefined;
            var stereo: Tune.Stereo = undefined;
            const source = chain.section_apply();

            if (chain.denoise) {
                _ = chain.denoiser.process(source, &mono, chain.dry);
            } else {
                @memcpy(&mono, source);
            }

            if (chain.conversion) chain.converter.process(&mono);

            chain.tune.process(&mono, &stereo);

            if (!chain.conversion) chain.voice.process(&stereo);

            chain.strip.process(&stereo);

            const frame = chain.output[chain.output_count..][0..stereo_samples];

            interleave(&stereo, frame);
            chain.meter.update(frame, channels);
            chain.output_count += stereo_samples;
            chain.input_count = 0;
            chain.counters.frames_processed += 1;

            assert(chain.output_count <= output_samples_max);
            assert(chain.output_count % channels == 0);
        }

        fn section_apply(chain: *Chain) *const [frame_samples]f32 {
            assert(chain.input_count == frame_samples);
            assert(chain.reference.count <= reference_samples_max);

            const section: Section = .{
                .echo = chain.reference_open and chain.echo_ready(),
                .isolation = chain.isolation_ready(),
            };

            chain.section_prepare(section);

            if (chain.splitter_latency == 0) return &chain.input;

            var band: [wideband_samples]f32 = undefined;
            var current: *const [wideband_samples]f32 = &band;

            chain.splitter.split(&chain.input, &band);

            if (section.echo) {
                var far: [frame_samples]f32 = undefined;
                var far_band: [wideband_samples]f32 = undefined;

                chain.counters.reference_samples_missing += chain.reference.take(&far);
                chain.decimator.down(&far, &far_band);

                chain.canceller.process(
                    .{ .microphone = current, .reference = &far_band },
                    &chain.cleaned,
                );

                current = &chain.cleaned;
            }

            if (section.isolation) {
                chain.isolator.process(current, &chain.isolated);
                current = &chain.isolated;
            }

            chain.splitter.merge(current, &chain.merged);

            return &chain.merged;
        }

        fn section_prepare(chain: *Chain, section: Section) void {
            assert(chain.input_count == frame_samples);
            assert(chain.splitter_latency <= Splitter.latency_max);

            const echo_started = section.echo and !chain.echo_running;
            const isolation_started = section.isolation and !chain.isolation_running;

            if (echo_started) {
                chain.decimator.init();
                chain.canceller.reset();
            }

            if (isolation_started) chain.isolator.reset();

            const echo_latency: u32 = if (section.echo) Canceller.latency_samples else 0;
            const isolation_latency: u32 = if (section.isolation) Isolator.latency_samples else 0;
            const latency = echo_latency + isolation_latency;

            if (latency > 0) {
                const resplit = echo_started or latency != chain.splitter_latency;

                if (resplit) chain.splitter.init(latency);
            }

            chain.echo_running = section.echo;
            chain.isolation_running = section.isolation;
            chain.splitter_latency = latency;
        }
    };
}

fn interleave(stereo: *const Tune.Stereo, frame: *[stereo_samples]f32) void {
    assert(stereo.finite());
    assert(frame.len == channels * stereo.left.len);

    for (stereo.left, stereo.right, 0..) |left, right, index| {
        frame[channels * index] = std.math.clamp(left, -1, 1);
        frame[channels * index + 1] = std.math.clamp(right, -1, 1);
    }
}

const Reference = struct {
    count: u32,
    debt: u32,
    samples: [reference_samples_max]f32,

    fn clear(reference: *Reference) void {
        assert(reference.samples.len == reference_samples_max);
        assert(reference_samples_max >= frame_samples);

        reference.count = 0;
        reference.debt = 0;
    }

    fn push(reference: *Reference, samples: []const f32) u32 {
        assert(samples.len <= std.math.maxInt(u32));
        assert(reference.count <= reference_samples_max);
        assert(reference.debt <= reference_samples_max);

        const paid: u32 = @intCast(@min(reference.debt, samples.len));
        const fresh = samples[paid..];

        reference.debt -= paid;

        if (fresh.len >= reference_samples_max) {
            const dropped: u32 = @intCast(reference.count + fresh.len - reference_samples_max);

            @memcpy(&reference.samples, fresh[fresh.len - reference_samples_max ..]);
            reference.count = reference_samples_max;

            assert(reference.count == reference_samples_max);
            assert(dropped <= fresh.len);

            return dropped;
        }

        const length: u32 = @intCast(fresh.len);
        const dropped = (reference.count + length) -| reference_samples_max;
        const kept = reference.count - dropped;
        const stored = &reference.samples;

        std.mem.copyForwards(f32, stored[0..kept], stored[dropped..reference.count]);
        @memcpy(stored[kept..][0..length], fresh);
        reference.count = kept + length;

        assert(reference.count <= reference_samples_max);
        assert(dropped <= samples.len + reference_samples_max);

        return dropped;
    }

    fn take(reference: *Reference, frame: *[frame_samples]f32) u32 {
        assert(reference.count <= reference_samples_max);
        assert(reference.debt <= reference_samples_max);

        const available = @min(reference.count, frame_samples);
        const missing = frame_samples - available;
        const left = reference.count - available;
        const samples = &reference.samples;

        @memcpy(frame[0..available], samples[0..available]);
        @memset(frame[available..], 0);
        std.mem.copyForwards(f32, samples[0..left], samples[available..reference.count]);
        reference.count = left;
        reference.debt = @min(reference.debt + missing, reference_samples_max);

        assert(reference.count <= reference_samples_max);
        assert(missing == 0 or reference.count == 0);

        return missing;
    }
};

pub fn dry_of(strength_percent: u7) f32 {
    assert(strength_percent <= strength_percent_max);
    assert(strength_percent_max == 100);

    const remainder: f32 = @floatFromInt(strength_percent_max - strength_percent);
    const fraction = remainder / 100;
    const result = fraction * fraction * fraction;

    assert(result >= 0);
    assert(result <= 1);

    return result;
}

const testing = std.testing;
const FakeCanceller = @import("../testing/fake_canceller.zig");
const FakeConverter = @import("../testing/fake_converter.zig");
const FakeDenoiser = @import("../testing/fake_denoiser.zig");
const FakeIsolator = @import("../testing/fake_isolator.zig");

const TestBackend = struct {
    pub const Canceller = FakeCanceller;
    pub const Converter = FakeConverter;
    pub const Denoiser = FakeDenoiser;
    pub const Isolator = FakeIsolator;
};

const TestChain = ChainType(TestBackend);

const fake: TestChain.Parts = .{
    .canceller = .loaded,
    .converter = .idle,
    .denoiser = .{ .closes = 0, .frames = 0, .opens = 0 },
    .isolator = .loaded,
};

const Expectation = struct {
    mono: []const f32,
    stereo: []const f32,
};

const Stage = enum {
    conversion,
    none,
    radio,
    robot,
};

fn options_of(denoise: bool, stage: Stage) Options {
    assert(@typeInfo(Stage).@"enum".field_names.len > 1);
    assert(strength_percent_max == 100);

    const voice: Voice.Controls = switch (stage) {
        .conversion, .none => .neutral,
        .radio => Voice.controls_of(.radio),
        .robot => Voice.controls_of(.robot),
    };

    return .{
        .conversion = stage == .conversion,
        .denoise = denoise,
        .echo_cancellation = false,
        .strength_percent = strength_percent_max,
        .strip = .neutral,
        .tune = .neutral,
        .voice = voice,
        .voice_isolation = false,
    };
}

fn echo_options() Options {
    assert(strength_percent_max == 100);
    assert(Strip.Controls.neutral.valid());

    var options = options_of(false, .none);

    options.echo_cancellation = true;

    return options;
}

fn isolation_options(echo: bool) Options {
    assert(strength_percent_max == 100);
    assert(Strip.Controls.neutral.valid());

    var options = options_of(false, .none);

    options.echo_cancellation = echo;
    options.voice_isolation = true;

    return options;
}

fn channels_expect(expectation: *const Expectation) !void {
    assert(expectation.mono.len > 0);
    assert(expectation.stereo.len <= output_samples_max);

    try testing.expectEqual(channels * expectation.mono.len, expectation.stereo.len);

    for (expectation.mono, 0..) |sample, index| {
        try testing.expectEqual(sample, expectation.stereo[channels * index]);
        try testing.expectEqual(sample, expectation.stereo[channels * index + 1]);
    }
}

fn mono_copy(pending: []const f32, target: []f32) !void {
    assert(target.len > 0);
    assert(pending.len <= output_samples_max);

    try testing.expectEqual(channels * target.len, pending.len);

    for (target, 0..) |*sample, index| {
        try testing.expectEqual(pending[channels * index], pending[channels * index + 1]);

        sample.* = pending[channels * index];
    }
}

fn delay_expect(chain: *TestChain, delay: u32, reference: bool) !void {
    assert(delay > 0);
    assert(chain.opened);

    var prng: std.Random.DefaultPrng = .init(0x6973);
    const random = prng.random();
    const frames: u32 = 16;
    var input: [frames * frame_samples]f32 = undefined;
    var output: [frames * frame_samples]f32 = undefined;
    const far: [frame_samples]f32 = @splat(0.25);

    for (&input) |*sample| sample.* = random.float(f32) - 0.5;

    for (0..frames) |index| {
        const span = index * frame_samples;

        if (reference) chain.reference_push(&far);

        chain.push(input[span..][0..frame_samples]);
        try mono_copy(chain.pending(), output[span..][0..frame_samples]);
        chain.consume(stereo_samples);
    }

    for (output[delay..], input[0 .. input.len - delay]) |actual, expected| {
        try testing.expectApproxEqAbs(expected, actual, 1e-4);
    }
}

test "uneven pushes come out as whole frames with every sample in order" {
    var chain: TestChain = undefined;
    var input: [frame_samples * 3]f32 = undefined;

    chain.init(options_of(false, .none), fake);

    for (&input, 0..) |*sample, index| {
        const position: f32 = @floatFromInt(index);

        sample.* = position / 2048;
    }

    chain.push(input[0..7]);
    chain.push(input[7..700]);

    try testing.expectEqual(stereo_samples, @as(u32, @intCast(chain.pending().len)));

    chain.push(input[700..]);

    try channels_expect(&.{ .mono = &input, .stereo = chain.pending() });
    try testing.expectEqual(@as(u64, 3), chain.counters.frames_processed);

    chain.consume(channels * 100);

    try channels_expect(&.{ .mono = input[100..], .stereo = chain.pending() });
}

test "a frame finishes after the output stream took part of a frame" {
    var chain: TestChain = undefined;
    var input: [frame_samples]f32 = undefined;

    chain.init(options_of(false, .none), fake);

    for (&input, 0..) |*sample, index| {
        const position: f32 = @floatFromInt(index);

        sample.* = position / 2048;
    }

    chain.push(&input);
    chain.consume(channels * (frame_samples - 7));
    chain.push(&input);

    try channels_expect(&.{
        .mono = input[frame_samples - 7 ..],
        .stereo = chain.pending()[0 .. channels * 7],
    });

    try channels_expect(&.{ .mono = &input, .stereo = chain.pending()[channels * 7 ..] });

    for (0..output_frames_max + 2) |_| chain.push(&input);

    const pending = chain.pending();

    try testing.expectEqual(output_samples_max, @as(u32, @intCast(pending.len)));
    try channels_expect(&.{ .mono = &input, .stereo = pending[pending.len - stereo_samples ..] });
    try testing.expect(chain.counters.frames_dropped > 0);
}

test "the denoiser runs only while it is enabled" {
    var chain: TestChain = undefined;
    const ones: [frame_samples]f32 = @splat(0.5);

    chain.init(options_of(true, .none), fake);
    chain.push(&ones);

    try testing.expectEqual(@as(f32, 0.25), chain.pending()[0]);

    chain.configure(options_of(false, .none));
    chain.push(&ones);

    try testing.expectEqual(@as(f32, 0.5), chain.pending()[stereo_samples]);
    try testing.expectEqual(@as(u32, 1), chain.denoiser.frames);
}

test "samples past full scale are clamped" {
    var chain: TestChain = undefined;
    var frame: [frame_samples]f32 = @splat(3);

    frame[1] = -5;
    chain.init(options_of(false, .none), fake);
    chain.push(&frame);

    try testing.expectEqual(@as(f32, 1), chain.pending()[0]);
    try testing.expectEqual(@as(f32, -1), chain.pending()[channels]);
}

test "a full queue drops its oldest frame and counts the drop" {
    var chain: TestChain = undefined;
    var frame: [frame_samples]f32 = undefined;

    chain.init(options_of(false, .none), fake);

    for (0..output_frames_max + 2) |index| {
        const position: f32 = @floatFromInt(index);

        frame = @splat(position / 8);
        chain.push(&frame);
    }

    const pending = chain.pending();

    try testing.expectEqual(output_samples_max, @as(u32, @intCast(pending.len)));
    try testing.expectEqual(@as(f32, 0.25), pending[0]);
    try testing.expectEqual(@as(u64, 2), chain.counters.frames_dropped);
    try testing.expectEqual(chain.counters.frames_processed, output_frames_max + 2);
}

test "a reset discards buffered audio and the meter level" {
    var chain: TestChain = undefined;
    const loud: [frame_samples]f32 = @splat(0.5);

    chain.init(options_of(false, .none), fake);
    chain.push(&loud);
    chain.push(loud[0..100]);

    try testing.expect(chain.level() > 0.5);

    chain.reset();

    try testing.expectEqual(@as(usize, 0), chain.pending().len);
    try testing.expectEqual(@as(u32, 0), chain.input_count);
    try testing.expectEqual(@as(f32, 0), chain.level());
}

test "a session opens the denoiser only while noise removal is on, and closes what it opened" {
    var chain: TestChain = undefined;

    chain.init(options_of(true, .none), fake);
    chain.open();

    try testing.expectEqual(@as(u32, 1), chain.denoiser.opens);

    chain.configure(options_of(false, .none));

    try testing.expectEqual(@as(u32, 1), chain.denoiser.closes);

    chain.configure(options_of(false, .robot));
    chain.configure(options_of(true, .robot));

    try testing.expectEqual(@as(u32, 2), chain.denoiser.opens);

    chain.close();

    try testing.expectEqual(@as(u32, 2), chain.denoiser.closes);

    chain.configure(options_of(false, .none));
    chain.configure(options_of(true, .none));

    try testing.expectEqual(@as(u32, 2), chain.denoiser.opens);
    try testing.expectEqual(@as(u32, 2), chain.denoiser.closes);

    chain.configure(options_of(false, .none));
    chain.open();
    chain.close();

    try testing.expectEqual(chain.denoiser.opens, chain.denoiser.closes);
}

test "a reload reopens the denoiser only in an open chain with noise removal on" {
    var chain: TestChain = undefined;

    chain.init(options_of(false, .none), fake);
    chain.denoiser_reload();
    chain.open();
    chain.denoiser_reload();

    try testing.expectEqual(@as(u32, 0), chain.denoiser.opens);

    chain.configure(options_of(true, .none));
    chain.denoiser_reload();

    try testing.expectEqual(@as(u32, 2), chain.denoiser.opens);
    try testing.expectEqual(@as(u32, 1), chain.denoiser.closes);

    chain.close();
    chain.denoiser_reload();

    try testing.expectEqual(@as(u32, 2), chain.denoiser.opens);
    try testing.expectEqual(@as(u32, 2), chain.denoiser.closes);
}

test "the strength sets the dry share on a cubic taper, and full strength leaves none" {
    try testing.expectEqual(@as(f32, 1), dry_of(0));
    try testing.expectEqual(@as(f32, 0.125), dry_of(50));
    try testing.expectEqual(@as(f32, 0), dry_of(100));

    var previous: f32 = 2;

    for (0..strength_percent_max + 1) |percent| {
        const strength: f64 = @floatFromInt(percent);
        const expected = std.math.pow(f64, 1 - strength / 100, 3);
        const dry = dry_of(@intCast(percent));

        try testing.expectApproxEqAbs(expected, dry, 1e-6);
        try testing.expect(dry < previous);

        previous = dry;
    }
}

test "the denoiser output carries its dry share, and the strip applies its gain" {
    var chain: TestChain = undefined;
    const ones: [frame_samples]f32 = @splat(0.5);
    var options = options_of(true, .none);

    options.strength_percent = 50;
    chain.init(options, fake);
    chain.push(&ones);

    try testing.expectEqual(@as(f32, 0.5 * (0.125 + 0.5 * 0.875)), chain.pending()[0]);

    options.strength_percent = strength_percent_max;
    options.strip.gain_db = -6;
    chain.configure(options);
    chain.push(&ones);
    chain.push(&ones);

    const lowered = chain.pending()[3 * stereo_samples - 1];
    const expected = @as(f32, 0.25) * std.math.pow(f32, 10, -6.0 / 20.0);

    try testing.expectApproxEqAbs(expected, lowered, 1e-6);
}

test "the strip runs after the voice effect, so its limiter holds radio peaks under -1 dBFS" {
    var chain: TestChain = undefined;
    var frame: [frame_samples]f32 = undefined;
    var options = options_of(false, .radio);
    var prng: std.Random.DefaultPrng = .init(0x5eed);
    const random = prng.random();
    const ceiling = std.math.pow(f64, 10, -1.0 / 20.0) * (1 + 1e-6);
    var peak: f32 = 0;

    options.strip.gain_db = 12;
    chain.init(options, fake);

    for (0..100) |_| {
        for (&frame) |*sample| sample.* = random.float(f32) * 2 - 1;

        chain.push(&frame);

        for (chain.pending()) |sample| peak = @max(peak, @abs(sample));

        chain.consume(@intCast(chain.pending().len));
    }

    try testing.expect(peak <= ceiling);
    try testing.expect(peak >= std.math.pow(f32, 10, -1.1 / 20.0));
}

test "echo cancellation leaves the microphone untouched until the reference opens" {
    var chain: TestChain = undefined;
    var prng: std.Random.DefaultPrng = .init(0x6563686f);
    const random = prng.random();
    var frame: [frame_samples]f32 = undefined;

    chain.init(echo_options(), fake);
    chain.open();

    try testing.expect(chain.echo_ready());

    for (0..6) |_| {
        for (&frame) |*sample| sample.* = random.float(f32) - 0.5;

        chain.push(&frame);

        try channels_expect(&.{ .mono = &frame, .stereo = chain.pending() });

        chain.consume(stereo_samples);
    }

    try testing.expectEqual(@as(u32, 0), chain.canceller.frames);

    chain.close();
}

test "with the reference open, the microphone returns delayed by the section's latency" {
    const chain = try testing.allocator.create(TestChain);
    defer testing.allocator.destroy(chain);

    var prng: std.Random.DefaultPrng = .init(0x6c6174656e6379);
    const random = prng.random();
    const frames: u32 = 16;
    var input: [frames * frame_samples]f32 = undefined;
    var output: [frames * frame_samples]f32 = undefined;
    const far: [frame_samples]f32 = @splat(0.25);

    chain.init(echo_options(), fake);
    chain.open();
    chain.reference_start();

    for (&input) |*sample| sample.* = random.float(f32) - 0.5;

    for (0..frames) |index| {
        const span = index * frame_samples;

        chain.reference_push(&far);
        chain.push(input[span..][0..frame_samples]);
        try mono_copy(chain.pending(), output[span..][0..frame_samples]);
        chain.consume(stereo_samples);
    }

    const delay = Resampler.ratio * FakeCanceller.latency_samples + 2 * Resampler.delay_samples;

    for (output[delay..], input[0 .. input.len - delay]) |actual, expected| {
        try testing.expectApproxEqAbs(expected, actual, 1e-4);
    }

    try testing.expectEqual(frames, chain.canceller.frames);
    try testing.expect(chain.canceller.reference_energy > 0);
    try testing.expectEqual(@as(u64, 0), chain.counters.reference_samples_missing);

    chain.close();
}

test "a late reference is zero-filled and its late samples are dropped, so the pairing holds" {
    var reference: Reference = undefined;
    var frame: [frame_samples]f32 = undefined;
    var samples: [frame_samples + 120]f32 = undefined;

    reference.clear();

    const missing_all = reference.take(&frame);

    try testing.expectEqual(frame_samples, missing_all);
    try testing.expectEqual(@as(f32, 0), frame[frame_samples - 1]);
    try testing.expectEqual(frame_samples, reference.debt);

    for (&samples, 0..) |*sample, index| sample.* = @floatFromInt(index);

    const dropped = reference.push(&samples);

    try testing.expectEqual(@as(u32, 0), dropped);
    try testing.expectEqual(@as(u32, 120), reference.count);
    try testing.expectEqual(@as(u32, 0), reference.debt);

    const missing = reference.take(&frame);

    try testing.expectEqual(@as(u32, frame_samples - 120), missing);
    try testing.expectEqual(@as(f32, frame_samples), frame[0]);
    try testing.expectEqual(@as(f32, frame_samples + 119), frame[119]);
    try testing.expectEqual(@as(f32, 0), frame[120]);
}

test "a reference that runs ahead keeps its newest samples and counts the rest" {
    var reference: Reference = undefined;
    var samples: [reference_samples_max + 10]f32 = undefined;

    reference.clear();

    for (&samples, 0..) |*sample, index| sample.* = @floatFromInt(index);

    const dropped_first = reference.push(samples[0..100]);
    const dropped_second = reference.push(samples[100..]);

    try testing.expectEqual(@as(u32, 0), dropped_first);
    try testing.expectEqual(@as(u32, 10), dropped_second);
    try testing.expectEqual(reference_samples_max, reference.count);

    var frame: [frame_samples]f32 = undefined;

    const missing = reference.take(&frame);

    try testing.expectEqual(@as(u32, 0), missing);
    try testing.expectEqual(@as(f32, 10), frame[0]);
}

test "the canceller opens only while echo cancellation is on, and a reload reopens it" {
    var chain: TestChain = undefined;

    chain.init(options_of(false, .none), fake);
    chain.open();

    try testing.expectEqual(@as(u32, 0), chain.canceller.opens);
    try testing.expect(!chain.echo_ready());

    chain.configure(echo_options());

    try testing.expectEqual(@as(u32, 1), chain.canceller.opens);
    try testing.expect(chain.echo_ready());

    chain.canceller_reload();

    try testing.expectEqual(@as(u32, 2), chain.canceller.opens);
    try testing.expectEqual(@as(u32, 1), chain.canceller.closes);

    chain.configure(options_of(false, .none));
    chain.close();

    try testing.expectEqual(chain.canceller.opens, chain.canceller.closes);
}

test "without its model, echo cancellation leaves the microphone untouched" {
    var chain: TestChain = undefined;
    var parts = fake;
    var frame: [frame_samples]f32 = undefined;

    parts.canceller = .missing;
    chain.init(echo_options(), parts);
    chain.open();
    chain.reference_start();

    for (&frame, 0..) |*sample, index| sample.* = @as(f32, @floatFromInt(index)) / 1024;

    const far: [frame_samples]f32 = @splat(0.5);

    chain.reference_push(&far);
    chain.push(&frame);

    try testing.expect(!chain.echo_ready());
    try channels_expect(&.{ .mono = &frame, .stereo = chain.pending() });

    chain.close();
}

test "voice isolation opens only while it is on, and a reload reopens it" {
    var chain: TestChain = undefined;

    chain.init(options_of(false, .none), fake);
    chain.open();

    try testing.expectEqual(@as(u32, 0), chain.isolator.opens);

    chain.configure(isolation_options(false));

    try testing.expectEqual(@as(u32, 1), chain.isolator.opens);

    chain.isolator_reload();

    try testing.expectEqual(@as(u32, 2), chain.isolator.opens);
    try testing.expectEqual(@as(u32, 1), chain.isolator.closes);

    chain.close();
    chain.isolator_reload();

    try testing.expectEqual(@as(u32, 2), chain.isolator.opens);
    try testing.expectEqual(chain.isolator.opens, chain.isolator.closes);
}

test "with voice isolation ready, the microphone returns delayed by the isolator's latency" {
    const chain = try testing.allocator.create(TestChain);
    defer testing.allocator.destroy(chain);

    chain.init(isolation_options(false), fake);
    chain.open();

    const delay = Resampler.ratio * FakeIsolator.latency_samples + 2 * Resampler.delay_samples;

    try delay_expect(chain, delay, false);
    try testing.expectEqual(@as(u32, 16), chain.isolator.frames);
    try testing.expectEqual(@as(u32, 1), chain.isolator.resets);
    try testing.expectEqual(@as(u32, 0), chain.canceller.frames);

    chain.close();
}

test "echo cancellation and voice isolation together add their latencies" {
    const chain = try testing.allocator.create(TestChain);
    defer testing.allocator.destroy(chain);

    chain.init(isolation_options(true), fake);
    chain.open();
    chain.reference_start();

    const latency = FakeCanceller.latency_samples + FakeIsolator.latency_samples;
    const delay = Resampler.ratio * latency + 2 * Resampler.delay_samples;

    try delay_expect(chain, delay, true);
    try testing.expectEqual(@as(u32, 16), chain.canceller.frames);
    try testing.expectEqual(@as(u32, 16), chain.isolator.frames);

    chain.configure(isolation_options(false));
    chain.reference_stop();

    const alone = Resampler.ratio * FakeIsolator.latency_samples + 2 * Resampler.delay_samples;

    try delay_expect(chain, alone, false);
    try testing.expectEqual(@as(u32, 16), chain.canceller.frames);
    try testing.expectEqual(@as(u32, 32), chain.isolator.frames);
    try testing.expectEqual(@as(u32, 1), chain.isolator.resets);

    chain.close();
}

test "without its model, voice isolation leaves the microphone untouched" {
    var chain: TestChain = undefined;
    var parts = fake;
    var frame: [frame_samples]f32 = undefined;

    parts.isolator = .missing;
    chain.init(isolation_options(false), parts);
    chain.open();

    for (&frame, 0..) |*sample, index| sample.* = @as(f32, @floatFromInt(index)) / 1024;

    chain.push(&frame);

    try channels_expect(&.{ .mono = &frame, .stereo = chain.pending() });
    try testing.expectEqual(@as(u32, 0), chain.isolator.frames);

    chain.close();
}

test "Disguise sends the voice stage through the converter, and only while it is chosen" {
    var chain: TestChain = undefined;
    const quarter: [frame_samples]f32 = @splat(0.25);

    chain.init(options_of(false, .conversion), fake);

    try testing.expect(chain.converter.wanted);

    chain.open();
    chain.push(&quarter);

    try testing.expectEqual(@as(u32, 1), chain.converter.restarts);
    try testing.expectEqual(@as(u32, 1), chain.converter.frames);

    for (chain.pending()) |sample| try testing.expectEqual(@as(f32, -0.25), sample);

    chain.consume(stereo_samples);
    chain.configure(options_of(false, .robot));
    chain.push(&quarter);

    try testing.expect(!chain.converter.wanted);
    try testing.expectEqual(@as(u32, 1), chain.converter.frames);

    chain.consume(stereo_samples);
    chain.configure(options_of(false, .conversion));

    try testing.expect(chain.converter.wanted);
    try testing.expectEqual(@as(u32, 2), chain.converter.restarts);

    chain.close();
    chain.deinit();

    try testing.expectEqual(@as(u32, 1), chain.converter.deinits);
}

test "pitch correction runs on the microphone, after Disguise and before the voice effects" {
    const chain = try testing.allocator.create(TestChain);
    defer testing.allocator.destroy(chain);

    var options = options_of(false, .conversion);

    options.tune.correction.enabled = true;
    chain.init(options, fake);
    defer chain.deinit();

    chain.open();
    defer chain.close();

    const step = std.math.tau * 440.0 / 48000.0;
    var phase: f32 = 0;
    var frame: [frame_samples]f32 = undefined;

    for (0..30) |_| {
        for (&frame) |*sample| {
            sample.* = 0.3 * @sin(phase);
            phase = @mod(phase + step, std.math.tau);
        }

        chain.push(&frame);
        chain.consume(@intCast(chain.pending().len));
    }

    const status = chain.tune_status();

    try testing.expect(status.active);
    try testing.expect(status.voiced);
    try testing.expectEqual(@as(u7, 69), status.note);
    try testing.expectEqual(@divFloor(Tune.latency_of(.alto_tenor), 48), status.latency_ms);
}

test "panned harmony voices split the channels, and a neutral tune joins them again" {
    const chain = try testing.allocator.create(TestChain);
    defer testing.allocator.destroy(chain);

    var options = options_of(false, .none);

    options.tune = Tune.controls_of(.harmony, Tune.setup_of(&Tune.Controls.neutral));
    options.tune.correction.key_detection = false;
    options.tune.voices.pan_1 = -100;
    options.tune.voices.pan_2 = 100;
    chain.init(options, fake);
    defer chain.deinit();

    const step = std.math.tau * 220.0 / 48000.0;
    var phase: f32 = 0;
    var frame: [frame_samples]f32 = undefined;
    var difference: f32 = 0;

    for (0..40) |_| {
        for (&frame) |*sample| {
            sample.* = 0.3 * @sin(phase);
            phase = @mod(phase + step, std.math.tau);
        }

        chain.push(&frame);

        const pending = chain.pending();

        for (0..@divExact(pending.len, channels)) |index| {
            const left = pending[channels * index];
            const right = pending[channels * index + 1];

            difference = @max(difference, @abs(left - right));
        }

        chain.consume(@intCast(pending.len));
    }

    try testing.expect(difference > 0.01);

    chain.configure(options_of(false, .none));

    for (0..80) |_| {
        chain.push(&frame);
        chain.consume(@intCast(chain.pending().len));
    }

    chain.push(&frame);

    try channels_expect(&.{ .mono = &frame, .stereo = chain.pending() });
}
