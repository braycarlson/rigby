const std = @import("std");

const engine = @import("../../engine.zig");

const GainControl = @import("gain_control.zig");
const Process = @import("process.zig");
const Resampler = @import("../resampler.zig");

const Decoder = engine.Conversion.Decoder;
const Highpass = engine.Conversion.preparation.Highpass;
const assert = std.debug.assert;
const log = std.log.scoped(.audio);

pub const Status = enum(u8) {
    clip_missing,
    clip_short,
    clip_unreadable,
    converting,
    gpu_failed,
    gpu_slow,
    loading,
    off,
};

pub const Request = struct {
    generation: std.atomic.Value(u32),
    mutex: std.Io.Mutex,
    path: Process.Path,

    pub const empty: Request = .{
        .generation = .init(0),
        .mutex = .init,
        .path = .empty,
    };
};

pub const Options = struct {
    io: std.Io,
    model_path: []const u8,
    parts: u32,
    program: []const u8,
    request: *Request,
    status: *std.atomic.Value(Status),
};

pub const delay_samples: u32 = 4800;
pub const wideband_samples: u32 = Resampler.wideband_samples;
const behind_max: u32 = @divExact(input_capacity, 2);
const fade_in: [overlap_samples]f32 = fade_in_design();
const fade_samples: u32 = wideband_samples;
const history_samples: u32 = Decoder.crop_frames * Decoder.hop + Decoder.kept_first;
const hop_samples: u32 = 1920;
const idle_timeout_ms: i64 = 100;
const input_capacity: u32 = 1 << 16;
const kept_samples: u32 = Process.kept_samples;
const lead_samples: u32 = window_samples - history_samples;
const output_capacity: u32 = 1 << 14;
const overlap_samples: u32 = kept_samples - hop_samples;
const overruns_max: u32 = 8;
const prepared_capacity: u32 = 1 << 16;
const probe_interval_samples: u32 = 5 * engine.Conversion.preparation.rate;
const probe_steps: u32 = 5;
const resume_microseconds: u32 = 48_000;
const rounds_max: u64 = 1 << 48;
const step_allowance_microseconds: u32 = 60_000;
const steps_round_max: u32 = 64;
const window_samples: u32 = Process.window_samples;

comptime {
    assert(resume_microseconds < step_allowance_microseconds);
    assert(probe_steps % 2 == 1);
    assert(probe_interval_samples > delay_samples);
    assert(overruns_max > 1);
    assert(overlap_samples == 320);
    assert(lead_samples == 3840);
    assert(GainControl.block_samples == hop_samples);
    assert(hop_samples % wideband_samples == 0);
    assert(lead_samples % wideband_samples == 0);
    assert(delay_samples % wideband_samples == 0);
    assert(delay_samples >= lead_samples + wideband_samples);
    assert(behind_max >= 4 * hop_samples);
    assert(window_samples + hop_samples < prepared_capacity);
    assert(delay_samples + 2 * kept_samples < output_capacity);
    assert(std.math.isPowerOfTwo(input_capacity));
    assert(std.math.isPowerOfTwo(output_capacity));
    assert(std.math.isPowerOfTwo(prepared_capacity));
}

fn fade_in_design() [overlap_samples]f32 {
    @setEvalBranchQuota(100_000);

    var result: [overlap_samples]f32 = undefined;
    const last: f64 = overlap_samples - 1;

    for (&result, 0..) |*value, index| {
        const position: f64 = @floatFromInt(index);

        value.* = @floatCast(0.5 * (1.0 - @cos(std.math.pi * position / last)));
    }

    return result;
}

const Clip = enum {
    loaded,
    missing,
    refused,
    unknown,
};

const Span = struct {
    end: u64,
    first: u64,
};

const Worker = struct {
    blocked: bool,
    clip: Clip,
    clip_generation: u32,
    late_logged: bool,
    origin: u64,
    overruns: u32,
    probe_due: u64,
    running: bool,
    segment: u32,
    slow: bool,
    step_first: u64,
    step_last: ?u64,
};

pub fn SessionType(comptime Voice: type) type {
    comptime assert(@hasDecl(Voice, "clip_load"));
    comptime assert(@hasDecl(Voice, "kept"));
    comptime assert(@hasDecl(Voice, "step"));
    comptime assert(@hasDecl(Voice, "window"));

    return struct {
        cancel: std.atomic.Value(bool),
        faded: u32,
        gain: GainControl,
        highpass: Highpass,
        input: [input_capacity]f32,
        input_end: std.atomic.Value(u64),
        options: Options,
        origin: std.atomic.Value(u64),
        origin_local: u64,
        output: [output_capacity]std.atomic.Value(u32),
        output_end: std.atomic.Value(u64),
        output_start: std.atomic.Value(u64),
        prepared: [prepared_capacity]f32,
        prepared_end: u64,
        prepared_first: u64,
        segment: std.atomic.Value(u32),
        sleeping: std.atomic.Value(bool),
        stopping: std.atomic.Value(bool),
        tail: [overlap_samples]f32,
        thread: ?std.Thread,
        voice: Voice,
        wake: std.atomic.Value(u32),
        wanted: std.atomic.Value(bool),
        worker: Worker,
        written: u64,

        const Session = @This();

        pub fn start(session: *Session, options: *const Options) std.Thread.SpawnError!void {
            assert(options.model_path.len > 0);
            assert(options.parts >= 1);

            session.cancel = .init(false);
            session.faded = 0;
            session.gain.init();
            session.highpass.init();
            session.input = @splat(0);
            session.input_end = .init(0);
            session.options = options.*;
            session.origin = .init(0);
            session.origin_local = 0;
            session.output = @splat(.init(0));
            session.output_end = .init(0);
            session.output_start = .init(0);
            session.prepared_end = 0;
            session.prepared_first = 0;
            session.segment = .init(0);
            session.sleeping = .init(false);
            session.stopping = .init(false);
            session.thread = null;
            session.wake = .init(0);
            session.wanted = .init(false);
            session.written = 0;

            session.worker = .{
                .blocked = false,
                .clip = .unknown,
                .clip_generation = 0,
                .late_logged = false,
                .origin = 0,
                .overruns = 0,
                .probe_due = 0,
                .running = false,
                .segment = 0,
                .slow = false,
                .step_first = 0,
                .step_last = null,
            };

            const config: std.Thread.SpawnConfig = .{
                .allocator = null,
                .stack_size = engine.Workers.stack_bytes,
            };

            session.thread = try std.Thread.spawn(config, worker_main, .{session});
        }

        pub fn stop(session: *Session) void {
            assert(session.options.parts >= 1);
            assert(session.thread != null);

            session.stopping.store(true, .seq_cst);
            session.cancel.store(true, .seq_cst);
            session.notify();
            session.thread.?.join();
            session.thread = null;
        }

        pub fn want(session: *Session, on: bool) void {
            assert(session.options.parts >= 1);
            assert(session.thread != null);

            session.wanted.store(on, .seq_cst);

            if (!on) session.cancel.store(true, .seq_cst);

            session.notify();
        }

        pub fn restart(session: *Session) void {
            assert(session.written % wideband_samples == 0);
            assert(session.origin_local <= session.written);

            session.faded = 0;
            session.origin_local = session.written;
            session.origin.store(session.written, .release);
            _ = session.segment.fetchAdd(1, .release);
            session.notify();
        }

        pub fn process(
            session: *Session,
            input: *const [wideband_samples]f32,
            output: *[wideband_samples]f32,
        ) void {
            assert(session.written == session.input_end.load(.monotonic));
            assert(@intFromPtr(input) != @intFromPtr(output));

            for (input, 0..) |sample, index| {
                const slot = (session.written + index) & (input_capacity - 1);

                session.input[@intCast(slot)] = sample;
            }

            session.written += wideband_samples;
            session.input_end.store(session.written, .release);

            if (session.step_due()) session.notify();

            const end = session.output_end.load(.acquire);
            const first = session.output_start.load(.acquire);
            const span: Span = .{ .end = end, .first = first };

            for (output, 0..) |*sample, index| {
                const now = session.written - wideband_samples + index;

                const converted = session.converted_at(now, span) orelse {
                    session.faded = 0;
                    sample.* = 0;
                    continue;
                };

                session.faded = @min(session.faded + 1, fade_samples);

                const faded: f32 = @floatFromInt(session.faded);
                const fade = faded / @as(f32, @floatFromInt(fade_samples));

                sample.* = converted * fade;
            }
        }

        fn step_due(session: *const Session) bool {
            assert(session.origin_local <= session.written);
            assert(session.written % wideband_samples == 0);

            const offset = session.written - session.origin_local;

            if (offset < lead_samples) return false;

            return (offset - lead_samples) % hop_samples == 0;
        }

        fn converted_at(session: *const Session, now: u64, span: Span) ?f32 {
            assert(now < session.written);
            assert(session.origin_local <= session.written);

            if (now < session.origin_local + delay_samples) return null;

            const position = now - delay_samples;

            if (position < span.first) return null;
            if (position >= span.end) return null;

            const slot = position & (output_capacity - 1);
            const bits = session.output[@intCast(slot)].load(.monotonic);
            const result: f32 = @bitCast(bits);

            assert(!std.math.isNan(result));

            return result;
        }

        fn notify(session: *Session) void {
            assert(session.options.parts >= 1);
            assert(session.options.model_path.len > 0);

            _ = session.wake.fetchAdd(1, .seq_cst);

            if (session.sleeping.load(.seq_cst)) {
                session.options.io.futexWake(u32, &session.wake.raw, 1);
            }
        }

        fn status_set(session: *const Session, status: Status) void {
            assert(@backingInt(status) < @typeInfo(Status).@"enum".field_names.len);
            assert(session.options.parts >= 1);

            session.options.status.store(status, .release);
        }

        fn worker_main(session: *Session) void {
            assert(session.options.model_path.len > 0);
            assert(!session.worker.running);

            var rounds: u64 = 0;

            while (rounds < rounds_max) : (rounds += 1) {
                if (session.stopping.load(.acquire)) break;

                session.drive();
                session.idle_wait();
            }

            if (session.worker.running) session.voice_stop();

            session.status_set(.off);
        }

        fn drive(session: *Session) void {
            assert(session.options.parts >= 1);
            assert(session.prepared_first <= session.prepared_end);

            session.cancel.store(false, .seq_cst);

            if (!session.wanted.load(.seq_cst)) return session.rest();
            if (session.worker.blocked) return;

            if (!session.worker.running) session.voice_start();
            if (!session.worker.running) return;
            if (!session.clip_check()) return;
            if (session.worker.slow) return session.probe();

            session.input_prepare();
            session.steps_run();
        }

        fn rest(session: *Session) void {
            assert(session.options.parts >= 1);
            assert(session.prepared_first <= session.prepared_end);

            session.worker.blocked = false;

            if (session.worker.running) session.voice_stop();

            session.status_set(.off);
        }

        fn voice_start(session: *Session) void {
            assert(!session.worker.running);
            assert(!session.worker.blocked);

            session.status_set(.loading);

            const options: Process.Options = .{
                .cancel = &session.cancel,
                .io = session.options.io,
                .model_path = session.options.model_path,
                .parts = session.options.parts,
                .program = session.options.program,
            };

            const ready = session.voice.init(&options) catch |err| switch (err) {
                error.VoiceCancelled => return,
                error.VoiceFailed, error.VoiceTimeout, error.VoiceUnavailable => {
                    log.warn("voice conversion is off: its process did not start: {t}", .{err});
                    session.worker.blocked = true;

                    return session.status_set(.gpu_failed);
                },
            };

            session.worker.running = true;
            session.worker.clip = .unknown;

            const milliseconds = @divFloor(ready.step_microseconds, 1000);

            if (ready.step_microseconds > step_allowance_microseconds) {
                log.warn("voice conversion is paused: a step takes {d} ms, over its {d} ms", .{
                    milliseconds,
                    @divExact(step_allowance_microseconds, 1000),
                });

                return session.slow_enter();
            }

            log.info("voice conversion is ready: a step takes {d} ms", .{milliseconds});
        }

        fn voice_stop(session: *Session) void {
            assert(session.worker.running);
            assert(session.options.parts >= 1);

            session.voice.deinit();
            session.worker.running = false;
            session.worker.clip = .unknown;
            session.worker.overruns = 0;
            session.worker.slow = false;
        }

        fn slow_enter(session: *Session) void {
            assert(session.worker.running);
            assert(!session.worker.slow);

            session.worker.overruns = 0;
            session.worker.probe_due = session.input_end.load(.acquire) + probe_interval_samples;
            session.worker.slow = true;
            session.status_set(.gpu_slow);
        }

        fn probe(session: *Session) void {
            assert(session.worker.running);
            assert(session.worker.slow);
            assert(session.worker.clip == .loaded);

            const end = session.input_end.load(.acquire);

            if (end < session.worker.probe_due) return;

            session.segment_synchronize();

            var timings: [probe_steps]u32 = undefined;

            for (&timings) |*timing| {
                if (session.interrupted()) return;

                timing.* = session.voice.step() catch |err| return session.voice_failed(err);
            }

            std.mem.sort(u32, &timings, {}, std.sort.asc(u32));

            const median = timings[@divFloor(probe_steps, 2)];

            if (median > resume_microseconds) {
                session.worker.probe_due = end + probe_interval_samples;

                return;
            }

            log.info("voice conversion resumed: a step takes {d} ms", .{@divFloor(median, 1000)});

            session.worker.slow = false;
            session.run_resume();
            session.status_set(.converting);
        }

        fn voice_failed(session: *Session, err: Process.Error) void {
            assert(session.worker.running);
            assert(@errorName(err).len > 0);

            session.voice_stop();

            switch (err) {
                error.VoiceCancelled => {},
                error.VoiceFailed, error.VoiceTimeout, error.VoiceUnavailable => {
                    log.warn("voice conversion stopped: the voice process failed: {t}", .{err});
                    session.worker.blocked = true;
                    session.status_set(.gpu_failed);
                },
            }
        }

        fn clip_check(session: *Session) bool {
            assert(session.worker.running);
            assert(!session.worker.blocked);

            if (session.worker.clip != .unknown) {
                const generation = session.options.request.generation.load(.acquire);

                if (generation == session.worker.clip_generation) {
                    return session.worker.clip == .loaded;
                }
            }

            const path = session.clip_request_take();

            if (path.count() == 0) {
                session.worker.clip = .missing;
                session.status_set(.clip_missing);

                return false;
            }

            session.status_set(.loading);

            const outcome = session.voice.clip_load(path.slice()) catch |err| {
                session.voice_failed(err);

                return false;
            };

            if (outcome != .loaded) {
                session.worker.clip = .refused;

                session.status_set(switch (outcome) {
                    .clip_short => .clip_short,
                    .clip_unreadable => .clip_unreadable,
                    .loaded => unreachable,
                });

                return false;
            }

            session.worker.clip = .loaded;
            session.run_resume();
            session.status_set(if (session.worker.slow) .gpu_slow else .converting);

            return true;
        }

        fn clip_request_take(session: *Session) Process.Path {
            const request = session.options.request;

            request.mutex.lockUncancelable(session.options.io);
            defer request.mutex.unlock(session.options.io);

            assert(session.worker.running);
            assert(!session.worker.blocked);

            session.worker.clip_generation = request.generation.load(.acquire);

            return request.path;
        }

        fn input_prepare(session: *Session) void {
            assert(session.worker.clip == .loaded);
            assert(session.prepared_first <= session.prepared_end);

            session.segment_synchronize();

            const end = session.input_end.load(.acquire);
            const behind = end - session.prepared_end;

            if (behind > behind_max) {
                log.warn("voice conversion fell {d} samples behind", .{behind});
                session.run_restart(end);
            }

            while (session.prepared_end < end) : (session.prepared_end += 1) {
                const position = session.prepared_end;
                const raw: f64 = session.input[@intCast(position & (input_capacity - 1))];
                const filtered = session.highpass.process(session.gain.process(raw));
                const slot = position & (prepared_capacity - 1);

                session.prepared[@intCast(slot)] = @floatCast(filtered);
            }

            session.highpass.flush();

            assert(session.prepared_end == end);
        }

        fn segment_synchronize(session: *Session) void {
            assert(session.worker.running);
            assert(session.worker.clip == .loaded);

            const segment = session.segment.load(.acquire);

            if (segment == session.worker.segment) return;

            session.worker.segment = segment;
            session.worker.origin = session.origin.load(.acquire);
            session.span_clear(session.worker.origin);
            session.run_restart(session.worker.origin);
        }

        fn span_clear(session: *Session, position: u64) void {
            assert(position == session.worker.origin);
            assert(position % wideband_samples == 0);

            session.output_start.store(position, .release);
            session.output_end.store(position, .release);
        }

        fn run_resume(session: *Session) void {
            assert(session.worker.running);
            assert(session.worker.clip == .loaded);

            session.segment_synchronize();
            session.run_restart(session.input_end.load(.acquire));
        }

        fn run_restart(session: *Session, position: u64) void {
            assert(position >= session.worker.origin);
            assert(position % wideband_samples == 0);

            const offset = position - session.worker.origin;

            session.highpass.init();
            session.prepared_end = position;
            session.prepared_first = position;
            session.worker.late_logged = false;
            session.worker.step_first = @divFloor(offset + hop_samples - 1, hop_samples);
            session.worker.step_last = null;
        }

        fn steps_run(session: *Session) void {
            assert(session.worker.running);
            assert(session.worker.clip == .loaded);

            for (0..steps_round_max) |_| {
                if (session.interrupted()) return;

                const step = session.step_newest(session.prepared_end) orelse return;

                session.window_fill(step);

                const busy = session.voice.step() catch |err| return session.voice_failed(err);

                session.publish(step, session.voice.kept());
                session.lateness_check(step, busy);
                session.overrun_check(busy);

                if (session.worker.slow) return;

                session.input_prepare();
            }
        }

        fn overrun_check(session: *Session, busy: u32) void {
            assert(!session.worker.slow);
            assert(busy <= Process.busy_max);

            if (busy <= step_allowance_microseconds) {
                session.worker.overruns = 0;

                return;
            }

            session.worker.overruns += 1;

            if (session.worker.overruns < overruns_max) return;

            log.warn("voice conversion is paused: {d} steps in a row took over {d} ms", .{
                overruns_max,
                @divExact(step_allowance_microseconds, 1000),
            });

            session.slow_enter();
        }

        fn interrupted(session: *const Session) bool {
            assert(session.worker.running);
            assert(session.worker.clip == .loaded);

            if (session.stopping.load(.acquire)) return true;
            if (!session.wanted.load(.acquire)) return true;
            if (session.segment.load(.acquire) != session.worker.segment) return true;

            const generation = session.options.request.generation.load(.acquire);

            return generation != session.worker.clip_generation;
        }

        fn step_newest(session: *const Session, end: u64) ?u64 {
            assert(session.worker.origin <= session.prepared_first);
            assert(session.prepared_first <= end);

            const origin = session.worker.origin;

            if (end < origin + lead_samples) return null;

            const newest = @divFloor(end - origin - lead_samples, hop_samples);
            const last = session.worker.step_last;
            const next = if (last) |step| step + 1 else session.worker.step_first;

            if (newest < next) return null;

            assert(newest >= session.worker.step_first);
            assert(origin + lead_samples + newest * hop_samples <= end);

            return newest;
        }

        fn window_fill(session: *Session, step: u64) void {
            assert(step >= session.worker.step_first);
            assert(session.prepared_first <= session.prepared_end);

            const window = session.voice.window();
            const end = session.worker.origin + lead_samples + step * hop_samples;
            const known = session.prepared_first + window_samples;

            assert(end <= session.prepared_end);

            for (window, 0..) |*sample, index| {
                if (end + index < known) {
                    sample.* = 0;
                    continue;
                }

                const slot = (end + index - window_samples) & (prepared_capacity - 1);

                sample.* = session.prepared[@intCast(slot)];
            }
        }

        fn publish(session: *Session, step: u64, kept: *const [kept_samples]f32) void {
            assert(step >= session.worker.step_first);
            assert(session.worker.step_last == null or session.worker.step_last.? < step);

            const first = session.worker.origin + step * hop_samples;
            const contiguous = session.run_continues(step);

            if (!contiguous) session.output_start.store(first, .release);

            for (0..overlap_samples) |index| {
                const head = kept[index] * fade_in[index];
                const fade_out = 1 - fade_in[index];
                const value = if (contiguous) session.tail[index] * fade_out + head else head;

                session.output_store(first + index, value);
            }

            for (overlap_samples..hop_samples) |index| {
                session.output_store(first + index, kept[index]);
            }

            for (&session.tail, kept[hop_samples..], 0..) |*tail, value, index| {
                const fade_out = 1 - fade_in[index];

                tail.* = value;
                session.output_store(first + hop_samples + index, value * fade_out);
            }

            session.worker.step_last = step;
            session.output_end.store(first + kept_samples, .release);
        }

        fn run_continues(session: *const Session, step: u64) bool {
            assert(step >= session.worker.step_first);
            assert(session.worker.origin <= session.prepared_first);

            const last = session.worker.step_last orelse return false;

            return last + 1 == step;
        }

        fn output_store(session: *Session, position: u64, value: f32) void {
            assert(!std.math.isNan(value));
            assert(position >= session.worker.origin);

            const slot = position & (output_capacity - 1);

            session.output[@intCast(slot)].store(@bitCast(value), .monotonic);
        }

        fn lateness_check(session: *Session, step: u64, busy: u32) void {
            assert(step >= session.worker.step_first);
            assert(session.worker.step_last == step);
            assert(busy <= Process.busy_max);

            const first = session.worker.origin + step * hop_samples;
            const due = first + delay_samples + wideband_samples;
            const written = session.input_end.load(.acquire);

            if (written <= due) return;
            if (session.worker.late_logged) return;

            session.worker.late_logged = true;

            log.warn("a voice conversion step was {d} ms late; the GPU took {d} ms", .{
                @divFloor((written - due) * 1000, engine.Conversion.preparation.rate),
                @divFloor(busy, 1000),
            });
        }

        fn idle_wait(session: *Session) void {
            assert(session.options.parts >= 1);
            assert(idle_timeout_ms > 0);

            if (session.work_pending()) return;

            session.wake_wait();
        }

        fn wake_wait(session: *Session) void {
            const seen = session.wake.load(.seq_cst);

            session.sleeping.store(true, .seq_cst);
            defer session.sleeping.store(false, .seq_cst);

            if (session.work_pending()) return;
            if (session.stopping.load(.seq_cst)) return;

            const timeout: std.Io.Timeout = .{
                .duration = .{
                    .clock = .awake,
                    .raw = .fromMilliseconds(idle_timeout_ms),
                },
            };

            const io = session.options.io;

            io.futexWaitTimeout(u32, &session.wake.raw, seen, timeout) catch |err| switch (err) {
                error.Canceled => return,
            };

            assert(session.sleeping.load(.monotonic));
        }

        fn work_pending(session: *const Session) bool {
            assert(session.options.parts >= 1);
            assert(session.prepared_first <= session.prepared_end);

            if (!session.wanted.load(.seq_cst)) return session.worker.running;
            if (session.worker.blocked) return false;
            if (!session.worker.running) return true;

            const generation = session.options.request.generation.load(.acquire);

            if (generation != session.worker.clip_generation) return true;
            if (session.worker.clip == .unknown) return true;
            if (session.worker.clip != .loaded) return false;

            const end = session.input_end.load(.seq_cst);

            if (session.worker.slow) return end >= session.worker.probe_due;
            if (session.segment.load(.acquire) != session.worker.segment) return true;

            return session.step_newest(end) != null;
        }
    };
}

const testing = std.testing;

const FakeVoice = struct {
    kept_values: [kept_samples]f32,
    outcome: Process.Outcome,
    step_microseconds: std.atomic.Value(u32),
    steps: std.atomic.Value(u32),
    window_values: [window_samples]f32,

    fn of(outcome: Process.Outcome, step_microseconds: u32) FakeVoice {
        assert(step_microseconds > 0);
        assert(kept_samples < window_samples);

        return .{
            .kept_values = @splat(0),
            .outcome = outcome,
            .step_microseconds = .init(step_microseconds),
            .steps = .init(0),
            .window_values = @splat(0),
        };
    }

    pub fn init(voice: *FakeVoice, options: *const Process.Options) Process.Error!Process.Ready {
        assert(options.parts >= 1);
        assert(voice.step_microseconds.load(.acquire) > 0);

        voice.steps.store(0, .release);

        return .{ .capability = 89, .step_microseconds = voice.step_microseconds.load(.acquire) };
    }

    pub fn deinit(voice: *FakeVoice) void {
        assert(voice.step_microseconds.load(.acquire) > 0);
        assert(voice.kept_values.len == kept_samples);
    }

    pub fn clip_load(voice: *FakeVoice, path: []const u8) Process.Error!Process.Outcome {
        assert(path.len > 0);
        assert(voice.step_microseconds.load(.acquire) > 0);

        return voice.outcome;
    }

    pub fn step(voice: *FakeVoice) Process.Error!u32 {
        const count = voice.steps.load(.acquire);
        const busy = voice.step_microseconds.load(.acquire);

        assert(busy > 0);
        assert(count < std.math.maxInt(u32));

        const offset = offset_of(count);
        const source = voice.window_values[history_samples..][0..kept_samples];

        for (&voice.kept_values, source) |*sample, value| sample.* = value + offset;

        voice.steps.store(count + 1, .release);

        return busy;
    }

    pub fn window(voice: *FakeVoice) *[window_samples]f32 {
        assert(voice.step_microseconds.load(.acquire) > 0);
        assert(voice.window_values.len == window_samples);

        return &voice.window_values;
    }

    pub fn kept(voice: *const FakeVoice) *const [kept_samples]f32 {
        assert(voice.step_microseconds.load(.acquire) > 0);
        assert(voice.kept_values.len == kept_samples);

        return &voice.kept_values;
    }

    fn offset_of(step_index: u64) f32 {
        assert(step_index < std.math.maxInt(u32));

        const position: f32 = @floatFromInt(step_index + 1);
        const result: f32 = 0.001 * position;

        assert(result > 0);

        return result;
    }
};

const FakeSession = SessionType(FakeVoice);

const Harness = struct {
    request: Request,
    session: *FakeSession,
    status: std.atomic.Value(Status),

    fn start(harness: *Harness, voice: FakeVoice) !void {
        assert(voice.step_microseconds.raw > 0);
        assert(voice.steps.raw == 0);

        harness.request = .empty;
        harness.status = .init(.off);

        try harness.request.path.set("clip.wav");

        harness.request.generation.store(1, .release);
        harness.session = try testing.allocator.create(FakeSession);
        errdefer testing.allocator.destroy(harness.session);

        harness.session.voice = voice;

        try harness.session.start(&.{
            .io = testing.io,
            .model_path = "xvc.pt",
            .parts = 1,
            .program = "rigby",
            .request = &harness.request,
            .status = &harness.status,
        });
    }

    fn stop(harness: *Harness) void {
        assert(harness.session.thread != null);
        assert(harness.request.path.count() > 0);

        harness.session.stop();
        testing.allocator.destroy(harness.session);
    }

    fn status_wait(harness: *const Harness, wanted: Status) !void {
        assert(@backingInt(wanted) < @typeInfo(Status).@"enum".field_names.len);
        assert(harness.session.thread != null);

        for (0..wait_rounds_max) |_| {
            if (harness.status.load(.acquire) == wanted) return;

            try testing.io.sleep(.fromMicroseconds(200), .awake);
        }

        return error.Timeout;
    }

    fn published_wait(harness: *const Harness, end: u64) !void {
        assert(end >= kept_samples);
        assert(harness.session.thread != null);

        for (0..wait_rounds_max) |_| {
            if (harness.session.output_end.load(.acquire) >= end) return;

            try testing.io.sleep(.fromMicroseconds(200), .awake);
        }

        return error.Timeout;
    }

    fn steps_wait(harness: *const Harness, wanted: u32) !void {
        assert(wanted > 0);
        assert(harness.session.thread != null);

        for (0..wait_rounds_max) |_| {
            if (harness.session.voice.steps.load(.acquire) >= wanted) return;

            try testing.io.sleep(.fromMicroseconds(200), .awake);
        }

        return error.Timeout;
    }

    fn step_time_set(harness: *const Harness, microseconds: u32) void {
        assert(microseconds > 0);
        assert(harness.session.thread != null);

        harness.session.voice.step_microseconds.store(microseconds, .release);
    }
};

const Feed = struct {
    harness: *const Harness,
    sound_first: ?u64,
    sounds: u64,
    step_first: u64,
    written: u64,

    fn of(harness: *const Harness) Feed {
        assert(harness.session.thread != null);
        assert(harness.session.written == 0);

        return .{
            .harness = harness,
            .sound_first = null,
            .sounds = 0,
            .step_first = 0,
            .written = 0,
        };
    }

    fn run(feed: *Feed, blocks: u32) !void {
        assert(blocks > 0);
        assert(feed.written == feed.harness.session.written);

        for (0..blocks) |_| {
            var input: [wideband_samples]f32 = undefined;
            var output: [wideband_samples]f32 = undefined;

            for (&input, 0..) |*sample, index| sample.* = input_at(feed.written + index);

            feed.harness.session.process(&input, &output);

            for (output, 0..) |sample, index| {
                if (sample == 0) continue;
                if (feed.sound_first == null) feed.sound_first = feed.written + index;

                feed.sounds += 1;
            }

            feed.written += wideband_samples;

            try feed.caught_up_wait();
        }
    }

    fn caught_up_wait(feed: *const Feed) !void {
        assert(feed.written % wideband_samples == 0);
        assert(feed.harness.session.thread != null);

        if (feed.written < lead_samples) return;

        const step = @divFloor(feed.written - lead_samples, hop_samples);

        if (step < feed.step_first) return;

        const harness = feed.harness;
        const published = step * hop_samples + kept_samples;

        for (0..wait_rounds_max) |_| {
            if (harness.status.load(.acquire) != .converting) return;
            if (harness.session.output_end.load(.acquire) >= published) return;

            try testing.io.sleep(.fromMicroseconds(200), .awake);
        }

        return error.Timeout;
    }

    fn sounds_reset(feed: *Feed) void {
        assert(feed.written > 0);
        assert(feed.written % wideband_samples == 0);

        feed.sound_first = null;
        feed.sounds = 0;
    }
};

const impulse_height: f32 = 0.5;
const impulses = [_]u32{ 1_000, 5_000, 9_000, 20_017 };
const wait_rounds_max: u32 = 20_000;

fn input_at(position: u64) f32 {
    assert(position <= std.math.maxInt(u32));
    assert(impulse_height > 0);

    const time: f32 = @floatFromInt(position);
    const tone: f32 = 0.05 * @sin(time * 0.173);
    const struck = std.mem.indexOfScalar(u32, &impulses, @intCast(position)) != null;
    const result = if (struck) tone + impulse_height else tone;

    assert(@abs(result) <= 0.05 + impulse_height);

    return result;
}

fn expected_of(prepared: []const f32, position: u64) f32 {
    assert(position < prepared.len);
    assert(overlap_samples < hop_samples);

    const step = @divFloor(position, hop_samples);
    const index: u32 = @intCast(position - step * hop_samples);
    const base = prepared[@intCast(position)];
    const kept = base + FakeVoice.offset_of(step);
    const overlapped = index < overlap_samples;
    const fade: f32 = if (overlapped) fade_in[index] else 1;
    const tail: f32 = if (step == 0) 0 else base + FakeVoice.offset_of(step - 1);
    const result = if (overlapped) tail * (1 - fade) + kept * fade else kept;

    assert(!std.math.isNan(result));

    return result;
}

test "each converted chunk lands after the fixed delay, crossfaded as the transcription stitches" {
    var harness: Harness = undefined;

    try harness.start(.of(.loaded, 1000));
    defer harness.stop();

    const blocks: u32 = 200;
    const length = blocks * wideband_samples;

    const prepared = try testing.allocator.alloc(f32, length);
    defer testing.allocator.free(prepared);

    const output = try testing.allocator.alloc(f32, length);
    defer testing.allocator.free(output);

    const gain = try testing.allocator.create(GainControl);
    defer testing.allocator.destroy(gain);

    var highpass: Highpass = undefined;

    gain.init();
    highpass.init();

    for (prepared, 0..) |*value, position| {
        const raw: f64 = input_at(position);

        value.* = @floatCast(highpass.process(gain.process(raw)));
    }

    const session = harness.session;

    session.want(true);
    try harness.status_wait(.converting);
    session.restart();

    for (0..blocks) |block| {
        var input: [wideband_samples]f32 = undefined;
        const first = block * wideband_samples;

        for (&input, 0..) |*sample, index| sample.* = input_at(first + index);

        session.process(&input, output[first..][0..wideband_samples]);

        const written = first + wideband_samples;

        if (written >= lead_samples) {
            const step = @divFloor(written - lead_samples, hop_samples);

            try harness.published_wait(step * hop_samples + kept_samples);
        }
    }

    try testing.expect(gain.settled);

    for (output, 0..) |sample, now| {
        if (now < delay_samples) {
            try testing.expectEqual(@as(f32, 0), sample);
            continue;
        }

        const position = now - delay_samples;
        const ramp: f32 = @floatFromInt(@min(position + 1, fade_samples));
        const fade = ramp / @as(f32, @floatFromInt(fade_samples));

        try testing.expectApproxEqAbs(expected_of(prepared, position) * fade, sample, 1e-6);
    }
}

test "a refused clip and a slow GPU keep the stream silent and say why" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    const Case = struct {
        outcome: Process.Outcome,
        status: Status,
        step_microseconds: u32,
    };

    const cases = [_]Case{
        .{ .outcome = .clip_short, .status = .clip_short, .step_microseconds = 1000 },
        .{ .outcome = .clip_unreadable, .status = .clip_unreadable, .step_microseconds = 1000 },
        .{ .outcome = .loaded, .status = .gpu_slow, .step_microseconds = 70_000 },
    };

    for (cases) |case| {
        var harness: Harness = undefined;

        try harness.start(.of(case.outcome, case.step_microseconds));
        defer harness.stop();

        harness.session.want(true);
        try harness.status_wait(case.status);

        const input: [wideband_samples]f32 = @splat(0.25);
        var output: [wideband_samples]f32 = undefined;

        for (0..100) |_| {
            harness.session.process(&input, &output);

            for (output) |sample| try testing.expectEqual(@as(f32, 0), sample);
        }

        harness.session.want(false);
        try harness.status_wait(.off);
    }
}

test "a GPU that cannot keep up keeps Disguise silent until a probe finds its steps fast" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    var harness: Harness = undefined;

    try harness.start(.of(.loaded, 70_000));
    defer harness.stop();

    harness.session.want(true);
    try harness.status_wait(.gpu_slow);

    const probe_blocks = @divExact(probe_interval_samples, wideband_samples);

    var feed: Feed = .of(&harness);

    try feed.run(probe_blocks);
    try harness.steps_wait(probe_steps);
    try feed.run(probe_blocks - 1);
    try testing.expectEqual(Status.gpu_slow, harness.status.load(.acquire));
    try testing.expectEqual(@as(u64, 0), feed.sounds);

    harness.step_time_set(1000);

    try feed.run(1);
    try harness.status_wait(.converting);

    feed.step_first = @divCeil(feed.written, hop_samples);

    try feed.run(200);

    const heard_first = feed.step_first * hop_samples + delay_samples + 1;

    try testing.expectEqual(@as(?u64, heard_first), feed.sound_first);
    try testing.expect(feed.sounds > 100 * wideband_samples);
}

test "Disguise pauses in silence only after a run of steps over their time" {
    testing.log_level = .err;
    defer testing.log_level = .warn;

    var harness: Harness = undefined;

    try harness.start(.of(.loaded, 1000));
    defer harness.stop();

    harness.session.want(true);
    try harness.status_wait(.converting);

    const hop_blocks = @divExact(hop_samples, wideband_samples);

    var feed: Feed = .of(&harness);

    try feed.run(150);
    try testing.expect(feed.sounds > 0);

    for (0..2) |_| {
        harness.step_time_set(70_000);
        try feed.run(hop_blocks * (overruns_max - 1));
        harness.step_time_set(1000);
        try feed.run(hop_blocks);
    }

    try testing.expectEqual(Status.converting, harness.status.load(.acquire));

    harness.step_time_set(70_000);

    try feed.run(hop_blocks * overruns_max);
    try harness.status_wait(.gpu_slow);

    const drain_blocks = @divCeil(delay_samples + kept_samples, wideband_samples) + hop_blocks;

    try feed.run(drain_blocks);

    feed.sounds_reset();

    try feed.run(300);
    try testing.expectEqual(@as(u64, 0), feed.sounds);
    try testing.expectEqual(Status.gpu_slow, harness.status.load(.acquire));
}

test "a session that falls behind converts the newest window and skips the rest" {
    const session = try testing.allocator.create(FakeSession);
    defer testing.allocator.destroy(session);

    session.prepared_end = 0;
    session.prepared_first = 0;
    session.worker.origin = 0;
    session.worker.step_first = 0;
    session.worker.step_last = null;

    try testing.expect(session.step_newest(lead_samples - wideband_samples) == null);
    try testing.expectEqual(@as(?u64, 0), session.step_newest(lead_samples));

    session.worker.step_last = 0;

    const behind = lead_samples + 4 * hop_samples + wideband_samples;

    try testing.expectEqual(@as(?u64, 4), session.step_newest(behind));

    session.worker.step_last = 4;
    try testing.expect(session.step_newest(behind) == null);

    session.worker.step_last = null;
    session.worker.step_first = 7;
    try testing.expect(session.step_newest(behind) == null);
}
