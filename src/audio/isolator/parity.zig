const std = @import("std");

const Enroller = @import("enroller.zig");
const Isolator = @import("../isolator.zig");
const Matrix = @import("matrix.zig");
const Separator = @import("separator.zig");
const Session = @import("session.zig");
const Speaker = @import("speaker.zig");
const Stream = @import("stream.zig");
const face_parity = @import("../../testing/face_parity.zig");
const tolerance = @import("../../testing/parity.zig").tolerance;

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const testing = std.testing;

pub const detector_lock_frame: u32 = 470;
pub const detector_samples: u32 = 91200;
pub const mixture_samples: u32 = 24000;
pub const model_directory = "models/voxlock";
pub const output_samples: u32 = 23552;
pub const wait_rounds_max: u32 = 600_000;
const enrollment_reference = @embedFile("fixtures/voxlock_enrollment.f16");
const output_reference = @embedFile("fixtures/voxlock_output.f16");
const state_reference = @embedFile("fixtures/voxlock_state.f16");

const Sampling = struct {
    count: u32,
    stride: u32,

    fn samples(sampling: Sampling) u32 {
        assert(sampling.count > 0);
        assert(sampling.stride > 0);

        const result = @divFloor(sampling.count + sampling.stride - 1, sampling.stride);

        assert(result > 0);

        return result;
    }
};

const heads_sampling: Sampling = .{
    .count = Speaker.bands * Speaker.heads * Speaker.head_size * Speaker.frames,
    .stride = 1021,
};

const magnitudes_sampling: Sampling = .{
    .count = Speaker.bins * Speaker.frames_enrollment,
    .stride = 97,
};

const state_sampling: Sampling = .{
    .count = Separator.repeats * Speaker.bands * 256,
    .stride = 97,
};

comptime {
    const magnitudes = magnitudes_sampling.samples();
    const heads = heads_sampling.samples();

    assert(enrollment_reference.len == 2 * (magnitudes + 2 * heads));
    assert(output_reference.len == 2 * output_samples);
    assert(state_reference.len == 2 * 2 * state_sampling.samples());
}

const Comparison = struct {
    difference_max: f32,
    excess_max: f32,

    const empty: Comparison = .{ .difference_max = 0, .excess_max = -std.math.inf(f32) };

    fn add(comparison: *Comparison, actual: f32, expected: f16) void {
        assert(std.math.isFinite(actual));
        assert(std.math.isFinite(expected));

        const difference = @abs(actual - @as(f32, expected));
        const allowed = face_parity.rounding_of(expected) + tolerance;

        comparison.difference_max = @max(comparison.difference_max, difference);
        comparison.excess_max = @max(comparison.excess_max, difference - allowed);
    }

    fn expect(comparison: *const Comparison, name: []const u8) !void {
        assert(name.len > 0);
        assert(comparison.difference_max >= 0);

        if (comparison.excess_max > 0) {
            std.log.err(
                "{s}: largest difference {e}, {e} past the reference rounding and tolerance",
                .{ name, comparison.difference_max, comparison.excess_max },
            );
        }

        try testing.expect(comparison.excess_max <= 0);
    }
};

const Wave = struct {
    period_first: u32,
    period_step: u32,
    seed: u32,
};

fn reference_at(reference: []const u8, index: u32) f16 {
    assert(reference.len % 2 == 0);
    assert(index * 2 + 2 <= reference.len);

    const bits = std.mem.readInt(u16, reference[index * 2 ..][0..2], .little);
    const result: f16 = @bitCast(bits);

    assert(std.math.isFinite(result));

    return result;
}

fn signal(target: []f32, wave: Wave) void {
    assert(wave.period_first > 1);
    assert(wave.seed != 0);
    assert(target.len <= std.math.maxInt(u32));

    var state = wave.seed;
    var phase: i64 = 0;

    for (target, 0..) |*value, index| {
        state = state *% 1664525 +% 1013904223;

        const noise = @as(i64, (state >> 9) & 0x7fff) - 16384;
        const step: i64 = @intCast((index >> 11) % 7);
        const period: i64 = wave.period_first + step * wave.period_step;

        phase = @mod(phase + 1, period);

        const pulse = @divFloor((2 * phase - period) * 8192, period);
        const whole: f64 = @floatFromInt(noise + pulse);

        value.* = @floatCast(whole * 0x1p-16);
    }
}

pub fn detector_signal(target: *[detector_samples]f32) void {
    assert(detector_samples == 91200);
    assert(target.len == detector_samples);

    const voice = target[detector_samples - 64000 ..];
    const murmur: Wave = .{ .period_first = 50, .period_step = 3, .seed = 0x0badc0de };

    signal(voice, .{ .period_first = 90, .period_step = 7, .seed = 0x5eed });
    std.mem.copyForwards(f32, target[24000..56000], voice[0..32000]);
    @memset(target[0..8000], 0);
    signal(target[8000..24000], murmur);
    signal(target[56000..59200], murmur);

    for (target[8000..24000]) |*sample| sample.* *= 0x1p-8;
    for (target[56000..59200]) |*sample| sample.* *= 0x1p-8;
}

pub fn enrollment_signal(target: *[Enroller.samples]f32) void {
    assert(target.len == 48000);
    assert(Enroller.samples == 48000);

    signal(target, .{ .period_first = 90, .period_step = 7, .seed = 0x5eed });
}

pub fn mixture_signal(target: *[mixture_samples]f32) void {
    assert(target.len == mixture_samples);
    assert(mixture_samples > Stream.window);

    signal(target, .{ .period_first = 70, .period_step = 5, .seed = 0x1234567 });
}

pub fn isolator_load(allocator: Allocator, parts: u32) !Isolator {
    assert(parts >= 1);
    assert(model_directory.len > 0);

    var isolator: Isolator = .of(&.{
        .allocator = allocator,
        .io = testing.io,
        .parts = parts,
        .path = model_directory,
    });

    isolator.setup();
    errdefer isolator.close();

    const session = isolator.session orelse return error.SessionMissing;

    try ready_wait(&isolator);
    session.stop();

    return isolator;
}

pub fn ready_wait(isolator: *const Isolator) !void {
    assert(isolator.session != null);
    assert(wait_rounds_max > 0);

    for (0..wait_rounds_max) |_| {
        if (isolator.ready()) return;

        try round_sleep();
    }

    return error.Timeout;
}

fn round_sleep() std.Io.Cancelable!void {
    try testing.io.sleep(.fromMicroseconds(200), .awake);
}

pub fn speaker_check(speaker: *const Speaker) !void {
    assert(speaker.keys[0][0].rows == Speaker.head_size);
    assert(speaker.values[0][0].columns == Speaker.head_size);

    const keys_first = magnitudes_sampling.samples();
    const values_first = keys_first + heads_sampling.samples();

    try magnitudes_compare(&speaker.magnitudes).expect("enrollment magnitudes");
    try heads_compare(&speaker.keys, keys_first).expect("keys");
    try heads_compare(&speaker.values, values_first).expect("values");
}

fn magnitudes_compare(magnitudes: *const Matrix) Comparison {
    assert(magnitudes.rows == Speaker.bins);
    assert(magnitudes.columns == Speaker.frames_enrollment);

    var comparison: Comparison = .empty;
    var index: u32 = 0;
    var reference: u32 = 0;

    while (index < magnitudes_sampling.count) : (index += magnitudes_sampling.stride) {
        const cell: Matrix.Cell = .{
            .column = index % magnitudes.columns,
            .row = @divFloor(index, magnitudes.columns),
        };

        comparison.add(magnitudes.get(cell), reference_at(enrollment_reference, reference));
        reference += 1;
    }

    assert(reference == magnitudes_sampling.samples());

    return comparison;
}

fn heads_compare(heads: *const [Speaker.bands][Speaker.heads]Matrix, first: u32) Comparison {
    assert(first > 0);
    assert(2 * (first + heads_sampling.samples()) <= enrollment_reference.len);

    var comparison: Comparison = .empty;
    var index: u32 = 0;
    var reference = first;

    while (index < heads_sampling.count) : (index += heads_sampling.stride) {
        comparison.add(head_value_at(heads, index), reference_at(enrollment_reference, reference));
        reference += 1;
    }

    assert(reference == first + heads_sampling.samples());

    return comparison;
}

fn head_value_at(heads: *const [Speaker.bands][Speaker.heads]Matrix, index: u32) f32 {
    assert(index < heads_sampling.count);
    assert(heads.len == Speaker.bands);

    const size = heads[0][0].rows * heads[0][0].columns;
    const head = @divFloor(index, size);
    const within = index % size;
    const matrix = &heads[@divFloor(head, Speaker.heads)][head % Speaker.heads];

    const cell: Matrix.Cell = .{
        .column = within % matrix.columns,
        .row = @divFloor(within, matrix.columns),
    };

    return matrix.get(cell);
}

pub fn output_check(output: []const f32) !void {
    assert(output.len == output_samples);
    assert(output_reference.len == 2 * output_samples);

    var comparison: Comparison = .empty;

    for (output, 0..) |sample, index| {
        comparison.add(sample, reference_at(output_reference, @intCast(index)));
    }

    try comparison.expect("isolated output");
}

pub fn state_check(separator: *const Separator) !void {
    assert(separator.hidden.len == state_sampling.count);
    assert(separator.cell.len == state_sampling.count);

    var comparison: Comparison = .empty;
    var reference: u32 = 0;

    for ([_][]const f32{ separator.hidden, separator.cell }) |values| {
        var index: u32 = 0;

        while (index < state_sampling.count) : (index += state_sampling.stride) {
            comparison.add(values[index], reference_at(state_reference, reference));
            reference += 1;
        }
    }

    assert(reference * 2 == state_reference.len);

    try comparison.expect("recurrent state");
}

pub fn separate(session: *Session, mixture: []const f32, output: []f32) u32 {
    assert(mixture.len <= std.math.maxInt(u32));
    assert(output.len >= mixture.len);

    var offset: u32 = 0;
    var written: u32 = 0;

    session.stream.start();
    session.separator.reset();

    while (offset < mixture.len) {
        const taken: u32 = @min(session.stream.room(), @as(u32, @intCast(mixture.len)) - offset);

        session.stream.push(mixture[offset..][0..taken]);
        offset += taken;
        written += batches_run(session, output[written..]);
    }

    assert(written <= mixture.len);

    return written;
}

fn batches_run(session: *Session, output: []f32) u32 {
    assert(session.outputs.len == Separator.frames_max * Stream.window);
    assert(output.len <= std.math.maxInt(u32));

    var written: u32 = 0;

    for (0..Stream.pending_max) |_| {
        const count = session.stream.frames();

        if (count == 0) break;

        const frames = session.outputs[0 .. count * Stream.window];

        session.separator.run(&session.speaker, &session.pool, &.{
            .count = count,
            .output = frames,
            .samples = session.stream.samples(count),
        });

        written += session.stream.finish(frames, output[written..]);
    }

    assert(written <= output.len);

    return written;
}
