const std = @import("std");

const assert = std.debug.assert;

const Biquad = @This();

feedback_first: f32,
feedback_second: f32,
forward_first: f32,
forward_second: f32,
forward_zero: f32,
state_first: f32,
state_second: f32,

pub const Kind = enum {
    band_pass,
    high_pass,
    high_shelf,
    low_pass,
    low_shelf,
    peaking,
};

pub const Design = struct {
    frequency: f32,
    gain_db: f32,
    kind: Kind,
    quality: f32,
};

const Polynomial = struct {
    first: f64,
    omega: f64,
    second: f64,
    zero: f64,
};

const Coefficients = struct {
    feedback_first: f64,
    feedback_second: f64,
    feedback_zero: f64,
    forward_first: f64,
    forward_second: f64,
    forward_zero: f64,
};

pub const flush_level: f32 = 1e-15;
pub const gain_db_max: f32 = 24;
pub const quality_butterworth: f32 = std.math.sqrt1_2;
pub const sample_rate: u32 = 48000;

comptime {
    assert(sample_rate % 100 == 0);
    assert(quality_butterworth > 0.7);
}

pub fn design(request: Design) Biquad {
    const nyquist: f32 = @floatFromInt(@divExact(sample_rate, 2));

    assert(request.frequency > 0);
    assert(request.frequency < nyquist);
    assert(request.quality > 0);
    assert(@abs(request.gain_db) <= gain_db_max);

    var result: Biquad = switch (request.kind) {
        .band_pass => normalized(&band_coefficients(request)),
        .high_pass, .low_pass => pass_design(request),
        .high_shelf, .low_shelf => normalized(&shelf_coefficients(request)),
        .peaking => normalized(&peaking_coefficients(request)),
    };

    result.state_first = 0;
    result.state_second = 0;

    assert(!std.math.isNan(result.forward_zero));

    return result;
}

pub fn retune(biquad: *Biquad, request: Design) void {
    assert(request.frequency > 0);
    assert(!std.math.isNan(biquad.state_first));
    assert(!std.math.isNan(biquad.state_second));

    const tuned = design(request);

    biquad.feedback_first = tuned.feedback_first;
    biquad.feedback_second = tuned.feedback_second;
    biquad.forward_first = tuned.forward_first;
    biquad.forward_second = tuned.forward_second;
    biquad.forward_zero = tuned.forward_zero;
}

pub fn process(biquad: *Biquad, sample: f32) f32 {
    assert(!std.math.isNan(sample));
    assert(!std.math.isNan(biquad.state_first));

    const result = biquad.forward_zero * sample + biquad.state_first;
    const recursion_first = biquad.feedback_first * result;
    const recursion_second = biquad.feedback_second * result;

    biquad.state_first = biquad.forward_first * sample - recursion_first + biquad.state_second;
    biquad.state_second = biquad.forward_second * sample - recursion_second;

    assert(!std.math.isNan(result));

    return result;
}

pub fn magnitude(biquad: *const Biquad, frequency: f32) f32 {
    const nyquist: f32 = @floatFromInt(@divExact(sample_rate, 2));

    assert(frequency > 0);
    assert(frequency < nyquist);

    const rate: f64 = @floatFromInt(sample_rate);
    const cycles: f64 = std.math.tau * @as(f64, frequency);
    const omega: f64 = cycles / rate;

    const numerator: f64 = response_of(&.{
        .first = biquad.forward_first,
        .omega = omega,
        .second = biquad.forward_second,
        .zero = biquad.forward_zero,
    });

    const denominator: f64 = response_of(&.{
        .first = biquad.feedback_first,
        .omega = omega,
        .second = biquad.feedback_second,
        .zero = 1,
    });

    const result: f32 = @floatCast(numerator / denominator);

    assert(result >= 0);

    return result;
}

pub fn residue(biquad: *const Biquad) f32 {
    assert(!std.math.isNan(biquad.state_first));
    assert(!std.math.isNan(biquad.state_second));

    const result = @abs(biquad.state_first) + @abs(biquad.state_second);

    assert(result >= 0);

    return result;
}

pub fn clear(biquad: *Biquad) void {
    assert(!std.math.isNan(biquad.state_first));
    assert(!std.math.isNan(biquad.state_second));

    biquad.state_first = 0;
    biquad.state_second = 0;
}

pub fn flush(biquad: *Biquad) void {
    const residue_before = biquad.residue();

    assert(std.math.isFinite(residue_before));

    if (residue_before >= flush_level) return;

    biquad.clear();

    assert(biquad.residue() == 0);
}

fn response_of(polynomial: *const Polynomial) f64 {
    assert(polynomial.omega > 0);
    assert(polynomial.omega < std.math.pi);

    const omega = polynomial.omega;

    const real = polynomial.zero + polynomial.first * @cos(omega) + polynomial.second * @cos(
        2 * omega,
    );

    const imaginary = -(polynomial.first * @sin(omega) + polynomial.second * @sin(2 * omega));
    const result = @sqrt(real * real + imaginary * imaginary);

    assert(result >= 0);

    return result;
}

fn pass_design(request: Design) Biquad {
    assert(request.kind == .high_pass or request.kind == .low_pass);
    assert(request.gain_db == 0);

    const rate: f32 = @floatFromInt(sample_rate);
    const cycles: f32 = std.math.tau * request.frequency;
    const omega = cycles / rate;
    const cosine = @cos(omega);
    const sine: f32 = @sin(omega);
    const quality_double: f32 = 2 * request.quality;
    const alpha = sine / quality_double;
    const norm: f32 = 1 + alpha;
    const high = request.kind == .high_pass;
    const shared: f32 = if (high) (1 + cosine) * 0.5 else (1 - cosine) * 0.5;
    const middle: f32 = if (high) -(1 + cosine) else 1 - cosine;

    return .{
        .feedback_first = -2 * cosine / norm,
        .feedback_second = (1 - alpha) / norm,
        .forward_first = middle / norm,
        .forward_second = shared / norm,
        .forward_zero = shared / norm,
        .state_first = 0,
        .state_second = 0,
    };
}

fn band_coefficients(request: Design) Coefficients {
    assert(request.kind == .band_pass);
    assert(request.gain_db == 0);

    const omega = omega_of(request.frequency);
    const alpha: f64 = @sin(omega) / (2 * @as(f64, request.quality));

    const result: Coefficients = .{
        .feedback_first = -2 * @cos(omega),
        .feedback_second = 1 - alpha,
        .feedback_zero = 1 + alpha,
        .forward_first = 0,
        .forward_second = -alpha,
        .forward_zero = alpha,
    };

    assert(result.feedback_zero > 1);

    return result;
}

fn shelf_coefficients(request: Design) Coefficients {
    assert(request.kind == .high_shelf or request.kind == .low_shelf);
    assert(request.quality > 0);

    const omega = omega_of(request.frequency);
    const cosine = @cos(omega);
    const amplitude = amplitude_of(request.gain_db);
    const slope = 2 * @sqrt(amplitude) * @sin(omega) / (2 * @as(f64, request.quality));
    const above = amplitude + 1;
    const below = amplitude - 1;
    const sign: f64 = if (request.kind == .low_shelf) 1 else -1;

    const result: Coefficients = .{
        .feedback_first = -2 * sign * (below + sign * above * cosine),
        .feedback_second = above + sign * below * cosine - slope,
        .feedback_zero = above + sign * below * cosine + slope,
        .forward_first = 2 * sign * amplitude * (below - sign * above * cosine),
        .forward_second = amplitude * (above - sign * below * cosine - slope),
        .forward_zero = amplitude * (above - sign * below * cosine + slope),
    };

    assert(result.feedback_zero > 0);

    return result;
}

fn peaking_coefficients(request: Design) Coefficients {
    assert(request.kind == .peaking);
    assert(request.quality > 0);

    const omega = omega_of(request.frequency);
    const cosine = @cos(omega);
    const amplitude: f64 = amplitude_of(request.gain_db);
    const alpha: f64 = @sin(omega) / (2 * @as(f64, request.quality));

    const result: Coefficients = .{
        .feedback_first = -2 * cosine,
        .feedback_second = 1 - alpha / amplitude,
        .feedback_zero = 1 + alpha / amplitude,
        .forward_first = -2 * cosine,
        .forward_second = 1 - alpha * amplitude,
        .forward_zero = 1 + alpha * amplitude,
    };

    assert(result.feedback_zero > 0);

    return result;
}

fn normalized(coefficients: *const Coefficients) Biquad {
    assert(coefficients.feedback_zero > 0);
    assert(!std.math.isNan(coefficients.forward_zero));

    const norm = coefficients.feedback_zero;

    return .{
        .feedback_first = @floatCast(coefficients.feedback_first / norm),
        .feedback_second = @floatCast(coefficients.feedback_second / norm),
        .forward_first = @floatCast(coefficients.forward_first / norm),
        .forward_second = @floatCast(coefficients.forward_second / norm),
        .forward_zero = @floatCast(coefficients.forward_zero / norm),
        .state_first = 0,
        .state_second = 0,
    };
}

fn omega_of(frequency: f32) f64 {
    const rate: f64 = @floatFromInt(sample_rate);

    assert(frequency > 0);
    assert(frequency < rate / 2);

    return std.math.tau * @as(f64, frequency) / rate;
}

fn amplitude_of(gain_db: f32) f64 {
    assert(@abs(gain_db) <= gain_db_max);
    assert(!std.math.isNan(gain_db));

    return std.math.pow(f64, 10, @as(f64, gain_db) / 40);
}

const testing = std.testing;

const Tone = struct {
    amplitude: f32,
    frequency: f32,
};

const decibel_tolerance: f32 = 0.01;
const nyquist_near: f32 = 23_000;
const shelf_far: f32 = 5;

fn decibels_of(ratio: f32) f32 {
    assert(ratio > 0);
    assert(!std.math.isNan(ratio));

    return 20 * @log10(ratio);
}

fn gain_measured(biquad: *Biquad, tone: Tone) f32 {
    assert(tone.frequency > 0);
    assert(tone.amplitude > 0);

    const rate: f64 = @floatFromInt(sample_rate);
    var real: f64 = 0;
    var imaginary: f64 = 0;

    for (0..2 * sample_rate) |index| {
        const position: f64 = @floatFromInt(index);
        const angle = std.math.tau * @as(f64, tone.frequency) * position / rate;
        const input: f32 = @floatCast(@as(f64, tone.amplitude) * @sin(angle));
        const output: f64 = biquad.process(input);

        if (index < sample_rate) continue;

        real += output * @cos(angle);
        imaginary += output * @sin(angle);
    }

    const amplitude: f64 = 2 * @sqrt(real * real + imaginary * imaginary) / rate;
    const result: f32 = @floatCast(amplitude / tone.amplitude);

    assert(result > 0);

    return result;
}

test "a peaking band reaches its gain at its centre and leaves the far ends alone" {
    for ([_]f32{ -12, -3, 6, 12 }) |gain_db| {
        var biquad = design(.{
            .frequency = 1000,
            .gain_db = gain_db,
            .kind = .peaking,
            .quality = 1,
        });

        try testing.expectApproxEqAbs(gain_db, decibels_of(biquad.magnitude(1000)), 1e-3);
        try testing.expectApproxEqAbs(@as(f32, 0), decibels_of(biquad.magnitude(shelf_far)), 0.02);

        const far = decibels_of(biquad.magnitude(nyquist_near));

        try testing.expectApproxEqAbs(@as(f32, 0), far, 0.05);

        const tone: Tone = .{ .amplitude = 0.1, .frequency = 1000 };
        const measured = decibels_of(gain_measured(&biquad, tone));

        try testing.expectApproxEqAbs(gain_db, measured, decibel_tolerance);
    }
}

test "a shelf reaches its gain at the shelved end, half of it at its corner, and none beyond" {
    for ([_]Kind{ .low_shelf, .high_shelf }) |kind| {
        for ([_]f32{ -12, 4, 12 }) |gain_db| {
            const corner: f32 = if (kind == .low_shelf) 120 else 8000;

            var biquad = design(.{
                .frequency = corner,
                .gain_db = gain_db,
                .kind = kind,
                .quality = quality_butterworth,
            });

            const shelved: f32 = if (kind == .low_shelf) shelf_far else nyquist_near;
            const flat: f32 = if (kind == .low_shelf) nyquist_near else shelf_far;
            const half_db = gain_db * 0.5;

            try testing.expectApproxEqAbs(half_db, decibels_of(biquad.magnitude(corner)), 1e-3);
            try testing.expectApproxEqAbs(gain_db, decibels_of(biquad.magnitude(shelved)), 0.1);
            try testing.expectApproxEqAbs(@as(f32, 0), decibels_of(biquad.magnitude(flat)), 0.1);

            const tone: Tone = .{ .amplitude = 0.1, .frequency = corner };
            const measured = decibels_of(gain_measured(&biquad, tone));

            try testing.expectApproxEqAbs(half_db, measured, decibel_tolerance);
        }
    }
}

test "a band pass peaks at unity on its centre and falls away a decade off" {
    const band = design(.{ .frequency = 1000, .gain_db = 0, .kind = .band_pass, .quality = 4 });

    try testing.expectApproxEqAbs(@as(f32, 1), band.magnitude(1000), 1e-4);
    try testing.expect(band.magnitude(100) < 0.03);
    try testing.expect(band.magnitude(10000) < 0.03);
    try testing.expect(band.magnitude(1130) > 0.7);
}

test "a band at zero gain passes every frequency unchanged" {
    for ([_]Kind{ .low_shelf, .peaking, .high_shelf }) |kind| {
        const biquad = design(.{
            .frequency = 1000,
            .gain_db = 0,
            .kind = kind,
            .quality = quality_butterworth,
        });

        for ([_]f32{ 20, 120, 1000, 8000, 20_000 }) |frequency| {
            try testing.expectApproxEqAbs(@as(f32, 1), biquad.magnitude(frequency), 1e-6);
        }
    }
}

test "retuning keeps the state, so a changed band continues without a step" {
    var biquad = design(.{ .frequency = 250, .gain_db = 6, .kind = .peaking, .quality = 0.7 });

    for (0..480) |index| {
        const position: f32 = @floatFromInt(index);

        _ = biquad.process(0.5 * @sin(position * 0.03));
    }

    const state_first = biquad.state_first;
    const state_second = biquad.state_second;

    biquad.retune(.{ .frequency = 250, .gain_db = 6.5, .kind = .peaking, .quality = 0.7 });

    try testing.expectEqual(state_first, biquad.state_first);
    try testing.expectEqual(state_second, biquad.state_second);
    try testing.expect(biquad.residue() > 0);

    biquad.clear();

    try testing.expectEqual(@as(f32, 0), biquad.residue());
}

test "a filter left in silence flushes to exact zero, where an unflushed one holds a subnormal" {
    const request: Design = .{ .frequency = 60, .gain_db = 0, .kind = .band_pass, .quality = 8 };

    var flushed = design(request);
    var kept = design(request);

    _ = flushed.process(1);
    _ = kept.process(1);

    for (0..2000) |_| {
        for (0..480) |_| {
            _ = flushed.process(0);
            _ = kept.process(0);
        }

        flushed.flush();

        const left = flushed.residue();

        try testing.expect(left == 0 or left >= flush_level);
    }

    try testing.expectEqual(@as(f32, 0), flushed.residue());
    try testing.expect(kept.residue() > 0);
    try testing.expect(kept.residue() < std.math.floatMin(f32));
}
