const std = @import("std");

const assert = std.debug.assert;

pub const History = struct {
    gain: f32,
    period: u32,
};

const Best = struct {
    denominators: [2]f32,
    numerators: [2]f32,
    periods: [2]u32,
};

const Products = struct {
    first: f32,
    second: f32,
};

const Lags = struct {
    first: u32,
    second: u32,
};

const Pair = struct {
    left: []const f32,
    right: []const f32,
};

const Search = struct {
    correlations: []const f32,
    history: []const f32,
    length: u32,
};

const Candidate = struct {
    correlation: f32,
    energy: f32,
    lag: u32,
};

const Division = struct {
    divisor: u32,
    start: u32,
};

const Gain = struct {
    correlation: f32,
    energy: f32,
    lag_energy: f32,
};

pub const buffer_size: u32 = period_max + frame_size;
pub const frame_size: u32 = 960;
pub const lowpass_size: u32 = @divExact(buffer_size, 2);
pub const period_max: u32 = 768;
pub const period_min: u32 = 60;
pub const search_range: u32 = period_max - 3 * period_min;
const coarse_count: u32 = @divExact(frame_size, 4);
const coarse_lags: u32 = @divExact(search_range, 4);
const fine_count: u32 = @divExact(frame_size, 2);
const fine_lags: u32 = @divExact(search_range, 2);
const lag_total: u32 = frame_size + search_range;
const second_check = [16]u32{ 0, 0, 3, 2, 3, 2, 5, 2, 3, 2, 3, 2, 5, 2, 3, 2 };

comptime {
    assert(buffer_size == 1728);
    assert(search_range == 588);
    assert(lag_total % 4 == 0);
}

pub fn downsample(input: *const [buffer_size]f32, output: *[lowpass_size]f32) void {
    assert(input.len == 2 * output.len);
    assert(!std.math.isNan(input[0]));

    const half: f32 = 0.5;

    for (1..lowpass_size) |index| {
        const outer = input[2 * index - 1] + input[2 * index + 1];

        output[index] = half * (half * outer + input[2 * index]);
    }

    output[0] = half * (half * input[1] + input[0]);

    var correlations = autocorrelation(output);

    correlations[0] *= 1.0001;

    for (1..5) |lag| {
        const step: f32 = @floatFromInt(lag);
        const weight: f32 = 0.008 * step;

        correlations[lag] -= correlations[lag] * weight * weight;
    }

    const coefficients = coefficients_shape(predictor(&correlations));

    filter_five(output, &coefficients);
}

fn autocorrelation(signal: *const [lowpass_size]f32) [5]f32 {
    assert(signal.len > 4);
    assert(!std.math.isNan(signal[0]));

    const fast_count = lowpass_size - 4;
    var correlations: [5]f32 = undefined;

    for (&correlations, 0..) |*correlation, lag| {
        var sum: f32 = 0;

        for (0..fast_count) |index| {
            sum += signal[index] * signal[index + lag];
        }

        var tail: f32 = 0;

        for (lag + fast_count..lowpass_size) |index| {
            tail += signal[index] * signal[index - lag];
        }

        correlation.* = sum + tail;
    }

    return correlations;
}

fn predictor(correlations: *const [5]f32) [4]f32 {
    assert(correlations[0] >= 0);
    assert(!std.math.isNan(correlations[0]));

    var coefficients: [4]f32 = @splat(0);
    var residual = correlations[0];

    if (correlations[0] == 0) return coefficients;

    for (0..4) |order| {
        var sum: f32 = 0;

        for (0..order) |index| {
            sum += coefficients[index] * correlations[order - index];
        }

        sum += correlations[order + 1];

        const reflection = -sum / residual;

        coefficients[order] = reflection;

        for (0..(order + 1) >> 1) |index| {
            const low = coefficients[index];
            const high = coefficients[order - 1 - index];

            coefficients[index] = low + reflection * high;
            coefficients[order - 1 - index] = high + reflection * low;
        }

        residual = residual - reflection * reflection * residual;

        if (residual < 0.001 * correlations[0]) break;
    }

    return coefficients;
}

fn coefficients_shape(coefficients: [4]f32) [5]f32 {
    assert(!std.math.isNan(coefficients[0]));
    assert(coefficients.len == 4);

    const zero: f32 = 0.8;
    var shaped = coefficients;
    var taper: f32 = 1;

    for (&shaped) |*coefficient| {
        taper = 0.9 * taper;
        coefficient.* = coefficient.* * taper;
    }

    return .{
        shaped[0] + zero,
        shaped[1] + zero * shaped[0],
        shaped[2] + zero * shaped[1],
        shaped[3] + zero * shaped[2],
        zero * shaped[3],
    };
}

fn filter_five(signal: *[lowpass_size]f32, coefficients: *const [5]f32) void {
    assert(signal.len == lowpass_size);
    assert(!std.math.isNan(coefficients[0]));

    var memory: [5]f32 = @splat(0);

    for (signal) |*sample| {
        const input = sample.*;
        var sum = input;

        for (coefficients, memory) |coefficient, previous| {
            sum = sum + coefficient * previous;
        }

        const shifted = [5]f32{ input, memory[0], memory[1], memory[2], memory[3] };

        memory = shifted;
        sample.* = sum;
    }
}

pub fn search(lowpass: *const [lowpass_size]f32) i32 {
    assert(lowpass.len == lowpass_size);
    assert(!std.math.isNan(lowpass[0]));

    const target = lowpass[period_max >> 1 ..];
    var target_coarse: [coarse_count]f32 = undefined;
    var history_coarse: [@divExact(lag_total, 4)]f32 = undefined;
    var correlations: [fine_lags]f32 = undefined;

    for (&target_coarse, 0..) |*value, index| {
        value.* = target[2 * index];
    }

    for (&history_coarse, 0..) |*value, index| {
        value.* = lowpass[2 * index];
    }

    for (correlations[0..coarse_lags], 0..) |*correlation, lag| {
        const pair: Pair = .{
            .left = &target_coarse,
            .right = history_coarse[lag..][0..coarse_count],
        };

        correlation.* = inner_product(&pair);
    }

    const coarse = best_find(&.{
        .correlations = correlations[0..coarse_lags],
        .history = &history_coarse,
        .length = coarse_count,
    });

    for (&correlations, 0..) |*correlation, lag| {
        correlation.* = 0;

        if (!near_either(@intCast(lag), coarse)) continue;

        const sum = inner_product(
            &.{ .left = target[0..fine_count], .right = lowpass[lag..][0..fine_count] },
        );

        correlation.* = @max(-1, sum);
    }

    const fine = best_find(&.{
        .correlations = &correlations,
        .history = lowpass[0 .. fine_count + fine_lags],
        .length = fine_count,
    });

    const result = 2 * @as(i32, @intCast(fine.first)) - interpolation_offset(
        &correlations,
        fine.first,
    );

    assert(result >= -1);
    assert(result < 2 * fine_lags);

    return result;
}

fn near_either(lag: u32, best: Lags) bool {
    assert(lag < fine_lags);
    assert(best.first < coarse_lags);

    const first: i64 = @as(i64, lag) - 2 * @as(i64, best.first);
    const second: i64 = @as(i64, lag) - 2 * @as(i64, best.second);

    if (@abs(first) <= 2) return true;

    return @abs(second) <= 2;
}

fn interpolation_offset(correlations: *const [fine_lags]f32, best: u32) i32 {
    assert(best < fine_lags);
    assert(correlations.len == fine_lags);

    if (best == 0) return 0;
    if (best >= fine_lags - 1) return 0;

    const before = correlations[best - 1];
    const peak = correlations[best];
    const after = correlations[best + 1];
    const share: f32 = 0.7;

    if (after - before > share * (peak - before)) return 1;
    if (before - after > share * (peak - after)) return -1;

    return 0;
}

fn inner_product(pair: *const Pair) f32 {
    assert(pair.left.len == pair.right.len);
    assert(pair.left.len > 0);

    var sum: f32 = 0;

    for (pair.left, pair.right) |value_left, value_right| {
        sum = sum + value_left * value_right;
    }

    assert(!std.math.isNan(sum));

    return sum;
}

fn best_find(search_state: *const Search) Lags {
    assert(search_state.history.len >= search_state.correlations.len + search_state.length);
    assert(search_state.length > 0);

    const history = search_state.history;
    const length = search_state.length;

    var best: Best = .{
        .denominators = .{ 0, 0 },
        .numerators = .{ -1, -1 },
        .periods = .{ 0, 1 },
    };

    var energy: f32 = 1;

    for (history[0..length]) |value| {
        energy = energy + value * value;
    }

    for (search_state.correlations, 0..) |correlation, lag| {
        if (correlation > 0) {
            best_consider(
                &best,
                .{ .correlation = correlation, .energy = energy, .lag = @intCast(lag) },
            );
        }

        const entering = history[lag + length];
        const leaving = history[lag];

        energy += entering * entering - leaving * leaving;
        energy = @max(1, energy);
    }

    return .{ .first = best.periods[0], .second = best.periods[1] };
}

fn best_consider(best: *Best, candidate: Candidate) void {
    assert(candidate.correlation > 0);
    assert(candidate.energy >= 1);

    const energy = candidate.energy;
    var scaled = candidate.correlation;

    scaled *= 1e-12;

    const numerator = scaled * scaled;

    if (numerator * best.denominators[1] > best.numerators[1] * energy) {
        if (numerator * best.denominators[0] > best.numerators[0] * energy) {
            best.numerators[1] = best.numerators[0];
            best.denominators[1] = best.denominators[0];
            best.periods[1] = best.periods[0];
            best.numerators[0] = numerator;
            best.denominators[0] = energy;
            best.periods[0] = candidate.lag;
        } else {
            best.numerators[1] = numerator;
            best.denominators[1] = energy;
            best.periods[1] = candidate.lag;
        }
    }
}

pub fn doubling_remove(lowpass: *const [lowpass_size]f32, period: *u32, history: History) f32 {
    assert(period.* >= period_min);
    assert(period.* <= period_max + 1);

    const maximum = period_max >> 1;
    const minimum = period_min >> 1;
    const lag_start = @min(period.* >> 1, maximum - 1);
    const energies = energies_lagged(lowpass);
    const initial = dual_product(lowpass, .{ .first = 0, .second = lag_start });
    const energy = initial.first;

    var state: Doubling = .{
        .best_correlation = initial.second,
        .best_energy = energies[lag_start],
        .gain = gain_of(
            .{ .correlation = initial.second, .energy = energy, .lag_energy = energies[lag_start] },
        ),
        .period = lag_start,
    };

    const gain_initial = state.gain;

    for (2..16) |divisor| {
        const candidate = doubling_candidate(.{ .divisor = @intCast(divisor), .start = lag_start });

        if (candidate.first < minimum) break;

        const products = dual_product(lowpass, candidate);
        const correlation = 0.5 * (products.first + products.second);
        const lag_energy = 0.5 * (energies[candidate.first] + energies[candidate.second]);

        const candidate_gain = gain_of(
            .{ .correlation = correlation, .energy = energy, .lag_energy = lag_energy },
        );

        const threshold = doubling_threshold(&.{
            .candidate = candidate.first,
            .divisor = @intCast(divisor),
            .gain_initial = gain_initial,
            .history = history,
            .start = lag_start,
        });

        if (candidate_gain > threshold) {
            state = .{
                .best_correlation = correlation,
                .best_energy = lag_energy,
                .gain = candidate_gain,
                .period = candidate.first,
            };
        }
    }

    return doubling_finish(lowpass, &state, period);
}

const Doubling = struct {
    best_correlation: f32,
    best_energy: f32,
    gain: f32,
    period: u32,
};

fn energies_lagged(lowpass: *const [lowpass_size]f32) [(period_max >> 1) + 1]f32 {
    assert(lowpass.len == lowpass_size);
    assert(!std.math.isNan(lowpass[0]));

    const maximum = period_max >> 1;
    const count = frame_size >> 1;
    const signal = lowpass[maximum..][0..count];
    var energies: [maximum + 1]f32 = undefined;
    var energy = inner_product(&.{ .left = signal, .right = signal });

    energies[0] = energy;

    for (1..maximum + 1) |lag| {
        const entering = lowpass[maximum - lag];
        const leaving = signal[count - lag];

        energy = energy + entering * entering - leaving * leaving;
        energies[lag] = @max(0, energy);
    }

    return energies;
}

fn dual_product(lowpass: *const [lowpass_size]f32, lags: Lags) Products {
    assert(lags.first <= period_max >> 1);
    assert(lags.second <= period_max >> 1);

    const maximum = period_max >> 1;
    const count = frame_size >> 1;
    const signal = lowpass[maximum..][0..count];
    const first = lowpass[maximum - lags.first ..][0..count];
    const second = lowpass[maximum - lags.second ..][0..count];
    var products: Products = .{ .first = 0, .second = 0 };

    for (signal, first, second) |value, value_first, value_second| {
        products.first = products.first + value * value_first;
        products.second = products.second + value * value_second;
    }

    return products;
}

fn doubling_candidate(division: Division) Lags {
    assert(division.divisor >= 2);
    assert(division.divisor <= 15);
    assert(division.start < period_max >> 1);

    const divisor = division.divisor;
    const start = division.start;
    const first = @divFloor(2 * start + divisor, 2 * divisor);

    if (divisor == 2) {
        const maximum = period_max >> 1;
        const second = if (first + start > maximum) start else start + first;

        return .{ .first = first, .second = second };
    }

    const second = @divFloor(2 * second_check[divisor] * start + divisor, 2 * divisor);

    return .{ .first = first, .second = second };
}

const Threshold = struct {
    candidate: u32,
    divisor: u32,
    gain_initial: f32,
    history: History,
    start: u32,
};

fn doubling_threshold(threshold: *const Threshold) f32 {
    assert(threshold.divisor >= 2);
    assert(threshold.candidate > 0);

    const previous = threshold.history.period >> 1;
    const distance = @abs(@as(i64, threshold.candidate) - @as(i64, previous));
    var continuity: f32 = 0;

    if (distance <= 1) {
        continuity = threshold.history.gain;
    } else if (distance <= 2) {
        if (5 * threshold.divisor * threshold.divisor < threshold.start) {
            continuity = 0.5 * threshold.history.gain;
        }
    } else {
        continuity = 0;
    }

    const result: f32 = if (threshold.candidate < 3 * (period_min >> 1))
        @max(0.4, 0.85 * threshold.gain_initial - continuity)
    else
        @max(0.3, 0.7 * threshold.gain_initial - continuity);

    assert(result >= 0.3);

    return result;
}

fn doubling_finish(lowpass: *const [lowpass_size]f32, state: *const Doubling, period: *u32) f32 {
    assert(state.period > 0);
    assert(state.period <= period_max >> 1);

    const maximum = period_max >> 1;
    const count = frame_size >> 1;
    const signal = lowpass[maximum..][0..count];
    const correlation_best: f32 = @max(0, state.best_correlation);
    const energy_shifted: f32 = state.best_energy + 1;
    const gain_ratio: f32 = correlation_best / energy_shifted;
    var gain: f32 = if (state.best_energy <= correlation_best) 1 else gain_ratio;
    var correlations: [3]f32 = undefined;

    for (&correlations, 0..) |*correlation, offset| {
        const lag = state.period + @as(u32, @intCast(offset)) - 1;

        correlation.* = inner_product(
            &.{ .left = signal, .right = lowpass[maximum - lag ..][0..count] },
        );
    }

    const share: f32 = 0.7;
    const rise = correlations[2] - correlations[0];
    const fall = correlations[0] - correlations[2];
    const offset: i32 = if (rise > share * (correlations[1] - correlations[0]))
        1
    else if (fall > share * (correlations[1] - correlations[2]))
        -1
    else
        0;

    if (gain > state.gain) gain = state.gain;

    const doubled = 2 * @as(i32, @intCast(state.period)) + offset;

    period.* = @intCast(@max(doubled, @as(i32, period_min)));

    assert(gain <= 1);
    assert(!std.math.isNan(gain));

    return gain;
}

fn gain_of(gain: Gain) f32 {
    assert(gain.energy >= 0);
    assert(gain.lag_energy >= 0);
    assert(!std.math.isNan(gain.correlation));

    const product: f32 = 1 + gain.energy * gain.lag_energy;
    const root = @sqrt(@as(f64, product));
    const result: f32 = @floatCast(@as(f64, gain.correlation) / root);

    assert(!std.math.isNan(result));

    return result;
}

const testing = std.testing;

test "the predictor recovers a first-order autoregression" {
    const decay: f32 = 0.5;

    const correlations = [5]f32{
        1,
        decay,
        decay * decay,
        decay * decay * decay,
        decay * decay * decay * decay,
    };

    const coefficients = predictor(&correlations);

    try testing.expectApproxEqAbs(-decay, coefficients[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0), coefficients[1], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, 0), coefficients[3], 1e-6);
}

test "the search finds the period of a pulse train" {
    var history: [buffer_size]f32 = @splat(0);
    var lowpass: [lowpass_size]f32 = undefined;
    const period: u32 = 300;

    for (&history, 0..) |*sample, index| {
        const phase = index % period;

        if (phase < 8) sample.* = 1000 * @as(f32, @floatFromInt(8 - phase));
    }

    downsample(&history, &lowpass);

    var found = period_max - @as(u32, @intCast(search(&lowpass)));
    const gain = doubling_remove(&lowpass, &found, .{ .gain = 0, .period = 0 });

    try testing.expect(found >= period - 2);
    try testing.expect(found <= period + 2);
    try testing.expect(gain > 0.5);
}
