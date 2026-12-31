const std = @import("std");

const engine = @import("../../engine.zig");

const AdaptiveFilter = @import("adaptive_filter.zig");
const bind = @import("bind.zig");
const Network = @import("network.zig");

const assert = std.debug.assert;
const gguf = engine.gguf;

const Cascade = @This();

estimate_history: [hop_samples]f32,
error_history: [hop_samples]f32,
filter: AdaptiveFilter,
input_count: u32,
microphone_queue: [input_capacity]f32,
network: Network,
output_count: u32,
output_queue: [output_capacity]f32,
overlap: [Network.window_samples]f32,
reference_queue: [input_capacity]f32,

pub const Frame = struct {
    microphone: *const [frame_samples]f32,
    reference: *const [frame_samples]f32,
};

pub const Filtered = struct {
    cleaned: *const [hop_samples]f32,
    estimate: *const [hop_samples]f32,
};

pub const frame_samples: u32 = 160;
pub const hop_samples: u32 = Network.hop_samples;
pub const latency_samples: u32 = hop_samples + lead_samples;
const input_capacity: u32 = hop_samples + frame_samples;
const lead_samples: u32 = 224;
const output_capacity: u32 = lead_samples + hop_samples + frame_samples;

comptime {
    assert(AdaptiveFilter.hop_samples == hop_samples);
    assert(latency_samples == 3 * frame_samples);
    assert(lead_samples == lead_needed());
}

pub fn init(cascade: *Cascade, file: *const gguf.File) bind.Error!void {
    assert(file.tensor_count > 0);
    assert(cascade.overlap.len == Network.window_samples);

    try cascade.filter.init(file);
    try cascade.network.init(file);

    cascade.reset();
}

pub fn reset(cascade: *Cascade) void {
    assert(cascade.output_queue.len == output_capacity);
    assert(cascade.microphone_queue.len == input_capacity);

    cascade.filter.reset();
    cascade.network.reset();
    @memset(&cascade.estimate_history, 0);
    @memset(&cascade.error_history, 0);
    @memset(&cascade.overlap, 0);
    @memset(cascade.output_queue[0..lead_samples], 0);
    cascade.input_count = 0;
    cascade.output_count = lead_samples;

    assert(cascade.output_count + cascade.input_count == lead_samples);
}

pub fn process(cascade: *Cascade, frame: Frame, output: *[frame_samples]f32) void {
    assert(cascade.input_count < hop_samples);
    assert(cascade.output_count + cascade.input_count >= lead_samples);

    @memcpy(cascade.microphone_queue[cascade.input_count..][0..frame_samples], frame.microphone);
    @memcpy(cascade.reference_queue[cascade.input_count..][0..frame_samples], frame.reference);
    cascade.input_count += frame_samples;

    if (cascade.input_count >= hop_samples) cascade.queues_advance();

    assert(cascade.output_count >= frame_samples);

    const left = cascade.output_count - frame_samples;
    const queue = &cascade.output_queue;

    @memcpy(output, queue[0..frame_samples]);
    std.mem.copyForwards(f32, queue[0..left], queue[frame_samples..][0..left]);
    cascade.output_count = left;

    assert(cascade.output_count + cascade.input_count == lead_samples);
}

fn queues_advance(cascade: *Cascade) void {
    assert(cascade.input_count >= hop_samples);
    assert(cascade.output_count + hop_samples <= output_capacity);

    const produced = cascade.output_queue[cascade.output_count..][0..hop_samples];
    const kept = cascade.input_count - hop_samples;
    const microphone = &cascade.microphone_queue;
    const reference = &cascade.reference_queue;

    const hop: AdaptiveFilter.Hop = .{
        .microphone = microphone[0..hop_samples],
        .reference = reference[0..hop_samples],
    };

    cascade.hop_process(hop, produced);
    std.mem.copyForwards(f32, microphone[0..kept], microphone[hop_samples..][0..kept]);
    std.mem.copyForwards(f32, reference[0..kept], reference[hop_samples..][0..kept]);
    cascade.input_count = kept;
    cascade.output_count += hop_samples;

    assert(cascade.input_count < hop_samples);
}

pub fn hop_process(cascade: *Cascade, hop: AdaptiveFilter.Hop, output: *[hop_samples]f32) void {
    assert(@intFromPtr(hop.microphone) != @intFromPtr(output));
    assert(!std.math.isNan(hop.microphone[0]));

    var cleaned: [hop_samples]f32 = undefined;
    var estimate: [hop_samples]f32 = undefined;

    cascade.filter.process(hop, &cleaned);

    for (&estimate, hop.microphone, cleaned) |*value, captured, remaining| {
        value.* = captured - remaining;
    }

    cascade.residual_suppress(.{ .cleaned = &cleaned, .estimate = &estimate }, output);

    assert(!std.math.isNan(output[0]));
}

pub fn residual_suppress(cascade: *Cascade, filtered: Filtered, output: *[hop_samples]f32) void {
    assert(@intFromPtr(filtered.cleaned) != @intFromPtr(output));
    assert(!std.math.isNan(filtered.estimate[0]));

    var microphone: [Network.window_samples]f32 = undefined;
    var reference: [Network.window_samples]f32 = undefined;

    @memcpy(microphone[0..hop_samples], &cascade.error_history);
    @memcpy(microphone[hop_samples..], filtered.cleaned);
    @memcpy(reference[0..hop_samples], &cascade.estimate_history);
    @memcpy(reference[hop_samples..], filtered.estimate);
    @memcpy(&cascade.error_history, filtered.cleaned);
    @memcpy(&cascade.estimate_history, filtered.estimate);

    const windows: Network.Windows = .{ .microphone = &microphone, .reference = &reference };
    var frame: [Network.window_samples]f32 = undefined;

    cascade.network.process(windows, &frame);

    for (&cascade.overlap, frame) |*sum, value| sum.* += value;

    @memcpy(output, cascade.overlap[0..hop_samples]);
    std.mem.copyForwards(f32, cascade.overlap[0..hop_samples], cascade.overlap[hop_samples..]);
    @memset(cascade.overlap[hop_samples..], 0);

    assert(!std.math.isNan(output[0]));
}

fn lead_needed() u32 {
    comptime assert(hop_samples > frame_samples);
    comptime assert(frame_samples > 0);

    var result: u32 = 0;
    var position: u32 = 0;

    for (0..hop_samples) |_| {
        position += frame_samples;
        result = @max(result, position % hop_samples);
    }

    assert(result < hop_samples);

    return result;
}
