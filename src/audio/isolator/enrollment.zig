const std = @import("std");

const assert = std.debug.assert;

const Enrollment = @This();

energies: [floor_frames]f32,
energy_count: u32,
energy_next: u32,
utterance: [samples]f32,
voiced: u32,

pub const frame_samples: u32 = 160;
pub const frames_needed: u32 = 300;
pub const samples: u32 = frames_needed * frame_samples;
const floor_frames: u32 = 200;
const history_min: u32 = 20;
const margin_db: f32 = 10;
const silence_db: f32 = -90;

comptime {
    assert(samples == 48000);
    assert(history_min <= floor_frames);
}

pub fn start(enrollment: *Enrollment) void {
    assert(enrollment.energies.len == floor_frames);
    assert(enrollment.utterance.len == samples);

    enrollment.energy_count = 0;
    enrollment.energy_next = 0;
    enrollment.voiced = 0;
}

pub fn complete(enrollment: *const Enrollment) bool {
    assert(enrollment.voiced <= frames_needed);
    assert(enrollment.energy_count <= floor_frames);

    return enrollment.voiced == frames_needed;
}

pub fn update(enrollment: *Enrollment, frame: *const [frame_samples]f32) void {
    assert(!enrollment.complete());
    assert(enrollment.energy_next < floor_frames);

    const energy = energy_of(frame);

    if (energy > silence_db) {
        enrollment.energies[enrollment.energy_next] = energy;
        enrollment.energy_next = (enrollment.energy_next + 1) % floor_frames;
        enrollment.energy_count = @min(enrollment.energy_count + 1, floor_frames);
    }

    if (enrollment.energy_count < history_min) return;
    if (energy < enrollment.floor() + margin_db) return;

    @memcpy(enrollment.utterance[enrollment.voiced * frame_samples ..][0..frame_samples], frame);
    enrollment.voiced += 1;

    assert(enrollment.voiced <= frames_needed);
}

fn floor(enrollment: *const Enrollment) f32 {
    assert(enrollment.energy_count >= history_min);
    assert(enrollment.energy_count <= floor_frames);

    var result: f32 = std.math.inf(f32);

    for (enrollment.energies[0..enrollment.energy_count]) |energy| result = @min(result, energy);

    return result;
}

fn energy_of(frame: *const [frame_samples]f32) f32 {
    assert(frame.len == frame_samples);
    assert(!std.math.isNan(frame[0]));

    var total: f32 = 0;

    for (frame) |sample| total += sample * sample;

    const mean: f32 = total / @as(f32, frame_samples);
    const result = 10 * std.math.log10(mean + 1e-10);

    assert(result > -101);

    return result;
}

const testing = std.testing;
const parity = @import("parity.zig");

test Enrollment {
    const enrollment = try testing.allocator.create(Enrollment);
    defer testing.allocator.destroy(enrollment);

    const audio = try testing.allocator.create([parity.detector_samples]f32);
    defer testing.allocator.destroy(audio);

    parity.detector_signal(audio);
    enrollment.start();

    var locked: ?u32 = null;

    for (0..@divExact(audio.len, frame_samples)) |index| {
        enrollment.update(audio[index * frame_samples ..][0..frame_samples]);

        if (enrollment.complete()) {
            locked = @intCast(index);
            break;
        }
    }

    const first = audio[150 * frame_samples ..][0..frame_samples];
    const last = audio[parity.detector_lock_frame * frame_samples ..][0..frame_samples];

    try testing.expectEqual(@as(?u32, parity.detector_lock_frame), locked);
    try testing.expectEqualSlices(f32, first, enrollment.utterance[0..frame_samples]);
    try testing.expectEqualSlices(f32, last, enrollment.utterance[samples - frame_samples ..]);
}
