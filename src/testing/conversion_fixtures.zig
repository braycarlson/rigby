const std = @import("std");

const assert = std.debug.assert;

pub const Section = enum {
    adapted,
    code_margins,
    codes,
    condition,
    converted,
    fbank,
    initial,
    kept,
    latent,
    log_mel,
    modulation,
    pooled,
    prenet,
    projected,
    speaker,
    token_margins,
    tokens,
};

pub const Sampled = struct {
    size: u32,
    stride: u32,
    values: []align(1) const f32,

    pub fn at(sampled: *const Sampled, index: u32) f32 {
        assert(index < sampled.values.len);
        assert(index * sampled.stride < sampled.size);

        const result = sampled.values[index];

        assert(std.math.isFinite(result));

        return result;
    }
};

const Part = struct {
    section: Section,
    size: u32,
    stride: u32,
};

const clip_parts = [_]Part{
    .{ .section = .fbank, .size = 318 * 80, .stride = 13 },
    .{ .section = .speaker, .size = 192, .stride = 1 },
    .{ .section = .condition, .size = 128 * 161, .stride = 11 },
    .{ .section = .initial, .size = 161 * 512, .stride = 41 },
    .{ .section = .modulation, .size = 19_456, .stride = 7 },
};

const window_parts = [_]Part{
    .{ .section = .log_mel, .size = 128 * 240, .stride = 13 },
    .{ .section = .pooled, .size = 30 * 1280, .stride = 13 },
    .{ .section = .tokens, .size = 30, .stride = 1 },
    .{ .section = .token_margins, .size = 30, .stride = 1 },
    .{ .section = .adapted, .size = 1024 * 120, .stride = 61 },
    .{ .section = .latent, .size = 1024 * 120, .stride = 61 },
    .{ .section = .projected, .size = 8 * 120, .stride = 1 },
    .{ .section = .codes, .size = 120, .stride = 1 },
    .{ .section = .code_margins, .size = 120, .stride = 1 },
    .{ .section = .prenet, .size = 1024 * 120, .stride = 61 },
    .{ .section = .converted, .size = 1024 * 120, .stride = 61 },
    .{ .section = .kept, .size = 2240, .stride = 1 },
};

const step_parts = [_]Part{
    .{ .section = .tokens, .size = 30, .stride = 1 },
    .{ .section = .token_margins, .size = 30, .stride = 1 },
    .{ .section = .codes, .size = 120, .stride = 1 },
    .{ .section = .code_margins, .size = 120, .stride = 1 },
    .{ .section = .kept, .size = 2240, .stride = 1 },
};

pub const window_steps = [_]u32{ 0, 18 };
pub const steps_count: u32 = 20;
pub const clip_samples: u32 = 51_200;
pub const source_samples: u32 = 38_400;
const header_bytes: u32 = 44;
const outputs = @embedFile("../engine/fixtures/conversion/outputs.f32");
const clip_wave = @embedFile("../engine/fixtures/conversion/clip.wav");
const source_wave = @embedFile("../engine/fixtures/conversion/source.wav");
const clip_size = parts_size(&clip_parts);
const window_size = parts_size(&window_parts);
const step_size = parts_size(&step_parts);

comptime {
    assert(outputs.len == 4 * (clip_size + 2 * window_size + steps_count * step_size));
    assert(clip_wave.len == header_bytes + 2 * clip_samples);
    assert(source_wave.len == header_bytes + 2 * source_samples);
}

fn sampled_count(part: Part) u32 {
    assert(part.stride > 0);
    assert(part.size > 0);

    return @divFloor(part.size + part.stride - 1, part.stride);
}

fn parts_size(comptime parts: []const Part) u32 {
    comptime assert(parts.len > 0);

    var total: u32 = 0;

    for (parts) |part| total += sampled_count(part);

    assert(total >= parts.len);

    return total;
}

fn floats() []align(1) const f32 {
    assert(outputs.len % 4 == 0);
    assert(outputs.len > 0);

    return std.mem.bytesAsSlice(f32, outputs);
}

fn sampled_find(parts: []const Part, section: Section, first: u32) Sampled {
    assert(parts.len > 0);
    assert(first < floats().len);

    var offset = first;

    for (parts) |part| {
        const count = sampled_count(part);

        if (part.section == section) {
            const values = floats()[offset..][0..count];

            return .{ .size = part.size, .stride = part.stride, .values = values };
        }

        offset += count;
    }

    unreachable;
}

pub fn clip(section: Section) Sampled {
    assert(clip_size > 0);
    assert(floats().len > clip_size);

    return sampled_find(&clip_parts, section, 0);
}

pub fn window(section: Section, index: u32) Sampled {
    assert(index < window_steps.len);
    assert(window_size > 0);

    return sampled_find(&window_parts, section, clip_size + index * window_size);
}

pub fn step(section: Section, index: u32) Sampled {
    assert(index < steps_count);
    assert(step_size > 0);

    const first = clip_size + 2 * window_size + index * step_size;

    return sampled_find(&step_parts, section, first);
}

pub fn source_sample(index: u32) f32 {
    assert(index < source_samples);
    assert(std.mem.eql(u8, source_wave[36..40], "data"));

    return wave_sample(source_wave, index);
}

pub fn clip_sample(index: u32) f32 {
    assert(index < clip_samples);
    assert(std.mem.eql(u8, clip_wave[36..40], "data"));

    return wave_sample(clip_wave, index);
}

fn wave_sample(wave: []const u8, index: u32) f32 {
    assert(wave.len > header_bytes);
    assert(header_bytes + 2 * index + 2 <= wave.len);

    const bytes = wave[header_bytes + 2 * index ..][0..2];
    const value: f32 = @floatFromInt(std.mem.readInt(i16, bytes, .little));
    const result = value / 32768.0;

    assert(@abs(result) <= 1);

    return result;
}

pub fn window_fill(index: u32, samples: []f32) void {
    assert(index < steps_count);
    assert(samples.len == source_samples);

    const history: i64 = 34_560;
    const start = @as(i64, index) * 1920 - history;

    for (samples, 0..) |*sample, offset| {
        const position = start + @as(i64, @intCast(offset));
        const inside = position >= 0 and position < source_samples;

        sample.* = if (inside) source_sample(@intCast(position)) else 0;
    }
}
