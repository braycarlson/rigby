const std = @import("std");

const fuzz = @import("testing/fuzz.zig");
const chunk = @import("png/chunk.zig");
const fixtures = @import("png/fixtures.zig");
const Image = @import("png/image.zig");
const png = @import("png.zig");
const Writer = @import("png/writer.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.png_fuzz);

const Source = enum {
    fixture,
    noise,
    synthesized,
};

const Outcome = union(enum) {
    decoded,
    failed: png.Error,
};

const Run = struct {
    canary: u8,
    output_alpha: ?[]u8,
    output_rgb: []u8,
    scratch: []u8,
};

const Bounds = struct {
    output_size: u32,
    scratch_size: u32,
};

pub const State = struct {
    runs: [2 * run_bytes]u8,
    storage: [2 * input_bytes_max + raw_bytes_max]u8,
};

const Shape = struct {
    bit_depth: u8,
    color: Image.Color,
};

const Tally = struct {
    decoded: u32,
    failed: [error_names.len]u32,
};

const Workspace = struct {
    input: []u8,
    raw: []u8,
    synthesized: []u8,
};

const error_names = @typeInfo(png.Error).error_set.error_names.?;
const alpha_bytes_max: u32 = 64 * 64;
const canary_first: u8 = 0x00;
const canary_second: u8 = 0xFF;
const dimension_synthesized_max: u32 = 24;
const input_bytes_max: u32 = 16 * 1024;
const noise_bytes_max: u32 = 1024;
const output_bytes_max: u32 = 64 * 64 * 3;
const raw_bytes_max: u32 = 8 * 1024;
const scratch_bytes_max: u32 = 64 * 1024;
const size_perturbation_max: u32 = 3;
const source_weights: fuzz.EnumWeightsType(Source) = .{ 7, 1, 8 };
const text_ancillary = "fuzz";

const shapes = [_]Shape{
    .{ .bit_depth = 1, .color = .gray },
    .{ .bit_depth = 2, .color = .gray },
    .{ .bit_depth = 4, .color = .gray },
    .{ .bit_depth = 8, .color = .gray },
    .{ .bit_depth = 16, .color = .gray },
    .{ .bit_depth = 8, .color = .rgb },
    .{ .bit_depth = 16, .color = .rgb },
    .{ .bit_depth = 1, .color = .palette },
    .{ .bit_depth = 2, .color = .palette },
    .{ .bit_depth = 4, .color = .palette },
    .{ .bit_depth = 8, .color = .palette },
    .{ .bit_depth = 8, .color = .gray_alpha },
    .{ .bit_depth = 16, .color = .gray_alpha },
    .{ .bit_depth = 8, .color = .rgba },
    .{ .bit_depth = 16, .color = .rgba },
};

comptime {
    assert(canary_first != canary_second);
    assert(fixtures.encoded_size_max + fuzz.mutations_max * 64 <= input_bytes_max);
    assert(noise_bytes_max <= input_bytes_max);
    assert(dimension_synthesized_max * dimension_synthesized_max * 3 <= output_bytes_max);
    assert(alpha_bytes_max * 3 == output_bytes_max);

    for (shapes) |shape| assert(Image.depth_valid(shape.color, shape.bit_depth));
}

pub fn main(state: *State, arguments: fuzz.Arguments) !void {
    assert(arguments.events_max >= 1);
    assert(fixtures.all.len > 0);

    var prng = std.Random.DefaultPrng.init(arguments.seed);
    const random = prng.random();
    const storage = &state.storage;

    const workspace: Workspace = .{
        .input = storage[0..input_bytes_max],
        .raw = storage[input_bytes_max..][0..raw_bytes_max],
        .synthesized = storage[input_bytes_max + raw_bytes_max ..][0..input_bytes_max],
    };

    const runs = runs_of(&state.runs);
    var tally: Tally = .{ .decoded = 0, .failed = @splat(0) };

    for (&fixtures.all) |*fixture| try fixture_check(fixture, &runs);

    for (0..arguments.events_max) |_| {
        const bytes = try input_generate(random, &workspace);

        switch (try event_check(bytes, &runs)) {
            .decoded => tally.decoded += 1,
            .failed => |err| tally.failed[error_index(err)] += 1,
        }
    }

    tally_report(&tally, arguments.events_max);
}

const run_bytes = alpha_bytes_max + output_bytes_max + scratch_bytes_max;

fn runs_of(runs_storage: []u8) [2]Run {
    assert(runs_storage.len == 2 * run_bytes);
    assert(canary_first != canary_second);

    var runs: [2]Run = undefined;

    for (&runs, [_]u8{ canary_first, canary_second }, 0..) |*run, canary, index| {
        const region = runs_storage[index * run_bytes ..][0..run_bytes];
        const alpha = region[output_bytes_max + scratch_bytes_max ..];

        run.* = .{
            .canary = canary,
            .output_alpha = if (index == 1) alpha else null,
            .output_rgb = region[0..output_bytes_max],
            .scratch = region[output_bytes_max..][0..scratch_bytes_max],
        };
    }

    assert(runs[0].output_alpha == null);
    assert(runs[1].output_alpha.?.len == alpha_bytes_max);

    return runs;
}

fn fixture_check(fixture: *const fixtures.Fixture, runs: *const [2]Run) !void {
    assert(fixture.encoded.len <= input_bytes_max);
    assert(runs[0].output_rgb.len >= fixture.pixels.len);

    const outcome = try event_check(fixture.encoded, runs);
    const decoded = runs[0].output_rgb[0..fixture.pixels.len];

    try std.testing.expect(outcome == .decoded);
    try std.testing.expectEqualSlices(u8, fixture.pixels, decoded);
}

fn input_generate(random: std.Random, workspace: *const Workspace) Writer.Error![]const u8 {
    assert(workspace.input.len == input_bytes_max);
    assert(workspace.synthesized.len == input_bytes_max);

    switch (fuzz.random_enum_weighted(random, Source, source_weights)) {
        .fixture => {
            const fixture = fuzz.random_from_slice(random, fixtures.Fixture, &fixtures.all);

            return mutated_of(random, fixture.encoded, workspace.input);
        },
        .noise => return noise_of(random, workspace.input),
        .synthesized => {
            const image = try synthesize(random, workspace);

            if (random.boolean()) return image;

            return mutated_of(random, image, workspace.input);
        },
    }
}

fn mutated_of(random: std.Random, source: []const u8, input: []u8) []const u8 {
    assert(source.len + fuzz.mutations_max * 64 <= input.len);
    assert(input.len == input_bytes_max);

    const bytes = fuzz.mutate(random, source, input);

    if (random.boolean()) checksums_repair(bytes);

    return bytes;
}

fn noise_of(random: std.Random, input: []u8) []const u8 {
    assert(input.len == input_bytes_max);
    assert(noise_bytes_max <= input.len);

    const bytes = fuzz.random_bytes(random, input[0..noise_bytes_max]);

    if (bytes.len >= chunk.signature.len) {
        if (random.boolean()) @memcpy(bytes[0..chunk.signature.len], chunk.signature);
    }

    return bytes;
}

fn checksums_repair(bytes: []u8) void {
    assert(bytes.len <= input_bytes_max);
    assert(chunk.overhead > 0);

    if (bytes.len < chunk.signature.len) return;

    var offset: u32 = chunk.signature.len;

    for (0..@divFloor(bytes.len, chunk.overhead) + 1) |_| {
        if (bytes.len - offset < chunk.overhead) return;

        const length = std.mem.readInt(u32, bytes[offset..][0..4], .big);

        if (length > bytes.len - offset - chunk.overhead) return;

        const checksum = chunk.checksum_of(bytes[offset + 4 ..][0 .. 4 + length]);

        std.mem.writeInt(u32, bytes[offset + 8 + length ..][0..4], checksum, .big);

        offset += chunk.overhead + length;
    }
}

fn synthesize(random: std.Random, workspace: *const Workspace) Writer.Error![]const u8 {
    assert(workspace.synthesized.len == input_bytes_max);
    assert(workspace.raw.len == raw_bytes_max);

    const shape = fuzz.random_from_slice(random, Shape, &shapes);
    var writer = try Writer.init(workspace.synthesized);
    var palette_count: u32 = 0;

    const fields: Writer.Fields = .{
        .bit_depth = shape.bit_depth,
        .color = @backingInt(shape.color),
        .height = 1 + random.uintLessThan(u32, dimension_synthesized_max),
        .interlaced = random.boolean(),
        .width = 1 + random.uintLessThan(u32, dimension_synthesized_max),
    };

    try writer.header(fields);

    if (shape.color == .palette) {
        if (random.uintLessThan(u32, 16) != 0) {
            palette_count = try palette_write(random, &writer, shape);
        }
    }

    if (random.uintLessThan(u32, 4) == 0) {
        const transparency: Transparency = .{ .palette_count = palette_count, .shape = shape };

        try transparency_write(random, &writer, transparency);
    }

    if (random.uintLessThan(u32, 4) == 0) try writer.write(chunk.kind_of("tEXt"), text_ancillary);

    const image = image_of(shape, fields);

    try writer.stored(rows_synthesize(random, &image, workspace.raw));
    try writer.write(chunk.kind_end, "");

    return writer.written();
}

fn palette_write(random: std.Random, writer: *Writer, shape: Shape) Writer.Error!u32 {
    assert(shape.color == .palette);
    assert(shape.bit_depth <= 8);

    const count_max = @as(u32, 1) << @intCast(shape.bit_depth);
    const count = if (random.boolean()) count_max else 1 + random.uintLessThan(u32, count_max);
    var data: [Image.palette_count_max * 3]u8 = undefined;

    random.bytes(data[0 .. count * 3]);

    try writer.write(chunk.kind_palette, data[0 .. count * 3]);

    assert(count <= Image.palette_count_max);

    return count;
}

const Transparency = struct {
    palette_count: u32,
    shape: Shape,
};

fn transparency_write(
    random: std.Random,
    writer: *Writer,
    transparency: Transparency,
) Writer.Error!void {
    assert(transparency.palette_count <= Image.palette_count_max);
    assert(Image.depth_valid(transparency.shape.color, transparency.shape.bit_depth));

    var data: [Image.palette_count_max]u8 = undefined;

    const size: u32 = switch (transparency.shape.color) {
        .palette => random.uintAtMost(u32, transparency.palette_count),
        .gray => 2,
        .rgb => 6,
        .gray_alpha, .rgba => random.uintAtMost(u32, 6),
    };

    random.bytes(data[0..size]);

    if (Image.channel_count(transparency.shape.color) * 2 == size) {
        if (random.uintLessThan(u32, 8) != 0) {
            const level_max = (@as(u32, 1) << @intCast(transparency.shape.bit_depth)) - 1;

            for (0..@divFloor(size, 2)) |index| {
                const level: u16 = @intCast(random.uintAtMost(u32, level_max));

                std.mem.writeInt(u16, data[index * 2 ..][0..2], level, .big);
            }
        }
    }

    try writer.write(chunk.kind_transparency, data[0..size]);
}

fn image_of(shape: Shape, fields: Writer.Fields) Image {
    assert(Image.depth_valid(shape.color, shape.bit_depth));
    assert(fields.bit_depth == shape.bit_depth);

    var image: Image = undefined;

    image.bit_depth = shape.bit_depth;
    image.color = shape.color;
    image.height = fields.height;
    image.interlaced = fields.interlaced;
    image.width = fields.width;

    return image;
}

fn rows_synthesize(random: std.Random, image: *const Image, raw: []u8) []const u8 {
    assert(image.width <= dimension_synthesized_max);
    assert(raw.len == raw_bytes_max);

    const size = image.inflated_size();
    var offset: u32 = 0;

    assert(size + size_perturbation_max <= raw.len);

    random.bytes(raw[0 .. size + size_perturbation_max]);

    for (image.passes()) |pass| {
        const extent = image.pass_extent(pass);

        if (extent.width == 0) continue;

        const stride = image.row_size(extent.width) + 1;

        for (0..extent.height) |_| {
            raw[offset] = filter_byte(random);
            offset += stride;
        }
    }

    assert(offset == size);

    const perturbation = random.uintAtMost(u32, size_perturbation_max);

    return switch (random.uintLessThan(u32, 16)) {
        0 => raw[0 .. size - @min(size - 1, perturbation)],
        1 => raw[0 .. size + perturbation],
        else => raw[0..size],
    };
}

fn filter_byte(random: std.Random) u8 {
    comptime assert(@TypeOf(random) == std.Random);

    if (random.uintLessThan(u32, 256) == 0) return random.int(u8);

    const byte = random.uintAtMost(u8, 4);

    assert(byte <= 4);

    return byte;
}

fn event_check(bytes: []const u8, runs: *const [2]Run) !Outcome {
    assert(bytes.len <= input_bytes_max);
    assert(runs[0].canary != runs[1].canary);

    for (runs) |run| {
        @memset(run.output_rgb, run.canary);
        @memset(run.scratch, run.canary);

        if (run.output_alpha) |alpha| @memset(alpha, run.canary);
    }

    const described = png.header(bytes);
    const whole = buffers_whole(&runs[1]);
    const exact = if (described) |image| buffers_exact(&runs[1], image) else |_| whole;
    const first = png.decode(bytes, &buffers_whole(&runs[0]));
    const second = png.decode(bytes, &exact);

    const image = described catch |err| {
        try std.testing.expectError(err, first);
        try std.testing.expectError(err, second);

        for (runs) |run| try untouched_check(&run, .{ .output_size = 0, .scratch_size = 0 });

        return .{ .failed = err };
    };

    try header_check(image);

    const bounds = bounds_of(image, &runs[0]);

    first catch |err| {
        try std.testing.expectError(err, second);
        try failure_check(err, image, &runs[0]);

        for (runs) |run| try untouched_check(&run, bounds);

        return .{ .failed = err };
    };

    try second;

    const rgb_first = runs[0].output_rgb[0..bounds.output_size];
    const rgb_second = runs[1].output_rgb[0..bounds.output_size];

    try std.testing.expectEqualSlices(u8, rgb_first, rgb_second);
    try premultiplied_check(&.{ .alpha = runs[1].output_alpha.?, .rgb = rgb_second });

    for (runs) |run| try untouched_check(&run, bounds);

    return .decoded;
}

const Planes = struct {
    alpha: []const u8,
    rgb: []const u8,
};

fn premultiplied_check(planes: *const Planes) !void {
    assert(planes.rgb.len % 3 == 0);

    const pixels = @divExact(planes.rgb.len, 3);

    assert(pixels <= planes.alpha.len);

    for (planes.alpha[0..pixels], 0..) |level, index| {
        for (planes.rgb[index * 3 ..][0..3]) |channel| try std.testing.expect(channel <= level);
    }
}

fn buffers_whole(run: *const Run) png.Buffers {
    assert(run.output_rgb.len == output_bytes_max);
    assert(run.scratch.len == scratch_bytes_max);

    return .{
        .output_alpha = run.output_alpha,
        .output_rgb = run.output_rgb,
        .scratch = run.scratch,
    };
}

fn buffers_exact(run: *const Run, image: png.Header) png.Buffers {
    assert(run.output_rgb.len == output_bytes_max);
    assert(image.width >= 1);

    const output_size = image.width * image.height * 3;

    if (image.scratch_size > run.scratch.len) return buffers_whole(run);
    if (output_size > run.output_rgb.len) return buffers_whole(run);

    const pixels = image.width * image.height;

    return .{
        .output_alpha = if (run.output_alpha) |alpha| alpha[0..pixels] else null,
        .output_rgb = run.output_rgb[0..output_size],
        .scratch = run.scratch[0..image.scratch_size],
    };
}

fn header_check(image: png.Header) !void {
    assert(image.width >= 1);
    assert(image.height >= 1);

    try std.testing.expect(image.width <= png.limits.width_max);
    try std.testing.expect(image.height <= png.limits.height_max);
    try std.testing.expect(image.width * image.height <= png.limits.pixels_max);
    try std.testing.expect(image.scratch_size > image.height);
}

fn bounds_of(image: png.Header, run: *const Run) Bounds {
    assert(image.width >= 1);
    assert(run.scratch.len == scratch_bytes_max);

    const output_size = image.width * image.height * 3;

    if (image.scratch_size > run.scratch.len) return .{ .output_size = 0, .scratch_size = 0 };
    if (output_size > run.output_rgb.len) return .{ .output_size = 0, .scratch_size = 0 };

    return .{ .output_size = output_size, .scratch_size = image.scratch_size };
}

fn failure_check(err: png.Error, image: png.Header, run: *const Run) !void {
    assert(image.width >= 1);
    assert(run.output_rgb.len == output_bytes_max);

    const output_size = image.width * image.height * 3;

    if (image.scratch_size > run.scratch.len) {
        try std.testing.expectEqual(@as(png.Error, error.ScratchTooSmall), err);
    } else if (output_size > run.output_rgb.len) {
        try std.testing.expectEqual(@as(png.Error, error.OutputTooSmall), err);
    } else {
        switch (err) {
            error.CompressionInvalid,
            error.DataExcess,
            error.DataTruncated,
            error.FilterInvalid,
            error.PaletteIndexInvalid,
            => {},
            else => return error.TestUnexpectedError,
        }
    }
}

fn untouched_check(run: *const Run, bounds: Bounds) !void {
    assert(bounds.output_size <= run.output_rgb.len);
    assert(bounds.scratch_size <= run.scratch.len);

    const output_rest = std.mem.findNone(u8, run.output_rgb[bounds.output_size..], &.{run.canary});
    const scratch_rest = std.mem.findNone(u8, run.scratch[bounds.scratch_size..], &.{run.canary});

    try std.testing.expectEqual(null, output_rest);
    try std.testing.expectEqual(null, scratch_rest);

    const alpha = run.output_alpha orelse return;
    const alpha_first = @divExact(bounds.output_size, 3);
    const alpha_rest = std.mem.findNone(u8, alpha[alpha_first..], &.{run.canary});

    try std.testing.expectEqual(null, alpha_rest);
}

fn error_index(err: png.Error) u32 {
    assert(error_names.len > 0);

    switch (err) {
        inline else => |known| {
            const index = comptime name_index(@errorName(known));

            assert(index < error_names.len);

            return index;
        },
    }
}

fn name_index(comptime name: []const u8) u32 {
    comptime assert(name.len > 0);
    comptime assert(error_names.len > 0);

    for (error_names, 0..) |entry, index| {
        if (std.mem.eql(u8, entry, name)) return index;
    }

    unreachable;
}

fn tally_report(tally: *const Tally, events: u32) void {
    var failed: u32 = 0;

    for (tally.failed) |count| failed += count;

    assert(tally.decoded + failed == events);

    log.info("events={d} decoded={d} failed={d}", .{ events, tally.decoded, failed });

    inline for (error_names, 0..) |entry, index| {
        if (tally.failed[index] > 0) log.info("{s}={d}", .{ entry, tally.failed[index] });
    }
}

const testing = std.testing;

test "png fuzzer survives a fixed seed" {
    const state = try testing.allocator.create(State);
    defer testing.allocator.destroy(state);

    try main(state, .{ .events_max = fuzz.events_max_smoke, .seed = 123 });
}
