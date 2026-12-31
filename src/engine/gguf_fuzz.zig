const std = @import("std");

const fuzz = @import("../testing/fuzz.zig");
const gguf = @import("gguf.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.gguf_fuzz);

const fixture = @embedFile("fixtures/tensors.gguf");

const Inside = struct {
    input: []const u8,
    part: []const u8,
};

const Outcome = union(enum) {
    failed: gguf.ParseError,
    parsed,
};

pub const State = struct {
    storage: [template_bytes_max]u8,
};

const Tally = struct {
    file_invalid: u32,
    file_unsupported: u32,
    parsed: u32,
};

const keys = [_][]const u8{
    "general.alignment",
    "general.architecture",
    "fixture.names",
    "fixture.float64",
    "fixture.absent",
};

const names = [_][]const u8{
    "vector",
    "matrix",
    "volume",
    "absent",
};

pub const template_bytes_max: u32 = 2048;

comptime {
    assert(fixture.len <= template_bytes_max);
    assert(keys.len > 0);
    assert(names.len > 0);
}

pub fn main(state: *State, arguments: fuzz.Arguments) !void {
    assert(arguments.events_max >= 1);
    assert(fixture.len > 24);

    const template = check_file(fixture);

    assert(template == .parsed);

    const storage = &state.storage;
    var prng = std.Random.DefaultPrng.init(arguments.seed);
    const random = prng.random();
    var tally: Tally = .{ .file_invalid = 0, .file_unsupported = 0, .parsed = 0 };

    for (0..arguments.events_max) |_| {
        const input = switch (random.uintLessThan(u32, 8)) {
            0 => fuzz.random_bytes(random, storage),
            1 => truncated(random, storage),
            else => fuzz.mutate(random, fixture, storage),
        };

        switch (check_file(input)) {
            .parsed => tally.parsed += 1,
            .failed => |err| switch (err) {
                error.FileInvalid => tally.file_invalid += 1,
                error.FileUnsupported => tally.file_unsupported += 1,
            },
        }
    }

    tally_report(&tally, arguments.events_max);
}

fn truncated(random: std.Random, storage: []u8) []u8 {
    assert(storage.len >= fixture.len);
    assert(fixture.len > 0);

    const length = random.uintAtMost(u32, fixture.len);

    @memcpy(storage[0..length], fixture[0..length]);

    return storage[0..length];
}

fn check_file(input: []const u8) Outcome {
    assert(input.len <= template_bytes_max);
    assert(names.len > 0);

    const file = gguf.File.init(input) catch |err| return .{ .failed = err };

    assert(file.data_offset <= input.len);
    assert(file.tensors_offset <= file.data_offset);
    assert(file.tensor_count <= gguf.tensors_max);

    var tensors = file.tensors();
    var seen: u32 = 0;

    for (0..file.tensor_count) |_| {
        const tensor = tensors.next() orelse break;

        check_slice(&.{ .input = input, .part = std.mem.sliceAsBytes(tensor.values) });
        check_slice(&.{ .input = input, .part = tensor.name });

        assert(tensor.rank >= 1);
        assert(tensor.rank <= gguf.rank_max);

        seen += 1;
    }

    const after = tensors.next();

    assert(seen == file.tensor_count);
    assert(after == null);

    for (names) |name| {
        const tensor = file.tensor(name) catch |err| switch (err) {
            error.FileInvalid,
            error.FileUnsupported,
            error.KeyMissing,
            error.TensorMissing,
            => continue,
        };

        check_slice(&.{ .input = input, .part = std.mem.sliceAsBytes(tensor.values) });
    }

    for (keys) |key| {
        const value = file.value(key) catch |err| switch (err) {
            error.FileInvalid,
            error.FileUnsupported,
            error.KeyMissing,
            error.TensorMissing,
            => continue,
        };

        switch (value) {
            .string => |text| check_slice(&.{ .input = input, .part = text }),
            .array => |array| check_slice(&.{ .input = input, .part = array.bytes }),
            else => {},
        }
    }

    return .parsed;
}

fn check_slice(inside: *const Inside) void {
    assert(inside.input.len <= template_bytes_max);
    assert(inside.part.len <= inside.input.len);

    if (inside.part.len == 0) return;

    const start = @intFromPtr(inside.part.ptr) -% @intFromPtr(inside.input.ptr);

    assert(@intFromPtr(inside.part.ptr) >= @intFromPtr(inside.input.ptr));
    assert(start + inside.part.len <= inside.input.len);
}

fn tally_report(tally: *const Tally, events: u32) void {
    assert(events >= 1);
    assert(tally.parsed <= events);

    const failed = tally.file_invalid + tally.file_unsupported;

    assert(tally.parsed + failed == events);

    log.info("events={d} parsed={d} failed={d}", .{ events, tally.parsed, failed });

    if (tally.file_invalid > 0) log.info("FileInvalid={d}", .{tally.file_invalid});
    if (tally.file_unsupported > 0) log.info("FileUnsupported={d}", .{tally.file_unsupported});
}

test "the gguf fuzzer survives a smoke run" {
    var state: State = undefined;

    try main(&state, .{ .events_max = fuzz.events_max_smoke, .seed = 0x67677566 });
}
