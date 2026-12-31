const std = @import("std");

const fuzz = @import("testing/fuzz.zig");

const assert = std.debug.assert;

const fuzzers = .{
    .checkpoint = @import("engine/checkpoint_fuzz.zig"),
    .gguf = @import("engine/gguf_fuzz.zig"),
    .jpeg = @import("jpeg_fuzz.zig"),
    .onnx = @import("engine/onnx_fuzz.zig"),
    .png = @import("png_fuzz.zig"),
    .tflite = @import("engine/tflite_fuzz.zig"),
    .zip = @import("engine/zip_fuzz.zig"),
    .canary = {},
    .smoke = {},
};

pub const Fuzzer = std.meta.FieldEnum(@TypeOf(fuzzers));

pub const State = struct {
    checkpoint: fuzzers.checkpoint.State,
    gguf: fuzzers.gguf.State,
    jpeg: fuzzers.jpeg.State,
    onnx: fuzzers.onnx.State,
    png: fuzzers.png.State,
    tflite: fuzzers.tflite.State,
    zip: fuzzers.zip.State,
};

pub const Error = error{
    BadUsage,
    CanaryTripped,
};

const seed_smoke: u64 = 123;
const canary_odds: u32 = 1024;
const arguments_min: u32 = 2;
const arguments_max: u32 = 4;
const usage = build_usage();

comptime {
    assert(seed_smoke > 0);
    assert(canary_odds > 1);
    assert(arguments_min < arguments_max);
    assert(@typeInfo(Fuzzer).@"enum".field_names.len > 2);
}

pub fn main(init: std.process.Init) !void {
    assert(init.minimal.args.vector.len > 0);

    const arena = init.arena.allocator();
    const arguments = try init.minimal.args.toSlice(arena);

    assert(arguments.len == init.minimal.args.vector.len);

    if (arguments.len < arguments_min) return usage_print();
    if (arguments.len > arguments_max) return usage_print();

    const fuzzer = std.meta.stringToEnum(Fuzzer, arguments[1]) orelse return usage_print();
    const smoke = fuzzer == .smoke;

    const seed = if (arguments.len > 2)
        try fuzz.parse_seed(arguments[2])
    else if (smoke)
        seed_smoke
    else
        fuzz.random_seed(init.io);

    const events_max = if (arguments.len > 3)
        try std.fmt.parseUnsigned(u32, arguments[3], 10)
    else if (smoke)
        fuzz.events_max_smoke
    else
        fuzz.events_max_default;

    if (events_max < 1) return usage_print();

    std.debug.print("fuzzer={s} seed={d} events={d}\n", .{ @tagName(fuzzer), seed, events_max });

    var safe_allocator: std.heap.SafeAllocator = .init(
        std.heap.page_allocator,
        .{ .check_write_after_free = true },
    );

    defer {
        const leaks = safe_allocator.deinit();

        assert(leaks == 0);
    }

    const gpa = safe_allocator.allocator();
    const state = try gpa.create(State);
    defer gpa.destroy(state);

    try state.checkpoint.init(gpa);
    defer state.checkpoint.deinit(gpa);

    assert(events_max >= 1);

    try run(state, fuzzer, .{ .events_max = events_max, .seed = seed });
}

fn usage_print() Error {
    std.debug.print("{s}", .{usage});

    return Error.BadUsage;
}

pub fn run(state: *State, fuzzer: Fuzzer, arguments: fuzz.Arguments) !void {
    assert(arguments.events_max >= 1);
    assert(@backingInt(fuzzer) < @typeInfo(Fuzzer).@"enum".field_names.len);

    switch (fuzzer) {
        .smoke => try run_smoke(state, arguments),
        .canary => try run_canary(arguments),
        inline else => |tag| {
            const name = @tagName(tag);

            try @field(fuzzers, name).main(&@field(state, name), arguments);
        },
    }
}

pub fn run_smoke(state: *State, arguments: fuzz.Arguments) !void {
    assert(arguments.events_max >= 1);
    assert(arguments.events_max <= fuzz.events_max_default * 1024);

    inline for (@typeInfo(Fuzzer).@"enum".field_names) |name| {
        const fuzzer = @field(fuzzers, name);

        if (@TypeOf(fuzzer) != void) try fuzzer.main(&@field(state, name), arguments);
    }
}

fn run_canary(arguments: fuzz.Arguments) !void {
    assert(arguments.events_max >= 1);

    var prng = std.Random.DefaultPrng.init(arguments.seed);
    const random = prng.random();
    var event: u32 = 0;

    while (event < arguments.events_max) : (event += 1) {
        assert(event < arguments.events_max);

        if (random.uintLessThan(u32, canary_odds) == 0) return Error.CanaryTripped;
    }

    assert(event == arguments.events_max);
}

fn build_usage() []const u8 {
    comptime assert(@typeInfo(Fuzzer).@"enum".field_names.len > 0);

    var text: []const u8 = "usage: fuzz <fuzzer> [seed] [events]\n\nfuzzers:";

    for (@typeInfo(Fuzzer).@"enum".field_names) |name| {
        text = text ++ " " ++ name;
    }

    assert(text.len > 0);

    return text ++ "\n";
}

const testing = std.testing;

test "smoke runs every registered fuzzer" {
    const state = try testing.allocator.create(State);
    defer testing.allocator.destroy(state);

    try state.checkpoint.init(testing.allocator);
    defer state.checkpoint.deinit(testing.allocator);

    try run_smoke(state, .{ .events_max = fuzz.events_max_smoke, .seed = seed_smoke });
}

test "canary trips for at least one seed" {
    assert(canary_odds < 4096);

    var tripped = false;
    var seed: u64 = 0;

    while (seed < 64) : (seed += 1) {
        run_canary(.{ .events_max = 4096, .seed = seed }) catch {
            tripped = true;
        };

        if (tripped) break;
    }

    try testing.expect(tripped);
}

test "canary passes for a short run" {
    assert(seed_smoke > 0);

    try run_canary(.{ .events_max = 1, .seed = seed_smoke });
}

test "usage lists every fuzzer" {
    assert(usage.len > 0);

    for (@typeInfo(Fuzzer).@"enum".field_names) |name| {
        try testing.expect(std.mem.find(u8, usage, name) != null);
    }
}
