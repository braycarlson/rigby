const std = @import("std");

const Checkpoint = @import("checkpoint.zig");
const fuzz = @import("../testing/fuzz.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const fixture = @embedFile("fixtures/checkpoint.pth");

pub const State = struct {
    buffer: [Checkpoint.file_buffer_bytes_min]u8,
    checkpoint: Checkpoint,
    stored: Checkpoint,
    template: [template_bytes_max]u8,

    pub fn init(state: *State, allocator: Allocator) Allocator.Error!void {
        try state.checkpoint.init(allocator);
        errdefer state.checkpoint.deinit(allocator);

        try state.stored.init(allocator);
    }

    pub fn deinit(state: *State, allocator: Allocator) void {
        state.stored.deinit(allocator);
        state.checkpoint.deinit(allocator);
    }
};

const names = [_][]const u8{
    "network.weight",
    "network.bias",
    "network.half",
    "network.brain",
    "network.count",
    "network.view",
    "network.whole",
    "optimizer.param_groups",
};

pub const template_bytes_max: u32 = 8192;

comptime {
    assert(fixture.len <= template_bytes_max);
    assert(names.len > 0);
}

pub fn main(state: *State, arguments: fuzz.Arguments) !void {
    assert(arguments.events_max >= 1);
    assert(template_bytes_max >= fixture.len);

    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const file = try fuzz.scratch_file(io, "checkpoint_fuzz");
    defer file.close(io);

    const template = &state.template;
    var prng = std.Random.DefaultPrng.init(arguments.seed);
    const random = prng.random();
    var event: u32 = 0;

    while (event < arguments.events_max) : (event += 1) {
        const input = switch (random.uintLessThan(u32, 8)) {
            0 => fuzz.random_bytes(random, template),
            1, 2 => pickle_mutated(random, template),
            else => fuzz.mutate(random, fixture, template),
        };

        check_checkpoint(&state.checkpoint, input);

        try fuzz.scratch_file_write(io, file, input);

        const disk: Disk = .{ .buffer = &state.buffer, .file = file, .io = io };

        check_stored(.{ .resident = &state.checkpoint, .stored = &state.stored }, disk, input);
    }

    assert(event == arguments.events_max);
}

fn pickle_mutated(random: std.Random, template: []u8) []u8 {
    assert(template.len >= fixture.len);
    assert(fixture.len > 0);

    @memcpy(template[0..fixture.len], fixture);

    const start = std.mem.find(u8, fixture, "\x80\x02").?;
    const end = std.mem.find(u8, fixture[start..], ".PK").? + start;
    const count = random.intRangeAtMost(u32, 1, fuzz.mutations_max);

    for (0..count) |_| {
        const at = random.intRangeLessThan(u32, @intCast(start), @intCast(end));

        template[at] = random.int(u8);
    }

    return template[0..fixture.len];
}

fn check_checkpoint(checkpoint: *Checkpoint, input: []const u8) void {
    assert(input.len <= template_bytes_max);
    assert(names.len > 0);

    checkpoint_parse(checkpoint, input) catch |err| switch (err) {
        error.InputRefused => return,
    };

    assert(checkpoint.tensor_count <= Checkpoint.tensors_max);
    assert(checkpoint.name_used <= Checkpoint.name_bytes_max);

    for (names) |name| {
        const tensor = checkpoint.tensor(name) orelse continue;
        const data = tensor.source.bytes;
        const start = @intFromPtr(data.ptr) -% @intFromPtr(input.ptr);

        assert(@intFromPtr(data.ptr) >= @intFromPtr(input.ptr));
        assert(start + data.len <= input.len);
        assert(tensor.count() * tensor.dtype.bytes() == data.len);
    }
}

fn checkpoint_parse(checkpoint: *Checkpoint, input: []const u8) error{InputRefused}!void {
    assert(input.len <= template_bytes_max);

    checkpoint.parse(input) catch return error.InputRefused;
}

const Disk = struct {
    buffer: []u8,
    file: std.Io.File,
    io: std.Io,
};

const Pair = struct {
    resident: *Checkpoint,
    stored: *Checkpoint,
};

fn check_stored(pair: Pair, disk: Disk, input: []const u8) void {
    assert(disk.buffer.len >= Checkpoint.file_buffer_bytes_min);
    assert(input.len <= template_bytes_max);

    const resident = pair.resident.parse(input);
    const stored = pair.stored.parse_file(disk.file, disk.io, disk.buffer);

    if (resident) |_| {
        stored catch |err| {
            std.debug.panic("the file refused what memory parsed: {s}", .{@errorName(err)});
        };

        assert(pair.resident.tensor_count == pair.stored.tensor_count);

        for (names) |name| check_tensor(pair, disk.buffer, name);
    } else |err| {
        if (stored) |_| {
            switch (err) {
                error.PickleInvalid => assert(read_refused(pair.stored, disk.buffer)),
                else => std.debug.panic("the file parsed what memory refused: {s}", .{
                    @errorName(err),
                }),
            }
        } else |refused| {
            assert(refused == err);
        }
    }
}

fn check_tensor(pair: Pair, buffer: []u8, name: []const u8) void {
    assert(name.len > 0);
    assert(buffer.len >= Checkpoint.file_buffer_bytes_min);

    const expected = pair.resident.tensor(name) orelse {
        assert(pair.stored.tensor(name) == null);

        return;
    };

    const actual = pair.stored.tensor(name).?;
    var values: [template_bytes_max]f32 = undefined;
    var read_values: [template_bytes_max]f32 = undefined;
    const count = expected.count();

    assert(count <= values.len);
    assert(count == actual.count());

    expected.floats_read(values[0..count]);

    pair.stored.read(&actual, buffer, read_values[0..count]) catch |err| {
        std.debug.panic("the file refused a tensor memory read: {s}", .{@errorName(err)});
    };

    for (values[0..count], read_values[0..count]) |value, read_value| {
        assert(@as(u32, @bitCast(value)) == @as(u32, @bitCast(read_value)));
    }
}

fn read_refused(checkpoint: *const Checkpoint, buffer: []u8) bool {
    assert(checkpoint.tensor_count <= Checkpoint.tensors_max);
    assert(buffer.len >= Checkpoint.file_buffer_bytes_min);

    var values: [template_bytes_max]f32 = undefined;

    for (0..checkpoint.tensor_count) |index| {
        const stored = checkpoint.tensors[index].tensor;
        const count = stored.count();

        assert(count <= values.len);

        checkpoint.read(&stored, buffer, values[0..count]) catch |err| switch (err) {
            error.PickleInvalid => return true,
            error.ArchiveInvalid, error.ReadFailed => return false,
        };
    }

    return false;
}

const testing = std.testing;

test "the checkpoint fuzzer survives a smoke run" {
    const state = try testing.allocator.create(State);
    defer testing.allocator.destroy(state);

    try state.init(testing.allocator);
    defer state.deinit(testing.allocator);

    try main(state, .{ .events_max = fuzz.events_max_smoke, .seed = 0x70636b });
}
