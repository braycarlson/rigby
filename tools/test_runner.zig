const builtin = @import("builtin");
const std = @import("std");

const IO = std.Io;
const assert = std.debug.assert;
const panic = std.debug.panic;
const testing = std.testing;

pub const std_options: std.Options = .{
    .logFn = log,
};

const Filters = struct {
    items: [filters_max][]const u8,
    count: u32,
};

const Shard = struct {
    index: u32,
    count: u32,
};

const Options = struct {
    filters: Filters,
    listen: bool,
    shard: Shard,
};

const Selection = struct {
    indices: [tests_max]u32,
    count: u32,
};

const Metadata = struct {
    names: [tests_max]u32,
    expected_panic_messages: [tests_max]u32,
    string_bytes: [string_bytes_max]u8,
};

const argument_buffer_bytes: u32 = 8 * 1024;
const filters_max: u32 = 64;
const io_buffer_bytes: u32 = 4 * 1024;
const messages_max: u32 = tests_max * 2 + 16;
const runner_io: IO = IO.Threaded.global_single_threaded.io();
const shard_count_max: u32 = 128;
const string_bytes_max: u32 = 2 * 1024 * 1024;
const tests_max: u32 = 16384;

comptime {
    assert(argument_buffer_bytes >= 4096);
    assert(filters_max > 0);
    assert(io_buffer_bytes >= 4096);
    assert(messages_max > tests_max);
    assert(shard_count_max > 0);
    assert(string_bytes_max >= 64 * 1024);
    assert(tests_max >= 1024);
}

pub fn main(init: std.process.Init.Minimal) void {
    @disableInstrumentation();

    assert(init.args.vector.len > 0);
    assert(argument_buffer_bytes >= 4096);

    var argument_buffer: [argument_buffer_bytes]u8 = undefined;
    var allocator_fixed: std.heap.FixedBufferAllocator = .init(&argument_buffer);

    const arguments = init.args.toSlice(allocator_fixed.allocator()) catch |err| {
        panic("unable to parse command line arguments: {t}", .{err});
    };

    const options = arguments_parse(arguments);

    assert(options.shard.count >= 1);
    assert(options.shard.index < options.shard.count);

    if (options.listen) {
        server_run(init, &options) catch |err| {
            panic("internal test runner failure: {t}", .{err});
        };

        return;
    }

    terminal_run(init, &options);
}

fn log_counter() *std.atomic.Value(u32) {
    assert(tests_max > 0);
    assert(shard_count_max > 0);

    const storage = struct {
        var errors: std.atomic.Value(u32) = .init(0);
    };

    return &storage.errors;
}

fn arguments_parse(arguments: []const [:0]const u8) Options {
    assert(arguments.len > 0);
    assert(shard_count_max > 0);

    var options: Options = .{
        .filters = .{ .items = undefined, .count = 0 },
        .listen = false,
        .shard = .{ .index = 0, .count = 1 },
    };

    for (arguments[1..]) |argument| argument_apply(&options, argument);

    assert(options.shard.count >= 1);
    assert(options.shard.index < options.shard.count);

    return options;
}

fn argument_apply(options: *Options, argument: [:0]const u8) void {
    assert(options.shard.count >= 1);
    assert(argument.len > 0);

    if (std.mem.eql(u8, argument, "--listen=-")) {
        options.listen = true;

        return;
    }

    if (std.mem.startsWith(u8, argument, "--seed=")) {
        const value = argument["--seed=".len..];

        testing.random_seed = std.fmt.parseUnsigned(u32, value, 0) catch {
            panic("invalid --seed argument: {s}", .{value});
        };

        return;
    }

    if (std.mem.startsWith(u8, argument, "--cache-dir=")) return;

    if (std.mem.startsWith(u8, argument, "--filter=")) {
        const value = argument["--filter=".len..];

        if (options.filters.count >= filters_max) panic("excess --filter arguments", .{});

        options.filters.items[options.filters.count] = value;
        options.filters.count += 1;

        return;
    }

    if (std.mem.startsWith(u8, argument, "--shard=")) {
        options.shard = shard_parse(argument["--shard=".len..]);

        return;
    }

    panic("unrecognized command line argument: {s}", .{argument});
}

fn shard_parse(text: []const u8) Shard {
    assert(text.len > 0);
    assert(shard_count_max > 0);

    const slash = std.mem.findScalar(u8, text, '/') orelse {
        panic("invalid --shard argument: {s}", .{text});
    };

    const index = std.fmt.parseUnsigned(u32, text[0..slash], 10) catch {
        panic("invalid --shard index: {s}", .{text});
    };

    const count = std.fmt.parseUnsigned(u32, text[slash + 1 ..], 10) catch {
        panic("invalid --shard count: {s}", .{text});
    };

    if (count == 0) panic("zero --shard count: {s}", .{text});
    if (count > shard_count_max) panic("excess --shard count: {s}", .{text});
    if (index >= count) panic("out-of-range --shard index: {s}", .{text});

    return .{ .index = index, .count = count };
}

fn filter_matches(name: []const u8, filters: *const Filters) bool {
    assert(filters.count <= filters_max);
    assert(name.len > 0);

    if (filters.count == 0) return true;

    for (filters.items[0..filters.count]) |filter| {
        if (std.mem.find(u8, name, filter) != null) return true;
    }

    return false;
}

fn selection_build(options: *const Options) Selection {
    assert(options.shard.count >= 1);
    assert(options.shard.index < options.shard.count);
    assert(options.filters.count <= filters_max);
    assert(builtin.test_functions.len <= tests_max);

    var selection: Selection = .{
        .indices = undefined,
        .count = 0,
    };

    var matched: u32 = 0;

    for (builtin.test_functions, 0..) |test_function, index| {
        if (!filter_matches(test_function.name, &options.filters)) continue;

        const chosen = matched % options.shard.count == options.shard.index;

        matched += 1;

        if (!chosen) continue;

        selection.indices[selection.count] = @intCast(index);
        selection.count += 1;
    }

    assert(selection.count <= builtin.test_functions.len);

    return selection;
}

fn server_run(init: std.process.Init.Minimal, options: *const Options) !void {
    @disableInstrumentation();

    assert(init.args.vector.len > 0);
    assert(options.shard.count >= 1);
    assert(options.shard.index < options.shard.count);

    var stdin_buffer: [io_buffer_bytes]u8 = undefined;
    var stdout_buffer: [io_buffer_bytes]u8 = undefined;
    var stdin_reader: IO.File.Reader = .initStreaming(.stdin(), runner_io, &stdin_buffer);
    var stdout_writer: IO.File.Writer = .initStreaming(.stdout(), runner_io, &stdout_buffer);

    var server: std.zig.Server = .{
        .in = &stdin_reader.interface,
        .out = &stdout_writer.interface,
    };

    const metadata = try std.heap.page_allocator.create(Metadata);
    defer std.heap.page_allocator.destroy(metadata);

    const selection = selection_build(options);

    try server.serveStringMessage(.zig_version, builtin.zig_version_string);

    for (0..messages_max) |_| {
        const header = try server.receiveMessage();

        switch (header.tag) {
            .exit => return std.process.exit(0),
            .query_test_metadata => try metadata_serve(&server, metadata, &selection),
            .run_test => try test_serve(&server, init, &selection),
            else => {
                std.debug.print("unsupported message: {x}\n", .{@backingInt(header.tag)});
                std.process.exit(1);
            },
        }
    }

    panic("test server exceeded message bound", .{});
}

fn metadata_serve(
    server: *std.zig.Server,
    metadata: *Metadata,
    selection: *const Selection,
) !void {
    @disableInstrumentation();

    assert(selection.count <= tests_max);
    assert(selection.count <= builtin.test_functions.len);

    metadata.string_bytes[0] = 0;

    var string_length: u32 = 1;

    for (selection.indices[0..selection.count], 0..) |test_index, slot| {
        const test_function = builtin.test_functions[test_index];
        const name_length: u32 = @intCast(test_function.name.len);

        assert(string_length + name_length + 1 <= string_bytes_max);

        metadata.names[slot] = string_length;
        metadata.expected_panic_messages[slot] = 0;

        @memcpy(
            metadata.string_bytes[string_length .. string_length + name_length],
            test_function.name,
        );

        metadata.string_bytes[string_length + name_length] = 0;
        string_length += name_length + 1;
    }

    try server.serveTestMetadata(.{
        .names = metadata.names[0..selection.count],
        .expected_panic_msgs = metadata.expected_panic_messages[0..selection.count],
        .string_bytes = metadata.string_bytes[0..string_length],
    });
}

fn test_serve(
    server: *std.zig.Server,
    init: std.process.Init.Minimal,
    selection: *const Selection,
) !void {
    @disableInstrumentation();

    assert(init.args.vector.len > 0);
    assert(selection.count <= tests_max);

    const local_index = try server.receiveBody_u32();

    assert(local_index < selection.count);

    testing.environ = init.environ;
    testing.log_level = .warn;

    testing.allocator_instance = .init(std.heap.page_allocator, .{
        .canary = 0xc3a701ba,
        .check_write_after_free = true,
    });

    testing.io_instance = .init(testing.allocator, .{
        .argv0 = .init(init.args),
        .environ = init.environ,
    });

    log_counter().store(0, .release);

    try server.serveStringMessage(.test_started, &.{});

    const TestResults = std.zig.Server.Message.TestResults;
    const test_function = builtin.test_functions[selection.indices[local_index]];

    const status: TestResults.Status = if (test_function.func()) |_|
        .pass
    else |err| switch (err) {
        error.SkipZigTest => .skip,
        else => fail: {
            if (@errorReturnTrace()) |trace| std.debug.dumpErrorReturnTrace(trace);

            break :fail .fail;
        },
    };

    testing.io_instance.deinit();

    const leak_count = testing.allocator_instance.deinit();
    const errors = log_counter().load(.acquire);

    try server.serveTestResults(.{
        .index = local_index,
        .flags = .{
            .status = status,
            .fuzz = false,
            .log_err_count = std.math.lossyCast(
                @FieldType(TestResults.Flags, "log_err_count"),
                errors,
            ),
            .leak_count = std.math.lossyCast(
                @FieldType(TestResults.Flags, "leak_count"),
                leak_count,
            ),
        },
    });
}

fn terminal_run(init: std.process.Init.Minimal, options: *const Options) void {
    @disableInstrumentation();

    assert(init.args.vector.len > 0);
    assert(options.shard.count >= 1);
    assert(options.shard.index < options.shard.count);

    const selection = selection_build(options);

    var ok_count: u32 = 0;
    var skip_count: u32 = 0;
    var fail_count: u32 = 0;
    var leaks: u32 = 0;

    for (selection.indices[0..selection.count], 0..) |test_index, position| {
        testing.environ = init.environ;
        testing.log_level = .warn;

        testing.allocator_instance = .init(std.heap.page_allocator, .{
            .canary = 0xc3a701ba,
            .check_write_after_free = true,
        });

        testing.io_instance = .init(testing.allocator, .{
            .argv0 = .init(init.args),
            .environ = init.environ,
        });

        log_counter().store(0, .release);

        const test_function = builtin.test_functions[test_index];

        if (test_function.func()) |_| {
            ok_count += 1;
        } else |err| switch (err) {
            error.SkipZigTest => skip_count += 1,
            else => {
                fail_count += 1;

                std.debug.print(
                    "{d}/{d} {s}...FAIL ({t})\n",
                    .{ position + 1, selection.count, test_function.name, err },
                );

                if (@errorReturnTrace()) |trace| std.debug.dumpErrorReturnTrace(trace);
            },
        }

        testing.io_instance.deinit();

        if (testing.allocator_instance.deinit() != 0) leaks += 1;
    }

    if (ok_count == selection.count) {
        std.debug.print("All {d} tests passed.\n", .{ok_count});
    } else {
        std.debug.print(
            "{d} passed; {d} skipped; {d} failed.\n",
            .{ ok_count, skip_count, fail_count },
        );
    }

    if (leaks != 0) std.process.exit(1);
    if (fail_count != 0) std.process.exit(1);
}

pub fn log(
    comptime message_level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    arguments: anytype,
) void {
    @disableInstrumentation();

    comptime assert(format.len > 0);
    comptime assert(@tagName(scope).len > 0);
    comptime assert(@backingInt(message_level) <= @backingInt(std.log.Level.debug));
    comptime assert(@typeInfo(@TypeOf(arguments)) == .@"struct");

    if (@backingInt(message_level) <= @backingInt(std.log.Level.err)) {
        _ = log_counter().fetchAdd(1, .acq_rel);
    }

    if (@backingInt(message_level) <= @backingInt(testing.log_level)) {
        std.debug.print(
            "[" ++ @tagName(scope) ++ "] (" ++ @tagName(message_level) ++ "): " ++ format ++ "\n",
            arguments,
        );
    }
}
