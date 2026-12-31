const std = @import("std");

const Effects = @import("effects.zig");
const engine = @import("engine.zig");
const jpeg = @import("jpeg.zig");

const Allocator = std.mem.Allocator;
const Matting = engine.Matting;
const Operation = engine.program.Operation;
const assert = std.debug.assert;

const Group = enum(u32) {
    unpack,
    network,
    refine,
    mask,
    blur,
    composite,
};

const Column = enum(u32) {
    unpack,
    network,
    refine,
    mask,
    blur,
    composite,
    stages,
    total,
};

const Size = struct {
    height: u32,
    label: []const u8,
    width: u32,
};

const Context = struct {
    allocator: Allocator,
    io: std.Io,
    model: []const u8,
};

const Choice = struct {
    parts: u32,
    size: Size,
};

const Ranges = struct {
    first: [group_count]u32,
    last: [group_count]u32,
};

const Timing = struct {
    count: u32,
    sum: u64,
    worst: u64,

    const empty: Timing = .{ .count = 0, .sum = 0, .worst = 0 };

    fn record(timing: *Timing, nanoseconds: u64) void {
        assert(timing.count < records_max);
        assert(nanoseconds < 60 * std.time.ns_per_s);

        timing.count += 1;
        timing.sum += nanoseconds;
        timing.worst = @max(timing.worst, nanoseconds);
    }

    fn mean(timing: *const Timing) f64 {
        assert(timing.count > 0);
        assert(timing.sum <= timing.worst * timing.count);

        const sum: f64 = @floatFromInt(timing.sum);
        const count: f64 = @floatFromInt(timing.count);
        const result = sum / count / std.time.ns_per_ms;

        assert(result >= 0);

        return result;
    }

    fn worst_milliseconds(timing: *const Timing) f64 {
        assert(timing.count > 0);
        assert(timing.worst > 0);

        const worst: f64 = @floatFromInt(timing.worst);
        const result = worst / std.time.ns_per_ms;

        assert(result > 0);

        return result;
    }
};

const Row = [column_count]Timing;

const Session = struct {
    frame: []u8,
    host: *engine.Host,
    matting: *Matting,
    output: []u8,
    parts: u32,
    size: Size,

    fn init(session: *Session, context: *const Context, choice: *const Choice) !void {
        assert(choice.parts >= 1);
        assert(choice.size.width % 2 == 0);

        const allocator = context.allocator;
        const internal: f32 = @floatFromInt(Effects.internal_width);
        const full: f32 = @floatFromInt(choice.size.width);

        session.matting = try allocator.create(Matting);
        errdefer allocator.destroy(session.matting);

        try session.matting.init(allocator, context.model, &.{
            .effects = true,
            .guided = false,
            .height = choice.size.height,
            .ratio = internal / full,
            .width = choice.size.width,
        });

        errdefer session.matting.deinit(allocator);

        session.matting.settings_apply(&settings_of(session.matting));

        session.host = try allocator.create(engine.Host);
        errdefer allocator.destroy(session.host);

        try session.host.init(allocator, session.matting.executable(), .{
            .io = context.io,
            .parts = choice.parts,
        });

        errdefer session.host.deinit(allocator);

        const bytes = @as(usize, choice.size.width) * choice.size.height * 2;

        session.frame = try allocator.alloc(u8, bytes);
        errdefer allocator.free(session.frame);

        session.output = try allocator.alloc(u8, bytes);
        session.parts = choice.parts;
        session.size = choice.size;

        frame_fill(session.frame, &choice.size);
        session.host.states_reset(session.matting);
    }

    fn deinit(session: *Session, allocator: Allocator) void {
        assert(session.frame.len == session.output.len);
        assert(session.parts >= 1);

        allocator.free(session.output);
        allocator.free(session.frame);
        session.host.deinit(allocator);
        allocator.destroy(session.host);
        session.matting.deinit(allocator);
        allocator.destroy(session.matting);
    }
};

const Sessions = struct {
    count: u32,
    items: [2 * sizes.len]Session,

    fn init(sessions: *Sessions, context: *const Context) !void {
        const parts_all = [_]u32{ 1, parts_default() };

        sessions.count = 0;
        errdefer sessions.deinit(context.allocator);

        for (sizes) |size| {
            for (parts_all) |parts| {
                const session: *Session = &sessions.items[sessions.count];

                try session.init(context, &.{ .parts = parts, .size = size });

                sessions.count += 1;
            }
        }

        assert(sessions.count == sessions.items.len);
    }

    fn deinit(sessions: *Sessions, allocator: Allocator) void {
        assert(sessions.count <= sessions.items.len);

        for (sessions.items[0..sessions.count]) |*session| session.deinit(allocator);
    }
};

const sizes = [_]Size{
    .{ .height = 720, .label = "720p", .width = 1280 },
    .{ .height = 1080, .label = "1080p", .width = 1920 },
};

const column_count: u32 = @typeInfo(Column).@"enum".field_names.len;
const decodes_measured: u32 = 200;
const decodes_warm: u32 = 20;
const group_count: u32 = @typeInfo(Group).@"enum".field_names.len;
const model_bytes_max: u32 = 64 << 20;
const model_path = "models/rvm_mobilenetv3_fp32.onnx";
const jpeg_paths = [_][]const u8{ "clips/desk-720.jpg", "clips/desk-1080.jpg" };
const portrait = @embedFile("engine/fixtures/portrait_96x72.rgb");
const portrait_height: u32 = 72;
const portrait_width: u32 = 96;
const records_max: u32 = 1 << 20;
const runs_measured: u32 = 50;
const runs_warm: u32 = 10;

comptime {
    assert(portrait.len == 3 * portrait_height * portrait_width);
    assert(group_count + 2 == column_count);
    assert(runs_measured >= 50);
}

pub fn main(init: std.process.Init) !void {
    assert(init.minimal.args.vector.len > 0);
    assert(sizes.len > 0);

    const arena = init.arena.allocator();
    const directory = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(model_bytes_max);
    const model = try directory.readFileAlloc(init.io, model_path, arena, limit);
    const context: Context = .{ .allocator = init.gpa, .io = init.io, .model = model };

    std.debug.print("mean / worst milliseconds over {d} runs after {d} warm-up runs\n", .{
        runs_measured,
        runs_warm,
    });

    header_print();

    var sessions: Sessions = undefined;

    try sessions.init(&context);
    defer sessions.deinit(context.allocator);

    for (&sessions.items) |*session| row_print(session, &try session_time(&context, session));

    try operations_main(&context, &sessions.items[1]);
    try jpeg_main(&context);
}

fn parts_default() u32 {
    assert(Effects.parts_max >= 1);
    assert(Effects.parts_max <= engine.Workers.parts_max);

    const count = std.Thread.getCpuCount() catch |err| switch (err) {
        error.PermissionDenied, error.SystemResources, error.Unexpected, error.Unsupported => 1,
    };

    const parts: u32 = @intCast(@min(count, Effects.parts_max));

    assert(parts >= 1);

    return parts;
}

fn header_print() void {
    assert(column_count == 8);
    assert(sizes.len == 2);

    std.debug.print("{s:<6} {s:>5}", .{ "frame", "parts" });

    for (std.enums.values(Column)) |column| {
        std.debug.print(" {s:>15}", .{@tagName(column)});
    }

    std.debug.print("\n", .{});
}

fn settings_of(matting: *const Matting) Matting.Settings {
    assert(matting.extent(0).width > 0);
    assert(Effects.settings_default.background == .blur);

    const width: f32 = @floatFromInt(matting.extent(0).width);
    const reach: f32 = @round(Effects.settings_default.blur_strength * width / 30);
    const radius: u32 = @intFromFloat(reach);

    return .{
        .alpha_high = 0.95,
        .alpha_low = 0.05,
        .background = .blur,
        .blur_radius = std.math.clamp(radius, 1, 16),
        .clothes = null,
        .color = Effects.settings_default.color,
        .depth = false,
        .hair = null,
        .mirror = Effects.settings_default.mirror,
        .portrait = false,
        .portrait_matrix = .{ 1, 0, 0, 0, 1, 0 },
    };
}

fn session_time(context: *const Context, session: *const Session) !Row {
    assert(session.parts >= 1);
    assert(session.frame.len == session.output.len);

    const operations = session.matting.operations.slice();
    const ranges = ranges_of(operations);
    var row: Row = @splat(Timing.empty);
    var discarded: Row = @splat(Timing.empty);

    for (0..runs_warm) |_| try frame_time(context, session, &discarded);

    const schedule: Schedule = .{ .operations = operations, .ranges = &ranges, .session = session };

    for (0..runs_measured) |_| {
        try groups_time(context, &schedule, &row);
        try frame_time(context, session, &row);
    }

    assert(row[@backingInt(Column.total)].count == runs_measured);

    return row;
}

const Schedule = struct {
    operations: []const Operation,
    ranges: *const Ranges,
    session: *const Session,
};

fn groups_time(context: *const Context, schedule: *const Schedule, row: *Row) !void {
    assert(schedule.operations.len > 0);
    assert(schedule.ranges.last[group_count - 1] == schedule.operations.len);

    const ranges = schedule.ranges;
    var stages: u64 = 0;

    for (std.enums.values(Group)) |group| {
        const index = @backingInt(group);
        const span = schedule.operations[ranges.first[index]..ranges.last[index]];
        const start = std.Io.Clock.awake.now(context.io);

        try schedule.session.host.run(span);

        const elapsed = elapsed_since(context, start);

        row[index].record(elapsed);

        if (group != .network) stages += elapsed;
    }

    row[@backingInt(Column.stages)].record(stages);
}

fn frame_time(context: *const Context, session: *const Session, row: *Row) !void {
    assert(session.matting.regions.frames != null);
    assert(session.frame.len == session.output.len);

    const frames = session.matting.regions.frames.?;
    const host = session.host;
    const start = std.Io.Clock.awake.now(context.io);

    try host.write_bytes(frames.input, session.frame);
    try host.run(session.matting.operations.slice());
    try host.read_bytes(frames.output, session.output);

    row[@backingInt(Column.total)].record(elapsed_since(context, start));
}

fn elapsed_since(context: *const Context, start: std.Io.Timestamp) u64 {
    assert(start.nanoseconds >= 0);
    assert(context.model.len > 0);

    const nanoseconds = start.durationTo(std.Io.Clock.awake.now(context.io)).nanoseconds;

    assert(nanoseconds >= 0);

    return @intCast(nanoseconds);
}

fn ranges_of(operations: []const Operation) Ranges {
    assert(operations.len > 8);
    assert(operations[0] == .unpack);

    var refine: u32 = 0;
    var mask: u32 = 0;

    for (operations, 0..) |*operation, index| {
        if (operation.* == .refine) refine = @intCast(index);
        if (operation.* == .mask) mask = @intCast(index);
    }

    const last: u32 = @intCast(operations.len);

    assert(refine + 1 == mask);
    assert(operations[last - 1] == .composite);

    return .{
        .first = .{ 0, 1, refine, mask, mask + 1, last - 1 },
        .last = .{ 1, refine, mask, mask + 1, last - 1, last },
    };
}

fn row_print(session: *const Session, row: *const Row) void {
    assert(session.parts >= 1);
    assert(row.len == column_count);

    std.debug.print("{s:<6} {d:>5}", .{ session.size.label, session.parts });

    for (row) |*timing| {
        std.debug.print(" {d:>7.2}/{d:>7.2}", .{ timing.mean(), timing.worst_milliseconds() });
    }

    std.debug.print("\n", .{});
}

fn frame_fill(frame: []u8, size: *const Size) void {
    assert(frame.len == @as(usize, size.width) * size.height * 2);
    assert(size.width % 2 == 0);

    for (0..size.height) |row| {
        for (0..@divExact(size.width, 2)) |pair| {
            const column: u32 = @intCast(pair * 2);
            const left = portrait_sample(size, .{ .column = column, .row = @intCast(row) });
            const right = portrait_sample(size, .{ .column = column + 1, .row = @intCast(row) });
            const offset = (row * size.width + column) * 2;

            frame[offset..][0..4].* = engine.cpu.pack(&.{ .left = left, .right = right });
        }
    }
}

const Pixel = struct {
    column: u32,
    row: u32,
};

fn portrait_sample(size: *const Size, pixel: Pixel) [3]f32 {
    assert(pixel.column < size.width);
    assert(pixel.row < size.height);

    const column = @divFloor(pixel.column * portrait_width, size.width);
    const row = @divFloor(pixel.row * portrait_height, size.height);
    const index = row * portrait_width + column;
    const plane = portrait_height * portrait_width;
    var result: [3]f32 = undefined;

    for (&result, 0..) |*value, channel| {
        const level: f32 = @floatFromInt(portrait[channel * plane + index]);

        value.* = level / 255;
    }

    assert(result[0] <= 1);

    return result;
}

fn operations_main(context: *const Context, session: *const Session) !void {
    assert(session.parts >= 1);
    assert(session.parts <= engine.Workers.parts_max);
    assert(session.size.height == sizes[0].height);

    session.host.states_reset(session.matting);

    var timings: [engine.program.operations_max]Timing = @splat(Timing.empty);
    const operations = session.matting.operations.slice();

    for (0..runs_warm + runs_measured) |run| {
        for (operations, timings[0..operations.len]) |*operation, *timing| {
            const start = std.Io.Clock.awake.now(context.io);

            session.host.execute(operation);

            const elapsed = elapsed_since(context, start);

            if (run >= runs_warm) timing.record(elapsed);
        }
    }

    std.debug.print("{s} on {d} parts, mean / worst milliseconds per operation\n", .{
        session.size.label,
        session.parts,
    });

    for (operations, timings[0..operations.len], 0..) |*operation, *timing, index| {
        std.debug.print("{d:>4} {s:<24} {d:>7.3}/{d:>7.3}\n", .{
            index,
            @tagName(operation.*),
            timing.mean(),
            timing.worst_milliseconds(),
        });
    }
}

fn jpeg_main(context: *const Context) !void {
    assert(jpeg_paths.len > 0);
    assert(jpeg.limits.width_max > 0);

    const allocator = context.allocator;
    const output = try allocator.alloc(u8, jpeg.limits.output_bytes_max);
    defer allocator.free(output);

    const decoder = try allocator.create(jpeg.Decoder);
    defer allocator.destroy(decoder);

    const buffer = try allocator.alloc(u8, model_bytes_max);
    defer allocator.free(buffer);

    std.debug.print("mean / worst milliseconds over {d} decodes after {d} warm-up decodes\n", .{
        decodes_measured,
        decodes_warm,
    });

    for (jpeg_paths) |path| {
        const bytes = clip_read(context, path, buffer) catch |err| {
            std.debug.print("{s} is missing ({t}); just clips makes it\n", .{ path, err });

            continue;
        };

        const decode: Decode = .{
            .bytes = bytes,
            .decoder = decoder,
            .io = context.io,
            .output = output,
        };

        try decode_time(&decode);
        std.debug.print("  {s}\n", .{path});
    }
}

fn clip_read(context: *const Context, path: []const u8, buffer: []u8) ![]const u8 {
    assert(path.len > 0);
    assert(buffer.len == model_bytes_max);

    const bytes = try std.Io.Dir.cwd().readFile(context.io, path, buffer);

    if (bytes.len == buffer.len) return error.StreamTooLong;

    return bytes;
}

const Decode = struct {
    bytes: []const u8,
    decoder: *jpeg.Decoder,
    io: std.Io,
    output: []u8,
};

fn decode_time(decode: *const Decode) !void {
    assert(decode.bytes.len > 0);
    assert(decode.output.len > 0);

    var timing: Timing = .empty;
    var image = try decode.decoder.decode(decode.bytes, decode.output);

    for (0..decodes_warm + decodes_measured) |run| {
        const start = std.Io.Clock.awake.now(decode.io);

        image = try decode.decoder.decode(decode.bytes, decode.output);

        const nanoseconds = start.durationTo(std.Io.Clock.awake.now(decode.io)).nanoseconds;

        if (run >= decodes_warm) timing.record(@intCast(nanoseconds));
    }

    std.debug.print("{d}x{d} {t} {d} bytes, {d} restart markers: {d:.3}/{d:.3}", .{
        image.width,
        image.height,
        image.sampling,
        decode.bytes.len,
        restart_markers_count(decode.bytes),
        timing.mean(),
        timing.worst_milliseconds(),
    });
}

fn restart_markers_count(bytes: []const u8) u32 {
    assert(bytes.len > 0);
    assert(bytes.len <= jpeg.limits.bytes_max);

    var count: u32 = 0;

    for (bytes[0 .. bytes.len - 1], bytes[1..]) |first, second| {
        if (first != 0xff) continue;
        if (second < 0xd0) continue;
        if (second > 0xd7) continue;

        count += 1;
    }

    assert(count < bytes.len);

    return count;
}
