const std = @import("std");

const conversion_parity = @import("conversion_parity.zig");
const engine = @import("../engine.zig");
const parity = @import("parity.zig");
const portrait_parity = @import("portrait_parity.zig");

const Allocator = std.mem.Allocator;
const Device = engine.Device;
const Matting = engine.Matting;
const program = engine.program;
const assert = std.debug.assert;
const testing = std.testing;

const Configuration = struct {
    height: u32,
    internal: u32,
    width: u32,

    fn ratio(configuration: Configuration) f32 {
        assert(configuration.internal <= configuration.width);
        assert(configuration.width % 2 == 0);

        const internal: f32 = @floatFromInt(configuration.internal);
        const width: f32 = @floatFromInt(configuration.width);
        const result = internal / width;

        assert(result > 0);
        assert(result <= 1);

        return result;
    }
};

const Phase = enum {
    frame,
    network,
    program,
    stages,
};

const Clock = enum {
    process,
    thread,
    wall,
};

const Samples = struct {
    count: u32,
    values: [@typeInfo(Clock).@"enum".field_names.len][runs]i96,

    fn add(samples: *Samples, clock: Clock, nanoseconds: i96) void {
        assert(samples.count < runs);
        assert(nanoseconds >= 0);

        samples.values[@backingInt(clock)][samples.count] = nanoseconds;
    }

    fn statistics(samples: *Samples, clock: Clock) Statistics {
        assert(samples.count == runs);
        assert(runs > 1);

        const values = samples.values[@backingInt(clock)][0..runs];
        var total: i96 = 0;

        std.mem.sort(i96, values, {}, std.sort.asc(i96));

        for (values) |value| total += value;

        return .{
            .mean = milliseconds_of(@divFloor(total, runs)),
            .median = milliseconds_of(values[@divFloor(runs, 2)]),
            .minimum = milliseconds_of(values[0]),
            .worst = milliseconds_of(values[runs - 1]),
        };
    }
};

const Statistics = struct {
    mean: f64,
    median: f64,
    minimum: f64,
    worst: f64,
};

fn milliseconds_of(nanoseconds: i96) f64 {
    assert(nanoseconds >= 0);
    assert(std.time.ns_per_ms > 0);

    const value: f64 = @floatFromInt(nanoseconds);
    const result = value / std.time.ns_per_ms;

    assert(result >= 0);

    return result;
}

fn nanoseconds_since(io: std.Io, start: std.Io.Timestamp, clock: std.Io.Clock) i96 {
    assert(start.nanoseconds >= 0);
    assert(clock != .real);

    const result = start.durationTo(std.Io.Timestamp.now(io, clock)).nanoseconds;

    assert(result >= 0);

    return result;
}

const Split = struct {
    network: program.Program,
    stages: program.Program,

    fn fill(split: *Split, operations: []const program.Operation) void {
        assert(operations.len > 0);
        assert(operations.len <= program.operations_max);

        split.network = .empty;
        split.stages = .empty;

        for (operations) |operation| {
            switch (operation) {
                .blur, .composite, .mask, .unpack => split.stages.append(operation),
                else => split.network.append(operation),
            }
        }

        assert(split.network.count + split.stages.count == operations.len);
    }
};

const Bench = struct {
    device: *Device,
    input: []const u8,
    matting: *const Matting,
    output: []u8,
    split: *const Split,

    fn once(bench: *const Bench, phase: Phase) !void {
        assert(bench.input.len == bench.output.len);
        assert(bench.split.network.count > 0);

        switch (phase) {
            .frame => {
                const frames = bench.matting.regions.frames.?;

                try bench.device.write_bytes(frames.input, bench.input);
                try bench.device.run(bench.matting.operations.slice());
                try bench.device.read_bytes(frames.output, bench.output);
            },
            .network => {
                try bench.device.run(bench.split.network.slice());
                try bench.device.synchronize();
            },
            .program => {
                try bench.device.run(bench.matting.operations.slice());
                try bench.device.synchronize();
            },
            .stages => {
                try bench.device.run(bench.split.stages.slice());
                try bench.device.synchronize();
            },
        }
    }

    fn measure(bench: *const Bench, phase: Phase, samples: *Samples) !void {
        assert(runs >= 200);
        assert(warm_up > 0);

        const io = testing.io;

        for (0..warm_up) |_| try bench.once(phase);

        samples.count = 0;

        for (0..runs) |_| {
            const wall = std.Io.Timestamp.now(io, .awake);
            const thread = std.Io.Timestamp.now(io, .cpu_thread);
            const process = std.Io.Timestamp.now(io, .cpu_process);

            try bench.once(phase);

            samples.add(.wall, nanoseconds_since(io, wall, .awake));
            samples.add(.thread, nanoseconds_since(io, thread, .cpu_thread));
            samples.add(.process, nanoseconds_since(io, process, .cpu_process));
            samples.count += 1;
        }
    }
};

const configurations = [_]Configuration{
    .{ .height = 720, .internal = 480, .width = 1280 },
    .{ .height = 1080, .internal = 480, .width = 1920 },
    .{ .height = 720, .internal = 640, .width = 1280 },
    .{ .height = 1080, .internal = 640, .width = 1920 },
    .{ .height = 720, .internal = 768, .width = 1280 },
    .{ .height = 1080, .internal = 768, .width = 1920 },
};

const attribute_local_bytes: i32 = 3;
const attribute_registers: i32 = 4;
const attribute_shared_bytes: i32 = 1;
const attributes = [_]i32{ attribute_registers, attribute_local_bytes, attribute_shared_bytes };
const blur_radius_max: u32 = 16;
const blur_strength: f32 = 0.6;
const profile_runs: u32 = 100;
const profile_warm_up: u32 = 20;
const runs: u32 = 400;
const warm_up: u32 = 50;

comptime {
    assert(runs >= 200);
    assert(configurations.len == 6);
}

test "the GPU executor timings at every internal size" {
    assert(configurations.len > 0);
    assert(parity.model_path.len > 0);

    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    const samples = try allocator.create(Samples);
    defer allocator.destroy(samples);

    std.debug.print(
        "\nGPU timings over {d} runs in milliseconds: wall minimum, median, mean, worst; " ++
            "thread and process CPU median\n",
        .{runs},
    );

    for (configurations) |configuration| {
        for ([_]engine.cuda.Scheduling{ .blocking, .spin }) |scheduling| {
            const context: Context = .{
                .configuration = configuration,
                .model = model,
                .samples = samples,
                .scheduling = scheduling,
            };

            try configuration_time(allocator, &context);
        }
    }
}

const Context = struct {
    configuration: Configuration,
    model: []const u8,
    samples: *Samples,
    scheduling: engine.cuda.Scheduling,
};

test "the GPU operation profile" {
    assert(profile_runs > 0);
    assert(configurations.len > 0);

    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    const configuration = configurations[0];
    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &.{
        .effects = true,
        .guided = true,
        .height = configuration.height,
        .ratio = configuration.ratio(),
        .width = configuration.width,
    });

    defer matting.deinit(allocator);

    matting.settings_apply(&settings_of(matting));

    const device = try allocator.create(Device);
    defer allocator.destroy(device);

    try device.init(allocator, matting.executable(), .{ .io = testing.io, .parts = 1 });
    defer device.deinit(allocator);

    try registers_print(device);
    try operations_profile(device, matting.operations.slice());
}

test "the GPU portrait profile" {
    assert(profile_runs > 0);
    assert(configurations.len > 0);

    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    var models: portrait_parity.Models = undefined;

    try models.read(allocator);
    defer models.free(allocator);

    const configuration = configurations[0];
    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, model, &.{
        .effects = true,
        .guided = true,
        .height = configuration.height,
        .portrait = models.portrait(),
        .ratio = configuration.ratio(),
        .width = configuration.width,
    });

    defer matting.deinit(allocator);

    var settings = settings_of(matting);

    settings.portrait = true;
    matting.settings_apply(&settings);

    const device = try allocator.create(Device);
    defer allocator.destroy(device);

    try device.init(allocator, matting.executable(), .{ .io = testing.io, .parts = 1 });
    defer device.deinit(allocator);

    const spans = matting.portrait_spans.?;

    try device.run(matting.operations.operations[spans.source.first..][0..spans.source.count]);
    try operations_profile(device, matting.program_active());
}

test "the GPU X-VC step profile" {
    assert(profile_runs > 0);
    assert(profile_warm_up > 0);

    const allocator = testing.allocator;
    const loaded = try conversion_parity.Loaded.open(allocator);
    defer loaded.close(allocator);

    const device = try allocator.create(Device);
    defer allocator.destroy(device);

    const options: Device.Options = .{ .io = testing.io, .parts = 1, .precision = .single };

    try device.init(allocator, loaded.conversion.executable(), options);
    defer device.deinit(allocator);

    try loaded.window_load(Device, device);
    try operations_profile(device, loaded.conversion.operations.slice());
}

fn registers_print(device: *const Device) !void {
    assert(device.module != 0);
    assert(device.functions.resize != 0);

    inline for (@typeInfo(@TypeOf(device.functions)).@"struct".field_names) |name| {
        const field = @field(device.functions, name);
        const single = @TypeOf(field) == engine.cuda.Handle;
        const handles: []const engine.cuda.Handle = if (single) &.{field} else &field;

        for (handles, 0..) |handle, index| {
            if (handle == 0) continue;

            var values: [attributes.len]i32 = @splat(0);

            for (&values, attributes) |*value, attribute| {
                try device.driver.check(device.driver.function_attribute(value, attribute, handle));
            }

            std.debug.print(
                "{s}_{d}: registers {d} local {d} shared {d}\n",
                .{ name, index, values[0], values[1], values[2] },
            );
        }
    }
}

fn operations_profile(device: *Device, operations: []const program.Operation) !void {
    assert(operations.len > 0);
    assert(operations.len <= program.operations_max);

    var sums: [program.operations_max]f32 = @splat(0);
    var milliseconds: [program.operations_max]f32 = undefined;

    for (0..profile_warm_up) |_| try device.run(operations);

    for (0..profile_runs) |_| {
        try device.profile(operations, milliseconds[0..operations.len]);

        for (sums[0..operations.len], milliseconds[0..operations.len]) |*sum, value| {
            sum.* += value;
        }
    }

    const count: f32 = @floatFromInt(profile_runs);
    var total: f32 = 0;

    for (operations, sums[0..operations.len], 0..) |operation, sum, index| {
        const region = region_of(operation);
        const mean = sum / count;

        total += mean;

        std.debug.print("{d:>3} {t:<18} {d:>7} {d:>5} {d:.4}\n", .{
            index,
            operation,
            if (region) |output| output.plane_size() else 0,
            if (region) |output| output.channels else 0,
            mean,
        });
    }

    std.debug.print("total {d:.4}\n", .{total});
}

fn region_of(operation: program.Operation) ?program.Region {
    return switch (operation) {
        .dense => |dense| dense.output,
        .depthwise => |depthwise| depthwise.output,
        .excitation => |excitation| excitation.tensor,
        .pointwise => |pointwise| pointwise.output,
        else => null,
    };
}

fn configuration_time(allocator: Allocator, context: *const Context) !void {
    assert(context.model.len > 0);
    assert(context.configuration.height > 0);

    const configuration = context.configuration;
    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(allocator, context.model, &.{
        .effects = true,
        .guided = true,
        .height = configuration.height,
        .ratio = configuration.ratio(),
        .width = configuration.width,
    });

    defer matting.deinit(allocator);

    matting.settings_apply(&settings_of(matting));

    const device = try allocator.create(Device);
    defer allocator.destroy(device);

    const options: Device.Options = .{
        .io = testing.io,
        .parts = 1,
        .scheduling = context.scheduling,
    };

    try device.init(allocator, matting.executable(), options);
    defer device.deinit(allocator);

    const split = try allocator.create(Split);
    defer allocator.destroy(split);

    split.fill(matting.operations.slice());

    const size = matting.regions.frames.?.input.size() * @sizeOf(f32);
    const buffers = try allocator.alloc(u8, 2 * size);
    defer allocator.free(buffers);

    frame_fill(buffers[0..size], configuration);

    const bench: Bench = .{
        .device = device,
        .input = buffers[0..size],
        .matting = matting,
        .output = buffers[size..],
        .split = split,
    };

    try bench.device.write_bytes(matting.regions.frames.?.input, bench.input);
    try report(&bench, context);
}

fn report(bench: *const Bench, context: *const Context) !void {
    assert(bench.split.stages.count > 0);
    assert(context.configuration.internal > 0);

    const extent = bench.matting.extent(0);
    const configuration = context.configuration;
    const phases: []const Phase = if (context.scheduling == .spin)
        &.{.frame}
    else
        &.{ .frame, .network, .stages, .program };

    for (phases) |phase| {
        try bench.measure(phase, context.samples);

        const wall = context.samples.statistics(.wall);
        const thread = context.samples.statistics(.thread);
        const process = context.samples.statistics(.process);

        std.debug.print(
            "{d}x{d} internal {d}x{d} {t} {t:<7} wall {d:.3} {d:.3} {d:.3} {d:.3} " ++
                "cpu {d:.3} {d:.3}\n",
            .{
                configuration.width,
                configuration.height,
                extent.width,
                extent.height,
                context.scheduling,
                phase,
                wall.minimum,
                wall.median,
                wall.mean,
                wall.worst,
                thread.median,
                process.median,
            },
        );
    }
}

fn settings_of(matting: *const Matting) Matting.Settings {
    assert(matting.stages != null);
    assert(blur_strength > 0);

    const width: f32 = @floatFromInt(matting.extent(0).width);
    const radius: u32 = @intFromFloat(@round(blur_strength * width / 30));

    return .{
        .alpha_high = 0.95,
        .alpha_low = 0.05,
        .background = .blur,
        .blur_radius = std.math.clamp(radius, 1, blur_radius_max),
        .clothes = null,
        .color = .{ 0.11, 0.12, 0.13 },
        .depth = false,
        .hair = null,
        .mirror = true,
        .portrait = false,
        .portrait_matrix = .{ 1, 0, 0, 0, 1, 0 },
    };
}

fn frame_fill(bytes: []u8, configuration: Configuration) void {
    assert(bytes.len == configuration.width * configuration.height * 2);
    assert(configuration.width % 2 == 0);

    const pairs = @divExact(configuration.width, 2);

    for (0..configuration.height) |row| {
        for (0..pairs) |pair| {
            const luma: u8 = @intCast(16 + (row + pair * 2) % 220);
            const blue: u8 = @intCast(16 + (row * 3) % 224);
            const red: u8 = @intCast(16 + (pair * 5) % 224);
            const offset = (row * pairs + pair) * 4;

            bytes[offset..][0..4].* = .{ luma, blue, luma +| 7, red };
        }
    }
}
