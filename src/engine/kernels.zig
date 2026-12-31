const std = @import("std");

const cpu = @import("cpu.zig");
const launch = @import("launch.zig");
const motion = @import("motion.zig");
const options = @import("kernel_options");
const program = @import("program.zig");

const Region = program.Region;
const Value = if (options.half) f16 else f32;
const assert = std.debug.assert;

pub const panic = std.debug.no_panic;

const Arena = extern struct {
    activations: [*]Value,
    activations_count: u32,
    weights_count: u32,
    weights: [*]const f32,

    fn of(base: program.Base) Arena {
        assert(base.activations != 0);
        assert(base.weights != 0);

        return .{
            .activations = @ptrFromInt(base.activations),
            .activations_count = base.activations_count,
            .weights = @ptrFromInt(base.weights),
            .weights_count = base.weights_count,
        };
    }

    fn check(arena: *const Arena, region: Region) void {
        assert(region.size() > 0);
        assert(region.offset + region.size() <= arena.activations_count);
    }

    fn check_parameters(arena: *const Arena, parameters: program.Parameters) void {
        assert(parameters.weights + parameters.weights_count <= arena.weights_count);
        assert(parameters.bias + parameters.bias_count <= arena.weights_count);
    }

    fn load(arena: *const Arena, offset: u32) f32 {
        assert(arena.activations_count > 0);
        assert(offset < arena.activations_count);

        const result: f32 = @floatCast(arena.activations[offset]);

        assert(!std.math.isNan(result));

        return result;
    }

    fn store(arena: *const Arena, region: Region, index: u32, result: f32) void {
        assert(arena.activations_count > 0);
        assert(index < region.size());
        assert(!std.math.isNan(result));

        arena.activations[region.offset + index] = @floatCast(result);
    }
};

const Values = extern struct {
    count: u32,
    pointer: [*]Value,

    fn of(address: u64, region: Region) Values {
        assert(address != 0);
        assert(region.size() > 0);

        const base: [*]Value = @ptrFromInt(address);

        return .{ .count = region.size(), .pointer = base + region.offset };
    }

    fn plane(values: Values, span: program.Span) Values {
        assert(span.count > 0);
        assert(span.first + span.count <= values.count);

        return .{ .count = span.count, .pointer = values.pointer + span.first };
    }

    fn load(values: Values, index: u32) f32 {
        assert(values.count > 0);
        assert(index < values.count);

        const result: f32 = @floatCast(values.pointer[index]);

        assert(!std.math.isNan(result));

        return result;
    }

    fn store(values: Values, index: u32, result: f32) void {
        assert(values.count > 0);
        assert(index < values.count);
        assert(!std.math.isNan(result));

        values.pointer[index] = @floatCast(result);
    }
};

const Floats = extern struct {
    count: u32,
    pointer: [*]f32,

    fn of(address: u64, count: u32) Floats {
        assert(address != 0);
        assert(count > 0);

        return .{ .count = count, .pointer = @ptrFromInt(address) };
    }

    fn load(floats: Floats, index: u32) f32 {
        assert(floats.count > 0);
        assert(index < floats.count);

        const result = floats.pointer[index];

        assert(!std.math.isNan(result));

        return result;
    }

    fn store(floats: Floats, index: u32, result: f32) void {
        assert(floats.count > 0);
        assert(index < floats.count);
        assert(!std.math.isNan(result));

        floats.pointer[index] = result;
    }
};

const Fragments = extern struct {
    count: u32,
    pointer: [*]const @Vector(4, u32),

    fn of(address: u64, count: u32) Fragments {
        assert(address != 0);
        assert(address % 16 == 0);
        assert(count > 0);

        return .{ .count = count, .pointer = @ptrFromInt(address) };
    }

    fn load(fragments: Fragments, index: u32) Fragment {
        assert(fragments.count > 0);
        assert(index < fragments.count);

        const result: Fragment = fragments.pointer[index];

        assert(result.len == 4);

        return result;
    }
};

const Bytes = extern struct {
    count: u32,
    pointer: [*]u8,

    fn of(address: u64, count: u32) Bytes {
        assert(address != 0);
        assert(count > 0);

        return .{ .count = count, .pointer = @ptrFromInt(address) };
    }

    fn quad(bytes: Bytes, index: u32) [4]u8 {
        assert(bytes.count % 4 == 0);
        assert(index * 4 + 4 <= bytes.count);

        const result = bytes.pointer[index * 4 ..][0..4].*;

        assert(result.len == 4);

        return result;
    }

    fn quad_store(bytes: Bytes, index: u32, result: [4]u8) void {
        assert(bytes.count % 4 == 0);
        assert(index * 4 + 4 <= bytes.count);
        assert(result.len == 4);

        bytes.pointer[index * 4 ..][0..4].* = result;
    }
};

const Fragment = [4]u32;

const SharedFloats = extern struct {
    pointer: [*]addrspace(.shared) f32,
};

const SharedWords = extern struct {
    pointer: [*]addrspace(.shared) u32,
};

const Position = struct {
    channel: u32,
    column: u32,
    row: u32,

    fn of(region: Region, index: u32) Position {
        assert(index < region.size());
        assert(region.width > 0);

        const plane_size = region.plane_size();
        const pixel = index % plane_size;

        return .{
            .channel = @divFloor(index, plane_size),
            .column = pixel % region.width,
            .row = @divFloor(pixel, region.width),
        };
    }
};

const Tap = struct {
    channel: u32,
    filter: u32,
};

const View = struct {
    input: Region,
    window: program.Window,
};

const Point = struct {
    column: u32,
    row: u32,
};

pub const block_size: u32 = 256;
pub const blur_weight_min: f32 = 0.02;
pub const exponent_max: f32 = 126;
pub const kernel_max: u32 = 14;

fn thread() u32 {
    const group = @workGroupId(0);
    const index = group * block_size + @workItemId(0);

    assert(@workGroupSize(0) == block_size);
    assert(@divFloor(index, block_size) == group);

    return index;
}

fn activation_of(parameters: program.Parameters) cpu.Activation {
    assert(parameters.activation < @typeInfo(cpu.Activation).@"enum".field_names.len);

    return @fromBackingInt(parameters.activation);
}

fn bias_of(arena: *const Arena, parameters: program.Parameters, channel: u32) f32 {
    assert(arena.weights_count > 0);
    assert(parameters.bias + parameters.bias_count <= arena.weights_count);

    if (parameters.bias_count == 0) return 0;

    assert(channel < parameters.bias_count);

    const result = arena.weights[parameters.bias + channel];

    assert(!std.math.isNan(result));

    return result;
}

const Bias = struct {
    address: u64,
    channels: u32,

    fn at(bias: Bias, channel: u32) f32 {
        assert(bias.channels > 0);
        assert(bias.channels % 4 == 0);
        assert(channel < 2 * program.channels_max);

        if (bias.address == 0) return 0;
        if (channel >= bias.channels) return 0;

        return Floats.of(bias.address, bias.channels).load(channel);
    }
};

fn barrier() void {
    assert(@workGroupSize(0) > 0);
    assert(@workGroupSize(0) <= 1024);

    if (options.half) {
        asm volatile ("barrier.sync 0;" ::: .{ .memory = true });
    } else {
        asm volatile ("bar.sync 0;" ::: .{ .memory = true });
    }
}

fn exponential_base_two(value: f32) f32 {
    assert(!std.math.isNan(value));
    assert(value <= exponent_max);

    const result = asm ("ex2.approx.f32 %[result], %[value];"
        : [result] "=f" (-> f32),
        : [value] "f" (value),
    );

    assert(result >= 0);

    return result;
}

fn erf_of(value: f32) f32 {
    assert(!std.math.isNan(value));
    assert(cpu.erf_p > 0);

    const coefficients = cpu.erf_coefficients;
    const magnitude = @abs(value);
    const ratio: f32 = 1 / @mulAdd(f32, magnitude, cpu.erf_p, 1);
    var polynomial: f32 = coefficients[4];

    polynomial = @mulAdd(f32, polynomial, ratio, coefficients[3]);
    polynomial = @mulAdd(f32, polynomial, ratio, coefficients[2]);
    polynomial = @mulAdd(f32, polynomial, ratio, coefficients[1]);
    polynomial = @mulAdd(f32, polynomial, ratio, coefficients[0]);
    polynomial *= ratio;

    const decay = exponential_base_two(-magnitude * magnitude * std.math.log2e);
    const positive = 1 - polynomial * decay;
    const result = if (value < 0) -positive else positive;

    assert(result >= -1);
    assert(result <= 1);

    return result;
}

fn per_thread(comptime total: u32) u32 {
    assert(total > 0);
    assert(launch.block_threads > 0);

    return @divFloor(total + launch.block_threads - 1, launch.block_threads);
}

export fn resize(arguments: program.Resize) callconv(.kernel) void {
    assert(arguments.scale > 0);
    assert(arguments.input.channels == arguments.output.channels);

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.input);
    arena.check(arguments.output);

    const input = arguments.input;
    const position = Position.of(arguments.output, index);

    const vertical_axis: cpu.Axis = .{
        .extent_input = input.height,
        .extent_resized = arguments.resized_height,
        .scale = arguments.scale,
    };

    const horizontal_axis: cpu.Axis = .{
        .extent_input = input.width,
        .extent_resized = arguments.resized_width,
        .scale = arguments.scale,
    };

    if (arguments.area == 1) {
        const footprints: cpu.Footprints = .{
            .columns = cpu.footprint_of(horizontal_axis, position.column),
            .rows = cpu.footprint_of(vertical_axis, position.row),
        };

        const value = area_average(&arena, input, footprints, position.channel);

        return arena.store(arguments.output, index, value);
    }

    if (arguments.mode == @backingInt(program.ResizeMode.nearest)) {
        return arena.store(arguments.output, index, resize_nearest(&arena, arguments, position));
    }

    if (arguments.mode == @backingInt(program.ResizeMode.corners)) {
        return arena.store(arguments.output, index, resize_corners(&arena, arguments, position));
    }

    const corners: Corners = .{
        .horizontal = cpu.sample(horizontal_axis, position.column),
        .vertical = cpu.sample(vertical_axis, position.row),
    };

    arena.store(arguments.output, index, corners.interpolate(&arena, input, position.channel));
}

fn resize_nearest(arena: *const Arena, arguments: program.Resize, position: Position) f32 {
    assert(arena.activations_count > 0);
    assert(position.channel < arguments.input.channels);
    assert(arguments.resized_height > 0);
    assert(arguments.resized_width > 0);

    const input = arguments.input;
    const row = @divFloor(position.row * input.height, arguments.resized_height);
    const column = @divFloor(position.column * input.width, arguments.resized_width);
    const plane = input.offset + position.channel * input.plane_size();

    const result = arena.load(plane + row * input.width + column);

    assert(!std.math.isNan(result));

    return result;
}

fn resize_corners(arena: *const Arena, arguments: program.Resize, position: Position) f32 {
    assert(arena.activations_count > 0);
    assert(position.channel < arguments.input.channels);
    assert(arguments.resized_height > 0);
    assert(arguments.resized_width > 0);

    const input = arguments.input;

    const horizontal: cpu.Corners = .{
        .extent_input = input.width,
        .extent_resized = arguments.resized_width,
    };

    const vertical: cpu.Corners = .{
        .extent_input = input.height,
        .extent_resized = arguments.resized_height,
    };

    const aligned: Corners = .{
        .horizontal = cpu.sample_corners(horizontal, position.column),
        .vertical = cpu.sample_corners(vertical, position.row),
    };

    return aligned.interpolate(arena, input, position.channel);
}

fn area_average(arena: *const Arena, input: Region, footprints: cpu.Footprints, channel: u32) f32 {
    assert(arena.activations_count > 0);
    assert(channel < input.channels);
    assert(footprints.rows.end <= input.height);
    assert(footprints.columns.end <= input.width);

    const rows = footprints.rows;
    const columns = footprints.columns;
    const plane = input.offset + channel * input.plane_size();
    var sum: f32 = 0;

    for (rows.first..rows.end) |row| {
        const line = plane + @as(u32, @intCast(row)) * input.width;
        var across: f32 = 0;

        for (columns.first..columns.end) |column| {
            const cell: u32 = @intCast(column);

            across += arena.load(line + cell) * columns.weight(cell);
        }

        sum += across * rows.weight(@intCast(row));
    }

    const average = sum / (rows.length() * columns.length());

    assert(!std.math.isNan(average));

    return average;
}

export fn channel_mean(arguments: program.Flow) callconv(.kernel) void {
    assert(arguments.output.channels == 1);
    assert(arguments.input.channels > 0);

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.input);
    arena.check(arguments.output);

    const plane_size = arguments.input.plane_size();
    const count: f32 = @floatFromInt(arguments.input.channels);
    var sum: f32 = 0;

    for (0..arguments.input.channels) |channel| {
        const plane = arguments.input.offset + @as(u32, @intCast(channel)) * plane_size;

        sum += arena.load(plane + index);
    }

    arena.store(arguments.output, index, sum / count);
}

export fn pool(arguments: program.Flow) callconv(.kernel) void {
    assert(arguments.input.channels == arguments.output.channels);
    assert(arguments.output.height == @divCeil(arguments.input.height, 2));

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.input);
    arena.check(arguments.output);

    const input = arguments.input;
    const position = Position.of(arguments.output, index);
    const row_end = @min(position.row * 2 + 2, input.height);
    const column_end = @min(position.column * 2 + 2, input.width);
    const plane = input.offset + position.channel * input.plane_size();

    const count: f32 = @floatFromInt(
        (row_end - position.row * 2) * (column_end - position.column * 2),
    );

    var sum: f32 = 0;

    for (position.row * 2..row_end) |row| {
        for (position.column * 2..column_end) |column| {
            sum += arena.load(plane + @as(u32, @intCast(row * input.width + column)));
        }
    }

    arena.store(arguments.output, index, sum / count);
}

export fn normalize(arguments: program.Flow) callconv(.kernel) void {
    assert(arguments.input.channels == 3);
    assert(arguments.output.channels == 3);

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.input);
    arena.check(arguments.output);

    const channel = Position.of(arguments.output, index).channel;
    const raw = arena.load(arguments.input.offset + index);
    const centered: f32 = raw - program.normalize_mean[channel];

    arena.store(arguments.output, index, centered / program.normalize_deviation[channel]);
}

export fn convolution(arguments: program.Convolution) callconv(.kernel) void {
    assert(arguments.window.groups > 0);
    assert(arguments.input.channels % arguments.window.groups == 0);

    const index = thread();
    const input = arguments.input;
    const output = arguments.output;
    const window = arguments.window;
    const parameters = arguments.parameters;

    if (index >= output.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(input);
    arena.check(output);
    arena.check_parameters(parameters);

    const position = Position.of(output, index);
    const per_group_input = @divExact(input.channels, window.groups);
    const per_group_output = @divExact(output.channels, window.groups);
    const kernel_area = window.kernel * window.kernel;
    const channel_first = @divFloor(position.channel, per_group_output) * per_group_input;
    const filter = position.channel * per_group_input * kernel_area;
    const view: View = .{ .input = input, .window = window };
    var sum = bias_of(&arena, parameters, position.channel);

    for (0..per_group_input) |step| {
        const tap: Tap = .{
            .channel = channel_first + @as(u32, @intCast(step)),
            .filter = parameters.weights + filter + @as(u32, @intCast(step)) * kernel_area,
        };

        sum += window_sum(&arena, view, position, tap);
    }

    arena.store(output, index, cpu.activate(activation_of(parameters), sum));
}

export fn depthwise(arguments: program.Convolution) callconv(.kernel) void {
    assert(arguments.window.groups == arguments.input.channels);
    assert(arguments.input.channels == arguments.output.channels);

    const index = thread();
    const input = arguments.input;
    const output = arguments.output;
    const parameters = arguments.parameters;

    if (index >= output.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(input);
    arena.check(output);
    arena.check_parameters(parameters);

    const position = Position.of(output, index);
    const kernel_area = arguments.window.kernel * arguments.window.kernel;
    const view: View = .{ .input = input, .window = arguments.window };

    const tap: Tap = .{
        .channel = position.channel,
        .filter = parameters.weights + position.channel * kernel_area,
    };

    const bias = bias_of(&arena, parameters, position.channel);
    const sum = bias + window_sum(&arena, view, position, tap);

    arena.store(output, index, cpu.activate(activation_of(parameters), sum));
}

fn window_sum(arena: *const Arena, view: View, position: Position, tap: Tap) f32 {
    assert(arena.activations_count > 0);
    assert(tap.channel < view.input.channels);
    assert(view.window.kernel <= kernel_max);
    assert(position.channel < std.math.maxInt(u32));

    const window = view.window;
    const input = view.input;
    const plane = input.offset + tap.channel * input.plane_size();
    const height: i32 = @intCast(input.height);
    const width: i32 = @intCast(input.width);
    const stride: i32 = @intCast(window.stride);
    const padding: i32 = @intCast(window.padding);
    const dilation: i32 = @intCast(window.dilation);
    const origin_row = @as(i32, @intCast(position.row)) * stride - padding;
    const origin_column = @as(i32, @intCast(position.column)) * stride - padding;
    const kernel: i32 = @intCast(window.kernel);
    var sum: f32 = 0;
    var kernel_row: i32 = 0;

    while (kernel_row < kernel) : (kernel_row += 1) {
        const row = origin_row + kernel_row * dilation;

        if (row < 0) continue;
        if (row >= height) continue;

        var kernel_column: i32 = 0;

        while (kernel_column < kernel) : (kernel_column += 1) {
            const column = origin_column + kernel_column * dilation;

            if (column < 0) continue;
            if (column >= width) continue;

            const pixel: u32 = @intCast(row * width + column);
            const tap_index: u32 = @intCast(kernel_row * kernel + kernel_column);
            const weight = arena.weights[tap.filter + tap_index];

            sum = @mulAdd(f32, weight, arena.load(plane + pixel), sum);
        }
    }

    assert(!std.math.isNan(sum));

    return sum;
}

export fn product(arguments: program.Product) callconv(.kernel) void {
    assert(arguments.left.size() == arguments.output.size());
    assert(arguments.right.size() == arguments.output.size() or arguments.right.channels == 1);

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);
    const broadcast = arguments.right.size() != arguments.output.size();
    const right_index = if (broadcast) index % arguments.output.plane_size() else index;

    arena.check(arguments.left);
    arena.check(arguments.right);
    arena.check(arguments.output);

    const left = arena.load(arguments.left.offset + index);
    const right = arena.load(arguments.right.offset + right_index);

    arena.store(arguments.output, index, left * right);
}

export fn covariance(arguments: program.Covariance) callconv(.kernel) void {
    assert(arguments.guide.size() == arguments.cross.size());
    assert(arguments.target.size() == arguments.cross.size());

    const index = thread();

    if (index >= arguments.cross.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.cross);
    arena.check(arguments.guide);
    arena.check(arguments.target);

    const cross = arena.load(arguments.cross.offset + index);
    const guide = arena.load(arguments.guide.offset + index);
    const target = arena.load(arguments.target.offset + index);

    arena.store(arguments.cross, index, cross - guide * target);
}

export fn offsets(arguments: program.Offset) callconv(.kernel) void {
    assert(arguments.slope.size() == arguments.offset.size());
    assert(arguments.guide.size() == arguments.offset.size());

    const index = thread();

    if (index >= arguments.offset.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.offset);
    arena.check(arguments.slope);
    arena.check(arguments.guide);
    arena.check(arguments.target);

    const slope = arena.load(arguments.slope.offset + index);
    const guide = arena.load(arguments.guide.offset + index);
    const target = arena.load(arguments.target.offset + index);

    arena.store(arguments.offset, index, target - slope * guide);
}

export fn recurrent_reset(arguments: program.Recurrent) callconv(.kernel) void {
    assert(arguments.gates.channels == 2 * arguments.hidden.channels);
    assert(arguments.reset.size() == arguments.hidden.size());

    const index = thread();

    if (index >= arguments.reset.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.reset);
    arena.check(arguments.gates);
    arena.check(arguments.hidden);

    const gate = arena.load(arguments.gates.offset + index);
    const hidden = arena.load(arguments.hidden.offset + index);

    arena.store(arguments.reset, index, gate * hidden);
}

export fn recurrent_update(arguments: program.Recurrent) callconv(.kernel) void {
    assert(arguments.gates.channels == 2 * arguments.hidden.channels);
    assert(arguments.candidate.size() == arguments.hidden.size());

    const index = thread();
    const size = arguments.hidden.size();

    if (index >= size) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.gates);
    arena.check(arguments.hidden);
    arena.check(arguments.candidate);

    const update = arena.load(arguments.gates.offset + size + index);
    const previous = arena.load(arguments.hidden.offset + index);
    const proposal = arena.load(arguments.candidate.offset + index);

    arena.store(arguments.hidden, index, (1 - update) * previous + update * proposal);
}

export fn refine(arguments: launch.Refine) callconv(.kernel) void {
    assert(arguments.slope.channels == 4);
    assert(arguments.source.same_plane(arguments.alpha.plane()));

    const index = thread();
    const source = arguments.source;

    if (index >= source.plane_size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.source);
    arena.check(arguments.slope);
    arena.check(arguments.offset);
    arena.check(arguments.foreground);
    arena.check(arguments.alpha);

    const slope = arguments.slope;
    const vertical_axis = cpu.axis_stretch(.{ .input = slope.height, .resized = source.height });
    const horizontal_axis = cpu.axis_stretch(.{ .input = slope.width, .resized = source.width });

    const corners: Corners = .{
        .horizontal = cpu.sample(horizontal_axis, index % source.width),
        .vertical = cpu.sample(vertical_axis, @divFloor(index, source.width)),
    };

    refine_pixel(&arena, arguments, corners, index);
}

inline fn refine_pixel(
    arena: *const Arena,
    arguments: launch.Refine,
    corners: Corners,
    index: u32,
) void {
    assert(corners.vertical.second < arguments.slope.height);
    assert(arena.activations_count > 0);
    assert(index < arguments.source.plane_size());

    const ceiling = Floats.of(arguments.exposure, 1).load(0);
    const plane_size = arguments.source.plane_size();
    const pixel = arguments.source.offset + index;
    const red = arena.load(pixel);
    const green = arena.load(pixel + plane_size);
    const blue = arena.load(pixel + 2 * plane_size);
    const sum: f32 = red + green + blue;
    const guide = [4]f32{ red, green, blue, sum / 3 };

    inline for (guide, 0..) |value, channel| {
        const channel_index: u32 = @intCast(channel);
        const slope_value = corners.interpolate(arena, arguments.slope, channel_index);
        const offset_value = corners.interpolate(arena, arguments.offset, channel_index);
        const result = slope_value * value + offset_value;

        if (channel < 3) {
            const target = channel_index * plane_size + index;

            arena.store(arguments.foreground, target, std.math.clamp(result + value, 0, ceiling));
        } else {
            arena.store(arguments.alpha, index, std.math.clamp(result, 0, 1));
        }
    }
}

const Corners = struct {
    horizontal: cpu.Sample,
    vertical: cpu.Sample,

    fn interpolate(corners: Corners, arena: *const Arena, region: Region, channel: u32) f32 {
        assert(corners.vertical.first <= corners.vertical.second);
        assert(arena.activations_count > 0);
        assert(channel < region.channels);
        assert(corners.vertical.second < region.height);

        const plane = region.offset + channel * region.plane_size();
        const upper = plane + corners.vertical.first * region.width;
        const lower = plane + corners.vertical.second * region.width;
        const left = corners.horizontal.first;
        const right = corners.horizontal.second;
        const weight_left = corners.horizontal.weight_first;
        const weight_right = corners.horizontal.weight_second;
        const top = arena.load(upper + left) * weight_left +
            arena.load(upper + right) * weight_right;
        const bottom = arena.load(lower + left) * weight_left +
            arena.load(lower + right) * weight_right;
        const weight_top = corners.vertical.weight_first;
        const weight_bottom = corners.vertical.weight_second;
        const result = top * weight_top + bottom * weight_bottom;

        assert(!std.math.isNan(result));

        return result;
    }
};

export fn unpack(arguments: launch.Unpack) callconv(.kernel) void {
    assert(arguments.output.channels == 3);
    assert(arguments.frame_size * 2 == arguments.output.plane_size());

    const index = thread();
    const output = arguments.output;

    if (index >= @divExact(output.plane_size(), 2)) return;

    const values = Values.of(arguments.activations, output);
    const gain = Floats.of(arguments.exposure, 1).load(0);
    const quad = Bytes.of(arguments.frame, arguments.frame_size * 4).quad(index);
    const left: cpu.Pixel = .{ .blue = quad[1], .luma = quad[0], .red = quad[3] };
    const right: cpu.Pixel = .{ .blue = quad[1], .luma = quad[2], .red = quad[3] };
    const pixel_left = index * 2;
    const row = @divFloor(pixel_left, output.width);
    const column = pixel_left % output.width;
    const mirrored = row * output.width + output.width - 1 - column;
    const target_left = if (arguments.mirror == 1) mirrored else pixel_left;
    const target_right = if (arguments.mirror == 1) target_left - 1 else target_left + 1;
    const plane_size = output.plane_size();

    for (cpu.rgb_of(left), cpu.rgb_of(right), 0..) |value_left, value_right, channel| {
        const plane = @as(u32, @intCast(channel)) * plane_size;

        values.store(plane + target_left, value_left * gain);
        values.store(plane + target_right, value_right * gain);
    }
}

export fn guided_gather(arguments: program.GuidedGather) callconv(.kernel) void {
    assert(arguments.subsampled.channels == cpu.guided_subsampled_count);
    assert(arguments.image.channels == 3);

    const index = thread();
    const subsampled = arguments.subsampled;

    if (index >= subsampled.plane_size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.alpha);
    arena.check(arguments.image);
    arena.check(subsampled);

    const image = arguments.image;
    const plane_image = image.plane_size();
    const row = @divFloor(index, subsampled.width);
    const column = index % subsampled.width;
    const row_end = @min(row * 2 + 2, image.height);
    const column_end = @min(column * 2 + 2, image.width);
    var sums: [cpu.guided_subsampled_count]f32 = @splat(0);
    var count: f32 = 0;

    for (row * 2..row_end) |source_row| {
        for (column * 2..column_end) |source_column| {
            const pixel: u32 = @intCast(source_row * image.width + source_column);

            for (sums[0..3], 0..) |*sum, channel| {
                const plane_offset = @as(u32, @intCast(channel)) * plane_image;

                sum.* += arena.load(image.offset + plane_offset + pixel);
            }

            sums[3] += arena.load(arguments.alpha.offset + pixel);
            count += 1;
        }
    }

    for (sums, 0..) |sum, channel| {
        const plane_offset = @as(u32, @intCast(channel)) * subsampled.plane_size();

        arena.store(subsampled, plane_offset + index, sum / count);
    }
}

export fn guided_solve(arguments: launch.GuidedSolve) callconv(.kernel) void {
    assert(arguments.subsampled.same_plane(arguments.coefficients.plane()));
    assert(arguments.epsilon > 0);

    const index = thread();
    const plane_size = arguments.coefficients.plane_size();

    if (index >= plane_size) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.subsampled);
    arena.check(arguments.coefficients);

    const subsampled = arguments.subsampled;
    const row = @divFloor(index, subsampled.width);
    const column = index % subsampled.width;
    const row_end = @min(row + arguments.radius + 1, subsampled.height);
    const column_end = @min(column + arguments.radius + 1, subsampled.width);
    var sums: [cpu.guided_statistic_count]f32 = @splat(0);
    var count: f32 = 0;

    for (row -| arguments.radius..row_end) |window_row| {
        for (column -| arguments.radius..column_end) |window_column| {
            const pixel: u32 = @intCast(window_row * subsampled.width + window_column);
            var values: [cpu.guided_subsampled_count]f32 = undefined;

            for (&values, 0..) |*value, channel| {
                const plane_offset = @as(u32, @intCast(channel)) * plane_size;

                value.* = arena.load(subsampled.offset + plane_offset + pixel);
            }

            const statistics = cpu.guided_statistics(values[0..3].*, values[3]);

            for (&sums, statistics) |*sum, statistic| sum.* += statistic;

            count += 1;
        }
    }

    for (&sums) |*sum| sum.* /= count;

    const gain = Floats.of(arguments.exposure, 1).load(0);
    const coefficients = cpu.guided_coefficients(&sums, arguments.epsilon * gain * gain);

    for (coefficients, 0..) |value, channel| {
        const plane_offset = @as(u32, @intCast(channel)) * plane_size;

        arena.store(arguments.coefficients, plane_offset + index, value);
    }
}

export fn guided_apply(arguments: program.GuidedApply) callconv(.kernel) void {
    assert(arguments.coefficients.channels == cpu.guided_coefficient_count);
    assert(arguments.image.same_plane(arguments.alpha.plane()));

    const index = thread();
    const alpha = arguments.alpha;

    if (index >= alpha.plane_size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(alpha);
    arena.check(arguments.image);
    arena.check(arguments.coefficients);

    const coefficients = arguments.coefficients;
    const row = @divFloor(index, alpha.width);
    const column = index % alpha.width;

    const vertical_axis = cpu.axis_stretch(
        .{ .input = coefficients.height, .resized = alpha.height },
    );

    const horizontal_axis = cpu.axis_stretch(
        .{ .input = coefficients.width, .resized = alpha.width },
    );

    const corners: Corners = .{
        .horizontal = cpu.sample(horizontal_axis, column),
        .vertical = cpu.sample(vertical_axis, row),
    };

    const plane_size = arguments.image.plane_size();
    var value = corners.interpolate(&arena, coefficients, 3);

    for (0..3) |channel| {
        const plane_offset = @as(u32, @intCast(channel)) * plane_size;
        const level = arena.load(arguments.image.offset + plane_offset + index);

        value += corners.interpolate(&arena, coefficients, @intCast(channel)) * level;
    }

    arena.store(alpha, index, std.math.clamp(value, 0, 1));
}

export fn mask(arguments: program.Mask) callconv(.kernel) void {
    assert(arguments.image.channels == 3);
    assert(arguments.output.channels == 4);

    const index = thread();
    const plane_size = arguments.output.plane_size();

    if (index >= plane_size) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.alpha);
    arena.check(arguments.image);
    arena.check(arguments.output);

    const alpha = arena.load(arguments.alpha.offset + index);
    const clear = 1 - std.math.clamp(alpha, 0, 1);
    const weight = clear * clear * clear;

    for (0..3) |channel| {
        const position = @as(u32, @intCast(channel)) * plane_size + index;
        const value = arena.load(arguments.image.offset + position);

        arena.store(arguments.output, position, value * weight);
    }

    arena.store(arguments.output, 3 * plane_size + index, weight);
}

const Run = struct {
    channel: u32,
    line: u32,
    segment: u32,
};

const Window = struct {
    line: cpu.Line,
    radius: u32,
    segment: u32,
};

export fn blur(arguments: program.Blur) callconv(.kernel) void {
    assert(arguments.input.same_plane(arguments.output.plane()));
    assert(arguments.radius > 0);

    const index = thread();
    const input = arguments.input;
    const horizontal = arguments.horizontal == 1;
    const line_count = if (horizontal) input.height else input.width;
    const length = if (horizontal) input.width else input.height;
    const segments = @divFloor(length + launch.blur_segment - 1, launch.blur_segment);

    if (index >= input.channels * line_count * segments) return;

    const layout: Layout = .{ .horizontal = horizontal, .lines = line_count, .segments = segments };
    const run = run_of(layout, index);
    const plane_size = input.plane_size();
    const first = if (horizontal) run.line * input.width else run.line;

    const span: program.Span = .{
        .count = plane_size - first,
        .first = run.channel * plane_size + first,
    };

    const line: cpu.Line = if (horizontal)
        .{ .count = input.width, .stride = 1 }
    else
        .{ .count = input.height, .stride = input.width };

    const planes: Planes = .{
        .source = Values.of(arguments.base.activations, input).plane(span),
        .target = Values.of(arguments.base.activations, arguments.output).plane(span),
    };

    const window: Window = .{ .line = line, .radius = arguments.radius, .segment = run.segment };

    box_segment(&planes, window);
}

const Layout = struct {
    horizontal: bool,
    lines: u32,
    segments: u32,
};

fn run_of(layout: Layout, index: u32) Run {
    assert(layout.lines > 0);
    assert(layout.segments > 0);
    assert(index < std.math.maxInt(u32));

    if (layout.horizontal) {
        return .{
            .channel = @divFloor(index, layout.lines * layout.segments),
            .line = @divFloor(index, layout.segments) % layout.lines,
            .segment = index % layout.segments,
        };
    }

    return .{
        .channel = @divFloor(index, layout.lines * layout.segments),
        .line = index % layout.lines,
        .segment = @divFloor(index, layout.lines) % layout.segments,
    };
}

const Planes = struct {
    source: Values,
    target: Values,
};

fn box_segment(planes: *const Planes, window: Window) void {
    assert(window.radius > 0);
    assert(window.radius <= cpu.blur_radius_max);
    assert(window.segment * launch.blur_segment < window.line.count);
    assert(planes.source.count == planes.target.count);

    const source = planes.source;
    const target = planes.target;
    const stride = window.line.stride;
    const last: i32 = @intCast(window.line.count - 1);
    const reach: i32 = @intCast(window.radius);
    const span: f32 = @floatFromInt(2 * window.radius + 1);
    const first: i32 = @intCast(window.segment * launch.blur_segment);
    const end: i32 = @min(first + @as(i32, launch.blur_segment), last + 1);
    var sum: f32 = 0;
    var step: i32 = first - reach;

    while (step <= first + reach) : (step += 1) {
        const at: u32 = @intCast(std.math.clamp(step, 0, last));

        sum += source.load(at * stride);
    }

    var index = first;

    while (index < end) : (index += 1) {
        const leaving: u32 = @intCast(std.math.clamp(index - reach, 0, last));
        const entering: u32 = @intCast(std.math.clamp(index + reach + 1, 0, last));

        target.store(@as(u32, @intCast(index)) * stride, sum / span);
        sum += source.load(entering * stride);
        sum -= source.load(leaving * stride);
    }
}

export fn composite(arguments: launch.Composite) callconv(.kernel) void {
    assert(arguments.alpha_low < arguments.alpha_high);
    assert(arguments.frame_size * 2 == arguments.alpha.plane_size());

    const index = thread();

    if (index >= @divExact(arguments.alpha.plane_size(), 2)) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.alpha);
    arena.check(arguments.blurred);
    arena.check(arguments.foreground);
    arena.check(arguments.image);
    arena.check(arguments.source);

    const pixel = index * 2;
    const kind: program.Background = @fromBackingInt(arguments.background);

    const colors: cpu.Pair = switch (kind) {
        .none => .{
            .left = composite_camera(&arena, arguments, pixel),
            .right = composite_camera(&arena, arguments, pixel + 1),
        },
        .blur, .color, .image => composite_pair(&arena, arguments, pixel),
    };

    Bytes.of(arguments.frame, arguments.frame_size * 4).quad_store(index, cpu.pack(&colors));
}

inline fn composite_pair(arena: *const Arena, arguments: launch.Composite, pixel: u32) cpu.Pair {
    assert(pixel % 2 == 0);
    assert(pixel + 1 < arguments.alpha.plane_size());
    assert(arena.activations_count > 0);

    const width = arguments.alpha.width;
    const row = @divFloor(pixel, width);
    const column = pixel % width;
    const blurred = arguments.blurred;

    const vertical_axis = cpu.axis_stretch(
        .{ .input = blurred.height, .resized = arguments.alpha.height },
    );

    const horizontal_axis = cpu.axis_stretch(.{ .input = blurred.width, .resized = width });
    const vertical = cpu.sample(vertical_axis, row);

    const corners_left: Corners = .{
        .horizontal = cpu.sample(horizontal_axis, column),
        .vertical = vertical,
    };

    const corners_right: Corners = .{
        .horizontal = cpu.sample(horizontal_axis, column + 1),
        .vertical = vertical,
    };

    return .{
        .left = composite_pixel(arena, arguments, corners_left, pixel),
        .right = composite_pixel(arena, arguments, corners_right, pixel + 1),
    };
}

inline fn composite_camera(arena: *const Arena, arguments: launch.Composite, pixel: u32) [3]f32 {
    assert(pixel < arguments.source.plane_size());
    assert(arena.activations_count > 0);

    const plane_size = arguments.source.plane_size();
    const inverse = 1.0 / Floats.of(arguments.exposure, 1).load(0);
    var result: [3]f32 = undefined;

    for (&result, 0..) |*value, channel| {
        const position = @as(u32, @intCast(channel)) * plane_size + pixel;
        const camera = arena.load(arguments.source.offset + position);

        value.* = std.math.clamp(camera * inverse, 0, 1);
    }

    return result;
}

inline fn composite_pixel(
    arena: *const Arena,
    arguments: launch.Composite,
    corners: Corners,
    pixel: u32,
) [3]f32 {
    assert(corners.vertical.first <= corners.vertical.second);
    assert(arena.activations_count > 0);
    assert(pixel < arguments.alpha.plane_size());

    const plane_size = arguments.alpha.plane_size();
    const alpha_raw = arena.load(arguments.alpha.offset + pixel);
    const span: f32 = arguments.alpha_high - arguments.alpha_low;
    const lifted: f32 = alpha_raw - arguments.alpha_low;
    const ramp = lifted / span;
    const alpha = std.math.clamp(ramp, 0, 1);
    const backdrop = composite_background(arena, arguments, corners, pixel);
    const inverse = 1.0 / Floats.of(arguments.exposure, 1).load(0);
    var result: [3]f32 = undefined;

    for (&result, 0..) |*value, channel| {
        const position = @as(u32, @intCast(channel)) * plane_size + pixel;
        const estimate = arena.load(arguments.foreground.offset + position);
        const camera = arena.load(arguments.source.offset + position);
        const front = (estimate + alpha * (camera - estimate)) * inverse;

        value.* = std.math.clamp(alpha * front + (1 - alpha) * backdrop[channel], 0, 1);
    }

    return result;
}

inline fn composite_background(
    arena: *const Arena,
    arguments: launch.Composite,
    corners: Corners,
    pixel: u32,
) [3]f32 {
    assert(arguments.background < @typeInfo(program.Background).@"enum".field_names.len);
    assert(corners.horizontal.first <= corners.horizontal.second);
    assert(pixel < arguments.alpha.plane_size());
    assert(arena.activations_count > 0);

    const kind: program.Background = @fromBackingInt(arguments.background);

    switch (kind) {
        .color => return arguments.color,
        .image => {
            const plane_size = arguments.alpha.plane_size();
            const image = arguments.image.offset + pixel;

            return .{
                arena.load(image),
                arena.load(image + plane_size),
                arena.load(image + 2 * plane_size),
            };
        },
        .blur => {
            const weight: f32 = @max(
                corners.interpolate(arena, arguments.blurred, 3),
                blur_weight_min,
            );

            var result: [3]f32 = undefined;

            const inverse = 1.0 / Floats.of(arguments.exposure, 1).load(0);

            for (&result, 0..) |*value, channel| {
                const sum: f32 = corners.interpolate(arena, arguments.blurred, @intCast(channel));

                value.* = std.math.clamp(sum / weight * inverse, 0, 1);
            }

            return result;
        },
        .none => unreachable,
    }
}

fn ReductionType(comptime threads: u32) type {
    comptime assert(threads == launch.block_threads);
    comptime assert(std.math.isPowerOfTwo(threads));

    return struct {
        var values: [threads]f32 addrspace(.shared) = undefined;

        fn sum(value: f32, index: u32) f32 {
            assert(index < threads);
            assert(@workGroupSize(0) == threads);
            assert(!std.math.isNan(value));

            values[index] = value;
            barrier();

            inline for (0..comptime std.math.log2_int(u32, threads)) |level| {
                const stride: u32 = threads >> (level + 1);
                const partial = values[index % stride] + values[index % stride + stride];

                barrier();

                const current = values[index];

                values[index] = if (index < stride) partial else current;
                barrier();
            }

            const result = values[0];

            barrier();

            assert(!std.math.isNan(result));

            return result;
        }

        fn maximum(value: f32, index: u32) f32 {
            assert(index < threads);
            assert(@workGroupSize(0) == threads);
            assert(!std.math.isNan(value));

            values[index] = value;
            barrier();

            inline for (0..comptime std.math.log2_int(u32, threads)) |level| {
                const stride: u32 = threads >> (level + 1);
                const partial = @max(values[index % stride], values[index % stride + stride]);

                barrier();

                const current = values[index];

                values[index] = if (index < stride) partial else current;
                barrier();
            }

            const result = values[0];

            barrier();

            assert(!std.math.isNan(result));

            return result;
        }
    };
}

const Reduction = ReductionType(launch.block_threads);

export fn channel_pool(arguments: launch.Reduce) callconv(.kernel) void {
    assert(arguments.input.channels > 0);
    assert(arguments.output != 0);

    const channel = @workGroupId(0);
    const index = @workItemId(0);
    const plane_size = arguments.input.plane_size();
    const span: program.Span = .{ .count = plane_size, .first = channel * plane_size };
    const plane = Values.of(arguments.activations, arguments.input).plane(span);
    var sum: f32 = 0;
    var pixel = index;

    while (pixel < plane_size) : (pixel += launch.block_threads) sum += plane.load(pixel);

    const total = Reduction.sum(sum, index);
    const count: f32 = @floatFromInt(plane_size);
    const pooled = Floats.of(arguments.output, arguments.input.channels);

    if (index == 0) pooled.store(channel, total / count);
}

export fn vector_linear(arguments: launch.Linear) callconv(.kernel) void {
    assert(arguments.input_count > 0);
    assert(arguments.output_count > 0);

    const output_index = @workGroupId(0);
    const index = @workItemId(0);
    const weights = Floats.of(arguments.weights, arguments.input_count * arguments.output_count);
    const input = Floats.of(arguments.input, arguments.input_count);
    const row = output_index * arguments.input_count;
    var sum: f32 = 0;
    var element = index;

    while (element < arguments.input_count) : (element += launch.block_threads) {
        sum = @mulAdd(f32, weights.load(row + element), input.load(element), sum);
    }

    const total = Reduction.sum(sum, index);
    const bias: Bias = .{ .address = arguments.bias, .channels = arguments.output_count };
    const activation: cpu.Activation = @fromBackingInt(arguments.activation);
    const result = cpu.activate(activation, total + bias.at(output_index));

    if (index == 0) Floats.of(arguments.output, arguments.output_count).store(output_index, result);
}

export fn channel_gate(arguments: launch.Gate) callconv(.kernel) void {
    assert(arguments.input_count > 0);
    assert(arguments.tensor.size() > 0);

    const channel = @workGroupId(0);
    const index = @workItemId(0);
    const tensor = arguments.tensor;
    const weights = Floats.of(arguments.weights, arguments.input_count * tensor.channels);
    const input = Floats.of(arguments.input, arguments.input_count);
    const row = channel * arguments.input_count;
    var sum: f32 = 0;
    var element = index;

    while (element < arguments.input_count) : (element += launch.block_threads) {
        sum = @mulAdd(f32, weights.load(row + element), input.load(element), sum);
    }

    const total = Reduction.sum(sum, index);
    const bias: Bias = .{ .address = arguments.bias, .channels = tensor.channels };
    const activation: cpu.Activation = @fromBackingInt(arguments.activation);
    const scale = cpu.activate(activation, total + bias.at(channel));
    const plane_size = tensor.plane_size();
    const span: program.Span = .{ .count = plane_size, .first = channel * plane_size };
    const plane = Values.of(arguments.activations, tensor).plane(span);
    var pixel = index;

    while (pixel < plane_size) : (pixel += launch.block_threads) {
        plane.store(pixel, plane.load(pixel) * scale);
    }
}

export fn activate(arguments: program.Activate) callconv(.kernel) void {
    assert(arguments.input.size() == arguments.output.size());
    assert(arguments.activation < @typeInfo(cpu.Activation).@"enum".field_names.len);

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.input);
    arena.check(arguments.output);

    const activation: cpu.Activation = @fromBackingInt(arguments.activation);
    var value = arena.load(arguments.input.offset + index);

    switch (activation) {
        inline else => |function| activate_place(function, &value),
    }

    arena.store(arguments.output, index, value);
}

export fn add(arguments: program.Product) callconv(.kernel) void {
    assert(arguments.left.size() == arguments.output.size());
    assert(arguments.right.size() == arguments.output.size());

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.left);
    arena.check(arguments.right);
    arena.check(arguments.output);

    const left = arena.load(arguments.left.offset + index);
    const right = arena.load(arguments.right.offset + index);

    arena.store(arguments.output, index, left + right);
}

export fn plane_copy(arguments: program.PlaneCopy) callconv(.kernel) void {
    assert(arguments.count > 0);
    assert(arguments.output_first + arguments.count <= arguments.output.plane_size());

    const index = thread();
    const total = arguments.output.channels * arguments.count;

    if (index >= total) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.output);

    const channel = @divFloor(index, arguments.count);
    const element = index % arguments.count;
    const target = channel * arguments.output.plane_size() + arguments.output_first + element;
    var value: f32 = 0;

    if (arguments.input_present == 1) {
        arena.check(arguments.input);

        assert(arguments.input_first + arguments.count <= arguments.input.plane_size());

        const source = channel * arguments.input.plane_size() + arguments.input_first + element;

        value = arena.load(arguments.input.offset + source);
    }

    if (arguments.addend_present == 1) {
        assert(arguments.addend + total <= arena.weights_count);

        value += arena.weights[arguments.addend + index];
    }

    arena.store(arguments.output, target, value);
}

export fn layer_norm(arguments: launch.LayerNorm) callconv(.kernel) void {
    assert(arguments.input.size() == arguments.output.size());
    assert(arguments.epsilon > 0);
    assert(@workGroupSize(0) == launch.block_threads);

    const row = @workGroupId(0);
    const index = @workItemId(0);
    const axis: program.NormAxis = @fromBackingInt(arguments.axis);
    const plane_size = arguments.input.plane_size();
    const arena = Arena.of(arguments.base);

    arena.check(arguments.input);
    arena.check(arguments.output);

    const line: Line = switch (axis) {
        .channels => .{ .count = arguments.input.channels, .first = row, .step = plane_size },
        .plane => .{ .count = plane_size, .first = row * plane_size, .step = 1 },
    };

    var sum: f32 = 0;
    var position = index;

    while (position < line.count) : (position += launch.block_threads) {
        sum += arena.load(arguments.input.offset + line.first + position * line.step);
    }

    const count: f32 = @floatFromInt(line.count);
    const total = Reduction.sum(sum, index);
    const mean: f32 = total / count;
    var squares: f32 = 0;

    position = index;

    while (position < line.count) : (position += launch.block_threads) {
        const element = arguments.input.offset + line.first + position * line.step;
        const centered = arena.load(element) - mean;

        squares = @mulAdd(f32, centered, centered, squares);
    }

    const spread = Reduction.sum(squares, index);
    const variance: f32 = spread / count;
    const scale: f32 = 1.0 / @sqrt(variance + arguments.epsilon);

    position = index;

    while (position < line.count) : (position += launch.block_threads) {
        const element = line.first + position * line.step;
        const gamma = arena.weights[arguments.gamma + position];
        const present = arguments.beta_present == 1;
        const beta = if (present) arena.weights[arguments.beta + position] else 0;
        const value = arena.load(arguments.input.offset + element);

        arena.store(arguments.output, element, @mulAdd(f32, (value - mean) * scale, gamma, beta));
    }
}

export fn crop(arguments: program.Crop) callconv(.kernel) void {
    assert(arguments.input.channels == 3);
    assert(arguments.output.channels == 3);

    const index = thread();
    const output = arguments.output;

    if (index >= output.plane_size()) return;

    const arena = Arena.of(arguments.base);
    var matrix: [6]f32 = undefined;

    for (&matrix, 0..) |*value, entry| {
        value.* = arena.load(arguments.matrix.offset + @as(u32, @intCast(entry)));
    }

    const column: f32 = @floatFromInt(index % output.width);
    const row: f32 = @floatFromInt(@divFloor(index, output.width));
    const plane_input = arguments.input.plane_size();
    var sums: [3]f32 = @splat(0);

    arena.check(arguments.input);
    arena.check(output);

    for (0..4) |sample| {
        const point = [2]f32{
            2 * column + @as(f32, @floatFromInt(sample & 1)),
            2 * row + @as(f32, @floatFromInt(sample >> 1)),
        };

        const position = motion.affine_apply(&matrix, point);

        const input_plane: motion.Plane = .{
            .height = arguments.input.height,
            .width = arguments.input.width,
        };

        const taps = motion.bilinear_of(position, input_plane);

        for (&sums, 0..) |*sum, channel_index| {
            const channel: u32 = @intCast(channel_index);

            for (taps.indices, taps.weights) |tap, weight| {
                sum.* += weight * arena.load(arguments.input.offset + channel * plane_input + tap);
            }
        }
    }

    for (sums, 0..) |sum, channel| {
        arena.store(output, @as(u32, @intCast(channel)) * output.plane_size() + index, sum * 0.25);
    }
}

export fn paste(arguments: launch.Paste) callconv(.kernel) void {
    assert(arguments.face.channels == 3);
    assert(arguments.frame_size * 2 == arguments.image.plane_size());

    const index = thread();

    if (index >= arguments.frame_size) return;

    const arena = Arena.of(arguments.base);
    const left = paste_color(&arena, &arguments, 2 * index);
    const right = paste_color(&arena, &arguments, 2 * index + 1);

    const pair: cpu.Pair = .{ .left = left, .right = right };

    Bytes.of(arguments.frame, arguments.frame_size * 4).quad_store(index, cpu.pack(&pair));
}

fn paste_color(arena: *const Arena, arguments: *const launch.Paste, pixel: u32) [3]f32 {
    assert(pixel < arguments.image.plane_size());
    assert(arguments.face.width > 0);
    assert(arena.activations_count > 0);

    const width = arguments.image.width;
    const point = [2]f32{ @floatFromInt(pixel % width), @floatFromInt(@divFloor(pixel, width)) };
    const position = motion.affine_apply(&arguments.matrix, point);
    const side = arguments.face.width;
    const taps = motion.bilinear_of(position, .{ .height = arguments.face.height, .width = side });
    const feather = motion.feather_of(position, side);
    const plane_face = arguments.face.plane_size();
    const plane_image = arguments.image.plane_size();
    var color: [3]f32 = undefined;

    for (&color, 0..) |*value, channel_index| {
        const channel: u32 = @intCast(channel_index);
        var sample: f32 = 0;

        for (taps.indices, taps.weights) |tap, weight| {
            sample += weight * arena.load(arguments.face.offset + channel * plane_face + tap);
        }

        const base = arena.load(arguments.image.offset + channel * plane_image + pixel);

        value.* = std.math.clamp(base + feather * (sample - base), 0, 1);
    }

    return color;
}

export fn unfold(arguments: program.Unfold) callconv(.kernel) void {
    assert(arguments.kernel > 0);
    assert(arguments.output.channels == arguments.input.channels * arguments.kernel);

    const index = thread();
    const output = arguments.output;

    if (index >= output.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.input);
    arena.check(output);

    const row = @divFloor(index, output.width);
    const channel = @divFloor(row, arguments.kernel);

    const place: Unfolded = .{
        .channel = channel,
        .column = index % output.width,
        .tap = row % arguments.kernel,
    };

    const source = unfold_source(&arguments, place) orelse {
        arena.store(output, index, 0);
        return;
    };

    const value = arena.load(arguments.input.offset + channel * arguments.input.width + source);

    if (arguments.snake_present == 0) return arena.store(output, index, value);

    const alpha = arena.weights[arguments.snake + channel];
    const inverse = arena.weights[arguments.snake + arguments.input.channels + channel];

    arena.store(output, index, @mulAdd(f32, inverse, sine_squared(alpha * value), value));
}

const Unfolded = struct {
    channel: u32,
    column: u32,
    tap: u32,
};

fn unfold_source(arguments: *const program.Unfold, place: Unfolded) ?u32 {
    assert(arguments.input.height == 1);
    assert(place.tap < arguments.kernel);

    const reach = @as(i64, place.column) * arguments.stride + arguments.origin;
    const position = reach + @as(i64, place.tap) * arguments.dilation;

    if (position < 0) return null;
    if (position >= arguments.input.width) return null;

    const result: u32 = @intCast(position);

    assert(result < arguments.input.width);

    return result;
}

const pi_high: f32 = 3.140625;
const pi_low: f32 = 9.67653589793e-4;

fn sine_squared(value: f32) f32 {
    assert(!std.math.isNan(value));
    assert(@abs(value) < 1 << 20);

    const turns = @round(value * (1.0 / std.math.pi));
    const reduced = @mulAdd(f32, -turns, pi_low, @mulAdd(f32, -turns, pi_high, value));

    const sine = asm ("sin.approx.f32 %[result], %[value];"
        : [result] "=f" (-> f32),
        : [value] "f" (reduced),
    );

    const result = sine * sine;

    assert(result >= 0);

    return result;
}

export fn rotary(arguments: program.Rotary) callconv(.kernel) void {
    assert(arguments.tensor.channels % 2 == 0);
    assert(arguments.tensor.width <= arguments.positions);

    const index = thread();
    const tensor = arguments.tensor;
    const pairs = @divExact(tensor.channels, 2);

    if (index >= pairs * tensor.width) return;

    const arena = Arena.of(arguments.base);

    arena.check(tensor);

    const pair = @divFloor(index, tensor.width);
    const column = index % tensor.width;
    const angle = arguments.table + pair * arguments.positions + column;
    const cosine = arena.weights[angle];
    const sine = arena.weights[angle + pairs * arguments.positions];
    const first = 2 * pair * tensor.width + column;
    const second = first + tensor.width;
    const along = arena.load(tensor.offset + first);
    const across = arena.load(tensor.offset + second);

    arena.store(tensor, first, along * cosine - across * sine);
    arena.store(tensor, second, across * cosine + along * sine);
}

const codebook_pitch: u32 = launch.codebook_columns + 1;

fn CodebookSharedType(comptime columns: u32) type {
    comptime assert(columns > 0);
    comptime assert(columns <= launch.block_threads);

    return struct {
        var entries: [launch.block_threads]u32 addrspace(.shared) = undefined;
        var means: [launch.codebook_depth * columns]f32 addrspace(.shared) = undefined;
        var scores: [launch.block_threads * (columns + 1)]f32 addrspace(.shared) = undefined;
        var values: [launch.block_threads]f32 addrspace(.shared) = undefined;
    };
}

const CodebookShared = CodebookSharedType(launch.codebook_columns);

const Candidate = struct {
    entry: u32,
    score: f32,
};

const Contest = struct {
    challenger: Candidate,
    holder: Candidate,
};

fn contest_won(contest: Contest) bool {
    assert(!std.math.isNan(contest.challenger.score));
    assert(!std.math.isNan(contest.holder.score));

    const challenger = contest.challenger;
    const holder = contest.holder;

    if (challenger.score > holder.score) return true;
    if (challenger.score < holder.score) return false;

    return challenger.entry < holder.entry;
}

const CodebookTile = struct {
    column: u32,
    depth: u32,
};

export fn codebook_scores(arguments: launch.Codebook) callconv(.kernel) void {
    assert(arguments.search.entries > 0);
    assert(@workGroupSize(0) == launch.block_threads);

    const search = arguments.search;
    const arena = Arena.of(search.base);
    const index = @workItemId(0);
    const entry = @workGroupId(0) * launch.block_threads + index;
    const column_first = @workGroupId(1) * launch.codebook_columns;
    const present = entry < search.entries;
    const bias = if (present) codebook_bias(&arena, &search, entry) else 0;
    var sums: [launch.codebook_columns]f32 = @splat(bias);
    var depth_first: u32 = 0;

    arena.check(search.input);
    arena.check(search.output);

    while (depth_first < search.input.channels) : (depth_first += launch.codebook_depth) {
        const corner: CodebookTile = .{ .column = column_first, .depth = depth_first };
        const accumulation: Accumulation = .{ .corner = corner, .entry = entry };

        codebook_means_load(&arena, &search, corner);

        if (present) codebook_accumulate(&arena, &search, accumulation, &sums);

        barrier();
    }

    const missing = -std.math.floatMax(f32);

    inline for (sums, 0..) |sum, column| {
        CodebookShared.scores[index * codebook_pitch + column] = if (present) sum else missing;
    }

    barrier();

    if (index >= launch.codebook_columns) return;
    if (column_first + index >= search.output.width) return;

    const best = codebook_block_best(index);
    const chunks = @divFloor(search.entries + launch.block_threads - 1, launch.block_threads);
    const slot = ((column_first + index) * chunks + @workGroupId(0)) * 2;
    const partials = Floats.of(arguments.partials, search.output.width * chunks * 2);
    const first = @workGroupId(0) * launch.block_threads;

    partials.store(slot, best.score);
    partials.store(slot + 1, @floatFromInt(first + best.entry));
}

fn codebook_bias(arena: *const Arena, search: *const program.Codebook, entry: u32) f32 {
    assert(arena.weights_count > 0);
    assert(search.bias_present <= 1);
    assert(entry < search.entries);

    if (search.bias_present == 0) return 0;

    assert(search.bias + search.entries <= arena.weights_count);

    const result = arena.weights[search.bias + entry];

    assert(!std.math.isNan(result));

    return result;
}

fn codebook_means_load(
    arena: *const Arena,
    search: *const program.Codebook,
    corner: CodebookTile,
) void {
    assert(search.pool > 0);
    assert(search.input.offset + search.input.size() <= arena.activations_count);
    assert(corner.depth < search.input.channels);

    const count = launch.codebook_depth * launch.codebook_columns;
    var slot = @workItemId(0);

    while (slot < count) : (slot += launch.block_threads) {
        const place: CodebookTile = .{
            .column = corner.column + slot % launch.codebook_columns,
            .depth = corner.depth + @divFloor(slot, launch.codebook_columns),
        };

        CodebookShared.means[slot] = codebook_mean(arena, search, place);
    }

    barrier();
}

fn codebook_mean(arena: *const Arena, search: *const program.Codebook, place: CodebookTile) f32 {
    assert(search.pool > 0);
    assert(search.input.width == search.output.width * search.pool);
    assert(search.input.offset + search.input.size() <= arena.activations_count);
    assert(place.column < search.output.width + launch.codebook_columns);
    assert(place.depth < search.input.channels + launch.codebook_depth);

    if (place.depth >= search.input.channels) return 0;
    if (place.column >= search.output.width) return 0;

    const plane = search.input.offset + place.depth * search.input.width;
    const first = plane + place.column * search.pool;
    var sum: f32 = 0;

    for (0..search.pool) |offset| sum += arena.load(first + @as(u32, @intCast(offset)));

    const result = sum / @as(f32, @floatFromInt(search.pool));

    assert(!std.math.isNan(result));

    return result;
}

const Accumulation = struct {
    corner: CodebookTile,
    entry: u32,
};

fn codebook_accumulate(
    arena: *const Arena,
    search: *const program.Codebook,
    accumulation: Accumulation,
    sums: *[launch.codebook_columns]f32,
) void {
    assert(accumulation.entry < search.entries);
    assert(search.scores + search.input.channels * search.entries <= arena.weights_count);

    const depth_first = accumulation.corner.depth;
    const count = @min(launch.codebook_depth, search.input.channels - depth_first);

    for (0..count) |offset_index| {
        const offset: u32 = @intCast(offset_index);
        const row = (depth_first + offset) * search.entries;
        const weight = arena.weights[search.scores + row + accumulation.entry];
        const means = offset * launch.codebook_columns;

        inline for (sums, 0..) |*sum, column| {
            sum.* = @mulAdd(f32, CodebookShared.means[means + column], weight, sum.*);
        }
    }
}

fn codebook_block_best(column: u32) Candidate {
    assert(column < launch.codebook_columns);
    assert(@workGroupSize(0) == launch.block_threads);

    var best: Candidate = .{ .entry = 0, .score = CodebookShared.scores[column] };

    for (1..launch.block_threads) |entry_index| {
        const entry: u32 = @intCast(entry_index);
        const score = CodebookShared.scores[entry * codebook_pitch + column];

        if (score > best.score) best = .{ .entry = entry, .score = score };
    }

    return best;
}

export fn codebook_gather(arguments: launch.Codebook) callconv(.kernel) void {
    assert(arguments.search.entries > 0);
    assert(@workGroupSize(0) == launch.block_threads);

    const search = arguments.search;
    const arena = Arena.of(search.base);
    const index = @workItemId(0);
    const column = @workGroupId(0);
    const chunks = @divFloor(search.entries + launch.block_threads - 1, launch.block_threads);
    const partials = Floats.of(arguments.partials, search.output.width * chunks * 2);
    var best: Candidate = .{ .entry = std.math.maxInt(u32), .score = -std.math.floatMax(f32) };
    var chunk = index;

    arena.check(search.output);

    while (chunk < chunks) : (chunk += launch.block_threads) {
        const slot = (column * chunks + chunk) * 2;

        const candidate: Candidate = .{
            .entry = @intFromFloat(partials.load(slot + 1)),
            .score = partials.load(slot),
        };

        if (contest_won(.{ .challenger = candidate, .holder = best })) best = candidate;
    }

    const winner = codebook_reduce(best, index);
    const width = search.output.channels;

    assert(winner < search.entries);
    assert(search.table + search.entries * width <= arena.weights_count);

    var channel = index;

    while (channel < width) : (channel += launch.block_threads) {
        const value = arena.weights[search.table + winner * width + channel];

        arena.store(search.output, channel * search.output.width + column, value);
    }
}

fn codebook_reduce(candidate: Candidate, index: u32) u32 {
    assert(!std.math.isNan(candidate.score));
    assert(index < launch.block_threads);
    assert(@workGroupSize(0) == launch.block_threads);

    CodebookShared.entries[index] = candidate.entry;
    CodebookShared.values[index] = candidate.score;
    barrier();

    inline for (0..comptime std.math.log2_int(u32, launch.block_threads)) |level| {
        const stride: u32 = launch.block_threads >> (level + 1);

        if (index < stride) {
            const holder: Candidate = .{
                .entry = CodebookShared.entries[index],
                .score = CodebookShared.values[index],
            };

            const challenger: Candidate = .{
                .entry = CodebookShared.entries[index + stride],
                .score = CodebookShared.values[index + stride],
            };

            if (contest_won(.{ .challenger = challenger, .holder = holder })) {
                CodebookShared.entries[index] = challenger.entry;
                CodebookShared.values[index] = challenger.score;
            }
        }

        barrier();
    }

    const result = CodebookShared.entries[0];

    barrier();

    return result;
}

export fn channel_affine(arguments: program.ChannelAffine) callconv(.kernel) void {
    assert(arguments.input.size() == arguments.output.size());
    assert(arguments.channels > 0);

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.input);
    arena.check(arguments.output);

    const channel = @divFloor(index, arguments.input.plane_size()) % arguments.channels;
    const activation: cpu.Activation = @fromBackingInt(arguments.activation);
    const scale = arena.weights[arguments.scale + channel];
    const shift = arena.weights[arguments.shift + channel];
    var value = @mulAdd(f32, arena.load(arguments.input.offset + index), scale, shift);

    switch (activation) {
        inline else => |function| activate_place(function, &value),
    }

    arena.store(arguments.output, index, value);
}

export fn upsample_nearest(arguments: program.Flow) callconv(.kernel) void {
    assert(arguments.output.height == 2 * arguments.input.height);
    assert(arguments.output.width == 2 * arguments.input.width);

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);
    const input = arguments.input;
    const plane = arguments.output.plane_size();
    const channel = @divFloor(index, plane);
    const row = @divFloor(index % plane, arguments.output.width);
    const column = index % arguments.output.width;
    const source = input.offset + channel * input.plane_size() + @divFloor(row, 2) * input.width +
        @divFloor(column, 2);

    arena.check(input);
    arena.check(arguments.output);
    arena.store(arguments.output, index, arena.load(source));
}

export fn pixel_shuffle(arguments: program.Shuffle) callconv(.kernel) void {
    assert(arguments.input.size() == arguments.output.size());
    assert(arguments.input.disjoint(arguments.output.range()));

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);
    const source = arguments.input.offset + arguments.source(index);
    const activation: cpu.Activation = @fromBackingInt(arguments.activation);
    var value = arena.load(source);

    arena.check(arguments.input);
    arena.check(arguments.output);

    switch (activation) {
        inline else => |function| activate_place(function, &value),
    }

    arena.store(arguments.output, index, value);
}

export fn instance_modulate(arguments: program.Modulate) callconv(.kernel) void {
    assert(arguments.modulation.channels == 2 * arguments.input.channels);
    assert(@workGroupSize(0) == launch.block_threads);

    const channel = @workGroupId(0);
    const index = @workItemId(0);
    const arena = Arena.of(arguments.base);
    const plane = arguments.input.plane_size();
    const first = arguments.input.offset + channel * plane;
    var sum: f32 = 0;
    var position = index;

    arena.check(arguments.input);
    arena.check(arguments.output);

    while (position < plane) : (position += launch.block_threads) {
        sum += arena.load(first + position);
    }

    const count: f32 = @floatFromInt(plane);
    const mean = Reduction.sum(sum, index) / count;
    var squares: f32 = 0;

    position = index;

    while (position < plane) : (position += launch.block_threads) {
        const centered = arena.load(first + position) - mean;

        squares = @mulAdd(f32, centered, centered, squares);
    }

    const scale = 1.0 / @sqrt(Reduction.sum(squares, index) / count + arguments.epsilon);
    const gammas = arguments.modulation.offset + channel * plane;
    const betas = arguments.modulation.offset + (arguments.input.channels + channel) * plane;
    const activation: cpu.Activation = @fromBackingInt(arguments.activation);

    position = index;

    while (position < plane) : (position += launch.block_threads) {
        const normalized = (arena.load(first + position) - mean) * scale;
        const gamma = arena.load(gammas + position);
        var value = @mulAdd(f32, normalized, gamma, arena.load(betas + position));

        switch (activation) {
            inline else => |function| activate_place(function, &value),
        }

        arena.store(arguments.output, channel * plane + position, value);
    }
}

export fn response_norm_sums(arguments: program.ResponseNorm) callconv(.kernel) void {
    assert(arguments.scratch.size() > arguments.input.channels);
    assert(@workGroupSize(0) == launch.block_threads);

    const channel = @workGroupId(0);
    const index = @workItemId(0);
    const arena = Arena.of(arguments.base);
    const plane = arguments.input.plane_size();
    const first = arguments.input.offset + channel * plane;
    var squares: f32 = 0;
    var position = index;

    arena.check(arguments.input);
    arena.check(arguments.scratch);

    while (position < plane) : (position += launch.block_threads) {
        const value = arena.load(first + position);

        squares = @mulAdd(f32, value, value, squares);
    }

    const total = Reduction.sum(squares, index);

    if (index == 0) arena.store(arguments.scratch, channel, @sqrt(total));
}

export fn response_norm_mean(arguments: program.ResponseNorm) callconv(.kernel) void {
    assert(arguments.scratch.size() > arguments.input.channels);
    assert(@workGroupSize(0) == launch.block_threads);

    const index = @workItemId(0);
    const arena = Arena.of(arguments.base);
    const channels = arguments.input.channels;
    var sum: f32 = 0;
    var position = index;

    arena.check(arguments.scratch);

    while (position < channels) : (position += launch.block_threads) {
        sum += arena.load(arguments.scratch.offset + position);
    }

    const total = Reduction.sum(sum, index);

    const mean = total / @as(f32, @floatFromInt(channels));

    if (index == 0) arena.store(arguments.scratch, channels, mean);
}

export fn response_norm_apply(arguments: program.ResponseNorm) callconv(.kernel) void {
    assert(arguments.input.size() == arguments.output.size());
    assert(arguments.scratch.size() > arguments.input.channels);

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);
    const channel = @divFloor(index, arguments.input.plane_size());
    const mean = arena.load(arguments.scratch.offset + arguments.input.channels);
    const norm: f32 = arena.load(arguments.scratch.offset + channel);
    const ratio = norm / (mean + arguments.epsilon);
    const value = arena.load(arguments.input.offset + index);
    const gamma = arena.weights[arguments.gamma + channel];
    const beta = arena.weights[arguments.beta + channel];

    arena.check(arguments.input);
    arena.check(arguments.output);
    arena.store(arguments.output, index, gamma * (value * ratio) + beta + value);
}

fn kinematics_load(arena: *const Arena, region: Region) [motion.kinematics_count]f32 {
    assert(region.size() == motion.kinematics_count);
    assert(arena.activations_count > 0);

    var result: [motion.kinematics_count]f32 = undefined;

    for (&result, 0..) |*value, index| {
        value.* = arena.load(region.offset + @as(u32, @intCast(index)));
    }

    return result;
}

const Lookup = struct {
    channel: u32,
    channels: u32,
    plane: u32,
    region: Region,
};

fn volume_load(arena: *const Arena, corners: motion.Corners, lookup: Lookup) f32 {
    assert(lookup.channel < lookup.channels);
    assert(lookup.plane > 0);
    assert(arena.activations_count > 0);
    assert(corners.weights.len == 8);

    var result: f32 = 0;

    for (corners.indices, corners.weights) |index, weight| {
        const depth = @divFloor(index, lookup.plane);
        const pixel = index % lookup.plane;
        const at = (depth * lookup.channels + lookup.channel) * lookup.plane + pixel;

        result += weight * arena.load(lookup.region.offset + at);
    }

    assert(!std.math.isNan(result));

    return result;
}

fn voxel_of(index: u32, region: Region) motion.Voxel {
    assert(region.width > 0);
    assert(region.plane_size() > 0);
    assert(index < std.math.maxInt(u32));

    const plane = region.plane_size();
    const pixel = index % plane;

    return .{
        .column = pixel % region.width,
        .depth = @divFloor(index, plane),
        .row = @divFloor(pixel, region.width),
    };
}

export fn motion_input(arguments: program.MotionInput) callconv(.kernel) void {
    assert(arguments.output.channels == arguments.depth * motion.motion_channels);
    assert(arguments.feature.channels == arguments.depth * 4);

    const plane = arguments.output.plane_size();
    const index = thread();

    if (index >= arguments.depth * plane) return;

    const arena = Arena.of(arguments.base);

    const extent: motion.Extent = .{
        .depth = arguments.depth,
        .height = arguments.output.height,
        .width = arguments.output.width,
    };

    const voxel = voxel_of(index, arguments.output);
    const grid = motion.grid_of(voxel, extent);
    const kinematics = kinematics_load(&arena, arguments.kinematics);
    const pixel = index % plane;
    const base = voxel.depth * motion.motion_channels;

    arena.check(arguments.feature);
    arena.check(arguments.output);

    for (0..motion.motion_count) |point| {
        const values = motion.motion_values(grid, &kinematics, @intCast(point));
        const corners = motion.corners_of(values.position, extent);
        const heat_at = (base + @as(u32, @intCast(point)) * 5) * plane + pixel;

        arena.store(arguments.output, heat_at, values.heat);

        for (0..4) |channel| {
            const sample = volume_load(&arena, corners, .{
                .channel = @intCast(channel),
                .channels = 4,
                .plane = plane,
                .region = arguments.feature,
            });

            const at = heat_at + (1 + @as(u32, @intCast(channel))) * plane;

            arena.store(arguments.output, at, sample);
        }
    }
}

export fn motion_field(arguments: program.MotionField) callconv(.kernel) void {
    assert(arguments.mask.channels == arguments.depth * motion.mask_channels);
    assert(arguments.field.channels == arguments.depth * 3);

    const plane = arguments.field.plane_size();
    const index = thread();

    if (index >= arguments.depth * plane) return;

    const arena = Arena.of(arguments.base);

    const extent: motion.Extent = .{
        .depth = arguments.depth,
        .height = arguments.field.height,
        .width = arguments.field.width,
    };

    const voxel = voxel_of(index, arguments.field);
    const kinematics = kinematics_load(&arena, arguments.kinematics);
    const pixel = index % plane;
    var logits: [motion.motion_count]f32 = undefined;

    arena.check(arguments.mask);
    arena.check(arguments.field);

    for (&logits, 0..) |*logit, point| {
        const channel = voxel.depth * motion.mask_channels + @as(u32, @intCast(point));
        const at = channel * plane + pixel;

        logit.* = arena.load(arguments.mask.offset + at);
    }

    const position = motion.field_of(motion.grid_of(voxel, extent), &kinematics, &logits);

    for (position, 0..) |value, axis| {
        const at = (voxel.depth * 3 + @as(u32, @intCast(axis))) * plane + pixel;

        arena.store(arguments.field, at, value);
    }
}

export fn volume_sample(arguments: program.VolumeSample) callconv(.kernel) void {
    assert(arguments.field.channels == arguments.depth * 3);
    assert(arguments.input.size() == arguments.output.size());

    const plane = arguments.field.plane_size();
    const index = thread();

    if (index >= arguments.depth * plane) return;

    const arena = Arena.of(arguments.base);

    const extent: motion.Extent = .{
        .depth = arguments.depth,
        .height = arguments.field.height,
        .width = arguments.field.width,
    };

    const voxel = voxel_of(index, arguments.field);
    const pixel = index % plane;
    const field = arguments.field.offset + voxel.depth * 3 * plane + pixel;

    const position = [3]f32{
        arena.load(field),
        arena.load(field + plane),
        arena.load(field + 2 * plane),
    };

    const corners = motion.corners_of(position, extent);
    const channels = @divExact(arguments.input.channels, arguments.depth);

    arena.check(arguments.input);
    arena.check(arguments.output);

    for (0..channels) |channel| {
        const sample = volume_load(&arena, corners, .{
            .channel = @intCast(channel),
            .channels = channels,
            .plane = plane,
            .region = arguments.input,
        });

        const at = (voxel.depth * channels + @as(u32, @intCast(channel))) * plane + pixel;

        arena.store(arguments.output, at, sample);
    }
}

export fn keypoints(arguments: program.Keypoints) callconv(.kernel) void {
    assert(arguments.state.size() == motion.state.count);
    assert(arguments.kinematics.size() == motion.kinematics_count);
    assert(@workGroupSize(0) == launch.block_threads);

    if (@workItemId(0) != 0) return;

    const arena = Arena.of(arguments.base);
    const mode: program.KeypointsMode = @fromBackingInt(arguments.mode);
    var state: [motion.state.count]f32 = undefined;
    var kinematics = kinematics_load(&arena, arguments.kinematics);
    var input: [motion.heads.count]f32 = @splat(0);

    for (&state, 0..) |*value, index| {
        value.* = arena.load(arguments.state.offset + @as(u32, @intCast(index)));
    }

    for (input[0..@min(arguments.input.size(), motion.heads.count)], 0..) |*value, index| {
        value.* = arena.load(arguments.input.offset + @as(u32, @intCast(index)));
    }

    switch (mode) {
        .source => motion.source_apply(&input, &state, &kinematics),
        .drive => {
            var stitch: [motion.kinematics_count]f32 = undefined;

            motion.drive_apply(&input, &state, &kinematics, &stitch);

            for (stitch, 0..) |value, index| arena.store(arguments.stitch, @intCast(index), value);
        },
        .stitch => motion.stitch_apply(input[0..motion.stitch_count], &state, &kinematics),
    }

    for (state, 0..) |value, index| arena.store(arguments.state, @intCast(index), value);
    for (kinematics, 0..) |value, index| arena.store(arguments.kinematics, @intCast(index), value);
}

const Line = struct {
    count: u32,
    first: u32,
    step: u32,
};

export fn patch_softmax(arguments: program.PatchSoftmax) callconv(.kernel) void {
    assert(arguments.scores.channels == 1);
    assert(@workGroupSize(0) == launch.block_threads);

    const cell = @workGroupId(0);
    const index = @workItemId(0);
    const arena = Arena.of(arguments.base);
    const patch = arguments.patch;
    const columns = @divExact(arguments.scores.width, patch);
    const count = @divExact(arguments.scores.height, patch) * columns;

    arena.check(arguments.scores);

    var largest: f32 = -std.math.floatMax(f32);
    var place: PatchMember = .{ .cell = cell, .columns = columns, .member = index };

    while (place.member < count) : (place.member += launch.block_threads) {
        largest = @max(largest, arena.load(patch_address(arguments, place)));
    }

    const peak = Reduction.maximum(largest, index);
    var sum: f32 = 0;

    place.member = index;

    while (place.member < count) : (place.member += launch.block_threads) {
        const address = patch_address(arguments, place);
        const exponent = (arena.load(address) - peak) * std.math.log2e;

        sum += exponential_base_two(exponent);
    }

    const total = Reduction.sum(sum, index);
    const inverse: f32 = 1.0 / total;

    place.member = index;

    while (place.member < count) : (place.member += launch.block_threads) {
        const address = patch_address(arguments, place);
        const exponent = (arena.load(address) - peak) * std.math.log2e;
        const probability = exponential_base_two(exponent) * inverse;

        arena.store(arguments.scores, address - arguments.scores.offset, probability);
    }
}

const PatchMember = struct {
    cell: u32,
    columns: u32,
    member: u32,
};

fn patch_address(arguments: program.PatchSoftmax, place: PatchMember) u32 {
    assert(place.columns > 0);
    assert(place.cell < arguments.patch * arguments.patch);
    assert(place.member < arguments.scores.plane_size());

    const patch = arguments.patch;
    const row = @divFloor(place.member, place.columns) * patch + @divFloor(place.cell, patch);
    const column = (place.member % place.columns) * patch + place.cell % patch;
    const result = arguments.scores.offset + row * arguments.scores.width + column;

    assert(result < arguments.scores.offset + arguments.scores.size());

    return result;
}

export fn patch_context(arguments: program.PatchContext) callconv(.kernel) void {
    assert(arguments.scores.channels == 1);
    assert(arguments.context.channels == arguments.keys.channels);

    const index = thread();

    if (index >= arguments.context.size()) return;

    const arena = Arena.of(arguments.base);
    const patch = arguments.patch;
    const cells = patch * patch;
    const channel = @divFloor(index, cells);
    const cell = index % cells;
    const keys = arguments.keys;
    const plane = keys.offset + channel * keys.plane_size();
    const columns = @divExact(keys.width, patch);
    const count = @divExact(keys.height, patch) * columns;
    var sum: f32 = 0;

    arena.check(arguments.keys);
    arena.check(arguments.context);

    for (0..count) |member_index| {
        const member: u32 = @intCast(member_index);
        const row = @divFloor(member, columns) * patch + @divFloor(cell, patch);
        const column = (member % columns) * patch + cell % patch;
        const pixel = row * keys.width + column;
        const score = arena.load(arguments.scores.offset + pixel);

        sum = @mulAdd(f32, score, arena.load(plane + pixel), sum);
    }

    arena.store(arguments.context, index, sum);
}

export fn patch_gate(arguments: program.PatchGate) callconv(.kernel) void {
    assert(arguments.values.size() == arguments.output.size());
    assert(arguments.context.channels == arguments.values.channels);

    const index = thread();

    if (index >= arguments.output.size()) return;

    const arena = Arena.of(arguments.base);
    const position = Position.of(arguments.output, index);
    const patch = arguments.patch;
    const cell = (position.row % patch) * patch + position.column % patch;
    const context = arena.load(arguments.context.offset + position.channel * patch * patch + cell);
    const value = arena.load(arguments.values.offset + index);

    arena.check(arguments.output);
    arena.store(arguments.output, index, value * context);
}

export fn softmax(arguments: program.Flow) callconv(.kernel) void {
    assert(arguments.input.size() == arguments.output.size());
    assert(arguments.input.channels > 0);

    const index = thread();
    const plane = arguments.input.plane_size();

    if (index >= plane) return;

    const arena = Arena.of(arguments.base);
    var largest: f32 = -std.math.floatMax(f32);

    arena.check(arguments.input);
    arena.check(arguments.output);

    for (0..arguments.input.channels) |channel| {
        const offset = @as(u32, @intCast(channel)) * plane + index;

        largest = @max(largest, arena.load(arguments.input.offset + offset));
    }

    var sum: f32 = 0;

    for (0..arguments.input.channels) |channel| {
        const offset = @as(u32, @intCast(channel)) * plane + index;
        const exponent = (arena.load(arguments.input.offset + offset) - largest) * std.math.log2e;

        sum += exponential_base_two(exponent);
    }

    const inverse: f32 = 1.0 / sum;

    for (0..arguments.input.channels) |channel| {
        const offset = @as(u32, @intCast(channel)) * plane + index;
        const exponent = (arena.load(arguments.input.offset + offset) - largest) * std.math.log2e;

        arena.store(arguments.output, offset, exponential_base_two(exponent) * inverse);
    }
}

export fn recolor(arguments: program.Recolor) callconv(.kernel) void {
    assert(arguments.image.channels == 3);
    assert(arguments.classes.channels > 1);

    const index = thread();
    const plane = arguments.image.plane_size();

    if (index >= plane) return;

    const arena = Arena.of(arguments.base);
    var color: [3]f32 = undefined;

    arena.check(arguments.image);
    arena.check(arguments.classes);

    for (&color, 0..) |*value, channel| {
        value.* = arena.load(arguments.image.offset + @as(u32, @intCast(channel)) * plane + index);
    }

    for (arguments.colors) |tint| {
        if (tint.present == 0) continue;

        const classes = arguments.classes.slice(.{ .count = 1, .first = tint.channel });
        const placed: Placed = .{ .depth = classes, .pixel = index, .target = arguments.image };
        const probability = std.math.clamp(depth_at(&arena, placed), 0, 1);

        const tinting: cpu.Tinting = .{
            .color = color,
            .probability = probability,
            .target = tint.color,
        };

        color = cpu.recolor_pixel(&tinting);
    }

    for (color, 0..) |value, channel| {
        arena.store(arguments.image, @as(u32, @intCast(channel)) * plane + index, value);
    }
}

export fn depth_statistics(arguments: program.DepthStatistics) callconv(.kernel) void {
    assert(arguments.alpha.size() == arguments.depth.size());
    assert(@workGroupSize(0) == launch.block_threads);

    const index = @workItemId(0);
    const arena = Arena.of(arguments.base);
    const size = arguments.alpha.size();

    arena.check(arguments.alpha);
    arena.check(arguments.depth);
    arena.check(arguments.statistics);

    var alpha: f32 = 0;
    var depth: f32 = 0;
    var weighted: f32 = 0;
    var element = index;

    while (element < size) : (element += launch.block_threads) {
        const weight = std.math.clamp(arena.load(arguments.alpha.offset + element), 0, 1);
        const value = arena.load(arguments.depth.offset + element);

        alpha += weight;
        depth += value;
        weighted = @mulAdd(f32, weight, value, weighted);
    }

    const sums: cpu.Sums = .{
        .alpha = Reduction.sum(alpha, index),
        .count = @floatFromInt(size),
        .depth = Reduction.sum(depth, index),
        .weighted = Reduction.sum(weighted, index),
    };

    const disparity = sums.disparity();

    if (index == 0) arena.store(arguments.statistics, 0, disparity.person);
    if (index == 0) arena.store(arguments.statistics, 1, disparity.background);
}

fn disparity_load(arena: *const Arena, statistics: Region) cpu.Disparity {
    assert(statistics.size() == 2);
    assert(arena.activations_count > 0);

    return .{
        .background = arena.load(statistics.offset + 1),
        .person = arena.load(statistics.offset),
    };
}

const Placed = struct {
    depth: Region,
    pixel: u32,
    target: Region,
};

fn depth_at(arena: *const Arena, placed: Placed) f32 {
    assert(arena.activations_count > 0);
    assert(placed.depth.channels == 1);
    assert(placed.pixel < placed.target.plane_size());

    const rows: cpu.Corners = .{
        .extent_input = placed.depth.height,
        .extent_resized = placed.target.height,
    };

    const columns: cpu.Corners = .{
        .extent_input = placed.depth.width,
        .extent_resized = placed.target.width,
    };

    const corners: Corners = .{
        .horizontal = cpu.sample_corners(columns, placed.pixel % placed.target.width),
        .vertical = cpu.sample_corners(rows, @divFloor(placed.pixel, placed.target.width)),
    };

    return corners.interpolate(arena, placed.depth, 0);
}

export fn depth_foreground(arguments: program.DepthForeground) callconv(.kernel) void {
    assert(arguments.alpha.channels == 1);
    assert(arguments.depth.channels == 1);

    const index = thread();

    if (index >= arguments.alpha.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.alpha);
    arena.check(arguments.depth);

    const disparity = disparity_load(&arena, arguments.statistics);
    const placed: Placed = .{ .depth = arguments.depth, .pixel = index, .target = arguments.alpha };
    const value = depth_at(&arena, placed);
    const alpha = arena.load(arguments.alpha.offset + index);

    arena.store(arguments.alpha, index, @max(alpha, disparity.foreground(value)));
}

export fn depth_blur(arguments: program.DepthBlur) callconv(.kernel) void {
    assert(arguments.far.size() == arguments.near.size());
    assert(arguments.depth.channels == 1);

    const index = thread();

    if (index >= arguments.far.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.far);
    arena.check(arguments.near);

    const disparity = disparity_load(&arena, arguments.statistics);
    const pixel = index % arguments.far.plane_size();
    const placed: Placed = .{ .depth = arguments.depth, .pixel = pixel, .target = arguments.far };
    const weight = disparity.far(depth_at(&arena, placed));
    const far = arena.load(arguments.far.offset + index);
    const near = arena.load(arguments.near.offset + index);

    arena.store(arguments.far, index, near + weight * (far - near));
}

const attention_depth_max: u32 = 256;
const attention_batch: u32 = 8;
const attention_unroll: u32 = 4;

fn AttentionSharedType(comptime depth: u32) type {
    comptime assert(depth > 0);
    comptime assert(program.attention_keys_max > 0);

    return struct {
        var partials: [launch.block_threads]f32 addrspace(.shared) = undefined;
        var query: [depth]f32 addrspace(.shared) = undefined;
        var scores: [program.attention_keys_max]f32 addrspace(.shared) = undefined;
    };
}

const AttentionShared = AttentionSharedType(attention_depth_max);

const Span = struct {
    cached: u32,
    depth: u32,
    head: u32,
    query: u32,
    visible: u32,
};

export fn attention(arguments: program.Attention) callconv(.kernel) void {
    assert(arguments.heads > 0);
    assert(arguments.queries.channels % arguments.heads == 0);
    assert(@workGroupSize(0) == launch.block_threads);

    const query = @workGroupId(0);
    const depth = @divExact(arguments.queries.channels, arguments.heads);
    const queries = arguments.queries.plane_size();
    const cached = if (arguments.cache_present == 1) arguments.cache_keys.plane_size() else 0;
    const length = cached + arguments.keys.plane_size();
    const arena = Arena.of(arguments.base);

    assert(depth <= attention_depth_max);
    assert(length <= program.attention_keys_max);

    const span: Span = .{
        .cached = cached,
        .depth = depth,
        .head = @workGroupId(1),
        .query = query,
        .visible = cpu.attention_visible(.{
            .causal = arguments.causal == 1,
            .length = length,
            .queries = queries,
            .query = query,
        }),
    };

    attention_query_load(&arena, &arguments, &span);

    const total = attention_weights(&arena, &arguments, &span);
    const inverse: f32 = 1.0 / total;

    attention_values(&arena, &arguments, &span, inverse);
}

fn attention_query_load(
    arena: *const Arena,
    arguments: *const program.Attention,
    span: *const Span,
) void {
    assert(arena.activations_count > 0);
    assert(span.depth <= attention_depth_max);

    const queries = arguments.queries.plane_size();
    var element = @workItemId(0);

    while (element < span.depth) : (element += launch.block_threads) {
        const channel = span.head * span.depth + element;
        const value = arena.load(arguments.queries.offset + channel * queries + span.query);

        AttentionShared.query[element] = value * arguments.scale;
    }

    barrier();
}

fn attention_weights(
    arena: *const Arena,
    arguments: *const program.Attention,
    span: *const Span,
) f32 {
    assert(arena.activations_count > 0);
    assert(span.visible > 0);

    const index = @workItemId(0);
    var largest: f32 = -std.math.floatMax(f32);
    var position = index;

    while (position < span.visible) : (position += launch.block_threads) {
        const score = attention_score(arena, arguments, span, position);

        AttentionShared.scores[position] = score;
        largest = @max(largest, score);
    }

    const peak = Reduction.maximum(largest, index);
    var sum: f32 = 0;

    position = index;

    while (position < span.visible) : (position += launch.block_threads) {
        const exponent = (AttentionShared.scores[position] - peak) * std.math.log2e;
        const weight = exponential_base_two(exponent);

        AttentionShared.scores[position] = weight;
        sum += weight;
    }

    const total = Reduction.sum(sum, index);

    assert(total >= 1);

    return total;
}

fn attention_score(
    arena: *const Arena,
    arguments: *const program.Attention,
    span: *const Span,
    position: u32,
) f32 {
    assert(arena.activations_count > 0);
    assert(position < span.visible);

    const in_cache = position < span.cached;
    const region = if (in_cache) arguments.cache_keys else arguments.keys;
    const column = if (in_cache) position else position - span.cached;
    const plane_size = region.plane_size();
    const first = region.offset + span.head * span.depth * plane_size + column;
    var sums: [attention_batch]f32 = @splat(0);
    var offset: u32 = 0;

    while (offset + attention_batch <= span.depth) : (offset += attention_batch) {
        var keys: [attention_batch]f32 = undefined;

        inline for (&keys, 0..) |*key, lane| {
            key.* = arena.load(first + (offset + @as(u32, lane)) * plane_size);
        }

        inline for (&sums, keys, 0..) |*sum, key, lane| {
            sum.* = @mulAdd(f32, AttentionShared.query[offset + lane], key, sum.*);
        }
    }

    while (offset < span.depth) : (offset += 1) {
        const key = arena.load(first + offset * plane_size);

        sums[0] = @mulAdd(f32, AttentionShared.query[offset], key, sums[0]);
    }

    var result: f32 = 0;

    inline for (sums) |sum| result += sum;

    assert(!std.math.isNan(result));

    return result;
}

fn attention_values(
    arena: *const Arena,
    arguments: *const program.Attention,
    span: *const Span,
    inverse: f32,
) void {
    assert(arena.activations_count > 0);
    assert(span.depth > 0);
    assert(inverse > 0);

    const index = @workItemId(0);
    const lane = index % launch.lanes;
    const warp = @divFloor(index, launch.lanes);
    const queries = arguments.queries.plane_size();
    const rounds = @divFloor(span.depth + launch.warps - 1, launch.warps);

    for (0..rounds) |round_index| {
        const round: u32 = @intCast(round_index);
        const element = round * launch.warps + warp;
        var partial: f32 = 0;

        if (element < span.depth) {
            partial = attention_partial(arena, arguments, span, .{
                .element = element,
                .lane = lane,
            });
        }

        AttentionShared.partials[index] = partial;
        barrier();

        if (index < launch.warps) {
            const target = round * launch.warps + index;

            if (target < span.depth) {
                var value: f32 = 0;

                for (0..launch.lanes) |offset| {
                    value += AttentionShared.partials[index * launch.lanes + offset];
                }

                const channel = span.head * span.depth + target;

                arena.store(arguments.output, channel * queries + span.query, value * inverse);
            }
        }

        barrier();
    }
}

const Gathering = struct {
    element: u32,
    lane: u32,
};

fn attention_partial(
    arena: *const Arena,
    arguments: *const program.Attention,
    span: *const Span,
    gathering: Gathering,
) f32 {
    assert(arena.activations_count > 0);
    assert(gathering.element < span.depth);
    assert(gathering.lane < launch.lanes);

    const channel = span.head * span.depth + gathering.element;
    const cache_plane = arguments.cache_values.plane_size();
    const values_plane = arguments.values.plane_size();
    const stride = launch.lanes * attention_unroll;
    var sums: [attention_unroll]f32 = @splat(0);
    var base = gathering.lane;

    while (base < span.visible) : (base += stride) {
        inline for (&sums, 0..) |*sum, step| {
            const position = base + @as(u32, step) * launch.lanes;

            if (position < span.visible) {
                const address = if (position < span.cached)
                    arguments.cache_values.offset + channel * cache_plane + position
                else
                    arguments.values.offset + channel * values_plane + position - span.cached;

                sum.* = @mulAdd(f32, AttentionShared.scores[position], arena.load(address), sum.*);
            }
        }
    }

    const result = (sums[0] + sums[1]) + (sums[2] + sums[3]);

    assert(!std.math.isNan(result));

    return result;
}

export fn attention_cache(arguments: program.Attention) callconv(.kernel) void {
    assert(arguments.cache_present == 1);
    assert(arguments.cache_roll == 1);
    assert(arguments.cache_keys.channels == arguments.keys.channels);

    const index = thread();
    const rows = arguments.cache_keys.channels + arguments.cache_values.channels;

    if (index >= rows) return;

    const arena = Arena.of(arguments.base);
    const keys_row = index < arguments.cache_keys.channels;
    const cache = if (keys_row) arguments.cache_keys else arguments.cache_values;
    const fresh = if (keys_row) arguments.keys else arguments.values;
    const channel = if (keys_row) index else index - arguments.cache_keys.channels;
    const size = cache.plane_size();
    const count = fresh.plane_size();
    const target = cache.offset + channel * size;
    const source = fresh.offset + channel * count;

    arena.check(cache);
    arena.check(fresh);

    for (0..size) |position_index| {
        const position: u32 = @intCast(position_index);
        const reach = position + count;

        const value = if (reach < size)
            arena.load(target + reach)
        else
            arena.load(source + reach - size);

        arena.activations[target + position] = @floatCast(value);
    }
}

export fn convolution_transposed(arguments: launch.ConvolutionTransposed) callconv(.kernel) void {
    assert(arguments.kernel.groups > 0);
    assert(arguments.input.channels % arguments.kernel.groups == 0);

    const index = thread();
    const output = arguments.output;

    if (index >= output.size()) return;

    const arena = Arena.of(arguments.base);

    arena.check(arguments.input);
    arena.check(output);
    arena.check_parameters(arguments.parameters);

    const kernel = arguments.kernel;
    const position = Position.of(output, index);
    const per_group_output = @divExact(output.channels, kernel.groups);

    const gather: TransposedGather = .{
        .group = @divFloor(position.channel, per_group_output),
        .local = position.channel % per_group_output,
        .per_group_input = @divExact(arguments.input.channels, kernel.groups),
        .per_group_output = per_group_output,
        .position = position,
    };

    const tiled = kernel.padding == 0 and kernel.height == kernel.stride and
        kernel.width == kernel.stride;

    const sum = bias_of(&arena, arguments.parameters, position.channel) + if (tiled)
        transposed_tiled(&arena, &arguments, &gather)
    else
        transposed_general(&arena, &arguments, &gather);

    arena.store(output, index, cpu.activate(activation_of(arguments.parameters), sum));
}

const TransposedGather = struct {
    group: u32,
    local: u32,
    per_group_input: u32,
    per_group_output: u32,
    position: Position,
};

fn transposed_tiled(
    arena: *const Arena,
    arguments: *const launch.ConvolutionTransposed,
    gather: *const TransposedGather,
) f32 {
    assert(arena.activations_count > 0);
    assert(arguments.kernel.padding == 0);
    assert(gather.per_group_input > 0);

    const kernel = arguments.kernel;
    const input = arguments.input;
    const taps = kernel.height * kernel.width;
    const row = @divFloor(gather.position.row, kernel.stride);
    const column = @divFloor(gather.position.column, kernel.stride);
    const tap = (gather.position.row % kernel.stride) * kernel.width +
        gather.position.column % kernel.stride;
    var sum: f32 = 0;

    if (row >= input.height) return 0;
    if (column >= input.width) return 0;

    for (0..gather.per_group_input) |offset| {
        const channel_input = gather.group * gather.per_group_input + @as(u32, @intCast(offset));
        const plane = input.offset + channel_input * input.plane_size();
        const pixel = plane + row * input.width + column;
        const filter = (channel_input * gather.per_group_output + gather.local) * taps + tap;

        const weight = arena.weights[arguments.parameters.weights + filter];

        sum = @mulAdd(f32, weight, arena.load(pixel), sum);
    }

    assert(!std.math.isNan(sum));

    return sum;
}

fn transposed_general(
    arena: *const Arena,
    arguments: *const launch.ConvolutionTransposed,
    gather: *const TransposedGather,
) f32 {
    assert(arena.activations_count > 0);
    assert(gather.per_group_input > 0);

    const kernel = arguments.kernel;
    const input = arguments.input;
    const taps = kernel.height * kernel.width;
    const vertical = cpu_kernel(kernel);

    const rows = cpu.transposed_taps(.{
        .extent = input.height,
        .kernel = kernel.height,
        .offset = gather.position.row + vertical.padding_vertical(),
        .stride = vertical.stride_vertical(),
    });

    const columns = cpu.transposed_taps(.{
        .extent = input.width,
        .kernel = kernel.width,
        .offset = gather.position.column + kernel.padding,
        .stride = kernel.stride,
    });

    var sum: f32 = 0;

    for (0..gather.per_group_input) |offset| {
        const channel_input = gather.group * gather.per_group_input + @as(u32, @intCast(offset));
        const plane = input.offset + channel_input * input.plane_size();
        const filter_index = (channel_input * gather.per_group_output + gather.local) * taps;
        const filter = arguments.parameters.weights + filter_index;

        for (0..rows.count) |row_step| {
            const step: u32 = @intCast(row_step);
            const row = rows.input - step;
            const tap_row = rows.first + step * vertical.stride_vertical();

            for (0..columns.count) |column_step| {
                const shift: u32 = @intCast(column_step);
                const tap = tap_row * kernel.width + columns.first + shift * kernel.stride;
                const value = arena.load(plane + row * input.width + columns.input - shift);

                sum = @mulAdd(f32, arena.weights[filter + tap], value, sum);
            }
        }
    }

    assert(!std.math.isNan(sum));

    return sum;
}

fn cpu_kernel(kernel: program.Kernel) cpu.Kernel {
    assert(kernel.height > 0);
    assert(kernel.stride > 0);

    return .{
        .groups = kernel.groups,
        .height = kernel.height,
        .padding = kernel.padding,
        .stride = kernel.stride,
        .width = kernel.width,
    };
}

const Corner = struct {
    channel: u32,
    column: u32,
    row: u32,
};

const Thread = struct {
    index: u32,
    lane: u32,
    warp_channel: u32,
    warp_other: u32,

    fn of(warps_channel: u32) Thread {
        assert(@workGroupSize(0) == launch.block_threads);
        assert(launch.warps % warps_channel == 0);

        const index = @workItemId(0);
        const warp = @divFloor(index, launch.lanes);

        return .{
            .index = index,
            .lane = index % launch.lanes,
            .warp_channel = warp % warps_channel,
            .warp_other = @divFloor(warp, warps_channel),
        };
    }
};

const Lane = struct {
    group: u32,
    pair: u32,

    fn of(thread_of: Thread) Lane {
        assert(thread_of.lane < launch.lanes);
        assert(launch.lanes == 32);

        return .{ .group = @divFloor(thread_of.lane, 4), .pair = thread_of.lane % 4 };
    }
};

const Source = struct {
    first: u32,
    region: Region,
    upsampled: u32,
};

inline fn source_of(inputs: launch.Inputs, segment: u32) Source {
    assert(inputs.count > 0);
    assert(segment < inputs.count);

    var source: Source = .{
        .first = inputs.firsts[0],
        .region = inputs.regions[0],
        .upsampled = inputs.upsampled[0],
    };

    inline for (1..launch.inputs_max) |index| {
        if (segment == index) {
            source = .{
                .first = inputs.firsts[index],
                .region = inputs.regions[index],
                .upsampled = inputs.upsampled[index],
            };
        }
    }

    return source;
}

const Step = struct {
    chunk: u32,
    first: u32,
    region: Region,
    upsampled: u32,
    weights: u32,
};

const Cursor = struct {
    channel: u32,
    segment: u32,

    const start: Cursor = .{ .channel = 0, .segment = 0 };

    inline fn step(cursor: Cursor, inputs: launch.Inputs, stage: u32) Step {
        assert(cursor.segment < inputs.count);
        assert(stage > 0);

        const source = source_of(inputs, cursor.segment);

        assert(cursor.channel < source.region.channels);

        return .{
            .chunk = @min(stage, source.region.channels - cursor.channel),
            .first = cursor.channel,
            .region = source.region,
            .upsampled = source.upsampled,
            .weights = source.first + cursor.channel,
        };
    }

    inline fn next(cursor: Cursor, inputs: launch.Inputs, stage: u32) Cursor {
        assert(cursor.segment < inputs.count);
        assert(stage > 0);

        const channels = source_of(inputs, cursor.segment).region.channels;

        if (cursor.channel + stage < channels) {
            return .{ .channel = cursor.channel + stage, .segment = cursor.segment };
        }

        return .{ .channel = 0, .segment = cursor.segment + 1 };
    }

    inline fn at(inputs: launch.Inputs, stage: u32, split: Split) Cursor {
        assert(inputs.count > 0);
        assert(split.first < steps_of(inputs, stage));

        var remaining = split.first;
        var segment: u32 = 0;

        inline for (0..launch.inputs_max) |index| {
            if (index >= inputs.count) break;

            const steps = @divFloor(inputs.regions[index].channels + stage - 1, stage);

            if (remaining < steps) break;

            remaining -= steps;
            segment += 1;
        }

        assert(segment < inputs.count);

        return .{ .channel = remaining * stage, .segment = segment };
    }
};

const Split = struct {
    end: u32,
    first: u32,

    inline fn of(arguments: launch.Pointwise, stage: u32) Split {
        assert(arguments.splits > 0);
        assert(arguments.splits <= launch.splits_max);
        assert(stage > 0);

        const steps = steps_of(arguments.inputs, stage);
        const index = @workGroupId(2);

        const result: Split = .{
            .end = @divFloor((index + 1) * steps, arguments.splits),
            .first = @divFloor(index * steps, arguments.splits),
        };

        assert(index < arguments.splits);
        assert(result.first < result.end);
        assert(result.end <= steps);

        return result;
    }
};

inline fn steps_of(inputs: launch.Inputs, stage: u32) u32 {
    assert(inputs.count > 0);
    assert(stage > 0);

    var total: u32 = 0;

    inline for (0..launch.inputs_max) |index| {
        if (index < inputs.count) {
            total += @divFloor(inputs.regions[index].channels + stage - 1, stage);
        }
    }

    assert(total > 0);

    return total;
}

const Upsample = struct {
    plane: u32,
    point: Point,
    region: Region,
};

inline fn upsampled_value(values: Values, upsample: Upsample) f32 {
    assert(upsample.plane + upsample.region.plane_size() <= values.count);
    assert(upsample.point.row < 2 * upsample.region.height);
    assert(upsample.point.column < 2 * upsample.region.width);

    const region = upsample.region;

    const vertical_axis: cpu.Axis = .{
        .extent_input = region.height,
        .extent_resized = 2 * region.height,
        .scale = 2,
    };

    const horizontal_axis: cpu.Axis = .{
        .extent_input = region.width,
        .extent_resized = 2 * region.width,
        .scale = 2,
    };

    const vertical = cpu.sample(vertical_axis, upsample.point.row);
    const horizontal = cpu.sample(horizontal_axis, upsample.point.column);
    const upper = upsample.plane +% vertical.first *% region.width;
    const lower = upsample.plane +% vertical.second *% region.width;
    const upper_left: f32 = @floatCast(values.pointer[upper +% horizontal.first]);
    const upper_right: f32 = @floatCast(values.pointer[upper +% horizontal.second]);
    const lower_left: f32 = @floatCast(values.pointer[lower +% horizontal.first]);
    const lower_right: f32 = @floatCast(values.pointer[lower +% horizontal.second]);
    const top = upper_left * horizontal.weight_first + upper_right * horizontal.weight_second;
    const bottom = lower_left * horizontal.weight_first + lower_right * horizontal.weight_second;
    const result = top * vertical.weight_first + bottom * vertical.weight_second;

    assert(!std.math.isNan(result));

    return result;
}

inline fn activate_place(comptime function: cpu.Activation, value: *f32) void {
    const input = value.*;
    const gate = std.math.clamp(cpu.hard_sigmoid_alpha * input + cpu.hard_sigmoid_beta, 0, 1);

    value.* = switch (function) {
        .gelu => 0.5 * input * (1 + erf_of(input * std.math.sqrt1_2)),
        .gelu_tanh => gelu_tanh: {
            const inner = @mulAdd(f32, input * input * input, cpu.gelu_tanh_cubic, input);
            const exponent = -2 * cpu.gelu_tanh_scale * std.math.log2e * inner;
            const power = exponential_base_two(@min(exponent, exponent_max));
            const denominator: f32 = 1 + power;

            break :gelu_tanh input / denominator;
        },
        .hard_sigmoid => gate,
        .hard_swish => input * gate,
        .identity => input,
        .leaky_relu => if (input < 0) input * cpu.leaky_slope else input,
        .leaky_relu_fifth => if (input < 0) input * cpu.leaky_slope_fifth else input,
        .mish => mish: {
            const bounded = @min(input, cpu.softplus_threshold);
            const power = exponential_base_two(bounded * std.math.log2e);
            const growth = power * (power + 2.0);
            const result = input * growth / (growth + 2.0);

            break :mish if (input > cpu.softplus_threshold) input else result;
        },
        .relu => @max(input, 0),
        .relu6 => std.math.clamp(input, 0, 6),
        .relu20 => std.math.clamp(input, 0, 20),
        .sigmoid => sigmoid: {
            const power = exponential_base_two(@min(-input * std.math.log2e, exponent_max));
            const denominator: f32 = 1 + power;

            break :sigmoid @as(f32, 1) / denominator;
        },
        .silu => silu: {
            const power = exponential_base_two(@min(-input * std.math.log2e, exponent_max));
            const denominator: f32 = 1 + power;

            break :silu input / denominator;
        },
        .tanh => tanh: {
            const exponent = @min(-2 * input * std.math.log2e, exponent_max);
            const power = exponential_base_two(exponent);
            const numerator: f32 = 1 - power;
            const denominator: f32 = 1 + power;

            break :tanh numerator / denominator;
        },
    };
}

inline fn activate_tile(
    activation: cpu.Activation,
    comptime count: u32,
    values: *[count]f32,
) void {
    assert(@backingInt(activation) < @typeInfo(cpu.Activation).@"enum".field_names.len);
    assert(count > 0);

    switch (activation) {
        inline else => |function| {
            inline for (values) |*value| activate_place(function, value);
        },
    }
}

const Fill = struct {
    corner: Corner,
    step: Step,
    thread_of: Thread,
};

fn DenseType(comptime tile: launch.DenseTile) type {
    comptime assert(tile.channels % 4 == 0);
    comptime assert(launch.warps % tile.warps_channel == 0);

    return struct {
        const block_channels = tile.block_channels();
        const block_rows = tile.block_rows();
        const halo_columns = launch.tile_columns + 2;
        const halo_plane = (block_rows + 2) * halo_columns;
        const stage = launch.dense_stage;
        const filter_plane = 9 * block_channels;
        const halo_count = per_thread(stage * halo_plane);
        const filter_count = per_thread(stage * filter_plane);
        const Sums = [tile.rows][tile.channels]f32;
        const Weights = @Vector(tile.channels, f32);

        const Staged = struct {
            chunk: u32,
            filters: [filter_count]f32,
            halo: [halo_count]f32,
        };

        var halo: [halo_count * launch.block_threads]f32 addrspace(.shared) = undefined;
        var filters: [filter_count * launch.block_threads]f32 align(16) addrspace(.shared) =
            undefined;

        fn kernel(arguments: launch.Dense) callconv(.kernel) void {
            @setEvalBranchQuota(100_000);

            assert(arguments.inputs.count > 0);
            assert(arguments.inputs.channels > 0);
            assert(arguments.channels_padded % block_channels == 0);

            const thread_of = Thread.of(tile.warps_channel);

            const corner: Corner = .{
                .channel = @workGroupId(2) * block_channels,
                .column = @workGroupId(0) * launch.tile_columns,
                .row = @workGroupId(1) * block_rows,
            };

            var sums = sums_initial(arguments, corner, thread_of);

            stages_run(arguments, corner, thread_of, &sums);
            store(arguments, corner, thread_of, &sums);
        }

        inline fn stages_run(
            arguments: launch.Dense,
            corner: Corner,
            thread_of: Thread,
            sums: *Sums,
        ) void {
            assert(arguments.inputs.count > 0);
            assert(corner.channel < arguments.channels_padded);
            assert(thread_of.index < launch.block_threads);
            assert(sums.len == tile.rows);

            const inputs = arguments.inputs;
            const steps = steps_of(inputs, stage);
            var cursor: Cursor = .start;
            var staged = load(arguments, corner, thread_of, cursor.step(inputs, stage));

            for (0..steps) |index| {
                if (index > 0) {
                    if (!tile.prefetch) {
                        staged = load(arguments, corner, thread_of, cursor.step(inputs, stage));
                    }
                }

                barrier();
                commit(&staged, thread_of);
                barrier();

                cursor = cursor.next(inputs, stage);

                const chunk = staged.chunk;

                if (index + 1 < steps) {
                    if (tile.prefetch) {
                        staged = load(arguments, corner, thread_of, cursor.step(inputs, stage));
                    }
                }

                accumulate(chunk, thread_of, sums);
            }
        }

        inline fn sums_initial(arguments: launch.Dense, corner: Corner, thread_of: Thread) Sums {
            assert(corner.channel < arguments.channels_padded);
            assert(thread_of.warp_channel < tile.warps_channel);

            const channel_first = corner.channel + thread_of.warp_channel * tile.channels;

            const bias: Bias = .{
                .address = arguments.bias,
                .channels = arguments.output.channels,
            };

            var sums: Sums = undefined;

            inline for (0..tile.channels) |step| {
                const value = bias.at(channel_first + @as(u32, step));

                inline for (0..tile.rows) |row| sums[row][step] = value;
            }

            return sums;
        }

        inline fn load(
            arguments: launch.Dense,
            corner: Corner,
            thread_of: Thread,
            step: Step,
        ) Staged {
            assert(step.chunk > 0);
            assert(step.chunk <= stage);
            assert(corner.channel < arguments.channels_padded);
            assert(thread_of.index < launch.block_threads);

            const fill: Fill = .{ .corner = corner, .step = step, .thread_of = thread_of };

            return .{
                .chunk = step.chunk,
                .filters = filters_load(arguments, &fill),
                .halo = halo_load(arguments, &fill),
            };
        }

        inline fn halo_load(arguments: launch.Dense, fill: *const Fill) [halo_count]f32 {
            assert(fill.step.chunk <= stage);
            assert(arguments.output.size() > 0);
            assert(fill.thread_of.index < launch.block_threads);

            const step = fill.step;
            const values = Values.of(arguments.activations, step.region);
            const plane_size = step.region.plane_size();
            const width = arguments.output.width;
            const height = arguments.output.height;
            var result: [halo_count]f32 = undefined;

            assert((step.first + step.chunk) * plane_size <= values.count);

            inline for (&result, 0..) |*value, index| {
                const element = fill.thread_of.index +% @as(u32, index * launch.block_threads);
                const channel = @divFloor(element, halo_plane);
                const rest = element % halo_plane;
                const row = fill.corner.row +% @divFloor(rest, halo_columns);
                const column = fill.corner.column +% rest % halo_columns;

                value.* = halo: {
                    if (element >= stage * halo_plane) break :halo 0;
                    if (channel >= step.chunk) break :halo 0;
                    if (row == 0) break :halo 0;
                    if (column == 0) break :halo 0;
                    if (row > height) break :halo 0;
                    if (column > width) break :halo 0;

                    const point: Point = .{ .column = column -% 1, .row = row -% 1 };
                    const plane = (step.first +% channel) *% plane_size;

                    if (step.upsampled == 1) {
                        const upsample: Upsample = .{
                            .plane = plane,
                            .point = point,
                            .region = step.region,
                        };

                        break :halo upsampled_value(values, upsample);
                    }

                    const at = plane +% point.row *% width +% point.column;

                    break :halo @floatCast(values.pointer[at]);
                };
            }

            return result;
        }

        inline fn filters_load(arguments: launch.Dense, fill: *const Fill) [filter_count]f32 {
            assert(fill.step.chunk <= stage);
            assert(arguments.weights != 0);

            const step = fill.step;
            const padded = arguments.channels_padded;
            const count = arguments.inputs.channels * 9 * padded;
            const weights = Floats.of(arguments.weights, count);
            var result: [filter_count]f32 = undefined;

            assert((step.weights + step.chunk) * 9 * padded <= count);

            inline for (&result, 0..) |*value, index| {
                const element = fill.thread_of.index +% @as(u32, index * launch.block_threads);
                const channel = @divFloor(element, filter_plane);
                const rest = element % filter_plane;
                const tap = @divFloor(rest, block_channels);

                value.* = filter: {
                    if (element >= stage * filter_plane) break :filter 0;
                    if (channel >= step.chunk) break :filter 0;

                    const first = ((step.weights +% channel) *% 9 +% tap) *% padded;
                    const at = first +% fill.corner.channel +% rest % block_channels;

                    break :filter weights.pointer[at];
                };
            }

            return result;
        }

        inline fn commit(staged: *const Staged, thread_of: Thread) void {
            assert(staged.chunk <= stage);
            assert(thread_of.index < launch.block_threads);

            const halo_view: SharedFloats = .{ .pointer = &halo };
            const filters_view: SharedFloats = .{ .pointer = &filters };

            inline for (0..halo_count) |index| {
                const element = thread_of.index +% @as(u32, index * launch.block_threads);

                halo_view.pointer[element] = staged.halo[index];
            }

            inline for (0..filter_count) |index| {
                const element = thread_of.index +% @as(u32, index * launch.block_threads);

                filters_view.pointer[element] = staged.filters[index];
            }
        }

        inline fn accumulate(chunk: u32, thread_of: Thread, sums: *Sums) void {
            @setEvalBranchQuota(100_000);

            assert(chunk <= stage);
            assert(thread_of.warp_other * tile.rows < block_rows);
            assert(sums.len == tile.rows);

            const halo_view: SharedFloats = .{ .pointer = &halo };
            const filters_view: SharedFloats = .{ .pointer = &filters };
            const lane_base = thread_of.warp_other * tile.rows * halo_columns + thread_of.lane;
            const weight_base = thread_of.warp_channel * tile.channels;

            assert(lane_base + (stage - 1) * halo_plane + (tile.rows + 1) * halo_columns + 2 <
                halo_count * launch.block_threads);
            assert(weight_base + (stage - 1) * filter_plane + 8 * block_channels + tile.channels <=
                filter_count * launch.block_threads);

            for (0..chunk) |channel_index| {
                const channel: u32 = @intCast(channel_index);
                const base = lane_base +% channel *% halo_plane;
                var inputs: [tile.rows + 2][3]f32 = undefined;

                inline for (0..tile.rows + 2) |row| {
                    inline for (0..3) |column| {
                        const offset: u32 = row * halo_columns + column;

                        inputs[row][column] = halo_view.pointer[base +% offset];
                    }
                }

                const filter_base = weight_base +% channel *% filter_plane;

                inline for (0..9) |tap| {
                    const at = filter_base +% @as(u32, tap * block_channels);
                    const pointer: *addrspace(.shared) const Weights =
                        @ptrCast(@alignCast(filters_view.pointer + at));
                    const weights: [tile.channels]f32 = pointer.*;

                    inline for (0..tile.rows) |row| {
                        const value = inputs[row + @divFloor(tap, 3)][tap % 3];

                        inline for (0..tile.channels) |step| {
                            sums[row][step] = @mulAdd(f32, weights[step], value, sums[row][step]);
                        }
                    }
                }
            }
        }

        inline fn store(
            arguments: launch.Dense,
            corner: Corner,
            thread_of: Thread,
            sums: *const Sums,
        ) void {
            assert(arguments.output.channels > 0);
            assert(thread_of.lane < launch.lanes);
            assert(corner.channel < arguments.channels_padded);

            const activation: cpu.Activation = @fromBackingInt(arguments.activation);
            const output = arguments.output;
            const target = Values.of(arguments.activations, output);
            const row_first = corner.row + thread_of.warp_other * tile.rows;
            const channel_first = corner.channel + thread_of.warp_channel * tile.channels;
            const column = corner.column + thread_of.lane;
            const plane_size = output.plane_size();
            var activated = sums.*;

            activate_tile(activation, tile.rows * tile.channels, @ptrCast(&activated));

            inline for (0..tile.rows) |row_step| {
                inline for (0..tile.channels) |step| {
                    stored: {
                        const row = row_first +% @as(u32, row_step);
                        const channel = channel_first +% @as(u32, step);

                        if (row >= output.height) break :stored;
                        if (column >= output.width) break :stored;
                        if (channel >= output.channels) break :stored;

                        const at = channel *% plane_size +% row *% output.width +% column;

                        target.pointer[at] = @floatCast(activated[row_step][step]);
                    }
                }
            }
        }
    };
}

fn PointwiseType(comptime tile: launch.PointwiseTile) type {
    comptime assert(tile.channels % 4 == 0);
    comptime assert(launch.warps % tile.warps_channel == 0);

    return struct {
        const block_channels = tile.block_channels();
        const block_pixels = tile.block_pixels();
        const stage = tile.stage;
        const input_count = per_thread(stage * block_pixels);
        const filter_count = per_thread(stage * block_channels);
        const Sums = [tile.pixels][tile.channels]f32;
        const Weights = @Vector(tile.channels, f32);

        const Staged = struct {
            chunk: u32,
            filters: [filter_count]f32,
            inputs: [input_count]f32,
        };

        var inputs_tile: [input_count * launch.block_threads]f32 addrspace(.shared) = undefined;
        var filters: [filter_count * launch.block_threads]f32 align(16) addrspace(.shared) =
            undefined;

        fn kernel(arguments: launch.Pointwise) callconv(.kernel) void {
            @setEvalBranchQuota(100_000);

            assert(arguments.inputs.count > 0);
            assert(arguments.inputs.channels > 0);
            assert(arguments.channels_padded % block_channels == 0);

            const thread_of = Thread.of(tile.warps_channel);

            const corner: Corner = .{
                .channel = @workGroupId(1) * block_channels,
                .column = @workGroupId(0) * block_pixels,
                .row = 0,
            };

            var sums = sums_initial(arguments, corner, thread_of);

            stages_run(arguments, corner, thread_of, &sums);

            if (arguments.splits == 1) {
                store(arguments, corner, thread_of, &sums);
            } else {
                partials_store(arguments, corner, thread_of, &sums);
            }
        }

        inline fn stages_run(
            arguments: launch.Pointwise,
            corner: Corner,
            thread_of: Thread,
            sums: *Sums,
        ) void {
            assert(arguments.inputs.count > 0);
            assert(corner.channel < arguments.channels_padded);
            assert(thread_of.index < launch.block_threads);
            assert(sums.len == tile.pixels);

            const inputs = arguments.inputs;
            const split = Split.of(arguments, stage);
            var cursor: Cursor = .at(inputs, stage, split);
            var staged = load(arguments, corner, thread_of, cursor.step(inputs, stage));

            for (split.first..split.end) |index| {
                if (index > split.first) {
                    if (!tile.prefetch) {
                        staged = load(arguments, corner, thread_of, cursor.step(inputs, stage));
                    }
                }

                barrier();
                commit(&staged, thread_of);
                barrier();

                cursor = cursor.next(inputs, stage);

                const chunk = staged.chunk;

                if (index + 1 < split.end) {
                    if (tile.prefetch) {
                        staged = load(arguments, corner, thread_of, cursor.step(inputs, stage));
                    }
                }

                accumulate(chunk, thread_of, sums);
            }
        }

        inline fn sums_initial(
            arguments: launch.Pointwise,
            corner: Corner,
            thread_of: Thread,
        ) Sums {
            assert(corner.channel < arguments.channels_padded);
            assert(thread_of.warp_channel < tile.warps_channel);

            const channel_first = corner.channel + thread_of.warp_channel * tile.channels;

            const bias: Bias = .{
                .address = if (arguments.splits == 1) arguments.bias else 0,
                .channels = arguments.output.channels,
            };

            var sums: Sums = undefined;

            inline for (0..tile.channels) |step| {
                const value = bias.at(channel_first + @as(u32, step));

                inline for (0..tile.pixels) |pixel| sums[pixel][step] = value;
            }

            return sums;
        }

        inline fn partials_store(
            arguments: launch.Pointwise,
            corner: Corner,
            thread_of: Thread,
            sums: *const Sums,
        ) void {
            assert(arguments.splits > 1);
            assert(arguments.partials != 0);
            assert(corner.channel < arguments.channels_padded);
            assert(thread_of.index < launch.block_threads);

            const output = arguments.output;
            const plane_size = output.plane_size();
            const size = output.size();
            const partials = Floats.of(arguments.partials, arguments.splits * size);
            const first = @workGroupId(2) * size;
            const pixel_first = corner.column + thread_of.warp_other * launch.lanes * tile.pixels +
                thread_of.lane;
            const channel_first = corner.channel + thread_of.warp_channel * tile.channels;

            inline for (0..tile.pixels) |pixel_step| {
                inline for (0..tile.channels) |step| {
                    stored: {
                        const pixel = pixel_first +% @as(u32, pixel_step * launch.lanes);
                        const channel = channel_first +% @as(u32, step);

                        if (pixel >= plane_size) break :stored;
                        if (channel >= output.channels) break :stored;

                        const at = first + channel * plane_size + pixel;

                        partials.store(at, sums[pixel_step][step]);
                    }
                }
            }
        }

        inline fn load(
            arguments: launch.Pointwise,
            corner: Corner,
            thread_of: Thread,
            step: Step,
        ) Staged {
            assert(step.chunk > 0);
            assert(step.chunk <= stage);
            assert(corner.channel < arguments.channels_padded);
            assert(thread_of.index < launch.block_threads);

            const fill: Fill = .{ .corner = corner, .step = step, .thread_of = thread_of };

            return .{
                .chunk = step.chunk,
                .filters = filters_load(arguments, &fill),
                .inputs = inputs_load(arguments, &fill),
            };
        }

        inline fn inputs_load(arguments: launch.Pointwise, fill: *const Fill) [input_count]f32 {
            assert(fill.step.chunk <= stage);
            assert(arguments.output.size() > 0);
            assert(fill.thread_of.index < launch.block_threads);

            const step = fill.step;
            const values = Values.of(arguments.activations, step.region);
            const plane_size = step.region.plane_size();
            var result: [input_count]f32 = undefined;

            assert((step.first + step.chunk) * plane_size <= values.count);

            inline for (&result, 0..) |*value, index| {
                const element = fill.thread_of.index +% @as(u32, index * launch.block_threads);
                const channel = @divFloor(element, block_pixels);
                const pixel = fill.corner.column +% element % block_pixels;

                value.* = input: {
                    if (element >= stage * block_pixels) break :input 0;
                    if (channel >= step.chunk) break :input 0;
                    if (pixel >= plane_size) break :input 0;

                    const at = (step.first +% channel) *% plane_size +% pixel;

                    break :input @floatCast(values.pointer[at]);
                };
            }

            return result;
        }

        inline fn filters_load(arguments: launch.Pointwise, fill: *const Fill) [filter_count]f32 {
            assert(fill.step.chunk <= stage);
            assert(arguments.weights != 0);

            const step = fill.step;
            const padded = arguments.channels_padded;
            const count = arguments.inputs.channels * padded;
            const weights = Floats.of(arguments.weights, count);
            var result: [filter_count]f32 = undefined;

            assert((step.weights + step.chunk) * padded <= count);

            inline for (&result, 0..) |*value, index| {
                const element = fill.thread_of.index +% @as(u32, index * launch.block_threads);
                const channel = @divFloor(element, block_channels);

                value.* = filter: {
                    if (element >= stage * block_channels) break :filter 0;
                    if (channel >= step.chunk) break :filter 0;

                    const first = (step.weights +% channel) *% padded +% fill.corner.channel;

                    break :filter weights.pointer[first +% element % block_channels];
                };
            }

            return result;
        }

        inline fn commit(staged: *const Staged, thread_of: Thread) void {
            assert(staged.chunk <= stage);
            assert(thread_of.index < launch.block_threads);

            const inputs_view: SharedFloats = .{ .pointer = &inputs_tile };
            const filters_view: SharedFloats = .{ .pointer = &filters };

            inline for (0..input_count) |index| {
                const element = thread_of.index +% @as(u32, index * launch.block_threads);

                inputs_view.pointer[element] = staged.inputs[index];
            }

            inline for (0..filter_count) |index| {
                const element = thread_of.index +% @as(u32, index * launch.block_threads);

                filters_view.pointer[element] = staged.filters[index];
            }
        }

        inline fn accumulate(chunk: u32, thread_of: Thread, sums: *Sums) void {
            @setEvalBranchQuota(100_000);

            assert(chunk <= stage);
            assert(thread_of.warp_channel < tile.warps_channel);
            assert(sums.len == tile.pixels);

            const inputs_view: SharedFloats = .{ .pointer = &inputs_tile };
            const filters_view: SharedFloats = .{ .pointer = &filters };
            const pixel_first = thread_of.warp_other * launch.lanes * tile.pixels + thread_of.lane;
            const filter_first = thread_of.warp_channel * tile.channels;

            assert(pixel_first + (stage - 1) * block_pixels + (tile.pixels - 1) * launch.lanes <
                input_count * launch.block_threads);
            assert(filter_first + (stage - 1) * block_channels + tile.channels <=
                filter_count * launch.block_threads);

            for (0..chunk) |channel_index| {
                const channel: u32 = @intCast(channel_index);
                const at = filter_first +% channel *% block_channels;
                const pointer: *addrspace(.shared) const Weights =
                    @ptrCast(@alignCast(filters_view.pointer + at));
                const weights: [tile.channels]f32 = pointer.*;
                const row = pixel_first +% channel *% block_pixels;

                inline for (0..tile.pixels) |pixel| {
                    const value = inputs_view.pointer[row +% @as(u32, pixel * launch.lanes)];

                    inline for (0..tile.channels) |step| {
                        sums[pixel][step] = @mulAdd(f32, weights[step], value, sums[pixel][step]);
                    }
                }
            }
        }

        inline fn store(
            arguments: launch.Pointwise,
            corner: Corner,
            thread_of: Thread,
            sums: *const Sums,
        ) void {
            assert(arguments.output.channels > 0);
            assert(thread_of.lane < launch.lanes);
            assert(corner.channel < arguments.channels_padded);

            const activation: cpu.Activation = @fromBackingInt(arguments.activation);
            const output = arguments.output;
            const plane_size = output.plane_size();
            const target = Values.of(arguments.activations, output);
            const residual = Residual.of(arguments);
            const pixel_first = corner.column + thread_of.warp_other * launch.lanes * tile.pixels +
                thread_of.lane;
            const channel_first = corner.channel + thread_of.warp_channel * tile.channels;
            var activated = sums.*;

            activate_tile(activation, tile.pixels * tile.channels, @ptrCast(&activated));

            inline for (0..tile.pixels) |pixel_step| {
                inline for (0..tile.channels) |step| {
                    stored: {
                        const pixel = pixel_first +% @as(u32, pixel_step * launch.lanes);
                        const channel = channel_first +% @as(u32, step);

                        if (pixel >= plane_size) break :stored;
                        if (channel >= output.channels) break :stored;

                        const at = channel *% plane_size +% pixel;
                        var result = activated[pixel_step][step];

                        if (residual.present) result += @floatCast(residual.values.pointer[at]);

                        target.pointer[at] = @floatCast(result);
                    }
                }
            }
        }
    };
}

const Residual = struct {
    present: bool,
    values: Values,

    fn of(arguments: launch.Pointwise) Residual {
        assert(arguments.residual_present <= 1);
        assert(arguments.activations != 0);

        const present = arguments.residual_present == 1;

        assert(!present or arguments.residual.size() == arguments.output.size());

        const region = if (present) arguments.residual else arguments.output;

        return .{ .present = present, .values = Values.of(arguments.activations, region) };
    }
};

export fn pointwise_reduce(arguments: launch.Pointwise) callconv(.kernel) void {
    assert(arguments.splits > 1);
    assert(arguments.splits <= launch.splits_max);
    assert(arguments.partials != 0);

    const output = arguments.output;
    const size = output.size();
    const index = thread();

    if (index >= size) return;

    const partials = Floats.of(arguments.partials, arguments.splits * size);
    const target = Values.of(arguments.activations, output);
    const residual = Residual.of(arguments);
    const activation: cpu.Activation = @fromBackingInt(arguments.activation);
    const bias: Bias = .{ .address = arguments.bias, .channels = output.channels };
    var sum = bias.at(@divFloor(index, output.plane_size()));

    for (0..arguments.splits) |split| {
        sum += partials.load(@as(u32, @intCast(split)) * size + index);
    }

    switch (activation) {
        inline else => |function| activate_place(function, &sum),
    }

    if (residual.present) sum += residual.values.load(index);

    target.store(index, sum);
}

inline fn mma(sums: *[4]f32, a_fragment: Fragment, b_fragment: [2]u32) void {
    assert(sums.len == 4);
    assert(a_fragment.len == 4);
    assert(b_fragment.len == 2);

    var first = sums[0];
    var second = sums[1];
    var third = sums[2];
    var fourth = sums[3];

    asm volatile ("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 " ++
            "{%[first], %[second], %[third], %[fourth]}, " ++
            "{%[a0], %[a1], %[a2], %[a3]}, {%[b0], %[b1]}, " ++
            "{%[first], %[second], %[third], %[fourth]};"
        : [first] "+f" (first),
          [second] "+f" (second),
          [third] "+f" (third),
          [fourth] "+f" (fourth),
        : [a0] "r" (a_fragment[0]),
          [a1] "r" (a_fragment[1]),
          [a2] "r" (a_fragment[2]),
          [a3] "r" (a_fragment[3]),
          [b0] "r" (b_fragment[0]),
          [b1] "r" (b_fragment[1]),
    );

    sums.* = .{ first, second, third, fourth };
}

inline fn pair_into(values: *const [2]f32, word: *u32) void {
    const low_half: f16 = @floatCast(values[0]);
    const high_half: f16 = @floatCast(values[1]);
    const low_bits: u16 = @bitCast(low_half);
    const high_bits: u16 = @bitCast(high_half);

    word.* = @as(u32, low_bits) | (@as(u32, high_bits) << 16);
}

fn pitch_of(comptime words: u32) u32 {
    assert(words > 0);
    assert(launch.lanes == 32);

    const result = @divFloor(words + 23, 32) * 32 + 8;

    assert(result >= words);

    return result;
}

fn TensorType(comptime tile: launch.TensorTile, comptime taps: u32) type {
    comptime assert(taps == 1 or taps == 9 or taps == 49);
    comptime assert(launch.warps % tile.warps_channel == 0);

    return struct {
        const Arguments = if (taps == 1) launch.Pointwise else launch.Dense;
        const block_channels = tile.block_channels();
        const block_groups = tile.block_groups();
        const side = std.math.sqrt(taps);
        const halo = @divFloor(side, 2);
        const columns = launch.tile_columns + 2 * halo;
        const rows = block_groups + 2 * halo;
        const pitch = pitch_of(rows * columns);
        const pairs = @divExact(launch.tensor_stage, 2);
        const words = pairs * rows * columns;
        const word_count = per_thread(words);
        const tiles_n = @divExact(launch.tile_columns, launch.tensor_pixels) * tile.groups;
        const slots = @divFloor(word_count * launch.block_threads - 1, rows * columns) + 1;
        const Sums = [tile.tiles][tiles_n][4]f32;

        const Staged = struct {
            chunk: u32,
            words: [word_count]u32,
        };

        const Progress = struct {
            corner: Corner,
            step: u32,
            steps: u32,
        };

        const Sample = struct {
            channel: u32,
            point: Point,
        };

        var shared: [slots * pitch]u32 addrspace(.shared) = undefined;

        fn kernel(arguments: Arguments) callconv(.kernel) void {
            @setEvalBranchQuota(100_000);

            assert(arguments.inputs.count > 0);
            assert(arguments.inputs.channels > 0);
            assert(arguments.output.channels > 0);

            const thread_of = Thread.of(tile.warps_channel);
            const channel_blocks = @divExact(arguments.channels_padded, block_channels);
            const block = @workGroupId(2);
            const shifted = depth_shifted(arguments, @divFloor(block, channel_blocks));

            const corner: Corner = .{
                .channel = (block % channel_blocks) * block_channels,
                .column = @workGroupId(0) * launch.tile_columns,
                .row = @workGroupId(1) * block_groups,
            };

            var sums = sums_initial(shifted, corner, thread_of);

            stages_run(shifted, corner, thread_of, &sums);
            store(shifted, corner, thread_of, &sums);
        }

        inline fn depth_shifted(arguments: Arguments, depth: u32) Arguments {
            assert(arguments.inputs.count > 0);
            assert(depth < program.channels_max);

            if (taps == 1) {
                assert(depth == 0);

                return arguments;
            }

            assert(depth < arguments.depths.count);
            assert(arguments.inputs.count <= launch.inputs_max);

            var result = arguments;

            inline for (0..launch.inputs_max) |index| {
                const distance = depth *% arguments.depths.steps[index];

                result.inputs.regions[index].offset +%= distance;
            }

            result.output.offset +%= depth *% arguments.depths.output_step;

            return result;
        }

        inline fn stages_run(
            arguments: Arguments,
            corner: Corner,
            thread_of: Thread,
            sums: *Sums,
        ) void {
            assert(arguments.inputs.count > 0);
            assert(corner.channel < arguments.channels_padded);
            assert(thread_of.index < launch.block_threads);
            assert(sums.len == tile.tiles);

            const inputs = arguments.inputs;
            const stage = launch.tensor_stage;
            const steps = steps_of(inputs, stage);
            var cursor: Cursor = .start;
            var staged = load(arguments, corner, thread_of, cursor.step(inputs, stage));

            for (0..steps) |index_step| {
                const index: u32 = @intCast(index_step);

                if (index > 0) {
                    if (!tile.prefetch) {
                        staged = load(arguments, corner, thread_of, cursor.step(inputs, stage));
                    }
                }

                barrier();
                commit(&staged, thread_of);
                barrier();

                cursor = cursor.next(inputs, stage);

                if (index + 1 < steps) {
                    if (tile.prefetch) {
                        staged = load(arguments, corner, thread_of, cursor.step(inputs, stage));
                    }
                }

                const progress: Progress = .{ .corner = corner, .step = index, .steps = steps };

                accumulate(arguments, &progress, thread_of, sums);
            }
        }

        inline fn sums_initial(arguments: Arguments, corner: Corner, thread_of: Thread) Sums {
            assert(arguments.output.channels > 0);
            assert(thread_of.warp_channel < tile.warps_channel);
            assert(corner.channel < arguments.channels_padded);

            const lane = Lane.of(thread_of);
            const first = corner.channel +
                thread_of.warp_channel * tile.tiles * launch.tensor_channels;

            const bias: Bias = .{
                .address = arguments.bias,
                .channels = arguments.output.channels,
            };

            var sums: Sums = undefined;

            inline for (0..tile.tiles) |tile_m| {
                const channel = first + @as(u32, tile_m) * launch.tensor_channels + lane.group;
                const upper = bias.at(channel);
                const lower = bias.at(channel + 8);

                inline for (0..tiles_n) |tile_n| {
                    sums[tile_m][tile_n] = .{ upper, upper, lower, lower };
                }
            }

            return sums;
        }

        inline fn load(arguments: Arguments, corner: Corner, thread_of: Thread, step: Step) Staged {
            assert(step.chunk > 0);
            assert(step.chunk <= launch.tensor_stage);
            assert(corner.channel < arguments.channels_padded);
            assert(thread_of.index < launch.block_threads);

            const fill: Fill = .{ .corner = corner, .step = step, .thread_of = thread_of };

            return .{ .chunk = step.chunk, .words = words_load(arguments, &fill) };
        }

        inline fn words_load(arguments: Arguments, fill: *const Fill) [word_count]u32 {
            assert(fill.step.chunk <= launch.tensor_stage);
            assert(fill.thread_of.index < launch.block_threads);
            assert(arguments.output.size() > 0);

            const step = fill.step;
            const values = Values.of(arguments.activations, step.region);
            const plane_size = step.region.plane_size();
            const width = arguments.output.width;
            const height = arguments.output.height;
            var result: [word_count]u32 = undefined;

            assert((step.first + step.chunk) * plane_size <= values.count);

            inline for (&result, 0..) |*word, index| {
                const element = fill.thread_of.index +% @as(u32, index * launch.block_threads);
                const pair = @divFloor(element, rows * columns);
                const rest = element % (rows * columns);
                const row = fill.corner.row +% @divFloor(rest, columns);
                const column = fill.corner.column +% rest % columns;

                word.* = pair_word: {
                    if (element >= words) break :pair_word 0;
                    if (row < halo) break :pair_word 0;
                    if (column < halo) break :pair_word 0;
                    if (row -% halo >= height) break :pair_word 0;
                    if (column -% halo >= width) break :pair_word 0;

                    const point: Point = .{ .column = column -% halo, .row = row -% halo };
                    const low: Sample = .{ .channel = 2 *% pair, .point = point };
                    const high: Sample = .{ .channel = 2 *% pair +% 1, .point = point };
                    var lanes: [2]f32 = undefined;
                    var packed_word: u32 = undefined;

                    channel_into(&values, &step, &low, &lanes[0]);
                    channel_into(&values, &step, &high, &lanes[1]);
                    pair_into(&lanes, &packed_word);

                    break :pair_word packed_word;
                };
            }

            return result;
        }

        inline fn channel_into(
            values: *const Values,
            step: *const Step,
            sample: *const Sample,
            result: *f32,
        ) void {
            result.* = 0;

            if (sample.channel >= step.chunk) return;

            const plane = (step.first +% sample.channel) *% step.region.plane_size();
            const point = sample.point;

            if (step.upsampled == 1) {
                const upsample: Upsample = .{
                    .plane = plane,
                    .point = point,
                    .region = step.region,
                };

                result.* = upsampled_value(values.*, upsample);

                return;
            }

            const at = plane +% point.row *% step.region.width +% point.column;

            result.* = @floatCast(values.pointer[at]);
        }

        inline fn commit(staged: *const Staged, thread_of: Thread) void {
            assert(staged.chunk <= launch.tensor_stage);
            assert(thread_of.index < launch.block_threads);

            const view: SharedWords = .{ .pointer = &shared };

            inline for (0..word_count) |index| {
                const element = thread_of.index +% @as(u32, index * launch.block_threads);
                const pair = @divFloor(element, rows * columns);

                view.pointer[pair *% pitch +% element % (rows * columns)] = staged.words[index];
            }
        }

        inline fn accumulate(
            arguments: Arguments,
            progress: *const Progress,
            thread_of: Thread,
            sums: *Sums,
        ) void {
            @setEvalBranchQuota(100_000);

            assert(progress.step < progress.steps);
            assert(thread_of.warp_channel < tile.warps_channel);
            assert(arguments.weights != 0);
            assert(sums.len == tile.tiles);

            const lane = Lane.of(thread_of);
            const tiles_m = @divExact(arguments.channels_padded, launch.tensor_channels);
            const tile_stride = progress.steps * taps * launch.lanes;
            const fragments = Fragments.of(arguments.weights, tiles_m * tile_stride);
            const view: SharedWords = .{ .pointer = &shared };
            const tile_first = @divFloor(progress.corner.channel, launch.tensor_channels) +
                thread_of.warp_channel * tile.tiles;
            const fragment_base = tile_first * tile_stride + progress.step * taps * launch.lanes +
                thread_of.lane;
            const word_base = lane.pair * pitch +
                thread_of.warp_other * tile.groups * columns + lane.group;

            assert(fragment_base + (tile.tiles - 1) * tile_stride + (taps - 1) * launch.lanes <
                fragments.count);
            assert(word_base + 4 * pitch + (tile.groups - 1 + 2 * halo) * columns + 24 + 2 * halo <
                slots * pitch);

            inline for (0..taps) |tap| {
                var a_fragments: [tile.tiles]Fragment = undefined;

                inline for (0..tile.tiles) |tile_m| {
                    const tile_offset = @as(u32, tile_m) *% tile_stride;
                    const at = fragment_base +% tile_offset +% @as(u32, tap * launch.lanes);

                    a_fragments[tile_m] = fragments.pointer[at];
                }

                inline for (0..tiles_n) |tile_n| {
                    const group: u32 = @divFloor(tile_n, 4) + @divFloor(tap, side);
                    const column: u32 = (tile_n % 4) * launch.tensor_pixels + tap % side;
                    const base = word_base +% @as(u32, group * columns + column);

                    const b_fragment = [2]u32{
                        view.pointer[base],
                        view.pointer[base +% @as(u32, 4 * pitch)],
                    };

                    inline for (0..tile.tiles) |tile_m| {
                        mma(&sums[tile_m][tile_n], a_fragments[tile_m], b_fragment);
                    }
                }
            }
        }

        inline fn store(
            arguments: Arguments,
            corner: Corner,
            thread_of: Thread,
            sums: *const Sums,
        ) void {
            assert(arguments.output.channels > 0);
            assert(thread_of.lane < launch.lanes);
            assert(corner.channel < arguments.channels_padded);

            const activation: cpu.Activation = @fromBackingInt(arguments.activation);
            const output = arguments.output;
            const plane_size = output.plane_size();
            const lane = Lane.of(thread_of);
            const target = Values.of(arguments.activations, output);
            const residual = residual_of(arguments);
            const channel_first = corner.channel +
                thread_of.warp_channel * tile.tiles * launch.tensor_channels + lane.group;
            const row_first = corner.row + thread_of.warp_other * tile.groups;
            const column_first = corner.column + 2 * lane.pair;
            var activated = sums.*;

            activate_tile(activation, tile.tiles * tiles_n * 4, @ptrCast(&activated));

            inline for (0..tile.tiles) |tile_m| {
                inline for (0..tiles_n) |tile_n| {
                    inline for (0..4) |slot| {
                        stored: {
                            const channel_offset: u32 = tile_m * launch.tensor_channels +
                                @divFloor(slot, 2) * 8;
                            const column_offset: u32 = (tile_n % 4) * launch.tensor_pixels +
                                slot % 2;
                            const channel = channel_first +% channel_offset;
                            const column = column_first +% column_offset;
                            const row = row_first +% @as(u32, @divFloor(tile_n, 4));

                            if (row >= output.height) break :stored;
                            if (column >= output.width) break :stored;
                            if (channel >= output.channels) break :stored;

                            const at = channel *% plane_size +% row *% output.width +% column;
                            var result = activated[tile_m][tile_n][slot];

                            if (residual.present) {
                                result += @floatCast(residual.values.pointer[at]);
                            }

                            target.pointer[at] = @floatCast(result);
                        }
                    }
                }
            }
        }

        inline fn residual_of(arguments: Arguments) Residual {
            assert(arguments.activations != 0);
            assert(arguments.output.size() > 0);

            if (taps != 1) {
                return .{
                    .present = false,
                    .values = Values.of(arguments.activations, arguments.output),
                };
            }

            return Residual.of(arguments);
        }
    };
}

comptime {
    if (options.half) {
        for (launch.tensor_tiles, 0..) |tile, index| {
            const dense_name = std.fmt.comptimePrint("tensor_dense_{d}", .{index});
            const pointwise_name = std.fmt.comptimePrint("tensor_pointwise_{d}", .{index});
            const volume_name = std.fmt.comptimePrint("tensor_volume_{d}", .{index});

            @export(&TensorType(tile, 9).kernel, .{ .name = dense_name });
            @export(&TensorType(tile, 1).kernel, .{ .name = pointwise_name });
            @export(&TensorType(tile, 49).kernel, .{ .name = volume_name });
        }
    } else {
        for (launch.dense_tiles, 0..) |tile, index| {
            const name = std.fmt.comptimePrint("dense_{d}", .{index});

            @export(&DenseType(tile).kernel, .{ .name = name });
        }

        for (launch.pointwise_tiles, 0..) |tile, index| {
            const name = std.fmt.comptimePrint("pointwise_{d}", .{index});

            @export(&PointwiseType(tile).kernel, .{ .name = name });
        }
    }
}
