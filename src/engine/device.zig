const std = @import("std");

const cuda = @import("cuda.zig");
const launch_tiles = @import("launch.zig");
const Matting = @import("matting.zig");
const program = @import("program.zig");

const Allocator = std.mem.Allocator;
const Region = program.Region;
const assert = std.debug.assert;
const log = std.log.scoped(.device);

const Device = @This();

activations: cuda.Address,
activation_size: u32,
capability: u32,
context: cuda.Handle,
driver: cuda.Driver,
exposure: cuda.Address,
frame_input: cuda.Address,
frame_output: cuda.Address,
frames: ?program.Frames,
functions: Functions,
gain: f32,
graph: Graph,
library: cuda.Library,
module: cuda.Handle,
multiprocessors: u32,
ordinal: i32,
precision: Precision,
pack_count: u32,
packed_end: u32,
packed_weights: cuda.Address,
packs: [program.operations_max]Pack,
partials: cuda.Address,
staging: []f16,
stream: cuda.Handle,
vector: cuda.Address,
weights: cuda.Address,
weights_count: u32,

pub const Error = cuda.Error || error{ OutOfMemory, PrecisionUnsupported };

pub const Precision = enum {
    half,
    single,

    pub fn bytes(precision: Precision) u32 {
        const result: u32 = switch (precision) {
            .half => @sizeOf(f16),
            .single => @sizeOf(f32),
        };

        assert(result == 2 or result == 4);

        return result;
    }
};

pub const Options = struct {
    io: std.Io,
    parts: u32,
    precision: ?Precision = null,
    scheduling: cuda.Scheduling = .blocking,
};

const Functions = struct {
    activate: cuda.Handle,
    add: cuda.Handle,
    attention: cuda.Handle,
    attention_cache: cuda.Handle,
    blur: cuda.Handle,
    channel_affine: cuda.Handle,
    channel_gate: cuda.Handle,
    channel_mean: cuda.Handle,
    channel_pool: cuda.Handle,
    codebook_gather: cuda.Handle,
    codebook_scores: cuda.Handle,
    composite: cuda.Handle,
    convolution: cuda.Handle,
    convolution_transposed: cuda.Handle,
    covariance: cuda.Handle,
    crop: cuda.Handle,
    depth_blur: cuda.Handle,
    depth_foreground: cuda.Handle,
    depth_statistics: cuda.Handle,
    dense: [launch_tiles.dense_tiles.len]cuda.Handle,
    tensor_dense: [launch_tiles.tensor_tiles.len]cuda.Handle,
    tensor_pointwise: [launch_tiles.tensor_tiles.len]cuda.Handle,
    tensor_volume: [launch_tiles.tensor_tiles.len]cuda.Handle,
    depthwise: cuda.Handle,
    guided_apply: cuda.Handle,
    guided_gather: cuda.Handle,
    guided_solve: cuda.Handle,
    instance_modulate: cuda.Handle,
    keypoints: cuda.Handle,
    layer_norm: cuda.Handle,
    mask: cuda.Handle,
    motion_field: cuda.Handle,
    motion_input: cuda.Handle,
    normalize: cuda.Handle,
    offsets: cuda.Handle,
    paste: cuda.Handle,
    patch_context: cuda.Handle,
    patch_gate: cuda.Handle,
    patch_softmax: cuda.Handle,
    pixel_shuffle: cuda.Handle,
    plane_copy: cuda.Handle,
    pointwise: [launch_tiles.pointwise_tiles.len]cuda.Handle,
    pointwise_reduce: cuda.Handle,
    pool: cuda.Handle,
    product: cuda.Handle,
    recolor: cuda.Handle,
    recurrent_reset: cuda.Handle,
    recurrent_update: cuda.Handle,
    refine: cuda.Handle,
    resize: cuda.Handle,
    response_norm_apply: cuda.Handle,
    response_norm_mean: cuda.Handle,
    response_norm_sums: cuda.Handle,
    rotary: cuda.Handle,
    softmax: cuda.Handle,
    unfold: cuda.Handle,
    unpack: cuda.Handle,
    upsample_nearest: cuda.Handle,
    vector_linear: cuda.Handle,
    volume_sample: cuda.Handle,
};

const Launch = struct {
    count: u32,
    function: cuda.Handle,
};

const Graph = struct {
    count: u32,
    executable: cuda.Handle,
    operations: [program.operations_max]program.Operation,
};

const Grid = struct {
    blocks: [3]u32,
    function: cuda.Handle,
};

const Pack = struct {
    channels_padded: u32,
    in_place: bool,
    original: u32,
    offset: u32,
    tile: u32,
};

pub const Timer = struct {
    end: cuda.Handle,
    start: cuda.Handle,
};

const Packing = struct {
    in_place_max: u32,
    separate: u32,
};

const Placement = struct {
    depths: u32,
    offset: u32,
};

const Shape = struct {
    channels: u32,
    outputs: u32,
    steps: u32,
    taps: u32,
};

const Steps = struct {
    count: u32,
    items: [steps_max]StepRange,
};

const StepRange = struct {
    chunk: u32,
    first: u32,
};

const Slot = struct {
    channel: u32,
    chunk: u32,
    lane: u32,
    tap: u32,
    tile: u32,
};

const Entry = struct {
    column: u32,
    output: u32,
    slot: Slot,
};

const Occupancy = struct {
    depths: u32,
    multiprocessors: u32,
};

const Splitting = struct {
    multiprocessors: u32,
    tile: launch_tiles.PointwiseTile,
};

const InputList = struct {
    regions: []const Region,
    upsampled: ?[]const u32,
};

const Tensor = struct {
    depths: u32,
    function: cuda.Handle,
    output: Region,
    pack: Pack,
};

const Vector = struct {
    count: u32,
    input: u64,
};

const ptx_half = @embedFile("kernels_half.ptx");
const ptx_single = @embedFile("kernels_single.ptx");
const attribute_capability_major: i32 = 75;
const attribute_multiprocessors: i32 = 16;
const tensor_capability_major: u32 = 8;
const steps_max: u32 = @divExact(program.channels_max, launch_tiles.tensor_stage);
const capture_thread_local: i32 = 1;
const staging_count: u32 = 1 << 16;
const exposure_bytes: u64 = 4 * @sizeOf(f32);
const vector_bytes: u64 = 2 * program.channels_max * @sizeOf(f32);
const partials_count: u32 = 1 << 22;
const split_blocks: u32 = 4;
const split_steps_min: u32 = 4;
const half_exponent: u16 = 0x7c00;
const block_channels: u32 = 4;
const block_size: u32 = 256;

comptime {
    assert(ptx_half.len > 0);
    assert(ptx_single.len > 0);
    assert(block_size % 32 == 0);
}

pub fn init(
    device: *Device,
    allocator: Allocator,
    executable: program.Executable,
    options: Options,
) Error!void {
    assert(executable.activation_size > 0);
    assert(executable.weights.len > 0);
    assert(options.parts >= 1);

    device.library = try cuda.library_open();
    errdefer device.library.close();

    device.driver = try cuda.load(&device.library);

    const driver = &device.driver;

    try driver.check(driver.init(0));
    try driver.check(driver.device_get(&device.ordinal, 0));

    const scheduling = @backingInt(options.scheduling);

    try driver.check(driver.context_primary_flags_set(device.ordinal, scheduling));
    try driver.check(driver.context_primary_retain(&device.context, device.ordinal));
    errdefer _ = driver.context_primary_release(device.ordinal);

    try device.scheduling_verify(options.scheduling);
    try device.precision_choose(options.precision);

    const image = switch (device.precision) {
        .half => ptx_half,
        .single => ptx_single,
    };

    try driver.check(driver.context_set_current(device.context));
    try driver.check(driver.module_load(&device.module, image.ptr));
    errdefer _ = driver.module_unload(device.module);

    try device.functions_load();
    try driver.check(driver.stream_create(&device.stream, 0));
    errdefer _ = driver.stream_destroy(device.stream);

    device.multiprocessors = try device.attribute_of(attribute_multiprocessors);

    try device.memory_prepare(executable);
    errdefer device.memory_release();

    const packing = device.packs_plan(executable.operations);
    const packed_values = try allocator.alloc(u32, packing.separate + packing.in_place_max);
    defer allocator.free(packed_values);

    try device.packs_upload(executable, packing, packed_values);
    errdefer if (device.packed_weights != 0) {
        _ = driver.memory_free(device.packed_weights);
    };

    device.staging = try allocator.alloc(f16, staging_count);
    device.graph.count = 0;
    device.graph.executable = 0;
}

fn attribute_of(device: *const Device, attribute: i32) Error!u32 {
    assert(device.context != 0);
    assert(attribute > 0);

    var value: i32 = 0;

    try device.driver.check(device.driver.device_attribute(&value, attribute, device.ordinal));

    const result: u32 = @intCast(value);

    assert(result > 0);

    return result;
}

fn precision_choose(device: *Device, requested: ?Precision) Error!void {
    assert(device.context != 0);
    assert(attribute_capability_major > 0);

    const major = try device.attribute_of(attribute_capability_major);
    const capable = major >= tensor_capability_major;

    device.capability = major;
    device.precision = requested orelse if (capable) .half else .single;

    if (device.precision == .half) {
        if (!capable) return error.PrecisionUnsupported;
    }
}

pub fn deinit(device: *Device, allocator: Allocator) void {
    assert(device.activations != 0);
    assert(device.weights != 0);

    allocator.free(device.staging);

    const driver = &device.driver;

    _ = driver.stream_synchronize(device.stream);

    if (device.graph.executable != 0) _ = driver.graph_executable_destroy(device.graph.executable);
    if (device.packed_weights != 0) _ = driver.memory_free(device.packed_weights);

    device.memory_release();
    _ = driver.stream_destroy(device.stream);
    _ = driver.module_unload(device.module);
    _ = driver.context_primary_release(device.ordinal);

    device.library.close();
}

fn scheduling_verify(device: *const Device, scheduling: cuda.Scheduling) Error!void {
    assert(device.context != 0);
    assert(@backingInt(scheduling) & cuda.scheduling_mask == @backingInt(scheduling));

    var flags: u32 = 0;
    var active: i32 = 0;

    try device.driver.check(device.driver.context_primary_state(device.ordinal, &flags, &active));

    assert(active == 1);

    if (flags & cuda.scheduling_mask == @backingInt(scheduling)) return;

    log.warn("the primary context was already active with scheduling flags {x}", .{flags});
}

pub fn host_register(device: *const Device, bytes: []u8) Error!void {
    assert(bytes.len > 0);
    assert(@intFromPtr(bytes.ptr) % std.heap.page_size_min == 0);

    try device.driver.check(device.driver.host_register(bytes.ptr, bytes.len, 0));
}

pub fn host_unregister(device: *const Device, bytes: []u8) void {
    assert(bytes.len > 0);
    assert(@intFromPtr(bytes.ptr) % std.heap.page_size_min == 0);

    device.driver.check(device.driver.host_unregister(bytes.ptr)) catch |err| {
        log.warn("page-locked frame memory was not released: {t}", .{err});
    };
}

pub fn synchronize(device: *const Device) Error!void {
    assert(device.stream != 0);
    assert(device.activations != 0);

    try device.driver.check(device.driver.stream_synchronize(device.stream));
}

pub fn timer_create(device: *const Device) Error!Timer {
    assert(device.stream != 0);
    assert(device.activations != 0);

    const driver = &device.driver;
    var start: cuda.Handle = 0;

    try driver.check(driver.event_create(&start, 0));
    errdefer _ = driver.event_destroy(start);

    var end: cuda.Handle = 0;

    try driver.check(driver.event_create(&end, 0));

    assert(start != end);

    return .{ .end = end, .start = start };
}

pub fn timer_destroy(device: *const Device, timer: Timer) void {
    assert(timer.start != 0);
    assert(timer.end != 0);

    _ = device.driver.event_destroy(timer.start);
    _ = device.driver.event_destroy(timer.end);
}

pub fn timer_start(device: *const Device, timer: Timer) Error!void {
    assert(timer.start != 0);
    assert(device.stream != 0);

    try device.driver.check(device.driver.event_record(timer.start, device.stream));
}

pub fn timer_stop(device: *const Device, timer: Timer) Error!void {
    assert(timer.end != 0);
    assert(device.stream != 0);

    try device.driver.check(device.driver.event_record(timer.end, device.stream));
}

pub fn timer_elapsed(device: *const Device, timer: Timer) Error!f32 {
    assert(timer.start != 0);
    assert(timer.end != 0);

    const driver = &device.driver;
    var milliseconds: f32 = 0;

    try driver.check(driver.event_synchronize(timer.end));
    try driver.check(driver.event_elapsed(&milliseconds, timer.start, timer.end));

    assert(milliseconds >= 0);

    return milliseconds;
}

fn functions_load(device: *Device) Error!void {
    @setEvalBranchQuota(10_000);

    assert(device.module != 0);
    assert(@typeInfo(Functions).@"struct".field_names.len > 0);

    inline for (@typeInfo(Functions).@"struct".field_names) |name| {
        const field = &@field(device.functions, name);

        if (@TypeOf(field.*) == cuda.Handle) {
            try device.driver.check(device.driver.module_function(field, device.module, name));
        } else {
            const tensor = comptime std.mem.startsWith(u8, name, "tensor_");
            const present = tensor == (device.precision == .half);

            inline for (field, 0..) |*handle, index| {
                handle.* = 0;

                if (present) {
                    const label = name ++ std.fmt.comptimePrint("_{d}", .{index});
                    const result = device.driver.module_function(handle, device.module, label);

                    try device.driver.check(result);
                }
            }
        }
    }
}

fn memory_release(device: *Device) void {
    assert(device.activations != 0);
    assert(device.weights != 0);

    if (device.frames != null) {
        _ = device.driver.memory_free(device.frame_output);
        _ = device.driver.memory_free(device.frame_input);
    }

    if (device.partials != 0) _ = device.driver.memory_free(device.partials);

    _ = device.driver.memory_free(device.exposure);
    _ = device.driver.memory_free(device.vector);
    _ = device.driver.memory_free(device.weights);
    _ = device.driver.memory_free(device.activations);
}

fn packs_plan(device: *Device, operations: []const program.Operation) Packing {
    assert(operations.len > 0);
    assert(device.multiprocessors > 0);

    var in_place_max: u32 = 0;
    var total: u32 = 0;

    device.pack_count = 0;
    device.packed_end = 0;

    for (operations) |*listed| {
        const form = packed_form(listed, device.precision);
        const operation = &form;
        const placement: Placement = .{ .depths = device.batch_of(listed), .offset = total };
        var pack = device.pack_plan(operation, placement) orelse continue;
        const size = pack_size(operation, pack.channels_padded, device.precision);

        pack.in_place = device.pack_fits(operation, &pack, size);

        device.packs[device.pack_count] = pack;
        device.pack_count += 1;
        device.packed_end = @max(device.packed_end, packed_weights_end(listed));

        if (pack.in_place) {
            in_place_max = @max(in_place_max, size);
        } else {
            total += size;
        }
    }

    assert(device.pack_count > 0);
    assert(device.packed_end <= device.weights_count);

    return .{ .in_place_max = in_place_max, .separate = total };
}

fn pack_fits(
    device: *const Device,
    operation: *const program.Operation,
    pack: *const Pack,
    size: u32,
) bool {
    assert(size > 0);
    assert(pack.channels_padded > 0);

    const pointwise = switch (operation.*) {
        .pointwise => |*pointwise| pointwise,
        else => return false,
    };

    if (size > pointwise.parameters.weights_count) return false;
    if (pack.original % 4 != 0) return false;

    for (device.packs[0..device.pack_count]) |planned| {
        if (planned.original == pack.original) return false;
    }

    return true;
}

fn pack_address(device: *const Device, pack: *const Pack) cuda.Address {
    assert(device.weights != 0);
    assert(pack.channels_padded > 0);

    if (pack.in_place) return device.weights + @as(u64, pack.original) * @sizeOf(f32);

    assert(device.packed_weights != 0);

    return device.packed_weights + @as(u64, pack.offset) * @sizeOf(u32);
}

fn packed_weights_end(operation: *const program.Operation) u32 {
    assert(@backingInt(operation.*) < @typeInfo(program.Operation).@"union".field_names.len);
    assert(!operation.host_only());

    const parameters = switch (operation.*) {
        .dense => |*dense| dense.parameters,
        .pointwise => |*pointwise| pointwise.parameters,
        .volume => |*volume| volume.parameters,
        else => unreachable,
    };

    const end = parameters.weights + parameters.weights_count;

    assert(end > parameters.weights);

    return end;
}

fn packs_upload(
    device: *Device,
    executable: program.Executable,
    packing: Packing,
    values: []u32,
) Error!void {
    assert(device.pack_count > 0);
    assert(executable.weights.len == device.weights_count);
    assert(values.len == packing.separate + packing.in_place_max);

    const separate = values[0..packing.separate];
    const scratch = values[packing.separate..];
    var index: u32 = 0;

    @memset(separate, 0);

    device.packed_weights = 0;

    for (executable.operations) |*listed| {
        const form = packed_form(listed, device.precision);
        const operation = &form;

        const placement: Placement = .{ .depths = device.batch_of(listed), .offset = 0 };

        if (device.pack_plan(operation, placement) == null) continue;

        const pack = device.packs[index];

        index += 1;

        if (pack.in_place) {
            try device.pack_place(executable.weights, operation, &pack, scratch);
        } else {
            pack_write(device.precision, executable.weights, operation, &pack, separate);
        }
    }

    assert(index == device.pack_count);

    if (separate.len == 0) return;

    const driver = &device.driver;
    const bytes = @as(u64, separate.len) * @sizeOf(u32);

    try driver.check(driver.memory_allocate(&device.packed_weights, bytes));
    errdefer {
        _ = driver.memory_free(device.packed_weights);
        device.packed_weights = 0;
    }

    try driver.check(driver.memory_write(device.packed_weights, separate.ptr, bytes));
}

fn pack_place(
    device: *const Device,
    weights: []const f32,
    operation: *const program.Operation,
    pack: *const Pack,
    scratch: []u32,
) Error!void {
    assert(pack.in_place);
    assert(device.weights != 0);
    assert(weights.len == device.weights_count);
    assert(scratch.len > 0);

    const size = pack_size(operation, pack.channels_padded, device.precision);
    const target = scratch[0..size];
    const address = device.pack_address(pack);
    const bytes = @as(u64, size) * @sizeOf(u32);
    var local = pack.*;

    assert(pack.original + size <= device.weights_count);

    local.offset = 0;
    @memset(target, 0);
    pack_write(device.precision, weights, operation, &local, target);

    try device.driver.check(device.driver.memory_write(address, target.ptr, bytes));
}

fn pack_write(
    precision: Precision,
    weights: []const f32,
    operation: *const program.Operation,
    pack: *const Pack,
    values: []u32,
) void {
    assert(pack.channels_padded > 0);
    assert(pack.offset < values.len);
    assert(pack.original < weights.len);

    switch (precision) {
        .half => fragments_fill(weights, operation, pack, values),
        .single => pack_fill(weights, operation, pack, values),
    }
}

fn packed_form(operation: *const program.Operation, precision: Precision) program.Operation {
    assert(@backingInt(operation.*) < @typeInfo(program.Operation).@"union".field_names.len);
    assert(program.operations_max > 0);

    return switch (operation.*) {
        .pointwise => |pointwise| switch (precision) {
            .half => .{ .pointwise = pointwise_flattened(pointwise) },
            .single => operation.*,
        },
        .volume => |*volume| if (volume.kernel == 7) switch (precision) {
            .half => operation.*,
            .single => volume.part(0),
        } else volume.part(0),
        else => operation.*,
    };
}

fn pointwise_flattened(pointwise: program.Pointwise) program.Pointwise {
    assert(pointwise.input_count > 0);
    assert(pointwise.input_count <= program.pointwise_inputs_max);

    const columns = launch_tiles.tile_columns;
    const output = pointwise.output;

    if (output.width >= columns) return pointwise;
    if (output.plane_size() % columns != 0) return pointwise;

    var result = pointwise;

    result.output = flattened(output);
    result.residual = flattened(pointwise.residual);

    for (result.inputs[0..result.input_count]) |*input| {
        assert(input.same_plane(output.plane()));

        input.* = flattened(input.*);
    }

    return result;
}

fn flattened(region: Region) Region {
    assert(region.plane_size() % launch_tiles.tile_columns == 0);
    assert(region.channels > 0);

    var result = region;

    result.height = @divExact(region.plane_size(), launch_tiles.tile_columns);
    result.width = launch_tiles.tile_columns;

    return result;
}

fn batch_of(device: *const Device, operation: *const program.Operation) u32 {
    assert(@backingInt(operation.*) < @typeInfo(program.Operation).@"union".field_names.len);
    assert(device.multiprocessors > 0);

    if (device.precision == .single) return 1;

    return switch (operation.*) {
        .volume => |*volume| if (volume.kernel == 1) 1 else volume.depth,
        else => 1,
    };
}

fn pack_plan(
    device: *const Device,
    operation: *const program.Operation,
    placement: Placement,
) ?Pack {
    assert(device.multiprocessors > 0);
    assert(@backingInt(operation.*) < @typeInfo(program.Operation).@"union".field_names.len);
    assert(placement.offset % 4 == 0);
    assert(placement.depths > 0);

    const offset = placement.offset;

    const output = switch (operation.*) {
        .dense => |*dense| dense.output,
        .pointwise => |*pointwise| pointwise.output,
        .volume => |*volume| volume.output,
        else => return null,
    };

    const original = switch (operation.*) {
        .dense => |*dense| dense.parameters.weights,
        .pointwise => |*pointwise| pointwise.parameters.weights,
        .volume => |*volume| volume.parameters.weights,
        else => unreachable,
    };

    const tile = switch (device.precision) {
        .half => tensor_tile_of(output, .{
            .depths = placement.depths,
            .multiprocessors = device.multiprocessors,
        }),
        .single => if (operation.* == .dense)
            dense_tile_of(output, device.multiprocessors)
        else
            pointwise_tile_of(output, device.multiprocessors),
    };

    const block = switch (device.precision) {
        .half => launch_tiles.tensor_tiles[tile].block_channels(),
        .single => if (operation.* == .dense)
            launch_tiles.dense_tiles[tile].block_channels()
        else
            launch_tiles.pointwise_tiles[tile].block_channels(),
    };

    return .{
        .channels_padded = std.mem.alignForward(u32, output.channels, block),
        .in_place = false,
        .offset = offset,
        .original = original,
        .tile = tile,
    };
}

fn pack_size(operation: *const program.Operation, channels_padded: u32, precision: Precision) u32 {
    assert(channels_padded > 0);
    assert(channels_padded % 4 == 0);

    const shape = shape_of(operation);
    const lanes = launch_tiles.lanes;

    const size = switch (precision) {
        .half => @divExact(channels_padded, launch_tiles.tensor_channels) * shape.steps *
            shape.taps * lanes * 4,
        .single => shape.channels * shape.taps * channels_padded,
    };

    assert(size % 4 == 0);

    return size;
}

fn shape_of(operation: *const program.Operation) Shape {
    assert(operation.* == .dense or operation.* == .pointwise or operation.* == .volume);
    assert(launch_tiles.tensor_stage > 0);

    var regions: [launch_tiles.inputs_max]Region = undefined;
    var count: u32 = 0;

    switch (operation.*) {
        .dense => |*dense| {
            for (dense.segments[0..dense.segment_count]) |segment| {
                regions[count] = segment.region;
                count += 1;
            }
        },
        .pointwise => |*pointwise| {
            for (pointwise.inputs[0..pointwise.input_count]) |input| {
                regions[count] = input;
                count += 1;
            }
        },
        .volume => |*volume| {
            assert(volume.kernel == 7);
            assert(volume.segment_count == 1);

            regions[0] = volume.segments[0].region;
            count = 1;
        },
        else => unreachable,
    }

    const outputs = switch (operation.*) {
        .dense => |*dense| dense.output,
        .pointwise => |*pointwise| pointwise.output,
        .volume => |*volume| volume.output,
        else => unreachable,
    };

    var shape: Shape = .{
        .channels = 0,
        .outputs = outputs.channels,
        .steps = 0,
        .taps = taps_of(operation),
    };

    for (regions[0..count]) |region| {
        shape.channels += region.channels;
        shape.steps += @divCeil(region.channels, launch_tiles.tensor_stage);
    }

    return shape;
}

fn taps_of(operation: *const program.Operation) u32 {
    assert(operation.* == .dense or operation.* == .pointwise or operation.* == .volume);
    assert(launch_tiles.tensor_stage > 0);

    const result: u32 = switch (operation.*) {
        .dense => 9,
        .pointwise => 1,
        .volume => |*volume| volume.kernel * volume.kernel,
        else => unreachable,
    };

    assert(result % 2 == 1);

    return result;
}

fn fragments_fill(
    weights: []const f32,
    operation: *const program.Operation,
    pack: *const Pack,
    values: []u32,
) void {
    assert(pack.channels_padded % launch_tiles.tensor_channels == 0);
    assert(pack.offset < values.len);
    assert(weights.len > pack.original);
    assert(operation.* == .dense or operation.* == .pointwise or operation.* == .volume);

    const shape = shape_of(operation);
    const tiles = @divExact(pack.channels_padded, launch_tiles.tensor_channels);
    const source = weights[pack.original..][0 .. shape.outputs * shape.channels * shape.taps];
    const steps = steps_list(operation);
    var word = pack.offset;

    for (0..tiles) |tile| {
        for (steps.items[0..steps.count]) |step| {
            for (0..shape.taps) |tap| {
                for (0..launch_tiles.lanes) |lane| {
                    const fragment = fragment_of(source, shape, &.{
                        .channel = step.first,
                        .chunk = step.chunk,
                        .lane = @intCast(lane),
                        .tap = @intCast(tap),
                        .tile = @intCast(tile),
                    });

                    values[word..][0..4].* = fragment;
                    word += 4;
                }
            }
        }
    }

    assert(word - pack.offset == pack_size(operation, pack.channels_padded, .half));
}

fn steps_list(operation: *const program.Operation) Steps {
    assert(operation.* == .dense or operation.* == .pointwise or operation.* == .volume);
    assert(launch_tiles.tensor_stage > 0);

    var steps: Steps = .{ .count = 0, .items = undefined };
    var first: u32 = 0;

    const channels: [launch_tiles.inputs_max]u32, const count: u32 = switch (operation.*) {
        .dense => |*dense| channels: {
            var values: [launch_tiles.inputs_max]u32 = @splat(0);

            for (dense.segments[0..dense.segment_count], 0..) |segment, index| {
                values[index] = segment.region.channels;
            }

            break :channels .{ values, dense.segment_count };
        },
        .pointwise => |*pointwise| channels: {
            var values: [launch_tiles.inputs_max]u32 = @splat(0);

            for (pointwise.inputs[0..pointwise.input_count], 0..) |input, index| {
                values[index] = input.channels;
            }

            break :channels .{ values, pointwise.input_count };
        },
        .volume => |*volume| channels: {
            var values: [launch_tiles.inputs_max]u32 = @splat(0);

            values[0] = volume.segments[0].region.channels;

            break :channels .{ values, 1 };
        },
        else => unreachable,
    };

    for (channels[0..count]) |segment_channels| {
        var channel: u32 = 0;

        while (channel < segment_channels) : (channel += launch_tiles.tensor_stage) {
            steps.items[steps.count] = .{
                .chunk = @min(launch_tiles.tensor_stage, segment_channels - channel),
                .first = first + channel,
            };

            steps.count += 1;
        }

        first += segment_channels;
    }

    return steps;
}

fn fragment_of(source: []const f32, shape: Shape, slot: *const Slot) [4]u32 {
    assert(slot.lane < launch_tiles.lanes);
    assert(slot.chunk <= launch_tiles.tensor_stage);
    assert(source.len == shape.outputs * shape.channels * shape.taps);

    const group = @divFloor(slot.lane, 4);
    const pair = slot.lane % 4;
    const rows = [4]u32{ group, group + 8, group, group + 8 };
    const columns = [4]u32{ 2 * pair, 2 * pair, 2 * pair + 8, 2 * pair + 8 };
    var fragment: [4]u32 = undefined;

    for (&fragment, rows, columns) |*word, row, column| {
        const output = slot.tile * launch_tiles.tensor_channels + row;
        const entry: Entry = .{ .column = column, .output = output, .slot = slot.* };
        const next: Entry = .{ .column = column + 1, .output = output, .slot = slot.* };
        const low = weight_half(source, shape, &entry);
        const high = weight_half(source, shape, &next);

        word.* = @as(u32, low) | (@as(u32, high) << 16);
    }

    return fragment;
}

fn weight_half(source: []const f32, shape: Shape, entry: *const Entry) u16 {
    assert(entry.column < launch_tiles.tensor_stage);
    assert(shape.taps == 1 or shape.taps == 9 or shape.taps == 49);
    assert(source.len == shape.outputs * shape.channels * shape.taps);

    if (entry.output >= shape.outputs) return 0;
    if (entry.column >= entry.slot.chunk) return 0;

    const input = entry.slot.channel + entry.column;
    const index = (entry.output * shape.channels + input) * shape.taps + entry.slot.tap;
    const value: f16 = @floatCast(source[index]);
    const bits: u16 = @bitCast(value);

    assert(bits & half_exponent != half_exponent);

    return bits;
}

fn pack_fill(
    weights: []const f32,
    operation: *const program.Operation,
    pack: *const Pack,
    values: []u32,
) void {
    assert(pack.channels_padded > 0);
    assert(pack.offset < values.len);
    assert(weights.len > pack.original);

    const taps: u32 = if (operation.* == .dense) 9 else 1;

    const channels_input = switch (operation.*) {
        .dense => |*dense| dense_channels(dense),
        .pointwise => |*pointwise| pointwise_channels(pointwise),
        else => unreachable,
    };

    const channels_output = switch (operation.*) {
        .dense => |*dense| dense.output.channels,
        .pointwise => |*pointwise| pointwise.output.channels,
        else => unreachable,
    };

    const source = weights[pack.original..][0 .. channels_output * channels_input * taps];
    const target = values[pack.offset..][0 .. channels_input * taps * pack.channels_padded];

    for (0..channels_output) |output| {
        for (0..channels_input * taps) |column| {
            const value = source[output * channels_input * taps + column];

            target[column * pack.channels_padded + output] = @bitCast(value);
        }
    }
}

fn pack_of(device: *const Device, original: u32) Pack {
    assert(device.pack_count > 0);
    assert(device.pack_count <= program.operations_max);
    assert(original < device.weights_count);

    for (device.packs[0..device.pack_count]) |pack| {
        if (pack.original == original) return pack;
    }

    unreachable;
}

fn dense_channels(dense: *const program.Dense) u32 {
    assert(dense.segment_count > 0);
    assert(dense.segment_count <= program.dense_segments_max);

    var total: u32 = 0;

    for (dense.segments[0..dense.segment_count]) |segment| total += segment.region.channels;

    assert(total > 0);

    return total;
}

fn pointwise_channels(pointwise: *const program.Pointwise) u32 {
    assert(pointwise.input_count > 0);
    assert(pointwise.input_count <= program.pointwise_inputs_max);

    var total: u32 = 0;

    for (pointwise.inputs[0..pointwise.input_count]) |input| total += input.channels;

    assert(total > 0);

    return total;
}

fn dense_blocks(tile: launch_tiles.DenseTile, output: Region) u32 {
    assert(output.size() > 0);
    assert(tile.rows > 0);

    const columns = @divCeil(output.width, launch_tiles.tile_columns);
    const rows = @divCeil(output.height, tile.block_rows());
    const channels = @divCeil(output.channels, tile.block_channels());
    const blocks = columns * rows * channels;

    assert(blocks > 0);

    return blocks;
}

fn dense_tile_of(output: Region, multiprocessors: u32) u32 {
    assert(multiprocessors > 0);
    assert(output.channels % 4 == 0);

    var chosen: u32 = launch_tiles.dense_tiles.len - 1;

    for (launch_tiles.dense_tiles, 0..) |tile, index| {
        if (dense_blocks(tile, output) >= 2 * multiprocessors) {
            chosen = @intCast(index);

            break;
        }
    }

    assert(chosen < launch_tiles.dense_tiles.len);

    return chosen;
}

fn pointwise_blocks(tile: launch_tiles.PointwiseTile, output: Region) u32 {
    assert(output.size() > 0);
    assert(tile.pixels > 0);

    const pixels = @divCeil(output.plane_size(), tile.block_pixels());
    const channels = @divCeil(output.channels, tile.block_channels());
    const blocks = pixels * channels;

    assert(blocks > 0);

    return blocks;
}

fn tensor_blocks(tile: launch_tiles.TensorTile, output: Region) u32 {
    assert(output.size() > 0);
    assert(tile.groups > 0);

    const columns = @divCeil(output.width, launch_tiles.tile_columns);
    const rows = @divCeil(output.height, tile.block_groups());
    const channels = @divCeil(output.channels, tile.block_channels());
    const blocks = columns * rows * channels;

    assert(blocks > 0);

    return blocks;
}

fn tensor_tile_of(output: Region, occupancy: Occupancy) u32 {
    assert(occupancy.multiprocessors > 0);
    assert(output.channels % 4 == 0);
    assert(occupancy.depths > 0);

    const multiprocessors = occupancy.multiprocessors;
    const depths = occupancy.depths;

    var widest: u32 = launch_tiles.tensor_tiles.len - 1;
    var widest_blocks: u32 = 0;

    for (launch_tiles.tensor_tiles, 0..) |tile, index| {
        if (tile.block_groups() > output.height) continue;

        const blocks = tensor_blocks(tile, output) * depths;

        if (blocks >= 2 * multiprocessors) {
            const result: u32 = @intCast(index);

            assert(result < launch_tiles.tensor_tiles.len);

            return result;
        }

        if (blocks > widest_blocks) {
            widest = @intCast(index);
            widest_blocks = blocks;
        }
    }

    assert(widest < launch_tiles.tensor_tiles.len);

    return widest;
}

fn pointwise_tile_of(output: Region, multiprocessors: u32) u32 {
    assert(multiprocessors > 0);
    assert(output.channels % 4 == 0);

    if (output.channels <= 4) return 0;
    if (output.plane_size() >= 16384) return 1;

    if (pointwise_blocks(launch_tiles.pointwise_tiles[2], output) >= 2 * multiprocessors) return 2;

    return 3;
}

fn memory_prepare(device: *Device, executable: program.Executable) Error!void {
    assert(executable.operations.len > 0);
    assert(executable.weights.len > 0);

    for (executable.operations) |*operation| {
        assert(!operation.host_only());
    }

    const driver = &device.driver;

    device.activation_size = executable.activation_size;

    const activation_bytes = @as(u64, device.activation_size) * device.precision.bytes();
    const weight_bytes = @as(u64, executable.weights.len) * @sizeOf(f32);

    try driver.check(driver.memory_allocate(&device.activations, activation_bytes));
    errdefer _ = driver.memory_free(device.activations);

    try driver.check(driver.memory_allocate(&device.weights, weight_bytes));
    errdefer _ = driver.memory_free(device.weights);

    try driver.check(driver.memory_allocate(&device.vector, vector_bytes));
    errdefer _ = driver.memory_free(device.vector);

    try driver.check(driver.memory_allocate(&device.exposure, exposure_bytes));
    errdefer _ = driver.memory_free(device.exposure);

    device.partials = 0;

    if (device.precision == .single) {
        const partials_bytes = @as(u64, partials_count) * @sizeOf(f32);

        try driver.check(driver.memory_allocate(&device.partials, partials_bytes));
    }

    errdefer if (device.partials != 0) {
        _ = driver.memory_free(device.partials);
    };

    const unity: [4]f32 = .{ 1, 1, 1, 1 };

    try driver.check(driver.memory_write(device.exposure, &unity, exposure_bytes));
    device.gain = 1;
    device.weights_count = @intCast(executable.weights.len);

    try driver.check(driver.memory_write(device.weights, executable.weights.ptr, weight_bytes));

    const stream = device.stream;
    const zero = driver.memory_set_bytes_async(device.activations, 0, activation_bytes, stream);

    try driver.check(zero);

    if (executable.frames) |frames| try device.ones_fill(frames.subject);

    try device.frames_prepare(executable.frames);
}

fn frames_prepare(device: *Device, frames: ?program.Frames) Error!void {
    assert(device.activations != 0);
    assert(device.stream != 0);

    if (frames) |regions| assert(regions.input.size() > 0);

    device.frames = frames;

    const regions = frames orelse return;
    const bytes = @as(u64, regions.input.size()) * @sizeOf(f32);
    const driver = &device.driver;

    assert(regions.output.size() == regions.input.size());

    try driver.check(driver.memory_allocate(&device.frame_input, bytes));
    errdefer _ = driver.memory_free(device.frame_input);

    try driver.check(driver.memory_allocate(&device.frame_output, bytes));
}

pub fn weights_write(device: *const Device, first: u32, values: []const f32) Error!void {
    assert(values.len > 0);
    assert(first >= device.packed_end);
    assert(first + values.len <= device.weights_count);

    const address = device.weights + @as(u64, first) * @sizeOf(f32);
    const bytes = @as(u64, values.len) * @sizeOf(f32);

    try device.driver.check(device.driver.memory_write(address, values.ptr, bytes));
}

pub fn exposure_set(device: *Device, gain: f32) Error!void {
    assert(gain >= 1);
    assert(device.frames != null);

    if (gain == device.gain) return;

    const values: [4]f32 = .{ gain, gain, gain, gain };

    try device.driver.check(device.driver.memory_write(device.exposure, &values, exposure_bytes));
    device.gain = gain;

    assert(device.gain == gain);
}

pub fn write(device: *const Device, region: Region, values: []const f32) Error!void {
    assert(values.len == region.size());
    assert(region.offset + region.size() <= device.activation_size);

    if (device.precision == .single) {
        const address = device.address_of(region.offset);
        const bytes = @as(u64, region.size()) * @sizeOf(f32);

        return device.driver.check(device.driver.memory_write(address, values.ptr, bytes));
    }

    var first: u32 = 0;

    while (first < values.len) : (first += staging_count) {
        const count: u32 = @min(staging_count, @as(u32, @intCast(values.len)) - first);
        const chunk = device.staging[0..count];
        const bytes = @as(u64, count) * @sizeOf(f16);

        for (chunk, values[first..][0..count]) |*target, value| target.* = @floatCast(value);

        const target = device.address_of(region.offset + first);

        try device.driver.check(device.driver.memory_write(target, chunk.ptr, bytes));
    }
}

pub fn read(device: *const Device, region: Region, values: []f32) Error!void {
    assert(values.len == region.size());
    assert(region.offset + region.size() <= device.activation_size);

    if (device.precision == .single) {
        const address = device.address_of(region.offset);
        const bytes = @as(u64, region.size()) * @sizeOf(f32);

        return device.driver.check(device.driver.memory_read(values.ptr, address, bytes));
    }

    var first: u32 = 0;

    while (first < values.len) : (first += staging_count) {
        const count: u32 = @min(staging_count, @as(u32, @intCast(values.len)) - first);
        const chunk = device.staging[0..count];
        const bytes = @as(u64, count) * @sizeOf(f16);
        const source = device.address_of(region.offset + first);

        try device.driver.check(device.driver.memory_read(chunk.ptr, source, bytes));

        for (values[first..][0..count], chunk) |*target, value| target.* = @floatCast(value);
    }
}

fn ones_fill(device: *const Device, region: Region) Error!void {
    assert(region.size() > 0);
    assert(region.offset + region.size() <= device.activation_size);

    const address = device.address_of(region.offset);
    const count: u64 = region.size();
    const driver = &device.driver;
    const stream = device.stream;

    const result = switch (device.precision) {
        .half => driver.memory_set_u16_async(address, @bitCast(@as(f16, 1)), count, stream),
        .single => driver.memory_set_u32_async(address, @bitCast(@as(f32, 1)), count, stream),
    };

    try driver.check(result);
}

fn address_of(device: *const Device, offset: u32) u64 {
    assert(offset <= device.activation_size);
    assert(device.activations != 0);

    return device.activations + @as(u64, offset) * device.precision.bytes();
}

pub fn write_bytes(device: *const Device, region: Region, bytes: []const u8) Error!void {
    assert(bytes.len == region.size() * @sizeOf(f32));
    assert(device.frames != null);

    const frames = device.frames.?;

    assert(region.offset == frames.input.offset);

    try device.driver.check(device.driver.memory_write(device.frame_input, bytes.ptr, bytes.len));
}

pub fn read_bytes(device: *const Device, region: Region, bytes: []u8) Error!void {
    assert(bytes.len == region.size() * @sizeOf(f32));
    assert(device.frames != null);

    const frames = device.frames.?;

    assert(region.offset == frames.output.offset);

    try device.driver.check(device.driver.memory_read(bytes.ptr, device.frame_output, bytes.len));
}

pub fn states_reset(device: *const Device, matting: *const Matting) Error!void {
    assert(matting.regions.states.len > 0);
    assert(device.activations != 0);

    for (matting.regions.states) |region| {
        const address = device.address_of(region.offset);
        const bytes = @as(u64, region.size()) * device.precision.bytes();
        const result = device.driver.memory_set_bytes_async(address, 0, bytes, device.stream);

        try device.driver.check(result);
    }

    if (matting.regions.frames) |frames| try device.ones_fill(frames.subject);
}

pub fn run(device: *Device, operations: []const program.Operation) Error!void {
    assert(operations.len > 0);
    assert(operations.len <= program.operations_max);

    if (!device.graph_matches(operations)) try device.graph_capture(operations);

    try device.driver.check(device.driver.graph_launch(device.graph.executable, device.stream));
}

fn graph_matches(device: *const Device, operations: []const program.Operation) bool {
    assert(operations.len > 0);
    assert(device.graph.count <= program.operations_max);

    if (device.graph.executable == 0) return false;
    if (device.graph.count != operations.len) return false;

    const cached = std.mem.sliceAsBytes(device.graph.operations[0..device.graph.count]);

    return std.mem.eql(u8, cached, std.mem.sliceAsBytes(operations));
}

fn graph_capture(device: *Device, operations: []const program.Operation) Error!void {
    assert(operations.len > 0);
    assert(device.stream != 0);

    const driver = &device.driver;

    if (device.graph.executable != 0) {
        _ = driver.graph_executable_destroy(device.graph.executable);

        device.graph.executable = 0;
        device.graph.count = 0;
    }

    try driver.check(driver.stream_capture_begin(device.stream, capture_thread_local));

    const recorded = device.enqueue(operations);
    var graph: cuda.Handle = 0;
    const ended = driver.stream_capture_end(device.stream, &graph);

    defer if (graph != 0) {
        _ = driver.graph_destroy(graph);
    };

    try recorded;
    try driver.check(ended);
    try driver.check(driver.graph_instantiate(&device.graph.executable, graph, 0));

    @memcpy(device.graph.operations[0..operations.len], operations);
    device.graph.count = @intCast(operations.len);
}

fn enqueue(device: *const Device, operations: []const program.Operation) Error!void {
    assert(operations.len > 0);
    assert(operations.len <= program.operations_max);

    for (operations) |*operation| {
        try device.execute(operation);
    }
}

pub fn profile(
    device: *const Device,
    operations: []const program.Operation,
    milliseconds: []f32,
) Error!void {
    assert(milliseconds.len == operations.len);
    assert(operations.len <= program.operations_max);

    const driver = &device.driver;
    var events: [program.operations_max + 1]cuda.Handle = undefined;

    for (events[0 .. operations.len + 1]) |*event| {
        try driver.check(driver.event_create(event, 0));
    }

    defer for (events[0 .. operations.len + 1]) |event| {
        _ = driver.event_destroy(event);
    };

    for (operations, 0..) |*operation, index| {
        try driver.check(driver.event_record(events[index], device.stream));
        try device.execute(operation);
    }

    try driver.check(driver.event_record(events[operations.len], device.stream));
    try driver.check(driver.stream_synchronize(device.stream));

    for (milliseconds, 0..) |*value, index| {
        try driver.check(driver.event_elapsed(value, events[index], events[index + 1]));
    }
}

fn execute(device: *const Device, operation: *const program.Operation) Error!void {
    assert(device.activations != 0);
    assert(device.weights != 0);

    switch (operation.*) {
        .blur,
        .composite,
        .depth_blur,
        .depth_foreground,
        .depth_statistics,
        .guided_apply,
        .guided_gather,
        .guided_solve,
        .mask,
        .paste,
        .recolor,
        .refine,
        .unpack,
        => try device.execute_stage(operation),
        .activate,
        .add,
        .attention,
        .channel_affine,
        .channel_mean,
        .codebook,
        .convolution,
        .convolution_transposed,
        .covariance,
        .crop,
        .dense,
        .depthwise,
        .excitation,
        .gate,
        .instance_modulate,
        .keypoints,
        .layer_norm,
        .motion_field,
        .motion_input,
        .normalize,
        .offset,
        .patch_context,
        .patch_gate,
        .patch_softmax,
        .pixel_shuffle,
        .plane_copy,
        .pointwise,
        .pool,
        .product,
        .recurrent_reset,
        .recurrent_update,
        .resize,
        .response_norm,
        .rotary,
        .softmax,
        .unfold,
        .upsample,
        .volume_sample,
        => try device.execute_network(operation),
        .volume => |*arguments| try device.launch_volume(arguments),
        .convolution_causal,
        .gru,
        .history,
        .linear_grouped,
        .patches,
        .pool_max,
        .rectified,
        .transpose,
        => unreachable,
    }
}

fn execute_stage(device: *const Device, operation: *const program.Operation) Error!void {
    assert(device.activations != 0);
    assert(!operation.host_only());

    const functions = &device.functions;

    switch (operation.*) {
        .blur => |arguments| try device.launch_stage(
            functions.blur,
            arguments,
            blur_count(arguments),
        ),
        .composite => |arguments| try device.launch_composite(arguments),
        .depth_blur => |arguments| try device.launch_stage(
            functions.depth_blur,
            arguments,
            arguments.far.size(),
        ),
        .depth_foreground => |arguments| try device.launch_stage(
            functions.depth_foreground,
            arguments,
            arguments.alpha.size(),
        ),
        .depth_statistics => |arguments| try device.launch_statistics(arguments),
        .guided_apply => |arguments| try device.launch_stage(
            functions.guided_apply,
            arguments,
            arguments.alpha.plane_size(),
        ),
        .guided_gather => |arguments| try device.launch_stage(
            functions.guided_gather,
            arguments,
            arguments.subsampled.plane_size(),
        ),
        .guided_solve => |arguments| try device.launch_guided_solve(arguments),
        .mask => |arguments| try device.launch_stage(
            functions.mask,
            arguments,
            arguments.output.plane_size(),
        ),
        .paste => |arguments| try device.launch_paste(arguments),
        .recolor => |arguments| try device.launch_stage(
            functions.recolor,
            arguments,
            arguments.image.plane_size(),
        ),
        .refine => |arguments| try device.launch_refine(arguments),
        .unpack => |arguments| try device.launch_unpack(arguments),
        else => unreachable,
    }
}

fn execute_network(device: *const Device, operation: *const program.Operation) Error!void {
    assert(device.activations != 0);
    assert(!operation.host_only());

    const functions = &device.functions;

    switch (operation.*) {
        .activate => |arguments| try device.launch_activate(arguments),
        .add => |arguments| try device.launch_add(arguments),
        .attention => |arguments| try device.launch_attention(arguments),
        .channel_mean => |flow| try device.launch_flow(functions.channel_mean, flow),
        .convolution => |arguments| try device.launch_convolution(functions.convolution, arguments),
        .convolution_transposed => |arguments| try device.launch_transposed(arguments),
        .covariance => |arguments| try device.launch_covariance(arguments),
        .dense => |arguments| try device.launch_dense(arguments),
        .depthwise => |arguments| try device.launch_convolution(functions.depthwise, arguments),
        .excitation => |arguments| try device.launch_excitation(arguments),
        .gate => |arguments| try device.launch_gate(arguments),
        .layer_norm => |arguments| try device.launch_layer_norm(arguments),
        .normalize => |flow| try device.launch_flow(functions.normalize, flow),
        .offset => |arguments| try device.launch_offset(arguments),
        .patch_context => |arguments| try device.launch_stage(
            functions.patch_context,
            arguments,
            arguments.context.size(),
        ),
        .patch_gate => |arguments| try device.launch_stage(
            functions.patch_gate,
            arguments,
            arguments.output.size(),
        ),
        .patch_softmax => |arguments| try device.launch_patch_softmax(arguments),
        .plane_copy => |arguments| try device.launch_plane_copy(arguments),
        .pointwise => |arguments| try device.launch_pointwise(arguments),
        .pool => |flow| try device.launch_flow(functions.pool, flow),
        .product => |arguments| try device.launch_product(arguments),
        .recurrent_reset => |arguments| try device.launch_recurrent(
            functions.recurrent_reset,
            arguments,
        ),
        .recurrent_update => |arguments| try device.launch_recurrent(
            functions.recurrent_update,
            arguments,
        ),
        .resize => |arguments| try device.launch_resize(arguments),
        .softmax => |flow| {
            try device.launch_stage(functions.softmax, flow, flow.input.plane_size());
        },
        .channel_affine,
        .crop,
        .instance_modulate,
        .keypoints,
        .motion_field,
        .motion_input,
        .pixel_shuffle,
        .response_norm,
        .upsample,
        .volume_sample,
        => try device.execute_portrait(operation),
        .codebook,
        .rotary,
        .unfold,
        => try device.execute_sequence(operation),
        else => unreachable,
    }
}

fn execute_sequence(device: *const Device, operation: *const program.Operation) Error!void {
    assert(device.activations != 0);
    assert(!operation.host_only());

    const functions = &device.functions;

    switch (operation.*) {
        .codebook => |arguments| try device.launch_codebook(arguments),
        .rotary => |arguments| try device.launch_stage(
            functions.rotary,
            arguments,
            @divExact(arguments.tensor.channels, 2) * arguments.tensor.width,
        ),
        .unfold => |arguments| try device.launch_stage(
            functions.unfold,
            arguments,
            arguments.output.size(),
        ),
        else => unreachable,
    }
}

fn execute_portrait(device: *const Device, operation: *const program.Operation) Error!void {
    assert(device.activations != 0);
    assert(!operation.host_only());

    const functions = &device.functions;

    switch (operation.*) {
        .channel_affine => |arguments| try device.launch_stage(
            functions.channel_affine,
            arguments,
            arguments.output.size(),
        ),
        .crop => |arguments| try device.launch_stage(
            functions.crop,
            arguments,
            arguments.output.plane_size(),
        ),
        .instance_modulate => |arguments| try device.launch_channels(
            functions.instance_modulate,
            arguments,
            arguments.input.channels,
        ),
        .keypoints => |arguments| try device.launch_channels(functions.keypoints, arguments, 1),
        .motion_field => |arguments| try device.launch_stage(
            functions.motion_field,
            arguments,
            arguments.depth * arguments.field.plane_size(),
        ),
        .motion_input => |arguments| try device.launch_stage(
            functions.motion_input,
            arguments,
            arguments.depth * arguments.output.plane_size(),
        ),
        .pixel_shuffle => |arguments| try device.launch_stage(
            functions.pixel_shuffle,
            arguments,
            arguments.output.size(),
        ),
        .response_norm => |arguments| try device.launch_response_norm(arguments),
        .upsample => |flow| try device.launch_flow(functions.upsample_nearest, flow),
        .volume_sample => |arguments| try device.launch_stage(
            functions.volume_sample,
            arguments,
            arguments.depth * arguments.field.plane_size(),
        ),
        else => unreachable,
    }
}

fn launch_paste(device: *const Device, paste: program.Paste) Error!void {
    assert(device.frames != null);
    assert(paste.frame.offset == device.frames.?.output.offset);

    const arguments: launch_tiles.Paste = .{
        .base = device.base(),
        .face = paste.face,
        .frame = device.frame_output,
        .frame_size = paste.frame.size(),
        .image = paste.image,
        .matrix = paste.matrix,
    };

    const target: Launch = .{ .count = paste.frame.size(), .function = device.functions.paste };

    try device.launch(target, &arguments);
}

fn launch_channels(
    device: *const Device,
    function: cuda.Handle,
    stage: anytype,
    blocks: u32,
) Error!void {
    comptime assert(@hasField(@TypeOf(stage), "base"));

    assert(function != 0);
    assert(blocks > 0);

    var arguments = stage;

    arguments.base = device.base();

    try device.launch_grid(.{ .blocks = .{ blocks, 1, 1 }, .function = function }, &arguments);
}

fn launch_response_norm(device: *const Device, norm: program.ResponseNorm) Error!void {
    assert(norm.scratch.size() > norm.input.channels);
    assert(norm.input.size() == norm.output.size());

    const functions = &device.functions;

    try device.launch_channels(functions.response_norm_sums, norm, norm.input.channels);
    try device.launch_channels(functions.response_norm_mean, norm, 1);
    try device.launch_stage(functions.response_norm_apply, norm, norm.output.size());
}

fn launch_volume(device: *const Device, volume: *const program.Volume) Error!void {
    assert(volume.depth > 0);
    assert(volume.kernel == 1 or volume.kernel == 3 or volume.kernel == 7);

    const batched = volume.kernel != 1 and device.precision == .half;

    if (batched) return device.launch_volume_batched(volume);

    for (0..volume.depth) |index| {
        const depth: u32 = @intCast(index);
        const part = volume.part(depth);

        try device.execute_network(&part);

        if (volume.residual_present == 0) continue;
        if (volume.kernel == 1) continue;

        const distance = depth * volume.output_step;
        const output = volume.output.shifted(distance);

        try device.launch_add(.{
            .base = undefined,
            .left = output,
            .output = output,
            .right = volume.residual.shifted(distance),
        });
    }
}

fn launch_volume_batched(device: *const Device, volume: *const program.Volume) Error!void {
    assert(device.precision == .half);
    assert(volume.kernel == 3 or volume.kernel == 7);
    assert(volume.output.channels % 4 == 0);

    const pack = device.pack_of(volume.parameters.weights);
    const segments = volume.segments[0..volume.segment_count];
    var regions: [program.volume_segments_max]Region = undefined;
    var depths: launch_tiles.Depths = .single;

    depths.count = volume.depth;
    depths.output_step = volume.output_step;

    for (segments, 0..) |segment, index| {
        assert(segment.region.same_plane(volume.output.plane()));

        regions[index] = segment.region;
        depths.steps[index] = segment.step;
    }

    const arguments: launch_tiles.Dense = .{
        .activation = volume.parameters.activation,
        .activations = device.activations,
        .bias = device.bias_address(volume.parameters),
        .channels_padded = pack.channels_padded,
        .depths = depths,
        .inputs = inputs_of(&.{ .regions = regions[0..segments.len], .upsampled = null }),
        .output = volume.output,
        .weights = device.pack_address(&pack),
    };

    const functions = if (volume.kernel == 7)
        device.functions.tensor_volume
    else
        device.functions.tensor_dense;

    const tensor: Tensor = .{
        .depths = volume.depth,
        .function = functions[pack.tile],
        .output = volume.output,
        .pack = pack,
    };

    try device.launch_tensor(&tensor, &arguments);

    if (volume.residual_present == 0) return;

    assert(volume.output_step == volume.output.size());
    assert(volume.residual.size() == volume.output.size());

    const output = volume_span(volume.output, volume.depth);

    try device.launch_add(.{
        .base = undefined,
        .left = output,
        .output = output,
        .right = volume_span(volume.residual, volume.depth),
    });
}

fn volume_span(region: Region, depth: u32) Region {
    assert(depth > 0);
    assert(region.channels > 0);

    var result = region;

    result.channels = region.channels * depth;

    return result;
}

fn launch_statistics(device: *const Device, statistics: program.DepthStatistics) Error!void {
    assert(statistics.alpha.size() == statistics.depth.size());
    assert(statistics.statistics.size() == 2);

    var arguments = statistics;

    arguments.base = device.base();

    const grid: Grid = .{ .blocks = .{ 1, 1, 1 }, .function = device.functions.depth_statistics };

    try device.launch_grid(grid, &arguments);
}

fn launch_patch_softmax(device: *const Device, softmax: program.PatchSoftmax) Error!void {
    assert(softmax.patch > 0);
    assert(softmax.scores.channels == 1);

    var arguments = softmax;

    arguments.base = device.base();

    const cells = softmax.patch * softmax.patch;
    const grid: Grid = .{ .blocks = .{ cells, 1, 1 }, .function = device.functions.patch_softmax };

    try device.launch_grid(grid, &arguments);
}

fn launch_codebook(device: *const Device, search: program.Codebook) Error!void {
    assert(search.entries > 0);
    assert(search.entries <= launch_tiles.codebook_entries_max);

    const threads = launch_tiles.block_threads;
    const span = launch_tiles.codebook_columns;
    const chunks = @divFloor(search.entries + threads - 1, threads);
    const columns = search.output.width;
    const tiles = @divFloor(columns + span - 1, span);

    assert(@as(u64, columns) * chunks * 2 * @sizeOf(f32) <= vector_bytes);

    var arguments: launch_tiles.Codebook = .{ .partials = device.vector, .search = search };

    arguments.search.base = device.base();

    const scores: Grid = .{
        .blocks = .{ chunks, tiles, 1 },
        .function = device.functions.codebook_scores,
    };

    const gather: Grid = .{
        .blocks = .{ columns, 1, 1 },
        .function = device.functions.codebook_gather,
    };

    try device.launch_grid(scores, &arguments);
    try device.launch_grid(gather, &arguments);
}

fn launch_activate(device: *const Device, activate: program.Activate) Error!void {
    assert(activate.input.size() == activate.output.size());
    assert(device.functions.activate != 0);

    try device.launch_stage(device.functions.activate, activate, activate.output.size());
}

fn launch_add(device: *const Device, sum: program.Product) Error!void {
    assert(sum.left.size() == sum.output.size());
    assert(device.functions.add != 0);

    try device.launch_stage(device.functions.add, sum, sum.output.size());
}

fn launch_plane_copy(device: *const Device, copy: program.PlaneCopy) Error!void {
    assert(copy.count > 0);
    assert(device.functions.plane_copy != 0);

    const count = copy.output.channels * copy.count;

    try device.launch_stage(device.functions.plane_copy, copy, count);
}

fn base(device: *const Device) program.Base {
    assert(device.activations != 0);
    assert(device.weights != 0);

    return .{
        .activations = device.activations,
        .activations_count = device.activation_size,
        .weights = device.weights,
        .weights_count = device.weights_count,
    };
}

fn launch(device: *const Device, target: Launch, arguments: anytype) Error!void {
    comptime assert(@typeInfo(@TypeOf(arguments)) == .pointer);

    assert(target.function != 0);
    assert(target.count > 0);

    const blocks = @divFloor(target.count + block_size - 1, block_size);
    const parameters: cuda.Parameters = .{ .arguments = @intFromPtr(arguments) };

    const result = device.driver.launch(
        target.function,
        blocks,
        1,
        1,
        block_size,
        1,
        1,
        0,
        device.stream,
        &parameters,
        0,
    );

    try device.driver.check(result);
}

fn launch_stage(
    device: *const Device,
    function: cuda.Handle,
    stage: anytype,
    count: u32,
) Error!void {
    comptime assert(@hasField(@TypeOf(stage), "base"));

    assert(function != 0);
    assert(count > 0);

    var arguments = stage;

    arguments.base = device.base();

    try device.launch(.{ .count = count, .function = function }, &arguments);
}

fn launch_attention(device: *const Device, attention: program.Attention) Error!void {
    assert(attention.heads > 0);
    assert(attention.queries.plane_size() == attention.output.plane_size());

    var arguments = attention;

    arguments.base = device.base();

    const grid: Grid = .{
        .blocks = .{ attention.queries.plane_size(), attention.heads, 1 },
        .function = device.functions.attention,
    };

    try device.launch_grid(grid, &arguments);

    if (attention.cache_present == 0) return;
    if (attention.cache_roll == 0) return;

    const rows = attention.cache_keys.channels + attention.cache_values.channels;

    try device.launch(.{ .count = rows, .function = device.functions.attention_cache }, &arguments);
}

fn launch_layer_norm(device: *const Device, norm: program.LayerNorm) Error!void {
    assert(norm.input.size() == norm.output.size());
    assert(norm.epsilon > 0);

    const axis: program.NormAxis = @fromBackingInt(norm.axis);

    const rows = switch (axis) {
        .channels => norm.input.plane_size(),
        .plane => norm.input.channels,
    };

    const arguments: launch_tiles.LayerNorm = .{
        .axis = norm.axis,
        .base = device.base(),
        .beta = norm.beta,
        .beta_present = norm.beta_present,
        .epsilon = norm.epsilon,
        .gamma = norm.gamma,
        .input = norm.input,
        .output = norm.output,
    };

    const grid: Grid = .{ .blocks = .{ rows, 1, 1 }, .function = device.functions.layer_norm };

    try device.launch_grid(grid, &arguments);
}

fn launch_transposed(device: *const Device, transposed: program.ConvolutionTransposed) Error!void {
    assert(transposed.output.size() > 0);
    assert(transposed.input.disjoint(transposed.output.range()));

    const arguments: launch_tiles.ConvolutionTransposed = .{
        .base = device.base(),
        .input = transposed.input,
        .kernel = transposed.kernel,
        .output = transposed.output,
        .parameters = transposed.parameters,
    };

    const target: Launch = .{
        .count = transposed.output.size(),
        .function = device.functions.convolution_transposed,
    };

    try device.launch(target, &arguments);
}

fn launch_guided_solve(device: *const Device, solve: program.GuidedSolve) Error!void {
    assert(solve.subsampled.same_plane(solve.coefficients.plane()));
    assert(solve.epsilon > 0);

    const arguments: launch_tiles.GuidedSolve = .{
        .base = device.base(),
        .coefficients = solve.coefficients,
        .epsilon = solve.epsilon,
        .exposure = device.exposure,
        .radius = solve.radius,
        .subsampled = solve.subsampled,
    };

    const target: Launch = .{
        .count = solve.coefficients.plane_size(),
        .function = device.functions.guided_solve,
    };

    try device.launch(target, &arguments);
}

fn launch_unpack(device: *const Device, unpack: program.Unpack) Error!void {
    assert(device.frames != null);
    assert(unpack.frame.offset == device.frames.?.input.offset);

    const arguments: launch_tiles.Unpack = .{
        .activations = device.activations,
        .exposure = device.exposure,
        .frame = device.frame_input,
        .frame_size = unpack.frame.size(),
        .mirror = unpack.mirror,
        .output = unpack.output,
    };

    const target: Launch = .{
        .count = pair_count(unpack.output),
        .function = device.functions.unpack,
    };

    try device.launch(target, &arguments);
}

fn launch_composite(device: *const Device, composite: program.Composite) Error!void {
    assert(device.frames != null);
    assert(composite.frame.offset == device.frames.?.output.offset);

    const arguments: launch_tiles.Composite = .{
        .alpha = composite.alpha,
        .alpha_high = composite.alpha_high,
        .alpha_low = composite.alpha_low,
        .background = composite.background,
        .base = device.base(),
        .blurred = composite.blurred,
        .color = composite.color,
        .exposure = device.exposure,
        .foreground = composite.foreground,
        .frame = device.frame_output,
        .frame_size = composite.frame.size(),
        .image = composite.image,
        .source = composite.source,
    };

    const target: Launch = .{
        .count = pair_count(composite.alpha),
        .function = device.functions.composite,
    };

    try device.launch(target, &arguments);
}

fn pair_count(region: Region) u32 {
    assert(region.width % 2 == 0);
    assert(region.size() > 0);

    return @divExact(region.plane_size(), 2);
}

fn blur_count(blur: program.Blur) u32 {
    assert(blur.radius > 0);
    assert(blur.input.size() > 0);

    const horizontal = blur.horizontal == 1;
    const lines = if (horizontal) blur.input.height else blur.input.width;
    const length = if (horizontal) blur.input.width else blur.input.height;
    const segments = @divFloor(length + launch_tiles.blur_segment - 1, launch_tiles.blur_segment);
    const count = blur.input.channels * lines * segments;

    assert(count >= lines);

    return count;
}

fn launch_flow(device: *const Device, function: cuda.Handle, flow: program.Flow) Error!void {
    assert(flow.output.size() > 0);
    assert(function != 0);

    var arguments = flow;

    arguments.base = device.base();

    try device.launch(.{ .count = flow.output.size(), .function = function }, &arguments);
}

fn launch_convolution(
    device: *const Device,
    function: cuda.Handle,
    convolution: program.Convolution,
) Error!void {
    assert(function != 0);
    assert(convolution.output.size() > 0);
    assert(convolution.input.disjoint(convolution.output.range()));

    var arguments = convolution;

    arguments.base = device.base();

    try device.launch(.{ .count = convolution.output.size(), .function = function }, &arguments);
}

fn launch_grid(device: *const Device, target: Grid, arguments: anytype) Error!void {
    comptime assert(@typeInfo(@TypeOf(arguments)) == .pointer);

    assert(target.function != 0);
    assert(target.blocks[0] * target.blocks[1] * target.blocks[2] > 0);

    const parameters: cuda.Parameters = .{ .arguments = @intFromPtr(arguments) };

    const result = device.driver.launch(
        target.function,
        target.blocks[0],
        target.blocks[1],
        target.blocks[2],
        launch_tiles.block_threads,
        1,
        1,
        0,
        device.stream,
        &parameters,
        0,
    );

    try device.driver.check(result);
}

fn bias_address(device: *const Device, parameters: program.Parameters) u64 {
    assert(device.weights != 0);
    assert(parameters.bias + parameters.bias_count <= device.weights_count);

    if (parameters.bias_count == 0) return 0;

    const address = device.weights + @as(u64, parameters.bias) * @sizeOf(f32);

    assert(address % @alignOf(f32) == 0);

    return address;
}

fn inputs_of(list: *const InputList) launch_tiles.Inputs {
    assert(list.regions.len > 0);
    assert(list.regions.len <= launch_tiles.inputs_max);

    if (list.upsampled) |flags| assert(flags.len == list.regions.len);

    var inputs: launch_tiles.Inputs = .{
        .channels = 0,
        .count = @intCast(list.regions.len),
        .firsts = @splat(0),
        .regions = @splat(list.regions[0]),
        .upsampled = @splat(0),
    };

    for (list.regions, 0..) |region, index| {
        inputs.firsts[index] = inputs.channels;
        inputs.regions[index] = region;
        inputs.upsampled[index] = if (list.upsampled) |flags| flags[index] else 0;
        inputs.channels += region.channels;
    }

    return inputs;
}

fn launch_pointwise(device: *const Device, original: program.Pointwise) Error!void {
    assert(original.output.channels % block_channels == 0);
    assert(original.input_count > 0);

    const pointwise = switch (device.precision) {
        .half => pointwise_flattened(original),
        .single => original,
    };

    const pack = device.pack_of(pointwise.parameters.weights);

    const splits = switch (device.precision) {
        .half => 1,
        .single => pointwise_splits(&pointwise, .{
            .multiprocessors = device.multiprocessors,
            .tile = launch_tiles.pointwise_tiles[pack.tile],
        }),
    };

    const arguments: launch_tiles.Pointwise = .{
        .activation = pointwise.parameters.activation,
        .activations = device.activations,
        .bias = device.bias_address(pointwise.parameters),
        .channels_padded = pack.channels_padded,
        .inputs = inputs_of(&.{
            .regions = pointwise.inputs[0..pointwise.input_count],
            .upsampled = null,
        }),
        .output = pointwise.output,
        .partials = device.partials,
        .residual = pointwise.residual,
        .residual_present = pointwise.residual_present,
        .splits = splits,
        .weights = device.pack_address(&pack),
    };

    if (device.precision == .half) {
        const tensor: Tensor = .{
            .depths = 1,
            .function = device.functions.tensor_pointwise[pack.tile],
            .output = pointwise.output,
            .pack = pack,
        };

        return device.launch_tensor(&tensor, &arguments);
    }

    const tile = launch_tiles.pointwise_tiles[pack.tile];

    const blocks = [3]u32{
        @divFloor(pointwise.output.plane_size() + tile.block_pixels() - 1, tile.block_pixels()),
        @divExact(pack.channels_padded, tile.block_channels()),
        splits,
    };

    try device.launch_grid(
        .{ .blocks = blocks, .function = device.functions.pointwise[pack.tile] },
        &arguments,
    );

    if (splits == 1) return;

    const reduction: Launch = .{
        .count = pointwise.output.size(),
        .function = device.functions.pointwise_reduce,
    };

    try device.launch(reduction, &arguments);
}

fn pointwise_splits(pointwise: *const program.Pointwise, splitting: Splitting) u32 {
    assert(splitting.multiprocessors > 0);
    assert(pointwise.input_count > 0);

    const tile = splitting.tile;
    var steps: u32 = 0;

    for (pointwise.inputs[0..pointwise.input_count]) |input| {
        steps += @divCeil(input.channels, tile.stage);
    }

    const blocks = pointwise_blocks(tile, pointwise.output);
    const wanted = @divCeil(split_blocks * splitting.multiprocessors, blocks);
    const fitting = @divFloor(partials_count, pointwise.output.size());
    const bounded = @min(launch_tiles.splits_max, @divFloor(steps, split_steps_min));
    const result = @max(1, @min(wanted, @min(bounded, fitting)));

    assert(result <= launch_tiles.splits_max);
    assert(result == 1 or result * pointwise.output.size() <= partials_count);
    assert(result <= steps);

    return result;
}

fn launch_tensor(device: *const Device, tensor: *const Tensor, arguments: anytype) Error!void {
    comptime assert(@typeInfo(@TypeOf(arguments)) == .pointer);

    assert(tensor.function != 0);
    assert(device.precision == .half);
    assert(tensor.output.size() > 0);
    assert(tensor.pack.tile < launch_tiles.tensor_tiles.len);
    assert(tensor.depths > 0);

    const output = tensor.output;
    const function = tensor.function;
    const tile = launch_tiles.tensor_tiles[tensor.pack.tile];
    const columns = launch_tiles.tile_columns;
    const channel_blocks = @divExact(tensor.pack.channels_padded, tile.block_channels());

    const blocks = [3]u32{
        @divFloor(output.width + columns - 1, columns),
        @divFloor(output.height + tile.block_groups() - 1, tile.block_groups()),
        channel_blocks * tensor.depths,
    };

    try device.launch_grid(.{ .blocks = blocks, .function = function }, arguments);
}

fn launch_dense(device: *const Device, dense: program.Dense) Error!void {
    assert(dense.output.channels % block_channels == 0);
    assert(dense.segment_count > 0);

    const segments = dense.segments;

    for (segments[0..dense.segment_count]) |segment| {
        if (segment.upsampled == 1) {
            assert(dense.output.height <= 2 * segment.region.height);
            assert(dense.output.width <= 2 * segment.region.width);
        } else {
            assert(segment.region.same_plane(dense.output.plane()));
        }
    }

    const pack = device.pack_of(dense.parameters.weights);

    var regions: [program.dense_segments_max]Region = undefined;
    var upsampled: [program.dense_segments_max]u32 = undefined;

    for (segments[0..dense.segment_count], 0..) |segment, index| {
        regions[index] = segment.region;
        upsampled[index] = segment.upsampled;
    }

    const count = dense.segment_count;

    const arguments: launch_tiles.Dense = .{
        .activation = dense.parameters.activation,
        .activations = device.activations,
        .bias = device.bias_address(dense.parameters),
        .channels_padded = pack.channels_padded,
        .depths = .single,
        .inputs = inputs_of(&.{ .regions = regions[0..count], .upsampled = upsampled[0..count] }),
        .output = dense.output,
        .weights = device.pack_address(&pack),
    };

    if (device.precision == .half) {
        const tensor: Tensor = .{
            .depths = 1,
            .function = device.functions.tensor_dense[pack.tile],
            .output = dense.output,
            .pack = pack,
        };

        return device.launch_tensor(&tensor, &arguments);
    }

    const tile = launch_tiles.dense_tiles[pack.tile];
    const columns = launch_tiles.tile_columns;

    const blocks = [3]u32{
        @divFloor(dense.output.width + columns - 1, columns),
        @divFloor(dense.output.height + tile.block_rows() - 1, tile.block_rows()),
        @divExact(pack.channels_padded, tile.block_channels()),
    };

    try device.launch_grid(
        .{ .blocks = blocks, .function = device.functions.dense[pack.tile] },
        &arguments,
    );
}

fn launch_resize(device: *const Device, resize: program.Resize) Error!void {
    assert(resize.scale > 0);
    assert(resize.output.channels == resize.input.channels);

    var arguments = resize;

    arguments.base = device.base();

    try device.launch(
        .{ .count = resize.output.size(), .function = device.functions.resize },
        &arguments,
    );
}

fn launch_excitation(device: *const Device, excitation: program.Excitation) Error!void {
    assert(excitation.squeeze.weights_count % excitation.tensor.channels == 0);
    assert(excitation.expand.weights_count == excitation.squeeze.weights_count);

    const channels = excitation.tensor.channels;
    const reduced = @divExact(excitation.squeeze.weights_count, channels);
    const pooled = device.vector;
    const hidden = device.vector + @as(u64, channels) * @sizeOf(f32);

    assert((channels + reduced) * @sizeOf(f32) <= vector_bytes);

    try device.launch_pool(excitation.tensor, pooled);

    const squeeze: launch_tiles.Linear = .{
        .activation = excitation.squeeze.activation,
        .bias = device.bias_address(excitation.squeeze),
        .input = pooled,
        .input_count = channels,
        .output = hidden,
        .output_count = reduced,
        .weights = device.weights_address(excitation.squeeze),
    };

    const linear: Grid = .{
        .blocks = .{ reduced, 1, 1 },
        .function = device.functions.vector_linear,
    };

    try device.launch_grid(linear, &squeeze);

    const vector: Vector = .{ .count = reduced, .input = hidden };

    try device.launch_channel_gate(excitation.expand, vector, excitation.tensor);
}

fn launch_gate(device: *const Device, gate: program.Gate) Error!void {
    assert(gate.parameters.bias_count == 0);
    assert(gate.features.channels * @sizeOf(f32) <= vector_bytes);

    const pooled = device.vector;
    const input: Vector = .{ .count = gate.features.channels, .input = pooled };

    try device.launch_pool(gate.features, pooled);
    try device.launch_channel_gate(gate.parameters, input, gate.target);
}

fn launch_pool(device: *const Device, input: Region, output: u64) Error!void {
    assert(input.size() > 0);
    assert(output != 0);

    const arguments: launch_tiles.Reduce = .{
        .activations = device.activations,
        .input = input,
        .output = output,
    };

    const grid: Grid = .{
        .blocks = .{ input.channels, 1, 1 },
        .function = device.functions.channel_pool,
    };

    try device.launch_grid(grid, &arguments);
}

fn launch_channel_gate(
    device: *const Device,
    parameters: program.Parameters,
    vector: Vector,
    tensor: Region,
) Error!void {
    assert(parameters.weights_count == vector.count * tensor.channels);
    assert(vector.input != 0);

    const arguments: launch_tiles.Gate = .{
        .activation = parameters.activation,
        .activations = device.activations,
        .bias = device.bias_address(parameters),
        .input = vector.input,
        .input_count = vector.count,
        .tensor = tensor,
        .weights = device.weights_address(parameters),
    };

    const grid: Grid = .{
        .blocks = .{ tensor.channels, 1, 1 },
        .function = device.functions.channel_gate,
    };

    try device.launch_grid(grid, &arguments);
}

fn weights_address(device: *const Device, parameters: program.Parameters) u64 {
    assert(device.weights != 0);
    assert(parameters.weights + parameters.weights_count <= device.weights_count);

    return device.weights + @as(u64, parameters.weights) * @sizeOf(f32);
}

fn launch_product(device: *const Device, product: program.Product) Error!void {
    assert(product.left.size() == product.output.size());

    if (product.right.size() != product.output.size()) {
        assert(product.right.channels == 1);
        assert(product.right.same_plane(product.output.plane()));
    }

    var arguments = product;

    arguments.base = device.base();

    try device.launch(
        .{ .count = product.output.size(), .function = device.functions.product },
        &arguments,
    );
}

fn launch_covariance(device: *const Device, covariance: program.Covariance) Error!void {
    assert(covariance.guide.size() == covariance.cross.size());
    assert(covariance.target.size() == covariance.cross.size());

    var arguments = covariance;

    arguments.base = device.base();

    try device.launch(
        .{ .count = covariance.cross.size(), .function = device.functions.covariance },
        &arguments,
    );
}

fn launch_offset(device: *const Device, offset: program.Offset) Error!void {
    assert(offset.slope.size() == offset.offset.size());
    assert(offset.guide.size() == offset.offset.size());

    var arguments = offset;

    arguments.base = device.base();

    try device.launch(
        .{ .count = offset.offset.size(), .function = device.functions.offsets },
        &arguments,
    );
}

fn launch_recurrent(
    device: *const Device,
    function: cuda.Handle,
    recurrent: program.Recurrent,
) Error!void {
    assert(recurrent.gates.channels == 2 * recurrent.hidden.channels);
    assert(function != 0);

    var arguments = recurrent;

    arguments.base = device.base();

    try device.launch(.{ .count = recurrent.hidden.size(), .function = function }, &arguments);
}

fn launch_refine(device: *const Device, refine: program.Refine) Error!void {
    assert(refine.source.same_plane(refine.alpha.plane()));
    assert(refine.slope.channels == 4);

    const arguments: launch_tiles.Refine = .{
        .alpha = refine.alpha,
        .base = device.base(),
        .exposure = device.exposure,
        .foreground = refine.foreground,
        .offset = refine.offset,
        .slope = refine.slope,
        .source = refine.source,
    };

    try device.launch(
        .{ .count = refine.source.plane_size(), .function = device.functions.refine },
        &arguments,
    );
}

const PointwiseSize = struct {
    inputs: u32,
    outputs: u32,
    plane: u32,
};

fn pointwise_shaped(size: PointwiseSize) program.Pointwise {
    assert(size.inputs > 0);
    assert(size.outputs % 4 == 0);
    assert(size.plane > 0);

    const input: Region = .{
        .channels = size.inputs,
        .height = 1,
        .offset = 0,
        .width = size.plane,
    };

    const output: Region = .{
        .channels = size.outputs,
        .height = 1,
        .offset = input.size(),
        .width = size.plane,
    };

    return .{
        .base = undefined,
        .input_count = 1,
        .inputs = @splat(input),
        .output = output,
        .parameters = undefined,
        .residual = output,
        .residual_present = 0,
    };
}

test "a narrow pointwise splits its steps until the GPU holds enough blocks" {
    const Case = struct {
        inputs: u32,
        outputs: u32,
        plane: u32,
        splits: u32,
    };

    const cases = [_]Case{
        .{ .inputs = 5120, .outputs = 1280, .plane = 120, .splits = 4 },
        .{ .inputs = 7168, .outputs = 1536, .plane = 24, .splits = 11 },
        .{ .inputs = 4608, .outputs = 6144, .plane = 24, .splits = 3 },
        .{ .inputs = 448, .outputs = 128, .plane = 19200, .splits = 1 },
        .{ .inputs = 32, .outputs = 32, .plane = 120, .splits = 1 },
        .{ .inputs = 992, .outputs = 32, .plane = 120, .splits = 15 },
    };

    const multiprocessors: u32 = 128;

    for (cases) |case| {
        const size: PointwiseSize = .{
            .inputs = case.inputs,
            .outputs = case.outputs,
            .plane = case.plane,
        };

        const pointwise = pointwise_shaped(size);
        const tile_index = pointwise_tile_of(pointwise.output, multiprocessors);
        const tile = launch_tiles.pointwise_tiles[tile_index];

        const splits = pointwise_splits(&pointwise, .{
            .multiprocessors = multiprocessors,
            .tile = tile,
        });

        const steps = @divCeil(case.inputs, tile.stage);

        try std.testing.expectEqual(case.splits, splits);
        try std.testing.expect(splits == 1 or @divFloor(steps, splits) >= split_steps_min);
        try std.testing.expect(splits * pointwise.output.size() <= partials_count);
    }
}

test "a pointwise pack takes its own weights' place only when it fits there, aligned and alone" {
    const Case = struct {
        half: bool,
        inputs: u32,
        original: u32,
        single: bool,
    };

    const cases = [_]Case{
        .{ .half = true, .inputs = 32, .original = 0, .single = true },
        .{ .half = false, .inputs = 32, .original = 0, .single = false },
        .{ .half = false, .inputs = 32, .original = 2050, .single = false },
        .{ .half = false, .inputs = 3, .original = 4100, .single = true },
    };

    var operations: [cases.len]program.Operation = undefined;
    var halves: [cases.len]bool = undefined;
    var singles: [cases.len]bool = undefined;

    for (cases, &operations, &halves, &singles) |case, *operation, *half, *single| {
        var pointwise = pointwise_shaped(.{ .inputs = case.inputs, .outputs = 64, .plane = 120 });

        pointwise.parameters = .{
            .activation = 0,
            .bias = 0,
            .bias_count = 0,
            .weights = case.original,
            .weights_count = case.inputs * 64,
        };

        operation.* = .{ .pointwise = pointwise };
        half.* = case.half;
        single.* = case.single;
    }

    try packs_check(.half, &operations, &halves);
    try packs_check(.single, &operations, &singles);
}

fn packs_check(
    precision: Precision,
    operations: []const program.Operation,
    expected: []const bool,
) !void {
    assert(operations.len > 0);
    assert(operations.len == expected.len);

    var device: Device = undefined;

    device.multiprocessors = 128;
    device.precision = precision;
    device.weights_count = std.math.maxInt(u32);

    const packing = device.packs_plan(operations);
    var in_place_max: u32 = 0;
    var separate: u32 = 0;

    try std.testing.expectEqual(operations.len, device.pack_count);

    for (operations, expected, device.packs[0..operations.len]) |*operation, in_place, pack| {
        const form = packed_form(operation, precision);
        const size = pack_size(&form, pack.channels_padded, precision);
        const parameters = operation.pointwise.parameters;

        try std.testing.expectEqual(in_place, pack.in_place);
        try std.testing.expectEqual(parameters.weights, pack.original);

        if (pack.in_place) {
            try std.testing.expect(size <= parameters.weights_count);
            try std.testing.expectEqual(0, pack.original % 4);

            in_place_max = @max(in_place_max, size);
        } else {
            try std.testing.expectEqual(separate, pack.offset);

            separate += size;
        }
    }

    try std.testing.expectEqual(separate, packing.separate);
    try std.testing.expectEqual(in_place_max, packing.in_place_max);
}
