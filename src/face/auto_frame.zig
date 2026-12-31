const std = @import("std");

const engine = @import("../engine.zig");
const frame = @import("frame.zig");
const geometry = @import("geometry.zig");

const Allocator = std.mem.Allocator;
const Box = geometry.Box;
const Point = geometry.Point;
const assert = std.debug.assert;

const AutoFrame = @This();

cache_memory: []u16,
caches: [][2]Cached,
columns: Columns,
crop: Crop,
extent: frame.Extent,
interval: f32,
missing: u32,
reframing: bool,
rows: Rows,
target: Crop,
velocity: [3]f32,

pub const Crop = struct {
    center: Point,
    height: f32,

    pub fn width(crop: Crop, extent: frame.Extent) f32 {
        assert(crop.height > 0);
        assert(extent.height > 0);

        const size = extent.size();
        const frame_height: f32 = size[1];
        const frame_width: f32 = size[0];
        const result: f32 = crop.height * frame_width / frame_height;

        assert(result > 0);

        return result;
    }

    pub fn full(extent: frame.Extent) Crop {
        assert(extent.width > 0);
        assert(extent.height > 0);

        const size = extent.size();

        return .{ .center = size * geometry.half, .height = size[1] };
    }

    fn values(crop: Crop) [3]f32 {
        assert(crop.height > 0);
        assert(std.math.isFinite(crop.center[0]));

        return .{ crop.center[0], crop.center[1], crop.height };
    }
};

const Cached = struct {
    row: u32,
    values: []u16,
};

const Columns = struct {
    first: []u16,
    second: []u16,
    weights: []u16,
};

const Rows = struct {
    first: []u32,
    second: []u32,
    weights: []u16,
};

pub const Stream = struct {
    extent: frame.Extent,
    interval: f32,
};

pub const crop_face_ratio: f32 = 3;
pub const deadband_center: f32 = 0.08;
pub const deadband_zoom: f32 = 0.12;
pub const face_position: f32 = 0.42;
pub const frequency: f32 = 4;
pub const hold_seconds: f32 = 1.5;
pub const reframe_settle: f32 = 0.15;
pub const zoom_limit: f32 = 2;
const row_none: u32 = std.math.maxInt(u32);
const settle_distance: f32 = 0.05;
const weight_one: u16 = 256;

comptime {
    assert(face_position < 0.5);
    assert(zoom_limit > 1);
}

pub const Options = struct {
    extent_max: frame.Extent,
    parts: u32,
};

pub const Framing = struct {
    extent: frame.Extent,
    face: Box,
    zoom_max: f32,
};

pub const Update = struct {
    face: ?Box,
    zoom: f32,
};

const Render = struct {
    auto_frame: *AutoFrame,
    source: *const frame.Frame,
    target: []u8,
};

const Neighbors = struct {
    lower: []const u16,
    upper: []const u16,
};

const Lookup = struct {
    pair: *[2]Cached,
    row: u32,
    source: *const frame.Frame,
};

const Fill = struct {
    entry: *Cached,
    row: u32,
    source: *const frame.Frame,
};

const Blend = struct {
    lower: []const u16,
    target: []u8,
    upper: []const u16,
    weight: u32,
};

const Source = struct {
    offset: u32,
    step: u32,
    taps: frame.Taps,
};

pub fn init(auto_frame: *AutoFrame, allocator: Allocator, options: Options) Allocator.Error!void {
    assert(options.extent_max.width % 2 == 0);
    assert(options.parts >= 1);
    assert(options.parts <= engine.Workers.parts_max);

    const extent_max = options.extent_max;
    const stride = extent_max.stride();

    auto_frame.columns.first = try allocator.alloc(u16, stride);
    errdefer allocator.free(auto_frame.columns.first);

    auto_frame.columns.second = try allocator.alloc(u16, stride);
    errdefer allocator.free(auto_frame.columns.second);

    auto_frame.columns.weights = try allocator.alloc(u16, stride);
    errdefer allocator.free(auto_frame.columns.weights);

    auto_frame.rows.first = try allocator.alloc(u32, extent_max.height);
    errdefer allocator.free(auto_frame.rows.first);

    auto_frame.rows.second = try allocator.alloc(u32, extent_max.height);
    errdefer allocator.free(auto_frame.rows.second);

    auto_frame.rows.weights = try allocator.alloc(u16, extent_max.height);
    errdefer allocator.free(auto_frame.rows.weights);

    auto_frame.cache_memory = try allocator.alloc(u16, 2 * stride * options.parts);
    errdefer allocator.free(auto_frame.cache_memory);

    auto_frame.caches = try allocator.alloc([2]Cached, options.parts);

    for (auto_frame.caches, 0..) |*pair, index| {
        const memory = auto_frame.cache_memory[2 * stride * index ..][0 .. 2 * stride];

        pair.* = .{
            .{ .row = row_none, .values = memory[0..stride] },
            .{ .row = row_none, .values = memory[stride..] },
        };
    }

    auto_frame.extent = extent_max;
}

pub fn deinit(auto_frame: *AutoFrame, allocator: Allocator) void {
    assert(auto_frame.columns.first.len == auto_frame.columns.weights.len);
    assert(auto_frame.rows.first.len == auto_frame.rows.weights.len);

    allocator.free(auto_frame.caches);
    allocator.free(auto_frame.cache_memory);
    allocator.free(auto_frame.rows.weights);
    allocator.free(auto_frame.rows.second);
    allocator.free(auto_frame.rows.first);
    allocator.free(auto_frame.columns.weights);
    allocator.free(auto_frame.columns.second);
    allocator.free(auto_frame.columns.first);
}

pub fn reset(auto_frame: *AutoFrame, stream: Stream) void {
    assert(stream.extent.width * 2 <= auto_frame.columns.first.len);
    assert(stream.extent.height <= auto_frame.rows.first.len);
    assert(stream.interval > 0);

    auto_frame.crop = Crop.full(stream.extent);
    auto_frame.extent = stream.extent;
    auto_frame.interval = stream.interval;
    auto_frame.missing = 0;
    auto_frame.reframing = false;
    auto_frame.target = auto_frame.crop;
    auto_frame.velocity = @splat(0);
}

pub fn framing(request: Framing) Crop {
    assert(request.zoom_max >= 1);
    assert(request.face.high[0] >= request.face.low[0]);

    const size = request.extent.size();
    const frame_height: f32 = size[1];
    const frame_width: f32 = size[0];
    const face = request.face.size();
    const face_size = @sqrt(@max(face[0], 0) * @max(face[1], 0));
    const height_min: f32 = frame_height / request.zoom_max;
    const height = std.math.clamp(face_size * crop_face_ratio, height_min, frame_height);
    const crop_size: Point = .{ height * frame_width / frame_height, height };
    const center = request.face.center() + Point{ 0, (0.5 - face_position) * height };
    const low = crop_size * geometry.half;
    const high = size - low;
    const result: Crop = .{ .center = @min(@max(center, low), high), .height = height };

    assert(result.height <= size[1]);
    assert(result.center[0] >= low[0]);

    return result;
}

pub fn update(auto_frame: *AutoFrame, request: Update) void {
    assert(request.zoom >= 0);
    assert(request.zoom <= 1);

    if (request.face) |face| {
        auto_frame.missing = 0;

        const desired = framing(.{
            .extent = auto_frame.extent,
            .face = face,
            .zoom_max = 1 + request.zoom * (zoom_limit - 1),
        });

        if (auto_frame.departure(&desired) > 1) auto_frame.reframing = true;
        if (auto_frame.reframing) auto_frame.target = desired;
    } else {
        auto_frame.missing +|= 1;

        const away: f32 = @as(f32, @floatFromInt(auto_frame.missing)) * auto_frame.interval;

        if (away > hold_seconds) {
            auto_frame.reframing = false;
            auto_frame.target = Crop.full(auto_frame.extent);
        }
    }

    auto_frame.spring();

    if (auto_frame.reframing) {
        if (auto_frame.departure(&auto_frame.crop) < reframe_settle) auto_frame.reframing = false;
    }

    assert(auto_frame.crop.height > 0);
    assert(auto_frame.crop.height <= auto_frame.extent.size()[1] + settle_distance);
}

fn departure(auto_frame: *const AutoFrame, desired: *const Crop) f32 {
    assert(desired.height > 0);
    assert(auto_frame.target.height > 0);

    const target = auto_frame.target;
    const band_width: f32 = target.width(auto_frame.extent) * deadband_center;
    const band_height: f32 = target.height * deadband_center;
    const distance = @abs(desired.center - target.center);
    const across: f32 = distance[0];
    const down: f32 = distance[1];
    const ratio: f32 = desired.height / target.height;
    const change: f32 = @abs(ratio - 1);
    const result = @max(@max(across / band_width, down / band_height), change / deadband_zoom);

    assert(result >= 0);

    return result;
}

fn spring(auto_frame: *AutoFrame) void {
    assert(auto_frame.interval > 0);
    assert(auto_frame.target.height > 0);

    const decay = @exp(-frequency * auto_frame.interval);
    const current = auto_frame.crop.values();
    const target = auto_frame.target.values();
    var next: [3]f32 = undefined;
    var settled = true;

    for (&next, &auto_frame.velocity, current, target) |*value, *velocity, position, goal| {
        const error_start = position - goal;
        const drive = velocity.* + frequency * error_start;
        const error_end = (error_start + drive * auto_frame.interval) * decay;

        velocity.* = (velocity.* - frequency * drive * auto_frame.interval) * decay;
        value.* = goal + error_end;

        if (@abs(error_end) > settle_distance) settled = false;
        if (@abs(velocity.*) > settle_distance) settled = false;
    }

    if (settled) {
        next = target;
        auto_frame.velocity = @splat(0);
    }

    auto_frame.crop = .{ .center = .{ next[0], next[1] }, .height = next[2] };
}

pub fn identity(auto_frame: *const AutoFrame) bool {
    assert(auto_frame.crop.height > 0);
    assert(auto_frame.extent.height > 0);

    const full = Crop.full(auto_frame.extent);

    if (auto_frame.crop.height != full.height) return false;
    if (auto_frame.crop.center[0] != full.center[0]) return false;

    return auto_frame.crop.center[1] == full.center[1];
}

pub fn render(
    auto_frame: *AutoFrame,
    source: *const frame.Frame,
    target: []u8,
    workers: *engine.Workers,
) void {
    assert(source.bytes.len == target.len);
    assert(source.extent.width == auto_frame.extent.width);
    assert(source.extent.height == auto_frame.extent.height);
    assert(workers.parts <= auto_frame.caches.len);

    if (auto_frame.identity()) {
        @memcpy(target, source.bytes);

        return;
    }

    auto_frame.tables_build();

    const task: Render = .{ .auto_frame = auto_frame, .source = source, .target = target };

    workers.run(&.{ .rows = .{ .context = &task, .run = render_part } });
}

fn render_part(context: *const anyopaque, scratch: engine.cpu.Scratch) void {
    assert(scratch.part.index < scratch.part.count);
    assert(scratch.part.count <= engine.Workers.parts_max);

    const part = scratch.part;
    const task: *const Render = @ptrCast(@alignCast(context));
    const auto_frame = task.auto_frame;
    const source = task.source;
    const stride = source.extent.stride();
    const pair = &auto_frame.caches[part.index];
    const band = engine.Host.block_of(source.extent.height, part);

    pair[0].row = row_none;
    pair[1].row = row_none;

    for (band.first..band.last) |row| {
        const lookup: Lookup = .{ .pair = pair, .row = @intCast(row), .source = source };
        const rows = auto_frame.rows_cached(&lookup);

        blend_rows(&.{
            .lower = rows.lower[0..stride],
            .target = task.target[row * stride ..][0..stride],
            .upper = rows.upper[0..stride],
            .weight = auto_frame.rows.weights[row],
        });
    }
}

fn rows_cached(auto_frame: *const AutoFrame, lookup: *const Lookup) Neighbors {
    assert(lookup.row < lookup.source.extent.height);
    assert(lookup.pair[0].values.len >= lookup.source.extent.stride());

    const pair = lookup.pair;
    const first = auto_frame.rows.first[lookup.row];
    const second = auto_frame.rows.second[lookup.row];

    if (pair[1].row == first) std.mem.swap(Cached, &pair[0], &pair[1]);

    if (pair[0].row != first) {
        auto_frame.row_fill(&.{ .entry = &pair[0], .row = first, .source = lookup.source });
    }

    if (second == first) return .{ .lower = pair[0].values, .upper = pair[0].values };

    if (pair[1].row != second) {
        auto_frame.row_fill(&.{ .entry = &pair[1], .row = second, .source = lookup.source });
    }

    assert(pair[0].row == first);
    assert(pair[1].row == second);

    return .{ .lower = pair[1].values, .upper = pair[0].values };
}

fn row_fill(auto_frame: *const AutoFrame, fill: *const Fill) void {
    assert(fill.row < fill.source.extent.height);
    assert(fill.entry.values.len >= fill.source.extent.stride());

    const stride = fill.source.extent.stride();
    const bytes = fill.source.bytes[fill.row * stride ..][0..stride];
    const entry = fill.entry;
    const columns = auto_frame.columns;
    const firsts = columns.first[0..stride];
    const seconds = columns.second[0..stride];
    const weights = columns.weights[0..stride];
    const lanes = 16;
    const Lane = @Vector(lanes, u16);
    const one: Lane = @splat(weight_one);
    const chunks = @divFloor(stride, lanes);

    for (0..chunks) |chunk| {
        const base = chunk * lanes;
        const first: [lanes]u16 = firsts[base..][0..lanes].*;
        const second: [lanes]u16 = seconds[base..][0..lanes].*;
        const weight: Lane = weights[base..][0..lanes].*;
        var near: [lanes]u16 = undefined;
        var far: [lanes]u16 = undefined;

        inline for (&near, &far, first, second) |*low, *high, index_near, index_far| {
            low.* = bytes[index_near];
            high.* = bytes[index_far];
        }

        const mixed = @as(Lane, near) *% (one -% weight) +% @as(Lane, far) *% weight;

        entry.values[base..][0..lanes].* = mixed;
    }

    for (chunks * lanes..stride) |index| {
        const near: u16 = bytes[firsts[index]];
        const far: u16 = bytes[seconds[index]];

        entry.values[index] = near *% (weight_one -% weights[index]) +% far *% weights[index];
    }

    entry.row = fill.row;
}

fn blend_rows(blend: *const Blend) void {
    assert(blend.upper.len == blend.target.len);
    assert(blend.lower.len == blend.target.len);
    assert(blend.weight <= weight_one);

    const lanes = 16;
    const Wide = @Vector(lanes, u32);
    const Narrow = @Vector(lanes, u16);
    const above: Wide = @splat(weight_one - blend.weight);
    const below: Wide = @splat(blend.weight);
    const rounding: Wide = @splat(1 << 15);
    const chunks = @divFloor(blend.target.len, lanes);

    for (0..chunks) |chunk| {
        const first = chunk * lanes;
        const upper: Narrow = blend.upper[first..][0..lanes].*;
        const lower: Narrow = blend.lower[first..][0..lanes].*;
        const sum = @as(Wide, upper) * above + @as(Wide, lower) * below + rounding;
        const mixed = sum >> @splat(16);
        const bytes: @Vector(lanes, u8) = @intCast(mixed);

        blend.target[first..][0..lanes].* = bytes;
    }

    for (chunks * lanes..blend.target.len) |index| {
        const upper: u32 = blend.upper[index];
        const lower: u32 = blend.lower[index];
        const mixed = upper * (weight_one - blend.weight) + lower * blend.weight;

        blend.target[index] = @intCast((mixed + (1 << 15)) >> 16);
    }
}

fn tables_build(auto_frame: *AutoFrame) void {
    assert(auto_frame.crop.height > 0);
    assert(auto_frame.extent.width * 2 <= auto_frame.columns.first.len);

    const extent = auto_frame.extent;
    const size = extent.size();
    const crop_width = auto_frame.crop.width(extent);
    const left = auto_frame.crop.center[0] - crop_width * 0.5;
    const top = auto_frame.crop.center[1] - auto_frame.crop.height * 0.5;
    const scale_x: f32 = crop_width / size[0];
    const scale_y: f32 = auto_frame.crop.height / size[1];
    const pairs = @divExact(extent.width, 2);

    for (0..extent.width) |column| {
        const position = left + (@as(f32, @floatFromInt(column)) + 0.5) * scale_x - 0.5;
        const taps = frame.taps_of(.{ .count = extent.width, .position = position });
        const slot: u32 = @intCast(@divFloor(column, 2) * 4 + (column % 2) * 2);

        auto_frame.column_set(slot, .{ .taps = taps, .offset = 0, .step = 2 });
    }

    for (0..pairs) |pair| {
        const center = (@as(f32, @floatFromInt(pair)) * 2 + 1) * scale_x;
        const position = (left + center) * 0.5 - 0.5;
        const taps = frame.taps_of(.{ .count = pairs, .position = position });
        const slot: u32 = @intCast(pair * 4);

        auto_frame.column_set(slot + 1, .{ .taps = taps, .offset = 1, .step = 4 });
        auto_frame.column_set(slot + 3, .{ .taps = taps, .offset = 3, .step = 4 });
    }

    for (0..extent.height) |row| {
        const position = top + (@as(f32, @floatFromInt(row)) + 0.5) * scale_y - 0.5;
        const taps = frame.taps_of(.{ .count = extent.height, .position = position });

        auto_frame.rows.first[row] = taps.first;
        auto_frame.rows.second[row] = taps.second;
        auto_frame.rows.weights[row] = weight_of(taps.weight);
    }
}

fn column_set(auto_frame: *AutoFrame, slot: u32, source: Source) void {
    assert(slot < auto_frame.columns.first.len);
    assert(source.step > source.offset);

    auto_frame.columns.first[slot] = @intCast(source.taps.first * source.step + source.offset);
    auto_frame.columns.second[slot] = @intCast(source.taps.second * source.step + source.offset);
    auto_frame.columns.weights[slot] = weight_of(source.taps.weight);
}

fn weight_of(fraction: f32) u16 {
    assert(fraction >= 0);
    assert(fraction < 1);

    const result: u16 = @intFromFloat(@round(fraction * @as(f32, @floatFromInt(weight_one))));

    assert(result <= weight_one);

    return result;
}

const testing = std.testing;

const stream_720: Stream = .{ .extent = .{ .height = 720, .width = 1280 }, .interval = 1.0 / 30.0 };

fn box_at(center: Point, side: f32) Box {
    assert(side > 0);
    assert(std.math.isFinite(center[0]));

    const reach = geometry.splat(side * 0.5);

    return .{ .high = center + reach, .low = center - reach };
}

fn auto_frame_create() !*AutoFrame {
    const auto_frame = try testing.allocator.create(AutoFrame);
    errdefer testing.allocator.destroy(auto_frame);

    try auto_frame.init(testing.allocator, .{ .extent_max = stream_720.extent, .parts = 2 });
    auto_frame.reset(stream_720);

    return auto_frame;
}

fn auto_frame_destroy(auto_frame: *AutoFrame) void {
    auto_frame.deinit(testing.allocator);
    testing.allocator.destroy(auto_frame);
}

fn workers_create() !*engine.Workers {
    const workers = try testing.allocator.create(engine.Workers);
    errdefer testing.allocator.destroy(workers);

    const options: engine.Workers.Options = .{
        .band_size = 1,
        .io = testing.io,
        .parts = 2,
        .samples_size = 1,
    };

    try workers.init(testing.allocator, options);

    return workers;
}

fn workers_destroy(workers: *engine.Workers) void {
    workers.deinit(testing.allocator);
    testing.allocator.destroy(workers);
}

test "the framing puts the face at the composition point within the zoom bound" {
    const extent = stream_720.extent;
    const near = framing(.{ .extent = extent, .face = box_at(.{ 800, 300 }, 100), .zoom_max = 2 });

    try testing.expectEqual(@as(f32, 360), near.height);
    try testing.expectEqual(@as(f32, 800), near.center[0]);
    try testing.expectApproxEqAbs(@as(f32, 300 + 0.08 * 360), near.center[1], 1e-3);

    const edge = framing(.{ .extent = extent, .face = box_at(.{ 50, 360 }, 200), .zoom_max = 2 });

    try testing.expectEqual(@as(f32, 600), edge.height);
    try testing.expectApproxEqAbs(@as(f32, 1280.0 * 600.0 / 720.0 / 2.0), edge.center[0], 1e-3);
    try testing.expectApproxEqAbs(@as(f32, 408), edge.center[1], 1e-3);

    const close = framing(.{ .extent = extent, .face = box_at(.{ 900, 100 }, 400), .zoom_max = 2 });

    try testing.expectEqual(Crop.full(extent), close);
}

test "the crop converges on a moving face without ringing" {
    const auto_frame = try auto_frame_create();
    defer auto_frame_destroy(auto_frame);

    for (0..30) |step| {
        const position: f32 = 400 + 500 * @as(f32, @floatFromInt(step)) / 29;

        auto_frame.update(.{ .face = box_at(.{ position, 300 }, 100), .zoom = 1 });
    }

    const resting = box_at(.{ 900, 300 }, 100);
    const expected = framing(.{ .extent = stream_720.extent, .face = resting, .zoom_max = 2 });
    var sign_changes: u32 = 0;
    var previous: f32 = auto_frame.crop.center[0] - expected.center[0];

    for (0..120) |_| {
        auto_frame.update(.{ .face = resting, .zoom = 1 });

        const offset = auto_frame.crop.center[0] - expected.center[0];

        if ((offset > 0) != (previous > 0)) sign_changes += 1;

        previous = offset;
    }

    try testing.expectEqual(expected, auto_frame.target);
    try testing.expectEqual(expected, auto_frame.crop);
    try testing.expect(sign_changes <= 1);
}

test "a face moving inside the deadband leaves the crop still" {
    const auto_frame = try auto_frame_create();
    defer auto_frame_destroy(auto_frame);

    for (0..150) |_| {
        auto_frame.update(.{ .face = box_at(.{ 640, 330 }, 120), .zoom = 1 });
    }

    const settled = auto_frame.crop;

    for (0..90) |step| {
        const wobble: f32 = if (step % 2 == 0) 12 else -12;
        const face = box_at(.{ 640 + wobble, 330 - wobble }, 120 + wobble * 0.5);

        auto_frame.update(.{ .face = face, .zoom = 1 });

        try testing.expectEqual(settled, auto_frame.crop);
    }
}

test "a lost face holds the crop, then the view returns to the whole frame" {
    const auto_frame = try auto_frame_create();
    defer auto_frame_destroy(auto_frame);

    for (0..150) |_| {
        auto_frame.update(.{ .face = box_at(.{ 300, 300 }, 80), .zoom = 1 });
    }

    const held = auto_frame.crop;
    const frames_held: u32 = @intFromFloat(@floor(hold_seconds / stream_720.interval) - 1);

    for (0..frames_held) |_| auto_frame.update(.{ .face = null, .zoom = 1 });

    try testing.expectEqual(held, auto_frame.crop);
    try testing.expect(!auto_frame.identity());

    for (0..150) |_| auto_frame.update(.{ .face = null, .zoom = 1 });

    try testing.expect(auto_frame.identity());
}

test "rendering the whole frame copies it exactly" {
    const auto_frame = try auto_frame_create();
    defer auto_frame_destroy(auto_frame);

    const bytes = try testing.allocator.alloc(u8, stream_720.extent.bytes());
    defer testing.allocator.free(bytes);

    const output = try testing.allocator.alloc(u8, bytes.len);
    defer testing.allocator.free(output);

    var prng = std.Random.DefaultPrng.init(0x66756c6c);

    prng.random().bytes(bytes);

    const source: frame.Frame = .{ .bytes = bytes, .extent = stream_720.extent };
    const workers = try workers_create();
    defer workers_destroy(workers);

    auto_frame.render(&source, output, workers);

    try testing.expectEqualSlices(u8, bytes, output);
}

test "a two times zoom resamples linear ramps to the expected values" {
    const extent: frame.Extent = .{ .height = 32, .width = 64 };
    const auto_frame = try testing.allocator.create(AutoFrame);
    defer testing.allocator.destroy(auto_frame);

    try auto_frame.init(testing.allocator, .{ .extent_max = extent, .parts = 2 });
    defer auto_frame.deinit(testing.allocator);

    auto_frame.reset(.{ .extent = extent, .interval = 1.0 / 30.0 });
    auto_frame.crop = .{ .center = .{ 32, 16 }, .height = 16 };

    var bytes: [32 * 128]u8 = undefined;
    var output: [32 * 128]u8 = undefined;

    for (0..32) |row| {
        for (0..32) |pair| {
            const left: u8 = @intCast(16 + 4 * pair);
            const blue: u8 = @intCast(40 + 6 * pair);
            const red: u8 = @intCast(60 + 4 * row);

            bytes[row * 128 + pair * 4 ..][0..4].* = .{ left, blue, left + 2, red };
        }
    }

    const source: frame.Frame = .{ .bytes = &bytes, .extent = extent };
    const workers = try workers_create();
    defer workers_destroy(workers);

    auto_frame.render(&source, &output, workers);

    for (4..28) |row| {
        for (4..60) |column| {
            const source_x = 16 + (@as(f32, @floatFromInt(column)) + 0.5) * 0.5 - 0.5;
            const source_y = 8 + (@as(f32, @floatFromInt(row)) + 0.5) * 0.5 - 0.5;
            const luma = 16 + 2 * source_x;
            const red = 60 + 4 * source_y;
            const pair = @divFloor(column, 2);
            const center = 16 + (@as(f32, @floatFromInt(pair)) * 2 + 1) * 0.5;
            const blue = 40 + 6 * (center * 0.5 - 0.5);
            const cell = output[row * 128 + pair * 4 ..][0..4];
            const value: f32 = @floatFromInt(output[row * 128 + column * 2]);

            try testing.expectApproxEqAbs(luma, value, 0.6);
            try testing.expectApproxEqAbs(blue, @as(f32, @floatFromInt(cell[1])), 0.6);
            try testing.expectApproxEqAbs(red, @as(f32, @floatFromInt(cell[3])), 0.6);
        }
    }
}
