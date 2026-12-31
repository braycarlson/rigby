const std = @import("std");

const assert = std.debug.assert;

const Tensor = @This();

data: []f32,
shape: Shape,

pub const Shape = struct {
    channels: u32,
    height: u32,
    width: u32,

    pub fn plane_size(shape: Shape) u32 {
        assert(shape.height > 0);
        assert(shape.width > 0);

        return shape.height * shape.width;
    }

    pub fn size(shape: Shape) u32 {
        assert(shape.channels > 0);
        assert(shape.channels <= channels_max);

        return shape.channels * shape.plane_size();
    }
};

pub const Span = struct {
    count: u32,
    first: u32,
};

pub const channels_max: u32 = 1 << 15;
pub const dimension_max: u32 = 1 << 16;

pub fn init(data: []f32, shape: Shape) Tensor {
    assert(shape.height <= dimension_max);
    assert(shape.width <= dimension_max);
    assert(data.len == shape.size());

    return .{ .data = data, .shape = shape };
}

pub fn plane(tensor: *const Tensor, channel: u32) []f32 {
    assert(channel < tensor.shape.channels);
    assert(tensor.data.len == tensor.shape.size());

    const size = tensor.shape.plane_size();

    return tensor.data[channel * size ..][0..size];
}

pub fn channels(tensor: *const Tensor, span: Span) Tensor {
    assert(span.count > 0);
    assert(span.first + span.count <= tensor.shape.channels);

    const size = tensor.shape.plane_size();

    const shape: Shape = .{
        .channels = span.count,
        .height = tensor.shape.height,
        .width = tensor.shape.width,
    };

    return init(tensor.data[span.first * size ..][0 .. span.count * size], shape);
}

pub fn same_plane(tensor: *const Tensor, shape: Shape) bool {
    assert(tensor.data.len == tensor.shape.size());
    assert(shape.plane_size() > 0);

    if (tensor.shape.height != shape.height) return false;

    return tensor.shape.width == shape.width;
}

pub fn overlaps(tensor: *const Tensor, data: []const f32) bool {
    assert(tensor.data.len > 0);
    assert(data.len > 0);

    const tensor_first = @intFromPtr(tensor.data.ptr);
    const other_first = @intFromPtr(data.ptr);
    const tensor_end = tensor_first + tensor.data.len * @sizeOf(f32);
    const other_end = other_first + data.len * @sizeOf(f32);

    if (tensor_end <= other_first) return false;

    return other_end > tensor_first;
}

pub fn fill(tensor: *const Tensor, value: f32) void {
    assert(tensor.data.len == tensor.shape.size());
    assert(std.math.isFinite(value));

    @memset(tensor.data, value);
}

const testing = std.testing;

test "a channel view addresses the planes of its range" {
    var data: [24]f32 = undefined;

    for (&data, 0..) |*value, index| {
        value.* = @floatFromInt(index);
    }

    const tensor = init(&data, .{ .channels = 4, .height = 2, .width = 3 });
    const view = tensor.channels(.{ .count = 2, .first = 1 });

    try testing.expectEqual(@as(u32, 2), view.shape.channels);
    try testing.expectEqual(@as(f32, 6), view.plane(0)[0]);
    try testing.expectEqual(@as(f32, 17), view.plane(1)[5]);
}

test "overlap holds exactly when the ranges share an element" {
    var data: [12]f32 = @splat(0);
    const shape: Tensor.Shape = .{ .channels = 1, .height = 2, .width = 3 };
    const first = init(data[0..6], shape);

    try testing.expect(!first.overlaps(data[6..12]));
    try testing.expect(first.overlaps(data[3..9]));
    try testing.expect(first.overlaps(data[5..6]));
}

test "planes match on height and width alone" {
    var data: [6]f32 = @splat(0);
    const tensor = init(&data, .{ .channels = 1, .height = 2, .width = 3 });

    try testing.expect(tensor.same_plane(.{ .channels = 9, .height = 2, .width = 3 }));
    try testing.expect(!tensor.same_plane(.{ .channels = 1, .height = 3, .width = 2 }));
}
