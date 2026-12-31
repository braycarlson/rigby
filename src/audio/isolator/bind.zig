const std = @import("std");

const engine = @import("../../engine.zig");

const Matrix = @import("matrix.zig");

const assert = std.debug.assert;
const onnx = engine.onnx;

pub const Error = error{ModelMismatch};

pub const Source = struct {
    bytes: []const u8,
    count: u32,

    pub fn at(from: *const Source, index: u32) f32 {
        assert(index < from.count);
        assert(from.bytes.len == @as(usize, from.count) * 4);

        const bits = std.mem.readInt(u32, from.bytes[index * 4 ..][0..4], .little);
        const result: f32 = @bitCast(bits);

        assert(std.math.isFinite(result));

        return result;
    }
};

pub const Placement = struct {
    column_stride: u32,
    offset: u32,
    row_stride: u32,
};

pub const Region = struct {
    used: u32,
    values: []f32,

    pub fn of(values: []f32) Region {
        assert(values.len > 0);
        assert(values.len <= std.math.maxInt(u32));

        return .{ .used = 0, .values = values };
    }

    pub fn take(region: *Region, count: u32) []f32 {
        assert(count > 0);
        assert(region.used + count <= region.values.len);

        const result = region.values[region.used..][0..count];

        region.used += count;

        return result;
    }

    pub fn matrix(region: *Region, shape: Matrix.Shape) Matrix {
        assert(shape.rows > 0);
        assert(shape.columns > 0);

        const values = region.take(Matrix.size_of(shape));

        @memset(values, 0);

        return .of(values, shape);
    }
};

pub const Span = struct {
    count: u32,
    offset: u32,
};

pub fn source(graph: *const onnx.Graph, name: []const u8, dims: []const i64) Error!Source {
    assert(name.len > 0);
    assert(dims.len > 0);

    const value = graph.value_lookup(name) orelse return error.ModelMismatch;
    const index = graph.value_tensors[value] orelse return error.ModelMismatch;
    const tensor = &graph.tensors[index];

    if (tensor.rank != dims.len) return error.ModelMismatch;
    if (!std.mem.eql(i64, tensor.dims[0..tensor.rank], dims)) return error.ModelMismatch;
    if (tensor.data_type != .float) return error.ModelMismatch;
    if (tensor.encoding != .raw) return error.ModelMismatch;

    const count = element_count(dims);

    if (tensor.bytes.len != @as(usize, count) * 4) return error.ModelMismatch;

    for (0..count) |position| {
        const bits = std.mem.readInt(u32, tensor.bytes[position * 4 ..][0..4], .little);
        const element: f32 = @bitCast(bits);

        if (!std.math.isFinite(element)) return error.ModelMismatch;
    }

    return .{ .bytes = tensor.bytes, .count = count };
}

pub fn vector(
    region: *Region,
    graph: *const onnx.Graph,
    name: []const u8,
    dims: []const i64,
) Error![]f32 {
    assert(name.len > 0);
    assert(dims.len > 0);

    const found = try source(graph, name, dims);

    return slice(region, &found, .{ .count = found.count, .offset = 0 });
}

pub fn slice(region: *Region, from: *const Source, span: Span) []f32 {
    assert(span.count > 0);
    assert(span.offset + span.count <= from.count);

    const result = region.take(span.count);

    for (result, 0..) |*element, position| {
        element.* = from.at(span.offset + @as(u32, @intCast(position)));
    }

    return result;
}

pub fn pack(target: *const Matrix, from: *const Source, placement: Placement) void {
    assert(placement.row_stride > 0);
    assert(placement.column_stride > 0);

    const last = placement.offset + (target.rows - 1) * placement.row_stride +
        (target.columns - 1) * placement.column_stride;

    assert(last < from.count);

    for (0..target.rows) |row| {
        for (0..target.columns) |column| {
            const cell: Matrix.Cell = .{ .column = @intCast(column), .row = @intCast(row) };
            const position = placement.offset + cell.row * placement.row_stride +
                cell.column * placement.column_stride;

            target.set(cell, from.at(position));
        }
    }
}

pub fn packed_matrix(
    region: *Region,
    from: *const Source,
    shape: Matrix.Shape,
    placement: Placement,
) Matrix {
    assert(shape.rows > 0);
    assert(placement.offset + shape.rows * shape.columns <= from.count);

    const result = region.matrix(shape);

    pack(&result, from, placement);

    return result;
}

pub fn rows_of(shape: Matrix.Shape, offset: u32) Placement {
    assert(shape.rows > 0);
    assert(offset % (shape.rows * shape.columns) == 0);

    return .{ .column_stride = 1, .offset = offset, .row_stride = shape.columns };
}

pub fn transposed_of(shape: Matrix.Shape, offset: u32) Placement {
    assert(shape.rows > 0);
    assert(offset % (shape.rows * shape.columns) == 0);

    return .{ .column_stride = shape.rows, .offset = offset, .row_stride = 1 };
}

pub fn element_count(dims: []const i64) u32 {
    assert(dims.len > 0);
    assert(dims.len <= onnx.rank_max);

    var result: u32 = 1;

    for (dims) |dim| {
        assert(dim > 0);

        result *= @intCast(dim);
    }

    assert(result > 0);

    return result;
}

const testing = std.testing;

test Source {
    var bytes: [6 * 4]u8 = undefined;

    for (0..6) |index| {
        const value: f32 = @floatFromInt(index);

        std.mem.writeInt(u32, bytes[index * 4 ..][0..4], @bitCast(value), .little);
    }

    const from: Source = .{ .bytes = &bytes, .count = 6 };
    const shape: Matrix.Shape = .{ .columns = 2, .rows = 3 };
    var storage: [2 * Matrix.size_of(shape) + 2]f32 = undefined;
    var region: Region = .of(&storage);
    const target = packed_matrix(&region, &from, shape, transposed_of(shape, 0));
    const reference = region.matrix(shape);
    const tail = slice(&region, &from, .{ .count = 2, .offset = 4 });

    reference.pack(&.{ 0, 3, 1, 4, 2, 5 });

    try testing.expectEqualSlices(f32, reference.values, target.values);
    try testing.expectEqualSlices(f32, &.{ 4, 5 }, tail);
    try testing.expectEqual(@as(u32, storage.len), region.used);
    try testing.expectEqual(@as(f32, 4), from.at(4));
    try testing.expectEqual(@as(u32, 60), element_count(&.{ 3, 4, 5 }));
}
