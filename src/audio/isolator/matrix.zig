const std = @import("std");

const assert = std.debug.assert;

const Matrix = @This();

columns: u32,
rows: u32,
values: []f32,

pub const Input = struct {
    rows: u32,
    stride: u32,
    values: []const f32,
};

pub const Output = struct {
    stride: u32,
    values: []f32,
};

pub const Mode = enum(u8) {
    assign,
    accumulate,
};

pub const Product = struct {
    bias: ?[]const f32,
    mode: Mode,
};

pub const Panels = struct {
    count: u32,
    first: u32,
};

pub const Cell = struct {
    column: u32,
    row: u32,
};

pub const Shape = struct {
    columns: u32,
    rows: u32,
};

const Tile = struct {
    panel: u32,
    row: u32,
};

const Operands = struct {
    input: Input,
    output: Output,
    product: Product,
};

pub const panel_columns: u32 = 16;
const lane_count: u32 = 8;
const tile_rows_max: u32 = 6;
const Lane = @Vector(lane_count, f32);

comptime {
    assert(panel_columns == 2 * lane_count);
    assert(tile_rows_max >= 1);
}

pub fn panels_of(columns: u32) u32 {
    assert(columns > 0);
    assert(columns < std.math.maxInt(u32) - panel_columns);

    return @divFloor(columns + panel_columns - 1, panel_columns);
}

pub fn size_of(shape: Shape) u32 {
    assert(shape.rows > 0);
    assert(shape.columns > 0);

    return panels_of(shape.columns) * shape.rows * panel_columns;
}

pub fn of(values: []f32, shape: Shape) Matrix {
    assert(values.len == size_of(shape));
    assert(shape.rows > 0);

    return .{ .columns = shape.columns, .rows = shape.rows, .values = values };
}

pub fn set(matrix: *const Matrix, cell: Cell, value: f32) void {
    assert(cell.row < matrix.rows);
    assert(cell.column < matrix.columns);
    assert(!std.math.isNan(value));

    matrix.values[matrix.index_of(cell)] = value;
}

pub fn get(matrix: *const Matrix, cell: Cell) f32 {
    assert(cell.row < matrix.rows);
    assert(cell.column < matrix.columns);

    const result = matrix.values[matrix.index_of(cell)];

    assert(!std.math.isNan(result));

    return result;
}

fn index_of(matrix: *const Matrix, cell: Cell) u32 {
    assert(cell.row < matrix.rows);
    assert(cell.column < matrix.columns);

    const panel = @divFloor(cell.column, panel_columns);
    const lane = cell.column % panel_columns;
    const result = (panel * matrix.rows + cell.row) * panel_columns + lane;

    assert(result < matrix.values.len);

    return result;
}

pub fn pack(matrix: *const Matrix, source: []const f32) void {
    assert(source.len == matrix.rows * matrix.columns);
    assert(matrix.values.len == size_of(.{ .columns = matrix.columns, .rows = matrix.rows }));

    @memset(matrix.values, 0);

    for (0..matrix.rows) |row| {
        for (0..matrix.columns) |column| {
            const cell: Cell = .{ .column = @intCast(column), .row = @intCast(row) };

            matrix.set(cell, source[row * matrix.columns + column]);
        }
    }
}

pub fn pack_transposed(matrix: *const Matrix, source: []const f32) void {
    assert(source.len == matrix.rows * matrix.columns);
    assert(matrix.values.len == size_of(.{ .columns = matrix.columns, .rows = matrix.rows }));

    @memset(matrix.values, 0);

    for (0..matrix.columns) |column| {
        for (0..matrix.rows) |row| {
            const cell: Cell = .{ .column = @intCast(column), .row = @intCast(row) };

            matrix.set(cell, source[column * matrix.rows + row]);
        }
    }
}

pub fn multiply(
    matrix: *const Matrix,
    input: *const Input,
    output: *const Output,
    product: *const Product,
) void {
    assert(input.rows > 0);
    assert(matrix.columns > 0);
    assert(output.stride >= matrix.columns);

    if (product.bias) |bias| assert(bias.len == matrix.columns);

    const panels: Panels = .{ .count = panels_of(matrix.columns), .first = 0 };

    matrix.multiply_panels(input, output, product, panels);
}

pub fn multiply_panels(
    matrix: *const Matrix,
    input: *const Input,
    output: *const Output,
    product: *const Product,
    panels: Panels,
) void {
    assert(panels.count > 0);
    assert(panels.first + panels.count <= panels_of(matrix.columns));
    assert(input.stride > 0);
    assert(output.stride >= matrix.columns);
    assert(input.values.len >= (input.rows - 1) * input.stride + matrix.rows);
    assert(output.values.len >= (input.rows - 1) * output.stride + matrix.columns);

    if (product.bias) |bias| assert(bias.len == matrix.columns);

    const operands: Operands = .{ .input = input.*, .output = output.*, .product = product.* };
    const tiles = @divFloor(input.rows + tile_rows_max - 1, tile_rows_max);

    for (panels.first..panels.first + panels.count) |panel| {
        for (0..tiles) |tile_index| {
            const row: u32 = @intCast(tile_index * tile_rows_max);
            const tile: Tile = .{ .panel = @intCast(panel), .row = row };

            switch (@min(tile_rows_max, input.rows - row)) {
                inline 1...tile_rows_max => |rows| matrix.tile_run(rows, &operands, tile),
                else => unreachable,
            }
        }
    }
}

fn tile_run(matrix: *const Matrix, comptime rows: u32, operands: *const Operands, tile: Tile) void {
    comptime assert(rows >= 1);
    comptime assert(rows <= tile_rows_max);

    assert(tile.row + rows <= operands.input.rows);
    assert(tile.panel < panels_of(matrix.columns));

    const depth = matrix.rows;
    const panel_size = depth * panel_columns;
    const panel = matrix.values[tile.panel * panel_size ..][0..panel_size];
    const stride = operands.input.stride;
    var inputs: [rows][]const f32 = undefined;
    var sums: [rows][2]Lane = @splat(@splat(@splat(0)));

    inline for (&inputs, 0..) |*input, offset| {
        input.* = operands.input.values[(tile.row + offset) * stride ..][0..depth];
    }

    for (0..depth) |index| {
        const weights = panel[index * panel_columns ..][0..panel_columns];
        const low: Lane = weights[0..lane_count].*;
        const high: Lane = weights[lane_count..panel_columns].*;

        inline for (&sums, &inputs) |*sum, input| {
            const scale: Lane = @splat(input[index]);

            sum[0] = @mulAdd(Lane, scale, low, sum[0]);
            sum[1] = @mulAdd(Lane, scale, high, sum[1]);
        }
    }

    matrix.tile_store(rows, operands, tile, &sums);
}

fn tile_store(
    matrix: *const Matrix,
    comptime rows: u32,
    operands: *const Operands,
    tile: Tile,
    sums: *const [rows][2]Lane,
) void {
    comptime assert(rows >= 1);

    assert(tile.row + rows <= operands.input.rows);
    assert(tile.panel < panels_of(matrix.columns));

    const column_first = tile.panel * panel_columns;
    const valid = @min(panel_columns, matrix.columns - column_first);
    const output = operands.output;

    for (sums, 0..) |sum, offset| {
        const low: [lane_count]f32 = sum[0];
        const high: [lane_count]f32 = sum[1];
        const values: [panel_columns]f32 = low ++ high;
        const first = (tile.row + offset) * output.stride + column_first;
        const target = output.values[first..][0..valid];

        for (target, values[0..valid], 0..) |*element, value, lane| {
            const bias = if (operands.product.bias) |bias| bias[column_first + lane] else 0;
            const base = if (operands.product.mode == .accumulate) element.* else 0;

            element.* = base + value + bias;
        }
    }
}

const testing = std.testing;

test Matrix {
    const rows: u32 = 37;
    const columns: u32 = 21;
    const count: u32 = 13;
    var prng = std.Random.DefaultPrng.init(0x6d617472);
    const random = prng.random();
    var source: [rows * columns]f32 = undefined;
    var transposed: [rows * columns]f32 = undefined;
    var input: [count * rows]f32 = undefined;
    var bias: [columns]f32 = undefined;
    const shape: Shape = .{ .columns = columns, .rows = rows };
    var storage: [size_of(shape)]f32 = undefined;
    var storage_transposed: [size_of(shape)]f32 = undefined;

    for (&source) |*value| value.* = random.float(f32) - 0.5;
    for (&input) |*value| value.* = random.float(f32) - 0.5;
    for (&bias) |*value| value.* = random.float(f32);

    for (0..rows) |row| {
        for (0..columns) |column| transposed[column * rows + row] = source[row * columns + column];
    }

    const matrix: Matrix = .of(&storage, shape);
    const matrix_transposed: Matrix = .of(&storage_transposed, shape);

    matrix.pack(&source);
    matrix_transposed.pack_transposed(&transposed);

    try testing.expectEqualSlices(f32, &storage, &storage_transposed);

    var output: [count * columns]f32 = @splat(1);
    const operand: Input = .{ .rows = count, .stride = rows, .values = &input };
    const target: Output = .{ .stride = columns, .values = &output };

    matrix.multiply(&operand, &target, &.{ .bias = &bias, .mode = .accumulate });

    for (0..count) |row| {
        for (0..columns) |column| {
            var expected: f64 = 1 + bias[column];

            for (0..rows) |index| {
                expected += @as(f64, input[row * rows + index]) * source[index * columns + column];
            }

            try testing.expectApproxEqAbs(expected, output[row * columns + column], 1e-5);
        }
    }
}
