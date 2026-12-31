const std = @import("std");

const engine = @import("../../engine.zig");

const Matrix = @import("matrix.zig");

const assert = std.debug.assert;
const cpu = engine.cpu;
const Workers = engine.Workers;

const Pool = @This();

scratch: []f32,
workers: ?*Workers,

pub const Job = struct {
    context: *const anyopaque,
    count: u32,
    run: Workers.Run,
};

pub const Product = struct {
    input: Matrix.Input,
    matrix: *const Matrix,
    output: Matrix.Output,
    product: Matrix.Product,
};

pub const scratch_floats: u32 = 128 * 1024;
const product_chunk_panels: u32 = 4;

pub fn run(pool: *const Pool, job: Job) void {
    assert(job.count > 0);
    assert(job.count <= Workers.chunks_max);

    if (pool.workers) |workers| {
        workers.run(
            &.{ .chunks = .{ .context = job.context, .count = job.count, .run = job.run } },
        );

        return;
    }

    assert(pool.scratch.len == scratch_floats);

    for (0..job.count) |index| {
        const part: cpu.Part = .{ .count = job.count, .index = @intCast(index) };

        job.run(job.context, .{ .band = pool.scratch, .part = part, .samples = &.{} });
    }
}

pub fn multiply(pool: *const Pool, product: *const Product) void {
    assert(product.input.rows > 0);
    assert(product.matrix.columns > 0);

    const panels = Matrix.panels_of(product.matrix.columns);
    const count = @divFloor(panels + product_chunk_panels - 1, product_chunk_panels);

    pool.run(.{ .context = product, .count = count, .run = product_run });
}

fn product_run(context: *const anyopaque, scratch: cpu.Scratch) void {
    assert(scratch.part.index < scratch.part.count);
    assert(scratch.part.count > 0);

    const product: *const Product = @ptrCast(@alignCast(context));
    const panels = Matrix.panels_of(product.matrix.columns);
    const first = scratch.part.index * product_chunk_panels;
    const count = @min(product_chunk_panels, panels - first);
    const range: Matrix.Panels = .{ .count = count, .first = first };

    product.matrix.multiply_panels(&product.input, &product.output, &product.product, range);
}

pub fn scratch_of(scratch: cpu.Scratch) []f32 {
    assert(scratch.band.len >= scratch_floats);
    assert(scratch.part.index < scratch.part.count);

    return scratch.band[0..scratch_floats];
}

const testing = std.testing;

test Pool {
    const shape: Matrix.Shape = .{ .columns = 40, .rows = 3 };
    var storage: [Matrix.size_of(shape)]f32 = undefined;
    var source: [3 * 40]f32 = undefined;
    var input = [_]f32{ 1, 2, 3, 4, 5, 6 };
    var output: [2 * 40]f32 = undefined;

    const scratch = try testing.allocator.alloc(f32, scratch_floats);
    defer testing.allocator.free(scratch);

    for (&source, 0..) |*value, index| value.* = @floatFromInt(index % 7);

    const matrix: Matrix = .of(&storage, shape);

    matrix.pack(&source);

    const pool: Pool = .{ .scratch = scratch, .workers = null };

    const product: Product = .{
        .input = .{ .rows = 2, .stride = 3, .values = &input },
        .matrix = &matrix,
        .output = .{ .stride = 40, .values = &output },
        .product = .{ .bias = null, .mode = .assign },
    };

    pool.multiply(&product);

    const expected = 4 * source[39] + 5 * source[79] + 6 * source[119];

    try testing.expectEqual(expected, output[79]);
}
