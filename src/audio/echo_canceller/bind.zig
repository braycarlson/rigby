const std = @import("std");

const engine = @import("../../engine.zig");

const assert = std.debug.assert;
const gguf = engine.gguf;

pub const Error = gguf.Error || error{ModelMismatch};

pub fn tensor(
    file: *const gguf.File,
    name: []const u8,
    dimensions: []const u64,
    target: []f32,
) Error!void {
    assert(name.len > 0);
    assert(dimensions.len > 0);
    assert(dimensions.len <= gguf.rank_max);

    const found = try file.tensor(name);

    if (found.rank != dimensions.len) return error.ModelMismatch;
    if (!std.mem.eql(u64, found.dimensions[0..found.rank], dimensions)) return error.ModelMismatch;
    if (found.values.len != target.len) return error.ModelMismatch;

    for (target, found.values) |*value, stored| value.* = stored;

    assert(target.len == found.values.len);
}

pub fn vector(file: *const gguf.File, name: []const u8, target: []f32) Error!void {
    assert(name.len > 0);
    assert(target.len > 0);

    const dimensions = [_]u64{target.len};

    try tensor(file, name, &dimensions, target);
}

const testing = std.testing;

test tensor {
    const file: gguf.File = try .init(@embedFile("../../engine/fixtures/tensors.gguf"));
    var matrix: [6]f32 = undefined;
    var vector_values: [3]f32 = undefined;

    try tensor(&file, "matrix", &.{ 3, 2 }, &matrix);
    try vector(&file, "vector", &vector_values);

    try testing.expectEqual(@as(f32, 4), matrix[4]);
    try testing.expectEqual(@as(f32, 3), vector_values[2]);
    try testing.expectError(error.ModelMismatch, tensor(&file, "matrix", &.{ 2, 3 }, &matrix));
    try testing.expectError(error.ModelMismatch, vector(&file, "vector", matrix[0..2]));
    try testing.expectError(error.TensorMissing, vector(&file, "absent", &vector_values));
}
