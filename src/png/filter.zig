const std = @import("std");

const assert = std.debug.assert;

pub const Error = error{
    FilterInvalid,
};

pub const Rows = struct {
    count: u32,
    size: u32,
    step: u32,
};

const Kind = enum(u8) {
    none = 0,
    sub = 1,
    up = 2,
    average = 3,
    paeth = 4,
};

const Above = struct {
    previous: []const u8,
    step: u32,
};

const Corners = struct {
    corner: u8,
    left: u8,
    up: u8,
};

pub const step_max: u32 = 8;

pub fn reconstruct(data: []u8, rows: Rows) Error!void {
    assert(rows.step >= 1);
    assert(rows.step <= step_max);
    assert(data.len == @as(u64, rows.count) * (rows.size + 1));

    const stride = rows.size + 1;

    for (0..rows.count) |index| {
        const line = data[index * stride ..][0..stride];
        const kind = kind_of(line[0]) orelse return error.FilterInvalid;
        const current = line[1..];

        if (index == 0) {
            reconstruct_first(kind, current, rows.step);
        } else {
            const previous = data[(index - 1) * stride + 1 ..][0..rows.size];

            reconstruct_row(kind, current, &.{ .previous = previous, .step = rows.step });
        }
    }
}

fn kind_of(byte: u8) ?Kind {
    const kind: ?Kind = switch (byte) {
        0 => .none,
        1 => .sub,
        2 => .up,
        3 => .average,
        4 => .paeth,
        else => null,
    };

    if (kind) |known| assert(@backingInt(known) == byte);
    if (byte > @backingInt(Kind.paeth)) assert(kind == null);

    return kind;
}

fn reconstruct_first(kind: Kind, current: []u8, step: u32) void {
    assert(current.len >= 1);
    assert(step >= 1);
    assert(step <= step_max);

    switch (kind) {
        .none, .up => {},
        .sub, .paeth => reconstruct_sub(current, step),
        .average => {
            for (step..current.len) |index| {
                current[index] +%= current[index - step] >> 1;
            }
        },
    }
}

fn reconstruct_row(kind: Kind, current: []u8, above: *const Above) void {
    assert(above.previous.len == current.len);
    assert(above.step >= 1);

    const previous = above.previous;
    const step = above.step;

    switch (kind) {
        .none => {},
        .sub => reconstruct_sub(current, step),
        .up => {
            for (current, previous) |*value, up| value.* +%= up;
        },
        .average => {
            for (0..@min(step, current.len)) |index| current[index] +%= previous[index] >> 1;

            for (step..current.len) |index| {
                const sum = @as(u16, current[index - step]) + previous[index];

                current[index] +%= @intCast(sum >> 1);
            }
        },
        .paeth => {
            for (0..@min(step, current.len)) |index| current[index] +%= previous[index];

            for (step..current.len) |index| {
                const corners: Corners = .{
                    .corner = previous[index - step],
                    .left = current[index - step],
                    .up = previous[index],
                };

                current[index] +%= predictor(corners);
            }
        },
    }
}

fn reconstruct_sub(current: []u8, step: u32) void {
    assert(current.len >= 1);
    assert(step >= 1);
    assert(step <= step_max);

    for (step..current.len) |index| {
        current[index] +%= current[index - step];
    }
}

fn predictor(corners: Corners) u8 {
    comptime assert(@TypeOf(corners) == Corners);

    const estimate = @as(i16, corners.left) + corners.up - corners.corner;
    const distance_left = @abs(estimate - corners.left);
    const distance_up = @abs(estimate - corners.up);
    const distance_corner = @abs(estimate - corners.corner);
    const distance_min = @min(distance_left, distance_up, distance_corner);

    if (distance_left == distance_min) return corners.left;
    if (distance_up == distance_min) return corners.up;

    assert(distance_corner == distance_min);

    return corners.corner;
}

const testing = std.testing;

const Pair = struct {
    current: []const u8,
    previous: []const u8,
};

fn filter_forward(kind: Kind, pair: *const Pair, filtered: []u8) void {
    assert(pair.current.len == pair.previous.len);
    assert(filtered.len == pair.current.len);

    for (pair.current, pair.previous, 0..) |value, up, index| {
        const left: u8 = if (index >= 3) pair.current[index - 3] else 0;
        const corner: u8 = if (index >= 3) pair.previous[index - 3] else 0;
        const sum = @as(u16, left) + up;

        const prediction: u8 = switch (kind) {
            .none => 0,
            .sub => left,
            .up => up,
            .average => @intCast(sum >> 1),
            .paeth => predictor(.{ .corner = corner, .left = left, .up = up }),
        };

        filtered[index] = value -% prediction;
    }
}

test "every filter reconstructs what the forward filter removed" {
    var prng = std.Random.DefaultPrng.init(0x706e67);
    const random = prng.random();
    const zero: [12]u8 = @splat(0);

    for (std.enums.values(Kind)) |kind_first| {
        for (std.enums.values(Kind)) |kind_second| {
            var raw: [2][12]u8 = undefined;
            var data: [2 * 13]u8 = undefined;

            random.bytes(&raw[0]);
            random.bytes(&raw[1]);

            data[0] = @backingInt(kind_first);
            data[13] = @backingInt(kind_second);
            filter_forward(kind_first, &.{ .current = &raw[0], .previous = &zero }, data[1..13]);

            filter_forward(
                kind_second,
                &.{ .current = &raw[1], .previous = &raw[0] },
                data[14..26],
            );

            try reconstruct(&data, .{ .count = 2, .size = 12, .step = 3 });
            try testing.expectEqualSlices(u8, &raw[0], data[1..13]);
            try testing.expectEqualSlices(u8, &raw[1], data[14..26]);
        }
    }
}

test "the Paeth predictor picks the nearest neighbour with ties to the left" {
    try testing.expectEqual(@as(u8, 10), predictor(.{ .corner = 10, .left = 10, .up = 10 }));
    try testing.expectEqual(@as(u8, 30), predictor(.{ .corner = 10, .left = 20, .up = 30 }));
    try testing.expectEqual(@as(u8, 10), predictor(.{ .corner = 30, .left = 20, .up = 10 }));
    try testing.expectEqual(@as(u8, 20), predictor(.{ .corner = 5, .left = 20, .up = 10 }));
}

test "a filter byte above four is refused" {
    var data = [_]u8{ 5, 1, 2, 3 };
    const result = reconstruct(&data, .{ .count = 1, .size = 3, .step = 1 });

    try testing.expectError(error.FilterInvalid, result);
}
