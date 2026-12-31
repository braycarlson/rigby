const std = @import("std");

const assert = std.debug.assert;

pub const Layout = struct {
    anchors_per_cell: [heads_per_kind]u32,
    coordinates: u32,
    extent: u32,
    strides: [heads_per_kind]u32,
};

pub const heads_per_kind: u32 = 2;

pub fn AnchorsType(comptime layout: Layout) type {
    comptime assert(layout.coordinates >= 4);
    comptime assert(layout.strides[0] < layout.strides[1]);

    return struct {
        pub const Outputs = struct {
            classifiers: [heads_per_kind][]const f32,
            regressors: [heads_per_kind][]const f32,
        };

        pub const Anchor = struct {
            cell: u32,
            head: u32,
            slot: u32,

            pub fn of(index: u32) Anchor {
                assert(index < anchor_count);
                assert(layout.anchors_per_cell[0] > 0);

                const count_first = cells_of(0) * layout.anchors_per_cell[0];
                const head: u32 = if (index < count_first) 0 else 1;
                const local = if (head == 0) index else index - count_first;

                const anchor: Anchor = .{
                    .cell = @divFloor(local, layout.anchors_per_cell[head]),
                    .head = head,
                    .slot = local % layout.anchors_per_cell[head],
                };

                assert(anchor.cell < cells_of(head));

                return anchor;
            }
        };

        pub const Request = struct {
            coordinate: u32,
            index: u32,
        };

        pub const anchor_count: u32 = count: {
            var cells: u32 = 0;

            for (layout.strides, layout.anchors_per_cell) |stride, count| {
                const side = @divExact(layout.extent, stride);

                cells += side * side * count;
            }

            break :count cells;
        };

        pub const anchors_per_cell = layout.anchors_per_cell;
        pub const coordinates = layout.coordinates;
        pub const extent = layout.extent;
        pub const strides = layout.strides;

        pub fn cells_of(head: u32) u32 {
            assert(head < heads_per_kind);
            assert(layout.extent % layout.strides[head] == 0);

            const side = @divExact(layout.extent, layout.strides[head]);
            const cells = side * side;

            assert(cells > 0);

            return cells;
        }

        pub fn score(values: *const Outputs, index: u32) f32 {
            assert(index < anchor_count);
            assert(values.classifiers[0].len > 0);

            const anchor = Anchor.of(index);
            const cells = cells_of(anchor.head);
            const result = values.classifiers[anchor.head][anchor.slot * cells + anchor.cell];

            assert(!std.math.isNan(result));

            return result;
        }

        pub fn coordinate(values: *const Outputs, request: Request) f32 {
            assert(request.index < anchor_count);
            assert(request.coordinate < layout.coordinates);

            const anchor = Anchor.of(request.index);
            const cells = cells_of(anchor.head);
            const plane = anchor.slot * layout.coordinates + request.coordinate;
            const result = values.regressors[anchor.head][plane * cells + anchor.cell];

            assert(!std.math.isNan(result));

            return result;
        }
    };
}

const testing = std.testing;

test AnchorsType {
    const Anchors = AnchorsType(.{
        .anchors_per_cell = .{ 2, 6 },
        .coordinates = 18,
        .extent = 192,
        .strides = .{ 8, 16 },
    });

    const Anchor = Anchors.Anchor;

    try testing.expectEqual(@as(u32, 2016), Anchors.anchor_count);
    try testing.expectEqual(@as(u32, 576), Anchors.cells_of(0));
    try testing.expectEqual(Anchor{ .cell = 575, .head = 0, .slot = 1 }, Anchor.of(1151));
    try testing.expectEqual(Anchor{ .cell = 0, .head = 1, .slot = 5 }, Anchor.of(1157));
    try testing.expectEqual(Anchor{ .cell = 143, .head = 1, .slot = 5 }, Anchor.of(2015));
}
