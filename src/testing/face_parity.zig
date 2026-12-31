const std = @import("std");

const engine = @import("../engine.zig");
const Face = @import("../face.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const testing = std.testing;

pub const Case = struct {
    input: []const u8,
    reference: []const u8,
};

pub const detector: Case = .{
    .input = @embedFile("../engine/fixtures/astronaut_128x128.rgb"),
    .reference = @embedFile("../engine/fixtures/blazeface_outputs.f16"),
};

pub const mesh: Case = .{
    .input = @embedFile("../engine/fixtures/face_256x256.rgb"),
    .reference = @embedFile("../engine/fixtures/mesh_outputs.f16"),
};

pub const blendshapes: Case = .{
    .input = mesh.reference,
    .reference = @embedFile("../engine/fixtures/blendshapes_outputs.f16"),
};

pub const bundle_path = "models/face_landmarker.task";
pub const model_bytes_max: u32 = 8 << 20;
pub const tolerance: f32 = 1e-3;

pub fn networks_create(allocator: Allocator, parts: u32) !*Face.Networks {
    assert(parts >= 1);
    assert(model_bytes_max > 0);

    const bundle = try model_read(allocator, bundle_path);
    defer allocator.free(bundle);

    const networks = try allocator.create(Face.Networks);
    errdefer allocator.destroy(networks);

    const options: Face.Networks.Options = .{
        .io = testing.io,
        .models = try models_of(bundle),
        .parts = parts,
    };

    try networks.init(allocator, &options);

    return networks;
}

pub fn networks_destroy(networks: *Face.Networks, allocator: Allocator) void {
    assert(networks.network.operations.count > 0);
    assert(networks.network.weights_used > 0);

    networks.deinit(allocator);
    allocator.destroy(networks);
}

pub fn detector_compare(outputs: *const engine.Detector.Outputs) Comparison {
    assert(outputs.classifiers[0].len > 0);
    assert(detector.reference.len == engine.Detector.anchor_count * 17 * 2);

    const count = engine.Detector.anchor_count;
    var comparison: Comparison = .{ .difference_max = 0, .excess_max = -1 };

    for (0..count) |anchor| {
        const index: u32 = @intCast(anchor);

        for (0..engine.Detector.coordinates) |coordinate| {
            const request: engine.Detector.Request = .{
                .coordinate = @intCast(coordinate),
                .index = index,
            };

            const expected = reference_value(&detector, index * 16 + request.coordinate);

            compare(&comparison, engine.Detector.coordinate(outputs, request), expected);
        }

        const expected = reference_value(&detector, count * 16 + index);

        compare(&comparison, engine.Detector.score(outputs, index), expected);
    }

    return comparison;
}

pub fn mesh_compare(landmarks: *const Face.Networks.Landmarks) Comparison {
    assert(landmarks.coordinates.len == engine.Mesh.landmark_count * 3);
    assert(mesh.reference.len == (landmarks.coordinates.len + 2) * 2);

    const count: u32 = @intCast(landmarks.coordinates.len);
    var comparison: Comparison = .{ .difference_max = 0, .excess_max = -1 };

    for (landmarks.coordinates, 0..) |value, index| {
        compare(&comparison, value, reference_value(&mesh, @intCast(index)));
    }

    compare(&comparison, landmarks.presence, reference_value(&mesh, count));
    compare(&comparison, landmarks.tongue, reference_value(&mesh, count + 1));

    return comparison;
}

pub fn blendshapes_compare(scores: *const engine.Blendshapes.Scores) Comparison {
    assert(blendshapes.reference.len == engine.Blendshapes.shape_count * 2);
    assert(scores.values.len == engine.Blendshapes.shape_count);

    var comparison: Comparison = .{ .difference_max = 0, .excess_max = -1 };

    for (scores.values, 0..) |value, index| {
        compare(&comparison, value, reference_value(&blendshapes, @intCast(index)));
    }

    return comparison;
}

pub fn mesh_landmarks() Face.landmarks.Landmarks {
    assert(mesh.reference.len == (Face.landmarks.count * 3 + 2) * 2);
    assert(Face.landmarks.count == engine.Mesh.landmark_count);

    var result: Face.landmarks.Landmarks = undefined;

    for (&result.points, &result.depths, 0..) |*point, *depth, index| {
        const first: u32 = @intCast(index * 3);

        point.* = .{ reference_value(&mesh, first), reference_value(&mesh, first + 1) };
        depth.* = reference_value(&mesh, first + 2);
    }

    return result;
}

pub fn face_create(allocator: Allocator, extent_max: Face.frame.Extent) !*Face {
    assert(extent_max.width % 2 == 0);
    assert(model_bytes_max > 0);

    const bundle = try model_read(allocator, bundle_path);
    defer allocator.free(bundle);

    const face = try allocator.create(Face);
    errdefer allocator.destroy(face);

    try face.init(allocator, .{
        .extent_max = extent_max,
        .io = testing.io,
        .models = try models_of(bundle),
    });

    return face;
}

pub fn face_destroy(face: *Face, allocator: Allocator) void {
    assert(face.working.len == face.extent_max.bytes());
    assert(face.extent_max.width > 0);

    face.deinit(allocator);
    allocator.destroy(face);
}

fn models_of(bundle: []const u8) engine.zip.Error!Face.Networks.Models {
    assert(bundle.len > 0);
    assert(bundle.len <= model_bytes_max);

    const archive: engine.zip.Archive = try .init(bundle);

    const result: Face.Networks.Models = .{
        .blendshapes = try archive.member(engine.Blendshapes.model_name),
        .detector = try archive.member(engine.Detector.model_name),
        .mesh = try archive.member(engine.Mesh.model_name),
    };

    assert(result.detector.len > 0);

    return result;
}

pub fn model_read(allocator: Allocator, path: []const u8) ![]u8 {
    assert(path.len > 0);
    assert(model_bytes_max > 0);

    const directory = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(model_bytes_max);

    const model = directory.readFileAlloc(testing.io, path, allocator, limit) catch |err| {
        std.log.err("the parity tests read {s}; run `just models` to download it", .{path});

        return err;
    };

    assert(model.len > 0);

    return model;
}

pub const Scale = struct {
    offset: f32,
    divisor: f32,
};

pub fn input_write(target: []f32, bytes: []const u8, scale: Scale) void {
    assert(target.len == bytes.len);
    assert(scale.divisor > 0);

    for (target, bytes) |*value, byte| {
        const level: f32 = @floatFromInt(byte);

        value.* = level / scale.divisor - scale.offset;
    }
}

pub const Comparison = struct {
    difference_max: f32,
    excess_max: f32,
};

pub fn reference_value(case: *const Case, index: u32) f16 {
    assert(index * 2 + 2 <= case.reference.len);
    assert(case.reference.len % 2 == 0);

    const bits = std.mem.readInt(u16, case.reference[index * 2 ..][0..2], .little);
    const value: f16 = @bitCast(bits);

    assert(std.math.isFinite(value));

    return value;
}

pub fn rounding_of(value: f16) f32 {
    assert(std.math.isFinite(value));

    const bits: u16 = @bitCast(value);
    const exponent: i32 = @intCast((bits >> 10) & 0x1f);
    const normalized: i32 = @max(exponent, 1);
    const unit = std.math.ldexp(@as(f32, 1), normalized - 25);

    assert(unit > 0);

    return unit * 0.5;
}

pub fn compare(comparison: *Comparison, actual: f32, expected: f16) void {
    assert(std.math.isFinite(actual));
    assert(std.math.isFinite(expected));

    const difference = @abs(actual - @as(f32, expected));
    const allowed = rounding_of(expected) + tolerance;

    comparison.difference_max = @max(comparison.difference_max, difference);
    comparison.excess_max = @max(comparison.excess_max, difference - allowed);
}

pub fn expect(comparison: *const Comparison) !void {
    assert(comparison.difference_max >= 0);
    assert(!std.math.isNan(comparison.excess_max));

    if (comparison.excess_max > 0) {
        std.log.err(
            "largest difference {e}, {e} past the reference rounding and tolerance",
            .{ comparison.difference_max, comparison.excess_max },
        );
    }

    try testing.expect(comparison.excess_max <= 0);
}

test "the rounding of a half is half of its unit in the last place" {
    try testing.expectEqual(@as(f32, 0.0625), rounding_of(160));
    try testing.expectEqual(@as(f32, 0.5 / 1024.0), rounding_of(1));
    try testing.expectEqual(@as(f32, 0.5 / 1024.0), rounding_of(-1.5));
    try testing.expectEqual(std.math.ldexp(@as(f32, 1), -25), rounding_of(0));
}

pub const Placement = struct {
    extent: Face.frame.Extent,
    origin: [2]u32,
    side: u32,
};

pub const Picture = struct {
    planes: []const u8,
    side: u32,
};

pub fn scene_write(target: []u8, placement: Placement) void {
    assert(target.len == placement.extent.bytes());
    assert(mesh.input.len == 3 * engine.Mesh.extent * engine.Mesh.extent);

    picture_write(target, placement, &.{ .planes = mesh.input, .side = engine.Mesh.extent });
}

pub fn picture_write(target: []u8, placement: Placement, picture: *const Picture) void {
    assert(target.len == placement.extent.bytes());
    assert(placement.side > 0);
    assert(picture.planes.len == 3 * picture.side * picture.side);

    const extent = placement.extent;
    const crop = picture.side;
    const area = crop * crop;

    for (0..extent.height) |row| {
        for (0..@divExact(extent.width, 2)) |pair| {
            var colors: [2][3]f32 = undefined;

            for (&colors, 0..) |*color, half| {
                const column = pair * 2 + half;
                const inside_column = column >= placement.origin[0];
                const inside_row = row >= placement.origin[1];
                const right = column < placement.origin[0] + placement.side;
                const below = row < placement.origin[1] + placement.side;

                color.* = .{ 0.45, 0.45, 0.45 };

                if (!inside_column) continue;
                if (!inside_row) continue;
                if (!right) continue;
                if (!below) continue;

                const offset_column = (column - placement.origin[0]) * crop;
                const offset_row = (row - placement.origin[1]) * crop;
                const source_column = @divFloor(offset_column, placement.side);
                const source_row = @divFloor(offset_row, placement.side);
                const index = source_row * crop + source_column;

                for (color, 0..) |*channel, plane| {
                    const level: f32 = @floatFromInt(picture.planes[plane * area + index]);

                    channel.* = level / 255;
                }
            }

            const offset = (row * extent.width + pair * 2) * 2;

            target[offset..][0..4].* = engine.cpu.pack(&.{ .left = colors[0], .right = colors[1] });
        }
    }
}
