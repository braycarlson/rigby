const std = @import("std");

const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Carver = @This();

offset: u32,

pub const Flow = struct {
    input: Region,
    output: Region,
};

pub const Projection = struct {
    input: Region,
    output: Region,
    parameters: Parameters,
};

pub const Space = struct {
    channels: u32,
    depth: u32,
    pad: u32,
    region: Region,

    pub fn interior(space: *const Space) Region {
        assert(space.region.channels == (space.depth + 2 * space.pad) * space.channels);
        assert(space.depth > 0);

        return space.region.slice(.{
            .count = space.depth * space.channels,
            .first = space.pad * space.channels,
        });
    }

    pub fn window(space: *const Space, kernel: u32) program.VolumeSegment {
        assert(kernel % 2 == 1);
        assert(@divFloor(kernel, 2) <= space.pad);

        const start = (space.pad - @divFloor(kernel, 2)) * space.channels;

        return .{
            .region = space.region.slice(.{ .count = kernel * space.channels, .first = start }),
            .step = space.channels * space.region.plane_size(),
        };
    }

    pub fn first(space: *const Space) Region {
        assert(space.depth > 0);
        assert(space.channels > 0);

        const channel_first = space.pad * space.channels;

        return space.region.slice(.{ .count = space.channels, .first = channel_first });
    }

    pub fn step(space: *const Space) u32 {
        assert(space.channels > 0);
        assert(space.region.plane_size() > 0);

        return space.channels * space.region.plane_size();
    }
};

pub const Shape = struct {
    channels: u32,
    side: u32,
};

pub const Box = struct {
    channels: u32,
    depth: u32,
    pad: u32,
    side: u32,
};

pub fn take(carver: *Carver, shape: Shape) Region {
    assert(shape.channels > 0);
    assert(shape.side > 0);

    const region: Region = .{
        .channels = shape.channels,
        .height = shape.side,
        .offset = carver.offset,
        .width = shape.side,
    };

    carver.offset += region.size();

    assert(carver.offset > region.offset);

    return region;
}

pub fn volume(carver: *Carver, box: Box) Space {
    assert(box.channels > 0);
    assert(box.depth > 1);

    const total = (box.depth + 2 * box.pad) * box.channels;

    return .{
        .channels = box.channels,
        .depth = box.depth,
        .pad = box.pad,
        .region = carver.take(.{ .channels = total, .side = box.side }),
    };
}
