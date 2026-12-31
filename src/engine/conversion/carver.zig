const std = @import("std");

const program = @import("../program.zig");

const Region = program.Region;
const assert = std.debug.assert;

const Carver = @This();

offset: u32,

pub const Sequence = struct {
    channels: u32,
    width: u32,
};

pub const Plane = struct {
    channels: u32,
    height: u32,
    width: u32,
};

pub fn take(carver: *Carver, sequence: Sequence) Region {
    assert(sequence.channels > 0);
    assert(sequence.width > 0);

    return carver.take_plane(.{
        .channels = sequence.channels,
        .height = 1,
        .width = sequence.width,
    });
}

pub fn take_plane(carver: *Carver, plane: Plane) Region {
    assert(plane.channels > 0);
    assert(plane.height > 0);
    assert(plane.width > 0);

    const region: Region = .{
        .channels = plane.channels,
        .height = plane.height,
        .offset = carver.offset,
        .width = plane.width,
    };

    carver.offset += region.size();

    assert(carver.offset > region.offset);

    return region;
}

pub fn view(scratch: Region, sequence: Sequence) Region {
    assert(sequence.channels > 0);
    assert(sequence.channels * sequence.width <= scratch.size());

    const result: Region = .{
        .channels = sequence.channels,
        .height = 1,
        .offset = scratch.offset,
        .width = sequence.width,
    };

    assert(result.offset + result.size() <= scratch.offset + scratch.size());

    return result;
}
