const std = @import("std");

const interface = @import("../interface.zig");
const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const descriptor_valid = interface.descriptor_valid;

const Shared = @This();

descriptor: interface.Descriptor,
memory: []align(page_bytes) u8,

pub const Error = error{SharedUnavailable};

pub const page_bytes = std.heap.page_size_min;

pub fn create(shared: *Shared, name: [:0]const u8, size: u64) Error!void {
    assert(name.len > 0);
    assert(size > 0);
    assert(size % page_bytes == 0);

    const descriptor = win32.CreateFileMappingW(
        win32.INVALID_HANDLE_VALUE,
        null,
        win32.PAGE_READWRITE,
        @intCast(size >> 32),
        @truncate(size),
        null,
    ) orelse return error.SharedUnavailable;

    errdefer sys.close(descriptor);

    try shared.map(descriptor, size);

    assert(shared.memory.len == size);
}

pub fn open(shared: *Shared, descriptor: interface.Descriptor, size: u64) Error!void {
    assert(descriptor_valid(descriptor));
    assert(size > 0);

    try shared.map(descriptor, size);

    assert(shared.descriptor == descriptor);
}

fn map(shared: *Shared, descriptor: interface.Descriptor, size: u64) Error!void {
    assert(descriptor_valid(descriptor));
    assert(size % page_bytes == 0);

    const length: usize = @intCast(size);

    const memory = win32.MapViewOfFile(
        descriptor,
        win32.FILE_MAP_ALL_ACCESS,
        0,
        0,
        length,
    ) orelse return error.SharedUnavailable;

    shared.descriptor = descriptor;
    shared.memory = memory[0..length];

    assert(shared.memory.len == size);
}

pub fn deinit(shared: *Shared) void {
    assert(descriptor_valid(shared.descriptor));
    assert(shared.memory.len > 0);

    const unmapped = win32.UnmapViewOfFile(shared.memory.ptr);

    assert(unmapped != win32.FALSE);

    sys.close(shared.descriptor);
    shared.* = undefined;
}

const testing = std.testing;

test "two views of one region see the same bytes" {
    var first: Shared = undefined;

    try first.create("rigby-test", 4 * page_bytes);
    defer first.deinit();

    const copy = try sys.duplicate(first.descriptor);
    var second: Shared = undefined;

    try second.open(copy, 4 * page_bytes);
    defer second.deinit();

    try testing.expectEqual(@as(u8, 0), second.memory[page_bytes + 7]);

    first.memory[page_bytes + 7] = 0x5A;

    try testing.expectEqual(@as(u8, 0x5A), second.memory[page_bytes + 7]);
    try testing.expect(first.memory.ptr != second.memory.ptr);
}
