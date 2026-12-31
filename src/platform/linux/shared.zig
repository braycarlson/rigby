const std = @import("std");

const interface = @import("../interface.zig");

const assert = std.debug.assert;
const linux = std.os.linux;

const Shared = @This();

descriptor: interface.Descriptor,
memory: []align(page_bytes) u8,

pub const Error = error{SharedUnavailable};

pub const page_bytes = std.heap.page_size_min;

pub fn create(shared: *Shared, name: [:0]const u8, size: u64) Error!void {
    assert(name.len > 0);
    assert(size > 0);
    assert(size % page_bytes == 0);

    const raw = linux.memfd_create(name, linux.MFD.CLOEXEC);

    if (linux.errno(raw) != .SUCCESS) return error.SharedUnavailable;

    const descriptor: interface.Descriptor = @intCast(raw);
    errdefer _ = linux.close(descriptor);

    if (linux.errno(linux.ftruncate(descriptor, @intCast(size))) != .SUCCESS) {
        return error.SharedUnavailable;
    }

    try shared.map(descriptor, size);

    assert(shared.memory.len == size);
}

pub fn open(shared: *Shared, descriptor: interface.Descriptor, size: u64) Error!void {
    assert(descriptor >= 0);
    assert(size > 0);

    try shared.map(descriptor, size);

    assert(shared.descriptor == descriptor);
}

fn map(shared: *Shared, descriptor: interface.Descriptor, size: u64) Error!void {
    assert(descriptor >= 0);
    assert(size % page_bytes == 0);

    const protection: std.posix.PROT = .{ .READ = true, .WRITE = true };
    const flags: std.posix.MAP = .{ .TYPE = .SHARED };

    const memory = std.posix.mmap(null, @intCast(size), protection, flags, descriptor, 0) catch {
        return error.SharedUnavailable;
    };

    shared.descriptor = descriptor;
    shared.memory = memory;

    assert(shared.memory.len == size);
}

pub fn deinit(shared: *Shared) void {
    assert(shared.descriptor >= 0);
    assert(shared.memory.len > 0);

    std.posix.munmap(shared.memory);
    _ = linux.close(shared.descriptor);
    shared.descriptor = -1;
}
