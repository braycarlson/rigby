const std = @import("std");

const assert = std.debug.assert;

const Library = @This();

library: std.DynLib,

pub const Error = error{LibraryMissing};

const name_length_max: u32 = 64;

pub fn open(name: []const u8) Error!Library {
    assert(name.len > 0);
    assert(name.len <= name_length_max);
    assert(std.mem.findScalar(u8, name, '/') == null);

    return .{ .library = std.DynLib.open(name) catch return error.LibraryMissing };
}

pub fn close(library: *Library) void {
    library.library.close();
    library.* = undefined;
}

pub fn lookup(library: *Library, comptime Symbol: type, name: [:0]const u8) ?Symbol {
    comptime assert(@typeInfo(Symbol) == .pointer);

    assert(name.len > 0);
    assert(name.len <= name_length_max);

    return library.library.lookup(Symbol, name);
}
