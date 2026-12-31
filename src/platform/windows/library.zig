const std = @import("std");

const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;

const Library = @This();

module: win32.HMODULE,

pub const Error = error{LibraryMissing};

const name_length_max: u32 = 64;

pub fn open(name: []const u8) Error!Library {
    assert(name.len > 0);
    assert(name.len <= name_length_max);
    assert(std.mem.findAny(u8, name, "/\\") == null);

    var buffer: sys.PathWide = undefined;
    const wide = sys.path_wide(&buffer, name) catch return error.LibraryMissing;
    const flags = win32.LOAD_LIBRARY_SEARCH_SYSTEM32;
    const module = win32.LoadLibraryExW(wide.ptr, null, flags) orelse return error.LibraryMissing;

    return .{ .module = module };
}

pub fn close(library: *Library) void {
    const freed = win32.FreeLibrary(library.module);

    assert(freed != win32.FALSE);

    library.* = undefined;
}

pub fn lookup(library: *Library, comptime Symbol: type, name: [:0]const u8) ?Symbol {
    comptime assert(@typeInfo(Symbol) == .pointer);

    assert(name.len > 0);

    const address = win32.GetProcAddress(library.module, name.ptr) orelse return null;

    return @ptrCast(@alignCast(address));
}

pub fn table(library: *Library, comptime Table: type) ?Table {
    const fields = @typeInfo(Table).@"struct".field_names;

    comptime assert(fields.len > 0);
    comptime assert(fields.len == @typeInfo(@TypeOf(Table.symbols)).@"struct".field_names.len);

    var result: Table = undefined;

    inline for (fields) |field| {
        const symbol = library.lookup(@FieldType(Table, field), @field(Table.symbols, field));

        @field(result, field) = symbol orelse return null;
    }

    return result;
}

const testing = std.testing;

test "a system library gives its functions, and neither a wrong name nor a wrong file does" {
    var library = try open("kernel32.dll");
    defer library.close();

    const Function = *const fn () callconv(.winapi) u32;
    const identify = library.lookup(Function, "GetCurrentProcessId");

    try testing.expect(identify != null);
    try testing.expect(identify.?() > 0);
    try testing.expect(library.lookup(Function, "NoSuchFunction") == null);
    try testing.expectError(error.LibraryMissing, open("rigby-missing.dll"));
}

test "a table is filled only when the library has all of its functions" {
    const Function = *const fn () callconv(.winapi) u32;

    const Whole = struct {
        process: Function,
        thread: Function,

        const symbols = .{ .process = "GetCurrentProcessId", .thread = "GetCurrentThreadId" };
    };

    const Broken = struct {
        process: Function,
        thread: Function,

        const symbols = .{ .process = "GetCurrentProcessId", .thread = "NoSuchFunction" };
    };

    var library = try open("kernel32.dll");
    defer library.close();

    const whole = library.table(Whole) orelse return error.TestUnexpectedResult;

    try testing.expect(whole.process() > 0);
    try testing.expect(whole.thread() > 0);
    try testing.expect(library.table(Broken) == null);
}
