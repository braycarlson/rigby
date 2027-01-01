const std = @import("std");

const sys = @import("sys.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;

pub const Error = error{ObjectUnavailable};

pub const Opened = struct {
    descriptor: sys.Descriptor,
    existed: bool,
};

pub const Section = struct {
    descriptor: sys.Descriptor,
    memory: Memory,

    pub fn close(section: *const Section) void {
        assert(section.memory.len > 0);
        assert(section.memory.len % page_bytes == 0);

        const unmapped = win32.UnmapViewOfFile(section.memory.ptr);

        assert(unmapped != win32.FALSE);

        sys.close(section.descriptor);
    }

    fn map(descriptor: sys.Descriptor, size: u32) Error!Memory {
        assert(size > 0);
        assert(size % page_bytes == 0);

        const memory = win32.MapViewOfFile(
            descriptor,
            win32.FILE_MAP_READ | win32.FILE_MAP_WRITE,
            0,
            0,
            size,
        ) orelse return error.ObjectUnavailable;

        return memory[0..size];
    }
};

const Access = struct {
    attributes: win32.SECURITY_ATTRIBUTES,

    fn init(access: *Access) Error!void {
        comptime assert(@sizeOf(Access) == @sizeOf(win32.SECURITY_ATTRIBUTES));

        access.attributes = .{
            .nLength = @sizeOf(win32.SECURITY_ATTRIBUTES),
            .lpSecurityDescriptor = null,
            .bInheritHandle = win32.FALSE,
        };

        const converted = win32.ConvertStringSecurityDescriptorToSecurityDescriptorW(
            wide(rights).ptr,
            win32.SDDL_REVISION_1,
            &access.attributes.lpSecurityDescriptor,
            null,
        );

        if (converted == win32.FALSE) return error.ObjectUnavailable;

        assert(access.attributes.lpSecurityDescriptor != null);
    }

    fn deinit(access: *Access) void {
        assert(access.attributes.lpSecurityDescriptor != null);

        const left = win32.LocalFree(access.attributes.lpSecurityDescriptor);

        assert(left == null);

        access.* = undefined;
    }
};

const Memory = []align(page_bytes) u8;

pub const name_length_max: u32 = 259;
pub const page_bytes = std.heap.page_size_min;
pub const prefix = "Global\\rigby-";
const rights = "D:(A;;GA;;;SY)(A;;GA;;;LS)(A;;GA;;;IU)";

comptime {
    assert(name_length_max > prefix.len);
    assert(page_bytes > 0);
}

pub fn event_create(name: [:0]const u16, reset: sys.Reset) Error!Opened {
    assert(name_valid(name));

    var access: Access = undefined;

    try access.init();
    defer access.deinit();

    const manual = if (reset == .manual) win32.TRUE else win32.FALSE;

    const descriptor = win32.CreateEventW(
        &access.attributes,
        manual,
        win32.FALSE,
        name.ptr,
    ) orelse return error.ObjectUnavailable;

    const existed = win32.GetLastError() == win32.ERROR_ALREADY_EXISTS;

    return .{ .descriptor = descriptor, .existed = existed };
}

pub fn event_exists(name: [:0]const u16) bool {
    assert(name_valid(name));

    const descriptor = win32.OpenEventW(win32.SYNCHRONIZE, win32.FALSE, name.ptr) orelse {
        return false;
    };

    sys.close(descriptor);

    return true;
}

pub fn section_create(name: [:0]const u16, size: u32) Error!Section {
    assert(name_valid(name));
    assert(size % page_bytes == 0);

    var access: Access = undefined;

    try access.init();
    defer access.deinit();

    const descriptor = win32.CreateFileMappingW(
        win32.INVALID_HANDLE_VALUE,
        &access.attributes,
        win32.PAGE_READWRITE,
        0,
        size,
        name.ptr,
    ) orelse return error.ObjectUnavailable;

    errdefer sys.close(descriptor);

    return .{ .descriptor = descriptor, .memory = try Section.map(descriptor, size) };
}

pub fn section_open(name: [:0]const u16, size: u32) ?Section {
    assert(name_valid(name));
    assert(size % page_bytes == 0);

    const descriptor = win32.OpenFileMappingW(
        win32.FILE_MAP_READ | win32.FILE_MAP_WRITE,
        win32.FALSE,
        name.ptr,
    ) orelse return null;

    const memory = Section.map(descriptor, size) catch |err| switch (err) {
        error.ObjectUnavailable => {
            sys.close(descriptor);

            return null;
        },
    };

    return .{ .descriptor = descriptor, .memory = memory };
}

pub fn wide(comptime text: []const u8) [:0]const u16 {
    comptime assert(text.len > 0);
    comptime assert(text.len <= name_length_max);

    return std.unicode.utf8ToUtf16LeStringLiteral(text);
}

fn name_valid(name: [:0]const u16) bool {
    if (name.len <= prefix.len) return false;
    if (name.len > name_length_max) return false;

    return std.mem.startsWith(u16, name, wide(prefix));
}

const testing = std.testing;

test "an event is found by its name for as long as someone holds it" {
    const name = wide(prefix ++ "test-event");

    try testing.expect(!event_exists(name));

    const first = try event_create(name, .manual);
    const second = try event_create(name, .manual);

    try testing.expect(!first.existed);
    try testing.expect(second.existed);

    sys.event_signal(first.descriptor);

    try testing.expect(sys.ready(second.descriptor));

    sys.close(first.descriptor);

    try testing.expect(event_exists(name));

    sys.close(second.descriptor);

    try testing.expect(!event_exists(name));
}
