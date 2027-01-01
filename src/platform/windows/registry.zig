const std = @import("std");

const win32 = @import("win32.zig");

const assert = std.debug.assert;
const literal = std.unicode.utf8ToUtf16LeStringLiteral;

pub const Error = error{RegistryRefused};

pub const Data = union(enum) {
    number: u32,
    text: [:0]const u16,

    fn bytes(data: *const Data) []const u8 {
        const result = switch (data.*) {
            .number => |*number| std.mem.asBytes(number),
            .text => |text| std.mem.sliceAsBytes(text.ptr[0 .. text.len + 1]),
        };

        assert(result.len >= @sizeOf(u16));
        assert(result.len % @sizeOf(u16) == 0);

        return result;
    }

    fn kind(data: *const Data) u32 {
        comptime assert(win32.REG_DWORD != win32.REG_SZ);
        comptime assert(@typeInfo(Data).@"union".field_names.len == 2);

        return switch (data.*) {
            .number => win32.REG_DWORD,
            .text => win32.REG_SZ,
        };
    }
};

pub const Key = struct {
    path: [:0]const u16,
    root: Root,

    pub fn value(key: *const Key, name: [:0]const u16) Value {
        assert(key.path.len > 0);
        assert(name.len <= name_length_max);

        return .{ .key = key.*, .name = name };
    }
};

pub const Root = enum {
    machine,
    user,

    fn handle(root: Root) win32.HKEY {
        comptime assert(@typeInfo(Root).@"enum".field_names.len == 2);

        return switch (root) {
            .machine => .local_machine,
            .user => .current_user,
        };
    }
};

pub const Value = struct {
    key: Key,
    name: [:0]const u16,

    pub fn read(value: *const Value, buffer: []u16) ?[:0]const u16 {
        assert(value.key.path.len > 0);
        assert(buffer.len > 0);
        assert(buffer.len * @sizeOf(u16) <= data_bytes_max);

        var size: u32 = @intCast(buffer.len * @sizeOf(u16));

        const status = win32.RegGetValueW(
            value.key.root.handle(),
            value.key.path.ptr,
            value.name.ptr,
            win32.RRF_RT_REG_SZ,
            null,
            buffer.ptr,
            &size,
        );

        if (status != win32.ERROR_SUCCESS) return null;

        const length = std.mem.findScalar(u16, buffer, 0) orelse return null;

        assert(length < buffer.len);

        return buffer[0..length :0];
    }

    pub fn remove(value: *const Value) Error!void {
        assert(value.key.path.len > 0);
        assert(value.name.len > 0);

        const status = win32.RegDeleteKeyValueW(
            value.key.root.handle(),
            value.key.path.ptr,
            value.name.ptr,
        );

        return removed(status);
    }

    pub fn write(value: *const Value, data: *const Data) Error!void {
        const bytes = data.bytes();

        assert(value.key.path.len > 0);

        if (bytes.len > data_bytes_max) return error.RegistryRefused;

        const status = win32.RegSetKeyValueW(
            value.key.root.handle(),
            value.key.path.ptr,
            value.name.ptr,
            data.kind(),
            bytes.ptr,
            @intCast(bytes.len),
        );

        if (status != win32.ERROR_SUCCESS) return error.RegistryRefused;
    }
};

const data_bytes_max: u32 = 16 * 1024;
const name_length_max: u32 = 256;

pub const name_default = literal("");

comptime {
    assert(data_bytes_max % @sizeOf(u16) == 0);
    assert(name_default.len == 0);
}

pub fn tree_remove(key: *const Key) Error!void {
    assert(key.path.len > 0);
    assert(std.mem.findScalar(u16, key.path, '\\') != null);

    return removed(win32.RegDeleteTreeW(key.root.handle(), key.path.ptr));
}

fn removed(status: u32) Error!void {
    comptime assert(win32.ERROR_FILE_NOT_FOUND != win32.ERROR_SUCCESS);

    return switch (status) {
        win32.ERROR_FILE_NOT_FOUND, win32.ERROR_SUCCESS => {},
        else => error.RegistryRefused,
    };
}

const testing = std.testing;

fn expect_text(expected: ?[:0]const u16, value: *const Value) !void {
    assert(value.key.root == .user);

    var buffer: [64]u16 = undefined;
    const found = value.read(&buffer);

    try testing.expectEqual(expected == null, found == null);

    if (expected) |text| try testing.expectEqualSlices(u16, text, found.?);
}

test "a value reads back as it was written, and is gone with its key" {
    const outer: Key = .{ .path = literal("Software\\rigby-test"), .root = .user };
    const inner: Key = .{ .path = literal("Software\\rigby-test\\inner"), .root = .user };
    const default = inner.value(name_default);
    const named = inner.value(literal("name"));
    const number = inner.value(literal("number"));

    try tree_remove(&outer);
    try expect_text(null, &default);

    try default.write(&.{ .text = literal("the default") });
    try named.write(&.{ .text = literal("a text") });
    try number.write(&.{ .number = 7 });

    try expect_text(literal("the default"), &default);
    try expect_text(literal("a text"), &named);
    try expect_text(null, &number);

    var short: [3]u16 = undefined;

    try testing.expect(named.read(&short) == null);

    try named.remove();
    try named.remove();
    try expect_text(null, &named);

    try tree_remove(&outer);
    try expect_text(null, &default);
}
