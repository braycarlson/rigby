const std = @import("std");

const camera_channel = @import("camera_channel.zig");
const duplex = @import("../../duplex.zig");
const frame_mailbox = @import("../../frame_mailbox.zig");
const registry = @import("registry.zig");
const sound_effect = @import("sound_effect.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const literal = std.unicode.utf8ToUtf16LeStringLiteral;

pub const Component = enum {
    camera,
    sound,

    pub fn file(component: Component) [:0]const u8 {
        const result = switch (component) {
            .camera => std.fmt.comptimePrint("rigby-camera-{d}.dll", .{frame_mailbox.version}),
            .sound => std.fmt.comptimePrint("rigby-sound-{d}.dll", .{duplex.version}),
        };

        assert(result.len > 0);
        assert(std.mem.endsWith(u8, result, ".dll"));

        return result;
    }

    fn class(component: Component) [:0]const u16 {
        const result = switch (component) {
            .camera => literal(classes ++ "{" ++ camera_channel.class_text ++ "}"),
            .sound => literal(classes ++ "{" ++ sound_effect.class_text ++ "}"),
        };

        assert(result.len > classes.len);

        return result;
    }

    fn server(component: Component) [:0]const u16 {
        const result = switch (component) {
            .camera => literal(classes ++ "{" ++ camera_channel.class_text ++ "}" ++ server_key),
            .sound => literal(classes ++ "{" ++ sound_effect.class_text ++ "}" ++ server_key),
        };

        assert(result.len > component.class().len);

        return result;
    }
};

const PathText = [path_length_max:0]u16;

const classes = "SOFTWARE\\Classes\\CLSID\\";
const path_length_max: u32 = 1024;
const server_key = "\\InprocServer32";

comptime {
    assert(path_length_max >= 260);
}

pub fn installed(component: Component) bool {
    comptime assert(@typeInfo(Component).@"enum".field_names.len > 0);

    var buffer: PathText = undefined;
    const key: registry.Key = .{ .path = component.server(), .root = .machine };
    const path = key.value(registry.name_default).read(&buffer) orelse return false;

    assert(path.len < buffer.len);

    if (!file_matches(component, path)) return false;

    return win32.GetFileAttributesW(path.ptr) != win32.INVALID_FILE_ATTRIBUTES;
}

fn file_matches(component: Component, path: [:0]const u16) bool {
    const name = component.file();

    assert(name.len > 0);
    assert(name.len < path_length_max);
    assert(path[path.len] == 0);

    if (path.len <= name.len) return false;

    for (path[path.len - name.len ..], name) |unit, byte| {
        if (unit != byte) return false;
    }

    return true;
}
