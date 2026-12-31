const std = @import("std");

const duplex = @import("../../duplex.zig");
const global = @import("global.zig");

const assert = std.debug.assert;
const wide = global.wide;

pub const Error = global.Error;

pub const Event = enum {
    audio,
    present,
    state,

    fn name(event: Event) [:0]const u16 {
        const result = switch (event) {
            .audio => wide(prefix ++ "audio"),
            .present => wide(prefix ++ "present"),
            .state => wide(prefix ++ "state"),
        };

        assert(result.len > prefix.len);

        return result;
    }
};

pub const Identity = struct {
    text: [length]u8,

    pub const length: u32 = 38;

    pub fn of(text: []const u8) ?Identity {
        assert(text.len <= id_length_max);

        const start = std.mem.findScalarLast(u8, text, '{') orelse return null;
        const tail = text[start..];

        if (tail.len != length) return null;
        if (tail[length - 1] != '}') return null;

        var result: Identity = undefined;

        for (tail, &result.text) |byte, *character| {
            character.* = std.ascii.toLower(byte);

            if (std.mem.findScalar(u8, identity_characters, character.*) == null) return null;
        }

        assert(result.valid());

        return result;
    }

    pub fn of_wide(text: []const u16) ?Identity {
        if (text.len != length) return null;

        var bytes: [length]u8 = undefined;

        for (text, &bytes) |unit, *byte| {
            byte.* = std.math.cast(u8, unit) orelse return null;
        }

        return of(&bytes);
    }

    pub fn eql(identity: *const Identity, other: *const Identity) bool {
        assert(identity.valid());
        assert(other.valid());

        return std.mem.eql(u8, &identity.text, &other.text);
    }

    pub fn valid(identity: *const Identity) bool {
        if (identity.text[0] != '{') return false;

        return identity.text[length - 1] == '}';
    }

    fn section_name(identity: *const Identity, buffer: *SectionName) [:0]const u16 {
        assert(identity.valid());
        assert(buffer.len == section_name_length);

        const start = wide(prefix);

        @memcpy(buffer[0..start.len], start);

        for (identity.text, buffer[start.len..]) |byte, *unit| unit.* = byte;

        buffer[section_name_length] = 0;

        return buffer[0..section_name_length :0];
    }
};

pub const Section = struct {
    region: *duplex.Region,
    shared: global.Section,

    pub fn open(identity: *const Identity) ?Section {
        assert(identity.valid());
        assert(section_bytes >= @sizeOf(duplex.Region));

        var buffer: SectionName = undefined;
        const name = identity.section_name(&buffer);

        return of(global.section_open(name, section_bytes) orelse return null);
    }

    pub fn open_shared(identity: *const Identity) Error!Section {
        assert(identity.valid());
        assert(section_bytes >= @sizeOf(duplex.Region));

        var buffer: SectionName = undefined;

        return of(try global.section_create(identity.section_name(&buffer), section_bytes));
    }

    pub fn close(section: *const Section) void {
        assert(@intFromPtr(section.region) == @intFromPtr(section.shared.memory.ptr));

        section.shared.close();
    }

    fn of(shared: global.Section) Section {
        comptime assert(@alignOf(duplex.Region) <= global.page_bytes);

        assert(shared.memory.len >= @sizeOf(duplex.Region));

        return .{ .region = @ptrCast(shared.memory.ptr), .shared = shared };
    }
};

const SectionName = [section_name_length:0]u16;

const id_length_max: u32 = 512;
const identity_characters = "{}-0123456789abcdef";
const prefix = std.fmt.comptimePrint(global.prefix ++ "{d}-", .{duplex.version});
const section_bytes: u32 = std.mem.alignForward(u32, region_bytes, std.heap.page_size_min);
const section_name_length: u32 = prefix.len + Identity.length;
const region_bytes: u32 = @sizeOf(duplex.Region);

comptime {
    assert(section_name_length <= global.name_length_max);
    assert(section_bytes % std.heap.page_size_min == 0);
    assert(section_bytes >= region_bytes);
}

pub fn event_open(event: Event) Error!global.Opened {
    comptime assert(@typeInfo(Event).@"enum".field_names.len == 3);

    return global.event_create(event.name(), .automatic);
}

pub fn present() bool {
    comptime assert(@typeInfo(Event).@"enum".field_names.len == 3);

    return global.event_exists(Event.present.name());
}

const testing = std.testing;

test "an endpoint is known by the last part of its ID, whatever the letter case" {
    const id = "{0.0.1.00000000}.{5B5C1D6C-39AA-4E21-9D5C-0A1B2C3D4E5F}";
    const property = "{5b5c1d6c-39aa-4e21-9d5c-0a1b2c3d4e5f}";
    const first = Identity.of(id) orelse return error.TestUnexpectedResult;
    const second = Identity.of(property) orelse return error.TestUnexpectedResult;

    try testing.expect(first.eql(&second));
    try testing.expectEqualStrings(property, &first.text);

    try testing.expect(Identity.of("") == null);
    try testing.expect(Identity.of("{0.0.1.00000000}") == null);
    try testing.expect(Identity.of("{5b5c1d6c-39aa-4e21-9d5c-0a1b2c3d4e5\\}") == null);
    try testing.expect(Identity.of("5b5c1d6c-39aa-4e21-9d5c-0a1b2c3d4e5f") == null);

    const wide_property = std.unicode.utf8ToUtf16LeStringLiteral(property);
    const third = Identity.of_wide(wide_property) orelse return error.TestUnexpectedResult;

    try testing.expect(first.eql(&third));
    try testing.expect(Identity.of_wide(wide_property[1..]) == null);
}
