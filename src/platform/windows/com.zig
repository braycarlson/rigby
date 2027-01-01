const std = @import("std");

const win32 = @import("win32.zig");

const assert = std.debug.assert;

const GUID = win32.GUID;
const HRESULT = win32.HRESULT;

pub const ClassFactory = extern struct {
    vtable: *const Table,

    pub const id = guid("00000001-0000-0000-C000-000000000046");

    pub const Table = extern struct {
        base: UnknownTable,
        create: *const fn (
            *const ClassFactory,
            ?*Unknown,
            *const GUID,
            *Slot,
        ) callconv(.winapi) HRESULT,
        lock: *const fn (*const ClassFactory, win32.BOOL) callconv(.winapi) HRESULT,
    };
};

pub const Object = opaque {};

pub const PropertyKey = extern struct {
    format: GUID,
    id: u32,
};

pub const PropertyStore = extern struct {
    vtable: *const extern struct {
        base: UnknownTable,
        count: *const anyopaque,
        at: *const anyopaque,
        get: *const fn (
            *PropertyStore,
            *const PropertyKey,
            *PropertyVariant,
        ) callconv(.winapi) HRESULT,
        set: *const anyopaque,
        commit: *const anyopaque,
    },
};

pub const PropertyVariant = extern struct {
    kind: u16,
    reserved: [3]u16,
    value: extern union {
        list: extern struct {
            count: u32,
            texts: ?[*]const Text,
        },
        object: ?*const Unknown,
        text: ?[*:0]const u16,
        ticks: i64,
        unsigned: u32,
    },

    pub const empty: PropertyVariant = .{
        .kind = kind_empty,
        .reserved = @splat(0),
        .value = .{ .text = null },
    };

    pub fn of_text(text: [:0]const u16) PropertyVariant {
        assert(text.len > 0);
        assert(text[text.len] == 0);

        return .{
            .kind = kind_text,
            .reserved = @splat(0),
            .value = .{ .text = text.ptr },
        };
    }

    pub fn of_texts(texts: []const Text) PropertyVariant {
        assert(texts.len > 0);
        assert(texts.len <= std.math.maxInt(u16));

        return .{
            .kind = kind_texts,
            .reserved = @splat(0),
            .value = .{ .list = .{ .count = @intCast(texts.len), .texts = texts.ptr } },
        };
    }

    pub fn of_ticks(value: i64) PropertyVariant {
        comptime assert(kind_ticks == 20);

        assert(value >= 0);

        return .{
            .kind = kind_ticks,
            .reserved = @splat(0),
            .value = .{ .ticks = value },
        };
    }

    pub fn of_unsigned(value: u32) PropertyVariant {
        comptime assert(@sizeOf(@FieldType(PropertyVariant, "value")) == 16);
        comptime assert(kind_unsigned == 19);

        return .{
            .kind = kind_unsigned,
            .reserved = @splat(0),
            .value = .{ .unsigned = value },
        };
    }

    pub fn clear(variant: *PropertyVariant) void {
        const status = win32.PropVariantClear(variant);

        assert(!failed(status));
        assert(variant.kind == kind_empty);
    }

    pub fn text_at(variant: *const PropertyVariant, index: u32) ?[:0]const u16 {
        assert(index < variant.text_count().?);

        if (variant.kind == kind_text) return std.mem.span(variant.value.text.?);

        assert(variant.kind == kind_texts);

        return variant.value.list.texts.?[index].slice();
    }

    pub fn text_count(variant: *const PropertyVariant) ?u32 {
        comptime assert(kind_text != kind_texts);
        comptime assert(kind_text != kind_empty);

        return switch (variant.kind) {
            kind_empty => 0,
            kind_text => if (variant.value.text == null) null else 1,
            kind_texts => {
                const list = variant.value.list;

                if (list.count == 0) return 0;

                return if (list.texts == null) null else list.count;
            },
            else => null,
        };
    }
};

pub const References = struct {
    count: std.atomic.Value(u32),

    pub const one: References = .{ .count = .init(1) };

    pub fn add(references: *References) u32 {
        const before = references.count.fetchAdd(1, .acq_rel);

        assert(before > 0);
        assert(before < std.math.maxInt(u32));

        return before + 1;
    }

    pub fn alive(references: *const References) bool {
        comptime assert(@sizeOf(References) == @sizeOf(u32));

        return references.count.load(.acquire) > 0;
    }

    pub fn drop(references: *References) u32 {
        const before = references.count.fetchSub(1, .acq_rel);

        assert(before > 0);

        return before - 1;
    }
};

pub const TextList = struct {
    count: u32,
    texts: [count_max]Text,
    units: [count_max][length_max:0]u16,

    pub const count_max: u32 = 16;
    pub const length_max: u32 = 64;

    pub fn init(list: *TextList) void {
        comptime assert(count_max > 0);

        list.count = 0;

        assert(list.slice().len == 0);
    }

    pub fn append(list: *TextList, text: []const u8) void {
        assert(list.count < count_max);
        assert(text.len > 0);
        assert(text.len <= length_max);

        const units = &list.units[list.count];

        for (text, units[0..text.len]) |byte, *unit| {
            assert(std.ascii.isPrint(byte));

            unit.* = byte;
        }

        units[text.len] = 0;
        list.texts[list.count] = .{ .units = units };
        list.count += 1;
    }

    pub fn first(list: *const TextList) [:0]const u16 {
        assert(list.count > 0);

        const result = list.texts[0].slice() orelse unreachable;

        assert(result.len > 0);

        return result;
    }

    pub fn slice(list: *const TextList) []const Text {
        comptime assert(@sizeOf(Text) == @sizeOf(usize));

        assert(list.count <= count_max);

        return list.texts[0..list.count];
    }
};

pub const Slot = extern struct {
    object: ?*const Object,

    pub const empty: Slot = .{ .object = null };

    pub fn take(slot: *Slot, comptime Interface: type) ?*Interface {
        comptime assert(@offsetOf(Interface, "vtable") == 0);
        comptime assert(@sizeOf(Interface) == @sizeOf(usize));

        const object = slot.object orelse return null;

        slot.object = null;

        return @ptrCast(@alignCast(@constCast(object)));
    }
};

pub const SlotList = extern struct {
    slots: ?[*]Slot,

    pub const empty: SlotList = .{ .slots = null };

    pub fn free(list: *SlotList) void {
        comptime assert(@sizeOf(SlotList) == @sizeOf(usize));

        win32.CoTaskMemFree(list.slots);
        list.* = .empty;

        assert(list.slots == null);
    }

    pub fn slice(list: *const SlotList, count: u32) []Slot {
        const slots = list.slots orelse return &.{};

        assert(count <= std.math.maxInt(u16));

        return slots[0..count];
    }
};

pub const Text = extern struct {
    units: ?[*:0]u16,

    pub const empty: Text = .{ .units = null };

    pub fn free(text: *Text) void {
        comptime assert(@sizeOf(Text) == @sizeOf(usize));

        win32.CoTaskMemFree(text.units);
        text.* = .empty;

        assert(text.units == null);
    }

    pub fn slice(text: *const Text) ?[:0]const u16 {
        comptime assert(@offsetOf(Text, "units") == 0);

        const units = text.units orelse return null;

        return std.mem.span(units);
    }
};

pub const Unknown = extern struct {
    vtable: *const UnknownTable,

    pub const id = guid("00000000-0000-0000-C000-000000000046");
};

pub const UnknownTable = extern struct {
    query: *const fn (*const Unknown, *const GUID, *Slot) callconv(.winapi) HRESULT,
    reference: *const fn (*const Unknown) callconv(.winapi) u32,
    release: *const fn (*const Unknown) callconv(.winapi) u32,
};

pub const context_all: u32 = 0x17;
pub const error_aggregation = code(0x80040110);
pub const error_argument = code(0x80070057);
pub const error_class_unavailable = code(0x80040111);
pub const error_denied = code(0x80070005);
pub const error_failed = code(0x80004005);
pub const error_interface = code(0x80004002);
pub const error_memory = code(0x8007000E);
pub const error_missing = code(0x80070490);
pub const error_pointer = code(0x80004003);
pub const error_unimplemented = code(0x80004001);
pub const kind_empty: u16 = 0;
pub const kind_object: u16 = 13;
pub const kind_text: u16 = 31;
pub const kind_texts: u16 = 0x1000 | kind_text;
pub const kind_ticks: u16 = 20;
pub const kind_unsigned: u16 = 19;
pub const no: HRESULT = 1;
pub const ok: HRESULT = 0;
const guid_length: u32 = 36;

comptime {
    assert(@sizeOf(PropertyKey) == 20);
    assert(@offsetOf(PropertyVariant, "value") == 8);
    assert(@sizeOf(PropertyVariant) == 24);
    assert(@sizeOf(Slot) == @sizeOf(usize));
    assert(Unknown.id.Data4[7] == 0x46);
}

pub fn FaceType(comptime Owner: type, comptime field: []const u8) type {
    comptime assert(@hasField(Owner, field));

    const Face = @FieldType(Owner, field);

    comptime assert(@offsetOf(Face, "vtable") == 0);
    comptime assert(@sizeOf(Face) == @sizeOf(usize));

    return struct {
        pub const base: UnknownTable = .{
            .query = query,
            .reference = add,
            .release = drop,
        };

        pub fn owner(face: *const Face) *Owner {
            const result: *const Owner = @alignCast(@fieldParentPtr(field, face));

            assert(@intFromPtr(result) <= @intFromPtr(face));

            return @constCast(result);
        }

        fn query(unknown: *const Unknown, id: *const GUID, slot: *Slot) callconv(.winapi) HRESULT {
            return owner(@ptrCast(unknown)).query(id, slot);
        }

        fn add(unknown: *const Unknown) callconv(.winapi) u32 {
            return owner(@ptrCast(unknown)).reference();
        }

        fn drop(unknown: *const Unknown) callconv(.winapi) u32 {
            return owner(@ptrCast(unknown)).release();
        }
    };
}

pub fn code(comptime value: u32) HRESULT {
    comptime assert(value >= 0x80000000);
    comptime assert(@bitSizeOf(HRESULT) == @bitSizeOf(u32));

    return @bitCast(value);
}

pub fn create(comptime Interface: type, class: *const GUID) ?*Interface {
    comptime assert(@TypeOf(Interface.id) == GUID);

    assert(!class.eql(&Interface.id));

    var slot: Slot = .empty;
    const status = win32.CoCreateInstance(class, null, context_all, &Interface.id, &slot);

    if (failed(status)) return null;

    return slot.take(Interface);
}

pub fn failed(status: HRESULT) bool {
    comptime assert(ok >= 0);
    comptime assert(no >= 0);

    return status < 0;
}

pub fn guid(comptime text: *const [guid_length]u8) GUID {
    comptime {
        for ([_]u32{ 8, 13, 18, 23 }) |index| assert(text[index] == '-');

        var tail: [8]u8 = undefined;

        for (&tail, [_]u32{ 19, 21, 24, 26, 28, 30, 32, 34 }) |*byte, index| {
            byte.* = digits(u8, text[index..][0..2]);
        }

        return .{
            .Data1 = digits(u32, text[0..8]),
            .Data2 = digits(u16, text[9..13]),
            .Data3 = digits(u16, text[14..18]),
            .Data4 = tail,
        };
    }
}

fn digits(comptime Integer: type, comptime text: []const u8) Integer {
    comptime {
        assert(text.len > 0);
        assert(text.len * 4 == @bitSizeOf(Integer));

        return std.fmt.parseInt(Integer, text, 16) catch @compileError("a GUID is hexadecimal");
    }
}

pub fn reference(object: anytype) void {
    comptime assert(@typeInfo(@TypeOf(object)) == .pointer);

    const unknown = unknown_of(object);
    const count = unknown.vtable.reference(unknown);

    assert(count > 0);
}

pub fn release(object: anytype) void {
    comptime assert(@typeInfo(@TypeOf(object)) == .pointer);

    const unknown = unknown_of(object);

    _ = unknown.vtable.release(unknown);
}

pub fn unknown_of(object: anytype) *const Unknown {
    const Pointer = @TypeOf(object);

    comptime assert(@typeInfo(Pointer) == .pointer);
    comptime assert(@offsetOf(@typeInfo(Pointer).pointer.child, "vtable") == 0);

    return @ptrCast(object);
}

const testing = std.testing;

test guid {
    const parsed = comptime guid("5D1E0F3A-7C42-4B7E-9A51-52494742594D");

    try testing.expectEqual(@as(u32, 0x5D1E0F3A), parsed.Data1);
    try testing.expectEqual(@as(u16, 0x7C42), parsed.Data2);
    try testing.expectEqual(@as(u16, 0x4B7E), parsed.Data3);
    try testing.expectEqualSlices(u8, "\x9A\x51RIGBYM", &parsed.Data4);
    try testing.expect(parsed.eql(&parsed));
    try testing.expect(!parsed.eql(&Unknown.id));
}

test TextList {
    var list: TextList = undefined;

    list.init();
    list.append("{first}");
    list.append("{second}");

    const single: PropertyVariant = .of_text(list.first());
    const several: PropertyVariant = .of_texts(list.slice());
    const literal = std.unicode.utf8ToUtf16LeStringLiteral;

    try testing.expectEqual(@as(?u32, 1), single.text_count());
    try testing.expectEqualSlices(u16, literal("{first}"), single.text_at(0).?);
    try testing.expectEqual(@as(?u32, 2), several.text_count());
    try testing.expectEqualSlices(u16, literal("{second}"), several.text_at(1).?);
    var hollow = several;

    hollow.value.list = .{ .count = 0, .texts = null };

    try testing.expectEqual(@as(?u32, 0), hollow.text_count());
    try testing.expectEqual(@as(?u32, 0), PropertyVariant.empty.text_count());
    try testing.expectEqual(@as(?u32, null), PropertyVariant.of_unsigned(4).text_count());
}

test failed {
    try testing.expect(failed(code(0x88890004)));
    try testing.expect(!failed(ok));
    try testing.expect(!failed(no));
}
