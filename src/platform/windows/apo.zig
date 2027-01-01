const std = @import("std");

const com = @import("com.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const guid = com.guid;

const GUID = win32.GUID;
const HRESULT = win32.HRESULT;

pub const Configuration = extern struct {
    vtable: *const Table,

    pub const id = guid("0E5ED805-ABA6-49C3-8F9A-2B8C889C4FA8");

    pub const Table = extern struct {
        base: com.UnknownTable,
        lock: *const fn (
            *Configuration,
            u32,
            *const ConnectionList,
            u32,
            *const ConnectionList,
        ) callconv(.winapi) HRESULT,
        unlock: *const fn (*Configuration) callconv(.winapi) HRESULT,
    };
};

pub const Connection = extern struct {
    kind: u32,
    buffer: ?[*]f32,
    frames_max: u32,
    format: ?*MediaType,
    signature: u32,
};

pub const ConnectionList = extern struct {
    first: *const Connection,
};

pub const Format = extern struct {
    subtype: GUID,
    channels: u32,
    container_bytes: u32,
    valid_bits: u32,
    rate: f32,
    channel_mask: u32,
};

pub const Initialization = extern struct {
    size: u32,
    class: GUID,
    endpoint: ?*com.PropertyStore,
    effects: ?*com.PropertyStore,
};

pub const MediaType = extern struct {
    vtable: *const extern struct {
        base: com.UnknownTable,
        compressed: *const anyopaque,
        equal: *const anyopaque,
        format: *const anyopaque,
        uncompressed: *const fn (*MediaType, *Format) callconv(.winapi) HRESULT,
    },
};

pub const Object = extern struct {
    vtable: *const Table,

    pub const id = guid("FD7F2B29-24D0-4B5C-B177-592C39F9CA10");

    pub const Table = extern struct {
        base: com.UnknownTable,
        reset: *const fn (*Object) callconv(.winapi) HRESULT,
        latency: *const fn (*Object, *i64) callconv(.winapi) HRESULT,
        registration: *const fn (*Object, *RegistrationSlot) callconv(.winapi) HRESULT,
        initialize: *const fn (*Object, u32, ?*const Initialization) callconv(.winapi) HRESULT,
        input_supported: *const Negotiate,
        output_supported: *const Negotiate,
        input_channels: *const fn (*Object, *u32) callconv(.winapi) HRESULT,
    };

    const Negotiate = fn (
        *Object,
        ?*MediaType,
        *MediaType,
        *com.Slot,
    ) callconv(.winapi) HRESULT;
};

pub const Property = extern struct {
    buffer: ?[*]f32,
    frames: u32,
    content: u32,
    signature: u32,

    pub fn slice(property: *const Property, count: u32) ?[]f32 {
        assert(count >= property.frames);

        const samples = property.buffer orelse return null;

        assert(@intFromPtr(samples) % @alignOf(f32) == 0);

        return samples[0..count];
    }
};

pub const PropertyList = extern struct {
    first: *Property,
};

pub const Realtime = extern struct {
    vtable: *const Table,

    pub const id = guid("9E1D6A6D-DDBC-4E95-A4C7-AD64BA37846C");

    pub const Table = extern struct {
        base: com.UnknownTable,
        process: *const fn (
            *Realtime,
            u32,
            *const PropertyList,
            u32,
            *const PropertyList,
        ) callconv(.winapi) void,
        input_frames: *const fn (*Realtime, u32) callconv(.winapi) u32,
        output_frames: *const fn (*Realtime, u32) callconv(.winapi) u32,
    };
};

pub const Registration = extern struct {
    class: GUID,
    flags: u32,
    name: [text_length_max]u16,
    copyright: [text_length_max]u16,
    major: u32,
    minor: u32,
    inputs_min: u32,
    inputs_max: u32,
    outputs_min: u32,
    outputs_max: u32,
    instances_max: u32,
    interface_count: u32,
    interfaces: [1]GUID,
};

pub const RegistrationSlot = extern struct {
    registration: ?*Registration,
};

pub const SystemEffects = extern struct {
    vtable: *const Table,

    pub const id = guid("5FA00F27-ADD6-499A-8A9D-6B98521FA75B");
    pub const id_second = guid("BAFE99D2-7436-44CE-9E0E-4D89AFBFFF56");

    pub const Table = extern struct {
        base: com.UnknownTable,
        list: *const fn (
            *SystemEffects,
            *com.Slot,
            *u32,
            ?win32.HANDLE,
        ) callconv(.winapi) HRESULT,
    };
};

pub const content_silent: u32 = 2;
pub const content_valid: u32 = 1;
pub const error_format_unsupported = com.code(0x887D0003);
pub const flags_default: u32 = 0x0F;
pub const subtype_float = guid("00000003-0000-0010-8000-00AA00389B71");
const text_length_max: u32 = 256;

pub const key_endpoint_identity: com.PropertyKey = .{
    .format = guid("1DA5D803-D492-4EDD-8C23-E0C0FFEE7F0E"),
    .id = 4,
};

comptime {
    assert(@sizeOf(Connection) == 40);
    assert(@sizeOf(ConnectionList) == @sizeOf(usize));
    assert(@sizeOf(Format) == 36);
    assert(@offsetOf(Initialization, "endpoint") == 24);
    assert(@sizeOf(Initialization) == 40);
    assert(@sizeOf(Property) == 24);
    assert(@sizeOf(PropertyList) == @sizeOf(usize));
    assert(@sizeOf(Registration) == 1092);
    assert(@sizeOf(RegistrationSlot) == @sizeOf(usize));
}
