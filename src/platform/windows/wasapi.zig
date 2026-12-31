const std = @import("std");

const com = @import("com.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const guid = com.guid;

const GUID = win32.GUID;
const HRESULT = win32.HRESULT;

pub const Buffer = extern struct {
    samples: ?[*]f32,

    pub const empty: Buffer = .{ .samples = null };

    pub fn slice(buffer: *const Buffer, count: u32) ?[]f32 {
        assert(count > 0);

        const samples = buffer.samples orelse return null;

        assert(@intFromPtr(samples) % @alignOf(f32) == 0);

        return samples[0..count];
    }
};

pub const CaptureClient = extern struct {
    vtable: *const Table,

    pub const id = guid("C8ADBD64-E71E-48A0-A4DE-185C395CD317");

    const Table = extern struct {
        base: com.UnknownTable,
        take: *const fn (
            *CaptureClient,
            *Buffer,
            *u32,
            *u32,
            ?*u64,
            ?*u64,
        ) callconv(.winapi) HRESULT,
        give: *const fn (*CaptureClient, u32) callconv(.winapi) HRESULT,
        next: *const fn (*CaptureClient, *u32) callconv(.winapi) HRESULT,
    };
};

pub const Client = extern struct {
    vtable: *const Table,

    pub const id = guid("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2");

    const Table = extern struct {
        base: com.UnknownTable,
        initialize: *const fn (
            *Client,
            u32,
            u32,
            i64,
            i64,
            *const Format,
            ?*const GUID,
        ) callconv(.winapi) HRESULT,
        buffer_frames: *const fn (*Client, *u32) callconv(.winapi) HRESULT,
        latency: *const anyopaque,
        padding: *const fn (*Client, *u32) callconv(.winapi) HRESULT,
        format_supported: *const anyopaque,
        format_mix: *const anyopaque,
        period: *const anyopaque,
        start: *const fn (*Client) callconv(.winapi) HRESULT,
        stop: *const fn (*Client) callconv(.winapi) HRESULT,
        reset: *const anyopaque,
        event_set: *const fn (*Client, win32.HANDLE) callconv(.winapi) HRESULT,
        service: *const fn (*Client, *const GUID, *com.Slot) callconv(.winapi) HRESULT,
    };
};

pub const Device = extern struct {
    vtable: *const extern struct {
        base: com.UnknownTable,
        activate: *const fn (
            *Device,
            *const GUID,
            u32,
            ?*com.PropertyVariant,
            *com.Slot,
        ) callconv(.winapi) HRESULT,
        properties: *const anyopaque,
        id: *const fn (*Device, *com.Text) callconv(.winapi) HRESULT,
        state: *const fn (*Device, *u32) callconv(.winapi) HRESULT,
    },
};

pub const DeviceCollection = extern struct {
    vtable: *const extern struct {
        base: com.UnknownTable,
        count: *const fn (*DeviceCollection, *u32) callconv(.winapi) HRESULT,
        item: *const fn (*DeviceCollection, u32, *com.Slot) callconv(.winapi) HRESULT,
    },
};

pub const DeviceEnumerator = extern struct {
    vtable: *const Table,

    pub const class = guid("BCDE0395-E52F-467C-8E3D-C4579291692E");
    pub const id = guid("A95664D2-9614-4F35-A746-DE8DB63617E6");

    const Table = extern struct {
        base: com.UnknownTable,
        endpoints: *const fn (
            *DeviceEnumerator,
            Flow,
            u32,
            *com.Slot,
        ) callconv(.winapi) HRESULT,
        endpoint_default: *const fn (
            *DeviceEnumerator,
            Flow,
            Role,
            *com.Slot,
        ) callconv(.winapi) HRESULT,
        device: *const fn (
            *DeviceEnumerator,
            [*:0]const u16,
            *com.Slot,
        ) callconv(.winapi) HRESULT,
        register: *const anyopaque,
        unregister: *const anyopaque,
    };
};

pub const Flow = enum(u32) {
    render = 0,
    capture = 1,
    all = 2,
};

pub const Format = extern struct {
    tag: u16 align(1),
    channels: u16 align(1),
    samples_per_second: u32 align(1),
    bytes_per_second: u32 align(1),
    block_bytes: u16 align(1),
    bits_per_sample: u16 align(1),
    extra_bytes: u16 align(1),
    valid_bits: u16 align(1),
    channel_mask: u32 align(1),
    subtype: GUID align(1),

    pub fn float(channels: u16, rate: u32) Format {
        assert(channels > 0);
        assert(rate > 0);

        const block_bytes = channels * sample_bytes;

        return .{
            .tag = tag_extensible,
            .channels = channels,
            .samples_per_second = rate,
            .bytes_per_second = rate * block_bytes,
            .block_bytes = block_bytes,
            .bits_per_sample = sample_bytes * 8,
            .extra_bytes = extensible_bytes,
            .valid_bits = sample_bytes * 8,
            .channel_mask = if (channels == 1) speaker_center else speaker_left | speaker_right,
            .subtype = subtype_float,
        };
    }
};

pub const PolicyConfig = extern struct {
    vtable: *const Table,

    pub const class = guid("870AF99C-171D-4F9E-AF0D-E63DF40C2BC9");
    pub const id = guid("F8679F50-850A-41CF-9C72-430F290290C8");

    const Table = extern struct {
        base: com.UnknownTable,
        format_mix: *const anyopaque,
        format_device: *const anyopaque,
        format_reset: *const anyopaque,
        format_set: *const anyopaque,
        period: *const anyopaque,
        period_set: *const anyopaque,
        share_mode: *const anyopaque,
        share_mode_set: *const anyopaque,
        property: *const Property,
        property_set: *const Property,
        endpoint_default_set: *const anyopaque,
        endpoint_visible_set: *const fn (
            *PolicyConfig,
            [*:0]const u16,
            win32.BOOL,
        ) callconv(.winapi) HRESULT,
    };

    const Property = fn (
        *PolicyConfig,
        [*:0]const u16,
        win32.BOOL,
        *const com.PropertyKey,
        *com.PropertyVariant,
    ) callconv(.winapi) HRESULT;
};

pub const RenderClient = extern struct {
    vtable: *const Table,

    pub const id = guid("F294ACFC-3146-4483-A7BF-ADDCA7C260E2");

    const Table = extern struct {
        base: com.UnknownTable,
        take: *const fn (*RenderClient, u32, *Buffer) callconv(.winapi) HRESULT,
        give: *const fn (*RenderClient, u32, u32) callconv(.winapi) HRESULT,
    };
};

pub const Role = enum(u32) {
    console = 0,
    multimedia = 1,
    communications = 2,
};

pub const buffer_silent: u32 = 0x00000002;
pub const device_state_active: u32 = 0x00000001;
pub const device_state_disabled: u32 = 0x00000002;
pub const device_states: u32 = 0x0000000F;
pub const error_service_missing = com.code(0x88890010);
pub const flag_convert: u32 = 0x80000000;
pub const flag_event: u32 = 0x00040000;
pub const flag_loopback: u32 = 0x00020000;
pub const flag_quality: u32 = 0x08000000;
pub const share_mode_shared: u32 = 0;
pub const ticks_per_ms: i64 = 10_000;
const extensible_bytes: u16 = 22;
const sample_bytes: u16 = @sizeOf(f32);
const speaker_center: u32 = 0x4;
const speaker_left: u32 = 0x1;
const speaker_right: u32 = 0x2;
const subtype_float = guid("00000003-0000-0010-8000-00AA00389B71");
const tag_extensible: u16 = 0xFFFE;

comptime {
    assert(@sizeOf(Buffer) == @sizeOf(usize));
    assert(@sizeOf(Format) == 40);
    assert(@offsetOf(Format, "valid_bits") == 18);
    assert(@offsetOf(Format, "subtype") == 24);
    assert(@sizeOf(Format) - @offsetOf(Format, "valid_bits") == extensible_bytes);
}
