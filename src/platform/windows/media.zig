const std = @import("std");

const com = @import("com.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;
const failed = com.failed;
const guid = com.guid;

const GUID = win32.GUID;
const HRESULT = win32.HRESULT;

pub const Error = error{MediaRefused};

pub const Activate = extern struct {
    vtable: *const Table,

    pub const id = guid("7FEE9E9A-4A89-47A6-899C-B6A53A70FB67");

    pub const Table = extern struct {
        base: Attributes.Table,
        object: *const fn (*Activate, *const GUID, *com.Slot) callconv(.winapi) HRESULT,
        shutdown: *const fn (*Activate) callconv(.winapi) HRESULT,
        detach: *const fn (*Activate) callconv(.winapi) HRESULT,
    };
};

pub const Attributes = extern struct {
    vtable: *const Table,

    pub const id = guid("2CD2D921-C447-44A7-A13C-4ADABFC247E3");

    pub const Table = extern struct {
        base: com.UnknownTable,
        item: *const fn (*Attributes, Key, ?*com.PropertyVariant) callconv(.winapi) HRESULT,
        item_kind: *const fn (*Attributes, Key, ?*u32) callconv(.winapi) HRESULT,
        item_equal: *const fn (
            *Attributes,
            Key,
            ?*const com.PropertyVariant,
            ?*win32.BOOL,
        ) callconv(.winapi) HRESULT,
        equal: *const fn (
            *Attributes,
            ?*Attributes,
            u32,
            ?*win32.BOOL,
        ) callconv(.winapi) HRESULT,
        unsigned: *const fn (*Attributes, Key, ?*u32) callconv(.winapi) HRESULT,
        long: *const fn (*Attributes, Key, ?*u64) callconv(.winapi) HRESULT,
        double: *const fn (*Attributes, Key, ?*f64) callconv(.winapi) HRESULT,
        class: *const fn (*Attributes, Key, ?*GUID) callconv(.winapi) HRESULT,
        text_length: *const fn (*Attributes, Key, ?*u32) callconv(.winapi) HRESULT,
        text_copy: *const fn (*Attributes, Key, ?*u16, u32, ?*u32) callconv(.winapi) HRESULT,
        text: *const fn (*Attributes, Key, ?*com.Text, ?*u32) callconv(.winapi) HRESULT,
        blob_length: *const fn (*Attributes, Key, ?*u32) callconv(.winapi) HRESULT,
        blob_copy: *const fn (*Attributes, Key, ?*u8, u32, ?*u32) callconv(.winapi) HRESULT,
        blob: *const fn (*Attributes, Key, ?*com.Slot, ?*u32) callconv(.winapi) HRESULT,
        object: *const fn (
            *Attributes,
            Key,
            ?*const GUID,
            ?*com.Slot,
        ) callconv(.winapi) HRESULT,
        item_set: *const fn (
            *Attributes,
            Key,
            ?*const com.PropertyVariant,
        ) callconv(.winapi) HRESULT,
        item_remove: *const fn (*Attributes, Key) callconv(.winapi) HRESULT,
        items_remove: *const fn (*Attributes) callconv(.winapi) HRESULT,
        unsigned_set: *const fn (*Attributes, Key, u32) callconv(.winapi) HRESULT,
        long_set: *const fn (*Attributes, Key, u64) callconv(.winapi) HRESULT,
        double_set: *const fn (*Attributes, Key, f64) callconv(.winapi) HRESULT,
        class_set: *const fn (*Attributes, Key, ?*const GUID) callconv(.winapi) HRESULT,
        text_set: *const fn (*Attributes, Key, ?*const u16) callconv(.winapi) HRESULT,
        blob_set: *const fn (*Attributes, Key, ?*const u8, u32) callconv(.winapi) HRESULT,
        object_set: *const fn (*Attributes, Key, ?*const com.Unknown) callconv(.winapi) HRESULT,
        lock: *const fn (*Attributes) callconv(.winapi) HRESULT,
        unlock: *const fn (*Attributes) callconv(.winapi) HRESULT,
        count: *const fn (*Attributes, ?*u32) callconv(.winapi) HRESULT,
        item_at: *const fn (
            *Attributes,
            u32,
            ?*GUID,
            ?*com.PropertyVariant,
        ) callconv(.winapi) HRESULT,
        items_copy: *const fn (*Attributes, ?*Attributes) callconv(.winapi) HRESULT,
    };

    const Key = ?*const GUID;

    pub fn of(object: anytype) *Attributes {
        const Interface = @typeInfo(@TypeOf(object)).pointer.child;

        comptime assert(@FieldType(Interface.Table, "base") == Table);
        comptime assert(@offsetOf(Interface, "vtable") == 0);

        const result: *Attributes = @ptrCast(object);

        assert(@intFromPtr(result.vtable) == @intFromPtr(object.vtable));

        return result;
    }

    pub fn class_at(attributes: *Attributes, key: *const GUID) ?GUID {
        assert(!key.eql(&guid_null));

        var result: GUID = guid_null;

        if (failed(attributes.vtable.class(attributes, key, &result))) return null;

        return result;
    }

    pub fn long_at(attributes: *Attributes, key: *const GUID) ?u64 {
        assert(!key.eql(&guid_null));

        var result: u64 = 0;

        if (failed(attributes.vtable.long(attributes, key, &result))) return null;

        return result;
    }

    pub fn pair_at(attributes: *Attributes, key: *const GUID) ?Pair {
        assert(!key.eql(&guid_null));

        const result = attributes.long_at(key) orelse return null;

        return @bitCast(result);
    }

    pub fn unsigned_at(attributes: *Attributes, key: *const GUID) ?u32 {
        assert(!key.eql(&guid_null));

        var result: u32 = 0;

        if (failed(attributes.vtable.unsigned(attributes, key, &result))) return null;

        return result;
    }

    pub fn text_at(attributes: *Attributes, key: *const GUID) ?com.Text {
        assert(!key.eql(&guid_null));

        var result: com.Text = .empty;
        var length: u32 = 0;

        if (failed(attributes.vtable.text(attributes, key, &result, &length))) return null;

        return result;
    }

    pub fn set(attributes: *Attributes, items: []const Item) Error!void {
        assert(items.len > 0);

        const table = attributes.vtable;

        for (items) |*item| {
            assert(!item.key.eql(&guid_null));

            try check(switch (item.value) {
                .class => |value| table.class_set(attributes, item.key, value),
                .long => |value| table.long_set(attributes, item.key, value),
                .object => |value| table.object_set(attributes, item.key, value),
                .pair => |value| table.long_set(attributes, item.key, @bitCast(value)),
                .unsigned => |value| table.unsigned_set(attributes, item.key, value),
            });
        }
    }
};

pub const Buffer = extern struct {
    vtable: *const Table,

    const Table = extern struct {
        base: com.UnknownTable,
        lock: *const fn (*Buffer, *Bytes, ?*u32, ?*u32) callconv(.winapi) HRESULT,
        unlock: *const fn (*Buffer) callconv(.winapi) HRESULT,
        length: *const fn (*Buffer, *u32) callconv(.winapi) HRESULT,
        length_set: *const fn (*Buffer, u32) callconv(.winapi) HRESULT,
        length_max: *const fn (*Buffer, *u32) callconv(.winapi) HRESULT,
    };

    pub fn open(buffer: *Buffer, length: u32) Error![]u8 {
        assert(length > 0);

        var bytes: Bytes = .empty;
        var length_max: u32 = 0;

        try check(buffer.vtable.lock(buffer, &bytes, &length_max, null));
        errdefer _ = buffer.vtable.unlock(buffer);

        if (length_max < length) return error.MediaRefused;

        try check(buffer.vtable.length_set(buffer, length));

        return bytes.slice(length) orelse error.MediaRefused;
    }

    pub fn close(buffer: *Buffer) void {
        const status = buffer.vtable.unlock(buffer);

        assert(!failed(status));
    }

    pub fn read(buffer: *Buffer) Error![]const u8 {
        var bytes: Bytes = .empty;
        var length: u32 = 0;

        try check(buffer.vtable.lock(buffer, &bytes, null, &length));
        errdefer _ = buffer.vtable.unlock(buffer);

        if (length == 0) return error.MediaRefused;

        return bytes.slice(length) orelse error.MediaRefused;
    }
};

pub const Bytes = extern struct {
    pointer: ?[*]u8,

    pub const empty: Bytes = .{ .pointer = null };

    pub fn slice(bytes: *const Bytes, count: u32) ?[]u8 {
        assert(count > 0);

        const pointer = bytes.pointer orelse return null;

        return pointer[0..count];
    }
};

pub const Control = extern struct {
    vtable: *const Table,

    pub const id = guid("28F54685-06FD-11D2-B27A-00A0C9223196");

    pub const Table = extern struct {
        base: com.UnknownTable,
        property: *const Request,
        method: *const Request,
        event: *const Request,
    };

    pub const Request = fn (
        *Control,
        ?*const anyopaque,
        u32,
        ?*anyopaque,
        u32,
        ?*u32,
    ) callconv(.winapi) HRESULT;
};

pub const Descriptor = extern struct {
    vtable: *const Table,

    pub const Table = extern struct {
        base: Attributes.Table,
        count: *const fn (*Descriptor, *u32) callconv(.winapi) HRESULT,
        stream: *const fn (*Descriptor, u32, *win32.BOOL, *com.Slot) callconv(.winapi) HRESULT,
        select: *const fn (*Descriptor, u32) callconv(.winapi) HRESULT,
        deselect: *const fn (*Descriptor, u32) callconv(.winapi) HRESULT,
        clone: *const fn (*Descriptor, *com.Slot) callconv(.winapi) HRESULT,
    };

    pub fn selected(descriptor: *Descriptor) Error!bool {
        comptime assert(stream_only == 0);

        var result: win32.BOOL = win32.FALSE;
        var slot: com.Slot = .empty;

        try check(descriptor.vtable.stream(descriptor, stream_only, &result, &slot));

        com.release(slot.take(StreamDescriptor) orelse return error.MediaRefused);

        return result != win32.FALSE;
    }
};

pub const Event = extern struct {
    vtable: *const Table,

    const Table = extern struct {
        base: Attributes.Table,
        kind: *const fn (*Event, *EventKind) callconv(.winapi) HRESULT,
        extension: *const anyopaque,
        status: *const fn (*Event, *HRESULT) callconv(.winapi) HRESULT,
        value: *const fn (*Event, *com.PropertyVariant) callconv(.winapi) HRESULT,
    };
};

pub const Generator = extern struct {
    vtable: *const Table,

    pub const id = guid("2CD0BD52-BCD5-4B89-B62C-EADC0C031E7D");

    pub const Table = extern struct {
        base: com.UnknownTable,
        event: *const fn (*Generator, u32, ?*com.Slot) callconv(.winapi) HRESULT,
        event_begin: *const fn (
            *Generator,
            ?*com.Unknown,
            ?*com.Unknown,
        ) callconv(.winapi) HRESULT,
        event_end: *const fn (*Generator, ?*com.Unknown, ?*com.Slot) callconv(.winapi) HRESULT,
        event_send: *const fn (
            *Generator,
            EventKind,
            ?*const GUID,
            HRESULT,
            ?*const com.PropertyVariant,
        ) callconv(.winapi) HRESULT,
    };
};

pub const Handler = extern struct {
    vtable: *const Table,

    const Table = extern struct {
        base: com.UnknownTable,
        supported: *const anyopaque,
        count: *const fn (*Handler, *u32) callconv(.winapi) HRESULT,
        format: *const fn (*Handler, u32, *com.Slot) callconv(.winapi) HRESULT,
        format_set: *const fn (*Handler, *Format) callconv(.winapi) HRESULT,
        format_current: *const fn (*Handler, *com.Slot) callconv(.winapi) HRESULT,
        major: *const anyopaque,
    };
};

pub const Item = struct {
    key: *const GUID,
    value: Value,
};

pub const Format = extern struct {
    vtable: *const Table,

    pub const Table = extern struct {
        base: Attributes.Table,
        major: *const anyopaque,
        compressed: *const anyopaque,
        equal: *const anyopaque,
        representation: *const anyopaque,
        representation_free: *const anyopaque,
    };
};

pub const Profile = extern struct {
    vtable: *const Table,

    const Table = extern struct {
        base: com.UnknownTable,
        identity: *const anyopaque,
        filter_add: *const fn (*Profile, u32, [*:0]const u16) callconv(.winapi) HRESULT,
        supported: *const fn (*Profile, u32, *Format, *win32.BOOL) callconv(.winapi) HRESULT,
        blocked_add: *const anyopaque,
    };
};

pub const Profiles = extern struct {
    vtable: *const Table,

    const Table = extern struct {
        base: com.UnknownTable,
        count: *const fn (*Profiles) callconv(.winapi) u32,
        profile: *const anyopaque,
        add: *const fn (*Profiles, *Profile) callconv(.winapi) HRESULT,
        find: *const anyopaque,
        remove_at: *const anyopaque,
        remove: *const anyopaque,
    };
};

pub const Queue = extern struct {
    vtable: *const Table,

    const Table = extern struct {
        base: com.UnknownTable,
        event: *const fn (*Queue, u32, ?*com.Slot) callconv(.winapi) HRESULT,
        event_begin: *const fn (
            *Queue,
            ?*com.Unknown,
            ?*com.Unknown,
        ) callconv(.winapi) HRESULT,
        event_end: *const fn (*Queue, ?*com.Unknown, ?*com.Slot) callconv(.winapi) HRESULT,
        event_pass: *const anyopaque,
        event_send: *const fn (
            *Queue,
            EventKind,
            ?*const GUID,
            HRESULT,
            ?*const com.PropertyVariant,
        ) callconv(.winapi) HRESULT,
        event_send_object: *const fn (
            *Queue,
            EventKind,
            ?*const GUID,
            HRESULT,
            ?*const com.Unknown,
        ) callconv(.winapi) HRESULT,
        shutdown: *const fn (*Queue) callconv(.winapi) HRESULT,
    };

    pub fn send(queue: *Queue, event: EventKind, value: Payload) Error!void {
        assert(event != .failure);
        assert(event.names_object() == (value == .object));

        const table = queue.vtable;

        try check(switch (value) {
            .object => |object| table.event_send_object(queue, event, &guid_null, com.ok, object),
            .variant => |variant| table.event_send(queue, event, &guid_null, com.ok, variant),
        });
    }

    pub fn send_failure(queue: *Queue, status: HRESULT) void {
        assert(failed(status));

        _ = queue.vtable.event_send(queue, .failure, &guid_null, status, null);
    }
};

pub const Reader = extern struct {
    vtable: *const Table,

    const Table = extern struct {
        base: com.UnknownTable,
        selection: *const anyopaque,
        selection_set: *const anyopaque,
        format_native: *const fn (*Reader, u32, u32, *com.Slot) callconv(.winapi) HRESULT,
        format: *const anyopaque,
        format_set: *const fn (*Reader, u32, ?*u32, *Format) callconv(.winapi) HRESULT,
        position_set: *const anyopaque,
        read: *const fn (
            *Reader,
            u32,
            u32,
            ?*u32,
            ?*u32,
            ?*i64,
            ?*com.Slot,
        ) callconv(.winapi) HRESULT,
        flush: *const anyopaque,
        service: *const anyopaque,
        attribute: *const anyopaque,
    };
};

pub const ReaderCallback = extern struct {
    vtable: *const Table,

    pub const id = guid("DEEC8D99-FA1D-4D82-84C2-2C8969944867");

    pub const Table = extern struct {
        base: com.UnknownTable,
        sample: *const fn (
            *ReaderCallback,
            HRESULT,
            u32,
            u32,
            i64,
            ?*Sample,
        ) callconv(.winapi) HRESULT,
        flushed: *const fn (*ReaderCallback, u32) callconv(.winapi) HRESULT,
        event: *const fn (*ReaderCallback, u32, ?*Event) callconv(.winapi) HRESULT,
    };
};

pub const Sample = extern struct {
    vtable: *const Table,

    pub const Table = extern struct {
        base: Attributes.Table,
        flags: *const anyopaque,
        flags_set: *const anyopaque,
        time: *const fn (*Sample, *i64) callconv(.winapi) HRESULT,
        time_set: *const fn (*Sample, i64) callconv(.winapi) HRESULT,
        duration: *const fn (*Sample, *i64) callconv(.winapi) HRESULT,
        duration_set: *const fn (*Sample, i64) callconv(.winapi) HRESULT,
        buffers_count: *const anyopaque,
        buffer_at: *const anyopaque,
        buffer: *const fn (*Sample, *com.Slot) callconv(.winapi) HRESULT,
        buffer_add: *const fn (*Sample, *Buffer) callconv(.winapi) HRESULT,
        buffer_remove: *const anyopaque,
        buffers_remove: *const anyopaque,
        content_length: *const anyopaque,
        content_copy: *const anyopaque,
    };
};

pub const Service = extern struct {
    vtable: *const Table,

    pub const id = guid("FA993888-4383-415A-A930-DD472A8CF6F7");

    pub const Table = extern struct {
        base: com.UnknownTable,
        service: *const fn (
            *Service,
            ?*const GUID,
            ?*const GUID,
            ?*com.Slot,
        ) callconv(.winapi) HRESULT,
    };
};

pub const Source = extern struct {
    vtable: *const Table,

    pub const id = guid("279A808D-AEC7-40C8-9C6B-A6B492C78A66");
    pub const id_second = guid("3C9B2EB9-86D5-4514-A394-F56664F9F0D8");

    pub const Table = extern struct {
        base: Generator.Table,
        traits: *const fn (*Source, ?*u32) callconv(.winapi) HRESULT,
        descriptor: *const fn (*Source, ?*com.Slot) callconv(.winapi) HRESULT,
        start: *const fn (
            *Source,
            ?*Descriptor,
            ?*const GUID,
            ?*const com.PropertyVariant,
        ) callconv(.winapi) HRESULT,
        stop: *const fn (*Source) callconv(.winapi) HRESULT,
        pause: *const fn (*Source) callconv(.winapi) HRESULT,
        shutdown: *const fn (*Source) callconv(.winapi) HRESULT,
        attributes: *const fn (*Source, ?*com.Slot) callconv(.winapi) HRESULT,
        stream_attributes: *const fn (*Source, u32, ?*com.Slot) callconv(.winapi) HRESULT,
        device_set: *const fn (*Source, ?*com.Unknown) callconv(.winapi) HRESULT,
    };
};

pub const Stream = extern struct {
    vtable: *const Table,

    pub const id = guid("D182108F-4EC6-443F-AA42-A71106EC825F");
    pub const id_second = guid("C5BC37D6-75C7-46A1-A132-81B5F723C20F");

    pub const Table = extern struct {
        base: Generator.Table,
        source: *const fn (*Stream, ?*com.Slot) callconv(.winapi) HRESULT,
        descriptor: *const fn (*Stream, ?*com.Slot) callconv(.winapi) HRESULT,
        request: *const fn (*Stream, ?*com.Unknown) callconv(.winapi) HRESULT,
        state_set: *const fn (*Stream, u32) callconv(.winapi) HRESULT,
        state: *const fn (*Stream, ?*u32) callconv(.winapi) HRESULT,
    };
};

pub const StreamDescriptor = extern struct {
    vtable: *const Table,

    pub const Table = extern struct {
        base: Attributes.Table,
        identity: *const anyopaque,
        handler: *const fn (*StreamDescriptor, *com.Slot) callconv(.winapi) HRESULT,
    };
};

pub const VirtualCamera = extern struct {
    vtable: *const Table,

    pub const Table = extern struct {
        base: Attributes.Table,
        source_add: *const anyopaque,
        property_add: *const anyopaque,
        registry_add: *const anyopaque,
        start: *const fn (*VirtualCamera, ?*com.Unknown) callconv(.winapi) HRESULT,
        stop: *const fn (*VirtualCamera) callconv(.winapi) HRESULT,
        remove: *const fn (*VirtualCamera) callconv(.winapi) HRESULT,
        source: *const anyopaque,
        property_send: *const anyopaque,
        event_create: *const anyopaque,
        semaphore_create: *const anyopaque,
        shutdown: *const fn (*VirtualCamera) callconv(.winapi) HRESULT,
    };
};

pub const EventKind = enum(u32) {
    failure = 1,
    source_started = 201,
    stream_started = 202,
    stream_new = 205,
    stream_updated = 206,
    source_stopped = 207,
    stream_stopped = 208,
    stream_paused = 210,
    sample = 213,
    _,

    fn names_object(event: EventKind) bool {
        comptime assert(@bitSizeOf(EventKind) == 32);

        return switch (event) {
            .sample, .stream_new, .stream_updated => true,
            else => false,
        };
    }
};

pub const Pair = packed struct(u64) {
    low: u32,
    high: u32,
};

pub const Payload = union(enum) {
    object: *const com.Unknown,
    variant: ?*const com.PropertyVariant,
};

pub const Value = union(enum) {
    class: *const GUID,
    long: u64,
    object: *const com.Unknown,
    pair: Pair,
    unsigned: u32,
};

pub const category_capture = guid("FB6C4281-0353-11D1-905F-0000C0CC16BA");
pub const error_format = com.code(0xC00D36B4);
pub const error_invalidated = com.code(0xC00D3EA2);
pub const error_not_accepting = com.code(0xC00D36B5);
pub const error_preempted = com.code(0xC00D3EA3);
pub const error_request = com.code(0xC00D36B2);
pub const error_service = com.code(0xC00D36BA);
pub const error_set_missing = com.code(0x80070492);
pub const error_shutdown = com.code(0xC00D3E85);
pub const error_stream = com.code(0xC00D36B3);
pub const error_streaming = com.code(0xC00D3704);
pub const error_time_format = com.code(0xC00D36C5);
pub const error_transition = com.code(0xC00D3E82);
pub const error_types_end = com.code(0xC00D36B9);
pub const frame_source_color: u32 = 1;
pub const guid_null = guid("00000000-0000-0000-0000-000000000000");
pub const interlace_progressive: u32 = 2;
pub const key_aspect = guid("C6376A1E-8D0A-4027-BE45-6D9A0AD39BB6");
pub const key_bitrate = guid("20332624-FB0D-4D9E-BD0D-CBF6786C102E");
pub const key_category = guid("2939E7B8-A62E-4579-B674-D4073DFABBBA");
pub const key_fixed = guid("B8EBEFAF-B718-4E04-B0A9-116775E3321B");
pub const key_frame_rate = guid("C459A2E8-3D2C-4E44-B132-FEE5156C7BB0");
pub const key_frame_size = guid("1652C33D-D6B2-4012-B834-72030849A37D");
pub const key_frame_sources = guid("17145FD1-1B2B-423C-8001-2B6833ED3588");
pub const key_identity = guid("11BD5120-D124-446B-88E6-17060257FFF9");
pub const key_independent = guid("C9173739-5E56-461C-B713-46FB995CB95F");
pub const key_interlace = guid("E2724BB8-E676-4806-B4B2-A8D6EFB44CCD");
pub const key_major = guid("48EBA18E-F8C9-4687-BF11-0A74C9F96A8F");
pub const key_matrix = guid("3E23D450-2C75-4D25-A00E-B91670D12327");
pub const key_primaries = guid("DBFBE4D7-0740-4EE0-8192-850AB0E21935");
pub const key_profiles = guid("36EBDC44-B12C-441B-89F4-08B2F41A9CFC");
pub const key_range = guid("C21B8EE5-B956-4071-8DAF-325EDF5CAB11");
pub const key_reader_callback = guid("1E3DBEAC-BB43-4C35-B507-CD644464C965");
pub const key_reader_converters_off = guid("98D5B065-1374-4847-8D5D-31520FEE7156");
pub const key_reader_latency_low = guid("9C27891A-ED7A-40E1-88E8-B22727A024EE");
pub const key_sample_bytes = guid("DAD3AB78-1990-408B-BCE2-EBA673DACC10");
pub const key_shared = guid("1CB378E9-B279-41D4-AF97-34A243E68320");
pub const key_source = guid("C60AC5FE-252A-478F-A0EF-BC8FA5F7CAD3");
pub const key_source_link = guid("58F0AAD8-22BF-4F8A-BB3D-D2C4978C6E2F");
pub const key_source_name = guid("60D0E559-52F8-4FA2-BBCE-ACDB34A8EC01");
pub const key_stride = guid("644B4E48-1E02-4516-B0EB-C01CA9D49AC6");
pub const key_subtype = guid("F7E34C9A-42E8-4714-B74B-CB29D72C35E5");
pub const key_token = guid("8294DA66-F328-4805-B551-00DEB4C57A61");
pub const key_transfer = guid("5FB0FCE9-BE5C-4935-A811-EC838F8EED93");
pub const major_video = guid("73646976-0000-0010-8000-00AA00389B71");
pub const matrix_601: u32 = 2;
pub const primaries_709: u32 = 2;
pub const profile_legacy = guid("B4894D81-62B7-4EEC-8740-80658C4A9D3E");
pub const range_limited: u32 = 2;
pub const reader_flags_end: u32 = 1 | 2;
pub const reader_stream_video: u32 = 0xFFFFFFFC;
pub const source_video = guid("8AC3587A-4AE7-42D8-99E0-0A6013EEF90F");
pub const state_paused: u32 = 1;
pub const state_running: u32 = 2;
pub const state_stopped: u32 = 0;
pub const stream_only: u32 = 0;
pub const subtype_mjpeg = guid("47504A4D-0000-0010-8000-00AA00389B71");
pub const subtype_nv12 = guid("3231564E-0000-0010-8000-00AA00389B71");
pub const subtype_yuy2 = guid("32595559-0000-0010-8000-00AA00389B71");
pub const ticks_per_second: u64 = 10_000_000;
pub const traits_live: u32 = 1;
pub const transfer_srgb: u32 = 7;

comptime {
    assert(@sizeOf(Attributes.Table) == 33 * @sizeOf(usize));
    assert(@sizeOf(Activate.Table) == 36 * @sizeOf(usize));
    assert(@sizeOf(Buffer.Table) == 8 * @sizeOf(usize));
    assert(@sizeOf(Descriptor.Table) == 38 * @sizeOf(usize));
    assert(@sizeOf(Event.Table) == 37 * @sizeOf(usize));
    assert(@sizeOf(Format.Table) == 38 * @sizeOf(usize));
    assert(@sizeOf(Generator.Table) == 7 * @sizeOf(usize));
    assert(@sizeOf(Handler.Table) == 9 * @sizeOf(usize));
    assert(@sizeOf(Queue.Table) == 10 * @sizeOf(usize));
    assert(@sizeOf(Sample.Table) == 47 * @sizeOf(usize));
    assert(@sizeOf(Source.Table) == 16 * @sizeOf(usize));
    assert(@sizeOf(Stream.Table) == 12 * @sizeOf(usize));
    assert(@sizeOf(Reader.Table) == 13 * @sizeOf(usize));
    assert(@sizeOf(ReaderCallback.Table) == 6 * @sizeOf(usize));
    assert(@sizeOf(StreamDescriptor.Table) == 35 * @sizeOf(usize));
    assert(@sizeOf(VirtualCamera.Table) == 44 * @sizeOf(usize));
}

pub fn check(status: HRESULT) Error!void {
    comptime assert(!failed(com.ok));

    if (failed(status)) return error.MediaRefused;
}

pub fn ForwarderType(comptime Owner: type, comptime options: ForwarderOptions) type {
    comptime assert(@hasField(Owner, options.face));
    comptime assert(@hasField(Owner, options.target));

    return struct {
        pub const table: options.Table = build: {
            var result: options.Table = undefined;

            result.base = com.FaceType(Owner, options.face).base;

            for (@typeInfo(options.Table).@"struct".field_names[1..]) |method| {
                @field(result, method) = MethodType(Owner, options, method).call;
            }

            break :build result;
        };
    };
}

pub const ForwarderOptions = struct {
    Table: type,
    face: []const u8,
    target: []const u8,
};

fn MethodType(
    comptime Owner: type,
    comptime options: ForwarderOptions,
    comptime method: []const u8,
) type {
    const Function = @typeInfo(@FieldType(options.Table, method)).pointer.child;
    const types = @typeInfo(Function).@"fn".param_types;
    const Target = @FieldType(Owner, options.target);

    comptime assert(types.len >= 1);
    comptime assert(types.len <= 5);
    comptime assert(options.face.len > 0);
    comptime assert(method.len > 0);

    return struct {
        const Self = types[0].?;

        const call: *const Function = switch (types.len) {
            1 => forward_0,
            2 => forward_1,
            3 => forward_2,
            4 => forward_3,
            5 => forward_4,
            else => unreachable,
        };

        fn target_of(self: Self) Target {
            comptime assert(@offsetOf(@typeInfo(Self).pointer.child, "vtable") == 0);

            return @field(com.FaceType(Owner, options.face).owner(@ptrCast(self)), options.target);
        }

        fn forward_0(self: Self) callconv(.winapi) HRESULT {
            return @field(target_of(self).vtable, method)(target_of(self));
        }

        fn forward_1(self: Self, first: types[1].?) callconv(.winapi) HRESULT {
            return @field(target_of(self).vtable, method)(target_of(self), first);
        }

        fn forward_2(
            self: Self,
            first: types[1].?,
            second: types[2].?,
        ) callconv(.winapi) HRESULT {
            return @field(target_of(self).vtable, method)(target_of(self), first, second);
        }

        fn forward_3(
            self: Self,
            first: types[1].?,
            second: types[2].?,
            third: types[3].?,
        ) callconv(.winapi) HRESULT {
            return @field(target_of(self).vtable, method)(target_of(self), first, second, third);
        }

        fn forward_4(
            self: Self,
            first: types[1].?,
            second: types[2].?,
            third: types[3].?,
            fourth: types[4].?,
        ) callconv(.winapi) HRESULT {
            return @field(target_of(self).vtable, method)(
                target_of(self),
                first,
                second,
                third,
                fourth,
            );
        }
    };
}

pub fn RefusalType(comptime Owner: type, comptime field: []const u8) type {
    comptime assert(@FieldType(Owner, field) == Control);

    return struct {
        pub const table: Control.Table = .{
            .base = com.FaceType(Owner, field).base,
            .property = refuse,
            .method = refuse,
            .event = refuse,
        };

        fn refuse(
            _: *Control,
            _: ?*const anyopaque,
            _: u32,
            _: ?*anyopaque,
            _: u32,
            returned: ?*u32,
        ) callconv(.winapi) HRESULT {
            comptime assert(failed(error_set_missing));

            if (returned) |count| count.* = 0;

            return error_set_missing;
        }
    };
}

const testing = std.testing;

test Pair {
    const pair: Pair = .{ .high = 1920, .low = 1080 };

    try testing.expectEqual(@as(u64, 1920 << 32 | 1080), @as(u64, @bitCast(pair)));
}
