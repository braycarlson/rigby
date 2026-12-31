const std = @import("std");

const assert = std.debug.assert;

const control = std.os.linux.IOCTL;

pub const Capability = extern struct {
    driver: [16]u8,
    card: [32]u8,
    bus_information: [32]u8,
    version: u32,
    capabilities: u32,
    device_capabilities: u32,
    reserved: [3]u32,
};

pub const FormatDescription = extern struct {
    index: u32,
    buffer_type: u32,
    flags: u32,
    description: [32]u8,
    pixel_format: u32,
    media_bus_code: u32,
    reserved: [3]u32,
};

pub const FrameSizeDiscrete = extern struct {
    width: u32,
    height: u32,
};

pub const FrameSizeStepwise = extern struct {
    width_min: u32,
    width_max: u32,
    width_step: u32,
    height_min: u32,
    height_max: u32,
    height_step: u32,
};

pub const FrameSizeEnumeration = extern struct {
    index: u32,
    pixel_format: u32,
    size_type: u32,
    size: extern union {
        discrete: FrameSizeDiscrete,
        stepwise: FrameSizeStepwise,
    },
    reserved: [2]u32,
};

pub const Fraction = extern struct {
    numerator: u32,
    denominator: u32,
};

pub const FrameIntervalStepwise = extern struct {
    minimum: Fraction,
    maximum: Fraction,
    step: Fraction,
};

pub const FrameIntervalEnumeration = extern struct {
    index: u32,
    pixel_format: u32,
    width: u32,
    height: u32,
    interval_type: u32,
    interval: extern union {
        discrete: Fraction,
        stepwise: FrameIntervalStepwise,
    },
    reserved: [2]u32,
};

pub const PixelFormat = extern struct {
    width: u32,
    height: u32,
    pixel_format: u32,
    field: u32,
    line_bytes: u32,
    image_bytes: u32,
    color_space: u32,
    private: u32,
    flags: u32,
    encoding: u32,
    quantization: u32,
    transfer_function: u32,
};

pub const Format = extern struct {
    buffer_type: u32,
    format: extern union {
        pixel: PixelFormat,
        raw: [200]u8,
    } align(8),
};

pub const RequestBuffers = extern struct {
    count: u32,
    buffer_type: u32,
    memory: u32,
    capabilities: u32,
    flags: u8,
    reserved: [3]u8,
};

pub const Timecode = extern struct {
    kind: u32,
    flags: u32,
    frames: u8,
    seconds: u8,
    minutes: u8,
    hours: u8,
    user_bits: [4]u8,
};

pub const Timeval = extern struct {
    seconds: i64,
    microseconds: i64,
};

pub const Buffer = extern struct {
    index: u32,
    buffer_type: u32,
    used_bytes: u32,
    flags: u32,
    field: u32,
    timestamp: Timeval,
    timecode: Timecode,
    sequence: u32,
    memory: u32,
    location: extern union {
        offset: u32,
        user_pointer: u64,
        planes: u64,
        descriptor: i32,
    },
    length: u32,
    reserved_second: u32,
    request: extern union {
        descriptor: i32,
        reserved: u32,
    },
};

pub const EventSubscription = extern struct {
    event_type: u32,
    id: u32,
    flags: u32,
    reserved: [5]u32,
};

pub const Timespec = extern struct {
    seconds: i64,
    nanoseconds: i64,
};

pub const Event = extern struct {
    event_type: u32,
    payload: [64]u8 align(8),
    pending: u32,
    sequence: u32,
    timestamp: Timespec,
    id: u32,
    reserved: [8]u32,
};

pub const CaptureParameters = extern struct {
    capability: u32,
    capture_mode: u32,
    time_per_frame: Fraction,
    extended_mode: u32,
    read_buffers: u32,
    reserved: [4]u32,
};

pub const OutputParameters = extern struct {
    capability: u32,
    output_mode: u32,
    time_per_frame: Fraction,
    extended_mode: u32,
    write_buffers: u32,
    reserved: [4]u32,
};

pub const StreamParameters = extern struct {
    buffer_type: u32,
    parameters: extern union {
        capture: CaptureParameters,
        output: OutputParameters,
        raw: [200]u8,
    },
};

pub const buffer_type_capture: u32 = 1;
pub const buffer_type_output: u32 = 2;
pub const capability_capture: u32 = 0x00000001;
pub const capability_device: u32 = 0x80000000;
pub const capability_output: u32 = 0x00000002;
pub const capability_streaming: u32 = 0x04000000;
pub const color_space_srgb: u32 = 8;
pub const driver_loopback = "v4l2 loopback";
pub const event_private_start: u32 = 0x08000000;
pub const event_client_usage: u32 = event_private_start + 0x08E00000 + 1;
pub const event_send_initial: u32 = 1;
pub const field_none: u32 = 1;
pub const interval_discrete: u32 = 1;
pub const memory_map: u32 = 1;
pub const request_buffer_dequeue = control.IOWR('V', 17, Buffer);
pub const request_buffer_query = control.IOWR('V', 9, Buffer);
pub const request_buffer_queue = control.IOWR('V', 15, Buffer);
pub const request_buffers_request = control.IOWR('V', 8, RequestBuffers);
pub const request_capability_query = control.IOR('V', 0, Capability);
pub const request_event_dequeue = control.IOR('V', 89, Event);
pub const request_event_subscribe = control.IOW('V', 90, EventSubscription);
pub const request_format_enumerate = control.IOWR('V', 2, FormatDescription);
pub const request_format_set = control.IOWR('V', 5, Format);
pub const request_frame_intervals_enumerate = control.IOWR('V', 75, FrameIntervalEnumeration);
pub const request_frame_sizes_enumerate = control.IOWR('V', 74, FrameSizeEnumeration);
pub const request_parameters_set = control.IOWR('V', 22, StreamParameters);
pub const request_stream_off = control.IOW('V', 19, i32);
pub const request_stream_on = control.IOW('V', 18, i32);
pub const size_discrete: u32 = 1;

comptime {
    assert(@sizeOf(Capability) == 104);
    assert(@sizeOf(FormatDescription) == 64);
    assert(@sizeOf(FrameSizeEnumeration) == 44);
    assert(@sizeOf(FrameIntervalEnumeration) == 52);
    assert(@sizeOf(PixelFormat) == 48);
    assert(@sizeOf(Format) == 208);
    assert(@sizeOf(RequestBuffers) == 20);
    assert(@sizeOf(Timecode) == 16);
    assert(@sizeOf(Buffer) == 88);
    assert(@sizeOf(EventSubscription) == 32);
    assert(@sizeOf(Event) == 136);
    assert(@sizeOf(CaptureParameters) == 40);
    assert(@sizeOf(OutputParameters) == 40);
    assert(@sizeOf(StreamParameters) == 204);
}

pub fn text_of(bytes: []const u8) []const u8 {
    assert(bytes.len > 0);

    const length = std.mem.findScalar(u8, bytes, 0) orelse bytes.len;

    assert(length <= bytes.len);

    return bytes[0..length];
}

pub fn device_capabilities_of(capability: *const Capability) u32 {
    assert(capability.driver[0] != 0);

    const result = if (capability.capabilities & capability_device == 0)
        capability.capabilities
    else
        capability.device_capabilities;

    assert(result & capability_device == 0);

    return result;
}

const testing = std.testing;

test "the field offsets match the kernel header" {
    try testing.expectEqual(@as(usize, 84), @offsetOf(Capability, "capabilities"));
    try testing.expectEqual(@as(usize, 88), @offsetOf(Capability, "device_capabilities"));
    try testing.expectEqual(@as(usize, 44), @offsetOf(FormatDescription, "pixel_format"));
    try testing.expectEqual(@as(usize, 12), @offsetOf(FrameSizeEnumeration, "size"));
    try testing.expectEqual(@as(usize, 20), @offsetOf(FrameIntervalEnumeration, "interval"));
    try testing.expectEqual(@as(usize, 8), @offsetOf(Format, "format"));
    try testing.expectEqual(@as(usize, 24), @offsetOf(Buffer, "timestamp"));
    try testing.expectEqual(@as(usize, 56), @offsetOf(Buffer, "sequence"));
    try testing.expectEqual(@as(usize, 60), @offsetOf(Buffer, "memory"));
    try testing.expectEqual(@as(usize, 64), @offsetOf(Buffer, "location"));
    try testing.expectEqual(@as(usize, 72), @offsetOf(Buffer, "length"));
    try testing.expectEqual(@as(usize, 8), @offsetOf(Event, "payload"));
    try testing.expectEqual(@as(usize, 72), @offsetOf(Event, "pending"));
    try testing.expectEqual(@as(usize, 80), @offsetOf(Event, "timestamp"));
    try testing.expectEqual(@as(usize, 96), @offsetOf(Event, "id"));
    try testing.expectEqual(@as(usize, 4), @offsetOf(StreamParameters, "parameters"));
    try testing.expectEqual(@as(usize, 8), @offsetOf(CaptureParameters, "time_per_frame"));
    try testing.expectEqual(@as(usize, 8), @offsetOf(OutputParameters, "time_per_frame"));
}

test "the request codes match the kernel header" {
    try testing.expectEqual(@as(u32, 0x80685600), request_capability_query);
    try testing.expectEqual(@as(u32, 0xc0405602), request_format_enumerate);
    try testing.expectEqual(@as(u32, 0xc0d05605), request_format_set);
    try testing.expectEqual(@as(u32, 0xc0145608), request_buffers_request);
    try testing.expectEqual(@as(u32, 0xc0585609), request_buffer_query);
    try testing.expectEqual(@as(u32, 0xc058560f), request_buffer_queue);
    try testing.expectEqual(@as(u32, 0xc0585611), request_buffer_dequeue);
    try testing.expectEqual(@as(u32, 0x40045612), request_stream_on);
    try testing.expectEqual(@as(u32, 0x40045613), request_stream_off);
    try testing.expectEqual(@as(u32, 0xc0cc5616), request_parameters_set);
    try testing.expectEqual(@as(u32, 0xc02c564a), request_frame_sizes_enumerate);
    try testing.expectEqual(@as(u32, 0xc034564b), request_frame_intervals_enumerate);
    try testing.expectEqual(@as(u32, 0x80885659), request_event_dequeue);
    try testing.expectEqual(@as(u32, 0x4020565a), request_event_subscribe);
}

test "the loopback client usage event sits at the driver's private offset" {
    try testing.expectEqual(@as(u32, 0x10e00001), event_client_usage);
}

test text_of {
    try testing.expectEqualStrings("uvcvideo", text_of("uvcvideo\x00\x00\x00\x00\x00\x00\x00\x00"));
    try testing.expectEqualStrings("full", text_of("full"));
}

test "device capabilities come from the device field when the driver sets it" {
    var capability = std.mem.zeroes(Capability);

    capability.driver[0] = 'x';
    capability.capabilities = capability_device | capability_capture | capability_output;
    capability.device_capabilities = capability_capture | capability_streaming;

    try testing.expectEqual(
        capability_capture | capability_streaming,
        device_capabilities_of(&capability),
    );

    capability.capabilities = capability_output;

    try testing.expectEqual(capability_output, device_capabilities_of(&capability));
}
