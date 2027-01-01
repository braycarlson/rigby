const std = @import("std");

const bounded = @import("bounded");

const assert = std.debug.assert;

pub const DeviceError = error{
    DeviceBusy,
    DeviceLost,
    DeviceUnavailable,
    FormatRejected,
    RequestFailed,
};

pub const PlatformError = error{
    ControlUnavailable,
    WaitFailed,
};

pub const FolderError = error{FolderUnavailable};
pub const WaitError = error{WaitFailed};

pub const Wait = struct {
    descriptor: ?Descriptor,
    timeout_ms: i32,
};

pub const Wakeup = struct {
    descriptor: bool,
    woken: bool,
};

pub const Requests = packed struct(u8) {
    preview: bool = false,
    reconfigure: bool = false,
    stop: bool = false,
    update: bool = false,
    padding: u4 = 0,

    pub const none: Requests = .{};

    pub fn empty(requests: Requests) bool {
        assert(requests.padding == 0);

        return @as(u8, @bitCast(requests)) == 0;
    }
};

pub const Consumers = union(enum) {
    count: u32,
    pending,
};

pub const Coverage = enum(u8) {
    unknown = 0,
    covered = 1,
    blocked = 2,
    refused = 3,
};

pub const Device = struct {
    capture: bool,
    kind: Kind,
    name: Name,
    path: Path,
};

pub const Fourcc = enum(u32) {
    mjpeg = fourcc_encode("MJPG"),
    nv12 = fourcc_encode("NV12"),
    yuyv = fourcc_encode("YUYV"),
    _,
};

pub const Frame = struct {
    bytes: []const u8,
    index: u32,
    sequence: u32,
    skipped: u32,
};

pub const Interval = struct {
    numerator: u32,
    denominator: u32,
};

pub const Kind = enum {
    camera,
    loopback,
};

pub const Mode = struct {
    format: Fourcc,
    height: u32,
    interval: Interval,
    width: u32,
};

pub const Ready = struct {
    consumers: bool,
    control: bool,
    frame: bool,
};

pub const Take = union(enum) {
    frame: Frame,
    pending,
};

pub const Write = enum {
    dropped,
    written,
};

pub const Descriptor = std.Io.File.Handle;
pub const Devices = bounded.ArrayType(Device, device_count_max);
pub const Modes = bounded.ArrayType(Mode, mode_count_max);
pub const Name = bounded.BufferType(name_bytes_max);
pub const Path = bounded.BufferType(path_bytes_max);
pub const ProgramBuffer = [program_bytes_max]u8;
pub const buffer_count: u32 = 4;
pub const buffer_count_max: u32 = 32;
pub const page_bytes = std.heap.page_size_min;
pub const device_count_max: u32 = 16;
pub const frame_height_max: u32 = 4096;
pub const frame_width_max: u32 = 4096;
pub const mode_count_max: u32 = 256;
pub const name_bytes_max: u32 = 64;
pub const packed_bytes_per_pixel: u32 = 2;
pub const path_bytes_max: u32 = 512;
pub const program_bytes_max: u32 = 4096;

comptime {
    assert(buffer_count >= 2);
    assert(buffer_count_max >= buffer_count);
    assert(device_count_max >= 2);
    assert(mode_count_max > 0);
    assert(path_bytes_max >= "/dev/video63".len);
    assert(program_bytes_max >= path_bytes_max);
    assert(frame_width_max * frame_height_max * packed_bytes_per_pixel <= 64 * 1024 * 1024);
}

pub fn descriptor_decode(encoded: u64) Descriptor {
    assert(encoded <= std.math.maxInt(i64));

    const result: Descriptor = switch (@typeInfo(Descriptor)) {
        .int => @intCast(encoded),
        .pointer => handle: {
            assert(encoded != 0);

            break :handle std.mem.bytesToValue(Descriptor, std.mem.asBytes(&encoded));
        },
        else => comptime unreachable,
    };

    assert(descriptor_valid(result));
    assert(descriptor_encode(result) == encoded);

    return result;
}

pub fn descriptor_encode(descriptor: Descriptor) u64 {
    assert(descriptor_valid(descriptor));

    return switch (@typeInfo(Descriptor)) {
        .int => @intCast(descriptor),
        .pointer => @intFromPtr(descriptor),
        else => comptime unreachable,
    };
}

pub fn descriptor_valid(descriptor: Descriptor) bool {
    comptime assert(@sizeOf(@TypeOf(descriptor)) <= @sizeOf(u64));

    return switch (@typeInfo(Descriptor)) {
        .int => descriptor >= 0,
        .pointer => @intFromPtr(descriptor) != std.math.maxInt(usize),
        else => comptime unreachable,
    };
}

pub fn fourcc_encode(text: *const [4]u8) u32 {
    for (text) |byte| assert(std.ascii.isPrint(byte));

    const result = std.mem.readInt(u32, text, .little);

    assert(result != 0);

    return result;
}

pub fn packed_black_fill(bytes: []u8) void {
    assert(bytes.len > 0);
    assert(bytes.len % 4 == 0);

    const black = std.mem.readInt(u32, &.{ 16, 128, 16, 128 }, .little);

    for (std.mem.bytesAsSlice(u32, bytes)) |*word| word.* = black;
}

pub fn packed_bytes(mode: *const Mode) u32 {
    assert(mode.width > 0);
    assert(mode.width <= frame_width_max);
    assert(mode.height > 0);
    assert(mode.height <= frame_height_max);

    const result = mode.width * mode.height * packed_bytes_per_pixel;

    assert(result % packed_bytes_per_pixel == 0);

    return result;
}

pub fn assert_backend(comptime Backend: type) void {
    comptime {
        assert_lifecycle(Backend);
        assert_camera(Backend);
        assert_loopback(Backend);
    }
}

fn assert_lifecycle(comptime Backend: type) void {
    assert(@typeInfo(Backend) == .@"struct");

    require_declaration(Backend, "Options");

    switch (@typeInfo(Backend.Options)) {
        .@"struct" => {},
        else => @compileError("rigby backend " ++ @typeName(Backend) ++ ".Options is not a struct"),
    }

    require_method(Backend, "init", fn (*Backend, *const Backend.Options) PlatformError!void);
    require_method(Backend, "deinit", fn (*Backend) void);
    require_method(Backend, "devices_discover", fn (*Backend, *Devices) void);
    require_method(Backend, "wait", fn (*Backend) PlatformError!Ready);
    require_method(Backend, "control_signal", fn (*Backend, Requests) void);
    require_method(Backend, "control_take", fn (*Backend) Requests);
    require_method(Backend, "memory_remove", fn (*Backend, []align(page_bytes) u8) void);
}

fn assert_camera(comptime Backend: type) void {
    assert(@typeInfo(Backend) == .@"struct");

    require_method(Backend, "camera_close", fn (*Backend) void);
    require_method(Backend, "camera_give", fn (*Backend, *const Frame) DeviceError!void);
    require_method(Backend, "camera_modes", fn (*Backend, *Modes) DeviceError!void);
    require_method(Backend, "camera_open", fn (*Backend, *const Path) DeviceError!void);
    require_method(Backend, "camera_start", fn (*Backend, *const Mode) DeviceError!void);
    require_method(Backend, "camera_stop", fn (*Backend) void);
    require_method(Backend, "camera_take", fn (*Backend) DeviceError!Take);
}

fn assert_loopback(comptime Backend: type) void {
    assert(@typeInfo(Backend) == .@"struct");

    require_method(Backend, "loopback_close", fn (*Backend) void);
    require_method(Backend, "loopback_configure", fn (*Backend, *const Mode) DeviceError!void);
    require_method(Backend, "loopback_consumers", fn (*Backend) DeviceError!Consumers);
    require_method(Backend, "loopback_open", fn (*Backend, *const Path) DeviceError!void);
    require_method(Backend, "loopback_watch", fn (*Backend) DeviceError!void);
    require_method(Backend, "loopback_write", fn (*Backend, []const u8) DeviceError!Write);
}

fn require_declaration(comptime Backend: type, comptime name: []const u8) void {
    assert(name.len > 0);
    assert(std.mem.findScalar(u8, name, '.') == null);

    if (!@hasDecl(Backend, name)) {
        @compileError("rigby backend " ++ @typeName(Backend) ++ " is missing '" ++ name ++ "'");
    }
}

fn require_method(
    comptime Backend: type,
    comptime name: []const u8,
    comptime Signature: type,
) void {
    assert(name.len > 0);
    assert(@typeInfo(Signature) == .@"fn");

    require_declaration(Backend, name);

    const Actual = @TypeOf(@field(Backend, name));

    if (Actual != Signature) {
        @compileError(
            "rigby backend " ++ @typeName(Backend) ++ "." ++ name ++ " has type " ++
                @typeName(Actual) ++ ", expected " ++ @typeName(Signature),
        );
    }
}

const testing = std.testing;

test "a descriptor crosses to another process as an integer and comes back the same" {
    const descriptor = std.Io.File.stdin().handle;

    try testing.expect(descriptor_valid(descriptor));
    try testing.expectEqual(descriptor, descriptor_decode(descriptor_encode(descriptor)));
}

test fourcc_encode {
    try testing.expectEqual(@as(u32, 0x56595559), fourcc_encode("YUYV"));
    try testing.expectEqual(@as(u32, 0x47504a4d), fourcc_encode("MJPG"));
    try testing.expectEqual(@as(u32, 0x56595559), @backingInt(Fourcc.yuyv));
    try testing.expectEqual(@as(u32, 0x47504a4d), @backingInt(Fourcc.mjpeg));
    try testing.expectEqual(@as(u32, 0x3231564e), @backingInt(Fourcc.nv12));
}

test packed_bytes {
    const mode: Mode = .{
        .format = .yuyv,
        .height = 480,
        .interval = .{ .numerator = 1, .denominator = 30 },
        .width = 640,
    };

    try testing.expectEqual(@as(u32, 614400), packed_bytes(&mode));
}
