const std = @import("std");

const platform = @import("../platform.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.cuda);

pub const Address = u64;
pub const Handle = u64;
pub const Library = platform.Native.Library;
pub const Result = i32;

pub const Error = error{
    DriverFailed,
    DriverMissing,
    SymbolMissing,
};

pub const Parameters = extern struct {
    arguments: u64,
};

pub const Scheduling = enum(u32) {
    blocking = 0x04,
    spin = 0x01,
};

pub const Driver = struct {
    context_primary_flags_set: *const fn (device: i32, flags: u32) callconv(.c) Result,
    context_primary_release: *const fn (device: i32) callconv(.c) Result,
    context_primary_retain: *const fn (context: *Handle, device: i32) callconv(.c) Result,
    context_primary_state: *const fn (device: i32, flags: *u32, active: *i32) callconv(.c) Result,
    context_set_current: *const fn (context: Handle) callconv(.c) Result,
    device_attribute: *const fn (value: *i32, attribute: i32, device: i32) callconv(.c) Result,
    device_get: *const fn (device: *i32, ordinal: i32) callconv(.c) Result,
    event_create: *const fn (event: *Handle, flags: u32) callconv(.c) Result,
    event_destroy: *const fn (event: Handle) callconv(.c) Result,
    event_elapsed: *const fn (milliseconds: *f32, start: Handle, end: Handle) callconv(.c) Result,
    event_query: *const fn (event: Handle) callconv(.c) Result,
    event_record: *const fn (event: Handle, stream: Handle) callconv(.c) Result,
    event_synchronize: *const fn (event: Handle) callconv(.c) Result,
    function_attribute: *const fn (
        value: *i32,
        attribute: i32,
        function: Handle,
    ) callconv(.c) Result,
    graph_destroy: *const fn (graph: Handle) callconv(.c) Result,
    graph_executable_destroy: *const fn (executable: Handle) callconv(.c) Result,
    graph_instantiate: *const fn (
        executable: *Handle,
        graph: Handle,
        flags: u64,
    ) callconv(.c) Result,
    graph_launch: *const fn (executable: Handle, stream: Handle) callconv(.c) Result,
    host_allocate: *const fn (address: *?*anyopaque, size: u64, flags: u32) callconv(.c) Result,
    host_free: *const fn (address: ?*anyopaque) callconv(.c) Result,
    host_register: *const fn (address: ?*anyopaque, size: u64, flags: u32) callconv(.c) Result,
    host_unregister: *const fn (address: ?*anyopaque) callconv(.c) Result,
    init: *const fn (flags: u32) callconv(.c) Result,
    launch: *const fn (
        function: Handle,
        grid_x: u32,
        grid_y: u32,
        grid_z: u32,
        block_x: u32,
        block_y: u32,
        block_z: u32,
        shared_bytes: u32,
        stream: Handle,
        parameters: *const Parameters,
        extra: u64,
    ) callconv(.c) Result,
    memory_allocate: *const fn (address: *Address, size: u64) callconv(.c) Result,
    memory_free: *const fn (address: Address) callconv(.c) Result,
    memory_read: *const fn (target: ?*anyopaque, source: Address, size: u64) callconv(.c) Result,
    memory_read_async: *const fn (
        target: ?*anyopaque,
        source: Address,
        size: u64,
        stream: Handle,
    ) callconv(.c) Result,
    memory_set_bytes_async: *const fn (
        target: Address,
        value: u8,
        count: u64,
        stream: Handle,
    ) callconv(.c) Result,
    memory_set_u16_async: *const fn (
        target: Address,
        value: u16,
        count: u64,
        stream: Handle,
    ) callconv(.c) Result,
    memory_set_u32_async: *const fn (
        target: Address,
        value: u32,
        count: u64,
        stream: Handle,
    ) callconv(.c) Result,
    memory_write: *const fn (
        target: Address,
        source: ?*const anyopaque,
        size: u64,
    ) callconv(.c) Result,
    memory_write_async: *const fn (
        target: Address,
        source: ?*const anyopaque,
        size: u64,
        stream: Handle,
    ) callconv(.c) Result,
    module_function: *const fn (
        function: *Handle,
        module: Handle,
        name: [*:0]const u8,
    ) callconv(.c) Result,
    module_load: *const fn (module: *Handle, image: ?*const anyopaque) callconv(.c) Result,
    module_unload: *const fn (module: Handle) callconv(.c) Result,
    stream_capture_begin: *const fn (stream: Handle, mode: i32) callconv(.c) Result,
    stream_capture_end: *const fn (stream: Handle, graph: *Handle) callconv(.c) Result,
    stream_create: *const fn (stream: *Handle, flags: u32) callconv(.c) Result,
    stream_destroy: *const fn (stream: Handle) callconv(.c) Result,
    stream_synchronize: *const fn (stream: Handle) callconv(.c) Result,

    pub fn check(driver: *const Driver, result: Result) Error!void {
        assert(result >= 0);
        assert(@intFromPtr(driver.init) != @intFromPtr(driver.launch));

        if (result == 0) return;

        log.err("the CUDA driver returned {s} ({d})", .{ result_name(result), result });

        return error.DriverFailed;
    }
};

pub fn result_name(result: Result) []const u8 {
    return switch (result) {
        1 => "CUDA_ERROR_INVALID_VALUE",
        2 => "CUDA_ERROR_OUT_OF_MEMORY",
        3 => "CUDA_ERROR_NOT_INITIALIZED",
        4 => "CUDA_ERROR_DEINITIALIZED",
        100 => "CUDA_ERROR_NO_DEVICE",
        101 => "CUDA_ERROR_INVALID_DEVICE",
        200 => "CUDA_ERROR_INVALID_IMAGE",
        201 => "CUDA_ERROR_INVALID_CONTEXT",
        209 => "CUDA_ERROR_NO_BINARY_FOR_GPU",
        218 => "CUDA_ERROR_INVALID_PTX",
        222 => "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
        400 => "CUDA_ERROR_INVALID_HANDLE",
        500 => "CUDA_ERROR_NOT_FOUND",
        600 => "CUDA_ERROR_NOT_READY",
        700 => "CUDA_ERROR_ILLEGAL_ADDRESS",
        701 => "CUDA_ERROR_LAUNCH_OUT_OF_RESOURCES",
        702 => "CUDA_ERROR_LAUNCH_TIMEOUT",
        715 => "CUDA_ERROR_ILLEGAL_INSTRUCTION",
        719 => "CUDA_ERROR_LAUNCH_FAILED",
        900 => "CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED",
        901 => "CUDA_ERROR_STREAM_CAPTURE_INVALIDATED",
        else => "an unlisted CUDA error",
    };
}

const Symbol = struct {
    field: []const u8,
    name: [:0]const u8,
};

const symbols = [_]Symbol{
    .{ .field = "context_primary_flags_set", .name = "cuDevicePrimaryCtxSetFlags_v2" },
    .{ .field = "context_primary_release", .name = "cuDevicePrimaryCtxRelease_v2" },
    .{ .field = "context_primary_retain", .name = "cuDevicePrimaryCtxRetain" },
    .{ .field = "context_primary_state", .name = "cuDevicePrimaryCtxGetState" },
    .{ .field = "context_set_current", .name = "cuCtxSetCurrent" },
    .{ .field = "device_attribute", .name = "cuDeviceGetAttribute" },
    .{ .field = "device_get", .name = "cuDeviceGet" },
    .{ .field = "event_create", .name = "cuEventCreate" },
    .{ .field = "event_destroy", .name = "cuEventDestroy_v2" },
    .{ .field = "event_elapsed", .name = "cuEventElapsedTime" },
    .{ .field = "event_query", .name = "cuEventQuery" },
    .{ .field = "event_record", .name = "cuEventRecord" },
    .{ .field = "event_synchronize", .name = "cuEventSynchronize" },
    .{ .field = "function_attribute", .name = "cuFuncGetAttribute" },
    .{ .field = "graph_destroy", .name = "cuGraphDestroy" },
    .{ .field = "graph_executable_destroy", .name = "cuGraphExecDestroy" },
    .{ .field = "graph_instantiate", .name = "cuGraphInstantiateWithFlags" },
    .{ .field = "graph_launch", .name = "cuGraphLaunch" },
    .{ .field = "host_allocate", .name = "cuMemHostAlloc" },
    .{ .field = "host_free", .name = "cuMemFreeHost" },
    .{ .field = "host_register", .name = "cuMemHostRegister_v2" },
    .{ .field = "host_unregister", .name = "cuMemHostUnregister" },
    .{ .field = "init", .name = "cuInit" },
    .{ .field = "launch", .name = "cuLaunchKernel" },
    .{ .field = "memory_allocate", .name = "cuMemAlloc_v2" },
    .{ .field = "memory_free", .name = "cuMemFree_v2" },
    .{ .field = "memory_read", .name = "cuMemcpyDtoH_v2" },
    .{ .field = "memory_read_async", .name = "cuMemcpyDtoHAsync_v2" },
    .{ .field = "memory_set_bytes_async", .name = "cuMemsetD8Async" },
    .{ .field = "memory_set_u16_async", .name = "cuMemsetD16Async" },
    .{ .field = "memory_set_u32_async", .name = "cuMemsetD32Async" },
    .{ .field = "memory_write", .name = "cuMemcpyHtoD_v2" },
    .{ .field = "memory_write_async", .name = "cuMemcpyHtoDAsync_v2" },
    .{ .field = "module_function", .name = "cuModuleGetFunction" },
    .{ .field = "module_load", .name = "cuModuleLoadData" },
    .{ .field = "module_unload", .name = "cuModuleUnload" },
    .{ .field = "stream_capture_begin", .name = "cuStreamBeginCapture_v2" },
    .{ .field = "stream_capture_end", .name = "cuStreamEndCapture" },
    .{ .field = "stream_create", .name = "cuStreamCreate" },
    .{ .field = "stream_destroy", .name = "cuStreamDestroy_v2" },
    .{ .field = "stream_synchronize", .name = "cuStreamSynchronize" },
};

pub const library_name = platform.Native.cuda_library_name;
pub const scheduling_mask: u32 = 0x07;

comptime {
    assert(symbols.len == @typeInfo(Driver).@"struct".field_names.len);
    assert(@sizeOf(Address) == 8);
}

pub const capability_min: u32 = 61;
const attribute_capability_major: i32 = 75;
const attribute_capability_minor: i32 = 76;

pub fn probe() bool {
    assert(library_name.len > 0);
    assert(capability_min >= 10);

    var library = library_open() catch |err| switch (err) {
        error.DriverMissing => return false,
    };

    defer library.close();

    const driver = load(&library) catch |err| switch (err) {
        error.DriverFailed, error.DriverMissing, error.SymbolMissing => return false,
    };

    if (driver.init(0) != 0) return false;

    var device: i32 = 0;

    if (driver.device_get(&device, 0) != 0) return false;

    var major: i32 = 0;
    var minor: i32 = 0;

    if (driver.device_attribute(&major, attribute_capability_major, device) != 0) return false;
    if (driver.device_attribute(&minor, attribute_capability_minor, device) != 0) return false;
    if (major < 0) return false;
    if (minor < 0) return false;

    const capability: u32 = @intCast(major * 10 + minor);

    return capability >= capability_min;
}

pub fn library_open() error{DriverMissing}!Library {
    return Library.open(library_name) catch return error.DriverMissing;
}

pub fn load(library: *Library) Error!Driver {
    assert(symbols.len > 0);
    assert(symbols.len < 64);
    assert(library_name.len > 0);

    var driver: Driver = undefined;
    var resolved: u32 = 0;

    inline for (symbols) |symbol| {
        const Field = @FieldType(Driver, symbol.field);

        @field(driver, symbol.field) = library.lookup(Field, symbol.name) orelse {
            log.err("{s} lacks {s}", .{ library_name, symbol.name });

            return error.SymbolMissing;
        };

        resolved += 1;
    }

    assert(resolved == symbols.len);

    return driver;
}
