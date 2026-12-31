const std = @import("std");

const com = @import("com.zig");

const assert = std.debug.assert;

pub const BOOL = i32;
pub const HANDLE = std.Io.File.Handle;
pub const HCMNOTIFICATION = *opaque {};
pub const HMODULE = *opaque {};
pub const HKEY = enum(u64) {
    current_user = 0xFFFFFFFF80000001,
    local_machine = 0xFFFFFFFF80000002,
};
pub const HLOCAL = *opaque {};
pub const HRESULT = i32;
pub const HWND = *opaque {};
pub const CM_CALLBACK = *const fn (
    notification: ?HCMNOTIFICATION,
    context: ?*anyopaque,
    action: u32,
    data: *const anyopaque,
    data_bytes: u32,
) callconv(.winapi) u32;
pub const FALSE: BOOL = 0;
pub const TRUE: BOOL = 1;
pub const CM_NOTIFY_ACTION_DEVICEINTERFACEARRIVAL: u32 = 0;
pub const CM_NOTIFY_FILTER_TYPE_DEVICEINTERFACE: u32 = 0;
pub const COINIT_APARTMENTTHREADED: u32 = 0x00000002;
pub const COINIT_DISABLE_OLE1DDE: u32 = 0x00000004;
pub const COINIT_MULTITHREADED: u32 = 0x00000000;
pub const CR_SUCCESS: u32 = 0;
pub const DUPLICATE_SAME_ACCESS: u32 = 0x00000002;
pub const ERROR_ALREADY_EXISTS: u32 = 183;
pub const ERROR_BROKEN_PIPE: u32 = 109;
pub const ERROR_FILE_NOT_FOUND: u32 = 2;
pub const ERROR_IO_PENDING: u32 = 997;
pub const ERROR_SUCCESS: u32 = 0;
pub const FILE_APPEND_DATA: u32 = 0x00000004;
pub const FILE_ATTRIBUTE_NORMAL: u32 = 0x00000080;
pub const FILE_MAP_ALL_ACCESS: u32 = 0x000F001F;
pub const FILE_MAP_READ: u32 = 0x00000004;
pub const FILE_MAP_WRITE: u32 = 0x00000002;
pub const FILE_NOTIFY_CHANGE_DIR_NAME: u32 = 0x00000002;
pub const FILE_NOTIFY_CHANGE_FILE_NAME: u32 = 0x00000001;
pub const FILE_NOTIFY_CHANGE_LAST_WRITE: u32 = 0x00000010;
pub const FILE_NOTIFY_CHANGE_SIZE: u32 = 0x00000008;
pub const FILE_SHARE_DELETE: u32 = 0x00000004;
pub const FILE_SHARE_READ: u32 = 0x00000001;
pub const FILE_SHARE_WRITE: u32 = 0x00000002;
pub const INFINITE: u32 = 0xFFFFFFFF;
pub const INVALID_FILE_ATTRIBUTES: u32 = 0xFFFFFFFF;
pub const INVALID_HANDLE_VALUE: HANDLE = @ptrFromInt(std.math.maxInt(usize));
pub const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x00000800;
pub const MAXIMUM_WAIT_OBJECTS: u32 = 64;
pub const MEM_RESET: u32 = 0x00080000;
pub const MOVEFILE_REPLACE_EXISTING: u32 = 0x00000001;
pub const OPEN_ALWAYS: u32 = 4;
pub const PAGE_READWRITE: u32 = 0x00000004;
pub const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x00001000;
pub const REG_DWORD: u32 = 4;
pub const REG_SZ: u32 = 1;
pub const RRF_RT_REG_SZ: u32 = 0x00000002;
pub const SDDL_REVISION_1: u32 = 1;
pub const STD_ERROR_HANDLE: u32 = 0xFFFFFFF4;
pub const SW_SHOWNORMAL: i32 = 1;
pub const SYNCHRONIZE: u32 = 0x00100000;
pub const WAIT_FAILED: u32 = 0xFFFFFFFF;
pub const WAIT_OBJECT_0: u32 = 0;
pub const WAIT_TIMEOUT: u32 = 258;

pub const CM_NOTIFY_FILTER = extern struct {
    cbSize: u32,
    Flags: u32,
    FilterType: u32,
    Reserved: u32,
    u: extern union {
        DeviceInterface: extern struct {
            ClassGuid: GUID,
        },
        DeviceInstance: extern struct {
            InstanceId: [device_id_length_max]u16,
        },
    },
};

pub const FILETIME = extern struct {
    dwLowDateTime: u32,
    dwHighDateTime: u32,
};

pub const GUID = extern struct {
    Data1: u32,
    Data2: u16,
    Data3: u16,
    Data4: [8]u8,

    pub fn eql(value: *const GUID, other: *const GUID) bool {
        comptime assert(@sizeOf(GUID) == 16);
        comptime assert(std.meta.hasUniqueRepresentation(GUID));

        return std.mem.eql(u8, std.mem.asBytes(value), std.mem.asBytes(other));
    }
};

pub const OVERLAPPED = extern struct {
    Internal: usize,
    InternalHigh: usize,
    Offset: u32,
    OffsetHigh: u32,
    hEvent: ?HANDLE,
};

pub const SECURITY_ATTRIBUTES = extern struct {
    nLength: u32,
    lpSecurityDescriptor: ?HLOCAL,
    bInheritHandle: BOOL,
};

pub const SRWLOCK = extern struct {
    Ptr: ?*anyopaque,
};

const device_id_length_max: u32 = 200;

comptime {
    assert(@sizeOf(CM_NOTIFY_FILTER) == 416);
    assert(@sizeOf(FILETIME) == 8);
    assert(@sizeOf(GUID) == 16);
    assert(@sizeOf(HKEY) == @sizeOf(HANDLE));
    assert(@sizeOf(OVERLAPPED) == 32);
    assert(@sizeOf(SECURITY_ATTRIBUTES) == 24);
    assert(@sizeOf(SRWLOCK) == @sizeOf(usize));
}

pub extern "advapi32" fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
    text: [*:0]const u16,
    revision: u32,
    descriptor: *?HLOCAL,
    size: ?*u32,
) callconv(.winapi) BOOL;

pub extern "advapi32" fn RegDeleteKeyValueW(
    root: HKEY,
    path: [*:0]const u16,
    name: ?[*:0]const u16,
) callconv(.winapi) u32;

pub extern "advapi32" fn RegDeleteTreeW(
    root: HKEY,
    path: [*:0]const u16,
) callconv(.winapi) u32;

pub extern "advapi32" fn RegGetValueW(
    root: HKEY,
    path: [*:0]const u16,
    name: ?[*:0]const u16,
    flags: u32,
    kind: ?*u32,
    data: ?*anyopaque,
    size: ?*u32,
) callconv(.winapi) u32;

pub extern "advapi32" fn RegSetKeyValueW(
    root: HKEY,
    path: [*:0]const u16,
    name: ?[*:0]const u16,
    kind: u32,
    data: *const anyopaque,
    size: u32,
) callconv(.winapi) u32;

pub extern "avrt" fn AvRevertMmThreadCharacteristics(task: HANDLE) callconv(.winapi) BOOL;

pub extern "avrt" fn AvSetMmThreadCharacteristicsW(
    name: [*:0]const u16,
    index: *u32,
) callconv(.winapi) ?HANDLE;

pub extern "cfgmgr32" fn CM_Register_Notification(
    filter: *const CM_NOTIFY_FILTER,
    context: ?*anyopaque,
    callback: CM_CALLBACK,
    notification: *?HCMNOTIFICATION,
) callconv(.winapi) u32;

pub extern "cfgmgr32" fn CM_Unregister_Notification(
    notification: HCMNOTIFICATION,
) callconv(.winapi) u32;

pub extern "kernel32" fn AcquireSRWLockExclusive(lock: *SRWLOCK) callconv(.winapi) void;

pub extern "kernel32" fn CancelIoEx(
    file: HANDLE,
    overlapped: ?*OVERLAPPED,
) callconv(.winapi) BOOL;

pub extern "kernel32" fn CancelSynchronousIo(thread: HANDLE) callconv(.winapi) BOOL;

pub extern "kernel32" fn CloseHandle(object: HANDLE) callconv(.winapi) BOOL;

pub extern "kernel32" fn CreateEventW(
    attributes: ?*const SECURITY_ATTRIBUTES,
    reset_manual: BOOL,
    state_initial: BOOL,
    name: ?[*:0]const u16,
) callconv(.winapi) ?HANDLE;

pub extern "kernel32" fn CreateFileMappingW(
    file: HANDLE,
    attributes: ?*const SECURITY_ATTRIBUTES,
    protection: u32,
    size_high: u32,
    size_low: u32,
    name: ?[*:0]const u16,
) callconv(.winapi) ?HANDLE;

pub extern "kernel32" fn CreateFileW(
    name: [*:0]const u16,
    access: u32,
    share: u32,
    attributes: ?*const SECURITY_ATTRIBUTES,
    disposition: u32,
    flags: u32,
    template: ?HANDLE,
) callconv(.winapi) ?HANDLE;

pub extern "kernel32" fn CreatePipe(
    reader: *HANDLE,
    writer: *HANDLE,
    attributes: ?*const anyopaque,
    size: u32,
) callconv(.winapi) BOOL;

pub extern "kernel32" fn DiscardVirtualMemory(
    address: *anyopaque,
    size: usize,
) callconv(.winapi) u32;

pub extern "kernel32" fn DuplicateHandle(
    source_process: HANDLE,
    source: HANDLE,
    target_process: HANDLE,
    target: *HANDLE,
    access: u32,
    inherit: BOOL,
    options: u32,
) callconv(.winapi) BOOL;

pub extern "kernel32" fn FindCloseChangeNotification(change: HANDLE) callconv(.winapi) BOOL;

pub extern "kernel32" fn FindFirstChangeNotificationW(
    path: [*:0]const u16,
    subtree: BOOL,
    filter: u32,
) callconv(.winapi) HANDLE;

pub extern "kernel32" fn FindNextChangeNotification(change: HANDLE) callconv(.winapi) BOOL;

pub extern "kernel32" fn FreeLibrary(module: HMODULE) callconv(.winapi) BOOL;

pub extern "kernel32" fn GetCurrentProcess() callconv(.winapi) HANDLE;

pub extern "kernel32" fn GetFileAttributesW(path: [*:0]const u16) callconv(.winapi) u32;

pub extern "kernel32" fn GetLastError() callconv(.winapi) u32;

pub extern "kernel32" fn GetOverlappedResult(
    file: HANDLE,
    overlapped: *OVERLAPPED,
    count: *u32,
    wait: BOOL,
) callconv(.winapi) BOOL;

pub extern "kernel32" fn GetProcAddress(
    module: HMODULE,
    name: [*:0]const u8,
) callconv(.winapi) ?*const anyopaque;

pub extern "kernel32" fn GetProcessId(process: HANDLE) callconv(.winapi) u32;

pub extern "kernel32" fn GetProcessTimes(
    process: HANDLE,
    created: *FILETIME,
    exited: *FILETIME,
    kernel: *FILETIME,
    user: *FILETIME,
) callconv(.winapi) BOOL;

pub extern "kernel32" fn GetStdHandle(which: u32) callconv(.winapi) ?HANDLE;

pub extern "kernel32" fn GetTickCount64() callconv(.winapi) u64;

pub extern "kernel32" fn LoadLibraryExW(
    name: [*:0]const u16,
    file: ?HANDLE,
    flags: u32,
) callconv(.winapi) ?HMODULE;

pub extern "kernel32" fn LocalFree(memory: ?HLOCAL) callconv(.winapi) ?HLOCAL;

pub extern "kernel32" fn MapViewOfFile(
    mapping: HANDLE,
    access: u32,
    offset_high: u32,
    offset_low: u32,
    size: usize,
) callconv(.winapi) ?[*]align(std.heap.page_size_min) u8;

pub extern "kernel32" fn MoveFileExW(
    source: [*:0]const u16,
    target: ?[*:0]const u16,
    flags: u32,
) callconv(.winapi) BOOL;

pub extern "kernel32" fn OpenEventW(
    access: u32,
    inherit: BOOL,
    name: [*:0]const u16,
) callconv(.winapi) ?HANDLE;

pub extern "kernel32" fn OpenFileMappingW(
    access: u32,
    inherit: BOOL,
    name: [*:0]const u16,
) callconv(.winapi) ?HANDLE;

pub extern "kernel32" fn OpenProcess(
    access: u32,
    inherit: BOOL,
    process: u32,
) callconv(.winapi) ?HANDLE;

pub extern "kernel32" fn PeekNamedPipe(
    pipe: HANDLE,
    buffer: ?*anyopaque,
    buffer_bytes: u32,
    read: ?*u32,
    available: ?*u32,
    remaining: ?*u32,
) callconv(.winapi) BOOL;

pub extern "kernel32" fn QueryFullProcessImageNameW(
    process: HANDLE,
    flags: u32,
    name: [*]u16,
    length: *u32,
) callconv(.winapi) BOOL;

pub extern "kernel32" fn ReadFile(
    file: HANDLE,
    buffer: *anyopaque,
    buffer_bytes: u32,
    count: ?*u32,
    overlapped: ?*OVERLAPPED,
) callconv(.winapi) BOOL;

pub extern "kernel32" fn ReleaseSRWLockExclusive(lock: *SRWLOCK) callconv(.winapi) void;

pub extern "kernel32" fn ResetEvent(event: HANDLE) callconv(.winapi) BOOL;

pub extern "kernel32" fn SetEvent(event: HANDLE) callconv(.winapi) BOOL;

pub extern "kernel32" fn SetStdHandle(which: u32, handle: ?HANDLE) callconv(.winapi) BOOL;

pub extern "kernel32" fn Sleep(milliseconds: u32) callconv(.winapi) void;

pub extern "kernel32" fn TerminateProcess(process: HANDLE, code: u32) callconv(.winapi) BOOL;

pub extern "kernel32" fn UnmapViewOfFile(address: *const anyopaque) callconv(.winapi) BOOL;

pub extern "kernel32" fn VirtualAlloc(
    address: ?*anyopaque,
    size: usize,
    allocation: u32,
    protection: u32,
) callconv(.winapi) ?*anyopaque;

pub extern "kernel32" fn VirtualUnlock(address: *anyopaque, size: usize) callconv(.winapi) BOOL;

pub extern "kernel32" fn WaitForMultipleObjects(
    count: u32,
    handles: [*]const HANDLE,
    all: BOOL,
    milliseconds: u32,
) callconv(.winapi) u32;

pub extern "kernel32" fn WaitForSingleObject(
    handle: HANDLE,
    milliseconds: u32,
) callconv(.winapi) u32;

pub extern "ole32" fn CoCreateGuid(value: *GUID) callconv(.winapi) HRESULT;

pub extern "ole32" fn CoCreateInstance(
    class: *const GUID,
    outer: ?*com.Unknown,
    context: u32,
    interface: *const GUID,
    slot: *com.Slot,
) callconv(.winapi) HRESULT;

pub extern "ole32" fn CoInitializeEx(reserved: ?*anyopaque, flags: u32) callconv(.winapi) HRESULT;

pub extern "ole32" fn CoTaskMemAlloc(size: usize) callconv(.winapi) ?*anyopaque;

pub extern "ole32" fn CoTaskMemFree(memory: ?*anyopaque) callconv(.winapi) void;

pub extern "ole32" fn CoUninitialize() callconv(.winapi) void;

pub extern "ole32" fn PropVariantClear(
    variant: *com.PropertyVariant,
) callconv(.winapi) HRESULT;

pub extern "shell32" fn ShellExecuteW(
    window: ?HWND,
    verb: ?[*:0]const u16,
    file: [*:0]const u16,
    parameters: ?[*:0]const u16,
    directory: ?[*:0]const u16,
    show: i32,
) callconv(.winapi) usize;
