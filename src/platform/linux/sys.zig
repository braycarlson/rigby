const std = @import("std");

const interface = @import("../interface.zig");

const assert = std.debug.assert;

const linux = std.os.linux;

pub const Error = error{
    Again,
    Busy,
    Denied,
    Failed,
    Interrupted,
    Invalid,
    Lost,
    Missing,
};

pub const Access = enum {
    read_only,
    read_write,
};

pub const Mapping = struct {
    length: u32,
    offset: u32,
};

pub const Descriptor = linux.fd_t;
pub const Mapped = []align(std.heap.page_size_min) const u8;
pub const PathTerminated = [interface.path_bytes_max + 1]u8;
pub const PollEntry = linux.pollfd;
pub const SignalMask = linux.sigset_t;
pub const alarm_seconds_max: u32 = 24 * 60 * 60;
pub const interrupt_retry_max: u32 = 64;
pub const poll_error: i16 = linux.POLL.ERR;
pub const poll_hangup: i16 = linux.POLL.HUP;
pub const poll_input: i16 = linux.POLL.IN;
pub const poll_invalid: i16 = linux.POLL.NVAL;
pub const poll_priority: i16 = linux.POLL.PRI;
pub const process_name_bytes_max: u32 = 16;
pub const signal_information_bytes: u32 = @sizeOf(linux.signalfd_siginfo);

comptime {
    assert(interrupt_retry_max > 0);
    assert(signal_information_bytes == 128);
}

pub fn path_terminate(buffer: *PathTerminated, path: *const interface.Path) [:0]const u8 {
    const bytes = path.slice();

    assert(bytes.len > 0);
    assert(bytes.len < buffer.len);

    @memcpy(buffer[0..bytes.len], bytes);
    buffer[bytes.len] = 0;

    const result = buffer[0..bytes.len :0];

    assert(result.len == bytes.len);

    return result;
}

pub fn device_error_of(err: Error) interface.DeviceError {
    return switch (err) {
        error.Busy => error.DeviceBusy,
        error.Denied, error.Missing => error.DeviceUnavailable,
        error.Lost => error.DeviceLost,
        error.Again, error.Failed, error.Interrupted, error.Invalid => error.RequestFailed,
    };
}

pub fn open(path: [:0]const u8, access: Access) Error!Descriptor {
    assert(path.len > 0);
    assert(path[0] == '/');

    const flags: linux.O = .{
        .ACCMODE = switch (access) {
            .read_only => .RDONLY,
            .read_write => .RDWR,
        },
        .CLOEXEC = true,
        .NONBLOCK = true,
    };

    const arguments = .{ linux.AT.FDCWD, path.ptr, flags, 0 };
    const raw = try retrying(.{ .function = linux.openat, .arguments = arguments });
    const descriptor: Descriptor = @intCast(raw);

    assert(descriptor >= 0);

    return descriptor;
}

pub fn close(descriptor: Descriptor) void {
    assert(descriptor >= 0);

    _ = linux.close(descriptor);
}

pub fn device_control(descriptor: Descriptor, request: u32, argument: anytype) Error!void {
    comptime assert(@typeInfo(@TypeOf(argument)).pointer.size == .one);

    assert(descriptor >= 0);
    assert(request != 0);

    const arguments = .{ descriptor, request, @intFromPtr(argument) };

    _ = try retrying(.{ .function = linux.ioctl, .arguments = arguments });
}

pub fn map_shared(descriptor: Descriptor, mapping: Mapping) Error!Mapped {
    assert(descriptor >= 0);
    assert(mapping.length > 0);
    assert(mapping.offset % std.heap.page_size_min == 0);

    const protection: std.posix.PROT = .{ .READ = true };
    const sharing: std.posix.MAP = .{ .TYPE = .SHARED };

    const result = std.posix.mmap(
        null,
        mapping.length,
        protection,
        sharing,
        descriptor,
        mapping.offset,
    ) catch return error.Failed;

    assert(result.len == mapping.length);

    return result;
}

pub fn unmap(mapped: Mapped) void {
    assert(mapped.len > 0);
    assert(@intFromPtr(mapped.ptr) % std.heap.page_size_min == 0);

    std.posix.munmap(mapped);
}

pub fn read(descriptor: Descriptor, buffer: []u8) Error!u32 {
    assert(descriptor >= 0);
    assert(buffer.len > 0);

    const arguments = .{ descriptor, buffer.ptr, buffer.len };
    const raw = try retrying(.{ .function = linux.read, .arguments = arguments });

    assert(raw <= buffer.len);

    return @intCast(raw);
}

pub fn write(descriptor: Descriptor, bytes: []const u8) Error!u32 {
    assert(descriptor >= 0);
    assert(bytes.len > 0);

    const arguments = .{ descriptor, bytes.ptr, bytes.len };
    const raw = try retrying(.{ .function = linux.write, .arguments = arguments });

    assert(raw <= bytes.len);

    return @intCast(raw);
}

pub fn poll(entries: []PollEntry, timeout_ms: i32) Error!u32 {
    assert(entries.len > 0);
    assert(timeout_ms >= -1);

    const arguments = .{ entries.ptr, entries.len, timeout_ms };
    const raw = try retrying(.{ .function = linux.poll, .arguments = arguments });

    assert(raw <= entries.len);

    return @intCast(raw);
}

pub fn signals_block(previous: *SignalMask) Error!SignalMask {
    var mask = linux.sigemptyset();

    linux.sigaddset(&mask, .INT);
    linux.sigaddset(&mask, .TERM);

    const raw = linux.sigprocmask(linux.SIG.BLOCK, &mask, previous);
    const status = linux.errno(raw);

    if (status != .SUCCESS) return error_of(status);

    assert(linux.sigismember(&mask, .TERM));

    return mask;
}

pub fn signals_restore(previous: *const SignalMask) void {
    const raw = linux.sigprocmask(linux.SIG.SETMASK, previous, null);

    assert(linux.errno(raw) == .SUCCESS);
}

pub fn signals_clear() Error!void {
    const empty = linux.sigemptyset();
    const raw = linux.sigprocmask(linux.SIG.SETMASK, &empty, null);
    const status = linux.errno(raw);

    if (status != .SUCCESS) return error_of(status);

    assert(!linux.sigismember(&empty, .TERM));
}

pub fn alarm_arm(seconds: u32) Error!void {
    assert(seconds > 0);
    assert(seconds <= alarm_seconds_max);

    const timer: linux.itimerspec = .{
        .it_interval = .{ .sec = 0, .nsec = 0 },
        .it_value = .{ .sec = seconds, .nsec = 0 },
    };

    const raw = linux.setitimer(@backingInt(linux.ITIMER.REAL), &timer, null);
    const status = linux.errno(raw);

    if (status != .SUCCESS) return error_of(status);
}

pub fn process_name_set(name: [:0]const u8) void {
    assert(name.len > 0);
    assert(name.len < process_name_bytes_max);

    const raw = linux.prctl(@backingInt(linux.PR.SET_NAME), @intFromPtr(name.ptr), 0, 0, 0);

    assert(linux.errno(raw) == .SUCCESS);
}

pub fn process_open(process: i32) Error!Descriptor {
    assert(process > 0);
    assert(process != linux.getpid());

    const raw = linux.pidfd_open(process, 0);
    const status = linux.errno(raw);

    if (status != .SUCCESS) return error_of(status);

    const descriptor: Descriptor = @intCast(raw);

    assert(descriptor >= 0);

    return descriptor;
}

pub fn pipe_open() Error![2]Descriptor {
    assert(@sizeOf(Descriptor) == 4);
    assert(linux.getpid() > 0);

    var descriptors: [2]Descriptor = undefined;
    const raw = linux.pipe2(&descriptors, .{ .CLOEXEC = true });
    const status = linux.errno(raw);

    if (status != .SUCCESS) return error_of(status);

    assert(descriptors[0] != descriptors[1]);

    return descriptors;
}

pub fn process_stop(descriptor: Descriptor) void {
    assert(descriptor >= 0);
    assert(signal_information_bytes == 128);

    const raw = linux.pidfd_send_signal(descriptor, .KILL, null, 0);
    const status = linux.errno(raw);

    assert(status == .SUCCESS or status == .SRCH);
}

pub fn signal_descriptor_open(mask: *const SignalMask) Error!Descriptor {
    assert(linux.sigismember(mask, .INT));
    assert(linux.sigismember(mask, .TERM));

    const raw = linux.signalfd(-1, mask, linux.SFD.CLOEXEC | linux.SFD.NONBLOCK);
    const status = linux.errno(raw);

    if (status != .SUCCESS) return error_of(status);

    const descriptor: Descriptor = @intCast(raw);

    assert(descriptor >= 0);

    return descriptor;
}

pub fn signal_take(descriptor: Descriptor) Error!u32 {
    assert(descriptor >= 0);

    var information: linux.signalfd_siginfo = undefined;
    const count = try read(descriptor, std.mem.asBytes(&information));

    if (count != signal_information_bytes) return error.Failed;

    assert(information.signo > 0);

    return information.signo;
}

pub fn event_descriptor_open() Error!Descriptor {
    assert(linux.EFD.CLOEXEC != 0);
    assert(linux.EFD.NONBLOCK != 0);

    const raw = linux.eventfd(0, linux.EFD.CLOEXEC | linux.EFD.NONBLOCK);
    const status = linux.errno(raw);

    if (status != .SUCCESS) return error_of(status);

    const descriptor: Descriptor = @intCast(raw);

    assert(descriptor >= 0);

    return descriptor;
}

pub fn event_signal(descriptor: Descriptor) Error!void {
    assert(descriptor >= 0);

    const increment: u64 = 1;
    const count = try write(descriptor, std.mem.asBytes(&increment));

    if (count != @sizeOf(u64)) return error.Failed;
}

pub fn event_take(descriptor: Descriptor) Error!u64 {
    assert(descriptor >= 0);

    var value: u64 = undefined;
    const count = try read(descriptor, std.mem.asBytes(&value));

    if (count != @sizeOf(u64)) return error.Failed;

    assert(value > 0);

    return value;
}

fn retrying(call: anytype) Error!u64 {
    comptime assert(@typeInfo(@TypeOf(call.function)) == .@"fn");
    comptime assert(@typeInfo(@TypeOf(call.arguments)) == .@"struct");

    var retries: u32 = 0;

    while (retries < interrupt_retry_max) : (retries += 1) {
        const raw: u64 = @call(.auto, call.function, call.arguments);
        const status = linux.errno(raw);

        if (status == .SUCCESS) return raw;
        if (status != .INTR) return error_of(status);
    }

    return error.Interrupted;
}

fn error_of(status: linux.E) Error {
    assert(status != .SUCCESS);
    assert(status != .INTR);

    return switch (status) {
        .ACCES, .PERM => error.Denied,
        .AGAIN => error.Again,
        .BUSY => error.Busy,
        .INVAL => error.Invalid,
        .IO, .NODEV, .NXIO => error.Lost,
        .NOENT => error.Missing,
        else => error.Failed,
    };
}

const testing = std.testing;

test "a missing device node reports Missing rather than success" {
    try testing.expectError(error.Missing, open("/dev/rigby-absent-node", .read_only));
}

test "a control request on a closed descriptor reports an error rather than success" {
    var argument: u32 = 0;
    const result = device_control(1 << 20, 0x80045600, &argument);

    try testing.expectError(error.Failed, result);
}

test "an event descriptor counts signals and reads back empty once taken" {
    const descriptor = try event_descriptor_open();
    defer close(descriptor);

    try testing.expectError(error.Again, event_take(descriptor));

    try event_signal(descriptor);
    try event_signal(descriptor);

    var entries = [_]PollEntry{.{ .fd = descriptor, .events = poll_input, .revents = 0 }};

    try testing.expectEqual(@as(u32, 1), try poll(&entries, 0));
    try testing.expectEqual(@as(u64, 2), try event_take(descriptor));
    try testing.expectError(error.Again, event_take(descriptor));
}

test "an empty poll on a signal descriptor returns without blocking" {
    var previous: SignalMask = undefined;
    const mask = try signals_block(&previous);
    defer signals_restore(&previous);

    const descriptor = try signal_descriptor_open(&mask);
    defer close(descriptor);

    var entries = [_]PollEntry{.{ .fd = descriptor, .events = poll_input }};

    try testing.expectEqual(@as(u32, 0), try poll(&entries, 0));
    try testing.expectError(error.Again, signal_take(descriptor));
}
