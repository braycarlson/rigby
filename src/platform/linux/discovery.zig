const std = @import("std");

const interface = @import("../interface.zig");
const sys = @import("sys.zig");
const v4l2 = @import("v4l2.zig");

const assert = std.debug.assert;

const Device = interface.Device;
const Devices = interface.Devices;
const Kind = interface.Kind;
const Name = interface.Name;
const Path = interface.Path;

pub const node_count_max: u32 = 64;
pub const node_prefix = "/dev/video";

comptime {
    assert(interface.device_count_max <= node_count_max);
    assert(node_prefix.len + 2 <= interface.path_bytes_max);
    assert(@sizeOf(@FieldType(v4l2.Capability, "card")) <= interface.name_bytes_max);
}

pub fn discover(devices: *Devices) void {
    assert(devices.count == 0);

    var node: u32 = 0;

    while (node < node_count_max) : (node += 1) {
        if (devices.full()) break;

        var path: Path = .empty;

        path.print(node_prefix ++ "{d}", .{node}) catch |err| switch (err) {
            error.Overflow => unreachable,
        };

        if (probe(&path)) |device| devices.push_slot_assume_capacity().* = device;
    }

    assert(devices.count <= interface.device_count_max);
}

pub fn capture_of(capability: *const v4l2.Capability) bool {
    assert(capability.driver[0] != 0);
    assert(v4l2.capability_capture != v4l2.capability_streaming);

    const needed = v4l2.capability_capture | v4l2.capability_streaming;
    const capabilities = v4l2.device_capabilities_of(capability);

    return capabilities & needed == needed;
}

pub fn kind_of(capability: *const v4l2.Capability) ?Kind {
    assert(capability.driver[0] != 0);

    const driver = v4l2.text_of(&capability.driver);

    if (std.mem.eql(u8, driver, v4l2.driver_loopback)) return .loopback;

    const capabilities = v4l2.device_capabilities_of(capability);

    if (capabilities & v4l2.capability_capture == 0) return null;
    if (capabilities & v4l2.capability_streaming == 0) return null;

    return .camera;
}

fn probe(path: *const Path) ?Device {
    assert(path.count() > node_prefix.len);
    assert(path.slice()[0] == '/');

    const capability = capability_query(path) catch |err| switch (err) {
        error.DeviceUnavailable => return null,
    };

    const kind = kind_of(&capability) orelse return null;
    var name: Name = .empty;

    name.set(name_of(v4l2.text_of(&capability.card))) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    return .{ .capture = capture_of(&capability), .kind = kind, .name = name, .path = path.* };
}

fn capability_query(path: *const Path) error{DeviceUnavailable}!v4l2.Capability {
    assert(path.count() > node_prefix.len);

    var terminated: sys.PathTerminated = undefined;
    const path_terminated = sys.path_terminate(&terminated, path);
    const descriptor = sys.open(path_terminated, .read_only) catch return error.DeviceUnavailable;
    defer sys.close(descriptor);

    var capability: v4l2.Capability = undefined;
    const request = v4l2.request_capability_query;

    sys.device_control(descriptor, request, &capability) catch return error.DeviceUnavailable;

    return capability;
}

pub fn name_of(card: []const u8) []const u8 {
    assert(card.len <= interface.name_bytes_max);
    assert(separator.len == 2);

    const index = std.mem.find(u8, card, separator) orelse return card;
    const product = card[0..index];
    const repeat = card[index + separator.len ..];

    if (repeat.len == 0) return card;
    if (!std.mem.startsWith(u8, product, repeat)) return card;

    assert(product.len < card.len);

    return product;
}

const separator = ": ";

const testing = std.testing;

fn capability_make(driver: []const u8, capabilities: u32) v4l2.Capability {
    assert(driver.len > 0);
    assert(driver.len < 16);
    assert(capabilities != 0);

    var capability = std.mem.zeroes(v4l2.Capability);

    @memcpy(capability.driver[0..driver.len], driver);
    capability.capabilities = capabilities;

    return capability;
}

test "a loopback device is classified by its driver name" {
    const capability = capability_make(v4l2.driver_loopback, v4l2.capability_output);

    try testing.expectEqual(Kind.loopback, kind_of(&capability).?);
}

test "a streaming capture device is a camera and a metadata node is not" {
    const camera = capability_make("uvcvideo", v4l2.capability_capture | v4l2.capability_streaming);
    const metadata = capability_make("uvcvideo", v4l2.capability_streaming);

    try testing.expectEqual(Kind.camera, kind_of(&camera).?);
    try testing.expectEqual(@as(?Kind, null), kind_of(&metadata));
}

test "a loopback device captures only while a producer feeds it, and a camera always does" {
    const fed = v4l2.capability_capture | v4l2.capability_output | v4l2.capability_streaming;
    const idle = capability_make(v4l2.driver_loopback, v4l2.capability_output);
    const feeding = capability_make(v4l2.driver_loopback, fed);
    const camera = capability_make("uvcvideo", v4l2.capability_capture | v4l2.capability_streaming);

    try testing.expect(!capture_of(&idle));
    try testing.expect(capture_of(&feeding));
    try testing.expect(capture_of(&camera));
}

test "a card name that repeats its product after a colon shows the product once" {
    const cases = [_][2][]const u8{
        .{ "Anker PowerConf C200: Anker Pow", "Anker PowerConf C200" },
        .{ "Integrated Camera: Integrated C", "Integrated Camera" },
        .{ "HD Pro Webcam C920", "HD Pro Webcam C920" },
        .{ "OBS: Virtual", "OBS: Virtual" },
        .{ "Camera: ", "Camera: " },
    };

    for (cases) |case| try testing.expectEqualStrings(case[1], name_of(case[0]));
}

test "discovery reports only video device nodes" {
    var devices: Devices = .empty;

    discover(&devices);

    for (devices.slice()) |*device| {
        try testing.expect(std.mem.startsWith(u8, device.path.slice(), node_prefix));
    }
}
