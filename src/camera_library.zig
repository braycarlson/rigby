const std = @import("std");

const CameraActivation = @import("platform/windows/camera_activation.zig");
const com_server = @import("platform/windows/com_server.zig");

const Server = com_server.ServerType(CameraActivation);

pub const panic = std.debug.no_panic;

comptime {
    @export(&Server.class_object, .{ .name = "DllGetClassObject" });
    @export(&Server.unloadable, .{ .name = "DllCanUnloadNow" });
}
