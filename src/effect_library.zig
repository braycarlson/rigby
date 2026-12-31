const std = @import("std");

const com_server = @import("platform/windows/com_server.zig");
const SoundEffect = @import("platform/windows/sound_effect.zig");

const Server = com_server.ServerType(SoundEffect);

pub const panic = std.debug.no_panic;

comptime {
    @export(&Server.class_object, .{ .name = "DllGetClassObject" });
    @export(&Server.unloadable, .{ .name = "DllCanUnloadNow" });
}
