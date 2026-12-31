comptime {
    _ = @import("platform/linux.zig");
    _ = @import("platform/linux/camera.zig");
    _ = @import("platform/linux/discovery.zig");
    _ = @import("platform/linux/library.zig");
    _ = @import("platform/linux/loopback.zig");
    _ = @import("platform/linux/paths.zig");
    _ = @import("platform/linux/readiness.zig");
    _ = @import("platform/linux/shared.zig");
    _ = @import("platform/linux/signals.zig");
    _ = @import("platform/linux/sys.zig");
    _ = @import("platform/linux/usage.zig");
    _ = @import("platform/linux/v4l2.zig");
    _ = @import("platform/linux/waiter.zig");
    _ = @import("platform/linux/watch.zig");
}
