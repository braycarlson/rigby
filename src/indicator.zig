const std = @import("std");

const umbra = @import("umbra");

const assert = std.debug.assert;
const log = std.log.scoped(.indicator);

const Pixmap = umbra.Icon.Pixmap;

const Item = enum(u32) {
    open = 1,
    quit = 2,
    _,
};

const host_functions = [_][]const u8{
    "request_open",
    "request_path",
    "request_quit",
    "request_take",
};

const icon_idle = "idle";
const pixel_bytes: u32 = 4;
const pixmap_dimensions = [_]u32{ 16, 20, 22, 24, 28, 32, 40, 44, 48, 64 };
const idle = pixmaps_from(@embedFile("tray_idle"));
const stop_code: u32 = 1;

comptime {
    assert(pixmap_dimensions.len <= umbra.limits.pixmap_count_max);

    for (pixmap_dimensions, idle) |dimension, pixmap| {
        assert(pixmap.width == dimension);
        assert(pixmap.height == dimension);
    }
}

pub fn IndicatorType(comptime Host: type) type {
    comptime {
        for (host_functions) |name| {
            if (!@hasDecl(Host, name)) {
                @compileError(@typeName(Host) ++ " has no pub fn " ++ name ++ " for the indicator");
            }
        }
    }

    return struct {
        host: *Host,
        io: std.Io,
        mutex: std.Io.Mutex,
        ready: bool,
        runtime: umbra.App,
        stopping: bool,

        const Indicator = @This();

        pub fn prepare(indicator: *Indicator) void {
            assert(stop_code > 0);
            assert(host_functions.len == 4);

            indicator.mutex = .init;
            indicator.ready = false;
            indicator.stopping = false;
        }

        pub fn main(indicator: *Indicator, io: std.Io, host: *Host) void {
            assert(!indicator.ready);
            assert(!indicator.stopping or !indicator.ready);

            indicator.host = host;
            indicator.io = io;

            indicator.runtime_open() catch |err| {
                log.warn("the tray icon is unavailable: {t}", .{err});

                return;
            };

            defer indicator.deinit();

            indicator.runtime.run() catch |err| {
                log.err("the tray icon stopped: {t}", .{err});
            };
        }

        fn runtime_open(indicator: *Indicator) !void {
            assert(!indicator.ready);
            assert(umbra.limits.menu_item_id_max >= @backingInt(Item.quit));

            try indicator.runtime.init(.{ .name = "rigby", .tooltip = "rigby" });
            errdefer indicator.runtime.deinit();

            _ = try umbra.IconBuilder.init(&indicator.runtime.icons)
                .pixmaps(icon_idle, &idle)
                .done();

            _ = try umbra.MenuBuilder.init(&indicator.runtime.menu)
                .action(@backingInt(Item.open), "Open rigby")
                .separator()
                .action(@backingInt(Item.quit), "Quit")
                .done();

            try indicator.runtime.bus.attach(Indicator, indicator);
        }

        fn deinit(indicator: *Indicator) void {
            assert(!indicator.runtime.is_running());

            indicator.ready_reset();
            indicator.runtime.deinit();

            assert(!indicator.ready);
        }

        fn ready_reset(indicator: *Indicator) void {
            indicator.mutex.lockUncancelable(indicator.io);
            defer indicator.mutex.unlock(indicator.io);

            assert(!indicator.runtime.is_running());

            indicator.ready = false;
        }

        pub fn stop(indicator: *Indicator, io: std.Io) void {
            indicator.mutex.lockUncancelable(io);
            defer indicator.mutex.unlock(io);

            assert(stop_code > 0);
            assert(!indicator.stopping);

            indicator.stopping = true;

            if (!indicator.ready) return;

            if (!indicator.runtime.post(@fromBackingInt(stop_code))) {
                log.warn("the tray icon did not take the stop request", .{});
            }
        }

        pub fn on_app_init(indicator: *Indicator) void {
            assert(!indicator.ready);
            assert(indicator.runtime.is_running());

            indicator.watch_requests();
            indicator.host.request_take();
            indicator.ready_set();
        }

        fn ready_set(indicator: *Indicator) void {
            indicator.mutex.lockUncancelable(indicator.io);
            defer indicator.mutex.unlock(indicator.io);

            assert(!indicator.ready);
            assert(indicator.runtime.is_running());

            indicator.ready = true;

            if (indicator.stopping) indicator.runtime.quit();
        }

        pub fn on_custom(indicator: *Indicator, custom: umbra.Event.Custom) void {
            assert(indicator.ready);
            assert(@backingInt(custom.code) > 0);
            assert(indicator.runtime.is_running());

            if (@backingInt(custom.code) == stop_code) indicator.runtime.quit();
        }

        pub fn on_menu_select(indicator: *Indicator, selection: umbra.Event.Selection) void {
            assert(selection.id > 0);
            assert(selection.id <= umbra.limits.menu_item_id_max);

            switch (@as(Item, @fromBackingInt(selection.id))) {
                .open => indicator.open(),
                .quit => indicator.host.request_quit(),
                _ => log.warn("the menu sent an unknown item {d}", .{selection.id}),
            }
        }

        pub fn on_quit_request(indicator: *Indicator) void {
            assert(indicator.ready);
            assert(indicator.runtime.is_running());

            indicator.host.request_quit();
        }

        pub fn on_tray_left_click(indicator: *Indicator) void {
            assert(indicator.ready);
            assert(indicator.runtime.is_running());

            indicator.open();
        }

        fn open(indicator: *Indicator) void {
            assert(indicator.ready);
            assert(indicator.runtime.is_running());

            indicator.host.request_open(indicator.runtime.tray.get_activation_token());
        }

        fn on_request(indicator: *Indicator) void {
            assert(indicator.ready);
            assert(indicator.runtime.is_running());

            if (indicator.stop_requested()) return;

            assert(indicator.runtime.is_running());

            indicator.host.request_take();
        }

        fn stop_requested(indicator: *Indicator) bool {
            indicator.mutex.lockUncancelable(indicator.io);
            defer indicator.mutex.unlock(indicator.io);

            assert(indicator.ready);

            return indicator.stopping;
        }

        fn watch_requests(indicator: *Indicator) void {
            assert(indicator.runtime.is_running());
            assert(!indicator.ready);

            var buffer: [umbra.limits.path_bytes_max]u8 = undefined;

            const path = indicator.host.request_path(&buffer) orelse return;

            _ = indicator.runtime.watch(path, Indicator, indicator, on_request) catch |err| {
                log.warn("the tray icon cannot watch for open requests: {t}", .{err});
            };
        }
    };
}

fn pixmaps_from(comptime rgba: []const u8) [pixmap_dimensions.len]Pixmap {
    comptime assert(rgba.len > 0);
    comptime assert(rgba.len % pixel_bytes == 0);

    comptime var offset: u32 = 0;

    var result: [pixmap_dimensions.len]Pixmap = undefined;

    inline for (pixmap_dimensions, &result) |dimension, *pixmap| {
        const size = dimension * dimension * pixel_bytes;

        pixmap.* = Pixmap.from_rgba(rgba[offset..][0..size], dimension);
        offset += size;
    }

    comptime assert(offset == rgba.len);

    return result;
}
