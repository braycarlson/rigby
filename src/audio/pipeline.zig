const std = @import("std");

const mantra = @import("mantra");
const Tune = @import("melos").Tune;

const chain_module = @import("chain.zig");
const platform = @import("../platform.zig");
const Strip = @import("strip.zig");
const Voice = @import("voice.zig");

const assert = std.debug.assert;
const log = std.log.scoped(.audio);

const Coverage = platform.interface.Coverage;
const Device = mantra.Device;
const Direction = mantra.Direction;
const Module = mantra.Module;
const Stream = mantra.Stream;

pub const Settings = packed struct(u64) {
    noise_removal: bool,
    noise_removal_percent: u7,
    speaker_noise_removal: bool,
    voice_conversion: bool,
    echo_cancellation: bool,
    voice_isolation: bool,
    padding: u52 = 0,

    pub const default: Settings = .{
        .noise_removal = true,
        .noise_removal_percent = chain_module.strength_percent_max,
        .speaker_noise_removal = false,
        .voice_conversion = false,
        .echo_cancellation = false,
        .voice_isolation = false,
    };

    pub fn valid(settings: Settings) bool {
        assert(@bitSizeOf(Settings) == 64);
        assert(chain_module.strength_percent_max == 100);

        if (settings.noise_removal_percent > chain_module.strength_percent_max) return false;

        return settings.padding == 0;
    }
};

pub const Route = enum(u8) {
    microphone = 0,
    speaker = 1,
};

pub const Endpoint = enum(u8) {
    microphone_sink = 0,
    microphone_source = 1,
    speaker_sink = 2,
};

pub const Defaults = packed struct(u8) {
    microphone: bool,
    speaker: bool,
    padding: u6 = 0,

    pub const none: Defaults = .{ .microphone = false, .speaker = false };
};

const Claim = enum(u8) {
    none = 0,
    release = 1,
    take = 2,
};

const Virtual = struct {
    arguments: []const u8,
    direction: Direction,
    module: []const u8,
    name: []const u8,
};

const Ends = struct {
    input: []const u8,
    output: []const u8,
};

pub const microphone_sink = "rigby_microphone_sink";
pub const microphone_source = "rigby_microphone";
pub const speaker_sink = "rigby_speaker";
const endpoint_count = @typeInfo(Endpoint).@"enum".field_names.len;
const endpoint_prefix = "rigby_";
const microphone_monitor = microphone_sink ++ monitor_suffix;
const reads_max: u32 = 64;
const reference_name_bytes_max: u32 = mantra.limits.id_bytes_max;
const retry_delay_ms: i32 = 2000;
const route_count = @typeInfo(Route).@"enum".field_names.len;
const rounds_max: u64 = 1 << 48;
const scratch_samples: u32 = 4 * chain_module.frame_samples;
const settings_bits_used: u6 = 64 - @bitSizeOf(@FieldType(Settings, "padding"));
const speaker_format = " rate=48000 channels=1 format=float32le";
const speaker_monitor = speaker_sink ++ monitor_suffix;
const microphone_format = " rate=48000 channels=2 format=float32le";
const voice_bits_used: u6 = 64 - @bitSizeOf(@FieldType(Voice.Controls, "padding"));

pub const effect_microphone_suffix = ".microphone";
pub const effect_speaker_suffix = ".speaker";
pub const monitor_suffix = ".monitor";

const endpoints = [endpoint_count]Virtual{
    .{
        .arguments = "sink_name=" ++ microphone_sink ++
            " sink_properties='device.description=\"rigby Microphone Sink\"'" ++ microphone_format,
        .direction = .render,
        .module = "module-null-sink",
        .name = microphone_sink,
    },
    .{
        .arguments = "source_name=" ++ microphone_source ++ " master=" ++ microphone_monitor ++
            " channels=2 source_properties='device.description=\"rigby\"'",
        .direction = .capture,
        .module = "module-remap-source",
        .name = microphone_source,
    },
    .{
        .arguments = "sink_name=" ++ speaker_sink ++
            " sink_properties='device.description=\"rigby\"'" ++ speaker_format,
        .direction = .render,
        .module = "module-null-sink",
        .name = speaker_sink,
    },
};

comptime {
    @setEvalBranchQuota(10_000);

    assert(route_count == 2);
    assert(endpoint_count == 3);
    assert(scratch_samples <= mantra.limits.stream_ring_samples);
    assert(mantra.limits.stream_sample_rate == 48000);
    assert(mantra.limits.stream_fragment_frames == chain_module.frame_samples);

    for (endpoints) |virtual| {
        assert(std.mem.startsWith(u8, virtual.name, endpoint_prefix));
    }

    const microphone_arguments = endpoints[@backingInt(Endpoint.microphone_source)].arguments;
    const speaker_arguments = endpoints[@backingInt(Endpoint.speaker_sink)].arguments;

    assert(std.mem.find(u8, microphone_arguments, "device.description=\"rigby\"") != null);
    assert(std.mem.find(u8, speaker_arguments, "device.description=\"rigby\"") != null);
    assert(chain_module.channels == 2);
    assert(std.mem.find(u8, microphone_arguments, " channels=2 ") != null);
    assert(std.mem.find(u8, microphone_format, " channels=2 ") != null);
    assert(std.mem.find(u8, speaker_format, " channels=1 ") != null);
}

pub fn PipelineType(comptime Backend: type) type {
    comptime assert(@hasDecl(Backend, "Canceller"));
    comptime assert(@hasDecl(Backend, "Converter"));
    comptime assert(@hasDecl(Backend, "Denoiser"));
    comptime assert(@hasDecl(Backend, "Isolator"));
    comptime assert(@hasDecl(Backend, "Mixer"));

    return struct {
        chosen: [route_count]Device.Id,
        coverage: std.atomic.Value(u8),
        defaults_owned: std.atomic.Value(u8),
        devices: Device.List,
        effect_name: [reference_name_bytes_max]u8,
        loaded: [endpoint_count]?Module,
        mixer: Backend.Mixer,
        mixer_options: Backend.Mixer.Options,
        monitor_device: Device.Id,
        monitor_stream: ?Stream.Handle,
        opened: [route_count]Device.Id,
        paths: [route_count]Path,
        preferred: [route_count]?Device.Id,
        reference_device: Device.Id,
        reference_stream: ?Stream.Handle,
        requests: Requests,
        routes_wanted: std.atomic.Value(u32),
        scratch: [scratch_samples]f32,
        settings: Settings,
        strip: Strip.Controls,
        tune: Tune.Controls,
        voice: Voice.Controls,
        waiter: Backend.Waiter,

        const Pipeline = @This();
        const Chain = chain_module.ChainType(Backend);
        const endpoints_virtual = Backend.Mixer.capabilities.modules;

        pub const Error = mantra.Error || error{WaitFailed};

        pub const Options = struct {
            canceller: Backend.Canceller,
            converter: Backend.Converter,
            denoiser: Backend.Denoiser,
            isolator: Backend.Isolator,
            mixer: Backend.Mixer.Options,
            settings: Settings,
            strip: Strip.Controls,
            tune: Tune.Controls,
            voice: Voice.Controls,
        };

        const Path = struct {
            chain: Chain,
            input: ?Stream.Handle,
            level: std.atomic.Value(u32),
            output: ?Stream.Handle,
            tune_status: std.atomic.Value(u64),
        };

        const Requests = struct {
            canceller_reload: std.atomic.Value(bool),
            claims: [route_count]std.atomic.Value(u8),
            defaults_changed: std.atomic.Value(bool),
            denoiser_reload: std.atomic.Value(bool),
            isolator_reload: std.atomic.Value(bool),
            meter: std.atomic.Value(bool),
            monitor: std.atomic.Value(bool),
            settings: std.atomic.Value(u64),
            settings_changed: std.atomic.Value(bool),
            states_changed: std.atomic.Value(bool),
            stop: std.atomic.Value(bool),
            strip: SeqlockType(Strip.Controls),
            tune: SeqlockType(Tune.Controls),
            voice: std.atomic.Value(u64),
            voice_changed: std.atomic.Value(bool),
        };

        const Opening = struct {
            direction: Direction,
            ends: Ends,
        };

        const Outputs = struct {
            monitor: ?Stream.Handle,
            output: Stream.Handle,
        };

        pub fn init(pipeline: *Pipeline, options: Options) error{WaitFailed}!void {
            assert(route_count == pipeline.paths.len);
            assert(options.settings.valid());
            assert(options.strip.valid());
            assert(options.tune.valid());
            assert(options.voice.valid());

            try pipeline.waiter.init();

            pipeline.coverage = .init(@backingInt(Coverage.unknown));
            pipeline.defaults_owned = .init(@bitCast(Defaults.none));
            pipeline.loaded = @splat(null);
            pipeline.mixer_options = options.mixer;
            pipeline.monitor_stream = null;
            pipeline.preferred = @splat(null);
            pipeline.reference_stream = null;
            pipeline.routes_wanted = .init(0);
            pipeline.settings = options.settings;
            pipeline.strip = options.strip;
            pipeline.tune = options.tune;
            pipeline.voice = options.voice;

            pipeline.requests = .{
                .canceller_reload = .init(false),
                .claims = @splat(.init(@backingInt(Claim.none))),
                .defaults_changed = .init(false),
                .denoiser_reload = .init(false),
                .isolator_reload = .init(false),
                .meter = .init(false),
                .monitor = .init(false),
                .settings = .init(settings_pack(options.settings)),
                .settings_changed = .init(false),
                .states_changed = .init(false),
                .stop = .init(false),
                .strip = .init(&options.strip),
                .tune = .init(&options.tune),
                .voice = .init(@bitCast(options.voice)),
                .voice_changed = .init(false),
            };

            const parts: Chain.Parts = .{
                .canceller = options.canceller,
                .converter = options.converter,
                .denoiser = options.denoiser,
                .isolator = options.isolator,
            };

            for (&pipeline.paths, 0..) |*path, index| {
                const route: Route = @fromBackingInt(@as(u8, @intCast(index)));

                const chain_options = chain_options_of(route, .{
                    .settings = options.settings,
                    .strip = options.strip,
                    .tune = options.tune,
                    .voice = options.voice,
                });

                path.chain.init(chain_options, parts);
                path.input = null;
                path.level = .init(0);
                path.output = null;
                path.tune_status = .init(@bitCast(Tune.Status.idle));
            }

            assert(!pipeline.streaming());
        }

        pub fn deinit(pipeline: *Pipeline) void {
            assert(!pipeline.streaming());
            assert(pipeline.monitor_stream == null);
            assert(pipeline.reference_stream == null);

            for (pipeline.loaded) |module| assert(module == null);

            for (&pipeline.paths) |*path| path.chain.deinit();

            pipeline.waiter.deinit();
        }

        pub fn configure(pipeline: *Pipeline, settings: Settings) void {
            assert(settings.valid());

            const bits = settings_pack(settings);

            assert(settings_unpack(bits) == settings);

            pipeline.requests.settings.store(bits, .release);
            pipeline.requests.settings_changed.store(true, .release);
            pipeline.waiter.wake();
        }

        pub fn voice_configure(pipeline: *Pipeline, voice: Voice.Controls) void {
            assert(voice.valid());
            assert(pipeline.paths.len == route_count);

            pipeline.requests.voice.store(@bitCast(voice), .release);
            pipeline.requests.voice_changed.store(true, .release);
            pipeline.waiter.wake();
        }

        pub fn tune_configure(pipeline: *Pipeline, tune: *const Tune.Controls) void {
            assert(tune.valid());
            assert(pipeline.paths.len == route_count);

            pipeline.requests.tune.store(tune);
            pipeline.waiter.wake();
        }

        pub fn strip_configure(pipeline: *Pipeline, strip: Strip.Controls) void {
            assert(strip.valid());
            assert(pipeline.paths.len == route_count);

            pipeline.requests.strip.store(&strip);
            pipeline.waiter.wake();
        }

        pub fn tune_status(pipeline: *const Pipeline, route: Route) Tune.Status {
            const path = &pipeline.paths[@backingInt(route)];
            const result: Tune.Status = @bitCast(path.tune_status.load(.acquire));

            assert(result.padding == 0);
            assert(route == .microphone or !result.active);

            return result;
        }

        pub fn canceller_reload(pipeline: *Pipeline) void {
            assert(pipeline.paths.len == route_count);
            assert(!pipeline.requests.stop.load(.acquire));

            pipeline.requests.canceller_reload.store(true, .release);
            pipeline.waiter.wake();
        }

        pub fn denoiser_reload(pipeline: *Pipeline) void {
            assert(pipeline.paths.len == route_count);
            assert(!pipeline.requests.stop.load(.acquire));

            pipeline.requests.denoiser_reload.store(true, .release);
            pipeline.waiter.wake();
        }

        pub fn converter_clip_set(pipeline: *Pipeline, path: []const u8) void {
            assert(pipeline.paths.len == route_count);
            assert(path.len <= Backend.Converter.path_bytes_max);

            pipeline.paths[@backingInt(Route.microphone)].chain.converter.clip_set(path);
        }

        pub fn converter_status(pipeline: *const Pipeline) Backend.Converter.Status {
            assert(pipeline.paths.len == route_count);
            assert(route_count == 2);

            return pipeline.paths[@backingInt(Route.microphone)].chain.converter.status();
        }

        pub fn isolator_reload(pipeline: *Pipeline) void {
            assert(pipeline.paths.len == route_count);
            assert(!pipeline.requests.stop.load(.acquire));

            pipeline.requests.isolator_reload.store(true, .release);
            pipeline.waiter.wake();
        }

        pub fn meter(pipeline: *Pipeline, on: bool) void {
            assert(pipeline.paths.len == route_count);
            assert(!pipeline.requests.stop.load(.acquire));

            pipeline.requests.meter.store(on, .release);
            pipeline.requests.states_changed.store(true, .release);
            pipeline.waiter.wake();
        }

        pub fn monitor(pipeline: *Pipeline, on: bool) void {
            assert(pipeline.paths.len == route_count);
            assert(!pipeline.requests.stop.load(.acquire));

            pipeline.requests.monitor.store(on, .release);
            pipeline.requests.states_changed.store(true, .release);
            pipeline.waiter.wake();
        }

        pub fn refresh(pipeline: *Pipeline) void {
            assert(pipeline.paths.len == route_count);
            assert(!pipeline.requests.stop.load(.acquire));

            pipeline.requests.states_changed.store(true, .release);
            pipeline.waiter.wake();
        }

        pub fn monitoring(pipeline: *const Pipeline) bool {
            assert(pipeline.paths.len == route_count);
            assert(route_count == 2);

            return pipeline.requests.monitor.load(.acquire);
        }

        pub fn stop(pipeline: *Pipeline) void {
            assert(!pipeline.requests.stop.load(.acquire));

            pipeline.requests.stop.store(true, .release);
            pipeline.waiter.wake();

            assert(pipeline.requests.stop.load(.acquire));
        }

        pub fn default_set(pipeline: *Pipeline, route: Route, on: bool) void {
            assert(@backingInt(route) < route_count);
            assert(!pipeline.requests.stop.load(.acquire));

            const claim: Claim = if (on) .take else .release;

            pipeline.requests.claims[@backingInt(route)].store(@backingInt(claim), .release);
            pipeline.waiter.wake();
        }

        pub fn microphone_coverage(pipeline: *const Pipeline) Coverage {
            const result = pipeline.coverage.load(.acquire);

            assert(result <= @backingInt(Coverage.refused));
            if (endpoints_virtual) assert(result == @backingInt(Coverage.unknown));

            return @fromBackingInt(result);
        }

        pub fn defaults(pipeline: *const Pipeline) Defaults {
            const result: Defaults = @bitCast(pipeline.defaults_owned.load(.acquire));

            assert(result.padding == 0);

            return result;
        }

        pub fn level(pipeline: *const Pipeline, route: Route) f32 {
            const path = &pipeline.paths[@backingInt(route)];
            const result: f32 = @bitCast(path.level.load(.acquire));

            assert(result >= 0);
            assert(result <= 1);

            return result;
        }

        pub fn run(pipeline: *Pipeline) void {
            assert(!pipeline.streaming());

            var round: u64 = 0;

            while (round < rounds_max) : (round += 1) {
                if (pipeline.requests.stop.load(.acquire)) return;

                pipeline.session() catch |err| {
                    log.warn("audio stopped, and rigby retries in two seconds: {t}", .{err});
                };

                if (pipeline.requests.stop.load(.acquire)) return;

                _ = pipeline.waiter.wait(.{
                    .descriptor = null,
                    .timeout_ms = retry_delay_ms,
                }) catch |err| {
                    log.err("the audio thread could not wait before a retry: {t}", .{err});

                    return;
                };
            }

            unreachable;
        }

        fn session(pipeline: *Pipeline) Error!void {
            assert(!pipeline.streaming());

            try pipeline.open();
            defer pipeline.close();

            var round: u64 = 0;

            while (round < rounds_max) : (round += 1) {
                try pipeline.step();

                const descriptor = pipeline.mixer.get_stream_descriptor();

                _ = try pipeline.waiter.wait(.{ .descriptor = descriptor, .timeout_ms = -1 });

                if (pipeline.requests.stop.load(.acquire)) return;
            }

            unreachable;
        }

        pub fn open(pipeline: *Pipeline) Error!void {
            assert(!pipeline.streaming());

            for (pipeline.loaded) |module| assert(module == null);

            try pipeline.mixer.init(pipeline.mixer_options);
            errdefer pipeline.mixer.deinit();

            try pipeline.attach();

            assert(pipeline.mixer.is_subscribed());
        }

        pub fn close(pipeline: *Pipeline) void {
            assert(pipeline.mixer.is_subscribed());

            pipeline.detach();
            pipeline.mixer.deinit();

            assert(!pipeline.streaming());
        }

        pub fn attach(pipeline: *Pipeline) Error!void {
            assert(!pipeline.mixer.is_subscribed());

            for (pipeline.loaded) |module| assert(module == null);

            pipeline.requests.settings_changed.store(false, .release);
            pipeline.controls_refresh();
            pipeline.settings_set(settings_unpack(pipeline.requests.settings.load(.acquire)));

            try pipeline.defaults_refresh();

            errdefer if (endpoints_virtual) pipeline.endpoints_unload();

            if (endpoints_virtual) try pipeline.endpoints_load();

            try pipeline.mixer.subscribe(Pipeline, pipeline, event_handle);

            pipeline.requests.defaults_changed.store(true, .release);
            pipeline.requests.states_changed.store(true, .release);

            assert(pipeline.mixer.is_subscribed());
        }

        pub fn detach(pipeline: *Pipeline) void {
            assert(pipeline.mixer.is_subscribed());

            if (!endpoints_virtual) {
                if (pipeline.requests.stop.load(.acquire)) pipeline.mixer.leave();
            }

            pipeline.path_close(.microphone);
            pipeline.path_close(.speaker);
            pipeline.mixer.unsubscribe();

            if (endpoints_virtual) pipeline.endpoints_unload();

            pipeline.coverage.store(@backingInt(Coverage.unknown), .release);
            pipeline.defaults_owned.store(@bitCast(Defaults.none), .release);
            pipeline.routes_wanted.store(0, .release);

            assert(!pipeline.streaming());
        }

        pub fn step(pipeline: *Pipeline) Error!void {
            assert(pipeline.mixer.is_subscribed());

            pipeline.controls_refresh();

            if (pipeline.requests.settings_changed.swap(false, .acq_rel)) {
                const bits = pipeline.requests.settings.load(.acquire);

                try pipeline.settings_apply(settings_unpack(bits));
                try pipeline.reference_refresh();
            }

            if (pipeline.requests.states_changed.swap(false, .acq_rel)) {
                try pipeline.states_refresh();
                try pipeline.monitor_refresh();
                try pipeline.reference_refresh();
            }

            if (pipeline.requests.denoiser_reload.swap(false, .acq_rel)) {
                for (&pipeline.paths) |*path| path.chain.denoiser_reload();
            }

            if (pipeline.requests.isolator_reload.swap(false, .acq_rel)) {
                for (&pipeline.paths) |*path| path.chain.isolator_reload();
            }

            if (pipeline.requests.canceller_reload.swap(false, .acq_rel)) {
                pipeline.reference_close();

                for (&pipeline.paths) |*path| path.chain.canceller_reload();

                try pipeline.reference_refresh();
            }

            if (endpoints_virtual) try pipeline.claims_apply();

            if (pipeline.requests.defaults_changed.swap(false, .acq_rel)) {
                try pipeline.defaults_refresh();
                try pipeline.monitor_refresh();
                try pipeline.reference_refresh();
            }

            if (!pipeline.streaming()) return;

            try pipeline.mixer.pump_streams();
            try pipeline.path_transfer(.microphone);
            try pipeline.path_transfer(.speaker);

            assert(pipeline.mixer.is_subscribed());
        }

        pub fn routes_wanted_count(pipeline: *const Pipeline) u32 {
            const result = pipeline.routes_wanted.load(.acquire);

            assert(result <= route_count);

            return result;
        }

        pub fn streaming(pipeline: *const Pipeline) bool {
            assert(pipeline.paths.len == route_count);

            for (&pipeline.paths) |*path| {
                if (path.input != null) return true;
            }

            return false;
        }

        fn event_handle(pipeline: *Pipeline, event: Device.Event, direction: ?Direction) void {
            assert(event.is_valid());

            if (direction) |value| assert(value.is_valid());

            if (event == .default_changed) pipeline.requests.defaults_changed.store(true, .release);

            pipeline.requests.states_changed.store(true, .release);
            pipeline.waiter.wake();
        }

        fn controls_refresh(pipeline: *Pipeline) void {
            assert(pipeline.paths.len == route_count);
            assert(pipeline.settings.valid());

            var changed = false;

            if (pipeline.requests.voice_changed.swap(false, .acq_rel)) {
                pipeline.voice = voice_unpack(pipeline.requests.voice.load(.acquire));
                changed = true;
            }

            if (pipeline.requests.tune.take()) |tune| {
                pipeline.tune = tune;
                changed = true;
            }

            if (pipeline.requests.strip.take()) |strip| {
                pipeline.strip = strip;
                changed = true;
            }

            if (changed) pipeline.settings_set(pipeline.settings);
        }

        fn settings_set(pipeline: *Pipeline, settings: Settings) void {
            assert(pipeline.paths.len == route_count);
            assert(settings.valid());
            assert(settings_unpack(settings_pack(settings)) == settings);

            pipeline.settings = settings;

            for (&pipeline.paths, 0..) |*path, index| {
                const route: Route = @fromBackingInt(@as(u8, @intCast(index)));

                const chain_options = chain_options_of(route, .{
                    .settings = settings,
                    .strip = pipeline.strip,
                    .tune = pipeline.tune,
                    .voice = pipeline.voice,
                });

                path.chain.configure(chain_options);
            }
        }

        fn settings_apply(pipeline: *Pipeline, settings: Settings) Error!void {
            assert(settings.valid());
            assert(pipeline.mixer.is_subscribed());

            const speaker_before = pipeline.settings.speaker_noise_removal;

            pipeline.settings_set(settings);

            if (settings.speaker_noise_removal == speaker_before) return;

            if (endpoints_virtual) {
                if (settings.speaker_noise_removal) {
                    try pipeline.endpoint_load(.speaker_sink);
                } else {
                    pipeline.path_close(.speaker);
                    pipeline.endpoint_unload(.speaker_sink);
                }
            }

            pipeline.requests.states_changed.store(true, .release);

            assert(pipeline.settings.speaker_noise_removal == settings.speaker_noise_removal);
        }

        fn states_refresh(pipeline: *Pipeline) Error!void {
            assert(pipeline.mixer.is_subscribed());

            if (!endpoints_virtual) return pipeline.effects_refresh();

            var wanted_count: u32 = 0;

            for ([_]Route{ .microphone, .speaker }) |route| {
                const path = &pipeline.paths[@backingInt(route)];
                const wanted = try pipeline.route_wanted(route);
                const active = path.input != null;

                if (wanted) wanted_count += 1;
                if (wanted == active) continue;

                if (wanted) {
                    try pipeline.path_open(route);
                } else {
                    pipeline.path_close(route);
                }
            }

            pipeline.routes_wanted.store(wanted_count, .release);

            assert(wanted_count <= route_count);
        }

        fn effects_refresh(pipeline: *Pipeline) Error!void {
            comptime assert(!endpoints_virtual);

            assert(pipeline.mixer.is_subscribed());

            pipeline.mixer.cover(.capture);

            if (pipeline.settings.speaker_noise_removal) pipeline.mixer.cover(.render);

            const coverage = pipeline.mixer.coverage(.capture);

            pipeline.coverage.store(@backingInt(coverage), .release);

            const microphone = try pipeline.effect_microphone_refresh();
            const speaker = try pipeline.effect_speaker_refresh();
            const wanted_count = @as(u32, @intFromBool(microphone)) + @intFromBool(speaker);

            pipeline.routes_wanted.store(wanted_count, .release);

            assert(wanted_count <= route_count);
        }

        fn effect_microphone_refresh(pipeline: *Pipeline) Error!bool {
            const chosen = &pipeline.chosen[@backingInt(Route.microphone)];
            const own = pipeline.microphone_requested();

            if (!own) pipeline.mixer.hold_end();

            if (try pipeline.effect_find(.microphone)) {
                pipeline.mixer.hold_end();
                try pipeline.effect_follow(.microphone, true);

                return true;
            }

            const wanted = own and try pipeline.device_real(.microphone, chosen);

            if (wanted) pipeline.mixer.hold(chosen);

            const running = wanted and try pipeline.effect_running(chosen);

            try pipeline.effect_follow(.microphone, running);

            return wanted;
        }

        fn effect_speaker_refresh(pipeline: *Pipeline) Error!bool {
            const chosen = &pipeline.chosen[@backingInt(Route.speaker)];
            const found = try pipeline.effect_find(.speaker);
            const wanted = found and pipeline.settings.speaker_noise_removal;

            if (found) {
                if (!wanted) pipeline.mixer.decline(chosen);
            }

            try pipeline.effect_follow(.speaker, wanted);

            return wanted;
        }

        fn effect_find(pipeline: *Pipeline, route: Route) Error!bool {
            const direction = endpoints[@backingInt(endpoint_of(route))].direction;
            const path = &pipeline.paths[@backingInt(route)];
            const opened = &pipeline.opened[@backingInt(route)];
            var default: Device.Id = undefined;
            var found: ?Device.Id = null;
            var rank_best: u32 = 0;

            const default_known = try pipeline.default_current(direction, &default);

            pipeline.devices.clear();
            try pipeline.mixer.enumerate(&pipeline.devices, direction);

            for (pipeline.devices.slice()) |*device| {
                if (pipeline.mixer.is_held(&device.id)) continue;
                if (!try pipeline.effect_running(&device.id)) continue;

                const is_default = default_known and device.id.eql(&default);
                const is_opened = path.input != null and device.id.eql(opened);
                const rank: u32 = if (is_opened) 3 else if (is_default) 2 else 1;

                if (rank <= rank_best) {
                    pipeline.mixer.decline(&device.id);

                    continue;
                }

                if (found) |*id| pipeline.mixer.decline(id);

                found = device.id;
                rank_best = rank;
            }

            pipeline.chosen[@backingInt(route)] = found orelse return false;

            return true;
        }

        fn effect_follow(pipeline: *Pipeline, route: Route, running: bool) Error!void {
            const path = &pipeline.paths[@backingInt(route)];

            assert(pipeline.mixer.is_subscribed());

            if (path.input != null) {
                const opened = &pipeline.opened[@backingInt(route)];

                if (running) {
                    if (opened.eql(&pipeline.chosen[@backingInt(route)])) return;
                }

                pipeline.mixer.decline(opened);
                pipeline.path_close(route);
            }

            if (running) try pipeline.path_open(route);

            assert(running or path.input == null);
        }

        fn effect_running(pipeline: *Pipeline, id: *const Device.Id) Error!bool {
            comptime assert(!endpoints_virtual);

            assert(id.is_valid());

            return try pipeline.mixer.get_state(id) == .running;
        }

        fn microphone_requested(pipeline: *const Pipeline) bool {
            if (pipeline.requests.meter.load(.acquire)) return true;

            return pipeline.requests.monitor.load(.acquire);
        }

        fn route_wanted(pipeline: *Pipeline, route: Route) Error!bool {
            assert(pipeline.mixer.is_subscribed());

            const gate = endpoint_of(route);

            if (route == .speaker) {
                if (!pipeline.settings.speaker_noise_removal) return false;
            }

            if (route == .microphone) {
                if (pipeline.microphone_requested()) return true;
            }

            const virtual = &endpoints[@backingInt(gate)];
            const id = try Device.Id.init(virtual.direction, virtual.name);

            assert(id.is_valid());

            const state = pipeline.mixer.get_state(&id) catch |err| switch (err) {
                error.DeviceUnknown => return false,
                else => |failure| return failure,
            };

            return state == .running;
        }

        fn path_open(pipeline: *Pipeline, route: Route) Error!void {
            const path = &pipeline.paths[@backingInt(route)];

            assert(path.input == null);
            assert(path.output == null);

            if (endpoints_virtual) {
                if (!try pipeline.device_choose(route)) {
                    return log.warn("no device is available for the {t}", .{route});
                }
            }

            const ends = pipeline.ends_of(route);

            path.chain.open();

            const input = pipeline.stream_open(
                &.{ .direction = .capture, .ends = ends },
            ) catch |err| {
                path.chain.close();

                return path_refused(route, err);
            };

            const output = pipeline.stream_open(
                &.{ .direction = .render, .ends = ends },
            ) catch |err| {
                pipeline.stream_close(input);
                path.chain.close();

                return path_refused(route, err);
            };

            path.input = input;
            path.output = output;
            pipeline.opened[@backingInt(route)] = pipeline.chosen[@backingInt(route)];

            log.info("the {t} runs from {s} to {s}", .{ route, ends.input, ends.output });

            assert(pipeline.streaming());
        }

        fn path_close(pipeline: *Pipeline, route: Route) void {
            const path = &pipeline.paths[@backingInt(route)];

            if (path.input == null) assert(path.output == null);

            const input = path.input orelse return;
            const output = path.output.?;

            if (route == .microphone) {
                pipeline.monitor_close();
                pipeline.reference_close();
            }

            pipeline.stream_close(input);
            pipeline.stream_close(output);
            path.chain.close();
            path.input = null;
            path.output = null;
            path.level.store(0, .release);
            path.tune_status.store(@bitCast(Tune.Status.idle), .release);

            log.info("the {t} stopped", .{route});

            assert(path.input == null);
            assert(path.output == null);
        }

        fn path_refused(route: Route, err: Error) Error!void {
            assert(route_count == 2);
            assert(@backingInt(route) < route_count);

            switch (err) {
                error.DeviceUnknown, error.DefaultMissing, error.StreamsExhausted => {
                    log.warn("the {t} could not start: {t}", .{ route, err });
                },
                else => return err,
            }
        }

        fn path_transfer(pipeline: *Pipeline, route: Route) Error!void {
            const path = &pipeline.paths[@backingInt(route)];

            if (path.input == null) assert(path.output == null);

            const input = path.input orelse return;
            const output = path.output.?;
            const monitor_stream = if (route == .microphone) pipeline.monitor_stream else null;
            const ends: Outputs = .{ .monitor = monitor_stream, .output = output };
            var reads: u32 = 0;

            if (route == .microphone) pipeline.reference_transfer(path);

            while (reads < reads_max) : (reads += 1) {
                const count = pipeline.mixer.read_stream(input, &pipeline.scratch);

                if (count == 0) break;

                path.chain.push(pipeline.scratch[0..count]);
                try pipeline.path_flush(path, ends);
            }

            try pipeline.path_flush(path, ends);
            path.level.store(@bitCast(path.chain.level()), .release);
            path.tune_status.store(@bitCast(path.chain.tune_status()), .release);

            if (monitor_stream) |handle| {
                if (pipeline.mixer.get_stream_status(handle).killed) {
                    log.warn("the sound server stopped the monitor stream", .{});
                    pipeline.monitor_close();
                    pipeline.requests.states_changed.store(true, .release);
                }
            }

            assert(path.chain.pending().len <= chain_module.output_samples_max);

            if (pipeline.path_killed(path)) {
                log.warn("the sound server stopped the {t} streams", .{route});
                pipeline.path_close(route);
                pipeline.requests.states_changed.store(true, .release);
            }
        }

        fn path_killed(pipeline: *Pipeline, path: *const Path) bool {
            assert(path.input != null);
            assert(path.output != null);

            if (pipeline.mixer.get_stream_status(path.input.?).killed) return true;

            return pipeline.mixer.get_stream_status(path.output.?).killed;
        }

        fn path_flush(pipeline: *Pipeline, path: *Path, outputs: Outputs) Error!void {
            assert(path.output != null);
            assert(path.output.? == outputs.output);

            const pending = path.chain.pending();

            if (pending.len == 0) return;

            const accepted = try pipeline.mixer.write_stream(outputs.output, pending);

            if (outputs.monitor) |monitor_stream| {
                _ = pipeline.mixer.write_stream(monitor_stream, pending[0..accepted]) catch |err| {
                    log.warn("the monitor stream refused audio: {t}", .{err});
                    pipeline.monitor_close();
                };
            }

            path.chain.consume(accepted);
        }

        fn monitor_refresh(pipeline: *Pipeline) Error!void {
            assert(pipeline.mixer.is_subscribed());
            assert(route_count == 2);

            const path = &pipeline.paths[@backingInt(Route.microphone)];

            if (!pipeline.requests.monitor.load(.acquire)) return pipeline.monitor_close();
            if (path.input == null) return pipeline.monitor_close();

            var device: Device.Id = undefined;

            if (!try pipeline.device_real(.speaker, &device)) {
                pipeline.monitor_close();

                return log.warn("no output device is available for the monitor", .{});
            }

            if (pipeline.monitor_stream != null) {
                if (std.mem.eql(u8, device.slice(), pipeline.monitor_device.slice())) return;
            }

            pipeline.monitor_close();

            const opening: Opening = .{
                .direction = .render,
                .ends = .{ .input = microphone_sink, .output = device.slice() },
            };

            pipeline.monitor_stream = pipeline.stream_open(&opening) catch |err| {
                return path_refused(.microphone, err);
            };

            pipeline.monitor_device = device;

            log.info("the monitor plays the microphone on {s}", .{device.slice()});
        }

        fn monitor_close(pipeline: *Pipeline) void {
            assert(pipeline.paths.len == route_count);
            assert(route_count == 2);

            const handle = pipeline.monitor_stream orelse return;

            pipeline.stream_close(handle);
            pipeline.monitor_stream = null;

            log.info("the monitor stopped", .{});
        }

        fn reference_refresh(pipeline: *Pipeline) Error!void {
            assert(pipeline.mixer.is_subscribed());
            assert(route_count == 2);

            const path = &pipeline.paths[@backingInt(Route.microphone)];

            if (!pipeline.reference_wanted(path)) return pipeline.reference_close();

            var sink: Device.Id = undefined;

            if (!try pipeline.default_current(.render, &sink)) return pipeline.reference_close();
            if (std.mem.eql(u8, sink.slice(), microphone_sink)) return pipeline.reference_close();

            var source: Device.Id = undefined;

            if (!try monitor_of(&sink, &source)) return pipeline.reference_close();

            if (pipeline.reference_stream != null) {
                if (std.mem.eql(u8, source.slice(), pipeline.reference_device.slice())) return;
            }

            pipeline.reference_close();

            const opening: Opening = .{
                .direction = .capture,
                .ends = .{ .input = source.slice(), .output = microphone_sink },
            };

            pipeline.reference_stream = pipeline.stream_open(&opening) catch |err| {
                return path_refused(.microphone, err);
            };

            pipeline.reference_device = source;
            path.chain.reference_start();

            log.info("echo cancellation records the reference from {s}", .{source.slice()});
        }

        fn reference_wanted(pipeline: *const Pipeline, path: *const Path) bool {
            assert(pipeline.paths.len == route_count);
            assert(path == &pipeline.paths[@backingInt(Route.microphone)]);

            if (path.input == null) return false;
            if (!pipeline.settings.echo_cancellation) return false;
            if (pipeline.requests.monitor.load(.acquire)) return false;

            return path.chain.echo_ready();
        }

        fn reference_close(pipeline: *Pipeline) void {
            assert(pipeline.paths.len == route_count);
            assert(route_count == 2);

            const handle = pipeline.reference_stream orelse return;

            pipeline.stream_close(handle);
            pipeline.reference_stream = null;
            pipeline.paths[@backingInt(Route.microphone)].chain.reference_stop();

            log.info("echo cancellation stopped recording the reference", .{});
        }

        fn reference_transfer(pipeline: *Pipeline, path: *Path) void {
            assert(path == &pipeline.paths[@backingInt(Route.microphone)]);
            assert(path.input != null);

            const handle = pipeline.reference_stream orelse return;
            var reads: u32 = 0;

            while (reads < reads_max) : (reads += 1) {
                const count = pipeline.mixer.read_stream(handle, &pipeline.scratch);

                if (count == 0) break;

                path.chain.reference_push(pipeline.scratch[0..count]);
            }

            if (pipeline.mixer.get_stream_status(handle).killed) {
                log.warn("the sound server stopped the echo reference stream", .{});
                pipeline.reference_close();
                pipeline.requests.states_changed.store(true, .release);
            }
        }

        fn stream_open(pipeline: *Pipeline, opening: *const Opening) Error!Stream.Handle {
            assert(opening.ends.input.len > 0);
            assert(opening.ends.output.len > 0);

            const device = switch (opening.direction) {
                .capture => opening.ends.input,
                .render => opening.ends.output,
            };

            const options: Stream.Options = .{
                .channels = channels_of(opening.direction),
                .device = device,
                .direction = opening.direction,
                .name = "rigby",
            };

            const result = try pipeline.mixer.open_stream(&options);

            assert(@backingInt(result) < mantra.limits.stream_count_max);

            return result;
        }

        fn stream_close(pipeline: *Pipeline, handle: Stream.Handle) void {
            assert(@backingInt(handle) < mantra.limits.stream_count_max);
            assert(pipeline.mixer.is_subscribed());

            pipeline.mixer.close_stream(handle) catch |err| {
                log.warn("a stream did not close cleanly: {t}", .{err});
            };
        }

        fn ends_of(pipeline: *Pipeline, route: Route) Ends {
            const chosen = &pipeline.chosen[@backingInt(route)];
            const device = chosen.slice();

            assert(chosen.is_valid());
            assert(!endpoint_owned(device));

            if (!endpoints_virtual) {
                const parts: NameParts = .{
                    .device = device,
                    .suffix = switch (route) {
                        .microphone => effect_microphone_suffix,
                        .speaker => effect_speaker_suffix,
                    },
                };

                const name = name_join(&pipeline.effect_name, &parts) orelse device;

                return .{ .input = name, .output = name };
            }

            return switch (route) {
                .microphone => .{ .input = device, .output = microphone_sink },
                .speaker => .{ .input = speaker_monitor, .output = device },
            };
        }

        fn device_choose(pipeline: *Pipeline, route: Route) Error!bool {
            assert(@backingInt(route) < route_count);

            const chosen = &pipeline.chosen[@backingInt(route)];

            if (!try pipeline.device_real(route, chosen)) return false;

            assert(!endpoint_owned(chosen.slice()));

            return true;
        }

        fn device_real(pipeline: *Pipeline, route: Route, found: *Device.Id) Error!bool {
            assert(@backingInt(route) < route_count);

            const direction = endpoints[@backingInt(endpoint_of(route))].direction;
            var current: Device.Id = undefined;

            if (try pipeline.default_current(direction, &current)) {
                if (!endpoint_owned(current.slice())) {
                    found.* = current;

                    return true;
                }
            }

            const preferred = if (pipeline.preferred[@backingInt(route)]) |*id| id.slice() else "";
            var first: ?usize = null;

            pipeline.devices.clear();
            try pipeline.mixer.enumerate(&pipeline.devices, direction);

            const devices = pipeline.devices.slice();

            for (devices, 0..) |*device, index| {
                const name = device.id.slice();

                if (endpoint_owned(name)) continue;

                if (std.mem.eql(u8, name, preferred)) {
                    found.* = device.id;

                    return true;
                }

                if (std.mem.endsWith(u8, name, monitor_suffix)) continue;
                if (first == null) first = index;
            }

            const index = first orelse return false;

            found.* = devices[index].id;

            return true;
        }

        fn default_current(
            pipeline: *Pipeline,
            direction: Direction,
            current: *Device.Id,
        ) Error!bool {
            assert(direction.is_valid());

            current.* = pipeline.mixer.default(direction) catch |err| switch (err) {
                error.DefaultMissing, error.DeviceUnknown => return false,
                else => |failure| return failure,
            };

            assert(current.direction == direction);

            return true;
        }

        fn defaults_refresh(pipeline: *Pipeline) Error!void {
            assert(route_count == 2);
            assert(pipeline.preferred.len == route_count);

            var owned: Defaults = .none;

            for ([_]Route{ .microphone, .speaker }) |route| {
                const virtual = &endpoints[@backingInt(endpoint_of(route))];
                var current: Device.Id = undefined;

                if (!try pipeline.default_current(virtual.direction, &current)) continue;

                const name = current.slice();

                if (std.mem.eql(u8, name, virtual.name)) {
                    switch (route) {
                        .microphone => owned.microphone = true,
                        .speaker => owned.speaker = true,
                    }

                    continue;
                }

                if (endpoint_owned(name)) continue;

                pipeline.preferred[@backingInt(route)] = current;
            }

            pipeline.defaults_owned.store(@bitCast(owned), .release);
        }

        fn claims_apply(pipeline: *Pipeline) Error!void {
            assert(pipeline.mixer.is_subscribed());
            assert(pipeline.requests.claims.len == route_count);

            for ([_]Route{ .microphone, .speaker }) |route| {
                const slot = &pipeline.requests.claims[@backingInt(route)];
                const claim: Claim = @fromBackingInt(slot.swap(@backingInt(Claim.none), .acq_rel));

                switch (claim) {
                    .none => {},
                    .release => try pipeline.default_release(route),
                    .take => try pipeline.default_take(route),
                }
            }
        }

        fn default_take(pipeline: *Pipeline, route: Route) Error!void {
            assert(pipeline.mixer.is_subscribed());
            assert(@backingInt(route) < route_count);

            const virtual = &endpoints[@backingInt(endpoint_of(route))];
            const id = try Device.Id.init(virtual.direction, virtual.name);

            try pipeline.defaults_refresh();

            pipeline.mixer.set_default(&id) catch |err| switch (err) {
                error.DeviceUnknown => {
                    log.warn("{s} is missing, so it cannot become the default", .{virtual.name});

                    return;
                },
                else => |failure| return failure,
            };

            log.info("{s} is the system default now", .{virtual.name});
            pipeline.requests.defaults_changed.store(true, .release);
        }

        fn default_release(pipeline: *Pipeline, route: Route) Error!void {
            assert(pipeline.mixer.is_subscribed());
            assert(@backingInt(route) < route_count);

            const virtual = &endpoints[@backingInt(endpoint_of(route))];
            var current: Device.Id = undefined;
            var real: Device.Id = undefined;

            if (!try pipeline.default_current(virtual.direction, &current)) return;
            if (!std.mem.eql(u8, current.slice(), virtual.name)) return;

            if (!try pipeline.device_real(route, &real)) {
                return log.warn("no other device can take the default for the {t}", .{route});
            }

            pipeline.mixer.set_default(&real) catch |err| switch (err) {
                error.DeviceUnknown => {
                    return log.warn("{s} went away before it became the default", .{real.slice()});
                },
                else => |failure| return failure,
            };

            log.info("{s} is the system default again", .{real.slice()});
            pipeline.requests.defaults_changed.store(true, .release);
        }

        fn endpoints_load(pipeline: *Pipeline) Error!void {
            for (pipeline.loaded) |module| assert(module == null);

            try pipeline.endpoint_load(.microphone_sink);
            try pipeline.endpoint_load(.microphone_source);

            if (pipeline.settings.speaker_noise_removal) try pipeline.endpoint_load(.speaker_sink);
        }

        fn endpoint_load(pipeline: *Pipeline, endpoint: Endpoint) Error!void {
            const slot = &pipeline.loaded[@backingInt(endpoint)];
            const virtual = &endpoints[@backingInt(endpoint)];

            assert(slot.* == null);

            const id = try Device.Id.init(virtual.direction, virtual.name);

            const owner = pipeline.mixer.get_owner(&id) catch |err| switch (err) {
                error.DeviceUnknown => {
                    slot.* = try pipeline.mixer.load_module(virtual.module, virtual.arguments);

                    assert(slot.* != null);

                    return;
                },
                else => |failure| return failure,
            };

            switch (owner) {
                .module => |module| {
                    slot.* = module;

                    log.info(
                        "{s} is left from an earlier run, and rigby takes it over",
                        .{virtual.name},
                    );
                },
                .none => {
                    log.info("{s} exists outside any module, and rigby uses it", .{virtual.name});
                },
            }
        }

        fn endpoint_unload(pipeline: *Pipeline, endpoint: Endpoint) void {
            assert(@backingInt(endpoint) < endpoint_count);
            assert(pipeline.mixer.is_subscribed() or !pipeline.streaming());

            const slot = &pipeline.loaded[@backingInt(endpoint)];
            const module = slot.* orelse return;

            slot.* = null;

            pipeline.mixer.unload_module(module) catch |err| {
                log.warn(
                    "{s} was not unloaded: {t}",
                    .{ endpoints[@backingInt(endpoint)].name, err },
                );
            };
        }

        fn endpoints_unload(pipeline: *Pipeline) void {
            assert(endpoint_count == 3);
            assert(!pipeline.streaming());

            pipeline.endpoint_unload(.microphone_source);
            pipeline.endpoint_unload(.microphone_sink);
            pipeline.endpoint_unload(.speaker_sink);
        }
    };
}

const Wanted = struct {
    settings: Settings,
    strip: Strip.Controls,
    tune: Tune.Controls,
    voice: Voice.Controls,
};

fn chain_options_of(route: Route, wanted: Wanted) chain_module.Options {
    assert(wanted.settings.valid());
    assert(wanted.strip.valid());
    assert(wanted.tune.valid());
    assert(wanted.voice.valid());
    assert(route_count == 2);

    const settings = wanted.settings;

    return switch (route) {
        .microphone => .{
            .conversion = settings.voice_conversion,
            .denoise = settings.noise_removal,
            .echo_cancellation = settings.echo_cancellation,
            .strength_percent = settings.noise_removal_percent,
            .strip = wanted.strip,
            .tune = wanted.tune,
            .voice = wanted.voice,
            .voice_isolation = settings.voice_isolation,
        },
        .speaker => .{
            .conversion = false,
            .denoise = true,
            .echo_cancellation = false,
            .strength_percent = chain_module.strength_percent_max,
            .strip = .neutral,
            .tune = .neutral,
            .voice = .neutral,
            .voice_isolation = false,
        },
    };
}

fn channels_of(direction: Direction) u8 {
    assert(direction.is_valid());
    assert(chain_module.channels <= mantra.limits.stream_channels_max);

    return switch (direction) {
        .capture => 1,
        .render => chain_module.channels,
    };
}

fn endpoint_of(route: Route) Endpoint {
    assert(route_count == 2);
    assert(endpoint_count == 3);

    return switch (route) {
        .microphone => .microphone_source,
        .speaker => .speaker_sink,
    };
}

fn monitor_of(sink: *const Device.Id, source: *Device.Id) mantra.Error!bool {
    assert(sink.is_valid());
    assert(sink.direction == .render);

    const parts: NameParts = .{ .device = sink.slice(), .suffix = monitor_suffix };
    var bytes: [reference_name_bytes_max]u8 = undefined;
    const name = name_join(&bytes, &parts) orelse return false;

    source.* = try Device.Id.init(.capture, name);

    assert(source.is_valid());

    return true;
}

const NameParts = struct {
    device: []const u8,
    suffix: []const u8,
};

fn name_join(buffer: *[reference_name_bytes_max]u8, parts: *const NameParts) ?[]const u8 {
    assert(parts.device.len > 0);
    assert(parts.suffix.len > 0);

    const length = parts.device.len + parts.suffix.len;

    if (length > buffer.len) return null;

    @memcpy(buffer[0..parts.device.len], parts.device);
    @memcpy(buffer[parts.device.len..length], parts.suffix);

    return buffer[0..length];
}

fn endpoint_owned(name: []const u8) bool {
    assert(endpoint_prefix.len > 0);
    assert(name.len <= mantra.limits.id_bytes_max);

    return std.mem.startsWith(u8, name, endpoint_prefix);
}

fn SeqlockType(comptime Value: type) type {
    comptime assert(@bitSizeOf(Value) % 64 == 0);
    comptime assert(@hasDecl(Value, "valid"));

    return struct {
        changed: std.atomic.Value(bool),
        sequence: std.atomic.Value(u32),
        words: [word_count]std.atomic.Value(u64),

        const Seqlock = @This();
        const word_count: u32 = @divExact(@bitSizeOf(Value), 64);

        fn init(value: *const Value) Seqlock {
            assert(value.valid());
            assert(word_count > 0);

            const words: [word_count]u64 = @bitCast(value.*);

            var result: Seqlock = .{
                .changed = .init(false),
                .sequence = .init(0),
                .words = undefined,
            };

            for (&result.words, words) |*slot, word| slot.* = .init(word);

            return result;
        }

        fn store(seqlock: *Seqlock, value: *const Value) void {
            assert(value.valid());

            const words: [word_count]u64 = @bitCast(value.*);
            const sequence = seqlock.sequence.load(.monotonic);

            assert(sequence % 2 == 0);

            seqlock.sequence.store(sequence +% 1, .monotonic);

            for (&seqlock.words, words) |*slot, word| slot.store(word, .release);

            seqlock.sequence.store(sequence +% 2, .release);
            seqlock.changed.store(true, .release);
        }

        fn take(seqlock: *Seqlock) ?Value {
            assert(word_count == seqlock.words.len);

            if (!seqlock.changed.swap(false, .acq_rel)) return null;

            const result = seqlock.load() orelse {
                seqlock.changed.store(true, .release);

                return null;
            };

            assert(result.valid());

            return result;
        }

        fn load(seqlock: *const Seqlock) ?Value {
            assert(word_count == seqlock.words.len);

            const before = seqlock.sequence.load(.acquire);

            if (before % 2 == 1) return null;

            var words: [word_count]u64 = undefined;

            for (&words, &seqlock.words) |*word, *slot| word.* = slot.load(.acquire);

            const after = seqlock.sequence.load(.acquire);

            if (after != before) return null;

            const result: Value = @bitCast(words);

            assert(result.valid());

            return result;
        }
    };
}

pub fn settings_pack(settings: Settings) u64 {
    assert(settings.valid());
    assert(@sizeOf(Settings) == @sizeOf(u64));

    const result: u64 = @bitCast(settings);

    assert(result >> settings_bits_used == 0);

    return result;
}

pub fn settings_unpack(bits: u64) Settings {
    assert(bits >> settings_bits_used == 0);
    assert(@bitSizeOf(Settings) == 64);

    const result: Settings = @bitCast(bits);

    assert(result.valid());
    assert(settings_pack(result) == bits);

    return result;
}

fn voice_unpack(bits: u64) Voice.Controls {
    assert(@bitSizeOf(Voice.Controls) == 64);
    assert(bits >> voice_bits_used == 0);

    const result: Voice.Controls = @bitCast(bits);

    assert(result.valid());

    return result;
}

const testing = std.testing;

const Probe = packed struct(u128) {
    first: u64,
    second: u64,

    pub fn valid(probe: Probe) bool {
        comptime assert(@sizeOf(@TypeOf(probe)) == 2 * @sizeOf(u64));

        return probe.first == probe.second;
    }
};

fn probe_write(seqlock: *SeqlockType(Probe), count: u64) void {
    assert(count > 0);
    assert(count < std.math.maxInt(u64));

    for (1..count + 1) |index| {
        const probe: Probe = .{ .first = index, .second = index };

        seqlock.store(&probe);
    }
}

test "a seqlock hands each stored value over once, and a write in progress defers the take" {
    const first: Probe = .{ .first = 1, .second = 1 };
    const second: Probe = .{ .first = 2, .second = 2 };
    var seqlock: SeqlockType(Probe) = .init(&first);

    const taken_early = seqlock.take();

    try testing.expectEqual(@as(?Probe, null), taken_early);
    try testing.expectEqual(@as(?Probe, first), seqlock.load());

    seqlock.store(&second);

    const taken_second = seqlock.take();
    const taken_twice = seqlock.take();

    try testing.expectEqual(@as(?Probe, second), taken_second);
    try testing.expectEqual(@as(?Probe, null), taken_twice);

    seqlock.store(&first);
    seqlock.sequence.store(seqlock.sequence.load(.monotonic) +% 1, .monotonic);

    const taken_midway = seqlock.take();

    try testing.expectEqual(@as(?Probe, null), taken_midway);
    try testing.expect(seqlock.changed.load(.acquire));

    seqlock.sequence.store(seqlock.sequence.load(.monotonic) +% 1, .monotonic);

    const taken_first = seqlock.take();
    const taken_last = seqlock.take();

    try testing.expectEqual(@as(?Probe, first), taken_first);
    try testing.expectEqual(@as(?Probe, null), taken_last);
}

test "a reader racing a writer never takes a value that mixes two stores" {
    const count: u64 = 200_000;
    const reads_limit: u64 = 1 << 32;
    const start: Probe = .{ .first = 0, .second = 0 };
    var seqlock: SeqlockType(Probe) = .init(&start);
    var last: u64 = 0;
    var taken: u64 = 0;

    const config: std.Thread.SpawnConfig = .{
        .allocator = null,
        .stack_size = std.Thread.SpawnConfig.default_stack_size,
    };

    const writer = try std.Thread.spawn(config, probe_write, .{ &seqlock, count });

    for (0..reads_limit) |_| {
        if (seqlock.take()) |probe| {
            try testing.expectEqual(probe.first, probe.second);
            try testing.expect(probe.first >= last);

            last = probe.first;
            taken += 1;
        }

        if (last == count) break;
    }

    writer.join();

    if (seqlock.take()) |probe| last = probe.first;

    try testing.expectEqual(count, last);
    try testing.expect(taken > 0);
}

test "capture streams stay mono and render streams carry the stereo chain" {
    try testing.expectEqual(@as(u8, 1), channels_of(.capture));
    try testing.expectEqual(@as(u8, 2), channels_of(.render));
    try testing.expectEqual(@as(u32, channels_of(.render)), chain_module.channels);
}
