const std = @import("std");

const duplex = @import("src/duplex.zig");
const frame_mailbox = @import("src/frame_mailbox.zig");
const manifest = @import("build.zig.zon");

const assert = std.debug.assert;

const Component = struct {
    name: []const u8,
    root: []const u8,
    version: u32,
};

const Context = struct {
    bounded: *std.Build.Module,
    builder: *std.Build,
    manifest: *std.Build.Module,
    melos: *std.Build.Module,
    reincarnation: *std.Build.Module,
    snapshot_options: *std.Build.Module,
    toml: *std.Build.Module,
    filters: []const []const u8,
    kernels_half: std.Build.LazyPath,
    kernels_single: std.Build.LazyPath,
    optimize: std.lang.Optimize,
    snapshot_directory: []const u8,
    steps: Steps,
    strip: bool,
    target: std.Build.ResolvedTarget,
};

const Platform = struct {
    ghost: *std.Build.Dependency,
    mantra: *std.Build.Dependency,
    target: std.Build.ResolvedTarget,
    umbra: *std.Build.Dependency,
};

const Steps = struct {
    bench_cpu: *std.Build.Step,
    bench_gpu: *std.Build.Step,
    check: *std.Build.Step,
    continuous_integration: *std.Build.Step,
    evaluation: *std.Build.Step,
    fuzz: *std.Build.Step,
    fuzz_build: *std.Build.Step,
    fuzz_smoke: *std.Build.Step,
    run: *std.Build.Step,
    snapshot: *std.Build.Step,
    test_all: *std.Build.Step,
    test_device: *std.Build.Step,
    test_fake: *std.Build.Step,
    test_format: *std.Build.Step,
    test_gpu: *std.Build.Step,
    test_linux: *std.Build.Step,
    test_model: *std.Build.Step,
    test_tidy: *std.Build.Step,
    test_unit: *std.Build.Step,
    test_windows: *std.Build.Step,
};

const Suite = enum {
    device,
    fake,
    gpu,
    model,
    unit,

    fn default_filters(suite: Suite) []const []const u8 {
        assert(@typeInfo(Suite).@"enum".field_names.len == 5);
        assert(@backingInt(suite) <= @backingInt(Suite.unit));

        return switch (suite) {
            .device => &.{"device_tests.test."},
            .fake => &.{ "fake_tests.test.", "platform.fake.test.", "testing.fake_" },
            .gpu => &.{ "gpu_tests.test.", "testing." },
            .model => &.{
                "model_tests.test.",
                "audio.deepfilter.test.",
                "audio.echo_canceller.test.",
                "audio.isolator.test.",
                "evaluation.test.",
            },
            .unit => &.{},
        };
    }

    fn root(suite: Suite) []const u8 {
        const result = switch (suite) {
            .device => "src/device_tests.zig",
            .fake => "src/fake_tests.zig",
            .gpu => "src/gpu_tests.zig",
            .model => "src/model_tests.zig",
            .unit => "src/unit_tests.zig",
        };

        assert(std.mem.startsWith(u8, result, "src/"));

        return result;
    }

    fn shards(suite: Suite) u32 {
        assert(@typeInfo(Suite).@"enum".field_names.len == 5);
        assert(@backingInt(suite) <= @backingInt(Suite.unit));

        return switch (suite) {
            .device, .fake, .gpu => 1,
            .model => test_shards_model,
            .unit => test_shards_unit,
        };
    }
};

const PlatformSuite = struct {
    link_libc: bool,
    name: []const u8,
    os: std.Target.Os.Tag,
    root: []const u8,
};

const Asset = struct {
    name: []const u8,
    path: []const u8,
};

const emoji = [_]Asset{
    .{ .name = "emoji_birthday_cake", .path = "assets/birthday_cake.png" },
    .{ .name = "emoji_clapping_hands", .path = "assets/clapping_hands.png" },
    .{ .name = "emoji_crying_face", .path = "assets/crying_face.png" },
    .{ .name = "emoji_exploding_head", .path = "assets/exploding_head.png" },
    .{ .name = "emoji_eyes", .path = "assets/eyes.png" },
    .{ .name = "emoji_face_screaming_in_fear", .path = "assets/face_screaming_in_fear.png" },
    .{ .name = "emoji_face_with_open_mouth", .path = "assets/face_with_open_mouth.png" },
    .{ .name = "emoji_face_with_tears_of_joy", .path = "assets/face_with_tears_of_joy.png" },
    .{ .name = "emoji_fire", .path = "assets/fire.png" },
    .{ .name = "emoji_flexed_biceps", .path = "assets/flexed_biceps.png" },
    .{ .name = "emoji_folded_hands", .path = "assets/folded_hands.png" },
    .{ .name = "emoji_hot_beverage", .path = "assets/hot_beverage.png" },
    .{ .name = "emoji_hundred_points", .path = "assets/hundred_points.png" },
    .{ .name = "emoji_light_bulb", .path = "assets/light_bulb.png" },
    .{ .name = "emoji_ok_hand", .path = "assets/ok_hand.png" },
    .{ .name = "emoji_party_popper", .path = "assets/party_popper.png" },
    .{ .name = "emoji_partying_face", .path = "assets/partying_face.png" },
    .{ .name = "emoji_raised_hand", .path = "assets/raised_hand.png" },
    .{ .name = "emoji_raising_hands", .path = "assets/raising_hands.png" },
    .{ .name = "emoji_red_heart", .path = "assets/red_heart.png" },
    .{ .name = "emoji_rocket", .path = "assets/rocket.png" },
    .{
        .name = "emoji_rolling_on_the_floor_laughing",
        .path = "assets/rolling_on_the_floor_laughing.png",
    },
    .{ .name = "emoji_sleeping_face", .path = "assets/sleeping_face.png" },
    .{
        .name = "emoji_smiling_face_with_heart_eyes",
        .path = "assets/smiling_face_with_heart_eyes.png",
    },
    .{
        .name = "emoji_smiling_face_with_sunglasses",
        .path = "assets/smiling_face_with_sunglasses.png",
    },
    .{ .name = "emoji_sparkles", .path = "assets/sparkles.png" },
    .{ .name = "emoji_star_struck", .path = "assets/star_struck.png" },
    .{ .name = "emoji_thinking_face", .path = "assets/thinking_face.png" },
    .{ .name = "emoji_thumbs_down", .path = "assets/thumbs_down.png" },
    .{ .name = "emoji_thumbs_up", .path = "assets/thumbs_up.png" },
    .{ .name = "emoji_trophy", .path = "assets/trophy.png" },
    .{ .name = "emoji_waving_hand", .path = "assets/waving_hand.png" },
};

const fonts = [_]Asset{
    .{ .name = "font_medium", .path = "assets/atkinson-hyperlegible-next-medium.ttf" },
    .{ .name = "font_regular", .path = "assets/atkinson-hyperlegible-next-regular.ttf" },
    .{ .name = "font_semibold", .path = "assets/atkinson-hyperlegible-next-semibold.ttf" },
};

const branding = [_]Asset{
    .{ .name = "mark", .path = "assets/rigby-mark-small.svg" },
    .{ .name = "tray_idle", .path = "assets/idle.rgba" },
    .{ .name = "window_icon", .path = "assets/rigby-icon.ico" },
};

const pictures = [_]Asset{
    .{ .name = "look_sample", .path = "assets/look_sample.jpg" },
};

const supported_targets = [_]std.Target.Query{
    .{ .cpu_arch = .x86_64, .os_tag = .linux, .abi = .gnu },
    .{ .cpu_arch = .x86_64, .os_tag = .windows, .abi = .gnu },
};

const bench_root = "src/bench.zig";

const components = [_]Component{
    .{ .name = "camera", .root = "src/camera_library.zig", .version = frame_mailbox.version },
    .{ .name = "sound", .root = "src/effect_library.zig", .version = duplex.version },
};

const evaluation_root = "src/evaluation.zig";
const format_paths = [_][]const u8{ "build.zig", "src", "tools/test_runner.zig" };
const fuzz_root = "src/fuzz_tests.zig";
const icon_sizes = [_]u32{ 16, 22, 24, 32, 48, 64, 128, 256, 512 };
const kernels_root = "src/engine/kernels.zig";

const licenses = [_][]const u8{
    "cssgram",
    "deepfilternet",
    "depth-anything",
    "fluent-emoji",
    "glm-4-voice",
    "liveportrait",
    "localvqe",
    "look-sample",
    "mediapipe",
    "rnnoise",
    "voxlock",
    "x-vc",
};

const linux_tests_root = "src/linux_tests.zig";
const main_root = "src/main.zig";

const platform_suites = [_]PlatformSuite{
    .{ .link_libc = false, .name = "linux", .os = .linux, .root = linux_tests_root },
    .{ .link_libc = true, .name = "linux-libc", .os = .linux, .root = linux_tests_root },
    .{ .link_libc = true, .name = "windows", .os = .windows, .root = windows_tests_root },
};

const test_runner_path = "tools/test_runner.zig";
const test_shards_model: u32 = 4;
const test_shards_unit: u32 = 12;
const timing_root = "src/timing_tests.zig";
const windows_tests_root = "src/windows_tests.zig";

comptime {
    assert(format_paths.len == 3);
    assert(licenses.len == 12);
    assert(std.mem.endsWith(u8, linux_tests_root, "_tests.zig"));
    assert(std.mem.endsWith(u8, windows_tests_root, "_tests.zig"));
    assert(platform_suites.len == 3);
    assert(supported_targets.len == 2);
    assert(test_shards_model > 0);
    assert(test_shards_unit > 0);
}

pub fn build(builder: *std.Build) void {
    assert(builder.graph.host.result.ptrBitWidth() == 64);

    const filters = builder.option(
        []const []const u8,
        "test-filter",
        "Skip tests that do not match any filter",
    ) orelse &.{};

    const updates = builder.option(
        bool,
        "updates",
        "Build a release that replaces itself with each newer signed release",
    ) orelse false;

    const snapshot_directory = builder.option(
        []const u8,
        "snapshot-dir",
        "Directory the snapshot step writes the window images to",
    ) orelse "zig-out/snapshots";

    const optimize = builder.standardOptimizeOption(.{ .preferred_optimize_mode = null });
    const target = builder.standardTargetOptions(.{ .whitelist = null, .default_target = .{} });

    const strip = builder.option(
        bool,
        "strip",
        "Strip debug info and symbol tables",
    ) orelse strip_default(optimize);

    const context = context_declare(builder, &.{
        .filters = filters,
        .optimize = optimize,
        .snapshot_directory = snapshot_directory,
        .strip = strip,
        .target = target,
        .updates = updates,
    });

    assert(context.filters.len < 64);

    add_format(&context);
    add_licenses(&context);

    if (target.result.os.tag == .linux) add_desktop_files(&context);

    if (target.result.os.tag == .windows) add_components(&context);

    const main = add_main(&context);

    add_suite(&context, .{ .main = main, .suite = .device });
    add_suite(&context, .{ .main = main, .suite = .fake });
    add_suite(&context, .{ .main = main, .suite = .gpu });
    add_suite(&context, .{ .main = main, .suite = .model });
    add_suite(&context, .{ .main = main, .suite = .unit });
    add_tidy_tests(&context);
    add_snapshots(&context);
    add_platform_tests(&context);
    add_fuzz(&context);
    add_bench(&context);
    add_bench_cpu(&context);
    add_evaluation(&context);
    add_check_targets(&context);

    context.steps.continuous_integration.dependOn(context.steps.check);
    context.steps.continuous_integration.dependOn(context.steps.test_all);
    context.steps.continuous_integration.dependOn(context.steps.fuzz_smoke);
}

const ContextOptions = struct {
    filters: []const []const u8,
    optimize: std.lang.Optimize,
    snapshot_directory: []const u8,
    strip: bool,
    target: std.Build.ResolvedTarget,
    updates: bool,
};

fn context_declare(builder: *std.Build, options: *const ContextOptions) Context {
    assert(builder.graph.host.result.ptrBitWidth() == 64);
    assert(options.snapshot_directory.len > 0);

    const version = if (options.updates) manifest.version else manifest.version ++ "-dev";
    const manifest_options = builder.addOptions();

    manifest_options.addOption([]const u8, "version", version);

    const snapshot_off = builder.addOptions();

    snapshot_off.addOption(bool, "save", false);
    snapshot_off.addOption([]const u8, "directory", options.snapshot_directory);

    const dependency_options: struct {} = .{};
    const bounded = builder.dependency("bounded", dependency_options);
    const melos = builder.dependency("melos", dependency_options);
    const reincarnation = builder.dependency("reincarnation", dependency_options);
    const toml = builder.dependency("toml", dependency_options);

    return .{
        .bounded = bounded.module("bounded"),
        .builder = builder,
        .manifest = manifest_options.createModule(),
        .melos = melos.module("melos"),
        .reincarnation = reincarnation.module("reincarnation"),
        .snapshot_options = snapshot_off.createModule(),
        .toml = toml.module("toml"),
        .filters = options.filters,
        .kernels_half = kernels(builder, .half),
        .kernels_single = kernels(builder, .single),
        .optimize = options.optimize,
        .snapshot_directory = options.snapshot_directory,
        .steps = steps_declare(builder),
        .strip = options.strip,
        .target = options.target,
    };
}

fn platform_of(context: *const Context, target: std.Build.ResolvedTarget) Platform {
    assert(target.result.ptrBitWidth() == 64);
    assert(context.filters.len < 64);

    const builder = context.builder;

    return .{
        .ghost = builder.dependency("ghost", .{
            .optimize = context.optimize,
            .strip = context.strip,
            .target = target,
        }),
        .mantra = builder.dependency("mantra", .{
            .optimize = context.optimize,
            .target = target,
        }),
        .target = target,
        .umbra = builder.dependency("umbra", .{
            .optimize = context.optimize,
            .target = target,
        }),
    };
}

fn strip_default(optimize: std.lang.Optimize) bool {
    assert(@backingInt(optimize) <= @backingInt(std.lang.Optimize.small));
    assert(@typeInfo(std.lang.Optimize).@"enum".field_names.len == 4);

    return switch (optimize) {
        .debug, .safe => false,
        .fast, .small => true,
    };
}

fn steps_declare(builder: *std.Build) Steps {
    assert(builder.graph.host.result.ptrBitWidth() == 64);

    const result = Steps{
        .bench_cpu = builder.step("bench:cpu", "Time the CPU executor and the JPEG decoder"),
        .bench_gpu = builder.step("bench:gpu", "Time the GPU executor at every internal size"),
        .check = builder.step("check", "Compile every artifact without running it"),
        .continuous_integration = builder.step("ci", "Run every check, test, and fuzz smoke"),
        .evaluation = builder.step("eval", "Build the matting evaluation into zig-out/bin"),
        .fuzz = builder.step("fuzz", "Run a fuzzer: zig build fuzz -- <fuzzer> [seed] [events]"),
        .fuzz_build = builder.step("fuzz:build", "Compile the fuzzers without running them"),
        .fuzz_smoke = builder.step("fuzz:smoke", "Run every fuzzer briefly with a fixed seed"),
        .run = builder.step("run", "Build and run the application"),
        .snapshot = builder.step("snapshot", "Render the window states to PNG images"),
        .test_all = builder.step("test", "Run every test suite and the format check"),
        .test_device = builder.step("test:device", "Drive the real camera and loopback device"),
        .test_fake = builder.step("test:fake", "Run the end to end tests against the fake backend"),
        .test_format = builder.step("test:fmt", "Check that every source file is formatted"),
        .test_gpu = builder.step("test:gpu", "Run the networks on the NVIDIA GPU"),
        .test_linux = builder.step(
            "test:linux",
            "Run the Linux backend tests, or build them into zig-out/test on another host",
        ),
        .test_model = builder.step(
            "test:model",
            "Compare the networks with their reference outputs",
        ),
        .test_tidy = builder.step("test:tidy", "Run the style and layout tidy checks"),
        .test_unit = builder.step("test:unit", "Run the unit tests and the tidy check"),
        .test_windows = builder.step(
            "test:windows",
            "Run the Windows backend tests, or build them into zig-out/test on another host",
        ),
    };

    assert(result.check != result.test_all);
    assert(result.test_device != result.test_all);
    assert(result.test_gpu != result.test_all);
    assert(result.bench_cpu != result.test_all);
    assert(result.bench_gpu != result.continuous_integration);

    return result;
}

const Precision = enum {
    half,
    single,

    fn model(precision: Precision) *const std.Target.Cpu.Model {
        const result = switch (precision) {
            .half => &std.Target.nvptx.cpu.sm_80,
            .single => &std.Target.nvptx.cpu.sm_61,
        };

        assert(result.name.len > 0);

        return result;
    }
};

fn kernels(builder: *std.Build, precision: Precision) std.Build.LazyPath {
    assert(std.mem.endsWith(u8, kernels_root, ".zig"));
    assert(@typeInfo(Precision).@"enum".field_names.len == 2);

    const target = builder.resolveTargetQuery(.{
        .cpu_arch = .nvptx64,
        .cpu_model = .{ .explicit = precision.model() },
        .os_tag = .cuda,
    });

    const options = builder.addOptions();

    options.addOption(bool, "half", precision == .half);

    const module = builder.createModule(.{
        .root_source_file = builder.path(kernels_root),
        .target = target,
        .optimize = .safe,
    });

    module.addOptions("kernel_options", options);

    const object = builder.addObject(.{
        .name = builder.fmt("kernels_{t}", .{precision}),
        .root_module = module,
    });

    return object.getEmittedAsm();
}

fn add_format(context: *const Context) void {
    assert(format_paths.len > 0);
    assert(context.steps.test_format != context.steps.test_all);

    const format = context.builder.addFmt(.{
        .paths = context.builder.pathList(&format_paths),
        .check = true,
    });

    context.steps.test_format.dependOn(&format.step);
    context.steps.test_all.dependOn(&format.step);
}

fn main_executable(
    context: *const Context,
    target: std.Build.ResolvedTarget,
) *std.Build.Step.Compile {
    assert(target.result.ptrBitWidth() == 64);
    assert(std.mem.endsWith(u8, main_root, ".zig"));

    const module = context.builder.createModule(.{
        .root_source_file = context.builder.path(main_root),
        .target = target,
        .optimize = context.optimize,
        .strip = context.strip,
        .omit_frame_pointer = context.strip,
        .unwind_tables = if (context.strip) .none else null,
        .link_libc = true,
        .imports = &.{.{ .name = "bounded", .module = context.bounded }},
    });

    add_imports(context, module, &.{
        .platform = platform_of(context, target),
        .snapshot_options = context.snapshot_options,
    });

    module.addImport("manifest", context.manifest);

    const result = context.builder.addExecutable(.{ .name = "rigby", .root_module = module });

    if (target.result.os.tag == .windows) {
        result.subsystem = .windows;

        module.addWin32ResourceFile(.{
            .file = context.builder.path("rigby.rc"),
            .flags = &.{},
            .include_paths = &.{},
        });
    }

    return result;
}

fn add_main(context: *const Context) *std.Build.Step.Compile {
    assert(context.steps.run != context.steps.check);
    assert(context.target.result.ptrBitWidth() == 64);

    const main = main_executable(context, context.target);
    const run = context.builder.addRunArtifact(main);

    context.builder.installArtifact(main);

    context.steps.check.dependOn(&main.step);
    context.steps.run.dependOn(&run.step);

    return main;
}

fn add_check_targets(context: *const Context) void {
    assert(supported_targets.len > 1);
    assert(context.steps.check != context.steps.test_all);

    for (supported_targets) |query| {
        const target = context.builder.resolveTargetQuery(query);

        if (target.result.os.tag == context.target.result.os.tag) continue;

        context.steps.check.dependOn(&main_executable(context, target).step);

        if (target.result.os.tag != .windows) continue;

        for (components) |component| {
            context.steps.check.dependOn(&component_library(context, &component, target).step);
        }
    }
}

fn component_library(
    context: *const Context,
    component: *const Component,
    target: std.Build.ResolvedTarget,
) *std.Build.Step.Compile {
    assert(component.version > 0);
    assert(target.result.os.tag == .windows);

    const module = context.builder.createModule(.{
        .root_source_file = context.builder.path(component.root),
        .target = target,
        .optimize = .safe,
        .strip = true,
        .imports = &.{.{ .name = "bounded", .module = context.bounded }},
    });

    return context.builder.addLibrary(.{
        .linkage = .dynamic,
        .name = context.builder.fmt("rigby-{s}-{d}", .{ component.name, component.version }),
        .root_module = module,
    });
}

fn add_components(context: *const Context) void {
    assert(components.len == 2);
    assert(context.target.result.os.tag == .windows);

    for (components) |component| {
        const library = component_library(context, &component, context.target);

        const install = context.builder.addInstallArtifact(library, .{
            .implib_dir = .disabled,
            .pdb_dir = .disabled,
        });

        context.builder.getInstallStep().dependOn(&install.step);
        context.steps.check.dependOn(&library.step);
    }
}

fn add_desktop_files(context: *const Context) void {
    assert(icon_sizes.len > 0);
    assert(icon_sizes[icon_sizes.len - 1] == 512);

    const builder = context.builder;

    builder.installFile("contrib/rigby.desktop", "share/applications/rigby.desktop");

    builder.installFile(
        "assets/rigby-icon.svg",
        "share/icons/hicolor/scalable/apps/rigby.svg",
    );

    for (icon_sizes) |size| {
        const source = builder.fmt("assets/rigby-icon-{d}.png", .{size});

        const target = builder.fmt(
            "share/icons/hicolor/{d}x{d}/apps/rigby.png",
            .{ size, size },
        );

        builder.installFile(source, target);
    }
}

fn add_licenses(context: *const Context) void {
    assert(licenses.len > 0);
    assert(context.target.result.ptrBitWidth() == 64);

    const builder = context.builder;

    builder.installFile("LICENSE", "share/licenses/rigby/LICENSE");

    builder.installFile(
        "assets/atkinson-hyperlegible-next-license.txt",
        "share/licenses/rigby/atkinson-hyperlegible-next-license.txt",
    );

    for (licenses) |name| {
        const source = builder.fmt("licenses/{s}-license.txt", .{name});
        const target = builder.fmt("share/licenses/rigby/{s}-license.txt", .{name});

        builder.installFile(source, target);
    }

    const license = builder.addInstallFileWithDir(
        platform_of(context, context.target).ghost.path("LICENSE"),
        .prefix,
        "share/licenses/rigby/ghost-license.txt",
    );

    builder.getInstallStep().dependOn(&license.step);
}

const SuiteRequest = struct {
    main: *std.Build.Step.Compile,
    suite: Suite,
};

fn add_suite(context: *const Context, request: SuiteRequest) void {
    assert(context.filters.len < 64);
    assert(std.mem.endsWith(u8, request.suite.root(), "_tests.zig"));

    const suite = request.suite;

    const module = context.builder.createModule(.{
        .root_source_file = context.builder.path(suite.root()),
        .target = context.builder.graph.host,
        .optimize = context.optimize,
        .strip = context.strip,
        .unwind_tables = if (context.strip) .none else null,
        .link_libc = suite == .gpu,
        .imports = &.{.{ .name = "bounded", .module = context.bounded }},
    });

    add_imports(context, module, &.{
        .platform = platform_of(context, context.builder.graph.host),
        .snapshot_options = context.snapshot_options,
    });

    if (suite == .gpu) {
        module.addImport("program_options", program_options(context.builder, request.main));
    }

    const filters = if (context.filters.len > 0) context.filters else suite.default_filters();

    const runner: ?std.Build.Step.Compile.TestRunner = if (suite.shards() > 1)
        .{ .path = context.builder.path(test_runner_path), .mode = .server }
    else
        null;

    const compiled = context.builder.addTest(.{
        .filters = filters,
        .name = @tagName(suite),
        .root_module = module,
        .test_runner = runner,
    });

    context.steps.check.dependOn(&compiled.step);

    add_suite_runs(context, suite, compiled);
}

fn add_suite_runs(
    context: *const Context,
    suite: Suite,
    compiled: *std.Build.Step.Compile,
) void {
    assert(suite.shards() > 0);
    assert(context.filters.len < 64);

    const shard_count: u32 = if (context.filters.len > 0) 1 else suite.shards();
    const skipped = suite == .device or suite == .gpu or
        (suite == .model and context.optimize == .debug);

    for (0..shard_count) |shard| {
        const run = context.builder.addRunArtifact(compiled);

        if (suite.shards() > 1) {
            run.addArg(context.builder.fmt("--shard={d}/{d}", .{ shard, shard_count }));
        }

        if (suite == .unit) {
            run.addFileInput(context.builder.path("justfile"));
            run.addFileInput(context.builder.path("licenses/glm-4-voice-license.txt"));
        }

        run.has_side_effects = suite == .device or suite == .gpu or suite == .model;
        run.setCwd(context.builder.path("."));

        switch (suite) {
            .device => context.steps.test_device.dependOn(&run.step),
            .fake => context.steps.test_fake.dependOn(&run.step),
            .gpu => context.steps.test_gpu.dependOn(&run.step),
            .model => context.steps.test_model.dependOn(&run.step),
            .unit => context.steps.test_unit.dependOn(&run.step),
        }

        if (!skipped) context.steps.test_all.dependOn(&run.step);
    }
}

fn add_tidy_tests(context: *const Context) void {
    assert(context.filters.len < 64);
    assert(context.steps.test_tidy != context.steps.test_unit);

    const builder = context.builder;

    const module = builder.createModule(.{
        .root_source_file = builder.path("src/tidy.zig"),
        .target = builder.graph.host,
        .optimize = .safe,
    });

    const compiled = builder.addTest(.{
        .name = "tidy",
        .root_module = module,
        .test_runner = .{ .path = builder.path(test_runner_path), .mode = .server },
    });

    const run = builder.addRunArtifact(compiled);

    for (context.filters) |filter| run.addArg(builder.fmt("--filter={s}", .{filter}));

    run.has_side_effects = true;
    run.setCwd(builder.path("."));

    context.steps.check.dependOn(&compiled.step);
    context.steps.test_tidy.dependOn(&run.step);
    context.steps.test_unit.dependOn(&run.step);
    context.steps.test_all.dependOn(&run.step);
}

fn program_options(builder: *std.Build, main: *std.Build.Step.Compile) *std.Build.Module {
    assert(builder.graph.host.result.ptrBitWidth() == 64);
    assert(std.mem.eql(u8, main.name, "rigby"));

    const options = builder.addOptions();

    options.addOptionPath("program", main.getEmittedBin());

    const module = options.createModule();

    assert(module.owner == builder);

    return module;
}

fn add_bench(context: *const Context) void {
    assert(context.steps.bench_gpu != context.steps.test_gpu);
    assert(std.mem.endsWith(u8, timing_root, "_tests.zig"));

    const builder = context.builder;

    const module = builder.createModule(.{
        .root_source_file = builder.path(timing_root),
        .target = builder.graph.host,
        .optimize = .safe,
        .strip = context.strip,
        .unwind_tables = if (context.strip) .none else null,
        .link_libc = true,
        .imports = &.{.{ .name = "bounded", .module = context.bounded }},
    });

    add_imports(context, module, &.{
        .platform = platform_of(context, context.builder.graph.host),
        .snapshot_options = context.snapshot_options,
    });

    const compiled = builder.addTest(.{
        .filters = &.{ "profile", "timings" },
        .name = "bench-gpu",
        .root_module = module,
    });

    const run = builder.addRunArtifact(compiled);

    run.has_side_effects = true;
    run.setCwd(builder.path("."));
    context.steps.bench_gpu.dependOn(&run.step);
}

fn add_bench_cpu(context: *const Context) void {
    assert(context.steps.bench_cpu != context.steps.continuous_integration);
    assert(std.mem.endsWith(u8, bench_root, ".zig"));

    const release: std.lang.Optimize = if (context.optimize == .debug) .safe else context.optimize;
    const checked = bench_cpu_executable(context, context.optimize);
    const timed = bench_cpu_executable(context, release);
    const run = context.builder.addRunArtifact(timed);

    run.has_side_effects = true;
    run.setCwd(context.builder.path("."));

    context.steps.bench_cpu.dependOn(&run.step);
    context.steps.check.dependOn(&checked.step);
}

fn bench_cpu_executable(
    context: *const Context,
    optimize: std.lang.Optimize,
) *std.Build.Step.Compile {
    assert(std.mem.startsWith(u8, bench_root, "src/"));
    assert(context.filters.len < 64);

    const module = context.builder.createModule(.{
        .root_source_file = context.builder.path(bench_root),
        .target = context.builder.graph.host,
        .optimize = optimize,
        .strip = context.strip,
        .unwind_tables = if (context.strip) .none else null,
        .imports = &.{.{ .name = "bounded", .module = context.bounded }},
    });

    add_imports(context, module, &.{
        .platform = platform_of(context, context.builder.graph.host),
        .snapshot_options = context.snapshot_options,
    });

    return context.builder.addExecutable(.{ .name = "bench", .root_module = module });
}

fn add_platform_tests(context: *const Context) void {
    assert(context.filters.len < 64);
    assert(context.steps.test_linux != context.steps.test_windows);

    const host = context.builder.graph.host;

    for (platform_suites) |suite| {
        if (suite.os == host.result.os.tag) {
            add_platform_suite(context, &suite, host);

            continue;
        }

        for (supported_targets) |query| {
            if (query.os_tag != suite.os) continue;

            add_platform_suite(context, &suite, context.builder.resolveTargetQuery(query));
        }
    }
}

fn add_platform_suite(
    context: *const Context,
    suite: *const PlatformSuite,
    target: std.Build.ResolvedTarget,
) void {
    assert(suite.os == target.result.os.tag);
    assert(std.mem.endsWith(u8, suite.root, "_tests.zig"));

    const builder = context.builder;

    const module = builder.createModule(.{
        .root_source_file = builder.path(suite.root),
        .target = target,
        .optimize = context.optimize,
        .link_libc = suite.link_libc,
        .imports = &.{.{ .name = "bounded", .module = context.bounded }},
    });

    add_imports(context, module, &.{
        .platform = platform_of(context, target),
        .snapshot_options = context.snapshot_options,
    });

    const compiled = builder.addTest(.{
        .filters = context.filters,
        .name = suite.name,
        .root_module = module,
    });

    const step = switch (suite.os) {
        .linux => context.steps.test_linux,
        .windows => context.steps.test_windows,
        else => unreachable,
    };

    context.steps.check.dependOn(&compiled.step);

    if (suite.os != builder.graph.host.result.os.tag) {
        const install = builder.addInstallArtifact(compiled, .{
            .dest_dir = .{ .override = .{ .custom = "test" } },
        });

        step.dependOn(&install.step);

        return;
    }

    const run = builder.addRunArtifact(compiled);

    run.setCwd(builder.path("."));
    step.dependOn(&run.step);
    context.steps.test_all.dependOn(&run.step);
}

fn add_fuzz(context: *const Context) void {
    assert(context.steps.fuzz != context.steps.fuzz_smoke);
    assert(context.steps.fuzz_build != context.steps.check);

    const builder = context.builder;

    const module = builder.createModule(.{
        .root_source_file = builder.path(fuzz_root),
        .target = builder.graph.host,
        .optimize = context.optimize,
        .strip = context.strip,
        .unwind_tables = if (context.strip) .none else null,
        .imports = &.{.{ .name = "bounded", .module = context.bounded }},
    });

    add_imports(context, module, &.{
        .platform = platform_of(context, context.builder.graph.host),
        .snapshot_options = context.snapshot_options,
    });

    const executable = builder.addExecutable(.{ .name = "fuzz", .root_module = module });
    const run = builder.addRunArtifact(executable);
    const smoke = builder.addRunArtifact(executable);

    run.setCwd(builder.path("."));
    run.addPassthruArgs();
    smoke.setCwd(builder.path("."));
    smoke.addArg("smoke");

    context.steps.fuzz.dependOn(&run.step);
    context.steps.fuzz_build.dependOn(&executable.step);
    context.steps.fuzz_smoke.dependOn(&smoke.step);
    context.steps.check.dependOn(&executable.step);
}

fn add_evaluation(context: *const Context) void {
    assert(std.mem.endsWith(u8, evaluation_root, ".zig"));
    assert(context.steps.evaluation != context.steps.check);

    const builder = context.builder;

    const module = builder.createModule(.{
        .root_source_file = builder.path(evaluation_root),
        .target = context.target,
        .optimize = context.optimize,
        .strip = context.strip,
        .unwind_tables = if (context.strip) .none else null,
        .link_libc = true,
        .imports = &.{.{ .name = "bounded", .module = context.bounded }},
    });

    add_imports(context, module, &.{
        .platform = platform_of(context, context.target),
        .snapshot_options = context.snapshot_options,
    });

    const executable = builder.addExecutable(.{ .name = "evaluation", .root_module = module });
    const install = builder.addInstallArtifact(executable, .{ .dest_dir = .default });

    context.steps.evaluation.dependOn(&install.step);
    context.steps.check.dependOn(&executable.step);
}

const ExtraImports = struct {
    platform: Platform,
    snapshot_options: *std.Build.Module,
};

fn add_snapshots(context: *const Context) void {
    assert(context.snapshot_directory.len > 0);
    assert(context.steps.snapshot != context.steps.test_unit);

    const builder = context.builder;
    const snapshot_on = builder.addOptions();

    snapshot_on.addOption(bool, "save", true);
    snapshot_on.addOption([]const u8, "directory", context.snapshot_directory);

    const module = builder.createModule(.{
        .root_source_file = builder.path("src/screen.zig"),
        .target = builder.graph.host,
        .optimize = context.optimize,
        .strip = context.strip,
        .unwind_tables = if (context.strip) .none else null,
        .imports = &.{.{ .name = "bounded", .module = context.bounded }},
    });

    add_imports(context, module, &.{
        .platform = platform_of(context, builder.graph.host),
        .snapshot_options = snapshot_on.createModule(),
    });

    const compiled = builder.addTest(.{
        .filters = &.{"snapshot:"},
        .name = "snapshot",
        .root_module = module,
    });

    const run = builder.addRunArtifact(compiled);

    run.has_side_effects = true;
    run.setCwd(builder.path("."));
    context.steps.snapshot.dependOn(&run.step);
}

fn add_imports(
    context: *const Context,
    module: *std.Build.Module,
    extras: *const ExtraImports,
) void {
    assert(extras.platform.ghost != extras.platform.umbra);
    assert(fonts.len == 3);
    assert(emoji.len == 32);
    assert(branding.len == 3);
    assert(pictures.len == 1);
    assert(std.mem.endsWith(u8, kernels_root, ".zig"));

    const half = context.kernels_half;
    const single = context.kernels_single;

    module.addAnonymousImport("kernels_half.ptx", .{ .root_source_file = half });
    module.addAnonymousImport("kernels_single.ptx", .{ .root_source_file = single });
    module.addImport("ghost", extras.platform.ghost.module("ghost"));
    module.addImport("mantra", extras.platform.mantra.module("mantra"));
    module.addImport("melos", context.melos);
    module.addImport("reincarnation", context.reincarnation);
    module.addImport("snapshot_options", extras.snapshot_options);
    module.addImport("toml", context.toml);
    module.addImport("umbra", extras.platform.umbra.module("umbra"));

    for (branding ++ emoji ++ fonts ++ pictures) |asset| {
        const source = context.builder.path(asset.path);

        module.addAnonymousImport(asset.name, .{ .root_source_file = source });
    }
}
