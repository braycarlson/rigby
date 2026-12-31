const std = @import("std");

const audio = @import("audio.zig");
const engine = @import("engine.zig");

const assert = std.debug.assert;

pub const Model = enum(u8) {
    background = 0,
    face = 1,
    noise_removal = 2,
    gestures = 3,
    echo_cancellation = 4,
    voice_isolation = 5,
    voice_conversion = 6,
    depth = 7,
    hair_and_clothes = 8,
    portrait = 9,

    pub const Archive = enum(u8) {
        file = 0,
        tar_gzip = 1,
        files = 2,
    };

    pub const Download = struct {
        archive: Archive,
        files: []const File,
        strip: u8,
        target: []const u8,

        pub fn bytes(entry: *const Download) u64 {
            assert(entry.files.len > 0);
            assert(entry.files.len <= limits.files_max);

            var total: u64 = 0;

            for (entry.files) |file| total += file.bytes;

            assert(total > 0);

            return total;
        }
    };

    pub const File = struct {
        bytes: u64,
        digest: *const [64]u8,
        name: []const u8,
        url: []const u8,
    };

    pub const Set = std.EnumSet(Model);
    pub const States = std.EnumArray(Model, State);

    pub const State = enum(u8) {
        absent = 0,
        installing = 1,
        installed = 2,
        system = 3,

        pub fn ready(state: State) bool {
            assert(@backingInt(state) <= @backingInt(State.system));
            assert(@backingInt(State.installed) + 1 == @backingInt(State.system));

            return @backingInt(state) >= @backingInt(State.installed);
        }
    };

    pub fn attribution(model: Model) ?[]const u8 {
        const result: ?[]const u8 = switch (model) {
            .background,
            .depth,
            .echo_cancellation,
            .face,
            .gestures,
            .hair_and_clothes,
            .noise_removal,
            .portrait,
            .voice_isolation,
            => null,
            .voice_conversion => "Built with glm-4",
        };

        assert(result == null or result.?.len > 0);
        assert(result == null or result.?.len <= limits.attribution_bytes_max);

        return result;
    }

    pub fn download(model: Model) *const Download {
        const result: *const Download = switch (model) {
            .background => &background_download,
            .depth => &depth_download,
            .echo_cancellation => &echo_cancellation_download,
            .face => &face_download,
            .gestures => &gestures_download,
            .hair_and_clothes => &hair_and_clothes_download,
            .noise_removal => &noise_removal_download,
            .portrait => &portrait_download,
            .voice_conversion => &voice_conversion_download,
            .voice_isolation => &voice_isolation_download,
        };

        assert(result.bytes() > 0);
        assert(result.bytes() <= limits.download_bytes_max);

        return result;
    }

    pub fn label(model: Model) []const u8 {
        const result = switch (model) {
            .background => "Background",
            .depth => "Depth",
            .echo_cancellation => "Echo cancellation",
            .face => "Face",
            .gestures => "Gestures",
            .hair_and_clothes => "Hair and clothes",
            .noise_removal => "Noise removal",
            .portrait => "Portrait",
            .voice_conversion => "Disguise",
            .voice_isolation => "Voice isolation",
        };

        assert(result.len > 0);
        assert(result.len <= limits.label_bytes_max);

        return result;
    }

    pub fn needs_gpu(model: Model) bool {
        const result = switch (model) {
            .background,
            .echo_cancellation,
            .face,
            .gestures,
            .noise_removal,
            .voice_isolation,
            => false,
            .depth, .hair_and_clothes, .portrait, .voice_conversion => true,
        };

        assert(!result or model.download().bytes() > 0);
        assert(model != .background or !result);

        return result;
    }
};

pub const limits = struct {
    pub const attribution_bytes_max: u32 = 24;
    pub const download_bytes_max: u64 = 6 << 30;
    pub const files_max: u32 = 8;
    pub const label_bytes_max: u32 = 24;
    pub const target_bytes_max: u32 = 64;
};

const background_download: Model.Download = .{
    .archive = .file,
    .files = &.{
        .{
            .bytes = 14_975_696,
            .digest = engine.Matting.model_digest,
            .name = "rvm_mobilenetv3_fp32.onnx",
            .url = "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/" ++
                "rvm_mobilenetv3_fp32.onnx",
        },
    },
    .strip = 0,
    .target = "rvm_mobilenetv3_fp32.onnx",
};

const depth_download: Model.Download = .{
    .archive = .file,
    .files = &.{
        .{
            .bytes = 99_060_839,
            .digest = engine.Depth.model_digest,
            .name = "depth_anything_v2_small.onnx",
            .url = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/" ++
                "4472b7362082ad9968fee890ca0f1e5aca36b93d/onnx/model.onnx",
        },
    },
    .strip = 0,
    .target = "depth_anything_v2_small.onnx",
};

const echo_cancellation_download: Model.Download = .{
    .archive = .file,
    .files = &.{
        .{
            .bytes = audio.EchoCanceller.model_bytes,
            .digest = audio.EchoCanceller.model_digest,
            .name = "localvqe-v1.4-aec-200K-f32.gguf",
            .url = "https://huggingface.co/LocalAI-io/LocalVQE/resolve/" ++
                "29ca38495cba9d6393a92a4dd890f28dd81f758d/localvqe-v1.4-aec-200K-f32.gguf",
        },
    },
    .strip = 0,
    .target = "localvqe-v1.4-aec-200K-f32.gguf",
};

const face_download: Model.Download = .{
    .archive = .file,
    .files = &.{
        .{
            .bytes = 3_758_596,
            .digest = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
            .name = "face_landmarker.task",
            .url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/" ++
                "face_landmarker/float16/1/face_landmarker.task",
        },
    },
    .strip = 0,
    .target = "face_landmarker.task",
};

const gestures_download: Model.Download = .{
    .archive = .file,
    .files = &.{
        .{
            .bytes = 8_373_440,
            .digest = "97952348cf6a6a4915c2ea1496b4b37ebabc50cbbf80571435643c455f2b0482",
            .name = "gesture_recognizer.task",
            .url = "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/" ++
                "gesture_recognizer/float16/1/gesture_recognizer.task",
        },
    },
    .strip = 0,
    .target = "gesture_recognizer.task",
};

const hair_and_clothes_download: Model.Download = .{
    .archive = .file,
    .files = &.{
        .{
            .bytes = 16_371_837,
            .digest = engine.Segmenter.model_digest,
            .name = "selfie_multiclass_256x256.tflite",
            .url = "https://storage.googleapis.com/mediapipe-models/image_segmenter/" ++
                "selfie_multiclass_256x256/float32/1/selfie_multiclass_256x256.tflite",
        },
    },
    .strip = 0,
    .target = "selfie_multiclass_256x256.tflite",
};

const liveportrait_url = "https://huggingface.co/KlingTeam/LivePortrait/resolve/" ++
    "82a4fa6735ca58432b6ce39301b4b9ee066dea47/liveportrait/";

const noise_removal_download: Model.Download = .{
    .archive = .tar_gzip,
    .files = &.{
        .{
            .bytes = 7_983_136,
            .digest = "c94d91f70911001c946e0fabb4aa9adc37045f45a03b56008cb0c8244cb63616",
            .name = "DeepFilterNet3_onnx.tar.gz",
            .url = "https://github.com/Rikorose/DeepFilterNet/raw/v0.5.6/models/" ++
                "DeepFilterNet3_onnx.tar.gz",
        },
    },
    .strip = 2,
    .target = "deepfilternet3",
};

const portrait_download: Model.Download = .{
    .archive = .files,
    .files = &.{
        .{
            .bytes = 3_387_959,
            .digest = engine.Portrait.digests.appearance,
            .name = "appearance_feature_extractor.pth",
            .url = liveportrait_url ++ "base_models/appearance_feature_extractor.pth",
        },
        .{
            .bytes = 221_813_590,
            .digest = engine.Portrait.digests.generator,
            .name = "spade_generator.pth",
            .url = liveportrait_url ++ "base_models/spade_generator.pth",
        },
        .{
            .bytes = 112_545_506,
            .digest = engine.Portrait.digests.motion,
            .name = "motion_extractor.pth",
            .url = liveportrait_url ++ "base_models/motion_extractor.pth",
        },
        .{
            .bytes = 2_393_098,
            .digest = engine.Portrait.digests.stitching,
            .name = "stitching_retargeting_module.pth",
            .url = liveportrait_url ++ "retargeting_models/stitching_retargeting_module.pth",
        },
        .{
            .bytes = 182_180_086,
            .digest = engine.Portrait.digests.warping,
            .name = "warping_module.pth",
            .url = liveportrait_url ++ "base_models/warping_module.pth",
        },
    },
    .strip = 0,
    .target = "liveportrait",
};

const voice_conversion_download: Model.Download = .{
    .archive = .file,
    .files = &.{
        .{
            .bytes = 5_007_756_915,
            .digest = "1ba0ca3187d2a6753a1529db18c5490e5cb20c8874dc067b92935ff39cfed687",
            .name = "xvc.pt",
            .url = "https://huggingface.co/chenxie95/X-VC/resolve/" ++
                "9e54747d8c4d1ef544b903e2300a4ba040dcc126/xvc.pt",
        },
    },
    .strip = 0,
    .target = "xvc.pt",
};

const voice_isolation_download: Model.Download = .{
    .archive = .files,
    .files = &.{
        .{
            .bytes = audio.Isolator.files[0].bytes,
            .digest = audio.Isolator.files[0].digest,
            .name = audio.Isolator.files[0].name,
            .url = voxlock_url ++ audio.Isolator.files[0].name,
        },
        .{
            .bytes = audio.Isolator.files[1].bytes,
            .digest = audio.Isolator.files[1].digest,
            .name = audio.Isolator.files[1].name,
            .url = voxlock_url ++ audio.Isolator.files[1].name,
        },
    },
    .strip = 0,
    .target = "voxlock",
};

const voxlock_url = "https://huggingface.co/arbazsiddiqui/voxlock/resolve/" ++
    "2413b292bc2c337bfc19a9802aaf3e011e68e9c4/onnx/v2/";

comptime {
    @setEvalBranchQuota(10_000);

    assert(std.enums.values(Model).len <= 16);
    assert(limits.target_bytes_max < 256);

    for (std.enums.values(Model)) |model| {
        const entry = model.download();

        assert(entry.target.len > 0);
        assert(entry.target.len <= limits.target_bytes_max);
        assert(std.mem.findScalar(u8, entry.target, '/') == null);
        assert(entry.files.len > 0);
        assert(entry.files.len <= limits.files_max);
        assert(entry.archive == .files or entry.files.len == 1);
        assert(entry.archive != .file or std.mem.eql(u8, entry.files[0].name, entry.target));

        for (entry.files) |file| {
            assert(file.bytes > 0);
            assert(file.name.len > 0);
            assert(file.name.len <= limits.target_bytes_max);
            assert(std.mem.findScalar(u8, file.name, '/') == null);
            assert(std.mem.startsWith(u8, file.url, "https://"));

            for (file.digest) |digit| assert(std.ascii.isHex(digit));
            for (file.digest) |digit| assert(!std.ascii.isUpper(digit));
        }

        if (entry.archive != .tar_gzip) assert(entry.strip == 0);
    }
}

const testing = std.testing;

test "the portrait files are the files the portrait network reads" {
    const entry = Model.portrait.download();

    try testing.expectEqual(engine.Portrait.file_names.len, entry.files.len);

    for (entry.files, engine.Portrait.file_names) |file, name| {
        try testing.expectEqualStrings(name, file.name);
    }

    try testing.expect(Model.portrait.needs_gpu());
    try testing.expectEqual(@as(u64, 522_320_239), entry.bytes());
}

test Model {
    const face = Model.face.download();

    try testing.expectEqualStrings("Face", Model.face.label());
    try testing.expectEqualStrings("face_landmarker.task", face.target);
    try testing.expect(Model.State.installed.ready());
    try testing.expect(Model.State.system.ready());
    try testing.expect(!Model.State.installing.ready());
    try testing.expect(!Model.State.absent.ready());
    try testing.expect(Model.depth.needs_gpu());
    try testing.expect(Model.hair_and_clothes.needs_gpu());
    try testing.expectEqualStrings("Hair and clothes", Model.hair_and_clothes.label());
    try testing.expect(!Model.face.needs_gpu());
    try testing.expectEqualStrings("Voice isolation", Model.voice_isolation.label());
    try testing.expectEqual(@as(u64, 98_812_749), Model.voice_isolation.download().bytes());
    try testing.expectEqualStrings("Disguise", Model.voice_conversion.label());
    try testing.expectEqualStrings("xvc.pt", Model.voice_conversion.download().target);
    try testing.expect(Model.voice_conversion.needs_gpu());
}

test "Disguise shows the line its tokenizer's licence asks for, and no other model shows one" {
    const licence = try std.Io.Dir.cwd().readFileAlloc(
        testing.io,
        "licenses/glm-4-voice-license.txt",
        testing.allocator,
        .limited(64 * 1024),
    );

    defer testing.allocator.free(licence);

    const attribution = Model.voice_conversion.attribution() orelse {
        return error.TestUnexpectedResult;
    };

    var buffer: [limits.attribution_bytes_max + 2]u8 = undefined;
    const quoted = try std.mem.print(&buffer, "\"{s}\"", .{attribution});

    try testing.expect(std.mem.find(u8, licence, quoted) != null);

    for (std.enums.values(Model)) |model| {
        if (model == .voice_conversion) continue;

        try testing.expectEqual(@as(?[]const u8, null), model.attribution());
    }
}

test "every download in the catalog is the one the justfile fetches" {
    const justfile = try std.Io.Dir.cwd().readFileAlloc(
        testing.io,
        "justfile",
        testing.allocator,
        .limited(64 * 1024),
    );

    defer testing.allocator.free(justfile);

    for (std.enums.values(Model)) |model| {
        for (model.download().files) |file| {
            try testing.expect(std.mem.find(u8, justfile, file.url) != null);
            try testing.expect(std.mem.find(u8, justfile, file.digest) != null);
        }
    }
}
