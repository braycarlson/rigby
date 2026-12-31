const std = @import("std");

const engine = @import("../engine.zig");

const Allocator = std.mem.Allocator;
const GestureRecognizer = engine.GestureRecognizer;
const assert = std.debug.assert;

const Networks = @This();

host: engine.Host,
landmarks: engine.HandLandmarks,
network: engine.Network,
palm: engine.PalmDetector,
recognizer: GestureRecognizer,

pub const Error = engine.Network.Error || engine.Host.Error;

pub const Models = struct {
    classifier: []const u8,
    embedder: []const u8,
    landmarks: []const u8,
    palm: []const u8,

    pub fn of(bundle: []const u8) engine.zip.Error!Models {
        assert(bundle.len <= std.math.maxInt(u32));

        const outer: engine.zip.Archive = try .init(bundle);
        const landmarker: engine.zip.Archive = try .init(try outer.member(landmarker_name));
        const recognizer: engine.zip.Archive = try .init(try outer.member(recognizer_name));

        const result: Models = .{
            .classifier = try recognizer.member(GestureRecognizer.classifier_name),
            .embedder = try recognizer.member(GestureRecognizer.embedder_name),
            .landmarks = try landmarker.member(engine.HandLandmarks.model_name),
            .palm = try landmarker.member(engine.PalmDetector.model_name),
        };

        assert(@intFromPtr(result.palm.ptr) >= @intFromPtr(bundle.ptr));
        assert(@intFromPtr(result.classifier.ptr) >= @intFromPtr(bundle.ptr));

        return result;
    }
};

pub const Options = struct {
    io: std.Io,
    models: Models,
    parts: u32,
};

pub const Landmarks = engine.HandLandmarks.Outputs;

pub const landmarker_name = "hand_landmarker.task";
pub const recognizer_name = "hand_gesture_recognizer.task";
pub const scratch_size: u32 = 1152 * 192;

pub fn init(networks: *Networks, allocator: Allocator, options: *const Options) Error!void {
    assert(options.parts >= 1);

    const models = &options.models;

    try engine.Network.digest_verify(models.palm, engine.PalmDetector.model_digest);
    try engine.Network.digest_verify(models.landmarks, engine.HandLandmarks.model_digest);
    try engine.Network.digest_verify(models.embedder, GestureRecognizer.embedder_digest);
    try engine.Network.digest_verify(models.classifier, GestureRecognizer.classifier_digest);

    const model = try allocator.create(engine.tflite.Model);
    defer allocator.destroy(model);

    const scratch = try allocator.alloc(f32, scratch_size);
    defer allocator.free(scratch);

    const weights_count = engine.PalmDetector.weights_count + engine.HandLandmarks.weights_count +
        GestureRecognizer.weights_count;

    try networks.network.init(allocator, weights_count);
    errdefer networks.network.deinit(allocator);

    try model.parse(models.palm);

    var binder = engine.Network.Binder.init(model, scratch);

    try networks.palm.build(&networks.network, &binder);
    try model.parse(models.landmarks);

    binder = engine.Network.Binder.init(model, scratch);

    try networks.landmarks.build(&networks.network, &binder);
    try model.parse(models.embedder);
    try networks.recognizer.embedder_build(&networks.network, model);
    try model.parse(models.classifier);
    try networks.recognizer.classifier_build(&networks.network, model);

    assert(networks.network.weights_used == weights_count);

    const host_options: engine.Host.Options = .{ .io = options.io, .parts = options.parts };

    try networks.host.init(allocator, networks.network.executable(), host_options);
}

pub fn deinit(networks: *Networks, allocator: Allocator) void {
    assert(networks.network.operations.count > 0);
    assert(networks.network.weights_used > 0);

    networks.host.deinit(allocator);
    networks.network.deinit(allocator);
}

pub fn palm_input(networks: *const Networks) []f32 {
    assert(networks.palm.regions.input.channels == 3);
    assert(networks.palm.range.count > 0);

    return networks.host.data(networks.palm.regions.input);
}

pub fn landmarks_input(networks: *const Networks) []f32 {
    assert(networks.landmarks.regions.input.channels == 3);
    assert(networks.landmarks.range.count > 0);

    return networks.host.data(networks.landmarks.regions.input);
}

pub fn detect(networks: *const Networks) Error!engine.PalmDetector.Outputs {
    assert(networks.palm.range.count > 0);
    assert(networks.host.activations.len == networks.network.activation_size);

    try networks.host.run(networks.network.slice(networks.palm.range));

    return networks.palm.outputs(networks.host.activations);
}

pub fn landmarks_run(networks: *const Networks) Error!Landmarks {
    assert(networks.landmarks.range.count > 0);
    assert(networks.host.activations.len == networks.network.activation_size);

    try networks.host.run(networks.network.slice(networks.landmarks.range));

    return networks.landmarks.outputs(&.{
        .activations = networks.host.activations,
        .weights = networks.network.weights,
    });
}

pub fn embed(
    networks: *const Networks,
    hand: *const GestureRecognizer.Hand,
) GestureRecognizer.Embedding {
    assert(networks.network.weights_used == networks.network.weights.len);
    assert(std.math.isFinite(hand[0]));

    return networks.recognizer.embed(networks.network.weights, hand);
}

pub fn classify(
    networks: *const Networks,
    embedding: *const GestureRecognizer.Embedding,
) GestureRecognizer.Probabilities {
    assert(networks.network.weights_used == networks.network.weights.len);
    assert(std.math.isFinite(embedding[0]));

    return networks.recognizer.classify(networks.network.weights, embedding);
}

const testing = std.testing;

test Networks {
    const allocator = testing.allocator;
    const archive = @embedFile("../engine/fixtures/stored.zip");

    try testing.expectError(error.ArchiveInvalid, Models.of(""));
    try testing.expectError(error.MemberMissing, Models.of(archive));

    const networks = try allocator.create(Networks);
    defer allocator.destroy(networks);

    const empty: Models = .{ .classifier = "", .embedder = "", .landmarks = "", .palm = "" };
    const options: Options = .{ .io = testing.io, .models = empty, .parts = 1 };
    const result = networks.init(allocator, &options);

    try testing.expectError(error.ModelUnknown, result);
}
