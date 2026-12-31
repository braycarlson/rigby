const std = @import("std");

const engine = @import("../engine.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;

const Networks = @This();

blendshapes: engine.Blendshapes,
detector: engine.Detector,
host: engine.Host,
mesh: engine.Mesh,
network: engine.Network,

pub const Error = engine.Network.Error || engine.Host.Error;

pub const Models = struct {
    blendshapes: []const u8,
    detector: []const u8,
    mesh: []const u8,
};

pub const Options = struct {
    io: std.Io,
    models: Models,
    parts: u32,
};

pub const Landmarks = struct {
    coordinates: []const f32,
    presence: f32,
    tongue: f32,
};

pub const scratch_size: u32 = engine.Mesh.landmark_count * 3 * 512;

pub fn init(networks: *Networks, allocator: Allocator, options: *const Options) Error!void {
    assert(options.parts >= 1);

    try engine.Network.digest_verify(options.models.detector, engine.Detector.model_digest);
    try engine.Network.digest_verify(options.models.mesh, engine.Mesh.model_digest);

    const blendshapes = options.models.blendshapes;

    try engine.Network.digest_verify(blendshapes, engine.Blendshapes.model_digest);

    const model = try allocator.create(engine.tflite.Model);
    defer allocator.destroy(model);

    const scratch = try allocator.alloc(f32, scratch_size);
    defer allocator.free(scratch);

    const weights_count = engine.Detector.weights_count + engine.Mesh.weights_count +
        engine.Blendshapes.weights_count;

    try networks.network.init(allocator, weights_count);
    errdefer networks.network.deinit(allocator);

    try model.parse(options.models.detector);

    var binder = engine.Network.Binder.init(model, scratch);

    try networks.detector.build(&networks.network, &binder);
    try model.parse(options.models.mesh);

    binder = engine.Network.Binder.init(model, scratch);

    try networks.mesh.build(&networks.network, &binder);
    try model.parse(blendshapes);

    binder = engine.Network.Binder.init(model, scratch);

    try networks.blendshapes.build(&networks.network, &binder);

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

pub fn detector_input(networks: *const Networks) []f32 {
    assert(networks.detector.regions.input.channels == 3);
    assert(networks.detector.range.count > 0);

    return networks.host.data(networks.detector.regions.input);
}

pub fn mesh_input(networks: *const Networks) []f32 {
    assert(networks.mesh.regions.input.channels == 3);
    assert(networks.mesh.range.count > 0);

    return networks.host.data(networks.mesh.regions.input);
}

pub fn detect(networks: *const Networks) Error!engine.Detector.Outputs {
    assert(networks.detector.range.count > 0);
    assert(networks.host.activations.len == networks.network.activation_size);

    try networks.host.run(networks.network.slice(networks.detector.range));

    return networks.detector.outputs(networks.host.activations);
}

pub fn blendshape_scores(
    networks: *const Networks,
    points: *const [engine.Mesh.landmark_count]@Vector(2, f32),
) Error!engine.Blendshapes.Scores {
    assert(networks.blendshapes.range.count > 0);
    assert(networks.host.activations.len == networks.network.activation_size);

    networks.blendshapes.input_write(networks.host.activations, points);

    try networks.host.run(networks.network.slice(networks.blendshapes.range));

    return networks.blendshapes.scores_read(networks.host.activations);
}

pub fn landmarks(networks: *const Networks) Error!Landmarks {
    assert(networks.mesh.range.count > 0);
    assert(networks.host.activations.len == networks.network.activation_size);

    try networks.host.run(networks.network.slice(networks.mesh.range));

    const regions = networks.mesh.regions;
    const tongue = networks.host.data(regions.tongue)[0];

    return .{
        .coordinates = networks.host.data(regions.landmarks),
        .presence = networks.host.data(regions.presence)[0],
        .tongue = engine.cpu.activate(.sigmoid, tongue),
    };
}
