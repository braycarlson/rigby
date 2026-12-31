const std = @import("std");

const engine = @import("../engine.zig");
const Face = @import("../face.zig");

const Allocator = std.mem.Allocator;
const assert = std.debug.assert;
const log = std.log.scoped(.effects);

const FaceSession = @This();

allocator: Allocator,
face: *Face,
frame: []u8,
running: bool,

pub const Error = Face.Error || engine.zip.Error || std.Io.Dir.ReadFileAllocError;

pub const Options = struct {
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    stream: Face.Stream,
};

const bundle_bytes_max: u32 = engine.onnx.model_bytes_max;

pub fn setup(session: *FaceSession, options: *const Options) Error!void {
    assert(options.path.len > 0);
    assert(options.stream.extent.width % 2 == 0);

    const allocator = options.allocator;
    const directory = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(bundle_bytes_max);
    const bundle = try directory.readFileAlloc(options.io, options.path, allocator, limit);
    defer allocator.free(bundle);

    const archive: engine.zip.Archive = try .init(bundle);
    const detector = try archive.member(engine.Detector.model_name);
    const mesh = try archive.member(engine.Mesh.model_name);
    const blendshapes = try archive.member(engine.Blendshapes.model_name);

    session.allocator = allocator;
    session.face = try allocator.create(Face);
    errdefer allocator.destroy(session.face);

    try session.face.init(allocator, .{
        .extent_max = options.stream.extent,
        .io = options.io,
        .models = .{ .blendshapes = blendshapes, .detector = detector, .mesh = mesh },
    });

    errdefer session.face.deinit(allocator);

    session.frame = try allocator.alloc(u8, options.stream.extent.bytes());
    session.running = false;
    session.face.start(options.stream);

    log.info("the face effects run on the CPU", .{});
}

pub fn deinit(session: *FaceSession) void {
    assert(session.frame.len > 0);
    assert(session.frame.len == session.face.extent_max.bytes());

    const allocator = session.allocator;

    allocator.free(session.frame);
    session.face.deinit(allocator);
    allocator.destroy(session.face);
}
