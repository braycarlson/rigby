const std = @import("std");

const Checkpoint = @import("checkpoint.zig");
const motion = @import("motion.zig");
const program = @import("program.zig");
pub const Appearance = @import("portrait/appearance.zig");
const Binder = @import("portrait/binder.zig");
pub const Carver = @import("portrait/carver.zig");
const Extractor = @import("portrait/extractor.zig");
const Generator = @import("portrait/generator.zig");
const Warping = @import("portrait/warping.zig");

const Allocator = std.mem.Allocator;
const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Portrait = @This();

appearance: Appearance,
extractor: Extractor,
extent: u32,
generator: Generator,
regions: Regions,
stitching: [stitching_layers]Parameters,
warping: Warping,

pub const Error = Checkpoint.Error || Binder.Error || error{ModelMismatch};

pub const Models = struct {
    appearance: []const u8,
    generator: []const u8,
    motion: []const u8,
    stitching: []const u8,
    warping: []const u8,

    fn part_bytes(models: *const Models, part: Part) []const u8 {
        assert(models.appearance.len > 0);
        assert(models.warping.len > 0);

        return switch (part) {
            .appearance => models.appearance,
            .generator => models.generator,
            .motion => models.motion,
            .stitching => models.stitching,
            .warping => models.warping,
        };
    }

    pub fn of(files: *const [file_names.len][]const u8) Models {
        assert(files.len == file_names.len);
        assert(files[0].len > 0);

        return .{
            .appearance = files[0],
            .generator = files[1],
            .motion = files[2],
            .stitching = files[3],
            .warping = files[4],
        };
    }
};

pub const file_names = [_][]const u8{
    "appearance_feature_extractor.pth",
    "spade_generator.pth",
    "motion_extractor.pth",
    "stitching_retargeting_module.pth",
    "warping_module.pth",
};

pub const file_bytes_max: u32 = 256 << 20;

pub const Binding = struct {
    offset: u32,
    weights: []f32,
};

pub const Regions = struct {
    crop: Region,
    delta: Region,
    hidden: [stitching_layers - 1]Region,
    image: Region,
    kinematics: Region,
    state: Region,
    stitch: Region,
};

pub const digests = struct {
    pub const appearance = "5279bb8654293dbdf327030b397f107237dd9212fb11dd75b83dfb635211ceb5";
    pub const generator = "4780afc7909a9f84e24c01d73b31a555ef651521a1fe3b2429bd04534d992aee";
    pub const motion = "251e6a94ad667a1d0c69526d292677165110ef7f0cf0f6d199f0e414e8aa0ca5";
    pub const stitching = "3652d5a3f95099141a56986aaddec92fadf0a73c87a20fac9a2c07c32b28b611";
    pub const warping = "2f61a6f265fe344f14132364859a78bdbbc2068577170693da57fb96d636e282";
};

const Part = enum {
    appearance,
    motion,
    warping,
    generator,
    stitching,
};

pub const Placement = struct {
    extent: u32,
    offset: u32,
};

pub const extent_default: u32 = 256;
const stitching_layers: u32 = 4;
const stitching_widths = [stitching_layers + 1]u32{ 126, 128, 128, 64, motion.stitch_count };
const stitching_padded: u32 = 68;

comptime {
    assert(stitching_widths[0] == motion.kinematics_count);
    assert(stitching_padded >= motion.stitch_count);
    assert(stitching_padded % 4 == 0);
}

pub fn weights_total() u32 {
    var binder = Binder.counting();
    var portrait: Portrait = undefined;

    for (std.enums.values(Part)) |part| {
        portrait.network_bind(&binder, part) catch |err| switch (err) {
            error.ModelMismatch => unreachable,
        };
    }

    assert(binder.offset > 0);

    return binder.offset;
}

pub fn init(
    portrait: *Portrait,
    allocator: Allocator,
    models: *const Models,
    binding: *const Binding,
) Error!void {
    assert(binding.weights.len >= binding.offset);
    assert(models.appearance.len > 0);

    var binder: Binder = .{
        .checkpoint = null,
        .offset = binding.offset,
        .weights = binding.weights,
    };

    const checkpoint = try allocator.create(Checkpoint);
    defer allocator.destroy(checkpoint);

    try checkpoint.init(allocator);
    defer checkpoint.deinit(allocator);

    for (std.enums.values(Part)) |part| {
        try checkpoint.parse(models.part_bytes(part));

        binder.checkpoint = checkpoint;
        try portrait.network_bind(&binder, part);
    }

    binder.checkpoint = null;
    portrait.extent = 0;
}

fn network_bind(portrait: *Portrait, binder: *Binder, part: Part) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(stitching_widths.len == stitching_layers + 1);

    switch (part) {
        .appearance => try portrait.appearance.bind(binder),
        .generator => try portrait.generator.bind(binder),
        .motion => try portrait.extractor.bind(binder),
        .stitching => try portrait.stitching_bind(binder),
        .warping => try portrait.warping.bind(binder),
    }
}

fn stitching_bind(portrait: *Portrait, binder: *Binder) Binder.Error!void {
    assert(binder.offset < std.math.maxInt(u32));
    assert(stitching_widths.len == stitching_layers + 1);

    var buffer: [64]u8 = undefined;

    for (&portrait.stitching, 0..) |*layer, index| {
        const last = index + 1 == stitching_layers;
        const outputs = stitching_widths[index + 1];
        const name = Binder.print(&buffer, "retarget_shoulder.module.mlp.{d}", .{2 * index});

        layer.* = try binder.planar(name, &.{
            .activation = if (last) .identity else .relu,
            .bias = true,
            .inputs = stitching_widths[index],
            .kernel = 1,
            .linear = true,
            .outputs = outputs,
            .outputs_padded = if (last) stitching_padded else outputs,
        });
    }
}

pub fn layout_take(portrait: *Portrait, placement: Placement) u32 {
    assert(placement.extent % 128 == 0);
    assert(placement.offset < @divFloor(std.math.maxInt(u32), 2));

    const extent = placement.extent;
    var carver: Carver = .{ .offset = placement.offset };
    const regions = &portrait.regions;

    portrait.extent = extent;
    regions.image = carver.take(.{ .channels = 3, .side = extent });
    regions.state = carver.take(.{ .channels = motion.state.count, .side = 1 });
    regions.kinematics = carver.take(.{ .channels = motion.kinematics_count, .side = 1 });
    regions.stitch = carver.take(.{ .channels = motion.kinematics_count, .side = 1 });

    for (&regions.hidden, 0..) |*hidden, index| {
        hidden.* = carver.take(.{ .channels = stitching_widths[index + 1], .side = 1 });
    }

    regions.delta = carver.take(.{ .channels = stitching_padded, .side = 1 });
    regions.crop = carver.take(.{ .channels = 6, .side = 1 });

    const feature_side = @divExact(extent, 4);

    portrait.appearance.layout_take(&carver, regions.image);
    portrait.extractor.layout_take(&carver, regions.image);
    portrait.warping.layout_take(&carver, feature_side);
    portrait.generator.layout_take(&carver, portrait.warping.output());

    return carver.offset;
}

pub fn emit_source(portrait: *const Portrait, operations: *program.Program) void {
    assert(portrait.extent > 0);
    assert(operations.count < program.operations_max);

    const regions = &portrait.regions;

    portrait.appearance.emit(operations);
    portrait.extractor.emit(operations);

    operations.append(.{ .keypoints = .{
        .base = undefined,
        .input = portrait.extractor.layout.heads,
        .kinematics = regions.kinematics,
        .mode = @backingInt(program.KeypointsMode.source),
        .state = regions.state,
        .stitch = regions.stitch,
    } });
}

pub fn emit_frame(portrait: *const Portrait, operations: *program.Program) void {
    assert(portrait.extent > 0);
    assert(operations.count < program.operations_max);

    const regions = &portrait.regions;

    portrait.extractor.emit(operations);

    operations.append(.{ .keypoints = .{
        .base = undefined,
        .input = portrait.extractor.layout.heads,
        .kinematics = regions.kinematics,
        .mode = @backingInt(program.KeypointsMode.drive),
        .state = regions.state,
        .stitch = regions.stitch,
    } });

    var input = regions.stitch;

    for (portrait.stitching, 0..) |layer, index| {
        const last = index + 1 == stitching_layers;
        const target = if (last) regions.delta else regions.hidden[index];

        operations.append(Extractor.pointwise_of(.{
            .input = input,

            .output = target,

            .parameters = layer,
        }));

        input = target;
    }

    operations.append(.{ .keypoints = .{
        .base = undefined,
        .input = regions.delta,
        .kinematics = regions.kinematics,
        .mode = @backingInt(program.KeypointsMode.stitch),
        .state = regions.state,
        .stitch = regions.stitch,
    } });

    portrait.warping.emit(operations, .{
        .features = portrait.appearance.features(),
        .kinematics = regions.kinematics,
    });

    portrait.generator.emit(operations);
}

pub fn output(portrait: *const Portrait) Region {
    assert(portrait.extent > 0);
    assert(portrait.generator.image().height == 2 * portrait.extent);

    return portrait.generator.image();
}

pub fn heads(portrait: *const Portrait) Region {
    assert(portrait.extent > 0);
    assert(portrait.extractor.layout.heads.channels == motion.heads.count);

    return portrait.extractor.layout.heads;
}
