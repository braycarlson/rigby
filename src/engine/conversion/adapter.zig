const std = @import("std");

const Backbone = @import("backbone.zig");
const Binder = @import("binder.zig");
const Carver = @import("carver.zig");
const cpu = @import("../cpu.zig");
const links = @import("links.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

pub const Shape = struct {
    blocks: u32,
    frames: u32,
    inputs: u32,
    outputs: u32,
    ratio: u32,
    root: []const u8,
    stage_blocks: u32,
    stages: u32,
    width: u32,
};

pub fn AdapterType(comptime shape: Shape) type {
    comptime assert(shape.ratio >= 1);
    comptime assert(shape.ratio % 2 == 0 or shape.ratio == 1);
    comptime assert(shape.width % 4 == 0);
    comptime assert(shape.frames % std.math.pow(u32, shape.ratio, shape.stages) == 0);

    return struct {
        backbone: Backbone,
        input: Parameters,
        layout: Layout,
        output: Parameters,
        stages: [shape.stages]Stage,

        const Adapter = @This();

        const Stage = struct {
            backbone: Backbone,
            sampling: Sampling,
        };

        const Sampling = struct {
            layout: SamplingLayout,
            repeat: Parameters,
            upsampler: Parameters,
        };

        const SamplingLayout = struct {
            input: Region,
            leaky: Region,
            merged: Region,
            repeated: Region,
        };

        pub const Layout = struct {
            inputs: [program.pointwise_inputs_max]Region,
            inputs_count: u32,
            output: Region,
            projected: Region,
        };

        pub const frames: u32 = shape.frames;
        pub const frames_input: u32 = @divExact(frames, upsampling);
        pub const outputs: u32 = shape.outputs;
        pub const unfolded_size: u32 = Backbone.kernel * shape.width * frames;
        pub const width: u32 = shape.width;
        const gain: f32 = 3;
        const sampled = shape.ratio > 1;
        const upsampling: u32 = std.math.pow(u32, shape.ratio, shape.stages);
        const upsampler_gain: f32 = 2;

        pub fn bind(adapter: *Adapter, binder: *Binder) Binder.Error!void {
            assert(binder.offset < std.math.maxInt(u32));
            assert(adapter.stages.len == shape.stages);

            var buffer: [Binder.name_bytes_max]u8 = undefined;

            adapter.input = try binder.linear(shape.root ++ ".linear_pre", .{
                .activation = .identity,
                .bias = .present,
                .inputs = shape.inputs,
                .outputs = width,
                .outputs_padded = width,
            });

            for (&adapter.stages, 0..) |*stage, index| {
                if (sampled) stage.sampling = try sampling_bind(binder, @intCast(index));

                const root = Binder.print(&buffer, shape.root ++ ".upsample.{d}.1", .{index});

                try stage.backbone.bind(binder, root, .{
                    .count = shape.stage_blocks,
                    .gain = if (sampled) 1 else gain,
                    .width = width,
                });
            }

            try adapter.backbone.bind(binder, shape.root ++ ".vocos_backbone", .{
                .count = shape.blocks,
                .gain = 1,
                .width = width,
            });

            adapter.output = try binder.linear(shape.root ++ ".linear", .{
                .activation = .identity,
                .bias = .present,
                .inputs = width,
                .outputs = outputs,
                .outputs_padded = outputs,
            });
        }

        fn sampling_bind(binder: *Binder, index: u32) Binder.Error!Sampling {
            assert(index < shape.stages);
            assert(sampled);

            var buffer: [Binder.name_bytes_max]u8 = undefined;
            const root = shape.root ++ ".upsample.{d}.0.de_conv_upsampler.1";
            const name = Binder.print(&buffer, root, .{index});

            const upsampler = try binder.transposed(name, &.{
                .groups = width,
                .inputs = width,
                .kernel = 2 * shape.ratio,
                .outputs = width,
                .scale = upsampler_gain,
            });

            const weights = binder.filled(width * shape.ratio, gain);
            const bias = binder.filled(width, 0);

            const repeat: Parameters = .{
                .activation = @backingInt(cpu.Activation.identity),
                .bias = bias,
                .bias_count = width,
                .weights = weights,
                .weights_count = width * shape.ratio,
            };

            return .{ .layout = undefined, .repeat = repeat, .upsampler = upsampler };
        }

        pub fn layout_take(adapter: *Adapter, carver: *Carver, inputs: []const Region) void {
            assert(inputs.len > 0);
            assert(inputs.len <= program.pointwise_inputs_max);

            var channels: u32 = 0;

            for (inputs) |input| {
                assert(input.width == frames_input);

                channels += input.channels;
            }

            assert(channels == shape.inputs);

            const projected = carver.take(.{ .channels = width, .width = frames_input });
            var current = projected;

            for (&adapter.stages) |*stage| {
                if (sampled) {
                    const length = shape.ratio * current.width;
                    const before: Carver.Sequence = .{ .channels = width, .width = current.width };
                    const after: Carver.Sequence = .{ .channels = width, .width = length };

                    stage.sampling.layout = .{
                        .input = current,
                        .leaky = carver.take(before),
                        .merged = carver.take(after),
                        .repeated = carver.take(after),
                    };

                    current = stage.sampling.layout.merged;
                }

                stage.backbone.layout_take(carver, current);
                current = stage.backbone.layout.output;
            }

            adapter.backbone.layout_take(carver, current);

            adapter.layout = .{
                .inputs = @splat(inputs[0]),
                .inputs_count = @intCast(inputs.len),
                .output = carver.take(.{ .channels = outputs, .width = frames }),
                .projected = projected,
            };

            @memcpy(adapter.layout.inputs[0..inputs.len], inputs);
        }

        pub fn emit(adapter: *const Adapter, operations: *program.Program, scratch: Region) void {
            assert(scratch.size() >= unfolded_size);
            assert(adapter.layout.projected.channels == width);

            const layout = &adapter.layout;

            operations.append(.{ .pointwise = .{
                .base = undefined,
                .input_count = layout.inputs_count,
                .inputs = layout.inputs,
                .output = layout.projected,
                .parameters = adapter.input,
                .residual = layout.projected,
                .residual_present = 0,
            } });

            for (&adapter.stages) |*stage| {
                if (sampled) sampling_emit(operations, &stage.sampling);

                stage.backbone.emit(operations, scratch);
            }

            adapter.backbone.emit(operations, scratch);

            operations.append(links.pointwise_of(.{
                .input = adapter.backbone.layout.output,
                .output = layout.output,
                .parameters = adapter.output,
            }));
        }

        fn sampling_emit(operations: *program.Program, sampling: *const Sampling) void {
            assert(sampling.layout.merged.width == shape.ratio * sampling.layout.input.width);
            assert(sampling.layout.repeated.width == sampling.layout.merged.width);

            const layout = &sampling.layout;
            const padding = @divFloor(shape.ratio, 2) + shape.ratio % 2;
            const leaky: links.Flow = .{ .input = layout.input, .output = layout.leaky };

            operations.append(links.activate_of(leaky, .leaky_relu_fifth));

            operations.append(.{ .convolution_transposed = .{
                .input = layout.leaky,
                .kernel = .{
                    .groups = width,
                    .height = 1,
                    .padding = padding,
                    .stride = shape.ratio,
                    .width = 2 * shape.ratio,
                },
                .output = layout.merged,
                .parameters = sampling.upsampler,
            } });

            operations.append(.{ .convolution_transposed = .{
                .input = layout.input,
                .kernel = .{
                    .groups = width,
                    .height = 1,
                    .padding = 0,
                    .stride = shape.ratio,
                    .width = shape.ratio,
                },
                .output = layout.repeated,
                .parameters = sampling.repeat,
            } });

            const merging: links.Flow = .{ .input = layout.merged, .output = layout.merged };

            operations.append(links.add_of(merging, layout.repeated));
        }
    };
}
