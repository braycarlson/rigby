const std = @import("std");

const Binder = @import("binder.zig");
const links = @import("links.zig");
const program = @import("../program.zig");

const Parameters = program.Parameters;
const Region = program.Region;
const assert = std.debug.assert;

const Positional = @This();

convolutions: [2]Parameters,

pub const Layout = struct {
    hidden: Region,
    input: Region,
    output: Region,
    unfolded: Region,
};

const Stage = struct {
    flow: links.Flow,
    residual: ?Region,
    unfolded: Region,
};

pub const kernel: u32 = 31;
pub const width: u32 = 512;
pub const unfolded_channels: u32 = kernel * width;
const group_channels: u32 = @divExact(width, groups);
const groups: u32 = 16;
const group_rows: u32 = group_channels * kernel;

pub fn bind(positional: *Positional, binder: *Binder, path: []const u8) Binder.Error!void {
    assert(path.len > 0);
    assert(binder.offset < std.math.maxInt(u32));

    var buffer: [Binder.name_bytes_max]u8 = undefined;

    for (&positional.convolutions, [2]u32{ 0, 2 }) |*parameters, index| {
        const name = Binder.print(&buffer, "{s}.conv1d.{d}", .{ path, index });

        parameters.* = try binder.convolution(name, .{
            .activation = .mish,
            .inputs = group_channels,
            .kernel = kernel,
            .outputs = width,
            .outputs_padded = width,
        });
    }
}

pub fn emit(positional: *const Positional, operations: *program.Program, layout: Layout) void {
    assert(layout.input.channels == width);
    assert(layout.unfolded.channels == unfolded_channels);

    const inner: Stage = .{
        .flow = .{ .input = layout.input, .output = layout.hidden },
        .residual = null,
        .unfolded = layout.unfolded,
    };

    const outer: Stage = .{
        .flow = .{ .input = layout.hidden, .output = layout.output },
        .residual = layout.input,
        .unfolded = layout.unfolded,
    };

    positional.convolution_emit(operations, &inner);
    positional.convolution_emit(operations, &outer);
}

fn convolution_emit(
    positional: *const Positional,
    operations: *program.Program,
    stage: *const Stage,
) void {
    assert(stage.flow.input.channels == width);
    assert(stage.flow.output.channels == width);

    if (stage.residual) |skip| assert(skip.channels == width);

    const convolution = positional.convolutions[if (stage.residual == null) 0 else 1];

    operations.append(links.unfold_of(&.{
        .flow = .{ .input = stage.flow.input, .output = stage.unfolded },
        .kernel = kernel,
        .origin = -@as(i32, @divExact(kernel - 1, 2)),
    }));

    for (0..groups) |group_index| {
        const group: u32 = @intCast(group_index);
        const first = group * group_channels;
        const channels: program.Span = .{ .count = group_channels, .first = first };

        const parameters: Parameters = .{
            .activation = convolution.activation,
            .bias = convolution.bias + channels.first,
            .bias_count = group_channels,
            .weights = convolution.weights + channels.first * group_rows,
            .weights_count = group_channels * group_rows,
        };

        const link: links.Link = .{
            .input = stage.unfolded.slice(.{ .count = group_rows, .first = group * group_rows }),
            .output = stage.flow.output.slice(channels),
            .parameters = parameters,
        };

        if (stage.residual) |skip| {
            const slice = skip.slice(channels);

            operations.append(links.residual_of(.{ .link = link, .residual = slice }));
        } else {
            operations.append(links.pointwise_of(link));
        }
    }
}
