const std = @import("std");

const engine = @import("../engine.zig");
const frame = @import("frame.zig");
const geometry = @import("geometry.zig");

const Box = geometry.Box;
const Point = geometry.Point;
const assert = std.debug.assert;

pub fn DecoderType(comptime Network: type) type {
    return struct {
        pub const Detection = struct {
            box: Box,
            keypoints: [keypoint_count]Point,
            score: f32,
        };

        pub const Window = struct {
            offset: Point,
            origin: Point,
            scale: f32,

            pub fn letterbox(extent: frame.Extent) Window {
                assert(extent.width > 0);
                assert(extent.height > 0);

                const size = extent.size();
                const side: f32 = @max(size[0], size[1]);
                const scale: f32 = input_extent / side;
                const content = size * geometry.splat(scale);
                const padding = geometry.splat(input_extent) - content;

                const result: Window = .{
                    .offset = padding * geometry.half,
                    .origin = geometry.zero,
                    .scale = scale,
                };

                assert(result.offset[0] >= 0);
                assert(result.offset[1] >= 0);

                return result;
            }

            pub fn tile(extent: frame.Extent, left: u32) Window {
                assert(extent.width > extent.height);
                assert(left + extent.height <= extent.width);

                const side: f32 = @floatFromInt(extent.height);
                const column: f32 = @floatFromInt(left);
                const scale = input_extent / side;

                return .{ .offset = geometry.zero, .origin = .{ column, 0 }, .scale = scale };
            }

            pub fn sampler(window: *const Window) frame.Sampler {
                assert(window.scale > 0);
                assert(window.offset[0] >= 0);

                const step: f32 = 1 / window.scale;

                return .{
                    .origin = window.origin - window.offset * geometry.splat(step),
                    .step_column = .{ step, 0 },
                    .step_row = .{ 0, step },
                };
            }

            pub fn frame_point(window: *const Window, input: Point) Point {
                assert(window.scale > 0);
                assert(std.math.isFinite(input[0]));

                const step: f32 = 1 / window.scale;

                return window.origin + (input - window.offset) * geometry.splat(step);
            }

            pub fn center(window: *const Window) Point {
                assert(window.scale > 0);
                assert(window.offset[1] >= 0);

                return window.frame_point(geometry.splat(input_extent * 0.5));
            }
        };

        pub const keypoint_count: u32 = @divExact(Network.coordinates - 4, 2);
        pub const overlap_min: f32 = 0.3;
        pub const score_min: f32 = 0.5;
        const input_extent: f32 = @floatFromInt(Network.extent);
        const score_logit_max: f32 = 100;

        comptime {
            assert(Network.coordinates == 4 + 2 * keypoint_count);
            assert(Network.extent % Network.strides[1] == 0);
            assert(Network.strides[0] < Network.strides[1]);
            assert(overlap_min < score_min);
        }

        pub fn anchor_of(index: u32) Point {
            assert(index < Network.anchor_count);

            const anchor = Network.Anchor.of(index);
            const side = @divExact(Network.extent, Network.strides[anchor.head]);

            assert(anchor.cell < side * side);

            const row: f32 = @floatFromInt(@divFloor(anchor.cell, side));
            const column: f32 = @floatFromInt(anchor.cell % side);
            const cells: f32 = @floatFromInt(side);
            const center = Point{ column, row } + geometry.half;
            const result: Point = center * geometry.splat(1 / cells);

            assert(result[0] > 0);
            assert(result[1] < 1);

            return result;
        }

        pub fn score_of(outputs: *const Network.Outputs, index: u32) f32 {
            assert(index < Network.anchor_count);
            assert(outputs.classifiers[1].len > 0);

            const raw = Network.score(outputs, index);
            const logit = std.math.clamp(raw, -score_logit_max, score_logit_max);
            const result = engine.cpu.activate(.sigmoid, logit);

            assert(result >= 0);
            assert(result <= 1);

            return result;
        }

        pub fn candidate_of(outputs: *const Network.Outputs, index: u32) Detection {
            assert(index < Network.anchor_count);
            assert(outputs.regressors[0].len > 0);

            const anchor = anchor_of(index) * geometry.splat(input_extent);
            var values: [Network.coordinates]f32 = undefined;

            for (&values, 0..) |*value, coordinate| {
                const request: Network.Request = .{
                    .coordinate = @intCast(coordinate),
                    .index = index,
                };

                value.* = Network.coordinate(outputs, request);
            }

            const center = anchor + Point{ values[0], values[1] };
            const extent = @max(Point{ values[2], values[3] }, geometry.zero) * geometry.half;

            var result: Detection = .{
                .box = .{ .high = center + extent, .low = center - extent },
                .keypoints = undefined,
                .score = score_of(outputs, index),
            };

            for (&result.keypoints, 0..) |*keypoint, keypoint_index| {
                const first = 4 + 2 * keypoint_index;

                keypoint.* = anchor + Point{ values[first], values[first + 1] };
            }

            assert(result.box.high[0] >= result.box.low[0]);

            return result;
        }

        pub fn best(outputs: *const Network.Outputs, window: *const Window) ?Detection {
            assert(outputs.classifiers[0].len > 0);
            assert(window.scale > 0);

            var top_index: u32 = 0;
            var top_score: f32 = 0;

            for (0..Network.anchor_count) |index| {
                const score = score_of(outputs, @intCast(index));

                if (score > top_score) {
                    top_score = score;
                    top_index = @intCast(index);
                }
            }

            if (top_score < score_min) return null;

            const top = candidate_of(outputs, top_index);
            const merged = merge(outputs, &top);

            var result: Detection = .{
                .box = .{
                    .high = window.frame_point(merged.box.high),
                    .low = window.frame_point(merged.box.low),
                },
                .keypoints = undefined,
                .score = top.score,
            };

            for (&result.keypoints, merged.keypoints) |*keypoint, input| {
                keypoint.* = window.frame_point(input);
            }

            assert(result.score >= score_min);

            return result;
        }

        pub fn confirms(
            outputs: *const Network.Outputs,
            window: *const Window,
            box: *const Box,
        ) bool {
            assert(window.scale > 0);
            assert(box.high[0] >= box.low[0]);

            for (0..Network.anchor_count) |index| {
                if (score_of(outputs, @intCast(index)) < score_min) continue;

                const candidate = candidate_of(outputs, @intCast(index));

                const placed: Box = .{
                    .high = window.frame_point(candidate.box.high),
                    .low = window.frame_point(candidate.box.low),
                };

                if (placed.overlap(box) >= overlap_min) return true;
            }

            return false;
        }

        fn merge(outputs: *const Network.Outputs, top: *const Detection) Detection {
            assert(top.score >= score_min);
            assert(top.box.high[0] >= top.box.low[0]);

            var weight: f32 = 0;

            var result: Detection = .{
                .box = .{ .high = geometry.zero, .low = geometry.zero },
                .keypoints = @splat(geometry.zero),
                .score = top.score,
            };

            for (0..Network.anchor_count) |index| {
                if (score_of(outputs, @intCast(index)) < score_min) continue;

                const candidate = candidate_of(outputs, @intCast(index));

                if (candidate.box.overlap(&top.box) < overlap_min) continue;

                const share = geometry.splat(candidate.score);

                weight += candidate.score;
                result.box.high += candidate.box.high * share;
                result.box.low += candidate.box.low * share;

                for (&result.keypoints, candidate.keypoints) |*sum, keypoint| {
                    sum.* += keypoint * share;
                }
            }

            assert(weight >= top.score);

            const scale = geometry.splat(1 / weight);

            result.box.high *= scale;
            result.box.low *= scale;

            for (&result.keypoints) |*keypoint| {
                keypoint.* *= scale;
            }

            return result;
        }
    };
}

test DecoderType {
    const Decoder = DecoderType(engine.Detector);
    const window = Decoder.Window.letterbox(.{ .height = 720, .width = 1280 });

    try std.testing.expectEqual(Point{ 640, 360 }, window.frame_point(.{ 64, 64 }));
    try std.testing.expectEqual(Point{ 0.03125, 0.03125 }, Decoder.anchor_of(0));
}
