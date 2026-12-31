const std = @import("std");

const audio = @import("audio.zig");
const conversion_parity = @import("testing/conversion_parity.zig");
const engine_model = @import("model.zig");
const depth_parity = @import("testing/depth_parity.zig");
const Effects = @import("effects.zig");
const engine = @import("engine.zig");
const Enroller = @import("audio/isolator/enroller.zig");
const Face = @import("face.zig");
const face_parity = @import("testing/face_parity.zig");
const Hand = @import("hand.zig");
const hand_parity = @import("testing/hand_parity.zig");
const isolator_parity = @import("audio/isolator/parity.zig");
const parity = @import("testing/parity.zig");
const picture_module = @import("picture.zig");
const platform = @import("platform.zig");
const portrait_parity = @import("testing/portrait_parity.zig");

const Matting = engine.Matting;
const assert = std.debug.assert;
const testing = std.testing;

const gestures_untaught: Hand.Gesture.Centroids = @splat(null);

comptime {
    _ = @import("audio/deepfilter.zig");
    _ = @import("audio/echo_canceller.zig");
    _ = @import("audio/isolator.zig");
    _ = @import("evaluation.zig");
}

test "voice isolation matches ONNX Runtime on the enrollment and the mixture" {
    assert(isolator_parity.output_samples < isolator_parity.mixture_samples);
    assert(Enroller.samples == 48000);

    var isolator = try isolator_parity.isolator_load(testing.allocator, 4);
    defer isolator.close();

    const enrollment = try testing.allocator.create([Enroller.samples]f32);
    defer testing.allocator.destroy(enrollment);

    const mixture = try testing.allocator.create([isolator_parity.mixture_samples]f32);
    defer testing.allocator.destroy(mixture);

    const output = try testing.allocator.alloc(f32, isolator_parity.mixture_samples);
    defer testing.allocator.free(output);

    isolator_parity.enrollment_signal(enrollment);
    isolator_parity.mixture_signal(mixture);

    const session = isolator.session.?;

    session.enroller.enroll(&session.pool, enrollment, &session.speaker);

    try isolator_parity.speaker_check(&session.speaker);

    const written = isolator_parity.separate(session, mixture, output);

    try testing.expectEqual(isolator_parity.output_samples, written);
    try isolator_parity.output_check(output[0..written]);
    try isolator_parity.state_check(&session.separator);
}

test "the depth network matches ONNX Runtime on the astronaut" {
    assert(depth_parity.options.effects);
    assert(depth_parity.tolerance > 0);

    try depth_parity.check(engine.Host, .{ .io = testing.io, .parts = 8 }, depth_parity.tolerance);
}

test "the portrait networks match the PyTorch reference on the astronaut" {
    assert(portrait_parity.options.effects);
    assert(portrait_parity.tolerance > 0);

    const host: engine.Host.Options = .{ .io = testing.io, .parts = 8 };
    const variant: portrait_parity.Variant = .{ .precision = .single, .segmenter = null };
    const report = try portrait_parity.check(engine.Host, host, &variant);

    try portrait_parity.expect_within(&report, .single);
}

test "the X-VC network matches the transcription on the recorded windows" {
    assert(conversion_parity.tolerance > 0);
    assert(engine.Workers.parts_max >= 8);

    const host: engine.Host.Options = .{ .io = testing.io, .parts = 8 };
    const report = try conversion_parity.check(engine.Host, host);

    try conversion_parity.expect_within(&report);
}

test "the X-VC clip conditioning matches the transcription" {
    assert(conversion_parity.tolerance > 0);
    assert(engine.Workers.parts_max >= 8);

    const conditioned = try conversion_parity.conditioning_check();

    try conversion_parity.conditioned_expect(conditioned);
}

test "the X-VC checkpoint reads from its file with the rotary frequencies and window torch built" {
    const allocator = testing.allocator;
    const buffer = try allocator.alloc(u8, engine.Checkpoint.file_buffer_bytes_min);
    defer allocator.free(buffer);

    const checkpoint = try allocator.create(engine.Checkpoint);
    defer allocator.destroy(checkpoint);

    try checkpoint.init(allocator);
    defer checkpoint.deinit(allocator);

    const directory = std.Io.Dir.cwd();
    const file = try directory.openFile(testing.io, "models/xvc.pt", .{ .mode = .read_only });
    defer file.close(testing.io);

    try checkpoint.parse_file(file, testing.io, buffer);
    try testing.expectEqual(@as(u32, 3776), checkpoint.tensor_count);

    const codebook = checkpoint.tensor("generator.semantic_encoder.encoder.codebook.weight").?;

    const decoder = checkpoint.tensor(
        "generator.acoustic_decoder.model.1.block.1.parametrizations.weight.original1",
    ).?;

    const frequencies = checkpoint.tensor("generator.acoustic_converter.rotary_embed.inv_freq").?;
    const window = checkpoint.tensor("generator.mel_extractor.mel_extractor.spectrogram.window").?;

    try testing.expectEqualSlices(u32, &.{ 16384, 1280 }, codebook.shape[0..codebook.rank]);
    try testing.expectEqualSlices(u32, &.{ 1536, 768, 16 }, decoder.shape[0..decoder.rank]);
    try testing.expectEqualSlices(u32, &.{32}, frequencies.shape[0..frequencies.rank]);
    try testing.expectEqualSlices(u32, &.{640}, window.shape[0..window.rank]);

    var frequency_values: [32]f32 = undefined;
    var window_values: [640]f32 = undefined;

    try checkpoint.read(&frequencies, buffer, &frequency_values);
    try checkpoint.read(&window, buffer, &window_values);

    for (frequency_values, 0..) |value, index| {
        const exponent = @as(f64, @floatFromInt(2 * index)) / 64;
        const expected = 1 / std.math.pow(f64, 10000, exponent);

        try testing.expectApproxEqRel(expected, @as(f64, value), 1e-6);
    }

    for (window_values, 0..) |value, index| {
        const turn = @as(f64, @floatFromInt(index)) / 640;
        const expected = 0.5 - 0.5 * @cos(2 * std.math.pi * turn);

        try testing.expectApproxEqAbs(expected, @as(f64, value), 1e-6);
    }

    const rows = try allocator.alloc(f32, codebook.count());
    defer allocator.free(rows);

    try checkpoint.read(&codebook, buffer, rows);
}

test "the depth effects change the blurred frame and run the same threaded as on one part" {
    assert(depth_parity.options.effects);
    assert(engine.Workers.parts_max >= 4);

    const threaded: engine.Host.Options = .{ .io = testing.io, .parts = 4 };

    try depth_parity.effects_agree(engine.Host, threaded, depth_parity.agreement_exact);
}

test "the network matches ONNX Runtime over two recurrent frames" {
    assert(parity.recurrent.frames == 2);
    assert(parity.recurrent.states);

    try parity.check(engine.Host, &parity.recurrent, 1);
}

test "the refiner matches ONNX Runtime at a fractional ratio" {
    assert(parity.refined.ratio < 1);
    assert(!parity.refined.states);

    try parity.check(engine.Host, &parity.refined, 1);
}

test "the threaded network matches ONNX Runtime like the single thread" {
    assert(parity.recurrent.states);
    assert(parity.refined.ratio < 1);

    try parity.check(engine.Host, &parity.recurrent, 4);
    try parity.check(engine.Host, &parity.refined, 3);
}

test "the effects frame is the same byte for byte on one part and on several" {
    assert(engine.Workers.parts_max >= 16);
    assert(parity.refined.height % 5 != 0);

    try parity.effects_parts_agree(engine.Host, 3);
    try parity.effects_parts_agree(engine.Host, 5);
    try parity.effects_parts_agree(engine.Host, 8);
    try parity.effects_parts_agree(engine.Host, 16);
}

test "every network output is the same bit for bit on one part and on several" {
    assert(engine.Workers.parts_max >= 16);
    assert(parity.recurrent.frames == 2);

    try parity.network_parts_agree(engine.Host, 2);
    try parity.network_parts_agree(engine.Host, 8);
    try parity.network_parts_agree(engine.Host, 16);
}

test "the background effects leave the opaque person as the camera captured them" {
    assert(parity.opaque_gains.len > 0);
    assert(parity.refined.width % 2 == 0);

    try parity.effects_keep_opaque(engine.Host, .{ .io = testing.io, .parts = 1 });
}

test "with no background the CPU program skips the network and gives the camera frame back" {
    assert(parity.opaque_gains.len > 0);
    assert(parity.refined.width % 2 == 0);

    try parity.effects_none_keeps_frame(engine.Host, .{ .io = testing.io, .parts = 1 });
    try parity.effects_none_keeps_frame(engine.Host, .{ .io = testing.io, .parts = 3 });
}

test "the CPU program without the operations a background skips gives the whole program's frame" {
    assert(parity.refined.width % 2 == 0);
    assert(engine.Workers.parts_max >= 3);

    try parity.effects_active_matches_whole(engine.Host, .{ .io = testing.io, .parts = 1 });
    try parity.effects_active_matches_whole(engine.Host, .{ .io = testing.io, .parts = 3 });
}

test "Only me removes the person away from the face, keeps the other, and an empty mask hides all" {
    assert(parity.subject_options.width == 2 * parity.refined.width);
    assert(parity.subject_options.effects);

    try parity.subject_removes(engine.Host, .{ .io = testing.io, .parts = 1 });
    try parity.subject_removes(engine.Host, .{ .io = testing.io, .parts = 3 });
}

test "the plan rounds a fractional ratio down like ONNX Runtime" {
    assert(parity.refined.width == 96);

    const allocator = testing.allocator;
    const model = try parity.model_read(allocator);
    defer allocator.free(model);

    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    try matting.init(
        allocator,
        model,
        &.{ .effects = false, .guided = false, .height = 72, .ratio = 0.375, .width = 96 },
    );

    defer matting.deinit(allocator);

    try testing.expectEqual(@as(u32, 27), matting.extent(0).height);
    try testing.expectEqual(@as(u32, 36), matting.extent(0).width);
}

test "a model file with a different digest is refused" {
    const allocator = testing.allocator;
    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    const bytes = [_]u8{ 0x08, 0x06 };

    const result = matting.init(
        allocator,
        &bytes,
        &.{ .effects = false, .guided = false, .height = 48, .ratio = 1, .width = 64 },
    );

    try testing.expectError(error.ModelUnknown, result);
}

test "an empty model file is refused by its digest" {
    const allocator = testing.allocator;
    const matting = try allocator.create(Matting);
    defer allocator.destroy(matting);

    const result = matting.init(
        allocator,
        "",
        &.{ .effects = false, .guided = false, .height = 48, .ratio = 1, .width = 64 },
    );

    try testing.expectError(error.ModelUnknown, result);

    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    try temporary.dir.writeFile(testing.io, .{ .data = "", .sub_path = "enc.onnx" });

    const filter = try allocator.create(audio.DeepFilter);
    defer allocator.destroy(filter);

    const directory = ".zig-cache/tmp/" ++ temporary.sub_path;
    const refused = filter.init(allocator, .{ .directory = directory, .io = testing.io });

    try testing.expectError(error.ModelUnknown, refused);
}

test "with its model the suppressor is DeepFilterNet3 while open and RNNoise once closed" {
    const allocator = testing.allocator;
    const directory = "models/deepfilternet3";
    const frame_size = audio.Suppressor.frame_size;

    assert(frame_size == audio.DeepFilter.frame_size);

    const reference = try allocator.create(audio.DeepFilter);
    defer allocator.destroy(reference);

    try reference.init(allocator, .{ .directory = directory, .io = testing.io });
    defer reference.deinit(allocator);

    const suppressor = try allocator.create(audio.Suppressor);
    defer allocator.destroy(suppressor);

    suppressor.* = audio.Suppressor.of(
        .{ .allocator = allocator, .directory = directory, .io = testing.io },
    );

    suppressor.setup();
    suppressor.reset();
    reference.reset();

    try testing.expect(suppressor.deepfilter != null);

    var input: [frame_size]f32 = undefined;
    var expected: [frame_size]f32 = undefined;
    var actual: [frame_size]f32 = undefined;

    for (0..8) |index| {
        for (&input, 0..) |*sample, position| {
            const time: f32 = @floatFromInt(index * frame_size + position);

            sample.* = 0.3 * @sin(time * 0.05) + 0.02 * @sin(time * 1.7);
        }

        const probability_expected = reference.process(&input, &expected, 0);
        const probability_actual = suppressor.process(&input, &actual, 0);

        try testing.expectEqual(probability_expected, probability_actual);
        try testing.expectEqualSlices(f32, &expected, &actual);
    }

    suppressor.close();

    try testing.expectEqual(@as(?*audio.DeepFilter, null), suppressor.deepfilter);

    suppressor.reset();

    const probability = suppressor.process(&input, &actual, 0);

    try testing.expect(probability >= 0);
    try testing.expect(probability <= 1);
}

test "the face detector matches the TFLite runtime on the astronaut" {
    assert(face_parity.detector.input.len == 3 * engine.Detector.extent * engine.Detector.extent);
    assert(face_parity.detector.reference.len == engine.Detector.anchor_count * 17 * 2);

    for ([_]u32{ 1, 4 }) |parts| {
        const allocator = testing.allocator;
        const networks = try face_parity.networks_create(allocator, parts);
        defer face_parity.networks_destroy(networks, allocator);

        const case = &face_parity.detector;
        const scale: face_parity.Scale = .{ .divisor = 127.5, .offset = 1 };

        face_parity.input_write(networks.detector_input(), case.input, scale);

        const comparison = face_parity.detector_compare(&try networks.detect());

        try face_parity.expect(&comparison);
    }
}

test "the face mesh matches the TFLite runtime on the astronaut" {
    assert(face_parity.mesh.input.len == 3 * engine.Mesh.extent * engine.Mesh.extent);
    assert(face_parity.mesh.reference.len == (engine.Mesh.landmark_count * 3 + 2) * 2);

    for ([_]u32{ 1, 4 }) |parts| {
        const allocator = testing.allocator;
        const networks = try face_parity.networks_create(allocator, parts);
        defer face_parity.networks_destroy(networks, allocator);

        const case = &face_parity.mesh;
        const scale: face_parity.Scale = .{ .divisor = 255, .offset = 0 };

        face_parity.input_write(networks.mesh_input(), case.input, scale);

        const comparison = face_parity.mesh_compare(&try networks.landmarks());

        try face_parity.expect(&comparison);
    }
}

test "the blendshapes match the TFLite runtime on the astronaut's landmarks" {
    assert(face_parity.blendshapes.reference.len == engine.Blendshapes.shape_count * 2);
    assert(face_parity.blendshapes.input.len == face_parity.mesh.reference.len);

    for ([_]u32{ 1, 4 }) |parts| {
        const allocator = testing.allocator;
        const networks = try face_parity.networks_create(allocator, parts);
        defer face_parity.networks_destroy(networks, allocator);

        const marks = face_parity.mesh_landmarks();
        const scores = try networks.blendshape_scores(&marks.points);
        const comparison = face_parity.blendshapes_compare(&scores);

        try face_parity.expect(&comparison);
    }
}

test "the palm detector matches the TFLite runtime on the desk clip" {
    const extent = engine.PalmDetector.extent;

    assert(hand_parity.palm.input.len == 3 * extent * extent);
    assert(hand_parity.palm.reference.len > @divFloor(hand_parity.palm.input.len, 2));

    for ([_]u32{ 1, 4 }) |parts| {
        const allocator = testing.allocator;
        const networks = try hand_parity.networks_create(allocator, parts);
        defer hand_parity.networks_destroy(networks, allocator);

        const case = &hand_parity.palm;
        const scale: face_parity.Scale = .{ .divisor = 255, .offset = 0 };

        face_parity.input_write(networks.palm_input(), case.input, scale);

        const comparison = hand_parity.palm_compare(&try networks.detect());

        try face_parity.expect(&comparison);
    }
}

test "the hand landmarks match the TFLite runtime on the desk clip" {
    const extent = engine.HandLandmarks.extent;

    assert(hand_parity.landmarks.input.len == 3 * extent * extent);
    assert(hand_parity.landmarks.reference.len == (engine.HandLandmarks.coordinate_count + 1) * 2);

    for ([_]u32{ 1, 4 }) |parts| {
        const allocator = testing.allocator;
        const networks = try hand_parity.networks_create(allocator, parts);
        defer hand_parity.networks_destroy(networks, allocator);

        const case = &hand_parity.landmarks;
        const scale: face_parity.Scale = .{ .divisor = 255, .offset = 0 };

        face_parity.input_write(networks.landmarks_input(), case.input, scale);

        const comparison = hand_parity.landmarks_compare(&try networks.landmarks_run());

        try face_parity.expect(&comparison);
    }
}

test "the gesture recognizer matches the TFLite runtime on the desk clip's hand" {
    assert(hand_parity.gesture.input.len == hand_parity.landmarks.reference.len);
    assert(engine.GestureRecognizer.label_count == 8);

    const allocator = testing.allocator;
    const networks = try hand_parity.networks_create(allocator, 1);
    defer hand_parity.networks_destroy(networks, allocator);

    const hand = hand_parity.hand_of_reference();
    const embedding = networks.embed(&hand);

    const recognition: hand_parity.Recognition = .{
        .embedding = embedding,
        .probabilities = networks.classify(&embedding),
    };

    const comparison = hand_parity.gesture_compare(&recognition);

    try face_parity.expect(&comparison);
}

test "the canned gesture labels follow the classifier's own label file" {
    const allocator = testing.allocator;
    const bundle = try face_parity.model_read(allocator, hand_parity.bundle_path);
    defer allocator.free(bundle);

    const models: Hand.Networks.Models = try .of(bundle);
    const archive: engine.zip.Archive = try .init(models.classifier);
    var lines = std.mem.splitScalar(u8, try archive.member("labels.txt"), '\n');

    for (std.enums.values(engine.GestureRecognizer.Label)) |label| {
        const line = lines.next() orelse return error.TestUnexpectedResult;
        var tag_buffer: [label_bytes_max]u8 = undefined;
        var line_buffer: [label_bytes_max]u8 = undefined;
        const tag = label_folded(&tag_buffer, @tagName(label));

        try testing.expectEqualStrings(tag, label_folded(&line_buffer, line));
    }

    const rest = lines.next();

    try testing.expect(rest == null);
}

const label_bytes_max: u32 = 32;

fn label_folded(buffer: *[label_bytes_max]u8, name: []const u8) []const u8 {
    assert(name.len > 0);
    assert(name.len <= buffer.len);

    var count: u32 = 0;

    for (name) |character| {
        if (character == '_') continue;

        buffer[count] = std.ascii.toLower(character);
        count += 1;
    }

    assert(count > 0);

    return buffer[0..count];
}

test "closing one eye raises its own blink score and leaves the open eye low" {
    const allocator = testing.allocator;
    const networks = try face_parity.networks_create(allocator, 1);
    defer face_parity.networks_destroy(networks, allocator);

    const marks = face_parity.mesh_landmarks();
    const open = try networks.blendshape_scores(&marks.points);
    const own = [_]engine.Blendshapes.Shape{ .eye_blink_right, .eye_blink_left };
    const other = [_]engine.Blendshapes.Shape{ .eye_blink_left, .eye_blink_right };

    for (Face.landmarks.eyes, own, other) |eye, closed_shape, open_shape| {
        var closed = marks;
        const inner = marks.points[eye.corner_inner];
        const outer = marks.points[eye.corner_outer];

        for (eye.contour) |point| {
            const position = &closed.points[point];
            const along: f32 = position[0] - outer[0];
            const span: f32 = inner[0] - outer[0];
            const share = along / span;

            position[1] = outer[1] + share * (inner[1] - outer[1]);
        }

        const scores = try networks.blendshape_scores(&closed.points);

        try testing.expect(open.of(closed_shape) < 0.1);
        try testing.expect(scores.of(closed_shape) > 0.4);
        try testing.expect(scores.of(open_shape) < 0.1);
    }
}

const Frames = struct {
    input: []u8,
    output: []u8,

    fn create(allocator: std.mem.Allocator, extent: Face.frame.Extent) !Frames {
        assert(extent.width % 2 == 0);
        assert(extent.height > 0);

        const input = try allocator.alloc(u8, extent.bytes());
        errdefer allocator.free(input);

        return .{ .input = input, .output = try allocator.alloc(u8, extent.bytes()) };
    }

    fn destroy(frames: *const Frames, allocator: std.mem.Allocator) void {
        assert(frames.input.len == frames.output.len);
        assert(frames.input.len > 0);

        allocator.free(frames.output);
        allocator.free(frames.input);
    }
};

const extent_720: Face.frame.Extent = .{ .height = 720, .width = 1280 };
const stream_720: Face.Stream = .{ .extent = extent_720, .interval = 1.0 / 30.0 };

const mode_720: platform.interface.Mode = .{
    .format = .yuyv,
    .height = extent_720.height,
    .interval = .{ .denominator = 30, .numerator = 1 },
    .width = extent_720.width,
};

test "a face near the top of a tall photo is found when the whole photo is searched" {
    const allocator = testing.allocator;
    const face = try face_parity.face_create(allocator, extent_720);
    defer face_parity.face_destroy(face, allocator);

    const photo: Face.frame.Extent = .{ .height = 1280, .width = 720 };
    const fitted: Face.frame.Extent = .{ .height = 720, .width = 404 };
    const pixels = try allocator.alloc(u8, photo.bytes());
    defer allocator.free(pixels);

    const placement: face_parity.Placement = .{
        .extent = photo,
        .origin = .{ 168, 80 },
        .side = 384,
    };

    face_parity.scene_write(pixels, placement);
    face.start(stream_720);

    const image: picture_module.Image = .{
        .format = .yuyv,
        .height = photo.height,
        .pixels = pixels,
        .width = photo.width,
    };

    const covered = photo_search(allocator, face, &image, extent_720);

    try testing.expectError(error.FaceMissing, covered);

    const search = try photo_search(allocator, face, &image, fitted);
    const window = search.window;
    const reference = face_parity.mesh_landmarks();
    const middle = Face.geometry.Box.of_points(&reference.points).center();
    const placed = middle * Face.geometry.splat(1.5) + Face.geometry.Point{ 168, 80 };
    const center = window.target_of(.{ .column = placed[0], .row = placed[1] });
    const low = window.target_of(.{ .column = 168, .row = 80 });
    const high = window.target_of(.{ .column = 168 + 384, .row = 80 + 384 });
    const found = Face.geometry.Box.of_points(&search.marks.points).center();

    try testing.expectApproxEqAbs(center.column, found[0], 6);
    try testing.expectApproxEqAbs(center.row, found[1], 6);

    for (search.marks.points) |point| {
        try testing.expect(point[0] > low.column - 4);
        try testing.expect(point[0] < high.column + 4);
        try testing.expect(point[1] > low.row - 4);
        try testing.expect(point[1] < high.row + 4);
    }
}

const PhotoSearch = struct {
    marks: Face.landmarks.Landmarks,
    window: picture_module.Window,
};

fn photo_search(
    allocator: std.mem.Allocator,
    face: *Face,
    image: *const picture_module.Image,
    extent: Face.frame.Extent,
) !PhotoSearch {
    assert(extent.width % 2 == 0);
    assert(extent.bytes() <= extent_720.bytes());

    const planes = try allocator.alloc(f32, 3 * extent.width * extent.height);
    defer allocator.free(planes);

    const frame = try allocator.alloc(u8, extent.bytes());
    defer allocator.free(frame);

    const target: picture_module.Target = .{
        .height = extent.height,
        .planes = planes,
        .width = extent.width,
    };

    const window = picture_module.window_covering(image, &target, image.middle());

    picture_module.fill(image, &target, window);
    Face.framing.planes_pack(planes, frame, extent.width);

    const still: Face.frame.Frame = .{ .bytes = frame, .extent = extent };

    return .{ .marks = try face.still_landmarks(&still), .window = window };
}

test "the face path tracks the astronaut and edits only the face" {
    const allocator = testing.allocator;
    const face = try face_parity.face_create(allocator, extent_720);
    defer face_parity.face_destroy(face, allocator);

    const frames = try Frames.create(allocator, extent_720);
    defer frames.destroy(allocator);

    const placement: face_parity.Placement = .{
        .extent = extent_720,
        .origin = .{ 448, 168 },
        .side = 384,
    };

    face_parity.scene_write(frames.input, placement);

    var settings = Face.settings_default;

    settings.skin_smoothing_strength = 1;
    face.start(stream_720);

    for (0..5) |_| try face.process(frames.input, frames.output, &settings);

    try testing.expect(face.tracker.landmarks_found);

    const box = face.tracker.box;
    const center = box.center();

    try testing.expectApproxEqAbs(@as(f32, 448 + 129 * 1.5), center[0], 8);
    try testing.expectApproxEqAbs(@as(f32, 168 + 120.6 * 1.5), center[1], 8);
    try testing.expect(!std.mem.eql(u8, frames.input, frames.output));

    const reach = box.grown(0.25 * @max(box.size()[0], box.size()[1]));

    for (0..extent_720.height) |row| {
        for (0..extent_720.width) |column| {
            const point = Face.frame.center_of(.{ @intCast(column), @intCast(row) });
            const inside_low = @reduce(.And, point >= reach.low);

            if (inside_low) {
                const inside_high = @reduce(.And, point <= reach.high);

                if (inside_high) continue;
            }

            const offset = (row * extent_720.width + column) * 2;

            try testing.expectEqual(frames.input[offset], frames.output[offset]);
        }
    }
}

test "auto frame zooms in on a distant astronaut and keeps it in view" {
    const allocator = testing.allocator;
    const face = try face_parity.face_create(allocator, extent_720);
    defer face_parity.face_destroy(face, allocator);

    const frames = try Frames.create(allocator, extent_720);
    defer frames.destroy(allocator);

    const placement: face_parity.Placement = .{
        .extent = extent_720,
        .origin = .{ 200, 260 },
        .side = 160,
    };

    face_parity.scene_write(frames.input, placement);

    var settings = Face.settings_default;

    settings.auto_frame = true;
    settings.auto_frame_zoom = 1;
    face.start(stream_720);

    for (0..150) |_| try face.process(frames.input, frames.output, &settings);

    const crop = face.auto_frame.crop;
    const half: Face.geometry.Point = .{ crop.width(extent_720) * 0.5, crop.height * 0.5 };
    const box = face.tracker.box;

    try testing.expect(face.tracker.found);
    try testing.expectApproxEqAbs(@as(f32, 720.0 / Face.AutoFrame.zoom_limit), crop.height, 1);
    try testing.expect(@reduce(.And, box.low >= crop.center - half));
    try testing.expect(@reduce(.And, box.high <= crop.center + half));
    try testing.expect(!std.mem.eql(u8, frames.input, frames.output));
}

test "a frame without a face passes every effect through unchanged" {
    const allocator = testing.allocator;
    const face = try face_parity.face_create(allocator, extent_720);
    defer face_parity.face_destroy(face, allocator);

    const frames = try Frames.create(allocator, extent_720);
    defer frames.destroy(allocator);

    const placement: face_parity.Placement = .{
        .extent = extent_720,
        .origin = .{ 0, 0 },
        .side = 1,
    };

    face_parity.scene_write(frames.input, placement);

    const settings: Face.Settings = .{
        .auto_frame = true,
        .auto_frame_zoom = 1,
        .avatar = .none,
        .expressions = false,
        .skin_smoothing_strength = 1,
        .style = .none,
    };

    face.start(stream_720);

    for (0..3) |_| try face.process(frames.input, frames.output, &settings);

    try testing.expect(!face.tracker.found);
    try testing.expectEqualSlices(u8, frames.input, frames.output);
}

test "the effects processor runs the face path first and passes frames through once it is off" {
    const allocator = testing.allocator;
    const effects = try allocator.create(Effects);
    defer allocator.destroy(effects);

    var settings = Effects.settings_default;

    settings.background = .none;
    settings.face.skin_smoothing_strength = 1;

    try effects.init(&.{
        .allocator = allocator,
        .depth_path = "",
        .face_path = face_parity.bundle_path,
        .gestures = &gestures_untaught,
        .gpu = false,
        .hair_and_clothes_path = "",
        .hand_path = "",
        .installed = .initOne(.face),
        .io = testing.io,
        .model_path = "",
        .portrait_path = "",
        .program = "",
        .settings = settings,
    });

    defer effects.deinit();

    const face = try face_parity.face_create(allocator, extent_720);
    defer face_parity.face_destroy(face, allocator);

    const frames = try Frames.create(allocator, extent_720);
    defer frames.destroy(allocator);

    const expected = try allocator.alloc(u8, extent_720.bytes());
    defer allocator.free(expected);

    const placement: face_parity.Placement = .{
        .extent = extent_720,
        .origin = .{ 448, 168 },
        .side = 384,
    };

    face_parity.scene_write(frames.input, placement);

    try testing.expect(effects.active());
    try effects.open(&mode_720);
    defer effects.close();

    face.start(stream_720);

    for (0..5) |_| {
        const delivered = try effects_frame(effects, frames.input, frames.output);

        try face.process(frames.input, expected, &settings.face);
        try testing.expectEqualSlices(u8, expected, delivered);
        try testing.expect(!std.mem.eql(u8, frames.input, delivered));
    }

    settings.face.skin_smoothing_strength = 0;
    effects.configure(&settings);
    effects.update();

    try testing.expect(!effects.active());

    const passed = try effects_frame(effects, frames.input, frames.output);

    try testing.expectEqualSlices(u8, frames.input, passed);
}

test "the character avatar draws without glasses or a hat" {
    const allocator = testing.allocator;
    const effects = try allocator.create(Effects);
    defer allocator.destroy(effects);

    var settings = Effects.settings_default;

    settings.background = .blur;
    settings.face.avatar = .character;

    try testing.expect(!settings.face.style.drawn());

    var installed: engine_model.Model.Set = .initOne(.face);

    installed.insert(.background);

    try effects.init(&.{
        .allocator = allocator,
        .depth_path = "",
        .face_path = face_parity.bundle_path,
        .gestures = &gestures_untaught,
        .gpu = false,
        .hair_and_clothes_path = "",
        .hand_path = "",
        .installed = installed,
        .io = testing.io,
        .model_path = parity.model_path,
        .portrait_path = "",
        .program = "",
        .settings = settings,
    });

    defer effects.deinit();

    const frames = try Frames.create(allocator, extent_720);
    defer frames.destroy(allocator);

    const placement: face_parity.Placement = .{
        .extent = extent_720,
        .origin = .{ 448, 168 },
        .side = 384,
    };

    face_parity.scene_write(frames.input, placement);

    try testing.expect(effects.active());
    try effects.open(&mode_720);
    defer effects.close();

    for (0..3) |_| {
        const delivered = try effects_frame(effects, frames.input, frames.output);

        try testing.expect(!std.mem.eql(u8, frames.input, delivered));
    }
}

const extent_square: Face.frame.Extent = .{ .height = 480, .width = 480 };
const reaction_frames: u32 = 15;

const mode_square: platform.interface.Mode = .{
    .format = .yuyv,
    .height = extent_square.height,
    .interval = .{ .denominator = 15, .numerator = 1 },
    .width = extent_square.width,
};

const placement_square: face_parity.Placement = .{
    .extent = extent_square,
    .origin = .{ 0, 0 },
    .side = extent_square.height,
};

test "a gesture taught on the desk clip's hand fires its reaction on that hand afterwards" {
    const allocator = testing.allocator;
    const effects = try allocator.create(Effects);
    defer allocator.destroy(effects);

    var settings = Effects.settings_default;

    settings.background = .none;
    settings.mirror = false;
    settings.reactions.enabled = true;
    settings.reactions.triggers.set(.thumbs_up, .gesture_1);

    try effects.init(&.{
        .allocator = allocator,
        .depth_path = "",
        .face_path = "",
        .gestures = &gestures_untaught,
        .gpu = false,
        .hair_and_clothes_path = "",
        .hand_path = hand_parity.bundle_path,
        .installed = .initOne(.gestures),
        .io = testing.io,
        .model_path = "",
        .portrait_path = "",
        .program = "",
        .settings = settings,
    });

    defer effects.deinit();

    const frames = try Frames.create(allocator, extent_square);
    defer frames.destroy(allocator);

    const picture: face_parity.Picture = .{
        .planes = hand_parity.palm.input,
        .side = engine.PalmDetector.extent,
    };

    face_parity.picture_write(frames.input, placement_square, &picture);

    try testing.expect(effects.active());
    try effects.open(&mode_square);
    defer effects.close();

    effects.recording_start(0);
    effects.update();

    const recording = try recording_run(effects, &frames);
    var taught: Hand.Gesture.Centroids = @splat(null);

    taught[0] = recording.centroid();
    effects.gestures_set(&taught);
    effects.recording_stop();
    effects.update();

    var delivered: []const u8 = frames.input;

    for (0..reaction_frames) |_| {
        delivered = try effects_frame(effects, frames.input, frames.output);
    }

    try testing.expect(effects.hand_open);
    try testing.expectEqual(@as(?u32, 0), effects.hand.gesture.custom);
    try testing.expect(effects.reactions.visible());
    try testing.expect(!std.mem.eql(u8, frames.input, delivered));
}

fn recording_run(effects: *Effects, frames: *const Frames) !Hand.Gesture.Recording {
    assert(effects.opened);
    assert(effects.recording_open);

    const seconds = Hand.Gesture.waiting_seconds + Hand.Gesture.recording_seconds;
    const frames_max: u32 = @intFromFloat(seconds * 15 + 2);

    for (0..frames_max) |_| {
        const delivered = try effects_frame(effects, frames.input, frames.output);

        try testing.expectEqualSlices(u8, frames.input, delivered);

        const recording = effects.recording_get() orelse return error.TestUnexpectedResult;

        switch (recording.state()) {
            .waiting, .recording => {},
            .done => return recording,
            .failed => return error.TestUnexpectedResult,
        }
    }

    return error.TestUnexpectedResult;
}

fn effects_frame(effects: *Effects, input: []const u8, output: []u8) ![]const u8 {
    assert(effects.opened);
    assert(input.len == output.len);

    try effects.submit(input, output);

    return effects.complete();
}

const mirror_mode: platform.interface.Mode = .{
    .format = .yuyv,
    .height = 72,
    .interval = .{ .denominator = 30, .numerator = 1 },
    .width = 96,
};

fn mirror_scene(frame: []u8, index: u32) void {
    assert(frame.len == @as(u64, mirror_mode.width) * mirror_mode.height * 2);
    assert(index < mirror_mode.width);

    const portrait = parity.refined.portrait;
    const width: u32 = mirror_mode.width;
    const plane = width * mirror_mode.height;

    assert(portrait.len == 3 * plane);

    for (0..mirror_mode.height) |row| {
        for (0..width) |column| {
            const source = row * width + (column + index) % width;
            const luma: u32 = 16 + @divFloor(@as(u32, portrait[plane + source]) * 219, 255);
            const offset = (row * width + column) * 2;
            const chroma = if (column % 2 == 0) portrait[2 * plane + source] else portrait[source];

            frame[offset] = @intCast(luma);
            frame[offset + 1] = 16 + @as(u8, @intCast(@divFloor(@as(u32, chroma) * 224, 255)));
        }
    }
}

fn mirror_effects(allocator: std.mem.Allocator, settings: *const Effects.Settings) !*Effects {
    assert(settings.background == .blur);
    assert(parity.model_path.len > 0);

    const effects = try allocator.create(Effects);
    errdefer allocator.destroy(effects);

    try effects.init(&.{
        .allocator = allocator,
        .depth_path = "",
        .face_path = face_parity.bundle_path,
        .gestures = &gestures_untaught,
        .gpu = false,
        .hair_and_clothes_path = "",
        .hand_path = hand_parity.bundle_path,
        .installed = .full,
        .io = testing.io,
        .model_path = parity.model_path,
        .portrait_path = "",
        .program = "",
        .settings = settings.*,
    });

    errdefer effects.deinit();

    try effects.open(&mirror_mode);

    return effects;
}

fn mirror_close(effects: *Effects, allocator: std.mem.Allocator) void {
    assert(effects.opened);
    assert(effects.session_open);

    effects.close();
    effects.deinit();
    allocator.destroy(effects);
}

test "turning mirror on resets the memory of earlier frames like a fresh session" {
    const allocator = testing.allocator;
    const bytes = @as(usize, mirror_mode.width) * mirror_mode.height * 2;
    const buffers = try allocator.alloc(u8, 4 * bytes);
    defer allocator.free(buffers);

    const input = buffers[0..bytes];
    const scratch = buffers[bytes..][0..bytes];
    var settings = Effects.settings_default;

    settings.mirror = false;

    const first = try mirror_effects(allocator, &settings);
    defer mirror_close(first, allocator);

    for (0..3) |index| {
        mirror_scene(input, @intCast(index));
        _ = try effects_frame(first, input, scratch);
    }

    settings.mirror = true;
    first.configure(&settings);
    first.update();
    mirror_scene(input, 3);

    const toggled = buffers[2 * bytes ..][0..bytes];

    @memcpy(toggled, try effects_frame(first, input, scratch));

    const second = try mirror_effects(allocator, &settings);
    defer mirror_close(second, allocator);

    const fresh = buffers[3 * bytes ..][0..bytes];

    @memcpy(fresh, try effects_frame(second, input, scratch));

    try testing.expectEqualSlices(u8, fresh, toggled);
}
