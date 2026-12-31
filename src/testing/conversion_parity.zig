const std = @import("std");

const engine = @import("../engine.zig");
const fixtures = @import("conversion_fixtures.zig");

const Allocator = std.mem.Allocator;
const Checkpoint = engine.Checkpoint;
const Conversion = engine.Conversion;
const Adapter = Conversion.Adapter;
const Conditioning = Conversion.Conditioning;
const Converter = Conversion.Converter;
const Decoder = Conversion.Decoder;
const Encoder = Conversion.Encoder;
const LogMel = Conversion.LogMel;
const Prenet = Conversion.Prenet;
const Quantizer = Conversion.Quantizer;
const Tokenizer = Conversion.Tokenizer;
const assert = std.debug.assert;
const testing = std.testing;

pub const Votes = struct {
    flips: u32,
    unexplained: u32,

    const zero: Votes = .{ .flips = 0, .unexplained = 0 };
};

pub const Report = struct {
    adapted: f32,
    codes: Votes,
    converted: f32,
    epsilons: Epsilons,
    kept: f32,
    latent: f32,
    pooled: f32,
    prenet: f32,
    projected: f32,
    streamed: Streamed,
    tokens: Votes,
};

pub const Epsilons = struct {
    direction: f64,
    pooled: f64,

    const zero: Epsilons = .{ .direction = 0, .pooled = 0 };
};

pub const Streamed = struct {
    codes: Votes,
    compared: u32,
    kept: f32,
    kept_flipped: f32,
    tokens: Votes,

    const zero: Streamed = .{
        .codes = .zero,
        .compared = 0,
        .kept = 0,
        .kept_flipped = 0,
        .tokens = .zero,
    };
};

pub const Conditioned = struct {
    context: f32,
    modulation: f32,
    speaker: f32,
    spectrogram: f32,
};

pub const conditioning_parts: u32 = 8;
pub const tolerance: f32 = 3e-4;

const Front = struct {
    log_mel: LogMel,
    mels: [LogMel.mels * LogMel.frames]f32,
    samples: [LogMel.samples_count]f32,
    workspace: LogMel.Workspace,
};

const Readout = struct {
    adapted: [Adapter.outputs * Adapter.frames]f32,
    converted: [Converter.outputs * Converter.frames]f32,
    kept: [4 * Decoder.kept_samples]f32,
    latent: [Encoder.channels * Encoder.frames]f32,
    pooled: [Tokenizer.tokens * Tokenizer.width]f64,
    prenet: [Prenet.outputs * Prenet.frames]f32,
    projected: [Quantizer.depth * Encoder.frames]f32,
    rows: [Quantizer.depth * Encoder.frames]f32,
    semantic: [Tokenizer.tokens * Tokenizer.width]f32,
    stream: [Tokenizer.frames * Tokenizer.width]f32,
};

const Pooled = struct {
    epsilon: f64,
    worst: f32,
};

const Choice = struct {
    expected: u32,
    margin: f32,
    token: u32,
};

const Table = struct {
    columns: u32,
    rows: []const f32,
};

const Run = struct {
    conversion: *const Conversion,
    front: *Front,
    index: u32,
    readout: *Readout,
    report: *Report,
};

const Model = struct {
    buffer: []u8,
    checkpoint: *Checkpoint,
    file: std.Io.File,

    fn open(allocator: Allocator) !Model {
        assert(Checkpoint.file_buffer_bytes_min > 0);
        assert(testing.allocator.vtable == allocator.vtable);

        const buffer = try allocator.alloc(u8, Checkpoint.file_buffer_bytes_min);
        errdefer allocator.free(buffer);

        const checkpoint = try allocator.create(Checkpoint);
        errdefer allocator.destroy(checkpoint);

        try checkpoint.init(allocator);
        errdefer checkpoint.deinit(allocator);

        const directory = std.Io.Dir.cwd();
        const file = try directory.openFile(testing.io, "models/xvc.pt", .{ .mode = .read_only });
        errdefer file.close(testing.io);

        try checkpoint.parse_file(file, testing.io, buffer);

        return .{ .buffer = buffer, .checkpoint = checkpoint, .file = file };
    }

    fn close(model: *const Model, allocator: Allocator) void {
        assert(model.buffer.len > 0);
        assert(model.checkpoint.tensor_count > 0);

        model.file.close(testing.io);
        model.checkpoint.deinit(allocator);
        allocator.destroy(model.checkpoint);
        allocator.free(model.buffer);
    }

    fn source(model: *const Model) Conversion.Source {
        assert(model.buffer.len > 0);
        assert(model.checkpoint.tensor_count > 0);

        return .{ .buffer = model.buffer, .checkpoint = model.checkpoint };
    }
};

pub const Loaded = struct {
    conversion: *Conversion,
    model: Model,
    result: *Conditioning.Result,

    pub fn open(allocator: Allocator) !Loaded {
        assert(fixtures.clip_samples >= Conditioning.samples_min);
        assert(testing.allocator.vtable == allocator.vtable);

        const model = try Model.open(allocator);
        errdefer model.close(allocator);

        const conversion = try allocator.create(Conversion);
        errdefer allocator.destroy(conversion);

        try conversion.init(allocator, model.source());
        errdefer conversion.deinit(allocator);

        const result = try allocator.create(Conditioning.Result);
        errdefer allocator.destroy(result);

        try conditioned_run(allocator, &model, result);
        conversion.emit(result.lengths.spectrogram_frames);

        return .{ .conversion = conversion, .model = model, .result = result };
    }

    pub fn close(loaded: *const Loaded, allocator: Allocator) void {
        assert(loaded.conversion.operations.count > 0);
        assert(loaded.result.lengths.spectrogram_frames > 0);

        allocator.destroy(loaded.result);
        loaded.conversion.deinit(allocator);
        allocator.destroy(loaded.conversion);
        loaded.model.close(allocator);
    }

    pub fn window_load(loaded: *const Loaded, comptime Executor: type, executor: *Executor) !void {
        assert(loaded.conversion.operations.count > 0);
        assert(fixtures.window_steps.len > 0);

        const conversion = loaded.conversion;
        const front = try testing.allocator.create(Front);
        defer testing.allocator.destroy(front);

        try conversion.clip_load(Executor, executor, loaded.result);

        front.log_mel.init();
        fixtures.window_fill(fixtures.window_steps[0], &front.samples);
        front.log_mel.compute(&front.samples, &front.workspace, &front.mels);

        try executor.write(conversion.regions.log_mel, &front.mels);
        try executor.write(conversion.regions.window, &front.samples);
    }

    pub fn step_run(
        loaded: *const Loaded,
        comptime Executor: type,
        executor: *Executor,
        step: u32,
    ) ![Decoder.kept_samples]f32 {
        assert(step < fixtures.steps_count);
        assert(loaded.conversion.operations.count > 0);

        const front = try testing.allocator.create(Front);
        defer testing.allocator.destroy(front);

        const readout = try testing.allocator.create(Readout);
        defer testing.allocator.destroy(readout);

        front.log_mel.init();
        fixtures.window_fill(step, &front.samples);
        front.log_mel.compute(&front.samples, &front.workspace, &front.mels);

        const conversion = loaded.conversion;

        try executor.write(conversion.regions.log_mel, &front.mels);
        try executor.write(conversion.regions.window, &front.samples);
        try executor.run(conversion.operations.slice());
        try executor.read(conversion.decoder.layout.output, &readout.kept);

        const result = readout.kept[0..Decoder.kept_samples].*;

        assert(std.math.isFinite(result[0]));

        return result;
    }
};

pub fn check(comptime Executor: type, executor_options: Executor.Options) !Report {
    assert(executor_options.parts >= 1);
    assert(tolerance > 0);

    const allocator = testing.allocator;
    const loaded = try Loaded.open(allocator);
    defer loaded.close(allocator);

    const executor = try allocator.create(Executor);
    defer allocator.destroy(executor);

    try executor.init(allocator, loaded.conversion.executable(), executor_options);
    defer executor.deinit(allocator);

    try loaded.conversion.clip_load(Executor, executor, loaded.result);

    return windows_run(Executor, executor, loaded.conversion);
}

fn conditioned_run(allocator: Allocator, model: *const Model, result: *Conditioning.Result) !void {
    assert(model.buffer.len > 0);
    assert(fixtures.clip_samples >= Conditioning.samples_min);

    const conditioning = try allocator.create(Conditioning);
    defer allocator.destroy(conditioning);

    try conditioning.init(allocator, model.source());
    defer conditioning.deinit(allocator);

    const clip = try allocator.alloc(f64, fixtures.clip_samples);
    defer allocator.free(clip);

    for (clip, 0..) |*sample, index| sample.* = fixtures.clip_sample(@intCast(index));

    conditioning.emit(fixtures.clip_samples);

    const host = try allocator.create(engine.Host);
    defer allocator.destroy(host);

    const options: engine.Host.Options = .{ .io = testing.io, .parts = conditioning_parts };

    try host.init(allocator, conditioning.executable(), options);
    defer host.deinit(allocator);

    const workspace = try allocator.create(Conditioning.Workspace);
    defer allocator.destroy(workspace);

    try conditioning.run(engine.Host, host, clip, workspace, result);
}

pub fn conditioning_check() !Conditioned {
    assert(fixtures.clip_samples >= Conditioning.samples_min);
    assert(conditioning_parts >= 1);

    const allocator = testing.allocator;
    const model = try Model.open(allocator);
    defer model.close(allocator);

    const result = try allocator.create(Conditioning.Result);
    defer allocator.destroy(result);

    try conditioned_run(allocator, &model, result);

    return conditioned_compare(allocator, result);
}

fn conditioned_compare(allocator: Allocator, result: *const Conditioning.Result) !Conditioned {
    assert(result.lengths.spectrogram_frames > 0);
    assert(result.lengths.spectrogram_frames <= Conditioning.Context.frames_max);

    const frames = result.lengths.spectrogram_frames;
    const width = Conditioning.Context.width;
    const spectrogram = result.spectrogram[0 .. Conditioning.MelSpectrogram.mels * frames];

    const initial = try allocator.alloc(f32, width * frames);
    defer allocator.free(initial);

    for (0..frames) |frame| {
        for (0..width) |channel| {
            initial[frame * width + channel] = result.context[channel * frames + frame];
        }
    }

    return .{
        .context = sampled_error(initial, fixtures.clip(.initial)),
        .modulation = sampled_error(&result.modulation, fixtures.clip(.modulation)),
        .speaker = sampled_error(&result.speaker, fixtures.clip(.speaker)),
        .spectrogram = sampled_error(spectrogram, fixtures.clip(.condition)),
    };
}

pub fn conditioned_expect(conditioned: Conditioned) !void {
    assert(tolerance > 0);
    assert(tolerance < 1);

    try testing.expect(conditioned.context <= tolerance);
    try testing.expect(conditioned.modulation <= tolerance);
    try testing.expect(conditioned.speaker <= tolerance);
    try testing.expect(conditioned.spectrogram <= tolerance);
}

fn windows_run(
    comptime Executor: type,
    executor: *Executor,
    conversion: *const Conversion,
) !Report {
    assert(conversion.operations.count > 0);
    assert(conversion.regions.log_mel.size() == LogMel.mels * LogMel.frames);

    const allocator = testing.allocator;
    const front = try allocator.create(Front);
    defer allocator.destroy(front);

    const readout = try allocator.create(Readout);
    defer allocator.destroy(readout);

    var report: Report = .{
        .adapted = 0,
        .codes = .zero,
        .converted = 0,
        .epsilons = .zero,
        .kept = 0,
        .latent = 0,
        .pooled = 0,
        .prenet = 0,
        .projected = 0,
        .streamed = .zero,
        .tokens = .zero,
    };

    front.log_mel.init();

    for (fixtures.window_steps, 0..) |step, index| {
        fixtures.window_fill(step, &front.samples);

        const run: Run = .{
            .conversion = conversion,
            .front = front,
            .index = @intCast(index),
            .readout = readout,
            .report = &report,
        };

        try semantic_check(Executor, executor, &run);
        try acoustic_check(Executor, executor, &run);
        try prenet_check(Executor, executor, &run);
        try converter_check(Executor, executor, &run);
        try decoder_check(Executor, executor, &run);
    }

    const streaming: Run = .{
        .conversion = conversion,
        .front = front,
        .index = 0,
        .readout = readout,
        .report = &report,
    };

    for (0..fixtures.steps_count) |step| {
        try step_check(Executor, executor, &streaming, @intCast(step));
    }

    return report;
}

fn step_check(comptime Executor: type, executor: *Executor, run: *const Run, step: u32) !void {
    assert(step < fixtures.steps_count);
    assert(run.conversion.operations.count > 0);

    const conversion = run.conversion;
    const front = run.front;

    fixtures.window_fill(step, &front.samples);
    front.log_mel.compute(&front.samples, &front.workspace, &front.mels);

    try executor.write(conversion.regions.log_mel, &front.mels);
    try executor.write(conversion.regions.window, &front.samples);
    try executor.run(conversion.operations.slice());

    const readout = run.readout;

    try executor.read(conversion.tokenizer.layout.semantic, &readout.semantic);
    try executor.read(conversion.quantizer.layout.rows, &readout.rows);
    try executor.read(conversion.decoder.layout.output, &readout.kept);

    const flips = try step_vote(run, step);
    const kept = kept_error(readout.kept[0..Decoder.kept_samples], fixtures.step(.kept, step));
    const streamed = &run.report.streamed;

    if (flips > 0) {
        streamed.kept_flipped = @max(streamed.kept_flipped, kept);
    } else {
        streamed.kept = @max(streamed.kept, kept);
        streamed.compared += 1;
    }
}

fn step_vote(run: *const Run, step: u32) !u32 {
    assert(step < fixtures.steps_count);
    assert(run.report.epsilons.pooled >= 0);

    const conversion = run.conversion;
    const streamed = &run.report.streamed;
    const tokens = token_table(conversion);
    const rows: Table = .{ .columns = Quantizer.depth, .rows = quantizer_rows(conversion) };
    var flips: u32 = 0;

    for (0..Tokenizer.tokens) |column| {
        const at: u32 = @intCast(column);

        const values: Strided = .{
            .column = at,
            .count = Tokenizer.tokens,
            .values = &run.readout.semantic,
        };

        const token = chosen_find(&tokens, &values) orelse return error.TestUnexpectedResult;
        const expected: u32 = @intFromFloat(fixtures.step(.tokens, step).at(at));

        if (token == expected) continue;

        const choice: Choice = .{
            .expected = expected,
            .margin = fixtures.step(.token_margins, step).at(at),
            .token = token,
        };

        const bound = 2 * run.report.epsilons.pooled * rows_distance(&tokens, choice);

        flips += 1;
        streamed.tokens.flips += 1;

        if (choice.margin > bound) streamed.tokens.unexplained += 1;
    }

    for (0..Encoder.frames) |column| {
        const at: u32 = @intCast(column);

        const values: Strided = .{
            .column = at,
            .count = Encoder.frames,
            .values = &run.readout.rows,
        };

        const code = chosen_find(&rows, &values) orelse return error.TestUnexpectedResult;
        const expected: u32 = @intFromFloat(fixtures.step(.codes, step).at(at));

        if (code == expected) continue;

        const choice: Choice = .{
            .expected = expected,
            .margin = fixtures.step(.code_margins, step).at(at),
            .token = code,
        };

        const bound = 2 * run.report.epsilons.direction * normalized_distance(conversion, choice);

        flips += 1;
        streamed.codes.flips += 1;

        if (choice.margin > bound) streamed.codes.unexplained += 1;
    }

    assert(flips <= Tokenizer.tokens + Encoder.frames);

    return flips;
}

fn span_run(
    comptime Executor: type,
    executor: *Executor,
    operations: []const engine.program.Operation,
    span: Conversion.Span,
) !void {
    assert(span.count > 0);
    assert(span.first + span.count <= operations.len);

    try executor.run(operations[span.first..][0..span.count]);
}

fn semantic_check(comptime Executor: type, executor: *Executor, run: *const Run) !void {
    assert(run.index < fixtures.window_steps.len);
    assert(run.conversion.spans.tokenizer.count > 0);

    const conversion = run.conversion;
    const operations = conversion.operations.slice();
    const readout = run.readout;
    const front = run.front;

    front.log_mel.compute(&front.samples, &front.workspace, &front.mels);

    try executor.write(conversion.regions.log_mel, &front.mels);
    try span_run(Executor, executor, operations, conversion.spans.tokenizer);
    try executor.read(conversion.tokenizer.layout.stream, &readout.stream);
    try executor.read(conversion.tokenizer.layout.semantic, &readout.semantic);

    const pooled = pooled_compare(readout, run.index);

    run.report.pooled = @max(run.report.pooled, pooled.worst);
    run.report.epsilons.pooled = @max(run.report.epsilons.pooled, pooled.epsilon);

    const flips = try tokens_vote(run, pooled.epsilon);

    if (flips > 0) try tokens_force(Executor, executor, run);

    try span_run(Executor, executor, operations, conversion.spans.adapter);
    try executor.read(conversion.adapter.layout.output, &readout.adapted);

    const adapted = sampled_error(&readout.adapted, fixtures.window(.adapted, run.index));

    run.report.adapted = @max(run.report.adapted, adapted);
}

fn acoustic_check(comptime Executor: type, executor: *Executor, run: *const Run) !void {
    assert(run.index < fixtures.window_steps.len);
    assert(run.conversion.spans.encoder.count > 0);

    const conversion = run.conversion;
    const operations = conversion.operations.slice();
    const readout = run.readout;
    const index = run.index;

    try executor.write(conversion.regions.window, &run.front.samples);
    try span_run(Executor, executor, operations, conversion.spans.encoder);
    try executor.read(conversion.encoder.layout.output, &readout.latent);

    const latent = sampled_error(&readout.latent, fixtures.window(.latent, index));

    run.report.latent = @max(run.report.latent, latent);

    try span_run(Executor, executor, operations, conversion.spans.quantizer);
    try executor.read(conversion.quantizer.layout.projected, &readout.projected);
    try executor.read(conversion.quantizer.layout.rows, &readout.rows);

    const projected = sampled_error(&readout.projected, fixtures.window(.projected, index));
    const reference = fixtures.window(.projected, index);

    run.report.projected = @max(run.report.projected, projected);

    for (0..Encoder.frames) |column| {
        const direction = direction_error(&readout.projected, reference, @intCast(column));

        run.report.epsilons.direction = @max(run.report.epsilons.direction, direction);
    }

    const flips = try codes_vote(run);

    if (flips > 0) try codes_force(Executor, executor, run);

    try span_run(Executor, executor, operations, conversion.spans.dequantizer);
}

fn tokens_force(comptime Executor: type, executor: *Executor, run: *const Run) !void {
    assert(run.index < fixtures.window_steps.len);
    assert(run.readout.semantic.len == Tokenizer.width * Tokenizer.tokens);

    const table = token_table(run.conversion);
    const expected = fixtures.window(.tokens, run.index);
    const semantic = &run.readout.semantic;

    for (0..Tokenizer.tokens) |column| {
        const token: u32 = @intFromFloat(expected.at(@intCast(column)));
        const row = table.rows[token * table.columns ..][0..table.columns];

        for (row, 0..) |value, channel| semantic[channel * Tokenizer.tokens + column] = value;
    }

    try executor.write(run.conversion.tokenizer.layout.semantic, semantic);
}

fn codes_force(comptime Executor: type, executor: *Executor, run: *const Run) !void {
    assert(run.index < fixtures.window_steps.len);
    assert(run.readout.rows.len == Quantizer.depth * Encoder.frames);

    const rows = quantizer_rows(run.conversion);
    const expected = fixtures.window(.codes, run.index);
    const gathered = &run.readout.rows;

    for (0..Encoder.frames) |column| {
        const code: u32 = @intFromFloat(expected.at(@intCast(column)));
        const row = rows[code * Quantizer.depth ..][0..Quantizer.depth];

        for (row, 0..) |value, channel| gathered[channel * Encoder.frames + column] = value;
    }

    try executor.write(run.conversion.quantizer.layout.rows, gathered);
}

fn prenet_check(comptime Executor: type, executor: *Executor, run: *const Run) !void {
    assert(run.index < fixtures.window_steps.len);
    assert(run.conversion.spans.prenet.count > 0);

    const conversion = run.conversion;
    const operations = conversion.operations.slice();
    const readout = run.readout;

    try span_run(Executor, executor, operations, conversion.spans.prenet);
    try executor.read(conversion.prenet.layout.output, &readout.prenet);

    const prenet = sampled_error(&readout.prenet, fixtures.window(.prenet, run.index));

    run.report.prenet = @max(run.report.prenet, prenet);
}

fn converter_check(comptime Executor: type, executor: *Executor, run: *const Run) !void {
    assert(run.index < fixtures.window_steps.len);
    assert(run.conversion.spans.converter.count > 0);

    const conversion = run.conversion;
    const operations = conversion.operations.slice();
    const readout = run.readout;

    try span_run(Executor, executor, operations, conversion.spans.converter);
    try executor.read(conversion.converter.layout.output, &readout.converted);

    const converted = sampled_error(&readout.converted, fixtures.window(.converted, run.index));

    run.report.converted = @max(run.report.converted, converted);
}

fn decoder_check(comptime Executor: type, executor: *Executor, run: *const Run) !void {
    assert(run.index < fixtures.window_steps.len);
    assert(run.conversion.spans.decoder.count > 0);

    const conversion = run.conversion;
    const operations = conversion.operations.slice();
    const readout = run.readout;

    try span_run(Executor, executor, operations, conversion.spans.decoder);
    try executor.read(conversion.decoder.layout.output, &readout.kept);

    const reference = fixtures.window(.kept, run.index);
    const kept = kept_error(readout.kept[0..Decoder.kept_samples], reference);

    run.report.kept = @max(run.report.kept, kept);
}

fn tokens_vote(run: *const Run, epsilon: f64) !u32 {
    assert(epsilon >= 0);
    assert(run.report.tokens.flips >= run.report.tokens.unexplained);

    const conversion = run.conversion;
    const expected = fixtures.window(.tokens, run.index);
    const margins = fixtures.window(.token_margins, run.index);
    const table = token_table(conversion);
    const votes = &run.report.tokens;
    var flips: u32 = 0;

    for (0..Tokenizer.tokens) |column| {
        const at: u32 = @intCast(column);

        const values: Strided = .{
            .column = at,
            .count = Tokenizer.tokens,
            .values = &run.readout.semantic,
        };

        const token = chosen_find(&table, &values) orelse return error.TestUnexpectedResult;

        const choice: Choice = .{
            .expected = @intFromFloat(expected.at(at)),
            .margin = margins.at(at),
            .token = token,
        };

        if (choice.token == choice.expected) continue;

        flips += 1;
        votes.flips += 1;

        const distance = rows_distance(&table, choice);

        if (choice.margin > 2 * epsilon * distance) votes.unexplained += 1;
    }

    assert(flips <= Tokenizer.tokens);

    return flips;
}

fn codes_vote(run: *const Run) !u32 {
    assert(run.report.codes.flips >= run.report.codes.unexplained);
    assert(run.index < fixtures.window_steps.len);

    const conversion = run.conversion;
    const expected = fixtures.window(.codes, run.index);
    const margins = fixtures.window(.code_margins, run.index);
    const reference = fixtures.window(.projected, run.index);
    const raw: Table = .{ .columns = Quantizer.depth, .rows = quantizer_rows(conversion) };
    const votes = &run.report.codes;
    var flips: u32 = 0;

    for (0..Encoder.frames) |column| {
        const at: u32 = @intCast(column);

        const values: Strided = .{
            .column = at,
            .count = Encoder.frames,
            .values = &run.readout.rows,
        };

        const code = chosen_find(&raw, &values) orelse return error.TestUnexpectedResult;

        const choice: Choice = .{
            .expected = @intFromFloat(expected.at(at)),
            .margin = margins.at(at),
            .token = code,
        };

        if (choice.token == choice.expected) continue;

        flips += 1;
        votes.flips += 1;

        const epsilon = direction_error(&run.readout.projected, reference, at);
        const distance = normalized_distance(conversion, choice);

        if (choice.margin > 2 * epsilon * distance) votes.unexplained += 1;
    }

    assert(flips <= Encoder.frames);

    return flips;
}

const Strided = struct {
    column: u32,
    count: u32,
    values: []const f32,

    fn at(strided: *const Strided, channel: u32) f32 {
        assert(strided.column < strided.count);
        assert(channel * strided.count + strided.column < strided.values.len);

        return strided.values[channel * strided.count + strided.column];
    }
};

fn pooled_compare(readout: *Readout, index: u32) Pooled {
    assert(index < fixtures.window_steps.len);
    assert(readout.pooled.len == Tokenizer.tokens * Tokenizer.width);

    for (0..Tokenizer.tokens) |token| {
        for (0..Tokenizer.width) |channel| {
            const values = readout.stream[channel * Tokenizer.frames + token * Tokenizer.pool ..];
            var sum: f64 = 0;

            for (values[0..Tokenizer.pool]) |value| sum += value;

            readout.pooled[token * Tokenizer.width + channel] = sum / Tokenizer.pool;
        }
    }

    const expected = fixtures.window(.pooled, index);
    var range: f64 = 0;
    var epsilon: f64 = 0;

    for (0..expected.values.len) |sample| range = @max(range, @abs(expected.at(@intCast(sample))));

    for (0..expected.values.len) |sample| {
        const want: f64 = expected.at(@intCast(sample));
        const actual = readout.pooled[sample * expected.stride];

        epsilon = @max(epsilon, @abs(actual - want));
    }

    const worst: f32 = @floatCast(epsilon / @max(range, 1e-6));
    const result: Pooled = .{ .epsilon = epsilon, .worst = worst };

    assert(result.worst >= 0);

    return result;
}

fn kept_error(actual: []const f32, expected: fixtures.Sampled) f32 {
    assert(actual.len == expected.size);
    assert(expected.stride == 1);

    var worst: f32 = 0;

    for (actual, 0..) |value, sample| {
        worst = @max(worst, @abs(value - expected.at(@intCast(sample))));
    }

    const result = worst / kept_range();

    assert(result >= 0);

    return result;
}

pub fn kept_difference(actual: []const f32, expected: *const [Decoder.kept_samples]f32) f32 {
    assert(actual.len == expected.len);
    assert(std.math.isFinite(expected[0]));

    var worst: f32 = 0;

    for (actual, expected) |value, reference| worst = @max(worst, @abs(value - reference));

    const result = worst / kept_range();

    assert(result >= 0);

    return result;
}

fn kept_range() f32 {
    assert(fixtures.steps_count > 0);
    assert(Decoder.kept_samples > 0);

    var range: f32 = 0;

    for (0..fixtures.steps_count) |step| {
        const reference = fixtures.step(.kept, @intCast(step));

        for (0..reference.values.len) |sample| {
            range = @max(range, @abs(reference.at(@intCast(sample))));
        }
    }

    const result = @max(range, 1e-6);

    assert(result > 0);

    return result;
}

fn sampled_error(actual: []const f32, expected: fixtures.Sampled) f32 {
    assert(actual.len == expected.size);
    assert(expected.values.len > 0);

    var range: f32 = 0;
    var worst: f32 = 0;

    for (0..expected.values.len) |sample| range = @max(range, @abs(expected.at(@intCast(sample))));

    for (0..expected.values.len) |sample| {
        const want = expected.at(@intCast(sample));

        worst = @max(worst, @abs(actual[sample * expected.stride] - want));
    }

    const result = worst / @max(range, 1e-6);

    assert(result >= 0);

    return result;
}

fn chosen_find(table: *const Table, strided: *const Strided) ?u32 {
    assert(table.columns > 0);
    assert(table.rows.len % table.columns == 0);
    assert(strided.column < strided.count);

    const entries = @divExact(table.rows.len, table.columns);
    var chosen: ?u32 = null;

    for (0..entries) |entry| {
        const row = table.rows[entry * table.columns ..][0..table.columns];
        var equal = true;

        for (row, 0..) |want, channel| {
            const actual = strided.at(@intCast(channel));

            if (actual != want) {
                equal = false;
                break;
            }
        }

        if (equal) {
            chosen = @intCast(entry);
            break;
        }
    }

    if (chosen) |found| assert(found < entries);

    return chosen;
}

fn rows_distance(table: *const Table, choice: Choice) f64 {
    assert(choice.token != choice.expected);
    assert(table.columns > 0);

    const chosen = table.rows[choice.token * table.columns ..][0..table.columns];
    const expected = table.rows[choice.expected * table.columns ..][0..table.columns];
    var distance: f64 = 0;

    for (chosen, expected) |left, right| distance += @abs(@as(f64, left) - right);

    assert(std.math.isFinite(distance));

    return distance;
}

fn normalized_distance(conversion: *const Conversion, choice: Choice) f64 {
    assert(choice.token != choice.expected);
    assert(choice.token < Quantizer.entries);

    const first = conversion.quantizer.scores;
    const scores = conversion.weights[first..][0 .. Quantizer.depth * Quantizer.entries];
    var distance: f64 = 0;

    for (0..Quantizer.depth) |channel| {
        const chosen: f64 = scores[channel * Quantizer.entries + choice.token];
        const expected: f64 = scores[channel * Quantizer.entries + choice.expected];

        distance += @abs(chosen - expected);
    }

    assert(std.math.isFinite(distance));

    return distance;
}

fn direction_error(projected: []const f32, reference: fixtures.Sampled, column: u32) f64 {
    assert(projected.len == Quantizer.depth * Encoder.frames);
    assert(reference.stride == 1);
    assert(column < Encoder.frames);

    var actual_norm: f64 = 0;
    var expected_norm: f64 = 0;

    for (0..Quantizer.depth) |channel| {
        const place: u32 = @intCast(channel * Encoder.frames + column);
        const actual: f64 = projected[place];
        const expected: f64 = reference.at(place);

        actual_norm += actual * actual;
        expected_norm += expected * expected;
    }

    var worst: f64 = 0;

    for (0..Quantizer.depth) |channel| {
        const place: u32 = @intCast(channel * Encoder.frames + column);
        const actual = projected[place] / @max(@sqrt(actual_norm), 1e-12);
        const expected = reference.at(place) / @max(@sqrt(expected_norm), 1e-12);

        worst = @max(worst, @abs(actual - expected));
    }

    assert(worst <= 2);

    return worst;
}

fn token_table(conversion: *const Conversion) Table {
    assert(conversion.weights.len > 0);
    assert(conversion.tokenizer.codebook.table > 0);

    const first = conversion.tokenizer.codebook.table;

    return .{
        .columns = Tokenizer.width,
        .rows = conversion.weights[first..][0 .. Tokenizer.entries * Tokenizer.width],
    };
}

fn quantizer_rows(conversion: *const Conversion) []const f32 {
    assert(conversion.weights.len > 0);
    assert(conversion.quantizer.table > 0);

    const first = conversion.quantizer.table;

    return conversion.weights[first..][0 .. Quantizer.entries * Quantizer.depth];
}

pub fn expect_within(report: *const Report) !void {
    assert(report.tokens.flips >= report.tokens.unexplained);
    assert(report.codes.flips >= report.codes.unexplained);

    try testing.expect(report.pooled <= tolerance);
    try testing.expect(report.adapted <= tolerance);
    try testing.expect(report.latent <= tolerance);
    try testing.expect(report.projected <= tolerance);
    try testing.expect(report.prenet <= tolerance);
    try testing.expect(report.converted <= tolerance);
    try testing.expect(report.kept <= tolerance);
    try testing.expect(report.streamed.kept <= tolerance);
    try testing.expect(report.streamed.compared > 0);
    try testing.expectEqual(@as(u32, 0), report.streamed.tokens.unexplained);
    try testing.expectEqual(@as(u32, 0), report.streamed.codes.unexplained);
    try testing.expectEqual(@as(u32, 0), report.tokens.unexplained);
    try testing.expectEqual(@as(u32, 0), report.codes.unexplained);
}
