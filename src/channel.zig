const std = @import("std");

const bounded = @import("bounded");

const settings_module = @import("settings.zig");
const snapshot_module = @import("snapshot.zig");

const assert = std.debug.assert;

const Choice = snapshot_module.Choice;
const DefaultDevice = snapshot_module.DefaultDevice;
const GestureRecord = snapshot_module.GestureRecord;
const Snapshot = snapshot_module.Snapshot;

pub const FromWindow = union(enum) {
    choice: Choice,
    chooser_failed,
    clip_folder: settings_module.Path,
    clip_import: settings_module.Path,
    collapsed: u8,
    default_device: DefaultDevice,
    folder_failed,
    geometry: Geometry,
    gesture_record: GestureRecord,
    model_cancel,
    model_install: u8,
    model_remove: u8,
    monitor: u8,
    preview: u8,
    react: u8,
};

pub const ToWindow = union(enum) {
    close,
    raise: Token,
    snapshot: Snapshot,
    start: Start,
};

pub const Geometry = struct {
    height: u32,
    left: i32,
    top: i32,
    width: u32,
};

pub const Start = struct {
    appearance: settings_module.Appearance,
    collapsed: u8,
    geometry: ?Geometry,
    preview_descriptor: u64,
    preview_hidden: bool,
    preview_size: u64,
    token: Token,
};

pub const ReceiveError = std.Io.Reader.Error || error{MessageMalformed};

pub const Token = bounded.BufferType(token_bytes_max);

const Header = extern struct {
    kind: u32,
    size: u32,
};

pub const token_bytes_max: u32 = 256;
pub const window_argument = "--window";

comptime {
    assert(@sizeOf(Header) == 8);
    assert(@sizeOf(ToWindow) <= 32 * 1024);
    assert(@sizeOf(FromWindow) <= 4 * 1024);
}

pub fn receive(
    comptime Payload: type,
    reader: *std.Io.Reader,
    message: *Payload,
) ReceiveError!void {
    comptime assert(@typeInfo(Payload) == .@"union");

    var header: Header = undefined;

    try reader.readSliceAll(std.mem.asBytes(&header));

    const kind = std.enums.fromInt(std.meta.Tag(Payload), header.kind) orelse {
        return error.MessageMalformed;
    };

    switch (kind) {
        inline else => |tag| try receive_body(Payload, tag, reader, message, header.size),
    }

    assert(std.meta.activeTag(message.*) == kind);
}

fn receive_body(
    comptime Payload: type,
    comptime tag: std.meta.Tag(Payload),
    reader: *std.Io.Reader,
    message: *Payload,
    size: u32,
) ReceiveError!void {
    comptime assert(@hasField(Payload, @tagName(tag)));

    const name = @tagName(tag);

    if (size != @sizeOf(@FieldType(Payload, name))) return error.MessageMalformed;

    message.* = @unionInit(Payload, name, undefined);

    try reader.readSliceAll(std.mem.asBytes(&@field(message.*, name)));
}

pub fn send(
    comptime Payload: type,
    writer: *std.Io.Writer,
    message: *const Payload,
) std.Io.Writer.Error!void {
    comptime assert(@typeInfo(Payload) == .@"union");

    switch (message.*) {
        inline else => |*body, tag| try send_body(Payload, tag, writer, body),
    }
}

fn send_body(
    comptime Payload: type,
    comptime tag: std.meta.Tag(Payload),
    writer: *std.Io.Writer,
    body: *const @FieldType(Payload, @tagName(tag)),
) std.Io.Writer.Error!void {
    comptime assert(@hasField(Payload, @tagName(tag)));

    const header: Header = .{
        .kind = @backingInt(tag),
        .size = @sizeOf(@TypeOf(body.*)),
    };

    assert(header.kind == @backingInt(tag));

    try writer.writeAll(std.mem.asBytes(&header));
    try writer.writeAll(std.mem.asBytes(body));
    try writer.flush();
}

const testing = std.testing;

fn round_trip(comptime Payload: type, message: *const Payload, received: *Payload) !void {
    var buffer: [@sizeOf(Payload) + @sizeOf(Header)]u8 = undefined;
    var writer: std.Io.Writer = .fixed(&buffer);

    try send(Payload, &writer, message);

    var reader: std.Io.Reader = .fixed(writer.buffered());

    try receive(Payload, &reader, received);
    try testing.expectEqual(@as(usize, 0), reader.bufferedLen());
}

test "a snapshot and a choice cross the channel unchanged" {
    var snapshot: Snapshot = .initial;

    snapshot.generation = 41;
    snapshot.camera_count = 1;

    try snapshot.cameras[0].set("Anker PowerConf C200");

    const message: ToWindow = .{ .snapshot = snapshot };

    var received: ToWindow = undefined;

    try round_trip(ToWindow, &message, &received);
    try testing.expectEqual(@as(u64, 41), received.snapshot.generation);
    try testing.expectEqualStrings("Anker PowerConf C200", received.snapshot.cameras[0].slice());

    const choice: FromWindow = .{ .choice = .{ .blur = 35 } };

    var answer: FromWindow = undefined;

    try round_trip(FromWindow, &choice, &answer);
    try testing.expectEqual(@as(u32, 35), answer.choice.blur);

    const collapsed: FromWindow = .{ .collapsed = 0b10101 };

    try round_trip(FromWindow, &collapsed, &answer);
    try testing.expectEqual(@as(u8, 0b10101), answer.collapsed);

    const react: FromWindow = .{ .react = 7 };

    try round_trip(FromWindow, &react, &answer);
    try testing.expectEqual(@as(u8, 7), answer.react);

    const close: ToWindow = .close;

    try round_trip(ToWindow, &close, &received);
    try testing.expect(received == .close);
}

test "the default devices rigby holds and a request to change them cross the channel" {
    var snapshot: Snapshot = .initial;

    snapshot.defaults = .{ .microphone = true, .speaker = false };

    const message: ToWindow = .{ .snapshot = snapshot };
    const request: FromWindow = .{ .default_device = .{ .on = 1, .route = 1 } };

    var received: ToWindow = undefined;
    var answer: FromWindow = undefined;

    try round_trip(ToWindow, &message, &received);
    try testing.expect(received.snapshot.defaults.microphone);
    try testing.expect(!received.snapshot.defaults.speaker);
    try round_trip(FromWindow, &request, &answer);
    try testing.expectEqual(@as(u8, 1), answer.default_device.on);
    try testing.expectEqual(@as(u8, 1), answer.default_device.route);
}

test "the model states and a request to install, remove, or cancel cross the channel" {
    var snapshot: Snapshot = .initial;

    snapshot.models.set(.face, .installing);
    snapshot.model_progress = 625;

    const message: ToWindow = .{ .snapshot = snapshot };

    var received: ToWindow = undefined;
    var answer: FromWindow = undefined;

    try round_trip(ToWindow, &message, &received);
    try testing.expectEqual(.installing, received.snapshot.models.get(.face));
    try testing.expectEqual(.absent, received.snapshot.models.get(.background));
    try testing.expectEqual(@as(u16, 625), received.snapshot.model_progress);

    const requests = [_]FromWindow{
        .{ .model_install = 2 },
        .{ .model_remove = 0 },
        .model_cancel,
    };

    for (&requests) |*request| {
        try round_trip(FromWindow, request, &answer);
        try testing.expectEqual(std.meta.activeTag(request.*), std.meta.activeTag(answer));
    }
}

test "the taught gestures, a recording, and a request to record one cross the channel" {
    var snapshot: Snapshot = .initial;

    snapshot.gestures_taught = .{ true, false, true };
    snapshot.recording = .{ .progress_permille = 400, .slot = 2, .state = .recording };

    const message: ToWindow = .{ .snapshot = snapshot };
    const request: FromWindow = .{ .gesture_record = .{ .on = 1, .slot = 2 } };

    var received: ToWindow = undefined;
    var answer: FromWindow = undefined;

    try round_trip(ToWindow, &message, &received);
    try testing.expectEqual(snapshot.gestures_taught, received.snapshot.gestures_taught);
    try testing.expectEqual(snapshot.recording, received.snapshot.recording);
    try round_trip(FromWindow, &request, &answer);
    try testing.expectEqual(request.gesture_record, answer.gesture_record);
}

test "a frame with an unknown kind or the wrong size is refused, and a cut frame ends the stream" {
    var received: FromWindow = undefined;

    const unknown: Header = .{ .kind = 99, .size = 8 };
    var reader: std.Io.Reader = .fixed(std.mem.asBytes(&unknown));

    try testing.expectError(error.MessageMalformed, receive(FromWindow, &reader, &received));

    const tag: u32 = @backingInt(std.meta.Tag(FromWindow).geometry);
    const wrong: Header = .{ .kind = tag, .size = 4 };

    reader = .fixed(std.mem.asBytes(&wrong));

    try testing.expectError(error.MessageMalformed, receive(FromWindow, &reader, &received));

    const cut: Header = .{ .kind = tag, .size = @sizeOf(Geometry) };

    reader = .fixed(std.mem.asBytes(&cut));

    try testing.expectError(error.EndOfStream, receive(FromWindow, &reader, &received));
}
