const std = @import("std");

const reincarnation = @import("reincarnation");

const assert = std.debug.assert;

const FakeTransport = @This();

body: []const u8,
cut: ?u32,
failure: ?reincarnation.FetchError,
requests: u32,

pub const chunk_bytes: u32 = 1000;

pub fn of(body: []const u8) FakeTransport {
    assert(body.len > 0);
    assert(body.len <= std.math.maxInt(u32));

    return .{ .body = body, .cut = null, .failure = null, .requests = 0 };
}

pub fn fetch(
    transport: *FakeTransport,
    request: *const reincarnation.Request,
    sink: *std.Io.Writer,
    response: *reincarnation.Response,
) reincarnation.FetchError!void {
    assert(request.url.len > 0);
    assert(request.bytes_max > 0);

    transport.requests += 1;
    response.* = .empty;

    if (transport.failure) |failure| return failure;
    if (transport.body.len > request.bytes_max) return error.ResponseTooLarge;

    response.status = 200;

    if (transport.cut) |cut| assert(cut < transport.body.len);

    const length: u32 = transport.cut orelse @intCast(transport.body.len);
    var offset: u32 = 0;

    while (offset < length) {
        const end = @min(offset + chunk_bytes, length);

        try sink.writeAll(transport.body[offset..end]);

        offset = end;
    }

    if (transport.cut != null) return error.ConnectionFailed;

    assert(offset == transport.body.len);
}
