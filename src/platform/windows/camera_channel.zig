const std = @import("std");

const com = @import("com.zig");
const frame_mailbox = @import("../../frame_mailbox.zig");
const global = @import("global.zig");
const interface = @import("../interface.zig");
const media = @import("media.zig");
const MediaLibrary = @import("media_library.zig");

const assert = std.debug.assert;
const guid = com.guid;

const Format = frame_mailbox.Format;
const Interval = interface.Interval;

pub const Channel = struct {
    id: u64,

    pub fn name(channel: Channel, object: Object, buffer: *Name) [:0]const u16 {
        assert(channel.id > 0);

        var bytes: [name_length_max]u8 = undefined;
        const values = .{ channel.id, object };

        const text = std.mem.print(&bytes, prefix ++ "{x:0>16}-{t}", values) catch |err| {
            switch (err) {
                error.NoSpaceLeft => unreachable,
            }
        };

        for (text, buffer[0..text.len]) |byte, *unit| unit.* = byte;

        buffer[text.len] = 0;

        assert(text.len > prefix.len);

        return buffer[0..text.len :0];
    }
};

pub const Object = enum {
    frame,
    picture,
    state,
};

pub const Parameters = struct {
    channel: ?Channel,
    format: Format,
    interval: Interval,

    pub const fallback: Parameters = .{
        .channel = null,
        .format = .{ .height = 720, .width = 1280 },
        .interval = .{ .denominator = 30, .numerator = 1 },
    };

    pub fn load(attributes: *media.Attributes) ?Parameters {
        comptime assert(fallback.valid());

        const id = attributes.long_at(&key_channel) orelse return null;
        const extent = attributes.pair_at(&key_size) orelse return null;
        const speed = attributes.pair_at(&key_rate) orelse return null;

        if (id == 0) return null;

        const result: Parameters = .{
            .channel = .{ .id = id },
            .format = .{ .height = extent.low, .width = extent.high },
            .interval = .{ .denominator = speed.high, .numerator = speed.low },
        };

        return if (result.valid()) result else null;
    }

    pub fn duration(parameters: *const Parameters) i64 {
        assert(parameters.valid());

        const result = interval_ticks(parameters.interval);

        assert(result > 0);

        return @intCast(result);
    }

    pub fn rate(parameters: *const Parameters) media.Pair {
        assert(parameters.valid());

        return .{
            .high = parameters.interval.denominator,
            .low = parameters.interval.numerator,
        };
    }

    pub fn size(parameters: *const Parameters) media.Pair {
        assert(parameters.valid());

        return .{ .high = parameters.format.width, .low = parameters.format.height };
    }

    pub fn stride(parameters: *const Parameters) u32 {
        assert(parameters.valid());

        const result = parameters.format.width * interface.packed_bytes_per_pixel;

        assert(result * parameters.format.height == parameters.format.bytes());

        return result;
    }

    pub fn store(parameters: *const Parameters, attributes: *media.Attributes) media.Error!void {
        assert(parameters.valid());
        assert(parameters.channel != null);

        try attributes.set(&.{
            .{ .key = &key_channel, .value = .{ .long = parameters.channel.?.id } },
            .{ .key = &key_rate, .value = .{ .pair = parameters.rate() } },
            .{ .key = &key_size, .value = .{ .pair = parameters.size() } },
        });
    }

    pub fn valid(parameters: *const Parameters) bool {
        if (!parameters.format.valid()) return false;
        if (parameters.interval.denominator == 0) return false;

        const ticks = interval_ticks(parameters.interval);

        if (ticks < duration_ticks_min) return false;

        return ticks <= duration_ticks_max;
    }

    fn interval_ticks(interval: Interval) u64 {
        assert(interval.denominator > 0);

        const result = @divFloor(media.ticks_per_second * interval.numerator, interval.denominator);

        assert(result <= media.ticks_per_second * interval.numerator);

        return result;
    }
};

pub const Name = [name_length_max:0]u16;

pub const class = guid(class_text);

pub const class_text = std.fmt.comptimePrint(
    "8F2C5A64-3B1D-4E0A-9C48-7269676279{X:0>2}",
    .{frame_mailbox.version},
);

const duration_ticks_max: u64 = 10 * media.ticks_per_second;
const duration_ticks_min: u64 = @divExact(media.ticks_per_second, 1000);
const key_channel = guid("8F2C5A64-3B1D-4E0A-9C49-726967627901");
const key_rate = guid("8F2C5A64-3B1D-4E0A-9C49-726967627902");
const key_size = guid("8F2C5A64-3B1D-4E0A-9C49-726967627903");
const name_length_max: u32 = 64;
const prefix = std.fmt.comptimePrint(global.prefix ++ "camera-{d}-", .{frame_mailbox.version});

comptime {
    assert(duration_ticks_min < duration_ticks_max);
    assert(name_length_max >= prefix.len + 16 + "-picture".len);
    assert(name_length_max <= global.name_length_max);
}

const testing = std.testing;

test Channel {
    const channel: Channel = .{ .id = 0xAB };
    var buffer: Name = undefined;
    const expected = "Global\\rigby-camera-1-00000000000000ab-picture";
    const literal = std.unicode.utf8ToUtf16LeStringLiteral;

    try testing.expectEqual(@as(u32, 1), frame_mailbox.version);
    try testing.expectEqualSlices(u16, literal(expected), channel.name(.picture, &buffer));
}

test "the camera reads the parameters that rigby stored, and refuses ones that make no sense" {
    var library = MediaLibrary.open() catch |err| switch (err) {
        error.MediaUnavailable => return error.SkipZigTest,
    };

    defer library.close();

    const attributes = try library.attributes_create();
    defer com.release(attributes);

    try testing.expect(Parameters.load(attributes) == null);

    const parameters: Parameters = .{
        .channel = .{ .id = std.math.maxInt(u64) },
        .format = .{ .height = 1080, .width = 1920 },
        .interval = .{ .denominator = 60, .numerator = 1 },
    };

    try parameters.store(attributes);

    const loaded = Parameters.load(attributes) orelse return error.TestUnexpectedResult;

    try testing.expectEqualDeep(parameters, loaded);
    try testing.expectEqual(@as(i64, 166_666), loaded.duration());

    for ([_]media.Item{
        .{ .key = &key_rate, .value = .{ .long = 1 } },
        .{ .key = &key_rate, .value = .{ .pair = .{ .high = 1, .low = 11 } } },
        .{ .key = &key_rate, .value = .{ .pair = .{ .high = 1001, .low = 1 } } },
        .{ .key = &key_channel, .value = .{ .long = 0 } },
        .{ .key = &key_size, .value = .{ .pair = .{ .high = 1919, .low = 1080 } } },
        .{ .key = &key_size, .value = .{ .pair = .{ .high = 1 << 31, .low = 1 << 31 } } },
        .{ .key = &key_size, .value = .{ .unsigned = 7 } },
    }) |item| {
        try parameters.store(attributes);
        try attributes.set(&.{item});
        try testing.expect(Parameters.load(attributes) == null);
    }
}
