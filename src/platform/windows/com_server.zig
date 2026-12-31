const std = @import("std");

const com = @import("com.zig");
const win32 = @import("win32.zig");

const assert = std.debug.assert;

const GUID = win32.GUID;
const HRESULT = win32.HRESULT;

pub fn ServerType(comptime Object: type) type {
    comptime assert(@TypeOf(Object.class) == GUID);
    comptime assert(@hasDecl(Object, "init"));

    return struct {
        const factory: com.ClassFactory = .{ .vtable = &table };

        const table: com.ClassFactory.Table = .{
            .base = .{
                .query = query,
                .reference = reference,
                .release = release,
            },
            .create = create,
            .lock = lock,
        };

        pub fn class_object(
            class: *const GUID,
            id: *const GUID,
            slot: *com.Slot,
        ) callconv(.winapi) HRESULT {
            slot.* = .empty;

            if (!class.eql(&Object.class)) return com.error_class_unavailable;

            assert(factory.vtable == &table);

            return query(@ptrCast(&factory), id, slot);
        }

        pub fn unloadable() callconv(.winapi) HRESULT {
            comptime assert(!com.failed(com.no));
            comptime assert(com.no != com.ok);

            return com.no;
        }

        fn query(
            unknown: *const com.Unknown,
            id: *const GUID,
            slot: *com.Slot,
        ) callconv(.winapi) HRESULT {
            assert(is_factory(unknown));

            slot.* = .empty;

            const known = id.eql(&com.Unknown.id) or id.eql(&com.ClassFactory.id);

            if (!known) return com.error_interface;

            slot.object = @ptrCast(unknown);

            assert(slot.object != null);

            return com.ok;
        }

        fn reference(unknown: *const com.Unknown) callconv(.winapi) u32 {
            comptime assert(references > 1);

            assert(is_factory(unknown));

            return references;
        }

        fn release(unknown: *const com.Unknown) callconv(.winapi) u32 {
            comptime assert(references > 1);

            assert(is_factory(unknown));

            return references - 1;
        }

        fn create(
            unknown: *const com.ClassFactory,
            outer: ?*com.Unknown,
            id: *const GUID,
            slot: *com.Slot,
        ) callconv(.winapi) HRESULT {
            assert(is_factory(@ptrCast(unknown)));
            assert(@intFromPtr(outer) != @intFromPtr(unknown));

            slot.* = .empty;

            if (outer != null) {
                if (!id.eql(&com.Unknown.id)) return com.error_aggregation;
            }

            return Object.init(outer, id, slot);
        }

        fn lock(unknown: *const com.ClassFactory, _: win32.BOOL) callconv(.winapi) HRESULT {
            comptime assert(!com.failed(com.ok));

            assert(is_factory(@ptrCast(unknown)));

            return com.ok;
        }

        fn is_factory(unknown: *const com.Unknown) bool {
            comptime assert(@offsetOf(com.ClassFactory, "vtable") == 0);
            comptime assert(@offsetOf(com.ClassFactory.Table, "base") == 0);

            return @intFromPtr(unknown.vtable) == @intFromPtr(&table);
        }
    };
}

const references: u32 = 2;

const testing = std.testing;

const Fake = struct {
    const class = com.guid("8F2C5A64-3B1D-4E0A-9C47-7269676279E1");
    const object: com.Unknown = .{ .vtable = undefined };

    pub fn init(_: ?*com.Unknown, id: *const GUID, slot: *com.Slot) HRESULT {
        assert(slot.object == null);
        assert(!id.eql(&class));

        slot.object = @ptrCast(&object);

        return com.ok;
    }
};

test "a server gives its factory for its own class only, and the factory makes objects" {
    const Server = ServerType(Fake);
    const stranger = comptime com.guid("5D1E0F3A-7C42-4B7E-9A51-52494742594D");
    var slot: com.Slot = .empty;
    var status = Server.class_object(&stranger, &com.ClassFactory.id, &slot);

    try testing.expectEqual(com.error_class_unavailable, status);
    try testing.expect(slot.object == null);

    status = Server.class_object(&Fake.class, &com.ClassFactory.id, &slot);

    try testing.expectEqual(com.ok, status);

    const factory = slot.take(com.ClassFactory) orelse return error.TestUnexpectedResult;
    const table = factory.vtable;

    status = table.create(factory, null, &com.Unknown.id, &slot);

    try testing.expectEqual(com.ok, status);
    try testing.expectEqual(@intFromPtr(&Fake.object), @intFromPtr(slot.object));

    var outer: com.Unknown = .{ .vtable = undefined };

    status = table.create(factory, &outer, &com.ClassFactory.id, &slot);

    try testing.expectEqual(com.error_aggregation, status);
    try testing.expect(slot.object == null);
    try testing.expectEqual(com.no, Server.unloadable());
}
