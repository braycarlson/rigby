const std = @import("std");

const platform = @import("../platform.zig");
const zip = @import("zip.zig");

const Allocator = std.mem.Allocator;
const File = std.Io.File;
const assert = std.debug.assert;
const descriptor_valid = platform.interface.descriptor_valid;

const Checkpoint = @This();

machine: *Machine,
name_bytes: [name_bytes_max]u8,
name_used: u32,
origin: ?Origin,
tensor_count: u32,
tensors: [tensors_max]Entry,

pub const Error = zip.Directory.Error || error{
    CapacityExceeded,
    OutOfMemory,
    PickleInvalid,
    PickleUnsupported,
};

pub const ReadError = error{
    ArchiveInvalid,
    PickleInvalid,
    ReadFailed,
};

pub const Dtype = enum(u8) {
    bfloat16,
    float16,
    float32,
    float64,
    int32,
    int64,
    uint8,

    pub fn floating(dtype: Dtype) bool {
        assert(@backingInt(dtype) <= @backingInt(Dtype.uint8));

        return switch (dtype) {
            .bfloat16, .float16, .float32, .float64 => true,
            .int32, .int64, .uint8 => false,
        };
    }

    pub fn bytes(dtype: Dtype) u32 {
        const result: u32 = switch (dtype) {
            .uint8 => 1,
            .bfloat16, .float16 => 2,
            .float32, .int32 => 4,
            .float64, .int64 => 8,
        };

        assert(result > 0);
        assert(result <= 8);

        return result;
    }
};

pub const Tensor = struct {
    dtype: Dtype,
    rank: u32,
    shape: [rank_max]u32,
    source: Source,

    pub const Source = union(enum) {
        bytes: []const u8,
        file: u64,
    };

    pub fn count(stored: *const Tensor) u32 {
        assert(stored.rank <= rank_max);

        var result: u64 = 1;

        for (stored.shape[0..stored.rank]) |extent| result *= extent;

        switch (stored.source) {
            .bytes => |data| assert(result * stored.dtype.bytes() == data.len),
            .file => assert(result <= std.math.maxInt(u32)),
        }

        return @intCast(result);
    }

    pub fn floats_read(stored: *const Tensor, target: []f32) void {
        assert(target.len == stored.count());
        assert(stored.source.bytes.len == target.len * stored.dtype.bytes());

        for (target, 0..) |*slot, index| {
            slot.* = stored.value(@intCast(index));

            assert(!std.math.isNan(slot.*));
        }
    }

    pub fn value(stored: *const Tensor, index: u32) f32 {
        assert(index < stored.count());
        assert(stored.source.bytes.len > 0);

        const result = stored.decoded(index);

        assert(std.math.isFinite(result));

        return result;
    }

    fn decoded(stored: *const Tensor, index: u32) f32 {
        assert(index < stored.count());
        assert(stored.source.bytes.len >= (index + 1) * stored.dtype.bytes());

        const bytes = stored.source.bytes[index * stored.dtype.bytes() ..];

        const result: f32 = switch (stored.dtype) {
            .bfloat16 => @bitCast(@as(u32, std.mem.readInt(u16, bytes[0..2], .little)) << 16),
            .float16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[0..2], .little)))),
            .float32 => @bitCast(std.mem.readInt(u32, bytes[0..4], .little)),
            .float64 => @floatCast(@as(f64, @bitCast(std.mem.readInt(u64, bytes[0..8], .little)))),
            .int32 => @floatFromInt(std.mem.readInt(i32, bytes[0..4], .little)),
            .int64 => @floatFromInt(std.mem.readInt(i64, bytes[0..8], .little)),
            .uint8 => @floatFromInt(bytes[0]),
        };

        assert(stored.dtype.floating() or @round(result) == result);

        return result;
    }

    fn finite(stored: *const Tensor) bool {
        assert(stored.rank <= rank_max);
        assert(stored.source.bytes.len == stored.count() * stored.dtype.bytes());

        for (0..stored.count()) |index| {
            if (!std.math.isFinite(stored.decoded(@intCast(index)))) return false;
        }

        return true;
    }
};

const Entry = struct {
    name_length: u32,
    name_offset: u32,
    tensor: Tensor,
};

const Origin = struct {
    file: File,
    io: std.Io,
    limit: u64,
};

const Pickled = struct {
    bytes: []const u8,
    prefix: []const u8,
};

const Backing = union(enum) {
    archive: *const zip.Archive,
    directory: *const zip.Directory,
};

const Walk = struct {
    node: u32,
    prefix_length: u32,
};

const Span = struct {
    count: u32,
    first: u32,
};

const Strides = struct {
    extents: []const u32,
    steps: []const u32,
};

const Global = enum(u8) {
    ordered_dictionary,
    rebuild_tensor,
    storage_bfloat16,
    storage_float16,
    storage_float32,
    storage_float64,
    storage_int32,
    storage_int64,
    storage_uint8,

    fn dtype(global: Global) ?Dtype {
        return switch (global) {
            .ordered_dictionary, .rebuild_tensor => null,
            .storage_bfloat16 => .bfloat16,
            .storage_float16 => .float16,
            .storage_float32 => .float32,
            .storage_float64 => .float64,
            .storage_int32 => .int32,
            .storage_int64 => .int64,
            .storage_uint8 => .uint8,
        };
    }
};

const Storage = struct {
    count: u64,
    dtype: Dtype,
    key: Span,
};

const Record = struct {
    offset: u64,
    rank: u32,
    shape: [rank_max]u32,
    storage: Storage,
};

const Value = union(enum) {
    boolean: bool,
    dictionary: u32,
    float: f64,
    global: Global,
    integer: i64,
    list: u32,
    none,
    storage: Storage,
    tensor: u32,
    text: Span,
    tuple: Span,
};

const Container = struct {
    count: u32,
    first: u32,
    last: u32,
};

const Node = struct {
    key: u32,
    next: u32,
    value: u32,
};

const Machine = struct {
    container_count: u32,
    containers: [containers_max]Container,
    cursor: u32,
    item_count: u32,
    items: [items_max]u32,
    mark_count: u32,
    marks: [marks_max]u32,
    memo: [memo_max]u32,
    memo_next: u32,
    node_count: u32,
    nodes: [nodes_max]Node,
    pickle: []const u8,
    record_count: u32,
    records: [storages_max]Record,
    stack: [stack_max]u32,
    stack_count: u32,
    value_count: u32,
    values: [values_max]Value,

    fn init(machine: *Machine, pickle: []const u8) void {
        assert(pickle.len > 0);
        assert(pickle.len <= pickle_bytes_max);

        machine.container_count = 0;
        machine.cursor = 0;
        machine.item_count = 0;
        machine.mark_count = 0;
        machine.memo_next = 0;
        machine.node_count = 0;
        machine.pickle = pickle;
        machine.record_count = 0;
        machine.stack_count = 0;
        machine.value_count = 0;

        @memset(&machine.memo, unset);
    }

    fn run(machine: *Machine) Error!u32 {
        assert(machine.cursor == 0);
        assert(machine.stack_count == 0);

        for (0..pickle_bytes_max) |_| {
            const opcode = try machine.byte();

            if (opcode == '.') {
                if (machine.stack_count != 1) return error.PickleInvalid;
                if (machine.mark_count != 0) return error.PickleInvalid;

                return machine.stack[0];
            }

            try machine.step(opcode);
        }

        return error.PickleInvalid;
    }

    fn step(machine: *Machine, opcode: u8) Error!void {
        assert(machine.cursor <= machine.pickle.len);
        assert(machine.stack_count <= stack_max);
        assert(machine.cursor > 0);
        assert(machine.pickle[machine.cursor - 1] == opcode);

        switch (opcode) {
            0x80 => if (try machine.byte() > protocol_max) return error.PickleUnsupported,
            0x95 => _ = try machine.bytes(8),
            '(' => try machine.mark_push(),
            '}' => try machine.push(&.{ .dictionary = try machine.container_new() }),
            ']' => try machine.push(&.{ .list = try machine.container_new() }),
            ')' => try machine.push(&.{ .tuple = .{ .count = 0, .first = 0 } }),
            't' => try machine.tuple_from(try machine.mark_pop()),
            0x85, 0x86, 0x87 => try machine.tuple_from(try machine.depth_less(opcode - 0x84)),
            'q' => try machine.memo_put(try machine.byte()),
            'r' => try machine.memo_put(try machine.integer_read(u32)),
            0x94 => try machine.memo_put(machine.memo_next),
            'h' => try machine.memo_get(try machine.byte()),
            'j' => try machine.memo_get(try machine.integer_read(u32)),
            'J' => try machine.push(&.{ .integer = try machine.integer_read(i32) }),
            'K' => try machine.push(&.{ .integer = try machine.byte() }),
            'M' => try machine.push(&.{ .integer = try machine.integer_read(u16) }),
            0x8a => try machine.long_read(),
            'G' => try machine.push(&.{ .float = @bitCast(try machine.integer_big(u64)) }),
            'X', 'B' => try machine.text_read(try machine.integer_read(u32)),
            0x8c, 'C' => try machine.text_read(try machine.byte()),
            'N' => try machine.push(&.none),
            0x88 => try machine.push(&.{ .boolean = true }),
            0x89 => try machine.push(&.{ .boolean = false }),
            'c' => try machine.global_read(),
            0x93 => try machine.global_stacked(),
            'Q' => try machine.storage_from(try machine.pop()),
            'R' => try machine.reduce(),
            'b' => _ = try machine.pop(),
            's' => try machine.dictionary_extend(machine.below(2)),
            'u' => try machine.dictionary_extend(try machine.mark_pop()),
            'a' => try machine.list_extend(machine.below(1)),
            'e' => try machine.list_extend(try machine.mark_pop()),
            else => return error.PickleUnsupported,
        }
    }

    fn byte(machine: *Machine) Error!u8 {
        assert(machine.cursor <= machine.pickle.len);
        assert(machine.pickle.len > 0);

        if (machine.cursor == machine.pickle.len) return error.PickleInvalid;

        const result = machine.pickle[machine.cursor];

        machine.cursor += 1;

        return result;
    }

    fn bytes(machine: *Machine, count: u64) Error![]const u8 {
        assert(machine.cursor <= machine.pickle.len);
        assert(machine.pickle.len <= pickle_bytes_max);

        if (count > machine.pickle.len - machine.cursor) return error.PickleInvalid;

        const result = machine.pickle[machine.cursor..][0..@intCast(count)];

        machine.cursor += @intCast(count);

        return result;
    }

    fn integer_read(machine: *Machine, comptime Integer: type) Error!Integer {
        comptime assert(@sizeOf(Integer) <= 8);
        assert(machine.cursor <= machine.pickle.len);

        const raw = try machine.bytes(@sizeOf(Integer));

        return std.mem.readInt(Integer, raw[0..@sizeOf(Integer)], .little);
    }

    fn integer_big(machine: *Machine, comptime Integer: type) Error!Integer {
        comptime assert(@sizeOf(Integer) <= 8);
        assert(machine.cursor <= machine.pickle.len);

        const raw = try machine.bytes(@sizeOf(Integer));

        return std.mem.readInt(Integer, raw[0..@sizeOf(Integer)], .big);
    }

    fn long_read(machine: *Machine) Error!void {
        assert(machine.cursor <= machine.pickle.len);
        assert(machine.stack_count <= stack_max);

        const length = try machine.byte();

        if (length > 8) return error.PickleUnsupported;

        const raw = try machine.bytes(length);
        var result: i64 = 0;

        for (raw, 0..) |part, index| result |= @as(i64, part) << @intCast(8 * index);

        if (length > 0) {
            if (length < 8) {
                if (raw[length - 1] & 0x80 != 0) result -= @as(i64, 1) << @intCast(8 * length);
            }
        }

        try machine.push(&.{ .integer = result });
    }

    fn text_read(machine: *Machine, length: u64) Error!void {
        assert(machine.cursor <= machine.pickle.len);
        assert(machine.stack_count <= stack_max);
        assert(length <= std.math.maxInt(u32));

        const start = machine.cursor;

        _ = try machine.bytes(length);

        try machine.push(&.{ .text = .{ .count = @intCast(length), .first = start } });
    }

    fn text_of(machine: *const Machine, value: u32) ?[]const u8 {
        assert(value < machine.value_count);
        assert(machine.pickle.len > 0);

        return switch (machine.values[value]) {
            .text => |span| machine.pickle[span.first..][0..span.count],
            else => null,
        };
    }

    fn line_read(machine: *Machine) Error![]const u8 {
        assert(machine.cursor <= machine.pickle.len);
        assert(machine.pickle.len > 0);

        const rest = machine.pickle[machine.cursor..];
        const end = std.mem.findScalar(u8, rest, '\n') orelse return error.PickleInvalid;

        machine.cursor += @intCast(end + 1);

        return rest[0..end];
    }

    fn global_read(machine: *Machine) Error!void {
        assert(machine.cursor <= machine.pickle.len);
        assert(globals.len > 0);

        const module = try machine.line_read();
        const name = try machine.line_read();

        try machine.push(&.{ .global = try global_of(&.{ .module = module, .name = name }) });
    }

    fn global_stacked(machine: *Machine) Error!void {
        assert(machine.stack_count <= stack_max);
        assert(globals.len > 0);

        const name = machine.text_of(try machine.pop()) orelse return error.PickleInvalid;
        const module = machine.text_of(try machine.pop()) orelse return error.PickleInvalid;

        try machine.push(&.{ .global = try global_of(&.{ .module = module, .name = name }) });
    }

    fn push(machine: *Machine, value: *const Value) Error!void {
        assert(machine.value_count <= values_max);
        assert(machine.stack_count <= stack_max);

        if (machine.value_count == values_max) return error.CapacityExceeded;
        if (machine.stack_count == stack_max) return error.CapacityExceeded;

        machine.values[machine.value_count] = value.*;
        machine.stack[machine.stack_count] = machine.value_count;
        machine.value_count += 1;
        machine.stack_count += 1;
    }

    fn pop(machine: *Machine) Error!u32 {
        assert(machine.stack_count <= stack_max);
        assert(machine.mark_count <= marks_max);

        const floor = if (machine.mark_count > 0) machine.marks[machine.mark_count - 1] else 0;

        if (machine.stack_count <= floor) return error.PickleInvalid;

        machine.stack_count -= 1;

        return machine.stack[machine.stack_count];
    }

    fn mark_push(machine: *Machine) Error!void {
        assert(machine.mark_count <= marks_max);
        assert(machine.stack_count <= stack_max);

        if (machine.mark_count == marks_max) return error.CapacityExceeded;

        machine.marks[machine.mark_count] = machine.stack_count;
        machine.mark_count += 1;
    }

    fn mark_pop(machine: *Machine) Error!u32 {
        assert(machine.mark_count <= marks_max);
        assert(machine.stack_count <= stack_max);

        if (machine.mark_count == 0) return error.PickleInvalid;

        machine.mark_count -= 1;

        const result = machine.marks[machine.mark_count];

        if (result > machine.stack_count) return error.PickleInvalid;

        return result;
    }

    fn below(machine: *const Machine, count: u32) u32 {
        assert(count >= 1);
        assert(machine.stack_count <= stack_max);

        const result = machine.stack_count - @min(machine.stack_count, count);

        assert(result <= machine.stack_count);

        return result;
    }

    fn depth_less(machine: *const Machine, count: u32) Error!u32 {
        assert(count >= 1);
        assert(count <= 3);

        const floor = if (machine.mark_count > 0) machine.marks[machine.mark_count - 1] else 0;

        if (machine.stack_count < floor + count) return error.PickleInvalid;

        const result = machine.stack_count - count;

        assert(result >= floor);

        return result;
    }

    fn tuple_from(machine: *Machine, start: u32) Error!void {
        assert(start <= machine.stack_count);
        assert(machine.item_count <= items_max);

        const count = machine.stack_count - start;

        if (machine.item_count + count > items_max) return error.CapacityExceeded;

        const first = machine.item_count;

        @memcpy(machine.items[first..][0..count], machine.stack[start..machine.stack_count]);

        machine.item_count += count;
        machine.stack_count = start;

        try machine.push(&.{ .tuple = .{ .count = count, .first = first } });
    }

    fn memo_put(machine: *Machine, index: u32) Error!void {
        assert(machine.stack_count <= stack_max);
        assert(machine.memo_next <= memo_max);

        if (index >= memo_max) return error.CapacityExceeded;
        if (machine.stack_count == 0) return error.PickleInvalid;

        machine.memo[index] = machine.stack[machine.stack_count - 1];
        machine.memo_next = @max(machine.memo_next, index + 1);
    }

    fn memo_get(machine: *Machine, index: u32) Error!void {
        assert(machine.stack_count <= stack_max);
        assert(machine.value_count <= values_max);

        if (index >= memo_max) return error.PickleInvalid;
        if (machine.memo[index] == unset) return error.PickleInvalid;
        if (machine.stack_count == stack_max) return error.CapacityExceeded;

        machine.stack[machine.stack_count] = machine.memo[index];
        machine.stack_count += 1;
    }

    fn container_new(machine: *Machine) Error!u32 {
        assert(machine.container_count <= containers_max);
        assert(machine.node_count <= nodes_max);

        if (machine.container_count == containers_max) return error.CapacityExceeded;

        const index = machine.container_count;

        machine.containers[index] = .{ .count = 0, .first = unset, .last = unset };
        machine.container_count += 1;

        return index;
    }

    fn node_append(machine: *Machine, container: u32, node: Node) Error!void {
        assert(container < machine.container_count);
        assert(node.next == unset);

        if (machine.node_count == nodes_max) return error.CapacityExceeded;

        const index = machine.node_count;
        const chain = &machine.containers[container];

        machine.nodes[index] = node;
        machine.node_count += 1;

        if (chain.last == unset) {
            chain.first = index;
        } else {
            machine.nodes[chain.last].next = index;
        }

        chain.last = index;
        chain.count += 1;
    }

    fn dictionary_extend(machine: *Machine, start: u32) Error!void {
        assert(start <= machine.stack_count);
        assert(machine.stack_count <= stack_max);

        if (start == 0) return error.PickleInvalid;

        const count = machine.stack_count - start;

        if (count % 2 != 0) return error.PickleInvalid;

        const container = switch (machine.values[machine.stack[start - 1]]) {
            .dictionary => |index| index,
            else => return error.PickleInvalid,
        };

        for (0..@divExact(count, 2)) |pair| {
            const key = machine.stack[start + 2 * pair];
            const value = machine.stack[start + 2 * pair + 1];

            try machine.node_append(container, .{ .key = key, .next = unset, .value = value });
        }

        machine.stack_count = start;
    }

    fn list_extend(machine: *Machine, start: u32) Error!void {
        assert(start <= machine.stack_count);
        assert(machine.stack_count <= stack_max);

        if (start == 0) return error.PickleInvalid;

        const container = switch (machine.values[machine.stack[start - 1]]) {
            .list => |index| index,
            else => return error.PickleInvalid,
        };

        for (machine.stack[start..machine.stack_count]) |value| {
            try machine.node_append(container, .{ .key = unset, .next = unset, .value = value });
        }

        machine.stack_count = start;
    }

    fn items_of(machine: *const Machine, value: u32) ?[]const u32 {
        assert(value < machine.value_count);
        assert(machine.item_count <= items_max);

        return switch (machine.values[value]) {
            .tuple => |span| machine.items[span.first..][0..span.count],
            else => null,
        };
    }

    fn integer_of(machine: *const Machine, value: u32) ?i64 {
        assert(value < machine.value_count);
        assert(machine.value_count <= values_max);

        return switch (machine.values[value]) {
            .integer => |result| result,
            else => null,
        };
    }

    fn storage_from(machine: *Machine, identity: u32) Error!void {
        assert(identity < machine.value_count);
        assert(machine.stack_count < stack_max);

        const fields = machine.items_of(identity) orelse return error.PickleInvalid;

        if (fields.len != 5) return error.PickleUnsupported;

        const kind = machine.text_of(fields[0]) orelse return error.PickleInvalid;

        if (!std.mem.eql(u8, kind, "storage")) return error.PickleUnsupported;

        const dtype = switch (machine.values[fields[1]]) {
            .global => |global| global.dtype() orelse return error.PickleUnsupported,
            else => return error.PickleInvalid,
        };

        const key = switch (machine.values[fields[2]]) {
            .text => |span| span,
            else => return error.PickleInvalid,
        };

        if (key.count == 0) return error.PickleUnsupported;
        if (key.count > key_bytes_max) return error.PickleUnsupported;

        const count = machine.integer_of(fields[4]) orelse return error.PickleInvalid;

        if (count < 0) return error.PickleInvalid;

        try machine.push(
            &.{ .storage = .{ .count = @intCast(count), .dtype = dtype, .key = key } },
        );
    }

    fn reduce(machine: *Machine) Error!void {
        assert(machine.stack_count <= stack_max);
        assert(machine.value_count <= values_max);

        const arguments = try machine.pop();
        const callable = try machine.pop();

        const global = switch (machine.values[callable]) {
            .global => |global| global,
            else => return error.PickleUnsupported,
        };

        switch (global) {
            .ordered_dictionary => {
                const fields = machine.items_of(arguments) orelse return error.PickleInvalid;

                if (fields.len != 0) return error.PickleUnsupported;

                try machine.push(&.{ .dictionary = try machine.container_new() });
            },
            .rebuild_tensor => try machine.push(&.{ .tensor = try machine.record_new(arguments) }),
            else => return error.PickleUnsupported,
        }
    }

    fn record_new(machine: *Machine, arguments: u32) Error!u32 {
        assert(arguments < machine.value_count);
        assert(machine.record_count <= storages_max);

        const fields = machine.items_of(arguments) orelse return error.PickleInvalid;

        if (fields.len < 4) return error.PickleInvalid;
        if (machine.record_count == storages_max) return error.CapacityExceeded;

        const storage = switch (machine.values[fields[0]]) {
            .storage => |storage| storage,
            else => return error.PickleInvalid,
        };

        const offset = machine.integer_of(fields[1]) orelse return error.PickleInvalid;
        const shape = machine.items_of(fields[2]) orelse return error.PickleInvalid;
        const stride = machine.items_of(fields[3]) orelse return error.PickleInvalid;

        if (offset < 0) return error.PickleInvalid;
        if (shape.len > rank_max) return error.PickleUnsupported;
        if (shape.len != stride.len) return error.PickleInvalid;

        var record: Record = .{
            .offset = @intCast(offset),
            .rank = @intCast(shape.len),
            .shape = @splat(0),
            .storage = storage,
        };

        try machine.contiguous_check(&.{ .extents = shape, .steps = stride }, &record);

        machine.records[machine.record_count] = record;
        machine.record_count += 1;

        const result = machine.record_count - 1;

        assert(result < storages_max);

        return result;
    }

    fn contiguous_check(
        machine: *const Machine,
        strides: *const Strides,
        record: *Record,
    ) Error!void {
        assert(strides.extents.len == strides.steps.len);
        assert(strides.extents.len <= rank_max);

        var expected: i64 = 1;
        var index: usize = strides.extents.len;

        while (index > 0) {
            index -= 1;

            const extent = machine.integer_of(strides.extents[index]) orelse {
                return error.PickleInvalid;
            };

            if (extent < 0) return error.PickleInvalid;
            if (extent > std.math.maxInt(u32)) return error.PickleInvalid;

            if (extent > 1) {
                const step_size = machine.integer_of(strides.steps[index]) orelse {
                    return error.PickleInvalid;
                };

                if (step_size != expected) return error.PickleUnsupported;
            }

            record.shape[index] = @intCast(extent);
            expected *= extent;

            if (expected > std.math.maxInt(u32)) return error.PickleUnsupported;
        }
    }

    fn resolve(
        machine: *const Machine,
        backing: Backing,
        record: *const Record,
        prefix: []const u8,
    ) Error!Tensor {
        assert(record.rank <= rank_max);
        assert(prefix.len <= prefix_bytes_max);

        var buffer: [prefix_bytes_max + key_bytes_max + 8]u8 = undefined;
        const key = machine.pickle[record.storage.key.first..][0..record.storage.key.count];
        const name = print(&buffer, "{s}data/{s}", .{ prefix, key });
        const size = record.storage.dtype.bytes();
        const whole = record.storage.count * size;
        var count: u64 = 1;

        for (record.shape[0..record.rank]) |extent| count *= extent;

        if (record.offset + count > record.storage.count) return error.PickleInvalid;

        const start = record.offset * size;

        const source: Tensor.Source = switch (backing) {
            .archive => |archive| bytes: {
                const data = try archive.member(name);

                if (data.len != whole) return error.PickleInvalid;

                break :bytes .{ .bytes = data[@intCast(start)..][0..@intCast(count * size)] };
            },
            .directory => |directory| file: {
                const extent = try directory.member(name);

                if (extent.size != whole) return error.PickleInvalid;

                break :file .{ .file = extent.offset + start };
            },
        };

        const result: Tensor = .{
            .dtype = record.storage.dtype,
            .rank = record.rank,
            .shape = record.shape,
            .source = source,
        };

        if (source == .bytes) {
            if (!result.finite()) return error.PickleInvalid;
        }

        return result;
    }
};

const Qualified = struct {
    module: []const u8,
    name: []const u8,
};

pub const file_buffer_bytes_min: u32 = zip.directory_bytes_max + pickle_bytes_max;
pub const name_bytes_max: u32 = 1 << 19;
pub const rank_max: u32 = 6;
pub const tensors_max: u32 = 4096;
const containers_max: u32 = 1 << 14;
const depth_max: u32 = 8;
const items_max: u32 = 1 << 17;
const key_bytes_max: u32 = 32;
const marks_max: u32 = 64;
const memo_max: u32 = 1 << 16;
const nodes_max: u32 = 1 << 17;
const pickle_bytes_max: u32 = 1 << 24;
const prefix_bytes_max: u32 = 256;
const protocol_max: u8 = 5;
const stack_max: u32 = 1 << 12;
const storages_max: u32 = 1 << 13;
const values_max: u32 = 1 << 17;
const unset: u32 = std.math.maxInt(u32);

const globals = [_]struct { []const u8, []const u8, Global }{
    .{ "collections", "OrderedDict", .ordered_dictionary },
    .{ "torch", "BFloat16Storage", .storage_bfloat16 },
    .{ "torch", "BoolStorage", .storage_uint8 },
    .{ "torch", "ByteStorage", .storage_uint8 },
    .{ "torch", "DoubleStorage", .storage_float64 },
    .{ "torch", "FloatStorage", .storage_float32 },
    .{ "torch", "HalfStorage", .storage_float16 },
    .{ "torch", "IntStorage", .storage_int32 },
    .{ "torch", "LongStorage", .storage_int64 },
    .{ "torch._utils", "_rebuild_tensor_v2", .rebuild_tensor },
};

comptime {
    assert(rank_max >= 4);
    assert(tensors_max <= values_max);
    assert(depth_max * key_bytes_max < name_bytes_max);
}

pub fn init(checkpoint: *Checkpoint, allocator: Allocator) Allocator.Error!void {
    assert(tensors_max > 0);
    assert(values_max > 0);

    checkpoint.machine = try allocator.create(Machine);
    checkpoint.name_used = 0;
    checkpoint.origin = null;
    checkpoint.tensor_count = 0;
}

pub fn deinit(checkpoint: *Checkpoint, allocator: Allocator) void {
    assert(checkpoint.tensor_count <= tensors_max);
    assert(checkpoint.name_used <= name_bytes_max);

    allocator.destroy(checkpoint.machine);
}

pub fn parse(checkpoint: *Checkpoint, bytes: []const u8) Error!void {
    assert(bytes.len <= std.math.maxInt(u32));
    assert(tensors_max > 0);

    checkpoint.name_used = 0;
    checkpoint.origin = null;
    checkpoint.tensor_count = 0;

    const archive: zip.Archive = try .init(bytes);
    const pickled = try archive.member_ending("/data.pkl");
    const prefix = pickled.name[0 .. pickled.name.len - "data.pkl".len];

    if (prefix.len > prefix_bytes_max) return error.PickleUnsupported;
    if (pickled.data.len > pickle_bytes_max) return error.PickleUnsupported;
    if (pickled.data.len == 0) return error.PickleInvalid;

    const contents: Pickled = .{ .bytes = pickled.data, .prefix = prefix };

    try checkpoint.pickle_run(.{ .archive = &archive }, &contents);
}

pub fn parse_file(checkpoint: *Checkpoint, file: File, io: std.Io, buffer: []u8) Error!void {
    assert(descriptor_valid(file.handle));
    assert(buffer.len >= file_buffer_bytes_min);

    checkpoint.name_used = 0;
    checkpoint.origin = null;
    checkpoint.tensor_count = 0;

    const directory: zip.Directory = try .read(file, io, buffer[0..zip.directory_bytes_max]);
    const pickled = try directory.member_ending("/data.pkl");
    const prefix = pickled.name[0 .. pickled.name.len - "data.pkl".len];

    if (prefix.len > prefix_bytes_max) return error.PickleUnsupported;
    if (pickled.extent.size > pickle_bytes_max) return error.PickleUnsupported;
    if (pickled.extent.size == 0) return error.PickleInvalid;

    const pickle = buffer[zip.directory_bytes_max..][0..@intCast(pickled.extent.size)];
    const contents: Pickled = .{ .bytes = pickle, .prefix = prefix };

    try directory.read_at(pickled.extent.offset, pickle);
    try checkpoint.pickle_run(.{ .directory = &directory }, &contents);

    checkpoint.origin = .{ .file = file, .io = io, .limit = directory.listing.offset };
}

pub fn read(
    checkpoint: *const Checkpoint,
    stored: *const Tensor,
    buffer: []u8,
    target: []f32,
) ReadError!void {
    assert(target.len == stored.count());
    assert(buffer.len >= stored.dtype.bytes());

    try checkpoint.read_part(stored, 0, buffer, target);
}

pub fn read_part(
    checkpoint: *const Checkpoint,
    stored: *const Tensor,
    first: u32,
    buffer: []u8,
    target: []f32,
) ReadError!void {
    assert(first + target.len <= stored.count());
    assert(buffer.len >= stored.dtype.bytes());

    const origin = checkpoint.origin.?;
    const size = stored.dtype.bytes();
    const start = stored.source.file + @as(u64, first) * size;
    const chunk_count: u64 = @divFloor(buffer.len, size);
    const chunks_max = @divFloor(target.len + chunk_count - 1, chunk_count);

    assert(start + target.len * size <= origin.limit);

    var done: u64 = 0;

    for (0..chunks_max) |_| {
        const count = @min(chunk_count, target.len - done);
        const bytes = buffer[0 .. count * size];
        const position = start + done * size;

        const length = origin.file.readPositionalAll(origin.io, bytes, position) catch {
            return error.ReadFailed;
        };

        if (length != bytes.len) return error.ArchiveInvalid;

        try values_decode(stored.dtype, bytes, target[done..][0..count]);

        done += count;
    }

    assert(done == target.len);
}

pub fn tensor(checkpoint: *const Checkpoint, name: []const u8) ?Tensor {
    assert(name.len > 0);
    assert(checkpoint.tensor_count <= tensors_max);

    for (checkpoint.tensors[0..checkpoint.tensor_count]) |*entry| {
        const stored = checkpoint.name_bytes[entry.name_offset..][0..entry.name_length];

        if (std.mem.eql(u8, stored, name)) return entry.tensor;
    }

    return null;
}

fn print(buffer: []u8, comptime format: []const u8, arguments: anytype) []const u8 {
    comptime assert(@typeInfo(@TypeOf(arguments)) == .@"struct");

    assert(buffer.len > 0);
    assert(format.len > 0);

    return std.mem.print(buffer, format, arguments) catch |err| switch (err) {
        error.NoSpaceLeft => unreachable,
    };
}

fn pickle_run(checkpoint: *Checkpoint, backing: Backing, pickled: *const Pickled) Error!void {
    assert(pickled.bytes.len > 0);
    assert(pickled.bytes.len <= pickle_bytes_max);
    assert(pickled.prefix.len <= prefix_bytes_max);

    try byteorder_check(backing, pickled.prefix);

    const machine = checkpoint.machine;

    machine.init(pickled.bytes);

    const root = try machine.run();

    try checkpoint.collect(backing, root, pickled.prefix);

    assert(checkpoint.tensor_count <= tensors_max);
    assert(checkpoint.name_used <= name_bytes_max);
}

fn values_decode(dtype: Dtype, bytes: []const u8, target: []f32) error{PickleInvalid}!void {
    assert(bytes.len == target.len * dtype.bytes());
    assert(target.len > 0);

    if (dtype == .float32) return floats_copy(bytes, target);

    const chunk: Tensor = .{
        .dtype = dtype,
        .rank = 1,
        .shape = .{ @intCast(target.len), 0, 0, 0, 0, 0 },
        .source = .{ .bytes = bytes },
    };

    for (target, 0..) |*slot, index| {
        slot.* = chunk.decoded(@intCast(index));

        if (!std.math.isFinite(slot.*)) return error.PickleInvalid;
    }
}

fn floats_copy(bytes: []const u8, target: []f32) error{PickleInvalid}!void {
    assert(bytes.len == target.len * @sizeOf(f32));
    assert(target.len > 0);

    var finite = true;

    for (target, 0..) |*slot, index| {
        const word = std.mem.readInt(u32, bytes[index * @sizeOf(f32) ..][0..4], .little);

        slot.* = @bitCast(word);
        finite = finite and std.math.isFinite(slot.*);
    }

    if (!finite) return error.PickleInvalid;
}

fn byteorder_check(backing: Backing, prefix: []const u8) Error!void {
    assert(prefix.len > 0);
    assert(prefix.len <= prefix_bytes_max);

    var buffer: [prefix_bytes_max + 16]u8 = undefined;
    var order: ["little".len]u8 = undefined;
    const name = print(&buffer, "{s}byteorder", .{prefix});

    const value: []const u8 = switch (backing) {
        .archive => |archive| archive.member(name) catch |err| switch (err) {
            error.MemberMissing => return,
            else => return err,
        },
        .directory => |directory| order: {
            const extent = directory.member(name) catch |err| switch (err) {
                error.MemberMissing => return,
                else => return err,
            };

            if (extent.size != order.len) return error.PickleUnsupported;

            try directory.read_at(extent.offset, &order);

            break :order &order;
        },
    };

    if (!std.mem.eql(u8, value, "little")) return error.PickleUnsupported;
}

fn collect(checkpoint: *Checkpoint, backing: Backing, root: u32, prefix: []const u8) Error!void {
    const machine = checkpoint.machine;

    assert(root < machine.value_count);
    assert(checkpoint.tensor_count == 0);
    assert(prefix.len <= prefix_bytes_max);

    const container = switch (machine.values[root]) {
        .dictionary => |index| index,
        else => return error.PickleUnsupported,
    };

    var stack: [depth_max]Walk = undefined;
    var depth: u32 = 1;
    var path: [depth_max * key_bytes_max]u8 = undefined;

    stack[0] = .{ .node = machine.containers[container].first, .prefix_length = 0 };

    for (0..nodes_max + depth_max) |_| {
        if (depth == 0) return;

        const walk = &stack[depth - 1];

        if (walk.node == unset) {
            depth -= 1;

            continue;
        }

        const item = machine.nodes[walk.node];

        walk.node = item.next;

        const key = machine.text_of(item.key) orelse continue;
        const length = walk.prefix_length + key.len;

        if (length + 1 > path.len) return error.CapacityExceeded;

        @memcpy(path[walk.prefix_length..length], key);

        switch (machine.values[item.value]) {
            .tensor => |index| {
                const record = machine.records[index];
                const resolved = try machine.resolve(backing, &record, prefix);

                try checkpoint.entry_add(path[0..length], &resolved);
            },
            .dictionary => |nested| {
                if (depth == depth_max) return error.CapacityExceeded;

                path[length] = '.';

                stack[depth] = .{
                    .node = machine.containers[nested].first,
                    .prefix_length = @intCast(length + 1),
                };

                depth += 1;
            },
            else => {},
        }
    }

    return error.PickleInvalid;
}

fn entry_add(checkpoint: *Checkpoint, name: []const u8, value: *const Tensor) Error!void {
    assert(name.len > 0);
    assert(checkpoint.name_used <= name_bytes_max);

    if (checkpoint.tensor_count == tensors_max) return error.CapacityExceeded;
    if (checkpoint.name_used + name.len > name_bytes_max) return error.CapacityExceeded;

    const offset = checkpoint.name_used;

    @memcpy(checkpoint.name_bytes[offset..][0..name.len], name);

    checkpoint.tensors[checkpoint.tensor_count] = .{
        .name_length = @intCast(name.len),
        .name_offset = offset,
        .tensor = value.*,
    };

    checkpoint.tensor_count += 1;
    checkpoint.name_used += @intCast(name.len);
}

fn global_of(qualified: *const Qualified) Error!Global {
    assert(globals.len > 0);
    assert(qualified.module.len <= pickle_bytes_max);
    assert(qualified.name.len <= pickle_bytes_max);

    const module = qualified.module;
    const name = qualified.name;

    for (globals) |entry| {
        if (!std.mem.eql(u8, entry[0], module)) continue;
        if (!std.mem.eql(u8, entry[1], name)) continue;

        return entry[2];
    }

    return error.PickleUnsupported;
}

const testing = std.testing;

const fixture = @embedFile("fixtures/checkpoint.pth");

const fixture_names = [_][]const u8{
    "network.weight",
    "network.bias",
    "network.half",
    "network.brain",
    "network.count",
    "network.view",
    "network.whole",
};

const Pair = struct {
    resident: *Checkpoint,
    stored: *Checkpoint,
};

fn agreement_check(pair: Pair, parent: std.Io.Dir, buffer: []u8, bytes: []const u8) !void {
    assert(parent.handle != std.Io.Dir.cwd().handle);
    assert(buffer.len >= file_buffer_bytes_min);
    assert(bytes.len <= fixture.len);

    try parent.writeFile(testing.io, .{ .sub_path = "case.pth", .data = bytes });

    const file = try parent.openFile(testing.io, "case.pth", .{ .mode = .read_only });
    defer file.close(testing.io);

    const resident = pair.resident.parse(bytes);
    const stored = pair.stored.parse_file(file, testing.io, buffer);

    if (resident) |_| {
        try stored;
        try testing.expectEqual(pair.resident.tensor_count, pair.stored.tensor_count);

        for (fixture_names) |name| try tensor_agreement_check(pair, buffer, name);
    } else |err| {
        switch (err) {
            error.PickleInvalid => {},
            else => return testing.expectError(err, stored),
        }

        stored catch |found| return testing.expectEqual(err, found);

        try testing.expect(read_refused(pair.stored, buffer));
    }
}

fn tensor_agreement_check(pair: Pair, buffer: []u8, name: []const u8) !void {
    assert(name.len > 0);
    assert(buffer.len >= file_buffer_bytes_min);

    const expected = pair.resident.tensor(name) orelse {
        try testing.expect(pair.stored.tensor(name) == null);

        return;
    };

    const actual = pair.stored.tensor(name).?;
    var values: [fixture.len]f32 = undefined;
    var read_values: [fixture.len]f32 = undefined;
    const count = expected.count();

    try testing.expect(count <= values.len);
    try testing.expectEqual(count, actual.count());

    expected.floats_read(values[0..count]);

    try pair.stored.read(&actual, buffer, read_values[0..count]);
    try testing.expectEqualSlices(f32, values[0..count], read_values[0..count]);
}

fn read_refused(checkpoint: *const Checkpoint, buffer: []u8) bool {
    assert(checkpoint.origin != null);
    assert(buffer.len >= file_buffer_bytes_min);

    var values: [fixture.len]f32 = undefined;

    for (checkpoint.tensors[0..checkpoint.tensor_count]) |entry| {
        const count = entry.tensor.count();

        assert(count <= values.len);

        checkpoint.read(&entry.tensor, buffer, values[0..count]) catch |err| switch (err) {
            error.PickleInvalid => return true,
            error.ArchiveInvalid, error.ReadFailed => return false,
        };
    }

    return false;
}

test Checkpoint {
    const checkpoint = try testing.allocator.create(Checkpoint);
    defer testing.allocator.destroy(checkpoint);

    try checkpoint.init(testing.allocator);
    defer checkpoint.deinit(testing.allocator);

    try checkpoint.parse(fixture);

    const bias = checkpoint.tensor("network.bias").?;
    var values: [2]f32 = undefined;

    bias.floats_read(&values);

    try testing.expectEqualSlices(f32, &.{ 0.25, -0.5 }, &values);
}

test "every tensor of a checkpoint written by torch.save reads back with its shape and values" {
    const checkpoint = try testing.allocator.create(Checkpoint);
    defer testing.allocator.destroy(checkpoint);

    try checkpoint.init(testing.allocator);
    defer checkpoint.deinit(testing.allocator);

    try checkpoint.parse(fixture);
    try testing.expectEqual(@as(u32, 7), checkpoint.tensor_count);

    const weight = checkpoint.tensor("network.weight").?;
    var weights: [24]f32 = undefined;

    try testing.expectEqual(@as(u32, 3), weight.rank);
    try testing.expectEqualSlices(u32, &.{ 2, 3, 4 }, weight.shape[0..3]);

    weight.floats_read(&weights);

    for (weights, 0..) |value, index| {
        try testing.expectEqual(@as(f32, @floatFromInt(index)) / 8 - 1, value);
    }

    var halves: [3]f32 = undefined;
    var brains: [2]f32 = undefined;
    var counts: [1]f32 = undefined;
    var view: [5]f32 = undefined;

    checkpoint.tensor("network.half").?.floats_read(&halves);
    checkpoint.tensor("network.brain").?.floats_read(&brains);
    checkpoint.tensor("network.count").?.floats_read(&counts);
    checkpoint.tensor("network.view").?.floats_read(&view);

    try testing.expectEqualSlices(f32, &.{ 1.5, -2, 65504 }, &halves);
    try testing.expectEqualSlices(f32, &.{ 3, -0.125 }, &brains);
    try testing.expectEqualSlices(f32, &.{7}, &counts);
    try testing.expectEqualSlices(f32, &.{ 1, 1.5, 2, 2.5, 3 }, &view);
    try testing.expectEqual(@as(u32, 0), checkpoint.tensor("network.count").?.rank);
    try testing.expect(checkpoint.tensor("optimizer.param_groups") == null);
    try testing.expect(checkpoint.tensor("network.absent") == null);
}

test "a checkpoint read from its file holds the tensors the bytes in memory hold" {
    const allocator = testing.allocator;
    const buffer = try allocator.alloc(u8, file_buffer_bytes_min);
    defer allocator.free(buffer);

    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    const resident = try allocator.create(Checkpoint);
    defer allocator.destroy(resident);

    try resident.init(allocator);
    defer resident.deinit(allocator);

    const stored = try allocator.create(Checkpoint);
    defer allocator.destroy(stored);

    try stored.init(allocator);
    defer stored.deinit(allocator);

    try resident.parse(fixture);
    try temporary.dir.writeFile(testing.io, .{ .sub_path = "checkpoint.pth", .data = fixture });

    const file = try temporary.dir.openFile(testing.io, "checkpoint.pth", .{ .mode = .read_only });
    defer file.close(testing.io);

    try stored.parse_file(file, testing.io, buffer);
    try testing.expectEqual(resident.tensor_count, stored.tensor_count);

    for (fixture_names) |name| {
        const expected = resident.tensor(name).?;
        const actual = stored.tensor(name).?;
        var values: [24]f32 = undefined;
        var chunked: [24]f32 = undefined;
        var whole: [24]f32 = undefined;
        const count = expected.count();

        const expected_shape = expected.shape[0..expected.rank];
        const actual_shape = actual.shape[0..actual.rank];

        try testing.expectEqual(expected.dtype, actual.dtype);
        try testing.expectEqualSlices(u32, expected_shape, actual_shape);

        expected.floats_read(values[0..count]);

        try stored.read(&actual, buffer[0..actual.dtype.bytes()], chunked[0..count]);
        try stored.read(&actual, buffer, whole[0..count]);
        try testing.expectEqualSlices(f32, values[0..count], chunked[0..count]);
        try testing.expectEqualSlices(f32, values[0..count], whole[0..count]);
    }
}

test "every part of a stored tensor reads as the values the bytes in memory hold there" {
    const allocator = testing.allocator;
    const buffer = try allocator.alloc(u8, file_buffer_bytes_min);
    defer allocator.free(buffer);

    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    const resident = try allocator.create(Checkpoint);
    defer allocator.destroy(resident);

    try resident.init(allocator);
    defer resident.deinit(allocator);

    const stored = try allocator.create(Checkpoint);
    defer allocator.destroy(stored);

    try stored.init(allocator);
    defer stored.deinit(allocator);

    try resident.parse(fixture);
    try temporary.dir.writeFile(testing.io, .{ .sub_path = "checkpoint.pth", .data = fixture });

    const file = try temporary.dir.openFile(testing.io, "checkpoint.pth", .{ .mode = .read_only });
    defer file.close(testing.io);

    try stored.parse_file(file, testing.io, buffer);

    var parts: u32 = 0;

    for (fixture_names) |name| {
        const expected = resident.tensor(name).?;
        const actual = stored.tensor(name).?;
        const single = buffer[0..actual.dtype.bytes()];
        const count = expected.count();
        var values: [24]f32 = undefined;
        var chunked: [24]f32 = undefined;
        var whole: [24]f32 = undefined;

        expected.floats_read(values[0..count]);

        for (0..count) |first| {
            for (first + 1..count + 1) |end| {
                const length = end - first;

                try stored.read_part(&actual, @intCast(first), single, chunked[0..length]);
                try stored.read_part(&actual, @intCast(first), buffer, whole[0..length]);
                try testing.expectEqualSlices(f32, values[first..end], chunked[0..length]);
                try testing.expectEqualSlices(f32, values[first..end], whole[0..length]);

                parts += 1;
            }
        }
    }

    try testing.expect(parts > fixture_names.len);
}

test "a stored tensor holding a NaN is refused when it is read rather than when it is parsed" {
    const allocator = testing.allocator;
    const buffer = try allocator.alloc(u8, file_buffer_bytes_min);
    defer allocator.free(buffer);

    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    var bytes: [fixture.len]u8 = undefined;

    @memcpy(&bytes, fixture);

    const bias = std.mem.find(u8, &bytes, &.{ 0, 0, 0x80, 0x3e, 0, 0, 0, 0xbf }).?;

    std.mem.writeInt(u32, bytes[bias..][0..4], 0x7fc00000, .little);

    const checkpoint = try allocator.create(Checkpoint);
    defer allocator.destroy(checkpoint);

    try checkpoint.init(allocator);
    defer checkpoint.deinit(allocator);

    try testing.expectError(error.PickleInvalid, checkpoint.parse(&bytes));
    try temporary.dir.writeFile(testing.io, .{ .sub_path = "checkpoint.pth", .data = &bytes });

    const file = try temporary.dir.openFile(testing.io, "checkpoint.pth", .{ .mode = .read_only });
    defer file.close(testing.io);

    try checkpoint.parse_file(file, testing.io, buffer);

    var values: [24]f32 = undefined;

    try testing.expectError(
        error.PickleInvalid,
        checkpoint.read(&checkpoint.tensor("network.bias").?, buffer, values[0..2]),
    );

    try checkpoint.read(&checkpoint.tensor("network.weight").?, buffer, &values);
    try testing.expectEqual(@as(f32, -1), values[0]);
}

test "a file-backed parse agrees with the parse in memory at every cut and flip" {
    const allocator = testing.allocator;
    const buffer = try allocator.alloc(u8, file_buffer_bytes_min);
    defer allocator.free(buffer);

    var temporary = testing.tmpDir(.{ .iterate = false });
    defer temporary.cleanup();

    const resident = try allocator.create(Checkpoint);
    defer allocator.destroy(resident);

    try resident.init(allocator);
    defer resident.deinit(allocator);

    const stored = try allocator.create(Checkpoint);
    defer allocator.destroy(stored);

    try stored.init(allocator);
    defer stored.deinit(allocator);

    var bytes: [fixture.len]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(0x63706b);
    const random = prng.random();
    const pair: Pair = .{ .resident = resident, .stored = stored };

    for (0..fixture.len + 1) |length| {
        try agreement_check(pair, temporary.dir, buffer, fixture[0..length]);
    }

    for (0..fixture.len) |_| {
        @memcpy(&bytes, fixture);
        bytes[random.uintLessThan(u32, bytes.len)] = random.int(u8);

        try agreement_check(pair, temporary.dir, buffer, &bytes);
    }
}

test "a checkpoint whose pickle names a global outside the allowlist is refused" {
    const allocator = testing.allocator;
    const bytes = try allocator.dupe(u8, fixture);
    defer allocator.free(bytes);

    const at = std.mem.find(u8, bytes, "OrderedDict").?;

    @memcpy(bytes[at..][0..11], "OrderedLisp");

    const checkpoint = try allocator.create(Checkpoint);
    defer allocator.destroy(checkpoint);

    try checkpoint.init(allocator);
    defer checkpoint.deinit(allocator);

    try testing.expectError(error.PickleUnsupported, checkpoint.parse(bytes));
}
