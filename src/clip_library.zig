const std = @import("std");

const bounded = @import("bounded");

const platform = @import("platform.zig");

const assert = std.debug.assert;
const descriptor_valid = platform.interface.descriptor_valid;
const log = std.log.scoped(.clips);

const ClipLibrary = @This();

count: u32,
directory: Directory,
entries: [clips_max]Entry,
generation: u32,
group_count: u32,
groups: [groups_max]Group,

pub const Entry = struct {
    group: u8,
    inode: std.Io.File.INode,
    label: Label,
    modified: i96,
    name: Name,
    size: u64,

    fn same(context: void, first: *const Entry, second: *const Entry) bool {
        assert(first.name.count() > 0);
        assert(second.name.count() > 0);

        _ = context;

        if (first.group != second.group) return false;
        if (first.inode != second.inode) return false;
        if (first.modified != second.modified) return false;
        if (first.size != second.size) return false;

        return std.mem.eql(u8, first.name.slice(), second.name.slice());
    }

    fn precedes(context: void, first: *const Entry, second: *const Entry) bool {
        assert(first.label.count() > 0);
        assert(second.label.count() > 0);

        _ = context;

        if (first.group != second.group) return first.group < second.group;

        const order = std.ascii.orderIgnoreCase(first.label.slice(), second.label.slice());
        if (order != .eq) return order == .lt;

        return std.mem.order(u8, first.name.slice(), second.name.slice()) == .lt;
    }
};

pub const Selection = struct {
    inode: std.Io.File.INode,
    modified: i96,
    path: Path,
    size: u64,

    pub const none: Selection = .{ .inode = 0, .modified = 0, .path = .empty, .size = 0 };

    pub fn same(context: void, first: *const Selection, second: *const Selection) bool {
        assert(first.path.count() <= path_bytes_max);
        assert(second.path.count() <= path_bytes_max);

        _ = context;

        if (first.inode != second.inode) return false;
        if (first.modified != second.modified) return false;
        if (first.size != second.size) return false;

        return std.mem.eql(u8, first.path.slice(), second.path.slice());
    }
};

const Found = struct {
    clips: u32,
    groups: u32,
};

pub const Directory = bounded.BufferType(directory_bytes_max);
pub const Group = bounded.BufferType(group_bytes_max);
pub const Label = bounded.BufferType(label_bytes_max);
pub const Name = bounded.BufferType(name_bytes_max);
pub const Path = bounded.BufferType(path_bytes_max);

pub const ScanError = error{DirectoryUnreadable};

pub const empty: ClipLibrary = .{
    .count = 0,
    .directory = .empty,
    .entries = undefined,
    .generation = 0,
    .group_count = 0,
    .groups = undefined,
};

pub const clips_max: u32 = 128;
pub const directory_bytes_max: u32 = 512;
pub const file_name_bytes_max: u32 = 255;
pub const group_bytes_max: u32 = 64;
pub const groups_max: u32 = 8;
pub const label_bytes_max: u32 = 64;
pub const name_bytes_max: u32 = group_bytes_max + 1 + file_name_bytes_max;
pub const path_bytes_max: u32 = directory_bytes_max + 1 + name_bytes_max;
const directory_entries_max: u32 = 4096;
const extension = ".wav";
const separators = "-_ ";
const utf8_continuation_bytes_max: u32 = 3;

const open_options: std.Io.Dir.OpenOptions = .{
    .access_sub_paths = true,
    .follow_symlinks = true,
    .iterate = true,
};

const stat_options: std.Io.Dir.StatFileOptions = .{ .follow_symlinks = true };

comptime {
    assert(clips_max > 1);
    assert(clips_max < 1 << 16);
    assert(groups_max > 0);
    assert(groups_max < std.math.maxInt(u8));
    assert(label_bytes_max > utf8_continuation_bytes_max);
    assert(label_bytes_max < file_name_bytes_max);
    assert(group_bytes_max <= label_bytes_max);
    assert(extension.len < file_name_bytes_max);
    assert(directory_entries_max >= clips_max);
    assert(name_bytes_max > file_name_bytes_max);
}

pub fn scan(library: *ClipLibrary, io: std.Io, directory_path: []const u8) ScanError!void {
    assert(directory_path.len > 0);
    assert(directory_path.len <= directory_bytes_max);

    library.count = 0;
    library.group_count = 0;

    library.directory.set(directory_path) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    const directory = std.Io.Dir.cwd().openDir(io, directory_path, open_options) catch |err| {
        log.warn("the clip folder {s} cannot be read: {t}", .{ directory_path, err });

        return error.DirectoryUnreadable;
    };

    defer directory.close(io);

    var found: Found = .{ .clips = 0, .groups = 0 };

    library.folder_read(io, directory, 0, &found) catch |err| switch (err) {
        error.DirectoryUnreadable => {
            library.count = 0;
            library.group_count = 0;

            return error.DirectoryUnreadable;
        },
    };

    for (0..library.group_count) |index| {
        library.group_read(io, directory, @intCast(index), &found);
    }

    if (found.groups > groups_max) {
        log.warn("the clip folder {s} holds {d} folders, so the menu lists the first {d}", .{
            directory_path,
            found.groups,
            groups_max,
        });
    }

    if (found.clips > clips_max) {
        log.warn("the clip folder {s} holds {d} clips, so the menu lists the first {d}", .{
            directory_path,
            found.clips,
            clips_max,
        });
    }

    assert(library.count == @min(found.clips, clips_max));
    assert(library.group_count == @min(found.groups, groups_max));
}

fn folder_read(
    library: *ClipLibrary,
    io: std.Io,
    directory: std.Io.Dir,
    group: u8,
    found: *Found,
) ScanError!void {
    assert(group <= library.group_count);
    assert(descriptor_valid(directory.handle));

    var iterator = directory.iterate();
    var read: u32 = 0;

    while (read < directory_entries_max) : (read += 1) {
        const next = iterator.next(io) catch |err| {
            log.warn("the clip folder {s} stopped being read: {t}", .{
                folder_name(library, group),
                err,
            });

            return error.DirectoryUnreadable;
        };

        const entry = next orelse return;

        if (group == 0) {
            if (library.group_consider(io, directory, &entry)) {
                found.groups += 1;

                continue;
            }
        }

        if (library.consider(io, directory, &entry, group)) found.clips += 1;
    }

    log.warn("the clip folder {s} holds over {d} entries, so rigby read the first {d}", .{
        folder_name(library, group),
        directory_entries_max,
        directory_entries_max,
    });
}

fn folder_name(library: *const ClipLibrary, group: u8) []const u8 {
    assert(group <= library.group_count);
    assert(library.directory.count() > 0);

    if (group == 0) return library.directory.slice();

    return library.groups[group - 1].slice();
}

fn group_read(
    library: *ClipLibrary,
    io: std.Io,
    parent: std.Io.Dir,
    index: u8,
    found: *Found,
) void {
    assert(index < library.group_count);
    assert(descriptor_valid(parent.handle));

    const name = library.groups[index].slice();

    const directory = parent.openDir(io, name, open_options) catch |err| {
        return log.warn("the clip folder {s} cannot be read: {t}", .{ name, err });
    };

    defer directory.close(io);

    library.folder_read(io, directory, index + 1, found) catch |err| switch (err) {
        error.DirectoryUnreadable => return,
    };
}

fn group_consider(
    library: *ClipLibrary,
    io: std.Io,
    directory: std.Io.Dir,
    found: *const std.Io.Dir.Entry,
) bool {
    assert(library.group_count <= groups_max);
    assert(descriptor_valid(directory.handle));
    assert(found.name.len > 0);

    if (!kind_folder(found.kind)) return false;
    if (!group_valid(found.name)) return false;

    if (found.kind != .directory) {
        const kind = linked_kind(io, directory, found.name) catch |err| switch (err) {
            error.LinkUnreadable => return false,
        };

        if (kind != .directory) return false;
    }

    library.group_insert(found.name);

    return true;
}

fn linked_kind(
    io: std.Io,
    directory: std.Io.Dir,
    name: []const u8,
) error{LinkUnreadable}!std.Io.File.Kind {
    assert(descriptor_valid(directory.handle));
    assert(name.len > 0);

    const stat = directory.statFile(io, name, stat_options) catch return error.LinkUnreadable;

    return stat.kind;
}

fn group_insert(library: *ClipLibrary, name: []const u8) void {
    assert(library.group_count <= groups_max);
    assert(group_valid(name));

    var position = library.group_count;

    for (library.groups[0..library.group_count], 0..) |*existing, index| {
        if (group_precedes({}, name, existing.slice())) {
            position = @intCast(index);

            break;
        }
    }

    if (position == groups_max) return;

    const last: u32 = @min(library.group_count, groups_max - 1);
    const groups = &library.groups;

    std.mem.copyBackwards(Group, groups[position + 1 .. last + 1], groups[position..last]);
    groups[position] = .empty;

    groups[position].set(name) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    library.group_count = last + 1;

    assert(library.group_count <= groups_max);
    assert(std.mem.eql(u8, library.groups[position].slice(), name));
}

fn group_precedes(context: void, first: []const u8, second: []const u8) bool {
    assert(first.len > 0);
    assert(second.len > 0);

    _ = context;

    const order = std.ascii.orderIgnoreCase(first, second);
    if (order != .eq) return order == .lt;

    return std.mem.order(u8, first, second) == .lt;
}

fn consider(
    library: *ClipLibrary,
    io: std.Io,
    directory: std.Io.Dir,
    found: *const std.Io.Dir.Entry,
    group: u8,
) bool {
    assert(library.count <= clips_max);
    assert(group <= library.group_count);
    assert(descriptor_valid(directory.handle));

    if (!file_name_valid(found.name)) return false;
    if (!kind_readable(found.kind)) return false;

    const stat = directory.statFile(io, found.name, stat_options) catch |err| {
        log.warn("the clip {s} was skipped: {t}", .{ found.name, err });

        return false;
    };

    if (stat.kind != .file) return false;

    var entry: Entry = .{
        .group = group,
        .inode = stat.inode,
        .label = .empty,
        .modified = stat.mtime.nanoseconds,
        .name = .empty,
        .size = stat.size,
    };

    if (group == 0) {
        entry.name.set(found.name) catch |err| switch (err) {
            error.Overflow => unreachable,
        };
    } else {
        const folder = library.groups[group - 1].slice();

        entry.name.print("{s}/{s}", .{ folder, found.name }) catch |err| switch (err) {
            error.Overflow => unreachable,
        };
    }

    label_of(entry.name.slice(), &entry.label);
    library.insert(&entry);

    return true;
}

fn kind_folder(kind: std.Io.File.Kind) bool {
    return switch (kind) {
        .directory, .sym_link, .unknown => true,
        .block_device,
        .character_device,
        .door,
        .event_port,
        .file,
        .named_pipe,
        .unix_domain_socket,
        .whiteout,
        => false,
    };
}

fn kind_readable(kind: std.Io.File.Kind) bool {
    return switch (kind) {
        .file, .sym_link, .unknown => true,
        .block_device,
        .character_device,
        .directory,
        .door,
        .event_port,
        .named_pipe,
        .unix_domain_socket,
        .whiteout,
        => false,
    };
}

fn insert(library: *ClipLibrary, entry: *const Entry) void {
    assert(library.count <= clips_max);
    assert(entry.label.count() > 0);

    const position = library.position_of(entry);

    if (position == clips_max) return;

    const last: u32 = @min(library.count, clips_max - 1);
    const entries = &library.entries;

    std.mem.copyBackwards(Entry, entries[position + 1 .. last + 1], entries[position..last]);
    entries[position] = entry.*;
    library.count = last + 1;

    assert(library.count <= clips_max);
    assert(Entry.same({}, &library.entries[position], entry));
}

fn position_of(library: *const ClipLibrary, entry: *const Entry) u32 {
    assert(library.count <= clips_max);
    assert(entry.label.count() > 0);

    var result = library.count;

    for (library.entries[0..library.count], 0..) |*existing, index| {
        if (Entry.precedes({}, entry, existing)) {
            result = @intCast(index);

            break;
        }
    }

    assert(result <= library.count);

    return result;
}

pub fn adopt(library: *ClipLibrary, scanned: *const ClipLibrary) bool {
    assert(library.count <= clips_max);
    assert(scanned.count <= clips_max);

    const latest = scanned.entries[0..scanned.count];
    const directory_same = std.mem.eql(u8, library.directory.slice(), scanned.directory.slice());

    if (directory_same) {
        if (groups_same({}, library, scanned)) {
            const current = library.entries[0..library.count];

            if (entries_same({}, current, latest)) return false;
        }
    }

    @memcpy(library.entries[0..scanned.count], latest);
    @memcpy(library.groups[0..scanned.group_count], scanned.groups[0..scanned.group_count]);
    library.count = scanned.count;
    library.directory = scanned.directory;
    library.group_count = scanned.group_count;
    library.generation +%= 1;

    assert(entries_same({}, library.entries[0..library.count], latest));
    assert(groups_same({}, library, scanned));

    return true;
}

fn groups_same(context: void, first: *const ClipLibrary, second: *const ClipLibrary) bool {
    assert(first.group_count <= groups_max);
    assert(second.group_count <= groups_max);

    _ = context;

    if (first.group_count != second.group_count) return false;

    const count = first.group_count;

    for (first.groups[0..count], second.groups[0..count]) |*group, *other| {
        if (!std.mem.eql(u8, group.slice(), other.slice())) return false;
    }

    return true;
}

fn entries_same(context: void, first: []const Entry, second: []const Entry) bool {
    assert(first.len <= clips_max);
    assert(second.len <= clips_max);

    if (first.len != second.len) return false;

    for (first, second) |*entry, *other| {
        if (!Entry.same(context, entry, other)) return false;
    }

    return true;
}

pub fn find(library: *const ClipLibrary, name: []const u8) ?u32 {
    assert(library.count <= clips_max);
    assert(name.len <= Name.capacity_max);

    for (library.entries[0..library.count], 0..) |*entry, index| {
        if (!std.mem.eql(u8, entry.name.slice(), name)) continue;

        const result: u32 = @intCast(index);

        assert(result < library.count);

        return result;
    }

    return null;
}

pub fn chosen(library: *const ClipLibrary, wanted: []const u8) ?u32 {
    assert(library.count <= clips_max);
    assert(wanted.len <= Name.capacity_max);

    if (library.count == 0) return null;

    const result = library.find(wanted) orelse 0;

    assert(result < library.count);

    return result;
}

pub fn selection_of(library: *const ClipLibrary, wanted: []const u8, selection: *Selection) void {
    assert(library.count <= clips_max);
    assert(wanted.len <= Name.capacity_max);

    const index = library.chosen(wanted) orelse {
        selection.* = .none;

        return;
    };

    const entry = &library.entries[index];

    selection.inode = entry.inode;
    selection.modified = entry.modified;
    selection.size = entry.size;
    library.path_of(index, &selection.path);

    assert(std.mem.endsWith(u8, selection.path.slice(), entry.name.slice()));
}

pub fn path_of(library: *const ClipLibrary, index: u32, path: *Path) void {
    assert(index < library.count);
    assert(library.directory.count() > 0);

    const directory = library.directory.slice();
    const name = library.entries[index].name.slice();

    path.* = .empty;

    path.print("{s}/{s}", .{ directory, name }) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    assert(path.count() == directory.len + 1 + name.len);
}

pub fn name_valid(name: []const u8) bool {
    if (name.len > name_bytes_max) return false;

    const slash = std.mem.findScalar(u8, name, '/') orelse return file_name_valid(name);

    if (!group_valid(name[0..slash])) return false;

    return file_name_valid(name[slash + 1 ..]);
}

pub fn file_name_valid(name: []const u8) bool {
    if (name.len <= extension.len) return false;
    if (name.len > file_name_bytes_max) return false;
    if (name[0] == '.') return false;
    if (!std.ascii.endsWithIgnoreCase(name, extension)) return false;

    return text_valid(name);
}

pub fn group_valid(name: []const u8) bool {
    if (name.len == 0) return false;
    if (name.len > group_bytes_max) return false;
    if (name[0] == '.') return false;

    return text_valid(name);
}

fn text_valid(text: []const u8) bool {
    assert(text.len > 0);
    assert(text.len <= name_bytes_max);

    for (text) |byte| {
        if (byte < 0x20) return false;
        if (byte == 0x7f) return false;
        if (byte == '/') return false;
    }

    return std.unicode.utf8ValidateSlice(text);
}

pub fn file_of(name: []const u8) []const u8 {
    assert(name_valid(name));

    const slash = std.mem.findScalarLast(u8, name, '/') orelse return name;
    const result = name[slash + 1 ..];

    assert(file_name_valid(result));

    return result;
}

pub fn label_of(name: []const u8, label: *Label) void {
    assert(name_valid(name));

    const file = file_of(name);

    assert(file.len > extension.len);

    const stem = file[0 .. file.len - extension.len];
    var buffer: [file_name_bytes_max]u8 = undefined;
    const words = if (lowercase(stem)) words_of(stem, &buffer) else stem;
    const spelled = if (words.len == 0) stem else words;
    const length = boundary_floor(spelled, label_bytes_max);

    label.set(spelled[0..length]) catch |err| switch (err) {
        error.Overflow => unreachable,
    };

    assert(label.count() > 0);
    assert(std.unicode.utf8ValidateSlice(label.slice()));
}

fn lowercase(stem: []const u8) bool {
    assert(stem.len > 0);
    assert(stem.len < file_name_bytes_max);

    for (stem) |byte| {
        if (std.ascii.isUpper(byte)) return false;
    }

    return true;
}

fn words_of(stem: []const u8, buffer: *[file_name_bytes_max]u8) []const u8 {
    assert(stem.len > 0);
    assert(stem.len <= buffer.len);

    var length: u32 = 0;
    var starting = true;

    for (stem) |byte| {
        if (std.mem.findScalar(u8, separators, byte) != null) {
            starting = true;

            continue;
        }

        if (starting) {
            if (length > 0) {
                buffer[length] = ' ';
                length += 1;
            }
        }

        buffer[length] = if (starting) std.ascii.toUpper(byte) else byte;
        length += 1;
        starting = false;
    }

    assert(length <= stem.len);

    return buffer[0..length];
}

fn boundary_floor(text: []const u8, limit: u32) u32 {
    assert(std.unicode.utf8ValidateSlice(text));
    assert(limit > utf8_continuation_bytes_max);

    var result: u32 = @intCast(@min(text.len, limit));

    if (result < text.len) {
        for (0..utf8_continuation_bytes_max) |_| {
            if ((text[result] & 0xc0) != 0x80) break;

            result -= 1;
        }
    }

    assert(result > 0);
    assert(result <= limit);
    assert(result == text.len or (text[result] & 0xc0) != 0x80);

    return result;
}

const testing = std.testing;

test "a clip's label is its name in words, or its own spelling when it has capitals" {
    const Case = struct {
        label: []const u8,
        name: []const u8,
    };

    const cases = [_]Case{
        .{ .label = "Morgan Freeman", .name = "morgan-freeman.wav" },
        .{ .label = "Samuel L Jackson", .name = "samuel_l_jackson.WAV" },
        .{ .label = "Cher", .name = "cher.wav" },
        .{ .label = "Shaquille O'Neal", .name = "Shaquille O'Neal.wav" },
        .{ .label = "DJ-khaled", .name = "DJ-khaled.wav" },
        .{ .label = "Two Words", .name = "two--words.wav" },
        .{ .label = "Trailing", .name = "trailing-.wav" },
        .{ .label = "--", .name = "--.wav" },
        .{ .label = "élodie Lefèvre", .name = "élodie-lefèvre.wav" },
        .{ .label = "Take 2", .name = "take 2.wav" },
        .{ .label = "Morgan Freeman", .name = "Celebrities/morgan-freeman.wav" },
        .{ .label = "MrBeast", .name = "creators/MrBeast.wav" },
    };

    for (cases) |case| {
        var label: Label = .empty;

        label_of(case.name, &label);

        try testing.expectEqualStrings(case.label, label.slice());
    }
}

test "a long label stops at its limit on a whole character" {
    const letters: [80]u8 = @splat('a');
    const crosses: [63]u8 = @splat('x');
    const plain = letters ++ ".wav";
    const accented = crosses ++ "é" ++ "yy.wav";

    var label: Label = .empty;

    label_of(plain, &label);

    try testing.expectEqualStrings("A" ++ letters[0..63], label.slice());

    label_of(accented, &label);

    try testing.expectEqualStrings("X" ++ crosses[0..62], label.slice());
    try testing.expect(std.unicode.utf8ValidateSlice(label.slice()));
}

test "any clip name gets a short, valid, non-empty label that keeps its own spelling or words" {
    const pieces = [_][]const u8{ "a", "z", "Q", "M", "0", "-", "_", " ", ".", "'", "é", "ß", "語" };

    var prng: std.Random.DefaultPrng = .init(0x1abe1_5eed);
    const random = prng.random();
    var checked: u32 = 0;

    for (0..2000) |_| {
        var buffer: [file_name_bytes_max + 8]u8 = undefined;
        var length: u32 = 0;
        const count = random.intRangeAtMost(u32, 1, 90);

        for (0..count) |_| {
            const piece = pieces[random.uintLessThan(u32, pieces.len)];

            if (length + piece.len + extension.len > buffer.len) break;

            @memcpy(buffer[length..][0..piece.len], piece);
            length += @intCast(piece.len);
        }

        @memcpy(buffer[length..][0..extension.len], extension);

        const name = buffer[0 .. length + extension.len];

        if (!name_valid(name)) continue;

        var label: Label = .empty;

        label_of(name, &label);

        const spelled = label.slice();
        const stem = name[0..length];

        try testing.expect(spelled.len > 0);
        try testing.expect(spelled.len <= label_bytes_max);
        try testing.expect(std.unicode.utf8ValidateSlice(spelled));

        if (lowercase(stem)) {
            const words = std.mem.findAny(u8, stem, "az0.'\xc3\xc5\xe8") != null;

            if (words) try testing.expect(std.mem.findAny(u8, spelled, "-_") == null);
            if (words) try testing.expect(std.mem.find(u8, spelled, "  ") == null);
        } else {
            try testing.expect(std.mem.startsWith(u8, stem, spelled));
        }

        checked += 1;
    }

    try testing.expect(checked > 1000);
}

test "only a visible WAV name, alone or in one visible folder, is a clip name" {
    const stem: [252]u8 = @splat('a');
    const long = stem ++ ".wav";
    const widest_group: [group_bytes_max]u8 = @splat('g');
    const widest_file: [file_name_bytes_max - extension.len]u8 = @splat('f');
    const widest = widest_group ++ "/" ++ widest_file ++ ".wav";
    const wide_group = widest_group ++ "g/clip.wav";

    const valid = [_][]const u8{
        "a.wav",
        "Clip.WAV",
        "Morgan Freeman.wav",
        "é.wav",
        "folder/clip.wav",
        "Celebrities/Morgan Freeman.wav",
        widest,
    };

    const invalid = [_][]const u8{
        "",
        ".wav",
        ".hidden.wav",
        "notes.txt",
        "clip.wav.txt",
        "../clip.wav",
        "/clip.wav",
        "folder/",
        "folder/.wav",
        "folder/.hidden.wav",
        "folder/notes.txt",
        ".hidden/clip.wav",
        "a/b/clip.wav",
        "folder//clip.wav",
        "line\nbreak.wav",
        "delete\x7f.wav",
        "\xff\xfe.wav",
        "fold\x00er/clip.wav",
        long,
        wide_group,
    };

    try testing.expectEqual(@as(usize, name_bytes_max), widest.len);

    for (valid) |name| try testing.expect(name_valid(name));
    for (invalid) |name| try testing.expect(!name_valid(name));
}

const Clip = struct {
    data: []const u8,
    name: []const u8,
};

const Fixture = struct {
    buffer: [128]u8,
    path: []const u8,
    temporary: testing.TmpDir,

    fn open(fixture: *Fixture) !void {
        fixture.temporary = testing.tmpDir(.{ .iterate = false });
        errdefer fixture.temporary.cleanup();

        const sub_path = &fixture.temporary.sub_path;

        fixture.path = try std.mem.print(&fixture.buffer, ".zig-cache/tmp/{s}", .{sub_path});
    }

    fn close(fixture: *Fixture) void {
        fixture.temporary.cleanup();
    }

    fn folder(fixture: *const Fixture, name: []const u8) !void {
        assert(name.len > 0);

        try fixture.temporary.dir.createDirPath(testing.io, name);
    }

    fn write(fixture: *const Fixture, clip: *const Clip) !void {
        assert(clip.name.len > 0);
        assert(clip.data.len > 0);

        const options: std.Io.Dir.WriteFileOptions = .{ .data = clip.data, .sub_path = clip.name };

        try fixture.temporary.dir.writeFile(testing.io, options);
    }
};

fn names_expect(library: *const ClipLibrary, names: []const []const u8) !void {
    try testing.expectEqual(names.len, library.count);

    for (library.entries[0..library.count], names) |*entry, name| {
        try testing.expectEqualStrings(name, entry.name.slice());
    }
}

fn groups_expect(library: *const ClipLibrary, names: []const []const u8) !void {
    try testing.expectEqual(names.len, library.group_count);

    for (library.groups[0..library.group_count], names) |*group, name| {
        try testing.expectEqualStrings(name, group.slice());
    }
}

test "a scan lists the readable WAV files in label order and skips everything else" {
    var fixture: Fixture = undefined;

    try fixture.open();
    defer fixture.close();

    try fixture.write(&.{ .data = "two", .name = "b-two.wav" });
    try fixture.write(&.{ .data = "one", .name = "A One.WAV" });
    try fixture.write(&.{ .data = "three", .name = "c.wav" });
    try fixture.write(&.{ .data = "hidden", .name = ".hidden.wav" });
    try fixture.write(&.{ .data = "notes", .name = "notes.txt" });
    try fixture.folder("folder.wav");

    const link_flags: std.Io.Dir.SymLinkFlags = .{ .is_directory = false };

    try fixture.temporary.dir.symLink(testing.io, "b-two.wav", "link.wav", link_flags);
    try fixture.temporary.dir.symLink(testing.io, "missing.wav", "gone.wav", link_flags);

    var library: ClipLibrary = .empty;

    testing.log_level = .err;
    defer testing.log_level = .warn;

    try library.scan(testing.io, fixture.path);
    try names_expect(&library, &.{ "A One.WAV", "b-two.wav", "c.wav", "link.wav" });

    const labels = [_][]const u8{ "A One", "B Two", "C", "Link" };
    const sizes = [_]u64{ 3, 3, 5, 3 };

    for (library.entries[0..library.count], labels, sizes) |*entry, label, size| {
        try testing.expectEqualStrings(label, entry.label.slice());
        try testing.expectEqual(size, entry.size);
        try testing.expectEqual(@as(u8, 0), entry.group);
    }

    try testing.expectEqual(library.entries[1].inode, library.entries[3].inode);
}

test "a scan lists the top level first, then each folder's clips under the folder's name" {
    var fixture: Fixture = undefined;

    try fixture.open();
    defer fixture.close();

    try fixture.folder("Creators");
    try fixture.folder("Celebrities/Nested");
    try fixture.folder(".hidden");
    try fixture.folder("Empty");
    try fixture.write(&.{ .data = "zed", .name = "Zed.wav" });
    try fixture.write(&.{ .data = "beast", .name = "Creators/MrBeast.wav" });
    try fixture.write(&.{ .data = "morgan", .name = "Celebrities/morgan-freeman.wav" });
    try fixture.write(&.{ .data = "cher", .name = "Celebrities/cher.wav" });
    try fixture.write(&.{ .data = "notes", .name = "Celebrities/notes.txt" });
    try fixture.write(&.{ .data = "deep", .name = "Celebrities/Nested/deep.wav" });
    try fixture.write(&.{ .data = "hidden", .name = ".hidden/secret.wav" });

    var library: ClipLibrary = .empty;

    testing.log_level = .err;
    defer testing.log_level = .warn;

    try library.scan(testing.io, fixture.path);

    try names_expect(&library, &.{
        "Zed.wav",
        "Celebrities/cher.wav",
        "Celebrities/morgan-freeman.wav",
        "Creators/MrBeast.wav",
    });

    try groups_expect(&library, &.{ "Celebrities", "Creators", "Empty" });

    const labels = [_][]const u8{ "Zed", "Cher", "Morgan Freeman", "MrBeast" };
    const groups = [_]u8{ 0, 1, 1, 2 };

    for (library.entries[0..library.count], labels, groups) |*entry, label, group| {
        try testing.expectEqualStrings(label, entry.label.slice());
        try testing.expectEqual(group, entry.group);
    }

    var selection: Selection = undefined;

    library.selection_of("Celebrities/cher.wav", &selection);

    try testing.expect(std.mem.endsWith(u8, selection.path.slice(), "/Celebrities/cher.wav"));
    try testing.expectEqual(@as(u64, 4), selection.size);
}

test "a folder of more groups than the menu holds keeps the first in name order" {
    var fixture: Fixture = undefined;

    try fixture.open();
    defer fixture.close();

    const total: u32 = groups_max + 2;

    for (0..total) |number| {
        var folder_buffer: [32]u8 = undefined;
        var clip_buffer: [64]u8 = undefined;
        const folder = try std.mem.print(&folder_buffer, "group-{d:0>2}", .{total - 1 - number});
        const clip = try std.mem.print(&clip_buffer, "{s}/clip.wav", .{folder});

        try fixture.folder(folder);
        try fixture.write(&.{ .data = "clip", .name = clip });
    }

    var library: ClipLibrary = .empty;

    testing.log_level = .err;
    defer testing.log_level = .warn;

    try library.scan(testing.io, fixture.path);
    try testing.expectEqual(groups_max, library.group_count);
    try testing.expectEqual(groups_max, library.count);

    const groups = library.groups[0..library.group_count];
    const entries = library.entries[0..library.count];

    for (groups, entries, 0..) |*group, *entry, index| {
        var buffer: [32]u8 = undefined;
        const expected = try std.mem.print(&buffer, "group-{d:0>2}", .{index});

        try testing.expectEqualStrings(expected, group.slice());
        try testing.expectEqual(@as(u8, @intCast(index + 1)), entry.group);
        try testing.expect(std.mem.startsWith(u8, entry.name.slice(), expected));
    }
}

test "a directory of more clips than the menu holds keeps the first in label order" {
    var fixture: Fixture = undefined;

    try fixture.open();
    defer fixture.close();

    const total: u32 = clips_max + 6;
    var order: [total]u32 = undefined;

    for (&order, 0..) |*number, index| number.* = @intCast(index);

    var prng: std.Random.DefaultPrng = .init(0x5eed);

    prng.random().shuffle(u32, &order);

    for (order) |number| {
        var buffer: [32]u8 = undefined;
        const name = try std.mem.print(&buffer, "clip-{d:0>3}.wav", .{number});

        try fixture.write(&.{ .data = "clip", .name = name });
    }

    var library: ClipLibrary = .empty;

    testing.log_level = .err;
    defer testing.log_level = .warn;

    try library.scan(testing.io, fixture.path);
    try testing.expectEqual(clips_max, library.count);

    for (library.entries[0..library.count], 0..) |*entry, index| {
        var buffer: [32]u8 = undefined;
        const label = try std.mem.print(&buffer, "Clip {d:0>3}", .{index});

        try testing.expectEqualStrings(label, entry.label.slice());
    }
}

test "a missing directory reads as no clips" {
    var library: ClipLibrary = .empty;

    testing.log_level = .err;
    defer testing.log_level = .warn;

    const scanned = library.scan(testing.io, ".zig-cache/tmp/clip-library-absent");

    try testing.expectError(error.DirectoryUnreadable, scanned);
    try testing.expectEqual(@as(u32, 0), library.count);
    try testing.expectEqual(@as(u32, 0), library.group_count);
}

test "adopting a scan bumps the generation only when a clip came, went, or changed" {
    var fixture: Fixture = undefined;

    try fixture.open();
    defer fixture.close();

    try fixture.write(&.{ .data = "first", .name = "first.wav" });
    try fixture.write(&.{ .data = "second", .name = "second.wav" });

    var library: ClipLibrary = .empty;
    var scanned: ClipLibrary = .empty;

    try scanned.scan(testing.io, fixture.path);
    try testing.expect(library.adopt(&scanned));
    try testing.expectEqual(@as(u32, 1), library.generation);

    try scanned.scan(testing.io, fixture.path);
    try testing.expect(!library.adopt(&scanned));
    try testing.expectEqual(@as(u32, 1), library.generation);

    try fixture.write(&.{ .data = "second, recut longer", .name = "second.wav" });
    try scanned.scan(testing.io, fixture.path);
    try testing.expect(library.adopt(&scanned));
    try testing.expectEqual(@as(u32, 2), library.generation);
    try testing.expectEqual(@as(u64, 20), library.entries[1].size);

    try fixture.temporary.dir.deleteFile(testing.io, "first.wav");
    try scanned.scan(testing.io, fixture.path);
    try testing.expect(library.adopt(&scanned));
    try names_expect(&library, &.{"second.wav"});
    try testing.expectEqual(@as(u32, 3), library.generation);
}

test "renaming a folder renames its clips and bumps the generation" {
    var fixture: Fixture = undefined;

    try fixture.open();
    defer fixture.close();

    try fixture.folder("Celebrities");
    try fixture.write(&.{ .data = "cher", .name = "Celebrities/cher.wav" });

    var library: ClipLibrary = .empty;
    var scanned: ClipLibrary = .empty;

    try scanned.scan(testing.io, fixture.path);
    try testing.expect(library.adopt(&scanned));
    try names_expect(&library, &.{"Celebrities/cher.wav"});

    try fixture.temporary.dir.rename("Celebrities", fixture.temporary.dir, "Famous", testing.io);
    try scanned.scan(testing.io, fixture.path);
    try testing.expect(library.adopt(&scanned));
    try names_expect(&library, &.{"Famous/cher.wav"});
    try groups_expect(&library, &.{"Famous"});
    try testing.expectEqual(@as(u32, 2), library.generation);

    try fixture.folder("Empty");
    try scanned.scan(testing.io, fixture.path);
    try testing.expect(library.adopt(&scanned));
    try groups_expect(&library, &.{ "Empty", "Famous" });
    try testing.expectEqual(@as(u8, 2), library.entries[0].group);
}

test "the chosen clip is the wanted one, else the first, else none" {
    var fixture: Fixture = undefined;

    try fixture.open();
    defer fixture.close();

    var library: ClipLibrary = .empty;

    try testing.expectEqual(@as(?u32, null), library.chosen("anything.wav"));

    try fixture.write(&.{ .data = "alpha", .name = "alpha.wav" });
    try fixture.write(&.{ .data = "beta", .name = "beta.wav" });
    try library.scan(testing.io, fixture.path);

    try testing.expectEqual(@as(?u32, 1), library.chosen("beta.wav"));
    try testing.expectEqual(@as(?u32, 0), library.chosen("gone.wav"));
    try testing.expectEqual(@as(?u32, 0), library.chosen(""));
    try testing.expectEqual(@as(?u32, null), library.find("gone.wav"));

    var path: Path = .empty;
    var expected: [256]u8 = undefined;

    library.path_of(1, &path);

    const joined = try std.mem.print(&expected, "{s}/beta.wav", .{fixture.path});

    try testing.expectEqualStrings(joined, path.slice());
}

test "a selection names the chosen clip's file and changes when that file does" {
    var fixture: Fixture = undefined;

    try fixture.open();
    defer fixture.close();

    var library: ClipLibrary = .empty;
    var first: Selection = undefined;

    library.selection_of("alpha.wav", &first);

    try testing.expect(Selection.same({}, &first, &Selection.none));

    try fixture.write(&.{ .data = "alpha", .name = "alpha.wav" });
    try fixture.write(&.{ .data = "beta", .name = "beta.wav" });
    try library.scan(testing.io, fixture.path);

    library.selection_of("beta.wav", &first);

    var second: Selection = undefined;

    library.selection_of("beta.wav", &second);

    try testing.expect(Selection.same({}, &first, &second));
    try testing.expect(std.mem.endsWith(u8, first.path.slice(), "/beta.wav"));
    try testing.expectEqual(@as(u64, 4), first.size);

    try fixture.write(&.{ .data = "alpha, recut", .name = "alpha.wav" });
    try library.scan(testing.io, fixture.path);

    library.selection_of("beta.wav", &second);

    try testing.expect(Selection.same({}, &first, &second));

    try fixture.write(&.{ .data = "beta, recut", .name = "beta.wav" });
    try library.scan(testing.io, fixture.path);

    library.selection_of("beta.wav", &second);

    try testing.expect(!Selection.same({}, &first, &second));

    library.selection_of("gone.wav", &second);

    try testing.expect(std.mem.endsWith(u8, second.path.slice(), "/alpha.wav"));
}
