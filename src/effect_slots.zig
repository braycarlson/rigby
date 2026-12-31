const std = @import("std");

const assert = std.debug.assert;

pub const Error = error{EffectsExhausted};

pub const Class = struct {
    bytes: [length_max]u8,
    length: u8,

    pub const length_max: u32 = 64;

    pub fn of(text: []const u8) ?Class {
        if (text.len == 0) return null;
        if (text.len > length_max) return null;

        var result: Class = .{ .bytes = @splat(0), .length = @intCast(text.len) };

        @memcpy(result.bytes[0..text.len], text);

        assert(result.slice().len == text.len);

        return result;
    }

    pub fn eql(class: *const Class, other: *const Class) bool {
        assert(class.length > 0);
        assert(other.length > 0);

        return std.ascii.eqlIgnoreCase(class.slice(), other.slice());
    }

    pub fn slice(class: *const Class) []const u8 {
        assert(class.length > 0);
        assert(class.length <= length_max);

        return class.bytes[0..class.length];
    }

    fn family(class: *const Class) []const u8 {
        assert(class.length > version_length);
        assert(class.length <= length_max);

        return class.bytes[0 .. class.length - version_length];
    }

    fn belongs(class: *const Class, wanted: []const u8) bool {
        assert(class.length > 0);
        assert(wanted.len > 0);

        if (class.length != wanted.len + version_length) return false;

        return std.ascii.eqlIgnoreCase(class.bytes[0..wanted.len], wanted);
    }
};

pub const Classes = struct {
    count: u32,
    items: [count_max]Class,

    pub const count_max: u32 = 16;

    pub const empty: Classes = .{
        .count = 0,
        .items = @splat(.{ .bytes = @splat(0), .length = 0 }),
    };

    pub fn append(classes: *Classes, class: *const Class) Error!void {
        assert(class.length > 0);
        assert(classes.count <= count_max);

        if (classes.contains(class)) return;
        if (classes.count == count_max) return error.EffectsExhausted;

        classes.items[classes.count] = class.*;
        classes.count += 1;

        assert(classes.contains(class));
    }

    pub fn append_all(classes: *Classes, others: *const Classes) Error!void {
        assert(classes.count <= count_max);
        assert(others.count <= count_max);

        for (others.slice()) |*class| try classes.append(class);
    }

    pub fn contains(classes: *const Classes, class: *const Class) bool {
        assert(class.length > 0);
        assert(classes.count <= count_max);

        for (classes.slice()) |*item| {
            if (item.eql(class)) return true;
        }

        return false;
    }

    pub fn eql(classes: *const Classes, other: *const Classes) bool {
        assert(classes.count <= count_max);
        assert(other.count <= count_max);

        if (classes.count != other.count) return false;

        for (classes.slice(), other.slice()) |*item, *other_item| {
            if (!item.eql(other_item)) return false;
        }

        return true;
    }

    pub fn slice(classes: *const Classes) []const Class {
        assert(classes.count <= count_max);
        comptime assert(count_max > 0);

        return classes.items[0..classes.count];
    }

    fn find(classes: *const Classes, family: []const u8) ?*const Class {
        assert(family.len > 0);
        assert(classes.count <= count_max);

        for (classes.slice()) |*item| {
            if (item.belongs(family)) return item;
        }

        return null;
    }

    fn without(classes: *const Classes, family: []const u8) Classes {
        assert(family.len > 0);

        var result: Classes = .empty;

        for (classes.slice()) |*item| {
            if (item.belongs(family)) continue;

            result.items[result.count] = item.*;
            result.count += 1;
        }

        assert(result.count <= classes.count);

        return result;
    }
};

pub const Property = enum {
    endpoint,
    endpoint_modes,
    endpoints,
    stream,
    stream_modes,

    pub fn single(property: Property) bool {
        comptime assert(properties.len == 5);

        return switch (property) {
            .endpoint, .stream => true,
            .endpoint_modes, .endpoints, .stream_modes => false,
        };
    }
};

pub const Layout = struct {
    values: std.EnumArray(Property, Classes),

    pub const empty: Layout = .{ .values = .initFill(.empty) };

    pub fn eql(layout: *const Layout, other: *const Layout) bool {
        comptime assert(properties.len > 0);

        for (properties) |property| {
            if (!layout.get(property).eql(other.get(property))) return false;
        }

        return true;
    }

    pub fn get(layout: *const Layout, property: Property) *const Classes {
        const result = layout.values.getPtrConst(property);

        assert(result.count <= Classes.count_max);

        if (property.single()) assert(result.count <= 1);

        return result;
    }

    pub fn set(layout: *Layout, property: Property, classes: *const Classes) void {
        assert(classes.count <= Classes.count_max);

        if (property.single()) assert(classes.count <= 1);

        layout.values.set(property, classes.*);
    }
};

pub const Company = enum {
    alone,
    shared,
};

pub const Phase = enum(u32) {
    absent = 0,
    shared_unsettled = 1,
    shared_settled = 2,
    alone_unsettled = 3,
    alone_settled = 4,

    pub fn settle(phase: Phase) Phase {
        assert(phase != .absent);

        const result: Phase = switch (phase.company()) {
            .alone => .alone_settled,
            .shared => .shared_settled,
        };

        assert(result.settled());

        return result;
    }

    pub fn settled(phase: Phase) bool {
        comptime assert(@typeInfo(Phase).@"enum".field_names.len == 5);

        return switch (phase) {
            .absent, .alone_unsettled, .shared_unsettled => false,
            .alone_settled, .shared_settled => true,
        };
    }

    fn company(phase: Phase) Company {
        assert(phase != .absent);

        return switch (phase) {
            .absent => unreachable,
            .alone_settled, .alone_unsettled => .alone,
            .shared_settled, .shared_unsettled => .shared,
        };
    }

    fn unsettled_of(wanted: Company) Phase {
        const result: Phase = switch (wanted) {
            .alone => .alone_unsettled,
            .shared => .shared_unsettled,
        };

        assert(!result.settled());
        assert(result.company() == wanted);

        return result;
    }
};

pub const Step = union(enum) {
    current: Value,
    phase: Phase,
    saved: Value,

    pub const Value = struct {
        classes: Classes,
        property: Property,
    };
};

pub const Plan = struct {
    count: u32,
    steps: [step_count_max]Step,

    pub const step_count_max: u32 = 3 * properties.len + 2;

    pub fn slice(plan: *const Plan) []const Step {
        assert(plan.count <= step_count_max);
        comptime assert(step_count_max > properties.len);

        return plan.steps[0..plan.count];
    }

    fn append(plan: *Plan, step: *const Step) void {
        assert(plan.count < step_count_max);

        plan.steps[plan.count] = step.*;
        plan.count += 1;

        assert(plan.count > 0);
    }
};

pub const Endpoint = struct {
    current: Layout,
    phase: Phase,
    post_mix: Classes,
    pre_mix: Classes,
    saved: Layout,
    staged: bool,

    pub const empty: Endpoint = .{
        .current = .empty,
        .phase = .absent,
        .post_mix = .empty,
        .pre_mix = .empty,
        .saved = .empty,
        .staged = false,
    };

    pub fn apply(endpoint: *Endpoint, step: *const Step) void {
        assert(endpoint.pre_mix.count <= 1);
        assert(endpoint.post_mix.count <= 1);

        switch (step.*) {
            .current => |*value| endpoint.current.set(value.property, &value.classes),
            .phase => |phase| endpoint.phase = phase,
            .saved => |*value| endpoint.saved.set(value.property, &value.classes),
        }
    }

    pub fn attach(
        endpoint: *const Endpoint,
        class: *const Class,
        company: Company,
        plan: *Plan,
    ) Error!void {
        assert(class.length > version_length);

        plan.count = 0;

        const original = endpoint.original_of(class);
        const wanted = try endpoint.compose(&original, class, company);
        const unsettled: Phase = .unsettled_of(company);
        var draft: Draft = .{ .endpoint = endpoint.*, .plan = plan };

        if (!endpoint.begun(unsettled, &original)) draft.original_write(&original);

        draft.saved_write(&original);
        draft.phase_write(unsettled);
        draft.layout_write(&wanted, &order_attach);

        assert(draft.endpoint.phase == unsettled);
        assert(draft.endpoint.current.eql(&wanted));
    }

    pub fn attached(endpoint: *const Endpoint, class: *const Class) bool {
        assert(class.length > version_length);

        if (!endpoint.phase.settled()) return false;

        const original = endpoint.original_of(class);

        const wanted = endpoint.compose(&original, class, endpoint.phase.company()) catch |err| {
            return switch (err) {
                error.EffectsExhausted => false,
            };
        };

        return endpoint.current.eql(&wanted);
    }

    fn begun(endpoint: *const Endpoint, unsettled: Phase, original: *const Layout) bool {
        assert(!unsettled.settled());
        assert(unsettled != .absent);

        if (endpoint.phase != unsettled) return false;

        return endpoint.saved.eql(original);
    }

    pub fn detach(endpoint: *const Endpoint, class: *const Class, plan: *Plan) void {
        assert(class.length > version_length);

        plan.count = 0;

        const original = endpoint.original_of(class);
        var draft: Draft = .{ .endpoint = endpoint.*, .plan = plan };

        draft.original_write(&original);
        draft.saved_write(&.empty);

        assert(draft.endpoint.phase == .absent);
        assert(draft.endpoint.current.eql(&original));
    }

    fn original_of(endpoint: *const Endpoint, class: *const Class) Layout {
        assert(class.length > version_length);

        const family = class.family();
        var result: Layout = .empty;

        for (properties) |property| {
            const theirs = endpoint.current.get(property).without(family);

            result.set(property, &theirs);
        }

        if (endpoint.phase == .absent) return result;

        const installed = endpoint.current.get(.endpoints).find(family) orelse class;

        const company = endpoint.phase.company();

        const ours = endpoint.compose(&endpoint.saved, installed, company) catch |err| {
            return switch (err) {
                error.EffectsExhausted => result,
            };
        };

        for (properties) |property| {
            if (!endpoint.written(property, &ours)) continue;

            result.set(property, endpoint.saved.get(property));
        }

        assert(result.get(.endpoints).find(family) == null);

        return result;
    }

    fn written(endpoint: *const Endpoint, property: Property, ours: *const Layout) bool {
        assert(endpoint.phase != .absent);
        assert(ours.get(.endpoints).count > 0);

        switch (property) {
            .endpoint, .endpoints => if (!endpoint.listed(ours)) return false,
            .endpoint_modes => {
                if (!endpoint.listed(ours)) return false;
                if (!endpoint.explained(.endpoint, ours)) return false;
                if (!endpoint.explained(.endpoints, ours)) return false;
            },
            .stream, .stream_modes => if (!endpoint.explained(.stream, ours)) return false,
        }

        if (!endpoint.phase.settled()) return endpoint.explained(property, ours);

        return endpoint.current.get(property).eql(ours.get(property));
    }

    fn listed(endpoint: *const Endpoint, ours: *const Layout) bool {
        assert(endpoint.phase != .absent);
        assert(ours.get(.endpoints).count > 0);

        if (!endpoint.phase.settled()) return true;

        return endpoint.current.get(.endpoints).contains(&ours.get(.endpoints).items[0]);
    }

    fn explained(endpoint: *const Endpoint, property: Property, ours: *const Layout) bool {
        assert(endpoint.phase != .absent);
        assert(ours.get(.endpoints).count > 0);

        const current = endpoint.current.get(property);

        if (current.eql(ours.get(property))) return true;

        return current.eql(endpoint.saved.get(property));
    }

    fn compose(
        endpoint: *const Endpoint,
        original: *const Layout,
        class: *const Class,
        company: Company,
    ) Error!Layout {
        assert(class.length > version_length);

        var endpoints: Classes = .empty;
        var endpoint_modes = original.get(.endpoint_modes).*;
        var others: Classes = .empty;

        try endpoints.append(class);
        try endpoint_modes.append(&mode_default);

        var result = original.*;

        result.set(.endpoint, &.empty);
        result.set(.endpoint_modes, &endpoint_modes);

        if (original.get(.endpoint).count > 0) {
            others = original.get(.endpoint).*;
        } else if (original.get(.endpoints).count > 0) {
            others = original.get(.endpoints).*;
        } else if (endpoint.legacy(original)) {
            var stream_modes = original.get(.stream_modes).*;

            if (endpoint.pre_mix.count > 0) try stream_modes.append(&mode_default);

            others = endpoint.post_mix;
            result.set(.stream, &endpoint.pre_mix);
            result.set(.stream_modes, &stream_modes);
        } else {
            assert(others.count == 0);
        }

        if (company == .shared) try endpoints.append_all(&others);

        result.set(.endpoints, &endpoints);

        assert(result.get(.endpoints).count > 0);

        return result;
    }

    fn legacy(endpoint: *const Endpoint, original: *const Layout) bool {
        assert(endpoint.pre_mix.count <= 1);
        assert(endpoint.post_mix.count <= 1);

        if (endpoint.staged) return false;

        return original.get(.stream).count == 0;
    }
};

const Draft = struct {
    endpoint: Endpoint,
    plan: *Plan,

    fn layout_write(draft: *Draft, target: *const Layout, order: []const Property) void {
        assert(order.len == properties.len);

        for (order) |property| {
            const classes = target.get(property);

            if (draft.endpoint.current.get(property).eql(classes)) continue;

            draft.write(&.{ .current = .{ .classes = classes.*, .property = property } });
        }

        assert(draft.endpoint.current.eql(target));
    }

    fn original_write(draft: *Draft, original: *const Layout) void {
        assert(draft.plan.count == 0);

        if (draft.endpoint.phase == .absent) {
            if (draft.endpoint.current.eql(original)) return;
        }

        draft.layout_write(original, &order_restore);
        draft.phase_write(.absent);

        assert(draft.endpoint.phase == .absent);
    }

    fn phase_write(draft: *Draft, phase: Phase) void {
        assert(draft.plan.count <= Plan.step_count_max);

        if (draft.endpoint.phase == phase) return;

        draft.write(&.{ .phase = phase });

        assert(draft.endpoint.phase == phase);
    }

    fn saved_write(draft: *Draft, target: *const Layout) void {
        assert(draft.plan.count <= Plan.step_count_max);

        for (properties) |property| {
            const classes = target.get(property);

            if (draft.endpoint.saved.get(property).eql(classes)) continue;

            draft.write(&.{ .saved = .{ .classes = classes.*, .property = property } });
        }

        assert(draft.endpoint.saved.eql(target));
    }

    fn write(draft: *Draft, step: *const Step) void {
        assert(draft.plan.count < Plan.step_count_max);

        draft.endpoint.apply(step);
        draft.plan.append(step);

        assert(draft.plan.count > 0);
    }
};

const mode_default = Class.of("{C18E2F7E-933D-4965-B7D1-1EEF228D2AF3}").?;

const order_attach = [_]Property{
    .endpoint_modes,
    .stream_modes,
    .stream,
    .endpoints,
    .endpoint,
};

const order_restore = [_]Property{
    .endpoint,
    .endpoint_modes,
    .stream,
    .stream_modes,
    .endpoints,
};

const version_length: u32 = 3;
pub const properties = std.enums.values(Property);

comptime {
    assert(Classes.count_max > 1);
    assert(mode_default.length == 38);
    assert(mode_default.length > version_length);
    assert(order_attach[order_attach.len - 1] == .endpoint);
    assert(order_restore[order_restore.len - 1] == .endpoints);
    assert(order_attach.len == properties.len);
    assert(order_restore.len == properties.len);
}

const testing = std.testing;

const class_first = Class.of("{8F2C5A64-3B1D-4E0A-9C47-7269676279E1}").?;
const class_second = Class.of("{8F2C5A64-3B1D-4E0A-9C47-7269676279E2}").?;

fn vendor_of(index: u32) Class {
    assert(index < 10);

    var text = "{5D1E0F3A-7C42-4B7E-9A51-524947425940}".*;

    text[text.len - 2] = '0' + @as(u8, @intCast(index));

    return Class.of(&text) orelse unreachable;
}

fn vendors_of(indices: []const u32) Error!Classes {
    assert(indices.len <= Classes.count_max);

    var result: Classes = .empty;

    for (indices) |index| try result.append(&vendor_of(index));

    assert(result.count <= indices.len);

    return result;
}

fn attach_all(endpoint: *Endpoint, class: *const Class) !void {
    assert(class.length > version_length);

    return attach_with(endpoint, class, .shared);
}

fn attach_with(endpoint: *Endpoint, class: *const Class, company: Company) !void {
    assert(class.length > version_length);

    var plan: Plan = undefined;

    try endpoint.attach(class, company, &plan);

    for (plan.slice()) |*step| endpoint.apply(step);

    try testing.expectEqual(Phase.unsettled_of(company), endpoint.phase);
    try testing.expect(!endpoint.attached(class));
    try endpoint.attach(class, company, &plan);
    try testing.expectEqual(@as(u32, 0), plan.count);

    endpoint.phase = endpoint.phase.settle();

    try testing.expect(endpoint.attached(class));
}

fn detach_all(endpoint: *Endpoint, class: *const Class) !void {
    assert(class.length > version_length);

    var plan: Plan = undefined;

    endpoint.detach(class, &plan);

    for (plan.slice()) |*step| endpoint.apply(step);

    try testing.expectEqual(Phase.absent, endpoint.phase);
    try testing.expect(endpoint.saved.eql(&.empty));
}

fn expect_vendors(expected: []const u32, classes: *const Classes) !void {
    assert(expected.len <= Classes.count_max);

    const wanted = try vendors_of(expected);

    assert(wanted.count == expected.len);

    try testing.expect(classes.eql(&wanted));
}

fn expect_behind_ours(expected: []const u32, endpoint: *const Endpoint) !void {
    assert(expected.len < Classes.count_max);

    const list = endpoint.current.get(.endpoints);

    try testing.expect(list.items[0].belongs(class_first.family()));
    try expect_vendors(expected, &list.without(class_first.family()));
    try testing.expectEqual(expected.len + 1, list.count);
}

test "a microphone without effects gets ours alone, and loses it without a trace" {
    var endpoint: Endpoint = .empty;

    try attach_all(&endpoint, &class_first);
    try expect_behind_ours(&.{}, &endpoint);
    try testing.expect(endpoint.current.get(.endpoint_modes).contains(&mode_default));

    try detach_all(&endpoint, &class_first);
    try testing.expect(endpoint.current.eql(&.empty));
}

test "a vendor's endpoint effect moves behind ours and returns to its own slot" {
    var endpoint: Endpoint = .empty;

    endpoint.current.set(.endpoint, &try vendors_of(&.{1}));
    endpoint.current.set(.endpoints, &try vendors_of(&.{ 2, 3 }));

    const original = endpoint.current;

    try attach_all(&endpoint, &class_first);
    try expect_behind_ours(&.{1}, &endpoint);
    try expect_vendors(&.{}, endpoint.current.get(.endpoint));

    try detach_all(&endpoint, &class_first);
    try testing.expect(endpoint.current.eql(&original));
}

test "a vendor's list of endpoint effects keeps its order behind ours" {
    var endpoint: Endpoint = .empty;

    endpoint.current.set(.endpoints, &try vendors_of(&.{ 3, 2 }));

    const original = endpoint.current;

    try attach_all(&endpoint, &class_first);
    try expect_behind_ours(&.{ 3, 2 }, &endpoint);

    try detach_all(&endpoint, &class_first);
    try testing.expect(endpoint.current.eql(&original));
}

test "the effects of an old driver move to the slots that replaced theirs" {
    var endpoint: Endpoint = .empty;

    endpoint.pre_mix = try vendors_of(&.{1});
    endpoint.post_mix = try vendors_of(&.{2});

    try attach_all(&endpoint, &class_first);
    try expect_behind_ours(&.{2}, &endpoint);
    try expect_vendors(&.{1}, endpoint.current.get(.stream));
    try testing.expect(endpoint.current.get(.stream_modes).contains(&mode_default));

    try detach_all(&endpoint, &class_first);
    try testing.expect(endpoint.current.eql(&.empty));

    endpoint.staged = true;

    try attach_all(&endpoint, &class_first);
    try expect_behind_ours(&.{}, &endpoint);
    try expect_vendors(&.{}, endpoint.current.get(.stream));
}

test "ours stays alone where the other effects keep it from running, and they come back" {
    var endpoint: Endpoint = .empty;

    endpoint.current.set(.endpoint, &try vendors_of(&.{1}));
    endpoint.current.set(.endpoint_modes, &try vendors_of(&.{7}));

    const original = endpoint.current;

    try attach_all(&endpoint, &class_first);
    try expect_behind_ours(&.{1}, &endpoint);

    try attach_with(&endpoint, &class_first, .alone);
    try expect_behind_ours(&.{}, &endpoint);
    try expect_vendors(&.{}, endpoint.current.get(.endpoint));
    try testing.expect(endpoint.saved.eql(&original));
    try testing.expect(!endpoint.attached(&class_second));

    try detach_all(&endpoint, &class_first);
    try testing.expect(endpoint.current.eql(&original));
}

test "a new version of ours takes the place of the old one" {
    var endpoint: Endpoint = .empty;

    endpoint.current.set(.endpoint, &try vendors_of(&.{4}));

    const original = endpoint.current;

    try attach_all(&endpoint, &class_first);
    try attach_all(&endpoint, &class_second);
    try expect_behind_ours(&.{4}, &endpoint);
    try testing.expect(endpoint.current.get(.endpoints).contains(&class_second));

    try detach_all(&endpoint, &class_second);
    try testing.expect(endpoint.current.eql(&original));
}

test "a driver that removes its effect does not get it back from us" {
    var endpoint: Endpoint = .empty;

    endpoint.current.set(.endpoint, &try vendors_of(&.{1}));
    endpoint.current.set(.endpoint_modes, &try vendors_of(&.{7}));

    try attach_all(&endpoint, &class_first);

    endpoint.current = .empty;

    try attach_all(&endpoint, &class_first);
    try expect_behind_ours(&.{}, &endpoint);

    try detach_all(&endpoint, &class_first);
    try testing.expect(endpoint.current.eql(&.empty));
}

test "a driver that adds its effect beside ours keeps the modes it runs in" {
    var beside: Endpoint = .empty;
    var behind: Endpoint = .empty;

    try attach_all(&beside, &class_first);
    try attach_all(&behind, &class_first);

    var list = behind.current.get(.endpoints).*;

    try list.append(&vendor_of(1));

    beside.current.set(.endpoint, &try vendors_of(&.{1}));
    behind.current.set(.endpoints, &list);

    try testing.expect(!beside.attached(&class_first));
    try attach_all(&beside, &class_first);
    try expect_behind_ours(&.{1}, &beside);
    try testing.expect(behind.attached(&class_first));

    try detach_all(&beside, &class_first);
    try expect_vendors(&.{1}, beside.current.get(.endpoint));
    try testing.expect(beside.current.get(.endpoint_modes).contains(&mode_default));

    try detach_all(&behind, &class_first);
    try expect_vendors(&.{1}, behind.current.get(.endpoints));
    try testing.expect(behind.current.get(.endpoint_modes).contains(&mode_default));
}

test "a full list of effects is refused and stays as it is" {
    var endpoint: Endpoint = .empty;
    var full: Classes = .empty;
    var plan: Plan = undefined;

    for (0..Classes.count_max) |index| {
        var text = "{5D1E0F3A-7C42-4B7E-9A51-524947425900}".*;

        text[text.len - 3] = 'A' + @as(u8, @intCast(index));

        const class = Class.of(&text) orelse return error.TestUnexpectedResult;

        try full.append(&class);
    }

    endpoint.current.set(.endpoints, &full);

    const refused = endpoint.attach(&class_first, .shared, &plan);

    try testing.expectError(error.EffectsExhausted, refused);
    try testing.expectEqual(@as(u32, 0), plan.count);

    endpoint.detach(&class_first, &plan);

    try testing.expectEqual(@as(u32, 0), plan.count);
}

const Operation = enum {
    attach,
    detach,
    driver_reset,
    driver_rewrite,
    interrupted_attach,
    interrupted_detach,
    vendor_write,
};

const Scenario = struct {
    attached: Layout,
    attached_model: Layout,
    endpoint: Endpoint,
    model: Layout,
    random: std.Random,

    fn init(random: std.Random) Error!Scenario {
        const layout = try layout_random(random);
        var endpoint: Endpoint = .empty;

        endpoint.current = layout;
        endpoint.staged = random.boolean();

        if (random.boolean()) endpoint.pre_mix = try vendors_of(&.{4});
        if (random.boolean()) endpoint.post_mix = try vendors_of(&.{9});

        assert(endpoint.phase == .absent);
        assert(endpoint.current.eql(&layout));

        return .{
            .attached = layout,
            .attached_model = layout,
            .endpoint = endpoint,
            .model = layout,
            .random = random,
        };
    }

    fn step(scenario: *Scenario, operation: Operation) !void {
        const endpoint = &scenario.endpoint;
        const class = if (scenario.random.boolean()) &class_first else &class_second;
        const company = scenario.random.enumValue(Company);
        var plan: Plan = undefined;

        assert(endpoint.pre_mix.count <= 1);
        assert(endpoint.post_mix.count <= 1);

        switch (operation) {
            .attach => {
                if (!endpoint.attached(class)) try attach_with(endpoint, class, company);

                scenario.attached_note(&endpoint.current);
            },
            .detach => try detach_all(endpoint, class),
            .driver_reset => {
                scenario.model = try layout_random(scenario.random);
                endpoint.current = scenario.model;
                endpoint.phase = .absent;
                endpoint.saved = .empty;
            },
            .driver_rewrite => try scenario.driver_rewrite(),
            .interrupted_attach => {
                var whole = endpoint.*;

                try attach_with(&whole, class, company);
                try endpoint.attach(class, company, &plan);

                const applied = scenario.apply_partly(&plan);

                if (attachment_begun(applied)) scenario.attached_note(&whole.current);
            },
            .interrupted_detach => {
                endpoint.detach(class, &plan);

                _ = scenario.apply_partly(&plan);
            },
            .vendor_write => try scenario.vendor_write(),
        }
    }

    fn attached_note(scenario: *Scenario, attached: *const Layout) void {
        assert(attached.get(.endpoint).count == 0);
        assert(attached.get(.endpoints).count > 0);

        scenario.attached = attached.*;
        scenario.attached_model = scenario.model;
    }

    fn apply_partly(scenario: *Scenario, plan: *const Plan) []const Step {
        assert(plan.count <= Plan.step_count_max);

        const count = scenario.random.uintAtMost(u32, plan.count);
        const result = plan.slice()[0..count];

        for (result) |*planned| scenario.endpoint.apply(planned);

        assert(scenario.endpoint.current.get(.endpoint).count <= 1);

        return result;
    }

    fn driver_rewrite(scenario: *Scenario) Error!void {
        const endpoint = &scenario.endpoint;
        const layout = try layout_random(scenario.random);

        const group: []const Property = if (scenario.random.boolean())
            &.{ .endpoint, .endpoint_modes, .endpoints }
        else
            &.{ .stream, .stream_modes };

        assert(group.len < properties.len);

        if (endpoint.phase == .alone_unsettled) return;
        if (endpoint.phase == .shared_unsettled) return;

        for (group) |property| {
            endpoint.current.set(property, layout.get(property));
            scenario.model.set(property, layout.get(property));
        }

        assert(endpoint.phase == .absent or endpoint.phase.settled());
    }

    fn vendor_write(scenario: *Scenario) Error!void {
        const endpoint = &scenario.endpoint;
        const layout = try layout_random(scenario.random);
        const property = scenario.random.enumValue(Property);
        const classes = layout.get(property);
        var written: Classes = .empty;

        assert(classes.count <= Classes.count_max);

        if (classes.contains(&mode_default)) return;

        if (property == .endpoint) {
            if (classes.count == 0) return;
        }

        const ours = endpoint.current.get(property).find(class_first.family());

        if (scenario.random.boolean()) try written.append_all(classes);
        if (ours) |class| try written.append(class);

        try written.append_all(classes);

        if (written.eql(endpoint.current.get(property))) return;

        const undone = written.eql(scenario.attached.get(property));
        const theirs = if (undone) scenario.attached_model.get(property) else classes;

        endpoint.current.set(property, &written);
        scenario.model.set(property, theirs);

        switch (property) {
            .endpoint, .endpoints => {
                const modes = if (scenario.modes_ours())
                    scenario.attached_model.get(.endpoint_modes)
                else
                    endpoint.current.get(.endpoint_modes);

                scenario.model.set(.endpoint_modes, modes);
            },
            .endpoint_modes, .stream_modes => {},
            .stream => {
                if (written.count == 0) endpoint.current.set(.stream_modes, &.empty);

                scenario.model.set(.stream_modes, endpoint.current.get(.stream_modes));
            },
        }

        assert(scenario.model.get(property).eql(theirs));
    }

    fn modes_ours(scenario: *const Scenario) bool {
        const endpoint = &scenario.endpoint;
        const modes = endpoint.current.get(.endpoint_modes);

        assert(modes.count <= Classes.count_max);

        if (endpoint.phase == .absent) return false;

        if (endpoint.phase.settled()) {
            const list = endpoint.current.get(.endpoints);

            if (list.find(class_first.family()) == null) return false;
        }

        if (!scenario.explained(.endpoint)) return false;
        if (!scenario.explained(.endpoints)) return false;

        return scenario.explained(.endpoint_modes);
    }

    fn explained(scenario: *const Scenario, property: Property) bool {
        const current = scenario.endpoint.current.get(property);

        assert(scenario.endpoint.phase != .absent);
        assert(current.count <= Classes.count_max);

        if (current.eql(scenario.attached.get(property))) return true;

        return current.eql(scenario.attached_model.get(property));
    }
};

fn attachment_begun(applied: []const Step) bool {
    assert(applied.len <= Plan.step_count_max);

    for (applied) |*step| {
        switch (step.*) {
            .current => |*value| {
                if (value.classes.find(class_first.family()) != null) return true;
            },
            .phase => |phase| if (phase != .absent) return true,
            .saved => {},
        }
    }

    return false;
}

fn layout_random(random: std.Random) Error!Layout {
    comptime assert(properties.len == 5);

    var result: Layout = .empty;

    for (properties) |property| {
        const count = random.uintAtMost(u32, if (property.single()) 1 else 3);
        const first: u32 = if (property == .stream) 5 else 0;
        var classes: Classes = .empty;

        for (0..count) |_| try classes.append(&vendor_of(first + random.uintLessThan(u32, 4)));

        result.set(property, &classes);
    }

    try modes_random(random, &result, .endpoint_modes, &.{ .endpoint, .endpoints });
    try modes_random(random, &result, .stream_modes, &.{.stream});

    assert(result.get(.endpoint).count <= 1);

    return result;
}

fn modes_random(
    random: std.Random,
    layout: *Layout,
    modes: Property,
    effects: []const Property,
) Error!void {
    assert(effects.len > 0);
    assert(!modes.single());

    var count: u32 = 0;

    for (effects) |property| count += layout.get(property).count;

    var classes: Classes = .empty;

    if (count > 0) {
        const choice = random.uintLessThan(u32, 3);

        if (choice > 0) try classes.append(&vendor_of(random.uintLessThan(u32, 4)));
        if (choice < 2) try classes.append(&mode_default);
    }

    layout.set(modes, &classes);

    assert((count > 0) == (classes.count > 0));
}

test "whatever a driver, a vendor or a crash does, removal leaves what they left" {
    const rounds: u32 = 4000;
    const steps_max: u32 = 12;

    for (0..rounds) |round| {
        var prng = std.Random.DefaultPrng.init(testing.random_seed +% round);
        const random = prng.random();
        var scenario = try Scenario.init(random);

        for (0..random.uintAtMost(u32, steps_max)) |_| {
            try scenario.step(random.enumValue(Operation));
        }

        const endpoint = &scenario.endpoint;

        try attach_all(endpoint, &class_second);
        try testing.expect(endpoint.current.get(.endpoint).count == 0);
        try testing.expect(endpoint.current.get(.endpoints).items[0].eql(&class_second));

        try detach_all(endpoint, &class_second);
        try testing.expect(endpoint.current.eql(&scenario.model));
    }
}
