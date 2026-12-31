const std = @import("std");

const Microphone = @import("microphone.zig");
const Saturation = @import("saturation.zig");

const assert = std.debug.assert;

pub const Controls = packed struct(u128) {
    bass_db: i5,
    ceiling_db: i5,
    compression_percent: u7,
    de_esser_attack_tenths: u7,
    de_esser_frequency_hundreds: u7,
    de_esser_ratio_tenths: u7,
    de_esser_release_ms: u7,
    de_esser_threshold_db: i7,
    gain_db: i5,
    gate_percent: u7,
    leveler_percent: u7,
    microphone_source: Microphone.Model,
    microphone_source_low_cut: bool,
    microphone_source_proximity_percent: u7,
    microphone_target: Microphone.Model,
    microphone_target_low_cut: bool,
    microphone_target_proximity_percent: u7,
    presence_db: i5,
    saturation_compander: bool,
    saturation_drive_percent: u7,
    saturation_tube: Saturation.Tube,
    treble_db: i5,
    warmth_db: i5,
    padding: u11 = 0,

    pub const neutral: Controls = .{
        .bass_db = 0,
        .ceiling_db = -1,
        .compression_percent = 0,
        .de_esser_attack_tenths = 10,
        .de_esser_frequency_hundreds = 60,
        .de_esser_ratio_tenths = 10,
        .de_esser_release_ms = 60,
        .de_esser_threshold_db = -30,
        .gain_db = 0,
        .gate_percent = 0,
        .leveler_percent = 0,
        .microphone_source = .bypass,
        .microphone_source_low_cut = false,
        .microphone_source_proximity_percent = 0,
        .microphone_target = .bypass,
        .microphone_target_low_cut = false,
        .microphone_target_proximity_percent = 0,
        .presence_db = 0,
        .saturation_compander = false,
        .saturation_drive_percent = 0,
        .saturation_tube = .velvet,
        .treble_db = 0,
        .warmth_db = 0,
    };

    pub fn get(controls: Controls, control: Control) i32 {
        assert(controls.valid());

        const result = controls.raw(control);

        assert(result >= range_of(control).minimum);
        assert(result <= range_of(control).maximum);

        return result;
    }

    pub fn set(controls: *Controls, control: Control, value: i32) void {
        assert(controls.valid());
        assert(value >= range_of(control).minimum);
        assert(value <= range_of(control).maximum);

        switch (control) {
            .bass => controls.bass_db = @intCast(value),
            .ceiling => controls.ceiling_db = @intCast(value),
            .compression => controls.compression_percent = @intCast(value),
            .de_esser_attack => controls.de_esser_attack_tenths = @intCast(value),
            .de_esser_frequency => controls.de_esser_frequency_hundreds = @intCast(value),
            .de_esser_ratio => controls.de_esser_ratio_tenths = @intCast(value),
            .de_esser_release => controls.de_esser_release_ms = @intCast(value),
            .de_esser_threshold => controls.de_esser_threshold_db = @intCast(value),
            .gain => controls.gain_db = @intCast(value),
            .gate => controls.gate_percent = @intCast(value),
            .leveler => controls.leveler_percent = @intCast(value),
            .microphone_source => controls.microphone_source = model_of(value),
            .microphone_source_low_cut => controls.microphone_source_low_cut = value != 0,
            .microphone_source_proximity => {
                controls.microphone_source_proximity_percent = @intCast(value);
            },
            .microphone_target => controls.microphone_target = model_of(value),
            .microphone_target_low_cut => controls.microphone_target_low_cut = value != 0,
            .microphone_target_proximity => {
                controls.microphone_target_proximity_percent = @intCast(value);
            },
            .presence => controls.presence_db = @intCast(value),
            .saturation_compander => controls.saturation_compander = value != 0,
            .saturation_drive => controls.saturation_drive_percent = @intCast(value),
            .saturation_tube => controls.saturation_tube = tube_of(value),
            .treble => controls.treble_db = @intCast(value),
            .warmth => controls.warmth_db = @intCast(value),
        }

        assert(controls.get(control) == value);
    }

    pub fn valid(controls: Controls) bool {
        assert(@bitSizeOf(Controls) == 128);
        assert(std.enums.values(Control).len == control_count);

        if (controls.padding != 0) return false;

        for (std.enums.values(Control)) |control| {
            const value = controls.raw(control);
            const range = range_of(control);

            if (value < range.minimum) return false;
            if (value > range.maximum) return false;
        }

        return true;
    }

    fn raw(controls: Controls, control: Control) i32 {
        assert(controls.padding == 0);
        assert(@bitSizeOf(Controls) == 128);
        assert(@backingInt(control) < control_count);

        return switch (control) {
            .bass => controls.bass_db,
            .ceiling => controls.ceiling_db,
            .compression => controls.compression_percent,
            .de_esser_attack => controls.de_esser_attack_tenths,
            .de_esser_frequency => controls.de_esser_frequency_hundreds,
            .de_esser_ratio => controls.de_esser_ratio_tenths,
            .de_esser_release => controls.de_esser_release_ms,
            .de_esser_threshold => controls.de_esser_threshold_db,
            .gain => controls.gain_db,
            .gate => controls.gate_percent,
            .leveler => controls.leveler_percent,
            .microphone_source => @backingInt(controls.microphone_source),
            .microphone_source_low_cut => @intFromBool(controls.microphone_source_low_cut),
            .microphone_source_proximity => controls.microphone_source_proximity_percent,
            .microphone_target => @backingInt(controls.microphone_target),
            .microphone_target_low_cut => @intFromBool(controls.microphone_target_low_cut),
            .microphone_target_proximity => controls.microphone_target_proximity_percent,
            .presence => controls.presence_db,
            .saturation_compander => @intFromBool(controls.saturation_compander),
            .saturation_drive => controls.saturation_drive_percent,
            .saturation_tube => @backingInt(controls.saturation_tube),
            .treble => controls.treble_db,
            .warmth => controls.warmth_db,
        };
    }

    fn model_of(value: i32) Microphone.Model {
        assert(value >= 0);
        assert(value < model_count);

        return @fromBackingInt(@as(u3, @intCast(value)));
    }

    fn tube_of(value: i32) Saturation.Tube {
        assert(value >= 0);
        assert(value < tube_count);

        return @fromBackingInt(@as(u1, @intCast(value)));
    }
};

pub const Control = enum(u8) {
    bass,
    ceiling,
    compression,
    de_esser_attack,
    de_esser_frequency,
    de_esser_ratio,
    de_esser_release,
    de_esser_threshold,
    gain,
    gate,
    leveler,
    microphone_source,
    microphone_source_low_cut,
    microphone_source_proximity,
    microphone_target,
    microphone_target_low_cut,
    microphone_target_proximity,
    presence,
    saturation_compander,
    saturation_drive,
    saturation_tube,
    treble,
    warmth,
};

pub const Preset = enum(u8) {
    bright,
    broadcast,
    natural,
    none,
    podcast,
    studio,
    vintage,
    warm,
};

pub const Range = struct {
    maximum: i32,
    minimum: i32,
};

pub const Setup = struct {
    low_cut: bool,
    model: Microphone.Model,
    proximity_percent: u7,
};

const Tone = struct {
    bass: i5 = 0,
    compression: u7 = 0,
    gate: u7 = 0,
    presence: i5 = 0,
    treble: i5 = 0,
    warmth: i5 = 0,
};

pub const ceiling_db_min: i32 = -12;
pub const decibels_max: i32 = 12;
pub const percent_max: i32 = 100;
const control_count: u32 = 23;
const model_count: u32 = @typeInfo(Microphone.Model).@"enum".field_names.len;
const tube_count: u32 = @typeInfo(Saturation.Tube).@"enum".field_names.len;

const preset_controls = std.EnumArray(Preset, Controls).init(.{
    .bright = controls_with(.{
        .bass = -2,
        .compression = 30,
        .gate = 20,
        .presence = 3,
        .treble = 5,
        .warmth = -1,
    }),
    .broadcast = broadcast: {
        var controls = controls_with(.{ .compression = 40, .gate = 30, .presence = 1 });

        controls.de_esser_ratio_tenths = 40;
        controls.leveler_percent = 40;
        controls.microphone_target = .dynamic;
        controls.microphone_target_low_cut = true;
        controls.microphone_target_proximity_percent = 75;
        controls.saturation_drive_percent = 20;

        break :broadcast controls;
    },
    .natural = controls_with(.{
        .compression = 20,
        .gate = 20,
        .presence = 1,
        .treble = 1,
        .warmth = 1,
    }),
    .none = .neutral,
    .podcast = controls_with(.{
        .bass = 2,
        .compression = 60,
        .gate = 40,
        .presence = 3,
        .treble = 1,
        .warmth = 2,
    }),
    .studio = controls_with(.{
        .bass = 1,
        .compression = 40,
        .gate = 30,
        .presence = 2,
        .treble = 2,
    }),
    .vintage = vintage: {
        var controls = controls_with(.{ .compression = 30, .gate = 20, .treble = -1, .warmth = 1 });

        controls.microphone_target = .ribbon;
        controls.microphone_target_proximity_percent = 20;
        controls.saturation_compander = true;
        controls.saturation_drive_percent = 40;

        break :vintage controls;
    },
    .warm = controls_with(.{
        .bass = 3,
        .compression = 30,
        .gate = 20,
        .presence = -1,
        .treble = -2,
        .warmth = 3,
    }),
});

comptime {
    @setEvalBranchQuota(100_000);

    assert(@bitSizeOf(Controls) == 128);
    assert(std.enums.values(Control).len == control_count);
    assert(model_count == 7);
    assert(tube_count == 2);
    assert(ceiling_db_min < Controls.neutral.ceiling_db);
    assert(Controls.neutral.valid());

    for (std.enums.values(Preset)) |preset| {
        const controls = preset_controls.get(preset);

        assert(controls.valid());
        assert(controls.ceiling_db == Controls.neutral.ceiling_db);
        assert(std.meta.eql(setup_of(controls), setup_of(Controls.neutral)));

        for (std.enums.values(Preset)) |other| {
            if (other != preset) assert(preset_controls.get(other) != controls);
        }
    }
}

pub fn controls_of(preset: Preset, setup: Setup) Controls {
    assert(setup.proximity_percent <= percent_max);
    assert((preset == .none) == (preset_controls.get(preset) == Controls.neutral));

    var result = preset_controls.get(preset);

    result.microphone_source = setup.model;
    result.microphone_source_low_cut = setup.low_cut;
    result.microphone_source_proximity_percent = setup.proximity_percent;

    assert(result.valid());
    assert(std.meta.eql(setup_of(result), setup));

    return result;
}

pub fn preset_of(controls: Controls) ?Preset {
    assert(controls.valid());
    assert(preset_controls.get(.none) == Controls.neutral);

    const setup = setup_of(controls);

    for (std.enums.values(Preset)) |preset| {
        if (controls_of(preset, setup) == controls) return preset;
    }

    return null;
}

pub fn range_of(control: Control) Range {
    assert(decibels_max > 0);
    assert(percent_max > 0);

    return switch (control) {
        .bass, .gain, .presence, .treble, .warmth => .{
            .maximum = decibels_max,
            .minimum = -decibels_max,
        },
        .ceiling => .{ .maximum = 0, .minimum = ceiling_db_min },
        .compression, .gate, .leveler, .saturation_drive => .{
            .maximum = percent_max,
            .minimum = 0,
        },
        .microphone_source_proximity, .microphone_target_proximity => .{
            .maximum = percent_max,
            .minimum = 0,
        },
        .de_esser_attack => .{ .maximum = 100, .minimum = 1 },
        .de_esser_frequency => .{ .maximum = 120, .minimum = 20 },
        .de_esser_ratio => .{ .maximum = 100, .minimum = 10 },
        .de_esser_release => .{ .maximum = 120, .minimum = 10 },
        .de_esser_threshold => .{ .maximum = 0, .minimum = -60 },
        .microphone_source, .microphone_target => .{ .maximum = model_count - 1, .minimum = 0 },
        .microphone_source_low_cut, .microphone_target_low_cut => .{ .maximum = 1, .minimum = 0 },
        .saturation_compander => .{ .maximum = 1, .minimum = 0 },
        .saturation_tube => .{ .maximum = tube_count - 1, .minimum = 0 },
    };
}

pub fn setup_of(controls: Controls) Setup {
    assert(controls.valid());
    assert(controls.microphone_source_proximity_percent <= percent_max);

    const result: Setup = .{
        .low_cut = controls.microphone_source_low_cut,
        .model = controls.microphone_source,
        .proximity_percent = controls.microphone_source_proximity_percent,
    };

    assert(result.model == controls.microphone_source);

    return result;
}

fn controls_with(tone: Tone) Controls {
    assert(@abs(tone.bass) <= decibels_max);
    assert(tone.compression <= percent_max);

    var result = Controls.neutral;

    result.bass_db = tone.bass;
    result.compression_percent = tone.compression;
    result.gate_percent = tone.gate;
    result.presence_db = tone.presence;
    result.treble_db = tone.treble;
    result.warmth_db = tone.warmth;

    return result;
}

const testing = std.testing;

test "every control round trips through set and get at both ends of its range" {
    for (std.enums.values(Control)) |control| {
        const range = range_of(control);
        var controls: Controls = .neutral;

        try testing.expect(range.minimum >= std.math.minInt(i8));
        try testing.expect(range.maximum <= std.math.maxInt(i8));
        try testing.expect(range.minimum <= Controls.neutral.get(control));
        try testing.expect(range.maximum >= Controls.neutral.get(control));

        for ([_]i32{ range.minimum, range.maximum }) |value| {
            controls.set(control, value);

            try testing.expectEqual(value, controls.get(control));
            try testing.expect(controls.valid());
        }
    }
}

test "padding and values just outside a range make the controls invalid" {
    var outside: Controls = .neutral;

    outside.padding = 1;

    try testing.expect(!outside.valid());

    outside = .neutral;
    outside.de_esser_ratio_tenths = 9;

    try testing.expect(!outside.valid());

    outside = .neutral;
    outside.ceiling_db = 1;

    try testing.expect(!outside.valid());

    outside = .neutral;
    outside.de_esser_frequency_hundreds = 121;

    try testing.expect(!outside.valid());

    outside = .neutral;
    outside.de_esser_attack_tenths = 0;

    try testing.expect(!outside.valid());

    outside = .neutral;
    outside.saturation_drive_percent = 101;

    try testing.expect(!outside.valid());
}

test "the old presets keep the new sections neutral, and Broadcast and Vintage use them" {
    for (std.enums.values(Preset)) |preset| {
        var controls = controls_of(preset, setup_of(.neutral));

        controls.bass_db = 0;
        controls.compression_percent = 0;
        controls.gate_percent = 0;
        controls.presence_db = 0;
        controls.treble_db = 0;
        controls.warmth_db = 0;

        const tone_only = switch (preset) {
            .bright, .natural, .none, .podcast, .studio, .warm => true,
            .broadcast, .vintage => false,
        };

        if (tone_only) {
            try testing.expectEqual(Controls.neutral, controls);
        } else {
            try testing.expect(controls != Controls.neutral);
        }
    }
}

test "a preset keeps the microphone you described, and is found again with it" {
    const setups = [_]Setup{
        .{ .low_cut = true, .model = .headset, .proximity_percent = 70 },
        .{ .low_cut = false, .model = .ribbon, .proximity_percent = 100 },
        .{ .low_cut = true, .model = .laptop, .proximity_percent = 0 },
    };

    for (std.enums.values(Preset)) |preset| {
        const plain = controls_of(preset, setup_of(.neutral));

        for (setups) |setup| {
            var controls = controls_of(preset, setup);

            try testing.expectEqual(setup, setup_of(controls));
            try testing.expectEqual(@as(?Preset, preset), preset_of(controls));

            controls.microphone_source = .bypass;
            controls.microphone_source_low_cut = false;
            controls.microphone_source_proximity_percent = 0;

            try testing.expectEqual(plain, controls);
        }
    }

    var custom = controls_of(.podcast, setups[0]);

    custom.treble_db += 1;

    try testing.expectEqual(@as(?Preset, null), preset_of(custom));
}
