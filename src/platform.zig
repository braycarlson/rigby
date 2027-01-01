const builtin = @import("builtin");

const EffectMixerType = @import("effect_mixer.zig").EffectMixerType;

pub const Fake = @import("platform/fake.zig");
pub const interface = @import("platform/interface.zig");

pub const Mixer = switch (builtin.target.os.tag) {
    .linux => @import("mantra").Mixer,
    .windows => EffectMixerType(@import("platform/windows.zig").Sound),
    else => @compileError("rigby: unsupported target OS"),
};

pub const Native = switch (builtin.target.os.tag) {
    .linux => @import("platform/linux.zig"),
    .windows => @import("platform/windows.zig"),
    else => @compileError("rigby: unsupported target OS"),
};
