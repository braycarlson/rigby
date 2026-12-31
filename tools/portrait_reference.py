# /// script
# requires-python = "==3.13.*"
# dependencies = ["numpy", "pillow", "scikit-image", "torch"]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cuda" }
#
# [[tool.uv.index]]
# name = "pytorch-cuda"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
import math
import sys
from pathlib import Path
from types import MappingProxyType

import numpy
import skimage.data
import torch
from PIL import Image
from torch import nn
from torch.nn import functional
from torch.nn.utils import spectral_norm

root = Path(__file__).resolve().parent.parent
model_directory = root / "models" / "liveportrait"
fixture_directory = root / "src" / "engine" / "fixtures"
extent = 128
crop_box = (60, 0, 390, 330)
keypoints = 21

poses = MappingProxyType({
    "source": (0.0, 0, 0),
    "reference": (4.0, 6, -4),
    "driving": (-9.0, -10, 8),
})


class SameBlock(nn.Module):
    def __init__(self, inputs: int, *, outputs: int, slope: float | None) -> None:
        assert inputs > 0
        assert outputs > 0

        if slope is not None:
            assert slope > 0

        super().__init__()
        self.conv = nn.Conv2d(inputs, outputs, 3, padding=1)
        self.norm = nn.BatchNorm2d(outputs)
        self.slope = slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4

        y = self.norm(self.conv(x))

        return functional.relu(y) if self.slope is None else functional.leaky_relu(y, self.slope)


class DownBlock(nn.Module):
    def __init__(self, inputs: int, *, outputs: int, volume: bool) -> None:
        assert inputs > 0
        assert outputs > 0

        super().__init__()
        self.conv = (nn.Conv3d if volume else nn.Conv2d)(inputs, outputs, 3, padding=1)
        self.norm = (nn.BatchNorm3d if volume else nn.BatchNorm2d)(outputs)
        self.volume = volume

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == self.conv.weight.ndim

        y = functional.relu(self.norm(self.conv(x)))

        if self.volume:
            return functional.avg_pool3d(y, (1, 2, 2))

        return functional.avg_pool2d(y, (2, 2))


class UpBlock(nn.Module):
    def __init__(self, inputs: int, *, outputs: int) -> None:
        assert inputs > 0
        assert outputs > 0

        super().__init__()
        self.conv = nn.Conv3d(inputs, outputs, 3, padding=1)
        self.norm = nn.BatchNorm3d(outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 5

        y = functional.interpolate(x, scale_factor=(1, 2, 2))

        return functional.relu(self.norm(self.conv(y)))


class ResidualVolume(nn.Module):
    def __init__(self, channels: int) -> None:
        assert channels > 0

        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm1 = nn.BatchNorm3d(channels)
        self.norm2 = nn.BatchNorm3d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 5

        y = self.conv1(functional.relu(self.norm1(x)))

        return self.conv2(functional.relu(self.norm2(y))) + x


class Appearance(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = SameBlock(3, outputs=64, slope=None)

        self.down_blocks = nn.ModuleList([
            DownBlock(64, outputs=128, volume=False),
            DownBlock(128, outputs=256, volume=False),
        ])

        self.second = nn.Conv2d(256, 512, 1)
        self.resblocks_3d = nn.Sequential()

        for index in range(6):
            self.resblocks_3d.add_module(f"3dr{index}", ResidualVolume(32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1] == 3

        y = self.first(x)

        for block in self.down_blocks:
            y = block(y)

        y = self.second(y)
        batch, _, height, width = y.shape

        return self.resblocks_3d(y.view(batch, 32, 16, height, width))


class ChannelNorm(nn.Module):
    def __init__(self, channels: int, first: bool) -> None:
        assert channels > 0

        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.first = first

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        channel_axis = 1 if self.first else -1

        assert len(self.weight) == x.shape[channel_axis]

        if not self.first:
            return functional.layer_norm(x, (x.shape[-1],), self.weight, self.bias, 1e-6)

        mean = x.mean(1, keepdim=True)
        variance = (x - mean).pow(2).mean(1, keepdim=True)
        y = (x - mean) / torch.sqrt(variance + 1e-6)

        return self.weight[:, None, None] * y + self.bias[:, None, None]


class ResponseNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        assert channels > 0

        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, channels))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] == self.gamma.shape[-1]

        magnitude = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
        ratio = magnitude / (magnitude.mean(dim=-1, keepdim=True) + 1e-6)

        return self.gamma * (x * ratio) + self.beta + x


class Block(nn.Module):
    def __init__(self, channels: int) -> None:
        assert channels > 0

        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, 7, padding=3, groups=channels)
        self.norm = ChannelNorm(channels, False)
        self.pwconv1 = nn.Linear(channels, 4 * channels)
        self.grn = ResponseNorm(4 * channels)
        self.pwconv2 = nn.Linear(4 * channels, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4

        y = self.dwconv(x).permute(0, 2, 3, 1)
        y = self.pwconv2(self.grn(functional.gelu(self.pwconv1(self.norm(y)))))

        return x + y.permute(0, 3, 1, 2)


class Detector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        dims = [96, 192, 384, 768]
        depths = [3, 3, 9, 3]
        stem = nn.Sequential(nn.Conv2d(3, 96, 4, stride=4), ChannelNorm(96, True))
        layers = [stem]

        for index in range(3):
            layers.append(nn.Sequential(
                ChannelNorm(dims[index], True),
                nn.Conv2d(dims[index], dims[index + 1], 2, stride=2),
            ))

        self.downsample_layers = nn.ModuleList(layers)
        self.stages = nn.ModuleList([
            nn.Sequential(*[Block(dims[index]) for _ in range(depths[index])])
            for index in range(4)
        ])
        self.norm = nn.LayerNorm(768, eps=1e-6)
        self.fc_kp = nn.Linear(768, 3 * keypoints)
        self.fc_scale = nn.Linear(768, 1)
        self.fc_pitch = nn.Linear(768, 66)
        self.fc_yaw = nn.Linear(768, 66)
        self.fc_roll = nn.Linear(768, 66)
        self.fc_t = nn.Linear(768, 3)
        self.fc_exp = nn.Linear(768, 3 * keypoints)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[1] == 3

        for index in range(4):
            x = self.stages[index](self.downsample_layers[index](x))

        feature = self.norm(x.mean([-2, -1]))
        heads = [self.fc_kp, self.fc_scale, self.fc_pitch, self.fc_yaw, self.fc_roll, self.fc_t]

        return torch.cat([head(feature) for head in [*heads, self.fc_exp]], dim=1)


class Motion(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.detector = Detector()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.ndim == 4

        return self.detector(x)


class Hourglass(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        inputs = (keypoints + 1) * 5
        widths = [min(1024, 32 * 2 ** (index + 1)) for index in range(5)]

        encoder = [
            DownBlock(
                inputs if index == 0 else widths[index - 1],
                outputs=widths[index],
                volume=True,
            )
            for index in range(5)
        ]

        self.encoder = nn.Module()
        self.encoder.down_blocks = nn.ModuleList(encoder)
        decoder = []

        for index in reversed(range(5)):
            filters = (1 if index == 4 else 2) * widths[index]
            decoder.append(UpBlock(filters, outputs=min(1024, 32 * 2 ** index)))

        self.decoder = nn.Module()
        self.decoder.up_blocks = nn.ModuleList(decoder)
        self.decoder.conv = nn.Conv3d(32 + inputs, 32 + inputs, 3, padding=1)
        self.decoder.norm = nn.BatchNorm3d(32 + inputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] % 32 == 0

        skips = [x]

        for block in self.encoder.down_blocks:
            skips.append(block(skips[-1]))

        y = skips.pop()

        for block in self.decoder.up_blocks:
            y = torch.cat([block(y), skips.pop()], dim=1)

        return functional.relu(self.decoder.norm(self.decoder.conv(y)))


class DenseMotion(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.hourglass = Hourglass()
        self.mask = nn.Conv3d(32 + 110, keypoints + 1, 7, padding=3)
        self.compress = nn.Conv3d(32, 4, 1)
        self.norm = nn.BatchNorm3d(4)
        self.occlusion = nn.Conv2d((32 + 110) * 16, 1, 7, padding=3)

    def forward(
        self,
        feature: torch.Tensor,
        *,
        driving: torch.Tensor,
        source: torch.Tensor,
    ) -> dict:
        assert feature.ndim == 5
        assert driving.shape == source.shape

        compressed = functional.relu(self.norm(self.compress(feature)))
        _, _, depth, height, width = compressed.shape
        grid = grid_of(depth=depth, height=height, width=width)
        shifts = torch.cat([torch.zeros(1, 3), source[0] - driving[0]], dim=0)
        motions = grid[None] + shifts[:, None, None, None, :]
        repeated = compressed.expand(keypoints + 1, -1, -1, -1, -1)
        deformed = functional.grid_sample(repeated, motions, align_corners=False)
        distance_driving = ((grid[None] - driving[0][:, None, None, None]) ** 2).sum(-1)
        distance_source = ((grid[None] - source[0][:, None, None, None]) ** 2).sum(-1)
        heat_driving = torch.exp(-0.5 * distance_driving / 0.01)
        heat_source = torch.exp(-0.5 * distance_source / 0.01)
        heat = torch.cat([torch.zeros(1, depth, height, width), heat_driving - heat_source], dim=0)
        stacked = torch.cat([heat[:, None], deformed], dim=1).reshape(1, -1, depth, height, width)
        prediction = self.hourglass(stacked)
        mask = functional.softmax(self.mask(prediction), dim=1)
        deformation = (motions.permute(0, 4, 1, 2, 3)[None] * mask[:, :, None]).sum(dim=1)
        flat = prediction.reshape(1, -1, height, width)
        occlusion = torch.sigmoid(self.occlusion(flat))

        return {"deformation": deformation.permute(0, 2, 3, 4, 1), "occlusion": occlusion}


class Warping(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.dense_motion_network = DenseMotion()
        self.third = SameBlock(512, outputs=256, slope=0.01)
        self.fourth = nn.Conv2d(256, 256, 1)

    def forward(
        self,
        feature: torch.Tensor,
        *,
        source: torch.Tensor,
        driving: torch.Tensor,
    ) -> dict:
        assert feature.ndim == 5
        assert source.shape == driving.shape

        motion = self.dense_motion_network(feature, driving=driving, source=source)
        warped = functional.grid_sample(feature, motion["deformation"], align_corners=False)
        batch, channels, depth, height, width = warped.shape
        y = self.fourth(self.third(warped.reshape(batch, channels * depth, height, width)))

        return {**motion, "out": y * motion["occlusion"]}


class Modulation(nn.Module):
    def __init__(self, channels: int) -> None:
        assert channels > 0

        super().__init__()
        self.mlp_shared = nn.Sequential(nn.Conv2d(256, 128, 3, padding=1), nn.ReLU())
        self.mlp_gamma = nn.Conv2d(128, channels, 3, padding=1)
        self.mlp_beta = nn.Conv2d(128, channels, 3, padding=1)

    def forward(self, x: torch.Tensor, *, segment: torch.Tensor) -> torch.Tensor:
        assert len(x) == len(segment)

        normalized = functional.instance_norm(x, eps=1e-5)
        resized = functional.interpolate(segment, size=x.shape[2:], mode="nearest")
        hidden = self.mlp_shared(resized)

        return normalized * (1 + self.mlp_gamma(hidden)) + self.mlp_beta(hidden)


class Residual(nn.Module):
    def __init__(self, inputs: int, *, outputs: int) -> None:
        assert inputs > 0
        assert outputs > 0

        super().__init__()
        middle = min(inputs, outputs)
        self.learned = inputs != outputs
        self.conv_0 = spectral_norm(nn.Conv2d(inputs, middle, 3, padding=1))
        self.conv_1 = spectral_norm(nn.Conv2d(middle, outputs, 3, padding=1))
        self.norm_0 = Modulation(inputs)
        self.norm_1 = Modulation(middle)

        if self.learned:
            self.conv_s = spectral_norm(nn.Conv2d(inputs, outputs, 1, bias=False))
            self.norm_s = Modulation(inputs)

    def forward(self, x: torch.Tensor, *, segment: torch.Tensor) -> torch.Tensor:
        assert len(x) == len(segment)

        shortcut = self.conv_s(self.norm_s(x, segment=segment)) if self.learned else x
        y = self.conv_0(functional.leaky_relu(self.norm_0(x, segment=segment), 0.2))
        y = self.conv_1(functional.leaky_relu(self.norm_1(y, segment=segment), 0.2))

        return shortcut + y


class Generator(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.add_module("fc", nn.Conv2d(256, 512, 3, padding=1))

        for index in range(6):
            setattr(self, f"G_middle_{index}", Residual(512, outputs=512))

        self.up_0 = Residual(512, outputs=256)
        self.up_1 = Residual(256, outputs=64)
        upscaler = nn.Sequential(nn.Conv2d(64, 12, 3, padding=1), nn.PixelShuffle(2))

        self.add_module("conv_img", upscaler)

    def forward(self, feature: torch.Tensor) -> torch.Tensor:
        assert feature.ndim == 4

        x = self.fc(feature)

        for index in range(6):
            x = getattr(self, f"G_middle_{index}")(x, segment=feature)

        x = self.up_0(functional.interpolate(x, scale_factor=2), segment=feature)
        x = self.up_1(functional.interpolate(x, scale_factor=2), segment=feature)

        return torch.sigmoid(self.conv_img(functional.leaky_relu(x, 0.2)))


class Stitching(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(126, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 65),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.shape[-1] == 6 * keypoints

        return self.mlp(x)


def main() -> None:
    torch.set_num_threads(8)

    appearance = loaded(Appearance(), "appearance_feature_extractor.pth")
    motion = loaded(Motion(), "motion_extractor.pth")
    warping = loaded(Warping(), "warping_module.pth")
    generator = loaded(Generator(), "spade_generator.pth")
    stitching = loaded(Stitching(), "stitching_retargeting_module.pth", "retarget_shoulder")
    frames = {name: frame_of(pose) for name, pose in poses.items()}
    images = {name: tensor_of(planes) for name, planes in frames.items()}

    with torch.no_grad():
        heads = {name: motion(image) for name, image in images.items()}
        motions = {name: motion_of(value) for name, value in heads.items()}
        x_s = transformed(motions["source"])

        x_d = driven(
            motions["source"],
            reference=motions["reference"],
            driving=motions["driving"],
            stitching=stitching,
        )

        feature = appearance(images["source"])
        warped = warping(feature, source=x_s[None], driving=x_d[None])
        image = generator(warped["out"])
        rebuilt = generator(warping(feature, source=x_s[None], driving=x_s[None])["out"])

    for name, planes in frames.items():
        save(f"portrait_{name}_{extent}x{extent}.rgb", planes.tobytes())

    outputs = numpy.concatenate([
        *[heads[name].reshape(-1).numpy() for name in poses],
        x_s.reshape(-1).numpy(),
        x_d.reshape(-1).numpy(),
        image.reshape(-1).numpy(),
    ])

    save("portrait_outputs.f16", outputs.astype("<f2").tobytes())

    small = functional.interpolate(rebuilt, size=(extent, extent), mode="area")
    error = (small - images["source"]).abs().mean().item()

    for name in poses:
        bins = [heads[name][:, 64 + 66 * axis:130 + 66 * axis] for axis in range(3)]
        angles = [degrees(axis_bins).item() for axis_bins in bins]
        print(name, "pitch yaw roll", [round(value, 2) for value in angles])

    print("image", tuple(image.shape), float(image.min()), float(image.max()))
    print("reconstruction mean absolute error", round(error, 4))

    if len(sys.argv) > 1:
        directory = Path(sys.argv[1])
        directory.mkdir(parents=True, exist_ok=True)
        pixels = (image[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(numpy.uint8)
        Image.fromarray(pixels).save(directory / "portrait_driven.png")
        pixels = (rebuilt[0].permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(numpy.uint8)
        Image.fromarray(pixels).save(directory / "portrait_rebuilt.png")


def grid_of(*, depth: int, height: int, width: int) -> torch.Tensor:
    assert depth > 1
    assert height > 1
    assert width > 1

    x = 2 * (torch.arange(width, dtype=torch.float32) / (width - 1)) - 1
    y = 2 * (torch.arange(height, dtype=torch.float32) / (height - 1)) - 1
    z = 2 * (torch.arange(depth, dtype=torch.float32) / (depth - 1)) - 1
    grid_z, grid_y, grid_x = torch.meshgrid(z, y, x, indexing="ij")

    return torch.stack([grid_x, grid_y, grid_z], dim=-1)


def loaded(module: nn.Module, name: str, key: str | None = None) -> nn.Module:
    assert module.training
    assert Path(name).suffix == ".pth"

    if key is not None:
        assert len(key) > 0

    state = torch.load(model_directory / name, map_location="cpu", weights_only=True)

    if key is not None:
        state = {k.removeprefix("module."): v for k, v in state[key].items()}

    module.load_state_dict(state, strict=True)

    return module.eval()


def degrees(bins: torch.Tensor) -> torch.Tensor:
    assert bins.shape[1] == 66

    weights = functional.softmax(bins, dim=1)
    indices = torch.arange(66, dtype=torch.float32)

    return (weights * indices).sum(dim=1) * 3 - 97.5


def rotation_of(*, pitch: torch.Tensor, yaw: torch.Tensor, roll: torch.Tensor) -> torch.Tensor:
    assert len(pitch) == 1
    assert len(yaw) == 1
    assert len(roll) == 1

    x, y, z = (value[0] / 180 * math.pi for value in (pitch, yaw, roll))
    one = torch.tensor(1.0)
    zero = torch.tensor(0.0)
    rotation_x = torch.stack([
        torch.stack([one, zero, zero]),
        torch.stack([zero, torch.cos(x), -torch.sin(x)]),
        torch.stack([zero, torch.sin(x), torch.cos(x)]),
    ])
    rotation_y = torch.stack([
        torch.stack([torch.cos(y), zero, torch.sin(y)]),
        torch.stack([zero, one, zero]),
        torch.stack([-torch.sin(y), zero, torch.cos(y)]),
    ])
    rotation_z = torch.stack([
        torch.stack([torch.cos(z), -torch.sin(z), zero]),
        torch.stack([torch.sin(z), torch.cos(z), zero]),
        torch.stack([zero, zero, one]),
    ])

    return (rotation_z @ rotation_y @ rotation_x).T


def motion_of(heads: torch.Tensor) -> dict:
    assert len(heads) == 1

    sizes = [3 * keypoints, 1, 66, 66, 66, 3, 3 * keypoints]
    points, scale, pitch, yaw, roll, translation, expression = torch.split(heads, sizes, dim=1)
    rotation = rotation_of(pitch=degrees(pitch), yaw=degrees(yaw), roll=degrees(roll))

    return {
        "expression": expression.reshape(keypoints, 3),
        "points": points.reshape(keypoints, 3),
        "rotation": rotation,
        "scale": scale[0, 0],
        "translation": translation[0],
    }


def frame_of(pose: tuple) -> numpy.ndarray:
    assert len(pose) == 3

    angle, shift_x, shift_y = pose
    image = Image.fromarray(skimage.data.astronaut()).crop(crop_box)
    turned = image.rotate(angle, resample=Image.Resampling.BICUBIC, translate=(shift_x, shift_y))
    pixels = numpy.asarray(turned.resize((extent, extent), Image.Resampling.LANCZOS))

    return numpy.ascontiguousarray(pixels.transpose(2, 0, 1))


def tensor_of(planes: numpy.ndarray) -> torch.Tensor:
    assert planes.dtype == numpy.uint8

    return torch.from_numpy(planes.astype(numpy.float32)[numpy.newaxis] / numpy.float32(255))


def transformed(motion: dict) -> torch.Tensor:
    assert len(motion["points"]) == keypoints

    shift = torch.cat([motion["translation"][:2], torch.zeros(1)])

    return motion["scale"] * (motion["points"] @ motion["rotation"] + motion["expression"]) + shift


def driven(
    source: dict,
    *,
    reference: dict,
    driving: dict,
    stitching: nn.Module,
) -> torch.Tensor:
    assert len(source["points"]) == keypoints
    assert len(reference["points"]) == keypoints
    assert len(driving["points"]) == keypoints
    assert not stitching.training

    rotation = driving["rotation"] @ reference["rotation"].T @ source["rotation"]
    expression = source["expression"] + (driving["expression"] - reference["expression"])
    scale = source["scale"] * (driving["scale"] / reference["scale"])
    shift = source["translation"] + (driving["translation"] - reference["translation"])
    shift = torch.cat([shift[:2], torch.zeros(1)])
    x_d = scale * (source["points"] @ rotation + expression) + shift
    x_s = transformed(source)
    delta = stitching(torch.cat([x_s.reshape(1, -1), x_d.reshape(1, -1)], dim=1))[0]
    x_d = x_d + delta[: 3 * keypoints].reshape(keypoints, 3)
    x_d[:, :2] += delta[3 * keypoints:]

    return x_d


def save(name: str, payload: bytes) -> None:
    assert Path(name).name == name
    assert len(payload) > 0

    (fixture_directory / name).write_bytes(payload)

    print(name, len(payload))


main()
