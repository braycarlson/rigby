# /// script
# requires-python = "==3.13.*"
# dependencies = [
#     "einops",
#     "kornia",
#     "numpy",
#     "pillow",
#     "scipy",
#     "timm",
#     "torch",
#     "torchvision",
#     "transformers",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cuda" }
# torchvision = { index = "pytorch-cuda" }
#
# [[tool.uv.index]]
# name = "pytorch-cuda"
# url = "https://download.pytorch.org/whl/cu128"
# explicit = true
# ///
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy
import torch
from PIL import Image
from scipy.ndimage import label
from torch.nn import functional
from torchvision.models.segmentation import (
    DeepLabV3_ResNet101_Weights,
    deeplabv3_resnet101,
)
from transformers import AutoModelForImageSegmentation

root = Path(__file__).resolve().parent.parent
clip_directory = root / "clips"
component_floor = 0.05
component_share = 0.1
deviation = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
fill_matte = 0.5
fill_portrait = 0.9
gate_height = 540
gate_radius = 24
gate_threshold = 0.5
matting_repository = "ZhengPeng7/BiRefNet_dynamic-matting"
matting_revision = "074df545be87034e74a96bf71566ecbbc4c15f0a"
matting_size = (1152, 2048)
mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
overlay_count = 6
portrait_repository = "ZhengPeng7/BiRefNet-portrait"
portrait_revision = "b6561965a70070d9143fd9e558f6ca3c481510db"
portrait_size = (1024, 1024)
writer_count = 8


class Models:
    def __init__(self) -> None:
        weights = DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
        self.matting = birefnet_load(repository=matting_repository, revision=matting_revision)
        self.near_disk = disk_of(gate_radius)
        self.person = weights.meta["categories"].index("person")
        self.portrait = birefnet_load(repository=portrait_repository, revision=portrait_revision)
        self.segmenter = deeplabv3_resnet101(weights=weights).to("cuda").eval()


def main() -> None:
    names = sorted(path.stem for path in clip_directory.glob("*.mp4"))

    components_check()

    if not names:
        raise SystemExit(f"no clips in {clip_directory}; run `just clips` first")

    models = Models()

    for name in names:
        started = time.perf_counter()
        path = clip_directory / f"{name}.mp4"
        count = reference_write(models, path, directory=clip_directory / name)
        elapsed = time.perf_counter() - started

        print(
            f"{name}: {count} frames in {elapsed:.1f} s, {1000 * elapsed / count:.0f} ms per frame",
            flush=True,
        )


def birefnet_load(*, repository: str, revision: str) -> torch.nn.Module:
    assert repository.count("/") == 1
    assert len(revision) == 40

    model = AutoModelForImageSegmentation.from_pretrained(
        repository,
        revision=revision,
        trust_remote_code=True,
    )

    return model.to("cuda").eval().half()


def clip_probe(path: Path) -> dict:
    assert path.suffix == ".mp4"

    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,nb_read_frames,color_space",
        "-of",
        "json",
        str(path),
    ]

    result = subprocess.run(command, capture_output=True, check=True)
    stream = json.loads(result.stdout)["streams"][0]

    if stream["color_space"] != "bt709":
        color_space = stream["color_space"]
        message = f"{path.name} is tagged {color_space}, and this tool decodes BT.709 only"

        raise ValueError(message)

    probe = {
        "frames": int(stream["nb_read_frames"]),
        "height": int(stream["height"]),
        "width": int(stream["width"]),
    }

    if min(probe.values()) <= 0:
        raise ValueError(f"{path.name} has no frames or no pixels")

    return probe


def components_check() -> None:
    alpha = numpy.zeros((90, 160), dtype=numpy.float32)
    alpha[10:80, 10:60] = 1
    alpha[30:40, 100:140] = 0.5
    alpha[0:4, 150:160] = 1
    person = numpy.zeros(alpha.shape, dtype=bool)
    person[20:70, 20:50] = True
    person[0:3, 159] = True
    kept = components_kept(alpha, person=person)

    assert kept[10:80, 10:60].all()
    assert not kept[30:40, 100:140].any()
    assert not kept[0:4, 150:160].any()
    assert kept.sum() == 70 * 50

    print("the gate checks pass")


def components_kept(alpha: numpy.ndarray, *, person: numpy.ndarray) -> numpy.ndarray:
    assert alpha.shape == person.shape
    assert person.dtype == bool

    components, count = label(alpha > component_floor, structure=numpy.ones((3, 3)))
    overlap = numpy.bincount(components[person], minlength=count + 1)
    area = numpy.bincount(components.ravel(), minlength=count + 1)
    kept = overlap >= component_share * area
    kept[0] = False

    return kept[components]


def decoder_finish(decoder: subprocess.Popen, path: Path) -> None:
    assert decoder.stdout is not None
    assert path.suffix == ".mp4"

    decoder.stdout.close()

    if decoder.wait() != 0:
        raise RuntimeError(f"ffmpeg failed to decode {path.name}")


def decoder_start(path: Path) -> subprocess.Popen:
    assert path.suffix == ".mp4"

    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vf",
        "scale=in_color_matrix=bt709:in_range=tv,format=rgb24",
        "-f",
        "rawvideo",
        "pipe:",
    ]

    return subprocess.Popen(command, stdout=subprocess.PIPE)


def disk_of(radius: int) -> torch.Tensor:
    assert radius > 0

    offsets = torch.arange(-radius, radius + 1, dtype=torch.float32)
    inside = offsets[None, :] ** 2 + offsets[:, None] ** 2 <= radius**2

    return inside.float()[None, None].to("cuda")


def frame_read(decoder: subprocess.Popen, path: Path, probe: dict) -> numpy.ndarray:
    assert decoder.stdout is not None
    assert path.suffix == ".mp4"
    assert probe["width"] * probe["height"] > 0

    size = probe["width"] * probe["height"] * 3
    data = decoder.stdout.read(size)

    if len(data) != size:
        raise RuntimeError(f"{path.name} ended after a short frame of {len(data)} bytes")

    return numpy.frombuffer(data, dtype=numpy.uint8).reshape(probe["height"], probe["width"], 3)


def gate_of(models: Models, pixels: torch.Tensor, *, alpha: torch.Tensor) -> torch.Tensor:
    assert not models.segmenter.training
    assert pixels.shape[2:] == alpha.shape[2:]

    height, width = pixels.shape[2:]
    small_size = (gate_height, round(width * gate_height / height))
    small = functional.interpolate(
        pixels,
        size=small_size,
        mode="bilinear",
        antialias=True,
        align_corners=False,
    )
    logits = models.segmenter((small - mean.cuda()) / deviation.cuda())["out"]
    person = (logits.softmax(1)[:, models.person : models.person + 1] >= gate_threshold).float()
    near = (functional.conv2d(person, models.near_disk, padding=gate_radius) > 0).float()
    person_full = (
        functional.interpolate(person, size=(height, width), mode="nearest")[0, 0]
        .bool()
        .cpu()
        .numpy()
    )
    kept = components_kept(alpha[0, 0].cpu().numpy(), person=person_full)
    attached = torch.from_numpy(kept).to("cuda").float()[None, None]
    nearby = functional.interpolate(
        near,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )

    return torch.maximum(nearby, attached)


def matte_of(pixels: torch.Tensor, size: tuple, model: torch.nn.Module) -> torch.Tensor:
    assert pixels.ndim == 4
    assert len(size) == 2
    assert not model.training

    height, width = pixels.shape[2:]
    resized = functional.interpolate(
        pixels,
        size=size,
        mode="bilinear",
        antialias=True,
        align_corners=False,
    )
    normalized = ((resized - mean.cuda()) / deviation.cuda()).half()
    prediction = model(normalized)[-1].float().sigmoid()

    return functional.interpolate(
        prediction,
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    )


def overlay_save(frame: numpy.ndarray, alpha: numpy.ndarray, path: Path) -> None:
    assert frame.shape[:2] == alpha.shape
    assert alpha.dtype == numpy.uint8
    assert path.suffix == ".jpg"

    weight = alpha.astype(numpy.float32)[:, :, None] / 255
    green = numpy.array([0, 200, 0], dtype=numpy.float32)
    composite = frame.astype(numpy.float32) * weight + green * (1 - weight)
    pair = numpy.concatenate([frame, composite.round().astype(numpy.uint8)], axis=1)

    Image.fromarray(pair).save(path, quality=90)


def reference_of(models: Models, pixels: torch.Tensor) -> torch.Tensor:
    assert not models.segmenter.training
    assert pixels.ndim == 4

    matte = matte_of(pixels, matting_size, models.matting)
    portrait = matte_of(pixels, portrait_size, models.portrait)
    filled = torch.where((portrait >= fill_portrait) & (matte < fill_matte), portrait, matte)

    return (filled * gate_of(models, pixels, alpha=filled)).clamp(0, 1)


def reference_write(models: Models, path: Path, *, directory: Path) -> int:
    assert not models.segmenter.training
    assert path.suffix == ".mp4"
    assert directory.name == path.stem

    probe = clip_probe(path)
    reference = directory / "reference"
    overlays = directory / "overlay"
    picks = set(numpy.linspace(0, probe["frames"] - 1, overlay_count).round().astype(int).tolist())

    reference.mkdir(parents=True, exist_ok=True)
    overlays.mkdir(parents=True, exist_ok=True)

    for stale in reference.glob("*.png"):
        stale.unlink()

    with ThreadPoolExecutor(max_workers=writer_count) as writers, torch.inference_mode():
        pending = []
        decoder = decoder_start(path)

        for index in range(probe["frames"]):
            frame = frame_read(decoder, path, probe)
            pixels = torch.from_numpy(frame.copy()).to("cuda").permute(2, 0, 1)[None].float() / 255
            alpha = reference_of(models, pixels)
            values = (alpha[0, 0] * 255).round().to(torch.uint8).cpu().numpy()
            target = reference / f"{index:06d}.png"

            pending.append(writers.submit(Image.fromarray(values).save, target))

            if index in picks:
                overlay = overlays / f"{index:06d}.jpg"

                pending.append(writers.submit(overlay_save, frame, values, overlay))

        decoder_finish(decoder, path)

        for future in pending:
            future.result()

    return probe["frames"]


if __name__ == "__main__":
    main()
