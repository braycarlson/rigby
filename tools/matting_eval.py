# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy", "opencv-python-headless"]
# ///
import collections
import dataclasses
import datetime
import itertools
import json
import re
import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import MappingProxyType

import cv2
import numpy

root = Path(__file__).resolve().parent.parent
binary = root / "zig-out" / "bin" / "evaluation"
by_eye = ("dim",)
clip_directory = root / "clips"
connectivity_steps = numpy.linspace(0, 1, 11)
connectivity_threshold = 0.15
degradations = MappingProxyType({"clean": 1.0, "quarter": 0.25, "tenth": 0.1})
executors = ("cpu", "gpu")
foreground_floor = 0.02
full_well = 4000.0
gradient_offsets = numpy.arange(-4, 5, dtype=numpy.float64)
gradient_sigma = 1.4
in_flight_max = 12
jpeg_quality = 85
linear_levels = numpy.arange(65536, dtype=numpy.float64) / 65535
margin_ratio = 1 / 45
metric_names = (
    "mad",
    "mse",
    "gradient",
    "connectivity",
    "dtssd",
    "false_positive",
    "false_negative",
)
read_noise = 3.0
review_seconds = 3.0
seed = 2026
srgb_levels = numpy.arange(256, dtype=numpy.float64) / 255
summary_pattern = re.compile(r"(\d+) frames, ([\d.]+) ms per frame on average, ([\d.]+) ms at most")
tile_size = (960, 540)
worker_count = 6
gaussian = numpy.exp(-(gradient_offsets**2) / (2 * gradient_sigma**2))
derivative = -gradient_offsets / gradient_sigma**2 * gaussian
derivative_kernel = (derivative / numpy.sqrt((derivative**2).sum())).astype(numpy.float32)
gaussian_kernel = (gaussian / numpy.sqrt((gaussian**2).sum())).astype(numpy.float32)
srgb_curve = numpy.where(
    linear_levels <= 0.0031308,
    12.92 * linear_levels,
    1.055 * linear_levels ** (1 / 2.4) - 0.055,
)
srgb_encode = (srgb_curve * 255 + 0.5).astype(numpy.uint8)
srgb_linear = numpy.where(
    srgb_levels <= 0.04045,
    srgb_levels / 12.92,
    ((srgb_levels + 0.055) / 1.055) ** 2.4,
)
srgb_decode = srgb_linear.astype(numpy.float32)

headings = MappingProxyType({
    "connectivity": "Conn x1e-3",
    "dtssd": "dtSSD x1e2",
    "false_negative": "FN % core",
    "false_positive": "FP % frame",
    "gradient": "Grad x1e-3",
    "mad": "MAD x1e3",
    "mse": "MSE x1e3",
})

jpeg_parameters = (
    cv2.IMWRITE_JPEG_QUALITY,
    jpeg_quality,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
    cv2.IMWRITE_JPEG_SAMPLING_FACTOR_422,
)

scales = MappingProxyType({
    "connectivity": 1e-3,
    "dtssd": 1e2,
    "false_negative": 1e2,
    "false_positive": 1e2,
    "gradient": 1e-3,
    "mad": 1e3,
    "mse": 1e3,
})


@dataclasses.dataclass
class Setup:
    executor: str
    width: int

    @property
    def label(self) -> str:
        return f"{self.executor}-{self.width}"


setups = (Setup("gpu", 480), Setup("gpu", 640), Setup("gpu", 768), Setup("cpu", 480))


def main() -> None:
    metrics_check()

    results = [evaluate(setup) for setup in setups]
    comparison = markdown_of(results)

    (clip_directory / "evaluation" / "comparison.md").write_text(comparison)
    print(comparison)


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
        "stream=width,height,r_frame_rate,nb_read_frames,color_space",
        "-of",
        "json",
        str(path),
    ]

    result = subprocess.run(command, capture_output=True, check=True)
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = (int(part) for part in stream["r_frame_rate"].split("/"))

    if stream["color_space"] != "bt709":
        color_space = stream["color_space"]
        message = f"{path.name} is tagged {color_space}, and this tool decodes BT.709 only"

        raise ValueError(message)

    probe = {
        "frames": int(stream["nb_read_frames"]),
        "height": int(stream["height"]),
        "rate": numerator / denominator,
        "width": int(stream["width"]),
    }

    if min(probe.values()) <= 0:
        raise ValueError(f"{path.name} has no frames, no frame rate or no pixels")

    return probe


def connectivity_error(predicted: numpy.ndarray, *, reference: numpy.ndarray) -> float:
    assert predicted.shape == reference.shape

    present = (predicted > 0) | (reference > 0)
    rows = numpy.flatnonzero(present.any(axis=1))
    columns = numpy.flatnonzero(present.any(axis=0))

    if len(rows) == 0:
        return 0.0

    predicted = predicted[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    reference = reference[rows[0] : rows[-1] + 1, columns[0] : columns[-1] + 1]
    level = numpy.full(predicted.shape, -1.0, dtype=numpy.float32)

    for previous, threshold in itertools.pairwise(connectivity_steps):
        both = ((predicted >= threshold) & (reference >= threshold)).astype(numpy.uint8)
        count, labels, statistics, _ = cv2.connectedComponentsWithStats(both, connectivity=4)
        largest = numpy.zeros(both.shape, dtype=bool)

        if count > 1:
            largest = labels == 1 + numpy.argmax(statistics[1:, cv2.CC_STAT_AREA])

        level[(level == -1) & ~largest] = previous

    level[level == -1] = 1
    predicted_distance = predicted - level
    reference_distance = reference - level
    predicted_phi = 1 - predicted_distance * (predicted_distance >= connectivity_threshold)
    reference_phi = 1 - reference_distance * (reference_distance >= connectivity_threshold)

    return float(numpy.abs(predicted_phi - reference_phi).sum())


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


def degraded_path(name: str, *, degradation: str) -> Path:
    assert Path(name).name == name
    assert degradation in degradations

    exposure = degradations[degradation]
    tag = f"{degradation}-e{exposure:g}-w{full_well:g}-r{read_noise:g}-q{jpeg_quality}"

    return clip_directory / name / f"{tag}.mjpeg"


def degraded_write(name: str, degradation: str) -> None:
    assert Path(name).name == name
    assert degradation != "clean"

    path = degraded_path(name, degradation=degradation)

    if path.exists():
        return

    source = clip_directory / f"{name}.mp4"
    probe = clip_probe(source)
    gain = numpy.float32(degradations[degradation] * full_well)
    random = numpy.random.default_rng(seed + zlib.crc32(f"{name}/{degradation}".encode()))
    partial = path.with_suffix(".partial")

    with partial.open("wb") as handle:
        decoder = decoder_start(source)

        for _ in range(probe["frames"]):
            frame = frame_read(decoder, source, probe)
            electrons = srgb_decode[frame] * gain
            deviation = numpy.sqrt(electrons + read_noise**2)
            noise = random.standard_normal(frame.shape, dtype=numpy.float32) * deviation
            signal = numpy.clip((electrons + noise) / full_well, 0, 1)
            encoded = srgb_encode[(signal * 65535 + 0.5).astype(numpy.uint16)]
            accepted, jpeg = cv2.imencode(".jpg", encoded[:, :, ::-1], jpeg_parameters)

            if not accepted:
                raise RuntimeError(f"OpenCV could not encode a frame of {name}")

            _ = handle.write(jpeg.tobytes())

        decoder_finish(decoder, source)

    partial.rename(path)


def encoder_start(path: Path, rate: float) -> subprocess.Popen:
    assert path.suffix == ".mp4"
    assert rate > 0

    command = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{2 * tile_size[0]}x{2 * tile_size[1]}",
        "-r",
        f"{rate}",
        "-i",
        "pipe:",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-y",
        str(path),
    ]

    return subprocess.Popen(command, stdin=subprocess.PIPE)


def evaluation_start(setup: Setup, probe: dict, feeder: subprocess.Popen) -> subprocess.Popen:
    assert setup.executor in executors
    assert probe["width"] * probe["height"] > 0
    assert feeder.stdout is not None

    command = [
        str(binary),
        "/dev/stdin",
        "/dev/stdout",
        setup.executor,
        str(setup.width),
        str(probe["width"]),
        str(probe["height"]),
    ]

    return subprocess.Popen(
        command,
        stdin=feeder.stdout,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=root,
    )


def frame_measure(task: dict) -> tuple:
    if task["previous"] is None:
        assert task["index"] == 0

    height, width = task["shape"]
    predicted_bytes = numpy.frombuffer(task["alpha"], dtype=numpy.uint8).reshape(height, width)
    reference_bytes = reference_read(task["references"], task["index"])
    tile = tile_of(task, predicted=predicted_bytes, reference=reference_bytes)

    if not task["measured"]:
        return {}, tile

    if reference_bytes.shape != predicted_bytes.shape:
        index = task["index"]
        raise ValueError(f"reference frame {index} does not have the size of the clip")

    earlier = None

    if task["previous"] is not None:
        previous = numpy.frombuffer(task["previous"], dtype=numpy.uint8).reshape(
            height,
            width,
        ) / numpy.float32(255)
        earlier = (
            previous,
            reference_read(task["references"], task["index"] - 1) / numpy.float32(255),
        )

    return metrics_of(
        predicted_bytes / numpy.float32(255),
        reference=reference_bytes / numpy.float32(255),
        earlier=earlier,
    ), tile


def frame_read(decoder: subprocess.Popen, path: Path, probe: dict) -> numpy.ndarray:
    assert decoder.stdout is not None
    assert path.suffix == ".mp4"
    assert probe["width"] * probe["height"] > 0

    size = probe["width"] * probe["height"] * 3
    data = decoder.stdout.read(size)

    if len(data) != size:
        raise RuntimeError(f"{path.name} ended after a short frame of {len(data)} bytes")

    return numpy.frombuffer(data, dtype=numpy.uint8).reshape(probe["height"], probe["width"], 3)


def frames_measure(
    probe: dict,
    *,
    references: Path,
    measured: bool,
    evaluation: subprocess.Popen,
    viewer: subprocess.Popen,
    encoder: subprocess.Popen,
) -> dict:
    assert probe["frames"] > 0
    assert references.name == "reference"
    assert evaluation.stdout is not None
    assert viewer.stdout is not None
    assert encoder.stdin is not None

    height, width = probe["height"], probe["width"]
    per_frame = {metric: [] for metric in metric_names}
    pending = collections.deque(maxlen=in_flight_max + 1)
    previous = None

    with ThreadPoolExecutor(max_workers=worker_count) as workers:
        for index in range(probe["frames"]):
            task = {
                "alpha": stream_read(evaluation.stdout, width * height),
                "composite": stream_read(evaluation.stdout, width * height * 2),
                "index": index,
                "input": stream_read(viewer.stdout, width * height * 2),
                "measured": measured,
                "previous": previous,
                "references": references,
                "shape": (height, width),
            }

            previous = task["alpha"]
            last = index == probe["frames"] - 1
            pending_max = 0 if last else in_flight_max

            pending.append(workers.submit(frame_measure, task))

            while len(pending) > pending_max:
                metrics, tile = pending.popleft().result()

                _ = encoder.stdin.write(tile.tobytes())

                for metric in metric_names:
                    per_frame[metric].append(metrics.get(metric))

    return per_frame


def gradient_error(predicted: numpy.ndarray, *, reference: numpy.ndarray) -> float:
    assert predicted.shape == reference.shape

    magnitudes = []

    for alpha in (predicted, reference):
        horizontal = cv2.sepFilter2D(
            alpha,
            -1,
            derivative_kernel,
            gaussian_kernel,
            borderType=cv2.BORDER_REPLICATE,
        )
        vertical = cv2.sepFilter2D(
            alpha,
            -1,
            gaussian_kernel,
            derivative_kernel,
            borderType=cv2.BORDER_REPLICATE,
        )

        magnitudes.append(cv2.magnitude(horizontal, vertical))

    return float(((magnitudes[0] - magnitudes[1]) ** 2).sum())


def input_command(name: str, *, degradation: str) -> list:
    assert Path(name).name == name
    assert degradation in degradations

    if degradation == "clean":
        source = ["-i", str(clip_directory / f"{name}.mp4")]
        conversion = "scale=in_color_matrix=bt709:in_range=tv:out_color_matrix=bt601:out_range=tv"
    else:
        source = ["-f", "mjpeg", "-i", str(degraded_path(name, degradation=degradation))]
        conversion = "scale=in_color_matrix=bt601:in_range=pc:out_color_matrix=bt601:out_range=tv"

    return [
        "ffmpeg",
        "-v",
        "error",
        *source,
        "-vf",
        f"{conversion},format=yuyv422",
        "-f",
        "rawvideo",
        "pipe:",
    ]


def evaluate(setup: Setup, label: str | None = None) -> dict:
    assert setup.executor in executors

    if label is not None:
        assert len(label) > 0

    output = clip_directory / "evaluation" / (label or setup.label)
    names = sorted(path.stem for path in clip_directory.glob("*.mp4"))
    pairs = [
        (name, degradation)
        for name in names
        for degradation in degradations
        if pair_wanted(name, degradation=degradation)
    ]

    (output / "review").mkdir(parents=True, exist_ok=True)
    _ = subprocess.run(["zig", "build", "eval", "--release=safe"], cwd=root, check=True)

    started = time.perf_counter()
    runs = []

    with ThreadPoolExecutor(max_workers=worker_count) as writers:
        degraded = [writers.submit(degraded_write, *pair) for pair in pairs if pair[1] != "clean"]

        for future in degraded:
            future.result()

    print(f"the degraded inputs are ready after {time.perf_counter() - started:.1f} s", flush=True)

    for name, degradation in pairs:
        result = run(setup, name, degradation=degradation, output=output)
        report = {key: result[key] for key in ("clip", "degradation", "engine", "metrics")}

        runs.append(result)
        print(json.dumps(report), flush=True)

    results = {
        "date": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "executor": setup.executor,
        "internal_width": setup.width,
        "label": label or setup.label,
        "parameters": parameters_of(),
        "runs": runs,
        "seconds": time.perf_counter() - started,
    }

    (output / "results.json").write_text(json.dumps(results, indent=1))
    (output / "results.md").write_text(markdown_of([results]))

    return results


def markdown_of(results: list) -> str:
    assert len(results) > 0

    titles = " | ".join(headings[name] for name in metric_names)
    lines = []

    for degradation, exposure in degradations.items():
        rows = [
            (result, entry)
            for result in results
            for entry in result["runs"]
            if entry["degradation"] == degradation
        ]
        measured = [row for row in rows if row[1]["measured"]]

        if not measured:
            continue

        lines.append(f"### {degradation} (exposure {exposure:g})")
        lines.append("")
        lines.append(f"| clip | run | frames | {titles} | ms per frame |")
        lines.append("|---|---|---:|" + "---:|" * len(metric_names) + "---:|")

        for clip in sorted({entry["clip"] for _, entry in measured}) + ["all"]:
            for result in results:
                entries = [
                    entry
                    for owner, entry in measured
                    if owner is result
                    if clip in (entry["clip"], "all")
                ]

                if entries:
                    lines.append(row_of(clip, label=result["label"], entries=entries))

        lines.append("")

    return "\n".join(lines)


def metrics_check() -> None:
    shape = (270, 480)
    reference = numpy.zeros(shape, dtype=numpy.float32)
    reference[60:240, 160:320] = 1
    blob = reference.copy()
    blob[20:40, 400:440] = 1
    hole = reference.copy()
    hole[140:160, 220:260] = 0
    same = metrics_of(reference, reference=reference, earlier=(reference, reference))
    extra = metrics_of(blob, reference=reference, earlier=None)
    missing = metrics_of(hole, reference=reference, earlier=None)

    assert all(numpy.isclose(value, 0, atol=1e-6) for value in same.values())
    assert extra["connectivity"] == 800
    assert numpy.isclose(extra["false_positive"], 800 / reference.size)
    assert extra["false_negative"] == 0
    assert missing["connectivity"] == 800
    assert missing["false_positive"] == 0
    assert numpy.isclose(missing["false_negative"], 800 / (168 * 148))

    flicker = reference.copy()
    flicker[0:10, 0:80] = 0.1
    flickering = metrics_of(reference, reference=reference, earlier=(flicker, reference))

    assert numpy.isclose(flickering["dtssd"], numpy.sqrt(800 * 0.01 / reference.size))

    moved = numpy.roll(reference, 5, axis=1)

    assert numpy.isclose(
        metrics_of(moved + 0.1, reference=moved, earlier=(reference + 0.1, reference))["dtssd"],
        0,
        atol=1e-6,
    )

    assert numpy.isclose(gradient_error(reference + 0.25, reference=reference), 0, atol=1e-6)
    assert gradient_error(blob, reference=reference) > 0

    print("the metric checks pass")


def metrics_of(predicted: numpy.ndarray, *, reference: numpy.ndarray, earlier) -> dict:
    assert predicted.shape == reference.shape

    if earlier is not None:
        assert len(earlier) == 2

    margin = margin_ratio * reference.shape[0]
    difference = predicted - reference
    far = (
        cv2.distanceTransform((reference < foreground_floor).astype(numpy.uint8), cv2.DIST_L2, 5)
        > margin
    )
    core = cv2.distanceTransform((reference >= 0.5).astype(numpy.uint8), cv2.DIST_L2, 5) > margin
    core_count = int(core.sum())

    metrics = {
        "connectivity": connectivity_error(predicted, reference=reference),
        "dtssd": None,
        "false_negative": float(numpy.clip(-difference[core], 0, None).sum() / core_count)
        if core_count
        else None,
        "false_positive": float(predicted[far].sum() / predicted.size),
        "gradient": gradient_error(predicted, reference=reference),
        "mad": float(numpy.abs(difference).mean()),
        "mse": float((difference**2).mean()),
    }

    if earlier is not None:
        change = (predicted - earlier[0]) - (reference - earlier[1])
        metrics["dtssd"] = float(numpy.sqrt((change**2).mean()))

    return metrics


def pair_wanted(name: str, *, degradation: str) -> bool:
    assert len(name) > 0
    assert degradation in degradations

    if name in by_eye:
        return degradation == "clean"

    return True


def parameters_of() -> dict:
    return {
        "connectivity_threshold": connectivity_threshold,
        "foreground_floor": foreground_floor,
        "full_well": full_well,
        "gradient_sigma": gradient_sigma,
        "jpeg_quality": jpeg_quality,
        "margin_ratio": margin_ratio,
        "read_noise": read_noise,
        "review_seconds": review_seconds,
        "seed": seed,
    }


def reference_read(directory: Path, index: int) -> numpy.ndarray:
    assert directory.name == "reference"
    assert index >= 0

    path = directory / f"{index:06d}.png"
    alpha = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

    if alpha is None:
        raise FileNotFoundError(f"{path} is missing; run tools/matting_reference.py first")

    if alpha.ndim != 2:
        raise ValueError(f"{path} has more than one channel")

    return alpha


def review_cut(temporary: Path, *, target: Path, first: int, count: int, rate: float) -> None:
    assert temporary != target
    assert first >= 0
    assert count > 0
    assert rate > 0

    command = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{first / rate:.6f}",
        "-i",
        str(temporary),
        "-frames:v",
        str(count),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-y",
        str(target),
    ]

    _ = subprocess.run(command, check=True)


def row_of(clip: str, *, label: str, entries: list) -> str:
    assert len(clip) > 0
    assert len(label) > 0
    assert len(entries) > 0

    frames = sum(entry["frames"] for entry in entries)
    timing = sum(entry["engine"]["mean_ms"] * entry["frames"] for entry in entries) / frames
    cells = []

    for name in metric_names:
        values = [
            value for entry in entries for value in entry["per_frame"][name] if value is not None
        ]

        cells.append(f"{numpy.mean(values) * scales[name]:.3f}" if values else "-")

    return f"| {clip} | {label} | {frames} | " + " | ".join(cells) + f" | {timing:.2f} |"


def run(setup: Setup, name: str, *, degradation: str, output: Path) -> dict:
    assert setup.executor in executors
    assert Path(name).name == name
    assert degradation in degradations
    assert output.parent.name == "evaluation"

    probe = clip_probe(clip_directory / f"{name}.mp4")
    references = clip_directory / name / "reference"
    command = input_command(name, degradation=degradation)
    temporary = output / "review" / f"{name}-{degradation}.full.mp4"
    measured = name not in by_eye
    started = time.perf_counter()

    if len(list(references.glob("*.png"))) != probe["frames"]:
        frames = probe["frames"]
        message = f"{references} does not hold {frames} frames; run tools/matting_reference.py"

        raise RuntimeError(message)

    feeder = subprocess.Popen(command, stdout=subprocess.PIPE)
    viewer = subprocess.Popen(command, stdout=subprocess.PIPE)
    evaluation = evaluation_start(setup, probe, feeder)
    encoder = encoder_start(temporary, probe["rate"])

    feeder.stdout.close()

    per_frame = frames_measure(
        probe,
        references=references,
        measured=measured,
        evaluation=evaluation,
        viewer=viewer,
        encoder=encoder,
    )

    encoder.stdin.close()
    viewer.stdout.close()

    if evaluation.stdout.read(1):
        raise RuntimeError(f"rigby produced more frames than {name} holds")

    errors = evaluation.stderr.read().decode()

    for process in (evaluation, encoder, viewer, feeder):
        if process.wait() != 0:
            raise RuntimeError(f"{process.args[0]} failed on {name}/{degradation}: {errors}")

    timing = summary_pattern.search(errors)
    window = round(review_seconds * probe["rate"])
    first = window_worst(per_frame["mad"], window) if measured else 0
    count = min(window, probe["frames"]) if measured else probe["frames"]
    target = output / "review" / f"{name}-{degradation}.mp4"

    review_cut(temporary, target=target, first=first, count=count, rate=probe["rate"])
    temporary.unlink()

    return {
        "clip": name,
        "degradation": degradation,
        "engine": {"max_ms": float(timing.group(3)), "mean_ms": float(timing.group(2))},
        "frames": probe["frames"],
        "measured": measured,
        "metrics": {metric: summary_of(per_frame[metric]) for metric in metric_names},
        "per_frame": per_frame,
        "review": {"count": count, "first": first, "path": str(target)},
        "seconds": time.perf_counter() - started,
    }


def stream_read(stream, size: int) -> bytes:
    assert not stream.closed
    assert size > 0

    data = stream.read(size)

    if len(data) != size:
        raise RuntimeError(f"a stream ended after {len(data)} of {size} bytes")

    return data


def summary_of(values: list):
    assert len(values) > 0

    present = [value for value in values if value is not None]

    return float(numpy.mean(present)) if present else None


def tile_of(task: dict, *, predicted: numpy.ndarray, reference: numpy.ndarray) -> numpy.ndarray:
    assert task["shape"] == predicted.shape
    assert reference.ndim == 2

    height, width = task["shape"]
    frame = numpy.frombuffer(task["input"], dtype=numpy.uint8).reshape(height, width, 2)
    composite = numpy.frombuffer(task["composite"], dtype=numpy.uint8).reshape(height, width, 2)

    panels = [
        ("input", cv2.cvtColor(frame, cv2.COLOR_YUV2BGR_YUYV)),
        ("reference alpha", cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR)),
        ("rigby alpha", cv2.cvtColor(predicted, cv2.COLOR_GRAY2BGR)),
        ("rigby composite", cv2.cvtColor(composite, cv2.COLOR_YUV2BGR_YUYV)),
    ]

    tiles = []

    for caption, image in panels:
        tile = cv2.resize(image, tile_size, interpolation=cv2.INTER_AREA)

        cv2.putText(
            tile,
            caption,
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 0, 0),
            4,
            cv2.LINE_AA,
        )
        cv2.putText(
            tile,
            caption,
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 220, 255),
            2,
            cv2.LINE_AA,
        )
        tiles.append(tile)

    cv2.putText(
        tiles[0],
        f"frame {task['index']}",
        (12, 64),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 220, 255),
        2,
        cv2.LINE_AA,
    )

    return numpy.vstack([numpy.hstack(tiles[:2]), numpy.hstack(tiles[2:])])


def window_worst(values: list, window: int) -> int:
    assert len(values) > 0
    assert window >= 0

    scores = numpy.array([0.0 if value is None else value for value in values])

    if len(scores) <= window:
        return 0

    sums = numpy.convolve(scores, numpy.ones(window), mode="valid")

    return int(numpy.argmax(sums))


if __name__ == "__main__":
    main()
