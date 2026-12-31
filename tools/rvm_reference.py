# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy", "onnxruntime", "pillow", "scikit-image"]
# ///
from pathlib import Path

import numpy
import onnxruntime
import skimage.data
from PIL import Image

root = Path(__file__).resolve().parent.parent
model_path = root / "models" / "rvm_mobilenetv3_fp32.onnx"
fixture_directory = root / "src" / "engine" / "fixtures"
provider = "CPUExecutionProvider"


def main() -> None:
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(
        str(model_path),
        options,
        providers=[provider],
    )
    empty = [numpy.zeros([1, 1, 1, 1], dtype=numpy.float32) for _ in range(4)]

    recurrent_planes = portrait(width=64, height=48)
    recurrent_source = source_of(recurrent_planes)
    first = run(session, recurrent_source, empty, 1.0)
    second = run(session, recurrent_source, first[2:], 1.0)

    save("portrait_64x48.rgb", recurrent_planes.tobytes())
    save("rvm_recurrent.f16", halves(second))

    refined_planes = portrait(width=96, height=72)
    refined = run(session, source_of(refined_planes), empty, 0.375)

    save("portrait_96x72.rgb", refined_planes.tobytes())
    save("rvm_refined.f16", halves(refined[:2]))

    for label, outputs in (("recurrent", second), ("refined", refined)):
        alpha = outputs[1]
        print(label, "alpha", float(alpha.min()), float(alpha.max()), float(alpha.mean()))
        print(label, "states", [float(numpy.abs(state).max()) for state in outputs[2:]])


def portrait(*, width: int, height: int) -> numpy.ndarray:
    assert width > 0
    assert height * 4 == width * 3

    image = Image.fromarray(skimage.data.astronaut()).crop((0, 0, 512, 384))
    pixels = numpy.asarray(image.resize((width, height), Image.Resampling.LANCZOS))

    return numpy.ascontiguousarray(pixels.transpose(2, 0, 1))


def source_of(planes: numpy.ndarray) -> numpy.ndarray:
    assert planes.dtype == numpy.uint8
    assert len(planes) == 3

    return (planes.astype(numpy.float32) / numpy.float32(255))[numpy.newaxis]


def run(
    session: onnxruntime.InferenceSession,
    source: numpy.ndarray,
    states: list,
    ratio: float,
) -> list:
    assert session.get_providers()[0] == provider
    assert source.ndim == 4
    assert len(states) == 4
    assert ratio > 0
    assert ratio <= 1

    feeds = {
        "src": source,
        "r1i": states[0],
        "r2i": states[1],
        "r3i": states[2],
        "r4i": states[3],
        "downsample_ratio": numpy.array([ratio], dtype=numpy.float32),
    }

    return session.run(["fgr", "pha", "r1o", "r2o", "r3o", "r4o"], feeds)


def save(name: str, payload: bytes) -> None:
    assert Path(name).name == name
    assert len(payload) > 0

    (fixture_directory / name).write_bytes(payload)

    print(name, len(payload))


def halves(tensors: list) -> bytes:
    assert len(tensors) > 0

    return b"".join(tensor.astype("<f2").tobytes() for tensor in tensors)


main()
