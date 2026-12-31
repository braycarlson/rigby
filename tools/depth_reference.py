# /// script
# requires-python = "==3.13.*"
# dependencies = ["numpy", "onnxruntime", "pillow", "scikit-image"]
# ///
from pathlib import Path

import numpy
import onnxruntime
import skimage.data
from PIL import Image

root = Path(__file__).resolve().parent.parent
model_path = root / "models" / "depth_anything_v2_small.onnx"
fixture_directory = root / "src" / "engine" / "fixtures"
extent = 266
mean = numpy.array([0.485, 0.456, 0.406], dtype=numpy.float32)
deviation = numpy.array([0.229, 0.224, 0.225], dtype=numpy.float32)


def main() -> None:
    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    session = onnxruntime.InferenceSession(
        str(model_path),
        options,
        providers=["CPUExecutionProvider"],
    )

    planes = portrait()
    feeds = {"pixel_values": normalized(planes)}
    depth = session.run(["predicted_depth"], feeds)[0]

    save("depth_266x266.rgb", planes.tobytes())
    save("depth_outputs.f16", depth.astype("<f2").tobytes())

    print("depth", float(depth.min()), float(depth.max()), float(depth.mean()))


def portrait() -> numpy.ndarray:
    image = Image.fromarray(skimage.data.astronaut()).crop((32, 0, 480, 448))
    pixels = numpy.asarray(image.resize((extent, extent), Image.Resampling.LANCZOS))

    return numpy.ascontiguousarray(pixels.transpose(2, 0, 1))


def normalized(planes: numpy.ndarray) -> numpy.ndarray:
    assert planes.dtype == numpy.uint8
    assert len(planes) == len(mean)

    scaled = planes.astype(numpy.float32) / numpy.float32(255)
    centered = (scaled - mean[:, None, None]) / deviation[:, None, None]

    return centered[numpy.newaxis].astype(numpy.float32)


def save(name: str, payload: bytes) -> None:
    assert Path(name).name == name
    assert len(payload) > 0

    (fixture_directory / name).write_bytes(payload)

    print(name, len(payload))


main()
