# /// script
# requires-python = "==3.13.*"
# dependencies = ["ai-edge-litert", "numpy", "pillow", "scikit-image"]
# ///
from pathlib import Path

import numpy
import skimage.data
from ai_edge_litert import interpreter as litert
from PIL import Image

root = Path(__file__).resolve().parent.parent
model_path = root / "models" / "selfie_multiclass_256x256.tflite"
fixture_directory = root / "src" / "engine" / "fixtures"
extent = 256
classes = ("background", "hair", "body-skin", "face-skin", "clothes", "others")


def main() -> None:
    planes = portrait()
    probabilities = softmax(run(planes)).transpose(2, 0, 1)
    quantized = numpy.clip(numpy.round(probabilities * 255), 0, 255).astype(numpy.uint8)

    save("segmenter_256x256.rgb", planes.tobytes())
    save("segmenter_classes.u8", quantized.tobytes())

    for index, name in enumerate(classes):
        print(name, float(probabilities[index].mean()))


def portrait() -> numpy.ndarray:
    image = Image.fromarray(skimage.data.astronaut()).crop((32, 0, 480, 448))
    pixels = numpy.asarray(image.resize((extent, extent), Image.Resampling.LANCZOS))

    return numpy.ascontiguousarray(pixels.transpose(2, 0, 1))


def run(planes: numpy.ndarray) -> numpy.ndarray:
    assert planes.dtype == numpy.uint8
    assert len(planes) == 3

    source = planes.transpose(1, 2, 0).astype(numpy.float32) / numpy.float32(127.5) - 1
    network = litert.Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=litert.OpResolverType.BUILTIN_REF,
    )
    network.allocate_tensors()
    network.set_tensor(network.get_input_details()[0]["index"], source[numpy.newaxis])
    network.invoke()

    return network.get_tensor(network.get_output_details()[0]["index"])[0]


def softmax(logits: numpy.ndarray) -> numpy.ndarray:
    assert logits.shape[-1] == len(classes)

    shifted = logits - logits.max(axis=-1, keepdims=True)
    powers = numpy.exp(shifted.astype(numpy.float64))

    return powers / powers.sum(axis=-1, keepdims=True)


def save(name: str, payload: bytes) -> None:
    assert Path(name).name == name
    assert len(payload) > 0

    (fixture_directory / name).write_bytes(payload)

    print(name, len(payload))


main()
