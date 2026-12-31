# /// script
# requires-python = "==3.13.*"
# dependencies = ["ai-edge-litert", "numpy", "pillow", "scikit-image"]
# ///
import zipfile
from pathlib import Path

import numpy
import skimage.data
from ai_edge_litert import interpreter as litert
from PIL import Image

root = Path(__file__).resolve().parent.parent
bundle_path = root / "models" / "face_landmarker.task"
fixture_directory = root / "src" / "engine" / "fixtures"
face_box = (154, 58, 296, 200)
blendshapes_subset = (
    0, 1, 4, 5, 6, 7, 8, 10, 13, 14, 17, 21, 33, 37, 39,
    40, 46, 52, 53, 54, 55, 58, 61, 63, 65, 66, 67, 70, 78, 80,
    81, 82, 84, 87, 88, 91, 93, 95, 103, 105, 107, 109, 127, 132, 133,
    136, 144, 145, 146, 148, 149, 150, 152, 153, 154, 155, 157, 158, 159, 160,
    161, 162, 163, 168, 172, 173, 176, 178, 181, 185, 191, 195, 197, 234, 246,
    249, 251, 263, 267, 269, 270, 276, 282, 283, 284, 285, 288, 291, 293, 295,
    296, 297, 300, 308, 310, 311, 312, 314, 317, 318, 321, 323, 324, 332, 334,
    336, 338, 356, 361, 362, 365, 373, 374, 375, 377, 378, 379, 380, 381, 382,
    384, 385, 386, 387, 388, 389, 390, 397, 398, 400, 402, 405, 409, 415, 454,
    466, 468, 469, 470, 471, 472, 473, 474, 475, 476, 477,
)


def main() -> None:
    astronaut = Image.fromarray(skimage.data.astronaut())

    detector_planes = planes(astronaut.resize((128, 128), Image.Resampling.LANCZOS))
    detector_source = (
        detector_planes.transpose(1, 2, 0).astype(numpy.float32) / numpy.float32(127.5) - 1
    )
    regressors, classifiers = run("face_detector.tflite", detector_source)

    save("astronaut_128x128.rgb", detector_planes.tobytes())
    save("blazeface_outputs.f16", halves([regressors.reshape(-1), classifiers.reshape(-1)]))

    mesh_planes = planes(astronaut.crop(face_box).resize((256, 256), Image.Resampling.LANCZOS))
    mesh_source = mesh_planes.transpose(1, 2, 0).astype(numpy.float32) / numpy.float32(255)
    landmarks, presence, tongue = run("face_landmarks_detector.tflite", mesh_source)

    save("face_256x256.rgb", mesh_planes.tobytes())
    save(
        "mesh_outputs.f16",
        halves([landmarks.reshape(-1), presence.reshape(-1), tongue.reshape(-1)]),
    )

    stored = landmarks.reshape(-1, 3).astype("<f2").astype(numpy.float32)
    points = numpy.ascontiguousarray(stored[blendshapes_subset, :2])
    (blendshapes,) = run("face_blendshapes.tflite", points)

    save("blendshapes_outputs.f16", halves([blendshapes.reshape(-1)]))

    scores = classifiers.reshape(-1)
    print(
        "detector",
        "regressors",
        float(numpy.abs(regressors).max()),
        "best logit",
        float(scores.max()),
    )
    print(
        "mesh",
        "presence logit",
        float(presence.reshape(-1)[0]),
        "tongue",
        float(tongue.reshape(-1)[0]),
    )
    print(
        "blendshapes",
        "largest",
        float(blendshapes.max()),
        "at",
        int(blendshapes.argmax()),
    )


def planes(image: Image.Image) -> numpy.ndarray:
    assert image.mode == "RGB"

    return numpy.ascontiguousarray(numpy.asarray(image).transpose(2, 0, 1))


def run(name: str, source: numpy.ndarray) -> list:
    assert name.endswith(".tflite")
    assert source.dtype == numpy.float32

    with zipfile.ZipFile(bundle_path) as bundle:
        content = bundle.read(name)

    options = litert.OpResolverType.BUILTIN_REF
    network = litert.Interpreter(
        model_content=content,
        experimental_op_resolver_type=options,
    )
    network.allocate_tensors()
    network.set_tensor(network.get_input_details()[0]["index"], source[numpy.newaxis])
    network.invoke()

    return [network.get_tensor(detail["index"]) for detail in network.get_output_details()]


def save(name: str, payload: bytes) -> None:
    assert Path(name).name == name
    assert len(payload) > 0

    (fixture_directory / name).write_bytes(payload)

    print(name, len(payload))


def halves(tensors: list) -> bytes:
    assert len(tensors) > 0

    return b"".join(tensor.astype("<f2").tobytes() for tensor in tensors)


main()
