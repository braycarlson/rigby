# /// script
# requires-python = "==3.13.*"
# dependencies = ["ai-edge-litert", "numpy", "pillow"]
# ///
import io
import math
import subprocess
import zipfile
from pathlib import Path

import numpy
from ai_edge_litert import interpreter as litert
from PIL import Image

root = Path(__file__).resolve().parent.parent
bundle_path = root / "models" / "gesture_recognizer.task"
clip_path = root / "clips" / "desk.mp4"
fixture_directory = root / "src" / "engine" / "fixtures"
frame_extent = (1920, 1080)
frame_seconds = "5"
palm_box = (1000, 410, 1360, 770)
palm_extent = 192
palm_scale = 2.6
palm_shift = -0.5
hand_extent = 224
landmark_count = 21
anchor_count = 24 * 24 * 2 + 12 * 12 * 6
depth_scale = 0.4
gesture_labels = (
    "None",
    "Closed_Fist",
    "Open_Palm",
    "Pointing_Up",
    "Thumb_Down",
    "Thumb_Up",
    "Victory",
    "ILoveYou",
)


def main() -> None:
    frame = frame_read()

    palm_image = frame.crop(palm_box).resize((palm_extent, palm_extent), Image.Resampling.LANCZOS)
    palm_planes = planes(palm_image)
    palm_sources = {"input_1": source_of(palm_planes)}
    palm = run("hand_landmarker.task/hand_detector.tflite", palm_sources)
    regressors = palm["Identity"].reshape(-1, 18)
    scores = palm["Identity_1"].reshape(-1)

    save("hand_192x192.rgb", palm_planes.tobytes())
    save("palm_outputs.f16", halves([regressors.reshape(-1), scores]))

    hand_box = hand_crop_of(regressors=regressors, scores=scores)
    hand_image = frame.crop(hand_box).resize((hand_extent, hand_extent), Image.Resampling.LANCZOS)
    hand_planes = planes(hand_image)
    hand_sources = {"input_1": source_of(hand_planes)}
    hand = run("hand_landmarker.task/hand_landmarks_detector.tflite", hand_sources)
    landmarks = hand["Identity"].reshape(-1)
    presence = hand["Identity_1"].reshape(-1)

    save("hand_224x224.rgb", hand_planes.tobytes())
    save("hand_landmarks_outputs.f16", halves([landmarks, presence]))

    embedder_sources = {
        "hand": embedder_input_of(landmarks),
        "handedness": numpy.zeros((1, 1), numpy.float32),
        "world_hand": numpy.zeros((1, landmark_count, 3), numpy.float32),
    }

    embedder = run("hand_gesture_recognizer.task/gesture_embedder.tflite", embedder_sources)
    embedding = embedder["Identity"]
    classifier_sources = {"hand_embedding": embedding}
    classifier_path = "hand_gesture_recognizer.task/canned_gesture_classifier.tflite"
    classifier = run(classifier_path, classifier_sources)
    probabilities = classifier["Identity"].reshape(-1)

    save("gesture_outputs.f16", halves([embedding.reshape(-1), probabilities]))

    print("hand", "box", hand_box, "presence", float(presence[0]))
    print(
        "gesture",
        gesture_labels[int(probabilities.argmax())],
        float(probabilities.max()),
        "embedding largest",
        float(embedding.max()),
    )


def member(path: str) -> bytes:
    assert path.count("/") == 1

    bundle_name, member_name = path.split("/")

    with zipfile.ZipFile(bundle_path) as bundle:
        nested = bundle.read(bundle_name)

    with zipfile.ZipFile(io.BytesIO(nested)) as archive:
        return archive.read(member_name)


def frame_read() -> Image.Image:
    command = [
        "ffmpeg",
        "-loglevel",
        "error",
        "-ss",
        frame_seconds,
        "-i",
        str(clip_path),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]

    pixels = subprocess.run(command, check=True, capture_output=True).stdout

    return Image.frombytes("RGB", frame_extent, pixels)


def planes(image: Image.Image) -> numpy.ndarray:
    assert image.mode == "RGB"

    return numpy.ascontiguousarray(numpy.asarray(image).transpose(2, 0, 1))


def source_of(image_planes: numpy.ndarray) -> numpy.ndarray:
    assert image_planes.dtype == numpy.uint8
    assert len(image_planes) == 3

    pixels = image_planes.transpose(1, 2, 0).astype(numpy.float32) / numpy.float32(255)

    return pixels[numpy.newaxis]


def run(path: str, sources: dict) -> dict:
    assert path.endswith(".tflite")
    assert len(sources) > 0

    options = litert.OpResolverType.BUILTIN_REF
    network = litert.Interpreter(
        model_content=member(path),
        experimental_op_resolver_type=options,
    )
    network.allocate_tensors()

    for detail in network.get_input_details():
        network.set_tensor(detail["index"], sources[detail["name"]])

    network.invoke()

    return {
        detail["name"]: network.get_tensor(detail["index"])
        for detail in network.get_output_details()
    }


def save(name: str, payload: bytes) -> None:
    assert Path(name).name == name
    assert len(payload) > 0

    (fixture_directory / name).write_bytes(payload)

    print(name, len(payload))


def halves(tensors: list) -> bytes:
    assert len(tensors) > 0

    return b"".join(tensor.astype("<f2").tobytes() for tensor in tensors)


def anchor_of(index: int) -> tuple:
    assert 0 <= index < anchor_count

    if index < 24 * 24 * 2:
        cell = index // 2
        side = 24
    else:
        cell = (index - 24 * 24 * 2) // 6
        side = 12

    return ((cell % side + 0.5) / side, (cell // side + 0.5) / side)


def hand_crop_of(*, regressors: numpy.ndarray, scores: numpy.ndarray) -> tuple:
    assert len(regressors) == len(scores)

    best = int(scores.argmax())
    anchor = anchor_of(best)
    values = regressors[best] / numpy.float32(palm_extent)
    side = palm_box[2] - palm_box[0]
    center_x = palm_box[0] + (anchor[0] + values[0]) * side
    center_y = palm_box[1] + (anchor[1] + values[1]) * side
    wrist = (anchor[0] + values[4], anchor[1] + values[5])
    middle = (anchor[0] + values[8], anchor[1] + values[9])
    rotation = math.pi / 2 - math.atan2(-(middle[1] - wrist[1]), middle[0] - wrist[0])
    crop_center_y = center_y + palm_shift * values[3] * side
    crop_half = palm_scale * max(values[2], values[3]) * side / 2

    print(
        "palm",
        "anchor",
        best,
        "probability",
        float(1 / (1 + math.exp(-float(scores[best])))),
        "rotation degrees",
        math.degrees(math.remainder(rotation, 2 * math.pi)),
    )

    return (
        round(center_x - crop_half),
        round(crop_center_y - crop_half),
        round(center_x + crop_half),
        round(crop_center_y + crop_half),
    )


def embedder_input_of(landmarks: numpy.ndarray) -> numpy.ndarray:
    assert landmarks.size == landmark_count * 3

    stored = landmarks.astype("<f2").astype(numpy.float32).reshape(landmark_count, 3)
    points = stored / numpy.float32(hand_extent)
    points[:, 2] /= numpy.float32(depth_scale)
    centered = points - points[0]
    spread_x = centered[:, 0].max() - centered[:, 0].min()
    spread_y = centered[:, 1].max() - centered[:, 1].min()
    spread = numpy.maximum(spread_x, spread_y) + numpy.float32(1e-5)

    return (centered / spread).astype(numpy.float32)[numpy.newaxis]


main()
