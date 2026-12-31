# /// script
# requires-python = "==3.11.*"
# dependencies = [
#     "deepfilternet==0.5.6",
#     "numpy<2",
#     "onnxruntime",
#     "torch==2.0.1",
#     "torchaudio==2.0.2",
# ]
#
# [tool.uv.sources]
# torch = { index = "pytorch-cpu" }
# torchaudio = { index = "pytorch-cpu" }
#
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///
import hashlib
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy
import onnxruntime
import torch
from df.enhance import df_features, enhance, init_df
from libdf import DF

root = Path(__file__).resolve().parent.parent
model_directory = root / "models" / "deepfilternet3"
fixture_directory = root / "src" / "audio" / "deepfilter" / "fixtures"
attenuation_limit_db = 12
checkpoint_digest = "49c52edc8947ae1f9bf50d81530beaf3a2c3245aeaf34b6f31ff535cd22284d2"
checkpoint_url = "https://github.com/Rikorose/DeepFilterNet/raw/v0.5.6/models/DeepFilterNet3.zip"
networks = ("enc", "erb_dec", "df_dec")
frame_size = 480
white_peak = 8192
pink_row_count = 8
pink_peak = (pink_row_count + 1) * white_peak
syllable_period = 8640
syllable_voiced = 5760

segments = (
    (2400, "silent", 0, False),
    (12000, "white", 2, True),
    (21600, "pink", 4, True),
    (28800, "white", 6, True),
)


class Speech:
    def __init__(self) -> None:
        self.noise_state = 0x9E3779B9
        self.pink_rows = [0] * pink_row_count
        self.pink_total = 0
        self.resonance = [0, 0]
        self.sample_index = 0

    def next(self) -> int:
        segment = next(entry for entry in segments if self.sample_index < entry[0])
        voiced = self.voice() if segment[3] else 0

        if segment[1] == "pink":
            noise = self.pink() >> segment[2]
        elif segment[1] == "white":
            noise = self.white() >> segment[2]
        else:
            noise = 0

        self.sample_index += 1
        sample = max(-32768, min(32767, voiced + noise))

        assert abs(sample) <= 32768

        return sample

    def pink(self) -> int:
        counter = self.sample_index + 1
        row = min((counter & -counter).bit_length() - 1, pink_row_count - 1)
        fresh = self.white()
        self.pink_total += fresh - self.pink_rows[row]
        self.pink_rows[row] = fresh
        sample = self.pink_total + self.white()

        assert abs(sample) <= pink_peak

        return sample

    def voice(self) -> int:
        position = self.sample_index % syllable_period
        syllable = self.sample_index // syllable_period
        period = 180 if syllable % 2 == 0 else 236
        excitation = 2400 if self.sample_index % period == 0 else 0
        feedback = 31676 * self.resonance[0] - 15416 * self.resonance[1]
        output = excitation + (feedback >> 14)
        self.resonance = [output, self.resonance[0]]

        if position >= syllable_voiced:
            return 0

        ramp = min(position, syllable_voiced - position, 480)
        sample = (output * ramp) // 480

        assert abs(sample) <= abs(output)

        return sample

    def white(self) -> int:
        state = self.noise_state
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        self.noise_state = state
        signed = state - (1 << 32) if state & 0x80000000 else state
        sample = signed >> 18

        assert abs(sample) <= white_peak

        return sample


def main() -> None:
    speech = Speech()
    samples = numpy.array([speech.next() for _ in range(segments[-1][0])], numpy.float32) / 32768

    with tempfile.TemporaryDirectory() as directory:
        model, df_state, _ = init_df(
            model_base_dir=str(checkpoint_fetch(Path(directory))),
            log_file=None,
            log_level="WARNING",
        )

        widths = df_state.erb_widths().astype("<u2")
        enhanced = enhance(model, df_state, torch.from_numpy(samples[numpy.newaxis])).numpy()[0]

        limited = enhance(
            model,
            df_state,
            torch.from_numpy(samples[numpy.newaxis]),
            atten_lim_db=attenuation_limit_db,
        ).numpy()[0]

        features = features_of(samples).astype(numpy.float16).astype(numpy.float32)

    outputs = run(features)

    save("erb_widths.bin", widths.tobytes())
    save("features.f16", halves([features]))
    save("network.f16", network_bytes(outputs))
    save("enhanced.f16", halves([enhanced]))
    save("enhanced_limited.f16", halves([limited]))

    print("frames", features.shape[0], "widths", widths.tolist())
    print("lsnr", float(outputs["lsnr"].min()), float(outputs["lsnr"].max()))
    print("mask", float(outputs["m"].min()), float(outputs["m"].max()))
    print("coefficients", float(numpy.abs(outputs["coefs"]).max()))
    print("enhanced", float(numpy.abs(enhanced).max()), float(numpy.sqrt((enhanced**2).mean())))


def checkpoint_fetch(directory: Path) -> Path:
    assert directory.is_absolute()

    archive = directory / "DeepFilterNet3.zip"

    urllib.request.urlretrieve(checkpoint_url, archive)

    digest = hashlib.sha256(archive.read_bytes()).hexdigest()

    if digest != checkpoint_digest:
        raise SystemExit(f"the checkpoint digest is {digest}, not {checkpoint_digest}")

    with zipfile.ZipFile(archive) as bundle:
        bundle.extractall(directory)

    return directory / "DeepFilterNet3"


def features_of(samples: numpy.ndarray) -> numpy.ndarray:
    assert samples.dtype == numpy.float32
    assert samples.ndim == 1

    padded = numpy.concatenate([samples, numpy.zeros(2 * frame_size, numpy.float32)])
    audio = torch.from_numpy(padded[numpy.newaxis])
    state = DF(sr=48000, fft_size=960, hop_size=frame_size, nb_bands=32, min_nb_erb_freqs=2)
    _, erb_feature, spectrum_feature = df_features(audio, state, 96)
    erb = erb_feature.numpy()[0, 0]
    spectrum = spectrum_feature.numpy()[0, 0]

    return numpy.concatenate([erb, spectrum[..., 0], spectrum[..., 1]], axis=1)


def halves(arrays: list) -> bytes:
    assert len(arrays) > 0

    return b"".join(numpy.ascontiguousarray(array).astype("<f2").tobytes() for array in arrays)


def network_bytes(outputs: dict) -> bytes:
    assert len(outputs["lsnr"]) == 1

    steps = outputs["lsnr"].shape[1]
    lsnr = outputs["lsnr"][0, :, :]
    mask = outputs["m"][0, 0, :, :]
    coefficients = outputs["coefs"][0].reshape(steps, -1)
    per_step = numpy.concatenate([lsnr, mask, coefficients], axis=1)
    planes = [outputs[name][0, :, -1, :] for name in ("e0", "e1", "e2", "e3")]
    last = [*planes, outputs["emb"][0, -1, :], outputs["c0"][0, :, -1, :]]

    return halves([per_step, *last])


def run(features: numpy.ndarray) -> dict:
    assert features.shape[1] == 224

    options = onnxruntime.SessionOptions()
    options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL
    sessions = {name: session_of(name, options) for name in networks}
    erb = features[numpy.newaxis, numpy.newaxis, :, :32]
    spectrum = numpy.stack([features[:, 32:128], features[:, 128:]])[numpy.newaxis]
    names = ("e0", "e1", "e2", "e3", "emb", "c0", "lsnr")
    encoded = sessions["enc"].run(list(names), {"feat_erb": erb, "feat_spec": spectrum})
    outputs = dict(zip(names, encoded))
    decoder_inputs = {name: outputs[name] for name in ("emb", "e3", "e2", "e1", "e0")}
    outputs["m"] = sessions["erb_dec"].run(["m"], decoder_inputs)[0]
    df_inputs = {"emb": outputs["emb"], "c0": outputs["c0"]}
    outputs["coefs"] = sessions["df_dec"].run(["coefs"], df_inputs)[0]

    return outputs


def save(name: str, payload: bytes) -> None:
    assert Path(name).name == name
    assert len(payload) > 0

    (fixture_directory / name).write_bytes(payload)

    print(name, len(payload))


def session_of(name: str, options) -> onnxruntime.InferenceSession:
    level = onnxruntime.GraphOptimizationLevel.ORT_DISABLE_ALL

    assert name in networks
    assert options.graph_optimization_level == level

    path = str(model_directory / f"{name}.onnx")

    return onnxruntime.InferenceSession(path, options, providers=["CPUExecutionProvider"])


main()
