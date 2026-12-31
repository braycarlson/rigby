# /// script
# requires-python = "==3.13.*"
# dependencies = ["numpy", "onnxruntime"]
# ///
from collections import deque
from pathlib import Path

import numpy
import onnxruntime

root = Path(__file__).resolve().parent.parent
model_directory = root / 'models' / 'voxlock'
fixture_directory = root / 'src' / 'audio' / 'isolator' / 'fixtures'
hop = 128
window = 512
padding = 256
gain = numpy.float32(-0.5)
enrollment_samples = 48000
mixture_samples = 24000
enrollment_stride = 97
keys_stride = 1021
state_stride = 97
detector_frame = 160
detector_floor = 200
detector_margin = 10.0
detector_need = 300
detector_history = 20
provider = 'CPUExecutionProvider'
voice_names = ('enroll_n', 'k', 'v')


def main() -> None:
    fixture_directory.mkdir(parents=True, exist_ok=True)

    enrollment = signal(0x5EED, count=enrollment_samples, period_first=90, period_step=7)
    mixture = signal(0x1234567, count=mixture_samples, period_first=70, period_step=5)
    enroll = session('enroll.onnx')
    chunk = session('chunk.onnx')
    voice = dict(zip(voice_names, enroll.run(None, {'enroll': enrollment[numpy.newaxis]})))
    output, hidden, cell = isolated(chunk, voice, mixture)

    sampled = [
        voice['enroll_n'].reshape(-1)[::enrollment_stride],
        voice['k'].reshape(-1)[::keys_stride],
        voice['v'].reshape(-1)[::keys_stride],
    ]

    states = [hidden.reshape(-1)[::state_stride], cell.reshape(-1)[::state_stride]]

    save('voxlock_enrollment.f16', numpy.concatenate(sampled))
    save('voxlock_output.f16', output)
    save('voxlock_state.f16', numpy.concatenate(states))

    print('enrollment samples', [len(values) for values in sampled])
    print('output samples', len(output), 'peak', float(numpy.abs(output).max()))

    frame, voiced = lock_frame(detector_audio())

    print('detector lock frame', frame, 'first voiced', voiced[:3], 'last voiced', voiced[-1])


def signal(seed: int, *, count: int, period_first: int, period_step: int) -> numpy.ndarray:
    assert seed >> 32 == 0
    assert count > 0
    assert period_first > 0
    assert period_step > 0

    state = seed
    phase = 0
    values = []

    for index in range(count):
        state = (state * 1664525 + 1013904223) & 0xFFFFFFFF
        noise = ((state >> 9) & 0x7FFF) - 16384
        period = period_first + ((index >> 11) % 7) * period_step
        phase = (phase + 1) % period
        pulse = ((2 * phase - period) * 8192) // period
        values.append(noise + pulse)

    return (numpy.array(values, numpy.float64) * 2.0 ** -16).astype(numpy.float32)


def session(name: str) -> onnxruntime.InferenceSession:
    assert name.endswith('.onnx')

    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = 1
    path = str(model_directory / name)

    return onnxruntime.InferenceSession(path, options, providers=[provider])


def save(name: str, values: numpy.ndarray) -> None:
    assert name.endswith('.f16')
    assert values.size > 0

    payload = values.astype('<f2').tobytes()

    (fixture_directory / name).write_bytes(payload)
    print(name, len(payload))


def isolated(chunk: onnxruntime.InferenceSession, voice: dict, mixture: numpy.ndarray) -> tuple:
    assert chunk.get_providers()[0] == provider
    assert tuple(voice) == voice_names
    assert len(mixture) > padding

    padded = numpy.concatenate([mixture[1:padding + 1][::-1], mixture])
    frames = 1 + (len(padded) - window) // hop
    wave = padded[: (frames - 1) * hop + window][numpy.newaxis]
    state = numpy.zeros((6, 32, 256), numpy.float32)
    feeds = {'wav': wave, **voice, 'h': state, 'c': state.copy()}
    outputs, hidden, cell = chunk.run(None, feeds)
    angle = 2 * numpy.pi * numpy.arange(window) / window
    hann = (0.5 - 0.5 * numpy.cos(angle)).astype(numpy.float32)
    square = hann * hann
    added = numpy.zeros((frames - 1) * hop + window, numpy.float32)
    envelope = numpy.zeros_like(added)

    for index in range(frames):
        added[index * hop: index * hop + window] += outputs[0, index]
        envelope[index * hop: index * hop + window] += square

    done = frames * hop
    divided = added[:done] / numpy.where(envelope[:done] > 1e-11, envelope[:done], 1.0)

    return (divided * gain)[padding:], hidden, cell


def lock_frame(audio: numpy.ndarray) -> tuple:
    assert len(audio) >= detector_frame

    energies = deque(maxlen=detector_floor)
    voiced = []

    for index in range(len(audio) // detector_frame):
        frame = audio[index * detector_frame: (index + 1) * detector_frame]
        energy = 10 * numpy.log10((frame.astype(numpy.float32) ** 2).mean() + 1e-10)

        if energy > -90:
            energies.append(energy)

        if len(energies) >= detector_history:
            if energy >= min(energies) + detector_margin:
                voiced.append(index)

        if len(voiced) >= detector_need:
            return index, voiced

    return None, voiced


def detector_audio() -> numpy.ndarray:
    quiet = numpy.float32(2.0 ** -8)
    silence = numpy.zeros(8000, numpy.float32)
    hiss = signal(0x0BADC0DE, count=16000, period_first=50, period_step=3) * quiet
    voice = signal(0x5EED, count=64000, period_first=90, period_step=7)
    pause = signal(0x0BADC0DE, count=3200, period_first=50, period_step=3) * quiet

    return numpy.concatenate([silence, hiss, voice[:32000], pause, voice[32000:]])


main()
