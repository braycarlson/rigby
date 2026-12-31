# /// script
# requires-python = ">=3.13"
# ///
import math
import struct
import wave
from pathlib import Path

root = Path(__file__).resolve().parent.parent
fixture_directory = root / 'src' / 'audio' / 'converter' / 'fixtures'
rate = 16000
frames = 400
float_tag = 3
extensible_tag = 0xFFFE
pcm_tag = 1
adpcm_tag = 2
tags = (pcm_tag, adpcm_tag, float_tag)
integer_widths = (1, 2, 3, 4)
float_widths = (4, 8)
subformat_suffix = bytes.fromhex('000000001000800000aa00389b71')


def main() -> None:
    fixture_directory.mkdir(parents=True, exist_ok=True)

    for width in integer_widths:
        written_with_wave(f'pcm{8 * width}.wav', width)

    fact = chunk(b'fact', payload=struct.pack('<I', frames))

    for width in float_widths:
        written_by_hand(
            f'float{8 * width}.wav',
            [
                chunk(b'fmt ', payload=format_basic(tag=float_tag, width=width)),
                fact,
                chunk(b'data', payload=interleaved(width, True)),
            ],
        )

    written_by_hand(
        'extensible24.wav',
        [
            chunk(b'fmt ', payload=format_extensible(width=3, valid=24, subformat=pcm_tag)),
            chunk(b'data', payload=interleaved(3, False)),
        ],
    )

    written_by_hand(
        'extensible_float.wav',
        [
            chunk(b'fmt ', payload=format_extensible(width=4, valid=32, subformat=float_tag)),
            fact,
            chunk(b'data', payload=interleaved(4, True)),
        ],
    )

    written_by_hand(
        'chunks.wav',
        [
            chunk(b'LIST', payload=b'INFOISFT\x05\x00\x00\x00wave\x00'),
            chunk(b'fmt ', payload=format_basic(tag=pcm_tag, width=2)[:16]),
            chunk(b'JUNK', payload=b'\x00' * 7),
            chunk(b'data', payload=interleaved(2, False)),
        ],
    )

    written_by_hand(
        'adpcm.wav',
        [
            chunk(b'fmt ', payload=format_basic(tag=adpcm_tag, width=2)),
            chunk(b'data', payload=interleaved(2, False)),
        ],
    )

    for path in sorted(fixture_directory.glob('*.wav')):
        print(path.name, path.stat().st_size)


def first(index: int) -> float:
    assert 0 <= index < frames

    low = 0.6 * math.sin(2 * math.pi * 440 * index / rate)
    high = 0.25 * math.sin(2 * math.pi * 3000 * index / rate + 0.5)
    value = low + high

    assert abs(value) <= 1

    return value


def second(index: int) -> float:
    assert 0 <= index < frames

    value = -0.3 * math.cos(2 * math.pi * 1000 * index / rate)

    assert abs(value) <= 1

    return value


def widths_of(floating: bool) -> tuple[int, ...]:
    return float_widths if floating else integer_widths


def quantized(value: float, width: int) -> bytes:
    assert abs(value) <= 1
    assert width in integer_widths

    if width == 1:
        return bytes([128 + round(value * 127)])

    scale = (1 << (8 * width - 1)) - 1

    return round(value * scale).to_bytes(width, 'little', signed=True)


def packed(value: float, width: int, floating: bool) -> bytes:
    assert abs(value) <= 1
    assert width in widths_of(floating)

    if floating:
        return struct.pack('<f' if width == 4 else '<d', value)

    return quantized(value, width)


def interleaved(width: int, floating: bool) -> bytes:
    assert width in widths_of(floating)

    pieces = []

    for index in range(frames):
        pieces.append(packed(first(index), width, floating))
        pieces.append(packed(second(index), width, floating))

    return b''.join(pieces)


def chunk(name: bytes, *, payload: bytes) -> bytes:
    assert len(name) == 4
    assert len(payload) > 0

    padding = b'\x00' if len(payload) % 2 == 1 else b''

    return name + struct.pack('<I', len(payload)) + payload + padding


def riff(chunks: list[bytes]) -> bytes:
    assert all(len(piece) % 2 == 0 for piece in chunks)

    body = b'WAVE' + b''.join(chunks)

    return b'RIFF' + struct.pack('<I', len(body)) + body


def format_basic(*, tag: int, width: int) -> bytes:
    assert tag in tags
    assert width in widths_of(tag == float_tag)

    block = 2 * width
    fields = struct.pack('<HHIIHH', tag, 2, rate, rate * block, block, 8 * width)

    return fields + struct.pack('<H', 0)


def format_extensible(*, width: int, valid: int, subformat: int) -> bytes:
    assert width in widths_of(subformat == float_tag)
    assert valid > 0
    assert valid <= 8 * width
    assert subformat in tags

    block = 2 * width
    fields = struct.pack('<HHIIHH', extensible_tag, 2, rate, rate * block, block, 8 * width)
    extension = struct.pack('<HHI', 22, valid, 3) + struct.pack('<H', subformat) + subformat_suffix

    return fields + extension


def written_with_wave(name: str, width: int) -> None:
    assert name.endswith('.wav')
    assert width in integer_widths

    with wave.open(str(fixture_directory / name), 'wb') as file:
        file.setnchannels(2)
        file.setsampwidth(width)
        file.setframerate(rate)
        file.writeframes(interleaved(width, False))


def written_by_hand(name: str, chunks: list[bytes]) -> None:
    assert name.endswith('.wav')
    assert len(chunks) > 1

    (fixture_directory / name).write_bytes(riff(chunks))


main()
