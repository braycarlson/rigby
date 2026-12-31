# /// script
# requires-python = ">=3.13"
# dependencies = ["pillow"]
# ///
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from PIL import Image

root = Path(__file__).resolve().parent.parent
fixture_directory = root / "src" / "png" / "fixtures"
signature = b"\x89PNG\r\n\x1a\n"
channels_of = MappingProxyType({0: 1, 2: 3, 3: 1, 4: 2, 6: 4})
bit_depths = (1, 2, 4, 8, 16)
filter_kinds = (0, 1, 2, 3, 4)
adam7 = (
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
)


@dataclass
class Specification:
    name: str
    color_type: int
    bit_depth: int
    width: int
    height: int
    interlaced: bool
    transparency: bool = False
    filters: str = "cycle"


specifications = (
    Specification("gray1", 0, 1, 23, 17, False),
    Specification("gray2", 0, 2, 23, 17, False),
    Specification("gray4", 0, 4, 23, 17, False),
    Specification("gray8", 0, 8, 23, 17, False),
    Specification("gray16", 0, 16, 23, 17, False),
    Specification("gray1_adam7", 0, 1, 23, 17, True),
    Specification("gray2_adam7", 0, 2, 23, 17, True),
    Specification("gray4_adam7", 0, 4, 23, 17, True),
    Specification("gray8_adam7", 0, 8, 23, 17, True),
    Specification("gray16_adam7", 0, 16, 23, 17, True),
    Specification("rgb8", 2, 8, 23, 17, False),
    Specification("rgb16", 2, 16, 23, 17, False),
    Specification("rgb8_adam7", 2, 8, 23, 17, True),
    Specification("rgb16_adam7", 2, 16, 23, 17, True),
    Specification("palette1", 3, 1, 23, 17, False),
    Specification("palette2", 3, 2, 23, 17, False),
    Specification("palette4", 3, 4, 23, 17, False),
    Specification("palette8", 3, 8, 23, 17, False),
    Specification("palette1_adam7", 3, 1, 23, 17, True),
    Specification("palette2_adam7", 3, 2, 23, 17, True),
    Specification("palette4_adam7", 3, 4, 23, 17, True),
    Specification("palette8_adam7", 3, 8, 23, 17, True),
    Specification("gray_alpha8", 4, 8, 23, 17, False),
    Specification("gray_alpha16", 4, 16, 23, 17, False),
    Specification("gray_alpha8_adam7", 4, 8, 23, 17, True),
    Specification("gray_alpha16_adam7", 4, 16, 23, 17, True),
    Specification("rgba8", 6, 8, 23, 17, False),
    Specification("rgba16", 6, 16, 23, 17, False),
    Specification("rgba8_adam7", 6, 8, 23, 17, True),
    Specification("rgba16_adam7", 6, 16, 23, 17, True),
    Specification("gray2_key", 0, 2, 23, 17, False, transparency=True),
    Specification("gray8_key", 0, 8, 23, 17, False, transparency=True),
    Specification("gray16_key", 0, 16, 23, 17, True, transparency=True),
    Specification("rgb8_key", 2, 8, 23, 17, False, transparency=True),
    Specification("rgb16_key", 2, 16, 23, 17, True, transparency=True),
    Specification("palette4_alpha", 3, 4, 23, 17, False, transparency=True),
    Specification("palette8_alpha_adam7", 3, 8, 23, 17, True, transparency=True),
    Specification("rgba8_adaptive", 6, 8, 23, 17, False, filters="adaptive"),
    Specification("rgb8_adaptive_adam7", 2, 8, 23, 17, True, filters="adaptive"),
    Specification("rgba8_tiny_adam7", 6, 8, 1, 1, True),
    Specification("palette1_small_adam7", 3, 1, 5, 3, True),
    Specification("gray4_narrow", 0, 4, 1, 7, False),
)


def main() -> None:
    fixture_directory.mkdir(parents=True, exist_ok=True)
    pillow_checked = []
    computed_only = []

    for specification in specifications:
        pixels = pixels_of(specification)
        path = fixture_directory / f"{specification.name}.png"
        expected = expected_of(specification, pixels)

        path.write_bytes(png_of(specification, pixels))

        pillow = pillow_of(path, specification)

        if pillow is None:
            computed_only.append(specification.name)
        else:
            assert pillow == expected, specification.name
            pillow_checked.append(specification.name)

        (fixture_directory / f"{specification.name}.rgb").write_bytes(expected)

    for name, image in pillow_encoded():
        path = fixture_directory / f"{name}.png"

        image.save(path, optimize=True, compress_level=9)

        expected = over_black(Image.open(path).convert("RGBA"))

        (fixture_directory / f"{name}.rgb").write_bytes(expected)
        pillow_checked.append(name)

    print("checked against Pillow:", len(pillow_checked))
    print("computed from the raw samples only:", computed_only)
    print("largest fixture:", max(path.stat().st_size for path in fixture_directory.iterdir()))
    print("total bytes:", sum(path.stat().st_size for path in fixture_directory.iterdir()))


def sample_max(specification: Specification) -> int:
    assert specification.bit_depth in bit_depths

    maximum = (1 << specification.bit_depth) - 1

    assert maximum <= 65535

    return maximum


def palette_size_of(specification: Specification) -> int:
    assert specification.bit_depth in bit_depths

    size = min(1 << specification.bit_depth, 200)

    assert size <= 256

    return size


def sample(specification: Specification, *, column: int, row: int, channel: int) -> int:
    assert 0 <= column < specification.width
    assert 0 <= row < specification.height
    assert 0 <= channel < channels_of[specification.color_type]

    channels = channels_of[specification.color_type]
    maximum = sample_max(specification)

    if specification.color_type == 3:
        index = (column * 7 + row * 3) % palette_size_of(specification)

        assert index <= maximum

        return index

    alpha = specification.color_type in (4, 6) and channel == channels - 1

    if alpha:
        if column == 0:
            return 0

        if column == specification.width - 1:
            return maximum

        opacity = ((column * 41 + row * 23) * 257) % (maximum + 1)

        assert opacity <= maximum

        return opacity

    color = ((column * 37 + row * 53 + channel * 91) * 1103 + row * column) % (maximum + 1)

    assert color <= maximum

    return color


def pixel_of(specification: Specification, *, column: int, row: int) -> list[int]:
    assert 0 <= column < specification.width
    assert 0 <= row < specification.height

    return [
        sample(specification, column=column, row=row, channel=channel)
        for channel in range(channels_of[specification.color_type])
    ]


def pixels_of(specification: Specification) -> list[list[list[int]]]:
    assert specification.width > 0
    assert specification.height > 0

    return [
        [pixel_of(specification, column=column, row=row) for column in range(specification.width)]
        for row in range(specification.height)
    ]


def palette_of(specification: Specification) -> list[tuple[int, int, int]]:
    assert specification.bit_depth in bit_depths

    return [
        ((index * 47) % 256, (index * 101 + 13) % 256, (index * 7 + 200) % 256)
        for index in range(palette_size_of(specification))
    ]


def palette_alphas_of(specification: Specification) -> list[int]:
    assert specification.transparency

    return [(index * 61) % 256 for index in range(palette_size_of(specification) - 3)]


def key_of(specification: Specification, pixels: list[list[list[int]]]) -> list[int]:
    assert len(pixels) == specification.height

    return pixels[specification.height // 2][specification.width // 2]


def pack_row(row: list[list[int]], bit_depth: int) -> bytes:
    assert len(row) > 0
    assert bit_depth in bit_depths

    values = [value for pixel in row for value in pixel]

    if bit_depth == 16:
        return b"".join(struct.pack(">H", value) for value in values)

    if bit_depth == 8:
        return bytes(values)

    packed = bytearray()
    accumulator = 0
    filled = 0

    for value in values:
        accumulator = (accumulator << bit_depth) | value
        filled += bit_depth

        if filled == 8:
            packed.append(accumulator)
            accumulator = 0
            filled = 0

    if filled > 0:
        packed.append(accumulator << (8 - filled))

    return bytes(packed)


def paeth(*, left: int, up: int, corner: int) -> int:
    assert 0 <= left <= 255
    assert 0 <= up <= 255
    assert 0 <= corner <= 255

    estimate = left + up - corner
    distance_left = abs(estimate - left)
    distance_up = abs(estimate - up)
    distance_corner = abs(estimate - corner)

    if distance_left <= min(distance_up, distance_corner):
        return left

    if distance_up <= distance_corner:
        return up

    return corner


def filter_row(kind: int, *, raw: bytes, previous: bytes, step: int) -> bytes:
    assert kind in filter_kinds
    assert len(raw) == len(previous)
    assert step > 0

    result = bytearray()

    for index, value in enumerate(raw):
        left = raw[index - step] if index >= step else 0
        up = previous[index]
        corner = previous[index - step] if index >= step else 0
        nearest = paeth(left=left, up=up, corner=corner)
        predictor = [0, left, up, (left + up) // 2, nearest][kind]

        result.append((value - predictor) % 256)

    return bytes(result)


def filter_choice(
    specification: Specification,
    *,
    index: int,
    raw: bytes,
    previous: bytes,
    step: int,
) -> int:
    assert 0 <= index < specification.height
    assert len(raw) == len(previous)
    assert step > 0

    if specification.filters == "cycle":
        return filter_kinds[index % len(filter_kinds)]

    scores = []

    for kind in filter_kinds:
        filtered = filter_row(kind, raw=raw, previous=previous, step=step)
        scores.append(sum(value if value < 128 else 256 - value for value in filtered))

    return scores.index(min(scores))


def encode_rows(specification: Specification, rows: list[list[list[int]]]) -> bytes:
    assert 0 < len(rows) <= specification.height

    channels = channels_of[specification.color_type]
    step = max(1, channels * specification.bit_depth // 8)
    data = bytearray()
    previous = None

    for index, row in enumerate(rows):
        raw = pack_row(row, specification.bit_depth)

        if previous is None:
            previous = bytes(len(raw))

        kind = filter_choice(
            specification,
            index=index,
            raw=raw,
            previous=previous,
            step=step,
        )

        data.append(kind)
        data += filter_row(kind, raw=raw, previous=previous, step=step)
        previous = raw

    return bytes(data)


def filtered_of(specification: Specification, pixels: list[list[list[int]]]) -> bytes:
    assert len(pixels) == specification.height

    if not specification.interlaced:
        return encode_rows(specification, pixels)

    data = bytearray()

    for column_first, row_first, column_step, row_step in adam7:
        rows = [row[column_first::column_step] for row in pixels[row_first::row_step]]

        if rows:
            if rows[0]:
                data += encode_rows(specification, rows)

    return bytes(data)


def chunk(kind: bytes, *, data: bytes) -> bytes:
    assert len(kind) == 4
    assert len(data) < 1 << 31

    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def transparency_of(specification: Specification, pixels: list[list[list[int]]]) -> bytes:
    assert specification.transparency
    assert len(pixels) == specification.height

    if specification.color_type == 3:
        return bytes(palette_alphas_of(specification))

    return b"".join(struct.pack(">H", value) for value in key_of(specification, pixels))


def png_of(specification: Specification, pixels: list[list[list[int]]]) -> bytes:
    assert len(pixels) == specification.height

    header = struct.pack(
        ">IIBBBBB",
        specification.width,
        specification.height,
        specification.bit_depth,
        specification.color_type,
        0,
        0,
        int(specification.interlaced),
    )

    compressed = zlib.compress(filtered_of(specification, pixels), 9)
    gamma = struct.pack(">I", 45455)
    parts = [signature, chunk(b"IHDR", data=header), chunk(b"gAMA", data=gamma)]

    if specification.color_type == 3:
        entries = b"".join(bytes(entry) for entry in palette_of(specification))

        parts.append(chunk(b"PLTE", data=entries))

    if specification.transparency:
        parts.append(chunk(b"tRNS", data=transparency_of(specification, pixels)))

    parts.append(chunk(b"tEXt", data=b"Comment\x00rigby fixture"))

    for offset in range(0, len(compressed), 97):
        parts.append(chunk(b"IDAT", data=compressed[offset : offset + 97]))

    parts.append(chunk(b"IEND", data=b""))

    return b"".join(parts)


def eight_bit(value: int, *, bit_depth: int) -> int:
    assert 0 <= value < 1 << bit_depth
    assert bit_depth in bit_depths

    if bit_depth == 16:
        level = value >> 8
    else:
        level = value * 255 // ((1 << bit_depth) - 1)

    assert level <= 255

    return level


def composite(*, color: int, alpha: int) -> int:
    assert 0 <= color <= 255
    assert 0 <= alpha <= 255

    level = (color * alpha + 127) // 255

    assert level <= color

    return level


def expected_of(specification: Specification, pixels: list[list[list[int]]]) -> bytes:
    assert len(pixels) == specification.height

    output = bytearray()
    bit_depth = specification.bit_depth
    key = key_of(specification, pixels) if specification.transparency else None
    palette = palette_of(specification)
    alphas = palette_alphas_of(specification) if specification.transparency else []

    for row in pixels:
        for pixel in row:
            if specification.color_type == 3:
                index = pixel[0]
                alpha = alphas[index] if index < len(alphas) else 255

                output += bytes(
                    composite(color=component, alpha=alpha) for component in palette[index]
                )
            elif specification.color_type in (0, 2):
                if pixel == key:
                    output += b"\x00\x00\x00"
                elif specification.color_type == 0:
                    output += bytes([eight_bit(pixel[0], bit_depth=bit_depth)] * 3)
                else:
                    output += bytes(eight_bit(value, bit_depth=bit_depth) for value in pixel)
            else:
                alpha = eight_bit(pixel[-1], bit_depth=bit_depth)
                colors = pixel[:1] * 3 if specification.color_type == 4 else pixel[:3]
                levels = [eight_bit(value, bit_depth=bit_depth) for value in colors]
                output += bytes(composite(color=level, alpha=alpha) for level in levels)

    return bytes(output)


def over_black(rgba: Image.Image) -> bytes:
    assert rgba.mode == "RGBA"

    return bytes(
        composite(color=component, alpha=alpha)
        for red, green, blue, alpha in rgba.get_flattened_data()
        for component in (red, green, blue)
    )


def pillow_of(path: Path, specification: Specification) -> bytes | None:
    assert path.stem == specification.name

    image = Image.open(path)
    image.load()

    if specification.transparency:
        if specification.bit_depth == 16:
            return None

        if specification.color_type == 0:
            if specification.bit_depth < 8:
                return None

    if specification.color_type == 0:
        if specification.bit_depth == 16:
            return bytes(value >> 8 for value in image.get_flattened_data() for _ in range(3))

    return over_black(image.convert("RGBA"))


def pillow_encoded() -> list[tuple[str, Image.Image]]:
    gradient = Image.new("RGBA", (31, 19))

    for row in range(19):
        for column in range(31):
            pixel = (column * 8, row * 13, (column * row) % 256, (column * 9 + row * 4) % 256)

            gradient.putpixel((column, row), pixel)

    palette = gradient.convert("RGB").quantize(colors=37)

    return [("pillow_rgba_optimized", gradient), ("pillow_palette", palette)]


main()
