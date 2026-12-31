# /// script
# requires-python = ">=3.13"
# dependencies = ["numpy", "pillow", "scipy"]
# ///
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

import numpy as np
from PIL import Image
from scipy.optimize import least_squares

root = Path(__file__).resolve().parent.parent
fixture_directory = root / "src" / "grade" / "fixtures"
sample_path = root / "assets" / "look_sample.jpg"
chart_band_rows = 12
chart_height = 36
chart_saturations = (0.0, 0.45, 0.9)
chart_width = 64
chroma_range = 112.0
luma_black = 16.0
luma_range = 219.0
gray_chroma_max = 0.5
monochrome_saturation_max = 0.05
sample_extent = (128, 72)
transparent = (0, 0, 0, 0.0)
vignette_shapes = ("radial", "vertical")
centered = MappingProxyType({"center": (0.5, 0.5), "shape": "radial"})

filters = (
    {
        "name": "clarendon",
        "label": "Clarendon",
        "chain": [("contrast", 1.2), ("saturate", 1.35)],
        "layers": [{"paint": ("solid", (127, 187, 227, 0.2)), "blend": "overlay", "opacity": 1.0}],
        "vignette": None,
    },
    {
        "name": "gingham",
        "label": "Gingham",
        "chain": [("brightness", 1.05), ("hue-rotate", -10)],
        "layers": [
            {"paint": ("solid", (230, 230, 250, 1.0)), "blend": "soft-light", "opacity": 1.0},
        ],
        "vignette": None,
    },
    {
        "name": "moon",
        "label": "Moon",
        "chain": [("grayscale", 1.0), ("contrast", 1.1), ("brightness", 1.1)],
        "layers": [
            {"paint": ("solid", (160, 160, 160, 1.0)), "blend": "soft-light", "opacity": 1.0},
            {"paint": ("solid", (56, 56, 56, 1.0)), "blend": "lighten", "opacity": 1.0},
        ],
        "vignette": None,
    },
    {
        "name": "lark",
        "label": "Lark",
        "chain": [("contrast", 0.9)],
        "layers": [
            {"paint": ("solid", (34, 37, 63, 1.0)), "blend": "color-dodge", "opacity": 1.0},
            {"paint": ("solid", (242, 242, 242, 0.8)), "blend": "darken", "opacity": 1.0},
        ],
        "vignette": None,
    },
    {
        "name": "reyes",
        "label": "Reyes",
        "chain": [("sepia", 0.22), ("brightness", 1.1), ("contrast", 0.85), ("saturate", 0.75)],
        "layers": [
            {"paint": ("solid", (239, 205, 173, 1.0)), "blend": "soft-light", "opacity": 0.5},
        ],
        "vignette": None,
    },
    {
        "name": "slumber",
        "label": "Slumber",
        "chain": [("saturate", 0.66), ("brightness", 1.05)],
        "layers": [
            {"paint": ("solid", (69, 41, 12, 0.4)), "blend": "lighten", "opacity": 1.0},
            {"paint": ("solid", (125, 105, 24, 0.5)), "blend": "soft-light", "opacity": 1.0},
        ],
        "vignette": None,
    },
    {
        "name": "aden",
        "label": "Aden",
        "chain": [("hue-rotate", -20), ("contrast", 0.9), ("saturate", 0.85), ("brightness", 1.2)],
        "layers": [
            {
                "paint": ("linear", "right", [((66, 10, 14, 0.2), None), (transparent, None)]),
                "blend": "darken",
                "opacity": 1.0,
            },
        ],
        "vignette": None,
    },
    {
        "name": "perpetua",
        "label": "Perpetua",
        "chain": [],
        "layers": [
            {
                "paint": (
                    "linear",
                    "bottom",
                    [((0, 91, 154, 1.0), None), ((230, 193, 61, 1.0), None)],
                ),
                "blend": "soft-light",
                "opacity": 0.5,
            },
        ],
        "vignette": {"center": (0.5, 0.5), "shape": "vertical"},
    },
    {
        "name": "mayfair",
        "label": "Mayfair",
        "chain": [("contrast", 1.1), ("saturate", 1.1)],
        "layers": [
            {
                "paint": (
                    "radial",
                    (0.4, 0.4),
                    [
                        ((255, 255, 255, 0.8), None),
                        ((255, 200, 200, 0.6), None),
                        ((17, 17, 17, 1.0), 0.6),
                    ],
                ),
                "blend": "overlay",
                "opacity": 0.4,
            },
        ],
        "vignette": {"center": (0.4, 0.4), "shape": "radial"},
    },
    {
        "name": "rise",
        "label": "Rise",
        "chain": [("brightness", 1.05), ("sepia", 0.2), ("contrast", 0.9), ("saturate", 0.9)],
        "layers": [
            {
                "paint": (
                    "radial",
                    (0.5, 0.5),
                    [((236, 205, 169, 0.15), 0.55), ((50, 30, 7, 0.4), None)],
                ),
                "blend": "multiply",
                "opacity": 1.0,
            },
            {
                "paint": ("radial", (0.5, 0.5), [((232, 197, 152, 0.8), None), (transparent, 0.9)]),
                "blend": "overlay",
                "opacity": 0.6,
            },
        ],
        "vignette": centered,
    },
    {
        "name": "hudson",
        "label": "Hudson",
        "chain": [("brightness", 1.2), ("contrast", 0.9), ("saturate", 1.1)],
        "layers": [
            {
                "paint": (
                    "radial",
                    (0.5, 0.5),
                    [((166, 177, 255, 1.0), 0.5), ((52, 33, 52, 1.0), None)],
                ),
                "blend": "multiply",
                "opacity": 0.5,
            },
        ],
        "vignette": centered,
    },
    {
        "name": "valencia",
        "label": "Valencia",
        "chain": [("contrast", 1.08), ("brightness", 1.08), ("sepia", 0.08)],
        "layers": [{"paint": ("solid", (58, 3, 57, 1.0)), "blend": "exclusion", "opacity": 0.5}],
        "vignette": None,
    },
    {
        "name": "x_pro_ii",
        "label": "X-Pro II",
        "chain": [("sepia", 0.3)],
        "layers": [
            {
                "paint": (
                    "radial",
                    (0.5, 0.5),
                    [((230, 231, 224, 1.0), 0.4), ((43, 42, 161, 0.6), 1.1)],
                ),
                "blend": "color-burn",
                "opacity": 1.0,
            },
        ],
        "vignette": centered,
    },
    {
        "name": "willow",
        "label": "Willow",
        "chain": [("grayscale", 0.5), ("contrast", 0.95), ("brightness", 0.9)],
        "layers": [{"paint": ("solid", (216, 205, 203, 1.0)), "blend": "color", "opacity": 1.0}],
        "vignette": None,
    },
    {
        "name": "lo_fi",
        "label": "Lo-Fi",
        "chain": [("saturate", 1.1), ("contrast", 1.5)],
        "layers": [
            {
                "paint": ("radial", (0.5, 0.5), [(transparent, 0.7), ((34, 34, 34, 1.0), 1.5)]),
                "blend": "multiply",
                "opacity": 1.0,
            },
        ],
        "vignette": centered,
    },
    {
        "name": "inkwell",
        "label": "Inkwell",
        "chain": [("sepia", 0.3), ("contrast", 1.1), ("brightness", 1.1), ("grayscale", 1.0)],
        "layers": [],
        "vignette": None,
    },
    {
        "name": "nashville",
        "label": "Nashville",
        "chain": [("sepia", 0.2), ("contrast", 1.2), ("brightness", 1.05), ("saturate", 1.2)],
        "layers": [
            {"paint": ("solid", (247, 176, 153, 0.56)), "blend": "darken", "opacity": 1.0},
            {"paint": ("solid", (0, 70, 150, 0.4)), "blend": "lighten", "opacity": 1.0},
        ],
        "vignette": None,
    },
    {
        "name": "stinson",
        "label": "Stinson",
        "chain": [("contrast", 0.75), ("saturate", 0.85), ("brightness", 1.15)],
        "layers": [
            {"paint": ("solid", (240, 149, 128, 0.2)), "blend": "soft-light", "opacity": 1.0},
        ],
        "vignette": None,
    },
    {
        "name": "brannan",
        "label": "Brannan",
        "chain": [("sepia", 0.5), ("contrast", 1.4)],
        "layers": [{"paint": ("solid", (161, 44, 199, 0.31)), "blend": "lighten", "opacity": 1.0}],
        "vignette": None,
    },
    {
        "name": "brooklyn",
        "label": "Brooklyn",
        "chain": [("contrast", 0.9), ("brightness", 1.1)],
        "layers": [
            {
                "paint": (
                    "radial",
                    (0.5, 0.5),
                    [((168, 223, 193, 0.4), 0.7), ((196, 183, 200, 1.0), None)],
                ),
                "blend": "overlay",
                "opacity": 1.0,
            },
        ],
        "vignette": centered,
    },
    {
        "name": "toaster",
        "label": "Toaster",
        "chain": [("contrast", 1.5), ("brightness", 0.9)],
        "layers": [
            {
                "paint": (
                    "radial",
                    (0.5, 0.5),
                    [((128, 78, 15, 1.0), None), ((59, 0, 59, 1.0), None)],
                ),
                "blend": "screen",
                "opacity": 1.0,
            },
        ],
        "vignette": centered,
    },
    {
        "name": "walden",
        "label": "Walden",
        "chain": [("brightness", 1.1), ("hue-rotate", -10), ("sepia", 0.3), ("saturate", 1.6)],
        "layers": [{"paint": ("solid", (0, 68, 204, 1.0)), "blend": "screen", "opacity": 0.3}],
        "vignette": None,
    },
    {
        "name": "1977",
        "label": "1977",
        "chain": [("contrast", 1.1), ("brightness", 1.1), ("saturate", 1.3)],
        "layers": [{"paint": ("solid", (243, 106, 188, 0.3)), "blend": "screen", "opacity": 1.0}],
        "vignette": None,
    },
    {
        "name": "kelvin",
        "label": "Kelvin",
        "chain": [],
        "layers": [
            {"paint": ("solid", (56, 44, 52, 1.0)), "blend": "color-dodge", "opacity": 1.0},
            {"paint": ("solid", (183, 125, 33, 1.0)), "blend": "overlay", "opacity": 1.0},
        ],
        "vignette": None,
    },
    {
        "name": "maven",
        "label": "Maven",
        "chain": [("sepia", 0.25), ("brightness", 0.95), ("contrast", 0.95), ("saturate", 1.5)],
        "layers": [{"paint": ("solid", (3, 230, 26, 0.2)), "blend": "hue", "opacity": 1.0}],
        "vignette": None,
    },
)


@dataclass
class Recipe:
    black: float
    contrast: float
    gamma: float
    highlights: tuple
    hue: float
    midtones: tuple
    saturation: float
    shadows: tuple
    vignette: dict | None
    white: float


parameter_lower = (-0.6, 0.5, 0.4, -1.0, 0.0, -90.0, -0.55, -0.55, -0.55, -0.55, -0.55, -0.55)
parameter_start = (0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
parameter_upper = (0.5, 1.6, 2.5, 1.0, 2.5, 90.0, 0.55, 0.55, 0.55, 0.55, 0.55, 0.55)
vignette_lower = (0.0, 0.0, 0.0, -0.4, -0.4)
vignette_start = (0.2, 0.0, 0.5, 0.0, 0.0)
vignette_upper = (1.0, 1.0, 0.95, 0.4, 0.4)


def main() -> None:
    wanted = set(sys.argv[1:]) or {look["name"] for look in filters}
    board = chart().astype(np.float64) / 255.0
    images = [board, sample()]
    fixture_directory.mkdir(parents=True, exist_ok=True)

    for look in filters:
        if look["name"] not in wanted:
            continue

        fixture_written(look, board)
        recipe, errors = fitted(look, images)
        report = ", ".join(f"{error:.2f}" for error in errors)
        print(f"{look['label']}: mean error {report}", file=sys.stderr)
        print(zig_recipe(look, recipe))
        print()


def quantize(value: float) -> int:
    assert 0 <= value <= 1

    level = math.floor(255.0 * value + 0.5)

    assert level <= 255

    return level


def hsv_of(*, hue: float, saturation: float, value: float) -> tuple:
    assert 0 <= hue < 1
    assert 0 <= saturation <= 1
    assert 0 <= value <= 1

    sector = math.floor(hue * 6.0)
    fraction = hue * 6.0 - sector
    low = value * (1.0 - saturation)
    falling = value * (1.0 - saturation * fraction)
    rising = value * (1.0 - saturation * (1.0 - fraction))

    table = (
        (value, rising, low),
        (falling, value, low),
        (low, value, rising),
        (low, falling, value),
        (rising, low, value),
        (value, low, falling),
    )

    return table[sector % 6]


def chart() -> np.ndarray:
    shape = (chart_height, chart_width, 3)
    pixels = np.zeros(shape, dtype=np.uint8)

    for row in range(chart_height):
        saturation = chart_saturations[row // chart_band_rows]
        value = 0.08 + 0.88 * (row % chart_band_rows) / (chart_band_rows - 1)

        for column in range(chart_width):
            color = hsv_of(hue=column / chart_width, saturation=saturation, value=value)
            levels = [quantize(channel) for channel in color]
            pixels[row, column] = levels

    return pixels


def clamped(values: np.ndarray) -> np.ndarray:
    assert np.isfinite(values).all()

    return np.clip(values, 0.0, 1.0)


def matrix_applied(image: np.ndarray, matrix: list) -> np.ndarray:
    assert image.shape[-1] == 3
    assert len(matrix) == 3

    weights = np.asarray(matrix, dtype=np.float64)

    return clamped(image @ weights.T)


def grayscale_matrix(amount: float) -> list:
    assert amount >= 0

    rest = 1.0 - min(amount, 1.0)

    return [
        [0.2126 + 0.7874 * rest, 0.7152 - 0.7152 * rest, 0.0722 - 0.0722 * rest],
        [0.2126 - 0.2126 * rest, 0.7152 + 0.2848 * rest, 0.0722 - 0.0722 * rest],
        [0.2126 - 0.2126 * rest, 0.7152 - 0.7152 * rest, 0.0722 + 0.9278 * rest],
    ]


def sepia_matrix(amount: float) -> list:
    assert amount >= 0

    rest = 1.0 - min(amount, 1.0)

    return [
        [0.393 + 0.607 * rest, 0.769 - 0.769 * rest, 0.189 - 0.189 * rest],
        [0.349 - 0.349 * rest, 0.686 + 0.314 * rest, 0.168 - 0.168 * rest],
        [0.272 - 0.272 * rest, 0.534 - 0.534 * rest, 0.131 + 0.869 * rest],
    ]


def saturate_matrix(amount: float) -> list:
    assert amount >= 0

    return [
        [0.213 + 0.787 * amount, 0.715 - 0.715 * amount, 0.072 - 0.072 * amount],
        [0.213 - 0.213 * amount, 0.715 + 0.285 * amount, 0.072 - 0.072 * amount],
        [0.213 - 0.213 * amount, 0.715 - 0.715 * amount, 0.072 + 0.928 * amount],
    ]


def hue_rotate_matrix(degrees: float) -> list:
    assert abs(degrees) <= 360

    cosine = math.cos(math.radians(degrees))
    sine = math.sin(math.radians(degrees))

    return [
        [
            0.213 + cosine * 0.787 - sine * 0.213,
            0.715 - cosine * 0.715 - sine * 0.715,
            0.072 - cosine * 0.072 + sine * 0.928,
        ],
        [
            0.213 - cosine * 0.213 + sine * 0.143,
            0.715 + cosine * 0.285 + sine * 0.140,
            0.072 - cosine * 0.072 - sine * 0.283,
        ],
        [
            0.213 - cosine * 0.213 - sine * 0.787,
            0.715 - cosine * 0.715 + sine * 0.715,
            0.072 + cosine * 0.928 + sine * 0.072,
        ],
    ]


def chain_applied(image: np.ndarray, chain: list) -> np.ndarray:
    assert image.shape[-1] == 3
    assert all(len(step) == 2 for step in chain)

    for operation, amount in chain:
        match operation:
            case "brightness":
                image = clamped(image * amount)
            case "contrast":
                image = clamped((image - 0.5) * amount + 0.5)
            case "grayscale":
                image = matrix_applied(image, grayscale_matrix(amount))
            case "hue-rotate":
                image = matrix_applied(image, hue_rotate_matrix(amount))
            case "saturate":
                image = matrix_applied(image, saturate_matrix(amount))
            case "sepia":
                image = matrix_applied(image, sepia_matrix(amount))
            case _:
                message = f"CSS has no filter function named {operation}"
                raise ValueError(message)

    return image


def positions_of(stops: list) -> list:
    assert len(stops) > 1

    positions = [position for _, position in stops]

    if positions[0] is None:
        positions[0] = 0.0

    if positions[-1] is None:
        positions[-1] = 1.0

    highest = positions[0]

    for index in range(1, len(positions)):
        if positions[index] is not None:
            highest = max(highest, positions[index])
            positions[index] = highest

    for index in range(1, len(positions) - 1):
        if positions[index] is not None:
            continue

        end = next(later for later in range(index, len(positions)) if positions[later] is not None)
        start = positions[index - 1]
        span = end - index + 1
        positions[index] = start + (positions[end] - start) / span

    return positions


def gradient_at(share: np.ndarray, stops: list) -> tuple:
    assert share.min() >= 0
    assert len(stops) > 1

    positions = positions_of(stops)

    rows = [
        [
            color[0] / 255.0 * color[3],
            color[1] / 255.0 * color[3],
            color[2] / 255.0 * color[3],
            color[3],
        ]
        for color, _ in stops
    ]

    premultiplied = np.array(rows)
    channels = [np.interp(share, positions, premultiplied[:, channel]) for channel in range(4)]
    alpha = channels[3]
    safe = np.maximum(alpha, 1e-12)
    colors = [np.where(alpha > 0, channel / safe, 0.0) for channel in channels[:3]]

    return np.stack(colors, -1), alpha


def paint_of(paint: tuple, *, height: int, width: int) -> tuple:
    assert len(paint) > 1
    assert height > 0
    assert width > 0

    rows, columns = np.mgrid[0:height, 0:width]
    across = columns + 0.5
    down = rows + 0.5

    match paint[0]:
        case "solid":
            color = np.array(paint[1][:3], dtype=np.float64) / 255.0
            shape = (height, width, 3)
            plane = (height, width)

            return np.broadcast_to(color, shape), np.full(plane, paint[1][3])
        case "linear":
            share = across / width if paint[1] == "right" else down / height

            return gradient_at(share, paint[2])
        case "radial":
            center_across = paint[1][0] * width
            center_down = paint[1][1] * height
            reach_across = max(center_across, width - center_across)
            reach_down = max(center_down, height - center_down)
            reach = math.hypot(reach_across, reach_down)
            share = np.hypot(across - center_across, down - center_down) / reach

            return gradient_at(share, paint[2])
        case _:
            message = f"CSS has no paint named {paint[0]}"
            raise ValueError(message)


def luminosity_of(color: np.ndarray) -> np.ndarray:
    assert color.shape[-1] == 3

    return 0.3 * color[..., 0] + 0.59 * color[..., 1] + 0.11 * color[..., 2]


def color_clipped(color: np.ndarray) -> np.ndarray:
    assert color.shape[-1] == 3

    luminosity = luminosity_of(color)[..., None]
    low = color.min(-1, keepdims=True)
    high = color.max(-1, keepdims=True)
    raised = luminosity + (color - luminosity) * luminosity / np.maximum(luminosity - low, 1e-12)
    color = np.where(low < 0, raised, color)
    headroom = np.maximum(high - luminosity, 1e-12)
    lowered = luminosity + (color - luminosity) * (1 - luminosity) / headroom

    return np.where(high > 1, lowered, color)


def luminosity_set(color: np.ndarray, *, luminosity: np.ndarray) -> np.ndarray:
    assert color.shape[:-1] == luminosity.shape

    shift = luminosity - luminosity_of(color)

    return color_clipped(color + shift[..., None])


def saturation_of(color: np.ndarray) -> np.ndarray:
    assert color.shape[-1] == 3

    return color.max(-1) - color.min(-1)


def saturation_set(color: np.ndarray, *, saturation: np.ndarray) -> np.ndarray:
    assert color.shape[:-1] == saturation.shape

    low = color.min(-1, keepdims=True)
    span = color.max(-1, keepdims=True) - low

    return np.where(span > 0, (color - low) * saturation[..., None] / np.maximum(span, 1e-12), 0.0)


def blended(mode: str, *, backdrop: np.ndarray, source: np.ndarray) -> np.ndarray:
    assert len(mode) > 0
    assert backdrop.shape == source.shape

    match mode:
        case "color":
            return luminosity_set(source, luminosity=luminosity_of(backdrop))
        case "color-burn":
            burned = 1 - np.minimum(1.0, (1 - backdrop) / np.maximum(source, 1e-12))
            burned = np.where(source <= 0, 0.0, burned)

            return np.where(backdrop >= 1, 1.0, burned)
        case "color-dodge":
            dodged = np.minimum(1.0, backdrop / np.maximum(1 - source, 1e-12))
            dodged = np.where(source >= 1, 1.0, dodged)

            return np.where(backdrop <= 0, 0.0, dodged)
        case "darken":
            return np.minimum(backdrop, source)
        case "exclusion":
            return backdrop + source - 2 * backdrop * source
        case "hue":
            saturated = saturation_set(source, saturation=saturation_of(backdrop))

            return luminosity_set(saturated, luminosity=luminosity_of(backdrop))
        case "lighten":
            return np.maximum(backdrop, source)
        case "multiply":
            return backdrop * source
        case "overlay":
            low = 2 * backdrop * source
            high = 1 - 2 * (1 - backdrop) * (1 - source)

            return np.where(backdrop <= 0.5, low, high)
        case "screen":
            return backdrop + source - backdrop * source
        case "soft-light":
            quartic = ((16 * backdrop - 12) * backdrop + 4) * backdrop
            darker = np.where(backdrop <= 0.25, quartic, np.sqrt(backdrop))
            low = backdrop - (1 - 2 * source) * backdrop * (1 - backdrop)
            high = backdrop + (2 * source - 1) * (darker - backdrop)

            return np.where(source <= 0.5, low, high)
        case _:
            message = f"CSS has no blend mode named {mode}"
            raise ValueError(message)


def cssgram_applied(image: np.ndarray, look: dict) -> np.ndarray:
    assert image.ndim == 3
    assert len(look["layers"]) + len(look["chain"]) > 0

    height, width = image.shape[:2]

    for layer in look["layers"]:
        color, alpha = paint_of(layer["paint"], height=height, width=width)
        coverage = (alpha * layer["opacity"])[..., None]
        mixed = blended(layer["blend"], backdrop=image, source=color)
        image = clamped((1 - coverage) * image + coverage * mixed)

    return chain_applied(image, look["chain"])


def ycbcr_of(image: np.ndarray) -> tuple:
    assert image.shape[-1] == 3

    red, green, blue = image[..., 0], image[..., 1], image[..., 2]
    luma = luma_black + luma_range * (0.299 * red + 0.587 * green + 0.114 * blue)
    blue_difference = 128 + 224 * (-0.168736 * red - 0.331264 * green + 0.5 * blue)
    red_difference = 128 + 224 * (0.5 * red - 0.418688 * green - 0.081312 * blue)

    return luma, blue_difference, red_difference


def rgb_of(
    luma: np.ndarray,
    *,
    blue_difference: np.ndarray,
    red_difference: np.ndarray,
) -> np.ndarray:
    assert luma.shape == blue_difference.shape
    assert luma.shape == red_difference.shape

    level = (luma - luma_black) / luma_range
    blue = (blue_difference - 128) / 224
    red = (red_difference - 128) / 224

    channels = [
        level + 1.402 * red,
        level - 0.344136 * blue - 0.714136 * red,
        level + 1.772 * blue,
    ]

    return clamped(np.stack(channels, -1))


def edge_of(vignette: dict, tone: np.ndarray) -> np.ndarray:
    assert vignette["radius"] < 1
    assert tone.ndim == 2

    height, width = tone.shape
    rows, columns = np.mgrid[0:height, 0:width]
    center_across = vignette["center"][0] * width
    center_down = vignette["center"][1] * height
    reach_across = max(center_across, width - center_across)
    reach_down = max(center_down, height - center_down)
    reach = math.hypot(reach_across, reach_down)
    distance = np.hypot(columns + 0.5 - center_across, rows + 0.5 - center_down) / reach

    if vignette["shape"] == "vertical":
        distance = (rows + 0.5) / height

    ramp = np.clip((distance - vignette["radius"]) / max(1 - vignette["radius"], 1e-6), 0, 1)

    return ramp * (1 - vignette["protection"] * tone)


def tint_of(recipe: Recipe, tone: np.ndarray, axis: int) -> np.ndarray:
    assert tone.ndim == 2
    assert 0 <= axis < len(recipe.shadows)

    shadow = (1 - tone) ** 2 * recipe.shadows[axis]
    midtone = 2 * tone * (1 - tone) * recipe.midtones[axis]
    highlight = tone**2 * recipe.highlights[axis]

    return chroma_range * (shadow + midtone + highlight)


def engine_applied(image: np.ndarray, recipe: Recipe) -> np.ndarray:
    assert image.shape[-1] == 3
    assert recipe.gamma > 0

    luma, blue, red = ycbcr_of(image)
    tone = np.clip((luma - luma_black) / luma_range, 0, 1)
    powered = tone**recipe.gamma
    smooth = powered * powered * (3 - 2 * powered)
    contrasted = np.clip(powered + recipe.contrast * (smooth - powered), 0, 1)
    leveled = np.clip(recipe.black + (recipe.white - recipe.black) * contrasted, 0, 1)
    graded = luma_black + luma_range * leveled
    cosine = math.cos(math.radians(recipe.hue)) * recipe.saturation
    sine = math.sin(math.radians(recipe.hue)) * recipe.saturation
    blue_rotated = 128 + cosine * (blue - 128) - sine * (red - 128) + tint_of(recipe, tone, 0)
    red_rotated = 128 + sine * (blue - 128) + cosine * (red - 128) + tint_of(recipe, tone, 1)
    blue_graded = np.clip(blue_rotated, 16, 240)
    red_graded = np.clip(red_rotated, 16, 240)

    if recipe.vignette is None:
        return rgb_of(graded, blue_difference=blue_graded, red_difference=red_graded)

    edge = edge_of(recipe.vignette, tone)
    shade = 1 - recipe.vignette["darkness"] * edge
    shaded = luma_black + (graded - luma_black) * shade
    tint_blue, tint_red = recipe.vignette["tint"]
    blue_shaded = 128 + (blue_graded - 128) * shade + chroma_range * tint_blue * edge
    red_shaded = 128 + (red_graded - 128) * shade + chroma_range * tint_red * edge

    return rgb_of(
        shaded,
        blue_difference=np.clip(blue_shaded, 16, 240),
        red_difference=np.clip(red_shaded, 16, 240),
    )


def recipe_of(values: np.ndarray, look: dict) -> Recipe:
    if look["vignette"] is None:
        assert len(values) == 12
    else:
        assert len(values) == 17

    vignette = None

    if look["vignette"] is not None:
        darkness, protection, radius, tint_blue, tint_red = values[12:17]

        vignette = {
            "center": look["vignette"]["center"],
            "darkness": darkness,
            "protection": protection,
            "radius": radius,
            "shape": look["vignette"]["shape"],
            "tint": (tint_blue, tint_red),
        }

    shadows = (values[6], values[7])
    midtones = (values[8], values[9])
    highlights = (values[10], values[11])

    return Recipe(
        black=values[0],
        contrast=values[3],
        gamma=values[2],
        highlights=highlights,
        hue=values[5],
        midtones=midtones,
        saturation=values[4],
        shadows=shadows,
        vignette=vignette,
        white=values[1],
    )


def gray(reference: np.ndarray) -> bool:
    assert reference.shape[-1] == 3

    _, blue, red = ycbcr_of(reference)
    spread = max(np.abs(blue - 128).max(), np.abs(red - 128).max())

    return spread < gray_chroma_max


def monochrome_snapped(recipe: Recipe, reference: np.ndarray) -> Recipe:
    assert recipe.saturation >= 0
    assert reference.shape[-1] == 3

    if recipe.saturation > monochrome_saturation_max:
        return recipe

    recipe.hue = 0.0
    recipe.saturation = 0.0

    if gray(reference):
        recipe.highlights = (0.0, 0.0)
        recipe.midtones = (0.0, 0.0)
        recipe.shadows = (0.0, 0.0)

    return recipe


def errors_of(recipe: Recipe, images: list, *, references: list) -> list:
    assert recipe.gamma > 0
    assert len(images) == len(references)

    return [
        np.abs(engine_applied(image, recipe) - reference).mean() * 255.0
        for image, reference in zip(images, references)
    ]


def residuals_of(
    values: np.ndarray,
    look: dict,
    images: list,
    references: list,
) -> np.ndarray:
    assert np.isfinite(values).all()
    assert len(look["layers"]) + len(look["chain"]) > 0
    assert len(images) == len(references)

    recipe = recipe_of(values, look)

    parts = [
        (engine_applied(image, recipe) - reference).ravel() * 255.0
        for image, reference in zip(images, references)
    ]

    return np.concatenate(parts)


def fitted(look: dict, images: list) -> tuple:
    assert len(look["layers"]) + len(look["chain"]) > 0
    assert len(images) > 0

    references = [cssgram_applied(image, look) for image in images]
    shaded = look["vignette"] is not None
    lower = parameter_lower + (vignette_lower if shaded else ())
    upper = parameter_upper + (vignette_upper if shaded else ())
    start = parameter_start + (vignette_start if shaded else ())

    solution = least_squares(
        residuals_of,
        start,
        bounds=(lower, upper),
        x_scale="jac",
        max_nfev=4000,
        args=(look, images, references),
    )

    recipe = monochrome_snapped(recipe_of(solution.x, look), references[0])

    return recipe, errors_of(recipe, images, references=references)


def zig_number(value: float) -> str:
    assert math.isfinite(value)

    text = f"{value:.3f}".rstrip("0").rstrip(".")

    if text in ("-0", ""):
        return "0"

    return text


def zig_pair(pair: tuple) -> str:
    assert len(pair) == 2

    return f".{{ {zig_number(pair[0])}, {zig_number(pair[1])} }}"


def zig_vignette(vignette: dict | None) -> str:
    if vignette is not None:
        assert vignette["shape"] in vignette_shapes

    if vignette is None:
        return ".none"

    fields = [
        f".center = {zig_pair(vignette['center'])}",
        f".darkness = {zig_number(vignette['darkness'])}",
        f".protection = {zig_number(vignette['protection'])}",
        f".radius = {zig_number(vignette['radius'])}",
        f".shape = .{vignette['shape']}",
        f".tint = {zig_pair(vignette['tint'])}",
    ]

    lines = [".{"] + [f"        {field}," for field in fields] + ["    }"]

    return "\n".join(lines)


def zig_recipe(look: dict, recipe: Recipe) -> str:
    assert f"recipe_{look['name']}".isidentifier()
    assert recipe.black <= recipe.white

    lines = [
        f"const recipe_{look['name']}: Recipe = .{{",
        f"    .black = {zig_number(recipe.black)},",
        f"    .contrast = {zig_number(recipe.contrast)},",
        f"    .gamma = {zig_number(recipe.gamma)},",
        f"    .highlights = {zig_pair(recipe.highlights)},",
        f"    .hue = {zig_number(recipe.hue)},",
        f"    .midtones = {zig_pair(recipe.midtones)},",
        f"    .saturation = {zig_number(recipe.saturation)},",
        f"    .shadows = {zig_pair(recipe.shadows)},",
        f"    .vignette = {zig_vignette(recipe.vignette)},",
        f"    .white = {zig_number(recipe.white)},",
        "};",
    ]

    return "\n".join(lines)


def sample() -> np.ndarray:
    image = Image.open(sample_path).convert("RGB")
    small = image.resize(sample_extent, Image.Resampling.BOX)

    return np.asarray(small, dtype=np.float64) / 255.0


def fixture_written(look: dict, board: np.ndarray) -> None:
    assert f"recipe_{look['name']}".isidentifier()
    assert board.shape == (chart_height, chart_width, 3)

    reference = cssgram_applied(board, look)
    levels = np.floor(reference * 255.0 + 0.5).astype(np.uint8)
    image = Image.fromarray(levels, "RGB")
    image.save(fixture_directory / f"{look['name']}.png", optimize=True)


if __name__ == "__main__":
    main()
