import re
import struct
import sys
from pathlib import Path

arrays = (
    ("input_dense_weights", 1008),
    ("input_dense_bias", 24),
    ("vad_gru_weights", 1728),
    ("vad_gru_recurrent_weights", 1728),
    ("vad_gru_bias", 72),
    ("noise_gru_weights", 12960),
    ("noise_gru_recurrent_weights", 6912),
    ("noise_gru_bias", 144),
    ("denoise_gru_weights", 32832),
    ("denoise_gru_recurrent_weights", 27648),
    ("denoise_gru_bias", 288),
    ("denoise_output_weights", 2112),
    ("denoise_output_bias", 22),
    ("vad_output_weights", 24),
    ("vad_output_bias", 1),
)

tansig_count = 201


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: rnnoise_weights.py <rnnoise/src> <output.bin>")

    source_directory = Path(sys.argv[1])
    model = (source_directory / "rnn_data.c").read_text()
    table = (source_directory / "tansig_table.h").read_text()
    payload = bytearray()

    for name, count in arrays:
        values = [int(token) for token in values_of(model, name=name)]

        if len(values) != count:
            raise SystemExit(f"{name} holds {len(values)} values, expected {count}")

        payload += struct.pack(f"<{count}b", *values)

    tansig = [float(token.rstrip("f")) for token in values_of(table, name="tansig_table")]

    if len(tansig) != tansig_count:
        raise SystemExit(f"tansig_table holds {len(tansig)} values, expected {tansig_count}")

    payload += struct.pack(f"<{tansig_count}f", *tansig)

    Path(sys.argv[2]).write_bytes(payload)

    print(sys.argv[2], len(payload))


def values_of(source: str, *, name: str) -> list[str]:
    if name not in source:
        raise SystemExit(f"{name} is missing from the source")

    match = re.search(r"\b" + name + r"\[\d+\]\s*=\s*\{(.*?)\};", source, re.DOTALL)

    if match is None:
        raise SystemExit(f"{name} is missing from the source")

    return [token for token in re.split(r"[\s,]+", match.group(1)) if token]


main()
