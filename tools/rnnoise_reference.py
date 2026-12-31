import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

frame_size = 480
frames_selected = (2, 10, 30, 55)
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

harness = r"""
#include <stdio.h>
#include "rnnoise.h"

int main(int argc, char **argv) {
    FILE *input = fopen(argv[1], "rb");
    FILE *output = fopen(argv[2], "wb");
    FILE *vad = fopen(argv[3], "wb");
    DenoiseState *state = rnnoise_create(NULL);
    float frame_in[480];
    float frame_out[480];

    while (fread(frame_in, sizeof(float), 480, input) == 480) {
        float probability = rnnoise_process_frame(state, frame_out, frame_in);

        fwrite(frame_out, sizeof(float), 480, output);
        fwrite(&probability, sizeof(float), 1, vad);
    }

    rnnoise_destroy(state);
    fclose(input);
    fclose(output);
    fclose(vad);

    return 0;
}
"""


class Speech:
    def __init__(self) -> None:
        self.noise_state = 0x9E3779B9
        self.pink_rows = [0] * pink_row_count
        self.pink_total = 0
        self.resonance = [0, 0]
        self.sample_index = 0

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


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: rnnoise_reference.py <rnnoise/src> <fixture.bin>")

    source = Path(sys.argv[1]).resolve()
    speech = Speech()
    samples = [speech.next() for _ in range(segments[-1][0])]
    packed = struct.pack(f"<{len(samples)}h", *samples)

    print("crc32", hex(zlib.crc32(packed)))

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)

        (work / "harness.c").write_text(harness)
        (work / "input.f32").write_bytes(struct.pack(f"<{len(samples)}f", *samples))

        names = ("celt_lpc.c", "denoise.c", "kiss_fft.c", "pitch.c", "rnn.c", "rnn_data.c")

        command = [
            "zig",
            "cc",
            "-O2",
            "-ffp-contract=off",
            "-I",
            str(source),
            "-I",
            str(source.parent / "include"),
            "-o",
            str(work / "harness"),
            str(work / "harness.c"),
            *[str(source / name) for name in names],
            "-lm",
        ]

        _ = subprocess.run(command, check=True)

        _ = subprocess.run(
            [
                str(work / "harness"),
                str(work / "input.f32"),
                str(work / "output.f32"),
                str(work / "vad.f32"),
            ],
            check=True,
        )

        output = (work / "output.f32").read_bytes()
        vad = (work / "vad.f32").read_bytes()

    frame_count = len(samples) // frame_size
    values = struct.unpack(f"<{frame_count * frame_size}f", output)

    energies = [
        sum(value * value for value in values[frame * frame_size : (frame + 1) * frame_size])
        for frame in range(frame_count)
    ]

    fixture = bytearray(vad)
    fixture += struct.pack(f"<{frame_count}d", *energies)

    for frame in frames_selected:
        fixture += output[frame * frame_size * 4 : (frame + 1) * frame_size * 4]

    Path(sys.argv[2]).write_bytes(fixture)

    print(sys.argv[2], len(fixture))


main()
