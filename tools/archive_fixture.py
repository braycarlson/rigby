# /// script
# requires-python = ">=3.13"
# ///
import gzip
import hashlib
import io
import tarfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
fixture_path = root / "src" / "fixtures" / "archive.tar.gz"

members = (
    ("tmp/export/first.txt", b"The first member is unpacked.\n"),
    ("tmp/export/second.bin", bytes(range(256)) * 3),
)


def main() -> None:
    buffer = io.BytesIO()

    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name, data in members:
            information = member(name, len(data))
            payload = io.BytesIO(data)
            archive.addfile(information, payload)

    compressed = gzip.compress(buffer.getvalue(), compresslevel=9, mtime=0)

    fixture_path.parent.mkdir(exist_ok=True)
    fixture_path.write_bytes(compressed)

    digest = hashlib.sha256(compressed).hexdigest()

    print(fixture_path.name, len(compressed), digest)


def member(name: str, size: int) -> tarfile.TarInfo:
    assert len(name) > 0
    assert size > 0

    information = tarfile.TarInfo(name)
    information.mode = 0o644
    information.mtime = 0
    information.size = size
    information.uname = ""
    information.gname = ""

    return information


main()
