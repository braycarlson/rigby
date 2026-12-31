# /// script
# requires-python = ">=3.13"
# ///
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
fixture_path = root / "src" / "engine" / "fixtures" / "stored.zip"
wide_path = root / "src" / "engine" / "fixtures" / "stored64.zip"
timestamp = (2026, 1, 1, 0, 0, 0)
methods = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)


def main() -> None:
    first = entry("first.txt", zipfile.ZIP_STORED)
    second = entry("nested/second.bin", zipfile.ZIP_STORED)
    deflated = entry("deflated.txt", zipfile.ZIP_DEFLATED)

    with zipfile.ZipFile(fixture_path, "w") as archive:
        archive.writestr(first, b"The first member is stored.\n")
        archive.writestr(second, bytes(range(256)))
        archive.writestr(deflated, b"compressed " * 16)

    print(fixture_path.name, fixture_path.stat().st_size)

    zipfile.ZIP64_LIMIT = 0

    with zipfile.ZipFile(wide_path, "w") as archive:
        archive.writestr(first, b"The first member is stored.\n")
        archive.writestr(second, bytes(range(256)))
        archive.writestr(deflated, b"compressed " * 16)

    print(wide_path.name, wide_path.stat().st_size)


def entry(name: str, method: int) -> zipfile.ZipInfo:
    assert len(name) > 0
    assert method in methods

    information = zipfile.ZipInfo(name, date_time=timestamp)
    information.compress_type = method

    return information


main()
