"""Download the BIRD Mini-Dev questions and databases into data/bird.

uv run python scripts/download_bird.py                         # everything, about 1.5 GB
uv run python scripts/download_bird.py --databases superhero   # only some databases

BIRD's package is one 0.8 GB zip file that also holds MySQL and PostgreSQL copies. The script
reads only the parts it needs. Files that are already there are skipped.
"""

import argparse
import hashlib
import io
import os
import shutil
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import httpx2

DATA = Path(__file__).parent.parent / "data" / "bird"

# Pinned, so that every evaluation uses the same questions
DATASET_COMMIT = "5b256b5a9c17478f06ed6912612e9a14d17065c8"
DATASET_URL = f"https://huggingface.co/datasets/birdsql/bird_mini_dev/resolve/{DATASET_COMMIT}"
QUESTIONS_URL = f"{DATASET_URL}/data/mini_dev_sqlite.jsonl"
QUESTIONS_SHA256 = "926af2a0d1b47e5d0d15a7aa8a34d4721007f4550a881555b6a89496b54a2606"
# The same questions, each with the finished prompt that BIRD uses to compare models
PROMPTS_URL = f"{DATASET_URL}/baseline_inference/mini_dev_sqlite.jsonl"
PROMPTS_SHA256 = "b060ee9cb69be62a052f5e40367afeb2cf08f345f15ca318fd9a0f9bf52d53ef"

DATABASES = (
    "california_schools",
    "card_games",
    "codebase_community",
    "debit_card_specializing",
    "european_football_2",
    "financial",
    "formula_1",
    "student_club",
    "superhero",
    "thrombosis_prediction",
    "toxicology",
)


@dataclass(frozen=True)
class Package:
    """A zip file on a server. The ETag pins its content: the server refuses if it changed."""

    url: str
    size: int
    etag: str
    folder: str
    tables_file: str


PACKAGE = Package(
    url="https://bird-bench.oss-cn-beijing.aliyuncs.com/minidev.zip",
    size=800_943_648,
    etag='"7BEB6DAB11E65F0FDE563E644A1EA319"',
    folder="minidev/MINIDEV/dev_databases/",
    tables_file="minidev/MINIDEV/dev_tables.json",
)


def fetch(url: str, headers: dict[str, str] | None = None) -> bytes:
    """Download, and try again up to 3 times if the connection or the server fails."""
    for wait in (1, 2, 4, None):
        try:
            response = httpx2.get(url, headers=headers, follow_redirects=True, timeout=60)
            if response.status_code == 412:
                raise SystemExit(f"{url} is no longer the version this project uses")
            if response.status_code < 500 or wait is None:
                return response.raise_for_status().content
        except httpx2.TransportError:
            if wait is None:
                raise
        time.sleep(wait)
    raise AssertionError("unreachable")


class RemoteFile(io.RawIOBase):
    """Lets zipfile read a file on a server, one part at a time."""

    def __init__(self, package: Package) -> None:
        self.package = package
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        start = {os.SEEK_SET: 0, os.SEEK_CUR: self.position, os.SEEK_END: self.package.size}
        self.position = start[whence] + offset
        return self.position

    def readinto(self, buffer) -> int:
        end = min(self.position + len(buffer), self.package.size)
        if self.position >= end:
            return 0
        headers = {"Range": f"bytes={self.position}-{end - 1}", "If-Match": self.package.etag}
        data = fetch(self.package.url, headers)
        if len(data) != end - self.position:
            raise OSError(f"expected {end - self.position} bytes, got {len(data)}")
        buffer[: len(data)] = data
        self.position = end
        return len(data)


def open_package(package: Package) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(RemoteFile(package), buffer_size=4 * 1024 * 1024))


def download_database(name: str, target: Path, package: Package = PACKAGE) -> int:
    """Download one database and its column descriptions. Returns the number of new files."""
    new_files = 0
    with open_package(package) as archive:
        prefix = f"{package.folder}{name}/"
        members = [
            member
            for member in archive.infolist()
            if member.filename.startswith(prefix)
            and member.filename.endswith((".sqlite", ".csv"))
            and ".." not in PurePosixPath(member.filename).parts
        ]
        if not any(member.filename == f"{prefix}{name}.sqlite" for member in members):
            raise SystemExit(f"The package has no database named {name}")
        for member in members:
            path = target / "databases" / member.filename.removeprefix(package.folder)
            if path.exists() and path.stat().st_size == member.file_size:
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            # Written under another name first, so an interrupted download is never used.
            # zipfile checks the content against the checksum in the package.
            part = path.with_name(path.name + ".part")
            with archive.open(member) as source, part.open("wb") as file:
                shutil.copyfileobj(source, file, 1024 * 1024)
            part.replace(path)
            new_files += 1
    return new_files


def download_table_list(target: Path, package: Package = PACKAGE) -> None:
    """Download the names of all tables in all 11 databases, a small file."""
    path = target / "dev_tables.json"
    if path.exists():
        return
    with open_package(package) as archive:
        data = archive.read(package.tables_file)
    target.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def download_questions(target: Path) -> None:
    _download_pinned(QUESTIONS_URL, QUESTIONS_SHA256, target / "mini_dev_sqlite.jsonl")
    _download_pinned(PROMPTS_URL, PROMPTS_SHA256, target / "bird_prompts.jsonl")


def _download_pinned(url: str, sha256: str, path: Path) -> None:
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
        return
    data = fetch(url)
    if hashlib.sha256(data).hexdigest() != sha256:
        raise SystemExit("The downloaded questions are not the expected version")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def database_names(value: str) -> list[str]:
    names = value.split(",")
    if unknown := sorted(set(names) - set(DATABASES)):
        raise argparse.ArgumentTypeError(
            f"unknown: {', '.join(unknown)}. Choose from: {', '.join(DATABASES)}"
        )
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Download BIRD Mini-Dev")
    parser.add_argument(
        "--databases",
        type=database_names,
        default=list(DATABASES),
        help="names separated by commas; all 11 when left out",
    )
    names = parser.parse_args().databases

    download_questions(DATA)
    download_table_list(DATA)
    print("questions and table names: ready")
    with ThreadPoolExecutor(max_workers=3) as executor:
        counts = executor.map(lambda name: download_database(name, DATA), names)
        for name, new_files in zip(names, counts, strict=True):
            print(f"{name}: {f'{new_files} new files' if new_files else 'already there'}")


if __name__ == "__main__":
    main()
