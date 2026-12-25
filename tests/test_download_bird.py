"""The download script, against a small zip file on a local server."""

import argparse
import re
import threading
import zipfile
import zlib
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from socketserver import ThreadingTCPServer

import httpx2
import pytest

from scripts import download_bird
from scripts.download_bird import (
    Package,
    database_names,
    download_database,
    download_questions,
    download_table_list,
)

CONTENT = bytes(range(256)) * 40


@pytest.fixture
def server(tmp_path):
    """Serves tmp_path/package.zip in parts, like BIRD's server. Can fail on purpose."""

    class Handler(BaseHTTPRequestHandler):
        failures = 0
        requests = 0

        def do_GET(self) -> None:
            Handler.requests += 1
            if Handler.failures:
                Handler.failures -= 1
                return self.answer(503, b"")
            if self.headers.get("If-Match", '"v1"') != '"v1"':
                return self.answer(412, b"")
            data = (tmp_path / self.path.strip("/")).read_bytes()
            if part := re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", "")):
                return self.answer(206, data[int(part[1]) : int(part[2]) + 1])
            return self.answer(200, data)

        def answer(self, status: int, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:
            pass

    with ThreadingTCPServer(("127.0.0.1", 0), Handler) as http:
        threading.Thread(target=http.serve_forever, daemon=True).start()
        Handler.url = f"http://127.0.0.1:{http.server_address[1]}"
        yield Handler
        http.shutdown()


@pytest.fixture(autouse=True)
def no_waiting(monkeypatch):
    monkeypatch.setattr(download_bird.time, "sleep", lambda seconds: None)


@pytest.fixture
def package(tmp_path, server) -> Package:
    path = tmp_path / "package.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("dbs/one/one.sqlite", CONTENT)
        archive.writestr("dbs/one/database_description/t.csv", "a,b")
        archive.writestr("dbs/one/../../escape.csv", "bad")
        archive.writestr("dbs/two/two.sqlite", CONTENT)
        archive.writestr("other/huge.sql", CONTENT)
        archive.writestr("tables.json", "[]")
    return Package(f"{server.url}/package.zip", path.stat().st_size, '"v1"', "dbs/", "tables.json")


def files(folder) -> set[str]:
    return {str(p.relative_to(folder)) for p in folder.rglob("*") if p.is_file()}


def test_downloads_only_the_chosen_database_and_skips_it_next_time(tmp_path, package) -> None:
    target = tmp_path / "out"
    assert download_database("one", target, package) == 2
    assert files(target) == {
        "databases/one/one.sqlite",
        "databases/one/database_description/t.csv",
    }
    assert (target / "databases/one/one.sqlite").read_bytes() == CONTENT
    assert not (tmp_path / "escape.csv").exists()
    assert download_database("one", target, package) == 0


def test_an_incomplete_file_is_downloaded_again(tmp_path, package) -> None:
    target = tmp_path / "out"
    download_database("one", target, package)
    (target / "databases/one/one.sqlite").write_bytes(CONTENT[:100])
    assert download_database("one", target, package) == 1
    assert (target / "databases/one/one.sqlite").read_bytes() == CONTENT


def test_a_damaged_download_is_never_kept(tmp_path, package) -> None:
    path = tmp_path / "package.zip"
    data = bytearray(path.read_bytes())
    data[60] ^= 0xFF  # inside the compressed content of one.sqlite
    path.write_bytes(data)
    with pytest.raises((zipfile.BadZipFile, zlib.error)):
        download_database("one", tmp_path / "out", package)
    assert not (tmp_path / "out/databases/one/one.sqlite").exists()


def test_a_short_outage_is_retried_and_a_long_one_is_reported(tmp_path, package, server) -> None:
    server.failures = 3
    assert download_database("two", tmp_path / "out", package) == 1
    server.failures, server.requests = 100, 0
    with pytest.raises(httpx2.HTTPStatusError, match="503"):
        download_database("one", tmp_path / "out", package)
    assert server.requests == 4


def test_a_changed_package_is_refused(tmp_path, package) -> None:
    changed = replace(package, etag='"v0"')
    with pytest.raises(SystemExit, match="no longer the version"):
        download_database("one", tmp_path / "out", changed)


def test_questions_with_the_wrong_checksum_are_refused(tmp_path, server, monkeypatch) -> None:
    (tmp_path / "questions").write_text("{}")
    monkeypatch.setattr(download_bird, "QUESTIONS_URL", f"{server.url}/questions")
    with pytest.raises(SystemExit, match="not the expected version"):
        download_questions(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_unknown_database_names_are_refused() -> None:
    assert database_names("superhero,toxicology") == ["superhero", "toxicology"]
    with pytest.raises(argparse.ArgumentTypeError, match="unknown: nope"):
        database_names("superhero,nope")


def test_table_list_is_downloaded_once(tmp_path, package, server) -> None:
    download_table_list(tmp_path / "out", package)
    assert (tmp_path / "out/dev_tables.json").read_text() == "[]"
    server.requests = 0
    download_table_list(tmp_path / "out", package)
    assert server.requests == 0
