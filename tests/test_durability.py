"""A real server process, killed without warning (invariant 4)."""

import contextlib
import os
import signal
import socket
import sqlite3
import subprocess
import sys
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx2
import psycopg
import pytest

from analyst.storage.migrate import migrate
from tests.shop import SHOP

pytestmark = pytest.mark.docker

ROOT = Path(__file__).parent.parent


class Server:
    def __init__(self, folder: Path, database_url: str) -> None:
        self.folder, self.database_url = folder, database_url
        self.process: subprocess.Popen | None = None
        self.http = httpx2.Client(timeout=20)  # keeps the session cookie, like a browser

    def start(self) -> None:
        with socket.socket() as free:
            free.bind(("127.0.0.1", 0))
            port = free.getsockname()[1]
        self.http.base_url = f"http://127.0.0.1:{port}/api/v1"
        environment = {
            **os.environ,
            "APP_DATABASE_URL": self.database_url,
            "DEMO_DATABASE_URL": "postgresql://unused@127.0.0.1:1/demo",
            "GEMINI_API_KEY": "unused",
        }
        self.process = subprocess.Popen(  # noqa: S603
            [sys.executable, "-m", "tests.server", str(port), str(self.folder)],
            cwd=ROOT,
            env=environment,
            stderr=subprocess.DEVNULL,
        )
        wait_until(self._is_up)

    def _is_up(self) -> bool:
        assert self.process.poll() is None, "the server ended"
        try:
            return self.http.get("/health").status_code == 200
        except httpx2.TransportError:
            return False

    def stop(self, how: signal.Signals = signal.SIGKILL) -> None:
        if self.process and self.process.poll() is None:
            self.process.send_signal(how)
            self.process.wait(20)

    def ask(self, question: str) -> str:
        response = self.http.post("/questions", json={"database_id": "shop", "question": question})
        assert response.status_code == 202
        return response.json()["run_id"]

    def clarify(self, run_id: str, answer: str) -> int:
        return self.http.post(f"/runs/{run_id}/clarify", json={"answer": answer}).status_code

    def events(self, run_id: str, last: str | None = None) -> Iterator[tuple[str | None, str]]:
        """The number and the name of each event, as they arrive."""
        headers = {} if last is None else {"Last-Event-ID": last}
        with self.http.stream("GET", f"/runs/{run_id}/stream", headers=headers) as response:
            event = {}
            for line in response.iter_lines():
                if line:
                    key, _, value = line.partition(": ")
                    event[key] = value
                elif event:
                    yield event.get("id"), event.get("event")
                    event = {}

    def status(self, run_id: str) -> str:
        return self.read("SELECT status FROM runs WHERE id = %s", run_id)[0][0]

    def read(self, query: str, run_id: str) -> list[tuple]:
        with psycopg.connect(self.database_url) as db:
            return db.execute(query, [run_id]).fetchall()

    def calls(self) -> list[str]:
        path = self.folder / "calls.txt"
        return path.read_text().split() if path.exists() else []

    def assert_finished(self, run_id: str, names: list[str], agents: list[str]) -> None:
        wait_until(lambda: self.status(run_id) != "running")
        [(status, result, attempts)] = self.read(
            "SELECT status, result, attempts FROM runs WHERE id = %s", run_id
        )
        assert (status, attempts) == ("done", 1)
        assert result["rows"] == [[name] for name in names]
        steps = self.read("SELECT step, agent FROM run_steps WHERE run_id = %s ORDER BY 1", run_id)
        assert steps == list(enumerate(agents, 1))


def wait_until(condition, seconds: float = 20) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "it took too long"
        time.sleep(0.05)


ALL_STEPS = [
    "schema_linker", "clarifier", "sql_writer", "executor", "verifier", "answer_writer",
]  # fmt: skip


@pytest.fixture
def server(empty_database, tmp_path):
    migrate(empty_database)
    with sqlite3.connect(tmp_path / "shop.sqlite") as db:
        db.executescript(SHOP)
    db.close()
    server = Server(tmp_path, empty_database)
    server.start()
    yield server
    server.stop()


def test_a_run_that_waits_survives_a_killed_server(server) -> None:
    run_id = server.ask("Who lives in a city?")
    wait_until(lambda: server.status(run_id) == "waiting")
    server.stop()
    server.start()
    assert server.status(run_id) == "waiting"

    # Two answers at the same moment: only one counts
    with ThreadPoolExecutor(2) as threads:
        answers = {city: threads.submit(server.clarify, run_id, city) for city in ("Oslo", "Rome")}
        accepted = [city for city, reply in answers.items() if reply.result() == 202]
    assert sorted(reply.result() for reply in answers.values()) == [202, 409]

    names = {"Oslo": ["Ada", "Cy"], "Rome": ["Bo"]}[accepted[0]]
    server.assert_finished(run_id, names, ALL_STEPS)
    assert server.calls().count("clarifier") == 1  # asked before the restart, not again
    assert server.calls().count("sql_writer") == 1
    assert server.clarify(run_id, "Rome") == 409


@pytest.mark.parametrize("how", [signal.SIGKILL, signal.SIGTERM])
def test_a_run_that_works_survives_a_stopped_server(server, how) -> None:
    (server.folder / "sql_writer").touch()  # the writer's call hangs
    run_id = server.ask("Who lives in Oslo?")
    wait_until(lambda: "sql_writer" in server.calls())
    server.stop(how)
    assert server.status(run_id) == "running"

    (server.folder / "sql_writer").unlink()
    server.start()  # nobody has to ask again
    server.assert_finished(run_id, ["Ada", "Cy"], ALL_STEPS)
    calls = server.calls()
    assert calls.count("clarifier") == 1  # finished steps aren't repeated
    assert calls.count("sql_writer") == 2  # the interrupted one is


def test_a_server_killed_again_and_again_still_finishes_the_run(server) -> None:
    run_id = None
    for agent in ("clarifier", "sql_writer", "verifier", "answer_writer"):
        (server.folder / agent).touch()
        if run_id is None:
            run_id = server.ask("Who lives in Oslo?")
        else:
            server.start()
        wait_until(lambda agent=agent: agent in server.calls())
        server.stop()
        (server.folder / agent).unlink()
    server.start()
    server.assert_finished(run_id, ["Ada", "Cy"], ALL_STEPS)
    assert sorted(server.calls()) == sorted(["clarifier", *ALL_STEPS[2:3], *ALL_STEPS[4:]] * 2)


def test_a_stream_cut_off_by_a_killed_server_continues_without_a_gap(server) -> None:
    (server.folder / "sql_writer").touch()
    run_id = server.ask("Who lives in Oslo?")
    received = []
    with pytest.raises(httpx2.TransportError):
        for number, name in server.events(run_id):
            if number:
                received.append((number, name))
            if len(received) == 2:  # the writer's call hangs now
                server.stop()
    assert received == [("1", "step"), ("2", "step")]

    (server.folder / "sql_writer").unlink()
    server.start()
    rest = [event for event in server.events(run_id, last="2") if event[0]]
    assert rest == [*((str(n), "step") for n in range(3, 7)), ("7", "done")]
    assert [event for event in server.events(run_id) if event[0]] == received + rest


def test_an_open_stream_does_not_keep_the_server_from_stopping(server) -> None:
    run_id = server.ask("Who lives in a city?")
    started = None
    with contextlib.suppress(httpx2.TransportError):
        for _, name in server.events(run_id):
            if name == "clarification":
                started = time.monotonic()
                server.process.terminate()
    server.process.wait(20)
    assert time.monotonic() - started < 6
    assert server.status(run_id) == "waiting"
