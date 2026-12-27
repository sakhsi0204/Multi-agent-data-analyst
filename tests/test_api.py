"""The API: every status and error code, sessions, and the event stream."""

import asyncio
import json
import logging
import re
import sqlite3
import time

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import AsyncConnectionPool

from analyst.agents.state import Step
from analyst.api.errors import CODES
from analyst.runs import events
from analyst.runs.events import follow
from analyst.runs.store import RunStore
from analyst.storage.migrate import migrate
from tests.server import scripted_app
from tests.shop import SHOP

pytestmark = pytest.mark.docker

API = "/api/v1"
UNKNOWN_RUN = "r_" + "0" * 32


@pytest.fixture
def folder(tmp_path):
    with sqlite3.connect(tmp_path / "shop.sqlite") as db:
        db.executescript(SHOP)
    db.close()
    return tmp_path


@pytest.fixture
def app(empty_database, folder, monkeypatch):
    migrate(empty_database)
    monkeypatch.setenv("APP_DATABASE_URL", empty_database)
    monkeypatch.setenv("DEMO_DATABASE_URL", "postgresql://unused@127.0.0.1:1/demo")
    monkeypatch.setenv("GEMINI_API_KEY", "unused")
    # tests/test_limits.py is about the limits
    monkeypatch.setenv("QUESTIONS_PER_MINUTE", "1000")
    monkeypatch.setenv("UPLOADS_PER_HOUR", "1000")
    return scripted_app(folder, monkeypatch.setattr)


@pytest.fixture
def api(app):
    with TestClient(app, base_url="http://testserver" + API) as client:
        yield client


def visitor(api: TestClient) -> TestClient:
    """Another browser on the same running app."""
    other = TestClient(api.app, base_url="http://testserver" + API)
    other.portal = api.portal
    return other


def ask(api: TestClient, question: str = "Who lives in Oslo?") -> str:
    response = api.post("/questions", json={"database_id": "shop", "question": question})
    assert response.status_code == 202, response.text
    return response.json()["run_id"]


def ended(api: TestClient, run_id: str):
    """The first response about a run that no longer works."""
    deadline = time.monotonic() + 15
    while (response := api.get(f"/runs/{run_id}")).json().get("status") == "running":
        assert time.monotonic() < deadline
        time.sleep(0.02)
    return response


def assert_problem(response, code: str, **extra) -> None:
    assert (response.status_code, response.json()["code"]) == (CODES[code][0], code)
    assert response.headers["content-type"] == "application/problem+json"
    body = response.json()
    assert body["status"] == response.status_code
    assert body["title"] and body["detail"]
    for name, value in extra.items():
        assert body[name] == value


def read_events(text: str) -> list[tuple[int | None, str, dict]]:
    found = []
    for part in text.split("\n\n"):
        fields = dict(line.split(": ", 1) for line in part.splitlines() if line[0] != ":")
        if fields:
            number = int(fields["id"]) if "id" in fields else None
            found.append((number, fields["event"], json.loads(fields["data"])))
    return found


# Databases


def test_databases_are_listed_without_a_session(api) -> None:
    response = api.get("/databases")
    assert response.json() == {"databases": [{"id": "shop", "name": "Shop", "kind": "sample"}]}
    assert "set-cookie" not in response.headers


def test_a_schema_shows_tables_columns_and_links(api) -> None:
    tables = {table["name"]: table for table in api.get("/databases/shop/schema").json()["tables"]}
    assert set(tables) == {"customer", "order"}
    assert tables["customer"]["columns"][2]["name"] == "City"
    assert tables["customer"]["columns"][2]["examples"][0] == "Oslo"
    assert tables["customer"]["primary_key"] == ["id"]
    assert tables["order"]["foreign_keys"] == [
        {"columns": ["customer_id"], "other_table": "customer", "other_columns": ["id"]}
    ]


def test_an_unknown_database_has_no_schema(api) -> None:
    assert_problem(api.get("/databases/other/schema"), "NOT_FOUND")


# Questions and runs


def test_a_question_is_accepted_and_answered(api) -> None:
    response = api.post("/questions", json={"database_id": "shop", "question": " Who is in Oslo? "})
    assert response.status_code == 202
    assert response.json()["status"] == "running"
    run_id = response.json()["run_id"]
    response = ended(api, run_id)
    assert response.status_code == 200
    body = response.json()
    assert body.pop("sql").endswith("LIMIT 1000")
    assert body.pop("seconds") >= 0
    assert body == {
        "run_id": run_id, "status": "done", "database_id": "shop", "question": "Who is in Oslo?",
        "clarification": None, "answer": "Done.", "columns": ["name"], "rows": [["Ada"], ["Cy"]],
        "truncated": False, "chart": {"type": "table"}, "attempts": 1, "history": [],
        "may_be_wrong": False, "model_calls": 4, "tokens": 40,
    }  # fmt: skip


@pytest.mark.parametrize(
    ("question", "code", "attempts"),
    [
        ("One breaking a rule", "UNSAFE_SQL", 4),
        ("One with a wrong column", "NO_ANSWER", 4),
        ("One without a model", "MODEL_UNAVAILABLE", 0),
        ("One with a bug", "INTERNAL_ERROR", 0),
    ],
)
def test_a_failed_run_answers_with_its_error_and_its_attempts(
    api, question, code, attempts, caplog
) -> None:
    run_id = ask(api, question)
    response = ended(api, run_id)
    assert_problem(response, code)
    run = response.json()["run"]
    assert (run["run_id"], run["status"], run["attempts"]) == (run_id, "failed", attempts)
    assert len(run["history"]) == attempts
    if attempts:
        assert run["sql"] == run["history"][-1]["sql"]
        assert all(attempt["reason"] for attempt in run["history"])
    _, name, data = read_events(api.get(f"/runs/{run_id}/stream").text)[-1]
    assert (name, data) == ("failed", {"code": code, "detail": CODES[code][1]})
    assert "secret-detail" not in caplog.text + response.text


def test_an_unclear_question_waits_and_goes_on(api) -> None:
    run_id = ask(api, "Who lives in a city?")
    body = ended(api, run_id).json()
    assert (body["status"], body["answer"]) == ("waiting", None)
    assert body["clarification"] == {
        "question": "Which city?", "options": ["Oslo", "Rome"], "answer": None,
    }  # fmt: skip
    response = api.post(f"/runs/{run_id}/clarify", json={"answer": "Rome"})
    assert (response.status_code, response.json()["status"]) == (202, "running")
    body = ended(api, run_id).json()
    assert (body["rows"], body["clarification"]["answer"]) == ([["Bo"]], "Rome")
    assert_problem(api.post(f"/runs/{run_id}/clarify", json={"answer": "Oslo"}), "NOT_WAITING")


# Requests that are refused


@pytest.mark.parametrize(
    ("body", "field"),
    [
        ({"database_id": "shop", "question": ""}, "question"),
        ({"database_id": "shop", "question": "  \n "}, "question"),
        ({"database_id": "shop", "question": "x" * 501}, "question"),
        ({"database_id": "shop", "question": "a\0b"}, "question"),
        ({"database_id": "shop", "question": "\ud800"}, "question"),
        ({"database_id": "shop", "question": 5}, "question"),
        ({"database_id": "shop"}, "question"),
        ({"database_id": "other", "question": "Who?"}, "database_id"),
        ({"database_id": "shop", "question": "Who?", "extra": 1}, "extra"),
        ([], ""),
    ],
)
def test_a_bad_question_is_refused_and_starts_nothing(api, empty_database, body, field) -> None:
    # json.dumps, because a client library may refuse a broken character itself
    response = api.post(
        "/questions", content=json.dumps(body), headers={"Content-Type": "application/json"}
    )
    assert_problem(response, "VALIDATION_FAILED")
    assert [error["field"] for error in response.json()["errors"]] == [field]
    with psycopg.connect(empty_database) as db:
        assert db.execute("SELECT count(*) FROM runs").fetchone() == (0,)


def test_a_question_of_500_characters_is_fine(api) -> None:
    ask(api, "é" * 500)


def test_broken_json_and_other_formats_are_refused(api) -> None:
    good = '{"database_id": "shop", "question": "Who?"}'
    for content, kind in (("{", "application/json"), (good, "text/plain"), (good, None)):
        headers = {"Content-Type": kind} if kind else {}
        response = api.post("/questions", content=content, headers=headers)
        assert_problem(response, "VALIDATION_FAILED")


def test_a_body_over_64_kb_is_refused(api) -> None:
    def in_parts():
        for _ in range(70):
            yield b" " * 1024

    for content in (b" " * 65_537, in_parts()):  # with and without a known length
        response = api.post(
            "/questions", content=content, headers={"Content-Type": "application/json"}
        )
        assert_problem(response, "TOO_LARGE")


@pytest.mark.parametrize("answer", ["", "x" * 201, "a\0b", None])
def test_a_bad_clarifying_answer_is_refused(api, answer) -> None:
    run_id = ask(api, "Who lives in a city?")
    ended(api, run_id)
    response = api.post(f"/runs/{run_id}/clarify", json={"answer": answer})
    assert_problem(response, "VALIDATION_FAILED")
    assert api.get(f"/runs/{run_id}").json()["status"] == "waiting"


def test_unknown_addresses_and_methods_use_the_same_format(api) -> None:
    assert_problem(api.get("/nothing"), "NOT_FOUND")
    response = api.delete("/databases")
    assert_problem(response, "METHOD_NOT_ALLOWED")
    assert response.headers["allow"] == "GET"


# Sessions (invariant 7)


def test_another_session_finds_nothing(api, empty_database) -> None:
    run_id = ask(api, "Who lives in a city?")
    ended(api, run_id)
    stranger = visitor(api)
    for _ in range(2):  # first without a cookie, then with their own
        for number in (run_id, UNKNOWN_RUN, "r_1", "%00", run_id.upper()):
            assert_problem(stranger.get(f"/runs/{number}"), "NOT_FOUND")
            assert_problem(stranger.get(f"/runs/{number}/stream"), "NOT_FOUND")
            answer = stranger.post(f"/runs/{number}/clarify", json={"answer": "Rome"})
            assert_problem(answer, "NOT_FOUND")
        ask(stranger)
    # The same words for a run of someone else and for none at all
    assert stranger.get(f"/runs/{run_id}").json() == stranger.get(f"/runs/{UNKNOWN_RUN}").json()
    assert api.get(f"/runs/{run_id}").json()["status"] == "waiting"


def test_the_session_cookie(api) -> None:
    body = {"database_id": "shop", "question": "Who?"}
    first = api.post("/questions", json=body).headers["set-cookie"]
    value, _, rest = first.partition("; ")
    assert re.fullmatch(r"session=[0-9a-f]{64}", value)
    assert set(rest.split("; ")) == {"HttpOnly", "Max-Age=86400", "Path=/", "SameSite=lax"}
    # The next question keeps the session and makes it last longer
    assert api.post("/questions", json=body).headers["set-cookie"] == first
    assert visitor(api).post("/questions", json=body).headers["set-cookie"] != first


@pytest.mark.parametrize("value", ["", "session", "a" * 63, "A" * 64, "0" * 65])
def test_a_made_up_cookie_is_replaced(api, value) -> None:
    body = {"database_id": "shop", "question": "Who?"}
    response = visitor(api).post("/questions", json=body, headers={"Cookie": f"session={value}"})
    assert f"session={value};" not in response.headers["set-cookie"]


def test_the_cookie_needs_https_on_the_live_demo(app, monkeypatch) -> None:
    monkeypatch.setenv("COOKIE_SECURE", "true")
    app.state.settings = type(app.state.settings)(_env_file=None)
    with TestClient(app) as client:
        response = client.post(f"{API}/questions", json={"database_id": "shop", "question": "Q"})
        assert "; Secure" in response.headers["set-cookie"]


# When something is missing


def test_without_a_key_databases_can_be_read_but_not_asked(app) -> None:
    app.state.settings.gemini_api_key = type(app.state.settings.gemini_api_key)("")
    with TestClient(app, base_url="http://testserver" + API) as api:
        assert len(api.get("/databases").json()["databases"]) == 1
        response = api.post("/questions", json={"database_id": "shop", "question": "Who?"})
        assert_problem(response, "MODEL_UNAVAILABLE")


def test_without_the_app_database(app, monkeypatch, caplog) -> None:
    monkeypatch.setattr("analyst.storage.database.POOL_TIMEOUT_SECONDS", 0.2)
    secret = "postgresql://u:top-secret@127.0.0.1:1/app"
    app.state.settings.app_database_url = type(app.state.settings.app_database_url)(secret)
    with TestClient(app, base_url="http://testserver" + API) as api:
        response = api.post("/questions", json={"database_id": "shop", "question": "Who?"})
        assert_problem(response, "DATABASE_UNAVAILABLE")
        assert "top-secret" not in response.text + caplog.text


def test_a_bug_gives_no_details_away(api, monkeypatch, caplog) -> None:
    async def fail(*args):
        raise KeyError("top-secret")

    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(api.app.state.runner, "start", fail)
    response = api.post("/questions", json={"database_id": "shop", "question": "Who?"})
    assert_problem(response, "INTERNAL_ERROR")
    assert "POST /api/v1/questions failed: KeyError" in caplog.text
    assert "top-secret" not in response.text + caplog.text


def test_the_docs_describe_every_endpoint(api) -> None:
    paths = api.get("http://testserver/openapi.json").json()["paths"]
    assert {path.removeprefix(API) for path in paths} == {
        "/health", "/databases", "/databases/upload", "/databases/{database_id}/schema",
        "/questions",
        "/runs/{run_id}", "/runs/{run_id}/stream", "/runs/{run_id}/clarify",
        "/runs/{run_id}/feedback",
    }  # fmt: skip
    assert "HTTPValidationError" not in json.dumps(paths)


# The event stream


def test_the_stream_tells_the_whole_story(api) -> None:
    run_id = ask(api, "Who lives in a city?")
    ended(api, run_id)
    api.post(f"/runs/{run_id}/clarify", json={"answer": "Rome"})
    response = api.get(f"/runs/{run_id}/stream")
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-store"
    numbered = [event for event in read_events(response.text) if event[0]]
    assert [event[0] for event in numbered] == list(range(1, 9))
    assert [data.get("agent", name) for _, name, data in numbered] == [
        "schema_linker", "clarifier", "clarification", "sql_writer", "executor", "verifier",
        "answer_writer", "done",
    ]  # fmt: skip
    assert numbered[2][2] == {"question": "Which city?", "options": ["Oslo", "Rome"]}
    writer = numbered[3][2]
    assert (writer["summary"], writer["error"]) == ("By city.", None)
    assert "'Rome'" in writer["sql"]


def test_a_reconnecting_stream_misses_nothing_and_repeats_nothing(api) -> None:
    run_id = ask(api, "One with a wrong column")
    ended(api, run_id)
    everything = read_events(api.get(f"/runs/{run_id}/stream").text)
    assert len(everything) == 11
    for last in range(11):
        response = api.get(f"/runs/{run_id}/stream", headers={"Last-Event-ID": str(last)})
        assert read_events(response.text) == everything[last:]
    # Nothing is left, so the browser is told to stop
    response = api.get(f"/runs/{run_id}/stream", headers={"Last-Event-ID": "11"})
    assert (response.status_code, response.text) == (204, "")
    for nonsense in ("12", "-1", "x", "9" * 50, "1.5"):
        response = api.get(f"/runs/{run_id}/stream", headers={"Last-Event-ID": nonsense})
        assert read_events(response.text) == everything


@pytest.fixture
async def store(empty_database):
    migrate(empty_database)
    async with AsyncConnectionPool(empty_database, min_size=1, max_size=5) as pool:
        yield RunStore(pool)


def never_queued(run_id: str) -> bool:
    return False


async def next_events(stream, count: int) -> list[str]:
    async with asyncio.timeout(5):
        found = [await anext(stream) for _ in range(count)]
    return [
        event and (event.data.get("agent") or event.data.get("status") or event.name)
        for event in found
    ]


@pytest.mark.anyio
async def test_events_arrive_as_they_happen(store) -> None:
    run_id = await store.create("s", "shop", "Q", "fake")
    stream = follow(store, run_id, 0, never_queued)
    assert await next_events(stream, 1) == ["running"]
    await store.save_step(run_id, 1, Step("schema_linker"))
    assert await next_events(stream, 1) == ["schema_linker"]
    await store.save_step(run_id, 2, Step("clarifier"))
    await store.wait(run_id, {"question": "Which?", "options": ["a", "b"]})
    assert await next_events(stream, 3) == ["clarifier", "clarification", "waiting"]
    await store.answer(run_id, "a")
    assert await next_events(stream, 1) == ["running"]
    await store.finish(run_id, "NO_ANSWER")
    assert await next_events(stream, 1) == ["failed"]
    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    assert store.changes._watchers == {}


@pytest.mark.anyio
async def test_a_change_while_the_stream_is_reading_is_not_missed(store, monkeypatch) -> None:
    run_id = await store.create("s", "shop", "Q", "fake")
    read = store.progress
    finished = False

    async def read_slowly(run_id):
        nonlocal finished
        progress = await read(run_id)
        if not finished:  # it happens right after the database was read
            finished = True
            await store.finish(run_id, "NO_ANSWER")
        return progress

    monkeypatch.setattr(store, "progress", read_slowly)
    # next_events waits 5 seconds, a silent stream would look again only after 15
    assert await next_events(follow(store, run_id, 0, never_queued), 2) == ["running", "failed"]


@pytest.mark.anyio
async def test_a_silent_stream_gives_signs_of_life_and_notices_a_missed_signal(
    store, monkeypatch
) -> None:
    monkeypatch.setattr(events, "SILENCE_SECONDS", 0.05)
    run_id = await store.create("s", "shop", "Q", "fake")
    stream = follow(store, run_id, 0, never_queued)
    assert await next_events(stream, 3) == ["running", None, None]
    monkeypatch.setattr(store.changes, "notify", lambda run_id: None)
    await store.finish(run_id, "NO_ANSWER")
    async with asyncio.timeout(5):
        rest = [event async for event in stream]
    assert rest[-1].name == "failed"


@pytest.mark.anyio
async def test_many_streams_reconnecting_at_random_all_see_the_same(store) -> None:
    run_id = await store.create("s", "shop", "Q", "fake")

    async def reader(patience: int) -> list[int]:
        """Hangs up after a few events and comes back with the number of the last one."""
        seen = []
        while True:
            taken = 0
            async for event in follow(store, run_id, seen[-1] if seen else 0, never_queued):
                if event and event.number:
                    seen.append(event.number)
                    taken += 1
                    if event.name == "done":
                        return seen
                    if taken == patience:
                        break

    async def work() -> None:
        for number in range(1, 31):
            await store.save_step(run_id, number, Step("verifier"))
        await store.finish(run_id)

    async with asyncio.timeout(20):
        *seen, _ = await asyncio.gather(*(reader(n) for n in range(1, 9)), work())
    assert seen == [list(range(1, 32))] * 8


def test_a_run_that_waits_for_a_place_is_shown_as_queued(api, folder) -> None:
    (folder / "clarifier").touch()  # three runs hang and take all places
    running = [ask(api) for _ in range(3)]
    queued = ask(api)
    runner = api.app.state.runner
    deadline = time.monotonic() + 10
    while not runner.is_queued(queued):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert not any(runner.is_queued(run_id) for run_id in running)

    async def first_event():
        return await anext(follow(runner.store, queued, 0, runner.is_queued))

    assert api.portal.call(first_event).data == {"status": "queued"}
    (folder / "clarifier").unlink()
    assert ended(api, queued).json()["status"] == "done"
    assert not runner._queued
