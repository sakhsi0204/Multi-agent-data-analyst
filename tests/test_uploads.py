"""Uploaded CSVs: import, limits, owners, expiry and cleanup (invariants 7 and 8)."""

import datetime
import logging
import os
import sqlite3
import time
import tracemalloc
from contextlib import closing

import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg_pool import AsyncConnectionPool

from analyst.databases.base import DatabaseGone
from analyst.databases.sqlite import SqliteDatabase
from analyst.main import create_app
from analyst.runs import cleanup
from analyst.runs.cleanup import clean_up, clean_up_regularly
from analyst.storage.migrate import migrate
from analyst.uploads import store as upload_store
from analyst.uploads.csv_import import BadCsv, import_csv
from analyst.uploads.store import MAX_FILE_BYTES, UploadedDatabase, UploadStore
from tests.test_api import api, app, ask, assert_problem, ended, folder, visitor  # noqa: F401

CSV = b"name,City,age\nAda,Oslo,36\nBo,Rome,\nCy,Oslo,41\n"


@pytest.fixture
def load(tmp_path):
    """Import text or bytes and return the table, the types and the rows."""

    def run(content: str | bytes, file_name: str = "people.csv"):
        source, target = tmp_path / "in.csv", tmp_path / "out.sqlite"
        target.unlink(missing_ok=True)
        source.write_bytes(content if isinstance(content, bytes) else content.encode())
        table = import_csv(source, target, file_name)
        with closing(sqlite3.connect(target)) as db:
            name = table.name.replace('"', '""')
            types = [row[2] for row in db.execute(f'PRAGMA table_info("{name}")')]
            return table, types, db.execute(f'SELECT * FROM "{name}"').fetchall()

    return run


# Reading a CSV


def test_a_csv_becomes_one_typed_table(load) -> None:
    table, types, rows = load("id;name;price;day\n1; Ada ;2.5;2024-01-02\n2;Bo;;2024-01-03\n")
    assert (table.name, table.columns, table.rows) == ("people", ["id", "name", "price", "day"], 2)
    assert types == ["INTEGER", "TEXT", "REAL", "TEXT"]
    assert rows == [(1, "Ada", 2.5, "2024-01-02"), (2, "Bo", None, "2024-01-03")]


@pytest.mark.parametrize("delimiter", [",", ";", "\t"])
def test_the_delimiter_is_recognised(load, delimiter) -> None:
    text = "name|note\nAda|likes, commas; and\nBo|x\n".replace("|", delimiter)
    if delimiter != "\t":
        text = f'name{delimiter}note\nAda{delimiter}"likes, commas; and"\nBo{delimiter}x\n'
    table, _, rows = load(text)
    assert table.columns == ["name", "note"]
    assert rows == [("Ada", "likes, commas; and"), ("Bo", "x")]


@pytest.mark.parametrize(
    ("cells", "type_"),
    [
        (["1", "-2", "0"], "INTEGER"),
        (["1", "", "3"], "INTEGER"),
        (["9223372036854775807"], "INTEGER"),
        (["9223372036854775808"], "TEXT"),  # an ID: a REAL would change it
        (["1.5", "2", ".5", "-1e5"], "REAL"),
        (["01234", "5"], "TEXT"),  # a postcode
        (["+4912345"], "TEXT"),  # a phone number
        (["1,000"], "TEXT"),
        (["1", "n/a"], "TEXT"),
        (["1", "-"], "TEXT"),
        (["e5"], "TEXT"),
        (["nan"], "TEXT"),
        (["inf"], "TEXT"),
        (["1e999"], "TEXT"),
        (["٣"], "TEXT"),
        (["1_000"], "TEXT"),
        (["", ""], "TEXT"),
    ],
)
def test_column_types(load, cells, type_) -> None:
    text = "key,c\n" + "".join(f'x,"{cell}"\n' for cell in cells)
    _, types, rows = load(text)
    assert types[1] == type_
    if type_ == "TEXT":
        assert [row[1] for row in rows] == [cell or None for cell in cells]


def test_quotes_line_breaks_byte_order_mark_and_empty_lines(load) -> None:
    text = '\ufeffa,b\r\n\r\n"x, ""y""","one\ntwo"\r\n\n'
    table, _, rows = load(text)
    assert table.columns == ["a", "b"]
    assert rows == [('x, "y"', "one\ntwo")]


def test_a_single_column_works(load) -> None:
    assert load("name\nAda\nBo\n")[2] == [("Ada",), ("Bo",)]


def test_every_column_gets_a_usable_name(load) -> None:
    table, _, _ = load(f'a,A,,"x\n y",a_2,"say ""hi""",{"n" * 500}\n1,2,3,4,5,6,7\n')
    assert table.columns == ["a", "A_2", "column_3", "x y", "a_2_2", 'say "hi"', "n" * 60]


@pytest.mark.parametrize(
    ("file_name", "name"),
    [
        ("Sales 2024 (final).csv", "sales_2024_final"),
        ("2024.csv", "t_2024"),
        ("sqlite_master.csv", "t_sqlite_master"),
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\a.csv", "a"),
        ("売上.csv", "data"),
        ("", "data"),
        ("x" * 300, "x" * 40),
        ('a"; DROP TABLE b; --.csv', "a_drop_table_b"),
    ],
)
def test_the_table_is_named_after_the_file(load, file_name, name) -> None:
    assert load("a\n1\n", file_name)[0].name == name


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("", "is empty"),
        ("\n\n", "is empty"),
        ("a,b\n", "no rows"),
        ("a,b\n1,2\n1,2,3\n", "Line 3 has 3 values, but the header has 2"),
        ("a,b\n1,2\n1\n", "Line 3 has 1 values"),
        ('a,b\n1,"2\n3,4\n', "can't be read"),  # a quote that is never closed
        ('a,b\n1,"2"x\n', "Line 2 can't be read"),
        ("a\nx\0y\n", "isn't plain text"),
        ("a\ncaf\xe9\n".encode("latin-1"), "isn't UTF-8"),
        ("a,b\n1,2\n".encode("utf-16"), "isn't UTF-8"),
        (b"PK\x03\x04\x14\x00\x00\x00", "isn't plain text"),  # an Excel file
        (",".join("a" * 101) + "\n" + ",".join("1" * 101), "has 101 columns"),
        ("a\n" + "x" * 200_000, "can't be read"),
    ],
)
def test_an_unusable_file_is_refused_with_a_reason(load, content, message) -> None:
    with pytest.raises(BadCsv, match=message):
        load(content)


def test_100_columns_are_fine(load) -> None:
    assert len(load(",".join("a" * 100) + "\n" + ",".join("1" * 100))[0].columns) == 100


def test_two_million_empty_cells_need_little_memory(tmp_path) -> None:
    source = tmp_path / "in.csv"
    source.write_bytes(b",".join([b"a"] * 100) + b"\n" + (b"," * 99 + b"\n") * 20_000)
    tracemalloc.start()
    try:
        assert import_csv(source, tmp_path / "out", "x").rows == 20_000
        assert tracemalloc.get_traced_memory()[1] < 10_000_000
    finally:
        tracemalloc.stop()


# The API

pytest_docker = pytest.mark.docker


def upload(api: TestClient, content: bytes = CSV, name: str = "people.csv", **form):  # noqa: F811
    return api.post("/databases/upload", files={"file": (name, content)}, data=form)


def files(app) -> list[str]:  # noqa: F811
    folder = app.state.settings.upload_dir  # noqa: F811
    return sorted(path.name for path in folder.iterdir()) if folder.exists() else []


@pytest_docker
def test_an_uploaded_csv_can_be_listed_read_and_asked(api, app) -> None:  # noqa: F811
    response = upload(api, name="My customer.csv")
    assert response.status_code == 201
    assert "session=" in response.headers["set-cookie"]
    body = response.json()
    database_id = body["id"]
    lifetime = datetime.datetime.fromisoformat(body.pop("expires_at")) - datetime.datetime.now(
        datetime.UTC
    )
    assert datetime.timedelta(hours=23, minutes=59) < lifetime <= datetime.timedelta(hours=24)
    assert body == {
        "id": database_id, "name": "My customer.csv", "kind": "upload", "table": "my_customer",
        "columns": ["name", "City", "age"], "rows": 3,
    }  # fmt: skip
    assert files(app) == [f"{database_id}.sqlite"]

    listed = api.get("/databases").json()["databases"]
    assert [(d["id"], d["kind"]) for d in listed] == [("shop", "sample"), (database_id, "upload")]
    [table] = api.get(f"/databases/{database_id}/schema").json()["tables"]
    assert [(c["name"], c["type"]) for c in table["columns"]] == [
        ("name", "text"), ("City", "text"), ("age", "integer"),
    ]  # fmt: skip

    # The scripted model asks a table called customer
    database_id = upload(api, name="customer.csv").json()["id"]
    response = api.post("/questions", json={"database_id": database_id, "question": "Who?"})
    run = ended(api, response.json()["run_id"]).json()
    assert (run["status"], run["rows"]) == ("done", [["Ada"], ["Cy"]])


@pytest_docker
def test_ten_megabytes_are_fine_and_one_byte_more_is_not(api, app) -> None:  # noqa: F811
    line = b"Ada,Oslo,36\n"
    content = b"name,City,age\n" + line * (MAX_FILE_BYTES // len(line))
    content = content[: MAX_FILE_BYTES - 13] + b"\n"
    content = content[: content.rindex(b"\n", 0, -1) + 1]
    content += b"x" * (MAX_FILE_BYTES - len(content) - 5) + b",Y,1\n"
    assert len(content) == MAX_FILE_BYTES
    response = upload(api, content, "customer.csv")
    assert response.status_code == 201, response.text
    assert response.json()["rows"] > 870_000
    body = {"database_id": response.json()["id"], "question": "Who lives in Oslo?"}
    run = ended(api, api.post("/questions", json=body).json()["run_id"]).json()
    assert (run["status"], len(run["rows"]), run["truncated"]) == ("done", 1000, True)

    assert_problem(upload(api, content + b"\n"), "TOO_LARGE")
    assert_problem(upload(api, content * 2), "TOO_LARGE")  # stopped while it is received
    assert len(files(app)) == 1


@pytest_docker
def test_a_refused_file_leaves_nothing_behind(api, app, empty_database) -> None:  # noqa: F811
    response = upload(api, b"a,b\n1\n")
    message = "Line 2 has 1 values, but the header has 2."
    assert_problem(response, "VALIDATION_FAILED", detail=message)
    assert response.json()["errors"] == [{"field": "file", "message": message}]
    assert "set-cookie" not in response.headers
    assert_problem(upload(api, extra="1"), "VALIDATION_FAILED")
    assert_problem(api.post("/databases/upload"), "VALIDATION_FAILED")
    assert_problem(api.post("/databases/upload", data={"file": "text"}), "VALIDATION_FAILED")
    assert files(app) == []
    with psycopg.connect(empty_database) as db:
        assert db.execute("SELECT count(*) FROM uploads").fetchone() == (0,)


@pytest_docker
def test_another_session_cannot_see_or_ask_an_upload(api) -> None:  # noqa: F811
    database_id = upload(api).json()["id"]
    stranger = visitor(api)
    for _ in range(2):  # without a cookie, then with their own
        assert len(stranger.get("/databases").json()["databases"]) == 1
        assert_problem(stranger.get(f"/databases/{database_id}/schema"), "NOT_FOUND")
        body = {"database_id": database_id, "question": "Who?"}
        assert_problem(stranger.post("/questions", json=body), "VALIDATION_FAILED")
        ask(stranger)
    assert api.get(f"/databases/{database_id}/schema").status_code == 200


# After 24 hours


def make_older(url: str, hours: float) -> None:
    with psycopg.connect(url) as db:
        db.execute(
            "UPDATE uploads SET created_at = created_at - %(h)s * interval '1 hour',"
            " expires_at = expires_at - %(h)s * interval '1 hour'",
            {"h": hours},
        )
        db.execute("UPDATE runs SET created_at = created_at - %s * interval '1 hour'", [hours])


@pytest_docker
def test_nothing_older_than_24_hours_can_be_opened(api, empty_database) -> None:  # noqa: F811
    """The cleanup job hasn't run yet, as after a night in which the server was asleep."""
    database_id = upload(api).json()["id"]
    run_id = ask(api, "Who lives in a city?")
    ended(api, run_id)
    api.get(f"/databases/{database_id}/schema")  # it is in memory now

    make_older(empty_database, 23.9)
    assert api.get(f"/databases/{database_id}/schema").status_code == 200
    assert api.get(f"/runs/{run_id}").status_code == 200

    make_older(empty_database, 0.11)
    assert len(api.get("/databases").json()["databases"]) == 1
    assert_problem(api.get(f"/databases/{database_id}/schema"), "NOT_FOUND")
    body = {"database_id": database_id, "question": "Who?"}
    assert_problem(api.post("/questions", json=body), "VALIDATION_FAILED")
    assert_problem(api.get(f"/runs/{run_id}"), "NOT_FOUND")
    assert_problem(api.get(f"/runs/{run_id}/stream"), "NOT_FOUND")
    answer = api.post(f"/runs/{run_id}/clarify", json={"answer": "Rome"})
    assert_problem(answer, "NOT_FOUND")


@pytest_docker
def test_a_run_that_outlives_its_upload_ends(api, empty_database) -> None:  # noqa: F811
    """Asked in time, answered too late."""
    database_id = upload(api, name="customer.csv").json()["id"]
    body = {"database_id": database_id, "question": "Who lives in a city?"}
    run_id = api.post("/questions", json=body).json()["run_id"]
    assert ended(api, run_id).json()["status"] == "waiting"
    with psycopg.connect(empty_database) as db:
        db.execute(
            "UPDATE uploads SET created_at = now() - interval '24 hours', expires_at = now()"
        )
    assert api.post(f"/runs/{run_id}/clarify", json={"answer": "Rome"}).status_code == 202
    assert_problem(ended(api, run_id), "UPLOAD_GONE")


@pytest_docker
def test_a_lost_file_is_like_an_expired_one(api, app) -> None:  # noqa: F811
    """What happens on a server without a lasting disk."""
    database_id = upload(api).json()["id"]
    (app.state.settings.upload_dir / f"{database_id}.sqlite").unlink()
    assert len(api.get("/databases").json()["databases"]) == 1
    assert_problem(api.get(f"/databases/{database_id}/schema"), "NOT_FOUND")


@pytest.mark.anyio
async def test_even_an_open_database_checks_its_age(tmp_path) -> None:
    path = tmp_path / "x.sqlite"
    with closing(sqlite3.connect(path)) as db:
        db.execute("CREATE TABLE t (a)")
    soon = datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=0.5)
    database = UploadedDatabase("u", path, expires_at=soon)
    await database.run("SELECT a FROM t")
    time.sleep(0.6)
    with pytest.raises(DatabaseGone):
        await database.run("SELECT a FROM t")


# Cleanup


@pytest.fixture
async def pool(empty_database):
    migrate(empty_database)
    async with AsyncConnectionPool(empty_database, min_size=1, max_size=5) as pool:
        yield pool


@pytest_docker
def test_cleanup_deletes_what_is_old_and_nothing_else(api, app, empty_database) -> None:  # noqa: F811
    def rows(query: str) -> list:
        with psycopg.connect(empty_database) as db:
            return [value for (value,) in db.execute(query)]

    def everything() -> dict:
        run_tables = ("run_steps", "checkpoints", "checkpoint_blobs", "checkpoint_writes")
        column = {"run_steps": "run_id"}
        return {
            "uploads": rows("SELECT id FROM uploads"),
            "runs": set(rows("SELECT id FROM runs")),
            **{t: set(rows(f"SELECT {column.get(t, 'thread_id')} FROM {t}")) for t in run_tables},
        }

    old_upload = upload(api).json()["id"]
    old_runs = {ask(api), ask(api, "Who lives in a city?")}
    for run_id in old_runs:
        ended(api, run_id)
    with psycopg.connect(empty_database) as db:
        db.execute(
            "INSERT INTO feedback (run_id, correct, question) VALUES (%s, false, 'Q')",
            [min(old_runs)],
        )
        for number, purpose, sample, age in (
            (1, "demo", 0, 25), (2, "demo", 0, 23), (3, "eval", 1, 999),
        ):  # fmt: skip
            db.execute(
                "INSERT INTO llm_cache (prompt_hash, model, sample, purpose, response, calls,"
                " tokens, ms, created_at) VALUES (%s, 'm', %s, %s, '1', 1, 1, 1,"
                " now() - %s * interval '1 hour')",
                [str(number) * 64, sample, purpose, age],
            )
        db.execute(
            "INSERT INTO eval_runs (id, setup, dataset_commit, model, thinking_level, sample,"
            " git_commit, started_at) VALUES (%s, 'A', 'c', 'm', 'low', 1, 'g',"
            " now() - interval '9 days')",
            ["e_" + "0" * 32],
        )
    make_older(empty_database, 24.1)
    new_upload = upload(api).json()["id"]
    new_run = ask(api)
    ended(api, new_run)
    before = everything()
    assert all(old_runs < before[table] for table in ("runs", "run_steps", "checkpoints"))

    api.portal.call(clean_up, app.state.pool, app.state.uploads)
    after = everything()
    assert after.pop("uploads") == [new_upload]
    assert files(app) == [f"{new_upload}.sqlite"]
    assert old_upload != new_upload
    assert after == {table: {new_run} for table in after}
    assert rows("SELECT run_id FROM feedback") == [min(old_runs)]
    assert sorted(h[0] for h in rows("SELECT prompt_hash FROM llm_cache")) == ["2", "3"]
    assert len(rows("SELECT id FROM eval_runs")) == 1


@pytest_docker
@pytest.mark.anyio
async def test_only_own_files_without_an_owner_are_deleted(pool, tmp_path) -> None:
    folder = tmp_path / "uploads"  # noqa: F811
    folder.mkdir()
    ownerless = ["u_" + "a" * 32 + ".sqlite", "u_" + "b" * 32 + ".part"]
    kept = ["notes.txt", "u_1.sqlite", "photo.sqlite", "u_" + "c" * 32 + ".csv"]
    for name in [*ownerless, *kept]:
        (folder / name).write_text("x")
        os.utime(folder / name, (0, 0))
    fresh = "u_" + "d" * 32 + ".part"  # an import that works at the moment
    (folder / fresh).write_text("x")
    store = UploadStore(pool, folder)
    source = tmp_path / "in.csv"
    source.write_bytes(CSV)
    owned = (await store.create("s", "a.csv", source))[0].id + ".sqlite"
    os.utime(folder / owned, (0, 0))  # hours old, but not yet 24
    assert await store.delete_expired() == 2
    assert sorted(path.name for path in folder.iterdir()) == sorted([*kept, fresh, owned])


@pytest_docker
@pytest.mark.anyio
async def test_the_job_runs_again_after_a_failure(pool, tmp_path, monkeypatch, caplog) -> None:
    calls = []

    async def fail_once(*args):
        calls.append(1)
        if len(calls) == 1:
            raise OSError("top-secret path")
        if len(calls) == 3:
            raise KeyboardInterrupt

    monkeypatch.setattr(cleanup, "clean_up", fail_once)
    monkeypatch.setattr(cleanup, "EVERY_SECONDS", 0.01)
    with caplog.at_level(logging.DEBUG), pytest.raises(KeyboardInterrupt):
        await clean_up_regularly(pool, UploadStore(pool, tmp_path))
    assert "Cleanup failed: OSError" in caplog.text
    assert "top-secret" not in caplog.text


@pytest_docker
def test_the_job_runs_when_the_server_starts(app, api, empty_database) -> None:  # noqa: F811
    upload(api)
    run_id = ask(api)
    ended(api, run_id)
    make_older(empty_database, 25)
    with TestClient(create_app(app.state.settings)):
        deadline = time.monotonic() + 10
        while files(app):
            assert time.monotonic() < deadline
            time.sleep(0.02)


# Memory


@pytest_docker
@pytest.mark.anyio
async def test_only_a_few_uploads_stay_in_memory(pool, tmp_path) -> None:
    store = UploadStore(pool, tmp_path / "uploads")
    source = tmp_path / "in.csv"
    source.write_bytes(CSV)
    ids = [(await store.create("s", "a.csv", source))[0].id for _ in range(7)]
    first = await store.open(ids[0], "s")
    assert await store.open(ids[0], "s") is first
    for upload_id in ids[1:]:
        await store.open(upload_id, "s")
    assert list(store._open) == ids[2:]


@pytest.mark.anyio
async def test_the_value_search_of_an_upload_is_limited(tmp_path) -> None:
    source, target = tmp_path / "in.csv", tmp_path / "out.sqlite"
    source.write_text("a,b,c\n" + "".join(f"left{i},right{i},Oslo\n" for i in range(100)))
    import_csv(source, target, "t.csv")
    everything = SqliteDatabase("t", target)
    limited = SqliteDatabase("t", target, max_indexed_values=150)
    question = "left7 right7 Oslo"
    assert [m.column for m in await everything.find_values(question)] == ["a", "b", "c"]
    assert [m.column for m in await limited.find_values(question)] == ["a", "c"]


def test_the_limits_are_the_ones_in_the_readme() -> None:
    assert MAX_FILE_BYTES == 10 * 1024 * 1024
    assert upload_store.MAX_OPEN == 5
