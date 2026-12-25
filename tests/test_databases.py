"""Running queries: read-only, with limits, on real SQLite and PostgreSQL."""

import asyncio
import datetime
import decimal
import json
import sqlite3
import time

import psycopg
import pytest

from analyst.databases.base import ForeignKey, QueryFailed, json_value
from analyst.databases.postgres import PostgresDatabase, create_reader_pool
from analyst.databases.sqlite import SqliteDatabase
from analyst.safety.checker import CheckedQuery, UnsafeQuery
from scripts.load_demo import load

pytestmark = pytest.mark.anyio

SETUP = """
    CREATE TABLE keeper (id INTEGER PRIMARY KEY, name TEXT);
    CREATE TABLE "Animal List" (
        id INTEGER, part INTEGER, name TEXT, "Weight (kg)" REAL, born DATE,
        keeper_id INTEGER REFERENCES keeper, PRIMARY KEY (part, id)
    );
    INSERT INTO keeper VALUES (1, 'Zoë Ray'), (2, 'Sam');
    INSERT INTO "Animal List" VALUES
        (1, 1, 'Spider-Man', 80.5, '2020-02-29', 1), (2, 1, 'Leo', 190, NULL, 1),
        (3, 1, 'Leo', NULL, '2021-01-01', 99);
"""


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = tmp_path_factory.mktemp("zoo #1?")  # characters with a meaning in file addresses
    with sqlite3.connect(folder / "zoo.sqlite") as db:
        db.executescript(SETUP)
    db.close()
    (folder / "database_description").mkdir()
    (folder / "database_description" / "Animal List.csv").write_text(
        "original_column_name,column_description\nborn,date of birth\n"
    )
    return folder


@pytest.fixture
def sqlite(folder) -> SqliteDatabase:
    return SqliteDatabase("zoo", folder / "zoo.sqlite", folder / "database_description")


@pytest.fixture
async def postgres_zoo(postgres, folder):
    with psycopg.connect(postgres.url("demo"), autocommit=True) as admin:
        load("zoo", folder, admin)
        async with create_reader_pool(postgres.reader_url()) as pool:
            yield PostgresDatabase("zoo", pool, "zoo")
        admin.execute("DROP SCHEMA zoo CASCADE")


@pytest.fixture(params=["sqlite", pytest.param("postgres", marks=pytest.mark.docker)])
def database(request):
    """The same data in both kinds of database."""
    return request.getfixturevalue({"sqlite": "sqlite", "postgres": "postgres_zoo"}[request.param])


async def bypass(database, sql: str, time_limit: float = 10):
    """Run SQL that never went through the safety layer."""
    return await database._execute(CheckedQuery(sql, database.dialect, False), time_limit)


# Reading


async def test_runs_a_query(database) -> None:
    result = await database.run('SELECT name, "Weight (kg)", born FROM "Animal List" ORDER BY id')
    assert result.columns == ["name", "Weight (kg)", "born"]
    assert result.rows == [
        ["Spider-Man", 80.5, "2020-02-29"],
        ["Leo", 190.0, None],
        ["Leo", None, "2021-01-01"],
    ]
    assert not result.truncated
    assert result.sql.endswith("LIMIT 1000")


async def test_an_empty_result_still_has_columns(database) -> None:
    result = await database.run("SELECT id, name FROM keeper WHERE id = 7")
    assert (result.columns, result.rows) == (["id", "name"], [])


async def test_two_columns_with_the_same_name_are_kept(database) -> None:
    result = await database.run("SELECT id, id FROM keeper ORDER BY id")
    assert (result.columns, result.rows[0]) == (["id", "id"], [1, 1])


async def test_a_mistake_is_reported_with_its_reason(database) -> None:
    with pytest.raises(QueryFailed, match="nme"):
        await database.run("SELECT nme FROM keeper")
    # The connection still works afterwards
    assert (await database.run("SELECT count(*) FROM keeper")).rows == [[2]]


async def test_unsafe_queries_never_reach_the_database(database, monkeypatch) -> None:
    async def fail(*args):
        pytest.fail("the query reached the database")

    await database.tables()
    monkeypatch.setattr(database, "_execute", fail)
    for sql in ("DELETE FROM keeper", "SELECT * FROM other", "SELECT 1; SELECT 2"):
        with pytest.raises(UnsafeQuery):
            await database.run(sql)


# Read-only, even without the safety layer

WRITES = [
    "INSERT INTO {keeper} VALUES (3, 'x')",
    "UPDATE {keeper} SET name = 'x'",
    "DELETE FROM {keeper}",
    "DROP TABLE {keeper}",
    "ALTER TABLE {keeper} RENAME TO other",
    "CREATE TABLE other (id int)",
    "CREATE TEMP TABLE other (id int)",
]
WRITES_SQLITE = [
    "ATTACH DATABASE '{folder}/new.sqlite' AS new",
    "VACUUM INTO '{folder}/new.sqlite'",
    "PRAGMA query_only = OFF",
    "PRAGMA writable_schema = ON",
    "BEGIN IMMEDIATE",
    "REINDEX",
]
WRITES_POSTGRES = [
    "TRUNCATE {keeper}",
    "SELECT * INTO other FROM {keeper}",
    "SELECT * FROM {keeper} FOR UPDATE",
    "WITH x AS (DELETE FROM {keeper} RETURNING *) SELECT * FROM x",
    "COPY {keeper} TO '/tmp/x'",
    "COPY {keeper} TO PROGRAM 'true'",
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT * FROM pg_authid",
]


async def test_sqlite_refuses_writes_without_the_safety_layer(sqlite, folder) -> None:
    before = (folder / "zoo.sqlite").read_bytes()
    for write in WRITES + WRITES_SQLITE:
        with pytest.raises(QueryFailed):
            await bypass(sqlite, write.format(keeper="keeper", folder=folder))
            pytest.fail(f"accepted: {write}")
    assert (folder / "zoo.sqlite").read_bytes() == before
    assert sorted(path.name for path in folder.iterdir()) == ["database_description", "zoo.sqlite"]


async def test_sqlite_file_itself_is_read_only(sqlite) -> None:
    """Without the authorizer and query_only too, the way the file is opened blocks a write."""
    db = sqlite._connect()
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        db.execute("DELETE FROM keeper")
    db.close()


@pytest.mark.docker
async def test_postgres_refuses_writes_without_the_safety_layer(postgres_zoo, postgres) -> None:
    for write in WRITES + WRITES_POSTGRES:
        # Also when the query first switches the read-only setting off
        async with postgres_zoo.pool.connection() as connection:
            await connection.execute("SET TRANSACTION READ WRITE")
            with pytest.raises(psycopg.Error):
                await connection.execute(write.format(keeper="zoo.keeper"))
                pytest.fail(f"accepted: {write}")
            await connection.rollback()
        with pytest.raises(QueryFailed):
            await bypass(postgres_zoo, write.format(keeper="zoo.keeper"))
            pytest.fail(f"accepted: {write}")
    # PostgreSQL gives every user the right to these, so only the read-only mode stops them
    for write in ("SELECT lo_create(0)", "ALTER ROLE demo_reader SET statement_timeout = 0"):
        with pytest.raises(QueryFailed, match="read-only transaction"):
            await bypass(postgres_zoo, write)
    with psycopg.connect(postgres.url("demo")) as admin:
        assert admin.execute("SELECT count(*) FROM zoo.keeper").fetchone() == (2,)


@pytest.mark.docker
async def test_limits_hold_even_if_the_user_changed_its_own_settings(
    postgres_zoo, postgres
) -> None:
    """PostgreSQL lets every user change its own defaults, so the app sets them itself."""
    change = "ALTER ROLE demo_reader SET {} = {}"
    with psycopg.connect(postgres.url("demo"), autocommit=True) as admin:
        admin.execute(change.format("statement_timeout", 0))
        admin.execute(change.format("default_transaction_read_only", "off"))
        try:
            async with (
                create_reader_pool(postgres.reader_url()) as pool,
                pool.connection() as connection,
            ):
                timeout = await connection.execute("SHOW statement_timeout")
                assert await timeout.fetchone() == ("10s",)
                read_only = await connection.execute("SHOW transaction_read_only")
                assert await read_only.fetchone() == ("on",)
        finally:
            admin.execute(change.format("statement_timeout", "'10s'"))
            admin.execute(change.format("default_transaction_read_only", "on"))


# Limits

ENDLESS = "WITH RECURSIVE n AS (SELECT 1 AS x UNION ALL SELECT x + 1 FROM n) SELECT max(x) FROM n"


@pytest.mark.docker
async def test_a_slow_query_is_cancelled_after_10_seconds(sqlite, postgres_zoo) -> None:
    async def measure(database) -> float:
        await database.tables()
        started = time.monotonic()
        with pytest.raises(QueryFailed, match="took longer than 10 seconds"):
            # Through run(), so this measures the real limit
            await database.run(ENDLESS.replace("x + 1", "(x + 1) % 1000"))
        seconds = time.monotonic() - started
        assert (await database.run("SELECT count(*) FROM keeper")).rows == [[2]]
        return seconds

    for seconds in await asyncio.gather(measure(sqlite), measure(postgres_zoo)):
        assert 9.5 < seconds < 11.5


async def test_a_slow_query_does_not_block_others(sqlite) -> None:
    await sqlite.tables()
    slow = asyncio.create_task(bypass(sqlite, ENDLESS, time_limit=1))
    await asyncio.sleep(0.1)
    started = time.monotonic()
    await sqlite.run("SELECT count(*) FROM keeper")
    assert time.monotonic() - started < 0.5
    with pytest.raises(QueryFailed):
        await slow


async def test_results_are_cut_at_1000_rows(database) -> None:
    numbers = "WITH RECURSIVE n AS (SELECT 1 AS x UNION ALL SELECT x + 1 FROM n WHERE x < {})"
    result = await database.run(numbers.format(3000) + " SELECT x FROM n")
    assert (len(result.rows), result.truncated) == (1000, True)
    result = await database.run(numbers.format(999) + " SELECT x FROM n")
    assert (len(result.rows), result.truncated) == (999, False)


def long_text(dialect: str, length: int) -> str:
    return {
        "sqlite": f"replace(hex(zeroblob({length} / 2)), '0', 'x')",
        "postgres": f"repeat('x', {length})",
    }[dialect]


async def test_results_are_cut_at_5_mb(database) -> None:
    megabyte = long_text(database.dialect, 1024 * 1024)
    numbers = "WITH RECURSIVE n AS (SELECT 1 AS x UNION ALL SELECT x + 1 FROM n WHERE x < 50)"
    result = await bypass(database, f"{numbers} SELECT {megabyte} FROM n")
    assert (len(result.rows), result.truncated) == (5, True)
    assert (await database.run("SELECT count(*) FROM keeper")).rows == [[2]]


async def test_one_huge_value_is_refused(database) -> None:
    with pytest.raises(QueryFailed, match=r"larger than 5 MB|too big"):
        await bypass(database, f"SELECT {long_text(database.dialect, 6 * 1024 * 1024)}")


@pytest.mark.docker
async def test_a_lost_postgres_is_not_blamed_on_the_query() -> None:
    pool = create_reader_pool("postgresql://demo_reader:x@127.0.0.1:1/demo")
    await pool.open(wait=False)
    pool.timeout = 0.5
    with pytest.raises(psycopg.OperationalError):
        await bypass(PostgresDatabase("zoo", pool, "zoo"), "SELECT 1")
    await pool.close()


async def test_a_missing_sqlite_file_is_not_created(tmp_path) -> None:
    with pytest.raises(sqlite3.OperationalError):
        await SqliteDatabase("x", tmp_path / "x.sqlite").tables()
    assert list(tmp_path.iterdir()) == []


# Schema and values


async def test_reads_the_schema(database) -> None:
    animals, keeper = await database.tables()
    assert (animals.name, keeper.name) == ("Animal List", "keeper")
    assert [column.name for column in animals.columns] == [
        "id",
        "part",
        "name",
        "Weight (kg)",
        "born",
        "keeper_id",
    ]
    assert animals.primary_key == ("part", "id")
    assert animals.foreign_keys == (ForeignKey(("keeper_id",), "keeper", ("id",)),)
    assert keeper.primary_key == ("id",)
    assert keeper.foreign_keys == ()
    by_name = {column.name: column for column in animals.columns}
    assert by_name["name"].examples == ("Leo", "Spider-Man")  # the most frequent first
    assert by_name["born"].examples == ("2020-02-29", "2021-01-01")
    assert by_name["born"].description == "date of birth"
    assert by_name["born"].type == "date"
    assert by_name["name"].description is None


async def test_finds_values_from_the_question(database) -> None:
    found = await database.find_values("How heavy is spider man, and is ZOË RAY the keeper?")
    assert [(m.table, m.column, m.value) for m in found] == [
        ("Animal List", "name", "Spider-Man"),
        ("keeper", "name", "Zoë Ray"),
    ]


# Values that JSON can hold


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (decimal.Decimal("12.50"), 12.5),
        (decimal.Decimal("3.00"), 3),
        (decimal.Decimal("NaN"), "NaN"),
        (float("inf"), "inf"),
        (True, True),
        (datetime.date(2020, 1, 2), "2020-01-02"),
        (datetime.datetime(2020, 1, 2, 3, 4), "2020-01-02 03:04:00"),
        (datetime.timedelta(days=2), "2 days, 0:00:00"),
        (b"\x00", "(binary data)"),
    ],
)
def test_values_fit_into_json(value, expected) -> None:
    converted = json_value(value)
    assert (converted, type(converted)) == (expected, type(expected))
    json.dumps(converted, allow_nan=False)
