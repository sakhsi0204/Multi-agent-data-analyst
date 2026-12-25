"""What the safety layer lets through, and that it doesn't change the answer."""

import json
import os
import sqlite3
import time
from pathlib import Path

import psycopg
import pytest

from analyst.safety.checker import AllowedTables, UnsafeQuery, check

BIRD = Path(__file__).parent.parent / "data" / "bird"
POSTGRES = AllowedTables("postgres", ["schools", "satscores", "lapTimes"], schema="sample")
SQLITE = AllowedTables("sqlite", ["schools", "satscores", "lapTimes"])

needs_bird = pytest.mark.skipif(
    not (BIRD / "dev_tables.json").exists() and "CI" not in os.environ,
    reason="run scripts/download_bird.py --databases superhero first",
)

SETUP = """
    CREATE TABLE schools (id int, city text, opened date, "update" int, "Rate (%)" numeric);
    INSERT INTO schools VALUES
        (1, 'Oakland', '2001-02-03', 5, 12.5), (2, 'Alameda', '1999-12-31', NULL, 99.95),
        (3, 'O''Brien; DROP TABLE schools; --', NULL, 7, NULL), (4, 'Oakland', '2020-06-01', 1, 0);
    CREATE TABLE satscores (id int, score int);
    INSERT INTO satscores VALUES (1, 600), (2, 699), (4, 550);
    CREATE TABLE "lapTimes" (lap int);
    INSERT INTO "lapTimes" VALUES (1), (2);
"""

BOTH = [
    # Words that look dangerous but are only text or names
    "SELECT * FROM schools WHERE city = 'DROP TABLE schools; DELETE FROM schools' ORDER BY id",
    "SELECT id FROM schools WHERE city = 'O''Brien; DROP TABLE schools; --'",
    'SELECT "update" FROM schools ORDER BY id',
    "SELECT 'a\\', 'it''s', '\\n', '-- no comment', '/* neither */', '%s %d', '?', ':x', '$1'",
    "SELECT id /* DELETE */ FROM schools -- DROP\nORDER BY id;",
    # Everyday analysis
    'SELECT "Rate (%)" / 3, "Rate (%)" * 2 - 1, id % 2, id / 2, -id FROM schools ORDER BY id',
    "SELECT city, count(*), avg(id), sum(id) FROM schools GROUP BY city HAVING count(*) >= 1"
    " ORDER BY 2 DESC, 1",
    "SELECT s.city, t.score FROM schools s LEFT JOIN satscores t ON t.id = s.id ORDER BY s.id",
    "SELECT schools.city FROM schools JOIN satscores USING (id) ORDER BY satscores.score",
    "SELECT id FROM schools WHERE id IN (SELECT id FROM satscores WHERE score > 580) ORDER BY id",
    "SELECT id FROM schools s WHERE EXISTS (SELECT 1 FROM satscores t WHERE t.id = s.id)"
    " AND NOT city LIKE 'A%' ORDER BY id",
    "SELECT id, rank() OVER (PARTITION BY city ORDER BY id DESC),"
    " sum(id) OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) FROM schools ORDER BY id",
    "SELECT CASE WHEN id > 2 THEN 'high' ELSE 'low' END, coalesce(\"update\", 0),"
    " nullif(id, 1) FROM schools ORDER BY id",
    "SELECT upper(city), lower(city), length(city), substr(city, 2, 3), replace(city, 'a', 'b'),"
    " trim(city), city || '!' FROM schools ORDER BY id",
    "SELECT round(avg(\"Rate (%)\"), 1), abs(-1), cast('12' AS integer) FROM schools",
    "SELECT count(*) FILTER (WHERE id > 1), count(DISTINCT city) FROM schools",
    "SELECT id FROM schools UNION SELECT score FROM satscores ORDER BY 1",
    "SELECT id FROM schools EXCEPT SELECT id FROM satscores",
    "SELECT id FROM schools WHERE city IS NULL OR id BETWEEN 2 AND 3 ORDER BY id LIMIT 1 OFFSET 1",
    "SELECT id FROM schools WHERE \"update\" IS NOT DISTINCT FROM NULL",
    # WITH queries: chained, nested, recursive, and hiding a real table
    "WITH a AS (SELECT id FROM schools), b AS (SELECT * FROM a WHERE id > 1)"
    " SELECT * FROM b ORDER BY id",
    "WITH a AS (SELECT 1 AS x) SELECT * FROM (SELECT * FROM a) q, (SELECT x AS y FROM a) r",
    "WITH a AS (SELECT 1 AS x) SELECT x FROM a UNION ALL SELECT x + 1 FROM a ORDER BY 1",
    "WITH RECURSIVE n AS (SELECT 1 AS x UNION ALL SELECT x + 1 FROM n WHERE x < 5) SELECT * FROM n",
    "WITH schools AS (SELECT 42 AS id) SELECT id FROM schools",
    # The exact upper and lower case is found when the writer forgot it
    "SELECT lap FROM laptimes ORDER BY lap",
    "SELECT LAPTIMES.lap FROM LAPTIMES ORDER BY LAPTIMES.lap",
]  # fmt: skip

ONLY_POSTGRES = [
    "SELECT date_trunc('month', opened), extract(year FROM opened), to_char(opened, 'YYYY-MM')"
    " FROM schools ORDER BY id",
    "SELECT opened + interval '1 day', age(date '2020-01-01', opened), opened::text"
    " FROM schools ORDER BY id",
    "SELECT date_part('year', opened), make_date(2020, 1, id) FROM schools ORDER BY id",
    "SELECT DISTINCT ON (city) city, id FROM schools ORDER BY city, id DESC",
    "SELECT percentile_cont(0.5) WITHIN GROUP (ORDER BY score), stddev(score), variance(score),"
    " corr(score, id) FROM satscores",
    "SELECT string_agg(city, ', ' ORDER BY id), bool_or(id > 3), bool_and(id > 0) FROM schools",
    "SELECT city ILIKE 'o%', city ~ '^O', split_part(city, 'a', 1), initcap(lower(city)),"
    " regexp_replace(city, '[aeiou]', '*', 'g'), left(city, 2) FROM schools ORDER BY id",
    'SELECT id::numeric(5, 2), greatest(id, 2), least(id, 2), mod(id + 1, 2), "Rate (%)"::int'
    " FROM schools ORDER BY id",
    "SELECT s.id, t.score FROM schools s CROSS JOIN LATERAL"
    " (SELECT score FROM satscores x WHERE x.id = s.id) t ORDER BY 1",
    "SELECT $$it's; DROP TABLE schools$$",
    "SELECT sample.schools.id FROM sample.schools ORDER BY sample.schools.id",
    "SELECT id FROM schools ORDER BY id FETCH FIRST 2 ROWS ONLY",
    "SELECT id FROM schools ORDER BY id DESC NULLS LAST LIMIT (SELECT count(*) / 2 FROM schools)",
]
ONLY_SQLITE = [
    "SELECT strftime('%Y', opened), strftime('%m', opened, '+1 month'), date(opened, '-1 day'),"
    " julianday(opened) FROM schools ORDER BY id",
    "SELECT iif(id > 2, 'a', 'b'), instr(city, 'a'), total(id), group_concat(city, '; '),"
    " printf('%.2f', id), max(id, 2) FROM schools GROUP BY id ORDER BY id",
    "SELECT ifnull(\"update\", 'none'), city GLOB 'O*', city LIKE 'o%' FROM schools ORDER BY id",
    "SELECT `city`, [id] FROM [schools] ORDER BY id",
    "SELECT id FROM main.schools ORDER BY id LIMIT 1, 2",
    "SELECT CAST(id AS REAL) / 3, id / 3, CAST(city AS INTEGER) FROM schools ORDER BY id",
    "SELECT id FROM schools ORDER BY id LIMIT 1 + 1",
]


@pytest.fixture(scope="module")
def sqlite():
    db = sqlite3.connect(":memory:")
    db.executescript(SETUP)
    yield db
    db.close()


@pytest.fixture(scope="module")
def sample(postgres):
    with psycopg.connect(postgres.url("demo"), autocommit=True) as admin:
        admin.execute("CREATE SCHEMA sample")
        admin.execute("SET search_path TO sample")
        admin.execute(SETUP)
        with psycopg.connect(postgres.reader_url(), autocommit=True) as reader:
            reader.execute("SET search_path TO sample")
            yield reader
        admin.execute("DROP SCHEMA sample CASCADE")


@pytest.mark.parametrize("sql", BOTH + ONLY_SQLITE)
def test_sqlite_answers_stay_the_same(sqlite, sql) -> None:
    checked = check(sql, SQLITE).sql
    assert sqlite.execute(checked).fetchall() == sqlite.execute(sql).fetchall()


@pytest.mark.docker
@pytest.mark.parametrize("sql", BOTH + ONLY_POSTGRES)
def test_postgres_answers_stay_the_same(sample, sql) -> None:
    checked = check(sql, POSTGRES).sql
    # PostgreSQL itself needs quotes around a name with capitals
    original = sql.replace("LAPTIMES", "laptimes").replace(
        "FROM laptimes", 'FROM "lapTimes" laptimes'
    )
    assert sample.execute(checked).fetchall() == sample.execute(original).fetchall()


@pytest.mark.parametrize(
    ("sql", "ending", "applied"),
    [
        ("SELECT id FROM schools", "LIMIT 1000", True),
        ("SELECT id FROM schools LIMIT 5", "LIMIT 5", False),
        ("SELECT id FROM schools LIMIT 1000", "LIMIT 1000", False),
        ("SELECT id FROM schools LIMIT 1001", "LIMIT 1000", True),
        ("SELECT id FROM schools LIMIT 99999999999999999999", "LIMIT 1000", True),
        ("SELECT id FROM schools LIMIT 5000 OFFSET 7", "LIMIT 1000 OFFSET 7", True),
        ("SELECT id FROM schools OFFSET 7", "LIMIT 1000 OFFSET 7", True),
        ("SELECT id FROM schools LIMIT ALL", "LIMIT 1000", True),
        ("SELECT id FROM schools LIMIT 2000 + 1", "LIMIT 2000 + 1) AS result LIMIT 1000", True),
        ("SELECT id FROM schools UNION SELECT id FROM satscores LIMIT 5000", "LIMIT 1000", True),
        ("(SELECT id FROM schools LIMIT 5000)", "LIMIT 5000) LIMIT 1000", True),
        ("SELECT id FROM schools FETCH FIRST 5000 ROWS ONLY", "LIMIT 1000", True),
        (
            "SELECT id FROM schools ORDER BY id FETCH FIRST 5 ROWS WITH TIES",
            "WITH TIES) AS result LIMIT 1000",
            True,
        ),
        # A limit inside doesn't limit the result
        ("SELECT * FROM (SELECT id FROM schools LIMIT 5) q, schools", "LIMIT 1000", True),
    ],
)
def test_row_limit(sql, ending, applied) -> None:
    query = check(sql, POSTGRES)
    assert query.sql.endswith(ending)
    assert query.row_limit_applied is applied


def test_negative_limit_means_no_limit_in_sqlite() -> None:
    assert check("SELECT id FROM schools LIMIT -1", SQLITE).sql.endswith("LIMIT 1000")


def test_row_limit_can_be_left_out_for_scoring() -> None:
    query = check("SELECT id FROM schools", SQLITE, row_limit=None)
    assert "LIMIT" not in query.sql
    assert not query.row_limit_applied
    with pytest.raises(UnsafeQuery):
        check("DROP TABLE schools", SQLITE, row_limit=None)


def test_tables_are_written_with_schema_and_exact_name_and_without_comments() -> None:
    query = check("SELECT lap /* secret */ FROM LapTimes -- note", POSTGRES)
    assert query.sql == 'SELECT lap FROM "sample"."lapTimes" AS LapTimes LIMIT 1000'


def test_a_name_that_fits_two_tables_must_be_exact() -> None:
    tables = AllowedTables("postgres", ["Item", "item"], schema="s")
    assert '"Item"' in check('SELECT 1 FROM "Item"', tables).sql
    with pytest.raises(UnsafeQuery):
        check("SELECT 1 FROM ITEM", tables)


def test_internal_tables_stay_blocked_even_if_they_are_listed() -> None:
    # SQLite lists sqlite_sequence among a database's own tables
    with pytest.raises(UnsafeQuery):
        check("SELECT * FROM sqlite_sequence", AllowedTables("sqlite", ["sqlite_sequence"]))


def test_the_reason_helps_the_writer() -> None:
    for sql, reason in {
        "DELETE FROM schools": "Only SELECT is allowed, not DELETE.",
        "SELECT pg_sleep(9)": "The function PG_SLEEP is not allowed.",
        "SELECT * FROM users": "The table users is not in the selected database.",
        "SELECT 1; SELECT 2": "Only one statement is allowed.",
    }.items():
        with pytest.raises(UnsafeQuery) as error:
            check(sql, POSTGRES)
        assert str(error.value) == reason


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT " + "(" * 60 + "1" + ")" * 60,
        "SELECT " + "abs(" * 60 + "1" + ")" * 60,
        "SELECT * FROM " + "(SELECT * FROM " * 40 + "schools" + ") q" * 40,
        "SELECT " + "CASE WHEN 1 = 1 THEN " * 40 + "1" + " END" * 40,
        "SELECT 1" + " + 1" * 2000,
        "SELECT 1" + " UNION SELECT 1" * 500,
        "SELECT * FROM schools WHERE " + "NOT (" * 60 + "id = 1" + ")" * 60,
    ],
)
def test_hostile_nesting_is_answered_quickly(sql) -> None:
    started = time.monotonic()
    try:
        check(sql, SQLITE)
    except UnsafeQuery as error:
        assert error.rule == 1
    assert time.monotonic() - started < 2


@needs_bird
def test_every_correct_bird_query_is_accepted() -> None:
    tables = {
        database["db_id"]: AllowedTables("sqlite", database["table_names_original"])
        for database in json.loads((BIRD / "dev_tables.json").read_text())
    }
    questions = [
        json.loads(line) for line in (BIRD / "mini_dev_sqlite.jsonl").read_text().splitlines()
    ]
    assert len(questions) == 500
    refused = {}
    for question in questions:
        try:
            check(question["SQL"], tables[question["db_id"]])
        except UnsafeQuery as error:
            refused[question["question_id"]] = str(error)
    assert refused == {}


@needs_bird
def test_bird_answers_stay_the_same_on_a_real_database() -> None:
    path = BIRD / "databases" / "superhero" / "superhero.sqlite"
    db = sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)
    names = [name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
    compared = 0
    for line in (BIRD / "mini_dev_sqlite.jsonl").read_text().splitlines():
        question = json.loads(line)
        if question["db_id"] == "superhero":
            checked = check(question["SQL"], AllowedTables("sqlite", names), row_limit=None)
            assert db.execute(checked.sql).fetchall() == db.execute(question["SQL"]).fetchall()
            compared += 1
    db.close()
    assert compared == 50
