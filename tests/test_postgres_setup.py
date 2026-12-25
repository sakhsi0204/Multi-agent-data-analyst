"""docker/postgres/init.sql: two databases, and a user that can only read one of them."""

import psycopg
import pytest

pytestmark = pytest.mark.docker


@pytest.fixture(scope="module")
def sample_table(postgres):
    """A table loaded the way load_demo.py will do it: by the admin, after init.sql ran."""
    with psycopg.connect(postgres.url("demo"), autocommit=True) as admin:
        admin.execute("CREATE SCHEMA sample")
        admin.execute("CREATE TABLE sample.item AS SELECT 1 AS id")
        yield
        admin.execute("DROP SCHEMA sample CASCADE")


def test_reader_can_read_tables_loaded_later(postgres, sample_table) -> None:
    with psycopg.connect(postgres.reader_url()) as reader:
        assert reader.execute("SELECT id FROM sample.item").fetchall() == [(1,)]


@pytest.mark.parametrize(
    "write",
    [
        "INSERT INTO sample.item VALUES (2)",
        "UPDATE sample.item SET id = 2",
        "DELETE FROM sample.item",
        "TRUNCATE sample.item",
        "DROP TABLE sample.item",
        "CREATE TABLE sample.other (id int)",
        "CREATE TABLE public.other (id int)",
        "CREATE SCHEMA other",
        "CREATE TEMP TABLE other (id int)",
    ],
)
@pytest.mark.parametrize("read_only_switched_off", [False, True])
def test_reader_cannot_write(postgres, sample_table, write, read_only_switched_off) -> None:
    with psycopg.connect(postgres.reader_url(), autocommit=True) as reader:
        expected = psycopg.errors.ReadOnlySqlTransaction
        if read_only_switched_off:
            # A user can change this setting for itself, so missing rights must stop the write too
            reader.execute("SET default_transaction_read_only = off")
            expected = psycopg.errors.InsufficientPrivilege
        with pytest.raises(expected):
            reader.execute(write)


@pytest.mark.parametrize("database", ["app", "postgres", "template1"])
def test_reader_cannot_open_other_databases(postgres, database) -> None:
    with pytest.raises(psycopg.OperationalError, match="permission denied for database"):
        psycopg.connect(postgres.reader_url(database))


def test_reader_queries_stop_after_10_seconds(postgres) -> None:
    with psycopg.connect(postgres.reader_url()) as reader:
        assert reader.execute("SHOW statement_timeout").fetchone() == ("10s",)


def test_init_sql_can_run_again(postgres) -> None:
    exit_code, output = postgres.container.exec(
        ["psql", "-U", "analyst", "-d", "app", "-f", "/docker-entrypoint-initdb.d/init.sql"]
    )
    assert exit_code == 0, output.decode()
