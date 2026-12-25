"""The loader, on a small SQLite file with BIRD's peculiarities."""

import datetime
import sqlite3

import psycopg
import pytest

from analyst.databases.descriptions import read_descriptions
from scripts.load_demo import load

pytestmark = pytest.mark.docker


@pytest.fixture
def folder(tmp_path):
    with sqlite3.connect(tmp_path / "zoo.sqlite") as db:
        db.executescript('''
            CREATE TABLE keeper (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT);
            CREATE TABLE "Animal List" (
                a INTEGER, b INTEGER, "Share (%) of ""food""" REAL, born DATE, seen DATE,
                code INTEGER, never INTEGER, keeper_id INTEGER REFERENCES keeper,
                PRIMARY KEY (b, a)
            );
            INSERT INTO keeper VALUES (1, 'Zoë'), (2, NULL);
            INSERT INTO "Animal List" VALUES
                (1, 1, 0.5, '2020-02-29', '2020-01-01', 7, NULL, 1),
                (2, 1, 1, NULL, 'spring', 'A7', NULL, 99);
        ''')
    db.close()
    descriptions = tmp_path / "database_description"
    descriptions.mkdir()
    (descriptions / "animal list.csv").write_bytes(
        b"original_column_name,column_description,value_description\r\n"
        b'a ,"  number of\nthe animal ","1 \x96 9, it\'s 100%"\r\nb,,\r\n'
    )
    return tmp_path


@pytest.fixture
def admin(postgres):
    with psycopg.connect(postgres.url("demo"), autocommit=True) as admin:
        yield admin
        admin.execute("DROP SCHEMA IF EXISTS zoo CASCADE")


def test_copies_rows_types_keys_and_descriptions(folder, admin, postgres) -> None:
    assert load("zoo", folder, admin) == {"Animal List": 2, "keeper": 2}

    # Read as the app will: with the read-only user
    with psycopg.connect(postgres.reader_url()) as reader:
        rows = reader.execute('SELECT * FROM zoo."Animal List" ORDER BY a').fetchall()
        assert rows == [
            (1, 1, 0.5, datetime.date(2020, 2, 29), "2020-01-01", "7", None, 1),
            (2, 1, 1.0, None, "spring", "A7", None, 99),
        ]
        assert reader.execute("SELECT * FROM zoo.keeper ORDER BY id").fetchall() == [
            (1, "Zoë"),
            (2, None),
        ]
        columns = reader.execute(
            "SELECT column_name, data_type, col_description('zoo.\"Animal List\"'::regclass,"
            " ordinal_position) FROM information_schema.columns"
            " WHERE table_schema = 'zoo' AND table_name = 'Animal List' ORDER BY ordinal_position"
        ).fetchall()
        assert columns == [
            ("a", "bigint", "number of the animal. 1 \u2013 9, it's 100%"),
            ("b", "bigint", None),
            ('Share (%) of "food"', "double precision", None),
            ("born", "date", None),
            ("seen", "text", None),
            ("code", "text", None),
            ("never", "bigint", None),
            ("keeper_id", "bigint", None),
        ]
        keys = reader.execute(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint"
            " WHERE conrelid = 'zoo.\"Animal List\"'::regclass AND contype IN ('p', 'f')"
            " ORDER BY contype DESC"
        ).fetchall()
        assert keys == [
            ("PRIMARY KEY (b, a)",),
            ("FOREIGN KEY (keeper_id) REFERENCES zoo.keeper(id) NOT VALID",),
        ]


def test_loading_again_replaces_and_a_failure_changes_nothing(folder, admin) -> None:
    load("zoo", folder, admin)
    with sqlite3.connect(folder / "zoo.sqlite") as db:
        db.execute("DELETE FROM keeper WHERE id = 2")
    assert load("zoo", folder, admin)["keeper"] == 1

    with sqlite3.connect(folder / "zoo.sqlite") as db:
        db.execute("INSERT INTO keeper VALUES (3, 'zero byte: ' || char(0))")
    with pytest.raises(psycopg.Error):
        load("zoo", folder, admin)
    assert admin.execute("SELECT count(*) FROM zoo.keeper").fetchone() == (1,)


def test_missing_file_says_what_to_do(tmp_path, admin) -> None:
    with pytest.raises(SystemExit, match=r"download_bird\.py"):
        load("zoo", tmp_path, admin)


def test_table_without_descriptions(folder) -> None:
    assert read_descriptions(folder / "database_description", "keeper") == {}
