"""Copy the three sample databases from BIRD's SQLite files into the "demo" database.

uv run python scripts/load_demo.py

Each one becomes a PostgreSQL schema. Running it again replaces them. It uses DEMO_ADMIN_URL;
the app itself only ever has the read-only user.
"""

import csv
import sqlite3
import time
from pathlib import Path

import psycopg
from psycopg import sql
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

SAMPLES = ("california_schools", "formula_1", "superhero")
DATABASES = Path(__file__).parent.parent / "data" / "bird" / "databases"


class LoaderSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", extra="ignore", hide_input_in_errors=True, env_ignore_empty=True
    )

    demo_admin_url: SecretStr


def quote(name: str) -> str:
    """Quote a name for SQLite."""
    return '"' + name.replace('"', '""') + '"'


def table_names(source: sqlite3.Connection) -> list[str]:
    rows = source.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite~_%' "
        "ESCAPE '~' ORDER BY name"
    )
    return [name for (name,) in rows]


def column_type(source: sqlite3.Connection, table: str, column: str, declared: str) -> str:
    """Choose the PostgreSQL type from the values, because SQLite doesn't enforce its types."""
    name, declared = quote(column), declared.upper()
    where = f"FROM {quote(table)} WHERE {name} IS NOT NULL"
    found = {kind for (kind,) in source.execute(f"SELECT DISTINCT typeof({name}) {where}")}
    if not found:
        return {"INTEGER": "bigint", "REAL": "double precision", "DATE": "date"}.get(
            declared, "text"
        )
    if found == {"integer"}:
        return "bigint"
    if found <= {"integer", "real"}:
        return "double precision"
    if declared == "DATE" and found == {"text"}:
        # date() gives back the same text only for a real date written as YYYY-MM-DD
        not_dates = f"SELECT count(*) {where} AND date({name}) IS NOT {name}"
        if source.execute(not_dates).fetchone() == (0,):
            return "date"
    return "text"


def read_descriptions(folder: Path, table: str) -> dict[str, str]:
    """Read BIRD's column descriptions, which become PostgreSQL comments."""
    paths = [path for path in folder.glob("*.csv") if path.stem.lower() == table.lower()]
    if not paths:
        return {}
    # Most files are UTF-8, a few were saved by Excel in the Windows encoding
    data = paths[0].read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")

    descriptions = {}
    for row in csv.DictReader(text.splitlines(keepends=True)):
        parts = (row.get("column_description"), row.get("value_description"))
        description = ". ".join(" ".join(part.split()) for part in parts if part and part.strip())
        if description:
            descriptions[(row.get("original_column_name") or "").strip().lower()] = description
    return descriptions


def copy_table(
    source: sqlite3.Connection, target: psycopg.Connection, table: str, descriptions: dict[str, str]
) -> int:
    """Create and fill one table in the current schema. Returns the number of rows."""
    columns = source.execute(f"PRAGMA table_info({quote(table)})").fetchall()
    names = [column[1] for column in columns]
    definitions = [
        sql.SQL("{} {}").format(
            sql.Identifier(name), sql.SQL(column_type(source, table, name, declared))
        )
        for _, name, declared, *_ in columns
    ]
    key = [column[1] for column in sorted(columns, key=lambda column: column[5]) if column[5]]
    if key:
        key_names = sql.SQL(", ").join(map(sql.Identifier, key))
        definitions.append(sql.SQL("PRIMARY KEY ({})").format(key_names))
    target.execute(
        sql.SQL("CREATE TABLE {} ({})").format(
            sql.Identifier(table), sql.SQL(", ").join(definitions)
        )
    )

    select = f"SELECT {', '.join(map(quote, names))} FROM {quote(table)}"  # noqa: S608
    with (
        target.cursor() as cursor,
        cursor.copy(sql.SQL("COPY {} FROM STDIN").format(sql.Identifier(table))) as copy,
    ):
        for row in source.execute(select):
            copy.write_row(row)

    for name in names:
        if description := descriptions.get(name.strip().lower()):
            target.execute(
                sql.SQL("COMMENT ON COLUMN {}.{} IS {}").format(
                    sql.Identifier(table), sql.Identifier(name), sql.Literal(description)
                )
            )
    in_sqlite = source.execute(f"SELECT count(*) FROM {quote(table)}").fetchone()[0]  # noqa: S608
    in_postgres = target.execute(
        sql.SQL("SELECT count(*) FROM {}").format(sql.Identifier(table))
    ).fetchone()[0]
    if in_sqlite != in_postgres:
        raise RuntimeError(f"{table}: {in_sqlite} rows in SQLite, {in_postgres} in PostgreSQL")
    return in_postgres


def add_foreign_keys(source: sqlite3.Connection, target: psycopg.Connection, table: str) -> None:
    keys: dict[int, list[tuple]] = {}
    for row in source.execute(f"PRAGMA foreign_key_list({quote(table)})"):
        keys.setdefault(row[0], []).append(row)
    for rows in keys.values():
        rows.sort(key=lambda row: row[1])
        other = rows[0][2]
        columns = sql.SQL(", ").join(sql.Identifier(row[3]) for row in rows)
        # Without column names, the link is to the other table's primary key
        others = [sql.Identifier(row[4]) for row in rows if row[4]]
        other_columns = (
            sql.SQL("({})").format(sql.SQL(", ").join(others)) if others else sql.SQL("")
        )
        # NOT VALID: BIRD has a few rows that point nowhere. The link still tells agents how
        # to join, and the rows stay as they are.
        target.execute(
            sql.SQL("ALTER TABLE {} ADD FOREIGN KEY ({}) REFERENCES {} {} NOT VALID").format(
                sql.Identifier(table), columns, sql.Identifier(other), other_columns
            )
        )


def load(name: str, folder: Path, target: psycopg.Connection) -> dict[str, int]:
    """Replace one sample database in a single transaction. Returns the rows per table."""
    path = folder / f"{name}.sqlite"
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run scripts/download_bird.py first.")
    source = sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True)
    try:
        with target.transaction():
            schema = sql.Identifier(name)
            target.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(schema))
            target.execute(sql.SQL("CREATE SCHEMA {}").format(schema))
            target.execute(sql.SQL("SET LOCAL search_path TO {}").format(schema))
            tables = table_names(source)
            counts = {
                table: copy_table(
                    source, target, table, read_descriptions(folder / "database_description", table)
                )
                for table in tables
            }
            for table in tables:
                add_foreign_keys(source, target, table)
                target.execute(sql.SQL("ANALYZE {}").format(sql.Identifier(table)))
            return counts
    finally:
        source.close()


def main() -> None:
    url = LoaderSettings().demo_admin_url.get_secret_value()
    with psycopg.connect(url, autocommit=True, connect_timeout=10) as target:
        for name in SAMPLES:
            started = time.monotonic()
            counts = load(name, DATABASES / name, target)
            seconds = time.monotonic() - started
            print(f"{name}: {len(counts)} tables, {sum(counts.values()):,} rows, {seconds:.1f} s")


if __name__ == "__main__":
    main()
