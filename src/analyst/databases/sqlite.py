"""SQLite files: uploaded CSVs, and BIRD's databases for the evaluation."""

import asyncio
import sqlite3
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar

from analyst.databases.base import (
    EXAMPLE_ROWS,
    EXAMPLES,
    SIZE_LIMIT_BYTES,
    Column,
    Database,
    ForeignKey,
    QueryFailed,
    Result,
    ResultBuilder,
    Table,
    json_value,
)
from analyst.databases.descriptions import read_descriptions
from analyst.databases.values import MAX_DISTINCT, ValueIndex
from analyst.safety.checker import AllowedTables, CheckedQuery, Dialect, check

T = TypeVar("T")

# What a SELECT needs. Everything else, such as writing or attaching a file, is denied by SQLite.
ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
)


def quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@dataclass
class SqliteDatabase(Database):
    path: Path
    descriptions: Path | None = None  # folder with BIRD's description files
    max_indexed_values: int | None = None  # of all columns together, for the value search
    dialect: Dialect = field(default="sqlite", init=False)

    @property
    def _schema_name(self) -> str:
        return "main"

    def _connect(self) -> sqlite3.Connection:
        # mode=ro: SQLite opens the file read-only, and never creates a missing one
        uri = f"{self.path.absolute().as_uri()}?mode=ro"
        db = sqlite3.connect(uri, uri=True, check_same_thread=False)
        db.text_factory = lambda data: data.decode(errors="replace")
        return db

    async def _execute(self, query: CheckedQuery, time_limit: float) -> Result:
        def build(cursor: sqlite3.Cursor) -> Result:
            result = ResultBuilder(query, (column[0] for column in cursor.description))
            for row in cursor:
                if not result.add(row):
                    break
            return result.build()

        return await self._read_query(query, build, time_limit)

    async def read_all(self, sql: str, use: Callable[[Iterable[tuple]], T], time_limit: float) -> T:
        """For the evaluation: check a model-written query, then hand over its rows one by one.

        The rows are neither limited nor changed. Raises UnsafeQuery or QueryFailed.
        """
        names = [table.name for table in await self.tables()]
        query = check(sql, AllowedTables(self.dialect, names, self._schema_name), row_limit=None)
        return await self._read_query(query, use, time_limit)

    async def _read_query(
        self, query: CheckedQuery, use: Callable[[sqlite3.Cursor], T], time_limit: float
    ) -> T:
        stop = threading.Event()

        def work() -> T:
            with self._guarded(time_limit, stop) as db:
                return use(db.execute(query.sql))

        try:
            return await asyncio.to_thread(work)
        finally:
            stop.set()  # if the caller gave up, the thread must not go on

    @contextmanager
    def _guarded(self, time_limit: float, stop: threading.Event) -> Iterator[sqlite3.Connection]:
        """A connection that can only read, until the time is up."""
        with closing(self._connect()) as db:
            db.execute("PRAGMA query_only = ON")
            db.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, SIZE_LIMIT_BYTES)
            db.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
            db.set_authorizer(
                lambda action, *_: (
                    sqlite3.SQLITE_OK if action in ALLOWED_ACTIONS else sqlite3.SQLITE_DENY
                )
            )
            deadline = time.monotonic() + time_limit
            db.set_progress_handler(lambda: stop.is_set() or time.monotonic() > deadline, 1000)
            try:
                yield db
            except sqlite3.Error as error:
                if getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_INTERRUPT:
                    raise QueryFailed(
                        f"The query took longer than {time_limit:g} seconds."
                    ) from None
                raise QueryFailed(str(error)[:500]) from error

    async def _read(self, read: Callable[[sqlite3.Connection], T]) -> T:
        def work() -> T:
            with closing(self._connect()) as db:
                return read(db)

        return await asyncio.to_thread(work)

    async def _read_tables(self) -> tuple[Table, ...]:
        return await self._read(self._read_tables_now)

    def _read_tables_now(self, db: sqlite3.Connection) -> tuple[Table, ...]:
        names = db.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
            " AND name NOT LIKE 'sqlite~_%' ESCAPE '~' ORDER BY name"
        ).fetchall()
        return tuple(self._read_table(db, name) for (name,) in names)

    def _read_table(self, db: sqlite3.Connection, table: str) -> Table:
        described = read_descriptions(self.descriptions, table) if self.descriptions else {}
        info = db.execute(f"PRAGMA table_info({quote(table)})").fetchall()
        columns = tuple(
            Column(
                name,
                type_.lower(),
                described.get(name.strip().lower()),
                self._read_examples(db, table, name),
            )
            for _, name, type_, *_ in info
        )
        key = tuple(row[1] for row in sorted(info, key=lambda row: row[5]) if row[5])

        links: dict[int, list[tuple]] = {}
        for row in db.execute(f"PRAGMA foreign_key_list({quote(table)})"):
            links.setdefault(row[0], []).append(row)
        foreign_keys = []
        for rows in links.values():
            rows.sort(key=lambda row: row[1])
            other = rows[0][2]
            other_columns = tuple(row[4] for row in rows)
            if None in other_columns:  # the link is to the primary key
                other_info = db.execute(f"PRAGMA table_info({quote(other)})").fetchall()
                other_columns = tuple(
                    row[1] for row in sorted(other_info, key=lambda row: row[5]) if row[5]
                )
            foreign_keys.append(ForeignKey(tuple(row[3] for row in rows), other, other_columns))
        foreign_keys.sort(key=lambda link: link.columns)
        return Table(table, columns, key, tuple(foreign_keys))

    @staticmethod
    def _read_examples(db: sqlite3.Connection, table: str, column: str) -> tuple:
        name = quote(column)
        rows = db.execute(
            f"SELECT {name} FROM (SELECT {name} FROM {quote(table)} WHERE {name} IS NOT NULL"  # noqa: S608
            f" LIMIT {EXAMPLE_ROWS}) GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT {EXAMPLES}"
        )
        return tuple(json_value(value) for (value,) in rows)

    async def _read_values(self, tables: tuple[Table, ...]) -> ValueIndex:
        def read(db: sqlite3.Connection) -> ValueIndex:
            index = ValueIndex()
            left = self.max_indexed_values
            for table in tables:
                for column in table.columns:
                    name = quote(column.name)
                    values = db.execute(
                        f"SELECT DISTINCT {name} FROM {quote(table.name)}"  # noqa: S608
                        f" WHERE typeof({name}) = 'text' LIMIT {MAX_DISTINCT + 1}"
                    ).fetchall()
                    if left is not None:
                        if len(values) > left:
                            continue
                        left -= len(values)
                    if len(values) <= MAX_DISTINCT:
                        index.add(table.name, column.name, sorted(value for (value,) in values))
            return index

        return await self._read(read)
