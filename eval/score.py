"""Execution accuracy, by the same rule as BIRD's scorer.

An answer is right if its rows and those of the correct SQL are the same set: the order and
repeated rows don't matter, but the order of the columns does.
"""

import asyncio
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

from analyst.databases.base import QueryFailed
from analyst.databases.sqlite import SqliteDatabase
from analyst.safety.checker import UnsafeQuery

TIME_LIMIT_SECONDS = 30  # BIRD's


async def correct_rows(path: Path, sql: str) -> frozenset[tuple]:
    """The rows of BIRD's correct SQL. It is trusted, so it runs exactly as BIRD wrote it."""

    def work() -> frozenset[tuple]:
        uri = f"{path.absolute().as_uri()}?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.text_factory = lambda data: data.decode(errors="replace")  # as SqliteDatabase does
            return frozenset(db.execute(sql))

    return await asyncio.to_thread(work)


async def is_correct(database: SqliteDatabase, sql: str, expected: frozenset[tuple]) -> bool:
    """Run a model-written query through the safety layer and compare its rows."""
    try:
        return await database.read_all(
            sql, lambda rows: same_set(rows, expected), TIME_LIMIT_SECONDS
        )
    except (UnsafeQuery, QueryFailed):
        return False


def same_set(rows: Iterable[tuple], expected: frozenset[tuple]) -> bool:
    """set(rows) == expected, but it stops at the first wrong row, so memory can't run out."""
    seen = set()
    for row in rows:
        if row not in expected:
            return False
        seen.add(row)
    return len(seen) == len(expected)
