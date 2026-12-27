"""What agents can do with a database: read its schema, find values, and run checked queries."""

import asyncio
import datetime
import decimal
import math
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from analyst.databases.values import ValueIndex, ValueMatch
from analyst.safety.checker import ROW_LIMIT, AllowedTables, CheckedQuery, Dialect, check

TIME_LIMIT_SECONDS = 10
SIZE_LIMIT_BYTES = 5 * 1024 * 1024

# Example values come from the first rows of a table, so that huge tables stay fast
EXAMPLE_ROWS = 1000
EXAMPLES = 3


class QueryFailed(Exception):
    """A safe query that didn't work. The message is sent back to the SQL writer."""


class DatabaseGone(Exception):
    """An uploaded database that has expired, or whose file was lost in a restart."""


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    description: str | None = None
    examples: tuple[Any, ...] = ()


@dataclass(frozen=True)
class ForeignKey:
    columns: tuple[str, ...]
    other_table: str
    other_columns: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    name: str
    columns: tuple[Column, ...]
    primary_key: tuple[str, ...] = ()
    foreign_keys: tuple[ForeignKey, ...] = ()


@dataclass(frozen=True)
class Result:
    sql: str  # the query that really ran
    columns: list[str]
    rows: list[list[Any]]  # only values that JSON can hold
    truncated: bool


@dataclass
class Database(ABC):
    id: str
    dialect: Dialect = field(init=False)
    _tables: tuple[Table, ...] | None = field(default=None, init=False, repr=False)
    _values: ValueIndex | None = field(default=None, init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    @property
    @abstractmethod
    def _schema_name(self) -> str: ...

    async def run(self, sql: str) -> Result:
        """Check a model-written query and run it.

        This is the only public way to run SQL, so no query can skip the safety layer.
        Raises UnsafeQuery or QueryFailed, both with a reason for the SQL writer.
        """
        names = [table.name for table in await self.tables()]
        query = check(sql, AllowedTables(self.dialect, names, self._schema_name))
        return await self._execute(query, TIME_LIMIT_SECONDS)

    async def tables(self) -> tuple[Table, ...]:
        """All tables with their columns, keys and example values. Read once, then remembered."""
        async with self._lock:
            if self._tables is None:
                self._tables = await self._read_tables()
            return self._tables

    async def find_values(self, question: str) -> list[ValueMatch]:
        """Find stored values that the question mentions, such as a county or a driver."""
        tables = await self.tables()
        async with self._lock:
            if self._values is None:
                self._values = await self._read_values(tables)
        return self._values.find(question)

    @abstractmethod
    async def _execute(self, query: CheckedQuery, time_limit: float) -> Result: ...

    @abstractmethod
    async def _read_tables(self) -> tuple[Table, ...]: ...

    @abstractmethod
    async def _read_values(self, tables: tuple[Table, ...]) -> ValueIndex: ...


class ResultBuilder:
    """Collects rows until the size limit is reached."""

    def __init__(self, query: CheckedQuery, columns: Iterable[str]) -> None:
        self.query = query
        self.columns = list(columns)
        self.rows: list[list[Any]] = []
        self.size = 0
        self.full = False

    def add(self, row: Sequence[Any]) -> bool:
        """Add a row. Returns False when the result is full."""
        values = [json_value(value) for value in row]
        self.size += sum(len(v.encode()) if isinstance(v, str) else 8 for v in values)
        if self.size > SIZE_LIMIT_BYTES:
            if not self.rows:
                raise QueryFailed("One row of the result is larger than 5 MB.")
            self.full = True
            return False
        self.rows.append(values)
        return True

    def build(self) -> Result:
        cut_by_rows = self.query.row_limit_applied and len(self.rows) >= ROW_LIMIT
        return Result(self.query.sql, self.columns, self.rows, self.full or cut_by_rows)


def json_value(value: Any) -> Any:
    """Turn a database value into one that JSON can hold, and that people can read."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, decimal.Decimal) and value.is_finite():
        value = int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, int):
        return value if abs(value) < 2**63 else str(value)  # checkpoints hold 64-bit numbers
    if isinstance(value, float) and math.isfinite(value):
        return value
    if isinstance(value, datetime.datetime):
        return value.isoformat(sep=" ")
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (bytes, memoryview)):
        return "(binary data)"
    return str(value)  # intervals, NaN, infinity
