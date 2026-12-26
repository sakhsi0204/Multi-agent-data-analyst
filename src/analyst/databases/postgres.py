"""The sample databases: one PostgreSQL schema each, opened by a user that can only read."""

from collections import defaultdict
from dataclasses import dataclass, field

import psycopg
from psycopg import sql
from psycopg_pool import AsyncConnectionPool

from analyst.databases.base import (
    EXAMPLE_ROWS,
    EXAMPLES,
    TIME_LIMIT_SECONDS,
    Column,
    Database,
    ForeignKey,
    QueryFailed,
    Result,
    ResultBuilder,
    Table,
    json_value,
)
from analyst.databases.values import MAX_DISTINCT, ValueIndex
from analyst.safety.checker import CheckedQuery, Dialect

# One schema each in the demo database
SAMPLES = ("california_schools", "formula_1", "superhero")

# Error classes that say something about the server, not about the query:
# connection lost, server shutting down, too many connections
SERVER_PROBLEMS = ("08", "57P", "53")


async def _make_read_only(connection: psycopg.AsyncConnection) -> None:
    """The user already has these settings. Setting them again covers a server set up wrongly."""
    await connection.execute("SET default_transaction_read_only = on")
    await connection.execute(f"SET statement_timeout = '{TIME_LIMIT_SECONDS}s'")
    await connection.commit()


def create_reader_pool(database_url: str) -> AsyncConnectionPool:
    """Create a closed pool for the read-only user."""
    return AsyncConnectionPool(
        database_url,
        min_size=1,
        max_size=5,
        open=False,
        configure=_make_read_only,
        check=AsyncConnectionPool.check_connection,
        kwargs={"connect_timeout": 5},
    )


@dataclass
class PostgresDatabase(Database):
    pool: AsyncConnectionPool
    schema: str
    dialect: Dialect = field(default="postgres", init=False)

    @property
    def _schema_name(self) -> str:
        return self.schema

    async def _execute(self, query: CheckedQuery, time_limit: float) -> Result:
        try:
            async with self.pool.connection() as connection, connection.cursor() as cursor:
                await connection.execute(
                    sql.SQL("SET LOCAL statement_timeout = {}").format(int(time_limit * 1000))
                )
                result = None
                # stream() fetches row by row, so a large result never fills the memory
                rows = cursor.stream(query.sql.encode())
                try:
                    async for row in rows:
                        if result is None:
                            names = (column.name for column in cursor.description)
                            result = ResultBuilder(query, names)
                        if not result.add(row):
                            break
                finally:
                    await rows.aclose()
                if result is None:
                    # stream() tells nothing about an empty result, so ask for its columns
                    await cursor.execute(f"SELECT * FROM ({query.sql}) AS q LIMIT 0".encode())  # noqa: S608
                    names = (column.name for column in cursor.description)
                    result = ResultBuilder(query, names)
                return result.build()
        except psycopg.errors.QueryCanceled:
            raise QueryFailed(f"The query took longer than {time_limit:g} seconds.") from None
        except psycopg.Error as error:
            if error.sqlstate is None or error.sqlstate.startswith(SERVER_PROBLEMS):
                raise
            parts = (error.diag.message_primary, error.diag.message_hint)
            raise QueryFailed(" ".join(part for part in parts if part)[:500]) from error

    async def _read_tables(self) -> tuple[Table, ...]:
        async with self.pool.connection() as connection:
            columns = await connection.execute(
                """
                SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod),
                       col_description(c.oid, a.attnum)
                FROM pg_class c JOIN pg_attribute a ON a.attrelid = c.oid
                WHERE c.relnamespace = to_regnamespace(quote_ident(%s))
                  AND c.relkind = 'r' AND a.attnum > 0 AND NOT a.attisdropped
                ORDER BY c.relname COLLATE "C", a.attnum
                """,
                [self.schema],
            )
            by_table: dict[str, list[Column]] = {}
            for table, name, type_, description in await columns.fetchall():
                examples = await self._read_examples(connection, table, name)
                by_table.setdefault(table, []).append(Column(name, type_, description, examples))

            keys = await connection.execute(
                """
                SELECT c.relname, k.contype::text, other.relname,
                       ARRAY(SELECT a.attname::text FROM unnest(k.conkey) WITH ORDINALITY u(n, i)
                             JOIN pg_attribute a ON a.attrelid = k.conrelid AND a.attnum = u.n
                             ORDER BY i),
                       ARRAY(SELECT a.attname::text FROM unnest(k.confkey) WITH ORDINALITY u(n, i)
                             JOIN pg_attribute a ON a.attrelid = k.confrelid AND a.attnum = u.n
                             ORDER BY i)
                FROM pg_constraint k JOIN pg_class c ON c.oid = k.conrelid
                LEFT JOIN pg_class other ON other.oid = k.confrelid
                WHERE c.relnamespace = to_regnamespace(quote_ident(%s)) AND k.contype IN ('p', 'f')
                """,
                [self.schema],
            )
            primary: dict[str, tuple[str, ...]] = {}
            foreign: dict[str, list[ForeignKey]] = defaultdict(list)
            for table, kind, other, names, other_names in await keys.fetchall():
                if kind == "p":
                    primary[table] = tuple(names)
                else:
                    foreign[table].append(ForeignKey(tuple(names), other, tuple(other_names)))
        return tuple(
            Table(
                name,
                tuple(columns),
                primary.get(name, ()),
                tuple(sorted(foreign[name], key=lambda link: link.columns)),
            )
            for name, columns in by_table.items()
        )

    async def _read_examples(
        self, connection: psycopg.AsyncConnection, table: str, column: str
    ) -> tuple:
        rows = await connection.execute(
            sql.SQL(
                "SELECT {column} FROM (SELECT {column} FROM {table} WHERE {column} IS NOT NULL"
                " LIMIT {rows}) AS first GROUP BY 1 ORDER BY count(*) DESC, 1 LIMIT {examples}"
            ).format(
                column=sql.Identifier(column),
                table=sql.Identifier(self.schema, table),
                rows=EXAMPLE_ROWS,
                examples=EXAMPLES,
            )
        )
        return tuple(json_value(value) for (value,) in await rows.fetchall())

    async def _read_values(self, tables: tuple[Table, ...]) -> ValueIndex:
        index = ValueIndex()
        async with self.pool.connection() as connection:
            for table in tables:
                for column in table.columns:
                    if column.type != "text":
                        continue
                    rows = await connection.execute(
                        sql.SQL("SELECT DISTINCT {} FROM {} WHERE {} IS NOT NULL LIMIT {}").format(
                            sql.Identifier(column.name),
                            sql.Identifier(self.schema, table.name),
                            sql.Identifier(column.name),
                            MAX_DISTINCT + 1,
                        )
                    )
                    values = await rows.fetchall()
                    if len(values) <= MAX_DISTINCT:
                        index.add(table.name, column.name, sorted(value for (value,) in values))
        return index


def sample_databases(pool: AsyncConnectionPool) -> dict[str, Database]:
    return {name: PostgresDatabase(name, pool, name) for name in SAMPLES}
