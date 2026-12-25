"""The safety layer: decides whether a model-written query may run.

Model output is untrusted. A query is parsed, every part of it is compared with a list of
allowed syntax, and new SQL is written from the checked tree. The model's own text never
reaches a database.
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

import sqlglot
from sqlglot import exp
from sqlglot.errors import ErrorLevel

from analyst.safety.allowed import KEYWORD_COLUMNS, NAMED_FUNCTIONS, NODES, TYPES

Dialect = Literal["postgres", "sqlite"]

ROW_LIMIT = 1000
MAX_LENGTH = 10_000
SYSTEM_PREFIXES = ("pg_", "sqlite_")

# sqlglot logs queries that it can't parse; the rejection reason already tells the story
logging.getLogger("sqlglot").setLevel(logging.ERROR)


class UnsafeQuery(Exception):
    """A query that must not run. The message is sent back to the SQL writer."""

    def __init__(self, rule: int, reason: str) -> None:
        super().__init__(reason)
        self.rule = rule  # number in the README's safety rules


@dataclass(frozen=True)
class AllowedTables:
    """The tables of the selected database: the only ones a query may read."""

    dialect: Dialect
    names: Iterable[str]
    schema: str = "main"  # SQLite's name for the opened file
    _by_lower_name: dict[str, list[str]] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        by_lower_name: dict[str, list[str]] = {}
        for name in self.names:
            by_lower_name.setdefault(name.lower(), []).append(name)
        object.__setattr__(self, "_by_lower_name", by_lower_name)

    def find(self, name: str) -> str | None:
        """The real name of a table. Upper and lower case may differ if only one table fits."""
        candidates = self._by_lower_name.get(name.lower(), [])
        if name in candidates:
            return name
        return candidates[0] if len(candidates) == 1 else None


@dataclass(frozen=True)
class CheckedQuery:
    """SQL that passed every rule. Only check() creates these, and only these may run."""

    sql: str
    dialect: Dialect
    # True if the result may be cut: the limit was added or lowered here, not by the writer
    row_limit_applied: bool


def check(sql: str, tables: AllowedTables, row_limit: int | None = ROW_LIMIT) -> CheckedQuery:
    """Return a query that is safe to run, or raise UnsafeQuery with the reason."""
    if len(sql) > MAX_LENGTH:
        raise UnsafeQuery(1, f"The query is longer than {MAX_LENGTH:,} characters.")
    if "\0" in sql:
        raise UnsafeQuery(1, "The query contains a zero character.")
    try:
        query = _parse(sql, tables.dialect)
        _check_syntax(query, tables.dialect)
        _resolve_tables(query, tables)
        applied = False
        if row_limit is not None:
            query, applied = _limit_rows(query, row_limit)
        safe_sql = query.sql(tables.dialect, comments=False, unsupported_level=ErrorLevel.RAISE)

        # Check the SQL that will really run, in case writing it changed its meaning
        written = _parse(safe_sql, tables.dialect)
        _check_syntax(written, tables.dialect)
        _resolve_tables(written, tables)
    except UnsafeQuery:
        raise
    except RecursionError:
        raise UnsafeQuery(1, "The query is nested too deeply.") from None
    except Exception as error:
        # Refuse whatever the parser can't handle, also when the parser itself has a bug
        reason = str(error).splitlines()[0][:200] if str(error) else type(error).__name__
        raise UnsafeQuery(1, f"The query can't be parsed: {reason}") from error
    return CheckedQuery(safe_sql, tables.dialect, applied)


def _parse(sql: str, dialect: Dialect) -> exp.Expression:
    statements = [
        statement
        for statement in sqlglot.parse(sql, dialect=dialect)
        if statement is not None and not isinstance(statement, exp.Semicolon)
    ]
    if not statements:
        raise UnsafeQuery(1, "The query is empty.")
    if len(statements) > 1:
        raise UnsafeQuery(2, "Only one statement is allowed.")
    if not isinstance(statements[0], (exp.Select, exp.SetOperation, exp.Subquery)):
        raise UnsafeQuery(2, f"Only SELECT is allowed, not {_describe(statements[0])}.")
    return statements[0]


def _describe(node: exp.Expression) -> str:
    if isinstance(node, (exp.Command, exp.Anonymous)):
        return str(node.this).upper()
    if isinstance(node, exp.Func):
        return node.sql_name()
    return node.key.upper()


def _check_syntax(query: exp.Expression, dialect: Dialect) -> None:
    for node in query.walk():
        if isinstance(node, exp.Anonymous):
            if node.name.lower() not in NAMED_FUNCTIONS[dialect]:
                raise UnsafeQuery(2, f"The function {_describe(node)} is not allowed.")
        elif type(node) not in NODES:
            kind = "The function " if isinstance(node, exp.Func) else ""
            raise UnsafeQuery(2, f"{kind}{_describe(node)} is not allowed.")
        elif isinstance(node, exp.DataType):
            if node.this not in TYPES and not isinstance(node.this, exp.Interval):
                raise UnsafeQuery(2, f"The type {node.sql(dialect)} is not allowed.")
        elif isinstance(node, exp.Identifier) and not node.quoted and node.name.startswith("$"):
            # sqlglot reads SQLite's $1 as a name, but SQLite as a missing value
            raise UnsafeQuery(2, "Write values into the query instead of placeholders.")
        elif isinstance(node, exp.In) and node.args.get("field"):
            # SQLite's "x IN table" reads a table without a FROM
            raise UnsafeQuery(2, "Write IN (SELECT ...) instead of IN with a table name.")
        elif (
            dialect == "postgres"
            and isinstance(node, exp.Column)
            and not node.table
            and isinstance(node.this, exp.Identifier)
            and not node.this.quoted
            and node.name.lower() in KEYWORD_COLUMNS
        ):
            raise UnsafeQuery(2, f"{node.name.upper()} is not allowed; quote it if it is a column.")


def _resolve_tables(query: exp.Expression, tables: AllowedTables) -> None:
    """Check every table, and write it with its schema and its exact name.

    With the schema in place, the database can't find another table with the same name, such as
    a system table.
    """
    # First decide, then change: the names of WITH queries must stay as written until the end
    real_tables = [table for table in query.find_all(exp.Table) if not _is_with_query(table)]
    for table in real_tables:
        written = table.sql(comments=False)
        extras = {key for key, value in table.args.items() if value} - {
            "this", "db", "catalog", "alias", "joins",
        }  # fmt: skip
        if not isinstance(table.this, exp.Identifier) or extras:
            raise UnsafeQuery(3, f"Only plain table names are allowed in FROM, not {written}.")
        in_schema = not table.db or table.db.lower() == tables.schema.lower()
        name = tables.find(table.name) if in_schema and not table.catalog else None
        if name is None or name.lower().startswith(SYSTEM_PREFIXES):
            raise UnsafeQuery(3, f"The table {written} is not in the selected database.")
        if not table.alias:
            # Columns refer to the table by the name that the query used
            table.set("alias", exp.TableAlias(this=table.this.copy()))
        table.set("this", exp.to_identifier(name, quoted=True))
        table.set("db", exp.to_identifier(tables.schema, quoted=True))

    for column in query.find_all(exp.Column):
        if column.args.get("catalog") or column.db.lower() not in ("", tables.schema.lower()):
            raise UnsafeQuery(3, f"The column {column.sql()} is not in the selected database.")
        column.set("db", None)


def _is_with_query(table: exp.Table) -> bool:
    """True if the name refers to a WITH query that is visible at this place.

    A name counts only where the database would see it too. Otherwise a harmless WITH query in
    one place could hide a forbidden table with the same name in another.
    """
    if not isinstance(table.this, exp.Identifier) or table.db or table.catalog:
        return False
    name = table.name.lower()
    if name.startswith(SYSTEM_PREFIXES):
        return False
    node: exp.Expression = table
    inside: exp.Expression | None = None  # the WITH query that contains the table, if any
    while node is not None:
        if isinstance(node, exp.CTE):
            inside = node
        elif isinstance(node, exp.With):
            # Inside a WITH list: the earlier queries, and the query itself if it is recursive
            for query in node.expressions:
                if query is inside:
                    if node.args.get("recursive") and query.alias.lower() == name:
                        return True
                    break
                if query.alias.lower() == name:
                    return True
        elif inside is None or inside.parent.parent is not node:
            with_ = node.args.get("with_")
            if with_ and any(query.alias.lower() == name for query in with_.expressions):
                return True
        node = node.parent
    return False


def _limit_rows(query: exp.Expression, row_limit: int) -> tuple[exp.Expression, bool]:
    """Add a LIMIT, or lower it. Returns the query and whether its limit was changed."""
    limit = query.args.get("limit")
    count = limit and (limit.expression if isinstance(limit, exp.Limit) else limit.args["count"])
    options = limit and limit.args.get("limit_options")
    plain = not (options and (options.args.get("percent") or options.args.get("with_ties")))
    if plain and isinstance(count, exp.Literal) and count.name.isdigit():
        if int(count.name) <= row_limit:
            return query, False
    elif limit and not isinstance(count, exp.Var):
        # The limit is a calculation (LIMIT ALL is a Var): keep it, and put ours around the query
        query = exp.select("*").from_(query.subquery("result"))
    query.set("limit", exp.Limit(expression=exp.Literal.number(row_limit)))
    return query, True
