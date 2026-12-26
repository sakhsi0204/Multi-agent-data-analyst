"""How much smaller the schema linker makes the schema, and whether it leaves out too much.

uv run python -m eval.linking --questions 20

It compares with the columns that BIRD's correct SQL uses. Answers come from the same cache as
those of an evaluation, so after a pass of setup B it makes no new calls.
"""

import argparse
import asyncio
import logging
import sqlite3
import statistics
from contextlib import closing
from pathlib import Path

from analyst.agents import schema_linker
from analyst.agents.state import RunContext, Step
from analyst.config import Settings
from analyst.databases.base import Table
from analyst.databases.sqlite import SqliteDatabase
from analyst.llm.client import ModelClient
from analyst.llm.create import create_model_client
from analyst.prompts.blocks import describe_schema
from analyst.storage.database import create_pool
from analyst.storage.migrate import migrate
from eval.questions import Question, load_questions, open_database, pick


def used_columns(path: Path, sql: str) -> set[tuple[str, str]]:
    """The table columns that a query reads, as (table, column) in lower case.

    SQLite itself tells them while it prepares the query. Nothing is run.
    """
    found = set()

    def note(action: int, table: str | None, column: str | None, *_: object) -> int:
        if action == sqlite3.SQLITE_READ and table and column:
            found.add((table.lower(), column.lower()))
        return sqlite3.SQLITE_OK

    with closing(sqlite3.connect(f"{path.absolute().as_uri()}?mode=ro", uri=True)) as db:
        db.set_authorizer(note)
        db.execute(f"EXPLAIN {sql}")
    return found


async def link(
    question: Question,
    tables: tuple[Table, ...],
    database: SqliteDatabase,
    model: ModelClient,
    sample: int,
) -> tuple[Table, ...]:
    async def ignore(number: int, step: Step) -> None:
        pass

    class Runtime:
        context = RunContext(database, model, ignore, sample)

    state = {"question": question.with_hint, "steps": 0, "failures": []}
    linked = (await schema_linker.link_schema(state, Runtime))["linked"]["tables"]
    return tables if linked is None else schema_linker.select(tables, linked)


async def measure(model: ModelClient, questions: list[Question], sample: int) -> None:
    databases = {name: open_database(name) for name in {q.database for q in questions}}
    saved, complete = [], 0
    for question in questions:
        database = databases[question.database]
        tables = await database.tables()
        if schema_linker.count_columns(tables) <= schema_linker.MAX_WHOLE_COLUMNS:
            continue
        linked = await link(question, tables, database, model, sample)
        smaller = 1 - len(describe_schema(linked)) / len(describe_schema(tables))
        kept = {(t.name.lower(), c.name.lower()) for t in linked for c in t.columns}
        missing = used_columns(database.path, question.correct_sql) - kept
        saved.append(smaller)
        complete += not missing
        columns = f"{schema_linker.count_columns(tables)} -> {schema_linker.count_columns(linked)}"
        note = f", missing: {', '.join(map('.'.join, sorted(missing)))}" if missing else ""
        print(f"{question.id:>3} {question.database}: {columns} columns, {smaller:.0%} less{note}")
    if saved:
        print(
            f"{len(saved)} questions on schemas over {schema_linker.MAX_WHOLE_COLUMNS} columns:"
            f" median {statistics.median(saved):.0%} less schema text (smallest {min(saved):.0%});"
            f" {complete} have every column of the correct SQL"
        )


async def main() -> None:
    parser = argparse.ArgumentParser(description="Measure the schema linker on BIRD Mini-Dev")
    parser.add_argument("--questions", type=int, default=20, help="N questions, evenly spread")
    parser.add_argument("--sample", type=int, default=1, choices=(1, 2, 3))
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="  %(message)s")
    settings = Settings()
    await asyncio.to_thread(migrate, settings.app_database_url.get_secret_value())
    async with create_pool(settings.app_database_url.get_secret_value()) as pool:
        model = create_model_client(settings, pool, max_wait=None)
        await measure(model, pick(load_questions(), arguments.questions), arguments.sample)


if __name__ == "__main__":
    asyncio.run(main())
