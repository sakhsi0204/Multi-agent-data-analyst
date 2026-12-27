"""Schema linker: picks the tables and columns that a question needs."""

import dataclasses
from collections.abc import Mapping, Sequence

from langgraph.runtime import Runtime
from pydantic import BaseModel

from analyst.agents.state import LinkedSchema, RunContext, RunState, Step, counted, failed_step
from analyst.databases.base import Table
from analyst.llm.model import InvalidReply, ModelUnavailable
from analyst.prompts import schema_linker

NAME = "schema_linker"

# Smaller schemas are passed on whole, without a model call
MAX_WHOLE_COLUMNS = 40

# A chosen table of this size keeps all its columns. The model is good at choosing tables, but
# sometimes misses a column in them; only in wide tables is leaving columns out worth that risk
MAX_WHOLE_TABLE = 20


class ChosenTable(BaseModel):
    table: str
    columns: list[str]


class Choice(BaseModel):
    tables: list[ChosenTable]


async def link_schema(state: RunState, runtime: Runtime[RunContext]) -> RunState:
    context = runtime.context
    step = state["steps"] + 1
    question = state["question"]
    tables = await context.database.tables()
    values = await context.database.find_values(question)
    size = count_columns(tables)
    seen = f"{describe_size(tables)}, {counted(len(values), 'matching value')}"

    linked: LinkedSchema = {
        "tables": None,
        "values": [dataclasses.asdict(match) for match in values],
    }
    if size <= MAX_WHOLE_COLUMNS:
        await context.save_step(step, Step(NAME, seen, "Small schema, passed on whole"))
        return {"steps": step, "linked": linked}

    try:
        answer = await context.model.ask(
            schema_linker.SYSTEM,
            schema_linker.prompt(question, tables, values, state.get("earlier", ())),
            Choice,
            context.sample,
        )
    except InvalidReply as error:
        # The run can go on with the full schema
        await context.save_step(step, failed_step(NAME, seen, error))
        return {"steps": step, "linked": linked}
    except ModelUnavailable as error:
        await context.save_step(step, failed_step(NAME, seen, error))
        raise

    chosen = select(tables, {choice.table: choice.columns for choice in answer.value.tables})
    if chosen:
        linked["tables"] = {t.name: [column.name for column in t.columns] for t in chosen}
        summary = describe_size(chosen)
    else:
        summary = "No known table chosen, passed on whole"
    cost = {"model_calls": answer.calls, "tokens": answer.tokens, "ms": answer.ms}
    await context.save_step(step, Step(NAME, seen, summary, **cost))
    return {"steps": step, "linked": linked}


def count_columns(tables: Sequence[Table]) -> int:
    return sum(len(table.columns) for table in tables)


def describe_size(tables: Sequence[Table]) -> str:
    columns = counted(count_columns(tables), "column")
    return f"{counted(len(tables), 'table')}, {columns}"


def select(tables: Sequence[Table], chosen: Mapping[str, Sequence[str]]) -> tuple[Table, ...]:
    """The chosen tables: small ones whole, wide ones with the chosen columns and all keys.

    Names that don't exist are ignored. Upper and lower case may differ.
    """
    wanted: dict[str, set[str]] = {}
    for table, columns in chosen.items():
        wanted.setdefault(table.lower(), set()).update(name.lower() for name in columns)
    kept = [table for table in tables if table.name.lower() in wanted]

    links = {
        table.name: tuple(link for link in table.foreign_keys if link.other_table.lower() in wanted)
        for table in kept
    }
    for table in kept:
        if len(table.columns) <= MAX_WHOLE_TABLE:
            wanted[table.name.lower()].update(column.name.lower() for column in table.columns)
        wanted[table.name.lower()].update(name.lower() for name in table.primary_key)
        for link in links[table.name]:
            wanted[table.name.lower()].update(name.lower() for name in link.columns)
            wanted[link.other_table.lower()].update(name.lower() for name in link.other_columns)

    return tuple(
        dataclasses.replace(
            table,
            columns=tuple(c for c in table.columns if c.name.lower() in wanted[table.name.lower()]),
            foreign_keys=links[table.name],
        )
        for table in kept
    )
