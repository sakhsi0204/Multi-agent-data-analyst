"""SQL writer: turns the question into one query."""

from langgraph.runtime import Runtime
from pydantic import BaseModel

from analyst.agents.schema_linker import describe_size, select
from analyst.agents.state import RunContext, RunState, Step, failed_step
from analyst.databases.base import Table
from analyst.databases.values import ValueMatch
from analyst.llm.model import ModelUnavailable
from analyst.llm.replies import find_sql
from analyst.prompts import sql_writer

NAME = "sql_writer"

MAX_PLAN_LENGTH = 300


class WrittenQuery(BaseModel):
    """The reply is a sentence and a code block, not JSON: in JSON, Gemini sometimes forgot to
    escape a double quote, and the query ended there."""

    # The plan comes first, so the model thinks about the query before writing it
    plan: str
    sql: str

    def __str__(self) -> str:
        return f"{self.plan}\n```sql\n{self.sql}\n```"


def read_reply(text: str) -> WrittenQuery | None:
    sql = find_sql(text)
    plan = " ".join(text.split("```")[0].split())[:MAX_PLAN_LENGTH]
    return None if sql is None else WrittenQuery(plan=plan, sql=sql)


async def write_sql(state: RunState, runtime: Runtime[RunContext]) -> RunState:
    context = runtime.context
    step = state["steps"] + 1
    tables, values = await visible_schema(state, context)
    seen = describe_size(tables)
    if state["failures"]:
        seen += f", attempt {len(state['failures']) + 1}"
    try:
        answer = await context.model.ask_text(
            sql_writer.prompt(
                state["question"],
                tables,
                state["failures"],
                values,
                state.get("clarification"),
                state.get("earlier", ()),
            ),
            context.sample,
            sql_writer.system(context.database.dialect),
            is_valid=lambda text: read_reply(text) is not None,
        )
    except ModelUnavailable as error:
        await context.save_step(step, failed_step(NAME, seen, error))
        raise
    query = read_reply(answer.value)
    await context.save_step(
        step,
        Step(
            NAME,
            seen,
            query.plan,
            query.sql,
            model_calls=answer.calls,
            tokens=answer.tokens,
            ms=answer.ms,
        ),
    )
    return {"steps": step, "plan": query.plan, "sql": query.sql}


async def visible_schema(
    state: RunState, context: RunContext
) -> tuple[tuple[Table, ...], list[ValueMatch]]:
    """What the writer and the clarifier get to see of the database."""
    tables = await context.database.tables()
    linked = state.get("linked")
    if linked is None:
        return tables, []
    values = [ValueMatch(**match) for match in linked["values"]]
    # A retry sees everything: the linker may have left out what the query needs
    if linked["tables"] is None or state["failures"]:
        return tables, values
    tables = select(tables, linked["tables"])
    known = {(table.name, column.name) for table in tables for column in table.columns}
    return tables, [match for match in values if (match.table, match.column) in known]
