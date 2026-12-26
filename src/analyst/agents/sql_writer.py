"""SQL writer: turns the question into one query."""

from langgraph.runtime import Runtime
from pydantic import BaseModel, Field

from analyst.agents.state import RunContext, RunState, Step
from analyst.llm.model import ModelUnavailable
from analyst.prompts import sql_writer

NAME = "sql_writer"


class WrittenQuery(BaseModel):
    # The plan comes first, so the model thinks about the query before writing it
    plan: str = Field(description="One short sentence: how the query answers the question")
    sql: str = Field(description="One SELECT query, without comments or a code fence")


async def write_sql(state: RunState, runtime: Runtime[RunContext]) -> RunState:
    context = runtime.context
    step = state["steps"] + 1
    tables = await context.database.tables()
    seen = f"{len(tables)} tables, {sum(len(table.columns) for table in tables)} columns"
    if state["failures"]:
        seen += f", attempt {len(state['failures']) + 1}"
    try:
        answer = await context.model.ask(
            sql_writer.system(context.database.dialect),
            sql_writer.prompt(state["question"], tables, state["failures"]),
            WrittenQuery,
            context.sample,
        )
    except ModelUnavailable as error:
        await context.save_step(step, Step(NAME, seen, error=str(error)))
        raise
    query = answer.value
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
