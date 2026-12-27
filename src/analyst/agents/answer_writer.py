"""Answer writer: explains the result and suggests the columns of a chart."""

from typing import Any

from langgraph.runtime import Runtime
from pydantic import BaseModel

from analyst.agents.charts import TABLE, choose_chart
from analyst.agents.state import (
    RunContext,
    RunState,
    Step,
    counted,
    failed_step,
    shown_result,
)
from analyst.llm.model import InvalidReply, ModelUnavailable
from analyst.prompts import answer_writer
from analyst.prompts.blocks import MAX_VALUE_LENGTH

NAME = "answer_writer"

# One row with this many columns is answered without a model call
MAX_PLAIN_COLUMNS = 3

MAX_ANSWER_LENGTH = 1000

WARNING = "This may be wrong: no attempt passed every check."


class Explanation(BaseModel):
    answer: str
    # Empty when no chart fits
    chart_x: str
    chart_y: str


async def write_answer(state: RunState, runtime: Runtime[RunContext]) -> RunState:
    context = runtime.context
    step = state["steps"] + 1
    gave_up, result = shown_result(state)
    columns, rows = result["columns"], result["rows"]
    seen = f"{counted(len(rows), 'row')}, {counted(len(columns), 'column')}"

    text, chart = plain_answer(result), TABLE
    if not rows or (len(rows) == 1 and len(columns) <= MAX_PLAIN_COLUMNS):
        done = Step(NAME, seen, "Answered without the model")
    else:
        try:
            reply = await context.model.ask(
                answer_writer.SYSTEM,
                answer_writer.prompt(
                    state["question"],
                    result,
                    state.get("clarification"),
                    state.get("earlier", ()),
                ),
                Explanation,
                context.sample,
            )
        except ModelUnavailable as error:
            # The rows are there, so they are shown, only without an explanation
            done = failed_step(NAME, seen, error)
            if not context.interactive and not isinstance(error, InvalidReply):
                await context.save_step(step, done)
                raise
        else:
            text = " ".join(reply.value.answer.split())[:MAX_ANSWER_LENGTH] or text
            chart = choose_chart(columns, rows, reply.value.chart_x, reply.value.chart_y)
            done = Step(
                NAME,
                seen,
                f"Answer and {chart['type']}",
                model_calls=reply.calls,
                tokens=reply.tokens,
                ms=reply.ms,
            )
    await context.save_step(step, done)
    return {"steps": step, "answer": f"{WARNING} {text}" if gave_up else text, "chart": chart}


def plain_answer(result: dict[str, Any]) -> str:
    """An answer from the values and the writer's plan."""
    columns, rows, plan = result["columns"], result["rows"], result["plan"]
    if not rows:
        found = "Nothing in the database matches."
    elif len(rows) == 1 and len(columns) <= MAX_PLAIN_COLUMNS:
        values = [_readable(value) for value in rows[0]]
        if len(values) > 1:
            values = [f"{column}: {text}" for column, text in zip(columns, values, strict=True)]
        found = ", ".join(values) + "."
    else:
        found = f"The result has {counted(len(rows), 'row')}."
    return f"{found} {plan}".strip()


def _readable(value: Any) -> str:
    if isinstance(value, float):
        value = round(value, 4)
    text = "No value" if value is None else str(value)
    return text if len(text) <= MAX_VALUE_LENGTH else text[:MAX_VALUE_LENGTH] + "…"
