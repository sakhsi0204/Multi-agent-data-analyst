"""Executor: checks the query and runs it. Plain code, no model call."""

import dataclasses
import time

from langgraph.runtime import Runtime

from analyst.agents.state import RunContext, RunState, Step
from analyst.databases.base import QueryFailed
from analyst.safety.checker import UnsafeQuery

NAME = "executor"


async def execute_sql(state: RunState, runtime: Runtime[RunContext]) -> RunState:
    context = runtime.context
    step = state["steps"] + 1
    started = time.monotonic()
    result = error = summary = None
    sql, unsafe = state["sql"], False
    try:
        result = await context.database.run(sql)
        sql = result.sql  # the query that really ran
        count = len(result.rows)
        summary = f"{count} row{'' if count == 1 else 's'}" + (
            ", cut off" if result.truncated else ""
        )
    except (UnsafeQuery, QueryFailed) as problem:
        error = str(problem)
        unsafe = isinstance(problem, UnsafeQuery)
    ms = round((time.monotonic() - started) * 1000)
    await context.save_step(step, Step(NAME, None, summary, sql, error, ms=ms))
    return {
        "steps": step,
        "result": dataclasses.asdict(result) if result else None,
        "error": error,
        "unsafe": unsafe,
    }
