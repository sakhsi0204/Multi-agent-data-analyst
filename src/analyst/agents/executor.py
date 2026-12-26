"""Executor and fixer: checks the query, runs it, and sends failures back to the writer.

Plain code, no model call.
"""

import dataclasses
import time

from langgraph.runtime import Runtime

from analyst.agents.state import RunContext, RunState, Step, counted
from analyst.databases.base import QueryFailed
from analyst.safety.checker import UnsafeQuery

NAME = "executor"

EMPTY = (
    "The query ran but returned no rows. Check how the values are written, the filters and the "
    "joins. If no rows is the right answer, write the same query again."
)


async def execute_sql(state: RunState, runtime: Runtime[RunContext]) -> RunState:
    context = runtime.context
    step = state["steps"] + 1
    started = time.monotonic()
    result = problem = summary = None
    sql, unsafe = state["sql"], False
    try:
        ran = await context.database.run(sql)
    except (UnsafeQuery, QueryFailed) as error:
        problem = str(error)
        unsafe = isinstance(error, UnsafeQuery)
    else:
        result = {**dataclasses.asdict(ran), "written_sql": state["sql"]}
        sql = ran.sql  # the query that really ran
        summary = counted(len(ran.rows), "row") + (", cut off" if ran.truncated else "")
        if not ran.rows and not _had_empty_result(state):
            problem = EMPTY
    ms = round((time.monotonic() - started) * 1000)
    await context.save_step(step, Step(NAME, None, summary, sql, problem, ms=ms))

    failures = state["failures"]
    if problem:
        failures = [*failures, {"sql": state["sql"], "reason": problem, "unsafe": unsafe}]
    return {
        "steps": step,
        "result": result,
        "problem": problem,
        "failures": failures,
        "best": _better(state.get("best"), result),
    }


def needs_retry(state: RunState, max_retries: int) -> bool:
    return state["problem"] is not None and len(state["failures"]) <= max_retries


def _had_empty_result(state: RunState) -> bool:
    return any(failure["reason"] == EMPTY for failure in state["failures"])


def _better(best: dict | None, latest: dict | None) -> dict | None:
    if latest is None or (best and best["rows"] and not latest["rows"]):
        return best
    return latest
