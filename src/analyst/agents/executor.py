"""Executor and fixer: checks the query, runs it, and sends failures back to the writer.

Plain code, no model call.
"""

import dataclasses
import time

from langgraph.runtime import Runtime

from analyst.agents.state import RunContext, RunState, Step
from analyst.databases.base import QueryFailed
from analyst.safety.checker import UnsafeQuery

NAME = "executor"

MAX_RETRIES = 3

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
        result = dataclasses.asdict(ran)
        sql = ran.sql  # the query that really ran
        count = len(ran.rows)
        summary = f"{count} row{'' if count == 1 else 's'}" + (", cut off" if ran.truncated else "")
        if not ran.rows and not _had_empty_result(state):
            problem = EMPTY
    ms = round((time.monotonic() - started) * 1000)
    await context.save_step(step, Step(NAME, None, summary, sql, problem, ms=ms))

    failures = state["failures"]
    if problem:
        failures = [*failures, {"sql": state["sql"], "reason": problem}]
    return {
        "steps": step,
        "result": result,
        "unsafe": unsafe,
        "problem": problem,
        "failures": failures,
        "best": _better(state.get("best"), result),
    }


def needs_retry(state: RunState) -> bool:
    return state["problem"] is not None and len(state["failures"]) <= MAX_RETRIES


def _had_empty_result(state: RunState) -> bool:
    return any(failure["reason"] == EMPTY for failure in state["failures"])


def _better(best: dict | None, latest: dict | None) -> dict | None:
    if latest is None or (best and best["rows"] and not latest["rows"]):
        return best
    return latest
