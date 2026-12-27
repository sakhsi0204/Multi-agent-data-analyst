"""What the agents of one run share."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, NotRequired, TypedDict

from analyst.databases.base import Database
from analyst.llm.client import ModelClient
from analyst.llm.model import ModelUnavailable

MAX_RETRIES = 3


class Failure(TypedDict):
    """An attempt that was sent back to the SQL writer."""

    sql: str
    reason: str
    unsafe: bool  # refused by the safety layer
    agent: str  # who sent it back


class Clarification(TypedDict):
    question: str
    options: list[str]  # 2 to 4 suggested answers
    answer: NotRequired[str]


class EarlierQuestion(TypedDict):
    """A question that the current one follows up on, and the query that answered it."""

    question: str
    clarification: Clarification | None
    sql: str


class LinkedSchema(TypedDict):
    """What the schema linker found for a question."""

    tables: dict[str, list[str]] | None  # chosen columns by table; None for the full schema
    values: list[dict[str, str]]  # table, column, value


class RunState(TypedDict, total=False):
    """Saved as a checkpoint after every step. Only plain values, so any version can read it."""

    question: str
    earlier: NotRequired[list[EarlierQuestion]]  # oldest first; missing without a follow-up
    steps: int  # finished steps
    linked: LinkedSchema  # missing when there is no schema linker
    clarification: Clarification  # missing when the question is clear
    plan: str
    sql: str
    # Of the last query, None if it didn't run: sql (what ran), written_sql (what the model
    # wrote), plan, columns, rows, truncated
    result: dict[str, Any] | None
    problem: str | None  # why the last query isn't good enough; None if it is
    failures: list[Failure]  # every query with a problem, oldest first
    # The latest result with rows, or else the latest result: shown if the retries run out
    best: dict[str, Any] | None
    answer: str
    chart: dict[str, str]  # type (bar, line or table), and x and y for bar and line


@dataclass(frozen=True)
class Step:
    """One line in the history of a run."""

    agent: str
    input_summary: str | None = None
    output_summary: str | None = None
    sql: str | None = None
    error: str | None = None
    model_calls: int = 0
    tokens: int = 0
    ms: int = 0


def counted(number: int, noun: str) -> str:
    """1 row, 2 rows"""
    return f"{number} {noun}{'' if number == 1 else 's'}"


def failed_step(agent: str, input_summary: str | None, error: ModelUnavailable) -> Step:
    return Step(
        agent,
        input_summary,
        error=str(error),
        model_calls=error.calls,
        tokens=error.tokens,
        ms=error.ms,
    )


@dataclass(frozen=True)
class RunContext:
    """What the agents work with. It isn't part of a checkpoint."""

    database: Database
    model: ModelClient
    save_step: Callable[[int, Step], Awaitable[None]]
    sample: int = 0  # see ModelClient.ask
    max_retries: int = MAX_RETRIES  # fewer only in an evaluation
    # False in an evaluation: nobody can answer a question, and an outage must never be hidden
    interactive: bool = True


def shown_result(state: RunState) -> tuple[bool, dict[str, Any] | None]:
    """Whether no attempt was good enough, and the result to show: None if no query ran."""
    # A problem that is still there at the end was never solved
    gave_up = state["problem"] is not None
    return gave_up, state["best"] if gave_up else state["result"]
