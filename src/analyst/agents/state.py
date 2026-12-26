"""What the agents of one run share."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, TypedDict

from analyst.databases.base import Database
from analyst.llm.client import ModelClient


class Failure(TypedDict):
    """An attempt that was sent back to the SQL writer."""

    sql: str
    reason: str


class RunState(TypedDict, total=False):
    """Saved as a checkpoint after every step. Only plain values, so any version can read it."""

    question: str
    steps: int  # finished steps
    plan: str
    sql: str
    result: dict[str, Any] | None  # of the last query; None if it didn't run
    unsafe: bool  # the safety layer refused the last query
    problem: str | None  # why the last query isn't good enough; None if it is
    failures: list[Failure]  # every query with a problem, oldest first
    # The latest result with rows, or else the latest result: shown if the retries run out
    best: dict[str, Any] | None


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


@dataclass(frozen=True)
class RunContext:
    """What the agents work with. It isn't part of a checkpoint."""

    database: Database
    model: ModelClient
    save_step: Callable[[int, Step], Awaitable[None]]
    sample: int = 0  # see ModelClient.ask
