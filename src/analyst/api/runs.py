"""Asking questions and following their runs."""

import re
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Header, Request, Response, status
from fastapi.responses import StreamingResponse
from fastapi.sse import KEEPALIVE_COMMENT, format_sse_event
from pydantic import AfterValidator, BaseModel, ConfigDict, StrictBool, StringConstraints
from pydantic_core import to_json

from analyst.agents.clarifier import MAX_ANSWER_LENGTH
from analyst.agents.state import Step
from analyst.api.errors import CODES, ApiError, documented
from analyst.api.limits import CountQuestion
from analyst.api.session import CurrentSession, KeptSession
from analyst.runs.events import follow, is_over, list_events
from analyst.runs.runner import Runner
from analyst.runs.store import Run, RunStore

router = APIRouter(tags=["runs"])

MAX_QUESTION_LENGTH = 500
MAX_NOTE_LENGTH = 500
RUN_ID = re.compile(r"r_[0-9a-f]{32}")


def _without_nul(text: str) -> str:
    if "\0" in text:
        raise ValueError("must not contain the character NUL")
    return text


def text(max_length: int) -> Any:
    limits = StringConstraints(strip_whitespace=True, min_length=1, max_length=max_length)
    return Annotated[str, limits, AfterValidator(_without_nul)]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NewQuestion(Body):
    database_id: str
    question: text(MAX_QUESTION_LENGTH)
    previous_run_id: str | None = None  # makes this a follow-up question


class ClarifyingAnswer(Body):
    answer: text(MAX_ANSWER_LENGTH)


class Feedback(Body):
    correct: StrictBool
    note: text(MAX_NOTE_LENGTH) | None = None


class Started(BaseModel):
    run_id: str
    status: Literal["running"] = "running"


class ClarificationInfo(BaseModel):
    question: str
    options: list[str]
    answer: str | None = None


class Attempt(BaseModel):
    """A query that was sent back to the SQL writer, and why."""

    sql: str
    reason: str


class RunInfo(BaseModel):
    run_id: str
    status: Literal["running", "waiting", "done", "failed"]
    database_id: str
    question: str
    clarification: ClarificationInfo | None
    answer: str | None
    sql: str | None
    columns: list[str] | None
    rows: list[list[Any]] | None
    truncated: bool | None
    chart: dict[str, str] | None
    attempts: int
    history: list[Attempt]
    may_be_wrong: bool
    model_calls: int
    tokens: int
    seconds: float


def get_store(request: Request) -> RunStore:
    return request.app.state.store


def get_runner(request: Request) -> Runner:
    if request.app.state.runner is None:
        raise ApiError("MODEL_UNAVAILABLE", "This server has no access to a language model.")
    return request.app.state.runner


Store = Annotated[RunStore, Depends(get_store)]
ActiveRunner = Annotated[Runner, Depends(get_runner)]


async def own_run_id(run_id: str, session: CurrentSession, store: Store) -> str:
    """Whether a run doesn't exist or belongs to someone else looks the same from outside."""
    if session and RUN_ID.fullmatch(run_id) and await store.belongs_to(run_id, session):
        return run_id
    raise ApiError("NOT_FOUND")


OwnRunId = Annotated[str, Depends(own_run_id)]


@router.post(
    "/questions",
    summary="Ask a question",
    status_code=status.HTTP_202_ACCEPTED,
    responses=documented("VALIDATION_FAILED", "TOO_LARGE", "RATE_LIMITED", "MODEL_UNAVAILABLE"),
)
async def ask(
    body: NewQuestion, runner: ActiveRunner, session: KeptSession, count: CountQuestion
) -> Started:
    if await runner.find_database(body.database_id, session) is None:
        unknown = {"field": "database_id", "message": "There is no such database"}
        raise ApiError("VALIDATION_FAILED", errors=[unknown])
    earlier = body.previous_run_id
    if earlier is not None and not (
        RUN_ID.fullmatch(earlier)
        and await runner.store.can_be_followed(earlier, session, body.database_id)
    ):
        message = "Must be an answered question of yours about the same database"
        unusable = {"field": "previous_run_id", "message": message}
        raise ApiError("VALIDATION_FAILED", errors=[unusable])
    count()
    run_id = await runner.start(session, body.database_id, body.question, earlier)
    runner.submit(run_id)
    return Started(run_id=run_id)


@router.get(
    "/runs/{run_id}",
    summary="The result of a question so far",
    responses=documented(
        "NOT_FOUND", "UPLOAD_GONE", "UNSAFE_SQL", "NO_ANSWER", "INTERNAL_ERROR", "MODEL_UNAVAILABLE"
    ),
)
async def get_run(run_id: OwnRunId, store: Store) -> RunInfo:
    """A failed run answers with the error that ended it. Its details are then in `run`."""
    run, steps = await store.get(run_id), await store.steps(run_id)
    if run is None:
        raise ApiError("NOT_FOUND")
    info = _describe(run, steps)
    if run.error_code:
        raise ApiError(run.error_code, run=info.model_dump(mode="json"))
    return info


def _describe(run: Run, steps: list[Step]) -> RunInfo:
    result = run.result or {}

    return RunInfo(
        run_id=run.id,
        status=run.status,
        database_id=run.database_id,
        question=run.question,
        clarification=run.clarification,
        answer=run.answer,
        sql=run.final_sql,
        columns=result.get("columns"),
        rows=result.get("rows"),
        truncated=result.get("truncated"),
        chart=run.chart,
        attempts=sum(step.agent == "executor" for step in steps),
        history=_history(steps),
        may_be_wrong=run.may_be_wrong,
        model_calls=sum(step.model_calls for step in steps),
        tokens=sum(step.tokens for step in steps),
        seconds=round(sum(step.ms for step in steps) / 1000, 1),
    )


def _history(steps: list[Step]) -> list[Attempt]:
    history, written = [], ""
    for step in steps:
        if step.agent == "sql_writer" and step.sql:
            written = step.sql
        # A verifier without a verdict also has an error, but then it has no summary
        refused = step.agent == "verifier" and step.output_summary
        if step.error and (step.agent == "executor" or refused):
            history.append(Attempt(sql=written, reason=step.error))
    return history


@router.post(
    "/runs/{run_id}/clarify",
    summary="Answer the clarifying question",
    status_code=status.HTTP_202_ACCEPTED,
    responses=documented(
        "VALIDATION_FAILED", "NOT_FOUND", "NOT_WAITING", "TOO_LARGE", "MODEL_UNAVAILABLE"
    ),
)
async def clarify(run_id: OwnRunId, body: ClarifyingAnswer, runner: ActiveRunner) -> Started:
    if not await runner.clarify(run_id, body.answer):
        raise ApiError("NOT_WAITING")
    runner.submit(run_id)
    return Started(run_id=run_id)


@router.post(
    "/runs/{run_id}/feedback",
    summary="Mark the answer right or wrong",
    status_code=status.HTTP_204_NO_CONTENT,
    responses=documented("VALIDATION_FAILED", "NOT_FOUND", "NOT_FINISHED", "TOO_LARGE"),
)
async def give_feedback(run_id: OwnRunId, body: Feedback, store: Store) -> None:
    """Sending it again replaces the earlier verdict."""
    if not await store.save_feedback(run_id, body.correct, body.note):
        raise ApiError("NOT_FINISHED")


@router.get(
    "/runs/{run_id}/stream",
    summary="Follow a run live",
    # FastAPI's own event-stream class can't answer with 204, so the events are written here
    response_class=Response,
    responses=documented("NOT_FOUND")
    | {
        200: {"content": {"text/event-stream": {}}, "description": "The events"},
        204: {"description": "The run is over and every event was received"},
    },
)
async def stream(
    run_id: OwnRunId,
    request: Request,
    store: Store,
    last_event_id: Annotated[str | None, Header()] = None,
) -> Response:
    """Events: `step`, `clarification`, `done` and `failed`, numbered from 1, and `status`."""
    after = int(last_event_id) if re.fullmatch(r"\d{1,9}", last_event_id or "") else 0
    progress = await store.progress(run_id)
    if progress and is_over(progress) and after == len(list_events(progress)):
        # Tells a browser to stop reconnecting
        return Response(status_code=status.HTTP_204_NO_CONTENT)

    runner: Runner | None = request.app.state.runner
    is_queued = runner.is_queued if runner else lambda run_id: False

    async def send() -> AsyncIterator[bytes]:
        async for event in follow(store, run_id, after, is_queued):
            if event is None:
                yield KEEPALIVE_COMMENT
                continue
            data = event.data
            if event.name == "failed":
                data = {**data, "detail": CODES[data["code"]][1]}
            number = None if event.number is None else str(event.number)
            yield format_sse_event(data_str=to_json(data).decode(), event=event.name, id=number)

    # X-Accel-Buffering: proxies pass each event on at once
    headers = {"Cache-Control": "no-store", "X-Accel-Buffering": "no"}
    return StreamingResponse(send(), media_type="text/event-stream", headers=headers)
