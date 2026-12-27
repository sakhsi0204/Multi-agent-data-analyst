"""The setups that are compared. Each one turns a question into one final query."""

from dataclasses import dataclass

from analyst.agents.graph import build_graph
from analyst.agents.state import MAX_RETRIES, RunContext, Step, shown_result
from analyst.databases.sqlite import SqliteDatabase
from analyst.llm.client import ModelClient
from analyst.llm.model import InvalidReply
from analyst.llm.replies import find_sql
from analyst.safety.checker import AllowedTables, UnsafeQuery, check
from eval.questions import Question

SETUPS = {
    "P": "BIRD's own prompt, no agents",
    "A": "SQL writer alone",
    "B": "Schema linker and SQL writer",
    "C": "Linker, writer and fix loop",
    "D": "Linker, writer, fix loop and verifier",
    "E": "All agents",
}


@dataclass(frozen=True)
class Prediction:
    first_sql: str | None
    sql: str | None  # the final query; None if the model gave none
    attempts: int
    unsafe_attempts: int
    model_calls: int
    tokens: int
    ms: int


async def predict(
    setup: str, question: Question, database: SqliteDatabase, model: ModelClient, sample: int
) -> Prediction:
    """Raises ModelUnavailable if the model can't be reached; an unusable reply is an answer."""
    if setup == "P":
        return await _bird_prompt(question, database, model, sample)
    return await _agents(question, database, model, sample, setup)


async def _bird_prompt(
    question: Question, database: SqliteDatabase, model: ModelClient, sample: int
) -> Prediction:
    try:
        answer = await model.ask_text(question.bird_prompt, sample)
    except InvalidReply as error:
        return Prediction(None, None, 0, 0, error.calls, error.tokens, error.ms)
    sql = find_sql(answer.value)
    unsafe = sql is not None and await _is_unsafe(database, sql)
    return Prediction(
        sql, sql, int(sql is not None), int(unsafe), answer.calls, answer.tokens, answer.ms
    )


async def _is_unsafe(database: SqliteDatabase, sql: str) -> bool:
    names = [table.name for table in await database.tables()]
    try:
        check(sql, AllowedTables(database.dialect, names), row_limit=None)
    except UnsafeQuery:
        return True
    return False


async def _agents(
    question: Question,
    database: SqliteDatabase,
    model: ModelClient,
    sample: int,
    setup: str,
) -> Prediction:
    graph = build_graph(
        None,  # no checkpoints: a restarted evaluation gets the model's answers from the cache
        with_linker=setup != "A",
        with_clarifier=setup == "E",
        with_verifier=setup in ("D", "E"),
        with_answer=setup == "E",  # it can't change the query, but it costs a call
    )
    max_retries = MAX_RETRIES if setup in ("C", "D", "E") else 0
    steps: dict[int, Step] = {}

    async def save_step(number: int, step: Step) -> None:
        steps[number] = step

    try:
        state = await graph.ainvoke(
            {"question": question.with_hint, "steps": 0, "failures": []},
            context=RunContext(database, model, save_step, sample, max_retries, interactive=False),
        )
    except InvalidReply:
        state = None

    written = [step.sql for step in steps.values() if step.agent == "sql_writer" and step.sql]
    if state is None:
        sql = None
    else:
        # The query as the model wrote it, because the app's row limit doesn't count here
        _, shown = shown_result(state)
        sql = shown["written_sql"] if shown else state["sql"]
    return Prediction(
        first_sql=written[0] if written else None,
        sql=sql,
        attempts=len(written),
        unsafe_attempts=sum(f["unsafe"] for f in state["failures"]) if state else 0,
        model_calls=sum(step.model_calls for step in steps.values()),
        tokens=sum(step.tokens for step in steps.values()),
        ms=sum(step.ms for step in steps.values()),
    )
