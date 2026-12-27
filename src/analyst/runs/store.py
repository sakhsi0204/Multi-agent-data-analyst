"""Runs and their steps in the app database."""

import secrets
from dataclasses import dataclass
from typing import Any

from psycopg import AsyncConnection
from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from analyst.agents import executor
from analyst.agents.state import Clarification, EarlierQuestion, Step
from analyst.runs.changes import Changes
from analyst.safety.checker import ROW_LIMIT

# How many questions of a conversation a follow-up knows
MAX_EARLIER = 3


@dataclass(frozen=True)
class Run:
    id: str
    session_id: str
    database_id: str
    previous_run_id: str | None
    question: str
    status: str
    clarification: Clarification | None
    final_sql: str | None
    result: dict[str, Any] | None  # columns, rows, truncated
    answer: str | None
    chart: dict[str, str] | None  # type, x, y
    attempts: int
    may_be_wrong: bool
    error_code: str | None
    model: str
    model_calls: int
    tokens: int
    ms: int


@dataclass(frozen=True)
class Progress:
    """What the event stream needs to know. All of it was true at the same moment."""

    status: str
    clarification: Clarification | None
    error_code: str | None
    steps: list[Step]


class RunStore:
    """Every method that changes a run tells its event streams."""

    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool
        self.changes = Changes()

    async def create(
        self,
        session_id: str,
        database_id: str,
        question: str,
        model: str,
        previous_run_id: str | None = None,
    ) -> str:
        run_id = f"r_{secrets.token_hex(16)}"
        async with self._pool.connection() as connection:
            await connection.execute(
                "INSERT INTO runs (id, session_id, database_id, previous_run_id, question, model)"
                " VALUES (%s, %s, %s, %s, %s, %s)",
                [run_id, session_id, database_id, previous_run_id, question, model],
            )
        return run_id

    async def get(self, run_id: str) -> Run | None:
        async with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=class_row(Run)) as cursor,
        ):
            await cursor.execute(
                "SELECT id, session_id, database_id, previous_run_id, question, status,"
                " clarification, final_sql, result, answer, chart, attempts, may_be_wrong,"
                " error_code, model, model_calls, tokens, ms FROM runs WHERE id = %s",
                [run_id],
            )
            return await cursor.fetchone()

    async def belongs_to(self, run_id: str, session_id: str) -> bool:
        """Also False for a run that has expired but isn't deleted yet."""
        async with self._pool.connection() as connection:
            rows = await connection.execute(
                "SELECT 1 FROM runs WHERE id = %s AND session_id = %s"
                " AND created_at > now() - interval '24 hours'",
                [run_id, session_id],
            )
            return await rows.fetchone() is not None

    async def can_be_followed(self, run_id: str, session_id: str, database_id: str) -> bool:
        async with self._pool.connection() as connection:
            rows = await connection.execute(
                "SELECT 1 FROM runs WHERE id = %s AND session_id = %s AND database_id = %s"
                " AND status = 'done' AND created_at > now() - interval '24 hours'",
                [run_id, session_id, database_id],
            )
            return await rows.fetchone() is not None

    async def earlier_questions(self, run: Run) -> list[EarlierQuestion]:
        """The last questions that led to this one, oldest first."""
        async with self._pool.connection() as connection:
            rows = await connection.execute(
                "WITH RECURSIVE chain AS ("
                "  SELECT runs.*, 1 AS distance FROM runs WHERE id = %s"
                "  UNION ALL"
                "  SELECT runs.*, distance + 1 FROM runs JOIN chain"
                "  ON runs.id = chain.previous_run_id AND distance < %s)"
                " SELECT question, clarification, final_sql FROM chain"
                " WHERE created_at > now() - interval '24 hours' ORDER BY distance DESC",
                [run.previous_run_id, MAX_EARLIER],
            )
            # Without the limit that the safety layer added. If the writer copied it, a result
            # that is cut off would look like one that was meant to have this many rows
            return [
                {
                    "question": question,
                    "clarification": clarification,
                    "sql": sql.removesuffix(f" LIMIT {ROW_LIMIT}"),
                }
                for question, clarification, sql in await rows.fetchall()
            ]

    async def save_feedback(self, run_id: str, correct: bool, note: str | None) -> bool:
        """Save the verdict about an answer, or replace it. False if there is no answer.

        Question and query are copied, because feedback is kept longer than the run.
        """
        async with self._pool.connection() as connection:
            saved = await connection.execute(
                "INSERT INTO feedback (run_id, correct, note, question, final_sql)"
                " SELECT id, %s, %s, question, final_sql FROM runs WHERE id = %s"
                " AND status = 'done'"
                " ON CONFLICT (run_id) DO UPDATE SET correct = excluded.correct,"
                " note = excluded.note, created_at = now()",
                [correct, note, run_id],
            )
        return saved.rowcount == 1

    async def progress(self, run_id: str) -> Progress | None:
        async with self._pool.connection() as connection, connection.transaction():
            # Both queries see the same moment, or a step could be counted without its question
            await connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            rows = await connection.execute(
                "SELECT status, clarification, error_code FROM runs WHERE id = %s", [run_id]
            )
            run = await rows.fetchone()
            return run and Progress(*run, await self._steps(connection, run_id))

    async def save_step(self, run_id: str, number: int, step: Step) -> None:
        """Save a step. After a restart the interrupted step runs again and replaces its row."""
        async with self._pool.connection() as connection:
            await connection.execute(
                "INSERT INTO run_steps (run_id, step, agent, input_summary, output_summary, sql,"
                " error, model_calls, tokens, ms) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (run_id, step) DO UPDATE SET agent = excluded.agent,"
                " input_summary = excluded.input_summary, output_summary = excluded.output_summary,"
                " sql = excluded.sql, error = excluded.error, model_calls = excluded.model_calls,"
                " tokens = excluded.tokens, ms = excluded.ms, created_at = now()",
                [
                    run_id,
                    number,
                    step.agent,
                    step.input_summary,
                    step.output_summary,
                    step.sql,
                    step.error,
                    step.model_calls,
                    step.tokens,
                    step.ms,
                ],
            )
        self.changes.notify(run_id)

    async def steps(self, run_id: str) -> list[Step]:
        async with self._pool.connection() as connection:
            return await self._steps(connection, run_id)

    async def _steps(self, connection: AsyncConnection, run_id: str) -> list[Step]:
        async with connection.cursor(row_factory=class_row(Step)) as cursor:
            await cursor.execute(
                "SELECT agent, input_summary, output_summary, sql, error, model_calls, tokens, ms"
                " FROM run_steps WHERE run_id = %s ORDER BY step",
                [run_id],
            )
            return await cursor.fetchall()

    async def running(self) -> list[str]:
        """The runs that a stopped server left behind, oldest first."""
        async with self._pool.connection() as connection:
            rows = await connection.execute(
                "SELECT id FROM runs WHERE status = 'running'"
                " AND created_at > now() - interval '24 hours' ORDER BY created_at, id"
            )
            return [run_id for (run_id,) in await rows.fetchall()]

    async def wait(self, run_id: str, clarification: Clarification) -> None:
        """Pause a running run until its question is answered."""
        async with self._pool.connection() as connection:
            await connection.execute(
                "UPDATE runs SET status = 'waiting', clarification = %s"
                " WHERE id = %s AND status = 'running'",
                [Jsonb(clarification), run_id],
            )
        self.changes.notify(run_id)

    async def answer(self, run_id: str, answer: str) -> bool:
        """Save the user's answer. False if the run isn't waiting, so only one answer counts."""
        async with self._pool.connection() as connection:
            updated = await connection.execute(
                "UPDATE runs SET status = 'running', clarification = clarification || %s"
                " WHERE id = %s AND status = 'waiting'",
                [Jsonb({"answer": answer}), run_id],
            )
        self.changes.notify(run_id)
        return updated.rowcount == 1

    async def finish(
        self,
        run_id: str,
        error_code: str | None = None,
        final_sql: str | None = None,
        result: dict[str, Any] | None = None,
        may_be_wrong: bool = False,
        answer: str | None = None,
        chart: dict[str, str] | None = None,
    ) -> None:
        """End a running run: failed if there is an error code, done otherwise."""
        async with self._pool.connection() as connection:
            await connection.execute(
                "UPDATE runs SET status = %s, error_code = %s, final_sql = %s, result = %s,"
                " may_be_wrong = %s, answer = %s, chart = %s,"
                " (attempts, model_calls, tokens, ms) = ("
                "  SELECT count(*) FILTER (WHERE agent = %s), coalesce(sum(model_calls), 0),"
                "         coalesce(sum(tokens), 0), coalesce(sum(ms), 0)"
                "  FROM run_steps WHERE run_id = runs.id)"
                " WHERE id = %s AND status = 'running'",
                [
                    "failed" if error_code else "done",
                    error_code,
                    final_sql,
                    None if result is None else Jsonb(result),
                    may_be_wrong,
                    answer,
                    None if chart is None else Jsonb(chart),
                    executor.NAME,
                    run_id,
                ],
            )
        self.changes.notify(run_id)
