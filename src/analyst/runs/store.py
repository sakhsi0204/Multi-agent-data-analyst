"""Runs and their steps in the app database."""

import secrets
from dataclasses import dataclass
from typing import Any

from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from analyst.agents import executor
from analyst.agents.state import Step


@dataclass(frozen=True)
class Run:
    id: str
    session_id: str
    database_id: str
    question: str
    status: str
    final_sql: str | None
    result: dict[str, Any] | None  # columns, rows, truncated
    attempts: int
    may_be_wrong: bool
    error_code: str | None
    model: str
    model_calls: int
    tokens: int
    ms: int


class RunStore:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def create(self, session_id: str, database_id: str, question: str, model: str) -> str:
        run_id = f"r_{secrets.token_hex(16)}"
        async with self._pool.connection() as connection:
            await connection.execute(
                "INSERT INTO runs (id, session_id, database_id, question, model)"
                " VALUES (%s, %s, %s, %s, %s)",
                [run_id, session_id, database_id, question, model],
            )
        return run_id

    async def get(self, run_id: str) -> Run | None:
        async with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=class_row(Run)) as cursor,
        ):
            await cursor.execute(
                "SELECT id, session_id, database_id, question, status, final_sql, result, attempts,"
                " may_be_wrong, error_code, model, model_calls, tokens, ms FROM runs WHERE id = %s",
                [run_id],
            )
            return await cursor.fetchone()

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

    async def steps(self, run_id: str) -> list[Step]:
        async with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=class_row(Step)) as cursor,
        ):
            await cursor.execute(
                "SELECT agent, input_summary, output_summary, sql, error, model_calls, tokens, ms"
                " FROM run_steps WHERE run_id = %s ORDER BY step",
                [run_id],
            )
            return await cursor.fetchall()

    async def finish(
        self,
        run_id: str,
        error_code: str | None = None,
        final_sql: str | None = None,
        result: dict[str, Any] | None = None,
        may_be_wrong: bool = False,
    ) -> None:
        """End a running run: failed if there is an error code, done otherwise."""
        async with self._pool.connection() as connection:
            await connection.execute(
                "UPDATE runs SET status = %s, error_code = %s, final_sql = %s, result = %s,"
                " may_be_wrong = %s,"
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
                    executor.NAME,
                    run_id,
                ],
            )
