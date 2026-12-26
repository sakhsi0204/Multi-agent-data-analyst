"""Evaluation runs in the app database. A stopped pass finds its finished questions here."""

import secrets
from dataclasses import dataclass, fields

from psycopg import sql
from psycopg.rows import class_row, dict_row
from psycopg_pool import AsyncConnectionPool

DIRTY = "-dirty"  # marks a commit whose code has changes that aren't committed


@dataclass(frozen=True)
class PassKey:
    """What a pass measures. Two passes with a different key are never mixed."""

    setup: str
    dataset_commit: str
    model: str
    thinking_level: str
    sample: int
    git_commit: str


@dataclass(frozen=True)
class Item:
    question_id: int
    first_sql: str | None
    first_correct: bool
    predicted_sql: str | None
    correct: bool
    attempts: int
    unsafe_attempts: int
    model_calls: int
    tokens: int
    ms: int


COLUMNS = [field.name for field in fields(Item)]


class EvalStore:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def open_pass(self, key: PassKey) -> str:
        """Continue the unfinished pass with this key, or start a new one. Returns its ID.

        Uncommitted code can change between two starts, so it always gets a new pass. The
        model's answers still come from the cache.
        """
        values = [getattr(key, field.name) for field in fields(PassKey)]
        async with self._pool.connection() as connection:
            if not key.git_commit.endswith(DIRTY):
                cursor = await connection.execute(
                    "SELECT id FROM eval_runs WHERE (setup, dataset_commit, model, thinking_level,"
                    " sample, git_commit) = (%s, %s, %s, %s, %s, %s) AND finished_at IS NULL"
                    " ORDER BY started_at LIMIT 1",
                    values,
                )
                if row := await cursor.fetchone():
                    return row[0]
            pass_id = f"e_{secrets.token_hex(16)}"
            await connection.execute(
                "INSERT INTO eval_runs (id, setup, dataset_commit, model, thinking_level, sample,"
                " git_commit) VALUES (%s, %s, %s, %s, %s, %s, %s)",
                [pass_id, *values],
            )
            return pass_id

    async def items(self, pass_id: str) -> list[Item]:
        async with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=class_row(Item)) as cursor,
        ):
            await cursor.execute(
                sql.SQL(
                    "SELECT {} FROM eval_items WHERE eval_run_id = %s ORDER BY question_id"
                ).format(sql.SQL(", ").join(map(sql.Identifier, COLUMNS))),
                [pass_id],
            )
            return await cursor.fetchall()

    async def save_item(self, pass_id: str, item: Item) -> None:
        async with self._pool.connection() as connection:
            await connection.execute(
                sql.SQL(
                    "INSERT INTO eval_items (eval_run_id, {}) VALUES (%s, {})"
                    " ON CONFLICT (eval_run_id, question_id) DO NOTHING"
                ).format(
                    sql.SQL(", ").join(map(sql.Identifier, COLUMNS)),
                    sql.SQL(", ").join([sql.Placeholder()] * len(COLUMNS)),
                ),
                [pass_id, *(getattr(item, name) for name in COLUMNS)],
            )

    async def add_limit(self, pass_id: str, reason: str) -> None:
        """Note that the pass had to stop, and why."""
        async with self._pool.connection() as connection:
            await connection.execute(
                "UPDATE eval_runs SET limits_hit = limits_hit || jsonb_build_array("
                "jsonb_build_object('at', now(), 'reason', %s::text)) WHERE id = %s",
                [reason, pass_id],
            )

    async def finish(self, pass_id: str, summary: dict) -> dict:
        """Save the totals of a complete pass. Returns the whole row."""
        async with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=dict_row) as cursor,
        ):
            assignments = sql.SQL(", ").join(
                sql.SQL("{} = {}").format(sql.Identifier(name), sql.Placeholder(name))
                for name in summary
            )
            await cursor.execute(
                sql.SQL(
                    "UPDATE eval_runs SET finished_at = now(), {} WHERE id = %(id)s RETURNING *"
                ).format(assignments),
                {**summary, "id": pass_id},
            )
            return await cursor.fetchone()
