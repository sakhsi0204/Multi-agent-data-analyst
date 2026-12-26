"""Model answers in the app database, so the same question to the model is never paid twice."""

import datetime
from dataclasses import dataclass
from typing import Any, Literal

from psycopg.rows import class_row
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

Purpose = Literal["demo", "eval"]


@dataclass(frozen=True)
class CacheKey:
    prompt_hash: str
    model: str
    sample: int  # 0 for visitors, 1-3 for the passes of an evaluation


@dataclass(frozen=True)
class StoredAnswer:
    response: Any
    calls: int
    tokens: int
    ms: int


class AnswerCache:
    def __init__(self, pool: AsyncConnectionPool) -> None:
        self._pool = pool

    async def get(self, key: CacheKey) -> StoredAnswer | None:
        async with (
            self._pool.connection() as connection,
            connection.cursor(row_factory=class_row(StoredAnswer)) as cursor,
        ):
            await cursor.execute(
                "SELECT response, calls, tokens, ms FROM llm_cache"
                " WHERE prompt_hash = %s AND model = %s AND sample = %s",
                [key.prompt_hash, key.model, key.sample],
            )
            return await cursor.fetchone()

    async def put(self, key: CacheKey, answer: StoredAnswer) -> None:
        purpose: Purpose = "eval" if key.sample else "demo"
        async with self._pool.connection() as connection:
            await connection.execute(
                "INSERT INTO llm_cache"
                " (prompt_hash, model, sample, purpose, response, calls, tokens, ms)"
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s)"
                " ON CONFLICT (prompt_hash, model, sample) DO UPDATE SET"
                " response = excluded.response, calls = excluded.calls,"
                " tokens = excluded.tokens, ms = excluded.ms, created_at = now()",
                [
                    key.prompt_hash,
                    key.model,
                    key.sample,
                    purpose,
                    Jsonb(answer.response),
                    answer.calls,
                    answer.tokens,
                    answer.ms,
                ],
            )

    async def calls_since(self, model: str, start: datetime.datetime) -> int:
        async with self._pool.connection() as connection:
            cursor = await connection.execute(
                "SELECT coalesce(sum(calls), 0) FROM llm_cache WHERE model = %s"
                " AND created_at >= %s",
                [model, start],
            )
            return (await cursor.fetchone())[0]
