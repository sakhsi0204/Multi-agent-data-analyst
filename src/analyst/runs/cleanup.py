"""Deletes what visitors left behind after 24 hours."""

import asyncio
import logging

from psycopg_pool import AsyncConnectionPool

from analyst.logs import log_failure
from analyst.storage.database import wait_until_reachable
from analyst.uploads.store import UploadStore

logger = logging.getLogger(__name__)

EVERY_SECONDS = 60 * 60

# LangGraph's tables. A checkpoint without a run was saved while its run was being deleted
CHECKPOINT_TABLES = ("checkpoints", "checkpoint_blobs", "checkpoint_writes")


async def clean_up_regularly(pool: AsyncConnectionPool, uploads: UploadStore) -> None:
    """Now and then every hour. A failure is tried again an hour later."""
    await wait_until_reachable(pool)
    while True:
        try:
            await clean_up(pool, uploads)
        except Exception as error:
            log_failure("Cleanup", error)
        await asyncio.sleep(EVERY_SECONDS)


async def clean_up(pool: AsyncConnectionPool, uploads: UploadStore) -> None:
    """Feedback and everything that belongs to the evaluation is kept."""
    files = await uploads.delete_expired()
    async with pool.connection() as connection:
        # The steps go with their run
        runs = await connection.execute(
            "DELETE FROM runs WHERE created_at <= now() - interval '24 hours'"
        )
        for table in CHECKPOINT_TABLES:
            await connection.execute(
                f"DELETE FROM {table} AS c"  # noqa: S608
                " WHERE NOT EXISTS (SELECT 1 FROM runs WHERE runs.id = c.thread_id)"
            )
        answers = await connection.execute(
            "DELETE FROM llm_cache WHERE purpose = 'demo'"
            " AND created_at <= now() - interval '24 hours'"
        )
    logger.info(
        "Cleanup: %s uploads, %s runs, %s cached answers", files, runs.rowcount, answers.rowcount
    )
