"""The connection pool for the app database."""

import asyncio
import logging

import psycopg
from psycopg_pool import AsyncConnectionPool, PoolTimeout

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 2


def create_pool(database_url: str) -> AsyncConnectionPool:
    """Create a closed pool. Opening it doesn't wait, so the app starts even without a database."""
    return AsyncConnectionPool(
        database_url,
        min_size=1,
        max_size=5,
        open=False,
        # Replace connections that died, for example after a database restart
        check=AsyncConnectionPool.check_connection,
        kwargs={"connect_timeout": TIMEOUT_SECONDS},
    )


async def is_reachable(pool: AsyncConnectionPool) -> bool:
    try:
        async with asyncio.timeout(TIMEOUT_SECONDS), pool.connection() as connection:
            await connection.execute("SELECT 1")
    except (psycopg.Error, PoolTimeout, TimeoutError) as error:
        # Only the type: the message can contain the host and user name
        logger.warning("App database is not reachable: %s", type(error).__name__)
        return False
    return True
