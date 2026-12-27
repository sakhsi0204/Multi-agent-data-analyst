"""The FastAPI application. Start it with: uvicorn --factory analyst.main:create_app"""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI

from analyst.api import databases, health, runs
from analyst.api.errors import ANY_ERROR, add_error_handlers
from analyst.api.limits import DAY, HOUR, MINUTE, RateLimit
from analyst.config import Settings
from analyst.databases.postgres import create_reader_pool, sample_databases
from analyst.llm.create import create_model_client
from analyst.runs.cleanup import clean_up_regularly
from analyst.runs.runner import Runner
from analyst.runs.store import RunStore
from analyst.storage.database import create_pool
from analyst.uploads.store import UploadStore

logger = logging.getLogger(__name__)


@asynccontextmanager
async def open_state(app: FastAPI, settings: Settings) -> AsyncIterator[None]:
    """Everything the endpoints work with. Nothing here waits, so the app always starts."""
    state = app.state
    state.pool = create_pool(settings.app_database_url.get_secret_value())
    state.store, state.databases, state.runner = RunStore(state.pool), {}, None
    state.uploads = UploadStore(state.pool, settings.upload_dir)
    state.question_limit = RateLimit(
        (settings.questions_per_minute, MINUTE), (settings.questions_per_day, DAY)
    )
    state.upload_limit = RateLimit((settings.uploads_per_hour, HOUR))
    async with AsyncExitStack() as at_exit:
        await state.pool.open(wait=False)
        at_exit.push_async_callback(state.pool.close)
        if settings.demo_database_url:
            reader_pool = create_reader_pool(settings.demo_database_url.get_secret_value())
            await reader_pool.open(wait=False)
            at_exit.push_async_callback(reader_pool.close)
            state.databases = sample_databases(reader_pool)
        if state.databases and settings.gemini_api_key.get_secret_value():
            model = create_model_client(settings, state.pool)
            state.runner = Runner(
                state.pool, model, state.databases, settings.max_active_runs, state.uploads
            )
            state.store = state.runner.store
            at_exit.push_async_callback(state.runner.close)
            state.runner.recover()
        else:
            logger.warning(
                "Questions can't be answered: GEMINI_API_KEY or DEMO_DATABASE_URL is empty"
            )
        cleanup = asyncio.create_task(clean_up_regularly(state.pool, state.uploads))
        at_exit.push_async_callback(_cancel, cleanup)
        yield


async def _cancel(task: asyncio.Task[None]) -> None:
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with open_state(app, settings):
            yield

    app = FastAPI(
        title="Multi-Agent Data Analyst",
        description="Ask a database a question in plain English.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = settings
    add_error_handlers(app)
    for module in (databases, runs, health):
        app.include_router(module.router, prefix="/api/v1", responses=ANY_ERROR)
    return app
