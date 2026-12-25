"""Health check, used by Docker, Render and people."""

import asyncio
from typing import Literal

from fastapi import APIRouter, Request, Response, status
from pydantic import BaseModel
from starlette.datastructures import State

from analyst.storage.database import is_reachable

CHECK_LIMIT_SECONDS = 3

router = APIRouter(tags=["health"])


class Health(BaseModel):
    status: Literal["ok", "unavailable"]
    database: Literal["up", "down"]


@router.get(
    "/health",
    summary="Health check, including the app database",
    responses={503: {"model": Health, "description": "The app database is not reachable"}},
)
async def health(request: Request, response: Response) -> Health:
    reachable = await database_answers(request.app.state)
    if reachable:
        return Health(status="ok", database="up")
    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return Health(status="unavailable", database="down")


async def database_answers(state: State) -> bool:
    """Ask the database, but never wait longer than the limit.

    Giving up on a frozen database takes psycopg about 10 more seconds. That happens in a
    background task, shared by all checks made meanwhile, so they can't pile up.
    """
    check: asyncio.Task[bool] | None = getattr(state, "database_check", None)
    if check is None or check.done():
        check = state.database_check = asyncio.create_task(is_reachable(state.pool))
    finished, _ = await asyncio.wait({check}, timeout=CHECK_LIMIT_SECONDS)
    return bool(finished) and check.result()
