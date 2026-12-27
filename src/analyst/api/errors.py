"""Errors in the problem-details format (RFC 9457), each with a stable code."""

from typing import Any

import psycopg
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from psycopg_pool import PoolTimeout
from pydantic import BaseModel, ConfigDict
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from analyst.databases.base import DatabaseGone
from analyst.logs import log_failure
from analyst.uploads.store import MAX_FILE_BYTES

# code: (HTTP status, text for people)
CODES = {
    "VALIDATION_FAILED": (400, "The request is not valid."),
    "NOT_FOUND": (404, "There is nothing here, or it is not yours."),
    "METHOD_NOT_ALLOWED": (405, "This address doesn't support this method."),
    "NOT_WAITING": (409, "This run isn't waiting for an answer."),
    "NOT_FINISHED": (409, "Only an answered question can be marked as right or wrong."),
    "UPLOAD_GONE": (410, "The uploaded file is no longer available. Upload it again."),
    "TOO_LARGE": (413, "The request is too large."),
    "UNSAFE_SQL": (422, "The query broke a safety rule, so it was not run."),
    "NO_ANSWER": (422, "None of the queries for this question worked."),
    "RATE_LIMITED": (429, "Too many requests from your address. Try again later."),
    "INTERNAL_ERROR": (500, "Something went wrong on our side."),
    "MODEL_UNAVAILABLE": (503, "The language model can't answer at the moment. Try again later."),
    "DATABASE_UNAVAILABLE": (503, "The database can't be reached. Try again in a moment."),
}

MAX_BODY_BYTES = 64 * 1024
UPLOAD_PATH = "/api/v1/databases/upload"

MEDIA_TYPE = "application/problem+json"


class Problem(BaseModel):
    """What every error looks like."""

    model_config = ConfigDict(extra="allow")

    type: str = "about:blank"
    title: str
    status: int
    code: str
    detail: str


class ApiError(Exception):
    """Ends a request with one of the codes. Extra fields are added to the body."""

    def __init__(
        self,
        code: str,
        detail: str | None = None,
        headers: dict[str, str] | None = None,
        **extra: Any,
    ) -> None:
        super().__init__(code)
        self.code, self.detail, self.headers, self.extra = code, detail, headers or {}, extra


def problem(code: str, detail: str | None = None, **extra: Any) -> JSONResponse:
    status, title = CODES[code]
    body = Problem(title=title, status=status, code=code, detail=detail or title, **extra)
    return JSONResponse(body.model_dump(mode="json"), status, media_type=MEDIA_TYPE)


ANY_ERROR = {"default": {"model": Problem, "description": "Any other error, in the same format"}}


def documented(*codes: str) -> dict[int | str, dict[str, Any]]:
    """The errors of an endpoint for the interactive docs."""
    by_status: dict[int | str, list[str]] = {}
    for code in codes:
        by_status.setdefault(CODES[code][0], []).append(code)
    return {
        status: {"model": Problem, "description": ", ".join(names)}
        for status, names in by_status.items()
    }


def add_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error(request: Request, error: ApiError) -> JSONResponse:
        response = problem(error.code, error.detail, **error.extra)
        response.headers.update(error.headers)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        # The rejected input isn't repeated
        errors = [
            {"field": ".".join(map(str, e["loc"][1:])), "message": e["msg"]} for e in error.errors()
        ]
        return problem("VALIDATION_FAILED", errors=errors)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, error: HTTPException) -> JSONResponse:
        by_status = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED", 413: "TOO_LARGE"}
        response = problem(by_status.get(error.status_code, "VALIDATION_FAILED"))
        response.headers.update(error.headers or {})
        return response

    @app.exception_handler(DatabaseGone)
    async def database_gone(request: Request, error: DatabaseGone) -> JSONResponse:
        return problem("NOT_FOUND")

    @app.exception_handler(psycopg.OperationalError)
    @app.exception_handler(PoolTimeout)
    async def no_database(request: Request, error: Exception) -> JSONResponse:
        log_failure(f"{request.method} {request.url.path}", error)
        return problem("DATABASE_UNAVAILABLE")

    app.add_middleware(LimitBody)
    app.add_middleware(CatchBugs)


class LimitBody:
    """Stops reading a body that is too large, also when its length wasn't announced.

    The framework's own limit doesn't answer in this format.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        size, limit = 0, MAX_BODY_BYTES
        if scope.get("path") == UPLOAD_PATH:
            limit += MAX_FILE_BYTES  # the file, and the form around it

        async def counted_receive() -> Message:
            nonlocal size
            message = await receive()
            size += len(message.get("body", b""))
            if size > limit:
                raise HTTPException(413)
            return message

        await self.app(scope, counted_receive, send)


class CatchBugs:
    """Answers with INTERNAL_ERROR when there is a bug.

    The framework's own handler also passes the exception on to the server, which would log its
    message, and that can contain a question or an address.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def watched_send(message: Message) -> None:
            nonlocal started
            started = True
            await send(message)

        try:
            await self.app(scope, receive, watched_send)
        except Exception as error:
            log_failure(f"{scope['method']} {scope['path']}", error)
            if not started:  # otherwise the connection is just closed
                await problem("INTERNAL_ERROR")(scope, receive, send)
