"""Visitors have no login. A random cookie says which runs are theirs."""

import re
import secrets
from typing import Annotated

from fastapi import Depends, Request, Response

COOKIE = "session"
LIFETIME_SECONDS = 24 * 60 * 60

SESSION_ID = re.compile(r"[0-9a-f]{64}")


def current_session(request: Request) -> str | None:
    value = request.cookies.get(COOKIE, "")
    return value if SESSION_ID.fullmatch(value) else None


def kept_session(request: Request, response: Response) -> str:
    """The visitor's session, or a new one. The cookie then lasts 24 more hours, like the runs."""
    session_id = current_session(request) or secrets.token_hex(32)
    response.set_cookie(
        COOKIE,
        session_id,
        max_age=LIFETIME_SECONDS,
        httponly=True,
        samesite="lax",
        secure=request.app.state.settings.cookie_secure,
    )
    return session_id


CurrentSession = Annotated[str | None, Depends(current_session)]
KeptSession = Annotated[str, Depends(kept_session)]
