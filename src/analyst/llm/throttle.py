"""Keeps the number of model calls below the limits of the free plan."""

import asyncio
import datetime
import time
from collections import deque
from collections.abc import Awaitable, Callable
from zoneinfo import ZoneInfo

from analyst.llm.model import DailyQuotaUsedUp, ModelUnavailable

WINDOW_SECONDS = 60
QUOTA_TIME_ZONE = ZoneInfo("America/Los_Angeles")  # Gemini's day starts at midnight there


def quota_day_start(now: datetime.datetime | None = None) -> datetime.datetime:
    now = (now or datetime.datetime.now(datetime.UTC)).astimezone(QUOTA_TIME_ZONE)
    return now.replace(hour=0, minute=0, second=0, microsecond=0)


class Throttle:
    """Lets a call start only if fewer than the allowed number started in the last 60 seconds.

    max_wait is the longest time to wait for a place: short for a visitor, None (as long as it
    takes) for an evaluation. calls_since tells how many calls were made since a moment, so the
    daily count survives a restart.
    """

    def __init__(
        self,
        per_minute: int,
        per_day: int,
        calls_since: Callable[[datetime.datetime], Awaitable[int]],
        max_wait: float | None = None,
    ) -> None:
        self._per_minute = per_minute
        self._per_day = per_day
        self._calls_since = calls_since
        self._max_wait = max_wait
        self._started: deque[float] = deque()
        self._day: datetime.datetime | None = None
        self._today = 0
        self._lock = asyncio.Lock()  # waiting calls keep their order

    async def wait_for_place(self) -> None:
        deadline = None if self._max_wait is None else time.monotonic() + self._max_wait
        try:
            async with asyncio.timeout(self._max_wait), self._lock:
                await self._take_place(deadline)
        except TimeoutError:
            raise ModelUnavailable("Too many questions at the moment.") from None

    async def _take_place(self, deadline: float | None) -> None:
        while self._started and (wait := self._seconds_until_free()) > 0:
            if deadline is not None and time.monotonic() + wait > deadline:
                raise ModelUnavailable("Too many questions at the moment.")
            await asyncio.sleep(wait)

        # After the wait, because midnight may have passed
        day = quota_day_start()
        if day != self._day:
            self._today = await self._calls_since(day)
            self._day = day
        if self._today >= self._per_day:
            raise DailyQuotaUsedUp(f"All {self._per_day} model calls of today are used.")
        self._today += 1
        self._started.append(time.monotonic())

    def _seconds_until_free(self) -> float:
        now = time.monotonic()
        while self._started and now - self._started[0] >= WINDOW_SECONDS:
            self._started.popleft()
        if len(self._started) < self._per_minute:
            return 0
        return self._started[0] + WINDOW_SECONDS - now
