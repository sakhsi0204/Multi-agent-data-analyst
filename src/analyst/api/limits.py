"""Limits per IP address. They are counted in memory, so they start afresh after a restart."""

import ipaddress
import math
import time
from collections import deque
from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, Request

from analyst.api.errors import ApiError

MINUTE, HOUR, DAY = 60, 60 * 60, 24 * 60 * 60

# So that a flood of addresses can't fill the memory. The one unused for longest is forgotten first
MAX_ADDRESSES = 50_000


class RateLimit:
    """Allows a number of uses in any period of the given length, for each address.

    There is no await in here, so requests sent at the same moment are still counted one by one.
    """

    def __init__(
        self, *limits: tuple[int, int], clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._limits = limits  # (uses, seconds)
        self._longest = max(seconds for _, seconds in limits)
        self._most = max(uses for uses, _ in limits)
        self._clock = clock
        # The latest uses of each address. The address used last is at the end
        self._used: dict[str, deque[float]] = {}

    def use(self, address: str) -> int:
        """Count one use and return 0, or return the seconds to wait and count nothing."""
        now = self._clock()
        self._forget(now)
        used = self._used.get(address, deque(maxlen=self._most))
        wait = 0.0
        for uses, seconds in self._limits:
            if len(used) >= uses:
                wait = max(wait, used[-uses] + seconds - now)
        if wait > 0:
            return math.ceil(wait)
        used.append(now)
        self._used.pop(address, None)
        self._used[address] = used
        return 0

    def _forget(self, now: float) -> None:
        while self._used:
            address = next(iter(self._used))
            is_old = self._used[address][-1] + self._longest <= now
            if not is_old and len(self._used) < MAX_ADDRESSES:
                break
            del self._used[address]


def client_address(request: Request) -> str:
    """The address that a request is counted for.

    Each proxy adds the address it was called from at the end of X-Forwarded-For. Everything
    before the entries of our own proxies was sent by the visitor, who can write anything there.
    """
    address = request.client.host if request.client else ""
    if trusted := request.app.state.settings.trusted_proxies:
        forwarded = ",".join(request.headers.getlist("X-Forwarded-For")).split(",")
        if len(forwarded) >= trusted:
            address = forwarded[-trusted].strip() or address
    return _network(address)


def _network(address: str) -> str:
    """An IPv6 visitor usually owns a whole /64 network and could use a new address each time."""
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return address
    if ip.version == 4:
        return str(ip)
    if ip.ipv4_mapped:
        return str(ip.ipv4_mapped)
    return str(ipaddress.ip_network((int(ip), 64), strict=False))


def _spend(limit: RateLimit, address: str, what: str) -> None:
    if wait := limit.use(address):
        raise ApiError(
            "RATE_LIMITED",
            f"Too many {what} from your address. Try again in {_readable(wait)}.",
            headers={"Retry-After": str(wait)},
        )


def _readable(seconds: int) -> str:
    for length, name in ((HOUR, "hour"), (MINUTE, "minute"), (1, "second")):
        if seconds >= length:
            count = math.ceil(seconds / length)
            return f"{count} {name}{'' if count == 1 else 's'}"
    raise ValueError("nothing to wait for")


def question_limit(request: Request) -> Callable[[], None]:
    """Called by the endpoint once the question is valid, so a typing error costs nothing."""
    return lambda: _spend(request.app.state.question_limit, client_address(request), "questions")


def upload_limit(request: Request) -> Callable[[], None]:
    return lambda: _spend(request.app.state.upload_limit, client_address(request), "uploads")


CountQuestion = Annotated[Callable[[], None], Depends(question_limit)]
CountUpload = Annotated[Callable[[], None], Depends(upload_limit)]
