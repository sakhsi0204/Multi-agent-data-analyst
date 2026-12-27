"""Tells event streams that a run has changed."""

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager


class Changes:
    """Only says "look again". What happened is always read from the database, so a missed or
    repeated signal can't lose or double anything."""

    def __init__(self) -> None:
        self._watchers: dict[str, set[asyncio.Event]] = {}

    def notify(self, run_id: str) -> None:
        for watcher in self._watchers.get(run_id, ()):
            watcher.set()

    @contextmanager
    def watch(self, run_id: str) -> Iterator[asyncio.Event]:
        changed = asyncio.Event()
        watchers = self._watchers.setdefault(run_id, set())
        watchers.add(changed)
        try:
            yield changed
        finally:
            watchers.discard(changed)
            if not watchers and self._watchers.get(run_id) is watchers:
                del self._watchers[run_id]
