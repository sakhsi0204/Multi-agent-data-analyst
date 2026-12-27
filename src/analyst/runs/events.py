"""The events of a run, built from what is saved.

Event N of a run is always the same, also after a restart, because events are only ever added at
the end. A browser that reconnects names the last one it got and receives the rest.
"""

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

from analyst.agents import clarifier
from analyst.runs.store import Progress, RunStore

# How long a stream stays silent. A sign of life keeps proxies from closing it, and the database
# is read again in case a signal was missed
SILENCE_SECONDS = 15


@dataclass(frozen=True)
class Event:
    name: str  # step, clarification, done, failed or status
    data: dict[str, Any]
    number: int | None = None  # None for a status, which is only true at the moment


def list_events(progress: Progress) -> list[Event]:
    """Every event so far, numbered from 1."""
    events: list[tuple[str, dict[str, Any]]] = []
    for step in progress.steps:
        data = {
            "agent": step.agent,
            "summary": step.output_summary,
            "sql": step.sql,
            "error": step.error,
            "ms": step.ms,
        }
        events.append(("step", data))
        if step.agent == clarifier.NAME and progress.clarification:
            asked = {name: progress.clarification[name] for name in ("question", "options")}
            events.append(("clarification", asked))
    if progress.status == "done":
        events.append(("done", {}))
    elif progress.status == "failed":
        events.append(("failed", {"code": progress.error_code}))
    return [Event(name, data, number) for number, (name, data) in enumerate(events, 1)]


def is_over(progress: Progress) -> bool:
    return progress.status in ("done", "failed")


async def follow(
    store: RunStore, run_id: str, after: int, is_queued: Callable[[str], bool]
) -> AsyncIterator[Event | None]:
    """Yield the events after the given number until the run is over. None is a sign of life."""
    last_status = None
    with store.changes.watch(run_id) as changed:
        while True:
            # Before reading: a change from now on wakes the loop up again
            changed.clear()
            progress = await store.progress(run_id)
            if progress is None:
                return  # deleted
            events = list_events(progress)
            if after > len(events):
                after = 0  # not a number from this run
            for event in events[after:]:
                yield event
            after = len(events)
            if is_over(progress):
                return
            status = "queued" if is_queued(run_id) else progress.status
            if status != last_status:
                last_status = status
                yield Event("status", {"status": status})
            try:
                async with asyncio.timeout(SILENCE_SECONDS):
                    await changed.wait()
            except TimeoutError:
                yield None
