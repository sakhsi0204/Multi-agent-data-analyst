"""Takes a question through the agents and saves how it ended."""

import asyncio
from collections.abc import AsyncIterator, Coroutine, Mapping
from contextlib import asynccontextmanager
from functools import partial
from typing import Any
from weakref import WeakValueDictionary

from langgraph.types import Command
from psycopg_pool import AsyncConnectionPool

from analyst.agents.clarifier import MAX_ANSWER_LENGTH
from analyst.agents.graph import build_graph, create_checkpointer
from analyst.agents.state import RunContext, RunState, shown_result
from analyst.databases.base import Database, DatabaseGone
from analyst.llm.client import ModelClient
from analyst.llm.model import ModelUnavailable
from analyst.logs import log_failure
from analyst.runs.store import Run, RunStore
from analyst.storage.database import wait_until_reachable
from analyst.uploads.store import UPLOAD_ID, UploadStore

MAX_ACTIVE_RUNS = 3


class Runner:
    def __init__(
        self,
        pool: AsyncConnectionPool,
        model: ModelClient,
        databases: Mapping[str, Database],
        max_active: int = MAX_ACTIVE_RUNS,
        uploads: UploadStore | None = None,
    ) -> None:
        self.store = RunStore(pool)
        self._pool = pool
        self._model = model
        self._databases = databases
        self._uploads = uploads
        self._graph = build_graph(create_checkpointer(pool))
        self._places = asyncio.Semaphore(max_active)
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self._tasks: set[asyncio.Task[None]] = set()
        self._queued: set[str] = set()

    async def start(
        self,
        session_id: str,
        database_id: str,
        question: str,
        previous_run_id: str | None = None,
    ) -> str:
        """Save a new run and return its ID. work() then answers it."""
        if await self.find_database(database_id, session_id) is None:
            raise ValueError("Unknown database")
        if previous_run_id is not None and not await self.store.can_be_followed(
            previous_run_id, session_id, database_id
        ):
            raise ValueError("This run can't be followed up")
        return await self.store.create(
            session_id, database_id, question, self._model.model.name, previous_run_id
        )

    async def find_database(self, database_id: str, session_id: str) -> Database | None:
        """A sample database, or an upload of this session."""
        if sample := self._databases.get(database_id):
            return sample
        return self._uploads and await self._uploads.open(database_id, session_id)

    async def clarify(self, run_id: str, answer: str) -> bool:
        """Save the answer to a clarifying question; work() then goes on with the run.

        Returns False if the run isn't waiting. Of two answers sent together, one gets False.
        """
        answer = " ".join(answer.split())
        if not 1 <= len(answer) <= MAX_ANSWER_LENGTH or "\0" in answer:
            raise ValueError(f"An answer has 1 to {MAX_ANSWER_LENGTH} characters")
        return await self.store.answer(run_id, answer)

    # In the background, for the server

    def submit(self, run_id: str) -> None:
        """Work on a run without waiting for it."""
        self._in_background(self.work(run_id))

    def recover(self) -> None:
        """Continue the runs that were working when the server stopped."""
        self._in_background(self._recover())

    async def close(self) -> None:
        """Stop all work. The runs stay `running`, so the next start continues them."""
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def _in_background(self, work: Coroutine[Any, Any, None]) -> None:
        task = asyncio.create_task(work)
        self._tasks.add(task)  # asyncio itself doesn't keep tasks alive
        task.add_done_callback(self._ended)

    def _ended(self, task: asyncio.Task[None]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and (error := task.exception()):
            log_failure("Background work", error)

    async def _recover(self) -> None:
        await wait_until_reachable(self._pool)
        for run_id in await self.store.running():
            self.submit(run_id)

    # One run

    async def work(self, run_id: str) -> None:
        """Answer the question of a run, or continue where it stopped.

        It ends when the run is finished or waits for the user. Every failure ends up in the run,
        not in an exception.
        """
        # The same run is never worked on twice at once: the second caller finds nothing to do
        async with self._locks.setdefault(run_id, asyncio.Lock()), self._place(run_id):
            run = await self.store.get(run_id)
            if run is None or run.status != "running":
                return
            try:
                state = await self._run_graph(run)
            except DatabaseGone:
                await self.store.finish(run_id, "UPLOAD_GONE")
            except ModelUnavailable:
                await self.store.finish(run_id, "MODEL_UNAVAILABLE")
            except Exception as error:
                log_failure(f"Run {run_id}", error)
                await self.store.finish(run_id, "INTERNAL_ERROR")
            else:
                await self._save_outcome(run_id, state)

    def is_queued(self, run_id: str) -> bool:
        """Whether the run waits because too many others are working."""
        return run_id in self._queued

    @asynccontextmanager
    async def _place(self, run_id: str) -> AsyncIterator[None]:
        if self._places.locked():
            self._queued.add(run_id)
            self.store.changes.notify(run_id)
        try:
            await self._places.acquire()
        finally:
            self._queued.discard(run_id)
            self.store.changes.notify(run_id)
        try:
            yield
        finally:
            self._places.release()

    async def _run_graph(self, run: Run) -> RunState:
        database = await self.find_database(run.database_id, run.session_id)
        if database is None:
            raise DatabaseGone if UPLOAD_ID.fullmatch(run.database_id) else KeyError
        config = {"configurable": {"thread_id": run.id}}
        saved = await self._graph.aget_state(config)
        if saved.created_at is None:
            start = {"question": run.question, "steps": 0, "failures": []}
            if run.previous_run_id and (earlier := await self.store.earlier_questions(run)):
                start["earlier"] = earlier
        elif saved.interrupts and "answer" in (run.clarification or {}):
            start = Command(resume=run.clarification["answer"])
        else:
            # From the last checkpoint. After the last step, only the state is returned
            start = None
        context = RunContext(database, self._model, partial(self.store.save_step, run.id))
        return await self._graph.ainvoke(
            start,
            config,
            context=context,
            durability="sync",  # the next step starts only after the checkpoint is saved
        )

    async def _save_outcome(self, run_id: str, state: RunState) -> None:
        if state.get("__interrupt__"):
            await self.store.wait(run_id, state["clarification"])
            return
        gave_up, shown = shown_result(state)
        if shown is None:
            # The last query is shown to the user, but it never ran or didn't work
            code = "UNSAFE_SQL" if state["failures"][-1]["unsafe"] else "NO_ANSWER"
            await self.store.finish(run_id, code, state["sql"])
        else:
            result = {name: shown[name] for name in ("columns", "rows", "truncated")}
            await self.store.finish(
                run_id, None, shown["sql"], result, gave_up, state["answer"], state["chart"]
            )
