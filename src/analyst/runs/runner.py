"""Takes a question through the agents and saves how it ended."""

import logging
import traceback
from collections.abc import Mapping
from functools import partial

from psycopg_pool import AsyncConnectionPool

from analyst.agents.graph import build_graph, create_checkpointer
from analyst.agents.state import RunContext, RunState
from analyst.databases.base import Database
from analyst.llm.client import ModelClient
from analyst.llm.model import ModelUnavailable
from analyst.runs.store import RunStore

logger = logging.getLogger(__name__)


class Runner:
    def __init__(
        self, pool: AsyncConnectionPool, model: ModelClient, databases: Mapping[str, Database]
    ) -> None:
        self.store = RunStore(pool)
        self._model = model
        self._databases = databases
        self._graph = build_graph(create_checkpointer(pool))

    async def start(self, session_id: str, database_id: str, question: str) -> str:
        """Save a new run and return its ID. work() then answers it."""
        if database_id not in self._databases:
            raise ValueError("Unknown database")
        return await self.store.create(session_id, database_id, question, self._model.model.name)

    async def work(self, run_id: str) -> None:
        """Answer the question of a run. Every failure ends up in the run, not in an exception."""
        try:
            state = await self._run_graph(run_id)
        except ModelUnavailable:
            await self.store.finish(run_id, "MODEL_UNAVAILABLE")
        except Exception as error:
            # Messages can contain an address or a prompt, so only the type and place are logged
            place = traceback.extract_tb(error.__traceback__)[-1]
            logger.error(
                "Run %s failed: %s in %s:%s",
                run_id,
                type(error).__name__,
                place.filename,
                place.lineno,
            )
            await self.store.finish(run_id, "INTERNAL_ERROR")
        else:
            await self._save_outcome(run_id, state)

    async def _run_graph(self, run_id: str) -> RunState:
        run = await self.store.get(run_id)
        context = RunContext(
            self._databases[run.database_id], self._model, partial(self.store.save_step, run_id)
        )
        return await self._graph.ainvoke(
            {"question": run.question, "steps": 0, "failures": []},
            {"configurable": {"thread_id": run_id}},
            context=context,
            durability="sync",  # the next step starts only after the checkpoint is saved
        )

    async def _save_outcome(self, run_id: str, state: RunState) -> None:
        # A problem that is still there means that the retries ran out
        gave_up = state["problem"] is not None
        shown = state["best"] if gave_up else state["result"]
        if shown is None:
            # The last query is shown to the user, but it never ran or didn't work
            code = "UNSAFE_SQL" if state["unsafe"] else "NO_ANSWER"
            await self.store.finish(run_id, code, state["sql"])
        else:
            result = dict(shown)
            sql = result.pop("sql")
            await self.store.finish(run_id, None, sql, result, may_be_wrong=gave_up)
