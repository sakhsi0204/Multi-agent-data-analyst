"""The real app in a process of its own, with a scripted model. The durability tests kill it.

python -m tests.server PORT FOLDER

FOLDER holds shop.sqlite. calls.txt in it lists every call to the model. As long as a file named
after an agent exists there, that agent's calls never end.
"""

import asyncio
import datetime
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI

from analyst import main
from analyst.agents.answer_writer import Explanation
from analyst.agents.clarifier import Clarity
from analyst.agents.sql_writer import WrittenQuery
from analyst.agents.verifier import Verdict
from analyst.databases.sqlite import SqliteDatabase
from analyst.llm.client import ModelClient, inline_schema
from analyst.llm.fake import FakeModel
from analyst.llm.model import ModelUnavailable
from analyst.llm.throttle import Throttle

ASKED = Clarity(clear=False, question="Which city?", options=["Oslo", "Rome"])
CLEAR = Clarity(clear=True, question="", options=[])


# Words in a question that make every query for it fail
BAD_QUERIES = {
    "breaking a rule": "DELETE FROM customer",
    "with a wrong column": "SELECT nme FROM customer",
}


class ScriptedModel(FakeModel):
    """Asks for the city if the question says "a city", and uses the answer in the query."""

    def __init__(self, folder: Path) -> None:
        super().__init__([])
        self._folder = folder

    async def generate(self, request):
        prompt = request.prompt
        if request.schema == inline_schema(Clarity):
            agent, reply = "clarifier", ASKED if "a city" in prompt else CLEAR
        elif request.schema == inline_schema(Verdict):
            agent, reply = "verifier", Verdict(problem="", passes=True)
        elif request.schema == inline_schema(Explanation):
            agent, reply = "answer_writer", Explanation(answer="Done.", chart_x="", chart_y="")
        else:
            city = "Rome" if "Answer: Rome" in prompt else "Oslo"
            sql = f"SELECT name FROM customer WHERE \"City\" = '{city}'"
            sql = next((bad for words, bad in BAD_QUERIES.items() if words in prompt), sql)
            agent, reply = "sql_writer", WrittenQuery(plan="By city.", sql=sql)
        with (self._folder / "calls.txt").open("a") as calls:
            calls.write(f"{agent}\n")
        while (self._folder / agent).exists():
            await asyncio.sleep(0.05)
        if "without a model" in prompt:
            raise ModelUnavailable("down")
        if "with a bug" in prompt:
            raise ZeroDivisionError("secret-detail")
        self._script = iter([reply])
        return await super().generate(request)


async def none_today(start: datetime.datetime) -> int:
    return 0


def scripted_app(folder: Path, patch=setattr) -> FastAPI:
    """The app with settings from the environment."""
    client = ModelClient(ScriptedModel(folder), Throttle(100_000, 100_000, none_today), None)
    shop = SqliteDatabase("shop", folder / "shop.sqlite")
    patch(main, "create_model_client", lambda settings, pool: client)
    patch(main, "sample_databases", lambda pool: {"shop": shop})
    return main.create_app()


if __name__ == "__main__":
    # The time limit is the one in the Dockerfile
    uvicorn.run(
        scripted_app(Path(sys.argv[2])),
        host="127.0.0.1",
        port=int(sys.argv[1]),
        log_level="warning",
        timeout_graceful_shutdown=3,
    )
