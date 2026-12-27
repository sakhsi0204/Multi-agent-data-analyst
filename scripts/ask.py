"""Ask one question from the command line and see each step.

uv run python scripts/ask.py superhero "How many superheroes have blue eyes?"
uv run python scripts/ask.py --continue r_...   # a run that waits for an answer, or was stopped
"""

import argparse
import asyncio
import logging
import secrets

from analyst.agents.state import Clarification, Step
from analyst.config import Settings
from analyst.databases.postgres import SAMPLES, create_reader_pool, sample_databases
from analyst.llm.create import create_model_client
from analyst.runs.runner import Runner
from analyst.storage.database import create_pool

SHOWN_ROWS = 10


async def ask(settings: Settings, database: str, question: str, run_id: str | None = None) -> None:
    """Ask a new question, or continue the run with the given ID."""
    if not settings.demo_database_url:
        raise SystemExit("DEMO_DATABASE_URL is not set.")
    async with (
        create_pool(settings.app_database_url.get_secret_value()) as pool,
        create_reader_pool(settings.demo_database_url.get_secret_value()) as reader_pool,
    ):
        runner = Runner(pool, create_model_client(settings, pool), sample_databases(reader_pool))
        if run_id is None:
            run_id = await runner.start(secrets.token_hex(16), database, question)
        elif await runner.store.get(run_id) is None:
            raise SystemExit("There is no run with this ID.")
        print(f"Run {run_id}", flush=True)
        await runner.work(run_id)
        run = await runner.store.get(run_id)
        if run.status == "waiting":
            answer = ask_user(run_id, run.clarification)
            if not await runner.clarify(run_id, answer):
                raise SystemExit("This question has been answered already.")
            await runner.work(run_id)

        for number, step in enumerate(await runner.store.steps(run_id), 1):
            print(f"\n{number}. {step.agent}: {_outcome(step)} ({step.ms} ms)")
            if step.sql:
                print(f"   {step.sql}")
        run = await runner.store.get(run_id)
        warning = " (may be wrong: no attempt passed every check)" if run.may_be_wrong else ""
        print(f"\n{run.status} {run.error_code or ''}{warning}")
        if run.answer:
            print(run.answer)
        if run.result:
            for row in [run.result["columns"], *run.result["rows"][:SHOWN_ROWS]]:
                print("  ", *row, sep=" | ")
        if run.chart and run.chart["type"] != "table":
            print(f"{run.chart['type']} chart: {run.chart['y']} by {run.chart['x']}")
        print(f"{run.model_calls} model calls, {run.tokens} tokens, {run.ms / 1000:.1f} s")


def ask_user(run_id: str, clarification: Clarification) -> str:
    options = clarification["options"]
    print(f"\n{clarification['question']}")
    for number, option in enumerate(options, 1):
        print(f"  {number}. {option}")
    try:
        answer = input("Number or your own answer: ").strip()
    except (EOFError, KeyboardInterrupt):
        answer = ""
    if not answer:
        raise SystemExit(f"\nThe run waits. Continue it with: scripts/ask.py --continue {run_id}")
    chosen = answer.isdecimal() and 1 <= int(answer) <= len(options)
    return options[int(answer) - 1] if chosen else answer


def _outcome(step: Step) -> str:
    return ". ".join(part for part in (step.output_summary, step.error) if part)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask a sample database a question.")
    parser.add_argument("database", choices=SAMPLES, nargs="?")
    parser.add_argument("question", nargs="?")
    parser.add_argument("--continue", dest="run_id", help="go on with a run that waits or stopped")
    arguments = parser.parse_args()
    if bool(arguments.question) == bool(arguments.run_id):
        parser.error("give a database and a question, or --continue with the ID of a run")
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(ask(Settings(), arguments.database, arguments.question, arguments.run_id))
