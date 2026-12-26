"""Ask one question from the command line and see each step.

uv run python scripts/ask.py superhero "How many superheroes have blue eyes?"
"""

import argparse
import asyncio
import logging
import secrets

from analyst.agents.state import Step
from analyst.config import Settings
from analyst.databases.postgres import SAMPLES, create_reader_pool, sample_databases
from analyst.llm.create import create_model_client
from analyst.runs.runner import Runner
from analyst.storage.database import create_pool

SHOWN_ROWS = 10


async def ask(settings: Settings, database: str, question: str) -> None:
    if not settings.demo_database_url:
        raise SystemExit("DEMO_DATABASE_URL is not set.")
    async with (
        create_pool(settings.app_database_url.get_secret_value()) as pool,
        create_reader_pool(settings.demo_database_url.get_secret_value()) as reader_pool,
    ):
        runner = Runner(pool, create_model_client(settings, pool), sample_databases(reader_pool))
        run_id = await runner.start(secrets.token_hex(16), database, question)
        print(f"Run {run_id}")
        await runner.work(run_id)

        for number, step in enumerate(await runner.store.steps(run_id), 1):
            print(f"\n{number}. {step.agent}: {_outcome(step)} ({step.ms} ms)")
            if step.sql:
                print(f"   {step.sql}")
        run = await runner.store.get(run_id)
        warning = " (may be wrong: the retries ran out)" if run.may_be_wrong else ""
        print(f"\n{run.status} {run.error_code or ''}{warning}")
        if run.result:
            for row in [run.result["columns"], *run.result["rows"][:SHOWN_ROWS]]:
                print("  ", *row, sep=" | ")
        print(f"{run.model_calls} model calls, {run.tokens} tokens, {run.ms / 1000:.1f} s")


def _outcome(step: Step) -> str:
    return ". ".join(part for part in (step.output_summary, step.error) if part)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ask a sample database a question.")
    parser.add_argument("database", choices=SAMPLES)
    parser.add_argument("question")
    arguments = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(ask(Settings(), arguments.database, arguments.question))
