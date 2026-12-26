"""Measure setups on BIRD Mini-Dev.

uv run python -m eval.run --setup P --sample 1                  # one pass over all 500 questions
uv run python -m eval.run --setup P,A --sample 1 --questions 20 # a quick look
uv run python -m eval.run --setup all --samples 3               # everything

A pass can be stopped at any time. The same command continues it.
"""

import argparse
import asyncio
import dataclasses
import json
import logging
import statistics
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from analyst.config import Settings
from analyst.databases.sqlite import SqliteDatabase
from analyst.llm.client import ModelClient
from analyst.llm.create import create_model_client
from analyst.llm.model import DailyQuotaUsedUp, ModelUnavailable
from analyst.storage.database import create_pool
from analyst.storage.migrate import migrate
from eval.questions import Question, load_questions, open_database, pick
from eval.score import correct_rows, is_correct
from eval.setups import SETUPS, predict
from eval.store import DIRTY, EvalStore, Item, PassKey
from scripts.download_bird import DATASET_COMMIT

ROOT = Path(__file__).parent.parent
RESULTS = ROOT / "eval" / "results"

SAMPLES = 3
MAX_FAILURES_IN_A_ROW = 3


@dataclass
class Evaluation:
    model: ModelClient
    store: EvalStore
    all_questions: list[Question]
    git_commit: str
    open_database: Callable[[str], SqliteDatabase] = open_database
    results: Path = RESULTS

    def __post_init__(self) -> None:
        self._databases: dict[str, SqliteDatabase] = {}

    async def run_pass(self, setup: str, sample: int, questions: list[Question]) -> bool:
        """Answer the questions that this pass hasn't answered yet. Returns False if it stopped."""
        model = self.model.model
        level = model.settings.get("thinking_level", "")
        key = PassKey(setup, DATASET_COMMIT, model.name, level, sample, self.git_commit)
        pass_id = await self.store.open_pass(key)
        done = {item.question_id for item in await self.store.items(pass_id)}
        todo = [question for question in questions if question.id not in done]
        calls_before = self.model.calls_made
        print(f"{setup}, sample {sample}: {len(questions) - len(todo)} done, {len(todo)} to do")

        stopped = await self._answer(pass_id, setup, sample, todo)
        items = await self.store.items(pass_id)
        chosen = {question.id for question in questions}
        self._report([item for item in items if item.question_id in chosen])
        print(f"  {self.model.calls_made - calls_before} calls to the model in this run")
        if stopped:
            await self.store.add_limit(pass_id, stopped)
            print(f"  Stopped: {stopped} Start the same command again to continue.")
        elif len(items) == len(self.all_questions):
            row = await self.store.finish(pass_id, self._summary(items))
            self._write_results(row, items)
        return not stopped

    async def _answer(
        self, pass_id: str, setup: str, sample: int, questions: list[Question]
    ) -> str | None:
        """Returns the reason if it had to stop."""
        failures = skipped = 0
        for question in questions:
            try:
                item = await self._answer_one(setup, sample, question)
            except DailyQuotaUsedUp as error:
                return str(error)
            except ModelUnavailable as error:
                # Not an answer, so it isn't counted as a wrong one
                failures, skipped = failures + 1, skipped + 1
                if failures == MAX_FAILURES_IN_A_ROW:
                    return str(error)
                continue
            failures = 0
            await self.store.save_item(pass_id, item)
            print(f"  {question.id:>3} {question.database}: {'right' if item.correct else 'wrong'}")
        return f"The model didn't answer {skipped} questions." if skipped else None

    async def _answer_one(self, setup: str, sample: int, question: Question) -> Item:
        if question.database not in self._databases:
            self._databases[question.database] = self.open_database(question.database)
        database = self._databases[question.database]
        prediction = await predict(setup, question, database, self.model, sample)

        expected = await correct_rows(database.path, question.correct_sql)
        verdicts = {
            sql: await is_correct(database, sql, expected)
            for sql in {prediction.first_sql, prediction.sql} - {None}
        }
        return Item(
            question_id=question.id,
            first_sql=prediction.first_sql,
            first_correct=verdicts.get(prediction.first_sql, False),
            predicted_sql=prediction.sql,
            correct=verdicts.get(prediction.sql, False),
            attempts=prediction.attempts,
            unsafe_attempts=prediction.unsafe_attempts,
            model_calls=prediction.model_calls,
            tokens=prediction.tokens,
            ms=prediction.ms,
        )

    def _summary(self, items: list[Item]) -> dict:
        right = {item.question_id for item in items if item.correct}
        return {
            **{
                f"correct_{level}": sum(
                    question.id in right
                    for question in self.all_questions
                    if question.difficulty == level
                )
                for level in ("simple", "moderate", "challenging")
            },
            "median_tokens": round(statistics.median(item.tokens for item in items)),
            "median_calls": statistics.median(item.model_calls for item in items),
            "median_ms": round(statistics.median(item.ms for item in items)),
        }

    def _report(self, items: list[Item]) -> None:
        if not items:
            return
        right = sum(item.correct for item in items)
        summary = self._summary(items)
        print(
            f"  {right} of {len(items)} right ({100 * right / len(items):.1f}%), median"
            f" {summary['median_tokens']} tokens and {summary['median_ms'] / 1000:.1f} s,"
            f" {sum(item.unsafe_attempts for item in items)} unsafe queries"
        )

    def _write_results(self, row: dict, items: list[Item]) -> None:
        self.results.mkdir(parents=True, exist_ok=True)
        path = self.results / f"{row['setup']}_{row['model']}_{row['sample']}.json"
        content = {**row, "items": [dataclasses.asdict(item) for item in items]}
        path.write_text(json.dumps(content, indent=1, default=_json_value) + "\n")
        print(f"  Finished. Results are in {path.name}")


def _json_value(value: object) -> object:
    return value.isoformat() if hasattr(value, "isoformat") else float(value)


def current_commit(root: Path = ROOT) -> str:
    """The commit that is being measured, marked if its code has changes that aren't committed."""

    def git(*arguments: str) -> str:
        command = ["git", "-C", str(root), *arguments]
        return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()  # noqa: S603

    code = ("src", "eval", "scripts", "uv.lock", ":!eval/results")
    changed = git("status", "--porcelain", "--", *code)
    return git("rev-parse", "HEAD") + (DIRTY if changed else "")


async def evaluate(
    settings: Settings, setups: list[str], samples: list[int], count: int | None
) -> None:
    all_questions = load_questions()
    questions = pick(all_questions, count or len(all_questions))
    for name in sorted({question.database for question in questions}):
        open_database(name)  # a missing file is reported now, not after an hour
    async with create_pool(settings.app_database_url.get_secret_value()) as pool:
        # No longest wait: an evaluation has time
        model = create_model_client(settings, pool, max_wait=None)
        evaluation = Evaluation(model, EvalStore(pool), all_questions, current_commit())
        for sample in samples:
            for setup in setups:
                if not await evaluation.run_pass(setup, sample, questions):
                    return


def setup_names(value: str) -> list[str]:
    names = list(SETUPS) if value == "all" else value.split(",")
    if unknown := set(names) - set(SETUPS):
        raise argparse.ArgumentTypeError(
            f"unknown: {', '.join(sorted(unknown))}. Choose from: {', '.join(SETUPS)} or all"
        )
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure setups on BIRD Mini-Dev")
    parser.add_argument("--setup", type=setup_names, required=True, help="such as A, P,A or all")
    which = parser.add_mutually_exclusive_group()
    which.add_argument("--sample", type=int, choices=range(1, SAMPLES + 1), help="one pass")
    which.add_argument("--samples", type=int, choices=range(1, SAMPLES + 1), help="passes 1 to N")
    parser.add_argument("--questions", type=int, help="only N questions, evenly spread")
    arguments = parser.parse_args()
    samples = [arguments.sample or 1]
    if arguments.samples:
        samples = list(range(1, arguments.samples + 1))
    if arguments.questions is not None and arguments.questions < 1:
        parser.error("--questions must be at least 1")

    logging.basicConfig(level=logging.WARNING, format="  %(message)s")
    settings = Settings()
    migrate(settings.app_database_url.get_secret_value())
    try:
        asyncio.run(evaluate(settings, arguments.setup, samples, arguments.questions))
    except KeyboardInterrupt:
        print("  Stopped. Start the same command again to continue.")
    except ModelUnavailable as error:
        raise SystemExit(str(error)) from None


if __name__ == "__main__":
    main()
