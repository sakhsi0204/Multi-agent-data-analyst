"""The questions of BIRD Mini-Dev and their databases."""

import json
from dataclasses import dataclass
from pathlib import Path

from analyst.databases.sqlite import SqliteDatabase

DATA = Path(__file__).parent.parent / "data" / "bird"


@dataclass(frozen=True)
class Question:
    id: int
    database: str
    text: str
    hint: str  # BIRD's "evidence"; often empty
    correct_sql: str
    difficulty: str  # simple, moderate or challenging
    bird_prompt: str  # BIRD's own finished prompt

    @property
    def with_hint(self) -> str:
        return f"{self.text}\nHint: {self.hint}" if self.hint else self.text


def load_questions(folder: Path = DATA) -> list[Question]:
    rows, prompts = (
        [json.loads(line) for line in _read(folder / name).splitlines()]
        for name in ("mini_dev_sqlite.jsonl", "bird_prompts.jsonl")
    )
    prompt_by_id = {row["question_id"]: row["prompt"] for row in prompts}
    return [
        Question(
            row["question_id"],
            row["db_id"],
            row["question"],
            row["evidence"],
            row["SQL"],
            row["difficulty"],
            prompt_by_id[row["question_id"]],
        )
        for row in rows
    ]


def _read(path: Path) -> str:
    if not path.exists():
        raise SystemExit(f"{path.name} is missing. Run scripts/download_bird.py first.")
    return path.read_text(encoding="utf-8")


def pick(questions: list[Question], count: int) -> list[Question]:
    """Evenly spread questions, always the same ones, so that every database is covered."""
    count = min(count, len(questions))
    return [questions[i * len(questions) // count] for i in range(count)]


def open_database(name: str, folder: Path = DATA) -> SqliteDatabase:
    home = folder / "databases" / name
    path = home / f"{name}.sqlite"
    if not path.exists():
        raise SystemExit(f"The database {name} is missing. Run scripts/download_bird.py first.")
    return SqliteDatabase(name, path, home / "database_description")
