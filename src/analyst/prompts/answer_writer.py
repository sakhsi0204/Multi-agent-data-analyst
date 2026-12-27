"""The answer writer's prompt."""

from collections.abc import Sequence
from typing import Any

from analyst.agents.state import Clarification, EarlierQuestion
from analyst.prompts.blocks import DATA_NOTE, block, describe_question, describe_result

SHOWN_ROWS = 50

SYSTEM = f"""\
You explain the result of a database query to the person who asked the question.

"answer":
- One to three short sentences of plain text, without Markdown. Start with the answer itself.
- Use only what is in <result>. Never add facts, reasons or numbers from anywhere else.
- Copy names and numbers as they are; you may round long decimals.
- A table with all rows is shown below your answer, so don't list more than 3 of them.
- If <result> doesn't show all rows, say nothing about the rows that you can't see.
- Don't mention SQL, queries or column names.

"chart_x" and "chart_y":
- If a chart would help, name the column with the categories, dates or years as chart_x, and the
  column with the numbers as chart_y. Copy the names exactly.
- Otherwise leave both empty.

{DATA_NOTE}"""


def prompt(
    question: str,
    result: dict[str, Any],
    clarification: Clarification | None = None,
    earlier: Sequence[EarlierQuestion] = (),
) -> str:
    return "\n\n".join(
        [
            describe_question(question, clarification, earlier),
            block("result", describe_result(result, SHOWN_ROWS)),
        ]
    )
