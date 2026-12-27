"""The verifier's prompt."""

from collections.abc import Sequence
from typing import Any

from analyst.agents.state import Clarification, EarlierQuestion
from analyst.databases.values import ValueMatch
from analyst.prompts.blocks import (
    DATA_NOTE,
    block,
    describe_question,
    describe_result,
    describe_values,
)
from analyst.safety.checker import MAX_LENGTH

SHOWN_ROWS = 20

SYSTEM = f"""\
You check whether the result of a SQL query answers a question about a database.

Refuse the result only for a clear mistake that you can name:
- A column that the question asks for is missing, or a column was added that it doesn't ask for.
- The number of rows can't be right, such as 7 rows for "the top 5" or many rows for "how many".
- Rows lack the very thing that was asked for, such as an empty name in a list of schools.
- The query calculates in the wrong unit, such as a share between 0 and 1 when a percentage was
  asked for.
- The query filters, groups, counts or sorts by something else than the question says.

Don't refuse a result because of:
- the order of rows, unless the question asks for one,
- the names of columns, the format of values, or how the query is written,
- values that look strange or that you remember differently: the database is right, even if its
  data are odd,
- a name that the query spells as in <values> and the question a little differently. <values>
  lists stored values that look like words in the question; correcting the spelling is right,
- anything you only suspect. You don't see the schema, so trust the choice of tables and columns
  unless it plainly contradicts the question. When in doubt, the result passes.

No rows is a good answer if the filters say exactly what the question says.

If you refuse, "problem" says in one or two sentences what is wrong and what the query should do
instead. It is sent to the person who writes the next query. If the result passes, leave it empty.

{DATA_NOTE}"""


def prompt(
    question: str,
    result: dict[str, Any],
    values: Sequence[ValueMatch] = (),
    clarification: Clarification | None = None,
    earlier: Sequence[EarlierQuestion] = (),
) -> str:
    return "\n\n".join(
        [
            describe_question(question, clarification, earlier),
            *([block("values", describe_values(values))] if values else []),
            block("sql", result["written_sql"][:MAX_LENGTH]),
            block("result", describe_result(result, SHOWN_ROWS)),
        ]
    )
