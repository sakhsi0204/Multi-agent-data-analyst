"""The clarifier's prompt."""

from collections.abc import Sequence

from analyst.agents.state import EarlierQuestion
from analyst.databases.base import Table
from analyst.databases.values import ValueMatch
from analyst.prompts.blocks import (
    DATA_NOTE,
    block,
    describe_question,
    describe_schema,
    describe_values,
)

SYSTEM = f"""\
You decide whether a question about a database is clear enough to write one query for it.

The question is unclear only if all of this is true:
- It can be read in two or more ways that lead to different results.
- Neither the schema, nor <values>, nor a hint in the question shows which one is meant.
- No reading is clearly more usual than the others. "The best schools" is unclear if there are
  several kinds of scores; "the tallest players" is clear.

Everything else is clear. In particular, don't ask:
- about misspelled names, the format of the result, rounding or sorting,
- whether empty values, ties or repeated rows count,
- which table or column to use, if the person who asks couldn't know or wouldn't care,
- about something that isn't in the database at all.
When in doubt, the question is clear: people came for an answer, not for a conversation.

If it is unclear, "question" asks in one short sentence what is meant, and "options" holds 2 to 4
short answers to choose from. Each one is a different reading that this database can answer. Use
plain words, never the names of tables or columns.
If it is clear, leave "question" and "options" empty.

{DATA_NOTE}"""


def prompt(
    question: str,
    tables: Sequence[Table],
    values: Sequence[ValueMatch],
    earlier: Sequence[EarlierQuestion] = (),
) -> str:
    blocks = [block("schema", describe_schema(tables))]
    if values:
        blocks.append(block("values", describe_values(values)))
    return "\n\n".join([*blocks, describe_question(question, earlier=earlier)])
