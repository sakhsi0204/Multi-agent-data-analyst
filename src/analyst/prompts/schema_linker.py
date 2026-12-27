"""The schema linker's prompt."""

from collections.abc import Sequence

from analyst.agents.state import EarlierQuestion
from analyst.databases.base import Table
from analyst.databases.values import ValueMatch
from analyst.prompts.blocks import (
    DATA_NOTE,
    block,
    describe_links,
    describe_question,
    describe_values,
    quote_name,
    value,
)

# Enough to recognise a column. The SQL writer gets the full text of the chosen ones
MAX_DESCRIPTION_LENGTH = 80

SYSTEM = f"""\
You choose the tables and columns that a SQL query needs to answer a question about a database.

Rules:
- Choose every column that the query returns, filters, groups, sorts or joins by, and every table
  that is needed to join the others.
- If two columns could be meant, choose both. An extra column costs little, but without a missing
  one the question can't be answered.
- Leave out everything that clearly has nothing to do with the question.
- Copy the names exactly, but without the double quotes around them.
- <values> lists stored values that look like words in the question, with their columns. Some
  only look alike.
- {DATA_NOTE}"""


def prompt(
    question: str,
    tables: Sequence[Table],
    values: Sequence[ValueMatch],
    earlier: Sequence[EarlierQuestion] = (),
) -> str:
    schema = "\n\n".join(map(_describe_table, tables))
    blocks = [block("schema", schema)]
    if values:
        blocks.append(block("values", describe_values(values)))
    return "\n\n".join([*blocks, describe_question(question, earlier=earlier)])


def _describe_table(table: Table) -> str:
    lines = [f"Table {quote_name(table.name)}"]
    for column in table.columns:
        line = f"  {quote_name(column.name)}"
        if column.description:
            text = " ".join(column.description.split())
            shorter = text[:MAX_DESCRIPTION_LENGTH]
            line += f": {shorter}{'…' if shorter != text else ''}"
        if column.examples and isinstance(column.examples[0], str):
            line += f" [example: {value(column.examples[0])}]"
        lines.append(line)
    return "\n".join([*lines, *describe_links(table)])
