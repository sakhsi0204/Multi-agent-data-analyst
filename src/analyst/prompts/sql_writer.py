"""The SQL writer's prompt. Its examples use an invented shop, never a benchmark question."""

from collections.abc import Sequence

from analyst.agents.state import Clarification, EarlierQuestion, Failure
from analyst.databases.base import Table
from analyst.databases.values import ValueMatch
from analyst.prompts.blocks import (
    DATA_NOTE,
    block,
    describe_question,
    describe_schema,
    describe_values,
)
from analyst.safety.checker import MAX_LENGTH, Dialect

MAX_REASON_LENGTH = 500

RULES = """\
You write one {database} query that answers a question about a database.

Rules:
- Write exactly one SELECT statement. It may start with WITH. Nothing can change the data.
- Use only the tables and columns in the schema, and put double quotes around every name.
- Return only the columns the question asks for, in that order.
- Compare with values as they are stored; the examples in the schema show how they are written.
- Leave out empty values (NULL) when they would change a ranking or a calculation.
- Add LIMIT only when the question asks for a number of rows, such as "top 5" or "the highest".
{dialect}
- <values> lists stored values that look like words in the question. When one is meant, write it
  exactly like that, also if the question spells it differently. Some only look alike.
- <attempts> holds your earlier queries for this question, each with the problem that sent it back.
  Write a query that solves the problem, and don't repeat an earlier mistake.
- {data_note}

Reply with one short sentence that says how the query answers the question, then the query:
```sql
SELECT ...
```

Examples, from another database:

{examples}"""

DIALECT_RULES = {
    "postgres": """\
- Dividing two whole numbers drops the decimals, so convert one: CAST(a AS numeric) / b.
- ROUND(x, 2) needs a numeric x.
- ORDER BY x DESC puts empty values first; add NULLS LAST.""",
    "sqlite": """\
- Dividing two whole numbers drops the decimals, so convert one: CAST(a AS REAL) / b.
- Dates are stored as text; use strftime('%Y', d) for the year of a date like 2024-05-31.""",
}

SHOP = {"customer": ("id", "name", "City"), "order": ("id", "customer_id", "total", "paid_on")}

EXAMPLES: dict[Dialect, tuple[tuple[str, str], ...]] = {
    "postgres": (
        (
            "Which 3 customers spent the most?",
            'SELECT c."name" FROM "customer" AS c JOIN "order" AS o ON o."customer_id" = c."id"'
            ' GROUP BY c."id", c."name" ORDER BY SUM(o."total") DESC NULLS LAST LIMIT 3',
        ),
        (
            "What percentage of customers live in Oslo?",
            """SELECT 100.0 * COUNT(*) FILTER (WHERE "City" = 'Oslo') / NULLIF(COUNT(*), 0)"""
            ' FROM "customer"',
        ),
        (
            "How many orders were paid in each year?",
            'SELECT EXTRACT(YEAR FROM "paid_on") AS "year", COUNT(*) AS "orders" FROM "order"'
            ' WHERE "paid_on" IS NOT NULL GROUP BY 1 ORDER BY 1',
        ),
    ),
    "sqlite": (
        (
            "Which 3 customers spent the most?",
            'SELECT c."name" FROM "customer" AS c JOIN "order" AS o ON o."customer_id" = c."id"'
            ' GROUP BY c."id", c."name" ORDER BY SUM(o."total") DESC LIMIT 3',
        ),
        (
            "What percentage of customers live in Oslo?",
            """SELECT 100.0 * SUM(CASE WHEN "City" = 'Oslo' THEN 1 ELSE 0 END) / COUNT(*)"""
            ' FROM "customer"',
        ),
        (
            "How many orders were paid in each year?",
            """SELECT strftime('%Y', "paid_on") AS "year", COUNT(*) AS "orders" FROM "order\""""
            ' WHERE "paid_on" IS NOT NULL GROUP BY 1 ORDER BY 1',
        ),
    ),
}


def system(dialect: Dialect) -> str:
    return RULES.format(
        database={"postgres": "PostgreSQL", "sqlite": "SQLite"}[dialect],
        dialect=DIALECT_RULES[dialect],
        data_note=DATA_NOTE,
        examples="\n\n".join(f"Question: {q}\nSQL: {sql}" for q, sql in EXAMPLES[dialect]),
    )


def prompt(
    question: str,
    tables: Sequence[Table],
    failures: Sequence[Failure] = (),
    values: Sequence[ValueMatch] = (),
    clarification: Clarification | None = None,
    earlier: Sequence[EarlierQuestion] = (),
) -> str:
    # The schema comes first: it stays the same between questions
    blocks = [block("schema", describe_schema(tables))]
    if values:
        blocks.append(block("values", describe_values(values)))
    blocks.append(describe_question(question, clarification, earlier))
    if failures:
        attempts = (
            f"Attempt {number}: {failure['sql'][:MAX_LENGTH]}\n"
            f"Problem: {failure['reason'][:MAX_REASON_LENGTH]}"
            for number, failure in enumerate(failures, 1)
        )
        blocks.append(block("attempts", "\n\n".join(attempts)))
    return "\n\n".join(blocks)
