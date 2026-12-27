"""Chooses the chart for a result. Plain code: the model only suggests two columns."""

import re
from collections.abc import Sequence
from typing import Any

MIN_POINTS = 2
MAX_BARS = 30

TABLE = {"type": "table"}

DATE = re.compile(r"[12]\d{3}(-\d{2}(-\d{2}([ T]\d{2}:\d{2}.*)?)?)?")


def choose_chart(
    columns: Sequence[str], rows: Sequence[Sequence[Any]], x: str, y: str
) -> dict[str, str]:
    """A line for dates and years, a bar for 2-30 categories, and the table for the rest."""
    # A name that occurs twice doesn't say which column is meant
    if x == y or columns.count(x) != 1 or columns.count(y) != 1:
        return TABLE
    categories = [row[columns.index(x)] for row in rows]
    numbers = [row[columns.index(y)] for row in rows]
    if len(rows) < MIN_POINTS or None in categories or len(set(categories)) < len(rows):
        return TABLE
    # An empty value leaves a gap, but there must be something to draw
    if not all(n is None or _is_number(n) for n in numbers) or not any(map(_is_number, numbers)):
        return TABLE
    if all(_is_time(x, category) for category in categories):
        return {"type": "line", "x": x, "y": y}
    return {"type": "bar", "x": x, "y": y} if len(rows) <= MAX_BARS else TABLE


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_time(column: str, value: Any) -> bool:
    if isinstance(value, str):
        return DATE.fullmatch(value) is not None
    # 1999 can be a year or a number of points; only the name of the column can tell
    return "year" in column.lower() and isinstance(value, int) and 1000 <= value < 3000
