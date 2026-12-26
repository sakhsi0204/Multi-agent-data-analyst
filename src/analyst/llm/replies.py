"""Finds the query in a plain-text reply."""

import re


def find_sql(reply: str) -> str | None:
    """The last code block that isn't empty: a model may write a draft before its final query."""
    blocks = re.findall(r"```(?:sql|sqlite)?[ \t]*\n(.*?)(?:```|\Z)", reply, re.DOTALL | re.I)
    return next((block.strip() for block in reversed(blocks) if block.strip()), None)
