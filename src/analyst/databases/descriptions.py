"""BIRD's column descriptions: one CSV file per table."""

import csv
from pathlib import Path


def read_descriptions(folder: Path, table: str) -> dict[str, str]:
    """The description of each column of a table, by its name in lower case."""
    paths = [path for path in folder.glob("*.csv") if path.stem.lower() == table.lower()]
    if not paths:
        return {}
    # Most files are UTF-8, a few were saved by Excel in the Windows encoding
    data = paths[0].read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")

    descriptions = {}
    for row in csv.DictReader(text.splitlines(keepends=True)):
        parts = (row.get("column_description"), row.get("value_description"))
        description = ". ".join(" ".join(part.split()) for part in parts if part and part.strip())
        if description:
            descriptions[(row.get("original_column_name") or "").strip().lower()] = description
    return descriptions
