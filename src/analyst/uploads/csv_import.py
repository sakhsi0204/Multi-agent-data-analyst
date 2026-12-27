"""Turns an uploaded CSV into a SQLite file with one table.

The file is read line by line, twice: first to find the column types, then to copy the values. So
even a table with millions of empty cells needs little memory.
"""

import csv
import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, suppress
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

MAX_COLUMNS = 100
MAX_NAME_LENGTH = 60
DELIMITERS = ",;\t"
SAMPLE_ROWS = 50

# Leading zeros mean that it isn't a number: a postcode like 01234 must stay as it is
INTEGER = re.compile(r"-?(0|[1-9]\d{0,18})", re.ASCII)
REAL = re.compile(r"-?(0|[1-9]\d*)?(\.\d+)?([eE][+-]?\d{1,2})?", re.ASCII)


class BadCsv(Exception):
    """The file can't be used. The message is shown to the person who uploaded it."""


@dataclass(frozen=True)
class ImportedTable:
    name: str
    columns: list[str]
    rows: int


def import_csv(source: Path, target: Path, file_name: str) -> ImportedTable:
    """Create the SQLite file `target`. Raises BadCsv."""
    delimiter = _find_delimiter(source)
    header, rows = _read(source, delimiter)
    columns = _column_names(header)
    types, count = _column_types(rows, len(columns))
    if not count:
        raise BadCsv("The file has no rows below the header.")

    table = _table_name(file_name)
    described = ", ".join(f"{_quote(c)} {t}" for c, t in zip(columns, types, strict=True))
    _, rows = _read(source, delimiter)
    with closing(sqlite3.connect(target)) as db:
        # Nobody else reads the file yet, and a half-written one is deleted
        db.execute("PRAGMA journal_mode = OFF")
        db.execute("PRAGMA synchronous = OFF")
        db.execute(f"CREATE TABLE {_quote(table)} ({described})")
        places = ", ".join("?" * len(columns))
        convert = [{"INTEGER": int, "REAL": float, "TEXT": str}[type_] for type_ in types]
        db.executemany(
            f"INSERT INTO {_quote(table)} VALUES ({places})",  # noqa: S608
            (
                [to(cell) if cell else None for to, cell in zip(convert, row, strict=True)]
                for row in rows
            ),
        )
        db.commit()
    return ImportedTable(table, columns, count)


def _lines(source: Path) -> Iterator[str]:
    try:
        with source.open(encoding="utf-8-sig", newline="") as file:
            for line in file:
                if "\0" in line:
                    raise BadCsv("The file isn't plain text.")
                yield line
    except UnicodeDecodeError:
        raise BadCsv("The file isn't UTF-8. Save it as “CSV UTF-8” and try again.") from None


def _parse(source: Path, delimiter: str) -> Iterator[tuple[int, list[str]]]:
    """The rows with their line numbers. Empty lines are skipped."""
    # strict: otherwise a quote that is never closed would swallow the rest of the file
    reader = csv.reader(_lines(source), delimiter=delimiter, strict=True)
    try:
        for row in reader:
            if row and (len(row) > 1 or row[0].strip()):
                yield reader.line_num, [cell.strip() for cell in row]
    except csv.Error as error:
        raise BadCsv(f"Line {reader.line_num} can't be read: {error}.") from None


def _find_delimiter(source: Path) -> str:
    """The one that splits the first rows into the same number of columns, and into most."""

    def score(delimiter: str) -> tuple[bool, float, int]:
        widths = []
        # A mistake in the file is reported later, not hidden by choosing another delimiter
        with suppress(BadCsv):
            for _, row in islice(_parse(source, delimiter), SAMPLE_ROWS):
                widths.append(len(row))
        if not widths:
            return False, 0, 0
        return widths[0] > 1, widths.count(widths[0]) / len(widths), widths[0]

    return max(DELIMITERS, key=score)


def _read(source: Path, delimiter: str) -> tuple[list[str], Iterator[list[str]]]:
    rows = _parse(source, delimiter)
    _, header = next(rows, (0, []))
    if not header:
        raise BadCsv("The file is empty.")
    if len(header) > MAX_COLUMNS:
        raise BadCsv(f"The file has {len(header)} columns. At most {MAX_COLUMNS} are allowed.")

    def checked() -> Iterator[list[str]]:
        for line, row in rows:
            if len(row) != len(header):
                raise BadCsv(
                    f"Line {line} has {len(row)} values, but the header has {len(header)}."
                )
            yield row

    return header, checked()


def _column_names(header: Sequence[str]) -> list[str]:
    """Every column gets a name of its own. SQLite doesn't tell upper and lower case apart."""
    names: list[str] = []
    taken: set[str] = set()
    for position, cell in enumerate(header, 1):
        base = name = clean_name(cell, MAX_NAME_LENGTH) or f"column_{position}"
        number = 1
        while name.lower() in taken:
            number += 1
            name = f"{base}_{number}"
        taken.add(name.lower())
        names.append(name)
    return names


def clean_name(text: str, max_length: int) -> str:
    """One line without invisible characters."""
    visible = "".join(c if c.isprintable() else " " for c in text)
    return " ".join(visible.split())[:max_length].strip()


def _column_types(rows: Iterator[list[str]], width: int) -> tuple[list[str], int]:
    is_integer, is_real, is_empty = [True] * width, [True] * width, [True] * width
    count = 0
    for row in rows:
        count += 1
        for i, cell in enumerate(row):
            if not cell or not is_real[i]:
                continue
            is_empty[i] = False
            if is_integer[i] and not (INTEGER.fullmatch(cell) and abs(int(cell)) < 2**63):
                is_integer[i] = False
            # Whole numbers beyond 64 bits are IDs, and a REAL would lose their last digits
            if not is_integer[i] and not _is_real(cell):
                is_real[i] = False
    types = [
        "TEXT" if empty or not real else "INTEGER" if integer else "REAL"
        for integer, real, empty in zip(is_integer, is_real, is_empty, strict=True)
    ]
    return types, count


def _is_real(cell: str) -> bool:
    if cell.lstrip("-").isdecimal() and len(cell) > 15:
        return False
    return any(c.isdecimal() for c in cell.lower().split("e")[0]) and bool(REAL.fullmatch(cell))


def _table_name(file_name: str) -> str:
    """sales 2024.csv becomes sales_2024."""
    stem = Path(file_name.replace("\\", "/")).stem
    name = "_".join(re.findall(r"[a-z0-9]+", stem.lower()))[:40].strip("_")
    if not name:
        return "data"
    # A name can't start with a digit, and names with sqlite_ are reserved
    return f"t_{name}" if name[0].isdigit() or name.startswith("sqlite") else name


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'
