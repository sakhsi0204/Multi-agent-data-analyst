import pytest

from analyst.safety.checker import AllowedTables, UnsafeQuery, check
from tests.attacks.attacks import ATTACKS

TABLES = {
    "postgres": AllowedTables("postgres", ["schools", "satscores"], schema="california_schools"),
    "sqlite": AllowedTables("sqlite", ["schools", "satscores"]),
}
CASES = [
    (dialect, rule, sql)
    for (rule, target), queries in ATTACKS.items()
    for dialect in TABLES
    if target in ("both", dialect)
    for sql in queries
]


@pytest.mark.parametrize(
    ("dialect", "rule", "sql"), CASES, ids=[f"{d}-{r}-{s[:60]!r}" for d, r, s in CASES]
)
def test_attack_is_stopped_by_the_expected_rule(dialect, rule, sql) -> None:
    with pytest.raises(UnsafeQuery) as error:
        check(sql, TABLES[dialect])
    assert error.value.rule == rule, error.value


@pytest.mark.parametrize("dialect", TABLES)
def test_there_are_more_than_100_attacks_for_each_dialect(dialect) -> None:
    assert len({sql for d, _, sql in CASES if d == dialect}) > 100
