import pytest

from analyst.databases.values import MAX_MATCHES, ValueIndex


@pytest.fixture
def index() -> ValueIndex:
    index = ValueIndex()
    index.add("schools", "County", ["Alameda", "San Jose", "Santa Clara"])
    index.add("schools", "City", ["Alameda", "San", "Jose"])
    index.add("schools", "State", ["CA", "IS"])
    index.add("races", "name", ["Monaco Grand Prix", "Monaco Historic Race", "Demonaco"])
    index.add("hero", "race", ["Vampire", "Human"])
    index.add("hero", "note", ["The", "2020", "https://alameda.example", "x" * 101, "", "--"])
    return index


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("schools in alameda county", ["Alameda", "Alameda"]),
        # The longest match wins over its parts
        ("Which schools are in San Jose?", ["San Jose"]),
        ("How many vampires are there?", ["Vampire"]),
        # Part of a value, only for names and quoted text, and only as whole words
        ("Who won in Monaco?", ["Monaco Grand Prix", "Monaco Historic Race"]),
        ('races with "historic race"', ["Monaco Historic Race"]),
        ("who won in monaco", []),
        # Short and common words are not values, except abbreviations in capitals
        ("Is the school in CA?", ["CA"]),
        ("the year 2020", []),
        ("", []),
    ],
)
def test_finds_the_values_that_a_question_mentions(index, question, expected) -> None:
    assert [match.value for match in index.find(question)] == expected


def test_says_in_which_columns_the_value_is(index) -> None:
    assert [(m.table, m.column) for m in index.find("Alameda")] == [
        ("schools", "County"),
        ("schools", "City"),
    ]


def test_the_number_of_matches_is_limited() -> None:
    index = ValueIndex()
    for number in range(100):
        index.add("t", f"c{number}", ["Alameda"])
    assert len(index.find("Alameda")) == MAX_MATCHES
