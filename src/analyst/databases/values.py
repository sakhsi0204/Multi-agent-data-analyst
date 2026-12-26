"""Finds stored values that a question mentions.

"Alameda" in a question is only useful to the SQL writer together with the column that holds it.
The index keeps the different values of all short text columns in memory: about 25 MB for the
largest sample database.
"""

import difflib
import re
from collections.abc import Iterable
from dataclasses import dataclass

# A column with more different values than this holds measurements or free text, not names
MAX_DISTINCT = 20_000
MAX_VALUE_LENGTH = 100
MAX_PHRASE_WORDS = 8
MAX_MATCHES = 20
MAX_PARTIAL_PER_PHRASE = 5
MAX_SIMILAR_PER_PHRASE = 3
SIMILARITY = 0.85  # of 1; "batmann" and "batman" reach 0.92

# Too common to look up on their own; as part of a longer phrase they count
STOP_WORDS = frozenset(
    "a about after all an and any are as at average be been before best between by can count did "
    "do does each every find first for from give had has have highest hint how i in is it its last "
    "least list longest lowest many max maximum me min minimum more most much name names no not "
    "number of on one only or other over per percent percentage please same second shortest should "
    "show some state than that the their them there these they this those three to top total two "
    "type under up was we were what when where which who whose why will with without year years "
    "yes you".split()
)


@dataclass(frozen=True)
class ValueMatch:
    table: str
    column: str
    value: str


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.casefold())


class ValueIndex:
    def __init__(self) -> None:
        self._by_words: dict[str, list[ValueMatch]] = {}

    def add(self, table: str, column: str, values: Iterable[str]) -> None:
        for value in values:
            # Only names and words: no numbers, codes without letters, links or long texts
            if (
                len(value) <= MAX_VALUE_LENGTH
                and "://" not in value
                and re.search(r"[^\W\d_]", value)
                and (key := " ".join(words(value)))
            ):
                self._by_words.setdefault(key, []).append(ValueMatch(table, column, value))

    def find(self, question: str) -> list[ValueMatch]:
        """Exact matches first, longest first; then values that contain a name in the question,
        or else are spelled almost like it."""
        spoken = [match.group() for match in re.finditer(r"\w+", question)]
        folded = [word.casefold() for word in spoken]
        matches: list[ValueMatch] = []
        used: set[int] = set()  # positions of words that are part of a match

        for length in range(min(MAX_PHRASE_WORDS, len(spoken)), 0, -1):
            for start in range(len(spoken) - length + 1):
                positions = set(range(start, start + length))
                if positions <= used:
                    continue  # part of a longer match: "San" in "San Jose"
                if length == 1 and not self._worth_looking_up(spoken[start]):
                    continue
                if found := self._lookup(folded[start : start + length]):
                    matches += found
                    used |= positions

        for phrase in self._names_without_match(question, spoken, used):
            contains = [key for key in self._by_words if f" {phrase} " in f" {key} "]
            keys = sorted(contains, key=lambda key: (len(key), key))[:MAX_PARTIAL_PER_PHRASE]
            for key in keys or self._similar(phrase):
                matches += self._by_words[key]
        return list(dict.fromkeys(matches))[:MAX_MATCHES]

    def _similar(self, phrase: str) -> list[str]:
        """Values for a misspelled name. Its first letter must be right, which keeps this fast."""
        candidates = [
            key
            for key in self._by_words
            if key[0] == phrase[0] and abs(len(key) - len(phrase)) <= 2
        ]
        return difflib.get_close_matches(phrase, candidates, MAX_SIMILAR_PER_PHRASE, SIMILARITY)

    @staticmethod
    def _worth_looking_up(word: str) -> bool:
        if len(word) <= 2:
            return len(word) == 2 and word.isupper()  # "CA", but not "is"
        return word.casefold() not in STOP_WORDS and not word.isdigit()

    def _lookup(self, phrase: list[str]) -> list[ValueMatch]:
        if found := self._by_words.get(" ".join(phrase)):
            return found
        if phrase[-1].endswith("s") and len(phrase[-1]) > 3:  # "vampires" finds "Vampire"
            return self._by_words.get(" ".join([*phrase[:-1], phrase[-1][:-1]]), [])
        return []

    def _names_without_match(self, question: str, spoken: list[str], used: set[int]) -> list[str]:
        """Quoted text and capitalised words that no stored value matches exactly."""
        quoted = re.findall(r"[\"“]([^\"”]+)[\"”]", question)
        phrases = [" ".join(words(text)) for text in quoted]
        names: list[str] = []
        for position, word in enumerate([*spoken, ""]):
            is_name = word[:1].isupper() and position not in used and position > 0
            if is_name and self._worth_looking_up(word):
                names.append(word.casefold())
            elif names:
                phrases.append(" ".join(names))
                names = []
        return [
            phrase
            for phrase in dict.fromkeys(phrases)
            if len(phrase) >= 4 and phrase not in self._by_words
        ]
