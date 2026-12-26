"""One call to a language model, and the ways it can fail."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class ModelUnavailable(Exception):
    """The model can't answer now. The API reports it as MODEL_UNAVAILABLE."""

    # What was spent on replies before it failed
    calls = 0
    tokens = 0
    ms = 0


class DailyQuotaUsedUp(ModelUnavailable):
    """No more calls today, so trying again soon is pointless. The evaluation stops here."""


class InvalidReply(ModelUnavailable):
    """The model works, but it can't answer this request. An evaluation counts that as wrong."""

    def __init__(self, calls: int, tokens: int, ms: int) -> None:
        super().__init__("The model gave no usable answer.")
        self.calls, self.tokens, self.ms = calls, tokens, ms


class TemporaryModelError(Exception):
    """A failed call that is worth trying again: a rate limit, a server error or a timeout."""


@dataclass(frozen=True)
class ModelRequest:
    system: str | None  # instructions, written by us
    prompt: str  # the question and the data
    schema: dict[str, Any] | None  # JSON schema of the reply; None for plain text


@dataclass(frozen=True)
class ModelReply:
    text: str
    tokens: int


class Model(ABC):
    name: str
    settings: dict[str, Any]  # everything else that can change a reply; part of the cache key

    @abstractmethod
    async def generate(self, request: ModelRequest) -> ModelReply:
        """Make one call, without retries.

        Raises TemporaryModelError if the same call may work later, and ModelUnavailable if not.
        """
