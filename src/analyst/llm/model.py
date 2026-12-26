"""One call to a language model, and the ways it can fail."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class ModelUnavailable(Exception):
    """The model can't answer now. The API reports it as MODEL_UNAVAILABLE."""


class DailyQuotaUsedUp(ModelUnavailable):
    """No more calls today, so trying again soon is pointless. The evaluation stops here."""


class TemporaryModelError(Exception):
    """A failed call that is worth trying again: a rate limit, a server error or a timeout."""


@dataclass(frozen=True)
class ModelRequest:
    system: str  # instructions, written by us
    prompt: str  # the question and the data
    schema: dict[str, Any]  # JSON schema of the reply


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
