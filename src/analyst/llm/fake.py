"""A model for tests: it returns scripted answers and remembers what it was asked."""

from collections.abc import Callable, Iterable
from typing import Any

from pydantic import BaseModel

from analyst.llm.model import Model, ModelReply, ModelRequest

Script = BaseModel | str | Exception


class FakeModel(Model):
    """Give it a list of answers, used in order, or a function that answers each request.

    An answer is an object, the raw text of a reply, or an error to raise.
    """

    def __init__(
        self,
        script: Iterable[Script] | Callable[[ModelRequest], Script],
        tokens: int = 10,
        name: str = "fake",
    ) -> None:
        self.name = name
        self.settings: dict[str, Any] = {}
        self.requests: list[ModelRequest] = []
        self._answer = script if callable(script) else None
        self._script = iter(()) if callable(script) else iter(script)
        self._tokens = tokens

    async def generate(self, request: ModelRequest) -> ModelReply:
        self.requests.append(request)
        if self._answer:
            answer = self._answer(request)
        else:
            answer = next(self._script, None)
            if answer is None:
                raise AssertionError("The fake model has no answer left for this request")
        if isinstance(answer, Exception):
            raise answer
        as_json = isinstance(answer, BaseModel) and request.schema is not None
        text = answer.model_dump_json() if as_json else str(answer)
        return ModelReply(text, self._tokens)
