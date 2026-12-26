"""How agents ask the model: cached, throttled, retried, and checked against a type."""

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Callable, Collection
from dataclasses import dataclass
from typing import Any
from weakref import WeakValueDictionary

from pydantic import BaseModel, ValidationError

from analyst.llm.cache import AnswerCache, CacheKey, StoredAnswer
from analyst.llm.model import (
    InvalidReply,
    Model,
    ModelReply,
    ModelRequest,
    ModelUnavailable,
    TemporaryModelError,
)
from analyst.llm.throttle import Throttle

logger = logging.getLogger(__name__)

RETRY_WAITS = (2, 4, 8)  # seconds
MAX_REPLIES = 2  # an invalid reply is asked for once more


@dataclass(frozen=True)
class Answer[T]:
    value: T
    # What the original calls cost, also when the answer comes from the cache. Waiting for a
    # place or between retries isn't counted.
    calls: int
    tokens: int
    ms: int
    cached: bool


class ModelClient:
    def __init__(
        self,
        model: Model,
        throttle: Throttle,
        cache: AnswerCache | None,
        secrets: Collection[str] = (),
    ) -> None:
        self.model = model
        self._throttle = throttle
        self._cache = cache
        self._secrets = [secret for secret in secrets if secret]
        self.calls_made = 0  # real calls, including failed ones
        self._locks: WeakValueDictionary[CacheKey, asyncio.Lock] = WeakValueDictionary()

    async def ask[T: BaseModel](
        self, system: str, prompt: str, answer_type: type[T], sample: int = 0
    ) -> Answer[T]:
        """Ask the model for an answer of the given type. Raises ModelUnavailable."""
        return await self._ask(
            ModelRequest(system, prompt, inline_schema(answer_type)),
            sample,
            answer_type.__name__,
            lambda text: _parse(text, answer_type),
            lambda value: value.model_dump_json(by_alias=True),
        )

    async def ask_text(
        self,
        prompt: str,
        sample: int = 0,
        system: str | None = None,
        is_valid: Callable[[str], bool] = lambda text: bool(text.strip()),
    ) -> Answer[str]:
        """Ask for plain text and return it word for word. Raises ModelUnavailable."""
        return await self._ask(
            ModelRequest(system, prompt, None),
            sample,
            "text",
            lambda text: text if "\0" not in text and is_valid(text) else None,
            str,
        )

    async def _ask[T](
        self,
        request: ModelRequest,
        sample: int,
        expected: str,  # what the reply should be, for the log
        parse: Callable[[str], T | None],  # None if the reply is invalid
        write: Callable[[T], str],  # the opposite of parse
    ) -> Answer[T]:
        texts = (request.system or "", request.prompt)
        if any(secret in text for secret in self._secrets for text in texts):
            raise RuntimeError("A prompt contains a secret, so it was not sent")
        if self._cache is None:
            return await self._ask_model(request, expected, parse)

        key = CacheKey(self._hash(request), self.model.name, sample)
        # Two equal questions at the same time: the second waits, then finds the stored answer
        async with self._locks.setdefault(key, asyncio.Lock()):
            if (stored := await self._cache.get(key)) and (
                value := parse(_stored_text(request, stored.response))
            ) is not None:
                return Answer(value, stored.calls, stored.tokens, stored.ms, cached=True)
            answer = await self._ask_model(request, expected, parse)
            text = write(answer.value)
            response = text if request.schema is None else json.loads(text)
            await self._cache.put(
                key, StoredAnswer(response, answer.calls, answer.tokens, answer.ms)
            )
            return answer

    def _hash(self, request: ModelRequest) -> str:
        parts = [request.system, request.prompt, request.schema, self.model.settings]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    async def _ask_model[T](
        self, request: ModelRequest, expected: str, parse: Callable[[str], T | None]
    ) -> Answer[T]:
        tokens = ms = 0
        for calls in range(1, MAX_REPLIES + 1):
            reply, reply_ms = await self._call_with_retries(request)
            tokens += reply.tokens
            ms += reply_ms
            if (value := parse(reply.text)) is not None:
                return Answer(value, calls, tokens, ms, cached=False)
            logger.warning("The model's reply is not a valid %s", expected)
        raise InvalidReply(calls, tokens, ms)

    async def _call_with_retries(self, request: ModelRequest) -> tuple[ModelReply, int]:
        for wait in (*RETRY_WAITS, None):
            await self._throttle.wait_for_place()
            started = time.monotonic()
            self.calls_made += 1
            try:
                reply = await self.model.generate(request)
                return reply, round((time.monotonic() - started) * 1000)
            except TemporaryModelError as error:
                logger.warning("Model call failed: %s", error)
                if wait is None:
                    raise ModelUnavailable("The model doesn't answer at the moment.") from error
            await asyncio.sleep(wait)
        raise AssertionError("unreachable")


def _stored_text(request: ModelRequest, response: Any) -> str:
    return str(response) if request.schema is None else json.dumps(response)


def _parse[T: BaseModel](text: str, answer_type: type[T]) -> T | None:
    if "\\u0000" in text:  # PostgreSQL can't store this character
        return None
    try:
        return answer_type.model_validate_json(text)
    except ValidationError:
        return None


def inline_schema(answer_type: type[BaseModel]) -> dict[str, Any]:
    """The JSON schema of a type, with nested types written in place.

    Gemini's list of supported keywords has no $ref.
    """
    schema = answer_type.model_json_schema()
    definitions = schema.pop("$defs", {})

    def inline(node: Any) -> Any:
        if isinstance(node, list):
            return [inline(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            rest = {key: value for key, value in node.items() if key != "$ref"}
            return inline(definitions[node["$ref"].removeprefix("#/$defs/")]) | inline(rest)
        return {key: inline(value) for key, value in node.items()}

    return inline(schema)
