"""How agents ask the model: cached, throttled, retried, and checked against a type."""

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Collection
from dataclasses import dataclass
from typing import Any
from weakref import WeakValueDictionary

from pydantic import BaseModel, ValidationError

from analyst.llm.cache import AnswerCache, CacheKey, StoredAnswer
from analyst.llm.model import (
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
class Answer[T: BaseModel]:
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
        self._locks: WeakValueDictionary[CacheKey, asyncio.Lock] = WeakValueDictionary()

    async def ask[T: BaseModel](
        self, system: str, prompt: str, answer_type: type[T], sample: int = 0
    ) -> Answer[T]:
        """Ask the model for an answer of the given type. Raises ModelUnavailable."""
        request = ModelRequest(system, prompt, inline_schema(answer_type))
        if any(secret in system or secret in prompt for secret in self._secrets):
            raise RuntimeError("A prompt contains a secret, so it was not sent")
        if self._cache is None:
            return await self._ask_model(request, answer_type)

        key = CacheKey(self._hash(request), self.model.name, sample)
        # Two equal questions at the same time: the second waits, then finds the stored answer
        async with self._locks.setdefault(key, asyncio.Lock()):
            if (stored := await self._cache.get(key)) and (
                value := _parse(json.dumps(stored.response), answer_type)
            ) is not None:
                return Answer(value, stored.calls, stored.tokens, stored.ms, cached=True)
            answer = await self._ask_model(request, answer_type)
            response = answer.value.model_dump(mode="json", by_alias=True)
            await self._cache.put(
                key, StoredAnswer(response, answer.calls, answer.tokens, answer.ms)
            )
            return answer

    def _hash(self, request: ModelRequest) -> str:
        parts = [request.system, request.prompt, request.schema, self.model.settings]
        return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()

    async def _ask_model[T: BaseModel](
        self, request: ModelRequest, answer_type: type[T]
    ) -> Answer[T]:
        tokens = ms = 0
        for calls in range(1, MAX_REPLIES + 1):
            reply, reply_ms = await self._call_with_retries(request)
            tokens += reply.tokens
            ms += reply_ms
            if (value := _parse(reply.text, answer_type)) is not None:
                return Answer(value, calls, tokens, ms, cached=False)
            logger.warning("The model's reply is not a valid %s", answer_type.__name__)
        raise ModelUnavailable("The model gave no usable answer.")

    async def _call_with_retries(self, request: ModelRequest) -> tuple[ModelReply, int]:
        for wait in (*RETRY_WAITS, None):
            await self._throttle.wait_for_place()
            started = time.monotonic()
            try:
                reply = await self.model.generate(request)
                return reply, round((time.monotonic() - started) * 1000)
            except TemporaryModelError as error:
                logger.warning("Model call failed: %s", error)
                if wait is None:
                    raise ModelUnavailable("The model doesn't answer at the moment.") from error
            await asyncio.sleep(wait)
        raise AssertionError("unreachable")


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
