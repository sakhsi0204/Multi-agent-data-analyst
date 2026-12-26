"""Builds the model client from the settings."""

from functools import partial

from psycopg_pool import AsyncConnectionPool

from analyst.config import Settings
from analyst.llm.cache import AnswerCache
from analyst.llm.client import ModelClient
from analyst.llm.gemini import GeminiModel
from analyst.llm.model import ModelUnavailable
from analyst.llm.throttle import Throttle

VISITOR_MAX_WAIT_SECONDS = 30


def create_model_client(
    settings: Settings, pool: AsyncConnectionPool, max_wait: float | None = VISITOR_MAX_WAIT_SECONDS
) -> ModelClient:
    """max_wait is how long a call waits for a place below the rate limit; None is forever."""
    api_key = settings.gemini_api_key.get_secret_value()
    if not api_key:
        raise ModelUnavailable("GEMINI_API_KEY is not set.")
    model = GeminiModel(api_key, settings.gemini_model, settings.gemini_thinking_level)
    cache = AnswerCache(pool)
    throttle = Throttle(
        settings.model_rpm, settings.model_rpd, partial(cache.calls_since, model.name), max_wait
    )
    addresses = [settings.app_database_url, settings.demo_database_url]
    secrets = [api_key, *(address.get_secret_value() for address in addresses if address)]
    return ModelClient(model, throttle, cache, secrets)
