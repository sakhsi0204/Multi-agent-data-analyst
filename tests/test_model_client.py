"""The model client with a fake model and a real PostgreSQL cache."""

import asyncio
import datetime
import logging
from collections.abc import AsyncIterator

import pytest
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from analyst.config import Settings
from analyst.llm import client as client_module
from analyst.llm.cache import AnswerCache
from analyst.llm.client import ModelClient, inline_schema
from analyst.llm.create import create_model_client
from analyst.llm.fake import FakeModel
from analyst.llm.gemini import GeminiModel
from analyst.llm.model import DailyQuotaUsedUp, InvalidReply, ModelUnavailable, TemporaryModelError
from analyst.llm.throttle import Throttle, quota_day_start
from analyst.storage.migrate import migrate

pytestmark = pytest.mark.anyio


class Sql(BaseModel):
    sql: str
    note: str | None = None


ONE = Sql(sql="SELECT 1")
TWO = Sql(sql="SELECT 2")
LIMITED = TemporaryModelError("429 rate_limit_exceeded")


@pytest.fixture
async def pool(empty_database) -> AsyncIterator[AsyncConnectionPool]:
    migrate(empty_database)
    async with AsyncConnectionPool(empty_database, min_size=1, max_size=5) as pool:
        yield pool


@pytest.fixture
def waits(monkeypatch) -> list[float]:
    """The waits between retries, without really waiting."""
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(client_module.asyncio, "sleep", sleep)
    return waits


def make_client(model: FakeModel, pool=None, per_day: int = 1000, secrets=()) -> ModelClient:
    async def none_today(start: datetime.datetime) -> int:
        return 0

    cache = AnswerCache(pool) if pool else None
    return ModelClient(model, Throttle(1000, per_day, none_today), cache, secrets)


async def test_same_prompt_twice_makes_one_call(pool) -> None:
    model = FakeModel([ONE], tokens=42)
    first = await make_client(model, pool).ask("system", "prompt", Sql)
    # A new client, as after a restart
    second = await make_client(model, pool).ask("system", "prompt", Sql)
    assert len(model.requests) == 1
    assert (first.value, first.cached, first.calls, first.tokens) == (ONE, False, 1, 42)
    assert (second.value, second.cached) == (ONE, True)
    assert (second.calls, second.tokens, second.ms) == (first.calls, first.tokens, first.ms)


async def test_same_prompt_at_the_same_time_makes_one_call(pool) -> None:
    model = FakeModel([ONE])
    client = make_client(model, pool)
    answers = await asyncio.gather(*(client.ask("system", "prompt", Sql) for _ in range(10)))
    assert len(model.requests) == 1
    assert sorted(answer.cached for answer in answers) == [False] + [True] * 9


async def test_everything_that_can_change_an_answer_is_in_the_key(pool) -> None:
    class Other(BaseModel):
        sql: str

    model = FakeModel(lambda request: ONE)
    client = make_client(model, pool)
    await client.ask("system", "prompt", Sql)
    await client.ask("system 2", "prompt", Sql)
    await client.ask("system", "prompt 2", Sql)
    await client.ask("system", "prompt", Other)
    await client.ask("system", "prompt", Sql, sample=1)
    model.settings = {"thinking_level": "high"}
    await client.ask("system", "prompt", Sql)
    model.name = "other"
    await client.ask("system", "prompt", Sql)
    assert len(model.requests) == 7


async def test_evaluation_passes_and_visitors_are_stored_apart(pool) -> None:
    model = FakeModel([ONE, TWO])
    client = make_client(model, pool)
    assert (await client.ask("s", "p", Sql, sample=0)).value == ONE
    assert (await client.ask("s", "p", Sql, sample=1)).value == TWO
    async with pool.connection() as db:
        rows = await (
            await db.execute("SELECT sample, purpose FROM llm_cache ORDER BY sample")
        ).fetchall()
    assert rows == [(0, "demo"), (1, "eval")]


async def test_rate_limit_is_retried_3_times_and_then_unavailable(pool, waits) -> None:
    model = FakeModel([LIMITED] * 4 + [ONE])
    client = make_client(model, pool)
    with pytest.raises(ModelUnavailable):
        await client.ask("system", "prompt", Sql)
    assert len(model.requests) == 4
    assert waits == [2, 4, 8]
    # The failure wasn't stored
    assert (await client.ask("system", "prompt", Sql)).value == ONE


async def test_a_retry_that_works(waits) -> None:
    model = FakeModel([LIMITED, LIMITED, ONE])
    answer = await make_client(model).ask("system", "prompt", Sql)
    assert (answer.value, answer.calls, waits) == (ONE, 1, [2, 4])


@pytest.mark.parametrize("error", [DailyQuotaUsedUp("used up"), ModelUnavailable("wrong key")])
async def test_errors_that_waiting_cannot_fix_are_not_retried(waits, error) -> None:
    model = FakeModel([error])
    with pytest.raises(type(error)):
        await make_client(model).ask("system", "prompt", Sql)
    assert (len(model.requests), waits) == (1, [])


async def test_retries_count_towards_the_daily_limit(waits) -> None:
    model = FakeModel([LIMITED] * 4)
    with pytest.raises(DailyQuotaUsedUp):
        await make_client(model, per_day=2).ask("system", "prompt", Sql)
    assert len(model.requests) == 2


@pytest.mark.parametrize("bad", ["", "not JSON", '{"wrong": 1}', '{"sql": "a\\u0000b"}'])
async def test_invalid_reply_is_asked_for_once_more(pool, bad) -> None:
    model = FakeModel([bad, ONE], tokens=10)
    client = make_client(model, pool)
    answer = await client.ask("system", "prompt", Sql)
    assert (answer.value, answer.calls, answer.tokens) == (ONE, 2, 20)
    stored = await client.ask("system", "prompt", Sql)
    assert (stored.cached, stored.calls, stored.tokens) == (True, 2, 20)


async def test_two_invalid_replies_are_unavailable(pool) -> None:
    model = FakeModel(["bad", "bad", ONE])
    with pytest.raises(ModelUnavailable):
        await make_client(model, pool).ask("system", "prompt", Sql)
    assert len(model.requests) == 2


async def test_a_plain_text_reply_is_kept_word_for_word(pool) -> None:
    text = 'I think:\n```sql\nSELECT "é"\n```\n'
    model = FakeModel([text])
    client = make_client(model, pool)
    first = await client.ask_text("prompt")
    second = await client.ask_text("prompt")
    assert (first.value, second.value, second.cached) == (text, text, True)
    assert (client.calls_made, len(model.requests)) == (1, 1)


async def test_an_invalid_reply_tells_what_it_cost() -> None:
    client = make_client(FakeModel(["", " "], tokens=10))
    with pytest.raises(InvalidReply) as caught:
        await client.ask_text("prompt")
    assert (caught.value.calls, caught.value.tokens, client.calls_made) == (2, 20, 2)


async def test_a_stored_answer_that_no_longer_fits_is_replaced(pool) -> None:
    model = FakeModel([ONE, TWO])
    client = make_client(model, pool)
    await client.ask("system", "prompt", Sql)
    async with pool.connection() as db:
        await db.execute("""UPDATE llm_cache SET response = '{"old": 1}'""")
    assert (await client.ask("system", "prompt", Sql)).value == TWO
    assert (await client.ask("system", "prompt", Sql)).cached


async def test_calls_of_today_are_counted_per_model(pool) -> None:
    await make_client(FakeModel(["bad", ONE]), pool).ask("system", "prompt", Sql)
    await make_client(FakeModel([ONE], name="other"), pool).ask("system", "prompt", Sql)
    cache = AnswerCache(pool)
    today = quota_day_start()
    assert await cache.calls_since("fake", today) == 2
    assert await cache.calls_since("unknown", today) == 0
    assert await cache.calls_since("fake", today + datetime.timedelta(days=1)) == 0


async def test_a_prompt_with_a_secret_is_never_sent() -> None:
    model = FakeModel([ONE])
    client = make_client(model, secrets=["", "secret-api-key"])
    for system, prompt in (("s", "my secret-api-key"), ("secret-api-key", "p")):
        with pytest.raises(RuntimeError) as caught:
            await client.ask(system, prompt, Sql)
        assert "secret-api-key" not in str(caught.value)
    assert model.requests == []
    await client.ask("s", "p", Sql)


async def test_logs_hold_no_prompt_and_no_reply(waits, caplog) -> None:
    caplog.set_level(logging.DEBUG)
    model = FakeModel([LIMITED, "private reply", ONE])
    await make_client(model).ask("private system", "private prompt", Sql)
    assert "429 rate_limit_exceeded" in caplog.text
    assert "not a valid Sql" in caplog.text
    assert "private" not in caplog.text


async def test_nested_types_are_written_in_place() -> None:
    class Column(BaseModel):
        name: str

    class Links(BaseModel):
        main: Column = Field(description="Most useful")
        others: list[Column]

    schema = inline_schema(Links)
    assert "$" not in str(schema)
    assert schema["properties"]["main"]["description"] == "Most useful"
    assert schema["properties"]["main"]["properties"]["name"]["type"] == "string"
    assert schema["properties"]["others"]["items"]["required"] == ["name"]


async def test_client_is_built_from_the_settings(pool) -> None:
    settings = Settings(_env_file=None, app_database_url="postgresql://x/app")
    with pytest.raises(ModelUnavailable, match="GEMINI_API_KEY"):
        create_model_client(settings, pool)
    settings = Settings(
        _env_file=None,
        app_database_url="postgresql://x/app",
        gemini_api_key="secret-api-key",
        gemini_model="gemini-3.5-flash-lite",
        gemini_thinking_level="minimal",
    )
    client = create_model_client(settings, pool)
    assert isinstance(client.model, GeminiModel)
    assert client.model.name == "gemini-3.5-flash-lite"
    assert client.model.settings == {"thinking_level": "minimal"}
    with pytest.raises(RuntimeError):
        await client.ask("s", "secret-api-key", Sql)
