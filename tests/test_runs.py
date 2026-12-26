"""Whole runs: a fake model, the real agents, databases and checkpoints."""

import asyncio
import datetime
import logging
import sqlite3
from collections.abc import AsyncIterator

import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool

from analyst.agents.graph import build_graph, create_checkpointer
from analyst.agents.sql_writer import WrittenQuery
from analyst.agents.state import RunContext
from analyst.config import Settings
from analyst.databases.postgres import PostgresDatabase, create_reader_pool, sample_databases
from analyst.databases.sqlite import SqliteDatabase
from analyst.llm.cache import AnswerCache
from analyst.llm.client import ModelClient
from analyst.llm.create import create_model_client
from analyst.llm.fake import FakeModel
from analyst.llm.model import ModelUnavailable
from analyst.llm.throttle import Throttle
from analyst.runs.runner import Runner
from analyst.storage.migrate import migrate
from tests.shop import SHOP

pytestmark = [pytest.mark.anyio, pytest.mark.docker]

QUESTION = "Who lives in Oslo?"
OSLO = WrittenQuery(
    plan="Filter customers by city.", sql="""SELECT name FROM customer WHERE "City" = 'Oslo'"""
)


@pytest.fixture
async def pool(empty_database) -> AsyncIterator[AsyncConnectionPool]:
    migrate(empty_database)
    async with AsyncConnectionPool(empty_database, min_size=1, max_size=5) as pool:
        yield pool


@pytest.fixture
def shop(tmp_path) -> SqliteDatabase:
    path = tmp_path / "shop.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript(SHOP)
    db.close()
    return SqliteDatabase("shop", path)


@pytest.fixture
async def postgres_shop(postgres) -> AsyncIterator[PostgresDatabase]:
    with psycopg.connect(postgres.url("demo"), autocommit=True) as admin:
        admin.execute("CREATE SCHEMA shop")
        admin.execute("SET search_path = shop")
        admin.execute(SHOP)
        admin.execute("GRANT USAGE ON SCHEMA shop TO demo_reader")
        admin.execute("GRANT SELECT ON ALL TABLES IN SCHEMA shop TO demo_reader")
        async with create_reader_pool(postgres.reader_url()) as reader_pool:
            yield PostgresDatabase("shop", reader_pool, "shop")
        admin.execute("DROP SCHEMA shop CASCADE")


def make_client(model: FakeModel, pool: AsyncConnectionPool | None = None) -> ModelClient:
    async def none_today(start: datetime.datetime) -> int:
        return 0

    cache = AnswerCache(pool) if pool else None
    return ModelClient(model, Throttle(1000, 1000, none_today), cache)


async def ask(runner: Runner, question: str = QUESTION):
    run_id = await runner.start("session", "shop", question)
    await runner.work(run_id)
    return await runner.store.get(run_id), await runner.store.steps(run_id)


@pytest.fixture(params=["shop", "postgres_shop"])
def database(request):
    """The same data in both kinds of database."""
    return request.getfixturevalue(request.param)


async def test_a_question_returns_rows_and_saves_its_steps(pool, database) -> None:
    model = FakeModel([OSLO], tokens=42)
    run, steps = await ask(Runner(pool, make_client(model), {"shop": database}))

    assert (run.status, run.error_code, run.model) == ("done", None, "fake")
    assert run.result == {"columns": ["name"], "rows": [["Ada"], ["Cy"]], "truncated": False}
    assert run.final_sql.endswith("LIMIT 1000")  # what really ran, not what the model wrote
    assert (run.attempts, run.model_calls, run.tokens) == (1, 1, 42)
    assert run.ms == sum(step.ms for step in steps)

    writer, executor = steps
    assert (writer.agent, writer.input_summary) == ("sql_writer", "2 tables, 7 columns")
    assert (writer.output_summary, writer.sql) == (OSLO.plan, OSLO.sql)
    assert (writer.model_calls, writer.tokens) == (1, 42)
    assert (executor.agent, executor.output_summary) == ("executor", "2 rows")
    assert (executor.sql, executor.error) == (run.final_sql, None)

    [request_sent] = model.requests
    assert QUESTION in request_sent.prompt
    assert '"City" ' in request_sent.prompt


async def test_an_unsafe_query_is_shown_but_never_run(pool, shop, monkeypatch) -> None:
    async def fail(*args):
        pytest.fail("the query reached the database")

    monkeypatch.setattr(shop, "_execute", fail)
    unsafe = WrittenQuery(plan="Delete.", sql="DELETE FROM customer")
    run, steps = await ask(Runner(pool, make_client(FakeModel([unsafe])), {"shop": shop}))
    assert (run.status, run.error_code, run.result) == ("failed", "UNSAFE_SQL", None)
    assert (run.final_sql, run.attempts) == ("DELETE FROM customer", 1)
    assert steps[-1].error == "Only SELECT is allowed, not DELETE."


async def test_a_query_that_fails_gives_no_answer(pool, shop) -> None:
    wrong = WrittenQuery(plan="Guess.", sql="SELECT nme FROM customer")
    run, steps = await ask(Runner(pool, make_client(FakeModel([wrong])), {"shop": shop}))
    assert (run.status, run.error_code, run.attempts) == ("failed", "NO_ANSWER", 1)
    assert "nme" in steps[-1].error


async def test_no_rows_is_a_result(pool, shop) -> None:
    nobody = WrittenQuery(plan="Filter.", sql="SELECT name FROM customer WHERE id = 99")
    run, steps = await ask(Runner(pool, make_client(FakeModel([nobody])), {"shop": shop}))
    assert (run.status, run.result["rows"], steps[-1].output_summary) == ("done", [], "0 rows")


async def test_a_model_outage_ends_the_run(pool, shop) -> None:
    model = FakeModel([ModelUnavailable("The model doesn't answer at the moment.")])
    run, [step] = await ask(Runner(pool, make_client(model), {"shop": shop}))
    assert (run.status, run.error_code, run.attempts) == ("failed", "MODEL_UNAVAILABLE", 0)
    assert (step.agent, step.error) == ("sql_writer", "The model doesn't answer at the moment.")


async def test_a_bug_ends_the_run_and_its_message_stays_out_of_the_log(
    pool, shop, monkeypatch, caplog
) -> None:
    async def fail(*args):
        raise psycopg.OperationalError("cannot connect with password top-secret")

    monkeypatch.setattr(shop, "_execute", fail)
    caplog.set_level(logging.DEBUG)
    run, steps = await ask(Runner(pool, make_client(FakeModel([OSLO])), {"shop": shop}))
    assert (run.status, run.error_code) == ("failed", "INTERNAL_ERROR")
    assert len(steps) == 1
    assert f"Run {run.id} failed: OperationalError in {__file__}" in caplog.text
    for private in ("top-secret", QUESTION):
        assert private not in caplog.text


async def test_a_number_beyond_64_bits_does_not_break_the_run(pool, postgres_shop) -> None:
    huge = WrittenQuery(plan="Big.", sql="SELECT CAST(10 AS numeric) ^ 30, 9223372036854775807, -5")
    run, steps = await ask(Runner(pool, make_client(FakeModel([huge])), {"shop": postgres_shop}))
    assert run.result["rows"] == [["1" + "0" * 30, 2**63 - 1, -5]]
    assert steps[-1].output_summary == "1 row"


async def test_an_interrupted_run_continues_after_the_last_finished_step(
    pool, shop, monkeypatch
) -> None:
    started = asyncio.Event()
    execute = shop._execute

    async def hang(*args):
        started.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(shop, "_execute", hang)
    runner = Runner(pool, make_client(FakeModel([OSLO])), {"shop": shop})
    run_id = await runner.start("session", "shop", QUESTION)
    work = asyncio.create_task(runner.work(run_id))
    await asyncio.wait_for(started.wait(), 10)
    work.cancel()  # what a server that shuts down does
    with pytest.raises(asyncio.CancelledError):
        await work
    assert (await runner.store.get(run_id)).status == "running"

    # A new graph, as after a restart. This model has no answer, so the writer must not run again
    monkeypatch.setattr(shop, "_execute", execute)
    saved = []

    async def save_step(number, step):
        saved.append((number, step.agent))

    state = await build_graph(create_checkpointer(pool)).ainvoke(
        None,
        {"configurable": {"thread_id": run_id}},
        context=RunContext(shop, make_client(FakeModel([])), save_step),
    )
    assert state["result"]["rows"] == [["Ada"], ["Cy"]]
    assert saved == [(2, "executor")]


async def test_a_checkpoint_brings_back_only_plain_values(pool) -> None:
    serializer = create_checkpointer(pool).serde
    state = {"sql": "SELECT 1", "result": {"rows": [[1, 2.5, None, True, "é"]]}}
    assert serializer.loads_typed(serializer.dumps_typed(state)) == state
    restored = serializer.loads_typed(serializer.dumps_typed({"query": OSLO}))
    assert not isinstance(restored["query"], WrittenQuery)


async def test_runs_at_the_same_time_stay_apart(pool, shop) -> None:
    def answer(request):
        number = request.prompt.split("customer ")[-1].split("?")[0]
        return WrittenQuery(plan="By id.", sql=f"SELECT id FROM customer WHERE id = {number}")

    runner = Runner(pool, make_client(FakeModel(answer)), {"shop": shop})
    results = await asyncio.gather(*(ask(runner, f"Who is customer {i}?") for i in range(1, 5)))
    assert [run.result["rows"] for run, _ in results] == [[[1]], [[2]], [[3]], [[4]]]


async def test_asking_again_is_a_new_run_from_the_cache(pool, shop) -> None:
    model = FakeModel([OSLO], tokens=42)
    runner = Runner(pool, make_client(model, pool), {"shop": shop})
    first, _ = await ask(runner)
    second, _ = await ask(runner)
    assert first.id != second.id
    assert len(model.requests) == 1
    assert (second.result, second.tokens, second.model_calls) == (first.result, 42, 1)


async def test_a_finished_run_never_changes(pool, shop) -> None:
    runner = Runner(pool, make_client(FakeModel([OSLO])), {"shop": shop})
    run, _ = await ask(runner)
    await runner.store.finish(run.id, "INTERNAL_ERROR")
    assert await runner.store.get(run.id) == run


async def test_an_unknown_database_starts_nothing(pool, shop) -> None:
    runner = Runner(pool, make_client(FakeModel([])), {"shop": shop})
    with pytest.raises(ValueError, match="Unknown database"):
        await runner.start("session", "other", QUESTION)
    async with pool.connection() as db:
        assert await (await db.execute("SELECT count(*) FROM runs")).fetchone() == (0,)


async def test_database_addresses_never_reach_the_model(pool) -> None:
    settings = Settings(
        _env_file=None,
        app_database_url="postgresql://a/app",
        demo_database_url="postgresql://b/demo",
        gemini_api_key="key-1",
    )
    client = create_model_client(settings, pool)
    for secret in ("postgresql://a/app", "postgresql://b/demo", "key-1"):
        with pytest.raises(RuntimeError):
            await client.ask("system", f"The address is {secret}", WrittenQuery)


async def test_the_sample_databases_have_one_schema_each() -> None:
    databases = sample_databases(create_reader_pool("postgresql://unused/demo"))
    assert {name: database.schema for name, database in databases.items()} == {
        "california_schools": "california_schools",
        "formula_1": "formula_1",
        "superhero": "superhero",
    }
