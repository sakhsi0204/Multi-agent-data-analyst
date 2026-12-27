"""Whole runs: a fake model, the real agents, databases and checkpoints."""

import asyncio
import datetime
import itertools
import logging
import sqlite3
from collections.abc import AsyncIterator

import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool

from analyst.agents import executor
from analyst.agents.answer_writer import Explanation
from analyst.agents.clarifier import Clarity
from analyst.agents.graph import build_graph, create_checkpointer
from analyst.agents.sql_writer import WrittenQuery, read_reply
from analyst.agents.state import RunContext
from analyst.agents.verifier import Verdict
from analyst.config import Settings
from analyst.databases.postgres import PostgresDatabase, create_reader_pool, sample_databases
from analyst.databases.sqlite import SqliteDatabase
from analyst.llm.cache import AnswerCache
from analyst.llm.client import ModelClient, inline_schema
from analyst.llm.create import create_model_client
from analyst.llm.fake import FakeModel
from analyst.llm.model import ModelReply, ModelUnavailable
from analyst.llm.throttle import Throttle
from analyst.runs.runner import Runner
from analyst.storage.migrate import migrate
from tests.shop import SHOP

pytestmark = [pytest.mark.anyio, pytest.mark.docker]

QUESTION = "Who lives in Oslo?"
OSLO = WrittenQuery(
    plan="Filter customers by city.", sql="""SELECT name FROM customer WHERE "City" = 'Oslo'"""
)

WRONG = WrittenQuery(plan="Guess a column.", sql="SELECT nme FROM customer")
UNSAFE = WrittenQuery(plan="Delete.", sql="DELETE FROM customer")
EMPTY = WrittenQuery(plan="Filter by id.", sql="SELECT name FROM customer WHERE id = 99")


class Team(FakeModel):
    """Scripts the SQL writer. The others always agree: every question is clear and
    every result right.

    Only the requests to the writer are remembered.
    """

    async def generate(self, request):
        fixed = {
            Clarity: Clarity(clear=True, question="", options=[]),
            Verdict: Verdict(problem="", passes=True),
            Explanation: Explanation(answer="Here you are.", chart_x="", chart_y=""),
        }
        for kind, reply in fixed.items():
            if request.schema == inline_schema(kind):
                return ModelReply(reply.model_dump_json(), self._tokens)
        return await super().generate(request)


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
    model = Team([OSLO], tokens=42)
    run, steps = await ask(Runner(pool, make_client(model), {"shop": database}))

    assert (run.status, run.error_code, run.model) == ("done", None, "fake")
    assert run.result == {"columns": ["name"], "rows": [["Ada"], ["Cy"]], "truncated": False}
    assert run.final_sql.endswith("LIMIT 1000")  # what really ran, not what the model wrote
    assert (run.attempts, run.model_calls, run.tokens) == (1, 4, 168)
    assert run.ms == sum(step.ms for step in steps)

    linker, clarifier, writer, execution, verifier, answer = steps
    assert (linker.agent, linker.model_calls) == ("schema_linker", 0)  # a small schema
    assert linker.output_summary == "Small schema, passed on whole"
    assert (clarifier.agent, clarifier.output_summary) == ("clarifier", "Clear")
    assert (writer.agent, writer.input_summary) == ("sql_writer", "2 tables, 7 columns")
    assert (writer.output_summary, writer.sql) == (OSLO.plan, OSLO.sql)
    assert (writer.model_calls, writer.tokens) == (1, 42)
    assert (execution.agent, execution.output_summary) == ("executor", "2 rows")
    assert (execution.sql, execution.error) == (run.final_sql, None)
    assert (verifier.agent, verifier.output_summary) == ("verifier", "Passed")
    assert (answer.agent, answer.output_summary) == ("answer_writer", "Answer and table")
    assert (run.answer, run.chart) == ("Here you are.", {"type": "table"})

    [request_sent] = model.requests
    assert QUESTION in request_sent.prompt
    assert '"City" ' in request_sent.prompt


async def test_quotes_in_a_query_need_no_escaping() -> None:
    """In JSON, one forgotten backslash cut the query off at its first quoted name."""
    sql = 'SELECT T1."Free Meal Count (K-12)", \'a\\b\' FROM "frpm" AS T1'
    query = read_reply(f"Look it\n up.\n```sql\n{sql}\n```")
    assert (query.plan, query.sql) == ("Look it up.", sql)
    assert read_reply(str(query)) == query


async def test_a_reply_without_a_query_is_asked_for_again(pool, shop) -> None:
    run, _ = await ask(Runner(pool, make_client(Team(["I can't.", OSLO])), {"shop": shop}))
    assert (run.status, run.model_calls, run.attempts) == ("done", 5, 1)


async def test_an_unsafe_query_is_shown_but_never_run(pool, shop, monkeypatch) -> None:
    async def fail(*args):
        pytest.fail("the query reached the database")

    monkeypatch.setattr(shop, "_execute", fail)
    model = Team([UNSAFE] * 5)
    run, steps = await ask(Runner(pool, make_client(model), {"shop": shop}))
    assert (run.status, run.error_code, run.result) == ("failed", "UNSAFE_SQL", None)
    assert (run.final_sql, run.may_be_wrong) == (UNSAFE.sql, False)
    assert steps[-1].error == "Only SELECT is allowed, not DELETE."


# The fix loop


async def test_a_model_that_always_fails_gets_exactly_3_retries(pool, shop) -> None:
    model = Team([WRONG] * 10)
    run, steps = await ask(Runner(pool, make_client(model), {"shop": shop}))
    assert len(model.requests) == 4
    assert (run.status, run.error_code, run.attempts) == ("failed", "NO_ANSWER", 4)
    assert (run.model_calls, run.tokens, run.final_sql) == (5, 50, WRONG.sql)
    assert [step.agent for step in steps] == [
        "schema_linker", "clarifier", *["sql_writer", "executor"] * 4,
    ]  # fmt: skip
    assert all("nme" in step.error for step in steps[3::2])
    assert steps[8].input_summary.endswith(", attempt 4")


async def test_the_writer_sees_every_earlier_query_with_its_problem(pool, shop) -> None:
    model = Team([WRONG, UNSAFE, OSLO])
    run, _ = await ask(Runner(pool, make_client(model), {"shop": shop}))
    assert (run.status, run.attempts, run.may_be_wrong) == ("done", 3, False)
    assert run.result["rows"] == [["Ada"], ["Cy"]]

    first, second, third = (request.prompt for request in model.requests)
    assert "<attempts>" not in first
    assert f"Attempt 1: {WRONG.sql}\nProblem: no such column: nme" in second
    assert "Attempt 2" not in second
    assert f"Attempt 1: {WRONG.sql}" in third
    assert f"Attempt 2: {UNSAFE.sql}\nProblem: Only SELECT is allowed" in third


async def test_the_first_empty_result_goes_back_and_can_be_fixed(pool, shop) -> None:
    model = Team([EMPTY, OSLO])
    run, steps = await ask(Runner(pool, make_client(model), {"shop": shop}))
    assert (run.result["rows"], run.attempts) == ([["Ada"], ["Cy"]], 2)
    assert steps[3].output_summary == "0 rows"
    assert steps[3].error.startswith("The query ran but returned no rows.")
    assert "returned no rows" in model.requests[1].prompt


async def test_a_second_empty_result_is_accepted(pool, shop) -> None:
    model = Team([EMPTY, EMPTY])
    run, steps = await ask(Runner(pool, make_client(model), {"shop": shop}))
    assert (run.status, run.attempts, run.may_be_wrong) == ("done", 2, False)
    assert run.result == {"columns": ["name"], "rows": [], "truncated": False}
    assert (steps[5].output_summary, steps[5].error) == ("0 rows", None)
    assert steps[6].agent == "verifier"


async def test_when_retries_run_out_the_best_attempt_is_shown(pool, shop) -> None:
    run, _ = await ask(
        Runner(pool, make_client(Team([WRONG, EMPTY, WRONG, UNSAFE])), {"shop": shop})
    )
    assert (run.status, run.error_code, run.may_be_wrong) == ("done", None, True)
    assert (run.result["rows"], run.attempts) == ([], 4)
    assert "99" in run.final_sql  # the query that ran, not the last one


async def test_every_sequence_of_failures_ends_as_the_rules_say(pool, shop) -> None:
    def expected(sequence) -> tuple:
        for number, query in enumerate(sequence, 1):
            if query is EMPTY and EMPTY in sequence[: number - 1]:
                return "done", None, number, False
        if EMPTY in sequence:
            return "done", None, 4, True
        return "failed", "UNSAFE_SQL" if sequence[-1] is UNSAFE else "NO_ANSWER", 4, False

    async def outcome(sequence) -> tuple:
        run, _ = await ask(Runner(pool, make_client(Team(sequence)), {"shop": shop}))
        return run.status, run.error_code, run.attempts, run.may_be_wrong

    sequences = list(itertools.product([EMPTY, WRONG, UNSAFE], repeat=4))
    outcomes = await asyncio.gather(*map(outcome, sequences))
    assert outcomes == [expected(sequence) for sequence in sequences]


@pytest.mark.parametrize(
    ("best", "latest", "better"),
    [
        (None, None, None),
        (None, [], []),
        ([], None, []),
        ([1], None, [1]),
        ([1], [], [1]),  # rows are worth more than a later empty result
        ([], [2], [2]),
        ([1], [2], [2]),  # of two results with rows, the later one
    ],
)
async def test_the_best_attempt_is_the_latest_with_rows(best, latest, better) -> None:
    def result(rows):
        return None if rows is None else {"rows": rows}

    assert executor._better(result(best), result(latest)) == result(better)


async def test_a_model_outage_during_a_retry_ends_the_run(pool, shop) -> None:
    model = Team([WRONG, ModelUnavailable("Too many questions at the moment.")])
    run, steps = await ask(Runner(pool, make_client(model), {"shop": shop}))
    assert (run.status, run.error_code, run.attempts) == ("failed", "MODEL_UNAVAILABLE", 1)
    assert len(steps) == 5


async def test_an_interrupted_retry_keeps_the_count(pool, shop) -> None:
    """Stopped after 2 failures and continued: 2 more attempts, not 4."""
    reached = asyncio.Event()

    class Hanging(Team):
        async def generate(self, request):
            if len(self.requests) == 2:
                reached.set()
                await asyncio.sleep(60)
            return await super().generate(request)

    runner = Runner(pool, make_client(Hanging([WRONG] * 4)), {"shop": shop})
    run_id = await runner.start("session", "shop", QUESTION)
    work = asyncio.create_task(runner.work(run_id))
    await asyncio.wait_for(reached.wait(), 10)
    work.cancel()
    with pytest.raises(asyncio.CancelledError):
        await work

    async def save_step(number, step):
        pass

    model = Team([WRONG] * 10)
    state = await build_graph(create_checkpointer(pool)).ainvoke(
        None,
        {"configurable": {"thread_id": run_id}},
        context=RunContext(shop, make_client(model), save_step),
    )
    assert (len(model.requests), len(state["failures"]), state["steps"]) == (2, 4, 10)


# Failures outside the query


async def test_a_model_outage_ends_the_run(pool, shop) -> None:
    model = Team([ModelUnavailable("The model doesn't answer at the moment.")])
    run, [*_, step] = await ask(Runner(pool, make_client(model), {"shop": shop}))
    assert (run.status, run.error_code, run.attempts) == ("failed", "MODEL_UNAVAILABLE", 0)
    assert (step.agent, step.error) == ("sql_writer", "The model doesn't answer at the moment.")


async def test_a_bug_ends_the_run_and_its_message_stays_out_of_the_log(
    pool, shop, monkeypatch, caplog
) -> None:
    async def fail(*args):
        raise psycopg.OperationalError("cannot connect with password top-secret")

    monkeypatch.setattr(shop, "_execute", fail)
    caplog.set_level(logging.DEBUG)
    run, steps = await ask(Runner(pool, make_client(Team([OSLO])), {"shop": shop}))
    assert (run.status, run.error_code) == ("failed", "INTERNAL_ERROR")
    assert len(steps) == 3
    assert f"Run {run.id} failed: OperationalError in {__file__}" in caplog.text
    for private in ("top-secret", QUESTION):
        assert private not in caplog.text


async def test_a_number_beyond_64_bits_does_not_break_the_run(pool, postgres_shop) -> None:
    huge = WrittenQuery(plan="Big.", sql="SELECT CAST(10 AS numeric) ^ 30, 9223372036854775807, -5")
    run, steps = await ask(Runner(pool, make_client(Team([huge])), {"shop": postgres_shop}))
    assert run.result["rows"] == [["1" + "0" * 30, 2**63 - 1, -5]]
    assert steps[3].output_summary == "1 row"


async def test_an_interrupted_run_continues_after_the_last_finished_step(
    pool, shop, monkeypatch
) -> None:
    started = asyncio.Event()
    execute = shop._execute

    async def hang(*args):
        started.set()
        await asyncio.sleep(60)

    monkeypatch.setattr(shop, "_execute", hang)
    runner = Runner(pool, make_client(Team([OSLO])), {"shop": shop})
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
        context=RunContext(shop, make_client(Team([])), save_step),
    )
    assert state["result"]["rows"] == [["Ada"], ["Cy"]]
    assert saved == [(4, "executor"), (5, "verifier"), (6, "answer_writer")]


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

    runner = Runner(pool, make_client(Team(answer)), {"shop": shop})
    results = await asyncio.gather(*(ask(runner, f"Who is customer {i}?") for i in range(1, 5)))
    assert [run.result["rows"] for run, _ in results] == [[[1]], [[2]], [[3]], [[4]]]


async def test_asking_again_is_a_new_run_from_the_cache(pool, shop) -> None:
    model = Team([OSLO], tokens=42)
    runner = Runner(pool, make_client(model, pool), {"shop": shop})
    first, _ = await ask(runner)
    second, _ = await ask(runner)
    assert first.id != second.id
    assert len(model.requests) == 1
    assert (second.result, second.tokens, second.model_calls) == (first.result, 168, 4)


async def test_a_finished_run_never_changes(pool, shop) -> None:
    runner = Runner(pool, make_client(Team([OSLO])), {"shop": shop})
    run, _ = await ask(runner)
    await runner.store.finish(run.id, "INTERNAL_ERROR")
    assert await runner.store.get(run.id) == run


async def test_an_unknown_database_starts_nothing(pool, shop) -> None:
    runner = Runner(pool, make_client(Team([])), {"shop": shop})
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
