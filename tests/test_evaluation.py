"""The evaluation: scoring, stopping and continuing, with a fake model on a small database."""

import asyncio
import datetime
import json
import sqlite3
import subprocess
from collections import Counter
from collections.abc import AsyncIterator

import pytest
from psycopg_pool import AsyncConnectionPool

from analyst.agents import schema_linker
from analyst.agents.sql_writer import WrittenQuery
from analyst.agents.verifier import Verdict
from analyst.databases.sqlite import SqliteDatabase
from analyst.llm.cache import AnswerCache
from analyst.llm.client import ModelClient
from analyst.llm.fake import FakeModel
from analyst.llm.model import DailyQuotaUsedUp, ModelUnavailable
from analyst.llm.replies import find_sql
from analyst.llm.throttle import Throttle
from analyst.storage.migrate import migrate
from eval import score
from eval.linking import used_columns
from eval.questions import DATA, Question, load_questions, open_database, pick
from eval.run import Evaluation, current_commit, setup_names
from eval.score import correct_rows, is_correct, same_set
from eval.setups import predict
from eval.store import EvalStore
from tests.shop import SHOP

pytestmark = pytest.mark.anyio

CORRECT = "SELECT name FROM customer WHERE id = {}"
LEVELS = ("simple", "moderate", "challenging")


def question(number: int) -> Question:
    """Questions 0 to 19 ask for the customers 1 to 4 in turn."""
    return Question(
        id=number,
        database="shop",
        text=f"Question {number}: who is customer {number % 4 + 1}?",
        hint="Customers have an id." if number % 2 else "",
        correct_sql=CORRECT.format(number % 4 + 1),
        difficulty=LEVELS[number % 3],
        bird_prompt=f"BIRD prompt {number}: who is customer {number % 4 + 1}?",
    )


QUESTIONS = [question(number) for number in range(20)]


def solve(request) -> WrittenQuery | str:
    """A model that gets every fifth question wrong."""
    text = request.prompt.split("uestion ")[-1] if request.system else request.prompt[12:]
    number = int(text.split(":")[0])
    sql = CORRECT.format(99 if number % 5 == 0 else number % 4 + 1)
    if request.system:
        return WrittenQuery(plan="By id.", sql=sql)
    return f"First I think.\n```sql\nSELECT 1\n```\nBetter:\n```sql\n{sql};\n```"


@pytest.fixture
def shop(tmp_path) -> SqliteDatabase:
    path = tmp_path / "shop.sqlite"
    with sqlite3.connect(path) as db:
        db.executescript(SHOP)
    db.close()
    return SqliteDatabase("shop", path)


@pytest.fixture
async def pool(empty_database) -> AsyncIterator[AsyncConnectionPool]:
    migrate(empty_database)
    async with AsyncConnectionPool(empty_database, min_size=1, max_size=5) as pool:
        yield pool


def make_client(model: FakeModel, pool: AsyncConnectionPool | None = None) -> ModelClient:
    async def none_today(start: datetime.datetime) -> int:
        return 0

    cache = AnswerCache(pool) if pool else None
    return ModelClient(model, Throttle(1000, 1000, none_today), cache)


# Scoring


@pytest.mark.parametrize(
    ("rows", "expected", "same"),
    [
        ([(1,), (2,)], [(2,), (1,)], True),  # the order of rows doesn't matter
        ([(1,), (1,), (2,)], [(1,), (2,)], True),  # nor do repeated rows
        ([(1.0,)], [(1,)], True),
        ([], [], True),
        ([(1,)], [(1,), (2,)], False),
        ([(1,), (2,)], [(1,)], False),
        ([(1, 2)], [(2, 1)], False),  # the order of columns does
        ([("1",)], [(1,)], False),
        ([(None,)], [], False),
        ([("a",)], [("A",)], False),
    ],
)
async def test_same_set_gives_the_verdict_of_birds_scorer(rows, expected, same) -> None:
    assert same_set(rows, frozenset(expected)) is same
    assert (set(rows) == set(expected)) is same  # BIRD's own comparison


async def test_a_huge_wrong_result_is_not_kept_in_memory() -> None:
    def endless():
        yield (1,)
        yield (2,)
        pytest.fail("reading went on after a wrong row")

    assert not same_set(endless(), frozenset([(1,)]))


async def test_scoring_ignores_the_apps_row_limit(shop) -> None:
    long = (
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 3000)"
        " SELECT i FROM n"
    )
    expected = await correct_rows(shop.path, long)
    assert len(expected) == 3000
    assert await is_correct(shop, long, expected)
    assert not await is_correct(shop, f"{long} LIMIT 1000", expected)


@pytest.mark.parametrize(
    "sql",
    ["DELETE FROM customer", "SELECT nme FROM customer", "", "SELECT name FROM sqlite_master"],
)
async def test_unsafe_and_failing_queries_are_wrong(shop, sql) -> None:
    assert not await is_correct(shop, sql, frozenset())


async def test_a_query_that_takes_too_long_is_wrong(shop, monkeypatch) -> None:
    monkeypatch.setattr(score, "TIME_LIMIT_SECONDS", 0.2)
    endless = (
        "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT count(*) FROM n"
    )
    assert not await is_correct(shop, endless, frozenset([(1,)]))


@pytest.mark.slow
async def test_birds_own_correct_sql_scores_full_marks() -> None:
    """All 500 questions if all databases are there; at least one database."""
    questions = [q for q in load_questions() if (DATA / "databases" / q.database).exists()]
    assert questions
    databases = {name: open_database(name) for name in {q.database for q in questions}}
    two_at_a_time = asyncio.Semaphore(2)

    async def scored(q: Question) -> bool:
        async with two_at_a_time:
            database = databases[q.database]
            expected = await correct_rows(database.path, q.correct_sql)
            return await is_correct(database, q.correct_sql, expected)

    verdicts = await asyncio.gather(*map(scored, questions))
    assert [q.id for q, right in zip(questions, verdicts, strict=True) if not right] == []


# Questions


async def test_the_benchmark_is_the_expected_one() -> None:
    questions = load_questions()
    assert [q.id for q in questions] == list(range(500))
    assert Counter(q.difficulty for q in questions) == {
        "simple": 8, "moderate": 32, "challenging": 460,
    }  # fmt: skip
    for q in questions:
        assert q.text in q.bird_prompt
        assert q.hint in q.bird_prompt
        assert q.correct_sql not in q.bird_prompt


async def test_a_small_selection_is_fixed_and_covers_every_database() -> None:
    questions = load_questions()
    assert [q.id for q in pick(questions, 20)] == list(range(0, 500, 25))
    assert len({q.database for q in pick(questions, 20)}) == 11
    assert pick(questions, 1000) == questions


# Setups


@pytest.mark.parametrize(
    ("reply", "sql"),
    [
        ("```sql\nSELECT 1\n```", "SELECT 1"),
        ("Draft:\n```sql\nSELECT 1\n```\nFinal:\n```SQL\nSELECT 2;\n```\nDone.", "SELECT 2;"),
        ("```\nSELECT 1\n```", "SELECT 1"),
        ("```sql\nSELECT 1", "SELECT 1"),  # the reply was cut off
        ("```sql\nSELECT 1\n```\n```sql\n\n```", "SELECT 1"),
        ("I can't answer this.", None),
        ("", None),
    ],
)
async def test_the_final_query_is_found_in_a_reply(reply, sql) -> None:
    assert find_sql(reply) == sql


async def test_setup_p_sends_birds_prompt_unchanged(shop) -> None:
    model = FakeModel(solve, tokens=7)
    prediction = await predict("P", QUESTIONS[1], shop, make_client(model), 1)
    [request] = model.requests
    assert (request.system, request.schema) == (None, None)
    assert request.prompt == QUESTIONS[1].bird_prompt
    assert prediction.sql == "SELECT name FROM customer WHERE id = 2;"
    assert (prediction.attempts, prediction.model_calls, prediction.tokens) == (1, 1, 7)


async def test_setup_a_writes_once_with_the_hint_and_never_retries(shop) -> None:
    wrong = WrittenQuery(plan="Guess.", sql="SELECT nme FROM customer")
    model = FakeModel([wrong])
    prediction = await predict("A", QUESTIONS[1], shop, make_client(model), 1)
    [request] = model.requests
    assert "Hint: Customers have an id." in request.prompt
    assert '"customer_id"' in request.prompt  # the full schema
    assert (prediction.sql, prediction.attempts) == (wrong.sql, 1)


async def test_the_query_is_scored_as_the_model_wrote_it(shop) -> None:
    written = WrittenQuery(plan="All.", sql="SELECT name FROM customer")
    prediction = await predict("A", QUESTIONS[0], shop, make_client(FakeModel([written])), 1)
    assert prediction.first_sql == prediction.sql == written.sql  # no added LIMIT


@pytest.mark.parametrize("setup", ["P", "A"])
async def test_an_unsafe_query_is_counted(shop, setup) -> None:
    sql = "DELETE FROM customer"
    reply = f"```sql\n{sql}\n```" if setup == "P" else WrittenQuery(plan="Delete.", sql=sql)
    prediction = await predict(setup, QUESTIONS[0], shop, make_client(FakeModel([reply])), 1)
    assert (prediction.sql, prediction.attempts, prediction.unsafe_attempts) == (sql, 1, 1)


@pytest.mark.parametrize("setup", ["P", "A"])
async def test_a_useless_reply_is_a_wrong_answer_not_an_outage(shop, setup) -> None:
    prediction = await predict(setup, QUESTIONS[0], shop, make_client(FakeModel(["", ""])), 1)
    assert (prediction.sql, prediction.attempts) == (None, 0)
    assert (prediction.model_calls, prediction.tokens) == (2, 20)


async def test_setup_b_adds_only_the_schema_linker(shop, monkeypatch) -> None:
    monkeypatch.setattr(schema_linker, "MAX_WHOLE_COLUMNS", 0)
    choice = schema_linker.Choice(tables=[{"table": "customer", "columns": ["name"]}])
    wrong = WrittenQuery(plan="Guess.", sql="SELECT nme FROM customer")
    model = FakeModel([choice, wrong], tokens=5)
    prediction = await predict("B", QUESTIONS[0], shop, make_client(model), 1)
    assert (prediction.sql, prediction.attempts) == (wrong.sql, 1)
    assert (prediction.model_calls, prediction.tokens) == (2, 10)
    assert '"order"' not in model.requests[1].prompt


REFUSED = Verdict(problem="The name of the customer is missing.", passes=False)
IDS = WrittenQuery(plan="Ids.", sql="SELECT id FROM customer")
NAMES = WrittenQuery(plan="Names.", sql="SELECT name FROM customer")


async def test_setup_c_adds_the_fix_loop(shop) -> None:
    wrong = WrittenQuery(plan="Guess.", sql="SELECT nme FROM customer")
    model = FakeModel([wrong, IDS])
    prediction = await predict("C", QUESTIONS[0], shop, make_client(model), 1)
    assert (prediction.first_sql, prediction.sql) == (wrong.sql, IDS.sql)
    assert (prediction.attempts, prediction.model_calls) == (2, 2)  # nobody verifies


async def test_setup_d_adds_the_verifier_but_no_answer(shop) -> None:
    passed = Verdict(problem="", passes=True)
    model = FakeModel([IDS, REFUSED, NAMES, passed], tokens=5)
    prediction = await predict("D", QUESTIONS[1], shop, make_client(model), 1)
    assert (prediction.first_sql, prediction.sql) == (IDS.sql, NAMES.sql)
    assert (prediction.attempts, prediction.unsafe_attempts) == (2, 0)
    assert (prediction.model_calls, prediction.tokens) == (4, 20)
    assert "Hint: Customers have an id." in model.requests[1].prompt


async def test_an_outage_of_the_verifier_is_not_an_answer(shop) -> None:
    model = FakeModel([IDS, ModelUnavailable("down")])
    with pytest.raises(ModelUnavailable):
        await predict("D", QUESTIONS[0], shop, make_client(model), 1)


async def test_the_columns_a_query_reads(shop) -> None:
    sql = (
        'WITH o AS (SELECT customer_id AS c FROM "order" WHERE total > 5)'
        " SELECT count(*), max(a.name) FROM o JOIN customer AS a ON a.id = o.c"
    )
    assert used_columns(shop.path, sql) == {
        ("order", "customer_id"), ("order", "total"), ("customer", "id"), ("customer", "name"),
    }  # fmt: skip


# Passes


@pytest.fixture
def evaluate(pool, shop, tmp_path):
    """Starts the runner as a new process would: only the database is remembered."""

    async def start(model: FakeModel, setup="A", sample=1, questions=QUESTIONS, commit="abc"):
        evaluation = Evaluation(
            make_client(model, pool), EvalStore(pool), QUESTIONS, commit,
            lambda name: shop, tmp_path / "results",
        )  # fmt: skip
        return await evaluation.run_pass(setup, sample, questions)

    return start


async def rows(pool, query: str) -> list[tuple]:
    async with pool.connection() as db:
        return await (await db.execute(query)).fetchall()


def stops_after(calls: int, error: Exception) -> FakeModel:
    model = FakeModel([])
    model._answer = lambda request: error if len(model.requests) > calls else solve(request)
    return model


@pytest.mark.docker
@pytest.mark.parametrize("setup", ["P", "A"])
async def test_a_pass_stopped_halfway_continues_without_a_repeated_call(
    evaluate, pool, tmp_path, setup
) -> None:
    first = stops_after(10, DailyQuotaUsedUp("The daily quota of the model is used up."))
    assert not await evaluate(first, setup)
    assert await rows(pool, "SELECT count(*) FROM eval_items") == [(10,)]
    assert await rows(pool, "SELECT finished_at, limits_hit->0->>'reason' FROM eval_runs") == [
        (None, "The daily quota of the model is used up.")
    ]
    assert not (tmp_path / "results").exists()

    second = FakeModel(solve)
    assert await evaluate(second, setup)
    answered = {request.prompt for request in first.requests[:10]}
    assert len(second.requests) == 10
    assert answered.isdisjoint(request.prompt for request in second.requests)

    [row] = await rows(
        pool,
        "SELECT correct_simple, correct_moderate, correct_challenging, median_calls,"
        " finished_at IS NOT NULL FROM eval_runs",
    )
    right = [q for q in QUESTIONS if q.id % 5]
    assert row[:3] == tuple(sum(q.difficulty == level for q in right) for level in LEVELS)
    assert row[3:] == (1, True)
    [path] = (tmp_path / "results").iterdir()
    results = json.loads(path.read_text())
    assert path.name == f"{setup}_fake_1.json"
    assert [item["question_id"] for item in results["items"]] == list(range(20))
    assert sum(item["correct"] for item in results["items"]) == 16


@pytest.mark.docker
async def test_an_answer_is_kept_even_if_the_runner_dies_before_scoring_it(
    evaluate, pool, monkeypatch
) -> None:
    async def die(*args):
        raise KeyboardInterrupt

    model = FakeModel(solve)
    with monkeypatch.context() as patch:
        patch.setattr("eval.run.is_correct", die)
        with pytest.raises(KeyboardInterrupt):
            await evaluate(model)
    assert await rows(pool, "SELECT count(*) FROM eval_items") == [(0,)]
    assert await evaluate(model)
    assert len(model.requests) == 20  # not 21


@pytest.mark.docker
async def test_a_few_questions_first_and_the_rest_later(evaluate, pool, tmp_path) -> None:
    model = FakeModel(solve)
    assert await evaluate(model, questions=pick(QUESTIONS, 4))
    assert len(model.requests) == 4
    assert not (tmp_path / "results").exists()  # not a complete pass
    assert await evaluate(model)
    assert len(model.requests) == 20
    assert (tmp_path / "results").exists()


@pytest.mark.docker
async def test_a_question_with_a_useless_reply_is_not_asked_again(evaluate, pool) -> None:
    """Such a reply isn't in the cache, so only the finished question prevents a new call."""

    def useless_once(request):
        return "" if "Question 1:" in request.prompt else solve(request)

    assert await evaluate(FakeModel(useless_once), questions=QUESTIONS[:4])
    model = FakeModel(solve)
    assert await evaluate(model, questions=QUESTIONS[:4])
    assert model.requests == []
    assert await rows(pool, "SELECT correct FROM eval_items WHERE question_id = 1") == [(False,)]


@pytest.mark.docker
async def test_an_outage_is_not_a_wrong_answer(evaluate, pool) -> None:
    def shaky(request):
        return ModelUnavailable("down") if "Question 7:" in request.prompt else solve(request)

    assert not await evaluate(FakeModel(shaky))
    assert await rows(pool, "SELECT count(*) FROM eval_items") == [(19,)]
    model = FakeModel(solve)
    assert await evaluate(model)
    assert len(model.requests) == 1


@pytest.mark.docker
async def test_a_long_outage_stops_the_pass(evaluate) -> None:
    model = stops_after(5, ModelUnavailable("down"))
    assert not await evaluate(model)
    assert len(model.requests) == 5 + 3


@pytest.mark.docker
async def test_passes_that_measure_different_things_are_never_mixed(evaluate, pool) -> None:
    model = FakeModel(solve)
    some = pick(QUESTIONS, 4)
    await evaluate(model, questions=some)
    await evaluate(model, questions=some, sample=2)  # asks again: its own answers
    assert len(model.requests) == 8
    await evaluate(model, questions=some, commit="def")  # new code, same prompts: from the cache
    assert len(model.requests) == 8
    await evaluate(model, questions=some, commit="abc-dirty")
    await evaluate(model, questions=some, commit="abc-dirty")  # may be different code each time
    assert await rows(pool, "SELECT count(*) FROM eval_runs") == [(5,)]


async def test_the_measured_commit_shows_uncommitted_code(tmp_path) -> None:
    def git(*arguments):
        subprocess.run(  # noqa: S603
            ["git", "-C", tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", *arguments],  # noqa: S607
            check=True, capture_output=True,
        )  # fmt: skip

    git("init")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("1")
    git("add", ".")
    git("commit", "-m", "first", "--no-gpg-sign")
    clean = current_commit(tmp_path)
    assert len(clean) == 40
    (tmp_path / "eval" / "results").mkdir(parents=True)
    (tmp_path / "eval" / "results" / "A.json").write_text("{}")
    (tmp_path / "README.md").write_text("text")
    assert current_commit(tmp_path) == clean  # results and texts don't change the score
    (tmp_path / "src" / "a.py").write_text("2")
    assert current_commit(tmp_path) == f"{clean}-dirty"


async def test_setup_names() -> None:
    assert setup_names("P,A") == ["P", "A"]
    assert setup_names("all") == ["P", "A", "B", "C", "D", "E"]
    with pytest.raises(Exception, match="unknown: X"):
        setup_names("A,X")
