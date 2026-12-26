import psycopg
import pytest
import sqlalchemy

from analyst.storage.migrate import migrate

HEX = "0123456789abcdef" * 2
RUN = f"r_{HEX}"
HASH = HEX * 2


def test_gives_up_when_the_database_never_answers() -> None:
    with pytest.raises(sqlalchemy.exc.OperationalError) as error:
        migrate("postgresql://analyst:top-secret@127.0.0.1:1/app", wait_seconds=0)
    assert "top-secret" not in str(error.value)


@pytest.mark.docker
def test_migrations_run_on_an_empty_database_and_again(empty_database) -> None:
    migrate(empty_database)
    migrate(empty_database)
    with psycopg.connect(empty_database) as db:
        tables = db.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        assert {name for (name,) in tables} == {
            "alembic_version",
            "runs",
            "run_steps",
            "uploads",
            "feedback",
            "llm_cache",
            "eval_runs",
            "eval_items",
            # LangGraph's own
            "checkpoint_migrations",
            "checkpoints",
            "checkpoint_blobs",
            "checkpoint_writes",
        }


@pytest.fixture
def db(empty_database):
    migrate(empty_database)
    with psycopg.connect(empty_database, autocommit=True) as db:
        yield db


def insert(db: psycopg.Connection, table: str, **values) -> None:
    names = ", ".join(values)
    places = ", ".join(["%s"] * len(values))
    db.execute(f"INSERT INTO {table} ({names}) VALUES ({places})", list(values.values()))


def add_run(db: psycopg.Connection, **values) -> None:
    defaults = {"id": RUN, "session_id": "s", "database_id": "d", "question": "q", "model": "m"}
    insert(db, "runs", **(defaults | values))


ITEM = {
    "question_id": 0,
    "first_correct": False,
    "correct": True,
    "model_calls": 4,
    "tokens": 1,
    "ms": 1,
}
EVAL_RUN = {
    "id": f"e_{HEX}",
    "setup": "E",
    "dataset_commit": "c",
    "model": "m",
    "sample": 1,
    "git_commit": "g",
    "thinking_level": "low",
}


@pytest.mark.docker
def test_database_refuses_values_that_break_a_rule(db) -> None:
    upload = {"id": f"u_{HEX}", "session_id": "s", "name": "n", "file_path": "f", "size_bytes": 1}
    cache = {"prompt_hash": HASH, "model": "m", "response": "{}", "tokens": 1, "ms": 1}
    run = {"id": RUN, "session_id": "s", "database_id": "d", "question": "q", "model": "m"}
    # Each valid row is accepted, so a refusal below has only the reason that is tested
    valid = {"runs": run, "uploads": upload, "eval_runs": EVAL_RUN}
    valid["llm_cache"] = cache | {"purpose": "eval", "sample": 1}
    for table, row in valid.items():
        insert(db, table, **row)
        db.execute(f"DELETE FROM {table}")
    insert(db, "eval_runs", **EVAL_RUN)
    valid["eval_items"] = ITEM | {"eval_run_id": EVAL_RUN["id"], "attempts": 1}

    broken = [
        ("runs", {"id": "r_1"}),
        ("runs", {"question": ""}),
        ("runs", {"question": "x" * 501}),
        ("runs", {"status": "paused"}),
        ("runs", {"attempts": 5}),
        ("runs", {"status": "waiting"}),
        ("runs", {"status": "failed"}),
        ("runs", {"status": "done", "error_code": "NO_ANSWER"}),
        ("uploads", {"size_bytes": 0}),
        ("uploads", {"expires_at": "2999-01-01"}),
        ("llm_cache", {"purpose": "demo"}),
        ("llm_cache", {"sample": 0}),
        ("llm_cache", {"prompt_hash": "abc"}),
        ("eval_runs", {"setup": "F"}),
        ("eval_runs", {"sample": 4}),
        ("eval_items", {"attempts": 5}),
        ("eval_items", {"unsafe_attempts": 2}),
    ]
    for table, change in broken:
        with pytest.raises(psycopg.errors.CheckViolation):
            insert(db, table, **(valid[table] | change))
            pytest.fail(f"{table} accepted {change}")


@pytest.mark.docker
def test_deleting_a_run_deletes_its_steps_and_keeps_feedback_and_follow_ups(db) -> None:
    follow_up = f"r_{HEX[::-1]}"
    add_run(db)
    add_run(db, id=follow_up, previous_run_id=RUN)
    insert(db, "run_steps", run_id=RUN, step=1, agent="sql_writer")
    insert(db, "feedback", run_id=RUN, correct=False, question="q")

    db.execute("DELETE FROM runs WHERE id = %s", [RUN])

    assert db.execute("SELECT count(*) FROM run_steps").fetchone() == (0,)
    assert db.execute("SELECT run_id, question FROM feedback").fetchone() == (RUN, "q")
    assert db.execute("SELECT id, previous_run_id FROM runs").fetchall() == [(follow_up, None)]


@pytest.mark.docker
@pytest.mark.parametrize("table", ["run_steps", "feedback", "llm_cache"])
def test_duplicates_are_refused(db, table) -> None:
    add_run(db)
    row = {
        "run_steps": {"run_id": RUN, "step": 1, "agent": "a"},
        "feedback": {"run_id": RUN, "correct": True, "question": "q"},
        "llm_cache": {
            "prompt_hash": HASH,
            "model": "m",
            "sample": 0,
            "purpose": "demo",
            "response": "{}",
            "tokens": 1,
            "ms": 1,
        },
    }[table]
    insert(db, table, **row)
    with pytest.raises(psycopg.errors.UniqueViolation):
        insert(db, table, **row)
