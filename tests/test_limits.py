"""Rate limits per IP address."""

import random
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from analyst.api import limits
from analyst.api.limits import RateLimit, client_address
from tests.server import scripted_app
from tests.test_api import API, api, app, assert_problem, ended, folder, visitor  # noqa: F401

QUESTION = {"database_id": "shop", "question": "Who lives in Oslo?"}


class Clock:
    now = 1000.0

    def __call__(self) -> float:
        return self.now


# Counting


def test_a_place_is_free_again_when_the_oldest_use_has_passed() -> None:
    clock = Clock()
    limit = RateLimit((2, 60), clock=clock)
    assert limit.use("a") == 0
    clock.now += 20.5
    assert limit.use("a") == 0
    assert limit.use("a") == 40  # 39.5, rounded up
    clock.now += 39.4
    assert limit.use("a") == 1
    clock.now += 0.1
    assert limit.use("a") == 0
    assert limit.use("a") == 21


def test_the_longest_wait_counts() -> None:
    clock = Clock()
    limit = RateLimit((2, 60), (3, 1000), clock=clock)
    for _ in range(3):
        assert limit.use("a") == 0
        clock.now += 40
    assert limit.use("a") == 880


def test_addresses_are_counted_apart() -> None:
    limit = RateLimit((1, 60), clock=Clock())
    assert [limit.use(address) for address in "aabb"] == [0, 60, 0, 60]


def test_random_uses_never_break_a_limit() -> None:
    """Compared with a count of every single use."""
    rules, chance = ((3, 10), (7, 50)), random.Random(1)  # noqa: S311
    clock = Clock()
    limit, allowed = RateLimit(*rules, clock=clock), {"a": [], "b": []}
    for _ in range(5000):
        clock.now += chance.choice((0, 1, 2, 9, 30)) * chance.random()
        address = chance.choice("ab")
        full = any(
            sum(use > clock.now - seconds for use in allowed[address]) >= uses
            for uses, seconds in rules
        )
        assert bool(limit.use(address)) == full
        if not full:
            allowed[address].append(clock.now)
    assert len(allowed["a"]) > 300


def test_addresses_are_forgotten(monkeypatch) -> None:
    clock = Clock()
    limit = RateLimit((1, 60), clock=clock)
    for number in range(100):
        limit.use(str(number))
    clock.now += 60
    limit.use("new")
    assert list(limit._used) == ["new"]

    monkeypatch.setattr(limits, "MAX_ADDRESSES", 10)
    for number in range(100):
        limit.use(str(number))
    assert list(limit._used) == [str(number) for number in range(90, 100)]


# Whose request it is


def address(client: str, *forwarded: str, trusted: int = 0) -> str:
    settings = SimpleNamespace(trusted_proxies=trusted)
    app = SimpleNamespace(state=SimpleNamespace(settings=settings))  # noqa: F811
    headers = [(b"x-forwarded-for", value.encode()) for value in forwarded]
    return client_address(
        Request({"type": "http", "client": (client, 1), "headers": headers, "app": app})
    )


def test_without_a_proxy_the_header_is_ignored() -> None:
    assert address("1.1.1.1", "9.9.9.9") == "1.1.1.1"


@pytest.mark.parametrize(
    ("forwarded", "trusted", "expected"),
    [
        (["2.2.2.2"], 1, "2.2.2.2"),
        (["9.9.9.9, 2.2.2.2"], 1, "2.2.2.2"),  # the visitor wrote 9.9.9.9
        (["9.9.9.9", "2.2.2.2"], 1, "2.2.2.2"),  # in a header of its own
        (["9.9.9.9, 2.2.2.2,3.3.3.3"], 2, "2.2.2.2"),
        (["3.3.3.3"], 2, "1.1.1.1"),  # fewer entries than proxies: nothing to trust
        ([], 1, "1.1.1.1"),
    ],
)
def test_only_the_entry_of_the_own_proxy_counts(forwarded, trusted, expected) -> None:
    assert address("1.1.1.1", *forwarded, trusted=trusted) == expected


def test_an_ipv6_network_counts_as_one_visitor() -> None:
    assert address("2001:db8:1:2:3::4") == address("2001:db8:1:2:ffff::1") == "2001:db8:1:2::/64"
    assert address("2001:db8:1:3::4") != address("2001:db8:1:2::4")
    assert address("::ffff:1.2.3.4") == address("1.2.3.4") == "1.2.3.4"


# The API


@pytest.fixture
def limited(app, folder, monkeypatch):  # noqa: F811
    """The app with the limits it has by default."""
    for name in ("QUESTIONS_PER_MINUTE", "UPLOADS_PER_HOUR"):
        monkeypatch.delenv(name)
    with TestClient(
        scripted_app(folder, monkeypatch.setattr), base_url="http://testserver" + API
    ) as client:
        yield client


def assert_limited(response, at_most: int) -> None:
    assert_problem(response, "RATE_LIMITED")
    assert 0 < int(response.headers["retry-after"]) <= at_most
    assert "Try again in" in response.json()["detail"]


@pytest.mark.docker
def test_the_sixth_question_in_a_minute_is_refused(limited) -> None:
    # What is refused anyway doesn't count
    for body in ({}, {**QUESTION, "database_id": "x"}, {**QUESTION, "previous_run_id": "x"}):
        for _ in range(3):
            assert_problem(limited.post("/questions", json=body), "VALIDATION_FAILED")
    first = limited.post("/questions", json={**QUESTION, "question": "Who lives in a city?"})
    for _ in range(4):
        assert limited.post("/questions", json=QUESTION).status_code == 202
    assert_limited(limited.post("/questions", json=QUESTION), 60)
    # A new session doesn't help, and neither does a made-up address
    headers = {"X-Forwarded-For": "9.9.9.9"}
    assert_limited(visitor(limited).post("/questions", json=QUESTION, headers=headers), 60)
    # Everything else still works, also the answer to a clarifying question
    run_id = first.json()["run_id"]
    assert ended(limited, run_id).json()["status"] == "waiting"
    assert limited.post(f"/runs/{run_id}/clarify", json={"answer": "Rome"}).status_code == 202
    assert ended(limited, run_id).json()["rows"] == [["Bo"]]


@pytest.mark.docker
def test_questions_sent_at_the_same_moment(limited) -> None:
    with ThreadPoolExecutor(12) as threads:
        sent = [threads.submit(limited.post, "/questions", json=QUESTION) for _ in range(12)]
    codes = [response.result().status_code for response in sent]
    assert (codes.count(202), codes.count(429)) == (5, 7)


@pytest.mark.docker
def test_40_questions_a_day(limited, monkeypatch) -> None:
    clock = Clock()
    monkeypatch.setattr(limited.app.state.question_limit, "_clock", clock)
    for _ in range(40):
        assert limited.post("/questions", json=QUESTION).status_code == 202
        clock.now += 60
    response = limited.post("/questions", json=QUESTION)
    assert_problem(response, "RATE_LIMITED")
    assert int(response.headers["retry-after"]) == 24 * 60 * 60 - 40 * 60
    assert response.json()["detail"].endswith("Try again in 24 hours.")


@pytest.mark.docker
def test_the_sixth_upload_in_an_hour_is_refused(limited) -> None:
    def upload(content: bytes):
        return limited.post("/databases/upload", files={"file": ("a.csv", content)})

    for content in (b"a\n1\n", b"", b"a\n1\n", b"a\n1\n", b"a\n1\n"):  # an unusable one counts
        assert upload(content).status_code in (201, 400)
    assert_limited(upload(b"a\n1\n"), 3600)
    assert limited.post("/questions", json=QUESTION).status_code == 202
