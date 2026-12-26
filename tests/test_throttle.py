import asyncio
import datetime

import pytest

from analyst.llm import throttle as throttle_module
from analyst.llm.model import DailyQuotaUsedUp, ModelUnavailable
from analyst.llm.throttle import Throttle, quota_day_start

pytestmark = pytest.mark.anyio


class Clock:
    """Time that only moves when somebody sleeps."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch) -> Clock:
    clock = Clock()
    monkeypatch.setattr(throttle_module.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(throttle_module.asyncio, "sleep", clock.sleep)
    return clock


async def none_today(start: datetime.datetime) -> int:
    return 0


async def test_never_more_than_the_limit_in_any_60_seconds(clock) -> None:
    throttle = Throttle(3, 100, none_today)
    starts = []
    for _ in range(10):
        await throttle.wait_for_place()
        starts.append(clock.now)
        clock.now += 7
    assert all(later - earlier >= 60 for earlier, later in zip(starts, starts[3:], strict=False))
    assert starts[:4] == [1000, 1007, 1014, 1060]


async def test_a_visitor_is_not_kept_waiting(clock) -> None:
    throttle = Throttle(1, 100, none_today, max_wait=30)
    await throttle.wait_for_place()
    with pytest.raises(ModelUnavailable):
        await throttle.wait_for_place()
    assert clock.now == 1000  # refused at once, not after 30 seconds
    clock.now += 31
    await throttle.wait_for_place()
    assert clock.now == 1060


async def test_a_visitor_behind_others_gives_up_too() -> None:
    async def slow_count(start: datetime.datetime) -> int:
        await asyncio.sleep(5)
        return 0

    throttle = Throttle(1, 100, slow_count, max_wait=0.1)
    results = await asyncio.gather(
        *(throttle.wait_for_place() for _ in range(3)), return_exceptions=True
    )
    assert [type(result) for result in results] == [ModelUnavailable] * 3


async def test_daily_limit_counts_calls_from_before_a_restart(clock) -> None:
    async def three_today(start: datetime.datetime) -> int:
        return 3

    throttle = Throttle(100, 5, three_today)
    await throttle.wait_for_place()
    await throttle.wait_for_place()
    with pytest.raises(DailyQuotaUsedUp):
        await throttle.wait_for_place()


async def test_a_new_day_starts_a_new_count(clock, monkeypatch) -> None:
    day = quota_day_start()
    monkeypatch.setattr(throttle_module, "quota_day_start", lambda: day)
    throttle = Throttle(100, 1, none_today)
    await throttle.wait_for_place()
    with pytest.raises(DailyQuotaUsedUp):
        await throttle.wait_for_place()
    day += datetime.timedelta(days=1)
    await throttle.wait_for_place()


@pytest.mark.parametrize(
    ("now", "start"),
    [
        ("2026-12-26T07:59:00+00:00", "2026-12-25T08:00:00+00:00"),  # winter: UTC-8
        ("2026-12-26T08:00:00+00:00", "2026-12-26T08:00:00+00:00"),
        ("2026-07-01T07:00:00+00:00", "2026-07-01T07:00:00+00:00"),  # summer: UTC-7
    ],
)
async def test_the_day_starts_at_midnight_pacific(now, start) -> None:
    parse = datetime.datetime.fromisoformat
    assert quota_day_start(parse(now)) == parse(start)
