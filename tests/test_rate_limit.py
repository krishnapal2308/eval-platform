import asyncio

import pytest

from eval_platform.rate_limit import TokenBucket

pytestmark = pytest.mark.anyio


class FakeTime:
    """A clock that only moves when told to, and records the waits asked for."""

    def __init__(self) -> None:
        self.now = 0.0
        self.waits: list[float] = []

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)


def make_bucket(time: FakeTime) -> TokenBucket:
    return TokenBucket(rate=2, capacity=3, clock=lambda: time.now, sleep=time.sleep)


async def test_burst_then_evenly_spaced() -> None:
    time = FakeTime()
    bucket = make_bucket(time)

    await asyncio.gather(*(bucket.take() for _ in range(6)))

    # Three go at once, then one every half second.
    assert time.waits == [0.5, 1.0, 1.5]


async def test_refills_over_time_but_never_above_capacity() -> None:
    time = FakeTime()
    bucket = make_bucket(time)
    await asyncio.gather(*(bucket.take() for _ in range(3)))

    time.now = 0.5  # one token back
    await asyncio.gather(*(bucket.take() for _ in range(2)))
    assert time.waits == [0.5]

    time.now = 1000
    time.waits.clear()
    await asyncio.gather(*(bucket.take() for _ in range(4)))
    assert time.waits == [0.5]
