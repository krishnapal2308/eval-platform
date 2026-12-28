import asyncio
import time
from collections.abc import Awaitable, Callable


class TokenBucket:
    """Allows bursts of up to `capacity` calls, and `rate` calls per second after that.

    The clock and sleep are parameters so tests don't have to wait.
    """

    def __init__(
        self,
        rate: float,
        capacity: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._rate = rate
        self._capacity = capacity
        self._clock = clock
        self._sleep = sleep
        self._tokens = float(capacity)
        self._updated = clock()

    async def take(self) -> None:
        """Take one token, waiting for it if the bucket is empty."""
        now = self._clock()
        refill = (now - self._updated) * self._rate
        self._tokens = min(self._capacity, self._tokens + refill)
        self._updated = now
        # Going below zero books a future token, so each waiter gets a later slot.
        # No lock needed: nothing above this line awaits, so no other task can cut in.
        self._tokens -= 1
        if self._tokens < 0:
            await self._sleep(-self._tokens / self._rate)
