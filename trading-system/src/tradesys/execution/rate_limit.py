"""Client-side token bucket.

Stays under the venue's request limit *before* the venue has to say so; a 429
that arrives anyway freezes the bucket for the advertised retry interval.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable

from tradesys.core.errors import RateLimited

Sleep = Callable[[float], Awaitable[None]]
Monotonic = Callable[[], float]


class TokenBucket:
    def __init__(
        self,
        rate_per_s: float,
        burst: int,
        monotonic: Monotonic,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        if rate_per_s <= 0 or burst < 1:
            raise ValueError("rate and burst must be positive")
        self._rate = rate_per_s
        self._burst = float(burst)
        self._monotonic = monotonic
        self._sleep = sleep
        self._tokens = float(burst)
        self._stamp = monotonic()
        self._frozen_until = 0.0

    def _refill(self) -> float:
        now = self._monotonic()
        # Time spent frozen earns no tokens: after a penalty the bucket ramps up from empty.
        elapsed = max(0.0, now - max(self._stamp, self._frozen_until))
        self._stamp = now
        self._tokens = min(self._burst, self._tokens + elapsed * self._rate)
        return now

    def wait_time(self) -> float:
        """Seconds until one token is available (0 when a call may go now)."""
        now = self._refill()
        wait = max(0.0, self._frozen_until - now)
        if self._tokens < 1.0:
            wait += (1.0 - self._tokens) / self._rate
        return wait

    def try_acquire(self) -> bool:
        if self.wait_time() > 0.0:
            return False
        self._tokens -= 1.0
        return True

    async def acquire(self, max_wait_s: float) -> None:
        """Take one token, waiting up to ``max_wait_s``.  Raises :class:`RateLimited` otherwise."""
        waited = 0.0
        while True:
            wait = self.wait_time()
            if wait <= 0.0:
                self._tokens -= 1.0
                return
            if waited + wait > max_wait_s:
                raise RateLimited(
                    f"local rate limit: next slot in {wait:.2f}s exceeds the {max_wait_s:.2f}s budget",
                    retry_after_s=wait,
                )
            await self._sleep(wait)
            waited += wait

    def penalize(self, seconds: float) -> None:
        """Freeze the bucket after the venue signalled a rate limit."""
        self._refill()
        self._tokens = 0.0
        self._frozen_until = max(self._frozen_until, self._monotonic() + max(0.0, seconds))
