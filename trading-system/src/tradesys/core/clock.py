"""Clock abstraction.

No module other than this one may call ``datetime.now`` or ``time.time``.  Live
runs inject :class:`SystemClock`; backtests and tests inject :class:`SimClock`,
which is what makes a replay bit-for-bit reproducible.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import Protocol

from tradesys.core.timeutil import ensure_utc


class Clock(Protocol):
    def now(self) -> datetime:
        """Current wall-clock time in UTC."""
        ...

    def monotonic(self) -> float:
        """Seconds from an arbitrary origin; never goes backwards."""
        ...


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(UTC)

    def monotonic(self) -> float:
        return time.monotonic()


class VirtualClock:
    """A running clock that starts at any instant and may run faster than real time.

    The paced synthetic and replay feeds use it so that the *live* runner - tasks,
    timers, heartbeats and all - can cover days of market time in minutes.  Every
    interval the system measures (staleness, order lifetimes, reconciliation) is
    measured on this clock, so behaviour is the same at any speed.
    """

    def __init__(self, start: datetime | None = None, speed: float = 1.0) -> None:
        if speed <= 0:
            raise ValueError("speed must be positive")
        self.speed = speed
        self._start = ensure_utc(start) if start is not None else datetime.now(UTC)
        self._origin = time.monotonic()

    def now(self) -> datetime:
        return self._start + timedelta(seconds=self.monotonic())

    def monotonic(self) -> float:
        return (time.monotonic() - self._origin) * self.speed


class SimClock:
    """A clock that only moves when told to, and never backwards."""

    def __init__(self, start: datetime) -> None:
        self._now = ensure_utc(start)
        self._origin = self._now

    def now(self) -> datetime:
        return self._now

    def monotonic(self) -> float:
        return (self._now - self._origin).total_seconds()

    def set(self, value: datetime) -> None:
        value = ensure_utc(value)
        if value > self._now:
            self._now = value

    def advance(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("cannot move a clock backwards")
        self._now += timedelta(seconds=seconds)
