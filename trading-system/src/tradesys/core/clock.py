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
