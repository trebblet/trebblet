"""Bounded in-memory history of closed bars."""

from __future__ import annotations

from collections import deque
from collections.abc import Iterator
from itertools import islice

from tradesys.core.errors import DataIntegrityError
from tradesys.core.types import Bar, Timeframe


class BarSeries:
    """Append-only ring buffer of *closed* bars for one symbol and timeframe.

    Forming bars can never be appended, which is the structural guarantee that
    nothing derived from this series repaints.
    """

    __slots__ = ("_bars", "symbol", "timeframe")

    def __init__(self, symbol: str, timeframe: Timeframe, maxlen: int) -> None:
        self.symbol = symbol
        self.timeframe = timeframe
        self._bars: deque[Bar] = deque(maxlen=maxlen)

    def append(self, bar: Bar) -> None:
        if not bar.is_closed:
            raise DataIntegrityError("forming bars must never enter history")
        if bar.symbol != self.symbol or bar.timeframe is not self.timeframe:
            raise DataIntegrityError(f"bar {bar.symbol}/{bar.timeframe} does not belong to this series")
        if self._bars and bar.close_ts <= self._bars[-1].close_ts:
            raise DataIntegrityError("bars must be appended in strictly increasing time order")
        self._bars.append(bar)

    def __len__(self) -> int:
        return len(self._bars)

    def __iter__(self) -> Iterator[Bar]:
        return iter(self._bars)

    def __getitem__(self, index: int) -> Bar:
        return self._bars[index]

    @property
    def last(self) -> Bar | None:
        return self._bars[-1] if self._bars else None

    def tail(self, n: int) -> list[Bar]:
        """The most recent ``n`` bars, oldest first."""
        if n <= 0:
            return []
        size = len(self._bars)
        return list(islice(self._bars, max(size - n, 0), size))

    def closes(self, n: int) -> list[float]:
        return [b.close for b in self.tail(n)]

    def highs(self, n: int) -> list[float]:
        return [b.high for b in self.tail(n)]

    def lows(self, n: int) -> list[float]:
        return [b.low for b in self.tail(n)]
