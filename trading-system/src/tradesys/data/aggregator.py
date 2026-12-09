"""Aggregation of closed base-timeframe bars into higher timeframes.

The same aggregator runs live and in replay, so a strategy on H1 sees exactly
the bars it was backtested on.  A higher-timeframe bar is emitted only once the
base bar that completes its bucket has *closed*; nothing here ever exposes a
forming bar as a closed one.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from tradesys.core.timeutil import from_ms, to_ms
from tradesys.core.types import Bar, Timeframe
from tradesys.data.sessions import TradingCalendar

_ROLLOVER_ALIGNED = (Timeframe.H4, Timeframe.D1)


@dataclass(slots=True)
class _Bucket:
    open_ts: datetime
    close_ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    count: int
    partial_input: bool


class BarAggregator:
    """Builds every configured higher timeframe from one base timeframe.

    Intraday buckets up to H1 are aligned to the UTC epoch.  H4 and D1 buckets
    are aligned to the trading-day rollover, matching how FX venues publish them.
    """

    def __init__(self, base: Timeframe, targets: Sequence[Timeframe], calendar: TradingCalendar) -> None:
        for tf in targets:
            if tf.seconds <= base.seconds or tf.seconds % base.seconds != 0:
                raise ValueError(f"{tf.value} is not a larger multiple of {base.value}")
        self._base = base
        self._targets = tuple(sorted(set(targets), key=lambda t: t.seconds))
        self._calendar = calendar
        self._buckets: dict[tuple[str, Timeframe], _Bucket] = {}

    def bucket_bounds(self, tf: Timeframe, ts: datetime) -> tuple[datetime, datetime]:
        """Open and close time of the ``tf`` bucket containing ``ts``."""
        span = timedelta(seconds=tf.seconds)
        if tf in _ROLLOVER_ALIGNED:
            day_start = self._calendar.prev_rollover(ts)
            if tf is Timeframe.D1:
                return day_start, self._calendar.next_rollover(ts)
            index = int((ts - day_start).total_seconds() // tf.seconds)
            start = day_start + index * span
            return start, min(start + span, self._calendar.next_rollover(ts))
        ms = tf.seconds * 1000
        start = from_ms(to_ms(ts) // ms * ms)
        return start, start + span

    def on_base_bar(self, bar: Bar) -> list[Bar]:
        """Feed one closed base bar; return the higher-timeframe bars it completes."""
        if not bar.is_closed or bar.timeframe is not self._base:
            raise ValueError("the aggregator consumes closed base-timeframe bars only")
        out: list[Bar] = []
        for tf in self._targets:
            key = (bar.symbol, tf)
            start, end = self.bucket_bounds(tf, bar.open_ts)
            bucket = self._buckets.get(key)
            if bucket is not None and bucket.open_ts != start:
                # The previous bucket never saw its final base bar: a gap fell inside it.
                out.append(self._emit(bar.symbol, tf, bucket, partial=True))
                bucket = None
            if bucket is None:
                bucket = self._buckets[key] = _Bucket(
                    open_ts=start,
                    close_ts=end,
                    open=bar.open,
                    high=bar.high,
                    low=bar.low,
                    close=bar.close,
                    volume=bar.volume,
                    count=1,
                    partial_input=bar.partial,
                )
            else:
                bucket.high = max(bucket.high, bar.high)
                bucket.low = min(bucket.low, bar.low)
                bucket.close = bar.close
                bucket.volume += bar.volume
                bucket.count += 1
                bucket.partial_input = bucket.partial_input or bar.partial
            if bar.close_ts >= bucket.close_ts:
                expected = round((bucket.close_ts - bucket.open_ts).total_seconds() / self._base.seconds)
                partial = bucket.count < expected or bucket.partial_input
                out.append(self._emit(bar.symbol, tf, bucket, partial=partial))
                del self._buckets[key]
        return out

    @staticmethod
    def _emit(symbol: str, tf: Timeframe, bucket: _Bucket, *, partial: bool) -> Bar:
        return Bar(
            symbol=symbol,
            timeframe=tf,
            open_ts=bucket.open_ts,
            close_ts=bucket.close_ts,
            open=bucket.open,
            high=bucket.high,
            low=bucket.low,
            close=bucket.close,
            volume=bucket.volume,
            is_closed=True,
            partial=partial,
        )

    def reset(self, symbol: str | None = None) -> None:
        """Drop in-progress buckets (after a feed gap the partial state is unusable)."""
        if symbol is None:
            self._buckets.clear()
            return
        for key in [k for k in self._buckets if k[0] == symbol]:
            del self._buckets[key]
