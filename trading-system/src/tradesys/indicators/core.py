"""Incremental technical indicators.

Each indicator is updated once per *closed* bar in O(1) (or O(window) for the
order statistics) and exposes ``value`` / ``ready``.  The same objects run in
live trading, warm-up and backtests, so there is no vectorised twin that could
drift from the live maths.
"""

from __future__ import annotations

import bisect
import math
from collections import deque

from tradesys.core.types import Bar

__all__ = [
    "ADX",
    "ATR",
    "EMA",
    "RSI",
    "SMA",
    "Donchian",
    "RealizedVol",
    "RollingCorrelation",
    "RollingPercentRank",
    "RollingStd",
]


class SMA:
    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self._window: deque[float] = deque(maxlen=period)
        self._sum = 0.0

    def update(self, value: float) -> float | None:
        if len(self._window) == self.period:
            self._sum -= self._window[0]
        self._window.append(value)
        self._sum += value
        return self.value

    @property
    def ready(self) -> bool:
        return len(self._window) == self.period

    @property
    def value(self) -> float | None:
        return self._sum / self.period if self.ready else None


class EMA:
    """Exponential moving average seeded with the SMA of the first ``period`` values."""

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self._alpha = 2.0 / (period + 1.0)
        self._count = 0
        self._seed_sum = 0.0
        self._value: float | None = None

    def update(self, value: float) -> float | None:
        self._count += 1
        if self._value is None:
            self._seed_sum += value
            if self._count == self.period:
                self._value = self._seed_sum / self.period
        else:
            self._value += self._alpha * (value - self._value)
        return self._value

    @property
    def ready(self) -> bool:
        return self._value is not None

    @property
    def value(self) -> float | None:
        return self._value


class _Wilder:
    """Wilder smoothing: SMA seed, then ``prev + (x - prev) / period``."""

    def __init__(self, period: int) -> None:
        self.period = period
        self._count = 0
        self._seed_sum = 0.0
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        self._count += 1
        if self.value is None:
            self._seed_sum += value
            if self._count == self.period:
                self.value = self._seed_sum / self.period
        else:
            self.value += (value - self.value) / self.period
        return self.value


def true_range(high: float, low: float, prev_close: float | None) -> float:
    if prev_close is None:
        return high - low
    return max(high - low, abs(high - prev_close), abs(low - prev_close))


class ATR:
    """Average true range with Wilder smoothing."""

    def __init__(self, period: int = 14) -> None:
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self._smooth = _Wilder(period)
        self._prev_close: float | None = None

    def update(self, bar: Bar) -> float | None:
        tr = true_range(bar.high, bar.low, self._prev_close)
        self._prev_close = bar.close
        return self._smooth.update(tr)

    @property
    def ready(self) -> bool:
        return self._smooth.value is not None

    @property
    def value(self) -> float | None:
        return self._smooth.value


class ADX:
    """Wilder's average directional index with +DI / -DI."""

    def __init__(self, period: int = 14) -> None:
        if period < 2:
            raise ValueError("period must be >= 2")
        self.period = period
        self._tr = _Wilder(period)
        self._plus_dm = _Wilder(period)
        self._minus_dm = _Wilder(period)
        self._dx = _Wilder(period)
        self._prev: Bar | None = None
        self.plus_di: float | None = None
        self.minus_di: float | None = None

    def update(self, bar: Bar) -> float | None:
        prev = self._prev
        self._prev = bar
        if prev is None:
            return None
        up = bar.high - prev.high
        down = prev.low - bar.low
        plus_dm = up if (up > down and up > 0.0) else 0.0
        minus_dm = down if (down > up and down > 0.0) else 0.0
        tr = self._tr.update(true_range(bar.high, bar.low, prev.close))
        pdm = self._plus_dm.update(plus_dm)
        mdm = self._minus_dm.update(minus_dm)
        if tr is None or pdm is None or mdm is None:
            return None
        if tr <= 0.0:
            self.plus_di = 0.0
            self.minus_di = 0.0
            dx = 0.0
        else:
            self.plus_di = 100.0 * pdm / tr
            self.minus_di = 100.0 * mdm / tr
            total = self.plus_di + self.minus_di
            dx = 100.0 * abs(self.plus_di - self.minus_di) / total if total > 0.0 else 0.0
        return self._dx.update(dx)

    @property
    def ready(self) -> bool:
        return self._dx.value is not None

    @property
    def value(self) -> float | None:
        return self._dx.value

    @property
    def direction(self) -> int:
        if self.plus_di is None or self.minus_di is None or self.plus_di == self.minus_di:
            return 0
        return 1 if self.plus_di > self.minus_di else -1


class RSI:
    """Wilder's relative strength index."""

    def __init__(self, period: int = 14) -> None:
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self._gain = _Wilder(period)
        self._loss = _Wilder(period)
        self._prev: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        prev = self._prev
        self._prev = close
        if prev is None:
            return None
        change = close - prev
        gain = self._gain.update(max(change, 0.0))
        loss = self._loss.update(max(-change, 0.0))
        if gain is None or loss is None:
            return None
        if loss == 0.0:
            self.value = 100.0 if gain > 0.0 else 50.0
        else:
            self.value = 100.0 - 100.0 / (1.0 + gain / loss)
        return self.value

    @property
    def ready(self) -> bool:
        return self.value is not None


class RollingStd:
    """Rolling mean and population standard deviation.

    Running sums are rebuilt from the window every ``period`` updates so
    floating-point error cannot accumulate over a long unattended run.
    """

    def __init__(self, period: int) -> None:
        if period < 2:
            raise ValueError("period must be >= 2")
        self.period = period
        self._window: deque[float] = deque(maxlen=period)
        self._sum = 0.0
        self._sum_sq = 0.0
        self._since_rebuild = 0

    def update(self, value: float) -> float | None:
        if len(self._window) == self.period:
            old = self._window[0]
            self._sum -= old
            self._sum_sq -= old * old
        self._window.append(value)
        self._sum += value
        self._sum_sq += value * value
        self._since_rebuild += 1
        if self._since_rebuild >= self.period:
            self._sum = math.fsum(self._window)
            self._sum_sq = math.fsum(v * v for v in self._window)
            self._since_rebuild = 0
        return self.std

    @property
    def ready(self) -> bool:
        return len(self._window) == self.period

    @property
    def mean(self) -> float | None:
        return self._sum / self.period if self.ready else None

    @property
    def std(self) -> float | None:
        if not self.ready:
            return None
        mean = self._sum / self.period
        return math.sqrt(max(self._sum_sq / self.period - mean * mean, 0.0))

    def zscore(self, value: float) -> float | None:
        std = self.std
        mean = self.mean
        if std is None or mean is None or std <= 0.0:
            return None
        return (value - mean) / std


class Donchian:
    """Highest high / lowest low of the previous ``period`` bars.

    ``upper`` and ``lower`` describe the channel *before* the bar passed to
    :meth:`update`, so comparing a bar's close with them is free of lookahead.
    """

    def __init__(self, period: int) -> None:
        if period < 1:
            raise ValueError("period must be >= 1")
        self.period = period
        self._highs: deque[float] = deque(maxlen=period)
        self._lows: deque[float] = deque(maxlen=period)
        self.upper: float | None = None
        self.lower: float | None = None

    def update(self, bar: Bar) -> None:
        if len(self._highs) == self.period:
            self.upper = max(self._highs)
            self.lower = min(self._lows)
        self._highs.append(bar.high)
        self._lows.append(bar.low)

    @property
    def ready(self) -> bool:
        return self.upper is not None


class RollingPercentRank:
    """Fraction of the last ``period`` observations that are <= the newest one."""

    def __init__(self, period: int, min_obs: int | None = None) -> None:
        if period < 2:
            raise ValueError("period must be >= 2")
        self.period = period
        self.min_obs = min_obs if min_obs is not None else period
        self._window: deque[float] = deque()
        self._sorted: list[float] = []
        self.value: float | None = None

    def update(self, value: float) -> float | None:
        if len(self._window) == self.period:
            old = self._window.popleft()
            del self._sorted[bisect.bisect_left(self._sorted, old)]
        self._window.append(value)
        bisect.insort(self._sorted, value)
        if len(self._window) >= self.min_obs:
            self.value = bisect.bisect_right(self._sorted, value) / len(self._sorted)
        return self.value

    @property
    def ready(self) -> bool:
        return self.value is not None


class RealizedVol:
    """Annualised standard deviation of log returns over a rolling window."""

    def __init__(self, period: int, bars_per_year: float) -> None:
        self._std = RollingStd(period)
        self._scale = math.sqrt(bars_per_year)
        self._prev: float | None = None
        self.value: float | None = None

    def update(self, close: float) -> float | None:
        prev = self._prev
        self._prev = close
        if prev is None or prev <= 0.0 or close <= 0.0:
            return self.value
        std = self._std.update(math.log(close / prev))
        self.value = std * self._scale if std is not None else None
        return self.value

    @property
    def ready(self) -> bool:
        return self.value is not None


class RollingCorrelation:
    """Pearson correlation of two aligned series over a rolling window."""

    def __init__(self, period: int, min_obs: int) -> None:
        if min_obs < 3 or min_obs > period:
            raise ValueError("need 3 <= min_obs <= period")
        self.period = period
        self.min_obs = min_obs
        self._pairs: deque[tuple[float, float]] = deque(maxlen=period)

    def update(self, x: float, y: float) -> None:
        self._pairs.append((x, y))

    def __len__(self) -> int:
        return len(self._pairs)

    @property
    def value(self) -> float | None:
        n = len(self._pairs)
        if n < self.min_obs:
            return None
        mean_x = math.fsum(p[0] for p in self._pairs) / n
        mean_y = math.fsum(p[1] for p in self._pairs) / n
        cov = math.fsum((p[0] - mean_x) * (p[1] - mean_y) for p in self._pairs)
        var_x = math.fsum((p[0] - mean_x) ** 2 for p in self._pairs)
        var_y = math.fsum((p[1] - mean_y) ** 2 for p in self._pairs)
        if var_x <= 0.0 or var_y <= 0.0:
            return None
        return max(-1.0, min(1.0, cov / math.sqrt(var_x * var_y)))
