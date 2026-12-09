"""Rolling cross-symbol correlation and stress detection.

Five symbols are not five independent bets.  This tracker measures how the
traded symbols actually co-move so the risk engine can (a) refuse to stack
same-direction risk inside a correlated cluster, (b) cap the
correlation-adjusted portfolio risk, and (c) shrink every new trade when
correlations converge, which is what they do in a volatility shock.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from datetime import datetime

from tradesys.config.schema import CorrelationConfig
from tradesys.core.types import Bar


class CorrelationTracker:
    def __init__(self, cfg: CorrelationConfig, symbols: Iterable[str]) -> None:
        self._cfg = cfg
        self.symbols = tuple(sorted(symbols))
        self._prev_close: dict[str, float] = {}
        self._returns: dict[str, deque[tuple[datetime, float]]] = {
            s: deque(maxlen=cfg.window) for s in self.symbols
        }
        self._cache: dict[tuple[str, str], float | None] = {}

    def update_config(self, cfg: CorrelationConfig) -> None:
        if cfg.window != self._cfg.window:
            self._returns = {s: deque(d, maxlen=cfg.window) for s, d in self._returns.items()}
        self._cfg = cfg
        self._cache.clear()

    def on_bar(self, bar: Bar) -> None:
        """Feed a closed bar of the configured correlation timeframe."""
        if bar.timeframe is not self._cfg.timeframe or not bar.is_closed or bar.symbol not in self._returns:
            return
        prev = self._prev_close.get(bar.symbol)
        self._prev_close[bar.symbol] = bar.close
        if prev is None or prev <= 0.0 or bar.close <= 0.0:
            return
        self._returns[bar.symbol].append((bar.close_ts, math.log(bar.close / prev)))
        self._cache = {k: v for k, v in self._cache.items() if bar.symbol not in k}

    def corr(self, a: str, b: str) -> float | None:
        """Correlation of log returns over common bars; None when not yet measurable."""
        if a == b:
            return 1.0
        key = (a, b) if a < b else (b, a)
        if key in self._cache:
            return self._cache[key]
        value = self._compute(*key)
        self._cache[key] = value
        return value

    def _compute(self, a: str, b: str) -> float | None:
        series_a, series_b = self._returns.get(a), self._returns.get(b)
        if not series_a or not series_b:
            return None
        lookup = dict(series_b)
        pairs = [(ra, lookup[ts]) for ts, ra in series_a if ts in lookup]
        n = len(pairs)
        if n < self._cfg.min_obs:
            return None
        mean_a = math.fsum(p[0] for p in pairs) / n
        mean_b = math.fsum(p[1] for p in pairs) / n
        cov = math.fsum((p[0] - mean_a) * (p[1] - mean_b) for p in pairs)
        var_a = math.fsum((p[0] - mean_a) ** 2 for p in pairs)
        var_b = math.fsum((p[1] - mean_b) ** 2 for p in pairs)
        if var_a <= 0.0 or var_b <= 0.0:
            return None
        return max(-1.0, min(1.0, cov / math.sqrt(var_a * var_b)))

    def corr_or_worst(self, a: str, b: str, stacking_sign: int) -> float:
        """Correlation for risk aggregation; an unknown value is assumed to stack fully.

        ``stacking_sign`` is the product of the two positions' directions: with
        no measurement the pair is treated as perfectly correlated in whichever
        sense makes the combined risk largest.
        """
        value = self.corr(a, b)
        if value is None:
            return 1.0 if stacking_sign >= 0 else -1.0
        return value

    def mean_abs(self) -> float | None:
        values = [
            abs(c)
            for i, a in enumerate(self.symbols)
            for b in self.symbols[i + 1 :]
            if (c := self.corr(a, b)) is not None
        ]
        if not values:
            return None
        return math.fsum(values) / len(values)

    def is_stressed(self) -> bool:
        if not self._cfg.enabled:
            return False
        mean = self.mean_abs()
        return mean is not None and mean >= self._cfg.stress_threshold

    def stress_multiplier(self) -> float:
        return self._cfg.stress_multiplier if self.is_stressed() else 1.0

    def matrix(self) -> dict[str, float | None]:
        return {
            f"{a}|{b}": self.corr(a, b) for i, a in enumerate(self.symbols) for b in self.symbols[i + 1 :]
        }
