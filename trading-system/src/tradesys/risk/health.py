"""Strategy health scoring ("edge decay").

A strategy usually stops working gradually: expectancy sinks, losers outgrow
winners, slippage doubles.  This monitor scores each strategy on a rolling
window of its own closed trades and steps it down

    HEALTHY -> DEGRADED (smaller size) -> QUARANTINED (no new entries)

long before the account-level drawdown breaker would notice, while healthy
strategies keep running.  A quarantined strategy returns only through
PROBATION (tiny size, judged on fresh trades), entered manually or after a
configured cool-off.
"""

from __future__ import annotations

import statistics
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from tradesys.config.schema import HealthConfig
from tradesys.core.clock import Clock
from tradesys.core.timeutil import iso, parse_ts
from tradesys.core.types import ClosedTrade, HealthState

_MIN_EXPECTED_SLIPPAGE_PIPS = 0.1


@dataclass(frozen=True, slots=True)
class TradeSample:
    """The few numbers of a closed trade that health scoring needs."""

    ts: datetime
    pnl: float
    r_multiple: float
    slippage_pips: float
    expected_slippage_pips: float
    signal_to_fill_s: float

    @staticmethod
    def of(trade: ClosedTrade, expected_slippage_pips: float) -> TradeSample:
        return TradeSample(
            ts=trade.closed_ts,
            pnl=float(trade.pnl),
            r_multiple=trade.r_multiple,
            slippage_pips=trade.slippage_pips,
            expected_slippage_pips=expected_slippage_pips,
            signal_to_fill_s=trade.signal_to_fill_s,
        )


@dataclass(frozen=True, slots=True)
class HealthMetrics:
    trades: int
    expectancy_r: float
    win_rate: float
    payoff_ratio: float
    profit_factor: float
    slippage_ratio: float
    median_latency_s: float


@dataclass(frozen=True, slots=True)
class HealthTransition:
    strategy_id: str
    old: HealthState
    new: HealthState
    reasons: tuple[str, ...]
    metrics: HealthMetrics | None


@dataclass(slots=True)
class _Record:
    state: HealthState = HealthState.HEALTHY
    since: datetime | None = None
    reasons: tuple[str, ...] = ()
    window: deque[TradeSample] = field(default_factory=deque)
    probation: list[TradeSample] = field(default_factory=list)


def compute_metrics(samples: list[TradeSample]) -> HealthMetrics | None:
    if not samples:
        return None
    wins = [s.pnl for s in samples if s.pnl > 0]
    losses = [-s.pnl for s in samples if s.pnl < 0]
    gross_win, gross_loss = sum(wins), sum(losses)
    avg_win = gross_win / len(wins) if wins else 0.0
    avg_loss = gross_loss / len(losses) if losses else 0.0
    realized = statistics.fmean(max(s.slippage_pips, 0.0) for s in samples)
    expected = max(statistics.fmean(s.expected_slippage_pips for s in samples), _MIN_EXPECTED_SLIPPAGE_PIPS)
    return HealthMetrics(
        trades=len(samples),
        expectancy_r=statistics.fmean(s.r_multiple for s in samples),
        win_rate=len(wins) / len(samples),
        payoff_ratio=avg_win / avg_loss if avg_loss > 0 else float("inf"),
        profit_factor=gross_win / gross_loss if gross_loss > 0 else float("inf"),
        slippage_ratio=realized / expected,
        median_latency_s=statistics.median(s.signal_to_fill_s for s in samples),
    )


class StrategyHealthMonitor:
    def __init__(
        self,
        cfg: HealthConfig,
        clock: Clock,
        expected_slippage_pips: Callable[[str], float],
    ) -> None:
        self._cfg = cfg
        self._clock = clock
        self._expected = expected_slippage_pips
        self._records: dict[str, _Record] = {}

    def update_config(self, cfg: HealthConfig) -> None:
        self._cfg = cfg
        for record in self._records.values():
            record.window = deque(record.window, maxlen=cfg.window_trades)

    def _record(self, strategy_id: str) -> _Record:
        record = self._records.get(strategy_id)
        if record is None:
            record = self._records[strategy_id] = _Record(window=deque(maxlen=self._cfg.window_trades))
        return record

    # -- queries ------------------------------------------------------------

    def state(self, strategy_id: str) -> HealthState:
        if not self._cfg.enabled:
            return HealthState.HEALTHY
        return self._record(strategy_id).state

    def multiplier(self, strategy_id: str) -> float:
        """Size multiplier for new entries.  Zero means no new entries at all."""
        state = self.state(strategy_id)
        if state is HealthState.DEGRADED:
            return self._cfg.degraded_multiplier
        if state is HealthState.PROBATION:
            return self._cfg.probation_multiplier
        if state is HealthState.QUARANTINED:
            return 0.0
        return 1.0

    def metrics(self, strategy_id: str) -> HealthMetrics | None:
        return compute_metrics(list(self._record(strategy_id).window))

    def reasons(self, strategy_id: str) -> tuple[str, ...]:
        return self._record(strategy_id).reasons

    def recent_slippage_pips(
        self, strategy_id: str, *, lookback_s: float | None = None, min_trades: int = 1
    ) -> float | None:
        """Mean adverse entry slippage of the strategy's latest trades; None without enough of them.

        Fills that came in better than expected count as zero rather than offsetting
        the bad ones.  With ``lookback_s`` only trades closed that recently count, so
        a verdict based on this number expires by itself.
        """
        samples: list[TradeSample] = list(self._record(strategy_id).window)
        if lookback_s is not None:
            now = self._clock.now()
            samples = [s for s in samples if (now - s.ts).total_seconds() <= lookback_s]
        if len(samples) < max(min_trades, 1):
            return None
        return statistics.fmean(max(s.slippage_pips, 0.0) for s in samples)

    # -- scoring ------------------------------------------------------------

    def _grade(self, metrics: HealthMetrics) -> tuple[HealthState, tuple[str, ...]]:
        cfg = self._cfg
        quarantine: list[str] = []
        degrade: list[str] = []
        if metrics.expectancy_r <= cfg.quarantine_expectancy_r:
            quarantine.append(
                f"expectancy {metrics.expectancy_r:+.2f}R <= {cfg.quarantine_expectancy_r:+.2f}R"
            )
        elif metrics.expectancy_r <= cfg.degrade_expectancy_r:
            degrade.append(f"expectancy {metrics.expectancy_r:+.2f}R <= {cfg.degrade_expectancy_r:+.2f}R")
        if metrics.profit_factor <= cfg.quarantine_profit_factor:
            quarantine.append(
                f"profit factor {metrics.profit_factor:.2f} <= {cfg.quarantine_profit_factor:.2f}"
            )
        elif metrics.profit_factor <= cfg.degrade_profit_factor:
            degrade.append(f"profit factor {metrics.profit_factor:.2f} <= {cfg.degrade_profit_factor:.2f}")
        if metrics.slippage_ratio >= cfg.quarantine_slippage_ratio:
            quarantine.append(f"slippage {metrics.slippage_ratio:.1f}x the model")
        elif metrics.slippage_ratio >= cfg.degrade_slippage_ratio:
            degrade.append(f"slippage {metrics.slippage_ratio:.1f}x the model")
        if metrics.median_latency_s > cfg.max_signal_to_fill_s:
            degrade.append(f"median signal-to-fill {metrics.median_latency_s:.1f}s")
        if quarantine:
            return HealthState.QUARANTINED, tuple(quarantine + degrade)
        if degrade:
            return HealthState.DEGRADED, tuple(degrade)
        return HealthState.HEALTHY, ()

    def _move(
        self,
        strategy_id: str,
        record: _Record,
        new: HealthState,
        reasons: tuple[str, ...],
        metrics: HealthMetrics | None,
    ) -> HealthTransition | None:
        if new is record.state:
            record.reasons = reasons
            return None
        transition = HealthTransition(strategy_id, record.state, new, reasons, metrics)
        record.state = new
        record.reasons = reasons
        record.since = self._clock.now()
        return transition

    def on_trade(self, trade: ClosedTrade) -> HealthTransition | None:
        """Score a closed trade; returns the state change it caused, if any."""
        record = self._record(trade.strategy_id)
        sample = TradeSample.of(trade, self._expected(trade.symbol))
        record.window.append(sample)  # kept even when scoring is off: the slippage filter reads it
        if not self._cfg.enabled:
            return None

        if record.state is HealthState.QUARANTINED:
            return None  # only closing trades can arrive here; they do not lift a quarantine

        if record.state is HealthState.PROBATION:
            record.probation.append(sample)
            if len(record.probation) < self._cfg.probation_trades:
                return None
            metrics = compute_metrics(record.probation)
            assert metrics is not None
            verdict, reasons = self._grade(metrics)
            if verdict is HealthState.HEALTHY:
                # Judge the strategy on its fresh record from here on.
                record.window = deque(record.probation, maxlen=self._cfg.window_trades)
                record.probation = []
                return self._move(
                    trade.strategy_id, record, HealthState.HEALTHY, ("probation passed",), metrics
                )
            record.probation = []
            return self._move(
                trade.strategy_id, record, HealthState.QUARANTINED, ("probation failed", *reasons), metrics
            )

        if len(record.window) < self._cfg.min_trades:
            return None
        metrics = compute_metrics(list(record.window))
        assert metrics is not None
        verdict, reasons = self._grade(metrics)
        return self._move(trade.strategy_id, record, verdict, reasons, metrics)

    def tick(self) -> list[HealthTransition]:
        """Move long-quarantined strategies to probation when configured to."""
        hours = self._cfg.auto_probation_after_hours
        if not self._cfg.enabled or hours is None:
            return []
        now = self._clock.now()
        out: list[HealthTransition] = []
        for strategy_id in sorted(self._records):
            record = self._records[strategy_id]
            if record.state is not HealthState.QUARANTINED or record.since is None:
                continue
            if (now - record.since).total_seconds() >= hours * 3600.0:
                record.probation = []
                moved = self._move(strategy_id, record, HealthState.PROBATION, ("automatic probation",), None)
                if moved is not None:
                    out.append(moved)
        return out

    def reinstate(self, strategy_id: str, *, probation: bool = True) -> HealthTransition | None:
        """Operator action: lift a quarantine, by default into probation."""
        record = self._record(strategy_id)
        if record.state not in (HealthState.QUARANTINED, HealthState.DEGRADED, HealthState.PROBATION):
            return None
        record.probation = []
        if probation:
            return self._move(strategy_id, record, HealthState.PROBATION, ("operator reinstated",), None)
        record.window.clear()
        return self._move(strategy_id, record, HealthState.HEALTHY, ("operator reset",), None)

    def quarantine(self, strategy_id: str, reason: str) -> HealthTransition | None:
        record = self._record(strategy_id)
        return self._move(strategy_id, record, HealthState.QUARANTINED, (reason,), None)

    # -- persistence --------------------------------------------------------

    def to_state(self) -> dict[str, Any]:
        def dump(sample: TradeSample) -> list[Any]:
            return [
                iso(sample.ts),
                sample.pnl,
                sample.r_multiple,
                sample.slippage_pips,
                sample.expected_slippage_pips,
                sample.signal_to_fill_s,
            ]

        return {
            sid: {
                "state": rec.state.value,
                "since": iso(rec.since) if rec.since else None,
                "reasons": list(rec.reasons),
                "window": [dump(s) for s in rec.window],
                "probation": [dump(s) for s in rec.probation],
            }
            for sid, rec in sorted(self._records.items())
        }

    def load_state(self, state: dict[str, Any]) -> None:
        def load(item: list[Any]) -> TradeSample:
            return TradeSample(parse_ts(item[0]), *(float(v) for v in item[1:6]))

        for sid, raw in state.items():
            record = self._record(sid)
            record.state = HealthState(raw.get("state", HealthState.HEALTHY.value))
            record.since = parse_ts(raw["since"]) if raw.get("since") else None
            record.reasons = tuple(raw.get("reasons", ()))
            record.window = deque((load(i) for i in raw.get("window", [])), maxlen=self._cfg.window_trades)
            record.probation = [load(i) for i in raw.get("probation", [])]
