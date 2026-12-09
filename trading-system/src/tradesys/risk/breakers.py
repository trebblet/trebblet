"""Loss and drawdown circuit breakers.

Evaluated on every equity update, not only when an intent arrives: a breaker
that waits for the next signal is a breaker that trips late.

* daily loss            -> HALT_ENTRIES_TODAY for the book (clears next trading day)
* peak-to-trough DD     -> EMERGENCY_HALT / FLATTEN_AND_HALT for the book (manual reset)
* per-strategy DD or
  consecutive losses    -> only that strategy is disabled (manual reset)
* guarded-stage loss    -> only that strategy pauses for the day
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from tradesys.config.schema import BreakerConfig, GuardedStageConfig
from tradesys.core.types import ClosedTrade, HaltClear, HaltLevel, HaltScope, Severity
from tradesys.data.sessions import TradingCalendar
from tradesys.risk.halts import HaltRegistry

#: Relative tolerance for "has the limit been reached" comparisons on floats.
_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class BreakerEvent:
    kind: str
    book: str
    message: str
    severity: Severity
    #: The whole book must be flattened.
    flatten: bool = False
    strategy_id: str | None = None
    detail: Mapping[str, float] = field(default_factory=dict)


@dataclass(slots=True)
class _StrategyState:
    #: Cumulative net realised PnL in account currency.
    realized: float = 0.0
    #: High-water mark of closed-trade PnL plus the PnL of open positions.
    peak: float = 0.0
    consecutive_losses: int = 0
    day_realized: float = 0.0
    trades_today: int = 0
    wins_today: int = 0


def daily_loss_key(book: str) -> str:
    return f"breaker:daily_loss:{book}"


def drawdown_key(book: str) -> str:
    return f"breaker:max_drawdown:{book}"


def strategy_key(strategy_id: str) -> str:
    return f"breaker:strategy:{strategy_id}"


def guarded_key(strategy_id: str) -> str:
    return f"breaker:guarded_daily:{strategy_id}"


class BreakerMonitor:
    def __init__(
        self,
        book: str,
        cfg: BreakerConfig,
        guarded: GuardedStageConfig,
        halts: HaltRegistry,
        calendar: TradingCalendar,
    ) -> None:
        self.book = book
        self._cfg = cfg
        self._guarded = guarded
        self._halts = halts
        self._calendar = calendar
        self.trading_day: date | None = None
        self.day_start_equity = 0.0
        self.peak_equity = 0.0
        self.day_low_equity = 0.0
        self._strategies: dict[str, _StrategyState] = {}

    def update_config(self, cfg: BreakerConfig, guarded: GuardedStageConfig) -> None:
        self._cfg = cfg
        self._guarded = guarded

    def _strategy(self, strategy_id: str) -> _StrategyState:
        state = self._strategies.get(strategy_id)
        if state is None:
            state = self._strategies[strategy_id] = _StrategyState()
        return state

    # -- queries ------------------------------------------------------------

    def daily_pnl(self, equity: float) -> float:
        return equity - self.day_start_equity if self.trading_day is not None else 0.0

    def drawdown_pct(self, equity: float) -> float:
        if self.peak_equity <= 0.0:
            return 0.0
        return max(self.peak_equity - equity, 0.0) / self.peak_equity * 100.0

    def strategy_stats(self, strategy_id: str) -> dict[str, float]:
        s = self._strategy(strategy_id)
        return {
            "realized": s.realized,
            "peak": s.peak,
            "consecutive_losses": float(s.consecutive_losses),
            "day_realized": s.day_realized,
            "trades_today": float(s.trades_today),
            "wins_today": float(s.wins_today),
        }

    # -- evaluation ---------------------------------------------------------

    def on_equity(
        self,
        equity: float,
        now: datetime,
        strategy_open_pnl: Mapping[str, float] | None = None,
        buckets: Mapping[str, float] | None = None,
    ) -> list[BreakerEvent]:
        """Check account-level breakers; pass the two mappings to check strategies too.

        ``strategy_open_pnl`` is each strategy's P&L on positions that are still open,
        *including* what partial closes have realised (``Ledger.strategy_open_pnl``).
        """
        events: list[BreakerEvent] = []
        day = self._calendar.trading_day(now)
        if self.trading_day is None:
            self.trading_day = day
            self.day_start_equity = equity
            self.day_low_equity = equity
            self.peak_equity = max(self.peak_equity, equity)
        elif day != self.trading_day:
            events.append(
                BreakerEvent(
                    kind="DAY_ROLLOVER",
                    book=self.book,
                    message=f"trading day {self.trading_day} closed",
                    severity=Severity.INFO,
                    detail={
                        "day_start_equity": self.day_start_equity,
                        "day_end_equity": equity,
                        "day_pnl": equity - self.day_start_equity,
                        "day_low_equity": self.day_low_equity,
                        "peak_equity": self.peak_equity,
                    },
                )
            )
            self.trading_day = day
            self.day_start_equity = equity
            self.day_low_equity = equity
            for state in self._strategies.values():
                state.day_realized = 0.0
                state.trades_today = 0
                state.wins_today = 0
            self._halts.clear_trading_day(self.book)

        self.peak_equity = max(self.peak_equity, equity)
        self.day_low_equity = min(self.day_low_equity, equity)

        loss = self.day_start_equity - equity
        limit = self.day_start_equity * self._cfg.daily_loss_pct / 100.0
        if self._cfg.daily_loss_amount is not None:
            limit = min(limit, self._cfg.daily_loss_amount)
        # A loss of exactly the limit must trip it, whatever binary floating point makes of
        # "2.2% of 100 000": compare with a tolerance far below one cent.
        if (
            limit > 0.0
            and loss >= limit - _EPS * max(1.0, limit)
            and self._halts.set(
                daily_loss_key(self.book),
                HaltLevel.HALT_ENTRIES_TODAY,
                HaltScope.BOOK,
                self.book,
                f"daily loss {loss:.2f} reached the limit {limit:.2f}",
                clear=HaltClear.NEXT_TRADING_DAY,
                source="breakers",
            )
        ):
            events.append(
                BreakerEvent(
                    kind="DAILY_LOSS",
                    book=self.book,
                    message=f"daily loss limit hit: -{loss:.2f} (limit {limit:.2f}); entries halted for the day",
                    severity=Severity.ERROR,
                    flatten=self._cfg.flatten_on_daily_loss,
                    detail={"loss": loss, "limit": limit, "equity": equity},
                )
            )

        dd = self.drawdown_pct(equity)
        if dd >= self._cfg.max_drawdown_pct:
            flatten = self._cfg.flatten_on_max_drawdown
            if self._halts.set(
                drawdown_key(self.book),
                HaltLevel.FLATTEN_AND_HALT if flatten else HaltLevel.EMERGENCY_HALT,
                HaltScope.BOOK,
                self.book,
                f"drawdown {dd:.2f}% from peak {self.peak_equity:.2f}",
                clear=HaltClear.MANUAL,
                source="breakers",
            ):
                events.append(
                    BreakerEvent(
                        kind="MAX_DRAWDOWN",
                        book=self.book,
                        message=(
                            f"max drawdown breached: {dd:.2f}% >= {self._cfg.max_drawdown_pct:g}% "
                            f"(peak {self.peak_equity:.2f}, equity {equity:.2f}); manual reset required"
                        ),
                        severity=Severity.CRITICAL,
                        flatten=flatten,
                        detail={"drawdown_pct": dd, "peak_equity": self.peak_equity, "equity": equity},
                    )
                )

        if strategy_open_pnl is not None and buckets is not None:
            for strategy_id in sorted(buckets):
                events.extend(
                    self._check_strategy_drawdown(
                        strategy_id, strategy_open_pnl.get(strategy_id, 0.0), buckets[strategy_id]
                    )
                )
        return events

    def _check_strategy_drawdown(
        self, strategy_id: str, open_pnl: float, bucket: float
    ) -> list[BreakerEvent]:
        state = self._strategy(strategy_id)
        total = state.realized + open_pnl
        state.peak = max(state.peak, total)
        limit = bucket * self._cfg.strategy.max_drawdown_pct / 100.0
        drawdown = state.peak - total
        if limit <= 0.0 or drawdown < limit:
            return []
        if not self._halts.set(
            strategy_key(strategy_id),
            HaltLevel.HALT_NEW_ENTRIES,
            HaltScope.STRATEGY,
            strategy_id,
            f"strategy drawdown {drawdown:.2f} reached {limit:.2f}",
            clear=HaltClear.MANUAL,
            source="breakers",
        ):
            return []
        return [
            BreakerEvent(
                kind="STRATEGY_DRAWDOWN",
                book=self.book,
                strategy_id=strategy_id,
                message=(
                    f"strategy {strategy_id} disabled: drawdown {drawdown:.2f} >= {limit:.2f} "
                    f"({self._cfg.strategy.max_drawdown_pct:g}% of its capital bucket)"
                ),
                severity=Severity.ERROR,
                detail={"drawdown": drawdown, "limit": limit, "bucket": bucket},
            )
        ]

    def on_trade_closed(self, trade: ClosedTrade, *, equity: float, guarded: bool) -> list[BreakerEvent]:
        events: list[BreakerEvent] = []
        state = self._strategy(trade.strategy_id)
        pnl = float(trade.pnl)
        state.realized += pnl
        state.day_realized += pnl
        state.trades_today += 1
        if pnl > 0.0:
            state.wins_today += 1
            state.consecutive_losses = 0
        elif pnl < 0.0:
            state.consecutive_losses += 1

        limit = self._cfg.strategy.max_consecutive_losses
        if state.consecutive_losses >= limit and self._halts.set(
            strategy_key(trade.strategy_id),
            HaltLevel.HALT_NEW_ENTRIES,
            HaltScope.STRATEGY,
            trade.strategy_id,
            f"{state.consecutive_losses} consecutive losses",
            clear=HaltClear.MANUAL,
            source="breakers",
        ):
            events.append(
                BreakerEvent(
                    kind="STRATEGY_LOSS_STREAK",
                    book=self.book,
                    strategy_id=trade.strategy_id,
                    message=f"strategy {trade.strategy_id} disabled after {state.consecutive_losses} consecutive losses",
                    severity=Severity.ERROR,
                    detail={"consecutive_losses": float(state.consecutive_losses)},
                )
            )

        if guarded:
            day_limit = equity * self._guarded.max_daily_loss_pct / 100.0
            if -state.day_realized >= day_limit > 0.0 and self._halts.set(
                guarded_key(trade.strategy_id),
                HaltLevel.HALT_ENTRIES_TODAY,
                HaltScope.STRATEGY,
                trade.strategy_id,
                f"guarded-stage daily loss {-state.day_realized:.2f} reached {day_limit:.2f}",
                clear=HaltClear.NEXT_TRADING_DAY,
                source="breakers",
            ):
                events.append(
                    BreakerEvent(
                        kind="GUARDED_DAILY_LOSS",
                        book=self.book,
                        strategy_id=trade.strategy_id,
                        message=(
                            f"guarded strategy {trade.strategy_id} paused for the day: "
                            f"lost {-state.day_realized:.2f} (cap {day_limit:.2f})"
                        ),
                        severity=Severity.WARNING,
                        detail={"loss": -state.day_realized, "limit": day_limit},
                    )
                )
        return events

    # -- operator / reconciliation hooks -----------------------------------

    def on_transfer(self, amount: float) -> None:
        """A deposit or withdrawal is not performance: shift the anchors with it."""
        self.day_start_equity += amount
        self.day_low_equity += amount
        self.peak_equity = max(self.peak_equity + amount, 0.0)

    def reset_drawdown(self, equity: float) -> None:
        """Operator acknowledged the drawdown: restart the high-water mark here."""
        self.peak_equity = equity

    def reset_strategy(self, strategy_id: str, open_pnl: float = 0.0) -> None:
        state = self._strategy(strategy_id)
        state.consecutive_losses = 0
        state.peak = state.realized + open_pnl

    # -- persistence --------------------------------------------------------

    def to_state(self) -> dict[str, Any]:
        return {
            "trading_day": self.trading_day.isoformat() if self.trading_day else None,
            "day_start_equity": self.day_start_equity,
            "day_low_equity": self.day_low_equity,
            "peak_equity": self.peak_equity,
            "strategies": {
                sid: {
                    "realized": s.realized,
                    "peak": s.peak,
                    "consecutive_losses": s.consecutive_losses,
                    "day_realized": s.day_realized,
                    "trades_today": s.trades_today,
                    "wins_today": s.wins_today,
                }
                for sid, s in sorted(self._strategies.items())
            },
        }

    def load_state(self, state: dict[str, Any]) -> None:
        day = state.get("trading_day")
        self.trading_day = date.fromisoformat(day) if day else None
        self.day_start_equity = float(state.get("day_start_equity", 0.0))
        self.day_low_equity = float(state.get("day_low_equity", self.day_start_equity))
        self.peak_equity = float(state.get("peak_equity", 0.0))
        for sid, raw in (state.get("strategies") or {}).items():
            self._strategies[sid] = _StrategyState(
                realized=float(raw.get("realized", 0.0)),
                peak=float(raw.get("peak", 0.0)),
                consecutive_losses=int(raw.get("consecutive_losses", 0)),
                day_realized=float(raw.get("day_realized", 0.0)),
                trades_today=int(raw.get("trades_today", 0)),
                wins_today=int(raw.get("wins_today", 0)),
            )
