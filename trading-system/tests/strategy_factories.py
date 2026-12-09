"""Builders shared by the regime and strategy tests.

Everything here is deterministic.  Bars are laid out on explicit time grids so a
test can say exactly which bar should trigger what, and :class:`StrategyDriver`
calls a strategy the way the engine is expected to: one closed bar at a time,
with the bar already appended to the read-only history the strategy sees.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from tests.helpers import T0, make_config
from tradesys.core.types import Bar, MarketEvent, Quote, Regime, RegimeState, Timeframe, TradeIntent
from tradesys.data.history import BarSeries
from tradesys.data.sessions import TradingCalendar
from tradesys.data.synthetic import SyntheticMarket
from tradesys.strategies.base import PositionView, Strategy, StrategyContext

CFG = make_config()
INSTRUMENTS = CFG.instrument_map()
CALENDAR = TradingCalendar(CFG.sessions, CFG.system.rollover)

PIP = 0.0001
#: Monday 2026-03-09 00:00 UTC.  London is on GMT that week, so UTC == London time.
MONDAY = datetime(2026, 3, 9, 0, 0, tzinfo=UTC)
TRENDS = (Regime.TREND_HIGH_VOL, Regime.TREND_LOW_VOL)
NOT_TRADEABLE = (Regime.CHOP_NO_TRADE, Regime.NEWS_BLACKOUT, Regime.UNKNOWN)


def ohlc(
    symbol: str,
    tf: Timeframe,
    open_ts: datetime,
    o: float,
    h: float,
    low: float,
    c: float,
    *,
    closed: bool = True,
) -> Bar:
    return Bar(
        symbol=symbol,
        timeframe=tf,
        open_ts=open_ts,
        close_ts=open_ts + timedelta(seconds=tf.seconds),
        open=o,
        high=h,
        low=low,
        close=c,
        volume=100.0,
        is_closed=closed,
    )


def bars_from_closes(
    closes: Sequence[float],
    *,
    symbol: str = "EUR_USD",
    tf: Timeframe = Timeframe.M15,
    start: datetime = T0,
    wick: float = 2 * PIP,
    first_open: float | None = None,
) -> list[Bar]:
    """Consecutive bars along a close path; each bar opens at the previous close."""
    out: list[Bar] = []
    prev = closes[0] if first_open is None else first_open
    for i, close in enumerate(closes):
        open_ts = start + timedelta(seconds=tf.seconds * i)
        out.append(ohlc(symbol, tf, open_ts, prev, max(prev, close) + wick, min(prev, close) - wick, close))
        prev = close
    return out


def as_forming(bar: Bar) -> Bar:
    """The same bar reported while it is still in progress."""
    return ohlc(bar.symbol, bar.timeframe, bar.open_ts, bar.open, bar.high, bar.low, bar.close, closed=False)


def regime_state(bar: Bar, regime: Regime, direction: int = 0) -> RegimeState:
    return RegimeState(bar.symbol, bar.timeframe, bar.close_ts, regime, trend_direction=direction)


def position(
    qty: float,
    avg_price: float,
    *,
    stop_loss: float | None = None,
    take_profit: float | None = None,
    opened_ts: datetime | None = None,
) -> PositionView:
    return PositionView(
        qty=qty,
        avg_price=avg_price,
        stop_loss=stop_loss,
        take_profit=take_profit,
        opened_ts=opened_ts,
        unrealized_pnl=0.0,
        initial_risk=0.0,
    )


def synthetic_bars(tf: Timeframe, days: int, seed: int, start: datetime = MONDAY) -> list[Bar]:
    """Closed bars of every configured symbol, ordered by time then symbol."""
    market = SyntheticMarket(INSTRUMENTS, tf, CALENDAR, seed=seed)
    return list(market.bars(start, start + timedelta(days=days)))


class StrategyDriver:
    """Feeds market events to one strategy and returns what it proposes.

    A closed bar is appended to the validated history *before* the strategy
    runs, so ``ctx.bars[-1]`` is the bar being processed.  That is the order the
    engine uses (``MarketState.on_bar`` first, then dispatch to strategies).
    """

    def __init__(self, strategy: Strategy, history_bars: int = 3_000) -> None:
        self.strategy = strategy
        self._history_bars = history_bars
        self._series: dict[tuple[str, Timeframe], BarSeries] = {}

    def series(self, symbol: str, tf: Timeframe) -> BarSeries:
        key = (symbol, tf)
        if key not in self._series:
            self._series[key] = BarSeries(symbol, tf, self._history_bars)
        return self._series[key]

    def context(
        self,
        symbol: str,
        tf: Timeframe,
        now: datetime,
        *,
        position: PositionView | None = None,
        working: bool = False,
        warmup: bool = False,
        sessions: frozenset[str] | None = None,
        quote: Quote | None = None,
        last_entry_ts: datetime | None = None,
    ) -> StrategyContext:
        return StrategyContext(
            now=now,
            instrument=INSTRUMENTS[symbol],
            bars=self.series(symbol, tf),
            position=position,
            has_working_entry=working,
            quote=quote,
            sessions=CALENDAR.active_sessions(now) if sessions is None else sessions,
            calendar=CALENDAR,
            is_warmup=warmup,
            history=lambda other: self._series.get((symbol, other)),
            last_entry_ts=last_entry_ts,
        )

    def feed(
        self,
        bar: Bar,
        *,
        regime: Regime = Regime.RANGE_BOUND,
        direction: int = 0,
        state: RegimeState | None = None,
        position: PositionView | None = None,
        working: bool = False,
        warmup: bool = False,
        sessions: frozenset[str] | None = None,
        delay_s: float = 1.0,
        last_entry_ts: datetime | None = None,
    ) -> list[TradeIntent]:
        """Deliver one closed bar ``delay_s`` seconds after it closed."""
        self.series(bar.symbol, bar.timeframe).append(bar)
        now = bar.close_ts + timedelta(seconds=delay_s)
        ctx = self.context(
            bar.symbol,
            bar.timeframe,
            now,
            position=position,
            working=working,
            warmup=warmup,
            sessions=sessions,
            last_entry_ts=last_entry_ts,
        )
        regime_now = state if state is not None else regime_state(bar, regime, direction)
        return self.strategy.on_market_event(MarketEvent.from_bar(bar, now), regime_now, ctx)

    def deliver(
        self,
        event: MarketEvent,
        *,
        regime: Regime = Regime.RANGE_BOUND,
        direction: int = 0,
        position: PositionView | None = None,
    ) -> list[TradeIntent]:
        """Deliver an arbitrary event (quote, forming bar, other timeframe) without touching history."""
        tf = event.bar.timeframe if event.bar is not None else self.strategy.timeframe
        ctx = self.context(event.symbol, tf, event.received_ts, position=position, quote=event.quote)
        state = RegimeState(event.symbol, tf, event.ts, regime, trend_direction=direction)
        return self.strategy.on_market_event(event, state, ctx)

    def feed_all(self, bars: Sequence[Bar], **kwargs: Any) -> list[TradeIntent]:
        """Feed several bars with the same context settings and collect everything proposed."""
        out: list[TradeIntent] = []
        for bar in bars:
            out.extend(self.feed(bar, **kwargs))
        return out
