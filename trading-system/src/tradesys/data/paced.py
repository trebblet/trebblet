"""Paced feeds: closed bars turned into a live-looking stream of quotes and bars.

Two sources share one pacing engine:

* the *synthetic* feed draws bars from :class:`~tradesys.data.synthetic.SyntheticMarket`
  forever - the venue-free way to run the whole live stack (demo, soak test);
* the *replay* feed reads historical bar files and plays them back once.

Both honour the :class:`~tradesys.data.feed.MarketDataFeed` contract, so the
engine cannot tell them from a real venue: quotes arrive while a bar forms,
the closed bar arrives at its close, and time passes on the injected clock
(which may run faster than real time).
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from datetime import datetime, timedelta
from itertools import pairwise

from tradesys.config.schema import PACED_QUOTES_PER_REAL_SECOND, AppConfig
from tradesys.core.clock import Clock
from tradesys.core.errors import ConfigError
from tradesys.core.instruments import Instrument
from tradesys.core.timeutil import from_ms, to_ms
from tradesys.core.types import Bar, Timeframe
from tradesys.data.feed import FeedItem, FeedStatus
from tradesys.data.replay import merge_bars
from tradesys.data.sessions import TradingCalendar
from tradesys.data.synthetic import SyntheticMarket, quote_from_mid

#: (open time, close time, the closed bars of that interval - empty while the market is shut).
Interval = tuple[datetime, datetime, list[Bar]]
Sleep = Callable[[float], Awaitable[None]]


def intrabar_path(bar: Bar, steps: int) -> list[float]:
    """Mid prices at ``steps`` evenly spaced instants from the open towards the close.

    The path is piecewise linear through open, both extremes and close (low first
    in a rising bar).  The extremes are placed *on* sampling instants, a third and
    two thirds of the way through, so that with three steps or more every price the
    bar says was traded is actually quoted: a stop at the bar's low is seen to trade
    here exactly as it is in a backtest of the same bar.
    """
    first, second = (bar.low, bar.high) if bar.close >= bar.open else (bar.high, bar.low)
    if steps < 3:
        return [bar.open, first][: max(steps, 0)]
    knots = [(0, bar.open), (round(steps / 3), first), (round(2 * steps / 3), second), (steps, bar.close)]
    path: list[float] = []
    for i in range(steps):
        for (i0, y0), (i1, y1) in pairwise(knots):
            if i == i0:
                path.append(y0)
                break
            if i < i1:
                path.append(y0 + (y1 - y0) * (i - i0) / (i1 - i0))
                break
    return path


class PacedBarFeed:
    """Plays intervals of closed bars against a clock."""

    def __init__(
        self,
        name: str,
        intervals: Iterator[Interval],
        history: Mapping[str, list[Bar]],
        *,
        timeframe: Timeframe,
        clock: Clock,
        speed: float,
        quote_spacing_s: float,
        spread: Callable[[str, datetime], float],
        precision: Mapping[str, int],
        finite: bool,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.name = name
        #: A finite feed ends for good (replay); an endless one is restarted if it stops.
        self.finite = finite
        self._intervals = intervals
        self._history = {symbol: list(bars) for symbol, bars in history.items()}
        self._timeframe = timeframe
        self._clock = clock
        self._speed = speed
        self._spacing = max(quote_spacing_s, speed / PACED_QUOTES_PER_REAL_SECOND)
        self._spread = spread
        self._precision = dict(precision)
        self._sleep = sleep
        self._closed = False

    def _is_closed(self) -> bool:
        return self._closed

    async def history(self, symbol: str, timeframe: Timeframe, count: int) -> list[Bar]:
        if timeframe is not self._timeframe:
            raise ValueError(f"{self.name} feed only serves {self._timeframe.value} bars")
        bars = self._history.get(symbol, [])
        return bars[-count:] if count > 0 else []

    async def _wait_until(self, ts: datetime) -> None:
        while not self._is_closed():
            remaining = (ts - self._clock.now()).total_seconds()
            if remaining <= 0.0:
                return
            await self._sleep(min(remaining / self._speed, 0.25))

    async def stream(self) -> AsyncIterator[FeedItem]:
        yield FeedStatus(self.name, True, self._clock.now(), "stream started")
        for open_ts, close_ts, bars in self._intervals:
            if self._is_closed():
                return
            if bars:
                span = (close_ts - open_ts).total_seconds()
                steps = max(1, math.ceil(span / self._spacing))
                paths = {bar.symbol: intrabar_path(bar, steps) for bar in bars}
                for i in range(steps):
                    due = open_ts + timedelta(seconds=span * i / steps)
                    if (self._clock.now() - due).total_seconds() > self._spacing:
                        continue  # joined mid-bar or fell behind: skip what is already history
                    await self._wait_until(due)
                    now = self._clock.now()
                    if self._is_closed() or now >= close_ts:
                        break
                    for bar in bars:
                        yield quote_from_mid(
                            bar.symbol,
                            now,
                            paths[bar.symbol][i],
                            self._spread(bar.symbol, now),
                            self._precision[bar.symbol],
                        )
            await self._wait_until(close_ts)
            if self._is_closed():
                return
            for bar in bars:
                yield bar

    async def close(self) -> None:
        self._closed = True


def _spread_fn(config: AppConfig, calendar: TradingCalendar) -> Callable[[str, datetime], float]:
    table = {
        inst.symbol: (inst.sim.spread_pips * float(inst.pip_size), inst.sim.rollover_spread_mult)
        for inst in config.instruments
    }

    def spread(symbol: str, ts: datetime) -> float:
        base, widen = table[symbol]
        return base * widen if calendar.in_rollover_blackout(ts) else base

    return spread


def synthetic_feed(
    config: AppConfig,
    instruments: Mapping[str, Instrument],
    calendar: TradingCalendar,
    clock: Clock,
    *,
    sleep: Sleep = asyncio.sleep,
) -> PacedBarFeed:
    """An endless synthetic market starting now, with enough generated past for warm-up."""
    base = config.data.base_timeframe
    span = timedelta(seconds=base.seconds)
    step_ms = base.seconds * 1000
    boundary = from_ms(to_ms(clock.now()) // step_ms * step_ms)  # open of the interval in progress
    # Weekends carry no bars: ask for 7 calendar days per 5 trading days, plus a spare weekend.
    lookback = span * math.ceil(config.data.warmup_base_bars * 1.4) + timedelta(days=3)
    market = SyntheticMarket(instruments, base, calendar, seed=config.data.feed.seed)
    history: dict[str, list[Bar]] = {symbol: [] for symbol in instruments}
    for bar in market.bars(boundary - lookback, boundary):
        history[bar.symbol].append(bar)

    def intervals() -> Iterator[Interval]:
        cursor = boundary
        while True:
            yield cursor, cursor + span, list(market.bars(cursor, cursor + span))
            cursor += span

    return PacedBarFeed(
        "synthetic",
        intervals(),
        history,
        timeframe=base,
        clock=clock,
        speed=config.data.feed.speed,
        quote_spacing_s=config.data.feed.quote_poll_interval_s,
        spread=_spread_fn(config, calendar),
        precision={symbol: inst.price_precision for symbol, inst in instruments.items()},
        finite=False,
        sleep=sleep,
    )


def replay_start(config: AppConfig, data: Mapping[str, list[Bar]]) -> datetime:
    """Where a replay begins: after the warm-up bars (at most half of the data)."""
    closes = sorted({bar.close_ts for bars in data.values() for bar in bars})
    if len(closes) < 2:
        raise ConfigError("not enough historical bars to replay")
    index = min(config.data.warmup_base_bars, len(closes) // 2)
    if index > 0:
        return closes[index - 1]
    return closes[0] - timedelta(seconds=config.data.base_timeframe.seconds)


def replay_feed(
    config: AppConfig,
    instruments: Mapping[str, Instrument],
    calendar: TradingCalendar,
    clock: Clock,
    data: Mapping[str, list[Bar]],
    start: datetime,
    *,
    sleep: Sleep = asyncio.sleep,
) -> PacedBarFeed:
    """Historical bar files played back once from ``start`` (the clock should start there)."""
    base = config.data.base_timeframe
    missing = sorted(set(instruments) - {symbol for symbol, bars in data.items() if bars})
    if missing:
        raise ConfigError(f"replay feed: no bars for {', '.join(missing)}")
    history = {s: [b for b in bars if b.close_ts <= start] for s, bars in data.items() if s in instruments}
    live = {s: [b for b in bars if b.open_ts >= start] for s, bars in data.items() if s in instruments}

    def intervals() -> Iterator[Interval]:
        group: list[Bar] = []
        for bar in merge_bars(live):
            if group and bar.open_ts != group[0].open_ts:
                yield group[0].open_ts, group[0].close_ts, group
                group = []
            group.append(bar)
        if group:
            yield group[0].open_ts, group[0].close_ts, group

    return PacedBarFeed(
        "replay",
        intervals(),
        history,
        timeframe=base,
        clock=clock,
        speed=config.data.feed.speed,
        quote_spacing_s=config.data.feed.quote_poll_interval_s,
        spread=_spread_fn(config, calendar),
        precision={symbol: inst.price_precision for symbol, inst in instruments.items()},
        finite=True,
        sleep=sleep,
    )
