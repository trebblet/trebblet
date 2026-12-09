"""Tests for the strategy contract, the registry and the three built-in strategies.

Expected behaviour comes from the module docstrings and parameter comments:

* a strategy only ever reacts to *closed* bars of its own timeframe, proposes
  nothing during warm-up, and only proposes entries when it is flat, has no
  working entry, and the regime and session allow it;
* every entry carries a protective stop on the losing side of the reference
  price and a deterministic idempotency key;
* trend following buys/sells Donchian breakouts in the direction of the EMA
  trend, risks ``stop_atr_mult`` ATRs and trails a stop that only tightens;
* mean reversion fades stretched closes in a range, targets the mean and gets
  out on a time stop or when a trend develops against the position;
* the session breakout trades a break of the quiet-hours range at most once per
  symbol per day, with a stop inside the range, a target proportional to it and
  a hard time exit.

Scenarios are hand-built bar sequences; the numbers a scenario relies on (ATR,
EMA, channel, z-score, RSI) are recomputed with the stand-alone indicator
classes, which have their own tests.
"""

from __future__ import annotations

import dataclasses
import itertools
import math
import statistics
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from tests.helpers import T0, quote
from tests.strategy_factories import (
    CALENDAR,
    INSTRUMENTS,
    NOT_TRADEABLE,
    PIP,
    TRENDS,
    StrategyDriver,
    as_forming,
    bars_from_closes,
    ohlc,
    position,
    regime_state,
    synthetic_bars,
)
from tradesys.config.schema import RegimeConfig, StrategyConfig
from tradesys.core import ids
from tradesys.core.errors import ConfigError
from tradesys.core.types import (
    Bar,
    IntentType,
    MarketEvent,
    OrderType,
    Regime,
    RegimeState,
    Side,
    Timeframe,
    TradeIntent,
)
from tradesys.indicators.core import ATR, EMA, RSI, Donchian
from tradesys.regime.classifier import RegimeClassifier
from tradesys.strategies import available, create_strategy
from tradesys.strategies.base import PositionView, Strategy, StrategyContext, StrategyParams, bars_since
from tradesys.strategies.mean_reversion import MeanReversionParams, MeanReversionStrategy
from tradesys.strategies.registry import register, strategy_class
from tradesys.strategies.session_breakout import SessionBreakoutParams, SessionBreakoutStrategy
from tradesys.strategies.trend_following import TrendFollowingParams, TrendFollowingStrategy

M5, M15, H1 = Timeframe.M5, Timeframe.M15, Timeframe.H1
LONDON = ZoneInfo("Europe/London")
ENTRY, EXIT, MODIFY = IntentType.ENTRY, IntentType.EXIT, IntentType.MODIFY_PROTECTION
SECOND = timedelta(seconds=1)


# --------------------------------------------------------------------------- small helpers


def last_atr(bars: Sequence[Bar], period: int) -> float:
    indicator = ATR(period)
    for b in bars:
        indicator.update(b)
    assert indicator.value is not None
    return indicator.value


def last_ema(closes: Sequence[float], period: int) -> float:
    indicator = EMA(period)
    for close in closes:
        indicator.update(close)
    assert indicator.value is not None
    return indicator.value


def last_rsi(closes: Sequence[float], period: int) -> float:
    indicator = RSI(period)
    for close in closes:
        indicator.update(close)
    assert indicator.value is not None
    return indicator.value


def prior_channel(bars: Sequence[Bar], period: int) -> tuple[float, float]:
    """Highest high and lowest low of the ``period`` bars before the last one."""
    indicator = Donchian(period)
    for b in bars:
        indicator.update(b)
    assert indicator.upper is not None and indicator.lower is not None
    return indicator.upper, indicator.lower


def zscore(closes: Sequence[float], lookback: int) -> float | None:
    """z-score of the last close inside the last ``lookback`` closes; None when they are all equal."""
    window = closes[-lookback:]
    spread = statistics.pstdev(window)
    return None if spread == 0 else (window[-1] - statistics.fmean(window)) / spread


def kinds(intents: Iterable[TradeIntent]) -> list[tuple[IntentType, Side]]:
    return [(i.intent_type, i.side) for i in intents]


def opened_on(bar: Bar, side: Side, *, stop: float | None, target: float | None = None) -> PositionView:
    """The position a market entry proposed on ``bar`` leads to: filled at the close, a second later."""
    return position(
        1_000.0 * side.sign, bar.close, stop_loss=stop, take_profit=target, opened_ts=bar.close_ts + SECOND
    )


# --------------------------------------------------------------------------- scenarios

TREND_PARAMS = TrendFollowingParams(
    entry_channel=10,
    exit_channel=5,
    ema_fast=3,
    ema_slow=8,
    atr_period=5,
    stop_atr_mult=2.0,
    trail_atr_mult=3.0,
    trail_step_atr=0.25,
)
MR_PARAMS = MeanReversionParams(
    lookback=10,
    entry_z=2.0,
    exit_z=0.25,
    rsi_period=3,
    atr_period=3,
    stop_atr_mult=2.0,
    min_reward_atr=0.5,
    max_hold_bars=5,
)
SB_PARAMS = SessionBreakoutParams()

#: Index of the first bar that leaves the sideways base in the trend scenarios.
TREND_SIGNAL = 30
#: Index of the stretched close in the mean-reversion scenarios.
MR_SIGNAL = 20
#: Mean-reversion prices sit on an exact binary grid so that "all closes equal" is exact.
GRID = 1 / 8192

MON, TUE, WED, THU = (date(2026, 3, d) for d in (9, 10, 11, 12))
#: The quiet-hours range every ``london_day`` traces between 00:00 and 08:00.
RANGE_CLOSES = (1.1006, 1.1010, 1.1014, 1.1018, 1.1014, 1.1010, 1.1006, 1.1010)
RANGE_HIGH, RANGE_LOW, RANGE_MID = 1.1020, 1.1000, 1.1010


def trend_strategy(params: TrendFollowingParams = TREND_PARAMS, **kwargs: Any) -> TrendFollowingStrategy:
    return TrendFollowingStrategy("trend", M15, ["EUR_USD"], params, **kwargs)


def meanrev_strategy(params: MeanReversionParams = MR_PARAMS, **kwargs: Any) -> MeanReversionStrategy:
    return MeanReversionStrategy("meanrev", M5, ["EUR_USD"], params, **kwargs)


def breakout_strategy(params: SessionBreakoutParams = SB_PARAMS, **kwargs: Any) -> SessionBreakoutStrategy:
    return SessionBreakoutStrategy("breakout", H1, ["EUR_USD", "GBP_USD"], params, **kwargs)


def trend_bars(sign: int, legs: int = 20, step: float = 10 * PIP) -> list[Bar]:
    """30 sideways M15 bars around 1.1000, then ``legs`` bars that each close ``step`` further away."""
    base = [1.1000 + 2 * PIP * (1 if i % 2 else -1) for i in range(TREND_SIGNAL)]
    return bars_from_closes(base + [1.1000 + sign * step * (k + 1) for k in range(legs)], tf=M15)


def px(k: float) -> float:
    return 1.25 + k * GRID


def stretch_bars(target: int, tail: Sequence[float] = ()) -> list[Bar]:
    """20 M5 closes alternating one grid step around 1.25, one close at ``target`` steps, then ``tail``."""
    steps = [1 if i % 2 else -1 for i in range(MR_SIGNAL)] + [target, *tail]
    return bars_from_closes([px(k) for k in steps], tf=M5, wick=GRID / 2)


def london_day(
    day: date,
    later: Sequence[float] = (),
    *,
    hours: Iterable[int] = range(24),
    symbol: str = "EUR_USD",
) -> list[Bar]:
    """H1 bars of one London calendar day.

    Hours 0-7 trace the same quiet range every day (low 1.1000, high 1.1020).
    ``later`` lists the closes of the bars from 08:00 on; its last value (the
    middle of the range when it is empty) is held for the rest of the day.
    ``hours`` selects which of the 24 bars are returned.
    """
    closes = list(RANGE_CLOSES)
    level = RANGE_MID
    for i in range(16):
        level = later[i] if i < len(later) else level
        closes.append(level)
    wanted = set(hours)
    out: list[Bar] = []
    prev = 1.1002
    for hour, close in enumerate(closes):
        if hour in wanted:
            open_ts = datetime(day.year, day.month, day.day, hour, tzinfo=LONDON).astimezone(UTC)
            out.append(
                ohlc(symbol, H1, open_ts, prev, max(prev, close) + 2 * PIP, min(prev, close) - 2 * PIP, close)
            )
        prev = close
    return out


def breakout_bars(close: float, day: date = WED) -> list[Bar]:
    """Two quiet days, then ``day`` up to and including an 08:00-09:00 bar closing at ``close``."""
    return london_day(MON) + london_day(TUE) + london_day(day, [close], hours=range(9))


@dataclass(frozen=True)
class Scenario:
    """A bar sequence whose last bar is the first on which the strategy should propose an entry."""

    name: str
    build: Callable[..., Strategy]
    bars: tuple[Bar, ...]
    regime: Regime
    direction: int
    side: Side

    @property
    def signal(self) -> Bar:
        return self.bars[-1]

    def driver(self, **overrides: Any) -> StrategyDriver:
        return StrategyDriver(self.build(**overrides))

    def prime(self, driver: StrategyDriver, **kwargs: Any) -> None:
        """Feed everything before the signal bar; none of it may produce a proposal."""
        for b in self.bars[:-1]:
            assert driver.feed(b, regime=self.regime, direction=self.direction, **kwargs) == []

    def fire(self, driver: StrategyDriver | None = None, **kwargs: Any) -> list[TradeIntent]:
        """Prime a driver (a fresh one by default) and return what the signal bar produces."""
        if driver is None:
            driver = self.driver()
            self.prime(driver)
        kwargs.setdefault("regime", self.regime)
        kwargs.setdefault("direction", self.direction)
        return driver.feed(self.signal, **kwargs)


SCENARIOS = (
    Scenario(
        "trend-long",
        trend_strategy,
        tuple(trend_bars(1)[: TREND_SIGNAL + 1]),
        Regime.TREND_LOW_VOL,
        1,
        Side.BUY,
    ),
    Scenario(
        "trend-short",
        trend_strategy,
        tuple(trend_bars(-1)[: TREND_SIGNAL + 1]),
        Regime.TREND_HIGH_VOL,
        -1,
        Side.SELL,
    ),
    Scenario("meanrev-long", meanrev_strategy, tuple(stretch_bars(-12)), Regime.RANGE_BOUND, 0, Side.BUY),
    Scenario("meanrev-short", meanrev_strategy, tuple(stretch_bars(12)), Regime.RANGE_BOUND, 0, Side.SELL),
    Scenario(
        "breakout-long", breakout_strategy, tuple(breakout_bars(1.1030)), Regime.RANGE_BOUND, 0, Side.BUY
    ),
    Scenario(
        "breakout-short", breakout_strategy, tuple(breakout_bars(1.0990)), Regime.TREND_LOW_VOL, -1, Side.SELL
    ),
)
BY_NAME = {scn.name: scn for scn in SCENARIOS}
all_scenarios = pytest.mark.parametrize("scn", SCENARIOS, ids=lambda scn: scn.name)


# --------------------------------------------------------------------------- the contract, for every strategy


@all_scenarios
def test_the_signal_bar_proposes_exactly_one_protected_entry(scn: Scenario) -> None:
    driver = scn.driver()
    scn.prime(driver)
    bar = scn.signal
    intents = scn.fire(driver, delay_s=2.0)
    assert len(intents) == 1
    intent = intents[0]

    assert intent.intent_type is ENTRY
    assert intent.side is scn.side
    assert intent.order_type is OrderType.MARKET and intent.entry_price is None and intent.ttl_s is None
    # "Protective stop. Mandatory for ENTRY" - and it has to sit on the losing side of the entry.
    assert intent.stop_loss is not None and math.isfinite(intent.stop_loss) and intent.stop_loss > 0
    assert (bar.close - intent.stop_loss) * scn.side.sign > 0
    if intent.take_profit is not None:
        assert (intent.take_profit - bar.close) * scn.side.sign > 0
    assert intent.reduce_fraction is None
    assert 0.0 < intent.confidence <= 1.0
    assert intent.reason

    strategy = driver.strategy
    assert (intent.strategy_id, intent.symbol, intent.timeframe) == (
        strategy.strategy_id,
        bar.symbol,
        bar.timeframe,
    )
    assert intent.bar_close_ts == bar.close_ts
    assert intent.created_ts == bar.close_ts + 2 * SECOND
    assert intent.correlation_id == MarketEvent.from_bar(bar, intent.created_ts).correlation_id
    assert all(isinstance(v, str) or math.isfinite(v) for v in intent.meta.values())


@all_scenarios
def test_replaying_the_same_bar_gives_the_same_idempotency_key(scn: Scenario) -> None:
    (first,) = scn.fire(delay_s=1.0)
    # A fresh instance (say, after a crash) that sees the same history and gets the bar later.
    (second,) = scn.fire(delay_s=45.0)
    assert first.created_ts != second.created_ts
    assert first.idempotency_key == second.idempotency_key
    assert first.intent_id == second.intent_id
    bar = scn.signal
    assert first.idempotency_key == ids.idempotency_key(
        first.strategy_id, bar.symbol, bar.timeframe, bar.close_ts, scn.side, ENTRY
    )
    assert (
        dataclasses.replace(first, created_ts=second.created_ts, correlation_id=second.correlation_id)
        == second
    )


@pytest.mark.parametrize(
    ("scn", "regime"),
    [
        pytest.param(scn, regime, id=f"{scn.name}-{regime.value}")
        for scn in SCENARIOS
        for regime in Regime
        if regime not in scn.build().allowed_regimes
    ],
)
def test_no_entry_outside_the_allowed_regimes(scn: Scenario, regime: Regime) -> None:
    assert scn.fire(regime=regime) == []


@pytest.mark.parametrize(
    ("scn", "regime"),
    [
        pytest.param(scn, regime, id=f"{scn.name}-{regime.value}")
        for scn in SCENARIOS
        for regime in sorted(scn.build().allowed_regimes)
    ],
)
def test_entry_in_every_allowed_regime(scn: Scenario, regime: Regime) -> None:
    assert kinds(scn.fire(regime=regime)) == [(ENTRY, scn.side)]


@all_scenarios
def test_allowed_regimes_can_be_overridden_per_strategy(scn: Scenario) -> None:
    # Another tradeable regime than the one the scenario runs in.
    only = next(r for r in (Regime.RANGE_BOUND, Regime.TREND_HIGH_VOL) if r is not scn.regime)
    driver = scn.driver(allowed_regimes=frozenset({only}))
    scn.prime(driver)
    assert scn.fire(driver) == []

    driver = scn.driver(allowed_regimes=frozenset({only}))
    for b in scn.bars[:-1]:
        assert driver.feed(b, regime=only, direction=scn.direction) == []
    assert kinds(scn.fire(driver, regime=only)) == [(ENTRY, scn.side)]


@all_scenarios
def test_no_entry_while_an_entry_order_is_already_working(scn: Scenario) -> None:
    assert scn.fire(working=True) == []


@all_scenarios
@pytest.mark.parametrize("held", [Side.BUY, Side.SELL], ids=["long", "short"])
def test_no_entry_while_already_in_a_position(scn: Scenario, held: Side) -> None:
    bar = scn.signal
    stop = bar.close - held.sign * 50 * PIP
    intents = scn.fire(position=opened_on(scn.bars[-2], held, stop=stop))
    assert all(intent.intent_type is not ENTRY for intent in intents)
    # Whatever it proposes for the open position reduces or protects it.
    assert all(intent.side is held.opposite for intent in intents)


@all_scenarios
def test_a_zero_quantity_position_counts_as_flat(scn: Scenario) -> None:
    flat = position(0.0, 0.0)
    assert kinds(scn.fire(position=flat)) == [(ENTRY, scn.side)]


@all_scenarios
def test_no_entry_outside_the_allowed_sessions(scn: Scenario) -> None:
    driver = scn.driver(allowed_sessions=frozenset({"tokyo"}))
    scn.prime(driver, sessions=frozenset({"tokyo"}))
    assert scn.fire(driver, sessions=frozenset({"london", "new_york"})) == []

    driver = scn.driver(allowed_sessions=frozenset({"tokyo"}))
    scn.prime(driver, sessions=frozenset({"tokyo"}))
    assert kinds(scn.fire(driver, sessions=frozenset({"tokyo", "london"}))) == [(ENTRY, scn.side)]


@all_scenarios
def test_no_intents_during_warm_up(scn: Scenario) -> None:
    driver = scn.driver()
    for b in scn.bars:
        assert driver.feed(b, regime=scn.regime, direction=scn.direction, warmup=True) == []


@all_scenarios
def test_warm_up_still_primes_the_indicators(scn: Scenario) -> None:
    """ "during warm-up indicators update but every intent is discarded" """
    control = scn.fire()
    driver = scn.driver()
    scn.prime(driver, warmup=True)
    assert scn.fire(driver) == control != []


@all_scenarios
def test_quotes_forming_bars_and_other_timeframes_are_ignored(scn: Scenario) -> None:
    control = scn.fire()
    assert len(control) == 1

    driver = scn.driver()
    scn.prime(driver)
    bar = scn.signal
    received = bar.close_ts + SECOND
    wild = ohlc(
        bar.symbol,
        bar.timeframe,
        bar.open_ts,
        bar.open,
        bar.high + 0.02,
        bar.low - 0.02,
        bar.close,
        closed=False,
    )
    other = M5 if bar.timeframe is not M5 else M15
    noise = [
        MarketEvent.from_quote(quote(bar.symbol, bar.close_ts, bid=bar.close), received),
        MarketEvent.from_bar(as_forming(bar), received),
        MarketEvent.from_bar(wild, received),
        # The signal bar itself, closed, but labelled with a timeframe the strategy does not trade.
        MarketEvent.from_bar(dataclasses.replace(bar, timeframe=other), received),
    ]
    for event in noise:
        assert driver.deliver(event, regime=scn.regime, direction=scn.direction) == []
    # None of it reached the indicators either: the real bar still yields exactly the control proposal.
    assert scn.fire(driver) == control


# --------------------------------------------------------------------------- base class and registry


class _Recorder(Strategy):
    """Minimal strategy that proposes an entry on every bar it is shown."""

    type_name = "recorder-not-registered"
    default_allowed_regimes = frozenset({Regime.RANGE_BOUND})
    default_allowed_sessions = frozenset({"london"})

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.seen: list[Bar] = []

    def warmup_bars(self) -> int:
        return 7

    def on_bar(
        self, event: MarketEvent, bar: Bar, regime: RegimeState, ctx: StrategyContext
    ) -> list[TradeIntent]:
        self.seen.append(bar)
        return [self.entry(event, bar, Side.BUY, stop_loss=bar.close - 10 * PIP)]


def recorder(**kwargs: Any) -> _Recorder:
    return _Recorder("rec", M15, ["EUR_USD"], StrategyParams(), **kwargs)


def test_only_closed_bars_of_the_strategy_timeframe_reach_on_bar() -> None:
    strategy = recorder()
    driver = StrategyDriver(strategy)
    bars = bars_from_closes([1.1 + 0.0001 * i for i in range(9)], tf=M15)
    # Every bar is seen, but an entry needs ``warmup_bars()`` closed bars behind it.
    for bar in bars[:6]:
        assert driver.feed(bar) == []
    assert kinds(driver.feed(bars[6])) == [(ENTRY, Side.BUY)]
    received = bars[7].close_ts + SECOND
    for event in (
        MarketEvent.from_quote(quote(ts=bars[7].close_ts), received),
        MarketEvent.from_bar(as_forming(bars[7]), received),
        MarketEvent.from_bar(dataclasses.replace(bars[7], timeframe=H1), received),
    ):
        assert driver.deliver(event) == []
    assert strategy.seen == bars[:7]
    # Warm-up: the bar is processed, the proposal is thrown away.
    assert driver.feed(bars[7], warmup=True) == []
    assert strategy.seen == bars[:8]
    assert strategy.required_history() == {M15: 7}


class _Manager(_Recorder):
    """Proposes an entry, a full exit and a stop move on every bar."""

    def on_bar(
        self, event: MarketEvent, bar: Bar, regime: RegimeState, ctx: StrategyContext
    ) -> list[TradeIntent]:
        held = position(10_000.0, avg_price=bar.close)
        return [
            self.entry(event, bar, Side.BUY, stop_loss=bar.close - 10 * PIP),
            self.exit(event, bar, held, reason="test"),
            self.modify_protection(event, bar, held, stop_loss=bar.close - 5 * PIP),
        ]


def test_a_strategy_short_of_its_warm_up_may_manage_a_position_but_not_open_one() -> None:
    """A restart can leave a strategy holding a position with fewer bars in memory than it needs for a
    signal.  It must still be able to get out; what it may not do is act on half-built indicators."""
    strategy = _Manager("rec", M15, ["EUR_USD"], StrategyParams())
    driver = StrategyDriver(strategy)
    bars = bars_from_closes([1.1 + 0.0001 * i for i in range(8)], tf=M15)
    for bar in bars[:6]:
        proposed = {intent.intent_type for intent in driver.feed(bar)}
        assert proposed == {IntentType.EXIT, IntentType.MODIFY_PROTECTION}
    assert ENTRY in {intent.intent_type for intent in driver.feed(bars[6])}


def test_bars_already_in_the_history_count_towards_the_warm_up() -> None:
    """The engine loads history before it dispatches the first bar; a strategy that first sees a symbol
    then (or again after a parameter change) is as warm as the bars behind it."""
    strategy = recorder()
    driver = StrategyDriver(strategy)
    bars = bars_from_closes([1.1 + 0.0001 * i for i in range(12)], tf=M15)
    for bar in bars[:6]:
        driver.series(bar.symbol, bar.timeframe).append(bar)
    # Six bars of history plus this one make seven.
    assert kinds(driver.feed(bars[6])) == [(ENTRY, Side.BUY)]
    # New parameters put the strategy back to cold; the history warms it up again at once.
    strategy.update_params(_OtherParams())
    assert kinds(driver.feed(bars[7])) == [(ENTRY, Side.BUY)]
    # The same parameters again change nothing.
    strategy.update_params(_OtherParams())
    assert kinds(driver.feed(bars[8])) == [(ENTRY, Side.BUY)]


def test_a_parameter_change_with_too_little_history_goes_back_to_waiting() -> None:
    strategy = recorder()
    driver = StrategyDriver(strategy, history_bars=4)
    bars = bars_from_closes([1.1 + 0.0001 * i for i in range(12)], tf=M15)
    for bar in bars[:6]:
        assert driver.feed(bar) == []
    assert kinds(driver.feed(bars[6])) == [(ENTRY, Side.BUY)]
    strategy.update_params(_OtherParams())
    # Only four bars are kept, so after the change the strategy is four bars warm, not seven.
    assert driver.feed(bars[7]) == []
    assert driver.feed(bars[8]) == []
    assert driver.feed(bars[9]) == []
    assert kinds(driver.feed(bars[10])) == [(ENTRY, Side.BUY)]


class _OtherParams(StrategyParams):
    marker: int = 1


@pytest.mark.parametrize(
    ("regime", "sessions", "held", "working", "expected"),
    [
        (Regime.RANGE_BOUND, {"london"}, None, False, True),
        (Regime.RANGE_BOUND, {"london", "new_york"}, None, False, True),
        (Regime.RANGE_BOUND, {"london"}, 0.0, False, True),
        (Regime.TREND_LOW_VOL, {"london"}, None, False, False),
        (Regime.UNKNOWN, {"london"}, None, False, False),
        (Regime.RANGE_BOUND, {"tokyo"}, None, False, False),
        (Regime.RANGE_BOUND, set(), None, False, False),
        (Regime.RANGE_BOUND, {"london"}, 1_000.0, False, False),
        (Regime.RANGE_BOUND, {"london"}, -1_000.0, False, False),
        (Regime.RANGE_BOUND, {"london"}, None, True, False),
    ],
)
def test_may_enter_needs_flat_no_working_entry_allowed_regime_and_session(
    regime: Regime, sessions: set[str], held: float | None, working: bool, expected: bool
) -> None:
    strategy = recorder()
    driver = StrategyDriver(strategy)
    ctx = driver.context(
        "EUR_USD",
        M15,
        T0,
        position=None if held is None else position(held, 1.1),
        working=working,
        sessions=frozenset(sessions),
    )
    state = RegimeState("EUR_USD", M15, T0, regime)
    assert strategy.may_enter(state, ctx) is expected


def test_a_strategy_without_session_restrictions_may_enter_in_any_session() -> None:
    strategy = trend_strategy()
    assert strategy.allowed_sessions is None
    ctx = StrategyDriver(strategy).context("EUR_USD", M15, T0, sessions=frozenset())
    assert strategy.session_allows_entry(ctx)


@pytest.mark.parametrize(("qty", "closing_side"), [(1_000.0, Side.SELL), (-1_000.0, Side.BUY)])
def test_exit_and_protection_intents_are_on_the_closing_side(qty: float, closing_side: Side) -> None:
    strategy = recorder()
    (bar,) = bars_from_closes([1.1], tf=M15)
    event = MarketEvent.from_bar(bar, bar.close_ts + SECOND)
    held = position(qty, 1.1, stop_loss=1.09)
    assert held.direction == closing_side.opposite.sign
    assert held.is_long == (qty > 0) and held.is_short == (qty < 0)

    out = strategy.exit(event, bar, held, "because")
    assert (out.intent_type, out.side, out.reason) == (EXIT, closing_side, "because")
    assert out.stop_loss is None and out.take_profit is None

    moved = strategy.modify_protection(event, bar, held, stop_loss=1.095)
    assert (moved.intent_type, moved.side, moved.stop_loss) == (MODIFY, closing_side, 1.095)
    assert len({out.idempotency_key, moved.idempotency_key}) == 2


def test_bars_since_returns_the_closed_bars_that_ended_after_a_moment() -> None:
    bars = bars_from_closes([1.1, 1.1001, 1.1002, 1.1003, 1.1004], tf=M15)
    driver = StrategyDriver(recorder())
    for b in bars:
        driver.series("EUR_USD", M15).append(b)
    ctx = driver.context("EUR_USD", M15, bars[-1].close_ts)

    assert bars_since(ctx, None) == []
    assert bars_since(ctx, bars[2].close_ts) == bars[3:]
    assert bars_since(ctx, bars[2].close_ts + SECOND) == bars[3:]
    assert bars_since(ctx, bars[2].close_ts - SECOND) == bars[2:]
    assert bars_since(ctx, bars[0].open_ts) == bars
    assert bars_since(ctx, bars[-1].close_ts) == []


def test_an_intent_carries_no_size() -> None:
    """ "A strategy's *proposal*.  It carries no size and no authority." """
    names = {f.name for f in dataclasses.fields(TradeIntent)}
    assert not names & {"qty", "quantity", "size", "units", "notional", "leverage"}


def strategy_config(type_name: str, **overrides: Any) -> StrategyConfig:
    fields: dict[str, object] = {
        "id": "s1",
        "type": type_name,
        "timeframe": "M15",
        "symbols": {"GBP_USD": 1.0, "EUR_USD": 0.5},
        "capital_weight": 0.2,
    }
    return StrategyConfig(**{**fields, **overrides})


def test_the_three_built_in_archetypes_are_registered() -> None:
    assert {"mean_reversion", "session_breakout", "trend_following"} <= set(available())
    assert available() == sorted(available())
    assert strategy_class("trend_following") is TrendFollowingStrategy
    assert strategy_class("mean_reversion") is MeanReversionStrategy
    assert strategy_class("session_breakout") is SessionBreakoutStrategy


@pytest.mark.parametrize(
    ("type_name", "cls", "params_cls", "regimes", "sessions"),
    [
        ("trend_following", TrendFollowingStrategy, TrendFollowingParams, set(TRENDS), None),
        ("mean_reversion", MeanReversionStrategy, MeanReversionParams, {Regime.RANGE_BOUND}, None),
        (
            "session_breakout",
            SessionBreakoutStrategy,
            SessionBreakoutParams,
            {*TRENDS, Regime.RANGE_BOUND},
            {"london"},
        ),
    ],
)
def test_create_strategy_builds_an_archetype_with_its_defaults(
    type_name: str,
    cls: type[Strategy],
    params_cls: type[StrategyParams],
    regimes: set[Regime],
    sessions: set[str] | None,
) -> None:
    strategy = create_strategy(strategy_config(type_name))
    assert type(strategy) is cls
    assert strategy.strategy_id == "s1"
    assert strategy.timeframe is M15
    assert sorted(strategy.symbols) == ["EUR_USD", "GBP_USD"]
    assert strategy.params == params_cls()
    assert strategy.allowed_regimes == regimes
    assert strategy.allowed_sessions == sessions
    # No archetype may open risk in a regime that is flagged as untradeable.
    assert not strategy.allowed_regimes & set(NOT_TRADEABLE)
    assert strategy.warmup_bars() > 0
    assert strategy.required_history() == {M15: strategy.warmup_bars()}


def test_trend_following_and_mean_reversion_are_allowed_in_disjoint_regimes() -> None:
    assert not TrendFollowingStrategy.default_allowed_regimes & MeanReversionStrategy.default_allowed_regimes


def test_create_strategy_applies_overrides_from_the_config() -> None:
    cfg = strategy_config(
        "mean_reversion",
        timeframe="M5",
        allowed_regimes=["RANGE_BOUND", "TREND_LOW_VOL"],
        allowed_sessions=["tokyo"],
        params={"lookback": 25, "entry_order": "limit"},
    )
    strategy = create_strategy(cfg)
    assert isinstance(strategy, MeanReversionStrategy)
    assert strategy.timeframe is M5
    assert strategy.allowed_regimes == {Regime.RANGE_BOUND, Regime.TREND_LOW_VOL}
    assert strategy.allowed_sessions == {"tokyo"}
    assert strategy.params == MeanReversionParams(lookback=25, entry_order="limit")


def test_create_strategy_rejects_an_unknown_type() -> None:
    with pytest.raises(ConfigError) as err:
        create_strategy(strategy_config("grid_martingale"))
    assert "grid_martingale" in str(err.value)
    # The message tells the operator what would have been valid.
    assert "trend_following" in str(err.value)


@pytest.mark.parametrize(
    ("type_name", "params", "needle"),
    [
        ("trend_following", {"entry_chanel": 30}, "entry_chanel"),
        ("trend_following", {"entry_channel": 2}, "entry_channel"),
        ("trend_following", {"entry_channel": "wide"}, "entry_channel"),
        ("trend_following", {"stop_atr_mult": 0}, "stop_atr_mult"),
        ("trend_following", {"stop_atr_mult": -1.5}, "stop_atr_mult"),
        ("trend_following", {"ema_fast": 60, "ema_slow": 20}, "ema_fast"),
        ("trend_following", {"entry_channel": 10, "exit_channel": 20}, "exit_channel"),
        ("mean_reversion", {"lookback": 3}, "lookback"),
        ("mean_reversion", {"entry_z": 0}, "entry_z"),
        ("mean_reversion", {"rsi_oversold": 60}, "rsi_oversold"),
        ("mean_reversion", {"rsi_overbought": 40}, "rsi_overbought"),
        ("mean_reversion", {"max_hold_bars": 0}, "max_hold_bars"),
        ("mean_reversion", {"entry_order": "stop"}, "entry_order"),
        ("mean_reversion", {"stop_atr_mult": None}, "stop_atr_mult"),
        ("session_breakout", {"range_end": "25:00"}, "range_end"),
        ("session_breakout", {"range_start": "09:00", "range_end": "08:00"}, "range_start"),
        ("session_breakout", {"entry_end": "07:00"}, "entry_end"),
        ("session_breakout", {"flat_time": "11:00"}, "flat_time"),
        ("session_breakout", {"min_range_atr": 5.0, "max_range_atr": 4.0}, "min_range_atr"),
        ("session_breakout", {"stop_at": "far"}, "stop_at"),
        ("session_breakout", {"target_range_mult": 0}, "target_range_mult"),
        ("session_breakout", {"tz": ""}, "tz"),
        ("session_breakout", {"lookback": 10}, "lookback"),
    ],
)
def test_create_strategy_rejects_bad_params(type_name: str, params: dict[str, object], needle: str) -> None:
    with pytest.raises(ConfigError) as err:
        create_strategy(strategy_config(type_name, params=params))
    message = str(err.value)
    assert "s1" in message, "the message should say which strategy is misconfigured"
    assert needle in message


@pytest.mark.parametrize("tz", ["Nowhere/City", "Europe"])
def test_create_strategy_reports_an_unknown_time_zone_as_a_config_error(tz: str) -> None:
    with pytest.raises(ConfigError) as err:
        create_strategy(strategy_config("session_breakout", params={"tz": tz}))
    assert "tz" in str(err.value)


def test_register_refuses_classes_it_cannot_tell_apart() -> None:
    assert register(TrendFollowingStrategy) is TrendFollowingStrategy  # registering twice is harmless

    class Nameless(_Recorder):
        type_name = ""

    with pytest.raises(TypeError):
        register(Nameless)

    class Impostor(_Recorder):
        type_name = "trend_following"

    with pytest.raises(ValueError, match="trend_following"):
        register(Impostor)
    assert strategy_class("trend_following") is TrendFollowingStrategy
    assert "recorder-not-registered" not in available()


def test_strategy_params_are_strict_and_immutable() -> None:
    params = TrendFollowingParams()
    with pytest.raises(Exception, match="frozen"):
        params.entry_channel = 5  # type: ignore[misc]
    for cls in (TrendFollowingParams, MeanReversionParams, SessionBreakoutParams):
        with pytest.raises(Exception, match="not_a_parameter"):
            cls(not_a_parameter=1)


# --------------------------------------------------------------------------- trend following


@pytest.mark.parametrize("name", ["trend-long", "trend-short"])
def test_trend_following_enters_a_channel_breakout_and_risks_stop_atr_mult_atrs(name: str) -> None:
    scn = BY_NAME[name]
    bars, bar, sign = scn.bars, scn.signal, scn.side.sign
    closes = [b.close for b in bars]
    upper, lower = prior_channel(bars, TREND_PARAMS.entry_channel)
    fast, slow = last_ema(closes, TREND_PARAMS.ema_fast), last_ema(closes, TREND_PARAMS.ema_slow)
    # The scenario: a close beyond the prior channel with the fast EMA on the same side of the slow one.
    assert bar.close > upper if sign > 0 else bar.close < lower
    assert (fast - slow) * sign > 0

    (intent,) = scn.fire()
    atr = last_atr(bars, TREND_PARAMS.atr_period)
    assert intent.stop_loss == pytest.approx(bar.close - sign * TREND_PARAMS.stop_atr_mult * atr, abs=1e-12)
    # It "lets the winner run": no fixed target.
    assert intent.take_profit is None


@pytest.mark.parametrize("sign", [1, -1], ids=["long", "short"])
def test_trend_following_does_not_chase_a_breakout_against_the_ema_trend(sign: int) -> None:
    """It enters "while the fast EMA agrees with the slow EMA" - a pop against a long slide does not qualify."""
    slow_emas = TrendFollowingParams(entry_channel=5, exit_channel=3, ema_fast=10, ema_slow=30, atr_period=5)
    quick_emas = TrendFollowingParams(entry_channel=5, exit_channel=3, ema_fast=2, ema_slow=3, atr_period=5)
    slide = [sign * 5 * PIP * (60 - i) for i in range(61)]
    pause = [PIP * (1 if i % 2 else -1) for i in range(6)]
    bars = bars_from_closes([1.1000 + x for x in [*slide, *pause, sign * 8 * PIP]], tf=M15)
    closes = [b.close for b in bars]
    upper, lower = prior_channel(bars, slow_emas.entry_channel)
    assert bars[-1].close > upper if sign > 0 else bars[-1].close < lower

    def pop(params: TrendFollowingParams) -> list[TradeIntent]:
        driver = StrategyDriver(trend_strategy(params))
        for b in bars[:-1]:
            driver.feed(b, regime=Regime.CHOP_NO_TRADE)
        return driver.feed(bars[-1], regime=Regime.TREND_LOW_VOL, direction=sign)

    # Same bars, same breakout, the regime even agrees with it: only the EMA trend differs.
    assert (last_ema(closes, slow_emas.ema_fast) - last_ema(closes, slow_emas.ema_slow)) * sign < 0
    assert pop(slow_emas) == []
    assert (last_ema(closes, quick_emas.ema_fast) - last_ema(closes, quick_emas.ema_slow)) * sign > 0
    assert kinds(pop(quick_emas)) == [(ENTRY, Side.BUY if sign > 0 else Side.SELL)]


@pytest.mark.parametrize("name", ["trend-long", "trend-short"])
def test_trend_following_does_not_trade_against_the_direction_the_regime_reports(name: str) -> None:
    """``trend_direction``: "+1 uptrend, -1 downtrend".  A trend follower does not buy a reported downtrend."""
    scn = BY_NAME[name]
    assert scn.fire(direction=-scn.direction) == []
    assert kinds(scn.fire(direction=scn.direction)) == [(ENTRY, scn.side)]


def follow(
    driver: StrategyDriver, bars: Sequence[Bar], held: PositionView, regime: Regime, direction: int
) -> tuple[list[tuple[Bar, TradeIntent, PositionView]], PositionView]:
    """Feed ``bars`` while holding ``held``, applying every stop modification the strategy proposes.

    Returns (bar, intent, position before the intent) for every proposal, and the final position.
    """
    log: list[tuple[Bar, TradeIntent, PositionView]] = []
    for b in bars:
        for intent in driver.feed(b, regime=regime, direction=direction, position=held):
            log.append((b, intent, held))
            if intent.intent_type is MODIFY:
                assert intent.stop_loss is not None
                held = dataclasses.replace(held, stop_loss=intent.stop_loss)
    return log, held


def check_trail(
    log: Sequence[tuple[Bar, TradeIntent, PositionView]], bars: Sequence[Bar], signal: Bar, side: Side
) -> None:
    """Every proposal in ``log`` is a legitimate step of a chandelier stop for the trade entered on ``signal``.

    ``bars`` is everything the strategy has been fed, oldest first.
    """
    sign = side.sign
    atr = ATR(TREND_PARAMS.atr_period)
    atr_at = {b.close_ts: atr.update(b) for b in bars}
    for b, intent, before in log:
        assert kinds([intent]) == [(MODIFY, side.opposite)]
        assert intent.stop_loss is not None and before.stop_loss is not None
        moved = (intent.stop_loss - before.stop_loss) * sign
        # "Minimum improvement, in ATRs, before the trailing stop is re-issued."
        assert moved >= TREND_PARAMS.trail_step_atr * atr_at[b.close_ts] - 1e-12
        # It trails behind price: never at or through the close that produced it ...
        assert (b.close - intent.stop_loss) * sign > 0
        # ... and never closer to the best price since entry than the configured trail distance.
        since_entry = [x for x in bars if signal.close_ts < x.close_ts <= b.close_ts]
        best = max(x.high for x in since_entry) if sign > 0 else min(x.low for x in since_entry)
        assert (best - intent.stop_loss) * sign >= TREND_PARAMS.trail_atr_mult * atr_at[b.close_ts] - 1e-12


def trail_lag(bars: Sequence[Bar], signal: Bar, side: Side, stop: float | None) -> float:
    """How many ATRs ``stop`` sits behind a level hung ``trail_atr_mult`` ATRs from the best close since entry."""
    assert stop is not None
    sign = side.sign
    atr = last_atr(bars, TREND_PARAMS.atr_period)
    best = max(b.close * sign for b in bars if b.close_ts > signal.close_ts) * sign
    return (best - sign * TREND_PARAMS.trail_atr_mult * atr - stop) * sign / atr


def enter_trend(
    bars: Sequence[Bar], scn: Scenario, *, base: Regime | None = None
) -> tuple[StrategyDriver, PositionView]:
    """Feed ``bars``; the last one must be the first to propose an entry.  Returns the position it opens.

    ``base`` is the regime reported before the signal bar (the scenario's own regime by default).
    """
    driver = StrategyDriver(trend_strategy())
    for b in bars[:-1]:
        assert driver.feed(b, regime=scn.regime if base is None else base, direction=scn.direction) == []
    (entry,) = driver.feed(bars[-1], regime=scn.regime, direction=scn.direction)
    assert kinds([entry]) == [(ENTRY, scn.side)]
    return driver, opened_on(bars[-1], scn.side, stop=entry.stop_loss)


@pytest.mark.parametrize("name", ["trend-long", "trend-short"])
def test_trend_following_trailing_stop_only_ever_tightens(name: str) -> None:
    scn = BY_NAME[name]
    sign = scn.side.sign
    bars = trend_bars(sign, legs=20)
    driver, held = enter_trend(bars[: TREND_SIGNAL + 1], scn)
    entry_stop = held.stop_loss
    after_entry = bars[TREND_SIGNAL + 1 :]

    log, held = follow(driver, after_entry, held, scn.regime, scn.direction)
    assert log, "a 190-pip run in the trade's favour must move the stop"
    check_trail(log, bars, scn.signal, scn.side)
    assert len(log) >= 10
    assert held.stop_loss is not None and entry_stop is not None
    assert (held.stop_loss - entry_stop) * sign > 100 * PIP
    # It keeps up: what is in place is less than one re-issue step behind the chandelier level.
    assert trail_lag(bars, scn.signal, scn.side, held.stop_loss) < TREND_PARAMS.trail_step_atr

    # A violent bar against the trade inflates ATR.  A chandelier level computed from it would sit
    # far below the stop already in place; the stop must stay where it is.
    last = after_entry[-1]
    shock = ohlc(
        last.symbol,
        M15,
        last.close_ts,
        last.close,
        max(last.close, last.close - sign * 80 * PIP) + 2 * PIP,
        min(last.close, last.close - sign * 80 * PIP) - 2 * PIP,
        last.close - sign * 3 * PIP,
    )
    assert last_atr([*bars, shock], TREND_PARAMS.atr_period) > 1.5 * last_atr(bars, TREND_PARAMS.atr_period)
    assert driver.feed(shock, regime=scn.regime, direction=scn.direction, position=held) == []


@pytest.mark.parametrize("name", ["trend-long", "trend-short"])
def test_trend_following_reissues_the_stop_only_after_a_full_step_of_improvement(name: str) -> None:
    """ "Minimum improvement, in ATRs, before the trailing stop is re-issued." """
    scn = BY_NAME[name]
    sign = scn.side.sign
    run = trend_bars(sign, legs=10)
    peak = run[-1]
    # A five-pip pullback, then 40 small bars creeping back towards (never beyond) the best close.
    rest_closes = [peak.close - sign * (5.0 - 0.1 * k) * PIP for k in range(41)]
    rest = bars_from_closes(rest_closes, tf=M15, start=peak.close_ts, first_open=peak.close)
    bars = [*run, *rest]
    driver, held = enter_trend(run[: TREND_SIGNAL + 1], scn)
    _, held = follow(driver, run[TREND_SIGNAL + 1 :], held, scn.regime, scn.direction)

    # The ranges are a fraction of what they were in the run, so ATR falls on every bar of the rest and
    # the chandelier level (best close - ``trail_atr_mult`` ATRs) creeps towards price on every bar.
    atrs = [last_atr(bars[:n], TREND_PARAMS.atr_period) for n in range(len(run), len(bars) + 1)]
    assert all(later < earlier for earlier, later in itertools.pairwise(atrs))

    reissued = 0
    for n in range(len(run) + 1, len(bars) + 1):
        log, held = follow(driver, [bars[n - 1]], held, scn.regime, scn.direction)
        check_trail(log, bars[:n], scn.signal, scn.side)
        assert trail_lag(bars[:n], scn.signal, scn.side, held.stop_loss) < TREND_PARAMS.trail_step_atr
        reissued += len(log)
    # Still trailing, but only when a full step has accumulated: most bars leave the stop alone.
    assert 5 <= reissued <= len(rest) // 2


@pytest.mark.parametrize("name", ["trend-long", "trend-short"])
def test_trend_following_trails_from_the_trades_own_best_price_not_an_older_peak(name: str) -> None:
    scn = BY_NAME[name]
    sign = scn.side.sign
    quiet = [2 * PIP * (1 if i % 2 else -1) for i in range(12)]
    spike = [20 * PIP * k for k in (1, 2, 3, 4, 5, 4, 3, 2, 1, 0)]
    base = [2 * PIP * (1 if i % 2 else -1) for i in range(24)]
    rally = [10 * PIP * (k + 1) for k in range(8)]
    bars = bars_from_closes([1.1000 + sign * x for x in [*quiet, *spike, *base, *rally]], tf=M15)
    signal_index = len(quiet) + len(spike) + len(base)
    signal = bars[signal_index]
    # The history holds a 100-pip spike that the new breakout never gets back to.
    old_peak = max(b.close * sign for b in bars[:signal_index])
    assert old_peak > max(max(b.high * sign, b.low * sign) for b in bars[signal_index:]) + 10 * PIP

    # The spike itself is not traded (no tradeable regime then); the entry is the fresh breakout.
    driver, held = enter_trend(bars[: signal_index + 1], scn, base=Regime.CHOP_NO_TRADE)
    moves = 0
    for n in range(signal_index + 2, len(bars) + 1):
        log, held = follow(driver, [bars[n - 1]], held, scn.regime, scn.direction)
        check_trail(log, bars[:n], signal, scn.side)
        assert trail_lag(bars[:n], signal, scn.side, held.stop_loss) < TREND_PARAMS.trail_step_atr
        moves += len(log)
    assert moves >= 5


@pytest.mark.parametrize("name", ["trend-long", "trend-short"])
def test_trend_following_never_moves_the_stop_through_the_market(name: str) -> None:
    scn = BY_NAME[name]
    sign = scn.side.sign
    wick = 0.5 * PIP
    base = [2 * PIP * (1 if i % 2 else -1) for i in range(TREND_SIGNAL)]
    rally = [10 * PIP * (k + 1) for k in range(12)]
    run = bars_from_closes([1.1000 + sign * x for x in [*base, *rally]], tf=M15, wick=wick)
    driver, held = enter_trend(run[: TREND_SIGNAL + 1], scn)
    _, held = follow(driver, run[TREND_SIGNAL + 1 :], held, scn.regime, scn.direction)
    stop, peak = held.stop_loss, run[-1]
    assert stop is not None

    # Price falls back to two pips inside the stop and rests there in very small bars.  The stop is
    # never touched, but ATR shrinks, so a level hung ``trail_atr_mult`` ATRs from the best close
    # ends up beyond the price: on the side where it would no longer be a protective stop.
    shelf = stop + sign * 2 * PIP
    rest = bars_from_closes([shelf] * 8, tf=M15, start=peak.close_ts, first_open=peak.close, wick=wick)
    seen = list(run)
    through_the_market = 0
    for b in rest:
        seen.append(b)
        assert ((b.low if sign > 0 else b.high) - stop) * sign > 0
        level = peak.close - sign * TREND_PARAMS.trail_atr_mult * last_atr(seen, TREND_PARAMS.atr_period)
        through_the_market += (level - b.close) * sign >= 0
        for intent in driver.feed(b, regime=scn.regime, direction=scn.direction, position=held):
            assert intent.intent_type is not ENTRY
            if intent.intent_type is MODIFY:
                assert intent.stop_loss is not None and held.stop_loss is not None
                assert (b.close - intent.stop_loss) * sign > 0
                assert (intent.stop_loss - held.stop_loss) * sign >= 0
                held = dataclasses.replace(held, stop_loss=intent.stop_loss)
    assert through_the_market >= 5


@pytest.mark.parametrize("name", ["trend-long", "trend-short"])
def test_trend_following_exits_when_price_closes_through_the_exit_channel(name: str) -> None:
    scn = BY_NAME[name]
    sign = scn.side.sign
    bars = trend_bars(sign, legs=10)
    driver = scn.driver()
    scn.prime(driver)
    (entry,) = scn.fire(driver)
    held = opened_on(scn.signal, scn.side, stop=entry.stop_loss)
    log, held = follow(driver, bars[TREND_SIGNAL + 1 :], held, scn.regime, scn.direction)
    assert all(intent.intent_type is MODIFY for _, intent, _ in log)

    # One bar gives back seven bars of progress: a close beyond the prior ``exit_channel`` extreme.
    last = bars[-1]
    reversal_close = last.close - sign * 70 * PIP
    (reversal,) = bars_from_closes([reversal_close], tf=M15, start=last.close_ts, first_open=last.close)
    upper, lower = prior_channel([*bars, reversal], TREND_PARAMS.exit_channel)
    assert reversal.close < lower if sign > 0 else reversal.close > upper

    out = driver.feed(reversal, regime=scn.regime, direction=scn.direction, position=held)
    assert kinds(out) == [(EXIT, scn.side.opposite)]
    assert out[0].stop_loss is None and out[0].take_profit is None
    # Flat again: the same bar does not produce exits or stop changes.
    flat = scn.driver()
    for b in bars:
        flat.feed(b, regime=Regime.CHOP_NO_TRADE)
    assert all(
        i.intent_type is ENTRY for i in flat.feed(reversal, regime=scn.regime, direction=scn.direction)
    )


def test_trend_following_warm_up_covers_its_slowest_indicator() -> None:
    params = TrendFollowingParams()
    strategy = trend_strategy(params)
    assert strategy.warmup_bars() > max(params.entry_channel, params.ema_slow, params.atr_period)
    assert trend_strategy().warmup_bars() > max(
        TREND_PARAMS.entry_channel, TREND_PARAMS.ema_slow, TREND_PARAMS.atr_period
    )


# --------------------------------------------------------------------------- mean reversion


@pytest.mark.parametrize("name", ["meanrev-long", "meanrev-short"])
def test_mean_reversion_fades_a_stretched_close_and_targets_the_mean(name: str) -> None:
    scn = BY_NAME[name]
    bars, bar, sign = scn.bars, scn.signal, scn.side.sign
    closes = [b.close for b in bars]
    z = zscore(closes, MR_PARAMS.lookback)
    rsi = last_rsi(closes, MR_PARAMS.rsi_period)
    atr = last_atr(bars, MR_PARAMS.atr_period)
    mean = statistics.fmean(closes[-MR_PARAMS.lookback :])
    # The scenario: stretched by more than entry_z with RSI at the matching extreme, mean far enough away.
    assert z is not None and z * sign <= -MR_PARAMS.entry_z
    assert rsi <= MR_PARAMS.rsi_oversold if sign > 0 else rsi >= MR_PARAMS.rsi_overbought
    assert abs(mean - bar.close) >= MR_PARAMS.min_reward_atr * atr

    (intent,) = scn.fire()
    assert intent.side is scn.side
    assert intent.stop_loss == pytest.approx(bar.close - sign * MR_PARAMS.stop_atr_mult * atr, abs=1e-12)
    assert intent.take_profit == pytest.approx(mean, abs=1e-12)


def test_mean_reversion_can_rest_a_limit_order_at_the_signal_close() -> None:
    scn = BY_NAME["meanrev-long"]
    params = MR_PARAMS.model_copy(update={"entry_order": "limit", "limit_ttl_bars": 3})
    driver = StrategyDriver(meanrev_strategy(params))
    scn.prime(driver)
    (intent,) = scn.fire(driver)
    assert (intent.intent_type, intent.side, intent.order_type) == (ENTRY, Side.BUY, OrderType.LIMIT)
    assert intent.entry_price == scn.signal.close
    # "Lifetime of a resting limit entry, in bars of the strategy timeframe."
    assert intent.ttl_s == 3 * M5.seconds
    assert intent.stop_loss is not None and intent.stop_loss < intent.entry_price
    assert intent.take_profit is not None and intent.take_profit > intent.entry_price


@pytest.mark.parametrize("name", ["meanrev-long", "meanrev-short"])
@pytest.mark.parametrize(
    "override",
    [
        pytest.param({"entry_z": 4.0}, id="not-stretched-enough"),
        pytest.param({"rsi_oversold": 5.0, "rsi_overbought": 95.0}, id="rsi-not-at-an-extreme"),
        pytest.param({"min_reward_atr": 25.0}, id="mean-too-close-to-be-worth-it"),
    ],
)
def test_mean_reversion_skips_setups_that_miss_a_condition(name: str, override: dict[str, float]) -> None:
    scn = BY_NAME[name]
    sign = scn.side.sign
    params = MeanReversionParams(**{**MR_PARAMS.model_dump(), **override})
    closes = [b.close for b in scn.bars]
    z = zscore(closes, params.lookback)
    rsi = last_rsi(closes, params.rsi_period)
    reward = abs(statistics.fmean(closes[-params.lookback :]) - scn.signal.close)
    assert z is not None
    # With MR_PARAMS all three conditions hold on the signal bar; the override breaks exactly one.
    met = {
        "stretched": z * sign <= -params.entry_z,
        "rsi": rsi <= params.rsi_oversold if sign > 0 else rsi >= params.rsi_overbought,
        "reward": reward >= params.min_reward_atr * last_atr(scn.bars, params.atr_period),
    }
    assert sorted(met.values()) == [False, True, True]

    driver = StrategyDriver(meanrev_strategy(params))
    scn.prime(driver)
    assert scn.fire(driver) == []


def test_mean_reversion_time_stop() -> None:
    scn = BY_NAME["meanrev-long"]
    bars = stretch_bars(-12, tail=[-12] * 8)
    driver = scn.driver()
    scn.prime(driver)
    (entry,) = scn.fire(driver)
    held = opened_on(scn.signal, Side.BUY, stop=entry.stop_loss, target=entry.take_profit)

    closes = [b.close for b in bars]
    for i in range(MR_SIGNAL + 1, len(bars)):
        z = zscore(closes[: i + 1], MR_PARAMS.lookback)
        # Price never reverts in this scenario, so only the clock can end the trade.
        assert z is not None and z < -MR_PARAMS.exit_z
        out = driver.feed(bars[i], position=held)
        if i - MR_SIGNAL < MR_PARAMS.max_hold_bars:
            assert out == []
        else:
            # ... and it keeps asking for as long as the position is still there.
            assert kinds(out) == [(EXIT, Side.SELL)]


def frozen_after_the_stretch() -> tuple[list[Bar], list[int]]:
    """The stretched close, then a market that prints that same close 14 more times.

    Returns the bars and the indices after the entry at which the last
    ``lookback`` closes are all identical, i.e. where a z-score does not exist.
    """
    bars = stretch_bars(-12, tail=[-12] * 14)
    closes = [b.close for b in bars]
    frozen = [
        i for i in range(MR_SIGNAL + 1, len(bars)) if zscore(closes[: i + 1], MR_PARAMS.lookback) is None
    ]
    return bars, frozen


def held_through(bars: Sequence[Bar]) -> dict[int, list[TradeIntent]]:
    """Take the long entry of the mean-reversion scenario and hold it through ``bars``."""
    scn = BY_NAME["meanrev-long"]
    driver = scn.driver()
    scn.prime(driver)
    (entry,) = scn.fire(driver)
    held = opened_on(scn.signal, Side.BUY, stop=entry.stop_loss, target=entry.take_profit)
    return {i: driver.feed(bars[i], position=held) for i in range(MR_SIGNAL + 1, len(bars))}


def test_mean_reversion_time_stop_in_a_market_that_freezes_scenario_check() -> None:
    bars, frozen = frozen_after_the_stretch()
    # The z-score stops existing well after the time stop is due ...
    assert frozen == list(range(MR_SIGNAL + MR_PARAMS.lookback - 1, len(bars)))
    assert frozen[0] - MR_SIGNAL > MR_PARAMS.max_hold_bars
    # ... and until then the overdue position is exited on every bar.
    out = held_through(bars)
    due = range(MR_SIGNAL + MR_PARAMS.max_hold_bars, frozen[0])
    assert len(due) == 4 and all(kinds(out[i]) == [(EXIT, Side.SELL)] for i in due)


def test_mean_reversion_time_stop_fires_even_when_the_z_score_is_undefined() -> None:
    """ "gets out on a time stop": the clock does not depend on the z-score being defined."""
    bars, frozen = frozen_after_the_stretch()
    out = held_through(bars)
    assert frozen and all(kinds(out[i]) == [(EXIT, Side.SELL)] for i in frozen)


@pytest.mark.parametrize(
    ("name", "regime", "direction", "exits"),
    [
        ("meanrev-long", Regime.TREND_HIGH_VOL, -1, True),
        ("meanrev-long", Regime.TREND_LOW_VOL, -1, True),
        ("meanrev-long", Regime.TREND_LOW_VOL, 1, False),
        ("meanrev-long", Regime.RANGE_BOUND, -1, False),
        ("meanrev-long", Regime.CHOP_NO_TRADE, -1, False),
        ("meanrev-short", Regime.TREND_HIGH_VOL, 1, True),
        ("meanrev-short", Regime.TREND_LOW_VOL, 1, True),
        ("meanrev-short", Regime.TREND_HIGH_VOL, -1, False),
        ("meanrev-short", Regime.RANGE_BOUND, 1, False),
    ],
)
def test_mean_reversion_exits_when_a_trend_develops_against_the_position(
    name: str, regime: Regime, direction: int, exits: bool
) -> None:
    scn = BY_NAME[name]
    target = -12 if scn.side is Side.BUY else 12
    bars = stretch_bars(target, tail=[target])
    driver = scn.driver()
    scn.prime(driver)
    (entry,) = scn.fire(driver)
    held = opened_on(scn.signal, scn.side, stop=entry.stop_loss, target=entry.take_profit)

    out = driver.feed(bars[-1], regime=regime, direction=direction, position=held)
    assert kinds(out) == ([(EXIT, scn.side.opposite)] if exits else [])


@pytest.mark.parametrize(
    ("name", "next_close", "exits"),
    [
        ("meanrev-long", 0, True),
        ("meanrev-long", -10, False),
        ("meanrev-short", 0, True),
        ("meanrev-short", 10, False),
    ],
)
def test_mean_reversion_exits_once_price_is_back_at_the_mean(name: str, next_close: int, exits: bool) -> None:
    scn = BY_NAME[name]
    sign = scn.side.sign
    bars = stretch_bars(-12 * sign, tail=[next_close])
    z = zscore([b.close for b in bars], MR_PARAMS.lookback)
    assert z is not None and (z * sign >= -MR_PARAMS.exit_z) == exits

    driver = scn.driver()
    scn.prime(driver)
    (entry,) = scn.fire(driver)
    held = opened_on(scn.signal, scn.side, stop=entry.stop_loss, target=entry.take_profit)
    assert kinds(driver.feed(bars[-1], position=held)) == ([(EXIT, scn.side.opposite)] if exits else [])


def test_mean_reversion_proposes_nothing_for_a_position_it_does_not_have() -> None:
    scn = BY_NAME["meanrev-long"]
    bars = stretch_bars(-12, tail=[-12, -12, 0, 1, -1, 1, -1, 1])
    driver = scn.driver()
    out = [intent for b in bars for intent in driver.feed(b)]
    assert out and all(intent.intent_type is ENTRY for intent in out)


def test_mean_reversion_warm_up_covers_its_slowest_indicator() -> None:
    params = MeanReversionParams()
    strategy = meanrev_strategy(params)
    assert strategy.warmup_bars() >= max(params.lookback, params.rsi_period + 1, params.atr_period)


# --------------------------------------------------------------------------- session breakout


@pytest.mark.parametrize(
    ("name", "stop_at", "stop", "target"),
    [
        ("breakout-long", "mid", RANGE_MID, 1.1030 + 1.5 * 0.0020),
        ("breakout-long", "opposite", RANGE_LOW, 1.1030 + 1.5 * 0.0020),
        ("breakout-short", "mid", RANGE_MID, 1.0990 - 1.5 * 0.0020),
        ("breakout-short", "opposite", RANGE_HIGH, 1.0990 - 1.5 * 0.0020),
    ],
)
def test_session_breakout_trades_a_close_beyond_the_quiet_hours_range(
    name: str, stop_at: str, stop: float, target: float
) -> None:
    scn = BY_NAME[name]
    params = SessionBreakoutParams(stop_at=stop_at)
    bars, bar = scn.bars, scn.signal
    # The scenario: today's 00:00-08:00 range is 1.1000-1.1020, a tradeable size in ATRs, and the
    # 08:00-09:00 bar closes beyond it by more than the buffer.
    today = [b for b in bars if b.open_ts.date() == WED and b is not bar]
    assert len(today) == 8
    assert max(b.high for b in today) == pytest.approx(RANGE_HIGH)
    assert min(b.low for b in today) == pytest.approx(RANGE_LOW)
    atr = last_atr(bars, params.atr_period)
    assert params.min_range_atr * atr <= RANGE_HIGH - RANGE_LOW <= params.max_range_atr * atr
    beyond = bar.close - RANGE_HIGH if scn.side is Side.BUY else RANGE_LOW - bar.close
    assert beyond > params.buffer_atr * atr

    driver = StrategyDriver(breakout_strategy(params))
    scn.prime(driver)
    (intent,) = scn.fire(driver)
    assert (intent.intent_type, intent.side, intent.order_type) == (ENTRY, scn.side, OrderType.MARKET)
    # "a stop inside the range, a target proportional to the range"
    assert intent.stop_loss == pytest.approx(stop, abs=1e-9)
    assert intent.stop_loss is not None
    assert RANGE_LOW - 1e-9 <= intent.stop_loss <= RANGE_HIGH + 1e-9
    assert intent.take_profit == pytest.approx(target, abs=1e-9)


@pytest.mark.parametrize("name", ["breakout-long", "breakout-short"])
@pytest.mark.parametrize(
    ("override", "trades"),
    [
        pytest.param({}, True, id="defaults"),
        pytest.param({"min_range_atr": 6.0}, False, id="range-too-narrow"),
        pytest.param({"min_range_atr": 0.5, "max_range_atr": 1.5}, False, id="range-too-wide"),
        pytest.param({"buffer_atr": 3.0}, False, id="close-does-not-clear-the-buffer"),
    ],
)
def test_session_breakout_range_and_buffer_filters(
    name: str, override: dict[str, float], trades: bool
) -> None:
    scn = BY_NAME[name]
    params = SessionBreakoutParams(**override)
    atr = last_atr(scn.bars, params.atr_period)
    height = RANGE_HIGH - RANGE_LOW
    in_bounds = params.min_range_atr * atr <= height <= params.max_range_atr * atr
    beyond = scn.signal.close - RANGE_HIGH if scn.side is Side.BUY else RANGE_LOW - scn.signal.close
    cleared = beyond > params.buffer_atr * atr
    assert (in_bounds and cleared) == trades
    assert in_bounds != cleared or trades, "each case breaks exactly one of the two filters"

    driver = StrategyDriver(breakout_strategy(params))
    scn.prime(driver)
    assert kinds(scn.fire(driver)) == ([(ENTRY, scn.side)] if trades else [])


@pytest.mark.parametrize(
    ("hour", "trades"),
    [(8, True), (10, True), (12, False), (15, False), (21, False)],
    ids=lambda v: f"bar-opens-{v:02d}h" if isinstance(v, int) and not isinstance(v, bool) else "",
)
def test_session_breakout_only_enters_during_the_entry_window(hour: int, trades: bool) -> None:
    # Quiet until ``hour``, then one bar that closes far above the range.
    later = [RANGE_MID] * (hour - 8) + [1.1030]
    bars = london_day(MON) + london_day(TUE) + london_day(WED, later, hours=range(hour + 1))
    driver = StrategyDriver(breakout_strategy(SessionBreakoutParams(min_range_atr=1.0)))
    assert driver.feed_all(bars[:-1], sessions=frozenset({"london"})) == []
    out = driver.feed(bars[-1], sessions=frozenset({"london"}))
    assert kinds(out) == ([(ENTRY, Side.BUY)] if trades else [])


def test_session_breakout_needs_todays_range() -> None:
    """Yesterday's range is not today's: without quiet-hours bars today there is nothing to break."""
    driver = StrategyDriver(breakout_strategy())
    assert driver.feed_all(london_day(MON) + london_day(TUE)) == []
    # The feed was down overnight; data resumes at 08:00 with a bar far above yesterday's range.
    assert driver.feed_all(london_day(WED, [1.1030, 1.1040], hours=range(8, 12))) == []


def test_session_breakout_does_not_trade_a_range_it_mostly_missed() -> None:
    """It trades "the high-low range of a quiet window": one bar out of eight has not measured that."""
    params = SessionBreakoutParams(min_range_atr=0.5)
    quiet_days = london_day(MON) + london_day(TUE)

    # The feed came back just before the open: of the 00:00-08:00 window only the 07:00 bar exists.
    late = london_day(WED, [1.1030], hours=[7, 8])
    lone, pop = late
    atr = last_atr([*quiet_days, *late], params.atr_period)
    # Its own high-low would pass the size filter and the 08:00 bar closes far beyond it ...
    assert params.min_range_atr * atr <= lone.high - lone.low <= params.max_range_atr * atr
    assert pop.close > lone.high + params.buffer_atr * atr
    driver = StrategyDriver(breakout_strategy(params))
    assert driver.feed_all(quiet_days) == []
    # ... but that is one bar's range, not the window's.
    assert driver.feed_all(late) == []

    # Control: with the whole window on record the same 08:00 bar is traded.
    whole = StrategyDriver(breakout_strategy(params))
    assert whole.feed_all(quiet_days + london_day(WED, hours=range(8))) == []
    assert kinds(whole.feed(pop)) == [(ENTRY, Side.BUY)]


def test_session_breakout_uses_local_time_of_the_configured_zone() -> None:
    """In summer 08:00 London is 07:00 UTC: the first entry bar opens at 07:00 UTC, not 08:00."""
    mon, tue, wed = (date(2026, 6, d) for d in (8, 9, 10))
    bars = london_day(mon) + london_day(tue) + london_day(wed, [1.1030], hours=range(9))
    signal = bars[-1]
    assert signal.open_ts == datetime(2026, 6, 10, 7, 0, tzinfo=UTC)
    driver = StrategyDriver(breakout_strategy())
    assert driver.feed_all(bars[:-1]) == []
    (intent,) = driver.feed(signal)
    assert (intent.side, intent.stop_loss) == (Side.BUY, pytest.approx(RANGE_MID))

    # The same strategy told to think in UTC sees that bar as part of the 00:00-08:00 range.
    in_utc = StrategyDriver(breakout_strategy(SessionBreakoutParams(tz="UTC")))
    assert in_utc.feed_all(bars) == []


ONE_ATTEMPT = SessionBreakoutParams(min_range_atr=1.0)


@pytest.mark.parametrize("second", [1.1027, 1.0990], ids=["same-side-again", "other-side"])
def test_session_breakout_makes_at_most_one_attempt_per_symbol_per_day(second: float) -> None:
    quiet_days = london_day(MON) + london_day(TUE)
    wednesday = london_day(WED, [1.1026, 1.1016, second], hours=range(11))
    by_hour = {b.open_ts.hour: b for b in wednesday}
    second_side = Side.BUY if second > RANGE_HIGH else Side.SELL

    # Control: had the 08:00 break not been taken (an entry was already working), the 10:00 bar
    # would be a perfectly good breakout.
    control = StrategyDriver(breakout_strategy(ONE_ATTEMPT))
    assert control.feed_all(quiet_days + wednesday[:8]) == []
    assert control.feed(by_hour[8], working=True) == []
    assert control.feed(by_hour[9]) == []
    assert kinds(control.feed(by_hour[10])) == [(ENTRY, second_side)]

    driver = StrategyDriver(breakout_strategy(ONE_ATTEMPT))
    assert driver.feed_all(quiet_days + wednesday[:8]) == []
    (first,) = driver.feed(by_hour[8])
    assert kinds([first]) == [(ENTRY, Side.BUY)]
    # The trade is on during the next bar and stopped out before the one after.
    held = opened_on(by_hour[8], Side.BUY, stop=first.stop_loss, target=first.take_profit)
    assert driver.feed(by_hour[9], position=held) == []
    assert driver.feed(by_hour[10]) == []

    # The next day starts with a clean slate.
    thursday = london_day(THU, [1.0990], hours=range(9))
    assert driver.feed_all(london_day(WED, [1.1026, 1.1016, second], hours=range(11, 24))) == []
    assert driver.feed_all(thursday[:-1]) == []
    assert kinds(driver.feed(thursday[-1])) == [(ENTRY, Side.SELL)]


def test_session_breakout_attempts_are_counted_per_symbol() -> None:
    driver = StrategyDriver(breakout_strategy(ONE_ATTEMPT))
    for symbol in ("EUR_USD", "GBP_USD"):
        assert driver.feed_all(london_day(MON, symbol=symbol) + london_day(TUE, symbol=symbol)) == []
    eur = london_day(WED, [1.1026, 1.1016, 1.1027], hours=range(11))
    gbp = london_day(WED, [RANGE_MID, 1.1026, 1.1016], hours=range(11), symbol="GBP_USD")
    out: dict[tuple[str, int], list[TradeIntent]] = {}
    for eur_bar, gbp_bar in zip(eur, gbp, strict=True):
        out["EUR_USD", eur_bar.open_ts.hour] = driver.feed(eur_bar)
        out["GBP_USD", gbp_bar.open_ts.hour] = driver.feed(gbp_bar)
    entries = {key: kinds(intents) for key, intents in out.items() if intents}
    assert entries == {("EUR_USD", 8): [(ENTRY, Side.BUY)], ("GBP_USD", 9): [(ENTRY, Side.BUY)]}
    assert out["GBP_USD", 9][0].symbol == "GBP_USD"


def test_session_breakout_does_not_attempt_again_after_a_restart_with_the_first_trade_open() -> None:
    quiet_days = london_day(MON) + london_day(TUE)
    wednesday = london_day(WED, [1.1026, 1.1016, 1.1027], hours=range(11))
    by_hour = {b.open_ts.hour: b for b in wednesday}

    original = StrategyDriver(breakout_strategy(ONE_ATTEMPT))
    assert original.feed_all(quiet_days + wednesday[:8]) == []
    (first,) = original.feed(by_hour[8])
    held = opened_on(by_hour[8], Side.BUY, stop=first.stop_loss, target=first.take_profit)
    assert original.feed(by_hour[9], position=held) == []

    # The process restarts.  History is replayed in warm-up mode and, exactly as the engine does,
    # every replayed bar is shown the position that is open *now*.
    restarted = StrategyDriver(breakout_strategy(ONE_ATTEMPT))
    assert restarted.feed_all([*quiet_days, *wednesday[:10]], warmup=True, position=held) == []
    # The trade is stopped out, and the next bar closes above the range again.
    assert restarted.feed(by_hour[10]) == []


def test_session_breakout_keeps_the_days_attempt_across_a_parameter_change() -> None:
    """A hot reload rebuilds the indicator state from the bars, and the bars do not say that today's
    trade was already taken and stopped out.  The order records do: the engine passes the time of the
    strategy's last entry order for the symbol in the context."""
    quiet_days = london_day(MON) + london_day(TUE)
    wednesday = london_day(WED, [1.1026, 1.1016, 1.1027], hours=range(11))
    by_hour = {b.open_ts.hour: b for b in wednesday}
    entered = by_hour[8].close_ts + timedelta(seconds=1)
    retuned = ONE_ATTEMPT.model_copy(update={"target_range_mult": 2.0})

    def after_reload(last_entry_ts: datetime | None) -> list[TradeIntent]:
        driver = StrategyDriver(breakout_strategy(ONE_ATTEMPT))
        assert driver.feed_all(quiet_days + wednesday[:8]) == []
        (first,) = driver.feed(by_hour[8])
        held = opened_on(by_hour[8], Side.BUY, stop=first.stop_loss, target=first.take_profit)
        assert driver.feed(by_hour[9], position=held, last_entry_ts=entered) == []
        # The trade is stopped out, the operator reloads a parameter, the range breaks again.
        driver.strategy.update_params(retuned)
        return driver.feed(by_hour[10], last_entry_ts=last_entry_ts)

    assert after_reload(entered) == []
    # An entry on an earlier day does not use up today's attempt, and neither does no entry at all.
    assert kinds(after_reload(entered - timedelta(days=1))) == [(ENTRY, Side.BUY)]
    assert kinds(after_reload(None)) == [(ENTRY, Side.BUY)]


def test_session_breakout_time_exit() -> None:
    driver = StrategyDriver(breakout_strategy())
    assert driver.feed_all(london_day(MON) + london_day(TUE)) == []
    held: PositionView | None = None
    for b in london_day(WED, [1.1030]):
        hour = b.open_ts.hour
        out = driver.feed(b, position=held)
        if hour == 8:
            (entry,) = out
            held = opened_on(b, Side.BUY, stop=entry.stop_loss, target=entry.take_profit)
        elif hour < 19:
            assert out == []
        else:
            # Bars closing at 20:00 or later: "a hard time exit", repeated while the position lives.
            assert kinds(out) == [(EXIT, Side.SELL)]


def test_session_breakout_time_exit_closes_shorts_with_a_buy() -> None:
    driver = StrategyDriver(breakout_strategy())
    bars = london_day(MON) + london_day(TUE) + london_day(WED, [1.0990])
    held = opened_on(bars[56], Side.SELL, stop=RANGE_MID)
    assert bars[56].open_ts.hour == 8
    assert driver.feed_all(bars[:57]) != []
    assert all(driver.feed(b, position=held) == [] for b in bars[57:67])
    assert kinds(driver.feed(bars[67], position=held)) == [(EXIT, Side.BUY)]


def test_session_breakout_exits_a_position_that_is_still_open_in_the_next_days_range_window() -> None:
    """ "a hard time exit so nothing is carried into the next day's range" """
    driver = StrategyDriver(breakout_strategy())
    assert driver.feed_all(london_day(MON) + london_day(TUE)) == []
    wednesday = london_day(WED, [1.1030])
    assert driver.feed_all(wednesday[:8]) == []
    (entry,) = driver.feed(wednesday[8])
    held = opened_on(wednesday[8], Side.BUY, stop=entry.stop_loss, target=entry.take_profit)
    # The exits proposed from 20:00 on never completed (venue outage, rejected orders, ...).
    evening = [driver.feed(b, position=held) for b in wednesday[9:]]
    assert all(kinds(out) == [(EXIT, Side.SELL)] for out in evening[-5:])

    overnight = [driver.feed(b, position=held) for b in london_day(THU, [1.1030], hours=range(8))]
    assert all(kinds(out) == [(EXIT, Side.SELL)] for out in overnight)


def test_session_breakout_warm_up_covers_a_full_day_and_the_atr() -> None:
    for tf in (M5, M15, H1):
        strategy = SessionBreakoutStrategy("b", tf, ["EUR_USD"], SB_PARAMS)
        assert strategy.warmup_bars() >= max(86_400 // tf.seconds, SB_PARAMS.atr_period)


# --------------------------------------------------------------------------- hot reload of parameters

WIDE_CHANNEL = TrendFollowingParams(entry_channel=40, exit_channel=5, ema_fast=3, ema_slow=8, atr_period=5)
NARROW_CHANNEL = WIDE_CHANNEL.model_copy(update={"entry_channel": 10})


def shelf_then_pop() -> list[Bar]:
    """Ten bars around 1.1050, 36 bars around 1.1000, then a close at 1.1020.

    The last close is above everything in the previous 10 bars but below the
    highs of the first shelf, which is still inside a 40-bar channel.
    """
    closes = [1.1050 + 2 * PIP * (1 if i % 2 else -1) for i in range(10)]
    closes += [1.1000 + 2 * PIP * (1 if i % 2 else -1) for i in range(36)]
    return bars_from_closes([*closes, 1.1020], tf=M15)


def pop_after(params: TrendFollowingParams, reload_at: int | None = None) -> list[TradeIntent]:
    bars = shelf_then_pop()
    strategy = trend_strategy(params)
    driver = StrategyDriver(strategy)
    for i, b in enumerate(bars[:-1]):
        if i == reload_at:
            strategy.update_params(NARROW_CHANNEL)
        assert driver.feed(b, regime=Regime.CHOP_NO_TRADE) == []
    return driver.feed(bars[-1], regime=Regime.TREND_LOW_VOL, direction=1)


def test_entry_channel_length_decides_whether_the_pop_is_a_breakout() -> None:
    """Scenario check for the hot-reload test below."""
    assert pop_after(WIDE_CHANNEL) == []
    assert kinds(pop_after(NARROW_CHANNEL)) == [(ENTRY, Side.BUY)]


def test_a_hot_reloaded_channel_length_takes_effect() -> None:
    """``params`` is a hot-reloadable field, so a reload must make the strategy trade the new settings.

    The reload happens 34 bars before the signal, more than the 29 bars of
    warm-up the new parameters ask for, so even an implementation that rebuilds
    its indicators from scratch has had time to do so.
    """
    reload_at = 12
    assert len(shelf_then_pop()) - 1 - reload_at > trend_strategy(NARROW_CHANNEL).warmup_bars()
    assert kinds(pop_after(WIDE_CHANNEL, reload_at=reload_at)) == [(ENTRY, Side.BUY)]


def test_hot_reloaded_multipliers_take_effect_immediately() -> None:
    scn = BY_NAME["trend-long"]
    driver = scn.driver()
    scn.prime(driver)
    driver.strategy.update_params(TREND_PARAMS.model_copy(update={"stop_atr_mult": 4.0}))
    (intent,) = scn.fire(driver)
    atr = last_atr(scn.bars, TREND_PARAMS.atr_period)
    assert intent.stop_loss == pytest.approx(scn.signal.close - 4.0 * atr, abs=1e-12)


# --------------------------------------------------------------------------- long synthetic runs


def simulate(strategy: Strategy, bars: Sequence[Bar]) -> tuple[Counter[str], list[str]]:
    """Run ``strategy`` over synthetic bars with a toy fill model and check every proposal.

    Entries fill at their reference price one second after the signal; stops and
    targets are evaluated against each later bar's range before the strategy
    sees that bar.  The regime comes from a real classifier per symbol.  Returns
    counters and a list of rule violations (empty when all is well).
    """
    driver = StrategyDriver(strategy, history_bars=5_000)
    stats: Counter[str] = Counter()
    problems: list[str] = []
    classifiers: dict[str, RegimeClassifier] = {}
    held: dict[str, PositionView] = {}
    seen: Counter[str] = Counter()
    keys: set[str] = set()
    attempts: Counter[tuple[str, date]] = Counter()
    warmup = strategy.warmup_bars()

    for b in bars:
        symbol = b.symbol
        if symbol not in classifiers:
            classifiers[symbol] = RegimeClassifier(symbol, b.timeframe, RegimeConfig(), INSTRUMENTS[symbol])
        state = classifiers[symbol].update(b)
        seen[symbol] += 1

        pos = held.get(symbol)
        if pos is not None:
            long = pos.qty > 0
            stop, target = pos.stop_loss, pos.take_profit
            stopped = stop is not None and (b.low <= stop if long else b.high >= stop)
            reached = target is not None and (b.high >= target if long else b.low <= target)
            if stopped or reached:
                stats["stopped_out" if stopped else "target_hit"] += 1
                del held[symbol]
                pos = None

        warming = seen[symbol] <= warmup
        intents = driver.feed(b, state=state, position=pos, warmup=warming)
        where = f"{symbol} {b.close_ts:%Y-%m-%d %H:%M}"
        if warming and intents:
            problems.append(f"{where}: intent during warm-up")
        sessions = CALENDAR.active_sessions(b.close_ts + SECOND)
        for intent in intents:
            stats[intent.intent_type.value] += 1
            if intent.idempotency_key in keys:
                problems.append(f"{where}: idempotency key used twice")
            keys.add(intent.idempotency_key)
            expected_key = ids.idempotency_key(
                strategy.strategy_id, symbol, b.timeframe, b.close_ts, intent.side, intent.intent_type
            )
            if intent.idempotency_key != expected_key or intent.symbol != symbol:
                problems.append(f"{where}: key or symbol does not describe the bar")

            if intent.intent_type is ENTRY:
                reference = intent.entry_price if intent.entry_price is not None else b.close
                stop = intent.stop_loss
                if pos is not None:
                    problems.append(f"{where}: entry while in a position")
                if stop is None or not math.isfinite(stop) or stop <= 0:
                    problems.append(f"{where}: entry without a usable stop")
                    continue
                if (reference - stop) * intent.side.sign <= 0:
                    problems.append(f"{where}: stop {stop} on the wrong side of {reference}")
                target = intent.take_profit
                if target is not None and (target - reference) * intent.side.sign <= 0:
                    problems.append(f"{where}: target {target} on the wrong side of {reference}")
                if state.regime not in strategy.allowed_regimes:
                    problems.append(f"{where}: entry in {state.regime.value}")
                if strategy.allowed_sessions is not None and not strategy.allowed_sessions & sessions:
                    problems.append(f"{where}: entry outside the allowed sessions")
                attempts[symbol, b.open_ts.astimezone(LONDON).date()] += 1
                held[symbol] = position(
                    1_000.0 * intent.side.sign,
                    reference,
                    stop_loss=stop,
                    take_profit=target,
                    opened_ts=b.close_ts + SECOND,
                )
            elif pos is None:
                problems.append(f"{where}: {intent.intent_type.value} without a position")
            elif intent.side.sign != -pos.direction:
                problems.append(f"{where}: {intent.intent_type.value} on the wrong side")
            elif intent.intent_type is EXIT:
                held.pop(symbol, None)
            elif intent.intent_type is MODIFY:
                new_stop = intent.stop_loss
                if new_stop is None:
                    problems.append(f"{where}: protection change without a stop")
                    continue
                if pos.stop_loss is not None and (new_stop - pos.stop_loss) * pos.direction < 0:
                    problems.append(f"{where}: stop loosened from {pos.stop_loss} to {new_stop}")
                if (b.close - new_stop) * pos.direction <= 0:
                    problems.append(f"{where}: stop {new_stop} moved through the close {b.close}")
                held[symbol] = dataclasses.replace(pos, stop_loss=new_stop)
    stats["max_entries_per_symbol_day"] = max(attempts.values(), default=0)
    return stats, problems


@pytest.mark.parametrize("seed", [7, 11])
def test_trend_following_rules_hold_over_a_long_synthetic_run(seed: int) -> None:
    strategy = TrendFollowingStrategy("trend", M15, sorted(INSTRUMENTS), TrendFollowingParams())
    bars = synthetic_bars(M15, days=60, seed=seed)
    assert len(bars) > 10_000
    stats, problems = simulate(strategy, bars)
    assert problems == []
    assert stats["ENTRY"] >= 5 and stats["EXIT"] >= 1 and stats["MODIFY_PROTECTION"] >= 5


@pytest.mark.parametrize("seed", [7, 11])
@pytest.mark.parametrize("entry_order", ["market", "limit"])
def test_mean_reversion_rules_hold_over_a_long_synthetic_run(seed: int, entry_order: str) -> None:
    params = MeanReversionParams(entry_order=entry_order)
    strategy = MeanReversionStrategy("meanrev", M5, sorted(INSTRUMENTS), params)
    bars = synthetic_bars(M5, days=25, seed=seed)
    assert len(bars) > 10_000
    stats, problems = simulate(strategy, bars)
    assert problems == []
    assert stats["ENTRY"] >= 5 and stats["EXIT"] >= 1
    assert stats["MODIFY_PROTECTION"] == 0


@pytest.mark.parametrize("seed", [7, 11])
@pytest.mark.parametrize("stop_at", ["mid", "opposite"])
def test_session_breakout_rules_hold_over_a_long_synthetic_run(seed: int, stop_at: str) -> None:
    params = SessionBreakoutParams(stop_at=stop_at)
    strategy = SessionBreakoutStrategy("breakout", M15, sorted(INSTRUMENTS), params)
    bars = synthetic_bars(M15, days=80, seed=seed)
    assert len(bars) > 10_000
    stats, problems = simulate(strategy, bars)
    assert problems == []
    assert stats["ENTRY"] >= 5
    assert stats["max_entries_per_symbol_day"] == 1


def test_regime_state_helper_matches_the_strategy_inputs() -> None:
    (bar,) = bars_from_closes([1.1], tf=M15)
    state = regime_state(bar, Regime.TREND_LOW_VOL, -1)
    assert (state.symbol, state.timeframe, state.ts, state.regime, state.trend_direction) == (
        "EUR_USD",
        M15,
        bar.close_ts,
        Regime.TREND_LOW_VOL,
        -1,
    )
