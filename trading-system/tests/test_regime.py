"""Tests for the market regime classifier.

Expected behaviour is taken from the module docstring and from the comments on
``RegimeConfig`` and ``RegimeState``, not from the implementation:

* structure comes from ADX: at or above ``trend_adx_enter`` is a trend, at or
  below ``trend_adx_exit`` is a range, and the band in between keeps what was
  already established (hysteresis);
* a trend is labelled high or low volatility by where the current ATR% ranks
  inside its own history; without a trend the bottom and the top tail of that
  rank mean "do not trade";
* a new regime must persist for ``confirm_bars`` bars before it replaces the
  current one;
* a news blackout and an untradeable spread apply immediately and are never
  debounced;
* until there is enough history the regime is UNKNOWN.

Price paths are built on an exact binary tick grid.  The ADX / ATR / rank values
a scenario relies on are recomputed with the stand-alone indicator classes
(which have their own tests) and asserted as preconditions, so a scenario that
does not say what it claims fails loudly instead of passing by accident.
"""

from __future__ import annotations

import math
import statistics
from collections import defaultdict
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from itertools import pairwise

import pytest

from tests.helpers import T0
from tests.strategy_factories import INSTRUMENTS, TRENDS, ohlc, synthetic_bars
from tradesys.config.schema import RegimeConfig
from tradesys.core.types import Bar, Quote, Regime, RegimeState, Timeframe
from tradesys.indicators.core import ADX, ATR, RollingPercentRank
from tradesys.regime.classifier import RegimeClassifier

SYMBOL = "EUR_USD"
TF = Timeframe.M15
DEFAULT = RegimeConfig()
#: Every price is a whole number of ticks, i.e. an exact binary fraction.
TICK = 2.0**-16
#: 1.25 in ticks.
BASE = 81_920
HIGH, LOW = Regime.TREND_HIGH_VOL, Regime.TREND_LOW_VOL


# --------------------------------------------------------------------------- builders


class Tape:
    """Consecutive M15 bars on the tick grid; each bar opens at the previous close."""

    def __init__(self, level: int = BASE) -> None:
        self.bars: list[Bar] = []
        self._px = level
        self._high = level
        self._low = level

    def _add(self, o: int, h: int, low: int, c: int) -> Tape:
        open_ts = T0 + timedelta(seconds=TF.seconds * len(self.bars))
        self.bars.append(ohlc(SYMBOL, TF, open_ts, o * TICK, h * TICK, low * TICK, c * TICK))
        self._px, self._high, self._low = c, h, low
        return self

    def move(self, delta: int, wick: int) -> Tape:
        """One bar that closes ``delta`` ticks away, with ``wick`` ticks beyond the body on both sides."""
        o, c = self._px, self._px + delta
        return self._add(o, max(o, c) + wick, min(o, c) - wick, c)

    def path(self, deltas: Iterable[int], wick: int) -> Tape:
        for delta in deltas:
            self.move(delta, wick)
        return self

    def trend(self, n: int, step: int, wick: int) -> Tape:
        return self.path([step] * n, wick)

    def zigzag(self, n: int, step: int, wick: int, half: int = 3) -> Tape:
        """Sideways triangle wave: ``half`` bars up, ``half`` bars down, ..."""
        return self.path([step if (i // half) % 2 == 0 else -step for i in range(n)], wick)

    def doji(self, reach: int) -> Tape:
        """A wide bar that closes where it opened and overshoots the previous bar equally on both sides.

        It adds true range (volatility) but no net directional movement.
        """
        return self._add(self._px, self._high + reach, self._low - reach, self._px)


def calm() -> Tape:
    """Three sideways stretches with different bar sizes, the last one mid-sized.

    The ATR% of the final stretch therefore ranks in the middle of its own
    history: neither dead nor extreme.
    """
    return Tape().zigzag(150, 3, 1).zigzag(150, 7, 2).zigzag(150, 5, 2)


def range_trend_range() -> tuple[list[Bar], int, int]:
    """A calm range, a 40-bar rally, then a range again.  Returns bars and the rally's [start, end)."""
    tape = calm()
    start = len(tape.bars)
    tape.trend(40, 12, 3)
    end = len(tape.bars)
    tape.zigzag(120, 5, 2)
    return tape.bars, start, end


def new_classifier(cfg: RegimeConfig = DEFAULT, symbol: str = SYMBOL) -> RegimeClassifier:
    return RegimeClassifier(symbol, TF, cfg, INSTRUMENTS[symbol])


def classify(
    bars: Sequence[Bar],
    cfg: RegimeConfig = DEFAULT,
    *,
    news: Collection[int] = (),
    quotes: Mapping[int, Quote] | None = None,
) -> list[RegimeState]:
    """Run a fresh classifier over ``bars``; ``news`` / ``quotes`` are keyed by bar index."""
    clf = new_classifier(cfg, bars[0].symbol)
    quotes = quotes or {}
    return [clf.update(b, quote=quotes.get(i), news_blackout=i in news) for i, b in enumerate(bars)]


@dataclass(frozen=True)
class Reference:
    """ADX, ATR and ATR% rank of every bar, from the stand-alone indicators."""

    adx: list[float | None]
    atr: list[float | None]
    rank: list[float | None]


def reference(bars: Sequence[Bar], cfg: RegimeConfig = DEFAULT) -> Reference:
    adx_ind, atr_ind = ADX(cfg.adx_period), ATR(cfg.atr_period)
    rank_ind = RollingPercentRank(cfg.percentile_lookback, cfg.percentile_min_obs)
    out = Reference([], [], [])
    for b in bars:
        out.adx.append(adx_ind.update(b))
        atr = atr_ind.update(b)
        out.atr.append(atr)
        out.rank.append(rank_ind.update(atr / b.close) if atr is not None else None)
    return out


def quote_at(bar: Bar, spread: float) -> Quote:
    return Quote(bar.symbol, bar.close_ts, bar.close - spread / 2, bar.close + spread / 2)


def first_index(values: Sequence[float | None], start: int, predicate: Callable[[float], bool]) -> int:
    return next(i for i in range(start, len(values)) if predicate(values[i]))


# --------------------------------------------------------------------------- warm-up

SHORT = {"atr_period": 5, "percentile_lookback": 20, "percentile_min_obs": 10, "realized_vol_period": 5}


@pytest.mark.parametrize(
    "cfg",
    [
        pytest.param(DEFAULT, id="defaults"),
        pytest.param(RegimeConfig(adx_period=5, **SHORT), id="short-windows"),
        pytest.param(RegimeConfig(adx_period=30, **SHORT), id="adx-is-the-slowest-input"),
        pytest.param(
            RegimeConfig(adx_period=5, **{**SHORT, "realized_vol_period": 60}), id="long-realized-vol"
        ),
    ],
)
def test_regime_is_unknown_until_there_is_enough_history(cfg: RegimeConfig) -> None:
    # Wilder's ADX needs 2 * period bars; ranking ATR% needs ``percentile_min_obs`` ATR values and
    # the first ATR exists after ``atr_period`` bars.
    needed = max(2 * cfg.adx_period, cfg.atr_period + cfg.percentile_min_obs - 1)
    bars = Tape().zigzag(300, 5, 2).bars
    clf = new_classifier(cfg)
    assert clf.state is None
    states = [clf.update(b) for b in bars]

    for state in states[: needed - 1]:
        assert state.regime is Regime.UNKNOWN
        assert not state.tradeable
    # ``warmup_bars``: "Closed bars needed before the classifier can leave UNKNOWN."
    assert clf.warmup_bars >= needed
    assert all(state.regime is not Regime.UNKNOWN for state in states[clf.warmup_bars - 1 :])


@pytest.mark.parametrize("news", [False, True], ids=["no-news", "news"])
@pytest.mark.parametrize("spread_pips", [None, 0.1, 50.0], ids=["no-quote", "tight", "wide"])
def test_nothing_is_tradeable_during_warm_up_whatever_the_overlays_say(
    news: bool, spread_pips: float | None
) -> None:
    bars = Tape().zigzag(100, 5, 2).bars
    quotes = {} if spread_pips is None else {i: quote_at(b, spread_pips * 1e-4) for i, b in enumerate(bars)}
    states = classify(bars, news=range(len(bars)) if news else (), quotes=quotes)
    assert all(not state.tradeable for state in states)


def test_a_classifier_that_has_an_opinion_never_returns_to_unknown() -> None:
    bars, _, _ = range_trend_range()
    states = classify(bars)
    first = next(i for i, state in enumerate(states) if state.regime is not Regime.UNKNOWN)
    assert all(state.regime is not Regime.UNKNOWN for state in states[first:])


# --------------------------------------------------------------------------- trends


def _expanding(sign: int) -> list[int]:
    return [sign * (4 + i // 10) for i in range(400)]


def _contracting(sign: int) -> list[int]:
    return [sign * (44 - i // 10) for i in range(400)]


@pytest.mark.parametrize(
    ("deltas", "direction", "label"),
    [
        # Constant bar size: ATR is flat, so ATR% keeps falling while price rises ...
        pytest.param([12] * 400, 1, LOW, id="steady-rally"),
        # ... and keeps making new highs while price falls.
        pytest.param([-12] * 400, -1, HIGH, id="steady-decline"),
        pytest.param(_expanding(1), 1, HIGH, id="accelerating-rally"),
        pytest.param(_expanding(-1), -1, HIGH, id="accelerating-decline"),
        pytest.param(_contracting(1), 1, LOW, id="fading-rally"),
        pytest.param(_contracting(-1), -1, LOW, id="fading-decline"),
    ],
)
def test_a_persistent_trend_is_a_trend_with_the_right_direction_and_volatility_label(
    deltas: list[int], direction: int, label: Regime
) -> None:
    bars = Tape().path(deltas, wick=1).bars
    ref = reference(bars)
    states = classify(bars)
    known = [i for i, state in enumerate(states) if state.regime is not Regime.UNKNOWN]
    assert len(known) > 250

    # What the documented inputs say about this path, independently of the classifier.
    assert all(ref.adx[i] >= DEFAULT.trend_adx_enter for i in known)
    assert all((ref.rank[i] >= DEFAULT.high_vol_percentile) == (label is HIGH) for i in known)

    for i in known:
        assert states[i].regime is label
        assert states[i].trend_direction == direction
        assert states[i].tradeable
    assert states[-1].bars_in_regime == len(known)


# --------------------------------------------------------------------------- no trend


def test_a_sideways_market_with_ordinary_volatility_is_range_bound() -> None:
    bars = calm().bars
    ref = reference(bars)
    tail = range(len(bars) - 100, len(bars))
    assert all(ref.adx[i] <= DEFAULT.trend_adx_exit for i in tail)
    assert all(DEFAULT.dead_vol_percentile < ref.rank[i] < DEFAULT.extreme_vol_percentile for i in tail)

    states = classify(bars)
    for i in tail[DEFAULT.confirm_bars :]:
        assert states[i].regime is Regime.RANGE_BOUND
        assert states[i].tradeable
    assert states[-1].bars_in_regime >= len(tail) - DEFAULT.confirm_bars


def test_a_sideways_market_whose_volatility_has_died_is_no_trade() -> None:
    bars = calm().zigzag(40, 1, 0).bars
    ref = reference(bars)
    tail = range(len(bars) - 25, len(bars))
    assert all(ref.adx[i] <= DEFAULT.trend_adx_exit for i in tail)
    assert all(ref.rank[i] <= DEFAULT.dead_vol_percentile for i in tail)

    states = classify(bars)
    for i in tail[DEFAULT.confirm_bars :]:
        assert states[i].regime is Regime.CHOP_NO_TRADE
        assert not states[i].tradeable


def test_a_whipsaw_without_a_trend_is_no_trade() -> None:
    bars = calm().zigzag(40, 20, 6).bars
    ref = reference(bars)
    tail = range(len(bars) - 30, len(bars))
    assert all(ref.adx[i] <= DEFAULT.trend_adx_exit for i in tail)
    assert all(ref.rank[i] >= DEFAULT.extreme_vol_percentile for i in tail)

    states = classify(bars)
    for i in tail[DEFAULT.confirm_bars :]:
        assert states[i].regime is Regime.CHOP_NO_TRADE
        assert not states[i].tradeable


# --------------------------------------------------------------------------- hysteresis and confirmation


@pytest.mark.parametrize("confirm", [1, 2, 3, 5])
def test_a_trend_needs_adx_to_hold_the_entry_threshold_and_ends_only_below_the_exit_threshold(
    confirm: int,
) -> None:
    cfg = RegimeConfig(confirm_bars=confirm)
    bars, start, end = range_trend_range()
    ref = reference(bars, cfg)
    enter = first_index(ref.adx, start, lambda adx: adx >= cfg.trend_adx_enter)
    leave = first_index(ref.adx, end, lambda adx: adx <= cfg.trend_adx_exit)
    # The scenario: ADX crosses the entry threshold during the rally and stays above it, decays
    # through the band after the rally, then stays at or below the exit threshold.
    assert start < enter < end < leave
    assert all(ref.adx[i] >= cfg.trend_adx_enter for i in range(enter, end))
    assert all(ref.adx[i] > cfg.trend_adx_exit for i in range(end, leave))
    band = [i for i in range(end, leave) if ref.adx[i] < cfg.trend_adx_enter]
    assert len(band) >= 3
    assert all(ref.adx[i] <= cfg.trend_adx_exit for i in range(leave, len(bars)))

    states = classify(bars, cfg)
    # "Bars a new regime must persist before it replaces the current one."
    first_trend = enter + confirm - 1
    first_range = leave + confirm - 1
    assert [i for i, state in enumerate(states) if state.regime in TRENDS] == list(
        range(first_trend, first_range)
    )
    assert all(states[i].trend_direction == 1 for i in range(first_trend, end))
    # Inside the band the established trend was retained rather than dropped.
    assert all(states[i].regime in TRENDS for i in band)
    assert all(state.regime is Regime.RANGE_BOUND for state in states[first_range:])


def test_a_single_contrary_bar_does_not_flip_a_confirmed_regime() -> None:
    # With the extreme tail at 1.0 only a record ATR% reads as a whipsaw, so one wide bar is
    # contrary on its own: the next bar's ATR is already lower again.
    cfg = RegimeConfig(extreme_vol_percentile=1.0, confirm_bars=2)
    tape = calm()
    spike = len(tape.bars)
    bars = tape.doji(40).zigzag(12, 5, 2).bars
    ref = reference(bars, cfg)
    window = range(spike - 50, len(bars))
    assert [i for i in window if ref.rank[i] >= cfg.extreme_vol_percentile] == [spike]
    assert all(ref.adx[i] <= cfg.trend_adx_exit and ref.rank[i] > cfg.dead_vol_percentile for i in window)

    states = classify(bars, cfg)
    assert all(states[i].regime is Regime.RANGE_BOUND for i in window)
    assert states[spike].bars_in_regime == states[spike - 1].bars_in_regime + 1

    # Control: the bar really is contrary.  Without a confirmation delay it flips the regime.
    eager = classify(bars, RegimeConfig(extreme_vol_percentile=1.0, confirm_bars=1))
    assert [state.regime for state in eager[spike - 1 : spike + 2]] == [
        Regime.RANGE_BOUND,
        Regime.CHOP_NO_TRADE,
        Regime.RANGE_BOUND,
    ]


def test_a_contrary_reading_that_persists_for_confirm_bars_does_flip_it() -> None:
    cfg = RegimeConfig(extreme_vol_percentile=1.0, confirm_bars=2)
    tape = calm()
    spike = len(tape.bars)
    bars = tape.doji(40).doji(60).zigzag(12, 5, 2).bars
    ref = reference(bars, cfg)
    assert [i for i in range(spike - 50, len(bars)) if ref.rank[i] >= 1.0] == [spike, spike + 1]

    states = classify(bars, cfg)
    assert [state.regime for state in states[spike - 1 : spike + 5]] == [
        Regime.RANGE_BOUND,
        Regime.RANGE_BOUND,  # first contrary bar: not yet
        Regime.CHOP_NO_TRADE,  # second one: confirmed
        Regime.CHOP_NO_TRADE,  # first ordinary bar again: not yet
        Regime.RANGE_BOUND,
        Regime.RANGE_BOUND,
    ]


def two_speed_decline() -> tuple[list[Bar], int]:
    """A sideways market, then a relentless decline, both made of alternating large and small bars.

    The bar sizes never change, so ATR hops between two levels: higher after a
    large bar, lower after a small one.  While price falls, the ATR% of each
    level keeps making new highs for that level, so it ranks at the very top of
    its history after a large bar and in the middle after a small one.
    """
    tape = Tape()
    for _ in range(100):
        tape.move(16, 4).move(2, 1).move(-16, 4).move(-2, 1)
    start = len(tape.bars)
    for _ in range(120):
        tape.move(-16, 4).move(-2, 1)
    return tape.bars, start


def test_two_speed_decline_is_a_strong_trend_on_every_documented_input() -> None:
    """Scenario check and control for the test below."""
    bars, start = two_speed_decline()
    ref = reference(bars)
    assert all(adx <= DEFAULT.trend_adx_exit for adx in ref.adx[150:start])
    settled = range(start + 50, len(bars))
    assert len(settled) == 190
    assert all(ref.adx[i] >= 3 * DEFAULT.trend_adx_enter for i in settled)
    # The volatility refinement alternates from bar to bar ...
    high_vol = [ref.rank[i] >= DEFAULT.high_vol_percentile for i in settled]
    assert all(a != b for a, b in pairwise(high_vol))
    # ... and without a confirmation delay every one of those bars is reported as a downtrend.
    eager = classify(bars, RegimeConfig(confirm_bars=1))
    assert all(eager[i].regime in TRENDS and eager[i].trend_direction == -1 for i in settled)


def test_a_trend_is_confirmed_even_while_its_volatility_label_keeps_changing() -> None:
    """ADX has been above three times the entry threshold for 190 bars: that is a trend.

    "ADX at or above this is a trend", and a new regime has to persist for
    ``confirm_bars`` (2) bars.  "Trend" has persisted for hundreds of bars here;
    only the high/low volatility refinement differs from one bar to the next.
    Instead the classifier keeps reporting the range that preceded the decline,
    which is the regime mean reversion is allowed to trade.
    """
    bars, start = two_speed_decline()
    states = classify(bars)
    assert states[-1].regime in TRENDS
    assert all(states[i].regime in TRENDS for i in range(start + 50, len(bars)))


def lopsided_swings(growth: float) -> tuple[list[Bar], int]:
    """A sideways history, 100 bars of lopsided swings, then 60 more whose size changes by ``growth`` per bar.

    The swings (two bars up 400 ticks, two bars down 310) drift just enough to
    hold ADX between the two thresholds without ever making a trend.  Growing or
    shrinking them leaves that balance alone and only moves volatility: towards
    the top of its own history when they grow, towards the bottom when they
    shrink.  Returns the bars and the index at which the size starts to change.
    """
    tape = Tape().zigzag(150, 120, 40).zigzag(150, 280, 80).zigzag(150, 200, 80)
    steady, changing = 100, 60
    for i in range(steady + changing):
        scale = growth ** max(0, i - steady + 1)
        tape.move(round((400 if (i // 2) % 2 == 0 else -310) * scale), round(20 * scale))
    return tape.bars, len(tape.bars) - changing


def in_the_tail(growth: float) -> Callable[[float], bool]:
    if growth > 1:
        return lambda rank: rank >= DEFAULT.extreme_vol_percentile
    return lambda rank: rank <= DEFAULT.dead_vol_percentile


VOLATILITY_TAILS = [pytest.param(1.03, id="volatility-explodes"), pytest.param(0.96, id="volatility-dies")]


@pytest.mark.parametrize("growth", VOLATILITY_TAILS)
def test_lopsided_swings_are_a_range_whose_volatility_reaches_a_tail_inside_the_adx_band(
    growth: float,
) -> None:
    """Scenario check and control for the test below."""
    bars, change = lopsided_swings(growth)
    ref = reference(bars)
    swings = range(change - 100, len(bars))
    # Never a trend on the documented input, and while the swings keep their size volatility is ordinary.
    assert all(ref.adx[i] < DEFAULT.trend_adx_enter for i in swings)
    assert all(
        DEFAULT.dead_vol_percentile < ref.rank[i] < DEFAULT.extreme_vol_percentile
        for i in range(change - 100, change)
    )
    # ADX is strictly inside the band well before the size changes and for all of what follows ...
    assert all(
        DEFAULT.trend_adx_exit < ref.adx[i] < DEFAULT.trend_adx_enter for i in range(change - 25, len(bars))
    )
    # ... during which volatility moves into the tail and stays there for at least 30 bars.
    first = first_index(ref.rank, change, in_the_tail(growth))
    assert len(bars) - first >= 30
    assert all(in_the_tail(growth)(ref.rank[i]) for i in range(first, len(bars)))

    states = classify(bars)
    assert all(states[i].regime is Regime.RANGE_BOUND for i in range(change - 100, first))
    # Control: with no band (exit == enter) the very same bars are "no trend" by the ADX rule, and the
    # classifier does stand aside once the tail reading has persisted for ``confirm_bars``.
    no_band = classify(bars, RegimeConfig(trend_adx_exit=DEFAULT.trend_adx_enter))
    confirmed = first + DEFAULT.confirm_bars - 1
    assert all(no_band[i].regime is Regime.RANGE_BOUND for i in range(change - 100, confirmed))
    assert all(no_band[i].regime is Regime.CHOP_NO_TRADE for i in range(confirmed, len(bars)))


@pytest.mark.parametrize("growth", VOLATILITY_TAILS)
def test_a_range_is_not_tradeable_once_its_volatility_is_in_a_tail(growth: float) -> None:
    """ "Volatility in the top tail without a trend: whipsaw, do not trade." (bottom tail: "a dead market")

    There is no trend here at any point: ADX never reaches ``trend_adx_enter``.
    """
    bars, change = lopsided_swings(growth)
    first = first_index(reference(bars).rank, change, in_the_tail(growth))
    states = classify(bars)
    assert all(not state.tradeable for state in states[first + DEFAULT.confirm_bars - 1 :])


# --------------------------------------------------------------------------- safety overlays


def test_a_news_blackout_applies_on_the_same_bar_and_lifts_on_the_next() -> None:
    bars, start, _ = range_trend_range()
    plain = classify(bars)
    # One bar inside the range, a stretch across the bars on which the rally is confirmed, and
    # one bar in the middle of the trend.
    news = {400, start + 6, start + 7, start + 8, start + 9, start + 25}
    assert plain[400].regime is Regime.RANGE_BOUND and plain[start + 25].regime in TRENDS
    assert plain[start + 6].regime not in TRENDS and plain[start + 9].regime in TRENDS

    states = classify(bars, news=news)
    for i, (state, control) in enumerate(zip(states, plain, strict=True)):
        if i in news:
            assert state.regime is Regime.NEWS_BLACKOUT
            assert not state.tradeable
        else:
            # Not debounced in either direction, and the structural regime kept evolving underneath.
            assert state.regime is control.regime
        assert (state.adx, state.atr, state.atr_percentile) == (
            control.adx,
            control.atr,
            control.atr_percentile,
        )
        assert state.trend_direction == control.trend_direction


@pytest.mark.parametrize(
    ("factor", "untradeable"),
    [(0.5, False), (0.9, False), (1.1, True), (10.0, True)],
    ids=["half-the-limit", "just-inside", "just-outside", "far-above"],
)
def test_a_spread_above_the_limit_is_untradeable_at_once_and_only_while_it_lasts(
    factor: float, untradeable: bool
) -> None:
    bars, start, _ = range_trend_range()
    ref = reference(bars)
    plain = classify(bars)
    probes = (400, start + 25, start + 26)
    assert plain[400].regime is Regime.RANGE_BOUND and plain[start + 25].regime in TRENDS

    def spread(i: int) -> float:
        # "Spread larger than this fraction of ATR marks the symbol untradeable."
        limit = DEFAULT.max_spread_atr_ratio * ref.atr[i]
        return limit * (factor if i in probes else 0.25)

    quoted = range(350, len(bars))
    states = classify(bars, quotes={i: quote_at(bars[i], spread(i)) for i in quoted})
    for i, (state, control) in enumerate(zip(states, plain, strict=True)):
        if i in probes and untradeable:
            assert state.regime is Regime.CHOP_NO_TRADE
            assert not state.spread_ok
            assert not state.tradeable
        else:
            assert state.regime is control.regime
            assert state.spread_ok
        if i in quoted:
            assert state.spread_pips == pytest.approx(spread(i) / 1e-4)
        else:
            assert state.spread_pips is None


def test_news_and_a_wide_spread_together_are_still_untradeable() -> None:
    bars, _, _ = range_trend_range()
    ref = reference(bars)
    wide = quote_at(bars[400], 10 * DEFAULT.max_spread_atr_ratio * ref.atr[400])
    state = classify(bars[:401], news={400}, quotes={400: wide})[-1]
    assert state.regime in (Regime.NEWS_BLACKOUT, Regime.CHOP_NO_TRADE)
    assert not state.tradeable
    assert not state.spread_ok


# --------------------------------------------------------------------------- bookkeeping


def test_state_reports_the_measurements_it_was_derived_from() -> None:
    bars, _, _ = range_trend_range()
    ref = reference(bars)
    clf = new_classifier()
    for i, b in enumerate(bars):
        state = clf.update(b)
        assert clf.state is state
        assert (state.symbol, state.timeframe, state.ts) == (SYMBOL, TF, b.close_ts)
        assert state.adx == ref.adx[i]
        assert state.atr == ref.atr[i] == clf.atr
        assert state.atr_percentile == ref.rank[i]
        if state.atr is None:
            assert state.atr_pct is None
        else:
            assert state.atr_pct == pytest.approx(state.atr / b.close)
        if state.atr_percentile is not None:
            assert 0.0 < state.atr_percentile <= 1.0
        assert state.spread_pips is None and state.spread_ok
        assert state.reason


def test_realized_vol_is_the_annualised_deviation_of_recent_log_returns() -> None:
    bars, _, _ = range_trend_range()
    states = classify(bars)
    period = DEFAULT.realized_vol_period
    # ``period`` returns need ``period + 1`` closes.
    assert all(state.realized_vol is None for state in states[:period])
    assert all(state.realized_vol is not None for state in states[period:])
    closes = [b.close for b in bars[-(period + 1) :]]
    returns = [math.log(b / a) for a, b in pairwise(closes)]
    # "FX trades roughly 24 hours a day, 260 days a year."
    bars_per_year = 260 * 24 * 3600 / TF.seconds
    assert states[-1].realized_vol == pytest.approx(
        statistics.pstdev(returns) * math.sqrt(bars_per_year), rel=1e-6
    )


def test_bars_in_regime_counts_consecutive_bars_of_the_reported_regime() -> None:
    bars, start, _ = range_trend_range()
    ref = reference(bars)
    wide = {i: quote_at(bars[i], 10 * ref.atr[i]) for i in (430, 431, start + 30)}
    states = classify(bars, news={420, 421, 422, start + 20}, quotes=wide)
    assert len({state.regime for state in states}) >= 5

    run, previous = 0, None
    for state in states:
        run = run + 1 if state.regime is previous else 1
        previous = state.regime
        assert state.bars_in_regime == run


def test_a_forming_bar_is_refused_and_leaves_the_classifier_untouched() -> None:
    bars, _, _ = range_trend_range()
    plain = classify(bars)
    clf = new_classifier()
    for i, b in enumerate(bars):
        if i % 5 == 0:
            # A still-forming version of the bar with a wildly different range.
            forming = ohlc(SYMBOL, TF, b.open_ts, b.open, b.high + 0.01, b.low - 0.01, b.open, closed=False)
            before = clf.state
            with pytest.raises(ValueError, match="closed"):
                clf.update(forming)
            assert clf.state is before
        assert clf.update(b) == plain[i]


@pytest.mark.parametrize("regime", list(Regime))
def test_only_trend_and_range_regimes_are_tradeable(regime: Regime) -> None:
    state = RegimeState(SYMBOL, TF, T0, regime)
    assert state.tradeable == (regime in (HIGH, LOW, Regime.RANGE_BOUND))


# --------------------------------------------------------------------------- synthetic market invariants


@pytest.mark.parametrize("seed", [3, 11, 29])
def test_on_a_synthetic_market_every_transition_is_backed_by_the_thresholds(seed: int) -> None:
    cfg = DEFAULT
    by_symbol: dict[str, list[Bar]] = defaultdict(list)
    for b in synthetic_bars(TF, days=45, seed=seed):
        by_symbol[b.symbol].append(b)
    assert set(by_symbol) == set(INSTRUMENTS)

    seen: set[Regime] = set()
    for bars in by_symbol.values():
        ref = reference(bars, cfg)
        states = classify(bars, cfg)
        first = next(i for i, state in enumerate(states) if state.regime is not Regime.UNKNOWN)
        assert first < new_classifier(cfg).warmup_bars
        for i in range(first + 1, len(states)):
            previous, state = states[i - 1], states[i]
            seen.add(state.regime)
            assert state.regime not in (Regime.UNKNOWN, Regime.NEWS_BLACKOUT)
            assert state.spread_ok
            last_two = (ref.adx[i - 1], ref.adx[i])
            ranks = (ref.rank[i - 1], ref.rank[i])
            was_trend, is_trend = previous.regime in TRENDS, state.regime in TRENDS
            if is_trend and not was_trend:
                assert all(adx >= cfg.trend_adx_enter for adx in last_two)
            if was_trend and not is_trend:
                assert all(adx <= cfg.trend_adx_exit for adx in last_two)
            if (previous.regime, state.regime) == (LOW, HIGH):
                assert all(rank >= cfg.high_vol_percentile for rank in ranks)
            if (previous.regime, state.regime) == (HIGH, LOW):
                assert all(rank < cfg.high_vol_percentile for rank in ranks)
    # The generator produced every structural regime, so the checks above were exercised.
    assert {HIGH, LOW, Regime.RANGE_BOUND, Regime.CHOP_NO_TRADE} <= seen
