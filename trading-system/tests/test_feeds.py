"""Paced, synthetic and replay feeds; bar files; the in-memory bar history.

Time is virtual throughout: a feed runs on a :class:`SimClock` and the ``sleep``
injected into it moves that clock (``speed`` market seconds per slept second), so
a weekend of market time costs milliseconds and nothing depends on the machine.

``tests/test_data.py`` already covers the integrity guard, the aggregator, the
calendar, basic determinism of the synthetic market and the CSV round trip; this
file does not repeat those.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest

from tests.helpers import T0, bar, make_config
from tests.ops_helpers import VirtualSleep
from tradesys.config.schema import PACED_QUOTES_PER_REAL_SECOND, AppConfig
from tradesys.core.clock import SimClock
from tradesys.core.errors import ConfigError, DataIntegrityError
from tradesys.core.types import Bar, Quote, Timeframe
from tradesys.data.feed import FeedItem, FeedStatus
from tradesys.data.history import BarSeries
from tradesys.data.paced import PacedBarFeed, intrabar_path, replay_feed, replay_start, synthetic_feed
from tradesys.data.replay import bar_file, load_bars_csv, load_directory, merge_bars, write_bars_csv
from tradesys.data.sessions import NewsCalendar, TradingCalendar
from tradesys.data.synthetic import SymbolModel, SyntheticMarket, quote_from_mid

CFG = make_config()
INSTRUMENTS = CFG.instrument_map()
M5 = timedelta(minutes=5)


def calendar_of(config: AppConfig = CFG) -> TradingCalendar:
    return TradingCalendar(config.sessions, config.system.rollover, NewsCalendar.empty())


def m5(symbol: str, open_ts: datetime, o: float, h: float, low: float, c: float) -> Bar:
    """A closed M5 bar given by its *open* time."""
    return bar(symbol, open_ts + M5, o, h, low, c)


def rising(symbol: str, n: int, base: float = 1.1000) -> Bar:
    """The n-th M5 bar after T0, rising by 10 pips with a 5 pip wick on either side."""
    o = round(base + 0.0010 * n, 5)
    return m5(symbol, T0 + n * M5, o, round(o + 0.0015, 5), round(o - 0.0005, 5), round(o + 0.0010, 5))


def intervals_of(*groups: list[Bar]) -> list[tuple[datetime, datetime, list[Bar]]]:
    return [(group[0].open_ts, group[0].close_ts, group) for group in groups]


class Played:
    """What a feed delivered, each item with the clock reading at the moment of delivery."""

    def __init__(self) -> None:
        self.items: list[tuple[datetime, FeedItem]] = []
        self.ended = False

    def of(self, kind: type, symbol: str | None = None) -> list[Any]:
        return [
            item
            for _at, item in self.items
            if isinstance(item, kind) and (symbol is None or getattr(item, "symbol", None) == symbol)
        ]

    def quotes(self, symbol: str | None = None) -> list[Quote]:
        return self.of(Quote, symbol)

    def bars(self, symbol: str | None = None) -> list[Bar]:
        return self.of(Bar, symbol)

    def delivered_at(self, wanted: FeedItem) -> datetime:
        return next(at for at, item in self.items if item is wanted)


async def play(
    feed: PacedBarFeed,
    clock: SimClock,
    *,
    until: datetime | None = None,
    max_items: int = 200_000,
) -> Played:
    """Consume the stream until it ends, or up to and including what is delivered at ``until``."""
    played = Played()
    stream = feed.stream()
    try:
        async for item in stream:
            if until is not None and clock.now() > until:
                break
            played.items.append((clock.now(), item))
            assert len(played.items) < max_items, "the feed delivers without end"
        else:
            played.ended = True
    finally:
        await stream.aclose()
    return played


def paced(
    clock: SimClock,
    intervals: Iterable[tuple[datetime, datetime, list[Bar]]],
    *,
    history: dict[str, list[Bar]] | None = None,
    speed: float = 1.0,
    spacing_s: float = 60.0,
    spread: float = 0.0002,
    finite: bool = True,
) -> tuple[PacedBarFeed, VirtualSleep]:
    sleep = VirtualSleep(clock, speed)
    feed = PacedBarFeed(
        "paced-test",
        iter(intervals),
        history or {},
        timeframe=Timeframe.M5,
        clock=clock,
        speed=speed,
        quote_spacing_s=spacing_s,
        spread=lambda _symbol, _ts: spread,
        precision={"EUR_USD": 5, "GBP_USD": 5, "USD_JPY": 3},
        finite=finite,
        sleep=sleep,
    )
    return feed, sleep


# ===========================================================================
# the price path inside a bar
# ===========================================================================

UP = m5("EUR_USD", T0, 1.1000, 1.1030, 1.0990, 1.1020)
DOWN = m5("EUR_USD", T0, 1.1020, 1.1030, 1.0990, 1.1000)
FLAT = m5("EUR_USD", T0, 1.1000, 1.1000, 1.1000, 1.1000)


@pytest.mark.parametrize("steps", [1, 2, 3, 4, 7, 30, 250, 300])
@pytest.mark.parametrize("shape", [UP, DOWN, FLAT], ids=["rising", "falling", "flat"])
def test_the_path_has_one_price_per_step_starts_at_the_open_and_stays_inside_the_bar(shape, steps):
    path = intrabar_path(shape, steps)
    assert len(path) == steps
    assert path[0] == shape.open
    assert all(shape.low - 1e-12 <= price <= shape.high + 1e-12 for price in path)


@pytest.mark.parametrize("steps", [3, 6, 30, 300])
def test_a_rising_bar_visits_its_low_before_its_high_and_a_falling_bar_the_reverse(steps):
    up, down = intrabar_path(UP, steps), intrabar_path(DOWN, steps)
    assert up.index(min(up)) < up.index(max(up))
    assert down.index(max(down)) < down.index(min(down))


@pytest.mark.parametrize(
    "steps",
    [3, 4, 5, 6, 25, 30, 43, 300],  # not only multiples of three: the extremes sit on sampling instants
)
@pytest.mark.parametrize("shape", [UP, DOWN], ids=["rising", "falling"])
def test_every_price_the_bar_says_was_traded_is_actually_quoted(shape, steps):
    """With at least three steps the path reaches both extremes, so a stop at the low is seen to trade."""
    path = intrabar_path(shape, steps)
    assert min(path) == pytest.approx(shape.low, abs=1e-9)
    assert max(path) == pytest.approx(shape.high, abs=1e-9)


# ===========================================================================
# the pacing engine
# ===========================================================================


async def test_the_stream_opens_by_reporting_the_feed_as_connected():
    clock = SimClock(T0)
    feed, _ = paced(clock, intervals_of([rising("EUR_USD", 0)]))
    played = await play(feed, clock)
    at, first = played.items[0]
    assert isinstance(first, FeedStatus)
    assert (first.source, first.connected, first.ts, at) == ("paced-test", True, T0, T0)


async def test_quotes_arrive_while_the_bar_forms_and_the_closed_bar_at_its_close():
    clock = SimClock(T0)
    only = rising("EUR_USD", 0)
    feed, _ = paced(clock, intervals_of([only]), spacing_s=60.0)
    played = await play(feed, clock)
    kinds = [type(item).__name__ for _at, item in played.items]
    assert kinds == ["FeedStatus", "Quote", "Quote", "Quote", "Quote", "Quote", "Bar"]
    quotes = played.quotes()
    assert [q.ts for q in quotes] == [T0 + timedelta(seconds=60 * k) for k in range(5)]
    assert all(played.delivered_at(q) == q.ts for q in quotes)  # stamped with the time they are delivered
    assert played.bars() == [only]
    assert played.delivered_at(only) == only.close_ts
    assert played.ended and clock.now() == only.close_ts


@pytest.mark.parametrize("speed", [1.0, 7.0, 60.0, 125.0])
async def test_no_bar_is_delivered_before_the_clock_reaches_its_close(speed):
    """No look-ahead at any speed: a closed bar is knowledge of the future until its close time."""
    clock = SimClock(T0)
    bars = [rising("EUR_USD", n) for n in range(6)]
    feed, _ = paced(clock, intervals_of(*[[b] for b in bars]), speed=speed, spacing_s=1.0)
    played = await play(feed, clock)
    assert played.bars() == bars
    last_at = T0
    for at, item in played.items:
        assert at >= last_at  # time never runs backwards
        last_at = at
        if isinstance(item, Bar):
            assert item.close_ts <= at < item.close_ts + timedelta(seconds=1)
        elif isinstance(item, Quote):
            assert item.ts == at
    for done in bars:
        quotes_of_bar = [q for q in played.quotes() if done.open_ts <= q.ts < done.close_ts]
        assert quotes_of_bar, "a forming bar must be quoted"
        assert all(played.delivered_at(q) < played.delivered_at(done) for q in quotes_of_bar)


async def test_quote_prices_trace_the_bar_with_the_configured_spread():
    clock = SimClock(T0)
    only = m5("EUR_USD", T0, 1.1000, 1.1030, 1.0990, 1.1020)
    feed, _ = paced(clock, intervals_of([only]), spacing_s=1.0, spread=0.0002)
    quotes = (await play(feed, clock)).quotes()
    assert len(quotes) == 300
    assert quotes[0].mid == pytest.approx(only.open, abs=1e-9)
    assert all(only.low - 1e-9 <= q.mid <= only.high + 1e-9 for q in quotes)
    assert all(q.ask - q.bid == pytest.approx(0.0002, abs=1e-9) for q in quotes)
    assert min(q.mid for q in quotes) == pytest.approx(only.low, abs=1e-9)
    assert max(q.mid for q in quotes) == pytest.approx(only.high, abs=1e-9)


@pytest.mark.parametrize(
    ("spacing_s", "expected_offsets"), [(60.0, [0, 60, 120, 180, 240]), (150.0, [0, 150]), (300.0, [0])]
)
async def test_quotes_of_a_symbol_are_spaced_by_the_configured_interval(spacing_s, expected_offsets):
    clock = SimClock(T0)
    feed, _ = paced(clock, intervals_of([rising("EUR_USD", 0)]), spacing_s=spacing_s)
    quotes = (await play(feed, clock)).quotes()
    assert [(q.ts - T0).total_seconds() for q in quotes] == expected_offsets


@pytest.mark.parametrize("speed", [1.0, 50.0, 100.0, 125.0])
async def test_a_symbol_is_never_quoted_more_often_than_fifty_times_per_real_second(speed):
    """The faster the market runs, the sparser its quotes in market time (PACED_QUOTES_PER_REAL_SECOND)."""
    clock = SimClock(T0)
    bars = [rising("EUR_USD", n) for n in range(4)]
    feed, sleep = paced(clock, intervals_of(*[[b] for b in bars]), speed=speed, spacing_s=1.0)
    played = await play(feed, clock)
    real_seconds = sleep.total
    assert real_seconds == pytest.approx(4 * 300 / speed)  # market time passes `speed` times faster
    per_real_second = len(played.quotes("EUR_USD")) / real_seconds
    assert per_real_second <= PACED_QUOTES_PER_REAL_SECOND * 1.000001
    gaps = {round((b.ts - a.ts).total_seconds(), 6) for a, b in pairwise(played.quotes())}
    assert min(gaps) >= max(1.0, speed / PACED_QUOTES_PER_REAL_SECOND) - 1e-6


async def test_real_waiting_is_market_time_divided_by_the_speed():
    clock = SimClock(T0)
    feed, sleep = paced(clock, intervals_of([rising("EUR_USD", 0)], [rising("EUR_USD", 1)]), speed=20.0)
    await play(feed, clock)
    assert sleep.total == pytest.approx(600 / 20.0)
    assert max(sleep.calls) <= 0.25 + 1e-9  # short naps, so that a close() is noticed quickly


async def test_every_symbol_is_quoted_at_each_instant_and_all_bars_come_at_the_close():
    clock = SimClock(T0)
    group = [
        rising("EUR_USD", 0),
        rising("GBP_USD", 0, base=1.27),
        m5("USD_JPY", T0, 151.0, 151.2, 150.9, 151.1),
    ]
    feed, _ = paced(clock, intervals_of(group), spacing_s=60.0)
    played = await play(feed, clock)
    for symbol in ("EUR_USD", "GBP_USD", "USD_JPY"):
        assert [q.ts for q in played.quotes(symbol)] == [T0 + timedelta(seconds=60 * k) for k in range(5)]
    assert played.bars() == group
    assert {played.delivered_at(b) for b in group} == {T0 + M5}
    jpy = played.quotes("USD_JPY")
    assert all(
        round(q.bid, 3) == q.bid and round(q.ask, 3) == q.ask for q in jpy
    )  # the instrument's precision


async def test_an_interval_without_bars_passes_in_silence():
    """The market is shut: nothing is quoted, nothing closes, but time still passes."""
    clock = SimClock(T0)
    first, third = rising("EUR_USD", 0), rising("EUR_USD", 2)
    quiet = (T0 + M5, T0 + 2 * M5, [])
    feed, _ = paced(clock, [intervals_of([first])[0], quiet, intervals_of([third])[0]])
    played = await play(feed, clock)
    assert played.bars() == [first, third]
    assert not [q for q in played.quotes() if quiet[0] <= q.ts < quiet[1]]
    assert played.delivered_at(third) == third.close_ts
    assert clock.now() == T0 + 3 * M5


async def test_a_finite_feed_ends_after_its_last_bar_and_delivers_each_bar_once():
    clock = SimClock(T0)
    bars = [rising("EUR_USD", n) for n in range(12)]
    feed, _ = paced(clock, intervals_of(*[[b] for b in bars]))
    played = await play(feed, clock)
    assert played.ended
    assert played.bars() == bars
    assert clock.now() == bars[-1].close_ts
    assert feed.finite is True


async def test_a_feed_without_any_interval_ends_at_once():
    clock = SimClock(T0)
    feed, sleep = paced(clock, [])
    played = await play(feed, clock)
    assert played.ended
    assert played.bars() == [] and played.quotes() == []
    assert sleep.calls == []


async def test_closing_the_feed_ends_the_stream_promptly_without_the_unfinished_bar():
    clock = SimClock(T0)
    feed, sleep = paced(clock, intervals_of([rising("EUR_USD", 0)], [rising("EUR_USD", 1)]), spacing_s=60.0)
    seen: list[FeedItem] = []
    async for item in feed.stream():
        seen.append(item)
        if len(seen) == 3:  # status and two quotes: we are one minute into the first bar
            await feed.close()
            naps_before = len(sleep.calls)
    assert not [item for item in seen if isinstance(item, Bar)]
    assert len(seen) == 3
    assert len(sleep.calls) - naps_before <= 1  # it did not sit out the rest of the bar
    assert clock.now() < T0 + M5


async def test_joining_in_the_middle_of_a_bar_does_not_replay_the_quotes_already_missed():
    joined = T0 + timedelta(seconds=150)
    clock = SimClock(joined)
    only = rising("EUR_USD", 0)
    feed, _ = paced(clock, intervals_of([only]), spacing_s=60.0)
    played = await play(feed, clock)
    quotes = played.quotes()
    assert quotes and all(q.ts >= joined for q in quotes)  # nothing stamped in the past
    assert len(quotes) <= 3  # the two and a half minutes that are left, not the whole bar
    assert played.bars() == [only]
    assert played.delivered_at(only) == only.close_ts


async def test_bars_that_closed_before_the_stream_was_joined_are_delivered_at_once_without_quotes():
    """Falling behind must not lose bars - and must not flood the engine with stale quotes either."""
    joined = T0 + timedelta(seconds=750)  # twelve and a half minutes in: two bars are history
    clock = SimClock(joined)
    bars = [rising("EUR_USD", n) for n in range(3)]
    feed, _ = paced(clock, intervals_of(*[[b] for b in bars]), spacing_s=60.0)
    played = await play(feed, clock)
    assert played.bars() == bars
    assert played.delivered_at(bars[0]) == played.delivered_at(bars[1]) == joined
    assert all(q.ts >= joined for q in played.quotes())
    assert played.delivered_at(bars[2]) == bars[2].close_ts


async def test_history_serves_the_most_recent_closed_bars_oldest_first():
    clock = SimClock(T0)
    past = [rising("EUR_USD", n) for n in range(-10, 0)]
    feed, _ = paced(clock, [], history={"EUR_USD": past})
    assert await feed.history("EUR_USD", Timeframe.M5, 3) == past[-3:]
    assert await feed.history("EUR_USD", Timeframe.M5, 10) == past
    assert await feed.history("EUR_USD", Timeframe.M5, 500) == past  # no more than there is
    assert await feed.history("EUR_USD", Timeframe.M5, 0) == []
    assert await feed.history("GBP_USD", Timeframe.M5, 5) == []


async def test_history_is_only_served_in_the_feeds_own_timeframe():
    """Higher timeframes are aggregated by the engine; silently returning M5 bars as H1 would corrupt them."""
    clock = SimClock(T0)
    feed, _ = paced(clock, [], history={"EUR_USD": [rising("EUR_USD", -1)]})
    with pytest.raises(ValueError, match="M5"):
        await feed.history("EUR_USD", Timeframe.H1, 5)


async def test_the_history_handed_out_cannot_be_used_to_alter_the_feed():
    clock = SimClock(T0)
    past = [rising("EUR_USD", n) for n in range(-3, 0)]
    source = {"EUR_USD": list(past)}
    feed, _ = paced(clock, [], history=source)
    source["EUR_USD"].clear()
    (await feed.history("EUR_USD", Timeframe.M5, 3)).clear()
    assert await feed.history("EUR_USD", Timeframe.M5, 3) == past


# ===========================================================================
# the synthetic live feed
# ===========================================================================


def synthetic_config(**feed: Any) -> AppConfig:
    def mutate(raw: dict[str, Any]) -> None:
        raw["data"]["warmup_base_bars"] = feed.pop("warmup", 300)
        raw["data"]["feed"] = {"type": "synthetic", "speed": 100.0, "seed": 7, **feed}

    return make_config(mutate)


def synthetic(config: AppConfig, start: datetime) -> tuple[PacedBarFeed, SimClock, VirtualSleep]:
    clock = SimClock(start)
    sleep = VirtualSleep(clock, config.data.feed.speed)
    feed = synthetic_feed(config, config.instrument_map(), calendar_of(config), clock, sleep=sleep)
    return feed, clock, sleep


MONDAY_EARLY = datetime(2026, 3, 16, 0, 30, tzinfo=UTC)  # three and a half hours after the weekly open
FRIDAY_LATE = datetime(2026, 3, 13, 20, 40, tzinfo=UTC)  # twenty minutes before the weekly close (17:00 NY)
SUNDAY_OPEN = datetime(2026, 3, 15, 21, 0, tzinfo=UTC)


def test_the_synthetic_feed_is_endless_and_says_so():
    feed, _, _ = synthetic(synthetic_config(), T0)
    assert (feed.name, feed.finite) == ("synthetic", False)


@pytest.mark.parametrize(
    "start", [T0, MONDAY_EARLY, SUNDAY_OPEN + timedelta(minutes=7)], ids=["midweek", "monday", "at-open"]
)
@pytest.mark.parametrize("warmup", [0, 300, 2000])
async def test_the_synthetic_feed_comes_with_enough_past_for_the_warm_up(start, warmup):
    """Enough generated history even right after a weekend, which carries no bars."""
    feed, _, _ = synthetic(synthetic_config(warmup=warmup), start)
    for symbol in INSTRUMENTS:
        past = await feed.history(symbol, Timeframe.M5, 1_000_000)
        assert len(past) >= warmup
        assert all(b.is_closed and b.symbol == symbol and b.timeframe is Timeframe.M5 for b in past)
        assert all(a.close_ts <= b.open_ts for a, b in pairwise(past))  # oldest first
        if past:
            assert past[-1].close_ts <= start  # nothing from the future


async def test_the_live_stream_continues_exactly_where_the_history_ends():
    feed, clock, _ = synthetic(synthetic_config(), T0)
    played = await play(feed, clock, until=T0 + M5)
    for symbol in INSTRUMENTS:
        last_past = (await feed.history(symbol, Timeframe.M5, 1))[0]
        first_live = played.bars(symbol)[0]
        assert last_past.close_ts == first_live.open_ts == T0  # no gap and no overlap in time
        assert first_live.open == last_past.close  # and none in price


async def test_the_same_seed_and_start_give_the_same_market():
    async def run(seed: int) -> list[FeedItem]:
        feed, clock, _ = synthetic(synthetic_config(seed=seed), T0)
        past = [b for symbol in sorted(INSTRUMENTS) for b in await feed.history(symbol, Timeframe.M5, 50)]
        live = [item for _at, item in (await play(feed, clock, until=T0 + 3 * M5)).items]
        return [*past, *live]

    first, second, other = await run(7), await run(7), await run(8)
    assert first == second
    assert first != other
    assert sum(isinstance(item, Bar) for item in first) == 3 * 50 + 3 * 3


async def test_the_synthetic_feed_starts_with_the_interval_in_progress():
    """It starts *now*: the bar being formed is finished and delivered at its close, not skipped."""
    start = T0 + timedelta(minutes=2, seconds=10)
    feed, clock, _ = synthetic(synthetic_config(), start)
    played = await play(feed, clock, until=T0 + 2 * M5)
    first = played.bars("EUR_USD")[0]
    assert (first.open_ts, first.close_ts) == (T0, T0 + M5)
    assert played.delivered_at(first) == T0 + M5
    assert all(q.ts >= start for q in played.quotes())
    assert (await feed.history("EUR_USD", Timeframe.M5, 1))[0].close_ts == T0


async def test_the_synthetic_market_is_silent_over_the_weekend_and_resumes_at_the_open():
    feed, clock, _ = synthetic(synthetic_config(), FRIDAY_LATE)
    played = await play(feed, clock, until=SUNDAY_OPEN + 4 * M5)
    cal = calendar_of()
    assert not played.ended
    opens = [b.open_ts for b in played.bars("EUR_USD")]
    friday = [ts for ts in opens if ts < SUNDAY_OPEN]
    sunday = [ts for ts in opens if ts >= SUNDAY_OPEN]
    assert friday == [FRIDAY_LATE + n * M5 for n in range(4)]  # up to the weekly close
    assert sunday[:3] == [SUNDAY_OPEN + n * M5 for n in range(3)]  # and on again from the open
    assert all(cal.is_market_open(q.ts) for q in played.quotes())
    assert all(cal.is_market_open(b.open_ts) for b in played.bars())


async def test_quotes_carry_the_modelled_spread_widened_around_the_rollover():
    """sim.spread_pips, times rollover_spread_mult inside the rollover blackout window."""
    start = datetime(2026, 3, 10, 20, 40, tzinfo=UTC)  # twenty minutes before the 17:00 New York rollover
    config = synthetic_config()
    feed, clock, _ = synthetic(config, start)
    played = await play(feed, clock, until=start + timedelta(minutes=50))
    cal = calendar_of(config)
    normal = [q for q in played.quotes("EUR_USD") if not cal.in_rollover_blackout(q.ts)]
    widened = [q for q in played.quotes("EUR_USD") if cal.in_rollover_blackout(q.ts)]
    assert normal and widened
    assert all(q.ask - q.bid == pytest.approx(0.0001, abs=1.5e-5) for q in normal)  # 1 pip
    assert all(q.ask - q.bid == pytest.approx(0.0003, abs=1.5e-5) for q in widened)  # 3 pips
    jpy = [q for q in played.quotes("USD_JPY") if not cal.in_rollover_blackout(q.ts)]
    assert all(q.ask - q.bid == pytest.approx(0.01, abs=1.5e-3) for q in jpy)  # a JPY pip


async def test_synthetic_quotes_are_never_crossed_and_bars_are_well_formed():
    feed, clock, _ = synthetic(synthetic_config(), T0)
    played = await play(feed, clock, until=T0 + 6 * M5)
    assert len(played.bars()) == 6 * 3
    assert all(q.bid < q.ask for q in played.quotes())
    for b in played.bars():
        assert b.is_closed and b.close_ts - b.open_ts == M5
        assert b.low <= min(b.open, b.close) <= max(b.open, b.close) <= b.high


# ===========================================================================
# the synthetic market generator
# ===========================================================================


def market(seed: int = 7, **kwargs: Any) -> SyntheticMarket:
    return SyntheticMarket(INSTRUMENTS, Timeframe.M5, calendar_of(), seed=seed, **kwargs)


def test_generated_bars_cover_exactly_the_requested_window():
    """start <= open_ts < end: the start is inclusive, the end is not."""
    bars = list(market().bars(T0, T0 + timedelta(hours=1)))
    opens = sorted({b.open_ts for b in bars})
    assert opens == [T0 + n * M5 for n in range(12)]
    assert len(bars) == 12 * len(INSTRUMENTS)
    assert all(b.close_ts == b.open_ts + M5 and b.is_closed for b in bars)


def test_a_window_that_does_not_start_on_a_bar_boundary_begins_with_the_next_whole_bar():
    bars = list(market().bars(T0 + timedelta(seconds=1), T0 + 2 * M5 + timedelta(seconds=1)))
    assert sorted({b.open_ts for b in bars}) == [T0 + M5, T0 + 2 * M5]


def test_an_empty_window_generates_nothing():
    assert list(market().bars(T0, T0)) == []
    assert list(market().bars(T0 + M5, T0)) == []


def test_generating_in_pieces_gives_the_same_market_as_generating_in_one_go():
    """The live feed draws one interval at a time; that must not change the market for a seed."""
    start, end = FRIDAY_LATE - timedelta(hours=3), SUNDAY_OPEN + timedelta(hours=3)  # across a weekend
    whole = list(market(seed=11).bars(start, end))
    piecewise_market = market(seed=11)
    pieces: list[Bar] = []
    cursor = start
    while cursor < end:
        pieces.extend(piecewise_market.bars(cursor, cursor + M5))
        cursor += M5
    assert pieces == whole


def test_each_bar_opens_where_the_previous_one_closed():
    bars = [b for b in market().bars(T0, T0 + timedelta(hours=8)) if b.symbol == "GBP_USD"]
    assert len(bars) == 96
    assert all(later.open == earlier.close for earlier, later in pairwise(bars))


def test_prices_are_rounded_to_the_instrument_precision_and_start_at_the_model_price():
    bars = list(market().bars(T0, T0 + timedelta(hours=2)))
    for b in bars:
        digits = INSTRUMENTS[b.symbol].price_precision
        assert all(round(price, digits) == price for price in (b.open, b.high, b.low, b.close))
        assert 50 <= b.volume <= 900
    first = {b.symbol: b for b in reversed(bars)}
    assert first["EUR_USD"].open == SymbolModel.default_for(INSTRUMENTS["EUR_USD"]).start_price
    assert first["USD_JPY"].open == SymbolModel.default_for(INSTRUMENTS["USD_JPY"]).start_price


def test_a_custom_model_sets_the_starting_price():
    custom = market(models={"EUR_USD": SymbolModel(start_price=2.5, annual_vol=0.05)})
    first = next(b for b in custom.bars(T0, T0 + M5) if b.symbol == "EUR_USD")
    assert first.open == 2.5


def test_the_generator_reopens_after_the_weekend_without_inventing_weekend_bars():
    bars = [b for b in market().bars(FRIDAY_LATE, SUNDAY_OPEN + 2 * M5) if b.symbol == "EUR_USD"]
    assert [b.open_ts for b in bars] == [
        *[FRIDAY_LATE + n * M5 for n in range(4)],
        SUNDAY_OPEN,
        SUNDAY_OPEN + M5,
    ]


@pytest.mark.parametrize(
    ("mid", "spread", "digits", "bid", "ask"),
    [
        (1.08345, 0.0001, 5, 1.0834, 1.0835),
        (1.10000, 0.0002, 5, 1.0999, 1.1001),
        (151.123, 0.012, 3, 151.117, 151.129),
    ],
)
def test_a_quote_is_symmetric_around_the_mid_at_the_instruments_precision(mid, spread, digits, bid, ask):
    quote = quote_from_mid("X", T0, mid, spread, digits)
    assert (quote.symbol, quote.ts) == ("X", T0)
    assert quote.bid == pytest.approx(bid, abs=1e-9)
    assert quote.ask == pytest.approx(ask, abs=1e-9)


@pytest.mark.parametrize("spread", [0.0, 0.000001, -0.0002])
def test_a_quote_is_never_locked_or_crossed_even_when_the_spread_rounds_away(spread):
    quote = quote_from_mid("EUR_USD", T0, 1.08345, spread, 5)
    assert quote.ask > quote.bid
    assert quote.ask - quote.bid == pytest.approx(0.00001, abs=1e-9)  # one tick


# ===========================================================================
# bar files
# ===========================================================================

HEADER = "timestamp,open,high,low,close,volume\n"


def write(tmp_path: Path, text: str | bytes, name: str = "EUR_USD_M5.csv") -> Path:
    path = tmp_path / name
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return path


def test_the_file_name_is_symbol_and_timeframe(tmp_path):
    assert bar_file(tmp_path, "EUR_USD", Timeframe.M5) == tmp_path / "EUR_USD_M5.csv"
    assert bar_file(tmp_path, "USD_JPY", Timeframe.H1) == tmp_path / "USD_JPY_H1.csv"


def test_the_timestamp_is_the_bars_open_time_and_the_close_follows_from_the_timeframe(tmp_path):
    path = write(tmp_path, HEADER + "2026-03-10T09:00:00Z,1.1,1.2,1.0,1.15,42\n")
    (loaded,) = load_bars_csv(path, "EUR_USD", Timeframe.M5)
    assert loaded == Bar("EUR_USD", Timeframe.M5, T0, T0 + M5, 1.1, 1.2, 1.0, 1.15, 42.0, True)
    (hourly,) = load_bars_csv(path, "EUR_USD", Timeframe.H1)
    assert hourly.close_ts == T0 + timedelta(hours=1)


@pytest.mark.parametrize(
    "stamp",
    [
        "2026-03-10T09:00:00Z",
        "2026-03-10T09:00:00+00:00",
        "2026-03-10T10:00:00+01:00",
        "2026-03-10 04:00:00-05:00",
        "1773133200",
        "1773133200.0",
    ],
)
def test_timestamps_may_be_iso_with_any_offset_or_epoch_seconds(tmp_path, stamp):
    path = write(tmp_path, HEADER + f"{stamp},1.1,1.2,1.0,1.15,1\n")
    (loaded,) = load_bars_csv(path, "EUR_USD", Timeframe.M5)
    assert loaded.open_ts == T0
    assert loaded.open_ts.utcoffset() == timedelta(0)


def test_a_timestamp_without_a_timezone_is_refused_rather_than_guessed_at(tmp_path):
    path = write(
        tmp_path, HEADER + "2026-03-10T09:00:00Z,1.1,1.2,1.0,1.15,1\n2026-03-10T09:05:00,1.1,1.2,1.0,1.15,1\n"
    )
    with pytest.raises(DataIntegrityError, match=r"EUR_USD_M5\.csv:3"):
        load_bars_csv(path, "EUR_USD", Timeframe.M5)


def test_the_volume_column_is_optional_and_extra_columns_and_column_order_do_not_matter(tmp_path):
    path = write(
        tmp_path, "close,low,high,open,spread,timestamp\n1.15,1.0,1.2,1.1,0.8,2026-03-10T09:00:00Z\n"
    )
    (loaded,) = load_bars_csv(path, "EUR_USD", Timeframe.M5)
    assert (loaded.open, loaded.high, loaded.low, loaded.close, loaded.volume) == (1.1, 1.2, 1.0, 1.15, 0.0)
    blank_volume = write(tmp_path, HEADER + "2026-03-10T09:00:00Z,1.1,1.2,1.0,1.15,\n", name="b.csv")
    assert load_bars_csv(blank_volume, "EUR_USD", Timeframe.M5)[0].volume == 0.0


def test_windows_line_endings_and_blank_lines_are_tolerated(tmp_path):
    text = "timestamp,open,high,low,close,volume\r\n2026-03-10T09:00:00Z,1.1,1.2,1.0,1.15,1\r\n\r\n2026-03-10T09:05:00Z,1.15,1.2,1.1,1.12,2\r\n\r\n"
    path = write(tmp_path, text.encode("utf-8"))
    assert [b.open_ts for b in load_bars_csv(path, "EUR_USD", Timeframe.M5)] == [T0, T0 + M5]


def test_a_file_with_only_a_header_holds_no_bars(tmp_path):
    assert load_bars_csv(write(tmp_path, HEADER), "EUR_USD", Timeframe.M5) == []


@pytest.mark.parametrize(
    ("row", "line"),
    [
        ("2026-03-10T09:05:00Z,abc,1.2,1.0,1.15,1", 3),  # not a number
        ("2026-03-10T09:05:00Z,1.1,1.2,1.0,,1", 3),  # empty price
        ("2026-03-10T09:05:00Z,1.1,1.2", 3),  # row cut short
        (",1.1,1.2,1.0,1.15,1", 3),  # no timestamp
        ("2026-03-10T09:05:00Z,1.1,1.2,1.0,1.15,lots", 3),  # volume is not a number
        ("10 March 2026 09:05,1.1,1.2,1.0,1.15,1", 3),
    ],
)
def test_a_malformed_row_is_reported_with_file_and_line(tmp_path, row, line):
    path = write(tmp_path, HEADER + "2026-03-10T09:00:00Z,1.1,1.2,1.0,1.15,1\n" + row + "\n")
    with pytest.raises(DataIntegrityError, match=rf"EUR_USD_M5\.csv:{line}"):
        load_bars_csv(path, "EUR_USD", Timeframe.M5)


@pytest.mark.parametrize("content", ["", "\n\n", "just some text\n", "timestamp;open;high;low;close\n"])
def test_a_file_without_the_expected_header_is_refused(tmp_path, content):
    with pytest.raises(DataIntegrityError, match="missing columns"):
        load_bars_csv(write(tmp_path, content), "EUR_USD", Timeframe.M5)


def test_a_directory_in_place_of_the_file_is_reported_as_unreadable(tmp_path):
    (tmp_path / "EUR_USD_M5.csv").mkdir()
    with pytest.raises(DataIntegrityError, match="cannot read"):
        load_bars_csv(tmp_path / "EUR_USD_M5.csv", "EUR_USD", Timeframe.M5)


@pytest.mark.parametrize("encoding", ["utf-16", "utf-32"])
def test_a_file_in_the_wrong_encoding_is_a_data_error_not_a_crash(tmp_path, encoding):
    path = write(tmp_path, (HEADER + "2026-03-10T09:00:00Z,1.1,1.2,1.0,1.15,1\n").encode(encoding))
    with pytest.raises(DataIntegrityError, match="EUR_USD_M5"):
        load_bars_csv(path, "EUR_USD", Timeframe.M5)


def test_writing_creates_the_directory_and_reports_the_number_of_bars(tmp_path):
    bars = [rising("EUR_USD", n) for n in range(5)]
    path = tmp_path / "deep" / "er" / "EUR_USD_M5.csv"
    assert write_bars_csv(path, iter(bars)) == 5
    assert path.read_text(encoding="utf-8").splitlines()[0] == HEADER.strip()
    assert load_bars_csv(path, "EUR_USD", Timeframe.M5) == bars


def test_writing_no_bars_leaves_a_valid_empty_file(tmp_path):
    path = tmp_path / "EUR_USD_M5.csv"
    assert write_bars_csv(path, []) == 0
    assert load_bars_csv(path, "EUR_USD", Timeframe.M5) == []


def bar_directory(tmp_path: Path, hours: int = 2) -> tuple[Path, dict[str, list[Bar]]]:
    data: dict[str, list[Bar]] = {symbol: [] for symbol in INSTRUMENTS}
    for b in market(seed=5).bars(T0, T0 + timedelta(hours=hours)):
        data[b.symbol].append(b)
    for symbol, bars in data.items():
        write_bars_csv(bar_file(tmp_path, symbol, Timeframe.M5), bars)
    return tmp_path, data


def test_a_directory_is_loaded_one_file_per_symbol(tmp_path):
    directory, data = bar_directory(tmp_path)
    loaded = load_directory(directory, ["USD_JPY", "EUR_USD"], Timeframe.M5)
    assert set(loaded) == {"EUR_USD", "USD_JPY"}
    assert loaded["EUR_USD"] == data["EUR_USD"]
    assert loaded["USD_JPY"] == data["USD_JPY"]


def test_loading_clips_to_start_inclusive_and_end_exclusive(tmp_path):
    directory, _ = bar_directory(tmp_path)
    start, end = T0 + 3 * M5, T0 + 9 * M5
    clipped = load_directory(directory, ["EUR_USD"], Timeframe.M5, start=start, end=end)["EUR_USD"]
    assert [b.open_ts for b in clipped] == [T0 + n * M5 for n in range(3, 9)]
    only_start = load_directory(directory, ["EUR_USD"], Timeframe.M5, start=start)["EUR_USD"]
    assert only_start[0].open_ts == start and len(only_start) == 24 - 3
    only_end = load_directory(directory, ["EUR_USD"], Timeframe.M5, end=end)["EUR_USD"]
    assert only_end[-1].open_ts == end - M5 and len(only_end) == 9


def test_a_symbol_without_a_file_fails_the_whole_load_and_names_the_file(tmp_path):
    directory, _ = bar_directory(tmp_path)
    with pytest.raises(DataIntegrityError, match=r"AUD_USD_M5\.csv"):
        load_directory(directory, ["EUR_USD", "AUD_USD"], Timeframe.M5)


def test_merging_does_not_depend_on_the_order_the_symbols_were_given_in():
    """The tie-break on symbol makes multi-symbol replays deterministic."""
    eur = [rising("EUR_USD", n) for n in range(4)]
    gbp = [rising("GBP_USD", n) for n in (0, 2, 3)]
    jpy = [m5("USD_JPY", T0 + n * M5, 151.0, 151.2, 150.9, 151.1) for n in (1, 2)]
    one = list(merge_bars({"EUR_USD": eur, "GBP_USD": gbp, "USD_JPY": jpy}))
    other = list(merge_bars({"USD_JPY": jpy, "GBP_USD": gbp, "EUR_USD": eur}))
    assert one == other
    assert [(b.close_ts, b.symbol) for b in one] == sorted((b.close_ts, b.symbol) for b in one)
    assert len(one) == 9
    assert list(merge_bars({})) == [] and list(merge_bars({"EUR_USD": []})) == []


# ===========================================================================
# replay
# ===========================================================================


def replay_config(tmp_path: Path, *, warmup: int = 6, speed: float = 100.0) -> AppConfig:
    def mutate(raw: dict[str, Any]) -> None:
        raw["data"]["warmup_base_bars"] = warmup
        raw["data"]["feed"] = {"type": "replay", "path": str(tmp_path), "speed": speed}

    return make_config(mutate)


def series(count: int, symbols: Iterable[str] = ("EUR_USD", "GBP_USD", "USD_JPY")) -> dict[str, list[Bar]]:
    out: dict[str, list[Bar]] = {}
    for symbol in symbols:
        base = 151.0 if symbol == "USD_JPY" else 1.1
        out[symbol] = [m5(symbol, T0 + n * M5, base, base * 1.001, base * 0.999, base) for n in range(count)]
    return out


@pytest.mark.parametrize(
    ("warmup", "bars", "history_bars"),
    [
        (0, 20, 0),  # nothing held back: the replay starts with the first bar
        (6, 20, 6),
        (10, 20, 10),  # exactly half
        (11, 20, 10),  # never more than half of the data
        (5000, 20, 10),
        (1, 2, 1),
    ],
)
def test_a_replay_starts_after_the_warm_up_bars_but_keeps_at_least_half_of_the_data(
    tmp_path, warmup, bars, history_bars
):
    data = series(bars)
    start = replay_start(replay_config(tmp_path, warmup=warmup), data)
    closed_before = [b for b in data["EUR_USD"] if b.close_ts <= start]
    replayed = [b for b in data["EUR_USD"] if b.open_ts >= start]
    assert len(closed_before) == history_bars
    assert len(closed_before) + len(replayed) == bars  # a bar is either history or replayed, never neither


@pytest.mark.parametrize("bars", [0, 1])
def test_a_replay_needs_at_least_two_bars(tmp_path, bars):
    with pytest.raises(ConfigError, match="not enough"):
        replay_start(replay_config(tmp_path), series(bars))


def replay(tmp_path: Path, data: dict[str, list[Bar]], *, warmup: int = 6, speed: float = 100.0):
    config = replay_config(tmp_path, warmup=warmup, speed=speed)
    start = replay_start(config, data)
    clock = SimClock(start)
    sleep = VirtualSleep(clock, speed)
    feed = replay_feed(config, config.instrument_map(), calendar_of(config), clock, data, start, sleep=sleep)
    return feed, clock, start


async def test_a_replay_serves_the_warm_up_as_history_and_plays_the_rest_once_in_order(tmp_path):
    data = series(20)
    feed, clock, start = replay(tmp_path, data, warmup=6)
    assert (feed.name, feed.finite) == ("replay", True)
    assert start == T0 + 6 * M5
    for symbol, bars in data.items():
        assert await feed.history(symbol, Timeframe.M5, 100) == bars[:6]
    played = await play(feed, clock)
    assert played.ended
    assert played.bars() == list(merge_bars({symbol: bars[6:] for symbol, bars in data.items()}))
    assert clock.now() == T0 + 20 * M5
    for symbol, bars in data.items():
        assert played.bars(symbol) == bars[6:]


async def test_a_replay_never_shows_a_bar_before_its_close_and_quotes_only_inside_its_bar(tmp_path):
    data = series(12)
    feed, clock, _ = replay(tmp_path, data, warmup=2)
    played = await play(feed, clock)
    for at, item in played.items:
        if isinstance(item, Bar):
            assert at >= item.close_ts
    by_open = {(b.symbol, b.open_ts): b for bars in data.values() for b in bars}
    for q in played.quotes():
        open_ts = T0 + M5 * int((q.ts - T0) / M5)
        parent = by_open[(q.symbol, open_ts)]
        assert parent.low - 1e-3 <= q.mid <= parent.high + 1e-3


async def test_a_replay_refuses_to_start_without_bars_for_a_configured_instrument(tmp_path):
    data = series(20, symbols=("EUR_USD", "USD_JPY"))
    config = replay_config(tmp_path)
    with pytest.raises(ConfigError, match="GBP_USD"):
        replay_feed(config, config.instrument_map(), calendar_of(config), SimClock(T0), data, T0)
    data["GBP_USD"] = []
    with pytest.raises(ConfigError, match="GBP_USD"):
        replay_feed(config, config.instrument_map(), calendar_of(config), SimClock(T0), data, T0)


async def test_a_replay_ignores_files_for_instruments_that_are_not_configured(tmp_path):
    data = series(10, symbols=("EUR_USD", "GBP_USD", "USD_JPY", "AUD_USD"))
    feed, clock, _ = replay(tmp_path, data, warmup=2)
    played = await play(feed, clock)
    assert {b.symbol for b in played.bars()} == {"EUR_USD", "GBP_USD", "USD_JPY"}
    assert {q.symbol for q in played.quotes()} == {"EUR_USD", "GBP_USD", "USD_JPY"}
    assert await feed.history("AUD_USD", Timeframe.M5, 10) == []


async def test_a_gap_in_the_recorded_data_passes_in_silence(tmp_path):
    """An hour without bars (a holiday, a recording outage): time passes, nothing is made up."""
    data = series(30)
    hole = (T0 + 10 * M5, T0 + 22 * M5)
    data = {s: [b for b in bars if not hole[0] <= b.open_ts < hole[1]] for s, bars in data.items()}
    feed, clock, _ = replay(tmp_path, data, warmup=2)
    played = await play(feed, clock)
    assert played.ended
    assert not [q for q in played.quotes() if hole[0] <= q.ts < hole[1]]
    assert [b.open_ts for b in played.bars("EUR_USD")] == [b.open_ts for b in data["EUR_USD"][2:]]
    after = next(b for b in played.bars("EUR_USD") if b.open_ts == hole[1])
    assert played.delivered_at(after) == after.close_ts


async def test_a_symbol_missing_one_bar_does_not_hold_up_the_others(tmp_path):
    data = series(10)
    missing = data["GBP_USD"].pop(5)
    feed, clock, _ = replay(tmp_path, data, warmup=2)
    played = await play(feed, clock)
    assert played.bars("EUR_USD") == data["EUR_USD"][2:]
    assert played.bars("GBP_USD") == data["GBP_USD"][2:]
    assert missing not in played.bars()
    assert not [q for q in played.quotes("GBP_USD") if missing.open_ts <= q.ts < missing.close_ts]
    assert [q for q in played.quotes("EUR_USD") if missing.open_ts <= q.ts < missing.close_ts]


async def test_bar_files_written_to_disk_replay_exactly_as_generated(tmp_path):
    """The whole path: generate, write, load from the directory, replay at speed."""
    directory, generated = bar_directory(tmp_path, hours=3)
    loaded = load_directory(directory, sorted(INSTRUMENTS), Timeframe.M5)
    assert loaded == generated
    feed, clock, start = replay(tmp_path, loaded, warmup=12)
    assert start == T0 + 12 * M5
    played = await play(feed, clock)
    assert played.ended
    assert played.bars() == [b for b in merge_bars(generated) if b.open_ts >= start]
    assert all(q.bid < q.ask for q in played.quotes())


async def test_two_replays_of_the_same_files_are_identical(tmp_path):
    directory, _ = bar_directory(tmp_path, hours=1)

    async def run() -> list[FeedItem]:
        loaded = load_directory(directory, sorted(INSTRUMENTS), Timeframe.M5)
        feed, clock, _ = replay(tmp_path, loaded, warmup=3)
        return [item for _at, item in (await play(feed, clock)).items]

    assert await run() == await run()


# ===========================================================================
# the in-memory bar history
# ===========================================================================


def filled(count: int, maxlen: int = 10) -> BarSeries:
    """Bar number n opens at 10+n, peaks at 10.5+n, dips to 9.5+n and closes at 10.25+n."""
    series_ = BarSeries("EUR_USD", Timeframe.M5, maxlen=maxlen)
    for n in range(count):
        series_.append(m5("EUR_USD", T0 + n * M5, 10.0 + n, 10.5 + n, 9.5 + n, 10.25 + n))
    return series_


def test_an_empty_series_has_no_last_bar_and_empty_tails():
    empty = BarSeries("EUR_USD", Timeframe.M5, maxlen=5)
    assert len(empty) == 0 and empty.last is None
    assert empty.tail(3) == [] and empty.closes(3) == [] and list(empty) == []


def test_tail_returns_the_most_recent_bars_oldest_first():
    series_ = filled(6)
    assert [b.open for b in series_.tail(3)] == [13.0, 14.0, 15.0]
    assert [b.open for b in series_.tail(100)] == [10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
    assert series_.tail(0) == [] and series_.tail(-2) == []
    assert series_.highs(2) == [14.5, 15.5]
    assert series_.lows(2) == [13.5, 14.5]
    assert series_.closes(3) == [13.25, 14.25, 15.25]


def test_a_full_series_drops_its_oldest_bar_and_indexing_follows():
    series_ = filled(13, maxlen=10)
    assert len(series_) == 10
    assert series_[0].open == 13.0 and series_[-1].open == 22.0
    assert series_.last is series_[-1]
    assert [b.open for b in series_] == [10.0 + n for n in range(3, 13)]


def test_a_repeated_bar_or_a_bar_of_another_timeframe_is_refused_and_changes_nothing():
    series_ = filled(3)
    before = list(series_)
    with pytest.raises(DataIntegrityError):
        series_.append(series_[-1])  # same close time again: a replayed or duplicated bar
    with pytest.raises(DataIntegrityError):
        series_.append(bar("EUR_USD", T0 + timedelta(hours=2), tf=Timeframe.H1))
    assert list(series_) == before
