from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from tests.helpers import T0, bar, make_config, quote
from tradesys.config.schema import GuardConfig, NewsConfig
from tradesys.core.clock import SimClock
from tradesys.core.errors import DataIntegrityError
from tradesys.core.types import Bar, Timeframe
from tradesys.data.aggregator import BarAggregator
from tradesys.data.guard import DataIntegrityGuard, Verdict
from tradesys.data.history import BarSeries
from tradesys.data.replay import bar_file, load_bars_csv, merge_bars, write_bars_csv
from tradesys.data.sessions import NewsCalendar, NewsEvent, TradingCalendar
from tradesys.data.synthetic import SyntheticMarket

CFG = make_config()
INSTRUMENTS = CFG.instrument_map()


def _calendar(news: NewsCalendar | None = None) -> TradingCalendar:
    return TradingCalendar(CFG.sessions, CFG.system.rollover, news)


def _guard(clock: SimClock, **overrides: object) -> DataIntegrityGuard:
    cfg = GuardConfig(**overrides)  # type: ignore[arg-type]
    return DataIntegrityGuard(cfg, INSTRUMENTS, clock, _calendar(), Timeframe.M5)


# --------------------------------------------------------------------------- calendar


def test_market_week_boundaries_follow_new_york_time() -> None:
    cal = _calendar()
    # March 2026: US DST starts on the 8th, so 17:00 New York is 21:00 UTC.
    assert not cal.is_market_open(datetime(2026, 3, 14, 12, 0, tzinfo=UTC))  # Saturday
    assert not cal.is_market_open(datetime(2026, 3, 15, 20, 59, tzinfo=UTC))  # Sunday before the open
    assert cal.is_market_open(datetime(2026, 3, 15, 21, 0, tzinfo=UTC))
    assert cal.is_market_open(datetime(2026, 3, 13, 20, 59, tzinfo=UTC))  # Friday before the close
    assert not cal.is_market_open(datetime(2026, 3, 13, 21, 0, tzinfo=UTC))
    # January: standard time, 17:00 New York is 22:00 UTC.
    assert not cal.is_market_open(datetime(2026, 1, 11, 21, 30, tzinfo=UTC))
    assert cal.is_market_open(datetime(2026, 1, 11, 22, 0, tzinfo=UTC))


def test_trading_day_rolls_at_17_new_york() -> None:
    cal = _calendar()
    assert cal.trading_day(datetime(2026, 3, 10, 20, 59, tzinfo=UTC)) == date(2026, 3, 10)
    assert cal.trading_day(datetime(2026, 3, 10, 21, 0, tzinfo=UTC)) == date(2026, 3, 11)
    assert cal.prev_rollover(T0) == datetime(2026, 3, 9, 21, 0, tzinfo=UTC)
    assert cal.next_rollover(T0) == datetime(2026, 3, 10, 21, 0, tzinfo=UTC)


def test_sessions_and_entry_blocks() -> None:
    cal = _calendar()
    assert cal.active_sessions(T0) == frozenset({"london"})  # 09:00 UTC
    assert cal.active_sessions(datetime(2026, 3, 10, 13, 0, tzinfo=UTC)) == frozenset({"london", "new_york"})
    assert "tokyo" in cal.active_sessions(datetime(2026, 3, 10, 2, 0, tzinfo=UTC))
    assert cal.active_sessions(datetime(2026, 3, 14, 13, 0, tzinfo=UTC)) == frozenset()

    assert cal.entry_block_reason(T0) is None
    assert cal.entry_block_reason(datetime(2026, 3, 14, 13, 0, tzinfo=UTC)) == "MARKET_CLOSED"
    assert cal.entry_block_reason(datetime(2026, 3, 15, 21, 10, tzinfo=UTC)) == "WEEK_OPEN_BUFFER"
    assert cal.entry_block_reason(datetime(2026, 3, 13, 20, 30, tzinfo=UTC)) == "WEEK_CLOSE_BUFFER"
    assert cal.entry_block_reason(datetime(2026, 3, 10, 20, 55, tzinfo=UTC)) == "ROLLOVER_BLACKOUT"
    assert cal.entry_block_reason(datetime(2026, 3, 10, 21, 10, tzinfo=UTC)) == "ROLLOVER_BLACKOUT"
    assert cal.entry_block_reason(datetime(2026, 3, 10, 21, 30, tzinfo=UTC)) is None


def test_holidays_close_the_market() -> None:
    cfg = make_config(lambda raw: raw.setdefault("sessions", {}).update({"holidays": ["2026-03-10"]}))
    cal = TradingCalendar(cfg.sessions, cfg.system.rollover)
    assert not cal.is_market_open(T0)
    assert cal.is_market_open(T0 + timedelta(days=1))


def test_news_blackout_window_and_staleness(tmp_path: Path) -> None:
    path = tmp_path / "calendar.yaml"
    path.write_text(
        "valid_until: 2026-03-31T00:00:00Z\n"
        "events:\n"
        "  - {ts: '2026-03-10T12:30:00Z', currencies: [USD], impact: high, title: CPI}\n"
        "  - {ts: '2026-03-10T10:00:00Z', currencies: [GBP], impact: low, title: minor}\n"
    )
    news = NewsCalendar.from_file(path, NewsConfig(calendar_file=path, before_min=15, after_min=30))
    assert len(news) == 1  # the low-impact event is filtered out
    at = datetime(2026, 3, 10, 12, 30, tzinfo=UTC)
    assert news.blackout(at - timedelta(minutes=16), ["EUR", "USD"]) is None
    event = news.blackout(at - timedelta(minutes=15), ["EUR", "USD"])
    assert event is not None and event.title == "CPI"
    assert news.blackout(at + timedelta(minutes=30), ["USD", "JPY"]) is not None
    assert news.blackout(at + timedelta(minutes=31), ["USD", "JPY"]) is None
    assert news.blackout(at, ["EUR", "GBP"]) is None
    assert not news.is_stale(at) and news.is_stale(datetime(2026, 4, 1, tzinfo=UTC))


def test_news_wildcard_currency() -> None:
    news = NewsCalendar(
        [NewsEvent(T0, frozenset({"ALL"}), "high", "shock")], before_min=5, after_min=5, impacts=["high"]
    )
    assert news.blackout(T0, ["CHF"]) is not None


# --------------------------------------------------------------------------- guard: quotes


def test_guard_accepts_clean_quotes_and_rejects_bad_prices() -> None:
    clock = SimClock(T0)
    guard = _guard(clock)
    assert guard.check_quote(quote()).verdict is Verdict.ACCEPT
    assert guard.check_quote(quote(bid=0.0)).reason == "NON_POSITIVE_PRICE"
    assert guard.check_quote(quote(bid=-1.0)).reason == "NON_POSITIVE_PRICE"
    assert guard.check_quote(quote(bid=float("nan"))).reason == "NON_POSITIVE_PRICE"
    assert guard.check_quote(quote(bid=1.1, spread=-0.001)).reason == "CROSSED_QUOTE"
    assert guard.check_quote(quote(bid=1.1, spread=0.03)).reason == "SPREAD_ANOMALY"
    assert guard.check_quote(quote(symbol="XXX_YYY")).reason == "UNKNOWN_SYMBOL"
    assert guard.stats[("EUR_USD", "NON_POSITIVE_PRICE")] == 3


def test_guard_rejects_stale_future_out_of_order_and_duplicate_quotes() -> None:
    clock = SimClock(T0)
    guard = _guard(clock, max_feed_age_ms=5_000, max_clock_skew_ms=2_000)
    assert guard.check_quote(quote(ts=T0 - timedelta(seconds=6))).reason == "STALE_QUOTE"
    assert guard.check_quote(quote(ts=T0 + timedelta(seconds=3))).reason == "FUTURE_TIMESTAMP"
    assert guard.check_quote(quote(ts=T0)).accepted
    assert guard.check_quote(quote(ts=T0)).reason == "DUPLICATE_QUOTE"
    assert guard.check_quote(quote(ts=T0 - timedelta(seconds=1))).reason == "OUT_OF_ORDER"
    clock.advance(1)
    assert guard.check_quote(quote(ts=T0 + timedelta(seconds=1), bid=1.1001)).accepted
    assert guard.last_quote_ts("EUR_USD") == T0 + timedelta(seconds=1)


def test_guard_quarantines_a_spike_but_accepts_a_confirmed_repricing() -> None:
    clock = SimClock(T0)
    guard = _guard(clock, spike_min_pct=0.5, spike_confirm_ticks=3)
    ts = T0
    for i in range(20):
        ts = T0 + timedelta(seconds=i)
        clock.set(ts)
        assert guard.check_quote(quote(ts=ts, bid=1.1000 + 0.00002 * (i % 3))).accepted

    def tick(bid: float) -> str:
        nonlocal ts
        ts += timedelta(seconds=1)
        clock.set(ts)
        return guard.check_quote(quote(ts=ts, bid=bid)).reason

    # One wild tick, then back to normal: rejected, and the reference is untouched.
    assert tick(1.2500) == "PRICE_SPIKE"
    assert tick(1.1001) == ""
    # A genuine jump: the first two ticks are held back, the third confirms the level.
    assert tick(1.1300) == "PRICE_SPIKE"
    assert tick(1.1302) == "PRICE_SPIKE"
    assert tick(1.1301) == ""
    assert guard.stats[("EUR_USD", "SPIKE_CONFIRMED")] == 1
    assert tick(1.1303) == ""


def test_guard_resets_the_spike_reference_after_a_long_silence() -> None:
    clock = SimClock(T0)
    guard = _guard(clock, spike_reset_gap_s=600)
    assert guard.check_quote(quote(ts=T0, bid=1.1000)).accepted
    later = T0 + timedelta(hours=2)
    clock.set(later)
    assert guard.check_quote(quote(ts=later, bid=1.1400)).accepted


# --------------------------------------------------------------------------- guard: bars


def test_guard_bar_sanity() -> None:
    clock = SimClock(T0)
    guard = _guard(clock)
    assert guard.check_bar(bar(o=1.1, h=1.09, low=1.08, c=1.1)).reason == "OHLC_INCONSISTENT"
    assert guard.check_bar(bar(o=1.1, h=1.2, low=1.15, c=1.1)).reason == "OHLC_INCONSISTENT"
    assert guard.check_bar(bar(o=0.0, c=1.0)).reason == "NON_POSITIVE_PRICE"
    assert guard.check_bar(bar(volume=-1)).reason == "BAD_VOLUME"
    bad_span = Bar("EUR_USD", Timeframe.M5, T0 - timedelta(minutes=10), T0, 1.1, 1.1, 1.1, 1.1)
    assert guard.check_bar(bad_span).reason == "BAD_BAR_SPAN"
    assert guard.check_bar(bar()).verdict is Verdict.ACCEPT


def test_guard_refuses_a_closed_bar_from_the_future() -> None:
    """A 'closed' bar that has not closed yet is lookahead and must never be accepted."""
    clock = SimClock(T0)
    guard = _guard(clock)
    assert guard.check_bar(bar(close_ts=T0 + timedelta(minutes=5))).reason == "FUTURE_BAR"
    # The same bar reported as still forming is fine, and leaves no ordering state behind.
    assert guard.check_bar(bar(close_ts=T0 + timedelta(minutes=5), closed=False)).accepted
    clock.set(T0 + timedelta(minutes=5))
    assert guard.check_bar(bar(close_ts=T0 + timedelta(minutes=5))).accepted
    assert guard.check_bar(bar(close_ts=T0, closed=False)).reason == "STALE_FORMING_BAR"


def test_guard_duplicate_conflicting_and_out_of_order_bars() -> None:
    clock = SimClock(T0)
    guard = _guard(clock)
    assert guard.check_bar(bar(c=1.1005)).accepted
    assert guard.check_bar(bar(c=1.1005)).reason == "DUPLICATE_BAR"
    assert guard.check_bar(bar(c=1.1009)).reason == "CONFLICTING_BAR"
    assert guard.check_bar(bar(close_ts=T0 - timedelta(minutes=5))).reason == "OUT_OF_ORDER"


def test_guard_flags_late_bars_and_counts_gaps_only_in_market_hours() -> None:
    clock = SimClock(T0)
    guard = _guard(clock, max_bar_delay_ms=30_000)
    assert guard.check_bar(bar(close_ts=T0)).accepted
    clock.set(T0 + timedelta(minutes=6))
    late = guard.check_bar(bar(close_ts=T0 + timedelta(minutes=5)))
    assert late.verdict is Verdict.ACCEPT_LATE and late.reason == "LATE_BAR"

    clock.set(T0 + timedelta(minutes=30))
    gap = guard.check_bar(bar(close_ts=T0 + timedelta(minutes=30)))
    assert gap.verdict is Verdict.ACCEPT and gap.reason == "BAR_GAP" and gap.gap_bars == 4

    # Across the weekend nothing is missing: the market was closed.
    friday_close = datetime(2026, 3, 13, 21, 0, tzinfo=UTC)
    sunday_first = datetime(2026, 3, 15, 21, 5, tzinfo=UTC)
    weekend = _guard(SimClock(friday_close))
    assert weekend.check_bar(bar(close_ts=friday_close)).accepted
    clock2 = SimClock(sunday_first)
    weekend._clock = clock2
    result = weekend.check_bar(bar(close_ts=sunday_first))
    assert result.verdict is Verdict.ACCEPT and result.gap_bars == 0


def test_guard_rejects_bar_spikes() -> None:
    clock = SimClock(T0)
    guard = _guard(clock, bar_spike_min_pct=2.0)
    ts = T0
    for i in range(10):
        ts = T0 + timedelta(minutes=5 * i)
        clock.set(ts)
        assert guard.check_bar(bar(close_ts=ts, o=1.1, h=1.1005, low=1.0995, c=1.1)).accepted
    ts += timedelta(minutes=5)
    clock.set(ts)
    assert guard.check_bar(bar(close_ts=ts, o=1.1, h=1.16, low=1.1, c=1.15)).reason == "BAR_SPIKE"
    assert guard.check_bar(bar(close_ts=ts, o=1.1, h=1.1004, low=1.0996, c=1.1002)).accepted


# --------------------------------------------------------------------------- aggregator / history


def test_aggregator_emits_higher_timeframes_only_on_completion() -> None:
    agg = BarAggregator(Timeframe.M5, [Timeframe.H1, Timeframe.M15], _calendar())
    emitted: list[Bar] = []
    start = T0  # 09:00
    for i in range(12):
        close = start + timedelta(minutes=5 * (i + 1))
        price = 1.1 + 0.001 * i
        out = agg.on_base_bar(
            bar(close_ts=close, o=price, h=price + 0.0005, low=price - 0.0003, c=price + 0.0002)
        )
        if (i + 1) % 3 != 0:
            assert out == []
        emitted.extend(out)
    assert [(b.timeframe, b.close_ts.minute) for b in emitted] == [
        (Timeframe.M15, 15),
        (Timeframe.M15, 30),
        (Timeframe.M15, 45),
        (Timeframe.M15, 0),
        (Timeframe.H1, 0),
    ]
    hour = emitted[-1]
    assert hour.open_ts == start and hour.close_ts == start + timedelta(hours=1)
    assert hour.open == pytest.approx(1.1) and hour.close == pytest.approx(1.1 + 0.011 + 0.0002)
    assert hour.high == pytest.approx(1.1 + 0.011 + 0.0005) and hour.low == pytest.approx(1.1 - 0.0003)
    assert hour.volume == 1200.0 and not hour.partial and hour.is_closed


def test_aggregator_marks_buckets_with_gaps_as_partial() -> None:
    agg = BarAggregator(Timeframe.M5, [Timeframe.M15], _calendar())
    assert agg.on_base_bar(bar(close_ts=T0 + timedelta(minutes=5))) == []
    # The bucket's last two bars never arrive; the next bucket's first bar flushes it.
    out = agg.on_base_bar(bar(close_ts=T0 + timedelta(minutes=20)))
    assert len(out) == 1 and out[0].partial and out[0].close_ts == T0 + timedelta(minutes=15)
    # A bucket that completes but missed a bar in the middle is partial too.
    assert agg.on_base_bar(bar(close_ts=T0 + timedelta(minutes=30)))[0].partial


def test_aggregator_aligns_h4_and_d1_to_the_rollover() -> None:
    agg = BarAggregator(Timeframe.M5, [Timeframe.H4, Timeframe.D1], _calendar())
    rollover = datetime(2026, 3, 9, 21, 0, tzinfo=UTC)  # 17:00 New York
    assert agg.bucket_bounds(Timeframe.D1, T0) == (rollover, rollover + timedelta(days=1))
    assert agg.bucket_bounds(Timeframe.H4, T0) == (
        rollover + timedelta(hours=12),
        rollover + timedelta(hours=16),
    )
    with pytest.raises(ValueError):
        BarAggregator(Timeframe.M15, [Timeframe.M5], _calendar())


def test_bar_series_refuses_forming_and_unordered_bars() -> None:
    series = BarSeries("EUR_USD", Timeframe.M5, maxlen=3)
    for i in range(5):
        series.append(bar(close_ts=T0 + timedelta(minutes=5 * i), c=1.0 + i))
    assert len(series) == 3 and series.closes(2) == [4.0, 5.0] and series.closes(10) == [3.0, 4.0, 5.0]
    assert series.last is not None and series.last.close == 5.0
    with pytest.raises(DataIntegrityError):
        series.append(bar(close_ts=T0 + timedelta(minutes=30), closed=False))
    with pytest.raises(DataIntegrityError):
        series.append(bar(close_ts=T0))
    with pytest.raises(DataIntegrityError):
        series.append(bar(symbol="GBP_USD", close_ts=T0 + timedelta(hours=1)))


# --------------------------------------------------------------------------- synthetic / replay


def test_synthetic_market_is_deterministic_sane_and_skips_the_weekend(tmp_path: Path) -> None:
    start = datetime(2026, 3, 12, 0, 0, tzinfo=UTC)
    end = datetime(2026, 3, 17, 0, 0, tzinfo=UTC)

    def run(seed: int) -> list[Bar]:
        return list(SyntheticMarket(INSTRUMENTS, Timeframe.M5, _calendar(), seed=seed).bars(start, end))

    first, second, other = run(7), run(7), run(8)
    assert first == second and first != other
    cal = _calendar()
    assert all(cal.is_market_open(b.open_ts) for b in first)
    assert all(b.low <= min(b.open, b.close) <= max(b.open, b.close) <= b.high and b.low > 0 for b in first)
    assert {b.symbol for b in first} == set(INSTRUMENTS)
    # Ordered by time, then symbol.
    assert first == sorted(first, key=lambda b: (b.open_ts, b.symbol))

    eur = [b for b in first if b.symbol == "EUR_USD"]
    path = bar_file(tmp_path, "EUR_USD", Timeframe.M5)
    assert write_bars_csv(path, eur) == len(eur)
    assert load_bars_csv(path, "EUR_USD", Timeframe.M5) == eur


def test_merge_bars_orders_by_close_time_then_symbol() -> None:
    a = [bar(symbol="GBP_USD", close_ts=T0), bar(symbol="GBP_USD", close_ts=T0 + timedelta(minutes=5))]
    b = [bar(symbol="EUR_USD", close_ts=T0), bar(symbol="EUR_USD", close_ts=T0 + timedelta(minutes=10))]
    merged = [(x.symbol, x.close_ts.minute) for x in merge_bars({"GBP_USD": a, "EUR_USD": b})]
    assert merged == [("EUR_USD", 0), ("GBP_USD", 0), ("GBP_USD", 5), ("EUR_USD", 10)]


def test_load_bars_csv_reports_structural_errors(tmp_path: Path) -> None:
    path = tmp_path / "EUR_USD_M5.csv"
    path.write_text("timestamp,open,high,low\n2026-03-10T09:00:00Z,1,1,1\n")
    with pytest.raises(DataIntegrityError, match="missing columns"):
        load_bars_csv(path, "EUR_USD", Timeframe.M5)
    path.write_text("timestamp,open,high,low,close,volume\nnot-a-time,1,1,1,1,1\n")
    with pytest.raises(DataIntegrityError, match=":2:"):
        load_bars_csv(path, "EUR_USD", Timeframe.M5)
    with pytest.raises(DataIntegrityError, match="cannot read"):
        load_bars_csv(tmp_path / "missing.csv", "EUR_USD", Timeframe.M5)
