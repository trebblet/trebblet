"""Risk state machines: halts, correlation, strategy health, circuit breakers, exposure.

Every expected number is worked out by hand in the comment beside it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest

from tests.helpers import T0, bar, make_config
from tests.risk_factories import (
    BOOK,
    DEFAULT_QUOTES,
    RiskHarness,
    add_eur_gbp,
    add_gold,
    alternating,
    build_harness,
    closed_trade,
    dec,
    execute,
    feed_log_returns,
    paired,
)
from tradesys.config.schema import (
    BreakerConfig,
    CorrelationConfig,
    GuardedStageConfig,
    HealthConfig,
    StrategyBreakerConfig,
)
from tradesys.core.clock import SimClock
from tradesys.core.types import (
    Halt,
    HaltClear,
    HaltLevel,
    HaltScope,
    HealthState,
    OrderRole,
    Severity,
    Side,
    Timeframe,
)
from tradesys.data.sessions import TradingCalendar
from tradesys.risk.breakers import (
    BreakerEvent,
    BreakerMonitor,
    daily_loss_key,
    drawdown_key,
    guarded_key,
    strategy_key,
)
from tradesys.risk.correlation import CorrelationTracker
from tradesys.risk.exposure import PendingEntry, build_exposure
from tradesys.risk.halts import HaltRegistry
from tradesys.risk.health import HealthTransition, StrategyHealthMonitor, TradeSample, compute_metrics

CFG = make_config()
CALENDAR = TradingCalendar(CFG.sessions, CFG.system.rollover)
SYMBOLS = ("EUR_USD", "GBP_USD", "USD_JPY")
#: First instant of the trading day after T0's (17:00 New York, daylight time = 21:00 UTC).
NEXT_DAY = datetime(2026, 3, 10, 21, 0, tzinfo=UTC)


# =========================================================================== halts


def _registry() -> tuple[SimClock, HaltRegistry]:
    clock = SimClock(T0)
    return clock, HaltRegistry(clock)


def test_halt_set_returns_true_only_when_new_or_escalated() -> None:
    clock, reg = _registry()
    assert reg.set("k", HaltLevel.HALT_ENTRIES_TODAY, HaltScope.BOOK, BOOK, "first") is True
    clock.advance(60)
    assert reg.set("k", HaltLevel.HALT_ENTRIES_TODAY, HaltScope.BOOK, BOOK, "same level") is False
    assert reg.set("k", HaltLevel.HALT_NEW_ENTRIES, HaltScope.BOOK, BOOK, "lower level") is False
    halt = reg.get("k")
    assert halt is not None
    assert halt.level is HaltLevel.HALT_ENTRIES_TODAY and halt.reason == "first" and halt.since == T0

    assert reg.set("k", HaltLevel.EMERGENCY_HALT, HaltScope.BOOK, BOOK, "worse", source="ops") is True
    halt = reg.get("k")
    assert halt is not None
    assert halt.level is HaltLevel.EMERGENCY_HALT and halt.reason == "worse" and halt.source == "ops"
    assert halt.since == T0  # an escalation keeps the time the condition first appeared
    assert reg.set("other", HaltLevel.HALT_NEW_ENTRIES, HaltScope.GLOBAL, "", "independent key") is True
    assert [h.key for h in reg.active()] == ["k", "other"]


def test_halt_level_none_cannot_be_raised() -> None:
    _, reg = _registry()
    with pytest.raises(ValueError):
        reg.set("k", HaltLevel.NONE, HaltScope.GLOBAL, "", "nothing")
    assert reg.active() == []


def test_global_halt_has_no_target() -> None:
    _, reg = _registry()
    reg.set("g", HaltLevel.HALT_NEW_ENTRIES, HaltScope.GLOBAL, "paper", "kill switch")
    halt = reg.get("g")
    assert halt is not None and halt.target == "" and halt.clear is HaltClear.MANUAL


def _scoped() -> HaltRegistry:
    _, reg = _registry()
    reg.set("a-global", HaltLevel.HALT_NEW_ENTRIES, HaltScope.GLOBAL, "", "g")
    reg.set("b-book", HaltLevel.HALT_ENTRIES_TODAY, HaltScope.BOOK, "paper", "b")
    reg.set("c-strategy", HaltLevel.HALT_NEW_ENTRIES, HaltScope.STRATEGY, "trend", "s")
    reg.set("d-symbol", HaltLevel.EMERGENCY_HALT, HaltScope.SYMBOL, "EUR_USD", "y")
    reg.set("e-live", HaltLevel.FLATTEN_AND_HALT, HaltScope.BOOK, "live", "other book")
    return reg


def test_halt_scoping_selects_only_the_halts_that_apply() -> None:
    reg = _scoped()

    def keys(book: str, strategy_id: str | None = None, symbol: str | None = None) -> list[str]:
        return [h.key for h in reg.applicable(book, strategy_id, symbol)]

    assert keys("paper", "trend", "EUR_USD") == ["a-global", "b-book", "c-strategy", "d-symbol"]
    assert keys("paper", "meanrev", "EUR_USD") == ["a-global", "b-book", "d-symbol"]
    assert keys("paper", "trend", "GBP_USD") == ["a-global", "b-book", "c-strategy"]
    assert keys("paper") == ["a-global", "b-book"]  # no strategy / symbol given
    assert keys("live", "trend", "GBP_USD") == ["a-global", "c-strategy", "e-live"]
    assert keys("shadow", "other", "USD_JPY") == ["a-global"]


def test_blocking_returns_the_most_severe_applicable_halt() -> None:
    reg = _scoped()

    def blocking(book: str, strategy_id: str | None = None, symbol: str | None = None) -> str | None:
        halt = reg.blocking(book, strategy_id, symbol)
        return halt.key if halt is not None else None

    assert blocking("paper", "trend", "EUR_USD") == "d-symbol"  # EMERGENCY beats the rest
    assert blocking("paper", "trend", "GBP_USD") == "b-book"
    assert blocking("live", "meanrev", "GBP_USD") == "e-live"
    assert blocking("shadow", "meanrev", "GBP_USD") == "a-global"
    reg.clear("a-global")
    assert blocking("shadow", "meanrev", "GBP_USD") is None
    assert blocking("shadow", "trend", "GBP_USD") == "c-strategy"


def test_level_reports_global_and_book_halts_only() -> None:
    reg = _scoped()
    assert reg.level() is HaltLevel.HALT_NEW_ENTRIES  # the global one
    assert reg.level("paper") is HaltLevel.HALT_ENTRIES_TODAY
    assert reg.level("live") is HaltLevel.FLATTEN_AND_HALT
    assert reg.level("shadow") is HaltLevel.HALT_NEW_ENTRIES
    # The EMERGENCY symbol halt and the strategy halt never change a book's mode.
    reg.clear("a-global")
    reg.clear("b-book")
    assert reg.level("paper") is HaltLevel.NONE and reg.level() is HaltLevel.NONE


def test_clear_removes_one_halt_and_reports_it() -> None:
    reg = _scoped()
    cleared = reg.clear("b-book")
    assert cleared is not None and cleared.key == "b-book"
    assert reg.clear("b-book") is None
    assert not reg.is_set("b-book") and reg.is_set("a-global")


def _with_clear_policies() -> HaltRegistry:
    _, reg = _registry()
    level, day = HaltLevel.HALT_ENTRIES_TODAY, HaltClear.NEXT_TRADING_DAY
    reg.set("manual", level, HaltScope.GLOBAL, "", "operator", clear=HaltClear.MANUAL)
    reg.set(
        "condition",
        level,
        HaltScope.SYMBOL,
        "EUR_USD",
        "stale feed",
        clear=HaltClear.CONDITION,
        source="feed",
    )
    reg.set("day-paper", level, HaltScope.BOOK, "paper", "daily loss", clear=day)
    reg.set("day-live", level, HaltScope.BOOK, "live", "daily loss", clear=day)
    reg.set("day-strategy", level, HaltScope.STRATEGY, "trend", "guarded loss", clear=day)
    reg.set("day-global", level, HaltScope.GLOBAL, "", "calendar", clear=day)
    return reg


def test_clear_trading_day_drops_only_next_trading_day_halts() -> None:
    reg = _with_clear_policies()
    cleared = reg.clear_trading_day()
    assert sorted(h.key for h in cleared) == ["day-global", "day-live", "day-paper", "day-strategy"]
    assert [h.key for h in reg.active()] == ["condition", "manual"]
    assert reg.clear_trading_day() == []


def test_clear_trading_day_for_one_book_leaves_other_books_halted() -> None:
    reg = _with_clear_policies()
    cleared = reg.clear_trading_day("paper")
    assert "day-paper" in {h.key for h in cleared}
    assert reg.is_set("day-live")  # the live book has not rolled over yet
    assert reg.is_set("manual") and reg.is_set("condition")
    assert not reg.is_set("day-paper")


def test_clear_where_uses_the_predicate() -> None:
    reg = _with_clear_policies()
    cleared = reg.clear_where(lambda h: h.source == "feed")
    assert [h.key for h in cleared] == ["condition"]
    assert not reg.is_set("condition") and len(reg.active()) == 5


def test_halt_listeners_hear_raises_escalations_and_clears_but_not_noops() -> None:
    _, reg = _registry()
    seen: list[tuple[str, int, bool]] = []
    reg.subscribe(lambda halt, active: seen.append((halt.key, int(halt.level), active)))

    reg.set("k", HaltLevel.HALT_NEW_ENTRIES, HaltScope.GLOBAL, "", "r")
    reg.set("k", HaltLevel.HALT_NEW_ENTRIES, HaltScope.GLOBAL, "", "r")  # no-op
    reg.set("k", HaltLevel.EMERGENCY_HALT, HaltScope.GLOBAL, "", "r")
    reg.clear("k")
    reg.clear("k")  # nothing left to clear
    assert seen == [("k", 1, True), ("k", 3, True), ("k", 3, False)]


def test_halt_state_round_trip() -> None:
    clock, reg = _registry()
    reg.set(
        "a",
        HaltLevel.HALT_ENTRIES_TODAY,
        HaltScope.BOOK,
        "paper",
        "daily loss",
        HaltClear.NEXT_TRADING_DAY,
        "breakers",
    )
    clock.advance(1.25)
    reg.set(
        "b", HaltLevel.FLATTEN_AND_HALT, HaltScope.GLOBAL, "", "kill switch", HaltClear.MANUAL, "operator"
    )
    reg.set(
        "c", HaltLevel.HALT_NEW_ENTRIES, HaltScope.SYMBOL, "USD_JPY", "feed gap", HaltClear.CONDITION, "guard"
    )

    state = json.loads(json.dumps(reg.to_state()))  # must survive a JSON store
    _, restored = _registry()
    heard: list[Halt] = []
    restored.subscribe(lambda halt, _active: heard.append(halt))
    restored.load_state(state)

    assert restored.active() == reg.active()
    assert restored.to_state() == reg.to_state()
    assert heard == []  # restoring is not an alertable event
    b = restored.get("b")
    assert b is not None and b.since == T0 + timedelta(seconds=1.25)
    assert restored.blocking("paper", "trend", "USD_JPY") == reg.blocking("paper", "trend", "USD_JPY")
    # A restored halt is still "already raised": re-raising it stays a no-op.
    assert restored.set("a", HaltLevel.HALT_ENTRIES_TODAY, HaltScope.BOOK, "paper", "daily loss") is False


# =========================================================================== correlation


def _tracker(*, window: int = 20, min_obs: int = 4, **cfg: Any) -> CorrelationTracker:
    return CorrelationTracker(CorrelationConfig(window=window, min_obs=min_obs, **cfg), SYMBOLS)


def test_correlation_of_identical_opposite_and_orthogonal_series() -> None:
    tracker = _tracker()
    a = alternating(8)  # +s -s +s -s ...
    feed_log_returns(
        tracker,
        {"EUR_USD": a, "GBP_USD": a, "USD_JPY": [-x for x in a]},
        Timeframe.H1,
        T0,
    )
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(1.0)
    assert tracker.corr("EUR_USD", "USD_JPY") == pytest.approx(-1.0)
    assert tracker.corr("GBP_USD", "USD_JPY") == pytest.approx(-1.0)

    orthogonal = _tracker()
    # +s +s -s -s against +s -s +s -s: the products sum to zero, both means are zero.
    feed_log_returns(orthogonal, {"EUR_USD": a, "GBP_USD": paired(8)}, Timeframe.H1, T0)
    assert orthogonal.corr("EUR_USD", "GBP_USD") == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize(
    ("mix", "expected"),
    [
        (1.0, 1 / math.sqrt(2)),  # b = a + o: cov = var(a), var(b) = 2 var(a)
        (0.75, 0.8),  # b = a + 0.75 o: var(b) = 1.5625 var(a), sd 1.25
        (math.sqrt(3), 0.5),  # b = a + sqrt(3) o: var(b) = 4 var(a), sd 2
    ],
)
def test_correlation_of_a_known_mixture(mix: float, expected: float) -> None:
    tracker = _tracker()
    a, o = alternating(8), paired(8)
    b = [x + mix * y for x, y in zip(a, o, strict=True)]
    feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": b}, Timeframe.H1, T0)
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(expected)
    assert tracker.corr("GBP_USD", "EUR_USD") == tracker.corr("EUR_USD", "GBP_USD")  # symmetric


def test_correlation_of_a_symbol_with_itself_is_one_even_without_data() -> None:
    assert _tracker().corr("EUR_USD", "EUR_USD") == 1.0


def test_correlation_is_unknown_until_min_obs_common_returns_exist() -> None:
    tracker = _tracker(min_obs=6)
    a = alternating(5)
    last = feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": a}, Timeframe.H1, T0)
    assert tracker.corr("EUR_USD", "GBP_USD") is None  # five returns, six needed
    nxt = last + timedelta(hours=1)
    tracker.on_bar(bar("EUR_USD", nxt, o=100.0 * math.exp(-0.001), tf=Timeframe.H1))
    assert tracker.corr("EUR_USD", "GBP_USD") is None  # still only five in common
    tracker.on_bar(bar("GBP_USD", nxt, o=100.0 * math.exp(-0.001), tf=Timeframe.H1))
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(1.0)


def test_correlation_ignores_forming_bars_other_timeframes_and_unknown_symbols() -> None:
    tracker = _tracker(min_obs=4)
    a = alternating(4)
    last = feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": a}, Timeframe.H1, T0)
    before = tracker.corr("EUR_USD", "GBP_USD")
    assert before == pytest.approx(1.0)

    later = last + timedelta(hours=1)
    tracker.on_bar(bar("GBP_USD", later, o=250.0, tf=Timeframe.H1, closed=False))  # forming
    tracker.on_bar(bar("GBP_USD", later, o=250.0, tf=Timeframe.M15))  # wrong timeframe
    for hours in (1, 2):
        tracker.on_bar(bar("AUD_USD", last + timedelta(hours=hours), o=250.0, tf=Timeframe.H1))  # not tracked
    # EUR_USD does trade that hour.  Had either GBP_USD bar above been counted, the pair would now share
    # a fifth observation in which GBP_USD jumps 2.5-fold while EUR_USD stands still.
    tracker.on_bar(bar("EUR_USD", later, o=100.0, tf=Timeframe.H1))
    assert tracker.corr("EUR_USD", "GBP_USD") == before
    assert tracker.corr("EUR_USD", "AUD_USD") is None


def test_correlation_removes_each_series_own_mean() -> None:
    tracker = _tracker(min_obs=8)
    # Two drifting series, in units of 0.001.  Deviations from their means (2.5 and 12.5):
    #   a: -1.5 -0.5 +0.5 +1.5      b: -0.5 -1.5 +1.5 +0.5      (each pattern twice)
    # covariance 2 * (4 * 0.75) = 6, both variances 2 * 5 = 10 -> rho = 0.6
    a = [0.001, 0.002, 0.003, 0.004] * 2
    b = [0.012, 0.011, 0.014, 0.013] * 2
    feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": b}, Timeframe.H1, T0)
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(0.6)


def test_correlation_with_a_flat_series_is_unmeasurable() -> None:
    tracker = _tracker()
    flat = [0.0] * 8
    feed_log_returns(tracker, {"EUR_USD": flat, "GBP_USD": alternating(8), "USD_JPY": flat}, Timeframe.H1, T0)
    # No variance, no correlation: not a number, and not a division by zero either.
    assert tracker.corr("EUR_USD", "GBP_USD") is None
    assert tracker.corr("GBP_USD", "USD_JPY") is None
    assert tracker.corr("EUR_USD", "USD_JPY") is None
    assert tracker.mean_abs() is None and not tracker.is_stressed()
    assert tracker.corr_or_worst("EUR_USD", "GBP_USD", -1) == -1.0  # so the pair counts as the worst case


def test_correlation_does_not_depend_on_the_price_level() -> None:
    tracker = _tracker()
    a = alternating(8)
    # Returns are ratios: instruments quoted near 0.85 correlate exactly like ones quoted near 100.
    feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": [-x for x in a]}, Timeframe.H1, T0, start_price=0.85)
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(-1.0)


def test_non_positive_close_produces_no_return() -> None:
    tracker = _tracker(min_obs=4)
    a = alternating(4)
    last = feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": a}, Timeframe.H1, T0)
    hour = timedelta(hours=1)
    # A zero close cannot be turned into a log return, neither on its own bar nor on the next one.
    tracker.on_bar(bar("GBP_USD", last + hour, o=0.0, tf=Timeframe.H1))
    tracker.on_bar(bar("GBP_USD", last + 2 * hour, o=100.0, tf=Timeframe.H1))
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(1.0)


def test_correlation_window_forgets_old_observations() -> None:
    tracker = _tracker(window=10, min_obs=4)
    a = alternating(20)
    # Ten hours moving together, then ten hours moving against each other.
    b = a[:10] + [-x for x in a[10:]]
    feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": b}, Timeframe.H1, T0)
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(-1.0)


def test_correlation_is_recomputed_when_new_bars_arrive() -> None:
    tracker = _tracker(window=40, min_obs=4)
    a = alternating(8)
    last = feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": a}, Timeframe.H1, T0)
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(1.0)
    # Eight more hours of exact opposition: over all 16 returns the co-movement cancels out.
    eur, gbp = 100.0, 100.0
    ts = last
    for value in alternating(8):
        ts += timedelta(hours=1)
        eur *= math.exp(value)
        gbp *= math.exp(-value)
        tracker.on_bar(bar("EUR_USD", ts, o=eur, tf=Timeframe.H1))
        tracker.on_bar(bar("GBP_USD", ts, o=gbp, tf=Timeframe.H1))
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(0.0, abs=1e-9)


def test_unknown_pairs_are_treated_as_fully_stacking() -> None:
    tracker = _tracker()
    assert tracker.corr("EUR_USD", "GBP_USD") is None
    # Same direction (+1): assume +1.  Opposite directions (-1): assume -1, i.e. no hedge benefit:
    # in both cases rho * direction_a * direction_b = +1, the worst case for combined risk.
    assert tracker.corr_or_worst("EUR_USD", "GBP_USD", 1) == 1.0
    assert tracker.corr_or_worst("EUR_USD", "GBP_USD", -1) == -1.0
    assert tracker.corr_or_worst("EUR_USD", "GBP_USD", 0) == 1.0


def test_measured_pairs_are_used_as_measured() -> None:
    tracker = _tracker()
    a = alternating(8)
    feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": [-x for x in a]}, Timeframe.H1, T0)
    assert tracker.corr_or_worst("EUR_USD", "GBP_USD", 1) == pytest.approx(-1.0)
    assert tracker.corr_or_worst("EUR_USD", "GBP_USD", -1) == pytest.approx(-1.0)


def test_mean_abs_correlation_and_stress_detection() -> None:
    a, o = alternating(8), paired(8)
    calm = _tracker()
    assert calm.mean_abs() is None and not calm.is_stressed() and calm.stress_multiplier() == 1.0
    # |rho|: EUR/GBP 1, EUR/JPY 0, GBP/JPY 0 -> mean 1/3, below the 0.6 threshold.
    feed_log_returns(calm, {"EUR_USD": a, "GBP_USD": a, "USD_JPY": o}, Timeframe.H1, T0)
    assert calm.mean_abs() == pytest.approx(1 / 3)
    assert not calm.is_stressed() and calm.stress_multiplier() == 1.0
    assert set(calm.matrix()) == {"EUR_USD|GBP_USD", "EUR_USD|USD_JPY", "GBP_USD|USD_JPY"}

    # Everything moves as one (sign does not matter): mean |rho| = 1.
    shock = _tracker()
    feed_log_returns(shock, {"EUR_USD": a, "GBP_USD": [-x for x in a], "USD_JPY": a}, Timeframe.H1, T0)
    assert shock.mean_abs() == pytest.approx(1.0)
    assert shock.is_stressed() and shock.stress_multiplier() == 0.5

    # Only measurable pairs enter the mean.
    partial = _tracker()
    feed_log_returns(partial, {"EUR_USD": a, "GBP_USD": a}, Timeframe.H1, T0)
    assert partial.mean_abs() == pytest.approx(1.0)


def test_stress_is_never_reported_when_correlation_control_is_disabled() -> None:
    tracker = _tracker(enabled=False)
    a = alternating(8)
    feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": a, "USD_JPY": a}, Timeframe.H1, T0)
    assert tracker.mean_abs() == pytest.approx(1.0)
    assert not tracker.is_stressed() and tracker.stress_multiplier() == 1.0


def test_stress_threshold_and_multiplier_come_from_the_config() -> None:
    tracker = _tracker(stress_threshold=0.3, stress_multiplier=0.25)
    a, o = alternating(8), paired(8)
    feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": a, "USD_JPY": o}, Timeframe.H1, T0)
    # mean |rho| = 1/3 >= 0.3
    assert tracker.is_stressed() and tracker.stress_multiplier() == 0.25


def test_stress_threshold_is_inclusive() -> None:
    # Three identical series: every pairwise correlation is exactly 1, so the mean reaches a threshold
    # set at its maximum of 1.0 (a strict comparison could never trip there).
    tracker = _tracker(stress_threshold=1.0)
    a = alternating(8)
    feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": a, "USD_JPY": a}, Timeframe.H1, T0)
    assert tracker.mean_abs() == 1.0
    assert tracker.is_stressed()


def test_correlation_update_config_applies_new_window_and_min_obs() -> None:
    tracker = _tracker(window=20, min_obs=4)
    a = alternating(20)
    b = a[:10] + [-x for x in a[10:]]
    feed_log_returns(tracker, {"EUR_USD": a, "GBP_USD": b}, Timeframe.H1, T0)
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(0.0, abs=1e-9)
    tracker.update_config(CorrelationConfig(window=10, min_obs=4))
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(-1.0)  # only the last ten remain
    tracker.update_config(CorrelationConfig(window=10, min_obs=10))
    assert tracker.corr("EUR_USD", "GBP_USD") == pytest.approx(-1.0)
    tracker.update_config(CorrelationConfig(window=12, min_obs=11))
    assert tracker.corr("EUR_USD", "GBP_USD") is None  # ten observations, eleven required


# =========================================================================== health


def _health(**overrides: Any) -> tuple[SimClock, StrategyHealthMonitor]:
    params: dict[str, Any] = {"window_trades": 10, "min_trades": 4, "probation_trades": 3}
    params.update(overrides)
    clock = SimClock(T0)
    return clock, StrategyHealthMonitor(HealthConfig(**params), clock, lambda _symbol: 0.5)


def _feed(monitor: StrategyHealthMonitor, pnls: list[int], **kwargs: Any) -> list[HealthTransition | None]:
    return [monitor.on_trade(closed_trade(p, **kwargs)) for p in pnls]


def test_health_metrics_by_hand() -> None:
    def sample(pnl: float, r: float, slip: float, latency: float) -> TradeSample:
        return TradeSample(T0, pnl, r, slip, 0.5, latency)

    metrics = compute_metrics(
        [
            sample(300.0, 1.5, 1.0, 1.0),
            sample(-100.0, -0.5, -2.0, 2.0),
            sample(100.0, 0.5, 0.5, 3.0),
            sample(-200.0, -1.0, 0.5, 10.0),
        ]
    )
    assert metrics is not None
    assert metrics.trades == 4
    assert metrics.expectancy_r == pytest.approx(0.125)  # (1.5 - 0.5 + 0.5 - 1.0) / 4
    assert metrics.win_rate == 0.5
    assert metrics.payoff_ratio == pytest.approx(200 / 150)  # avg win 200, avg loss 150
    assert metrics.profit_factor == pytest.approx(400 / 300)
    # Favourable slippage counts as zero: (1.0 + 0 + 0.5 + 0.5) / 4 = 0.5 pips vs 0.5 expected.
    assert metrics.slippage_ratio == pytest.approx(1.0)
    assert metrics.median_latency_s == 2.5
    assert compute_metrics([]) is None


def test_health_metrics_without_losses_and_with_a_zero_slippage_model() -> None:
    metrics = compute_metrics(
        [TradeSample(T0, 50.0, 0.5, 0.5, 0.0, 1.0), TradeSample(T0, 0.0, 0.0, 0.5, 0.0, 1.0)]
    )
    assert metrics is not None
    assert metrics.profit_factor == math.inf and metrics.payoff_ratio == math.inf
    assert metrics.win_rate == 0.5  # a scratch trade is not a win
    # The model is floored at 0.1 pips so a zero expectation cannot divide by zero: 0.5 / 0.1.
    assert metrics.slippage_ratio == pytest.approx(5.0)


def test_health_metrics_count_every_win_and_loss_however_small_but_not_a_scratch() -> None:
    def sample(pnl: float) -> TradeSample:
        return TradeSample(T0, pnl, pnl, 0.0, 0.5, 1.0)  # one unit risked: the R multiple equals the PnL

    metrics = compute_metrics([sample(0.5), sample(-0.25), sample(0.0), sample(0.25)])
    assert metrics is not None
    # Two winners (0.50 + 0.25 = 0.75) and one loser (0.25); the scratch trade is neither.
    assert metrics.win_rate == 0.5
    assert metrics.payoff_ratio == pytest.approx(1.5)  # average win 0.375 / average loss 0.25
    assert metrics.profit_factor == pytest.approx(3.0)  # 0.75 / 0.25
    assert metrics.expectancy_r == pytest.approx(0.125)  # (0.5 - 0.25 + 0 + 0.25) / 4


def test_health_metrics_of_a_window_without_winners() -> None:
    metrics = compute_metrics(
        [TradeSample(T0, -40.0, -0.4, 0.0, 0.5, 1.0), TradeSample(T0, -60.0, -0.6, 0.0, 0.5, 1.0)]
    )
    assert metrics is not None
    assert metrics.win_rate == 0.0
    assert metrics.payoff_ratio == 0.0 and metrics.profit_factor == 0.0  # nothing won, 100 lost
    assert metrics.expectancy_r == pytest.approx(-0.5)


def test_health_steps_down_from_healthy_to_degraded_to_quarantined() -> None:
    _, monitor = _health()
    # Every trade risks 100, so pnl / 100 is its R multiple.
    assert _feed(monitor, [100, 100, -100]) == [None, None, None]  # fewer than min_trades: not graded
    assert _feed(monitor, [100, -100]) == [None, None]  # 5 trades: +0.2R, PF 300/200 = 1.5
    assert monitor.state("trend") is HealthState.HEALTHY and monitor.multiplier("trend") == 1.0

    # 6 trades: 3 wins, 3 losses -> expectancy exactly 0R (<= 0), PF exactly 1.0 (<= 1.0).
    (moved,) = _feed(monitor, [-100])
    assert moved is not None
    assert (moved.old, moved.new) == (HealthState.HEALTHY, HealthState.DEGRADED)
    assert monitor.state("trend") is HealthState.DEGRADED and monitor.multiplier("trend") == 0.5
    assert any("expectancy" in r for r in monitor.reasons("trend"))
    assert any("profit factor" in r for r in monitor.reasons("trend"))

    # 7 trades: -1/7 = -0.143R (> -0.20), PF 300/400 = 0.75 (> 0.70): still only degraded.
    assert _feed(monitor, [-100]) == [None]
    assert monitor.state("trend") is HealthState.DEGRADED

    # 8 trades: -2/8 = -0.25R (<= -0.20), PF 300/500 = 0.60 (<= 0.70): quarantined.
    (moved,) = _feed(monitor, [-100])
    assert moved is not None
    assert (moved.old, moved.new) == (HealthState.DEGRADED, HealthState.QUARANTINED)
    assert moved.metrics.expectancy_r == pytest.approx(-0.25)
    assert moved.metrics.profit_factor == pytest.approx(0.6)
    assert monitor.state("trend") is HealthState.QUARANTINED and monitor.multiplier("trend") == 0.0
    # Other strategies are unaffected.
    assert monitor.state("meanrev") is HealthState.HEALTHY and monitor.multiplier("meanrev") == 1.0


def test_health_can_jump_straight_to_quarantine() -> None:
    _, monitor = _health()
    moves = _feed(monitor, [-100, -100, -100, -100])
    assert moves[:3] == [None, None, None]
    assert moves[3] is not None and moves[3].new is HealthState.QUARANTINED


def test_quarantine_expectancy_threshold_is_inclusive() -> None:
    # Two 1R winners on 300 risked and three 1R losers on 100 risked:
    #   expectancy (+1 +1 -1 -1 -1) / 5 = -0.2R exactly; profit factor 600 / 300 = 2 (no complaint there).
    _, at_the_line = _health(min_trades=5)
    for pnl, risk in ((300, 300), (300, 300), (-100, 100), (-100, 100), (-100, 100)):
        at_the_line.on_trade(closed_trade(pnl, initial_risk=risk))
    assert at_the_line.state("trend") is HealthState.QUARANTINED
    reasons = at_the_line.reasons("trend")
    assert any("expectancy" in r for r in reasons) and not any("profit factor" in r for r in reasons)

    # The last loser risked 101 instead: -100 / 101 = -0.990R -> expectancy -0.198R, above the line.
    _, above_the_line = _health(min_trades=5)
    for pnl, risk in ((300, 300), (300, 300), (-100, 100), (-100, 100), (-100, 101)):
        above_the_line.on_trade(closed_trade(pnl, initial_risk=risk))
    assert above_the_line.state("trend") is HealthState.DEGRADED  # still negative: half size


def test_quarantine_profit_factor_threshold_is_inclusive() -> None:
    # Winners +35 on 10 risked (+3.5R), losers -50 on 500 risked (-0.1R):
    #   profit factor 70 / 100 = 0.7 exactly; expectancy (3.5 + 3.5 - 0.1 - 0.1) / 4 = +1.7R.
    _, at_the_line = _health()
    for pnl, risk in ((35, 10), (35, 10), (-50, 500), (-50, 500)):
        at_the_line.on_trade(closed_trade(pnl, initial_risk=risk))
    assert at_the_line.state("trend") is HealthState.QUARANTINED
    reasons = at_the_line.reasons("trend")
    assert any("profit factor" in r for r in reasons) and not any("expectancy" in r for r in reasons)

    # One cent more won: 70.01 / 100 = 0.7001 -> only degraded (still below 1.0).
    _, above_the_line = _health()
    for pnl, risk in (("35.01", 10), (35, 10), (-50, 500), (-50, 500)):
        above_the_line.on_trade(closed_trade(pnl, initial_risk=risk))
    assert above_the_line.state("trend") is HealthState.DEGRADED


def test_degraded_strategy_recovers_when_its_window_improves() -> None:
    _, monitor = _health()
    _feed(monitor, [100, -100, 100, -100])  # 0R, PF 1.0
    assert monitor.state("trend") is HealthState.DEGRADED
    (moved,) = _feed(monitor, [100])  # +0.2R, PF 1.5
    assert moved is not None and moved.new is HealthState.HEALTHY
    assert monitor.multiplier("trend") == 1.0 and monitor.reasons("trend") == ()


def test_health_judges_only_the_rolling_window() -> None:
    _, monitor = _health(window_trades=5, min_trades=4)
    _feed(monitor, [-100, -100, 100, 100, 100])  # window: 2 losses, 3 wins -> +0.2R, PF 1.5
    assert monitor.state("trend") is HealthState.HEALTHY
    # Two more wins push both losses out of the five-trade window.
    _feed(monitor, [100, 100])
    metrics = monitor.metrics("trend")
    assert metrics is not None
    assert metrics.trades == 5 and metrics.win_rate == 1.0 and metrics.expectancy_r == pytest.approx(1.0)


def test_slippage_degrades_and_quarantines_a_profitable_strategy() -> None:
    # Expected slippage is 0.5 pips: 1.0 pips realised is 2x the model, 2.0 pips is 4x.
    _, degraded = _health()
    _feed(degraded, [100, 100, 100, 100], slippage_pips=1.0)
    assert degraded.state("trend") is HealthState.DEGRADED
    assert any("slippage" in r for r in degraded.reasons("trend"))

    _, fine = _health()
    _feed(fine, [100, 100, 100, 100], slippage_pips=0.99)
    assert fine.state("trend") is HealthState.HEALTHY

    _, quarantined = _health()
    _feed(quarantined, [100, 100, 100, 100], slippage_pips=2.0)
    assert quarantined.state("trend") is HealthState.QUARANTINED
    assert quarantined.recent_slippage_pips("trend") == pytest.approx(2.0)
    assert quarantined.recent_slippage_pips("meanrev") is None


def test_recent_slippage_is_the_window_mean_with_favourable_fills_counted_as_zero() -> None:
    _, monitor = _health()
    assert monitor.recent_slippage_pips("trend") is None  # no trades yet
    for slip in (2.0, -1.0, 0.5):
        _feed(monitor, [100], slippage_pips=slip)
    # (2.0 + 0 + 0.5) / 3: the fill that came in a pip better than expected does not offset the others.
    assert monitor.recent_slippage_pips("trend") == pytest.approx(2.5 / 3)


def test_slow_fills_degrade_a_strategy() -> None:
    _, at_limit = _health()
    _feed(at_limit, [100, 100, 100, 100], signal_to_fill_s=15.0)  # not above the 15 s limit
    assert at_limit.state("trend") is HealthState.HEALTHY

    _, slow = _health()
    _feed(slow, [100, 100, 100, 100], signal_to_fill_s=15.5)
    assert slow.state("trend") is HealthState.DEGRADED
    assert any("signal-to-fill" in r for r in slow.reasons("trend"))


def test_quarantine_is_not_lifted_by_trades_that_close_afterwards() -> None:
    _, monitor = _health()
    _feed(monitor, [-100, -100, -100, -100])
    assert monitor.state("trend") is HealthState.QUARANTINED
    assert _feed(monitor, [500, 500, 500, 500, 500, 500]) == [None] * 6
    assert monitor.state("trend") is HealthState.QUARANTINED and monitor.multiplier("trend") == 0.0


def test_reinstated_strategy_passes_probation_on_fresh_trades() -> None:
    _, monitor = _health()
    _feed(monitor, [-100, -100, -100, -100])
    moved = monitor.reinstate("trend")
    assert moved is not None and (moved.old, moved.new) == (HealthState.QUARANTINED, HealthState.PROBATION)
    assert monitor.state("trend") is HealthState.PROBATION and monitor.multiplier("trend") == 0.25

    assert _feed(monitor, [100, -50]) == [None, None]  # two of three probation trades
    assert monitor.state("trend") is HealthState.PROBATION
    (passed,) = _feed(monitor, [100])  # probation record: +0.5R, PF 200/50 = 4
    assert passed is not None
    assert (passed.old, passed.new) == (HealthState.PROBATION, HealthState.HEALTHY)
    assert passed.reasons == ("probation passed",)
    assert monitor.multiplier("trend") == 1.0
    # The four pre-quarantine losers are forgotten: the strategy is judged on its fresh record.
    metrics = monitor.metrics("trend")
    assert metrics is not None and metrics.trades == 3 and metrics.expectancy_r == pytest.approx(0.5)


def test_failed_probation_returns_to_quarantine() -> None:
    _, monitor = _health()
    _feed(monitor, [-100, -100, -100, -100])
    monitor.reinstate("trend")
    moves = _feed(monitor, [100, -100, -100])  # -0.33R, PF 0.5
    assert moves[:2] == [None, None]
    failed = moves[2]
    assert failed is not None
    assert (failed.old, failed.new) == (HealthState.PROBATION, HealthState.QUARANTINED)
    assert failed.reasons[0] == "probation failed"
    assert monitor.multiplier("trend") == 0.0
    # A second probation starts from scratch: the failed attempt's trades are not reused.
    monitor.reinstate("trend")
    assert _feed(monitor, [100, 100]) == [None, None]
    assert monitor.state("trend") is HealthState.PROBATION


def test_automatic_probation_after_the_configured_quarantine_time() -> None:
    clock, monitor = _health(auto_probation_after_hours=24)
    _feed(monitor, [-100, -100, -100, -100])
    assert monitor.tick() == []
    clock.advance(24 * 3600 - 1)
    assert monitor.tick() == []
    clock.advance(1)
    (moved,) = monitor.tick()
    assert (moved.strategy_id, moved.old, moved.new) == (
        "trend",
        HealthState.QUARANTINED,
        HealthState.PROBATION,
    )
    assert monitor.multiplier("trend") == 0.25
    assert monitor.tick() == []  # already moved


def test_quarantine_is_manual_only_without_auto_probation() -> None:
    clock, monitor = _health()  # auto_probation_after_hours defaults to None
    _feed(monitor, [-100, -100, -100, -100])
    clock.advance(30 * 24 * 3600)
    assert monitor.tick() == []
    assert monitor.state("trend") is HealthState.QUARANTINED


def test_automatic_probation_only_touches_quarantined_strategies() -> None:
    clock, monitor = _health(auto_probation_after_hours=24)
    _feed(monitor, [100, -100, 100, -100])  # 0R, PF 1.0 -> DEGRADED
    _feed(monitor, [100, -100, 100, -100, 100], strategy_id="meanrev")  # degraded, then healthy again
    assert monitor.state("trend") is HealthState.DEGRADED
    assert monitor.state("meanrev") is HealthState.HEALTHY
    clock.advance(25 * 3600)
    assert monitor.tick() == []
    assert monitor.state("trend") is HealthState.DEGRADED and monitor.multiplier("trend") == 0.5
    assert monitor.state("meanrev") is HealthState.HEALTHY and monitor.multiplier("meanrev") == 1.0


def test_operator_reset_restores_full_size_and_clears_the_record() -> None:
    _, monitor = _health()
    _feed(monitor, [-100, -100, -100, -100])
    moved = monitor.reinstate("trend", probation=False)
    assert moved is not None and moved.new is HealthState.HEALTHY
    assert monitor.multiplier("trend") == 1.0 and monitor.metrics("trend") is None
    assert monitor.reinstate("trend") is None  # nothing to reinstate when healthy


def test_manual_quarantine_and_its_reasons() -> None:
    _, monitor = _health()
    moved = monitor.quarantine("trend", "operator: suspicious fills")
    assert moved is not None and (moved.old, moved.new) == (HealthState.HEALTHY, HealthState.QUARANTINED)
    assert monitor.reasons("trend") == ("operator: suspicious fills",)
    assert monitor.quarantine("trend", "again") is None  # no second transition
    assert monitor.multiplier("trend") == 0.0


def test_disabled_health_monitor_never_restricts() -> None:
    _, monitor = _health(enabled=False)
    assert _feed(monitor, [-100] * 8) == [None] * 8
    assert monitor.state("trend") is HealthState.HEALTHY and monitor.multiplier("trend") == 1.0
    assert monitor.tick() == []


def test_health_state_round_trip() -> None:
    clock, monitor = _health(auto_probation_after_hours=24)
    _feed(monitor, [-100, -100, -100, -100], slippage_pips=0.7, signal_to_fill_s=2.5)
    clock.advance(3600)
    monitor.reinstate("trend")
    _feed(monitor, [100], closed_ts=T0 + timedelta(minutes=90))  # one probation trade so far
    _feed(monitor, [100, -100, 100, -100], strategy_id="meanrev")  # DEGRADED

    state = json.loads(json.dumps(monitor.to_state()))
    _, restored = _health(auto_probation_after_hours=24)
    restored.load_state(state)

    assert restored.to_state() == monitor.to_state()
    for sid in ("trend", "meanrev"):
        assert restored.state(sid) is monitor.state(sid)
        assert restored.multiplier(sid) == monitor.multiplier(sid)
        assert restored.reasons(sid) == monitor.reasons(sid)
        assert restored.metrics(sid) == monitor.metrics(sid)
    assert restored.state("trend") is HealthState.PROBATION
    assert restored.state("meanrev") is HealthState.DEGRADED

    # Both continue identically: two more winners complete the three-trade probation.
    for m in (monitor, restored):
        assert _feed(m, [100]) == [None]
        (passed,) = _feed(m, [100])
        assert passed is not None and passed.new is HealthState.HEALTHY


# =========================================================================== breakers


def _breakers(
    *, guarded: GuardedStageConfig | None = None, **cfg: Any
) -> tuple[HaltRegistry, BreakerMonitor]:
    halts = HaltRegistry(SimClock(T0))
    monitor = BreakerMonitor(BOOK, BreakerConfig(**cfg), guarded or GuardedStageConfig(), halts, CALENDAR)
    return halts, monitor


def _kinds(events: Sequence[BreakerEvent]) -> list[str]:
    return [e.kind for e in events]


def test_first_equity_observation_sets_the_baselines() -> None:
    halts, monitor = _breakers()
    assert monitor.daily_pnl(123.0) == 0.0 and monitor.drawdown_pct(50.0) == 0.0  # nothing observed yet
    assert monitor.on_equity(100_000.0, T0) == []
    assert monitor.trading_day == date(2026, 3, 10)
    assert monitor.day_start_equity == 100_000.0 and monitor.peak_equity == 100_000.0
    assert monitor.daily_pnl(99_500.0) == -500.0
    assert monitor.drawdown_pct(99_000.0) == pytest.approx(1.0)
    assert monitor.drawdown_pct(101_000.0) == 0.0
    assert halts.active() == []


def test_fresh_monitor_starts_from_zero() -> None:
    _, monitor = _breakers()
    assert monitor.to_state() == {
        "trading_day": None,
        "day_start_equity": 0.0,
        "day_low_equity": 0.0,
        "peak_equity": 0.0,
        "strategies": {},
    }
    assert monitor.strategy_stats("trend") == {
        "realized": 0.0,
        "peak": 0.0,
        "consecutive_losses": 0.0,
        "day_realized": 0.0,
        "trades_today": 0.0,
        "wins_today": 0.0,
    }


def test_unfunded_book_raises_no_alarms() -> None:
    halts, monitor = _breakers()
    # Nothing in the account: every percentage limit is zero, which must read as "nothing to lose yet",
    # not as "already breached" -- and the drawdown percentage must not divide by a zero peak.
    assert monitor.on_equity(0.0, T0, {"trend": 0.0}, {"trend": 0.0}) == []
    assert monitor.drawdown_pct(0.0) == 0.0
    assert monitor.on_trade_closed(closed_trade(0), equity=0.0, guarded=True) == []
    assert halts.active() == []


def test_limits_below_one_unit_of_account_currency_still_trip() -> None:
    # An account kept in a high-priced unit (say 40 BTC) has limits that are fractions of one unit.
    halts, monitor = _breakers()
    monitor.on_equity(40.0, T0)  # daily limit: 2% of 40 = 0.8
    assert monitor.on_equity(39.25, T0) == []
    assert _kinds(monitor.on_equity(39.0, T0)) == ["DAILY_LOSS"]

    # Strategy bucket 4.0 -> drawdown limit 20% = 0.8.
    halts, monitor = _breakers()
    assert monitor.on_equity(40.0, T0, {"trend": -0.75}, {"trend": 4.0}) == []
    assert _kinds(monitor.on_equity(40.0, T0, {"trend": -1.0}, {"trend": 4.0})) == ["STRATEGY_DRAWDOWN"]

    # Guarded cap: 0.25% of 300 = 0.75.
    halts, monitor = _breakers()
    assert monitor.on_trade_closed(closed_trade("-0.5"), equity=300.0, guarded=True) == []
    events = monitor.on_trade_closed(closed_trade("-0.5"), equity=300.0, guarded=True)
    assert _kinds(events) == ["GUARDED_DAILY_LOSS"]
    assert halts.is_set(guarded_key("trend"))

    # Drawdown is a percentage of the peak: 0.9 units falling to 0.8 is an 11.1% drawdown.
    halts, monitor = _breakers()
    monitor.on_equity(0.9, T0)
    assert "MAX_DRAWDOWN" in _kinds(monitor.on_equity(0.8, T0))
    assert monitor.drawdown_pct(0.8) == pytest.approx(100 / 9)


def test_daily_loss_trips_exactly_at_the_limit() -> None:
    halts, monitor = _breakers()  # 2% of the day's starting equity
    monitor.on_equity(100_000.0, T0)
    # Limit: 2% of 100,000 = 2,000.  One cent short of it is not a breach.
    assert monitor.on_equity(98_000.01, T0) == []
    assert halts.active() == []

    (event,) = monitor.on_equity(98_000.0, T0)
    assert event.kind == "DAILY_LOSS" and event.book == BOOK
    assert event.severity is Severity.ERROR and event.flatten is False
    assert event.detail == {"loss": 2_000.0, "limit": 2_000.0, "equity": 98_000.0}
    halt = halts.get(daily_loss_key(BOOK))
    assert halt is not None
    assert halt.level is HaltLevel.HALT_ENTRIES_TODAY
    assert (halt.scope, halt.target) == (HaltScope.BOOK, BOOK)
    assert halt.clear is HaltClear.NEXT_TRADING_DAY
    assert halts.blocking(BOOK, "trend", "EUR_USD") is halt
    assert halts.blocking("live", "trend", "EUR_USD") is None  # other books keep trading

    # Further losses do not re-alert, and a recovery does not lift the halt.
    assert monitor.on_equity(97_000.0, T0) == []
    assert monitor.on_equity(99_999.0, T0) == []
    assert halts.is_set(daily_loss_key(BOOK))


def test_daily_loss_trips_exactly_at_a_limit_that_is_not_binary_round() -> None:
    _, monitor = _breakers(daily_loss_pct=2.2)
    monitor.on_equity(100_000.0, T0)
    # 2.2% of 100,000 is exactly 2,200.
    assert _kinds(monitor.on_equity(97_800.0, T0)) == ["DAILY_LOSS"]


def test_daily_loss_one_cent_past_a_limit_that_is_not_binary_round_trips() -> None:
    _, monitor = _breakers(daily_loss_pct=2.2)
    monitor.on_equity(100_000.0, T0)
    assert _kinds(monitor.on_equity(97_799.99, T0)) == ["DAILY_LOSS"]


def test_daily_loss_event_can_request_a_flatten() -> None:
    halts, monitor = _breakers(flatten_on_daily_loss=True)
    monitor.on_equity(100_000.0, T0)
    (event,) = monitor.on_equity(97_500.0, T0)
    assert event.kind == "DAILY_LOSS" and event.flatten is True
    halt = halts.get(daily_loss_key(BOOK))
    assert halt is not None and halt.level is HaltLevel.HALT_ENTRIES_TODAY


def test_daily_loss_amount_caps_the_percentage_limit() -> None:
    # min(2% of 100,000 = 2,000, 500) = 500
    _, tight = _breakers(daily_loss_amount=500.0)
    tight.on_equity(100_000.0, T0)
    assert tight.on_equity(99_500.01, T0) == []
    assert _kinds(tight.on_equity(99_500.0, T0)) == ["DAILY_LOSS"]

    # An amount above the percentage limit changes nothing: min(2,000, 5,000) = 2,000.
    _, loose = _breakers(daily_loss_amount=5_000.0)
    loose.on_equity(100_000.0, T0)
    assert loose.on_equity(98_000.01, T0) == []
    assert _kinds(loose.on_equity(98_000.0, T0)) == ["DAILY_LOSS"]


def test_daily_loss_is_measured_from_the_day_start_not_the_intraday_high() -> None:
    _, monitor = _breakers()
    monitor.on_equity(100_000.0, T0)
    monitor.on_equity(103_000.0, T0)
    assert monitor.on_equity(100_500.0, T0) == []  # 2,500 off the high but still up on the day
    assert monitor.daily_pnl(100_500.0) == 500.0
    assert _kinds(monitor.on_equity(98_000.0, T0)) == ["DAILY_LOSS"]


def test_day_rollover_resets_the_baseline_and_clears_the_daily_halt() -> None:
    halts, monitor = _breakers()
    monitor.on_equity(100_000.0, T0)
    monitor.on_equity(97_000.0, T0)
    assert halts.is_set(daily_loss_key(BOOK))
    # Still the same trading day one minute before 17:00 New York.
    assert monitor.on_equity(97_000.0, NEXT_DAY - timedelta(minutes=1)) == []
    assert monitor.trading_day == date(2026, 3, 10)

    (event,) = monitor.on_equity(97_000.0, NEXT_DAY)
    assert event.kind == "DAY_ROLLOVER" and event.severity is Severity.INFO and event.flatten is False
    assert event.detail == {
        "day_start_equity": 100_000.0,
        "day_end_equity": 97_000.0,
        "day_pnl": -3_000.0,
        "day_low_equity": 97_000.0,
        "peak_equity": 100_000.0,
    }
    assert monitor.trading_day == date(2026, 3, 11)
    assert monitor.day_start_equity == 97_000.0 and monitor.day_low_equity == 97_000.0
    assert monitor.peak_equity == 100_000.0  # the high-water mark is not a daily quantity
    assert not halts.is_set(daily_loss_key(BOOK))
    assert halts.blocking(BOOK, "trend", "EUR_USD") is None

    # The new day's limit is 2% of 97,000 = 1,940.
    assert monitor.on_equity(95_060.01, NEXT_DAY) == []
    assert _kinds(monitor.on_equity(95_060.0, NEXT_DAY)) == ["DAILY_LOSS"]


def test_day_rollover_keeps_manual_condition_and_other_books_halts() -> None:
    halts, monitor = _breakers()
    level = HaltLevel.HALT_ENTRIES_TODAY
    halts.set("operator", level, HaltScope.GLOBAL, "", "manual", clear=HaltClear.MANUAL)
    halts.set("feed", level, HaltScope.SYMBOL, "EUR_USD", "stale", clear=HaltClear.CONDITION)
    halts.set(daily_loss_key("live"), level, HaltScope.BOOK, "live", "loss", clear=HaltClear.NEXT_TRADING_DAY)
    halts.set(
        guarded_key("trend"), level, HaltScope.STRATEGY, "trend", "guarded", clear=HaltClear.NEXT_TRADING_DAY
    )
    monitor.on_equity(100_000.0, T0)
    assert _kinds(monitor.on_equity(100_000.0, NEXT_DAY)) == ["DAY_ROLLOVER"]
    assert sorted(h.key for h in halts.active()) == [daily_loss_key("live"), "feed", "operator"]


def test_max_drawdown_trips_exactly_at_the_limit_and_flattens_by_default() -> None:
    halts, monitor = _breakers()  # 10% from the peak, flatten_on_max_drawdown defaults to True
    monitor.on_equity(100_000.0, T0)
    monitor.on_equity(110_000.0, T0)  # new high-water mark
    # 10% of 110,000 = 11,000 -> the line is 99,000 (only 1% below the day start: no daily halt).
    assert monitor.on_equity(99_000.01, T0) == []
    (event,) = monitor.on_equity(99_000.0, T0)
    assert event.kind == "MAX_DRAWDOWN" and event.severity is Severity.CRITICAL and event.flatten is True
    assert event.detail == {"drawdown_pct": pytest.approx(10.0), "peak_equity": 110_000.0, "equity": 99_000.0}
    halt = halts.get(drawdown_key(BOOK))
    assert halt is not None
    assert halt.level is HaltLevel.FLATTEN_AND_HALT
    assert (halt.scope, halt.target, halt.clear) == (HaltScope.BOOK, BOOK, HaltClear.MANUAL)
    assert halts.level(BOOK) is HaltLevel.FLATTEN_AND_HALT
    assert halts.level("live") is HaltLevel.NONE

    assert monitor.on_equity(98_500.0, T0) == []  # no repeat alert
    # A new trading day does not forgive a drawdown.
    assert _kinds(monitor.on_equity(98_500.0, NEXT_DAY)) == ["DAY_ROLLOVER"]
    assert halts.is_set(drawdown_key(BOOK))


def test_max_drawdown_without_flatten_raises_an_emergency_halt() -> None:
    halts, monitor = _breakers(flatten_on_max_drawdown=False, daily_loss_pct=9.0)
    monitor.on_equity(100_000.0, T0)
    (event,) = monitor.on_equity(90_000.0, T0)[-1:]
    assert event.kind == "MAX_DRAWDOWN" and event.flatten is False
    halt = halts.get(drawdown_key(BOOK))
    assert halt is not None and halt.level is HaltLevel.EMERGENCY_HALT and halt.clear is HaltClear.MANUAL
    assert halts.level(BOOK) is HaltLevel.EMERGENCY_HALT


def test_daily_loss_and_drawdown_can_trip_on_the_same_update() -> None:
    halts, monitor = _breakers()
    monitor.on_equity(100_000.0, T0)
    assert _kinds(monitor.on_equity(89_000.0, T0)) == ["DAILY_LOSS", "MAX_DRAWDOWN"]
    blocking = halts.blocking(BOOK)
    assert blocking is not None and blocking.key == drawdown_key(BOOK)  # the more severe one


def test_drawdown_halt_needs_a_manual_clear_and_a_reset_of_the_high_water_mark() -> None:
    halts, monitor = _breakers()
    monitor.on_equity(100_000.0, T0)
    monitor.on_equity(90_000.0, T0)
    assert halts.is_set(drawdown_key(BOOK))

    # Clearing the halt alone is not enough: the drawdown is still there.
    halts.clear(drawdown_key(BOOK))
    assert "MAX_DRAWDOWN" in _kinds(monitor.on_equity(90_000.0, T0))

    halts.clear(drawdown_key(BOOK))
    monitor.reset_drawdown(90_000.0)
    assert "MAX_DRAWDOWN" not in _kinds(monitor.on_equity(90_000.0, T0))
    assert not halts.is_set(drawdown_key(BOOK))
    # From the new mark, 10% is 9,000: 81,000.01 holds, 81,000 trips.
    assert "MAX_DRAWDOWN" not in _kinds(monitor.on_equity(81_000.01, NEXT_DAY))
    assert "MAX_DRAWDOWN" in _kinds(monitor.on_equity(81_000.0, NEXT_DAY))


def test_strategy_drawdown_disables_only_that_strategy() -> None:
    halts, monitor = _breakers()  # 20% of the strategy's capital bucket
    buckets = {"trend": 50_000.0, "meanrev": 30_000.0}  # limits 10,000 and 6,000

    def update(trend: float, meanrev: float = 0.0) -> list[BreakerEvent]:
        return monitor.on_equity(100_000.0, T0, {"trend": trend, "meanrev": meanrev}, buckets)

    assert update(0.0) == []
    monitor.on_trade_closed(closed_trade(4_000), equity=100_000.0, guarded=False)
    assert update(1_000.0) == []  # realised 4,000 + open 1,000: high-water mark 5,000
    assert monitor.strategy_stats("trend")["peak"] == 5_000.0
    # 4,000 - 8,999.99 = -4,999.99 -> 9,999.99 below the mark: one cent inside the limit.
    assert update(-8_999.99) == []
    # 4,000 - 9,000 = -5,000 -> exactly 10,000 below the mark.
    (event,) = update(-9_000.0)
    assert event.kind == "STRATEGY_DRAWDOWN" and event.strategy_id == "trend"
    assert event.severity is Severity.ERROR and event.flatten is False
    assert event.detail == {"drawdown": 10_000.0, "limit": 10_000.0, "bucket": 50_000.0}
    halt = halts.get(strategy_key("trend"))
    assert halt is not None
    assert halt.level is HaltLevel.HALT_NEW_ENTRIES
    assert (halt.scope, halt.target, halt.clear) == (HaltScope.STRATEGY, "trend", HaltClear.MANUAL)
    assert halts.blocking(BOOK, "trend") is halt
    assert halts.blocking(BOOK, "meanrev") is None
    assert halts.level(BOOK) is HaltLevel.NONE

    assert update(-9_500.0) == []  # no repeat
    # Manual only: the next trading day does not re-enable the strategy.
    monitor.on_equity(100_000.0, NEXT_DAY, {"trend": -9_500.0}, buckets)
    assert halts.is_set(strategy_key("trend"))


def test_strategy_that_never_made_money_is_measured_from_zero() -> None:
    halts, monitor = _breakers()
    buckets = {"trend": 50_000.0, "meanrev": 30_000.0}  # limits: 20% -> 10,000 and 6,000
    # meanrev has no entry in the open-PnL mapping (it holds nothing), which counts as zero.
    assert monitor.on_equity(100_000.0, T0, {"trend": -9_999.99}, buckets) == []
    assert monitor.strategy_stats("trend")["peak"] == 0.0
    assert monitor.strategy_stats("meanrev")["peak"] == 0.0
    assert _kinds(monitor.on_equity(100_000.0, T0, {"trend": -10_000.0}, buckets)) == ["STRATEGY_DRAWDOWN"]
    assert halts.is_set(strategy_key("trend")) and not halts.is_set(strategy_key("meanrev"))


def test_strategy_drawdown_is_checked_only_when_both_mappings_are_given() -> None:
    halts, monitor = _breakers()
    monitor.on_equity(100_000.0, T0, {"trend": -20_000.0}, None)
    monitor.on_equity(100_000.0, T0, None, {"trend": 50_000.0})
    assert halts.active() == []
    monitor.on_equity(100_000.0, T0, {"trend": -20_000.0}, {"trend": 50_000.0})
    assert halts.is_set(strategy_key("trend"))


def test_reset_strategy_restarts_its_high_water_mark() -> None:
    halts, monitor = _breakers()
    buckets = {"trend": 50_000.0}
    monitor.on_equity(100_000.0, T0, {"trend": -10_000.0}, buckets)
    assert halts.is_set(strategy_key("trend"))
    halts.clear(strategy_key("trend"))
    monitor.reset_strategy("trend", open_pnl=-10_000.0)
    assert monitor.on_equity(100_000.0, T0, {"trend": -10_000.0}, buckets) == []
    assert monitor.on_equity(100_000.0, T0, {"trend": -19_999.99}, buckets) == []
    assert _kinds(monitor.on_equity(100_000.0, T0, {"trend": -20_000.0}, buckets)) == ["STRATEGY_DRAWDOWN"]


def test_reset_strategy_without_open_positions_restarts_from_the_realised_total() -> None:
    halts, monitor = _breakers()
    buckets = {"trend": 50_000.0}  # limit 10,000
    monitor.on_trade_closed(closed_trade(-10_000), equity=100_000.0, guarded=False)
    assert _kinds(monitor.on_equity(100_000.0, T0, {"trend": 0.0}, buckets)) == ["STRATEGY_DRAWDOWN"]
    halts.clear(strategy_key("trend"))
    monitor.reset_strategy("trend")  # flat: there is no open PnL to pass
    assert monitor.strategy_stats("trend")["peak"] == -10_000.0
    assert monitor.on_equity(100_000.0, T0, {"trend": 0.0}, buckets) == []
    # From the new mark the strategy has its full 10,000 again.
    assert monitor.on_equity(100_000.0, T0, {"trend": -9_999.99}, buckets) == []
    assert _kinds(monitor.on_equity(100_000.0, T0, {"trend": -10_000.0}, buckets)) == ["STRATEGY_DRAWDOWN"]


def _book_check(h: RiskHarness, monitor: BreakerMonitor) -> list[BreakerEvent]:
    """One breaker pass fed from the ledger the way the book feeds it: equity, each strategy's
    result on its open positions (banked partial closes included) and its capital bucket."""
    equity = float(h.ledger.equity())
    open_pnl = {sid: float(h.ledger.strategy_open_pnl(sid)) for sid in h.profiles}
    buckets = {sid: equity * profile.capital_weight for sid, profile in h.profiles.items()}
    return monitor.on_equity(equity, h.clock.now(), open_pnl, buckets)


def _strategy_drawdown_world() -> tuple[RiskHarness, BreakerMonitor]:
    """``trend`` is long 100,000 EUR_USD from 1.10000; its drawdown limit is 1% of its bucket (~500 USD)."""
    h = build_harness(risk={"breakers": {"strategy": {"max_drawdown_pct": 1.0}}})
    monitor = BreakerMonitor(BOOK, h.cfg.risk.breakers, h.cfg.rollout.guarded, h.halts, h.calendar)
    h.open_position("trend", "EUR_USD", Side.BUY, "100000", "1.10000", stop="1.08000")
    assert _book_check(h, monitor) == []
    return h, monitor


def test_strategy_drawdown_fed_from_the_ledger_trips_on_an_open_loss() -> None:
    h, monitor = _strategy_drawdown_world()
    # -490 open: equity 99,510 -> bucket 49,755 -> limit 497.55
    h.quote("EUR_USD", 1.09510, 1.09520)
    assert _book_check(h, monitor) == []
    # -600 open: equity 99,400 -> bucket 49,700 -> limit 497
    h.quote("EUR_USD", 1.09400, 1.09410)
    assert _kinds(_book_check(h, monitor)) == ["STRATEGY_DRAWDOWN"]
    assert h.halts.is_set(strategy_key("trend")) and not h.halts.is_set(strategy_key("meanrev"))


def test_scaling_out_of_a_winner_is_not_a_strategy_drawdown() -> None:
    h, monitor = _strategy_drawdown_world()
    h.quote("EUR_USD", 1.11000, 1.11010)  # +1,000 open: the strategy's high-water mark
    assert _book_check(h, monitor) == []

    # Bank 60% at the bid: +600 realised, +400 still open.  The strategy is still exactly 1,000 up.
    execute(
        h.ledger,
        strategy_id="trend",
        symbol="EUR_USD",
        side=Side.SELL,
        qty="60000",
        price="1.11000",
        role=OrderRole.EXIT,
    )
    h.quote("EUR_USD", 1.11000, 1.11010)
    assert float(h.ledger.equity()) == 101_000.0
    assert _book_check(h, monitor) == []  # limit: 1% of 50,500 = 505
    assert not h.halts.is_set(strategy_key("trend"))


def test_loss_realised_by_a_partial_close_still_counts_as_strategy_drawdown() -> None:
    h, monitor = _strategy_drawdown_world()
    h.quote("EUR_USD", 1.09700, 1.09710)  # -300 open
    assert _book_check(h, monitor) == []

    # Cut half at the bid: -150 realised, -150 still open.
    execute(
        h.ledger,
        strategy_id="trend",
        symbol="EUR_USD",
        side=Side.SELL,
        qty="50000",
        price="1.09700",
        role=OrderRole.EXIT,
    )
    h.quote("EUR_USD", 1.09700, 1.09710)
    assert _book_check(h, monitor) == []

    # The remaining 50,000 fall to 1.09100: -450 open, so the strategy has lost 150 + 450 = 600, the same
    # 600 that trips the breaker when nothing was closed early (previous test: equity 99,400, limit 497).
    h.quote("EUR_USD", 1.09100, 1.09110)
    assert float(h.ledger.equity()) == 99_400.0
    assert _kinds(_book_check(h, monitor)) == ["STRATEGY_DRAWDOWN"]


def test_cutting_a_loser_in_half_does_not_trip_the_daily_loss_breaker() -> None:
    h = build_harness()  # default breakers: daily loss 2% of the day's starting equity
    monitor = BreakerMonitor(BOOK, h.cfg.risk.breakers, h.cfg.rollout.guarded, h.halts, h.calendar)
    assert _book_check(h, monitor) == []  # the day starts at 100,000
    h.open_position("trend", "EUR_USD", Side.BUY, "100000", "1.10000", stop="1.08000")
    h.quote("EUR_USD", 1.08600, 1.08610)  # -1,400 open: 1.4% down on the day, inside the 2,000 limit
    assert _book_check(h, monitor) == []

    # Half is sold at the bid and the breakers run before the next EUR_USD quote arrives:
    # -700 realised, -700 still open.  The day's loss is still 1,400.
    execute(
        h.ledger,
        strategy_id="trend",
        symbol="EUR_USD",
        side=Side.SELL,
        qty="50000",
        price="1.08600",
        role=OrderRole.EXIT,
    )
    assert _book_check(h, monitor) == []
    assert h.halts.active() == []


def test_consecutive_losses_disable_the_strategy_at_the_limit() -> None:
    halts, monitor = _breakers(strategy=StrategyBreakerConfig(max_consecutive_losses=3))

    def close(pnl: int, strategy_id: str = "trend") -> list[BreakerEvent]:
        return monitor.on_trade_closed(
            closed_trade(pnl, strategy_id=strategy_id), equity=100_000.0, guarded=False
        )

    assert close(-10) == [] and close(-10) == []
    assert close(25) == []  # a winner resets the streak
    assert close(-10) == [] and close(-10) == []
    assert close(-10, "meanrev") == []  # another strategy's loss is not part of the streak
    assert halts.active() == []

    (event,) = close(-10)
    assert event.kind == "STRATEGY_LOSS_STREAK" and event.strategy_id == "trend"
    assert event.detail == {"consecutive_losses": 3.0}
    halt = halts.get(strategy_key("trend"))
    assert halt is not None
    assert (halt.level, halt.scope, halt.target) == (HaltLevel.HALT_NEW_ENTRIES, HaltScope.STRATEGY, "trend")
    assert halt.clear is HaltClear.MANUAL
    assert halts.blocking(BOOK, "meanrev") is None

    stats = monitor.strategy_stats("trend")
    # realised: -10 -10 +25 -10 -10 -10 = -25; six trades today, one winner
    assert stats["realized"] == -25.0 and stats["day_realized"] == -25.0
    assert stats["trades_today"] == 6.0 and stats["wins_today"] == 1.0
    assert stats["consecutive_losses"] == 3.0

    # After the operator clears the halt and resets the strategy, the count starts again.
    halts.clear(strategy_key("trend"))
    monitor.reset_strategy("trend")
    assert close(-10) == [] and close(-10) == []
    assert _kinds(close(-10)) == ["STRATEGY_LOSS_STREAK"]


def test_breakeven_trade_is_neither_a_win_nor_a_loss() -> None:
    halts, monitor = _breakers(strategy=StrategyBreakerConfig(max_consecutive_losses=3))

    def close(pnl: str) -> list[BreakerEvent]:
        return monitor.on_trade_closed(closed_trade(pnl), equity=100_000.0, guarded=False)

    assert close("-10") == [] and close("-10") == []
    assert close("0") == []  # a scratch trade is not a third loss
    assert halts.active() == []
    stats = monitor.strategy_stats("trend")
    assert stats["trades_today"] == 3.0 and stats["wins_today"] == 0.0
    assert stats["realized"] == -20.0


def test_win_of_a_few_cents_ends_a_losing_streak() -> None:
    halts, monitor = _breakers(strategy=StrategyBreakerConfig(max_consecutive_losses=3))

    def close(pnl: str) -> list[BreakerEvent]:
        return monitor.on_trade_closed(closed_trade(pnl), equity=100_000.0, guarded=False)

    assert close("-10") == [] and close("-10") == []
    assert close("0.50") == []  # fifty cents is still a win
    assert close("-10") == []  # so this is the first loss of a new streak, not the third in a row
    assert halts.active() == []
    stats = monitor.strategy_stats("trend")
    assert stats["wins_today"] == 1.0 and stats["consecutive_losses"] == 1.0


def test_guarded_strategy_pauses_for_the_day_at_its_loss_cap() -> None:
    halts, monitor = _breakers()  # guarded cap: 0.25% of book equity = 250 on 100,000

    def close(pnl: int, *, guarded: bool, strategy_id: str = "trend") -> list[BreakerEvent]:
        return monitor.on_trade_closed(
            closed_trade(pnl, strategy_id=strategy_id), equity=100_000.0, guarded=guarded
        )

    monitor.on_equity(100_000.0, T0)
    assert close(-300, guarded=False, strategy_id="meanrev") == []  # not in the guarded stage
    assert close(-150, guarded=True) == []
    assert close(-99, guarded=True) == []  # 249 lost: one dollar inside the cap
    assert halts.active() == []
    (event,) = close(-1, guarded=True)  # exactly 250
    assert event.kind == "GUARDED_DAILY_LOSS" and event.strategy_id == "trend"
    assert event.severity is Severity.WARNING and event.flatten is False
    assert event.detail == {"loss": 250.0, "limit": 250.0}
    halt = halts.get(guarded_key("trend"))
    assert halt is not None
    assert halt.level is HaltLevel.HALT_ENTRIES_TODAY
    assert (halt.scope, halt.target, halt.clear) == (HaltScope.STRATEGY, "trend", HaltClear.NEXT_TRADING_DAY)
    assert halts.blocking(BOOK, "meanrev") is None

    # Next trading day: the pause lifts and the day's tally starts from zero.
    assert _kinds(monitor.on_equity(100_000.0, NEXT_DAY)) == ["DAY_ROLLOVER"]
    assert not halts.is_set(guarded_key("trend"))
    stats = monitor.strategy_stats("trend")
    assert stats["day_realized"] == 0.0 and stats["trades_today"] == 0.0 and stats["wins_today"] == 0.0
    assert stats["realized"] == -250.0  # the lifetime tally is kept
    assert close(-249, guarded=True) == []
    assert _kinds(close(-1, guarded=True)) == ["GUARDED_DAILY_LOSS"]


def test_guarded_loss_cap_follows_its_config() -> None:
    _, monitor = _breakers(guarded=GuardedStageConfig(max_daily_loss_pct=1.0))  # 1,000 on 100,000
    assert monitor.on_trade_closed(closed_trade(-999), equity=100_000.0, guarded=True) == []
    assert _kinds(monitor.on_trade_closed(closed_trade(-1), equity=100_000.0, guarded=True)) == [
        "GUARDED_DAILY_LOSS"
    ]


def test_deposit_is_not_a_gain_and_does_not_hide_an_existing_loss() -> None:
    _, monitor = _breakers()
    monitor.on_equity(100_000.0, T0)
    monitor.on_equity(99_000.0, T0)  # down 1,000 on the day
    monitor.on_transfer(50_000.0)
    assert monitor.on_equity(149_000.0, T0) == []
    assert monitor.daily_pnl(149_000.0) == -1_000.0  # still down 1,000, not up 49,000
    # The high-water mark moved with the cash: the account is still 1,000 under it.
    assert monitor.peak_equity == 150_000.0
    assert monitor.peak_equity - 149_000.0 == 1_000.0
    # New day-start is 150,000 -> the 2% limit is 3,000, of which 1,000 is already used.
    assert monitor.on_equity(147_000.01, T0) == []
    assert _kinds(monitor.on_equity(147_000.0, T0)) == ["DAILY_LOSS"]


def test_withdrawal_is_not_a_loss() -> None:
    halts, monitor = _breakers()
    monitor.on_equity(100_000.0, T0)
    monitor.on_transfer(-20_000.0)
    # Without the adjustment this would read as a 20% loss and trip both breakers.
    assert monitor.on_equity(80_000.0, T0) == []
    assert halts.active() == []
    assert monitor.daily_pnl(80_000.0) == 0.0
    assert monitor.drawdown_pct(80_000.0) == 0.0
    assert monitor.day_start_equity == 80_000.0 and monitor.peak_equity == 80_000.0
    # Limits now refer to the smaller account: 2% of 80,000 = 1,600.
    assert monitor.on_equity(78_400.01, T0) == []
    assert _kinds(monitor.on_equity(78_400.0, T0)) == ["DAILY_LOSS"]


def test_transfer_moves_the_days_low_with_the_cash() -> None:
    _, monitor = _breakers()
    monitor.on_equity(100_000.0, T0)
    monitor.on_equity(99_000.0, T0)  # the day's low so far
    monitor.on_transfer(50_000.0)
    monitor.on_equity(149_500.0, T0)
    assert monitor.day_low_equity == 149_000.0  # 99,000 + 50,000: the worst point was 1,000 down
    (rollover,) = monitor.on_equity(149_500.0, NEXT_DAY)
    assert rollover.kind == "DAY_ROLLOVER"
    assert rollover.detail["day_low_equity"] == 149_000.0
    assert rollover.detail["day_pnl"] == -500.0


def test_withdrawing_the_whole_balance_is_not_a_drawdown() -> None:
    halts, monitor = _breakers()
    monitor.on_equity(100_000.0, T0)
    monitor.on_transfer(-100_000.0)
    assert monitor.peak_equity == 0.0 and monitor.day_start_equity == 0.0
    assert monitor.on_equity(0.0, T0) == []
    assert monitor.drawdown_pct(0.0) == 0.0
    assert halts.active() == []


def test_breaker_state_round_trip() -> None:
    cfg = {"strategy": StrategyBreakerConfig(max_consecutive_losses=3)}
    _, monitor = _breakers(**cfg)
    monitor.on_equity(100_000.0, T0)
    monitor.on_equity(104_000.0, T0)
    monitor.on_equity(101_500.0, T0)
    monitor.on_trade_closed(closed_trade(700), equity=101_500.0, guarded=True)
    monitor.on_trade_closed(closed_trade(-200), equity=101_500.0, guarded=True)
    monitor.on_trade_closed(closed_trade(-100), equity=101_500.0, guarded=True)
    monitor.on_equity(101_500.0, T0, {"trend": 250.0}, {"trend": 50_000.0})

    state = json.loads(json.dumps(monitor.to_state()))
    assert state["trading_day"] == "2026-03-10"
    restored_halts, restored = _breakers(**cfg)
    restored.load_state(state)

    assert restored.to_state() == monitor.to_state()
    assert restored.trading_day == date(2026, 3, 10)
    assert restored.day_start_equity == 100_000.0 and restored.peak_equity == 104_000.0
    assert restored.day_low_equity == 100_000.0
    assert restored.strategy_stats("trend") == monitor.strategy_stats("trend")
    assert restored.strategy_stats("trend") == {
        "realized": 400.0,
        "peak": 650.0,  # sampled at the last check: 700 - 200 - 100 realised + 250 open
        "consecutive_losses": 2.0,
        "day_realized": 400.0,
        "trades_today": 3.0,
        "wins_today": 1.0,
    }

    # The restored monitor continues the same day: no rollover, same daily-loss line (98,000) ...
    assert restored.on_equity(98_000.01, T0) == []
    assert _kinds(restored.on_equity(98_000.0, T0)) == ["DAILY_LOSS"]
    # ... the same high-water mark (10% of 104,000 = 10,400 -> 93,600) ...
    assert "MAX_DRAWDOWN" not in _kinds(restored.on_equity(93_600.01, T0))
    assert "MAX_DRAWDOWN" in _kinds(restored.on_equity(93_600.0, T0))
    # ... and the same loss streak: the third consecutive loss trips it.
    events = restored.on_trade_closed(closed_trade(-50), equity=93_600.0, guarded=False)
    assert _kinds(events) == ["STRATEGY_LOSS_STREAK"]
    assert restored_halts.is_set(strategy_key("trend"))


def test_breaker_state_of_a_fresh_monitor_round_trips() -> None:
    _, monitor = _breakers()
    state = json.loads(json.dumps(monitor.to_state()))
    assert state["trading_day"] is None
    _, restored = _breakers()
    restored.load_state(state)
    assert restored.trading_day is None
    assert restored.on_equity(50_000.0, T0) == []  # the first observation still sets the baseline
    assert restored.day_start_equity == 50_000.0


def test_breaker_state_with_missing_fields_loads_with_zero_defaults() -> None:
    _, empty = _breakers()
    empty.on_equity(100_000.0, T0)
    empty.load_state({})
    assert empty.to_state() == {
        "trading_day": None,
        "day_start_equity": 0.0,
        "day_low_equity": 0.0,
        "peak_equity": 0.0,
        "strategies": {},
    }

    # An older snapshot without the day's low and without the per-strategy counters.
    _, legacy = _breakers()
    legacy.load_state(
        {
            "trading_day": "2026-03-10",
            "day_start_equity": 100_000.0,
            "peak_equity": 104_000.0,
            "strategies": {"trend": {}},
        }
    )
    assert legacy.day_low_equity == 100_000.0  # falls back to the day's starting equity
    assert legacy.strategy_stats("trend") == {
        "realized": 0.0,
        "peak": 0.0,
        "consecutive_losses": 0.0,
        "day_realized": 0.0,
        "trades_today": 0.0,
        "wins_today": 0.0,
    }


def test_restored_high_water_mark_survives_the_first_observation() -> None:
    halts, monitor = _breakers()
    monitor.load_state({"peak_equity": 120_000.0})  # carried over without a trading day
    assert monitor.on_equity(110_000.0, T0) == []  # 8.3% below the mark; the day starts at 110,000
    assert monitor.peak_equity == 120_000.0
    # 10% of 120,000 = 12,000 -> 108,000 (only 2,000 down on the day, inside the 2,200 daily limit).
    assert _kinds(monitor.on_equity(108_000.0, T0)) == ["MAX_DRAWDOWN"]
    assert halts.is_set(drawdown_key(BOOK))


def test_breaker_update_config_takes_effect_immediately() -> None:
    _, monitor = _breakers()
    monitor.on_equity(100_000.0, T0)
    assert monitor.on_equity(99_000.0, T0) == []
    monitor.update_config(BreakerConfig(daily_loss_pct=1.0), GuardedStageConfig())
    assert _kinds(monitor.on_equity(99_000.0, T0)) == ["DAILY_LOSS"]


# =========================================================================== exposure


def test_exposure_of_open_positions_by_hand() -> None:
    h = build_harness()
    # Long 100,000 EUR_USD, stop 1.09505; short 50,000 USD_JPY, stop 161.000.
    h.open_position("trend", "EUR_USD", Side.BUY, "100000", "1.10000", stop="1.09505")
    h.open_position("trend", "USD_JPY", Side.SELL, "50000", "160.005", stop="161.000")
    exp = h.engine.exposure()

    # Valued at the mid: EUR_USD 1.10005 -> 110,005 USD; USD_JPY 160.000 JPY * 0.00625 -> 50,000 USD.
    assert exp.equity == pytest.approx(100_000.0)
    assert exp.symbol_gross == pytest.approx({"EUR_USD": 110_005.0, "USD_JPY": 50_000.0})
    assert exp.symbol_net == pytest.approx({"EUR_USD": 110_005.0, "USD_JPY": -50_000.0})
    assert exp.gross == pytest.approx(160_005.0)
    assert exp.net == pytest.approx(60_005.0)
    # Long EUR_USD = long EUR / short USD; short USD_JPY = short USD / long JPY.
    assert exp.currency == pytest.approx({"EUR": 110_005.0, "USD": -160_005.0, "JPY": 50_000.0})
    assert exp.group == pytest.approx({"usd_majors": 110_005.0, "jpy": 50_000.0})
    assert exp.bucket == pytest.approx({("trend", "EUR_USD"): 110_005.0, ("trend", "USD_JPY"): 50_000.0})
    # Margin at 2% of each symbol's net notional.
    assert exp.margin_used == pytest.approx(0.02 * 160_005.0)
    # Risk to stop from the current mid:
    #   EUR_USD (1.10005 - 1.09505) * 100,000          = 500.00 USD
    #   USD_JPY (161.000 - 160.000) * 50,000 * 0.00625 = 312.50 USD
    risks = {(leg.symbol, leg.direction): leg.risk for leg in exp.legs}
    assert risks == pytest.approx({("EUR_USD", 1): 500.0, ("USD_JPY", -1): 312.5})
    assert exp.open_risk == pytest.approx(812.5)
    assert all(not leg.pending for leg in exp.legs)
    assert exp.open_keys == {("trend", "EUR_USD"), ("trend", "USD_JPY")}
    assert exp.pending_keys == set() and exp.unpriced == []
    assert exp.count_total() == 2 and exp.count_strategy("trend") == 2 and exp.count_strategy("meanrev") == 0
    assert exp.count_symbol("EUR_USD") == 1 and exp.count_symbol("GBP_USD") == 0


def test_working_entries_reserve_exposure_and_risk() -> None:
    h = build_harness()
    h.open_position("trend", "EUR_USD", Side.BUY, "100000", "1.10000", stop="1.09505")
    # A resting limit is valued at its own price, a market order in flight at the current mid.
    h.add_pending("meanrev", "EUR_USD", Side.BUY, "20000", price="1.09000", stop="1.08500")
    h.add_pending("trend", "GBP_USD", Side.SELL, "40000", price=None, stop="1.25505")
    exp = h.engine.exposure()

    # EUR_USD: 110,005 open + 20,000 * 1.09000 = 21,800 pending; GBP_USD: 40,000 * 1.25005 = 50,002 short.
    assert exp.symbol_gross == pytest.approx({"EUR_USD": 131_805.0, "GBP_USD": 50_002.0})
    assert exp.gross == pytest.approx(181_807.0)
    assert exp.net == pytest.approx(131_805.0 - 50_002.0)
    assert exp.currency == pytest.approx({"EUR": 131_805.0, "GBP": -50_002.0, "USD": -131_805.0 + 50_002.0})
    assert exp.group == pytest.approx({"usd_majors": 181_807.0})
    assert exp.bucket == pytest.approx(
        {("trend", "EUR_USD"): 110_005.0, ("meanrev", "EUR_USD"): 21_800.0, ("trend", "GBP_USD"): 50_002.0}
    )
    # Risk: 500 open; (1.09000 - 1.08500) * 20,000 = 100; (1.25505 - 1.25005) * 40,000 = 200.
    assert exp.open_risk == pytest.approx(800.0)
    assert sorted((leg.strategy_id, leg.symbol, leg.pending) for leg in exp.legs) == [
        ("meanrev", "EUR_USD", True),
        ("trend", "EUR_USD", False),
        ("trend", "GBP_USD", True),
    ]
    assert exp.open_keys == {("trend", "EUR_USD")}
    assert exp.pending_keys == {("meanrev", "EUR_USD"), ("trend", "GBP_USD")}
    assert exp.count_total() == 3 and exp.count_strategy("trend") == 2 and exp.count_symbol("EUR_USD") == 2
    assert exp.margin_used == pytest.approx(0.02 * 181_807.0)


def test_margin_is_charged_on_the_net_position_per_symbol() -> None:
    h = build_harness()
    h.open_position("trend", "EUR_USD", Side.BUY, "100000", "1.10000", stop="1.09505")
    h.open_position("meanrev", "EUR_USD", Side.SELL, "40000", "1.10010", stop="1.10505")
    exp = h.engine.exposure()
    assert exp.gross == pytest.approx(154_007.0)  # 110,005 + 44,002
    assert exp.net == pytest.approx(66_003.0)
    assert exp.symbol_net == pytest.approx({"EUR_USD": 66_003.0})
    assert exp.margin_used == pytest.approx(0.02 * 66_003.0)
    assert exp.currency == pytest.approx({"EUR": 66_003.0, "USD": -66_003.0})
    # Both legs still carry their own risk to stop: 500 + (1.10505 - 1.10005) * 40,000 = 700.
    assert exp.open_risk == pytest.approx(700.0)


def test_leg_without_a_stop_is_charged_the_default_stop_distance() -> None:
    h = build_harness()
    h.open_position("trend", "EUR_USD", Side.BUY, "100000", "1.10000")  # no stop
    exp = build_exposure(h.ledger, [], h.market, h.instruments, default_stop_pct=5.0)
    # 5% of the 1.10005 mid on 100,000 units = 5,500.25 USD.
    assert exp.open_risk == pytest.approx(5_500.25)
    # The engine uses the widest stop it would ever accept (risk.sizing.max_stop_pct = 5%).
    assert h.engine.exposure().open_risk == pytest.approx(5_500.25)


def test_leg_already_beyond_its_stop_carries_no_further_risk() -> None:
    h = build_harness()
    h.open_position("trend", "EUR_USD", Side.BUY, "100000", "1.10000", stop="1.10100")  # stop above the mid
    exp = h.engine.exposure()
    assert exp.open_risk == 0.0 and exp.gross == pytest.approx(110_005.0)


def test_position_is_valued_at_its_entry_price_until_a_price_is_known() -> None:
    h = build_harness(quotes={"EUR_USD": (1.10000, 1.10010)})
    h.open_position("trend", "GBP_USD", Side.BUY, "10000", "1.25000", stop="1.24000")
    exp = h.engine.exposure()
    assert exp.symbol_gross == pytest.approx({"GBP_USD": 12_500.0})
    assert exp.open_risk == pytest.approx(100.0)


def test_legs_that_cannot_be_converted_are_reported_as_unpriced() -> None:
    h = build_harness(quotes={"EUR_USD": (1.10000, 1.10010)})  # no USD_JPY rate at all
    h.open_position("trend", "USD_JPY", Side.BUY, "10000", "160.000", stop="159.000")
    h.add_pending("trend", "GBP_USD", Side.BUY, "10000", price=None, stop="1.24000")  # no price either
    exp = h.engine.exposure()
    assert sorted(exp.unpriced) == ["GBP_USD", "USD_JPY"]
    assert exp.gross == 0.0 and exp.legs == []


def test_exposure_ignores_flat_books_and_zero_quantity_entries() -> None:
    h = build_harness()
    empty = h.engine.exposure()
    assert empty.gross == 0.0 and empty.net == 0.0 and empty.open_risk == 0.0 and empty.margin_used == 0.0
    assert empty.count_total() == 0
    pending = [PendingEntry("trend", "EUR_USD", Side.BUY, dec("0"), dec("1.10000"), dec("1.09000"))]
    exp = build_exposure(h.ledger, pending, h.market, h.instruments, default_stop_pct=5.0)
    assert exp.gross == 0.0 and exp.count_total() == 0


def test_stop_of_zero_counts_as_no_stop() -> None:
    h = build_harness()
    # A short whose "stop" is 0 has no protection at all.  It must not be read as a stop the price has
    # already passed (no further risk): 5% of the 1.10005 mid on 20,000 units = 1,100.05 USD.
    pending = [PendingEntry("trend", "EUR_USD", Side.SELL, dec("20000"), None, dec("0"))]
    exp = build_exposure(h.ledger, pending, h.market, h.instruments, default_stop_pct=5.0)
    assert exp.open_risk == pytest.approx(1_100.05)


def test_exposure_of_a_cross_priced_below_one_converts_through_its_quote_currency() -> None:
    h = build_harness(mutate=add_eur_gbp, quotes={**DEFAULT_QUOTES, "EUR_GBP": (0.85000, 0.85010)})
    h.open_position("trend", "EUR_GBP", Side.BUY, "100000", "0.85010", stop="0.84810")
    h.add_pending("meanrev", "EUR_GBP", Side.BUY, "50000", price="0.84000", stop="0.83800")
    exp = h.engine.exposure()

    # One GBP is 1.25005 USD (the GBP_USD mid).
    #   position: 100,000 * 0.85005 (mid) = 85,005 GBP -> 106,260.50025 USD
    #   pending :  50,000 * 0.84000       = 42,000 GBP ->  52,502.10 USD
    assert exp.unpriced == []
    assert exp.bucket == pytest.approx(
        {("trend", "EUR_GBP"): 106_260.50025, ("meanrev", "EUR_GBP"): 52_502.10}
    )
    assert exp.gross == pytest.approx(158_762.60025) and exp.net == pytest.approx(158_762.60025)
    # Long EUR_GBP is long EUR and short GBP; the account currency is not part of the pair.
    assert exp.currency == pytest.approx({"EUR": 158_762.60025, "GBP": -158_762.60025})
    assert exp.group == pytest.approx({"crosses": 158_762.60025})
    assert exp.margin_used == pytest.approx(3_175.252005)  # 2%
    # Risk to stop: (0.85005 - 0.84810) * 100,000 = 195 GBP -> 243.75975 USD
    #               (0.84000 - 0.83800) *  50,000 = 100 GBP -> 125.005 USD
    risks = {(leg.strategy_id, leg.pending): leg.risk for leg in exp.legs}
    assert risks == pytest.approx({("trend", False): 243.75975, ("meanrev", True): 125.005})
    assert exp.open_risk == pytest.approx(368.76475)


def test_exposure_scales_with_the_contract_size_and_handles_fractional_lots() -> None:
    h = build_harness(mutate=add_gold, quotes={**DEFAULT_QUOTES, "XAU_USD": (2000.30, 2000.50)})
    h.open_position("trend", "XAU_USD", Side.BUY, "0.50", "2000.50", stop="1990.50")
    exp = h.engine.exposure()
    # Half a 10-ounce contract at the 2000.40 mid: 0.5 * 10 * 2000.40 = 10,002 USD, long.
    assert exp.gross == pytest.approx(10_002.0) and exp.net == pytest.approx(10_002.0)
    # Gold is an asset, not a currency pair: there is no offsetting USD leg.
    assert exp.currency == pytest.approx({"XAU": 10_002.0})
    assert exp.group == pytest.approx({"metals": 10_002.0})
    assert exp.margin_used == pytest.approx(200.04)  # 2%
    # Risk to stop: (2000.40 - 1990.50) * 0.5 * 10 = 49.50 USD.
    assert [(leg.direction, leg.risk) for leg in exp.legs] == [(1, pytest.approx(49.5))]

    # A quarter-contract short against it: 0.25 * 10 * 2000.40 = 5,001 USD.
    h.open_position("meanrev", "XAU_USD", Side.SELL, "0.25", "2000.30", stop="2012.30")
    exp = h.engine.exposure()
    assert exp.gross == pytest.approx(15_003.0) and exp.net == pytest.approx(5_001.0)
    assert exp.currency == pytest.approx({"XAU": 5_001.0})
    assert exp.margin_used == pytest.approx(100.02)  # 2% of the net 5,001
    # Short risk: (2012.30 - 2000.40) * 0.25 * 10 = 29.75 USD.
    assert sorted((leg.direction, leg.risk) for leg in exp.legs) == [
        (-1, pytest.approx(29.75)),
        (1, pytest.approx(49.5)),
    ]
