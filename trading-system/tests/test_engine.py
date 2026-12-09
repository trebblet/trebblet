"""The engine pipeline end to end: market data in, protected positions and halts out.

Every test drives the real engine (guard, aggregation, regimes, risk gate, order
manager, simulated venue, reconciler) bar by bar; only the strategy is scripted.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.engine_helpers import (
    M5,
    EngineRig,
    Scripted,
    buy,
    close_position,
    explode,
    move_stop,
    sell,
)
from tests.helpers import T0
from tradesys.config.schema import AlertsConfig
from tradesys.core.errors import BrokerRejectError, ConfigError, TransientBrokerError
from tradesys.core.serde import dumps
from tradesys.core.types import (
    Bar,
    HaltLevel,
    HaltScope,
    HealthState,
    IntentType,
    OrderRole,
    OrderStatus,
    OrderType,
    Regime,
    Severity,
    Side,
    Timeframe,
)
from tradesys.data.feed import FeedStatus
from tradesys.engine.book import broker_key
from tradesys.engine.engine import (
    FEED_LINK_KEY,
    KILL_KEY,
    NEWS_KEY,
    feed_key,
    gap_key,
    manual_key,
    strategy_error_key,
)
from tradesys.execution.oms import unprotected_key
from tradesys.ops.alerts import CollectingNotifier
from tradesys.risk.breakers import daily_loss_key, drawdown_key
from tradesys.strategies.base import StrategyContext

S = OrderStatus


def roles(rig: EngineRig, book: str = "paper") -> list[str]:
    return sorted(o.role.value for o in rig.engine.books[book].oms.open_orders())


def entry_decisions(rig: EngineRig, strategy: str = "alpha", book: str = "paper") -> dict[str, int]:
    return rig.store.decision_counts(book, strategy)


async def open_position(
    rig: EngineRig, symbol: str = "EUR_USD", strategy: str = "alpha", **kwargs: Any
) -> None:
    rig.plan(strategy, symbol, buy(**kwargs))
    await rig.step()  # decided on this close
    await rig.step()  # filled on the next open, protected immediately


# ---------------------------------------------------------------------------
# the pipeline
# ---------------------------------------------------------------------------


async def test_entry_decided_on_a_close_fills_on_the_next_bar_and_is_protected() -> None:
    rig = await EngineRig().start()
    rig.plan("alpha", "EUR_USD", buy(50, 100))
    await rig.step()
    [entry] = rig.paper.oms.open_orders()
    assert entry.role is OrderRole.ENTRY and entry.status is S.SUBMITTED
    assert rig.paper.ledger.open_positions() == []  # no same-bar fill, no look-ahead

    await rig.step()
    pos = rig.paper.ledger.position("alpha", "EUR_USD")
    assert pos is not None and pos.qty == entry.qty
    assert pos.stop_loss == Decimal("1.09500") and pos.take_profit == Decimal("1.11000")
    assert roles(rig) == ["STOP_LOSS", "TAKE_PROFIT"]
    venue = {(o.order_type, o.qty) for o in await rig.broker().open_orders()}
    assert venue == {(OrderType.STOP, entry.qty), (OrderType.LIMIT, entry.qty)}

    # The audit trail tells the story in order and every record is tied to the bar that caused it.
    types = rig.journal_types()
    assert types.index("INTENT") < types.index("DECISION") < types.index("ORDER") < types.index("FILL")
    assert entry.correlation_id.startswith("bar:EUR_USD:M5:") and entry.intent_id is not None
    assert rig.store.has_intent("paper", entry.intent_id)
    assert rig.paper.ledger.equity() == rig.broker().cash + rig.paper.ledger.unrealized()


async def test_exit_closes_the_position_and_leaves_nothing_behind() -> None:
    rig = await EngineRig().start()
    await open_position(rig, target_pips=100)
    rig.plan("alpha", "EUR_USD", close_position())
    await rig.step()
    await rig.step()
    assert rig.paper.ledger.open_positions() == [] and rig.paper.oms.open_orders() == []
    assert await rig.broker().open_orders() == []  # no orphaned stop or target
    [trade] = rig.store.trades(book="paper")
    assert trade.exit_reason == "scripted exit" and trade.strategy_id == "alpha"
    assert rig.paper.ledger.cash == rig.broker().cash  # books and venue agree to the cent
    assert rig.paper.is_flat


async def test_stop_hit_intrabar_closes_the_trade_at_a_loss_of_about_one_r() -> None:
    rig = await EngineRig().start()
    await open_position(rig, stop_pips=50)
    await rig.step(via={"EUR_USD": 1.0940})  # trades through the stop inside the bar
    assert rig.paper.ledger.open_positions() == [] and rig.paper.oms.open_orders() == []
    [trade] = rig.store.trades(book="paper")
    assert trade.exit_reason == "stop_loss"
    assert -1.4 < trade.r_multiple < -1.0  # the gap through the stop is paid for, not assumed away
    assert "TRADE_CLOSED" in rig.codes()


async def test_duplicate_and_conflicting_bars_are_rejected() -> None:
    rig = await EngineRig().start()
    [bar, *_] = await rig.step()
    calls = len(Scripted.seen["alpha"])
    assert not await rig.engine.process_bar(bar)  # the same bar again
    changed = Bar(
        bar.symbol, bar.timeframe, bar.open_ts, bar.close_ts, bar.open, bar.high + 0.01, bar.low, bar.close
    )
    assert not await rig.engine.process_bar(changed)  # same time, different content
    assert len(Scripted.seen["alpha"]) == calls
    assert rig.engine.guard.stats[("EUR_USD", "DUPLICATE_BAR")] == 1
    assert rig.engine.guard.stats[("EUR_USD", "CONFLICTING_BAR")] == 1


async def test_signal_replayed_after_a_restart_is_suppressed_by_its_idempotency_key() -> None:
    rig = await EngineRig().start()
    rig.plan("alpha", "EUR_USD", buy())
    bars = await rig.step(timer=False)
    assert roles(rig) == ["ENTRY"]

    # The process dies; the new one is fed the very same bar again as live data.
    rig.history = rig.history[: -len(bars)]
    again = await rig.restarted().start()
    again.plan("alpha", "EUR_USD", buy())
    for bar in bars:
        assert await again.engine.process_bar(bar)
    assert again.paper.counters["duplicates"] == 1
    entries = [o for o in again.store.recent_orders("paper", 50) if o.role is OrderRole.ENTRY]
    assert len(entries) == 1  # exactly one order, ever


async def test_late_bar_may_reduce_risk_but_never_open_it() -> None:
    rig = await EngineRig().start()
    await open_position(rig)
    rig.plan("alpha", "EUR_USD", close_position())
    rig.plan("alpha", "GBP_USD", buy())
    bars = await rig.step(bars=False, timer=False)
    rig.clock.advance(120)  # the feed delivers the bar two minutes after it closed
    for bar in bars:
        await rig.engine.process_bar(bar)
    assert rig.engine.counters["bars_late"] == 3
    assert rig.engine.counters["late_entries_dropped"] == 1
    assert [o.role for o in rig.paper.oms.open_orders() if o.symbol == "GBP_USD"] == []
    assert any(o.role is OrderRole.EXIT for o in rig.paper.oms.open_orders())  # the exit went out


async def test_forming_bars_never_reach_strategies_or_history() -> None:
    rig = await EngineRig().start()
    calls = len(Scripted.seen["alpha"])
    size = len(rig.engine.market.series("EUR_USD", Timeframe.M5))
    forming = Bar("EUR_USD", Timeframe.M5, rig.t, rig.t + M5, 1.1, 1.2, 1.0, 1.15, is_closed=False)
    rig.clock.set(rig.t + timedelta(seconds=30))
    assert await rig.engine.process_bar(forming)
    assert len(Scripted.seen["alpha"]) == calls
    assert len(rig.engine.market.series("EUR_USD", Timeframe.M5)) == size


async def test_bars_from_the_future_are_rejected_as_lookahead() -> None:
    rig = await EngineRig().start()
    ahead = Bar("EUR_USD", Timeframe.M5, rig.t + M5, rig.t + 2 * M5, 1.1, 1.1, 1.1, 1.1)
    assert not await rig.engine.process_bar(ahead)
    assert rig.engine.guard.stats[("EUR_USD", "FUTURE_BAR")] == 1


async def test_higher_timeframe_strategy_sees_aggregated_bars_and_its_own_regime_timeframe() -> None:
    rig = await EngineRig().start()
    before = len(Scripted.seen["beta"])
    rig.plan("beta", "EUR_USD", buy())
    await rig.steps(3)  # 09:00-09:15 completes one M15 bar
    seen = Scripted.seen["beta"][before:]
    assert len(seen) == 1
    bar, regime, ctx = seen[0]
    assert bar.timeframe is Timeframe.M15 and bar.close_ts == T0 + timedelta(minutes=15)
    assert not bar.partial and len(ctx.bars) >= 1 and ctx.bars[len(ctx.bars) - 1] == bar
    # Five hours of history is not enough for an hourly regime: the gate says so explicitly.
    assert regime.timeframe is Timeframe.H1 and regime.regime is Regime.UNKNOWN
    assert entry_decisions(rig, "beta", "shadow") == {"REGIME_UNKNOWN": 1}
    assert rig.shadow.oms.open_orders() == []


async def test_strategy_that_raises_is_switched_off_without_stopping_the_engine() -> None:
    rig = await EngineRig().start()
    await open_position(rig)
    rig.plan("alpha", "EUR_USD", explode())
    await rig.step()
    halt = rig.engine.halts.get(strategy_error_key("alpha"))
    assert halt is not None and halt.scope is HaltScope.STRATEGY
    assert [a.severity for a in rig.notifier.alerts if a.code == "STRATEGY_FAULT"] == [Severity.CRITICAL]
    calls, others = len(Scripted.seen["alpha"]), len(Scripted.seen["beta"])
    await rig.steps(3)
    assert len(Scripted.seen["alpha"]) == calls  # never called again
    assert len(Scripted.seen["beta"]) == others + 1  # everyone else carries on
    assert roles(rig) == ["STOP_LOSS"]  # its position keeps its stop
    with pytest.raises(ValueError, match="needs a restart"):
        rig.engine.resume(strategy_error_key("alpha"), source="test")


async def test_intent_for_a_symbol_the_bar_does_not_belong_to_is_refused() -> None:
    rig = await EngineRig().start()

    def wrong_symbol(s: Scripted, event: Any, bar: Bar, _r: Any, _c: Any) -> list[Any]:
        other = Bar("GBP_USD", bar.timeframe, bar.open_ts, bar.close_ts, 1.25, 1.25, 1.25, 1.25)
        return [s.entry(event, other, Side.BUY, stop_loss=1.24)]

    rig.plan("alpha", "EUR_USD", wrong_symbol)
    await rig.step()
    assert rig.engine.halts.is_set(strategy_error_key("alpha"))
    assert rig.paper.oms.open_orders() == []


async def test_books_are_isolated_from_each_other() -> None:
    def same_timeframe(raw: dict[str, Any]) -> None:
        raw["strategies"][1].update(timeframe="M5", regime_timeframe=None)

    rig = await EngineRig(same_timeframe).start()
    rig.engine.halt(scope=HaltScope.BOOK, target="paper", reason="test", source="test")
    rig.plan("alpha", "EUR_USD", buy())
    rig.plan("beta", "EUR_USD", buy())
    await rig.steps(2)
    assert rig.paper.ledger.open_positions() == []
    assert entry_decisions(rig, "alpha") == {"HALTED": 1}
    pos = rig.shadow.ledger.position("beta", "EUR_USD")
    assert pos is not None and pos.qty > 0
    assert rig.paper.ledger.position("beta", "EUR_USD") is None
    assert rig.broker("paper").net_qty("EUR_USD") == 0 and rig.broker("shadow").net_qty("EUR_USD") == pos.qty
    assert rig.paper.ledger.cash == Decimal(100_000)


# ---------------------------------------------------------------------------
# safe modes
# ---------------------------------------------------------------------------


async def test_kill_switch_halts_then_flattens_and_resume_restores_trading() -> None:
    rig = await EngineRig().start()
    await open_position(rig)
    rig.plan("alpha", "GBP_USD", buy(order_type=OrderType.LIMIT, entry_price=1.2400, ttl_s=3600))
    await rig.step()
    assert roles(rig) == ["ENTRY", "STOP_LOSS"]

    assert rig.engine.kill("operator said so", flatten=False, source="test")
    assert rig.engine.halts.level() is HaltLevel.EMERGENCY_HALT
    await rig.timer()
    assert roles(rig) == ["STOP_LOSS"]  # the resting entry is gone, the position keeps its stop
    rig.plan("alpha", "GBP_USD", buy())
    await rig.step()
    assert entry_decisions(rig)["HALTED"] == 1

    assert rig.engine.kill("flatten too", flatten=True, source="test")  # escalation is accepted
    assert not rig.engine.kill("again", flatten=True, source="test")  # repeating it changes nothing
    await rig.timer()
    assert roles(rig) == ["FLATTEN", "STOP_LOSS"]
    await rig.step()
    assert rig.paper.is_flat and await rig.broker().open_orders() == []
    assert [a.severity for a in rig.notifier.alerts if a.code == "KILL_SWITCH"] == [Severity.CRITICAL] * 2

    assert rig.engine.resume(None, source="test") == [KILL_KEY]
    assert rig.engine.halts.level() is HaltLevel.NONE
    rig.plan("alpha", "GBP_USD", buy())
    await rig.steps(2)
    assert rig.paper.ledger.position("alpha", "GBP_USD") is not None
    actions = [r.payload.get("action") for r in rig.journal.records if r.type == "KILL_SWITCH"]
    assert actions.count("engage") == 3 and "resume" in actions


async def test_manual_halts_are_scoped() -> None:
    rig = await EngineRig().start()
    key = rig.engine.halt(scope=HaltScope.SYMBOL, target="EUR_USD", reason="rumours", source="test")
    assert key == manual_key(HaltScope.SYMBOL, "EUR_USD")
    rig.plan("alpha", "EUR_USD", buy())
    rig.plan("alpha", "GBP_USD", buy())
    await rig.steps(2)
    assert rig.paper.ledger.position("alpha", "EUR_USD") is None
    assert rig.paper.ledger.position("alpha", "GBP_USD") is not None
    with pytest.raises(ValueError, match="unknown strategy"):
        rig.engine.halt(scope=HaltScope.STRATEGY, target="nope", reason="x", source="test")
    with pytest.raises(ValueError, match="no active halt"):
        rig.engine.resume("nope", source="test")
    assert rig.engine.resume(key, source="test") == [key]


async def test_stale_feed_blocks_entries_on_that_symbol_until_quotes_return() -> None:
    rig = await EngineRig().start()
    await rig.step()
    for _ in range(5):  # GBP keeps ticking, the other two go quiet for 25 seconds
        await rig.tick("GBP_USD", advance=5)
    await rig.timer()
    assert rig.engine.halts.is_set(feed_key("EUR_USD")) and rig.engine.halts.is_set(feed_key("USD_JPY"))
    assert not rig.engine.halts.is_set(feed_key("GBP_USD"))
    assert rig.codes().count("FEED_STALE") == 2

    for _ in range(4):  # quotes return; the halt holds until they have been steady for a while
        await rig.tick("EUR_USD", advance=5)
        await rig.timer()
    assert rig.engine.halts.is_set(feed_key("USD_JPY"))
    assert not rig.engine.halts.is_set(feed_key("EUR_USD"))
    assert "FEED_RECOVERED" in rig.codes()


async def test_no_staleness_alarm_while_the_market_is_closed() -> None:
    rig = await EngineRig().start()
    rig.clock.set(datetime(2026, 3, 14, 12, 0, tzinfo=UTC))  # Saturday
    await rig.timer()
    assert rig.engine.halts.active() == [] and rig.engine.feed_age_s() is None


async def test_feed_disconnect_is_a_global_entry_halt_until_reconnected() -> None:
    rig = await EngineRig().start()
    rig.engine.on_feed_status(FeedStatus("oanda", False, rig.clock.now(), "stream closed"))
    assert rig.engine.halts.level() is HaltLevel.HALT_NEW_ENTRIES
    rig.plan("alpha", "EUR_USD", buy())
    await rig.step()
    assert entry_decisions(rig) == {"HALTED": 1}
    rig.engine.on_feed_status(FeedStatus("oanda", True, rig.clock.now(), "resubscribed"))
    assert not rig.engine.halts.is_set(FEED_LINK_KEY)
    assert {"FEED_DISCONNECTED", "FEED_RECONNECTED"} <= set(rig.codes())


async def test_gap_in_the_bars_halts_entries_until_enough_clean_bars_arrive() -> None:
    rig = await EngineRig().start()
    await rig.step()
    rig.t += 5 * M5  # twenty-five minutes of bars never arrive
    await rig.step()
    assert all(rig.engine.halts.is_set(gap_key(s)) for s in rig.SYMBOLS)
    assert rig.codes().count("DATA_GAP") == 3
    await rig.steps(5)
    assert rig.engine.halts.is_set(gap_key("EUR_USD"))
    await rig.step()  # the sixth clean bar
    assert not any(rig.engine.halts.is_set(gap_key(s)) for s in rig.SYMBOLS)


async def test_daily_loss_breaker_halts_entries_for_the_day_only() -> None:
    def tight(raw: dict[str, Any]) -> None:
        raw["risk"]["breakers"] = {"daily_loss_pct": 0.2}

    rig = await EngineRig(tight).start()
    await open_position(rig)
    await rig.step({"EUR_USD": 1.0960})  # -40 pips on ~59k units: more than 0.2 % of equity
    halt = rig.engine.halts.get(daily_loss_key("paper"))
    assert halt is not None and halt.level is HaltLevel.HALT_ENTRIES_TODAY
    assert rig.paper.ledger.position("alpha", "EUR_USD") is not None  # not configured to flatten
    assert "DAILY_LOSS" in rig.codes()
    rig.plan("alpha", "GBP_USD", buy())
    await rig.step()
    assert entry_decisions(rig)["HALTED"] == 1
    assert not rig.engine.halts.is_set(daily_loss_key("shadow"))  # the other book is untouched

    rig.clock.set(datetime(2026, 3, 10, 21, 0, 1, tzinfo=UTC))  # past the 17:00 New York rollover
    await rig.timer()
    assert not rig.engine.halts.is_set(daily_loss_key("paper"))
    assert "EOD_SUMMARY" in rig.codes() and "EOD" in rig.journal_types()


async def test_max_drawdown_flattens_the_book_and_needs_an_operator_to_resume() -> None:
    def tight(raw: dict[str, Any]) -> None:
        raw["risk"]["breakers"] = {"daily_loss_pct": 0.19, "max_drawdown_pct": 0.2}

    rig = await EngineRig(tight).start()
    await open_position(rig)
    await rig.step({"EUR_USD": 1.0960})
    halt = rig.engine.halts.get(drawdown_key("paper"))
    assert halt is not None and halt.level is HaltLevel.FLATTEN_AND_HALT
    await rig.step()
    assert rig.paper.is_flat
    [trade] = rig.store.trades(book="paper")
    assert trade.exit_reason == "max_drawdown"

    await rig.steps(3)  # it stays halted: time alone does not clear a drawdown stop
    assert rig.engine.halts.is_set(drawdown_key("paper"))
    assert rig.engine.resume(None, source="test") == []  # a blanket resume does not touch breakers
    assert rig.engine.resume(drawdown_key("paper"), source="test") == [drawdown_key("paper")]
    await rig.steps(2)
    assert not rig.engine.halts.is_set(drawdown_key("paper"))  # re-armed from the current equity


async def test_unreachable_venue_halts_entries_until_the_link_recovers() -> None:
    rig = await EngineRig().start()
    await open_position(rig)
    rig.broker().faults.fail("positions", lambda: TransientBrokerError("connection reset"), times=100)
    rig.broker().faults.fail("open_orders", lambda: TransientBrokerError("connection reset"), times=100)
    await rig.paper.reconcile()
    halt = rig.engine.halts.get(broker_key("paper"))
    assert halt is not None and halt.level is HaltLevel.HALT_NEW_ENTRIES
    assert "BROKER_LINK_DOWN" in rig.codes()
    rig.plan("alpha", "GBP_USD", buy())
    await rig.step()
    assert entry_decisions(rig)["HALTED"] == 1
    assert roles(rig) == ["STOP_LOSS"]  # the resting stop at the venue still protects the position

    rig.broker().faults.clear()
    await rig.paper.reconcile()
    assert not rig.engine.halts.is_set(broker_key("paper"))
    assert "BROKER_LINK_RESTORED" in rig.codes()


async def test_positions_are_closed_before_the_weekend_when_configured() -> None:
    def weekend(raw: dict[str, Any]) -> None:
        raw["books"] = {"paper": {"weekend_flatten_min": 30}}
        raw["data"]["guard"] = {"max_gap_bars": 100_000}

    rig = await EngineRig(weekend).start()
    await open_position(rig)
    rig.t = datetime(2026, 3, 13, 20, 20, tzinfo=UTC)  # Friday; the week closes at 21:00 UTC
    await rig.step()
    assert rig.paper.ledger.position("alpha", "EUR_USD") is not None  # 35 minutes left: not yet
    await rig.step()
    assert "WEEKEND_FLATTEN" in rig.codes()
    await rig.step()
    assert rig.paper.is_flat
    assert rig.codes().count("WEEKEND_FLATTEN") == 1


async def test_news_blackout_blocks_entries_and_a_stale_calendar_can_halt(tmp_path: Path) -> None:
    calendar = tmp_path / "news.yaml"
    calendar.write_text(
        yaml.safe_dump(
            {
                "valid_until": "2026-03-10T09:30:00Z",
                "events": [
                    {"ts": "2026-03-10T09:10:00Z", "currencies": ["USD"], "impact": "high", "title": "CPI"}
                ],
            }
        )
    )

    def with_news(raw: dict[str, Any]) -> None:
        raw["news"] = {"calendar_file": str(calendar), "stale_policy": "halt_entries"}

    rig = await EngineRig(with_news).start()
    rig.plan("alpha", "EUR_USD", buy())
    await rig.step()  # 09:05, inside the 15-minute window before the release
    assert entry_decisions(rig) == {"NEWS_BLACKOUT": 1}
    state = rig.engine.market.regime("EUR_USD", Timeframe.M5)
    assert state is not None and state.regime is Regime.NEWS_BLACKOUT

    rig.t = datetime(2026, 3, 10, 9, 30, tzinfo=UTC)
    await rig.step()  # the calendar has run out: entries stop rather than trade through unknown events
    assert rig.engine.halts.is_set(NEWS_KEY) and "NEWS_CALENDAR_STALE" in rig.codes()


async def test_edge_decay_quarantines_a_losing_strategy_and_probation_trades_smaller() -> None:
    def quick(raw: dict[str, Any]) -> None:
        raw["risk"]["health"] = {"window_trades": 5, "min_trades": 3, "probation_trades": 3}
        raw["risk"]["breakers"] = {"daily_loss_pct": 40.0, "max_drawdown_pct": 50.0}

    rig = await EngineRig(quick).start()
    sizes: list[Decimal] = []
    for _ in range(3):  # three stop-outs in a row
        await open_position(rig)
        pos = rig.paper.ledger.position("alpha", "EUR_USD")
        assert pos is not None
        sizes.append(pos.qty)
        await rig.step(via={"EUR_USD": rig.prices["EUR_USD"] - 0.0060})
        assert rig.paper.is_flat
    assert rig.engine.health.state("alpha") is HealthState.QUARANTINED
    assert "STRATEGY_HEALTH" in rig.codes() and "HEALTH" in rig.journal_types()
    rig.plan("alpha", "EUR_USD", buy())
    await rig.step()
    assert entry_decisions(rig)["STRATEGY_QUARANTINED"] == 1

    assert rig.engine.reinstate("alpha", source="test")
    assert rig.engine.health.state("alpha") is HealthState.PROBATION
    await open_position(rig)
    pos = rig.paper.ledger.position("alpha", "EUR_USD")
    assert pos is not None and pos.qty < sizes[0] / 2  # probation trades at a fraction of the size


# ---------------------------------------------------------------------------
# restarts
# ---------------------------------------------------------------------------


async def test_crash_restart_restores_positions_orders_breakers_and_manual_halts() -> None:
    rig = await EngineRig().start()
    await open_position(rig, target_pips=100)
    pos = rig.paper.ledger.position("alpha", "EUR_USD")
    assert pos is not None
    rig.engine.halt(scope=HaltScope.SYMBOL, target="GBP_USD", reason="operator", source="test")
    rig.engine.on_feed_status(FeedStatus("feed", False, rig.clock.now(), "down"))
    before = (rig.paper.ledger.cash, rig.paper.breakers.day_start_equity, rig.paper.breakers.peak_equity)

    again = await rig.restarted().start()  # no shutdown: the old process simply vanished
    restored = again.paper.ledger.position("alpha", "EUR_USD")
    assert restored is not None and restored.qty == pos.qty and restored.stop_loss == pos.stop_loss
    assert roles(again) == ["STOP_LOSS", "TAKE_PROFIT"]
    assert len(await again.broker().open_orders()) == 2  # the simulated venue came back with its orders
    after = (again.paper.ledger.cash, again.paper.breakers.day_start_equity, again.paper.breakers.peak_equity)
    assert after == before
    report = again.paper.reconciler.last_report
    assert report is not None and report.clean
    assert again.engine.halts.is_set(manual_key(HaltScope.SYMBOL, "GBP_USD"))  # operator halts survive
    assert not again.engine.halts.is_set(FEED_LINK_KEY)  # condition halts are re-derived, not inherited
    assert "UNMANAGED_POSITION" not in again.codes()

    await again.step(via={"EUR_USD": 1.0940})  # life goes on: the restored stop does its job
    assert again.paper.is_flat
    assert len(again.store.trades(book="paper")) == 1


async def test_kill_switch_survives_a_restart() -> None:
    rig = await EngineRig().start()
    rig.engine.kill("stay down", flatten=False, source="test")
    await rig.engine.shutdown()
    again = await rig.restarted().start()
    assert again.engine.halts.level() is HaltLevel.EMERGENCY_HALT
    started = [a for a in again.notifier.alerts if a.code == "ENGINE_STARTED"]
    assert started[0].severity is Severity.WARNING and "EMERGENCY_HALT" in started[0].message


async def test_position_of_a_strategy_that_no_longer_runs_is_reported() -> None:
    rig = await EngineRig().start()
    await open_position(rig)

    def without_alpha(raw: dict[str, Any]) -> None:
        raw["strategies"][0]["enabled"] = False
        raw["strategies"][1]["mode"] = "paper"

    again = await rig.restarted(without_alpha).start()
    assert "UNMANAGED_POSITION" in again.codes()
    assert roles(again) == ["STOP_LOSS"]  # still protected


# ---------------------------------------------------------------------------
# hot reload
# ---------------------------------------------------------------------------


def write(path: Path, raw: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(raw))
    return path


async def test_reload_applies_risk_policy_changes_and_flags_loosened_limits(tmp_path: Path) -> None:
    rig = await EngineRig().start()
    version = rig.engine.policy_version
    await open_position(rig, "EUR_USD")
    first = rig.paper.ledger.position("alpha", "EUR_USD")
    assert first is not None

    raw = rig.raw
    raw["risk"]["sizing"] = {"risk_per_trade_pct": 0.25}
    raw["risk"]["exposure"] = {"max_open_positions": 10}
    plan = rig.engine.reload(write(tmp_path / "config.yaml", raw), source="test")
    assert plan.applicable and "risk.sizing.risk_per_trade_pct" in plan.changed
    assert any(item.startswith("risk.exposure.max_open_positions") for item in plan.loosened)
    assert rig.engine.policy_version != version
    reloaded = [a for a in rig.notifier.alerts if a.code == "CONFIG_RELOADED"]
    assert reloaded[0].severity is Severity.WARNING and "LOOSENED" in reloaded[0].message

    await open_position(rig, "GBP_USD")
    second = rig.paper.ledger.position("alpha", "GBP_USD")
    assert second is not None
    # Same stop distance, same pip value, half the risk per trade: half the quantity.
    assert 0.48 < float(second.qty / first.qty) < 0.52
    decision = [r for r in rig.journal.records if r.type == "DECISION"][-1]
    assert decision.payload["policy_version"] == rig.engine.policy_version


async def test_reload_refuses_structural_changes_and_invalid_files(tmp_path: Path) -> None:
    rig = await EngineRig().start()
    version = rig.engine.policy_version

    structural = yaml.safe_load(yaml.safe_dump(rig.raw))
    structural["strategies"][0]["timeframe"] = "M15"
    structural["risk"]["sizing"] = {"risk_per_trade_pct": 0.9}
    plan = rig.engine.reload(write(tmp_path / "a.yaml", structural), source="test")
    assert not plan.applicable and any("strategies.alpha.timeframe" in b for b in plan.blocked)

    broken = tmp_path / "b.yaml"
    broken.write_text("risk: [unclosed")
    assert rig.engine.reload(broken, source="test").error

    bad_params = yaml.safe_load(yaml.safe_dump(rig.raw))
    bad_params["strategies"][0]["params"] = {"no_such_parameter": 1}
    bad_params["risk"]["sizing"] = {"risk_per_trade_pct": 0.9}
    plan = rig.engine.reload(write(tmp_path / "c.yaml", bad_params), source="test")
    assert not plan.applicable and "invalid params" in plan.error

    # Nothing was applied, not even the valid parts of the refused files.
    assert rig.engine.policy_version == version
    assert rig.engine.config.risk.sizing.risk_per_trade_pct == 0.5
    assert rig.codes().count("CONFIG_RELOAD_REFUSED") == 3


async def test_reload_can_disable_a_strategy_which_keeps_managing_its_position(tmp_path: Path) -> None:
    rig = await EngineRig().start()
    await open_position(rig)
    raw = rig.raw
    raw["strategies"][0]["enabled"] = False
    plan = rig.engine.reload(write(tmp_path / "config.yaml", raw), source="test")
    assert plan.applicable and plan.disabled_strategies == ("alpha",)

    rig.plan("alpha", "GBP_USD", buy())
    rig.plan("alpha", "EUR_USD", move_stop(1.0970), close_position())
    await rig.step()
    assert entry_decisions(rig)["STRATEGY_DISABLED"] == 1
    pos = rig.paper.ledger.position("alpha", "EUR_USD")
    assert pos is not None and pos.stop_loss == Decimal("1.09700")  # it may still tighten its stop
    await rig.steps(2)
    assert rig.paper.is_flat  # and close its position


class TunableNotifier(CollectingNotifier):
    """A notifier whose limits can be changed while it runs, as the real dispatcher's can."""

    def __init__(self) -> None:
        super().__init__()
        self.limits: list[AlertsConfig] = []

    def update_config(self, cfg: AlertsConfig) -> None:
        self.limits.append(cfg)


async def test_reload_hands_new_alert_limits_to_the_notifier_but_not_new_sinks(tmp_path: Path) -> None:
    notifier = TunableNotifier()
    rig = await EngineRig(notifier=notifier).start()
    raw = rig.raw
    raw["alerts"] = {"max_per_minute": 5, "dedup_window_s": 10.0}
    plan = rig.engine.reload(write(tmp_path / "config.yaml", raw), source="test")
    assert plan.applicable and plan.loosened == ()
    assert [(c.max_per_minute, c.dedup_window_s) for c in notifier.limits] == [(5, 10.0)]

    # The sinks are built once, at start-up: saying "reloaded" would be a lie.
    raw["alerts"]["sinks"] = [{"type": "log", "min_severity": "error"}]
    plan = rig.engine.reload(write(tmp_path / "config.yaml", raw), source="test")
    assert not plan.applicable
    assert "alerts.sinks (read only when the engine starts)" in plan.blocked
    assert len(notifier.limits) == 1 and rig.engine.config.alerts.sinks[0].min_severity is Severity.INFO


def mean_reverting_alpha(raw: dict[str, Any]) -> None:
    raw["strategies"][0]["type"] = "mean_reversion"


async def test_reloaded_strategy_parameters_rebuild_the_indicators_from_history(tmp_path: Path) -> None:
    rig = await EngineRig(mean_reverting_alpha).start(warm=120)
    await rig.steps(2)
    strategy = rig.engine.strategies["alpha"]
    assert strategy.primed("EUR_USD") and strategy.primed("GBP_USD")

    raw = rig.raw
    raw["strategies"][0]["params"] = {"lookback": 20, "rsi_period": 7}
    plan = rig.engine.reload(write(tmp_path / "config.yaml", raw), source="test")
    assert plan.applicable and plan.changed == ("strategies.alpha.params",)
    assert strategy.params.lookback == 20  # type: ignore[attr-defined]
    # Nothing computed with the old windows is kept ...
    assert not strategy.primed("EUR_USD")
    # ... and the bars already in memory warm the new ones up on the very next close.
    await rig.step()
    assert strategy.primed("EUR_USD") and strategy.primed("GBP_USD")


async def test_reload_refuses_parameters_that_look_back_further_than_the_history_kept(
    tmp_path: Path,
) -> None:
    rig = await EngineRig(mean_reverting_alpha).start()
    raw = yaml.safe_load(yaml.safe_dump(rig.raw))
    raw["strategies"][0]["params"] = {"max_hold_bars": 600}
    raw["risk"]["sizing"] = {"risk_per_trade_pct": 0.9}
    plan = rig.engine.reload(write(tmp_path / "config.yaml", raw), source="test")
    assert not plan.applicable and "data.history_bars keeps only 500" in plan.error
    assert rig.engine.config.risk.sizing.risk_per_trade_pct == 0.5
    assert rig.engine.strategies["alpha"].params.max_hold_bars == 48  # type: ignore[attr-defined]


def test_a_strategy_that_looks_back_further_than_the_history_kept_cannot_be_started() -> None:
    """A time stop 600 bars out can never fire when only 500 bars are kept."""

    def greedy(raw: dict[str, Any]) -> None:
        raw["strategies"][0].update(type="mean_reversion", params={"max_hold_bars": 600})

    with pytest.raises(ConfigError, match=r"alpha looks back over 601 closed M5 bars"):
        EngineRig(greedy)


async def test_the_time_of_the_last_entry_order_reaches_the_strategy_and_survives_a_restart() -> None:
    def context(symbol: str = "EUR_USD") -> StrategyContext:
        return [ctx for bar, _regime, ctx in Scripted.seen["alpha"] if bar.symbol == symbol][-1]

    rig = await EngineRig().start()
    await rig.step()
    assert rig.paper.oms.last_entry_ts("alpha", "EUR_USD") is None and context().last_entry_ts is None

    await open_position(rig)
    stamp = rig.paper.oms.last_entry_ts("alpha", "EUR_USD")
    (entry,) = [o for o in rig.store.recent_orders("paper") if o.role is OrderRole.ENTRY]
    assert stamp is not None and stamp == entry.created_ts
    assert context().last_entry_ts == stamp
    # It is kept per strategy, per symbol and per book.
    assert context("GBP_USD").last_entry_ts is None
    assert rig.paper.oms.last_entry_ts("beta", "EUR_USD") is None
    assert rig.shadow.oms.last_entry_ts("alpha", "EUR_USD") is None

    rig.plan("alpha", "EUR_USD", close_position())
    await rig.steps(2)
    assert rig.paper.is_flat

    # The trade is over and the process restarts: the order record still says when it was entered.
    again = await rig.restarted().start()
    assert again.paper.oms.last_entry_ts("alpha", "EUR_USD") == stamp
    await again.step()
    assert context().last_entry_ts == stamp and context().position is None


# ---------------------------------------------------------------------------
# guards at construction, introspection
# ---------------------------------------------------------------------------


async def test_opposing_positions_need_a_hedging_venue() -> None:
    def hedged(raw: dict[str, Any]) -> None:
        raw["risk"]["exposure"] = {"allow_opposing_positions": True}

    with pytest.raises(ConfigError, match="hedging venue"):
        EngineRig(hedged)


async def test_second_strategy_may_not_take_the_other_side_of_a_netted_symbol() -> None:
    def two(raw: dict[str, Any]) -> None:
        raw["strategies"][1].update(mode="paper", timeframe="M5", regime_timeframe=None, capital_weight=0.3)

    rig = await EngineRig(two).start()
    await open_position(rig, strategy="alpha")
    rig.plan("beta", "EUR_USD", sell())
    await rig.step()
    assert entry_decisions(rig, "beta") == {"OPPOSING_POSITION": 1}


async def test_status_and_heartbeat_are_serialisable_and_complete() -> None:
    rig = await EngineRig().start()
    await open_position(rig)
    status = rig.engine.status()
    text = dumps(status)
    assert '"alpha"' in text and '"EUR_USD"' in text
    book = status["books"]["paper"]
    assert book["positions"][0]["symbol"] == "EUR_USD" and book["halt_level"] == "NONE"
    assert status["strategies"]["alpha"]["health"] == "HEALTHY"
    assert status["market"]["EUR_USD"]["regimes"]["M5"] != "UNKNOWN"
    beat = rig.engine.heartbeat()
    assert beat["running"] and beat["store_ok"] and beat["books"]["paper"]["open_positions"] == 1
    assert beat["feed_age_s"] is not None and beat["feed_age_s"] < 5
    dumps(beat)


async def test_unprotected_halt_cannot_be_cleared_while_the_position_is_still_open() -> None:
    rig = await EngineRig().start()
    rig.broker().faults.fail(
        "submit_order",
        lambda: BrokerRejectError("no", code="REJECTED"),
        times=10_000,
        when=lambda r: r.reduce_only,
    )
    await open_position(rig)
    assert rig.engine.halts.is_set(unprotected_key("paper"))
    assert Severity.CRITICAL in [a.severity for a in rig.notifier.alerts if a.code == "UNPROTECTED_POSITION"]
    with pytest.raises(ValueError, match="cannot be cleared"):
        rig.engine.resume(unprotected_key("paper"), source="test")
    rig.broker().faults.clear()
    rig.clock.advance(6)
    await rig.step()
    await rig.step()
    assert rig.paper.is_flat
    assert rig.engine.resume(unprotected_key("paper"), source="test") == [unprotected_key("paper")]


def test_intent_types_cover_the_router() -> None:
    # The book routes on these four; a fifth would need an explicit decision.
    assert {t.value for t in IntentType} == {"ENTRY", "EXIT", "REDUCE", "MODIFY_PROTECTION"}
