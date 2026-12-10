"""Order manager, gateway and simulated venue under normal and hostile conditions."""

from __future__ import annotations

import asyncio
import random
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from tests.exec_helpers import BOOK, CASH, Recorder, Rig, nosleep
from tests.helpers import T0, make_config
from tradesys.core.clock import SimClock
from tradesys.core.errors import (
    BrokerRejectError,
    InvalidTransition,
    RateLimited,
    TransientBrokerError,
    UnknownOrderOutcome,
)
from tradesys.core.types import (
    HaltLevel,
    IntentType,
    Order,
    OrderRole,
    OrderStatus,
    OrderType,
    Quote,
    Severity,
    Side,
    TimeInForce,
)
from tradesys.execution import state_machine as sm
from tradesys.execution.broker.base import BrokerOrderState, OrderRequest
from tradesys.execution.broker.paper import PaperBroker
from tradesys.execution.gateway import BrokerGateway
from tradesys.execution.oms import OrderManager, unprotected_key
from tradesys.execution.rate_limit import TokenBucket
from tradesys.persistence.store import Store
from tradesys.portfolio.ledger import Ledger

S = OrderStatus


def D(value: str) -> Decimal:
    return Decimal(value)


def assert_protected(rig: Rig, strategy: str = "trend", symbol: str = "EUR_USD") -> Order:
    """The core invariant: exactly one confirmed working stop, sized to the position."""
    pos = rig.ledger.position(strategy, symbol)
    assert pos is not None, "expected an open position"
    stops = [o for o in rig.oms.orders_for(strategy, symbol) if o.role is OrderRole.STOP_LOSS]
    assert len(stops) == 1, f"expected exactly one stop, found {len(stops)}"
    stop = stops[0]
    assert stop.is_working and stop.reduce_only
    assert stop.remaining_qty == abs(pos.qty)
    assert stop.stop_price == pos.stop_loss
    assert stop.side is (Side.SELL if pos.qty > 0 else Side.BUY)
    return stop


# ---------------------------------------------------------------------------
# state machine
# ---------------------------------------------------------------------------


def _order(qty: str = "10000") -> Order:
    return Order(
        order_id="ts-E-0000000000000000000001",
        idempotency_key="k",
        book=BOOK,
        strategy_id="trend",
        symbol="EUR_USD",
        side=Side.BUY,
        order_type=OrderType.MARKET,
        role=OrderRole.ENTRY,
        qty=D(qty),
        created_ts=T0,
        updated_ts=T0,
    )


def test_state_machine_follows_the_lifecycle_and_refuses_illegal_moves() -> None:
    order = _order()
    assert sm.transition(order, S.PENDING_SUBMIT, T0) is S.CREATED
    sm.transition(order, S.SUBMITTED, T0)
    with pytest.raises(InvalidTransition):
        sm.transition(order, S.CREATED, T0)
    with pytest.raises(InvalidTransition):
        sm.transition(order, S.PENDING_SUBMIT, T0)
    sm.transition(order, S.CANCELED, T0, "operator")
    assert order.reason == "operator" and order.is_terminal
    for target in S:
        if target is not S.CANCELED:
            with pytest.raises(InvalidTransition):
                sm.transition(order, target, T0)
    # every terminal state is a dead end, and REJECTED is impossible after a fill
    for status in S:
        if status.is_terminal:
            assert sm.TRANSITIONS[status] == frozenset()
    assert S.REJECTED not in sm.TRANSITIONS[S.PARTIALLY_FILLED]


def test_state_machine_fills_average_price_and_flag_surprises() -> None:
    order = _order("10000")
    sm.transition(order, S.PENDING_SUBMIT, T0)
    sm.transition(order, S.SUBMITTED, T0)
    assert sm.apply_fill(order, D("4000"), D("1.1000"), T0) == (S.SUBMITTED, False)
    assert order.status is S.PARTIALLY_FILLED
    assert sm.apply_fill(order, D("6000"), D("1.1010"), T0) == (S.PARTIALLY_FILLED, False)
    assert order.status is S.FILLED and order.avg_fill_price == D("1.1006")

    late = _order("10000")
    sm.transition(late, S.PENDING_SUBMIT, T0)
    sm.transition(late, S.FAILED, T0, "gave up")
    previous, anomalous = sm.apply_fill(late, D("10000"), D("1.1"), T0)
    assert (previous, anomalous) == (S.FAILED, True)
    assert late.status is S.FILLED  # the venue's execution is the truth

    partial_late = _order("10000")
    sm.transition(partial_late, S.CANCELED, T0)
    assert sm.apply_fill(partial_late, D("3000"), D("1.1"), T0) == (S.CANCELED, True)
    assert partial_late.status is S.CANCELED and partial_late.filled_qty == D("3000")


# ---------------------------------------------------------------------------
# token bucket and gateway
# ---------------------------------------------------------------------------


async def test_token_bucket_spaces_calls_and_respects_the_wait_budget() -> None:
    now = [0.0]
    slept: list[float] = []

    async def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    bucket = TokenBucket(rate_per_s=2.0, burst=2, monotonic=lambda: now[0], sleep=sleep)
    await bucket.acquire(1.0)
    await bucket.acquire(1.0)
    assert slept == []
    await bucket.acquire(1.0)  # third call must wait for a refill: 1 token at 2/s
    assert slept == [pytest.approx(0.5)]
    with pytest.raises(RateLimited):
        await bucket.acquire(0.1)
    bucket.penalize(3.0)  # the venue said "slow down"
    assert bucket.wait_time() == pytest.approx(3.5)  # the freeze, then one refill interval
    now[0] += 3.0
    assert bucket.try_acquire() is False  # penalty emptied the bucket; it refills from zero
    now[0] += 0.5
    assert bucket.try_acquire() is True


class _ScriptedAdapter:
    """Adapter whose calls follow a script of results / exceptions."""

    name = "scripted"
    is_simulated = True

    def __init__(self, script: list[Any]) -> None:
        self.script = script
        self.calls = 0

    async def _next(self) -> Any:
        self.calls += 1
        item = self.script.pop(0)
        if item == "hang":
            await asyncio.sleep(3600)
        if isinstance(item, Exception):
            raise item
        return item

    async def submit_order(self, request: OrderRequest) -> Any:
        return await self._next()

    async def positions(self) -> Any:
        return await self._next()


def _gateway(
    script: list[Any], **overrides: Any
) -> tuple[BrokerGateway, _ScriptedAdapter, list[tuple[bool, str]]]:
    def mutate(raw: dict[str, Any]) -> None:
        raw["execution"] = {"request_timeout_s": 0.05, **overrides}

    health: list[tuple[bool, str]] = []
    adapter = _ScriptedAdapter(script)
    gateway = BrokerGateway(
        adapter,  # type: ignore[arg-type]
        make_config(mutate).execution,
        sleep=nosleep,
        rng=random.Random(7),
        on_health=lambda ok, detail: health.append((ok, detail)),
    )
    return gateway, adapter, health


_REQUEST = OrderRequest("ts-E-1", "EUR_USD", Side.BUY, D("1000"), OrderType.MARKET, TimeInForce.FOK)


async def test_gateway_retries_reads_but_never_a_timed_out_submission() -> None:
    gateway, adapter, _ = _gateway([TransientBrokerError("reset"), "hang", ["positions"]])
    assert await gateway.positions() == ["positions"]  # two failures absorbed, third attempt answers
    assert adapter.calls == 3 and gateway.retries == 2

    gateway, adapter, _ = _gateway(["hang", "should never be requested"])
    with pytest.raises(UnknownOrderOutcome):
        await gateway.submit_order(_REQUEST)
    assert adapter.calls == 1  # not sent a second time


async def test_gateway_retries_submissions_that_provably_never_left() -> None:
    gateway, adapter, _ = _gateway(
        [TransientBrokerError("connect refused"), RateLimited("429", retry_after_s=0.2), "ok"]
    )
    assert await gateway.submit_order(_REQUEST) == "ok"
    assert adapter.calls == 3

    gateway, adapter, _ = _gateway([BrokerRejectError("no margin", code="INSUFFICIENT_MARGIN"), "unused"])
    with pytest.raises(BrokerRejectError):
        await gateway.submit_order(_REQUEST)
    assert adapter.calls == 1  # a business rejection is final


async def test_gateway_reports_link_health_transitions() -> None:
    failures = [TransientBrokerError("down")] * 4
    gateway, _, health = _gateway([*failures, ["ok"]])
    with pytest.raises(TransientBrokerError):
        await gateway.positions()
    assert gateway.healthy is False and health == [(False, "positions: down")]
    assert await gateway.positions() == ["ok"]
    assert gateway.healthy is True and health[-1] == (True, "venue link restored")


# ---------------------------------------------------------------------------
# simulated venue
# ---------------------------------------------------------------------------


async def test_paper_venue_never_fills_on_the_quote_that_preceded_the_order() -> None:
    rig = Rig()
    await rig.quote("EUR_USD", 1.1000)
    request = OrderRequest("ts-E-a", "EUR_USD", Side.BUY, D("1000"), OrderType.MARKET, TimeInForce.FOK)
    result = await rig.broker.submit_order(request)
    assert result.state is BrokerOrderState.WORKING and result.fills == ()
    assert rig.broker.net_qty("EUR_USD") == 0
    rig.clock.advance(1)
    assert rig.broker.on_quote(Quote("EUR_USD", rig.clock.now(), 1.1010, 1.1011)) is True
    batch = await rig.broker.activity_since("")
    assert [(f.qty, f.price) for f in batch.fills] == [(D("1000"), D("1.10110"))]  # next quote's ask


async def test_paper_venue_stop_gapping_through_fills_at_the_worse_price() -> None:
    rig = Rig(mutate=lambda raw: raw["instruments"][0]["sim"].update(slippage_pips=0.5))
    await rig.quote("EUR_USD", 1.1000)
    await rig.broker.submit_order(
        OrderRequest("ts-E-a", "EUR_USD", Side.BUY, D("1000"), OrderType.MARKET, TimeInForce.FOK)
    )
    rig.clock.advance(1)
    rig.broker.on_quote(Quote("EUR_USD", rig.clock.now(), 1.1000, 1.1001))
    await rig.broker.submit_order(
        OrderRequest(
            "ts-S-a",
            "EUR_USD",
            Side.SELL,
            D("1000"),
            OrderType.STOP,
            TimeInForce.GTC,
            stop_price=D("1.0950"),
            reduce_only=True,
        )
    )
    rig.clock.advance(1)
    assert rig.broker.on_quote(Quote("EUR_USD", rig.clock.now(), 1.0960, 1.0961)) is False  # not triggered
    rig.clock.advance(1)
    rig.broker.on_quote(Quote("EUR_USD", rig.clock.now(), 1.0920, 1.0921))  # gap through the stop
    fills = (await rig.broker.activity_since("")).fills
    assert fills[0].price == D("1.10015")  # market buy: ask 1.1001 + 0.5 pip
    assert fills[1].price == D("1.09195")  # stop: the gapped bid 1.0920, not the stop 1.0950, minus 0.5 pip
    assert rig.broker.net_qty("EUR_USD") == 0


async def test_paper_venue_limit_orders_and_reduce_only_clipping() -> None:
    rig = Rig()
    await rig.quote("EUR_USD", 1.1000)
    await rig.broker.submit_order(
        OrderRequest(
            "ts-E-a",
            "EUR_USD",
            Side.BUY,
            D("5000"),
            OrderType.LIMIT,
            TimeInForce.GTC,
            limit_price=D("1.0990"),
        )
    )
    rig.clock.advance(1)
    assert (
        rig.broker.on_quote(Quote("EUR_USD", rig.clock.now(), 1.0990, 1.0991)) is False
    )  # ask above the limit
    rig.clock.advance(1)
    assert rig.broker.on_quote(Quote("EUR_USD", rig.clock.now(), 1.0985, 1.0986)) is True
    assert (await rig.broker.activity_since("")).fills[0].price == D("1.0990")  # no price improvement assumed

    # A reduce-only order larger than the position closes the position and nothing more.
    await rig.broker.submit_order(
        OrderRequest(
            "ts-X-a", "EUR_USD", Side.SELL, D("8000"), OrderType.MARKET, TimeInForce.IOC, reduce_only=True
        )
    )
    rig.clock.advance(1)
    rig.broker.on_quote(Quote("EUR_USD", rig.clock.now(), 1.0985, 1.0986))
    assert rig.broker.net_qty("EUR_USD") == 0
    order = await rig.broker.get_order("ts-X-a")
    assert order is not None and order.filled_qty == D("5000") and order.state is BrokerOrderState.CANCELED

    with pytest.raises(BrokerRejectError, match="nothing to reduce"):
        await rig.broker.submit_order(
            OrderRequest(
                "ts-X-b", "EUR_USD", Side.SELL, D("1000"), OrderType.MARKET, TimeInForce.IOC, reduce_only=True
            )
        )
    with pytest.raises(BrokerRejectError, match="already used"):
        await rig.broker.submit_order(
            OrderRequest("ts-X-a", "EUR_USD", Side.BUY, D("1000"), OrderType.MARKET, TimeInForce.IOC)
        )


async def test_paper_venue_rejects_orders_while_the_market_is_closed() -> None:
    saturday = T0 + timedelta(days=4)
    rig = Rig(clock=SimClock(saturday))
    with pytest.raises(BrokerRejectError, match="closed"):
        await rig.broker.submit_order(
            OrderRequest("ts-E-a", "EUR_USD", Side.BUY, D("1000"), OrderType.MARKET, TimeInForce.FOK)
        )


async def test_paper_venue_state_survives_a_restart() -> None:
    rig = Rig()
    await rig.enter("10000", target=1.1100)
    state = rig.broker.to_state()
    clone = Rig(clock=rig.clock).broker
    clone.load_state(state)
    assert clone.cash == rig.broker.cash
    assert await clone.positions() == await rig.broker.positions()
    assert await clone.open_orders() == await rig.broker.open_orders()
    assert clone.to_state() == state


# ---------------------------------------------------------------------------
# order manager: the normal path
# ---------------------------------------------------------------------------


async def test_entry_fills_on_the_next_quote_and_is_protected_immediately() -> None:
    rig = Rig()
    intent = rig.intent(stop=1.0950, target=1.1100)
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "10000", reference="1.10005"))
    assert order is not None and order.status is S.SUBMITTED and order.tif is TimeInForce.FOK
    assert rig.position_qty() == 0 and [p.qty for p in rig.oms.pending_entries()] == [D("10000")]

    await rig.quote("EUR_USD", 1.1000)  # ask 1.1001
    assert order.status is S.FILLED and order.avg_fill_price == D("1.10010")
    pos = rig.ledger.position("trend", "EUR_USD")
    assert pos is not None and pos.qty == D("10000") and pos.avg_price == D("1.10010")
    assert pos.position_id == order.position_id
    stop = assert_protected(rig)
    assert stop.order_type is OrderType.STOP and stop.stop_price == D("1.09500")
    assert await rig.venue_orders() == [("S", "SELL", D("10000")), ("T", "SELL", D("10000"))]
    assert rig.oms.pending_entries() == []
    _fill, slippage = rig.listener.fills[0]
    assert slippage == pytest.approx(0.5)  # filled half a pip above the reference price
    # written ahead of the wire, in order
    statuses = [new for oid, _, _, new, _ in rig.listener.updates if oid == order.order_id]
    assert statuses == [S.CREATED, S.PENDING_SUBMIT, S.SUBMITTED, S.FILLED]
    assert rig.store.order_events(order.order_id)[-1][1] == "FILLED"


async def test_a_replayed_intent_never_creates_a_second_order() -> None:
    rig = Rig()
    intent = rig.intent()
    first = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    second = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert first is not None and second is not None and second.order_id == first.order_id
    assert len(await rig.broker.open_orders()) == 1
    assert "DUPLICATE_ORDER_SUPPRESSED" in rig.listener.codes()
    await rig.quote("EUR_USD", 1.1000)
    assert rig.position_qty() == D("10000")  # not 20,000


async def test_stop_out_closes_the_position_cancels_the_target_and_books_the_loss() -> None:
    rig = Rig()
    await rig.enter("10000", stop=1.0950, target=1.1100)
    await rig.quote("EUR_USD", 1.0940)  # bid through the stop
    assert rig.ledger.position("trend", "EUR_USD") is None
    assert rig.working() == [] and await rig.venue_orders() == []
    trade = rig.listener.trades[0]
    assert trade.exit_reason == "stop_loss" and trade.side is Side.BUY
    assert trade.entry_price == D("1.10010") and trade.exit_price == D("1.09400")
    assert trade.pnl == D("-61.0000000")  # (1.0940 - 1.1001) * 10,000
    assert trade.initial_risk == D("51.0000000")  # (1.1001 - 1.0950) * 10,000
    assert trade.r_multiple == pytest.approx(-61 / 51)
    assert rig.ledger.cash == CASH - D("61") == rig.broker.cash
    assert rig.store.trades(book=BOOK) == [trade]
    assert rig.store.load_positions(BOOK) == []


async def test_target_hit_cancels_the_stop() -> None:
    rig = Rig()
    await rig.enter("10000", stop=1.0950, target=1.1100)
    await rig.quote("EUR_USD", 1.1105)
    assert rig.ledger.position("trend", "EUR_USD") is None
    assert await rig.venue_orders() == []
    assert rig.listener.trades[0].exit_reason == "take_profit"
    assert rig.ledger.cash == CASH + D("99") == rig.broker.cash  # (1.1100 - 1.1001) * 10,000


async def test_short_in_a_jpy_pair_converts_pnl_and_matches_the_venue() -> None:
    rig = Rig()
    await rig.enter("10000", symbol="USD_JPY", side=Side.SELL, stop=150.60, bid=150.00)
    pos = rig.ledger.position("trend", "USD_JPY")
    assert pos is not None and pos.qty == D("-10000") and pos.avg_price == D("150.000")
    stop = assert_protected(rig, symbol="USD_JPY")
    assert stop.side is Side.BUY
    await rig.quote("USD_JPY", 150.70)  # ask 150.71 through the stop: bought back at 150.71
    trade = rig.listener.trades[0]
    mid = (150.70 + 150.71) / 2
    assert float(trade.pnl) == pytest.approx(-0.71 * 10_000 / mid, rel=1e-9)
    assert rig.ledger.cash == rig.broker.cash


async def test_strategy_exit_and_partial_reduce_keep_the_stop_in_step() -> None:
    rig = Rig()
    await rig.enter("10000")
    first_stop = assert_protected(rig)

    reduce = rig.intent(side=Side.SELL, kind=IntentType.REDUCE, stop=None, reason="scale_out")
    await rig.oms.submit_exit(reduce, rig.decision(reduce, "4000"))
    assert rig.oms.exit_working("trend", "EUR_USD")
    await rig.quote("EUR_USD", 1.1020)
    assert rig.position_qty() == D("6000")
    resized = assert_protected(rig)
    assert resized.order_id != first_stop.order_id and resized.qty == D("6000")
    assert await rig.venue_orders() == [("S", "SELL", D("6000"))]

    close = rig.intent(side=Side.SELL, kind=IntentType.EXIT, stop=None, reason="time_stop")
    await rig.oms.submit_exit(close, rig.decision(close, "6000"))
    await rig.quote("EUR_USD", 1.1030)
    assert rig.ledger.position("trend", "EUR_USD") is None
    assert await rig.venue_orders() == [] and rig.working() == []
    assert rig.listener.trades[0].exit_reason == "time_stop"
    assert rig.ledger.cash == rig.broker.cash


async def test_moving_the_stop_places_the_new_one_before_removing_the_old() -> None:
    rig = Rig()
    await rig.enter("10000", stop=1.0950)
    old = assert_protected(rig)
    rig.listener.updates.clear()
    trail = rig.intent(side=Side.SELL, kind=IntentType.MODIFY_PROTECTION, stop=1.0980)
    assert await rig.oms.modify_protection(trail, rig.decision(trail, "10000", stop="1.09800"))
    new = assert_protected(rig)
    assert new.order_id != old.order_id and new.stop_price == D("1.09800")
    events = [(oid, status) for oid, _, _, status, _ in rig.listener.updates]
    assert events.index((new.order_id, S.SUBMITTED)) < events.index((old.order_id, S.CANCELED))
    assert await rig.venue_orders() == [("S", "SELL", D("10000"))]
    assert rig.store.load_positions(BOOK)[0].stop_loss == D("1.09800")


# ---------------------------------------------------------------------------
# order manager: partial fills
# ---------------------------------------------------------------------------


async def test_partially_filled_ioc_entry_is_protected_for_the_filled_quantity_only() -> None:
    rig = Rig(max_fill="4000", mutate=lambda raw: raw.update(execution={"market_tif": "IOC"}))
    order = await rig.enter("10000")
    assert order.status is S.CANCELED and order.filled_qty == D("4000")
    assert rig.position_qty() == D("4000")
    assert assert_protected(rig).qty == D("4000")
    assert rig.oms.pending_entries() == []  # the unfilled remainder no longer reserves exposure


async def test_fok_entry_without_liquidity_is_killed_and_leaves_nothing_behind() -> None:
    rig = Rig(max_fill="4000")
    order = await rig.enter("10000")
    assert order.status is S.CANCELED and order.filled_qty == 0
    assert rig.position_qty() == 0 and rig.working() == [] and await rig.venue_orders() == []


async def test_resting_entry_filling_in_pieces_always_has_a_matching_stop() -> None:
    rig = Rig(max_fill="4000")
    intent = rig.intent(order_type=OrderType.LIMIT, entry_price=1.0990, stop=1.0940)
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert order is not None and order.tif is TimeInForce.GTC and order.reference_price == D("1.09900")
    seen_stops = set()
    for expected in ("4000", "8000", "10000"):
        await rig.quote("EUR_USD", 1.0985)  # ask 1.0986 <= limit
        assert rig.position_qty() == D(expected)
        seen_stops.add(assert_protected(rig).order_id)
        assert await rig.venue_orders() == [
            *([("E", "BUY", D("10000") - D(expected))] if expected != "10000" else []),
            ("S", "SELL", D(expected)),
        ]
    assert order.status is S.FILLED and len(seen_stops) == 3
    assert rig.ledger.position("trend", "EUR_USD").avg_price == D("1.09900")  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# order manager: hostile venue
# ---------------------------------------------------------------------------


async def test_lost_response_is_resolved_by_lookup_not_by_resending() -> None:
    rig = Rig()
    rig.broker.faults.fail("submit_order", UnknownOrderOutcome("read timeout"), after=True)
    intent = rig.intent()
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert order is not None and order.status is S.SUBMITTED and order.broker_order_id is not None
    assert len(await rig.broker.open_orders()) == 1  # exactly one order reached the venue
    assert "ORDER_OUTCOME_UNKNOWN" in rig.listener.codes()
    await rig.quote("EUR_USD", 1.1000)
    assert rig.position_qty() == D("10000")
    assert_protected(rig)


async def test_unknown_outcome_with_no_trace_at_the_venue_fails_closed() -> None:
    rig = Rig()
    rig.broker.faults.fail("submit_order", UnknownOrderOutcome("connection reset"))
    intent = rig.intent()
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert order is not None and order.status is S.FAILED and "no record" in order.reason
    assert await rig.broker.open_orders() == [] and rig.oms.pending_entries() == []
    await rig.quote("EUR_USD", 1.1000)
    assert rig.position_qty() == 0


async def test_unresolvable_outcome_stays_pending_reserves_exposure_and_settles_later() -> None:
    rig = Rig()
    rig.broker.faults.fail("submit_order", UnknownOrderOutcome("read timeout"), after=True)
    rig.broker.faults.fail("get_order", TransientBrokerError("venue unreachable"), times=1_000)
    intent = rig.intent()
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert order is not None and order.status is S.PENDING_SUBMIT
    assert [p.qty for p in rig.oms.pending_entries()] == [D("10000")]  # still counted by the risk engine

    # The venue did accept it and fills it; the execution is applied although we never got the ack.
    await rig.quote("EUR_USD", 1.1000)
    assert order.status is S.FILLED and rig.position_qty() == D("10000")
    assert_protected(rig)


async def test_fill_for_an_order_written_off_as_failed_is_still_applied_and_protected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rig = Rig()
    rig.broker.faults.fail("submit_order", UnknownOrderOutcome("read timeout"), after=True)
    real_get_order = rig.broker.get_order

    async def not_found(_cid: str) -> None:  # the venue's lookup lags behind its matching engine
        return None

    monkeypatch.setattr(rig.broker, "get_order", not_found)
    intent = rig.intent()
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert order is not None and order.status is S.FAILED
    monkeypatch.setattr(rig.broker, "get_order", real_get_order)

    await rig.quote("EUR_USD", 1.1000)
    stored = rig.store.get_order(order.order_id)
    assert stored is not None and stored.status is S.FILLED
    assert rig.position_qty() == D("10000")
    assert_protected(rig)
    assert "UNEXPECTED_FILL" in rig.listener.codes()


async def test_transient_failures_are_absorbed_and_exhaustion_fails_without_sending() -> None:
    rig = Rig()
    rig.broker.faults.fail("submit_order", TransientBrokerError("503"), times=2)
    order = await rig.enter("10000")
    assert order.status is S.FILLED and rig.gateway.retries == 2

    rig = Rig()
    rig.broker.faults.fail("submit_order", TransientBrokerError("503"), times=50)
    intent = rig.intent()
    failed = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert failed is not None and failed.status is S.FAILED and failed.reason.startswith("not sent")
    assert await rig.broker.open_orders() == []


async def test_rejected_entry_is_final() -> None:
    rig = Rig()
    rig.broker.faults.fail(
        "submit_order", BrokerRejectError("insufficient margin", code="INSUFFICIENT_MARGIN")
    )
    intent = rig.intent()
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert order is not None and order.status is S.REJECTED and order.reason.startswith("INSUFFICIENT_MARGIN")
    assert rig.broker.faults.triggered == ["submit_order"] and rig.gateway.retries == 0  # asked once
    assert await rig.broker.open_orders() == []


async def test_stop_that_cannot_be_placed_forces_an_immediate_market_close() -> None:
    rig = Rig()
    rig.broker.faults.fail(
        "submit_order",
        lambda: BrokerRejectError("stop refused", code="STOP_REJECTED"),
        times=99,
        when=lambda r: r.order_type is OrderType.STOP,
    )
    await rig.enter("10000")
    # the venue's refusal is final (asked once) -> a reduce-only market close is working
    stops = [u for u in rig.listener.updates if u[1] is OrderRole.STOP_LOSS and u[3] is S.REJECTED]
    assert len(stops) == 1
    assert [o.role for o in rig.working()] == [OrderRole.FLATTEN]
    assert "EMERGENCY_FLATTEN" in rig.listener.codes()
    await rig.quote("EUR_USD", 1.0999)
    assert rig.ledger.position("trend", "EUR_USD") is None
    assert rig.working() == [] and await rig.venue_orders() == []
    assert rig.halts.active() == []  # closing worked, so no halt is needed
    assert rig.listener.trades[0].exit_reason == "protective stop could not be confirmed at the venue"


async def test_stop_placement_is_retried_after_a_transient_failure() -> None:
    rig = Rig()
    attempts = rig.config.execution.retry.max_attempts
    rig.broker.faults.fail(
        "submit_order",
        lambda: TransientBrokerError("gateway timeout"),
        times=attempts,  # the whole first placement fails, the second one gets through
        when=lambda r: r.order_type is OrderType.STOP,
    )
    await rig.enter("10000")
    assert_protected(rig)
    failed = [u for u in rig.listener.updates if u[1] is OrderRole.STOP_LOSS and u[3] is S.FAILED]
    assert len(failed) == 1
    assert "EMERGENCY_FLATTEN" not in rig.listener.codes() and rig.halts.active() == []


async def test_the_journal_alone_tells_an_orders_whole_life() -> None:
    rig = Rig()
    await rig.enter("10000")
    life = [
        (data["from"], data["order"]["status"], data["reason"])
        for kind, data in rig.journal.records
        if kind == "ORDER" and data["order"]["role"] == "ENTRY"
    ]
    # A fill moves the order too, and that state is on record like every other one.
    assert life == [
        (None, "CREATED", "created"),
        ("CREATED", "PENDING_SUBMIT", "submitting"),
        ("PENDING_SUBMIT", "SUBMITTED", "acknowledged"),
        ("SUBMITTED", "FILLED", "fill"),
    ]
    kinds = [kind for kind, _ in rig.journal.records]
    assert kinds.index("FILL") < len(kinds) - 1 - kinds[::-1].index("ORDER")  # the fact, then its effect
    filled = next(d for k, d in rig.journal.records if k == "ORDER" and d["order"]["status"] == "FILLED")
    assert filled["order"]["filled_qty"] == "10000" and filled["order"]["avg_fill_price"] is not None


async def test_refused_stop_amendment_keeps_the_previous_stop() -> None:
    rig = Rig()
    await rig.enter("10000")
    old = assert_protected(rig)
    rig.broker.faults.fail(
        "submit_order",
        lambda: BrokerRejectError("market is closed", code="MARKET_HALTED"),
        times=99,
        when=lambda r: r.order_type is OrderType.STOP,
    )
    trail = rig.intent(side=Side.SELL, kind=IntentType.MODIFY_PROTECTION, stop=1.0980)
    await rig.oms.modify_protection(trail, rig.decision(trail, "10000", stop="1.09800"))

    # The position was protected throughout, so nothing is closed and nothing is halted.
    kept = assert_protected(rig)
    assert kept.order_id == old.order_id and kept.stop_price == D("1.09500")
    assert rig.position_qty() == D("10000") and rig.halts.active() == []
    # A closed market refuses everything: that is recorded, but it is not an alarm.
    assert rig.listener.codes().count("STOP_UPDATE_DEFERRED") == 1
    assert "STOP_UPDATE_FAILED" not in rig.listener.codes()
    assert "EMERGENCY_FLATTEN" not in rig.listener.codes()
    assert rig.store.load_positions(BOOK)[0].stop_loss == D("1.09500")  # the plan says what the venue holds
    reverted = [
        data for kind, data in rig.journal.records if kind == "PROTECTION" and "reverted_from" in data
    ]
    assert len(reverted) == 1 and reverted[0]["reverted_from"] == "1.09800"

    # Housekeeping does not hammer the venue with the same refused request.
    before = len(rig.broker.faults.triggered)
    await rig.oms.housekeeping()
    assert len(rig.broker.faults.triggered) == before

    # Once the venue accepts orders again, the next amendment goes through normally.
    rig.broker.faults.clear()
    again = rig.intent(side=Side.SELL, kind=IntentType.MODIFY_PROTECTION, stop=1.0985)
    await rig.oms.modify_protection(again, rig.decision(again, "10000", stop="1.09850"))
    assert assert_protected(rig).stop_price == D("1.09850")


async def test_stop_amendment_refused_for_another_reason_is_a_warning_that_says_why() -> None:
    rig = Rig()
    await rig.enter("10000")
    old = assert_protected(rig)
    rig.broker.faults.fail(
        "submit_order",
        lambda: BrokerRejectError("price is too close to the market", code="PRICE_DISTANCE"),
        times=99,
        when=lambda r: r.order_type is OrderType.STOP,
    )
    trail = rig.intent(side=Side.SELL, kind=IntentType.MODIFY_PROTECTION, stop=1.0980)
    await rig.oms.modify_protection(trail, rig.decision(trail, "10000", stop="1.09800"))

    assert assert_protected(rig).order_id == old.order_id
    warnings = [(code, text) for sev, code, text in rig.listener.incidents if sev is Severity.WARNING]
    assert [code for code, _ in warnings] == ["STOP_UPDATE_FAILED"]
    assert "PRICE_DISTANCE" in warnings[0][1] and "remains in force" in warnings[0][1]
    assert "STOP_UPDATE_DEFERRED" not in rig.listener.codes()

    # The reason belongs to that refusal only: a later one for a closed market is told apart.
    rig.broker.faults.clear()
    rig.broker.faults.fail(
        "submit_order",
        lambda: BrokerRejectError("market is closed", code="MARKET_HALTED"),
        times=99,
        when=lambda r: r.order_type is OrderType.STOP,
    )
    again = rig.intent(side=Side.SELL, kind=IntentType.MODIFY_PROTECTION, stop=1.0985)
    await rig.oms.modify_protection(again, rig.decision(again, "10000", stop="1.09850"))
    assert rig.listener.codes().count("STOP_UPDATE_DEFERRED") == 1
    assert rig.listener.codes().count("STOP_UPDATE_FAILED") == 1
    assert assert_protected(rig).order_id == old.order_id


async def test_failed_policy_close_reports_that_the_stop_still_protects() -> None:
    rig = Rig()
    await rig.enter("10000")
    rig.broker.faults.fail(
        "submit_order",
        lambda: BrokerRejectError("market is closed", code="MARKET_HALTED"),
        times=10_000,
        when=lambda r: r.order_type is OrderType.MARKET,
    )
    assert not await rig.oms.flatten_all("kill_switch")
    critical = [code for sev, code, _ in rig.listener.incidents if sev is Severity.CRITICAL]
    assert critical == ["FLATTEN_FAILED"]
    halt = rig.halts.get(unprotected_key(BOOK))
    assert halt is not None and "its stop is still working" in halt.reason
    stops = [o for o in rig.working() if o.role is OrderRole.STOP_LOSS]
    assert len(stops) == 1 and stops[0].is_working  # the stop was never touched

    # The close is retried with a growing delay instead of once a second.
    def closes() -> int:
        return sum(1 for u in rig.listener.updates if u[1] is OrderRole.FLATTEN and u[3] is S.REJECTED)

    first = closes()
    assert first == 1  # a refusal is not retried in a tight loop
    rig.clock.advance(6)
    await rig.oms.housekeeping()
    assert closes() == first + 1
    rig.clock.advance(6)  # the delay has doubled to 10 s: too early
    await rig.oms.housekeeping()
    assert closes() == first + 1
    rig.clock.advance(5)
    await rig.oms.housekeeping()
    assert closes() == first + 2


async def test_position_that_can_neither_be_protected_nor_closed_halts_the_book() -> None:
    rig = Rig()
    rig.broker.faults.fail(
        "submit_order",
        lambda: BrokerRejectError("refused", code="REJECTED"),
        times=10_000,
        when=lambda r: r.reduce_only,
    )
    await rig.enter("10000")
    assert rig.position_qty() == D("10000")
    assert rig.oms.unprotected == [("trend", "EUR_USD")]
    halt = rig.halts.get(unprotected_key(BOOK))
    assert halt is not None and halt.level is HaltLevel.EMERGENCY_HALT
    critical = [code for sev, code, _ in rig.listener.incidents if sev is Severity.CRITICAL]
    assert critical == ["UNPROTECTED_POSITION"]

    # It keeps trying on its own; once the venue cooperates the position is closed.
    rig.broker.faults.clear()
    rig.clock.advance(6)
    await rig.oms.housekeeping()
    await rig.quote("EUR_USD", 1.1000)
    assert rig.ledger.position("trend", "EUR_USD") is None and rig.oms.unprotected == []
    assert critical == ["UNPROTECTED_POSITION"]  # raised once, not on every retry
    assert rig.halts.is_set(unprotected_key(BOOK))  # an operator must acknowledge and clear it


async def test_stop_cancelled_by_the_venue_is_replaced() -> None:
    rig = Rig()
    await rig.enter("10000")
    first = assert_protected(rig)
    assert rig.broker.venue_cancel(first.order_id, "MARGIN_CLOSEOUT_CHECK")
    await rig.oms.poll_activity()
    second = assert_protected(rig)
    assert second.order_id != first.order_id
    stored = rig.store.get_order(first.order_id)
    assert stored is not None and stored.status is S.CANCELED and "MARGIN_CLOSEOUT_CHECK" in stored.reason
    assert await rig.venue_orders() == [("S", "SELL", D("10000"))]


async def test_stop_that_vanished_without_notice_is_found_by_housekeeping() -> None:
    rig = Rig()
    await rig.enter("10000")
    first = assert_protected(rig)
    # Lose the stop locally the way a missed venue message would: it is no longer working here.
    rig.oms._finish(first, S.CANCELED, "simulated missed cancel")
    await rig.oms.housekeeping()
    assert assert_protected(rig).order_id != first.order_id


async def test_duplicate_fill_delivery_is_applied_once() -> None:
    rig = Rig()
    intent = rig.intent()
    await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    rig.clock.advance(1)
    rig.broker.on_quote(Quote("EUR_USD", rig.clock.now(), 1.1000, 1.1001))
    assert await rig.oms._drain_activity() == 1
    rig.oms._cursor = "0"  # as if we crashed before saving the cursor
    assert await rig.oms._drain_activity() == 0
    assert rig.position_qty() == D("10000") and len(rig.listener.fills) == 1
    assert rig.ledger.cash == rig.broker.cash


async def test_execution_nobody_ordered_is_reported_not_booked() -> None:
    rig = Rig()
    await rig.quote("EUR_USD", 1.1000)
    await rig.broker.submit_order(
        OrderRequest("manual-1", "EUR_USD", Side.BUY, D("3000"), OrderType.MARKET, TimeInForce.FOK)
    )
    await rig.quote("EUR_USD", 1.1000)
    await rig.quote("EUR_USD", 1.1000)
    assert rig.listener.codes().count("FOREIGN_FILL") == 1
    assert rig.ledger.open_positions() == [] and rig.broker.net_qty("EUR_USD") == D("3000")


# ---------------------------------------------------------------------------
# order manager: housekeeping, flatten, financing, restart
# ---------------------------------------------------------------------------


async def test_dead_orders_are_cleaned_up() -> None:
    rig = Rig()
    resting = rig.intent(order_type=OrderType.LIMIT, entry_price=1.0900, stop=1.0850, ttl_s=60)
    limit = await rig.oms.submit_entry(resting, rig.decision(resting, "5000"))
    market_intent = rig.intent(symbol="GBP_USD", stop=1.2500)
    market = await rig.oms.submit_entry(market_intent, rig.decision(market_intent, "5000"))
    assert limit is not None and market is not None
    rig.clock.advance(31)  # no GBP quote ever arrives: the market order is dead
    await rig.oms.housekeeping()
    assert market.status is S.CANCELED and market.reason == "dead order"
    assert limit.status is S.SUBMITTED
    rig.clock.advance(30)
    await rig.oms.housekeeping()
    assert limit.status is S.EXPIRED and limit.reason == "ttl"
    assert await rig.venue_orders() == [] and rig.oms.pending_entries() == []


async def test_flatten_all_cancels_entries_closes_positions_and_leaves_nothing_working() -> None:
    rig = Rig()
    await rig.enter("10000", target=1.1100)
    await rig.enter("7000", symbol="GBP_USD", side=Side.SELL, stop=1.2600, bid=1.2500, strategy="meanrev")
    resting = rig.intent(symbol="USD_JPY", order_type=OrderType.LIMIT, entry_price=149.0, stop=148.5)
    await rig.oms.submit_entry(resting, rig.decision(resting, "5000"))

    assert await rig.oms.flatten_all("kill switch") is True
    assert {o.role for o in rig.working()} >= {OrderRole.FLATTEN}
    assert not any(o.role is OrderRole.ENTRY for o in rig.working())
    await rig.quote("EUR_USD", 1.1000)
    await rig.quote("GBP_USD", 1.2500)
    assert rig.ledger.open_positions() == []
    assert rig.working() == [] and await rig.venue_orders() == []
    assert {t.exit_reason for t in rig.listener.trades} == {"kill switch"}
    assert rig.ledger.cash == rig.broker.cash


async def test_financing_is_booked_once_and_ledger_tracks_the_venue() -> None:
    def swaps(raw: dict[str, Any]) -> None:
        raw["instruments"][0]["sim"].update(swap_long_pips=-0.8, swap_short_pips=0.3)

    rig = Rig(mutate=swaps)
    await rig.enter("100000", stop=1.0900)
    # T0 is Tuesday 09:00 UTC; the rollover is 17:00 New York = 21:00 UTC (daylight time).
    await rig.quote("EUR_USD", 1.1000, advance=12 * 3600 + 60)
    assert [(e.kind, e.amount) for e in rig.listener.cash] == [("FINANCING", D("-8.0000"))]  # 0.8 pip on 100k
    await rig.quote("EUR_USD", 1.1000, advance=24 * 3600)  # Wednesday's rollover carries the weekend
    assert [e.amount for e in rig.listener.cash] == [D("-8.0000"), D("-24.0000")]
    assert rig.ledger.adjustments_total == D("-32.0000")
    assert rig.ledger.cash == rig.broker.cash
    assert rig.store.cash_events_total(BOOK, "FINANCING") == D("-32.0000")


def _restart(rig: Rig, path: Path) -> Rig:
    """Throw the process away: new store handle, ledger rebuilt from disk, same venue."""
    rig.store.close()
    fresh = Rig(store=Store(path), broker=rig.broker, clock=rig.clock)
    state = fresh.store.get_state(f"ledger:{BOOK}")
    cash = Decimal(state["cash"]) if state else CASH
    fresh.ledger.restore(cash, fresh.store.load_positions(BOOK))
    return fresh


async def test_restart_replays_fills_missed_while_down_and_restores_protection(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    rig = Rig(store=Store(path))
    intent = rig.intent(target=1.1100)
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert order is not None and order.status is S.SUBMITTED

    # --- crash; while the process is down the venue fills the entry ---
    rig.clock.advance(5)
    rig.broker.on_quote(Quote("EUR_USD", rig.clock.now(), 1.1000, 1.1001))
    assert rig.broker.net_qty("EUR_USD") == D("10000")  # a live position with no stop at the venue

    fresh = _restart(rig, path)
    await fresh.oms.recover()
    assert [o.order_id for o in fresh.oms.open_orders()] == [order.order_id]
    await fresh.oms.poll_activity()
    assert fresh.position_qty() == D("10000")
    assert_protected(fresh)
    assert await fresh.venue_orders() == [("S", "SELL", D("10000")), ("T", "SELL", D("10000"))]
    assert fresh.ledger.cash == fresh.broker.cash

    # --- a second restart changes nothing: no duplicate stop, no double-applied fill ---
    again = _restart(fresh, path)
    await again.oms.recover()
    await again.oms.poll_activity()
    await again.oms.housekeeping()
    assert again.position_qty() == D("10000")
    assert await again.venue_orders() == [("S", "SELL", D("10000")), ("T", "SELL", D("10000"))]
    assert len(again.store.fills(BOOK)) == 1


class _Crash(BaseException):
    """Stands in for the process dying mid-call."""


async def test_crash_between_write_ahead_and_acknowledgement_is_resolved_on_restart(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    rig = Rig(store=Store(path))
    rig.broker.faults.fail("submit_order", _Crash(), after=True)  # the venue took the order, we died
    intent = rig.intent()
    with pytest.raises(_Crash):
        await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    stored = rig.store.open_orders(BOOK)
    assert [o.status for o in stored] == [S.PENDING_SUBMIT]  # the write-ahead record survived

    fresh = _restart(rig, path)
    await fresh.oms.recover()
    assert [o.status for o in fresh.oms.open_orders()] == [S.SUBMITTED]
    assert len(await fresh.broker.open_orders()) == 1  # found by client id, never sent again

    # The strategy re-emits the same signal after the restart: same key, no second order.
    again = await fresh.oms.submit_entry(intent, fresh.decision(intent, "10000"))
    assert again is not None and again.order_id == stored[0].order_id
    assert len(await fresh.broker.open_orders()) == 1


async def test_crash_before_the_request_left_fails_the_order_on_restart(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    rig = Rig(store=Store(path))
    rig.broker.faults.fail("submit_order", _Crash())  # died before the venue saw anything
    intent = rig.intent()
    with pytest.raises(_Crash):
        await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))

    fresh = _restart(rig, path)
    await fresh.oms.recover()
    assert fresh.oms.open_orders() == []
    failed = fresh.store.recent_orders(BOOK)
    assert [o.status for o in failed] == [S.FAILED] and await fresh.broker.open_orders() == []


def test_order_manager_is_constructible_with_any_listener() -> None:
    rig = Rig()
    assert isinstance(rig.listener, Recorder) and isinstance(rig.oms, OrderManager)
    assert isinstance(rig.ledger, Ledger) and isinstance(rig.broker, PaperBroker)
