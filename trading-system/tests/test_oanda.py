"""The OANDA adapter and feed against a local fake of the v20 REST API.

These tests prove the adapter speaks the documented protocol and classifies
failures correctly.  They do not prove anything about the real venue: that is
what the practice-account checklist in ``docs/deployment.md`` is for.
"""

from __future__ import annotations

import asyncio
import itertools
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from tests.exec_helpers import BOOK, Rig
from tests.fake_oanda import Candle, FakeOanda, candle_series
from tests.helpers import T0, make_config
from tradesys.config.schema import FeedConfig
from tradesys.core.clock import SimClock
from tradesys.core.errors import (
    BrokerAuthError,
    BrokerRejectError,
    ConfigError,
    TransientBrokerError,
    UnknownOrderOutcome,
)
from tradesys.core.types import (
    Bar,
    IntentType,
    OrderRole,
    OrderStatus,
    OrderType,
    Quote,
    Side,
    Timeframe,
    TimeInForce,
)
from tradesys.data.feed import FeedItem, FeedStatus
from tradesys.data.oanda_feed import OandaFeed
from tradesys.data.sessions import TradingCalendar
from tradesys.execution.broker.base import BrokerOrderState, OrderRequest
from tradesys.execution.broker.oanda import REMAINDER_NOT_FILLED, OandaAdapter, OandaClient
from tradesys.ops.emergency import secure_venue

CID = "ts-E-0123456789abcdef012345"


@pytest.fixture
async def venue() -> AsyncIterator[FakeOanda]:
    fake = FakeOanda(SimClock(T0))
    await fake.start()
    fake.set_price("EUR_USD", "1.10000", "1.10010")
    try:
        yield fake
    finally:
        await fake.stop()


def adapter_for(fake: FakeOanda, **overrides: Any) -> OandaAdapter:
    options: dict[str, Any] = {
        "name": BOOK,
        "environment": "practice",
        "account_id": fake.account_id,
        "token": fake.token,
        "instruments": make_config().instrument_map(),
        "prefix": "ts",
        "clock": fake.clock,
        "request_timeout_s": 2.0,
        "account_currency": "USD",
        "base_url": fake.url,
    }
    options.update(overrides)
    return OandaAdapter(**options)


@pytest.fixture
async def adapter(venue: FakeOanda) -> AsyncIterator[OandaAdapter]:
    made = adapter_for(venue)
    try:
        yield made
    finally:
        await made.close()


def request(
    cid: str = CID,
    *,
    side: Side = Side.BUY,
    qty: str = "10000",
    kind: OrderType = OrderType.MARKET,
    tif: TimeInForce = TimeInForce.FOK,
    limit: str | None = None,
    stop: str | None = None,
    reduce_only: bool = False,
    symbol: str = "EUR_USD",
) -> OrderRequest:
    return OrderRequest(
        client_order_id=cid,
        symbol=symbol,
        side=side,
        qty=Decimal(qty),
        order_type=kind,
        tif=tif,
        limit_price=Decimal(limit) if limit else None,
        stop_price=Decimal(stop) if stop else None,
        reduce_only=reduce_only,
        tag="trend",
    )


def posted(fake: FakeOanda) -> list[dict[str, Any]]:
    return [call[3]["order"] for call in fake.requests("POST", "/orders")]


# ---------------------------------------------------------------------------
# connection checks
# ---------------------------------------------------------------------------


async def test_connect_accepts_an_account_that_matches_the_configuration(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    await adapter.connect()
    assert venue.requests("GET", "/summary")
    asked = venue.requests("GET", "/instruments")[0][2]["instruments"]
    assert asked == "EUR_USD,GBP_USD,USD_JPY"
    assert adapter.is_simulated is False


async def test_connect_refuses_an_account_in_another_currency(venue: FakeOanda) -> None:
    venue.currency = "EUR"
    adapter = adapter_for(venue)
    with pytest.raises(ConfigError, match="denominated in EUR"):
        await adapter.connect()
    await adapter.close()


async def test_connect_refuses_a_hedging_account(venue: FakeOanda) -> None:
    venue.hedging = True
    adapter = adapter_for(venue)
    with pytest.raises(ConfigError, match="hedging"):
        await adapter.connect()
    await adapter.close()


async def test_connect_refuses_instruments_that_do_not_match_the_venue(venue: FakeOanda) -> None:
    del venue.instruments["GBP_USD"]
    venue.add_instrument("EUR_USD", 4)  # we quote 5 decimals, the venue only 4
    venue.add_instrument("USD_JPY", 3, minimum="1000")  # our minimum order is 1 unit
    adapter = adapter_for(venue)
    with pytest.raises(ConfigError) as caught:
        await adapter.connect()
    message = str(caught.value)
    assert "GBP_USD: not tradeable" in message
    assert "EUR_USD: price_precision 5 is finer" in message
    assert "USD_JPY: min_qty 1 is below the venue minimum 1000" in message
    await adapter.close()


async def test_a_refused_token_or_account_is_an_authentication_error(venue: FakeOanda) -> None:
    wrong_token = adapter_for(venue, token="not-the-token")
    with pytest.raises(BrokerAuthError):
        await wrong_token.connect()
    await wrong_token.close()
    wrong_account = adapter_for(venue, account_id="101-004-0000000-009")
    with pytest.raises(BrokerAuthError):
        await wrong_account.account()
    await wrong_account.close()


def test_an_unknown_environment_is_refused() -> None:
    with pytest.raises(ConfigError, match="unknown OANDA environment"):
        OandaAdapter(
            name=BOOK,
            environment="staging",
            account_id="x",
            token="y",
            instruments={},
            prefix="ts",
            clock=SimClock(T0),
        )


# ---------------------------------------------------------------------------
# order entry
# ---------------------------------------------------------------------------


async def test_a_market_buy_is_sent_as_documented_and_fills_at_the_ask(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    result = await adapter.submit_order(request())
    assert posted(venue) == [
        {
            "instrument": "EUR_USD",
            "units": "10000",
            "positionFill": "DEFAULT",
            "clientExtensions": {"id": CID, "tag": "trend"},
            "type": "MARKET",
            "timeInForce": "FOK",
        }
    ]
    assert result.state is BrokerOrderState.FILLED
    (fill,) = result.fills
    assert (fill.client_order_id, fill.symbol, fill.side) == (CID, "EUR_USD", Side.BUY)
    assert (fill.qty, fill.price, fill.commission) == (Decimal(10000), Decimal("1.10010"), Decimal(0))
    assert fill.broker_order_id == result.broker_order_id
    assert fill.ts == T0  # nanosecond timestamps are parsed
    assert venue.units("EUR_USD") == Decimal(10000)


async def test_a_market_sell_uses_negative_units_and_fills_at_the_bid(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    result = await adapter.submit_order(request(side=Side.SELL, qty="2500", tif=TimeInForce.IOC))
    order = posted(venue)[0]
    assert (order["units"], order["timeInForce"]) == ("-2500", "IOC")
    assert result.fills[0].side is Side.SELL
    assert result.fills[0].price == Decimal("1.10000")
    assert venue.units("EUR_USD") == Decimal(-2500)


async def test_a_limit_order_rests_and_is_visible_at_the_venue(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    result = await adapter.submit_order(request(kind=OrderType.LIMIT, tif=TimeInForce.GTC, limit="1.095"))
    order = posted(venue)[0]
    assert (order["type"], order["price"], order["timeInForce"]) == ("LIMIT", "1.09500", "GTC")
    assert result.state is BrokerOrderState.WORKING and result.fills == ()

    (listed,) = await adapter.open_orders()
    assert listed.client_order_id == CID
    assert listed.broker_order_id == result.broker_order_id
    assert (listed.side, listed.qty, listed.filled_qty) == (Side.BUY, Decimal(10000), Decimal(0))
    assert (listed.order_type, listed.limit_price, listed.stop_price) == (
        OrderType.LIMIT,
        Decimal("1.09500"),
        None,
    )
    looked_up = await adapter.get_order(CID)
    assert looked_up is not None and looked_up.state is BrokerOrderState.WORKING


async def test_a_protective_stop_is_sent_reduce_only(venue: FakeOanda, adapter: OandaAdapter) -> None:
    await adapter.submit_order(request())
    result = await adapter.submit_order(
        request(
            "ts-S-aa",
            side=Side.SELL,
            kind=OrderType.STOP,
            tif=TimeInForce.GTC,
            stop="1.0950",
            reduce_only=True,
        )
    )
    order = posted(venue)[1]
    assert (order["type"], order["price"], order["positionFill"], order["units"]) == (
        "STOP",
        "1.09500",
        "REDUCE_ONLY",
        "-10000",
    )
    assert result.state is BrokerOrderState.WORKING
    (listed,) = await adapter.open_orders()
    assert (listed.order_type, listed.stop_price, listed.side) == (
        OrderType.STOP,
        Decimal("1.09500"),
        Side.SELL,
    )


async def test_a_marketable_limit_order_fills_in_the_submit_reply(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    result = await adapter.submit_order(request(kind=OrderType.LIMIT, tif=TimeInForce.GTC, limit="1.1005"))
    assert result.state is BrokerOrderState.FILLED
    assert result.fills[0].price == Decimal("1.10010")
    assert await adapter.open_orders() == []


async def test_a_market_order_the_venue_cancels_is_reported_cancelled(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    venue.set_price("EUR_USD", "1.1", "1.1001", tradeable=False)
    halted = await adapter.submit_order(request("ts-E-01"))
    assert (halted.state, halted.reason, halted.fills) == (BrokerOrderState.CANCELED, "MARKET_HALTED", ())

    venue.set_price("EUR_USD", "1.1", "1.1001")
    venue.liquidity = Decimal(4000)
    thin = await adapter.submit_order(request("ts-E-02"))
    assert (thin.state, thin.reason, thin.fills) == (BrokerOrderState.CANCELED, "INSUFFICIENT_LIQUIDITY", ())
    assert venue.units("EUR_USD") == Decimal(0)


@pytest.mark.parametrize(
    ("announced", "reason"), [(True, "INSUFFICIENT_LIQUIDITY"), (False, REMAINDER_NOT_FILLED)]
)
async def test_a_partly_executed_market_order_is_finished_not_working(
    venue: FakeOanda, adapter: OandaAdapter, announced: bool, reason: str
) -> None:
    """Whether or not the venue announces the dead remainder, nothing may be left 'working'."""
    venue.liquidity = Decimal(4000)
    venue.ioc_remainder_cancel = announced
    result = await adapter.submit_order(request(tif=TimeInForce.IOC))
    assert result.state is BrokerOrderState.CANCELED
    assert result.reason == reason
    assert [f.qty for f in result.fills] == [Decimal(4000)]
    cached = await adapter.get_order(CID)
    assert cached is not None
    assert (cached.state, cached.filled_qty) == (BrokerOrderState.CANCELED, Decimal(4000))


async def test_a_reduce_only_order_never_opens_a_position(venue: FakeOanda, adapter: OandaAdapter) -> None:
    flat = await adapter.submit_order(request("ts-X-01", side=Side.SELL, reduce_only=True))
    assert flat.state is BrokerOrderState.CANCELED and flat.fills == ()
    assert venue.units("EUR_USD") == Decimal(0)

    await adapter.submit_order(request("ts-E-01", qty="3000"))
    clipped = await adapter.submit_order(request("ts-X-02", side=Side.SELL, qty="10000", reduce_only=True))
    assert (clipped.state, clipped.reason) == (BrokerOrderState.CANCELED, REMAINDER_NOT_FILLED)
    assert [f.qty for f in clipped.fills] == [Decimal(3000)]
    assert venue.units("EUR_USD") == Decimal(0)  # closed, not flipped


async def test_a_venue_reject_carries_the_venue_reason(venue: FakeOanda, adapter: OandaAdapter) -> None:
    venue.add_instrument("EUR_USD", 5, minimum="1000")
    with pytest.raises(BrokerRejectError) as caught:
        await adapter.submit_order(request(qty="10"))
    assert caught.value.code == "UNITS_MINIMUM_NOT_MET"
    assert venue.orders == {}


async def test_a_repeated_client_id_is_reported_as_a_duplicate(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    resting = request(kind=OrderType.LIMIT, tif=TimeInForce.GTC, limit="1.09")
    await adapter.submit_order(resting)
    with pytest.raises(BrokerRejectError) as caught:
        await adapter.submit_order(resting)
    assert caught.value.code == "DUPLICATE_CLIENT_ORDER_ID"
    assert len(venue.pending()) == 1


async def test_an_unconfigured_instrument_is_refused_without_a_request(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    with pytest.raises(BrokerRejectError) as caught:
        await adapter.submit_order(request(symbol="AUD_USD"))
    assert caught.value.code == "UNKNOWN_INSTRUMENT"
    assert venue.calls == []


# ---------------------------------------------------------------------------
# cancellation
# ---------------------------------------------------------------------------


async def test_cancel_by_venue_id_and_by_client_id(venue: FakeOanda, adapter: OandaAdapter) -> None:
    first = await adapter.submit_order(
        request("ts-E-01", kind=OrderType.LIMIT, tif=TimeInForce.GTC, limit="1.09")
    )
    await adapter.submit_order(request("ts-E-02", kind=OrderType.LIMIT, tif=TimeInForce.GTC, limit="1.08"))

    assert await adapter.cancel_order("ts-E-01", first.broker_order_id) is True
    assert await adapter.cancel_order("ts-E-02", None) is True
    paths = [call[1] for call in venue.requests("PUT", "/cancel")]
    assert paths[0].endswith(f"/orders/{first.broker_order_id}/cancel")
    assert paths[1].endswith("/orders/@ts-E-02/cancel")
    assert await adapter.open_orders() == []


async def test_cancelling_something_that_is_not_pending_returns_false(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    filled = await adapter.submit_order(request())
    assert await adapter.cancel_order(CID, filled.broker_order_id) is False
    assert await adapter.cancel_order("ts-E-never-sent", None) is False


async def test_a_lost_cancel_reply_is_retryable_and_the_log_tells_the_truth(venue: FakeOanda) -> None:
    adapter = adapter_for(venue, request_timeout_s=0.15)
    cursor = await adapter.initial_cursor()
    placed = await adapter.submit_order(request(kind=OrderType.LIMIT, tif=TimeInForce.GTC, limit="1.09"))
    venue.fail("PUT", "/cancel", kind="stall", delay_s=0.5, after=True)
    with pytest.raises(TransientBrokerError) as caught:
        await adapter.cancel_order(CID, placed.broker_order_id)
    assert not isinstance(caught.value, UnknownOrderOutcome)  # cancelling again is harmless
    assert venue.pending() == []  # the venue did cancel it

    assert await adapter.cancel_order(CID, placed.broker_order_id) is False  # nothing left to cancel
    batch = await adapter.activity_since(cursor)
    final = [u for u in batch.order_updates if u.client_order_id == CID][-1]
    assert (final.state, final.reason) == (BrokerOrderState.CANCELED, "CLIENT_REQUEST")
    await adapter.close()


# ---------------------------------------------------------------------------
# what a failure proves
# ---------------------------------------------------------------------------


async def test_a_server_error_on_submit_is_an_unknown_outcome(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    venue.fail("POST", "/orders", status=503)
    with pytest.raises(UnknownOrderOutcome):
        await adapter.submit_order(request("ts-E-01"))
    assert venue.orders == {}  # this time it had not arrived ...

    venue.fail("POST", "/orders", status=502, after=True)
    with pytest.raises(UnknownOrderOutcome):
        await adapter.submit_order(request("ts-E-02"))
    assert venue.units("EUR_USD") == Decimal(10000)  # ... and this time it had


async def test_a_server_error_on_a_read_is_transient(venue: FakeOanda, adapter: OandaAdapter) -> None:
    venue.fail("GET", "/openPositions", status=503)
    with pytest.raises(TransientBrokerError):
        await adapter.positions()
    assert await adapter.positions() == []


async def test_rate_limiting_is_transient_and_honours_retry_after(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    venue.fail("POST", "/orders", status=429, headers={"Retry-After": "2"})
    with pytest.raises(TransientBrokerError) as caught:
        await adapter.submit_order(request())
    assert caught.value.retry_after_s == 2.0
    assert not isinstance(caught.value, UnknownOrderOutcome)

    venue.fail("GET", "/summary", status=429)
    with pytest.raises(TransientBrokerError) as caught:
        await adapter.account()
    assert caught.value.retry_after_s == 1.0


async def test_a_dropped_connection_is_unknown_for_orders_and_transient_for_reads(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    await adapter.account()  # the connection is now a reused keep-alive connection
    venue.fail("POST", "/orders", kind="drop")
    with pytest.raises(UnknownOrderOutcome):
        await adapter.submit_order(request())
    # The HTTP library repeats idempotent requests once on a dropped connection; an order
    # submission must never be among them.
    assert len(venue.requests("POST", "/orders")) == 1

    venue.fail("GET", "/pendingOrders", kind="drop", times=2)
    with pytest.raises(TransientBrokerError):
        await adapter.open_orders()


async def test_a_timeout_is_unknown_for_orders_and_transient_for_reads(venue: FakeOanda) -> None:
    adapter = adapter_for(venue, request_timeout_s=0.15)
    venue.fail("POST", "/orders", kind="stall", delay_s=0.5, after=True)
    with pytest.raises(UnknownOrderOutcome):
        await adapter.submit_order(request())
    assert venue.units("EUR_USD") == Decimal(10000)  # it was executed; only the reply was late
    venue.fail("GET", "/summary", kind="stall", delay_s=0.5)
    with pytest.raises(TransientBrokerError):
        await adapter.account()
    await adapter.close()


async def test_an_unreadable_reply_is_never_mistaken_for_success(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    venue.fail("POST", "/orders", kind="garbage", status=200, after=True)
    with pytest.raises(UnknownOrderOutcome):
        await adapter.submit_order(request())
    venue.fail("GET", "/summary", kind="garbage", status=200)
    with pytest.raises(TransientBrokerError):
        await adapter.account()


async def test_an_unreachable_venue_is_transient_even_for_orders(venue: FakeOanda) -> None:
    """Nothing was sent, so the order certainly does not exist: safe to try again."""
    adapter = adapter_for(venue)
    await venue.stop()
    with pytest.raises(TransientBrokerError) as caught:
        await adapter.submit_order(request())
    assert not isinstance(caught.value, UnknownOrderOutcome)
    await adapter.close()


async def test_a_refused_read_is_a_reject_with_a_code(venue: FakeOanda) -> None:
    client = OandaClient(venue.url, venue.token)
    with pytest.raises(BrokerRejectError) as caught:
        await client.request(
            "GET", f"/v3/accounts/{venue.account_id}/pricing", params={"instruments": "NOPE"}
        )
    assert caught.value.code == "HTTP_400"
    await client.close()


# ---------------------------------------------------------------------------
# the transaction log
# ---------------------------------------------------------------------------


async def test_the_log_reports_executions_once_per_transaction(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    cursor = await adapter.initial_cursor()
    assert cursor == venue.last_id
    result = await adapter.submit_order(request())

    batch = await adapter.activity_since(cursor)
    assert batch.cursor == venue.last_id
    assert [f.fill_id for f in batch.fills] == [result.fills[0].fill_id]
    assert batch.fills[0] == result.fills[0]  # the reply and the log describe the same execution
    assert (await adapter.activity_since(batch.cursor)).fills == ()


async def test_replaying_the_log_does_not_forget_what_the_reply_said(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    cursor = await adapter.initial_cursor()
    await adapter.submit_order(request())
    batch = await adapter.activity_since(cursor)
    assert [u.state for u in batch.order_updates] == [BrokerOrderState.FILLED]
    cached = await adapter.get_order(CID)  # the pessimistic venue no longer finds it by client id
    assert cached is not None
    assert (cached.state, cached.filled_qty) == (BrokerOrderState.FILLED, Decimal(10000))


async def test_the_log_is_read_page_by_page(venue: FakeOanda, adapter: OandaAdapter) -> None:
    cursor = await adapter.initial_cursor()
    venue.page_size = 3
    for i in range(5):
        await adapter.submit_order(request(f"ts-E-{i:02d}", qty="1000"))
    venue.calls.clear()
    batch = await adapter.activity_since(cursor)
    assert len(batch.fills) == 5
    assert batch.cursor == venue.last_id
    assert len(venue.requests("GET", "/transactions/sinceid")) == 4  # ten transactions, three a page


async def test_an_empty_cursor_starts_from_now(venue: FakeOanda, adapter: OandaAdapter) -> None:
    await adapter.submit_order(request())
    batch = await adapter.activity_since("")
    assert batch.fills == () and batch.cursor == venue.last_id


async def test_cash_movements_become_cash_events(venue: FakeOanda, adapter: OandaAdapter) -> None:
    cursor = await adapter.initial_cursor()
    venue.add_transaction("DAILY_FINANCING", financing="-1.2500", accountBalance="99998.75")
    venue.add_transaction("TRANSFER_FUNDS", amount="500.0000", fundingReason="CLIENT_FUNDING")
    venue.add_transaction("DIVIDEND_ADJUSTMENT", dividendAdjustment="0.7500", instrument="EUR_USD")
    venue.add_transaction("DAILY_FINANCING", financing="0.0000")
    venue.add_transaction("CLIENT_CONFIGURE", alias="renamed")
    batch = await adapter.activity_since(cursor)
    assert [(e.kind, e.amount) for e in batch.cash_events] == [
        ("FINANCING", Decimal("-1.2500")),
        ("TRANSFER", Decimal("500.0000")),
        ("ADJUSTMENT", Decimal("0.7500")),
    ]
    assert len({e.event_id for e in batch.cash_events}) == 3
    assert batch.fills == () and batch.order_updates == ()


async def test_financing_charged_on_an_execution_is_a_separate_cash_event(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    cursor = await adapter.initial_cursor()
    venue.add_transaction(
        "ORDER_FILL",
        orderID="900",
        clientOrderID="ts-X-99",
        instrument="EUR_USD",
        units="-1000",
        price="1.10000",
        financing="-0.3100",
        commission="0.0500",
        guaranteedExecutionFee="0.0200",
    )
    batch = await adapter.activity_since(cursor)
    (fill,) = batch.fills
    assert (fill.side, fill.qty, fill.commission) == (Side.SELL, Decimal(1000), Decimal("0.0700"))
    (event,) = batch.cash_events
    assert (event.kind, event.amount, event.symbol) == ("FINANCING", Decimal("-0.3100"), "EUR_USD")
    assert event.event_id != fill.fill_id


@pytest.mark.parametrize(
    ("reason", "state"),
    [("MARKET_HALTED", BrokerOrderState.CANCELED), ("TIME_IN_FORCE_EXPIRED", BrokerOrderState.EXPIRED)],
)
async def test_a_venue_cancellation_is_reported_with_its_reason(
    venue: FakeOanda, adapter: OandaAdapter, reason: str, state: BrokerOrderState
) -> None:
    placed = await adapter.submit_order(request(kind=OrderType.LIMIT, tif=TimeInForce.GTC, limit="1.09"))
    cursor = await adapter.initial_cursor()
    venue.venue_cancel(CID, reason)
    batch = await adapter.activity_since(cursor)
    (update,) = batch.order_updates
    assert (update.client_order_id, update.broker_order_id) == (CID, placed.broker_order_id)
    assert (update.state, update.reason) == (state, reason)
    assert (update.symbol, update.qty, update.limit_price) == ("EUR_USD", Decimal(10000), Decimal("1.09000"))


async def test_a_cancellation_is_attributed_even_without_a_client_id_on_it(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    placed = await adapter.submit_order(request(kind=OrderType.LIMIT, tif=TimeInForce.GTC, limit="1.09"))
    cursor = await adapter.initial_cursor()
    venue.add_transaction("ORDER_CANCEL", orderID=placed.broker_order_id, reason="MIGRATION")
    (update,) = (await adapter.activity_since(cursor)).order_updates
    assert (update.client_order_id, update.state) == (CID, BrokerOrderState.CANCELED)


async def test_a_reject_found_in_the_log_is_reported(venue: FakeOanda, adapter: OandaAdapter) -> None:
    """A request whose reply was lost may have been refused: the log says so."""
    cursor = await adapter.initial_cursor()
    venue.add_instrument("EUR_USD", 5, minimum="1000")
    venue.fail("POST", "/orders", kind="drop", after=True)
    with pytest.raises(UnknownOrderOutcome):
        await adapter.submit_order(request(qty="10"))
    (update,) = (await adapter.activity_since(cursor)).order_updates
    assert (update.client_order_id, update.state, update.reason) == (
        CID,
        BrokerOrderState.REJECTED,
        "UNITS_MINIMUM_NOT_MET",
    )


async def test_a_refused_repeat_does_not_touch_the_order_that_exists(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    resting = request(kind=OrderType.LIMIT, tif=TimeInForce.GTC, limit="1.09")
    await adapter.submit_order(resting)
    cursor = await adapter.initial_cursor()
    with pytest.raises(BrokerRejectError):
        await adapter.submit_order(resting)
    assert await adapter.cancel_order("ts-E-unknown", None) is False  # logs an ORDER_CANCEL_REJECT

    fresh = adapter_for(venue)  # no memory of the first order: only the log to go on
    for reader in (adapter, fresh):
        assert (await reader.activity_since(cursor)).order_updates == ()
    known = await adapter.get_order(CID)
    assert known is not None and known.state is BrokerOrderState.WORKING
    await fresh.close()


async def test_a_clipped_resting_order_is_reported_finished(venue: FakeOanda, adapter: OandaAdapter) -> None:
    """A reduce-only stop larger than the position closes the position and is then dead."""
    await adapter.submit_order(request("ts-E-01", qty="3000"))
    await adapter.submit_order(
        request(
            "ts-S-01",
            side=Side.SELL,
            kind=OrderType.STOP,
            tif=TimeInForce.GTC,
            stop="1.095",
            reduce_only=True,
        )
    )
    cursor = await adapter.initial_cursor()
    venue.set_price("EUR_USD", "1.09400", "1.09410")
    batch = await adapter.activity_since(cursor)
    assert [(f.client_order_id, f.qty, f.price) for f in batch.fills] == [
        ("ts-S-01", Decimal(3000), Decimal("1.09400"))
    ]
    (update,) = batch.order_updates
    assert (update.client_order_id, update.state, update.reason, update.filled_qty) == (
        "ts-S-01",
        BrokerOrderState.CANCELED,
        REMAINDER_NOT_FILLED,
        Decimal(3000),
    )
    assert venue.units("EUR_USD") == Decimal(0)


# ---------------------------------------------------------------------------
# order lookup
# ---------------------------------------------------------------------------


async def test_an_order_the_venue_never_saw_is_none(venue: FakeOanda, adapter: OandaAdapter) -> None:
    assert await adapter.get_order("ts-E-never-sent") is None


async def test_a_finished_order_is_settled_from_its_filling_transaction(venue: FakeOanda) -> None:
    """Where the venue does find finished orders by client id, the Order object still does
    not say how much was executed: a fresh adapter asks for the filling transaction."""
    venue.lookup_finds_finished = True
    writer = adapter_for(venue)
    await writer.submit_order(request("ts-E-01", qty="3000"))
    await writer.submit_order(request("ts-X-01", side=Side.SELL, qty="10000", reduce_only=True))
    await writer.submit_order(request("ts-E-02", qty="2000"))
    await writer.close()

    reader = adapter_for(venue)
    clipped = await reader.get_order("ts-X-01")
    assert clipped is not None
    assert (clipped.state, clipped.filled_qty, clipped.reason) == (
        BrokerOrderState.CANCELED,
        Decimal(3000),
        REMAINDER_NOT_FILLED,
    )
    complete = await reader.get_order("ts-E-02")
    assert complete is not None
    assert (complete.state, complete.filled_qty) == (BrokerOrderState.FILLED, Decimal(2000))
    await reader.close()


# ---------------------------------------------------------------------------
# account and positions
# ---------------------------------------------------------------------------


async def test_positions_are_signed_net_units(venue: FakeOanda, adapter: OandaAdapter) -> None:
    assert await adapter.positions() == []
    venue.set_price("USD_JPY", "150.000", "150.010")
    await adapter.submit_order(request("ts-E-01", qty="10000"))
    await adapter.submit_order(request("ts-E-02", side=Side.SELL, qty="4000", symbol="USD_JPY"))
    eur, jpy = await adapter.positions()
    assert (eur.symbol, eur.qty, eur.avg_price) == ("EUR_USD", Decimal(10000), Decimal("1.10010"))
    assert (jpy.symbol, jpy.qty, jpy.avg_price) == ("USD_JPY", Decimal(-4000), Decimal("150.000"))


async def test_the_account_snapshot_maps_balance_and_net_asset_value(
    venue: FakeOanda, adapter: OandaAdapter
) -> None:
    await adapter.submit_order(request())
    venue.set_price("EUR_USD", "1.10110", "1.10120")
    snapshot = await adapter.account()
    assert snapshot.balance == Decimal("100000.0000")
    assert snapshot.unrealized == Decimal("10.0000")  # 10 000 units, 10 pips above the entry
    assert snapshot.equity == Decimal("100010.0000")
    assert (snapshot.currency, snapshot.ts) == ("USD", T0)


# ---------------------------------------------------------------------------
# market data
# ---------------------------------------------------------------------------


class FeedRig:
    def __init__(self, fake: FakeOanda, **cfg: Any) -> None:
        self.fake = fake
        self.clock: SimClock = fake.clock  # type: ignore[assignment]
        config = make_config()
        self.client = OandaClient(fake.url, fake.token, timeout_s=2.0)
        self.slept: list[float] = []
        self._budget: int | None = None
        self.feed = OandaFeed(
            client=self.client,
            account_id=fake.account_id,
            instruments={"EUR_USD": config.instrument_map()["EUR_USD"]},
            timeframe=Timeframe.M5,
            clock=self.clock,
            calendar=TradingCalendar(config.sessions, config.system.rollover),
            cfg=FeedConfig(type="oanda", **cfg),
            sleep=self._sleep,
        )

    async def _sleep(self, seconds: float) -> None:
        """Time passes only while the feed sleeps; the feed is closed when the budget is spent."""
        self.slept.append(seconds)
        self.clock.advance(seconds)
        if self._budget is not None:
            self._budget -= 1
            if self._budget <= 0:
                await self.feed.close()

    async def take(self, count: int) -> list[FeedItem]:
        """The next ``count`` items of the stream."""
        items: list[FeedItem] = []
        async with asyncio.timeout(20):
            async for item in self.feed.stream():
                items.append(item)
                if len(items) >= count:
                    break
        return items

    async def run(self, polls: int) -> list[FeedItem]:
        """Everything the stream yields during ``polls`` polling cycles (then it is closed)."""
        self._budget = polls
        async with asyncio.timeout(60):
            return [item async for item in self.feed.stream()]


@pytest.fixture
async def feed_rig(venue: FakeOanda) -> AsyncIterator[FeedRig]:
    rig = FeedRig(venue)
    try:
        yield rig
    finally:
        await rig.feed.close()


async def test_history_returns_closed_bars_oldest_first(venue: FakeOanda, feed_rig: FeedRig) -> None:
    start = T0 - timedelta(minutes=5 * 30)
    candles = candle_series(start, 30)
    candles.append(Candle(T0, 1.2, 1.2, 1.2, 1.2, complete=False))  # the bar still forming
    venue.add_candles("EUR_USD", "M5", candles)

    bars = await feed_rig.feed.history("EUR_USD", Timeframe.M5, 10)
    assert len(bars) == 10
    assert [b.open_ts for b in bars] == sorted(b.open_ts for b in bars)
    assert bars[-1].close_ts == T0 and bars[-1].is_closed
    assert bars[0].open_ts == T0 - timedelta(minutes=50)
    first = candles[20]
    assert (bars[0].open, bars[0].high, bars[0].low, bars[0].close, bars[0].volume) == (
        pytest.approx(first.o),
        pytest.approx(first.h),
        pytest.approx(first.low),
        pytest.approx(first.c),
        120.0,
    )
    query = venue.requests("GET", "/candles")[0][2]
    assert (query["price"], query["granularity"], query["count"]) == ("M", "M5", "11")


async def test_history_pages_backwards_past_the_venue_limit(venue: FakeOanda, feed_rig: FeedRig) -> None:
    total = 5600
    venue.add_candles("EUR_USD", "M5", candle_series(T0 - timedelta(minutes=5 * total), total, drift=0.0))
    bars = await feed_rig.feed.history("EUR_USD", Timeframe.M5, 5300)
    assert len(bars) == 5300
    assert bars[-1].close_ts == T0
    assert all(b.open_ts - a.open_ts == timedelta(minutes=5) for a, b in itertools.pairwise(bars))
    assert len(venue.requests("GET", "/candles")) == 2


async def test_history_stops_when_the_venue_has_no_more(venue: FakeOanda, feed_rig: FeedRig) -> None:
    venue.add_candles("EUR_USD", "M5", candle_series(T0 - timedelta(minutes=25), 5))
    assert len(await feed_rig.feed.history("EUR_USD", Timeframe.M5, 50)) == 5


async def test_the_stream_reports_the_link_then_quotes_then_closed_bars(
    venue: FakeOanda, feed_rig: FeedRig
) -> None:
    # T0 is 09:00:00.  The 09:00-09:05 candle appears at the venue once that bar has closed.
    items = await feed_rig.take(3)
    status, first, second = items
    assert isinstance(status, FeedStatus) and status.connected and status.source == "oanda"
    assert first == Quote("EUR_USD", T0, 1.1, 1.1001)
    assert isinstance(second, Quote) and second.ts == T0 + timedelta(seconds=1)  # stamped with reply time

    venue.add_candles("EUR_USD", "M5", [Candle(T0, 1.1, 1.102, 1.099, 1.101, 321)])
    seen = await feed_rig.run(polls=400)  # well past the 09:05 boundary
    assert feed_rig.clock.now() > T0 + timedelta(minutes=6)
    bars = [i for i in seen if isinstance(i, Bar)]
    assert len(bars) == 1  # delivered exactly once
    (bar,) = bars
    assert (bar.symbol, bar.timeframe, bar.open_ts, bar.close_ts) == (
        "EUR_USD",
        Timeframe.M5,
        T0,
        T0 + timedelta(minutes=5),
    )
    assert (bar.open, bar.high, bar.low, bar.close, bar.volume, bar.is_closed) == (
        1.1,
        1.102,
        1.099,
        1.101,
        321.0,
        True,
    )


async def test_a_forming_candle_is_never_delivered(venue: FakeOanda, feed_rig: FeedRig) -> None:
    venue.add_candles("EUR_USD", "M5", [Candle(T0, 1.1, 1.1, 1.1, 1.1, complete=False)])
    seen = await feed_rig.run(polls=400)
    assert venue.requests("GET", "/candles")  # it did ask
    assert not [i for i in seen if isinstance(i, Bar)]


async def test_a_halted_instrument_goes_quiet(venue: FakeOanda, feed_rig: FeedRig) -> None:
    venue.set_price("EUR_USD", "1.1", "1.1001", tradeable=False)
    seen = await feed_rig.run(polls=5)
    assert [type(i) for i in seen] == [FeedStatus]


async def test_no_candles_are_requested_while_the_market_is_closed(venue: FakeOanda) -> None:
    saturday = datetime(2026, 3, 14, 12, 0, tzinfo=UTC)
    venue.clock.set(saturday)  # type: ignore[attr-defined]
    rig = FeedRig(venue)
    await rig.run(polls=400)  # more than one bar interval
    assert venue.requests("GET", "/candles") == []
    assert len(venue.requests("GET", "/pricing")) == 400


async def test_one_failed_poll_is_a_blip_and_two_are_an_outage(venue: FakeOanda, feed_rig: FeedRig) -> None:
    venue.fail("GET", "/pricing", status=503, times=1)
    blip = await feed_rig.take(2)
    assert [type(i) for i in blip] == [FeedStatus, Quote]
    assert blip[0].connected is True  # type: ignore[union-attr]

    venue.fail("GET", "/pricing", status=503, times=3)
    outage = await feed_rig.take(3)
    down, up, quote = outage
    assert isinstance(down, FeedStatus) and not down.connected and "TransientBrokerError" in down.detail
    assert isinstance(up, FeedStatus) and up.connected
    assert isinstance(quote, Quote)
    assert max(feed_rig.slept) <= 15.0  # the back-off is bounded


async def test_a_malformed_candle_stops_the_feed_instead_of_guessing(
    venue: FakeOanda, feed_rig: FeedRig
) -> None:
    venue.add_candles("EUR_USD", "M5", [Candle(T0, 1.1, 1.1, 1.1, 1.1)])
    venue.fail(
        "GET",
        "/candles",
        status=200,
        times=1_000_000,
        body={"candles": [{"complete": True, "time": "2026-03-10T09:00:00.000000000Z", "bid": {"o": "1"}}]},
    )
    seen = await feed_rig.run(polls=400)
    down = [i for i in seen if isinstance(i, FeedStatus) and not i.connected]
    assert len(down) == 1 and "DataIntegrityError" in down[0].detail
    assert not [i for i in seen if isinstance(i, Bar)]
    # Prices that did arrive are still passed on, so open positions stay marked.
    after = seen[seen.index(down[0]) + 1 :]
    assert len([i for i in after if isinstance(i, Quote)]) > 5


async def test_refused_credentials_end_the_stream(venue: FakeOanda) -> None:
    rig = FeedRig(venue)
    venue.token = "rotated"
    with pytest.raises(BrokerAuthError):
        await rig.take(1)
    await rig.feed.close()


# ---------------------------------------------------------------------------
# the order manager on top of the adapter
# ---------------------------------------------------------------------------


class OandaRig(Rig):
    """The execution stack of ``exec_helpers`` with OANDA (the fake) as its venue."""

    def __init__(self, fake: FakeOanda, **kwargs: Any) -> None:
        self.fake = fake
        clock: SimClock = fake.clock  # type: ignore[assignment]
        adapter = adapter_for(fake, clock=clock)
        super().__init__(broker=adapter, clock=clock, **kwargs)  # type: ignore[arg-type]
        self.adapter = adapter

    async def quote(self, symbol: str, bid: float, ask: float | None = None, advance: float = 1.0) -> Quote:
        self.clock.advance(advance)
        inst = self.instruments[symbol]
        ask = round(bid + float(inst.pip_size), 6) if ask is None else ask
        q = Quote(symbol, self.clock.now(), bid, ask)
        self.market.on_quote(q, self.clock.now())
        self.fake.set_price(symbol, bid, ask)  # the venue matches its resting orders
        await self.oms.poll_activity()
        self.ledger.mark(q)
        return q

    def pending(self) -> list[tuple[str, str, str, str]]:
        """(role code, type, units, positionFill) of every order pending at the venue."""
        return sorted(
            (o["clientExtensions"]["id"].split("-")[1], o["type"], o["units"], o["positionFill"])
            for o in self.fake.pending()
        )


@pytest.fixture
async def rig(venue: FakeOanda) -> AsyncIterator[OandaRig]:
    made = OandaRig(venue)
    try:
        yield made
    finally:
        await made.adapter.close()


async def test_an_entry_is_protected_by_a_resting_stop_at_the_venue(rig: OandaRig) -> None:
    order = await rig.enter(stop=1.0950)
    assert order.status is OrderStatus.FILLED
    assert rig.position_qty() == Decimal(10000)
    assert rig.fake.units("EUR_USD") == Decimal(10000)
    assert rig.pending() == [("S", "STOP", "-10000", "REDUCE_ONLY")]
    assert rig.listener.codes() == []

    await rig.quote("EUR_USD", 1.0940)  # through the stop
    assert rig.position_qty() == Decimal(0)
    assert rig.fake.units("EUR_USD") == Decimal(0)
    assert rig.pending() == []
    (trade,) = rig.listener.trades
    assert trade.exit_price == Decimal("1.09400")
    assert rig.working() == []


async def test_a_target_closes_the_position_and_leaves_no_orphan_stop(rig: OandaRig) -> None:
    await rig.enter(stop=1.0950, target=1.1100)
    assert rig.pending() == [("S", "STOP", "-10000", "REDUCE_ONLY"), ("T", "LIMIT", "-10000", "REDUCE_ONLY")]
    await rig.quote("EUR_USD", 1.1105)
    assert rig.position_qty() == Decimal(0)
    assert rig.fake.units("EUR_USD") == Decimal(0)
    assert rig.pending() == []
    assert rig.working() == []
    assert rig.listener.trades[0].exit_price == Decimal("1.11050")


async def test_a_lost_reply_is_resolved_from_the_log_without_a_second_order(rig: OandaRig) -> None:
    rig.fake.fail("POST", "/orders", kind="drop", after=True)
    order = await rig.enter(stop=1.0950)
    assert "ORDER_OUTCOME_UNKNOWN" in rig.listener.codes()
    assert order.status is OrderStatus.FILLED
    assert order.broker_order_id is not None
    assert rig.position_qty() == Decimal(10000)
    assert rig.fake.units("EUR_USD") == Decimal(10000)  # one execution, not two
    entries = [body for body in posted(rig.fake) if body["clientExtensions"]["id"] == order.order_id]
    assert len(entries) == 1
    assert rig.pending() == [("S", "STOP", "-10000", "REDUCE_ONLY")]


async def test_a_request_that_never_arrived_fails_cleanly(rig: OandaRig) -> None:
    rig.fake.fail("POST", "/orders", status=503)
    intent = rig.intent(stop=1.0950)
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert order is not None and order.status is OrderStatus.FAILED
    assert "no record" in order.reason
    assert rig.fake.orders == {} and rig.position_qty() == Decimal(0)
    assert len(posted(rig.fake)) == 1  # never resubmitted


async def test_a_resting_entry_with_a_lost_reply_is_adopted_and_can_be_cancelled(rig: OandaRig) -> None:
    rig.fake.fail("POST", "/orders", status=504, after=True)
    intent = rig.intent(order_type=OrderType.LIMIT, entry_price=1.0900, stop=1.0850)
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert order is not None
    assert order.status is OrderStatus.SUBMITTED
    assert order.broker_order_id == rig.fake.pending()[0]["id"]
    assert await rig.oms.cancel_order(order.order_id, "test") is True
    assert rig.fake.pending() == []


async def test_a_refused_repeat_in_the_log_does_not_reject_the_working_order(rig: OandaRig) -> None:
    intent = rig.intent(order_type=OrderType.LIMIT, entry_price=1.0900, stop=1.0850)
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    assert order is not None and order.status is OrderStatus.SUBMITTED
    # Something else (a second process, a replayed request) repeats the submission.
    intruder = adapter_for(rig.fake)
    with pytest.raises(BrokerRejectError):
        await intruder.submit_order(
            request(order.order_id, kind=OrderType.LIMIT, tif=TimeInForce.GTC, limit="1.09")
        )
    await intruder.close()
    await rig.oms.poll_activity()
    assert order.status is OrderStatus.SUBMITTED
    assert len(rig.fake.pending()) == 1


async def test_a_strategy_exit_closes_at_market_and_cancels_the_stop(rig: OandaRig) -> None:
    await rig.enter(stop=1.0950)
    intent = rig.intent(side=Side.SELL, kind=IntentType.EXIT, stop=None)
    order = await rig.oms.submit_exit(intent, rig.decision(intent, "10000"))
    assert order is not None and order.status is OrderStatus.FILLED
    assert posted(rig.fake)[-1]["positionFill"] == "REDUCE_ONLY"
    assert rig.fake.units("EUR_USD") == Decimal(0)
    assert rig.pending() == []


async def test_reconciliation_is_clean_and_then_heals_an_orphan_position(rig: OandaRig) -> None:
    await rig.enter(stop=1.0950)
    report = await rig.reconciler.run()
    assert report.reachable and report.clean

    # Someone trades the account by hand: 2 000 units nobody accounts for.
    manual = adapter_for(rig.fake)
    await manual.submit_order(request("manual-1", qty="2000"))
    await manual.close()
    assert rig.fake.units("EUR_USD") == Decimal(12000)
    report = await rig.reconciler.run()
    assert not report.clean
    assert rig.fake.units("EUR_USD") == Decimal(10000)  # the excess was closed, our position kept
    assert rig.position_qty() == Decimal(10000)
    assert rig.pending() == [("S", "STOP", "-10000", "REDUCE_ONLY")]


async def test_a_restart_recovers_from_the_store_and_the_log(venue: FakeOanda) -> None:
    first = OandaRig(venue)
    await first.enter(stop=1.0950)
    await first.adapter.close()

    venue.set_price("EUR_USD", "1.09400", "1.09410")  # the stop fills while the process is down

    second = OandaRig(venue, store=first.store)  # a new adapter: nothing remembered in memory
    state = first.store.get_state(f"ledger:{BOOK}")
    second.ledger.restore(Decimal(state["cash"]), first.store.load_positions(BOOK))
    await second.oms.recover()
    assert [o.role for o in second.working()] == [OrderRole.STOP_LOSS]
    await second.oms.poll_activity()
    assert second.position_qty() == Decimal(0)
    assert second.working() == []
    assert len(second.listener.trades) == 1
    assert (await second.reconciler.run()).clean
    await second.adapter.close()


async def test_the_emergency_procedure_cancels_and_closes_through_the_adapter(rig: OandaRig) -> None:
    await rig.enter(stop=1.0950)
    intent = rig.intent("GBP_USD", order_type=OrderType.LIMIT, entry_price=1.2500, stop=1.2450)
    rig.fake.set_price("GBP_USD", "1.26000", "1.26010")
    await rig.oms.submit_entry(intent, rig.decision(intent, "5000"))
    assert len(rig.fake.pending()) == 2

    report = await secure_venue(rig.adapter, "ts", rig.clock, book=BOOK, flatten=True)
    assert report.ok, report.text()
    assert rig.fake.pending() == []
    assert rig.fake.positions == {}
    assert report.closed == ["EUR_USD"]
    assert len(report.cancelled) == 2  # the resting entry, then the stop that guarded nothing
