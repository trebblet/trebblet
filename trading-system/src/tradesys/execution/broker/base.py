"""The venue-facing contract.

A broker adapter is a thin, *stateless* translation layer.  It owns no trading
logic: retries, rate limits, idempotency and order state all live above it, so
adding a venue means implementing these few calls and nothing else.

Error contract (see :mod:`tradesys.core.errors`):

* ``TransientBrokerError`` - the request certainly did not take effect.
* ``UnknownOrderOutcome``  - a mutating request may have taken effect.
* ``BrokerRejectError``    - the venue refused the request for a business reason.
* ``BrokerAuthError``      - credentials were refused.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Protocol, runtime_checkable

from tradesys.core.types import OrderType, Quote, Side, TimeInForce


class BrokerOrderState(StrEnum):
    #: Accepted and still able to fill.
    WORKING = "WORKING"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


@dataclass(frozen=True, slots=True)
class OrderRequest:
    #: Our deterministic order id; the venue must echo it back on orders and fills.
    client_order_id: str
    symbol: str
    side: Side
    qty: Decimal
    order_type: OrderType
    tif: TimeInForce
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    #: The order may only reduce the account's net position in the symbol.
    reduce_only: bool = False
    #: Free-text label stored at the venue (strategy id).
    tag: str = ""


@dataclass(frozen=True, slots=True)
class BrokerFill:
    #: Venue-unique execution id: the handle that makes fill handling idempotent.
    fill_id: str
    client_order_id: str | None
    broker_order_id: str
    symbol: str
    side: Side
    qty: Decimal
    price: Decimal
    #: Account-currency commission as a positive cost.
    commission: Decimal
    ts: datetime


@dataclass(frozen=True, slots=True)
class BrokerOrder:
    broker_order_id: str
    client_order_id: str | None
    symbol: str
    side: Side
    qty: Decimal
    filled_qty: Decimal
    state: BrokerOrderState
    order_type: OrderType
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    reason: str = ""


@dataclass(frozen=True, slots=True)
class SubmitResult:
    broker_order_id: str
    state: BrokerOrderState
    fills: tuple[BrokerFill, ...] = ()
    reason: str = ""


@dataclass(frozen=True, slots=True)
class BrokerPosition:
    symbol: str
    #: Signed net quantity.
    qty: Decimal
    avg_price: Decimal | None = None


@dataclass(frozen=True, slots=True)
class AccountSnapshot:
    #: Cash including realised PnL, excluding unrealised PnL.
    balance: Decimal
    #: Net asset value: balance plus unrealised PnL.
    equity: Decimal
    unrealized: Decimal
    margin_used: Decimal
    margin_available: Decimal
    currency: str
    ts: datetime


@dataclass(frozen=True, slots=True)
class CashEvent:
    """A balance movement that is not a trade: financing, transfer, fee."""

    event_id: str
    kind: str
    amount: Decimal
    ts: datetime
    symbol: str = ""


@dataclass(frozen=True, slots=True)
class ActivityBatch:
    """Everything that happened at the venue after a cursor."""

    cursor: str
    fills: tuple[BrokerFill, ...] = ()
    cash_events: tuple[CashEvent, ...] = ()
    #: Orders the venue closed on its own initiative (cancelled, expired).
    order_updates: tuple[BrokerOrder, ...] = ()


class BrokerAdapter(Protocol):
    name: str
    #: True for the built-in simulator: it can never touch real money.
    is_simulated: bool

    async def connect(self) -> None: ...

    async def close(self) -> None: ...

    async def submit_order(self, request: OrderRequest) -> SubmitResult: ...

    async def cancel_order(self, client_order_id: str, broker_order_id: str | None) -> bool:
        """True when the venue cancelled it; False when it was not cancellable (gone or done)."""
        ...

    async def get_order(self, client_order_id: str) -> BrokerOrder | None:
        """Look an order up by *our* id.  ``None`` means the venue has never seen it."""
        ...

    async def open_orders(self) -> list[BrokerOrder]: ...

    async def positions(self) -> list[BrokerPosition]: ...

    async def account(self) -> AccountSnapshot: ...

    async def activity_since(self, cursor: str) -> ActivityBatch:
        """Fills and cash events after ``cursor`` ("" means from the adapter's start point)."""
        ...

    async def initial_cursor(self) -> str:
        """Cursor for "now", used the first time a book connects to an account."""
        ...


@runtime_checkable
class QuoteDriven(Protocol):
    """Implemented by simulated venues, which match orders against our own quotes."""

    def on_quote(self, quote: Quote) -> bool:
        """Feed one quote.  Returns True when it produced activity to collect."""
        ...
