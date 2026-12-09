"""OANDA v20 REST adapter.

Scope and honesty
-----------------
This module is written against OANDA's published v20 REST documentation and is
exercised in the test-suite against a local fake of that API.  It has **not**
been run against a real OANDA account from here.  Before it carries real orders,
run the practice-account checklist in ``docs/deployment.md``; the items most
worth confirming are marked ``VERIFY`` below.

Design notes
------------
* The adapter is a stateless translation layer (see :mod:`.base`).  Retries,
  rate limits and order state live above it.
* Our deterministic order id travels as ``clientExtensions.id`` and comes back
  as ``clientOrderID`` on fills, which is what makes fill handling idempotent.
* OANDA only refuses a duplicate client id while the first order is still
  *pending*, so the venue does **not** make order submission idempotent for us.
  That is why a submission with an unknown outcome is never repeated: it is
  resolved from the account's transaction log, which is the venue's own
  append-only record of everything it did.
* Failures are classified by what they prove.  A request that never left
  (connection refused, HTTP 429) is *transient*; a mutating request that may
  have arrived (timeout, dropped connection, 5xx) is an *unknown outcome*.
* An OANDA order is filled by exactly one transaction (``fillingTransactionID``
  is singular).  An execution for less than the order - a reduce-only order
  larger than the position it closed - therefore ends the order: the remainder
  is reported as cancelled instead of being left "working" for ever.
"""

from __future__ import annotations

import dataclasses
import logging
from collections import OrderedDict
from collections.abc import Mapping
from decimal import Decimal, InvalidOperation
from typing import Any

import aiohttp

from tradesys.core.clock import Clock
from tradesys.core.decimal_util import ZERO
from tradesys.core.errors import (
    BrokerAuthError,
    BrokerError,
    BrokerRejectError,
    ConfigError,
    TransientBrokerError,
    UnknownOrderOutcome,
)
from tradesys.core.instruments import Instrument
from tradesys.core.timeutil import parse_ts
from tradesys.core.types import OrderType, Side, TimeInForce
from tradesys.execution.broker.base import (
    AccountSnapshot,
    ActivityBatch,
    BrokerFill,
    BrokerOrder,
    BrokerOrderState,
    BrokerPosition,
    CashEvent,
    OrderRequest,
    SubmitResult,
)

log = logging.getLogger("tradesys.oanda")

REST_HOSTS = {
    "practice": "https://api-fxpractice.oanda.com",
    "live": "https://api-fxtrade.oanda.com",
}

#: Transaction types that create an order, mapped to our order type.
_CREATE_TYPES: dict[str, OrderType] = {
    "MARKET_ORDER": OrderType.MARKET,
    "LIMIT_ORDER": OrderType.LIMIT,
    "STOP_ORDER": OrderType.STOP,
    "MARKET_IF_TOUCHED_ORDER": OrderType.STOP,
    "TAKE_PROFIT_ORDER": OrderType.LIMIT,
    "STOP_LOSS_ORDER": OrderType.STOP,
    "TRAILING_STOP_LOSS_ORDER": OrderType.STOP,
}
_ORDER_TYPES: dict[str, OrderType] = {
    "MARKET": OrderType.MARKET,
    "LIMIT": OrderType.LIMIT,
    "STOP": OrderType.STOP,
    "MARKET_IF_TOUCHED": OrderType.STOP,
    "TAKE_PROFIT": OrderType.LIMIT,
    "STOP_LOSS": OrderType.STOP,
    "TRAILING_STOP_LOSS": OrderType.STOP,
}
_ORDER_STATES: dict[str, BrokerOrderState] = {
    "PENDING": BrokerOrderState.WORKING,
    "FILLED": BrokerOrderState.FILLED,
    "TRIGGERED": BrokerOrderState.FILLED,
    "CANCELLED": BrokerOrderState.CANCELED,
}
#: Reasons with which the venue takes an order off the book because its time ran out.
_EXPIRY_REASONS = frozenset({"TIME_IN_FORCE_EXPIRED"})
#: Our reason for the part of an order that its single filling transaction left unfilled.
REMAINDER_NOT_FILLED = "REMAINDER_NOT_FILLED"
_MAX_PAGES = 20
_CACHE_SIZE = 5_000


def _dec(value: Any, default: Decimal = ZERO) -> Decimal:
    if value is None or value == "":
        return default
    try:
        return Decimal(str(value))
    except InvalidOperation as exc:
        raise BrokerError(f"venue sent a non-numeric value {value!r}") from exc


class OandaClient:
    """HTTP plumbing shared by the trading adapter and the market-data feed."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        timeout_s: float = 8.0,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept-Datetime-Format": "RFC3339",
            "Content-Type": "application/json",
        }
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)
        self._session = session
        self._owns_session = session is None

    async def open(self) -> None:
        if self._session is None or self._session.closed:
            # A few persistent connections: OANDA limits new connections to two per second.
            self._session = aiohttp.ClientSession(
                timeout=self._timeout, connector=aiohttp.TCPConnector(limit=4, ttl_dns_cache=300)
            )
            self._owns_session = True

    async def close(self) -> None:
        if self._session is not None and self._owns_session and not self._session.closed:
            await self._session.close()
        self._session = None

    async def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, str] | None = None,
        body: Mapping[str, Any] | None = None,
        mutating: bool = False,
        accept: tuple[int, ...] = (200, 201),
    ) -> tuple[int, dict[str, Any]]:
        """One API call.  Returns ``(status, json)`` for statuses in ``accept``.

        Everything else is raised as the broker error that says what the failure
        proves about whether the request took effect.
        """
        await self.open()
        assert self._session is not None
        what = f"{method} {path}"

        def unsure(detail: str) -> BrokerError:
            if mutating:
                return UnknownOrderOutcome(f"{what}: {detail}")
            return TransientBrokerError(f"{what}: {detail}")

        try:
            async with self._session.request(
                method, self._base + path, params=params, json=body, headers=self._headers
            ) as response:
                status = response.status
                retry_after = response.headers.get("Retry-After")
                try:
                    payload = await response.json(content_type=None)
                except (ValueError, aiohttp.ClientPayloadError):
                    payload = None
        except aiohttp.ClientConnectorError as exc:
            # The connection was never established, so nothing was sent.
            raise TransientBrokerError(f"{what}: cannot connect: {exc}") from exc
        except TimeoutError as exc:
            raise unsure("timed out") from exc
        except aiohttp.ClientError as exc:
            raise unsure(f"{type(exc).__name__}: {exc}") from exc

        if status in (401, 403):
            raise BrokerAuthError(f"{what}: HTTP {status} (token refused or not allowed for this account)")
        if status == 429:
            delay = 1.0
            if retry_after:
                try:
                    delay = max(float(retry_after), 0.1)
                except ValueError:
                    delay = 1.0
            raise TransientBrokerError(f"{what}: rate limited by the venue", retry_after_s=delay)
        if status >= 500:
            raise unsure(f"HTTP {status}")
        if not isinstance(payload, dict):
            raise unsure(f"HTTP {status} with an unreadable body")
        if status in accept:
            return status, payload
        code = str(payload.get("errorCode") or f"HTTP_{status}")
        message = str(payload.get("errorMessage") or "request refused")
        raise BrokerRejectError(f"{what}: {message}", code=code)


class OandaAdapter:
    is_simulated = False

    def __init__(
        self,
        *,
        name: str,
        environment: str,
        account_id: str,
        token: str,
        instruments: Mapping[str, Instrument],
        prefix: str,
        clock: Clock,
        request_timeout_s: float = 8.0,
        account_currency: str | None = None,
        base_url: str | None = None,
    ) -> None:
        if base_url is None:
            if environment not in REST_HOSTS:
                raise ConfigError(f"unknown OANDA environment {environment!r}")
            base_url = REST_HOSTS[environment]
        self.name = name
        self.environment = environment
        self._account_id = account_id
        self._root = f"/v3/accounts/{account_id}"
        self._instruments = dict(instruments)
        self._prefix = prefix
        self._clock = clock
        self._account_currency = account_currency
        self._client = OandaClient(base_url, token, timeout_s=request_timeout_s)
        self._connected = False
        #: Orders learnt from the transaction log, by our client id (bounded).
        self._seen: OrderedDict[str, BrokerOrder] = OrderedDict()
        #: Venue order id -> our client id, to label cancel transactions.
        self._client_ids: OrderedDict[str, str] = OrderedDict()
        self._fill_ids: OrderedDict[str, None] = OrderedDict()

    # ------------------------------------------------------------------
    # connection
    # ------------------------------------------------------------------

    async def connect(self) -> None:
        """Open the session and refuse to continue on an account we cannot trade safely."""
        await self._client.open()
        if self._connected:
            return
        _status, payload = await self._client.request("GET", f"{self._root}/summary")
        account = payload.get("account") or {}
        currency = str(account.get("currency") or "")
        if self._account_currency and currency and currency != self._account_currency:
            raise ConfigError(
                f"{self.name}: the account is denominated in {currency} but system.account_currency is "
                f"{self._account_currency}"
            )
        if account.get("hedgingEnabled") is True:
            raise ConfigError(
                f"{self.name}: this account has hedging enabled; the order manager assumes one net "
                "position per instrument - use a netting account"
            )
        await self._check_instruments()
        self._connected = True
        log.info("connected to OANDA %s account (currency %s)", self.environment, currency or "?")

    async def _check_instruments(self) -> None:
        """Compare our instrument specifications with the venue's before trading on them."""
        _status, payload = await self._client.request(
            "GET", f"{self._root}/instruments", params={"instruments": ",".join(sorted(self._instruments))}
        )
        listed = {str(item.get("name")): item for item in payload.get("instruments") or []}
        problems: list[str] = []
        for symbol, inst in sorted(self._instruments.items()):
            spec = listed.get(symbol)
            if spec is None:
                problems.append(f"{symbol}: not tradeable on this account")
                continue
            precision = spec.get("displayPrecision")
            if isinstance(precision, int) and inst.price_precision > precision:
                problems.append(
                    f"{symbol}: price_precision {inst.price_precision} is finer than the venue's {precision}"
                )
            units = spec.get("tradeUnitsPrecision")
            if isinstance(units, int) and inst.qty_step < Decimal(1).scaleb(-units):
                problems.append(f"{symbol}: qty_step {inst.qty_step} is finer than the venue allows")
            minimum = spec.get("minimumTradeSize")
            if minimum is not None and inst.min_qty < _dec(minimum):
                problems.append(f"{symbol}: min_qty {inst.min_qty} is below the venue minimum {minimum}")
        if problems:
            raise ConfigError(
                f"{self.name}: instrument configuration does not match the venue: " + "; ".join(problems)
            )

    async def close(self) -> None:
        self._connected = False
        await self._client.close()

    # ------------------------------------------------------------------
    # translation helpers
    # ------------------------------------------------------------------

    def _remember(self, order: BrokerOrder) -> None:
        if order.broker_order_id and order.client_order_id:
            self._client_ids[order.broker_order_id] = order.client_order_id
            self._client_ids.move_to_end(order.broker_order_id)
            while len(self._client_ids) > _CACHE_SIZE:
                self._client_ids.popitem(last=False)
        if order.client_order_id:
            self._seen[order.client_order_id] = order
            self._seen.move_to_end(order.client_order_id)
            while len(self._seen) > _CACHE_SIZE:
                self._seen.popitem(last=False)

    def _first_sight(self, fill_id: str) -> bool:
        """True the first time an execution id is seen (the reply and the log both carry it)."""
        if fill_id in self._fill_ids:
            return False
        self._fill_ids[fill_id] = None
        while len(self._fill_ids) > _CACHE_SIZE:
            self._fill_ids.popitem(last=False)
        return True

    def _note_fill(self, fill: BrokerFill) -> BrokerOrder | None:
        """Advance the cached view of an order by its execution.

        Returns the order when the execution left part of it unfilled: that part is dead
        (see the module notes) and the caller announces it as cancelled.
        """
        if not self._first_sight(fill.fill_id):
            return None
        known = self._seen.get(fill.client_order_id) if fill.client_order_id else None
        if known is None or known.qty <= ZERO:
            return None
        filled = known.filled_qty + fill.qty
        if filled >= known.qty:
            self._remember(dataclasses.replace(known, filled_qty=filled, state=BrokerOrderState.FILLED))
            return None
        short = dataclasses.replace(
            known, filled_qty=filled, state=BrokerOrderState.CANCELED, reason=REMAINDER_NOT_FILLED
        )
        self._remember(short)
        return short

    @staticmethod
    def _client_id(data: Mapping[str, Any]) -> str | None:
        ext = data.get("clientExtensions")
        if isinstance(ext, dict) and ext.get("id"):
            return str(ext["id"])
        value = data.get("clientOrderID")
        return str(value) if value else None

    def _fill(self, txn: Mapping[str, Any]) -> BrokerFill:
        units = _dec(txn.get("units"))
        price = txn.get("price") or txn.get("fullVWAP")
        if price is None and isinstance(txn.get("tradeOpened"), dict):
            price = txn["tradeOpened"].get("price")
        if units == ZERO or price is None:
            raise BrokerError(f"fill transaction {txn.get('id')} has no units or price")
        commission = abs(_dec(txn.get("commission"))) + abs(_dec(txn.get("guaranteedExecutionFee")))
        return BrokerFill(
            fill_id=str(txn["id"]),
            client_order_id=self._client_id(txn),
            broker_order_id=str(txn.get("orderID") or ""),
            symbol=str(txn.get("instrument") or ""),
            side=Side.BUY if units > ZERO else Side.SELL,
            qty=abs(units),
            price=_dec(price),
            commission=commission,
            ts=parse_ts(str(txn["time"])),
        )

    def _order_view(
        self,
        data: Mapping[str, Any],
        *,
        order_id: str,
        state: BrokerOrderState,
        order_type: OrderType,
        reason: str = "",
    ) -> BrokerOrder:
        units = _dec(data.get("units"))
        price = _dec(data.get("price"), ZERO) if data.get("price") is not None else None
        filled = abs(units) if state is BrokerOrderState.FILLED else ZERO
        return BrokerOrder(
            broker_order_id=order_id,
            client_order_id=self._client_id(data),
            symbol=str(data.get("instrument") or ""),
            side=Side.SELL if units < ZERO else Side.BUY,
            qty=abs(units),
            filled_qty=filled,
            state=state,
            order_type=order_type,
            limit_price=price if order_type is OrderType.LIMIT else None,
            stop_price=price if order_type is OrderType.STOP else None,
            reason=reason,
        )

    def _from_order(self, data: Mapping[str, Any]) -> BrokerOrder:
        """An Order object as returned by the orders endpoints."""
        state = _ORDER_STATES.get(str(data.get("state")), BrokerOrderState.WORKING)
        order_type = _ORDER_TYPES.get(str(data.get("type")), OrderType.LIMIT)
        return self._order_view(data, order_id=str(data.get("id") or ""), state=state, order_type=order_type)

    def _retired(
        self, order_id: str, client_id: str | None, state: BrokerOrderState, reason: str
    ) -> BrokerOrder:
        """A venue-initiated end of an order we may know only by id."""
        known = self._seen.get(client_id) if client_id else None
        if known is not None:
            return BrokerOrder(
                broker_order_id=order_id or known.broker_order_id,
                client_order_id=client_id,
                symbol=known.symbol,
                side=known.side,
                qty=known.qty,
                filled_qty=known.filled_qty,
                state=state,
                order_type=known.order_type,
                limit_price=known.limit_price,
                stop_price=known.stop_price,
                reason=reason,
            )
        return BrokerOrder(
            broker_order_id=order_id,
            client_order_id=client_id,
            symbol="",
            side=Side.BUY,
            qty=ZERO,
            filled_qty=ZERO,
            state=state,
            order_type=OrderType.MARKET,
            reason=reason,
        )

    # ------------------------------------------------------------------
    # order entry
    # ------------------------------------------------------------------

    def _order_body(self, request: OrderRequest) -> dict[str, Any]:
        inst = self._instruments.get(request.symbol)
        if inst is None:
            raise BrokerRejectError(f"unknown instrument {request.symbol}", code="UNKNOWN_INSTRUMENT")
        units = format(request.qty if request.side is Side.BUY else -request.qty, "f")
        order: dict[str, Any] = {
            "instrument": request.symbol,
            "units": units,
            # VERIFY on a practice account: REDUCE_ONLY must never open or flip a position.
            "positionFill": "REDUCE_ONLY" if request.reduce_only else "DEFAULT",
            "clientExtensions": {"id": request.client_order_id, "tag": request.tag[:128]},
        }
        if request.order_type is OrderType.MARKET:
            order["type"] = "MARKET"
            # Market orders are FOK or IOC at OANDA; nothing may rest.
            order["timeInForce"] = "IOC" if request.tif is TimeInForce.IOC else "FOK"
        elif request.order_type is OrderType.LIMIT:
            if request.limit_price is None:
                raise BrokerRejectError("limit order without a price", code="PRICE_MISSING")
            order["type"] = "LIMIT"
            order["price"] = format(inst.price(request.limit_price), "f")
            order["timeInForce"] = "GTC"  # lifetime is enforced by the order manager's TTL
        else:
            if request.stop_price is None:
                raise BrokerRejectError("stop order without a trigger price", code="PRICE_MISSING")
            order["type"] = "STOP"
            order["price"] = format(inst.price(request.stop_price), "f")
            order["timeInForce"] = "GTC"
        return {"order": order}

    async def submit_order(self, request: OrderRequest) -> SubmitResult:
        body = self._order_body(request)
        status, payload = await self._client.request(
            "POST", f"{self._root}/orders", body=body, mutating=True, accept=(201, 400, 404)
        )
        if status != 201:
            reject = payload.get("orderRejectTransaction") or {}
            code = str(reject.get("rejectReason") or payload.get("errorCode") or f"HTTP_{status}")
            if code == "CLIENT_ORDER_ID_ALREADY_EXISTS":
                code = "DUPLICATE_CLIENT_ORDER_ID"
            raise BrokerRejectError(str(payload.get("errorMessage") or code), code=code)
        created = payload.get("orderCreateTransaction")
        if not isinstance(created, dict) or not created.get("id"):
            raise UnknownOrderOutcome("order accepted but the reply carried no create transaction")
        order_id = str(created["id"])
        view = self._order_view(
            created,
            order_id=order_id,
            state=BrokerOrderState.WORKING,
            order_type=request.order_type,
        )
        fills: list[BrokerFill] = []
        state = BrokerOrderState.WORKING
        reason = ""
        filled = payload.get("orderFillTransaction")
        if isinstance(filled, dict):
            fill = self._fill(filled)
            fills.append(fill)
            self._first_sight(fill.fill_id)
            if fill.qty >= request.qty:
                state = BrokerOrderState.FILLED
            else:
                state, reason = BrokerOrderState.CANCELED, REMAINDER_NOT_FILLED
        cancelled = payload.get("orderCancelTransaction")
        if isinstance(cancelled, dict):
            reason = str(cancelled.get("reason") or "cancelled by venue")
            state = BrokerOrderState.EXPIRED if reason in _EXPIRY_REASONS else BrokerOrderState.CANCELED
        self._remember(
            BrokerOrder(
                broker_order_id=order_id,
                client_order_id=request.client_order_id,
                symbol=request.symbol,
                side=request.side,
                qty=request.qty,
                filled_qty=sum((f.qty for f in fills), ZERO),
                state=state,
                order_type=request.order_type,
                limit_price=view.limit_price,
                stop_price=view.stop_price,
                reason=reason,
            )
        )
        return SubmitResult(order_id, state, tuple(fills), reason)

    async def cancel_order(self, client_order_id: str, broker_order_id: str | None) -> bool:
        specifier = broker_order_id or f"@{client_order_id}"
        # Cancelling twice is harmless, so a lost reply is an ordinary retryable failure.
        status, payload = await self._client.request(
            "PUT", f"{self._root}/orders/{specifier}/cancel", accept=(200, 404)
        )
        # 404 means the order is unknown or no longer pending: there is nothing left to cancel.
        return status == 200 and isinstance(payload.get("orderCancelTransaction"), dict)

    async def get_order(self, client_order_id: str) -> BrokerOrder | None:
        status, payload = await self._client.request(
            "GET", f"{self._root}/orders/@{client_order_id}", accept=(200, 404)
        )
        data = payload.get("order") if status == 200 else None
        if not isinstance(data, dict):
            # VERIFY: whether a lookup by client id still finds an order once it has filled or
            # been cancelled.  We do not depend on it: the transaction log told us about it.
            return self._seen.get(client_order_id)
        order = self._from_order(data)
        if order.client_order_id is None:
            order = dataclasses.replace(order, client_order_id=client_order_id)
        if order.state is BrokerOrderState.FILLED:
            order = await self._settled(order, data)
        self._remember(order)
        return order

    async def _settled(self, order: BrokerOrder, data: Mapping[str, Any]) -> BrokerOrder:
        """How much of a finished order was really executed.

        The Order object does not say; the transaction that filled it does.
        """
        known = self._seen.get(order.client_order_id or "")
        if known is not None and known.state is not BrokerOrderState.WORKING:
            return known  # already settled from the transaction log
        txn_id = data.get("fillingTransactionID")
        if not txn_id:
            return order
        _status, payload = await self._client.request("GET", f"{self._root}/transactions/{txn_id}")
        txn = payload.get("transaction")
        if not isinstance(txn, dict):
            raise TransientBrokerError(f"transaction {txn_id} could not be read")
        executed = abs(_dec(txn.get("units")))
        if executed >= order.qty:
            return dataclasses.replace(order, filled_qty=executed)
        return dataclasses.replace(
            order, filled_qty=executed, state=BrokerOrderState.CANCELED, reason=REMAINDER_NOT_FILLED
        )

    async def open_orders(self) -> list[BrokerOrder]:
        _status, payload = await self._client.request("GET", f"{self._root}/pendingOrders")
        orders = [self._from_order(item) for item in payload.get("orders") or [] if isinstance(item, dict)]
        for order in orders:
            self._remember(order)
        return orders

    # ------------------------------------------------------------------
    # account
    # ------------------------------------------------------------------

    async def positions(self) -> list[BrokerPosition]:
        _status, payload = await self._client.request("GET", f"{self._root}/openPositions")
        out: list[BrokerPosition] = []
        for item in payload.get("positions") or []:
            long_side = item.get("long") or {}
            short_side = item.get("short") or {}
            long_units = _dec(long_side.get("units"))
            short_units = _dec(short_side.get("units"))  # negative
            net = long_units + short_units
            if net == ZERO:
                continue
            side = long_side if net > ZERO else short_side
            price = side.get("averagePrice")
            out.append(BrokerPosition(str(item.get("instrument")), net, _dec(price) if price else None))
        return sorted(out, key=lambda p: p.symbol)

    async def account(self) -> AccountSnapshot:
        _status, payload = await self._client.request("GET", f"{self._root}/summary")
        account = payload.get("account")
        if not isinstance(account, dict):
            raise TransientBrokerError("account summary reply carried no account")
        return AccountSnapshot(
            balance=_dec(account.get("balance")),
            equity=_dec(account.get("NAV")),
            unrealized=_dec(account.get("unrealizedPL")),
            margin_used=_dec(account.get("marginUsed")),
            margin_available=_dec(account.get("marginAvailable")),
            currency=str(account.get("currency") or ""),
            ts=self._clock.now(),
        )

    async def initial_cursor(self) -> str:
        _status, payload = await self._client.request("GET", f"{self._root}/summary")
        last = payload.get("lastTransactionID") or (payload.get("account") or {}).get("lastTransactionID")
        if not last:
            raise TransientBrokerError("account summary reply carried no lastTransactionID")
        return str(last)

    async def activity_since(self, cursor: str) -> ActivityBatch:
        """Everything the venue did after transaction ``cursor``, in the venue's order."""
        if not cursor:
            cursor = await self.initial_cursor()
        fills: list[BrokerFill] = []
        cash: list[CashEvent] = []
        updates: list[BrokerOrder] = []
        position = cursor
        for _page in range(_MAX_PAGES):
            _status, payload = await self._client.request(
                "GET", f"{self._root}/transactions/sinceid", params={"id": position}
            )
            transactions = [t for t in payload.get("transactions") or [] if isinstance(t, dict)]
            for txn in transactions:
                self._absorb(txn, fills, cash, updates)
                position = str(txn.get("id") or position)
            last = str(payload.get("lastTransactionID") or position)
            if not transactions or not _before(position, last):
                break
        return ActivityBatch(position, tuple(fills), tuple(cash), tuple(updates))

    def _absorb(
        self,
        txn: Mapping[str, Any],
        fills: list[BrokerFill],
        cash: list[CashEvent],
        updates: list[BrokerOrder],
    ) -> None:
        kind = str(txn.get("type") or "")
        txn_id = str(txn.get("id") or "")
        if kind == "ORDER_FILL":
            fill = self._fill(txn)
            fills.append(fill)
            short = self._note_fill(fill)
            if short is not None:
                updates.append(short)
            financing = _dec(txn.get("financing"))
            if financing != ZERO:
                cash.append(
                    CashEvent(
                        f"{txn_id}:financing",
                        "FINANCING",
                        financing,
                        parse_ts(str(txn["time"])),
                        str(txn.get("instrument") or ""),
                    )
                )
        elif kind in _CREATE_TYPES:
            order = self._order_view(
                txn, order_id=txn_id, state=BrokerOrderState.WORKING, order_type=_CREATE_TYPES[kind]
            )
            known = self._seen.get(order.client_order_id) if order.client_order_id else None
            if known is not None and known.broker_order_id == txn_id:
                # The submit reply already told us about this order, perhaps more than "created".
                updates.append(known)
            else:
                self._remember(order)
                updates.append(order)
        elif kind.endswith("_ORDER_REJECT") and kind[: -len("_REJECT")] in _CREATE_TYPES:
            reason = str(txn.get("rejectReason") or "rejected by venue")
            client_id = self._client_id(txn)
            known = self._seen.get(client_id) if client_id else None
            if reason == "CLIENT_ORDER_ID_ALREADY_EXISTS" or (
                known is not None and known.state is not BrokerOrderState.REJECTED
            ):
                # A refused repeat of a request whose order exists: that order is unaffected.
                return
            order = self._order_view(
                txn,
                order_id=txn_id,
                state=BrokerOrderState.REJECTED,
                order_type=_CREATE_TYPES[kind[: -len("_REJECT")]],
                reason=reason,
            )
            self._remember(order)
            updates.append(order)
        elif kind == "ORDER_CANCEL":
            order_id = str(txn.get("orderID") or "")
            client_id = self._client_id(txn) or self._client_ids.get(order_id)
            reason = str(txn.get("reason") or "cancelled")
            state = BrokerOrderState.EXPIRED if reason in _EXPIRY_REASONS else BrokerOrderState.CANCELED
            order = self._retired(order_id, client_id, state, reason)
            self._remember(order)
            updates.append(order)
        elif kind == "DAILY_FINANCING":
            amount = _dec(txn.get("financing"))
            if amount != ZERO:
                cash.append(CashEvent(txn_id, "FINANCING", amount, parse_ts(str(txn["time"]))))
        elif kind == "TRANSFER_FUNDS":
            amount = _dec(txn.get("amount"))
            if amount != ZERO:
                cash.append(CashEvent(txn_id, "TRANSFER", amount, parse_ts(str(txn["time"]))))
        elif kind == "DIVIDEND_ADJUSTMENT":
            amount = _dec(txn.get("dividendAdjustment"))
            if amount != ZERO:
                cash.append(CashEvent(txn_id, "ADJUSTMENT", amount, parse_ts(str(txn["time"]))))


def _before(a: str, b: str) -> bool:
    """Transaction ids are increasing integers sent as strings."""
    try:
        return int(a) < int(b)
    except ValueError:
        return a != b
