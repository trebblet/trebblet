"""An in-memory stand-in for the part of OANDA's v20 REST API that this system uses.

It follows the published v20 documentation for request and response shapes
(``orderCreateTransaction`` / ``orderFillTransaction`` / ``orderCancelTransaction``
replies, the append-only transaction log, ``lastTransactionID`` on every reply,
nanosecond RFC 3339 timestamps, numbers sent as strings).

Where the documentation is silent it is deliberately *pessimistic*, so the code
under test cannot lean on behaviour the real venue may not have:

* a lookup by client id (``/orders/@id``) finds only **pending** orders unless
  ``lookup_finds_finished`` is switched on;
* a client id may be reused once the earlier order is no longer pending;
* a ``REDUCE_ONLY`` order larger than the position is filled for the position
  only and gets **no** cancel transaction for the remainder;
* ``REDUCE_ONLY`` with nothing to reduce is cancelled with a reason this fake
  invented (``NOTHING_TO_REDUCE``) - the real reason is unknown to us.

It is a fake, not an emulator: margin, financing and trade-level bookkeeping are
not modelled.  Passing these tests shows the adapter speaks the documented
protocol; it does not replace the practice-account checklist.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestServer

from tradesys.core.clock import Clock

ZERO = Decimal(0)
GRANULARITY_S = {"M1": 60, "M5": 300, "M15": 900, "M30": 1800, "H1": 3600, "H4": 14400, "D": 86400}
CREATE_TYPE = {"MARKET": "MARKET_ORDER", "LIMIT": "LIMIT_ORDER", "STOP": "STOP_ORDER"}


def stamp(ts: datetime) -> str:
    """RFC 3339 with nanoseconds, as OANDA sends it."""
    return ts.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f") + "000Z"


def read_time(text: str) -> datetime:
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


@dataclass
class Fault:
    """One injected failure for requests whose method and path match.

    ``kind``: ``status`` (reply with ``status``), ``drop`` (close the connection
    without replying), ``stall`` (reply only after ``delay_s``) or ``garbage`` (a body
    that is not JSON).  With ``after`` the request is carried out first - the reply is
    what gets lost.
    """

    method: str
    path_part: str
    kind: str = "status"
    status: int = 503
    times: int = 1
    after: bool = False
    delay_s: float = 0.0
    headers: dict[str, str] = field(default_factory=dict)
    body: dict[str, Any] | None = None

    def matches(self, request: web.Request) -> bool:
        return self.times > 0 and request.method == self.method and self.path_part in request.path


@dataclass
class Candle:
    open_ts: datetime
    o: float
    h: float
    low: float
    c: float
    volume: int = 100
    complete: bool = True


class FakeOanda:
    def __init__(
        self,
        clock: Clock,
        *,
        account_id: str = "101-004-7654321-001",
        token: str = "practice-token-0123456789",
        currency: str = "USD",
        balance: str = "100000",
        hedging: bool = False,
    ) -> None:
        self.clock = clock
        self.account_id = account_id
        self.token = token
        self.currency = currency
        self.balance = Decimal(balance)
        self.hedging = hedging
        #: Behaviour switches (see the module notes).
        self.lookup_finds_finished = False
        self.ioc_remainder_cancel = True
        self.page_size = 1000
        #: Units fillable per execution; ``None`` is unlimited.
        self.liquidity: Decimal | None = None
        self.instruments: dict[str, dict[str, Any]] = {}
        for name, precision in (("EUR_USD", 5), ("GBP_USD", 5), ("USD_JPY", 3)):
            self.add_instrument(name, precision)
        self.prices: dict[str, tuple[Decimal, Decimal, bool, datetime]] = {}
        self.candles: dict[tuple[str, str], list[Candle]] = {}
        self.orders: dict[str, dict[str, Any]] = {}
        self.positions: dict[str, tuple[Decimal, Decimal]] = {}  # units, average price
        self.transactions: list[dict[str, Any]] = []
        self._next_id = 1000
        self.faults: list[Fault] = []
        self.calls: list[tuple[str, str, dict[str, str], Any]] = []
        self._server: TestServer | None = None
        self._txn("CREATE", {})  # every account starts with a transaction

    # ------------------------------------------------------------------
    # test controls
    # ------------------------------------------------------------------

    def add_instrument(
        self, name: str, precision: int, *, units_precision: int = 0, minimum: str = "1"
    ) -> None:
        self.instruments[name] = {
            "name": name,
            "type": "CURRENCY",
            "displayName": name.replace("_", "/"),
            "pipLocation": -(precision - 1),
            "displayPrecision": precision,
            "tradeUnitsPrecision": units_precision,
            "minimumTradeSize": minimum,
            "marginRate": "0.02",
        }

    def set_price(self, symbol: str, bid: float | str, ask: float | str, *, tradeable: bool = True) -> None:
        """Publish a price and let resting orders trade against it."""
        self.prices[symbol] = (Decimal(str(bid)), Decimal(str(ask)), tradeable, self.clock.now())
        if tradeable:
            for order in [o for o in self.orders.values() if o["state"] == "PENDING"]:
                if order["instrument"] == symbol:
                    self._try_fill(order)

    def add_candles(self, symbol: str, granularity: str, candles: list[Candle]) -> None:
        series = self.candles.setdefault((symbol, granularity), [])
        series.extend(candles)
        series.sort(key=lambda c: c.open_ts)

    def fail(self, method: str, path_part: str, **kwargs: Any) -> Fault:
        fault = Fault(method, path_part, **kwargs)
        self.faults.append(fault)
        return fault

    def add_transaction(self, type_: str, **fields: Any) -> dict[str, Any]:
        """Something the venue did on its own (financing, a transfer, ...)."""
        return self._txn(type_, fields)

    def venue_cancel(self, client_id: str, reason: str) -> None:
        """The venue takes a pending order off the book."""
        order = self._pending_by_client_id(client_id)
        assert order is not None, f"no pending order {client_id}"
        self._cancel(order, reason)

    def units(self, symbol: str) -> Decimal:
        return self.positions.get(symbol, (ZERO, ZERO))[0]

    def pending(self) -> list[dict[str, Any]]:
        return [o for o in self.orders.values() if o["state"] == "PENDING"]

    def requests(self, method: str, path_part: str) -> list[tuple[str, str, dict[str, str], Any]]:
        return [c for c in self.calls if c[0] == method and path_part in c[1]]

    @property
    def last_id(self) -> str:
        return self.transactions[-1]["id"]

    @property
    def url(self) -> str:
        assert self._server is not None, "server not started"
        return str(self._server.make_url("")).rstrip("/")

    async def start(self) -> None:
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self._handle)
        self._server = TestServer(app)
        await self._server.start_server()

    async def stop(self) -> None:
        if self._server is not None:
            await self._server.close()
            self._server = None

    # ------------------------------------------------------------------
    # state
    # ------------------------------------------------------------------

    def _txn(self, type_: str, fields: dict[str, Any]) -> dict[str, Any]:
        txn = {
            "id": str(self._next_id),
            "time": stamp(self.clock.now()),
            "userID": 7654321,
            "accountID": self.account_id,
            "batchID": str(self._next_id),
            "type": type_,
            **fields,
        }
        self._next_id += 1
        self.transactions.append(txn)
        return txn

    def _pending_by_client_id(self, client_id: str) -> dict[str, Any] | None:
        for order in self.orders.values():
            if order["state"] == "PENDING" and order.get("clientExtensions", {}).get("id") == client_id:
                return order
        return None

    def _find(self, specifier: str, *, pending_only: bool) -> dict[str, Any] | None:
        if not specifier.startswith("@"):
            order = self.orders.get(specifier)
            return order if order is not None and (not pending_only or order["state"] == "PENDING") else None
        client_id = specifier[1:]
        found = self._pending_by_client_id(client_id)
        if found is not None or pending_only:
            return found
        matches = [o for o in self.orders.values() if o.get("clientExtensions", {}).get("id") == client_id]
        return matches[-1] if matches else None

    def _unrealized(self) -> Decimal:
        total = ZERO
        for symbol, (units, average) in self.positions.items():
            price = self.prices.get(symbol)
            if price is None or units == ZERO:
                continue
            mark = price[0] if units > ZERO else price[1]
            pl = (mark - average) * units
            total += pl / mark if symbol.startswith(self.currency + "_") else pl
        return total

    def _cancel(self, order: dict[str, Any], reason: str) -> dict[str, Any]:
        fields: dict[str, Any] = {"orderID": order["id"], "reason": reason}
        if "clientExtensions" in order:
            fields["clientOrderID"] = order["clientExtensions"]["id"]
        txn = self._txn("ORDER_CANCEL", fields)
        order["state"] = "CANCELLED"
        order["cancellingTransactionID"] = txn["id"]
        order["cancelledTime"] = txn["time"]
        return txn

    def _reducible(self, order: dict[str, Any]) -> Decimal:
        units = Decimal(order["units"])
        held = self.units(order["instrument"])
        if held == ZERO or (held > ZERO) == (units > ZERO):
            return ZERO
        return min(abs(held), abs(units))

    def _try_fill(self, order: dict[str, Any]) -> list[dict[str, Any]]:
        """Fill ``order`` if the current price allows.  Returns the transactions it caused."""
        symbol = order["instrument"]
        price = self.prices.get(symbol)
        units = Decimal(order["units"])
        buy = units > ZERO
        kind = order["type"]
        if price is None or not price[2]:
            if kind == "MARKET":
                return [self._cancel(order, "MARKET_HALTED")]
            return []
        bid, ask = price[0], price[1]
        level = ask if buy else bid
        if kind == "LIMIT":
            threshold = Decimal(order["price"])
            if (buy and ask > threshold) or (not buy and bid < threshold):
                return []
        elif kind == "STOP":
            threshold = Decimal(order["price"])
            if (buy and ask < threshold) or (not buy and bid > threshold):
                return []
        quantity = abs(units)
        if order["positionFill"] == "REDUCE_ONLY":
            quantity = self._reducible(order)
            if quantity == ZERO:
                return [self._cancel(order, "NOTHING_TO_REDUCE")]
        out: list[dict[str, Any]] = []
        remainder_cancel = False
        if self.liquidity is not None and quantity > self.liquidity:
            if kind == "MARKET" and order["timeInForce"] == "FOK":
                return [self._cancel(order, "INSUFFICIENT_LIQUIDITY")]
            quantity = self.liquidity
            remainder_cancel = kind == "MARKET" and self.ioc_remainder_cancel
        signed = quantity if buy else -quantity
        pl = self._apply_position(symbol, signed, level)
        self.balance += pl
        fields: dict[str, Any] = {
            "orderID": order["id"],
            "instrument": symbol,
            "units": format(signed, "f"),
            "requestedUnits": order["units"],
            "price": format(level, "f"),
            "fullVWAP": format(level, "f"),
            "reason": CREATE_TYPE[kind],
            "pl": format(pl, ".4f"),
            "financing": "0.0000",
            "commission": "0.0000",
            "guaranteedExecutionFee": "0.0000",
            "halfSpreadCost": format((ask - bid) / 2 * quantity, ".4f"),
            "accountBalance": format(self.balance, ".4f"),
        }
        if "clientExtensions" in order:
            fields["clientOrderID"] = order["clientExtensions"]["id"]
        fill = self._txn("ORDER_FILL", fields)
        order["state"] = "FILLED"
        order["fillingTransactionID"] = fill["id"]
        order["filledTime"] = fill["time"]
        out.append(fill)
        if remainder_cancel:
            # The order is already complete; only the announcement of the dead remainder follows.
            fields = {"orderID": order["id"], "reason": "INSUFFICIENT_LIQUIDITY"}
            if "clientExtensions" in order:
                fields["clientOrderID"] = order["clientExtensions"]["id"]
            out.append(self._txn("ORDER_CANCEL", fields))
        return out

    def _apply_position(self, symbol: str, signed: Decimal, price: Decimal) -> Decimal:
        """Net the execution into the position.  Returns realised P/L in account currency."""
        units, average = self.positions.get(symbol, (ZERO, ZERO))
        pl = ZERO
        if units == ZERO or (units > ZERO) == (signed > ZERO):
            total = units + signed
            average = (abs(units) * average + abs(signed) * price) / abs(total)
            self.positions[symbol] = (total, average)
            return pl
        closing = min(abs(units), abs(signed))
        pl = (price - average) * closing * (1 if units > ZERO else -1)
        if symbol.startswith(self.currency + "_"):
            pl = pl / price
        total = units + signed
        if total == ZERO:
            self.positions.pop(symbol, None)
        elif (total > ZERO) == (units > ZERO):
            self.positions[symbol] = (total, average)
        else:
            self.positions[symbol] = (total, price)  # flipped: the rest opens at this price
        return pl

    # ------------------------------------------------------------------
    # HTTP
    # ------------------------------------------------------------------

    def _reply(self, status: int, payload: dict[str, Any]) -> web.Response:
        return web.json_response({**payload, "lastTransactionID": self.last_id}, status=status)

    @staticmethod
    def _error(status: int, message: str, code: str | None = None) -> web.Response:
        payload: dict[str, Any] = {"errorMessage": message}
        if code:
            payload["errorCode"] = code
        return web.json_response(payload, status=status)

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        body: Any = None
        if request.can_read_body:
            body = await request.json()
        self.calls.append((request.method, request.path, dict(request.query), body))

        fault = next((f for f in self.faults if f.matches(request)), None)
        if fault is not None:
            fault.times -= 1
            if fault.after:
                await self._route(request, body)
            if fault.kind == "drop":
                assert request.transport is not None
                request.transport.close()
                return web.Response(status=500)
            if fault.kind == "garbage":
                return web.Response(text="<html>bad gateway</html>", status=fault.status)
            if fault.kind == "stall":
                await asyncio.sleep(fault.delay_s)
            return web.json_response(
                fault.body if fault.body is not None else {"errorMessage": "injected failure"},
                status=fault.status,
                headers=fault.headers,
            )
        return await self._route(request, body)

    async def _route(self, request: web.Request, body: Any) -> web.StreamResponse:
        if request.headers.get("Authorization") != f"Bearer {self.token}":
            return self._error(401, "Insufficient authorization to perform request.")
        parts = [p for p in request.path.split("/") if p]
        if len(parts) < 3 or parts[0] != "v3" or parts[1] != "accounts":
            return self._error(404, "unknown endpoint")
        if parts[2] != self.account_id:
            return self._error(403, "Insufficient authorization to perform request.")
        rest = parts[3:]
        method = request.method
        query = request.query
        if method == "GET" and rest == ["summary"]:
            return self._summary()
        if method == "GET" and rest == ["instruments"]:
            wanted = [n for n in query.get("instruments", "").split(",") if n]
            listed = [self.instruments[n] for n in wanted if n in self.instruments]
            return self._reply(200, {"instruments": listed if wanted else list(self.instruments.values())})
        if method == "POST" and rest == ["orders"]:
            return self._create_order(body)
        if method == "GET" and rest == ["pendingOrders"]:
            return self._reply(200, {"orders": [self._public(o) for o in self.pending()]})
        if method == "GET" and len(rest) == 2 and rest[0] == "orders":
            order = self._find(rest[1], pending_only=not self.lookup_finds_finished)
            if order is None:
                return self._error(404, "The Order specified does not exist", "ORDER_DOESNT_EXIST")
            return self._reply(200, {"order": self._public(order)})
        if method == "PUT" and len(rest) == 3 and rest[0] == "orders" and rest[2] == "cancel":
            return self._cancel_order(rest[1])
        if method == "GET" and rest == ["openPositions"]:
            return self._reply(200, {"positions": self._open_positions()})
        if method == "GET" and rest == ["transactions", "sinceid"]:
            return self._since(query.get("id", ""))
        if method == "GET" and len(rest) == 2 and rest[0] == "transactions":
            for txn in self.transactions:
                if txn["id"] == rest[1]:
                    return self._reply(200, {"transaction": txn})
            return self._error(404, "The Transaction specified does not exist")
        if method == "GET" and rest == ["pricing"]:
            return self._pricing(query.get("instruments", ""))
        if method == "GET" and len(rest) == 3 and rest[0] == "instruments" and rest[2] == "candles":
            return self._candles(rest[1], query)
        return self._error(404, f"unknown endpoint {method} {request.path}")

    @staticmethod
    def _public(order: dict[str, Any]) -> dict[str, Any]:
        return dict(order)

    def _summary(self) -> web.Response:
        unrealized = self._unrealized()
        account = {
            "id": self.account_id,
            "alias": "fake",
            "currency": self.currency,
            "balance": format(self.balance, ".4f"),
            "NAV": format(self.balance + unrealized, ".4f"),
            "unrealizedPL": format(unrealized, ".4f"),
            "pl": "0.0000",
            "marginUsed": "0.0000",
            "marginAvailable": format(self.balance + unrealized, ".4f"),
            "marginRate": "0.02",
            "hedgingEnabled": self.hedging,
            "openTradeCount": len(self.positions),
            "openPositionCount": len(self.positions),
            "pendingOrderCount": len(self.pending()),
            "lastTransactionID": self.last_id,
        }
        return self._reply(200, {"account": account})

    def _open_positions(self) -> list[dict[str, Any]]:
        out = []
        for symbol, (units, average) in sorted(self.positions.items()):
            if units == ZERO:
                continue
            side = {"units": format(units, "f"), "averagePrice": format(average, "f"), "tradeIDs": ["1"]}
            flat = {"units": "0", "pl": "0.0000"}
            out.append(
                {
                    "instrument": symbol,
                    "long": side if units > ZERO else flat,
                    "short": side if units < ZERO else flat,
                    "pl": "0.0000",
                }
            )
        return out

    def _reject(self, kind: str, order: dict[str, Any], reason: str, message: str) -> web.Response:
        fields = {k: v for k, v in order.items() if k != "type"}
        txn = self._txn(f"{CREATE_TYPE.get(kind, 'MARKET_ORDER')}_REJECT", {**fields, "rejectReason": reason})
        return self._reply(
            400,
            {
                "orderRejectTransaction": txn,
                "relatedTransactionIDs": [txn["id"]],
                "errorCode": reason,
                "errorMessage": message,
            },
        )

    def _create_order(self, body: Any) -> web.Response:
        if not isinstance(body, dict) or not isinstance(body.get("order"), dict):
            return self._error(400, "Invalid JSON: no order", "MISSING_ORDER")
        spec: dict[str, Any] = body["order"]
        kind = str(spec.get("type", "MARKET"))
        if kind not in CREATE_TYPE:
            return self._error(400, "Invalid value specified for 'order.type'")
        symbol = str(spec.get("instrument", ""))
        inst = self.instruments.get(symbol)
        if inst is None:
            return self._reject(kind, spec, "INSTRUMENT_UNKNOWN", "The instrument specified is unknown")
        try:
            units = Decimal(str(spec.get("units")))
        except ArithmeticError:
            return self._reject(kind, spec, "UNITS_INVALID", "The units specified are invalid")
        if units == ZERO:
            return self._reject(kind, spec, "UNITS_INVALID", "The units specified are invalid")
        if -units.as_tuple().exponent > inst["tradeUnitsPrecision"]:  # type: ignore[operator]
            return self._reject(kind, spec, "UNITS_PRECISION_EXCEEDED", "The units have too many decimals")
        if abs(units) < Decimal(inst["minimumTradeSize"]):
            return self._reject(kind, spec, "UNITS_MINIMUM_NOT_MET", "The units are below the minimum")
        tif = str(spec.get("timeInForce", "FOK" if kind == "MARKET" else "GTC"))
        if kind == "MARKET" and tif not in ("FOK", "IOC"):
            return self._reject(kind, spec, "TIME_IN_FORCE_INVALID", "Market orders must be FOK or IOC")
        if kind != "MARKET":
            if "price" not in spec:
                return self._reject(kind, spec, "PRICE_MISSING", "The price is missing")
            price = Decimal(str(spec["price"]))
            if -price.as_tuple().exponent > inst["displayPrecision"]:  # type: ignore[operator]
                return self._reject(kind, spec, "PRICE_PRECISION_EXCEEDED", "The price has too many decimals")
        extensions = spec.get("clientExtensions")
        client_id = str(extensions.get("id") or "") if isinstance(extensions, dict) else ""
        if client_id and self._pending_by_client_id(client_id) is not None:
            return self._reject(
                kind,
                spec,
                "CLIENT_ORDER_ID_ALREADY_EXISTS",
                "The client Order ID specified is already in use",
            )
        fields: dict[str, Any] = {
            "instrument": symbol,
            "units": format(units, "f"),
            "timeInForce": tif,
            "positionFill": str(spec.get("positionFill", "DEFAULT")),
            "reason": "CLIENT_ORDER",
        }
        if kind != "MARKET":
            fields["price"] = str(spec["price"])
            fields["triggerCondition"] = "DEFAULT"
        if isinstance(extensions, dict):
            fields["clientExtensions"] = dict(extensions)
        created = self._txn(CREATE_TYPE[kind], fields)
        order = {
            **{k: v for k, v in fields.items() if k != "reason"},
            "id": created["id"],
            "createTime": created["time"],
            "type": kind,
            "state": "PENDING",
        }
        self.orders[order["id"]] = order
        payload: dict[str, Any] = {"orderCreateTransaction": created}
        related = [created["id"]]
        for txn in self._try_fill(order):
            related.append(txn["id"])
            payload["orderFillTransaction" if txn["type"] == "ORDER_FILL" else "orderCancelTransaction"] = txn
        payload["relatedTransactionIDs"] = related
        return self._reply(201, payload)

    def _cancel_order(self, specifier: str) -> web.Response:
        order = self._find(specifier, pending_only=True)
        if order is None:
            txn = self._txn(
                "ORDER_CANCEL_REJECT", {"orderID": specifier, "rejectReason": "ORDER_DOESNT_EXIST"}
            )
            return self._reply(
                404,
                {
                    "orderCancelRejectTransaction": txn,
                    "relatedTransactionIDs": [txn["id"]],
                    "errorCode": "ORDER_DOESNT_EXIST",
                    "errorMessage": "The Order specified does not exist",
                },
            )
        txn = self._cancel(order, "CLIENT_REQUEST")
        return self._reply(200, {"orderCancelTransaction": txn, "relatedTransactionIDs": [txn["id"]]})

    def _since(self, raw: str) -> web.Response:
        try:
            since = int(raw)
        except ValueError:
            return self._error(400, "Invalid value specified for 'id'")
        page = [t for t in self.transactions if int(t["id"]) > since][: self.page_size]
        return self._reply(200, {"transactions": page})

    def _pricing(self, wanted: str) -> web.Response:
        names = [n for n in wanted.split(",") if n]
        if not names or any(n not in self.instruments for n in names):
            return self._error(400, "Invalid value specified for 'instruments'")
        prices = []
        for name in names:
            price = self.prices.get(name)
            if price is None:
                continue
            bid, ask, tradeable, ts = price
            prices.append(
                {
                    "type": "PRICE",
                    "time": stamp(ts),
                    "instrument": name,
                    "tradeable": tradeable,
                    "status": "tradeable" if tradeable else "non-tradeable",
                    "bids": [{"price": format(bid, "f"), "liquidity": 10_000_000}],
                    "asks": [{"price": format(ask, "f"), "liquidity": 10_000_000}],
                    "closeoutBid": format(bid, "f"),
                    "closeoutAsk": format(ask, "f"),
                }
            )
        return web.json_response({"time": stamp(self.clock.now()), "prices": prices})

    def _candles(self, symbol: str, query: Any) -> web.Response:
        if symbol not in self.instruments:
            return self._error(400, "Invalid value specified for 'instrument'")
        granularity = query.get("granularity", "S5")
        if granularity not in GRANULARITY_S:
            return self._error(400, "Invalid value specified for 'granularity'")
        series = self.candles.get((symbol, granularity), [])
        count = int(query["count"]) if "count" in query else None
        start = read_time(query["from"]) if "from" in query else None
        end = read_time(query["to"]) if "to" in query else None
        if count is not None and (count < 1 or count > 5000):
            return self._error(400, "Maximum value for 'count' exceeded")
        if count is not None and start is not None and end is not None:
            return self._error(400, "'count' cannot be specified with both 'from' and 'to'")
        if start is not None and end is not None:
            chosen = [c for c in series if start <= c.open_ts < end]
        elif start is not None:
            chosen = [c for c in series if c.open_ts >= start][: count or 500]
        elif end is not None:
            chosen = [c for c in series if c.open_ts < end][-(count or 500) :]
        else:
            chosen = series[-(count or 500) :]
        candles = [
            {
                "complete": c.complete,
                "volume": c.volume,
                "time": stamp(c.open_ts),
                "mid": {"o": f"{c.o:.5f}", "h": f"{c.h:.5f}", "l": f"{c.low:.5f}", "c": f"{c.c:.5f}"},
            }
            for c in chosen
        ]
        return web.json_response({"instrument": symbol, "granularity": granularity, "candles": candles})


def candle_series(
    start: datetime, count: int, *, step_s: int = 300, price: float = 1.1, drift: float = 0.0001
) -> list[Candle]:
    """``count`` consecutive complete candles from ``start`` with a gentle drift."""
    out = []
    for i in range(count):
        o = price + drift * i
        c = o + drift
        out.append(Candle(start + timedelta(seconds=step_s * i), o, c + drift / 2, o - drift / 2, c, 100 + i))
    return out
