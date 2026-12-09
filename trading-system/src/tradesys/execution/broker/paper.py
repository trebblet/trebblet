"""Simulated venue.

Used three ways with the *same* code: by backtests and replay, by the shadow and
paper books in live operation, and by the test-suite (with fault injection).

Matching rules - deliberately conservative, never optimistic:

* An order can only fill on a quote that arrives **after** it was accepted, so a
  decision taken on a bar close is never filled at that bar's prices.
* Market orders fill at the far touch plus adverse slippage.
* Limit orders fill at their limit price (no price improvement is assumed).
* Stop orders trigger on the far touch and fill at the worse of the stop price and
  the touch, plus slippage - a gap through the stop costs the full gap.
* Reduce-only orders can never open exposure: they are clipped to the net
  position at fill time and cancelled when there is nothing left to reduce.
* The account is netted per symbol, like a non-hedging FX account.

Costs: spread comes from the quotes it is fed, commission is charged per million
of notional, financing is booked at the daily rollover (three days on Wednesday).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from tradesys.config.schema import SimCosts
from tradesys.core.clock import Clock
from tradesys.core.decimal_util import ZERO, sign
from tradesys.core.errors import BrokerRejectError, ConversionUnavailable
from tradesys.core.instruments import FxRates, Instrument
from tradesys.core.timeutil import iso, parse_ts, to_ms
from tradesys.core.types import OrderType, Quote, Side, TimeInForce
from tradesys.data.sessions import TradingCalendar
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

_MILLION = Decimal(1_000_000)
#: Terminal orders remembered for lookups by client id.
_KEEP_CLOSED = 2_000


@dataclass(slots=True)
class _Rule:
    method: str
    error: Exception | Callable[[], Exception]
    times: int
    when: Callable[[Any], bool] | None
    after: bool


class FaultInjector:
    """Makes the simulated venue misbehave on purpose (tests and chaos drills)."""

    def __init__(self) -> None:
        self._rules: list[_Rule] = []
        self.triggered: list[str] = []

    def fail(
        self,
        method: str,
        error: Exception | Callable[[], Exception],
        *,
        times: int = 1,
        when: Callable[[Any], bool] | None = None,
        after: bool = False,
    ) -> None:
        """Raise ``error`` from ``method`` the next ``times`` matching calls.

        ``after=True`` raises once the call has taken effect, which is how a lost
        response (unknown outcome) looks from the client side.
        """
        self._rules.append(_Rule(method, error, times, when, after))

    def clear(self) -> None:
        self._rules.clear()

    def check(self, method: str, arg: Any = None, *, after: bool = False) -> None:
        for rule in self._rules:
            if rule.method != method or rule.after != after or rule.times <= 0:
                continue
            if rule.when is not None and not rule.when(arg):
                continue
            rule.times -= 1
            self.triggered.append(method)
            raise rule.error() if callable(rule.error) else rule.error


@dataclass(slots=True)
class _SimOrder:
    broker_order_id: str
    request: OrderRequest
    state: BrokerOrderState
    filled_qty: Decimal
    reason: str = ""

    def view(self) -> BrokerOrder:
        req = self.request
        return BrokerOrder(
            broker_order_id=self.broker_order_id,
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            qty=req.qty,
            filled_qty=self.filled_qty,
            state=self.state,
            order_type=req.order_type,
            limit_price=req.limit_price,
            stop_price=req.stop_price,
            reason=self.reason,
        )


@dataclass(slots=True)
class _SimPosition:
    qty: Decimal = ZERO
    avg_price: Decimal = ZERO


class PaperBroker:
    is_simulated = True

    def __init__(
        self,
        *,
        name: str,
        account_ccy: str,
        instruments: Mapping[str, Instrument],
        costs: Mapping[str, SimCosts],
        fx: FxRates,
        clock: Clock,
        calendar: TradingCalendar,
        starting_cash: Decimal,
        max_fill_qty_per_tick: Decimal | None = None,
    ) -> None:
        self.name = name
        self._ccy = account_ccy
        self._instruments = instruments
        self._costs = costs
        self._fx = fx
        self._clock = clock
        self._calendar = calendar
        self._max_fill = max_fill_qty_per_tick
        self._cash = starting_cash
        self._orders: dict[str, _SimOrder] = {}
        self._working: dict[str, list[str]] = {}
        self._closed: deque[str] = deque()
        self._positions: dict[str, _SimPosition] = {}
        self._quotes: dict[str, Quote] = {}
        self._activity: deque[tuple[int, BrokerFill | CashEvent | BrokerOrder]] = deque()
        self._seq = 0
        self._order_seq = 0
        self._last_rollover: datetime | None = None
        #: Financing is only looked at again once the clock passes this instant.
        self._next_rollover: datetime | None = None
        self.faults = FaultInjector()
        #: Set whenever state changed; the owner persists and clears it.
        self.dirty = False

    # -- lifecycle ----------------------------------------------------------

    async def connect(self) -> None:
        return None

    async def close(self) -> None:
        return None

    # -- helpers ------------------------------------------------------------

    def _emit(self, item: BrokerFill | CashEvent | BrokerOrder) -> None:
        self._seq += 1
        self._activity.append((self._seq, item))
        self.dirty = True

    def _retire(self, order: _SimOrder, state: BrokerOrderState, reason: str = "", *, announce: bool) -> None:
        order.state = state
        if reason:
            order.reason = reason
        symbol = order.request.symbol
        cid = order.request.client_order_id
        if cid in self._working.get(symbol, []):
            self._working[symbol].remove(cid)
        self._closed.append(cid)
        while len(self._closed) > _KEEP_CLOSED:
            self._orders.pop(self._closed.popleft(), None)
        if announce:
            self._emit(order.view())
        self.dirty = True

    def _to_account(self, amount: Decimal, ccy: str) -> Decimal:
        return self._fx.to_account_decimal(amount, ccy)

    # -- order entry --------------------------------------------------------

    async def submit_order(self, request: OrderRequest) -> SubmitResult:
        self.faults.check("submit_order", request)
        inst = self._instruments.get(request.symbol)
        if inst is None:
            raise BrokerRejectError(f"unknown instrument {request.symbol}", code="UNKNOWN_INSTRUMENT")
        if request.client_order_id in self._orders:
            raise BrokerRejectError(
                f"client order id {request.client_order_id} already used", code="DUPLICATE_CLIENT_ORDER_ID"
            )
        if not inst.is_valid_qty(request.qty):
            raise BrokerRejectError(f"invalid quantity {request.qty}", code="INVALID_UNITS")
        if request.order_type is OrderType.LIMIT and request.limit_price is None:
            raise BrokerRejectError("limit order without a price", code="PRICE_MISSING")
        if request.order_type is OrderType.STOP and request.stop_price is None:
            raise BrokerRejectError("stop order without a trigger price", code="PRICE_MISSING")
        if not self._calendar.is_market_open(self._clock.now()):
            raise BrokerRejectError("market is closed", code="MARKET_HALTED")
        if request.reduce_only:
            pos = self._positions.get(request.symbol)
            if pos is None or pos.qty == ZERO or sign(pos.qty) == request.side.sign:
                raise BrokerRejectError("nothing to reduce", code="REDUCE_ONLY_NO_POSITION")
        self._order_seq += 1
        order = _SimOrder(f"{self.name}-{self._order_seq}", request, BrokerOrderState.WORKING, ZERO)
        self._orders[request.client_order_id] = order
        self._working.setdefault(request.symbol, []).append(request.client_order_id)
        self.dirty = True
        self.faults.check("submit_order", request, after=True)
        return SubmitResult(order.broker_order_id, BrokerOrderState.WORKING)

    async def cancel_order(self, client_order_id: str, broker_order_id: str | None) -> bool:
        self.faults.check("cancel_order", client_order_id)
        order = self._orders.get(client_order_id)
        if order is None or order.state is not BrokerOrderState.WORKING:
            return False
        self._retire(order, BrokerOrderState.CANCELED, "CLIENT_REQUEST", announce=False)
        self.faults.check("cancel_order", client_order_id, after=True)
        return True

    async def get_order(self, client_order_id: str) -> BrokerOrder | None:
        self.faults.check("get_order", client_order_id)
        order = self._orders.get(client_order_id)
        return None if order is None else order.view()

    async def open_orders(self) -> list[BrokerOrder]:
        self.faults.check("open_orders")
        return [self._orders[cid].view() for symbol in sorted(self._working) for cid in self._working[symbol]]

    # -- account ------------------------------------------------------------

    async def positions(self) -> list[BrokerPosition]:
        self.faults.check("positions")
        return [
            BrokerPosition(symbol, pos.qty, pos.avg_price)
            for symbol, pos in sorted(self._positions.items())
            if pos.qty != ZERO
        ]

    def _unrealized(self) -> Decimal:
        total = ZERO
        for symbol, pos in self._positions.items():
            quote = self._quotes.get(symbol)
            if pos.qty == ZERO or quote is None:
                continue
            inst = self._instruments[symbol]
            mark = inst.price(quote.bid if pos.qty > ZERO else quote.ask)
            pnl_quote = pos.qty * (mark - pos.avg_price) * inst.contract_size
            try:
                total += self._to_account(pnl_quote, inst.quote_ccy)
            except ConversionUnavailable:
                continue
        return total

    def _margin_used(self) -> Decimal:
        total = ZERO
        for symbol, pos in self._positions.items():
            if pos.qty == ZERO:
                continue
            inst = self._instruments[symbol]
            try:
                notional = self._to_account(inst.notional_quote(abs(pos.qty), pos.avg_price), inst.quote_ccy)
            except ConversionUnavailable:
                continue
            total += notional * inst.margin_rate
        return total

    async def account(self) -> AccountSnapshot:
        self.faults.check("account")
        unrealized = self._unrealized()
        equity = self._cash + unrealized
        margin = self._margin_used()
        return AccountSnapshot(
            balance=self._cash,
            equity=equity,
            unrealized=unrealized,
            margin_used=margin,
            margin_available=equity - margin,
            currency=self._ccy,
            ts=self._clock.now(),
        )

    async def activity_since(self, cursor: str) -> ActivityBatch:
        self.faults.check("activity_since", cursor)
        after = int(cursor) if cursor else 0
        # Everything at or below the caller's cursor has been durably consumed.
        while self._activity and self._activity[0][0] <= after:
            self._activity.popleft()
        fills: list[BrokerFill] = []
        cash: list[CashEvent] = []
        updates: list[BrokerOrder] = []
        last = after
        for seq, item in self._activity:
            last = seq
            if isinstance(item, BrokerFill):
                fills.append(item)
            elif isinstance(item, CashEvent):
                cash.append(item)
            else:
                updates.append(item)
        self.faults.check("activity_since", cursor, after=True)
        return ActivityBatch(str(last), tuple(fills), tuple(cash), tuple(updates))

    async def initial_cursor(self) -> str:
        return str(self._seq)

    # -- matching -----------------------------------------------------------

    def on_quote(self, quote: Quote) -> bool:
        """Match working orders in ``quote.symbol``.  True when anything happened."""
        before = self._seq
        self._quotes[quote.symbol] = quote
        self._accrue_financing(quote.ts)
        working = self._working.get(quote.symbol)
        if working:
            inst = self._instruments[quote.symbol]
            costs = self._costs.get(quote.symbol) or SimCosts()
            slip = inst.from_pips(costs.slippage_pips)
            for cid in list(working):
                order = self._orders.get(cid)
                if order is not None and order.state is BrokerOrderState.WORKING:
                    self._match(order, quote, inst, costs, slip)
        return self._seq != before

    def _trigger_price(self, req: OrderRequest, quote: Quote, slip: float) -> float | None:
        """Raw fill price if the order is executable on this quote, else None."""
        buy = req.side is Side.BUY
        if req.order_type is OrderType.MARKET:
            return quote.ask + slip if buy else quote.bid - slip
        if req.order_type is OrderType.LIMIT:
            assert req.limit_price is not None
            limit = float(req.limit_price)
            if buy:
                return limit if quote.ask <= limit else None
            return limit if quote.bid >= limit else None
        assert req.stop_price is not None
        stop = float(req.stop_price)
        if buy:
            return max(stop, quote.ask) + slip if quote.ask >= stop else None
        return min(stop, quote.bid) - slip if quote.bid <= stop else None

    def _match(self, order: _SimOrder, quote: Quote, inst: Instrument, costs: SimCosts, slip: float) -> None:
        req = order.request
        raw = self._trigger_price(req, quote, slip)
        if raw is None:
            return
        qty = req.qty - order.filled_qty
        clipped = False
        if req.reduce_only:
            pos = self._positions.get(req.symbol)
            reducible = abs(pos.qty) if pos is not None and sign(pos.qty) == -req.side.sign else ZERO
            if reducible == ZERO:
                self._retire(order, BrokerOrderState.CANCELED, "REDUCE_ONLY_NO_POSITION", announce=True)
                return
            if qty > reducible:
                qty = reducible
                clipped = True
        if self._max_fill is not None and qty > self._max_fill:
            if req.tif is TimeInForce.FOK:
                self._retire(order, BrokerOrderState.CANCELED, "FOK_INSUFFICIENT_LIQUIDITY", announce=True)
                return
            qty = self._max_fill
        price = inst.price(raw)
        self._execute(order, qty, price, quote.ts, inst, costs)
        if order.filled_qty >= req.qty:
            self._retire(order, BrokerOrderState.FILLED, announce=False)
        elif clipped:
            self._retire(order, BrokerOrderState.CANCELED, "REDUCE_ONLY_REMAINDER", announce=True)
        elif req.tif is not TimeInForce.GTC:
            self._retire(order, BrokerOrderState.CANCELED, "IOC_REMAINDER", announce=True)

    def _execute(
        self, order: _SimOrder, qty: Decimal, price: Decimal, ts: datetime, inst: Instrument, costs: SimCosts
    ) -> None:
        req = order.request
        signed = qty * req.side.sign
        pos = self._positions.setdefault(req.symbol, _SimPosition())
        if pos.qty == ZERO or sign(pos.qty) == sign(signed):
            total = abs(pos.qty) + qty
            pos.avg_price = (abs(pos.qty) * pos.avg_price + qty * price) / total
            pos.qty += signed
        else:
            closed = min(qty, abs(pos.qty))
            pnl_quote = closed * (price - pos.avg_price) * sign(pos.qty) * inst.contract_size
            self._cash += self._to_account(pnl_quote, inst.quote_ccy)
            remainder = qty - closed
            pos.qty += signed
            if pos.qty == ZERO:
                pos.avg_price = ZERO
            elif remainder > ZERO:
                pos.avg_price = price  # crossed through flat
        notional = self._to_account(inst.notional_quote(qty, price), inst.quote_ccy)
        commission = (notional * Decimal(str(costs.commission_per_million)) / _MILLION).quantize(
            Decimal("0.0001")
        )
        self._cash -= commission
        order.filled_qty += qty
        self._emit(
            BrokerFill(
                fill_id=f"{self.name}-f{self._seq + 1}",
                client_order_id=req.client_order_id,
                broker_order_id=order.broker_order_id,
                symbol=req.symbol,
                side=req.side,
                qty=qty,
                price=price,
                commission=commission,
                ts=ts,
            )
        )

    # -- financing ----------------------------------------------------------

    def _accrue_financing(self, now: datetime) -> None:
        if self._next_rollover is not None and now < self._next_rollover:
            return
        current = self._calendar.prev_rollover(now)
        self._next_rollover = self._calendar.next_rollover(now)
        if self._last_rollover is None:
            self._last_rollover = current
            return
        while self._last_rollover < current:
            boundary = self._calendar.next_rollover(self._last_rollover)
            self._last_rollover = boundary
            days = self._calendar.financing_days(boundary)
            if days == 0:
                continue
            for symbol, pos in sorted(self._positions.items()):
                if pos.qty == ZERO:
                    continue
                inst = self._instruments[symbol]
                costs = self._costs.get(symbol) or SimCosts()
                pips = costs.swap_long_pips if pos.qty > ZERO else costs.swap_short_pips
                if pips == 0.0:
                    continue
                amount_quote = Decimal(str(pips)) * inst.pip_size * abs(pos.qty) * inst.contract_size * days
                try:
                    amount = self._to_account(amount_quote, inst.quote_ccy).quantize(Decimal("0.0001"))
                except ConversionUnavailable:
                    continue
                self._cash += amount
                self._emit(
                    CashEvent(
                        event_id=f"{self.name}-fin-{symbol}-{to_ms(boundary)}",
                        kind="FINANCING",
                        amount=amount,
                        ts=boundary,
                        symbol=symbol,
                    )
                )

    # -- test and drill hooks -------------------------------------------------

    def venue_cancel(self, client_order_id: str, reason: str = "VENUE_CANCEL") -> bool:
        """Cancel an order the way a venue does on its own (margin call, session end)."""
        order = self._orders.get(client_order_id)
        if order is None or order.state is not BrokerOrderState.WORKING:
            return False
        self._retire(order, BrokerOrderState.CANCELED, reason, announce=True)
        return True

    def force_position(self, symbol: str, qty: Decimal, avg_price: Decimal) -> None:
        """Create a position behind the system's back (reconciliation drills)."""
        self._positions[symbol] = _SimPosition(qty, avg_price)
        self.dirty = True

    def adjust_cash(self, amount: Decimal) -> None:
        self._cash += amount
        self.dirty = True

    def net_qty(self, symbol: str) -> Decimal:
        pos = self._positions.get(symbol)
        return ZERO if pos is None else pos.qty

    @property
    def cash(self) -> Decimal:
        return self._cash

    # -- persistence (live paper / shadow books survive restarts) -----------

    def to_state(self) -> dict[str, Any]:
        def order_state(o: _SimOrder) -> dict[str, Any]:
            r = o.request
            return {
                "bid": o.broker_order_id,
                "cid": r.client_order_id,
                "symbol": r.symbol,
                "side": r.side.value,
                "qty": format(r.qty, "f"),
                "type": r.order_type.value,
                "tif": r.tif.value,
                "limit": None if r.limit_price is None else format(r.limit_price, "f"),
                "stop": None if r.stop_price is None else format(r.stop_price, "f"),
                "reduce_only": r.reduce_only,
                "tag": r.tag,
                "state": o.state.value,
                "filled": format(o.filled_qty, "f"),
                "reason": o.reason,
            }

        def activity(item: BrokerFill | CashEvent | BrokerOrder) -> dict[str, Any]:
            if isinstance(item, BrokerFill):
                return {
                    "k": "fill",
                    "id": item.fill_id,
                    "cid": item.client_order_id,
                    "bid": item.broker_order_id,
                    "symbol": item.symbol,
                    "side": item.side.value,
                    "qty": format(item.qty, "f"),
                    "price": format(item.price, "f"),
                    "commission": format(item.commission, "f"),
                    "ts": iso(item.ts),
                }
            if isinstance(item, CashEvent):
                return {
                    "k": "cash",
                    "id": item.event_id,
                    "kind": item.kind,
                    "amount": format(item.amount, "f"),
                    "ts": iso(item.ts),
                    "symbol": item.symbol,
                }
            return {"k": "order", "cid": item.client_order_id}

        return {
            "cash": format(self._cash, "f"),
            "seq": self._seq,
            "order_seq": self._order_seq,
            "last_rollover": None if self._last_rollover is None else iso(self._last_rollover),
            "positions": {
                s: [format(p.qty, "f"), format(p.avg_price, "f")]
                for s, p in sorted(self._positions.items())
                if p.qty != ZERO
            },
            "orders": [order_state(o) for o in self._orders.values()],
            "closed": list(self._closed),
            "activity": [[seq, activity(item)] for seq, item in self._activity],
        }

    def load_state(self, state: Mapping[str, Any]) -> None:
        self._cash = Decimal(state["cash"])
        self._seq = int(state["seq"])
        self._order_seq = int(state["order_seq"])
        self._last_rollover = parse_ts(state["last_rollover"]) if state.get("last_rollover") else None
        self._next_rollover = None
        self._positions = {
            s: _SimPosition(Decimal(q), Decimal(a))
            for s, (q, a) in dict(state.get("positions") or {}).items()
        }
        self._orders = {}
        self._working = {}
        for raw in state.get("orders") or []:
            request = OrderRequest(
                client_order_id=raw["cid"],
                symbol=raw["symbol"],
                side=Side(raw["side"]),
                qty=Decimal(raw["qty"]),
                order_type=OrderType(raw["type"]),
                tif=TimeInForce(raw["tif"]),
                limit_price=None if raw["limit"] is None else Decimal(raw["limit"]),
                stop_price=None if raw["stop"] is None else Decimal(raw["stop"]),
                reduce_only=bool(raw["reduce_only"]),
                tag=raw.get("tag", ""),
            )
            order = _SimOrder(
                raw["bid"],
                request,
                BrokerOrderState(raw["state"]),
                Decimal(raw["filled"]),
                raw.get("reason", ""),
            )
            self._orders[request.client_order_id] = order
            if order.state is BrokerOrderState.WORKING:
                self._working.setdefault(request.symbol, []).append(request.client_order_id)
        self._closed = deque(cid for cid in state.get("closed") or [] if cid in self._orders)
        self._activity = deque()
        for seq, raw in state.get("activity") or []:
            if raw["k"] == "fill":
                self._activity.append(
                    (
                        int(seq),
                        BrokerFill(
                            fill_id=raw["id"],
                            client_order_id=raw["cid"],
                            broker_order_id=raw["bid"],
                            symbol=raw["symbol"],
                            side=Side(raw["side"]),
                            qty=Decimal(raw["qty"]),
                            price=Decimal(raw["price"]),
                            commission=Decimal(raw["commission"]),
                            ts=parse_ts(raw["ts"]),
                        ),
                    )
                )
            elif raw["k"] == "cash":
                self._activity.append(
                    (
                        int(seq),
                        CashEvent(
                            raw["id"], raw["kind"], Decimal(raw["amount"]), parse_ts(raw["ts"]), raw["symbol"]
                        ),
                    )
                )
            else:
                known = self._orders.get(raw["cid"])
                if known is not None:
                    self._activity.append((int(seq), known.view()))
        self.dirty = False
