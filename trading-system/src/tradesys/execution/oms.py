"""Order manager: the only component that talks to a venue about orders.

Guarantees it is built to keep
------------------------------
1. **One order per decision.**  Order ids are derived from the intent's
   idempotency key (or from the position id and a persisted generation counter
   for protective orders).  The id is the venue's client order id, so a replayed
   event, a retry or a restart can never produce a second order.
2. **Write-ahead.**  An order is journalled and stored *before* the network call
   that could create it, so a crash at any instant leaves a record to resolve.
3. **No blind retries.**  A submission whose outcome is unknown is resolved by
   looking the order up at the venue, never by sending it again.
4. **Fills are facts.**  Every execution the venue reports is applied exactly
   once (primary key on the fill id) - even on an order we had written off.
5. **No naked positions.**  After every change, each open position must have a
   confirmed working stop for exactly its quantity.  If that cannot be
   established the position is closed at market; if it cannot be closed either,
   the book goes into EMERGENCY_HALT and a critical incident is raised.
6. **No orphaned exits.**  When a position is flat, every protective or exit
   order belonging to it is cancelled.

The manager assumes a single caller at a time (the engine's event pipeline); it
takes no locks.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any, Protocol

from tradesys.config.schema import ExecutionConfig
from tradesys.core import ids
from tradesys.core.clock import Clock
from tradesys.core.decimal_util import ZERO
from tradesys.core.errors import BrokerAuthError, BrokerError, BrokerRejectError, UnknownOrderOutcome
from tradesys.core.instruments import Instrument
from tradesys.core.types import (
    ClosedTrade,
    Fill,
    HaltClear,
    HaltLevel,
    HaltScope,
    IntentType,
    Order,
    OrderRole,
    OrderStatus,
    OrderType,
    Position,
    RiskDecision,
    Severity,
    Side,
    TimeInForce,
    TradeIntent,
)
from tradesys.execution import state_machine as sm
from tradesys.execution.broker.base import BrokerFill, BrokerOrder, BrokerOrderState, CashEvent, OrderRequest
from tradesys.execution.gateway import BrokerGateway
from tradesys.execution.rate_limit import Sleep
from tradesys.persistence.journal import JournalRecord
from tradesys.persistence.store import Store
from tradesys.portfolio.ledger import FillEffect, Ledger, PositionKey
from tradesys.risk.exposure import PendingEntry
from tradesys.risk.halts import HaltRegistry

#: Strategy id under which reconciliation adopts exposure nobody owns.
ORPHAN_STRATEGY = "_orphan"

_CONFIRMED = (OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED, OrderStatus.FILLED)
_MAX_SYNC_PASSES = 6


class JournalLike(Protocol):
    def append(self, type_: str, payload: Any) -> JournalRecord: ...


class OmsListener(Protocol):
    def on_order_update(self, order: Order, previous: OrderStatus | None, reason: str) -> None: ...

    def on_fill(self, fill: Fill, order: Order, effect: FillEffect, slippage_pips: float | None) -> None: ...

    def on_trade_closed(self, trade: ClosedTrade) -> None: ...

    def on_cash_event(self, event: CashEvent) -> None: ...

    def on_incident(
        self, severity: Severity, code: str, message: str, context: Mapping[str, Any]
    ) -> None: ...


#: A failed market close is retried after this long, doubling up to the maximum.
_FLATTEN_RETRY_S = 5.0
_FLATTEN_RETRY_MAX_S = 300.0
#: Same for a stop amendment that was refused while the previous stop still covers the position.
_STOP_RETRY_S = 5.0
_STOP_RETRY_MAX_S = 300.0
#: Venue refusals that mean "not now" rather than "not like this": the market is closed.
_MARKET_CLOSED_CODES = frozenset({"MARKET_HALTED"})


@dataclass(frozen=True, slots=True)
class _StopRetry:
    #: (stop price, quantity) that could not be placed.
    target: tuple[Decimal, Decimal]
    not_before: datetime
    delay: float


def unprotected_key(book: str) -> str:
    return f"unprotected:{book}"


class OrderManager:
    def __init__(
        self,
        *,
        book: str,
        prefix: str,
        cfg: ExecutionConfig,
        gateway: BrokerGateway,
        ledger: Ledger,
        instruments: Mapping[str, Instrument],
        store: Store,
        journal: JournalLike,
        clock: Clock,
        halts: HaltRegistry,
        listener: OmsListener,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self.book = book
        self._prefix = prefix
        self._cfg = cfg
        self._gateway = gateway
        self._ledger = ledger
        self._instruments = instruments
        self._store = store
        self._journal = journal
        self._clock = clock
        self._halts = halts
        self._listener = listener
        self._sleep = sleep
        self._market_tif = TimeInForce(cfg.market_tif)
        #: Non-terminal orders only; history lives in the store.
        self._orders: dict[str, Order] = {}
        self._dirty: set[PositionKey] = set()
        self._syncing: set[PositionKey] = set()
        #: Positions whose market close failed -> time of the last attempt.
        self._unprotected: dict[PositionKey, datetime] = {}
        self._flatten_backoff: dict[PositionKey, float] = {}
        self._stop_retry: dict[PositionKey, _StopRetry] = {}
        #: Why the venue refused the last protective order of a position, if it did.
        self._protective_refusal: dict[PositionKey, str] = {}
        self._tp_failed: dict[PositionKey, Decimal] = {}
        self._cancel_reason: dict[str, str] = {}
        self._cursor: str | None = None
        #: Creation time of each strategy's latest entry order per symbol (loaded lazily).
        self._last_entry: dict[PositionKey, datetime] | None = None

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------

    def open_orders(self) -> list[Order]:
        return sorted(self._orders.values(), key=lambda o: (o.created_ts, o.order_id))

    def get_order(self, order_id: str) -> Order | None:
        return self._orders.get(order_id) or self._store.get_order(order_id)

    def orders_for(self, strategy_id: str, symbol: str) -> list[Order]:
        return [o for o in self._orders.values() if o.strategy_id == strategy_id and o.symbol == symbol]

    def pending_entries(self) -> list[PendingEntry]:
        """Entry orders that still reserve exposure (input to the risk engine)."""
        return [
            PendingEntry(
                strategy_id=o.strategy_id,
                symbol=o.symbol,
                side=o.side,
                qty=o.remaining_qty,
                price=o.limit_price or o.stop_price or o.reference_price,
                stop=o.protect_stop,
            )
            for o in self._orders.values()
            if o.role is OrderRole.ENTRY and o.remaining_qty > ZERO
        ]

    def has_working_entry(self, strategy_id: str, symbol: str) -> bool:
        return any(o.role is OrderRole.ENTRY for o in self.orders_for(strategy_id, symbol))

    def last_entry_ts(self, strategy_id: str, symbol: str) -> datetime | None:
        """When the strategy last had an entry order created in ``symbol``, restarts included."""
        if self._last_entry is None:
            self._last_entry = self._store.last_entry_orders(self.book)
        return self._last_entry.get((strategy_id, symbol))

    def exit_working(self, strategy_id: str, symbol: str) -> bool:
        return any(
            o.role in (OrderRole.EXIT, OrderRole.FLATTEN) for o in self.orders_for(strategy_id, symbol)
        )

    @property
    def unprotected(self) -> list[PositionKey]:
        return sorted(self._unprotected)

    def _clear_unprotected(self, key: PositionKey) -> None:
        self._unprotected.pop(key, None)
        self._flatten_backoff.pop(key, None)

    # ------------------------------------------------------------------
    # persistence helpers
    # ------------------------------------------------------------------

    def _now(self) -> datetime:
        return self._clock.now()

    def _ledger_state(self) -> dict[str, str]:
        led = self._ledger
        return {
            "cash": format(led.cash, "f"),
            "realized_total": format(led.realized_total, "f"),
            "fees_total": format(led.fees_total, "f"),
            "adjustments_total": format(led.adjustments_total, "f"),
        }

    def persist_ledger(self, ts: datetime | None = None) -> None:
        self._store.set_state(f"ledger:{self.book}", self._ledger_state(), ts or self._now())

    def _persist(self, order: Order, previous: OrderStatus | None, reason: str = "") -> None:
        self._journal.append("ORDER", {"from": previous, "reason": reason, "order": order})
        self._store.save_order(order, previous, reason)
        if order.is_terminal:
            self._orders.pop(order.order_id, None)
            self._cancel_reason.pop(order.order_id, None)
        self._listener.on_order_update(order, previous, reason)

    def _finish(self, order: Order, status: OrderStatus, reason: str) -> None:
        if order.is_terminal:
            return
        previous = sm.transition(order, status, self._now(), reason)
        self._persist(order, previous, reason)
        self._dirty.add((order.strategy_id, order.symbol))

    def _incident(self, severity: Severity, code: str, message: str, **context: Any) -> None:
        context.setdefault("book", self.book)
        self._journal.append(
            "INCIDENT", {"severity": severity.name, "code": code, "message": message, "context": context}
        )
        self._listener.on_incident(severity, code, message, context)

    # ------------------------------------------------------------------
    # order creation
    # ------------------------------------------------------------------

    async def submit_entry(self, intent: TradeIntent, decision: RiskDecision) -> Order | None:
        """Create and route the entry order authorised by ``decision``."""
        if (
            not decision.approved
            or decision.approved_qty <= ZERO
            or intent.intent_type is not IntentType.ENTRY
        ):
            raise ValueError("submit_entry needs an approved entry decision")
        inst = self._instruments[intent.symbol]
        now = self._now()
        resting = intent.order_type is not OrderType.MARKET
        price = inst.price(intent.entry_price) if resting and intent.entry_price is not None else None
        if resting and price is None:
            raise ValueError("a resting entry needs a price")
        ttl = (intent.ttl_s or self._cfg.entry_ttl_s) if resting else self._cfg.market_order_timeout_s
        order = Order(
            order_id=ids.order_id(self._prefix, OrderRole.ENTRY, intent.idempotency_key),
            idempotency_key=intent.idempotency_key,
            book=self.book,
            strategy_id=intent.strategy_id,
            symbol=intent.symbol,
            side=intent.side,
            order_type=intent.order_type,
            role=OrderRole.ENTRY,
            qty=decision.approved_qty,
            created_ts=now,
            updated_ts=now,
            tif=TimeInForce.GTC if resting else self._market_tif,
            limit_price=price if intent.order_type is OrderType.LIMIT else None,
            stop_price=price if intent.order_type is OrderType.STOP else None,
            intent_id=intent.intent_id,
            correlation_id=intent.correlation_id,
            position_id=ids.position_id(self.book, intent.strategy_id, intent.symbol, intent.idempotency_key),
            protect_stop=decision.stop_loss,
            protect_take_profit=decision.take_profit,
            reference_price=price if resting else decision.reference_price,
            signal_ts=intent.bar_close_ts,
            expire_ts=now + timedelta(seconds=ttl),
            reason=intent.reason,
        )
        created = await self._create_and_submit(order)
        # A market entry can fill in the submit response: protect it before returning.
        await self._sync_dirty()
        return created

    async def submit_exit(self, intent: TradeIntent, decision: RiskDecision) -> Order | None:
        """Close (or reduce) a position at market on a strategy's request."""
        pos = self._ledger.position(intent.strategy_id, intent.symbol)
        if pos is None or not decision.approved or decision.approved_qty <= ZERO:
            return None
        now = self._now()
        order = Order(
            order_id=ids.order_id(self._prefix, OrderRole.EXIT, intent.idempotency_key),
            idempotency_key=intent.idempotency_key,
            book=self.book,
            strategy_id=intent.strategy_id,
            symbol=intent.symbol,
            side=intent.side,
            order_type=OrderType.MARKET,
            role=OrderRole.EXIT,
            qty=min(decision.approved_qty, abs(pos.qty)),
            created_ts=now,
            updated_ts=now,
            tif=self._market_tif,
            reduce_only=True,
            intent_id=intent.intent_id,
            correlation_id=intent.correlation_id,
            position_id=pos.position_id,
            reference_price=decision.reference_price,
            signal_ts=intent.bar_close_ts,
            expire_ts=now + timedelta(seconds=self._cfg.market_order_timeout_s),
            reason=intent.reason or "strategy_exit",
        )
        created = await self._create_and_submit(order)
        await self._sync_dirty()
        return created

    async def modify_protection(self, intent: TradeIntent, decision: RiskDecision) -> bool:
        """Adopt the stop / target approved by ``decision`` and bring the venue in line."""
        pos = self._ledger.set_protection(
            intent.strategy_id, intent.symbol, stop_loss=decision.stop_loss, take_profit=decision.take_profit
        )
        if pos is None:
            return False
        self._journal.append(
            "PROTECTION",
            {
                "book": self.book,
                "position_id": pos.position_id,
                "strategy_id": pos.strategy_id,
                "symbol": pos.symbol,
                "stop_loss": pos.stop_loss,
                "take_profit": pos.take_profit,
                "intent_id": intent.intent_id,
            },
        )
        self._store.save_position(pos)
        self._tp_failed.pop((pos.strategy_id, pos.symbol), None)
        await self.sync_protection(pos.strategy_id, pos.symbol)
        return True

    async def _ensure_cursor(self) -> str:
        """Fix the activity cursor.  It must predate every order this book ever sends,
        otherwise an execution could fall into the gap before the first poll."""
        if self._cursor is None:
            stored = self._store.get_state(f"cursor:{self.book}")
            if stored is None:
                stored = await self._gateway.initial_cursor()
                self._store.set_state(f"cursor:{self.book}", stored, self._now())
            self._cursor = str(stored)
        return self._cursor

    async def _create_and_submit(self, order: Order) -> Order | None:
        try:
            await self._ensure_cursor()
        except BrokerError as exc:
            self._incident(
                Severity.WARNING,
                "ORDER_NOT_CREATED",
                f"venue unreachable before {order.role.value} order for {order.strategy_id} {order.symbol}: {exc}",
                strategy_id=order.strategy_id,
                symbol=order.symbol,
            )
            return None
        # Deterministic id + primary key: a second attempt to create this order is a no-op.
        with self._store.transaction():
            created = self._store.insert_order(order)
        if not created:
            self._incident(
                Severity.INFO,
                "DUPLICATE_ORDER_SUPPRESSED",
                f"order {order.order_id} already exists; not creating it again",
                order_id=order.order_id,
                strategy_id=order.strategy_id,
                symbol=order.symbol,
            )
            return self.get_order(order.order_id)
        self._journal.append("ORDER", {"from": None, "reason": "created", "order": order})
        self._orders[order.order_id] = order
        if order.role is OrderRole.ENTRY and self._last_entry is not None:
            self._last_entry[(order.strategy_id, order.symbol)] = order.created_ts
        self._listener.on_order_update(order, None, "created")
        await self._submit(order)
        return order

    # ------------------------------------------------------------------
    # submission
    # ------------------------------------------------------------------

    def _request(self, order: Order) -> OrderRequest:
        return OrderRequest(
            client_order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            qty=order.qty,
            order_type=order.order_type,
            tif=order.tif,
            limit_price=order.limit_price,
            stop_price=order.stop_price,
            reduce_only=order.reduce_only,
            tag=order.strategy_id,
        )

    async def _submit(self, order: Order) -> None:
        now = self._now()
        previous = sm.transition(order, OrderStatus.PENDING_SUBMIT, now)
        order.submit_attempts += 1
        order.submitted_ts = now
        self._persist(order, previous, "submitting")  # write-ahead: recorded before the wire
        try:
            result = await self._gateway.submit_order(self._request(order))
        except BrokerRejectError as exc:
            if exc.code == "DUPLICATE_CLIENT_ORDER_ID":
                # The venue already holds this id: an earlier attempt got through.  Adopt it.
                await self._resolve_unknown(order)
                return
            self._finish(order, OrderStatus.REJECTED, f"{exc.code}: {exc}")
        except UnknownOrderOutcome as exc:
            self._incident(
                Severity.WARNING,
                "ORDER_OUTCOME_UNKNOWN",
                f"no confirmation for {order.order_id}: {exc}; resolving by lookup",
                order_id=order.order_id,
                strategy_id=order.strategy_id,
                symbol=order.symbol,
            )
            await self._resolve_unknown(order)
        except BrokerAuthError as exc:
            self._finish(order, OrderStatus.FAILED, f"authentication refused: {exc}")
        except BrokerError as exc:
            # Transient failures that exhausted their retries never reached the venue.
            self._finish(order, OrderStatus.FAILED, f"not sent: {exc}")
        else:
            order.broker_order_id = result.broker_order_id
            if result.state is BrokerOrderState.REJECTED:
                self._finish(order, OrderStatus.REJECTED, result.reason or "rejected by venue")
                return
            previous = sm.transition(order, OrderStatus.SUBMITTED, self._now())
            self._persist(order, previous, "acknowledged")
            for fill in result.fills:
                self._apply_fill(fill)
            if not order.is_terminal:
                if result.state is BrokerOrderState.CANCELED:
                    self._finish(order, OrderStatus.CANCELED, result.reason or "cancelled by venue")
                elif result.state is BrokerOrderState.EXPIRED:
                    self._finish(order, OrderStatus.EXPIRED, result.reason or "expired at venue")

    def _adopt(self, order: Order, seen: BrokerOrder) -> None:
        """Bring a local order in line with what the venue reports for it."""
        if order.broker_order_id and seen.broker_order_id and seen.broker_order_id != order.broker_order_id:
            # Another venue order under our id (a refused repeat, say) is not this order's fate.
            return
        if order.broker_order_id is None:
            order.broker_order_id = seen.broker_order_id
        if order.is_terminal:
            return
        if seen.state is BrokerOrderState.REJECTED:
            self._finish(order, OrderStatus.REJECTED, seen.reason or "rejected by venue")
        elif seen.state is BrokerOrderState.CANCELED:
            self._finish(order, OrderStatus.CANCELED, f"venue: {seen.reason or 'cancelled'}")
        elif seen.state is BrokerOrderState.EXPIRED:
            self._finish(order, OrderStatus.EXPIRED, f"venue: {seen.reason or 'expired'}")
        elif order.status in (OrderStatus.CREATED, OrderStatus.PENDING_SUBMIT):
            # WORKING, or FILLED with the executions still to arrive through the activity feed.
            if order.status is OrderStatus.CREATED:
                sm.transition(order, OrderStatus.PENDING_SUBMIT, self._now())
            previous = sm.transition(order, OrderStatus.SUBMITTED, self._now())
            self._persist(order, previous, "confirmed by lookup")

    async def _resolve_unknown(self, order: Order) -> None:
        """Settle an order whose submission outcome we do not know.  Never resubmits."""
        seen_nothing = 0
        for attempt in range(self._cfg.unknown_lookup_attempts):
            if attempt:
                await self._sleep(self._cfg.unknown_lookup_delay_ms / 1000.0)
            # The venue's own event log is the authority.  An order that was created, filled
            # or cancelled appears there under our id even on venues whose lookup by client
            # id only finds orders that are still working.
            try:
                await self._drain_activity()
            except BrokerError:
                continue
            if order.status is not OrderStatus.PENDING_SUBMIT:
                return
            try:
                seen = await self._gateway.get_order(order.order_id)
            except BrokerError:
                continue
            if seen is None:
                seen_nothing += 1
                continue
            self._adopt(order, seen)
            if seen.filled_qty > order.filled_qty:
                # If this fails, the periodic poll delivers the executions.
                with contextlib.suppress(BrokerError):
                    await self._drain_activity()
            return
        if seen_nothing == self._cfg.unknown_lookup_attempts:
            self._finish(order, OrderStatus.FAILED, "outcome unknown; venue has no record of the order")
        # Otherwise the venue could not be asked: stay PENDING_SUBMIT, housekeeping retries.

    # ------------------------------------------------------------------
    # fills, cash events and venue-initiated changes
    # ------------------------------------------------------------------

    def _apply_fill(self, bf: BrokerFill) -> bool:
        """Apply one execution exactly once.  Returns True when it changed state."""
        if self._store.has_fill(self.book, bf.fill_id):
            return False
        order = self.get_order(bf.client_order_id) if bf.client_order_id else None
        if order is None or order.book != self.book:
            return self._foreign_fill(bf)
        fill = Fill(
            fill_id=bf.fill_id,
            order_id=order.order_id,
            broker_order_id=bf.broker_order_id,
            book=self.book,
            strategy_id=order.strategy_id,
            symbol=bf.symbol,
            side=bf.side,
            qty=bf.qty,
            price=bf.price,
            commission=bf.commission,
            ts=bf.ts,
            role=order.role,
        )
        self._journal.append("FILL", fill)
        key: PositionKey = (order.strategy_id, bf.symbol)
        with self._store.transaction():
            self._store.record_fill(fill)
            previous, anomalous = sm.apply_fill(order, fill.qty, fill.price, fill.ts)
            if order.broker_order_id is None:
                order.broker_order_id = bf.broker_order_id
            effect = self._ledger.apply_fill(fill, order)
            self._store.save_order(order, previous, "fill")
            if effect.position is not None:
                self._store.save_position(effect.position)
            else:
                self._store.delete_position(self.book, *key)
            if effect.closed_trade is not None:
                self._store.record_trade(effect.closed_trade)
            self.persist_ledger(fill.ts)
        # The fill is what moved the order.  Recording the state it left the order in lets the
        # journal alone tell every order's life from its first state to its last.
        self._journal.append("ORDER", {"from": previous, "reason": "fill", "order": order})
        if order.is_terminal:
            self._orders.pop(order.order_id, None)
        elif order.order_id not in self._orders:
            self._orders[order.order_id] = order
        self._dirty.add(key)
        if effect.position is None:
            self._clear_unprotected(key)
            self._tp_failed.pop(key, None)

        slippage: float | None = None
        if order.reference_price is not None:
            inst = self._instruments[bf.symbol]
            slippage = float((fill.price - order.reference_price) * fill.side.sign / inst.pip_size)
        self._listener.on_order_update(order, previous, "fill")
        self._listener.on_fill(fill, order, effect, slippage)
        if effect.closed_trade is not None:
            self._journal.append("TRADE", effect.closed_trade)
            self._listener.on_trade_closed(effect.closed_trade)
        if anomalous:
            self._incident(
                Severity.WARNING,
                "UNEXPECTED_FILL",
                f"fill {fill.fill_id} arrived on order {order.order_id} that was {previous.value}; applied",
                order_id=order.order_id,
                strategy_id=order.strategy_id,
                symbol=order.symbol,
            )
        return True

    def _foreign_fill(self, bf: BrokerFill) -> bool:
        """An execution on the account that no order of this book explains."""
        seen_key = f"foreign_fill:{self.book}:{bf.fill_id}"
        if self._store.get_state(seen_key) is not None:
            return False
        self._store.set_state(seen_key, {"symbol": bf.symbol, "qty": format(bf.qty, "f")}, bf.ts)
        self._incident(
            Severity.ERROR,
            "FOREIGN_FILL",
            f"execution {bf.fill_id} ({bf.side.value} {bf.qty} {bf.symbol}) does not belong to any order of this "
            "book; reconciliation will deal with the resulting position",
            symbol=bf.symbol,
            client_order_id=bf.client_order_id,
        )
        return False

    def _apply_cash_event(self, event: CashEvent) -> None:
        if not self._store.record_cash_event(
            self.book, event.event_id, event.kind, event.amount, event.ts, event.symbol
        ):
            return
        self._journal.append("CASH_ADJUSTMENT", {"book": self.book, "event": event})
        self._ledger.adjust_cash(event.amount)
        self.persist_ledger(event.ts)
        self._listener.on_cash_event(event)

    def _apply_venue_update(self, seen: BrokerOrder) -> None:
        if not seen.client_order_id:
            return
        order = self._orders.get(seen.client_order_id)
        if order is not None:
            self._adopt(order, seen)

    async def _drain_activity(self) -> int:
        """Fetch and apply venue activity after the stored cursor."""
        cursor = await self._ensure_cursor()
        batch = await self._gateway.activity_since(cursor)
        applied = 0
        for fill in batch.fills:
            applied += self._apply_fill(fill)
        for event in batch.cash_events:
            self._apply_cash_event(event)
        for update in batch.order_updates:
            self._apply_venue_update(update)
        if batch.cursor != self._cursor:
            # Saved only after the batch is applied: a crash in between replays it harmlessly.
            self._cursor = batch.cursor
            self._store.set_state(f"cursor:{self.book}", self._cursor, self._now())
        return applied

    async def poll_activity(self) -> int:
        """Collect executions from the venue, then restore the protection invariants."""
        applied = await self._drain_activity()
        await self._sync_dirty()
        return applied

    # ------------------------------------------------------------------
    # cancellation
    # ------------------------------------------------------------------

    async def _cancel(self, order: Order, reason: str) -> bool:
        """Cancel one order.  True once it is known to be terminal."""
        if order.is_terminal:
            return True
        reason = self._cancel_reason.get(order.order_id, reason)
        final = OrderStatus.EXPIRED if reason == "ttl" else OrderStatus.CANCELED
        if order.status is OrderStatus.CREATED:
            self._finish(order, OrderStatus.CANCELED, reason)
            return True
        if not order.cancel_requested:
            order.cancel_requested = True
            self._store.save_order(order)
        self._cancel_reason.setdefault(order.order_id, reason)
        if order.status is OrderStatus.PENDING_SUBMIT:
            return False  # cannot cancel what may not exist yet; resolved first by housekeeping
        try:
            cancelled = await self._gateway.cancel_order(order.order_id, order.broker_order_id)
        except BrokerError as exc:
            self._incident(
                Severity.WARNING,
                "CANCEL_FAILED",
                f"could not cancel {order.order_id}: {exc}; will retry",
                order_id=order.order_id,
                strategy_id=order.strategy_id,
                symbol=order.symbol,
            )
            return False
        if cancelled:
            self._finish(order, final, reason)
            return True
        # Not cancellable: it filled, or the venue closed it.  Find out which.
        try:
            await self._drain_activity()
            if not order.is_terminal:
                seen = await self._gateway.get_order(order.order_id)
                if seen is None:
                    self._finish(order, OrderStatus.CANCELED, f"{reason}; not found at venue")
                else:
                    self._adopt(order, seen)
        except BrokerError:
            return False
        return order.is_terminal

    async def cancel_entries(
        self, *, strategy_id: str | None = None, symbol: str | None = None, reason: str = "halt"
    ) -> int:
        """Cancel working entry orders (all, or one strategy's / one symbol's)."""
        count = 0
        for order in self.open_orders():
            if order.role is not OrderRole.ENTRY:
                continue
            if strategy_id is not None and order.strategy_id != strategy_id:
                continue
            if symbol is not None and order.symbol != symbol:
                continue
            await self._cancel(order, reason)
            count += 1
        if count:
            await self._sync_dirty()
        return count

    async def cancel_order(self, order_id: str, reason: str) -> bool:
        order = self._orders.get(order_id)
        return True if order is None else await self._cancel(order, reason)

    # ------------------------------------------------------------------
    # protection: stops, targets, orphans
    # ------------------------------------------------------------------

    async def _sync_dirty(self) -> None:
        for _ in range(_MAX_SYNC_PASSES):
            pending = sorted(self._dirty - self._syncing)
            if not pending:
                return
            for key in pending:
                self._dirty.discard(key)
                await self.sync_protection(*key)

    async def sync_all(self) -> None:
        """Verify every position and every non-entry order (cheap when all is well)."""
        keys = {(p.strategy_id, p.symbol) for p in self._ledger.open_positions()}
        keys |= {(o.strategy_id, o.symbol) for o in self._orders.values() if o.role is not OrderRole.ENTRY}
        self._dirty |= keys
        await self._sync_dirty()

    async def sync_protection(self, strategy_id: str, symbol: str) -> None:
        key: PositionKey = (strategy_id, symbol)
        if key in self._syncing:
            self._dirty.add(key)
            return
        self._syncing.add(key)
        try:
            await self._sync(key)
        finally:
            self._syncing.discard(key)

    async def _sync(self, key: PositionKey) -> None:
        strategy_id, symbol = key
        pos = self._ledger.position(strategy_id, symbol)
        mine = self.orders_for(strategy_id, symbol)
        if pos is None:
            self._stop_retry.pop(key, None)
            # Flat: nothing may remain that could trade against a position that no longer exists.
            for order in mine:
                if order.role is not OrderRole.ENTRY:
                    await self._cancel(order, "position closed")
            return
        if any(o.role is OrderRole.FLATTEN for o in mine):
            return  # already being closed
        if key in self._unprotected:
            return  # a close already failed; housekeeping retries on its own schedule
        if pos.stop_loss is None:
            await self._emergency_flatten(key, "position has no protective stop plan")
            return

        closing = Side.SELL if pos.qty > ZERO else Side.BUY
        qty = abs(pos.qty)
        wanted = pos.stop_loss
        retry = self._stop_retry.get(key)
        if (
            retry is not None
            and retry.target == (wanted, qty)
            and self._now() < retry.not_before
            and self._covering_stop(key, qty, closing) is not None
        ):
            return  # the same update failed moments ago and the position is still covered
        ok = await self._ensure(key, OrderRole.STOP_LOSS, wanted, qty, closing)
        if not ok:
            current = self._ledger.position(strategy_id, symbol)
            if current is None or abs(current.qty) != qty or current.stop_loss != wanted:
                self._dirty.add(key)  # the position moved under us: evaluate again
                return
            fallback = self._covering_stop(key, qty, closing)
            if fallback is None:
                await self._emergency_flatten(key, "protective stop could not be confirmed at the venue")
                return
            # Only the *update* failed.  The previous stop still covers the whole position,
            # so closing it would turn a refused amendment into a realised loss.
            self._keep_previous_stop(current, fallback, wanted, qty, retry)
            return
        self._stop_retry.pop(key, None)

        pos = self._ledger.position(strategy_id, symbol)
        if pos is None or abs(pos.qty) != qty:
            self._dirty.add(key)
            return
        targets = [o for o in self.orders_for(strategy_id, symbol) if o.role is OrderRole.TAKE_PROFIT]
        if pos.take_profit is None:
            for order in targets:
                await self._cancel(order, "target removed")
        elif self._tp_failed.get(key) != pos.take_profit:
            placed = await self._ensure(key, OrderRole.TAKE_PROFIT, pos.take_profit, qty, closing)
            if not placed:
                # Not fatal: the stop is confirmed, so the position is protected.
                self._tp_failed[key] = pos.take_profit
                self._incident(
                    Severity.WARNING,
                    "TAKE_PROFIT_NOT_PLACED",
                    f"take-profit for {strategy_id} {symbol} could not be placed; the stop remains in force",
                    strategy_id=strategy_id,
                    symbol=symbol,
                )

    def _covering_stop(self, key: PositionKey, qty: Decimal, closing: Side) -> Order | None:
        """A confirmed working stop that protects at least ``qty`` of the position."""
        for order in sorted(self.orders_for(*key), key=lambda o: (o.created_ts, o.order_id)):
            if (
                order.role is OrderRole.STOP_LOSS
                and order.is_working
                and not order.cancel_requested
                and order.side is closing
                and order.remaining_qty >= qty
            ):
                return order
        return None

    def _keep_previous_stop(
        self, pos: Position, fallback: Order, wanted: Decimal, qty: Decimal, retry: _StopRetry | None
    ) -> None:
        key: PositionKey = (pos.strategy_id, pos.symbol)
        delay = min(retry.delay * 2.0, _STOP_RETRY_MAX_S) if retry is not None else _STOP_RETRY_S
        self._stop_retry[key] = _StopRetry((wanted, qty), self._now() + timedelta(seconds=delay), delay)
        level = fallback.stop_price
        if level is not None and level != wanted:
            # Make the plan say what the venue holds; the strategy will ask again on a later bar.
            self._ledger.set_protection(
                pos.strategy_id, pos.symbol, stop_loss=level, take_profit=pos.take_profit
            )
            self._store.save_position(pos)
            self._journal.append(
                "PROTECTION",
                {
                    "book": self.book,
                    "position_id": pos.position_id,
                    "strategy_id": pos.strategy_id,
                    "symbol": pos.symbol,
                    "stop_loss": level,
                    "take_profit": pos.take_profit,
                    "reverted_from": wanted,
                },
            )
        if retry is None or retry.target != (wanted, qty):
            # A market that is closed refuses every order.  The position keeps the stop it has
            # and the strategy asks again on its next bar: worth a record, not an alarm.
            refusal = self._protective_refusal.get(key, "")
            closed = refusal.split(":", 1)[0] in _MARKET_CLOSED_CODES
            why = " while the market is closed" if closed else (f" ({refusal})" if refusal else "")
            self._incident(
                Severity.INFO if closed else Severity.WARNING,
                "STOP_UPDATE_DEFERRED" if closed else "STOP_UPDATE_FAILED",
                f"stop for {pos.strategy_id} {pos.symbol} could not be moved to {wanted} for {qty}{why}; "
                f"the previous stop at {level} for {fallback.remaining_qty} remains in force",
                strategy_id=pos.strategy_id,
                symbol=pos.symbol,
                position_id=pos.position_id,
            )

    @staticmethod
    def _level(order: Order) -> Decimal | None:
        return order.stop_price if order.role is OrderRole.STOP_LOSS else order.limit_price

    async def _ensure(
        self, key: PositionKey, role: OrderRole, price: Decimal, qty: Decimal, closing: Side
    ) -> bool:
        """Make exactly one confirmed working ``role`` order exist at ``price`` for ``qty``."""
        existing = [o for o in self.orders_for(*key) if o.role is role]
        good = [
            o
            for o in existing
            if o.is_working
            and not o.cancel_requested
            and o.side is closing
            and o.remaining_qty == qty
            and self._level(o) == price
        ]
        if good:
            keep = good[0]
        else:
            # Place the replacement first; only then remove what it replaces.
            placed = await self._place_protective(key, role, price, qty, closing)
            if placed is None:
                return False
            keep = placed
        for order in existing:
            if order.order_id != keep.order_id:
                await self._cancel(order, "superseded")
        return True

    async def _place_protective(
        self, key: PositionKey, role: OrderRole, price: Decimal, qty: Decimal, closing: Side
    ) -> Order | None:
        attempts = self._cfg.stop_attempts if role is OrderRole.STOP_LOSS else 1
        self._protective_refusal.pop(key, None)
        for attempt in range(attempts):
            pos = self._ledger.position(*key)
            if pos is None or abs(pos.qty) != qty:
                return None
            if attempt:
                await self._sleep(min(0.25 * 2**attempt, 2.0))
            order = self._protective_order(pos, role, price, qty, closing)
            await self._create_and_submit(order)
            if order.status is OrderStatus.FILLED or (
                order.status in _CONFIRMED and not order.cancel_requested
            ):
                return order
            if order.status is OrderStatus.PENDING_SUBMIT:
                # Unresolved: do not trust it.  If it later proves to be live, the
                # duplicate is cancelled by the next sync.
                order.cancel_requested = True
                self._store.save_order(order)
            elif order.status is OrderStatus.REJECTED:
                self._protective_refusal[key] = order.reason
                return None  # the venue's answer is final; asking again changes nothing
        return None

    def _protective_order(
        self, pos: Position, role: OrderRole, price: Decimal, qty: Decimal, closing: Side
    ) -> Order:
        # The generation is persisted before the id is used, so ids never repeat across restarts.
        pos.protection_generation += 1
        self._store.save_position(pos)
        now = self._now()
        market = role is OrderRole.FLATTEN
        return Order(
            order_id=ids.order_id(self._prefix, role, pos.position_id, pos.protection_generation),
            idempotency_key=f"{pos.position_id}:{role.value}:{pos.protection_generation}",
            book=self.book,
            strategy_id=pos.strategy_id,
            symbol=pos.symbol,
            side=closing,
            order_type=OrderType.MARKET
            if market
            else (OrderType.STOP if role is OrderRole.STOP_LOSS else OrderType.LIMIT),
            role=role,
            qty=qty,
            created_ts=now,
            updated_ts=now,
            tif=TimeInForce.IOC if market else TimeInForce.GTC,
            limit_price=price if role is OrderRole.TAKE_PROFIT else None,
            stop_price=price if role is OrderRole.STOP_LOSS else None,
            reduce_only=True,
            intent_id=pos.entry_intent_id,
            correlation_id=pos.position_id,
            position_id=pos.position_id,
            reference_price=pos.mark_price if market else price,
            expire_ts=now + timedelta(seconds=self._cfg.market_order_timeout_s) if market else None,
        )

    async def _emergency_flatten(self, key: PositionKey, reason: str) -> bool:
        """Close a position at market.  Escalates to EMERGENCY_HALT if that fails too."""
        strategy_id, symbol = key
        for attempt in range(self._cfg.flatten_attempts):
            pos = self._ledger.position(strategy_id, symbol)
            if pos is None:
                self._clear_unprotected(key)
                return True
            if any(o.role is OrderRole.FLATTEN for o in self.orders_for(strategy_id, symbol)):
                return True  # a close is already working
            if attempt:
                await self._sleep(min(0.25 * 2**attempt, 2.0))
            closing = Side.SELL if pos.qty > ZERO else Side.BUY
            order = self._protective_order(pos, OrderRole.FLATTEN, ZERO, abs(pos.qty), closing)
            order.reason = reason
            if attempt == 0:
                self._incident(
                    Severity.ERROR,
                    "EMERGENCY_FLATTEN",
                    f"closing {strategy_id} {symbol} {pos.qty} at market: {reason}",
                    strategy_id=strategy_id,
                    symbol=symbol,
                    position_id=pos.position_id,
                )
            await self._create_and_submit(order)
            if order.status in (OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED):
                return True  # accepted; the fill arrives through the activity feed
            if order.status is OrderStatus.PENDING_SUBMIT:
                return True  # outcome unknown: never send a second close on top of it
            if order.status is OrderStatus.REJECTED:
                break  # refused outright (e.g. market closed): retry later, not in a tight loop
        pos = self._ledger.position(strategy_id, symbol)
        if pos is None:
            self._clear_unprotected(key)
            return True
        first = key not in self._unprotected
        self._unprotected[key] = self._now()
        if first:
            stop_working = any(
                o.role is OrderRole.STOP_LOSS and o.is_working and not o.cancel_requested
                for o in self.orders_for(strategy_id, symbol)
            )
            state = "its stop is still working" if stop_working else "it has NO working stop"
            self._halts.set(
                unprotected_key(self.book),
                HaltLevel.EMERGENCY_HALT,
                HaltScope.BOOK,
                self.book,
                f"position {strategy_id} {symbol} {pos.qty} could not be closed ({reason}); {state}",
                HaltClear.MANUAL,
                source="oms",
            )
            self._incident(
                Severity.CRITICAL,
                "FLATTEN_FAILED" if stop_working else "UNPROTECTED_POSITION",
                f"{strategy_id} {symbol} {pos.qty} could not be closed at market ({reason}); {state}. "
                "The close is retried with back-off; manual intervention may be required.",
                strategy_id=strategy_id,
                symbol=symbol,
                position_id=pos.position_id,
            )
        return False

    async def flatten(self, strategy_id: str, symbol: str, reason: str) -> bool:
        ok = await self._emergency_flatten((strategy_id, symbol), reason)
        await self._sync_dirty()
        return ok

    async def flatten_all(self, reason: str, *, strategy_id: str | None = None) -> bool:
        """Cancel entries and close positions (kill switch, breaker, weekend flatten)."""
        await self.cancel_entries(strategy_id=strategy_id, reason=reason)
        ok = True
        for pos in self._ledger.open_positions():
            if strategy_id is None or pos.strategy_id == strategy_id:
                ok = await self._emergency_flatten((pos.strategy_id, pos.symbol), reason) and ok
        await self._sync_dirty()
        return ok

    # ------------------------------------------------------------------
    # housekeeping and recovery
    # ------------------------------------------------------------------

    async def housekeeping(self) -> None:
        """Dead-order cleanup and invariant repair.  Safe to call as often as you like."""
        now = self._now()
        for order in self.open_orders():
            if order.is_terminal:
                continue
            age = (now - (order.submitted_ts or order.created_ts)).total_seconds()
            if order.status is OrderStatus.PENDING_SUBMIT:
                if age >= self._cfg.pending_submit_timeout_s:
                    await self._resolve_unknown(order)
                continue
            if order.status is OrderStatus.CREATED:
                if age >= self._cfg.pending_submit_timeout_s:
                    self._finish(order, OrderStatus.FAILED, "never submitted")
                continue
            if order.cancel_requested:
                await self._cancel(order, "cancel requested")
            elif order.expire_ts is not None and now >= order.expire_ts:
                await self._cancel(order, "dead order" if order.order_type is OrderType.MARKET else "ttl")
        for key, since in list(self._unprotected.items()):
            delay = self._flatten_backoff.get(key, _FLATTEN_RETRY_S)
            if (now - since).total_seconds() >= delay:
                self._flatten_backoff[key] = min(delay * 2.0, _FLATTEN_RETRY_MAX_S)
                await self._emergency_flatten(key, "retrying close of unprotected position")
        await self.sync_all()

    async def recover(self) -> None:
        """Reload open orders after a restart and settle those caught mid-flight."""
        await self._ensure_cursor()
        for order in self._store.open_orders(self.book):
            self._orders[order.order_id] = order
        for order in self.open_orders():
            if order.status is OrderStatus.CREATED:
                self._finish(order, OrderStatus.FAILED, "process stopped before the order was sent")
            elif order.status is OrderStatus.PENDING_SUBMIT:
                await self._resolve_unknown(order)

    # ------------------------------------------------------------------
    # reconciliation hooks (the only sanctioned ways to contradict the ledger)
    # ------------------------------------------------------------------

    def force_position(self, strategy_id: str, symbol: str, qty: Decimal, reason: str) -> None:
        """Overwrite a position quantity that the venue has disproved."""
        key: PositionKey = (strategy_id, symbol)
        before = self._ledger.positions.get(key)
        if before is None:
            return
        self._journal.append(
            "POSITION_ADJUSTMENT",
            {
                "book": self.book,
                "kind": "force_qty",
                "strategy_id": strategy_id,
                "symbol": symbol,
                "from": before.qty,
                "to": qty,
                "reason": reason,
            },
        )
        self._ledger.force_position_qty(strategy_id, symbol, qty)
        after = self._ledger.positions.get(key)
        if after is None:
            self._store.delete_position(self.book, strategy_id, symbol)
            self._clear_unprotected(key)
        else:
            after.updated_ts = self._now()
            self._store.save_position(after)
        self._dirty.add(key)

    def adjust_cash(self, amount: Decimal, reason: str) -> None:
        """Book a cash correction established by reconciliation."""
        self._journal.append("CASH_ADJUSTMENT", {"book": self.book, "amount": amount, "reason": reason})
        self._ledger.adjust_cash(amount)
        self.persist_ledger()

    def adopt_venue_state(self, order_id: str, seen: BrokerOrder | None) -> None:
        """Align a locally-working order with what the venue says about it."""
        order = self._orders.get(order_id)
        if order is None:
            return
        if seen is None:
            self._finish(order, OrderStatus.CANCELED, "not found at venue")
        else:
            self._adopt(order, seen)

    def adopt_orphan(self, symbol: str, qty: Decimal, price: Decimal, reason: str) -> Position:
        """Reconciliation only: take ownership of venue exposure nobody accounts for.

        The adopted position has no stop plan, so the next sync closes it.
        """
        now = self._now()
        key = (ORPHAN_STRATEGY, symbol)
        pos = self._ledger.positions.get(key)
        if pos is None:
            pos = Position(
                position_id=ids.position_id(self.book, ORPHAN_STRATEGY, symbol, f"{now.isoformat()}"),
                book=self.book,
                strategy_id=ORPHAN_STRATEGY,
                symbol=symbol,
                opened_ts=now,
            )
            self._ledger.positions[key] = pos
        total = pos.qty + qty
        if total != ZERO and (pos.qty == ZERO or (pos.qty > ZERO) == (qty > ZERO)):
            pos.avg_price = (abs(pos.qty) * pos.avg_price + abs(qty) * price) / abs(total)
        pos.qty = total
        pos.entry_side = Side.BUY if total > ZERO else Side.SELL
        pos.entry_qty += abs(qty)
        pos.entry_notional += abs(qty) * price
        pos.updated_ts = now
        pos.exit_reason = reason
        self._journal.append(
            "POSITION_ADJUSTMENT",
            {
                "book": self.book,
                "kind": "adopt_orphan",
                "symbol": symbol,
                "qty": qty,
                "price": price,
                "reason": reason,
            },
        )
        if pos.qty == ZERO:
            del self._ledger.positions[key]
            self._store.delete_position(self.book, *key)
        else:
            self._store.save_position(pos)
        self._dirty.add(key)
        return pos
