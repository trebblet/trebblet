"""A small, fully wired execution stack for tests: venue simulator, gateway, order manager."""

from __future__ import annotations

import random
from collections.abc import Callable, Mapping
from datetime import timedelta
from decimal import Decimal
from typing import Any

from tests.helpers import T0, make_config
from tradesys.core import ids
from tradesys.core.clock import SimClock
from tradesys.core.instruments import FxRates
from tradesys.core.serde import to_jsonable
from tradesys.core.types import (
    ClosedTrade,
    Fill,
    IntentType,
    Order,
    OrderRole,
    OrderStatus,
    OrderType,
    Quote,
    RiskAction,
    RiskDecision,
    Severity,
    Side,
    Timeframe,
    TradeIntent,
)
from tradesys.data.market_state import MarketState
from tradesys.data.sessions import TradingCalendar
from tradesys.execution.broker.base import CashEvent
from tradesys.execution.broker.paper import PaperBroker
from tradesys.execution.gateway import BrokerGateway
from tradesys.execution.oms import OrderManager
from tradesys.persistence.journal import JournalRecord
from tradesys.persistence.store import Store
from tradesys.portfolio.ledger import FillEffect, Ledger
from tradesys.reconcile.reconciler import Reconciler
from tradesys.risk.halts import HaltRegistry

BOOK = "paper"
CASH = Decimal(100_000)


async def nosleep(_seconds: float) -> None:
    return None


class ListJournal:
    def __init__(self) -> None:
        self.records: list[tuple[str, Any]] = []

    def append(self, type_: str, payload: Any) -> JournalRecord:
        data = to_jsonable(payload)
        self.records.append((type_, data))
        return JournalRecord(len(self.records), "", type_, {}, "", "")

    def types(self) -> list[str]:
        return [t for t, _ in self.records]


class Recorder:
    """OmsListener that remembers everything it is told."""

    def __init__(self) -> None:
        self.updates: list[tuple[str, OrderRole, OrderStatus | None, OrderStatus, str]] = []
        self.fills: list[tuple[Fill, float | None]] = []
        self.trades: list[ClosedTrade] = []
        self.cash: list[CashEvent] = []
        self.incidents: list[tuple[Severity, str, str]] = []

    def on_order_update(self, order: Order, previous: OrderStatus | None, reason: str) -> None:
        self.updates.append((order.order_id, order.role, previous, order.status, reason))

    def on_fill(self, fill: Fill, order: Order, effect: FillEffect, slippage_pips: float | None) -> None:
        self.fills.append((fill, slippage_pips))

    def on_trade_closed(self, trade: ClosedTrade) -> None:
        self.trades.append(trade)

    def on_cash_event(self, event: CashEvent) -> None:
        self.cash.append(event)

    def on_incident(self, severity: Severity, code: str, message: str, context: Mapping[str, Any]) -> None:
        self.incidents.append((severity, code, message))

    def codes(self) -> list[str]:
        return [code for _, code, _ in self.incidents]


class Rig:
    def __init__(
        self,
        *,
        store: Store | None = None,
        broker: PaperBroker | None = None,
        clock: SimClock | None = None,
        max_fill: str | None = None,
        mutate: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.config = make_config(mutate)
        self.clock = clock or SimClock(T0)
        self.instruments = self.config.instrument_map()
        self.fx = FxRates("USD", self.instruments, self.config.system.static_fx_rates)
        self.fx.update("USD_JPY", 150.0)
        self.calendar = TradingCalendar(self.config.sessions, self.config.system.rollover)
        self.store = store or Store(":memory:", durable=False)
        self.journal = ListJournal()
        self.halts = HaltRegistry(self.clock)
        self.ledger = Ledger(BOOK, "USD", self.instruments, self.fx, CASH)
        self.broker = broker or PaperBroker(
            name=BOOK,
            account_ccy="USD",
            instruments=self.instruments,
            costs={i.symbol: i.sim for i in self.config.instruments},
            fx=self.fx,
            clock=self.clock,
            calendar=self.calendar,
            starting_cash=CASH,
            max_fill_qty_per_tick=Decimal(max_fill) if max_fill else None,
        )
        self.gateway = BrokerGateway(self.broker, self.config.execution, sleep=nosleep, rng=random.Random(1))
        self.listener = Recorder()
        self.oms = OrderManager(
            book=BOOK,
            prefix="ts",
            cfg=self.config.execution,
            gateway=self.gateway,
            ledger=self.ledger,
            instruments=self.instruments,
            store=self.store,
            journal=self.journal,
            clock=self.clock,
            halts=self.halts,
            listener=self.listener,
            sleep=nosleep,
        )
        self.market = MarketState(self.instruments, self.fx, 500)
        self.reconciler = Reconciler(
            book=BOOK,
            prefix="ts",
            cfg=self.config.reconciliation,
            gateway=self.gateway,
            oms=self.oms,
            ledger=self.ledger,
            instruments=self.instruments,
            market=self.market,
            journal=self.journal,
            clock=self.clock,
            halts=self.halts,
            listener=self.listener,
        )
        self._bar = 0

    # -- market -------------------------------------------------------------

    async def quote(self, symbol: str, bid: float, ask: float | None = None, advance: float = 1.0) -> Quote:
        """One tick: the venue matches, the order manager collects, the ledger marks."""
        self.clock.advance(advance)
        inst = self.instruments[symbol]
        ask = round(bid + float(inst.pip_size), 6) if ask is None else ask
        q = Quote(symbol, self.clock.now(), bid, ask)
        self.market.on_quote(q, self.clock.now())
        self.broker.on_quote(q)
        await self.oms.poll_activity()
        self.ledger.mark(q)
        return q

    # -- intents and decisions ------------------------------------------------

    def intent(
        self,
        symbol: str = "EUR_USD",
        side: Side = Side.BUY,
        *,
        kind: IntentType = IntentType.ENTRY,
        strategy: str = "trend",
        order_type: OrderType = OrderType.MARKET,
        entry_price: float | None = None,
        stop: float | None = 1.0950,
        target: float | None = None,
        ttl_s: int | None = None,
        reason: str = "",
    ) -> TradeIntent:
        self._bar += 1
        ts = T0 + timedelta(minutes=15 * self._bar)
        key = ids.idempotency_key(strategy, symbol, Timeframe.M15, ts, side, kind)
        return TradeIntent(
            intent_id=key,
            idempotency_key=key,
            correlation_id=f"bar:{symbol}:M15:{self._bar}",
            strategy_id=strategy,
            symbol=symbol,
            timeframe=Timeframe.M15,
            bar_close_ts=self.clock.now(),
            created_ts=self.clock.now(),
            intent_type=kind,
            side=side,
            order_type=order_type,
            entry_price=entry_price,
            stop_loss=stop,
            take_profit=target,
            ttl_s=ttl_s,
            reason=reason,
        )

    def decision(
        self,
        intent: TradeIntent,
        qty: str,
        *,
        stop: str | None = None,
        target: str | None = None,
        reference: str | None = None,
    ) -> RiskDecision:
        inst = self.instruments[intent.symbol]
        stop_d = Decimal(stop) if stop else (inst.price(intent.stop_loss) if intent.stop_loss else None)
        target_d = (
            Decimal(target) if target else (inst.price(intent.take_profit) if intent.take_profit else None)
        )
        return RiskDecision(
            decision_id=ids.decision_id(intent.intent_id, BOOK),
            intent_id=intent.intent_id,
            book=BOOK,
            strategy_id=intent.strategy_id,
            symbol=intent.symbol,
            ts=self.clock.now(),
            action=RiskAction.APPROVED,
            side=intent.side,
            approved_qty=Decimal(qty),
            requested_qty=Decimal(qty),
            risk_amount=0.0,
            reference_price=Decimal(reference) if reference else None,
            stop_loss=stop_d,
            take_profit=target_d,
            checks=(),
        )

    async def enter(
        self,
        qty: str = "10000",
        *,
        symbol: str = "EUR_USD",
        side: Side = Side.BUY,
        stop: float = 1.0950,
        target: float | None = None,
        strategy: str = "trend",
        bid: float = 1.1000,
    ) -> Order:
        """Submit a market entry and let the next quote fill it."""
        intent = self.intent(symbol, side, stop=stop, target=target, strategy=strategy)
        order = await self.oms.submit_entry(intent, self.decision(intent, qty))
        assert order is not None
        await self.quote(symbol, bid)
        return order

    # -- inspection -----------------------------------------------------------

    def working(self, role: OrderRole | None = None) -> list[Order]:
        return [o for o in self.oms.open_orders() if role is None or o.role is role]

    async def venue_orders(self) -> list[tuple[str, str, Decimal]]:
        """(client id role code, side, remaining qty) of every order live at the venue."""
        out = []
        for o in await self.broker.open_orders():
            assert o.client_order_id is not None
            out.append((o.client_order_id.split("-")[1], o.side.value, o.qty - o.filled_qty))
        return sorted(out)

    def position_qty(self, strategy: str = "trend", symbol: str = "EUR_USD") -> Decimal:
        pos = self.ledger.position(strategy, symbol)
        return Decimal(0) if pos is None else pos.qty
