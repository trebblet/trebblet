"""A book: one isolated portfolio with its own venue, ledger, order manager,
risk engine, circuit breakers and reconciler.

Live, paper and shadow strategies trade in separate books, so a strategy under
evaluation can never consume the capital, the limits or the venue of one that is
trading real money.  A book is the unit the central authority acts on:

    intent -> (dedupe) -> risk decision -> order manager -> venue
                                 ^                             |
                breakers, halts, health <---- fills, trades ---+
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from typing import Any

from tradesys.config.schema import AppConfig, BookConfig
from tradesys.core.clock import Clock
from tradesys.core.decimal_util import ZERO
from tradesys.core.errors import BrokerError, ConfigError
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
    Quote,
    RiskDecision,
    Severity,
    StrategyMode,
    TradeIntent,
)
from tradesys.data.market_state import MarketState
from tradesys.data.sessions import TradingCalendar
from tradesys.execution.broker.base import BrokerAdapter, CashEvent, QuoteDriven
from tradesys.execution.broker.paper import PaperBroker
from tradesys.execution.gateway import BrokerGateway
from tradesys.execution.oms import ORPHAN_STRATEGY, JournalLike, OrderManager
from tradesys.execution.rate_limit import Sleep, TokenBucket
from tradesys.ops.alerts import Alert, Notifier
from tradesys.persistence.store import Store
from tradesys.portfolio.ledger import FillEffect, Ledger
from tradesys.reconcile.reconciler import Reconciler, ReconcileReport
from tradesys.risk.breakers import BreakerEvent, BreakerMonitor
from tradesys.risk.correlation import CorrelationTracker
from tradesys.risk.engine import RISK_ENGINE_ERROR, SLIPPAGE_TOO_HIGH, RiskEngine, StrategyProfile
from tradesys.risk.halts import HaltRegistry
from tradesys.risk.health import StrategyHealthMonitor

log = logging.getLogger("tradesys.book")


def broker_key(book: str) -> str:
    return f"broker:{book}"


def broker_auth_key(book: str) -> str:
    return f"broker_auth:{book}"


class Book:
    def __init__(
        self,
        *,
        name: str,
        mode: StrategyMode,
        config: AppConfig,
        book_cfg: BookConfig,
        adapter: BrokerAdapter,
        clock: Clock,
        store: Store,
        journal: JournalLike,
        halts: HaltRegistry,
        health: StrategyHealthMonitor,
        correlation: CorrelationTracker,
        market: MarketState,
        calendar: TradingCalendar,
        instruments: Mapping[str, Instrument],
        notifier: Notifier,
        profiles: Mapping[str, StrategyProfile],
        policy_version: str,
        starting_cash: Decimal,
        sleep: Sleep = asyncio.sleep,
        rate_limited: bool = True,
        persist_venue: bool = True,
    ) -> None:
        if config.risk.exposure.allow_opposing_positions:
            raise ConfigError(
                "risk.exposure.allow_opposing_positions needs a hedging venue; the bundled venues net "
                "positions per symbol, where opposing strategy positions cannot both be protected"
            )
        self.name = name
        self.mode = mode
        self._config = config
        self._book_cfg = book_cfg
        self.adapter = adapter
        self._clock = clock
        self._store = store
        self._journal = journal
        self._halts = halts
        self._health = health
        self._market = market
        self._calendar = calendar
        self._instruments = instruments
        self._notifier = notifier
        self.profiles: dict[str, StrategyProfile] = dict(profiles)
        self._persist_venue_state = persist_venue

        self.ledger = Ledger(name, config.system.account_currency, instruments, market.fx, starting_cash)
        # A simulated venue has no request budget to protect.
        limiter = (
            TokenBucket(
                config.execution.rate_limit.rate_per_s,
                config.execution.rate_limit.burst,
                clock.monotonic,
                sleep,
            )
            if rate_limited and not adapter.is_simulated
            else None
        )
        self.gateway = BrokerGateway(
            adapter, config.execution, limiter=limiter, sleep=sleep, on_health=self._on_broker_health
        )
        self.oms = OrderManager(
            book=name,
            prefix=config.system.client_id_prefix,
            cfg=config.execution,
            gateway=self.gateway,
            ledger=self.ledger,
            instruments=instruments,
            store=store,
            journal=journal,
            clock=clock,
            halts=halts,
            listener=self,
            sleep=sleep,
        )
        self.risk = RiskEngine(
            book=name,
            risk=config.risk,
            rollout=config.rollout,
            policy_version=policy_version,
            ledger=self.ledger,
            market=market,
            instruments=instruments,
            calendar=calendar,
            halts=halts,
            health=health,
            correlation=correlation,
            clock=clock,
            pending_entries=self.oms.pending_entries,
            exit_working=self.oms.exit_working,
            max_spread_pips={i.symbol: i.max_spread_pips for i in config.instruments if i.max_spread_pips},
        )
        self.breakers = BreakerMonitor(name, config.risk.breakers, config.rollout.guarded, halts, calendar)
        self.reconciler = Reconciler(
            book=name,
            prefix=config.system.client_id_prefix,
            cfg=config.reconciliation,
            gateway=self.gateway,
            oms=self.oms,
            ledger=self.ledger,
            instruments=instruments,
            market=market,
            journal=journal,
            clock=clock,
            halts=halts,
            listener=self,
        )
        self._flatten_reason: str | None = None
        self._flatten_strategies: dict[str, str] = {}
        self._day_end: datetime | None = None
        self._last_recon: datetime | None = None
        self._last_snapshot: datetime | None = None
        self._last_poll: datetime | None = None
        self._weekend_flattened: datetime | None = None
        self._state_dirty = False
        self.started = False
        self.counters: dict[str, int] = {
            "intents": 0,
            "duplicates": 0,
            "approved": 0,
            "rejected": 0,
            "fills": 0,
            "trades": 0,
        }

    # ------------------------------------------------------------------
    # notifications
    # ------------------------------------------------------------------

    def _notify(self, severity: Severity, code: str, message: str, **context: Any) -> None:
        context.setdefault("book", self.name)
        self._notifier.notify(Alert(self._clock.now(), severity, code, message, context))

    # -- OmsListener --------------------------------------------------------

    def on_order_update(self, order: Order, previous: OrderStatus | None, reason: str) -> None:
        log.info(
            "order %s %s -> %s (%s)",
            order.order_id,
            previous.value if previous else "-",
            order.status.value,
            reason,
            extra={
                "book": self.name,
                "order_id": order.order_id,
                "intent_id": order.intent_id,
                "correlation_id": order.correlation_id,
                "strategy_id": order.strategy_id,
                "symbol": order.symbol,
                "role": order.role.value,
                "status": order.status.value,
            },
        )
        if (
            order.status in (OrderStatus.REJECTED, OrderStatus.FAILED)
            and previous is not order.status
            and self._config.alerts.rejections
        ):
            self._notify(
                Severity.WARNING,
                f"ORDER_{order.status.value}",
                f"{order.role.value} {order.side.value} {order.qty} {order.symbol} for {order.strategy_id}: {order.reason}",
                order_id=order.order_id,
                strategy_id=order.strategy_id,
                symbol=order.symbol,
            )

    def on_fill(self, fill: Fill, order: Order, effect: FillEffect, slippage_pips: float | None) -> None:
        self.counters["fills"] += 1
        self._state_dirty = True
        profile = self.profiles.get(fill.strategy_id)
        guarded_alert = (
            profile is not None and profile.guarded and self._config.rollout.guarded.alert_every_trade
        )
        if self._config.alerts.fills or guarded_alert:
            slip = "" if slippage_pips is None else f", slippage {round(slippage_pips, 2) + 0.0:+.2f} pips"
            self._notify(
                Severity.INFO,
                "FILL",
                f"{order.role.value} {fill.side.value} {fill.qty} {fill.symbol} @ {fill.price}{slip}",
                order_id=order.order_id,
                intent_id=order.intent_id,
                correlation_id=order.correlation_id,
                strategy_id=fill.strategy_id,
                symbol=fill.symbol,
            )

    def on_trade_closed(self, trade: ClosedTrade) -> None:
        self.counters["trades"] += 1
        self._state_dirty = True
        if trade.strategy_id == ORPHAN_STRATEGY:
            return  # not a strategy's performance
        self.risk.cooldowns.on_trade(trade)
        transition = self._health.on_trade(trade)
        if transition is not None:
            self._journal.append("HEALTH", transition)
            self._notify(
                Severity.WARNING if transition.new.value in ("DEGRADED", "PROBATION") else Severity.ERROR,
                "STRATEGY_HEALTH",
                f"{trade.strategy_id}: {transition.old.value} -> {transition.new.value} ({'; '.join(transition.reasons)})",
                strategy_id=trade.strategy_id,
            )
        profile = self.profiles.get(trade.strategy_id)
        events = self.breakers.on_trade_closed(
            trade, equity=float(self.ledger.equity()), guarded=bool(profile and profile.guarded)
        )
        for event in events:
            self._on_breaker(event)
        self._notify(
            Severity.INFO,
            "TRADE_CLOSED",
            f"{trade.strategy_id} {trade.side.value} {trade.qty} {trade.symbol}: pnl {trade.pnl:.2f} "
            f"({trade.r_multiple:+.2f}R, {trade.exit_reason})",
            strategy_id=trade.strategy_id,
            symbol=trade.symbol,
        )

    def on_cash_event(self, event: CashEvent) -> None:
        self._state_dirty = True
        if event.kind == "TRANSFER":
            self.breakers.on_transfer(float(event.amount))
            self._notify(Severity.WARNING, "ACCOUNT_TRANSFER", f"account transfer of {event.amount} booked")

    def on_incident(self, severity: Severity, code: str, message: str, context: Mapping[str, Any]) -> None:
        self._notifier.notify(Alert(self._clock.now(), severity, code, message, dict(context)))

    # -- venue link ---------------------------------------------------------

    def _on_broker_health(self, healthy: bool, detail: str) -> None:
        if healthy:
            if self._halts.clear(broker_key(self.name)) is not None:
                self._notify(Severity.INFO, "BROKER_LINK_RESTORED", detail)
            return
        if self.gateway.auth_failed:
            if self._halts.set(
                broker_auth_key(self.name),
                HaltLevel.EMERGENCY_HALT,
                HaltScope.BOOK,
                self.name,
                f"venue refused our credentials: {detail}",
                HaltClear.MANUAL,
                source="gateway",
            ):
                self._notify(Severity.CRITICAL, "BROKER_AUTH_FAILED", detail)
            return
        # Never trade blind: no new risk while the venue cannot be reached.
        if self._halts.set(
            broker_key(self.name),
            HaltLevel.HALT_NEW_ENTRIES,
            HaltScope.BOOK,
            self.name,
            f"venue link unhealthy: {detail}",
            HaltClear.CONDITION,
            source="gateway",
        ):
            self._notify(Severity.ERROR, "BROKER_LINK_DOWN", detail)

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Restore persisted state, connect, settle in-flight orders and reconcile."""
        now = self._clock.now()
        await self.adapter.connect()
        state = self._store.get_state(f"ledger:{self.name}")
        if state is not None:
            self.ledger.restore(Decimal(state["cash"]), self._store.load_positions(self.name))
            self.ledger.realized_total = Decimal(state.get("realized_total", "0"))
            self.ledger.fees_total = Decimal(state.get("fees_total", "0"))
            self.ledger.adjustments_total = Decimal(state.get("adjustments_total", "0"))
        else:
            if not self.gateway.is_simulated:
                # First contact with a real account: its balance is our starting cash.
                self.ledger.cash = (await self.gateway.account()).balance
            self.oms.persist_ledger(now)
        breakers = self._store.get_state(f"breakers:{self.name}")
        if breakers:
            self.breakers.load_state(breakers)
        cooldowns = self._store.get_state(f"cooldowns:{self.name}")
        if cooldowns:
            self.risk.cooldowns.load_state(cooldowns)
        for symbol, created in self._store.entry_orders_since(self.name, self._calendar.prev_rollover(now)):
            self.risk.throttle.record(symbol, created)
        if isinstance(self.adapter, PaperBroker) and self._persist_venue_state:
            venue = self._store.get_state(f"venue:{self.name}")
            if venue:
                self.adapter.load_state(venue)
        try:
            await self.oms.recover()
        except BrokerError as exc:
            self._notify(Severity.ERROR, "RECOVERY_INCOMPLETE", f"could not settle in-flight orders: {exc}")
        await self.reconcile()
        self.started = True
        self._persist(now)

    async def stop(self) -> None:
        """Persist and disconnect.  Positions keep their protective orders at the venue.

        Resting *entry* orders are cancelled first on a real venue: one that filled while
        nobody is running would open a position with no stop until the next start.  (The
        simulator cannot fill anything while the engine is down, so paper books keep theirs.)
        """
        if self.started and not self.gateway.is_simulated:
            try:
                cancelled = await self.oms.cancel_entries(reason="shutdown")
                if cancelled:
                    log.warning(
                        "cancelled %d resting entry orders on shutdown", cancelled, extra={"book": self.name}
                    )
            except BrokerError as exc:
                self._notify(
                    Severity.ERROR,
                    "SHUTDOWN_CANCEL_FAILED",
                    f"could not cancel resting entry orders on shutdown: {exc}",
                )
        self._persist(self._clock.now(), force=True)
        await self.adapter.close()

    def _persist(self, now: datetime, force: bool = False) -> None:
        if self._state_dirty or force:
            self._store.set_state(f"breakers:{self.name}", self.breakers.to_state(), now)
            self._store.set_state(f"cooldowns:{self.name}", self.risk.cooldowns.to_state(), now)
            self._state_dirty = False
        self._persist_venue(now)

    def _persist_venue(self, now: datetime) -> None:
        if self._persist_venue_state and isinstance(self.adapter, PaperBroker) and self.adapter.dirty:
            self._store.set_state(f"venue:{self.name}", self.adapter.to_state(), now)
            self.adapter.dirty = False

    # ------------------------------------------------------------------
    # market data
    # ------------------------------------------------------------------

    async def on_quote(self, quote: Quote) -> None:
        adapter = self.adapter
        if isinstance(adapter, QuoteDriven) and adapter.on_quote(quote):
            if self._persist_venue_state:
                # Fills and the simulated venue's own state commit together, so a crash
                # can never leave the books and the venue disagreeing about a fill.
                with self._store.transaction():
                    await self._poll()
                    self._persist_venue(self._clock.now())
            else:
                await self._poll()
        self.ledger.mark(quote)
        now = self._clock.now()
        if self.ledger.positions or self._day_end is None or now >= self._day_end:
            self._check_breakers(now)
        await self._act()

    async def _poll(self) -> None:
        try:
            await self.oms.poll_activity()
        except BrokerError as exc:
            log.warning("activity poll failed: %s", exc, extra={"book": self.name})
        self._last_poll = self._clock.now()

    # ------------------------------------------------------------------
    # intents
    # ------------------------------------------------------------------

    async def on_intent(self, intent: TradeIntent) -> RiskDecision | None:
        """Run one strategy proposal through the gatekeeper and, if approved, the order manager."""
        profile = self.profiles.get(intent.strategy_id)
        if profile is None:
            raise ValueError(f"strategy {intent.strategy_id} does not belong to book {self.name}")
        self.counters["intents"] += 1
        # The primary key (book, intent id) makes a replayed bar or a re-emitted signal a no-op.
        if not self._store.record_intent(self.name, intent):
            self.counters["duplicates"] += 1
            log.info("duplicate intent ignored", extra=self._ctx(intent))
            return None
        self._journal.append("INTENT", {"book": self.name, "intent": intent})
        decision = self.risk.evaluate(intent, profile)
        self._journal.append("DECISION", decision)
        self._store.record_decision(decision, intent.intent_type.value)
        if not decision.approved:
            self.counters["rejected"] += 1
            log.info("intent rejected: %s", decision.reject_code, extra=self._ctx(intent))
            if decision.reject_code == RISK_ENGINE_ERROR:
                self._notify(
                    Severity.CRITICAL,
                    RISK_ENGINE_ERROR,
                    f"{intent.strategy_id} {intent.intent_type.value} {intent.symbol} was refused because "
                    f"the risk checks failed to run ({decision.reason}); positions keep their venue stops",
                    strategy_id=intent.strategy_id,
                    symbol=intent.symbol,
                )
            elif decision.reject_code == SLIPPAGE_TOO_HIGH:
                filters = self._config.risk.filters
                self._notify(
                    Severity.WARNING,
                    "SLIPPAGE_FILTER",
                    f"{intent.strategy_id}: entries are being refused, its recent fills slipped more than "
                    f"{filters.max_slippage_pips:g} pips on average; this lifts by itself once those fills "
                    f"are older than {filters.slippage_lookback_hours:g} h",
                    strategy_id=intent.strategy_id,
                )
            if intent.intent_type is IntentType.ENTRY and self._config.alerts.rejections:
                self._notify(
                    Severity.INFO,
                    "ENTRY_REJECTED",
                    f"{intent.strategy_id} {intent.side.value} {intent.symbol}: {decision.reject_code} "
                    f"({decision.reason})",
                    intent_id=intent.intent_id,
                    correlation_id=intent.correlation_id,
                    strategy_id=intent.strategy_id,
                    symbol=intent.symbol,
                )
            return decision
        self.counters["approved"] += 1
        log.info(
            "intent approved: %s %s qty %s",
            intent.intent_type.value,
            decision.action.value,
            decision.approved_qty,
            extra=self._ctx(intent),
        )
        if intent.intent_type is IntentType.ENTRY:
            order = await self.oms.submit_entry(intent, decision)
            if order is not None:
                self.risk.record_entry(intent)
        elif intent.intent_type in (IntentType.EXIT, IntentType.REDUCE):
            await self.oms.submit_exit(intent, decision)
        else:
            await self.oms.modify_protection(intent, decision)
        await self._act()
        self._persist(self._clock.now())
        return decision

    def _ctx(self, intent: TradeIntent) -> dict[str, Any]:
        return {
            "book": self.name,
            "intent_id": intent.intent_id,
            "correlation_id": intent.correlation_id,
            "strategy_id": intent.strategy_id,
            "symbol": intent.symbol,
        }

    # ------------------------------------------------------------------
    # breakers and halts
    # ------------------------------------------------------------------

    def _check_breakers(self, now: datetime) -> None:
        equity = float(self.ledger.equity())
        open_pnl = {sid: float(self.ledger.strategy_open_pnl(sid)) for sid in self.profiles}
        buckets = {sid: equity * profile.capital_weight for sid, profile in self.profiles.items()}
        for event in self.breakers.on_equity(equity, now, open_pnl, buckets):
            self._on_breaker(event)
        self._day_end = self._calendar.next_rollover(now)

    def _on_breaker(self, event: BreakerEvent) -> None:
        self._state_dirty = True
        self._journal.append("HALT" if event.kind != "DAY_ROLLOVER" else "EOD", event)
        if event.kind == "DAY_ROLLOVER":
            self._end_of_day(event)
            return
        self._notify(event.severity, event.kind, event.message, strategy_id=event.strategy_id or "")
        if event.flatten:
            self._flatten_reason = event.kind.lower()

    def _end_of_day(self, event: BreakerEvent) -> None:
        if not self._config.alerts.eod_summary:
            return
        detail = event.detail
        lines = [
            f"{self.name}: day pnl {detail.get('day_pnl', 0.0):+.2f}, equity {detail.get('day_end_equity', 0.0):.2f}, "
            f"drawdown {self.breakers.drawdown_pct(detail.get('day_end_equity', 0.0)):.2f}%, "
            f"open positions {len(self.ledger.open_positions())}"
        ]
        for sid in sorted(self.profiles):
            lines.append(f"{sid}: health {self._health.state(sid).value}")
        active = [h.key for h in self._halts.applicable(self.name)]
        if active:
            lines.append("halts: " + ", ".join(sorted(active)))
        self._notify(
            Severity.INFO, "EOD_SUMMARY", " | ".join(lines), **{k: round(v, 2) for k, v in detail.items()}
        )

    def request_flatten(self, reason: str, strategy_id: str | None = None) -> None:
        """Ask for positions to be closed at the next safe point of the pipeline."""
        if strategy_id is None:
            self._flatten_reason = reason
        else:
            self._flatten_strategies[strategy_id] = reason

    async def _act(self) -> None:
        """Carry out actions that synchronous callbacks could only request."""
        if self._flatten_reason is not None:
            reason, self._flatten_reason = self._flatten_reason, None
            self._flatten_strategies.clear()
            await self.flatten(reason)
        while self._flatten_strategies:
            strategy_id, reason = self._flatten_strategies.popitem()
            await self.flatten(reason, strategy_id=strategy_id)

    async def flatten(self, reason: str, *, strategy_id: str | None = None) -> bool:
        self._journal.append(
            "KILL_SWITCH",
            {"book": self.name, "action": "flatten", "reason": reason, "strategy_id": strategy_id},
        )
        try:
            ok = await self.oms.flatten_all(reason, strategy_id=strategy_id)
        except BrokerError as exc:
            self._notify(Severity.CRITICAL, "FLATTEN_FAILED", f"could not flatten ({reason}): {exc}")
            return False
        if not ok:
            self._notify(
                Severity.CRITICAL, "FLATTEN_INCOMPLETE", f"some positions could not be closed ({reason})"
            )
        return ok

    async def _enforce_halts(self) -> None:
        """Make the venue reflect the halts: no resting entries, and flat when required."""
        level = self._halts.level(self.name)
        if level >= HaltLevel.FLATTEN_AND_HALT:
            # Positions already being closed, or whose close failed (the order manager
            # retries those with back-off), need nothing more from here.
            stuck = set(self.oms.unprotected)
            closable = [
                p
                for p in self.ledger.open_positions()
                if (p.strategy_id, p.symbol) not in stuck
                and not any(o.role is OrderRole.FLATTEN for o in self.oms.orders_for(p.strategy_id, p.symbol))
            ]
            entries = any(o.role is OrderRole.ENTRY for o in self.oms.open_orders())
            if closable or entries:
                await self.flatten("flatten_and_halt")
            return
        for order in self.oms.open_orders():
            if order.role is OrderRole.ENTRY and self._halts.blocking(
                self.name, order.strategy_id, order.symbol
            ):
                await self.oms.cancel_order(order.order_id, "halt")

    # ------------------------------------------------------------------
    # timers
    # ------------------------------------------------------------------

    async def on_timer(self) -> None:
        """Periodic duties: collect fills, clean up, enforce halts, reconcile, snapshot."""
        now = self._clock.now()
        cfg = self._config
        try:
            due = (
                self._last_poll is None
                or (now - self._last_poll).total_seconds() >= cfg.execution.fills_poll_interval_s
            )
            if due and not self.gateway.is_simulated:
                await self._poll()
            await self.oms.housekeeping()
            await self._enforce_halts()
        except BrokerError as exc:
            log.warning("housekeeping interrupted: %s", exc, extra={"book": self.name})
        self._check_breakers(now)
        await self._weekend_flatten(now)
        await self._act()
        if (
            self._last_recon is None
            or (now - self._last_recon).total_seconds() >= cfg.reconciliation.interval_s
        ):
            await self.reconcile()
        if (
            self._last_snapshot is None
            or (now - self._last_snapshot).total_seconds() >= cfg.persistence.equity_snapshot_s
        ):
            self.snapshot(now)
        self._persist(now)

    async def _weekend_flatten(self, now: datetime) -> None:
        minutes = self._book_cfg.weekend_flatten_min
        if minutes is None or not self.ledger.positions:
            return
        left = self._calendar.minutes_to_week_close(now)
        if left is None or left > minutes:
            return
        close = self._calendar.week_close_after(now)
        if self._weekend_flattened == close:
            return
        self._weekend_flattened = close
        self._notify(
            Severity.WARNING,
            "WEEKEND_FLATTEN",
            f"closing all positions {left:.0f} min before the weekly close",
        )
        await self.flatten("weekend_flatten")

    async def reconcile(self) -> ReconcileReport:
        report = await self.reconciler.run()
        self._last_recon = self._clock.now()
        return report

    def snapshot(self, now: datetime) -> None:
        exposure = self.risk.exposure()
        self._store.record_equity(
            self.name,
            now,
            equity=self.ledger.equity(),
            cash=self.ledger.cash,
            unrealized=self.ledger.unrealized(),
            gross=exposure.gross,
            net=exposure.net,
            open_positions=len(self.ledger.open_positions()),
        )
        self._last_snapshot = now

    # ------------------------------------------------------------------
    # hot reload and status
    # ------------------------------------------------------------------

    def update_policy(
        self, config: AppConfig, profiles: Mapping[str, StrategyProfile], policy_version: str
    ) -> None:
        self._config = config
        self.profiles = dict(profiles)
        self.risk.update_policy(config.risk, config.rollout, policy_version)
        self.breakers.update_config(config.risk.breakers, config.rollout.guarded)
        self.reconciler.update_config(config.reconciliation)

    def status(self) -> dict[str, Any]:
        equity = self.ledger.equity()
        return {
            "book": self.name,
            "mode": self.mode.value,
            "venue": self.gateway.name,
            "venue_healthy": self.gateway.healthy,
            "equity": equity,
            "cash": self.ledger.cash,
            "unrealized": self.ledger.unrealized(),
            "day_pnl": round(self.breakers.daily_pnl(float(equity)), 2),
            "drawdown_pct": round(self.breakers.drawdown_pct(float(equity)), 3),
            "halt_level": self._halts.level(self.name).name,
            "positions": [
                {
                    "strategy_id": p.strategy_id,
                    "symbol": p.symbol,
                    "qty": p.qty,
                    "avg_price": p.avg_price,
                    "stop_loss": p.stop_loss,
                    "take_profit": p.take_profit,
                    "unrealized_pnl": p.unrealized_pnl,
                }
                for p in self.ledger.open_positions()
            ],
            "open_orders": [
                {
                    "order_id": o.order_id,
                    "strategy_id": o.strategy_id,
                    "symbol": o.symbol,
                    "role": o.role.value,
                    "side": o.side.value,
                    "qty": o.qty,
                    "status": o.status.value,
                }
                for o in self.oms.open_orders()
            ],
            "unprotected": [list(k) for k in self.oms.unprotected],
            "counters": dict(self.counters),
            "reconciliation": self.reconciler.status(),
            "strategies": {
                sid: {
                    "stage": p.stage.value,
                    "enabled": p.enabled,
                    "health": self._health.state(sid).value,
                    **self.breakers.strategy_stats(sid),
                }
                for sid, p in sorted(self.profiles.items())
            },
        }

    @property
    def is_flat(self) -> bool:
        return not self.ledger.positions and not self.oms.open_orders() and self.ledger.unrealized() == ZERO
