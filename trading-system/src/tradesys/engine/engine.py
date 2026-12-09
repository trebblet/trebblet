"""The trading engine: one deterministic pipeline from market data to orders.

    feed item -> integrity guard -> market state -> bar aggregation -> regimes
              -> strategies (intents only) -> book (risk gate -> order manager -> venue)

Everything that mutates trading state runs through this object, one call at a
time, in arrival order.  It never reads the wall clock or a socket itself: time
comes from the injected clock and data from whoever drives it, which is what
lets the live runner, the replay tool and the backtester share every line of
strategy, regime, risk and execution logic.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any

from tradesys.config.loader import ReloadPlan, config_hash, plan_reload
from tradesys.config.schema import AppConfig, StrategyConfig
from tradesys.core.clock import Clock
from tradesys.core.decimal_util import ZERO
from tradesys.core.errors import ConfigError
from tradesys.core.instruments import FxRates
from tradesys.core.types import (
    Bar,
    Halt,
    HaltClear,
    HaltLevel,
    HaltScope,
    IntentType,
    MarketEvent,
    Quote,
    Regime,
    RegimeState,
    Severity,
    Timeframe,
    TradeIntent,
)
from tradesys.data.aggregator import BarAggregator
from tradesys.data.feed import FeedStatus
from tradesys.data.guard import DataIntegrityGuard, Verdict
from tradesys.data.market_state import MarketState
from tradesys.data.sessions import NewsCalendar, TradingCalendar
from tradesys.engine.book import Book
from tradesys.engine.venues import (
    AdapterFactory,
    VenueContext,
    check_distinct_accounts,
    default_adapter_factory,
)
from tradesys.execution.broker.paper import PaperBroker
from tradesys.execution.oms import ORPHAN_STRATEGY, JournalLike, unprotected_key
from tradesys.execution.rate_limit import Sleep
from tradesys.ops.alerts import Alert, Notifier
from tradesys.persistence.store import Store
from tradesys.regime.classifier import RegimeClassifier
from tradesys.risk.breakers import drawdown_key, strategy_key
from tradesys.risk.correlation import CorrelationTracker
from tradesys.risk.engine import StrategyProfile
from tradesys.risk.halts import HaltRegistry
from tradesys.risk.health import HealthTransition, StrategyHealthMonitor
from tradesys.strategies.base import PositionView, Strategy, StrategyContext
from tradesys.strategies.registry import check_history, create_strategy, parse_params

log = logging.getLogger("tradesys.engine")

KILL_KEY = "kill_switch"
FEED_LINK_KEY = "feed_link"
NEWS_KEY = "news_calendar"


def feed_key(symbol: str) -> str:
    return f"feed:{symbol}"


def gap_key(symbol: str) -> str:
    return f"gap:{symbol}"


def strategy_error_key(strategy_id: str) -> str:
    return f"strategy_error:{strategy_id}"


def manual_key(scope: HaltScope, target: str) -> str:
    return f"manual:{scope.value.lower()}:{target or 'all'}"


def build_profile(cfg: StrategyConfig, strategy: Strategy) -> StrategyProfile:
    return StrategyProfile(
        strategy_id=cfg.id,
        book=cfg.mode.value,
        mode=cfg.mode,
        stage=cfg.stage,
        timeframe=cfg.timeframe,
        regime_timeframe=cfg.regime_timeframe or cfg.timeframe,
        capital_weight=cfg.capital_weight,
        symbol_weights=dict(cfg.symbols),
        risk_per_trade_pct=cfg.risk_per_trade_pct,
        max_positions=cfg.max_positions,
        allowed_regimes=strategy.allowed_regimes,
        allowed_sessions=strategy.allowed_sessions,
        cooldown=cfg.cooldown,
        enabled=cfg.enabled,
    )


class TradingEngine:
    def __init__(
        self,
        config: AppConfig,
        *,
        clock: Clock,
        store: Store,
        journal: JournalLike,
        notifier: Notifier,
        adapter_factory: AdapterFactory = default_adapter_factory,
        sleep: Sleep = asyncio.sleep,
        rate_limited: bool = True,
        persist_venue: bool = True,
        env: Mapping[str, str] | None = None,
    ) -> None:
        self.config = config
        self.clock = clock
        self.store = store
        self._journal = journal
        self._notifier = notifier
        self.policy_version = config_hash(config)
        env = os.environ if env is None else env
        check_distinct_accounts(config, env)

        self.instruments = config.instrument_map()
        self.symbols = tuple(sorted(self.instruments))
        self.fx = FxRates(config.system.account_currency, self.instruments, config.system.static_fx_rates)
        self.calendar = TradingCalendar(
            config.sessions, config.system.rollover, NewsCalendar.load(config.news)
        )
        self.market = MarketState(self.instruments, self.fx, config.data.history_bars)
        self.guard = DataIntegrityGuard(
            config.data.guard, self.instruments, clock, self.calendar, config.data.base_timeframe
        )
        self.aggregator = BarAggregator(config.data.base_timeframe, config.data.timeframes, self.calendar)
        self.halts = HaltRegistry(clock)
        self.halts.subscribe(self._on_halt_change)
        costs = {i.symbol: i.sim for i in config.instruments}
        self.health = StrategyHealthMonitor(
            config.risk.health, clock, lambda symbol: costs[symbol].slippage_pips if symbol in costs else 0.0
        )
        self.correlation = CorrelationTracker(config.risk.correlation, self.instruments)
        self._currencies = {
            symbol: frozenset({inst.quote_ccy} | ({inst.base_ccy} if inst.base_is_currency else set()))
            for symbol, inst in self.instruments.items()
        }

        # Strategies only ever produce intents; everything they need to know about
        # the world reaches them through the context built in ``_run_strategy``.
        self.strategies: dict[str, Strategy] = {}
        self.profiles: dict[str, StrategyProfile] = {}
        for cfg in sorted(config.enabled_strategies(), key=lambda s: s.id):
            strategy = create_strategy(cfg)
            check_history(strategy, config.data.history_bars)
            self.strategies[cfg.id] = strategy
            self.profiles[cfg.id] = build_profile(cfg, strategy)
        self._routes: dict[tuple[str, Timeframe], list[Strategy]] = {}
        self._classifiers: dict[tuple[str, Timeframe], RegimeClassifier] = {}
        for sid, strategy in self.strategies.items():
            regime_tf = self.profiles[sid].regime_timeframe
            for symbol in strategy.symbols:
                self._routes.setdefault((symbol, strategy.timeframe), []).append(strategy)
                if (symbol, regime_tf) not in self._classifiers:
                    self._classifiers[(symbol, regime_tf)] = RegimeClassifier(
                        symbol, regime_tf, config.regime, self.instruments[symbol]
                    )

        ctx = VenueContext(config, self.instruments, self.fx, clock, self.calendar, env)
        self.books: dict[str, Book] = {}
        for mode in config.active_modes():
            book_cfg = config.books.get(mode)
            if book_cfg is None:
                raise ConfigError(f"no book is configured for {mode.value} strategies")
            name = mode.value
            adapter = adapter_factory(name, book_cfg, ctx)
            self.books[name] = Book(
                name=name,
                mode=mode,
                config=config,
                book_cfg=book_cfg,
                adapter=adapter,
                clock=clock,
                store=store,
                journal=journal,
                halts=self.halts,
                health=self.health,
                correlation=self.correlation,
                market=self.market,
                calendar=self.calendar,
                instruments=self.instruments,
                notifier=notifier,
                profiles={sid: p for sid, p in self.profiles.items() if p.book == name},
                policy_version=self.policy_version,
                starting_cash=adapter.cash if isinstance(adapter, PaperBroker) else ZERO,
                sleep=sleep,
                rate_limited=rate_limited,
                persist_venue=persist_venue,
            )

        self.started_at = clock.now()
        self.running = False
        self._faulted: dict[str, str] = {}
        self._fresh_since: dict[str, datetime] = {}
        self._gap_recovery: dict[str, int] = {}
        self._news_alert_day: Any = None
        self._trades_persisted = -1
        self.last_bar_ts: dict[str, datetime] = {}
        self.counters: Counter[str] = Counter()

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------

    def _notify(self, severity: Severity, code: str, message: str, **context: Any) -> None:
        self._notifier.notify(Alert(self.clock.now(), severity, code, message, context))

    def alert(self, severity: Severity, code: str, message: str, **context: Any) -> None:
        """Raise an alert on the engine's notifier (used by the runner around the core)."""
        self._notify(severity, code, message, **context)

    def record(self, type_: str, payload: Any) -> None:
        """Append one record to the audit journal."""
        self._journal.append(type_, payload)

    def _on_halt_change(self, halt: Halt, active: bool) -> None:
        """Every safe-mode change is journalled and persisted the moment it happens."""
        self._journal.append("HALT", {"active": active, "halt": halt})
        self.store.set_state("halts", self.halts.to_state(), self.clock.now())
        log.warning(
            "halt %s: %s %s [%s] %s",
            "raised" if active else "cleared",
            halt.level.name,
            halt.key,
            halt.scope.value + (f":{halt.target}" if halt.target else ""),
            halt.reason,
        )

    def book_of(self, strategy_id: str) -> Book | None:
        profile = self.profiles.get(strategy_id)
        return self.books.get(profile.book) if profile is not None else None

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Restore state, reconnect every book and reconcile before any data flows."""
        now = self.clock.now()
        self.started_at = now
        self._journal.append(
            "ENGINE_START",
            {
                "system": self.config.system.name,
                "policy_version": self.policy_version,
                "books": sorted(self.books),
                "strategies": {sid: p.mode.value for sid, p in sorted(self.profiles.items())},
            },
        )
        halts = self.store.get_state("halts")
        if halts:
            # Condition halts are re-established by their owners if the condition still holds.
            self.halts.load_state([h for h in halts if h.get("clear") != HaltClear.CONDITION.value])
        health = self.store.get_state("health")
        if health:
            self.health.load_state(health)
        for book in self.books.values():
            await book.start()
        for book in self.books.values():
            for pos in book.ledger.open_positions():
                if pos.strategy_id not in self.strategies and pos.strategy_id != ORPHAN_STRATEGY:
                    self._notify(
                        Severity.WARNING,
                        "UNMANAGED_POSITION",
                        f"{pos.symbol} {pos.qty} belongs to {pos.strategy_id}, which is not running; "
                        "it is protected by its stop only",
                        book=book.name,
                        strategy_id=pos.strategy_id,
                        symbol=pos.symbol,
                    )
        self.running = True
        self._persist(now)
        self._apply_kill_flag()
        level = self.halts.level()
        self._notify(
            Severity.INFO if level is HaltLevel.NONE else Severity.WARNING,
            "ENGINE_STARTED",
            f"{self.config.system.name} started: books {', '.join(sorted(self.books))}; "
            f"{len(self.strategies)} strategies; safe mode {level.name}",
            policy_version=self.policy_version,
        )

    async def shutdown(self, reason: str = "shutdown") -> None:
        """Stop cleanly.  Positions keep their protective orders at the venue."""
        if not self.running:
            return
        self.running = False
        now = self.clock.now()
        self._persist(now, force=True)
        for book in self.books.values():
            await book.stop()
        self._journal.append("ENGINE_STOP", {"reason": reason})
        self._notify(Severity.WARNING, "ENGINE_STOPPED", f"{self.config.system.name} stopped: {reason}")

    def _persist(self, now: datetime, force: bool = False) -> None:
        trades = sum(book.counters["trades"] for book in self.books.values())
        if force or trades != self._trades_persisted:
            self.store.set_state("health", self.health.to_state(), now)
            self._trades_persisted = trades

    # ------------------------------------------------------------------
    # market data
    # ------------------------------------------------------------------

    async def process_quote(self, quote: Quote) -> bool:
        """Validate and apply one top-of-book update.  Returns False when it was rejected."""
        result = self.guard.check_quote(quote)
        if not result.accepted:
            self.counters["quotes_rejected"] += 1
            return False
        self.counters["quotes"] += 1
        self.market.on_quote(quote, self.clock.now())
        for book in self.books.values():
            await book.on_quote(quote)
        return True

    async def process_bar(self, bar: Bar, *, source: str = "", warmup: bool = False) -> bool:
        """Validate one base-timeframe bar and run everything that depends on its close."""
        if bar.timeframe is not self.config.data.base_timeframe:
            self.counters["bars_rejected"] += 1
            return False
        result = self.guard.check_bar(bar, historical=warmup)
        if not result.accepted:
            self.counters["bars_rejected"] += 1
            if not warmup and result.reason not in ("DUPLICATE_BAR", "STALE_FORMING_BAR"):
                log.warning("bar rejected: %s %s %s", bar.symbol, result.reason, result.detail)
            return False
        if not bar.is_closed:
            return True  # forming bars are validated but never acted on: no repainting
        late = result.verdict is Verdict.ACCEPT_LATE
        self.counters["bars_warmup" if warmup else "bars"] += 1
        if late:
            self.counters["bars_late"] += 1
        self._track_gap(bar.symbol, result.gap_bars, warmup)

        received = self.clock.now()
        self.last_bar_ts[bar.symbol] = bar.close_ts
        bars = [bar, *self.aggregator.on_base_bar(bar)]
        # Update every timeframe first: a strategy deciding on the 5-minute close must
        # see the hourly regime that the very same close has just completed.
        for item in bars:
            self.market.on_bar(item)
            self.correlation.on_bar(item)
            self._update_regime(item, warmup)
        await self._dispatch(bars, received, late, warmup, source)
        return True

    async def warmup(self, bars: Iterable[Bar]) -> int:
        """Prime indicators, regimes and correlations from history.  Produces no intents."""
        count = 0
        for bar in bars:
            if await self.process_bar(bar, source="history", warmup=True):
                count += 1
        self._journal.append("WARMUP", {"bars": count, "last": dict(sorted(self.last_bar_ts.items()))})
        return count

    def _track_gap(self, symbol: str, gap_bars: int, warmup: bool) -> None:
        guard = self.config.data.guard
        if gap_bars > guard.max_gap_bars:
            # Higher-timeframe buckets and indicators now have a hole in them.
            self.aggregator.reset(symbol)
            if warmup or guard.gap_recovery_bars == 0:
                return
            self._gap_recovery[symbol] = guard.gap_recovery_bars
            if self.halts.set(
                gap_key(symbol),
                HaltLevel.HALT_NEW_ENTRIES,
                HaltScope.SYMBOL,
                symbol,
                f"{gap_bars} bars missing; waiting for {guard.gap_recovery_bars} clean bars",
                HaltClear.CONDITION,
                source="engine",
            ):
                self._notify(
                    Severity.WARNING,
                    "DATA_GAP",
                    f"{symbol}: {gap_bars} bars missing from the feed",
                    symbol=symbol,
                )
            return
        remaining = self._gap_recovery.get(symbol)
        if remaining is None:
            return
        if gap_bars:
            self._gap_recovery[symbol] = guard.gap_recovery_bars
        elif remaining <= 1:
            del self._gap_recovery[symbol]
            self.halts.clear(gap_key(symbol))
        else:
            self._gap_recovery[symbol] = remaining - 1

    def _update_regime(self, bar: Bar, warmup: bool) -> None:
        classifier = self._classifiers.get((bar.symbol, bar.timeframe))
        if classifier is None:
            return
        blackout = self.calendar.news.blackout(bar.close_ts, self._currencies[bar.symbol]) is not None
        previous = self.market.regime(bar.symbol, bar.timeframe)
        state = classifier.update(bar, None if warmup else self.market.quote(bar.symbol), blackout)
        self.market.set_regime(state)
        if not warmup and (previous is None or previous.regime is not state.regime):
            self._journal.append("REGIME", state)
            log.info(
                "regime %s %s: %s (%s)",
                bar.symbol,
                bar.timeframe.value,
                state.regime.value,
                state.reason,
                extra={"symbol": bar.symbol},
            )

    # ------------------------------------------------------------------
    # strategies
    # ------------------------------------------------------------------

    async def _dispatch(
        self, bars: list[Bar], received: datetime, late: bool, warmup: bool, source: str
    ) -> None:
        now = self.clock.now()
        sessions = self.calendar.active_sessions(now)
        intents: list[TradeIntent] = []
        for bar in bars:
            strategies = self._routes.get((bar.symbol, bar.timeframe))
            if not strategies:
                continue
            event = MarketEvent.from_bar(bar, received, source, late or warmup)
            for strategy in strategies:
                if strategy.strategy_id not in self._faulted:
                    intents.extend(self._run_strategy(strategy, event, bar, now, sessions, warmup))
        if warmup or not intents:
            return
        # Risk-reducing intents first: an exit frees capacity that an entry on the same
        # bar may need, never the other way round.  The sort is stable.
        intents.sort(key=lambda i: i.intent_type is IntentType.ENTRY)
        for intent in intents:
            self.counters["intents"] += 1
            if late and intent.intent_type is IntentType.ENTRY:
                self.counters["late_entries_dropped"] += 1
                continue
            book = self.books[self.profiles[intent.strategy_id].book]
            await book.on_intent(intent)

    def _run_strategy(
        self,
        strategy: Strategy,
        event: MarketEvent,
        bar: Bar,
        now: datetime,
        sessions: frozenset[str],
        warmup: bool,
    ) -> list[TradeIntent]:
        sid = strategy.strategy_id
        symbol = bar.symbol
        profile = self.profiles[sid]
        book = self.books[profile.book]
        pos = book.ledger.position(sid, symbol)
        view = (
            None
            if pos is None
            else PositionView(
                qty=float(pos.qty),
                avg_price=float(pos.avg_price),
                stop_loss=None if pos.stop_loss is None else float(pos.stop_loss),
                take_profit=None if pos.take_profit is None else float(pos.take_profit),
                opened_ts=pos.opened_ts,
                unrealized_pnl=float(pos.unrealized_pnl),
                initial_risk=float(pos.initial_risk),
            )
        )
        ctx = StrategyContext(
            now=now,
            instrument=self.instruments[symbol],
            bars=self.market.series(symbol, bar.timeframe),
            position=view,
            has_working_entry=book.oms.has_working_entry(sid, symbol),
            quote=self.market.quote(symbol),
            sessions=sessions,
            calendar=self.calendar,
            is_warmup=warmup,
            history=partial(self.market.series_or_none, symbol),
            last_entry_ts=book.oms.last_entry_ts(sid, symbol),
        )
        regime = self.market.regime(symbol, profile.regime_timeframe) or RegimeState(
            symbol, profile.regime_timeframe, bar.close_ts, Regime.UNKNOWN, reason="no regime yet"
        )
        try:
            intents = strategy.on_market_event(event, regime, ctx)
        except Exception as exc:
            self._strategy_fault(sid, f"{type(exc).__name__}: {exc}")
            log.exception("strategy %s raised", sid, extra={"strategy_id": sid, "symbol": symbol})
            return []
        for intent in intents:
            if intent.strategy_id != sid or intent.symbol != symbol:
                self._strategy_fault(sid, f"emitted an intent for {intent.strategy_id}/{intent.symbol}")
                return []
        return intents

    def _strategy_fault(self, strategy_id: str, detail: str) -> None:
        """A strategy that misbehaves loses its voice; its positions keep their stops."""
        self._faulted[strategy_id] = detail
        self.counters["strategy_errors"] += 1
        self.halts.set(
            strategy_error_key(strategy_id),
            HaltLevel.HALT_NEW_ENTRIES,
            HaltScope.STRATEGY,
            strategy_id,
            f"strategy code failed: {detail}",
            HaltClear.MANUAL,
            source="engine",
        )
        self._notify(
            Severity.CRITICAL,
            "STRATEGY_FAULT",
            f"{strategy_id} was switched off after an internal error ({detail}); its open positions "
            "remain protected by their stops",
            strategy_id=strategy_id,
        )

    # ------------------------------------------------------------------
    # timers
    # ------------------------------------------------------------------

    async def on_timer(self) -> None:
        """Periodic duties.  The runner calls this about once a second; a replay per bar."""
        now = self.clock.now()
        self._check_feeds(now)
        self._check_news(now)
        for transition in self.health.tick():
            self._on_health_transition(transition)
        for book in self.books.values():
            await book.on_timer()
        self._persist(now)

    def on_feed_status(self, status: FeedStatus) -> None:
        if status.connected:
            if self.halts.clear(FEED_LINK_KEY) is not None:
                self._notify(
                    Severity.INFO, "FEED_RECONNECTED", f"{status.source}: {status.detail or 'connected'}"
                )
            return
        if self.halts.set(
            FEED_LINK_KEY,
            HaltLevel.HALT_NEW_ENTRIES,
            HaltScope.GLOBAL,
            "",
            f"market data feed {status.source} is disconnected: {status.detail}",
            HaltClear.CONDITION,
            source="engine",
        ):
            self._notify(Severity.ERROR, "FEED_DISCONNECTED", f"{status.source}: {status.detail}")

    def _check_feeds(self, now: datetime) -> None:
        """Never trade blind: a symbol without fresh quotes may not open new risk."""
        if not self.calendar.is_market_open(now):
            return
        guard = self.config.data.guard
        for symbol in self.symbols:
            key = feed_key(symbol)
            received = self.market.quote_received.get(symbol, self.started_at)
            age = (now - received).total_seconds()
            if age > guard.stale_feed_halt_s:
                self._fresh_since.pop(symbol, None)
                if self.halts.set(
                    key,
                    HaltLevel.HALT_NEW_ENTRIES,
                    HaltScope.SYMBOL,
                    symbol,
                    f"no valid quote for {age:.0f}s",
                    HaltClear.CONDITION,
                    source="engine",
                ):
                    self._notify(
                        Severity.ERROR,
                        "FEED_STALE",
                        f"{symbol}: no valid quote for {age:.0f}s",
                        symbol=symbol,
                    )
            elif self.halts.is_set(key):
                since = self._fresh_since.setdefault(symbol, now)
                if (now - since).total_seconds() >= guard.feed_recovery_s:
                    del self._fresh_since[symbol]
                    self.halts.clear(key)
                    self._notify(
                        Severity.INFO, "FEED_RECOVERED", f"{symbol}: quotes are flowing again", symbol=symbol
                    )

    def feed_age_s(self, now: datetime | None = None) -> float | None:
        """Age of the most recent valid quote on any symbol (None while the market is closed)."""
        now = now or self.clock.now()
        if not self.calendar.is_market_open(now):
            return None
        latest = max(self.market.quote_received.values(), default=self.started_at)
        return max((now - latest).total_seconds(), 0.0)

    def _check_news(self, now: datetime) -> None:
        policy = self.config.news.stale_policy
        stale = self.calendar.news.is_stale(now)
        if not stale or policy == "ignore":
            self.halts.clear(NEWS_KEY)
            return
        if policy == "halt_entries":
            if self.halts.set(
                NEWS_KEY,
                HaltLevel.HALT_NEW_ENTRIES,
                HaltScope.GLOBAL,
                "",
                "the news calendar no longer covers the current date",
                HaltClear.CONDITION,
                source="engine",
            ):
                self._notify(
                    Severity.ERROR, "NEWS_CALENDAR_STALE", "entries halted until the calendar is renewed"
                )
            return
        day = self.calendar.trading_day(now)
        if day != self._news_alert_day:
            self._news_alert_day = day
            self._notify(
                Severity.WARNING,
                "NEWS_CALENDAR_STALE",
                "the news calendar no longer covers the current date; news blackouts are not being applied",
            )

    def _on_health_transition(self, transition: HealthTransition) -> None:
        self._journal.append("HEALTH", transition)
        self._notify(
            Severity.WARNING,
            "STRATEGY_HEALTH",
            f"{transition.strategy_id}: {transition.old.value} -> {transition.new.value} "
            f"({'; '.join(transition.reasons)})",
            strategy_id=transition.strategy_id,
        )

    # ------------------------------------------------------------------
    # operator controls (kill switch, halts, resume, reload)
    # ------------------------------------------------------------------

    def kill(self, reason: str, *, flatten: bool, source: str) -> bool:
        """Engage the kill switch.  Synchronous: takes effect before the next intent.

        Resting entries are cancelled (and positions closed when ``flatten``) by the
        next timer pass, which callers should trigger immediately.
        """
        level = HaltLevel.FLATTEN_AND_HALT if flatten else HaltLevel.EMERGENCY_HALT
        changed = self.halts.set(
            KILL_KEY, level, HaltScope.GLOBAL, "", reason, HaltClear.MANUAL, source=source
        )
        self._journal.append(
            "KILL_SWITCH",
            {"action": "engage", "flatten": flatten, "reason": reason, "source": source, "changed": changed},
        )
        if changed:
            self._notify(
                Severity.CRITICAL,
                "KILL_SWITCH",
                f"kill switch engaged via {source}: {reason} "
                f"({'flatten everything and halt' if flatten else 'halt, positions kept with their stops'})",
            )
        return changed

    def _apply_kill_flag(self) -> None:
        flag = self.config.risk.kill_switch
        if flag != "off":
            self.kill(
                "risk.kill_switch is set in the configuration", flatten=flag == "flatten", source="config"
            )

    def halt(
        self,
        *,
        scope: HaltScope,
        target: str,
        reason: str,
        source: str,
        level: HaltLevel = HaltLevel.HALT_NEW_ENTRIES,
    ) -> str:
        """Operator halt of the whole system, a book, a strategy or a symbol."""
        if scope is HaltScope.BOOK and target not in self.books:
            raise ValueError(f"unknown book {target!r}")
        if scope is HaltScope.STRATEGY and target not in self.strategies:
            raise ValueError(f"unknown strategy {target!r}")
        if scope is HaltScope.SYMBOL and target not in self.instruments:
            raise ValueError(f"unknown symbol {target!r}")
        key = manual_key(scope, target)
        if self.halts.set(key, level, scope, target, reason, HaltClear.MANUAL, source=source):
            self._journal.append(
                "KILL_SWITCH",
                {"action": "halt", "key": key, "level": level.name, "reason": reason, "source": source},
            )
            self._notify(Severity.WARNING, "MANUAL_HALT", f"{level.name} [{key}] via {source}: {reason}")
        return key

    def resume(self, key: str | None, *, source: str) -> list[str]:
        """Clear one halt by key, or every operator halt when no key is given.

        Halts that protect against a condition that still holds are refused; a
        drawdown or strategy breaker is re-armed from the current state.
        """
        if key is None:
            keys = [h.key for h in self.halts.active() if h.key == KILL_KEY or h.key.startswith("manual:")]
        else:
            if not self.halts.is_set(key):
                raise ValueError(f"no active halt with key {key!r}")
            keys = [key]
        cleared: list[str] = []
        for item in keys:
            if item == KILL_KEY and self.config.risk.kill_switch != "off":
                raise ValueError(
                    "the kill switch is set in the configuration (risk.kill_switch); "
                    "set it to 'off' and reload before resuming"
                )
            for book in self.books.values():
                if item == unprotected_key(book.name) and book.oms.unprotected:
                    raise ValueError(
                        f"{item} cannot be cleared: {book.oms.unprotected} still cannot be closed; "
                        "close the position at the venue first"
                    )
                if item == drawdown_key(book.name):
                    book.breakers.reset_drawdown(float(book.ledger.equity()))
            if item.startswith("strategy_error:"):
                raise ValueError(f"{item} needs a restart: the strategy's internal state is not trustworthy")
            for sid, profile in self.profiles.items():
                if item == strategy_key(sid):
                    book = self.books[profile.book]
                    book.breakers.reset_strategy(sid, float(book.ledger.strategy_open_pnl(sid)))
            if self.halts.clear(item) is not None:
                cleared.append(item)
        if cleared:
            self._journal.append("KILL_SWITCH", {"action": "resume", "keys": cleared, "source": source})
            self._notify(Severity.WARNING, "RESUMED", f"halts cleared via {source}: {', '.join(cleared)}")
        return cleared

    def reinstate(self, strategy_id: str, *, source: str, probation: bool = True) -> bool:
        """Lift a health quarantine (into probation unless told otherwise)."""
        if strategy_id not in self.strategies:
            raise ValueError(f"unknown strategy {strategy_id!r}")
        transition = self.health.reinstate(strategy_id, probation=probation)
        if transition is None:
            return False
        self._journal.append("HEALTH", transition)
        self.store.set_state("health", self.health.to_state(), self.clock.now())
        self._notify(
            Severity.WARNING,
            "STRATEGY_REINSTATED",
            f"{strategy_id}: {transition.old.value} -> {transition.new.value} via {source}",
            strategy_id=strategy_id,
        )
        return True

    async def flatten(self, reason: str, *, book: str | None = None, strategy_id: str | None = None) -> bool:
        """Close positions now (all books, one book, or one strategy) without halting."""
        ok = True
        for name, item in self.books.items():
            if book is not None and name != book:
                continue
            if strategy_id is not None and strategy_id not in item.profiles:
                continue
            ok = await item.flatten(reason, strategy_id=strategy_id) and ok
        return ok

    def reload(self, path: Path | str, *, source: str) -> ReloadPlan:
        """Hot-reload risk policy and strategy parameters if, and only if, that is safe."""
        plan = plan_reload(self.config, path)
        if plan.config is None or not plan.applicable:
            detail = plan.error or f"needs a restart: {', '.join(plan.blocked)}"
            self._journal.append("CONFIG_RELOAD", {"applied": False, "detail": detail, "source": source})
            self._notify(Severity.ERROR, "CONFIG_RELOAD_REFUSED", detail)
            return plan
        if plan.is_noop:
            return plan
        new = plan.config
        by_id = {s.id: s for s in new.strategies}
        try:
            # Validate everything before touching anything: a reload applies whole or not at all.
            params = {sid: parse_params(by_id[sid]) for sid in self.strategies}
            for sid in self.strategies:
                check_history(create_strategy(by_id[sid]), new.data.history_bars)
            news = NewsCalendar.load(new.news)
        except ConfigError as exc:
            self._journal.append("CONFIG_RELOAD", {"applied": False, "detail": str(exc), "source": source})
            self._notify(Severity.ERROR, "CONFIG_RELOAD_REFUSED", str(exc))
            return ReloadPlan(config=None, changed=plan.changed, error=str(exc))

        self.config = new
        self.policy_version = config_hash(new)
        self.calendar.news = news
        retune = getattr(self._notifier, "update_config", None)
        if callable(retune):
            retune(new.alerts)
        self.health.update_config(new.risk.health)
        self.correlation.update_config(new.risk.correlation)
        for sid, strategy in self.strategies.items():
            cfg = by_id[sid]
            strategy.update_params(params[sid])
            strategy.allowed_regimes = (
                frozenset(cfg.allowed_regimes)
                if cfg.allowed_regimes is not None
                else strategy.default_allowed_regimes
            )
            strategy.allowed_sessions = (
                frozenset(cfg.allowed_sessions)
                if cfg.allowed_sessions is not None
                else strategy.default_allowed_sessions
            )
            self.profiles[sid] = build_profile(cfg, strategy)
        for name, book in self.books.items():
            book.update_policy(
                new, {sid: p for sid, p in self.profiles.items() if p.book == name}, self.policy_version
            )
        self._journal.append(
            "CONFIG_RELOAD",
            {
                "applied": True,
                "policy_version": self.policy_version,
                "changed": plan.changed,
                "loosened": plan.loosened,
                "disabled": plan.disabled_strategies,
                "source": source,
            },
        )
        self._apply_kill_flag()
        self._notify(
            Severity.WARNING if plan.loosened else Severity.INFO,
            "CONFIG_RELOADED",
            f"policy {self.policy_version}: {len(plan.changed)} settings changed"
            + (f"; LOOSENED: {'; '.join(plan.loosened)}" if plan.loosened else "")
            + (f"; disabled: {', '.join(plan.disabled_strategies)}" if plan.disabled_strategies else ""),
        )
        return plan

    # ------------------------------------------------------------------
    # introspection
    # ------------------------------------------------------------------

    def required_warmup_bars(self) -> int:
        """Base bars needed before every strategy and regime classifier is primed."""
        base = self.config.data.base_timeframe.seconds
        need = 0
        for strategy in self.strategies.values():
            for timeframe, bars in strategy.required_history().items():
                need = max(need, math.ceil(bars * timeframe.seconds / base))
        for (_symbol, timeframe), classifier in self._classifiers.items():
            need = max(need, math.ceil(classifier.warmup_bars * timeframe.seconds / base))
        corr = self.config.risk.correlation
        if corr.enabled:
            need = max(need, math.ceil((corr.min_obs + 1) * corr.timeframe.seconds / base))
        return need

    def heartbeat(self) -> dict[str, Any]:
        """Small liveness record for the watchdog."""
        now = self.clock.now()
        return {
            "ts": now,
            "started_at": self.started_at,
            "running": self.running,
            "halt_level": self.halts.level().name,
            "halts": [h.key for h in self.halts.active()],
            "market_open": self.calendar.is_market_open(now),
            "feed_age_s": self.feed_age_s(now),
            "store_ok": self.store.healthy(),
            "books": {
                name: {
                    "equity": book.ledger.equity(),
                    "open_positions": len(book.ledger.open_positions()),
                    "open_orders": len(book.oms.open_orders()),
                    "venue_healthy": book.gateway.healthy,
                    "unprotected": len(book.oms.unprotected),
                }
                for name, book in sorted(self.books.items())
            },
            "bars": self.counters["bars"],
            "quotes": self.counters["quotes"],
        }

    def status(self) -> dict[str, Any]:
        now = self.clock.now()
        strategies: dict[str, Any] = {}
        for sid, profile in sorted(self.profiles.items()):
            metrics = self.health.metrics(sid)
            strategies[sid] = {
                "book": profile.book,
                "mode": profile.mode.value,
                "stage": profile.stage.value,
                "enabled": profile.enabled,
                "timeframe": profile.timeframe.value,
                "symbols": sorted(profile.symbol_weights),
                "health": self.health.state(sid).value,
                "health_reasons": list(self.health.reasons(sid)),
                "health_metrics": metrics,
                "faulted": self._faulted.get(sid),
            }
        market: dict[str, Any] = {}
        for symbol in self.symbols:
            quote = self.market.quote(symbol)
            age = self.market.quote_age_ms(symbol, now)
            market[symbol] = {
                "bid": quote.bid if quote else None,
                "ask": quote.ask if quote else None,
                "quote_age_s": None if age is None else round(age / 1000.0, 1),
                "last_bar": self.last_bar_ts.get(symbol),
                "regimes": {
                    tf.value: state.regime.value
                    for (sym, tf), state in sorted(
                        self.market.regimes.items(), key=lambda kv: kv[0][1].seconds
                    )
                    if sym == symbol
                },
            }
        return {
            "system": self.config.system.name,
            "ts": now,
            "started_at": self.started_at,
            "policy_version": self.policy_version,
            "halt_level": self.halts.level().name,
            "halts": self.halts.to_state(),
            "market_open": self.calendar.is_market_open(now),
            "sessions": sorted(self.calendar.active_sessions(now)),
            "books": {name: book.status() for name, book in sorted(self.books.items())},
            "strategies": strategies,
            "market": market,
            "correlation": {"stressed": self.correlation.is_stressed(), "matrix": self.correlation.matrix()},
            "counters": dict(sorted(self.counters.items())),
            "data_rejects": {f"{s}:{r}": n for (s, r), n in sorted(self.guard.stats.items())},
        }
