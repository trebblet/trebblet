"""Builders shared by the ledger and risk-layer tests.

Nothing here re-implements production maths: the helpers only assemble the real
collaborators (ledger, market state, calendar, halts, health, correlation, risk
engine) around a :class:`~tradesys.core.clock.SimClock` and create the domain
objects (orders, fills, intents, closed trades) the tests feed into them.

Default world (see ``tests.helpers.base_config_dict``)
    * account currency USD, book ``paper``, starting cash 100,000
    * ``trend``   : M15, EUR_USD / GBP_USD / USD_JPY at weight 1.0, capital weight 0.5
    * ``meanrev`` : M5,  EUR_USD at weight 1.0,                    capital weight 0.3
    * quotes      : EUR_USD 1.10000 / 1.10010, GBP_USD 1.25000 / 1.25010,
                    USD_JPY 159.995 / 160.005 (mid 160 -> exactly 0.00625 USD per JPY)
    * every (symbol, timeframe) regime is TREND_LOW_VOL
    * the clock stands at ``T0`` (Tuesday 2026-03-10 09:00 UTC, London session)
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any

from tests.helpers import T0, make_config
from tests.helpers import bar as make_bar
from tradesys.config.schema import AppConfig, CooldownConfig
from tradesys.core.clock import SimClock
from tradesys.core.instruments import FxRates, Instrument
from tradesys.core.types import (
    ClosedTrade,
    Fill,
    IntentType,
    Order,
    OrderRole,
    OrderType,
    Position,
    Quote,
    Regime,
    RegimeState,
    RiskDecision,
    RolloutStage,
    Side,
    StrategyMode,
    Timeframe,
    TradeIntent,
)
from tradesys.data.market_state import MarketState
from tradesys.data.sessions import NewsCalendar, TradingCalendar
from tradesys.portfolio.ledger import FillEffect, Ledger
from tradesys.risk.correlation import CorrelationTracker
from tradesys.risk.engine import RiskEngine, StrategyProfile
from tradesys.risk.exposure import PendingEntry
from tradesys.risk.halts import HaltRegistry
from tradesys.risk.health import StrategyHealthMonitor

BOOK = "paper"
ACCOUNT = "USD"

#: bid / ask per symbol in the default world.
DEFAULT_QUOTES: dict[str, tuple[float, float]] = {
    "EUR_USD": (1.10000, 1.10010),
    "GBP_USD": (1.25000, 1.25010),
    "USD_JPY": (159.995, 160.005),
}

TREND_REGIMES = frozenset({Regime.TREND_HIGH_VOL, Regime.TREND_LOW_VOL})

_seq = itertools.count(1)


def dec(value: str | int | Decimal) -> Decimal:
    """Exact Decimal from a literal; floats are refused so tests cannot smuggle in binary noise."""
    if isinstance(value, float):
        raise TypeError("pass prices and quantities as strings")
    return Decimal(value)


def merge(base: dict[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge ``patch`` into ``base`` (in place) and return ``base``."""
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = dict(value) if isinstance(value, Mapping) else value
    return base


def config_with(
    *,
    risk: Mapping[str, Any] | None = None,
    rollout: Mapping[str, Any] | None = None,
    sessions: Mapping[str, Any] | None = None,
    mutate: Callable[[dict[str, Any]], None] | None = None,
) -> AppConfig:
    """The base test config with whole sections patched (validated like any real config)."""

    def apply(raw: dict[str, Any]) -> None:
        for name, patch in (("risk", risk), ("rollout", rollout), ("sessions", sessions)):
            if patch:
                merge(raw.setdefault(name, {}), patch)
        if mutate is not None:
            mutate(raw)

    return make_config(apply)


# --------------------------------------------------------------------------- orders and fills


def make_order(
    *,
    strategy_id: str = "trend",
    symbol: str = "EUR_USD",
    side: Side = Side.BUY,
    qty: str | int | Decimal = "100000",
    role: OrderRole = OrderRole.ENTRY,
    book: str = BOOK,
    ts: datetime = T0,
    order_id: str | None = None,
    protect_stop: str | Decimal | None = None,
    protect_take_profit: str | Decimal | None = None,
    reference_price: str | Decimal | None = None,
    signal_ts: datetime | None = None,
    reason: str = "",
    position_id: str | None = None,
    intent_id: str | None = None,
) -> Order:
    oid = order_id or f"ts-{role.value[0]}-{next(_seq):06d}"
    return Order(
        order_id=oid,
        idempotency_key=f"key-{oid}",
        book=book,
        strategy_id=strategy_id,
        symbol=symbol,
        side=side,
        order_type=OrderType.MARKET,
        role=role,
        qty=dec(qty),
        created_ts=ts,
        updated_ts=ts,
        reduce_only=role is not OrderRole.ENTRY,
        protect_stop=dec(protect_stop) if protect_stop is not None else None,
        protect_take_profit=dec(protect_take_profit) if protect_take_profit is not None else None,
        reference_price=dec(reference_price) if reference_price is not None else None,
        signal_ts=signal_ts,
        reason=reason,
        position_id=position_id,
        intent_id=intent_id,
    )


def make_fill(
    order: Order,
    price: str | Decimal,
    *,
    qty: str | int | Decimal | None = None,
    commission: str | Decimal = "0",
    ts: datetime | None = None,
    fill_id: str | None = None,
) -> Fill:
    return Fill(
        fill_id=fill_id or f"f{next(_seq):06d}",
        order_id=order.order_id,
        broker_order_id=f"b-{order.order_id}",
        book=order.book,
        strategy_id=order.strategy_id,
        symbol=order.symbol,
        side=order.side,
        qty=dec(qty) if qty is not None else order.qty,
        price=dec(price),
        commission=dec(commission),
        ts=ts or order.created_ts,
        role=order.role,
    )


def execute(
    ledger: Ledger,
    *,
    price: str | Decimal,
    commission: str | Decimal = "0",
    fill_qty: str | int | Decimal | None = None,
    fill_ts: datetime | None = None,
    **order_kwargs: Any,
) -> FillEffect:
    """Create an order, fill it (fully unless ``fill_qty`` is given) and apply the fill."""
    order = make_order(**order_kwargs)
    fill = make_fill(order, price, qty=fill_qty, commission=commission, ts=fill_ts)
    return ledger.apply_fill(fill, order)


@dataclass(slots=True)
class LedgerKit:
    cfg: AppConfig
    instruments: dict[str, Instrument]
    fx: FxRates
    ledger: Ledger

    def rate(self, symbol: str, mid: float) -> None:
        """Set the conversion mid of ``symbol`` (what a quote would do through MarketState)."""
        self.fx.update(symbol, mid)


def make_ledger_kit(cash: str | int = "100000", cfg: AppConfig | None = None) -> LedgerKit:
    cfg = cfg or make_config()
    instruments = cfg.instrument_map()
    fx = FxRates(cfg.system.account_currency, instruments, cfg.system.static_fx_rates)
    ledger = Ledger(BOOK, cfg.system.account_currency, instruments, fx, dec(cash))
    return LedgerKit(cfg, instruments, fx, ledger)


def raw_quote(symbol: str, bid: float, ask: float, ts: datetime = T0) -> Quote:
    return Quote(symbol=symbol, ts=ts, bid=bid, ask=ask)


# --------------------------------------------------------------------------- extra instruments


def add_eur_gbp(raw: dict[str, Any]) -> None:
    """Config mutator: EUR_GBP, a cross priced below 1.0 whose PnL reaches USD through GBP_USD."""
    raw["instruments"].append(
        {"symbol": "EUR_GBP", "pip_size": "0.0001", "price_precision": 5, "group": "crosses"}
    )


def add_gold(raw: dict[str, Any]) -> None:
    """Config mutator: XAU_USD, a metal traded in hundredths of a 10-ounce contract (pip 0.1)."""
    raw["instruments"].append(
        {
            "symbol": "XAU_USD",
            "asset_class": "metal",
            "pip_size": "0.1",
            "price_precision": 2,
            "qty_step": "0.01",
            "min_qty": "0.01",
            "contract_size": "10",
            "group": "metals",
        }
    )


# --------------------------------------------------------------------------- closed trades


def closed_trade(
    pnl: str | int | Decimal,
    *,
    strategy_id: str = "trend",
    symbol: str = "EUR_USD",
    r: float | None = None,
    initial_risk: str | int | Decimal = "100",
    slippage_pips: float = 0.0,
    signal_to_fill_s: float = 1.0,
    closed_ts: datetime = T0,
    exit_reason: str = "exit",
    side: Side = Side.BUY,
    fees: str | int | Decimal = "0",
) -> ClosedTrade:
    """A round trip with the given net PnL; ``r`` defaults to pnl / initial_risk."""
    pnl_d = dec(pnl)
    risk_d = dec(initial_risk)
    return ClosedTrade(
        trade_id=f"t{next(_seq):06d}",
        book=BOOK,
        strategy_id=strategy_id,
        symbol=symbol,
        side=side,
        qty=Decimal(10_000),
        entry_price=Decimal("1.10000"),
        exit_price=Decimal("1.10000"),
        opened_ts=closed_ts - timedelta(hours=1),
        closed_ts=closed_ts,
        pnl=pnl_d,
        fees=dec(fees),
        initial_risk=risk_d,
        r_multiple=r if r is not None else float(pnl_d / risk_d),
        slippage_pips=slippage_pips,
        signal_to_fill_s=signal_to_fill_s,
        exit_reason=exit_reason,
    )


# --------------------------------------------------------------------------- risk harness


def make_profile(
    strategy_id: str = "trend",
    *,
    book: str = BOOK,
    mode: StrategyMode = StrategyMode.PAPER,
    stage: RolloutStage = RolloutStage.GUARDED,
    timeframe: Timeframe = Timeframe.M15,
    regime_timeframe: Timeframe | None = None,
    capital_weight: float = 0.5,
    symbol_weights: Mapping[str, float] | None = None,
    risk_per_trade_pct: float | None = None,
    max_positions: int | None = None,
    allowed_regimes: Iterable[Regime] = TREND_REGIMES,
    allowed_sessions: Iterable[str] | None = None,
    cooldown: CooldownConfig | None = None,
    enabled: bool = True,
) -> StrategyProfile:
    return StrategyProfile(
        strategy_id=strategy_id,
        book=book,
        mode=mode,
        stage=stage,
        timeframe=timeframe,
        regime_timeframe=regime_timeframe or timeframe,
        capital_weight=capital_weight,
        symbol_weights=dict(symbol_weights or {"EUR_USD": 1.0, "GBP_USD": 1.0, "USD_JPY": 1.0}),
        risk_per_trade_pct=risk_per_trade_pct,
        max_positions=max_positions,
        allowed_regimes=frozenset(allowed_regimes),
        allowed_sessions=frozenset(allowed_sessions) if allowed_sessions is not None else None,
        cooldown=cooldown or CooldownConfig(),
        enabled=enabled,
    )


@dataclass(slots=True)
class RiskHarness:
    """A real :class:`RiskEngine` wired to real collaborators, all driven by one SimClock."""

    cfg: AppConfig
    clock: SimClock
    instruments: dict[str, Instrument]
    fx: FxRates
    market: MarketState
    ledger: Ledger
    calendar: TradingCalendar
    halts: HaltRegistry
    health: StrategyHealthMonitor
    corr: CorrelationTracker
    engine: RiskEngine
    profiles: dict[str, StrategyProfile]
    #: What the OMS would report as working entry orders.
    pending: list[PendingEntry] = field(default_factory=list)
    #: (strategy_id, symbol) pairs with an exit order in flight.
    exits_working: set[tuple[str, str]] = field(default_factory=set)

    # -- market -------------------------------------------------------------

    def quote(self, symbol: str, bid: float, ask: float, *, received: datetime | None = None) -> Quote:
        """Publish a validated quote: market state, conversion rates and the ledger mark."""
        now = self.clock.now()
        q = Quote(symbol=symbol, ts=now, bid=bid, ask=ask)
        self.market.on_quote(q, received or now)
        self.ledger.mark(q)
        return q

    def regime(self, symbol: str, regime: Regime, timeframe: Timeframe = Timeframe.M15) -> None:
        self.market.set_regime(RegimeState(symbol, timeframe, self.clock.now(), regime, reason="test"))

    def feed_returns(self, returns: Mapping[str, Sequence[float]], *, start: datetime | None = None) -> None:
        """Feed closed correlation-timeframe bars whose log returns are exactly ``returns``.

        Bars end at or before ``start`` (default: now), so they never lie in the future.
        """
        tf = self.cfg.risk.correlation.timeframe
        n = max(len(v) for v in returns.values())
        first = (start or self.clock.now()) - timedelta(seconds=tf.seconds * n)
        feed_log_returns(self.corr, returns, tf, first)

    # -- portfolio ----------------------------------------------------------

    def open_position(
        self,
        strategy_id: str,
        symbol: str,
        side: Side,
        qty: str | int,
        price: str,
        *,
        stop: str | None = None,
        take_profit: str | None = None,
        remark: bool = True,
    ) -> Position:
        """Put a filled entry into the ledger (and re-mark it at the current quote)."""
        effect = execute(
            self.ledger,
            strategy_id=strategy_id,
            symbol=symbol,
            side=side,
            qty=qty,
            price=price,
            protect_stop=stop,
            protect_take_profit=take_profit,
            reference_price=price,
            ts=self.clock.now(),
            signal_ts=self.clock.now(),
        )
        q = self.market.quote(symbol)
        if remark and q is not None:
            self.ledger.mark(q)
        assert effect.position is not None
        return effect.position

    def add_pending(
        self,
        strategy_id: str,
        symbol: str,
        side: Side,
        qty: str | int,
        *,
        price: str | None = None,
        stop: str | None = None,
    ) -> PendingEntry:
        entry = PendingEntry(
            strategy_id=strategy_id,
            symbol=symbol,
            side=side,
            qty=dec(qty),
            price=dec(price) if price is not None else None,
            stop=dec(stop) if stop is not None else None,
        )
        self.pending.append(entry)
        return entry

    def book_decision(self, decision: RiskDecision) -> PendingEntry:
        """Register an approved entry as a working order, exactly as the decision authorised it."""
        assert decision.approved and decision.reference_price is not None
        entry = PendingEntry(
            strategy_id=decision.strategy_id,
            symbol=decision.symbol,
            side=decision.side,
            qty=decision.approved_qty,
            price=decision.reference_price,
            stop=decision.stop_loss,
        )
        self.pending.append(entry)
        return entry

    # -- intents ------------------------------------------------------------

    def intent(
        self,
        intent_type: IntentType,
        side: Side,
        *,
        strategy_id: str = "trend",
        symbol: str = "EUR_USD",
        stop: float | None = None,
        take_profit: float | None = None,
        order_type: OrderType = OrderType.MARKET,
        entry_price: float | None = None,
        reduce_fraction: float | None = None,
        confidence: float = 1.0,
        bar_close_ts: datetime | None = None,
    ) -> TradeIntent:
        now = self.clock.now()
        profile = self.profiles.get(strategy_id)
        key = f"{strategy_id}-{symbol}-{intent_type.value}-{next(_seq):06d}"
        return TradeIntent(
            intent_id=key,
            idempotency_key=key,
            correlation_id=f"bar:{symbol}",
            strategy_id=strategy_id,
            symbol=symbol,
            timeframe=profile.timeframe if profile is not None else Timeframe.M15,
            bar_close_ts=bar_close_ts or now,
            created_ts=now,
            intent_type=intent_type,
            side=side,
            order_type=order_type,
            entry_price=entry_price,
            stop_loss=stop,
            take_profit=take_profit,
            reduce_fraction=reduce_fraction,
            confidence=confidence,
        )

    def entry(self, side: Side = Side.BUY, *, stop: float | None = 1.09810, **kwargs: Any) -> TradeIntent:
        """An entry intent; the default is the canonical 20-pip-stop EUR_USD long."""
        return self.intent(IntentType.ENTRY, side, stop=stop, **kwargs)

    def evaluate(self, intent: TradeIntent, profile: StrategyProfile | None = None) -> RiskDecision:
        return self.engine.evaluate(intent, profile or self.profiles[intent.strategy_id])

    def enter(self, side: Side = Side.BUY, **kwargs: Any) -> RiskDecision:
        """Build and evaluate an entry intent in one step."""
        return self.evaluate(self.entry(side, **kwargs))


def build_harness(
    *,
    risk: Mapping[str, Any] | None = None,
    rollout: Mapping[str, Any] | None = None,
    sessions: Mapping[str, Any] | None = None,
    mutate: Callable[[dict[str, Any]], None] | None = None,
    cash: str | int = "100000",
    now: datetime = T0,
    quotes: Mapping[str, tuple[float, float]] | None = None,
    regime: Regime | None = Regime.TREND_LOW_VOL,
    news: NewsCalendar | None = None,
    profiles: Iterable[StrategyProfile] | None = None,
    book: str = BOOK,
    expected_slippage_pips: float = 0.5,
) -> RiskHarness:
    cfg = config_with(risk=risk, rollout=rollout, sessions=sessions, mutate=mutate)
    clock = SimClock(now)
    instruments = cfg.instrument_map()
    fx = FxRates(cfg.system.account_currency, instruments, cfg.system.static_fx_rates)
    market = MarketState(instruments, fx, cfg.data.history_bars)
    ledger = Ledger(book, cfg.system.account_currency, instruments, fx, dec(cash))
    calendar = TradingCalendar(cfg.sessions, cfg.system.rollover, news)
    halts = HaltRegistry(clock)
    health = StrategyHealthMonitor(cfg.risk.health, clock, lambda _symbol: expected_slippage_pips)
    corr = CorrelationTracker(cfg.risk.correlation, instruments)
    pending: list[PendingEntry] = []
    exits_working: set[tuple[str, str]] = set()
    engine = RiskEngine(
        book=book,
        risk=cfg.risk,
        rollout=cfg.rollout,
        policy_version="test-policy",
        ledger=ledger,
        market=market,
        instruments=instruments,
        calendar=calendar,
        halts=halts,
        health=health,
        correlation=corr,
        clock=clock,
        pending_entries=lambda: list(pending),
        exit_working=lambda strategy_id, symbol: (strategy_id, symbol) in exits_working,
        max_spread_pips={
            i.symbol: i.max_spread_pips for i in cfg.instruments if i.max_spread_pips is not None
        },
    )
    if profiles is None:
        profiles = (
            make_profile("trend", book=book),
            make_profile(
                "meanrev",
                book=book,
                timeframe=Timeframe.M5,
                capital_weight=0.3,
                symbol_weights={"EUR_USD": 1.0},
                allowed_regimes=TREND_REGIMES | {Regime.RANGE_BOUND},
            ),
        )
    harness = RiskHarness(
        cfg=cfg,
        clock=clock,
        instruments=instruments,
        fx=fx,
        market=market,
        ledger=ledger,
        calendar=calendar,
        halts=halts,
        health=health,
        corr=corr,
        engine=engine,
        profiles={p.strategy_id: p for p in profiles},
        pending=pending,
        exits_working=exits_working,
    )
    for symbol, (bid, ask) in (DEFAULT_QUOTES if quotes is None else quotes).items():
        if symbol in instruments:
            harness.quote(symbol, bid, ask)
    if regime is not None:
        for symbol in instruments:
            for tf in cfg.data.all_timeframes:
                harness.regime(symbol, regime, tf)
    return harness


# --------------------------------------------------------------------------- correlation feeds


def feed_log_returns(
    tracker: CorrelationTracker,
    returns: Mapping[str, Sequence[float]],
    timeframe: Timeframe,
    first_close: datetime,
    *,
    start_price: float = 100.0,
) -> datetime:
    """Feed closed bars so that each symbol's log returns are exactly ``returns[symbol]``.

    Every symbol gets one seed bar closing at ``first_close`` followed by one bar
    per return on a shared time grid.  Returns the close time of the last bar.
    """
    step = timedelta(seconds=timeframe.seconds)
    last = first_close
    for symbol, series in returns.items():
        price = start_price
        ts = first_close
        tracker.on_bar(make_bar(symbol, ts, o=price, tf=timeframe))
        for value in series:
            price *= math.exp(value)
            ts += step
            tracker.on_bar(make_bar(symbol, ts, o=price, tf=timeframe))
        last = max(last, ts)
    return last


def alternating(n: int, scale: float = 0.001) -> list[float]:
    """+s, -s, +s, -s, ...  (zero mean over an even count)."""
    return [scale if i % 2 == 0 else -scale for i in range(n)]


def paired(n: int, scale: float = 0.001) -> list[float]:
    """+s, +s, -s, -s, ...  (zero mean over a multiple of four, orthogonal to ``alternating``)."""
    return [scale if (i // 2) % 2 == 0 else -scale for i in range(n)]
