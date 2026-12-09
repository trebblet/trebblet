"""A fully wired engine for tests, driven bar by bar, with a strategy that does as it is told."""

from __future__ import annotations

import copy
import random
from collections import deque
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any, ClassVar

from tests.helpers import T0, base_config_dict
from tradesys.config.loader import parse_config
from tradesys.core.clock import SimClock
from tradesys.core.types import (
    Bar,
    MarketEvent,
    OrderType,
    Quote,
    Regime,
    RegimeState,
    Side,
    Timeframe,
    TradeIntent,
)
from tradesys.engine.book import Book
from tradesys.engine.engine import TradingEngine
from tradesys.execution.broker.paper import PaperBroker
from tradesys.ops.alerts import CollectingNotifier
from tradesys.persistence.journal import MemoryJournal
from tradesys.persistence.store import Store
from tradesys.strategies.base import Strategy, StrategyContext, StrategyParams
from tradesys.strategies.registry import register

Plan = Callable[["Scripted", MarketEvent, Bar, RegimeState, StrategyContext], list[TradeIntent]]
M5 = timedelta(minutes=5)


async def nosleep(_seconds: float) -> None:
    return None


class ScriptedParams(StrategyParams):
    note: str = ""


@register
class Scripted(Strategy):
    """Emits exactly the intents a test queued for it, on the next bar of that symbol."""

    type_name = "scripted"
    Params = ScriptedParams
    default_allowed_regimes = frozenset(r for r in Regime if r is not Regime.UNKNOWN)
    plans: ClassVar[dict[tuple[str, str], deque[Plan]]] = {}
    seen: ClassVar[dict[str, list[tuple[Bar, RegimeState, StrategyContext]]]] = {}

    def warmup_bars(self) -> int:
        return 1

    def on_bar(
        self, event: MarketEvent, bar: Bar, regime: RegimeState, ctx: StrategyContext
    ) -> list[TradeIntent]:
        Scripted.seen.setdefault(self.strategy_id, []).append((bar, regime, ctx))
        queue = Scripted.plans.get((self.strategy_id, bar.symbol))
        if not queue or ctx.is_warmup:
            return []
        return queue.popleft()(self, event, bar, regime, ctx)


def buy(
    stop_pips: float = 50.0,
    target_pips: float | None = None,
    *,
    side: Side = Side.BUY,
    order_type: OrderType = OrderType.MARKET,
    entry_price: float | None = None,
    ttl_s: int | None = None,
) -> Plan:
    def plan(
        s: Scripted, event: MarketEvent, bar: Bar, _r: RegimeState, ctx: StrategyContext
    ) -> list[TradeIntent]:
        pip = float(ctx.instrument.pip_size)
        ref = entry_price if entry_price is not None else bar.close
        stop = ref - side.sign * stop_pips * pip
        target = None if target_pips is None else ref + side.sign * target_pips * pip
        return [
            s.entry(
                event,
                bar,
                side,
                stop_loss=stop,
                take_profit=target,
                order_type=order_type,
                entry_price=entry_price,
                ttl_s=ttl_s,
                reason="scripted entry",
            )
        ]

    return plan


def sell(stop_pips: float = 50.0, target_pips: float | None = None, **kwargs: Any) -> Plan:
    return buy(stop_pips, target_pips, side=Side.SELL, **kwargs)


def close_position() -> Plan:
    def plan(
        s: Scripted, event: MarketEvent, bar: Bar, _r: RegimeState, ctx: StrategyContext
    ) -> list[TradeIntent]:
        return [] if ctx.position is None else [s.exit(event, bar, ctx.position, "scripted exit")]

    return plan


def move_stop(stop: float) -> Plan:
    def plan(
        s: Scripted, event: MarketEvent, bar: Bar, _r: RegimeState, ctx: StrategyContext
    ) -> list[TradeIntent]:
        if ctx.position is None:
            return []
        return [s.modify_protection(event, bar, ctx.position, stop_loss=stop, reason="scripted trail")]

    return plan


def explode() -> Plan:
    def plan(*_args: Any) -> list[TradeIntent]:
        raise RuntimeError("strategy bug")

    return plan


def scripted_config(raw: dict[str, Any]) -> None:
    """Two scripted strategies in separate books and a regime classifier that warms up fast."""
    raw["strategies"] = [
        {
            "id": "alpha",
            "type": "scripted",
            "mode": "paper",
            "timeframe": "M5",
            "symbols": {"EUR_USD": 1.0, "GBP_USD": 1.0},
            "capital_weight": 0.6,
        },
        {
            "id": "beta",
            "type": "scripted",
            "mode": "shadow",
            "timeframe": "M15",
            "regime_timeframe": "H1",
            "symbols": {"EUR_USD": 1.0},
            "capital_weight": 0.5,
        },
    ]
    raw["regime"] = {
        "adx_period": 3,
        "atr_period": 3,
        "percentile_lookback": 20,
        "percentile_min_obs": 10,
        "realized_vol_period": 5,
    }
    raw["risk"] = {"correlation": {"enabled": False}}


class EngineRig:
    SYMBOLS = ("EUR_USD", "GBP_USD", "USD_JPY")

    def __init__(
        self,
        mutate: Callable[[dict[str, Any]], None] | None = None,
        *,
        store: Store | None = None,
        clock: SimClock | None = None,
        history: list[Bar] | None = None,
        prices: dict[str, float] | None = None,
        t: datetime | None = None,
        notifier: CollectingNotifier | None = None,
    ) -> None:
        def build(raw: dict[str, Any]) -> None:
            scripted_config(raw)
            if mutate is not None:
                mutate(raw)

        Scripted.plans.clear()
        Scripted.seen.clear()
        #: The raw dict the config was parsed from (tests write it to disk for reload scenarios).
        self.raw = copy.deepcopy(base_config_dict())
        build(self.raw)
        self.config = parse_config(self.raw)
        self.clock = clock or SimClock(T0 - timedelta(hours=1))
        self.store = store or Store(":memory:", durable=False)
        self.journal = MemoryJournal(self.clock, keep=True)
        self.notifier = notifier or CollectingNotifier()
        self.engine = TradingEngine(
            self.config,
            clock=self.clock,
            store=self.store,
            journal=self.journal,
            notifier=self.notifier,
            sleep=nosleep,
            rate_limited=False,
            env={},
        )
        self.prices = dict(prices or {"EUR_USD": 1.1000, "GBP_USD": 1.2500, "USD_JPY": 150.00})
        #: Open time of the next bar.
        self.t = t or T0
        #: Every bar sent so far, i.e. what a restarted process would fetch as history.
        self.history: list[Bar] = list(history or [])

    # -- access -------------------------------------------------------------

    @property
    def paper(self) -> Book:
        return self.engine.books["paper"]

    @property
    def shadow(self) -> Book:
        return self.engine.books["shadow"]

    def broker(self, book: str = "paper") -> PaperBroker:
        adapter = self.engine.books[book].adapter
        assert isinstance(adapter, PaperBroker)
        return adapter

    def codes(self) -> list[str]:
        return [a.code for a in self.notifier.alerts]

    def journal_types(self) -> list[str]:
        return [r.type for r in self.journal.records]

    def plan(self, strategy: str, symbol: str, *plans: Plan) -> None:
        Scripted.plans.setdefault((strategy, symbol), deque()).extend(plans)

    # -- lifecycle ----------------------------------------------------------

    async def start(self, warm: int = 60) -> EngineRig:
        """Start the engine and prime it with history ending at the first live bar."""
        await self.engine.start()
        if not self.history:
            self.history = self.make_history(warm)
        self.clock.set(self.t)
        await self.engine.warmup(self.history)
        return self

    def make_history(self, bars: int) -> list[Bar]:
        rng = random.Random(5)
        out: list[Bar] = []
        price = {s: p * 0.99 for s, p in self.prices.items()}
        for i in range(bars):
            open_ts = self.t - (bars - i) * M5
            for symbol in self.SYMBOLS:
                o = price[symbol]
                last = i == bars - 1
                c = self.prices[symbol] if last else o * (1.0 + 0.0002 + rng.uniform(-0.0004, 0.0004))
                span = abs(c - o) + o * 0.0002
                out.append(
                    Bar(
                        symbol,
                        Timeframe.M5,
                        open_ts,
                        open_ts + M5,
                        o,
                        max(o, c) + span,
                        min(o, c) - span,
                        c,
                        100.0,
                    )
                )
                price[symbol] = c
        return out

    # -- driving ------------------------------------------------------------

    def _quote(self, symbol: str, mid: float) -> Quote:
        inst = self.engine.instruments[symbol]
        half = float(inst.pip_size) / 2.0
        digits = inst.price_precision
        return Quote(symbol, self.clock.now(), round(mid - half, digits), round(mid + half, digits))

    async def tick(self, symbol: str = "EUR_USD", mid: float | None = None, advance: float = 1.0) -> bool:
        """One quote, ``advance`` seconds after the previous event."""
        self.clock.advance(advance)
        if mid is not None:
            self.prices[symbol] = mid
        return await self.engine.process_quote(self._quote(symbol, self.prices[symbol]))

    async def step(
        self,
        closes: dict[str, float] | None = None,
        *,
        via: dict[str, float] | None = None,
        symbols: tuple[str, ...] | None = None,
        timer: bool = True,
        bars: bool = True,
    ) -> list[Bar]:
        """One five-minute interval: open quotes, optional mid-bar prices, close quotes, bars, timer."""
        closes = closes or {}
        via = via or {}
        symbols = symbols or self.SYMBOLS
        open_ts, close_ts = self.t, self.t + M5
        opens = {s: self.prices[s] for s in symbols}
        self.clock.set(open_ts + timedelta(seconds=1))
        for symbol in symbols:
            await self.engine.process_quote(self._quote(symbol, opens[symbol]))
        if via:
            self.clock.set(open_ts + timedelta(seconds=150))
            for symbol, mid in via.items():
                await self.engine.process_quote(self._quote(symbol, mid))
        self.clock.set(close_ts - timedelta(seconds=1))
        for symbol in symbols:
            self.prices[symbol] = closes.get(symbol, self.prices[symbol])
            await self.engine.process_quote(self._quote(symbol, self.prices[symbol]))
        self.clock.set(close_ts)
        out: list[Bar] = []
        for symbol in symbols:
            o, c = opens[symbol], self.prices[symbol]
            mid = via.get(symbol, o)
            bar = Bar(symbol, Timeframe.M5, open_ts, close_ts, o, max(o, c, mid), min(o, c, mid), c, 100.0)
            out.append(bar)
            if bars:
                self.history.append(bar)
                await self.engine.process_bar(bar, source="test")
        if timer:
            await self.engine.on_timer()
        self.t = close_ts
        return out

    async def steps(self, n: int, **kwargs: Any) -> None:
        for _ in range(n):
            await self.step(**kwargs)

    async def timer(self, advance: float = 0.0) -> None:
        if advance:
            self.clock.advance(advance)
        await self.engine.on_timer()

    def restarted(self, mutate: Callable[[dict[str, Any]], None] | None = None) -> EngineRig:
        """A new process on the same database, as after a crash or a deploy."""
        plans, seen = dict(Scripted.plans), dict(Scripted.seen)
        rig = EngineRig(
            mutate, store=self.store, clock=self.clock, history=self.history, prices=self.prices, t=self.t
        )
        Scripted.plans.update(plans)
        Scripted.seen.update(seen)
        return rig
