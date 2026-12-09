"""Event-driven backtest: historical bars replayed through the production engine.

Nothing here knows how to trade.  The runner only *drives*: it turns each base
bar into a short, conservative sequence of quotes, advances a simulated clock,
and hands quotes, bars and timer ticks to the very same
:class:`~tradesys.engine.engine.TradingEngine` that runs live - same strategies,
same regime classifier, same risk gatekeeper, same order manager, same
reconciler - wired to the simulated venue.

Fill model (deliberately pessimistic)
    * A decision made on the close of bar *t* can fill no earlier than the first
      quote of bar *t+1*.  There is no same-bar fill and no look-ahead.
    * Inside a bar the price visits open, the two extremes and the close.  While
      a position is open the adverse extreme is visited first, so a bar that
      touches both the stop and the target counts as a loss.
    * Stops fill at the worse of the stop price and the touch, plus slippage;
      limits fill at their price, never better; the spread is paid on every fill
      and is widened around the daily rollover.
    * Commission and overnight financing are charged by the simulated venue.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from tradesys.backtest.metrics import (
    EquityPoint,
    EquityStats,
    TradeStats,
    drawdown,
    equity_stats,
    realized_curve,
    trade_stats,
)
from tradesys.config.loader import config_hash
from tradesys.config.schema import AppConfig
from tradesys.core.clock import SimClock
from tradesys.core.errors import ConfigError
from tradesys.core.types import Bar, ClosedTrade, Quote, RolloutStage
from tradesys.data.replay import merge_bars
from tradesys.data.synthetic import quote_from_mid
from tradesys.engine.engine import TradingEngine
from tradesys.engine.venues import backtest_adapter_factory
from tradesys.ops.alerts import CollectingNotifier, Notifier
from tradesys.persistence.journal import Journal, MemoryJournal
from tradesys.persistence.store import Store

#: Reconciling against the simulator every few seconds of simulated time buys nothing.
_MIN_RECON_INTERVAL_S = 900.0


async def _no_sleep(_seconds: float) -> None:
    return None


@dataclass(frozen=True, slots=True)
class BookResult:
    book: str
    starting_cash: float
    equity: EquityStats
    trades: TradeStats
    financing: float
    open_positions: int
    curve: tuple[EquityPoint, ...] = field(repr=False, default=())


@dataclass(frozen=True, slots=True)
class StrategyResult:
    strategy_id: str
    book: str
    trades: TradeStats
    #: Worst peak-to-trough fall of cumulative realised PnL, account currency.
    realized_drawdown: float
    entries_approved: int
    entries_rejected: int
    reject_codes: Mapping[str, int]
    health: str


@dataclass(frozen=True, slots=True)
class BacktestResult:
    policy_version: str
    start: datetime
    end: datetime
    warmup_bars: int
    bars: int
    quotes: int
    runtime_s: float
    books: Mapping[str, BookResult]
    strategies: Mapping[str, StrategyResult]
    #: Tip of the audit-journal hash chain: the fingerprint of the whole run.
    journal_hash: str
    journal_records: int
    counters: Mapping[str, int]
    data_rejects: Mapping[str, int]
    halts: tuple[str, ...]
    alerts: Mapping[str, int]
    warnings: tuple[str, ...]
    trades: tuple[ClosedTrade, ...] = field(repr=False, default=())


def required_warmup_bars(engine: TradingEngine) -> int:
    """Base bars needed before every strategy and regime classifier is primed."""
    base = engine.config.data.base_timeframe.seconds
    need = 0
    for strategy in engine.strategies.values():
        for timeframe, bars in strategy.required_history().items():
            need = max(need, math.ceil(bars * timeframe.seconds / base))
    for (_symbol, timeframe), classifier in engine._classifiers.items():
        need = max(need, math.ceil(classifier.warmup_bars * timeframe.seconds / base))
    corr = engine.config.risk.correlation
    if corr.enabled:
        need = max(need, math.ceil((corr.min_obs + 1) * corr.timeframe.seconds / base))
    return need


class BacktestRunner:
    def __init__(
        self,
        config: AppConfig,
        data: Mapping[str, Sequence[Bar]],
        *,
        start: datetime | None = None,
        end: datetime | None = None,
        journal_dir: Path | None = None,
        store_path: Path | None = None,
        notifier: Notifier | None = None,
        stage: RolloutStage | None = None,
        progress: Callable[[datetime, int, int], None] | None = None,
    ) -> None:
        base = config.data.base_timeframe
        update: dict[str, object] = {
            "persistence": config.persistence.model_copy(update={"equity_snapshot_s": float(base.seconds)}),
            "reconciliation": config.reconciliation.model_copy(
                update={"interval_s": max(config.reconciliation.interval_s, _MIN_RECON_INTERVAL_S)}
            ),
        }
        if stage is not None:
            update["strategies"] = [s.model_copy(update={"stage": stage}) for s in config.strategies]
        self.config = config.model_copy(update=update)
        self._progress = progress
        self._journal_dir = journal_dir
        self._store_path = store_path
        self.notifier = notifier or CollectingNotifier()

        needed = {symbol for s in self.config.enabled_strategies() for symbol in s.symbols}
        missing = sorted(needed - {s for s, bars in data.items() if bars})
        if missing:
            raise ConfigError(f"no historical bars for: {', '.join(missing)}")
        known = set(self.config.instrument_map())
        self._data: dict[str, list[Bar]] = {}
        for symbol in sorted(data):
            if symbol not in known:
                continue  # data for instruments this config does not trade is simply ignored
            bars = list(data[symbol])
            if any(b.timeframe is not base or not b.is_closed for b in bars):
                raise ConfigError(f"{symbol}: backtest data must be closed {base.value} bars")
            self._data[symbol] = bars

        closes = sorted({b.close_ts for bars in self._data.values() for b in bars})
        if len(closes) < 2:
            raise ConfigError("not enough historical bars to run a backtest")
        if start is None:
            index = min(self.config.data.warmup_base_bars, len(closes) // 2)
            start = closes[index - 1] if index > 0 else closes[0] - timedelta(seconds=base.seconds)
        self.start = start
        self.end = end if end is not None else closes[-1]
        if self.end <= self.start:
            raise ConfigError("the backtest window is empty")
        self.warnings: list[str] = []

    # ------------------------------------------------------------------

    def _spread(self, symbol: str, widened: bool) -> float:
        cfg = self.config.instrument_config(symbol)
        spread = cfg.sim.spread_pips * float(cfg.pip_size)
        return spread * cfg.sim.rollover_spread_mult if widened else spread

    async def run(self) -> BacktestResult:
        cfg = self.config
        base = cfg.data.base_timeframe
        span = timedelta(seconds=base.seconds)
        warm: dict[str, list[Bar]] = {}
        live: dict[str, list[Bar]] = {}
        for symbol, bars in self._data.items():
            history = [b for b in bars if b.close_ts <= self.start]
            warm[symbol] = history[-cfg.data.warmup_base_bars :] if cfg.data.warmup_base_bars else []
            live[symbol] = [b for b in bars if b.open_ts >= self.start and b.close_ts <= self.end]

        clock = SimClock(self.start)
        store = Store(self._store_path or ":memory:", durable=False)
        journal: Journal | MemoryJournal = (
            Journal(self._journal_dir, clock, "never")
            if self._journal_dir is not None
            else MemoryJournal(clock)
        )
        engine = TradingEngine(
            cfg,
            clock=clock,
            store=store,
            journal=journal,
            notifier=self.notifier,
            adapter_factory=backtest_adapter_factory,
            sleep=_no_sleep,
            rate_limited=False,
            persist_venue=False,
            env={},
        )
        precision = {symbol: inst.price_precision for symbol, inst in engine.instruments.items()}
        wall = time.perf_counter()
        try:
            await engine.start()
            warmed = await engine.warmup(merge_bars(warm))
            need = required_warmup_bars(engine)
            shortest = min((len(b) for b in warm.values()), default=0)
            if shortest < need:
                self.warnings.append(
                    f"only {shortest} warm-up bars were available but strategies and regimes need {need}; "
                    "the first part of the run trades less than it would live"
                )

            total = sum(len(b) for b in live.values())
            done = quotes = 0
            group: list[Bar] = []
            pessimistic = cfg.backtest.pessimistic_path
            stream = merge_bars(live)

            async def play(bars: list[Bar]) -> int:
                """Replay one bar interval across all symbols; returns the quotes sent."""
                open_ts = bars[0].open_ts
                widened = engine.calendar.in_rollover_blackout(open_ts)
                sent = 0
                # 1. The open: orders decided on the previous close fill here.
                first = open_ts + timedelta(seconds=1)
                clock.set(first)
                for bar in bars:
                    spread = self._spread(bar.symbol, widened)
                    quote = quote_from_mid(bar.symbol, first, bar.open, spread, precision[bar.symbol])
                    await engine.process_quote(quote)
                    sent += 1
                # 2. The extremes, adverse one first for whoever holds a position.
                path: list[Quote] = []
                for bar in bars:
                    net = sum(book.ledger.net_qty(bar.symbol) for book in engine.books.values())
                    if pessimistic and net != 0:
                        low_first = net > 0
                    else:
                        low_first = bar.close >= bar.open
                    extremes = (bar.low, bar.high) if low_first else (bar.high, bar.low)
                    spread = self._spread(bar.symbol, widened)
                    length = bar.close_ts - bar.open_ts
                    stamps = (
                        bar.open_ts + length / 3,
                        bar.open_ts + 2 * length / 3,
                        bar.close_ts - timedelta(seconds=1),
                    )
                    for ts, mid in zip(stamps, (*extremes, bar.close), strict=True):
                        path.append(quote_from_mid(bar.symbol, ts, mid, spread, precision[bar.symbol]))
                path.sort(key=lambda q: (q.ts, q.symbol))
                for quote in path:
                    clock.set(quote.ts)
                    await engine.process_quote(quote)
                    sent += 1
                # 3. The close: strategies decide, the gatekeeper rules, orders go out.
                clock.set(open_ts + span)
                for bar in bars:
                    await engine.process_bar(bar, source="backtest")
                await engine.on_timer()
                return sent

            for bar in stream:
                if group and bar.open_ts != group[0].open_ts:
                    quotes += await play(group)
                    done += len(group)
                    if self._progress is not None:
                        self._progress(group[0].close_ts, done, total)
                    group = []
                group.append(bar)
            if group:
                quotes += await play(group)
                done += len(group)

            for book in engine.books.values():
                book.snapshot(clock.now())
            runtime = time.perf_counter() - wall
            # Stop first: the fingerprint must cover the whole journal, final record included.
            await engine.shutdown("backtest complete")
            return self._collect(engine, store, journal, warmed, done, quotes, runtime)
        finally:
            journal.close()
            store.close()

    # ------------------------------------------------------------------

    def _collect(
        self,
        engine: TradingEngine,
        store: Store,
        journal: Journal | MemoryJournal,
        warmed: int,
        bars: int,
        quotes: int,
        runtime_s: float,
    ) -> BacktestResult:
        cash = self.config.backtest.starting_cash
        books: dict[str, BookResult] = {}
        for name, book in sorted(engine.books.items()):
            curve = store.equity_curve(name)
            books[name] = BookResult(
                book=name,
                starting_cash=float(cash),
                equity=equity_stats(curve, engine.calendar.trading_day, cash),
                trades=trade_stats(store.trades(book=name)),
                financing=float(store.cash_events_total(name, "FINANCING")),
                open_positions=len(book.ledger.open_positions()),
                curve=tuple(curve),
            )
        strategies: dict[str, StrategyResult] = {}
        for sid, profile in sorted(engine.profiles.items()):
            trades = store.trades(book=profile.book, strategy_id=sid)
            counts = store.decision_counts(profile.book, sid)
            approved = counts.pop("", 0)
            _frac, dd_abs, _underwater = drawdown([(self.start, 0.0), *realized_curve(trades, 0.0)])
            strategies[sid] = StrategyResult(
                strategy_id=sid,
                book=profile.book,
                trades=trade_stats(trades),
                realized_drawdown=dd_abs,
                entries_approved=approved,
                entries_rejected=sum(counts.values()),
                reject_codes=dict(sorted(counts.items())),
                health=engine.health.state(sid).value,
            )
        alerts: dict[str, int] = {}
        if isinstance(self.notifier, CollectingNotifier):
            for alert in self.notifier.alerts:
                alerts[alert.code] = alerts.get(alert.code, 0) + 1
        return BacktestResult(
            policy_version=config_hash(self.config),
            start=self.start,
            end=self.end,
            warmup_bars=warmed,
            bars=bars,
            quotes=quotes,
            runtime_s=runtime_s,
            books=books,
            strategies=strategies,
            journal_hash=journal.last_hash,
            journal_records=journal.seq,
            counters=dict(sorted(engine.counters.items())),
            data_rejects={f"{s}:{r}": n for (s, r), n in sorted(engine.guard.stats.items())},
            halts=tuple(h.key for h in engine.halts.active()),
            alerts=dict(sorted(alerts.items())),
            warnings=tuple(self.warnings),
            trades=tuple(store.trades()),
        )


async def run_backtest(
    config: AppConfig,
    data: Mapping[str, Sequence[Bar]],
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    journal_dir: Path | None = None,
    stage: RolloutStage | None = None,
    progress: Callable[[datetime, int, int], None] | None = None,
) -> BacktestResult:
    runner = BacktestRunner(
        config, data, start=start, end=end, journal_dir=journal_dir, stage=stage, progress=progress
    )
    return await runner.run()
