"""Strategy contract.

A strategy is intelligence without authority.  It reads validated market state
through a read-only :class:`StrategyContext` and returns
:class:`~tradesys.core.types.TradeIntent` proposals.  It has no handle on the
broker, the order manager, the ledger or the risk state, so it cannot place an
order or loosen a limit even by accident.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from tradesys.core.ids import idempotency_key
from tradesys.core.instruments import Instrument
from tradesys.core.types import (
    Bar,
    EventKind,
    IntentType,
    MarketEvent,
    OrderType,
    Quote,
    Regime,
    RegimeState,
    Side,
    Timeframe,
    TradeIntent,
)
from tradesys.data.history import BarSeries
from tradesys.data.sessions import TradingCalendar


class StrategyParams(BaseModel):
    """Base class for strategy parameter models: strict and immutable."""

    model_config = ConfigDict(extra="forbid", frozen=True)


@dataclass(frozen=True, slots=True)
class PositionView:
    """Read-only snapshot of the strategy's own position in one symbol."""

    qty: float
    avg_price: float
    stop_loss: float | None
    take_profit: float | None
    opened_ts: datetime | None
    unrealized_pnl: float
    initial_risk: float

    @property
    def direction(self) -> int:
        return 0 if self.qty == 0 else (1 if self.qty > 0 else -1)

    @property
    def is_long(self) -> bool:
        return self.qty > 0

    @property
    def is_short(self) -> bool:
        return self.qty < 0


@dataclass(frozen=True, slots=True)
class StrategyContext:
    now: datetime
    instrument: Instrument
    #: Closed bars of the strategy's timeframe for the event's symbol.
    bars: BarSeries
    position: PositionView | None
    #: An entry order of this strategy is already resting or in flight.
    has_working_entry: bool
    quote: Quote | None
    sessions: frozenset[str]
    calendar: TradingCalendar
    #: Indicators are being primed from history; intents are discarded.
    is_warmup: bool
    #: Closed-bar history of another timeframe for the same symbol.
    history: Callable[[Timeframe], BarSeries | None]
    #: When this strategy's latest entry order in the symbol was created, if it ever had one.
    #: It comes from the order records, so it is still known after a restart.
    last_entry_ts: datetime | None = None

    @property
    def flat(self) -> bool:
        return self.position is None or self.position.qty == 0


class Strategy(ABC):
    """Base class every strategy archetype derives from."""

    #: Registry key used in the config (``type:``).
    type_name: ClassVar[str]
    Params: ClassVar[type[StrategyParams]] = StrategyParams
    default_allowed_regimes: ClassVar[frozenset[Regime]] = frozenset()
    #: ``None`` means any session.
    default_allowed_sessions: ClassVar[frozenset[str] | None] = None

    def __init__(
        self,
        strategy_id: str,
        timeframe: Timeframe,
        symbols: Sequence[str],
        params: StrategyParams,
        allowed_regimes: frozenset[Regime] | None = None,
        allowed_sessions: frozenset[str] | None = None,
    ) -> None:
        self.strategy_id = strategy_id
        self.timeframe = timeframe
        self.symbols = tuple(symbols)
        self.params = params
        self.allowed_regimes: frozenset[Regime] = (
            allowed_regimes if allowed_regimes is not None else self.default_allowed_regimes
        )
        self.allowed_sessions: frozenset[str] | None = (
            allowed_sessions if allowed_sessions is not None else self.default_allowed_sessions
        )
        #: Closed bars each symbol's state has absorbed; a symbol is absent until its first bar.
        self._absorbed: dict[str, int] = {}

    # -- contract -----------------------------------------------------------

    @abstractmethod
    def warmup_bars(self) -> int:
        """Closed bars of the strategy timeframe needed before signals are valid."""

    def required_history(self) -> Mapping[Timeframe, int]:
        """Closed bars needed per timeframe (override for multi-timeframe strategies)."""
        return {self.timeframe: self.warmup_bars()}

    def min_history_bars(self) -> int:
        """Closed bars of its own timeframe the strategy must be able to look back over.

        The engine refuses a configuration whose ``data.history_bars`` is smaller:
        a rule that needs more history than is kept would silently never fire.
        """
        return self.warmup_bars()

    def prime(self, bar: Bar) -> None:  # noqa: B027 - optional hook, a no-op by default
        """Absorb one historical bar into the indicator state without proposing anything.

        Called for the bars already in the history when a symbol's state has to be
        (re)built, which happens after a parameter change.  Strategies that keep
        state derived from bars override this together with :meth:`reset`.
        """

    def reset(self) -> None:
        """Forget everything derived from bars; it is rebuilt from history on the next bar."""
        self._absorbed.clear()

    def primed(self, symbol: str) -> bool:
        """Whether ``symbol`` has enough closed bars behind it for an entry to be proposed."""
        return self._absorbed.get(symbol, 0) >= self.warmup_bars()

    @abstractmethod
    def on_bar(
        self, event: MarketEvent, bar: Bar, regime: RegimeState, ctx: StrategyContext
    ) -> list[TradeIntent]:
        """Update indicators with one closed bar and return any intents."""

    def on_market_event(
        self, event: MarketEvent, regime_state: RegimeState, context: StrategyContext
    ) -> list[TradeIntent]:
        """Entry point called by the engine.

        Only closed bars of the strategy's own timeframe reach :meth:`on_bar`.
        Quotes and forming bars are ignored here by construction, which rules
        out intrabar repainting; during warm-up indicators update but every
        intent is discarded.

        Until a symbol has :meth:`warmup_bars` closed bars behind it the strategy
        may still close or protect a position, but it may not open one: an entry
        signal from half-primed indicators is not a signal.
        """
        bar = event.bar
        if event.kind is not EventKind.BAR_CLOSED or bar is None or bar.timeframe is not self.timeframe:
            return []
        absorbed = self._absorbed.get(bar.symbol)
        if absorbed is None:
            # First bar of this symbol since start-up or a parameter change: rebuild from history.
            absorbed = 0
            for past in context.bars:
                if past.close_ts >= bar.close_ts:
                    break
                self.prime(past)
                absorbed += 1
        absorbed += 1
        self._absorbed[bar.symbol] = absorbed
        intents = self.on_bar(event, bar, regime_state, context)
        if context.is_warmup:
            return []
        if absorbed < self.warmup_bars():
            return [intent for intent in intents if intent.intent_type is not IntentType.ENTRY]
        return intents

    def update_params(self, params: StrategyParams) -> None:
        """Hot-reload hook: adopt ``params`` and rebuild indicator state from the bar history."""
        if params != self.params:
            self.params = params
            self.reset()

    # -- gating helpers -----------------------------------------------------

    def regime_allows_entry(self, regime: RegimeState) -> bool:
        return regime.regime in self.allowed_regimes

    def session_allows_entry(self, ctx: StrategyContext) -> bool:
        return self.allowed_sessions is None or bool(self.allowed_sessions & ctx.sessions)

    def may_enter(self, regime: RegimeState, ctx: StrategyContext) -> bool:
        """Cheap pre-filter.  The risk engine re-checks all of this as hard gates."""
        return (
            ctx.flat
            and not ctx.has_working_entry
            and self.regime_allows_entry(regime)
            and self.session_allows_entry(ctx)
        )

    # -- intent builders ----------------------------------------------------

    def _intent(
        self,
        event: MarketEvent,
        bar: Bar,
        intent_type: IntentType,
        side: Side,
        *,
        order_type: OrderType = OrderType.MARKET,
        entry_price: float | None = None,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        reduce_fraction: float | None = None,
        ttl_s: int | None = None,
        confidence: float = 1.0,
        reason: str = "",
        meta: Mapping[str, float | str] | None = None,
    ) -> TradeIntent:
        key = idempotency_key(self.strategy_id, bar.symbol, bar.timeframe, bar.close_ts, side, intent_type)
        return TradeIntent(
            intent_id=key,
            idempotency_key=key,
            correlation_id=event.correlation_id,
            strategy_id=self.strategy_id,
            symbol=bar.symbol,
            timeframe=bar.timeframe,
            bar_close_ts=bar.close_ts,
            created_ts=event.received_ts,
            intent_type=intent_type,
            side=side,
            order_type=order_type,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reduce_fraction=reduce_fraction,
            ttl_s=ttl_s,
            confidence=confidence,
            reason=reason,
            meta=dict(meta or {}),
        )

    def entry(
        self,
        event: MarketEvent,
        bar: Bar,
        side: Side,
        *,
        stop_loss: float,
        take_profit: float | None = None,
        order_type: OrderType = OrderType.MARKET,
        entry_price: float | None = None,
        ttl_s: int | None = None,
        confidence: float = 1.0,
        reason: str = "",
        meta: Mapping[str, float | str] | None = None,
    ) -> TradeIntent:
        return self._intent(
            event,
            bar,
            IntentType.ENTRY,
            side,
            order_type=order_type,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit=take_profit,
            ttl_s=ttl_s,
            confidence=confidence,
            reason=reason,
            meta=meta,
        )

    def exit(self, event: MarketEvent, bar: Bar, position: PositionView, reason: str) -> TradeIntent:
        side = Side.SELL if position.qty > 0 else Side.BUY
        return self._intent(event, bar, IntentType.EXIT, side, reason=reason)

    def modify_protection(
        self,
        event: MarketEvent,
        bar: Bar,
        position: PositionView,
        *,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        reason: str = "",
    ) -> TradeIntent:
        side = Side.SELL if position.qty > 0 else Side.BUY
        return self._intent(
            event,
            bar,
            IntentType.MODIFY_PROTECTION,
            side,
            stop_loss=stop_loss,
            take_profit=take_profit,
            reason=reason,
        )


def bars_since(ctx: StrategyContext, since: datetime | None) -> list[Bar]:
    """Closed bars that ended after ``since`` (e.g. since the position opened)."""
    if since is None:
        return []
    out: list[Bar] = []
    for i in range(len(ctx.bars) - 1, -1, -1):
        bar = ctx.bars[i]
        if bar.close_ts <= since:
            break
        out.append(bar)
    out.reverse()
    return out
