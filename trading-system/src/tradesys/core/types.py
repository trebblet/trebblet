"""Core domain types shared by every layer.

Conventions
-----------
* Timestamps are timezone-aware UTC datetimes.
* Market data and analytics use ``float``; anything that lands in the ledger
  (order quantity, fill price, cash) is ``Decimal``.
* Quantities on orders and fills are unsigned with an explicit :class:`Side`;
  position quantities are signed (positive long, negative short).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from enum import IntEnum, StrEnum

from tradesys.core.decimal_util import ZERO
from tradesys.core.timeutil import to_ms

# ---------------------------------------------------------------------------
# enums
# ---------------------------------------------------------------------------


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"

    @property
    def sign(self) -> int:
        return 1 if self is Side.BUY else -1

    @property
    def opposite(self) -> Side:
        return Side.SELL if self is Side.BUY else Side.BUY

    @staticmethod
    def of_signed(qty: Decimal | int | float) -> Side:
        if qty == 0:
            raise ValueError("zero quantity has no side")
        return Side.BUY if qty > 0 else Side.SELL


class Timeframe(StrEnum):
    M1 = "M1"
    M5 = "M5"
    M15 = "M15"
    M30 = "M30"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"

    @property
    def seconds(self) -> int:
        return _TIMEFRAME_SECONDS[self]


_TIMEFRAME_SECONDS: dict[Timeframe, int] = {
    Timeframe.M1: 60,
    Timeframe.M5: 300,
    Timeframe.M15: 900,
    Timeframe.M30: 1800,
    Timeframe.H1: 3600,
    Timeframe.H4: 14_400,
    Timeframe.D1: 86_400,
}


class EventKind(StrEnum):
    QUOTE = "QUOTE"
    #: An in-progress bar. Never appended to history, never a signal input.
    BAR_FORMING = "BAR_FORMING"
    #: A completed bar. The only event strategies may derive signals from.
    BAR_CLOSED = "BAR_CLOSED"


class Regime(StrEnum):
    TREND_HIGH_VOL = "TREND_HIGH_VOL"
    TREND_LOW_VOL = "TREND_LOW_VOL"
    RANGE_BOUND = "RANGE_BOUND"
    CHOP_NO_TRADE = "CHOP_NO_TRADE"
    NEWS_BLACKOUT = "NEWS_BLACKOUT"
    #: Not enough history yet. Treated as "do not open risk".
    UNKNOWN = "UNKNOWN"


class IntentType(StrEnum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    REDUCE = "REDUCE"
    MODIFY_PROTECTION = "MODIFY_PROTECTION"

    @property
    def is_risk_increasing(self) -> bool:
        return self is IntentType.ENTRY


class OrderType(StrEnum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"


class TimeInForce(StrEnum):
    GTC = "GTC"
    IOC = "IOC"
    FOK = "FOK"


class OrderRole(StrEnum):
    ENTRY = "ENTRY"
    EXIT = "EXIT"
    STOP_LOSS = "STOP_LOSS"
    TAKE_PROFIT = "TAKE_PROFIT"
    #: Emergency close issued by the system itself (kill switch, orphan protection).
    FLATTEN = "FLATTEN"

    @property
    def is_protective(self) -> bool:
        return self in (OrderRole.STOP_LOSS, OrderRole.TAKE_PROFIT)

    @property
    def is_reducing(self) -> bool:
        return self is not OrderRole.ENTRY


class OrderStatus(StrEnum):
    CREATED = "CREATED"
    PENDING_SUBMIT = "PENDING_SUBMIT"
    SUBMITTED = "SUBMITTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"
    FAILED = "FAILED"

    @property
    def is_terminal(self) -> bool:
        return self in _TERMINAL_STATUSES

    @property
    def is_working(self) -> bool:
        """Acknowledged by the venue and still able to fill."""
        return self in (OrderStatus.SUBMITTED, OrderStatus.PARTIALLY_FILLED)


_TERMINAL_STATUSES = frozenset(
    {
        OrderStatus.FILLED,
        OrderStatus.CANCELED,
        OrderStatus.REJECTED,
        OrderStatus.EXPIRED,
        OrderStatus.FAILED,
    }
)


class RiskAction(StrEnum):
    APPROVED = "APPROVED"
    RESIZED = "RESIZED"
    REJECTED = "REJECTED"


class StrategyMode(StrEnum):
    """Which book a strategy trades in."""

    SHADOW = "shadow"
    PAPER = "paper"
    LIVE = "live"


class RolloutStage(StrEnum):
    """Autonomy stage of a strategy inside the live book."""

    GUARDED = "guarded"
    FULL = "full"


class HealthState(StrEnum):
    HEALTHY = "HEALTHY"
    DEGRADED = "DEGRADED"
    PROBATION = "PROBATION"
    QUARANTINED = "QUARANTINED"


class HaltLevel(IntEnum):
    """Severity ladder of the system safe modes (higher wins)."""

    NONE = 0
    HALT_NEW_ENTRIES = 1
    HALT_ENTRIES_TODAY = 2
    EMERGENCY_HALT = 3
    FLATTEN_AND_HALT = 4


class HaltScope(StrEnum):
    GLOBAL = "GLOBAL"
    BOOK = "BOOK"
    STRATEGY = "STRATEGY"
    SYMBOL = "SYMBOL"


class HaltClear(StrEnum):
    #: Only an operator (CLI / API / alert command) can clear it.
    MANUAL = "MANUAL"
    #: Cleared automatically at the next trading-day rollover.
    NEXT_TRADING_DAY = "NEXT_TRADING_DAY"
    #: Cleared by the component that raised it once the condition is healthy again.
    CONDITION = "CONDITION"


class Severity(IntEnum):
    DEBUG = 10
    INFO = 20
    WARNING = 30
    ERROR = 40
    CRITICAL = 50


# ---------------------------------------------------------------------------
# market data
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Quote:
    symbol: str
    ts: datetime
    bid: float
    ask: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread(self) -> float:
        return self.ask - self.bid


@dataclass(frozen=True, slots=True)
class Bar:
    """An OHLC bar of mid prices.  ``close_ts`` is exclusive: ``open_ts + timeframe``."""

    symbol: str
    timeframe: Timeframe
    open_ts: datetime
    close_ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    is_closed: bool = True
    #: Built from an incomplete set of base bars (a data gap fell inside the bucket).
    partial: bool = False


@dataclass(frozen=True, slots=True)
class MarketEvent:
    """The single envelope every piece of market data travels in."""

    kind: EventKind
    symbol: str
    #: Event time: the quote time, or the bar close time for bar events.
    ts: datetime
    #: Clock time at which the system ingested the event.
    received_ts: datetime
    quote: Quote | None = None
    bar: Bar | None = None
    source: str = ""
    #: Accepted for history continuity only; too old to open new risk on.
    late: bool = False

    def __post_init__(self) -> None:
        if self.kind is EventKind.QUOTE:
            if self.quote is None or self.bar is not None:
                raise ValueError("QUOTE events carry exactly a quote")
        else:
            if self.bar is None or self.quote is not None:
                raise ValueError("bar events carry exactly a bar")
            if self.bar.is_closed != (self.kind is EventKind.BAR_CLOSED):
                raise ValueError("bar.is_closed disagrees with the event kind")

    @property
    def timeframe(self) -> Timeframe | None:
        return self.bar.timeframe if self.bar is not None else None

    @property
    def correlation_id(self) -> str:
        """Deterministic id tying every downstream record back to this event."""
        if self.bar is not None:
            tag = "bar" if self.bar.is_closed else "fbar"
            return f"{tag}:{self.symbol}:{self.bar.timeframe.value}:{to_ms(self.bar.close_ts)}"
        return f"q:{self.symbol}:{to_ms(self.ts)}"

    @staticmethod
    def from_quote(quote: Quote, received_ts: datetime, source: str = "") -> MarketEvent:
        return MarketEvent(EventKind.QUOTE, quote.symbol, quote.ts, received_ts, quote=quote, source=source)

    @staticmethod
    def from_bar(bar: Bar, received_ts: datetime, source: str = "", late: bool = False) -> MarketEvent:
        kind = EventKind.BAR_CLOSED if bar.is_closed else EventKind.BAR_FORMING
        return MarketEvent(kind, bar.symbol, bar.close_ts, received_ts, bar=bar, source=source, late=late)


@dataclass(frozen=True, slots=True)
class RegimeState:
    symbol: str
    timeframe: Timeframe
    ts: datetime
    regime: Regime
    #: +1 uptrend, -1 downtrend, 0 none (from +DI / -DI).
    trend_direction: int = 0
    adx: float | None = None
    atr: float | None = None
    #: ATR as a fraction of price.
    atr_pct: float | None = None
    #: Rank of the current ATR% inside the lookback window, 0..1.
    atr_percentile: float | None = None
    #: Annualised realised volatility of log returns.
    realized_vol: float | None = None
    spread_pips: float | None = None
    spread_ok: bool = True
    bars_in_regime: int = 0
    reason: str = ""

    @property
    def tradeable(self) -> bool:
        return self.regime not in (Regime.CHOP_NO_TRADE, Regime.NEWS_BLACKOUT, Regime.UNKNOWN)


# ---------------------------------------------------------------------------
# intents and risk decisions
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TradeIntent:
    """A strategy's *proposal*.  It carries no size and no authority.

    ``side`` is the side of the order the intent implies: BUY to open a long or
    to close a short, SELL to open a short or to close a long.
    """

    intent_id: str
    idempotency_key: str
    correlation_id: str
    strategy_id: str
    symbol: str
    timeframe: Timeframe
    bar_close_ts: datetime
    created_ts: datetime
    intent_type: IntentType
    side: Side
    order_type: OrderType = OrderType.MARKET
    #: Limit / stop trigger for resting entries; ignored for market orders.
    entry_price: float | None = None
    #: Protective stop. Mandatory for ENTRY; the new stop for MODIFY_PROTECTION.
    stop_loss: float | None = None
    take_profit: float | None = None
    #: Fraction of the position to close for REDUCE (0 < f < 1).
    reduce_fraction: float | None = None
    #: Lifetime of a resting entry order, in seconds.
    ttl_s: int | None = None
    #: Optional 0..1 conviction. The risk engine may scale *down* by it, never up.
    confidence: float = 1.0
    reason: str = ""
    meta: Mapping[str, float | str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class RiskCheck:
    """Outcome of one control inside the gatekeeper, kept for the audit trail."""

    name: str
    passed: bool
    code: str = "OK"
    detail: str = ""
    value: float | None = None
    limit: float | None = None
    #: Size multiplier contributed by a scaling control (1.0 = no change).
    multiplier: float = 1.0


@dataclass(frozen=True, slots=True)
class RiskDecision:
    decision_id: str
    intent_id: str
    book: str
    strategy_id: str
    symbol: str
    ts: datetime
    action: RiskAction
    side: Side
    #: Quantity the OMS is authorised to work. Zero when rejected.
    approved_qty: Decimal
    #: Quantity the sizing model asked for before caps were applied.
    requested_qty: Decimal
    #: Account-currency loss if the stop is hit at the approved size.
    risk_amount: float
    reference_price: Decimal | None
    stop_loss: Decimal | None
    take_profit: Decimal | None
    checks: tuple[RiskCheck, ...]
    reject_code: str | None = None
    reason: str = ""
    equity: float = 0.0
    policy_version: str = ""

    @property
    def approved(self) -> bool:
        return self.action is not RiskAction.REJECTED


# ---------------------------------------------------------------------------
# orders, fills, positions
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Order:
    """Mutable order aggregate.  Only the OMS mutates it, via the state machine.

    ``order_id`` doubles as the client order id sent to the venue: it is derived
    deterministically from the originating idempotency key, so a retried
    submission is recognisable by both sides.
    """

    order_id: str
    idempotency_key: str
    book: str
    strategy_id: str
    symbol: str
    side: Side
    order_type: OrderType
    role: OrderRole
    qty: Decimal
    created_ts: datetime
    updated_ts: datetime
    tif: TimeInForce = TimeInForce.GTC
    limit_price: Decimal | None = None
    stop_price: Decimal | None = None
    reduce_only: bool = False
    status: OrderStatus = OrderStatus.CREATED
    filled_qty: Decimal = ZERO
    avg_fill_price: Decimal | None = None
    broker_order_id: str | None = None
    intent_id: str | None = None
    correlation_id: str = ""
    position_id: str | None = None
    #: Protection plan carried by an entry order and adopted by its position.
    protect_stop: Decimal | None = None
    protect_take_profit: Decimal | None = None
    #: Price expected at decision time; the baseline for slippage measurement.
    reference_price: Decimal | None = None
    #: Bar close that produced the signal; the baseline for signal-to-fill latency.
    signal_ts: datetime | None = None
    submitted_ts: datetime | None = None
    expire_ts: datetime | None = None
    cancel_requested: bool = False
    submit_attempts: int = 0
    reason: str = ""
    version: int = 0

    @property
    def remaining_qty(self) -> Decimal:
        return self.qty - self.filled_qty

    @property
    def is_terminal(self) -> bool:
        return self.status.is_terminal

    @property
    def is_working(self) -> bool:
        return self.status.is_working

    @property
    def is_open(self) -> bool:
        """Not yet terminal: may still reach, or already rests at, the venue."""
        return not self.status.is_terminal


@dataclass(frozen=True, slots=True)
class Fill:
    """One execution.  ``fill_id`` is the venue's id and the idempotency handle."""

    fill_id: str
    order_id: str
    broker_order_id: str
    book: str
    strategy_id: str
    symbol: str
    side: Side
    qty: Decimal
    price: Decimal
    #: Account-currency commission, as a positive cost.
    commission: Decimal
    ts: datetime
    role: OrderRole = OrderRole.ENTRY


@dataclass(slots=True)
class Position:
    """A strategy's net position in one symbol inside one book."""

    position_id: str
    book: str
    strategy_id: str
    symbol: str
    qty: Decimal = ZERO
    avg_price: Decimal = ZERO
    #: Side of the fills that opened the position (kept after it is flat again).
    entry_side: Side | None = None
    opened_ts: datetime | None = None
    updated_ts: datetime | None = None
    stop_loss: Decimal | None = None
    take_profit: Decimal | None = None
    #: Bumped whenever protective orders are re-issued; feeds their client ids.
    protection_generation: int = 0
    entry_intent_id: str | None = None
    #: Account-currency risk to the initial stop, accumulated over entry fills.
    initial_risk: Decimal = ZERO
    realized_pnl: Decimal = ZERO
    fees: Decimal = ZERO
    #: Quantity-weighted bookkeeping for the round-trip record.
    entry_qty: Decimal = ZERO
    entry_notional: Decimal = ZERO
    exit_qty: Decimal = ZERO
    exit_notional: Decimal = ZERO
    #: Sum over entry fills of (fill - reference) in adverse price units * qty.
    entry_slippage: Decimal = ZERO
    signal_ts: datetime | None = None
    first_fill_ts: datetime | None = None
    mark_price: Decimal | None = None
    unrealized_pnl: Decimal = ZERO
    #: Extremes of unrealised PnL in account currency while open.
    max_favorable: Decimal = ZERO
    max_adverse: Decimal = ZERO
    exit_reason: str = ""

    @property
    def is_flat(self) -> bool:
        return self.qty == ZERO

    @property
    def side(self) -> Side | None:
        if self.qty == ZERO:
            return None
        return Side.BUY if self.qty > ZERO else Side.SELL

    @property
    def direction(self) -> int:
        return 0 if self.qty == ZERO else (1 if self.qty > ZERO else -1)


@dataclass(frozen=True, slots=True)
class ClosedTrade:
    """A completed round trip, the unit of strategy-health accounting."""

    trade_id: str
    book: str
    strategy_id: str
    symbol: str
    side: Side
    qty: Decimal
    entry_price: Decimal
    exit_price: Decimal
    opened_ts: datetime
    closed_ts: datetime
    #: Net of fees, in account currency.
    pnl: Decimal
    fees: Decimal
    initial_risk: Decimal
    #: pnl / initial_risk; 0 when the initial risk is unknown.
    r_multiple: float
    #: Adverse entry slippage in pips (positive = worse than the reference price).
    slippage_pips: float
    #: Seconds from the signal bar's close to the first entry fill.
    signal_to_fill_s: float
    max_favorable: Decimal = ZERO
    max_adverse: Decimal = ZERO
    exit_reason: str = ""

    @property
    def is_win(self) -> bool:
        return self.pnl > ZERO


# ---------------------------------------------------------------------------
# safe modes
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Halt:
    """One reason the system (or part of it) is refusing to open new risk."""

    key: str
    level: HaltLevel
    scope: HaltScope
    #: Book name, strategy id or symbol depending on ``scope``; "" for GLOBAL.
    target: str
    reason: str
    since: datetime
    clear: HaltClear = HaltClear.MANUAL
    source: str = ""
