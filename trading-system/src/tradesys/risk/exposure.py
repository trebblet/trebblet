"""Portfolio exposure snapshot used by the gatekeeper.

Open positions *and* working entry orders are counted: an entry that has been
approved but not yet filled already reserves its exposure and its risk, so two
signals arriving back to back cannot both squeeze under the same cap.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from tradesys.core.errors import ConversionUnavailable
from tradesys.core.instruments import Instrument
from tradesys.core.types import Side
from tradesys.data.market_state import MarketState
from tradesys.portfolio.ledger import Ledger


@dataclass(frozen=True, slots=True)
class PendingEntry:
    """A working (not yet fully filled) entry order."""

    strategy_id: str
    symbol: str
    side: Side
    qty: Decimal
    price: Decimal | None
    stop: Decimal | None


@dataclass(frozen=True, slots=True)
class RiskLeg:
    strategy_id: str
    symbol: str
    direction: int
    #: Account-currency loss from the current price to the stop.
    risk: float
    pending: bool


@dataclass(slots=True)
class Exposure:
    equity: float
    gross: float = 0.0
    #: Sum of signed notionals (long minus short).
    net: float = 0.0
    symbol_gross: dict[str, float] = field(default_factory=dict)
    symbol_net: dict[str, float] = field(default_factory=dict)
    #: Signed exposure per currency (or asset, for non-FX bases) in account currency.
    currency: dict[str, float] = field(default_factory=dict)
    group: dict[str, float] = field(default_factory=dict)
    #: Gross notional per (strategy, symbol).
    bucket: dict[tuple[str, str], float] = field(default_factory=dict)
    margin_used: float = 0.0
    open_risk: float = 0.0
    legs: list[RiskLeg] = field(default_factory=list)
    open_keys: set[tuple[str, str]] = field(default_factory=set)
    pending_keys: set[tuple[str, str]] = field(default_factory=set)
    #: Symbols that could not be valued; entries must fail safe while any exist.
    unpriced: list[str] = field(default_factory=list)

    def count_total(self) -> int:
        return len(self.open_keys | self.pending_keys)

    def count_strategy(self, strategy_id: str) -> int:
        return sum(1 for sid, _ in self.open_keys | self.pending_keys if sid == strategy_id)

    def count_symbol(self, symbol: str) -> int:
        return sum(1 for _, sym in self.open_keys | self.pending_keys if sym == symbol)


def build_exposure(
    ledger: Ledger,
    pending: Sequence[PendingEntry],
    market: MarketState,
    instruments: Mapping[str, Instrument],
    *,
    default_stop_pct: float,
) -> Exposure:
    """Aggregate positions and pending entries into the numbers the caps compare.

    ``default_stop_pct`` is the loss assumed for a leg that has no stop: such a
    leg should not exist, so it is charged pessimistically rather than ignored.
    """
    exposure = Exposure(equity=float(ledger.equity()))
    account = ledger.account_ccy
    symbol_net_qty_notional: dict[str, float] = {}

    def add(
        strategy_id: str, symbol: str, qty: float, price: float, stop: float | None, is_pending: bool
    ) -> None:
        inst = instruments.get(symbol)
        if inst is None or qty == 0.0 or price <= 0.0:
            return
        try:
            rate = market.fx.rate(inst.quote_ccy, account)
        except ConversionUnavailable:
            exposure.unpriced.append(symbol)
            return
        direction = 1 if qty > 0 else -1
        notional = abs(qty) * price * float(inst.contract_size) * rate
        signed = direction * notional
        exposure.gross += notional
        exposure.net += signed
        exposure.symbol_gross[symbol] = exposure.symbol_gross.get(symbol, 0.0) + notional
        exposure.symbol_net[symbol] = exposure.symbol_net.get(symbol, 0.0) + signed
        symbol_net_qty_notional[symbol] = symbol_net_qty_notional.get(symbol, 0.0) + signed
        key = (strategy_id, symbol)
        exposure.bucket[key] = exposure.bucket.get(key, 0.0) + notional
        if inst.group:
            exposure.group[inst.group] = exposure.group.get(inst.group, 0.0) + notional
        exposure.currency[inst.base_ccy] = exposure.currency.get(inst.base_ccy, 0.0) + signed
        if inst.base_is_currency:
            exposure.currency[inst.quote_ccy] = exposure.currency.get(inst.quote_ccy, 0.0) - signed
        if stop is not None and stop > 0.0:
            distance = max((price - stop) * direction, 0.0)
        else:
            distance = price * default_stop_pct / 100.0
        risk = distance * abs(qty) * float(inst.contract_size) * rate
        exposure.open_risk += risk
        exposure.legs.append(RiskLeg(strategy_id, symbol, direction, risk, is_pending))
        (exposure.pending_keys if is_pending else exposure.open_keys).add(key)

    for pos in ledger.open_positions():
        mark = market.mid(pos.symbol)
        price = mark if mark is not None else float(pos.avg_price)
        add(
            pos.strategy_id,
            pos.symbol,
            float(pos.qty),
            price,
            float(pos.stop_loss) if pos.stop_loss is not None else None,
            False,
        )
    for entry in pending:
        mark = market.mid(entry.symbol)
        price = float(entry.price) if entry.price is not None else (mark if mark is not None else 0.0)
        if price <= 0.0:
            exposure.unpriced.append(entry.symbol)
            continue
        add(
            entry.strategy_id,
            entry.symbol,
            float(entry.qty) * entry.side.sign,
            price,
            float(entry.stop) if entry.stop is not None else None,
            True,
        )

    for symbol, signed in symbol_net_qty_notional.items():
        exposure.margin_used += abs(signed) * float(instruments[symbol].margin_rate)
    return exposure
