"""Book ledger: positions per strategy and symbol, cash and mark-to-market.

The ledger is pure bookkeeping.  It is mutated only by the order manager when a
*real* fill arrives, and by reconciliation when the venue's balance or position
proves the internal record wrong.  All arithmetic is exact (Decimal).
"""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from tradesys.core import ids
from tradesys.core.decimal_util import ZERO, sign
from tradesys.core.errors import ConversionUnavailable
from tradesys.core.instruments import FxRates, Instrument
from tradesys.core.types import ClosedTrade, Fill, Order, OrderRole, Position, Quote, Side

PositionKey = tuple[str, str]  # (strategy_id, symbol)

_EXIT_REASON = {
    OrderRole.STOP_LOSS: "stop_loss",
    OrderRole.TAKE_PROFIT: "take_profit",
}


@dataclass(frozen=True, slots=True)
class FillEffect:
    """What one fill did to the ledger."""

    position: Position | None
    #: Account-currency PnL realised by this fill, before commission.
    realized: Decimal
    closed_qty: Decimal
    opened: bool
    closed_trade: ClosedTrade | None


class Ledger:
    def __init__(
        self,
        book: str,
        account_ccy: str,
        instruments: Mapping[str, Instrument],
        fx: FxRates,
        starting_cash: Decimal,
    ) -> None:
        self.book = book
        self.account_ccy = account_ccy
        self._instruments = instruments
        self._fx = fx
        self.cash: Decimal = starting_cash
        self.positions: dict[PositionKey, Position] = {}
        self.realized_total: Decimal = ZERO
        self.fees_total: Decimal = ZERO
        #: Cash movements that were not trading PnL (financing, transfers, drift heals).
        self.adjustments_total: Decimal = ZERO

    # -- queries ------------------------------------------------------------

    def position(self, strategy_id: str, symbol: str) -> Position | None:
        pos = self.positions.get((strategy_id, symbol))
        return pos if pos is not None and pos.qty != ZERO else None

    def open_positions(self) -> list[Position]:
        return [self.positions[k] for k in sorted(self.positions) if self.positions[k].qty != ZERO]

    def net_qty(self, symbol: str) -> Decimal:
        total = ZERO
        for (_sid, sym), pos in self.positions.items():
            if sym == symbol:
                total += pos.qty
        return total

    def symbols_held(self) -> list[str]:
        return sorted({p.symbol for p in self.positions.values() if p.qty != ZERO})

    def unrealized(self) -> Decimal:
        total = ZERO
        for pos in self.positions.values():
            total += pos.unrealized_pnl
        return total

    def equity(self) -> Decimal:
        return self.cash + self.unrealized()

    def strategy_unrealized(self, strategy_id: str) -> Decimal:
        total = ZERO
        for (sid, _sym), pos in self.positions.items():
            if sid == strategy_id:
                total += pos.unrealized_pnl
        return total

    def strategy_open_pnl(self, strategy_id: str) -> Decimal:
        """Everything the strategy's open positions have made or lost so far, net of fees.

        Unlike :meth:`strategy_unrealized` this includes what partial closes have already
        realised.  That part reaches the closed-trade totals only when the position is
        flat, so a drawdown measure built on unrealised P&L alone would read a banked
        profit as a loss and would not see a loss that was cut in half.
        """
        total = ZERO
        for (sid, _sym), pos in self.positions.items():
            if sid == strategy_id:
                total += pos.unrealized_pnl + pos.realized_pnl - pos.fees
        return total

    def notional_account(self, symbol: str, qty: Decimal, price: Decimal) -> Decimal:
        """Absolute notional of ``qty`` at ``price`` in the account currency."""
        inst = self._instruments[symbol]
        return self._fx.to_account_decimal(inst.notional_quote(qty, price), inst.quote_ccy)

    # -- mutation -----------------------------------------------------------

    def apply_fill(self, fill: Fill, order: Order) -> FillEffect:
        """Apply one execution.  The caller guarantees the fill was not applied before."""
        inst = self._instruments[fill.symbol]
        key: PositionKey = (fill.strategy_id, fill.symbol)
        signed = fill.qty if fill.side is Side.BUY else -fill.qty
        pos = self.positions.get(key)
        opened = False
        if pos is None:
            pos = self._new_position(fill, order)
            self.positions[key] = pos
            opened = True

        realized = ZERO
        closed_qty = ZERO
        trade: ClosedTrade | None = None
        commission = fill.commission

        if pos.qty == ZERO or sign(pos.qty) == sign(signed):
            self._increase(pos, fill, order, inst, signed)
            self._revalue(pos, inst)
        else:
            held = abs(pos.qty)
            closed_qty = min(fill.qty, held)
            direction = sign(pos.qty)
            pnl_quote = closed_qty * (fill.price - pos.avg_price) * direction * inst.contract_size
            realized = self._fx.to_account_decimal(pnl_quote, inst.quote_ccy)
            pos.realized_pnl += realized
            pos.exit_qty += closed_qty
            pos.exit_notional += closed_qty * fill.price
            pos.fees += commission
            pos.updated_ts = fill.ts
            pos.exit_reason = _EXIT_REASON.get(order.role, order.reason or order.role.value.lower())
            remainder = fill.qty - closed_qty
            pos.qty += closed_qty * (1 if signed > ZERO else -1)
            commission = ZERO  # already attributed to the closing position
            if pos.qty == ZERO:
                trade = self._close(pos, fill.ts, inst)
                del self.positions[key]
                pos = None
                if remainder > ZERO:
                    # The fill crossed through flat: the excess opens a new position.
                    flipped = self._new_position(fill, order, suffix="flip")
                    self.positions[key] = flipped
                    self._increase(
                        flipped, fill, order, inst, remainder * (1 if signed > ZERO else -1), qty=remainder
                    )
                    pos = flipped
                    opened = True
            else:
                # What was closed is in cash now; it must leave the open P&L in the same step,
                # or equity counts it twice until the next quote.
                self._revalue(pos, inst, scale=abs(pos.qty) / held)

        if commission != ZERO and pos is not None:
            pos.fees += commission
        self.cash += realized - fill.commission
        self.realized_total += realized
        self.fees_total += fill.commission
        return FillEffect(
            position=pos, realized=realized, closed_qty=closed_qty, opened=opened, closed_trade=trade
        )

    def _new_position(self, fill: Fill, order: Order, suffix: str = "") -> Position:
        pid = order.position_id if order.position_id and not suffix else None
        if pid is None:
            pid = ids.position_id(
                self.book, fill.strategy_id, fill.symbol, f"{order.order_id}:{fill.fill_id}:{suffix}"
            )
        return Position(
            position_id=pid,
            book=self.book,
            strategy_id=fill.strategy_id,
            symbol=fill.symbol,
            opened_ts=fill.ts,
            updated_ts=fill.ts,
        )

    def _increase(
        self,
        pos: Position,
        fill: Fill,
        order: Order,
        inst: Instrument,
        signed: Decimal,
        qty: Decimal | None = None,
    ) -> None:
        qty = fill.qty if qty is None else qty
        new_qty = pos.qty + signed
        pos.avg_price = (abs(pos.qty) * pos.avg_price + qty * fill.price) / abs(new_qty)
        pos.qty = new_qty
        pos.entry_qty += qty
        pos.entry_notional += qty * fill.price
        pos.updated_ts = fill.ts
        if pos.entry_side is None:
            pos.entry_side = Side.BUY if signed > ZERO else Side.SELL
        if pos.first_fill_ts is None:
            pos.first_fill_ts = fill.ts
            pos.signal_ts = order.signal_ts
        if order.role is OrderRole.ENTRY:
            if pos.stop_loss is None:
                pos.stop_loss = order.protect_stop
            if pos.take_profit is None:
                pos.take_profit = order.protect_take_profit
            if pos.entry_intent_id is None:
                pos.entry_intent_id = order.intent_id
        if order.reference_price is not None:
            pos.entry_slippage += (fill.price - order.reference_price) * fill.side.sign * qty
        stop = order.protect_stop if order.protect_stop is not None else pos.stop_loss
        if stop is not None:
            risk_quote = abs(fill.price - stop) * qty * inst.contract_size
            # Without a conversion rate the R-multiple reads 0; accounting is unaffected.
            with contextlib.suppress(ConversionUnavailable):
                pos.initial_risk += self._fx.to_account_decimal(risk_quote, inst.quote_ccy)

    def _revalue(self, pos: Position, inst: Instrument, scale: Decimal | None = None) -> None:
        """Bring unrealised P&L in line with a quantity or average price that just changed.

        The position is revalued at its last mark.  Before the first mark (or without a
        conversion rate) the previous figure is scaled by ``scale``, the fraction of the
        position that remains, when one is given.
        """
        if pos.qty == ZERO:
            pos.unrealized_pnl = ZERO
            return
        if pos.mark_price is not None:
            pnl_quote = pos.qty * (pos.mark_price - pos.avg_price) * inst.contract_size
            try:
                pos.unrealized_pnl = self._fx.to_account_decimal(pnl_quote, inst.quote_ccy)
            except ConversionUnavailable:
                pass
            else:
                return
        if scale is not None:
            pos.unrealized_pnl *= scale

    def _close(self, pos: Position, ts: datetime, inst: Instrument) -> ClosedTrade:
        entry_price = pos.entry_notional / pos.entry_qty if pos.entry_qty else ZERO
        exit_price = pos.exit_notional / pos.exit_qty if pos.exit_qty else ZERO
        pnl = pos.realized_pnl - pos.fees
        risk = float(pos.initial_risk)
        slippage_pips = float(pos.entry_slippage / pos.entry_qty / inst.pip_size) if pos.entry_qty else 0.0
        latency = (
            (pos.first_fill_ts - pos.signal_ts).total_seconds()
            if pos.first_fill_ts is not None and pos.signal_ts is not None
            else 0.0
        )
        return ClosedTrade(
            trade_id=ids.trade_id(pos.position_id),
            book=self.book,
            strategy_id=pos.strategy_id,
            symbol=pos.symbol,
            side=pos.entry_side or Side.BUY,
            qty=pos.entry_qty,
            entry_price=entry_price,
            exit_price=exit_price,
            opened_ts=pos.opened_ts or ts,
            closed_ts=ts,
            pnl=pnl,
            fees=pos.fees,
            initial_risk=pos.initial_risk,
            r_multiple=float(pnl) / risk if risk > 0 else 0.0,
            slippage_pips=slippage_pips,
            signal_to_fill_s=max(latency, 0.0),
            max_favorable=pos.max_favorable,
            max_adverse=pos.max_adverse,
            exit_reason=pos.exit_reason,
        )

    def mark(self, quote: Quote) -> None:
        """Revalue positions in ``quote.symbol`` at their liquidation side."""
        inst = self._instruments.get(quote.symbol)
        if inst is None:
            return
        for (_sid, symbol), pos in self.positions.items():
            if symbol != quote.symbol or pos.qty == ZERO:
                continue
            mark = inst.price(quote.bid if pos.qty > ZERO else quote.ask)
            pnl_quote = pos.qty * (mark - pos.avg_price) * inst.contract_size
            try:
                unrealized = self._fx.to_account_decimal(pnl_quote, inst.quote_ccy)
            except ConversionUnavailable:
                continue
            pos.mark_price = mark
            pos.unrealized_pnl = unrealized
            if unrealized > pos.max_favorable:
                pos.max_favorable = unrealized
            if unrealized < pos.max_adverse:
                pos.max_adverse = unrealized

    def set_protection(
        self, strategy_id: str, symbol: str, *, stop_loss: Decimal | None, take_profit: Decimal | None
    ) -> Position | None:
        pos = self.position(strategy_id, symbol)
        if pos is None:
            return None
        pos.stop_loss = stop_loss
        pos.take_profit = take_profit
        return pos

    def adjust_cash(self, amount: Decimal) -> None:
        """Book a non-trading cash movement (financing, transfer, drift heal)."""
        self.cash += amount
        self.adjustments_total += amount

    def force_position_qty(self, strategy_id: str, symbol: str, qty: Decimal) -> None:
        """Reconciliation only: overwrite a position quantity the venue disproved."""
        key = (strategy_id, symbol)
        pos = self.positions.get(key)
        if pos is None:
            return
        if qty == ZERO:
            del self.positions[key]
            return
        scale = abs(qty) / abs(pos.qty) if pos.qty != ZERO and sign(qty) == sign(pos.qty) else None
        pos.qty = qty
        inst = self._instruments.get(symbol)
        if inst is not None:
            self._revalue(pos, inst, scale=scale)

    def restore(self, cash: Decimal, positions: list[Position]) -> None:
        """Load persisted state at startup."""
        self.cash = cash
        self.positions = {(p.strategy_id, p.symbol): p for p in positions if p.qty != ZERO}
