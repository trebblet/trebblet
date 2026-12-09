"""Instrument specifications and currency conversion."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from tradesys.core.decimal_util import ONE, ROUND_DOWN, ROUND_HALF_EVEN, D, quantize_step
from tradesys.core.errors import ConversionUnavailable


class AssetClass(StrEnum):
    FX = "fx"
    METAL = "metal"
    CFD = "cfd"
    CRYPTO = "crypto"


@dataclass(frozen=True, slots=True)
class Instrument:
    """Static trading specification of one symbol.

    Symbols are written ``BASE_QUOTE`` (``EUR_USD``, ``XAU_USD``, ``SPX500_USD``).
    One unit of quantity is ``contract_size`` units of the base asset, priced in
    the quote currency.
    """

    symbol: str
    base_ccy: str
    quote_ccy: str
    asset_class: AssetClass
    pip_size: Decimal
    price_precision: int
    qty_step: Decimal
    min_qty: Decimal
    max_qty: Decimal
    #: Fraction of notional required as margin (0.02 = 50:1).
    margin_rate: Decimal
    contract_size: Decimal = ONE
    #: Correlation / concentration bucket, e.g. "usd_majors".
    group: str = ""

    @staticmethod
    def split_symbol(symbol: str) -> tuple[str, str]:
        base, sep, quote = symbol.rpartition("_")
        if not sep or not base or not quote:
            raise ValueError(f"symbol must look like BASE_QUOTE, got {symbol!r}")
        return base, quote

    @property
    def tick_size(self) -> Decimal:
        return ONE.scaleb(-self.price_precision)

    @property
    def base_is_currency(self) -> bool:
        return self.asset_class is AssetClass.FX

    def price(self, value: float | Decimal | str, rounding: str = ROUND_HALF_EVEN) -> Decimal:
        """Convert a price into a Decimal on the instrument's tick grid."""
        return D(value).quantize(self.tick_size, rounding=rounding)

    def qty_floor(self, value: float | Decimal) -> Decimal:
        """Round a quantity *down* to the lot step.  Risk is never rounded up."""
        if isinstance(value, float) and value <= 0:
            return D(0)
        return quantize_step(D(value), self.qty_step, ROUND_DOWN)

    def is_valid_qty(self, qty: Decimal) -> bool:
        return (
            qty >= self.min_qty
            and qty <= self.max_qty
            and quantize_step(qty, self.qty_step, ROUND_DOWN) == qty
        )

    def pips(self, price_delta: float) -> float:
        return price_delta / float(self.pip_size)

    def from_pips(self, pips: float) -> float:
        return pips * float(self.pip_size)

    def notional_quote(self, qty: Decimal, price: Decimal) -> Decimal:
        """Absolute notional in the quote currency."""
        return abs(qty) * price * self.contract_size


class FxRates:
    """Latest conversion rates derived from the mids of the traded symbols.

    A conversion is resolved through a direct pair, its inverse, or one
    intermediate currency.  When no path exists :class:`ConversionUnavailable`
    is raised and the caller must fail safe: an amount is never guessed.
    """

    def __init__(
        self,
        account_ccy: str,
        instruments: Mapping[str, Instrument],
        static_rates: Mapping[str, float] | None = None,
    ) -> None:
        self.account_ccy = account_ccy
        self._mid: dict[str, float] = {}
        # currency -> [(other currency, symbol, inverted)]
        self._edges: dict[str, list[tuple[str, str, bool]]] = {}
        for symbol in sorted(instruments):
            inst = instruments[symbol]
            self._edges.setdefault(inst.base_ccy, []).append((inst.quote_ccy, symbol, False))
            self._edges.setdefault(inst.quote_ccy, []).append((inst.base_ccy, symbol, True))
        self._static: dict[tuple[str, str], float] = {}
        for pair, value in sorted((static_rates or {}).items()):
            base, quote = Instrument.split_symbol(pair)
            if value <= 0:
                raise ValueError(f"static rate for {pair} must be positive")
            self._static[(base, quote)] = float(value)
            self._static[(quote, base)] = 1.0 / float(value)

    def update(self, symbol: str, mid: float) -> None:
        if mid > 0:
            self._mid[symbol] = mid

    def _edge_rate(self, symbol: str, inverted: bool) -> float | None:
        mid = self._mid.get(symbol)
        if mid is None:
            return None
        return 1.0 / mid if inverted else mid

    def _direct(self, from_ccy: str, to_ccy: str) -> float | None:
        for other, symbol, inverted in self._edges.get(from_ccy, ()):
            if other == to_ccy:
                rate = self._edge_rate(symbol, inverted)
                if rate is not None:
                    return rate
        return self._static.get((from_ccy, to_ccy))

    def rate(self, from_ccy: str, to_ccy: str) -> float:
        """Units of ``to_ccy`` per one unit of ``from_ccy``."""
        if from_ccy == to_ccy:
            return 1.0
        direct = self._direct(from_ccy, to_ccy)
        if direct is not None:
            return direct
        for via, symbol, inverted in self._edges.get(from_ccy, ()):
            first = self._edge_rate(symbol, inverted)
            if first is None:
                continue
            second = self._direct(via, to_ccy)
            if second is not None:
                return first * second
        raise ConversionUnavailable(f"no rate path {from_ccy}->{to_ccy}")

    def has_rate(self, from_ccy: str, to_ccy: str) -> bool:
        try:
            self.rate(from_ccy, to_ccy)
        except ConversionUnavailable:
            return False
        return True

    def to_account(self, amount: float, ccy: str) -> float:
        return amount * self.rate(ccy, self.account_ccy)

    def to_account_decimal(self, amount: Decimal, ccy: str) -> Decimal:
        if ccy == self.account_ccy:
            return amount
        return amount * D(round(self.rate(ccy, self.account_ccy), 12))

    @staticmethod
    def resolvable(
        account_ccy: str,
        instruments: Mapping[str, Instrument],
        static_rates: Mapping[str, float] | None = None,
    ) -> list[str]:
        """Return the symbols whose quote currency could never be converted.

        Used by config validation: every instrument's PnL must be expressible in
        the account currency using the configured symbols alone.
        """
        probe = FxRates(account_ccy, instruments, static_rates)
        for symbol in instruments:
            probe.update(symbol, 1.0)
        return sorted(s for s, inst in instruments.items() if not probe.has_rate(inst.quote_ccy, account_ccy))


def currencies_of(instruments: Iterable[Instrument]) -> set[str]:
    out: set[str] = set()
    for inst in instruments:
        out.add(inst.quote_ccy)
        if inst.base_is_currency:
            out.add(inst.base_ccy)
    return out
