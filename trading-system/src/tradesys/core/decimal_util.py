"""Exact decimal helpers.

Ledger quantities (order sizes, fill prices, cash) are :class:`~decimal.Decimal` so
that partial-fill accounting and broker reconciliation are exact.  Market data and
indicator maths stay in ``float``; the boundary between the two worlds is crossed
only through the helpers in this module and :class:`~tradesys.core.instruments.Instrument`.
"""

from __future__ import annotations

import math
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, ROUND_UP, Decimal

ZERO = Decimal(0)
ONE = Decimal(1)

__all__ = [
    "ONE",
    "ROUND_DOWN",
    "ROUND_HALF_EVEN",
    "ROUND_UP",
    "ZERO",
    "D",
    "fmt",
    "quantize_step",
    "sign",
]


def D(value: Decimal | int | str | float) -> Decimal:
    """Convert to Decimal; floats go through ``repr`` so 0.1 becomes Decimal('0.1')."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        raise TypeError("bool is not a number here")
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"non-finite float: {value!r}")
        return Decimal(repr(value))
    return Decimal(value)


def quantize_step(value: Decimal, step: Decimal, rounding: str = ROUND_DOWN) -> Decimal:
    """Round ``value`` to a multiple of ``step`` (which need not be a power of ten)."""
    if step <= ZERO:
        raise ValueError(f"step must be positive, got {step}")
    return (value / step).to_integral_value(rounding=rounding) * step


def sign(value: Decimal) -> int:
    if value > ZERO:
        return 1
    if value < ZERO:
        return -1
    return 0


def fmt(value: Decimal) -> str:
    """Plain fixed-point rendering (never scientific notation) for wire formats."""
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"
