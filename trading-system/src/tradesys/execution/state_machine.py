"""Order lifecycle state machine.

::

    CREATED --> PENDING_SUBMIT --> SUBMITTED --> PARTIALLY_FILLED --> FILLED
       |              |                |                 |
       |              +----------------+-----------------+--> CANCELED | REJECTED | EXPIRED | FAILED
       +--> CANCELED | REJECTED | FAILED          (REJECTED only before any fill)

``PENDING_SUBMIT`` means "the request may have reached the venue".  An order in
that state is never resubmitted; it is *resolved* by looking it up at the venue.

Terminal states are final for the order's own lifecycle, with one deliberate
exception: an execution reported by the venue is a fact.  A fill that arrives
for an order we had already written off (a cancel that lost the race, a submit
we believed had failed) is still applied, and an order that turns out to be
completely filled is corrected to ``FILLED``.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal

from tradesys.core.decimal_util import ZERO
from tradesys.core.errors import InvalidTransition
from tradesys.core.types import Order, OrderStatus

S = OrderStatus

TRANSITIONS: dict[OrderStatus, frozenset[OrderStatus]] = {
    S.CREATED: frozenset({S.PENDING_SUBMIT, S.CANCELED, S.REJECTED, S.FAILED}),
    S.PENDING_SUBMIT: frozenset(
        {S.SUBMITTED, S.PARTIALLY_FILLED, S.FILLED, S.CANCELED, S.REJECTED, S.EXPIRED, S.FAILED}
    ),
    S.SUBMITTED: frozenset({S.PARTIALLY_FILLED, S.FILLED, S.CANCELED, S.REJECTED, S.EXPIRED, S.FAILED}),
    S.PARTIALLY_FILLED: frozenset({S.FILLED, S.CANCELED, S.EXPIRED, S.FAILED}),
    S.FILLED: frozenset(),
    S.CANCELED: frozenset(),
    S.REJECTED: frozenset(),
    S.EXPIRED: frozenset(),
    S.FAILED: frozenset(),
}


def can_transition(current: OrderStatus, new: OrderStatus) -> bool:
    return new in TRANSITIONS[current]


def transition(order: Order, new: OrderStatus, ts: datetime, reason: str = "") -> OrderStatus:
    """Move ``order`` to ``new``.  Returns the previous status; raises on an illegal move."""
    previous = order.status
    if new is previous:
        return previous
    if not can_transition(previous, new):
        raise InvalidTransition(f"order {order.order_id}: {previous.value} -> {new.value} is not allowed")
    order.status = new
    order.updated_ts = ts
    order.version += 1
    if reason:
        order.reason = reason
    return previous


def apply_fill(order: Order, qty: Decimal, price: Decimal, ts: datetime) -> tuple[OrderStatus, bool]:
    """Account one execution on the order.

    Returns ``(previous_status, anomalous)``.  ``anomalous`` is True when the fill
    contradicts what we believed: it arrived on a terminal order, or it overfills.
    The execution is applied regardless - the venue's report is the truth.
    """
    if qty <= ZERO:
        raise ValueError("fill quantity must be positive")
    previous = order.status
    was_terminal = previous.is_terminal
    filled_before = order.filled_qty
    order.filled_qty = filled_before + qty
    if order.avg_fill_price is None or filled_before == ZERO:
        order.avg_fill_price = price
    else:
        order.avg_fill_price = (order.avg_fill_price * filled_before + price * qty) / order.filled_qty
    order.updated_ts = ts
    order.version += 1
    overfilled = order.filled_qty > order.qty
    if order.filled_qty >= order.qty:
        order.status = S.FILLED
    elif not was_terminal:
        order.status = S.PARTIALLY_FILLED
    # A partial fill on an already-terminal order keeps its terminal status.
    return previous, was_terminal or overfilled
