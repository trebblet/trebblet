"""Deterministic identifiers.

Every id is a pure function of the business facts it names, so replaying the same
market data (or retrying after a crash) yields the same ids and the persistence
layer can reject duplicates instead of the trading logic having to remember them.
"""

from __future__ import annotations

import hashlib
from datetime import datetime

from tradesys.core.timeutil import to_ms
from tradesys.core.types import IntentType, OrderRole, Side, Timeframe

_ROLE_CODE: dict[OrderRole, str] = {
    OrderRole.ENTRY: "E",
    OrderRole.EXIT: "X",
    OrderRole.STOP_LOSS: "S",
    OrderRole.TAKE_PROFIT: "T",
    OrderRole.FLATTEN: "F",
}
_CODE_ROLE = {code: role for role, code in _ROLE_CODE.items()}


def _digest(*parts: str, n: int) -> str:
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:n]


def idempotency_key(
    strategy_id: str,
    symbol: str,
    timeframe: Timeframe,
    bar_close_ts: datetime,
    side: Side,
    intent_type: IntentType,
) -> str:
    """Key of a trade intent: at most one per strategy/symbol/bar/side/type."""
    return _digest(
        "intent",
        strategy_id,
        symbol,
        timeframe.value,
        str(to_ms(bar_close_ts)),
        side.value,
        intent_type.value,
        n=32,
    )


def position_id(book: str, strategy_id: str, symbol: str, entry_key: str) -> str:
    return "p" + _digest("position", book, strategy_id, symbol, entry_key, n=23)


def order_id(prefix: str, role: OrderRole, key: str, generation: int = 0) -> str:
    """Client order id: ``<prefix>-<role code>-<22 hex>`` (at most 32 characters).

    ``key`` is the intent idempotency key for entries and exits, and the position
    id for protective and flatten orders; ``generation`` distinguishes successive
    re-issues of a protective order for the same position.
    """
    if not prefix or len(prefix) > 6 or not prefix.isalnum():
        raise ValueError("client id prefix must be 1-6 alphanumeric characters")
    return f"{prefix}-{_ROLE_CODE[role]}-{_digest('order', role.value, key, str(generation), n=22)}"


def is_own_order_id(prefix: str, client_order_id: str | None) -> bool:
    """True when ``client_order_id`` was minted by a system using ``prefix``."""
    if not client_order_id:
        return False
    parts = client_order_id.split("-")
    return len(parts) == 3 and parts[0] == prefix and parts[1] in _CODE_ROLE and len(parts[2]) == 22


def role_of_order_id(client_order_id: str) -> OrderRole | None:
    parts = client_order_id.split("-")
    if len(parts) != 3:
        return None
    return _CODE_ROLE.get(parts[1])


def decision_id(intent_id: str, book: str) -> str:
    return "d" + _digest("decision", book, intent_id, n=23)


def trade_id(position_id_: str) -> str:
    return "t" + _digest("trade", position_id_, n=23)


def short_hash(*parts: str, n: int = 16) -> str:
    return _digest(*parts, n=n)
