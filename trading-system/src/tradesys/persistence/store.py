"""Operational state store (SQLite, WAL).

The store answers "what is true right now": open orders, positions, cash, halts,
breaker baselines.  It is written inside explicit transactions so that one
business event (for example a fill: fill row + order row + position row + cash)
lands atomically or not at all.

Idempotency lives here, in primary keys:

* an intent is accepted once per ``(book, intent_id)``;
* a fill is applied once per ``(book, fill_id)``;
* an order id (which is deterministic) can be created once.

The trading logic therefore never has to *remember* what it has already seen:
a duplicate market event, a re-delivered fill or a retry after a crash all hit
the same key and are refused.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from tradesys.core.errors import StoreError
from tradesys.core.serde import dumps
from tradesys.core.timeutil import iso, parse_ts
from tradesys.core.types import (
    ClosedTrade,
    Fill,
    Order,
    OrderStatus,
    Position,
    RiskDecision,
    TradeIntent,
)
from tradesys.persistence.codec import decode

SCHEMA_VERSION = 1

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS kv (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL,
    updated_ts TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS intents (
    book TEXT NOT NULL,
    intent_id TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    ts TEXT NOT NULL,
    intent_type TEXT NOT NULL,
    side TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (book, intent_id)
);
CREATE TABLE IF NOT EXISTS risk_decisions (
    decision_id TEXT PRIMARY KEY,
    intent_id TEXT NOT NULL,
    book TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    ts TEXT NOT NULL,
    intent_type TEXT NOT NULL,
    action TEXT NOT NULL,
    reject_code TEXT,
    approved_qty TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS risk_decisions_strategy ON risk_decisions (book, strategy_id, ts);
CREATE TABLE IF NOT EXISTS orders (
    order_id TEXT PRIMARY KEY,
    book TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    role TEXT NOT NULL,
    status TEXT NOT NULL,
    is_open INTEGER NOT NULL,
    created_ts TEXT NOT NULL,
    updated_ts TEXT NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS orders_open ON orders (book, is_open);
CREATE TABLE IF NOT EXISTS order_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS order_events_order ON order_events (order_id, id);
CREATE TABLE IF NOT EXISTS fills (
    book TEXT NOT NULL,
    fill_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    qty TEXT NOT NULL,
    price TEXT NOT NULL,
    commission TEXT NOT NULL,
    ts TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (book, fill_id)
);
CREATE INDEX IF NOT EXISTS fills_order ON fills (order_id);
CREATE TABLE IF NOT EXISTS positions (
    book TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    position_id TEXT NOT NULL,
    qty TEXT NOT NULL,
    updated_ts TEXT,
    payload TEXT NOT NULL,
    PRIMARY KEY (book, strategy_id, symbol)
);
CREATE TABLE IF NOT EXISTS trades (
    trade_id TEXT PRIMARY KEY,
    book TEXT NOT NULL,
    strategy_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    side TEXT NOT NULL,
    opened_ts TEXT NOT NULL,
    closed_ts TEXT NOT NULL,
    pnl TEXT NOT NULL,
    r_multiple REAL NOT NULL,
    payload TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS trades_strategy ON trades (book, strategy_id, closed_ts);
CREATE TABLE IF NOT EXISTS equity_snapshots (
    book TEXT NOT NULL,
    ts TEXT NOT NULL,
    equity TEXT NOT NULL,
    cash TEXT NOT NULL,
    unrealized TEXT NOT NULL,
    gross REAL NOT NULL DEFAULT 0,
    net REAL NOT NULL DEFAULT 0,
    open_positions INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (book, ts)
);
CREATE TABLE IF NOT EXISTS cash_events (
    book TEXT NOT NULL,
    event_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    amount TEXT NOT NULL,
    ts TEXT NOT NULL,
    symbol TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (book, event_id)
);
CREATE TABLE IF NOT EXISTS heartbeats (
    ts TEXT PRIMARY KEY,
    payload TEXT NOT NULL
);
"""


class Store:
    """Single-writer SQLite store.  Readers in other processes are safe under WAL."""

    def __init__(self, path: Path | str, *, durable: bool = True) -> None:
        self._path = str(path)
        self._depth = 0
        try:
            if self._path != ":memory:":
                Path(self._path).parent.mkdir(parents=True, exist_ok=True)
            self._db = sqlite3.connect(self._path, isolation_level=None, timeout=10.0)
            self._db.row_factory = sqlite3.Row
            if durable and self._path != ":memory:":
                self._db.execute("PRAGMA journal_mode=WAL")
                self._db.execute("PRAGMA synchronous=FULL")
            else:
                self._db.execute("PRAGMA journal_mode=MEMORY")
                self._db.execute("PRAGMA synchronous=OFF")
            self._db.execute("PRAGMA busy_timeout=10000")
            self._db.executescript(_SCHEMA)
            self._check_version()
        except sqlite3.Error as exc:
            raise StoreError(f"cannot open state store {self._path}: {exc}") from exc

    def _check_version(self) -> None:
        row = self._db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()
        if row is None:
            self._db.execute(
                "INSERT INTO meta (key, value) VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),)
            )
            return
        found = int(row["value"])
        if found != SCHEMA_VERSION:
            raise StoreError(
                f"state store schema version {found} does not match this build ({SCHEMA_VERSION}); "
                "refusing to guess a migration"
            )

    def close(self) -> None:
        with contextlib.suppress(sqlite3.Error):
            self._db.close()

    # -- transactions -------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """Group writes into one atomic unit.  Nested use joins the outer transaction."""
        if self._depth == 0:
            self._exec("BEGIN IMMEDIATE")
        self._depth += 1
        try:
            yield
        except BaseException:
            self._depth -= 1
            if self._depth == 0:
                with contextlib.suppress(sqlite3.Error):
                    self._db.execute("ROLLBACK")
            raise
        else:
            self._depth -= 1
            if self._depth == 0:
                self._exec("COMMIT")

    def _exec(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        try:
            return self._db.execute(sql, params)
        except sqlite3.Error as exc:
            raise StoreError(f"state store failure: {exc}") from exc

    def healthy(self) -> bool:
        """Cheap write probe used by the watchdog and the heartbeat."""
        try:
            self._db.execute("SELECT 1").fetchone()
            return True
        except sqlite3.Error:
            return False

    # -- key/value state ----------------------------------------------------

    def get_state(self, key: str, default: Any = None) -> Any:
        row = self._exec("SELECT value FROM kv WHERE key=?", (key,)).fetchone()
        return default if row is None else json.loads(row["value"])

    def set_state(self, key: str, value: Any, ts: datetime) -> None:
        self._exec(
            "INSERT INTO kv (key, value, updated_ts) VALUES (?, ?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_ts=excluded.updated_ts",
            (key, dumps(value), iso(ts)),
        )

    def delete_state(self, key: str) -> None:
        self._exec("DELETE FROM kv WHERE key=?", (key,))

    # -- intents and decisions ----------------------------------------------

    def record_intent(self, book: str, intent: TradeIntent) -> bool:
        """Insert an intent.  False means it was seen before and must not be acted on again."""
        cur = self._exec(
            "INSERT OR IGNORE INTO intents (book, intent_id, strategy_id, symbol, ts, intent_type, side, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                book,
                intent.intent_id,
                intent.strategy_id,
                intent.symbol,
                iso(intent.created_ts),
                intent.intent_type.value,
                intent.side.value,
                dumps(intent),
            ),
        )
        return cur.rowcount == 1

    def has_intent(self, book: str, intent_id: str) -> bool:
        row = self._exec("SELECT 1 FROM intents WHERE book=? AND intent_id=?", (book, intent_id)).fetchone()
        return row is not None

    def record_decision(self, decision: RiskDecision, intent_type: str) -> None:
        self._exec(
            "INSERT OR REPLACE INTO risk_decisions (decision_id, intent_id, book, strategy_id, symbol, ts, "
            "intent_type, action, reject_code, approved_qty, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                decision.decision_id,
                decision.intent_id,
                decision.book,
                decision.strategy_id,
                decision.symbol,
                iso(decision.ts),
                intent_type,
                decision.action.value,
                decision.reject_code,
                format(decision.approved_qty, "f"),
                dumps(decision),
            ),
        )

    def decision_counts(self, book: str, strategy_id: str, since: datetime | None = None) -> dict[str, int]:
        """Entry decisions per reject code ("" for approvals) - input to promotion gates."""
        sql = (
            "SELECT COALESCE(reject_code, '') AS code, COUNT(*) AS n FROM risk_decisions "
            "WHERE book=? AND strategy_id=? AND intent_type='ENTRY'"
        )
        params: list[Any] = [book, strategy_id]
        if since is not None:
            sql += " AND ts>=?"
            params.append(iso(since))
        sql += " GROUP BY code"
        return {row["code"]: int(row["n"]) for row in self._exec(sql, tuple(params))}

    # -- orders -------------------------------------------------------------

    def _order_params(self, order: Order) -> tuple[Any, ...]:
        return (
            order.order_id,
            order.book,
            order.strategy_id,
            order.symbol,
            order.role.value,
            order.status.value,
            0 if order.is_terminal else 1,
            iso(order.created_ts),
            iso(order.updated_ts),
            dumps(order),
        )

    def insert_order(self, order: Order) -> bool:
        """Create an order row.  False means an order with this id already exists."""
        cur = self._exec(
            "INSERT OR IGNORE INTO orders (order_id, book, strategy_id, symbol, role, status, is_open, "
            "created_ts, updated_ts, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            self._order_params(order),
        )
        if cur.rowcount != 1:
            return False
        self._exec(
            "INSERT INTO order_events (order_id, ts, from_status, to_status, reason) VALUES (?, ?, NULL, ?, ?)",
            (order.order_id, iso(order.updated_ts), order.status.value, order.reason),
        )
        return True

    def save_order(self, order: Order, from_status: OrderStatus | None = None, reason: str = "") -> None:
        """Persist the current state of an order; log the transition when there was one."""
        self._exec(
            "INSERT INTO orders (order_id, book, strategy_id, symbol, role, status, is_open, created_ts, "
            "updated_ts, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(order_id) DO UPDATE SET status=excluded.status, is_open=excluded.is_open, "
            "updated_ts=excluded.updated_ts, payload=excluded.payload",
            self._order_params(order),
        )
        if from_status is not None and from_status is not order.status:
            self._exec(
                "INSERT INTO order_events (order_id, ts, from_status, to_status, reason) VALUES (?, ?, ?, ?, ?)",
                (order.order_id, iso(order.updated_ts), from_status.value, order.status.value, reason),
            )

    def get_order(self, order_id: str) -> Order | None:
        row = self._exec("SELECT payload FROM orders WHERE order_id=?", (order_id,)).fetchone()
        return None if row is None else decode(Order, json.loads(row["payload"]))

    def open_orders(self, book: str) -> list[Order]:
        rows = self._exec(
            "SELECT payload FROM orders WHERE book=? AND is_open=1 ORDER BY created_ts, order_id", (book,)
        ).fetchall()
        return [decode(Order, json.loads(r["payload"])) for r in rows]

    def last_entry_orders(self, book: str) -> dict[tuple[str, str], datetime]:
        """(strategy, symbol) -> creation time of its most recent entry order."""
        rows = self._exec(
            "SELECT strategy_id, symbol, MAX(created_ts) AS ts FROM orders "
            "WHERE book=? AND role='ENTRY' GROUP BY strategy_id, symbol",
            (book,),
        ).fetchall()
        return {(r["strategy_id"], r["symbol"]): parse_ts(r["ts"]) for r in rows}

    def recent_orders(self, book: str, limit: int = 50) -> list[Order]:
        rows = self._exec(
            "SELECT payload FROM orders WHERE book=? ORDER BY updated_ts DESC, order_id LIMIT ?",
            (book, limit),
        ).fetchall()
        return [decode(Order, json.loads(r["payload"])) for r in rows]

    def order_status_counts(self, book: str, strategy_id: str, role: str = "ENTRY") -> dict[str, int]:
        """How one strategy's orders of a role ended up, per status - input to promotion gates."""
        rows = self._exec(
            "SELECT status, COUNT(*) AS n FROM orders WHERE book=? AND strategy_id=? AND role=? GROUP BY status",
            (book, strategy_id, role),
        )
        return {row["status"]: int(row["n"]) for row in rows}

    def order_events(self, order_id: str) -> list[tuple[str | None, str, str]]:
        rows = self._exec(
            "SELECT from_status, to_status, reason FROM order_events WHERE order_id=? ORDER BY id",
            (order_id,),
        ).fetchall()
        return [(r["from_status"], r["to_status"], r["reason"]) for r in rows]

    # -- fills --------------------------------------------------------------

    def record_fill(self, fill: Fill) -> bool:
        """Insert a fill.  False means this execution was already applied."""
        cur = self._exec(
            "INSERT OR IGNORE INTO fills (book, fill_id, order_id, strategy_id, symbol, side, qty, price, "
            "commission, ts, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                fill.book,
                fill.fill_id,
                fill.order_id,
                fill.strategy_id,
                fill.symbol,
                fill.side.value,
                format(fill.qty, "f"),
                format(fill.price, "f"),
                format(fill.commission, "f"),
                iso(fill.ts),
                dumps(fill),
            ),
        )
        return cur.rowcount == 1

    def has_fill(self, book: str, fill_id: str) -> bool:
        row = self._exec("SELECT 1 FROM fills WHERE book=? AND fill_id=?", (book, fill_id)).fetchone()
        return row is not None

    def fills(self, book: str, order_id: str | None = None) -> list[Fill]:
        if order_id is None:
            rows = self._exec(
                "SELECT payload FROM fills WHERE book=? ORDER BY ts, fill_id", (book,)
            ).fetchall()
        else:
            rows = self._exec(
                "SELECT payload FROM fills WHERE book=? AND order_id=? ORDER BY ts, fill_id", (book, order_id)
            ).fetchall()
        return [decode(Fill, json.loads(r["payload"])) for r in rows]

    # -- positions ----------------------------------------------------------

    def save_position(self, position: Position) -> None:
        self._exec(
            "INSERT INTO positions (book, strategy_id, symbol, position_id, qty, updated_ts, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(book, strategy_id, symbol) DO UPDATE SET "
            "position_id=excluded.position_id, qty=excluded.qty, updated_ts=excluded.updated_ts, "
            "payload=excluded.payload",
            (
                position.book,
                position.strategy_id,
                position.symbol,
                position.position_id,
                format(position.qty, "f"),
                iso(position.updated_ts) if position.updated_ts is not None else None,
                dumps(position),
            ),
        )

    def delete_position(self, book: str, strategy_id: str, symbol: str) -> None:
        self._exec(
            "DELETE FROM positions WHERE book=? AND strategy_id=? AND symbol=?", (book, strategy_id, symbol)
        )

    def load_positions(self, book: str) -> list[Position]:
        rows = self._exec(
            "SELECT payload FROM positions WHERE book=? ORDER BY strategy_id, symbol", (book,)
        ).fetchall()
        return [decode(Position, json.loads(r["payload"])) for r in rows]

    # -- closed trades ------------------------------------------------------

    def record_trade(self, trade: ClosedTrade) -> bool:
        cur = self._exec(
            "INSERT OR IGNORE INTO trades (trade_id, book, strategy_id, symbol, side, opened_ts, closed_ts, pnl, "
            "r_multiple, payload) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                trade.trade_id,
                trade.book,
                trade.strategy_id,
                trade.symbol,
                trade.side.value,
                iso(trade.opened_ts),
                iso(trade.closed_ts),
                format(trade.pnl, "f"),
                trade.r_multiple,
                dumps(trade),
            ),
        )
        return cur.rowcount == 1

    def trades(
        self,
        book: str | None = None,
        strategy_id: str | None = None,
        since: datetime | None = None,
        limit: int | None = None,
    ) -> list[ClosedTrade]:
        """Closed trades, oldest first (the most recent ``limit`` when given)."""
        clauses: list[str] = []
        params: list[Any] = []
        if book is not None:
            clauses.append("book=?")
            params.append(book)
        if strategy_id is not None:
            clauses.append("strategy_id=?")
            params.append(strategy_id)
        if since is not None:
            clauses.append("closed_ts>=?")
            params.append(iso(since))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT payload FROM trades{where} ORDER BY closed_ts DESC, trade_id DESC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        rows = self._exec(sql, tuple(params)).fetchall()
        return [decode(ClosedTrade, json.loads(r["payload"])) for r in reversed(rows)]

    # -- cash events --------------------------------------------------------

    def record_cash_event(
        self, book: str, event_id: str, kind: str, amount: Decimal, ts: datetime, symbol: str = ""
    ) -> bool:
        """Insert a non-trade cash movement.  False means it was already booked."""
        cur = self._exec(
            "INSERT OR IGNORE INTO cash_events (book, event_id, kind, amount, ts, symbol) VALUES (?, ?, ?, ?, ?, ?)",
            (book, event_id, kind, format(amount, "f"), iso(ts), symbol),
        )
        return cur.rowcount == 1

    def cash_events_total(self, book: str, kind: str | None = None) -> Decimal:
        if kind is None:
            rows = self._exec("SELECT amount FROM cash_events WHERE book=?", (book,)).fetchall()
        else:
            rows = self._exec(
                "SELECT amount FROM cash_events WHERE book=? AND kind=?", (book, kind)
            ).fetchall()
        return sum((Decimal(r["amount"]) for r in rows), Decimal(0))

    def entry_orders_since(self, book: str, since: datetime) -> list[tuple[str, datetime]]:
        """(symbol, created) of entry orders created since ``since`` - rebuilds the entry throttle."""
        rows = self._exec(
            "SELECT symbol, created_ts FROM orders WHERE book=? AND role='ENTRY' AND created_ts>=? ORDER BY created_ts",
            (book, iso(since)),
        ).fetchall()
        return [(r["symbol"], parse_ts(r["created_ts"])) for r in rows]

    # -- equity and heartbeats ----------------------------------------------

    def record_equity(
        self,
        book: str,
        ts: datetime,
        *,
        equity: Decimal,
        cash: Decimal,
        unrealized: Decimal,
        gross: float = 0.0,
        net: float = 0.0,
        open_positions: int = 0,
    ) -> None:
        self._exec(
            "INSERT OR REPLACE INTO equity_snapshots (book, ts, equity, cash, unrealized, gross, net, "
            "open_positions) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                book,
                iso(ts),
                format(equity, "f"),
                format(cash, "f"),
                format(unrealized, "f"),
                gross,
                net,
                open_positions,
            ),
        )

    def equity_curve(self, book: str, since: datetime | None = None) -> list[tuple[datetime, Decimal]]:
        if since is None:
            rows = self._exec("SELECT ts, equity FROM equity_snapshots WHERE book=? ORDER BY ts", (book,))
        else:
            rows = self._exec(
                "SELECT ts, equity FROM equity_snapshots WHERE book=? AND ts>=? ORDER BY ts",
                (book, iso(since)),
            )
        return [(parse_ts(r["ts"]), Decimal(r["equity"])) for r in rows]

    def record_heartbeat(self, ts: datetime, payload: Any, keep: int = 2_000) -> None:
        self._exec("INSERT OR REPLACE INTO heartbeats (ts, payload) VALUES (?, ?)", (iso(ts), dumps(payload)))
        self._exec(
            "DELETE FROM heartbeats WHERE ts NOT IN (SELECT ts FROM heartbeats ORDER BY ts DESC LIMIT ?)",
            (keep,),
        )

    def last_heartbeat(self) -> tuple[datetime, Any] | None:
        row = self._exec("SELECT ts, payload FROM heartbeats ORDER BY ts DESC LIMIT 1").fetchone()
        return None if row is None else (parse_ts(row["ts"]), json.loads(row["payload"]))
