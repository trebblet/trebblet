"""PostgreSQL projection of the audit journal (optional, for analysis).

The engine never talks to PostgreSQL: trading must not wait for, or fail with, an
analytics database.  A separate process - ``tradesys project`` - follows the
journal the engine writes and mirrors it into relational tables in the schema
``tradesys``:

* ``journal`` holds every record with its payload as ``jsonb`` - a lossless copy;
* typed tables (``orders``, ``order_events``, ``fills``, ``trades``, ``intents``,
  ``decisions``, ``regimes``, ``halts``, ``incidents``, ``cash_events``,
  ``day_summaries``) hold the columns people actually query;
* ``equity`` holds the equity snapshots of the state store, a plain time series.

Guarantees
----------
* **The chain is checked on the way in.**  A record is projected only if it
  continues the hash chain from the last projected one, so the database cannot
  silently come to hold a journal that was edited, truncated or swapped.
* **Exactly once.**  A batch of rows and the cursor that says how far the
  projection got are committed in one transaction.  Whatever stops the process,
  the next run continues from the cursor - and every insert is keyed, so a
  replay would be harmless anyway.
* **Never in the way.**  Only complete journal lines are read and the state store
  is opened for reading only; the engine does not know this process exists.

A record whose payload does not have the expected shape is still copied to
``journal``; only its typed row is skipped, counted and logged.

The tables are plain PostgreSQL.  ``equity`` is keyed by ``(system, book, ts)``,
so with TimescaleDB installed it can be turned into a hypertable as it is.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tradesys.core.errors import ConfigError, StoreError
from tradesys.core.timeutil import iso, parse_ts
from tradesys.persistence.journal import GENESIS, JournalRecord, check_link, read_journal

if TYPE_CHECKING:
    import psycopg

log = logging.getLogger("tradesys.projection")

SCHEMA = "tradesys"
#: First key of the advisory lock a projector holds while it runs (the second is the system).
_LOCK_CLASS = 29779

Row = Mapping[str, Any]
Getter = Callable[[Row], Any]


class ProjectionError(StoreError):
    """The journal on disk is not the one this database was projected from."""


# ---------------------------------------------------------------------------
# column helpers: how one JSON value becomes one SQL value
# ---------------------------------------------------------------------------


def _text(key: str) -> Getter:
    return lambda row: None if row.get(key) is None else str(row[key])


def _number(key: str) -> Getter:
    def get(row: Row) -> Decimal | None:
        value = row.get(key)
        if value is None or value == "":
            return None
        try:
            number = Decimal(str(value))
        except InvalidOperation as exc:
            raise ValueError(f"{key}: {value!r} is not a number") from exc
        if not number.is_finite():
            raise ValueError(f"{key}: {value!r} is not a finite number")
        return number

    return get


def _real(key: str) -> Getter:
    return lambda row: None if row.get(key) is None else float(row[key])


def _whole(key: str) -> Getter:
    return lambda row: None if row.get(key) is None else int(row[key])


def _flag(key: str) -> Getter:
    return lambda row: None if row.get(key) is None else bool(row[key])


def _time(key: str) -> Getter:
    return lambda row: parse_ts(row[key]) if row.get(key) else None


def _document(key: str) -> Getter:
    return lambda row: row.get(key)


@dataclass(frozen=True, slots=True)
class Column:
    name: str
    sql_type: str
    get: Getter
    required: bool = False


def _col(name: str, sql_type: str, make: Callable[[str], Getter], *, required: bool = False) -> Column:
    return Column(name, sql_type, make(name), required)


@dataclass(frozen=True, slots=True)
class Table:
    """One typed table: which records feed it, and how a record becomes a row."""

    name: str
    record_type: str
    #: The mapping the columns read from, or None when the record is not for this table.
    source: Callable[[JournalRecord], Row | None]
    columns: tuple[Column, ...]
    #: Natural key (besides ``system``).  ``("seq",)`` means one row per journal record.
    key: tuple[str, ...] = ("seq",)
    #: Keep only the latest state per key instead of one row per record.
    latest: bool = False

    @property
    def qualified(self) -> str:
        return f"{SCHEMA}.{self.name}"

    def ddl(self) -> str:
        lines = ["system text NOT NULL", "seq bigint NOT NULL", "ts timestamptz NOT NULL"]
        lines += [f"{c.name} {c.sql_type}{' NOT NULL' if c.required else ''}" for c in self.columns]
        lines.append(f"PRIMARY KEY (system, {', '.join(self.key)})")
        return f"CREATE TABLE IF NOT EXISTS {self.qualified} (\n    " + ",\n    ".join(lines) + "\n)"

    def insert_sql(self) -> str:
        names = ["system", "seq", "ts", *(c.name for c in self.columns)]
        marks = ", ".join(["%s"] * len(names))
        target = f"(system, {', '.join(self.key)})"
        if self.latest:
            updates = ", ".join(f"{n} = EXCLUDED.{n}" for n in names if n != "system" and n not in self.key)
            action = f"DO UPDATE SET {updates} WHERE EXCLUDED.seq >= {self.qualified}.seq"
        else:
            action = "DO NOTHING"
        return (
            f"INSERT INTO {self.qualified} ({', '.join(names)}) VALUES ({marks}) "
            f"ON CONFLICT {target} {action}"
        )

    def values(
        self, system: str, record: JournalRecord, wrap: Callable[[Any], Any]
    ) -> tuple[Any, ...] | None:
        """The row for ``record``; None when it does not belong here.  Raises on a bad payload."""
        row = self.source(record)
        if row is None:
            return None
        out: list[Any] = [system, record.seq, parse_ts(record.ts)]
        for column in self.columns:
            value = column.get(row)
            if value is None and column.required:
                raise KeyError(column.name)
            out.append(wrap(value) if column.sql_type == "jsonb" and value is not None else value)
        return tuple(out)


# ---------------------------------------------------------------------------
# what each record type looks like
# ---------------------------------------------------------------------------


def _payload(record: JournalRecord) -> Row | None:
    return record.payload


def _order(record: JournalRecord) -> Row | None:
    order = record.payload["order"]
    return order if isinstance(order, dict) else None


def _order_event(record: JournalRecord) -> Row | None:
    order = record.payload["order"]
    return {
        "order_id": order["order_id"],
        "book": order.get("book"),
        "strategy_id": order.get("strategy_id"),
        "symbol": order.get("symbol"),
        "role": order.get("role"),
        "from_status": record.payload.get("from"),
        "to_status": order["status"],
        "filled_qty": order.get("filled_qty"),
        "reason": record.payload.get("reason"),
    }


def _intent(record: JournalRecord) -> Row | None:
    return {**record.payload["intent"], "book": record.payload.get("book")}


def _halt(record: JournalRecord) -> Row | None:
    payload = record.payload
    halt = payload.get("halt")
    if isinstance(halt, dict):
        # A safe mode being raised or cleared.
        return {**halt, "halt_key": halt.get("key"), "active": payload.get("active")}
    # A breaker reporting why it tripped.
    return {**payload, "reason": payload.get("message")}


def _incident(record: JournalRecord) -> Row | None:
    context = record.payload.get("context") or {}
    return {**context, **record.payload, "context": context}


def _cash_event(record: JournalRecord) -> Row | None:
    payload = record.payload
    event = payload.get("event")
    if isinstance(event, dict):
        return {**event, "book": payload.get("book"), "event_ts": event.get("ts"), "reason": ""}
    # A cash difference settled by reconciliation.
    return {
        "book": payload.get("book"),
        "event_id": f"reconciliation-{record.seq}",
        "kind": "RECONCILIATION",
        "amount": payload["amount"],
        "event_ts": record.ts,
        "symbol": "",
        "reason": payload.get("reason"),
    }


def _day_summary(record: JournalRecord) -> Row | None:
    return {**(record.payload.get("detail") or {}), "book": record.payload.get("book")}


TABLES: tuple[Table, ...] = (
    Table(
        "orders",
        "ORDER",
        _order,
        (
            _col("order_id", "text", _text, required=True),
            _col("book", "text", _text),
            _col("strategy_id", "text", _text),
            _col("symbol", "text", _text),
            _col("side", "text", _text),
            _col("order_type", "text", _text),
            _col("role", "text", _text),
            _col("tif", "text", _text),
            _col("qty", "numeric", _number),
            _col("limit_price", "numeric", _number),
            _col("stop_price", "numeric", _number),
            _col("reduce_only", "boolean", _flag),
            _col("status", "text", _text, required=True),
            _col("filled_qty", "numeric", _number),
            _col("avg_fill_price", "numeric", _number),
            _col("broker_order_id", "text", _text),
            _col("intent_id", "text", _text),
            _col("correlation_id", "text", _text),
            _col("position_id", "text", _text),
            _col("protect_stop", "numeric", _number),
            _col("protect_take_profit", "numeric", _number),
            _col("reference_price", "numeric", _number),
            _col("signal_ts", "timestamptz", _time),
            _col("created_ts", "timestamptz", _time),
            _col("updated_ts", "timestamptz", _time),
            _col("submitted_ts", "timestamptz", _time),
            _col("expire_ts", "timestamptz", _time),
            _col("reason", "text", _text),
            _col("version", "integer", _whole),
        ),
        key=("order_id",),
        latest=True,
    ),
    Table(
        "order_events",
        "ORDER",
        _order_event,
        (
            _col("order_id", "text", _text, required=True),
            _col("book", "text", _text),
            _col("strategy_id", "text", _text),
            _col("symbol", "text", _text),
            _col("role", "text", _text),
            _col("from_status", "text", _text),
            _col("to_status", "text", _text, required=True),
            _col("filled_qty", "numeric", _number),
            _col("reason", "text", _text),
        ),
    ),
    Table(
        "fills",
        "FILL",
        _payload,
        (
            _col("book", "text", _text, required=True),
            _col("fill_id", "text", _text, required=True),
            _col("order_id", "text", _text),
            _col("broker_order_id", "text", _text),
            _col("strategy_id", "text", _text),
            _col("symbol", "text", _text),
            _col("side", "text", _text),
            _col("role", "text", _text),
            _col("qty", "numeric", _number, required=True),
            _col("price", "numeric", _number, required=True),
            _col("commission", "numeric", _number),
            Column("fill_ts", "timestamptz", _time("ts")),
        ),
        key=("book", "fill_id"),
    ),
    Table(
        "trades",
        "TRADE",
        _payload,
        (
            _col("trade_id", "text", _text, required=True),
            _col("book", "text", _text),
            _col("strategy_id", "text", _text),
            _col("symbol", "text", _text),
            _col("side", "text", _text),
            _col("qty", "numeric", _number),
            _col("entry_price", "numeric", _number),
            _col("exit_price", "numeric", _number),
            _col("opened_ts", "timestamptz", _time),
            _col("closed_ts", "timestamptz", _time),
            _col("pnl", "numeric", _number, required=True),
            _col("fees", "numeric", _number),
            _col("initial_risk", "numeric", _number),
            _col("r_multiple", "double precision", _real),
            _col("slippage_pips", "double precision", _real),
            _col("signal_to_fill_s", "double precision", _real),
            _col("max_favorable", "numeric", _number),
            _col("max_adverse", "numeric", _number),
            _col("exit_reason", "text", _text),
        ),
        key=("trade_id",),
    ),
    Table(
        "intents",
        "INTENT",
        _intent,
        (
            _col("book", "text", _text, required=True),
            _col("intent_id", "text", _text, required=True),
            _col("correlation_id", "text", _text),
            _col("strategy_id", "text", _text),
            _col("symbol", "text", _text),
            _col("timeframe", "text", _text),
            _col("bar_close_ts", "timestamptz", _time),
            _col("intent_type", "text", _text),
            _col("side", "text", _text),
            _col("order_type", "text", _text),
            _col("entry_price", "numeric", _number),
            _col("stop_loss", "numeric", _number),
            _col("take_profit", "numeric", _number),
            _col("reduce_fraction", "double precision", _real),
            _col("confidence", "double precision", _real),
            _col("reason", "text", _text),
            _col("meta", "jsonb", _document),
        ),
        key=("book", "intent_id"),
    ),
    Table(
        "decisions",
        "DECISION",
        _payload,
        (
            _col("decision_id", "text", _text, required=True),
            _col("intent_id", "text", _text),
            _col("book", "text", _text),
            _col("strategy_id", "text", _text),
            _col("symbol", "text", _text),
            _col("action", "text", _text, required=True),
            _col("side", "text", _text),
            _col("approved_qty", "numeric", _number),
            _col("requested_qty", "numeric", _number),
            _col("risk_amount", "double precision", _real),
            _col("reference_price", "numeric", _number),
            _col("stop_loss", "numeric", _number),
            _col("take_profit", "numeric", _number),
            _col("reject_code", "text", _text),
            _col("reason", "text", _text),
            _col("equity", "double precision", _real),
            _col("policy_version", "text", _text),
            _col("checks", "jsonb", _document),
        ),
        key=("decision_id",),
    ),
    Table(
        "regimes",
        "REGIME",
        _payload,
        (
            _col("symbol", "text", _text, required=True),
            _col("timeframe", "text", _text),
            _col("regime", "text", _text, required=True),
            _col("trend_direction", "integer", _whole),
            _col("adx", "double precision", _real),
            _col("atr", "double precision", _real),
            _col("atr_pct", "double precision", _real),
            _col("atr_percentile", "double precision", _real),
            _col("realized_vol", "double precision", _real),
            _col("spread_pips", "double precision", _real),
            _col("spread_ok", "boolean", _flag),
            _col("bars_in_regime", "integer", _whole),
            _col("reason", "text", _text),
        ),
    ),
    Table(
        "halts",
        "HALT",
        _halt,
        (
            _col("active", "boolean", _flag),
            _col("halt_key", "text", _text),
            _col("level", "integer", _whole),
            _col("scope", "text", _text),
            _col("target", "text", _text),
            _col("clear", "text", _text),
            _col("source", "text", _text),
            _col("kind", "text", _text),
            _col("book", "text", _text),
            _col("strategy_id", "text", _text),
            _col("reason", "text", _text),
        ),
    ),
    Table(
        "incidents",
        "INCIDENT",
        _incident,
        (
            _col("severity", "text", _text),
            _col("code", "text", _text, required=True),
            _col("message", "text", _text),
            _col("book", "text", _text),
            _col("strategy_id", "text", _text),
            _col("symbol", "text", _text),
            _col("context", "jsonb", _document),
        ),
    ),
    Table(
        "cash_events",
        "CASH_ADJUSTMENT",
        _cash_event,
        (
            _col("book", "text", _text),
            _col("event_id", "text", _text),
            _col("kind", "text", _text),
            _col("amount", "numeric", _number, required=True),
            _col("event_ts", "timestamptz", _time),
            _col("symbol", "text", _text),
            _col("reason", "text", _text),
        ),
    ),
    Table(
        "day_summaries",
        "EOD",
        _day_summary,
        (
            _col("book", "text", _text),
            _col("day_start_equity", "double precision", _real),
            _col("day_end_equity", "double precision", _real),
            _col("day_pnl", "double precision", _real),
            _col("day_low_equity", "double precision", _real),
            _col("peak_equity", "double precision", _real),
        ),
    ),
)

_BASE_DDL: tuple[str, ...] = (
    f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}",
    f"""CREATE TABLE IF NOT EXISTS {SCHEMA}.projection_state (
    system text PRIMARY KEY,
    last_seq bigint NOT NULL,
    last_hash text NOT NULL,
    last_ts text NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
)""",
    f"""CREATE TABLE IF NOT EXISTS {SCHEMA}.journal (
    system text NOT NULL,
    seq bigint NOT NULL,
    ts timestamptz NOT NULL,
    type text NOT NULL,
    payload jsonb NOT NULL,
    hash text NOT NULL,
    PRIMARY KEY (system, seq)
)""",
    f"CREATE INDEX IF NOT EXISTS journal_type_ts ON {SCHEMA}.journal (system, type, ts)",
    f"""CREATE TABLE IF NOT EXISTS {SCHEMA}.equity (
    system text NOT NULL,
    book text NOT NULL,
    ts timestamptz NOT NULL,
    equity numeric NOT NULL,
    cash numeric NOT NULL,
    unrealized numeric NOT NULL,
    gross double precision NOT NULL,
    net double precision NOT NULL,
    open_positions integer NOT NULL,
    PRIMARY KEY (system, book, ts)
)""",
)

_INDEX_DDL: tuple[str, ...] = (
    f"CREATE INDEX IF NOT EXISTS orders_strategy ON {SCHEMA}.orders (system, book, strategy_id, created_ts)",
    f"CREATE INDEX IF NOT EXISTS order_events_order ON {SCHEMA}.order_events (system, order_id, seq)",
    f"CREATE INDEX IF NOT EXISTS fills_order ON {SCHEMA}.fills (system, order_id)",
    f"CREATE INDEX IF NOT EXISTS trades_strategy ON {SCHEMA}.trades (system, book, strategy_id, closed_ts)",
    f"CREATE INDEX IF NOT EXISTS decisions_strategy ON {SCHEMA}.decisions (system, book, strategy_id, ts)",
    f"CREATE INDEX IF NOT EXISTS regimes_symbol ON {SCHEMA}.regimes (system, symbol, timeframe, ts)",
)

_JOURNAL_INSERT = (
    f"INSERT INTO {SCHEMA}.journal (system, seq, ts, type, payload, hash) VALUES (%s, %s, %s, %s, %s, %s) "
    "ON CONFLICT (system, seq) DO NOTHING"
)
_STATE_UPSERT = (
    f"INSERT INTO {SCHEMA}.projection_state (system, last_seq, last_hash, last_ts) VALUES (%s, %s, %s, %s) "
    "ON CONFLICT (system) DO UPDATE SET last_seq = EXCLUDED.last_seq, last_hash = EXCLUDED.last_hash, "
    "last_ts = EXCLUDED.last_ts, updated_at = now()"
)
_EQUITY_INSERT = (
    f"INSERT INTO {SCHEMA}.equity (system, book, ts, equity, cash, unrealized, gross, net, open_positions) "
    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (system, book, ts) DO NOTHING"
)


def schema_statements() -> list[str]:
    """Every statement that creates the projection's schema (all of them idempotent)."""
    return [*_BASE_DDL, *(table.ddl() for table in TABLES), *_INDEX_DDL]


# ---------------------------------------------------------------------------
# the projector
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProjectionResult:
    #: Journal records projected by this run.
    records: int
    #: Sequence number the projection has reached.
    last_seq: int
    #: Equity snapshots copied by this run.
    equity_rows: int
    #: Records whose typed row was skipped because the payload was not as expected.
    skipped: int

    def text(self) -> str:
        skipped = f", {self.skipped} typed rows skipped (see the log)" if self.skipped else ""
        return (
            f"{self.records} journal records projected (through seq {self.last_seq}), "
            f"{self.equity_rows} equity snapshots{skipped}"
        )


def connect(dsn: str) -> psycopg.Connection[Any]:
    """Open a connection for the projector.  Raises :class:`ConfigError` without the driver."""
    try:
        import psycopg
    except ImportError as exc:
        raise ConfigError(
            "the PostgreSQL projection needs the psycopg driver: pip install 'tradesys[postgres]'"
        ) from exc
    return psycopg.connect(dsn, connect_timeout=10, application_name="tradesys-projection")


class Projector:
    """Mirrors one system's journal (and equity snapshots) into PostgreSQL."""

    def __init__(
        self,
        conn: psycopg.Connection[Any],
        journal_dir: Path,
        *,
        system: str,
        store_path: Path | None = None,
        batch_size: int = 500,
    ) -> None:
        from psycopg.types.json import Jsonb

        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")
        self._conn = conn
        self._journal_dir = journal_dir
        self._system = system
        self._store_path = store_path
        self._batch_size = batch_size
        self._wrap: Callable[[Any], Any] = Jsonb
        self._inserts = {table.name: table.insert_sql() for table in TABLES}

    # -- schema and cursor --------------------------------------------------

    def ensure_schema(self) -> None:
        """Create what is missing and claim this system: one projector per system at a time."""
        with self._conn.cursor() as cur:
            for statement in schema_statements():
                cur.execute(statement)
            # A session lock: it goes away with the connection, however the process ends.
            cur.execute("SELECT pg_try_advisory_lock(%s, hashtext(%s))", (_LOCK_CLASS, self._system))
            row = cur.fetchone()
        self._conn.commit()
        if row is None or not row[0]:
            raise ProjectionError(f"another projector is already running for system {self._system!r}")

    def position(self) -> tuple[int, str, str | None]:
        """``(seq, hash, ts)`` of the last projected record; ``(0, GENESIS, None)`` at the start."""
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT last_seq, last_hash, last_ts FROM {SCHEMA}.projection_state WHERE system = %s",
                (self._system,),
            )
            row = cur.fetchone()
        self._conn.commit()
        if row is None:
            return 0, GENESIS, None
        return int(row[0]), str(row[1]), str(row[2])

    # -- one pass -----------------------------------------------------------

    def run_once(self) -> ProjectionResult:
        """Project everything the journal holds beyond the cursor.  Safe to call repeatedly."""
        try:
            seq, tip, since = self.position()
            records = 0
            skipped = 0
            batch: list[JournalRecord] = []
            # Reading starts *at* the cursor record: finding it again, unchanged, is the proof
            # that this is still the journal the database was projected from.
            resumed = seq == 0
            for record in read_journal(self._journal_dir, after_seq=seq - 1, since_ts=since):
                if not resumed:
                    if record.seq != seq or record.hash != tip:
                        raise ProjectionError(
                            f"the journal in {self._journal_dir} does not contain record {seq} with hash "
                            f"{tip[:16]}..., which is where the projection of system {self._system!r} "
                            "stopped: it is a different journal. Project it under another --system name, "
                            "or remove this system's rows first"
                        )
                    resumed = True
                    continue
                check_link(record, tip, seq + 1)
                batch.append(record)
                seq, tip = record.seq, record.hash
                if len(batch) >= self._batch_size:
                    skipped += self._write(batch)
                    records += len(batch)
                    batch = []
            if not resumed:
                raise ProjectionError(
                    f"the journal in {self._journal_dir} ends before record {seq}, which is where the "
                    f"projection of system {self._system!r} stopped: it is a different (or truncated) journal"
                )
            if batch:
                skipped += self._write(batch)
                records += len(batch)
            equity_rows = self._copy_equity()
        except BaseException:
            self._conn.rollback()
            raise
        return ProjectionResult(records, seq, equity_rows, skipped)

    def _write(self, batch: Sequence[JournalRecord]) -> int:
        """Write one batch and move the cursor, atomically.  Returns the typed rows skipped."""
        skipped = 0
        with self._conn.cursor() as cur:
            cur.executemany(
                _JOURNAL_INSERT,
                [(self._system, r.seq, parse_ts(r.ts), r.type, self._wrap(r.payload), r.hash) for r in batch],
            )
            for table in TABLES:
                rows: list[tuple[Any, ...]] = []
                for record in batch:
                    if record.type != table.record_type:
                        continue
                    try:
                        values = table.values(self._system, record, self._wrap)
                    except (KeyError, TypeError, ValueError, ArithmeticError) as exc:
                        skipped += 1
                        log.warning(
                            "journal record %d (%s) does not fit table %s and is kept in journal only: %s: %s",
                            record.seq,
                            record.type,
                            table.name,
                            type(exc).__name__,
                            exc,
                        )
                        continue
                    if values is not None:
                        rows.append(values)
                if rows:
                    cur.executemany(self._inserts[table.name], rows)
            last = batch[-1]
            cur.execute(_STATE_UPSERT, (self._system, last.seq, last.hash, last.ts))
        self._conn.commit()
        return skipped

    # -- equity snapshots ---------------------------------------------------

    def _copy_equity(self) -> int:
        """Copy the equity snapshots the database does not have yet."""
        path = self._store_path
        if path is None or not path.exists():
            return 0
        with self._conn.cursor() as cur:
            cur.execute(
                f"SELECT book, max(ts) FROM {SCHEMA}.equity WHERE system = %s GROUP BY book",
                (self._system,),
            )
            have: dict[str, datetime] = {str(book): ts for book, ts in cur.fetchall()}
        # A plain connection that is told to stay read-only: the store is in WAL mode, so a
        # reader never blocks the engine, and nothing here can change a row.
        store = sqlite3.connect(path, timeout=5.0)
        try:
            store.execute("PRAGMA query_only = ON")
            copied = 0
            books = [str(row[0]) for row in store.execute("SELECT DISTINCT book FROM equity_snapshots")]
            for book in sorted(books):
                after = iso(have[book]) if book in have else ""
                while True:
                    rows = store.execute(
                        "SELECT ts, equity, cash, unrealized, gross, net, open_positions FROM equity_snapshots "
                        "WHERE book = ? AND ts > ? ORDER BY ts LIMIT ?",
                        (book, after, self._batch_size),
                    ).fetchall()
                    if not rows:
                        break
                    with self._conn.cursor() as cur:
                        cur.executemany(
                            _EQUITY_INSERT,
                            [
                                (
                                    self._system,
                                    book,
                                    parse_ts(ts),
                                    Decimal(equity),
                                    Decimal(cash),
                                    Decimal(unrealized),
                                    float(gross),
                                    float(net),
                                    int(open_positions),
                                )
                                for ts, equity, cash, unrealized, gross, net, open_positions in rows
                            ],
                        )
                    self._conn.commit()
                    copied += len(rows)
                    after = str(rows[-1][0])
            return copied
        except sqlite3.Error as exc:
            raise StoreError(f"cannot read equity snapshots from {path}: {exc}") from exc
        finally:
            store.close()
