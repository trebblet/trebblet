"""PostgreSQL projection: table definitions, the exactly-once cursor, the chain checks.

The first half needs nothing but the code.  The second half talks to a real
database and runs when ``TRADESYS_TEST_POSTGRES_DSN`` names one (any database the
user may create a schema in); it is skipped otherwise.  Every test works under a
system name of its own and removes its rows afterwards, so a shared database is fine.
"""

from __future__ import annotations

import copy
import json
import os
import re
import signal
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Iterator
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers import T0, base_config_dict, make_config
from tests.test_backtest import market_data, research
from tradesys.backtest.runner import BacktestResult, run_backtest
from tradesys.cli import main
from tradesys.core.clock import SimClock
from tradesys.core.errors import JournalCorruption
from tradesys.engine.runner import EXIT_CONFIG, EXIT_OK
from tradesys.persistence.journal import Journal, JournalRecord, read_journal
from tradesys.persistence.projection import (
    SCHEMA,
    TABLES,
    ProjectionError,
    Projector,
    Table,
    connect,
    schema_statements,
)
from tradesys.persistence.store import Store

DSN_ENV = "TRADESYS_TEST_POSTGRES_DSN"
DSN = os.environ.get(DSN_ENV, "")
needs_db = pytest.mark.skipif(not DSN, reason=f"{DSN_ENV} is not set")


def by_name(name: str) -> Table:
    return next(t for t in TABLES if t.name == name)


def record(type_: str, payload: dict[str, Any], seq: int = 1) -> JournalRecord:
    return JournalRecord(seq, "2026-03-10T09:00:00.000000Z", type_, payload, "0" * 64, "f" * 64)


def plain(value: Any) -> Any:
    return value


# ---------------------------------------------------------------------------
# a real journal to project: one backtest, shared by the whole module
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def backtest(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, BacktestResult]:
    import asyncio

    config = make_config(research)
    directory = tmp_path_factory.mktemp("projection") / "journal"
    result = asyncio.run(run_backtest(config, market_data(config, days=14), start=T0, journal_dir=directory))
    assert result.journal_records > 500 and len(result.trades) >= 5
    return directory, result


# ---------------------------------------------------------------------------
# definitions (no database)
# ---------------------------------------------------------------------------


def test_every_table_definition_is_consistent() -> None:
    assert len({t.name for t in TABLES}) == len(TABLES)
    for table in TABLES:
        names = ["system", "seq", "ts", *(c.name for c in table.columns)]
        assert len(set(names)) == len(names), table.name
        assert set(table.key) <= set(names), table.name
        ddl = table.ddl()
        assert ddl.startswith(f"CREATE TABLE IF NOT EXISTS {SCHEMA}.{table.name} (")
        for column in table.columns:
            assert re.search(rf"\b{column.name} {re.escape(column.sql_type)}\b", ddl), (
                table.name,
                column.name,
            )
        insert = table.insert_sql()
        assert insert.count("%s") == len(names)
        assert f"ON CONFLICT (system, {', '.join(table.key)})" in insert
        # Only a latest-state table may ever rewrite a row, and only with a newer record.
        assert ("DO UPDATE" in insert) is table.latest
        if table.latest:
            assert f"WHERE EXCLUDED.seq >= {SCHEMA}.{table.name}.seq" in insert
    statements = schema_statements()
    assert statements[0] == f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}"
    assert all("IF NOT EXISTS" in s for s in statements), "the schema must be safe to apply on every start"


def test_every_record_of_a_real_run_fits_its_table(backtest: tuple[Path, BacktestResult]) -> None:
    directory, result = backtest
    rows: Counter[str] = Counter()
    for rec in read_journal(directory):
        for table in TABLES:
            if rec.type == table.record_type and table.values("s", rec, plain) is not None:
                rows[table.name] += 1
    types = Counter(rec.type for rec in read_journal(directory))
    assert rows["order_events"] == rows["orders"] == types["ORDER"] > 0
    assert rows["fills"] == types["FILL"] > 0
    assert rows["trades"] == types["TRADE"] == len(result.trades)
    assert rows["intents"] == rows["decisions"] == types["INTENT"] > 0
    assert rows["regimes"] == types["REGIME"] > 0
    assert rows["day_summaries"] == types["EOD"] > 0
    assert rows["cash_events"] == types["CASH_ADJUSTMENT"]


def test_values_are_converted_not_copied() -> None:
    fill = {
        "fill_id": "f1",
        "order_id": "ts-E-1",
        "broker_order_id": "b1",
        "book": "paper",
        "strategy_id": "trend",
        "symbol": "EUR_USD",
        "side": "BUY",
        "qty": "10000",
        "price": "1.10005",
        "commission": "0.3500",
        "ts": "2026-03-10T09:00:01.000000Z",
        "role": "ENTRY",
    }
    table = by_name("fills")
    values = dict(
        zip(
            ["system", "seq", "ts", *(c.name for c in table.columns)],
            table.values("sys", record("FILL", fill, 7), plain) or (),
            strict=True,
        )
    )
    assert values["system"] == "sys" and values["seq"] == 7 and values["ts"] == T0
    assert values["qty"] == Decimal("10000") and values["price"] == Decimal("1.10005")
    assert values["commission"] == Decimal("0.3500")  # money stays exact: never through a float
    assert values["fill_ts"] == T0 + timedelta(seconds=1)

    # jsonb columns are handed to the driver's wrapper; a missing document stays NULL.
    intent = {"book": "paper", "intent": {"intent_id": "i1", "stop_loss": 1.0951, "meta": {"atr": 0.001}}}
    wrapped = by_name("intents").values("sys", record("INTENT", intent), lambda v: ("jsonb", v))
    assert wrapped is not None and ("jsonb", {"atr": 0.001}) in wrapped and Decimal("1.0951") in wrapped
    bare = {"book": "paper", "intent": {"intent_id": "i2"}}
    assert None in (by_name("intents").values("sys", record("INTENT", bare), lambda v: ("jsonb", v)) or ())


@pytest.mark.parametrize(
    ("table", "type_", "payload", "error"),
    [
        ("fills", "FILL", {"book": "paper", "fill_id": "f1", "qty": "1"}, KeyError),  # no price
        ("fills", "FILL", {"book": "paper", "fill_id": "f1", "qty": "lots", "price": "1"}, ValueError),
        ("fills", "FILL", {"book": "paper", "fill_id": "f1", "qty": "NaN", "price": "1"}, ValueError),
        ("trades", "TRADE", {"trade_id": "t1", "pnl": "1", "closed_ts": "yesterday"}, ValueError),
        ("orders", "ORDER", {"from": None, "reason": ""}, KeyError),  # no order at all
        ("order_events", "ORDER", {"order": {"order_id": "o1"}}, KeyError),  # no status
        ("intents", "INTENT", {"book": "paper", "intent": None}, TypeError),
        ("decisions", "DECISION", {"decision_id": "d1"}, KeyError),  # no action
    ],
)
def test_a_payload_of_the_wrong_shape_is_an_error_not_a_guess(
    table: str, type_: str, payload: dict[str, Any], error: type[Exception]
) -> None:
    with pytest.raises(error):
        by_name(table).values("sys", record(type_, payload), plain)


def test_both_shapes_of_halt_and_cash_records_are_understood() -> None:
    halts = by_name("halts")
    names = ["system", "seq", "ts", *(c.name for c in halts.columns)]
    raised = {
        "active": True,
        "halt": {
            "key": "kill_switch",
            "level": 4,
            "scope": "GLOBAL",
            "target": "",
            "reason": "operator",
            "since": "2026-03-10T09:00:00.000000Z",
            "clear": "MANUAL",
            "source": "api",
        },
    }
    row = dict(zip(names, halts.values("s", record("HALT", raised), plain) or (), strict=True))
    assert (row["active"], row["halt_key"], row["level"], row["clear"]) == (True, "kill_switch", 4, "MANUAL")
    tripped = {"kind": "DAILY_LOSS", "book": "paper", "message": "daily loss 2.1%", "strategy_id": None}
    row = dict(zip(names, halts.values("s", record("HALT", tripped), plain) or (), strict=True))
    assert (row["active"], row["halt_key"], row["kind"], row["reason"]) == (
        None,
        None,
        "DAILY_LOSS",
        "daily loss 2.1%",
    )

    cash = by_name("cash_events")
    names = ["system", "seq", "ts", *(c.name for c in cash.columns)]
    financing = {
        "book": "paper",
        "event": {
            "event_id": "fin-1",
            "kind": "FINANCING",
            "amount": "-1.25",
            "ts": "2026-03-10T21:00:00Z",
            "symbol": "EUR_USD",
        },
    }
    row = dict(zip(names, cash.values("s", record("CASH_ADJUSTMENT", financing), plain) or (), strict=True))
    assert (row["event_id"], row["kind"], row["amount"], row["symbol"]) == (
        "fin-1",
        "FINANCING",
        Decimal("-1.25"),
        "EUR_USD",
    )
    settled = {"book": "live", "amount": "3.10", "reason": "cash drift healed"}
    row = dict(zip(names, cash.values("s", record("CASH_ADJUSTMENT", settled, 9), plain) or (), strict=True))
    assert (row["event_id"], row["kind"], row["amount"]) == (
        "reconciliation-9",
        "RECONCILIATION",
        Decimal("3.10"),
    )
    assert row["reason"] == "cash drift healed" and row["event_ts"] == T0


def test_read_journal_can_skip_the_files_of_earlier_days(tmp_path: Path) -> None:
    clock = SimClock(T0)
    journal = Journal(tmp_path, clock, "never")
    journal.append("A", {"n": 1})
    clock.advance(86_400)
    second = journal.append("A", {"n": 2})
    clock.advance(86_400)
    journal.append("A", {"n": 3})
    journal.close()
    assert len(list(tmp_path.glob("journal-*.jsonl"))) == 3
    assert [r.seq for r in read_journal(tmp_path, after_seq=1, since_ts=second.ts)] == [2, 3]
    # Proof that the first day's file is not even opened: break it and read again.
    first_file = sorted(tmp_path.glob("journal-*.jsonl"))[0]
    first_file.write_text("not json\n")
    assert [r.seq for r in read_journal(tmp_path, after_seq=1, since_ts=second.ts)] == [2, 3]
    with pytest.raises(JournalCorruption):
        list(read_journal(tmp_path, after_seq=1))


# ---------------------------------------------------------------------------
# against a real database
# ---------------------------------------------------------------------------


@pytest.fixture
def system() -> Iterator[str]:
    name = f"test-{uuid.uuid4().hex[:12]}"
    yield name
    with connect(DSN) as conn:
        exists = conn.execute("SELECT to_regnamespace(%s) IS NOT NULL", (SCHEMA,)).fetchone()
        if exists and exists[0]:
            for table in ("projection_state", "journal", "equity", *(t.name for t in TABLES)):
                conn.execute(f"DELETE FROM {SCHEMA}.{table} WHERE system = %s", (name,))  # type: ignore[arg-type]


@pytest.fixture
def db() -> Iterator[Any]:
    conn = connect(DSN)
    try:
        yield conn
    finally:
        conn.close()


def count(conn: Any, table: str, system: str, where: str = "TRUE") -> int:
    row = conn.execute(
        f"SELECT count(*) FROM {SCHEMA}.{table} WHERE system = %s AND {where}", (system,)
    ).fetchone()
    conn.commit()
    return int(row[0])


def projector(conn: Any, directory: Path, system: str, **kwargs: Any) -> Projector:
    made = Projector(conn, directory, system=system, **kwargs)
    made.ensure_schema()
    return made


@needs_db
@pytest.mark.postgres
def test_projects_a_whole_run_exactly_once(
    backtest: tuple[Path, BacktestResult], db: Any, system: str
) -> None:
    directory, result = backtest
    types = Counter(rec.type for rec in read_journal(directory))
    proj = projector(db, directory, system, batch_size=97)  # several batches, the last one partial
    first = proj.run_once()
    assert (first.records, first.last_seq, first.skipped) == (
        result.journal_records,
        result.journal_records,
        0,
    )
    assert proj.position()[:2] == (result.journal_records, result.journal_hash)

    assert count(db, "journal", system) == result.journal_records
    for table, type_ in [
        ("fills", "FILL"),
        ("trades", "TRADE"),
        ("intents", "INTENT"),
        ("decisions", "DECISION"),
        ("regimes", "REGIME"),
        ("order_events", "ORDER"),
        ("day_summaries", "EOD"),
    ]:
        assert count(db, table, system) == types[type_], table

    # The numbers are the run's numbers, to the last digit.
    total = db.execute(
        f"SELECT sum(pnl), count(*) FROM {SCHEMA}.trades WHERE system = %s", (system,)
    ).fetchone()
    assert total[0] == sum((t.pnl for t in result.trades), Decimal(0)) and total[1] == len(result.trades)
    one = result.trades[0]
    row = db.execute(
        f"SELECT strategy_id, symbol, side, qty, entry_price, exit_price, pnl, opened_ts, closed_ts, exit_reason "
        f"FROM {SCHEMA}.trades WHERE system = %s AND trade_id = %s",
        (system, one.trade_id),
    ).fetchone()
    assert row == (
        one.strategy_id,
        one.symbol,
        one.side.value,
        one.qty,
        one.entry_price,
        one.exit_price,
        one.pnl,
        one.opened_ts,
        one.closed_ts,
        one.exit_reason,
    )

    # orders holds the latest state of each order: an order with fills for its whole quantity is FILLED.
    orders = {rec.payload["order"]["order_id"] for rec in read_journal(directory) if rec.type == "ORDER"}
    assert count(db, "orders", system) == len(orders)
    wrong = db.execute(
        f"""SELECT o.order_id, o.status, o.qty, f.filled FROM {SCHEMA}.orders o
            JOIN (SELECT system, order_id, sum(qty) AS filled FROM {SCHEMA}.fills GROUP BY 1, 2) f
              ON f.system = o.system AND f.order_id = o.order_id
            WHERE o.system = %s AND ((f.filled >= o.qty) <> (o.status = 'FILLED') OR o.filled_qty <> f.filled)""",
        (system,),
    ).fetchall()
    assert wrong == []
    assert count(db, "orders", system, "status = 'FILLED' AND role = 'ENTRY'") > 0

    # jsonb arrived as documents, not as strings.
    checks = db.execute(
        f"SELECT jsonb_typeof(checks), jsonb_array_length(checks) FROM {SCHEMA}.decisions WHERE system = %s LIMIT 1",
        (system,),
    ).fetchone()
    assert checks[0] == "array" and checks[1] > 3
    db.commit()

    # A second pass - or a second projector after a restart - changes nothing.
    again = proj.run_once()
    assert (again.records, again.last_seq) == (0, result.journal_records)
    assert count(db, "journal", system) == result.journal_records
    assert count(db, "order_events", system) == types["ORDER"]


@needs_db
@pytest.mark.postgres
def test_follows_a_growing_journal_across_days_and_waits_out_a_torn_line(
    tmp_path: Path, db: Any, system: str
) -> None:
    clock = SimClock(T0)
    journal = Journal(tmp_path, clock, "never")
    proj = projector(db, tmp_path, system)
    assert proj.run_once().records == 0 and proj.position()[0] == 0  # an empty journal is not an error

    journal.append("ENGINE_START", {"system": system})
    journal.append("REGIME", {"symbol": "EUR_USD", "timeframe": "H1", "regime": "RANGE_BOUND", "adx": 18.5})
    assert proj.run_once().records == 2
    clock.advance(86_400)  # the next records land in the next day's file
    journal.append("REGIME", {"symbol": "EUR_USD", "timeframe": "H1", "regime": "TREND_LOW_VOL", "adx": 27.0})
    assert proj.run_once().records == 1
    clock.advance(2 * 86_400)
    last = journal.append("ENGINE_STOP", {"reason": "test"})
    journal.close()

    # The writer is in the middle of a line: everything up to it is projected, the rest waits.
    newest = sorted(tmp_path.glob("journal-*.jsonl"))[-1]
    whole = newest.read_bytes()
    newest.write_bytes(whole[:-20])
    assert proj.run_once().records == 0
    newest.write_bytes(whole)
    done = proj.run_once()
    assert (done.records, done.last_seq) == (1, 4) and proj.position() == (4, last.hash, last.ts)
    regimes = db.execute(
        f"SELECT regime, adx FROM {SCHEMA}.regimes WHERE system = %s ORDER BY seq", (system,)
    ).fetchall()
    assert regimes == [("RANGE_BOUND", 18.5), ("TREND_LOW_VOL", 27.0)]
    db.commit()


@needs_db
@pytest.mark.postgres
def test_a_journal_that_was_edited_is_refused_and_nothing_of_it_is_stored(
    tmp_path: Path, db: Any, system: str
) -> None:
    clock = SimClock(T0)
    journal = Journal(tmp_path, clock, "never")
    for n in range(6):
        journal.append("REGIME", {"symbol": "EUR_USD", "regime": "RANGE_BOUND", "bars_in_regime": n})
    journal.close()
    path = next(tmp_path.glob("journal-*.jsonl"))
    lines = path.read_text().splitlines()
    forged = json.loads(lines[4])
    forged["payload"]["regime"] = "TREND_HIGH_VOL"  # record 5 now says something it never said
    lines[4] = json.dumps(forged, separators=(",", ":"))
    path.write_text("\n".join(lines) + "\n")

    proj = projector(db, tmp_path, system, batch_size=2)
    with pytest.raises(JournalCorruption, match="record 5"):
        proj.run_once()
    # Whole batches before the forgery are in; the batch holding it left no trace at all.
    assert proj.position()[0] == 4
    assert count(db, "journal", system) == 4 and count(db, "regimes", system) == 4
    assert count(db, "regimes", system, "regime = 'TREND_HIGH_VOL'") == 0
    with pytest.raises(JournalCorruption):
        proj.run_once()  # and it stays refused: the cursor does not creep past a bad record
    assert proj.position()[0] == 4


@needs_db
@pytest.mark.postgres
def test_another_journal_under_the_same_name_is_refused(tmp_path: Path, db: Any, system: str) -> None:
    def write(directory: Path, records: int, tag: str) -> None:
        journal = Journal(directory, SimClock(T0), "never")
        for n in range(records):
            journal.append("ENGINE_START", {"tag": tag, "n": n})
        journal.close()

    write(tmp_path / "a", 5, "first")
    proj = projector(db, tmp_path / "a", system)
    assert proj.run_once().last_seq == 5

    # A fresh data directory: its journal starts over, with other hashes.
    write(tmp_path / "longer", 8, "second")
    with pytest.raises(ProjectionError, match="different journal"):
        projector(db, tmp_path / "longer", system).run_once()
    write(tmp_path / "shorter", 3, "third")
    with pytest.raises(ProjectionError, match="ends before record 5"):
        projector(db, tmp_path / "shorter", system).run_once()
    (tmp_path / "empty").mkdir()
    with pytest.raises(ProjectionError, match="ends before record 5"):
        projector(db, tmp_path / "empty", system).run_once()
    assert count(db, "journal", system) == 5 and proj.position()[0] == 5

    # Under a name of its own, the other journal is welcome.
    other = f"{system}-b"
    try:
        assert projector(db, tmp_path / "longer", other).run_once().last_seq == 8
    finally:
        for table in ("projection_state", "journal"):
            db.execute(f"DELETE FROM {SCHEMA}.{table} WHERE system = %s", (other,))
        db.commit()


@needs_db
@pytest.mark.postgres
def test_an_unexpected_payload_is_kept_in_the_journal_table_and_reported(
    tmp_path: Path, db: Any, system: str, caplog: pytest.LogCaptureFixture
) -> None:
    journal = Journal(tmp_path, SimClock(T0), "never")
    good = {"book": "paper", "fill_id": "f1", "qty": "1000", "price": "1.1", "ts": "2026-03-10T09:00:00Z"}
    journal.append("FILL", good)
    journal.append("FILL", {"book": "paper", "fill_id": "f2", "qty": "1000"})  # a fill without a price
    journal.append("FILL", {**good, "fill_id": "f3"})
    journal.close()
    with caplog.at_level("WARNING", logger="tradesys.projection"):
        result = projector(db, tmp_path, system).run_once()
    assert (result.records, result.skipped) == (3, 1) and "1 typed rows skipped" in result.text()
    assert count(db, "journal", system) == 3  # nothing is lost
    fills = db.execute(
        f"SELECT fill_id FROM {SCHEMA}.fills WHERE system = %s ORDER BY seq", (system,)
    ).fetchall()
    db.commit()
    assert fills == [("f1",), ("f3",)]
    assert "record 2 (FILL) does not fit table fills" in caplog.text


@needs_db
@pytest.mark.postgres
def test_equity_snapshots_are_copied_incrementally_and_exactly(tmp_path: Path, db: Any, system: str) -> None:
    (tmp_path / "journal").mkdir()
    store = Store(tmp_path / "state.sqlite")
    for minute in range(5):
        for book, base in (("paper", Decimal("100000")), ("shadow", Decimal("50000"))):
            store.record_equity(
                book,
                T0 + timedelta(minutes=minute),
                equity=base + Decimal("0.1234567") * minute,
                cash=base,
                unrealized=Decimal("0.1234567") * minute,
                gross=1.5,
                net=-0.5,
                open_positions=minute,
            )
    proj = projector(db, tmp_path / "journal", system, store_path=tmp_path / "state.sqlite", batch_size=3)
    assert proj.run_once().equity_rows == 10
    assert proj.run_once().equity_rows == 0
    row = db.execute(
        f"SELECT equity, cash, unrealized, gross, net, open_positions FROM {SCHEMA}.equity "
        "WHERE system = %s AND book = 'paper' AND ts = %s",
        (system, T0 + timedelta(minutes=3)),
    ).fetchone()
    db.commit()
    assert row == (Decimal("100000.3703701"), Decimal("100000"), Decimal("0.3703701"), 1.5, -0.5, 3)

    # The engine keeps writing while the projector reads: only the new rows are fetched.
    store.record_equity(
        "paper", T0 + timedelta(minutes=9), equity=Decimal(1), cash=Decimal(1), unrealized=Decimal(0)
    )
    assert proj.run_once().equity_rows == 1
    assert count(db, "equity", system) == 11 and count(db, "equity", system, "book = 'shadow'") == 5
    store.close()

    # No state store at all (a backtest's journal) is simply nothing to copy.
    assert (
        projector(db, tmp_path / "journal", f"{system}", store_path=tmp_path / "missing.sqlite")
        .run_once()
        .equity_rows
        == 0
    )


@needs_db
@pytest.mark.postgres
def test_only_one_projector_per_system_at_a_time(tmp_path: Path, db: Any, system: str) -> None:
    projector(db, tmp_path, system)
    second = connect(DSN)
    try:
        with pytest.raises(ProjectionError, match="already running"):
            projector(second, tmp_path, system)
        projector(second, tmp_path, f"{system}-other")  # another system is another matter
        db.close()  # the lock goes with the connection, however the first one ended
        projector(second, tmp_path, system)
    finally:
        second.close()


def write_config(path: Path, dsn_env: str | None) -> Path:
    raw = copy.deepcopy(base_config_dict())
    raw["system"]["data_dir"] = str(path.parent / "var")
    if dsn_env is not None:
        raw["persistence"]["postgres_dsn_env"] = dsn_env
    path.write_text(yaml.safe_dump(raw))
    return path


def test_project_command_needs_a_configured_and_present_dsn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["project", "-c", str(write_config(tmp_path / "plain.yaml", None))]) == EXIT_CONFIG
    assert "persistence.postgres_dsn_env is not set" in capsys.readouterr().err
    monkeypatch.delenv("PROJECTION_TEST_DSN", raising=False)
    config = write_config(tmp_path / "named.yaml", "PROJECTION_TEST_DSN")
    assert main(["project", "-c", str(config)]) == EXIT_CONFIG
    assert "PROJECTION_TEST_DSN (PostgreSQL DSN) is not set" in capsys.readouterr().err


def test_project_command_says_how_to_get_the_driver_it_was_installed_without(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The driver is an optional extra.  An installation without it (the offline kit, for one)
    # is told what is missing, and nothing is touched.
    monkeypatch.setitem(sys.modules, "psycopg", None)
    monkeypatch.setenv("PROJECTION_TEST_DSN", "postgresql://nobody@127.0.0.1:1/none?connect_timeout=2")
    config = write_config(tmp_path / "system.yaml", "PROJECTION_TEST_DSN")
    assert main(["project", "-c", str(config)]) == EXIT_CONFIG
    assert "needs the psycopg driver: pip install 'tradesys[postgres]'" in capsys.readouterr().err
    assert not (tmp_path / "var").exists()


def test_a_single_pass_fails_plainly_without_a_database_or_a_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pytest.importorskip("psycopg", reason="needs the psycopg driver (the 'postgres' extra)")
    config = write_config(tmp_path / "named.yaml", "PROJECTION_TEST_DSN")
    # A database that is not there is an error for a single pass, with nothing half-done.
    monkeypatch.setenv("PROJECTION_TEST_DSN", "postgresql://nobody@127.0.0.1:1/none?connect_timeout=2")
    (tmp_path / "var" / "journal").mkdir(parents=True)
    assert main(["project", "-c", str(config)]) == 1
    assert "PostgreSQL:" in capsys.readouterr().err
    assert main(["project", "-c", str(config), "--journal", str(tmp_path / "nowhere")]) == 1
    assert "no journal at" in capsys.readouterr().err


@needs_db
@pytest.mark.postgres
def test_project_command_mirrors_a_backtest_journal(
    backtest: tuple[Path, BacktestResult],
    tmp_path: Path,
    db: Any,
    system: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    directory, result = backtest
    monkeypatch.setenv("PROJECTION_TEST_DSN", DSN)
    config = write_config(tmp_path / "system.yaml", "PROJECTION_TEST_DSN")
    argv = ["project", "-c", str(config), "--journal", str(directory), "--system", system]
    assert main(argv) == EXIT_OK
    assert f"{system}: {result.journal_records} journal records projected" in capsys.readouterr().out
    assert main(argv) == EXIT_OK
    assert (
        f"{system}: 0 journal records projected (through seq {result.journal_records})"
        in capsys.readouterr().out
    )
    assert count(db, "trades", system) == len(result.trades)


def follow(config: Path, env: dict[str, str], *extra: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "tradesys",
            "project",
            "-c",
            str(config),
            "--follow",
            "--interval",
            "0.2",
            *extra,
        ],
        env={**os.environ, **env},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def wait_until(predicate: Any, what: str, within: float = 20.0) -> None:
    deadline = time.monotonic() + within
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for {what}")


@needs_db
@pytest.mark.postgres
def test_follow_mode_projects_records_as_they_are_written_and_stops_on_sigterm(
    tmp_path: Path, db: Any, system: str
) -> None:
    config = write_config(tmp_path / "system.yaml", "PROJECTION_TEST_DSN")
    directory = tmp_path / "var" / "journal"
    journal = Journal(directory, SimClock(T0), "never")
    journal.append("ENGINE_START", {"n": 0})
    process = follow(config, {"PROJECTION_TEST_DSN": DSN}, "--system", system)
    try:
        wait_until(lambda: count(db, "journal", system) == 1, "the first record")
        for n in range(1, 4):
            journal.append("REGIME", {"symbol": "EUR_USD", "regime": "RANGE_BOUND", "bars_in_regime": n})
        wait_until(lambda: count(db, "regimes", system) == 3, "the records written while it was running")
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=15) == EXIT_OK
    finally:
        if process.poll() is None:
            process.kill()
        journal.close()
    out, err = process.communicate()
    assert f"{system}: 1 journal records projected" in out and "3 journal records projected" in out
    assert "Traceback" not in err


def test_follow_mode_waits_for_a_database_that_is_away(tmp_path: Path) -> None:
    pytest.importorskip("psycopg", reason="needs the psycopg driver (the 'postgres' extra)")
    config = write_config(tmp_path / "system.yaml", "PROJECTION_TEST_DSN")
    (tmp_path / "var" / "journal").mkdir(parents=True)
    process = follow(
        config, {"PROJECTION_TEST_DSN": "postgresql://nobody@127.0.0.1:1/none?connect_timeout=2"}
    )
    try:
        assert process.stderr is not None
        line = process.stderr.readline()  # blocks until the first failed attempt is reported
        assert "PostgreSQL unavailable" in line and "retrying in" in line
        assert process.poll() is None, "a database that is away must not end a follower"
        process.send_signal(signal.SIGTERM)
        assert process.wait(timeout=15) == EXIT_OK
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate()
