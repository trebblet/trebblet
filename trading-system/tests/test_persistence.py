from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from tests.helpers import T0
from tradesys.core import ids
from tradesys.core.clock import SimClock
from tradesys.core.errors import JournalCorruption, StoreError
from tradesys.core.serde import to_jsonable
from tradesys.core.types import (
    ClosedTrade,
    Fill,
    IntentType,
    Order,
    OrderRole,
    OrderStatus,
    OrderType,
    Position,
    RiskAction,
    RiskCheck,
    RiskDecision,
    Side,
    Timeframe,
    TradeIntent,
)
from tradesys.persistence.codec import decode
from tradesys.persistence.journal import GENESIS, Journal, read_journal, verify_journal
from tradesys.persistence.store import Store


def make_intent(symbol: str = "EUR_USD", minutes: int = 0) -> TradeIntent:
    ts = T0 + timedelta(minutes=minutes)
    key = ids.idempotency_key("trend", symbol, Timeframe.M15, ts, Side.BUY, IntentType.ENTRY)
    return TradeIntent(
        intent_id=key,
        idempotency_key=key,
        correlation_id=f"bar:{symbol}:M15:0",
        strategy_id="trend",
        symbol=symbol,
        timeframe=Timeframe.M15,
        bar_close_ts=ts,
        created_ts=ts,
        intent_type=IntentType.ENTRY,
        side=Side.BUY,
        stop_loss=1.0950,
        take_profit=1.1100,
        meta={"atr": 0.0012, "why": "breakout"},
    )


def make_order(order_id: str = "ts-E-0000000000000000000001") -> Order:
    return Order(
        order_id=order_id,
        idempotency_key="k" * 32,
        book="paper",
        strategy_id="trend",
        symbol="EUR_USD",
        side=Side.BUY,
        order_type=OrderType.MARKET,
        role=OrderRole.ENTRY,
        qty=Decimal("12000"),
        created_ts=T0,
        updated_ts=T0,
        protect_stop=Decimal("1.09500"),
        reference_price=Decimal("1.10012"),
        signal_ts=T0,
        intent_id="k" * 32,
    )


def make_fill(fill_id: str = "f1", qty: str = "12000") -> Fill:
    return Fill(
        fill_id=fill_id,
        order_id="ts-E-0000000000000000000001",
        broker_order_id="b1",
        book="paper",
        strategy_id="trend",
        symbol="EUR_USD",
        side=Side.BUY,
        qty=Decimal(qty),
        price=Decimal("1.10015"),
        commission=Decimal("0.36"),
        ts=T0 + timedelta(seconds=1),
    )


# -- journal -----------------------------------------------------------------


def test_journal_chain_verifies_and_continues_after_reopen(tmp_path: Path) -> None:
    clock = SimClock(T0)
    journal = Journal(tmp_path, clock, fsync="never")
    first = journal.append("INTENT", {"a": Decimal("1.10"), "when": T0})
    second = journal.append("ORDER", {"b": 2})
    assert first.prev == GENESIS and second.prev == first.hash
    journal.close()

    reopened = Journal(tmp_path, clock, fsync="never")
    assert reopened.seq == 2 and reopened.last_hash == second.hash
    third = reopened.append("FILL", {"c": 3})
    reopened.close()
    assert third.seq == 3 and third.prev == second.hash
    assert verify_journal(tmp_path) == 3
    assert [r.type for r in read_journal(tmp_path, after_seq=1)] == ["ORDER", "FILL"]


def test_journal_rotates_daily_and_chain_spans_files(tmp_path: Path) -> None:
    clock = SimClock(T0)
    journal = Journal(tmp_path, clock, fsync="critical")
    journal.append("ORDER", {"n": 1})
    clock.advance(86_400)
    journal.append("ORDER", {"n": 2})
    journal.close()
    assert len(list(tmp_path.glob("journal-*.jsonl"))) == 2
    assert verify_journal(tmp_path) == 2


def test_journal_detects_edited_deleted_and_reordered_records(tmp_path: Path) -> None:
    clock = SimClock(T0)
    journal = Journal(tmp_path, clock, fsync="never")
    for n in range(4):
        journal.append("ORDER", {"n": n})
    journal.close()
    path = next(iter(tmp_path.glob("journal-*.jsonl")))
    original = path.read_text().splitlines()

    edited = list(original)
    record = json.loads(edited[1])
    record["payload"]["n"] = 99
    edited[1] = json.dumps(record, separators=(",", ":"))
    path.write_text("\n".join(edited) + "\n")
    with pytest.raises(JournalCorruption, match="content does not match"):
        verify_journal(tmp_path)

    path.write_text("\n".join([original[0], *original[2:]]) + "\n")
    with pytest.raises(JournalCorruption, match="sequence gap"):
        verify_journal(tmp_path)

    path.write_text("\n".join([original[1], original[0], *original[2:]]) + "\n")
    with pytest.raises(JournalCorruption):
        verify_journal(tmp_path)

    path.write_text("\n".join(original) + "\n")
    assert verify_journal(tmp_path) == 4


def test_journal_repairs_torn_tail_without_losing_it(tmp_path: Path) -> None:
    clock = SimClock(T0)
    journal = Journal(tmp_path, clock, fsync="never")
    kept = journal.append("ORDER", {"n": 1})
    journal.close()
    path = next(iter(tmp_path.glob("journal-*.jsonl")))
    with path.open("ab") as handle:
        handle.write(b'{"seq":2,"ts":"2026-03-10T09:00:00.000000Z","type":"FI')  # crash mid-write

    reopened = Journal(tmp_path, clock, fsync="never")
    assert reopened.seq == 1 and reopened.last_hash == kept.hash
    reopened.append("FILL", {"n": 2})
    reopened.close()
    assert verify_journal(tmp_path) == 2
    assert b'"type":"FI' in (tmp_path / "torn-records.log").read_bytes()


def two_days(tmp_path: Path) -> tuple[Path, Path]:
    clock = SimClock(T0)
    journal = Journal(tmp_path, clock, fsync="never")
    journal.append("ORDER", {"n": 1})
    journal.append("ORDER", {"n": 2})
    clock.advance(86_400)
    journal.append("ORDER", {"n": 3})
    journal.append("ORDER", {"n": 4})
    journal.close()
    older, newest = sorted(tmp_path.glob("journal-*.jsonl"))
    return older, newest


def cut_last_line(path: Path) -> None:
    data = path.read_bytes()
    path.write_bytes(data[: len(data) - 20])


def test_a_reader_stops_quietly_at_a_line_the_writer_has_not_finished(tmp_path: Path) -> None:
    """The newest file may be read while it is being written: its cut tail is not an error."""
    _older, newest = two_days(tmp_path)
    cut_last_line(newest)
    assert [record.payload["n"] for record in read_journal(tmp_path)] == [1, 2, 3]
    assert verify_journal(tmp_path) == 3


def test_a_cut_line_anywhere_but_the_end_of_the_newest_file_is_corruption(tmp_path: Path) -> None:
    """Records are missing there, and what follows must not be passed off as the whole journal."""
    older, _newest = two_days(tmp_path)
    cut_last_line(older)
    with pytest.raises(JournalCorruption, match="cut short"):
        verify_journal(tmp_path)
    with pytest.raises(JournalCorruption, match="cut short"):
        list(read_journal(tmp_path))


def test_a_follower_that_skips_old_files_still_reads_the_newest(tmp_path: Path) -> None:
    older, newest = two_days(tmp_path)
    cut_last_line(older)  # damage in a file the follower no longer opens does not stop it
    third = json.loads(newest.read_text().splitlines()[0])
    assert [r.seq for r in read_journal(tmp_path, after_seq=3, since_ts=third["ts"])] == [4]


def test_journal_refuses_unreadable_complete_last_record(tmp_path: Path) -> None:
    (tmp_path / "journal-20260310.jsonl").write_bytes(b"not json at all\n")
    with pytest.raises(JournalCorruption):
        Journal(tmp_path, SimClock(T0), fsync="never")


# -- codec -------------------------------------------------------------------


def test_codec_round_trips_domain_objects() -> None:
    order = make_order()
    order.status = OrderStatus.PARTIALLY_FILLED
    order.filled_qty = Decimal("5000")
    order.avg_fill_price = Decimal("1.10015")
    order.expire_ts = T0 + timedelta(minutes=15)
    assert decode(Order, json.loads(json.dumps(to_jsonable(order)))) == order

    fill = make_fill()
    assert decode(Fill, to_jsonable(fill)) == fill

    position = Position(
        position_id="p1",
        book="paper",
        strategy_id="trend",
        symbol="EUR_USD",
        qty=Decimal("-12000"),
        avg_price=Decimal("1.100150"),
        entry_side=Side.SELL,
        opened_ts=T0,
        stop_loss=Decimal("1.10500"),
        protection_generation=3,
    )
    assert decode(Position, to_jsonable(position)) == position

    intent = make_intent()
    assert decode(TradeIntent, json.loads(json.dumps(to_jsonable(intent)))) == intent

    decision = RiskDecision(
        decision_id="d1",
        intent_id=intent.intent_id,
        book="paper",
        strategy_id="trend",
        symbol="EUR_USD",
        ts=T0,
        action=RiskAction.RESIZED,
        side=Side.BUY,
        approved_qty=Decimal("9000"),
        requested_qty=Decimal("12000"),
        risk_amount=45.5,
        reference_price=Decimal("1.10012"),
        stop_loss=Decimal("1.09500"),
        take_profit=None,
        checks=(RiskCheck("sizing", True, multiplier=0.5), RiskCheck("caps", True, "OK", "shrunk", 2.6, 2.5)),
    )
    assert decode(RiskDecision, json.loads(json.dumps(to_jsonable(decision)))) == decision


def test_codec_tolerates_missing_and_unknown_fields() -> None:
    data = to_jsonable(make_order())
    del data["submit_attempts"]  # written by an older build
    data["added_by_a_newer_build"] = 1
    assert decode(Order, data).submit_attempts == 0


# -- store -------------------------------------------------------------------


def test_store_refuses_duplicate_intents_fills_and_orders(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.sqlite")
    intent = make_intent()
    assert store.record_intent("paper", intent) is True
    assert store.record_intent("paper", intent) is False
    assert store.record_intent("shadow", intent) is True  # books are isolated
    assert store.has_intent("paper", intent.intent_id)

    assert store.record_fill(make_fill("f1")) is True
    assert store.record_fill(make_fill("f1")) is False
    assert store.has_fill("paper", "f1") and not store.has_fill("paper", "f2")

    order = make_order()
    assert store.insert_order(order) is True
    assert store.insert_order(order) is False
    store.close()


def test_store_persists_orders_across_reopen_with_transition_log(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    store = Store(path)
    order = make_order()
    store.insert_order(order)
    previous = order.status
    order.status = OrderStatus.SUBMITTED
    order.updated_ts = T0 + timedelta(seconds=1)
    store.save_order(order, previous, "acknowledged")
    previous = order.status
    order.status = OrderStatus.FILLED
    order.filled_qty = order.qty
    store.save_order(order, previous, "filled")
    store.close()

    reopened = Store(path)
    assert reopened.get_order(order.order_id) == order
    assert reopened.open_orders("paper") == []
    assert reopened.order_events(order.order_id) == [
        (None, "CREATED", ""),
        ("CREATED", "SUBMITTED", "acknowledged"),
        ("SUBMITTED", "FILLED", "filled"),
    ]
    reopened.close()


def test_store_transaction_is_all_or_nothing(tmp_path: Path) -> None:
    store = Store(tmp_path / "state.sqlite")
    with pytest.raises(RuntimeError), store.transaction():
        store.record_fill(make_fill("f1"))
        store.set_state("ledger:paper", {"cash": "99999.64"}, T0)
        with store.transaction():  # nested units join the outer one
            store.insert_order(make_order())
        raise RuntimeError("crash between the fill row and the position row")
    assert not store.has_fill("paper", "f1")
    assert store.get_state("ledger:paper") is None
    assert store.get_order(make_order().order_id) is None

    with store.transaction():
        store.record_fill(make_fill("f1"))
        store.set_state("ledger:paper", {"cash": "99999.64"}, T0)
    assert store.has_fill("paper", "f1")
    assert store.get_state("ledger:paper") == {"cash": "99999.64"}
    store.close()


def test_store_positions_trades_and_equity(tmp_path: Path) -> None:
    store = Store(":memory:", durable=False)
    position = Position(
        position_id="p1",
        book="paper",
        strategy_id="trend",
        symbol="EUR_USD",
        qty=Decimal("12000"),
        updated_ts=T0,
    )
    store.save_position(position)
    position.qty = Decimal("7000")
    store.save_position(position)
    assert store.load_positions("paper") == [position]
    store.delete_position("paper", "trend", "EUR_USD")
    assert store.load_positions("paper") == []

    def trade(n: int, strategy: str = "trend") -> ClosedTrade:
        return ClosedTrade(
            trade_id=f"t{n}",
            book="paper",
            strategy_id=strategy,
            symbol="EUR_USD",
            side=Side.BUY,
            qty=Decimal("1000"),
            entry_price=Decimal("1.1"),
            exit_price=Decimal("1.2"),
            opened_ts=T0 + timedelta(hours=n),
            closed_ts=T0 + timedelta(hours=n, minutes=30),
            pnl=Decimal(n),
            fees=Decimal("0.1"),
            initial_risk=Decimal("50"),
            r_multiple=n / 50,
            slippage_pips=0.1,
            signal_to_fill_s=1.0,
        )

    for n in range(5):
        assert store.record_trade(trade(n)) is True
    assert store.record_trade(trade(4)) is False
    store.record_trade(trade(9, "meanrev"))
    assert [t.trade_id for t in store.trades(book="paper", strategy_id="trend")] == [
        "t0",
        "t1",
        "t2",
        "t3",
        "t4",
    ]
    assert [t.trade_id for t in store.trades(strategy_id="trend", limit=2)] == ["t3", "t4"]
    assert [t.trade_id for t in store.trades(since=T0 + timedelta(hours=4))] == ["t4", "t9"]

    store.record_equity("paper", T0, equity=Decimal("100000"), cash=Decimal("100000"), unrealized=Decimal(0))
    later = T0 + timedelta(minutes=1)
    store.record_equity(
        "paper", later, equity=Decimal("100012.5"), cash=Decimal("100000"), unrealized=Decimal("12.5")
    )
    assert store.equity_curve("paper") == [(T0, Decimal("100000")), (later, Decimal("100012.5"))]
    assert store.equity_curve("paper", since=later) == [(later, Decimal("100012.5"))]

    store.record_heartbeat(T0, {"ok": True})
    assert store.last_heartbeat() == (T0, {"ok": True})
    store.close()


def test_store_refuses_unknown_schema_version(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite"
    Store(path).close()
    db = sqlite3.connect(path)
    db.execute("UPDATE meta SET value='999' WHERE key='schema_version'")
    db.commit()
    db.close()
    with pytest.raises(StoreError, match="schema version"):
        Store(path)
