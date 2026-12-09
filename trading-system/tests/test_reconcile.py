"""Reconciliation: every way the books and the venue can disagree, and what happens next."""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from tests.exec_helpers import BOOK, CASH, Rig
from tests.test_execution import assert_protected
from tradesys.core.errors import TransientBrokerError
from tradesys.core.types import (
    HaltLevel,
    OrderRole,
    OrderStatus,
    OrderType,
    Quote,
    Severity,
    Side,
    TimeInForce,
)
from tradesys.execution.broker.base import OrderRequest
from tradesys.execution.oms import ORPHAN_STRATEGY
from tradesys.reconcile.reconciler import recon_key, recon_manual_key, recon_unreachable_key


def D(value: str) -> Decimal:
    return Decimal(value)


def codes(report: Any) -> list[str]:
    return [f.code for f in report.findings]


async def test_clean_pass_finds_nothing_and_halts_nothing() -> None:
    rig = Rig()
    await rig.enter("10000", target=1.1100)
    report = await rig.reconciler.run()
    assert report.reachable and report.clean and report.findings == ()
    assert rig.halts.active() == []
    assert "RECONCILIATION" not in rig.journal.types()  # clean passes do not spam the audit log


async def test_fill_missed_by_the_normal_path_is_replayed_and_protected() -> None:
    rig = Rig()
    intent = rig.intent()
    await rig.oms.submit_entry(intent, rig.decision(intent, "10000"))
    rig.clock.advance(1)
    rig.broker.on_quote(Quote("EUR_USD", rig.clock.now(), 1.1000, 1.1001))  # filled; nobody polled
    report = await rig.reconciler.run()
    assert report.clean and rig.position_qty() == D("10000")
    assert_protected(rig)


async def test_exposure_nobody_owns_is_adopted_closed_and_entries_stay_halted_until_clean() -> None:
    rig = Rig()
    await rig.quote("EUR_USD", 1.1000)
    rig.broker.force_position("EUR_USD", D("5000"), D("1.0990"))  # e.g. a manual trade on the account

    report = await rig.reconciler.run()
    assert codes(report) == ["UNKNOWN_POSITION"] and report.findings[0].action == "closing"
    orphan = rig.ledger.position(ORPHAN_STRATEGY, "EUR_USD")
    assert orphan is not None and orphan.qty == D("5000")
    assert [(o.role, o.side, o.qty) for o in rig.working()] == [(OrderRole.FLATTEN, Side.SELL, D("5000"))]
    halt = rig.halts.get(recon_key(BOOK))
    assert halt is not None and halt.level is HaltLevel.HALT_NEW_ENTRIES
    assert (Severity.ERROR, "UNKNOWN_POSITION") in [(s, c) for s, c, _ in rig.listener.incidents]

    await rig.quote("EUR_USD", 1.1000)  # the close fills
    assert rig.broker.net_qty("EUR_USD") == 0 and rig.ledger.open_positions() == []

    # Flat again: the unexplained PnL of the foreign position is absorbed, then three clean passes lift the halt.
    second = await rig.reconciler.run()
    assert codes(second) == ["CASH_DRIFT"] and second.clean
    assert rig.ledger.cash == rig.broker.cash
    assert rig.halts.is_set(recon_key(BOOK))
    await rig.reconciler.run()
    assert rig.halts.is_set(recon_key(BOOK))
    await rig.reconciler.run()
    assert not rig.halts.is_set(recon_key(BOOK))


async def test_books_claiming_more_than_the_venue_holds_are_cut_back_and_the_stop_resized() -> None:
    rig = Rig()
    await rig.enter("10000")
    rig.broker.force_position("EUR_USD", D("4000"), D("1.10010"))  # venue closed 6,000 behind our back

    report = await rig.reconciler.run()
    assert codes(report) == ["PHANTOM_POSITION"]
    assert rig.position_qty() == D("4000")
    assert assert_protected(rig).qty == D("4000")
    assert await rig.venue_orders() == [("S", "SELL", D("4000"))]
    assert rig.store.load_positions(BOOK)[0].qty == D("4000")
    assert ("POSITION_ADJUSTMENT") in rig.journal.types()


async def test_position_closed_by_the_venue_leaves_no_orphaned_exit_orders() -> None:
    rig = Rig()
    await rig.enter("10000", target=1.1100)
    rig.broker.force_position("EUR_USD", D("0"), D("0"))  # margin closeout
    report = await rig.reconciler.run()
    assert codes(report) == ["PHANTOM_POSITION"]
    assert rig.ledger.open_positions() == [] and rig.working() == []
    assert await rig.venue_orders() == []  # the stop and target that guarded it are gone


async def test_opposite_positions_are_unwound_and_need_an_operator() -> None:
    rig = Rig()
    await rig.enter("10000")
    rig.broker.force_position("EUR_USD", D("-3000"), D("1.1000"))
    report = await rig.reconciler.run()
    assert codes(report) == ["PHANTOM_POSITION", "UNKNOWN_POSITION"]
    assert rig.ledger.position("trend", "EUR_USD") is None
    assert rig.ledger.position(ORPHAN_STRATEGY, "EUR_USD").qty == D("-3000")  # type: ignore[union-attr]
    manual = rig.halts.get(recon_manual_key(BOOK))
    assert manual is not None and manual.level is HaltLevel.EMERGENCY_HALT
    await rig.quote("EUR_USD", 1.1000)
    assert rig.broker.net_qty("EUR_USD") == 0 and rig.ledger.open_positions() == []
    for _ in range(5):
        await rig.reconciler.run()
    assert rig.halts.is_set(recon_manual_key(BOOK))  # clean passes never clear a manual halt


async def test_halt_only_policy_touches_nothing() -> None:
    rig = Rig(mutate=lambda raw: raw.update(reconciliation={"mismatch_policy": "halt_only"}))
    await rig.enter("10000")
    rig.broker.force_position("EUR_USD", D("4000"), D("1.10010"))
    report = await rig.reconciler.run()
    assert codes(report) == ["POSITION_MISMATCH"] and report.findings[0].severity is Severity.CRITICAL
    assert rig.position_qty() == D("10000")  # untouched
    assert rig.halts.is_set(recon_manual_key(BOOK))


async def test_unknown_position_policy_halt_does_not_trade() -> None:
    rig = Rig(mutate=lambda raw: raw.update(reconciliation={"unknown_position_policy": "halt"}))
    await rig.quote("EUR_USD", 1.1000)
    rig.broker.force_position("EUR_USD", D("5000"), D("1.0990"))
    report = await rig.reconciler.run()
    assert codes(report) == ["UNKNOWN_POSITION"] and report.findings[0].action == "halted"
    assert rig.working() == [] and rig.broker.net_qty("EUR_USD") == D("5000")
    assert rig.halts.is_set(recon_manual_key(BOOK))


async def test_our_order_live_at_the_venue_but_finished_in_the_books_is_cancelled() -> None:
    rig = Rig()
    intent = rig.intent(order_type=OrderType.LIMIT, entry_price=1.0900, stop=1.0850)
    order = await rig.oms.submit_entry(intent, rig.decision(intent, "5000"))
    assert order is not None
    rig.oms._finish(order, OrderStatus.FAILED, "written off by mistake")
    assert len(await rig.broker.open_orders()) == 1
    report = await rig.reconciler.run()
    assert codes(report) == ["ORPHAN_ORDER"] and report.findings[0].action == "cancelled"
    assert await rig.broker.open_orders() == []


async def test_stop_missing_at_the_venue_is_detected_and_replaced() -> None:
    rig = Rig()
    await rig.enter("10000")
    first = assert_protected(rig)
    assert await rig.broker.cancel_order(first.order_id, None)  # gone at the venue, books unaware
    report = await rig.reconciler.run()
    assert codes(report) == ["MISSING_ORDER"]
    second = assert_protected(rig)
    assert second.order_id != first.order_id
    assert await rig.venue_orders() == [("S", "SELL", D("10000"))]


async def test_foreign_orders_follow_the_configured_policy() -> None:
    foreign = OrderRequest(
        "manual-1", "EUR_USD", Side.BUY, D("1000"), OrderType.LIMIT, TimeInForce.GTC, limit_price=D("1.0500")
    )
    rig = Rig()
    await rig.broker.submit_order(foreign)
    assert codes(await rig.reconciler.run()) == ["FOREIGN_ORDER"]
    assert codes(await rig.reconciler.run()) == []  # reported once, then left alone
    assert len(await rig.broker.open_orders()) == 1

    rig = Rig(mutate=lambda raw: raw.update(reconciliation={"foreign_orders": "cancel"}))
    await rig.broker.submit_order(foreign)
    report = await rig.reconciler.run()
    assert codes(report) == ["FOREIGN_ORDER"] and report.findings[0].action == "cancelled"
    assert await rig.broker.open_orders() == []

    rig = Rig(mutate=lambda raw: raw.update(reconciliation={"foreign_orders": "ignore"}))
    await rig.broker.submit_order(foreign)
    assert (await rig.reconciler.run()).findings == ()


async def test_unreachable_venue_halts_entries_until_it_answers_again() -> None:
    rig = Rig()
    rig.broker.faults.fail("positions", TransientBrokerError("down"), times=10_000)
    for expected in (False, False, True):
        report = await rig.reconciler.run()
        assert report.reachable is False and report.clean is False
        assert rig.halts.is_set(recon_unreachable_key(BOOK)) is expected
    assert rig.listener.codes().count("RECONCILIATION_UNREACHABLE") == 1
    rig.broker.faults.clear()
    assert (await rig.reconciler.run()).clean
    assert not rig.halts.is_set(recon_unreachable_key(BOOK))


async def test_small_cash_drift_is_healed_only_when_flat() -> None:
    rig = Rig()
    await rig.enter("10000")
    rig.broker.adjust_cash(D("-3.21"))  # e.g. a fee the venue charged that we did not model
    assert (await rig.reconciler.run()).findings == ()  # positions open: within tolerance, not touched
    await rig.oms.flatten_all("test")
    await rig.quote("EUR_USD", 1.1000)
    report = await rig.reconciler.run()
    assert codes(report) == ["CASH_DRIFT"] and report.findings[0].severity is Severity.INFO
    assert rig.ledger.cash == rig.broker.cash
    assert rig.ledger.adjustments_total == D("-3.2100")
    assert (await rig.reconciler.run()).findings == ()


async def test_large_unexplained_account_difference_halts_after_a_second_look() -> None:
    rig = Rig()
    rig.broker.adjust_cash(D("-5000"))  # 5% of the account has gone missing
    assert (await rig.reconciler.run()).findings == ()
    report = await rig.reconciler.run()
    assert codes(report) == ["CASH_MISMATCH"]
    assert rig.halts.is_set(recon_manual_key(BOOK))
    assert rig.ledger.cash == CASH  # not silently adopted
