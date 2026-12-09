"""Ledger bookkeeping: positions, cash, mark-to-market and round-trip records.

Expected values are derived by hand in the comments next to each assertion, from
the trade facts alone (quantity, prices, commission, conversion rate).
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import pytest

from tests.helpers import T0
from tests.risk_factories import (
    BOOK,
    add_gold,
    config_with,
    dec,
    execute,
    make_fill,
    make_ledger_kit,
    make_order,
    raw_quote,
)
from tradesys.core import ids
from tradesys.core.errors import ConversionUnavailable
from tradesys.core.types import OrderRole, Position, Side

START = Decimal(100_000)


# --------------------------------------------------------------------------- opening


def test_opening_fill_creates_a_position_with_the_orders_protection_plan() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    order = make_order(
        side=Side.BUY,
        qty="100000",
        protect_stop="1.09800",
        protect_take_profit="1.10600",
        reference_price="1.09990",
        signal_ts=T0,
        intent_id="intent-1",
        position_id="p-explicit",
    )
    effect = ledger.apply_fill(
        make_fill(order, "1.10000", commission="2.50", ts=T0 + timedelta(seconds=3)), order
    )

    assert effect.opened is True
    assert effect.realized == 0 and effect.closed_qty == 0 and effect.closed_trade is None
    pos = ledger.position("trend", "EUR_USD")
    assert pos is effect.position and pos is not None
    assert pos.position_id == "p-explicit"
    assert pos.book == BOOK
    assert pos.qty == dec("100000") and pos.avg_price == dec("1.10000")
    assert pos.side is Side.BUY and pos.direction == 1 and pos.entry_side is Side.BUY
    assert pos.stop_loss == dec("1.09800") and pos.take_profit == dec("1.10600")
    assert pos.entry_intent_id == "intent-1"
    assert pos.opened_ts == pos.first_fill_ts == T0 + timedelta(seconds=3)
    assert pos.signal_ts == T0
    # Risk to the stop: (1.10000 - 1.09800) * 100,000 = 200 USD.
    assert pos.initial_risk == dec("200")
    # Opening costs only the commission; nothing is realised and nothing is marked yet.
    assert pos.fees == dec("2.50")
    assert ledger.cash == dec("99997.50")
    assert ledger.fees_total == dec("2.50") and ledger.realized_total == 0
    assert ledger.unrealized() == 0 and ledger.equity() == dec("99997.50")


def test_position_id_is_derived_deterministically_when_the_order_carries_none() -> None:
    def open_once() -> Position:
        kit = make_ledger_kit()
        order = make_order(order_id="ts-E-fixed")
        effect = kit.ledger.apply_fill(make_fill(order, "1.10000", fill_id="fill-1"), order)
        assert effect.position is not None
        return effect.position

    first, second = open_once(), open_once()
    assert first.position_id == second.position_id
    assert first.position_id.startswith("p") and len(first.position_id) == 24


def test_short_position_is_signed_negative() -> None:
    kit = make_ledger_kit()
    effect = execute(kit.ledger, side=Side.SELL, qty="30000", price="1.10000", protect_stop="1.10250")
    pos = effect.position
    assert pos is not None
    assert pos.qty == dec("-30000") and pos.side is Side.SELL and pos.direction == -1
    assert pos.entry_side is Side.SELL
    # (1.10250 - 1.10000) * 30,000 = 75 USD
    assert pos.initial_risk == dec("75")
    assert kit.ledger.net_qty("EUR_USD") == dec("-30000")


# --------------------------------------------------------------------------- adding


def test_adding_to_a_position_averages_the_price_by_quantity() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.BUY, qty="100000", price="1.10000", protect_stop="1.09800")
    effect = execute(ledger, side=Side.BUY, qty="50000", price="1.10300")

    pos = ledger.position("trend", "EUR_USD")
    assert pos is not None and effect.position is pos
    assert effect.opened is False and effect.closed_trade is None and effect.realized == 0
    assert pos.qty == dec("150000")
    # (100,000 * 1.10000 + 50,000 * 1.10300) / 150,000 = 165,150 / 150,000 = 1.10100
    assert pos.avg_price == dec("1.10100")
    assert pos.entry_qty == dec("150000") and pos.entry_notional == dec("165150")
    # The add has no stop of its own, so it is charged to the position's stop:
    # 200 + (1.10300 - 1.09800) * 50,000 = 200 + 250 = 450
    assert pos.initial_risk == dec("450")
    assert ledger.cash == START  # no commission, nothing realised


def test_adding_to_a_short_averages_the_same_way() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.SELL, qty="20000", price="1.10000")
    execute(ledger, side=Side.SELL, qty="60000", price="1.10400")
    pos = ledger.position("trend", "EUR_USD")
    assert pos is not None
    assert pos.qty == dec("-80000")
    # (20,000 * 1.10000 + 60,000 * 1.10400) / 80,000 = 88,240 / 80,000 = 1.10300
    assert pos.avg_price == dec("1.10300")


# --------------------------------------------------------------------------- closing


def test_partial_close_realises_pnl_on_the_closed_quantity_only() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.BUY, qty="150000", price="1.10100")
    effect = execute(ledger, side=Side.SELL, qty="60000", price="1.10350", role=OrderRole.EXIT)

    # 60,000 * (1.10350 - 1.10100) = 150 USD
    assert effect.realized == dec("150")
    assert effect.closed_qty == dec("60000")
    assert effect.opened is False and effect.closed_trade is None
    pos = ledger.position("trend", "EUR_USD")
    assert pos is not None and effect.position is pos
    assert pos.qty == dec("90000")
    assert pos.avg_price == dec("1.10100")  # closing never moves the average
    assert pos.realized_pnl == dec("150")
    assert pos.exit_qty == dec("60000") and pos.exit_notional == dec("66210")
    assert ledger.cash == dec("100150") and ledger.realized_total == dec("150")


def test_full_round_trip_with_add_partial_close_and_commissions() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    t1, t2, t3, t4 = (T0 + timedelta(minutes=m) for m in (0, 5, 10, 15))
    execute(
        ledger,
        side=Side.BUY,
        qty="100000",
        price="1.10000",
        commission="2.50",
        protect_stop="1.09800",
        reference_price="1.09990",
        signal_ts=T0 - timedelta(seconds=4),
        ts=t1,
    )
    execute(ledger, side=Side.BUY, qty="50000", price="1.10300", commission="1.25", ts=t2)
    execute(
        ledger, side=Side.SELL, qty="60000", price="1.10350", commission="1.50", role=OrderRole.EXIT, ts=t3
    )
    effect = execute(
        ledger,
        side=Side.SELL,
        qty="90000",
        price="1.09900",
        commission="2.25",
        role=OrderRole.STOP_LOSS,
        ts=t4,
    )

    # Second close: 90,000 * (1.09900 - 1.10100) = -180 USD
    assert effect.realized == dec("-180")
    assert effect.closed_qty == dec("90000")
    assert effect.position is None and effect.opened is False
    assert ledger.position("trend", "EUR_USD") is None
    assert ledger.open_positions() == [] and ledger.symbols_held() == []

    trade = effect.closed_trade
    assert trade is not None
    assert trade.book == BOOK and trade.strategy_id == "trend" and trade.symbol == "EUR_USD"
    assert trade.side is Side.BUY
    assert trade.qty == dec("150000")  # everything that was ever bought
    assert trade.entry_price == dec("1.10100")
    # (60,000 * 1.10350 + 90,000 * 1.09900) / 150,000 = 165,120 / 150,000 = 1.10080
    assert trade.exit_price == dec("1.10080")
    assert trade.opened_ts == t1 and trade.closed_ts == t4
    # fees: 2.50 + 1.25 + 1.50 + 2.25 = 7.50; gross: +150 - 180 = -30; net: -37.50
    assert trade.fees == dec("7.50")
    assert trade.pnl == dec("-37.50")
    assert trade.is_win is False
    # risk: 200 on the first fill + 250 on the add = 450; R = -37.5 / 450
    assert trade.initial_risk == dec("450")
    assert trade.r_multiple == pytest.approx(-37.5 / 450)
    # Only the first fill had a reference: 1 pip adverse on 100,000 of 150,000 units = 2/3 pip.
    assert trade.slippage_pips == pytest.approx(2 / 3)
    assert trade.signal_to_fill_s == 4.0
    assert trade.exit_reason == "stop_loss"

    # cash: 100,000 + 150 - 180 - 7.50
    assert ledger.cash == dec("99962.50")
    assert ledger.realized_total == dec("-30") and ledger.fees_total == dec("7.50")
    assert ledger.equity() == ledger.cash


def test_trade_id_is_a_pure_function_of_the_position_id() -> None:
    kit = make_ledger_kit()
    order = make_order(position_id="p-known")
    kit.ledger.apply_fill(make_fill(order, "1.10000"), order)
    effect = execute(kit.ledger, side=Side.SELL, price="1.10000", role=OrderRole.EXIT)
    assert effect.closed_trade is not None
    assert effect.closed_trade.trade_id == ids.trade_id("p-known")


def test_closing_a_short_at_a_lower_price_is_a_profit() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.SELL, qty="80000", price="1.10300", protect_stop="1.10550")
    effect = execute(ledger, side=Side.BUY, qty="80000", price="1.10050", role=OrderRole.TAKE_PROFIT)
    # 80,000 * (1.10300 - 1.10050) = 200 USD; risk (1.10550 - 1.10300) * 80,000 = 200 USD -> +1R
    assert effect.realized == dec("200")
    trade = effect.closed_trade
    assert trade is not None
    assert trade.side is Side.SELL and trade.pnl == dec("200") and trade.is_win
    assert trade.r_multiple == pytest.approx(1.0)
    assert trade.exit_reason == "take_profit"
    assert ledger.cash == dec("100200")


def test_positions_are_kept_per_strategy_and_symbol() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, strategy_id="trend", side=Side.BUY, qty="100000", price="1.10000")
    execute(ledger, strategy_id="meanrev", side=Side.SELL, qty="40000", price="1.10100")
    execute(ledger, strategy_id="trend", symbol="GBP_USD", side=Side.BUY, qty="10000", price="1.25000")

    trend, meanrev = ledger.position("trend", "EUR_USD"), ledger.position("meanrev", "EUR_USD")
    assert trend is not None and meanrev is not None
    assert trend.qty == dec("100000") and meanrev.qty == dec("-40000")
    assert ledger.net_qty("EUR_USD") == dec("60000")
    assert ledger.symbols_held() == ["EUR_USD", "GBP_USD"]
    assert [(p.strategy_id, p.symbol) for p in ledger.open_positions()] == [
        ("meanrev", "EUR_USD"),
        ("trend", "EUR_USD"),
        ("trend", "GBP_USD"),
    ]
    # Closing one strategy's position leaves the other's untouched.
    effect = execute(
        ledger, strategy_id="meanrev", side=Side.BUY, qty="40000", price="1.10000", role=OrderRole.EXIT
    )
    # short from 1.10100 covered at 1.10000: 40,000 * 0.00100 = 40
    assert effect.realized == dec("40")
    assert ledger.position("meanrev", "EUR_USD") is None
    assert ledger.position("trend", "EUR_USD") is trend and trend.qty == dec("100000")


# --------------------------------------------------------------------------- flips


def test_fill_larger_than_the_position_flips_through_flat() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    opened = execute(ledger, side=Side.BUY, qty="100000", price="1.10000", protect_stop="1.09800")
    assert opened.position is not None
    long_id = opened.position.position_id
    effect = execute(
        ledger,
        side=Side.SELL,
        qty="150000",
        price="1.10200",
        role=OrderRole.EXIT,
        ts=T0 + timedelta(minutes=1),
    )

    # The first 100,000 close the long: 100,000 * (1.10200 - 1.10000) = 200 USD.
    assert effect.closed_qty == dec("100000")
    assert effect.realized == dec("200")
    trade = effect.closed_trade
    assert trade is not None
    assert trade.side is Side.BUY and trade.qty == dec("100000")
    assert trade.entry_price == dec("1.10000") and trade.exit_price == dec("1.10200")
    assert trade.pnl == dec("200") and trade.r_multiple == pytest.approx(1.0)
    assert trade.trade_id == ids.trade_id(long_id)

    # The remaining 50,000 open a fresh short at the fill price.
    assert effect.opened is True
    pos = ledger.position("trend", "EUR_USD")
    assert pos is not None and effect.position is pos
    assert pos.position_id != long_id
    assert pos.qty == dec("-50000") and pos.avg_price == dec("1.10200")
    assert pos.entry_side is Side.SELL
    assert pos.entry_qty == dec("50000") and pos.exit_qty == 0
    assert pos.realized_pnl == 0 and pos.unrealized_pnl == 0
    assert pos.opened_ts == T0 + timedelta(minutes=1)
    assert ledger.cash == dec("100200")
    assert ledger.net_qty("EUR_USD") == dec("-50000")


def test_flip_from_short_to_long() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.SELL, qty="40000", price="1.10000")
    effect = execute(ledger, side=Side.BUY, qty="100000", price="1.10100", role=OrderRole.EXIT)
    # The short loses 40,000 * (1.10100 - 1.10000) = 40 USD; 60,000 remain long at 1.10100.
    assert effect.realized == dec("-40") and effect.closed_qty == dec("40000")
    assert effect.closed_trade is not None and effect.closed_trade.side is Side.SELL
    assert effect.closed_trade.pnl == dec("-40")
    pos = ledger.position("trend", "EUR_USD")
    assert pos is not None
    assert pos.qty == dec("60000") and pos.avg_price == dec("1.10100") and pos.entry_side is Side.BUY
    assert ledger.cash == dec("99960")


def test_flip_charges_the_commission_exactly_once() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.BUY, qty="100000", price="1.10000", commission="2")
    effect = execute(
        ledger, side=Side.SELL, qty="150000", price="1.10200", commission="3", role=OrderRole.EXIT
    )
    # cash: 100,000 - 2 + 200 - 3
    assert ledger.cash == dec("100195")
    assert ledger.fees_total == dec("5")
    trade, pos = effect.closed_trade, effect.position
    assert trade is not None and pos is not None
    # Whatever the split between the closed trade and the new position, every cent of
    # realised PnL and commission is attributed to exactly one of them.
    assert trade.pnl + (pos.realized_pnl - pos.fees) == ledger.cash - START
    assert trade.fees + pos.fees == dec("5")


def test_flipped_position_gets_its_own_identity_even_when_the_order_names_the_old_one() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    opened = execute(ledger, side=Side.BUY, qty="10000", price="1.10000", position_id="pos-original")
    assert opened.position is not None and opened.position.position_id == "pos-original"

    # An exit aimed at that position overfills: 10,000 close it, 5,000 open a short.
    effect = execute(
        ledger, side=Side.SELL, qty="15000", price="1.10100", role=OrderRole.EXIT, position_id="pos-original"
    )
    trade, short = effect.closed_trade, effect.position
    assert trade is not None and short is not None
    assert trade.trade_id == ids.trade_id("pos-original")
    # The short is a new position.  Under the old id its own round trip would repeat that trade id.
    assert short.position_id != "pos-original"
    assert short.qty == dec("-5000")
    closing = execute(ledger, side=Side.BUY, qty="5000", price="1.10100", role=OrderRole.EXIT)
    assert closing.closed_trade is not None and closing.closed_trade.trade_id != trade.trade_id


# --------------------------------------------------------------------------- currency conversion


def test_realized_pnl_of_a_jpy_pair_is_converted_to_the_account_currency() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    kit.rate("USD_JPY", 160.0)  # 1 JPY = 1/160 USD = 0.00625 USD exactly
    opened = execute(
        ledger,
        symbol="USD_JPY",
        side=Side.SELL,
        qty="100000",
        price="160.000",
        protect_stop="161.000",
        reference_price="160.010",
        commission="4",
    )
    pos = opened.position
    assert pos is not None
    # Risk: (161.000 - 160.000) * 100,000 = 100,000 JPY = 625 USD.
    assert pos.initial_risk == dec("625")

    effect = execute(
        ledger, symbol="USD_JPY", side=Side.BUY, qty="100000", price="158.000", role=OrderRole.TAKE_PROFIT
    )
    # (160.000 - 158.000) * 100,000 = 200,000 JPY = 1,250 USD.
    assert effect.realized == dec("1250")
    trade = effect.closed_trade
    assert trade is not None
    assert trade.pnl == dec("1246")  # net of the 4 USD commission
    assert trade.r_multiple == pytest.approx(1246 / 625)
    # Sold at 160.000 against a 160.010 reference: 1 pip (0.01) worse.
    assert trade.slippage_pips == pytest.approx(1.0)
    assert ledger.cash == dec("101246")


def test_conversion_uses_the_rate_in_force_when_the_fill_is_applied() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    kit.rate("USD_JPY", 160.0)
    execute(ledger, symbol="USD_JPY", side=Side.BUY, qty="50000", price="158.000")
    kit.rate("USD_JPY", 125.0)  # 1 JPY = 0.008 USD exactly
    effect = execute(
        ledger, symbol="USD_JPY", side=Side.SELL, qty="50000", price="160.000", role=OrderRole.EXIT
    )
    # 2.000 * 50,000 = 100,000 JPY at 0.008 = 800 USD
    assert effect.realized == dec("800")
    assert ledger.cash == dec("100800")


def test_mark_converts_unrealized_pnl_of_a_jpy_pair() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    kit.rate("USD_JPY", 160.0)
    execute(ledger, symbol="USD_JPY", side=Side.SELL, qty="100000", price="160.000")
    ledger.mark(raw_quote("USD_JPY", 158.990, 159.000))
    pos = ledger.position("trend", "USD_JPY")
    assert pos is not None
    # A short is bought back at the ask: (160.000 - 159.000) * 100,000 = 100,000 JPY = 625 USD.
    assert pos.mark_price == dec("159.000")
    assert pos.unrealized_pnl == dec("625")
    assert ledger.equity() == dec("100625")


def test_notional_account_converts_the_quote_currency() -> None:
    kit = make_ledger_kit()
    kit.rate("USD_JPY", 160.0)
    # 100,000 units * 160.000 JPY = 16,000,000 JPY = 100,000 USD; sign of the quantity is ignored.
    assert kit.ledger.notional_account("USD_JPY", dec("-100000"), dec("160.000")) == dec("100000")
    assert kit.ledger.notional_account("EUR_USD", dec("20000"), dec("1.10000")) == dec("22000")


def test_closing_without_a_conversion_rate_fails_safe_and_changes_nothing() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    # No USD_JPY rate has ever been seen: the entry is booked, its risk cannot be valued.
    opened = execute(
        ledger, symbol="USD_JPY", side=Side.BUY, qty="10000", price="160.000", protect_stop="159.000"
    )
    assert opened.position is not None and opened.position.initial_risk == 0

    with pytest.raises(ConversionUnavailable):
        execute(ledger, symbol="USD_JPY", side=Side.SELL, qty="10000", price="161.000", role=OrderRole.EXIT)
    pos = ledger.position("trend", "USD_JPY")
    assert pos is not None and pos.qty == dec("10000") and pos.realized_pnl == 0 and pos.exit_qty == 0
    assert ledger.cash == START and ledger.realized_total == 0

    # Once a rate exists the same fill books normally; the unknown risk leaves R at 0.
    kit.rate("USD_JPY", 160.0)
    effect = execute(
        ledger, symbol="USD_JPY", side=Side.SELL, qty="10000", price="161.000", role=OrderRole.EXIT
    )
    # 1.000 * 10,000 = 10,000 JPY = 62.50 USD
    assert effect.realized == dec("62.5")
    assert effect.closed_trade is not None and effect.closed_trade.r_multiple == 0.0


# --------------------------------------------------------------------------- contract size


def test_contract_size_multiplies_pnl_risk_and_notional() -> None:
    """XAU_USD: one unit is a 10-ounce contract and positions come in hundredths of a unit."""
    kit = make_ledger_kit(cfg=config_with(mutate=add_gold))
    ledger = kit.ledger
    opened = execute(
        ledger,
        symbol="XAU_USD",
        side=Side.BUY,
        qty="2.00",
        price="2000.00",
        protect_stop="1990.00",
        reference_price="1999.80",
    )
    pos = opened.position
    assert pos is not None and pos.qty == dec("2.00") and pos.avg_price == dec("2000.00")
    # Risk to the stop: 10.00 per ounce * 10 ounces * 2 units.
    assert pos.initial_risk == dec("200")
    assert ledger.notional_account("XAU_USD", dec("2.00"), dec("2000.00")) == dec("40000")

    ledger.mark(raw_quote("XAU_USD", 2004.00, 2004.30))
    # A long is worth its bid: 4.00 * 10 * 2 = 80.
    assert ledger.unrealized() == dec("80") and ledger.equity() == dec("100080")

    part = execute(ledger, symbol="XAU_USD", side=Side.SELL, qty="0.50", price="2004.00", role=OrderRole.EXIT)
    assert part.realized == dec("20")  # 4.00 * 10 * 0.5
    assert ledger.cash == dec("100020")

    closing = execute(
        ledger, symbol="XAU_USD", side=Side.SELL, qty="1.50", price="1996.00", role=OrderRole.STOP_LOSS
    )
    assert closing.realized == dec("-60")  # -4.00 * 10 * 1.5
    trade = closing.closed_trade
    assert trade is not None
    assert trade.qty == dec("2.00") and trade.pnl == dec("-40")
    # Exit price: (0.5 * 2004 + 1.5 * 1996) / 2 = 1998.
    assert trade.entry_price == dec("2000") and trade.exit_price == dec("1998")
    assert trade.initial_risk == dec("200") and trade.r_multiple == pytest.approx(-0.2)
    # Slippage is a price distance, not money: 0.20 above the reference = 2 pips of 0.1.
    assert trade.slippage_pips == pytest.approx(2.0)
    assert ledger.cash == dec("99960") and ledger.equity() == dec("99960")


def test_short_in_a_contract_instrument_is_marked_at_the_ask() -> None:
    kit = make_ledger_kit(cfg=config_with(mutate=add_gold))
    ledger = kit.ledger
    execute(ledger, symbol="XAU_USD", side=Side.SELL, qty="0.25", price="2000.00", protect_stop="2012.00")
    pos = ledger.position("trend", "XAU_USD")
    assert pos is not None and pos.qty == dec("-0.25")
    assert pos.initial_risk == dec("30")  # 12.00 * 10 * 0.25
    ledger.mark(raw_quote("XAU_USD", 1991.70, 1992.00))
    # Buying back costs the ask: (2000.00 - 1992.00) * 10 * 0.25 = 20.
    assert ledger.unrealized() == dec("20")


# --------------------------------------------------------------------------- commission


def test_commission_reduces_cash_accrues_on_the_position_and_nets_out_of_trade_pnl() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.BUY, qty="100000", price="1.10000", commission="3.30", protect_stop="1.09900")
    pos = ledger.position("trend", "EUR_USD")
    assert pos is not None and pos.fees == dec("3.30")
    assert ledger.cash == dec("99996.70")

    execute(ledger, side=Side.SELL, qty="50000", price="1.10100", commission="1.65", role=OrderRole.EXIT)
    assert pos.fees == dec("4.95")
    # 100,000 - 3.30 + 50 - 1.65
    assert ledger.cash == dec("100045.05")

    effect = execute(
        ledger, side=Side.SELL, qty="50000", price="1.10100", commission="1.65", role=OrderRole.EXIT
    )
    trade = effect.closed_trade
    assert trade is not None
    assert trade.fees == dec("6.60")
    # gross 100,000 * 0.00100 = 100; net 100 - 6.60 = 93.40; risk 100 -> R = 0.934
    assert trade.pnl == dec("93.40")
    assert trade.r_multiple == pytest.approx(0.934)
    assert ledger.cash == dec("100093.40")
    assert ledger.fees_total == dec("6.60") and ledger.realized_total == dec("100")
    # FillEffect.realized is gross of commission.
    assert effect.realized == dec("50")


def test_a_gross_winner_can_be_a_net_loser_after_fees() -> None:
    kit = make_ledger_kit()
    execute(kit.ledger, side=Side.BUY, qty="10000", price="1.10000", commission="1", protect_stop="1.09900")
    effect = execute(
        kit.ledger, side=Side.SELL, qty="10000", price="1.10010", commission="1", role=OrderRole.EXIT
    )
    trade = effect.closed_trade
    assert trade is not None
    # gross 10,000 * 0.00010 = 1.00; fees 2.00; net -1.00; risk 10 -> -0.1R
    assert trade.pnl == dec("-1") and not trade.is_win
    assert trade.r_multiple == pytest.approx(-0.1)


# --------------------------------------------------------------------------- mark-to-market


def test_mark_values_longs_at_the_bid_and_shorts_at_the_ask() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, strategy_id="trend", side=Side.BUY, qty="100000", price="1.10000")
    execute(ledger, strategy_id="meanrev", side=Side.SELL, qty="100000", price="1.10000")
    ledger.mark(raw_quote("EUR_USD", 1.10100, 1.10120))

    long_pos, short_pos = ledger.position("trend", "EUR_USD"), ledger.position("meanrev", "EUR_USD")
    assert long_pos is not None and short_pos is not None
    # The long could be sold at the bid: 100,000 * (1.10100 - 1.10000) = +100.
    assert long_pos.mark_price == dec("1.10100") and long_pos.unrealized_pnl == dec("100")
    # The short must be bought back at the ask: 100,000 * (1.10000 - 1.10120) = -120.
    assert short_pos.mark_price == dec("1.10120") and short_pos.unrealized_pnl == dec("-120")
    assert ledger.strategy_unrealized("trend") == dec("100")
    assert ledger.strategy_unrealized("meanrev") == dec("-120")
    # A fully hedged book is under water by exactly the spread: 100,000 * 0.00020 = 20.
    assert ledger.unrealized() == dec("-20")
    assert ledger.equity() == dec("99980")


def test_mark_only_touches_positions_in_the_quoted_symbol() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, symbol="EUR_USD", side=Side.BUY, qty="10000", price="1.10000")
    execute(ledger, symbol="GBP_USD", side=Side.BUY, qty="10000", price="1.25000")
    ledger.mark(raw_quote("GBP_USD", 1.25100, 1.25110))
    eur, gbp = ledger.position("trend", "EUR_USD"), ledger.position("trend", "GBP_USD")
    assert eur is not None and gbp is not None
    assert eur.mark_price is None and eur.unrealized_pnl == 0
    assert gbp.unrealized_pnl == dec("10")
    ledger.mark(raw_quote("XAU_USD", 2000.0, 2000.5))  # unknown symbols are ignored
    assert ledger.unrealized() == dec("10")


def test_mark_tracks_the_extremes_of_unrealized_pnl() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.BUY, qty="100000", price="1.10000", protect_stop="1.09800")
    for bid in (1.10100, 1.09950, 1.10030):
        ledger.mark(raw_quote("EUR_USD", bid, bid + 0.0001))
    pos = ledger.position("trend", "EUR_USD")
    assert pos is not None
    assert pos.unrealized_pnl == dec("30")
    assert pos.max_favorable == dec("100") and pos.max_adverse == dec("-50")
    effect = execute(ledger, side=Side.SELL, qty="100000", price="1.10030", role=OrderRole.EXIT)
    assert effect.closed_trade is not None
    assert effect.closed_trade.max_favorable == dec("100") and effect.closed_trade.max_adverse == dec("-50")


def test_unrealized_pnl_disappears_when_the_position_closes() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.BUY, qty="100000", price="1.10000")
    ledger.mark(raw_quote("EUR_USD", 1.10200, 1.10210))
    assert ledger.equity() == dec("100200")
    execute(ledger, side=Side.SELL, qty="100000", price="1.10200", role=OrderRole.EXIT)
    # The open profit became cash; it must not be counted twice.
    assert ledger.unrealized() == 0
    assert ledger.cash == dec("100200") and ledger.equity() == dec("100200")


# --------------------------------------------------------------------------- equity invariants


def test_equity_is_cash_plus_unrealized_and_matches_first_principles_after_each_mark() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    kit.rate("USD_JPY", 160.0)

    execute(
        ledger,
        strategy_id="trend",
        symbol="EUR_USD",
        side=Side.BUY,
        qty="100000",
        price="1.10000",
        commission="2",
    )
    execute(
        ledger,
        strategy_id="meanrev",
        symbol="EUR_USD",
        side=Side.SELL,
        qty="30000",
        price="1.10050",
        commission="1",
    )
    execute(
        ledger,
        strategy_id="trend",
        symbol="USD_JPY",
        side=Side.SELL,
        qty="50000",
        price="160.000",
        commission="1",
    )
    ledger.mark(raw_quote("EUR_USD", 1.10200, 1.10210))
    ledger.mark(raw_quote("USD_JPY", 160.390, 160.400))
    # trend EUR long   : 100,000 * (1.10200 - 1.10000)          = +200.00
    # meanrev EUR short: 30,000 * (1.10050 - 1.10210)           =  -48.00
    # trend JPY short  : 50,000 * (160.000 - 160.400) * 0.00625 = -125.00
    assert ledger.unrealized() == dec("27")
    assert ledger.cash == dec("99996")  # only the 4 USD of commissions so far
    assert ledger.equity() == ledger.cash + ledger.unrealized() == dec("100023")

    # Realise half of the EUR long at the bid, then re-mark at the same quote.
    execute(
        ledger,
        strategy_id="trend",
        side=Side.SELL,
        qty="50000",
        price="1.10200",
        commission="1",
        role=OrderRole.EXIT,
    )
    ledger.mark(raw_quote("EUR_USD", 1.10200, 1.10210))
    # cash: 99,996 + 100 - 1 = 100,095; unrealized: 100 - 48 - 125 = -73
    assert ledger.cash == dec("100095")
    assert ledger.unrealized() == dec("-73")
    assert ledger.equity() == dec("100022")  # the only change is the 1 USD commission


def test_partial_close_at_the_mark_price_does_not_change_equity() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.BUY, qty="100000", price="1.10000")
    ledger.mark(raw_quote("EUR_USD", 1.10200, 1.10210))
    assert ledger.equity() == dec("100200")

    # Sell 40% exactly at the mark, free of commission: +80 moves from unrealized to cash.
    execute(ledger, side=Side.SELL, qty="40000", price="1.10200", role=OrderRole.EXIT)
    assert ledger.cash == dec("100080")
    # 60,000 are still open and still worth 60,000 * 0.00200 = 120.
    assert ledger.unrealized() == dec("120")
    assert ledger.equity() == dec("100200")


def test_losing_partial_close_does_not_understate_equity() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.BUY, qty="100000", price="1.10000")
    ledger.mark(raw_quote("EUR_USD", 1.08600, 1.08610))
    # 100,000 * (1.08600 - 1.10000) = -1,400: a 1.4% drawdown of the 100,000 account.
    assert ledger.equity() == dec("98600")

    execute(ledger, side=Side.SELL, qty="50000", price="1.08600", role=OrderRole.EXIT)
    # Halving the position at the mark realises -700 and leaves -700 open: equity is unchanged.
    # (Reading 97,900 here would show a 2.1% loss and trip a 2% daily-loss breaker for nothing.)
    assert ledger.equity() == dec("98600")


def test_remark_after_a_partial_close_restores_the_true_equity() -> None:
    """Marking again after a fill changes nothing: the fill had already revalued the position."""
    kit = make_ledger_kit()
    ledger = kit.ledger
    execute(ledger, side=Side.BUY, qty="100000", price="1.10000")
    quote = raw_quote("EUR_USD", 1.10200, 1.10210)
    ledger.mark(quote)
    execute(ledger, side=Side.SELL, qty="40000", price="1.10200", role=OrderRole.EXIT)
    ledger.mark(quote)
    assert ledger.unrealized() == dec("120") and ledger.equity() == dec("100200")


# --------------------------------------------------------------------------- ClosedTrade details


@pytest.mark.parametrize(
    ("side", "reference", "fill", "expected_pips"),
    [
        (Side.BUY, "1.10000", "1.10012", 1.2),  # bought higher than expected: adverse
        (Side.BUY, "1.10000", "1.09995", -0.5),  # bought lower: favourable
        (Side.SELL, "1.10000", "1.09980", 2.0),  # sold lower than expected: adverse
        (Side.SELL, "1.10000", "1.10003", -0.3),  # sold higher: favourable
    ],
)
def test_slippage_pips_are_positive_when_the_entry_fill_is_worse_than_the_reference(
    side: Side, reference: str, fill: str, expected_pips: float
) -> None:
    kit = make_ledger_kit()
    execute(kit.ledger, side=side, qty="10000", price=fill, reference_price=reference)
    effect = execute(kit.ledger, side=side.opposite, qty="10000", price=fill, role=OrderRole.EXIT)
    assert effect.closed_trade is not None
    assert effect.closed_trade.slippage_pips == pytest.approx(expected_pips)


def test_slippage_is_zero_without_a_reference_price() -> None:
    kit = make_ledger_kit()
    execute(kit.ledger, side=Side.BUY, qty="10000", price="1.10000")
    effect = execute(kit.ledger, side=Side.SELL, qty="10000", price="1.10000", role=OrderRole.EXIT)
    assert effect.closed_trade is not None and effect.closed_trade.slippage_pips == 0.0


def test_signal_to_fill_latency_runs_from_the_signal_bar_to_the_first_entry_fill() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    order = make_order(side=Side.BUY, qty="100000", signal_ts=T0)
    ledger.apply_fill(make_fill(order, "1.10000", qty="40000", ts=T0 + timedelta(seconds=2.5)), order)
    ledger.apply_fill(make_fill(order, "1.10000", qty="60000", ts=T0 + timedelta(seconds=9)), order)
    effect = execute(ledger, side=Side.SELL, qty="100000", price="1.10000", role=OrderRole.EXIT)
    assert effect.closed_trade is not None
    assert effect.closed_trade.signal_to_fill_s == 2.5
    assert effect.closed_trade.opened_ts == T0 + timedelta(seconds=2.5)


def test_signal_to_fill_latency_is_zero_when_unknown_and_never_negative() -> None:
    kit = make_ledger_kit()
    execute(kit.ledger, side=Side.BUY, qty="1000", price="1.10000")  # no signal timestamp
    unknown = execute(kit.ledger, side=Side.SELL, qty="1000", price="1.10000", role=OrderRole.EXIT)
    assert unknown.closed_trade is not None and unknown.closed_trade.signal_to_fill_s == 0.0

    # A fill stamped before the signal (clock skew between venue and bar feed) clamps to zero.
    execute(
        kit.ledger, side=Side.BUY, qty="1000", price="1.10000", signal_ts=T0 + timedelta(seconds=5), ts=T0
    )
    skewed = execute(kit.ledger, side=Side.SELL, qty="1000", price="1.10000", role=OrderRole.EXIT)
    assert skewed.closed_trade is not None and skewed.closed_trade.signal_to_fill_s == 0.0


@pytest.mark.parametrize(
    ("role", "reason", "expected"),
    [
        (OrderRole.STOP_LOSS, "", "stop_loss"),
        (OrderRole.STOP_LOSS, "ignored for protective orders", "stop_loss"),
        (OrderRole.TAKE_PROFIT, "", "take_profit"),
        (OrderRole.EXIT, "time_stop", "time_stop"),
        (OrderRole.EXIT, "", "exit"),
        (OrderRole.FLATTEN, "kill_switch", "kill_switch"),
        (OrderRole.FLATTEN, "", "flatten"),
    ],
)
def test_exit_reason_follows_the_role_of_the_closing_order(
    role: OrderRole, reason: str, expected: str
) -> None:
    kit = make_ledger_kit()
    execute(kit.ledger, side=Side.BUY, qty="1000", price="1.10000")
    effect = execute(kit.ledger, side=Side.SELL, qty="1000", price="1.10000", role=role, reason=reason)
    assert effect.closed_trade is not None
    assert effect.closed_trade.exit_reason == expected


def test_exit_reason_is_that_of_the_fill_that_flattened_the_position() -> None:
    kit = make_ledger_kit()
    execute(kit.ledger, side=Side.BUY, qty="2000", price="1.10000")
    execute(kit.ledger, side=Side.SELL, qty="1000", price="1.10100", role=OrderRole.EXIT, reason="scale_out")
    effect = execute(kit.ledger, side=Side.SELL, qty="1000", price="1.09900", role=OrderRole.STOP_LOSS)
    assert effect.closed_trade is not None and effect.closed_trade.exit_reason == "stop_loss"


def test_r_multiple_is_zero_when_the_position_never_had_a_stop() -> None:
    kit = make_ledger_kit()
    execute(kit.ledger, side=Side.BUY, qty="1000", price="1.10000")
    effect = execute(kit.ledger, side=Side.SELL, qty="1000", price="1.10500", role=OrderRole.EXIT)
    trade = effect.closed_trade
    assert trade is not None
    assert trade.pnl == dec("5") and trade.initial_risk == 0 and trade.r_multiple == 0.0


def test_stop_out_at_the_stop_price_is_minus_one_r_before_fees() -> None:
    kit = make_ledger_kit()
    execute(kit.ledger, side=Side.BUY, qty="50000", price="1.10000", protect_stop="1.09800")
    effect = execute(kit.ledger, side=Side.SELL, qty="50000", price="1.09800", role=OrderRole.STOP_LOSS)
    trade = effect.closed_trade
    assert trade is not None
    # 50,000 * 0.00200 = 100 at risk, 100 lost.
    assert trade.pnl == dec("-100") and trade.initial_risk == dec("100")
    assert trade.r_multiple == pytest.approx(-1.0)


def test_r_multiple_of_a_trade_that_risked_only_cents() -> None:
    kit = make_ledger_kit()
    execute(kit.ledger, side=Side.BUY, qty="100", price="1.10000", protect_stop="1.09800")
    effect = execute(kit.ledger, side=Side.SELL, qty="100", price="1.10100", role=OrderRole.EXIT)
    trade = effect.closed_trade
    assert trade is not None
    # 100 * 0.00200 = 0.20 at risk, 100 * 0.00100 = 0.10 won: +0.5R, however small the stake.
    assert trade.initial_risk == dec("0.20") and trade.pnl == dec("0.10")
    assert trade.r_multiple == pytest.approx(0.5)


# --------------------------------------------------------------------------- maintenance operations


def test_set_protection_overwrites_stop_and_target_of_an_open_position_only() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    assert ledger.set_protection("trend", "EUR_USD", stop_loss=dec("1.0"), take_profit=None) is None
    execute(ledger, side=Side.BUY, qty="1000", price="1.10000", protect_stop="1.09800")
    pos = ledger.set_protection("trend", "EUR_USD", stop_loss=dec("1.09900"), take_profit=dec("1.10500"))
    assert pos is not None and pos.stop_loss == dec("1.09900") and pos.take_profit == dec("1.10500")


def test_adjust_cash_is_tracked_separately_from_trading_pnl() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    ledger.adjust_cash(dec("-12.34"))  # financing charge
    ledger.adjust_cash(dec("5000"))  # deposit
    assert ledger.cash == dec("104987.66")
    assert ledger.adjustments_total == dec("4987.66")
    assert ledger.realized_total == 0 and ledger.fees_total == 0


def test_force_position_qty_overwrites_or_removes_a_position() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    ledger.force_position_qty("trend", "EUR_USD", dec("5"))  # nothing to overwrite: no-op
    assert ledger.positions == {}
    execute(ledger, side=Side.BUY, qty="1000", price="1.10000")
    ledger.force_position_qty("trend", "EUR_USD", dec("700"))
    pos = ledger.position("trend", "EUR_USD")
    assert pos is not None and pos.qty == dec("700") and pos.avg_price == dec("1.10000")
    ledger.force_position_qty("trend", "EUR_USD", dec("0"))
    assert ledger.position("trend", "EUR_USD") is None and ledger.positions == {}


def test_restore_loads_cash_and_drops_flat_positions() -> None:
    kit = make_ledger_kit()
    ledger = kit.ledger
    live = Position("p1", BOOK, "trend", "EUR_USD", qty=dec("1000"), avg_price=dec("1.10000"))
    flat = Position("p2", BOOK, "trend", "GBP_USD")
    ledger.restore(dec("98765.43"), [live, flat])
    assert ledger.cash == dec("98765.43")
    assert ledger.position("trend", "EUR_USD") is live
    assert list(ledger.positions) == [("trend", "EUR_USD")]
