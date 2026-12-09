"""RiskEngine: the gatekeeper between a strategy's intent and the order manager.

The default world is described in ``tests.risk_factories``.  The canonical entry
used throughout is a market BUY of EUR_USD with the ask at 1.10010 and the stop
at 1.09810:

    risk budget   100,000 equity x 0.5 capital weight x 1.0 symbol weight x 0.5% = 250 USD
    loss per unit 20.0 pips to the stop + 0.5 pip slippage allowance = 0.00205 USD
    quantity      250 / 0.00205 = 121,951.2 -> 121,951 units (rounded down to the lot step)
    notional      121,951 x 1.10010 = 134,158 USD

Every other expectation is derived the same way, by hand, next to its assertion.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

import pytest

from tests.helpers import T0
from tests.risk_factories import (
    BOOK,
    DEFAULT_QUOTES,
    RiskHarness,
    add_eur_gbp,
    add_gold,
    alternating,
    build_harness,
    closed_trade,
    config_with,
    make_profile,
    paired,
)
from tradesys.config.schema import CooldownConfig, ThrottleConfig
from tradesys.core import ids
from tradesys.core.types import (
    HaltClear,
    HaltLevel,
    HaltScope,
    HealthState,
    IntentType,
    OrderType,
    Regime,
    RiskAction,
    RiskCheck,
    RiskDecision,
    RolloutStage,
    Side,
    StrategyMode,
    Timeframe,
    TradeIntent,
)
from tradesys.data.sessions import NewsCalendar, NewsEvent, TradingCalendar
from tradesys.risk.breakers import BreakerMonitor, daily_loss_key
from tradesys.risk.engine import CooldownTracker, EntryThrottle, StrategyProfile
from tradesys.risk.exposure import RiskLeg

#: The canonical entry (see the module docstring).
BASE_QTY = Decimal(121_951)
#: Account-currency notional of one unit bought at the 1.10010 ask.
UNIT = 1.10010
#: Account-currency loss of one unit stopped out 20 pips away, plus the 0.5 pip allowance.
RISK_UNIT = 0.00205
SATURDAY = datetime(2026, 3, 14, 12, 0, tzinfo=UTC)


def assert_rejected(decision: RiskDecision, code: str) -> None:
    assert decision.action is RiskAction.REJECTED, (
        f"expected {code}, got {decision.action} ({decision.reason})"
    )
    assert decision.reject_code == code, f"expected {code}, got {decision.reject_code} ({decision.reason})"
    assert not decision.approved
    assert decision.approved_qty == 0 and decision.risk_amount == 0.0


def failed(decision: RiskDecision) -> list[tuple[str, str]]:
    """(control name, code) of every control that did not pass, in evaluation order."""
    return [(c.name, c.code) for c in decision.checks if not c.passed]


def check(decision: RiskDecision, name: str) -> RiskCheck:
    matches = [c for c in decision.checks if c.name == name]
    assert len(matches) == 1, f"{name}: {len(matches)} checks in {[c.name for c in decision.checks]}"
    return matches[0]


def live_guarded(**rollout_guarded: Any) -> RiskHarness:
    """A live book whose ``trend`` strategy is still in the guarded stage."""
    profile = make_profile("trend", book="live", mode=StrategyMode.LIVE, stage=RolloutStage.GUARDED)
    return build_harness(
        book="live", profiles=[profile], rollout={"guarded": rollout_guarded} if rollout_guarded else None
    )


def degrade(h: RiskHarness, strategy_id: str = "trend") -> None:
    """Twelve trades with zero expectancy: the default health policy grades that DEGRADED."""
    for pnl in (100, -100) * 6:
        h.health.on_trade(closed_trade(pnl, strategy_id=strategy_id))
    assert h.health.state(strategy_id) is HealthState.DEGRADED


def stress(h: RiskHarness) -> None:
    """Make every pair move as one, so the mean |correlation| is 1."""
    a = alternating(40)
    h.feed_returns({"EUR_USD": a, "GBP_USD": a, "USD_JPY": [-x for x in a]})
    assert h.corr.is_stressed()


# =========================================================================== sizing


def test_canonical_entry_is_sized_from_risk_budget_and_stop_distance() -> None:
    h = build_harness()
    decision = h.enter(Side.BUY, stop=1.09810)

    assert decision.action is RiskAction.APPROVED and decision.approved
    assert decision.approved_qty == BASE_QTY and decision.requested_qty == BASE_QTY
    # 121,951 x 0.00205 = 249.99955: the budget is approached from below, never exceeded.
    assert decision.risk_amount == pytest.approx(249.99955)
    assert decision.risk_amount <= 250.0 < float(BASE_QTY + 1) * RISK_UNIT
    assert decision.reference_price == Decimal("1.10010")  # a buy pays the ask
    assert decision.stop_loss == Decimal("1.09810") and decision.take_profit is None
    assert decision.side is Side.BUY
    assert (decision.book, decision.strategy_id, decision.symbol) == (BOOK, "trend", "EUR_USD")
    assert decision.reject_code is None and decision.reason == "approved"
    assert decision.equity == 100_000.0
    assert decision.ts == T0 and decision.policy_version == "test-policy"
    assert failed(decision) == []
    assert check(decision, "sizing_base").value == pytest.approx(250.0)


def test_short_entry_is_sized_from_the_bid() -> None:
    h = build_harness()
    decision = h.enter(Side.SELL, stop=1.10200)
    # Sold at the 1.10000 bid, stop 20 pips above: the same 0.00205 per unit.
    assert decision.action is RiskAction.APPROVED
    assert decision.approved_qty == BASE_QTY
    assert decision.reference_price == Decimal("1.10000") and decision.stop_loss == Decimal("1.10200")
    assert decision.side is Side.SELL


def test_jpy_quoted_pair_is_sized_in_account_currency() -> None:
    h = build_harness()
    decision = h.enter(Side.BUY, symbol="USD_JPY", stop=159.705)
    # Ask 160.005, stop 159.705: 30.0 pips + 0.5 pip allowance = 0.305 JPY per unit.
    # At the 160.000 mid one JPY is 0.00625 USD -> 0.00190625 USD per unit.
    # 250 / 0.00190625 = 131,147.5 -> 131,147 units.
    assert decision.action is RiskAction.APPROVED
    assert decision.approved_qty == 131_147
    assert decision.risk_amount == pytest.approx(131_147 * 0.305 * 0.00625)
    assert decision.risk_amount <= 250.0
    assert decision.reference_price == Decimal("160.005") and decision.stop_loss == Decimal("159.705")

    short = build_harness().enter(Side.SELL, symbol="USD_JPY", stop=160.295)  # bid 159.995 + 30 pips
    assert short.approved_qty == 131_147 and short.reference_price == Decimal("159.995")


def test_cross_priced_below_one_is_sized_through_its_quote_currency() -> None:
    profile = make_profile("trend", symbol_weights={"EUR_GBP": 1.0})
    quotes = {**DEFAULT_QUOTES, "EUR_GBP": (0.85000, 0.85010)}
    h = build_harness(mutate=add_eur_gbp, profiles=[profile], quotes=quotes)
    decision = h.enter(symbol="EUR_GBP", stop=0.84810, take_profit=0.85510)
    # Ask 0.85010, stop 0.84810: 20 pips + 0.5 = 0.00205 GBP per unit.  One GBP is 1.25005 USD (the
    # GBP_USD mid) -> 0.0025626025 USD per unit; 250 / 0.0025626025 = 97,557.07
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 97_557
    assert decision.risk_amount == pytest.approx(97_557 * 0.00205 * 1.25005)
    assert decision.risk_amount <= 250.0
    assert decision.reference_price == Decimal("0.85010")
    assert decision.stop_loss == Decimal("0.84810") and decision.take_profit == Decimal("0.85510")

    # A resting buy limit under the market, 20 pips above its stop: the same size.
    resting = h.enter(symbol="EUR_GBP", order_type=OrderType.LIMIT, entry_price=0.84900, stop=0.84700)
    assert resting.action is RiskAction.APPROVED and resting.approved_qty == 97_557
    assert resting.reference_price == Decimal("0.84900")


def test_contract_size_scales_the_loss_per_unit_and_the_notional() -> None:
    profile = make_profile("trend", symbol_weights={"XAU_USD": 1.0})
    quotes = {**DEFAULT_QUOTES, "XAU_USD": (2000.30, 2000.50)}
    h = build_harness(mutate=add_gold, profiles=[profile], quotes=quotes)
    decision = h.enter(symbol="XAU_USD", stop=1990.50)
    # Ask 2000.50, stop 1990.50: 10.00 + 0.05 (half a 0.1 pip) = 10.05 USD per ounce, so 100.50 USD
    # per 10-ounce contract; 250 / 100.5 = 2.4876 -> 2.48 contracts (the step is 0.01).
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == Decimal("2.48")
    assert decision.risk_amount == pytest.approx(249.24)  # 2.48 x 100.50

    # One contract is 10 x 2000.50 = 20,005 USD of notional.  With a single trade capped at
    # 0.25 x equity: 25,000 / 20,005 = 1.2497 -> 1.24 contracts.
    capped = build_harness(
        mutate=add_gold, profiles=[profile], quotes=quotes, risk={"sizing": {"max_trade_leverage": 0.25}}
    ).enter(symbol="XAU_USD", stop=1990.50)
    assert capped.action is RiskAction.RESIZED and capped.approved_qty == Decimal("1.24")
    assert failed(capped) == [("trade_leverage", "MAX_TRADE_LEVERAGE")]
    assert 1.24 * 20_005.0 <= 25_000.0 < 1.25 * 20_005.0


def test_wider_stop_means_proportionally_smaller_size() -> None:
    h = build_harness()
    decision = h.enter(stop=1.09610)
    # 40.0 pips + 0.5 = 0.00405 per unit; 250 / 0.00405 = 61,728.4
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 61_728


@pytest.mark.parametrize(
    ("profile_kwargs", "expected"),
    [
        ({"capital_weight": 0.25}, 60_975),  # bucket 25,000 -> 125 USD -> 125 / 0.00205 = 60,975.6
        ({"symbol_weights": {"EUR_USD": 0.5}}, 60_975),  # 50,000 x 0.5 x 0.5% = 125 USD
        ({"risk_per_trade_pct": 0.2}, 48_780),  # 50,000 x 0.2% = 100 USD -> 48,780.5
        ({"capital_weight": 0.2, "symbol_weights": {"EUR_USD": 0.4}}, 19_512),  # 20,000 x 0.4 x 0.5% = 40 USD
    ],
)
def test_risk_budget_scales_with_capital_weight_symbol_weight_and_risk_pct(
    profile_kwargs: dict[str, Any], expected: int
) -> None:
    h = build_harness(profiles=[make_profile("trend", **profile_kwargs)])
    decision = h.enter()
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == expected


def test_policy_risk_per_trade_applies_when_the_strategy_has_no_override() -> None:
    h = build_harness(risk={"sizing": {"risk_per_trade_pct": 0.3}})
    # 50,000 x 0.3% = 150 USD -> 150 / 0.00205 = 73,170.7
    assert h.enter().approved_qty == 73_170
    # A strategy-level override wins over the policy default: 50,000 x 0.1% = 50 USD -> 24,390.2
    override = build_harness(
        risk={"sizing": {"risk_per_trade_pct": 0.3}}, profiles=[make_profile("trend", risk_per_trade_pct=0.1)]
    )
    assert override.enter().approved_qty == 24_390


def test_slippage_allowance_widens_the_assumed_loss() -> None:
    h = build_harness(risk={"sizing": {"slippage_allowance_pips": 2.0}})
    # 20 pips + 2 pips = 0.0022 per unit; 250 / 0.0022 = 113,636.4
    decision = h.enter()
    assert decision.approved_qty == 113_636
    assert decision.risk_amount == pytest.approx(113_636 * 0.0022)


def test_equity_includes_open_profit() -> None:
    h = build_harness()
    # 100,000 GBP_USD bought at 1.23000 and marked at the 1.25000 bid: +2,000 unrealised.
    h.open_position("trend", "GBP_USD", Side.BUY, "100000", "1.23000", stop="1.24905")
    decision = h.enter()
    # Equity 102,000 -> bucket 51,000 -> 255 USD -> 255 / 0.00205 = 124,390.2
    assert decision.equity == pytest.approx(102_000.0)
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 124_390


def test_confidence_scales_size_down_and_is_recorded() -> None:
    h = build_harness()
    decision = h.enter(confidence=0.5)
    # 250 x 0.5 = 125 USD -> 60,975.6
    assert decision.approved_qty == 60_975
    scaled = check(decision, "confidence")
    assert scaled.multiplier == 0.5 and scaled.value == pytest.approx(125.0)
    # Full conviction leaves no scaling entry in the audit trail.
    assert "confidence" not in [c.name for c in build_harness().enter().checks]


def test_degraded_strategy_trades_half_size() -> None:
    h = build_harness()
    degrade(h)
    decision = h.enter()
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 60_975
    assert check(decision, "health").multiplier == 0.5
    assert check(decision, "strategy_state").detail == "DEGRADED"


def test_strategy_on_probation_trades_quarter_size() -> None:
    h = build_harness()
    h.health.quarantine("trend", "operator")
    h.health.reinstate("trend")
    assert h.health.state("trend") is HealthState.PROBATION
    decision = h.enter()
    # 250 x 0.25 = 62.5 USD -> 30,487.8
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 30_487
    assert check(decision, "health").multiplier == 0.25


def test_correlation_stress_halves_every_new_trade() -> None:
    h = build_harness()
    stress(h)
    decision = h.enter()
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 60_975
    assert check(decision, "correlation_stress").multiplier == 0.5


def test_correlation_stress_is_ignored_when_the_control_is_disabled() -> None:
    h = build_harness(risk={"correlation": {"enabled": False}})
    a = alternating(40)
    h.feed_returns({"EUR_USD": a, "GBP_USD": a, "USD_JPY": a})
    decision = h.enter()
    assert decision.approved_qty == BASE_QTY
    names = {c.name for c in decision.checks}
    assert not names & {"correlation_stress", "correlated_cluster", "portfolio_risk"}


def test_guarded_live_strategy_trades_a_tenth() -> None:
    h = live_guarded()
    decision = h.enter()
    # 250 x 0.1 = 25 USD -> 12,195.1
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 12_195
    assert decision.book == "live"
    assert check(decision, "guarded_stage").multiplier == 0.1


@pytest.mark.parametrize(
    ("mode", "stage"),
    [
        (StrategyMode.LIVE, RolloutStage.FULL),  # promoted
        (StrategyMode.PAPER, RolloutStage.GUARDED),  # the stage only matters in the live book
    ],
)
def test_guarded_scaling_applies_only_to_guarded_live_strategies(
    mode: StrategyMode, stage: RolloutStage
) -> None:
    profile = make_profile("trend", book="live", mode=mode, stage=stage)
    h = build_harness(book="live", profiles=[profile], rollout={"guarded": {"max_qty": "1000"}})
    decision = h.enter()
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == BASE_QTY


def test_all_multipliers_compound() -> None:
    h = live_guarded()
    degrade(h)
    stress(h)
    decision = h.enter(confidence=0.5)
    # 250 x 0.5 (confidence) x 0.5 (degraded) x 0.5 (stress) x 0.1 (guarded) = 3.125 USD
    # 3.125 / 0.00205 = 1,524.4
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 1_524
    assert decision.risk_amount == pytest.approx(1_524 * RISK_UNIT)
    multipliers = {c.name: c.multiplier for c in decision.checks if c.multiplier != 1.0}
    assert multipliers == {"confidence": 0.5, "health": 0.5, "correlation_stress": 0.5, "guarded_stage": 0.1}


def test_risk_is_clipped_to_the_ceiling_as_a_percent_of_equity() -> None:
    # The strategy asks for 2% of the whole account (2,000 USD); the policy ceiling is 1% (1,000 USD).
    h = build_harness(profiles=[make_profile("trend", capital_weight=1.0, risk_per_trade_pct=2.0)])
    decision = h.enter(stop=1.09010)
    # 100.0 pips + 0.5 = 0.01005 per unit; 1,000 / 0.01005 = 99,502.5 (unclipped it would be 199,004)
    assert decision.action is RiskAction.APPROVED
    assert decision.approved_qty == 99_502
    assert decision.risk_amount == pytest.approx(99_502 * 0.01005)
    assert decision.risk_amount <= 1_000.0
    assert check(decision, "risk_ceiling").limit == pytest.approx(1_000.0)


def test_risk_below_the_ceiling_is_not_clipped() -> None:
    h = build_harness(profiles=[make_profile("trend", capital_weight=1.0, risk_per_trade_pct=0.9)])
    decision = h.enter(stop=1.09010)
    # 900 / 0.01005 = 89,552.2
    assert decision.approved_qty == 89_552
    assert "risk_ceiling" not in [c.name for c in decision.checks]


def test_ceiling_follows_its_config() -> None:
    h = build_harness(risk={"sizing": {"max_risk_per_trade_pct_equity": 0.1}})
    decision = h.enter()
    # Ceiling 0.1% of 100,000 = 100 USD (below the 250 budget) -> 100 / 0.00205 = 48,780.5
    assert decision.approved_qty == 48_780 and decision.risk_amount <= 100.0


def test_degraded_strategy_is_still_halved_when_its_budget_exceeds_the_ceiling() -> None:
    # The strategy asks for 4% of the account (4,000 USD); the ceiling allows 1% (1,000 USD).
    profile = make_profile("trend", capital_weight=1.0, risk_per_trade_pct=4.0)
    healthy = build_harness(profiles=[profile]).enter(stop=1.09010)
    assert healthy.approved_qty == 99_502  # the ceiling: 1,000 / 0.01005

    h = build_harness(profiles=[profile])
    degrade(h)
    degraded = h.enter(stop=1.09010)
    # A DEGRADED strategy is meant to trade smaller than a healthy one: half of 1,000 USD
    # -> 500 / 0.01005 = 49,751.2
    assert degraded.approved_qty == 49_751


def test_guarded_strategy_trades_a_tenth_of_its_full_stage_size_even_above_the_ceiling() -> None:
    def run(stage: RolloutStage) -> RiskDecision:
        profile = make_profile(
            "trend",
            book="live",
            mode=StrategyMode.LIVE,
            stage=stage,
            capital_weight=1.0,
            risk_per_trade_pct=4.0,
        )
        return build_harness(book="live", profiles=[profile]).enter(stop=1.09010)

    full, guarded = run(RolloutStage.FULL), run(RolloutStage.GUARDED)
    assert full.approved_qty == 99_502  # clipped to 1,000 USD
    # A tenth of what the strategy may risk at full stage: 100 USD -> 100 / 0.01005 = 9,950.2
    assert guarded.approved_qty == 9_950


def test_quantity_is_floored_to_the_lot_step_never_rounded_up() -> None:
    def lots(raw: dict[str, Any]) -> None:
        raw["instruments"][0].update({"qty_step": "1000", "min_qty": "1000"})

    h = build_harness(mutate=lots)
    decision = h.enter()
    # 121,951.2 units fit the budget; the nearest lot is 122,000 but that would risk 250.10 USD.
    assert decision.action is RiskAction.APPROVED
    assert decision.approved_qty == 121_000
    assert decision.risk_amount == pytest.approx(248.05)
    assert 122_000 * RISK_UNIT > 250.0


def test_size_below_the_minimum_lot_is_rejected_not_rounded_up() -> None:
    def lots(raw: dict[str, Any]) -> None:
        raw["instruments"][0].update({"qty_step": "1", "min_qty": "1000"})

    h = build_harness(mutate=lots)
    # 250 x 0.005 = 1.25 USD -> 609.8 units, under the 1,000 minimum.
    decision = h.enter(confidence=0.005)
    assert_rejected(decision, "SIZE_BELOW_MINIMUM")
    assert decision.requested_qty == 609
    # The same budget is fine once it covers one minimum lot: 250 x 0.01 = 2.5 USD -> 1,219.5 units.
    assert build_harness(mutate=lots).enter(confidence=0.01).approved_qty == 1_219


def test_budget_for_exactly_one_minimum_lot_is_tradeable() -> None:
    def lots(raw: dict[str, Any]) -> None:
        raw["instruments"][0].update({"qty_step": "1000", "min_qty": "1000"})

    # 250 x 0.0125 = 3.125 USD -> 1,524.4 units -> one 1,000 lot, which is exactly the minimum.
    decision = build_harness(mutate=lots).enter(confidence=0.0125)
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 1_000
    assert decision.risk_amount == pytest.approx(2.05)


def test_budget_smaller_than_one_unit_is_rejected() -> None:
    decision = build_harness().enter(confidence=1e-6)  # 0.00025 USD buys 0.12 units
    assert_rejected(decision, "SIZE_BELOW_MINIMUM")
    assert decision.requested_qty == 0


def test_small_positive_equity_is_sized_like_any_other() -> None:
    # 0.80 USD of equity is not "no equity": the trade fails on size (0.002 USD buys 0.97 units).
    decision = build_harness(cash="0.80").enter()
    assert_rejected(decision, "SIZE_BELOW_MINIMUM")
    assert decision.equity == pytest.approx(0.8)


@pytest.mark.parametrize("cash", ["0", "-250"])
def test_no_entries_without_positive_equity(cash: str) -> None:
    assert_rejected(build_harness(cash=cash).enter(), "NO_EQUITY")


def test_entry_fails_safe_without_a_conversion_rate() -> None:
    def add_cross(raw: dict[str, Any]) -> None:
        raw["instruments"].append(
            {"symbol": "EUR_JPY", "pip_size": "0.01", "price_precision": 3, "group": "jpy"}
        )

    profile = make_profile("trend", symbol_weights={"EUR_JPY": 1.0})
    # EUR_JPY itself is quoted, but nothing that turns JPY into USD has ticked yet: neither
    # USD_JPY (the direct rate) nor EUR_USD (the cross through EUR_JPY).
    h = build_harness(mutate=add_cross, profiles=[profile], quotes={"EUR_JPY": (176.000, 176.010)})
    assert_rejected(h.enter(symbol="EUR_JPY", stop=175.710), "NO_CONVERSION_RATE")
    h.quote("USD_JPY", 159.995, 160.005)  # mid 160.000 -> 1 JPY = 0.00625 USD
    decision = h.enter(symbol="EUR_JPY", stop=175.710)
    # Ask 176.010 - 175.710 = 30 pips + 0.5 = 0.305 JPY = 0.00190625 USD per unit -> 131,147 units,
    # i.e. 131,147 x 176.010 x 0.00625 = 144,270 USD notional.
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 131_147


# =========================================================================== resting entries


def test_resting_limit_entry_is_sized_from_its_limit_price() -> None:
    h = build_harness()
    decision = h.enter(Side.BUY, order_type=OrderType.LIMIT, entry_price=1.09900, stop=1.09700)
    assert decision.action is RiskAction.APPROVED
    assert decision.approved_qty == BASE_QTY  # 20 pips from the limit to the stop
    assert decision.reference_price == Decimal("1.09900")

    sell = build_harness().enter(Side.SELL, order_type=OrderType.LIMIT, entry_price=1.10100, stop=1.10300)
    assert sell.approved_qty == BASE_QTY and sell.reference_price == Decimal("1.10100")


def test_marketable_limit_is_sized_from_the_market_price() -> None:
    h = build_harness()
    # A buy limit above the ask fills at the ask: the stop distance is measured from 1.10010.
    decision = h.enter(Side.BUY, order_type=OrderType.LIMIT, entry_price=1.10100, stop=1.09810)
    assert decision.action is RiskAction.APPROVED
    assert decision.approved_qty == BASE_QTY and decision.reference_price == Decimal("1.10010")


def test_stop_entry_is_sized_from_its_trigger_and_must_lie_beyond_the_market() -> None:
    h = build_harness()
    decision = h.enter(Side.BUY, order_type=OrderType.STOP, entry_price=1.10200, stop=1.10000)
    assert decision.action is RiskAction.APPROVED
    assert decision.approved_qty == BASE_QTY and decision.reference_price == Decimal("1.10200")

    sell = build_harness().enter(Side.SELL, order_type=OrderType.STOP, entry_price=1.09800, stop=1.10000)
    assert sell.approved_qty == BASE_QTY and sell.reference_price == Decimal("1.09800")

    # A buy stop at or below the ask (or a sell stop at or above the bid) would trigger at once.
    assert_rejected(
        build_harness().enter(Side.BUY, order_type=OrderType.STOP, entry_price=1.10010, stop=1.09810),
        "ENTRY_PRICE_INVALID",
    )
    assert_rejected(
        build_harness().enter(Side.SELL, order_type=OrderType.STOP, entry_price=1.10050, stop=1.10300),
        "ENTRY_PRICE_INVALID",
    )


def test_stop_side_is_judged_against_the_resting_price() -> None:
    h = build_harness()
    # Below the ask, but above the 1.09900 limit the order would actually fill at.
    decision = h.enter(Side.BUY, order_type=OrderType.LIMIT, entry_price=1.09900, stop=1.09950)
    assert_rejected(decision, "STOP_WRONG_SIDE")


# =========================================================================== 1. intent validity


def test_unknown_symbols_are_rejected() -> None:
    h = build_harness()
    assert_rejected(h.enter(symbol="AUD_USD"), "UNKNOWN_SYMBOL")  # not an instrument
    # A real instrument, but not one this strategy is configured to trade.
    decision = h.enter(strategy_id="meanrev", symbol="GBP_USD", stop=1.24810)
    assert_rejected(decision, "UNKNOWN_SYMBOL")


@pytest.mark.parametrize("stop", [None, 0.0, -1.0981, math.nan, math.inf])
def test_entry_without_a_usable_stop_is_rejected(stop: float | None) -> None:
    assert_rejected(build_harness().enter(stop=stop), "MISSING_STOP")


@pytest.mark.parametrize("order_type", [OrderType.LIMIT, OrderType.STOP])
@pytest.mark.parametrize("price", [None, 0.0, -1.0, math.nan])
def test_resting_entry_without_a_price_is_rejected(order_type: OrderType, price: float | None) -> None:
    decision = build_harness().enter(order_type=order_type, entry_price=price)
    assert_rejected(decision, "MISSING_ENTRY_PRICE")


@pytest.mark.parametrize("confidence", [0.0, -0.5, 1.0001, 2.0, math.nan])
def test_confidence_outside_zero_to_one_is_rejected(confidence: float) -> None:
    assert_rejected(build_harness().enter(confidence=confidence), "BAD_CONFIDENCE")


@pytest.mark.parametrize("take_profit", [0.0, -1.2, math.nan, math.inf])
def test_unusable_take_profit_is_rejected(take_profit: float) -> None:
    assert_rejected(build_harness().enter(take_profit=take_profit), "BAD_TAKE_PROFIT")


def test_evaluate_refuses_an_intent_routed_to_the_wrong_profile_or_book() -> None:
    h = build_harness()
    with pytest.raises(ValueError):
        h.evaluate(h.entry(), h.profiles["meanrev"])
    with pytest.raises(ValueError):
        h.evaluate(h.entry(), make_profile("trend", book="live"))


# =========================================================================== 2. halts


@pytest.mark.parametrize(
    ("scope", "target"),
    [
        (HaltScope.GLOBAL, ""),
        (HaltScope.BOOK, BOOK),
        (HaltScope.STRATEGY, "trend"),
        (HaltScope.SYMBOL, "EUR_USD"),
    ],
)
@pytest.mark.parametrize("level", [lvl for lvl in HaltLevel if lvl is not HaltLevel.NONE])
def test_any_applicable_halt_blocks_entries(scope: HaltScope, target: str, level: HaltLevel) -> None:
    h = build_harness()
    h.halts.set("test-halt", level, scope, target, "because")
    decision = h.enter()
    assert_rejected(decision, "HALTED")
    assert "test-halt" in decision.reason and level.name in decision.reason
    h.halts.clear("test-halt")
    assert h.enter().action is RiskAction.APPROVED


@pytest.mark.parametrize(
    ("scope", "target"),
    [(HaltScope.BOOK, "live"), (HaltScope.STRATEGY, "meanrev"), (HaltScope.SYMBOL, "GBP_USD")],
)
def test_halts_scoped_elsewhere_do_not_block(scope: HaltScope, target: str) -> None:
    h = build_harness()
    h.halts.set("elsewhere", HaltLevel.FLATTEN_AND_HALT, scope, target, "not ours")
    assert h.enter().action is RiskAction.APPROVED


def test_daily_loss_breaker_stops_entries_until_the_next_trading_day() -> None:
    h = build_harness()
    breakers = BreakerMonitor(BOOK, h.cfg.risk.breakers, h.cfg.rollout.guarded, h.halts, h.calendar)
    breakers.on_equity(100_000.0, h.clock.now())
    assert h.enter().action is RiskAction.APPROVED

    breakers.on_equity(98_000.0, h.clock.now())  # the 2% daily-loss limit
    decision = h.enter()
    assert_rejected(decision, "HALTED")
    assert daily_loss_key(BOOK) in decision.reason

    # 21:30 UTC is the next trading day (and past the rollover blackout).
    h.clock.set(datetime(2026, 3, 10, 21, 30, tzinfo=UTC))
    breakers.on_equity(98_000.0, h.clock.now())
    h.quote("EUR_USD", 1.10000, 1.10010)
    assert h.enter().action is RiskAction.APPROVED


# =========================================================================== 3. strategy state


def test_disabled_strategy_cannot_enter() -> None:
    h = build_harness(profiles=[make_profile("trend", enabled=False)])
    assert_rejected(h.enter(), "STRATEGY_DISABLED")


def test_quarantined_strategy_cannot_enter() -> None:
    h = build_harness()
    h.health.quarantine("trend", "expectancy collapsed")
    decision = h.enter()
    assert_rejected(decision, "STRATEGY_QUARANTINED")
    assert "expectancy collapsed" in decision.reason
    assert h.enter(strategy_id="meanrev").action is RiskAction.APPROVED  # others keep running


def test_cooldown_after_a_stop_out_blocks_reentry_in_that_symbol_only() -> None:
    profile = make_profile("trend", cooldown=CooldownConfig(bars_after_stop=2))  # two M15 bars = 30 minutes
    h = build_harness(profiles=[profile])
    h.engine.cooldowns.on_trade(closed_trade(-100, exit_reason="stop_loss", closed_ts=T0))

    h.clock.advance(30 * 60 - 1)
    for symbol, (bid, ask) in DEFAULT_QUOTES.items():
        h.quote(symbol, bid, ask)
    decision = h.enter()
    assert_rejected(decision, "COOLDOWN")
    assert "2026-03-10T09:30:00" in decision.reason
    assert h.enter(symbol="GBP_USD", stop=1.24810).action is RiskAction.APPROVED

    h.clock.advance(1)  # exactly 30 minutes after the stop-out
    h.quote("EUR_USD", 1.10000, 1.10010)
    assert h.enter().action is RiskAction.APPROVED


# =========================================================================== 4. positions and concurrency


def test_strategy_cannot_stack_a_second_position_in_the_same_symbol() -> None:
    h = build_harness()
    h.open_position("trend", "EUR_USD", Side.BUY, "10000", "1.10000", stop="1.09800")
    assert_rejected(h.enter(Side.BUY), "POSITION_EXISTS")
    assert_rejected(h.enter(Side.SELL, stop=1.10200), "POSITION_EXISTS")


def test_strategy_cannot_enter_while_its_entry_order_is_working() -> None:
    h = build_harness()
    h.add_pending("trend", "EUR_USD", Side.BUY, "10000", price="1.09900", stop="1.09700")
    assert_rejected(h.enter(), "ENTRY_ALREADY_WORKING")
    h.pending.clear()
    assert h.enter().action is RiskAction.APPROVED


def test_opposing_positions_across_strategies_are_refused_by_default() -> None:
    h = build_harness()
    h.open_position("meanrev", "EUR_USD", Side.BUY, "10000", "1.10000", stop="1.09800")
    assert_rejected(h.enter(Side.SELL, stop=1.10200), "OPPOSING_POSITION")
    assert h.enter(Side.BUY).approved  # the same side is fine

    # A working entry on the other side counts just like a position.
    pending = build_harness()
    pending.add_pending("meanrev", "EUR_USD", Side.SELL, "10000", price="1.10100", stop="1.10300")
    assert_rejected(pending.enter(Side.BUY), "OPPOSING_POSITION")


def test_opposing_positions_can_be_allowed_by_policy() -> None:
    h = build_harness(risk={"exposure": {"allow_opposing_positions": True}})
    h.open_position("meanrev", "EUR_USD", Side.BUY, "10000", "1.10000", stop="1.09800")
    assert h.enter(Side.SELL, stop=1.10200).approved


def test_max_open_positions_counts_positions_and_working_entries() -> None:
    h = build_harness(risk={"exposure": {"max_open_positions": 2}})
    h.open_position("trend", "GBP_USD", Side.BUY, "10000", "1.25000", stop="1.24800")
    assert h.enter().approved  # one open: room for a second
    h.add_pending("trend", "USD_JPY", Side.BUY, "10000", price="159.000", stop="158.700")
    decision = h.enter()
    assert_rejected(decision, "MAX_POSITIONS")
    failing = check(decision, "positions")
    assert (failing.value, failing.limit) == (2.0, 2.0)


def test_max_positions_per_strategy_uses_the_tighter_of_policy_and_strategy() -> None:
    def run(policy_limit: int, strategy_limit: int | None, held: int) -> RiskDecision:
        h = build_harness(
            risk={"exposure": {"max_positions_per_strategy": policy_limit}},
            profiles=[make_profile("trend", max_positions=strategy_limit)],
        )
        if held >= 1:
            h.open_position("trend", "GBP_USD", Side.BUY, "10000", "1.25000", stop="1.24800")
        if held >= 2:
            h.add_pending("trend", "USD_JPY", Side.BUY, "10000", price="159.000", stop="158.700")
        return h.enter()

    assert_rejected(run(1, None, held=1), "MAX_POSITIONS_STRATEGY")
    assert run(2, None, held=1).approved
    assert_rejected(run(2, None, held=2), "MAX_POSITIONS_STRATEGY")
    assert_rejected(run(3, 1, held=1), "MAX_POSITIONS_STRATEGY")  # the strategy's own limit is tighter
    assert_rejected(run(1, 5, held=1), "MAX_POSITIONS_STRATEGY")  # a strategy cannot loosen the policy


def test_max_positions_per_symbol() -> None:
    h = build_harness(risk={"exposure": {"max_positions_per_symbol": 1}})
    h.open_position("meanrev", "EUR_USD", Side.BUY, "10000", "1.10000", stop="1.09800")
    assert_rejected(h.enter(), "MAX_POSITIONS_SYMBOL")
    assert h.enter(symbol="GBP_USD", stop=1.24810).approved


def test_entries_fail_safe_while_any_leg_cannot_be_valued() -> None:
    h = build_harness(quotes={"EUR_USD": (1.10000, 1.10010)})  # USD_JPY has never ticked
    h.open_position("trend", "USD_JPY", Side.BUY, "10000", "160.000", stop="159.000")
    decision = h.enter()
    assert_rejected(decision, "EXPOSURE_UNPRICED")
    assert "USD_JPY" in decision.reason


# =========================================================================== 5. data freshness


def test_entry_needs_a_quote() -> None:
    h = build_harness(quotes={"GBP_USD": (1.25000, 1.25010)})
    assert_rejected(h.enter(), "NO_QUOTE")


def test_stale_quote_is_rejected_one_millisecond_past_the_limit() -> None:
    h = build_harness()  # max_quote_age_ms = 5,000
    h.clock.advance(5.0)
    assert h.enter().approved  # exactly at the limit is still fresh
    h.clock.advance(0.001)
    decision = h.enter()
    assert_rejected(decision, "STALE_QUOTE")
    stale = check(decision, "data")
    assert stale.value == pytest.approx(5_001.0) and stale.limit == 5_000.0


def test_stale_intent_is_rejected_one_millisecond_past_the_limit() -> None:
    h = build_harness()  # max_intent_age_ms = 20,000
    assert h.enter(bar_close_ts=T0 - timedelta(seconds=20)).approved
    assert_rejected(h.enter(bar_close_ts=T0 - timedelta(seconds=20, milliseconds=1)), "STALE_INTENT")


# =========================================================================== 6. trading window


@pytest.mark.parametrize(
    ("now", "code"),
    [
        (SATURDAY, "MARKET_CLOSED"),
        (datetime(2026, 3, 15, 21, 10, tzinfo=UTC), "WEEK_OPEN_BUFFER"),  # 10 min after the Sunday open
        (datetime(2026, 3, 13, 20, 30, tzinfo=UTC), "WEEK_CLOSE_BUFFER"),  # 30 min before the Friday close
        (datetime(2026, 3, 10, 20, 55, tzinfo=UTC), "ROLLOVER_BLACKOUT"),  # 5 min before 17:00 New York
        (datetime(2026, 3, 10, 21, 10, tzinfo=UTC), "ROLLOVER_BLACKOUT"),  # 10 min after it
    ],
)
def test_calendar_blocks_entries(now: datetime, code: str) -> None:
    assert_rejected(build_harness(now=now).enter(), code)


def test_holiday_closes_the_market() -> None:
    h = build_harness(sessions={"holidays": ["2026-03-10"]})
    assert_rejected(h.enter(), "MARKET_CLOSED")


def test_strategy_session_filter() -> None:
    # 09:00 UTC on a Tuesday in March: only London is open.
    def run(sessions: set[str] | None) -> RiskDecision:
        return build_harness(profiles=[make_profile("trend", allowed_sessions=sessions)]).enter()

    assert_rejected(run({"new_york"}), "SESSION_NOT_ALLOWED")
    assert_rejected(run({"tokyo", "sydney"}), "SESSION_NOT_ALLOWED")
    assert run({"london"}).approved
    assert run({"tokyo", "london"}).approved
    assert run(None).approved  # no filter: any session


def _news(*events: tuple[int, str]) -> NewsCalendar:
    """Events given as (minutes from T0, currency), blacked out 15 minutes either side."""
    return NewsCalendar(
        [
            NewsEvent(T0 + timedelta(minutes=m), frozenset({ccy}), "high", f"{ccy} release")
            for m, ccy in events
        ],
        before_min=15,
        after_min=15,
        impacts=["high"],
    )


def test_news_blackout_blocks_symbols_that_contain_the_currency() -> None:
    usd = build_harness(news=_news((10, "USD")))
    decision = usd.enter()
    assert_rejected(decision, "NEWS_BLACKOUT")
    assert "USD release" in decision.reason
    assert_rejected(usd.enter(symbol="USD_JPY", stop=159.705), "NEWS_BLACKOUT")

    jpy = build_harness(news=_news((-10, "JPY")))
    assert jpy.enter().approved  # EUR_USD has no JPY leg
    assert_rejected(jpy.enter(symbol="USD_JPY", stop=159.705), "NEWS_BLACKOUT")

    eur = build_harness(news=_news((0, "EUR")))
    assert_rejected(eur.enter(), "NEWS_BLACKOUT")  # base currency
    assert eur.enter(symbol="GBP_USD", stop=1.24810).approved


def test_news_blackout_window_edges() -> None:
    assert build_harness(news=_news((16, "USD"))).enter().approved  # 16 minutes ahead: outside
    assert_rejected(build_harness(news=_news((15, "USD"))).enter(), "NEWS_BLACKOUT")
    assert_rejected(build_harness(news=_news((-15, "USD"))).enter(), "NEWS_BLACKOUT")
    assert build_harness(news=_news((-16, "USD"))).enter().approved


# =========================================================================== 7. regime


def test_entry_needs_a_known_regime() -> None:
    assert_rejected(build_harness(regime=None).enter(), "REGIME_UNKNOWN")
    assert_rejected(build_harness(regime=Regime.UNKNOWN).enter(), "REGIME_UNKNOWN")


@pytest.mark.parametrize("regime", [Regime.RANGE_BOUND, Regime.CHOP_NO_TRADE, Regime.NEWS_BLACKOUT])
def test_regime_outside_the_strategys_list_is_rejected(regime: Regime) -> None:
    decision = build_harness(regime=regime).enter()
    assert_rejected(decision, "REGIME_NOT_ALLOWED")
    assert regime.value in decision.reason


def test_each_allowed_regime_passes() -> None:
    assert build_harness(regime=Regime.TREND_HIGH_VOL).enter().approved
    # meanrev also trades ranges in the test world; trend does not.
    assert build_harness(regime=Regime.RANGE_BOUND).enter(strategy_id="meanrev").approved


def test_regime_is_read_on_the_strategys_regime_timeframe() -> None:
    profile = make_profile("trend", regime_timeframe=Timeframe.H1)
    h = build_harness(profiles=[profile])
    h.regime("EUR_USD", Regime.RANGE_BOUND, Timeframe.H1)  # M15 still says TREND_LOW_VOL
    assert_rejected(h.enter(), "REGIME_NOT_ALLOWED")

    h = build_harness(profiles=[profile])
    h.regime("EUR_USD", Regime.RANGE_BOUND, Timeframe.M15)  # H1 still says TREND_LOW_VOL
    assert h.enter().approved


# =========================================================================== 8. execution quality


def test_spread_wider_than_the_limit_is_rejected() -> None:
    h = build_harness()  # max_spread_pips = 2.5
    h.quote("EUR_USD", 1.10000, 1.10030)
    decision = h.enter()
    assert_rejected(decision, "SPREAD_TOO_WIDE")
    wide = check(decision, "execution")
    assert wide.value == pytest.approx(3.0) and wide.limit == 2.5
    h.quote("EUR_USD", 1.10000, 1.10020)  # 2 pips: fine (stop is 20 pips away)
    assert h.enter().approved


def test_per_symbol_spread_limit_overrides_the_policy() -> None:
    def tight(raw: dict[str, Any]) -> None:
        raw["instruments"][0]["max_spread_pips"] = 1.5

    h = build_harness(mutate=tight)
    h.quote("EUR_USD", 1.10000, 1.10020)
    h.quote("GBP_USD", 1.25000, 1.25020)
    assert_rejected(h.enter(), "SPREAD_TOO_WIDE")
    assert h.enter(symbol="GBP_USD", stop=1.24810).approved  # GBP_USD keeps the 2.5 pip policy limit


@pytest.mark.parametrize(
    ("side", "stop"),
    [
        (Side.BUY, 1.10210),  # above the entry
        (Side.BUY, 1.10010),  # at the entry
        (Side.SELL, 1.09800),  # below the entry
        (Side.SELL, 1.10000),  # at the entry
    ],
)
def test_stop_on_the_wrong_side_is_rejected(side: Side, stop: float) -> None:
    assert_rejected(build_harness().enter(side, stop=stop), "STOP_WRONG_SIDE")


def test_stop_closer_than_the_minimum_pips_is_rejected() -> None:
    h = build_harness()  # min_stop_pips = 3
    h.quote("EUR_USD", 1.10000, 1.10005)  # half-pip spread, so 3 spreads (1.5 pips) is the smaller floor
    decision = h.enter(stop=1.09980)  # 2.5 pips under the 1.10005 ask
    assert_rejected(decision, "STOP_TOO_TIGHT")
    tight = check(decision, "execution")
    assert tight.value == pytest.approx(2.5) and tight.limit == pytest.approx(3.0)
    assert h.enter(stop=1.09970).approved  # 3.5 pips


def test_stop_closer_than_three_spreads_is_rejected() -> None:
    h = build_harness()  # min_stop_spread_mult = 3
    h.quote("EUR_USD", 1.10000, 1.10020)  # 2 pip spread -> the stop must be at least 6 pips away
    decision = h.enter(stop=1.09970)  # 5 pips under the 1.10020 ask
    assert_rejected(decision, "STOP_TOO_TIGHT")
    assert check(decision, "execution").limit == pytest.approx(6.0)


def test_stop_exactly_at_the_minimum_distance_is_accepted_despite_binary_rounding() -> None:
    h = build_harness(risk={"sizing": {"min_stop_pips": 5.0}})
    # 1.25010 - 1.24960 is 0.00049999999999994 in binary floating point: a hair under 5 pips.
    assert 1.25010 - 1.24960 < 5 * 0.0001
    assert h.enter(symbol="GBP_USD", stop=1.24960).approved
    assert_rejected(h.enter(symbol="GBP_USD", stop=1.24961), "STOP_TOO_TIGHT")


def test_stop_exactly_at_the_maximum_distance_is_accepted_despite_binary_rounding() -> None:
    h = build_harness(risk={"sizing": {"max_stop_pct": 1.0}})
    h.quote("EUR_USD", 1.09990, 1.10000)
    # 1% of 1.10000 is 0.011, and 1.10000 - 1.08900 comes out a hair above it.
    assert 1.10000 - 1.08900 > 1.10000 * 1.0 / 100.0
    assert h.enter(stop=1.08900).approved
    assert_rejected(h.enter(stop=1.08899), "STOP_TOO_WIDE")


def test_stop_further_than_the_maximum_percent_of_price_is_rejected() -> None:
    h = build_harness()  # max_stop_pct = 5 -> 0.055005 at the 1.10010 ask
    decision = h.enter(stop=1.04500)  # 0.05510 away
    assert_rejected(decision, "STOP_TOO_WIDE")
    wide = check(decision, "execution")
    # 0.05510 / 1.10010 = 5.0086% of the entry price
    assert wide.value == pytest.approx(5.0086, abs=1e-4) and wide.limit == 5.0
    assert h.enter(stop=1.04600).approved  # 0.05410 away


def test_spread_must_be_small_relative_to_the_stop() -> None:
    h = build_harness()  # max_spread_to_stop_ratio = 0.2, spread 1 pip
    decision = h.enter(stop=1.09970)  # 4 pips: ratio 0.25
    assert_rejected(decision, "SPREAD_VS_STOP")
    assert check(decision, "execution").value == pytest.approx(0.25)
    assert h.enter(stop=1.09950).approved  # 6 pips: ratio 0.167


@pytest.mark.parametrize(
    ("side", "stop", "take_profit"),
    [
        (Side.BUY, 1.09810, 1.10000),  # below the 1.10010 entry
        (Side.BUY, 1.09810, 1.10010),  # at the entry
        (Side.SELL, 1.10200, 1.10050),  # above the 1.10000 entry
    ],
)
def test_take_profit_on_the_wrong_side_is_rejected(side: Side, stop: float, take_profit: float) -> None:
    assert_rejected(build_harness().enter(side, stop=stop, take_profit=take_profit), "TAKE_PROFIT_WRONG_SIDE")


def test_valid_take_profit_is_passed_through_on_the_tick_grid() -> None:
    decision = build_harness().enter(take_profit=1.104996)
    assert decision.approved and decision.take_profit == Decimal("1.10500")
    short = build_harness().enter(Side.SELL, stop=1.10200, take_profit=1.09600)
    assert short.approved and short.take_profit == Decimal("1.09600")


def test_strategy_with_excessive_recent_slippage_is_rejected() -> None:
    h = build_harness()  # max_slippage_pips = 3, judged on at least 3 trades of the last 24 hours
    for slip in (3.0, 3.0, 3.0):
        h.health.on_trade(closed_trade(100, slippage_pips=slip, closed_ts=h.clock.now()))
    assert h.enter().approved  # at the limit
    h.health.on_trade(closed_trade(100, slippage_pips=3.4, closed_ts=h.clock.now()))  # mean 3.1 pips
    decision = h.enter()
    assert_rejected(decision, "SLIPPAGE_TOO_HIGH")
    assert check(decision, "execution").value == pytest.approx(3.1)
    assert h.enter(strategy_id="meanrev").approved


def test_one_bad_fill_does_not_shut_a_strategy_out() -> None:
    h = build_harness()
    h.health.on_trade(closed_trade(100, slippage_pips=25.0, closed_ts=h.clock.now()))
    h.health.on_trade(closed_trade(100, slippage_pips=25.0, closed_ts=h.clock.now()))
    assert h.enter().approved  # two trades are not yet a pattern (slippage_min_trades = 3)
    h.health.on_trade(closed_trade(100, slippage_pips=25.0, closed_ts=h.clock.now()))
    assert_rejected(h.enter(), "SLIPPAGE_TOO_HIGH")


def test_slippage_block_lifts_by_itself_once_the_bad_fills_are_old() -> None:
    h = build_harness(risk={"filters": {"slippage_lookback_hours": 6.0}})
    for _ in range(3):
        h.health.on_trade(closed_trade(100, slippage_pips=5.0, closed_ts=h.clock.now()))
    assert_rejected(h.enter(), "SLIPPAGE_TOO_HIGH")

    # Nothing can dilute the record while entries are refused, so the record has to expire instead.
    h.clock.advance(5 * 3600)
    h.quote("EUR_USD", 1.10000, 1.10010)
    assert_rejected(h.enter(bar_close_ts=h.clock.now()), "SLIPPAGE_TOO_HIGH")
    h.clock.advance(1 * 3600 + 1)
    h.quote("EUR_USD", 1.10000, 1.10010)
    assert h.enter(bar_close_ts=h.clock.now()).approved


def test_slippage_filter_works_with_health_scoring_switched_off() -> None:
    h = build_harness(risk={"health": {"enabled": False}})
    for _ in range(3):
        h.health.on_trade(closed_trade(100, slippage_pips=5.0, closed_ts=h.clock.now()))
    assert h.health.state("trend") is HealthState.HEALTHY
    assert_rejected(h.enter(), "SLIPPAGE_TOO_HIGH")


# =========================================================================== 10. caps


def _hold(strategy_id: str, symbol: str, side: Side, qty: str) -> Callable[[RiskHarness], None]:
    """An existing position, opened at its own liquidation price so equity stays 100,000.

    Stops are 20 pips from the bid / ask.  Exposure is valued at the mid:
    EUR_USD 1.10005, GBP_USD 1.25005.
    """
    bid, ask = DEFAULT_QUOTES[symbol]
    price = bid if side is Side.BUY else ask
    stop = price - side.sign * 0.0020

    def setup(h: RiskHarness) -> None:
        h.open_position(strategy_id, symbol, side, qty, f"{price:.5f}", stop=f"{stop:.5f}")

    return setup


@dataclass(frozen=True)
class CapCase:
    check: str
    code: str
    risk: dict[str, Any]
    #: Quantity the cap leaves room for; ``None`` when that is under 25% of the request.
    fitted: int | None
    #: What the cap leaves: USD notional for exposure caps, USD risk for risk caps.
    room: float
    #: USD of that measure consumed by one unit of the new trade.
    per_unit: float
    setup: Callable[[RiskHarness], None] | None = None


CAP_CASES = [
    # 1.0 x equity of notional for one trade: 100,000 / 1.10010 = 90,900.8
    CapCase(
        "trade_leverage",
        "MAX_TRADE_LEVERAGE",
        {"sizing": {"max_trade_leverage": 1.0}},
        90_900,
        100_000.0,
        UNIT,
    ),
    # 0.3 x equity: 30,000 / 1.10010 = 27,270.2 -> 22% of the request
    CapCase(
        "trade_leverage", "MAX_TRADE_LEVERAGE", {"sizing": {"max_trade_leverage": 0.3}}, None, 30_000.0, UNIT
    ),
    # bucket 50,000 x weight 1.0 x leverage 1.0 = 50,000 -> 45,450.4
    CapCase(
        "capital_bucket", "CAPITAL_BUCKET", {"exposure": {"bucket_leverage": 1.0}}, 45_450, 50_000.0, UNIT
    ),
    # leverage 0.5 -> 25,000 -> 22,725.2 -> 19%
    CapCase("capital_bucket", "CAPITAL_BUCKET", {"exposure": {"bucket_leverage": 0.5}}, None, 25_000.0, UNIT),
    # nothing is held in the symbol yet: the whole 1.0 x equity is free -> 90,900.8
    CapCase(
        "symbol_exposure",
        "MAX_SYMBOL_EXPOSURE",
        {"exposure": {"max_symbol_leverage": 1.0}},
        90_900,
        100_000.0,
        UNIT,
    ),
    # meanrev already holds 50,000 EUR_USD = 55,002.50; 100,000 - 55,002.50 = 44,997.50 -> 40,903.1
    CapCase(
        "symbol_exposure",
        "MAX_SYMBOL_EXPOSURE",
        {"exposure": {"max_symbol_leverage": 1.0}},
        40_903,
        44_997.5,
        UNIT,
        _hold("meanrev", "EUR_USD", Side.BUY, "50000"),
    ),
    # meanrev holds 80,000 = 88,004 -> room 11,996 -> 10,904.5 -> 9%
    CapCase(
        "symbol_exposure",
        "MAX_SYMBOL_EXPOSURE",
        {"exposure": {"max_symbol_leverage": 1.0}},
        None,
        11_996.0,
        UNIT,
        _hold("meanrev", "EUR_USD", Side.BUY, "80000"),
    ),
    # usd_majors capped at 1.0 x equity with nothing held in the group -> 90,900.8
    CapCase(
        "group_exposure",
        "MAX_GROUP_EXPOSURE",
        {"exposure": {"max_group_leverage": {"usd_majors": 1.0}}},
        90_900,
        100_000.0,
        UNIT,
    ),
    # usd_majors capped at 1.0 x equity; 40,000 GBP_USD = 50,002 held -> room 49,998 -> 45,448.6
    CapCase(
        "group_exposure",
        "MAX_GROUP_EXPOSURE",
        {"exposure": {"max_group_leverage": {"usd_majors": 1.0}}},
        45_448,
        49_998.0,
        UNIT,
        _hold("trend", "GBP_USD", Side.BUY, "40000"),
    ),
    # 70,000 GBP_USD = 87,503.50 held -> room 12,496.50 -> 11,359.4 -> 9%
    CapCase(
        "group_exposure",
        "MAX_GROUP_EXPOSURE",
        {"exposure": {"max_group_leverage": {"usd_majors": 1.0}}},
        None,
        12_496.5,
        UNIT,
        _hold("trend", "GBP_USD", Side.BUY, "70000"),
    ),
    # net EUR exposure capped at 1.0 x equity -> 90,900.8
    CapCase(
        "currency_exposure",
        "MAX_CURRENCY_EXPOSURE",
        {"exposure": {"max_currency_leverage": 1.0}},
        90_900,
        100_000.0,
        UNIT,
    ),
    CapCase(
        "currency_exposure",
        "MAX_CURRENCY_EXPOSURE",
        {"exposure": {"max_currency_leverage": 0.3}},
        None,
        30_000.0,
        UNIT,
    ),
    # gross 1.0 x equity with a 50,002 GBP_USD short on the books -> room 49,998 -> 45,448.6
    # (net room for a buy is 100,000 + 50,002: the short offsets it, so only gross binds)
    CapCase(
        "gross_exposure",
        "MAX_GROSS_EXPOSURE",
        {"exposure": {"max_gross_leverage": 1.0, "max_net_leverage": 1.0}},
        45_448,
        49_998.0,
        UNIT,
        _hold("trend", "GBP_USD", Side.SELL, "40000"),
    ),
    CapCase(
        "gross_exposure",
        "MAX_GROSS_EXPOSURE",
        {"exposure": {"max_gross_leverage": 1.0, "max_net_leverage": 1.0}},
        None,
        12_496.5,
        UNIT,
        _hold("trend", "GBP_USD", Side.SELL, "70000"),
    ),
    # net 1.0 x equity with a 50,002 GBP_USD long -> room 49,998 -> 45,448.6
    CapCase(
        "net_exposure",
        "MAX_NET_EXPOSURE",
        {"exposure": {"max_net_leverage": 1.0}},
        45_448,
        49_998.0,
        UNIT,
        _hold("trend", "GBP_USD", Side.BUY, "40000"),
    ),
    CapCase(
        "net_exposure",
        "MAX_NET_EXPOSURE",
        {"exposure": {"max_net_leverage": 1.0}},
        None,
        12_496.5,
        UNIT,
        _hold("trend", "GBP_USD", Side.BUY, "70000"),
    ),
    # margin may use 2% of equity = 2,000 USD; at a 2% margin rate that funds 100,000 of notional
    CapCase(
        "margin",
        "MAX_MARGIN_UTILIZATION",
        {"exposure": {"max_margin_utilization": 0.02}},
        90_900,
        100_000.0,
        UNIT,
    ),
    # 0.5% of equity = 500 USD of margin -> 25,000 notional -> 22,725.2 -> 19%
    CapCase(
        "margin",
        "MAX_MARGIN_UTILIZATION",
        {"exposure": {"max_margin_utilization": 0.005}},
        None,
        25_000.0,
        UNIT,
    ),
    # portfolio heat 0.2% of equity = 200 USD at risk -> 200 / 0.00205 = 97,560.98
    CapCase(
        "portfolio_heat",
        "MAX_OPEN_RISK",
        {"exposure": {"max_open_risk_pct": 0.2}, "correlation": {"enabled": False}},
        97_560,
        200.0,
        RISK_UNIT,
    ),
    # 0.05% = 50 USD -> 24,390.2 -> 20%
    CapCase(
        "portfolio_heat",
        "MAX_OPEN_RISK",
        {"exposure": {"max_open_risk_pct": 0.05}, "correlation": {"enabled": False}},
        None,
        50.0,
        RISK_UNIT,
    ),
    # with nothing else open, the cluster and the portfolio hold only the new trade
    CapCase(
        "correlated_cluster",
        "MAX_CLUSTER_RISK",
        {"correlation": {"max_cluster_risk_pct": 0.2}},
        97_560,
        200.0,
        RISK_UNIT,
    ),
    CapCase(
        "correlated_cluster",
        "MAX_CLUSTER_RISK",
        {"correlation": {"max_cluster_risk_pct": 0.05}},
        None,
        50.0,
        RISK_UNIT,
    ),
    CapCase(
        "portfolio_risk",
        "MAX_PORTFOLIO_RISK",
        {"correlation": {"max_portfolio_risk_pct": 0.2}},
        97_560,
        200.0,
        RISK_UNIT,
    ),
    CapCase(
        "portfolio_risk",
        "MAX_PORTFOLIO_RISK",
        {"correlation": {"max_portfolio_risk_pct": 0.05}},
        None,
        50.0,
        RISK_UNIT,
    ),
]


@pytest.mark.parametrize("case", CAP_CASES, ids=lambda c: f"{c.code}-{'shrink' if c.fitted else 'reject'}")
def test_each_cap_shrinks_to_fit_or_rejects_below_the_minimum_fit(case: CapCase) -> None:
    h = build_harness(risk=case.risk)
    if case.setup is not None:
        case.setup(h)
    assert h.engine.exposure().equity == pytest.approx(100_000.0)
    decision = h.enter()

    assert decision.requested_qty == BASE_QTY  # the sizing model's answer is kept for the audit trail
    assert failed(decision) == [(case.check, case.code)]  # this cap, and only this cap, was binding
    if case.fitted is None:
        # Less than min_fit_ratio (25%) of the request would fit: not worth trading.
        assert case.room / case.per_unit < 0.25 * float(BASE_QTY)
        assert_rejected(decision, case.code)
        return

    assert decision.action is RiskAction.RESIZED and decision.approved
    assert decision.approved_qty == case.fitted
    assert decision.reason == "resized to fit caps" and decision.reject_code is None
    # The approved quantity stays inside the cap, and one more unit would not.
    assert case.fitted * case.per_unit <= case.room < (case.fitted + 1) * case.per_unit
    assert decision.risk_amount == pytest.approx(case.fitted * RISK_UNIT)
    binding = check(decision, case.check)
    assert binding.value == float(BASE_QTY) and binding.limit == pytest.approx(case.room / case.per_unit)


@pytest.mark.parametrize("case", [c for c in CAP_CASES if c.fitted], ids=lambda c: c.code)
def test_resized_entry_respects_its_cap_once_booked(case: CapCase) -> None:
    """Re-measure the book with the approved order in it, through the exposure builder."""
    h = build_harness(risk=case.risk)
    if case.setup is not None:
        case.setup(h)
    decision = h.enter()
    h.book_decision(decision)
    exp = h.engine.exposure()
    limits = h.cfg.risk.exposure
    eq = 100_000.0
    measured = {
        "trade_leverage": (float(decision.approved_qty) * UNIT, h.cfg.risk.sizing.max_trade_leverage * eq),
        "capital_bucket": (exp.bucket[("trend", "EUR_USD")], 50_000.0 * limits.bucket_leverage),
        "symbol_exposure": (exp.symbol_gross["EUR_USD"], limits.max_symbol_leverage * eq),
        "group_exposure": (exp.group["usd_majors"], limits.max_group_leverage.get("usd_majors", 4.0) * eq),
        "currency_exposure": (abs(exp.currency["EUR"]), limits.max_currency_leverage * eq),
        "gross_exposure": (exp.gross, limits.max_gross_leverage * eq),
        "net_exposure": (abs(exp.net), limits.max_net_leverage * eq),
        "margin": (exp.margin_used, limits.max_margin_utilization * eq),
        "portfolio_heat": (exp.open_risk, limits.max_open_risk_pct / 100.0 * eq),
        # alone in the book, cluster risk and portfolio risk are the trade's own risk to stop
        "correlated_cluster": (exp.open_risk, h.cfg.risk.correlation.max_cluster_risk_pct / 100.0 * eq),
        "portfolio_risk": (exp.open_risk, h.cfg.risk.correlation.max_portfolio_risk_pct / 100.0 * eq),
    }
    value, limit = measured[case.check]
    assert value <= limit


def test_instrument_maximum_quantity_caps_the_order() -> None:
    def cap(max_qty: str) -> Callable[[dict[str, Any]], None]:
        return lambda raw: raw["instruments"][0].update({"max_qty": max_qty})

    decision = build_harness(mutate=cap("100000")).enter()
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 100_000
    assert failed(decision) == [("instrument_max", "INSTRUMENT_MAX_QTY")]
    # 30,000 is 24.6% of the 121,951 request.
    assert_rejected(build_harness(mutate=cap("30000")).enter(), "INSTRUMENT_MAX_QTY")


def test_guarded_stage_quantity_cap() -> None:
    # Guarded sizing asks for 12,195 units (a tenth of the usual risk).
    decision = live_guarded(max_qty="5000").enter()
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 5_000
    assert failed(decision) == [("guarded_max_qty", "GUARDED_MAX_QTY")]
    assert live_guarded(max_qty="12195").enter().action is RiskAction.APPROVED
    # 3,000 is 24.6% of 12,195.
    assert_rejected(live_guarded(max_qty="3000").enter(), "GUARDED_MAX_QTY")


def test_shrink_to_fit_can_be_switched_off() -> None:
    risk = {"sizing": {"max_trade_leverage": 1.0}, "exposure": {"shrink_to_fit": False}}
    decision = build_harness(risk=risk).enter()  # 90,900 of 121,951 would fit
    assert_rejected(decision, "MAX_TRADE_LEVERAGE")
    assert decision.requested_qty == BASE_QTY


def test_min_fit_ratio_is_the_boundary_between_shrinking_and_rejecting() -> None:
    # Trade leverage 1.0 leaves room for 90,900 of 121,951 units: 74.5%.
    def run(min_fit_ratio: float) -> RiskDecision:
        return build_harness(
            risk={"sizing": {"max_trade_leverage": 1.0}, "exposure": {"min_fit_ratio": min_fit_ratio}}
        ).enter()

    assert run(0.74).action is RiskAction.RESIZED
    assert_rejected(run(0.75), "MAX_TRADE_LEVERAGE")


def test_fit_of_exactly_the_minimum_ratio_is_accepted() -> None:
    def lots(raw: dict[str, Any]) -> None:
        raw["instruments"][0].update({"qty_step": "1000", "min_qty": "1000"})

    # 250 x 0.99 = 247.50 USD -> 120,731.7 units -> 120 lots requested.
    # Trade leverage 0.335: 33,500 / 1.10010 = 30,451.8 -> 30 lots, exactly 25% of the request.
    decision = build_harness(mutate=lots, risk={"sizing": {"max_trade_leverage": 0.335}}).enter(
        confidence=0.99
    )
    assert decision.requested_qty == 120_000
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 30_000

    # One lot less (leverage 0.325: 32,500 / 1.10010 = 29,542.8 -> 29 lots = 24.2%) is refused.
    below = build_harness(mutate=lots, risk={"sizing": {"max_trade_leverage": 0.325}}).enter(confidence=0.99)
    assert_rejected(below, "MAX_TRADE_LEVERAGE")


def test_fit_of_exactly_one_minimum_lot_is_accepted() -> None:
    def lots(raw: dict[str, Any]) -> None:
        raw["instruments"][0].update({"qty_step": "1000", "min_qty": "1000"})

    # Trade leverage 0.0165: 1,650 / 1.10010 = 1,499.9 units -> one 1,000 lot (0.8% of the 121 requested,
    # which the 0.1% minimum fit allows).
    risk = {"sizing": {"max_trade_leverage": 0.0165}, "exposure": {"min_fit_ratio": 0.001}}
    decision = build_harness(mutate=lots, risk=risk).enter()
    assert decision.requested_qty == 121_000
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 1_000

    # Leverage 0.0105: 1,050 / 1.10010 = 954.5 units, less than one lot: nothing tradeable fits.
    risk = {"sizing": {"max_trade_leverage": 0.0105}, "exposure": {"min_fit_ratio": 0.001}}
    assert_rejected(build_harness(mutate=lots, risk=risk).enter(), "MAX_TRADE_LEVERAGE")


def _uncorrelated(h: RiskHarness) -> None:
    h.feed_returns({"EUR_USD": alternating(40), "GBP_USD": paired(40)})  # measured rho = 0


#: (id, policy, book set-up, binding control, code): every cap below has no room left at all.
_NO_ROOM_CASES: list[tuple[str, dict[str, Any], list[Callable[[RiskHarness], None]], str, str]] = [
    (
        # symbol cap 0.5 x equity = 50,000 USD, but meanrev already holds 55,002.50 of EUR_USD
        "symbol-exceeded",
        {"exposure": {"max_symbol_leverage": 0.5}},
        [_hold("meanrev", "EUR_USD", Side.BUY, "50000")],
        "symbol_exposure",
        "MAX_SYMBOL_EXPOSURE",
    ),
    (
        # heat 0.1% of equity = 100 USD, with a 150 USD GBP_USD leg already open
        "heat-exceeded",
        {"exposure": {"max_open_risk_pct": 0.1}},
        [lambda h: h.open_position(*_GBP_150, stop="1.24505")],
        "portfolio_heat",
        "MAX_OPEN_RISK",
    ),
    (
        # cluster 0.1% = 100 USD; the unmeasured 150 USD leg is assumed to be in the same cluster
        "cluster-exceeded",
        {"correlation": {"max_cluster_risk_pct": 0.1}},
        [lambda h: h.open_position(*_GBP_150, stop="1.24505")],
        "correlated_cluster",
        "MAX_CLUSTER_RISK",
    ),
    (
        # portfolio 0.1% = 100 USD; the unmeasured 150 USD leg stacks fully: 150 + x <= 100 has no x >= 0
        "portfolio-exceeded-stacking",
        {"correlation": {"max_portfolio_risk_pct": 0.1}},
        [lambda h: h.open_position(*_GBP_150, stop="1.24505")],
        "portfolio_risk",
        "MAX_PORTFOLIO_RISK",
    ),
    (
        # the same with a measured rho of 0: sqrt(150^2 + x^2) <= 100 has no solution either
        "portfolio-exceeded-uncorrelated",
        {"correlation": {"max_portfolio_risk_pct": 0.1}},
        [lambda h: h.open_position(*_GBP_150, stop="1.24505"), _uncorrelated],
        "portfolio_risk",
        "MAX_PORTFOLIO_RISK",
    ),
]


@pytest.mark.parametrize(
    ("policy", "setups", "control", "code"),
    [case[1:] for case in _NO_ROOM_CASES],
    ids=[case[0] for case in _NO_ROOM_CASES],
)
def test_cap_with_no_room_left_admits_nothing_however_small_the_minimum_fit(
    policy: dict[str, Any], setups: list[Callable[[RiskHarness], None]], control: str, code: str
) -> None:
    # With the minimum fit practically switched off, a single unit would be "enough" -- but a cap that
    # is already used up (or exceeded) must not let even that through.
    risk = {section: dict(values) for section, values in policy.items()}
    risk.setdefault("exposure", {})["min_fit_ratio"] = 1e-9
    h = build_harness(risk=risk)
    for setup in setups:
        setup(h)
    decision = h.enter()
    assert failed(decision) == [(control, code)]
    assert_rejected(decision, code)
    assert decision.requested_qty > 0


def test_the_tightest_of_several_binding_caps_decides() -> None:
    risk = {"sizing": {"max_trade_leverage": 1.0}, "exposure": {"bucket_leverage": 1.0}}
    decision = build_harness(risk=risk).enter()
    # leverage leaves 90,900, the capital bucket 45,450
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 45_450
    assert failed(decision) == [
        ("trade_leverage", "MAX_TRADE_LEVERAGE"),
        ("capital_bucket", "CAPITAL_BUCKET"),
    ]

    tighter = {"sizing": {"max_trade_leverage": 1.0}, "exposure": {"bucket_leverage": 0.5}}
    assert_rejected(build_harness(risk=tighter).enter(), "CAPITAL_BUCKET")


def test_capital_bucket_scales_with_the_symbol_weight() -> None:
    profile = make_profile("trend", symbol_weights={"EUR_USD": 0.5}, risk_per_trade_pct=2.0)
    decision = build_harness(profiles=[profile]).enter()
    # risk 50,000 x 0.5 x 2% = 500 USD -> 243,902 units requested (268,316 USD)
    # bucket 50,000 x 0.5 x 5 = 125,000 USD -> 125,000 / 1.10010 = 113,626.03
    # (113,626 x 1.10010 = 124,999.96; one more unit would be 125,001.06)
    assert decision.requested_qty == 243_902
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 113_626
    assert failed(decision)[0] == ("capital_bucket", "CAPITAL_BUCKET")


def test_trade_that_offsets_existing_net_exposure_gets_more_room() -> None:
    h = build_harness(risk={"exposure": {"max_net_leverage": 1.0}})
    _hold("trend", "GBP_USD", Side.BUY, "40000")(h)  # net +50,002
    # A sale moves net exposure towards zero first: room 100,000 + 50,002 -> 136,365 units at the bid.
    decision = h.enter(Side.SELL, stop=1.10200)
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == BASE_QTY


def test_currency_cap_on_the_sell_side_and_on_the_quote_currency() -> None:
    risk = {"exposure": {"max_currency_leverage": 1.0}}
    sell = build_harness(risk=risk).enter(Side.SELL, stop=1.10200)
    # Short EUR: 100,000 / 1.10000 (the bid) = 90,909.1
    assert sell.action is RiskAction.RESIZED and sell.approved_qty == 90_909
    assert failed(sell) == [("currency_exposure", "MAX_CURRENCY_EXPOSURE")]

    jpy = build_harness(risk=risk).enter(Side.BUY, symbol="USD_JPY", stop=159.705)
    # Buying USD_JPY is short JPY; USD is the account currency and is not capped.
    # One unit is 160.005 JPY = 1.00003125 USD -> 100,000 / 1.00003125 = 99,996.9
    assert jpy.requested_qty == 131_147
    assert jpy.action is RiskAction.RESIZED and jpy.approved_qty == 99_996
    assert failed(jpy) == [("currency_exposure", "MAX_CURRENCY_EXPOSURE")]
    assert [c.name for c in jpy.checks].count("currency_exposure") == 1
    assert 99_996 * 1.00003125 <= 100_000.0 < 99_997 * 1.00003125


def test_existing_margin_use_reduces_the_room() -> None:
    h = build_harness(risk={"exposure": {"max_margin_utilization": 0.02}})
    _hold("trend", "GBP_USD", Side.BUY, "40000")(h)  # uses 2% x 50,002 = 1,000.04 USD of margin
    decision = h.enter()
    # 2,000 - 1,000.04 = 999.96 USD of margin -> 49,998 notional -> 45,448.6
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 45_448
    assert failed(decision) == [("margin", "MAX_MARGIN_UTILIZATION")]


def test_open_risk_of_existing_positions_reduces_the_heat_budget() -> None:
    h = build_harness(risk={"exposure": {"max_open_risk_pct": 0.3}, "correlation": {"enabled": False}})
    # 30,000 GBP_USD, stop 50 pips under the 1.25005 mid: 150 USD at risk.
    h.open_position("trend", "GBP_USD", Side.BUY, "30000", "1.25000", stop="1.24505")
    decision = h.enter()
    # 300 - 150 = 150 USD left -> 150 / 0.00205 = 73,170.7
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 73_170
    assert failed(decision) == [("portfolio_heat", "MAX_OPEN_RISK")]
    assert 73_170 * RISK_UNIT <= 150.0 < 73_171 * RISK_UNIT


# =========================================================================== correlation-aware caps

#: 30,000 GBP_USD long with its stop 50 pips under the mid: 150 USD at risk.
_GBP_150 = ("trend", "GBP_USD", Side.BUY, "30000", "1.25000")


def _portfolio_harness(**correlation: Any) -> RiskHarness:
    """Portfolio risk capped at 0.25% of equity (250 USD) with a 150 USD GBP_USD leg open."""
    settings = {"max_portfolio_risk_pct": 0.25, "stress_multiplier": 1.0, **correlation}
    h = build_harness(risk={"correlation": settings})
    h.open_position(*_GBP_150, stop="1.24505")
    return h


def test_unmeasured_correlation_is_assumed_to_stack_fully() -> None:
    h = _portfolio_harness()
    decision = h.enter(Side.BUY)
    # Worst case rho = 1: 150 + x <= 250 -> x = 100 USD -> 100 / 0.00205 = 48,780.5
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 48_780
    assert failed(decision) == [("portfolio_risk", "MAX_PORTFOLIO_RISK")]

    # No hedge credit either while the relationship is unknown: a short gets the same room.
    opposite = _portfolio_harness().enter(Side.SELL, stop=1.10200)
    assert opposite.action is RiskAction.RESIZED and opposite.approved_qty == 48_780


def test_uncorrelated_risk_adds_in_quadrature() -> None:
    h = _portfolio_harness()
    h.feed_returns({"EUR_USD": alternating(40), "GBP_USD": paired(40)})  # rho = 0
    decision = h.enter()
    # sqrt(150^2 + x^2) <= 250 -> x = 200 USD -> 200 / 0.00205 = 97,560.98
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 97_560
    assert failed(decision) == [("portfolio_risk", "MAX_PORTFOLIO_RISK")]


def test_measured_hedge_frees_portfolio_risk_and_measured_stacking_consumes_it() -> None:
    a = alternating(40)
    returns = {"EUR_USD": a, "GBP_USD": [-x for x in a]}  # rho = -1

    hedged = _portfolio_harness()
    hedged.feed_returns(returns)
    # Long EUR_USD against long GBP_USD at rho = -1: |x - 150| <= 250 -> x up to 400 USD.
    decision = hedged.enter(Side.BUY)
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == BASE_QTY

    stacked = _portfolio_harness()
    stacked.feed_returns(returns)
    # Short EUR_USD moves with long GBP_USD: 150 + x <= 250 -> 100 USD.
    decision = stacked.enter(Side.SELL, stop=1.10200)
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 48_780


def test_partially_correlated_portfolio_risk() -> None:
    a, o = alternating(40), paired(40)
    h = _portfolio_harness(cluster_threshold=0.9)
    h.feed_returns({"EUR_USD": a, "GBP_USD": [x + 0.75 * y for x, y in zip(a, o, strict=True)]})  # rho = 0.8
    decision = h.enter()
    # x^2 + 2(0.8)(150)x + 150^2 <= 250^2  ->  x = -120 + sqrt(120^2 + 40,000) = 113.238 USD
    # 113.238 / 0.00205 = 55,238.0
    assert decision.action is RiskAction.RESIZED
    assert decision.approved_qty == pytest.approx(55_238, abs=1)
    x = float(decision.approved_qty) * RISK_UNIT
    assert math.sqrt(x * x + 2 * 0.8 * 150.0 * x + 150.0**2) <= 250.0 + 1e-6


def _cluster_harness(rho_mix: float | None) -> RiskHarness:
    """Cluster risk capped at 0.2% of equity (200 USD) with a 100 USD GBP_USD leg open."""
    h = build_harness(risk={"correlation": {"max_cluster_risk_pct": 0.2, "stress_multiplier": 1.0}})
    # 20,000 GBP_USD, stop 50 pips under the mid: 100 USD at risk.
    h.open_position("trend", "GBP_USD", Side.BUY, "20000", "1.25000", stop="1.24505")
    if rho_mix is not None:
        a, o = alternating(40), paired(40)
        h.feed_returns({"EUR_USD": a, "GBP_USD": [x + rho_mix * y for x, y in zip(a, o, strict=True)]})
    return h


def test_cluster_cap_counts_same_direction_risk_of_highly_correlated_symbols() -> None:
    # rho = 0.8 >= the 0.7 cluster threshold: 200 - 100 = 100 USD left -> 48,780
    decision = _cluster_harness(0.75).enter(Side.BUY)
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 48_780
    assert failed(decision) == [("correlated_cluster", "MAX_CLUSTER_RISK")]

    # rho = 0.5 is below the threshold: the GBP_USD leg is outside the cluster -> the full 200 USD.
    decision = _cluster_harness(math.sqrt(3)).enter(Side.BUY)
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 97_560

    # rho = 0.8 but opposite direction: a hedge, not a stack -> the full 200 USD.
    decision = _cluster_harness(0.75).enter(Side.SELL, stop=1.10200)
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 97_560


def test_cluster_cap_treats_unmeasured_pairs_as_one_cluster() -> None:
    decision = _cluster_harness(None).enter(Side.BUY)
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 48_780
    decision = _cluster_harness(None).enter(Side.SELL, stop=1.10200)
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 48_780


def test_another_strategys_position_in_the_same_symbol_is_fully_correlated() -> None:
    h = build_harness(risk={"correlation": {"max_cluster_risk_pct": 0.2}})
    # meanrev: 50,000 EUR_USD with the stop 20.5 pips under the mid = 102.50 USD at risk.
    _hold("meanrev", "EUR_USD", Side.BUY, "50000")(h)
    decision = h.enter()
    # 200 - 102.50 = 97.50 USD -> 97.5 / 0.00205 = 47,560.98
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 47_560
    assert failed(decision) == [("correlated_cluster", "MAX_CLUSTER_RISK")]

    # "At or above" the threshold: with the threshold at its maximum of 1.0 the same symbol still clusters.
    strict = build_harness(risk={"correlation": {"max_cluster_risk_pct": 0.2, "cluster_threshold": 1.0}})
    _hold("meanrev", "EUR_USD", Side.BUY, "50000")(strict)
    assert strict.enter().approved_qty == 47_560


def test_same_symbol_risk_of_another_strategy_stacks_fully_in_the_portfolio_cap() -> None:
    h = build_harness(risk={"correlation": {"max_portfolio_risk_pct": 0.25}})
    _hold("meanrev", "EUR_USD", Side.BUY, "50000")(h)  # 102.50 USD at risk
    decision = h.enter()
    # Same instrument, same direction: 102.50 + x <= 250 -> 147.50 USD -> 147.5 / 0.00205 = 71,951.2
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 71_951
    assert failed(decision) == [("portfolio_risk", "MAX_PORTFOLIO_RISK")]


def test_existing_legs_in_one_symbol_stack_fully_with_each_other() -> None:
    h = build_harness(risk={"correlation": {"max_portfolio_risk_pct": 0.25}})
    # Two strategies are long GBP_USD with stops 50 pips under the mid: 100 USD and 50 USD at risk.
    h.open_position("trend", "GBP_USD", Side.BUY, "20000", "1.25000", stop="1.24505")
    h.open_position("meanrev", "GBP_USD", Side.BUY, "10000", "1.25000", stop="1.24505")
    decision = h.enter()
    # The two legs are one instrument (150 USD together) and EUR_USD is unmeasured against it, so all
    # three stack: 150 + x <= 250 -> 100 USD -> 48,780.5
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 48_780
    assert failed(decision) == [("portfolio_risk", "MAX_PORTFOLIO_RISK")]


# =========================================================================== pending entries


def test_working_entry_counts_toward_caps_like_an_open_position() -> None:
    h = build_harness(risk={"exposure": {"max_net_leverage": 1.0}})
    # A GBP_USD buy in flight: 40,000 x 1.25005 = 50,002 USD, the same as the open-position case above.
    h.add_pending("trend", "GBP_USD", Side.BUY, "40000", price="1.25005", stop="1.24805")
    decision = h.enter()
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 45_448
    assert failed(decision) == [("net_exposure", "MAX_NET_EXPOSURE")]


def test_working_entry_reserves_its_risk() -> None:
    h = build_harness(risk={"exposure": {"max_open_risk_pct": 0.3}, "correlation": {"enabled": False}})
    # (1.25005 - 1.24505) x 30,000 = 150 USD of risk reserved by an order that has not filled yet.
    h.add_pending("trend", "GBP_USD", Side.BUY, "30000", price="1.25005", stop="1.24505")
    decision = h.enter()
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 73_170


def test_two_back_to_back_signals_cannot_both_squeeze_under_the_same_cap() -> None:
    h = build_harness(risk={"exposure": {"max_symbol_leverage": 2.0}})
    first = h.enter(strategy_id="trend")
    assert first.action is RiskAction.APPROVED and first.approved_qty == BASE_QTY

    # meanrev alone would get its full size: bucket 30,000 x 0.5% = 150 USD -> 73,170 units.
    alone = h.enter(strategy_id="meanrev")
    assert alone.action is RiskAction.APPROVED and alone.approved_qty == 73_170

    # Once the first order is working it holds 121,951 x 1.10010 = 134,158.30 of the 200,000 symbol cap:
    # 65,841.70 / 1.10010 = 59,850.7
    h.book_decision(first)
    second = h.enter(strategy_id="meanrev")
    assert second.action is RiskAction.RESIZED and second.approved_qty == 59_850
    assert failed(second) == [("symbol_exposure", "MAX_SYMBOL_EXPOSURE")]
    h.book_decision(second)
    assert h.engine.exposure().symbol_gross["EUR_USD"] <= 200_000.0


def test_unfilled_opposite_entry_gives_no_net_exposure_credit() -> None:
    h = build_harness(risk={"exposure": {"max_net_leverage": 1.0}})
    # A sell limit resting 50 pips above the GBP_USD market: 40,000 x 1.25500 = 50,200 USD short,
    # but only if it ever fills.
    resting = h.add_pending("trend", "GBP_USD", Side.SELL, "40000", price="1.25500", stop="1.25700")
    decision = h.enter(Side.BUY)
    assert decision.approved
    h.book_decision(decision)

    # The limit expires unfilled.  The book was flat, so no more than 1.0 x equity may have been bought
    # (100,000 / 1.10010 = 90,900 units); the full 121,951 units would be 134,158 USD of net exposure.
    h.pending.remove(resting)
    assert h.engine.exposure().net <= 100_000.0
    assert decision.approved_qty <= 90_900


def test_unfilled_opposite_entry_gives_no_currency_credit() -> None:
    h = build_harness(
        mutate=add_eur_gbp,
        quotes={**DEFAULT_QUOTES, "EUR_GBP": (0.88000, 0.88010)},
        risk={"exposure": {"max_currency_leverage": 1.0}},
    )
    # A sell limit in EUR_GBP would make the book short about 44,000 USD worth of euros -- if it fills.
    resting = h.add_pending("meanrev", "EUR_GBP", Side.SELL, "40000", price="0.88500", stop="0.88700")
    assert h.engine.exposure().currency["EUR"] < -44_000.0
    decision = h.enter(Side.BUY)
    # Sized as if that order did not exist: 100,000 / 1.10010 = 90,900.8
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 90_900
    assert failed(decision) == [("currency_exposure", "MAX_CURRENCY_EXPOSURE")]
    h.book_decision(decision)
    h.pending.remove(resting)
    assert h.engine.exposure().currency["EUR"] <= 100_000.0


def test_working_entry_on_the_same_side_still_uses_up_the_currency_room() -> None:
    h = build_harness(
        mutate=add_eur_gbp,
        quotes={**DEFAULT_QUOTES, "EUR_GBP": (0.88000, 0.88010)},
        risk={"exposure": {"max_currency_leverage": 1.0}},
    )
    # 40,000 EUR_GBP bought at 0.87500 is 40,000 x 0.87500 x 1.25005 = 43,751.75 USD of euros.
    h.add_pending("meanrev", "EUR_GBP", Side.BUY, "40000", price="0.87500", stop="0.87300")
    decision = h.enter(Side.BUY)
    # (100,000 - 43,751.75) / 1.10010 = 51,130.1
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 51_130
    assert failed(decision) == [("currency_exposure", "MAX_CURRENCY_EXPOSURE")]


def test_unfilled_opposite_entry_does_not_release_margin() -> None:
    risk = {"exposure": {"max_margin_utilization": 0.02, "allow_opposing_positions": True}}
    h = build_harness(risk=risk)
    _hold("trend", "GBP_USD", Side.BUY, "40000")(h)  # uses 2% x 50,002 = 1,000.04 USD of margin
    # On a netting account a filled sale would release margin; an order to sell releases none.
    h.add_pending("meanrev", "GBP_USD", Side.SELL, "30000", price="1.25500", stop="1.25700")
    assert h.engine.exposure().margin_used == pytest.approx(1_000.04)
    decision = h.enter()
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 45_448  # as without the order
    assert failed(decision) == [("margin", "MAX_MARGIN_UTILIZATION")]


def test_margin_reserves_the_larger_side_when_working_entries_could_flip_a_symbol() -> None:
    h = build_harness(risk={"exposure": {"allow_opposing_positions": True}})
    _hold("trend", "GBP_USD", Side.BUY, "10000")(h)  # +12,500.50
    h.add_pending("meanrev", "GBP_USD", Side.SELL, "40000", price="1.25500", stop="1.25700")  # -50,200
    # Held alone: 12,500.50.  If the sale fills: 37,699.50 short.  Margin is reserved for the larger.
    assert h.engine.exposure().margin_used == pytest.approx(0.02 * 37_699.50)


def test_unfilled_hedge_gives_no_portfolio_risk_credit() -> None:
    a = alternating(40)
    returns = {"EUR_USD": a, "GBP_USD": a, "USD_JPY": [-x for x in a]}  # USD_JPY mirrors the other two

    hedged = _portfolio_harness()  # 150 USD at risk in a GBP_USD long, portfolio limit 250 USD
    hedged.feed_returns(returns)
    # A USD_JPY long with 150 USD at risk would cancel the GBP_USD leg exactly -- once it is filled.
    hedged.add_pending("meanrev", "USD_JPY", Side.BUY, "50000", price="160.000", stop="159.520")
    legs = {(leg.symbol, leg.pending): leg.risk for leg in hedged.engine.exposure().legs}
    assert legs[("USD_JPY", True)] == pytest.approx(150.0)
    decision = hedged.enter(Side.BUY)
    # Should the order never fill, the book is the GBP_USD leg alone: 150 + x <= 250 -> 48,780 units.
    assert decision.action is RiskAction.RESIZED and decision.approved_qty == 48_780
    assert failed(decision) == [("portfolio_risk", "MAX_PORTFOLIO_RISK")]

    # The same hedge as a held position does free the room: |150 - 150 + x| <= 250.
    filled = _portfolio_harness()
    filled.feed_returns(returns)
    filled.open_position("meanrev", "USD_JPY", Side.BUY, "50000", "160.000", stop="159.520")
    assert filled.enter(Side.BUY).action is RiskAction.APPROVED


def test_many_working_entries_fall_back_to_a_bound_that_is_never_looser() -> None:
    a = alternating(40)
    exact = _portfolio_harness(max_portfolio_risk_pct=2.0)
    crude = _portfolio_harness(max_portfolio_risk_pct=2.0)
    for h in (exact, crude):
        h.feed_returns({"EUR_USD": a, "GBP_USD": a, "USD_JPY": [-x for x in a]})
    # Six working entries are still enumerated exactly; the seventh switches to the cruder bound.
    names = [f"s{i}" for i in range(7)]
    for h, count in ((exact, 6), (crude, 7)):
        for name in names[:count]:
            h.add_pending(name, "USD_JPY", Side.BUY, "10000", price="160.000", stop="159.520")
    rooms = []
    for h in (exact, crude):
        exposure = h.engine.exposure()
        rooms.append(h.engine._correlation_rooms("EUR_USD", 1, exposure, exposure.equity)[1])
    # Exact: the worst case is that none of the hedges fill -> 2,000 - 150 = 1,850.
    assert rooms[0] == pytest.approx(1_850.0)
    # Crude: every working entry (30 USD each) is charged as if it stacked -> 2,000 - 7 x 30 - 150.
    assert rooms[1] == pytest.approx(1_640.0)


# =========================================================================== fail closed


def test_a_check_that_blows_up_rejects_the_intent_instead_of_raising(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    h = build_harness()
    intent = h.entry()

    def broken(symbol: str) -> None:
        raise RuntimeError("quote store corrupted")

    monkeypatch.setattr(h.market, "quote", broken)
    decision = h.evaluate(intent)
    assert_rejected(decision, "RISK_ENGINE_ERROR")
    assert "RuntimeError: quote store corrupted" in decision.reason
    assert failed(decision) == [("gatekeeper", "RISK_ENGINE_ERROR")]
    assert decision.intent_id == intent.intent_id and decision.policy_version
    assert any("risk evaluation failed" in record.message for record in caplog.records)

    monkeypatch.undo()
    assert h.enter().approved  # nothing was left behind


def test_a_broken_check_fails_closed_for_protection_changes_too(monkeypatch: pytest.MonkeyPatch) -> None:
    h = build_harness()
    h.open_position("trend", "EUR_USD", Side.BUY, "1000", "1.10000", stop="1.09800")

    def broken(symbol: str) -> None:
        raise ZeroDivisionError("boom")

    monkeypatch.setattr(h.market, "quote", broken)
    decision = h.evaluate(h.intent(IntentType.MODIFY_PROTECTION, Side.SELL, stop=1.09900))
    assert_rejected(decision, "RISK_ENGINE_ERROR")


def test_misrouted_intent_is_still_a_programming_error() -> None:
    h = build_harness()
    with pytest.raises(ValueError, match="wrong book or profile"):
        h.engine.evaluate(h.entry(strategy_id="trend"), h.profiles["meanrev"])


# =========================================================================== 11. throttle


def test_engine_throttles_entries_per_minute() -> None:
    h = build_harness(risk={"throttle": {"max_entries_per_minute": 2}})
    for symbol, stop in (("EUR_USD", 1.09810), ("GBP_USD", 1.24810)):
        intent = h.entry(symbol=symbol, stop=stop)
        assert h.evaluate(intent).approved
        h.engine.record_entry(intent)  # the order manager created the order

    decision = h.enter(symbol="USD_JPY", stop=159.705)
    assert_rejected(decision, "THROTTLE_PER_MINUTE")
    assert decision.requested_qty == 131_147  # sizing had already been done
    limit = check(decision, "throttle")
    assert (limit.value, limit.limit) == (2.0, 2.0)

    h.clock.advance(60)
    h.quote("USD_JPY", 159.995, 160.005)
    assert h.enter(symbol="USD_JPY", stop=159.705).approved


def test_engine_throttles_entries_per_symbol_per_day() -> None:
    h = build_harness(risk={"throttle": {"max_entries_per_symbol_per_day": 2}})
    for _ in range(2):
        h.engine.record_entry(h.entry())  # two EUR_USD entry orders were created today
    h.clock.advance(120)  # well clear of the per-minute window
    h.quote("EUR_USD", 1.10000, 1.10010)
    h.quote("GBP_USD", 1.25000, 1.25010)

    decision = h.enter()
    assert_rejected(decision, "THROTTLE_PER_SYMBOL_DAY")
    limit = check(decision, "throttle")
    assert (limit.value, limit.limit) == (2.0, 2.0)
    assert h.enter(symbol="GBP_USD", stop=1.24810).approved  # the other symbols are unaffected


def test_approval_alone_does_not_consume_the_throttle() -> None:
    h = build_harness(risk={"throttle": {"max_entries_per_minute": 1}})
    assert h.enter().approved
    assert h.enter().approved  # nothing was recorded: no order was created


def _throttle(**cfg: int) -> EntryThrottle:
    app = config_with()
    return EntryThrottle(ThrottleConfig(**cfg), TradingCalendar(app.sessions, app.system.rollover))


def test_throttle_per_minute_is_a_sliding_window() -> None:
    throttle = _throttle(max_entries_per_minute=2)
    throttle.record("EUR_USD", T0)
    throttle.record("GBP_USD", T0 + timedelta(seconds=20))
    assert throttle.check("USD_JPY", T0 + timedelta(seconds=30)) == ("THROTTLE_PER_MINUTE", 2.0, 2.0)
    assert throttle.check("USD_JPY", T0 + timedelta(seconds=59.999)) is not None
    # The first entry is a minute old: one slot is free again, the second is still counted.
    assert throttle.check("USD_JPY", T0 + timedelta(seconds=60)) is None
    throttle.record("USD_JPY", T0 + timedelta(seconds=60))
    assert throttle.check("EUR_USD", T0 + timedelta(seconds=79)) is not None
    assert throttle.check("EUR_USD", T0 + timedelta(seconds=80)) is None


def test_throttle_per_day_resets_at_the_trading_day_rollover() -> None:
    throttle = _throttle(max_entries_per_day=3, max_entries_per_minute=6)
    for minutes in (0, 10, 20):
        assert throttle.check("EUR_USD", T0 + timedelta(minutes=minutes)) is None
        throttle.record("EUR_USD", T0 + timedelta(minutes=minutes))
    assert throttle.check("GBP_USD", T0 + timedelta(hours=1)) == ("THROTTLE_PER_DAY", 3.0, 3.0)
    last_minute = datetime(2026, 3, 10, 20, 59, tzinfo=UTC)
    assert throttle.check("GBP_USD", last_minute) is not None
    assert throttle.check("GBP_USD", last_minute + timedelta(minutes=1)) is None  # 17:00 New York: a new day


def test_throttle_per_symbol_per_day() -> None:
    throttle = _throttle(max_entries_per_symbol_per_day=2)
    throttle.record("EUR_USD", T0)
    throttle.record("EUR_USD", T0 + timedelta(minutes=5))
    later = T0 + timedelta(minutes=10)
    assert throttle.check("EUR_USD", later) == ("THROTTLE_PER_SYMBOL_DAY", 2.0, 2.0)
    assert throttle.check("GBP_USD", later) is None
    assert throttle.check("EUR_USD", datetime(2026, 3, 10, 21, 0, tzinfo=UTC)) is None


def test_per_symbol_limit_of_one_still_allows_the_first_entry() -> None:
    throttle = _throttle(max_entries_per_symbol_per_day=1)
    assert throttle.check("EUR_USD", T0) is None
    throttle.record("EUR_USD", T0)
    later = T0 + timedelta(minutes=5)
    assert throttle.check("EUR_USD", later) == ("THROTTLE_PER_SYMBOL_DAY", 1.0, 1.0)
    assert throttle.check("GBP_USD", later) is None


def test_throttle_update_config() -> None:
    throttle = _throttle(max_entries_per_minute=1)
    throttle.record("EUR_USD", T0)
    assert throttle.check("EUR_USD", T0) is not None
    throttle.update_config(ThrottleConfig(max_entries_per_minute=2))
    assert throttle.check("EUR_USD", T0) is None


# =========================================================================== cooldown tracker


def _cooldown_profile(**cooldown: int) -> StrategyProfile:
    return make_profile("trend", cooldown=CooldownConfig(**cooldown))  # M15 bars: 900 s each


def test_no_cooldown_is_configured_by_default() -> None:
    tracker = CooldownTracker()
    tracker.on_trade(closed_trade(-100, exit_reason="stop_loss", closed_ts=T0))
    assert tracker.blocked_until(make_profile("trend"), "EUR_USD") is None


def test_cooldown_after_stop_is_the_longer_of_bars_and_seconds() -> None:
    tracker = CooldownTracker()
    tracker.on_trade(closed_trade(-100, exit_reason="stop_loss", closed_ts=T0))
    # 2 bars x 900 s = 1,800 s
    assert tracker.blocked_until(_cooldown_profile(bars_after_stop=2), "EUR_USD") == T0 + timedelta(
        seconds=1_800
    )
    assert tracker.blocked_until(_cooldown_profile(seconds_after_stop=600), "EUR_USD") == T0 + timedelta(
        seconds=600
    )
    both = _cooldown_profile(bars_after_stop=2, seconds_after_stop=3_600)
    assert tracker.blocked_until(both, "EUR_USD") == T0 + timedelta(seconds=3_600)
    both = _cooldown_profile(bars_after_stop=2, seconds_after_stop=600)
    assert tracker.blocked_until(both, "EUR_USD") == T0 + timedelta(seconds=1_800)
    # Even the shortest wait is honoured.
    assert tracker.blocked_until(_cooldown_profile(seconds_after_stop=1), "EUR_USD") == T0 + timedelta(
        seconds=1
    )


def test_stop_cooldown_applies_only_to_stop_outs_and_exit_cooldown_to_every_exit() -> None:
    tracker = CooldownTracker()
    tracker.on_trade(closed_trade(150, exit_reason="take_profit", closed_ts=T0))
    assert tracker.blocked_until(_cooldown_profile(bars_after_stop=4), "EUR_USD") is None
    # 1 bar after any exit
    assert tracker.blocked_until(_cooldown_profile(bars_after_exit=1), "EUR_USD") == T0 + timedelta(
        seconds=900
    )


def test_cooldown_is_the_later_of_the_stop_and_exit_waits() -> None:
    tracker = CooldownTracker()
    tracker.on_trade(closed_trade(-100, exit_reason="stop_loss", closed_ts=T0))
    later = T0 + timedelta(minutes=50)
    tracker.on_trade(closed_trade(40, exit_reason="exit", closed_ts=later))
    profile = _cooldown_profile(bars_after_stop=4, bars_after_exit=1)
    # stop: T0 + 60 min; last exit: T0 + 50 min + 15 min = T0 + 65 min
    assert tracker.blocked_until(profile, "EUR_USD") == T0 + timedelta(minutes=65)
    profile = _cooldown_profile(bars_after_stop=8, bars_after_exit=1)
    assert tracker.blocked_until(profile, "EUR_USD") == T0 + timedelta(minutes=120)


def test_cooldown_is_kept_per_strategy_and_symbol() -> None:
    tracker = CooldownTracker()
    tracker.on_trade(
        closed_trade(-100, exit_reason="stop_loss", closed_ts=T0, strategy_id="trend", symbol="EUR_USD")
    )
    profile = _cooldown_profile(bars_after_stop=2)
    assert tracker.blocked_until(profile, "GBP_USD") is None
    other = make_profile("meanrev", cooldown=CooldownConfig(bars_after_stop=2))
    assert tracker.blocked_until(other, "EUR_USD") is None


def test_cooldown_state_round_trip() -> None:
    tracker = CooldownTracker()
    tracker.on_trade(closed_trade(-100, exit_reason="stop_loss", closed_ts=T0))
    tracker.on_trade(
        closed_trade(50, exit_reason="exit", closed_ts=T0 + timedelta(minutes=3), symbol="GBP_USD")
    )
    restored = CooldownTracker()
    restored.load_state(tracker.to_state())
    assert restored.to_state() == tracker.to_state()
    profile = _cooldown_profile(bars_after_stop=2, bars_after_exit=1)
    for symbol in ("EUR_USD", "GBP_USD", "USD_JPY"):
        assert restored.blocked_until(profile, symbol) == tracker.blocked_until(profile, symbol)
    assert restored.blocked_until(profile, "GBP_USD") == T0 + timedelta(minutes=18)


# =========================================================================== order of evaluation

CHECK_ORDER = [
    "intent",
    "system_state",
    "strategy_state",
    "positions",
    "data",
    "session",
    "regime",
    "execution",
    "sizing_base",
    "sizing",
    "trade_leverage",
    "capital_bucket",
    "symbol_exposure",
    "group_exposure",
    "currency_exposure",
    "gross_exposure",
    "net_exposure",
    "margin",
    "instrument_max",
    "portfolio_heat",
    "correlated_cluster",
    "portfolio_risk",
    "throttle",
]


def test_approved_decision_lists_every_control_in_the_documented_order() -> None:
    decision = build_harness().enter()
    assert [c.name for c in decision.checks] == CHECK_ORDER
    assert all(c.passed and c.code == "OK" for c in decision.checks)


def test_first_failing_control_wins_in_the_documented_order() -> None:
    """Stack one violation per stage, then remove them one at a time, earliest first."""
    tight = {"sizing": {"max_trade_leverage": 0.1}, "throttle": {"max_entries_per_day": 1}}
    news = NewsCalendar(
        [NewsEvent(T0 + timedelta(minutes=5), frozenset({"USD"}), "high", "CPI")],
        before_min=15,
        after_min=0,
        impacts=["high"],
    )
    profile = make_profile("trend", cooldown=CooldownConfig(seconds_after_stop=30))
    h = build_harness(risk=tight, news=news, profiles=[profile])

    h.halts.set("kill", HaltLevel.EMERGENCY_HALT, HaltScope.GLOBAL, "", "operator", clear=HaltClear.MANUAL)
    h.health.quarantine("trend", "operator")
    h.engine.cooldowns.on_trade(closed_trade(-100, exit_reason="stop_loss", closed_ts=T0))
    h.add_pending("trend", "EUR_USD", Side.BUY, "1000", price="1.09900", stop="1.09700")
    h.regime("EUR_USD", Regime.RANGE_BOUND)
    h.engine.record_entry(h.entry())  # uses up the single entry allowed today
    h.clock.advance(10)  # the T0 quote is now 10 s old

    assert_rejected(h.enter(stop=None), "MISSING_STOP")  # 1. intent
    assert_rejected(h.enter(confidence=1e-6), "HALTED")  # 2. safe mode
    h.halts.clear("kill")
    assert_rejected(h.enter(confidence=1e-6), "STRATEGY_QUARANTINED")  # 3. strategy state
    h.health.reinstate("trend", probation=False)
    assert_rejected(h.enter(confidence=1e-6), "COOLDOWN")
    h.clock.advance(21)  # 31 s after the stop-out
    assert_rejected(h.enter(confidence=1e-6), "ENTRY_ALREADY_WORKING")  # 4. positions
    h.pending.clear()
    assert_rejected(h.enter(confidence=1e-6), "STALE_QUOTE")  # 5. data
    h.quote("EUR_USD", 1.10000, 1.10030)
    assert_rejected(h.enter(confidence=1e-6), "NEWS_BLACKOUT")  # 6. trading window
    h.clock.advance(6 * 60)  # past the release
    h.quote("EUR_USD", 1.10000, 1.10030)
    assert_rejected(h.enter(confidence=1e-6), "REGIME_NOT_ALLOWED")  # 7. regime
    h.regime("EUR_USD", Regime.TREND_LOW_VOL)
    assert_rejected(h.enter(confidence=1e-6), "SPREAD_TOO_WIDE")  # 8. execution quality
    h.quote("EUR_USD", 1.10000, 1.10010)
    assert_rejected(h.enter(confidence=1e-6), "SIZE_BELOW_MINIMUM")  # 9. sizing
    assert_rejected(h.enter(), "MAX_TRADE_LEVERAGE")  # 10. caps
    h.engine.update_policy(
        config_with(risk={"throttle": {"max_entries_per_day": 1}}).risk, h.cfg.rollout, "v2"
    )
    assert_rejected(h.enter(), "THROTTLE_PER_DAY")  # 11. throttle
    h.engine.update_policy(config_with().risk, h.cfg.rollout, "v3")

    decision = h.enter()
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == BASE_QTY
    assert decision.policy_version == "v3" and h.engine.policy_version == "v3"
    assert [c.name for c in decision.checks] == CHECK_ORDER


def test_rejection_keeps_the_trail_up_to_the_failing_control() -> None:
    decision = build_harness(regime=Regime.RANGE_BOUND).enter()
    assert [c.name for c in decision.checks] == CHECK_ORDER[: CHECK_ORDER.index("regime") + 1]
    assert [c.passed for c in decision.checks] == [True] * 6 + [False]
    assert decision.checks[-1].code == decision.reject_code == "REGIME_NOT_ALLOWED"


def test_decision_id_is_deterministic_per_intent_and_book() -> None:
    h = build_harness()
    intent = h.entry()
    first, second = h.evaluate(intent), h.evaluate(intent)
    assert first.decision_id == second.decision_id == ids.decision_id(intent.intent_id, BOOK)
    assert first.intent_id == intent.intent_id
    assert h.enter().decision_id != first.decision_id  # a different intent


# =========================================================================== exits


def _with_long(qty: str = "100000") -> RiskHarness:
    h = build_harness()
    h.open_position("trend", "EUR_USD", Side.BUY, qty, "1.10000", stop="1.09800", take_profit="1.10600")
    return h


def test_exit_closes_the_whole_position() -> None:
    h = _with_long()
    decision = h.evaluate(h.intent(IntentType.EXIT, Side.SELL))
    assert decision.action is RiskAction.APPROVED and decision.approved
    assert decision.approved_qty == 100_000 and decision.requested_qty == 100_000
    assert decision.side is Side.SELL and decision.risk_amount == 0.0
    assert decision.reference_price == Decimal("1.10000")  # the position's mark: the bid
    assert decision.stop_loss == Decimal("1.09800") and decision.take_profit == Decimal("1.10600")
    assert decision.reason == "exit approved"
    assert [c.name for c in decision.checks] == ["position"]


def test_exit_of_a_short_is_a_buy() -> None:
    h = build_harness()
    h.open_position("trend", "EUR_USD", Side.SELL, "40000", "1.10010", stop="1.10210")
    assert h.evaluate(h.intent(IntentType.EXIT, Side.BUY)).approved_qty == 40_000
    assert_rejected(h.evaluate(h.intent(IntentType.EXIT, Side.SELL)), "EXIT_WRONG_SIDE")


def test_exit_on_the_wrong_side_would_add_to_the_position_and_is_rejected() -> None:
    h = _with_long()
    assert_rejected(h.evaluate(h.intent(IntentType.EXIT, Side.BUY)), "EXIT_WRONG_SIDE")
    assert_rejected(h.evaluate(h.intent(IntentType.REDUCE, Side.BUY, reduce_fraction=0.5)), "EXIT_WRONG_SIDE")


def test_exit_without_a_position_is_rejected() -> None:
    h = build_harness()
    assert_rejected(h.evaluate(h.intent(IntentType.EXIT, Side.SELL)), "NO_POSITION")
    # Another strategy's position in the symbol is not ours to close.
    h.open_position("meanrev", "EUR_USD", Side.BUY, "10000", "1.10000", stop="1.09800")
    assert_rejected(h.evaluate(h.intent(IntentType.EXIT, Side.SELL)), "NO_POSITION")


def test_duplicate_exit_is_rejected_while_one_is_in_flight() -> None:
    h = _with_long()
    h.exits_working.add(("trend", "EUR_USD"))
    assert_rejected(h.evaluate(h.intent(IntentType.EXIT, Side.SELL)), "EXIT_ALREADY_WORKING")
    h.exits_working.clear()
    assert h.evaluate(h.intent(IntentType.EXIT, Side.SELL)).approved


def test_nothing_that_blocks_entries_blocks_an_exit() -> None:
    profile = make_profile("trend", enabled=False, cooldown=CooldownConfig(bars_after_stop=1_000))
    h = build_harness(profiles=[profile], risk={"throttle": {"max_entries_per_minute": 1}})
    h.open_position("trend", "EUR_USD", Side.BUY, "100000", "1.10000", stop="1.09800")

    h.halts.set("global", HaltLevel.FLATTEN_AND_HALT, HaltScope.GLOBAL, "", "kill switch")
    h.halts.set("book", HaltLevel.EMERGENCY_HALT, HaltScope.BOOK, BOOK, "drawdown")
    h.halts.set("strategy", HaltLevel.HALT_NEW_ENTRIES, HaltScope.STRATEGY, "trend", "loss streak")
    h.halts.set("symbol", HaltLevel.HALT_ENTRIES_TODAY, HaltScope.SYMBOL, "EUR_USD", "feed gap")
    h.health.quarantine("trend", "edge decay")
    h.engine.cooldowns.on_trade(closed_trade(-100, exit_reason="stop_loss", closed_ts=T0))
    h.regime("EUR_USD", Regime.UNKNOWN)
    h.quote("EUR_USD", 1.09000, 1.09500)  # a 50 pip spread
    h.engine.record_entry(h.entry())  # throttle exhausted
    h.clock.set(SATURDAY)  # market closed, the quote is days old, and so is the intent's bar

    assert_rejected(h.evaluate(h.entry(bar_close_ts=T0)), "HALTED")  # entries are well and truly blocked
    decision = h.evaluate(h.intent(IntentType.EXIT, Side.SELL, bar_close_ts=T0))
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 100_000
    reduce = h.evaluate(h.intent(IntentType.REDUCE, Side.SELL, reduce_fraction=0.5, bar_close_ts=T0))
    assert reduce.action is RiskAction.APPROVED and reduce.approved_qty == 50_000


@pytest.mark.parametrize(
    ("position", "fraction", "expected"),
    [
        ("100000", 0.5, 50_000),
        ("100000", 0.25, 25_000),
        ("12345", 0.5, 6_172),  # 6,172.5 rounds down
        ("3", 0.5, 1),  # 1.5 rounds down
        ("100000", 0.999, 99_900),
    ],
)
def test_reduce_closes_a_fraction_rounded_down_to_the_lot_step(
    position: str, fraction: float, expected: int
) -> None:
    h = _with_long(position)
    decision = h.evaluate(h.intent(IntentType.REDUCE, Side.SELL, reduce_fraction=fraction))
    assert decision.action is RiskAction.APPROVED
    assert decision.approved_qty == expected and decision.requested_qty == expected
    assert decision.approved_qty < Decimal(position)


def test_reduce_respects_a_coarse_lot_step() -> None:
    def lots(raw: dict[str, Any]) -> None:
        raw["instruments"][0].update({"qty_step": "1000", "min_qty": "1000"})

    h = build_harness(mutate=lots)
    h.open_position("trend", "EUR_USD", Side.BUY, "5000", "1.10000", stop="1.09800")
    # Half of 5,000 is 2,500: two whole lots.
    assert h.evaluate(h.intent(IntentType.REDUCE, Side.SELL, reduce_fraction=0.5)).approved_qty == 2_000
    # A tenth is 500: less than one lot.
    assert_rejected(
        h.evaluate(h.intent(IntentType.REDUCE, Side.SELL, reduce_fraction=0.1)), "REDUCE_BELOW_MINIMUM"
    )


def test_reduce_smaller_than_the_minimum_lot_is_rejected_even_on_a_fine_step() -> None:
    def lots(raw: dict[str, Any]) -> None:
        raw["instruments"][0].update({"qty_step": "1", "min_qty": "1000"})

    h = build_harness(mutate=lots)
    h.open_position("trend", "EUR_USD", Side.BUY, "5000", "1.10000", stop="1.09800")
    # 750 units is a valid step but an order the venue would refuse.
    decision = h.evaluate(h.intent(IntentType.REDUCE, Side.SELL, reduce_fraction=0.15))
    assert_rejected(decision, "REDUCE_BELOW_MINIMUM")
    assert (check(decision, "position").value, check(decision, "position").limit) == (750.0, 1000.0)
    assert h.evaluate(h.intent(IntentType.REDUCE, Side.SELL, reduce_fraction=0.2)).approved_qty == 1_000


def test_reduce_never_strands_a_remainder_below_the_minimum_lot() -> None:
    def lots(raw: dict[str, Any]) -> None:
        raw["instruments"][0].update({"qty_step": "1", "min_qty": "1000"})

    h = build_harness(mutate=lots)
    h.open_position("trend", "EUR_USD", Side.BUY, "1500", "1.10000", stop="1.09800")
    # 70% is 1,050 and would leave 450, which no order could close: the whole position goes instead.
    decision = h.evaluate(h.intent(IntentType.REDUCE, Side.SELL, reduce_fraction=0.7))
    assert decision.action is RiskAction.APPROVED and decision.approved_qty == 1_500
    note = check(decision, "reduce_remainder")
    assert (note.value, note.limit) == (450.0, 1000.0)


@pytest.mark.parametrize("fraction", [None, 0.0, 1.0, 1.5, -0.5, math.nan])
def test_reduce_fraction_must_lie_strictly_between_zero_and_one(fraction: float | None) -> None:
    h = _with_long()
    decision = h.evaluate(h.intent(IntentType.REDUCE, Side.SELL, reduce_fraction=fraction))
    assert_rejected(decision, "BAD_REDUCE_FRACTION")


def test_reduce_that_rounds_to_nothing_is_rejected() -> None:
    h = _with_long("1")
    assert_rejected(
        h.evaluate(h.intent(IntentType.REDUCE, Side.SELL, reduce_fraction=0.5)), "REDUCE_BELOW_MINIMUM"
    )


def test_reduce_of_a_short_buys_back_the_fraction() -> None:
    h = build_harness()
    h.open_position("trend", "USD_JPY", Side.SELL, "80000", "160.005", stop="160.305")
    decision = h.evaluate(h.intent(IntentType.REDUCE, Side.BUY, symbol="USD_JPY", reduce_fraction=0.25))
    assert (
        decision.action is RiskAction.APPROVED
        and decision.approved_qty == 20_000
        and decision.side is Side.BUY
    )


# =========================================================================== protection changes


def _modify(h: RiskHarness, side: Side = Side.SELL, **kwargs: Any) -> RiskDecision:
    return h.evaluate(h.intent(IntentType.MODIFY_PROTECTION, side, **kwargs))


def _long_in_profit() -> RiskHarness:
    """Long from 1.10000 with stop 1.09800 / target 1.10600; the market is now 1.10300 / 1.10310."""
    h = _with_long()
    h.quote("EUR_USD", 1.10300, 1.10310)
    return h


def test_long_stop_may_be_tightened() -> None:
    h = _long_in_profit()
    decision = _modify(h, stop=1.10100)
    assert decision.action is RiskAction.APPROVED
    assert decision.stop_loss == Decimal("1.10100")
    assert decision.take_profit == Decimal("1.10600")  # untouched
    assert decision.approved_qty == 100_000 and decision.requested_qty == 100_000
    assert decision.reference_price == Decimal("1.10300")  # a long exits at the bid
    assert decision.reason == "protection update approved"


def test_long_stop_may_never_be_widened() -> None:
    h = _long_in_profit()
    decision = _modify(h, stop=1.09700)
    assert_rejected(decision, "STOP_WIDENING_REFUSED")
    assert "1.09800" in decision.reason and "1.09700" in decision.reason
    assert_rejected(_modify(h, stop=1.09799), "STOP_WIDENING_REFUSED")  # not even by a tenth of a pip


def test_short_stop_tightens_downwards_only() -> None:
    h = build_harness()
    h.open_position("trend", "EUR_USD", Side.SELL, "100000", "1.10010", stop="1.10210", take_profit="1.09400")
    h.quote("EUR_USD", 1.09700, 1.09710)
    tightened = _modify(h, Side.BUY, stop=1.09900)
    assert tightened.action is RiskAction.APPROVED and tightened.stop_loss == Decimal("1.09900")
    assert tightened.approved_qty == 100_000 and tightened.requested_qty == 100_000  # a size, not a sign
    assert tightened.reference_price == Decimal("1.09710")  # a short exits at the ask
    assert_rejected(_modify(h, Side.BUY, stop=1.10300), "STOP_WIDENING_REFUSED")
    assert_rejected(_modify(h, Side.BUY, stop=1.10211), "STOP_WIDENING_REFUSED")


def test_stop_may_not_be_placed_at_or_through_the_market() -> None:
    h = _long_in_profit()  # bid 1.10300; half the usual minimum distance = 1.5 pips
    assert_rejected(_modify(h, stop=1.10350), "STOP_TOO_CLOSE")  # above the bid: would trigger at once
    assert_rejected(_modify(h, stop=1.10300), "STOP_TOO_CLOSE")  # at the bid
    assert_rejected(_modify(h, stop=1.10290), "STOP_TOO_CLOSE")  # 1 pip under it
    assert _modify(h, stop=1.10280).approved  # 2 pips under it

    short = build_harness()
    short.open_position("trend", "EUR_USD", Side.SELL, "100000", "1.10010", stop="1.10210")
    short.quote("EUR_USD", 1.09700, 1.09710)
    assert_rejected(_modify(short, Side.BUY, stop=1.09700), "STOP_TOO_CLOSE")  # below the ask
    assert_rejected(_modify(short, Side.BUY, stop=1.09720), "STOP_TOO_CLOSE")  # 1 pip above it
    assert _modify(short, Side.BUY, stop=1.09730).approved


def test_wider_spread_demands_more_room_between_stop_and_market() -> None:
    # In the 1-pip market of the previous test a stop 2 pips under the bid is accepted.  In a 2-pip
    # market the same 2 pips is only one spread of room and is refused; 4 pips is enough again.
    h = _with_long()
    h.quote("EUR_USD", 1.10300, 1.10320)
    assert_rejected(_modify(h, stop=1.10280), "STOP_TOO_CLOSE")
    assert _modify(h, stop=1.10260).approved

    # A very tight market does not shrink the floor below the pip-based minimum: 1 pip is still refused.
    tight = _with_long()
    tight.quote("EUR_USD", 1.10300, 1.10302)
    assert_rejected(_modify(tight, stop=1.10290), "STOP_TOO_CLOSE")
    assert _modify(tight, stop=1.10280).approved


def test_take_profit_can_be_moved_but_only_on_the_profit_side_of_the_market() -> None:
    h = _long_in_profit()
    decision = _modify(h, take_profit=1.10900)
    assert decision.action is RiskAction.APPROVED
    assert decision.take_profit == Decimal("1.10900") and decision.stop_loss == Decimal("1.09800")
    assert _modify(h, take_profit=1.10400).approved  # nearer is fine too
    assert_rejected(_modify(h, take_profit=1.10300), "TAKE_PROFIT_WRONG_SIDE")  # at the bid
    assert_rejected(_modify(h, take_profit=1.10200), "TAKE_PROFIT_WRONG_SIDE")


def test_stop_and_target_can_change_together_and_one_bad_leg_rejects_both() -> None:
    h = _long_in_profit()
    decision = _modify(h, stop=1.10000, take_profit=1.11000)
    assert decision.approved and (decision.stop_loss, decision.take_profit) == (
        Decimal("1.10000"),
        Decimal("1.11000"),
    )
    assert_rejected(_modify(h, stop=1.10000, take_profit=1.10200), "TAKE_PROFIT_WRONG_SIDE")
    assert_rejected(_modify(h, stop=1.09700, take_profit=1.11000), "STOP_WIDENING_REFUSED")


def test_modify_that_changes_nothing_is_rejected() -> None:
    h = _long_in_profit()
    assert_rejected(_modify(h), "NOTHING_TO_MODIFY")
    assert_rejected(_modify(h, stop=1.09800), "NO_CHANGE")
    assert_rejected(_modify(h, stop=1.09800, take_profit=1.10600), "NO_CHANGE")
    assert_rejected(_modify(h, stop=1.098004), "NO_CHANGE")  # the same tick after rounding


def test_modify_needs_a_position_and_a_quote() -> None:
    assert_rejected(_modify(build_harness(), stop=1.09900), "NO_POSITION")
    h = build_harness(quotes={"GBP_USD": (1.25000, 1.25010)})
    h.open_position("trend", "EUR_USD", Side.BUY, "1000", "1.10000", stop="1.09800")
    assert_rejected(_modify(h, stop=1.09900), "NO_QUOTE")


def test_halts_do_not_block_tightening_protection() -> None:
    h = _long_in_profit()
    h.halts.set("global", HaltLevel.FLATTEN_AND_HALT, HaltScope.GLOBAL, "", "kill switch")
    h.health.quarantine("trend", "edge decay")
    assert _modify(h, stop=1.10100).approved


@pytest.mark.parametrize("stop", [math.nan, math.inf, 0.0, -1.0])
def test_modify_rejects_a_stop_that_is_not_a_positive_finite_price(stop: float) -> None:
    h = build_harness()
    # A position without a stop: what the ledger leaves behind when a fill flips through flat.
    h.open_position("trend", "EUR_USD", Side.BUY, "1000", "1.10000")
    decision = _modify(h, stop=stop)
    assert decision.action is RiskAction.REJECTED


@pytest.mark.parametrize("take_profit", [math.nan, math.inf, 0.0, -1.0])
def test_modify_rejects_a_take_profit_that_is_not_a_positive_finite_price(take_profit: float) -> None:
    h = build_harness()
    h.open_position("trend", "EUR_USD", Side.SELL, "100000", "1.10010", stop="1.10210")
    assert _modify(h, Side.BUY, take_profit=take_profit).action is RiskAction.REJECTED


# =========================================================================== hot reload


def test_update_policy_takes_effect_for_the_next_intent() -> None:
    h = build_harness()
    assert h.enter().approved_qty == BASE_QTY
    tighter = config_with(
        risk={"sizing": {"risk_per_trade_pct": 0.1}, "throttle": {"max_entries_per_minute": 1}}
    )
    h.engine.update_policy(tighter.risk, tighter.rollout, "policy-2")
    intent = h.entry()
    decision = h.evaluate(intent)
    # 50,000 x 0.1% = 50 USD -> 24,390.2
    assert decision.approved_qty == 24_390 and decision.policy_version == "policy-2"
    h.engine.record_entry(intent)
    assert_rejected(h.enter(symbol="GBP_USD", stop=1.24810), "THROTTLE_PER_MINUTE")


# =========================================================================== randomised safety net

_PIP = {"EUR_USD": 0.0001, "GBP_USD": 0.0001, "USD_JPY": 0.01}
_CAP_CODES = {
    "MAX_TRADE_LEVERAGE",
    "CAPITAL_BUCKET",
    "MAX_SYMBOL_EXPOSURE",
    "MAX_GROUP_EXPOSURE",
    "MAX_CURRENCY_EXPOSURE",
    "MAX_GROSS_EXPOSURE",
    "MAX_NET_EXPOSURE",
    "MAX_MARGIN_UTILIZATION",
    "MAX_OPEN_RISK",
    "MAX_CLUSTER_RISK",
    "MAX_PORTFOLIO_RISK",
}


def _random_scenario(seed: int) -> tuple[RiskHarness, TradeIntent]:
    """A random policy, a random book of positions and working entries, and one new entry intent."""
    rng = random.Random(seed)
    symbols = list(_PIP)
    strategies = ["s1", "s2", "s3", "s4"]
    opposing = rng.random() < 0.3
    # In a third of the worlds the notional caps are out of the way, so that the risk caps decide.
    roomy = rng.random() < 0.35
    gross = 50.0 if roomy else rng.choice([1.0, 2.0, 6.0, 20.0])
    risk = {
        "sizing": {
            "risk_per_trade_pct": rng.choice([0.25, 0.5, 1.0, 2.0]),
            "max_risk_per_trade_pct_equity": rng.choice([0.5, 1.0, 2.0]),
            "max_trade_leverage": 50.0 if roomy else rng.choice([0.5, 1.0, 3.0, 10.0]),
            "slippage_allowance_pips": rng.choice([0.0, 0.5, 2.0]),
        },
        "exposure": {
            "max_gross_leverage": gross,
            "max_net_leverage": min(gross, rng.choice([0.5, 1.0, 4.0, 20.0])) if not roomy else gross,
            "max_symbol_leverage": 50.0 if roomy else rng.choice([0.5, 1.0, 2.5, 10.0]),
            "max_currency_leverage": 50.0 if roomy else rng.choice([0.5, 1.0, 4.0, 10.0]),
            "default_group_leverage": 50.0 if roomy else rng.choice([0.5, 1.0, 4.0, 10.0]),
            "bucket_leverage": 500.0 if roomy else rng.choice([1.0, 5.0, 20.0]),
            "max_open_positions": 50,
            "max_positions_per_strategy": 50,
            "max_positions_per_symbol": 50,
            "max_open_risk_pct": rng.choice([0.5, 1.0, 3.0, 10.0]),
            "max_margin_utilization": 1.0 if roomy else rng.choice([0.02, 0.05, 0.5, 1.0]),
            "allow_opposing_positions": opposing,
            "min_fit_ratio": rng.choice([0.001, 0.25]),
        },
        "correlation": {
            "enabled": rng.random() < 0.75,
            "window": 20,
            "min_obs": 8,
            "max_cluster_risk_pct": rng.choice([0.5, 2.0, 10.0]),
            "max_portfolio_risk_pct": rng.choice([0.5, 2.5, 10.0]),
        },
    }
    live = rng.random() < 0.25
    book = "live" if live else BOOK
    profiles = [
        make_profile(
            sid,
            book=book,
            mode=StrategyMode.LIVE if live else StrategyMode.PAPER,
            stage=rng.choice([RolloutStage.GUARDED, RolloutStage.FULL]),
            capital_weight=rng.choice([0.1, 0.25, 0.5, 1.0]),
            symbol_weights={s: rng.choice([0.25, 0.5, 1.0]) for s in symbols},
            risk_per_trade_pct=rng.choice([None, 1.0, 3.0]),
        )
        for sid in strategies
    ]
    rollout = {
        "guarded": {"risk_multiplier": rng.choice([0.1, 0.5, 1.0]), "max_qty": rng.choice([None, "20000"])}
    }
    h = build_harness(risk=risk, rollout=rollout, profiles=profiles, book=book)
    if rng.random() < 0.6:
        # A common factor with random loadings: correlations anywhere between -1 and +1.
        common = [rng.gauss(0.0, 0.001) for _ in range(12)]
        h.feed_returns(
            {
                s: [rng.choice([-1.0, -0.5, 0.0, 0.5, 1.0]) * c + rng.gauss(0.0, 0.0003) for c in common]
                for s in symbols
            }
        )

    def side_for(symbol: str) -> Side:
        net = h.engine.exposure().symbol_net.get(symbol, 0.0)
        if not opposing and net != 0.0:
            return Side.BUY if net > 0 else Side.SELL
        return rng.choice([Side.BUY, Side.SELL])

    def stop_for(symbol: str, side: Side, price: float, pips: int) -> float:
        return price - side.sign * pips * _PIP[symbol]

    used: set[tuple[str, str]] = set()
    for _ in range(rng.randint(0, 3)):  # positions already on the books
        key = (rng.choice(strategies), rng.choice(symbols))
        if key in used:
            continue
        used.add(key)
        side, price = side_for(key[1]), h.market.mid(key[1])
        assert price is not None
        stop = stop_for(key[1], side, price, rng.choice([10, 30, 80]))
        h.open_position(
            *key, side, rng.choice([1_000, 10_000, 30_000, 60_000]), f"{price:.5f}", stop=f"{stop:.5f}"
        )
    for _ in range(rng.randint(0, 2)):  # entry orders already working
        key = (rng.choice(strategies), rng.choice(symbols))
        if key in used:
            continue
        used.add(key)
        side, price = side_for(key[1]), h.market.mid(key[1])
        assert price is not None
        stop = stop_for(key[1], side, price, rng.choice([10, 30, 80]))
        h.add_pending(
            *key, side, rng.choice([1_000, 10_000, 40_000]), price=f"{price:.5f}", stop=f"{stop:.5f}"
        )

    sid, symbol = rng.choice([(s, y) for s in strategies for y in symbols if (s, y) not in used])
    side = side_for(symbol)
    quote = h.market.quote(symbol)
    assert quote is not None
    reference = quote.ask if side is Side.BUY else quote.bid
    stop = stop_for(symbol, side, reference, rng.choice([6, 10, 20, 50, 150]))
    return h, h.entry(side, strategy_id=sid, symbol=symbol, stop=stop, confidence=rng.choice([1.0, 1.0, 0.5]))


def _stacking(h: RiskHarness, a: RiskLeg, b: RiskLeg) -> float:
    """Signed correlation of two legs' losses; an unmeasured pair is assumed to stack fully."""
    if a.symbol == b.symbol:
        return float(a.direction * b.direction)
    rho = h.corr.corr(a.symbol, b.symbol)
    return 1.0 if rho is None else rho * a.direction * b.direction


def _measures(h: RiskHarness, new: tuple[str, int] | None = None) -> dict[str, tuple[float, float]]:
    """Every capped measure as (value, limit), recomputed from a fresh exposure snapshot.

    ``new`` names the (symbol, direction) of the trade under test, whose correlated
    cluster is then measured as well.
    """
    exp = h.engine.exposure()
    policy, corr_cfg, eq = h.cfg.risk.exposure, h.cfg.risk.correlation, exp.equity
    out: dict[str, tuple[float, float]] = {
        "gross": (exp.gross, policy.max_gross_leverage * eq),
        "net": (abs(exp.net), policy.max_net_leverage * eq),
        "margin": (exp.margin_used, policy.max_margin_utilization * eq),
        "heat": (exp.open_risk, policy.max_open_risk_pct / 100.0 * eq),
    }
    for symbol, value in exp.symbol_gross.items():
        out[f"symbol:{symbol}"] = (value, policy.max_symbol_leverage * eq)
    for group, value in exp.group.items():
        out[f"group:{group}"] = (
            value,
            policy.max_group_leverage.get(group, policy.default_group_leverage) * eq,
        )
    for ccy, value in exp.currency.items():
        if ccy != "USD":
            out[f"currency:{ccy}"] = (abs(value), policy.max_currency_leverage * eq)
    for (sid, symbol), value in exp.bucket.items():
        profile = h.profiles[sid]
        out[f"bucket:{sid}:{symbol}"] = (
            value,
            eq * profile.capital_weight * profile.symbol_weights[symbol] * policy.bucket_leverage,
        )
    if corr_cfg.enabled:
        variance = sum(_stacking(h, a, b) * a.risk * b.risk for a in exp.legs for b in exp.legs)
        out["portfolio"] = (math.sqrt(max(variance, 0.0)), corr_cfg.max_portfolio_risk_pct / 100.0 * eq)
        if new is not None:
            probe = RiskLeg("", new[0], new[1], 0.0, True)
            cluster = 0.0
            for leg in exp.legs:
                rho = 1.0 if leg.symbol == new[0] else h.corr.corr(leg.symbol, new[0])
                in_cluster = rho is None or abs(rho) >= corr_cfg.cluster_threshold
                if in_cluster and _stacking(h, probe, leg) > 0.0:
                    cluster += leg.risk
            out["cluster"] = (cluster, corr_cfg.max_cluster_risk_pct / 100.0 * eq)
    return out


def test_no_approved_entry_pushes_any_measure_over_its_limit() -> None:
    """Random policies, books and intents: book whatever is approved and re-measure everything."""
    approved = 0
    binding: Counter[str] = Counter()
    for seed in range(500):
        h, intent = _random_scenario(seed)
        profile, inst = h.profiles[intent.strategy_id], h.instruments[intent.symbol]
        new = (intent.symbol, intent.side.sign)
        before = _measures(h, new)
        equity = h.engine.exposure().equity
        decision = h.evaluate(intent)
        if not decision.approved:
            assert decision.approved_qty == 0 and decision.reject_code, f"seed {seed}"
            continue

        approved += 1
        tightest = min(
            (c for c in decision.checks if not c.passed), key=lambda c: c.limit or 0.0, default=None
        )
        if tightest is not None:
            binding[tightest.code] += 1
        sizing = h.cfg.risk.sizing
        assert inst.is_valid_qty(decision.approved_qty), f"seed {seed}"
        assert decision.approved_qty <= decision.requested_qty <= inst.max_qty, f"seed {seed}"
        assert decision.risk_amount <= equity * sizing.max_risk_per_trade_pct_equity / 100.0 * (1 + 1e-9), (
            f"seed {seed}"
        )
        assert decision.reference_price is not None
        unit = float(decision.reference_price) * h.fx.rate(inst.quote_ccy, "USD")
        assert float(decision.approved_qty) * unit <= sizing.max_trade_leverage * equity * (1 + 1e-9), (
            f"seed {seed}"
        )
        guarded_cap = h.cfg.rollout.guarded.max_qty
        if profile.guarded and guarded_cap is not None:
            assert decision.approved_qty <= guarded_cap, f"seed {seed}"

        h.book_decision(decision)
        for name, (value, limit) in _measures(h, new).items():
            was = before.get(name, (0.0, limit))[0]
            # Over the limit is acceptable only if it already was and the trade did not add to it.
            assert value <= limit * (1 + 1e-9) + 1e-6 or value <= was * (1 + 1e-9) + 1e-6, (
                f"seed {seed}: {name} {was:.2f} -> {value:.2f} exceeds {limit:.2f} "
                f"({decision.action.value} {decision.approved_qty} of {decision.requested_qty})"
            )

    # Guard against the scenarios drifting into irrelevance: most must trade, every cap must bind somewhere.
    assert approved >= 200
    assert set(binding) >= _CAP_CODES, sorted(_CAP_CODES - set(binding))
