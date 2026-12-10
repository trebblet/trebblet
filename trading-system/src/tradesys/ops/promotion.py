"""Promotion gates: the evidence a strategy must show before it gets more authority.

Rollout is phased - shadow, paper, guarded live, full live - and each step is a
configuration change a human makes.  This module does not promote anything; it
measures a strategy's recorded history against the gate for its *next* step so
that the decision is made on numbers rather than on impatience.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from tradesys.backtest.metrics import drawdown, realized_curve, trade_stats
from tradesys.config.schema import GateConfig, GateName, StrategyConfig
from tradesys.core.types import ClosedTrade, RolloutStage, StrategyMode

_BAD_ORDER_STATES = ("REJECTED", "FAILED")


@dataclass(frozen=True, slots=True)
class GateCheck:
    name: str
    value: float | None
    requirement: str
    passed: bool


@dataclass(frozen=True, slots=True)
class GateResult:
    strategy_id: str
    gate: GateName | None
    next_step: str
    checks: tuple[GateCheck, ...]

    @property
    def passed(self) -> bool:
        return self.gate is not None and all(check.passed for check in self.checks)


def next_gate(cfg: StrategyConfig) -> tuple[GateName | None, str]:
    """The gate a strategy has to pass next, and what passing it allows."""
    if cfg.mode is StrategyMode.SHADOW:
        return "shadow_to_paper", "mode: paper"
    if cfg.mode is StrategyMode.PAPER:
        return "paper_to_guarded", "mode: live, stage: guarded"
    if cfg.stage is RolloutStage.GUARDED:
        return "guarded_to_full", "stage: full"
    return None, "already at full authority"


def evaluate_gate(
    cfg: StrategyConfig,
    gate: GateConfig,
    name: GateName,
    next_step: str,
    trades: Sequence[ClosedTrade],
    order_statuses: Mapping[str, int],
    expected_slippage_pips: Mapping[str, float],
    reference_equity: float,
) -> GateResult:
    stats = trade_stats(trades)
    days = 0.0
    if trades:
        first = min(t.opened_ts for t in trades)
        last = max(t.closed_ts for t in trades)
        days = (last - first).total_seconds() / 86_400.0
    dd_abs = 0.0
    if trades:
        # Anchored at the level before the first trade: a loss on the very first trade,
        # or a losing streak from the start, is drawdown like any other.
        _frac, dd_abs, _underwater = drawdown([(first, 0.0), *realized_curve(trades, 0.0)])
    # Without a positive reference the percentage is undefined, and an undefined number
    # must not pass a limit: only "no drawdown at all" does.
    dd_pct: float | None = dd_abs / reference_equity * 100.0 if reference_equity > 0 else None
    dd_ok = dd_pct <= gate.max_drawdown_pct if dd_pct is not None else dd_abs == 0.0

    # Realised against modelled slippage, weighted by how often each symbol traded.
    expected = [expected_slippage_pips.get(t.symbol, 0.0) for t in trades]
    mean_expected = sum(expected) / len(expected) if expected else 0.0
    slippage_ratio: float | None = None
    slippage_ok = True
    if trades and mean_expected > 0.0:
        slippage_ratio = max(stats.avg_slippage_pips, 0.0) / mean_expected
        slippage_ok = slippage_ratio <= gate.max_slippage_ratio
    elif trades:
        # A model that expects no slippage is only confirmed by fills that showed none.
        slippage_ok = stats.avg_slippage_pips <= 0.0

    orders = sum(order_statuses.values())
    bad = sum(order_statuses.get(state, 0) for state in _BAD_ORDER_STATES)
    reject_rate = bad / orders if orders else 0.0
    profit_factor = stats.profit_factor

    checks = (
        GateCheck(
            "closed trades", float(stats.trades), f">= {gate.min_trades}", stats.trades >= gate.min_trades
        ),
        GateCheck("days observed", round(days, 1), f">= {gate.min_days:g}", days >= gate.min_days),
        GateCheck(
            "expectancy (R)",
            round(stats.expectancy_r, 3),
            f">= {gate.min_expectancy_r:g}",
            stats.trades > 0 and stats.expectancy_r >= gate.min_expectancy_r,
        ),
        GateCheck(
            "profit factor",
            None if profit_factor is None else round(profit_factor, 2),
            f">= {gate.min_profit_factor:g}",
            # No losing trade at all leaves the factor undefined; the trade-count check guards that case.
            stats.trades > 0 and (profit_factor is None or profit_factor >= gate.min_profit_factor),
        ),
        GateCheck(
            "realised drawdown (% of equity)",
            None if dd_pct is None else round(dd_pct, 2),
            f"<= {gate.max_drawdown_pct:g}",
            dd_ok,
        ),
        GateCheck(
            "slippage vs. model",
            None if slippage_ratio is None else round(slippage_ratio, 2),
            f"<= {gate.max_slippage_ratio:g}",
            slippage_ok,
        ),
        GateCheck(
            "entry orders rejected or failed",
            round(reject_rate, 3),
            f"<= {gate.max_reject_rate:g}",
            reject_rate <= gate.max_reject_rate,
        ),
    )
    return GateResult(cfg.id, name, next_step, checks)


def render_gate(result: GateResult) -> str:
    if result.gate is None:
        return f"{result.strategy_id}: {result.next_step}"
    lines = [
        f"{result.strategy_id}: gate {result.gate} -> {'PASS' if result.passed else 'NOT YET'} "
        f"(passing allows {result.next_step})"
    ]
    for check in result.checks:
        value = "n/a" if check.value is None else f"{check.value:g}"
        lines.append(
            f"  [{'ok' if check.passed else '  '}] {check.name:<34} {value:>10}   need {check.requirement}"
        )
    return "\n".join(lines)
