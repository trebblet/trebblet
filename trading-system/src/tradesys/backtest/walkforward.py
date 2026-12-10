"""Walk-forward analysis: choose parameters on one window, judge them on the next.

For every fold the candidate parameter sets of each strategy are run on the
training window, the best one by the chosen objective is selected, and the
selection is then traded on the following, unseen test window.  Only the test
windows count.  The ratio of out-of-sample to in-sample expectancy (the
"walk-forward efficiency") shows how much of the fitted edge survived contact
with data it had not seen - the number that matters before a strategy is
promoted out of shadow mode.

Every run is a full backtest through the production engine, so costs, risk
limits, breakers and health scoring are in force during optimisation too.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tradesys.backtest.metrics import TradeStats, trade_stats
from tradesys.backtest.runner import BacktestResult, BacktestRunner
from tradesys.config.schema import AppConfig
from tradesys.core.errors import ConfigError
from tradesys.core.types import Bar, ClosedTrade, RolloutStage
from tradesys.strategies.registry import parse_params

Objective = Literal["expectancy_r", "profit_factor", "net_pnl"]


class WalkForwardSpec(BaseModel):
    """A walk-forward study (usually loaded from a small YAML file)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    train_days: float = Field(gt=0)
    test_days: float = Field(gt=0)
    #: Distance between fold starts; defaults to ``test_days`` (non-overlapping tests).
    step_days: float | None = Field(default=None, gt=0)
    objective: Objective = "expectancy_r"
    #: A candidate with fewer training trades than this cannot be selected.
    min_trades: int = Field(default=10, ge=1)
    #: strategy id -> parameter name -> candidate values.
    grid: dict[str, dict[str, list[Any]]]
    max_candidates_per_strategy: int = Field(default=64, ge=1)

    @staticmethod
    def load(path: Path | str) -> WalkForwardSpec:
        try:
            raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
            return WalkForwardSpec.model_validate(raw)
        except (OSError, UnicodeError, yaml.YAMLError, ValidationError) as exc:
            raise ConfigError(f"cannot load walk-forward study {path}: {exc}") from exc


@dataclass(frozen=True, slots=True)
class Selection:
    strategy_id: str
    params: Mapping[str, Any]
    #: None when no candidate had enough trades and the configured parameters were kept.
    score: float | None
    train: TradeStats
    candidates: int


@dataclass(frozen=True, slots=True)
class Fold:
    index: int
    train_start: datetime
    train_end: datetime
    test_end: datetime
    selections: Mapping[str, Selection]
    test: BacktestResult = field(repr=False)


@dataclass(frozen=True, slots=True)
class WalkForwardResult:
    spec: WalkForwardSpec
    folds: tuple[Fold, ...]
    #: Out-of-sample trades of every fold, per strategy.
    out_of_sample: Mapping[str, TradeStats]
    in_sample: Mapping[str, TradeStats]
    #: OOS expectancy (R) / IS expectancy (R); None when the IS expectancy is not positive.
    efficiency: Mapping[str, float | None]
    runs: int


def _score(stats: TradeStats, objective: Objective) -> float:
    if objective == "expectancy_r":
        return stats.expectancy_r
    if objective == "net_pnl":
        return stats.net_pnl
    # No losing trade at all: rank by profit so that it still orders sensibly.
    return stats.profit_factor if stats.profit_factor is not None else 1e9 + stats.gross_profit


def _with_params(config: AppConfig, overrides: Mapping[str, Mapping[str, Any]]) -> AppConfig:
    strategies = [
        s.model_copy(update={"params": {**s.params, **overrides[s.id]}}) if s.id in overrides else s
        for s in config.strategies
    ]
    candidate = config.model_copy(update={"strategies": strategies})
    for s in candidate.strategies:
        if s.id in overrides:
            parse_params(s)  # a grid value the strategy rejects fails here, before any run
    return candidate


def candidates(spec: WalkForwardSpec, config: AppConfig) -> dict[str, list[dict[str, Any]]]:
    enabled = {s.id for s in config.enabled_strategies()}
    out: dict[str, list[dict[str, Any]]] = {}
    for sid, grid in sorted(spec.grid.items()):
        if sid not in enabled:
            raise ConfigError(f"walk-forward grid names {sid!r}, which is not an enabled strategy")
        names = sorted(grid)
        combos = [
            dict(zip(names, values, strict=True)) for values in itertools.product(*(grid[n] for n in names))
        ]
        if not combos:
            raise ConfigError(f"walk-forward grid for {sid} is empty")
        if len(combos) > spec.max_candidates_per_strategy:
            raise ConfigError(
                f"walk-forward grid for {sid} has {len(combos)} combinations "
                f"(limit {spec.max_candidates_per_strategy})"
            )
        for combo in combos:
            _with_params(config, {sid: combo})
        out[sid] = combos
    return out


async def walk_forward(
    config: AppConfig,
    data: Mapping[str, Sequence[Bar]],
    spec: WalkForwardSpec,
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    stage: RolloutStage | None = RolloutStage.FULL,
    progress: Callable[[str], None] | None = None,
) -> WalkForwardResult:
    """Run the study.  ``start`` is where the first training window begins."""
    grid = candidates(spec, config)
    closes = sorted({b.close_ts for bars in data.values() for b in bars})
    if not closes:
        raise ConfigError("no historical bars")
    span = timedelta(seconds=config.data.base_timeframe.seconds)
    first = start or closes[0] + config.data.warmup_base_bars * span
    last = end or closes[-1]
    train, test = timedelta(days=spec.train_days), timedelta(days=spec.test_days)
    step = timedelta(days=spec.step_days) if spec.step_days is not None else test

    folds: list[Fold] = []
    oos: dict[str, list[ClosedTrade]] = {sid: [] for sid in grid}
    ins: dict[str, list[ClosedTrade]] = {sid: [] for sid in grid}
    runs = 0
    index = 0
    train_start = first
    while train_start + train + test <= last:
        train_end = train_start + train
        test_end = train_end + test
        selections: dict[str, Selection] = {}
        chosen: dict[str, dict[str, Any]] = {}
        for sid, combos in grid.items():
            best: tuple[float, dict[str, Any], TradeStats, list[ClosedTrade]] | None = None
            for combo in combos:
                if progress is not None:
                    progress(f"fold {index + 1}: training {sid} {combo}")
                result = await BacktestRunner(
                    _with_params(config, {sid: combo}), data, start=train_start, end=train_end, stage=stage
                ).run()
                runs += 1
                stats = result.strategies[sid].trades
                if stats.trades < spec.min_trades:
                    continue
                score = _score(stats, spec.objective)
                if best is None or score > best[0]:
                    best = (score, combo, stats, [t for t in result.trades if t.strategy_id == sid])
            if best is None:
                # Too little evidence to prefer anything: keep what the config says.
                selections[sid] = Selection(sid, {}, None, TradeStats(), len(combos))
            else:
                score, combo, stats, trades = best
                selections[sid] = Selection(sid, combo, score, stats, len(combos))
                chosen[sid] = combo
                ins[sid].extend(trades)
        if progress is not None:
            progress(f"fold {index + 1}: testing {chosen or 'configured parameters'}")
        tested = await BacktestRunner(
            _with_params(config, chosen), data, start=train_end, end=test_end, stage=stage
        ).run()
        runs += 1
        for sid in grid:
            oos[sid].extend(t for t in tested.trades if t.strategy_id == sid)
        folds.append(Fold(index, train_start, train_end, test_end, selections, tested))
        index += 1
        train_start += step
    if not folds:
        raise ConfigError(
            f"not enough data for one fold: need {spec.train_days + spec.test_days:g} days after warm-up"
        )

    out_stats = {sid: trade_stats(trades) for sid, trades in oos.items()}
    in_stats = {sid: trade_stats(trades) for sid, trades in ins.items()}
    efficiency = {
        sid: (out_stats[sid].expectancy_r / in_stats[sid].expectancy_r)
        if in_stats[sid].trades and in_stats[sid].expectancy_r > 0.0
        else None
        for sid in grid
    }
    return WalkForwardResult(spec, tuple(folds), out_stats, in_stats, efficiency, runs)


def render_walk_forward(result: WalkForwardResult) -> str:
    spec = result.spec
    lines = [
        f"Walk-forward: train {spec.train_days:g}d / test {spec.test_days:g}d, objective {spec.objective}, "
        f"{len(result.folds)} folds, {result.runs} backtests",
        "",
    ]
    for fold in result.folds:
        lines.append(
            f"fold {fold.index + 1}: train {fold.train_start:%Y-%m-%d %H:%M} -> {fold.train_end:%Y-%m-%d %H:%M}, "
            f"test -> {fold.test_end:%Y-%m-%d %H:%M}"
        )
        for sid, sel in fold.selections.items():
            test = fold.test.strategies[sid].trades
            picked = (
                f"{dict(sel.params)} (train {sel.train.trades} trades, {sel.train.expectancy_r:+.3f} R)"
                if sel.score is not None
                else "configured parameters kept (too few training trades)"
            )
            lines.append(f"  {sid}: {picked}; test {test.trades} trades, {test.expectancy_r:+.3f} R")
    lines.append("")
    for sid, stats in result.out_of_sample.items():
        eff = result.efficiency[sid]
        pf = "n/a" if stats.profit_factor is None else f"{stats.profit_factor:.2f}"
        lines.append(
            f"{sid} out-of-sample: {stats.trades} trades, expectancy {stats.expectancy_r:+.3f} R, "
            f"profit factor {pf}, net {stats.net_pnl:,.2f}; "
            f"in-sample {result.in_sample[sid].expectancy_r:+.3f} R; "
            f"efficiency {'n/a' if eff is None else f'{eff:.2f}'}"
        )
    return "\n".join(lines) + "\n"
