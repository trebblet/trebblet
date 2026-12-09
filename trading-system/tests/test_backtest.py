"""Backtest harness: metrics, the replay driver, determinism and walk-forward."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from tests.helpers import T0, make_config
from tradesys.backtest.metrics import drawdown, equity_stats, realized_curve, trade_stats
from tradesys.backtest.report import render_text, summary, write_report
from tradesys.backtest.runner import BacktestRunner, run_backtest
from tradesys.backtest.walkforward import WalkForwardSpec, candidates, render_walk_forward, walk_forward
from tradesys.config.schema import AppConfig
from tradesys.core.errors import ConfigError
from tradesys.core.serde import dumps
from tradesys.core.types import Bar, ClosedTrade, RolloutStage, Side
from tradesys.data.sessions import TradingCalendar
from tradesys.data.synthetic import SyntheticMarket
from tradesys.persistence.journal import verify_journal

DAY = timedelta(days=1)


def trade(pnl: float, r: float, minute: int, strategy: str = "s") -> ClosedTrade:
    closed = T0 + timedelta(minutes=minute)
    return ClosedTrade(
        trade_id=f"t{minute}",
        book="paper",
        strategy_id=strategy,
        symbol="EUR_USD",
        side=Side.BUY,
        qty=Decimal(1000),
        entry_price=Decimal("1.1"),
        exit_price=Decimal("1.1"),
        opened_ts=closed - timedelta(minutes=30),
        closed_ts=closed,
        pnl=Decimal(str(pnl)),
        fees=Decimal("0.5"),
        initial_risk=Decimal(100),
        r_multiple=r,
        slippage_pips=0.2,
        signal_to_fill_s=1.0,
    )


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------


def test_trade_stats_on_a_known_sequence() -> None:
    trades = [
        trade(200, 2.0, 1),
        trade(-100, -1.0, 2),
        trade(-100, -1.0, 3),
        trade(300, 3.0, 4),
        trade(-50, -0.5, 5),
    ]
    stats = trade_stats(trades)
    assert (stats.trades, stats.wins, stats.losses) == (5, 2, 3)
    assert stats.win_rate == pytest.approx(0.4)
    assert stats.net_pnl == pytest.approx(250.0)
    assert stats.gross_profit == pytest.approx(500.0) and stats.gross_loss == pytest.approx(250.0)
    assert stats.profit_factor == pytest.approx(2.0)
    assert stats.expectancy == pytest.approx(50.0) and stats.expectancy_r == pytest.approx(0.5)
    assert stats.avg_win == pytest.approx(250.0) and stats.avg_loss == pytest.approx(-250.0 / 3)
    assert stats.payoff_ratio == pytest.approx(3.0)
    assert (stats.largest_win, stats.largest_loss, stats.max_consecutive_losses) == (300.0, -100.0, 2)
    assert stats.avg_hold_s == pytest.approx(1800.0) and stats.fees == pytest.approx(2.5)


def test_trade_stats_edge_cases() -> None:
    assert trade_stats([]).trades == 0 and trade_stats([]).profit_factor is None
    only_wins = trade_stats([trade(10, 0.1, 1), trade(20, 0.2, 2)])
    assert only_wins.profit_factor is None and only_wins.payoff_ratio is None and only_wins.win_rate == 1.0
    scratch = trade_stats([trade(0, 0.0, 1)])
    assert scratch.losses == 1  # a scratch trade is not a win


def test_drawdown_and_time_under_water() -> None:
    values = [100.0, 110.0, 99.0, 105.0, 120.0, 90.0, 95.0]
    curve = [(T0 + i * DAY, v) for i, v in enumerate(values)]
    frac, amount, underwater = drawdown(curve)
    assert frac == pytest.approx(0.25) and amount == pytest.approx(30.0)
    assert underwater == pytest.approx(3 * 86_400)  # 110 on day 1 was not exceeded until day 4
    assert drawdown([]) == (0.0, 0.0, 0.0)
    assert drawdown([(T0, 100.0), (T0 + DAY, 101.0)]) == (0.0, 0.0, 0.0)
    # Still under water at the end: the clock runs to the last sample.
    assert drawdown([(T0, 100.0), (T0 + DAY, 90.0), (T0 + 5 * DAY, 95.0)])[2] == pytest.approx(5 * 86_400)


def test_equity_stats_on_a_known_curve() -> None:
    def trading_day(ts: datetime) -> date:
        return ts.date()

    # +1 % every day for 10 days, sampled twice a day.
    curve: list[tuple[datetime, Decimal]] = []
    equity = 100_000.0
    for d in range(10):
        curve.append((T0 + d * DAY, Decimal(str(equity * 1.005))))
        equity *= 1.01
        curve.append((T0 + d * DAY + timedelta(hours=8), Decimal(str(equity))))
    stats = equity_stats(curve, trading_day, Decimal(100_000))
    assert stats.trading_days == 10
    assert stats.return_pct == pytest.approx((1.01**10 - 1) * 100)
    assert stats.best_day_pct == pytest.approx(1.0) and stats.worst_day_pct == pytest.approx(1.0)
    assert stats.max_drawdown_pct == 0.0 and stats.calmar is None
    assert stats.sharpe is None  # identical daily returns: no dispersion to divide by
    assert stats.cagr_pct > 1000

    # One year, doubling: CAGR is 100 % by definition.
    year = [(T0, Decimal(100)), (T0 + timedelta(days=365.25), Decimal(200))]
    assert equity_stats(year, trading_day).cagr_pct == pytest.approx(100.0)

    # A losing, volatile curve has negative Sharpe and Sortino and a positive drawdown.
    bad = [(T0 + i * DAY, Decimal(v)) for i, v in enumerate([100, 97, 99, 94, 95, 90])]
    stats = equity_stats(bad, trading_day)
    assert stats.sharpe is not None and stats.sharpe < 0
    assert stats.sortino is not None and stats.sortino < 0
    assert stats.max_drawdown_pct == pytest.approx(10.0) and stats.calmar is not None and stats.calmar < 0
    assert equity_stats([], trading_day).trading_days == 0


def test_realized_curve_accumulates_in_close_order() -> None:
    curve = realized_curve([trade(-5, -0.1, 9), trade(10, 0.2, 3)], 100.0)
    assert [v for _, v in curve] == [110.0, 105.0]


# ---------------------------------------------------------------------------
# the replay driver
# ---------------------------------------------------------------------------


def research(raw: dict[str, Any]) -> None:
    raw["data"].update(warmup_base_bars=1500, history_bars=1500)
    raw["risk"] = {"health": {"enabled": False}}


def market_data(config: AppConfig, days: int, seed: int = 11, lead_days: int = 8) -> dict[str, list[Bar]]:
    calendar = TradingCalendar(config.sessions, config.system.rollover)
    market = SyntheticMarket(config.instrument_map(), config.data.base_timeframe, calendar, seed=seed)
    data: dict[str, list[Bar]] = {}
    for bar in market.bars(T0 - lead_days * DAY, T0 + days * DAY):
        data.setdefault(bar.symbol, []).append(bar)
    return data


@pytest.fixture(scope="module")
def config() -> AppConfig:
    return make_config(research)


@pytest.fixture(scope="module")
def data(config: AppConfig) -> dict[str, list[Bar]]:
    return market_data(config, days=14)


async def test_backtest_runs_the_real_pipeline_and_its_books_balance(
    config: AppConfig, data: dict[str, list[Bar]], tmp_path: Path
) -> None:
    result = await run_backtest(config, data, start=T0, journal_dir=tmp_path / "journal")
    book = result.books["paper"]
    assert result.bars > 5_000 and result.quotes == 4 * result.bars
    assert result.warmup_bars == 3 * 1500 and not result.warnings
    assert book.trades.trades >= 5, "the scenario is too quiet to prove anything"

    # No look-ahead: nothing fills on the bar that produced the signal.
    assert book.trades.avg_signal_to_fill_s >= 1.0
    for t in result.trades:
        assert t.opened_ts > T0 and t.closed_ts >= t.opened_ts

    # Accounting identity: what the equity curve says is what the trades and financing add up to.
    realized = sum((t.pnl for t in result.trades), Decimal(0))
    end_equity = Decimal(str(book.equity.end_equity))
    unrealized = end_equity - Decimal(100_000) - realized - Decimal(str(book.financing))
    if book.open_positions == 0:
        assert abs(unrealized) < Decimal("0.01")
    assert book.equity.start_equity == 100_000.0
    assert book.equity.max_drawdown_pct >= 0.0 and book.equity.trading_days >= 9

    # Per-strategy numbers add up to the book.
    assert sum(s.trades.trades for s in result.strategies.values()) == book.trades.trades
    assert sum(s.trades.net_pnl for s in result.strategies.values()) == pytest.approx(book.trades.net_pnl)
    assert all(s.entries_approved >= s.trades.trades for s in result.strategies.values())

    # The journal written during the run is a valid hash chain ending on the reported tip.
    assert verify_journal(tmp_path / "journal") == result.journal_records
    # A strategy with no edge may trip its own loss breaker; nothing else may have halted the run.
    assert all(key.startswith("breaker:strategy:") for key in result.halts), result.halts
    assert not {"UNPROTECTED_POSITION", "FLATTEN_FAILED", "POSITION_MISMATCH", "STRATEGY_FAULT"} & set(
        result.alerts
    )

    text = render_text(result)
    assert "BOOK paper" in text and "STRATEGY trend" in text and "Sharpe" in text
    files = write_report(result, tmp_path / "report")
    assert {p.name for p in files} == {"summary.json", "report.txt", "trades.csv", "equity_paper.csv"}
    saved = json.loads((tmp_path / "report" / "summary.json").read_text())
    assert saved["journal_hash"] == result.journal_hash
    assert len((tmp_path / "report" / "trades.csv").read_text().splitlines()) == len(result.trades) + 1
    dumps(summary(result))


async def test_backtest_is_deterministic(config: AppConfig, data: dict[str, list[Bar]]) -> None:
    first = await run_backtest(config, data, start=T0)
    second = await run_backtest(config, data, start=T0)
    assert first.journal_records == second.journal_records > 100
    assert first.journal_hash == second.journal_hash
    assert first.books["paper"].equity.end_equity == second.books["paper"].equity.end_equity

    # ... and it is the data, not luck: another market gives another history.
    other = await run_backtest(config, market_data(config, days=14, seed=12), start=T0)
    assert other.journal_hash != first.journal_hash


def test_backtest_is_deterministic_across_processes(tmp_path: Path) -> None:
    """Hash randomisation must not leak into decisions (set / dict ordering bugs show up here)."""
    script = tmp_path / "run.py"
    script.write_text(
        "import asyncio, sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from tests.helpers import T0, make_config\n"
        "from tests.test_backtest import market_data, research\n"
        "from tradesys.backtest.runner import run_backtest\n"
        "cfg = make_config(research)\n"
        "res = asyncio.run(run_backtest(cfg, market_data(cfg, days=6), start=T0))\n"
        "print(res.journal_hash, res.journal_records)\n"
    )
    root = str(Path(__file__).resolve().parent.parent)
    outputs = []
    for seed in ("1", "2"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        done = subprocess.run(
            [sys.executable, str(script), root],
            capture_output=True,
            text=True,
            env=env,
            timeout=120,
            check=False,
        )
        assert done.returncode == 0, done.stderr[-2000:]
        outputs.append(done.stdout.strip().splitlines()[-1])
    assert outputs[0] == outputs[1] and int(outputs[0].split()[1]) > 0


async def test_backtest_window_and_inputs_are_validated(
    config: AppConfig, data: dict[str, list[Bar]]
) -> None:
    with pytest.raises(ConfigError, match="no historical bars for: GBP_USD"):
        BacktestRunner(config, {k: v for k, v in data.items() if k != "GBP_USD"})
    with pytest.raises(ConfigError, match="window is empty"):
        BacktestRunner(config, data, start=T0, end=T0)
    h1 = [Bar("EUR_USD", config.data.timeframes[-1], T0, T0 + timedelta(hours=1), 1.1, 1.1, 1.1, 1.1)]
    with pytest.raises(ConfigError, match="closed M5 bars"):
        BacktestRunner(config, {**data, "EUR_USD": h1})

    short = BacktestRunner(config, data, start=T0 - 7 * DAY, end=T0 - 6 * DAY)
    result = await short.run()
    assert any("warm-up" in w for w in result.warnings)  # not enough history before the window: say so
    assert result.start == T0 - 7 * DAY and result.end == T0 - 6 * DAY
    assert all(T0 - 7 * DAY <= t.opened_ts <= T0 - 6 * DAY for t in result.trades)


async def test_guarded_stage_scales_a_backtest_unless_overridden(data: dict[str, list[Bar]]) -> None:
    def live_guarded(raw: dict[str, Any]) -> None:
        research(raw)
        # A real venue needs the venue's own feed to be a valid config.  Neither is contacted:
        # a backtest simulates every venue and replays the bars it is given.
        raw["books"] = {"live": {"venue": {"type": "oanda"}}}
        raw.setdefault("data", {})["feed"] = {"type": "oanda"}
        for strategy in raw["strategies"]:
            strategy.update(mode="live", stage="guarded")

    cfg = make_config(live_guarded)
    guarded = await run_backtest(cfg, data, start=T0, end=T0 + 6 * DAY)
    full = await run_backtest(cfg, data, start=T0, end=T0 + 6 * DAY, stage=RolloutStage.FULL)
    assert set(guarded.books) == {"live"}
    g = [abs(t.qty) for t in guarded.trades]
    f = [abs(t.qty) for t in full.trades]
    assert g and f and max(g) < max(f) / 5  # guarded trades at a tenth of the risk


# ---------------------------------------------------------------------------
# walk-forward
# ---------------------------------------------------------------------------


async def test_walk_forward_selects_on_training_data_and_scores_on_unseen_data(
    config: AppConfig, data: dict[str, list[Bar]]
) -> None:
    spec = WalkForwardSpec(
        train_days=5,
        test_days=3,
        min_trades=1,
        grid={"meanrev": {"entry_z": [1.6, 2.4]}},
        objective="expectancy_r",
    )
    notes: list[str] = []
    result = await walk_forward(config, data, spec, start=T0, progress=notes.append)
    assert len(result.folds) == 3 and result.runs == 3 * (2 + 1)
    for fold in result.folds:
        assert fold.train_end - fold.train_start == timedelta(days=5)
        assert (
            fold.test.start == fold.train_end and fold.test.end == fold.test_end
        )  # tested strictly after training
        selection = fold.selections["meanrev"]
        assert selection.candidates == 2
        if selection.score is not None:
            assert selection.params["entry_z"] in (1.6, 2.4)
    oos = result.out_of_sample["meanrev"]
    assert oos.trades == sum(f.test.strategies["meanrev"].trades.trades for f in result.folds)
    text = render_walk_forward(result)
    assert "out-of-sample" in text and "fold 3" in text and len(notes) == result.runs


def test_walk_forward_grid_is_validated_before_anything_runs(config: AppConfig) -> None:
    with pytest.raises(ConfigError, match="not an enabled strategy"):
        candidates(WalkForwardSpec(train_days=1, test_days=1, grid={"nope": {"x": [1]}}), config)
    with pytest.raises(ConfigError, match="invalid params"):
        candidates(WalkForwardSpec(train_days=1, test_days=1, grid={"meanrev": {"no_such": [1]}}), config)
    with pytest.raises(ConfigError, match="limit"):
        spec = WalkForwardSpec(
            train_days=1,
            test_days=1,
            max_candidates_per_strategy=3,
            grid={"meanrev": {"entry_z": [1, 2, 3, 4]}},
        )
        candidates(spec, config)
    grid = candidates(
        WalkForwardSpec(train_days=1, test_days=1, grid={"meanrev": {"entry_z": [1.5, 2.0]}}), config
    )
    assert grid == {"meanrev": [{"entry_z": 1.5}, {"entry_z": 2.0}]}


def test_walk_forward_spec_file(tmp_path: Path) -> None:
    path = tmp_path / "study.yaml"
    path.write_text("train_days: 20\ntest_days: 5\ngrid:\n  trend:\n    entry_channel: [20, 40]\n")
    spec = WalkForwardSpec.load(path)
    assert spec.grid == {"trend": {"entry_channel": [20, 40]}} and spec.objective == "expectancy_r"
    path.write_text("train_days: -1\ntest_days: 5\ngrid: {}\n")
    with pytest.raises(ConfigError):
        WalkForwardSpec.load(path)
    assert datetime(2026, 1, 1, tzinfo=UTC) < T0
