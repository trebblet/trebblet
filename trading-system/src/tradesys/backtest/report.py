"""Rendering and export of backtest results."""

from __future__ import annotations

import csv
from dataclasses import asdict
from pathlib import Path
from typing import Any

from tradesys.backtest.metrics import EquityStats, TradeStats
from tradesys.backtest.runner import BacktestResult
from tradesys.core.serde import dumps
from tradesys.core.timeutil import iso


def _num(value: float | None, digits: int = 2, suffix: str = "") -> str:
    return "n/a" if value is None else f"{value:,.{digits}f}{suffix}"


def _duration(seconds: float) -> str:
    if seconds >= 86_400:
        return f"{seconds / 86_400:.1f}d"
    if seconds >= 3_600:
        return f"{seconds / 3_600:.1f}h"
    return f"{seconds / 60:.0f}m"


def summary(result: BacktestResult) -> dict[str, Any]:
    """JSON-ready summary (equity curves and the trade list are exported separately)."""
    return {
        "policy_version": result.policy_version,
        "start": result.start,
        "end": result.end,
        "warmup_bars": result.warmup_bars,
        "bars": result.bars,
        "quotes": result.quotes,
        "runtime_s": round(result.runtime_s, 3),
        "journal_hash": result.journal_hash,
        "journal_records": result.journal_records,
        "books": {
            name: {
                "starting_cash": book.starting_cash,
                "equity": asdict(book.equity),
                "trades": asdict(book.trades),
                "financing": book.financing,
                "open_positions": book.open_positions,
            }
            for name, book in result.books.items()
        },
        "strategies": {
            sid: {
                "book": s.book,
                "trades": asdict(s.trades),
                "realized_drawdown": s.realized_drawdown,
                "entries_approved": s.entries_approved,
                "entries_rejected": s.entries_rejected,
                "reject_codes": dict(s.reject_codes),
                "health": s.health,
            }
            for sid, s in result.strategies.items()
        },
        "counters": dict(result.counters),
        "data_rejects": dict(result.data_rejects),
        "halts_at_end": list(result.halts),
        "alerts": dict(result.alerts),
        "warnings": list(result.warnings),
    }


def _equity_lines(eq: EquityStats) -> list[str]:
    return [
        f"  net pnl            {_num(eq.net_pnl)}  ({_num(eq.return_pct, 2, ' %')})",
        f"  CAGR               {_num(eq.cagr_pct, 2, ' %')}",
        f"  Sharpe / Sortino   {_num(eq.sharpe)} / {_num(eq.sortino)}",
        f"  Calmar             {_num(eq.calmar)}",
        f"  max drawdown       {_num(eq.max_drawdown_pct, 2, ' %')}  ({_num(eq.max_drawdown)})",
        f"  max time underwater {_duration(eq.max_time_underwater_s)}",
        f"  volatility (ann.)  {_num(eq.volatility_pct, 2, ' %')}   over {eq.trading_days} trading days",
    ]


def _trade_lines(tr: TradeStats) -> list[str]:
    if tr.trades == 0:
        return ["  no closed trades"]
    return [
        f"  trades             {tr.trades}  (win rate {tr.win_rate * 100:.1f} %)",
        f"  profit factor      {_num(tr.profit_factor)}",
        f"  expectancy         {_num(tr.expectancy)} per trade  ({tr.expectancy_r:+.3f} R)",
        f"  avg win / loss     {_num(tr.avg_win)} / {_num(tr.avg_loss)}  (payoff {_num(tr.payoff_ratio)})",
        f"  largest win / loss {_num(tr.largest_win)} / {_num(tr.largest_loss)}",
        f"  max losing streak  {tr.max_consecutive_losses}",
        f"  avg hold           {_duration(tr.avg_hold_s)}",
        f"  commission         {_num(tr.fees)}   avg entry slippage {tr.avg_slippage_pips:.2f} pips",
    ]


def render_text(result: BacktestResult) -> str:
    lines = [
        f"Backtest {iso(result.start)} -> {iso(result.end)}",
        f"policy {result.policy_version}; {result.bars} bars, {result.quotes} quotes, "
        f"{result.warmup_bars} warm-up bars; {result.runtime_s:.1f}s",
        f"journal {result.journal_records} records, chain tip {result.journal_hash[:16]}",
        "",
    ]
    for name, book in result.books.items():
        lines.append(f"BOOK {name}  (start {_num(book.starting_cash)}, end {_num(book.equity.end_equity)})")
        lines.extend(_equity_lines(book.equity))
        lines.extend(_trade_lines(book.trades))
        lines.append(
            f"  financing          {_num(book.financing)}   open positions at end: {book.open_positions}"
        )
        lines.append("")
    for sid, strat in result.strategies.items():
        lines.append(f"STRATEGY {sid}  [{strat.book}]  health at end: {strat.health}")
        lines.extend(_trade_lines(strat.trades))
        rejects = ", ".join(f"{code} {n}" for code, n in strat.reject_codes.items()) or "none"
        lines.append(
            f"  entries            {strat.entries_approved} approved, {strat.entries_rejected} rejected"
        )
        lines.append(f"  reject reasons     {rejects}")
        lines.append(f"  realised drawdown  {_num(strat.realized_drawdown)}")
        lines.append("")
    if result.halts:
        lines.append("halts active at the end: " + ", ".join(result.halts))
    for warning in result.warnings:
        lines.append(f"WARNING: {warning}")
    return "\n".join(lines).rstrip() + "\n"


def write_report(result: BacktestResult, directory: Path) -> list[Path]:
    """Write summary.json, report.txt, trades.csv and one equity CSV per book."""
    directory.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    path = directory / "summary.json"
    path.write_text(dumps(summary(result), indent=2) + "\n", encoding="utf-8")
    written.append(path)

    path = directory / "report.txt"
    path.write_text(render_text(result), encoding="utf-8")
    written.append(path)

    path = directory / "trades.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "closed_ts",
                "opened_ts",
                "book",
                "strategy_id",
                "symbol",
                "side",
                "qty",
                "entry_price",
                "exit_price",
                "pnl",
                "fees",
                "r_multiple",
                "slippage_pips",
                "exit_reason",
            ]
        )
        for t in sorted(result.trades, key=lambda t: (t.closed_ts, t.trade_id)):
            writer.writerow(
                [
                    iso(t.closed_ts),
                    iso(t.opened_ts),
                    t.book,
                    t.strategy_id,
                    t.symbol,
                    t.side.value,
                    format(t.qty, "f"),
                    format(t.entry_price, "f"),
                    format(t.exit_price, "f"),
                    format(t.pnl, "f"),
                    format(t.fees, "f"),
                    f"{t.r_multiple:.4f}",
                    f"{t.slippage_pips:.3f}",
                    t.exit_reason,
                ]
            )
    written.append(path)

    for name, book in result.books.items():
        path = directory / f"equity_{name}.csv"
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["ts", "equity"])
            for ts, equity in book.curve:
                writer.writerow([iso(ts), format(equity, "f")])
        written.append(path)
    return written
