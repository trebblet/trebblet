"""Performance metrics computed from an equity curve and closed trades.

Conventions
-----------
* Returns are simple daily returns of the equity curve sampled at the end of
  each trading day; the risk-free rate is taken as zero.
* Sharpe and Sortino are annualised with 252 trading days.
* Calmar is CAGR divided by the maximum drawdown (both as fractions).
* Drawdown and time under water use the full-resolution curve, so intraday
  excursions count.
* Trade PnL is net of commission; financing is part of the equity curve but
  not attributed to individual trades.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from tradesys.core.types import ClosedTrade

TRADING_DAYS = 252
EquityPoint = tuple[datetime, Decimal]


@dataclass(frozen=True, slots=True)
class TradeStats:
    trades: int = 0
    wins: int = 0
    losses: int = 0
    win_rate: float = 0.0
    net_pnl: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    #: Gross profit / gross loss; None when there are no losing trades.
    profit_factor: float | None = None
    #: Mean net PnL per trade, account currency.
    expectancy: float = 0.0
    #: Mean R-multiple per trade (PnL relative to the initial risk).
    expectancy_r: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    payoff_ratio: float | None = None
    largest_win: float = 0.0
    largest_loss: float = 0.0
    max_consecutive_losses: int = 0
    avg_hold_s: float = 0.0
    fees: float = 0.0
    avg_slippage_pips: float = 0.0
    avg_signal_to_fill_s: float = 0.0


@dataclass(frozen=True, slots=True)
class EquityStats:
    start: datetime | None = None
    end: datetime | None = None
    start_equity: float = 0.0
    end_equity: float = 0.0
    net_pnl: float = 0.0
    return_pct: float = 0.0
    cagr_pct: float = 0.0
    volatility_pct: float = 0.0
    sharpe: float | None = None
    sortino: float | None = None
    calmar: float | None = None
    max_drawdown_pct: float = 0.0
    max_drawdown: float = 0.0
    max_time_underwater_s: float = 0.0
    trading_days: int = 0
    best_day_pct: float = 0.0
    worst_day_pct: float = 0.0


def trade_stats(trades: Sequence[ClosedTrade]) -> TradeStats:
    if not trades:
        return TradeStats()
    ordered = sorted(trades, key=lambda t: (t.closed_ts, t.trade_id))
    pnls = [float(t.pnl) for t in ordered]
    wins = [p for p in pnls if p > 0.0]
    losses = [p for p in pnls if p <= 0.0]
    gross_profit = math.fsum(wins)
    gross_loss = -math.fsum(losses)
    streak = worst = 0
    for pnl in pnls:
        streak = streak + 1 if pnl <= 0.0 else 0
        worst = max(worst, streak)
    avg_win = gross_profit / len(wins) if wins else 0.0
    avg_loss = -gross_loss / len(losses) if losses else 0.0
    return TradeStats(
        trades=len(pnls),
        wins=len(wins),
        losses=len(losses),
        win_rate=len(wins) / len(pnls),
        net_pnl=math.fsum(pnls),
        gross_profit=gross_profit,
        gross_loss=gross_loss,
        profit_factor=gross_profit / gross_loss if gross_loss > 0.0 else None,
        expectancy=math.fsum(pnls) / len(pnls),
        expectancy_r=math.fsum(t.r_multiple for t in ordered) / len(ordered),
        avg_win=avg_win,
        avg_loss=avg_loss,
        payoff_ratio=avg_win / -avg_loss if avg_loss < 0.0 else None,
        largest_win=max(pnls),
        largest_loss=min(pnls),
        max_consecutive_losses=worst,
        avg_hold_s=math.fsum((t.closed_ts - t.opened_ts).total_seconds() for t in ordered) / len(ordered),
        fees=math.fsum(float(t.fees) for t in ordered),
        avg_slippage_pips=math.fsum(t.slippage_pips for t in ordered) / len(ordered),
        avg_signal_to_fill_s=math.fsum(t.signal_to_fill_s for t in ordered) / len(ordered),
    )


def drawdown(curve: Sequence[tuple[datetime, float]]) -> tuple[float, float, float]:
    """(max drawdown as a fraction of the peak, in currency, longest time under water in seconds).

    Time under water runs from the last sample at a peak to the first sample that is back at or
    above it - or to the end of the curve when the peak was never recovered.  A curve that never
    falls below its running peak has spent no time under water.
    """
    peak = -math.inf
    peak_ts: datetime | None = None
    last_ts: datetime | None = None
    under = False
    worst_frac = worst_abs = longest = 0.0
    for ts, equity in curve:
        last_ts = ts
        if equity >= peak:
            if under and peak_ts is not None:
                longest = max(longest, (ts - peak_ts).total_seconds())
            peak, peak_ts, under = equity, ts, False
            continue
        under = True
        loss = peak - equity
        worst_abs = max(worst_abs, loss)
        if peak > 0.0:
            worst_frac = max(worst_frac, loss / peak)
    if under and peak_ts is not None and last_ts is not None:
        # Still under water at the end: the clock keeps running until the last sample.
        longest = max(longest, (last_ts - peak_ts).total_seconds())
    return worst_frac, worst_abs, longest


def daily_closes(
    curve: Sequence[tuple[datetime, float]], trading_day: Callable[[datetime], date]
) -> list[tuple[date, float]]:
    """Last equity of each trading day, in order."""
    out: list[tuple[date, float]] = []
    for ts, equity in curve:
        day = trading_day(ts)
        if out and out[-1][0] == day:
            out[-1] = (day, equity)
        else:
            out.append((day, equity))
    return out


def equity_stats(
    curve: Sequence[EquityPoint],
    trading_day: Callable[[datetime], date],
    start_equity: Decimal | float | None = None,
) -> EquityStats:
    """Risk-adjusted statistics of one equity curve.

    ``start_equity`` is the capital before the first sample (defaults to the first sample).
    """
    if not curve:
        return EquityStats()
    points = [(ts, float(eq)) for ts, eq in curve]
    first = float(start_equity) if start_equity is not None else points[0][1]
    last = points[-1][1]
    start, end = points[0][0], points[-1][0]
    days = max((end - start).total_seconds() / 86_400.0, 0.0)

    closes = daily_closes(points, trading_day)
    returns: list[float] = []
    previous = first
    for _day, close in closes:
        if previous > 0.0:
            returns.append(close / previous - 1.0)
        previous = close

    sharpe = sortino = None
    volatility = 0.0
    if len(returns) >= 2:
        mean = statistics.fmean(returns)
        stdev = statistics.stdev(returns)
        volatility = stdev * math.sqrt(TRADING_DAYS)
        if stdev > 0.0:
            sharpe = mean / stdev * math.sqrt(TRADING_DAYS)
        downside = math.sqrt(math.fsum(min(r, 0.0) ** 2 for r in returns) / len(returns))
        if downside > 0.0:
            sortino = mean / downside * math.sqrt(TRADING_DAYS)

    total_return = last / first - 1.0 if first > 0.0 else 0.0
    cagr = 0.0
    if days >= 1.0 and first > 0.0 and last > 0.0:
        cagr = (last / first) ** (365.25 / days) - 1.0
    dd_frac, dd_abs, underwater = drawdown([(start, first), *points])
    return EquityStats(
        start=start,
        end=end,
        start_equity=first,
        end_equity=last,
        net_pnl=last - first,
        return_pct=total_return * 100.0,
        cagr_pct=cagr * 100.0,
        volatility_pct=volatility * 100.0,
        sharpe=sharpe,
        sortino=sortino,
        calmar=cagr / dd_frac if dd_frac > 0.0 else None,
        max_drawdown_pct=dd_frac * 100.0,
        max_drawdown=dd_abs,
        max_time_underwater_s=underwater,
        trading_days=len(closes),
        best_day_pct=max(returns, default=0.0) * 100.0,
        worst_day_pct=min(returns, default=0.0) * 100.0,
    )


def realized_curve(trades: Sequence[ClosedTrade], start_equity: float) -> list[tuple[datetime, float]]:
    """Step curve of ``start_equity`` plus cumulative realised trade PnL."""
    equity = start_equity
    out: list[tuple[datetime, float]] = []
    for trade in sorted(trades, key=lambda t: (t.closed_ts, t.trade_id)):
        equity += float(trade.pnl)
        out.append((trade.closed_ts, equity))
    return out
