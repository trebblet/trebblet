from __future__ import annotations

import itertools
import math
import random
import statistics
from datetime import timedelta

import pytest

from tests.helpers import T0, bar
from tradesys.core.types import Bar
from tradesys.indicators.core import (
    ADX,
    ATR,
    EMA,
    RSI,
    SMA,
    Donchian,
    RealizedVol,
    RollingCorrelation,
    RollingPercentRank,
    RollingStd,
)


def _random_bars(n: int, seed: int = 3) -> list[Bar]:
    rng = random.Random(seed)
    price = 1.10
    bars: list[Bar] = []
    for i in range(n):
        o = price
        c = o * math.exp(rng.gauss(0, 0.001))
        h = max(o, c) * (1 + abs(rng.gauss(0, 0.0004)))
        low = min(o, c) * (1 - abs(rng.gauss(0, 0.0004)))
        bars.append(bar(close_ts=T0 + timedelta(minutes=5 * i), o=o, h=h, low=low, c=c))
        price = c
    return bars


def _wilder(values: list[float], period: int) -> list[float | None]:
    out: list[float | None] = []
    current: float | None = None
    for i, v in enumerate(values):
        if i + 1 < period:
            out.append(None)
        elif i + 1 == period:
            current = sum(values[:period]) / period
            out.append(current)
        else:
            assert current is not None
            current = (current * (period - 1) + v) / period
            out.append(current)
    return out


def test_sma_and_ema_match_reference() -> None:
    values = [float(i % 7) + 0.5 * i for i in range(40)]
    sma, ema = SMA(5), EMA(5)
    ref: float | None = None
    for i, v in enumerate(values):
        got = sma.update(v)
        if i >= 4:
            assert got == pytest.approx(sum(values[i - 4 : i + 1]) / 5)
        else:
            assert got is None and not sma.ready
        got_ema = ema.update(v)
        if i == 4:
            ref = sum(values[:5]) / 5
        elif i > 4:
            assert ref is not None
            ref = ref + (2 / 6) * (v - ref)
        assert got_ema == (pytest.approx(ref) if ref is not None else None)


def test_atr_matches_wilder_reference() -> None:
    bars = _random_bars(80)
    trs = []
    prev_close: float | None = None
    for b in bars:
        tr = (
            b.high - b.low
            if prev_close is None
            else max(b.high - b.low, abs(b.high - prev_close), abs(b.low - prev_close))
        )
        trs.append(tr)
        prev_close = b.close
    expected = _wilder(trs, 14)
    atr = ATR(14)
    for b, want in zip(bars, expected, strict=True):
        got = atr.update(b)
        assert got == (pytest.approx(want) if want is not None else None)


def test_adx_matches_textbook_reference_and_direction() -> None:
    bars = _random_bars(150, seed=11)
    period = 14
    trs: list[float] = []
    pdms: list[float] = []
    mdms: list[float] = []
    for prev, cur in itertools.pairwise(bars):
        up, down = cur.high - prev.high, prev.low - cur.low
        pdms.append(up if up > down and up > 0 else 0.0)
        mdms.append(down if down > up and down > 0 else 0.0)
        trs.append(max(cur.high - cur.low, abs(cur.high - prev.close), abs(cur.low - prev.close)))
    s_tr, s_p, s_m = _wilder(trs, period), _wilder(pdms, period), _wilder(mdms, period)
    dxs: list[float] = []
    for tr, p, m in zip(s_tr, s_p, s_m, strict=True):
        if tr is None or p is None or m is None:
            continue
        pdi, mdi = 100 * p / tr, 100 * m / tr
        dxs.append(100 * abs(pdi - mdi) / (pdi + mdi) if pdi + mdi > 0 else 0.0)
    expected = [v for v in _wilder(dxs, period) if v is not None]

    adx = ADX(period)
    got = [v for v in (adx.update(b) for b in bars) if v is not None]
    assert len(got) == len(expected) > 50
    assert got == pytest.approx(expected)
    assert all(0.0 <= v <= 100.0 for v in got)

    rising = ADX(5)
    for i in range(40):
        level = 1.0 + 0.01 * i
        rising.update(
            bar(
                close_ts=T0 + timedelta(minutes=5 * i),
                o=level,
                h=level + 0.012,
                low=level - 0.002,
                c=level + 0.01,
            )
        )
    assert rising.direction == 1 and rising.value is not None and rising.value > 60


def test_rsi_extremes_and_reference() -> None:
    up = RSI(14)
    for i in range(40):
        up.update(100.0 + i)
    assert up.value == 100.0
    flat = RSI(14)
    for _ in range(40):
        flat.update(100.0)
    assert flat.value == 50.0

    closes = [b.close for b in _random_bars(120, seed=5)]
    changes = [b - a for a, b in itertools.pairwise(closes)]
    gains = _wilder([max(c, 0.0) for c in changes], 14)
    losses = _wilder([max(-c, 0.0) for c in changes], 14)
    rsi = RSI(14)
    rsi.update(closes[0])
    for close, g, loss in zip(closes[1:], gains, losses, strict=True):
        got = rsi.update(close)
        if g is None or loss is None:
            assert got is None
        else:
            assert got == pytest.approx(100 - 100 / (1 + g / loss))


def test_rolling_std_matches_statistics_over_many_updates() -> None:
    rng = random.Random(1)
    values = [rng.gauss(100, 2) for _ in range(500)]
    roll = RollingStd(20)
    for i, v in enumerate(values):
        roll.update(v)
        if i >= 19:
            window = values[i - 19 : i + 1]
            assert roll.mean == pytest.approx(statistics.fmean(window))
            assert roll.std == pytest.approx(statistics.pstdev(window), rel=1e-9)
    z = roll.zscore(values[-1])
    assert z == pytest.approx((values[-1] - statistics.fmean(values[-20:])) / statistics.pstdev(values[-20:]))


def test_rolling_std_zscore_is_none_for_constant_series() -> None:
    roll = RollingStd(5)
    for _ in range(10):
        roll.update(1.0)
    assert roll.std == 0.0 and roll.zscore(1.0) is None


def test_donchian_excludes_the_current_bar() -> None:
    ch = Donchian(3)
    highs = [1.0, 2.0, 3.0, 10.0, 1.5]
    seen: list[float | None] = []
    for i, h in enumerate(highs):
        ch.update(bar(close_ts=T0 + timedelta(minutes=5 * i), o=h - 0.5, h=h, low=h - 1.0, c=h - 0.2))
        seen.append(ch.upper)
    # The channel reported with bar i is built from the 3 bars *before* it.
    assert seen == [None, None, None, 3.0, 10.0]
    assert ch.lower == 1.0


def test_percent_rank() -> None:
    rank = RollingPercentRank(5, min_obs=3)
    assert rank.update(1.0) is None and rank.update(2.0) is None
    assert rank.update(3.0) == 1.0
    assert rank.update(0.5) == pytest.approx(0.25)
    for v in (9.0, 9.0, 9.0, 9.0, 9.0):
        rank.update(v)
    assert rank.value == 1.0
    assert rank.update(1.0) == pytest.approx(0.2)


def test_realized_vol_annualises_log_return_std() -> None:
    closes = [b.close for b in _random_bars(200, seed=8)]
    rv = RealizedVol(50, bars_per_year=1000.0)
    for c in closes:
        rv.update(c)
    rets = [math.log(b / a) for a, b in itertools.pairwise(closes)][-50:]
    assert rv.value == pytest.approx(statistics.pstdev(rets) * math.sqrt(1000.0), rel=1e-9)


def test_rolling_correlation() -> None:
    corr = RollingCorrelation(50, min_obs=10)
    rng = random.Random(2)
    for _ in range(9):
        corr.update(rng.random(), rng.random())
    assert corr.value is None
    pos = RollingCorrelation(50, min_obs=10)
    neg = RollingCorrelation(50, min_obs=10)
    flat = RollingCorrelation(50, min_obs=10)
    for _ in range(60):
        x = rng.gauss(0, 1)
        pos.update(x, 2 * x + 0.001 * rng.gauss(0, 1))
        neg.update(x, -x)
        flat.update(x, 5.0)
    assert pos.value == pytest.approx(1.0, abs=1e-3)
    assert neg.value == pytest.approx(-1.0)
    assert flat.value is None
