"""Deterministic synthetic market generator.

It exists to exercise the machinery (tests, demos, the simulated live feed), not
to resemble any market well enough to judge a strategy: results on synthetic
data say nothing about profitability.

Model: each symbol follows a regime-switching log-price (trend up, trend down,
mean-reverting range, noisy chop) with session-dependent volatility, plus a
shared USD factor that makes USD pairs co-move, plus weekend gaps.
"""

from __future__ import annotations

import math
import random
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta

from tradesys.core.instruments import Instrument
from tradesys.core.timeutil import from_ms, to_ms
from tradesys.core.types import Bar, Quote, Timeframe
from tradesys.data.sessions import TradingCalendar

_SECONDS_PER_YEAR = 365.25 * 86_400
_REGIMES = ("trend_up", "trend_down", "range", "chop")
#: Drift per bar in a trending regime, in units of the bar's volatility.  Deliberately
#: mild: the generator exists to exercise the plumbing, not to hand strategies an edge.
_TREND_DRIFT = 0.08


@dataclass(frozen=True, slots=True)
class SymbolModel:
    start_price: float
    #: Annualised volatility of the idiosyncratic component.
    annual_vol: float = 0.08
    #: Loading on the shared USD factor (+1 for XXX_USD, -1 for USD_XXX).
    usd_beta: float = 1.0

    @staticmethod
    def default_for(inst: Instrument) -> SymbolModel:
        defaults = {
            "EUR_USD": SymbolModel(1.0850, 0.07, 1.0),
            "GBP_USD": SymbolModel(1.2700, 0.085, 1.0),
            "AUD_USD": SymbolModel(0.6600, 0.10, 1.0),
            "NZD_USD": SymbolModel(0.6100, 0.105, 1.0),
            "USD_JPY": SymbolModel(151.00, 0.095, -1.0),
            "USD_CHF": SymbolModel(0.8800, 0.075, -1.0),
            "USD_CAD": SymbolModel(1.3600, 0.065, -0.8),
            "XAU_USD": SymbolModel(2350.0, 0.15, 0.6),
        }
        if inst.symbol in defaults:
            return defaults[inst.symbol]
        beta = 1.0 if inst.quote_ccy == "USD" else (-1.0 if inst.base_ccy == "USD" else 0.0)
        return SymbolModel(1.0, 0.09, beta)


@dataclass(slots=True)
class _State:
    log_price: float
    regime: str
    bars_left: int
    anchor: float


def _session_vol_mult(ts: datetime) -> float:
    hour = ts.hour + ts.minute / 60.0
    if 12.0 <= hour < 16.0:  # London / New York overlap
        return 1.5
    if 7.0 <= hour < 12.0:
        return 1.2
    if 16.0 <= hour < 20.0:
        return 0.9
    if 20.0 <= hour < 23.0:  # around the rollover
        return 0.5
    return 0.65  # Asia


class SyntheticMarket:
    def __init__(
        self,
        instruments: Mapping[str, Instrument],
        timeframe: Timeframe,
        calendar: TradingCalendar,
        seed: int = 7,
        models: Mapping[str, SymbolModel] | None = None,
        usd_factor_vol: float = 0.05,
        mean_regime_bars: int = 240,
    ) -> None:
        self._instruments = {s: instruments[s] for s in sorted(instruments)}
        self._tf = timeframe
        self._calendar = calendar
        self._rng = random.Random(seed)
        self._models = {
            s: (models or {}).get(s) or SymbolModel.default_for(inst) for s, inst in self._instruments.items()
        }
        self._usd_vol = usd_factor_vol
        self._mean_regime_bars = max(mean_regime_bars, 2)
        self._dt = timeframe.seconds / _SECONDS_PER_YEAR
        self._state = {
            s: _State(math.log(m.start_price), "range", 0, math.log(m.start_price))
            for s, m in self._models.items()
        }
        self._was_open = True

    def _new_regime(self, state: _State) -> None:
        state.regime = self._rng.choices(_REGIMES, weights=(0.22, 0.22, 0.38, 0.18))[0]
        state.bars_left = max(8, int(self._rng.expovariate(1.0 / self._mean_regime_bars)))
        state.anchor = state.log_price

    def _step_return(self, symbol: str, usd_shock: float, vol_mult: float) -> float:
        model = self._models[symbol]
        state = self._state[symbol]
        if state.bars_left <= 0:
            self._new_regime(state)
        state.bars_left -= 1
        sigma = model.annual_vol * math.sqrt(self._dt) * vol_mult
        noise = self._rng.gauss(0.0, 1.0)
        if state.regime == "trend_up":
            drift, vol = _TREND_DRIFT * sigma, 0.9 * sigma
        elif state.regime == "trend_down":
            drift, vol = -_TREND_DRIFT * sigma, 0.9 * sigma
        elif state.regime == "range":
            drift, vol = -0.06 * (state.log_price - state.anchor), 0.9 * sigma
        else:  # chop: no drift, fat noise
            drift, vol = 0.0, 1.5 * sigma
        return drift + vol * noise + model.usd_beta * usd_shock

    def bars(self, start: datetime, end: datetime) -> Iterator[Bar]:
        """Closed bars with ``start <= open_ts < end``, ordered by time then symbol."""
        span = timedelta(seconds=self._tf.seconds)
        step_ms = self._tf.seconds * 1000
        cursor = from_ms(-(-to_ms(start) // step_ms) * step_ms)
        sub_steps = 4
        while cursor < end:
            if not self._calendar.is_market_open(cursor):
                self._was_open = False
                cursor += span
                continue
            vol_mult = _session_vol_mult(cursor)
            gap_mult = 1.0
            if not self._was_open:
                gap_mult = 3.0  # weekend / holiday reopening gap
                self._was_open = True
            usd_sigma = self._usd_vol * math.sqrt(self._dt) * vol_mult
            usd_shock = self._rng.gauss(0.0, usd_sigma)
            for symbol, inst in self._instruments.items():
                state = self._state[symbol]
                if gap_mult > 1.0:
                    model = self._models[symbol]
                    state.log_price += self._rng.gauss(0.0, model.annual_vol * math.sqrt(self._dt) * gap_mult)
                total = self._step_return(symbol, usd_shock, vol_mult)
                # Split the bar's return over sub-steps to obtain a plausible high/low.
                weights = [self._rng.random() + 0.25 for _ in range(sub_steps)]
                norm = sum(weights)
                wiggle = abs(total) * 0.6 + self._models[symbol].annual_vol * math.sqrt(self._dt) * 0.35
                path = [state.log_price]
                level = state.log_price
                for i, w in enumerate(weights):
                    level += total * w / norm
                    bump = self._rng.gauss(0.0, wiggle) if i < sub_steps - 1 else 0.0
                    path.append(level + bump)
                open_p = math.exp(path[0])
                close_p = math.exp(state.log_price + total)
                high_p = max(math.exp(max(path)), open_p, close_p)
                low_p = min(math.exp(min(path)), open_p, close_p)
                state.log_price += total
                digits = inst.price_precision
                o, h, low, c = (round(v, digits) for v in (open_p, high_p, low_p, close_p))
                yield Bar(
                    symbol=symbol,
                    timeframe=self._tf,
                    open_ts=cursor,
                    close_ts=cursor + span,
                    open=o,
                    high=max(h, o, c),
                    low=min(low, o, c),
                    close=c,
                    volume=float(self._rng.randint(50, 900)),
                    is_closed=True,
                )
            cursor += span


def quote_from_mid(symbol: str, ts: datetime, mid: float, spread: float, digits: int) -> Quote:
    """Symmetric bid/ask around a mid price, rounded to the instrument precision."""
    half = spread / 2.0
    bid = round(mid - half, digits)
    ask = round(mid + half, digits)
    if ask <= bid:
        ask = round(bid + 10.0**-digits, digits)
    return Quote(symbol=symbol, ts=ts, bid=bid, ask=ask)
