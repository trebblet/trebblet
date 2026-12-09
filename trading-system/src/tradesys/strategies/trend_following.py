"""Trend-following: Donchian breakout in the direction of the EMA trend.

Enters when a closed bar breaks the prior ``entry_channel`` high/low while the
fast EMA agrees with the slow EMA, risks ``stop_atr_mult`` ATRs, and lets the
winner run behind a chandelier stop that only ever tightens.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self

from pydantic import Field, model_validator

from tradesys.core.types import Bar, MarketEvent, Regime, RegimeState, Side, TradeIntent
from tradesys.indicators.core import ATR, EMA, Donchian
from tradesys.strategies.base import Strategy, StrategyContext, StrategyParams, bars_since
from tradesys.strategies.registry import register


class TrendFollowingParams(StrategyParams):
    entry_channel: int = Field(default=40, ge=5)
    exit_channel: int = Field(default=20, ge=3)
    ema_fast: int = Field(default=20, ge=2)
    ema_slow: int = Field(default=60, ge=3)
    atr_period: int = Field(default=14, ge=2)
    stop_atr_mult: float = Field(default=2.5, gt=0.0)
    trail_atr_mult: float = Field(default=3.0, gt=0.0)
    #: Minimum improvement, in ATRs, before the trailing stop is re-issued.
    trail_step_atr: float = Field(default=0.25, ge=0.0)

    @model_validator(mode="after")
    def _v(self) -> Self:
        if self.ema_fast >= self.ema_slow:
            raise ValueError("ema_fast must be shorter than ema_slow")
        if self.exit_channel > self.entry_channel:
            raise ValueError("exit_channel must not exceed entry_channel")
        return self


@dataclass(slots=True)
class _State:
    entry_ch: Donchian
    exit_ch: Donchian
    fast: EMA
    slow: EMA
    atr: ATR


@register
class TrendFollowingStrategy(Strategy):
    type_name = "trend_following"
    Params = TrendFollowingParams
    default_allowed_regimes = frozenset({Regime.TREND_HIGH_VOL, Regime.TREND_LOW_VOL})

    params: TrendFollowingParams

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._states: dict[str, _State] = {}

    def warmup_bars(self) -> int:
        p = self.params
        return max(p.entry_channel + 1, 3 * p.ema_slow, 3 * p.atr_period) + 5

    def _state(self, symbol: str) -> _State:
        state = self._states.get(symbol)
        if state is None:
            p = self.params
            state = self._states[symbol] = _State(
                Donchian(p.entry_channel),
                Donchian(p.exit_channel),
                EMA(p.ema_fast),
                EMA(p.ema_slow),
                ATR(p.atr_period),
            )
        return state

    def reset(self) -> None:
        super().reset()
        self._states.clear()

    @staticmethod
    def _advance(st: _State, bar: Bar) -> tuple[float | None, float | None, float | None]:
        st.entry_ch.update(bar)
        st.exit_ch.update(bar)
        return st.fast.update(bar.close), st.slow.update(bar.close), st.atr.update(bar)

    def prime(self, bar: Bar) -> None:
        self._advance(self._state(bar.symbol), bar)

    def on_bar(
        self, event: MarketEvent, bar: Bar, regime: RegimeState, ctx: StrategyContext
    ) -> list[TradeIntent]:
        st = self._state(bar.symbol)
        fast, slow, atr = self._advance(st, bar)
        upper, lower = st.entry_ch.upper, st.entry_ch.lower
        exit_upper, exit_lower = st.exit_ch.upper, st.exit_ch.lower
        if (
            fast is None
            or slow is None
            or atr is None
            or atr <= 0.0
            or upper is None
            or lower is None
            or exit_upper is None
            or exit_lower is None
        ):
            return []
        p = self.params
        pos = ctx.position
        meta = {"atr": atr, "ema_fast": fast, "ema_slow": slow, "adx": regime.adx or 0.0}

        if pos is None or pos.qty == 0:
            if not self.may_enter(regime, ctx):
                return []
            if bar.close > upper and fast > slow and regime.trend_direction >= 0:
                stop = bar.close - p.stop_atr_mult * atr
                return [
                    self.entry(
                        event, bar, Side.BUY, stop_loss=stop, reason="breakout above channel", meta=meta
                    )
                ]
            if bar.close < lower and fast < slow and regime.trend_direction <= 0:
                stop = bar.close + p.stop_atr_mult * atr
                return [
                    self.entry(
                        event, bar, Side.SELL, stop_loss=stop, reason="breakout below channel", meta=meta
                    )
                ]
            return []

        held = bars_since(ctx, pos.opened_ts)
        if pos.is_long:
            if bar.close < exit_lower:
                return [self.exit(event, bar, pos, "close below exit channel")]
            if fast < slow:
                return [self.exit(event, bar, pos, "ema trend turned down")]
            best = max((b.close for b in held), default=bar.close)
            new_stop = best - p.trail_atr_mult * atr
            if new_stop < bar.close and (
                pos.stop_loss is None or new_stop >= pos.stop_loss + p.trail_step_atr * atr
            ):
                return [
                    self.modify_protection(event, bar, pos, stop_loss=new_stop, reason="chandelier trail")
                ]
        else:
            if bar.close > exit_upper:
                return [self.exit(event, bar, pos, "close above exit channel")]
            if fast > slow:
                return [self.exit(event, bar, pos, "ema trend turned up")]
            best = min((b.close for b in held), default=bar.close)
            new_stop = best + p.trail_atr_mult * atr
            if new_stop > bar.close and (
                pos.stop_loss is None or new_stop <= pos.stop_loss - p.trail_step_atr * atr
            ):
                return [
                    self.modify_protection(event, bar, pos, stop_loss=new_stop, reason="chandelier trail")
                ]
        return []
