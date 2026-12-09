"""Mean reversion: fade statistically stretched closes inside a range regime.

Buys when the close sits ``entry_z`` standard deviations below its rolling mean
with RSI oversold (and the mirror image for shorts), targets the mean, and gets
out on a time stop or when the regime turns into a trend against the position.
It is deliberately the opposite personality of the trend-following strategy:
the two are allowed in disjoint regimes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import Field

from tradesys.core.types import Bar, MarketEvent, OrderType, Regime, RegimeState, Side, TradeIntent
from tradesys.indicators.core import ATR, RSI, RollingStd
from tradesys.strategies.base import Strategy, StrategyContext, StrategyParams, bars_since
from tradesys.strategies.registry import register

_TRENDS = (Regime.TREND_HIGH_VOL, Regime.TREND_LOW_VOL)


class MeanReversionParams(StrategyParams):
    lookback: int = Field(default=40, ge=10)
    entry_z: float = Field(default=2.0, gt=0.0)
    exit_z: float = Field(default=0.25, ge=0.0)
    rsi_period: int = Field(default=14, ge=2)
    rsi_oversold: float = Field(default=30.0, gt=0.0, lt=50.0)
    rsi_overbought: float = Field(default=70.0, gt=50.0, lt=100.0)
    atr_period: int = Field(default=14, ge=2)
    stop_atr_mult: float = Field(default=2.0, gt=0.0)
    #: Skip the trade when the mean is closer than this many ATRs.
    min_reward_atr: float = Field(default=0.5, ge=0.0)
    max_hold_bars: int = Field(default=48, ge=1)
    entry_order: Literal["market", "limit"] = "market"
    #: Lifetime of a resting limit entry, in bars of the strategy timeframe.
    limit_ttl_bars: int = Field(default=2, ge=1)


@dataclass(slots=True)
class _State:
    band: RollingStd
    rsi: RSI
    atr: ATR


@register
class MeanReversionStrategy(Strategy):
    type_name = "mean_reversion"
    Params = MeanReversionParams
    default_allowed_regimes = frozenset({Regime.RANGE_BOUND})

    params: MeanReversionParams

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._states: dict[str, _State] = {}

    def warmup_bars(self) -> int:
        p = self.params
        return max(p.lookback, 3 * p.rsi_period, 3 * p.atr_period) + 5

    def min_history_bars(self) -> int:
        # The time stop counts the bars since the position opened, so they must all be kept.
        return max(self.warmup_bars(), self.params.max_hold_bars + 1)

    def _state(self, symbol: str) -> _State:
        state = self._states.get(symbol)
        if state is None:
            p = self.params
            state = self._states[symbol] = _State(
                RollingStd(p.lookback), RSI(p.rsi_period), ATR(p.atr_period)
            )
        return state

    def reset(self) -> None:
        super().reset()
        self._states.clear()

    @staticmethod
    def _advance(st: _State, bar: Bar) -> tuple[float | None, float | None]:
        st.band.update(bar.close)
        return st.rsi.update(bar.close), st.atr.update(bar)

    def prime(self, bar: Bar) -> None:
        self._advance(self._state(bar.symbol), bar)

    def on_bar(
        self, event: MarketEvent, bar: Bar, regime: RegimeState, ctx: StrategyContext
    ) -> list[TradeIntent]:
        st = self._state(bar.symbol)
        rsi, atr = self._advance(st, bar)
        mean = st.band.mean
        z = st.band.zscore(bar.close)
        p = self.params
        pos = ctx.position

        if pos is not None and pos.qty != 0:
            # The clock and the regime do not wait for the statistics: in a market that has gone
            # flat the z-score is undefined, and that is no reason to sit in an overdue trade.
            if len(bars_since(ctx, pos.opened_ts)) >= p.max_hold_bars:
                return [self.exit(event, bar, pos, "time stop")]
            if regime.regime in _TRENDS and regime.trend_direction == -pos.direction:
                return [self.exit(event, bar, pos, "regime turned into a trend against the position")]
            if z is not None and ((pos.is_long and z >= -p.exit_z) or (pos.is_short and z <= p.exit_z)):
                return [self.exit(event, bar, pos, "reverted to the mean")]
            return []

        if mean is None or z is None or rsi is None or atr is None or atr <= 0.0:
            return []
        meta = {"z": z, "rsi": rsi, "atr": atr, "mean": mean}
        if not self.may_enter(regime, ctx):
            return []
        if z <= -p.entry_z and rsi <= p.rsi_oversold:
            side, stop = Side.BUY, bar.close - p.stop_atr_mult * atr
        elif z >= p.entry_z and rsi >= p.rsi_overbought:
            side, stop = Side.SELL, bar.close + p.stop_atr_mult * atr
        else:
            return []
        if abs(mean - bar.close) < p.min_reward_atr * atr:
            return []
        limit = p.entry_order == "limit"
        return [
            self.entry(
                event,
                bar,
                side,
                stop_loss=stop,
                take_profit=mean,
                order_type=OrderType.LIMIT if limit else OrderType.MARKET,
                entry_price=bar.close if limit else None,
                ttl_s=p.limit_ttl_bars * bar.timeframe.seconds if limit else None,
                reason=f"z-score {z:.2f} with rsi {rsi:.0f}",
                meta=meta,
            )
        ]
