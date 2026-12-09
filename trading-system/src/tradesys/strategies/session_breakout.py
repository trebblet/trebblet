"""Session range breakout (volatility / session archetype).

Measures the high-low range of a quiet window (by default the hours before the
London open), then trades a closed-bar break of that range during the entry
window: at most one attempt per symbol per day, a stop inside the range, a
target proportional to the range, and a hard time exit so nothing is carried
into the next day's range.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal, Self
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import Field, field_validator, model_validator

from tradesys.config.schema import parse_hhmm
from tradesys.core.types import Bar, MarketEvent, Regime, RegimeState, Side, TradeIntent
from tradesys.indicators.core import ATR
from tradesys.strategies.base import Strategy, StrategyContext, StrategyParams
from tradesys.strategies.registry import register


def _minutes(value: str) -> int:
    parsed = parse_hhmm(value)
    return parsed.hour * 60 + parsed.minute


class SessionBreakoutParams(StrategyParams):
    tz: str = "Europe/London"
    range_start: str = "00:00"
    range_end: str = "08:00"
    entry_end: str = "12:00"
    flat_time: str = "20:00"
    atr_period: int = Field(default=14, ge=2)
    #: The close must clear the range by this many ATRs.
    buffer_atr: float = Field(default=0.1, ge=0.0)
    #: Ranges narrower or wider than these (in ATRs) are not traded.
    min_range_atr: float = Field(default=2.0, ge=0.0)
    max_range_atr: float = Field(default=12.0, gt=0.0)
    stop_at: Literal["mid", "opposite"] = "mid"
    target_range_mult: float = Field(default=1.5, gt=0.0)

    @field_validator("tz")
    @classmethod
    def _v_tz(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError, OSError) as exc:
            # ZoneInfoNotFoundError is a KeyError, which validation would not report as a bad value.
            raise ValueError(f"unknown time zone {value!r}") from exc
        return value

    @field_validator("range_start", "range_end", "entry_end", "flat_time")
    @classmethod
    def _v_time(cls, value: str) -> str:
        parse_hhmm(value)
        return value

    @model_validator(mode="after")
    def _v_order(self) -> Self:
        if (
            not _minutes(self.range_start)
            < _minutes(self.range_end)
            < _minutes(self.entry_end)
            <= _minutes(self.flat_time)
        ):
            raise ValueError("need range_start < range_end < entry_end <= flat_time")
        if self.min_range_atr >= self.max_range_atr:
            raise ValueError("min_range_atr must be below max_range_atr")
        return self


@dataclass(slots=True)
class _State:
    atr: ATR
    day: date | None = None
    high: float | None = None
    low: float | None = None
    range_bars: int = 0
    attempted: bool = False


@register
class SessionBreakoutStrategy(Strategy):
    type_name = "session_breakout"
    Params = SessionBreakoutParams
    default_allowed_regimes = frozenset({Regime.TREND_HIGH_VOL, Regime.TREND_LOW_VOL, Regime.RANGE_BOUND})
    default_allowed_sessions = frozenset({"london"})

    params: SessionBreakoutParams

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)  # type: ignore[arg-type]
        self._states: dict[str, _State] = {}
        self._tz = ZoneInfo(self.params.tz)

    def warmup_bars(self) -> int:
        day_bars = 86_400 // self.timeframe.seconds
        return max(3 * self.params.atr_period, day_bars) + 5

    def _state(self, symbol: str) -> _State:
        state = self._states.get(symbol)
        if state is None:
            state = self._states[symbol] = _State(ATR(self.params.atr_period))
        return state

    def reset(self) -> None:
        super().reset()
        self._states.clear()
        self._tz = ZoneInfo(self.params.tz)

    def _advance(self, st: _State, bar: Bar) -> tuple[float | None, int, int, bool]:
        """Update the ATR and the day's range; returns (atr, open minute, close minute, in range)."""
        atr = st.atr.update(bar)
        p = self.params
        local_open = bar.open_ts.astimezone(self._tz)
        if st.day != local_open.date():
            st.day = local_open.date()
            st.high = st.low = None
            st.range_bars = 0
            st.attempted = False
        open_min = local_open.hour * 60 + local_open.minute
        close_min = open_min + bar.timeframe.seconds // 60
        in_range = open_min >= _minutes(p.range_start) and close_min <= _minutes(p.range_end)
        if in_range:
            st.high = bar.high if st.high is None else max(st.high, bar.high)
            st.low = bar.low if st.low is None else min(st.low, bar.low)
            st.range_bars += 1
        return atr, open_min, close_min, in_range

    def prime(self, bar: Bar) -> None:
        self._advance(self._state(bar.symbol), bar)

    def _local_day(self, ts: datetime | None) -> date | None:
        return None if ts is None else ts.astimezone(self._tz).date()

    def on_bar(
        self, event: MarketEvent, bar: Bar, regime: RegimeState, ctx: StrategyContext
    ) -> list[TradeIntent]:
        st = self._state(bar.symbol)
        atr, open_min, close_min, in_range = self._advance(st, bar)
        p = self.params
        range_start, range_end = _minutes(p.range_start), _minutes(p.range_end)
        # One attempt per symbol and day, and that has to survive a restart: an entry order
        # recorded today, or a position opened today, is today's attempt.
        if self._local_day(ctx.last_entry_ts) == st.day:
            st.attempted = True

        pos = ctx.position
        if pos is not None and pos.qty != 0:
            opened = self._local_day(pos.opened_ts)
            if opened == st.day:
                st.attempted = True
            carried_over = opened is not None and st.day is not None and opened < st.day
            if carried_over or close_min >= _minutes(p.flat_time) or open_min < range_start:
                return [self.exit(event, bar, pos, "session time exit")]
            return []
        if in_range:
            return []

        expected = (range_end - range_start) * 60 // bar.timeframe.seconds
        if (
            st.attempted
            or atr is None
            or atr <= 0.0
            or st.high is None
            or st.low is None
            or st.range_bars < max(1, int(0.8 * expected))
            or not (range_end < close_min <= _minutes(p.entry_end))
            or not self.may_enter(regime, ctx)
        ):
            return []
        height = st.high - st.low
        if not p.min_range_atr * atr <= height <= p.max_range_atr * atr:
            return []
        mid = (st.high + st.low) / 2.0
        meta = {"range_high": st.high, "range_low": st.low, "atr": atr}
        if bar.close > st.high + p.buffer_atr * atr:
            st.attempted = True
            stop = mid if p.stop_at == "mid" else st.low
            target = bar.close + p.target_range_mult * height
            return [
                self.entry(
                    event,
                    bar,
                    Side.BUY,
                    stop_loss=stop,
                    take_profit=target,
                    reason="range breakout up",
                    meta=meta,
                )
            ]
        if bar.close < st.low - p.buffer_atr * atr:
            st.attempted = True
            stop = mid if p.stop_at == "mid" else st.high
            target = bar.close - p.target_range_mult * height
            return [
                self.entry(
                    event,
                    bar,
                    Side.SELL,
                    stop_loss=stop,
                    take_profit=target,
                    reason="range breakout down",
                    meta=meta,
                )
            ]
        return []
