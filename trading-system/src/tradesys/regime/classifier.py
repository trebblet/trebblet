"""Market regime classification from objective, closed-bar metrics.

Structural regime (trend / range / chop) comes from ADX with hysteresis and a
confirmation delay, refined by where the current ATR% ranks inside its own
history.  Two overlays apply immediately and are never debounced because they
are safety conditions: a news blackout and an untradeable spread.
"""

from __future__ import annotations

from tradesys.config.schema import RegimeConfig
from tradesys.core.instruments import Instrument
from tradesys.core.types import Bar, Quote, Regime, RegimeState, Timeframe
from tradesys.indicators.core import ADX, ATR, RealizedVol, RollingPercentRank

#: FX trades roughly 24 hours a day, 260 days a year.
_TRADING_SECONDS_PER_YEAR = 260 * 24 * 3600

_TRENDS = (Regime.TREND_HIGH_VOL, Regime.TREND_LOW_VOL)


def _structure(regime: Regime | None) -> Regime | None:
    """The two trend labels are one structure; they differ only in how volatile the trend is."""
    return Regime.TREND_LOW_VOL if regime in _TRENDS else regime


class RegimeClassifier:
    """Regime of one symbol on one timeframe.  Update once per closed bar."""

    def __init__(self, symbol: str, timeframe: Timeframe, cfg: RegimeConfig, instrument: Instrument) -> None:
        self.symbol = symbol
        self.timeframe = timeframe
        self._cfg = cfg
        self._instrument = instrument
        self._adx = ADX(cfg.adx_period)
        self._atr = ATR(cfg.atr_period)
        self._rank = RollingPercentRank(cfg.percentile_lookback, cfg.percentile_min_obs)
        self._rv = RealizedVol(cfg.realized_vol_period, _TRADING_SECONDS_PER_YEAR / timeframe.seconds)
        self._structural = Regime.UNKNOWN
        self._candidate: Regime | None = None
        self._candidate_count = 0
        self._reported = Regime.UNKNOWN
        self._bars_in_regime = 0
        self.state: RegimeState | None = None

    @property
    def warmup_bars(self) -> int:
        """Closed bars needed before the classifier can leave UNKNOWN."""
        cfg = self._cfg
        return max(
            2 * cfg.adx_period + 1, cfg.atr_period + cfg.percentile_min_obs, cfg.realized_vol_period + 2
        )

    @property
    def atr(self) -> float | None:
        return self._atr.value

    def _classify(self, adx: float, rank: float) -> tuple[Regime, str]:
        cfg = self._cfg
        trend = Regime.TREND_HIGH_VOL if rank >= cfg.high_vol_percentile else Regime.TREND_LOW_VOL
        if adx >= cfg.trend_adx_enter:
            return trend, f"adx {adx:.1f} >= {cfg.trend_adx_enter:g}"
        # Hysteresis band: keep the current structure rather than flip-flop.
        in_band = adx > cfg.trend_adx_exit
        if in_band and self._structural in _TRENDS:
            return trend, f"adx {adx:.1f} inside hysteresis band, trend retained"
        # No trend.  Whether that is a tradeable range depends on volatility, and the band
        # that keeps a range from flip-flopping must not keep a dead or a wild one tradeable.
        if rank <= cfg.dead_vol_percentile:
            return Regime.CHOP_NO_TRADE, f"no trend and dead volatility (rank {rank:.2f})"
        if rank >= cfg.extreme_vol_percentile:
            return Regime.CHOP_NO_TRADE, f"no trend and extreme volatility (rank {rank:.2f})"
        if not in_band:
            return Regime.RANGE_BOUND, f"adx {adx:.1f} <= {cfg.trend_adx_exit:g}"
        if self._structural is Regime.RANGE_BOUND:
            return Regime.RANGE_BOUND, f"adx {adx:.1f} inside hysteresis band, range retained"
        return Regime.CHOP_NO_TRADE, f"adx {adx:.1f} inside hysteresis band, no established structure"

    def update(self, bar: Bar, quote: Quote | None = None, news_blackout: bool = False) -> RegimeState:
        if not bar.is_closed:
            raise ValueError("regimes are computed from closed bars only")
        adx = self._adx.update(bar)
        atr = self._atr.update(bar)
        atr_pct = atr / bar.close if atr is not None and bar.close > 0 else None
        rank = self._rank.update(atr_pct) if atr_pct is not None else None
        realized = self._rv.update(bar.close)

        reason = "warming up"
        if adx is not None and rank is not None:
            raw, reason = self._classify(adx, rank)
            if self._structural is Regime.UNKNOWN:
                self._structural = raw
                self._candidate = None
            elif raw is self._structural:
                self._candidate = None
                self._candidate_count = 0
            else:
                # A change of structure is confirmed by consecutive bars of the new structure.  A
                # trend whose volatility label alternates is still the same trend, so the count
                # carries on; the label adopted is the latest one.
                if _structure(raw) is _structure(self._candidate):
                    self._candidate_count += 1
                else:
                    self._candidate_count = 1
                self._candidate = raw
                if self._candidate_count >= self._cfg.confirm_bars:
                    self._structural = raw
                    self._candidate = None
                    self._candidate_count = 0
                else:
                    reason = (
                        f"{raw.value} pending confirmation ({self._candidate_count}/{self._cfg.confirm_bars})"
                    )

        spread_pips: float | None = None
        spread_ok = True
        if quote is not None:
            spread = quote.ask - quote.bid
            spread_pips = self._instrument.pips(spread)
            if atr is not None and atr > 0:
                spread_ok = spread <= self._cfg.max_spread_atr_ratio * atr

        regime = self._structural
        if regime is not Regime.UNKNOWN:
            if news_blackout:
                regime, reason = Regime.NEWS_BLACKOUT, "high-impact news window"
            elif not spread_ok:
                regime, reason = Regime.CHOP_NO_TRADE, "spread too wide relative to ATR"

        if regime is self._reported:
            self._bars_in_regime += 1
        else:
            self._reported = regime
            self._bars_in_regime = 1

        self.state = RegimeState(
            symbol=self.symbol,
            timeframe=self.timeframe,
            ts=bar.close_ts,
            regime=regime,
            trend_direction=self._adx.direction if adx is not None else 0,
            adx=adx,
            atr=atr,
            atr_pct=atr_pct,
            atr_percentile=rank,
            realized_vol=realized,
            spread_pips=spread_pips,
            spread_ok=spread_ok,
            bars_in_regime=self._bars_in_regime,
            reason=reason,
        )
        return self.state
