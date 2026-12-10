"""Configuration schema.

Everything that shapes trading behaviour lives in one version-controlled YAML
file validated against these models at startup.  Unknown keys are rejected (a
typo in a risk limit must never silently fall back to a default) and all models
are immutable once loaded.

Secrets are never stored here: the config names the *environment variable* that
holds a credential.
"""

from __future__ import annotations

import math
import re
import zoneinfo
from collections.abc import Callable
from datetime import UTC, date, datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator

from tradesys.core.instruments import AssetClass, FxRates, Instrument
from tradesys.core.types import Regime, RolloutStage, Severity, StrategyMode, Timeframe

_ID_RE = re.compile(r"^[a-z][a-z0-9_]{1,39}$")
_SYMBOL_RE = re.compile(r"^[A-Z0-9]{2,10}_[A-Z]{3}$")
_ENV_RE = re.compile(r"^[A-Z][A-Z0-9_]*$")
_WEEKDAYS = ("mon", "tue", "wed", "thu", "fri", "sat", "sun")


def _largest_accepted(ceiling: float, accepts: Callable[[float], bool]) -> str:
    """The largest number of at most four decimals that ``accepts`` agrees with, written out.

    Used for the remedies named in error messages: a number an operator copies from a
    message into the file has to be one the same rule then lets through.
    """
    steps = math.floor(ceiling * 10_000.0 + 1e-6)
    while steps > 0 and not accepts(steps / 10_000.0):
        steps -= 1
    return f"{steps / 10_000.0:.4f}".rstrip("0").rstrip(".")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, validate_default=True)


def parse_hhmm(value: str) -> time:
    match = re.fullmatch(r"([01]\d|2[0-3]):([0-5]\d)", value)
    if not match:
        raise ValueError(f"expected HH:MM, got {value!r}")
    return time(int(match.group(1)), int(match.group(2)))


def _check_tz(value: str) -> str:
    try:
        zoneinfo.ZoneInfo(value)
    except (zoneinfo.ZoneInfoNotFoundError, ValueError) as exc:
        raise ValueError(f"unknown timezone {value!r}") from exc
    return value


def _check_env_name(value: str) -> str:
    if not _ENV_RE.fullmatch(value):
        raise ValueError(f"{value!r} is not an environment variable name")
    return value


Pct = Annotated[float, Field(gt=0.0, le=100.0)]
Fraction = Annotated[float, Field(gt=0.0, le=1.0)]
EnvName = Annotated[str, Field(min_length=1)]


# ---------------------------------------------------------------------------
# system / instruments
# ---------------------------------------------------------------------------


class RolloverConfig(_Model):
    """Trading-day boundary.  FX convention is 17:00 New York."""

    time: str = "17:00"
    tz: str = "America/New_York"

    _v_time = field_validator("time")(lambda v: (parse_hhmm(v), v)[1])
    _v_tz = field_validator("tz")(_check_tz)


class SystemConfig(_Model):
    name: str = "tradesys"
    account_currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    #: Directory for the state database, journal, heartbeat and kill-switch file.
    data_dir: Path = Path("var")
    #: Prefix of every client order id; identifies this system's orders at the venue.
    client_id_prefix: str = Field(default="ts", pattern=r"^[A-Za-z0-9]{1,6}$")
    rollover: RolloverConfig = RolloverConfig()
    #: Fallback conversion rates ("JPY_USD": 0.0067) used only when no live pair exists.
    static_fx_rates: dict[str, float] = {}


class SimCosts(_Model):
    """Cost model of the simulated venue for one instrument."""

    spread_pips: float = Field(default=1.0, ge=0.0)
    #: Account currency charged per 1,000,000 of account-currency notional, per side.
    commission_per_million: float = Field(default=0.0, ge=0.0)
    #: Adverse slippage applied to market and stop fills.
    slippage_pips: float = Field(default=0.2, ge=0.0)
    #: Pips credited (+) or charged (-) per day for holding long / short.
    swap_long_pips: float = 0.0
    swap_short_pips: float = 0.0
    #: Backtests widen the modelled spread by this factor inside the rollover blackout window.
    rollover_spread_mult: float = Field(default=3.0, ge=1.0)


class InstrumentConfig(_Model):
    symbol: str
    asset_class: AssetClass = AssetClass.FX
    pip_size: Decimal = Field(gt=0)
    price_precision: int = Field(ge=0, le=10)
    qty_step: Decimal = Field(default=Decimal(1), gt=0)
    min_qty: Decimal = Field(default=Decimal(1), gt=0)
    max_qty: Decimal = Field(default=Decimal(10_000_000), gt=0)
    margin_rate: Decimal = Field(default=Decimal("0.02"), gt=0, le=1)
    contract_size: Decimal = Field(default=Decimal(1), gt=0)
    group: str = ""
    #: Per-symbol override of ``risk.filters.max_spread_pips``.
    max_spread_pips: float | None = Field(default=None, gt=0.0)
    sim: SimCosts = SimCosts()

    @field_validator("symbol")
    @classmethod
    def _v_symbol(cls, value: str) -> str:
        if not _SYMBOL_RE.fullmatch(value):
            raise ValueError(f"symbol must look like EUR_USD, got {value!r}")
        return value

    @model_validator(mode="after")
    def _v_quantities(self) -> Self:
        if self.min_qty > self.max_qty:
            raise ValueError("min_qty exceeds max_qty")
        if self.min_qty % self.qty_step != 0:
            raise ValueError("min_qty must be a multiple of qty_step")
        return self

    def to_instrument(self) -> Instrument:
        base, quote = Instrument.split_symbol(self.symbol)
        return Instrument(
            symbol=self.symbol,
            base_ccy=base,
            quote_ccy=quote,
            asset_class=self.asset_class,
            pip_size=self.pip_size,
            price_precision=self.price_precision,
            qty_step=self.qty_step,
            min_qty=self.min_qty,
            max_qty=self.max_qty,
            margin_rate=self.margin_rate,
            contract_size=self.contract_size,
            group=self.group,
        )


# ---------------------------------------------------------------------------
# market data, regimes, sessions
# ---------------------------------------------------------------------------


class GuardConfig(_Model):
    """Data-integrity guardrails applied before any strategy sees an event."""

    #: A quote older than this (venue time vs. our clock) is stale and dropped.
    max_feed_age_ms: int = Field(default=5_000, gt=0)
    #: An event stamped further in the future than this is rejected.
    max_clock_skew_ms: int = Field(default=2_000, ge=0)
    #: A closed bar arriving later than this after its close is history-only.
    max_bar_delay_ms: int = Field(default=30_000, gt=0)
    #: Floor of the spike filter, as a percentage move from the reference price.
    spike_min_pct: float = Field(default=1.0, gt=0.0)
    #: Spike threshold as a multiple of the rolling absolute-return scale.
    spike_scale_mult: float = Field(default=15.0, gt=1.0)
    #: Consecutive mutually-consistent ticks that turn a "spike" into a real level.
    spike_confirm_ticks: int = Field(default=3, ge=1)
    #: After a silence this long the reference price is reset instead of compared.
    spike_reset_gap_s: float = Field(default=600.0, gt=0.0)
    #: Bars come pre-filtered from the venue, so their spike filter is far looser.
    bar_spike_min_pct: float = Field(default=4.0, gt=0.0)
    bar_spike_scale_mult: float = Field(default=30.0, gt=1.0)
    #: Spreads wider than this are treated as corrupt data, not as illiquidity.
    max_spread_pips_hard: float = Field(default=200.0, gt=0.0)
    #: More consecutive missing base bars than this counts as a feed gap.
    max_gap_bars: int = Field(default=2, ge=0)
    #: Clean bars required after a gap before the symbol may open risk again.
    gap_recovery_bars: int = Field(default=6, ge=0)
    #: No accepted quote for this long while the market is open halts the symbol.
    stale_feed_halt_s: float = Field(default=20.0, gt=0.0)
    #: Continuous healthy feed required before a feed halt clears itself.
    feed_recovery_s: float = Field(default=15.0, ge=0.0)


#: The paced (synthetic / replay) feeds never quote a symbol more often than this per
#: *real* second, so the faster the market runs, the sparser its quotes in market time.
PACED_QUOTES_PER_REAL_SECOND = 50.0


class FeedConfig(_Model):
    type: Literal["oanda", "synthetic", "replay"] = "synthetic"
    quote_poll_interval_s: float = Field(default=1.0, gt=0.0)
    #: Wait after a bar boundary before asking the venue for the completed candle.
    bar_poll_delay_s: float = Field(default=1.5, ge=0.0)
    #: Give up waiting for an expected candle after this long (raises a feed gap).
    bar_poll_timeout_s: float = Field(default=45.0, gt=0.0)
    #: synthetic feed
    seed: int = 7
    #: synthetic / replay feeds: market seconds per real second (1 = real time).
    speed: float = Field(default=1.0, gt=0.0, le=600.0)
    #: synthetic feed: the instant its market starts at (default: now).  A fixed start makes
    #: a demo or soak run repeatable; such a run needs a fresh ``system.data_dir`` each time.
    start: datetime | None = None
    #: replay feed: directory of ``<SYMBOL>_<TIMEFRAME>.csv`` files
    path: Path | None = None
    #: oanda feed: where prices come from.  Market data only needs a practice token, so
    #: shadow and paper books can run on real prices with no live account at all.
    environment: Literal["practice", "live"] = "practice"
    account_id_env: EnvName = "OANDA_ACCOUNT_ID"
    token_env: EnvName = "OANDA_API_TOKEN"

    _v_account = field_validator("account_id_env")(_check_env_name)
    _v_token = field_validator("token_env")(_check_env_name)

    @field_validator("start")
    @classmethod
    def _v_start(cls, value: datetime | None) -> datetime | None:
        # The same instant written with another offset is the same setting.
        return value.astimezone(UTC) if value is not None and value.tzinfo is not None else value

    @property
    def quote_spacing_s(self) -> float:
        """Market seconds between two quotes of one symbol, as this feed delivers them."""
        if self.type == "oanda":
            return self.quote_poll_interval_s
        return max(self.quote_poll_interval_s, self.speed / PACED_QUOTES_PER_REAL_SECOND)

    @model_validator(mode="after")
    def _v_source(self) -> Self:
        if self.type == "replay" and self.path is None:
            raise ValueError("a replay feed needs data.feed.path (a directory of bar files)")
        if self.start is not None:
            if self.type != "synthetic":
                raise ValueError("data.feed.start only applies to the synthetic feed")
            if self.start.tzinfo is None:
                raise ValueError("data.feed.start needs a UTC offset, e.g. 2026-03-10T09:00:00Z")
        return self


class DataConfig(_Model):
    #: Timeframe delivered by the feed; every other timeframe is aggregated from it.
    base_timeframe: Timeframe = Timeframe.M5
    timeframes: list[Timeframe] = [Timeframe.M15, Timeframe.H1]
    #: Ring-buffer length kept in memory per symbol and timeframe.
    history_bars: int = Field(default=3_000, ge=200)
    #: Base-timeframe bars requested from the venue at startup for warm-up.
    warmup_base_bars: int = Field(default=5_000, ge=0)
    guard: GuardConfig = GuardConfig()
    feed: FeedConfig = FeedConfig()

    @model_validator(mode="after")
    def _v_timeframes(self) -> Self:
        base = self.base_timeframe.seconds
        seen: set[Timeframe] = set()
        for tf in self.timeframes:
            if tf in seen:
                raise ValueError(f"duplicate timeframe {tf.value}")
            seen.add(tf)
            if tf.seconds <= base or tf.seconds % base != 0:
                raise ValueError(
                    f"timeframe {tf.value} must be a larger multiple of the base {self.base_timeframe.value}"
                )
        return self

    @property
    def all_timeframes(self) -> tuple[Timeframe, ...]:
        return (self.base_timeframe, *sorted(self.timeframes, key=lambda t: t.seconds))


class RegimeConfig(_Model):
    adx_period: int = Field(default=14, ge=2)
    atr_period: int = Field(default=14, ge=2)
    #: Window over which the current ATR% is ranked.
    percentile_lookback: int = Field(default=500, ge=20)
    percentile_min_obs: int = Field(default=100, ge=10)
    realized_vol_period: int = Field(default=48, ge=5)
    #: ADX at or above this is a trend; at or below ``trend_adx_exit`` is a range.
    trend_adx_enter: float = Field(default=25.0, gt=0.0)
    trend_adx_exit: float = Field(default=20.0, gt=0.0)
    high_vol_percentile: Fraction = 0.70
    #: Volatility in the bottom tail without a trend: a dead market, do not trade.
    dead_vol_percentile: Fraction = 0.05
    #: Volatility in the top tail without a trend: whipsaw, do not trade.
    extreme_vol_percentile: Fraction = 0.98
    #: Bars a new regime must persist before it replaces the current one.
    confirm_bars: int = Field(default=2, ge=1)
    #: Spread larger than this fraction of ATR marks the symbol untradeable.
    max_spread_atr_ratio: float = Field(default=0.25, gt=0.0)

    @model_validator(mode="after")
    def _v_thresholds(self) -> Self:
        if self.trend_adx_exit > self.trend_adx_enter:
            raise ValueError("trend_adx_exit must not exceed trend_adx_enter")
        if not self.dead_vol_percentile < self.high_vol_percentile < self.extreme_vol_percentile:
            raise ValueError("need dead_vol < high_vol < extreme_vol percentiles")
        if self.percentile_min_obs > self.percentile_lookback:
            raise ValueError("percentile_min_obs exceeds percentile_lookback")
        return self


class SessionWindow(_Model):
    start: str
    end: str
    tz: str

    _v_start = field_validator("start")(lambda v: (parse_hhmm(v), v)[1])
    _v_end = field_validator("end")(lambda v: (parse_hhmm(v), v)[1])
    _v_tz = field_validator("tz")(_check_tz)


class WeekBoundary(_Model):
    day: Literal["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
    time: str = "17:00"
    tz: str = "America/New_York"

    _v_time = field_validator("time")(lambda v: (parse_hhmm(v), v)[1])
    _v_tz = field_validator("tz")(_check_tz)

    @property
    def weekday(self) -> int:
        return _WEEKDAYS.index(self.day)


def _default_sessions() -> dict[str, SessionWindow]:
    return {
        "sydney": SessionWindow(start="07:00", end="16:00", tz="Australia/Sydney"),
        "tokyo": SessionWindow(start="09:00", end="18:00", tz="Asia/Tokyo"),
        "london": SessionWindow(start="08:00", end="17:00", tz="Europe/London"),
        "new_york": SessionWindow(start="08:00", end="17:00", tz="America/New_York"),
    }


class SessionsConfig(_Model):
    sessions: dict[str, SessionWindow] = Field(default_factory=_default_sessions)
    week_open: WeekBoundary = WeekBoundary(day="sun")
    week_close: WeekBoundary = WeekBoundary(day="fri")
    #: No new entries for this long after the weekly open (thin, gappy liquidity).
    open_buffer_min: int = Field(default=30, ge=0)
    #: No new entries in the last minutes before the weekly close.
    close_buffer_min: int = Field(default=60, ge=0)
    #: No new entries around the daily rollover, when spreads blow out.
    rollover_blackout_before_min: int = Field(default=10, ge=0)
    rollover_blackout_after_min: int = Field(default=20, ge=0)
    #: Dates (in the rollover timezone) on which the market is treated as closed.
    holidays: list[date] = []

    @field_validator("sessions")
    @classmethod
    def _v_names(cls, value: dict[str, SessionWindow]) -> dict[str, SessionWindow]:
        for name in value:
            if not _ID_RE.fullmatch(name):
                raise ValueError(f"bad session name {name!r}")
        return value


class NewsConfig(_Model):
    """High-impact economic event blackouts."""

    calendar_file: Path | None = None
    before_min: int = Field(default=15, ge=0)
    after_min: int = Field(default=15, ge=0)
    impacts: list[str] = ["high"]
    #: What to do once the calendar's ``valid_until`` has passed.
    stale_policy: Literal["ignore", "alert", "halt_entries"] = "alert"


# ---------------------------------------------------------------------------
# strategies
# ---------------------------------------------------------------------------


_NO_TRADE_REGIMES = frozenset({Regime.CHOP_NO_TRADE, Regime.NEWS_BLACKOUT, Regime.UNKNOWN})


class CooldownConfig(_Model):
    bars_after_stop: int = Field(default=0, ge=0)
    seconds_after_stop: int = Field(default=0, ge=0)
    bars_after_exit: int = Field(default=0, ge=0)


class StrategyConfig(_Model):
    id: str
    #: Registry key of the strategy class.
    type: str
    enabled: bool = True
    #: shadow is the default: a strategy must be promoted on purpose.
    mode: StrategyMode = StrategyMode.SHADOW
    #: Autonomy stage inside the live book; guarded is the default.
    stage: RolloutStage = RolloutStage.GUARDED
    timeframe: Timeframe
    #: Timeframe whose regime gates this strategy (defaults to ``timeframe``).
    regime_timeframe: Timeframe | None = None
    #: symbol -> weight in (0, 1]: scales per-trade risk and the notional bucket.
    symbols: dict[str, Fraction]
    #: Fraction of the book's equity that forms this strategy's capital bucket.
    capital_weight: Fraction
    #: Percent of the capital bucket risked per trade (default: risk.sizing).
    risk_per_trade_pct: Pct | None = None
    max_positions: int | None = Field(default=None, ge=1)
    cooldown: CooldownConfig = CooldownConfig()
    #: Overrides of the strategy class defaults.
    allowed_regimes: list[Regime] | None = None
    allowed_sessions: list[str] | None = None
    params: dict[str, Any] = {}

    @field_validator("id")
    @classmethod
    def _v_id(cls, value: str) -> str:
        if not _ID_RE.fullmatch(value):
            raise ValueError(f"strategy id must match {_ID_RE.pattern}, got {value!r}")
        return value

    @field_validator("symbols")
    @classmethod
    def _v_symbols(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            raise ValueError("a strategy needs at least one symbol")
        return value

    @field_validator("allowed_regimes")
    @classmethod
    def _v_regimes(cls, value: list[Regime] | None) -> list[Regime] | None:
        refused = sorted(r.value for r in value or [] if r in _NO_TRADE_REGIMES)
        if refused:
            raise ValueError(
                f"{', '.join(refused)} cannot be allowed: these regimes mean that nothing may be opened"
            )
        return value


# ---------------------------------------------------------------------------
# risk policy
# ---------------------------------------------------------------------------


class SizingConfig(_Model):
    #: Percent of the strategy's capital bucket risked per trade.
    risk_per_trade_pct: Pct = 0.5
    #: Hard ceiling on one trade's risk as a percent of total book equity.
    max_risk_per_trade_pct_equity: Pct = 1.0
    min_stop_pips: float = Field(default=3.0, gt=0.0)
    #: The stop must be at least this many current spreads away.
    min_stop_spread_mult: float = Field(default=3.0, ge=0.0)
    #: A stop further than this percent of price is refused as nonsense.
    max_stop_pct: Pct = 5.0
    #: Notional of a single trade may not exceed this multiple of equity.
    max_trade_leverage: float = Field(default=3.0, gt=0.0)
    #: Extra distance assumed beyond the stop when sizing.
    slippage_allowance_pips: float = Field(default=0.5, ge=0.0)


class ExposureConfig(_Model):
    max_gross_leverage: float = Field(default=6.0, gt=0.0)
    max_net_leverage: float = Field(default=4.0, gt=0.0)
    max_symbol_leverage: float = Field(default=2.5, gt=0.0)
    #: Net exposure to any single currency, as a multiple of equity.
    max_currency_leverage: float = Field(default=4.0, gt=0.0)
    max_group_leverage: dict[str, float] = {}
    default_group_leverage: float = Field(default=4.0, gt=0.0)
    #: A strategy's notional in one symbol <= bucket * symbol weight * this.
    bucket_leverage: float = Field(default=5.0, gt=0.0)
    max_open_positions: int = Field(default=6, ge=1)
    max_positions_per_strategy: int = Field(default=3, ge=1)
    max_positions_per_symbol: int = Field(default=2, ge=1)
    #: Portfolio heat: summed risk-to-stop of all open trades, percent of equity.
    max_open_risk_pct: Pct = 3.0
    max_margin_utilization: Fraction = 0.5
    #: Whether two strategies may hold opposite positions in one symbol.
    allow_opposing_positions: bool = False
    #: Shrink an order to fit a cap instead of rejecting it outright.
    shrink_to_fit: bool = True
    #: ...but reject when the fitted size falls below this fraction of the request.
    min_fit_ratio: Fraction = 0.25


class StrategyBreakerConfig(_Model):
    #: Peak-to-trough of the strategy's PnL, percent of its capital bucket.
    max_drawdown_pct: Pct = 20.0
    max_consecutive_losses: int = Field(default=6, ge=1)


class BreakerConfig(_Model):
    #: Loss from the day's starting equity that stops new entries for the day.
    daily_loss_pct: Pct = 2.0
    daily_loss_amount: float | None = Field(default=None, gt=0.0)
    flatten_on_daily_loss: bool = False
    #: Peak-to-trough account drawdown that trips the emergency halt.
    max_drawdown_pct: Pct = 10.0
    flatten_on_max_drawdown: bool = True
    strategy: StrategyBreakerConfig = StrategyBreakerConfig()


class ExecutionFilterConfig(_Model):
    max_spread_pips: float = Field(default=2.5, gt=0.0)
    #: Spread may not exceed this fraction of the stop distance.
    max_spread_to_stop_ratio: Fraction = 0.2
    max_quote_age_ms: int = Field(default=5_000, gt=0)
    #: Maximum age of the decision bar when an entry is evaluated.
    max_intent_age_ms: int = Field(default=20_000, gt=0)
    #: A strategy whose recent entries slipped more than this on average gets no new entries...
    max_slippage_pips: float = Field(default=3.0, gt=0.0)
    #: ...judged on at least this many trades closed within the lookback, after which it may try again.
    slippage_min_trades: int = Field(default=3, ge=1)
    slippage_lookback_hours: float = Field(default=24.0, gt=0.0)


class ThrottleConfig(_Model):
    max_entries_per_minute: int = Field(default=6, ge=1)
    max_entries_per_day: int = Field(default=40, ge=1)
    max_entries_per_symbol_per_day: int = Field(default=10, ge=1)


class CorrelationConfig(_Model):
    enabled: bool = True
    timeframe: Timeframe = Timeframe.H1
    window: int = Field(default=120, ge=10)
    min_obs: int = Field(default=40, ge=3)
    #: |correlation| at or above this puts two symbols in the same risk cluster.
    cluster_threshold: Fraction = 0.7
    #: Summed same-direction risk inside one cluster, percent of equity.
    max_cluster_risk_pct: Pct = 2.0
    #: Correlation-adjusted portfolio risk sqrt(r'Cr), percent of equity.
    max_portfolio_risk_pct: Pct = 2.5
    #: Mean absolute pairwise correlation that signals a stress regime.
    stress_threshold: Fraction = 0.6
    #: Size multiplier applied to new trades during stress.
    stress_multiplier: Fraction = 0.5

    @model_validator(mode="after")
    def _v_window(self) -> Self:
        if self.min_obs > self.window:
            raise ValueError("min_obs exceeds window")
        return self


class HealthConfig(_Model):
    """Edge-decay scoring: down-weight or quarantine a strategy before it hurts."""

    enabled: bool = True
    window_trades: int = Field(default=30, ge=5)
    min_trades: int = Field(default=12, ge=3)
    #: Rolling expectancy (in R) at or below which the strategy is degraded.
    degrade_expectancy_r: float = 0.0
    quarantine_expectancy_r: float = -0.20
    degrade_profit_factor: float = Field(default=1.0, gt=0.0)
    quarantine_profit_factor: float = Field(default=0.7, gt=0.0)
    #: Realised slippage / modelled slippage.
    degrade_slippage_ratio: float = Field(default=2.0, gt=0.0)
    quarantine_slippage_ratio: float = Field(default=4.0, gt=0.0)
    #: Median signal-to-fill latency above this degrades the strategy.
    max_signal_to_fill_s: float = Field(default=15.0, gt=0.0)
    degraded_multiplier: Fraction = 0.5
    probation_multiplier: Fraction = 0.25
    #: Hours in quarantine before an automatic probation; None means manual only.
    auto_probation_after_hours: float | None = Field(default=None, gt=0.0)
    probation_trades: int = Field(default=10, ge=3)

    @model_validator(mode="after")
    def _v_order(self) -> Self:
        if self.min_trades > self.window_trades:
            raise ValueError("min_trades exceeds window_trades")
        if self.quarantine_expectancy_r > self.degrade_expectancy_r:
            raise ValueError("quarantine_expectancy_r must be <= degrade_expectancy_r")
        if self.quarantine_profit_factor > self.degrade_profit_factor:
            raise ValueError("quarantine_profit_factor must be <= degrade_profit_factor")
        if self.quarantine_slippage_ratio < self.degrade_slippage_ratio:
            raise ValueError("quarantine_slippage_ratio must be >= degrade_slippage_ratio")
        return self


class RiskConfig(_Model):
    sizing: SizingConfig = SizingConfig()
    exposure: ExposureConfig = ExposureConfig()
    breakers: BreakerConfig = BreakerConfig()
    filters: ExecutionFilterConfig = ExecutionFilterConfig()
    throttle: ThrottleConfig = ThrottleConfig()
    correlation: CorrelationConfig = CorrelationConfig()
    health: HealthConfig = HealthConfig()
    #: Kill switch as a configuration flag: "halt" blocks every new entry, "flatten" also
    #: closes every position.  Honoured at start-up and on hot reload.  Setting it back to
    #: "off" does not resume trading by itself: that always takes an explicit resume.
    kill_switch: Literal["off", "halt", "flatten"] = "off"

    @field_validator("kill_switch", mode="before")
    @classmethod
    def _v_kill_switch(cls, value: Any) -> Any:
        # YAML turns an unquoted off / no / false into a boolean.  "Off" is unambiguous; "on" is
        # not (halt or flatten?), so it is refused rather than guessed.
        if value is False:
            return "off"
        if value is True:
            raise ValueError("write 'halt' or 'flatten': a bare on / yes / true does not say which")
        return value

    @model_validator(mode="after")
    def _v_consistency(self) -> Self:
        if self.breakers.daily_loss_pct >= self.breakers.max_drawdown_pct:
            raise ValueError("daily_loss_pct should be below max_drawdown_pct")
        if self.exposure.max_net_leverage > self.exposure.max_gross_leverage:
            raise ValueError("max_net_leverage cannot exceed max_gross_leverage")
        return self


# ---------------------------------------------------------------------------
# execution, venues, reconciliation
# ---------------------------------------------------------------------------


class RetryConfig(_Model):
    max_attempts: int = Field(default=4, ge=1)
    base_delay_ms: int = Field(default=200, ge=0)
    max_delay_ms: int = Field(default=5_000, ge=0)


class RateLimitConfig(_Model):
    rate_per_s: float = Field(default=20.0, gt=0.0)
    burst: int = Field(default=20, ge=1)
    #: Longest a caller may wait for a token before the call fails as transient.
    max_wait_s: float = Field(default=5.0, ge=0.0)


class ExecutionConfig(_Model):
    request_timeout_s: float = Field(default=8.0, gt=0.0)
    retry: RetryConfig = RetryConfig()
    rate_limit: RateLimitConfig = RateLimitConfig()
    #: Default lifetime of a resting (limit / stop) entry order.
    entry_ttl_s: int = Field(default=900, gt=0)
    #: Time in force of market orders: fill completely or not at all, or fill what is there.
    market_tif: Literal["FOK", "IOC"] = "FOK"
    #: A market order still unfilled after this long is cancelled as dead.
    market_order_timeout_s: int = Field(default=30, gt=0)
    #: An order stuck in PENDING_SUBMIT this long is resolved against the venue.
    pending_submit_timeout_s: int = Field(default=20, gt=0)
    fills_poll_interval_s: float = Field(default=2.0, gt=0.0)
    #: Attempts to get a protective stop confirmed before the position is flattened.
    stop_attempts: int = Field(default=3, ge=1)
    flatten_attempts: int = Field(default=5, ge=1)
    unknown_lookup_attempts: int = Field(default=4, ge=1)
    unknown_lookup_delay_ms: int = Field(default=500, ge=0)


class PaperVenueConfig(_Model):
    type: Literal["paper"] = "paper"
    starting_cash: Decimal = Field(default=Decimal(100_000), gt=0)
    #: Liquidity available per tick; set it to exercise partial fills.
    max_fill_qty_per_tick: Decimal | None = Field(default=None, gt=0)
    seed: int = 1


class OandaVenueConfig(_Model):
    type: Literal["oanda"] = "oanda"
    environment: Literal["practice", "live"] = "practice"
    account_id_env: EnvName = "OANDA_ACCOUNT_ID"
    token_env: EnvName = "OANDA_API_TOKEN"

    _v_account = field_validator("account_id_env")(_check_env_name)
    _v_token = field_validator("token_env")(_check_env_name)


VenueConfig = Annotated[PaperVenueConfig | OandaVenueConfig, Field(discriminator="type")]


class BookConfig(_Model):
    venue: VenueConfig = PaperVenueConfig()
    #: Close everything this many minutes before the weekly close (None: hold).
    weekend_flatten_min: int | None = Field(default=None, ge=1)


class BooksConfig(_Model):
    """One isolated portfolio per strategy mode."""

    live: BookConfig | None = None
    paper: BookConfig = BookConfig()
    shadow: BookConfig = BookConfig()

    @model_validator(mode="after")
    def _v_shadow(self) -> Self:
        if self.shadow.venue.type != "paper":
            raise ValueError("the shadow book must use the simulated venue: it may never send orders")
        return self

    def get(self, mode: StrategyMode) -> BookConfig | None:
        return {
            StrategyMode.LIVE: self.live,
            StrategyMode.PAPER: self.paper,
            StrategyMode.SHADOW: self.shadow,
        }[mode]

    def configured(self) -> list[tuple[StrategyMode, BookConfig]]:
        """Every configured book, live first - whether a strategy trades it right now or not."""
        pairs = (
            (StrategyMode.LIVE, self.live),
            (StrategyMode.PAPER, self.paper),
            (StrategyMode.SHADOW, self.shadow),
        )
        return [(mode, book) for mode, book in pairs if book is not None]

    def on_real_venues(self) -> list[tuple[StrategyMode, BookConfig]]:
        """The books whose orders reach a real venue account."""
        return [(mode, book) for mode, book in self.configured() if book.venue.type != "paper"]


class ReconciliationConfig(_Model):
    interval_s: float = Field(default=30.0, gt=0.0)
    #: Net position difference per symbol tolerated without action, in units.
    position_tolerance: Decimal = Field(default=Decimal(0), ge=0)
    #: Cash drift healed silently: the larger of the absolute and the percentage.
    cash_auto_heal_abs: float = Field(default=5.0, ge=0.0)
    cash_auto_heal_pct: float = Field(default=0.05, ge=0.0)
    #: Cash drift beyond this percent of equity halts new entries.
    cash_halt_pct: float = Field(default=1.0, gt=0.0)
    #: converge: move towards the smaller exposure automatically; halt_only: stop and alert.
    mismatch_policy: Literal["converge", "halt_only"] = "converge"
    unknown_position_policy: Literal["flatten", "halt"] = "flatten"
    foreign_orders: Literal["ignore", "alert", "cancel"] = "alert"
    #: Consecutive clean passes required before a reconciliation halt clears.
    clean_passes_to_clear: int = Field(default=3, ge=1)
    #: Consecutive passes that could not reach the venue before entries halt.
    max_consecutive_failures: int = Field(default=3, ge=1)


# ---------------------------------------------------------------------------
# operations
# ---------------------------------------------------------------------------


class WatchdogConfig(_Model):
    heartbeat_interval_s: float = Field(default=1.0, gt=0.0)
    heartbeat_timeout_s: float = Field(default=30.0, gt=0.0)
    startup_grace_s: float = Field(default=120.0, gt=0.0)
    check_interval_s: float = Field(default=2.0, gt=0.0)
    max_restarts: int = Field(default=5, ge=0)
    restart_window_s: float = Field(default=900.0, gt=0.0)
    restart_backoff_s: float = Field(default=2.0, ge=0.0)
    restart_backoff_max_s: float = Field(default=60.0, ge=0.0)
    term_grace_s: float = Field(default=15.0, gt=0.0)
    min_free_disk_mb: int = Field(default=500, ge=0)
    max_rss_mb: int = Field(default=1_024, gt=0)
    #: Every feed stale for this long while the market is open restarts the engine.
    feed_stale_restart_s: float = Field(default=300.0, gt=0.0)
    #: When recovery fails, also close all positions (always cancels orders).
    flatten_on_recovery_failure: bool = True


def _parse_severity(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return Severity[value.upper()]
        except KeyError as exc:
            raise ValueError(f"unknown severity {value!r}") from exc
    return value


class _SinkBase(_Model):
    min_severity: Severity = Severity.INFO

    _v_sev = field_validator("min_severity", mode="before")(_parse_severity)


class LogSinkConfig(_SinkBase):
    type: Literal["log"] = "log"


class TelegramSinkConfig(_SinkBase):
    type: Literal["telegram"] = "telegram"
    bot_token_env: EnvName = "TELEGRAM_BOT_TOKEN"
    chat_id_env: EnvName = "TELEGRAM_CHAT_ID"
    #: Accept /status, /halt, /resume, /kill and /flatten from the configured chat.
    commands: bool = False


class DiscordSinkConfig(_SinkBase):
    type: Literal["discord"] = "discord"
    webhook_url_env: EnvName = "DISCORD_WEBHOOK_URL"


class WebhookSinkConfig(_SinkBase):
    type: Literal["webhook"] = "webhook"
    url_env: EnvName
    #: Optional environment variable holding a bearer token for the webhook.
    token_env: EnvName | None = None


class EmailSinkConfig(_SinkBase):
    type: Literal["email"] = "email"
    host: str
    port: int = Field(default=587, gt=0, lt=65_536)
    starttls: bool = True
    username_env: EnvName | None = None
    password_env: EnvName | None = None
    sender: str
    recipients: list[str] = Field(min_length=1)
    min_severity: Severity = Severity.ERROR


SinkConfig = Annotated[
    LogSinkConfig | TelegramSinkConfig | DiscordSinkConfig | WebhookSinkConfig | EmailSinkConfig,
    Field(discriminator="type"),
]


class AlertsConfig(_Model):
    sinks: list[SinkConfig] = [LogSinkConfig()]
    fills: bool = True
    rejections: bool = True
    eod_summary: bool = True
    #: Identical alerts inside this window are collapsed into one.
    dedup_window_s: float = Field(default=60.0, ge=0.0)
    max_per_minute: int = Field(default=30, ge=1)
    queue_size: int = Field(default=1_000, ge=10)


class ControlApiConfig(_Model):
    enabled: bool = True
    #: Keep this on the loopback interface; put a reverse proxy with TLS in front otherwise.
    host: str = "127.0.0.1"
    #: 0 lets the operating system pick a free port (useful for tests only).
    port: int = Field(default=8787, ge=0, lt=65_536)
    token_env: EnvName = "TRADESYS_API_TOKEN"


class PersistenceConfig(_Model):
    sqlite_file: str = "state.sqlite"
    journal_dir: str = "journal"
    #: always: fsync every record; critical: fsync order/fill/halt records; never: tests only.
    fsync: Literal["always", "critical", "never"] = "critical"
    equity_snapshot_s: float = Field(default=60.0, gt=0.0)
    heartbeat_row_s: float = Field(default=30.0, gt=0.0)
    #: Environment variable holding a PostgreSQL DSN for the analytics projection.
    postgres_dsn_env: EnvName | None = None


class BacktestConfig(_Model):
    #: Directory of ``<SYMBOL>_<TIMEFRAME>.csv`` files in the base timeframe.
    data_dir: Path = Path("data")
    starting_cash: Decimal = Field(default=Decimal(100_000), gt=0)
    #: Order intrabar extremes against the open position (stops before targets).
    pessimistic_path: bool = True
    seed: int = 1


class GuardedStageConfig(_Model):
    """Limits applied on top of the risk policy while a strategy is in guarded live."""

    risk_multiplier: Fraction = 0.1
    max_qty: Decimal | None = Field(default=None, gt=0)
    #: Daily loss of the guarded strategy, percent of book equity, that pauses it for the day.
    max_daily_loss_pct: Pct = 0.25
    alert_every_trade: bool = True


class GateConfig(_Model):
    """Evidence a strategy must show before it may be promoted to the next stage."""

    min_trades: int = Field(default=30, ge=1)
    min_days: float = Field(default=10.0, ge=0.0)
    min_expectancy_r: float = 0.05
    min_profit_factor: float = Field(default=1.1, gt=0.0)
    max_drawdown_pct: Pct = 10.0
    max_slippage_ratio: float = Field(default=1.5, gt=0.0)
    max_reject_rate: Fraction = 0.05


GateName = Literal["shadow_to_paper", "paper_to_guarded", "guarded_to_full"]


def _default_gates() -> dict[GateName, GateConfig]:
    return {
        "shadow_to_paper": GateConfig(min_trades=30, min_days=10),
        "paper_to_guarded": GateConfig(min_trades=40, min_days=15),
        "guarded_to_full": GateConfig(min_trades=50, min_days=20, max_slippage_ratio=1.3),
    }


class RolloutConfig(_Model):
    guarded: GuardedStageConfig = GuardedStageConfig()
    gates: dict[GateName, GateConfig] = Field(default_factory=_default_gates)

    @field_validator("gates", mode="before")
    @classmethod
    def _v_gates(cls, value: Any) -> Any:
        """A file that tunes one number of one gate keeps the defaults of everything else."""
        if not isinstance(value, dict):
            return value
        merged: dict[Any, Any] = {name: gate.model_dump() for name, gate in _default_gates().items()}
        for name, gate in value.items():
            if isinstance(gate, GateConfig):
                merged[name] = gate
            elif isinstance(gate, dict) and isinstance(merged.get(name), dict):
                merged[name] = {**merged[name], **gate}
            else:
                merged[name] = gate
        return merged


# ---------------------------------------------------------------------------
# root
# ---------------------------------------------------------------------------


class AppConfig(_Model):
    system: SystemConfig = SystemConfig()
    instruments: list[InstrumentConfig] = Field(min_length=1)
    data: DataConfig = DataConfig()
    regime: RegimeConfig = RegimeConfig()
    sessions: SessionsConfig = SessionsConfig()
    news: NewsConfig = NewsConfig()
    strategies: list[StrategyConfig] = Field(min_length=1)
    risk: RiskConfig = RiskConfig()
    execution: ExecutionConfig = ExecutionConfig()
    books: BooksConfig = BooksConfig()
    reconciliation: ReconciliationConfig = ReconciliationConfig()
    watchdog: WatchdogConfig = WatchdogConfig()
    alerts: AlertsConfig = AlertsConfig()
    control_api: ControlApiConfig = ControlApiConfig()
    persistence: PersistenceConfig = PersistenceConfig()
    backtest: BacktestConfig = BacktestConfig()
    rollout: RolloutConfig = RolloutConfig()

    #: Directory the relative paths of this configuration were resolved against.  It records
    #: where the file lives, not what it says, and is therefore left out of the fingerprint.
    _anchor: Path | None = PrivateAttr(default=None)
    #: Dotted names of the path settings that were written relative to that directory.
    _anchored: frozenset[str] = PrivateAttr(default=frozenset())

    @property
    def anchor(self) -> Path | None:
        return self._anchor

    @property
    def anchored(self) -> frozenset[str]:
        return self._anchored

    @model_validator(mode="after")
    def _v_cross(self) -> Self:
        errors: list[str] = []
        symbols = [i.symbol for i in self.instruments]
        if len(set(symbols)) != len(symbols):
            errors.append("duplicate instrument symbols")
        known = set(symbols)
        instruments = {i.symbol: i.to_instrument() for i in self.instruments}

        unresolved = FxRates.resolvable(
            self.system.account_currency, instruments, self.system.static_fx_rates
        )
        if unresolved:
            errors.append(
                "no conversion path to the account currency for: "
                + ", ".join(unresolved)
                + " (add the conversion pair as an instrument or a system.static_fx_rates entry)"
            )

        ids = [s.id for s in self.strategies]
        if len(set(ids)) != len(ids):
            errors.append("duplicate strategy ids")

        active = set(self.data.all_timeframes)
        weights: dict[StrategyMode, float] = {}
        for strat in self.strategies:
            for symbol in strat.symbols:
                if symbol not in known:
                    errors.append(f"strategy {strat.id}: unknown symbol {symbol}")
            if strat.timeframe not in active:
                errors.append(
                    f"strategy {strat.id}: timeframe {strat.timeframe.value} is not produced by data"
                )
            if strat.regime_timeframe is not None and strat.regime_timeframe not in active:
                errors.append(f"strategy {strat.id}: regime_timeframe is not produced by data")
            for session in strat.allowed_sessions or []:
                if session not in self.sessions.sessions:
                    errors.append(f"strategy {strat.id}: unknown session {session}")
            if not strat.enabled:
                continue
            weights[strat.mode] = weights.get(strat.mode, 0.0) + strat.capital_weight
            if strat.mode is StrategyMode.LIVE and self.books.live is None:
                errors.append(f"strategy {strat.id}: mode is live but books.live is not configured")
        for mode, total in sorted(weights.items()):
            if total > 1.0 + 1e-9:
                errors.append(f"capital weights of enabled {mode.value} strategies sum to {total:.3f} > 1")

        feed = self.data.feed
        for mode in self.active_modes():
            book = self.books.get(mode)
            if book is None or book.venue.type == "paper":
                continue
            if feed.type != "oanda":
                errors.append(
                    f"books.{mode.value} points at a real venue but data.feed.type is "
                    f"{feed.type!r}: real orders may only be driven by the venue's own prices"
                )
            elif book.venue.environment == "live" and feed.environment != "live":
                errors.append(
                    f"books.{mode.value} trades a live account but data.feed.environment is "
                    f"{feed.environment!r}: real money may only be driven by the live venue's own prices"
                )
        # A quote is as old as the gap to the next one by the time it is replaced, so the gap
        # has to fit inside the freshness limits twice over or entries get refused as stale.
        freshness = min(self.risk.filters.max_quote_age_ms, self.data.guard.max_feed_age_ms)
        widest_s = freshness / 2000.0

        def poll_fits(interval_s: float) -> bool:
            return interval_s <= widest_s

        def speed_fits(speed: float) -> bool:
            return speed / PACED_QUOTES_PER_REAL_SECOND <= widest_s

        fixes: list[str] = []
        if not poll_fits(feed.quote_poll_interval_s):
            fixes.append(
                f"set data.feed.quote_poll_interval_s to {_largest_accepted(widest_s, poll_fits)} or less"
            )
        if feed.type != "oanda" and not speed_fits(feed.speed):
            ceiling = _largest_accepted(widest_s * PACED_QUOTES_PER_REAL_SECOND, speed_fits)
            fixes.append(f"lower data.feed.speed to {ceiling} or less")
        if fixes:
            errors.append(
                f"the feed delivers a quote every {feed.quote_spacing_s:g} market seconds, and twice that "
                f"does not fit inside the {freshness} ms freshness limits (risk.filters.max_quote_age_ms, "
                f"data.guard.max_feed_age_ms): entries would be refused as stale. Either "
                f"{' and '.join(fixes)}, or raise both limits to at least "
                f"{math.ceil(feed.quote_spacing_s * 2000.0 - 1e-6)} ms for this run"
            )
        if self.risk.correlation.enabled and self.risk.correlation.timeframe not in active:
            errors.append("risk.correlation.timeframe is not produced by data")
        for group in self.risk.exposure.max_group_leverage:
            if group not in {i.group for i in self.instruments}:
                errors.append(f"risk.exposure.max_group_leverage: no instrument is in group {group!r}")
        if errors:
            raise ValueError("; ".join(errors))
        return self

    # convenience -----------------------------------------------------------

    def instrument_map(self) -> dict[str, Instrument]:
        return {i.symbol: i.to_instrument() for i in self.instruments}

    def instrument_config(self, symbol: str) -> InstrumentConfig:
        for inst in self.instruments:
            if inst.symbol == symbol:
                return inst
        raise KeyError(symbol)

    def enabled_strategies(self) -> list[StrategyConfig]:
        return [s for s in self.strategies if s.enabled]

    def active_modes(self) -> list[StrategyMode]:
        order = [StrategyMode.LIVE, StrategyMode.PAPER, StrategyMode.SHADOW]
        used = {s.mode for s in self.enabled_strategies()}
        return [m for m in order if m in used]
