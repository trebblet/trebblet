"""Portfolio & risk engine: the hard gatekeeper.

Every :class:`~tradesys.core.types.TradeIntent` is evaluated here before the
order manager may act on it.  Controls run in a fixed order and each one leaves
a :class:`~tradesys.core.types.RiskCheck` in the decision, so the audit trail
shows exactly which control passed, scaled or refused a trade and against which
limit.

Order of evaluation for an entry
    1. intent validity             7. market regime
    2. system safe mode (halts)    8. execution quality (spread, stop geometry)
    3. strategy state / cooldown   9. volatility-adjusted position sizing
    4. position & concurrency     10. exposure, concentration, margin, heat,
    5. data freshness                 correlation caps (shrink-to-fit or reject)
    6. trading window & news      11. entry throttle

Orders that *reduce* risk skip everything that could block them: an exit is
never refused because of a halt, a session, a spread or a stale bar.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any

from tradesys.config.schema import CooldownConfig, RiskConfig, RolloutConfig, ThrottleConfig
from tradesys.core import ids
from tradesys.core.clock import Clock
from tradesys.core.decimal_util import ZERO
from tradesys.core.errors import ConversionUnavailable
from tradesys.core.instruments import Instrument
from tradesys.core.timeutil import iso, parse_ts
from tradesys.core.types import (
    ClosedTrade,
    HealthState,
    IntentType,
    OrderType,
    Regime,
    RiskAction,
    RiskCheck,
    RiskDecision,
    RolloutStage,
    Side,
    StrategyMode,
    Timeframe,
    TradeIntent,
)
from tradesys.data.market_state import MarketState
from tradesys.data.sessions import TradingCalendar
from tradesys.portfolio.ledger import Ledger
from tradesys.risk.correlation import CorrelationTracker
from tradesys.risk.exposure import Exposure, PendingEntry, build_exposure
from tradesys.risk.halts import HaltRegistry
from tradesys.risk.health import StrategyHealthMonitor

log = logging.getLogger(__name__)

#: Reject code of a verdict the gatekeeper could not reach (see :meth:`RiskEngine.evaluate`).
RISK_ENGINE_ERROR = "RISK_ENGINE_ERROR"
SLIPPAGE_TOO_HIGH = "SLIPPAGE_TOO_HIGH"

#: Limits are inclusive.  Prices and distances are binary floats, so a value that sits exactly
#: on its limit can come out a hair to either side of it; this much is not a breach.
_REL_TOLERANCE = 1e-9

#: Up to this many working entries, every combination of them filling is checked exactly.
_MAX_ENUMERATED_PENDING = 6


def _over(value: float, limit: float) -> bool:
    return value > limit + _REL_TOLERANCE * abs(limit)


def _under(value: float, limit: float) -> bool:
    return value < limit - _REL_TOLERANCE * abs(limit)


@dataclass(frozen=True, slots=True)
class StrategyProfile:
    """The facts about a strategy that the gatekeeper enforces."""

    strategy_id: str
    book: str
    mode: StrategyMode
    stage: RolloutStage
    timeframe: Timeframe
    regime_timeframe: Timeframe
    capital_weight: float
    symbol_weights: Mapping[str, float]
    risk_per_trade_pct: float | None
    max_positions: int | None
    allowed_regimes: frozenset[Regime]
    allowed_sessions: frozenset[str] | None
    cooldown: CooldownConfig
    enabled: bool = True

    @property
    def guarded(self) -> bool:
        return self.mode is StrategyMode.LIVE and self.stage is RolloutStage.GUARDED


class CooldownTracker:
    """Remembers when each strategy last got stopped out or exited per symbol."""

    def __init__(self) -> None:
        self._last_stop: dict[tuple[str, str], datetime] = {}
        self._last_exit: dict[tuple[str, str], datetime] = {}

    def on_trade(self, trade: ClosedTrade) -> None:
        key = (trade.strategy_id, trade.symbol)
        self._last_exit[key] = trade.closed_ts
        if trade.exit_reason == "stop_loss":
            self._last_stop[key] = trade.closed_ts

    def blocked_until(self, profile: StrategyProfile, symbol: str) -> datetime | None:
        key = (profile.strategy_id, symbol)
        cd = profile.cooldown
        bar_s = profile.timeframe.seconds
        until: datetime | None = None
        stop = self._last_stop.get(key)
        if stop is not None:
            wait = max(cd.bars_after_stop * bar_s, cd.seconds_after_stop)
            if wait > 0:
                until = stop + timedelta(seconds=wait)
        last_exit = self._last_exit.get(key)
        if last_exit is not None and cd.bars_after_exit > 0:
            candidate = last_exit + timedelta(seconds=cd.bars_after_exit * bar_s)
            until = candidate if until is None else max(until, candidate)
        return until

    def to_state(self) -> dict[str, Any]:
        return {
            "stop": {f"{k[0]}|{k[1]}": iso(v) for k, v in sorted(self._last_stop.items())},
            "exit": {f"{k[0]}|{k[1]}": iso(v) for k, v in sorted(self._last_exit.items())},
        }

    def load_state(self, state: dict[str, Any]) -> None:
        def parse(raw: dict[str, str]) -> dict[tuple[str, str], datetime]:
            out: dict[tuple[str, str], datetime] = {}
            for key, value in raw.items():
                sid, _, symbol = key.partition("|")
                out[(sid, symbol)] = parse_ts(value)
            return out

        self._last_stop = parse(state.get("stop") or {})
        self._last_exit = parse(state.get("exit") or {})


class EntryThrottle:
    """Caps how many entries may be approved per minute, per day and per symbol-day."""

    def __init__(self, cfg: ThrottleConfig, calendar: TradingCalendar) -> None:
        self._cfg = cfg
        self._calendar = calendar
        self._recent: deque[datetime] = deque()
        self._day: date | None = None
        self._day_count = 0
        self._symbol_count: dict[str, int] = {}

    def update_config(self, cfg: ThrottleConfig) -> None:
        self._cfg = cfg

    def _roll(self, now: datetime) -> None:
        day = self._calendar.trading_day(now)
        if day != self._day:
            self._day = day
            self._day_count = 0
            self._symbol_count = {}
        cutoff = now - timedelta(seconds=60)
        while self._recent and self._recent[0] <= cutoff:
            self._recent.popleft()

    def check(self, symbol: str, now: datetime) -> tuple[str, float, float] | None:
        """None when allowed; otherwise (code, value, limit)."""
        self._roll(now)
        if len(self._recent) >= self._cfg.max_entries_per_minute:
            return "THROTTLE_PER_MINUTE", float(len(self._recent)), float(self._cfg.max_entries_per_minute)
        if self._day_count >= self._cfg.max_entries_per_day:
            return "THROTTLE_PER_DAY", float(self._day_count), float(self._cfg.max_entries_per_day)
        count = self._symbol_count.get(symbol, 0)
        if count >= self._cfg.max_entries_per_symbol_per_day:
            return "THROTTLE_PER_SYMBOL_DAY", float(count), float(self._cfg.max_entries_per_symbol_per_day)
        return None

    def record(self, symbol: str, now: datetime) -> None:
        self._roll(now)
        self._recent.append(now)
        self._day_count += 1
        self._symbol_count[symbol] = self._symbol_count.get(symbol, 0) + 1


class _Trace:
    """Collects check outcomes in evaluation order."""

    __slots__ = ("checks",)

    def __init__(self) -> None:
        self.checks: list[RiskCheck] = []

    def ok(
        self,
        name: str,
        detail: str = "",
        value: float | None = None,
        limit: float | None = None,
        multiplier: float = 1.0,
    ) -> None:
        self.checks.append(RiskCheck(name, True, "OK", detail, value, limit, multiplier))

    def fail(
        self, name: str, code: str, detail: str = "", value: float | None = None, limit: float | None = None
    ) -> tuple[str, str]:
        self.checks.append(RiskCheck(name, False, code, detail, value, limit))
        return code, detail or code


class RiskEngine:
    def __init__(
        self,
        *,
        book: str,
        risk: RiskConfig,
        rollout: RolloutConfig,
        policy_version: str,
        ledger: Ledger,
        market: MarketState,
        instruments: Mapping[str, Instrument],
        calendar: TradingCalendar,
        halts: HaltRegistry,
        health: StrategyHealthMonitor,
        correlation: CorrelationTracker,
        clock: Clock,
        pending_entries: Callable[[], Sequence[PendingEntry]],
        exit_working: Callable[[str, str], bool],
        max_spread_pips: Mapping[str, float] | None = None,
    ) -> None:
        self.book = book
        self._risk = risk
        self._rollout = rollout
        self._version = policy_version
        self._ledger = ledger
        self._market = market
        self._instruments = instruments
        self._calendar = calendar
        self._halts = halts
        self._health = health
        self._corr = correlation
        self._clock = clock
        self._pending = pending_entries
        self._exit_working = exit_working
        self._max_spread = dict(max_spread_pips or {})
        self.cooldowns = CooldownTracker()
        self.throttle = EntryThrottle(risk.throttle, calendar)

    def update_policy(self, risk: RiskConfig, rollout: RolloutConfig, policy_version: str) -> None:
        """Hot-reload entry point; takes effect for the next intent."""
        self._risk = risk
        self._rollout = rollout
        self._version = policy_version
        self.throttle.update_config(risk.throttle)

    @property
    def policy_version(self) -> str:
        return self._version

    def exposure(self) -> Exposure:
        return build_exposure(
            self._ledger,
            self._pending(),
            self._market,
            self._instruments,
            default_stop_pct=self._risk.sizing.max_stop_pct,
        )

    def record_entry(self, intent: TradeIntent) -> None:
        """Count an approved entry against the throttle once its order is created."""
        self.throttle.record(intent.symbol, self._clock.now())

    # -- public -------------------------------------------------------------

    def evaluate(self, intent: TradeIntent, profile: StrategyProfile) -> RiskDecision:
        """Approve, resize or reject ``intent``.  Always returns a verdict.

        A check that blows up has not approved anything: the intent is rejected
        with :data:`RISK_ENGINE_ERROR` instead of the error escaping and taking
        the rest of the bar's intents with it.
        """
        if profile.strategy_id != intent.strategy_id or profile.book != self.book:
            raise ValueError("intent routed to the wrong book or profile")
        try:
            if intent.intent_type is IntentType.ENTRY:
                return self._evaluate_entry(intent, profile)
            if intent.intent_type in (IntentType.EXIT, IntentType.REDUCE):
                return self._evaluate_exit(intent)
            return self._evaluate_modify(intent)
        except Exception as exc:
            log.exception(
                "risk evaluation failed; intent rejected",
                extra={
                    "book": self.book,
                    "intent_id": intent.intent_id,
                    "correlation_id": intent.correlation_id,
                    "strategy_id": intent.strategy_id,
                    "symbol": intent.symbol,
                },
            )
            trace = _Trace()
            failure = trace.fail("gatekeeper", RISK_ENGINE_ERROR, f"{type(exc).__name__}: {exc}")
            return self._reject(intent, trace, failure)

    # -- decision builders --------------------------------------------------

    def _decision(
        self,
        intent: TradeIntent,
        trace: _Trace,
        action: RiskAction,
        *,
        approved: Decimal = ZERO,
        requested: Decimal = ZERO,
        risk_amount: float = 0.0,
        reference: Decimal | None = None,
        stop: Decimal | None = None,
        take_profit: Decimal | None = None,
        code: str | None = None,
        reason: str = "",
        equity: float = 0.0,
    ) -> RiskDecision:
        return RiskDecision(
            decision_id=ids.decision_id(intent.intent_id, self.book),
            intent_id=intent.intent_id,
            book=self.book,
            strategy_id=intent.strategy_id,
            symbol=intent.symbol,
            ts=self._clock.now(),
            action=action,
            side=intent.side,
            approved_qty=approved,
            requested_qty=requested,
            risk_amount=risk_amount,
            reference_price=reference,
            stop_loss=stop,
            take_profit=take_profit,
            checks=tuple(trace.checks),
            reject_code=code,
            reason=reason,
            equity=equity,
            policy_version=self._version,
        )

    def _reject(
        self,
        intent: TradeIntent,
        trace: _Trace,
        failure: tuple[str, str],
        equity: float = 0.0,
        requested: Decimal = ZERO,
    ) -> RiskDecision:
        code, detail = failure
        return self._decision(
            intent, trace, RiskAction.REJECTED, code=code, reason=detail, equity=equity, requested=requested
        )

    # -- entries ------------------------------------------------------------

    def _evaluate_entry(self, intent: TradeIntent, profile: StrategyProfile) -> RiskDecision:
        t = _Trace()
        now = self._clock.now()
        cfg = self._risk
        symbol = intent.symbol
        side = intent.side
        sign = side.sign
        equity = float(self._ledger.equity())

        # 1. intent validity -------------------------------------------------
        inst = self._instruments.get(symbol)
        if inst is None or symbol not in profile.symbol_weights:
            return self._reject(
                intent,
                t,
                t.fail("intent", "UNKNOWN_SYMBOL", f"{symbol} is not traded by this strategy"),
                equity,
            )
        stop_f = intent.stop_loss
        if stop_f is None or not math.isfinite(stop_f) or stop_f <= 0.0:
            return self._reject(
                intent, t, t.fail("intent", "MISSING_STOP", "an entry must carry a protective stop"), equity
            )
        entry_f = intent.entry_price
        if intent.order_type is not OrderType.MARKET and (
            entry_f is None or not math.isfinite(entry_f) or entry_f <= 0.0
        ):
            return self._reject(
                intent, t, t.fail("intent", "MISSING_ENTRY_PRICE", "resting entries need a price"), equity
            )
        if not (0.0 < intent.confidence <= 1.0):
            return self._reject(
                intent, t, t.fail("intent", "BAD_CONFIDENCE", f"confidence {intent.confidence}"), equity
            )
        take_f = intent.take_profit
        if take_f is not None and (not math.isfinite(take_f) or take_f <= 0.0):
            return self._reject(intent, t, t.fail("intent", "BAD_TAKE_PROFIT", str(take_f)), equity)
        t.ok("intent")

        # 2. system safe mode ------------------------------------------------
        halt = self._halts.blocking(self.book, intent.strategy_id, symbol)
        if halt is not None:
            return self._reject(
                intent,
                t,
                t.fail("system_state", "HALTED", f"{halt.level.name} [{halt.key}] {halt.reason}"),
                equity,
            )
        t.ok("system_state")

        # 3. strategy state --------------------------------------------------
        if not profile.enabled:
            return self._reject(intent, t, t.fail("strategy_state", "STRATEGY_DISABLED"), equity)
        health_state = self._health.state(intent.strategy_id)
        if health_state is HealthState.QUARANTINED:
            reasons = "; ".join(self._health.reasons(intent.strategy_id))
            return self._reject(intent, t, t.fail("strategy_state", "STRATEGY_QUARANTINED", reasons), equity)
        until = self.cooldowns.blocked_until(profile, symbol)
        if until is not None and now < until:
            return self._reject(
                intent, t, t.fail("strategy_state", "COOLDOWN", f"until {iso(until)}"), equity
            )
        t.ok("strategy_state", health_state.value)

        # 4. positions and concurrency ----------------------------------------
        exposure = self.exposure()
        if exposure.unpriced:
            return self._reject(
                intent,
                t,
                t.fail("positions", "EXPOSURE_UNPRICED", f"cannot value {sorted(set(exposure.unpriced))}"),
                equity,
            )
        key = (intent.strategy_id, symbol)
        if key in exposure.open_keys:
            return self._reject(intent, t, t.fail("positions", "POSITION_EXISTS"), equity)
        if key in exposure.pending_keys:
            return self._reject(intent, t, t.fail("positions", "ENTRY_ALREADY_WORKING"), equity)
        ecfg = cfg.exposure
        if not ecfg.allow_opposing_positions and exposure.symbol_net.get(symbol, 0.0) * sign < 0.0:
            return self._reject(
                intent,
                t,
                t.fail("positions", "OPPOSING_POSITION", "another strategy holds the opposite side"),
                equity,
            )
        total = exposure.count_total()
        if total >= ecfg.max_open_positions:
            return self._reject(
                intent,
                t,
                t.fail(
                    "positions", "MAX_POSITIONS", value=float(total), limit=float(ecfg.max_open_positions)
                ),
                equity,
            )
        per_strategy_limit = min(
            ecfg.max_positions_per_strategy, profile.max_positions or ecfg.max_positions_per_strategy
        )
        per_strategy = exposure.count_strategy(intent.strategy_id)
        if per_strategy >= per_strategy_limit:
            return self._reject(
                intent,
                t,
                t.fail(
                    "positions",
                    "MAX_POSITIONS_STRATEGY",
                    value=float(per_strategy),
                    limit=float(per_strategy_limit),
                ),
                equity,
            )
        per_symbol = exposure.count_symbol(symbol)
        if per_symbol >= ecfg.max_positions_per_symbol:
            return self._reject(
                intent,
                t,
                t.fail(
                    "positions",
                    "MAX_POSITIONS_SYMBOL",
                    value=float(per_symbol),
                    limit=float(ecfg.max_positions_per_symbol),
                ),
                equity,
            )
        t.ok("positions", value=float(total), limit=float(ecfg.max_open_positions))

        # 5. data freshness ---------------------------------------------------
        quote = self._market.quote(symbol)
        age_ms = self._market.quote_age_ms(symbol, now)
        if quote is None or age_ms is None:
            return self._reject(intent, t, t.fail("data", "NO_QUOTE", "no validated quote yet"), equity)
        fcfg = cfg.filters
        if age_ms > fcfg.max_quote_age_ms:
            return self._reject(
                intent,
                t,
                t.fail("data", "STALE_QUOTE", value=age_ms, limit=float(fcfg.max_quote_age_ms)),
                equity,
            )
        intent_age_ms = (now - intent.bar_close_ts).total_seconds() * 1000.0
        if intent_age_ms > fcfg.max_intent_age_ms:
            return self._reject(
                intent,
                t,
                t.fail(
                    "data",
                    "STALE_INTENT",
                    "the decision bar is too old to act on",
                    value=intent_age_ms,
                    limit=float(fcfg.max_intent_age_ms),
                ),
                equity,
            )
        t.ok("data", value=age_ms, limit=float(fcfg.max_quote_age_ms))

        # 6. trading window ---------------------------------------------------
        block = self._calendar.entry_block_reason(now)
        if block is not None:
            return self._reject(intent, t, t.fail("session", block), equity)
        sessions = self._calendar.active_sessions(now)
        if profile.allowed_sessions is not None and not (profile.allowed_sessions & sessions):
            return self._reject(
                intent,
                t,
                t.fail(
                    "session",
                    "SESSION_NOT_ALLOWED",
                    f"active {sorted(sessions)}, allowed {sorted(profile.allowed_sessions)}",
                ),
                equity,
            )
        currencies = {inst.quote_ccy} | ({inst.base_ccy} if inst.base_is_currency else set())
        news = self._calendar.news.blackout(now, currencies)
        if news is not None:
            return self._reject(
                intent, t, t.fail("session", "NEWS_BLACKOUT", f"{news.title} at {iso(news.ts)}"), equity
            )
        t.ok("session", ",".join(sorted(sessions)))

        # 7. regime -----------------------------------------------------------
        regime = self._market.regime(symbol, profile.regime_timeframe)
        if regime is None or regime.regime is Regime.UNKNOWN:
            return self._reject(
                intent, t, t.fail("regime", "REGIME_UNKNOWN", "classifier is not warmed up"), equity
            )
        if regime.regime not in profile.allowed_regimes:
            return self._reject(
                intent,
                t,
                t.fail("regime", "REGIME_NOT_ALLOWED", f"{regime.regime.value}: {regime.reason}"),
                equity,
            )
        t.ok("regime", regime.regime.value)

        # 8. execution quality --------------------------------------------------
        spread = quote.ask - quote.bid
        spread_pips = inst.pips(spread)
        max_spread = self._max_spread.get(symbol, fcfg.max_spread_pips)
        if _over(spread_pips, max_spread):
            return self._reject(
                intent, t, t.fail("execution", "SPREAD_TOO_WIDE", value=spread_pips, limit=max_spread), equity
            )
        market_price = quote.ask if side is Side.BUY else quote.bid
        if intent.order_type is OrderType.MARKET:
            ref_f = market_price
        else:
            assert entry_f is not None
            ref_f = entry_f
            if intent.order_type is OrderType.STOP and (ref_f - market_price) * sign <= 0.0:
                return self._reject(
                    intent,
                    t,
                    t.fail("execution", "ENTRY_PRICE_INVALID", "a stop entry must lie beyond the market"),
                    equity,
                )
            if intent.order_type is OrderType.LIMIT and (ref_f - market_price) * sign > 0.0:
                # A marketable limit would fill immediately at the limit or better.
                ref_f = market_price
        stop_distance = (ref_f - stop_f) * sign
        if stop_distance <= 0.0:
            return self._reject(
                intent,
                t,
                t.fail("execution", "STOP_WRONG_SIDE", f"stop {stop_f} vs entry {ref_f} for {side.value}"),
                equity,
            )
        scfg = cfg.sizing
        min_distance = max(inst.from_pips(scfg.min_stop_pips), scfg.min_stop_spread_mult * spread)
        if _under(stop_distance, min_distance):
            return self._reject(
                intent,
                t,
                t.fail(
                    "execution",
                    "STOP_TOO_TIGHT",
                    value=inst.pips(stop_distance),
                    limit=inst.pips(min_distance),
                ),
                equity,
            )
        if _over(stop_distance, ref_f * scfg.max_stop_pct / 100.0):
            return self._reject(
                intent,
                t,
                t.fail(
                    "execution",
                    "STOP_TOO_WIDE",
                    value=stop_distance / ref_f * 100.0,
                    limit=scfg.max_stop_pct,
                ),
                equity,
            )
        ratio = spread / stop_distance
        if _over(ratio, fcfg.max_spread_to_stop_ratio):
            return self._reject(
                intent,
                t,
                t.fail("execution", "SPREAD_VS_STOP", value=ratio, limit=fcfg.max_spread_to_stop_ratio),
                equity,
            )
        if take_f is not None and (take_f - ref_f) * sign <= 0.0:
            return self._reject(
                intent,
                t,
                t.fail("execution", "TAKE_PROFIT_WRONG_SIDE", f"target {take_f} vs entry {ref_f}"),
                equity,
            )
        # Recent means recent: the filter needs a few fills to go on and forgets them after the
        # lookback, so a strategy it has stopped is let back in without anybody having to act.
        recent_slip = self._health.recent_slippage_pips(
            intent.strategy_id,
            lookback_s=fcfg.slippage_lookback_hours * 3600.0,
            min_trades=fcfg.slippage_min_trades,
        )
        if recent_slip is not None and _over(recent_slip, fcfg.max_slippage_pips):
            return self._reject(
                intent,
                t,
                t.fail("execution", SLIPPAGE_TOO_HIGH, value=recent_slip, limit=fcfg.max_slippage_pips),
                equity,
            )
        t.ok("execution", f"spread {spread_pips:.2f} pips", value=spread_pips, limit=max_spread)

        # 9. sizing -------------------------------------------------------------
        if equity <= 0.0:
            return self._reject(intent, t, t.fail("sizing", "NO_EQUITY", value=equity), equity)
        try:
            rate = self._market.fx.rate(inst.quote_ccy, self._ledger.account_ccy)
        except ConversionUnavailable as exc:
            return self._reject(intent, t, t.fail("sizing", "NO_CONVERSION_RATE", str(exc)), equity)
        contract = float(inst.contract_size)
        bucket = equity * profile.capital_weight
        weight = profile.symbol_weights[symbol]
        risk_pct = (
            profile.risk_per_trade_pct if profile.risk_per_trade_pct is not None else scfg.risk_per_trade_pct
        )
        risk_amount = bucket * weight * risk_pct / 100.0
        t.ok(
            "sizing_base",
            f"bucket {bucket:.2f} x weight {weight:g} x {risk_pct:g}%",
            value=risk_amount,
        )

        # The ceiling bounds the full-size trade.  The multipliers cut down from there, so a
        # degraded, stressed or guarded strategy is always smaller than it would be at full standing.
        risk_ceiling = equity * scfg.max_risk_per_trade_pct_equity / 100.0
        if risk_amount > risk_ceiling:
            t.ok("risk_ceiling", "clipped to the per-trade ceiling", value=risk_ceiling, limit=risk_ceiling)
            risk_amount = risk_ceiling

        def scale(name: str, multiplier: float, detail: str) -> None:
            nonlocal risk_amount
            if multiplier < 1.0:
                risk_amount *= multiplier
                t.ok(name, detail, value=risk_amount, multiplier=multiplier)

        scale("confidence", intent.confidence, "strategy conviction")
        scale("health", self._health.multiplier(intent.strategy_id), f"strategy is {health_state.value}")
        if cfg.correlation.enabled:
            mean_corr = self._corr.mean_abs()
            scale(
                "correlation_stress",
                self._corr.stress_multiplier(),
                f"mean |corr| {mean_corr if mean_corr is not None else float('nan'):.2f}",
            )
        if profile.guarded:
            scale("guarded_stage", self._rollout.guarded.risk_multiplier, "guarded live sizing")

        loss_per_unit = (stop_distance + inst.from_pips(scfg.slippage_allowance_pips)) * contract * rate
        requested = inst.qty_floor(risk_amount / loss_per_unit)
        if requested < inst.min_qty:
            return self._reject(
                intent,
                t,
                t.fail(
                    "sizing",
                    "SIZE_BELOW_MINIMUM",
                    "risk budget is smaller than one minimum lot",
                    value=float(requested),
                    limit=float(inst.min_qty),
                ),
                equity,
                requested,
            )
        t.ok(
            "sizing",
            f"risk {risk_amount:.2f} over {inst.pips(stop_distance):.1f} pips",
            value=float(requested),
        )

        # 10. caps ----------------------------------------------------------------
        unit_notional = ref_f * contract * rate
        caps: list[tuple[str, str, float]] = []

        def cap_notional(name: str, code: str, room: float) -> None:
            caps.append((name, code, room / unit_notional))

        def cap_risk(name: str, code: str, room: float) -> None:
            caps.append((name, code, room / loss_per_unit))

        cap_notional("trade_leverage", "MAX_TRADE_LEVERAGE", scfg.max_trade_leverage * equity)
        cap_notional(
            "capital_bucket",
            "CAPITAL_BUCKET",
            bucket * weight * ecfg.bucket_leverage - exposure.bucket.get(key, 0.0),
        )
        cap_notional(
            "symbol_exposure",
            "MAX_SYMBOL_EXPOSURE",
            ecfg.max_symbol_leverage * equity - exposure.symbol_gross.get(symbol, 0.0),
        )
        if inst.group:
            group_cap = ecfg.max_group_leverage.get(inst.group, ecfg.default_group_leverage)
            cap_notional(
                "group_exposure",
                "MAX_GROUP_EXPOSURE",
                group_cap * equity - exposure.group.get(inst.group, 0.0),
            )
        account = self._ledger.account_ccy
        if inst.base_ccy != account:
            cap_notional(
                "currency_exposure",
                "MAX_CURRENCY_EXPOSURE",
                ecfg.max_currency_leverage * equity - exposure.worst_currency(inst.base_ccy, sign),
            )
        if inst.base_is_currency and inst.quote_ccy != account:
            cap_notional(
                "currency_exposure",
                "MAX_CURRENCY_EXPOSURE",
                ecfg.max_currency_leverage * equity - exposure.worst_currency(inst.quote_ccy, -sign),
            )
        cap_notional(
            "gross_exposure", "MAX_GROSS_EXPOSURE", ecfg.max_gross_leverage * equity - exposure.gross
        )
        cap_notional(
            "net_exposure", "MAX_NET_EXPOSURE", ecfg.max_net_leverage * equity - exposure.worst_net(sign)
        )
        cap_notional(
            "margin",
            "MAX_MARGIN_UTILIZATION",
            (ecfg.max_margin_utilization * equity - exposure.margin_used) / float(inst.margin_rate),
        )
        caps.append(("instrument_max", "INSTRUMENT_MAX_QTY", float(inst.max_qty)))
        if profile.guarded and self._rollout.guarded.max_qty is not None:
            caps.append(("guarded_max_qty", "GUARDED_MAX_QTY", float(self._rollout.guarded.max_qty)))
        cap_risk(
            "portfolio_heat", "MAX_OPEN_RISK", ecfg.max_open_risk_pct / 100.0 * equity - exposure.open_risk
        )
        if cfg.correlation.enabled:
            cluster_room, portfolio_room = self._correlation_rooms(symbol, sign, exposure, equity)
            cap_risk("correlated_cluster", "MAX_CLUSTER_RISK", cluster_room)
            cap_risk("portfolio_risk", "MAX_PORTFOLIO_RISK", portfolio_room)

        requested_f = float(requested)
        binding: tuple[str, str, float] | None = None
        for name, code, cap_qty in caps:
            passed = cap_qty >= requested_f
            if passed:
                t.ok(name, value=requested_f, limit=cap_qty)
            else:
                t.checks.append(RiskCheck(name, False, code, "cap is binding", requested_f, cap_qty))
                if binding is None or cap_qty < binding[2]:
                    binding = (name, code, cap_qty)

        approved = requested
        action = RiskAction.APPROVED
        if binding is not None:
            name, code, cap_qty = binding
            fitted = inst.qty_floor(max(cap_qty, 0.0))
            too_small = fitted < inst.min_qty or float(fitted) < ecfg.min_fit_ratio * requested_f
            if not ecfg.shrink_to_fit or too_small:
                return self._reject(
                    intent,
                    t,
                    (
                        code,
                        f"{name} leaves room for {float(fitted):g} of the requested {requested_f:g} units",
                    ),
                    equity,
                    requested,
                )
            approved = fitted
            action = RiskAction.RESIZED

        # 11. throttle ----------------------------------------------------------------
        throttled = self.throttle.check(symbol, now)
        if throttled is not None:
            code, value, limit = throttled
            return self._reject(
                intent, t, t.fail("throttle", code, value=value, limit=limit), equity, requested
            )
        t.ok("throttle")

        return self._decision(
            intent,
            t,
            action,
            approved=approved,
            requested=requested,
            risk_amount=float(approved) * loss_per_unit,
            reference=inst.price(ref_f),
            stop=inst.price(stop_f),
            take_profit=inst.price(take_f) if take_f is not None else None,
            reason="resized to fit caps" if action is RiskAction.RESIZED else "approved",
            equity=equity,
        )

    def _correlation_rooms(
        self, symbol: str, direction: int, exposure: Exposure, equity: float
    ) -> tuple[float, float]:
        """Risk still available inside the correlated cluster and the whole portfolio.

        Portfolio risk is ``sqrt(r' C r)`` over signed risk-to-stop amounts.  Adding
        a trade of risk ``x`` gives ``x^2 + 2bx + c``, which is solved for the
        largest ``x`` that keeps the total under the limit.

        A working entry may fill or not, and one that would offset the rest hedges
        nothing until it does.  The portfolio room is therefore the smallest over
        every combination of working entries filling.
        """
        cfg = self._risk.correlation
        legs = exposure.legs
        count = len(legs)
        cluster = 0.0
        toward: list[float] = []  # each leg's risk as it stacks onto the new trade
        for leg in legs:
            rho = (
                1.0
                if leg.symbol == symbol
                else self._corr.corr_or_worst(symbol, leg.symbol, direction * leg.direction)
            )
            signed = rho * leg.direction * direction
            if abs(rho) >= cfg.cluster_threshold and signed > 0.0:
                cluster += leg.risk
            toward.append(signed * leg.risk)
        cross = [[0.0] * count for _ in range(count)]
        for i, first in enumerate(legs):
            cross[i][i] = first.risk * first.risk
            for j in range(i + 1, count):
                second = legs[j]
                rho = (
                    1.0
                    if first.symbol == second.symbol
                    else self._corr.corr_or_worst(
                        first.symbol, second.symbol, first.direction * second.direction
                    )
                )
                cross[i][j] = cross[j][i] = (
                    rho * first.direction * second.direction * first.risk * second.risk
                )

        def room(members: Sequence[int], limit: float) -> float:
            if limit <= 0.0:
                return 0.0
            b = sum(toward[i] for i in members)
            c = sum(cross[i][j] for i in members for j in members)
            disc = b * b - c + limit * limit
            return max(-b + math.sqrt(disc), 0.0) if disc >= 0.0 else 0.0

        limit = cfg.max_portfolio_risk_pct / 100.0 * equity
        held = [i for i, leg in enumerate(legs) if not leg.pending]
        working = [i for i, leg in enumerate(legs) if leg.pending]
        if len(working) <= _MAX_ENUMERATED_PENDING:
            portfolio_room = min(
                room([*held, *filling], limit)
                for size in range(len(working) + 1)
                for filling in itertools.combinations(working, size)
            )
        else:
            # Too many combinations to walk: charge each working entry as if it stacked fully
            # on everything else, which no combination can exceed.
            portfolio_room = room(held, limit - sum(legs[i].risk for i in working))
        cluster_room = cfg.max_cluster_risk_pct / 100.0 * equity - cluster
        return cluster_room, portfolio_room

    # -- exits ----------------------------------------------------------------

    def _evaluate_exit(self, intent: TradeIntent) -> RiskDecision:
        t = _Trace()
        equity = float(self._ledger.equity())
        pos = self._ledger.position(intent.strategy_id, intent.symbol)
        if pos is None:
            return self._reject(intent, t, t.fail("position", "NO_POSITION", "nothing to close"), equity)
        expected_side = Side.SELL if pos.qty > ZERO else Side.BUY
        if intent.side is not expected_side:
            return self._reject(
                intent,
                t,
                t.fail("position", "EXIT_WRONG_SIDE", f"position is {pos.side}, exit {intent.side}"),
                equity,
            )
        if self._exit_working(intent.strategy_id, intent.symbol):
            return self._reject(
                intent,
                t,
                t.fail("position", "EXIT_ALREADY_WORKING", "an exit order is already in flight"),
                equity,
            )
        qty = abs(pos.qty)
        if intent.intent_type is IntentType.REDUCE:
            fraction = intent.reduce_fraction
            if fraction is None or not (0.0 < fraction < 1.0):
                return self._reject(
                    intent, t, t.fail("position", "BAD_REDUCE_FRACTION", str(fraction)), equity
                )
            inst = self._instruments[intent.symbol]
            part = inst.qty_floor(float(qty) * fraction)
            if part < inst.min_qty:
                return self._reject(
                    intent,
                    t,
                    t.fail(
                        "position",
                        "REDUCE_BELOW_MINIMUM",
                        "the fraction is less than one minimum lot",
                        value=float(part),
                        limit=float(inst.min_qty),
                    ),
                    equity,
                )
            if qty - part < inst.min_qty:
                # What is left could not be traded on its own: close it rather than strand it.
                t.ok(
                    "reduce_remainder",
                    "the remainder would be below the minimum lot; closing in full",
                    value=float(qty - part),
                    limit=float(inst.min_qty),
                )
            else:
                qty = part
        t.ok("position", "risk-reducing orders bypass entry gates", value=float(qty))
        return self._decision(
            intent,
            t,
            RiskAction.APPROVED,
            approved=qty,
            requested=qty,
            reference=pos.mark_price,
            stop=pos.stop_loss,
            take_profit=pos.take_profit,
            reason="exit approved",
            equity=equity,
        )

    def _evaluate_modify(self, intent: TradeIntent) -> RiskDecision:
        """Protection may be tightened, never loosened, and never placed through the market."""
        t = _Trace()
        equity = float(self._ledger.equity())
        pos = self._ledger.position(intent.strategy_id, intent.symbol)
        if pos is None:
            return self._reject(intent, t, t.fail("position", "NO_POSITION", "nothing to protect"), equity)
        inst = self._instruments[intent.symbol]
        quote = self._market.quote(intent.symbol)
        if quote is None:
            return self._reject(intent, t, t.fail("data", "NO_QUOTE"), equity)
        if intent.stop_loss is None and intent.take_profit is None:
            return self._reject(intent, t, t.fail("intent", "NOTHING_TO_MODIFY"), equity)
        for name, code, level in (
            ("stop", "BAD_STOP", intent.stop_loss),
            ("target", "BAD_TAKE_PROFIT", intent.take_profit),
        ):
            if level is not None and (not math.isfinite(level) or level <= 0.0):
                return self._reject(
                    intent, t, t.fail("intent", code, f"{name} {level} is not a price"), equity
                )
        direction = 1 if pos.qty > ZERO else -1
        exit_price = quote.bid if direction > 0 else quote.ask
        min_distance = max(
            inst.from_pips(self._risk.sizing.min_stop_pips) * 0.5,
            self._risk.sizing.min_stop_spread_mult * (quote.ask - quote.bid) * 0.5,
        )
        new_stop = pos.stop_loss
        if intent.stop_loss is not None:
            candidate = inst.price(intent.stop_loss)
            if (exit_price - float(candidate)) * direction < min_distance:
                return self._reject(
                    intent,
                    t,
                    t.fail("protection", "STOP_TOO_CLOSE", f"stop {candidate} vs market {exit_price}"),
                    equity,
                )
            if pos.stop_loss is not None and (candidate - pos.stop_loss) * direction < ZERO:
                return self._reject(
                    intent,
                    t,
                    t.fail(
                        "protection",
                        "STOP_WIDENING_REFUSED",
                        f"{pos.stop_loss} -> {candidate} would increase risk",
                    ),
                    equity,
                )
            new_stop = candidate
        new_take = pos.take_profit
        if intent.take_profit is not None:
            candidate = inst.price(intent.take_profit)
            if (float(candidate) - exit_price) * direction <= 0.0:
                return self._reject(
                    intent,
                    t,
                    t.fail(
                        "protection", "TAKE_PROFIT_WRONG_SIDE", f"target {candidate} vs market {exit_price}"
                    ),
                    equity,
                )
            new_take = candidate
        if new_stop == pos.stop_loss and new_take == pos.take_profit:
            return self._reject(
                intent, t, t.fail("protection", "NO_CHANGE", "protection already at that level"), equity
            )
        t.ok("protection", "tightening only")
        return self._decision(
            intent,
            t,
            RiskAction.APPROVED,
            approved=abs(pos.qty),
            requested=abs(pos.qty),
            reference=inst.price(exit_price),
            stop=new_stop,
            take_profit=new_take,
            reason="protection update approved",
            equity=equity,
        )
