"""Data-integrity guard.

Every quote and bar passes through here *before* it can update prices, history,
indicators or strategies.  The guard never repairs data: an event is accepted,
accepted for history only (``ACCEPT_LATE``), or rejected with a reason code.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from tradesys.config.schema import GuardConfig
from tradesys.core.clock import Clock
from tradesys.core.instruments import Instrument
from tradesys.core.types import Bar, Quote, Timeframe
from tradesys.data.sessions import TradingCalendar

_SCALE_ALPHA = 0.05
_MAX_GAP_SCAN = 20_000


class Verdict(StrEnum):
    ACCEPT = "ACCEPT"
    #: Valid data that arrived too late to open risk on; kept for history continuity.
    ACCEPT_LATE = "ACCEPT_LATE"
    REJECT = "REJECT"


@dataclass(frozen=True, slots=True)
class GuardResult:
    verdict: Verdict
    reason: str = ""
    detail: str = ""
    #: Base bars missing (while the market was open) immediately before this bar.
    gap_bars: int = 0

    @property
    def accepted(self) -> bool:
        return self.verdict is not Verdict.REJECT


_OK = GuardResult(Verdict.ACCEPT)


@dataclass(slots=True)
class _QuoteState:
    last_ts: datetime | None = None
    last_bid: float = 0.0
    last_ask: float = 0.0
    ref_mid: float | None = None
    scale: float | None = None
    pending: list[float] | None = None


@dataclass(slots=True)
class _BarState:
    last: Bar | None = None
    range_scale: float | None = None


class DataIntegrityGuard:
    def __init__(
        self,
        cfg: GuardConfig,
        instruments: Mapping[str, Instrument],
        clock: Clock,
        calendar: TradingCalendar,
        base_timeframe: Timeframe,
    ) -> None:
        self._cfg = cfg
        self._instruments = instruments
        self._clock = clock
        self._calendar = calendar
        self._base = base_timeframe
        self._quotes: dict[str, _QuoteState] = {}
        self._bars: dict[tuple[str, Timeframe], _BarState] = {}
        #: (symbol, reason) -> count of rejected / late events.
        self.stats: Counter[tuple[str, str]] = Counter()

    # -- helpers ------------------------------------------------------------

    def _reject(self, symbol: str, reason: str, detail: str = "") -> GuardResult:
        self.stats[(symbol, reason)] += 1
        return GuardResult(Verdict.REJECT, reason, detail)

    def last_quote_ts(self, symbol: str) -> datetime | None:
        state = self._quotes.get(symbol)
        return state.last_ts if state else None

    # -- quotes -------------------------------------------------------------

    def check_quote(self, quote: Quote) -> GuardResult:
        symbol = quote.symbol
        inst = self._instruments.get(symbol)
        if inst is None:
            return self._reject(symbol, "UNKNOWN_SYMBOL")
        bid, ask = quote.bid, quote.ask
        if not (math.isfinite(bid) and math.isfinite(ask)) or bid <= 0.0 or ask <= 0.0:
            return self._reject(symbol, "NON_POSITIVE_PRICE", f"bid={bid} ask={ask}")
        if ask < bid:
            return self._reject(symbol, "CROSSED_QUOTE", f"bid={bid} ask={ask}")
        if inst.pips(ask - bid) > self._cfg.max_spread_pips_hard:
            return self._reject(symbol, "SPREAD_ANOMALY", f"{inst.pips(ask - bid):.1f} pips")

        now = self._clock.now()
        age_ms = (now - quote.ts).total_seconds() * 1000.0
        if age_ms < -self._cfg.max_clock_skew_ms:
            return self._reject(symbol, "FUTURE_TIMESTAMP", f"{-age_ms:.0f} ms ahead of clock")
        if age_ms > self._cfg.max_feed_age_ms:
            return self._reject(symbol, "STALE_QUOTE", f"{age_ms:.0f} ms old")

        state = self._quotes.get(symbol)
        if state is None:
            state = self._quotes[symbol] = _QuoteState()
        if state.last_ts is not None:
            if quote.ts < state.last_ts:
                return self._reject(symbol, "OUT_OF_ORDER", f"{quote.ts} < {state.last_ts}")
            if quote.ts == state.last_ts and bid == state.last_bid and ask == state.last_ask:
                return self._reject(symbol, "DUPLICATE_QUOTE")

        mid = (bid + ask) / 2.0
        ref = state.ref_mid
        silent = (
            state.last_ts is None or (quote.ts - state.last_ts).total_seconds() > self._cfg.spike_reset_gap_s
        )
        if ref is not None and not silent:
            threshold = max(
                self._cfg.spike_min_pct / 100.0,
                self._cfg.spike_scale_mult * (state.scale or 0.0),
            )
            move = abs(mid / ref - 1.0)
            if move > threshold:
                pending = state.pending
                if pending and abs(mid / pending[-1] - 1.0) <= threshold:
                    pending.append(mid)
                else:
                    pending = state.pending = [mid]
                if len(pending) < self._cfg.spike_confirm_ticks:
                    return self._reject(symbol, "PRICE_SPIKE", f"{move * 100:.3f}% from {ref}")
                # Enough consistent ticks at the new level: it is a real repricing.
                self.stats[(symbol, "SPIKE_CONFIRMED")] += 1
            else:
                state.scale = (
                    move if state.scale is None else state.scale + _SCALE_ALPHA * (move - state.scale)
                )
        state.pending = None
        state.ref_mid = mid
        state.last_ts = quote.ts
        state.last_bid = bid
        state.last_ask = ask
        return _OK

    # -- bars ---------------------------------------------------------------

    def check_bar(self, bar: Bar, *, historical: bool = False) -> GuardResult:
        """Validate one bar.  ``historical`` marks warm-up data, which is old by definition."""
        symbol = bar.symbol
        if symbol not in self._instruments:
            return self._reject(symbol, "UNKNOWN_SYMBOL")
        values = (bar.open, bar.high, bar.low, bar.close)
        if not all(math.isfinite(v) and v > 0.0 for v in values):
            return self._reject(symbol, "NON_POSITIVE_PRICE", f"ohlc={values}")
        if bar.high < max(bar.open, bar.close) or bar.low > min(bar.open, bar.close) or bar.high < bar.low:
            return self._reject(symbol, "OHLC_INCONSISTENT", f"ohlc={values}")
        if not math.isfinite(bar.volume) or bar.volume < 0.0:
            return self._reject(symbol, "BAD_VOLUME", str(bar.volume))
        span = timedelta(seconds=bar.timeframe.seconds)
        if bar.close_ts <= bar.open_ts or bar.close_ts - bar.open_ts > span:
            return self._reject(symbol, "BAD_BAR_SPAN", f"{bar.open_ts}..{bar.close_ts}")

        now = self._clock.now()
        skew = timedelta(milliseconds=self._cfg.max_clock_skew_ms)
        if bar.is_closed:
            # A "closed" bar whose close lies in the future is lookahead, full stop.
            if bar.close_ts > now + skew:
                return self._reject(symbol, "FUTURE_BAR", f"closes {bar.close_ts}, now {now}")
        else:
            if bar.open_ts > now + skew:
                return self._reject(symbol, "FUTURE_BAR", f"opens {bar.open_ts}, now {now}")
            if bar.close_ts + skew < now:
                return self._reject(symbol, "STALE_FORMING_BAR", f"closed {bar.close_ts}")
            return _OK  # forming bars are never recorded, so no ordering state

        key = (symbol, bar.timeframe)
        state = self._bars.get(key)
        if state is None:
            state = self._bars[key] = _BarState()
        prev = state.last
        gap_bars = 0
        if prev is not None:
            if bar.close_ts == prev.close_ts:
                same = (bar.open, bar.high, bar.low, bar.close) == (
                    prev.open,
                    prev.high,
                    prev.low,
                    prev.close,
                )
                return self._reject(symbol, "DUPLICATE_BAR" if same else "CONFLICTING_BAR", str(bar.close_ts))
            if bar.close_ts < prev.close_ts:
                return self._reject(symbol, "OUT_OF_ORDER", f"{bar.close_ts} < {prev.close_ts}")
            if bar.open_ts < prev.close_ts:
                return self._reject(symbol, "OVERLAPPING_BAR", f"{bar.open_ts} < {prev.close_ts}")

            rng = (bar.high - bar.low) / prev.close
            jump = abs(bar.open / prev.close - 1.0)
            contiguous = bar.open_ts == prev.close_ts
            threshold = max(
                self._cfg.bar_spike_min_pct / 100.0,
                self._cfg.bar_spike_scale_mult * (state.range_scale or 0.0),
            )
            if rng > threshold or (contiguous and jump > threshold):
                return self._reject(symbol, "BAR_SPIKE", f"range {rng * 100:.2f}% jump {jump * 100:.2f}%")
            state.range_scale = (
                rng
                if state.range_scale is None
                else state.range_scale + _SCALE_ALPHA * (rng - state.range_scale)
            )
            if bar.timeframe is self._base and not contiguous:
                gap_bars = self._missing_bars(prev.close_ts, bar.open_ts, span)

        state.last = bar
        if not historical and (now - bar.close_ts).total_seconds() * 1000.0 > self._cfg.max_bar_delay_ms:
            self.stats[(symbol, "LATE_BAR")] += 1
            return GuardResult(Verdict.ACCEPT_LATE, "LATE_BAR", f"closed {bar.close_ts}", gap_bars)
        if gap_bars:
            self.stats[(symbol, "BAR_GAP")] += 1
            return GuardResult(Verdict.ACCEPT, "BAR_GAP", f"{gap_bars} bars missing", gap_bars)
        return _OK

    def _missing_bars(self, start: datetime, end: datetime, span: timedelta) -> int:
        """Count bar slots in [start, end) that fall inside market hours."""
        missing = 0
        cursor = start
        steps = 0
        while cursor < end:
            if self._calendar.is_market_open(cursor):
                missing += 1
            cursor += span
            steps += 1
            if steps >= _MAX_GAP_SCAN:
                return max(missing, self._cfg.max_gap_bars + 1)
        return missing
