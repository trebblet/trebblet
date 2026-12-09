"""Trading calendar: market week, trading days, sessions and news blackouts."""

from __future__ import annotations

import bisect
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from tradesys.config.schema import (
    NewsConfig,
    RolloverConfig,
    SessionsConfig,
    SessionWindow,
    WeekBoundary,
    parse_hhmm,
)
from tradesys.core.errors import ConfigError
from tradesys.core.timeutil import UTC, parse_ts


@dataclass(frozen=True, slots=True)
class NewsEvent:
    ts: datetime
    currencies: frozenset[str]
    impact: str
    title: str


class NewsCalendar:
    """Scheduled high-impact events and the blackout window around each."""

    def __init__(
        self,
        events: Sequence[NewsEvent],
        *,
        before_min: int,
        after_min: int,
        impacts: Iterable[str],
        valid_until: datetime | None = None,
    ) -> None:
        wanted = {i.lower() for i in impacts}
        self._events = sorted((e for e in events if e.impact.lower() in wanted), key=lambda e: e.ts)
        self._times = [e.ts for e in self._events]
        self._before = timedelta(minutes=before_min)
        self._after = timedelta(minutes=after_min)
        self.valid_until = valid_until

    @classmethod
    def empty(cls) -> NewsCalendar:
        return cls([], before_min=0, after_min=0, impacts=[])

    @classmethod
    def load(cls, cfg: NewsConfig) -> NewsCalendar:
        if cfg.calendar_file is None:
            return cls([], before_min=cfg.before_min, after_min=cfg.after_min, impacts=cfg.impacts)
        return cls.from_file(cfg.calendar_file, cfg)

    @classmethod
    def from_file(cls, path: Path, cfg: NewsConfig) -> NewsCalendar:
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError) as exc:
            raise ConfigError(f"cannot load news calendar {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(f"news calendar {path} must be a mapping")
        events: list[NewsEvent] = []
        for i, item in enumerate(raw.get("events") or []):
            try:
                events.append(
                    NewsEvent(
                        ts=parse_ts(item["ts"]),
                        currencies=frozenset(str(c).upper() for c in item["currencies"]),
                        impact=str(item.get("impact", "high")),
                        title=str(item.get("title", "")),
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise ConfigError(f"news calendar {path}: event #{i} is malformed: {exc}") from exc
        valid_until = parse_ts(raw["valid_until"]) if raw.get("valid_until") else None
        return cls(
            events,
            before_min=cfg.before_min,
            after_min=cfg.after_min,
            impacts=cfg.impacts,
            valid_until=valid_until,
        )

    def __len__(self) -> int:
        return len(self._events)

    def is_stale(self, now: datetime) -> bool:
        """True once the calendar no longer covers ``now``."""
        return self.valid_until is not None and now >= self.valid_until

    def blackout(self, now: datetime, currencies: Iterable[str]) -> NewsEvent | None:
        """The event whose blackout window contains ``now`` for these currencies."""
        if not self._events:
            return None
        wanted = set(currencies)
        lo = bisect.bisect_left(self._times, now - self._after)
        hi = bisect.bisect_right(self._times, now + self._before)
        for event in self._events[lo:hi]:
            if "ALL" in event.currencies or wanted & event.currencies:
                return event
        return None


def _last_boundary(ts: datetime, boundary: WeekBoundary) -> datetime:
    tz = ZoneInfo(boundary.tz)
    at = parse_hhmm(boundary.time)
    local = ts.astimezone(tz)
    day = local.date() - timedelta(days=(local.weekday() - boundary.weekday) % 7)
    candidate = datetime.combine(day, at, tzinfo=tz)
    if candidate > ts:
        candidate = datetime.combine(day - timedelta(days=7), at, tzinfo=tz)
    return candidate.astimezone(UTC)


def _next_boundary(ts: datetime, boundary: WeekBoundary) -> datetime:
    tz = ZoneInfo(boundary.tz)
    at = parse_hhmm(boundary.time)
    last_local = _last_boundary(ts, boundary).astimezone(tz)
    # Add a calendar week in local time so the wall-clock hour survives DST changes.
    return datetime.combine(last_local.date() + timedelta(days=7), at, tzinfo=tz).astimezone(UTC)


class TradingCalendar:
    """Answers every "when" question the risk engine and the guard ask."""

    def __init__(
        self,
        sessions: SessionsConfig,
        rollover: RolloverConfig,
        news: NewsCalendar | None = None,
    ) -> None:
        self._cfg = sessions
        self._rollover_tz = ZoneInfo(rollover.tz)
        self._rollover_time: time = parse_hhmm(rollover.time)
        self._windows: dict[str, tuple[SessionWindow, ZoneInfo, time, time]] = {
            name: (w, ZoneInfo(w.tz), parse_hhmm(w.start), parse_hhmm(w.end))
            for name, w in sorted(sessions.sessions.items())
        }
        self._holidays: frozenset[date] = frozenset(sessions.holidays)
        self.news = news or NewsCalendar.empty()

    # -- trading day --------------------------------------------------------

    def prev_rollover(self, ts: datetime) -> datetime:
        """Start of the trading day containing ``ts``."""
        local = ts.astimezone(self._rollover_tz)
        day = local.date() if local.time() >= self._rollover_time else local.date() - timedelta(days=1)
        return datetime.combine(day, self._rollover_time, tzinfo=self._rollover_tz).astimezone(UTC)

    def next_rollover(self, ts: datetime) -> datetime:
        local = ts.astimezone(self._rollover_tz)
        day = local.date() + timedelta(days=1) if local.time() >= self._rollover_time else local.date()
        return datetime.combine(day, self._rollover_time, tzinfo=self._rollover_tz).astimezone(UTC)

    def trading_day(self, ts: datetime) -> date:
        """Trading date of ``ts``: the local date on which its trading day *ends*."""
        return self.next_rollover(ts).astimezone(self._rollover_tz).date()

    def financing_days(self, rollover_ts: datetime) -> int:
        """Days of financing charged at a rollover instant (spot FX settles T+2).

        Nothing on weekend rollovers; three days on Wednesday's, which carries the
        position across the weekend.
        """
        weekday = rollover_ts.astimezone(self._rollover_tz).weekday()
        if weekday >= 5:
            return 0
        return 3 if weekday == 2 else 1

    def in_rollover_blackout(self, ts: datetime) -> bool:
        before = timedelta(minutes=self._cfg.rollover_blackout_before_min)
        after = timedelta(minutes=self._cfg.rollover_blackout_after_min)
        return (self.next_rollover(ts) - ts) <= before or (ts - self.prev_rollover(ts)) < after

    # -- market week --------------------------------------------------------

    def is_market_open(self, ts: datetime) -> bool:
        if self.trading_day(ts) in self._holidays:
            return False
        return _last_boundary(ts, self._cfg.week_open) > _last_boundary(ts, self._cfg.week_close)

    def week_open_before(self, ts: datetime) -> datetime:
        return _last_boundary(ts, self._cfg.week_open)

    def week_close_after(self, ts: datetime) -> datetime:
        return _next_boundary(ts, self._cfg.week_close)

    def minutes_to_week_close(self, ts: datetime) -> float | None:
        if not self.is_market_open(ts):
            return None
        return (self.week_close_after(ts) - ts).total_seconds() / 60.0

    def minutes_since_week_open(self, ts: datetime) -> float | None:
        if not self.is_market_open(ts):
            return None
        return (ts - self.week_open_before(ts)).total_seconds() / 60.0

    # -- sessions -----------------------------------------------------------

    def active_sessions(self, ts: datetime) -> frozenset[str]:
        if not self.is_market_open(ts):
            return frozenset()
        active: set[str] = set()
        for name, (_window, tz, start, end) in self._windows.items():
            local = ts.astimezone(tz)
            now = local.time()
            if start <= end:
                inside = start <= now < end
                session_day = local.date()
            else:  # overnight window: belongs to the day it starts on
                inside = now >= start or now < end
                session_day = local.date() if now >= start else local.date() - timedelta(days=1)
            if inside and session_day.weekday() < 5:
                active.add(name)
        return frozenset(active)

    def session_start(self, name: str, ts: datetime) -> datetime | None:
        """Start of the current or most recent occurrence of session ``name``."""
        entry = self._windows.get(name)
        if entry is None:
            return None
        _window, tz, start, _end = entry
        local = ts.astimezone(tz)
        day = local.date() if local.time() >= start else local.date() - timedelta(days=1)
        return datetime.combine(day, start, tzinfo=tz).astimezone(UTC)

    # -- entry gating -------------------------------------------------------

    def entry_block_reason(self, ts: datetime) -> str | None:
        """Why the calendar forbids opening risk at ``ts`` (None when it does not)."""
        if not self.is_market_open(ts):
            return "MARKET_CLOSED"
        since_open = self.minutes_since_week_open(ts)
        if since_open is not None and since_open < self._cfg.open_buffer_min:
            return "WEEK_OPEN_BUFFER"
        to_close = self.minutes_to_week_close(ts)
        if to_close is not None and to_close <= self._cfg.close_buffer_min:
            return "WEEK_CLOSE_BUFFER"
        if self.in_rollover_blackout(ts):
            return "ROLLOVER_BLACKOUT"
        return None
