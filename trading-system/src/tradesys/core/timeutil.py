"""Time helpers. Every timestamp inside the system is a timezone-aware UTC datetime."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)

__all__ = ["EPOCH", "UTC", "ensure_utc", "from_ms", "iso", "parse_ts", "to_ms"]


def ensure_utc(dt: datetime) -> datetime:
    """Return ``dt`` converted to UTC; naive datetimes are rejected rather than guessed at."""
    if dt.tzinfo is None:
        raise ValueError(f"naive datetime is not allowed: {dt!r}")
    return dt.astimezone(UTC)


def to_ms(dt: datetime) -> int:
    """Epoch milliseconds using exact integer arithmetic (no float rounding)."""
    delta = ensure_utc(dt) - EPOCH
    return delta.days * 86_400_000 + delta.seconds * 1000 + delta.microseconds // 1000


def from_ms(ms: int) -> datetime:
    return EPOCH + timedelta(milliseconds=ms)


def iso(dt: datetime) -> str:
    """Canonical ISO-8601 rendering with microseconds and a ``Z`` suffix."""
    return ensure_utc(dt).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _from_epoch(seconds: float) -> datetime:
    try:
        return EPOCH + timedelta(seconds=seconds)
    except (OverflowError, ValueError) as exc:  # infinite, not a number, or beyond year 9999
        raise ValueError(f"timestamp out of range: {seconds!r}") from exc


def parse_ts(value: str | int | float | datetime) -> datetime:
    """Parse an ISO-8601 / RFC-3339 string or epoch-seconds number into UTC.

    Sub-microsecond digits (venues such as OANDA send nanoseconds) are truncated.
    """
    if isinstance(value, datetime):
        return ensure_utc(value)
    if isinstance(value, bool):
        raise ValueError("bool is not a timestamp")
    if isinstance(value, int | float):
        return _from_epoch(float(value))
    text = value.strip()
    if not text:
        raise ValueError("empty timestamp")
    try:
        # Epoch seconds delivered as a string ("1700000000.000000000").
        seconds = float(text)
    except ValueError:
        pass
    else:
        return _from_epoch(seconds)
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    # Trim fractional seconds to microsecond precision.
    dot = text.find(".")
    if dot != -1:
        end = dot + 1
        while end < len(text) and text[end].isdigit():
            end += 1
        frac = text[dot + 1 : end][:6]
        text = f"{text[:dot]}.{frac}{text[end:]}" if frac else text[:dot] + text[end:]
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp has no timezone: {value!r}")
    return parsed.astimezone(UTC)
