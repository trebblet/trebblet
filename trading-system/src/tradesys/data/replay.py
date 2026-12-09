"""Historical bar files: loading, writing and time-ordered merging.

File layout: one CSV per symbol named ``<SYMBOL>_<TIMEFRAME>.csv`` with the
header ``timestamp,open,high,low,close,volume``.  ``timestamp`` is the bar's
*open* time, as ISO-8601 with a timezone or as epoch seconds.  Prices are mids.
"""

from __future__ import annotations

import csv
import heapq
from collections.abc import Iterable, Iterator, Mapping
from datetime import datetime, timedelta
from pathlib import Path

from tradesys.core.errors import DataIntegrityError
from tradesys.core.timeutil import iso, parse_ts
from tradesys.core.types import Bar, Timeframe

_HEADER = ["timestamp", "open", "high", "low", "close", "volume"]


def bar_file(directory: Path, symbol: str, timeframe: Timeframe) -> Path:
    return directory / f"{symbol}_{timeframe.value}.csv"


def load_bars_csv(path: Path, symbol: str, timeframe: Timeframe) -> list[Bar]:
    """Parse a bar file.  Structural problems raise; price sanity is the guard's job."""
    span = timedelta(seconds=timeframe.seconds)
    bars: list[Bar] = []
    try:
        handle = path.open(newline="", encoding="utf-8")
    except OSError as exc:
        raise DataIntegrityError(f"cannot read bar file {path}: {exc}") from exc
    with handle:
        reader = csv.DictReader(handle)
        missing = [c for c in _HEADER[:5] if c not in (reader.fieldnames or [])]
        if missing:
            raise DataIntegrityError(f"{path}: missing columns {missing}")
        for line_no, row in enumerate(reader, start=2):
            try:
                open_ts = parse_ts(row["timestamp"])
                bars.append(
                    Bar(
                        symbol=symbol,
                        timeframe=timeframe,
                        open_ts=open_ts,
                        close_ts=open_ts + span,
                        open=float(row["open"]),
                        high=float(row["high"]),
                        low=float(row["low"]),
                        close=float(row["close"]),
                        volume=float(row.get("volume") or 0.0),
                        is_closed=True,
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise DataIntegrityError(f"{path}:{line_no}: {exc}") from exc
    return bars


def write_bars_csv(path: Path, bars: Iterable[Bar]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(_HEADER)
        for bar in bars:
            writer.writerow([iso(bar.open_ts), bar.open, bar.high, bar.low, bar.close, bar.volume])
            count += 1
    return count


def load_directory(
    directory: Path,
    symbols: Iterable[str],
    timeframe: Timeframe,
    start: datetime | None = None,
    end: datetime | None = None,
) -> dict[str, list[Bar]]:
    """Load one file per symbol, optionally clipped to ``start <= open_ts < end``."""
    out: dict[str, list[Bar]] = {}
    for symbol in sorted(symbols):
        bars = load_bars_csv(bar_file(directory, symbol, timeframe), symbol, timeframe)
        if start is not None:
            bars = [b for b in bars if b.open_ts >= start]
        if end is not None:
            bars = [b for b in bars if b.open_ts < end]
        out[symbol] = bars
    return out


def merge_bars(series: Mapping[str, list[Bar]]) -> Iterator[Bar]:
    """Yield bars from all symbols ordered by (close time, symbol).

    The tie-break on symbol makes multi-symbol replays deterministic.
    """
    per_symbol = [
        [((bar.close_ts, symbol, i), bar) for i, bar in enumerate(series[symbol])]
        for symbol in sorted(series)
    ]
    for _key, bar in heapq.merge(*per_symbol, key=lambda item: item[0]):
        yield bar
