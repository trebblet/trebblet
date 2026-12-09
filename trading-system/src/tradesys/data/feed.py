"""Market-data feed contract."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from tradesys.core.types import Bar, Quote, Timeframe


@dataclass(frozen=True, slots=True)
class FeedStatus:
    """Connectivity change reported by a feed (never inferred by the engine)."""

    source: str
    connected: bool
    ts: datetime
    detail: str = ""


FeedItem = Quote | Bar | FeedStatus


class MarketDataFeed(Protocol):
    """A source of raw quotes and base-timeframe bars.

    Feeds deliver data exactly as received.  Validation, staleness detection and
    aggregation belong to the engine so that they are identical for every feed.
    """

    name: str

    async def history(self, symbol: str, timeframe: Timeframe, count: int) -> list[Bar]:
        """The most recent ``count`` *closed* bars, oldest first, for warm-up."""
        ...

    def stream(self) -> AsyncIterator[FeedItem]:
        """Live items until the feed is closed."""
        ...

    async def close(self) -> None: ...
