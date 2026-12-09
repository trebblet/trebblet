"""OANDA v20 market data by polling.

Quotes come from the pricing snapshot endpoint (one request covers every
instrument) and closed bars from the candles endpoint.  Polling is chosen over
the streaming endpoint on purpose: a missed poll is retried, a wedged stream has
to be detected first.  At one request a second the feed stays two orders of
magnitude under the venue's rate limit.

Timestamps: a snapshot is stamped with the venue's reply time, i.e. "the price
as of now", so a quiet market does not look like a dead feed.  Staleness is then
decided by the engine from when quotes stop *arriving*.  The host clock must be
NTP-disciplined: quotes stamped more than a couple of seconds away from local
time are rejected by the integrity guard.

VERIFY on a practice account: the candle JSON shape (``complete``, ``time``,
``mid.o/h/l/c``, ``volume``) is taken from OANDA's documentation and is parsed
defensively - any surprise stops the feed (and with it new entries) rather than
feeding the strategies guesses.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from datetime import datetime, timedelta
from typing import Any

from tradesys.config.schema import FeedConfig
from tradesys.core.clock import Clock
from tradesys.core.errors import BrokerAuthError, BrokerError, DataIntegrityError
from tradesys.core.instruments import Instrument
from tradesys.core.timeutil import from_ms, iso, parse_ts, to_ms
from tradesys.core.types import Bar, Quote, Timeframe
from tradesys.data.feed import FeedItem, FeedStatus
from tradesys.data.sessions import TradingCalendar
from tradesys.execution.broker.oanda import OandaClient

log = logging.getLogger("tradesys.feed.oanda")

GRANULARITY: dict[Timeframe, str] = {
    Timeframe.M1: "M1",
    Timeframe.M5: "M5",
    Timeframe.M15: "M15",
    Timeframe.M30: "M30",
    Timeframe.H1: "H1",
    Timeframe.H4: "H4",
    Timeframe.D1: "D",
}
_MAX_CANDLES = 5_000
_CATCH_UP = 500
Sleep = Callable[[float], Awaitable[None]]


class OandaFeed:
    name = "oanda"
    finite = False

    def __init__(
        self,
        *,
        client: OandaClient,
        account_id: str,
        instruments: Mapping[str, Instrument],
        timeframe: Timeframe,
        clock: Clock,
        calendar: TradingCalendar,
        cfg: FeedConfig,
        sleep: Sleep = asyncio.sleep,
    ) -> None:
        self._client = client
        self._root = f"/v3/accounts/{account_id}"
        self._symbols = tuple(sorted(instruments))
        self._timeframe = timeframe
        self._clock = clock
        self._calendar = calendar
        self._cfg = cfg
        self._sleep = sleep
        self._closed = False
        #: Close time of the newest bar delivered (or requested as history) per symbol.
        self._last_close: dict[str, datetime] = {}
        self._retry_at: dict[str, float] = {}

    def _is_closed(self) -> bool:
        return self._closed

    # ------------------------------------------------------------------
    # candles
    # ------------------------------------------------------------------

    async def _candles(self, symbol: str, timeframe: Timeframe, params: Mapping[str, str]) -> list[Bar]:
        """Completed candles for one request, oldest first."""
        query = {"price": "M", "granularity": GRANULARITY[timeframe], **params}
        _status, payload = await self._client.request(
            "GET", f"{self._root}/instruments/{symbol}/candles", params=query
        )
        candles = payload.get("candles")
        if not isinstance(candles, list):
            raise DataIntegrityError(f"{symbol}: candle reply carries no candle list")
        span = timedelta(seconds=timeframe.seconds)
        bars: list[Bar] = []
        for candle in candles:
            try:
                if not candle["complete"]:
                    continue
                mid = candle["mid"]
                open_ts = parse_ts(candle["time"])
                bars.append(
                    Bar(
                        symbol=symbol,
                        timeframe=timeframe,
                        open_ts=open_ts,
                        close_ts=open_ts + span,
                        open=float(mid["o"]),
                        high=float(mid["h"]),
                        low=float(mid["l"]),
                        close=float(mid["c"]),
                        volume=float(candle.get("volume") or 0.0),
                        is_closed=True,
                    )
                )
            except (KeyError, TypeError, ValueError) as exc:
                raise DataIntegrityError(f"{symbol}: unexpected candle {candle!r}: {exc}") from exc
        bars.sort(key=lambda b: b.open_ts)
        return bars

    async def history(self, symbol: str, timeframe: Timeframe, count: int) -> list[Bar]:
        """The most recent ``count`` closed bars, fetched newest-first in pages."""
        collected: dict[datetime, Bar] = {}
        before: datetime | None = None
        while len(collected) < count:
            # One spare candle: the newest one is usually still forming and is dropped.
            want = min(count - len(collected) + 1, _MAX_CANDLES)
            params = {"count": str(want)}
            if before is not None:
                params["to"] = iso(before)
            page = await self._candles(symbol, timeframe, params)
            fresh = [bar for bar in page if bar.open_ts not in collected]
            if not fresh:
                break
            for bar in fresh:
                collected[bar.open_ts] = bar
            before = min(collected)
        bars = [collected[ts] for ts in sorted(collected)][-count:] if count > 0 else []
        if bars and timeframe is self._timeframe:
            self._last_close[symbol] = bars[-1].close_ts
        return bars

    # ------------------------------------------------------------------
    # polling
    # ------------------------------------------------------------------

    def _quotes(self, payload: Mapping[str, Any], now: datetime) -> list[Quote]:
        as_of = parse_ts(str(payload["time"])) if payload.get("time") else now
        quotes: list[Quote] = []
        for price in payload.get("prices") or []:
            try:
                symbol = str(price["instrument"])
                if symbol not in self._symbols or price.get("tradeable") is False:
                    continue  # a halted instrument simply goes quiet; the engine notices
                bids, asks = price.get("bids") or [], price.get("asks") or []
                if not bids or not asks:
                    continue
                quotes.append(Quote(symbol, as_of, float(bids[0]["price"]), float(asks[0]["price"])))
            except (KeyError, TypeError, ValueError) as exc:
                raise DataIntegrityError(f"unexpected price {price!r}: {exc}") from exc
        return quotes

    def _boundary(self, ts: datetime) -> datetime:
        step = self._timeframe.seconds * 1000
        return from_ms(to_ms(ts) // step * step)

    async def _due_bars(self, now: datetime) -> list[Bar]:
        """Closed bars that have appeared since the last one delivered."""
        due = self._boundary(now - timedelta(seconds=self._cfg.bar_poll_delay_s))
        mono = self._clock.monotonic()
        bars: list[Bar] = []
        for symbol in self._symbols:
            last = self._last_close.setdefault(symbol, due)
            if due <= last or mono < self._retry_at.get(symbol, 0.0):
                continue
            page = await self._candles(symbol, self._timeframe, {"from": iso(last), "count": str(_CATCH_UP)})
            fresh = [bar for bar in page if bar.open_ts >= last]
            if fresh:
                bars.extend(fresh)
                self._last_close[symbol] = fresh[-1].close_ts
                self._retry_at.pop(symbol, None)
                continue
            # Not published yet (or no price moved in that interval, in which case the venue
            # never publishes a candle).  Ask again shortly; after the timeout, only now and then.
            overdue = (now - due).total_seconds() > self._cfg.bar_poll_timeout_s
            self._retry_at[symbol] = mono + (30.0 if overdue else 1.0)
        bars.sort(key=lambda b: (b.close_ts, b.symbol))
        return bars

    async def _poll(self) -> tuple[list[FeedItem], Exception | None]:
        """One polling cycle: what was received, and what (if anything) went wrong.

        Prices that did arrive are passed on even when the candle request then fails, so
        that open positions stay marked while the link is reported as degraded.
        """
        now = self._clock.now()
        items: list[FeedItem] = []
        try:
            _status, payload = await self._client.request(
                "GET", f"{self._root}/pricing", params={"instruments": ",".join(self._symbols)}
            )
            items.extend(self._quotes(payload, now))
            if self._calendar.is_market_open(now):
                items.extend(await self._due_bars(now))
        except BrokerAuthError:
            raise
        except (BrokerError, DataIntegrityError) as exc:
            return items, exc
        return items, None

    async def stream(self) -> AsyncIterator[FeedItem]:
        connected: bool | None = None
        failures = 0
        interval = self._cfg.quote_poll_interval_s
        while not self._is_closed():
            started = self._clock.monotonic()
            items, problem = await self._poll()
            if problem is None:
                failures = 0
                if connected is not True:
                    connected = True
                    yield FeedStatus(self.name, True, self._clock.now(), "polling")
            else:
                failures += 1
                if failures <= 3 or failures % 20 == 0:  # say it, without flooding the log
                    log.warning("market data poll failed (%d in a row): %s", failures, problem)
                if failures >= 2 and connected is not False:  # one blip is not an outage
                    connected = False
                    detail = f"{type(problem).__name__}: {problem}"
                    yield FeedStatus(self.name, False, self._clock.now(), detail)
            for item in items:
                yield item
            if problem is None:
                elapsed = self._clock.monotonic() - started
                await self._sleep(max(interval - elapsed, 0.05))
            else:
                await self._sleep(min(interval * 2.0 ** min(failures, 5), 15.0))

    async def close(self) -> None:
        self._closed = True
        await self._client.close()
