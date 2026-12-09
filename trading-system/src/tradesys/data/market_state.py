"""Validated market state shared by strategies, the risk engine and the simulators."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from tradesys.core.instruments import FxRates, Instrument
from tradesys.core.types import Bar, Quote, RegimeState, Timeframe
from tradesys.data.history import BarSeries


class MarketState:
    """Only data that passed the integrity guard is ever written here."""

    def __init__(self, instruments: Mapping[str, Instrument], fx: FxRates, history_bars: int) -> None:
        self.instruments = instruments
        self.fx = fx
        self._history_bars = history_bars
        self.quotes: dict[str, Quote] = {}
        #: Clock time at which the latest accepted quote per symbol arrived.
        self.quote_received: dict[str, datetime] = {}
        self._series: dict[tuple[str, Timeframe], BarSeries] = {}
        self.regimes: dict[tuple[str, Timeframe], RegimeState] = {}

    def on_quote(self, quote: Quote, received_ts: datetime) -> None:
        self.quotes[quote.symbol] = quote
        self.quote_received[quote.symbol] = received_ts
        self.fx.update(quote.symbol, quote.mid)

    def on_bar(self, bar: Bar) -> None:
        self.series(bar.symbol, bar.timeframe).append(bar)
        if bar.symbol not in self.quotes:
            # Until the first quote arrives a bar close is the best conversion estimate.
            self.fx.update(bar.symbol, bar.close)

    def series(self, symbol: str, timeframe: Timeframe) -> BarSeries:
        key = (symbol, timeframe)
        series = self._series.get(key)
        if series is None:
            series = self._series[key] = BarSeries(symbol, timeframe, self._history_bars)
        return series

    def series_or_none(self, symbol: str, timeframe: Timeframe) -> BarSeries | None:
        return self._series.get((symbol, timeframe))

    def set_regime(self, state: RegimeState) -> None:
        self.regimes[(state.symbol, state.timeframe)] = state

    def regime(self, symbol: str, timeframe: Timeframe) -> RegimeState | None:
        return self.regimes.get((symbol, timeframe))

    def quote(self, symbol: str) -> Quote | None:
        return self.quotes.get(symbol)

    def mid(self, symbol: str) -> float | None:
        quote = self.quotes.get(symbol)
        if quote is not None:
            return quote.mid
        for (sym, _tf), series in self._series.items():
            if sym == symbol and series.last is not None:
                return series.last.close
        return None

    def quote_age_ms(self, symbol: str, now: datetime) -> float | None:
        received = self.quote_received.get(symbol)
        if received is None:
            return None
        return (now - received).total_seconds() * 1000.0
