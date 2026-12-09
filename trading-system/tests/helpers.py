"""Shared builders for tests."""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any

from tradesys.config.loader import parse_config
from tradesys.config.schema import AppConfig
from tradesys.core.types import Bar, Quote, Timeframe

#: A Tuesday inside the London session, far from the rollover and the week boundaries.
T0 = datetime(2026, 3, 10, 9, 0, tzinfo=UTC)


def base_config_dict() -> dict[str, Any]:
    return {
        "system": {"account_currency": "USD", "data_dir": "var", "client_id_prefix": "ts"},
        "instruments": [
            {
                "symbol": "EUR_USD",
                "pip_size": "0.0001",
                "price_precision": 5,
                "group": "usd_majors",
                "sim": {"spread_pips": 1.0, "slippage_pips": 0.0},
            },
            {
                "symbol": "GBP_USD",
                "pip_size": "0.0001",
                "price_precision": 5,
                "group": "usd_majors",
                "sim": {"spread_pips": 1.0, "slippage_pips": 0.0},
            },
            {
                "symbol": "USD_JPY",
                "pip_size": "0.01",
                "price_precision": 3,
                "group": "jpy",
                "sim": {"spread_pips": 1.0, "slippage_pips": 0.0},
            },
        ],
        "data": {
            "base_timeframe": "M5",
            "timeframes": ["M15", "H1"],
            "history_bars": 500,
            "warmup_base_bars": 0,
        },
        "strategies": [
            {
                "id": "trend",
                "type": "trend_following",
                "mode": "paper",
                "timeframe": "M15",
                "symbols": {"EUR_USD": 1.0, "GBP_USD": 1.0, "USD_JPY": 1.0},
                "capital_weight": 0.5,
            },
            {
                "id": "meanrev",
                "type": "mean_reversion",
                "mode": "paper",
                "timeframe": "M5",
                "symbols": {"EUR_USD": 1.0},
                "capital_weight": 0.3,
            },
        ],
        "persistence": {"fsync": "never"},
        "control_api": {"enabled": False},
    }


def make_config(mutate: Any = None) -> AppConfig:
    """Build a validated config; ``mutate`` may edit the raw dict first."""
    raw = copy.deepcopy(base_config_dict())
    if mutate is not None:
        mutate(raw)
    return parse_config(raw)


def bar(
    symbol: str = "EUR_USD",
    close_ts: datetime = T0,
    o: float = 1.1,
    h: float | None = None,
    low: float | None = None,
    c: float | None = None,
    tf: Timeframe = Timeframe.M5,
    volume: float = 100.0,
    closed: bool = True,
) -> Bar:
    c = o if c is None else c
    h = max(o, c) if h is None else h
    low = min(o, c) if low is None else low
    return Bar(
        symbol=symbol,
        timeframe=tf,
        open_ts=close_ts - timedelta(seconds=tf.seconds),
        close_ts=close_ts,
        open=o,
        high=h,
        low=low,
        close=c,
        volume=volume,
        is_closed=closed,
    )


def quote(symbol: str = "EUR_USD", ts: datetime = T0, bid: float = 1.1, spread: float = 0.0001) -> Quote:
    return Quote(symbol=symbol, ts=ts, bid=bid, ask=round(bid + spread, 6))


def D(value: str | int) -> Decimal:
    return Decimal(value)
