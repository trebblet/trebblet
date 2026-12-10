from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from tests.helpers import T0, bar, make_config, quote
from tradesys.core import ids
from tradesys.core.clock import SimClock
from tradesys.core.decimal_util import D, fmt, quantize_step
from tradesys.core.errors import ConversionUnavailable
from tradesys.core.instruments import FxRates
from tradesys.core.serde import canonical_json, to_jsonable
from tradesys.core.timeutil import from_ms, iso, parse_ts, to_ms
from tradesys.core.types import (
    EventKind,
    IntentType,
    MarketEvent,
    OrderRole,
    OrderStatus,
    Side,
    Timeframe,
)


def test_ms_roundtrip_is_exact() -> None:
    ts = datetime(2026, 3, 10, 9, 0, 0, 123000, tzinfo=UTC)
    assert from_ms(to_ms(ts)) == ts
    assert to_ms(ts) == 1773133200123


def test_parse_ts_accepts_nanoseconds_epoch_and_offsets() -> None:
    assert parse_ts("2026-03-10T09:00:00.123456789Z") == datetime(2026, 3, 10, 9, 0, 0, 123456, tzinfo=UTC)
    assert parse_ts("2026-03-10T10:00:00+01:00") == T0
    assert parse_ts("1773133200.000000000") == T0
    assert parse_ts(1773133200) == T0
    assert iso(T0) == "2026-03-10T09:00:00.000000Z"


@pytest.mark.parametrize("value", ["inf", "-inf", "nan", "1e400", float("inf"), float("nan"), 1e18, -1e18])
def test_parse_ts_rejects_numbers_that_are_no_instant(value: str | float) -> None:
    """One kind of error for every unusable timestamp: callers catch ValueError and nothing else."""
    with pytest.raises(ValueError, match="out of range"):
        parse_ts(value)


def test_parse_ts_rejects_naive_and_empty() -> None:
    with pytest.raises(ValueError):
        parse_ts("2026-03-10T09:00:00")
    with pytest.raises(ValueError):
        parse_ts("")
    with pytest.raises(ValueError):
        to_ms(datetime(2026, 3, 10))


def test_decimal_helpers() -> None:
    assert D(0.1) == Decimal("0.1")
    assert quantize_step(Decimal("12345.678"), Decimal("1000")) == Decimal("12000")
    assert quantize_step(Decimal("0.37"), Decimal("0.25")) == Decimal("0.25")
    assert fmt(Decimal("1000")) == "1000"
    assert fmt(Decimal("1E+3")) == "1000"
    assert fmt(Decimal("0.10")) == "0.1"
    with pytest.raises(ValueError):
        D(float("nan"))


def test_idempotency_key_is_deterministic_and_sensitive_to_every_field() -> None:
    args = ("trend", "EUR_USD", Timeframe.M15, T0, Side.BUY, IntentType.ENTRY)
    key = ids.idempotency_key(*args)
    assert key == ids.idempotency_key(*args)
    assert len(key) == 32
    variants = [
        ("other", "EUR_USD", Timeframe.M15, T0, Side.BUY, IntentType.ENTRY),
        ("trend", "GBP_USD", Timeframe.M15, T0, Side.BUY, IntentType.ENTRY),
        ("trend", "EUR_USD", Timeframe.H1, T0, Side.BUY, IntentType.ENTRY),
        ("trend", "EUR_USD", Timeframe.M15, T0 + timedelta(minutes=15), Side.BUY, IntentType.ENTRY),
        ("trend", "EUR_USD", Timeframe.M15, T0, Side.SELL, IntentType.ENTRY),
        ("trend", "EUR_USD", Timeframe.M15, T0, Side.BUY, IntentType.EXIT),
    ]
    assert len({ids.idempotency_key(*v) for v in variants} | {key}) == 7


def test_order_ids_fit_venue_limits_and_identify_their_owner() -> None:
    oid = ids.order_id("ts", OrderRole.STOP_LOSS, "pabc", 3)
    assert len(oid) <= 32
    assert ids.is_own_order_id("ts", oid)
    assert not ids.is_own_order_id("xx", oid)
    assert not ids.is_own_order_id("ts", "manual-order")
    assert not ids.is_own_order_id("ts", None)
    assert ids.role_of_order_id(oid) is OrderRole.STOP_LOSS
    assert ids.order_id("ts", OrderRole.STOP_LOSS, "pabc", 4) != oid
    with pytest.raises(ValueError):
        ids.order_id("has-dash", OrderRole.ENTRY, "k")


def test_market_event_invariants() -> None:
    q = quote()
    event = MarketEvent.from_quote(q, T0)
    assert event.kind is EventKind.QUOTE and event.correlation_id.startswith("q:EUR_USD:")
    closed = MarketEvent.from_bar(bar(), T0)
    assert closed.kind is EventKind.BAR_CLOSED and closed.correlation_id.startswith("bar:EUR_USD:M5:")
    forming = MarketEvent.from_bar(bar(closed=False), T0)
    assert forming.kind is EventKind.BAR_FORMING
    assert forming.correlation_id != closed.correlation_id
    with pytest.raises(ValueError):
        MarketEvent(EventKind.BAR_CLOSED, "EUR_USD", T0, T0, bar=bar(closed=False))
    with pytest.raises(ValueError):
        MarketEvent(EventKind.QUOTE, "EUR_USD", T0, T0, bar=bar())


def test_order_status_classification() -> None:
    assert OrderStatus.FILLED.is_terminal and OrderStatus.FAILED.is_terminal
    assert not OrderStatus.PENDING_SUBMIT.is_terminal
    assert OrderStatus.PARTIALLY_FILLED.is_working and not OrderStatus.PENDING_SUBMIT.is_working


def test_sim_clock_never_goes_backwards() -> None:
    clock = SimClock(T0)
    clock.set(T0 - timedelta(hours=1))
    assert clock.now() == T0
    clock.advance(5)
    assert clock.monotonic() == 5.0
    with pytest.raises(ValueError):
        clock.advance(-1)


def test_instrument_rounding_never_rounds_risk_up() -> None:
    inst = make_config().instrument_map()["EUR_USD"]
    assert inst.price(1.234567) == Decimal("1.23457")
    assert inst.qty_floor(1999.99) == Decimal("1999")
    assert inst.qty_floor(-5.0) == Decimal("0")
    assert inst.pips(0.0025) == pytest.approx(25.0)
    assert inst.is_valid_qty(Decimal("1000")) and not inst.is_valid_qty(Decimal("0.5"))


def test_fx_rates_direct_inverse_and_cross() -> None:
    instruments = make_config().instrument_map()
    fx = FxRates("USD", instruments)
    with pytest.raises(ConversionUnavailable):
        fx.rate("JPY", "USD")
    fx.update("USD_JPY", 150.0)
    fx.update("EUR_USD", 1.10)
    assert fx.rate("USD", "USD") == 1.0
    assert fx.rate("EUR", "USD") == pytest.approx(1.10)
    assert fx.rate("JPY", "USD") == pytest.approx(1 / 150.0)
    assert fx.rate("EUR", "JPY") == pytest.approx(165.0)
    assert fx.to_account_decimal(Decimal("15000"), "JPY") == Decimal("15000") * D(round(1 / 150.0, 12))


def test_fx_static_rates_are_a_fallback_only() -> None:
    instruments = make_config().instrument_map()
    fx = FxRates("USD", instruments, {"JPY_USD": 0.0070})
    assert fx.rate("JPY", "USD") == pytest.approx(0.0070)
    fx.update("USD_JPY", 160.0)
    assert fx.rate("JPY", "USD") == pytest.approx(1 / 160.0)


def test_serde_is_lossless_and_deterministic() -> None:
    payload = {"b": Decimal("1.10"), "a": T0, "side": Side.BUY, "set": frozenset({"y", "x"}), "bar": bar()}
    data = to_jsonable(payload)
    assert data["b"] == "1.10" and data["a"] == iso(T0) and data["side"] == "BUY"
    assert data["set"] == ["x", "y"] and data["bar"]["timeframe"] == "M5"
    assert canonical_json(payload) == canonical_json(dict(reversed(list(payload.items()))))
    assert json.loads(canonical_json({"x": float("nan")})) == {"x": None}
