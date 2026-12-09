"""Configuration schema, loader, fingerprint and hot-reload planning.

Expected behaviour is taken from the docstrings and comments of
``tradesys.config.schema`` / ``tradesys.config.loader``:

* one YAML file, validated at startup, unknown keys rejected, models immutable;
* ``AppConfig`` cross-checks everything that spans sections;
* relative paths are anchored at the config file's directory, wherever the process is started from;
* ``config_hash`` is a stable fingerprint of the policy;
* ``plan_reload`` blocks structural changes, lets risk-policy and strategy-parameter
  changes through and reports the ones that loosen a limit.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from tests.helpers import base_config_dict, make_config
from tradesys.config import schema
from tradesys.config.loader import (
    ReloadPlan,
    config_hash,
    load_config,
    parse_config,
    plan_reload,
    resolve_paths,
)
from tradesys.config.schema import AppConfig
from tradesys.core.errors import ConfigError
from tradesys.core.types import RolloutStage, StrategyMode, Timeframe

Mutation = Callable[[dict[str, Any]], None]
Pairs = list[tuple[str, Any]]


# --------------------------------------------------------------------------- helpers


def put(raw: dict[str, Any], path: str, value: Any) -> None:
    """Assign ``value`` at a dotted path; integers index lists, missing mappings are created."""
    node: Any = raw
    parts = path.split(".")
    for part in parts[:-1]:
        node = node[int(part)] if isinstance(node, list) else node.setdefault(part, {})
    if isinstance(node, list):
        node[int(parts[-1])] = value
    else:
        node[parts[-1]] = value


def edit(*pairs: tuple[str, Any]) -> Mutation:
    def apply(raw: dict[str, Any]) -> None:
        for path, value in pairs:
            put(raw, path, copy.deepcopy(value))

    return apply


def raw_config(mutate: Mutation | None = None) -> dict[str, Any]:
    raw = copy.deepcopy(base_config_dict())
    if mutate is not None:
        mutate(raw)
    return raw


def write_yaml(directory: Path, raw: Any, name: str = "config.yaml") -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


def config_error(mutate: Mutation) -> str:
    with pytest.raises(ConfigError) as excinfo:
        make_config(mutate)
    return str(excinfo.value)


def strategy(raw: dict[str, Any], strategy_id: str) -> dict[str, Any]:
    return next(s for s in raw["strategies"] if s["id"] == strategy_id)


def extra_strategy(**overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": "extra",
        "type": "mean_reversion",
        "mode": "paper",
        "timeframe": "M5",
        "symbols": {"GBP_USD": 1.0},
        "capital_weight": 0.2,
    }
    entry.update(overrides)
    return entry


def add_strategy(**overrides: Any) -> Mutation:
    return lambda raw: raw["strategies"].append(extra_strategy(**overrides))


def add_instrument(symbol: str, **overrides: Any) -> Mutation:
    entry = {"symbol": symbol, "pip_size": "0.0001", "price_precision": 5, **overrides}
    return lambda raw: raw["instruments"].append(dict(entry))


def plan_for(
    tmp_path: Path, candidate: Mutation | None = None, *, running: Mutation | None = None
) -> tuple[AppConfig, ReloadPlan]:
    """Plan a reload from ``base + running`` (the running config) to a file holding ``base + candidate``.

    The two mutations are independent: neither is applied on top of the other.
    """
    current = make_config(running)
    return current, plan_reload(current, write_yaml(tmp_path, raw_config(candidate)))


# --------------------------------------------------------------------------- schema basics


def test_base_config_validates_and_exposes_its_convenience_views() -> None:
    cfg = make_config()
    assert [i.symbol for i in cfg.instruments] == ["EUR_USD", "GBP_USD", "USD_JPY"]
    assert set(cfg.instrument_map()) == {"EUR_USD", "GBP_USD", "USD_JPY"}
    assert cfg.instrument_config("USD_JPY").price_precision == 3
    with pytest.raises(KeyError):
        cfg.instrument_config("AUD_USD")
    assert [s.id for s in cfg.enabled_strategies()] == ["trend", "meanrev"]
    assert cfg.active_modes() == [StrategyMode.PAPER]
    assert cfg.data.all_timeframes == (Timeframe.M5, Timeframe.M15, Timeframe.H1)
    assert cfg.books.live is None
    assert cfg.books.get(StrategyMode.PAPER) is cfg.books.paper


def test_a_strategy_is_shadow_and_guarded_unless_promoted_on_purpose() -> None:
    def strip_mode(raw: dict[str, Any]) -> None:
        for entry in raw["strategies"]:
            entry.pop("mode", None)

    cfg = make_config(strip_mode)
    assert {s.mode for s in cfg.strategies} == {StrategyMode.SHADOW}
    assert {s.stage for s in cfg.strategies} == {RolloutStage.GUARDED}
    assert all(s.enabled for s in cfg.strategies)


def test_instrument_config_converts_to_a_tradeable_instrument() -> None:
    inst = make_config().instrument_map()["USD_JPY"]
    assert (inst.base_ccy, inst.quote_ccy, inst.group) == ("USD", "JPY", "jpy")
    assert inst.pips(0.25) == pytest.approx(25.0)


@pytest.mark.parametrize(
    ("path", "value", "needle"),
    [
        ("risk_limits", {"max": 1}, "risk_limits"),
        # The docstring's own example: a typo in a risk limit must not fall back to the default.
        ("risk.sizing.risk_per_trade_pc", 0.1, "risk.sizing.risk_per_trade_pc"),
        ("risk.breakers.daily_loss", 1.0, "risk.breakers.daily_loss"),
        ("risk.exposure.max_gross_leverag", 2.0, "max_gross_leverag"),
        ("risk.breakers.strategy.max_drawdown", 5.0, "risk.breakers.strategy.max_drawdown"),
        ("system.acount_currency", "USD", "system.acount_currency"),
        ("instruments.0.pipsize", "0.0001", "instruments.0.pipsize"),
        ("instruments.0.sim.spread", 1.0, "instruments.0.sim.spread"),
        ("data.guard.max_feed_age", 100, "data.guard.max_feed_age"),
        ("data.feed.pth", "bars", "data.feed.pth"),
        ("risk.killswitch", "halt", "risk.killswitch"),
        ("strategies.0.capital_wieght", 0.1, "strategies.0.capital_wieght"),
        ("strategies.0.cooldown.bars", 3, "strategies.0.cooldown.bars"),
        (
            "sessions.sessions",
            {"london": {"start": "08:00", "end": "17:00", "tz": "UTC", "dst": True}},
            "dst",
        ),
        ("books.paper.venue", {"type": "paper", "leverage": 30}, "leverage"),
        ("alerts.sinks", [{"type": "log", "colour": "red"}], "colour"),
        ("rollout.guarded.risk_multipler", 0.5, "rollout.guarded.risk_multipler"),
        ("execution.retry.attempts", 3, "execution.retry.attempts"),
    ],
)
def test_unknown_keys_are_rejected_at_every_level(path: str, value: Any, needle: str) -> None:
    message = config_error(edit((path, value)))
    assert needle in message
    assert "not permitted" in message or "extra" in message.lower()


def test_loaded_models_are_frozen() -> None:
    cfg = make_config()
    with pytest.raises(ValidationError):
        cfg.risk.sizing.risk_per_trade_pct = 5.0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        cfg.strategies[0].capital_weight = 1.0  # type: ignore[misc]
    with pytest.raises(ValidationError):
        cfg.books = cfg.books  # type: ignore[misc]
    assert cfg.risk.sizing.risk_per_trade_pct == 0.5


# --------------------------------------------------------------------------- cross-validation


def test_duplicate_instrument_symbols_are_rejected() -> None:
    message = config_error(add_instrument("EUR_USD", group="usd_majors"))
    assert "duplicate" in message.lower() and "instrument" in message.lower()


def test_duplicate_strategy_ids_are_rejected() -> None:
    message = config_error(add_strategy(id="trend", capital_weight=0.1))
    assert "duplicate" in message.lower() and "strateg" in message.lower()


def test_a_strategy_may_only_trade_configured_instruments() -> None:
    message = config_error(lambda raw: strategy(raw, "meanrev")["symbols"].update({"AUD_USD": 0.5}))
    assert "meanrev" in message and "AUD_USD" in message
    # The same symbol is fine once the instrument exists.
    make_config(
        lambda raw: (
            add_instrument("AUD_USD", group="usd_majors")(raw),
            strategy(raw, "meanrev")["symbols"].update({"AUD_USD": 0.5}),
        )
    )


@pytest.mark.parametrize("field", ["timeframe", "regime_timeframe"])
def test_strategy_timeframes_must_be_produced_by_the_data_layer(field: str) -> None:
    # data produces M5 (base), M15 and H1; H4 is never built.
    message = config_error(lambda raw: strategy(raw, "trend").update({field: "H4"}))
    assert "trend" in message and "timeframe" in message
    make_config(lambda raw: strategy(raw, "trend").update({field: "H1"}))


def test_strategy_sessions_must_exist() -> None:
    message = config_error(
        lambda raw: strategy(raw, "trend").update({"allowed_sessions": ["london", "moon"]})
    )
    assert "trend" in message and "moon" in message
    cfg = make_config(lambda raw: strategy(raw, "trend").update({"allowed_sessions": ["london", "tokyo"]}))
    assert cfg.strategies[0].allowed_sessions == ["london", "tokyo"]


def test_capital_weights_of_one_book_may_not_exceed_the_whole_book() -> None:
    # paper already holds 0.5 + 0.3.
    assert make_config(add_strategy(capital_weight=0.2)).strategies[-1].capital_weight == 0.2
    message = config_error(add_strategy(capital_weight=0.3))
    assert "paper" in message and "weight" in message.lower()
    # Each mode is its own book, and a disabled strategy holds no capital.
    make_config(add_strategy(capital_weight=0.3, mode="shadow"))
    make_config(add_strategy(capital_weight=0.3, enabled=False))


def test_a_live_strategy_needs_a_live_book() -> None:
    message = config_error(lambda raw: strategy(raw, "trend").update({"mode": "live"}))
    assert "trend" in message and "live" in message

    def with_live_book(raw: dict[str, Any]) -> None:
        strategy(raw, "trend")["mode"] = "live"
        raw["books"] = {"live": {"venue": {"type": "oanda", "environment": "practice"}}}
        raw["data"]["feed"] = {"type": "oanda"}

    cfg = make_config(with_live_book)
    assert cfg.active_modes() == [StrategyMode.LIVE, StrategyMode.PAPER]
    assert cfg.books.get(StrategyMode.LIVE) is not None
    # A live book on the simulated venue is a live book too.
    make_config(
        lambda raw: (strategy(raw, "trend").update({"mode": "live"}), raw.update({"books": {"live": {}}}))
    )


FEEDS_WITHOUT_VENUE_PRICES = [{"type": "synthetic"}, {"type": "replay", "path": "bars"}]


@pytest.mark.parametrize("feed", FEEDS_WITHOUT_VENUE_PRICES, ids=lambda feed: feed["type"])
@pytest.mark.parametrize("mode", ["paper", "live"])
def test_a_book_on_a_real_venue_needs_the_venues_own_price_feed(mode: str, feed: dict[str, str]) -> None:
    """ "real orders may only be driven by the venue's own prices" """

    def on_a_real_venue(raw: dict[str, Any]) -> None:
        strategy(raw, "trend")["mode"] = mode
        raw["books"] = {mode: {"venue": {"type": "oanda"}}}
        raw["data"]["feed"] = dict(feed)

    message = config_error(on_a_real_venue)
    assert f"books.{mode}" in message and repr(feed["type"]) in message
    assert "books.shadow" not in message

    # The same books are fine once prices come from the venue.
    cfg = make_config(lambda raw: (on_a_real_venue(raw), raw["data"].update({"feed": {"type": "oanda"}})))
    assert cfg.data.feed.type == "oanda" and cfg.books.get(StrategyMode(mode)) is not None


def test_a_book_nobody_trades_through_is_not_held_against_the_feed() -> None:
    def idle_live_book(raw: dict[str, Any]) -> None:
        strategy(raw, "trend").update({"mode": "live", "enabled": False})
        raw["books"] = {"live": {"venue": {"type": "oanda"}}}

    cfg = make_config(idle_live_book)
    assert cfg.active_modes() == [StrategyMode.PAPER] and cfg.data.feed.type == "synthetic"
    # Switching that strategy on makes the book active, and then the feed matters.
    message = config_error(
        lambda raw: (idle_live_book(raw), strategy(raw, "trend").update({"enabled": True}))
    )
    assert "books.live" in message


def test_simulated_books_run_on_any_feed() -> None:
    for feed in (*FEEDS_WITHOUT_VENUE_PRICES, {"type": "oanda"}):
        cfg = make_config(edit(("data.feed", feed)))
        assert cfg.data.feed.type == feed["type"]
        assert {cfg.books.paper.venue.type, cfg.books.shadow.venue.type} == {"paper"}


def test_the_price_feed_defaults_to_the_synthetic_market_and_practice_credentials() -> None:
    feed = make_config().data.feed
    assert (feed.type, feed.environment, feed.path) == ("synthetic", "practice", None)
    assert (feed.account_id_env, feed.token_env) == ("OANDA_ACCOUNT_ID", "OANDA_API_TOKEN")
    assert feed.start is None  # "default: now"
    assert feed.speed == 1.0  # "1 = real time"
    replay = make_config(edit(("data.feed", {"type": "replay", "path": "bars"}))).data.feed
    assert (replay.type, replay.path, replay.start) == ("replay", Path("bars"), None)


#: The same instant, 09:00 UTC on a Tuesday, written three ways.
FIXED_START = "2026-03-10T09:00:00Z"
FIXED_START_SPELLINGS = (FIXED_START, "2026-03-10T09:00:00+00:00", "2026-03-10T10:00:00+01:00")
NINE_UTC = datetime(2026, 3, 10, 9, tzinfo=UTC)


@pytest.mark.parametrize("spelling", [*FIXED_START_SPELLINGS, NINE_UTC], ids=str)
def test_the_synthetic_market_can_be_given_a_fixed_start(spelling: str | datetime) -> None:
    """ "synthetic feed: the instant its market starts at ... A fixed start makes a demo or soak run
    repeatable" - so it has to be an instant, the same one on every machine."""
    start = make_config(edit(("data.feed.start", spelling))).data.feed.start
    assert start == NINE_UTC and start.utcoffset() is not None
    # It goes together with the other settings of the synthetic market.
    feed = make_config(edit(("data.feed", {"start": spelling, "speed": 60, "seed": 3}))).data.feed
    assert (feed.type, feed.start, feed.speed, feed.seed) == ("synthetic", NINE_UTC, 60, 3)


@pytest.mark.parametrize(
    "feed", [{"type": "replay", "path": "bars"}, {"type": "oanda"}], ids=lambda feed: feed["type"]
)
def test_a_fixed_start_is_refused_where_the_market_keeps_its_own_time(feed: dict[str, str]) -> None:
    """Recorded bars and a real venue come with their own timestamps: a start that would be ignored
    is an error, not a setting that silently does nothing."""
    assert make_config(edit(("data.feed", feed))).data.feed.start is None
    message = config_error(edit(("data.feed", {**feed, "start": FIXED_START})))
    assert "data.feed.start" in message


QUOTE_AGE, FEED_AGE = "risk.filters.max_quote_age_ms", "data.guard.max_feed_age_ms"


def freshness(limit_ms: int) -> Pairs:
    """Both freshness limits: the data guard drops older quotes, the risk engine refuses entries on them."""
    return [(QUOTE_AGE, limit_ms), (FEED_AGE, limit_ms)]


@pytest.mark.parametrize(
    ("feed", "spacing_s"),
    [
        ({}, 1.0),
        ({"quote_poll_interval_s": 0.2}, 0.2),
        ({"type": "replay", "path": "bars", "quote_poll_interval_s": 2.0}, 2.0),
        ({"type": "oanda"}, 1.0),
        ({"type": "oanda", "quote_poll_interval_s": 0.5}, 0.5),
        # A venue's prices arrive in real time, whatever the pacing setting says.
        ({"type": "oanda", "speed": 600}, 1.0),
    ],
)
def test_a_feed_running_in_real_time_delivers_a_quote_per_poll_interval(
    feed: dict[str, Any], spacing_s: float
) -> None:
    assert make_config(edit(("data.feed", feed))).data.feed.quote_spacing_s == spacing_s


PACED_FEEDS = [
    pytest.param({}, id="synthetic"),
    pytest.param({"type": "replay", "path": "bars"}, id="replay"),
]


@pytest.mark.parametrize("kind", PACED_FEEDS)
def test_an_accelerated_market_spreads_its_quotes_out_in_market_time(kind: dict[str, Any]) -> None:
    """ "The paced (synthetic / replay) feeds never quote a symbol more often than this per *real*
    second, so the faster the market runs, the sparser its quotes in market time." """
    for speed in (60, 100, 125):
        feed = make_config(edit(("data.feed", {**kind, "speed": speed}))).data.feed
        # ``speed`` market seconds go by per real second, shared out among at most that many quotes.
        assert feed.quote_spacing_s == pytest.approx(speed / schema.PACED_QUOTES_PER_REAL_SECOND)
        assert feed.quote_spacing_s > feed.quote_poll_interval_s


@pytest.mark.parametrize("kind", PACED_FEEDS)
def test_a_market_paced_too_fast_for_its_quotes_to_stay_fresh_is_refused(kind: dict[str, Any]) -> None:
    """At 600x a symbol is quoted every 12 market seconds: under 5 s freshness limits every quote is
    stale long before the next one arrives, and "entries would be refused as stale"."""
    fast = ("data.feed", {**kind, "speed": 600})
    message = config_error(edit(fast))
    for needle in ("data.feed.speed", QUOTE_AGE, FEED_AGE):
        assert needle in message
    # "raise both limits": with only one of them raised the other still throws the quotes away.
    roomy = 60_000
    assert FEED_AGE in config_error(edit(fast, (QUOTE_AGE, roomy)))
    assert QUOTE_AGE in config_error(edit(fast, (FEED_AGE, roomy)))
    feed = make_config(edit(fast, *freshness(roomy))).data.feed
    assert feed.speed == 600 and feed.quote_spacing_s * 1000 < roomy


@pytest.mark.parametrize("limit_ms", [2_000, 3_001, 5_000, 8_000, 11_999])
def test_the_speed_the_error_suggests_is_one_the_validator_accepts(limit_ms: int) -> None:
    """The message names a speed ("... or less"); an operator who follows it must end up with a valid
    file, and the number has to be the real ceiling rather than a guess."""
    message = config_error(edit(("data.feed.speed", 600), *freshness(limit_ms)))
    suggested = re.search(r"data\.feed\.speed to (\d+(?:\.\d+)?) or less", message)
    assert suggested, message
    speed = float(suggested.group(1))
    assert 1 <= speed < 600
    feed = make_config(edit(("data.feed.speed", speed), *freshness(limit_ms))).data.feed
    # At that speed a quote is still inside the limits when the next one arrives.
    assert feed.quote_spacing_s * 1000 <= limit_ms
    assert "data.feed.speed" in config_error(edit(("data.feed.speed", speed + 1), *freshness(limit_ms)))


@pytest.mark.parametrize("feed_type", ["synthetic", "oanda"])
def test_polling_for_quotes_less_often_than_they_stay_fresh_is_refused(feed_type: str) -> None:
    """A quote fetched every 6 seconds is past a 5 s limit before the next one is fetched."""
    slow = {"type": feed_type, "quote_poll_interval_s": 6}
    message = config_error(edit(("data.feed", slow)))
    assert QUOTE_AGE in message and FEED_AGE in message
    # Either remedy works: limits that fit the feed, or a feed that fits the limits.
    assert make_config(edit(("data.feed", slow), *freshness(60_000))).data.feed.quote_spacing_s == 6
    assert make_config(edit(("data.feed", {**slow, "quote_poll_interval_s": 1}))).data.feed.type == feed_type


@pytest.mark.parametrize("value", ["off", "halt", "flatten"])
def test_the_kill_switch_is_off_unless_configured(value: str) -> None:
    assert make_config().risk.kill_switch == "off"
    assert make_config(edit(("risk.kill_switch", value))).risk.kill_switch == value


def test_the_shadow_book_can_never_point_at_a_real_venue() -> None:
    message = config_error(edit(("books.shadow.venue", {"type": "oanda"})))
    assert "shadow" in message
    make_config(edit(("books.shadow.venue", {"type": "paper", "starting_cash": "5000"})))


def test_every_instrument_needs_a_conversion_path_to_the_account_currency() -> None:
    message = config_error(add_instrument("AUD_NZD"))
    assert "AUD_NZD" in message and "conversion" in message
    assert "EUR_USD" not in message
    # Either the conversion pair or a static fallback rate fixes it.
    make_config(lambda raw: (add_instrument("AUD_NZD")(raw), add_instrument("NZD_USD")(raw)))
    make_config(
        lambda raw: (add_instrument("AUD_NZD")(raw), put(raw, "system.static_fx_rates", {"NZD_USD": 0.6}))
    )
    # A cross whose quote currency is one hop away is fine as it is.
    make_config(add_instrument("EUR_GBP"))
    make_config(add_instrument("EUR_CHF"))


def test_changing_the_account_currency_requires_paths_for_all_instruments() -> None:
    message = config_error(edit(("system.account_currency", "CHF")))
    assert all(symbol in message for symbol in ("EUR_USD", "GBP_USD", "USD_JPY"))


def test_static_fx_rates_must_be_well_formed() -> None:
    assert "static" in config_error(edit(("system.static_fx_rates", {"JPY_USD": -1.0}))).lower()
    assert "BASE_QUOTE" in config_error(edit(("system.static_fx_rates", {"JPYUSD": 0.0067})))


def test_a_group_cap_must_name_a_group_some_instrument_is_in() -> None:
    message = config_error(edit(("risk.exposure.max_group_leverage", {"metals": 1.0})))
    assert "metals" in message
    cfg = make_config(edit(("risk.exposure.max_group_leverage", {"usd_majors": 2.0, "jpy": 1.0})))
    assert cfg.risk.exposure.max_group_leverage == {"usd_majors": 2.0, "jpy": 1.0}


def test_the_correlation_timeframe_must_be_produced_by_the_data_layer() -> None:
    assert "correlation" in config_error(edit(("risk.correlation.timeframe", "H4")))
    # Dropping H1 from data strands the default correlation timeframe (H1).
    assert "correlation" in config_error(edit(("data.timeframes", ["M15"])))
    make_config(edit(("data.timeframes", ["M15"]), ("risk.correlation.timeframe", "M15")))
    make_config(edit(("data.timeframes", ["M15"]), ("risk.correlation.enabled", False)))


@pytest.mark.parametrize(
    ("daily", "drawdown", "ok"),
    [(2.0, 10.0, True), (9.9, 10.0, True), (10.0, 10.0, False), (12.0, 10.0, False)],
)
def test_the_daily_loss_limit_must_sit_below_the_max_drawdown(
    daily: float, drawdown: float, ok: bool
) -> None:
    mutate = edit(("risk.breakers.daily_loss_pct", daily), ("risk.breakers.max_drawdown_pct", drawdown))
    if ok:
        assert make_config(mutate).risk.breakers.daily_loss_pct == daily
    else:
        message = config_error(mutate)
        assert "daily_loss_pct" in message and "max_drawdown_pct" in message


def test_all_cross_check_problems_are_reported_in_one_pass() -> None:
    def break_three_things(raw: dict[str, Any]) -> None:
        strategy(raw, "trend")["symbols"]["AUD_USD"] = 1.0
        strategy(raw, "trend")["allowed_sessions"] = ["moon"]
        strategy(raw, "meanrev")["timeframe"] = "D1"
        raw["risk"] = {"exposure": {"max_group_leverage": {"metals": 1.0}}}

    message = config_error(break_three_things)
    for needle in ("AUD_USD", "moon", "D1", "metals"):
        assert needle in message


@pytest.mark.parametrize(
    ("pairs", "needle"),
    [
        # regime thresholds
        ([("regime.trend_adx_exit", 30.0)], "trend_adx_exit"),
        ([("regime.dead_vol_percentile", 0.8)], "percentile"),
        ([("regime.percentile_min_obs", 600)], "percentile_min_obs"),
        # data: every other timeframe is aggregated from the base one
        ([("data.base_timeframe", "M15")], "base M15"),  # M15 is then listed as its own multiple
        ([("data.timeframes", ["M5", "M15"])], "base M5"),
        ([("data.base_timeframe", "H1"), ("data.timeframes", ["M15"])], "base H1"),
        ([("data.timeframes", ["M15", "M15"])], "duplicate"),
        ([("data.timeframes", ["M2"])], "data.timeframes"),
        # data feed
        ([("data.feed.type", "replay")], "data.feed.path"),  # a replay feed needs its directory of bars
        ([("data.feed.type", "csv")], "data.feed.type"),
        ([("data.feed.speed", 0)], "data.feed.speed"),
        ([("data.feed.speed", 601)], "data.feed.speed"),
        ([("data.feed.speed", 601), *freshness(60_000)], "data.feed.speed"),  # however roomy the limits
        ([("data.feed.quote_poll_interval_s", 0)], "data.feed.quote_poll_interval_s"),
        ([("data.feed.environment", "demo")], "data.feed.environment"),
        ([("data.feed.token_env", "s3cr3t-token-value")], "data.feed.token_env"),
        ([("data.feed.account_id_env", "101-004-1234567-001")], "data.feed.account_id_env"),
        ([("data.feed.start", "2026-03-10T09:00:00")], "data.feed.start"),  # 09:00 where?
        ([("data.feed.start", "2026-03-10")], "data.feed.start"),
        ([("data.feed.start", NINE_UTC.replace(tzinfo=None))], "data.feed.start"),
        ([("data.feed.start", "tomorrow")], "data.feed.start"),
        ([("data.feed.start", "09:00")], "data.feed.start"),
        # instruments
        ([("instruments.0.symbol", "eurusd")], "instruments.0.symbol"),
        ([("instruments.0.pip_size", "0")], "instruments.0.pip_size"),
        ([("instruments.0.min_qty", "100"), ("instruments.0.max_qty", "10")], "min_qty"),
        ([("instruments.0.min_qty", "150"), ("instruments.0.qty_step", "100")], "qty_step"),
        ([("instruments", [])], "instruments"),
        # strategies
        ([("strategies.0.id", "Trend-1")], "strategies.0.id"),
        ([("strategies.0.symbols", {})], "strategies.0.symbols"),
        ([("strategies.0.symbols", {"EUR_USD": 1.5})], "strategies.0.symbols.EUR_USD"),
        ([("strategies.0.capital_weight", 0.0)], "strategies.0.capital_weight"),
        ([("strategies.0.mode", "real")], "strategies.0.mode"),
        ([("strategies", [])], "strategies"),
        # risk
        ([("risk.exposure.max_net_leverage", 9.0)], "max_net_leverage"),
        ([("risk.sizing.risk_per_trade_pct", 0.0)], "risk.sizing.risk_per_trade_pct"),
        ([("risk.sizing.risk_per_trade_pct", 101.0)], "risk.sizing.risk_per_trade_pct"),
        ([("risk.correlation.min_obs", 500)], "min_obs"),
        ([("risk.health.quarantine_expectancy_r", 0.5)], "quarantine_expectancy_r"),
        ([("risk.filters.slippage_min_trades", 0)], "risk.filters.slippage_min_trades"),
        ([("risk.filters.slippage_lookback_hours", 0)], "risk.filters.slippage_lookback_hours"),
        ([("risk.kill_switch", "on")], "risk.kill_switch"),
        ([("risk.kill_switch", "HALT")], "risk.kill_switch"),
        ([("risk.kill_switch", True)], "risk.kill_switch"),
        # sessions, rollover, system
        ([("system.rollover.time", "24:00")], "system.rollover.time"),
        ([("system.rollover.tz", "Mars/Olympus_Mons")], "system.rollover.tz"),
        ([("sessions.week_open.day", "sunday")], "sessions.week_open.day"),
        (
            [("sessions.sessions", {"London Open": {"start": "08:00", "end": "17:00", "tz": "UTC"}})],
            "session",
        ),
        ([("sessions.sessions", {"london": {"start": "8am", "end": "17:00", "tz": "UTC"}})], "start"),
        ([("system.account_currency", "usd")], "system.account_currency"),
        ([("system.client_id_prefix", "too-long-prefix")], "system.client_id_prefix"),
        # secrets are named by environment variable, never stored
        ([("books.live", {"venue": {"type": "oanda", "token_env": "s3cr3t-token-value"}})], "token_env"),
        ([("books.paper.venue", {"type": "kraken"})], "books.paper.venue"),
    ],
)
def test_inconsistent_sections_are_rejected(pairs: Pairs, needle: str) -> None:
    assert needle in config_error(edit(*pairs))


# --------------------------------------------------------------------------- parse / load


def test_parse_config_requires_a_mapping() -> None:
    for raw in (None, [], "risk: {}", 3):
        with pytest.raises(ConfigError, match="mapping"):
            parse_config(raw)


def test_load_config_reads_a_yaml_file(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, base_config_dict())
    cfg = load_config(path)
    # The same content as parsing the mapping directly, with relative paths anchored at the file.
    assert cfg == resolve_paths(make_config(), tmp_path)
    assert load_config(str(path)) == cfg
    assert config_hash(load_config(path)) == config_hash(cfg)
    assert [s.id for s in cfg.strategies] == ["trend", "meanrev"]
    assert cfg.risk == make_config().risk and cfg.instruments == make_config().instruments


PATHS = edit(
    ("system.data_dir", "var"),
    ("data.feed", {"type": "replay", "path": "bars/m5"}),
    ("backtest.data_dir", "history"),
    ("news.calendar_file", "calendar.json"),
)


def configured_paths(cfg: AppConfig) -> tuple[Path | None, Path | None, Path | None, Path | None]:
    return cfg.system.data_dir, cfg.data.feed.path, cfg.backtest.data_dir, cfg.news.calendar_file


def test_relative_paths_are_anchored_at_the_config_files_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """ "The engine, its watchdog and the command-line tools must agree on where the state directory
    and the kill file are, whatever directory each happens to be started from." """
    home, elsewhere = tmp_path / "deploy", tmp_path / "elsewhere"
    elsewhere.mkdir()
    path = write_yaml(home, raw_config(PATHS))
    anchored = (home / "var", home / "bars" / "m5", home / "history", home / "calendar.json")

    monkeypatch.chdir(elsewhere)
    cfg = load_config(path)
    assert configured_paths(cfg) == anchored
    # Started from the config directory, from its parent, or through a path with ``..`` in it:
    monkeypatch.chdir(home)
    assert load_config("config.yaml") == cfg
    monkeypatch.chdir(tmp_path)
    assert load_config(Path("deploy") / "config.yaml") == cfg
    assert load_config(elsewhere / ".." / "deploy" / "config.yaml") == cfg
    assert all(p is not None and p.is_absolute() for p in configured_paths(cfg))


def test_absolute_and_unset_paths_are_left_alone(tmp_path: Path) -> None:
    state, bars = tmp_path / "state", tmp_path / "bars"
    raw = raw_config(edit(("system.data_dir", str(state)), ("backtest.data_dir", str(bars))))
    cfg = load_config(write_yaml(tmp_path / "conf", raw))
    assert configured_paths(cfg) == (state, None, bars, None)


def test_resolve_paths_only_touches_paths(tmp_path: Path) -> None:
    cfg = make_config(PATHS)
    resolved = resolve_paths(cfg, tmp_path)
    assert configured_paths(resolved) == (
        tmp_path / "var",
        tmp_path / "bars" / "m5",
        tmp_path / "history",
        tmp_path / "calendar.json",
    )
    # The input is not modified, nothing else changes, and resolving twice is resolving once.
    assert configured_paths(cfg) == (Path("var"), Path("bars/m5"), Path("history"), Path("calendar.json"))
    before, after = cfg.model_dump(mode="json"), resolved.model_dump(mode="json")
    for section, key in (("system", "data_dir"), ("backtest", "data_dir"), ("news", "calendar_file")):
        assert after[section].pop(key) != before[section].pop(key)
    assert after["data"]["feed"].pop("path") != before["data"]["feed"].pop("path")
    assert after == before
    assert resolve_paths(resolved, tmp_path / "somewhere-else") == resolved
    # A resolved config remembers where it was anchored; the settings themselves survive a round trip.
    assert resolved.anchor == tmp_path and cfg.anchor is None
    assert AppConfig.model_validate(resolved.model_dump()).model_dump() == resolved.model_dump()


def test_resolve_paths_accepts_a_relative_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "conf").mkdir()
    monkeypatch.chdir(tmp_path)
    assert resolve_paths(make_config(), Path("conf")).system.data_dir == tmp_path / "conf" / "var"
    assert resolve_paths(make_config(), Path()).system.data_dir == tmp_path / "var"


def test_load_config_reports_an_unreadable_file(tmp_path: Path) -> None:
    missing = tmp_path / "nope.yaml"
    with pytest.raises(ConfigError) as excinfo:
        load_config(missing)
    assert str(missing) in str(excinfo.value)
    with pytest.raises(ConfigError, match="cannot read"):
        load_config(tmp_path)  # a directory


@pytest.mark.parametrize(
    "text",
    [
        "system: {name: [unterminated\ninstruments: []\n",
        "strategies:\n  - id: trend\n   type: trend_following\n",
        "risk:\n\tsizing: {}\n",
    ],
)
def test_load_config_reports_malformed_yaml(tmp_path: Path, text: str) -> None:
    path = tmp_path / "broken.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError) as excinfo:
        load_config(path)
    message = str(excinfo.value)
    assert str(path) in message and "YAML" in message


@pytest.mark.parametrize("text", ["", "# only a comment\n", "- just\n- a list\n", "42\n"])
def test_load_config_requires_a_top_level_mapping(tmp_path: Path, text: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(path)


def test_load_config_refuses_yaml_that_would_construct_python_objects(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    marker = tmp_path / "pwned"
    path.write_text(f"system: !!python/object/apply:pathlib.Path.touch ['{marker}']\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load_config(path)
    assert not marker.exists()


def test_load_config_names_every_invalid_field_with_its_location(tmp_path: Path) -> None:
    raw = raw_config(
        edit(
            ("risk.sizing.risk_per_trade_pct", -1.0),
            ("risk.sizing.max_stop_pips", 40),
            ("instruments.1.pip_size", "zero"),
            ("strategies.0.timeframe", "M7"),
        )
    )
    del raw["strategies"][1]["capital_weight"]
    path = write_yaml(tmp_path, raw)
    with pytest.raises(ConfigError) as excinfo:
        load_config(path)
    message = str(excinfo.value)
    assert str(path) in message and "invalid" in message
    for location in (
        "risk.sizing.risk_per_trade_pct",
        "risk.sizing.max_stop_pips",
        "instruments.1.pip_size",
        "strategies.0.timeframe",
        "strategies.1.capital_weight",
    ):
        assert location in message
    # One line per problem, so an operator can fix them all in one edit.
    assert len(message.splitlines()) >= 6


def test_an_unquoted_clock_time_is_rejected_rather_than_misread(tmp_path: Path) -> None:
    """YAML 1.1 reads a bare ``17:00`` as the base-60 integer 1020; that must not become a time."""
    text = yaml.safe_dump(base_config_dict(), sort_keys=False)
    text += "sessions:\n  sessions:\n    london: {start: 08:00, end: 17:00, tz: Europe/London}\n"
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=r"sessions\.sessions\.london\.end"):
        load_config(path)
    quoted = text.replace("end: 17:00", "end: '17:00'")
    path.write_text(quoted, encoding="utf-8")
    assert load_config(path).sessions.sessions["london"].end == "17:00"


def feed_start_file(tmp_path: Path, spelling: str) -> Path:
    """The base file with ``data.feed.start`` typed in by hand (no second ``data`` block)."""
    text = yaml.safe_dump(base_config_dict(), sort_keys=False)
    last_data_line = "  warmup_base_bars: 0\n"
    assert text.count(last_data_line) == 1
    path = tmp_path / "config.yaml"
    path.write_text(
        text.replace(last_data_line, f"{last_data_line}  feed:\n    start: {spelling}\n"), encoding="utf-8"
    )
    return path


@pytest.mark.parametrize(
    "spelling",
    [
        "2026-03-10T09:00:00Z",  # YAML reads this one as a timestamp of its own
        "2026-03-10 09:00:00Z",
        "'2026-03-10T09:00:00Z'",
        "2026-03-10T10:00:00+01:00",
        "'2026-03-10T10:00:00+01:00'",
        "2026-03-10T04:00:00-05:00",
        "2026-03-10T09:00:00.000Z",
    ],
)
def test_a_fixed_market_start_is_read_from_the_file(tmp_path: Path, spelling: str) -> None:
    """Quoted or not, with whatever offset: one instant, not shifted by the way it was written."""
    feed = load_config(feed_start_file(tmp_path, spelling)).data.feed
    assert feed.start == NINE_UTC and feed.type == "synthetic"
    # The rest of the ``data`` section is still the one from the file.
    assert load_config(feed_start_file(tmp_path, spelling)).data.history_bars == 500


@pytest.mark.parametrize(
    "spelling",
    ["2026-03-10T09:00:00", "2026-03-10 09:00:00", "'2026-03-10T09:00:00'", "2026-03-10", "09:00", "now"],
)
def test_a_market_start_that_is_not_an_unambiguous_instant_is_refused(tmp_path: Path, spelling: str) -> None:
    """Without an offset the same file would start a different market on a machine in another zone."""
    with pytest.raises(ConfigError, match=r"data\.feed\.start"):
        load_config(feed_start_file(tmp_path, spelling))
    plan = plan_reload(make_config(), feed_start_file(tmp_path, spelling))
    assert plan.error and not plan.applicable


def kill_switch_file(tmp_path: Path, spelling: str) -> Path:
    path = tmp_path / "config.yaml"
    text = yaml.safe_dump(base_config_dict(), sort_keys=False) + f"risk:\n  kill_switch: {spelling}\n"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("spelling", "value"), [("halt", "halt"), ("flatten", "flatten"), ("'off'", "off"), ('"off"', "off")]
)
def test_the_kill_switch_is_read_from_the_file(tmp_path: Path, spelling: str, value: str) -> None:
    assert load_config(kill_switch_file(tmp_path, spelling)).risk.kill_switch == value


@pytest.mark.parametrize("spelling", ["on", "yes", "true", "kill", "HALT", "1"])
def test_a_kill_switch_value_that_is_not_documented_is_refused(tmp_path: Path, spelling: str) -> None:
    """Nothing but "halt" and "flatten" engages it, and a near miss is an error, not a silent "off"."""
    with pytest.raises(ConfigError, match=r"risk\.kill_switch"):
        load_config(kill_switch_file(tmp_path, spelling))
    plan = plan_reload(make_config(), kill_switch_file(tmp_path, spelling))
    assert plan.error and not plan.applicable


def test_the_kill_switch_can_be_set_back_to_off_as_documented(tmp_path: Path) -> None:
    """ "Setting it back to "off" ..." - which an operator writes as ``kill_switch: off``."""
    assert load_config(kill_switch_file(tmp_path, "off")).risk.kill_switch == "off"


def test_load_config_reports_an_undecodable_file_as_a_config_error(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    text = yaml.safe_dump(base_config_dict(), sort_keys=False) + "# daily limit agreed with André\n"
    path.write_bytes(text.encode("latin-1"))
    with pytest.raises(ConfigError):
        load_config(path)


def test_load_config_rejects_duplicate_keys(tmp_path: Path) -> None:
    text = yaml.safe_dump(base_config_dict(), sort_keys=False)
    # Two top-level ``risk`` blocks: the tightened daily loss limit in the first one would be lost.
    text += "risk:\n  breakers:\n    daily_loss_pct: 1.0\n"
    text += "risk:\n  sizing:\n    risk_per_trade_pct: 0.25\n"
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="'risk' a second time"):
        load_config(path)
    plan = plan_reload(make_config(), path)
    assert plan.error and not plan.applicable


# --------------------------------------------------------------------------- fingerprint


def test_config_hash_is_stable_for_equal_configs(tmp_path: Path) -> None:
    first, second = make_config(), make_config()
    assert first is not second
    digest = config_hash(first)
    assert digest == config_hash(second) == config_hash(first)
    assert len(digest) == 16 and int(digest, 16) >= 0
    # Rebuilding from a dump changes nothing, and spelling out a default is not a policy change.
    assert config_hash(AppConfig.model_validate(first.model_dump())) == digest
    assert config_hash(make_config(edit(("risk.sizing.risk_per_trade_pct", 0.5)))) == digest
    # Neither is a file whose keys are in another order.
    plain = write_yaml(tmp_path, base_config_dict())
    reordered = tmp_path / "sorted.yaml"
    reordered.write_text(yaml.safe_dump(base_config_dict(), sort_keys=True), encoding="utf-8")
    assert plain.read_text(encoding="utf-8") != reordered.read_text(encoding="utf-8")
    on_disk = config_hash(load_config(plain))
    assert config_hash(load_config(reordered)) == on_disk == config_hash(resolve_paths(first, tmp_path))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("risk.sizing.risk_per_trade_pct", 0.75),
        ("risk.sizing.max_risk_per_trade_pct_equity", 2.0),
        ("risk.breakers.daily_loss_pct", 1.5),
        ("risk.breakers.daily_loss_amount", 500.0),
        ("risk.exposure.max_open_positions", 5),
        ("risk.exposure.max_group_leverage", {"jpy": 1.0}),
        ("risk.filters.max_spread_pips", 2.0),
        ("risk.correlation.enabled", False),
        ("risk.kill_switch", "halt"),
        ("rollout.guarded.risk_multiplier", 0.2),
        ("strategies.0.capital_weight", 0.4),
        ("strategies.1.risk_per_trade_pct", 0.2),
        ("strategies.1.params", {"entry_z": 2.5}),
        ("instruments.0.max_spread_pips", 1.5),
        ("data.feed.start", FIXED_START),
    ],
)
def test_config_hash_changes_when_the_policy_changes(path: str, value: Any) -> None:
    assert config_hash(make_config(edit((path, value)))) != config_hash(make_config())


# --------------------------------------------------------------------------- hot reload: plumbing


def test_reload_plan_flags() -> None:
    cfg = make_config()
    assert ReloadPlan(config=cfg).applicable and ReloadPlan(config=cfg).is_noop
    changed = ReloadPlan(config=cfg, changed=("risk.sizing.risk_per_trade_pct",))
    assert changed.applicable and not changed.is_noop
    blocked = ReloadPlan(config=cfg, changed=("data.history_bars",), blocked=("data.history_bars",))
    assert not blocked.applicable and not blocked.is_noop
    failed = ReloadPlan(config=None, error="boom")
    assert not failed.applicable and not failed.is_noop
    assert not ReloadPlan(config=cfg, error="boom").applicable


def test_an_identical_file_is_a_noop(tmp_path: Path) -> None:
    current, plan = plan_for(tmp_path)
    assert plan.applicable and plan.is_noop
    assert plan.changed == plan.blocked == plan.loosened == plan.disabled_strategies == ()
    assert plan.error == ""
    # ``current`` was built without a file ("may predate path resolution"); the candidate is the same
    # policy with its paths anchored at the file.
    assert current.system.data_dir == Path("var")
    assert plan.config == resolve_paths(current, tmp_path)


def test_reloading_the_file_the_engine_was_started_from_is_a_noop(tmp_path: Path) -> None:
    path = write_yaml(tmp_path, base_config_dict())
    running = load_config(path)
    plan = plan_reload(running, path)
    assert plan.is_noop and plan.changed == ()
    assert plan.config == running and config_hash(plan.config) == config_hash(running)


def test_the_same_file_in_another_directory_would_move_the_state_directory(tmp_path: Path) -> None:
    """Relative paths follow the file, so a copy elsewhere means another data directory: restart only."""
    first, second = tmp_path / "a", tmp_path / "b"
    running = load_config(write_yaml(first, base_config_dict()))
    plan = plan_reload(running, write_yaml(second, base_config_dict()))
    assert plan.error == "" and not plan.applicable
    assert "system.data_dir" in plan.blocked and "system.data_dir" in plan.changed
    assert plan.config is not None and plan.config.system.data_dir == second / "var"

    # With absolute paths the location of the file does not matter.
    pinned = edit(("system.data_dir", str(tmp_path / "state")), ("backtest.data_dir", str(tmp_path / "bars")))
    running = load_config(write_yaml(first, raw_config(pinned)))
    assert plan_reload(running, write_yaml(second, raw_config(pinned))).is_noop


def test_reformatting_the_file_is_a_noop(tmp_path: Path) -> None:
    current = make_config()
    raw = base_config_dict()
    raw["strategies"][0]["symbols"] = dict(reversed(list(raw["strategies"][0]["symbols"].items())))
    path = tmp_path / "config.yaml"
    path.write_text("# reviewed, no change\n" + yaml.safe_dump(raw, sort_keys=True), encoding="utf-8")
    plan = plan_reload(current, path)
    assert plan.is_noop and plan.changed == ()


def test_planning_a_reload_does_not_touch_the_running_config(tmp_path: Path) -> None:
    current = make_config()
    before = config_hash(current)
    plan_reload(current, write_yaml(tmp_path, raw_config(edit(("risk.sizing.risk_per_trade_pct", 0.1)))))
    plan_reload(current, write_yaml(tmp_path, raw_config(edit(("data.history_bars", 900)))))
    plan_reload(current, tmp_path / "missing.yaml")
    assert config_hash(current) == before and current == make_config()


# --------------------------------------------------------------------------- hot reload: allowed changes


def test_tightening_a_risk_limit_is_applicable_and_listed(tmp_path: Path) -> None:
    current, plan = plan_for(tmp_path, edit(("risk.sizing.risk_per_trade_pct", 0.25)))
    assert plan.applicable and not plan.is_noop
    assert plan.changed == ("risk.sizing.risk_per_trade_pct",)
    assert plan.blocked == () and plan.loosened == () and plan.disabled_strategies == ()
    assert plan.config is not None and plan.config.risk.sizing.risk_per_trade_pct == 0.25
    assert config_hash(plan.config) != config_hash(current)


LOOSENED: list[tuple[str, Pairs, Pairs]] = [
    # (dotted name expected in ``loosened``, values in the running config, values in the candidate)
    ("risk.sizing.risk_per_trade_pct", [], [("risk.sizing.risk_per_trade_pct", 0.9)]),
    ("risk.sizing.max_risk_per_trade_pct_equity", [], [("risk.sizing.max_risk_per_trade_pct_equity", 2.0)]),
    ("risk.sizing.max_trade_leverage", [], [("risk.sizing.max_trade_leverage", 5.0)]),
    ("risk.sizing.max_stop_pct", [], [("risk.sizing.max_stop_pct", 8.0)]),
    ("risk.exposure.max_gross_leverage", [], [("risk.exposure.max_gross_leverage", 8.0)]),
    ("risk.exposure.max_symbol_leverage", [], [("risk.exposure.max_symbol_leverage", 3.5)]),
    ("risk.exposure.max_currency_leverage", [], [("risk.exposure.max_currency_leverage", 5.0)]),
    ("risk.exposure.max_open_positions", [], [("risk.exposure.max_open_positions", 10)]),
    ("risk.exposure.max_positions_per_symbol", [], [("risk.exposure.max_positions_per_symbol", 3)]),
    ("risk.exposure.max_open_risk_pct", [], [("risk.exposure.max_open_risk_pct", 5.0)]),
    ("risk.exposure.max_margin_utilization", [], [("risk.exposure.max_margin_utilization", 0.8)]),
    ("risk.exposure.bucket_leverage", [], [("risk.exposure.bucket_leverage", 8.0)]),
    ("risk.exposure.default_group_leverage", [], [("risk.exposure.default_group_leverage", 6.0)]),
    (
        "risk.exposure.max_group_leverage.usd_majors",
        [("risk.exposure.max_group_leverage", {"usd_majors": 2.0})],
        [("risk.exposure.max_group_leverage", {"usd_majors": 3.0})],
    ),
    ("risk.breakers.daily_loss_pct", [], [("risk.breakers.daily_loss_pct", 3.0)]),
    (
        "risk.breakers.daily_loss_amount",
        [("risk.breakers.daily_loss_amount", 500.0)],
        [("risk.breakers.daily_loss_amount", 900.0)],
    ),
    ("risk.breakers.max_drawdown_pct", [], [("risk.breakers.max_drawdown_pct", 15.0)]),
    ("risk.breakers.strategy.max_drawdown_pct", [], [("risk.breakers.strategy.max_drawdown_pct", 30.0)]),
    (
        "risk.breakers.strategy.max_consecutive_losses",
        [],
        [("risk.breakers.strategy.max_consecutive_losses", 9)],
    ),
    ("risk.filters.max_spread_pips", [], [("risk.filters.max_spread_pips", 4.0)]),
    ("risk.filters.max_slippage_pips", [], [("risk.filters.max_slippage_pips", 6.0)]),
    ("risk.filters.max_intent_age_ms", [], [("risk.filters.max_intent_age_ms", 60_000)]),
    ("risk.throttle.max_entries_per_day", [], [("risk.throttle.max_entries_per_day", 80)]),
    ("risk.correlation.max_cluster_risk_pct", [], [("risk.correlation.max_cluster_risk_pct", 3.0)]),
    ("risk.correlation.max_portfolio_risk_pct", [], [("risk.correlation.max_portfolio_risk_pct", 4.0)]),
    ("rollout.guarded.risk_multiplier", [], [("rollout.guarded.risk_multiplier", 0.5)]),
    ("rollout.guarded.max_daily_loss_pct", [], [("rollout.guarded.max_daily_loss_pct", 1.0)]),
    ("strategies.meanrev.capital_weight", [], [("strategies.1.capital_weight", 0.5)]),
    (
        "strategies.trend.risk_per_trade_pct",
        [("strategies.0.risk_per_trade_pct", 0.25)],
        [("strategies.0.risk_per_trade_pct", 0.75)],
    ),
]

REMOVED_CAPS: list[tuple[str, Pairs, Pairs]] = [
    (
        "risk.breakers.daily_loss_amount",
        [("risk.breakers.daily_loss_amount", 500.0)],
        [("risk.breakers.daily_loss_amount", None)],
    ),
    ("rollout.guarded.max_qty", [("rollout.guarded.max_qty", "1000")], [("rollout.guarded.max_qty", None)]),
    (
        "risk.exposure.max_group_leverage.usd_majors",
        [("risk.exposure.max_group_leverage", {"usd_majors": 2.0})],
        [("risk.exposure.max_group_leverage", {})],
    ),
]


@pytest.mark.parametrize(
    ("name", "running", "candidate"), LOOSENED + REMOVED_CAPS, ids=lambda v: v if isinstance(v, str) else ""
)
def test_a_loosened_limit_is_applied_but_reported(
    tmp_path: Path, name: str, running: Pairs, candidate: Pairs
) -> None:
    _, plan = plan_for(tmp_path, edit(*running, *candidate), running=edit(*running))
    assert plan.applicable and plan.blocked == ()
    assert any(entry.startswith(name) for entry in plan.loosened), plan.loosened
    assert len(plan.loosened) == 1


@pytest.mark.parametrize(
    ("name", "running", "candidate"), LOOSENED + REMOVED_CAPS, ids=lambda v: v if isinstance(v, str) else ""
)
def test_the_same_change_in_the_tightening_direction_is_not_reported(
    tmp_path: Path, name: str, running: Pairs, candidate: Pairs
) -> None:
    # Run with the looser value and reload the tighter one.
    _, plan = plan_for(tmp_path, edit(*running), running=edit(*running, *candidate))
    assert plan.applicable and plan.changed and plan.loosened == ()


@pytest.mark.parametrize(
    ("name", "running", "candidate"),
    [
        pytest.param(
            "strategies.trend.risk_per_trade_pct",
            [],
            [("strategies.0.risk_per_trade_pct", 5.0)],
            id="strategy-risk-override-introduced",
        ),
        pytest.param(
            "strategies.trend.risk_per_trade_pct",
            [("strategies.0.risk_per_trade_pct", 0.25)],
            [("strategies.0.risk_per_trade_pct", None)],
            id="strategy-risk-override-removed",
        ),
        pytest.param(
            "rollout.guarded.max_qty",
            [("rollout.guarded.max_qty", "1000")],
            [("rollout.guarded.max_qty", "5000")],
            id="guarded-max-qty-raised",
        ),
        pytest.param(
            "strategies.trend.symbols",
            [("strategies.0.symbols", {"EUR_USD": 0.5, "GBP_USD": 1.0, "USD_JPY": 1.0})],
            [("strategies.0.symbols", {"EUR_USD": 1.0, "GBP_USD": 1.0, "USD_JPY": 1.0})],
            id="symbol-weight-raised",
        ),
        pytest.param(
            "strategies.trend.max_positions",
            [("strategies.0.max_positions", 1)],
            [("strategies.0.max_positions", 3)],
            id="strategy-max-positions-raised",
        ),
        pytest.param(
            "risk.correlation.enabled",
            [],
            [("risk.correlation.enabled", False)],
            id="correlation-control-disabled",
        ),
        pytest.param(
            "risk.health.enabled",
            [],
            [("risk.health.enabled", False)],
            id="health-control-disabled",
        ),
    ],
)
def test_other_ways_of_loosening_the_policy_are_not_silent(
    tmp_path: Path, name: str, running: Pairs, candidate: Pairs
) -> None:
    """``loosened``: "Changes that loosen a limit; applied, but surfaced loudly."

    Blocking the change would satisfy this just as well as reporting it.
    """
    _, plan = plan_for(tmp_path, edit(*running, *candidate), running=edit(*running))
    assert not plan.error and plan.changed
    assert plan.blocked or any(entry.startswith(name) for entry in plan.loosened)


@pytest.mark.parametrize(
    ("changed", "pairs"),
    [
        ("alerts.dedup_window_s", [("alerts.dedup_window_s", 30.0)]),
        ("news.before_min", [("news.before_min", 30)]),
        ("rollout.guarded.alert_every_trade", [("rollout.guarded.alert_every_trade", False)]),
        ("risk.throttle.max_entries_per_minute", [("risk.throttle.max_entries_per_minute", 2)]),
        # "Honoured at start-up and on hot reload" - and engaging it loosens nothing.
        ("risk.kill_switch", [("risk.kill_switch", "halt")]),
        ("risk.kill_switch", [("risk.kill_switch", "flatten")]),
        ("strategies.trend.capital_weight", [("strategies.0.capital_weight", 0.4)]),
        ("strategies.trend.risk_per_trade_pct", [("strategies.0.risk_per_trade_pct", 0.1)]),
        ("strategies.trend.max_positions", [("strategies.0.max_positions", 1)]),
        ("strategies.trend.cooldown", [("strategies.0.cooldown", {"bars_after_stop": 4})]),
        ("strategies.trend.allowed_regimes", [("strategies.0.allowed_regimes", ["TREND_HIGH_VOL"])]),
        ("strategies.trend.allowed_sessions", [("strategies.0.allowed_sessions", ["london"])]),
        ("strategies.trend.params", [("strategies.0.params", {"stop_atr_mult": 3.0})]),
    ],
)
def test_risk_policy_and_strategy_parameters_may_change_while_running(
    tmp_path: Path, changed: str, pairs: Pairs
) -> None:
    _, plan = plan_for(tmp_path, edit(*pairs))
    assert plan.applicable and not plan.is_noop
    assert plan.changed == (changed,)
    assert plan.blocked == () and plan.loosened == ()


def test_the_slippage_block_can_be_tuned_while_running(tmp_path: Path) -> None:
    """ "A strategy whose recent entries slipped more than this on average gets no new entries...
    judged on at least this many trades closed within the lookback, after which it may try again." """
    min_trades, lookback = "risk.filters.slippage_min_trades", "risk.filters.slippage_lookback_hours"
    running = edit((min_trades, 5), (lookback, 12.0))
    # Judged on fewer trades and remembered for longer: the block bites sooner and lasts longer.
    _, plan = plan_for(tmp_path, edit((min_trades, 3), (lookback, 36.0)), running=running)
    assert plan.applicable and plan.blocked == () and plan.loosened == ()
    assert set(plan.changed) == {min_trades, lookback}
    assert plan.config is not None
    filters = plan.config.risk.filters
    assert (filters.slippage_min_trades, filters.slippage_lookback_hours) == (3, 36.0)


def test_releasing_the_kill_switch_in_the_file_is_a_hot_change_too(tmp_path: Path) -> None:
    for engaged in ("halt", "flatten"):
        _, plan = plan_for(tmp_path, running=edit(("risk.kill_switch", engaged)))
        assert plan.applicable and plan.changed == ("risk.kill_switch",) and plan.blocked == ()
        assert plan.config is not None and plan.config.risk.kill_switch == "off"


def test_disabling_a_strategy_is_applicable_and_reported(tmp_path: Path) -> None:
    _, plan = plan_for(tmp_path, edit(("strategies.1.enabled", False)))
    assert plan.applicable
    assert plan.disabled_strategies == ("meanrev",)
    assert plan.changed == ("strategies.meanrev.enabled",)
    assert plan.blocked == () and plan.loosened == ()
    assert plan.config is not None and [s.id for s in plan.config.enabled_strategies()] == ["trend"]


def test_disabling_every_strategy_reports_each_of_them(tmp_path: Path) -> None:
    _, plan = plan_for(tmp_path, edit(("strategies.0.enabled", False), ("strategies.1.enabled", False)))
    assert plan.applicable and sorted(plan.disabled_strategies) == ["meanrev", "trend"]


# --------------------------------------------------------------------------- hot reload: blocked changes


BLOCKED: list[tuple[str, Mutation, str]] = [
    ("instrument-added", add_instrument("AUD_USD", group="usd_majors"), "instruments"),
    (
        "instrument-removed",
        lambda raw: (raw["instruments"].pop(1), strategy(raw, "trend")["symbols"].pop("GBP_USD")),
        "instruments",
    ),
    ("instrument-pip-size", edit(("instruments.2.pip_size", "0.001")), "instruments"),
    ("instrument-spread-override", edit(("instruments.0.max_spread_pips", 1.5)), "instruments"),
    ("instrument-sim-costs", edit(("instruments.0.sim.spread_pips", 0.2)), "instruments"),
    ("data-history", edit(("data.history_bars", 800)), "data."),
    ("data-timeframes", edit(("data.timeframes", ["M15", "H1", "H4"])), "data."),
    ("data-guard", edit(("data.guard.max_feed_age_ms", 9_000)), "data."),
    ("data-feed-type", edit(("data.feed", {"type": "replay", "path": "bars"})), "data.feed"),
    ("data-feed-seed", edit(("data.feed.seed", 11)), "data.feed.seed"),
    ("data-feed-speed", edit(("data.feed.speed", 60.0)), "data.feed.speed"),
    ("data-feed-start", edit(("data.feed.start", FIXED_START)), "data.feed.start"),
    ("data-feed-environment", edit(("data.feed.environment", "live")), "data.feed.environment"),
    ("data-feed-credentials", edit(("data.feed.token_env", "OTHER_TOKEN")), "data.feed.token_env"),
    ("books-paper-cash", edit(("books.paper.venue", {"type": "paper", "starting_cash": "50000"})), "books."),
    (
        "books-paper-venue",
        edit(("books.paper.venue", {"type": "oanda"}), ("data.feed", {"type": "oanda"})),
        "books.paper.venue",
    ),
    ("books-live-added", edit(("books.live", {"venue": {"type": "oanda"}})), "books."),
    ("execution-ttl", edit(("execution.entry_ttl_s", 600)), "execution."),
    ("execution-retry", edit(("execution.retry.max_attempts", 9)), "execution."),
    ("system-prefix", edit(("system.client_id_prefix", "zz")), "system."),
    ("system-data-dir", edit(("system.data_dir", "elsewhere")), "system."),
    ("regime-thresholds", edit(("regime.trend_adx_enter", 30.0)), "regime."),
    ("sessions-buffers", edit(("sessions.close_buffer_min", 5)), "sessions."),
    ("persistence-fsync", edit(("persistence.fsync", "always")), "persistence."),
    ("reconciliation-policy", edit(("reconciliation.mismatch_policy", "halt_only")), "reconciliation."),
    (
        "strategy-symbol-added",
        lambda raw: strategy(raw, "meanrev")["symbols"].update({"GBP_USD": 0.5}),
        "strategies.meanrev.symbols",
    ),
    (
        "strategy-symbol-removed",
        lambda raw: strategy(raw, "trend")["symbols"].pop("USD_JPY"),
        "strategies.trend.symbols",
    ),
    (
        "strategy-symbol-swapped",
        edit(("strategies.1.symbols", {"GBP_USD": 1.0})),
        "strategies.meanrev.symbols",
    ),
    ("strategy-mode", edit(("strategies.1.mode", "shadow")), "strategies.meanrev.mode"),
    ("strategy-stage", edit(("strategies.1.stage", "full")), "strategies.meanrev.stage"),
    ("strategy-timeframe", edit(("strategies.1.timeframe", "M15")), "strategies.meanrev.timeframe"),
    (
        "strategy-regime-timeframe",
        edit(("strategies.1.regime_timeframe", "H1")),
        "strategies.meanrev.regime_timeframe",
    ),
    ("strategy-type", edit(("strategies.1.type", "trend_following")), "strategies.meanrev.type"),
    ("strategy-added", add_strategy(), "strategies.extra"),
    ("strategy-removed", lambda raw: raw["strategies"].pop(1), "strategies.meanrev"),
    ("strategy-renamed", edit(("strategies.1.id", "meanrev_v2")), "strategies.meanrev"),
]


@pytest.mark.parametrize(("mutate", "needle"), [pytest.param(m, n, id=i) for i, m, n in BLOCKED])
def test_structural_changes_need_a_restart(tmp_path: Path, mutate: Mutation, needle: str) -> None:
    _, plan = plan_for(tmp_path, mutate)
    assert plan.error == ""
    assert not plan.applicable and not plan.is_noop
    assert any(entry.startswith(needle) for entry in plan.blocked), plan.blocked
    assert any(entry.startswith(needle) for entry in plan.changed), plan.changed


def test_moving_or_dropping_a_fixed_market_start_needs_a_restart(tmp_path: Path) -> None:
    """The market's clock is set once, when the feed is built."""
    pinned = edit(("data.feed.start", FIXED_START))
    for candidate in (edit(("data.feed.start", "2026-03-11T09:00:00Z")), None):
        _, plan = plan_for(tmp_path, candidate, running=pinned)
        assert plan.error == "" and not plan.applicable
        assert plan.changed == plan.blocked == ("data.feed.start",)
    # The same start again is no change at all: a risk edit next to it stays hot.
    current, plan = plan_for(tmp_path, pinned, running=pinned)
    assert plan.is_noop and plan.config is not None and plan.config.data.feed.start == NINE_UTC
    assert config_hash(resolve_paths(current, tmp_path)) == config_hash(plan.config)
    _, plan = plan_for(
        tmp_path, edit(("data.feed.start", FIXED_START), ("risk.kill_switch", "halt")), running=pinned
    )
    assert plan.applicable and plan.changed == ("risk.kill_switch",)


def test_a_reload_cannot_set_a_freshness_limit_the_running_feed_cannot_meet(tmp_path: Path) -> None:
    """The freshness limit of the risk filters is hot, the pace of the feed is not: they are checked
    against each other on reload exactly as at start-up."""
    fast = ("data.feed.speed", 100)  # a quote every 2 market seconds
    _, plan = plan_for(tmp_path, edit(fast, (QUOTE_AGE, 1_500)), running=edit(fast))
    assert plan.config is None and not plan.applicable
    assert QUOTE_AGE in plan.error
    # A tighter limit the feed can still meet is an ordinary hot change.
    _, plan = plan_for(tmp_path, edit(fast, (QUOTE_AGE, 4_500)), running=edit(fast))
    assert plan.applicable and plan.changed == (QUOTE_AGE,) and plan.loosened == ()
    assert plan.config is not None and plan.config.risk.filters.max_quote_age_ms == 4_500


def test_enabling_a_strategy_needs_a_restart_for_warm_up(tmp_path: Path) -> None:
    _, plan = plan_for(
        tmp_path, edit(("strategies.1.enabled", True)), running=edit(("strategies.1.enabled", False))
    )
    assert not plan.applicable
    assert plan.disabled_strategies == ()
    assert any(entry.startswith("strategies.meanrev.enabled") for entry in plan.blocked)


def test_one_blocked_change_blocks_the_hot_changes_that_come_with_it(tmp_path: Path) -> None:
    _, plan = plan_for(
        tmp_path,
        edit(
            ("risk.sizing.risk_per_trade_pct", 0.9),
            ("strategies.1.enabled", False),
            ("data.history_bars", 800),
        ),
    )
    assert not plan.applicable
    assert set(plan.changed) == {
        "risk.sizing.risk_per_trade_pct",
        "strategies.meanrev.enabled",
        "data.history_bars",
    }
    assert plan.blocked == ("data.history_bars",)
    # The plan still tells the operator everything the file would have done.
    assert plan.disabled_strategies == ("meanrev",)
    assert any(entry.startswith("risk.sizing.risk_per_trade_pct") for entry in plan.loosened)


# --------------------------------------------------------------------------- hot reload: invalid candidates


@pytest.mark.parametrize(
    ("mutate", "needle"),
    [
        pytest.param(edit(("risk.sizing.risk_per_trade_pc", 0.1)), "risk_per_trade_pc", id="unknown-key"),
        pytest.param(
            edit(("risk.sizing.risk_per_trade_pct", -2.0)), "risk.sizing.risk_per_trade_pct", id="bad-value"
        ),
        pytest.param(edit(("strategies.0.capital_weight", 0.9)), "weight", id="cross-check"),
        pytest.param(
            edit(("risk.breakers.daily_loss_pct", 50.0)), "daily_loss_pct", id="inconsistent-limits"
        ),
        pytest.param(lambda raw: raw.pop("instruments"), "instruments", id="missing-section"),
    ],
)
def test_an_invalid_candidate_is_an_error_and_never_applicable(
    tmp_path: Path, mutate: Mutation, needle: str
) -> None:
    _, plan = plan_for(tmp_path, mutate)
    assert plan.config is None
    assert plan.error and needle in plan.error
    assert not plan.applicable and not plan.is_noop
    assert plan.changed == plan.blocked == plan.loosened == plan.disabled_strategies == ()


@pytest.mark.parametrize(
    "text",
    [None, "", "risk: [unterminated\n", "- a\n- list\n"],
    ids=["missing", "empty", "malformed", "list"],
)
def test_an_unreadable_candidate_is_an_error_and_never_applicable(tmp_path: Path, text: str | None) -> None:
    path = tmp_path / "candidate.yaml"
    if text is not None:
        path.write_text(text, encoding="utf-8")
    plan = plan_reload(make_config(), path)
    assert plan.config is None and plan.error and str(path) in plan.error
    assert not plan.applicable and not plan.is_noop


def test_an_undecodable_candidate_is_an_error_plan_not_an_exception(tmp_path: Path) -> None:
    path = tmp_path / "candidate.yaml"
    text = yaml.safe_dump(base_config_dict(), sort_keys=False) + "# café\n"
    path.write_bytes(text.encode("latin-1"))
    plan = plan_reload(make_config(), path)
    assert plan.error and not plan.applicable


# --------------------------------------------------------------------------- loosening, in every direction

LOOSER_WHEN_SMALLER: list[tuple[str, Pairs, Pairs]] = [
    ("risk.sizing.min_stop_pips", [], [("risk.sizing.min_stop_pips", 1.0)]),
    ("risk.sizing.min_stop_spread_mult", [], [("risk.sizing.min_stop_spread_mult", 1.0)]),
    ("risk.sizing.slippage_allowance_pips", [], [("risk.sizing.slippage_allowance_pips", 0.1)]),
    ("risk.filters.slippage_lookback_hours", [], [("risk.filters.slippage_lookback_hours", 1.0)]),
    ("risk.health.degrade_expectancy_r", [], [("risk.health.degrade_expectancy_r", -0.1)]),
    ("risk.health.quarantine_expectancy_r", [], [("risk.health.quarantine_expectancy_r", -0.5)]),
    ("risk.health.degrade_profit_factor", [], [("risk.health.degrade_profit_factor", 0.8)]),
    ("risk.health.quarantine_profit_factor", [], [("risk.health.quarantine_profit_factor", 0.5)]),
    ("risk.health.probation_trades", [], [("risk.health.probation_trades", 5)]),
    (
        "risk.health.auto_probation_after_hours",
        [("risk.health.auto_probation_after_hours", 48.0)],
        [("risk.health.auto_probation_after_hours", 12.0)],
    ),
    ("news.before_min", [], [("news.before_min", 5)]),
    ("news.after_min", [], [("news.after_min", 0)]),
    ("rollout.gates.paper_to_guarded.min_trades", [], [("rollout.gates.paper_to_guarded.min_trades", 5)]),
    (
        "rollout.gates.guarded_to_full.min_expectancy_r",
        [],
        [("rollout.gates.guarded_to_full.min_expectancy_r", -1.0)],
    ),
    (
        "strategies.trend.cooldown.bars_after_stop",
        [("strategies.0.cooldown", {"bars_after_stop": 4})],
        [("strategies.0.cooldown", {"bars_after_stop": 1})],
    ),
    (
        "strategies.meanrev.cooldown.seconds_after_stop",
        [("strategies.1.cooldown", {"seconds_after_stop": 900})],
        [("strategies.1.cooldown", {"seconds_after_stop": 0})],
    ),
]

LOOSER_WHEN_LARGER: list[tuple[str, Pairs, Pairs]] = [
    ("risk.exposure.max_open_risk_pct", [], [("risk.exposure.max_open_risk_pct", 6.0)]),
    ("risk.exposure.max_positions_per_symbol", [], [("risk.exposure.max_positions_per_symbol", 4)]),
    ("risk.filters.slippage_min_trades", [], [("risk.filters.slippage_min_trades", 10)]),
    ("risk.filters.max_quote_age_ms", [], [("risk.filters.max_quote_age_ms", 9_000)]),
    ("risk.correlation.cluster_threshold", [], [("risk.correlation.cluster_threshold", 0.9)]),
    ("risk.correlation.stress_threshold", [], [("risk.correlation.stress_threshold", 0.8)]),
    ("risk.correlation.stress_multiplier", [], [("risk.correlation.stress_multiplier", 0.9)]),
    ("risk.health.min_trades", [], [("risk.health.min_trades", 20)]),
    ("risk.health.degrade_slippage_ratio", [], [("risk.health.degrade_slippage_ratio", 3.0)]),
    ("risk.health.quarantine_slippage_ratio", [], [("risk.health.quarantine_slippage_ratio", 6.0)]),
    ("risk.health.max_signal_to_fill_s", [], [("risk.health.max_signal_to_fill_s", 60.0)]),
    ("risk.health.degraded_multiplier", [], [("risk.health.degraded_multiplier", 0.8)]),
    ("risk.health.probation_multiplier", [], [("risk.health.probation_multiplier", 0.5)]),
    ("rollout.guarded.max_qty", [("rollout.guarded.max_qty", "1000")], [("rollout.guarded.max_qty", "5000")]),
    (
        "rollout.gates.shadow_to_paper.max_drawdown_pct",
        [],
        [("rollout.gates.shadow_to_paper.max_drawdown_pct", 25.0)],
    ),
    (
        "strategies.trend.symbols.EUR_USD",
        [("strategies.0.symbols", {"EUR_USD": 0.5, "GBP_USD": 1.0, "USD_JPY": 1.0})],
        [("strategies.0.symbols", {"EUR_USD": 1.0, "GBP_USD": 1.0, "USD_JPY": 1.0})],
    ),
    (
        "strategies.trend.max_positions",
        [("strategies.0.max_positions", 1)],
        [("strategies.0.max_positions", 3)],
    ),
    # No cap of its own means the global one, which is larger here.
    ("strategies.trend.max_positions", [("strategies.0.max_positions", 1)], []),
    # An override above the default it replaces, and a tighter override dropped.
    ("strategies.trend.risk_per_trade_pct", [], [("strategies.0.risk_per_trade_pct", 5.0)]),
    ("strategies.trend.risk_per_trade_pct", [("strategies.0.risk_per_trade_pct", 0.25)], []),
]

SWITCHES: list[tuple[str, Pairs, Pairs]] = [
    ("risk.exposure.allow_opposing_positions", [], [("risk.exposure.allow_opposing_positions", True)]),
    ("risk.breakers.flatten_on_max_drawdown", [], [("risk.breakers.flatten_on_max_drawdown", False)]),
    (
        "risk.breakers.flatten_on_daily_loss",
        [("risk.breakers.flatten_on_daily_loss", True)],
        [("risk.breakers.flatten_on_daily_loss", False)],
    ),
    ("risk.correlation.enabled", [], [("risk.correlation.enabled", False)]),
    ("risk.health.enabled", [], [("risk.health.enabled", False)]),
    # The automatic way out of quarantine did not exist before.
    ("risk.health.auto_probation_after_hours", [], [("risk.health.auto_probation_after_hours", 24.0)]),
    ("news.impacts", [("news.impacts", ["high", "medium"])], [("news.impacts", ["high"])]),
    ("news.stale_policy", [("news.stale_policy", "halt_entries")], [("news.stale_policy", "alert")]),
    ("news.stale_policy", [], [("news.stale_policy", "ignore")]),
    ("news.calendar_file", [("news.calendar_file", "calendar.json")], []),
    (
        "strategies.trend.allowed_regimes",
        [("strategies.0.allowed_regimes", ["TREND_HIGH_VOL"])],
        [("strategies.0.allowed_regimes", ["TREND_HIGH_VOL", "RANGE_BOUND"])],
    ),
    # Dropping a narrower list falls back to the strategy type's own, wider one.
    ("strategies.trend.allowed_regimes", [("strategies.0.allowed_regimes", ["TREND_HIGH_VOL"])], []),
    (
        "strategies.trend.allowed_sessions",
        [("strategies.0.allowed_sessions", ["london"])],
        [("strategies.0.allowed_sessions", ["london", "new_york"])],
    ),
    # Trend following trades any session unless it is told otherwise.
    ("strategies.trend.allowed_sessions", [("strategies.0.allowed_sessions", ["london"])], []),
]

EVERY_DIRECTION = LOOSER_WHEN_SMALLER + LOOSER_WHEN_LARGER + SWITCHES


@pytest.mark.parametrize(("name", "running", "candidate"), EVERY_DIRECTION)
def test_loosening_is_reported_whichever_way_the_number_or_switch_moves(
    tmp_path: Path, name: str, running: Pairs, candidate: Pairs
) -> None:
    """A limit can be loosened by raising it, by lowering it, by switching it off or by removing it."""
    _, plan = plan_for(tmp_path, edit(*candidate), running=edit(*running))
    assert plan.applicable and plan.blocked == ()
    assert len(plan.loosened) == 1 and plan.loosened[0].startswith(f"{name}: "), plan.loosened


@pytest.mark.parametrize(("name", "running", "candidate"), EVERY_DIRECTION)
def test_the_opposite_move_is_a_tightening_and_is_not_reported(
    tmp_path: Path, name: str, running: Pairs, candidate: Pairs
) -> None:
    _, plan = plan_for(tmp_path, edit(*running), running=edit(*candidate))
    assert plan.applicable and plan.changed and plan.loosened == ()


@pytest.mark.parametrize(
    ("running", "candidate"),
    [
        # The same regimes and sessions spelled out, in another order, or narrowed.
        ([], [("strategies.0.allowed_regimes", ["TREND_LOW_VOL", "TREND_HIGH_VOL"])]),
        ([], [("strategies.0.allowed_sessions", ["london"])]),
        ([], [("strategies.1.allowed_regimes", ["RANGE_BOUND"])]),
        # A strategy cap above the global one never bit; removing it changes nothing.
        ([("strategies.0.max_positions", 7)], []),
        # An override equal to the default it replaces.
        ([], [("strategies.0.risk_per_trade_pct", 0.5)]),
        # A group cap written out at the value it already inherited.
        ([], [("risk.exposure.max_group_leverage", {"jpy": 4.0})]),
        # Another calendar is another set of blackouts, not fewer of them.
        ([("news.calendar_file", "calendar.json")], [("news.calendar_file", "other.json")]),
        ([], [("news.impacts", ["high", "medium"])]),
        ([], [("alerts.max_per_minute", 5)]),
    ],
)
def test_changes_that_permit_nothing_new_are_not_reported(
    tmp_path: Path, running: Pairs, candidate: Pairs
) -> None:
    _, plan = plan_for(tmp_path, edit(*candidate), running=edit(*running))
    assert plan.applicable and plan.changed and plan.loosened == ()


def test_a_lower_global_default_does_not_hide_a_strategy_whose_own_risk_went_up(tmp_path: Path) -> None:
    """The global figure is tightened and one strategy is given more than it had: one of each."""
    _, plan = plan_for(
        tmp_path, edit(("risk.sizing.risk_per_trade_pct", 0.25), ("strategies.0.risk_per_trade_pct", 0.75))
    )
    assert plan.applicable
    assert [entry.split(":")[0] for entry in plan.loosened] == ["strategies.trend.risk_per_trade_pct"]


def test_a_strategy_override_that_only_keeps_pace_with_a_lower_default_is_not_reported(
    tmp_path: Path,
) -> None:
    # 0.5 (inherited) -> 0.4 (its own): less than before, although the override is new.
    _, plan = plan_for(
        tmp_path, edit(("risk.sizing.risk_per_trade_pct", 0.25), ("strategies.0.risk_per_trade_pct", 0.4))
    )
    assert plan.applicable and plan.loosened == ()


def test_tuning_one_gate_keeps_the_defaults_of_the_others() -> None:
    defaults = make_config().rollout.gates
    tuned = make_config(edit(("rollout.gates.paper_to_guarded.min_trades", 5))).rollout.gates
    assert set(tuned) == set(defaults) == {"shadow_to_paper", "paper_to_guarded", "guarded_to_full"}
    assert tuned["paper_to_guarded"].min_trades == 5
    assert tuned["paper_to_guarded"].min_days == defaults["paper_to_guarded"].min_days == 15
    assert tuned["guarded_to_full"] == defaults["guarded_to_full"]
    assert "rollout.gates.no_such_gate" in config_error(edit(("rollout.gates.no_such_gate.min_trades", 5)))


# --------------------------------------------------------------------------- hot sections, cold settings


@pytest.mark.parametrize(
    ("pairs", "needle"),
    [
        ([("alerts.sinks", [{"type": "log", "min_severity": "warning"}])], "alerts.sinks"),
        ([("risk.correlation.timeframe", "M15")], "risk.correlation.timeframe"),
    ],
)
def test_a_setting_that_is_only_read_at_start_up_needs_a_restart(
    tmp_path: Path, pairs: Pairs, needle: str
) -> None:
    """The alert sinks and the correlation series are built once.  Accepting a new value while running
    would report a change that never took effect."""
    _, plan = plan_for(tmp_path, edit(*pairs))
    assert plan.error == "" and not plan.applicable
    assert [entry for entry in plan.blocked if entry.startswith(needle)] == [
        f"{needle} (read only when the engine starts)"
    ]
    assert needle in plan.changed


# --------------------------------------------------------------------------- fingerprint and location


def test_the_fingerprint_does_not_depend_on_where_the_file_lives(tmp_path: Path) -> None:
    first = load_config(write_yaml(tmp_path / "a", base_config_dict()))
    second = load_config(write_yaml(tmp_path / "b" / "deeper", base_config_dict()))
    assert first.system.data_dir != second.system.data_dir
    assert config_hash(first) == config_hash(second) == config_hash(make_config())
    # A path written out in full is part of what the file says.
    pinned = load_config(
        write_yaml(tmp_path / "c", raw_config(edit(("system.data_dir", str(tmp_path / "a" / "var")))))
    )
    assert pinned.system.data_dir == first.system.data_dir
    assert config_hash(pinned) != config_hash(first)
    assert pinned.anchored == first.anchored - {"system.data_dir"}


def test_a_copy_pointed_somewhere_else_still_has_a_fingerprint(tmp_path: Path) -> None:
    loaded = load_config(write_yaml(tmp_path / "conf", base_config_dict()))
    elsewhere = tmp_path / "scratch" / "state"
    moved = loaded.model_copy(update={"system": loaded.system.model_copy(update={"data_dir": elsewhere})})
    assert moved.anchor == loaded.anchor and moved.system.data_dir == elsewhere
    assert config_hash(moved) != config_hash(loaded)
    assert config_hash(moved) == config_hash(moved.model_copy())


def test_the_market_start_is_one_instant_however_it_is_written(tmp_path: Path) -> None:
    utc = make_config(edit(("data.feed.start", "2026-03-10T09:00:00Z")))
    offset = make_config(edit(("data.feed.start", "2026-03-10T10:00:00+01:00")))
    assert utc.data.feed.start == offset.data.feed.start == datetime(2026, 3, 10, 9, 0, tzinfo=UTC)
    assert utc == offset and config_hash(utc) == config_hash(offset)
    # So re-spelling it in the file is not a change that needs a restart.
    plan = plan_reload(
        utc, write_yaml(tmp_path, raw_config(edit(("data.feed.start", "2026-03-10T04:00:00-05:00"))))
    )
    assert plan.is_noop


# --------------------------------------------------------------------------- real venues


LIVE_BOOK = [
    ("strategies.0.mode", "live"),
    ("books.live", {"venue": {"type": "oanda", "environment": "live"}}),
]


def test_a_real_venue_is_only_driven_by_its_own_prices() -> None:
    """Orders sent to a broker on the strength of made-up or replayed prices would be real orders."""
    practice = ("books.paper.venue", {"type": "oanda"})
    for feed in ({}, {"type": "replay", "path": "bars"}):
        message = config_error(edit(practice, ("data.feed", feed)))
        assert "books.paper" in message and "data.feed.type" in message
    assert make_config(edit(practice, ("data.feed", {"type": "oanda"}))).books.paper.venue.type == "oanda"


def test_a_live_account_needs_the_live_venues_prices() -> None:
    message = config_error(edit(*LIVE_BOOK, ("data.feed", {"type": "oanda"})))
    assert "books.live" in message and "data.feed.environment" in message
    cfg = make_config(edit(*LIVE_BOOK, ("data.feed", {"type": "oanda", "environment": "live"})))
    assert cfg.active_modes() == [StrategyMode.LIVE, StrategyMode.PAPER]
    # A practice account may be driven by live prices; the reverse is what is refused.
    make_config(
        edit(
            ("strategies.0.mode", "live"),
            ("books.live", {"venue": {"type": "oanda"}}),
            ("data.feed", {"type": "oanda", "environment": "live"}),
        )
    )


def test_a_book_nobody_trades_is_not_held_to_the_feed_rule() -> None:
    # No enabled strategy is in live mode, so the live book is never built.
    cfg = make_config(edit(("books.live", {"venue": {"type": "oanda", "environment": "live"}})))
    assert StrategyMode.LIVE not in cfg.active_modes()


# --------------------------------------------------------------------------- strategies judged at load


@pytest.mark.parametrize(
    ("pairs", "needle"),
    [
        ([("strategies.1.params", {"entry_z": -1.0})], "strategy meanrev: invalid params"),
        ([("strategies.1.params", {"no_such_parameter": 1})], "strategy meanrev: invalid params"),
        ([("strategies.0.type", "no_such_type")], "unknown strategy type"),
        # A time stop further out than the bars the engine keeps could never fire.
        ([("strategies.1.params", {"max_hold_bars": 600})], "data.history_bars keeps only 500"),
        (
            [("data.history_bars", 200), ("strategies.1.params", {"lookback": 300})],
            "data.history_bars keeps only 200",
        ),
    ],
)
def test_load_config_refuses_what_only_the_strategy_class_can_judge(
    tmp_path: Path, pairs: Pairs, needle: str
) -> None:
    path = write_yaml(tmp_path, raw_config(edit(*pairs)))
    with pytest.raises(ConfigError) as excinfo:
        load_config(path)
    assert needle in str(excinfo.value) and str(path) in str(excinfo.value)
    plan = plan_reload(make_config(), path)
    assert plan.config is None and needle in plan.error and not plan.applicable


def test_every_strategy_problem_is_reported_at_once(tmp_path: Path) -> None:
    path = write_yaml(
        tmp_path,
        raw_config(
            edit(("strategies.0.params", {"bogus": 1}), ("strategies.1.params", {"max_hold_bars": 600}))
        ),
    )
    with pytest.raises(ConfigError) as excinfo:
        load_config(path)
    assert "strategy trend" in str(excinfo.value) and "strategy meanrev" in str(excinfo.value)


@pytest.mark.parametrize("regime", ["CHOP_NO_TRADE", "NEWS_BLACKOUT", "UNKNOWN"])
def test_a_strategy_cannot_be_allowed_into_a_regime_that_means_do_not_trade(regime: str) -> None:
    message = config_error(edit(("strategies.0.allowed_regimes", ["TREND_HIGH_VOL", regime])))
    assert regime in message and "nothing may be opened" in message


@pytest.mark.parametrize("spelling", ["on", "yes", "true", "True"])
def test_a_bare_yes_for_the_kill_switch_names_the_two_choices(tmp_path: Path, spelling: str) -> None:
    with pytest.raises(ConfigError, match="'halt' or 'flatten'"):
        load_config(kill_switch_file(tmp_path, spelling))


@pytest.mark.parametrize("spelling", ["off", "no", "false", "'off'"])
def test_every_yaml_spelling_of_no_leaves_the_kill_switch_off(tmp_path: Path, spelling: str) -> None:
    assert load_config(kill_switch_file(tmp_path, spelling)).risk.kill_switch == "off"


def test_a_byte_order_mark_is_not_part_of_the_file(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_bytes(b"\xef\xbb\xbf" + yaml.safe_dump(base_config_dict(), sort_keys=False).encode())
    assert config_hash(load_config(path)) == config_hash(make_config())


def test_a_repeated_key_is_refused_at_any_depth(tmp_path: Path) -> None:
    text = yaml.safe_dump(base_config_dict(), sort_keys=False)
    text += "risk:\n  sizing:\n    risk_per_trade_pct: 0.25\n    risk_per_trade_pct: 2.0\n"
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match="'risk_per_trade_pct' a second time"):
        load_config(path)


def test_yaml_merge_keys_still_work(tmp_path: Path) -> None:
    """Anchors and ``<<`` merges are how a long instrument list stays readable."""
    raw = base_config_dict()
    raw.pop("instruments")
    text = yaml.safe_dump(raw, sort_keys=False)
    text += (
        "instruments:\n"
        "  - &major {symbol: EUR_USD, pip_size: '0.0001', price_precision: 5, group: usd_majors}\n"
        "  - {<<: *major, symbol: GBP_USD}\n"
        "  - {symbol: USD_JPY, pip_size: '0.01', price_precision: 3, group: jpy}\n"
    )
    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    cfg = load_config(path)
    assert [i.symbol for i in cfg.instruments] == ["EUR_USD", "GBP_USD", "USD_JPY"]
    assert cfg.instrument_config("GBP_USD").group == "usd_majors"
