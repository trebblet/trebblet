"""Venue wiring: turns a book's ``venue:`` config into a broker adapter."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from decimal import Decimal

from tradesys.config.schema import AppConfig, BookConfig, OandaVenueConfig, PaperVenueConfig
from tradesys.core.clock import Clock
from tradesys.core.errors import ConfigError
from tradesys.core.instruments import FxRates, Instrument
from tradesys.data.sessions import TradingCalendar
from tradesys.execution.broker.base import BrokerAdapter
from tradesys.execution.broker.paper import PaperBroker

#: Must be set to this exact value before an adapter will talk to a real-money account.
LIVE_ACK_ENV = "TRADESYS_ALLOW_LIVE_TRADING"
LIVE_ACK_VALUE = "I_ACCEPT_THE_RISK"


@dataclass(frozen=True, slots=True)
class VenueContext:
    """Shared components an adapter may need."""

    config: AppConfig
    instruments: Mapping[str, Instrument]
    fx: FxRates
    clock: Clock
    calendar: TradingCalendar
    env: Mapping[str, str]


AdapterFactory = Callable[[str, BookConfig, VenueContext], BrokerAdapter]


def simulated_adapter(
    book: str, ctx: VenueContext, starting_cash: Decimal, max_fill_qty_per_tick: Decimal | None = None
) -> PaperBroker:
    return PaperBroker(
        name=f"sim-{book}",
        account_ccy=ctx.config.system.account_currency,
        instruments=ctx.instruments,
        costs={i.symbol: i.sim for i in ctx.config.instruments},
        fx=ctx.fx,
        clock=ctx.clock,
        calendar=ctx.calendar,
        starting_cash=starting_cash,
        max_fill_qty_per_tick=max_fill_qty_per_tick,
    )


def require_env(env: Mapping[str, str], name: str, what: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise ConfigError(f"environment variable {name} ({what}) is not set")
    return value


def default_adapter_factory(book: str, book_cfg: BookConfig, ctx: VenueContext) -> BrokerAdapter:
    """The adapter the config asks for."""
    venue = book_cfg.venue
    if isinstance(venue, PaperVenueConfig):
        return simulated_adapter(book, ctx, venue.starting_cash, venue.max_fill_qty_per_tick)
    if isinstance(venue, OandaVenueConfig):
        from tradesys.execution.broker.oanda import OandaAdapter

        if venue.environment == "live" and ctx.env.get(LIVE_ACK_ENV, "") != LIVE_ACK_VALUE:
            raise ConfigError(
                f"book {book} points at a real-money OANDA account; set {LIVE_ACK_ENV}={LIVE_ACK_VALUE} "
                "to confirm that this is intended"
            )
        return OandaAdapter(
            name=f"oanda-{venue.environment}-{book}",
            environment=venue.environment,
            account_id=require_env(ctx.env, venue.account_id_env, "OANDA account id"),
            token=require_env(ctx.env, venue.token_env, "OANDA API token"),
            instruments=ctx.instruments,
            prefix=ctx.config.system.client_id_prefix,
            clock=ctx.clock,
            request_timeout_s=ctx.config.execution.request_timeout_s,
            account_currency=ctx.config.system.account_currency,
        )
    raise ConfigError(f"book {book}: unsupported venue {venue!r}")


def backtest_adapter_factory(book: str, book_cfg: BookConfig, ctx: VenueContext) -> BrokerAdapter:
    """Backtests and replays never touch a real venue, whatever the config says."""
    venue = book_cfg.venue
    max_fill = venue.max_fill_qty_per_tick if isinstance(venue, PaperVenueConfig) else None
    return simulated_adapter(book, ctx, ctx.config.backtest.starting_cash, max_fill)


def check_distinct_accounts(config: AppConfig, env: Mapping[str, str]) -> None:
    """Two books on one venue account would reconcile against each other's positions."""
    seen: dict[tuple[str, str], str] = {}
    for mode in config.active_modes():
        book_cfg = config.books.get(mode)
        if book_cfg is None or not isinstance(book_cfg.venue, OandaVenueConfig):
            continue
        venue = book_cfg.venue
        account = env.get(venue.account_id_env, "").strip() or f"${venue.account_id_env}"
        key = (venue.environment, account)
        if key in seen:
            raise ConfigError(
                f"books {seen[key]} and {mode.value} use the same OANDA account; every book needs its own "
                "account (use a sub-account) so that reconciliation can tell their positions apart"
            )
        seen[key] = mode.value
