"""Out-of-band damage control.

Everything here works with the engine dead: it needs only the configuration, the
credentials and the venue.  It is what the watchdog runs when recovery has
failed, and what ``tradesys emergency`` runs when a human decides so.

Order of business:

1. Drop the kill file, so that nothing that starts later takes new risk.
2. Cancel every resting *entry* order this system placed (identified by the
   client-id prefix and role letter - nobody else's orders are touched).
3. With ``flatten``: close every open position with reduce-only market orders,
   then cancel the protective orders left behind.  Without it, positions stay
   open *and stay protected by their stops*, which are deliberately not touched.

Every step re-reads the venue before acting, so running it twice is harmless.

It covers every book that is configured on a real venue, also one whose
strategies are all switched off at the moment: what such a book left at the
venue is still this system's to secure.  And because all of it only ever
reduces risk, it does not ask for the acknowledgement that guards a real-money
account against being traded by accident.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field

from tradesys.config.schema import AppConfig
from tradesys.core.clock import Clock, SystemClock
from tradesys.core.errors import BrokerError, TradesysError
from tradesys.core.ids import is_own_order_id, order_id, role_of_order_id
from tradesys.core.instruments import FxRates
from tradesys.core.timeutil import iso
from tradesys.core.types import OrderRole, OrderType, Side, TimeInForce
from tradesys.data.sessions import NewsCalendar, TradingCalendar
from tradesys.engine.venues import (
    LIVE_ACK_ENV,
    LIVE_ACK_VALUE,
    AdapterFactory,
    VenueContext,
    default_adapter_factory,
)
from tradesys.execution.broker.base import BrokerAdapter, BrokerOrderState, OrderRequest
from tradesys.ops.process import KILL_FILE, write_kill_file

log = logging.getLogger("tradesys.emergency")

Sleep = Callable[[float], Awaitable[None]]


@dataclass(slots=True)
class EmergencyReport:
    book: str
    venue: str
    cancelled: list[str] = field(default_factory=list)
    closed: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors

    def text(self) -> str:
        parts = [f"{self.book} ({self.venue}): cancelled {len(self.cancelled)} orders"]
        if self.closed:
            parts.append(f"closed {', '.join(self.closed)}")
        if self.errors:
            parts.append("ERRORS: " + "; ".join(self.errors))
        return ", ".join(parts)


def _note(report: EmergencyReport, error: str) -> None:
    if error not in report.errors:
        report.errors.append(error)


async def _cancel_own_orders(
    adapter: BrokerAdapter, prefix: str, report: EmergencyReport, *, entries_only: bool
) -> None:
    """Cancel this system's resting orders one by one.

    An order that cannot be cancelled is reported and the others are still cancelled:
    one stuck order must not leave the rest of the account unsecured.
    """
    for order in await adapter.open_orders():
        cid = order.client_order_id
        if cid is None or not is_own_order_id(prefix, cid):
            continue
        if entries_only and role_of_order_id(cid) is not OrderRole.ENTRY:
            continue
        try:
            done = await adapter.cancel_order(cid, order.broker_order_id)
        except BrokerError as exc:
            _note(report, f"cancel {cid}: {type(exc).__name__}: {exc}")
            continue
        if done and cid not in report.cancelled:
            report.cancelled.append(cid)


async def _close_positions(
    adapter: BrokerAdapter, prefix: str, clock: Clock, report: EmergencyReport, attempt: int
) -> None:
    """Close every open position with a reduce-only market order, each on its own."""
    for position in await adapter.positions():
        request = OrderRequest(
            client_order_id=order_id(
                prefix,
                OrderRole.FLATTEN,
                f"emergency:{position.symbol}:{iso(clock.now())}:{attempt}",
            ),
            symbol=position.symbol,
            side=Side.SELL if position.qty > 0 else Side.BUY,
            qty=abs(position.qty),
            order_type=OrderType.MARKET,
            tif=TimeInForce.FOK,
            reduce_only=True,
            tag="emergency",
        )
        try:
            result = await adapter.submit_order(request)
        except BrokerError as exc:
            # Includes "outcome unknown": the next pass re-reads the position first.
            _note(report, f"{position.symbol}: {type(exc).__name__}: {exc}")
            continue
        if (result.state is BrokerOrderState.FILLED or result.fills) and position.symbol not in report.closed:
            report.closed.append(position.symbol)


async def secure_venue(
    adapter: BrokerAdapter,
    prefix: str,
    clock: Clock,
    *,
    book: str,
    flatten: bool,
    attempts: int = 3,
    sleep: Sleep = asyncio.sleep,
) -> EmergencyReport:
    """Cancel our entry orders and optionally close everything on one venue account.

    Every step stands alone.  A venue error in one of them is reported, and the steps
    after it still run: failing to cancel an order is no reason to leave a position open.
    """
    report = EmergencyReport(book, adapter.name)
    for attempt in range(attempts):
        report.errors = []
        try:
            await _cancel_own_orders(adapter, prefix, report, entries_only=True)
        except BrokerError as exc:
            _note(report, f"resting orders: {type(exc).__name__}: {exc}")
        if flatten:
            try:
                await _close_positions(adapter, prefix, clock, report, attempt)
                remaining = await adapter.positions()
            except BrokerError as exc:
                _note(report, f"positions: {type(exc).__name__}: {exc}")
            else:
                if remaining:
                    _note(report, "still open: " + ", ".join(f"{p.symbol} {p.qty}" for p in remaining))
                else:
                    # Flat: the protective orders guard nothing now and must not linger.
                    try:
                        await _cancel_own_orders(adapter, prefix, report, entries_only=False)
                    except BrokerError as exc:
                        _note(report, f"resting orders: {type(exc).__name__}: {exc}")
        if report.ok:
            break
        if attempt + 1 < attempts:
            await sleep(min(2.0 * (attempt + 1), 10.0))
    return report


async def run_emergency(
    config: AppConfig,
    *,
    flatten: bool,
    reason: str,
    env: Mapping[str, str],
    adapter_factory: AdapterFactory = default_adapter_factory,
    clock: Clock | None = None,
    sleep: Sleep = asyncio.sleep,
    kill_file: bool = True,
) -> list[EmergencyReport]:
    """Engage the persistent kill switch, then secure every real venue account.

    ``kill_file=False`` leaves the kill switch as it is.  That is for tidying up at the
    venue while no engine runs (a resting entry has nobody to protect what it opens)
    without turning the next start into a halted one.
    """
    clock = clock or SystemClock()
    if kill_file:
        try:
            write_kill_file(config.system.data_dir / KILL_FILE, reason, flatten=flatten)
        except OSError as exc:  # a full or read-only disk must not stop us reaching the venue
            log.error("could not write the kill file: %s", exc)
    instruments = config.instrument_map()
    ctx = VenueContext(
        config,
        instruments,
        FxRates(config.system.account_currency, instruments, config.system.static_fx_rates),
        clock,
        TradingCalendar(config.sessions, config.system.rollover, NewsCalendar.empty()),
        # Cancelling entries and closing positions reduces risk.  The acknowledgement exists
        # to stop real money being put at risk by accident, and must not stand in the way.
        {**env, LIVE_ACK_ENV: LIVE_ACK_VALUE},
    )
    in_use = set(config.active_modes())
    reports: list[EmergencyReport] = []
    # Books on the simulator hold no real exposure: for them the kill file is enough.
    for mode, book_cfg in config.books.on_real_venues():
        report = EmergencyReport(mode.value, book_cfg.venue.type)
        try:
            adapter = adapter_factory(mode.value, book_cfg, ctx)
        except TradesysError as exc:
            if mode not in in_use:
                # No strategy trades it and it cannot be opened from here (typically: no
                # credentials on this machine).  Nothing says this system ever used it.
                log.info(
                    "emergency: book %s is not in use and cannot be opened (%s): skipped", mode.value, exc
                )
                continue
            report.errors.append(f"cannot reach the venue: {type(exc).__name__}: {exc}")
            reports.append(report)
            continue
        try:
            await adapter.connect()
        except (TradesysError, OSError) as exc:
            report.errors.append(f"cannot reach the venue: {type(exc).__name__}: {exc}")
            reports.append(report)
            with contextlib.suppress(Exception):
                await adapter.close()
            continue
        try:
            report = await secure_venue(
                adapter,
                config.system.client_id_prefix,
                clock,
                book=mode.value,
                flatten=flatten,
                sleep=sleep,
            )
        finally:
            await adapter.close()
        reports.append(report)
        log.warning("emergency: %s", report.text())
    return reports
