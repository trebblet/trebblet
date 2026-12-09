"""Reconciliation: prove, on a timer, that the books match the venue.

Each pass:

1. replays venue activity we may have missed (fills, financing, venue cancels);
2. compares net positions per symbol;
3. compares working orders;
4. re-asserts the protection invariants (every position has its stop);
5. compares account value.

Differences are settled in the direction that *reduces* exposure, never the one
that adds it:

* the books claim more than the venue holds  -> the books are cut back;
* the venue holds more than the books claim  -> the excess is adopted as an
  orphan position, which (having no stop plan) the order manager closes;
* a working order of ours that we consider finished -> cancelled at the venue;
* an order we believe is working but the venue does not list -> looked up and
  its true state adopted (the protection sync then replaces a lost stop).

Anything that cannot be explained keeps new entries halted until a run of clean
passes, or - under the ``halt_only`` policies - until an operator steps in.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any

from tradesys.config.schema import ReconciliationConfig
from tradesys.core import ids
from tradesys.core.clock import Clock
from tradesys.core.decimal_util import ZERO, sign
from tradesys.core.errors import BrokerError
from tradesys.core.instruments import Instrument
from tradesys.core.types import HaltClear, HaltLevel, HaltScope, Severity
from tradesys.data.market_state import MarketState
from tradesys.execution.broker.base import AccountSnapshot, BrokerOrder, BrokerPosition
from tradesys.execution.gateway import BrokerGateway
from tradesys.execution.oms import ORPHAN_STRATEGY, JournalLike, OmsListener, OrderManager
from tradesys.portfolio.ledger import Ledger
from tradesys.risk.halts import HaltRegistry


def recon_key(book: str) -> str:
    return f"recon:{book}"


def recon_manual_key(book: str) -> str:
    return f"recon_manual:{book}"


def recon_unreachable_key(book: str) -> str:
    return f"recon_unreachable:{book}"


@dataclass(frozen=True, slots=True)
class Finding:
    code: str
    severity: Severity
    message: str
    action: str
    symbol: str = ""


@dataclass(frozen=True, slots=True)
class ReconcileReport:
    book: str
    ts: datetime
    reachable: bool
    findings: tuple[Finding, ...] = ()

    @property
    def clean(self) -> bool:
        return self.reachable and not any(f.severity >= Severity.WARNING for f in self.findings)


class Reconciler:
    def __init__(
        self,
        *,
        book: str,
        prefix: str,
        cfg: ReconciliationConfig,
        gateway: BrokerGateway,
        oms: OrderManager,
        ledger: Ledger,
        instruments: Mapping[str, Instrument],
        market: MarketState,
        journal: JournalLike,
        clock: Clock,
        halts: HaltRegistry,
        listener: OmsListener,
    ) -> None:
        self.book = book
        self._prefix = prefix
        self._cfg = cfg
        self._gateway = gateway
        self._oms = oms
        self._ledger = ledger
        self._instruments = instruments
        self._market = market
        self._journal = journal
        self._clock = clock
        self._halts = halts
        self._listener = listener
        self._failures = 0
        self._clean_streak = 0
        self._cash_strikes = 0
        self._foreign_seen: set[str] = set()
        self.last_report: ReconcileReport | None = None
        self.passes = 0

    def update_config(self, cfg: ReconciliationConfig) -> None:
        self._cfg = cfg

    # ------------------------------------------------------------------

    async def run(self) -> ReconcileReport:
        now = self._clock.now()
        self.passes += 1
        try:
            findings = await self._pass()
        except BrokerError as exc:
            self._failures += 1
            if self._failures >= self._cfg.max_consecutive_failures and self._halts.set(
                recon_unreachable_key(self.book),
                HaltLevel.HALT_NEW_ENTRIES,
                HaltScope.BOOK,
                self.book,
                f"venue unreachable for {self._failures} consecutive reconciliation passes: {exc}",
                HaltClear.CONDITION,
                source="reconciler",
            ):
                self._listener.on_incident(
                    Severity.ERROR,
                    "RECONCILIATION_UNREACHABLE",
                    f"book {self.book}: cannot reach the venue to reconcile ({exc}); new entries halted",
                    {"book": self.book},
                )
            self._clean_streak = 0
            report = ReconcileReport(self.book, now, reachable=False)
            self.last_report = report
            return report

        self._failures = 0
        self._halts.clear(recon_unreachable_key(self.book))
        report = ReconcileReport(self.book, now, reachable=True, findings=tuple(findings))
        self._settle(report)
        self.last_report = report
        return report

    def _settle(self, report: ReconcileReport) -> None:
        """Journal, alert and maintain the reconciliation halt."""
        if report.findings:
            self._journal.append("RECONCILIATION", {"book": self.book, "findings": list(report.findings)})
        for finding in report.findings:
            if finding.severity >= Severity.WARNING:
                self._listener.on_incident(
                    finding.severity,
                    finding.code,
                    f"book {self.book}: {finding.message} [{finding.action}]",
                    {"book": self.book, "symbol": finding.symbol},
                )
        if report.clean:
            self._clean_streak += 1
            if self._clean_streak >= self._cfg.clean_passes_to_clear and self._halts.clear(
                recon_key(self.book)
            ):
                self._journal.append("RECONCILIATION", {"book": self.book, "cleared": True})
            return
        self._clean_streak = 0
        worst = max(f.severity for f in report.findings)
        if worst >= Severity.ERROR:
            self._halts.set(
                recon_key(self.book),
                HaltLevel.HALT_NEW_ENTRIES,
                HaltScope.BOOK,
                self.book,
                "books and venue disagreed: "
                + "; ".join(f.code for f in report.findings if f.severity >= Severity.ERROR),
                HaltClear.CONDITION,
                source="reconciler",
            )

    def _manual_halt(self, reason: str) -> None:
        self._halts.set(
            recon_manual_key(self.book),
            HaltLevel.EMERGENCY_HALT,
            HaltScope.BOOK,
            self.book,
            reason,
            HaltClear.MANUAL,
            source="reconciler",
        )

    # ------------------------------------------------------------------

    async def _pass(self) -> list[Finding]:
        findings: list[Finding] = []
        await self._oms.poll_activity()
        venue = await self._venue_positions()
        diffs = self._position_diffs(venue)
        if diffs:
            # A fill can land between the activity poll and the snapshot: look twice before acting.
            await self._oms.poll_activity()
            venue = await self._venue_positions()
            diffs = self._position_diffs(venue)
        for symbol, internal, at_venue in diffs:
            findings.extend(self._fix_position(symbol, internal, at_venue, venue.get(symbol)))
        if diffs:
            await self._oms.sync_all()  # resize stops, close adopted orphans
        findings.extend(await self._check_orders())
        await self._oms.sync_all()
        findings.extend(self._check_cash(await self._gateway.account(), venue))
        return findings

    async def _venue_positions(self) -> dict[str, BrokerPosition]:
        return {p.symbol: p for p in await self._gateway.positions() if p.qty != ZERO}

    def _position_diffs(self, venue: Mapping[str, BrokerPosition]) -> list[tuple[str, Decimal, Decimal]]:
        symbols = set(venue) | set(self._ledger.symbols_held())
        diffs: list[tuple[str, Decimal, Decimal]] = []
        for symbol in sorted(symbols):
            internal = self._ledger.net_qty(symbol)
            at_venue = venue[symbol].qty if symbol in venue else ZERO
            if abs(at_venue - internal) > self._cfg.position_tolerance:
                diffs.append((symbol, internal, at_venue))
        return diffs

    def _reference_price(self, symbol: str, seen: BrokerPosition | None) -> Decimal:
        inst = self._instruments.get(symbol)
        mid = self._market.mid(symbol)
        if inst is not None and mid is not None:
            return inst.price(mid)
        if seen is not None and seen.avg_price is not None:
            return seen.avg_price
        return ZERO

    def _fix_position(
        self, symbol: str, internal: Decimal, at_venue: Decimal, seen: BrokerPosition | None
    ) -> list[Finding]:
        describe = f"{symbol}: books {internal}, venue {at_venue}"
        if symbol not in self._instruments:
            self._manual_halt(f"venue holds a position in {symbol}, which is not a configured instrument")
            return [Finding("UNKNOWN_INSTRUMENT_POSITION", Severity.CRITICAL, describe, "halted", symbol)]
        if self._cfg.mismatch_policy == "halt_only":
            self._manual_halt(f"position mismatch ({describe}) and policy is halt_only")
            return [Finding("POSITION_MISMATCH", Severity.CRITICAL, describe, "halted", symbol)]

        findings: list[Finding] = []
        opposite = internal != ZERO and at_venue != ZERO and sign(internal) != sign(at_venue)
        target = ZERO if opposite else at_venue
        if abs(internal) > abs(target) or opposite:
            # The books overstate what exists.  Cut them back to the venue's figure.
            self._shrink_books(symbol, internal, target)
            findings.append(
                Finding(
                    "PHANTOM_POSITION",
                    Severity.ERROR,
                    f"{describe}: books cut back to {target}",
                    "books adjusted",
                    symbol,
                )
            )
            internal = target
        excess = at_venue - internal
        if excess != ZERO:
            if self._cfg.unknown_position_policy == "halt":
                self._manual_halt(f"venue holds {excess} {symbol} that no strategy owns and policy is halt")
                findings.append(
                    Finding(
                        "UNKNOWN_POSITION",
                        Severity.CRITICAL,
                        f"{describe}: {excess} unowned",
                        "halted",
                        symbol,
                    )
                )
            else:
                self._oms.adopt_orphan(
                    symbol, excess, self._reference_price(symbol, seen), "unowned venue exposure"
                )
                findings.append(
                    Finding(
                        "UNKNOWN_POSITION",
                        Severity.ERROR,
                        f"{describe}: {excess} unowned, adopted to be closed",
                        "closing",
                        symbol,
                    )
                )
        if opposite:
            self._manual_halt(f"books and venue held opposite positions in {symbol} ({describe})")
        return findings

    def _shrink_books(self, symbol: str, internal: Decimal, target: Decimal) -> None:
        """Reduce strategy positions in ``symbol`` until they sum to ``target``."""
        direction = sign(internal)
        excess = abs(internal) - abs(target)
        holders = sorted(
            (p for p in self._ledger.open_positions() if p.symbol == symbol and sign(p.qty) == direction),
            # Orphans first, then the largest holder: the least-understood exposure goes first.
            key=lambda p: (p.strategy_id != ORPHAN_STRATEGY, -abs(p.qty), p.strategy_id),
        )
        for pos in holders:
            if excess <= ZERO:
                break
            cut = min(abs(pos.qty), excess)
            self._oms.force_position(
                pos.strategy_id, symbol, pos.qty - cut * direction, "venue holds less than the books claimed"
            )
            excess -= cut

    async def _check_orders(self) -> list[Finding]:
        findings: list[Finding] = []
        listed = await self._gateway.open_orders()
        internal = {o.order_id: o for o in self._oms.open_orders()}
        ours: dict[str, BrokerOrder] = {}
        for seen in listed:
            cid = seen.client_order_id
            if cid and ids.is_own_order_id(self._prefix, cid):
                ours[cid] = seen
                if cid not in internal:
                    cancelled = await self._gateway.cancel_order(cid, seen.broker_order_id)
                    findings.append(
                        Finding(
                            "ORPHAN_ORDER",
                            Severity.WARNING,
                            f"order {cid} ({seen.side.value} {seen.qty} {seen.symbol}) is live at the venue "
                            "but finished in the books",
                            "cancelled" if cancelled else "cancel refused",
                            seen.symbol,
                        )
                    )
                continue
            findings.extend(await self._foreign_order(seen))
        for oid, order in internal.items():
            if order.is_working and oid not in ours:
                seen_now = await self._gateway.get_order(oid)
                self._oms.adopt_venue_state(oid, seen_now)
                state = "unknown to the venue" if seen_now is None else seen_now.state.value
                if not order.status.is_working:  # adopt_venue_state may have closed it
                    findings.append(
                        Finding(
                            "MISSING_ORDER",
                            Severity.WARNING,
                            f"order {oid} ({order.role.value} {order.symbol}) was working in the books but is {state}",
                            "state adopted",
                            order.symbol,
                        )
                    )
        return findings

    async def _foreign_order(self, seen: BrokerOrder) -> list[Finding]:
        policy = self._cfg.foreign_orders
        if policy == "ignore":
            return []
        label = seen.client_order_id or seen.broker_order_id
        message = f"order {label} ({seen.side.value} {seen.qty} {seen.symbol}) was not placed by this system"
        if policy == "cancel":
            cancelled = await self._gateway.cancel_order(seen.client_order_id or "", seen.broker_order_id)
            return [
                Finding(
                    "FOREIGN_ORDER",
                    Severity.WARNING,
                    message,
                    "cancelled" if cancelled else "cancel refused",
                    seen.symbol,
                )
            ]
        if seen.broker_order_id in self._foreign_seen:
            return []  # already reported; do not repeat every pass
        self._foreign_seen.add(seen.broker_order_id)
        return [Finding("FOREIGN_ORDER", Severity.WARNING, message, "reported", seen.symbol)]

    def _check_cash(self, account: AccountSnapshot, venue: Mapping[str, BrokerPosition]) -> list[Finding]:
        """Compare account value.

        Net asset value is compared rather than the cash balance: a netting venue
        and per-strategy books attribute realised PnL differently while positions
        are open, but they must agree on the total.  The books are only *healed*
        when everything is flat, where the comparison is exact.
        """
        ledger_equity = self._ledger.equity()
        diff = account.equity - ledger_equity
        base = max(abs(float(ledger_equity)), 1.0)
        heal_limit = max(self._cfg.cash_auto_heal_abs, base * self._cfg.cash_auto_heal_pct / 100.0)
        halt_limit = base * self._cfg.cash_halt_pct / 100.0
        magnitude = abs(float(diff))
        flat = not venue and not self._ledger.open_positions()
        if magnitude > halt_limit:
            self._cash_strikes += 1
            if self._cash_strikes < 2:
                return []  # one more look: marks may be a tick apart
            self._manual_halt(
                f"account value differs from the books by {diff:.2f} {account.currency} (limit {halt_limit:.2f})"
            )
            return [
                Finding(
                    "CASH_MISMATCH",
                    Severity.CRITICAL,
                    f"venue equity {account.equity} vs books {ledger_equity} (difference {diff:.2f})",
                    "halted",
                )
            ]
        self._cash_strikes = 0
        if flat and diff != ZERO and magnitude >= 0.005:
            amount = diff.quantize(Decimal("0.0001"))
            self._oms.adjust_cash(amount, "reconciliation: align with venue balance while flat")
            small = magnitude <= heal_limit
            return [
                Finding(
                    "CASH_DRIFT",
                    Severity.INFO if small else Severity.WARNING,
                    f"books differed from the venue balance by {amount} {account.currency} while flat",
                    "healed",
                )
            ]
        return []

    def status(self) -> dict[str, Any]:
        report = self.last_report
        return {
            "passes": self.passes,
            "consecutive_failures": self._failures,
            "clean_streak": self._clean_streak,
            "last": None
            if report is None
            else {
                "ts": report.ts,
                "reachable": report.reachable,
                "clean": report.clean,
                "findings": [f.code for f in report.findings],
            },
        }
