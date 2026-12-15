"""Operations layer: watchdog, emergency procedure, alerting, logging, process files, promotion gates.

Every test states the operational rule it checks.  Time does not pass for real:
the watchdog runs on a :class:`SimClock`, its back-off sleeps are recorded instead
of slept, and the engine it supervises is a scripted stand-in process.
"""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import shutil
import signal
import smtplib
import subprocess
import sys
import threading
import warnings
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import aiohttp
import pytest

from tests.helpers import T0
from tests.ops_helpers import (
    AsyncioProxy,
    Behaviour,
    CollectingSink,
    EngineLauncher,
    FakeEngine,
    FakeTelegram,
    FakeVenue,
    ModuleProxy,
    RecordingApi,
    SleepyClock,
    VirtualSleep,
    beat,
    build_config,
    exits,
    free_port,
    real_venue,
)
from tradesys.config.schema import AlertsConfig, AppConfig, EmailSinkConfig, GateConfig
from tradesys.core.clock import SimClock
from tradesys.core.errors import (
    BrokerAuthError,
    BrokerRejectError,
    ConfigError,
    TradesysError,
    TransientBrokerError,
    UnknownOrderOutcome,
    UnsupportedPlatform,
)
from tradesys.core.ids import is_own_order_id, order_id, role_of_order_id
from tradesys.core.instruments import FxRates
from tradesys.core.timeutil import parse_ts
from tradesys.core.types import ClosedTrade, OrderRole, OrderType, Severity, Side
from tradesys.data.sessions import NewsCalendar, TradingCalendar
from tradesys.engine.runner import EXIT_CONFIG, EXIT_FAULT, EXIT_LOCKED, EXIT_OK
from tradesys.engine.venues import VenueContext, default_adapter_factory
from tradesys.ops import alerts as alerts_module
from tradesys.ops import watchdog as watchdog_module
from tradesys.ops.alerts import (
    Alert,
    AlertDispatcher,
    CollectingNotifier,
    DiscordSink,
    EmailSink,
    LogSink,
    NullNotifier,
    TelegramSink,
    WebhookSink,
    build_sinks,
)
from tradesys.ops.emergency import EmergencyReport, run_emergency, secure_venue
from tradesys.ops.logging_setup import (
    CONTEXT_FIELDS,
    JsonFormatter,
    TextFormatter,
    log_context,
    setup_logging,
)
from tradesys.ops.process import (
    HEARTBEAT_FILE,
    KILL_FILE,
    LOCK_FILE,
    AlreadyRunning,
    ProcessLock,
    read_heartbeat,
    read_kill_file,
    write_atomic,
    write_heartbeat,
    write_kill_file,
)
from tradesys.ops.promotion import GateResult, evaluate_gate, next_gate, render_gate
from tradesys.ops.watchdog import Watchdog, rss_mb

MIB = 1_048_576

# ===========================================================================
# watchdog
# ===========================================================================


class EmergencyStub:
    """Stands in for the emergency procedure: records the call, returns or raises as told."""

    def __init__(self, outcome: list[EmergencyReport] | BaseException | None = None) -> None:
        self.outcome = outcome
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self, config: AppConfig, *, flatten: bool, reason: str, env: Any, kill_file: bool = True
    ) -> list[EmergencyReport]:
        self.calls.append(
            {"config": config, "flatten": flatten, "reason": reason, "env": env, "kill_file": kill_file}
        )
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return list(self.outcome or [])


class Supervision:
    """A watchdog wired to scripted engine processes, a virtual wall clock and a collecting alert sink."""

    def __init__(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        emergency: Any = "stub",
        dispatcher: Any = "real",
        config: Callable[[dict[str, Any]], None] | None = None,
        clock: SimClock | None = None,
        **settings: Any,
    ) -> None:
        self.clock = clock or SimClock(T0)
        self.data_dir = tmp_path / "var"
        self.config_path = tmp_path / "config.yaml"
        self.env = {"MARKER": "from-the-watchdog-environment"}

        def mutate(raw: dict[str, Any]) -> None:
            raw["system"]["data_dir"] = str(self.data_dir)
            # Real time is only spent waiting for a supervision interval to elapse: keep those tiny.
            raw["watchdog"] = {"check_interval_s": 0.002, "term_grace_s": 0.02, **settings}
            raw["alerts"] = {"dedup_window_s": 0.0, "max_per_minute": 10_000}

        self.config = build_config(config, mutate)
        self.sink = CollectingSink()
        if dispatcher == "real":
            dispatcher = AlertDispatcher(self.config.alerts, [self.sink], self.clock)
        self.emergency = EmergencyStub() if emergency == "stub" else emergency
        self.launcher = EngineLauncher()
        self.backoffs: list[float] = []
        self.during_backoff: Callable[[float], None] | None = None
        monkeypatch.setattr(
            watchdog_module,
            "asyncio",
            AsyncioProxy(create_subprocess_exec=self.launcher, sleep=self._sleep),
        )
        kwargs: dict[str, Any] = {} if self.emergency is None else {"emergency": self.emergency}
        self.watchdog = Watchdog(
            self.config, self.config_path, env=self.env, dispatcher=dispatcher, wall=self.clock, **kwargs
        )

    async def _sleep(self, seconds: float) -> None:
        self.backoffs.append(seconds)
        if self.during_backoff is not None:
            self.during_backoff(seconds)
        self.clock.advance(seconds)
        await asyncio.sleep(0)

    # -- scripting ----------------------------------------------------------

    def launches(self, *script: Behaviour) -> None:
        self.launcher.script.extend(script)

    def engine(
        self,
        *,
        step_s: float = 1.0,
        beats: int | None = None,
        exit_after: int | None = None,
        code: int = EXIT_FAULT,
        on_term: int | None = EXIT_OK,
        at: dict[int, Callable[[], None]] | None = None,
        **fields: Any,
    ) -> Behaviour:
        """An engine process that stays up.

        Each supervision interval ``step_s`` seconds pass and (for the first ``beats``
        intervals, or always) its core loop writes a heartbeat carrying ``fields``.
        It ends by itself with ``code`` at interval ``exit_after``; on SIGTERM it exits
        with ``on_term`` (``None``: it ignores the signal).  ``at`` runs extra actions at
        given intervals.
        """

        def behave(engine: FakeEngine) -> None:
            def poll(e: FakeEngine) -> None:
                self.clock.advance(step_s)
                if beats is None or e.polls <= beats:
                    beat(self.data_dir, self.clock, e, **fields)
                if at and e.polls in at:
                    at[e.polls]()
                if exit_after is not None and e.polls >= exit_after:
                    e.exit(code)

            engine.on_poll = poll
            if on_term is not None:
                engine.on_terminate = lambda e: e.exit(on_term)

        return behave

    # -- running and observing ---------------------------------------------

    async def run(self, *, install_signals: bool = False) -> int:
        return await asyncio.wait_for(self.watchdog.run(install_signals=install_signals), timeout=10.0)

    @property
    def engines(self) -> list[FakeEngine]:
        return self.launcher.engines

    def codes(self, min_severity: Severity = Severity.DEBUG) -> list[str]:
        return [alert.code for alert in self.sink.sent if alert.severity >= min_severity]

    def alert(self, code: str) -> Alert:
        found = [alert for alert in self.sink.sent if alert.code == code]
        assert len(found) == 1, f"expected exactly one {code} alert, got {self.codes()}"
        return found[0]


@pytest.fixture
def supervise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Callable[..., Supervision]:
    def make(**settings: Any) -> Supervision:
        return Supervision(tmp_path, monkeypatch, **settings)

    return make


def heartbeat_at(s: Supervision, pid: int, age_s: float, **engine_fields: Any) -> None:
    """Leave a heartbeat written ``age_s`` seconds ago by process ``pid``."""
    s.data_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "wall_ts": s.clock.now() - timedelta(seconds=age_s),
        "pid": pid,
        "engine": {"market_open": True, "feed_age_s": 0.5, "store_ok": True, **engine_fields},
    }
    write_heartbeat(s.data_dir / HEARTBEAT_FILE, payload)


# -- health verdicts --------------------------------------------------------


def test_a_fresh_heartbeat_written_by_the_supervised_process_means_healthy(supervise):
    s = supervise()
    heartbeat_at(s, pid=4242, age_s=1.0)
    assert s.watchdog.check(4242, uptime_s=500.0) is None


@pytest.mark.parametrize(("age_s", "stale"), [(29.5, False), (30.0, False), (30.5, True), (3600.0, True)])
def test_a_heartbeat_older_than_the_timeout_means_the_core_loop_is_stuck(supervise, age_s, stale):
    """heartbeat_timeout_s is the longest silence tolerated; anything older is a wedged engine."""
    s = supervise(heartbeat_timeout_s=30.0)
    heartbeat_at(s, pid=4242, age_s=age_s)
    verdict = s.watchdog.check(4242, uptime_s=500.0)
    if stale:
        assert verdict is not None and "heartbeat" in verdict
    else:
        assert verdict is None


@pytest.mark.parametrize(("uptime_s", "restart"), [(1.0, False), (120.0, False), (120.5, True)])
def test_a_missing_heartbeat_is_tolerated_only_during_the_startup_grace(supervise, uptime_s, restart):
    """An engine that is still restoring state has startup_grace_s to produce its first heartbeat."""
    s = supervise(startup_grace_s=120.0)
    verdict = s.watchdog.check(4242, uptime_s=uptime_s)
    assert (verdict is not None) is restart


def test_a_fresh_heartbeat_left_by_another_process_does_not_vouch_for_this_one(supervise):
    """The heartbeat must be written by this child: a file from an earlier engine proves nothing."""
    s = supervise(startup_grace_s=120.0)
    heartbeat_at(s, pid=1111, age_s=0.0)
    assert s.watchdog.check(4242, uptime_s=60.0) is None  # still within its start-up grace
    assert s.watchdog.check(4242, uptime_s=121.0) is not None


@pytest.mark.parametrize("content", ["", "{not json", "[1, 2, 3]", '"just a string"'])
def test_a_heartbeat_file_that_is_not_a_heartbeat_counts_as_none(supervise, content):
    s = supervise(startup_grace_s=120.0)
    s.data_dir.mkdir(parents=True)
    (s.data_dir / HEARTBEAT_FILE).write_text(content, encoding="utf-8")
    assert s.watchdog.check(4242, uptime_s=60.0) is None
    assert s.watchdog.check(4242, uptime_s=121.0) is not None


@pytest.mark.parametrize("wall_ts", [None, "", "yesterday", "2026-03-10T09:00:00", True])
def test_a_heartbeat_whose_time_cannot_be_read_is_not_trusted(supervise, wall_ts):
    """Liveness cannot be judged without a timestamp (a zone-less one included): restart."""
    s = supervise()
    s.data_dir.mkdir(parents=True)
    payload: dict[str, Any] = {"pid": 4242, "engine": {"store_ok": True}}
    if wall_ts is not None:
        payload["wall_ts"] = wall_ts
    write_heartbeat(s.data_dir / HEARTBEAT_FILE, payload)
    assert s.watchdog.check(4242, uptime_s=500.0) is not None


def test_a_state_store_that_stopped_answering_is_a_reason_to_restart(supervise):
    s = supervise()
    heartbeat_at(s, pid=4242, age_s=0.0, store_ok=False)
    verdict = s.watchdog.check(4242, uptime_s=500.0)
    assert verdict is not None and "store" in verdict
    heartbeat_at(s, pid=4242, age_s=0.0, store_ok=True)
    assert s.watchdog.check(4242, uptime_s=500.0) is None


@pytest.mark.parametrize(
    ("market_open", "feed_age_s", "restart"),
    [
        (True, 299.5, False),
        (True, 300.0, False),
        (True, 300.5, True),
        (False, 172_800.0, False),  # a weekend without quotes is not a fault
        (False, None, False),
        (True, None, False),
    ],
)
def test_market_data_silence_restarts_the_engine_only_while_the_market_is_open(
    supervise, market_open, feed_age_s, restart
):
    """feed_stale_restart_s: every feed stale for this long while the market is open restarts the engine."""
    s = supervise(feed_stale_restart_s=300.0)
    heartbeat_at(s, pid=4242, age_s=0.0, market_open=market_open, feed_age_s=feed_age_s)
    verdict = s.watchdog.check(4242, uptime_s=5000.0)
    if restart:
        assert verdict is not None and "market data" in verdict
    else:
        assert verdict is None


@pytest.mark.parametrize(("resident_mb", "restart"), [(1023.5, False), (1024.0, False), (1024.5, True)])
def test_memory_above_the_limit_is_a_reason_to_restart(supervise, monkeypatch, resident_mb, restart):
    s = supervise(max_rss_mb=1024)
    heartbeat_at(s, pid=4242, age_s=0.0)
    monkeypatch.setattr(watchdog_module, "rss_mb", lambda pid: resident_mb if pid == 4242 else None)
    verdict = s.watchdog.check(4242, uptime_s=500.0)
    if restart:
        assert verdict is not None and "memory" in verdict
    else:
        assert verdict is None


@pytest.mark.skipif(not Path("/proc/self/status").exists(), reason="needs Linux /proc")
def test_resident_memory_is_read_from_the_operating_system(supervise):
    """The limit is checked against what the kernel reports for the real process."""
    own = rss_mb(os.getpid())
    assert own is not None and 1.0 < own < 100_000.0
    tight = supervise(max_rss_mb=1)
    heartbeat_at(tight, pid=os.getpid(), age_s=0.0)
    verdict = tight.watchdog.check(os.getpid(), uptime_s=500.0)
    assert verdict is not None and "memory" in verdict


def test_memory_of_a_process_that_does_not_exist_is_unknown_not_zero():
    assert rss_mb(2**22 + 12345) is None


# -- restarts ---------------------------------------------------------------


async def test_an_engine_that_stops_cleanly_is_not_restarted(supervise):
    """Exit status 0 is an operator-requested stop: the watchdog follows it down."""
    s = supervise()
    s.launches(s.engine(exit_after=3, code=EXIT_OK))
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 1
    assert s.engines[0].signals == []
    assert s.codes() == []
    assert s.emergency.calls == []
    assert read_kill_file(s.data_dir / KILL_FILE) is None


async def test_the_engine_is_started_with_the_configuration_the_watchdog_was_given(supervise):
    s = supervise()
    s.launches(exits(EXIT_OK))
    await s.run()
    assert s.engines[0].command == (sys.executable, "-m", "tradesys", "run", "--config", str(s.config_path))


@pytest.mark.parametrize("status", [EXIT_FAULT, 1, -signal.SIGKILL, -signal.SIGSEGV])
async def test_a_crashed_engine_is_restarted_and_the_operator_is_told(supervise, status):
    s = supervise(restart_backoff_s=2.0)
    s.launches(exits(status), s.engine(exit_after=2, code=EXIT_OK))
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 2
    assert s.backoffs == [2.0]
    alert = s.alert("ENGINE_RESTART")
    assert alert.severity >= Severity.ERROR
    assert str(status) in alert.message
    assert s.emergency.calls == []


async def test_restart_delays_double_up_to_the_configured_ceiling(supervise):
    s = supervise(max_restarts=50, restart_backoff_s=2.0, restart_backoff_max_s=10.0)
    s.launches(*[exits(EXIT_FAULT)] * 6, exits(EXIT_OK))
    assert await s.run() == EXIT_OK
    assert s.backoffs == [2.0, 4.0, 8.0, 10.0, 10.0, 10.0]


async def test_the_delay_starts_small_again_after_the_engine_ran_well_for_a_while(supervise):
    """A crash long after the previous one is a new incident, not a continuation of the old one."""
    s = supervise(max_restarts=50, restart_backoff_s=2.0, restart_backoff_max_s=60.0, restart_window_s=900.0)
    s.launches(
        exits(EXIT_FAULT),
        exits(EXIT_FAULT),
        exits(EXIT_FAULT),
        s.engine(step_s=100.0, exit_after=10),  # healthy for 1000 s, then crashes
        exits(EXIT_FAULT),
        exits(EXIT_OK),
    )
    assert await s.run() == EXIT_OK
    assert s.backoffs == [2.0, 4.0, 8.0, 2.0, 4.0]


async def test_a_short_healthy_spell_does_not_reset_the_delay(supervise):
    s = supervise(max_restarts=50, restart_backoff_s=2.0, restart_backoff_max_s=60.0, restart_window_s=900.0)
    s.launches(exits(EXIT_FAULT), exits(EXIT_FAULT), s.engine(step_s=100.0, exit_after=8), exits(EXIT_OK))
    assert await s.run() == EXIT_OK
    assert s.backoffs == [2.0, 4.0, 8.0]


# -- the restart budget -----------------------------------------------------


@pytest.mark.parametrize("max_restarts", [0, 1, 3])
async def test_a_crash_looping_engine_is_restarted_at_most_max_restarts_times(supervise, max_restarts):
    """The watchdog must never restart-loop: after max_restarts within the window it gives up."""
    s = supervise(max_restarts=max_restarts, restart_window_s=900.0)
    s.launches(exits(EXIT_FAULT))  # every launch crashes at once
    assert await s.run() == EXIT_FAULT
    assert s.watchdog.spawned == max_restarts + 1
    assert len(s.backoffs) == max_restarts
    assert len(s.emergency.calls) == 1
    assert s.codes().count("ENGINE_RESTART") == max_restarts
    assert s.alert("RECOVERY_FAILED").severity == Severity.CRITICAL


async def test_failures_spread_wider_than_the_window_do_not_exhaust_the_budget(supervise):
    """Only failures within restart_window_s of each other count against max_restarts."""
    s = supervise(max_restarts=1, restart_window_s=100.0, restart_backoff_s=1.0)
    crash_after_200s = s.engine(step_s=50.0, exit_after=4)
    s.launches(crash_after_200s, crash_after_200s, crash_after_200s, exits(EXIT_OK))
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 4
    assert s.emergency.calls == []


async def test_failures_inside_the_window_do_exhaust_the_budget(supervise):
    s = supervise(max_restarts=1, restart_window_s=100.0, restart_backoff_s=1.0)
    s.launches(s.engine(step_s=10.0, exit_after=4))  # every engine crashes after 40 s
    assert await s.run() == EXIT_FAULT
    assert s.watchdog.spawned == 2
    assert len(s.emergency.calls) == 1


# -- when recovery fails ----------------------------------------------------


@pytest.mark.parametrize("flatten", [True, False])
async def test_giving_up_runs_the_emergency_procedure_as_configured(supervise, flatten):
    """flatten_on_recovery_failure decides whether positions are closed; orders are always dealt with."""
    s = supervise(max_restarts=0, flatten_on_recovery_failure=flatten)
    s.launches(exits(EXIT_FAULT))
    assert await s.run() == EXIT_FAULT
    (call,) = s.emergency.calls
    assert call["flatten"] is flatten
    assert call["kill_file"] is True
    assert call["config"] is s.config
    assert call["env"] == s.env
    assert "watchdog" in call["reason"]


async def test_giving_up_engages_the_persistent_kill_switch(supervise):
    """With the real procedure, a later manual start must find the kill file and stay halted."""
    s = supervise(max_restarts=0, flatten_on_recovery_failure=True, emergency=None)
    s.launches(exits(EXIT_FAULT))
    assert await s.run() == EXIT_FAULT
    flatten, reason = read_kill_file(s.data_dir / KILL_FILE)
    assert flatten is True
    assert "watchdog" in reason
    assert s.codes(Severity.CRITICAL) == ["RECOVERY_FAILED", "EMERGENCY_DONE"]


async def test_giving_up_without_flatten_leaves_a_halt_only_kill_file(supervise):
    s = supervise(max_restarts=0, flatten_on_recovery_failure=False, emergency=None)
    s.launches(exits(EXIT_FAULT))
    assert await s.run() == EXIT_FAULT
    flatten, _reason = read_kill_file(s.data_dir / KILL_FILE)
    assert flatten is False


async def test_the_outcome_of_the_emergency_procedure_is_reported(supervise):
    done = EmergencyReport("live", "oanda", cancelled=["ts-E-1"], closed=["EUR_USD"])
    s = supervise(max_restarts=0, emergency=EmergencyStub([done]))
    s.launches(exits(EXIT_FAULT))
    assert await s.run() == EXIT_FAULT
    alert = s.alert("EMERGENCY_DONE")
    assert alert.severity == Severity.CRITICAL
    assert "EUR_USD" in alert.message
    assert "MANUAL ACTION" not in alert.message


async def test_an_incomplete_emergency_procedure_asks_for_manual_action(supervise):
    stuck = EmergencyReport("live", "oanda", errors=["still open: EUR_USD 1000"])
    s = supervise(max_restarts=0, emergency=EmergencyStub([stuck]))
    s.launches(exits(EXIT_FAULT))
    assert await s.run() == EXIT_FAULT
    alert = s.alert("EMERGENCY_INCOMPLETE")
    assert alert.severity == Severity.CRITICAL
    assert "still open: EUR_USD 1000" in alert.message
    assert "MANUAL ACTION REQUIRED" in alert.message
    assert "EMERGENCY_DONE" not in s.codes()


async def test_a_failing_emergency_procedure_is_reported_and_does_not_crash_the_watchdog(supervise):
    s = supervise(max_restarts=0, emergency=EmergencyStub(RuntimeError("venue unreachable")))
    s.launches(exits(EXIT_FAULT))
    assert await s.run() == EXIT_FAULT
    alert = s.alert("EMERGENCY_FAILED")
    assert alert.severity == Severity.CRITICAL
    assert "venue unreachable" in alert.message
    assert "MANUAL ACTION REQUIRED" in alert.message
    assert s.watchdog.spawned == 1


async def test_after_giving_up_no_further_engine_is_started(supervise):
    s = supervise(max_restarts=2)
    s.launches(exits(EXIT_FAULT))
    await s.run()
    launched = len(s.engines)
    await asyncio.sleep(0.02)
    assert len(s.engines) == launched == 3


# -- exits that must not be answered with a restart --------------------------


async def test_an_engine_that_rejects_its_configuration_is_not_restarted(supervise):
    """Restarting cannot repair a configuration or credential error: stop and say so."""
    s = supervise(max_restarts=5)
    s.launches(exits(EXIT_CONFIG))
    assert await s.run() == EXIT_CONFIG
    assert s.watchdog.spawned == 1
    assert s.backoffs == []
    assert s.alert("ENGINE_REFUSED_TO_START").severity == Severity.CRITICAL
    assert s.emergency.calls == []


async def test_an_engine_that_refuses_to_start_on_a_real_venue_has_its_resting_entries_cancelled(supervise):
    """Nobody is coming back to manage them.  The kill switch is left alone: the corrected
    configuration starts normally."""
    s = supervise(max_restarts=5, config=real_venue)
    s.launches(exits(EXIT_CONFIG))
    assert await s.run() == EXIT_CONFIG
    (call,) = s.emergency.calls
    assert (call["flatten"], call["kill_file"]) == (False, False)
    assert s.codes() == ["ENGINE_REFUSED_TO_START", "ENTRIES_CANCELLED"]
    assert s.alert("ENTRIES_CANCELLED").severity == Severity.WARNING


async def test_entries_that_cannot_be_cancelled_after_a_refused_start_ask_for_manual_action(supervise):
    stuck = EmergencyReport("live", "oanda", errors=["cannot reach the venue: token revoked"])
    s = supervise(config=real_venue, emergency=EmergencyStub([stuck]))
    s.launches(exits(EXIT_CONFIG))
    assert await s.run() == EXIT_CONFIG  # still a configuration problem: do not restart, do not retry
    assert "MANUAL ACTION REQUIRED" in s.alert("EMERGENCY_INCOMPLETE").message


async def test_a_data_directory_held_by_another_engine_is_waited_for(supervise):
    """The previous engine may still be shutting down: waiting is not a failed restart."""
    s = supervise(max_restarts=0, startup_grace_s=120.0)
    s.launches(exits(EXIT_LOCKED), exits(EXIT_LOCKED), s.engine(exit_after=2, code=EXIT_OK))
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 3
    assert s.codes() == []
    assert s.emergency.calls == []
    assert len(s.backoffs) == 2 and all(delay >= 1.0 for delay in s.backoffs)


async def test_a_data_directory_that_stays_locked_ends_the_watchdog_with_a_critical_alert(supervise):
    """A second engine owns the directory: this watchdog cannot supervise it and must not fight it."""
    s = supervise(startup_grace_s=120.0, restart_backoff_s=2.0)
    s.launches(exits(EXIT_LOCKED))
    assert await s.run() == EXIT_LOCKED
    assert s.alert("ENGINE_ALREADY_RUNNING").severity == Severity.CRITICAL
    assert s.emergency.calls == []  # the other engine is trading: do not flatten under it
    assert 120.0 < sum(s.backoffs) <= 125.0  # gave up once the start-up grace had passed, not before
    assert read_kill_file(s.data_dir / KILL_FILE) is None


# -- unhealthy engines ------------------------------------------------------


async def test_an_engine_whose_core_loop_stops_is_terminated_and_restarted(supervise):
    """The process is alive but its heartbeat goes stale: SIGTERM it and start a fresh one."""
    s = supervise(heartbeat_timeout_s=30.0)
    s.launches(s.engine(step_s=10.0, beats=2, on_term=-signal.SIGTERM), s.engine(exit_after=2, code=EXIT_OK))
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 2
    hung = s.engines[0]
    assert hung.signals == ["TERM"]
    # heartbeats at 10 s and 20 s; the first check that finds it older than 30 s is at 60 s
    assert hung.polls == 6
    assert s.alert("ENGINE_UNHEALTHY").severity >= Severity.ERROR
    assert "heartbeat" in s.alert("ENGINE_UNHEALTHY").message
    assert len(s.backoffs) == 1


async def test_an_engine_that_ignores_sigterm_is_killed(supervise):
    """term_grace_s after SIGTERM a hung process gets SIGKILL: it must not survive next to its successor."""
    s = supervise(heartbeat_timeout_s=30.0)
    s.launches(s.engine(step_s=20.0, beats=1, on_term=None), s.engine(exit_after=2, code=EXIT_OK))
    assert await s.run() == EXIT_OK
    assert s.engines[0].signals == ["TERM", "KILL"]
    assert s.engines[0].returncode == -signal.SIGKILL
    assert s.watchdog.spawned == 2


async def test_an_engine_that_never_produces_a_heartbeat_is_restarted_after_the_startup_grace(supervise):
    s = supervise(startup_grace_s=120.0)
    s.launches(s.engine(step_s=25.0, beats=0, on_term=-signal.SIGTERM), s.engine(exit_after=2, code=EXIT_OK))
    assert await s.run() == EXIT_OK
    stuck = s.engines[0]
    assert stuck.signals == ["TERM"]
    assert stuck.polls == 5  # checks at 25..100 s are within the grace; the one at 125 s is not
    assert "no heartbeat" in s.alert("ENGINE_UNHEALTHY").message


async def test_a_healthy_engine_is_left_alone(supervise):
    s = supervise(heartbeat_timeout_s=30.0, feed_stale_restart_s=300.0)
    s.launches(s.engine(step_s=20.0, exit_after=40, code=EXIT_OK, feed_age_s=1.5))
    assert await s.run() == EXIT_OK
    assert s.engines[0].signals == []
    assert s.engines[0].polls == 40
    assert s.codes() == []


@pytest.mark.parametrize(
    "symptom",
    [{"feed_age_s": 900.0}, {"store_ok": False}],
    ids=["stale-feed", "store-not-answering"],
)
async def test_an_unhealthy_engine_that_shuts_down_cleanly_on_sigterm_is_still_restarted(supervise, symptom):
    """A stale feed is cured by a restart - which has to happen even if the old engine exits with 0."""
    s = supervise(feed_stale_restart_s=300.0)
    s.launches(s.engine(on_term=EXIT_OK, **symptom), s.engine(exit_after=2, code=EXIT_OK))
    await s.run()
    assert s.engines[0].signals == ["TERM"]
    assert s.watchdog.spawned == 2


async def test_an_unhealthy_engine_that_dies_on_sigterm_is_restarted(supervise):
    """The same situation with a non-zero exit status works: this pins the intended reaction."""
    s = supervise(feed_stale_restart_s=300.0)
    s.launches(
        s.engine(on_term=-signal.SIGTERM, feed_age_s=900.0),
        s.engine(exit_after=2, code=EXIT_OK),
    )
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 2
    assert "market data" in s.alert("ENGINE_UNHEALTHY").message


async def test_health_restarts_count_against_the_same_budget_as_crashes(supervise):
    s = supervise(max_restarts=2, feed_stale_restart_s=300.0, restart_window_s=900.0)
    s.launches(s.engine(on_term=-signal.SIGTERM, feed_age_s=900.0))  # every engine has a dead feed
    assert await s.run() == EXIT_FAULT
    assert s.watchdog.spawned == 3
    assert len(s.emergency.calls) == 1


# -- a machine that sleeps ---------------------------------------------------


def sleepy(supervise: Callable[..., Supervision], **settings: Any) -> tuple[Supervision, SleepyClock]:
    clock = SleepyClock(T0)
    return supervise(clock=clock, heartbeat_timeout_s=30.0, feed_stale_restart_s=300.0, **settings), clock


@pytest.mark.parametrize(
    ("heartbeat_age_s", "engine_fields", "verdict"),
    [
        (7200.0, {}, None),
        (1.0, {"feed_age_s": 7200.0}, None),
        (1.0, {"store_ok": False}, "the state store is not answering"),
    ],
    ids=["heartbeat-from-before-the-sleep", "market-data-from-before-the-sleep", "store-not-answering"],
)
def test_after_a_suspend_only_the_two_ages_are_not_held_against_the_engine(
    supervise, heartbeat_age_s, engine_fields, verdict
):
    s = supervise(heartbeat_timeout_s=30.0, feed_stale_restart_s=300.0)
    heartbeat_at(s, 4242, heartbeat_age_s, **engine_fields)
    assert s.watchdog.check(4242, 500.0, settling=True) == verdict
    assert s.watchdog.check(4242, 500.0) is not None  # and at any other time each of them is a reason


async def test_a_heartbeat_as_old_as_the_sleep_is_not_a_hung_engine(supervise):
    """The watchdog wakes before the engine has written its next heartbeat: 25 % of all wake-ups."""
    s, clock = sleepy(supervise)
    s.launches(s.engine(exit_after=12, code=EXIT_OK, at={3: lambda: clock.suspend(7200.0)}))
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 1
    assert s.engines[0].signals == []
    assert s.codes() == ["CLOCK_JUMP"]
    alert = s.alert("CLOCK_JUMP")
    assert alert.severity == Severity.WARNING
    assert "7200s" in alert.message and "suspended" in alert.message


async def test_market_data_as_old_as_the_sleep_is_not_a_dead_feed(supervise):
    """The engine's first heartbeat after the sleep is written before its feed has delivered again."""
    s, clock = sleepy(supervise)

    def behave(engine: FakeEngine) -> None:
        def poll(e: FakeEngine) -> None:
            clock.advance(1.0)
            if e.polls == 3:
                clock.suspend(7200.0)
            beat(s.data_dir, clock, e, feed_age_s=7201.0 if e.polls == 3 else 0.5)
            if e.polls >= 12:
                e.exit(EXIT_OK)

        engine.on_poll = poll

    s.launches(behave)
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 1
    assert s.codes() == ["CLOCK_JUMP"]


async def test_an_engine_that_stays_silent_after_the_sleep_is_restarted_when_the_settling_time_is_over(
    supervise,
):
    s, clock = sleepy(supervise)
    s.launches(
        s.engine(step_s=10.0, beats=3, on_term=-signal.SIGTERM, at={3: lambda: clock.suspend(7200.0)}),
        s.engine(exit_after=2, code=EXIT_OK),
    )
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 2
    frozen = s.engines[0]
    assert frozen.signals == ["TERM"]
    # asleep at 30 s of running time; looks at 40 s and 50 s fall in the 30 s it has to catch up
    assert frozen.polls == 6
    assert s.codes() == ["CLOCK_JUMP", "ENGINE_UNHEALTHY", "ENGINE_RESTART"]
    assert "heartbeat stale for 7230s" in s.alert("ENGINE_UNHEALTHY").message


async def test_a_dead_feed_after_the_sleep_is_restarted_when_the_settling_time_is_over(supervise):
    s, clock = sleepy(supervise)
    s.launches(
        s.engine(step_s=10.0, on_term=EXIT_OK, feed_age_s=7300.0, at={1: lambda: clock.suspend(7200.0)}),
        s.engine(exit_after=2, code=EXIT_OK),
    )
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 2
    assert s.engines[0].polls == 4  # looks at 10, 20 and 30 s are within the settling time; 40 s is not
    assert "market data" in s.alert("ENGINE_UNHEALTHY").message


async def test_a_night_of_short_wake_ups_does_not_use_up_the_restart_budget(supervise):
    """A sleeping laptop wakes briefly, again and again.  None of it may count as a failure."""
    s, clock = sleepy(supervise, max_restarts=2, restart_window_s=900.0)
    naps = {n: (lambda: clock.suspend(3600.0)) for n in range(2, 40, 3)}
    s.launches(s.engine(exit_after=45, code=EXIT_OK, at=naps))
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 1
    assert s.emergency.calls == []
    assert set(s.codes()) == {"CLOCK_JUMP"}


@pytest.mark.parametrize("seconds", [5.0, 15.0])
async def test_a_small_step_of_the_clock_changes_nothing(supervise, seconds):
    """Up to half the heartbeat timeout cannot make a fresh heartbeat look stale: no alert, no allowance."""
    s, clock = sleepy(supervise)
    s.launches(s.engine(exit_after=8, code=EXIT_OK, at={3: lambda: clock.suspend(seconds)}))
    assert await s.run() == EXIT_OK
    assert s.codes() == []


# -- disk space -------------------------------------------------------------


class Disk:
    """What the operating system reports as free space on the data volume."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, free_mb: float) -> None:
        self.free_mb = free_mb
        monkeypatch.setattr(shutil, "disk_usage", self._usage)

    def _usage(self, _path: Any) -> Any:
        free = int(self.free_mb * MIB)
        return shutil._ntuple_diskusage(10_000 * MIB, 10_000 * MIB - free, free)  # type: ignore[attr-defined]

    def set(self, free_mb: float) -> Callable[[], None]:
        return lambda: setattr(self, "free_mb", free_mb)


async def test_low_disk_space_engages_the_kill_switch_once_and_reports_recovery(supervise, monkeypatch):
    """Without disk there is no audit trail: halt entries, tell the operator once, keep the engine up."""
    disk = Disk(monkeypatch, free_mb=5000)
    s = supervise(min_free_disk_mb=500)
    s.launches(s.engine(exit_after=9, code=EXIT_OK, at={3: disk.set(120), 7: disk.set(5000)}))
    assert await s.run() == EXIT_OK
    assert s.codes() == ["DISK_LOW", "DISK_RECOVERED"]
    assert s.alert("DISK_LOW").severity == Severity.CRITICAL
    assert "120" in s.alert("DISK_LOW").message
    assert s.engines[0].signals == []  # restarting does not free disk space
    assert s.watchdog.spawned == 1
    # The kill file outlives the shortage: an operator has to remove it.
    assert read_kill_file(s.data_dir / KILL_FILE) == (False, s.alert("DISK_LOW").message.split(";")[0])


@pytest.mark.parametrize(("free_mb", "low"), [(500, False), (499, True), (0, True)])
async def test_the_disk_threshold(supervise, monkeypatch, free_mb, low):
    """min_free_disk_mb is the least free space that is still acceptable."""
    Disk(monkeypatch, free_mb=free_mb)
    s = supervise(min_free_disk_mb=500)
    s.launches(s.engine(exit_after=3, code=EXIT_OK))
    assert await s.run() == EXIT_OK
    assert ("DISK_LOW" in s.codes()) is low
    assert (read_kill_file(s.data_dir / KILL_FILE) is not None) is low


async def test_low_disk_space_does_not_downgrade_an_operators_kill_file(supervise, monkeypatch):
    Disk(monkeypatch, free_mb=1)
    s = supervise(min_free_disk_mb=500)
    write_kill_file(s.data_dir / KILL_FILE, "operator: close everything", flatten=True)
    s.launches(s.engine(exit_after=3, code=EXIT_OK))
    assert await s.run() == EXIT_OK
    assert read_kill_file(s.data_dir / KILL_FILE) == (True, "operator: close everything")
    assert "DISK_LOW" in s.codes()


async def test_a_second_shortage_is_reported_again(supervise, monkeypatch):
    disk = Disk(monkeypatch, free_mb=5000)
    s = supervise(min_free_disk_mb=500)
    s.launches(
        s.engine(exit_after=9, code=EXIT_OK, at={2: disk.set(100), 4: disk.set(5000), 6: disk.set(80)})
    )
    assert await s.run() == EXIT_OK
    assert s.codes() == ["DISK_LOW", "DISK_RECOVERED", "DISK_LOW"]


# -- stopping ---------------------------------------------------------------


async def test_stopping_the_watchdog_stops_the_engine_and_does_not_restart_it(supervise):
    s = supervise()
    s.launches(s.engine(on_term=EXIT_OK, at={3: s.watchdog.stop}))
    assert await s.run() == EXIT_OK
    assert s.engines[0].signals == ["TERM"]
    assert s.watchdog.spawned == 1
    assert s.codes() == []
    assert s.emergency.calls == []


async def test_stopping_kills_an_engine_that_ignores_sigterm(supervise):
    s = supervise()
    s.launches(s.engine(on_term=None, at={2: s.watchdog.stop}))
    assert await s.run() == EXIT_OK
    assert s.engines[0].signals == ["TERM", "KILL"]
    assert s.watchdog.spawned == 1


async def test_a_termination_signal_to_the_watchdog_is_a_clean_stop(supervise):
    """SIGTERM (systemd stop, Ctrl-C is SIGINT) to the watchdog stops the engine and exits 0."""
    previous = signal.signal(signal.SIGTERM, lambda *_: None)  # a missed handler must not kill the test run
    loop = asyncio.get_running_loop()
    try:
        s = supervise()
        s.launches(s.engine(on_term=EXIT_OK, at={3: lambda: os.kill(os.getpid(), signal.SIGTERM)}))
        assert await s.run(install_signals=True) == EXIT_OK
        assert s.engines[0].signals == ["TERM"]
        assert s.watchdog.spawned == 1
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
        loop.remove_signal_handler(signal.SIGINT)
        signal.signal(signal.SIGTERM, previous)


async def test_a_stop_request_during_the_restart_delay_does_not_start_another_engine(supervise):
    s = supervise(restart_backoff_s=30.0)
    s.launches(exits(EXIT_FAULT), s.engine(on_term=EXIT_OK))
    s.during_backoff = lambda _seconds: s.watchdog.stop()
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 1


# -- stopping while no engine is there to shut down cleanly, on a real venue -------


async def test_a_stop_while_the_engine_is_down_cancels_the_entries_left_at_a_real_venue(supervise):
    """The engine's own shutdown would have cancelled them.  It did not run, so the watchdog does."""
    s = supervise(restart_backoff_s=30.0, config=real_venue)
    s.launches(exits(EXIT_FAULT))
    s.during_backoff = lambda _seconds: s.watchdog.stop()
    assert await s.run() == EXIT_OK
    assert s.watchdog.spawned == 1
    (call,) = s.emergency.calls
    assert (call["flatten"], call["kill_file"]) == (False, False)  # positions keep their stops
    assert s.codes() == ["ENGINE_RESTART", "STOPPED_WITHOUT_ENGINE", "ENTRIES_CANCELLED"]


async def test_a_stop_that_leaves_a_real_venue_unsecured_is_a_fault(supervise):
    stuck = EmergencyReport("live", "oanda", errors=["cancel ts-E-1: order is locked"])
    s = supervise(restart_backoff_s=30.0, config=real_venue, emergency=EmergencyStub([stuck]))
    s.launches(exits(EXIT_FAULT))
    s.during_backoff = lambda _seconds: s.watchdog.stop()
    assert await s.run() == EXIT_FAULT
    assert "MANUAL ACTION REQUIRED" in s.alert("EMERGENCY_INCOMPLETE").message


async def test_an_engine_killed_at_a_stop_request_leaves_its_entries_to_the_watchdog(supervise):
    """SIGKILL after an ignored SIGTERM is not a clean shutdown: the entries are still resting."""
    s = supervise(config=real_venue)
    s.launches(s.engine(on_term=None, at={2: s.watchdog.stop}))
    assert await s.run() == EXIT_OK
    assert s.engines[0].signals == ["TERM", "KILL"]
    (call,) = s.emergency.calls
    assert (call["flatten"], call["kill_file"]) == (False, False)
    assert "STOPPED_WITHOUT_ENGINE" in s.codes()


async def test_a_clean_stop_on_a_real_venue_needs_nothing_from_the_watchdog(supervise):
    s = supervise(config=real_venue)
    s.launches(s.engine(on_term=EXIT_OK, at={3: s.watchdog.stop}))
    assert await s.run() == EXIT_OK
    assert s.emergency.calls == []
    assert s.codes() == []


async def test_the_real_procedure_run_for_a_stop_leaves_no_kill_file(supervise):
    """The next start must be an ordinary one: recover, reconcile, trade."""
    s = supervise(restart_backoff_s=30.0, config=real_venue, emergency=None)
    s.launches(exits(EXIT_FAULT))
    s.during_backoff = lambda _seconds: s.watchdog.stop()
    # No credentials in this environment: the venue cannot be reached, which is reported ...
    assert await s.run() == EXIT_FAULT
    assert "OANDA" in s.alert("EMERGENCY_INCOMPLETE").message
    # ... and the kill switch is still not engaged behind the operator's back.
    assert read_kill_file(s.data_dir / KILL_FILE) is None


# -- things that must not take the watchdog down ------------------------------


class BrokenDispatcher:
    """An alert dispatcher whose delivery always blows up."""

    def __init__(self) -> None:
        self.notified: list[Alert] = []

    def notify(self, alert: Alert) -> None:
        self.notified.append(alert)

    async def flush(self) -> None:
        raise RuntimeError("alerting is down")


async def test_broken_alerting_does_not_stop_supervision(supervise):
    """Alert delivery is best effort; restarts and the emergency procedure must still happen."""
    dispatcher = BrokenDispatcher()
    s = supervise(max_restarts=1, dispatcher=dispatcher)
    s.launches(exits(EXIT_FAULT))
    assert await s.run() == EXIT_FAULT
    assert s.watchdog.spawned == 2
    assert len(s.emergency.calls) == 1
    assert [a.code for a in dispatcher.notified] == ["ENGINE_RESTART", "RECOVERY_FAILED", "EMERGENCY_DONE"]


async def test_a_watchdog_without_alerting_still_supervises(supervise):
    s = supervise(max_restarts=1, dispatcher=None)
    s.launches(exits(EXIT_FAULT))
    assert await s.run() == EXIT_FAULT
    assert s.watchdog.spawned == 2
    assert len(s.emergency.calls) == 1


def cannot_start(_engine: FakeEngine) -> None:
    raise OSError(errno.EAGAIN, "Resource temporarily unavailable")


async def test_an_engine_that_cannot_even_be_started_ends_in_the_emergency_procedure(supervise):
    """A failed start is a failed restart: bounded retries, then secure the venue - never a traceback."""
    s = supervise(max_restarts=2)
    s.launches(exits(EXIT_FAULT), cannot_start)
    assert await s.run() == EXIT_FAULT
    assert len(s.emergency.calls) == 1


# -- one run against a real process -----------------------------------------


async def test_a_real_process_is_supervised_and_stopped_with_sigterm(tmp_path):
    """No stand-ins: a real child is started, found alive, sent SIGTERM on stop and reaped."""
    pid_file = tmp_path / "child.pid"
    child = "import os, pathlib, sys, time; pathlib.Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(60)"

    def mutate(raw: dict[str, Any]) -> None:
        raw["system"]["data_dir"] = str(tmp_path / "var")
        raw["watchdog"] = {"check_interval_s": 0.02, "term_grace_s": 5.0}

    watchdog = Watchdog(
        build_config(mutate),
        tmp_path / "config.yaml",
        env={},
        command=[sys.executable, "-c", child, str(pid_file)],
    )
    task = asyncio.create_task(watchdog.run(install_signals=False))
    try:
        for _ in range(1000):
            if pid_file.exists() and pid_file.read_text():
                break
            await asyncio.sleep(0.01)
        pid = int(pid_file.read_text())
        os.kill(pid, 0)  # alive
        assert not task.done()
        watchdog.stop()
        assert await asyncio.wait_for(task, timeout=10.0) == EXIT_OK
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert watchdog.spawned == 1
    finally:
        task.cancel()


# ===========================================================================
# emergency procedure
# ===========================================================================

PREFIX = "ts"  # system.client_id_prefix of the base configuration


def own(role: OrderRole, key: str) -> str:
    return order_id(PREFIX, role, key)


class Account:
    """A venue account in a typical state: our orders of every role, other people's orders, two positions."""

    def __init__(self) -> None:
        self.venue = FakeVenue()
        self.entry_eur = own(OrderRole.ENTRY, "eur")
        self.entry_gbp = own(OrderRole.ENTRY, "gbp")
        self.stop = own(OrderRole.STOP_LOSS, "p1")
        self.target = own(OrderRole.TAKE_PROFIT, "p1")
        self.exit = own(OrderRole.EXIT, "x1")
        #: Another installation whose prefix merely starts like ours, one that differs entirely,
        #: and an order somebody typed into the venue's own front end.
        self.neighbour = order_id("tsx", OrderRole.ENTRY, "n1")
        self.stranger = order_id("zz", OrderRole.STOP_LOSS, "n2")
        self.venue.rest(self.entry_eur, "EUR_USD")
        self.venue.rest(self.neighbour, "EUR_USD")
        self.venue.rest(self.stop, "EUR_USD", side=Side.SELL, kind=OrderType.STOP)
        self.venue.rest(self.target, "EUR_USD", side=Side.SELL)
        self.venue.rest(None, "GBP_USD")
        self.venue.rest(self.entry_gbp, "GBP_USD", kind=OrderType.STOP)
        self.venue.rest(self.exit, "USD_JPY")
        self.venue.rest(self.stranger, "USD_JPY", kind=OrderType.STOP)
        self.venue.hold("EUR_USD", "10000")
        self.venue.hold("USD_JPY", "-5000")

    @property
    def foreign(self) -> set[str | None]:
        return {self.neighbour, self.stranger, None}

    @property
    def ours(self) -> set[str | None]:
        return {self.entry_eur, self.entry_gbp, self.stop, self.target, self.exit}


@pytest.fixture
def account() -> Account:
    return Account()


@pytest.fixture
def clock() -> SimClock:
    return SimClock(T0)


async def secure(account: Account, clock: SimClock, *, flatten: bool, **kwargs: Any) -> EmergencyReport:
    kwargs.setdefault("sleep", VirtualSleep(clock))
    return await secure_venue(account.venue, PREFIX, clock, book="live", flatten=flatten, **kwargs)


async def test_without_flatten_only_our_resting_entries_are_cancelled(account, clock):
    """Entries go; positions stay open and stay protected by their stops, which are not touched."""
    report = await secure(account, clock, flatten=False)
    assert report.ok
    assert set(report.cancelled) == {account.entry_eur, account.entry_gbp}
    assert set(account.venue.resting()) == {account.stop, account.target, account.exit} | account.foreign
    assert account.venue.submitted == []
    assert account.venue.net == {"EUR_USD": Decimal("10000"), "USD_JPY": Decimal("-5000")}
    assert report.closed == []


async def test_flatten_closes_every_position_with_reduce_only_market_orders(account, clock):
    report = await secure(account, clock, flatten=True)
    assert report.ok
    sent = {r.symbol: r for r in account.venue.submitted}
    assert set(sent) == {"EUR_USD", "USD_JPY"} and len(account.venue.submitted) == 2
    assert (sent["EUR_USD"].side, sent["EUR_USD"].qty) == (Side.SELL, Decimal("10000"))  # long is sold
    assert (sent["USD_JPY"].side, sent["USD_JPY"].qty) == (Side.BUY, Decimal("5000"))  # short is bought back
    for request in account.venue.submitted:
        assert request.order_type is OrderType.MARKET
        assert request.reduce_only is True  # can never open a position the other way
    assert await account.venue.positions() == []
    assert sorted(report.closed) == ["EUR_USD", "USD_JPY"]


async def test_emergency_orders_carry_our_own_distinct_client_ids(account, clock):
    """The closing orders must be recognisable as ours (prefix and role letter) when the engine returns."""
    await secure(account, clock, flatten=True)
    ids = [request.client_order_id for request in account.venue.submitted]
    assert len(set(ids)) == len(ids) == 2
    for cid in ids:
        assert is_own_order_id(PREFIX, cid)
        assert role_of_order_id(cid) is OrderRole.FLATTEN
        assert len(cid) <= 32


async def test_once_flat_our_leftover_orders_are_cancelled_and_nobody_elses(account, clock):
    """Protective orders guard nothing after the flatten and must not linger; foreign orders are never ours."""
    report = await secure(account, clock, flatten=True)
    assert set(account.venue.resting()) == account.foreign
    assert set(report.cancelled) == account.ours
    assert set(account.venue.cancelled) == account.ours


async def test_running_the_procedure_twice_is_harmless(account, clock):
    await secure(account, clock, flatten=True)
    account.venue.submitted.clear()
    account.venue.cancelled.clear()
    again = await secure(account, clock, flatten=True)
    assert again.ok
    assert account.venue.submitted == []
    assert account.venue.cancelled == []
    assert again.cancelled == [] and again.closed == []
    assert set(account.venue.resting()) == account.foreign


async def test_running_it_without_flatten_twice_cancels_nothing_more(account, clock):
    await secure(account, clock, flatten=False)
    account.venue.cancelled.clear()
    again = await secure(account, clock, flatten=False)
    assert again.ok and again.cancelled == []
    assert account.venue.cancelled == [] and account.venue.submitted == []


async def test_a_lost_reply_to_a_closing_order_does_not_close_the_position_twice(account, clock):
    """Outcome unknown: the next pass re-reads the position before acting, so no second order is sent."""
    account.venue.faults.fail(
        "submit_order",
        UnknownOrderOutcome("timed out"),
        when=lambda request: request.symbol == "EUR_USD",
        after=True,
    )
    report = await secure(account, clock, flatten=True)
    assert report.ok
    assert [r.symbol for r in account.venue.submitted].count("EUR_USD") == 1
    assert await account.venue.positions() == []


async def test_a_passing_venue_failure_is_retried(account, clock):
    account.venue.faults.fail("open_orders", TransientBrokerError("connection reset"))
    sleep = VirtualSleep(clock)
    report = await secure(account, clock, flatten=True, sleep=sleep)
    assert report.ok
    assert report.errors == []  # the report describes the final state, not the hiccup
    assert await account.venue.positions() == []
    assert len(sleep.calls) == 1 and 0 < sleep.calls[0] <= 10.0


async def test_a_venue_that_keeps_failing_ends_in_a_failed_report_after_bounded_attempts(account, clock):
    account.venue.faults.fail("open_orders", TransientBrokerError("gateway timeout"), times=1000)
    sleep = VirtualSleep(clock)
    report = await secure(account, clock, flatten=True, attempts=3, sleep=sleep)
    assert not report.ok
    assert "gateway timeout" in report.text()
    # Twice per attempt: for the entries first, for what is left once the account is flat.
    assert account.venue.calls.count("open_orders") == 6
    assert len(sleep.calls) == 2  # between attempts only: nothing to wait for after the last one
    assert sleep.total <= 20.0


async def test_orders_that_cannot_even_be_listed_do_not_keep_the_positions_open(account, clock):
    """Each step stands alone: the flatten does not depend on the cancellations before it."""
    account.venue.faults.fail("open_orders", TransientBrokerError("gateway timeout"), times=1000)
    report = await secure(account, clock, flatten=True, attempts=2)
    assert not report.ok and "resting orders" in report.text()
    assert await account.venue.positions() == []
    assert sorted(report.closed) == ["EUR_USD", "USD_JPY"]
    assert len(account.venue.submitted) == 2  # closed once, not once per attempt


async def test_positions_that_cannot_be_listed_are_reported_and_the_entries_are_still_cancelled(
    account, clock
):
    account.venue.faults.fail("positions", TransientBrokerError("gateway timeout"), times=1000)
    report = await secure(account, clock, flatten=True, attempts=2)
    assert not report.ok and "positions: " in report.text()
    assert {account.entry_eur, account.entry_gbp} <= set(account.venue.cancelled)
    # Nothing was proved flat, so the orders that protect the positions are left alone.
    assert {account.stop, account.target, account.exit} <= set(account.venue.resting())


async def test_a_position_that_cannot_be_closed_is_reported_and_the_others_are_still_closed(account, clock):
    account.venue.faults.fail(
        "submit_order",
        BrokerRejectError("market halted", code="MARKET_HALTED"),
        times=1000,
        when=lambda request: request.symbol == "EUR_USD",
    )
    report = await secure(account, clock, flatten=True)
    assert not report.ok
    assert "EUR_USD" in report.text() and "ERRORS" in report.text()
    assert "USD_JPY" in report.closed and "EUR_USD" not in report.closed
    assert account.venue.net["USD_JPY"] == 0
    assert account.venue.net["EUR_USD"] == Decimal("10000")


async def test_an_order_killed_for_lack_of_liquidity_is_not_reported_as_a_close(account, clock):
    """The report must describe the account as it is: a position still open is an error, loudly."""
    account.venue.illiquid.add("EUR_USD")
    report = await secure(account, clock, flatten=True)
    assert not report.ok
    assert "EUR_USD" not in report.closed
    assert any("still open" in error and "EUR_USD 10000" in error for error in report.errors)
    assert [p.symbol for p in await account.venue.positions()] == ["EUR_USD"]


async def test_stops_are_kept_while_any_position_is_still_open(account, clock):
    """A flatten that did not go through must not strip the position of its protective stop."""
    account.venue.illiquid.add("EUR_USD")
    await secure(account, clock, flatten=True)
    assert account.stop in account.venue.resting()
    assert account.target in account.venue.resting()


async def test_one_order_that_cannot_be_cancelled_does_not_stop_the_flatten(account, clock):
    """Each step stands alone: a failure to cancel one order is reported, the rest is still secured."""
    account.venue.faults.fail(
        "cancel_order",
        BrokerRejectError("order is locked", code="ORDER_LOCKED"),
        times=1000,
        when=lambda cid: cid == account.entry_eur,
    )
    report = await secure(account, clock, flatten=True)
    assert not report.ok  # the stuck order is reported...
    assert account.entry_gbp in account.venue.cancelled  # ...the other entry is still cancelled...
    assert await account.venue.positions() == []  # ...and the positions are still closed


def test_the_report_reads_as_a_one_line_summary():
    report = EmergencyReport(
        "live", "oanda-practice-live", cancelled=["a", "b"], closed=["EUR_USD", "USD_JPY"]
    )
    assert report.ok
    text = report.text()
    assert "live" in text and "oanda-practice-live" in text
    assert "2" in text and "EUR_USD" in text and "USD_JPY" in text
    assert "ERROR" not in text
    report.errors.append("still open: GBP_USD 1")
    assert not report.ok
    assert "ERRORS: still open: GBP_USD 1" in report.text()


# -- the whole procedure ----------------------------------------------------


class Venues:
    """Adapter factory handing out prepared accounts, one per book."""

    def __init__(self, data_dir: Path, **accounts: FakeVenue | BaseException) -> None:
        self.accounts = accounts
        self.asked: list[str] = []
        self.kill_file_seen: list[tuple[bool, str] | None] = []
        self._data_dir = data_dir

    def __call__(self, book: str, _book_cfg: Any, _ctx: Any) -> FakeVenue:
        self.asked.append(book)
        self.kill_file_seen.append(read_kill_file(self._data_dir / KILL_FILE))
        account = self.accounts[book]
        if isinstance(account, BaseException):
            raise account
        return account


def live_config(tmp_path: Path, *more: Callable[[dict[str, Any]], None]) -> AppConfig:
    def mutate(raw: dict[str, Any]) -> None:
        raw["system"]["data_dir"] = str(tmp_path / "var")

    return build_config(real_venue, mutate, *more)


def venue_context(config: AppConfig, clock: SimClock, env: dict[str, str]) -> VenueContext:
    instruments = config.instrument_map()
    return VenueContext(
        config,
        instruments,
        FxRates(config.system.account_currency, instruments, config.system.static_fx_rates),
        clock,
        TradingCalendar(config.sessions, config.system.rollover, NewsCalendar.empty()),
        env,
    )


def two_real_books(raw: dict[str, Any]) -> None:
    """The paper book trades a second (practice) account next to the live one."""
    raw["books"]["paper"] = {
        "venue": {
            "type": "oanda",
            "account_id_env": "OANDA_PAPER_ACCOUNT_ID",
            "token_env": "OANDA_PAPER_TOKEN",
        }
    }
    raw["strategies"][1]["mode"] = "paper"


@pytest.mark.parametrize("flatten", [True, False])
async def test_the_kill_file_is_in_place_before_the_venue_is_touched(tmp_path, account, clock, flatten):
    """Step one: nothing that starts later may take new risk, whatever happens at the venue."""
    config = live_config(tmp_path)
    venues = Venues(config.system.data_dir, live=account.venue)
    reports = await run_emergency(
        config,
        flatten=flatten,
        reason="operator panic",
        env={},
        adapter_factory=venues,
        clock=clock,
        sleep=VirtualSleep(clock),
    )
    assert venues.asked == ["live"]
    assert venues.kill_file_seen == [(flatten, "operator panic")]
    assert read_kill_file(config.system.data_dir / KILL_FILE) == (flatten, "operator panic")
    assert [r.ok for r in reports] == [True]


async def test_the_real_account_is_secured_and_the_connection_released(tmp_path, account, clock):
    config = live_config(tmp_path)
    reports = await run_emergency(
        config,
        flatten=True,
        reason="test",
        env={},
        adapter_factory=Venues(config.system.data_dir, live=account.venue),
        clock=clock,
        sleep=VirtualSleep(clock),
    )
    (report,) = reports
    assert report.book == "live" and report.ok
    assert await account.venue.positions() == []
    assert set(account.venue.resting()) == account.foreign
    assert (account.venue.connected, account.venue.closed) == (1, 1)


async def test_the_configured_client_id_prefix_decides_which_orders_are_ours(tmp_path, clock):
    def prefix(raw: dict[str, Any]) -> None:
        raw["system"]["client_id_prefix"] = "abc"

    config = live_config(tmp_path, prefix)
    venue = FakeVenue()
    mine = order_id("abc", OrderRole.ENTRY, "k")
    theirs = order_id("ts", OrderRole.ENTRY, "k")
    venue.rest(mine)
    venue.rest(theirs)
    await run_emergency(
        config,
        flatten=False,
        reason="test",
        env={},
        adapter_factory=Venues(config.system.data_dir, live=venue),
        clock=clock,
        sleep=VirtualSleep(clock),
    )
    assert venue.resting() == [theirs]


async def test_securing_without_the_kill_switch_leaves_no_kill_file(tmp_path, account, clock):
    """kill_file=False: tidy up at the venue without making the next start a halted one."""
    config = live_config(tmp_path)
    reports = await run_emergency(
        config,
        flatten=False,
        reason="tidy up",
        env={},
        adapter_factory=Venues(config.system.data_dir, live=account.venue),
        clock=clock,
        sleep=VirtualSleep(clock),
        kill_file=False,
    )
    assert [r.ok for r in reports] == [True]
    assert set(account.venue.cancelled) == {account.entry_eur, account.entry_gbp}
    assert read_kill_file(config.system.data_dir / KILL_FILE) is None


def nothing_trades_live(raw: dict[str, Any]) -> None:
    """The live book stays configured, but every strategy has been moved to the paper book."""
    for strategy in raw["strategies"]:
        strategy["mode"] = "paper"


async def test_a_real_book_no_strategy_trades_at_the_moment_is_still_secured(tmp_path, account, clock):
    """What such a book left at the venue is still ours: switching strategies off closes nothing."""
    config = live_config(tmp_path, nothing_trades_live)
    assert [mode.value for mode in config.active_modes()] == ["paper"]
    venues = Venues(config.system.data_dir, live=account.venue)
    (report,) = await run_emergency(
        config,
        flatten=True,
        reason="test",
        env={},
        adapter_factory=venues,
        clock=clock,
        sleep=VirtualSleep(clock),
    )
    assert report.book == "live" and report.ok
    assert await account.venue.positions() == []


async def test_an_unused_real_book_that_cannot_be_opened_from_here_is_skipped(tmp_path, clock):
    """No strategy trades it and its credentials are not on this machine: not an emergency failure."""
    config = live_config(tmp_path, nothing_trades_live)
    venues = Venues(
        config.system.data_dir, live=ConfigError("environment variable OANDA_API_TOKEN is not set")
    )
    reports = await run_emergency(
        config, flatten=True, reason="test", env={}, adapter_factory=venues, clock=clock
    )
    assert venues.asked == ["live"]
    assert reports == []


async def test_securing_a_real_money_account_does_not_wait_for_the_trading_acknowledgement(
    tmp_path, account, clock
):
    """The acknowledgement guards against taking risk by accident; this procedure only removes risk."""

    def real_money(raw: dict[str, Any]) -> None:
        raw["books"]["live"]["venue"]["environment"] = "live"
        raw["data"]["feed"]["environment"] = "live"

    config = live_config(tmp_path, real_money)
    built: list[str] = []

    def factory(book: str, book_cfg: Any, ctx: Any) -> FakeVenue:
        built.append(default_adapter_factory(book, book_cfg, ctx).name)  # refuses without it
        return account.venue

    env = {"OANDA_ACCOUNT_ID": "001-001-1234567-001", "OANDA_API_TOKEN": "t" * 32}
    with pytest.raises(ConfigError, match="TRADESYS_ALLOW_LIVE_TRADING"):
        default_adapter_factory("live", config.books.live, venue_context(config, clock, env))
    (report,) = await run_emergency(
        config,
        flatten=True,
        reason="margin call",
        env=env,
        adapter_factory=factory,
        clock=clock,
        sleep=VirtualSleep(clock),
    )
    assert built == ["oanda-live-live"]
    assert report.ok and await account.venue.positions() == []


async def test_a_simulated_book_needs_no_venue_only_the_kill_file(tmp_path, clock):
    """The simulator holds no real exposure: nothing is contacted, the kill switch is still engaged."""

    def mutate(raw: dict[str, Any]) -> None:
        raw["system"]["data_dir"] = str(tmp_path / "var")

    config = build_config(mutate)
    venues = Venues(config.system.data_dir)
    reports = await run_emergency(
        config, flatten=True, reason="paper only", env={}, adapter_factory=venues, clock=clock
    )
    assert reports == []
    assert venues.asked == []
    assert read_kill_file(config.system.data_dir / KILL_FILE) == (True, "paper only")


@pytest.mark.parametrize(
    "failure",
    [
        TransientBrokerError("connection refused"),
        BrokerAuthError("token revoked"),
        OSError(errno.ENETUNREACH, "Network is unreachable"),
    ],
    ids=["transient", "auth", "os"],
)
async def test_a_venue_that_cannot_be_reached_is_reported_not_raised(tmp_path, clock, failure):
    config = live_config(tmp_path)
    venue = FakeVenue()
    venue.faults.fail("connect", failure)
    reports = await run_emergency(
        config,
        flatten=True,
        reason="test",
        env={},
        adapter_factory=Venues(config.system.data_dir, live=venue),
        clock=clock,
        sleep=VirtualSleep(clock),
    )
    (report,) = reports
    assert not report.ok
    assert "cannot reach the venue" in report.text()
    assert read_kill_file(config.system.data_dir / KILL_FILE) is not None


async def test_missing_credentials_are_reported_as_an_unsecured_venue(tmp_path, clock):
    """With the standard wiring and no credentials the answer is a failed report naming the variable."""
    config = live_config(tmp_path)
    reports = await run_emergency(config, flatten=True, reason="test", env={}, clock=clock)
    (report,) = reports
    assert not report.ok
    assert "OANDA_ACCOUNT_ID" in report.text()
    assert read_kill_file(config.system.data_dir / KILL_FILE) == (True, "test")


async def test_one_unreachable_account_does_not_stop_the_other_being_secured(tmp_path, account, clock):
    config = live_config(tmp_path, two_real_books)
    dead = FakeVenue()
    dead.faults.fail("connect", TransientBrokerError("connection refused"))
    reports = await run_emergency(
        config,
        flatten=True,
        reason="test",
        env={},
        adapter_factory=Venues(config.system.data_dir, live=dead, paper=account.venue),
        clock=clock,
        sleep=VirtualSleep(clock),
    )
    by_book = {report.book: report for report in reports}
    assert set(by_book) == {"live", "paper"}
    assert not by_book["live"].ok
    assert by_book["paper"].ok
    assert await account.venue.positions() == []


async def test_a_kill_file_that_cannot_be_written_does_not_stop_the_venue_being_secured(
    tmp_path, account, clock
):
    """A full or read-only disk must not keep the procedure from reaching the venue."""
    blocker = tmp_path / "var"
    blocker.write_text("this is a file where the data directory should be", encoding="utf-8")
    config = live_config(tmp_path)
    reports = await run_emergency(
        config,
        flatten=True,
        reason="test",
        env={},
        adapter_factory=Venues(config.system.data_dir, live=account.venue),
        clock=clock,
        sleep=VirtualSleep(clock),
    )
    assert [r.ok for r in reports] == [True]
    assert await account.venue.positions() == []


async def test_the_connection_is_released_even_when_securing_fails(tmp_path, account, clock):
    config = live_config(tmp_path)
    account.venue.faults.fail("positions", TransientBrokerError("gateway timeout"), times=1000)
    reports = await run_emergency(
        config,
        flatten=True,
        reason="test",
        env={},
        adapter_factory=Venues(config.system.data_dir, live=account.venue),
        clock=clock,
        sleep=VirtualSleep(clock),
    )
    assert [r.ok for r in reports] == [False]
    assert account.venue.closed == 1


async def test_the_whole_procedure_is_safe_to_run_twice(tmp_path, account, clock):
    """An operator who is not sure it worked runs it again: no new orders, same clean result."""
    config = live_config(tmp_path)

    async def once() -> list[EmergencyReport]:
        return await run_emergency(
            config,
            flatten=True,
            reason="again",
            env={},
            adapter_factory=Venues(config.system.data_dir, live=account.venue),
            clock=clock,
            sleep=VirtualSleep(clock),
        )

    first = await once()
    sent = len(account.venue.submitted)
    cancelled = len(account.venue.cancelled)
    second = await once()
    assert first[0].ok and second[0].ok
    assert len(account.venue.submitted) == sent == 2
    assert len(account.venue.cancelled) == cancelled
    assert read_kill_file(config.system.data_dir / KILL_FILE) == (True, "again")


# ===========================================================================
# alerts: the dispatcher
# ===========================================================================


def an_alert(
    code: str = "FEED_STALE",
    message: str = "EUR_USD: no valid quote for 12s",
    severity: Severity = Severity.WARNING,
    **context: Any,
) -> Alert:
    return Alert(T0, severity, code, message, context)


def dispatch(clock: Any, *sinks: Any, **limits: Any) -> AlertDispatcher:
    return AlertDispatcher(AlertsConfig(**limits), list(sinks), clock)


async def settle(turns: int = 60) -> None:
    """Let background tasks run until they wait for something."""
    for _ in range(turns):
        await asyncio.sleep(0)


class AlertTime:
    def __init__(self) -> None:
        self.pauses: list[float] = []


@pytest.fixture
def alert_time(monkeypatch: pytest.MonkeyPatch) -> AlertTime:
    """Inside the alerting module pauses are recorded instead of waited and timeouts run 1000x faster."""
    state = AlertTime()

    async def sleep(seconds: float) -> None:
        state.pauses.append(seconds)
        await asyncio.sleep(0)

    async def wait_for(awaitable: Any, timeout: float) -> Any:  # noqa: ASYNC109 - mirrors asyncio.wait_for
        return await asyncio.wait_for(awaitable, timeout / 1000.0)

    monkeypatch.setattr(alerts_module, "asyncio", AsyncioProxy(sleep=sleep, wait_for=wait_for))
    return state


class HangingSink(CollectingSink):
    """A sink whose server accepts the connection and then never answers."""

    async def send(self, alert: Alert) -> None:
        self.attempts += 1
        await asyncio.Event().wait()


def test_raising_an_alert_only_queues_it(clock):
    """notify() is what the trading path calls: synchronous, no delivery, no running loop needed."""
    sink = CollectingSink(fail=-1)
    dispatcher = dispatch(clock, sink)
    assert dispatcher.notify(an_alert()) is None
    assert sink.attempts == 0


def test_notify_never_raises_even_when_the_dispatcher_is_broken_inside():
    """Alerting must never take the engine down, whatever goes wrong in it."""

    class BrokenClock:
        def now(self) -> Any:
            raise RuntimeError("no time")

        def monotonic(self) -> float:
            raise RuntimeError("no time")

    dispatcher = dispatch(BrokenClock(), CollectingSink())
    assert dispatcher.notify(an_alert()) is None


async def test_queued_alerts_reach_every_sink_in_the_order_they_were_raised(clock):
    first, second = CollectingSink("first"), CollectingSink("second")
    dispatcher = dispatch(clock, first, second)
    for i in range(5):
        dispatcher.notify(an_alert(code=f"C{i}"))
    await dispatcher.flush()
    assert first.codes() == second.codes() == ["C0", "C1", "C2", "C3", "C4"]
    assert dispatcher.sent == 5
    assert (dispatcher.suppressed, dispatcher.dropped, dispatcher.failures) == (0, 0, {})


async def test_the_background_loop_delivers_alerts_raised_before_and_after_it_started(clock):
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink)
    dispatcher.notify(an_alert(code="EARLY"))
    task = asyncio.create_task(dispatcher.run())
    await settle()
    assert sink.codes() == ["EARLY"]
    dispatcher.notify(an_alert(code="LATE"))
    await settle()
    assert sink.codes() == ["EARLY", "LATE"]
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


@pytest.mark.parametrize(
    ("severity", "delivered"),
    [(Severity.DEBUG, False), (Severity.INFO, False), (Severity.WARNING, True), (Severity.CRITICAL, True)],
)
async def test_a_sink_receives_only_alerts_at_or_above_its_severity_floor(clock, severity, delivered):
    picky = CollectingSink("picky", min_severity=Severity.WARNING)
    everything = CollectingSink("everything", min_severity=Severity.DEBUG)
    dispatcher = dispatch(clock, picky, everything)
    dispatcher.notify(an_alert(severity=severity))
    await dispatcher.flush()
    assert len(picky.sent) == (1 if delivered else 0)
    assert len(everything.sent) == 1


# -- de-duplication ---------------------------------------------------------


@pytest.mark.parametrize(("gap_s", "collapsed"), [(0.0, True), (59.5, True), (60.5, False)])
async def test_identical_alerts_inside_the_dedup_window_collapse_into_one(clock, gap_s, collapsed):
    """dedup_window_s: identical alerts inside this window are collapsed into one."""
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, dedup_window_s=60.0)
    dispatcher.notify(an_alert())
    clock.advance(gap_s)
    dispatcher.notify(an_alert())
    await dispatcher.flush()
    assert len(sink.sent) == (1 if collapsed else 2)
    assert dispatcher.suppressed == (1 if collapsed else 0)


async def test_alerts_that_differ_in_code_or_message_are_not_collapsed(clock):
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, dedup_window_s=60.0)
    dispatcher.notify(an_alert(code="FEED_STALE", message="EUR_USD: no quotes"))
    dispatcher.notify(an_alert(code="FEED_STALE", message="GBP_USD: no quotes"))
    dispatcher.notify(an_alert(code="FEED_DOWN", message="EUR_USD: no quotes"))
    await dispatcher.flush()
    assert len(sink.sent) == 3
    assert dispatcher.suppressed == 0


async def test_a_zero_dedup_window_delivers_every_repeat(clock):
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, dedup_window_s=0.0)
    for _ in range(3):
        dispatcher.notify(an_alert())
    await dispatcher.flush()
    assert len(sink.sent) == 3


async def test_a_condition_that_persists_is_announced_again_once_per_window(clock):
    """Repeats inside the window are swallowed, but they must not push the next announcement away for ever."""
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, dedup_window_s=60.0)
    for _ in range(10):  # the same alert every 25 s for about four minutes
        dispatcher.notify(an_alert())
        clock.advance(25.0)
    await dispatcher.flush()
    assert len(sink.sent) == 4  # at 0, 75, 150 and 225 s
    assert dispatcher.suppressed == 6


# -- rate limit -------------------------------------------------------------


async def test_no_more_than_max_per_minute_ordinary_alerts_are_accepted(clock):
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, max_per_minute=5)
    for i in range(7):
        dispatcher.notify(an_alert(code=f"C{i}"))
        clock.advance(1.0)
    await dispatcher.flush()
    assert sink.codes() == ["C0", "C1", "C2", "C3", "C4"]
    assert dispatcher.dropped == 2


async def test_the_rate_limit_looks_at_the_last_sixty_seconds(clock):
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, max_per_minute=2)
    for at_s, code in [(0, "A"), (30, "B"), (59, "C"), (61, "D"), (62, "E"), (91, "F")]:
        clock.set(T0 + timedelta(seconds=at_s))
        dispatcher.notify(an_alert(code=code))
    await dispatcher.flush()
    # C: A and B are both less than a minute old.  D: A is not any more.  E: B and D.  F: only D.
    assert sink.codes() == ["A", "B", "D", "F"]


async def test_critical_alerts_are_exempt_from_the_rate_limit(clock):
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, max_per_minute=1)
    dispatcher.notify(an_alert(code="FIRST", severity=Severity.ERROR))
    dispatcher.notify(an_alert(code="SECOND", severity=Severity.ERROR))
    dispatcher.notify(an_alert(code="KILL_SWITCH", severity=Severity.CRITICAL))
    dispatcher.notify(an_alert(code="UNPROTECTED", severity=Severity.CRITICAL))
    await dispatcher.flush()
    assert sink.codes() == ["FIRST", "KILL_SWITCH", "UNPROTECTED"]
    assert dispatcher.dropped == 1


async def test_an_alert_dropped_by_the_rate_limit_is_not_remembered_as_delivered(clock):
    """De-duplication is against what went out; a dropped alert must get through on its next occurrence."""
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, max_per_minute=1, dedup_window_s=600.0)
    dispatcher.notify(an_alert(code="NOISE"))
    dispatcher.notify(an_alert(code="IMPORTANT"))  # over the limit: dropped
    clock.advance(61.0)
    dispatcher.notify(an_alert(code="IMPORTANT"))
    await dispatcher.flush()
    assert sink.codes() == ["NOISE", "IMPORTANT"]


# -- a queue nobody is emptying -----------------------------------------------


async def test_a_full_queue_drops_ordinary_alerts_but_still_takes_a_critical_one(clock):
    """queue_size bounds memory while the sinks are slow; a critical alert must get through regardless."""
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, queue_size=10, max_per_minute=1000)
    for i in range(10):
        dispatcher.notify(an_alert(code=f"C{i}", severity=Severity.INFO))
    dispatcher.notify(an_alert(code="ONE_TOO_MANY", severity=Severity.ERROR))
    dispatcher.notify(an_alert(code="KILL_SWITCH", severity=Severity.CRITICAL))
    await dispatcher.flush()
    assert "KILL_SWITCH" in sink.codes()
    assert "ONE_TOO_MANY" not in sink.codes()
    assert len(sink.sent) == 10  # never more than queue_size waiting
    assert dispatcher.dropped == 2  # twelve raised, ten delivered


async def test_a_critical_alert_makes_room_by_pushing_out_the_oldest_ordinary_alert(clock):
    """What gives way to a critical alert is never another critical alert while an ordinary one waits."""
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, queue_size=10, max_per_minute=1000)
    dispatcher.notify(an_alert(code="KILL_SWITCH", severity=Severity.CRITICAL))
    for i in range(1, 10):
        dispatcher.notify(an_alert(code=f"INFO_{i}", severity=Severity.INFO))
    dispatcher.notify(an_alert(code="BROKER_AUTH", severity=Severity.CRITICAL))
    await dispatcher.flush()
    assert sink.codes() == ["KILL_SWITCH", *[f"INFO_{i}" for i in range(2, 10)], "BROKER_AUTH"]
    assert dispatcher.dropped == 1


async def test_a_queue_holding_only_critical_alerts_gives_up_its_oldest(clock):
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, queue_size=10, max_per_minute=1000)
    for i in range(11):
        dispatcher.notify(an_alert(code=f"C{i}", severity=Severity.CRITICAL))
    await dispatcher.flush()
    assert sink.codes() == [f"C{i}" for i in range(1, 11)]
    assert dispatcher.dropped == 1


async def test_the_backlog_of_a_dead_sink_is_its_own(clock):
    """Every sink has its own queue: one that fills up costs the others nothing."""
    hanging, healthy = HangingSink("hanging"), CollectingSink("healthy")
    dispatcher = dispatch(clock, hanging, healthy, queue_size=10, max_per_minute=1000)
    task = asyncio.create_task(dispatcher.run())
    try:
        for i in range(20):
            dispatcher.notify(an_alert(code=f"C{i}"))
            await settle()
        assert healthy.codes() == [f"C{i}" for i in range(20)]
        assert dispatcher.sent == 20
        assert dispatcher.dropped == 9  # one in flight and ten waiting for the dead sink, nine refused
        assert hanging.attempts == 1
    finally:
        task.cancel()


async def test_an_alert_dropped_at_a_full_queue_may_be_raised_again_at_once(clock):
    """Like the rate limit: what was never queued is not remembered as announced."""
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, queue_size=10, max_per_minute=1000, dedup_window_s=600.0)
    for i in range(10):
        dispatcher.notify(an_alert(code=f"A{i}"))
    dispatcher.notify(an_alert(code="B"))  # no room
    await dispatcher.flush()
    dispatcher.notify(an_alert(code="B"))
    await dispatcher.flush()
    assert sink.codes() == [*[f"A{i}" for i in range(10)], "B"]
    assert (dispatcher.dropped, dispatcher.suppressed) == (1, 0)


async def test_an_alert_nobody_asked_for_is_neither_sent_nor_dropped(clock):
    sink = CollectingSink(min_severity=Severity.ERROR)
    dispatcher = dispatch(clock, sink, max_per_minute=1)
    dispatcher.notify(an_alert(code="CHATTER", severity=Severity.INFO))
    dispatcher.notify(an_alert(code="BROKER_DOWN", severity=Severity.ERROR))  # the limit is still unused
    await dispatcher.flush()
    assert sink.codes() == ["BROKER_DOWN"]
    assert (dispatcher.sent, dispatcher.dropped, dispatcher.suppressed) == (1, 0, 0)


# -- sinks that fail ----------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("HTTP 500"),
        OSError("connection refused"),
        TimeoutError(),
        ValueError("bad"),
        KeyError("x"),
    ],
    ids=lambda e: type(e).__name__,
)
async def test_a_failing_sink_does_not_keep_alerts_from_the_other_sinks(clock, alert_time, error):
    broken = CollectingSink("broken", fail=-1, error=lambda: error)
    healthy = CollectingSink("healthy")
    dispatcher = dispatch(clock, broken, healthy)
    dispatcher.notify(an_alert(code="A"))
    dispatcher.notify(an_alert(code="B"))
    await dispatcher.flush()
    assert healthy.codes() == ["A", "B"]
    assert dispatcher.failures == {"broken": 2}


async def test_delivery_is_retried_and_a_sink_that_recovers_gets_the_alert_once(clock, alert_time):
    flaky = CollectingSink("flaky", fail=2)
    dispatcher = dispatch(clock, flaky)
    dispatcher.notify(an_alert(code="A"))
    await dispatcher.flush()
    assert flaky.codes() == ["A"]
    assert flaky.attempts == 3
    assert dispatcher.failures == {}
    assert len(alert_time.pauses) == 2 and all(0 < pause <= 5.0 for pause in alert_time.pauses)


async def test_retries_are_bounded_and_the_next_alert_gets_a_fresh_start(clock, alert_time):
    dead = CollectingSink("dead", fail=-1)
    dispatcher = dispatch(clock, dead)
    dispatcher.notify(an_alert(code="A"))
    await dispatcher.flush()
    assert dead.attempts == 3  # not for ever
    dead.fail = 0
    dispatcher.notify(an_alert(code="B"))
    await dispatcher.flush()
    assert dead.codes() == ["B"]
    assert dispatcher.failures == {"dead": 1}


async def test_sent_counts_alerts_that_reached_at_least_one_sink(clock, alert_time):
    broken, healthy = CollectingSink("broken", fail=-1), CollectingSink("healthy", Severity.ERROR)
    dispatcher = dispatch(clock, broken, healthy)
    dispatcher.notify(an_alert(code="ONLY_FOR_THE_BROKEN_ONE", severity=Severity.INFO))
    dispatcher.notify(an_alert(code="FOR_BOTH", severity=Severity.ERROR))
    await dispatcher.flush()
    assert healthy.codes() == ["FOR_BOTH"]
    assert dispatcher.sent == 1  # an alert every sink refused was not sent, whatever was tried
    assert dispatcher.failures == {"broken": 2}


async def test_the_delivery_loop_survives_a_sink_that_always_raises(clock, alert_time):
    broken, healthy = CollectingSink("broken", fail=-1), CollectingSink("healthy")
    dispatcher = dispatch(clock, broken, healthy)
    task = asyncio.create_task(dispatcher.run())
    dispatcher.notify(an_alert(code="A"))
    await settle()
    dispatcher.notify(an_alert(code="B"))
    await settle()
    assert healthy.codes() == ["A", "B"]
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_cancelling_the_delivery_loop_works_in_the_middle_of_a_send(clock):
    dispatcher = dispatch(clock, HangingSink("hanging"))
    task = asyncio.create_task(dispatcher.run())
    dispatcher.notify(an_alert())
    await settle()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=2.0)


async def test_an_alert_interrupted_in_mid_delivery_is_not_lost(clock, alert_time):
    """A flush that runs out of time leaves the alert at the head of the queue for the next one."""

    class Unblockable(CollectingSink):
        stuck = True

        async def send(self, alert: Alert) -> None:
            if self.stuck:
                self.attempts += 1
                await asyncio.Event().wait()
            await super().send(alert)

    sink = Unblockable()
    dispatcher = dispatch(clock, sink)
    dispatcher.notify(an_alert(code="FIRST"))
    dispatcher.notify(an_alert(code="SECOND"))
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(dispatcher.flush(), timeout=0.05)
    sink.stuck = False
    await dispatcher.flush()
    assert sink.codes() == ["FIRST", "SECOND"]


async def test_the_delivery_loop_waits_quietly_when_there_are_no_sinks(clock):
    dispatcher = dispatch(clock)
    dispatcher.notify(an_alert())  # nobody to tell: not an error
    task = asyncio.create_task(dispatcher.run())
    await settle()
    assert not task.done()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await dispatcher.close()
    assert (dispatcher.sent, dispatcher.dropped) == (0, 0)


async def test_a_sink_that_hangs_does_not_hold_alerts_back_from_the_other_sinks(clock):
    """An unreachable chat server must not delay the page that goes out by another channel."""
    hanging, healthy = HangingSink("hanging"), CollectingSink("healthy")
    dispatcher = dispatch(clock, hanging, healthy)
    task = asyncio.create_task(dispatcher.run())
    try:
        dispatcher.notify(an_alert(code="KILL_SWITCH", severity=Severity.CRITICAL))
        await settle()
        await asyncio.sleep(0.05)
        assert healthy.codes() == ["KILL_SWITCH"]
    finally:
        task.cancel()


# -- shutdown -----------------------------------------------------------------


async def test_closing_delivers_what_is_still_queued_and_closes_every_sink(clock):
    """The last alerts before a shutdown say why the system stopped: they must still go out."""
    first, second = CollectingSink("first"), CollectingSink("second")
    dispatcher = dispatch(clock, first, second)
    dispatcher.notify(an_alert(code="ENGINE_STOPPED"))
    await dispatcher.close()
    assert first.codes() == second.codes() == ["ENGINE_STOPPED"]
    assert (first.closed, second.closed) == (1, 1)


async def test_closing_never_raises_and_one_bad_sink_does_not_stop_the_others_closing(clock, alert_time):
    class BadClose(CollectingSink):
        async def close(self) -> None:
            raise RuntimeError("cannot close")

    bad, good = BadClose("bad", fail=-1), CollectingSink("good")
    dispatcher = dispatch(clock, bad, good)
    dispatcher.notify(an_alert(code="ENGINE_STOPPED"))
    await dispatcher.close()
    assert good.codes() == ["ENGINE_STOPPED"]
    assert good.closed == 1


async def test_closing_is_bounded_when_a_sink_hangs(clock, alert_time):
    """Shutdown must not wait for ever on a dead chat server."""
    hanging = HangingSink("hanging")
    dispatcher = dispatch(clock, hanging)
    dispatcher.notify(an_alert())
    await asyncio.wait_for(dispatcher.close(), timeout=5.0)
    assert hanging.closed == 1


async def test_a_sink_that_hangs_at_shutdown_does_not_cost_the_other_sinks_the_final_alerts(
    clock, alert_time
):
    hanging, healthy = HangingSink("hanging"), CollectingSink("healthy")
    dispatcher = dispatch(clock, hanging, healthy)
    dispatcher.notify(an_alert(code="KILL_SWITCH", severity=Severity.CRITICAL))
    await asyncio.wait_for(dispatcher.close(), timeout=5.0)
    assert healthy.codes() == ["KILL_SWITCH"]


# -- reloading limits -----------------------------------------------------------


async def test_reloaded_limits_apply_to_later_alerts_and_the_sinks_stay_as_they_were(clock):
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, max_per_minute=1, dedup_window_s=600.0)
    dispatcher.notify(an_alert(code="A"))
    dispatcher.notify(an_alert(code="B"))  # over the old limit
    dispatcher.update_config(AlertsConfig(max_per_minute=100, dedup_window_s=0.0, sinks=[{"type": "log"}]))
    dispatcher.notify(an_alert(code="B"))  # within the new limit
    dispatcher.notify(an_alert(code="A"))  # a repeat, but collapsing is now off
    await dispatcher.flush()
    assert sink.codes() == ["A", "B", "A"]
    assert dispatcher.sinks == [sink]


async def test_a_tightened_rate_limit_takes_effect_at_once(clock):
    sink = CollectingSink()
    dispatcher = dispatch(clock, sink, max_per_minute=100)
    dispatcher.notify(an_alert(code="A"))
    dispatcher.update_config(AlertsConfig(max_per_minute=1))
    dispatcher.notify(an_alert(code="B"))
    await dispatcher.flush()
    assert sink.codes() == ["A"]


# -- the alert itself ---------------------------------------------------------


def test_alert_text_names_severity_code_message_and_context():
    alert = Alert(T0, Severity.ERROR, "FEED_STALE", "no valid quote", {"symbol": "EUR_USD", "age_s": 12})
    assert alert.text() == "[ERROR] FEED_STALE: no valid quote (age_s=12 symbol=EUR_USD)"


def test_alert_text_omits_empty_context_but_keeps_zero_and_false():
    bare = Alert(T0, Severity.INFO, "STARTED", "engine started")
    assert bare.text() == "[INFO] STARTED: engine started"
    alert = Alert(
        T0, Severity.INFO, "X", "m", {"gone": None, "blank": "", "open_positions": 0, "healthy": False}
    )
    assert alert.text() == "[INFO] X: m (healthy=False open_positions=0)"


def test_the_collecting_notifier_filters_by_severity():
    notifier = CollectingNotifier()
    notifier.notify(an_alert(code="LOW", severity=Severity.INFO))
    notifier.notify(an_alert(code="HIGH", severity=Severity.CRITICAL))
    assert notifier.codes() == ["LOW", "HIGH"]
    assert notifier.codes(Severity.ERROR) == ["HIGH"]
    assert NullNotifier().notify(an_alert()) is None


# ===========================================================================
# alerts: sinks
# ===========================================================================


@pytest.fixture
async def endpoint():
    """A local HTTP endpoint that records what it is sent."""
    server = RecordingApi()
    await server.start()
    yield server
    await server.stop()


@pytest.fixture
async def telegram():
    server = FakeTelegram()
    await server.start()
    yield server
    await server.stop()


CHAT = "-1001234567"


@pytest.fixture
async def bot(telegram):
    sink = TelegramSink(telegram.token, CHAT, base_url=telegram.url)
    yield sink
    await sink.close()


def alert_records(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [record for record in caplog.records if record.name == "tradesys.alerts"]


@pytest.mark.parametrize(
    ("severity", "level"),
    [
        (Severity.DEBUG, logging.DEBUG),
        (Severity.INFO, logging.INFO),
        (Severity.WARNING, logging.WARNING),
        (Severity.ERROR, logging.ERROR),
        (Severity.CRITICAL, logging.CRITICAL),
    ],
)
async def test_the_log_sink_logs_an_alert_at_the_level_of_its_severity(caplog, severity, level):
    caplog.set_level(logging.DEBUG, logger="tradesys.alerts")
    alert = an_alert(severity=severity, symbol="EUR_USD", age_s=12.5)
    await LogSink(Severity.DEBUG).send(alert)
    (record,) = alert_records(caplog)
    assert record.levelno == level
    assert record.getMessage() == alert.text()
    # structured fields for the JSON log
    assert record.alert_code == "FEED_STALE"
    assert record.symbol == "EUR_USD"
    assert record.age_s == 12.5


async def test_context_names_that_collide_with_log_record_fields_do_not_break_the_log_sink(caplog):
    """logging refuses 'extra' keys such as name or message; an alert carrying them must still be logged."""
    caplog.set_level(logging.DEBUG, logger="tradesys.alerts")
    collisions = sorted(set(vars(logging.makeLogRecord({}))) | {"message", "asctime"})
    alert = Alert(
        T0, Severity.WARNING, "ODD", "odd context", {name: f"value-of-{name}" for name in collisions}
    )
    await LogSink().send(alert)
    (record,) = alert_records(caplog)
    assert record.name == "tradesys.alerts"
    assert record.getMessage() == alert.text()
    carried = {value for value in vars(record).values() if isinstance(value, str)}
    assert {f"value-of-{name}" for name in collisions} <= carried  # nothing was lost either


async def test_the_log_sink_closes_without_complaint():
    assert await LogSink().close() is None


# -- Discord ------------------------------------------------------------------


async def test_discord_gets_the_alert_text_as_message_content(endpoint):
    endpoint.replies["/api/webhooks/1/abc"] = (204, None)  # what Discord answers
    sink = DiscordSink(f"{endpoint.url}/api/webhooks/1/abc")
    alert = an_alert(severity=Severity.ERROR, symbol="EUR_USD")
    try:
        await sink.send(alert)
    finally:
        await sink.close()
    (request,) = endpoint.requests
    assert (request["method"], request["path"]) == ("POST", "/api/webhooks/1/abc")
    assert request["body"] == {"content": alert.text()}


async def test_discord_content_is_cut_to_the_services_limit_of_2000_characters(endpoint):
    sink = DiscordSink(f"{endpoint.url}/hook")
    try:
        await sink.send(an_alert(code="LONG", message="x" * 5000, severity=Severity.ERROR))
    finally:
        await sink.close()
    content = endpoint.bodies()[0]["content"]
    assert len(content) <= 2000
    assert content.startswith("[ERROR] LONG: xxx")


@pytest.mark.parametrize("status", [400, 401, 404, 429, 500, 503])
async def test_a_discord_error_answer_is_a_failed_delivery(endpoint, status):
    endpoint.replies["/hook"] = (status, {"message": "nope"})
    sink = DiscordSink(f"{endpoint.url}/hook")
    try:
        with pytest.raises(Exception, match=str(status)):
            await sink.send(an_alert())
    finally:
        await sink.close()


async def test_an_unreachable_http_sink_raises_and_can_be_closed():
    sink = DiscordSink(f"http://127.0.0.1:{free_port()}/hook")
    with pytest.raises(OSError):
        await sink.send(an_alert())
    await sink.close()
    await sink.close()  # closing twice is harmless


# -- generic webhook ------------------------------------------------------------


async def test_the_webhook_gets_a_structured_alert_with_the_bearer_token(endpoint):
    sink = WebhookSink(f"{endpoint.url}/alerts", token="s3cret-webhook-token")
    alert = an_alert(severity=Severity.CRITICAL, symbol="EUR_USD", qty=Decimal("1500.50"), since=T0)
    try:
        await sink.send(alert)
    finally:
        await sink.close()
    (request,) = endpoint.requests
    assert (request["method"], request["path"]) == ("POST", "/alerts")
    assert request["authorization"] == "Bearer s3cret-webhook-token"
    assert request["content_type"] == "application/json"
    body = request["body"]
    assert set(body) == {"ts", "severity", "code", "message", "context"}
    assert parse_ts(body["ts"]) == T0
    assert (body["severity"], body["code"], body["message"]) == ("CRITICAL", "FEED_STALE", alert.message)
    assert body["context"]["symbol"] == "EUR_USD"
    assert Decimal(body["context"]["qty"]) == Decimal("1500.50")  # exact, not a float
    assert parse_ts(body["context"]["since"]) == T0


async def test_a_webhook_without_a_token_sends_no_authorization_header(endpoint):
    sink = WebhookSink(f"{endpoint.url}/alerts")
    try:
        await sink.send(an_alert())
    finally:
        await sink.close()
    assert endpoint.requests[0]["authorization"] is None


async def test_a_webhook_error_answer_is_a_failed_delivery(endpoint):
    endpoint.replies["/alerts"] = (502, "<html>Bad Gateway</html>")
    sink = WebhookSink(f"{endpoint.url}/alerts")
    try:
        with pytest.raises(Exception, match="502"):
            await sink.send(an_alert())
    finally:
        await sink.close()


# -- e-mail ---------------------------------------------------------------------


class FakeSmtp:
    """Stands in for smtplib.SMTP: records the conversation instead of having one."""

    sessions: list[FakeSmtp]
    refuse_connection = False
    refuse_message = False

    def __init__(self, host: str, port: int, timeout: float | None = None) -> None:
        if type(self).refuse_connection:
            raise ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")
        self.host, self.port, self.timeout = host, port, timeout
        self.steps: list[Any] = []
        self.message: Any = None
        self.thread = threading.current_thread()
        type(self).sessions.append(self)

    def __enter__(self) -> FakeSmtp:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.steps.append("quit")

    def starttls(self, **_kwargs: Any) -> None:
        self.steps.append("starttls")

    def login(self, user: str, password: str) -> None:
        self.steps.append(("login", user, password))

    def send_message(self, message: Any) -> None:
        if type(self).refuse_message:
            raise smtplib.SMTPRecipientsRefused({"ops@example.com": (550, b"no such user")})
        self.steps.append("send")
        self.message = message


@pytest.fixture
def smtp(monkeypatch: pytest.MonkeyPatch) -> type[FakeSmtp]:
    class Session(FakeSmtp):
        sessions: list[FakeSmtp] = []

    monkeypatch.setattr(smtplib, "SMTP", Session)
    return Session


def mail_config(**overrides: Any) -> EmailSinkConfig:
    settings: dict[str, Any] = {
        "host": "smtp.example.com",
        "sender": "tradesys@example.com",
        "recipients": ["ops@example.com", "oncall@example.com"],
    }
    return EmailSinkConfig(**{**settings, **overrides})


async def test_an_email_names_the_alert_in_the_subject_and_carries_its_text(smtp):
    alert = an_alert(
        code="KILL_SWITCH", message="kill switch engaged", severity=Severity.CRITICAL, by="operator"
    )
    await EmailSink(mail_config(port=2525), "mailer", "hunter2").send(alert)
    (session,) = smtp.sessions
    assert (session.host, session.port) == ("smtp.example.com", 2525)
    message = session.message
    assert message["From"] == "tradesys@example.com"
    assert message["To"] == "ops@example.com, oncall@example.com"
    assert "KILL_SWITCH" in message["Subject"] and "CRITICAL" in message["Subject"]
    assert message.get_content().strip() == alert.text()


async def test_email_credentials_are_only_sent_after_starttls(smtp):
    await EmailSink(mail_config(starttls=True), "mailer", "hunter2").send(an_alert())
    assert smtp.sessions[0].steps == ["starttls", ("login", "mailer", "hunter2"), "send", "quit"]


async def test_email_without_starttls_or_credentials_just_sends(smtp):
    await EmailSink(mail_config(starttls=False), None, None).send(an_alert())
    assert smtp.sessions[0].steps == ["send", "quit"]


async def test_smtp_runs_off_the_event_loop_with_a_timeout(smtp):
    """SMTP is blocking I/O: it must not stall the engine's loop, nor hang for ever on a dead server."""
    await EmailSink(mail_config(), None, None).send(an_alert())
    session = smtp.sessions[0]
    assert session.thread is not threading.current_thread()
    assert session.timeout is not None and 0 < session.timeout <= 60


async def test_an_smtp_failure_is_a_failed_delivery(smtp):
    smtp.refuse_message = True
    with pytest.raises(smtplib.SMTPException):
        await EmailSink(mail_config(), None, None).send(an_alert())
    smtp.refuse_message = False
    smtp.refuse_connection = True
    with pytest.raises(OSError):
        await EmailSink(mail_config(), None, None).send(an_alert())


def test_email_is_for_errors_and_worse_unless_configured_otherwise():
    assert EmailSink(mail_config(), None, None).min_severity == Severity.ERROR
    assert EmailSink(mail_config(min_severity="critical"), None, None).min_severity == Severity.CRITICAL


# -- Telegram: alerts -----------------------------------------------------------


async def test_telegram_sends_the_alert_text_to_the_configured_chat(telegram, bot):
    alert = an_alert(severity=Severity.ERROR, symbol="EUR_USD")
    await bot.send(alert)
    (said,) = telegram.said
    assert str(said["chat_id"]) == CHAT
    assert said["text"] == alert.text()
    assert telegram.unknown == []


async def test_a_telegram_message_is_cut_to_the_services_limit_of_4096_characters(telegram, bot):
    await bot.send(an_alert(code="LONG", message="x" * 10_000, severity=Severity.ERROR))
    text = telegram.texts()[0]
    assert len(text) <= 4096
    assert text.startswith("[ERROR] LONG: xxx")


async def test_a_refused_bot_token_is_a_failed_delivery(telegram):
    sink = TelegramSink("0000:WRONG", CHAT, base_url=telegram.url)
    try:
        with pytest.raises(Exception, match="401"):
            await sink.send(an_alert())
    finally:
        await sink.close()
    assert telegram.said == []


async def test_a_telegram_error_answer_is_a_failed_delivery(telegram, bot):
    telegram.fail["sendMessage"] = [429]
    with pytest.raises(Exception, match="429"):
        await bot.send(an_alert())
    await bot.send(an_alert())  # and the sink is usable afterwards
    assert len(telegram.said) == 1


# -- Telegram: operator commands ------------------------------------------------


class Commands:
    """Stands in for the engine's command handler."""

    def __init__(self, reply: str | Exception = "done") -> None:
        self.reply = reply
        self.calls: list[tuple[str, list[str]]] = []

    async def __call__(self, command: str, args: list[str]) -> str:
        self.calls.append((command, args))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


async def test_a_command_from_the_configured_chat_is_run_and_answered(telegram, bot):
    telegram.message("/halt strategy trend", int(CHAT))
    commands = Commands("halted trend")
    assert await bot.poll_commands(commands, wait_s=0) == 1
    assert commands.calls == [("halt", ["strategy", "trend"])]
    (said,) = telegram.said
    assert str(said["chat_id"]) == CHAT
    assert said["text"] == "halted trend"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("/status", ("status", [])),
        ("/STATUS", ("status", [])),
        ("  /status  ", ("status", [])),
        ("/status@tradesys_bot", ("status", [])),  # how Telegram addresses a bot in a group
        ("/Halt Strategy Trend_1", ("halt", ["Strategy", "Trend_1"])),  # arguments keep their case
        ("/kill   too   many   spaces", ("kill", ["too", "many", "spaces"])),
    ],
)
async def test_command_text_is_split_into_a_lower_case_name_and_arguments(telegram, bot, text, expected):
    telegram.message(text, CHAT)
    commands = Commands()
    await bot.poll_commands(commands, wait_s=0)
    assert commands.calls == [expected]


@pytest.mark.parametrize(
    "update",
    [
        {"message": {"text": "/kill", "chat": {"id": 999}}},  # somebody else's chat
        {"message": {"text": "/kill", "chat": {"id": int(CHAT + "0")}}},  # an id that merely starts like ours
        {"message": {"text": "/kill", "chat": {"id": int(CHAT[1:])}}},  # ours without the sign
        {"message": {"text": "/kill", "chat": {}}},
        {"message": {"text": "/kill"}},
        {
            "message": {"text": "/kill", "chat": {"id": 999}, "from": {"id": int(CHAT)}}
        },  # sender id is not chat id
        {"edited_message": {"text": "/kill", "chat": {"id": int(CHAT)}}},
        {"channel_post": {"text": "/kill", "chat": {"id": int(CHAT)}}},
        {"message": {"text": "kill", "chat": {"id": int(CHAT)}}},  # not a command
        {"message": {"text": "please /kill", "chat": {"id": int(CHAT)}}},
        {"message": {"caption": "/kill", "chat": {"id": int(CHAT)}}},  # a photo caption is not a command
        {"message": {"text": "", "chat": {"id": int(CHAT)}}},
        {"message": {"chat": {"id": int(CHAT)}}},
        {"message": None},
        {},
    ],
)
async def test_everything_but_a_command_from_the_configured_chat_is_dropped_silently(telegram, bot, update):
    """Knowing the bot's name must give nobody control - and must not even earn a reply."""
    telegram.push(update)
    commands = Commands()
    assert await bot.poll_commands(commands, wait_s=0) == 0
    assert commands.calls == []
    assert telegram.said == []


async def test_an_update_is_acknowledged_and_never_run_twice(telegram, bot):
    """The next poll asks for updates after the last one seen, ignored ones included."""
    seen = telegram.message("/flatten", CHAT)
    ignored = telegram.message("/flatten", 999)
    commands = Commands()
    await bot.poll_commands(commands, wait_s=0)
    await bot.poll_commands(commands, wait_s=0)
    assert commands.calls == [("flatten", [])]
    assert telegram.polls[1]["offset"] == max(seen, ignored) + 1
    assert telegram.pending == []


async def test_several_commands_in_one_poll_run_in_order(telegram, bot):
    for text in ("/halt", "/status", "/resume"):
        telegram.message(text, CHAT)
    commands = Commands()
    assert await bot.poll_commands(commands, wait_s=0) == 3
    assert [name for name, _ in commands.calls] == ["halt", "status", "resume"]


async def test_a_command_that_fails_is_answered_with_the_error_and_the_channel_survives(telegram, bot):
    telegram.message("/resume", CHAT)
    telegram.message("/status", CHAT)
    commands = Commands(RuntimeError("no such halt"))
    assert await bot.poll_commands(commands, wait_s=0) == 2
    assert len(commands.calls) == 2
    assert all("no such halt" in text for text in telegram.texts())


async def test_a_reply_that_cannot_be_sent_does_not_stop_command_processing(telegram, bot):
    telegram.fail["sendMessage"] = [500]
    telegram.message("/halt", CHAT)
    telegram.message("/status", CHAT)
    commands = Commands()
    assert await bot.poll_commands(commands, wait_s=0) == 2
    assert [name for name, _ in commands.calls] == ["halt", "status"]
    assert len(telegram.said) == 1  # the second reply went out


async def test_a_poll_without_updates_runs_nothing(telegram, bot):
    assert await bot.poll_commands(Commands(), wait_s=0) == 0
    assert telegram.polls[0]["timeout"] == 0


async def test_a_failed_poll_raises_so_that_the_listener_can_back_off(telegram, bot):
    telegram.fail["getUpdates"] = [502]
    with pytest.raises(Exception, match="502"):
        await bot.poll_commands(Commands(), wait_s=0)


async def test_a_lone_slash_is_ignored_and_the_commands_after_it_still_run(telegram, bot):
    telegram.message("/", CHAT)
    telegram.message("/status", CHAT)
    commands = Commands()
    assert await bot.poll_commands(commands, wait_s=0) == 1
    assert commands.calls == [("status", [])]


# -- Telegram: commands that must not run ---------------------------------------

NOW = 1_800_000_000


@pytest.fixture
async def dated_bot(telegram):
    sink = TelegramSink(telegram.token, CHAT, base_url=telegram.url, now=lambda: float(NOW))
    yield sink
    await sink.close()


@pytest.mark.parametrize("command", ["/resume", "/flatten", "/reload", "/reinstate trend", "/status"])
async def test_a_command_sent_while_nobody_was_listening_is_not_run_later(telegram, dated_bot, command):
    """A /resume typed during an outage was a decision about a situation that has since passed."""
    telegram.message(command, CHAT, date=NOW - 3600)
    commands = Commands()
    assert await dated_bot.poll_commands(commands, wait_s=0) == 0
    assert commands.calls == []
    (said,) = telegram.texts()
    assert said.startswith(f"ignored {command.split()[0]}:")
    assert await dated_bot.poll_commands(commands, wait_s=0) == 0  # acknowledged: not offered again
    assert len(telegram.texts()) == 1


@pytest.mark.parametrize(
    ("command", "expected"),
    [("/kill flatten margin call", ("kill", ["flatten", "margin", "call"])), ("/halt", ("halt", []))],
)
async def test_a_late_kill_or_halt_is_still_honoured(telegram, dated_bot, command, expected):
    """Stopping is right at any time - like a kill file dropped while the engine was down."""
    telegram.message(command, CHAT, date=NOW - 86_400)
    commands = Commands()
    assert await dated_bot.poll_commands(commands, wait_s=0) == 1
    assert commands.calls == [expected]


@pytest.mark.parametrize("date", [NOW - 119, NOW, NOW + 30, None, "yesterday", True])
async def test_a_recent_command_or_one_without_a_usable_date_is_run(telegram, dated_bot, date):
    telegram.message("/resume", CHAT, **({} if date is None else {"date": date}))
    commands = Commands()
    assert await dated_bot.poll_commands(commands, wait_s=0) == 1
    assert commands.calls == [("resume", [])]


async def test_late_and_fresh_commands_in_one_batch_are_told_apart(telegram, dated_bot):
    telegram.message("/resume", CHAT, date=NOW - 600)
    telegram.message("/flatten", CHAT, date=NOW - 500)
    telegram.message("/status", CHAT, date=NOW - 2)
    commands = Commands("all good")
    assert await dated_bot.poll_commands(commands, wait_s=0) == 1
    assert commands.calls == [("status", [])]
    answer, notice = telegram.texts()
    assert answer == "all good"
    assert notice.startswith("ignored /resume, /flatten:")


async def test_a_command_addressed_to_another_bot_in_the_chat_is_not_ours(telegram, bot):
    await bot.identify()
    telegram.message("/kill@some_other_bot", CHAT)
    telegram.message("/status@Tradesys_Bot", CHAT)
    telegram.message("/status", CHAT)
    commands = Commands()
    assert await bot.poll_commands(commands, wait_s=0) == 2
    assert commands.calls == [("status", []), ("status", [])]


async def test_the_listener_asks_for_its_own_name_and_works_without_an_answer(telegram, bot, alert_time):
    telegram.fail["getMe"] = [500]
    telegram.message("/status", CHAT)
    commands = Commands("all good")
    task = asyncio.create_task(bot.listen(commands))
    for _ in range(500):
        if telegram.said:
            break
        await asyncio.sleep(0.002)
    telegram.message("/kill@some_other_bot", CHAT)  # by the second round the name is known
    telegram.message("/status", CHAT)
    for _ in range(500):
        if len(telegram.said) == 2:
            break
        await asyncio.sleep(0.002)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert commands.calls == [("status", []), ("status", [])]
    assert telegram.unknown == []


async def test_the_listener_keeps_polling_after_a_failure_until_cancelled(telegram, bot, alert_time):
    telegram.fail["getUpdates"] = [500, 500]
    telegram.message("/status", CHAT)
    commands = Commands("all good")
    task = asyncio.create_task(bot.listen(commands))
    for _ in range(500):
        if telegram.said:
            break
        await asyncio.sleep(0.002)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert commands.calls == [("status", [])]
    assert telegram.texts() == ["all good"]
    assert len(alert_time.pauses) >= 2 and all(pause > 0 for pause in alert_time.pauses[:2])  # it backed off


async def test_an_idle_long_poll_ends_normally_with_no_commands(monkeypatch):
    """Run 100x faster than real time: the service holds an idle poll for the requested wait."""
    scale = 0.01
    real_timeout = aiohttp.ClientTimeout
    monkeypatch.setattr(
        alerts_module,
        "aiohttp",
        ModuleProxy(aiohttp, ClientTimeout=lambda total: real_timeout(total=total * scale)),
    )
    server = FakeTelegram(seconds_per_second=scale)
    await server.start()
    sink = TelegramSink(server.token, CHAT, base_url=server.url)
    try:
        assert await sink.poll_commands(Commands()) == 0  # the default wait, as the listener uses it
    finally:
        await sink.close()
        await server.stop()


# -- building sinks from configuration -------------------------------------------


def sinks_config(*sinks: dict[str, Any]) -> AlertsConfig:
    return AlertsConfig(sinks=list(sinks))


def test_the_default_configuration_alerts_to_the_log_only():
    (sink,) = build_sinks(AlertsConfig(), env={})
    assert isinstance(sink, LogSink)
    assert sink.min_severity == Severity.INFO


async def test_every_configured_sink_is_built_in_order_with_its_severity_floor():
    env = {
        "TELEGRAM_BOT_TOKEN": "1:abc",
        "TELEGRAM_CHAT_ID": "42",
        "DISCORD_WEBHOOK_URL": "http://127.0.0.1:9/discord",
        "HOOK_URL": "http://127.0.0.1:9/hook",
        "HOOK_TOKEN": "t0ken",
        "SMTP_USER": "mailer",
        "SMTP_PASSWORD": "hunter2",
    }
    cfg = sinks_config(
        {"type": "log", "min_severity": "debug"},
        {"type": "telegram", "min_severity": "WARNING"},
        {"type": "discord", "min_severity": "error"},
        {"type": "webhook", "url_env": "HOOK_URL", "token_env": "HOOK_TOKEN", "min_severity": "critical"},
        {
            "type": "email",
            "host": "smtp.example.com",
            "sender": "a@example.com",
            "recipients": ["b@example.com"],
            "username_env": "SMTP_USER",
            "password_env": "SMTP_PASSWORD",
        },
    )
    sinks = build_sinks(cfg, env=env)
    try:
        assert [type(sink) for sink in sinks] == [LogSink, TelegramSink, DiscordSink, WebhookSink, EmailSink]
        assert [sink.min_severity for sink in sinks] == [
            Severity.DEBUG,
            Severity.WARNING,
            Severity.ERROR,
            Severity.CRITICAL,
            Severity.ERROR,
        ]
        assert [sink.name for sink in sinks] == ["log", "telegram", "discord", "webhook", "email"]
    finally:
        for sink in sinks:
            await sink.close()


FULL_ENV = {
    "TELEGRAM_BOT_TOKEN": "1:abc",
    "TELEGRAM_CHAT_ID": "42",
    "DISCORD_WEBHOOK_URL": "http://127.0.0.1:9/discord",
    "HOOK_URL": "http://127.0.0.1:9/hook",
    "HOOK_TOKEN": "t0ken",
    "SMTP_USER": "mailer",
    "SMTP_PASSWORD": "hunter2",
}
MAIL = {
    "type": "email",
    "host": "smtp.example.com",
    "sender": "a@example.com",
    "recipients": ["b@example.com"],
}


@pytest.mark.parametrize(
    ("sink", "variable"),
    [
        ({"type": "telegram"}, "TELEGRAM_BOT_TOKEN"),
        ({"type": "telegram"}, "TELEGRAM_CHAT_ID"),
        ({"type": "telegram", "bot_token_env": "HOOK_TOKEN", "chat_id_env": "MY_CHAT"}, "MY_CHAT"),
        ({"type": "discord"}, "DISCORD_WEBHOOK_URL"),
        ({"type": "webhook", "url_env": "HOOK_URL"}, "HOOK_URL"),
        ({"type": "webhook", "url_env": "HOOK_URL", "token_env": "HOOK_TOKEN"}, "HOOK_TOKEN"),
        ({**MAIL, "username_env": "SMTP_USER", "password_env": "SMTP_PASSWORD"}, "SMTP_USER"),
        ({**MAIL, "username_env": "SMTP_USER", "password_env": "SMTP_PASSWORD"}, "SMTP_PASSWORD"),
    ],
)
@pytest.mark.parametrize("value", [None, "", "   "], ids=["unset", "empty", "blank"])
def test_a_sink_whose_credentials_are_missing_stops_the_start_up(sink, variable, value):
    """A hands-free system that silently cannot reach its operator is worse than none."""
    env = dict(FULL_ENV)
    if value is None:
        env.pop(variable, None)
    else:
        env[variable] = value
    with pytest.raises(ConfigError, match=variable):
        build_sinks(sinks_config(sink), env=env)


async def test_optional_credentials_may_be_left_out(endpoint, smtp):
    """A webhook needs no token and a relay needs no login - when none is configured."""
    hook, mail = build_sinks(
        sinks_config({"type": "webhook", "url_env": "HOOK_URL"}, MAIL),
        env={"HOOK_URL": f"{endpoint.url}/alerts"},
    )
    try:
        await hook.send(an_alert())
        await mail.send(an_alert(severity=Severity.ERROR))
    finally:
        await hook.close()
    assert endpoint.requests[0]["authorization"] is None
    assert not any(isinstance(step, tuple) and step[0] == "login" for step in smtp.sessions[0].steps)


async def test_built_sinks_use_the_values_from_the_environment(endpoint, smtp):
    env = {
        "HOOK_URL": f"{endpoint.url}/alerts",
        "HOOK_TOKEN": " t0ken ",
        "SMTP_USER": "mailer",
        "SMTP_PASSWORD": "pw",
    }
    hook, mail = build_sinks(
        sinks_config(
            {"type": "webhook", "url_env": "HOOK_URL", "token_env": "HOOK_TOKEN"},
            {**MAIL, "username_env": "SMTP_USER", "password_env": "SMTP_PASSWORD"},
        ),
        env=env,
    )
    try:
        await hook.send(an_alert())
        await mail.send(an_alert(severity=Severity.ERROR))
    finally:
        await hook.close()
    assert endpoint.requests[0]["authorization"] == "Bearer t0ken"  # stray whitespace is not part of a secret
    assert ("login", "mailer", "pw") in smtp.sessions[0].steps


def test_sinks_are_built_from_the_process_environment_by_default(monkeypatch):
    monkeypatch.delenv("DISCORD_WEBHOOK_URL", raising=False)
    with pytest.raises(ConfigError, match="DISCORD_WEBHOOK_URL"):
        build_sinks(sinks_config({"type": "discord"}))
    monkeypatch.setenv("DISCORD_WEBHOOK_URL", "http://127.0.0.1:9/discord")
    (sink,) = build_sinks(sinks_config({"type": "discord"}))
    assert isinstance(sink, DiscordSink)


# ===========================================================================
# structured logging
# ===========================================================================


class Lines(logging.Handler):
    """Keeps every formatted line."""

    def __init__(self, formatter: logging.Formatter) -> None:
        super().__init__()
        self.setFormatter(formatter)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


class Captured:
    def __init__(self, logger: logging.Logger, handler: Lines) -> None:
        self.log = logger
        self.lines = handler.lines

    def last(self) -> dict[str, Any]:
        return json.loads(self.lines[-1])


def _capture(name: str, formatter: logging.Formatter):
    logger = logging.getLogger(name)
    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    handler = Lines(formatter)
    logger.addHandler(handler)
    try:
        yield Captured(logger, handler)
    finally:
        logger.removeHandler(handler)


@pytest.fixture
def json_log():
    yield from _capture("tradesys.tests.json", JsonFormatter())


@pytest.fixture
def text_log():
    yield from _capture("tradesys.tests.text", TextFormatter())


def test_a_json_log_line_is_one_object_with_time_level_logger_and_message(json_log):
    before = datetime.now(UTC)
    json_log.log.warning("order %s rejected: %s", "ts-E-1", "INSUFFICIENT_MARGIN")
    after = datetime.now(UTC)
    (line,) = json_log.lines
    assert "\n" not in line
    payload = json.loads(line)
    assert payload["level"] == "WARNING"
    assert payload["logger"] == "tradesys.tests.json"
    assert payload["msg"] == "order ts-E-1 rejected: INSUFFICIENT_MARGIN"
    assert before - timedelta(seconds=1) <= parse_ts(payload["ts"]) <= after + timedelta(seconds=1)


def test_extra_fields_become_top_level_keys(json_log):
    json_log.log.info("filled", extra={"order_id": "ts-E-1", "symbol": "EUR_USD", "qty": 1000})
    payload = json_log.last()
    assert (payload["order_id"], payload["symbol"], payload["qty"]) == ("ts-E-1", "EUR_USD", 1000)


def test_identifiers_bound_with_log_context_are_on_every_record_inside_the_block(json_log):
    """A grep on a correlation id must return the whole story of one decision."""
    json_log.log.info("before")
    with log_context(correlation_id="c-123", strategy_id="trend", symbol="EUR_USD", book="live"):
        json_log.log.info("intent")
        json_log.log.info("order", extra={"order_id": "ts-E-1"})
    json_log.log.info("after")
    before, intent, order, after = (json.loads(line) for line in json_log.lines)
    for payload in (intent, order):
        assert payload["correlation_id"] == "c-123"
        assert (payload["strategy_id"], payload["symbol"], payload["book"]) == ("trend", "EUR_USD", "live")
    assert order["order_id"] == "ts-E-1" and "order_id" not in intent
    for payload in (before, after):
        assert not set(CONTEXT_FIELDS) & set(payload)


def test_nested_contexts_add_to_the_outer_one_and_are_undone_on_exit(json_log):
    with log_context(correlation_id="outer", symbol="EUR_USD"):
        with log_context(correlation_id="inner", order_id="ts-E-1"):
            json_log.log.info("inside")
        json_log.log.info("outside")
    inside, outside = (json.loads(line) for line in json_log.lines)
    assert (inside["correlation_id"], inside["symbol"], inside["order_id"]) == ("inner", "EUR_USD", "ts-E-1")
    assert (outside["correlation_id"], outside["symbol"]) == ("outer", "EUR_USD")
    assert "order_id" not in outside


def test_an_unknown_identifier_does_not_erase_a_known_one(json_log):
    """None or '' means 'not known here': the outer value stays on the record."""
    with log_context(symbol="EUR_USD", book="live"), log_context(symbol=None, book=""):
        json_log.log.info("still known")
    payload = json_log.last()
    assert (payload["symbol"], payload["book"]) == ("EUR_USD", "live")


def test_the_context_is_restored_when_the_block_raises(json_log):
    with pytest.raises(RuntimeError), log_context(correlation_id="doomed"):
        raise RuntimeError("boom")
    json_log.log.info("afterwards")
    assert "correlation_id" not in json_log.last()


def test_an_explicit_extra_field_wins_over_the_bound_context(json_log):
    with log_context(symbol="EUR_USD"):
        json_log.log.info("cross", extra={"symbol": "GBP_USD"})
    assert json_log.last()["symbol"] == "GBP_USD"


async def test_the_log_context_is_local_to_a_task(json_log):
    """Two decisions in flight at once must not swap identifiers."""

    async def decide(correlation_id: str) -> None:
        with log_context(correlation_id=correlation_id):
            await asyncio.sleep(0)
            json_log.log.info("step one of %s", correlation_id)
            await asyncio.sleep(0)
            json_log.log.info("step two of %s", correlation_id)

    await asyncio.gather(decide("c-1"), decide("c-2"), decide("c-3"))
    assert len(json_log.lines) == 6
    for line in json_log.lines:
        payload = json.loads(line)
        assert payload["msg"].endswith(payload["correlation_id"])


def test_fields_cannot_forge_the_records_own_time_level_logger_or_message(json_log):
    forged = {"ts": "1999-01-01T00:00:00Z", "level": "DEBUG", "logger": "someone.else", "exc": "nothing"}
    with log_context(level="TRACE", logger="context.logger"):
        json_log.log.error("real message", extra=forged)
    payload = json_log.last()
    assert payload["level"] == "ERROR"
    assert payload["logger"] == "tradesys.tests.json"
    assert payload["msg"] == "real message"
    assert parse_ts(payload["ts"]).year >= 2024


def test_domain_values_in_fields_are_written_losslessly(json_log):
    json_log.log.info(
        "fill",
        extra={
            "price": Decimal("1.08345"),
            "at": T0,
            "side": Side.BUY,
            "path": Path("/var/lib/tradesys"),
            "nested": {"qty": Decimal("0.10"), "tags": ("a", "b")},
            "nan": float("nan"),
        },
    )
    payload = json_log.last()
    assert payload["price"] == "1.08345"  # a string, never a rounded float
    assert parse_ts(payload["at"]) == T0
    assert payload["side"] == "BUY"
    assert payload["path"] == "/var/lib/tradesys"
    assert payload["nested"] == {"qty": "0.10", "tags": ["a", "b"]}
    assert payload["nan"] is None  # NaN is not JSON


def test_a_value_that_cannot_be_serialised_does_not_lose_the_record(json_log):
    class Opaque:
        def __repr__(self) -> str:
            return "<Opaque thing>"

    json_log.log.info("odd", extra={"thing": Opaque(), "inside": {"deep": [Opaque()]}})
    payload = json_log.last()
    assert payload["msg"] == "odd"
    assert payload["thing"] == "<Opaque thing>"
    assert "Opaque thing" in str(payload["inside"])


@pytest.mark.parametrize("formatter", [JsonFormatter(), TextFormatter()], ids=["json", "text"])
def test_a_naive_datetime_in_a_field_does_not_lose_the_record(formatter):
    record = logging.makeLogRecord(
        {"name": "tradesys.x", "levelno": logging.INFO, "levelname": "INFO", "msg": "m"}
    )
    record.seen_at = datetime(2026, 3, 10, 9, 0)  # no tzinfo
    line = formatter.format(record)
    assert "2026-03-10" in line


def test_an_exception_is_logged_with_its_traceback_on_the_same_line(json_log):
    try:
        raise ValueError("price went backwards")
    except ValueError:
        json_log.log.exception("bar rejected")
    (line,) = json_log.lines
    assert "\n" not in line
    payload = json.loads(line)
    assert payload["msg"] == "bar rejected"
    assert "ValueError: price went backwards" in payload["exc"]
    assert "Traceback" in payload["exc"]


def test_messages_keep_newlines_and_non_ascii_text_without_breaking_the_line_format(json_log):
    json_log.log.info("spread 0.8 pips → 1.2 pips\nsecond line ✓")
    (line,) = json_log.lines
    assert "\n" not in line
    assert "→" in line  # readable, not \\u-escaped
    assert json.loads(line)["msg"] == "spread 0.8 pips → 1.2 pips\nsecond line ✓"


def test_the_text_format_shows_the_same_information_for_a_terminal(text_log):
    with log_context(correlation_id="c-9"):
        text_log.log.warning("stop moved to %s", "1.0800", extra={"symbol": "EUR_USD"})
    (line,) = text_log.lines
    assert "WARNING" in line and "tradesys.tests.text" in line and "stop moved to 1.0800" in line
    assert "correlation_id=c-9" in line and "symbol=EUR_USD" in line
    text_log.log.info("plain")
    assert text_log.lines[-1].endswith("tradesys.tests.text: plain")


def test_the_text_format_appends_the_traceback(text_log):
    try:
        raise KeyError("EUR_USD")
    except KeyError:
        text_log.log.exception("lookup failed")
    assert "lookup failed" in text_log.lines[0]
    assert "KeyError: 'EUR_USD'" in text_log.lines[0]


def file_lines(path: Path) -> list[dict[str, Any]]:
    for handler in logging.getLogger().handlers:
        handler.flush()
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_setup_logging_writes_json_lines_to_stderr_and_to_the_log_file(root_logging, tmp_path, capsys):
    log_file = tmp_path / "logs" / "nested" / "engine.log"  # the directory does not exist yet
    setup_logging("INFO", file=log_file)
    with log_context(correlation_id="c-1"):
        logging.getLogger("tradesys.engine").info("started", extra={"book": "paper"})
    (payload,) = file_lines(log_file)
    assert (payload["msg"], payload["level"], payload["logger"]) == ("started", "INFO", "tradesys.engine")
    assert (payload["correlation_id"], payload["book"]) == ("c-1", "paper")
    stderr = capsys.readouterr().err.strip().splitlines()
    assert json.loads(stderr[-1]) == payload


@pytest.mark.parametrize(
    ("level", "kept"), [("DEBUG", ["d", "i", "w"]), ("info", ["i", "w"]), ("WARNING", ["w"]), ("ERROR", [])]
)
def test_setup_logging_honours_the_level(root_logging, tmp_path, level, kept):
    log_file = tmp_path / "engine.log"
    setup_logging(level, file=log_file)
    log = logging.getLogger("tradesys.engine")
    log.debug("d")
    log.info("i")
    log.warning("w")
    assert [payload["msg"] for payload in file_lines(log_file)] == kept


def test_setting_logging_up_again_replaces_the_handlers_instead_of_doubling_every_line(
    root_logging, tmp_path
):
    log_file = tmp_path / "engine.log"
    setup_logging("INFO", file=log_file)
    setup_logging("INFO", file=log_file)
    logging.getLogger("tradesys.engine").info("once")
    assert [payload["msg"] for payload in file_lines(log_file)] == ["once"]


def test_setup_logging_can_write_text_for_a_terminal(root_logging, capsys):
    setup_logging("INFO", json_format=False)
    logging.getLogger("tradesys.engine").info("hello operator", extra={"symbol": "EUR_USD"})
    line = capsys.readouterr().err.strip().splitlines()[-1]
    assert "hello operator" in line and "symbol=EUR_USD" in line
    with pytest.raises(ValueError):
        json.loads(line)


def test_the_log_file_rotates_by_size_and_keeps_a_bounded_number_of_old_files(root_logging, tmp_path):
    """A log that grows without bound fills the disk the audit trail lives on."""
    log_file = tmp_path / "engine.log"
    setup_logging("INFO", file=log_file, max_bytes=2_000, backups=2)
    log = logging.getLogger("tradesys.engine")
    for i in range(400):
        log.info("line %04d %s", i, "x" * 60)
    for handler in root_logging.handlers:
        handler.flush()
    files = sorted(path.name for path in tmp_path.iterdir())
    assert files == ["engine.log", "engine.log.1", "engine.log.2"]
    assert all(path.stat().st_size <= 2_000 for path in tmp_path.iterdir())
    assert json.loads(log_file.read_text(encoding="utf-8").splitlines()[-1])["msg"].startswith("line 0399")


def test_python_warnings_end_up_in_the_log(root_logging, tmp_path):
    log_file = tmp_path / "engine.log"
    setup_logging("INFO", file=log_file)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.warn("this API is deprecated", DeprecationWarning, stacklevel=1)
    assert any("this API is deprecated" in payload["msg"] for payload in file_lines(log_file))


# ===========================================================================
# process files: instance lock, heartbeat, kill file
# ===========================================================================


def test_a_second_engine_cannot_take_the_lock_and_learns_who_holds_it(tmp_path):
    """Two engines must never write the same state store."""
    path = tmp_path / "var" / LOCK_FILE  # the directory is created on demand
    first = ProcessLock(path)
    first.acquire()
    try:
        with pytest.raises(AlreadyRunning, match=str(os.getpid())):
            ProcessLock(path).acquire()
        assert path.read_text(encoding="utf-8") == str(os.getpid())  # the loser did not scribble on it
    finally:
        first.release()


def test_a_released_lock_can_be_taken_again(tmp_path):
    path = tmp_path / LOCK_FILE
    first = ProcessLock(path)
    first.acquire()
    first.release()
    first.release()  # releasing twice is harmless
    second = ProcessLock(path)
    second.acquire()
    second.release()


def test_the_lock_is_released_when_its_block_ends_even_with_an_error(tmp_path):
    path = tmp_path / LOCK_FILE
    with pytest.raises(RuntimeError), ProcessLock(path):
        with pytest.raises(AlreadyRunning):
            ProcessLock(path).acquire()
        raise RuntimeError("engine crashed")
    with ProcessLock(path):
        pass


def test_a_lock_file_left_behind_by_a_dead_engine_does_not_block_the_next_start(tmp_path):
    """Only a live holder counts: after a crash the watchdog must be able to start a new engine."""
    path = tmp_path / LOCK_FILE
    path.write_text("999999", encoding="utf-8")  # pid of an engine that no longer exists
    with ProcessLock(path):
        assert path.read_text(encoding="utf-8") == str(os.getpid())


def test_already_running_is_an_error_the_cli_reports_cleanly():
    assert issubclass(AlreadyRunning, TradesysError)


def test_where_there_are_no_file_locks_the_lock_says_where_the_engine_can_run(tmp_path, monkeypatch):
    """Windows outside WSL has no ``fcntl``: a clear refusal, not an import error."""
    monkeypatch.setitem(sys.modules, "fcntl", None)  # makes ``import fcntl`` fail as it does there
    path = tmp_path / "var" / LOCK_FILE
    with pytest.raises(UnsupportedPlatform, match=r"Linux or macOS.*WSL 2 or the container image"):
        ProcessLock(path).acquire()
    assert not path.exists() and not path.parent.exists()  # refused before anything was created
    assert issubclass(UnsupportedPlatform, TradesysError)


def test_a_lock_held_by_another_process_is_respected_and_freed_when_that_process_dies(tmp_path):
    """The real thing: a second operating-system process, then its death without clean-up."""
    path = tmp_path / LOCK_FILE
    holder = (
        "import pathlib, sys, time\n"
        "from tradesys.ops.process import ProcessLock\n"
        "lock = ProcessLock(pathlib.Path(sys.argv[1]))\n"
        "lock.acquire()\n"
        "print('locked', flush=True)\n"
        "time.sleep(60)\n"
    )
    child = subprocess.Popen([sys.executable, "-c", holder, str(path)], stdout=subprocess.PIPE, text=True)
    try:
        assert child.stdout is not None
        assert child.stdout.readline().strip() == "locked"
        with pytest.raises(AlreadyRunning, match=str(child.pid)):
            ProcessLock(path).acquire()
        child.kill()
        child.wait(timeout=10)
        with ProcessLock(path):
            assert path.read_text(encoding="utf-8") == str(os.getpid())
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)
        if child.stdout is not None:
            child.stdout.close()


def test_an_atomic_write_replaces_the_file_and_leaves_nothing_else_behind(tmp_path):
    path = tmp_path / "state.json"
    write_atomic(path, "first")
    write_atomic(path, "second ✓")
    assert path.read_text(encoding="utf-8") == "second ✓"
    assert [entry.name for entry in tmp_path.iterdir()] == ["state.json"]


def test_a_heartbeat_round_trips_with_its_timestamp(tmp_path):
    path = tmp_path / HEARTBEAT_FILE
    write_heartbeat(path, {"wall_ts": T0, "pid": 4242, "seq": 7, "engine": {"equity": Decimal("100000.50")}})
    heartbeat = read_heartbeat(path)
    assert heartbeat is not None
    assert parse_ts(heartbeat["wall_ts"]) == T0
    assert (heartbeat["pid"], heartbeat["seq"]) == (4242, 7)
    assert Decimal(heartbeat["engine"]["equity"]) == Decimal("100000.50")
    assert [entry.name for entry in tmp_path.iterdir()] == [HEARTBEAT_FILE]


@pytest.mark.parametrize("content", [b"", b"{", b"[1, 2]", b"null", b"42", b"\xff\xfe\x00garbage"])
def test_a_heartbeat_file_that_is_not_a_json_object_reads_as_none(tmp_path, content):
    path = tmp_path / HEARTBEAT_FILE
    path.write_bytes(content)
    assert read_heartbeat(path) is None


def test_a_missing_or_unreadable_heartbeat_reads_as_none(tmp_path):
    assert read_heartbeat(tmp_path / "nowhere" / HEARTBEAT_FILE) is None
    (tmp_path / HEARTBEAT_FILE).mkdir()
    assert read_heartbeat(tmp_path / HEARTBEAT_FILE) is None


@pytest.mark.parametrize("flatten", [True, False])
def test_a_kill_file_round_trips(tmp_path, flatten):
    path = tmp_path / "var" / KILL_FILE  # the directory is created on demand
    write_kill_file(path, "margin call at 09:00", flatten=flatten)
    assert read_kill_file(path) == (flatten, "margin call at 09:00")
    assert [entry.name for entry in path.parent.iterdir()] == [KILL_FILE]


def test_no_kill_file_means_no_kill(tmp_path):
    assert read_kill_file(tmp_path / KILL_FILE) is None


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("", (False, "kill file present")),  # `touch KILL`: halt, keep positions
        ("\n", (False, "kill file present")),
        ("HALT", (False, "kill file present")),
        ("HALT operator says stop\n", (False, "operator says stop")),
        ("halt  operator says stop", (False, "operator says stop")),
        ("FLATTEN", (True, "kill file present")),
        ("FLATTEN\n", (True, "kill file present")),
        ("FLATTEN\r\n", (True, "kill file present")),
        ("FLATTEN broker margin call\n", (True, "broker margin call")),
        ("flatten broker margin call", (True, "broker margin call")),
        ("  Flatten   broker margin call  ", (True, "broker margin call")),
        ("stop trading, I am on holiday", (False, "stop trading, I am on holiday")),  # no keyword: all reason
        ("FLATTENED everything by hand already", (False, "FLATTENED everything by hand already")),
        ("do not FLATTEN", (False, "do not FLATTEN")),
        ("FLATTEN\nbroker margin call\n", (True, "broker margin call")),  # any white space ends the word
        ("flatten\tbroker margin call", (True, "broker margin call")),
        ("FLATTEN\n\n  broker margin call\nsecond line\n", (True, "broker margin call second line")),
    ],
)
def test_reading_a_kill_file_written_by_hand(tmp_path, content, expected):
    """The first word FLATTEN (any case) asks for positions to be closed; the rest is the reason."""
    path = tmp_path / KILL_FILE
    path.write_text(content, encoding="utf-8")
    assert read_kill_file(path) == expected


def test_a_kill_file_under_a_path_that_cannot_exist_is_no_kill_file(tmp_path):
    """A file where the data directory should be: nothing can be below it, so nothing is there."""
    (tmp_path / "blocker").write_text("not a directory", encoding="utf-8")
    assert read_kill_file(tmp_path / "blocker" / "var" / KILL_FILE) is None


def test_a_kill_file_that_exists_but_cannot_be_read_still_halts(tmp_path):
    """Err on the side of stopping - but never flatten on a file nobody could read."""
    path = tmp_path / KILL_FILE
    path.mkdir()  # reading it fails with an OSError other than 'not found'
    verdict = read_kill_file(path)
    assert verdict is not None
    assert verdict[0] is False


def test_a_kill_file_with_undecodable_bytes_still_halts(tmp_path):
    path = tmp_path / KILL_FILE
    path.write_bytes(b"\xff\xfe\xfd")
    verdict = read_kill_file(path)
    assert verdict is not None and verdict[0] is False


@pytest.mark.parametrize("flatten", [True, False], ids=["flatten", "halt"])
def test_a_kill_file_without_a_reason_is_still_a_kill_file(tmp_path, flatten):
    path = tmp_path / KILL_FILE
    write_kill_file(path, "", flatten=flatten)
    assert read_kill_file(path) == (flatten, "kill file present")


def test_a_milder_kill_does_not_withdraw_a_flatten_already_asked_for(tmp_path):
    """The flatten may not have happened yet (the engine may be down): a later plain halt keeps it."""
    path = tmp_path / KILL_FILE
    write_kill_file(path, "margin call", flatten=True)
    write_kill_file(path, "operator stop", flatten=False)
    assert read_kill_file(path) == (True, "operator stop")


def test_a_halt_can_be_raised_to_a_flatten(tmp_path):
    path = tmp_path / KILL_FILE
    write_kill_file(path, "operator stop", flatten=False)
    write_kill_file(path, "margin call", flatten=True)
    assert read_kill_file(path) == (True, "margin call")


def test_the_kill_file_is_forced_to_disk_and_a_heartbeat_is_not(tmp_path, monkeypatch):
    """The kill switch has to survive a power cut; a heartbeat is rewritten every second anyway."""
    synced: list[int] = []
    real = os.fsync
    monkeypatch.setattr(os, "fsync", lambda fd: (synced.append(fd), real(fd))[1])
    write_heartbeat(tmp_path / HEARTBEAT_FILE, {"pid": 1})
    assert synced == []
    write_kill_file(tmp_path / KILL_FILE, "x", flatten=False)
    assert len(synced) == 2  # the content, then the directory entry that names it


# ===========================================================================
# promotion gates
# ===========================================================================


def a_trade(
    n: int,
    pnl: float,
    *,
    r: float | None = None,
    opened: datetime | None = None,
    closed: datetime | None = None,
    symbol: str = "EUR_USD",
    slippage: float = 0.0,
) -> ClosedTrade:
    opened = opened or T0 + timedelta(minutes=10 * n)
    return ClosedTrade(
        trade_id=f"t{n:04d}",
        book="paper",
        strategy_id="trend",
        symbol=symbol,
        side=Side.BUY,
        qty=Decimal(1000),
        entry_price=Decimal("1.1000"),
        exit_price=Decimal("1.1010"),
        opened_ts=opened,
        closed_ts=closed or opened + timedelta(minutes=5),
        pnl=Decimal(str(pnl)),
        fees=Decimal(0),
        initial_risk=Decimal(100),
        r_multiple=pnl / 100.0 if r is None else r,
        slippage_pips=slippage,
        signal_to_fill_s=1.0,
    )


def history(pnls: list[float], **kwargs: Any) -> list[ClosedTrade]:
    return [a_trade(n, pnl, **kwargs) for n, pnl in enumerate(pnls)]


def lenient(**tightened: Any) -> GateConfig:
    """A gate anything with one trade passes - except for the thresholds a test tightens."""
    settings: dict[str, Any] = {
        "min_trades": 1,
        "min_days": 0.0,
        "min_expectancy_r": -1000.0,
        "min_profit_factor": 0.0001,
        "max_drawdown_pct": 100.0,
        "max_slippage_ratio": 1000.0,
        "max_reject_rate": 1.0,
    }
    return GateConfig(**{**settings, **tightened})


def judge(
    gate: GateConfig,
    trades: list[ClosedTrade],
    *,
    statuses: dict[str, int] | None = None,
    expected_slippage: dict[str, float] | None = None,
    equity: float = 10_000.0,
) -> GateResult:
    strategy = build_config().strategies[0]
    return evaluate_gate(
        strategy,
        gate,
        "paper_to_guarded",
        "mode: live, stage: guarded",
        trades,
        statuses if statuses is not None else {"FILLED": len(trades)},
        expected_slippage if expected_slippage is not None else {"EUR_USD": 0.5},
        equity,
    )


def failed(result: GateResult) -> list[str]:
    return [check.name for check in result.checks if not check.passed]


def test_a_strategy_with_a_good_record_passes_and_every_check_is_listed():
    result = judge(lenient(), history([150.0, -100.0, 150.0, -100.0]))
    assert result.passed
    assert failed(result) == []
    assert [check.name for check in result.checks] == [
        "closed trades",
        "days observed",
        "expectancy (R)",
        "profit factor",
        "realised drawdown (% of equity)",
        "slippage vs. model",
        "entry orders rejected or failed",
    ]
    assert (result.strategy_id, result.gate) == ("trend", "paper_to_guarded")


def test_without_any_recorded_trade_no_gate_can_pass_however_lenient():
    """Promotion is decided on evidence: no evidence, no promotion."""
    result = judge(lenient(), [], statuses={})
    assert not result.passed
    assert "closed trades" in failed(result)


@pytest.mark.parametrize(("count", "passes"), [(29, False), (30, True), (31, True)])
def test_gate_minimum_number_of_closed_trades(count, passes):
    result = judge(lenient(min_trades=30), history([150.0, -100.0] * 20)[:count])
    assert result.passed is passes
    assert failed(result) == ([] if passes else ["closed trades"])


@pytest.mark.parametrize(("minutes_short", "passes"), [(1, False), (0, True), (-1, True)])
def test_gate_minimum_days_observed_runs_from_first_entry_to_last_exit(minutes_short, passes):
    trades = history([150.0, -100.0, 150.0])
    last_exit = T0 + timedelta(days=10) - timedelta(minutes=minutes_short)
    trades.append(a_trade(3, -100.0, opened=last_exit - timedelta(minutes=5), closed=last_exit))
    result = judge(lenient(min_days=10.0), trades)
    assert result.passed is passes
    assert failed(result) == ([] if passes else ["days observed"])


@pytest.mark.parametrize(
    ("r_multiples", "passes"),
    [([0.5, 0.5, 0.5, 0.49], False), ([0.5] * 4, True), ([0.75, 0.5, 0.5, 0.5], True)],
)
def test_gate_minimum_expectancy_in_r(r_multiples, passes):
    trades = [a_trade(n, 150.0 if n % 2 else -100.0, r=r) for n, r in enumerate(r_multiples)]
    result = judge(lenient(min_expectancy_r=0.5), trades)
    assert result.passed is passes
    assert failed(result) == ([] if passes else ["expectancy (R)"])


@pytest.mark.parametrize(
    ("pnls", "passes"),
    [
        ([150.0, 149.0, -100.0, -100.0], False),  # 299 / 200
        ([150.0, 150.0, -100.0, -100.0], True),  # 300 / 200 = 1.5 exactly
        ([150.0, 151.0, -100.0, -100.0], True),
        ([-100.0, -100.0], False),  # nothing but losses
        ([150.0, 150.0], True),  # no loss at all: the factor is undefined and the trade count decides
    ],
)
def test_gate_minimum_profit_factor(pnls, passes):
    result = judge(lenient(min_profit_factor=1.5), history(pnls))
    assert result.passed is passes
    assert failed(result) == ([] if passes else ["profit factor"])


@pytest.mark.parametrize(
    ("pnls", "passes"),
    [
        ([500.0, -1000.0, 800.0], True),  # 1000 on 8000 of equity: 12.5 % exactly
        ([500.0, -1001.0, 800.0], False),
        ([500.0, -400.0, -400.0, -201.0, 900.0], False),  # a losing streak adds up
        ([500.0, -400.0, -400.0, -200.0, 900.0], True),
        ([-1000.0, 2000.0], True),
        ([-1001.0, 2000.0], False),  # a loss on the very first trade is drawdown from the starting equity
        ([-600.0, -600.0, 3000.0], False),  # and so is every loss of an opening losing streak
    ],
)
def test_gate_maximum_realised_drawdown_in_percent_of_equity(pnls, passes):
    result = judge(lenient(max_drawdown_pct=12.5), history(pnls), equity=8_000.0)
    assert result.passed is passes
    assert failed(result) == ([] if passes else ["realised drawdown (% of equity)"])


@pytest.mark.parametrize(
    ("slippage", "passes"),
    [
        (0.74, True),
        (0.75, True),  # 0.75 realised / 0.5 modelled = 1.5 exactly
        (0.76, False),
        (-0.3, True),  # better fills than modelled
    ],
)
def test_gate_maximum_slippage_relative_to_the_cost_model(slippage, passes):
    trades = history([150.0, -100.0, 150.0, -100.0], slippage=slippage)
    result = judge(lenient(max_slippage_ratio=1.5), trades, expected_slippage={"EUR_USD": 0.5})
    assert result.passed is passes
    assert failed(result) == ([] if passes else ["slippage vs. model"])


def test_gate_slippage_is_compared_with_the_model_of_the_symbols_actually_traded():
    """Two trades in a symbol modelled at 0.5 pips, two at 1.5: realised 1.5 on average is 1.5x the model."""
    trades = [
        a_trade(0, 150.0, symbol="EUR_USD", slippage=1.5),
        a_trade(1, -100.0, symbol="EUR_USD", slippage=1.5),
        a_trade(2, 150.0, symbol="USD_JPY", slippage=1.5),
        a_trade(3, -100.0, symbol="USD_JPY", slippage=1.5),
    ]
    model = {"EUR_USD": 0.5, "USD_JPY": 1.5, "GBP_USD": 50.0}
    assert judge(lenient(max_slippage_ratio=1.5), trades, expected_slippage=model).passed
    assert not judge(lenient(max_slippage_ratio=1.4), trades, expected_slippage=model).passed


@pytest.mark.parametrize(
    ("statuses", "passes"),
    [
        ({"FILLED": 19, "REJECTED": 1}, True),  # 1 in 20 = 0.05 exactly
        ({"FILLED": 19, "FAILED": 1}, True),
        ({"FILLED": 18, "REJECTED": 1, "FAILED": 1}, False),  # both kinds count
        ({"FILLED": 18, "REJECTED": 2}, False),
        ({"FILLED": 18, "FAILED": 2}, False),
        ({"FILLED": 10, "CANCELED": 5, "EXPIRED": 5}, True),  # not the venue's or the system's fault
        ({}, True),
    ],
)
def test_gate_maximum_share_of_rejected_or_failed_entry_orders(statuses, passes):
    result = judge(lenient(max_reject_rate=0.05), history([150.0, -100.0]), statuses=statuses)
    assert result.passed is passes
    assert failed(result) == ([] if passes else ["entry orders rejected or failed"])


def test_one_failed_check_is_enough_to_hold_a_strategy_back():
    strict = lenient(min_trades=3, min_profit_factor=1.5, max_reject_rate=0.05)
    good = history([150.0, 150.0, -100.0, -100.0])
    assert judge(strict, good).passed
    assert not judge(strict, good, statuses={"FILLED": 3, "REJECTED": 1}).passed


def strategy_in(mode: str, stage: str | None = None) -> Any:
    def mutate(raw: dict[str, Any]) -> None:
        if mode == "live":
            real_venue(raw)
        raw["strategies"][0]["mode"] = mode
        if stage is not None:
            raw["strategies"][0]["stage"] = stage

    return build_config(mutate).strategies[0]


@pytest.mark.parametrize(
    ("mode", "stage", "gate", "allows"),
    [
        ("shadow", None, "shadow_to_paper", "mode: paper"),
        ("paper", None, "paper_to_guarded", "mode: live, stage: guarded"),
        ("live", "guarded", "guarded_to_full", "stage: full"),
        ("live", "full", None, "already at full authority"),
    ],
)
def test_the_next_gate_follows_the_rollout_ladder(mode, stage, gate, allows):
    """shadow -> paper -> guarded live -> full live, one step at a time."""
    assert next_gate(strategy_in(mode, stage)) == (gate, allows)


def test_a_new_live_strategy_starts_guarded():
    assert next_gate(strategy_in("live"))[0] == "guarded_to_full"


def test_the_rendered_gate_says_pass_or_not_yet_and_shows_every_number():
    passing = render_gate(judge(lenient(min_trades=4), history([150.0, 150.0, -100.0, -100.0])))
    assert "trend" in passing and "paper_to_guarded" in passing
    assert "PASS" in passing and "NOT YET" not in passing
    assert "mode: live, stage: guarded" in passing
    failing = render_gate(judge(lenient(min_trades=30), history([150.0, 150.0, -100.0, -100.0])))
    assert "NOT YET" in failing and "PASS" not in failing
    closed_trades = next(line for line in failing.splitlines() if "closed trades" in line)
    assert "4" in closed_trades and ">= 30" in closed_trades and "[ok]" not in closed_trades
    assert sum("[ok]" in line for line in failing.splitlines()) == 6


def test_a_value_that_cannot_be_computed_is_rendered_as_not_available():
    text = render_gate(judge(lenient(), history([150.0, 150.0])))  # no losing trade: no profit factor
    profit_factor = next(line for line in text.splitlines() if "profit factor" in line)
    assert "n/a" in profit_factor


def test_a_strategy_at_full_authority_has_no_gate_left_and_nothing_to_pass():
    result = GateResult("trend", None, "already at full authority", ())
    assert not result.passed
    assert render_gate(result) == "trend: already at full authority"
