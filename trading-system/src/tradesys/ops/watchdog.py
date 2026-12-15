"""External watchdog: a separate, deliberately small process that supervises the engine.

It shares no state with the engine and trusts nothing the engine says about
itself except what it can check from outside:

* the child process is alive;
* its heartbeat file is fresh *and written by this child* - the heartbeat is
  produced by the engine's core loop, so a wedged loop goes stale even though
  the process is still there;
* market data is flowing while the market is open;
* memory is within bounds, the disk has room, the state store answers.

A computer that was suspended is not a hung engine.  The heartbeat is then as old as
the sleep, and so is the market data, although nothing is wrong.  The watchdog sees the
suspend in its own clocks - the wall clock is suddenly far ahead of the running clock -
and gives the engine one heartbeat timeout of running time to catch up before it judges
those two ages again.

Reactions are bounded.  A dead or hung engine is restarted with exponential
back-off; start-up restores state from the store and reconciles with the venue
before trading resumes.  When restarts keep failing the watchdog stops trying,
engages the persistent kill switch and secures the venue itself (cancel resting
entries, optionally flatten) - and says so loudly.

Only an engine that ends *by itself* with status 0 counts as a clean stop.  An
engine the watchdog had to terminate is restarted whatever status it leaves, and
a stop request that finds no cleanly stopped engine (it had crashed, could not
be started, or had to be killed) secures a real venue before the watchdog exits:
the engine's own shutdown, which cancels resting entries, never ran.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import shutil
import signal
import sys
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from tradesys.config.schema import AppConfig
from tradesys.core.clock import Clock, SystemClock
from tradesys.core.timeutil import parse_ts
from tradesys.core.types import Severity
from tradesys.engine.runner import EXIT_CONFIG, EXIT_FAULT, EXIT_LOCKED, EXIT_OK
from tradesys.ops.alerts import Alert, AlertDispatcher
from tradesys.ops.emergency import EmergencyReport, run_emergency
from tradesys.ops.process import HEARTBEAT_FILE, KILL_FILE, read_heartbeat, read_kill_file, write_kill_file

log = logging.getLogger("tradesys.watchdog")

Emergency = Callable[..., Awaitable[list[EmergencyReport]]]


def rss_mb(pid: int) -> float | None:
    """Resident memory of a process in MiB (Linux ``/proc``; None elsewhere)."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError, IndexError):
        return None
    return None


class Watchdog:
    def __init__(
        self,
        config: AppConfig,
        config_path: Path,
        *,
        env: Mapping[str, str],
        command: Sequence[str] | None = None,
        dispatcher: AlertDispatcher | None = None,
        wall: Clock | None = None,
        emergency: Emergency = run_emergency,
    ) -> None:
        self.config = config
        self.cfg = config.watchdog
        self.data_dir = config.system.data_dir
        self._env = env
        self._command = list(
            command or [sys.executable, "-m", "tradesys", "run", "--config", str(config_path)]
        )
        self._dispatcher = dispatcher
        self._wall = wall or SystemClock()
        self._emergency = emergency
        self._stopping = False
        self._stop_requested = asyncio.Event()
        self._disk_low = False
        self.restarts: deque[float] = deque()
        self.spawned = 0

    # ------------------------------------------------------------------
    # plumbing
    # ------------------------------------------------------------------

    async def _alert(self, severity: Severity, code: str, message: str, **context: Any) -> None:
        log.log(
            logging.CRITICAL if severity >= Severity.CRITICAL else logging.WARNING, "%s: %s", code, message
        )
        if self._dispatcher is not None:
            self._dispatcher.notify(Alert(self._wall.now(), severity, code, message, context))
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._dispatcher.flush(), timeout=20.0)

    def stop(self) -> None:
        """Ask the watchdog (and its engine) to stop cleanly."""
        self._stopping = True
        self._stop_requested.set()

    async def _pause(self, seconds: float) -> bool:
        """Wait ``seconds``, but not past a stop request.  True when a stop was requested."""
        if self._stopping:
            return True
        waiting = [
            asyncio.ensure_future(asyncio.sleep(seconds)),
            asyncio.ensure_future(self._stop_requested.wait()),
        ]
        try:
            await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in waiting:
                task.cancel()
            await asyncio.gather(*waiting, return_exceptions=True)
        return self._stopping

    async def _terminate(self, child: asyncio.subprocess.Process) -> None:
        if child.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            child.terminate()
        try:
            await asyncio.wait_for(child.wait(), timeout=self.cfg.term_grace_s)
        except TimeoutError:
            log.error("engine ignored SIGTERM for %.0fs; killing it", self.cfg.term_grace_s)
            with contextlib.suppress(ProcessLookupError):
                child.kill()
            await child.wait()

    # ------------------------------------------------------------------
    # checks
    # ------------------------------------------------------------------

    def check(self, pid: int, uptime_s: float, *, settling: bool = False) -> str | None:
        """Why the engine must be restarted, or None when it looks healthy.

        ``settling``: the machine has just come out of a suspend (or its clock was set
        forward).  The age of the heartbeat and of the market data then measure the sleep,
        not the engine, and are not held against it.
        """
        heartbeat = read_heartbeat(self.data_dir / HEARTBEAT_FILE)
        own = heartbeat is not None and heartbeat.get("pid") == pid
        if not own or heartbeat is None:
            if uptime_s > self.cfg.startup_grace_s:
                return f"no heartbeat {uptime_s:.0f}s after start"
            return None  # still recovering state, reconciling, warming up
        try:
            age = (self._wall.now() - parse_ts(str(heartbeat["wall_ts"]))).total_seconds()
        except (KeyError, ValueError):
            return "unreadable heartbeat"
        if age > self.cfg.heartbeat_timeout_s:
            if settling:
                return None  # written before the suspend: it says nothing about the engine now
            return f"heartbeat stale for {age:.0f}s (the core loop is not turning)"
        engine = heartbeat.get("engine") or {}
        if engine.get("store_ok") is False:
            return "the state store is not answering"
        feed_age = engine.get("feed_age_s")
        if (
            not settling
            and engine.get("market_open")
            and isinstance(feed_age, int | float)
            and feed_age > self.cfg.feed_stale_restart_s
        ):
            return f"no market data for {feed_age:.0f}s while the market is open"
        rss = rss_mb(pid)
        if rss is not None and rss > self.cfg.max_rss_mb:
            return f"memory use {rss:.0f} MiB exceeds {self.cfg.max_rss_mb} MiB"
        return None

    async def _check_disk(self) -> None:
        try:
            free_mb = shutil.disk_usage(self.data_dir).free / 1_048_576
        except OSError:
            return
        low = free_mb < self.cfg.min_free_disk_mb
        if low and not self._disk_low:
            # Without disk there is no audit trail: stop taking risk before writes start failing.
            reason = f"free disk space {free_mb:.0f} MiB is below {self.cfg.min_free_disk_mb} MiB"
            if read_kill_file(self.data_dir / KILL_FILE) is None:
                with contextlib.suppress(OSError):
                    write_kill_file(self.data_dir / KILL_FILE, reason, flatten=False)
            await self._alert(
                Severity.CRITICAL,
                "DISK_LOW",
                f"{reason}; kill switch engaged (entries halted). Free space, then remove the kill file and resume.",
            )
        elif not low and self._disk_low:
            await self._alert(
                Severity.WARNING, "DISK_RECOVERED", f"free disk space is back to {free_mb:.0f} MiB"
            )
        self._disk_low = low

    # ------------------------------------------------------------------
    # supervision
    # ------------------------------------------------------------------

    async def _supervise(self, child: asyncio.subprocess.Process) -> tuple[str, bool]:
        """Watch one engine process until it ends.

        Returns why it ended, and whether it ended by itself: only then does its exit
        status say what the engine decided.  An engine this watchdog terminated for
        being unhealthy may well shut down cleanly with status 0, and still has to be
        restarted.
        """
        started = self._wall.monotonic()
        seen_wall, seen_running = self._wall.now(), started
        settle_until = started
        while True:
            try:
                await asyncio.wait_for(child.wait(), timeout=self.cfg.check_interval_s)
                return f"exited with status {child.returncode}", True
            except TimeoutError:
                pass
            if self._stopping:
                await self._terminate(child)
                return "stopped by operator", False
            await self._check_disk()
            wall, running = self._wall.now(), self._wall.monotonic()
            # Between two looks both clocks advance alike, unless this machine was suspended
            # (the running clock stands still while it sleeps) or its clock was set forward.
            jump = (wall - seen_wall).total_seconds() - (running - seen_running)
            seen_wall, seen_running = wall, running
            if jump > self.cfg.heartbeat_timeout_s / 2:
                settle_until = running + self.cfg.heartbeat_timeout_s
                await self._alert(
                    Severity.WARNING,
                    "CLOCK_JUMP",
                    f"the clock is {jump:.0f}s further on than this machine has been running: it was "
                    "suspended (nothing ran meanwhile), or its clock was set. The engine has "
                    f"{self.cfg.heartbeat_timeout_s:.0f}s to catch up before its heartbeat is judged again.",
                )
            problem = self.check(child.pid, running - started, settling=running < settle_until)
            if problem is not None:
                await self._alert(Severity.ERROR, "ENGINE_UNHEALTHY", f"restarting the engine: {problem}")
                await self._terminate(child)
                return problem, False

    async def run(self, *, install_signals: bool = True) -> int:
        loop = asyncio.get_running_loop()
        if install_signals:
            for signum in (signal.SIGTERM, signal.SIGINT):
                with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                    loop.add_signal_handler(signum, self.stop)
        backoff = self.cfg.restart_backoff_s
        locked_since: float | None = None
        while True:
            began = self._wall.monotonic()
            child: asyncio.subprocess.Process | None = None
            try:
                self.data_dir.mkdir(parents=True, exist_ok=True)
                child = await asyncio.create_subprocess_exec(*self._command)
            except OSError as exc:
                # A start that fails is a failed restart: retried within the same budget,
                # and ending, like every other failure, in the emergency procedure.
                why, by_itself = f"could not be started ({type(exc).__name__}: {exc})", False
                log.error("engine %s", why)
            else:
                self.spawned += 1
                log.info("engine started (pid %d)", child.pid)
                why, by_itself = await self._supervise(child)
            code = child.returncode if child is not None else None
            now = self._wall.monotonic()
            if code == EXIT_OK and (by_itself or self._stopping):
                log.info("engine %s; watchdog exiting", why)
                return EXIT_OK
            if self._stopping:
                return await self._stopped_without_clean_shutdown(why)
            if by_itself and code == EXIT_CONFIG:
                real = self._has_real_venue()
                await self._alert(
                    Severity.CRITICAL,
                    "ENGINE_REFUSED_TO_START",
                    "the engine rejected its configuration or credentials; not restarting (see its log)"
                    + (". Cancelling the entry orders still resting at the venue." if real else ""),
                )
                if real:
                    # An engine that ran before (and crashed, or was replaced) may have left
                    # entries resting.  With no engine coming back, nobody would protect
                    # what they open.  Positions keep their stops; the kill switch is not
                    # touched, so that the corrected configuration starts normally.
                    await self._secure(
                        "watchdog: the engine refused to start", flatten=False, kill_file=False
                    )
                return EXIT_CONFIG
            if by_itself and code == EXIT_LOCKED:
                # Another engine still owns the data directory (it may be shutting down).
                locked_since = locked_since if locked_since is not None else now
                if now - locked_since > self.cfg.startup_grace_s:
                    await self._alert(
                        Severity.CRITICAL,
                        "ENGINE_ALREADY_RUNNING",
                        "another engine process holds the data directory; this watchdog cannot supervise it",
                    )
                    return EXIT_LOCKED
                if await self._pause(max(self.cfg.restart_backoff_s, 1.0)):
                    log.info("stop requested while another engine holds the data directory; watchdog exiting")
                    return EXIT_OK  # that engine is not ours to stop or to secure
                continue
            locked_since = None
            if now - began > self.cfg.restart_window_s:
                backoff = self.cfg.restart_backoff_s  # it ran well for a while: start gently again
            self.restarts.append(now)
            while self.restarts and now - self.restarts[0] > self.cfg.restart_window_s:
                self.restarts.popleft()
            if len(self.restarts) > self.cfg.max_restarts:
                return await self._give_up(why)
            await self._alert(
                Severity.ERROR,
                "ENGINE_RESTART",
                f"engine {why}; restart {len(self.restarts)}/{self.cfg.max_restarts} in {backoff:.0f}s",
            )
            if await self._pause(backoff):
                return await self._stopped_without_clean_shutdown(why)
            backoff = min(max(backoff, 0.5) * 2.0, max(self.cfg.restart_backoff_max_s, backoff))

    def _has_real_venue(self) -> bool:
        return bool(self.config.books.on_real_venues())

    async def _secure(self, reason: str, *, flatten: bool, kill_file: bool = True) -> bool:
        """Run the emergency procedure and report it.  True when the venue is secured."""
        try:
            reports = await self._emergency(
                self.config, flatten=flatten, reason=reason, env=self._env, kill_file=kill_file
            )
        except Exception as exc:
            await self._alert(
                Severity.CRITICAL,
                "EMERGENCY_FAILED",
                f"could not secure the venue: {type(exc).__name__}: {exc}. MANUAL ACTION REQUIRED.",
            )
            return False
        clean = all(report.ok for report in reports)
        summary = "; ".join(report.text() for report in reports) or "nothing to secure at a real venue"
        if not clean:
            await self._alert(
                Severity.CRITICAL, "EMERGENCY_INCOMPLETE", f"{summary} - MANUAL ACTION REQUIRED"
            )
        elif kill_file:
            await self._alert(Severity.CRITICAL, "EMERGENCY_DONE", summary)
        else:
            await self._alert(Severity.WARNING, "ENTRIES_CANCELLED", summary)
        return clean

    async def _stopped_without_clean_shutdown(self, why: str) -> int:
        """A stop request, and no engine that shut down cleanly to honour it.

        The engine's own shutdown cancels its resting entry orders.  It did not run, so
        on a real venue those orders may still be resting with nobody to protect what
        they open.  Positions are left alone: they have their stops at the venue.  The
        kill switch is not touched: the next start recovers and reconciles as usual.
        """
        if not self._has_real_venue():
            log.info("stop requested (engine %s); watchdog exiting", why)
            return EXIT_OK
        await self._alert(
            Severity.ERROR,
            "STOPPED_WITHOUT_ENGINE",
            f"stop requested while no engine could shut down cleanly (engine {why}). "
            "Cancelling the entry orders still resting at the venue; positions keep their stops.",
        )
        secured = await self._secure(
            f"watchdog: stopped while the engine was down ({why})", flatten=False, kill_file=False
        )
        return EXIT_OK if secured else EXIT_FAULT

    async def _give_up(self, why: str) -> int:
        flatten = self.cfg.flatten_on_recovery_failure
        await self._alert(
            Severity.CRITICAL,
            "RECOVERY_FAILED",
            f"the engine failed {len(self.restarts)} times within {self.cfg.restart_window_s:.0f}s (last: {why}). "
            f"Engaging the kill switch and {'flattening' if flatten else 'cancelling resting entries at'} the venue.",
        )
        await self._secure(f"watchdog: recovery failed ({why})", flatten=flatten)
        return EXIT_FAULT
