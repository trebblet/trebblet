"""External watchdog: a separate, deliberately small process that supervises the engine.

It shares no state with the engine and trusts nothing the engine says about
itself except what it can check from outside:

* the child process is alive;
* its heartbeat file is fresh *and written by this child* - the heartbeat is
  produced by the engine's core loop, so a wedged loop goes stale even though
  the process is still there;
* market data is flowing while the market is open;
* memory is within bounds, the disk has room, the state store answers.

Reactions are bounded.  A dead or hung engine is restarted with exponential
back-off; start-up restores state from the store and reconciles with the venue
before trading resumes.  When restarts keep failing the watchdog stops trying,
engages the persistent kill switch and secures the venue itself (cancel resting
entries, optionally flatten) - and says so loudly.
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

    def check(self, pid: int, uptime_s: float) -> str | None:
        """Why the engine must be restarted, or None when it looks healthy."""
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
            return f"heartbeat stale for {age:.0f}s (the core loop is not turning)"
        engine = heartbeat.get("engine") or {}
        if engine.get("store_ok") is False:
            return "the state store is not answering"
        feed_age = engine.get("feed_age_s")
        if (
            engine.get("market_open")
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

    async def _supervise(self, child: asyncio.subprocess.Process) -> str:
        """Watch one engine process until it ends.  Returns why it ended."""
        started = self._wall.monotonic()
        while True:
            try:
                await asyncio.wait_for(child.wait(), timeout=self.cfg.check_interval_s)
                return f"exited with status {child.returncode}"
            except TimeoutError:
                pass
            if self._stopping:
                await self._terminate(child)
                return "stopped by operator"
            await self._check_disk()
            problem = self.check(child.pid, self._wall.monotonic() - started)
            if problem is not None:
                await self._alert(Severity.ERROR, "ENGINE_UNHEALTHY", f"restarting the engine: {problem}")
                await self._terminate(child)
                return problem

    async def run(self, *, install_signals: bool = True) -> int:
        loop = asyncio.get_running_loop()
        if install_signals:
            for signum in (signal.SIGTERM, signal.SIGINT):
                with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                    loop.add_signal_handler(signum, self.stop)
        backoff = self.cfg.restart_backoff_s
        locked_since: float | None = None
        while True:
            self.data_dir.mkdir(parents=True, exist_ok=True)
            child = await asyncio.create_subprocess_exec(*self._command)
            self.spawned += 1
            log.info("engine started (pid %d)", child.pid)
            began = self._wall.monotonic()
            why = await self._supervise(child)
            code = child.returncode
            now = self._wall.monotonic()
            if self._stopping or code == EXIT_OK:
                log.info("engine %s; watchdog exiting", why)
                return EXIT_OK
            if code == EXIT_CONFIG:
                await self._alert(
                    Severity.CRITICAL,
                    "ENGINE_REFUSED_TO_START",
                    "the engine rejected its configuration or credentials; not restarting (see its log)",
                )
                return EXIT_CONFIG
            if code == EXIT_LOCKED:
                # Another engine still owns the data directory (it may be shutting down).
                locked_since = locked_since if locked_since is not None else now
                if now - locked_since > self.cfg.startup_grace_s:
                    await self._alert(
                        Severity.CRITICAL,
                        "ENGINE_ALREADY_RUNNING",
                        "another engine process holds the data directory; this watchdog cannot supervise it",
                    )
                    return EXIT_LOCKED
                await asyncio.sleep(max(self.cfg.restart_backoff_s, 1.0))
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
            await asyncio.sleep(backoff)
            backoff = min(max(backoff, 0.5) * 2.0, max(self.cfg.restart_backoff_max_s, backoff))

    async def _give_up(self, why: str) -> int:
        flatten = self.cfg.flatten_on_recovery_failure
        await self._alert(
            Severity.CRITICAL,
            "RECOVERY_FAILED",
            f"the engine failed {len(self.restarts)} times within {self.cfg.restart_window_s:.0f}s (last: {why}). "
            f"Engaging the kill switch and {'flattening' if flatten else 'cancelling resting entries at'} the venue.",
        )
        try:
            reports = await self._emergency(
                self.config,
                flatten=flatten,
                reason=f"watchdog: recovery failed ({why})",
                env=self._env,
            )
        except Exception as exc:
            await self._alert(
                Severity.CRITICAL,
                "EMERGENCY_FAILED",
                f"could not secure the venue: {type(exc).__name__}: {exc}. MANUAL ACTION REQUIRED.",
            )
            return EXIT_FAULT
        clean = all(report.ok for report in reports)
        summary = "; ".join(report.text() for report in reports) or "no real venue is configured"
        await self._alert(
            Severity.CRITICAL,
            "EMERGENCY_DONE" if clean else "EMERGENCY_INCOMPLETE",
            summary + ("" if clean else " - MANUAL ACTION REQUIRED"),
        )
        return EXIT_FAULT
