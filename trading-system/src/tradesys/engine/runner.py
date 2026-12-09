"""Live runner: the asyncio shell around the deterministic core.

One task - the *core loop* - owns the engine.  Everything else (the feed pump,
the timer, the kill-file watcher, the control API, chat commands, signals) only
ever puts a message in the mailbox, so engine state is touched from exactly one
place and events are handled in one total order.  No locks, no races between
"a fill arrived" and "the operator pressed flatten".  A feed that ends for good
(a replay) queues its end like any other event, so nothing it delivered is lost.

Two deliberate exceptions:

* The **kill switch** is applied synchronously the moment it is requested.  It
  only raises a halt, which every entry checks, so it takes effect even while the
  core is waiting on a slow venue call; the core is then asked to act on it
  (cancel entries, flatten) ahead of all queued market data.
* **Status** is read without queueing, so it still answers when the core is busy.

Failure policy: a strategy that misbehaves is isolated by the engine.  Anything
else that escapes the core loop is treated as "internal state can no longer be
trusted": the process journals the fault, alerts, and exits non-zero.  The
supervisor restarts it, and start-up rebuilds state from the store and reconciles
it against the venue before any data flows.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import random
import signal
from collections import Counter, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tradesys.config.loader import ReloadPlan
from tradesys.core.clock import Clock, SystemClock
from tradesys.core.errors import BrokerAuthError, ConfigError, TradesysError
from tradesys.core.types import Bar, HaltLevel, HaltScope, Quote, Severity
from tradesys.data.feed import FeedItem, FeedStatus, MarketDataFeed
from tradesys.data.replay import merge_bars
from tradesys.engine.engine import KILL_KEY, TradingEngine
from tradesys.ops.alerts import AlertDispatcher
from tradesys.ops.logging_setup import log_context
from tradesys.ops.process import HEARTBEAT_FILE, KILL_FILE, read_kill_file, write_heartbeat

log = logging.getLogger("tradesys.runner")

#: Clean stop asked for by an operator or a finished replay: do not restart.
EXIT_OK = 0
#: Internal fault: state was persisted, the supervisor should restart the process.
EXIT_FAULT = 70
#: Another engine owns the data directory.
EXIT_LOCKED = 75
#: The configuration is invalid: restarting cannot help.
EXIT_CONFIG = 78

#: Items handled between voluntary yields to the event loop.
_YIELD_EVERY = 64
_BACKLOG_ALERT = 5_000
_KILL_FILE_POLL_S = 0.5

Service = Callable[[], Awaitable[None]]


class RunnerStopped(TradesysError):
    """The runner is not (or no longer) accepting commands."""


@dataclass(slots=True)
class _Command:
    name: str
    source: str
    func: Callable[[], Awaitable[Any]]
    future: asyncio.Future[Any]


class LiveRunner:
    def __init__(
        self,
        *,
        engine: TradingEngine,
        feed: MarketDataFeed,
        clock: Clock,
        data_dir: Path,
        config_path: Path | None = None,
        dispatcher: AlertDispatcher | None = None,
        speed: float = 1.0,
        wall: Clock | None = None,
    ) -> None:
        self.engine = engine
        self.feed = feed
        self.clock = clock
        #: Real time, for everything an outside observer compares with its own clock.
        self.wall: Clock = wall or SystemClock()
        self.data_dir = data_dir
        self.config_path = config_path
        self.dispatcher = dispatcher
        self.speed = speed
        self.kill_path = data_dir / KILL_FILE
        self.heartbeat_path = data_dir / HEARTBEAT_FILE
        self.counters: Counter[str] = Counter()
        #: Set once start-up (state recovery, reconciliation, warm-up) has completed.
        self.ready = asyncio.Event()

        self._mail: deque[tuple[str, Any]] = deque()
        self._quotes: dict[str, Quote] = {}
        self._wake = asyncio.Event()
        self._timer_queued = False
        self._accepting = False
        self._stop_reason: str | None = None
        self._exit_code = EXIT_OK
        self._services: list[tuple[str, Service]] = []
        self._kill_file_state: tuple[bool, str] | None = None
        self._hb_seq = 0
        self._last_hb = float("-inf")
        self._last_hb_row = float("-inf")
        self._backlog_alerted = False

    # ------------------------------------------------------------------
    # mailbox
    # ------------------------------------------------------------------

    def post(self, item: FeedItem) -> None:
        """Queue one market-data item.  Quotes are conflated per symbol: when the core
        falls behind it handles the newest quote, not a backlog of stale ones."""
        if isinstance(item, Quote):
            if item.symbol in self._quotes:
                self._quotes[item.symbol] = item
                self.counters["quotes_conflated"] += 1
                return
            self._quotes[item.symbol] = item
            self._mail.append(("quote", item.symbol))
        elif isinstance(item, Bar):
            self._mail.append(("bar", item))
        else:
            self._mail.append(("status", item))
        self._wake.set()

    def poke(self) -> None:
        """Ask for an immediate timer pass, ahead of everything queued."""
        self._mail.appendleft(("act", None))
        self._wake.set()

    @property
    def backlog(self) -> int:
        return len(self._mail)

    async def submit(self, name: str, func: Callable[[], Awaitable[Any]], *, source: str) -> Any:
        """Run ``func`` on the core loop, ahead of queued market data, and return its result."""
        if not self._accepting:
            raise RunnerStopped("the engine is not running")
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._mail.appendleft(("command", _Command(name, source, func, future)))
        self._wake.set()
        return await future

    # ------------------------------------------------------------------
    # operator interface
    # ------------------------------------------------------------------

    def kill(self, reason: str, *, flatten: bool, source: str) -> bool:
        """Engage the kill switch now.  Safe to call from any task of this event loop."""
        changed = self.engine.kill(reason, flatten=flatten, source=source)
        self.poke()
        return changed

    async def halt(
        self,
        *,
        scope: HaltScope,
        target: str,
        reason: str,
        source: str,
        level: HaltLevel = HaltLevel.HALT_NEW_ENTRIES,
    ) -> str:
        async def run() -> str:
            key = self.engine.halt(scope=scope, target=target, reason=reason, source=source, level=level)
            await self.engine.on_timer()  # cancel resting entries (and flatten) right away
            return key

        result: str = await self.submit("halt", run, source=source)
        return result

    async def resume(self, key: str | None, *, source: str) -> list[str]:
        async def run() -> list[str]:
            wants_kill = key == KILL_KEY or (key is None and self.engine.halts.is_set(KILL_KEY))
            if wants_kill and read_kill_file(self.kill_path) is not None:
                raise ValueError(f"the kill file {self.kill_path} still exists; remove it first")
            return self.engine.resume(key, source=source)

        result: list[str] = await self.submit("resume", run, source=source)
        return result

    async def flatten(
        self, reason: str, *, source: str, book: str | None = None, strategy_id: str | None = None
    ) -> bool:
        async def run() -> bool:
            self.engine.record(
                "KILL_SWITCH",
                {
                    "action": "flatten",
                    "book": book,
                    "strategy_id": strategy_id,
                    "reason": reason,
                    "source": source,
                },
            )
            return await self.engine.flatten(reason, book=book, strategy_id=strategy_id)

        result: bool = await self.submit("flatten", run, source=source)
        return result

    async def reload(self, *, source: str) -> ReloadPlan:
        if self.config_path is None:
            raise ValueError("this engine was not started from a configuration file")
        path = self.config_path

        async def run() -> ReloadPlan:
            plan = self.engine.reload(path, source=source)
            await self.engine.on_timer()  # a reload may have engaged the kill-switch flag
            return plan

        result: ReloadPlan = await self.submit("reload", run, source=source)
        return result

    async def reinstate(self, strategy_id: str, *, source: str, probation: bool = True) -> bool:
        async def run() -> bool:
            return self.engine.reinstate(strategy_id, source=source, probation=probation)

        result: bool = await self.submit("reinstate", run, source=source)
        return result

    def status(self) -> dict[str, Any]:
        status = self.engine.status()
        status["runner"] = {
            "pid": os.getpid(),
            "wall_ts": self.wall.now(),
            "speed": self.speed,
            "ready": self.ready.is_set(),
            "stopping": self._stop_reason,
            "feed": self.feed.name,
            "backlog": self.backlog,
            "kill_file": self._kill_file_state is not None,
            "counters": dict(sorted(self.counters.items())),
            "alerts": None
            if self.dispatcher is None
            else {
                "sent": self.dispatcher.sent,
                "suppressed": self.dispatcher.suppressed,
                "dropped": self.dispatcher.dropped,
                "sink_failures": dict(self.dispatcher.failures),
            },
        }
        return status

    def request_stop(self, reason: str, code: int = EXIT_OK) -> None:
        """Stop after the item in progress.  Positions keep their stops at the venue."""
        if self._stop_reason is None:
            self._stop_reason = reason
            self._exit_code = code
            log.warning("stop requested: %s", reason)
        self._wake.set()

    def add_service(self, name: str, service: Service) -> None:
        """Run ``service`` as a task for as long as the engine runs (control API, chat commands)."""
        self._services.append((name, service))

    # ------------------------------------------------------------------
    # background tasks
    # ------------------------------------------------------------------

    async def _pump(self) -> None:
        """Move feed items into the mailbox; reconnect an endless feed that stops."""
        backoff = 1.0
        while True:
            try:
                async for item in self.feed.stream():
                    self.post(item)
                    backoff = 1.0
                if getattr(self.feed, "finite", False):
                    # Stop once everything already queued has been handled: the last bars of a
                    # replay are data like any other.
                    self._mail.append(("eof", None))
                    self._wake.set()
                    return
                detail = "the stream ended"
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                detail = f"{type(exc).__name__}: {exc}"
                log.exception("market data stream failed")
            self.post(FeedStatus(self.feed.name, False, self.clock.now(), detail))
            await asyncio.sleep(backoff + random.uniform(0.0, backoff / 2.0))
            backoff = min(backoff * 2.0, 30.0)

    async def _tick(self) -> None:
        """About one timer pass per market second, at most twenty per real second."""
        interval = max(1.0 / self.speed, 0.05)
        while True:
            await asyncio.sleep(interval)
            if not self._timer_queued:
                self._timer_queued = True
                self._mail.append(("timer", None))
                self._wake.set()

    def _check_kill_file(self) -> None:
        found = read_kill_file(self.kill_path)
        if found == self._kill_file_state:
            return
        self._kill_file_state = found
        if found is not None:
            flatten, reason = found
            self.kill(f"kill file: {reason}", flatten=flatten, source="kill_file")

    async def _watch_kill_file(self) -> None:
        while True:
            await asyncio.sleep(_KILL_FILE_POLL_S)
            self._check_kill_file()

    async def _guard(self, name: str, service: Service) -> None:
        """A side service that dies must be loud, but must not take trading down with it."""
        try:
            await service()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.exception("service %s failed", name)
            self.engine.alert(
                Severity.ERROR, "SERVICE_FAILED", f"{name} stopped: {type(exc).__name__}: {exc}"
            )

    # ------------------------------------------------------------------
    # core loop
    # ------------------------------------------------------------------

    def _beat(self, force: bool = False) -> None:
        cfg = self.engine.config
        now = self.wall.monotonic()
        if not force and now - self._last_hb < cfg.watchdog.heartbeat_interval_s:
            return
        self._last_hb = now
        self._hb_seq += 1
        payload = {
            "wall_ts": self.wall.now(),
            "pid": os.getpid(),
            "seq": self._hb_seq,
            "speed": self.speed,
            "backlog": self.backlog,
            "engine": self.engine.heartbeat(),
        }
        try:
            write_heartbeat(self.heartbeat_path, payload)
        except OSError as exc:
            # The watchdog will see the heartbeat go stale; say why in the log as well.
            log.error("cannot write heartbeat %s: %s", self.heartbeat_path, exc)
        # The stored row is how the next start learns where this run's clock had got to, so
        # its interval is measured in market time (the same thing unless the clock is accelerated).
        market = self.clock.monotonic()
        if force or market - self._last_hb_row >= cfg.persistence.heartbeat_row_s:
            self._last_hb_row = market
            self.engine.store.record_heartbeat(self.clock.now(), payload)

    async def _on_timer(self) -> None:
        await self.engine.on_timer()
        self._beat()
        if self.backlog > _BACKLOG_ALERT:
            if not self._backlog_alerted:
                self._backlog_alerted = True
                self.engine.alert(
                    Severity.ERROR,
                    "CORE_BACKLOG",
                    f"{self.backlog} events are waiting: the core loop cannot keep up with the feed",
                )
        elif self.backlog < _BACKLOG_ALERT // 10:
            self._backlog_alerted = False

    async def _run_command(self, command: _Command) -> None:
        try:
            with log_context(command=command.name, source=command.source):
                result = await command.func()
        except Exception as exc:
            # A refused or failed operator command is reported to the operator, not fatal.
            if not isinstance(exc, ValueError | TradesysError):
                log.exception("command %s failed", command.name)
            if not command.future.done():
                command.future.set_exception(exc)
        else:
            if not command.future.done():
                command.future.set_result(result)

    async def _core(self) -> None:
        engine = self.engine
        handled = 0
        while self._stop_reason is None:
            if not self._mail:
                self._wake.clear()
                await self._wake.wait()
                continue
            kind, payload = self._mail.popleft()
            if kind == "quote":
                await engine.process_quote(self._quotes.pop(payload))
            elif kind == "bar":
                await engine.process_bar(payload, source=self.feed.name)
            elif kind == "status":
                engine.on_feed_status(payload)
            elif kind == "timer":
                self._timer_queued = False
                await self._on_timer()
            elif kind == "act":
                await engine.on_timer()
            elif kind == "command":
                await self._run_command(payload)
            elif kind == "eof":
                self.request_stop("the feed has no more data")
            self.counters[kind] += 1
            handled += 1
            if handled % _YIELD_EVERY == 0:
                await asyncio.sleep(0)  # simulated venues never suspend: let the other tasks breathe

    # ------------------------------------------------------------------
    # lifecycle
    # ------------------------------------------------------------------

    async def _startup(self) -> None:
        engine = self.engine
        await engine.start()
        self._accepting = True
        self._check_kill_file()  # a kill file left behind applies before any data flows
        base = engine.config.data.base_timeframe
        want = engine.config.data.warmup_base_bars
        history: dict[str, list[Bar]] = {}
        for symbol in engine.symbols:
            history[symbol] = await self.feed.history(symbol, base, want) if want else []
        warmed = await engine.warmup(merge_bars(history))
        need = engine.required_warmup_bars()
        shortest = min((len(bars) for bars in history.values()), default=0)
        log.info("warm-up complete: %d bars applied (%d needed per symbol)", warmed, need)
        if shortest < need:
            engine.alert(
                Severity.WARNING,
                "WARMUP_INCOMPLETE",
                f"only {shortest} warm-up bars were available but strategies and regimes need {need}; "
                "strategies stay silent until their history is complete",
            )
        self._beat(force=True)

    def _install_signals(self, loop: asyncio.AbstractEventLoop) -> list[int]:
        installed: list[int] = []

        def done(task: asyncio.Task[ReloadPlan]) -> None:
            if not task.cancelled() and task.exception() is not None:
                log.error("reload on SIGHUP failed: %s", task.exception())

        def reload() -> None:
            loop.create_task(self.reload(source="SIGHUP")).add_done_callback(done)

        handlers: list[tuple[int, Callable[[], None]]] = [
            (signal.SIGTERM, lambda: self.request_stop("SIGTERM")),
            (signal.SIGINT, lambda: self.request_stop("SIGINT")),
        ]
        if hasattr(signal, "SIGHUP"):
            handlers.append((signal.SIGHUP, reload))
        for signum, handler in handlers:
            with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
                loop.add_signal_handler(signum, handler)
                installed.append(signum)
        return installed

    async def run(self, *, install_signals: bool = True) -> int:
        """Run until stopped.  Returns the process exit code."""
        loop = asyncio.get_running_loop()
        signals = self._install_signals(loop) if install_signals else []
        tasks: list[asyncio.Task[None]] = []
        delivery: asyncio.Task[None] | None = None
        if self.dispatcher is not None:
            delivery = loop.create_task(self.dispatcher.run(), name="alerts")
        cancelled = False
        try:
            await self._startup()
            tasks.append(loop.create_task(self._pump(), name="feed"))
            tasks.append(loop.create_task(self._tick(), name="timer"))
            tasks.append(loop.create_task(self._watch_kill_file(), name="kill-file"))
            for name, service in self._services:
                tasks.append(loop.create_task(self._guard(name, service), name=name))
            self.ready.set()
            await self._core()
        except asyncio.CancelledError:
            cancelled = True
            self._stop_reason = self._stop_reason or "cancelled"
        except (ConfigError, BrokerAuthError) as exc:
            # Restarting cannot fix a refused configuration or refused credentials.
            self._exit_code = EXIT_CONFIG
            self._stop_reason = f"refused to start: {exc}"
            log.critical("cannot run: %s", exc)
            with contextlib.suppress(Exception):
                self.engine.alert(Severity.CRITICAL, "STARTUP_REFUSED", str(exc))
        except Exception as exc:
            self._exit_code = EXIT_FAULT
            self._stop_reason = f"fault: {type(exc).__name__}: {exc}"
            log.critical(
                "engine fault; exiting so the supervisor can restart from persisted state", exc_info=True
            )
            with contextlib.suppress(Exception):
                self.engine.record("ENGINE_FAULT", {"error": f"{type(exc).__name__}: {exc}"})
                self.engine.alert(
                    Severity.CRITICAL,
                    "ENGINE_FAULT",
                    f"internal error, restarting from persisted state: {type(exc).__name__}: {exc}",
                )
        finally:
            await self._cleanup(tasks, delivery)
            for signum in signals:
                with contextlib.suppress(Exception):
                    loop.remove_signal_handler(signum)
        if cancelled:
            raise asyncio.CancelledError
        return self._exit_code

    async def _cleanup(self, tasks: list[asyncio.Task[None]], delivery: asyncio.Task[None] | None) -> None:
        self._accepting = False
        reason = self._stop_reason or "stopped"
        for kind, payload in self._mail:
            if kind == "command" and not payload.future.done():
                payload.future.set_exception(RunnerStopped(f"the engine is stopping: {reason}"))
        self._mail.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        with contextlib.suppress(Exception):
            await self.feed.close()
        try:
            if self.engine.running:
                with contextlib.suppress(Exception):
                    self._beat(force=True)  # leave the final clock reading for the next start
                await asyncio.wait_for(self.engine.shutdown(reason), timeout=30.0)
            else:  # start-up never completed: just let go of the venue connections
                for book in self.engine.books.values():
                    with contextlib.suppress(Exception):
                        await book.adapter.close()
        except Exception:
            log.exception("engine shutdown did not complete cleanly")
        if self.dispatcher is not None:
            await self.dispatcher.close()
        if delivery is not None:
            delivery.cancel()
            await asyncio.gather(delivery, return_exceptions=True)
