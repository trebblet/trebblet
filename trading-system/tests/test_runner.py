"""The live runner on its own: the mailbox loop around a real engine, fed by a scripted feed.

``tests/test_live.py`` runs the whole application; here the feed and the side services
are under the test's control, which is how the failure paths are reached.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

import pytest

from tests.engine_helpers import EngineRig
from tests.live_helpers import eventually
from tradesys.core.errors import BrokerAuthError, ConfigError
from tradesys.core.types import Bar, HaltScope, Severity, Timeframe
from tradesys.data.feed import FeedItem, FeedStatus
from tradesys.engine.engine import FEED_LINK_KEY, KILL_KEY, manual_key
from tradesys.engine.runner import EXIT_CONFIG, EXIT_FAULT, EXIT_OK, LiveRunner, RunnerStopped
from tradesys.ops.process import HEARTBEAT_FILE, read_heartbeat


class ScriptedFeed:
    """A feed that delivers what the test puts in its queue; an exception in the queue is raised."""

    name = "scripted"
    finite = False

    def __init__(self, history: dict[str, list[Bar]]) -> None:
        self._history = history
        self.queue: asyncio.Queue[FeedItem | Exception | None] = asyncio.Queue()
        self.subscriptions = 0
        self.closed = False

    async def history(self, symbol: str, timeframe: Timeframe, count: int) -> list[Bar]:
        return self._history.get(symbol, [])[-count:] if count > 0 else []

    async def stream(self) -> AsyncIterator[FeedItem]:
        self.subscriptions += 1
        while True:
            item = await self.queue.get()
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item

    async def close(self) -> None:
        self.closed = True


class RunnerRig:
    def __init__(self, data_dir: Path, *, warm: int = 300) -> None:
        def with_warmup(raw: dict[str, Any]) -> None:
            raw["data"]["warmup_base_bars"] = warm

        self.rig = EngineRig(with_warmup)
        history: dict[str, list[Bar]] = {}
        for bar in self.rig.make_history(warm):
            history.setdefault(bar.symbol, []).append(bar)
        self.rig.clock.set(self.rig.t)
        self.feed = ScriptedFeed(history)
        self.runner = LiveRunner(
            engine=self.rig.engine, feed=self.feed, clock=self.rig.clock, data_dir=data_dir, speed=1_000.0
        )
        self.task: asyncio.Task[int] | None = None

    @property
    def engine(self) -> Any:
        return self.rig.engine

    async def start(self) -> RunnerRig:
        self.task = asyncio.create_task(self.runner.run(install_signals=False))
        ready = asyncio.create_task(self.runner.ready.wait())
        done, _ = await asyncio.wait({self.task, ready}, timeout=10, return_when=asyncio.FIRST_COMPLETED)
        ready.cancel()
        assert self.task not in done, f"the runner exited during start-up: {self.task.result()}"
        assert self.runner.ready.is_set()
        return self

    async def stop(self) -> int:
        assert self.task is not None
        self.runner.request_stop("test finished")
        return await asyncio.wait_for(self.task, 10)

    def quote(self, symbol: str = "EUR_USD", mid: float = 1.1) -> Any:
        return self.rig._quote(symbol, mid)

    async def handled(self, kind: str, count: int) -> None:
        await eventually(lambda: self.runner.counters[kind] >= count, what=f"{count} {kind} items")


@pytest.fixture
async def make(tmp_path: Path) -> AsyncIterator[Callable[..., RunnerRig]]:
    rigs: list[RunnerRig] = []

    def build(**kwargs: Any) -> RunnerRig:
        rig = RunnerRig(tmp_path, **kwargs)
        rigs.append(rig)
        return rig

    yield build
    for rig in rigs:
        if rig.task is not None and not rig.task.done():
            rig.runner.request_stop("teardown")
            await asyncio.wait({rig.task}, timeout=10)


# --------------------------------------------------------------------------- mailbox


async def test_quotes_are_conflated_per_symbol_while_the_core_is_busy(make: Callable[..., RunnerRig]) -> None:
    """ "When the core falls behind it handles the newest quote, not a backlog of stale ones." """
    r = await make().start()
    before = r.runner.backlog
    for mid in (1.1001, 1.1002, 1.1003):
        r.runner.post(r.quote("EUR_USD", mid))
    r.runner.post(r.quote("GBP_USD", 1.25))
    assert r.runner.backlog == before + 2  # one slot per symbol, however many quotes arrived
    await r.handled("quote", 2)
    assert r.runner.counters["quotes_conflated"] == 2
    latest = r.engine.market.quote("EUR_USD")
    assert latest is not None and (latest.bid + latest.ask) / 2 == pytest.approx(1.1003)
    assert await r.stop() == EXIT_OK


async def test_commands_run_on_the_core_loop_and_are_refused_when_it_is_not_running(
    make: Callable[..., RunnerRig],
) -> None:
    r = make()
    with pytest.raises(RunnerStopped):
        await r.runner.resume(None, source="test")
    await r.start()
    key = await r.runner.halt(scope=HaltScope.SYMBOL, target="EUR_USD", reason="x", source="test")
    assert key == manual_key(HaltScope.SYMBOL, "EUR_USD") and r.engine.halts.is_set(key)
    # A refused command is the caller's problem, not the engine's.
    with pytest.raises(ValueError, match="unknown strategy"):
        await r.runner.halt(scope=HaltScope.STRATEGY, target="nobody", reason="x", source="test")
    with pytest.raises(ValueError, match="not started from a configuration file"):
        await r.runner.reload(source="test")
    assert r.runner.counters["command"] == 2 and r.task is not None and not r.task.done()

    # A command that arrives as the engine stops gets an answer instead of hanging.
    r.runner.request_stop("going down")
    late = asyncio.ensure_future(r.runner.resume(key, source="test"))
    with pytest.raises(RunnerStopped):
        await asyncio.wait_for(late, 10)
    assert await asyncio.wait_for(r.task, 10) == EXIT_OK
    with pytest.raises(RunnerStopped):
        await r.runner.flatten("x", source="test")


async def test_the_kill_switch_takes_effect_before_the_core_loop_gets_to_it(
    make: Callable[..., RunnerRig],
) -> None:
    r = await make().start()
    r.runner.post(r.quote())
    # No await between the request and the check: the halt does not wait for the mailbox.
    assert r.runner.kill("now", flatten=False, source="test") is True
    assert r.engine.halts.is_set(KILL_KEY)
    assert r.runner.kill("again", flatten=False, source="test") is False
    await r.handled("act", 2)
    assert await r.stop() == EXIT_OK


# --------------------------------------------------------------------------- feed and services


@pytest.mark.parametrize("failure", [ConnectionError("stream reset by peer"), None], ids=["raises", "ends"])
async def test_a_feed_that_stops_halts_entries_and_is_subscribed_again(
    make: Callable[..., RunnerRig], failure: Exception | None
) -> None:
    r = await make().start()
    r.feed.queue.put_nowait(FeedStatus("scripted", True, r.rig.clock.now(), "stream started"))
    r.feed.queue.put_nowait(failure)
    await eventually(lambda: r.engine.halts.is_set(FEED_LINK_KEY), what="the disconnect to be noticed")
    assert "FEED_DISCONNECTED" in r.rig.codes()
    assert r.task is not None and not r.task.done()  # a dead stream is not a dead engine

    # After a short back-off the runner subscribes again; data flowing means entries may resume.
    await eventually(lambda: r.feed.subscriptions == 2, within=5.0, what="a second subscription")
    r.feed.queue.put_nowait(FeedStatus("scripted", True, r.rig.clock.now(), "reconnected"))
    await eventually(lambda: not r.engine.halts.is_set(FEED_LINK_KEY), what="the halt to clear")
    assert await r.stop() == EXIT_OK and r.feed.closed


async def test_a_finite_feed_that_runs_out_stops_the_engine_cleanly(make: Callable[..., RunnerRig]) -> None:
    r = make()
    r.feed.finite = True
    await r.start()
    r.feed.queue.put_nowait(r.quote())
    r.feed.queue.put_nowait(None)
    assert r.task is not None
    assert await asyncio.wait_for(r.task, 10) == EXIT_OK
    assert r.runner.counters["quote"] == 1 and r.feed.subscriptions == 1
    assert r.rig.journal.records[-1].payload["reason"] == "the feed has no more data"


async def test_a_side_service_that_dies_is_reported_and_trading_goes_on(
    make: Callable[..., RunnerRig],
) -> None:
    r = make()

    async def broken() -> None:
        raise OSError("address already in use")

    r.runner.add_service("control-api", broken)
    await r.start()
    await eventually(lambda: "SERVICE_FAILED" in r.rig.codes(), what="the failure to be reported")
    alert = next(a for a in r.rig.notifier.alerts if a.code == "SERVICE_FAILED")
    assert alert.severity is Severity.ERROR
    assert "control-api" in alert.message and "address already in use" in alert.message
    r.runner.post(r.quote())
    await r.handled("quote", 1)
    assert await r.stop() == EXIT_OK


# --------------------------------------------------------------------------- start-up and shutdown


@pytest.mark.parametrize(
    ("error", "code", "alert"),
    [
        (BrokerAuthError("401: the token was refused"), EXIT_CONFIG, "STARTUP_REFUSED"),
        (ConfigError("books.live: the account is not a hedging account"), EXIT_CONFIG, "STARTUP_REFUSED"),
        (RuntimeError("store is missing a table"), EXIT_FAULT, "ENGINE_FAULT"),
    ],
    ids=["credentials", "configuration", "anything-else"],
)
async def test_a_start_up_failure_exits_with_a_code_the_supervisor_can_act_on(
    make: Callable[..., RunnerRig], monkeypatch: pytest.MonkeyPatch, error: Exception, code: int, alert: str
) -> None:
    """Restarting cannot fix refused credentials or a refused configuration; it can fix a crash."""
    r = make()

    async def refuse() -> None:
        raise error

    monkeypatch.setattr(r.engine, "start", refuse)
    assert await asyncio.wait_for(r.runner.run(install_signals=False), 10) == code
    assert alert in r.rig.codes()
    assert not r.runner.ready.is_set() and r.feed.closed and r.feed.subscriptions == 0


async def test_cancelling_the_runner_shuts_the_engine_down_and_propagates(
    make: Callable[..., RunnerRig],
) -> None:
    r = await make().start()
    assert r.task is not None
    r.task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await r.task
    assert not r.engine.running and r.feed.closed
    assert r.rig.journal_types()[-1] == "ENGINE_STOP"


@pytest.mark.parametrize(("warm", "reported"), [(0, True), (30, True), (300, False)])
async def test_too_little_history_for_the_warm_up_is_reported(
    make: Callable[..., RunnerRig], warm: int, reported: bool
) -> None:
    r = await make(warm=warm).start()
    assert ("WARMUP_INCOMPLETE" in r.rig.codes()) is reported
    assert r.engine.required_warmup_bars() > 30
    assert await r.stop() == EXIT_OK


async def test_the_heartbeat_carries_the_engines_vital_signs(
    make: Callable[..., RunnerRig], tmp_path: Path
) -> None:
    r = await make().start()
    first = read_heartbeat(tmp_path / HEARTBEAT_FILE)
    assert first is not None and first["seq"] >= 1 and first["backlog"] == 0
    assert first["engine"]["halt_level"] == "NONE"
    r.runner.kill("check the heartbeat", flatten=False, source="test")
    await eventually(
        lambda: (
            (read_heartbeat(tmp_path / HEARTBEAT_FILE) or {}).get("engine", {}).get("halt_level")
            == "EMERGENCY_HALT"
        ),
        within=5.0,
        what="the heartbeat to show the halt",
    )
    latest = read_heartbeat(tmp_path / HEARTBEAT_FILE)
    assert latest is not None and latest["seq"] > first["seq"]
    assert await r.stop() == EXIT_OK
    assert r.rig.store.last_heartbeat() is not None  # where the next start learns how far the clock got


async def test_an_unwritable_heartbeat_is_logged_and_does_not_stop_trading(
    make: Callable[..., RunnerRig], tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    (tmp_path / HEARTBEAT_FILE).mkdir()  # the file cannot be replaced by a regular file
    with caplog.at_level(logging.ERROR, logger="tradesys.runner"):
        r = await make().start()
        r.runner.post(r.quote())
        await r.handled("quote", 1)
        await r.handled("timer", 2)
    assert "cannot write heartbeat" in caplog.text
    assert await r.stop() == EXIT_OK
