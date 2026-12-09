"""The real live application, run inside the test's event loop on an accelerated market.

Nothing is mocked: ``LiveApp`` reads a configuration file, takes the process
lock, opens the store and the journal, starts the engine, the feed pump, the
timers, the kill-file watcher and the control API.  The only concessions are a
synthetic market that runs several hundred times faster than real time and a
strategy that trades when the test tells it to.
"""

from __future__ import annotations

import asyncio
import copy
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import aiohttp
import yaml

from tests.engine_helpers import Plan, Scripted, scripted_config
from tests.helpers import base_config_dict
from tradesys.app import LiveApp

TOKEN = "live-test-token-0123456789abcdef"
START = "2026-03-10T09:00:00Z"  # a Tuesday morning: the market is open whatever day the tests run


class LiveHarness:
    def __init__(
        self,
        root: Path,
        mutate: Callable[[dict[str, Any]], None] | None = None,
        *,
        start: str = START,
        speed: float = 600.0,
        warmup: int = 300,
    ) -> None:
        Scripted.plans.clear()
        Scripted.seen.clear()
        self.root = root
        self.raw: dict[str, Any] = copy.deepcopy(base_config_dict())
        scripted_config(self.raw)
        self.raw["system"]["data_dir"] = "var"  # relative: resolved against the config file
        self.raw["data"].update(
            warmup_base_bars=warmup,
            history_bars=500,
            feed={"type": "synthetic", "speed": speed, "seed": 3, "start": start},
        )
        # One market second is under two milliseconds of real time at this speed, so the
        # freshness limits are widened in proportion (the schema insists on it).
        self.raw["data"]["guard"] = {
            "max_feed_age_ms": 60_000,
            "max_bar_delay_ms": 240_000,
            "stale_feed_halt_s": 600.0,
        }
        self.raw["risk"]["filters"] = {"max_quote_age_ms": 60_000, "max_intent_age_ms": 240_000}
        self.raw["control_api"] = {"enabled": True, "port": 0}
        if mutate is not None:
            mutate(self.raw)
        self.config_path = root / "system.yaml"
        self.write()
        self.env: dict[str, str] = {"TRADESYS_API_TOKEN": TOKEN}
        self.app: LiveApp | None = None
        self.task: asyncio.Task[int] | None = None
        self._session: aiohttp.ClientSession | None = None

    def write(self) -> None:
        self.config_path.write_text(yaml.safe_dump(self.raw), encoding="utf-8")

    @property
    def data_dir(self) -> Path:
        return self.root / "var"

    @property
    def base_url(self) -> str:
        assert self.app is not None and self.app.api is not None
        return f"http://127.0.0.1:{self.app.api.port}"

    def plan(self, strategy: str, symbol: str, *plans: Plan) -> None:
        Scripted.plans.setdefault((strategy, symbol), deque()).extend(plans)

    # -- lifecycle ----------------------------------------------------------

    async def start(self) -> LiveHarness:
        self.app = LiveApp(self.config_path, env=self.env)
        self.task = asyncio.create_task(self.app.run(install_signals=False))
        async with asyncio.timeout(30):
            while self.app.runner is None or not self.app.runner.ready.is_set():
                if self.task.done():
                    raise AssertionError(f"the app exited during start-up with code {self.task.result()}")
                await asyncio.sleep(0.01)
            if self.app.api is not None:
                await self.app.api.started.wait()
        self._session = aiohttp.ClientSession()
        return self

    async def wait_exit(self, within: float = 30.0) -> int:
        assert self.task is not None
        return await asyncio.wait_for(self.task, within)

    async def stop(self) -> int:
        """Ask for a clean stop through the API and return the exit code."""
        status, _reply = await self.post("/stop", {"reason": "test finished"})
        assert status == 200
        return await self.wait_exit()

    async def close(self) -> None:
        if self._session is not None:
            await self._session.close()
            self._session = None
        if self.task is not None and not self.task.done():
            if self.app is not None and self.app.runner is not None:
                self.app.runner.request_stop("test teardown")
            try:
                await asyncio.wait_for(self.task, 30)
            except (TimeoutError, asyncio.CancelledError):
                self.task.cancel()
                await asyncio.gather(self.task, return_exceptions=True)

    # -- control API --------------------------------------------------------

    def _headers(self, token: str | None) -> dict[str, str]:
        return {} if token is None else {"Authorization": f"Bearer {token}"}

    async def get(self, path: str, *, token: str | None = TOKEN) -> tuple[int, Any]:
        assert self._session is not None
        async with self._session.get(self.base_url + path, headers=self._headers(token)) as reply:
            return reply.status, await reply.json(content_type=None)

    async def post(self, path: str, body: Any = None, *, token: str | None = TOKEN) -> tuple[int, Any]:
        assert self._session is not None
        async with self._session.post(
            self.base_url + path, json={} if body is None else body, headers=self._headers(token)
        ) as reply:
            return reply.status, await reply.json(content_type=None)

    async def status(self) -> dict[str, Any]:
        code, payload = await self.get("/status")
        assert code == 200, payload
        return payload  # type: ignore[no-any-return]

    async def until(
        self, predicate: Callable[[dict[str, Any]], bool], *, within: float = 20.0, what: str = "condition"
    ) -> dict[str, Any]:
        """Poll ``/status`` until ``predicate`` holds; returns that status."""
        last: dict[str, Any] = {}
        try:
            async with asyncio.timeout(within):
                while True:
                    last = await self.status()
                    if predicate(last):
                        return last
                    await asyncio.sleep(0.05)
        except TimeoutError:
            raise AssertionError(
                f"{what} not reached within {within}s; halts={last.get('halts')} "
                f"counters={last.get('counters')} runner={last.get('runner')}"
            ) from None


async def eventually(predicate: Callable[[], bool], *, within: float = 10.0, what: str = "condition") -> None:
    """Wait for something that is not visible through the API."""
    deadline = asyncio.get_running_loop().time() + within
    while True:
        if predicate():
            return
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError(f"{what} not reached within {within}s")
        await asyncio.sleep(0.02)


def positions(status: dict[str, Any], book: str = "paper") -> list[dict[str, Any]]:
    return list(status["books"][book]["positions"])


def open_orders(status: dict[str, Any], book: str = "paper") -> list[dict[str, Any]]:
    return list(status["books"][book]["open_orders"])


def halt_keys(status: dict[str, Any]) -> list[str]:
    return sorted(h["key"] for h in status["halts"])
