"""Stand-ins shared by the operations, CLI and feed test suites.

Everything here replaces something *outside* the code under test: the passing
of time, an engine process, a venue account, an HTTP endpoint.  Nothing in this
module knows how the code under test is written beyond its public contract.
"""

from __future__ import annotations

import asyncio
import copy
import json
import threading
from collections import deque
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from aiohttp import web

from tests.helpers import base_config_dict
from tradesys.config.loader import parse_config
from tradesys.config.schema import AppConfig
from tradesys.core.clock import SimClock
from tradesys.core.types import OrderType, Severity, Side
from tradesys.execution.broker.base import (
    BrokerOrder,
    BrokerOrderState,
    BrokerPosition,
    OrderRequest,
    SubmitResult,
)
from tradesys.execution.broker.paper import FaultInjector
from tradesys.ops.alerts import Alert
from tradesys.ops.process import write_heartbeat

ZERO = Decimal(0)

# ---------------------------------------------------------------------------
# time
# ---------------------------------------------------------------------------


class ModuleProxy:
    """Stands in for a module *inside one module under test*.

    Only the named attributes are replaced; everything else is the real thing, and
    no other user of the real module is affected.
    """

    def __init__(self, module: Any, **overrides: Any) -> None:
        self._module = module
        self._overrides = overrides

    def __getattr__(self, name: str) -> Any:
        if name in self._overrides:
            return self._overrides[name]
        return getattr(self._module, name)


class AsyncioProxy(ModuleProxy):
    """``asyncio`` with some functions replaced (``sleep``, ``wait_for``, ``create_subprocess_exec``)."""

    def __init__(self, **overrides: Any) -> None:
        super().__init__(asyncio, **overrides)


class VirtualSleep:
    """An injectable ``sleep`` that moves a :class:`SimClock` instead of waiting.

    ``speed`` is market seconds per slept second, as for the paced feeds.
    """

    def __init__(self, clock: SimClock, speed: float = 1.0) -> None:
        self.clock = clock
        self.speed = speed
        self.calls: list[float] = []

    async def __call__(self, seconds: float) -> None:
        assert len(self.calls) < 2_000_000, "the code under test is spinning instead of making progress"
        self.calls.append(seconds)
        self.clock.advance(max(seconds, 0.0) * self.speed)
        await asyncio.sleep(0)

    @property
    def total(self) -> float:
        return sum(self.calls)


async def no_sleep(_seconds: float) -> None:
    return None


class SleepyClock(SimClock):
    """A :class:`SimClock` on a machine that can be suspended.

    While the machine sleeps the wall clock moves on and the running clock stands
    still - which is how a process tells afterwards that it was not running.
    """

    def __init__(self, start: datetime) -> None:
        super().__init__(start)
        self.slept = 0.0

    def suspend(self, seconds: float) -> None:
        self.slept += seconds
        self.advance(seconds)

    def monotonic(self) -> float:
        return super().monotonic() - self.slept


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

Mutate = Callable[[dict[str, Any]], None]


def raw_config(*mutations: Mutate | None) -> dict[str, Any]:
    raw = copy.deepcopy(base_config_dict())
    for mutate in mutations:
        if mutate is not None:
            mutate(raw)
    return raw


def build_config(*mutations: Mutate | None) -> AppConfig:
    return parse_config(raw_config(*mutations))


def write_config(path: Path, *mutations: Mutate | None) -> Path:
    """Write the base configuration (after ``mutations``) as a YAML file and return its path."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(raw_config(*mutations)), encoding="utf-8")
    return path


def real_venue(raw: dict[str, Any]) -> None:
    """Every strategy trades a live book on a real (OANDA practice) account."""
    raw["books"] = {"live": {"venue": {"type": "oanda"}}}
    raw["data"]["feed"] = {"type": "oanda"}
    for strategy in raw["strategies"]:
        strategy["mode"] = "live"


# ---------------------------------------------------------------------------
# alert sinks
# ---------------------------------------------------------------------------


class CollectingSink:
    """An alert sink that remembers what it was sent and can be told to fail."""

    def __init__(
        self,
        name: str = "collect",
        min_severity: Severity = Severity.DEBUG,
        *,
        fail: int = 0,
        error: Callable[[], BaseException] = lambda: RuntimeError("sink is down"),
        log: list[tuple[str, str]] | None = None,
    ) -> None:
        self.name = name
        self.min_severity = min_severity
        #: Number of upcoming ``send`` calls that raise (-1: all of them).
        self.fail = fail
        self._error = error
        self.attempts = 0
        self.sent: list[Alert] = []
        self.closed = 0
        #: Optional shared journal of (sink name, alert code), to observe ordering across sinks.
        self._log = log

    async def send(self, alert: Alert) -> None:
        self.attempts += 1
        if self.fail != 0:
            if self.fail > 0:
                self.fail -= 1
            raise self._error()
        self.sent.append(alert)
        if self._log is not None:
            self._log.append((self.name, alert.code))

    async def close(self) -> None:
        self.closed += 1

    def codes(self) -> list[str]:
        return [alert.code for alert in self.sent]


# ---------------------------------------------------------------------------
# the engine process, as the watchdog sees it
# ---------------------------------------------------------------------------

Behaviour = Callable[["FakeEngine"], None]


class FakeEngine:
    """A scripted engine process: a pid, an exit status, and reactions to signals.

    ``on_poll`` runs each time the supervisor waits on the process (one supervision
    interval), ``on_terminate`` when it receives SIGTERM.  SIGKILL always ends it
    with status -9, as the operating system would.
    """

    def __init__(self, pid: int, command: tuple[str, ...]) -> None:
        self.pid = pid
        self.command = command
        self.returncode: int | None = None
        self.signals: list[str] = []
        self.polls = 0
        self.on_poll: Behaviour | None = None
        self.on_terminate: Behaviour | None = None
        self._exited = asyncio.Event()

    def exit(self, code: int) -> None:
        if self.returncode is None:
            self.returncode = code
            self._exited.set()

    async def wait(self) -> int:
        if self.returncode is None:
            self.polls += 1
            if self.on_poll is not None:
                self.on_poll(self)
        await self._exited.wait()
        assert self.returncode is not None
        return self.returncode

    def terminate(self) -> None:
        if self.returncode is not None:
            raise ProcessLookupError
        self.signals.append("TERM")
        if self.on_terminate is not None:
            self.on_terminate(self)

    def kill(self) -> None:
        if self.returncode is not None:
            raise ProcessLookupError
        self.signals.append("KILL")
        self.exit(-9)


class EngineLauncher:
    """Replaces process creation: every launch takes the next scripted behaviour.

    When the script runs out the last behaviour repeats, so "an engine that always
    does X" is a one-element script.
    """

    def __init__(self, *script: Behaviour) -> None:
        self.script: deque[Behaviour] = deque(script)
        self.engines: list[FakeEngine] = []
        self._last: Behaviour | None = None
        #: Called just before each launch (index of the launch about to happen).
        self.before_launch: Callable[[int], None] | None = None

    async def __call__(self, *command: str, **_kwargs: Any) -> FakeEngine:
        if self.before_launch is not None:
            self.before_launch(len(self.engines))
        assert len(self.engines) < 200, "the supervisor is restarting the engine without bound"
        behaviour = self.script.popleft() if self.script else self._last
        assert behaviour is not None, "no behaviour scripted for this launch"
        self._last = behaviour
        engine = FakeEngine(40_000 + len(self.engines), tuple(command))
        behaviour(engine)
        self.engines.append(engine)
        return engine


def exits(code: int, after_polls: int = 0) -> Behaviour:
    """The process ends by itself with ``code`` (at once, or after some supervision intervals)."""

    def behave(engine: FakeEngine) -> None:
        if after_polls <= 0:
            engine.exit(code)
            return

        def poll(e: FakeEngine) -> None:
            if e.polls >= after_polls:
                e.exit(code)

        engine.on_poll = poll

    return behave


def beat(data_dir: Path, clock: SimClock, engine: FakeEngine, **engine_fields: Any) -> None:
    """Write the heartbeat a healthy core loop would write right now."""
    payload = {
        "wall_ts": clock.now(),
        "pid": engine.pid,
        "seq": engine.polls,
        "engine": {"market_open": True, "feed_age_s": 0.5, "store_ok": True, **engine_fields},
    }
    data_dir.mkdir(parents=True, exist_ok=True)
    write_heartbeat(data_dir / "heartbeat.json", payload)


# ---------------------------------------------------------------------------
# a venue account, as the emergency procedure sees it
# ---------------------------------------------------------------------------


@dataclass
class FakeVenue:
    """A real-venue account in miniature: resting orders, net positions, market orders that fill at once.

    It keeps to the adapter contract (only ``BrokerError`` subclasses are raised, and
    only when a test injects them) and records every mutating call.
    """

    name: str = "fake-venue"
    is_simulated: bool = False
    orders: dict[str, BrokerOrder] = field(default_factory=dict)
    net: dict[str, Decimal] = field(default_factory=dict)
    faults: FaultInjector = field(default_factory=FaultInjector)
    submitted: list[OrderRequest] = field(default_factory=list)
    cancelled: list[str] = field(default_factory=list)
    calls: list[str] = field(default_factory=list)
    connected: int = 0
    closed: int = 0
    #: Symbols whose market orders the venue kills unfilled (FOK without liquidity).
    illiquid: set[str] = field(default_factory=set)
    _seq: int = 0

    # -- set-up -------------------------------------------------------------

    def rest(
        self,
        client_id: str | None,
        symbol: str = "EUR_USD",
        *,
        side: Side = Side.BUY,
        qty: str = "1000",
        kind: OrderType = OrderType.LIMIT,
    ) -> str:
        """Put a resting order on the book; returns the venue's id for it."""
        self._seq += 1
        venue_id = f"v{self._seq}"
        price = Decimal("1.0")
        self.orders[venue_id] = BrokerOrder(
            broker_order_id=venue_id,
            client_order_id=client_id,
            symbol=symbol,
            side=side,
            qty=Decimal(qty),
            filled_qty=ZERO,
            state=BrokerOrderState.WORKING,
            order_type=kind,
            limit_price=price if kind is OrderType.LIMIT else None,
            stop_price=price if kind is OrderType.STOP else None,
        )
        return venue_id

    def hold(self, symbol: str, qty: str) -> None:
        self.net[symbol] = Decimal(qty)

    def resting(self) -> list[str | None]:
        return [order.client_order_id for order in self.orders.values()]

    # -- adapter contract ---------------------------------------------------

    async def connect(self) -> None:
        self.calls.append("connect")
        self.faults.check("connect")
        self.connected += 1

    async def close(self) -> None:
        self.calls.append("close")
        self.closed += 1

    async def open_orders(self) -> list[BrokerOrder]:
        self.calls.append("open_orders")
        self.faults.check("open_orders")
        return list(self.orders.values())

    async def positions(self) -> list[BrokerPosition]:
        self.calls.append("positions")
        self.faults.check("positions")
        return [BrokerPosition(symbol, qty) for symbol, qty in sorted(self.net.items()) if qty != ZERO]

    async def cancel_order(self, client_order_id: str, broker_order_id: str | None) -> bool:
        self.calls.append(f"cancel:{client_order_id}")
        self.faults.check("cancel_order", client_order_id)
        for venue_id, order in list(self.orders.items()):
            if venue_id == broker_order_id or (
                broker_order_id is None and order.client_order_id == client_order_id
            ):
                del self.orders[venue_id]
                self.cancelled.append(client_order_id)
                return True
        return False

    async def submit_order(self, request: OrderRequest) -> SubmitResult:
        self.calls.append(f"submit:{request.symbol}")
        self.faults.check("submit_order", request)
        self.submitted.append(request)
        self._seq += 1
        venue_id = f"v{self._seq}"
        if request.order_type is not OrderType.MARKET:
            raise AssertionError("the emergency procedure may only send market orders")
        if request.symbol in self.illiquid:
            return SubmitResult(venue_id, BrokerOrderState.CANCELED, (), "INSUFFICIENT_LIQUIDITY")
        held = self.net.get(request.symbol, ZERO)
        signed = request.qty * request.side.sign
        if request.reduce_only:
            if held == ZERO or (held > ZERO) == (signed > ZERO):
                return SubmitResult(venue_id, BrokerOrderState.CANCELED, (), "NOTHING_TO_REDUCE")
            if abs(signed) > abs(held):
                signed = -held
        self.net[request.symbol] = held + signed
        self.faults.check("submit_order", request, after=True)
        return SubmitResult(venue_id, BrokerOrderState.FILLED)


# ---------------------------------------------------------------------------
# HTTP endpoints for code that owns its own event loop (the CLI)
# ---------------------------------------------------------------------------


class LoopThread:
    """An event loop on a background thread, for servers a synchronous test talks to."""

    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run, name="test-server-loop", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def run(self, coro: Coroutine[Any, Any, Any], timeout: float = 10.0) -> Any:
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def stop(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=10.0)
        self.loop.close()


class LocalServer:
    """An HTTP application on a loopback port picked by the operating system."""

    def __init__(self, host: str = "127.0.0.1") -> None:
        self.host = host
        self.port = 0
        self._runner: web.AppRunner | None = None

    async def handle(self, request: web.Request) -> web.StreamResponse:
        raise NotImplementedError

    async def start(self) -> None:
        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", self.handle)
        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        site = web.TCPSite(self._runner, self.host, 0)
        await site.start()
        self.port = int(self._runner.addresses[0][1])

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    @property
    def url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"


Reply = tuple[int, Any]


class RecordingApi(LocalServer):
    """Records each request and answers from a table.

    It stands in for the engine's control API, a chat webhook or any other HTTP
    endpoint.  ``replies`` maps a path (``/kill``) to ``(status, payload)``; a ``str``
    payload is sent as-is with ``text/html`` (what a proxy in front of the real thing
    would send), ``None`` as an empty body, anything else as JSON.  Unlisted paths
    answer ``200 {"ok": true}``.
    """

    def __init__(self, replies: dict[str, Reply] | None = None, host: str = "127.0.0.1") -> None:
        super().__init__(host)
        self.replies: dict[str, Reply] = dict(replies or {})
        self.requests: list[dict[str, Any]] = []

    async def handle(self, request: web.Request) -> web.StreamResponse:
        raw = await request.text()
        body: Any = None
        if raw:
            try:
                body = json.loads(raw)
            except ValueError:
                body = raw
        self.requests.append(
            {
                "method": request.method,
                "path": request.path,
                "authorization": request.headers.get("Authorization"),
                "content_type": request.content_type,
                "body": body,
            }
        )
        status, payload = self.replies.get(request.path, (200, {"ok": True}))
        if payload is None:
            return web.Response(status=status)
        if isinstance(payload, str):
            return web.Response(status=status, text=payload, content_type="text/html")
        return web.json_response(payload, status=status)

    def paths(self) -> list[str]:
        return [f"{r['method']} {r['path']}" for r in self.requests]

    def bodies(self) -> list[Any]:
        return [r["body"] for r in self.requests]


class FakeTelegram(LocalServer):
    """The three Bot API methods the system uses, with the real API's offset semantics.

    ``getUpdates`` returns the pending updates whose id is at least ``offset`` and
    forgets the ones below it.  With nothing pending it holds the request for the
    requested long-poll ``timeout`` (scaled by ``seconds_per_second`` so that tests do
    not wait for real) and then answers with an empty list, as the real service does.
    """

    def __init__(self, token: str = "4242:TEST-TOKEN", seconds_per_second: float = 0.0) -> None:
        super().__init__()
        self.token = token
        self.seconds_per_second = seconds_per_second
        self.said: list[dict[str, Any]] = []
        self.polls: list[dict[str, Any]] = []
        self.pending: list[dict[str, Any]] = []
        #: HTTP statuses to answer the next calls of a method with, instead of serving them.
        self.fail: dict[str, list[int]] = {"sendMessage": [], "getUpdates": [], "getMe": []}
        self.username = "tradesys_bot"
        self.unknown: list[str] = []
        self._next_id = 5000

    @property
    def base_url(self) -> str:
        return self.url

    def push(self, update: dict[str, Any]) -> int:
        """Queue a raw update; returns its update id."""
        self._next_id += 1
        self.pending.append({"update_id": self._next_id, **update})
        return self._next_id

    def message(self, text: Any, chat_id: Any, **message_fields: Any) -> int:
        """Queue an ordinary chat message."""
        return self.push({"message": {"text": text, "chat": {"id": chat_id}, **message_fields}})

    def texts(self) -> list[str]:
        return [payload["text"] for payload in self.said]

    async def handle(self, request: web.Request) -> web.StreamResponse:
        prefix = f"/bot{self.token}/"
        if not request.path.startswith(prefix):
            self.unknown.append(request.path)
            return web.json_response(
                {"ok": False, "error_code": 401, "description": "Unauthorized"}, status=401
            )
        method = request.path[len(prefix) :]
        payload = await request.json()
        if self.fail.get(method):
            status = self.fail[method].pop(0)
            return web.json_response(
                {"ok": False, "error_code": status, "description": "failed"}, status=status
            )
        if method == "getMe":
            return web.json_response(
                {"ok": True, "result": {"id": 4242, "is_bot": True, "username": self.username}}
            )
        if method == "sendMessage":
            self.said.append(payload)
            return web.json_response({"ok": True, "result": {"message_id": len(self.said)}})
        if method == "getUpdates":
            self.polls.append(payload)
            offset = int(payload.get("offset") or 0)
            self.pending = [u for u in self.pending if u["update_id"] >= offset]
            if not self.pending:
                await asyncio.sleep(float(payload.get("timeout") or 0) * self.seconds_per_second)
            return web.json_response({"ok": True, "result": list(self.pending)})
        self.unknown.append(request.path)
        return web.json_response({"ok": False, "error_code": 404, "description": "Not Found"}, status=404)


def free_port() -> int:
    """A TCP port nothing is listening on (it was free a moment ago)."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])
