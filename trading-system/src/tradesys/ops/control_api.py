"""Local control API (HTTP + JSON).

Bound to the loopback interface by default and protected by a bearer token read
from the environment.  There is no unauthenticated mode: if the token is missing
the engine refuses to start with the API enabled, because an open kill/resume
endpoint is a way to trade (or stop trading) without authority.

``GET /health`` is the only open route and discloses nothing but liveness.
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from aiohttp import web

from tradesys.config.schema import ControlApiConfig
from tradesys.core.errors import ConfigError
from tradesys.core.serde import dumps
from tradesys.engine.runner import RunnerStopped
from tradesys.ops.control import CommandError, Controller

log = logging.getLogger("tradesys.api")

_MIN_TOKEN_LEN = 16
_MAX_BODY = 64 * 1024
_GET = ("status", "summary")
_POST = ("kill", "halt", "resume", "flatten", "reload", "reinstate", "stop")

Handler = Callable[[web.Request], Awaitable[web.StreamResponse]]


def api_token(cfg: ControlApiConfig, env: Mapping[str, str] | None = None) -> str:
    env = os.environ if env is None else env
    token = env.get(cfg.token_env, "").strip()
    if len(token) < _MIN_TOKEN_LEN:
        raise ConfigError(
            f"control_api is enabled but {cfg.token_env} is not set to a token of at least "
            f"{_MIN_TOKEN_LEN} characters (set one, or disable control_api)"
        )
    return token


def _json(payload: Any, status: int = 200) -> web.Response:
    return web.Response(text=dumps(payload), status=status, content_type="application/json")


def build_app(controller: Controller, token: str) -> web.Application:
    expected = f"Bearer {token}".encode()

    @web.middleware
    async def guard(request: web.Request, handler: Handler) -> web.StreamResponse:
        if request.path != "/health":
            supplied = request.headers.get("Authorization", "").encode()
            if not hmac.compare_digest(supplied, expected):
                log.warning(
                    "unauthorised control request %s %s from %s", request.method, request.path, request.remote
                )
                return _json({"error": "unauthorised"}, 401)
        try:
            return await handler(request)
        except web.HTTPException:
            raise
        except CommandError as exc:
            return _json({"error": str(exc)}, 400)
        except RunnerStopped as exc:
            return _json({"error": str(exc)}, 503)
        except Exception as exc:
            log.exception("control request %s failed", request.path)
            return _json({"error": f"{type(exc).__name__}: {exc}"}, 500)

    async def health(_request: web.Request) -> web.Response:
        ready = controller.ready
        return _json({"status": "ok" if ready else "starting"}, 200 if ready else 503)

    def reader(command: str) -> Handler:
        async def handle(request: web.Request) -> web.Response:
            return _json(await controller.execute(command, {}, source=f"api:{request.remote}"))

        return handle

    def writer(command: str) -> Handler:
        async def handle(request: web.Request) -> web.Response:
            args: Any = {}
            if request.can_read_body:
                try:
                    args = json.loads(await request.text() or "{}")
                except ValueError as exc:
                    raise CommandError(f"the request body is not valid JSON: {exc}") from exc
            if not isinstance(args, dict):
                raise CommandError("the request body must be a JSON object")
            reply = await controller.execute(command, args, source=f"api:{request.remote}")
            return _json(reply)

        return handle

    app = web.Application(middlewares=[guard], client_max_size=_MAX_BODY)
    app.router.add_get("/health", health)
    for command in _GET:
        app.router.add_get(f"/{command}", reader(command))
    for command in _POST:
        app.router.add_post(f"/{command}", writer(command))
    return app


class ControlApiServer:
    def __init__(self, cfg: ControlApiConfig, controller: Controller, token: str) -> None:
        self._cfg = cfg
        self._app = build_app(controller, token)
        self._runner: web.AppRunner | None = None
        self.port = cfg.port
        #: Set once the socket is listening (and ``port`` holds the real port).
        self.started = asyncio.Event()

    async def start(self) -> None:
        runner = web.AppRunner(self._app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, self._cfg.host, self._cfg.port)
        await site.start()
        self._runner = runner
        for address in runner.addresses:
            self.port = int(address[1])  # the real port when the configuration asked for 0
            break
        self.started.set()
        log.info("control API listening on %s:%d", self._cfg.host, self.port)

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None

    async def serve(self) -> None:
        """Serve until cancelled."""
        await self.start()
        try:
            await asyncio.Event().wait()
        finally:
            await self.stop()
