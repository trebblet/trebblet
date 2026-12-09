"""Alerting.

The trading path only ever calls :meth:`Notifier.notify`, which is synchronous,
never blocks and never raises: an unreachable chat server must not be able to
delay an order or crash the engine.  Delivery happens on a background task with
de-duplication, a global rate limit and per-sink severity floors.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import smtplib
from collections import deque
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from email.message import EmailMessage
from typing import Any, Protocol

import aiohttp

from tradesys.config.schema import (
    AlertsConfig,
    DiscordSinkConfig,
    EmailSinkConfig,
    LogSinkConfig,
    TelegramSinkConfig,
    WebhookSinkConfig,
)
from tradesys.core.clock import Clock
from tradesys.core.errors import ConfigError
from tradesys.core.serde import to_jsonable
from tradesys.core.types import Severity
from tradesys.ops.logging_setup import RESERVED_LOG_FIELDS

log = logging.getLogger("tradesys.alerts")

_LOG_LEVEL = {
    Severity.DEBUG: logging.DEBUG,
    Severity.INFO: logging.INFO,
    Severity.WARNING: logging.WARNING,
    Severity.ERROR: logging.ERROR,
    Severity.CRITICAL: logging.CRITICAL,
}


@dataclass(frozen=True, slots=True)
class Alert:
    ts: datetime
    severity: Severity
    code: str
    message: str
    context: Mapping[str, Any] = field(default_factory=dict)

    def text(self) -> str:
        extra = " ".join(f"{k}={v}" for k, v in sorted(self.context.items()) if v not in (None, ""))
        head = f"[{self.severity.name}] {self.code}: {self.message}"
        return f"{head} ({extra})" if extra else head


class Notifier(Protocol):
    def notify(self, alert: Alert) -> None: ...


class CollectingNotifier:
    """Keeps alerts in memory (tests, backtests)."""

    def __init__(self) -> None:
        self.alerts: list[Alert] = []

    def notify(self, alert: Alert) -> None:
        self.alerts.append(alert)

    def codes(self, min_severity: Severity = Severity.DEBUG) -> list[str]:
        return [a.code for a in self.alerts if a.severity >= min_severity]


class NullNotifier:
    def notify(self, alert: Alert) -> None:
        return None


class AlertSink(Protocol):
    name: str
    min_severity: Severity

    async def send(self, alert: Alert) -> None: ...

    async def close(self) -> None: ...


# ---------------------------------------------------------------------------
# sinks
# ---------------------------------------------------------------------------


class LogSink:
    name = "log"

    def __init__(self, min_severity: Severity = Severity.INFO) -> None:
        self.min_severity = min_severity

    async def send(self, alert: Alert) -> None:
        # ``extra`` may not shadow the record's own attributes (logging raises if it does).
        extra: dict[str, Any] = {"alert_code": alert.code}
        for key, value in alert.context.items():
            extra[f"ctx_{key}" if key in RESERVED_LOG_FIELDS else key] = value
        log.log(_LOG_LEVEL[alert.severity], alert.text(), extra=extra)

    async def close(self) -> None:
        return None


class _HttpSink:
    def __init__(self, timeout_s: float = 10.0) -> None:
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)
        self._session: aiohttp.ClientSession | None = None

    async def _post(
        self, url: str, payload: Mapping[str, Any], headers: Mapping[str, str] | None = None
    ) -> Any:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
        async with self._session.post(url, json=payload, headers=headers) as response:
            if response.status >= 300:
                body = (await response.text())[:200]
                raise RuntimeError(f"HTTP {response.status}: {body}")
            if response.content_type == "application/json":
                return await response.json()
            return None

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()


#: ``handler(command, args) -> reply`` - executes an operator command received by chat.
CommandHandler = Callable[[str, list[str]], Awaitable[str]]


class TelegramSink(_HttpSink):
    name = "telegram"

    def __init__(
        self,
        token: str,
        chat_id: str,
        min_severity: Severity = Severity.INFO,
        base_url: str = "https://api.telegram.org",
    ) -> None:
        super().__init__()
        self._base = f"{base_url}/bot{token}"
        self._chat_id = str(chat_id)
        self.min_severity = min_severity
        self._offset = 0

    async def send(self, alert: Alert) -> None:
        await self._say(alert.text())

    async def _say(self, text: str) -> None:
        await self._post(
            f"{self._base}/sendMessage",
            {"chat_id": self._chat_id, "text": text[:4000], "disable_web_page_preview": True},
        )

    async def poll_commands(self, handler: CommandHandler, wait_s: int = 20) -> int:
        """Fetch pending updates once and run the commands found.  Returns how many ran.

        Only messages from the configured chat are honoured; everything else is
        dropped silently, so knowing the bot's name gives nobody control.
        """
        reply = await self._post(f"{self._base}/getUpdates", {"offset": self._offset, "timeout": wait_s})
        ran = 0
        for update in (reply or {}).get("result", []):
            self._offset = max(self._offset, int(update.get("update_id", 0)) + 1)
            message = update.get("message") or {}
            text = str(message.get("text") or "").strip()
            if str((message.get("chat") or {}).get("id")) != self._chat_id or not text.startswith("/"):
                continue
            command, *args = text[1:].split()
            try:
                answer = await handler(command.split("@")[0].lower(), args)
            except Exception as exc:  # the command channel must survive a bad command
                answer = f"command failed: {exc}"
            ran += 1
            with contextlib.suppress(Exception):
                await self._say(answer)
        return ran

    async def listen(self, handler: CommandHandler) -> None:
        """Poll for operator commands until cancelled."""
        while True:
            try:
                await self.poll_commands(handler)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                log.warning("telegram command poll failed: %s", exc)
                await asyncio.sleep(5.0)


class DiscordSink(_HttpSink):
    name = "discord"

    def __init__(self, webhook_url: str, min_severity: Severity = Severity.INFO) -> None:
        super().__init__()
        self._url = webhook_url
        self.min_severity = min_severity

    async def send(self, alert: Alert) -> None:
        await self._post(self._url, {"content": alert.text()[:1900]})


class WebhookSink(_HttpSink):
    name = "webhook"

    def __init__(self, url: str, token: str | None = None, min_severity: Severity = Severity.INFO) -> None:
        super().__init__()
        self._url = url
        self._headers = {"Authorization": f"Bearer {token}"} if token else None
        self.min_severity = min_severity

    async def send(self, alert: Alert) -> None:
        await self._post(
            self._url,
            {
                "ts": to_jsonable(alert.ts),
                "severity": alert.severity.name,
                "code": alert.code,
                "message": alert.message,
                "context": to_jsonable(dict(alert.context)),
            },
            self._headers,
        )


class EmailSink:
    name = "email"

    def __init__(self, cfg: EmailSinkConfig, username: str | None, password: str | None) -> None:
        self._cfg = cfg
        self._username = username
        self._password = password
        self.min_severity = cfg.min_severity

    def _send_blocking(self, alert: Alert) -> None:
        message = EmailMessage()
        message["Subject"] = f"[tradesys {alert.severity.name}] {alert.code}"
        message["From"] = self._cfg.sender
        message["To"] = ", ".join(self._cfg.recipients)
        message.set_content(alert.text())
        with smtplib.SMTP(self._cfg.host, self._cfg.port, timeout=15) as smtp:
            if self._cfg.starttls:
                smtp.starttls()
            if self._username and self._password:
                smtp.login(self._username, self._password)
            smtp.send_message(message)

    async def send(self, alert: Alert) -> None:
        await asyncio.to_thread(self._send_blocking, alert)

    async def close(self) -> None:
        return None


def _env(env: Mapping[str, str], name: str, what: str) -> str:
    value = env.get(name, "").strip()
    if not value:
        raise ConfigError(f"alerts: environment variable {name} ({what}) is not set")
    return value


def build_sinks(cfg: AlertsConfig, env: Mapping[str, str] | None = None) -> list[AlertSink]:
    """Instantiate the configured sinks.  Missing credentials stop the start-up:
    a hands-free system that silently cannot reach its operator is worse than none."""
    env = os.environ if env is None else env
    sinks: list[AlertSink] = []
    for sink in cfg.sinks:
        if isinstance(sink, LogSinkConfig):
            sinks.append(LogSink(sink.min_severity))
        elif isinstance(sink, TelegramSinkConfig):
            sinks.append(
                TelegramSink(
                    _env(env, sink.bot_token_env, "Telegram bot token"),
                    _env(env, sink.chat_id_env, "Telegram chat id"),
                    sink.min_severity,
                )
            )
        elif isinstance(sink, DiscordSinkConfig):
            sinks.append(
                DiscordSink(_env(env, sink.webhook_url_env, "Discord webhook URL"), sink.min_severity)
            )
        elif isinstance(sink, WebhookSinkConfig):
            token = _env(env, sink.token_env, "webhook token") if sink.token_env else None
            sinks.append(WebhookSink(_env(env, sink.url_env, "webhook URL"), token, sink.min_severity))
        elif isinstance(sink, EmailSinkConfig):
            username = _env(env, sink.username_env, "SMTP user") if sink.username_env else None
            password = _env(env, sink.password_env, "SMTP password") if sink.password_env else None
            sinks.append(EmailSink(sink, username, password))
    return sinks


# ---------------------------------------------------------------------------
# dispatcher
# ---------------------------------------------------------------------------


class AlertDispatcher:
    """Queueing notifier with de-duplication, rate limiting and background delivery."""

    def __init__(self, cfg: AlertsConfig, sinks: list[AlertSink], clock: Clock) -> None:
        self._cfg = cfg
        self._sinks = sinks
        self._clock = clock
        self._queue: deque[Alert] = deque()
        self._wake = asyncio.Event()
        self._recent: dict[tuple[str, str], float] = {}
        self._window: deque[float] = deque()
        self.sent = 0
        self.suppressed = 0
        self.dropped = 0
        self.failures: dict[str, int] = {}

    @property
    def sinks(self) -> list[AlertSink]:
        return self._sinks

    def update_config(self, cfg: AlertsConfig) -> None:
        """Adopt new de-duplication, rate and queue limits.  The sinks are fixed at start-up."""
        self._cfg = cfg

    def notify(self, alert: Alert) -> None:
        try:
            self._enqueue(alert)
        except Exception:  # pragma: no cover - alerting must never take the engine down
            log.exception("alert could not be queued")

    def _enqueue(self, alert: Alert) -> None:
        now = self._clock.monotonic()
        critical = alert.severity >= Severity.CRITICAL
        key = (alert.code, alert.message)
        last = self._recent.get(key)
        if last is not None and now - last < self._cfg.dedup_window_s:
            self.suppressed += 1
            return
        while self._window and now - self._window[0] >= 60.0:
            self._window.popleft()
        if not critical and len(self._window) >= self._cfg.max_per_minute:
            self.dropped += 1  # critical alerts are exempt from the rate limit
            return
        if len(self._queue) >= self._cfg.queue_size:
            if not critical:
                self.dropped += 1
                return
            self._queue.popleft()
            self.dropped += 1
        self._recent[key] = now
        if len(self._recent) > 4 * self._cfg.queue_size:
            cutoff = now - self._cfg.dedup_window_s
            self._recent = {k: t for k, t in self._recent.items() if t >= cutoff}
        self._window.append(now)
        self._queue.append(alert)
        self._wake.set()

    async def _deliver(self, alert: Alert) -> None:
        for sink in self._sinks:
            if alert.severity < sink.min_severity:
                continue
            for attempt in range(3):
                try:
                    await sink.send(alert)
                    break
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if attempt == 2:
                        self.failures[sink.name] = self.failures.get(sink.name, 0) + 1
                        log.error("alert sink %s failed: %s (alert %s)", sink.name, exc, alert.code)
                    else:
                        await asyncio.sleep(0.5 * (attempt + 1))
        self.sent += 1

    async def flush(self) -> None:
        """Deliver everything queued right now."""
        while self._queue:
            await self._deliver(self._queue.popleft())

    async def run(self) -> None:
        """Delivery loop; cancel it to stop."""
        while True:
            await self._wake.wait()
            self._wake.clear()
            await self.flush()

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.flush(), timeout=10.0)
        for sink in self._sinks:
            with contextlib.suppress(Exception):
                await sink.close()
