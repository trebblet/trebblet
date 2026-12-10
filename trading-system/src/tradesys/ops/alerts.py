"""Alerting.

The trading path only ever calls :meth:`Notifier.notify`, which is synchronous,
never blocks and never raises: an unreachable chat server must not be able to
delay an order or crash the engine.  Delivery happens in the background with
de-duplication, a global rate limit and per-sink severity floors.

Every sink has its own queue and its own delivery task.  A chat server that
accepts a connection and never answers therefore delays nobody but itself: the
page that goes out by another channel is not held back, during normal running
or in the last seconds of a shutdown.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import smtplib
import time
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
        self,
        url: str,
        payload: Mapping[str, Any],
        headers: Mapping[str, str] | None = None,
        *,
        timeout_s: float | None = None,
    ) -> Any:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout)
        # A request that the server is asked to hold open needs a longer limit than the rest.
        limit = self._timeout if timeout_s is None else aiohttp.ClientTimeout(total=timeout_s)
        async with self._session.post(url, json=payload, headers=headers, timeout=limit) as response:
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

    #: A command older than this was sent while nobody was listening (the engine was down
    #: or restarting).  It was a decision about a situation that has since passed.
    MAX_COMMAND_AGE_S = 120.0
    #: The exceptions: commands that only ever reduce what the system may do are honoured
    #: late, exactly as a kill file written while the engine was down is.
    SAFE_WHEN_LATE = frozenset({"kill", "halt"})

    def __init__(
        self,
        token: str,
        chat_id: str,
        min_severity: Severity = Severity.INFO,
        base_url: str = "https://api.telegram.org",
        *,
        now: Callable[[], float] = time.time,
    ) -> None:
        super().__init__()
        self._base = f"{base_url}/bot{token}"
        self._chat_id = str(chat_id)
        self.min_severity = min_severity
        self._offset = 0
        self._now = now
        #: Our own bot name, once the service has told us: in a group with several bots a
        #: command can be addressed to one of them (``/status@other_bot``).
        self._username: str | None = None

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
        dropped silently, so knowing the bot's name gives nobody control.  Everybody
        *in* that chat can command the system: make it a private chat with the bot, or
        a group of operators only.

        A command that waited longer than :attr:`MAX_COMMAND_AGE_S` is not run, unless
        it can only reduce what the system does (``/kill``, ``/halt``): a ``/resume``
        or ``/flatten`` typed while the engine was down must not fire when it comes
        back.  The chat is told what was ignored.
        """
        reply = await self._post(
            f"{self._base}/getUpdates",
            {"offset": self._offset, "timeout": wait_s},
            timeout_s=wait_s + 10.0,  # the service holds an idle poll for wait_s before it answers
        )
        ran = 0
        ignored: list[str] = []
        for update in (reply or {}).get("result", []):
            self._offset = max(self._offset, int(update.get("update_id", 0)) + 1)
            message = update.get("message") or {}
            text = str(message.get("text") or "").strip()
            if str((message.get("chat") or {}).get("id")) != self._chat_id or not text.startswith("/"):
                continue
            words = text[1:].split()
            if not words:
                continue  # a lone "/" is not a command
            name, _, addressee = words[0].partition("@")
            if addressee and self._username and addressee.lower() != self._username:
                continue  # meant for another bot in the same chat
            command, args = name.lower(), words[1:]
            sent_at = message.get("date")
            if (
                isinstance(sent_at, int | float)
                and not isinstance(sent_at, bool)
                and self._now() - sent_at > self.MAX_COMMAND_AGE_S
                and command not in self.SAFE_WHEN_LATE
            ):
                ignored.append(f"/{command}")
                continue
            try:
                answer = await handler(command, args)
            except Exception as exc:  # the command channel must survive a bad command
                answer = f"command failed: {exc}"
            ran += 1
            with contextlib.suppress(Exception):
                await self._say(answer)
        if ignored:
            with contextlib.suppress(Exception):
                await self._say(
                    f"ignored {', '.join(ignored)}: sent more than {self.MAX_COMMAND_AGE_S:.0f}s ago, "
                    "while nobody was listening. Send it again if it is still wanted."
                )
        return ran

    async def identify(self) -> None:
        """Ask the service for our own bot name, so that commands for other bots can be told apart."""
        reply = await self._post(f"{self._base}/getMe", {})
        name = ((reply or {}).get("result") or {}).get("username")
        if isinstance(name, str) and name:
            self._username = name.lower()

    async def listen(self, handler: CommandHandler) -> None:
        """Poll for commands until cancelled; a failed poll is retried after a pause."""
        while True:
            try:
                if self._username is None:
                    with contextlib.suppress(Exception):  # not knowing it only makes us less picky
                        await self.identify()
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


@dataclass(slots=True)
class _Queued:
    """One accepted alert on its way to the sinks."""

    alert: Alert
    #: Set once any sink has taken it, so that ``sent`` counts alerts, not deliveries.
    delivered: bool = False


class _Lane:
    """One sink with its own queue: a slow or dead sink delays nobody but itself."""

    __slots__ = ("busy", "queue", "sink", "wake")

    def __init__(self, sink: AlertSink) -> None:
        self.sink = sink
        self.queue: deque[_Queued] = deque()
        self.wake = asyncio.Event()
        #: Serialises the background worker and an explicit flush, keeping the sink's order.
        self.busy = asyncio.Lock()


class AlertDispatcher:
    """Queueing notifier with de-duplication, rate limiting and background delivery."""

    def __init__(self, cfg: AlertsConfig, sinks: list[AlertSink], clock: Clock) -> None:
        self._cfg = cfg
        self._sinks = sinks
        self._lanes = [_Lane(sink) for sink in sinks]
        self._clock = clock
        self._recent: dict[tuple[str, str], float] = {}
        self._window: deque[float] = deque()
        #: Alerts at least one sink accepted.
        self.sent = 0
        #: Repeats collapsed by de-duplication.
        self.suppressed = 0
        #: Alerts lost to the rate limit or to a full queue (counted once per alert).
        self.dropped = 0
        #: Per sink: alerts it did not accept after every retry.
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
        lanes = [lane for lane in self._lanes if alert.severity >= lane.sink.min_severity]
        if not lanes:
            return  # nobody asked for alerts of this severity
        item = _Queued(alert)
        accepted = lost = False
        for lane in lanes:
            if len(lane.queue) >= self._cfg.queue_size:
                if not critical:
                    lost = True
                    continue
                # A critical alert always gets in.  What makes room for it is the oldest
                # alert that is not itself critical, if there is one.
                victim = next((q for q in lane.queue if q.alert.severity < Severity.CRITICAL), lane.queue[0])
                lane.queue.remove(victim)
                lost = True
            lane.queue.append(item)
            lane.wake.set()
            accepted = True
        if lost:
            self.dropped += 1
        if not accepted:
            return  # not remembered: its next occurrence must get its chance
        self._recent[key] = now
        if len(self._recent) > 4 * self._cfg.queue_size:
            cutoff = now - self._cfg.dedup_window_s
            self._recent = {k: t for k, t in self._recent.items() if t >= cutoff}
        self._window.append(now)

    async def _send(self, lane: _Lane, item: _Queued) -> None:
        sink, alert = lane.sink, item.alert
        for attempt in range(3):
            try:
                await sink.send(alert)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if attempt == 2:
                    self.failures[sink.name] = self.failures.get(sink.name, 0) + 1
                    log.error("alert sink %s failed: %s (alert %s)", sink.name, exc, alert.code)
                else:
                    await asyncio.sleep(0.5 * (attempt + 1))
                continue
            if not item.delivered:
                item.delivered = True
                self.sent += 1
            return

    async def _drain(self, lane: _Lane) -> None:
        async with lane.busy:
            while lane.queue:
                item = lane.queue.popleft()
                try:
                    await self._send(lane, item)
                except asyncio.CancelledError:
                    # Interrupted in mid-delivery (a shutdown, a flush that ran out of time):
                    # it goes back to the front, so that a later flush still tries it.
                    lane.queue.appendleft(item)
                    raise

    async def _serve(self, lane: _Lane) -> None:
        while True:
            await lane.wake.wait()
            lane.wake.clear()
            await self._drain(lane)

    async def flush(self) -> None:
        """Deliver everything queued right now, every sink at its own pace."""
        if self._lanes:
            await asyncio.gather(*(self._drain(lane) for lane in self._lanes))

    async def run(self) -> None:
        """Delivery loop: one worker per sink.  Cancel it to stop."""
        if not self._lanes:
            await asyncio.Event().wait()
        await asyncio.gather(*(self._serve(lane) for lane in self._lanes))

    async def close(self) -> None:
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.flush(), timeout=10.0)
        for sink in self._sinks:
            with contextlib.suppress(Exception):
                await sink.close()
