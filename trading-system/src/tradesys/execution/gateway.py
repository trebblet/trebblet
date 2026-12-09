"""Resilient access to a broker adapter.

Every venue call goes through here and gets:

* a client-side token bucket (stay below the venue's limit instead of bouncing off it),
* a hard per-call timeout,
* retries with exponential backoff and full jitter - **only where a retry is safe**.

Safe means the call is idempotent (reads, cancels) or the failure proves the
request never took effect.  An order submission that times out is *not* retried:
it surfaces as :class:`UnknownOrderOutcome` and the order manager resolves it by
looking the order up by its client id.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable
from typing import TypeVar

from tradesys.config.schema import ExecutionConfig
from tradesys.core.errors import (
    BrokerAuthError,
    BrokerError,
    BrokerRejectError,
    RateLimited,
    TransientBrokerError,
    UnknownOrderOutcome,
)
from tradesys.execution.broker.base import (
    AccountSnapshot,
    ActivityBatch,
    BrokerAdapter,
    BrokerOrder,
    BrokerPosition,
    OrderRequest,
    SubmitResult,
)
from tradesys.execution.rate_limit import Sleep, TokenBucket

T = TypeVar("T")

#: ``callback(healthy, detail)`` - fired when the venue link changes state.
HealthListener = Callable[[bool, str], None]

#: Consecutive failed calls after which the link is reported unhealthy.
UNHEALTHY_AFTER = 3


class BrokerGateway:
    def __init__(
        self,
        adapter: BrokerAdapter,
        cfg: ExecutionConfig,
        *,
        limiter: TokenBucket | None = None,
        sleep: Sleep = asyncio.sleep,
        rng: random.Random | None = None,
        on_health: HealthListener | None = None,
    ) -> None:
        self.adapter = adapter
        self._cfg = cfg
        self._limiter = limiter
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._on_health = on_health
        self.consecutive_failures = 0
        self.healthy = True
        self.auth_failed = False
        self.calls = 0
        self.retries = 0

    @property
    def name(self) -> str:
        return self.adapter.name

    @property
    def is_simulated(self) -> bool:
        return self.adapter.is_simulated

    # -- health -------------------------------------------------------------

    def _success(self) -> None:
        self.consecutive_failures = 0
        if not self.healthy and not self.auth_failed:
            self.healthy = True
            if self._on_health is not None:
                self._on_health(True, "venue link restored")

    def _failure(self, detail: str) -> None:
        self.consecutive_failures += 1
        if self.healthy and self.consecutive_failures >= UNHEALTHY_AFTER:
            self.healthy = False
            if self._on_health is not None:
                self._on_health(False, detail)

    def _auth_failure(self, detail: str) -> None:
        self.auth_failed = True
        if self.healthy:
            self.healthy = False
            if self._on_health is not None:
                self._on_health(False, f"authentication refused: {detail}")

    # -- core ---------------------------------------------------------------

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        retry = self._cfg.retry
        ceiling = min(retry.max_delay_ms, retry.base_delay_ms * (2 ** (attempt - 1))) / 1000.0
        delay = self._rng.uniform(0.0, ceiling)  # full jitter
        if retry_after is not None:
            delay = max(delay, retry_after)
        return delay

    async def _call(self, op: str, fn: Callable[[], Awaitable[T]], *, mutating: bool) -> T:
        """Run one venue call under the limiter, the timeout and the retry policy."""
        attempts = self._cfg.retry.max_attempts
        last: BaseException | None = None
        for attempt in range(1, attempts + 1):
            try:
                if self._limiter is not None:
                    await self._limiter.acquire(self._cfg.rate_limit.max_wait_s)
                self.calls += 1
                async with asyncio.timeout(self._cfg.request_timeout_s):
                    result = await fn()
                self._success()
                return result
            except TimeoutError as exc:
                self._failure(f"{op}: timed out")
                if mutating:
                    # The request may be sitting at the venue.  Do not send it again.
                    raise UnknownOrderOutcome(
                        f"{op}: no response within {self._cfg.request_timeout_s}s"
                    ) from exc
                last = TransientBrokerError(f"{op}: timed out")
            except RateLimited as exc:
                last = exc
                if self._limiter is not None and exc.retry_after_s:
                    self._limiter.penalize(exc.retry_after_s)
            except TransientBrokerError as exc:
                self._failure(f"{op}: {exc}")
                last = exc
                if exc.retry_after_s and self._limiter is not None:
                    self._limiter.penalize(exc.retry_after_s)
            except BrokerAuthError as exc:
                self._auth_failure(str(exc))
                raise
            except BrokerRejectError:
                self._success()  # the venue answered; the link is fine
                raise
            except UnknownOrderOutcome as exc:
                self._failure(f"{op}: {exc}")
                raise
            except BrokerError as exc:
                self._failure(f"{op}: {exc}")
                raise
            if attempt < attempts:
                self.retries += 1
                retry_after = last.retry_after_s if isinstance(last, TransientBrokerError) else None
                await self._sleep(self._backoff(attempt, retry_after))
        assert last is not None
        raise last

    # -- venue calls --------------------------------------------------------

    async def submit_order(self, request: OrderRequest) -> SubmitResult:
        return await self._call("submit_order", lambda: self.adapter.submit_order(request), mutating=True)

    async def cancel_order(self, client_order_id: str, broker_order_id: str | None) -> bool:
        # Cancelling twice is harmless, so a cancel is retried like a read.
        return await self._call(
            "cancel_order",
            lambda: self.adapter.cancel_order(client_order_id, broker_order_id),
            mutating=False,
        )

    async def get_order(self, client_order_id: str) -> BrokerOrder | None:
        return await self._call("get_order", lambda: self.adapter.get_order(client_order_id), mutating=False)

    async def open_orders(self) -> list[BrokerOrder]:
        return await self._call("open_orders", self.adapter.open_orders, mutating=False)

    async def positions(self) -> list[BrokerPosition]:
        return await self._call("positions", self.adapter.positions, mutating=False)

    async def account(self) -> AccountSnapshot:
        return await self._call("account", self.adapter.account, mutating=False)

    async def activity_since(self, cursor: str) -> ActivityBatch:
        return await self._call("activity_since", lambda: self.adapter.activity_since(cursor), mutating=False)

    async def initial_cursor(self) -> str:
        return await self._call("initial_cursor", self.adapter.initial_cursor, mutating=False)
