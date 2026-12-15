"""Exception taxonomy.

The distinction between *transient*, *rejected* and *unknown outcome* failures is
what makes order submission safely retryable, so it is encoded in the type system
rather than in string matching.
"""

from __future__ import annotations


class TradesysError(Exception):
    """Base class for all errors raised by this package."""


class ConfigError(TradesysError):
    """Configuration failed schema or cross-field validation."""


class InvalidTransition(TradesysError):
    """An order state-machine transition that is not allowed."""


class ConversionUnavailable(TradesysError):
    """No FX rate path exists to convert an amount into the account currency."""


class DataIntegrityError(TradesysError):
    """Market data violated an invariant the system refuses to trade on."""


class UnsupportedPlatform(TradesysError):
    """This operating system lacks something the engine cannot run safely without."""


class StoreError(TradesysError):
    """The persistence layer failed; the engine must fail safe."""


class JournalCorruption(StoreError):
    """The audit journal failed hash-chain verification."""


# --- broker failures -------------------------------------------------------


class BrokerError(TradesysError):
    """Base class for broker adapter failures."""


class TransientBrokerError(BrokerError):
    """The request definitely did not take effect and may be retried.

    Raised for connection failures before the request was sent, HTTP 429 and
    retryable failures of *idempotent* requests.
    """

    def __init__(self, message: str, *, retry_after_s: float | None = None) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class UnknownOrderOutcome(BrokerError):
    """A mutating request may or may not have reached the venue.

    Never retry blindly: the caller must look the order up by its client id.
    """


class BrokerRejectError(BrokerError):
    """The venue understood the request and refused it; retrying is pointless."""

    def __init__(self, message: str, *, code: str = "REJECTED") -> None:
        super().__init__(message)
        self.code = code


class BrokerAuthError(BrokerError):
    """Credentials were refused.  The system halts rather than trade blind."""


class RateLimited(TransientBrokerError):
    """The local token bucket could not grant a slot within the allowed wait."""
