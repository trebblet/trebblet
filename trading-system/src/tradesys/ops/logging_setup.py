"""Structured logging: one JSON object per line.

Every record carries whatever identifiers are known where it was emitted -
``correlation_id``, ``intent_id``, ``order_id``, ``strategy_id``, ``symbol``,
``book`` - either passed as ``extra=`` or bound for a block of code with
:func:`log_context`.  A single ``grep`` on a correlation id therefore returns the
whole story of one decision: bar, intent, risk verdict, order, fills.
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

from tradesys.core.serde import to_jsonable
from tradesys.core.timeutil import iso

#: Identifiers that tie log lines to the audit journal.
CONTEXT_FIELDS = ("correlation_id", "intent_id", "order_id", "strategy_id", "symbol", "book")

#: Attribute names a log record owns; ``extra`` may not overwrite them.
RESERVED_LOG_FIELDS = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
    "message",
    "asctime",
}
_context: ContextVar[Mapping[str, Any]] = ContextVar("tradesys_log_context", default=MappingProxyType({}))


@contextmanager
def log_context(**fields: Any) -> Iterator[None]:
    """Attach identifiers to every record emitted inside the block (task-local)."""
    merged = {**_context.get(), **{k: v for k, v in fields.items() if v not in (None, "")}}
    token = _context.set(MappingProxyType(merged))
    try:
        yield
    finally:
        _context.reset(token)


def _safe(value: Any) -> Any:
    """A log field as JSON, or failing that as text: a value that cannot be converted (an
    unknown type, a datetime without a time zone) must never cost the record it belongs to."""
    try:
        return to_jsonable(value)
    except (TypeError, ValueError):
        if isinstance(value, datetime):
            return value.isoformat()  # as written: no zone is shown because none is known
        return repr(value)


def record_fields(record: logging.LogRecord) -> dict[str, Any]:
    """The structured payload of one record: context, then explicit ``extra`` fields."""
    fields: dict[str, Any] = dict(_context.get())
    for key, value in record.__dict__.items():
        if key not in RESERVED_LOG_FIELDS and not key.startswith("_"):
            fields[key] = value
    return fields


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": iso(datetime.fromtimestamp(record.created, UTC)),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record_fields(record).items():
            payload.setdefault(key, _safe(value))
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


class TextFormatter(logging.Formatter):
    """Human-readable variant for a terminal: same fields, ``key=value`` at the end."""

    def format(self, record: logging.LogRecord) -> str:
        stamp = datetime.fromtimestamp(record.created, UTC).strftime("%H:%M:%S.%f")[:-3]
        line = f"{stamp} {record.levelname:<8} {record.name}: {record.getMessage()}"
        extra = " ".join(f"{k}={_safe(v)}" for k, v in record_fields(record).items())
        if extra:
            line = f"{line} [{extra}]"
        if record.exc_info:
            line = f"{line}\n{self.formatException(record.exc_info)}"
        return line


def setup_logging(
    level: str = "INFO",
    *,
    json_format: bool = True,
    file: Path | None = None,
    max_bytes: int = 50_000_000,
    backups: int = 10,
) -> None:
    """Configure the root logger: stderr always, plus a size-rotated file when given."""
    formatter: logging.Formatter = JsonFormatter() if json_format else TextFormatter()
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if file is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(
            logging.handlers.RotatingFileHandler(
                file, maxBytes=max_bytes, backupCount=backups, encoding="utf-8"
            )
        )
    root = logging.getLogger()
    for handler in list(root.handlers):
        root.removeHandler(handler)
    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)
    root.setLevel(level.upper())
    logging.getLogger("aiohttp.access").setLevel(logging.WARNING)
    logging.captureWarnings(True)
