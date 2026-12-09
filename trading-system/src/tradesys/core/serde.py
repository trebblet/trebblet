"""Lossless, deterministic conversion of domain objects to JSON-compatible data."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any

from tradesys.core.timeutil import iso


def to_jsonable(obj: Any) -> Any:
    """Recursively convert dataclasses, enums, decimals and datetimes.

    Decimals become strings (never floats) so the audit trail keeps full precision.
    """
    if obj is None or isinstance(obj, bool | int | str):
        return obj
    if isinstance(obj, float):
        # NaN / inf are not valid JSON; the audit log must stay parseable.
        return obj if obj == obj and obj not in (float("inf"), float("-inf")) else None
    if isinstance(obj, Decimal):
        return format(obj, "f")
    if isinstance(obj, datetime):
        return iso(obj)
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, Path):
        return str(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: to_jsonable(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, Mapping):
        return {str(k.value if isinstance(k, Enum) else k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, set | frozenset):
        return sorted((to_jsonable(v) for v in obj), key=repr)
    if isinstance(obj, list | tuple):
        return [to_jsonable(v) for v in obj]
    raise TypeError(f"cannot serialise {type(obj).__name__}")


def canonical_json(obj: Any) -> str:
    """Stable rendering used for hashing: sorted keys, no insignificant whitespace."""
    return json.dumps(to_jsonable(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def dumps(obj: Any, indent: int | None = None) -> str:
    """Compact JSON by default; pass ``indent`` for files meant to be read by people."""
    separators = (",", ":") if indent is None else (",", ": ")
    return json.dumps(to_jsonable(obj), separators=separators, ensure_ascii=False, indent=indent)
