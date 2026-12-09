"""Decoding of persisted domain objects.

Encoding is :func:`tradesys.core.serde.to_jsonable`.  Decoding is driven by the
dataclass field types, so a field added to a domain type round-trips without
touching this module, and rows written by an older version (missing the new
field) load with the field's default.
"""

from __future__ import annotations

import dataclasses
import types
from collections.abc import Callable, Mapping
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

from tradesys.core.timeutil import parse_ts

T = TypeVar("T")

_Converter = Callable[[Any], Any]


def _identity(value: Any) -> Any:
    return value


def _converter(tp: Any) -> _Converter:
    origin = get_origin(tp)
    if origin in (Union, types.UnionType):
        members = [a for a in get_args(tp) if a is not type(None)]
        inner = _converter(members[0]) if len(members) == 1 else _identity
        return lambda v: None if v is None else inner(v)
    if tp is Decimal:
        return lambda v: Decimal(str(v))
    if tp is datetime:
        return parse_ts
    if isinstance(tp, type) and issubclass(tp, Enum):
        return tp
    if tp is float:
        return float
    if tp is int:
        return int
    if tp is bool:
        return bool
    if origin is tuple:
        args = get_args(tp)
        item = _converter(args[0]) if args else _identity
        return lambda v: tuple(item(x) for x in v)
    if origin is list:
        args = get_args(tp)
        item = _converter(args[0]) if args else _identity
        return lambda v: [item(x) for x in v]
    if isinstance(tp, type) and dataclasses.is_dataclass(tp):
        return lambda v: decode(tp, v)
    if origin is not None and isinstance(origin, type) and issubclass(origin, Mapping):
        return dict
    return _identity


_CACHE: dict[type, tuple[tuple[str, _Converter], ...]] = {}


def _converters(cls: type) -> tuple[tuple[str, _Converter], ...]:
    found = _CACHE.get(cls)
    if found is None:
        hints = get_type_hints(cls)
        found = tuple((f.name, _converter(hints[f.name])) for f in dataclasses.fields(cls))
        _CACHE[cls] = found
    return found


def decode(cls: type[T], data: Mapping[str, Any]) -> T:
    """Rebuild a dataclass instance from the output of ``to_jsonable``."""
    kwargs = {name: conv(data[name]) for name, conv in _converters(cls) if name in data}
    return cls(**kwargs)
