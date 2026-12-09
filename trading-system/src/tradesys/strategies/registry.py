"""Pluggable strategy registry.

New archetypes register themselves with :func:`register`; the engine builds
instances purely from configuration, so adding a strategy never touches the
orchestration, risk or execution code.
"""

from __future__ import annotations

from pydantic import ValidationError

from tradesys.config.schema import StrategyConfig
from tradesys.core.errors import ConfigError
from tradesys.strategies.base import Strategy, StrategyParams

_REGISTRY: dict[str, type[Strategy]] = {}


def register(cls: type[Strategy]) -> type[Strategy]:
    name = getattr(cls, "type_name", "")
    if not name:
        raise TypeError(f"{cls.__name__} must define type_name")
    if name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(f"strategy type {name!r} is already registered")
    _REGISTRY[name] = cls
    return cls


def available() -> list[str]:
    return sorted(_REGISTRY)


def strategy_class(type_name: str) -> type[Strategy]:
    try:
        return _REGISTRY[type_name]
    except KeyError:
        raise ConfigError(
            f"unknown strategy type {type_name!r}; available: {', '.join(available())}"
        ) from None


def parse_params(cfg: StrategyConfig) -> StrategyParams:
    cls = strategy_class(cfg.type)
    try:
        return cls.Params.model_validate(cfg.params)
    except ValidationError as exc:
        problems = "; ".join(f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
        raise ConfigError(f"strategy {cfg.id}: invalid params: {problems}") from exc


def create_strategy(cfg: StrategyConfig) -> Strategy:
    """Instantiate a strategy from its config entry, validating its parameters."""
    cls = strategy_class(cfg.type)
    return cls(
        strategy_id=cfg.id,
        timeframe=cfg.timeframe,
        symbols=sorted(cfg.symbols),
        params=parse_params(cfg),
        allowed_regimes=frozenset(cfg.allowed_regimes) if cfg.allowed_regimes is not None else None,
        allowed_sessions=frozenset(cfg.allowed_sessions) if cfg.allowed_sessions is not None else None,
    )
