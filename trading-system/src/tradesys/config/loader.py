"""Config loading, fingerprinting and hot-reload safety."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from tradesys.config.schema import AppConfig
from tradesys.core.errors import ConfigError
from tradesys.core.serde import canonical_json

#: Top-level sections that may change while the engine is running.
HOT_SECTIONS = frozenset({"risk", "alerts", "news", "rollout"})
#: Strategy fields that may change while the engine is running.
HOT_STRATEGY_FIELDS = frozenset(
    {
        "capital_weight",
        "risk_per_trade_pct",
        "max_positions",
        "cooldown",
        "allowed_regimes",
        "allowed_sessions",
        "params",
    }
)


def load_config(path: Path | str) -> AppConfig:
    """Load and fully validate a YAML config file.

    Raises :class:`ConfigError` with every problem found; a config that does not
    validate is never partially applied.
    """
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"config {path} is not valid YAML: {exc}") from exc
    return resolve_paths(parse_config(raw, source=str(path)), path.parent)


def resolve_paths(config: AppConfig, base: Path) -> AppConfig:
    """Anchor every relative path in ``config`` at ``base`` (the config file's directory).

    The engine, its watchdog and the command-line tools must agree on where the state
    directory and the kill file are, whatever directory each happens to be started from.
    """
    base = base.resolve()

    def anchor(value: Path | None) -> Path | None:
        if value is None or value.is_absolute():
            return value
        return base / value

    return config.model_copy(
        update={
            "system": config.system.model_copy(update={"data_dir": anchor(config.system.data_dir)}),
            "data": config.data.model_copy(
                update={"feed": config.data.feed.model_copy(update={"path": anchor(config.data.feed.path)})}
            ),
            "backtest": config.backtest.model_copy(update={"data_dir": anchor(config.backtest.data_dir)}),
            "news": config.news.model_copy(update={"calendar_file": anchor(config.news.calendar_file)}),
        }
    )


def parse_config(raw: Any, source: str = "<memory>") -> AppConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"config {source} must be a mapping at the top level")
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        lines = [f"config {source} is invalid:"]
        for err in exc.errors():
            loc = ".".join(str(p) for p in err["loc"]) or "<root>"
            lines.append(f"  {loc}: {err['msg']}")
        raise ConfigError("\n".join(lines)) from exc


def config_hash(config: AppConfig) -> str:
    """Stable fingerprint recorded on every risk decision (``policy_version``)."""
    return hashlib.sha256(canonical_json(config.model_dump(mode="json")).encode()).hexdigest()[:16]


def _diff(old: Any, new: Any, path: str, out: list[str]) -> None:
    if isinstance(old, dict) and isinstance(new, dict):
        for key in sorted(set(old) | set(new)):
            child = f"{path}.{key}" if path else str(key)
            if key not in old or key not in new:
                out.append(child)
            else:
                _diff(old[key], new[key], child, out)
    elif old != new:
        out.append(path)


@dataclass(frozen=True, slots=True)
class ReloadPlan:
    """What a candidate config would change and whether it may be applied live."""

    config: AppConfig | None
    changed: tuple[str, ...] = ()
    blocked: tuple[str, ...] = ()
    #: Changes that loosen a limit; applied, but surfaced loudly.
    loosened: tuple[str, ...] = ()
    #: Strategies switched off by the reload (they keep managing open positions).
    disabled_strategies: tuple[str, ...] = ()
    error: str = ""
    notes: tuple[str, ...] = field(default=())

    @property
    def applicable(self) -> bool:
        return self.config is not None and not self.blocked and not self.error

    @property
    def is_noop(self) -> bool:
        return self.applicable and not self.changed


# Limits where a *larger* number means *more* risk.
_LOOSER_WHEN_LARGER = (
    "risk.sizing.risk_per_trade_pct",
    "risk.sizing.max_risk_per_trade_pct_equity",
    "risk.sizing.max_trade_leverage",
    "risk.sizing.max_stop_pct",
    "risk.exposure.max_",
    "risk.exposure.bucket_leverage",
    "risk.exposure.default_group_leverage",
    "risk.breakers.daily_loss",
    "risk.breakers.max_drawdown_pct",
    "risk.breakers.strategy.max_",
    "risk.filters.max_",
    "risk.throttle.max_",
    "risk.correlation.max_",
    "rollout.guarded.risk_multiplier",
    "rollout.guarded.max_",
)


def _get(tree: Any, dotted: str) -> Any:
    node = tree
    for part in dotted.split("."):
        if isinstance(node, dict):
            node = node.get(part)
        elif isinstance(node, list):
            try:
                node = node[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    return node


def plan_reload(current: AppConfig, path: Path | str) -> ReloadPlan:
    """Validate a candidate config and decide whether it is safe to hot-apply.

    Structural changes (instruments, venues, strategy set, modes, timeframes,
    persistence, ...) are *blocked*: they need a restart so that warm-up,
    subscriptions and reconciliation run against the new shape.  Risk-policy and
    strategy-parameter changes are allowed; any that loosen a limit are reported.
    """
    try:
        candidate = load_config(path)
    except ConfigError as exc:
        return ReloadPlan(config=None, error=str(exc))

    # Compare like with like: the running config may predate path resolution.
    old = resolve_paths(current, Path(path).parent).model_dump(mode="json")
    new = candidate.model_dump(mode="json")
    changed: list[str] = []
    blocked: list[str] = []
    disabled: list[str] = []

    for section in sorted(set(old) | set(new)):
        if section == "strategies":
            continue
        section_changes: list[str] = []
        _diff(old.get(section), new.get(section), section, section_changes)
        changed.extend(section_changes)
        if section_changes and section not in HOT_SECTIONS:
            blocked.extend(section_changes)

    old_strats = {s["id"]: s for s in old["strategies"]}
    new_strats = {s["id"]: s for s in new["strategies"]}
    for sid in sorted(set(old_strats) | set(new_strats)):
        if sid not in old_strats or sid not in new_strats:
            changed.append(f"strategies.{sid}")
            blocked.append(f"strategies.{sid} (added or removed)")
            continue
        before, after = old_strats[sid], new_strats[sid]
        for key in sorted(set(before) | set(after)):
            if before.get(key) == after.get(key):
                continue
            name = f"strategies.{sid}.{key}"
            changed.append(name)
            if key == "enabled":
                if before.get(key) and not after.get(key):
                    disabled.append(sid)
                else:
                    blocked.append(f"{name} (enabling a strategy needs a restart for warm-up)")
            elif key == "symbols":
                if set(before[key]) != set(after[key]):
                    blocked.append(f"{name} (symbol set changed)")
            elif key not in HOT_STRATEGY_FIELDS:
                blocked.append(name)

    loosened: list[str] = []
    for name in changed:
        if not any(name.startswith(prefix) for prefix in _LOOSER_WHEN_LARGER):
            continue
        before_v, after_v = _get(old, name), _get(new, name)
        if isinstance(before_v, int | float) and isinstance(after_v, int | float) and after_v > before_v:
            loosened.append(f"{name}: {before_v} -> {after_v}")
        elif before_v is not None and after_v is None:
            loosened.append(f"{name}: {before_v} -> unlimited")
    for sid in sorted(set(old_strats) & set(new_strats)):
        for key in ("capital_weight", "risk_per_trade_pct"):
            before_v, after_v = old_strats[sid].get(key), new_strats[sid].get(key)
            if isinstance(before_v, int | float) and isinstance(after_v, int | float) and after_v > before_v:
                loosened.append(f"strategies.{sid}.{key}: {before_v} -> {after_v}")

    return ReloadPlan(
        config=candidate,
        changed=tuple(changed),
        blocked=tuple(blocked),
        loosened=tuple(loosened),
        disabled_strategies=tuple(disabled),
    )
