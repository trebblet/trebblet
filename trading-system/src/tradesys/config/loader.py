"""Config loading, fingerprinting and hot-reload safety."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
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
#: Settings inside the hot sections that are only read when the engine is built.
RESTART_ONLY = ("alerts.sinks", "risk.correlation.timeframe")


class _StrictLoader(yaml.SafeLoader):
    """Safe YAML loader that refuses a repeated key.

    Plain YAML keeps the last of two equal keys, so a second ``risk:`` block
    further down a file would silently replace the first one and put its limits
    back to their defaults.
    """

    def construct_mapping(self, node: Any, deep: bool = False) -> Any:
        if isinstance(node, yaml.MappingNode):
            seen: set[Any] = set()
            for key_node, _value_node in node.value:
                if key_node.tag == "tag:yaml.org,2002:merge":
                    continue
                key = self.construct_object(key_node, deep=True)
                try:
                    repeated = key in seen
                except TypeError:  # an unhashable key: the base class reports it
                    continue
                if repeated:
                    raise yaml.constructor.ConstructorError(
                        "while reading a mapping",
                        node.start_mark,
                        f"found the key {key!r} a second time",
                        key_node.start_mark,
                    )
                seen.add(key)
        return super().construct_mapping(node, deep)


def read_document(path: Path) -> Any:
    """Parse a YAML file.  Raises :class:`ConfigError` for anything that is not clean YAML."""
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except OSError as exc:
        raise ConfigError(f"cannot read config {path}: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ConfigError(f"config {path} is not UTF-8 text: {exc}") from exc
    try:
        return yaml.load(text, Loader=_StrictLoader)  # a SafeLoader subclass: no object construction
    except yaml.YAMLError as exc:
        raise ConfigError(f"config {path} is not valid YAML: {exc}") from exc


def load_config(path: Path | str) -> AppConfig:
    """Load and fully validate a YAML config file.

    Raises :class:`ConfigError` with every problem found; a config that does not
    validate is never partially applied.
    """
    path = Path(path)
    config = resolve_paths(parse_config(read_document(path), source=str(path)), path.parent)
    _check_strategies(config, str(path))
    return config


def _check_strategies(config: AppConfig, source: str) -> None:
    """Strategy types and parameters are judged by the strategy classes, not by the schema."""
    from tradesys.strategies.registry import validate_strategy  # the strategies import the schema

    problems: list[str] = []
    for strategy in config.strategies:
        try:
            validate_strategy(strategy, config.data.history_bars)
        except ConfigError as exc:
            problems.append(str(exc))
    if problems:
        raise ConfigError("\n".join([f"config {source} is invalid:", *(f"  {p}" for p in problems)]))


def resolve_paths(config: AppConfig, base: Path) -> AppConfig:
    """Anchor every relative path in ``config`` at ``base`` (the config file's directory).

    The engine, its watchdog and the command-line tools must agree on where the state
    directory and the kill file are, whatever directory each happens to be started from.
    """
    if config.anchor is not None:
        return config  # already resolved; its paths are absolute
    base = base.resolve()
    written_relative: list[str] = []

    def anchor(name: str, value: Path | None) -> Path | None:
        if value is None or value.is_absolute():
            return value
        written_relative.append(name)
        return base / value

    resolved = config.model_copy(
        update={
            "system": config.system.model_copy(
                update={"data_dir": anchor("system.data_dir", config.system.data_dir)}
            ),
            "data": config.data.model_copy(
                update={
                    "feed": config.data.feed.model_copy(
                        update={"path": anchor("data.feed.path", config.data.feed.path)}
                    )
                }
            ),
            "backtest": config.backtest.model_copy(
                update={"data_dir": anchor("backtest.data_dir", config.backtest.data_dir)}
            ),
            "news": config.news.model_copy(
                update={"calendar_file": anchor("news.calendar_file", config.news.calendar_file)}
            ),
        }
    )
    resolved._anchor = base
    resolved._anchored = frozenset(written_relative)
    return resolved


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


def _portable(config: AppConfig) -> dict[str, Any]:
    """The configuration as data, with the paths that were written relative put back that way."""
    dump: dict[str, Any] = config.model_dump(mode="json")
    anchor = config.anchor
    if anchor is None:
        return dump
    for dotted in sorted(config.anchored):
        *sections, name = dotted.split(".")
        node = dump
        for section in sections:
            node = node[section]
        value = Path(node[name])
        if value.is_relative_to(anchor):  # a copy may have pointed it somewhere else since
            node[name] = value.relative_to(anchor).as_posix()
    return dump


def config_hash(config: AppConfig) -> str:
    """Stable fingerprint recorded on every risk decision (``policy_version``).

    It identifies what the configuration says, not where its file lives: the same
    file gives the same fingerprint in any directory and on any host.
    """
    return hashlib.sha256(canonical_json(_portable(config)).encode()).hexdigest()[:16]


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


# How each hot setting relates to risk.  "up": a larger number permits more (and no number at
# all permits anything).  "down": a smaller number permits more.  "off" / "on": the position of
# a switch that permits more.  "sooner": a smaller number permits more and none permits nothing.
# The first matching prefix decides; a setting that matches none is not judged.
_RISK_DIRECTION: tuple[tuple[str, str], ...] = (
    ("risk.sizing.risk_per_trade_pct", "up"),
    ("risk.sizing.max_", "up"),
    ("risk.sizing.min_", "down"),
    ("risk.sizing.slippage_allowance_pips", "down"),
    ("risk.exposure.max_", "up"),
    ("risk.exposure.bucket_leverage", "up"),
    ("risk.exposure.default_group_leverage", "up"),
    ("risk.exposure.allow_opposing_positions", "on"),
    ("risk.breakers.daily_loss", "up"),
    ("risk.breakers.max_drawdown_pct", "up"),
    ("risk.breakers.strategy.max_", "up"),
    ("risk.breakers.flatten_on_", "off"),
    ("risk.filters.max_", "up"),
    ("risk.filters.slippage_min_trades", "up"),
    ("risk.filters.slippage_lookback_hours", "down"),
    ("risk.throttle.max_", "up"),
    ("risk.correlation.enabled", "off"),
    ("risk.correlation.max_", "up"),
    ("risk.correlation.cluster_threshold", "up"),
    ("risk.correlation.stress_threshold", "up"),
    ("risk.correlation.stress_multiplier", "up"),
    ("risk.health.enabled", "off"),
    ("risk.health.min_trades", "up"),
    ("risk.health.degrade_expectancy_r", "down"),
    ("risk.health.quarantine_expectancy_r", "down"),
    ("risk.health.degrade_profit_factor", "down"),
    ("risk.health.quarantine_profit_factor", "down"),
    ("risk.health.degrade_slippage_ratio", "up"),
    ("risk.health.quarantine_slippage_ratio", "up"),
    ("risk.health.max_signal_to_fill_s", "up"),
    ("risk.health.degraded_multiplier", "up"),
    ("risk.health.probation_multiplier", "up"),
    ("risk.health.auto_probation_after_hours", "sooner"),
    ("risk.health.probation_trades", "down"),
    ("rollout.guarded.risk_multiplier", "up"),
    ("rollout.guarded.max_", "up"),
    ("news.before_min", "down"),
    ("news.after_min", "down"),
)
_GROUP_CAPS = "risk.exposure.max_group_leverage."
_STALE_NEWS = {"ignore": 0, "alert": 1, "halt_entries": 2}


def _direction(name: str) -> str | None:
    if name.startswith("rollout.gates."):
        leaf = name.rsplit(".", 1)[-1]
        return "down" if leaf.startswith("min_") else "up" if leaf.startswith("max_") else None
    for prefix, direction in _RISK_DIRECTION:
        if name.startswith(prefix):
            return direction
    return None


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


def _number(value: Any) -> Decimal | None:
    """Numbers, and decimals dumped as strings, as something comparable."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int | float | str):
        try:
            return Decimal(str(value))
        except InvalidOperation:
            return None
    return None


def _looser(direction: str, before: Any, after: Any) -> str | None:
    """How a change reads if it permits more than before, else None."""
    if direction in ("off", "on"):
        permits = direction == "on"
        if before is (not permits) and after is permits:
            return "on" if permits else "off"
        return None
    old, new = _number(before), _number(after)
    if direction == "up":
        if old is not None and after is None:
            return f"{before} -> no limit"
        if old is not None and new is not None and new > old:
            return f"{before} -> {after}"
    elif direction == "down":
        if old is not None and new is not None and new < old:
            return f"{before} -> {after}"
    elif direction == "sooner":
        if before is None and new is not None:
            return f"never -> {after}"
        if old is not None and new is not None and new < old:
            return f"{before} -> {after}"
    return None


def _policy_loosened(old: dict[str, Any], new: dict[str, Any], changed: list[str]) -> list[str]:
    out: list[str] = []
    for name in changed:
        if name.startswith(_GROUP_CAPS):
            # A group without its own cap falls back to the default one.
            group = name[len(_GROUP_CAPS) :]
            exposure_old, exposure_new = old["risk"]["exposure"], new["risk"]["exposure"]
            before = exposure_old["max_group_leverage"].get(group, exposure_old["default_group_leverage"])
            after = exposure_new["max_group_leverage"].get(group, exposure_new["default_group_leverage"])
            if after > before:
                out.append(f"{name}: {before} -> {after}")
            continue
        before, after = _get(old, name), _get(new, name)
        if name == "news.calendar_file":
            if before is not None and after is None:
                out.append(f"{name}: removed, so no news blackouts apply")
        elif name == "news.impacts":
            dropped = sorted(set(before or []) - set(after or []))
            if dropped:
                out.append(f"{name}: no longer blacking out {', '.join(dropped)}")
        elif name == "news.stale_policy":
            if _STALE_NEWS.get(after, 0) < _STALE_NEWS.get(before, 0):
                out.append(f"{name}: {before} -> {after}")
        else:
            direction = _direction(name)
            verdict = _looser(direction, before, after) if direction else None
            if verdict:
                out.append(f"{name}: {verdict}")
    return out


def _class_defaults(type_name: str) -> tuple[frozenset[str], frozenset[str] | None] | None:
    """(allowed regimes, allowed sessions) a strategy type falls back to; None if the type is unknown."""
    from tradesys.strategies.registry import strategy_class  # the strategies import the schema

    try:
        cls = strategy_class(type_name)
    except ConfigError:
        return None
    return frozenset(r.value for r in cls.default_allowed_regimes), cls.default_allowed_sessions


def _names(configured: list[str] | None, default: frozenset[str]) -> frozenset[str]:
    return default if configured is None else frozenset(configured)


def _sessions(configured: list[str] | None, default: frozenset[str] | None) -> frozenset[str] | None:
    return default if configured is None else frozenset(configured)


def _strategy_loosened(
    sid: str, before: dict[str, Any], after: dict[str, Any], old: dict[str, Any], new: dict[str, Any]
) -> list[str]:
    out: list[str] = []
    name = f"strategies.{sid}"

    def judge(label: str, direction: str, was: Any, now: Any) -> None:
        verdict = _looser(direction, was, now)
        if verdict:
            out.append(f"{name}.{label}: {verdict}")

    judge("capital_weight", "up", before["capital_weight"], after["capital_weight"])
    for symbol in sorted(set(before["symbols"]) & set(after["symbols"])):
        judge(f"symbols.{symbol}", "up", before["symbols"][symbol], after["symbols"][symbol])
    for key in sorted(set(before["cooldown"]) & set(after["cooldown"])):
        judge(f"cooldown.{key}", "down", before["cooldown"][key], after["cooldown"][key])

    # An override only means something relative to the default it replaces.
    if before["risk_per_trade_pct"] != after["risk_per_trade_pct"]:
        default_old, default_new = (tree["risk"]["sizing"]["risk_per_trade_pct"] for tree in (old, new))
        was = default_old if before["risk_per_trade_pct"] is None else before["risk_per_trade_pct"]
        now = default_new if after["risk_per_trade_pct"] is None else after["risk_per_trade_pct"]
        judge("risk_per_trade_pct", "up", was, now)
    if before["max_positions"] != after["max_positions"]:
        cap_old, cap_new = (tree["risk"]["exposure"]["max_positions_per_strategy"] for tree in (old, new))
        was = cap_old if before["max_positions"] is None else min(cap_old, before["max_positions"])
        now = cap_new if after["max_positions"] is None else min(cap_new, after["max_positions"])
        judge("max_positions", "up", was, now)

    regimes_changed = before["allowed_regimes"] != after["allowed_regimes"]
    sessions_changed = before["allowed_sessions"] != after["allowed_sessions"]
    if regimes_changed or sessions_changed:
        defaults = _class_defaults(after["type"])
        if defaults is None:
            return out
        default_regimes, default_sessions = defaults
        if regimes_changed:
            was_r = _names(before["allowed_regimes"], default_regimes)
            now_r = _names(after["allowed_regimes"], default_regimes)
            added = sorted(now_r - was_r)
            if added:
                out.append(f"{name}.allowed_regimes: also {', '.join(added)}")
        if sessions_changed:
            # No list at all means any session.
            was_s = _sessions(before["allowed_sessions"], default_sessions)
            now_s = _sessions(after["allowed_sessions"], default_sessions)
            if now_s is None and was_s is not None:
                out.append(f"{name}.allowed_sessions: any session")
            elif now_s is not None and was_s is not None:
                added = sorted(now_s - was_s)
                if added:
                    out.append(f"{name}.allowed_sessions: also {', '.join(added)}")
    return out


def plan_reload(current: AppConfig, path: Path | str) -> ReloadPlan:
    """Validate a candidate config and decide whether it is safe to hot-apply.

    Structural changes (instruments, venues, strategy set, modes, timeframes,
    persistence, ...) are *blocked*: they need a restart so that warm-up,
    subscriptions and reconciliation run against the new shape.  Risk-policy and
    strategy-parameter changes are allowed; any that loosen the policy are reported.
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
        if section not in HOT_SECTIONS:
            blocked.extend(section_changes)
            continue
        for name in section_changes:
            if any(name == item or name.startswith(f"{item}.") for item in RESTART_ONLY):
                blocked.append(f"{name} (read only when the engine starts)")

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

    loosened = _policy_loosened(old, new, changed)
    for sid in sorted(set(old_strats) & set(new_strats)):
        loosened.extend(_strategy_loosened(sid, old_strats[sid], new_strats[sid], old, new))

    return ReloadPlan(
        config=candidate,
        changed=tuple(changed),
        blocked=tuple(blocked),
        loosened=tuple(loosened),
        disabled_strategies=tuple(disabled),
    )
