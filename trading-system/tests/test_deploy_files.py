"""The files a deployment is made from must keep describing the system as it is.

Nothing here starts a container or a service: these tests tie the example
configuration, the environment template, the image definition, the compose file, the
systemd units and the dependency lock to the code they are about, so that none of them
can drift into describing a command, a variable or a version that no longer exists.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import shlex
from pathlib import Path
from types import ModuleType
from typing import Any

import yaml
from pydantic import BaseModel

from tradesys.backtest.walkforward import WalkForwardSpec
from tradesys.cli import build_parser, deep_validate
from tradesys.config.loader import load_config
from tradesys.config.schema import AppConfig
from tradesys.engine.runner import EXIT_CONFIG
from tradesys.engine.venues import LIVE_ACK_ENV, LIVE_ACK_VALUE

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"
DEPLOY = ROOT / "deploy"
UNITS = sorted((DEPLOY / "systemd").glob("*.service"))
CONTAINER_CONFIG = "/etc/tradesys/system.yaml"
CONTAINER_DATA = "/var/lib/tradesys"


def parses(arguments: list[str]) -> argparse.Namespace:
    """The command line parses: the subcommand and every option it uses exist."""
    return build_parser().parse_args(arguments)


def unit_settings(path: Path) -> dict[str, list[str]]:
    settings: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith(("#", "[")) and "=" in line:
            key, _, value = line.partition("=")
            settings.setdefault(key.strip(), []).append(value.strip())
    return settings


def seconds(text: str) -> float:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)s?", text.strip())
    assert match, f"not a plain number of seconds: {text!r}"
    return float(match.group(1))


def dockerfile_json(instruction: str) -> list[list[str]]:
    """Every exec-form (JSON array) argument of ``instruction`` in the Dockerfile."""
    text = (DEPLOY / "Dockerfile").read_text(encoding="utf-8").replace("\\\n", " ")
    found = re.findall(rf"^\s*(?:HEALTHCHECK\b.*?\s)?{instruction}\s+(\[.*\])\s*$", text, flags=re.MULTILINE)
    return [json.loads(item) for item in found]


def lock_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "lock_requirements", ROOT / "scripts" / "lock_requirements.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# example configuration
# ---------------------------------------------------------------------------


def test_the_example_configuration_is_valid_as_shipped() -> None:
    config = load_config(CONFIG / "system.example.yaml")
    errors, warnings, facts = deep_validate(config, {})

    assert errors == []
    # Without any environment the only thing to say is that the control API has no token yet.
    assert len(warnings) == 1 and "TRADESYS_API_TOKEN" in warnings[0], warnings
    assert 0 < facts["warmup_needed"] <= config.data.warmup_base_bars


def test_the_example_configuration_shows_what_the_brief_asks_for() -> None:
    config = load_config(CONFIG / "system.example.yaml")

    kinds = {strategy.type for strategy in config.strategies}
    assert {"trend_following", "mean_reversion"} <= kinds, "two contrasting strategies"
    assert len(config.instruments) >= 4, "several symbols"
    assert all(len(strategy.symbols) >= 2 for strategy in config.strategies), "each across symbols"
    modes = {strategy.mode.value for strategy in config.strategies}
    assert "live" not in modes, "the shipped example must not trade a real account"
    assert {"paper", "shadow"} <= modes
    assert sum(1 for s in config.strategies if s.mode.value == "paper") >= 2
    assert config.risk.kill_switch == "off"


def test_the_example_walk_forward_spec_names_real_strategies_and_parameters() -> None:
    config = load_config(CONFIG / "system.example.yaml")
    spec = WalkForwardSpec.load(CONFIG / "walk_forward.example.yaml")

    by_id = {strategy.id: strategy for strategy in config.strategies}
    assert spec.grid, "an example with nothing to search shows nothing"
    for strategy_id, grid in spec.grid.items():
        assert strategy_id in by_id, f"{strategy_id} is not a strategy of the example configuration"
        for name, values in grid.items():
            assert name in by_id[strategy_id].params, f"{strategy_id} has no parameter {name}"
            assert len(values) >= 2, f"{strategy_id}.{name}: one value is not a search"


# ---------------------------------------------------------------------------
# environment template
# ---------------------------------------------------------------------------


def env_defaults(model: type[BaseModel], seen: set[type[BaseModel]] | None = None) -> set[str]:
    """Default values of every ``*_env`` field reachable from ``model``."""
    seen = set() if seen is None else seen
    if model in seen:
        return set()
    seen.add(model)
    names: set[str] = set()
    for field_name, field in model.model_fields.items():
        if field_name.endswith("_env") and isinstance(field.default, str):
            names.add(field.default)
        names |= nested_env_defaults(field.annotation, seen)
    return names


def nested_env_defaults(annotation: Any, seen: set[type[BaseModel]]) -> set[str]:
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        return env_defaults(annotation, seen)
    names: set[str] = set()
    for argument in getattr(annotation, "__args__", ()):
        names |= nested_env_defaults(argument, seen)
    for item in getattr(annotation, "__metadata__", ()):
        names |= nested_env_defaults(item, seen)
    return names


def test_the_environment_template_names_every_variable_the_system_reads() -> None:
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    offered = set(re.findall(r"^#?\s*([A-Z][A-Z0-9_]+)=", template, flags=re.MULTILINE))

    by_default = env_defaults(AppConfig)
    assert {"TRADESYS_API_TOKEN", "OANDA_API_TOKEN", "OANDA_ACCOUNT_ID", "TELEGRAM_BOT_TOKEN"} <= by_default
    in_example = set(re.findall(r"_env:\s*([A-Z][A-Z0-9_]+)", (CONFIG / "system.example.yaml").read_text()))
    assert "TRADESYS_POSTGRES_DSN" in in_example

    missing = (by_default | in_example | {LIVE_ACK_ENV}) - offered
    assert not missing, f".env.example does not mention {sorted(missing)}"
    assert f"# {LIVE_ACK_ENV}={LIVE_ACK_VALUE}" in template, "the acknowledgement must ship commented out"


def test_the_environment_template_ships_no_values() -> None:
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    for line in template.splitlines():
        if line and not line.startswith("#"):
            name, _, value = line.partition("=")
            assert value == "", f"{name} has a value in the template"


# ---------------------------------------------------------------------------
# container image and compose file
# ---------------------------------------------------------------------------


def test_the_image_runs_the_watchdog_and_probes_the_heartbeat() -> None:
    assert dockerfile_json("ENTRYPOINT") == [["tradesys"]]
    (command,) = dockerfile_json("CMD")[-1:]
    assert parses(command).command == "watchdog"
    assert command[-2:] == ["-c", CONTAINER_CONFIG]

    (probe,) = [item for item in dockerfile_json("CMD") if item[:1] == ["tradesys"]]
    assert parses(probe[1:]).command == "health"
    assert probe[-2:] == ["-c", CONTAINER_CONFIG]


def test_the_image_does_not_run_as_root_and_keeps_state_in_a_volume() -> None:
    text = (DEPLOY / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^USER tradesys$", text, flags=re.MULTILINE)
    assert f'VOLUME ["{CONTAINER_DATA}"]' in text
    assert "--constraint /tmp/requirements.lock" in text, "the image must install the pinned versions"
    # The build context has to contain what the image is built from, and no secrets.
    ignored = (ROOT / ".dockerignore").read_text(encoding="utf-8").split()
    assert ".env" in ignored and "var/" in ignored
    assert not {"src/", "pyproject.toml", "requirements.lock", "README.md"} & set(ignored)


def test_the_compose_file_runs_real_commands_with_room_to_stop_cleanly() -> None:
    compose = yaml.safe_load((DEPLOY / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    engine, projector, postgres = services["engine"], services["projector"], services["postgres"]
    example = load_config(CONFIG / "system.example.yaml")

    # The engine uses the image's own command (the watchdog) and is given time to stop.
    assert "command" not in engine and "entrypoint" not in engine
    assert seconds(engine["stop_grace_period"]) > example.watchdog.term_grace_s
    assert engine["restart"].startswith("on-failure"), "a clean stop must stay stopped"
    assert "ports" not in engine, "the control API must not be published by default"
    assert f"../config:{CONTAINER_CONFIG.rsplit('/', 1)[0]}:ro" in engine["volumes"]
    assert f"tradesys-data:{CONTAINER_DATA}" in engine["volumes"]

    # The mirror is optional, reads the same data directory, and follows the journal.
    assert projector["profiles"] == ["mirror"] and postgres["profiles"] == ["mirror"]
    arguments = parses(projector["command"])
    assert arguments.command == "project" and arguments.follow is True
    assert f"tradesys-data:{CONTAINER_DATA}" in projector["volumes"]
    assert "projector" not in engine.get("depends_on", {}) and "postgres" not in engine.get("depends_on", {})
    assert "TRADESYS_POSTGRES_DSN" in projector["environment"]
    assert set(compose["volumes"]) == {"tradesys-data", "tradesys-pg"}


# ---------------------------------------------------------------------------
# systemd units
# ---------------------------------------------------------------------------


def test_there_is_a_unit_for_the_engine_and_one_for_the_mirror() -> None:
    assert [path.name for path in UNITS] == ["tradesys-projector.service", "tradesys.service"]


def test_the_units_run_real_commands() -> None:
    commands: dict[str, list[str]] = {}
    for unit in UNITS:
        settings = unit_settings(unit)
        for key in ("ExecStart", "ExecReload"):
            for line in settings.get(key, []):
                executable, *arguments = shlex.split(line)
                assert executable.endswith("/bin/tradesys")
                assert arguments[-2:] == ["-c", CONTAINER_CONFIG] or "-c" in arguments
                commands[f"{unit.name}:{key}"] = arguments
                parses(arguments)

    assert commands["tradesys.service:ExecStart"][0] == "watchdog"
    assert commands["tradesys.service:ExecReload"][0] == "reload"
    assert commands["tradesys-projector.service:ExecStart"][:1] == ["project"]
    assert "--follow" in commands["tradesys-projector.service:ExecStart"]


def test_the_engine_unit_agrees_with_the_exit_statuses_and_the_stop_sequence() -> None:
    settings = unit_settings(DEPLOY / "systemd" / "tradesys.service")
    example = load_config(CONFIG / "system.example.yaml")

    # A refused configuration is not restarted; everything else that fails is.
    assert settings["RestartPreventExitStatus"] == [str(EXIT_CONFIG)]
    assert settings["Restart"] == ["on-failure"]
    # SIGTERM reaches the watchdog only, which needs longer than its own grace period.
    assert settings["KillMode"] == ["mixed"]
    assert seconds(settings["TimeoutStopSec"][0]) > example.watchdog.term_grace_s
    # The service account can write its data directory and nothing else.
    assert settings["User"] == ["tradesys"]
    assert settings["ProtectSystem"] == ["strict"]
    assert settings["ReadWritePaths"] == [CONTAINER_DATA]
    assert settings["NoNewPrivileges"] == ["yes"]
    assert settings["EnvironmentFile"] == ["/etc/tradesys/tradesys.env"]


def test_the_mirror_unit_cannot_hold_the_engine_back() -> None:
    engine = (DEPLOY / "systemd" / "tradesys.service").read_text(encoding="utf-8")
    assert "projector" not in engine.split("[Unit]", 1)[1].split("[Service]", 1)[0]
    settings = unit_settings(DEPLOY / "systemd" / "tradesys-projector.service")
    assert settings["Restart"] == ["always"]
    assert settings["RestartPreventExitStatus"] == [str(EXIT_CONFIG)]


# ---------------------------------------------------------------------------
# dependency lock
# ---------------------------------------------------------------------------


def test_the_lock_pins_the_versions_these_tests_are_running_against() -> None:
    lock = lock_module()
    pins = lock.read_lock(ROOT / "requirements.lock")
    installed = lock.runtime_closure(missing_ok=True)

    for direct in ("pydantic", "pyyaml", "aiohttp", "tzdata", "psycopg"):
        assert direct in pins, f"requirements.lock does not pin {direct}"
    different = {
        name: (pins.get(name), version) for name, version in installed.items() if pins.get(name) != version
    }
    assert not different, (
        "requirements.lock (pinned, installed) differs: "
        f"{different}. Install with `pip install -c requirements.lock -e '.[dev,postgres]'`, or after a "
        "deliberate upgrade regenerate it with `python scripts/lock_requirements.py`."
    )
