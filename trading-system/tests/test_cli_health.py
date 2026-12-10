"""``tradesys health``: the token-free liveness probe used by container and host health checks."""

from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

from tests.helpers import base_config_dict
from tradesys.cli import main
from tradesys.ops.process import HEARTBEAT_FILE, write_heartbeat


@pytest.fixture
def config(tmp_path: Path) -> Path:
    raw = copy.deepcopy(base_config_dict())
    raw["system"]["data_dir"] = str(tmp_path / "var")
    raw["watchdog"] = {"heartbeat_timeout_s": 30}
    path = tmp_path / "system.yaml"
    path.write_text(yaml.safe_dump(raw))
    (tmp_path / "var").mkdir()
    return path


def beat(config: Path, age_s: float, **extra: Any) -> None:
    payload = {"wall_ts": datetime.now(UTC) - timedelta(seconds=age_s), "pid": 4242, "seq": 7, **extra}
    write_heartbeat(config.parent / "var" / HEARTBEAT_FILE, payload)


def test_health_succeeds_only_on_a_fresh_heartbeat(config: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["health", "-c", str(config)]) == 1
    assert "no heartbeat" in capsys.readouterr().err

    beat(config, 2.0, engine={"halt_level": "HALT_NEW_ENTRIES"})
    assert main(["health", "-c", str(config)]) == 0
    out = capsys.readouterr().out
    assert "pid 4242" in out and "safe mode HALT_NEW_ENTRIES" in out

    # The process may still be there; a loop that stopped turning is what this probe is for.
    beat(config, 600.0, engine={"halt_level": "NONE"})
    assert main(["health", "-c", str(config)]) == 1
    err = capsys.readouterr().err
    assert "STALE" in err and "the limit is 30s" in err


def test_health_does_not_trust_a_heartbeat_it_cannot_read(
    config: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = config.parent / "var" / HEARTBEAT_FILE
    path.write_text('{"pid": 1}')  # no time in it
    assert main(["health", "-c", str(config)]) == 1
    assert "unreadable heartbeat" in capsys.readouterr().err
    path.write_text('{"pid": 1, "wall_ts": "soon"}')
    assert main(["health", "-c", str(config)]) == 1
    assert "unreadable heartbeat" in capsys.readouterr().err
    path.write_text("{ torn")
    assert main(["health", "-c", str(config)]) == 1
    assert "no heartbeat" in capsys.readouterr().err
    # A heartbeat without engine details is still a heartbeat.
    beat(config, 1.0)
    assert main(["health", "-c", str(config)]) == 0
    assert "safe mode None" in capsys.readouterr().out
