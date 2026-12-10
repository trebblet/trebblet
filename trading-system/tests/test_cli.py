"""The command line: what an operator types, what it exits with, what it leaves behind.

Commands that talk to the engine run against a stand-in control API on a loopback
port; everything else runs for real on files in a temporary directory.  One test at
the end drives a real watchdog and engine process through the whole operator cycle.
"""

from __future__ import annotations

import json
import logging
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from tests.helpers import T0, base_config_dict
from tests.live_helpers import LiveHarness
from tests.ops_helpers import (
    LoopThread,
    ModuleProxy,
    Mutate,
    RecordingApi,
    build_config,
    free_port,
    write_config,
)
from tradesys import cli as cli_module
from tradesys.cli import EXIT_ERROR, api_url, build_parser, main
from tradesys.core.clock import SimClock
from tradesys.engine.runner import EXIT_CONFIG, EXIT_OK
from tradesys.ops.process import (
    HEARTBEAT_FILE,
    KILL_FILE,
    read_heartbeat,
    read_kill_file,
    write_heartbeat,
    write_kill_file,
)
from tradesys.persistence.journal import Journal, verify_journal
from tradesys.persistence.store import Store

TOKEN = "cli-test-token-0123456789abcdef"

SUMMARY = {
    "system": "tradesys",
    "ts": "2026-03-10T09:00:00.000000Z",
    "policy_version": "3f2a9c1d",
    "halt_level": "HALT_NEW_ENTRIES",
    "halts": [{"key": "manual:global:all", "level": "HALT_NEW_ENTRIES", "reason": "operator"}],
    "market_open": True,
    "books": {"paper": {"equity": "100250.50", "open_positions": 2, "venue_healthy": False}},
    "strategies": {"trend": "HEALTHY", "meanrev": "PROBATION"},
}


class Cli:
    """A configuration in a temporary directory, and a way to run commands against it."""

    def __init__(self, root: Path, capsys: pytest.CaptureFixture[str]) -> None:
        self.root = root
        self.data_dir = root / "var"
        self.config = root / "system.yaml"
        self._capsys = capsys
        self._mutations: list[Mutate] = []
        self.configure()

    def configure(self, *mutations: Mutate) -> None:
        """Rewrite the configuration file with further changes to the base configuration."""
        self._mutations.extend(mutations)

        def base(raw: dict[str, Any]) -> None:
            raw["system"]["data_dir"] = str(self.data_dir)
            raw["data"]["warmup_base_bars"] = 600

        write_config(self.config, base, *self._mutations)

    def block_data_dir(self) -> None:
        """Make the data directory impossible to create: a file sits where its parent should be."""
        blocker = self.root / "blocker"
        blocker.write_text("not a directory", encoding="utf-8")
        self.data_dir = blocker / "var"
        self.configure()

    def raw(self, *argv: str) -> tuple[int, str, str]:
        code = main(list(argv))
        captured = self._capsys.readouterr()
        return code, captured.out, captured.err

    def run(self, command: str, *argv: str) -> tuple[int, str, str]:
        return self.raw(command, "-c", str(self.config), *argv)

    @property
    def kill_file(self) -> Path:
        return self.data_dir / KILL_FILE


@pytest.fixture
def cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> Iterator[Cli]:
    logger = logging.getLogger("tradesys")
    level = logger.level  # research commands turn the engine's terminal logging down
    yield Cli(tmp_path, capsys)
    logger.setLevel(level)


class EngineApi(RecordingApi):
    """The stand-in control API; it also notes whether the kill file existed at each request."""

    def __init__(self, cli: Cli, host: str = "127.0.0.1") -> None:
        super().__init__(host=host)
        self._cli = cli
        self.kill_file_seen: list[tuple[bool, str] | None] = []

    async def handle(self, request: web.Request) -> web.StreamResponse:
        self.kill_file_seen.append(read_kill_file(self._cli.kill_file))
        return await super().handle(request)


def serve(cli: Cli, monkeypatch: pytest.MonkeyPatch, host: str = "127.0.0.1") -> Iterator[EngineApi]:
    thread = LoopThread()
    api = EngineApi(cli, host)
    thread.run(api.start())
    monkeypatch.setenv("TRADESYS_API_TOKEN", TOKEN)
    cli.configure(lambda raw: raw.update(control_api={"enabled": True, "host": host, "port": api.port}))
    try:
        yield api
    finally:
        thread.run(api.stop())
        thread.stop()


@pytest.fixture
def engine_api(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> Iterator[EngineApi]:
    """An engine that answers on the configured control port with the configured token."""
    yield from serve(cli, monkeypatch)


@pytest.fixture
def no_engine(cli: Cli, monkeypatch: pytest.MonkeyPatch) -> None:
    """The control API is configured, but nothing listens on its port."""
    monkeypatch.setenv("TRADESYS_API_TOKEN", TOKEN)
    cli.configure(lambda raw: raw.update(control_api={"enabled": True, "port": free_port()}))


def beat(cli: Cli, age_s: float = 1.0, **engine: Any) -> None:
    payload = {"wall_ts": datetime.now(UTC) - timedelta(seconds=age_s), "pid": 4242, "engine": engine}
    cli.data_dir.mkdir(parents=True, exist_ok=True)
    write_heartbeat(cli.data_dir / HEARTBEAT_FILE, payload)


# ===========================================================================
# configuration and arguments
# ===========================================================================


def test_validate_config_describes_a_usable_configuration(cli):
    code, out, _err = cli.run("validate-config")
    assert code == EXIT_OK
    assert "policy version" in out and "configuration is valid" in out
    assert "strategy   trend" in out and "strategy   meanrev" in out
    assert not cli.data_dir.exists()  # validating starts nothing and writes nothing


def test_validate_config_refuses_what_would_fail_at_start_up(cli):
    """The schema is not the whole story: here the strategies need more history than is requested."""
    cli.configure(lambda raw: raw["data"].update(warmup_base_bars=5))
    code, out, _err = cli.run("validate-config")
    assert code == EXIT_CONFIG
    assert "ERROR" in out and "configuration is NOT usable" in out


@pytest.mark.parametrize(
    "argv",
    [
        ["validate-config"],
        ["watchdog"],
        ["backtest"],
        ["gen-data", "--out", "x"],
        ["status"],
        ["health"],
        ["kill"],
        ["halt"],
        ["resume"],
        ["stop"],
        ["emergency"],
        ["verify-journal"],
        ["promotion-check"],
        ["project"],
    ],
    ids=lambda argv: argv[0],
)
@pytest.mark.parametrize("content", ["system: [not a mapping\n", "risk: {no_such_setting: 1}\n", None])
def test_a_configuration_that_cannot_be_loaded_exits_78_without_a_traceback(cli, argv, content):
    if content is None:
        cli.config.unlink()
    else:
        cli.config.write_text(content, encoding="utf-8")
    code, out, err = cli.run(*argv)
    assert code == EXIT_CONFIG
    assert out == "" and str(cli.config) in err
    assert "Traceback" not in err
    assert not cli.data_dir.exists()


def test_the_engine_itself_refuses_an_unusable_configuration_with_78(cli, root_logging):
    cli.config.write_text("system: [not a mapping\n", encoding="utf-8")
    code, _out, _err = cli.run("run", "--no-log-file")
    assert code == EXIT_CONFIG
    assert not cli.data_dir.exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["gen-data", "--out", "x", "--days", "0"],
        ["gen-data", "--out", "x", "--days", "-3"],
        ["gen-data", "--out", "x", "--days", "two"],
        ["gen-data", "--out", "x", "--end", "yesterday"],
        ["gen-data", "--out", "x", "--end", "1700000000"],  # a bare number is not a time
        ["gen-data", "--out", "x", "--end", "2026-03-16T09:00:00"],  # no time zone
        ["backtest", "--start", "10/03/2026"],
        ["backtest", "--end", ""],
        ["walk-forward", "--spec", "x", "--start", "soon"],
        ["fetch-history", "--out", "x", "--bars", "0"],
        ["project", "--interval", "0"],
        ["project", "--interval", "nan"],
        ["halt", "--scope", "planet"],
        ["halt", "--level", "nuke"],
        ["verify-journal"],  # neither --config nor --dir
        ["frobnicate"],
        [],
    ],
    ids=" ".join,
)
def test_arguments_that_cannot_be_meant_are_refused_before_anything_runs(cli, capsys, argv):
    takes_config = argv[:1] not in ([], ["verify-journal"], ["frobnicate"])
    with pytest.raises(SystemExit) as stop:
        main([argv[0], "-c", str(cli.config), *argv[1:]] if takes_config else argv)
    assert stop.value.code == 2
    assert "error:" in capsys.readouterr().err
    assert not cli.data_dir.exists()


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-03-16", datetime(2026, 3, 16, tzinfo=UTC)),  # a plain date is midnight UTC
        ("2026-03-16T09:00:00Z", datetime(2026, 3, 16, 9, tzinfo=UTC)),
        ("2026-03-16T10:00:00+01:00", datetime(2026, 3, 16, 9, tzinfo=UTC)),
        (" 2026-03-16T09:00:00.123456789Z ", datetime(2026, 3, 16, 9, 0, 0, 123456, tzinfo=UTC)),
    ],
)
def test_times_on_the_command_line_are_dates_or_iso_8601_with_a_zone(text, expected):
    args = build_parser().parse_args(["backtest", "-c", "x", "--start", text])
    assert args.start == expected


def test_the_version_is_printed(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert capsys.readouterr().out.startswith("tradesys ")


# ===========================================================================
# research: data, backtest, walk-forward
# ===========================================================================


@pytest.fixture
def bars(cli: Cli) -> Path:
    """Two weeks of generated bars for every instrument."""
    directory = cli.root / "bars"
    code, out, _err = cli.run(
        "gen-data", "--out", str(directory), "--days", "14", "--end", "2026-03-16T09:00:00Z", "--seed", "11"
    )
    assert code == EXIT_OK
    assert "say nothing about profitability" in out
    return directory


def test_generated_data_is_one_file_per_instrument_and_the_same_for_the_same_seed(cli, bars):
    assert sorted(path.name for path in bars.iterdir()) == [
        "EUR_USD_M5.csv",
        "GBP_USD_M5.csv",
        "USD_JPY_M5.csv",
    ]
    again = cli.root / "again"
    cli.run("gen-data", "--out", str(again), "--days", "14", "--end", "2026-03-16T09:00:00Z", "--seed", "11")
    other = cli.root / "other"
    cli.run("gen-data", "--out", str(other), "--days", "14", "--end", "2026-03-16T09:00:00Z", "--seed", "12")
    name = "EUR_USD_M5.csv"
    assert (again / name).read_bytes() == (bars / name).read_bytes()
    assert (other / name).read_bytes() != (bars / name).read_bytes()


def test_a_backtest_writes_its_report_and_an_audit_journal_that_verifies(cli, bars):
    out_dir = cli.root / "run1"
    code, out, _err = cli.run(
        "backtest", "--data", str(bars), "--start", "2026-03-10T09:00:00Z", "--out", str(out_dir), "--journal"
    )
    assert code == EXIT_OK
    assert f"report written to {out_dir}" in out
    assert {"summary.json", "report.txt", "trades.csv"} <= {path.name for path in out_dir.iterdir()}
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert isinstance(summary, dict) and summary
    code, out, _err = cli.raw("verify-journal", "--dir", str(out_dir / "journal"))
    assert code == EXIT_OK and "hash chain intact" in out
    assert not cli.data_dir.exists()  # research never touches the live data directory


def test_a_research_run_keeps_the_simulated_engines_warnings_off_the_terminal(cli, bars, caplog):
    """The report is the output.  Halts raised inside the simulation are in it and in the journal."""

    def trip_easily(raw: dict[str, Any]) -> None:
        raw.setdefault("risk", {}).setdefault("breakers", {})["strategy"] = {"max_consecutive_losses": 1}

    cli.configure(trip_easily)
    argv = ["backtest", "--data", str(bars), "--start", "2026-03-10"]
    code, out, _err = cli.run(*argv)
    assert code == EXIT_OK and "STRATEGY" in out
    assert [r for r in caplog.records if r.name.startswith("tradesys") and r.levelno < logging.ERROR] == []
    code, _out, _err = cli.run(*argv, "--log-level", "WARNING")
    assert code == EXIT_OK
    assert any("halt raised" in record.getMessage() for record in caplog.records)  # shown when asked for


def test_the_same_backtest_twice_ends_on_the_same_journal_hash(cli, bars):
    """Determinism, seen from the command line: same bars and policy, same chain of records."""
    tips = []
    for name in ("a", "b"):
        out_dir = cli.root / name
        code, _out, _err = cli.run(
            "backtest", "--data", str(bars), "--start", "2026-03-10", "--out", str(out_dir), "--journal"
        )
        assert code == EXIT_OK
        journal = Journal(out_dir / "journal", SimClock(T0), fsync="never")
        tips.append((journal.seq, journal.last_hash))
        journal.close()
    assert tips[0] == tips[1] and tips[0][0] > 0


def test_a_backtest_without_its_bar_files_is_one_line_of_error(cli):
    code, out, err = cli.run("backtest", "--data", str(cli.root / "nowhere"))
    assert code == EXIT_ERROR
    assert out == "" and "nowhere" in err and "Traceback" not in err
    assert err.count("\n") == 1


def test_a_bar_file_that_is_not_text_is_a_data_error(cli, bars):
    path = bars / "EUR_USD_M5.csv"
    path.write_bytes(path.read_text(encoding="utf-8").encode("utf-16"))
    code, _out, err = cli.run("backtest", "--data", str(bars))
    assert code == EXIT_ERROR
    assert "DataIntegrityError" in err and "EUR_USD_M5" in err


@pytest.mark.parametrize(
    "content",
    [
        b"train_days: [\n",
        b"grid: {}\n",
        "train_days: 5\ntest_days: 2\ngrid: {}\n".encode("utf-16"),
    ],
    ids=["not-yaml", "incomplete", "utf-16"],
)
def test_a_walk_forward_study_that_cannot_be_read_is_a_configuration_error(cli, bars, content):
    spec = cli.root / "study.yaml"
    spec.write_bytes(content)
    code, _out, err = cli.run("walk-forward", "--spec", str(spec), "--data", str(bars))
    assert code == EXIT_CONFIG
    assert "cannot load walk-forward study" in err and str(spec) in err


# ===========================================================================
# operating a running engine
# ===========================================================================


def test_status_shows_what_the_engine_reports(cli, engine_api):
    engine_api.replies["/summary"] = (200, SUMMARY)
    code, out, err = cli.run("status")
    assert code == EXIT_OK and err == ""
    assert "safe mode HALT_NEW_ENTRIES" in out and "market open" in out and "policy 3f2a9c1d" in out
    assert "HALT manual:global:all [HALT_NEW_ENTRIES] operator" in out
    assert "book paper: equity 100250.50  open positions 2  VENUE DOWN" in out
    assert "strategy meanrev: PROBATION" in out
    (request,) = engine_api.requests
    assert (request["method"], request["path"]) == ("GET", "/summary")
    assert request["authorization"] == f"Bearer {TOKEN}"


def test_status_as_json_is_the_engines_full_status(cli, engine_api):
    engine_api.replies["/status"] = (200, {"system": "tradesys", "books": {"paper": {"positions": []}}})
    code, out, _err = cli.run("status", "--json")
    assert code == EXIT_OK
    assert json.loads(out) == {"system": "tradesys", "books": {"paper": {"positions": []}}}
    assert engine_api.paths() == ["GET /status"]


@pytest.mark.parametrize(
    ("argv", "path", "body"),
    [
        (["halt"], "/halt", {"scope": "global", "target": "", "reason": "operator", "level": "entries"}),
        (
            [
                "halt",
                "--scope",
                "strategy",
                "--target",
                "trend",
                "--level",
                "flatten",
                "--reason",
                "bad fills",
            ],
            "/halt",
            {"scope": "strategy", "target": "trend", "reason": "bad fills", "level": "flatten"},
        ),
        (["resume"], "/resume", {"key": ""}),
        (["resume", "--key", "breaker:max_drawdown:paper"], "/resume", {"key": "breaker:max_drawdown:paper"}),
        (["flatten"], "/flatten", {"reason": "operator", "book": "", "strategy_id": ""}),
        (
            ["flatten", "--book", "paper", "--reason", "weekend"],
            "/flatten",
            {"reason": "weekend", "book": "paper", "strategy_id": ""},
        ),
        (
            ["flatten", "--strategy", "trend"],
            "/flatten",
            {"reason": "operator", "book": "", "strategy_id": "trend"},
        ),
        (["reload"], "/reload", {}),
        (["reinstate", "--strategy", "trend"], "/reinstate", {"strategy_id": "trend", "probation": True}),
        (
            ["reinstate", "--strategy", "trend", "--no-probation"],
            "/reinstate",
            {"strategy_id": "trend", "probation": False},
        ),
        (["stop"], "/stop", {"reason": "operator"}),
        (["stop", "--reason", "maintenance"], "/stop", {"reason": "maintenance"}),
    ],
    ids=" ".join,
)
def test_each_operator_command_is_one_authorised_request(cli, engine_api, argv, path, body):
    code, out, err = cli.run(*argv)
    assert code == EXIT_OK and err == ""
    (request,) = engine_api.requests
    assert (request["method"], request["path"], request["body"]) == ("POST", path, body)
    assert request["authorization"] == f"Bearer {TOKEN}"
    assert json.loads(out) == {"ok": True}


@pytest.mark.parametrize(
    ("status", "payload", "expected"),
    [
        (400, {"error": "unknown strategy nope"}, "refused (400): unknown strategy nope"),
        (401, {"error": "unauthorised"}, "refused (401): unauthorised"),
        (503, {"error": "the engine is stopping"}, "refused (503): the engine is stopping"),
        (500, None, "refused (500)"),
    ],
)
def test_a_refusal_is_reported_on_stderr_and_exits_1(cli, engine_api, status, payload, expected):
    engine_api.replies["/halt"] = (status, payload)
    code, out, err = cli.run("halt")
    assert code == EXIT_ERROR
    assert out == "" and expected in err


def test_a_command_the_engine_could_not_complete_exits_1_and_still_shows_the_answer(cli, engine_api):
    engine_api.replies["/flatten"] = (200, {"ok": False, "remaining": ["EUR_USD"]})
    code, out, _err = cli.run("flatten")
    assert code == EXIT_ERROR
    assert json.loads(out)["remaining"] == ["EUR_USD"]


@pytest.mark.parametrize("command", ["status", "halt", "resume", "stop"])
def test_an_answer_that_is_not_the_engines_is_an_error_not_a_traceback(cli, engine_api, command):
    """A proxy's error page, or another service on that port."""
    for path in ("/summary", "/halt", "/resume", "/stop"):
        engine_api.replies[path] = (200, "<html><body>502 Bad Gateway</body></html>")
    code, out, err = cli.run(command)
    assert code == EXIT_ERROR
    assert out == "" and "not JSON" in err and "Traceback" not in err


@pytest.mark.parametrize(
    "payload",
    [{"hello": "world"}, {"system": "x"}, {"system": "x", "halt_level": 1, "policy_version": 2, "books": []}],
)
def test_a_json_answer_that_is_not_a_status_is_not_printed_as_one(cli, engine_api, payload):
    engine_api.replies["/summary"] = (200, payload)
    code, _out, err = cli.run("status")
    assert code == EXIT_ERROR
    assert "not with an engine status" in err


def test_a_missing_api_token_is_explained(cli, monkeypatch):
    monkeypatch.delenv("TRADESYS_API_TOKEN", raising=False)
    cli.configure(lambda raw: raw.update(control_api={"enabled": True, "port": free_port()}))
    code, _out, err = cli.run("halt")
    assert code == EXIT_ERROR
    assert "TRADESYS_API_TOKEN" in err


def test_commands_for_the_engine_say_so_when_the_control_api_is_disabled(cli):
    code, _out, err = cli.run("halt")
    assert code == EXIT_ERROR
    assert "control_api is disabled" in err


# -- the engine cannot be asked -----------------------------------------------


def test_status_without_an_engine_reports_what_its_files_say(cli, no_engine):
    code, out, err = cli.run("status")
    assert code == EXIT_ERROR and out == ""
    assert "engine not reachable" in err and "no heartbeat file" in err and "kill file" not in err

    beat(cli, 42.0, halt_level="EMERGENCY_HALT")
    write_kill_file(cli.kill_file, "margin call", flatten=False)
    code, _out, err = cli.run("status")
    assert code == EXIT_ERROR
    assert "last heartbeat 42s ago (pid 4242), safe mode EMERGENCY_HALT" in err
    assert f"kill file present: {cli.kill_file}" in err


@pytest.mark.parametrize(
    "content",
    [
        '{"pid": 1}',
        '{"pid": 1, "wall_ts": "soon"}',
        '{"pid": 1, "wall_ts": 1e999}',
        '{"wall_ts": "2026-03-10T09:00:00"}',
        '{"wall_ts": "2026-03-10T09:00:00Z", "engine": "wedged"}',
        '{"wall_ts": "2026-03-10T09:00:00Z", "engine": []}',
        "{ torn",
        "[1, 2]",
        "",
    ],
)
def test_no_heartbeat_file_can_make_status_or_health_crash(cli, no_engine, content):
    cli.data_dir.mkdir(parents=True)
    (cli.data_dir / HEARTBEAT_FILE).write_text(content, encoding="utf-8")
    for command in ("status", "health"):
        code, _out, err = cli.run(command)
        assert code == EXIT_ERROR
        assert "heartbeat" in err and "Traceback" not in err


# -- the kill switch ----------------------------------------------------------


def test_kill_writes_the_file_before_it_asks_the_engine(cli, engine_api):
    """The file works with the engine down and survives every restart: it comes first."""
    code, out, err = cli.run("kill", "--flatten", "--reason", "margin call")
    assert code == EXIT_OK and err == ""
    assert read_kill_file(cli.kill_file) == (True, "margin call")
    (request,) = engine_api.requests
    assert (request["path"], request["body"]) == ("/kill", {"reason": "margin call", "flatten": True})
    assert engine_api.kill_file_seen == [(True, "margin call")]
    assert "kill file written" in out and "engine confirmed" in out and "flattening" in out


def test_kill_without_a_running_engine_leaves_the_file_and_says_it_was_not_confirmed(cli, no_engine):
    code, out, err = cli.run("kill")
    assert code == EXIT_ERROR  # a script must be able to tell that nobody confirmed
    assert read_kill_file(cli.kill_file) == (False, "operator")
    assert "kill file written" in out
    assert "engine did not confirm" in err and "at its next start" in err


def test_kill_with_the_control_api_disabled_relies_on_the_file_and_succeeds(cli):
    code, out, err = cli.run("kill", "--reason", "weekend")
    assert code == EXIT_OK and err == ""
    assert read_kill_file(cli.kill_file) == (False, "weekend")
    assert "reads the kill file within a second" in out


def test_a_later_plain_kill_does_not_withdraw_a_flatten(cli):
    cli.run("kill", "--flatten", "--reason", "margin call")
    cli.run("kill", "--reason", "second thoughts")
    assert read_kill_file(cli.kill_file) == (True, "second thoughts")


def test_kill_still_tells_the_engine_when_the_file_cannot_be_written(cli, engine_api):
    cli.block_data_dir()
    code, out, err = cli.run("kill")
    assert code == EXIT_OK
    assert "COULD NOT WRITE THE KILL FILE" in err
    assert engine_api.paths() == ["POST /kill"]
    assert "engine confirmed" in out


def test_kill_that_reaches_neither_the_disk_nor_the_engine_says_so_loudly(cli, no_engine):
    cli.block_data_dir()
    code, _out, err = cli.run("kill")
    assert code == EXIT_ERROR
    assert "KILL SWITCH NOT ENGAGED" in err and "Traceback" not in err


def test_resume_can_remove_the_kill_file_first(cli, engine_api, monkeypatch):
    monkeypatch.setattr(cli_module, "time", ModuleProxy(time, sleep=lambda _seconds: None))
    write_kill_file(cli.kill_file, "margin call", flatten=True)
    code, out, _err = cli.run("resume", "--remove-kill-file")
    assert code == EXIT_OK
    assert not cli.kill_file.exists() and f"removed {cli.kill_file}" in out
    assert engine_api.kill_file_seen == [None]  # gone before the engine was asked
    assert engine_api.paths() == ["POST /resume"]


def test_resume_leaves_the_kill_file_alone_unless_told(cli, engine_api):
    write_kill_file(cli.kill_file, "margin call", flatten=False)
    engine_api.replies["/resume"] = (400, {"error": "the kill file is still present"})
    code, _out, err = cli.run("resume")
    assert code == EXIT_ERROR
    assert cli.kill_file.exists() and "the kill file is still present" in err


def test_a_file_system_error_is_one_line_not_a_traceback(cli, engine_api):
    cli.kill_file.mkdir(parents=True)  # something that cannot be unlinked like a file
    code, _out, err = cli.run("resume", "--remove-kill-file")
    assert code == EXIT_ERROR
    assert err.count("\n") == 1 and "KILL" in err
    assert engine_api.requests == []  # and the engine was not asked to resume


# -- where the engine listens ---------------------------------------------------


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("127.0.0.1", "http://127.0.0.1:8787/status"),
        ("0.0.0.0", "http://127.0.0.1:8787/status"),  # bound to everything: reach it over loopback
        ("::", "http://[::1]:8787/status"),
        ("::1", "http://[::1]:8787/status"),
        ("fd00::12", "http://[fd00::12]:8787/status"),
        ("trading-host.internal", "http://trading-host.internal:8787/status"),
    ],
)
def test_the_control_api_address_as_seen_from_this_machine(host, expected):
    config = build_config(lambda raw: raw.update(control_api={"enabled": True, "host": host, "port": 8787}))
    assert api_url(config, "status") == expected


def ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
            probe.bind(("::1", 0))
    except OSError:
        return False
    return True


@pytest.mark.skipif(not ipv6_loopback(), reason="this machine has no IPv6 loopback")
def test_an_engine_listening_on_ipv6_is_reached(cli, monkeypatch):
    for api in serve(cli, monkeypatch, host="::1"):
        api.replies["/summary"] = (200, SUMMARY)
        code, out, _err = cli.run("status")
        assert code == EXIT_OK and "safe mode HALT_NEW_ENTRIES" in out


# ===========================================================================
# audit
# ===========================================================================


def write_journal(directory: Path, records: int = 3) -> Path:
    journal = Journal(directory, SimClock(T0), fsync="never")
    for n in range(records):
        journal.append("ORDER", {"n": n})
    journal.close()
    return next(iter(directory.glob("journal-*.jsonl")))


def test_verify_journal_counts_the_records_of_an_intact_chain(cli):
    write_journal(cli.data_dir / "journal")
    code, out, _err = cli.run("verify-journal")
    assert code == EXIT_OK and "3 records, hash chain intact" in out
    code, out, _err = cli.raw("verify-journal", "--dir", str(cli.data_dir / "journal"))
    assert code == EXIT_OK and "3 records, hash chain intact" in out


def test_verify_journal_exits_1_on_an_edited_record(cli):
    path = write_journal(cli.data_dir / "journal")
    path.write_text(path.read_text(encoding="utf-8").replace('"n":1', '"n":7'), encoding="utf-8")
    code, out, err = cli.run("verify-journal")
    assert code == EXIT_ERROR
    assert out == "" and "JOURNAL CORRUPT" in err


def test_verify_journal_does_not_call_a_missing_directory_intact(cli):
    """Zero records in a directory that is not there is a wrong path, not a clean bill of health."""
    code, out, err = cli.raw("verify-journal", "--dir", str(cli.root / "no-such-journal"))
    assert code == EXIT_ERROR
    assert out == "" and "no journal directory" in err
    code, _out, err = cli.run("verify-journal")  # the engine has never run from this data directory
    assert code == EXIT_ERROR and "no journal directory" in err


def test_promotion_check_needs_recorded_results(cli):
    code, _out, err = cli.run("promotion-check")
    assert code == EXIT_ERROR and "no state store" in err


def test_promotion_check_judges_every_strategy_and_fails_while_any_gate_is_open(cli):
    cli.data_dir.mkdir(parents=True)
    Store(cli.data_dir / "state.sqlite").close()
    code, out, _err = cli.run("promotion-check")
    assert code == EXIT_ERROR  # nothing has traded yet: no gate can have been passed
    assert "trend" in out and "meanrev" in out
    assert "Promotion is a configuration change made by a person" in out
    code, out, _err = cli.run("promotion-check", "--strategy", "trend")
    assert code == EXIT_ERROR and "trend" in out and "meanrev" not in out


def test_promotion_check_refuses_a_strategy_it_does_not_know(cli):
    """A typo must not read as 'every gate passed'."""
    cli.data_dir.mkdir(parents=True)
    Store(cli.data_dir / "state.sqlite").close()
    code, out, err = cli.run("promotion-check", "--strategy", "trnd")
    assert code == EXIT_ERROR
    assert out == "" and "unknown strategy 'trnd'" in err and "meanrev, trend" in err


# ===========================================================================
# the emergency procedure from the command line
# ===========================================================================


def test_emergency_on_simulated_books_engages_the_kill_switch_and_touches_no_venue(cli):
    code, out, err = cli.run("emergency", "--flatten", "--reason", "operator panic")
    assert code == EXIT_OK and err == ""
    assert read_kill_file(cli.kill_file) == (True, "operator panic")
    assert f"kill file in place: {cli.kill_file}" in out
    assert "no real venue to secure" in out


def test_emergency_does_not_claim_a_kill_file_it_could_not_write(cli):
    cli.block_data_dir()
    code, out, err = cli.run("emergency")
    assert code == EXIT_ERROR
    assert "kill file in place" not in out
    assert "THE KILL FILE COULD NOT BE WRITTEN" in err


def test_emergency_reports_a_real_venue_it_cannot_reach_and_exits_1(cli, monkeypatch):
    def live(raw: dict[str, Any]) -> None:
        raw["books"] = {"live": {"venue": {"type": "oanda"}}}
        raw["data"]["feed"] = {"type": "oanda"}
        for strategy in raw["strategies"]:
            strategy["mode"] = "live"

    for name in ("OANDA_ACCOUNT_ID", "OANDA_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    cli.configure(live)
    code, out, _err = cli.run("emergency")
    assert code == EXIT_ERROR
    assert read_kill_file(cli.kill_file) == (False, "operator emergency")  # engaged all the same
    assert "live (oanda)" in out and "ERRORS: cannot reach the venue" in out


# ===========================================================================
# the whole cycle on real processes
# ===========================================================================


def test_an_operator_session_against_a_real_watchdog_and_engine(tmp_path, capsys, monkeypatch):
    """Start under the watchdog, look, kill, resume, stop - with the real programs on a fast market."""
    port = free_port()

    def real_strategies(raw: dict[str, Any]) -> None:
        raw["strategies"] = base_config_dict()["strategies"]  # the scripted type only exists in tests
        raw["control_api"] = {"enabled": True, "port": port}

    harness = LiveHarness(tmp_path, real_strategies)
    config = str(harness.config_path)
    kill_file = harness.data_dir / KILL_FILE
    monkeypatch.setenv("TRADESYS_API_TOKEN", TOKEN)
    monkeypatch.setattr(cli_module, "time", ModuleProxy(time, sleep=lambda _seconds: None))

    def run(*argv: str) -> tuple[int, str, str]:
        code = main([argv[0], "-c", config, *argv[1:]])
        captured = capsys.readouterr()
        return code, captured.out, captured.err

    def halt_level() -> str:
        code, out, err = run("status", "--json")
        assert code == EXIT_OK, err
        return str(json.loads(out)["halt_level"])

    def wait_for(what: str, condition: Any, seconds: float = 30.0) -> None:
        deadline = time.monotonic() + seconds
        while not condition():
            assert process.poll() is None, f"the watchdog exited early: {process.communicate()[1][-3000:]}"
            assert time.monotonic() < deadline, f"timed out waiting for {what}"
            time.sleep(0.05)

    process = subprocess.Popen(
        [sys.executable, "-m", "tradesys", "watchdog", "-c", config, "--no-log-file"],
        env={**os.environ, "TRADESYS_API_TOKEN": TOKEN},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        wait_for("the engine to answer", lambda: run("status")[0] == EXIT_OK)
        assert run("health")[0] == EXIT_OK
        heartbeat = read_heartbeat(harness.data_dir / HEARTBEAT_FILE)
        assert heartbeat is not None and heartbeat["pid"] != process.pid  # the engine is the watchdog's child
        assert halt_level() == "NONE"

        code, out, _err = run("kill", "--reason", "drill")
        assert code == EXIT_OK and "engine confirmed" in out
        assert read_kill_file(kill_file) == (False, "drill")
        assert halt_level() == "EMERGENCY_HALT"

        code, _out, err = run("resume")  # the kill file is still there: the engine must refuse
        assert code == EXIT_ERROR and "refused (400)" in err
        assert halt_level() == "EMERGENCY_HALT"

        code, _out, _err = run("resume", "--remove-kill-file")
        if code != EXIT_OK:  # the engine's file watcher had not noticed yet: it does within a second
            wait_for("the resume to be accepted", lambda: run("resume")[0] == EXIT_OK, seconds=10.0)
        assert not kill_file.exists()
        wait_for("the halt to clear", lambda: halt_level() == "NONE", seconds=10.0)

        code, _out, _err = run("stop", "--reason", "test finished")
        assert code == EXIT_OK
        _stdout, stderr = process.communicate(timeout=30.0)
        assert process.returncode == EXIT_OK, stderr[-3000:]  # a clean stop: the watchdog does not restart
    finally:
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
            try:
                process.communicate(timeout=20.0)
            except subprocess.TimeoutExpired:
                process.kill()
                process.communicate()
    assert verify_journal(harness.data_dir / "journal") > 0
    code, out, _err = run("verify-journal")
    assert code == EXIT_OK and "hash chain intact" in out
