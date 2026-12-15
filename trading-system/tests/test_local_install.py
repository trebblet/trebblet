"""A computer of one's own: ``install.sh``, the ``./ts`` launcher and the offline kit builder.

Everything here runs anywhere and needs no network.  The installation as a whole - a kit
unpacked by an ordinary user, with the network removed - is a drill and not a unit test;
docs/deployment.md, section 12, says what it covered.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import json
import os
import shutil
import signal
import stat
import struct
import subprocess
import sys
import tarfile
import time
import types
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.helpers import base_config_dict
from tests.live_helpers import LiveHarness
from tests.ops_helpers import free_port

ROOT = Path(__file__).resolve().parent.parent
#: The shell that runs install.sh and ts here.  TRADESYS_TEST_SH names another one to try
#: them under: /bin/sh is dash on Debian and bash 3.2 in POSIX mode on macOS.
SH = os.environ.get("TRADESYS_TEST_SH", "sh")
posix_only = pytest.mark.skipif(
    os.name != "posix", reason="the installer and the launcher are POSIX programs"
)


def load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"script_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


# ===========================================================================
# ./ts
# ===========================================================================


@pytest.fixture
def ts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """The launcher as a module, with a folder of its own."""
    module = load_script("ts")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(module, "HOME", home)
    monkeypatch.setattr(module, "CONFIG", home / "config" / "system.yaml")
    monkeypatch.setattr(module, "ENV_FILE", home / ".env")
    monkeypatch.delenv("TRADESYS_API_TOKEN", raising=False)
    return module


def launcher(home: Path, *args: str, timeout: float = 180.0, **env: str) -> subprocess.CompletedProcess[str]:
    """Run ``./ts ARGS`` for the installation in ``home``, as the shell wrapper would."""
    environment = {k: v for k, v in os.environ.items() if k != "TRADESYS_API_TOKEN"}
    environment.update(TRADESYS_HOME=str(home), **env)
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "ts.py"), *args],
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def test_every_command_the_help_lists_exists(ts: Any) -> None:
    listed = [line.split()[0] for line in ts.USAGE.splitlines() if line.startswith("  ") and line[2] != " "]
    assert listed[:8] == ["start", "status", "kill", "resume", "stop", "check", "logs", "test"]
    for name in ("start", "status", "resume", "stop", "check", "logs", "test"):
        assert name in ts.COMMANDS
    assert "kill" in ts.TAKES_CONFIG  # passed through to tradesys, with this folder's configuration


def test_the_secrets_file_is_read_like_a_shell_would(ts: Any, tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "# a comment\n\nPLAIN=one\nexport EXPORTED=two\nQUOTED='three four'\nDOUBLE=\"five\"\n"
        "SPACED = six \nnot a setting\nEMPTY=\nWITH=equals=inside\n",
        encoding="utf-8",
    )
    assert ts.read_env_file(path) == {
        "PLAIN": "one",
        "EXPORTED": "two",
        "QUOTED": "three four",
        "DOUBLE": "five",
        "SPACED": "six",
        "EMPTY": "",
        "WITH": "equals=inside",
    }
    assert ts.read_env_file(tmp_path / "absent") == {}


def test_the_token_is_stored_for_its_owner_only_and_other_lines_are_kept(ts: Any, tmp_path: Path) -> None:
    path = tmp_path / ".env"
    ts.write_token(path, "TRADESYS_API_TOKEN", "a" * 40)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert ts.read_env_file(path) == {"TRADESYS_API_TOKEN": "a" * 40}
    path.write_text("OANDA_API_TOKEN=keep-me\nexport TRADESYS_API_TOKEN=old\n", encoding="utf-8")
    os.chmod(path, 0o644)
    ts.write_token(path, "TRADESYS_API_TOKEN", "b" * 40)
    assert ts.read_env_file(path) == {"OANDA_API_TOKEN": "keep-me", "TRADESYS_API_TOKEN": "b" * 40}
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert not list(tmp_path.glob("*.tmp"))


def test_a_token_is_made_once_and_then_reused(ts: Any) -> None:
    config = ts.load(ts.ensure_config())
    first = ts.environment(config)["TRADESYS_API_TOKEN"]
    assert len(first) >= 32
    assert stat.S_IMODE(ts.ENV_FILE.stat().st_mode) == 0o600
    assert ts.environment(config)["TRADESYS_API_TOKEN"] == first
    assert ts.ENV_FILE.read_text(encoding="utf-8").count("TRADESYS_API_TOKEN=") == 1


def test_a_token_set_in_the_shell_wins_and_nothing_is_stored(
    ts: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = ts.load(ts.ensure_config())
    monkeypatch.setenv("TRADESYS_API_TOKEN", "from-the-shell-0123456789")
    ts.ENV_FILE.write_text("TRADESYS_API_TOKEN=from-the-file-0123456789\nOTHER=x\n", encoding="utf-8")
    env = ts.environment(config)
    assert env["TRADESYS_API_TOKEN"] == "from-the-shell-0123456789"
    assert env["OTHER"] == "x"  # the file completes the shell's environment
    ts.ENV_FILE.unlink()
    assert ts.environment(config)["TRADESYS_API_TOKEN"] == "from-the-shell-0123456789"
    assert not ts.ENV_FILE.exists()


def test_a_token_too_short_to_be_one_is_replaced(ts: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    config = ts.load(ts.ensure_config())
    monkeypatch.setenv("TRADESYS_API_TOKEN", "short")
    ts.ENV_FILE.write_text("TRADESYS_API_TOKEN=also-short\n", encoding="utf-8")
    token = ts.environment(config)["TRADESYS_API_TOKEN"]
    assert len(token) >= 32
    assert ts.read_env_file(ts.ENV_FILE)["TRADESYS_API_TOKEN"] == token


def test_the_first_use_copies_the_example_configuration_and_its_calendar(ts: Any) -> None:
    path = ts.ensure_config()
    assert path.read_bytes() == (ROOT / "config" / "system.example.yaml").read_bytes()
    assert (path.parent / "calendar.example.yaml").exists()
    path.write_text(path.read_text(encoding="utf-8") + "\n# mine\n", encoding="utf-8")
    assert ts.ensure_config().read_text(encoding="utf-8").endswith("# mine\n")  # never overwritten


def test_a_configuration_that_is_not_valid_is_refused_with_the_reason(
    ts: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    path = ts.ensure_config()
    path.write_text("system: {name: 3}\nnonsense: true\n", encoding="utf-8")
    with pytest.raises(SystemExit) as refused:
        ts.load(path)
    assert refused.value.code == 78
    assert "is not a valid configuration" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("typed", "passed_on"),
    [
        (["backtest", "--out", "x"], ["backtest", "--out", "x", "-c", "CONFIG"]),
        (["kill", "--flatten"], ["kill", "--flatten", "-c", "CONFIG"]),
        (["verify-journal"], ["verify-journal", "-c", "CONFIG"]),
        (["verify-journal", "--dir", "elsewhere"], ["verify-journal", "--dir", "elsewhere"]),
        (["status", "-c", "other.yaml"], ["status", "-c", "other.yaml"]),
        (["status", "--config=other.yaml"], ["status", "--config=other.yaml"]),
        (["--help"], ["--help"]),
        (["--version"], ["--version"]),
    ],
)
def test_other_commands_go_to_tradesys_with_this_folders_configuration(
    ts: Any, monkeypatch: pytest.MonkeyPatch, typed: list[str], passed_on: list[str]
) -> None:
    calls: list[list[str]] = []

    def record(args: list[str], env: dict[str, str], **_kwargs: Any) -> Any:
        calls.append(list(args))
        assert len(env["TRADESYS_API_TOKEN"]) >= 16
        return types.SimpleNamespace(returncode=7)

    monkeypatch.setattr(ts, "tradesys", record)
    assert ts.passthrough(typed) == 7
    assert calls == [[str(ts.CONFIG) if arg == "CONFIG" else arg for arg in passed_on]]


def test_a_folder_that_was_moved_or_copied_is_told_to_install_again(
    ts: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ts.installation_problem() is None
    elsewhere = types.ModuleType("tradesys")
    elsewhere.__file__ = "/somewhere/else/tradesys-offline/src/tradesys/__init__.py"
    monkeypatch.setitem(sys.modules, "tradesys", elsewhere)
    assert "this folder is a copy" in ts.installation_problem()
    assert "/somewhere/else/tradesys-offline" in ts.installation_problem()
    installed = types.ModuleType("tradesys")
    installed.__file__ = "/opt/venv/lib/python3.13/site-packages/tradesys/__init__.py"
    monkeypatch.setitem(sys.modules, "tradesys", installed)
    assert ts.installation_problem() is None  # an ordinary, non-editable installation
    monkeypatch.setitem(sys.modules, "tradesys", None)
    assert "the folder was moved" in ts.installation_problem()
    assert ts.main(["status"]) == 1
    assert "install.sh" in capsys.readouterr().err


def test_awake_asks_macos_not_to_sleep_while_the_watchdog_lives(
    ts: Any, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started: list[list[str]] = []
    monkeypatch.setattr(ts.subprocess, "Popen", lambda argv, **_kwargs: started.append(list(argv)))
    monkeypatch.setattr(ts.sys, "platform", "linux")
    ts.keep_awake(4321)
    assert started == [] and "macOS only" in capsys.readouterr().out
    monkeypatch.setattr(ts.sys, "platform", "darwin")
    monkeypatch.setattr(ts.shutil, "which", lambda name: f"/usr/bin/{name}")
    ts.keep_awake(4321)
    assert started == [["/usr/bin/caffeinate", "-i", "-w", "4321"]]
    assert "will not go to sleep by itself" in capsys.readouterr().out

    def refuse(_argv: list[str], **_kwargs: Any) -> None:
        raise OSError("not permitted")

    monkeypatch.setattr(ts.subprocess, "Popen", refuse)
    ts.keep_awake(4321)  # must not take the start down with it
    assert "could not keep this Mac awake" in capsys.readouterr().out


def test_a_failed_step_of_the_self_check_says_what_went_wrong(
    ts: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    check = ts.Check()
    assert check.step("it works", lambda: None) is True
    assert check.step("it breaks", lambda: "exit status 70\nTraceback ...\nValueError: boom") is False

    def slow() -> None:
        raise subprocess.TimeoutExpired("tradesys", 600)

    assert check.step("it hangs", slow) is False
    assert (check.done, check.failed) == (3, ["it breaks", "it hangs"])
    out = capsys.readouterr().out
    assert "  ok    it works" in out
    assert "  FAIL  it breaks\n        exit status 70\n        Traceback ...\n        ValueError: boom" in out
    assert "  FAIL  it hangs\n        it did not finish in time" in out


def test_a_pid_that_is_not_tradesys_does_not_count_as_running(ts: Any, tmp_path: Path) -> None:
    assert ts.process_command(os.getpid()) is not None
    assert not ts.is_tradesys(1)  # alive, and something else
    assert ts.process_command(2**22 + 12345) is None
    (tmp_path / ts.PID_FILE).write_text("1\n", encoding="ascii")
    assert ts.watchdog_pid(tmp_path) is None  # a stale file whose number was given to another process
    (tmp_path / ts.PID_FILE).write_text("not a number\n", encoding="ascii")
    assert ts.watchdog_pid(tmp_path) is None
    assert ts.engine_pid(tmp_path) is None  # no heartbeat at all


@posix_only
def test_a_command_line_is_read_whole_where_ps_cuts_it_at_the_width_of_the_window(
    ts: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ps of macOS cuts a line at the width of the terminal window, and at 79 columns
    without one, unless ``-ww`` asks for all of it.  Cut, a long folder name would push the
    word that tells tradesys from other programs out of sight, and a running tradesys would
    count as stopped."""
    real = shutil.which("ps")
    if real is None:
        pytest.skip("no ps on this machine")
    tools = tmp_path / "like a mac"
    stub(
        tools,
        "ps",
        f"""for arg in "$@"; do
    if [ "$arg" = -ww ]; then exec '{real}' "$@"; fi
done
'{real}' "$@" | cut -c1-79
""",
    )
    monkeypatch.setenv("PATH", f"{tools}{os.pathsep}{os.environ['PATH']}")
    program = "import time; time.sleep(120)"
    sleeper = subprocess.Popen([sys.executable, "-c", program, "x" * 120, "tradesys", "the-end"])
    try:
        cut = subprocess.run(
            ["ps", "-p", str(sleeper.pid), "-o", "command="], capture_output=True, text=True, check=True
        ).stdout
        assert cut.strip() and "the-end" not in cut  # what the launcher would see without -ww
        command = ts.process_command(sleeper.pid)
        assert command is not None and command.endswith(" tradesys the-end")
        assert ts.is_tradesys(sleeper.pid)
    finally:
        sleeper.kill()
        sleeper.wait()


def stop_leftovers(home: Path) -> None:
    """Whatever a failed test left running from ``home`` must not outlive it."""
    for pid_file in home.rglob("watchdog.pid"):
        with contextlib.suppress(OSError, ValueError):
            os.kill(int(pid_file.read_text(encoding="ascii")), signal.SIGTERM)


@posix_only
def test_start_look_kill_resume_stop_with_the_real_programs(tmp_path: Path) -> None:
    """The whole life of a local installation, through the launcher, on a fast market."""
    home = tmp_path / "my tradesys"  # a folder name with a space, as on many personal computers
    port = free_port()

    def real_strategies(raw: dict[str, Any]) -> None:
        raw["strategies"] = base_config_dict()["strategies"]  # the scripted type only exists in tests
        raw["control_api"] = {"enabled": True, "port": port}

    (home / "config").mkdir(parents=True)
    harness = LiveHarness(home / "config", real_strategies)
    data_dir = harness.data_dir
    try:
        idle = launcher(home, "status")
        assert idle.returncode == 1 and "tradesys is not running" in idle.stdout
        assert launcher(home, "running").returncode == 1
        assert launcher(home, "stop").stdout.strip() == "tradesys is not running."

        started = launcher(home, "start")
        assert started.returncode == 0, started.stdout + started.stderr
        assert "tradesys is running in the background" in started.stdout
        assert "safe mode NONE" in started.stdout  # it ends with the status
        watchdog = int((data_dir / "watchdog.pid").read_text(encoding="ascii"))
        assert stat.S_IMODE((home / ".env").stat().st_mode) == 0o600
        assert (data_dir / "logs" / "watchdog.out").exists()

        again = launcher(home, "start")
        assert again.returncode == 0 and f"already running (process {watchdog})" in again.stdout
        assert launcher(home, "running").returncode == 0
        assert launcher(home, "health").returncode == 0  # passed through, configuration added

        killed = launcher(home, "kill", "--reason", "drill")
        assert killed.returncode == 0 and "engine confirmed" in killed.stdout
        assert "EMERGENCY_HALT" in launcher(home, "status").stdout

        resumed = launcher(home, "resume")
        assert resumed.returncode == 0, resumed.stdout + resumed.stderr
        assert "The emergency stop is lifted" in resumed.stdout
        assert not (data_dir / "KILL").exists()
        deadline = time.monotonic() + 15.0
        while "EMERGENCY_HALT" in launcher(home, "status").stdout:
            assert time.monotonic() < deadline, "the halt did not clear"
            time.sleep(0.2)

        assert launcher(home, "logs", "5").returncode == 0

        stopped = launcher(home, "stop")
        assert stopped.returncode == 0 and "tradesys has stopped." in stopped.stdout
        assert not (data_dir / "watchdog.pid").exists()
        assert launcher(home, "running").returncode == 1
        # Gone, or at most a finished process that its new parent has not collected yet.
        assert load_script("ts").process_command(watchdog) is None
        verified = launcher(home, "verify-journal")
        assert verified.returncode == 0 and "hash chain intact" in verified.stdout
    finally:
        stop_leftovers(home)


@posix_only
def test_start_reports_an_engine_that_does_not_come_up(tmp_path: Path) -> None:
    """A configuration the engine refuses: no process is left behind, and its own words are shown."""
    home = tmp_path / "home"

    def unusable(raw: dict[str, Any]) -> None:
        raw["strategies"] = base_config_dict()["strategies"]
        raw["control_api"] = {"enabled": True, "port": free_port()}
        raw["alerts"] = {
            "sinks": [{"type": "telegram", "bot_token_env": "NO_TOKEN", "chat_id_env": "NO_CHAT"}]
        }

    (home / "config").mkdir(parents=True)
    harness = LiveHarness(home / "config", unusable)
    try:
        started = launcher(home, "start")
        assert started.returncode == 1, started.stdout
        assert "tradesys did not start (exit status 78)" in started.stderr
        assert "environment variable NO_TOKEN (Telegram bot token) is not set" in started.stderr
        assert not (harness.data_dir / "watchdog.pid").exists()
        assert launcher(home, "running").returncode == 1

        # A data folder that cannot be one: said in a sentence, not in a traceback.
        shutil.rmtree(harness.data_dir)
        harness.data_dir.write_text("a file where the folder should be", encoding="utf-8")
        blocked = launcher(home, "start")
        assert blocked.returncode == 1
        assert "tradesys cannot use its data folder" in blocked.stderr and "Traceback" not in blocked.stderr
    finally:
        stop_leftovers(home)


@posix_only
def test_the_self_check_passes_and_leaves_nothing_behind(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    link = tmp_path / "link to scratch"  # as on macOS, where the temporary folder is behind a link
    link.symlink_to(scratch)
    checked = launcher(home, "check", TMPDIR=str(link))
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert "All 11 checks passed: tradesys works on this computer." in checked.stdout
    assert checked.stdout.count("  ok    ") == 11 and "FAIL" not in checked.stdout
    assert list(scratch.iterdir()) == []  # its own folder is gone again
    # Of the installation's own files only the configuration was made: no state, no journal.
    assert sorted(p.name for p in home.iterdir()) == [".env", "config"]


# ===========================================================================
# install.sh
# ===========================================================================


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    """A folder that looks like the project to install.sh, and holds nothing that could be installed."""
    project = tmp_path / "tradesys-offline"
    (project / "scripts").mkdir(parents=True)
    (project / "wheelhouse").mkdir()
    for name in ("install.sh", "ts"):
        shutil.copy(ROOT / name, project / name)
    (project / "pyproject.toml").write_text("[project]\nname = 'tradesys'\n", encoding="utf-8")
    (project / "scripts" / "ts.py").write_text("raise SystemExit(1)\n", encoding="utf-8")
    return project


def install(project: Path, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    environment = {"PATH": "/usr/bin:/bin", "HOME": str(project.parent), **env}
    return subprocess.run(
        [SH, str(project / "install.sh"), *args],
        env=environment,
        cwd=project.parent,  # as when the file is dragged into a terminal that is somewhere else
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@posix_only
def test_the_installer_explains_itself_and_refuses_what_it_does_not_know(folder: Path) -> None:
    helped = install(folder, "--help")
    assert helped.returncode == 0 and helped.stdout.startswith("usage: sh install.sh [--no-check]")
    unknown = install(folder, "--force")
    assert unknown.returncode == 2 and "unknown option: --force" in unknown.stderr
    assert not (folder / ".venv").exists() and not (folder / "install.log").exists()


@posix_only
def test_the_installer_only_works_inside_its_project(tmp_path: Path) -> None:
    alone = tmp_path / "Downloads"
    alone.mkdir()
    shutil.copy(ROOT / "install.sh", alone / "install.sh")
    done = subprocess.run([SH, str(alone / "install.sh")], capture_output=True, text=True, check=False)
    assert done.returncode == 1
    assert "has to stay inside the tradesys folder it came with" in done.stderr
    assert sorted(p.name for p in alone.iterdir()) == ["install.sh"]


@posix_only
def test_a_kit_for_another_kind_of_computer_is_refused_before_anything_is_made(folder: Path) -> None:
    (folder / "wheelhouse" / "PLATFORM").write_text("Plan9 mips\n", encoding="ascii")
    done = install(folder)
    assert done.returncode == 1
    assert "built for another kind of computer" in done.stderr
    assert "built for:     Plan9 mips" in done.stderr
    assert f"this computer: {os.uname().sysname}" in done.stderr
    assert not (folder / ".venv").exists() and not (folder / ".python").exists()


@posix_only
def test_without_a_usable_python_the_installer_says_where_to_get_one(folder: Path, tmp_path: Path) -> None:
    (folder / "wheelhouse" / "PYTHONS").write_text("2.6\n", encoding="ascii")  # nobody has this one
    done = install(folder)
    assert done.returncode == 1
    assert "No Python that tradesys can use was found" in done.stderr
    assert "one of these versions: 2.6" in done.stderr
    assert "python.org/downloads" in done.stderr
    assert not (folder / ".venv").exists()

    too_old = tmp_path / "python-from-the-past"
    too_old.write_text("#!/bin/sh\necho 3.9\n", encoding="utf-8")
    too_old.chmod(0o755)
    (folder / "wheelhouse" / "PYTHONS").write_text("3.13 3.12\n", encoding="ascii")
    chosen = install(folder, TRADESYS_PYTHON=str(too_old))
    assert chosen.returncode == 1
    assert f"TRADESYS_PYTHON={too_old} cannot be used" in chosen.stderr
    assert "one of these versions: 3.13 3.12" in chosen.stderr
    assert not (folder / ".venv").exists()


@posix_only
def test_a_damaged_copy_of_python_in_the_kit_is_not_unpacked(folder: Path) -> None:
    if shutil.which("shasum") is None and shutil.which("sha256sum") is None:
        pytest.skip("no checksum tool on this machine")
    runtime = folder / "wheelhouse" / "python"
    runtime.mkdir()
    (runtime / "cpython-3.13.14-test.tar.gz").write_bytes(b"this is not the archive that was published")
    (runtime / "SHA256").write_text("0" * 64 + "\n", encoding="ascii")
    done = install(folder)
    assert done.returncode == 1
    assert "This package is damaged" in done.stderr and "Download the package again" in done.stderr
    assert not (folder / ".python").exists() and not (folder / ".venv").exists()


def kit_python(folder: Path, program: str) -> Path:
    """Give the folder's kit its own "Python": an archive laid out like the real one, whose
    interpreter is a shell script."""
    runtime = folder / "wheelhouse" / "python"
    runtime.mkdir()
    archive = runtime / "cpython-3.13.14-test.tar.gz"
    content = program.encode()
    with tarfile.open(archive, "w:gz") as packed:
        member = tarfile.TarInfo("python/bin/python3")
        member.size, member.mode = len(content), 0o755
        packed.addfile(member, io.BytesIO(content))
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    (runtime / "SHA256").write_text(digest + "\n", encoding="ascii")
    return archive


def stub(folder: Path, name: str, script: str) -> Path:
    folder.mkdir(exist_ok=True)
    program = folder / name
    program.write_text("#!/bin/sh\n" + script, encoding="utf-8")
    program.chmod(0o755)
    return program


@posix_only
def test_the_python_of_a_kit_reaches_tar_through_a_pipe_and_is_then_used(
    folder: Path, tmp_path: Path
) -> None:
    """The tar of macOS passes the "downloaded" mark of an archive on to every file it unpacks
    from it, and macOS refuses to run a marked program that Apple has not checked.  A tar that
    is handed its input through a pipe has no file to take the mark from."""
    real_tar = shutil.which("tar", path="/usr/bin:/bin")
    assert real_tar is not None
    archive = kit_python(
        folder,
        '#!/bin/sh\nif [ "$1" = -c ]; then echo 3.13; exit 0; fi\necho "this one cannot make environments" >&2\nexit 1\n',
    )
    asked = tmp_path / "what-tar-was-asked"
    tools = tmp_path / "tools"
    stub(
        tools,
        "tar",
        f'{{ printf "%s\\n" "$*"; if [ -p /dev/stdin ]; then echo "input: a pipe"; fi; }} >>"{asked}"\n'
        f'exec "{real_tar}" "$@"\n',
    )

    done = install(folder, PATH=f"{tools}:/usr/bin:/bin")

    arguments, source = asked.read_text(encoding="utf-8").splitlines()
    assert arguments == f"-xf - -C {folder}/.python.new"
    assert source == "input: a pipe"
    assert archive.name not in arguments
    # ... and what came out of it is the Python the installer goes on with
    unpacked = folder / ".python" / "python" / "bin" / "python3"
    assert unpacked.is_file() and os.access(unpacked, os.X_OK)
    assert not (folder / ".python.new").exists()
    assert "Unpacking the Python that comes with this package" in done.stdout
    assert "Setting up tradesys with Python 3.13" in done.stdout
    assert done.returncode == 1
    assert f"Could not create the Python environment with {unpacked}" in done.stderr
    assert "this one cannot make environments" in done.stderr  # the end of the log is shown


@posix_only
def test_a_python_from_the_kit_that_cannot_be_used_makes_way_for_an_installed_one(folder: Path) -> None:
    (folder / "wheelhouse" / "PYTHONS").write_text("2.6\n", encoding="ascii")  # nobody has this one
    runtime = folder / "wheelhouse" / "python"
    runtime.mkdir()
    (runtime / "cpython-3.13.14-test.tar.gz").write_bytes(b"not an archive at all")

    broken = install(folder)
    assert broken.returncode == 1
    assert "It could not be unpacked (install.log says why)." in broken.stdout
    assert "Looking for a Python that is already installed" in broken.stdout
    assert "No Python that tradesys can use was found" in broken.stderr
    assert not (folder / ".python").exists() and not (folder / ".python.new").exists()
    log = (folder / "install.log").read_text(encoding="utf-8")
    assert "gzip" in log  # what the tool said
    assert os.uname().sysname in log  # and what kind of computer this is

    shutil.rmtree(runtime)
    kit_python(folder, '#!/bin/sh\necho "made for another computer" >&2\nexit 126\n')
    foreign = install(folder)
    assert foreign.returncode == 1
    assert "It does not run on this computer (install.log says why)." in foreign.stdout
    assert "No Python that tradesys can use was found" in foreign.stderr
    assert "made for another computer" in (folder / "install.log").read_text(encoding="utf-8")


@posix_only
def test_without_a_checksum_tool_the_unpacking_is_the_check(folder: Path, tmp_path: Path) -> None:
    (folder / "wheelhouse" / "PYTHONS").write_text("2.6\n", encoding="ascii")
    runtime = folder / "wheelhouse" / "python"
    runtime.mkdir()
    (runtime / "cpython-3.13.14-test.tar.gz").write_bytes(b"not an archive at all")
    (runtime / "SHA256").write_text("0" * 64 + "\n", encoding="ascii")
    tools = tmp_path / "tools"
    for name in ("shasum", "sha256sum"):
        stub(tools, name, 'echo "$0: not on this computer" >&2\nexit 127\n')
    done = install(folder, PATH=f"{tools}:/usr/bin:/bin")
    assert "This package is damaged" not in done.stderr
    assert "It could not be unpacked (install.log says why)." in done.stdout
    assert done.returncode == 1 and not (folder / ".python").exists()


@posix_only
def test_a_folder_in_a_synchronised_location_gets_a_warning(tmp_path: Path) -> None:
    synced = tmp_path / "Dropbox" / "tradesys-offline"
    (synced / "scripts").mkdir(parents=True)
    (synced / "wheelhouse").mkdir()
    shutil.copy(ROOT / "install.sh", synced / "install.sh")
    (synced / "pyproject.toml").write_text("", encoding="utf-8")
    (synced / "scripts" / "ts.py").write_text("", encoding="utf-8")
    (synced / "wheelhouse" / "PYTHONS").write_text("2.6\n", encoding="ascii")
    done = install(synced)
    assert "inside a synchronised location" in done.stdout
    assert "Move it out of there before you start tradesys" in done.stdout


@posix_only
def test_on_a_mac_the_desktop_and_documents_folders_get_a_note_about_icloud(tmp_path: Path) -> None:
    home = tmp_path / "Users" / "someone"
    tools = tmp_path / "tools"
    # this machine, answering as a Mac with an Apple chip would
    stub(
        tools,
        "uname",
        'case "$1" in -s) echo Darwin ;; -m) echo arm64 ;; *) echo "Darwin test arm64" ;; esac\n',
    )
    seen = {}
    for place in ("Documents", "Desktop", "tradesys"):
        project = home / place / "tradesys-offline"
        (project / "scripts").mkdir(parents=True)
        (project / "wheelhouse").mkdir()
        shutil.copy(ROOT / "install.sh", project / "install.sh")
        (project / "pyproject.toml").write_text("", encoding="utf-8")
        (project / "scripts" / "ts.py").write_text("", encoding="utf-8")
        (project / "wheelhouse" / "PYTHONS").write_text("2.6\n", encoding="ascii")
        seen[place] = install(project, HOME=str(home), PATH=f"{tools}:/usr/bin:/bin").stdout
    for place in ("Documents", "Desktop"):
        assert "the Desktop and Documents folders are kept in iCloud" in seen[place]
        assert "move this folder to your home folder" in seen[place]
    assert "iCloud" not in seen["tradesys"]
    # ... and it is a note for a Mac only
    elsewhere = install(home / "Documents" / "tradesys-offline", HOME=str(home))
    assert "iCloud" not in elsewhere.stdout


@posix_only
def test_the_wrapper_points_at_the_installer_until_the_folder_is_installed(folder: Path) -> None:
    wrapper = [str(folder / "ts")] if SH == "sh" else [SH, str(folder / "ts")]
    done = subprocess.run([*wrapper, "status"], capture_output=True, text=True, check=False)
    assert done.returncode == 1
    assert "not installed in this folder yet" in done.stderr
    assert f'sh "{folder}/install.sh"' in done.stderr


@posix_only
@pytest.mark.parametrize("name", ["install.sh", "ts"])
def test_the_shell_scripts_are_plain_posix_sh(name: str) -> None:
    """They run under whatever /bin/sh is: dash on Debian, bash 3.2 in POSIX mode on macOS."""
    text = (ROOT / name).read_text(encoding="utf-8")
    assert text.startswith("#!/bin/sh\n")
    for bashism in ("[[", "local ", "function ", "echo -e", "source ", "<<<", "&>", "$'"):
        assert bashism not in text, f"{name} uses {bashism!r}, which plain sh does not have"
    assert os.access(ROOT / name, os.X_OK)
    for shell in ("sh", "dash", "bash"):
        if shutil.which(shell):
            checked = subprocess.run(
                [shell, "-n", str(ROOT / name)], capture_output=True, text=True, check=False
            )
            assert checked.returncode == 0, checked.stderr


# ===========================================================================
# the offline kit
# ===========================================================================


@pytest.fixture(scope="module")
def kit() -> Any:
    return load_script("make_offline_kit")


def wheel(folder: Path, filename: str, *requires: str, requires_python: str | None = None) -> Path:
    """A wheel that is only its metadata: enough for everything that is decided before installing."""
    name, version = filename.split("-")[:2]
    lines = ["Metadata-Version: 2.1", f"Name: {name}", f"Version: {version}"]
    if requires_python:
        lines.append(f"Requires-Python: {requires_python}")
    lines += [f"Requires-Dist: {requirement}" for requirement in requires]
    path = folder / filename
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(f"{name}-{version}.dist-info/METADATA", "\n".join(lines) + "\n")
    return path


MAC = "macosx_11_0_arm64"


@pytest.fixture
def shelf(tmp_path: Path) -> Path:
    """app needs core (compiled) and, on a Mac only, macbits; on Windows only, winbits (not here)."""
    folder = tmp_path / "wheelhouse"
    folder.mkdir()
    wheel(
        folder,
        "app-1.0-py3-none-any.whl",
        "core>=2",
        'macbits; sys_platform == "darwin"',
        'winbits; sys_platform == "win32"',
        'speedups>=1; extra == "fast"',
    )
    wheel(folder, f"core-2.1-cp313-cp313-{MAC}.whl")
    wheel(folder, "core-2.1-cp313-cp313-manylinux_2_17_x86_64.manylinux2014_x86_64.whl")
    wheel(folder, "macbits-0.3-py3-none-any.whl")
    return folder


def missing(
    kit: Any, shelf: Path, *requirements: str, target: str = "macos-arm64", python: str = "3.13"
) -> str:
    return "\n".join(kit.missing_for(kit.read_wheels(shelf), requirements, kit.TARGETS[target], python))


def test_a_complete_wheel_set_is_recognised_for_each_target(kit: Any, shelf: Path) -> None:
    assert missing(kit, shelf, "app") == ""
    (shelf / "macbits-0.3-py3-none-any.whl").unlink()
    assert missing(kit, shelf, "app", target="linux-x86_64") == ""  # Linux never needed it


def test_a_dependency_only_the_target_needs_is_missed_when_it_is_not_there(kit: Any, shelf: Path) -> None:
    """pip evaluates such markers for the machine it runs on: building a Mac kit on Linux hides this."""
    (shelf / "macbits-0.3-py3-none-any.whl").unlink()
    problem = missing(kit, shelf, "app")
    assert "nothing meets 'macbits'" in problem
    assert "wanted by app-1.0-py3-none-any.whl" in problem
    assert "no wheel of it at all" in problem
    assert "winbits" not in problem


def test_a_wheel_for_another_platform_or_python_does_not_count(kit: Any, shelf: Path) -> None:
    (shelf / f"core-2.1-cp313-cp313-{MAC}.whl").unlink()
    problem = missing(kit, shelf, "app")
    assert "nothing meets 'core>=2'" in problem and "manylinux2014_x86_64.whl" in problem
    wheel(shelf, f"core-2.1-cp312-cp312-{MAC}.whl")
    assert "nothing meets 'core>=2'" in missing(kit, shelf, "app")
    assert missing(kit, shelf, "app", python="3.12") == ""
    wheel(shelf, "core-2.2-cp313-cp313-macosx_14_0_arm64.whl")  # needs a newer macOS than the kit promises
    assert "nothing meets 'core>=2'" in missing(kit, shelf, "app")
    wheel(shelf, "core-2.3-cp313-cp313-macosx_11_0_x86_64.whl")  # an Intel Mac's
    assert "nothing meets 'core>=2'" in missing(kit, shelf, "app")
    wheel(shelf, f"core-2.4-cp311-abi3-{MAC}.whl")  # the stable ABI serves every later Python
    assert missing(kit, shelf, "app") == ""


def test_versions_python_requirements_and_pins_are_honoured(kit: Any, shelf: Path) -> None:
    assert "nothing meets 'app>=2'" in missing(kit, shelf, "app>=2")
    wheel(shelf, "macbits-0.3-py3-none-any.whl", requires_python=">=3.14")
    assert "nothing meets 'macbits'" in missing(kit, shelf, "app")
    assert missing(kit, shelf, "app", python="3.14").count("nothing meets") == 1  # core has no 3.14 wheel
    wheels = kit.read_wheels(shelf)
    pinned = kit.missing_for(
        wheels, ["app"], kit.TARGETS["linux-x86_64"], "3.13", {"core": kit.SpecifierSet("==2.0")}
    )
    assert len(pinned) == 1 and "nothing meets 'core>=2'" in pinned[0]


def test_an_extra_pulls_in_its_own_requirements_and_only_when_asked_for(kit: Any, shelf: Path) -> None:
    assert missing(kit, shelf, "app") == ""
    problem = missing(kit, shelf, "app[fast]")
    assert "nothing meets 'speedups>=1'" in problem
    wheel(shelf, "speedups-1.5-py3-none-any.whl", "core")
    assert missing(kit, shelf, "app[fast]") == ""


def test_the_constraints_file_is_read_as_pins(kit: Any, tmp_path: Path) -> None:
    lock = tmp_path / "requirements.lock"
    lock.write_text(
        "# generated\n--hash-mode x\naiohttp==3.14.5\nPyYAML==6.0.4  # yaml\n\n", encoding="utf-8"
    )
    pins = kit.read_constraints(lock)
    assert sorted(pins) == ["aiohttp", "pyyaml"]
    assert pins["pyyaml"].contains("6.0.4") and not pins["pyyaml"].contains("6.0.3")
    real = kit.read_constraints(ROOT / "requirements.lock")
    assert {"aiohttp", "pydantic", "pydantic-core", "pyyaml", "tzdata"} <= set(real)


def test_what_each_target_accepts(kit: Any) -> None:
    mac = {str(tag) for tag in kit.accepted_tags(kit.TARGETS["macos-arm64"], "3.13")}
    assert {
        f"cp313-cp313-{MAC}",
        "py3-none-any",
        f"cp39-abi3-{MAC}",
        "cp313-cp313-macosx_10_9_universal2",
    } <= mac
    assert not {"cp313-cp313-macosx_12_0_arm64", "cp313-cp313-macosx_11_0_x86_64", f"cp312-cp312-{MAC}"} & mac
    linux = {str(tag) for tag in kit.accepted_tags(kit.TARGETS["linux-x86_64"], "3.12")}
    assert {"cp312-cp312-manylinux2014_x86_64", "cp312-cp312-manylinux_2_28_x86_64", "py3-none-any"} <= linux
    assert not {"cp312-cp312-manylinux_2_34_x86_64", "cp312-cp312-musllinux_1_2_x86_64"} & linux
    for target in kit.TARGETS.values():
        assert target.uname.split()[0] == target.platform_system
        name, digest = target.runtime
        assert name.startswith(f"cpython-{kit.RUNTIME_PYTHON}+{kit.RUNTIME_RELEASE}-")
        assert name.endswith("-install_only_stripped.tar.gz")
        assert len(digest) == 64 and set(digest) <= set("0123456789abcdef")


def test_the_kit_installs_what_the_project_declares(kit: Any) -> None:
    project = kit.read_project(ROOT)
    names = {kit.canonicalize_name(kit.Requirement(r).name) for r in project.requires}
    assert names == {"pydantic", "pyyaml", "aiohttp", "tzdata", "pytest", "pytest-asyncio"}
    assert {kit.Requirement(r).name for r in project.build_requires} == {"hatchling", "editables"}
    # install.sh names the test runner itself; the two lists must not drift apart.
    installer = (ROOT / "install.sh").read_text(encoding="utf-8")
    assert installer.count('-e "$here" pytest pytest-asyncio') == 2


def test_only_the_projects_own_files_go_into_a_kit(kit: Any, tmp_path: Path) -> None:
    tracked = {path.as_posix() for path in kit.project_files(ROOT)}
    assert {"install.sh", "ts", "scripts/ts.py", "scripts/make_offline_kit.py", "pyproject.toml"} <= tracked
    assert {"requirements.lock", "config/system.example.yaml", "src/tradesys/__init__.py"} <= tracked
    assert not [name for name in tracked if name.startswith((".venv/", "var/", "wheelhouse/", "dist/"))]
    assert "config/system.yaml" not in tracked and ".env" not in tracked

    # Outside a git checkout (a kit that is itself the source of the next one): what is there, minus
    # everything an installation makes.
    copy = tmp_path / "unpacked"
    for name in ("src/pkg/__init__.py", "config/system.example.yaml", "config/system.yaml", "ts", ".env"):
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        (copy / name).write_text("x", encoding="utf-8")
    for name in (".venv/bin/python", ".python/python/bin/python3", "var/state.sqlite", "wheelhouse/a.whl"):
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        (copy / name).write_text("x", encoding="utf-8")
    for name in ("install.log", "KIT.json", "START-HERE.txt", "src/pkg/__pycache__/m.pyc"):
        (copy / name).parent.mkdir(parents=True, exist_ok=True)
        (copy / name).write_text("x", encoding="utf-8")
    found = {path.as_posix() for path in kit.project_files(copy)}
    assert found == {"src/pkg/__init__.py", "config/system.example.yaml", "ts"}


ARM64, X86_64 = 0x0100000C, 0x01000007


def macho(cpu: int = ARM64, oldest: tuple[int, int] = (11, 0), signed: bool = True) -> bytes:
    """The beginning of a macOS program: its header and the two load commands that matter here."""
    commands = [struct.pack("<IIIIII", 0x32, 24, 1, oldest[0] << 16 | oldest[1] << 8, 0, 0)]
    if signed:
        commands.append(struct.pack("<IIII", 0x1D, 16, 0, 0))
    body = b"".join(commands)
    return struct.pack("<IiiIIIII", 0xFEEDFACF, cpu, 0, 2, len(commands), len(body), 0, 0) + body


def fat(*builds: tuple[int, bytes]) -> bytes:
    """A universal file: several builds, one per chip."""
    header = struct.pack(">II", 0xCAFEBABE, len(builds))
    offset = len(header) + 20 * len(builds)
    table, payload = b"", b""
    for cpu, build in builds:
        table += struct.pack(">iiIII", cpu, 0, offset + len(payload), len(build), 0)
        payload += build
    return header + table + payload


def python_archive(path: Path, program: bytes) -> Path:
    with tarfile.open(path, "w:gz") as archive:
        for name, content in (("python/bin/python3.13", program), ("python/lib/os.py", b"# text")):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return path


def test_a_mac_binary_is_judged_by_chip_signature_and_the_macos_it_needs(kit: Any) -> None:
    def problem(data: bytes) -> str | None:
        return kit.macho_problem(data, ARM64, (11, 0))

    assert problem(macho()) is None
    assert problem(macho(oldest=(10, 13))) is None
    assert problem(macho(cpu=X86_64)) == "is built for another chip"
    assert problem(macho(oldest=(12, 3))) == "needs macOS 12.3 or newer"
    assert problem(macho(signed=False)) == "is not signed, and an Apple chip runs nothing that is not"
    assert problem(b"PK\x03\x04 a zip") is None and problem(b"") is None  # not a program at all
    assert problem(fat((X86_64, macho(cpu=X86_64)), (ARM64, macho()))) is None
    assert problem(fat((X86_64, macho(cpu=X86_64)))) == "has no build for this chip"
    assert (
        problem(fat((X86_64, macho(cpu=X86_64)), (ARM64, macho(oldest=(14, 0)))))
        == "needs macOS 14.0 or newer"
    )


def test_every_binary_of_a_mac_kit_is_looked_at_wherever_it_is(kit: Any, tmp_path: Path) -> None:
    good = tmp_path / f"good-1.0-cp313-cp313-{MAC}.whl"
    bad = tmp_path / f"bad-1.0-cp313-cp313-{MAC}.whl"
    with zipfile.ZipFile(good, "w") as archive:
        archive.writestr("good/_speed.cpython-313-darwin.so", macho())
        archive.writestr("good/__init__.py", "")
    with zipfile.ZipFile(bad, "w") as archive:
        archive.writestr("bad/_speed.cpython-313-darwin.so", macho(cpu=X86_64))
        archive.writestr("bad/.dylibs/libextra.dylib", macho(oldest=(13, 0)))
    wheels = kit.read_wheels(tmp_path)
    runtime = python_archive(tmp_path / "python.tar.gz", macho(signed=False))
    mac, linux = kit.TARGETS["macos-arm64"], kit.TARGETS["linux-x86_64"]
    count, problems = kit.binary_problems(mac, wheels, runtime)
    assert count == 4
    assert problems == [
        f"bad-1.0-cp313-cp313-{MAC}.whl: bad/_speed.cpython-313-darwin.so is built for another chip",
        f"bad-1.0-cp313-cp313-{MAC}.whl: bad/.dylibs/libextra.dylib needs macOS 13.0 or newer",
        "python.tar.gz: python/bin/python3.13 is not signed, and an Apple chip runs nothing that is not",
    ]
    assert kit.binary_problems(mac, [w for w in wheels if w.name == "good"], None) == (1, [])
    assert kit.binary_problems(linux, wheels, runtime) == (0, [])  # only a Mac kit holds such files


@pytest.fixture
def source(tmp_path: Path) -> Path:
    """A project small enough to build a kit from in a test."""
    root = tmp_path / "source"
    (root / "src" / "app").mkdir(parents=True)
    (root / "src" / "app" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pyproject.toml").write_text(
        '[project]\nname = "app-project"\nversion = "9.9"\ndependencies = ["app"]\n'
        '[project.optional-dependencies]\ndev = ["pytest>=8", "ruff"]\n'
        '[build-system]\nrequires = ["hatchling>=1.21"]\n',
        encoding="utf-8",
    )
    (root / "requirements.lock").write_text("core==2.1\n", encoding="utf-8")
    for name in ("ts", "install.sh"):
        (root / name).write_text("#!/bin/sh\n", encoding="utf-8")
        (root / name).chmod(0o644)  # the kit makes them executable whatever the checkout says
    return root


def offline(kit: Any, monkeypatch: pytest.MonkeyPatch, shelf: Path) -> Callable[[], list[str]]:
    """Replace the three things that use the network or pip; returns what pip was asked to download."""
    asked: list[str] = []

    def download(
        _pip: Any, _target: Any, python: str, requirements: Any, _constraints: Path, dest: Path
    ) -> None:
        asked.extend(f"{python}: {requirement}" for requirement in requirements)
        for path in shelf.glob("*.whl"):
            shutil.copy(path, dest / path.name)

    def runtime(target: Any, dest: Path, _cache: Path | None) -> Path:
        dest.mkdir(parents=True, exist_ok=True)
        return python_archive(dest / target.runtime[0], macho())

    monkeypatch.setattr(kit, "download_wheels", download)
    monkeypatch.setattr(kit, "fetch_runtime", runtime)
    monkeypatch.setattr(kit, "pip_command", lambda _scratch: ["pip"])
    monkeypatch.setattr(kit, "pip_dry_run", lambda *_args: None)
    return lambda: asked


def test_a_kit_holds_the_project_its_wheels_a_python_and_what_the_installer_reads(
    kit: Any, monkeypatch: pytest.MonkeyPatch, shelf: Path, source: Path, tmp_path: Path
) -> None:
    for name in (
        "pytest-8.4-py3-none-any.whl",
        "hatchling-1.33-py3-none-any.whl",
        "editables-0.6-py3-none-any.whl",
    ):
        wheel(shelf, name)
    asked = offline(kit, monkeypatch, shelf)
    out = tmp_path / "out" / "kit.zip"
    target = kit.TARGETS["macos-arm64"]
    manifest = kit.build(target, ["3.13"], out, root=source)

    assert asked() == [f"3.13: {r}" for r in ("app", "pytest>=8", "hatchling>=1.21", "editables", "pip")]
    assert manifest["zip_bytes"] == out.stat().st_size and manifest["zip_sha256"] == kit.sha256(out)
    with zipfile.ZipFile(out) as archive:
        names = set(archive.namelist())
        top = "tradesys-offline/"
        assert all(name.startswith(top) for name in names)
        assert {top + n for n in ("ts", "install.sh", "pyproject.toml", "src/app/__init__.py")} <= names
        assert {
            top + n for n in ("START-HERE.txt", "KIT.json", "wheelhouse/PLATFORM", "wheelhouse/PYTHONS")
        } <= names
        assert archive.read(top + "wheelhouse/PLATFORM") == b"Darwin arm64\n"
        assert archive.read(top + "wheelhouse/PYTHONS") == b"3.13\n"
        assert archive.read(top + "wheelhouse/python/SHA256").decode().strip() == target.runtime[1]
        assert top + "wheelhouse/python/" + target.runtime[0] in names
        assert top + f"wheelhouse/core-2.1-cp313-cp313-{MAC}.whl" in names
        for name in ("ts", "install.sh"):
            assert stat.S_IMODE(archive.getinfo(top + name).external_attr >> 16) == 0o755
        assert (
            archive.getinfo(top + "wheelhouse/app-1.0-py3-none-any.whl").compress_type == zipfile.ZIP_STORED
        )
        assert archive.getinfo(top + "pyproject.toml").compress_type == zipfile.ZIP_DEFLATED
        recorded = json.loads(archive.read(top + "KIT.json"))
        words = archive.read(top + "START-HERE.txt").decode("utf-8")
    assert recorded["target"] == "macos-arm64" and recorded["pythons"] == ["3.13"]
    assert recorded["name"] == "app-project" and recorded["version"] == "9.9"
    assert (
        recorded["runtime"]["sha256"] == target.runtime[1]
        and recorded["runtime"]["python"] == kit.RUNTIME_PYTHON
    )
    assert "app-1.0-py3-none-any.whl" in recorded["wheels"]
    assert "offline package for a Mac with an Apple chip" in words
    assert f"including its own\nPython ({kit.RUNTIME_PYTHON})" in words
    assert "It has NOT been run on a Mac" in words and "sh  and a space" in words
    # where its Python comes from, that Apple has not checked it, and the way around it
    assert f"python-build-standalone build of CPython\n   {kit.RUNTIME_PYTHON}, unchanged" in words
    assert 'Apple has not checked ("notarised") it' in words
    assert "a Python 3.13 that you installed\n   yourself from python.org" in words
    assert "delete the folder wheelhouse/python before step 3" in words
    assert "simulated market with simulated money" in words and "no broker" in words
    for command in (
        "./ts start",
        "./ts status",
        "./ts kill",
        "./ts resume",
        "./ts stop",
        "./ts start --awake",
    ):
        assert command in words


def test_no_kit_is_written_when_it_would_not_install_on_its_target(
    kit: Any, monkeypatch: pytest.MonkeyPatch, shelf: Path, source: Path, tmp_path: Path
) -> None:
    offline(kit, monkeypatch, shelf)  # the shelf lacks pytest, hatchling and editables
    out = tmp_path / "kit.zip"
    with pytest.raises(kit.KitError) as refused:
        kit.build(kit.TARGETS["macos-arm64"], ["3.13"], out, root=source)
    text = str(refused.value)
    assert "the kit would not install on its target" in text
    for name in ("pytest>=8", "hatchling>=1.21", "editables"):
        assert f"nothing meets '{name}'" in text
    assert not out.exists() and not list(tmp_path.glob("*.part"))


def test_a_kit_without_python_says_which_one_the_computer_needs(
    kit: Any, monkeypatch: pytest.MonkeyPatch, shelf: Path, source: Path, tmp_path: Path
) -> None:
    for name in (
        "pytest-8.4-py3-none-any.whl",
        "hatchling-1.33-py3-none-any.whl",
        "editables-0.6-py3-none-any.whl",
    ):
        wheel(shelf, name)
    wheel(shelf, f"core-2.1-cp312-cp312-{MAC}.whl")
    offline(kit, monkeypatch, shelf)
    out = tmp_path / "kit.zip"
    manifest = kit.build(kit.TARGETS["macos-arm64"], ["3.13", "3.12"], out, root=source, with_runtime=False)
    assert manifest["runtime"] is None and manifest["pythons"] == ["3.13", "3.12"]
    with zipfile.ZipFile(out) as archive:
        names = archive.namelist()
        words = archive.read("tradesys-offline/START-HERE.txt").decode("utf-8")
        assert archive.read("tradesys-offline/wheelhouse/PYTHONS") == b"3.13 3.12\n"
    assert not [name for name in names if "/wheelhouse/python/" in name]
    assert "Python 3.13 or 3.12 has to be installed on the computer already" in words
    assert "its own" not in words and "python-build-standalone" not in words


def test_a_mac_kit_with_a_binary_that_would_not_load_is_not_written(
    kit: Any, monkeypatch: pytest.MonkeyPatch, shelf: Path, source: Path, tmp_path: Path
) -> None:
    for name in (
        "pytest-8.4-py3-none-any.whl",
        "hatchling-1.33-py3-none-any.whl",
        "editables-0.6-py3-none-any.whl",
    ):
        wheel(shelf, name)
    with zipfile.ZipFile(shelf / f"core-2.1-cp313-cp313-{MAC}.whl", "a") as archive:
        archive.writestr("core/_core.cpython-313-darwin.so", macho(cpu=X86_64))  # mislabelled by its maker
    offline(kit, monkeypatch, shelf)
    out = tmp_path / "kit.zip"
    with pytest.raises(kit.KitError, match=r"_core\.cpython-313-darwin\.so is built for another chip"):
        kit.build(kit.TARGETS["macos-arm64"], ["3.13"], out, root=source)
    assert not out.exists()


def test_the_python_for_the_kit_is_taken_only_when_it_matches_its_pin(
    kit: Any, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    target = kit.TARGETS["linux-x86_64"]
    genuine = b"the published archive"
    pinned = kit.Target(
        **{**target.__dict__, "runtime": (target.runtime[0], kit.hashlib.sha256(genuine).hexdigest())}
    )
    served: list[bytes] = [b"something else"]
    asked: list[str] = []

    class Response:
        def __init__(self, body: bytes) -> None:
            self.body = body

        def __enter__(self) -> Any:
            import io

            return io.BytesIO(self.body)

        def __exit__(self, *_exc: object) -> None:
            return None

    def urlopen(url: str, timeout: float) -> Response:
        asked.append(url)
        return Response(served[0])

    monkeypatch.setattr(kit.urllib.request, "urlopen", urlopen)
    cache = tmp_path / "cache"
    with pytest.raises(kit.KitError, match="is pinned for it: not used"):
        kit.fetch_runtime(pinned, tmp_path / "a", cache)
    assert not list((tmp_path / "a").iterdir()) and not cache.exists()
    assert "%2B" in asked[0] and "+" not in asked[0].rsplit("/", 1)[1]  # the plus sign of the file name

    served[0] = genuine
    fetched = kit.fetch_runtime(pinned, tmp_path / "b", cache)
    assert fetched.read_bytes() == genuine and (cache / pinned.runtime[0]).read_bytes() == genuine
    asked.clear()
    assert kit.fetch_runtime(pinned, tmp_path / "c", cache).read_bytes() == genuine
    assert asked == []  # the second build takes it from the cache
    (cache / pinned.runtime[0]).write_bytes(b"tampered with")
    assert kit.fetch_runtime(pinned, tmp_path / "d", cache).read_bytes() == genuine
    assert len(asked) == 1  # a cache entry that does not match is fetched again, not trusted


def test_the_builder_refuses_a_kit_whose_python_has_no_wheels(
    kit: Any, capsys: pytest.CaptureFixture[str]
) -> None:
    assert kit.main(["--target", "macos-arm64", "--python", "3.12"]) == 2
    assert "--python must include 3.13" in capsys.readouterr().err
