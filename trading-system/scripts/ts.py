#!/usr/bin/env python3
"""Local launcher: tradesys on a computer of your own.

``./ts`` (the shell wrapper in the project folder) runs this file with the folder's
virtual environment.  It adds to the ``tradesys`` command line the three things a
personal computer needs and a server gets from systemd or Docker:

* ``.env`` is loaded, and created with a random control token the first time;
* ``start`` runs the watchdog detached from the terminal and waits until the engine is
  healthy, and ``stop`` asks it to stop and waits until it has gone;
* ``check`` proves the installation on this machine without touching your own data.

Anything else is passed to ``tradesys`` unchanged, with ``-c config/system.yaml`` added
when no configuration is named.  See docs/deployment.md, section 2C.
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
#: Where this installation keeps its own files.  The project folder, unless a test says otherwise.
HOME = Path(os.environ.get("TRADESYS_HOME") or ROOT).resolve()
CONFIG = HOME / "config" / "system.yaml"
ENV_FILE = HOME / ".env"
EXAMPLE = ROOT / "config" / "system.example.yaml"
CALENDAR = "calendar.example.yaml"

PID_FILE = "watchdog.pid"
WATCHDOG_OUT = "watchdog.out"
MIN_TOKEN = 16
EXIT_CONFIG = 78

#: tradesys commands that read a configuration: ``-c`` is added when none is given.
TAKES_CONFIG = frozenset(
    {
        "validate-config",
        "run",
        "watchdog",
        "backtest",
        "walk-forward",
        "gen-data",
        "fetch-history",
        "health",
        "status",
        "kill",
        "halt",
        "resume",
        "flatten",
        "reload",
        "reinstate",
        "stop",
        "emergency",
        "verify-journal",
        "promotion-check",
        "project",
    }
)

USAGE = """\
usage: ./ts COMMAND

  start      start tradesys in the background and wait until it is healthy
             (./ts start --awake also keeps a Mac from going to sleep by itself)
  status     what it is doing right now
  kill       emergency stop: no new trades, open positions keep their stops
             (./ts kill --flatten also closes the open positions)
  resume     lift the emergency stop
  stop       shut it down cleanly
  check      self-check of this installation; touches none of your data and no broker
  logs       the last lines of the engine's log
  test       run the whole test-suite

Anything else goes to tradesys itself with this folder's configuration, for example
  ./ts backtest --out var/research/run1 --journal
  ./ts --help
"""


def say(text: str = "") -> None:
    print(text, flush=True)


def fail(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# the installation
# ---------------------------------------------------------------------------


def installation_problem() -> str | None:
    """Why this folder has to be installed again, or None when its installation is sound."""
    try:
        import tradesys as package
    except ImportError as exc:
        return (
            f"tradesys cannot be loaded here ({exc}): the folder was moved, or the installation is incomplete"
        )
    origin = Path(package.__file__ or "").resolve()
    if "site-packages" in origin.parts:
        return None
    source = origin.parent.parent  # .../src/tradesys/__init__.py -> .../src
    # The same folder, however its name is spelled (upper and lower case are one on a Mac).
    with contextlib.suppress(OSError):
        if source.samefile(ROOT / "src"):
            return None
    return f"this folder is a copy: its installation still runs the code in {source}"


# ---------------------------------------------------------------------------
# configuration and secrets
# ---------------------------------------------------------------------------


def ensure_config() -> Path:
    """The folder's configuration; the first time it is a copy of the example."""
    if not CONFIG.exists():
        CONFIG.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(EXAMPLE, CONFIG)
        calendar = CONFIG.parent / CALENDAR
        if not calendar.exists():
            shutil.copyfile(EXAMPLE.parent / CALENDAR, calendar)
        say(f"created {CONFIG} from the example")
    return CONFIG


def load(path: Path) -> Any:
    from tradesys.config.loader import load_config
    from tradesys.core.errors import ConfigError

    try:
        return load_config(path)
    except ConfigError as exc:
        fail(f"{path} is not a valid configuration:\n{exc}")
        raise SystemExit(EXIT_CONFIG) from exc


def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=value`` lines of a secrets file; comments and anything else are skipped."""
    values: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return values
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip().removeprefix("export ").strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def write_token(path: Path, name: str, token: str) -> None:
    """Store the control token in the secrets file, which only its owner may read."""
    line = f"{name}={token}"
    if path.exists():
        lines = path.read_text(encoding="utf-8").splitlines()
        for index, raw in enumerate(lines):
            if raw.strip().removeprefix("export ").strip().startswith(f"{name}="):
                lines[index] = line
                break
        else:
            lines.append(line)
        text = "\n".join(lines) + "\n"
    else:
        text = (
            "# Secrets of this tradesys folder.  Created by ./ts; keep it private.\n"
            "# .env.example lists what else can go here.\n"
            f"{line}\n"
        )
    tmp = path.with_name(path.name + ".tmp")
    descriptor = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write(text)
    os.replace(tmp, path)
    os.chmod(path, 0o600)


def environment(config: Any) -> dict[str, str]:
    """The environment tradesys runs in: this shell's, completed from ``.env``.

    A variable set in the shell wins over the file.  The control token is created and
    stored the first time, so that ``start``, ``status`` and ``stop`` agree on it.
    """
    env = dict(os.environ)
    stored = read_env_file(ENV_FILE)
    for key, value in stored.items():
        if value and not env.get(key):
            env[key] = value
    if config.control_api.enabled:
        name = str(config.control_api.token_env)
        if len(env.get(name, "")) < MIN_TOKEN:
            token = stored.get(name, "")
            if len(token) < MIN_TOKEN:
                token = secrets.token_urlsafe(32)
                write_token(ENV_FILE, name, token)
            env[name] = token
    return env


# ---------------------------------------------------------------------------
# processes
# ---------------------------------------------------------------------------


def tradesys(
    args: Sequence[str], env: dict[str, str], *, capture: bool = False, timeout: float | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "tradesys", *args],
        env=env,
        cwd=HOME,
        text=True,
        capture_output=capture,
        timeout=timeout,
        check=False,
    )


def process_command(pid: int) -> str | None:
    """The command line of a live process; None when it is gone (or only a zombie is left)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except PermissionError:
        return ""  # alive, and somebody else's
    except (OSError, OverflowError):
        return None
    try:
        # -ww: the whole command line.  Without it the ps of macOS cuts the line at the width
        # of the terminal window (79 columns without one), and the name looked for can be
        # past the cut.
        listed = subprocess.run(
            ["ps", "-ww", "-p", str(pid), "-o", "stat=", "-o", "command="],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return "tradesys"  # no ps on this machine: the pid file is all there is to go by
    fields = listed.stdout.strip().split(None, 1)
    if listed.returncode != 0 or not fields or fields[0].startswith("Z"):
        return None
    return fields[1] if len(fields) > 1 else ""


def is_tradesys(pid: int) -> bool:
    """True while ``pid`` is a running tradesys process (and not a number that was reused)."""
    command = process_command(pid)
    return command is not None and "tradesys" in command


def watchdog_pid(data_dir: Path) -> int | None:
    """The watchdog that ``start`` left running, if it still is."""
    try:
        pid = int((data_dir / PID_FILE).read_text(encoding="ascii").strip())
    except (OSError, ValueError):
        return None
    return pid if is_tradesys(pid) else None


def heartbeat(data_dir: Path) -> tuple[dict[str, Any], float] | None:
    """The engine's last heartbeat and the time it was written (seconds since the epoch)."""
    from tradesys.core.timeutil import parse_ts
    from tradesys.ops.process import HEARTBEAT_FILE, read_heartbeat

    beat = read_heartbeat(data_dir / HEARTBEAT_FILE)
    if beat is None:
        return None
    try:
        return beat, parse_ts(str(beat["wall_ts"])).timestamp()
    except (KeyError, ValueError):
        return None


def engine_pid(data_dir: Path) -> int | None:
    """The engine that wrote the heartbeat, if it is still running."""
    found = heartbeat(data_dir)
    if found is None:
        return None
    try:
        pid = int(found[0]["pid"])
    except (KeyError, TypeError, ValueError):
        return None
    return pid if is_tradesys(pid) else None


def launch(config_path: Path, config: Any, env: dict[str, str]) -> subprocess.Popen[bytes]:
    """Start the watchdog in a session of its own, so that closing the terminal does not end it."""
    logs = Path(config.system.data_dir) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with open(logs / WATCHDOG_OUT, "ab") as sink:
        return subprocess.Popen(
            [sys.executable, "-m", "tradesys", "watchdog", "-c", str(config_path)],
            cwd=HOME,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=sink,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )


def wait_healthy(process: subprocess.Popen[bytes], config: Any, since: float) -> bool:
    """Wait for a heartbeat written after ``since``.  False: the watchdog exited, or it took too long."""
    deadline = time.monotonic() + float(config.watchdog.startup_grace_s) + 15.0
    note_at = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        found = heartbeat(Path(config.system.data_dir))
        if found is not None and found[1] >= since:
            return True
        if time.monotonic() >= note_at:
            say("  still starting ...")
            note_at += 20.0
        time.sleep(0.25)
    return False


def wait_gone(pid: int, seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if process_command(pid) is None:
            return True
        time.sleep(0.25)
    return False


def keep_awake(pid: int) -> None:
    """macOS: no idle sleep for as long as process ``pid`` lives."""
    tool = shutil.which("caffeinate") if sys.platform == "darwin" else None
    if tool is None:
        say("--awake works on macOS only; on this computer, turn off sleep in its own settings.")
        return
    try:
        subprocess.Popen(
            [tool, "-i", "-w", str(pid)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as exc:
        say(f"could not keep this Mac awake ({exc}); turn off sleep in System Settings instead.")
        return
    say("This Mac will not go to sleep by itself while tradesys runs (closing the lid still does it).")


def resume(
    config_path: Path, env: dict[str, str], args: Sequence[str], *, capture: bool = False
) -> subprocess.CompletedProcess[str]:
    """Lift the kill switch.  The engine needs a moment to see that the kill file has gone."""
    done = tradesys(["resume", "-c", str(config_path), *args], env, capture=True)
    for _ in range(5):
        if done.returncode == 0:
            break
        time.sleep(1.0)
        done = tradesys(["resume", "-c", str(config_path), *args], env, capture=True)
    if not capture:
        sys.stdout.write(done.stdout or "")
        sys.stderr.write(done.stderr or "")
    return done


def tail(path: Path, lines: int) -> str:
    try:
        return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])
    except OSError:
        return f"(no {path.name})"


# ---------------------------------------------------------------------------
# commands
# ---------------------------------------------------------------------------


def cmd_start(args: list[str]) -> int:
    if any(arg != "--awake" for arg in args):
        fail("usage: ./ts start [--awake]")
        return 2
    config_path = ensure_config()
    config = load(config_path)
    env = environment(config)
    data_dir = Path(config.system.data_dir)
    running = watchdog_pid(data_dir) or engine_pid(data_dir)
    if running is not None:
        say(f"tradesys is already running (process {running}).")
        return 0
    since = time.time()
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        process = launch(config_path, config, env)
        (data_dir / PID_FILE).write_text(f"{process.pid}\n", encoding="ascii")
    except OSError as exc:
        fail(f"tradesys cannot use its data folder {data_dir}: {exc}")
        return 1
    say("starting ...")
    if not wait_healthy(process, config, since):
        code = process.poll()
        if code is None:
            say("The engine has not reported healthy yet; it is still starting in the background.")
            say("Look again with:  ./ts status")
            return 1
        (data_dir / PID_FILE).unlink(missing_ok=True)
        fail(f"tradesys did not start (exit status {code}). The end of its output:")
        fail(tail(data_dir / "logs" / WATCHDOG_OUT, 25))
        return 1
    say("tradesys is running in the background; it keeps running when this window is closed.")
    if args:
        keep_awake(process.pid)
    tradesys(["status", "-c", str(config_path)], env)
    return 0


def cmd_running(_args: list[str]) -> int:
    """Exit status 0 while tradesys runs from this folder (used by install.sh)."""
    if not CONFIG.exists():
        return 1
    data_dir = Path(load(CONFIG).system.data_dir)
    return 0 if watchdog_pid(data_dir) is not None or engine_pid(data_dir) is not None else 1


def cmd_stop(_args: list[str]) -> int:
    config_path = ensure_config()
    config = load(config_path)
    env = environment(config)
    data_dir = Path(config.system.data_dir)
    pid = watchdog_pid(data_dir)
    if pid is None:
        if engine_pid(data_dir) is None:
            (data_dir / PID_FILE).unlink(missing_ok=True)
            say("tradesys is not running.")
            return 0
        # An engine that was started some other way: ask it, there is no watchdog of ours to wait for.
        return tradesys(["stop", "-c", str(config_path)], env).returncode
    asked = tradesys(["stop", "-c", str(config_path)], env, capture=True)
    if asked.returncode != 0:
        # No engine to ask (it may be between two restarts).  The watchdog shuts down on SIGTERM.
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGTERM)
    if not wait_gone(pid, float(config.watchdog.term_grace_s) + 30.0):
        fail(f"tradesys is still shutting down (process {pid}). Look again with:  ./ts status")
        return 1
    (data_dir / PID_FILE).unlink(missing_ok=True)
    say("tradesys has stopped.")
    return 0


def cmd_status(args: list[str]) -> int:
    config_path = ensure_config()
    config = load(config_path)
    data_dir = Path(config.system.data_dir)
    if watchdog_pid(data_dir) is None and engine_pid(data_dir) is None:
        say("tradesys is not running. Start it with:  ./ts start")
        return 1
    return tradesys(["status", "-c", str(config_path), *args], environment(config)).returncode


def cmd_resume(args: list[str]) -> int:
    config_path = ensure_config()
    config = load(config_path)
    extra = [] if "--remove-kill-file" in args or "--key" in args else ["--remove-kill-file"]
    code = int(resume(config_path, environment(config), [*extra, *args]).returncode)
    if code == 0 and extra:
        say("The emergency stop is lifted.  ./ts status shows any other halt that is still in force.")
    return code


def cmd_logs(args: list[str]) -> int:
    config = load(ensure_config())
    count = int(args[0]) if args and args[0].isdigit() else 40
    path = Path(config.system.data_dir) / "logs" / "engine.log"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()[-count:]
    except OSError:
        say(f"no log yet ({path})")
        return 1
    for raw in lines:
        try:
            record = json.loads(raw)
            say(f"{record.get('ts', '')}  {record.get('level', ''):<8} {record.get('msg', '')}")
        except (ValueError, AttributeError):
            say(raw)
    return 0


def cmd_test(args: list[str]) -> int:
    try:
        import pytest  # noqa: F401
    except ImportError:
        fail("pytest is not installed in this folder's environment (the tests are optional).")
        return 1
    return subprocess.run([sys.executable, "-m", "pytest", *args], cwd=ROOT, check=False).returncode


def passthrough(args: list[str]) -> int:
    """Any other tradesys command, with this folder's secrets and (if none is named) configuration."""
    config_path = ensure_config()
    config = load(config_path)
    command = next((arg for arg in args if not arg.startswith("-")), None)
    named = any(arg in ("-c", "--config") or arg.startswith("--config=") for arg in args)
    if command in TAKES_CONFIG and not named and not (command == "verify-journal" and "--dir" in args):
        args = [*args, "-c", str(config_path)]
    return tradesys(args, environment(config)).returncode


# ---------------------------------------------------------------------------
# self-check
# ---------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def check_config(work: Path) -> Path:
    """The shipped example, moved into a throw-away folder: its own data, its own control port."""
    import yaml

    raw = yaml.safe_load(EXAMPLE.read_text(encoding="utf-8"))
    raw["system"]["data_dir"] = str(work / "var")
    raw["control_api"]["port"] = free_port()
    raw["news"]["calendar_file"] = str(EXAMPLE.parent / CALENDAR)
    raw["backtest"]["data_dir"] = str(work / "data")
    path = work / "config" / "system.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(raw, sort_keys=False), encoding="utf-8")
    return path


class Check:
    """Runs the steps of the self-check and keeps the score."""

    def __init__(self) -> None:
        self.failed: list[str] = []
        self.done = 0

    def step(self, name: str, action: Callable[[], str | None]) -> bool:
        """Run one step.  ``action`` returns None when it passed, or what went wrong."""
        began = time.monotonic()
        try:
            problem = action()
        except subprocess.TimeoutExpired:
            problem = "it did not finish in time"
        except OSError as exc:
            problem = f"{type(exc).__name__}: {exc}"
        self.done += 1
        took = time.monotonic() - began
        if problem is None:
            say(f"  ok    {name:<44} {took:5.1f} s")
            return True
        self.failed.append(name)
        say(f"  FAIL  {name}")
        for line in problem.strip().splitlines()[-30:]:
            say(f"        {line}")
        return False


def cmd_check(_args: list[str]) -> int:
    say("Self-check. Nothing here touches your own data, and nothing is sent to any broker.")
    own_config = ensure_config()
    own_env = environment(load(own_config))
    work = Path(tempfile.mkdtemp(prefix="tradesys-check-")).resolve()
    env = dict(os.environ)
    env["TRADESYS_API_TOKEN"] = secrets.token_urlsafe(32)
    check = Check()
    process: subprocess.Popen[bytes] | None = None

    def ran(
        *args: str, expect: str | None = None, timeout: float = 600.0, using: dict[str, str] | None = None
    ) -> Callable[[], str | None]:
        def action() -> str | None:
            done = tradesys(args, using or env, capture=True, timeout=timeout)
            output = (done.stdout or "") + (done.stderr or "")
            if done.returncode != 0:
                return f"tradesys {' '.join(args)}\nexit status {done.returncode}\n{output}"
            if expect is not None and expect not in output:
                return f"tradesys {' '.join(args)}\nexpected to see {expect!r} in:\n{output}"
            return None

        return action

    try:
        config_path = check_config(work)
        cfg = str(config_path)
        config = load(config_path)
        own = ran("validate-config", "-c", str(own_config), using=own_env)
        check.step("this folder's configuration is valid", own)
        data, run = str(work / "data"), str(work / "run")
        if check.step(
            "price data can be generated", ran("gen-data", "-c", cfg, "--out", data, "--days", "20")
        ):
            backtest = ran("backtest", "-c", cfg, "--data", data, "--out", run, "--journal")
            if check.step("a backtest runs through the engine", backtest):
                journal = str(work / "run" / "journal")
                check.step(
                    "its audit journal verifies", ran("verify-journal", "--dir", journal, expect="intact")
                )

        def start() -> str | None:
            nonlocal process
            since = time.time()
            process = launch(config_path, config, env)
            if wait_healthy(process, config, since):
                return None
            return f"the engine did not come up:\n{tail(work / 'var' / 'logs' / WATCHDOG_OUT, 25)}"

        def lift() -> str | None:
            done = resume(config_path, env, ["--remove-kill-file"], capture=True)
            return None if done.returncode == 0 else f"{done.stdout or ''}{done.stderr or ''}"

        def stop() -> str | None:
            assert process is not None
            asked = ran("stop", "-c", cfg, timeout=60.0)()
            if asked is not None:
                return asked
            code = process.wait(timeout=float(config.watchdog.term_grace_s) + 30.0)
            return None if code == 0 else f"the watchdog exited with status {code}, not 0"

        if check.step("the engine starts under its watchdog", start):
            check.step("it answers on its control port", ran("status", "-c", cfg))
            if check.step("the kill switch engages", ran("kill", "-c", cfg, "--reason", "self-check")):
                check.step("the engine is halted", ran("status", "-c", cfg, expect="EMERGENCY_HALT"))
                check.step("the kill switch can be lifted", lift)
            check.step("it shuts down cleanly", stop)
            check.step("the engine's journal verifies", ran("verify-journal", "-c", cfg, expect="intact"))
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=30)
        shutil.rmtree(work, ignore_errors=True)
    say()
    if check.failed:
        say(f"{len(check.failed)} of {check.done} checks FAILED: " + "; ".join(check.failed))
        return 1
    say(f"All {check.done} checks passed: tradesys works on this computer.")
    return 0


COMMANDS: dict[str, Callable[[list[str]], int]] = {
    "start": cmd_start,
    "stop": cmd_stop,
    "status": cmd_status,
    "resume": cmd_resume,
    "running": cmd_running,
    "check": cmd_check,
    "logs": cmd_logs,
    "test": cmd_test,
}


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("help", "-h"):
        say(USAGE)
        return 0
    problem = installation_problem()
    if problem is not None:
        fail(f'{problem}.\nInstall it again with:  sh "{ROOT / "install.sh"}"')
        return 1
    command = COMMANDS.get(args[0])
    try:
        return command(args[1:]) if command is not None else passthrough(args)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
