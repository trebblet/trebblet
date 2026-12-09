"""Process-level helpers: the single-instance lock, the heartbeat file, the kill file.

These are deliberately plain files in the data directory.  A watchdog, a shell
script or an operator with nothing but ``ssh`` can read a heartbeat or drop a
kill file even when every network API of the system is down.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import IO, Any

from tradesys.core.errors import TradesysError
from tradesys.core.serde import dumps

HEARTBEAT_FILE = "heartbeat.json"
KILL_FILE = "KILL"
LOCK_FILE = "engine.lock"


class AlreadyRunning(TradesysError):
    """Another engine process owns this data directory."""


class ProcessLock:
    """Advisory exclusive lock: two engines must never write the same state store."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._handle: IO[str] | None = None

    def acquire(self) -> None:
        import fcntl

        self.path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.seek(0)
            owner = handle.read().strip() or "unknown"
            handle.close()
            raise AlreadyRunning(f"{self.path} is held by process {owner}") from exc
        handle.seek(0)
        handle.truncate()
        handle.write(str(os.getpid()))
        handle.flush()
        self._handle = handle

    def release(self) -> None:
        if self._handle is not None:
            with contextlib.suppress(OSError):
                self._handle.close()  # closing the descriptor drops the lock
            self._handle = None

    def __enter__(self) -> ProcessLock:
        self.acquire()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.release()


def write_atomic(path: Path, text: str) -> None:
    """Replace ``path`` in one step so a reader never sees a half-written file."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_heartbeat(path: Path, payload: Mapping[str, Any]) -> None:
    write_atomic(path, dumps(payload))


def read_heartbeat(path: Path) -> dict[str, Any] | None:
    """The last heartbeat, or None when there is none (or it is unreadable)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def read_kill_file(path: Path) -> tuple[bool, str] | None:
    """``(flatten, reason)`` when the kill file exists.

    The first word ``FLATTEN`` (any case) asks for positions to be closed as well;
    the rest of the file is the reason.  An empty file means: halt, keep positions.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="replace").strip()
    except FileNotFoundError:
        return None
    except OSError:
        # The file exists but cannot be read: err on the side of stopping.
        return False, "kill file present (unreadable)"
    first, _, rest = text.partition(" ")
    keyword = first.strip().upper()
    flatten = keyword == "FLATTEN"
    reason = (rest if keyword in ("FLATTEN", "HALT") else text).strip() or "kill file present"
    return flatten, reason


def write_kill_file(path: Path, reason: str, *, flatten: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, f"{'FLATTEN' if flatten else 'HALT'} {reason}".strip() + "\n")
