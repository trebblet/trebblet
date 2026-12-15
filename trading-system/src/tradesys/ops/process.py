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

from tradesys.core.errors import TradesysError, UnsupportedPlatform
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
        try:
            import fcntl
        except ImportError as exc:  # Windows outside WSL: no advisory locks of this kind
            raise UnsupportedPlatform(
                "this operating system has no POSIX file locks, which are what keeps two engines "
                "off one data directory: run the engine on Linux or macOS, or on Windows inside "
                "WSL 2 or the container image"
            ) from exc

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


def write_atomic(path: Path, text: str, *, durable: bool = False) -> None:
    """Replace ``path`` in one step so a reader never sees a half-written file.

    ``durable`` also forces the content and the rename to disk, for a file that has to
    survive a power loss (the kill file).  A heartbeat is rewritten every second and
    does not need it.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        handle.write(text)
        if durable:
            handle.flush()
            os.fsync(handle.fileno())
    os.replace(tmp, path)
    if durable:
        with contextlib.suppress(OSError):  # not every file system lets a directory be synced
            directory = os.open(path.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)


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
    Words are separated by any white space, line breaks included: the file may have
    been written by hand.  The reason comes back as one line.
    """
    try:
        words = path.read_text(encoding="utf-8", errors="replace").split()
    except (FileNotFoundError, NotADirectoryError):  # the second: its directory does not exist either
        return None
    except OSError:
        # The file exists but cannot be read: err on the side of stopping.
        return False, "kill file present (unreadable)"
    keyword = words[0].upper() if words else ""
    if keyword in ("FLATTEN", "HALT"):
        words = words[1:]
    return keyword == "FLATTEN", " ".join(words) or "kill file present"


def write_kill_file(path: Path, reason: str, *, flatten: bool) -> None:
    """Engage the persistent kill switch.

    A kill file that already asks for positions to be closed keeps asking for it: a
    later, milder request must not withdraw a flatten that may not have happened yet.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = read_kill_file(path)
    if existing is not None and existing[0]:
        flatten = True
    write_atomic(path, f"{'FLATTEN' if flatten else 'HALT'} {reason}".strip() + "\n", durable=True)
