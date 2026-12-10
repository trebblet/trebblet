"""Append-only, hash-chained audit journal.

One JSON object per line.  Each record carries the SHA-256 of the previous
record, so deleting, reordering or editing any line breaks verification from
that point on.  Files rotate daily; the chain continues across files.

The journal is the system of record for *what happened and why*.  The state
database is a convenience for fast restarts; if it is lost, the journal plus a
broker reconciliation is enough to rebuild it.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from tradesys.core.clock import Clock
from tradesys.core.errors import JournalCorruption, StoreError
from tradesys.core.serde import canonical_json, to_jsonable
from tradesys.core.timeutil import iso

GENESIS = "0" * 64

#: Record types that must reach the disk before the action they describe proceeds.
CRITICAL_TYPES = frozenset(
    {
        "ORDER",
        "FILL",
        "HALT",
        "KILL_SWITCH",
        "POSITION_ADJUSTMENT",
        "CASH_ADJUSTMENT",
        "RECONCILIATION",
    }
)

FsyncPolicy = Literal["always", "critical", "never"]


@dataclass(frozen=True, slots=True)
class JournalRecord:
    seq: int
    ts: str
    type: str
    payload: dict[str, Any]
    prev: str
    hash: str


def _digest(seq: int, ts: str, type_: str, payload: Any, prev: str) -> str:
    body = canonical_json({"seq": seq, "ts": ts, "type": type_, "payload": payload, "prev": prev})
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _file_name(day: str) -> str:
    return f"journal-{day}.jsonl"


class Journal:
    """Writer.  Exactly one process may write to a journal directory."""

    def __init__(self, directory: Path, clock: Clock, fsync: FsyncPolicy = "critical") -> None:
        self._dir = directory
        self._clock = clock
        self._fsync = fsync
        self._dir.mkdir(parents=True, exist_ok=True)
        self._handle: Any = None
        self._day: str | None = None
        self.seq, self.last_hash = self._recover()

    # -- recovery -----------------------------------------------------------

    def _files(self) -> list[Path]:
        return sorted(self._dir.glob("journal-*.jsonl"))

    def _recover(self) -> tuple[int, str]:
        """Find the chain tip, repairing a torn final line left by a crash.

        Only an *incomplete last line of the newest file* is repaired (it is
        moved aside, never silently dropped).  Any other damage is corruption.
        """
        for path in reversed(self._files()):
            data = path.read_bytes()
            if not data:
                continue
            if not data.endswith(b"\n"):
                cut = data.rfind(b"\n") + 1
                torn = data[cut:]
                with (self._dir / "torn-records.log").open("ab") as aside:
                    aside.write(path.name.encode() + b"\t" + torn + b"\n")
                with path.open("r+b") as handle:
                    handle.truncate(cut)
                    handle.flush()
                    os.fsync(handle.fileno())
                data = data[:cut]
                if not data:
                    continue
            last = data.rstrip(b"\n").rsplit(b"\n", 1)[-1]
            try:
                record = json.loads(last)
                return int(record["seq"]), str(record["hash"])
            except (ValueError, KeyError, TypeError) as exc:
                raise JournalCorruption(f"{path}: last record is unreadable: {exc}") from exc
        return 0, GENESIS

    # -- writing ------------------------------------------------------------

    def _open_for(self, now: datetime) -> None:
        day = now.strftime("%Y%m%d")
        if day == self._day and self._handle is not None:
            return
        if self._handle is not None:
            self._handle.flush()
            os.fsync(self._handle.fileno())
            self._handle.close()
        self._handle = (self._dir / _file_name(day)).open("ab")
        self._day = day

    def append(self, type_: str, payload: Any) -> JournalRecord:
        """Append one record and return it.  Raises :class:`StoreError` on I/O failure."""
        now = self._clock.now()
        ts = iso(now)
        data = to_jsonable(payload)
        seq = self.seq + 1
        digest = _digest(seq, ts, type_, data, self.last_hash)
        line = json.dumps(
            {"seq": seq, "ts": ts, "type": type_, "payload": data, "prev": self.last_hash, "hash": digest},
            separators=(",", ":"),
            ensure_ascii=False,
        )
        try:
            self._open_for(now)
            self._handle.write(line.encode("utf-8") + b"\n")
            self._handle.flush()
            if self._fsync == "always" or (self._fsync == "critical" and type_ in CRITICAL_TYPES):
                os.fsync(self._handle.fileno())
        except OSError as exc:
            raise StoreError(f"journal write failed: {exc}") from exc
        record = JournalRecord(seq, ts, type_, data, self.last_hash, digest)
        self.seq = seq
        self.last_hash = digest
        return record

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.flush()
                os.fsync(self._handle.fileno())
            finally:
                self._handle.close()
                self._handle = None


class NullJournal:
    """Drop-in journal that records nothing (parameter sweeps, micro-benchmarks)."""

    seq = 0
    last_hash = GENESIS

    def append(self, type_: str, payload: Any) -> JournalRecord:
        self.seq += 1
        return JournalRecord(self.seq, "", type_, {}, GENESIS, GENESIS)

    def close(self) -> None:
        return None


class MemoryJournal:
    """The same hash chain without the files.

    Backtests use it to fingerprint a run: two replays of the same data and
    config must end on the same hash, or the system is not deterministic.
    """

    def __init__(self, clock: Clock, keep: bool = False) -> None:
        self._clock = clock
        self._keep = keep
        self.seq = 0
        self.last_hash = GENESIS
        self.records: list[JournalRecord] = []
        self.counts: dict[str, int] = {}

    def append(self, type_: str, payload: Any) -> JournalRecord:
        ts = iso(self._clock.now())
        data = to_jsonable(payload)
        seq = self.seq + 1
        digest = _digest(seq, ts, type_, data, self.last_hash)
        record = JournalRecord(seq, ts, type_, data, self.last_hash, digest)
        self.seq = seq
        self.last_hash = digest
        self.counts[type_] = self.counts.get(type_, 0) + 1
        if self._keep:
            self.records.append(record)
        return record

    def close(self) -> None:
        return None


def read_journal(
    directory: Path, after_seq: int = 0, *, since_ts: str | None = None
) -> Iterator[JournalRecord]:
    """Yield records in order, skipping those with ``seq <= after_seq``.

    ``since_ts`` is the timestamp of a record the caller already holds.  Files are named
    after the day of their records, so the files of earlier days are not opened at all -
    which is what keeps following a long journal cheap.
    """
    first = _file_name(since_ts[:10].replace("-", "")) if since_ts else ""
    files = [path for path in sorted(directory.glob("journal-*.jsonl")) if path.name >= first]
    for path in files:
        with path.open("rb") as handle:
            for line_no, raw in enumerate(handle, start=1):
                if not raw.endswith(b"\n"):
                    if path == files[-1]:
                        return  # torn tail: the writer may still be appending
                    # The writer only ever leaves a cut line at the very end of its newest
                    # file.  Anywhere else, records are missing.
                    raise JournalCorruption(
                        f"{path}:{line_no}: record cut short in a file that is not the newest"
                    )
                try:
                    obj = json.loads(raw)
                    record = JournalRecord(
                        int(obj["seq"]), obj["ts"], obj["type"], obj["payload"], obj["prev"], obj["hash"]
                    )
                except (ValueError, KeyError, TypeError) as exc:
                    raise JournalCorruption(f"{path}:{line_no}: unreadable record: {exc}") from exc
                if record.seq > after_seq:
                    yield record


def check_link(record: JournalRecord, prev_hash: str, expected_seq: int) -> None:
    """Raise :class:`JournalCorruption` unless ``record`` is the next link of the chain."""
    if record.seq != expected_seq:
        raise JournalCorruption(f"sequence gap: expected {expected_seq}, found {record.seq}")
    if record.prev != prev_hash:
        raise JournalCorruption(f"record {record.seq}: previous-hash mismatch")
    if _digest(record.seq, record.ts, record.type, record.payload, record.prev) != record.hash:
        raise JournalCorruption(f"record {record.seq}: content does not match its hash")


def verify_journal(directory: Path) -> int:
    """Verify the whole chain.  Returns the number of records; raises on any break."""
    prev = GENESIS
    expected_seq = 1
    count = 0
    for record in read_journal(directory):
        check_link(record, prev, expected_seq)
        prev = record.hash
        expected_seq += 1
        count += 1
    return count
