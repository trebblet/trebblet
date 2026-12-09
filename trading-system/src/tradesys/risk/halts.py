"""Safe-mode registry.

Every reason the system refuses to open risk is an explicit, named, persisted
:class:`~tradesys.core.types.Halt`.  Halts only ever block *entries*; orders that
reduce risk are always allowed through.  The effective mode of any scope is the
most severe halt that applies to it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import Any

from tradesys.core.clock import Clock
from tradesys.core.timeutil import iso, parse_ts
from tradesys.core.types import Halt, HaltClear, HaltLevel, HaltScope

HaltListener = Callable[[Halt, bool], None]


class HaltRegistry:
    def __init__(self, clock: Clock) -> None:
        self._clock = clock
        self._halts: dict[str, Halt] = {}
        self._listeners: list[HaltListener] = []

    def subscribe(self, listener: HaltListener) -> None:
        """``listener(halt, active)`` is called whenever a halt is raised or cleared."""
        self._listeners.append(listener)

    def _notify(self, halt: Halt, active: bool) -> None:
        for listener in self._listeners:
            listener(halt, active)

    # -- mutation -----------------------------------------------------------

    def set(
        self,
        key: str,
        level: HaltLevel,
        scope: HaltScope,
        target: str,
        reason: str,
        clear: HaltClear = HaltClear.MANUAL,
        source: str = "",
    ) -> bool:
        """Raise a halt.  Returns True when it is new or more severe than before.

        Re-raising an existing halt at the same or lower level is a no-op, so a
        condition that persists does not spam the journal or the alert channel.
        """
        if level is HaltLevel.NONE:
            raise ValueError("use clear() to remove a halt")
        existing = self._halts.get(key)
        if existing is not None and existing.level >= level:
            return False
        halt = Halt(
            key=key,
            level=level,
            scope=scope,
            target=target if scope is not HaltScope.GLOBAL else "",
            reason=reason,
            since=existing.since if existing is not None else self._clock.now(),
            clear=clear,
            source=source,
        )
        self._halts[key] = halt
        self._notify(halt, True)
        return True

    def clear(self, key: str) -> Halt | None:
        halt = self._halts.pop(key, None)
        if halt is not None:
            self._notify(halt, False)
        return halt

    def clear_where(self, predicate: Callable[[Halt], bool]) -> list[Halt]:
        cleared = [h for h in self.active() if predicate(h)]
        for halt in cleared:
            self.clear(halt.key)
        return cleared

    def clear_trading_day(self, book: str | None = None) -> list[Halt]:
        """Drop halts that last only until the next trading day."""

        def match(halt: Halt) -> bool:
            if halt.clear is not HaltClear.NEXT_TRADING_DAY:
                return False
            return book is None or halt.scope is not HaltScope.BOOK or halt.target == book

        return self.clear_where(match)

    # -- queries ------------------------------------------------------------

    def get(self, key: str) -> Halt | None:
        return self._halts.get(key)

    def is_set(self, key: str) -> bool:
        return key in self._halts

    def active(self) -> list[Halt]:
        return [self._halts[k] for k in sorted(self._halts)]

    def applicable(self, book: str, strategy_id: str | None = None, symbol: str | None = None) -> list[Halt]:
        out: list[Halt] = []
        for halt in self.active():
            if (
                halt.scope is HaltScope.GLOBAL
                or (halt.scope is HaltScope.BOOK and halt.target == book)
                or (
                    halt.scope is HaltScope.STRATEGY
                    and strategy_id is not None
                    and halt.target == strategy_id
                )
                or (halt.scope is HaltScope.SYMBOL and symbol is not None and halt.target == symbol)
            ):
                out.append(halt)
        return out

    def blocking(self, book: str, strategy_id: str | None = None, symbol: str | None = None) -> Halt | None:
        """The most severe halt that blocks an entry in this scope, if any."""
        halts = self.applicable(book, strategy_id, symbol)
        if not halts:
            return None
        return max(halts, key=lambda h: (h.level, h.key))

    def level(self, book: str | None = None) -> HaltLevel:
        """Effective mode: global halts, plus the book's own when a book is given."""
        level = HaltLevel.NONE
        for halt in self._halts.values():
            if halt.scope is HaltScope.GLOBAL or (
                book is not None and halt.scope is HaltScope.BOOK and halt.target == book
            ):
                level = max(level, halt.level)
        return level

    # -- persistence --------------------------------------------------------

    def to_state(self) -> list[dict[str, Any]]:
        return [
            {
                "key": h.key,
                "level": int(h.level),
                "scope": h.scope.value,
                "target": h.target,
                "reason": h.reason,
                "since": iso(h.since),
                "clear": h.clear.value,
                "source": h.source,
            }
            for h in self.active()
        ]

    def load_state(self, items: Iterable[dict[str, Any]]) -> None:
        """Restore persisted halts at startup without notifying listeners."""
        for item in items:
            halt = Halt(
                key=str(item["key"]),
                level=HaltLevel(int(item["level"])),
                scope=HaltScope(item["scope"]),
                target=str(item.get("target", "")),
                reason=str(item.get("reason", "")),
                since=parse_ts(item["since"]),
                clear=HaltClear(item.get("clear", HaltClear.MANUAL.value)),
                source=str(item.get("source", "")),
            )
            self._halts[halt.key] = halt
