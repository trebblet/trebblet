"""Operator commands, independent of how they arrive (HTTP, chat, CLI)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from tradesys.core.errors import TradesysError
from tradesys.core.types import HaltLevel, HaltScope
from tradesys.engine.runner import LiveRunner

COMMANDS = ("status", "summary", "kill", "halt", "resume", "flatten", "reload", "reinstate", "stop")

_SCOPES = {scope.value.lower(): scope for scope in HaltScope}
_LEVELS = {
    "entries": HaltLevel.HALT_NEW_ENTRIES,
    "emergency": HaltLevel.EMERGENCY_HALT,
    "flatten": HaltLevel.FLATTEN_AND_HALT,
    **{level.name.lower(): level for level in HaltLevel if level is not HaltLevel.NONE},
}

HELP = (
    "/status - safe mode, books, strategy health\n"
    "/kill [flatten] [reason] - kill switch (halt everything; 'flatten' also closes positions)\n"
    "/halt [global | book B | strategy S | symbol X] [reason] - stop new entries in that scope\n"
    "/resume [key] - clear the kill switch and operator halts, or one halt by key\n"
    "/flatten [book B | strategy S] - close positions now without halting\n"
    "/reinstate S - lift a strategy's quarantine (into probation)\n"
    "/reload - re-read the configuration file"
)


class CommandError(TradesysError):
    """The command was understood but is not valid as given."""


def _text(args: Mapping[str, Any], key: str, default: str = "") -> str:
    value = args.get(key, default)
    if value is None:
        return default
    if not isinstance(value, str):
        raise CommandError(f"{key} must be a string")
    return value.strip()


def _flag(args: Mapping[str, Any], key: str, default: bool = False) -> bool:
    value = args.get(key, default)
    if not isinstance(value, bool):
        raise CommandError(f"{key} must be true or false")
    return value


class Controller:
    def __init__(self, runner: LiveRunner) -> None:
        self._runner = runner

    @property
    def ready(self) -> bool:
        return self._runner.ready.is_set() and self._runner.status()["runner"]["stopping"] is None

    def summary(self) -> dict[str, Any]:
        status = self._runner.status()
        return {
            "system": status["system"],
            "ts": status["ts"],
            "policy_version": status["policy_version"],
            "halt_level": status["halt_level"],
            "halts": [
                {"key": h["key"], "level": HaltLevel(h["level"]).name, "reason": h["reason"]}
                for h in status["halts"]
            ],
            "market_open": status["market_open"],
            "books": {
                name: {
                    "equity": book["equity"],
                    "open_positions": len(book.get("positions", [])),
                    "venue_healthy": book["venue_healthy"],
                }
                for name, book in status["books"].items()
            },
            "strategies": {sid: item["health"] for sid, item in status["strategies"].items()},
        }

    async def execute(self, command: str, args: Mapping[str, Any], *, source: str) -> dict[str, Any]:
        """Run one operator command.  Raises :class:`CommandError` for a bad request."""
        runner = self._runner
        try:
            if command == "status":
                return runner.status()
            if command == "summary":
                return self.summary()
            if command == "kill":
                flatten = _flag(args, "flatten")
                changed = runner.kill(_text(args, "reason") or "operator", flatten=flatten, source=source)
                return {"ok": True, "changed": changed, "flatten": flatten}
            if command == "halt":
                scope = _SCOPES.get(_text(args, "scope", "global").lower())
                level = _LEVELS.get(_text(args, "level", "entries").lower())
                if scope is None:
                    raise CommandError(f"scope must be one of {', '.join(sorted(_SCOPES))}")
                if level is None:
                    raise CommandError("level must be entries, emergency or flatten")
                target = _text(args, "target")
                if scope is not HaltScope.GLOBAL and not target:
                    raise CommandError(f"a {scope.value.lower()} halt needs a target")
                key = await runner.halt(
                    scope=scope,
                    target=target,
                    reason=_text(args, "reason") or "operator",
                    source=source,
                    level=level,
                )
                return {"ok": True, "key": key, "level": level.name}
            if command == "resume":
                cleared = await runner.resume(_text(args, "key") or None, source=source)
                return {"ok": True, "cleared": cleared}
            if command == "flatten":
                done = await runner.flatten(
                    _text(args, "reason") or "operator",
                    source=source,
                    book=_text(args, "book") or None,
                    strategy_id=_text(args, "strategy_id") or None,
                )
                return {"ok": done}
            if command == "reload":
                plan = await runner.reload(source=source)
                applied = plan.config is not None and plan.applicable and not plan.is_noop
                return {
                    "ok": plan.config is not None and plan.applicable,
                    "applied": applied,
                    "changed": list(plan.changed),
                    "blocked": list(plan.blocked),
                    "loosened": list(plan.loosened),
                    "disabled": list(plan.disabled_strategies),
                    "error": plan.error,
                    "policy_version": runner.engine.policy_version,
                }
            if command == "reinstate":
                strategy_id = _text(args, "strategy_id")
                if not strategy_id:
                    raise CommandError("strategy_id is required")
                changed = await runner.reinstate(
                    strategy_id, source=source, probation=_flag(args, "probation", True)
                )
                return {"ok": True, "changed": changed}
            if command == "stop":
                runner.request_stop(f"stop requested via {source}: {_text(args, 'reason') or 'operator'}")
                return {"ok": True}
        except CommandError:
            raise
        except ValueError as exc:
            raise CommandError(str(exc)) from exc
        raise CommandError(f"unknown command {command!r}; known: {', '.join(COMMANDS)}")

    # ------------------------------------------------------------------
    # chat front end
    # ------------------------------------------------------------------

    def _summary_text(self) -> str:
        summary = self.summary()
        lines = [
            f"{summary['system']}: {summary['halt_level']} (market {'open' if summary['market_open'] else 'closed'})"
        ]
        for halt in summary["halts"]:
            lines.append(f"  halt {halt['key']} [{halt['level']}]: {halt['reason']}")
        for name, book in summary["books"].items():
            venue = "" if book["venue_healthy"] else " VENUE DOWN"
            lines.append(f"  {name}: equity {book['equity']}, {book['open_positions']} open{venue}")
        health = ", ".join(f"{sid} {state}" for sid, state in summary["strategies"].items())
        lines.append(f"  strategies: {health}")
        return "\n".join(lines)

    async def chat_command(self, command: str, words: list[str]) -> str:
        """Execute a slash command received from the operator's chat; returns the reply."""
        source = "telegram"
        try:
            if command in ("help", "start"):
                return HELP
            if command == "status":
                return self._summary_text()
            if command == "kill":
                flatten = bool(words) and words[0].lower() == "flatten"
                reason = " ".join(words[1:] if flatten else words)
                await self.execute("kill", {"flatten": flatten, "reason": reason}, source=source)
                return "kill switch engaged" + (
                    ": closing all positions" if flatten else "; positions kept with their stops"
                )
            if command == "halt":
                scope, target, rest = "global", "", words
                if words and words[0].lower() in _SCOPES:
                    scope = words[0].lower()
                    if scope != "global":
                        if len(words) < 2:
                            return f"usage: /halt {scope} <name> [reason]"
                        target, rest = words[1], words[2:]
                    else:
                        rest = words[1:]
                reply = await self.execute(
                    "halt", {"scope": scope, "target": target, "reason": " ".join(rest)}, source=source
                )
                return f"halted: {reply['key']}"
            if command == "resume":
                reply = await self.execute("resume", {"key": words[0] if words else ""}, source=source)
                return "cleared: " + (", ".join(reply["cleared"]) or "nothing to clear")
            if command == "flatten":
                args: dict[str, Any] = {}
                if len(words) >= 2 and words[0].lower() == "book":
                    args["book"] = words[1]
                elif len(words) >= 2 and words[0].lower() == "strategy":
                    args["strategy_id"] = words[1]
                elif words:
                    return "usage: /flatten [book <name> | strategy <id>]"
                reply = await self.execute("flatten", args, source=source)
                return "positions closed" if reply["ok"] else "flatten INCOMPLETE - check positions"
            if command == "reinstate":
                if not words:
                    return "usage: /reinstate <strategy>"
                reply = await self.execute("reinstate", {"strategy_id": words[0]}, source=source)
                return (
                    f"{words[0]} reinstated on probation"
                    if reply["changed"]
                    else f"{words[0]} was not quarantined"
                )
            if command == "reload":
                reply = await self.execute("reload", {}, source=source)
                if reply["error"]:
                    return f"reload refused: {reply['error']}"
                if reply["blocked"]:
                    return "reload refused, needs a restart: " + ", ".join(reply["blocked"])
                return (
                    f"reloaded: {len(reply['changed'])} settings changed"
                    if reply["applied"]
                    else "no changes"
                )
        except CommandError as exc:
            return f"refused: {exc}"
        except TradesysError as exc:
            return f"failed: {exc}"
        return f"unknown command /{command}\n{HELP}"
