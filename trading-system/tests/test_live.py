"""The live application end to end: configuration file in, protected trades and clean exits out.

Every test starts the real ``LiveApp`` (lock, store, journal, engine, feed pump, timers,
kill-file watcher, control API) on a synthetic market that runs several hundred times
faster than real time, and talks to it the way an operator would: over the control API,
with files in the data directory, and with signals.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import aiohttp
import pytest
import yaml

from tests.engine_helpers import buy, close_position
from tests.helpers import base_config_dict
from tests.live_helpers import START, TOKEN, LiveHarness, eventually, halt_keys, open_orders, positions
from tradesys.app import LiveApp
from tradesys.core.types import Timeframe
from tradesys.data.replay import bar_file, write_bars_csv
from tradesys.data.sessions import NewsCalendar, TradingCalendar
from tradesys.data.synthetic import SyntheticMarket
from tradesys.engine.engine import KILL_KEY
from tradesys.engine.runner import EXIT_CONFIG, EXIT_FAULT, EXIT_LOCKED, EXIT_OK
from tradesys.ops.process import (
    HEARTBEAT_FILE,
    KILL_FILE,
    LOCK_FILE,
    ProcessLock,
    read_heartbeat,
    write_kill_file,
)
from tradesys.persistence.journal import read_journal, verify_journal
from tradesys.persistence.store import Store

Mutation = Callable[[dict[str, Any]], None]
Launch = Callable[..., Awaitable[LiveHarness]]

#: Later the same morning: where a restarted accelerated run picks the market up again.
LATER = "2026-03-10T13:00:00Z"


@pytest.fixture
async def launch(tmp_path: Path) -> AsyncIterator[Launch]:
    """Start live applications and make sure none of them outlives its test."""
    started: list[LiveHarness] = []

    async def start(mutate: Mutation | None = None, **kwargs: Any) -> LiveHarness:
        harness = LiveHarness(tmp_path, mutate, **kwargs)
        started.append(harness)
        return await harness.start()

    yield start
    for harness in reversed(started):
        await harness.close()


def journal_types(harness: LiveHarness) -> list[str]:
    return [record.type for record in read_journal(harness.data_dir / "journal")]


def journal_payloads(harness: LiveHarness, type_: str) -> list[dict[str, Any]]:
    return [r.payload for r in read_journal(harness.data_dir / "journal") if r.type == type_]


def lock_is_free(harness: LiveHarness) -> bool:
    lock = ProcessLock(harness.data_dir / LOCK_FILE)
    try:
        lock.acquire()
    except Exception:
        return False
    lock.release()
    return True


def bars_seen(status: dict[str, Any]) -> int:
    return int(status["counters"].get("bars", 0))


async def after_bars(harness: LiveHarness, count: int) -> dict[str, Any]:
    """Let ``count`` more five-minute bars (of every symbol) go by."""
    target = bars_seen(await harness.status()) + 3 * count
    return await harness.until(lambda s: bars_seen(s) >= target, what=f"{count} more bars")


async def open_trade(harness: LiveHarness, symbol: str = "EUR_USD", **kwargs: Any) -> dict[str, Any]:
    harness.plan("alpha", symbol, buy(**kwargs))
    return await harness.until(
        lambda s: any(p["symbol"] == symbol for p in positions(s)), what=f"a position in {symbol}"
    )


# --------------------------------------------------------------------------- the happy path


async def test_the_live_stack_trades_protects_and_stops_cleanly(launch: Launch) -> None:
    live = await launch()
    assert await live.get("/health", token=None) == (200, {"status": "ok"})

    live.plan("alpha", "EUR_USD", buy(50.0, 100.0))
    status = await live.until(
        lambda s: positions(s) and len(open_orders(s)) == 2, what="a position with both exits resting"
    )
    (position,) = positions(status)
    assert position["strategy_id"] == "alpha" and position["symbol"] == "EUR_USD"
    assert Decimal(position["qty"]) > 0
    assert Decimal(position["stop_loss"]) < Decimal(position["avg_price"]) < Decimal(position["take_profit"])
    assert sorted(order["role"] for order in open_orders(status)) == ["STOP_LOSS", "TAKE_PROFIT"]
    assert status["halt_level"] == "NONE" and status["halts"] == []
    assert status["runner"]["ready"] and status["runner"]["feed"] == "synthetic"
    assert status["books"]["paper"]["unprotected"] == []
    assert positions(status, "shadow") == []  # the books do not share positions

    # The heartbeat is the watchdog's view of the process: real time, this pid, a growing sequence.
    beat = read_heartbeat(live.data_dir / HEARTBEAT_FILE)
    assert beat is not None and beat["pid"] == os.getpid() and beat["seq"] >= 1
    written = datetime.fromisoformat(beat["wall_ts"].replace("Z", "+00:00"))
    assert abs(datetime.now(UTC) - written) < timedelta(seconds=30)

    assert await live.stop() == EXIT_OK
    with pytest.raises(aiohttp.ClientConnectionError):
        await live.get("/health", token=None)

    # What is left behind: an intact audit trail, a released lock, and the position on the books
    # (a stop does not flatten: the venue holds the protective orders).
    types = journal_types(live)
    assert verify_journal(live.data_dir / "journal") == len(types)
    for expected in ("ENGINE_START", "WARMUP", "INTENT", "DECISION", "ORDER", "FILL"):
        assert expected in types, expected
    assert types[-1] == "ENGINE_STOP"
    assert lock_is_free(live)
    store = Store(live.data_dir / "state.sqlite")
    try:
        assert [(p.strategy_id, p.symbol) for p in store.load_positions("paper")] == [("alpha", "EUR_USD")]
        assert store.last_heartbeat() is not None
    finally:
        store.close()


async def test_a_full_round_trip_is_recorded_as_one_trade(launch: Launch) -> None:
    live = await launch()
    await open_trade(live)
    live.plan("alpha", "EUR_USD", close_position())
    status = await live.until(lambda s: not positions(s) and not open_orders(s), what="a flat book")
    assert status["books"]["paper"]["unprotected"] == []
    assert await live.stop() == EXIT_OK
    trades = journal_payloads(live, "TRADE")
    assert len(trades) == 1
    assert journal_types(live).count("FILL") == 2  # one in, one out: the exits were cancelled, not filled


# --------------------------------------------------------------------------- control API


async def test_every_route_but_health_needs_the_bearer_token(launch: Launch) -> None:
    live = await launch()
    for token in (None, "", "wrong-token-0123456789abcdef", TOKEN[:-1], TOKEN + "x"):
        assert await live.get("/status", token=token) == (401, {"error": "unauthorised"})
        assert (await live.post("/kill", {"flatten": True}, token=token))[0] == 401
        assert (await live.post("/stop", token=token))[0] == 401
    # Nothing an unauthorised caller sent had any effect.
    status = await live.status()
    assert status["halts"] == [] and status["runner"]["stopping"] is None
    # Health discloses liveness and nothing else.
    assert await live.get("/health", token=None) == (200, {"status": "ok"})


async def test_bad_requests_are_refused_without_side_effects(launch: Launch) -> None:
    live = await launch()
    assert live._session is not None
    headers = {"Authorization": f"Bearer {TOKEN}"}

    async def raw_post(path: str, body: str) -> tuple[int, Any]:
        assert live._session is not None
        async with live._session.post(live.base_url + path, data=body, headers=headers) as reply:
            return reply.status, await reply.json(content_type=None)

    code, reply = await raw_post("/kill", "{not json")
    assert code == 400 and "not valid JSON" in reply["error"]
    code, reply = await raw_post("/kill", "[1, 2]")
    assert code == 400 and "JSON object" in reply["error"]
    for path, body, needle in (
        ("/kill", {"flatten": "yes"}, "flatten must be true or false"),
        ("/halt", {"scope": "planet"}, "scope must be one of"),
        ("/halt", {"level": "gently"}, "level must be"),
        ("/halt", {"scope": "strategy"}, "needs a target"),
        ("/halt", {"scope": "strategy", "target": "nobody"}, "unknown strategy"),
        ("/halt", {"scope": "symbol", "target": "XAU_USD"}, "unknown symbol"),
        ("/halt", {"scope": "book", "target": "live"}, "unknown book"),
        ("/resume", {"key": 7}, "key must be a string"),
        ("/reinstate", {}, "strategy_id is required"),
    ):
        code, reply = await live.post(path, body)
        assert code == 400 and needle in reply["error"], (path, body, reply)
    async with live._session.get(live.base_url + "/positions", headers=headers) as missing:
        assert missing.status == 404
    async with live._session.get(live.base_url + "/kill", headers=headers) as wrong_method:
        assert wrong_method.status == 405
    status = await live.status()
    assert status["halts"] == [] and status["runner"]["stopping"] is None


async def test_summary_is_the_short_form_of_status(launch: Launch) -> None:
    live = await launch()
    await open_trade(live)
    code, summary = await live.get("/summary")
    assert code == 200
    assert summary["halt_level"] == "NONE" and summary["halts"] == [] and summary["market_open"] is True
    assert (
        summary["books"]["paper"]["open_positions"] == 1 and summary["books"]["shadow"]["open_positions"] == 0
    )
    assert summary["books"]["paper"]["venue_healthy"] is True
    assert summary["strategies"] == {"alpha": "HEALTHY", "beta": "HEALTHY"}
    assert summary["policy_version"] == (await live.status())["policy_version"]


# --------------------------------------------------------------------------- kill switch


async def test_kill_with_flatten_closes_everything_and_resume_restores_trading(launch: Launch) -> None:
    live = await launch()
    await open_trade(live, target_pips=100.0)

    code, reply = await live.post("/kill", {"flatten": True, "reason": "drill"})
    assert (code, reply) == (200, {"ok": True, "changed": True, "flatten": True})
    status = await live.until(lambda s: not positions(s) and not open_orders(s), what="a flat book")
    assert status["halt_level"] == "FLATTEN_AND_HALT" and halt_keys(status) == [KILL_KEY]
    # A second press changes nothing and is not an error.
    assert (await live.post("/kill", {"flatten": True}))[1]["changed"] is False

    # Entries are refused for as long as it is engaged ...
    live.plan("alpha", "GBP_USD", buy())
    status = await after_bars(live, 2)
    assert positions(status) == [] and open_orders(status) == []

    # ... and trading resumes only when an operator says so.
    code, reply = await live.post("/resume")
    assert code == 200 and reply["cleared"] == [KILL_KEY]
    status = await open_trade(live, "EUR_USD")
    assert status["halt_level"] == "NONE"

    assert await live.stop() == EXIT_OK
    actions = [p["action"] for p in journal_payloads(live, "KILL_SWITCH")]
    assert actions[0] == "engage" and "resume" in actions


async def test_kill_without_flatten_keeps_positions_and_their_stops(launch: Launch) -> None:
    live = await launch()
    await open_trade(live, target_pips=100.0)
    assert (await live.post("/kill", {"reason": "look first"}))[0] == 200
    status = await after_bars(live, 2)
    assert status["halt_level"] == "EMERGENCY_HALT"
    assert len(positions(status)) == 1
    assert sorted(order["role"] for order in open_orders(status)) == ["STOP_LOSS", "TAKE_PROFIT"]
    # The strategy may still get out of the position it holds.
    live.plan("alpha", "EUR_USD", close_position())
    await live.until(lambda s: not positions(s), what="the position to be closed by its strategy")


async def test_a_kill_file_halts_and_cannot_be_resumed_past_while_it_exists(launch: Launch) -> None:
    live = await launch()
    await open_trade(live)
    kill_file = live.data_dir / KILL_FILE
    write_kill_file(kill_file, "maintenance window", flatten=False)

    status = await live.until(lambda s: KILL_KEY in halt_keys(s), what="the kill file to be noticed")
    assert status["runner"]["kill_file"] is True and status["halt_level"] == "EMERGENCY_HALT"
    assert "maintenance window" in status["halts"][0]["reason"]
    assert len(positions(status)) == 1  # HALT keeps positions

    code, reply = await live.post("/resume")
    assert code == 400 and "kill file" in reply["error"] and str(kill_file) in reply["error"]
    code, reply = await live.post("/resume", {"key": KILL_KEY})
    assert code == 400 and "kill file" in reply["error"]
    assert KILL_KEY in halt_keys(await live.status())

    # Removing the file does not resume by itself: that takes an explicit decision.
    kill_file.unlink()
    status = await live.until(lambda s: s["runner"]["kill_file"] is False, what="the removal to be noticed")
    assert KILL_KEY in halt_keys(status)
    code, reply = await live.post("/resume")
    assert code == 200 and reply["cleared"] == [KILL_KEY]
    assert (await live.status())["halt_level"] == "NONE"


async def test_a_flatten_kill_file_closes_positions(launch: Launch) -> None:
    live = await launch()
    await open_trade(live, target_pips=100.0)
    (live.data_dir / KILL_FILE).write_text("flatten  risk committee\n", encoding="utf-8")
    status = await live.until(lambda s: not positions(s) and not open_orders(s), what="a flat book")
    assert status["halt_level"] == "FLATTEN_AND_HALT"
    assert "risk committee" in status["halts"][0]["reason"]


async def test_a_kill_file_left_behind_applies_before_any_data_flows(launch: Launch, tmp_path: Path) -> None:
    write_kill_file(tmp_path / "var" / KILL_FILE, "left from last night", flatten=False)
    live = await launch()
    status = await live.status()
    assert halt_keys(status) == [KILL_KEY] and status["runner"]["kill_file"] is True
    live.plan("alpha", "EUR_USD", buy())
    status = await after_bars(live, 3)
    assert positions(status) == [] and open_orders(status) == []
    assert await live.stop() == EXIT_OK
    assert "FILL" not in journal_types(live)


def with_kill_switch(value: str) -> Mutation:
    def mutate(raw: dict[str, Any]) -> None:
        raw["risk"]["kill_switch"] = value

    return mutate


async def test_the_configuration_kill_flag_is_honoured_at_start(launch: Launch) -> None:
    live = await launch(with_kill_switch("halt"))
    status = await live.status()
    assert halt_keys(status) == [KILL_KEY] and status["halt_level"] == "EMERGENCY_HALT"
    live.plan("alpha", "EUR_USD", buy())
    assert positions(await after_bars(live, 2)) == []
    # The file says "killed": an operator cannot resume past it, only change the file first.
    code, reply = await live.post("/resume")
    assert code == 400 and "risk.kill_switch" in reply["error"]
    assert halt_keys(await live.status()) == [KILL_KEY]
    live.raw["risk"]["kill_switch"] = "off"
    live.write()
    assert (await live.post("/reload"))[1]["applied"] is True
    assert (await live.post("/resume"))[1]["cleared"] == [KILL_KEY]
    await open_trade(live)


async def test_the_configuration_kill_flag_is_honoured_on_reload(launch: Launch) -> None:
    live = await launch()
    await open_trade(live, target_pips=100.0)
    live.raw["risk"]["kill_switch"] = "flatten"
    live.write()
    code, reply = await live.post("/reload")
    assert code == 200 and reply["applied"] is True and reply["changed"] == ["risk.kill_switch"]
    assert reply["loosened"] == [] and reply["blocked"] == []
    status = await live.until(lambda s: not positions(s) and not open_orders(s), what="a flat book")
    assert status["halt_level"] == "FLATTEN_AND_HALT" and halt_keys(status) == [KILL_KEY]

    # Setting the flag back to off does not resume trading; an operator does.
    live.raw["risk"]["kill_switch"] = "off"
    live.write()
    assert (await live.post("/reload"))[1]["applied"] is True
    assert halt_keys(await live.status()) == [KILL_KEY]
    assert (await live.post("/resume"))[1]["cleared"] == [KILL_KEY]


# --------------------------------------------------------------------------- operator halts, flatten, reload


async def test_scoped_halts_stop_entries_in_their_scope_only(launch: Launch) -> None:
    live = await launch()
    code, reply = await live.post("/halt", {"scope": "symbol", "target": "EUR_USD", "reason": "ECB"})
    assert code == 200 and reply["level"] == "HALT_NEW_ENTRIES"
    key = reply["key"]
    live.plan("alpha", "EUR_USD", buy())
    status = await open_trade(live, "GBP_USD")
    assert [p["symbol"] for p in positions(status)] == ["GBP_USD"]
    assert halt_keys(status) == [key]

    # Clearing that one halt by key lets the symbol trade again.
    assert (await live.post("/resume", {"key": key}))[1]["cleared"] == [key]
    status = await open_trade(live, "EUR_USD")
    assert sorted(p["symbol"] for p in positions(status)) == ["EUR_USD", "GBP_USD"]


async def test_flatten_closes_positions_without_halting(launch: Launch) -> None:
    live = await launch()
    await open_trade(live, "EUR_USD", target_pips=100.0)
    await open_trade(live, "GBP_USD")
    code, reply = await live.post("/flatten", {"strategy_id": "alpha", "reason": "rebalance"})
    assert (code, reply) == (200, {"ok": True})
    status = await live.until(lambda s: not positions(s) and not open_orders(s), what="a flat book")
    assert status["halt_level"] == "NONE"
    # Nothing is halted, so the strategy can trade again straight away.
    await open_trade(live, "EUR_USD")


async def test_reload_over_the_api_applies_reports_and_refuses(launch: Launch) -> None:
    live = await launch()
    version = (await live.status())["policy_version"]
    assert (await live.post("/reload"))[1] == {
        "ok": True,
        "applied": False,
        "changed": [],
        "blocked": [],
        "loosened": [],
        "disabled": [],
        "error": "",
        "policy_version": version,
    }

    live.raw["risk"]["sizing"] = {"risk_per_trade_pct": 0.25}
    live.raw["risk"]["exposure"] = {"max_open_positions": 12}
    live.write()
    code, reply = await live.post("/reload")
    assert code == 200 and reply["ok"] and reply["applied"]
    assert reply["changed"] == ["risk.exposure.max_open_positions", "risk.sizing.risk_per_trade_pct"]
    assert [entry.split(":")[0] for entry in reply["loosened"]] == ["risk.exposure.max_open_positions"]
    assert reply["policy_version"] != version
    applied = reply["policy_version"]

    # A structural change needs a restart, and nothing that came with it is applied.
    live.raw["data"]["history_bars"] = 800
    live.raw["risk"]["sizing"] = {"risk_per_trade_pct": 0.9}
    live.write()
    code, reply = await live.post("/reload")
    assert code == 200 and reply["ok"] is False and reply["applied"] is False
    assert reply["blocked"] == ["data.history_bars"] and reply["policy_version"] == applied

    # A file that does not parse is refused and the engine keeps running on what it has.
    live.config_path.write_text("risk: [unclosed", encoding="utf-8")
    code, reply = await live.post("/reload")
    assert code == 200 and reply["ok"] is False and "not valid YAML" in reply["error"]
    status = await live.status()
    assert status["policy_version"] == applied and status["runner"]["stopping"] is None
    # The reduced risk per trade is what new trades are sized with.
    status = await open_trade(live)
    assert status["halt_level"] == "NONE"


async def test_reinstating_a_strategy_that_is_not_quarantined_changes_nothing(launch: Launch) -> None:
    live = await launch()
    assert await live.post("/reinstate", {"strategy_id": "alpha"}) == (200, {"ok": True, "changed": False})
    code, reply = await live.post("/reinstate", {"strategy_id": "nobody"})
    assert code == 400 and "nobody" in reply["error"]


# --------------------------------------------------------------------------- refusing to start


async def test_a_second_engine_on_the_same_data_directory_is_refused(launch: Launch) -> None:
    live = await launch()
    second = LiveApp(live.config_path, env=live.env)
    assert await asyncio.wait_for(second.run(install_signals=False), 10) == EXIT_LOCKED
    # The first one never noticed.
    await open_trade(live)
    assert await live.stop() == EXIT_OK


async def test_an_operating_system_without_file_locks_is_refused_like_a_bad_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Without the lock two engines could write one ledger, so the engine does not start at all."""
    monkeypatch.setitem(sys.modules, "fcntl", None)  # what ``import fcntl`` meets on Windows
    harness = LiveHarness(tmp_path)
    with caplog.at_level(logging.CRITICAL, logger="tradesys.app"):
        code = await asyncio.wait_for(
            LiveApp(harness.config_path, env=harness.env).run(install_signals=False), 10
        )
    # The status that tells the watchdog not to try again.
    assert code == EXIT_CONFIG
    assert "WSL 2 or the container image" in caplog.text
    assert not (harness.data_dir / "state.sqlite").exists()
    assert not (harness.data_dir / "journal").exists()


@pytest.mark.parametrize(
    "env",
    [{}, {"TRADESYS_API_TOKEN": ""}, {"TRADESYS_API_TOKEN": "short"}],
    ids=["unset", "empty", "too-short"],
)
async def test_the_api_cannot_be_started_without_a_proper_token(tmp_path: Path, env: dict[str, str]) -> None:
    harness = LiveHarness(tmp_path)
    code = await asyncio.wait_for(LiveApp(harness.config_path, env=env).run(install_signals=False), 10)
    assert code == EXIT_CONFIG
    # It was refused before any state was created, and the lock was given back.
    assert not (harness.data_dir / "state.sqlite").exists()
    assert not (harness.data_dir / "journal").exists()
    assert lock_is_free(harness)


async def test_with_the_api_disabled_no_token_is_needed(tmp_path: Path) -> None:
    def no_api(raw: dict[str, Any]) -> None:
        raw["control_api"] = {"enabled": False}

    harness = LiveHarness(tmp_path, no_api)
    harness.env = {}
    try:
        await harness.start()
        assert harness.app is not None and harness.app.api is None and harness.app.runner is not None
        # The files in the data directory are then the way in.
        write_kill_file(harness.data_dir / KILL_FILE, "no api", flatten=False)
        halts = harness.app.runner.engine.halts
        await eventually(lambda: halts.is_set(KILL_KEY), what="the kill file to be noticed")
        harness.app.runner.request_stop("test")
        assert await harness.wait_exit() == EXIT_OK
    finally:
        await harness.close()


@pytest.mark.parametrize(
    "text",
    [
        "risk: [unclosed",
        "- just\n- a list\n",
        yaml.safe_dump({**base_config_dict(), "strategies": []}),
        yaml.safe_dump(base_config_dict()) + "risk:\n  kill_switch: maybe\n",
    ],
    ids=["broken-yaml", "not-a-mapping", "no-strategies", "bad-value"],
)
async def test_an_invalid_configuration_exits_with_the_config_code(tmp_path: Path, text: str) -> None:
    path = tmp_path / "system.yaml"
    path.write_text(text, encoding="utf-8")
    code = await asyncio.wait_for(
        LiveApp(path, env={"TRADESYS_API_TOKEN": TOKEN}).run(install_signals=False), 10
    )
    assert code == EXIT_CONFIG
    assert not (tmp_path / "var").exists()  # nothing was touched, not even the lock file


async def test_a_missing_configuration_file_exits_with_the_config_code(tmp_path: Path) -> None:
    app = LiveApp(tmp_path / "nowhere.yaml", env={"TRADESYS_API_TOKEN": TOKEN})
    assert await asyncio.wait_for(app.run(install_signals=False), 10) == EXIT_CONFIG


# --------------------------------------------------------------------------- restarts


async def test_a_restart_picks_up_the_position_and_its_protection(launch: Launch) -> None:
    first = await launch()
    status = await open_trade(first, stop_pips=300.0, target_pips=600.0)
    status = await first.until(lambda s: len(open_orders(s)) == 2, what="both exits resting")
    (before,) = positions(status)
    exits = sorted((o["role"], o["order_id"]) for o in open_orders(status))
    cash = status["books"]["paper"]["cash"]
    assert await first.stop() == EXIT_OK

    second = await launch(start=LATER)
    status = await second.status()
    (after,) = positions(status)
    assert (after["qty"], after["avg_price"], after["stop_loss"], after["take_profit"]) == (
        before["qty"],
        before["avg_price"],
        before["stop_loss"],
        before["take_profit"],
    )
    assert sorted((o["role"], o["order_id"]) for o in open_orders(status)) == exits
    assert status["books"]["paper"]["cash"] == cash
    assert status["books"]["paper"]["unprotected"] == [] and status["halts"] == []
    reconciled = status["books"]["paper"]["reconciliation"]["last"]
    assert reconciled["clean"] is True and reconciled["findings"] == []

    # And the restored position is a position like any other: its strategy can close it.
    second.plan("alpha", "EUR_USD", close_position())
    await second.until(lambda s: not positions(s) and not open_orders(s), what="a flat book")
    assert await second.stop() == EXIT_OK
    assert verify_journal(second.data_dir / "journal") > 0
    assert journal_types(second).count("ENGINE_START") == 2


async def test_state_written_later_than_this_runs_clock_is_refused(launch: Launch) -> None:
    """An accelerated run leaves its state stamped in market time.  Starting again at an earlier
    market time on the same directory would have the breakers, cooldowns and daily counters compare
    against a future that has not happened: refuse, and say that a fresh directory is needed."""
    first = await launch()
    await after_bars(first, 4)  # twenty market minutes
    assert await first.stop() == EXIT_OK

    again = LiveHarness(first.root, start=START)
    code = await asyncio.wait_for(LiveApp(again.config_path, env=again.env).run(install_signals=False), 10)
    assert code == EXIT_CONFIG
    assert lock_is_free(again)
    # A later start on the same state is an ordinary restart.
    later = await launch(start=LATER)
    assert (await later.status())["runner"]["ready"] is True


async def test_a_kill_switch_engaged_before_a_restart_is_still_engaged_after_it(launch: Launch) -> None:
    first = await launch()
    assert (await first.post("/kill", {"reason": "overnight"}))[0] == 200
    assert await first.stop() == EXIT_OK
    second = await launch(start=LATER)
    status = await second.status()
    assert halt_keys(status) == [KILL_KEY] and "overnight" in status["halts"][0]["reason"]


# --------------------------------------------------------------------------- faults


async def test_an_internal_fault_exits_non_zero_and_leaves_a_recoverable_state(
    launch: Launch, monkeypatch: pytest.MonkeyPatch
) -> None:
    live = await launch()
    status = await open_trade(live, stop_pips=300.0)
    (before,) = positions(status)
    assert live.app is not None and live.app.runner is not None

    async def corrupted() -> None:
        raise RuntimeError("ledger invariant violated")

    monkeypatch.setattr(live.app.runner.engine, "on_timer", corrupted)
    assert await live.wait_exit() == EXIT_FAULT
    monkeypatch.undo()

    # The fault is on the record, the audit trail is intact and the lock is free for the restart.
    (fault,) = journal_payloads(live, "ENGINE_FAULT")
    assert "ledger invariant violated" in fault["error"]
    assert verify_journal(live.data_dir / "journal") > 0
    assert lock_is_free(live)

    # The supervisor's restart finds the position and its stop exactly where they were.
    again = await launch(start=LATER)
    status = await again.status()
    (after,) = positions(status)
    assert (after["qty"], after["stop_loss"]) == (before["qty"], before["stop_loss"])
    assert [o["role"] for o in open_orders(status)] == ["STOP_LOSS"]
    assert status["books"]["paper"]["unprotected"] == []


async def test_a_strategy_that_raises_does_not_take_the_process_down(launch: Launch) -> None:
    from tests.engine_helpers import explode

    live = await launch()
    live.plan("alpha", "EUR_USD", explode())
    status = await live.until(
        lambda s: s["strategies"]["alpha"]["faulted"], what="the strategy to be isolated"
    )
    assert "strategy bug" in status["strategies"]["alpha"]["faulted"]
    assert status["runner"]["stopping"] is None and status["strategies"]["beta"]["faulted"] is None
    await after_bars(live, 1)  # and the engine carries on
    assert await live.stop() == EXIT_OK


# --------------------------------------------------------------------------- other feeds, other speeds


def write_replay_bars(directory: Path, config_raw: dict[str, Any], start: datetime, bars: int) -> None:
    from tradesys.config.loader import parse_config

    config = parse_config(config_raw)
    calendar = TradingCalendar(config.sessions, config.system.rollover, NewsCalendar.empty())
    market = SyntheticMarket(config.instrument_map(), Timeframe.M5, calendar, seed=11)
    series: dict[str, list[Any]] = {symbol: [] for symbol in config.instrument_map()}
    for bar in market.bars(start, start + bars * timedelta(minutes=5)):
        series[bar.symbol].append(bar)
    for symbol, rows in series.items():
        assert len(rows) == bars
        write_bars_csv(bar_file(directory, symbol, Timeframe.M5), rows)


async def test_a_replay_runs_through_its_data_once_and_exits_cleanly(launch: Launch, tmp_path: Path) -> None:
    def replay(raw: dict[str, Any]) -> None:
        raw["data"]["feed"] = {"type": "replay", "path": "bars", "speed": 600.0}
        raw["data"]["warmup_base_bars"] = 14

    # Twenty-eight bars: fourteen to warm up on, fourteen (seventy market minutes) to trade.
    first_open = datetime(2026, 3, 10, 2, 0, tzinfo=UTC)
    write_replay_bars(tmp_path / "bars", base_config_dict(), first_open, 28)
    live = await launch(replay)
    status = await live.status()
    assert status["runner"]["feed"] == "replay" and status["counters"]["bars_warmup"] == 42
    # The run's clock starts where the warm-up data ends, not at today's date.
    assert status["ts"].startswith("2026-03-10T03:1")
    # One attempt per bar: the first ones may be refused while the regime is still unknown.
    live.plan("alpha", "EUR_USD", *[buy(300.0)] * 14)
    await live.until(lambda s: bool(positions(s)), what="a position during the replay")

    assert await live.wait_exit(within=60.0) == EXIT_OK
    (stopped,) = journal_payloads(live, "ENGINE_STOP")
    assert "no more data" in stopped["reason"]
    # Every bar of the data was handled before the stop, the last interval included.
    assert live.app is not None and live.app.runner is not None
    assert live.app.runner.counters["bar"] == 3 * 14
    assert journal_types(live).count("FILL") == 1
    assert verify_journal(live.data_dir / "journal") > 0
    store = Store(live.data_dir / "state.sqlite")
    try:
        last = store.last_heartbeat()
        # The state is stamped in the replay's own time, not in today's.
        assert last is not None and last[0].date() == datetime(2026, 3, 10, tzinfo=UTC).date()
    finally:
        store.close()


async def test_an_accelerated_market_inside_the_default_freshness_limits_trades(launch: Launch) -> None:
    """The schema caps the pace so that quotes stay inside the freshness limits.  At a pace it accepts
    with the limits left at their defaults, an entry must not be refused as stale."""

    def default_limits(raw: dict[str, Any]) -> None:
        raw["data"].pop("guard")
        raw["risk"].pop("filters")

    live = await launch(default_limits, speed=120.0, warmup=120)
    live.plan("alpha", "EUR_USD", buy(50.0))
    status = await live.until(lambda s: bool(positions(s)), within=40.0, what="a position at 120x")
    assert status["halts"] == [] and status["data_rejects"] == {}


# --------------------------------------------------------------------------- a real process


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as reply:
            return bool(reply.status == 200)
    except (urllib.error.URLError, OSError):
        return False


def test_sigterm_stops_a_real_engine_process_cleanly(tmp_path: Path) -> None:
    """``tradesys run`` as the service manager starts it: a process of its own, stopped with SIGTERM."""
    port = free_port()

    def real_strategies(raw: dict[str, Any]) -> None:
        raw["strategies"] = base_config_dict()["strategies"]  # the scripted type only exists in tests
        raw["control_api"] = {"enabled": True, "port": port}

    harness = LiveHarness(tmp_path, real_strategies)
    env = {**os.environ, "TRADESYS_API_TOKEN": TOKEN}
    process = subprocess.Popen(
        [sys.executable, "-m", "tradesys", "run", "--config", str(harness.config_path), "--no-log-file"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.monotonic() + 30.0
        while not healthy(port):
            assert process.poll() is None, f"the engine exited early: {process.communicate()[1][-2000:]}"
            assert time.monotonic() < deadline, "the engine did not become healthy"
            time.sleep(0.05)
        beat = read_heartbeat(harness.data_dir / HEARTBEAT_FILE)
        assert beat is not None and beat["pid"] == process.pid
        assert not lock_is_free(harness)

        process.send_signal(signal.SIGTERM)
        _out, err = process.communicate(timeout=30.0)
        assert process.returncode == EXIT_OK, err[-2000:]
    finally:
        if process.poll() is None:
            process.kill()
            process.communicate()
    assert lock_is_free(harness)
    (stopped,) = journal_payloads(harness, "ENGINE_STOP")
    assert "SIGTERM" in stopped["reason"]
    assert verify_journal(harness.data_dir / "journal") > 0
    # The log is one JSON object per line, on stderr.
    import json

    lines = [json.loads(line) for line in err.splitlines() if line.startswith("{")]
    assert lines and all("ts" in line and "level" in line for line in lines)
