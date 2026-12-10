"""Operate the tradesys trading system: run it, research with it, control it, audit it.

``tradesys <command> --config FILE``.  Commands fall into four groups:

* run:       ``run``, ``watchdog``
* research:  ``backtest``, ``walk-forward``, ``gen-data``, ``fetch-history``
* operate:   ``status``, ``health``, ``kill``, ``halt``, ``resume``, ``flatten``,
             ``reload``, ``reinstate``, ``stop``, ``emergency``
* audit:     ``validate-config``, ``verify-journal``, ``promotion-check``, ``project``
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import dataclasses
import json
import logging
import os
import re
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import aiohttp

from tradesys import __version__
from tradesys.config.loader import config_hash, load_config
from tradesys.config.schema import AppConfig, OandaVenueConfig, PaperVenueConfig
from tradesys.core.clock import SimClock, SystemClock
from tradesys.core.errors import ConfigError, JournalCorruption, TradesysError
from tradesys.core.serde import dumps
from tradesys.core.timeutil import parse_ts
from tradesys.core.types import Bar, RolloutStage
from tradesys.engine.runner import EXIT_CONFIG, EXIT_OK

EXIT_ERROR = 1

#: A following projector reports equity snapshots that arrived on their own this often.
_PROJECT_REPORT_EVERY_S = 600.0


def _out(text: str = "") -> None:
    sys.stdout.write(text + "\n")


def _err(text: str) -> None:
    sys.stderr.write(text + "\n")


def _timestamp(value: str) -> datetime:
    """An instant given on the command line: a date, or ISO-8601 with a time zone."""
    text = value.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        text += "T00:00:00Z"  # a plain date is midnight UTC
    try:
        float(text)
    except ValueError:
        try:
            return parse_ts(text)
        except ValueError as exc:
            reason = str(exc)
    else:
        reason = "a bare number is not accepted as a time"
    raise argparse.ArgumentTypeError(f"{reason} - write it like 2026-03-10 or 2026-03-10T09:00:00Z")


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a whole number") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {number}")
    return number


def _positive_seconds(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{value!r} is not a number") from None
    if not 0.0 < number < float("inf"):
        raise argparse.ArgumentTypeError(f"must be a positive number of seconds, got {value}")
    return number


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------


def deep_validate(config: AppConfig, env: Mapping[str, str]) -> tuple[list[str], list[str], dict[str, Any]]:
    """Checks beyond the schema.  Returns ``(errors, warnings, facts)``.

    Builds a throw-away engine on simulated venues, which exercises exactly the
    construction path a real start takes: strategy parameters, the news calendar,
    venue compatibility.  Nothing is contacted and nothing is written.
    """
    from tradesys.engine.engine import TradingEngine
    from tradesys.engine.venues import LIVE_ACK_ENV, LIVE_ACK_VALUE, backtest_adapter_factory
    from tradesys.ops.alerts import NullNotifier, build_sinks
    from tradesys.ops.control_api import api_token
    from tradesys.persistence.journal import MemoryJournal
    from tradesys.persistence.store import Store

    errors: list[str] = []
    warnings: list[str] = []
    facts: dict[str, Any] = {}
    clock = SimClock(SystemClock().now())
    store = Store(":memory:", durable=False)
    try:
        engine = TradingEngine(
            config,
            clock=clock,
            store=store,
            journal=MemoryJournal(clock),
            notifier=NullNotifier(),
            adapter_factory=backtest_adapter_factory,
            env=env,
        )
    except TradesysError as exc:
        store.close()
        return [str(exc)], warnings, facts
    try:
        need = engine.required_warmup_bars()
        facts["warmup_needed"] = need
        if need > config.data.warmup_base_bars:
            errors.append(
                f"strategies and regimes need {need} base bars of history but data.warmup_base_bars is "
                f"{config.data.warmup_base_bars}"
            )
        for sid, strategy in sorted(engine.strategies.items()):
            for timeframe, bars in strategy.required_history().items():
                if bars > config.data.history_bars:
                    errors.append(
                        f"strategy {sid} needs {bars} {timeframe.value} bars but data.history_bars keeps only "
                        f"{config.data.history_bars}"
                    )
        if engine.calendar.news.is_stale(clock.now()):
            warnings.append("the news calendar does not cover today: news blackouts cannot be applied")
        if config.news.calendar_file is None:
            warnings.append("no news calendar is configured: NEWS_BLACKOUT is never raised")
    finally:
        store.close()

    # Things that depend on this machine's environment are warnings: a config can be
    # validated on a workstation that (rightly) holds no production secrets.
    for label, check in (
        ("alerts", lambda: build_sinks(config.alerts, env)),
        ("control_api", lambda: api_token(config.control_api, env) if config.control_api.enabled else None),
    ):
        try:
            check()
        except ConfigError as exc:
            warnings.append(f"{label}: {exc}")
    for mode in config.active_modes():
        book = config.books.get(mode)
        if book is None or not isinstance(book.venue, OandaVenueConfig):
            continue
        for name in (book.venue.account_id_env, book.venue.token_env):
            if not env.get(name, "").strip():
                warnings.append(f"books.{mode.value}: environment variable {name} is not set here")
        if book.venue.environment == "live":
            if env.get(LIVE_ACK_ENV, "") != LIVE_ACK_VALUE:
                warnings.append(
                    f"books.{mode.value} is a REAL-MONEY account: starting needs {LIVE_ACK_ENV}={LIVE_ACK_VALUE}"
                )
            else:
                warnings.append(
                    f"books.{mode.value} is a REAL-MONEY account and live trading is acknowledged"
                )
    if config.data.feed.type == "oanda":
        for name in (config.data.feed.account_id_env, config.data.feed.token_env):
            if not env.get(name, "").strip():
                warnings.append(f"data.feed: environment variable {name} is not set here")
    if config.risk.kill_switch != "off":
        warnings.append(f"risk.kill_switch is '{config.risk.kill_switch}': the system will start halted")
    return errors, warnings, facts


def cmd_validate(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    errors, warnings, facts = deep_validate(config, os.environ)
    _out(f"{config.system.name}: policy version {config_hash(config)}")
    _out(f"  data dir   {config.system.data_dir}")
    _out(
        f"  feed       {config.data.feed.type}, base {config.data.base_timeframe.value}, "
        f"timeframes {', '.join(t.value for t in config.data.all_timeframes)}"
    )
    for mode in config.active_modes():
        book = config.books.get(mode)
        venue: str = "?" if book is None else book.venue.type
        if book is not None and isinstance(book.venue, OandaVenueConfig):
            venue = f"oanda {book.venue.environment}"
        _out(f"  book       {mode.value}: {venue}")
    for strategy in config.strategies:
        state = "" if strategy.enabled else " (disabled)"
        _out(
            f"  strategy   {strategy.id}: {strategy.type} {strategy.mode.value}/{strategy.stage.value} "
            f"{strategy.timeframe.value} {', '.join(sorted(strategy.symbols))} "
            f"weight {strategy.capital_weight:g}{state}"
        )
    if "warmup_needed" in facts:
        _out(
            f"  warm-up    {facts['warmup_needed']} base bars needed, {config.data.warmup_base_bars} requested"
        )
    for warning in warnings:
        _out(f"  WARNING    {warning}")
    for error in errors:
        _out(f"  ERROR      {error}")
    _out("configuration is valid" if not errors else f"configuration is NOT usable: {len(errors)} error(s)")
    return EXIT_OK if not errors else EXIT_CONFIG


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


def _logging(args: argparse.Namespace, config: AppConfig | None, name: str) -> None:
    from tradesys.ops.logging_setup import setup_logging

    file = None
    if config is not None and not args.no_log_file:
        file = config.system.data_dir / "logs" / f"{name}.log"
    setup_logging(args.log_level, json_format=args.log_format == "json", file=file)


def cmd_run(args: argparse.Namespace) -> int:
    from tradesys.app import run_live

    try:
        config: AppConfig | None = load_config(args.config)
    except ConfigError:
        config = None  # run_live reports it; logging still needs setting up
    _logging(args, config, "engine")
    return asyncio.run(run_live(args.config))


def cmd_watchdog(args: argparse.Namespace) -> int:
    from tradesys.ops.alerts import AlertDispatcher, build_sinks
    from tradesys.ops.watchdog import Watchdog

    config = load_config(args.config)
    _logging(args, config, "watchdog")
    dispatcher = AlertDispatcher(config.alerts, build_sinks(config.alerts), SystemClock())
    command = [sys.executable, "-m", "tradesys", "run", "--config", str(args.config)]
    command += ["--log-level", args.log_level, "--log-format", args.log_format]

    async def main() -> int:
        watchdog = Watchdog(config, args.config, env=os.environ, command=command, dispatcher=dispatcher)
        try:
            return await watchdog.run()
        finally:
            await dispatcher.close()

    return asyncio.run(main())


# ---------------------------------------------------------------------------
# research
# ---------------------------------------------------------------------------


def _research_logging(level: str) -> None:
    """A research run prints a report.  What the simulated engine warns about on the way
    (halts raised, orders rejected) is the simulation doing its job, and is in the report
    and the journal; on the terminal it is shown only on request."""
    logging.getLogger("tradesys").setLevel(level)
    if logging.getLevelName(level) < logging.WARNING:
        logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


def _load_bars(config: AppConfig, directory: Path | None) -> dict[str, list[Bar]]:
    from tradesys.data.replay import load_directory

    source = directory or config.backtest.data_dir
    symbols = sorted({symbol for s in config.enabled_strategies() for symbol in s.symbols})
    return load_directory(source, symbols, config.data.base_timeframe)


def _progress(label: str) -> Any:
    state = {"last": -1}

    def report(ts: datetime, done: int, total: int) -> None:
        pct = int(done * 20 / total) if total else 20
        if pct != state["last"] and sys.stderr.isatty():
            state["last"] = pct
            sys.stderr.write(f"\r{label}: {pct * 5:3d}%  {ts:%Y-%m-%d}")
            sys.stderr.flush()
            if pct == 20:
                sys.stderr.write("\n")

    return report


def cmd_backtest(args: argparse.Namespace) -> int:
    from tradesys.backtest.report import render_text, write_report
    from tradesys.backtest.runner import run_backtest

    config = load_config(args.config)
    _research_logging(args.log_level)
    data = _load_bars(config, args.data)
    result = asyncio.run(
        run_backtest(
            config,
            data,
            start=args.start,
            end=args.end,
            journal_dir=args.out / "journal" if args.out and args.journal else None,
            stage=RolloutStage.FULL if args.full_stage else None,
            progress=_progress("backtest"),
        )
    )
    _out(render_text(result))
    if args.out:
        files = write_report(result, args.out)
        _out(f"\nreport written to {args.out} ({', '.join(p.name for p in files)})")
    return EXIT_OK


def cmd_walk_forward(args: argparse.Namespace) -> int:
    from tradesys.backtest.walkforward import WalkForwardSpec, render_walk_forward, walk_forward

    config = load_config(args.config)
    _research_logging(args.log_level)
    spec = WalkForwardSpec.load(args.spec)
    data = _load_bars(config, args.data)
    result = asyncio.run(walk_forward(config, data, spec, start=args.start, end=args.end))
    text = render_walk_forward(result)
    _out(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "walk_forward.txt").write_text(text + "\n", encoding="utf-8")
    return EXIT_OK


def cmd_gen_data(args: argparse.Namespace) -> int:
    from tradesys.data.replay import bar_file, write_bars_csv
    from tradesys.data.sessions import NewsCalendar, TradingCalendar
    from tradesys.data.synthetic import SyntheticMarket

    config = load_config(args.config)
    instruments = config.instrument_map()
    calendar = TradingCalendar(config.sessions, config.system.rollover, NewsCalendar.empty())
    base = config.data.base_timeframe
    end = args.end or SystemClock().now().replace(minute=0, second=0, microsecond=0)
    market = SyntheticMarket(instruments, base, calendar, seed=args.seed)
    series: dict[str, list[Bar]] = {symbol: [] for symbol in instruments}
    for bar in market.bars(end - timedelta(days=args.days), end):
        series[bar.symbol].append(bar)
    for symbol, bars in sorted(series.items()):
        path = bar_file(args.out, symbol, base)
        _out(f"{path}: {write_bars_csv(path, bars)} bars")
    _out("synthetic data exercises the machinery; results on it say nothing about profitability")
    return EXIT_OK


def cmd_fetch_history(args: argparse.Namespace) -> int:
    from tradesys.data.oanda_feed import OandaFeed
    from tradesys.data.replay import bar_file, write_bars_csv
    from tradesys.data.sessions import NewsCalendar, TradingCalendar
    from tradesys.engine.venues import require_env
    from tradesys.execution.broker.oanda import REST_HOSTS, OandaClient

    config = load_config(args.config)
    feed_cfg = config.data.feed
    instruments = config.instrument_map()
    base = config.data.base_timeframe
    clock = SystemClock()

    async def main() -> int:
        client = OandaClient(
            REST_HOSTS[feed_cfg.environment],
            require_env(os.environ, feed_cfg.token_env, "OANDA API token"),
            timeout_s=30.0,
        )
        feed = OandaFeed(
            client=client,
            account_id=require_env(os.environ, feed_cfg.account_id_env, "OANDA account id"),
            instruments=instruments,
            timeframe=base,
            clock=clock,
            calendar=TradingCalendar(config.sessions, config.system.rollover, NewsCalendar.empty()),
            cfg=feed_cfg,
        )
        try:
            for symbol in sorted(instruments):
                bars = await feed.history(symbol, base, args.bars)
                path = bar_file(args.out, symbol, base)
                _out(f"{path}: {write_bars_csv(path, bars)} bars")
        finally:
            await feed.close()
        return EXIT_OK

    return asyncio.run(main())


# ---------------------------------------------------------------------------
# operate
# ---------------------------------------------------------------------------


class _NotTheEngine(Exception):
    """Something answered on the control port, but not with what the engine sends."""


def api_url(config: AppConfig, command: str) -> str:
    """Where the engine's control API listens, as seen from this machine."""
    host = config.control_api.host
    if host in ("0.0.0.0", ""):
        host = "127.0.0.1"  # bound to every address: reach it over loopback
    elif host == "::":
        host = "::1"
    if ":" in host:
        host = f"[{host}]"  # an IPv6 literal needs brackets inside a URL
    return f"http://{host}:{config.control_api.port}/{command}"


async def _api(
    config: AppConfig, method: str, command: str, body: Mapping[str, Any] | None = None
) -> tuple[int, Any]:
    from tradesys.ops.control_api import api_token

    token = api_token(config.control_api, os.environ)
    url = api_url(config, command)
    timeout = aiohttp.ClientTimeout(total=60.0 if command == "flatten" else 15.0)
    async with (
        aiohttp.ClientSession(timeout=timeout) as session,
        session.request(method, url, json=body, headers={"Authorization": f"Bearer {token}"}) as response,
    ):
        try:
            text = await response.text()
            payload = json.loads(text) if text.strip() else None
        except ValueError:
            raise _NotTheEngine(
                f"unexpected reply from {url} (HTTP {response.status}, not JSON): "
                "something other than the engine is answering on that port"
            ) from None
        return response.status, payload


def _call(
    config: AppConfig, method: str, command: str, body: Mapping[str, Any] | None = None
) -> tuple[int, Any]:
    """``(http status, payload)``; status 0 means the engine could not be reached."""
    if not config.control_api.enabled:
        return 0, {"error": "control_api is disabled in the configuration"}
    try:
        return asyncio.run(_api(config, method, command, body))
    except (ConfigError, _NotTheEngine) as exc:
        return 0, {"error": str(exc)}
    except (aiohttp.ClientError, TimeoutError, OSError) as exc:
        return 0, {"error": f"engine not reachable: {type(exc).__name__}: {exc}"}


def _report(status: int, payload: Any) -> int:
    if status == 200:
        _out(dumps(payload, indent=2))
        return EXIT_OK if not isinstance(payload, dict) or payload.get("ok", True) else EXIT_ERROR
    detail = payload.get("error") if isinstance(payload, dict) else payload
    _err(f"refused ({status}): {detail}" if status else str(detail))
    return EXIT_ERROR


def _print_summary(summary: Mapping[str, Any]) -> None:
    market = "open" if summary.get("market_open") else "closed"
    _out(
        f"{summary['system']}  safe mode {summary['halt_level']}  market {market}  policy {summary['policy_version']}"
    )
    for halt in summary.get("halts", []):
        _out(f"  HALT {halt['key']} [{halt['level']}] {halt['reason']}")
    for name, book in summary.get("books", {}).items():
        venue = "" if book.get("venue_healthy", True) else "  VENUE DOWN"
        _out(f"  book {name}: equity {book['equity']}  open positions {book['open_positions']}{venue}")
    for sid, health in summary.get("strategies", {}).items():
        _out(f"  strategy {sid}: {health}")


def _heartbeat(config: AppConfig) -> tuple[dict[str, Any] | None, float | None, Any]:
    """The heartbeat file, its age in seconds (None: it carries no usable time), the safe mode."""
    from tradesys.ops.process import HEARTBEAT_FILE, read_heartbeat

    heartbeat = read_heartbeat(config.system.data_dir / HEARTBEAT_FILE)
    if heartbeat is None:
        return None, None, None
    try:
        age: float | None = (SystemClock().now() - parse_ts(str(heartbeat["wall_ts"]))).total_seconds()
    except (KeyError, ValueError):
        age = None
    engine = heartbeat.get("engine")
    return heartbeat, age, engine.get("halt_level") if isinstance(engine, dict) else None


def cmd_status(args: argparse.Namespace) -> int:
    from tradesys.ops.process import KILL_FILE as KILL
    from tradesys.ops.process import read_kill_file

    config = load_config(args.config)
    status, payload = _call(config, "GET", "status" if args.json else "summary")
    if status == 200 and isinstance(payload, dict):
        try:
            if args.json:
                _out(dumps(payload, indent=2))
            else:
                _print_summary(payload)
            return EXIT_OK
        except (KeyError, TypeError, AttributeError):
            payload = {"error": f"{api_url(config, '')} answered, but not with an engine status"}
    _err(str(payload.get("error") if isinstance(payload, dict) else payload))
    # The engine cannot be asked: say what its files tell.
    heartbeat, age, mode = _heartbeat(config)
    if heartbeat is None:
        _err("no heartbeat file: the engine has not run from this data directory")
    elif age is None:
        _err("the heartbeat file is unreadable")
    else:
        _err(f"last heartbeat {age:.0f}s ago (pid {heartbeat.get('pid')}), safe mode {mode}")
    if read_kill_file(config.system.data_dir / KILL) is not None:
        _err(f"kill file present: {config.system.data_dir / KILL}")
    return EXIT_ERROR


def cmd_health(args: argparse.Namespace) -> int:
    """Liveness for probes: succeeds only while the engine's core loop is turning.

    It reads the heartbeat file and nothing else, so it needs no token and still answers
    when the control API is disabled or unreachable.
    """
    config = load_config(args.config)
    heartbeat, age, mode = _heartbeat(config)
    if heartbeat is None:
        _err("no heartbeat: the engine is not running from this data directory, or is still starting")
        return EXIT_ERROR
    if age is None:
        _err("unreadable heartbeat")
        return EXIT_ERROR
    line = f"heartbeat {age:.0f}s old (pid {heartbeat.get('pid')}), safe mode {mode}"
    if age > config.watchdog.heartbeat_timeout_s:
        _err(f"{line}: STALE, the limit is {config.watchdog.heartbeat_timeout_s:g}s")
        return EXIT_ERROR
    _out(line)
    return EXIT_OK


def cmd_kill(args: argparse.Namespace) -> int:
    from tradesys.ops.process import KILL_FILE, write_kill_file

    config = load_config(args.config)
    path = config.system.data_dir / KILL_FILE
    # The file first: it works with the engine down and survives every restart.  Failing to
    # write it must not keep us from telling a running engine.
    try:
        write_kill_file(path, args.reason, flatten=args.flatten)
    except OSError as exc:
        written = False
        _err(f"COULD NOT WRITE THE KILL FILE {path}: {type(exc).__name__}: {exc}")
    else:
        written = True
        _out(f"kill file written: {path}")
    status, payload = _call(config, "POST", "kill", {"reason": args.reason, "flatten": args.flatten})
    if status == 200:
        _out("engine confirmed: kill switch engaged" + (" (flattening)" if args.flatten else ""))
        if not written:
            _err("without the kill file the engine stays halted, but remove the cause before relying on it")
        return EXIT_OK
    detail = payload.get("error") if isinstance(payload, dict) else payload
    if not written:
        _err(f"KILL SWITCH NOT ENGAGED: no kill file, and the engine did not confirm ({detail})")
        return EXIT_ERROR
    if not config.control_api.enabled:
        # Nothing to ask: the file is the whole mechanism, and it is in place.
        _out("the control API is disabled: a running engine reads the kill file within a second")
        return EXIT_OK
    _err(
        f"engine did not confirm ({detail}); "
        "the kill file takes effect within a second if it is running, and at its next start otherwise"
    )
    return EXIT_ERROR


def cmd_halt(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    body = {"scope": args.scope, "target": args.target or "", "reason": args.reason, "level": args.level}
    return _report(*_call(config, "POST", "halt", body))


def cmd_resume(args: argparse.Namespace) -> int:
    from tradesys.ops.process import KILL_FILE

    config = load_config(args.config)
    path = config.system.data_dir / KILL_FILE
    if args.remove_kill_file and path.exists():
        path.unlink()
        _out(f"removed {path}")
        # Give the engine's file watcher a moment to notice before asking it to resume.
        time.sleep(1.0)
    return _report(*_call(config, "POST", "resume", {"key": args.key or ""}))


def cmd_flatten(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    body = {"reason": args.reason, "book": args.book or "", "strategy_id": args.strategy or ""}
    return _report(*_call(config, "POST", "flatten", body))


def cmd_reload(args: argparse.Namespace) -> int:
    return _report(*_call(load_config(args.config), "POST", "reload", {}))


def cmd_reinstate(args: argparse.Namespace) -> int:
    body = {"strategy_id": args.strategy, "probation": not args.no_probation}
    return _report(*_call(load_config(args.config), "POST", "reinstate", body))


def cmd_stop(args: argparse.Namespace) -> int:
    return _report(*_call(load_config(args.config), "POST", "stop", {"reason": args.reason}))


def cmd_emergency(args: argparse.Namespace) -> int:
    from tradesys.ops.emergency import run_emergency
    from tradesys.ops.process import KILL_FILE, read_kill_file

    config = load_config(args.config)
    reports = asyncio.run(run_emergency(config, flatten=args.flatten, reason=args.reason, env=os.environ))
    path = config.system.data_dir / KILL_FILE
    engaged = read_kill_file(path) is not None
    if engaged:
        _out(f"kill file in place: {path}")
    else:
        _err(f"THE KILL FILE COULD NOT BE WRITTEN ({path}): an engine that starts now will trade")
    if not reports:
        _out("no real venue to secure: nothing to do beyond the kill file")
    for report in reports:
        _out(report.text())
    return EXIT_OK if engaged and all(r.ok for r in reports) else EXIT_ERROR


# ---------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------


def cmd_verify_journal(args: argparse.Namespace) -> int:
    from tradesys.persistence.journal import verify_journal

    directory = args.dir
    if directory is None:
        config = load_config(args.config)
        directory = config.system.data_dir / config.persistence.journal_dir
    if not directory.is_dir():
        _err(f"no journal directory at {directory}")
        return EXIT_ERROR
    try:
        count = verify_journal(directory)
    except JournalCorruption as exc:
        _err(f"JOURNAL CORRUPT: {exc}")
        return EXIT_ERROR
    _out(f"{directory}: {count} records, hash chain intact")
    return EXIT_OK


def cmd_project(args: argparse.Namespace) -> int:
    import signal
    import threading

    from tradesys.persistence.projection import Projector, connect

    config = load_config(args.config)
    name = config.persistence.postgres_dsn_env
    if name is None:
        _err("persistence.postgres_dsn_env is not set: it names the variable that holds the PostgreSQL DSN")
        return EXIT_CONFIG
    dsn = os.environ.get(name, "").strip()
    if not dsn:
        _err(f"environment variable {name} (PostgreSQL DSN) is not set")
        return EXIT_CONFIG
    try:
        import psycopg
    except ImportError:
        _err("the PostgreSQL projection needs the psycopg driver: pip install 'tradesys[postgres]'")
        return EXIT_CONFIG

    # Another journal (a backtest's, an archive) has no state store beside it to read equity from.
    journal_dir = args.journal or config.system.data_dir / config.persistence.journal_dir
    store_path = None if args.journal else config.system.data_dir / config.persistence.sqlite_file
    system = args.system or config.system.name
    if not journal_dir.is_dir():
        _err(f"no journal at {journal_dir}")
        return EXIT_ERROR

    stop = threading.Event()
    if args.follow:
        for signum in (signal.SIGTERM, signal.SIGINT):
            signal.signal(signum, lambda *_: stop.set())
    conn: Any = None
    projector: Projector | None = None
    delay = args.interval
    quiet_equity_rows = 0
    reported_at = time.monotonic()
    try:
        while True:
            try:
                if conn is None or projector is None:
                    conn = connect(dsn)
                    projector = Projector(conn, journal_dir, system=system, store_path=store_path)
                    projector.ensure_schema()
                result = projector.run_once()
                delay = args.interval
                # Equity snapshots arrive all day long.  A follower reports them together with
                # the next journal records, or in a batch, so its log shows what happened.
                quiet_equity_rows += result.equity_rows
                due = quiet_equity_rows and time.monotonic() - reported_at >= _PROJECT_REPORT_EVERY_S
                if not args.follow or result.records or result.skipped or due:
                    _out(f"{system}: {dataclasses.replace(result, equity_rows=quiet_equity_rows).text()}")
                    quiet_equity_rows = 0
                    reported_at = time.monotonic()
            except psycopg.Error as exc:
                # The database being away is an ordinary condition: the journal keeps everything,
                # and the cursor says where to continue.
                if not args.follow:
                    _err(f"PostgreSQL: {type(exc).__name__}: {exc}".strip())
                    return EXIT_ERROR
                delay = min(max(delay, 1.0) * 2.0, 60.0)
                _err(f"PostgreSQL unavailable ({type(exc).__name__}); retrying in {delay:.0f}s")
                if conn is not None:
                    with contextlib.suppress(Exception):
                        conn.close()
                conn = projector = None
            if not args.follow or stop.wait(delay):
                return EXIT_OK
    finally:
        if conn is not None:
            with contextlib.suppress(Exception):
                conn.close()


def cmd_promotion_check(args: argparse.Namespace) -> int:
    from tradesys.ops.promotion import evaluate_gate, next_gate, render_gate
    from tradesys.persistence.store import Store

    config = load_config(args.config)
    known = sorted(strategy.id for strategy in config.strategies)
    if args.strategy and args.strategy not in known:
        _err(f"unknown strategy {args.strategy!r}; configured: {', '.join(known)}")
        return EXIT_ERROR
    path = config.system.data_dir / config.persistence.sqlite_file
    if not path.exists():
        _err(f"no state store at {path}: nothing has been recorded yet")
        return EXIT_ERROR
    expected = {inst.symbol: inst.sim.slippage_pips for inst in config.instruments}
    store = Store(path)
    all_passed = True
    try:
        for strategy in config.strategies:
            if args.strategy and strategy.id != args.strategy:
                continue
            gate_name, step = next_gate(strategy)
            if gate_name is None:
                _out(f"{strategy.id}: {step}")
                continue
            book = strategy.mode.value
            curve = store.equity_curve(book)
            # Without a recorded equity the reference is what the simulator started with; a
            # real account's balance is not known here (0: percentages are then undefined).
            book_cfg = config.books.get(strategy.mode)
            venue = None if book_cfg is None else book_cfg.venue
            started_with = float(venue.starting_cash) if isinstance(venue, PaperVenueConfig) else 0.0
            equity = float(curve[-1][1]) if curve else started_with
            result = evaluate_gate(
                strategy,
                config.rollout.gates[gate_name],
                gate_name,
                step,
                store.trades(book=book, strategy_id=strategy.id),
                store.order_status_counts(book, strategy.id),
                expected,
                equity,
            )
            all_passed = all_passed and result.passed
            _out(render_gate(result))
    finally:
        store.close()
    _out("\nPromotion is a configuration change made by a person; this report only supplies the evidence.")
    return EXIT_OK if all_passed else EXIT_ERROR


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tradesys", description=__doc__.split("\n\n")[0])
    parser.add_argument("--version", action="version", version=f"tradesys {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    def add(name: str, func: Any, help_text: str, *, config: bool = True) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text, description=help_text)
        if config:
            p.add_argument("-c", "--config", type=Path, required=True, help="configuration file (YAML)")
        p.set_defaults(func=func)
        return p

    def research_args(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--log-level",
            default="ERROR",
            choices=["DEBUG", "INFO", "WARNING", "ERROR"],
            help="what the simulated engine logs to the terminal (default: errors only)",
        )

    def logging_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
        p.add_argument("--log-format", default="json", choices=["json", "text"])
        p.add_argument("--no-log-file", action="store_true", help="log to stderr only")

    add("validate-config", cmd_validate, "validate a configuration without starting anything")
    logging_args(add("run", cmd_run, "run the trading engine in the foreground"))
    logging_args(add("watchdog", cmd_watchdog, "supervise the engine: start it, watch it, restart it"))

    p = add("backtest", cmd_backtest, "replay historical bars through the production engine")
    p.add_argument(
        "--data", type=Path, help="directory of <SYMBOL>_<TF>.csv files (default: backtest.data_dir)"
    )
    p.add_argument("--start", type=_timestamp, help="first decision time (a date, or ISO-8601 with zone)")
    p.add_argument("--end", type=_timestamp, help="last bar close (a date, or ISO-8601 with zone)")
    p.add_argument("--out", type=Path, help="write summary.json, report.txt, trades.csv, equity_*.csv here")
    p.add_argument("--journal", action="store_true", help="also keep the run's audit journal under --out")
    p.add_argument("--full-stage", action="store_true", help="ignore guarded-stage scaling (research)")
    research_args(p)

    p = add("walk-forward", cmd_walk_forward, "rolling parameter selection scored on unseen data")
    p.add_argument("--spec", type=Path, required=True, help="walk-forward study (YAML)")
    p.add_argument("--data", type=Path)
    p.add_argument("--start", type=_timestamp)
    p.add_argument("--end", type=_timestamp)
    p.add_argument("--out", type=Path)
    research_args(p)

    p = add("gen-data", cmd_gen_data, "write synthetic bar files (for exercising the machinery only)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--days", type=_positive_int, default=60)
    p.add_argument("--end", type=_timestamp, help="end of the generated period (default: the current hour)")
    p.add_argument("--seed", type=int, default=7)

    p = add("fetch-history", cmd_fetch_history, "download closed bars from OANDA into bar files")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bars", type=_positive_int, default=20_000)

    add("health", cmd_health, "exit 0 while the engine's heartbeat is fresh (for probes; needs no token)")

    p = add("status", cmd_status, "show the running engine's state")
    p.add_argument("--json", action="store_true", help="full status as JSON")

    p = add("kill", cmd_kill, "engage the kill switch (works with the engine down)")
    p.add_argument("--flatten", action="store_true", help="also close every position")
    p.add_argument("--reason", default="operator")

    p = add("halt", cmd_halt, "stop new entries for the system, a book, a strategy or a symbol")
    p.add_argument("--scope", default="global", choices=["global", "book", "strategy", "symbol"])
    p.add_argument("--target", help="book name, strategy id or symbol")
    p.add_argument("--level", default="entries", choices=["entries", "emergency", "flatten"])
    p.add_argument("--reason", default="operator")

    p = add("resume", cmd_resume, "clear the kill switch and operator halts, or one halt by key")
    p.add_argument("--key", help="clear this halt only (see status)")
    p.add_argument("--remove-kill-file", action="store_true", help="delete the kill file first")

    p = add("flatten", cmd_flatten, "close positions now without halting")
    p.add_argument("--book")
    p.add_argument("--strategy")
    p.add_argument("--reason", default="operator")

    add("reload", cmd_reload, "hot-reload risk policy and strategy parameters from the config file")

    p = add("reinstate", cmd_reinstate, "lift a strategy's health quarantine")
    p.add_argument("--strategy", required=True)
    p.add_argument("--no-probation", action="store_true", help="straight back to full size")

    p = add("stop", cmd_stop, "stop the engine cleanly (the watchdog will not restart it)")
    p.add_argument("--reason", default="operator")

    p = add(
        "emergency", cmd_emergency, "secure the venue directly: kill file, cancel entries, optionally flatten"
    )
    p.add_argument("--flatten", action="store_true")
    p.add_argument("--reason", default="operator emergency")

    p = add("verify-journal", cmd_verify_journal, "verify the audit journal's hash chain", config=False)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("-c", "--config", type=Path)
    group.add_argument("--dir", type=Path, help="journal directory")

    p = add("promotion-check", cmd_promotion_check, "measure recorded results against the rollout gates")
    p.add_argument("--strategy", help="only this strategy")

    p = add("project", cmd_project, "mirror the audit journal into PostgreSQL for analysis")
    p.add_argument(
        "--follow", action="store_true", help="keep running and project new records as they appear"
    )
    p.add_argument(
        "--interval", type=_positive_seconds, default=5.0, help="seconds between passes with --follow"
    )
    p.add_argument("--journal", type=Path, help="project this journal directory instead (e.g. a backtest's)")
    p.add_argument("--system", help="name to store the records under (default: system.name)")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        code: int = args.func(args)
    except ConfigError as exc:
        _err(str(exc))
        return EXIT_CONFIG
    except TradesysError as exc:
        _err(f"{type(exc).__name__}: {exc}")
        return EXIT_ERROR
    except OSError as exc:  # a file that cannot be read or written: say which, without a traceback
        _err(f"{type(exc).__name__}: {exc}")
        return EXIT_ERROR
    except KeyboardInterrupt:
        return 130
    return code


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
