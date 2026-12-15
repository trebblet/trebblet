"""Assembly of the live system: a configuration file in, a running engine out."""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from datetime import timedelta
from functools import partial
from pathlib import Path

from tradesys.config.loader import load_config
from tradesys.config.schema import AppConfig, TelegramSinkConfig
from tradesys.core.clock import Clock, SystemClock, VirtualClock
from tradesys.core.errors import ConfigError, JournalCorruption, StoreError, UnsupportedPlatform
from tradesys.core.types import Bar
from tradesys.data.feed import MarketDataFeed
from tradesys.data.paced import replay_feed, replay_start, synthetic_feed
from tradesys.data.replay import load_directory
from tradesys.engine.engine import TradingEngine
from tradesys.engine.runner import EXIT_CONFIG, EXIT_FAULT, EXIT_LOCKED, LiveRunner
from tradesys.engine.venues import require_env
from tradesys.ops.alerts import AlertDispatcher, TelegramSink, build_sinks
from tradesys.ops.control import Controller
from tradesys.ops.control_api import ControlApiServer, api_token
from tradesys.ops.process import LOCK_FILE, AlreadyRunning, ProcessLock
from tradesys.persistence.journal import Journal
from tradesys.persistence.store import Store

log = logging.getLogger("tradesys.app")

#: State stamped further ahead of the clock than this means the clock went backwards.
_CLOCK_TOLERANCE = timedelta(minutes=5)


def _replay_data(config: AppConfig) -> dict[str, list[Bar]]:
    path = config.data.feed.path
    if path is None:  # the schema guarantees it; this keeps the type checker honest
        raise ConfigError("a replay feed needs data.feed.path")
    symbols = [inst.symbol for inst in config.instruments]
    return load_directory(path, symbols, config.data.base_timeframe)


def build_feed(
    config: AppConfig,
    engine: TradingEngine,
    clock: Clock,
    env: Mapping[str, str],
    replay: Mapping[str, list[Bar]] | None,
) -> MarketDataFeed:
    feed = config.data.feed
    if feed.type == "synthetic":
        return synthetic_feed(config, engine.instruments, engine.calendar, clock)
    if feed.type == "replay":
        if replay is None:
            raise ConfigError("replay data was not loaded")
        return replay_feed(
            config, engine.instruments, engine.calendar, clock, replay, replay_start(config, replay)
        )
    from tradesys.data.oanda_feed import OandaFeed
    from tradesys.execution.broker.oanda import REST_HOSTS, OandaClient

    client = OandaClient(
        REST_HOSTS[feed.environment],
        require_env(env, feed.token_env, "OANDA API token for market data"),
        timeout_s=config.execution.request_timeout_s,
    )
    return OandaFeed(
        client=client,
        account_id=require_env(env, feed.account_id_env, "OANDA account id for market data"),
        instruments=engine.instruments,
        timeframe=config.data.base_timeframe,
        clock=clock,
        calendar=engine.calendar,
        cfg=feed,
    )


class LiveApp:
    """Owns the process-level resources of one engine: lock, store, journal, alert delivery."""

    def __init__(self, config_path: Path, *, env: Mapping[str, str] | None = None) -> None:
        self.config_path = config_path
        self._env = os.environ if env is None else env
        self.config: AppConfig | None = None
        self.runner: LiveRunner | None = None
        self.api: ControlApiServer | None = None

    async def run(self, *, install_signals: bool = True) -> int:
        env = self._env
        try:
            config = load_config(self.config_path)
        except ConfigError as exc:
            log.critical("configuration refused: %s", exc)
            return EXIT_CONFIG
        self.config = config
        data_dir = config.system.data_dir
        lock = ProcessLock(data_dir / LOCK_FILE)
        try:
            lock.acquire()
        except AlreadyRunning as exc:
            log.critical("not starting: %s", exc)
            return EXIT_LOCKED
        except UnsupportedPlatform as exc:
            # Nothing a restart could change: the same status as a refused configuration.
            log.critical("not starting: %s", exc)
            return EXIT_CONFIG
        except OSError as exc:
            log.critical("cannot use the data directory %s: %s", data_dir, exc)
            return EXIT_CONFIG
        store: Store | None = None
        journal: Journal | None = None
        try:
            # Everything that can refuse the configuration runs before any state is touched.
            token = api_token(config.control_api, env) if config.control_api.enabled else None
            sinks = build_sinks(config.alerts, env)
            feed_cfg = config.data.feed
            wall = SystemClock()
            clock: Clock = wall
            speed = 1.0
            replay: dict[str, list[Bar]] | None = None
            if feed_cfg.type == "replay":
                replay = _replay_data(config)
                clock = VirtualClock(replay_start(config, replay), feed_cfg.speed)
                speed = feed_cfg.speed
            elif feed_cfg.type == "synthetic" and (feed_cfg.speed != 1.0 or feed_cfg.start is not None):
                clock = VirtualClock(feed_cfg.start, feed_cfg.speed)
                speed = feed_cfg.speed

            store = Store(data_dir / config.persistence.sqlite_file)
            last = store.last_heartbeat()
            if last is not None and last[0] > clock.now() + _CLOCK_TOLERANCE:
                raise ConfigError(
                    f"the state in {data_dir} was last written at {last[0]:%Y-%m-%d %H:%M:%S}Z, which is "
                    f"later than this run's clock ({clock.now():%Y-%m-%d %H:%M:%S}Z). Replays and "
                    "accelerated runs need a fresh system.data_dir; otherwise check the host clock."
                )
            journal = Journal(data_dir / config.persistence.journal_dir, clock, config.persistence.fsync)
            dispatcher = AlertDispatcher(config.alerts, sinks, wall)
            engine = TradingEngine(
                config, clock=clock, store=store, journal=journal, notifier=dispatcher, env=env
            )
            feed = build_feed(config, engine, clock, env, replay)
            runner = LiveRunner(
                engine=engine,
                feed=feed,
                clock=clock,
                data_dir=data_dir,
                config_path=self.config_path,
                dispatcher=dispatcher,
                speed=speed,
                wall=wall,
            )
            controller = Controller(runner)
            if token is not None:
                self.api = ControlApiServer(config.control_api, controller, token)
                runner.add_service("control-api", self.api.serve)
            for sink_cfg, sink in zip(config.alerts.sinks, sinks, strict=True):
                if (
                    isinstance(sink, TelegramSink)
                    and isinstance(sink_cfg, TelegramSinkConfig)
                    and sink_cfg.commands
                ):
                    runner.add_service("telegram-commands", partial(sink.listen, controller.chat_command))
            self.runner = runner
            return await runner.run(install_signals=install_signals)
        except ConfigError as exc:
            log.critical("configuration refused: %s", exc)
            return EXIT_CONFIG
        except JournalCorruption as exc:
            # A broken audit trail needs a human, not a restart loop.
            log.critical("audit journal is corrupt: %s", exc)
            return EXIT_CONFIG
        except StoreError as exc:
            log.critical("state store failure: %s", exc)
            return EXIT_FAULT
        finally:
            if journal is not None:
                journal.close()
            if store is not None:
                store.close()
            lock.release()


async def run_live(
    config_path: Path, *, env: Mapping[str, str] | None = None, install_signals: bool = True
) -> int:
    return await LiveApp(config_path, env=env).run(install_signals=install_signals)
