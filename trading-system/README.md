# tradesys

A hands-free, multi-symbol, multi-strategy trading system built around one rule: **strategies
propose, a single risk engine decides, a single order manager executes, and everything that
happens is written down before it is acted on.**

> **Read this first.** This is a reference implementation that has never traded real money.
> It has been run end to end on simulated venues only; the OANDA adapter is tested against a
> local fake of the API, not against OANDA. None of the shipped strategies is claimed to be
> profitable. Do not connect it to a funded account before completing the practice-account
> checklist in [docs/deployment.md](docs/deployment.md). Nothing here is financial advice.

## What is in the box

| Brief | Where |
|---|---|
| 1. Architecture and event flow | [docs/architecture.md](docs/architecture.md) |
| 2. Project structure and technology choices | [docs/project-structure.md](docs/project-structure.md) |
| 3. Schemas and state machines | [docs/schemas-and-state-machines.md](docs/schemas-and-state-machines.md) |
| 4. Reference implementation | [src/tradesys/](src/tradesys/), tests in [tests/](tests/) |
| 5. Configuration and risk policy | [config/system.example.yaml](config/system.example.yaml) |
| 6. Deployment, testing and rollout checklist | [docs/deployment.md](docs/deployment.md), [deploy/](deploy/) |

| Module | Code |
|---|---|
| A. Market data and regimes | `data/` (integrity guard, bar aggregation, sessions, news blackouts, feeds), `regime/` |
| B. Strategies (intelligence, no authority) | `strategies/`: trend following, mean reversion, session breakout |
| C. Risk engine (authority) | `risk/`: eleven gates, sizing, exposure caps, breakers, halts, correlation stress, health scoring |
| D. Execution | `execution/`: order manager, order state machine, gateway, and the `BrokerAdapter` contract with its two implementations, `PaperBroker` (simulated venue) and `OandaAdapter` (live) |
| E. Reliability and operations | `reconcile/`, `ops/` (watchdog, emergency, alerts, control API, kill switch), `persistence/` |
| F. Backtest, replay, walk-forward | `backtest/`: drives the production engine with a simulated clock |

The four hands-free layers are part of the same code: strategy **health scoring** with
quarantine and probation (`risk/health.py`), **correlation and stress budgeting**
(`risk/correlation.py`, `risk/exposure.py`), **protective-order integrity** and orphan handling
(`execution/oms.py`, `reconcile/`), and the **phased rollout** shadow → paper → guarded live →
full (`ops/promotion.py`, `rollout` in the configuration).

## Assumptions the design rests on

Nobody chose a language, market or broker, so these were chosen and are stated rather than hidden:

- **Python 3.11+, asyncio at the edges, one deterministic single-writer core.** Network I/O is
  concurrent; every decision is made by one loop reading one mailbox, so the same inputs give
  the same orders, live and in a backtest.
- **Spot FX on bar closes.** Strategies decide on closed bars of their own timeframe (M5 base
  bars aggregated upward). Quotes drive fills, stops and staleness checks, not signals.
- **Venues: a simulated venue and OANDA v20.** Everything else talks to a `BrokerAdapter`
  contract; another venue is one module.
- **The venue is the source of truth** for orders, positions and cash. Local state is a cache
  that is reconciled against it on a timer and at every start.
- **Two stores, two questions.** SQLite answers "what is true now" and survives a crash; a
  hash-chained append-only journal answers "what happened, and why". PostgreSQL is an optional
  mirror for analysis that the engine never waits for.
- **When the system cannot see, it does not trade.** Stale data, a lost venue, an unreconciled
  position or an unreadable calendar halt new entries; exits and stops keep working.

The full list, with the reasoning, opens [docs/architecture.md](docs/architecture.md).

## Quick start

No account is needed: the example configuration runs two paper strategies and one shadow
strategy on four symbols against a simulated market.

```bash
cd trading-system
python3 -m venv .venv
.venv/bin/pip install -c requirements.lock -e ".[dev,postgres]"
.venv/bin/python -m pytest                     # the whole suite, a few minutes

# research: the backtest drives the same engine, risk gate and order manager as live
.venv/bin/tradesys validate-config -c config/system.example.yaml
.venv/bin/tradesys gen-data     -c config/system.example.yaml --out data --days 60
.venv/bin/tradesys backtest     -c config/system.example.yaml --out var/research/run1 --journal
.venv/bin/tradesys verify-journal --dir var/research/run1/journal
.venv/bin/tradesys walk-forward -c config/system.example.yaml \
    --spec config/walk_forward.example.yaml --out var/research/wf1

# run it: the watchdog starts and supervises the engine
export TRADESYS_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
.venv/bin/tradesys watchdog -c config/system.example.yaml
```

In a second shell with the same `TRADESYS_API_TOKEN`:

```bash
.venv/bin/tradesys status -c config/system.example.yaml
.venv/bin/tradesys kill   -c config/system.example.yaml      # halt; positions keep their stops
.venv/bin/tradesys resume -c config/system.example.yaml --remove-kill-file
.venv/bin/tradesys stop   -c config/system.example.yaml
```

`gen-data` writes synthetic bars. They exercise the machinery and say nothing about whether a
strategy has an edge. `tradesys --help` lists every command.

## On your own computer, without a network

The example configuration makes no connection to anything: prices come from a built-in
generator and orders go to the simulated venue. Only installing the dependencies needs a
network, and only once if you keep them in a folder beside the project:

```bash
# while online, once: fetch everything the install needs into wheelhouse/ (about 40 MB)
python3 -m venv .venv
.venv/bin/pip download -c requirements.lock -d wheelhouse ".[dev,postgres]" "hatchling>=1.21" editables

# from then on, with no connection
.venv/bin/pip install --no-index --find-links wheelhouse -c requirements.lock -e ".[dev,postgres]"
```

After that the whole quick start works offline: the tests, the backtest, the walk-forward
study, and the engine under its watchdog with the control commands. `wheelhouse/` fits the
operating system and Python version it was downloaded on.

A connection is needed only for a real venue (OANDA, and `fetch-history`), for alert channels
other than the log, and for a PostgreSQL mirror on another machine.

| Computer | How |
|---|---|
| Linux | As above. This is where the system was built and tested. |
| macOS | As above, with Python 3.11 or later. Expected to work; not tested. |
| Windows | Inside WSL 2, then as on Linux; or with Docker Desktop and the image in `deploy/`. Not directly: the engine relies on POSIX file locks and signals and refuses to start without them. |

The details are in section 2C of [docs/deployment.md](docs/deployment.md).

## What was verified

All of this ran in one Linux container on Python 3.13:

- **Tests:** 2,195 passed and 1 skipped with a PostgreSQL 16 server available
  (`TRADESYS_TEST_POSTGRES_DSN` set); 2,186 passed and 10 skipped without one. The one test
  skipped in both runs needs an IPv6 loopback, which the container did not have. The suite
  takes about a minute and a half and includes real watchdog and engine processes driven
  through the command line.
- **Static checks:** `ruff check` clean; `mypy --strict` clean on 81 source files.
- **This quick start, verbatim, from a fresh copy and a fresh virtual environment:**
  `validate-config`, `gen-data`, `backtest --journal`, `verify-journal`, `walk-forward`, then
  the watchdog with `status`, `kill`, a refused `resume`, `resume --remove-kill-file` and
  `stop`; the watchdog exited 0 and the journal verified.
- **Container:** the image builds from `deploy/Dockerfile` with the pinned dependencies and
  runs the watchdog and engine as an unprivileged user; health check, kill-switch drill and
  `docker stop` (status 0) were run on the final code. The compose stack (engine, PostgreSQL
  16, journal mirror) ran, mirrored records and stopped cleanly on an earlier build; the
  packaging has not changed since.
- **Host install:** the steps in [docs/deployment.md](docs/deployment.md) were executed as
  written, with the watchdog running as the unprivileged service account (also on an earlier
  build).
- **With the network removed** (a sandbox with only a loopback interface): the install from
  `wheelhouse/`, the whole test-suite, this quick start including the watchdog and the
  kill-switch drill. The container image did the same drill under `docker run --network none`.

## What was not verified

- **No real venue.** The OANDA adapter and feed have never talked to OANDA. Before real orders:
  the practice-account checklist in the deployment guide.
- **No strategy edge.** The strategies are reference implementations of contrasting archetypes.
- **systemd units** were syntax-checked and tied to the code by tests, not run under systemd.
- **TimescaleDB** conversion of the mirror's tables is documented, not run. The mirror itself
  is tested against PostgreSQL 16.
- **Telegram, Discord, e-mail and webhook** delivery is tested against local fakes.
- **macOS and Windows.** Everything ran on Linux. WSL 2 and Docker Desktop are Linux underneath,
  but neither was tried.

Known limitations are listed in [docs/architecture.md](docs/architecture.md) and at the end of
the deployment guide. The one to know before anything else: a stop is a separate order placed
when the engine sees the entry fill, so there is a short window in which a fresh position is
protected by the engine and not yet by an order at the venue.

The last review round, by a second set of tests written against the operational rules rather
than the code, found and fixed about forty defects in the watchdog, the emergency procedure,
alert delivery, the kill file, the promotion gates, the paced feeds and the command line. That
is a statement about how much was wrong before it, and a reason to expect more: treat the
practice-account stage as the next review, not as a formality.

## Layout

```
config/    example configuration, news calendar, walk-forward study
deploy/    Dockerfile, docker-compose.yml, systemd units
docs/      architecture, schemas and state machines, project structure, deployment
scripts/   lock_requirements.py
src/       the tradesys package
tests/     pytest suite and its rigs (including a fake OANDA)
```
