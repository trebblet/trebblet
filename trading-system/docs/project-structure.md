# Project structure and technology choices

## Directory layout

```
trading-system/
├── README.md
├── pyproject.toml               package metadata, dependencies, ruff / mypy / pytest settings
├── requirements.lock            runtime dependencies pinned to the versions the tests ran against
├── .env.example                 the environment variables that hold secrets (names only)
├── install.sh                   installs into this folder: own environment, pinned
│                                dependencies, self-check (deployment guide, section 2C)
├── ts                           ./ts start | status | kill | resume | stop | check
├── config/
│   ├── system.example.yaml      complete configuration and risk policy, commented
│   ├── calendar.example.yaml    economic calendar format (placeholder events)
│   └── walk_forward.example.yaml  walk-forward study definition
├── deploy/
│   ├── Dockerfile               unprivileged image: pinned dependencies, heartbeat health check
│   ├── docker-compose.yml       watchdog + engine, optional PostgreSQL mirror
│   └── systemd/                 tradesys.service, tradesys-projector.service
├── scripts/
│   ├── ts.py                    what ./ts runs: start and stop in the background, secrets
│   │                            file, self-check; everything else goes to tradesys
│   ├── make_offline_kit.py      one zip that installs without a network, for Linux or a Mac
│   └── lock_requirements.py     regenerates requirements.lock after a deliberate upgrade
├── docs/
│   ├── architecture.md          assumptions, components, event flow, failure model
│   ├── schemas-and-state-machines.md
│   ├── deployment.md            deployment, testing and rollout checklist
│   └── project-structure.md     this file
├── src/tradesys/
│   ├── core/                    vocabulary shared by everything
│   │   ├── types.py             Quote, Bar, MarketEvent, RegimeState, TradeIntent, RiskDecision,
│   │   │                        Order, Fill, Position, ClosedTrade, Halt and their enumerations
│   │   ├── ids.py               deterministic identifiers (idempotency keys, order ids)
│   │   ├── clock.py             SystemClock, SimClock, VirtualClock - time is always injected
│   │   ├── instruments.py       instrument arithmetic, currency conversion
│   │   └── errors.py, serde.py, timeutil.py, decimal_util.py
│   ├── config/
│   │   ├── schema.py            the whole configuration as strict pydantic models
│   │   └── loader.py            YAML loading, cross-checks, fingerprint, hot-reload planning
│   ├── data/                    module A: market data
│   │   ├── guard.py             integrity guard (stale, future, spike, gap, duplicate)
│   │   ├── aggregator.py        base bars -> higher timeframes, closed vs. forming
│   │   ├── market_state.py      validated quotes and bar history shared by all consumers
│   │   ├── sessions.py          trading calendar, sessions, rollover, news blackouts
│   │   ├── feed.py              the Feed contract
│   │   ├── oanda_feed.py        OANDA v20 prices and candles
│   │   ├── synthetic.py, replay.py, paced.py   seeded market, CSV replay, real-time pacing
│   │   └── history.py           CSV bar files
│   ├── indicators/core.py       incremental EMA, ATR, ADX, RSI, Donchian, rolling statistics
│   ├── regime/classifier.py     module A: regime classification
│   ├── strategies/              module B: intelligence (no authority)
│   │   ├── base.py              Strategy contract, warm-up, context
│   │   ├── registry.py          pluggable registry; strategies are built from configuration
│   │   ├── trend_following.py   Donchian breakout with the EMA trend, chandelier stop
│   │   ├── mean_reversion.py    z-score fade inside a range regime
│   │   └── session_breakout.py  one attempt a day at the break of a quiet range
│   ├── risk/                    module C: authority
│   │   ├── engine.py            the gatekeeper: eleven gates, sizing, caps
│   │   ├── breakers.py          daily loss, drawdown, per-strategy, guarded-stage breakers
│   │   ├── halts.py             safe-mode registry
│   │   ├── exposure.py          gross / net / currency / group / margin / heat
│   │   ├── correlation.py       rolling correlation, clusters, stress
│   │   └── health.py            edge-decay scoring, quarantine, probation
│   ├── portfolio/ledger.py      positions, cash, PnL of one book
│   ├── execution/               module D: order management
│   │   ├── oms.py               order manager: write-ahead, protection, orphan handling
│   │   ├── state_machine.py     order life cycle
│   │   ├── gateway.py           timeouts, safe retries, back-off with jitter
│   │   ├── rate_limit.py        token bucket
│   │   └── broker/
│   │       ├── base.py          the BrokerAdapter contract and its error classes
│   │       ├── paper.py         simulated venue (backtest, shadow, paper, tests)
│   │       └── oanda.py         OANDA v20 REST adapter
│   ├── reconcile/reconciler.py  module E: books against the venue, on a timer
│   ├── persistence/
│   │   ├── store.py             SQLite state store: what is true now
│   │   ├── journal.py           hash-chained JSONL journal: what happened, and why
│   │   ├── projection.py        optional PostgreSQL mirror of the journal
│   │   └── codec.py             object <-> row conversion
│   ├── engine/
│   │   ├── engine.py            the deterministic pipeline: data -> regimes -> strategies -> books
│   │   ├── book.py              one isolated portfolio (live / paper / shadow)
│   │   ├── runner.py            live shell: mailbox, core loop, heartbeat, signals
│   │   └── venues.py            builds the adapter of each book
│   ├── ops/                     module E: operations
│   │   ├── watchdog.py          external supervisor process
│   │   ├── emergency.py         secure the venue without the engine
│   │   ├── control.py, control_api.py   operator commands over HTTP, chat and CLI
│   │   ├── alerts.py            log, Telegram, Discord, webhook, e-mail sinks; one queue per sink
│   │   ├── promotion.py         rollout gates
│   │   ├── process.py           lock file, heartbeat file, kill file
│   │   └── logging_setup.py     structured JSON logs with correlation fields
│   ├── backtest/                module F: research on the production code
│   │   ├── runner.py            drives the real Engine with a simulated clock and venue
│   │   ├── metrics.py           Sharpe, Sortino, Calmar, drawdown, expectancy, ...
│   │   ├── report.py            summary.json, report.txt, trades.csv, equity curves
│   │   └── walkforward.py       rolling train / test studies
│   ├── app.py                   assembly: a configuration file in, a running engine out
│   └── cli.py                   the `tradesys` command
└── tests/                       pytest suite, one file per area, plus shared rigs and a fake OANDA
```

The dependency direction is strictly downward: `core` knows nothing; `strategies` know `core`,
`indicators` and their own configuration; `risk`, `execution`, `portfolio` and `reconcile` do not
import strategies at all; `engine` wires them together; `ops`, `backtest`, `app` and `cli` sit on
top. A strategy is never handed a venue, an order manager or a ledger.

## Technology choices

| Choice | Why | What was given up |
| --- | --- | --- |
| **Python 3.11+** | Decisions are minutes apart and the cost of a bug is money, so readability, a strict type checker and a deep test culture matter more than raw speed. One language covers research, backtest and production, which is what keeps them the same code. | Not suitable for tick-level or latency-sensitive strategies. The core is isolated enough that a hot path could be moved, but nothing here needs it. |
| **asyncio at the edges, a single-writer core** | Network I/O is concurrent; trading state is not. One task owns the engine and everything else sends it messages, so there are no locks and no interleavings to reason about. | One core. A slow venue call delays the next event (bounded by the request timeout); the kill switch bypasses the queue for that reason. |
| **pydantic v2 for configuration** | The configuration is the risk policy. Strict, frozen models with unknown keys forbidden turn a typo in a limit into a refusal to start instead of a silently ignored line. | Slower object construction, irrelevant at start-up. |
| **Dataclasses for runtime objects** | Events, intents, orders and fills are created constantly and validated by construction; plain slotted dataclasses are fast and explicit. | Validation of these objects is the code's job, covered by tests rather than by a framework. |
| **`Decimal` for money, prices and quantities at the order and ledger boundary** | A ledger that drifts by binary rounding cannot be reconciled to the cent against a venue. | Arithmetic is slower than floats; indicators and risk measurements therefore stay in floats. |
| **SQLite (WAL) as the state store** | The engine is one process on one host. SQLite gives atomic multi-row transactions and crash safety with no server to run, monitor or lose the connection to - one fewer thing that can stop trading. | One writer, one host. Not a shared analytical database; that is what the PostgreSQL mirror is for. |
| **Hash-chained JSON-lines journal** | An audit trail has to be append-only and tamper-evident, readable with `grep` and `jq` when everything else is down, and independent of any database. | Queries need a tool; hence the mirror. |
| **PostgreSQL mirror as a separate process** | SQL over orders, fills, decisions and equity is valuable; making the trading path depend on a database server is not. `tradesys project` follows the journal, verifies the chain as it reads, and writes exactly once. | The mirror lags by its polling interval. It is for analysis, never for decisions. |
| **aiohttp** | One mature async HTTP library serves both the venue client and the control API. | - |
| **A watchdog process instead of in-process self-healing** | A process cannot reliably diagnose its own hang. The supervisor shares nothing with the engine and can still act - including at the venue - when the engine cannot. | A second process to deploy (one unit starts both). |
| **Plain files for lock, heartbeat and kill switch** | They work with nothing but a shell, when every network interface of the system is down. | File-system semantics: the data directory must be on a local disk. |
| **ruff, mypy --strict, pytest** | Formatting and lint errors, type errors and regressions are found before a market does. | - |

### On PostgreSQL and TimescaleDB

The brief names PostgreSQL with TimescaleDB as the store for orders, fills, positions, PnL,
decisions and health. The system keeps those in two places by design: the operational truth in
SQLite, next to the engine, and the full history in the journal. PostgreSQL is offered as a mirror
of that history rather than as the primary store, because a trading process that stops when its
database server restarts has traded a risk for a convenience.

`tradesys project` creates the schema `tradesys` with:

* `journal` - every record, payload as `jsonb`;
* `orders` (latest state), `order_events`, `fills`, `trades`, `intents`, `decisions`, `regimes`,
  `halts`, `incidents`, `cash_events`, `day_summaries` - typed columns;
* `equity` - the equity snapshots of the state store, keyed by `(system, book, ts)`;
* `projection_state` - the cursor.

Several systems can share one database; every row carries the system's name. The projection was
tested against PostgreSQL 16. TimescaleDB was not available where this was built, so nothing
depends on it: the tables are plain PostgreSQL. `equity` already has its time column in the
primary key, so on a database with the extension installed it can be converted with

```sql
SELECT create_hypertable('tradesys.equity', 'ts', migrate_data => true);
```

That statement has not been run as part of this project's tests.

Example queries:

```sql
-- expectancy and slippage per strategy
SELECT strategy_id, count(*) AS trades, sum(pnl) AS pnl,
       avg(r_multiple) AS expectancy_r, avg(slippage_pips) AS slippage
FROM tradesys.trades WHERE system = 'tradesys-example' GROUP BY 1;

-- why entries were refused
SELECT d.strategy_id, d.reject_code, count(*)
FROM tradesys.decisions d JOIN tradesys.intents i USING (system, book, intent_id)
WHERE i.intent_type = 'ENTRY' AND d.action = 'REJECTED' GROUP BY 1, 2 ORDER BY 3 DESC;

-- the gate that resized a trade, and by how much
SELECT decision_id, c->>'name' AS gate, (c->>'value')::float AS asked, (c->>'limit')::float AS cap
FROM tradesys.decisions, jsonb_array_elements(checks) AS c
WHERE action = 'RESIZED' AND (c->>'passed')::boolean = false;
```

## Extending the system

| To add | Do this | Touch nothing else |
| --- | --- | --- |
| A strategy | Subclass `Strategy`, define `type_name` and a `Params` model, decorate with `@register`, import it in `strategies/__init__.py`, add a block to the configuration. | Risk, execution and orchestration are unaware of strategy types. |
| A venue | Implement `BrokerAdapter` (submit, cancel, lookup by client id, open orders, positions, account, activity since a cursor) and a `Feed`; add a venue model to the schema and a branch in `engine/venues.py`. | The order manager, reconciler and risk engine work against the contract. |
| A risk control | Add a gate or a cap in `risk/engine.py` with its own check name and reject code, and its limit to `RiskConfig`. | Decisions journal every check automatically. |
| An alert channel | Implement `AlertSink.send`, add a sink model to the schema and a branch in `build_sinks`. | Dedupe, rate limiting, retries and a queue of its own are supplied by the dispatcher. |
