# Architecture and event flow

This document describes how `tradesys` is put together and why. Field-level detail is in
[schemas-and-state-machines.md](schemas-and-state-machines.md); how to run it is in
[deployment.md](deployment.md).

## 1. Assumptions the design rests on

The request left the language, the market and the execution style open. These choices were made
and everything else follows from them:

| Assumption | Consequence |
| --- | --- |
| **Python 3.11+, one process, one event loop.** | Decisions are taken on bar closes, minutes apart. Correctness, auditability and recovery matter; microseconds do not. A single-writer core removes locks and races altogether. |
| **Spot FX through a broker's REST API** (OANDA v20 is the implemented venue; the simulated venue is the default). | Accounts are netted per symbol, quotes are bid/ask, there is a daily rollover with financing, the market closes at the weekend. Another venue means one new `BrokerAdapter` and one new `Feed`; nothing above them changes. |
| **Decisions on closed bars only.** | A forming bar is never an input to a signal. Quotes are used for pricing, spread checks, fills and marking to market. |
| **The venue is the source of truth for what exists.** | Local state is a cache that is proved against the venue on a timer and after every restart. |
| **The process can die at any instant.** | Every order is recorded before the network call that could create it, and every id is derived from the decision, so a restart can neither lose nor repeat an order. |
| **The host clock is disciplined (NTP/chrony).** | Bar boundaries, staleness checks and the trading day depend on it. Events stamped in the future and state stamped later than "now" are refused instead of trusted. |
| **One operator, one account per book.** | There is no multi-tenant layer. The control API is a local, token-protected port. |
| **No strategy here is claimed to be profitable.** | The three shipped strategies are reference implementations of contrasting archetypes. The system's job is to make it safe to find out, in shadow and paper first, whether a strategy has an edge. |

## 2. The shape of the system

```
                         +--------------------------------------------------+
  operator               |                 tradesys watchdog                |
  CLI / HTTP / chat      |  separate process: starts the engine, checks its |
  kill file              |  heartbeat from outside, restarts it, and secures |
        |                |  the venue itself when recovery keeps failing    |
        |                +------------------------+-------------------------+
        |                                         | child process
        v                                         v
+-------+-----------------------------------------+---------------------------------+
|                               tradesys run  (one process)                         |
|                                                                                   |
|  feed pump   timer   kill-file watcher   control API   chat commands   signals    |
|      \         |            |                 |              |            /       |
|       +--------+------------+--------+--------+--------------+-----------+        |
|                                      v                                            |
|                          mailbox (one total order)                                |
|                                      v                                            |
|  +--------------------------- core loop: the only writer ----------------------+  |
|  |                                                                             |  |
|  |  integrity guard -> market state -> bar aggregation -> regime classifier    |  |
|  |                                                              |              |  |
|  |                          strategies (intents only) <---------+              |  |
|  |                                |                                            |  |
|  |            +-------------------+--------------------+                       |  |
|  |            v                   v                    v                       |  |
|  |       LIVE book           PAPER book           SHADOW book                  |  |
|  |   risk engine + breakers   (same code)          (same code)                 |  |
|  |   order manager + ledger                                                    |  |
|  |   reconciler                                                                |  |
|  |            |                   |                    |                       |  |
|  +------------+-------------------+--------------------+-----------------------+  |
|               v                   v                    v                          |
|        OANDA adapter        simulated venue      simulated venue                  |
|                                                                                   |
|  state.sqlite (what is true now)      journal/*.jsonl (what happened, and why)    |
+-----------------------------------------------------------------------------------+
```

Two processes, on purpose. The engine does the trading. The watchdog shares no state with it and
believes nothing the engine says about itself except what can be checked from outside: the process
is alive, its heartbeat file is fresh and written by that process, market data is flowing, memory
and disk are within bounds.

## 3. Separation of intelligence and authority

This is the rule the whole layout enforces.

**Strategies are intelligence.** A strategy implements

```python
def on_market_event(self, event: MarketEvent, regime_state: RegimeState,
                    context: StrategyContext) -> list[TradeIntent]: ...
```

and that is all it can do. It receives closed bars, the regime of its symbol and a read-only view
of its own position. It has no reference to a venue, an order manager, a ledger or the clock. It
cannot size a trade: a `TradeIntent` carries a direction, a stop and optionally a target, never a
quantity.

**A book is authority.** Each intent is handed to the book its strategy trades in. There, in this
order:

1. **Dedupe.** The intent's idempotency key is a primary key in the state store. A replayed bar,
   a duplicated event or a restart mid-bar produces the same key and is refused.
2. **Risk decision.** The risk engine runs its gates in a fixed sequence and returns a
   `RiskDecision`: `APPROVED`, `RESIZED` or `REJECTED`, with one `RiskCheck` per gate saying what
   was measured, against which limit, and what it did to the size. The decision is journalled
   whatever its outcome.
3. **Order manager.** Only an approved decision reaches it. It derives the order id from the
   decision, records the order, and only then talks to the venue.

Because the boundary is a data structure, the same strategy object runs unchanged in a backtest,
in shadow, on paper and live. Promoting a strategy changes which book receives its intents and
nothing else.

### The gates, in order

For an entry (`src/tradesys/risk/engine.py`):

| # | Gate | Typical refusal codes |
| --- | --- | --- |
| 1 | Intent validity | `MISSING_STOP`, `STOP_WRONG_SIDE`, `UNKNOWN_SYMBOL` |
| 2 | System safe mode | `HALTED` |
| 3 | Strategy state and cool-down | `STRATEGY_DISABLED`, `STRATEGY_QUARANTINED`, `COOLDOWN` |
| 4 | Position and concurrency | `POSITION_EXISTS`, `ENTRY_ALREADY_WORKING`, `OPPOSING_POSITION`, `MAX_POSITIONS*` |
| 5 | Data freshness | `NO_QUOTE`, `STALE_QUOTE`, `STALE_INTENT` |
| 6 | Trading window and news | `SESSION_NOT_ALLOWED`, `NEWS_BLACKOUT` |
| 7 | Market regime | `REGIME_NOT_ALLOWED`, `REGIME_UNKNOWN` |
| 8 | Execution quality | `SPREAD_TOO_WIDE`, `SPREAD_VS_STOP`, `STOP_TOO_CLOSE`, `STOP_TOO_WIDE`, `SLIPPAGE_TOO_HIGH` |
| 9 | Volatility-adjusted sizing | `SIZE_BELOW_MINIMUM`, `NO_EQUITY`, `NO_CONVERSION_RATE` |
| 10 | Exposure, concentration, margin, heat, correlation | `MAX_GROSS_EXPOSURE`, `MAX_CURRENCY_EXPOSURE`, `MAX_OPEN_RISK`, `MAX_CLUSTER_RISK`, `MAX_PORTFOLIO_RISK`, ... (shrink to fit, or reject) |
| 11 | Entry throttle | `THROTTLE_PER_MINUTE`, `THROTTLE_PER_DAY`, `THROTTLE_PER_SYMBOL_DAY` |

Sizing (gate 9) is where the stop distance turns into a quantity:

```
risk budget = equity x capital_weight x symbol weight x risk_per_trade_pct
              capped at max_risk_per_trade_pct_equity of total equity, then cut down by
              confidence x health x correlation-stress x guarded-stage multipliers (each <= 1)
quantity    = risk budget / (stop distance + slippage allowance), priced in account currency,
              rounded down to the instrument's quantity step
```

A wider stop in a volatile market therefore buys a smaller position; the money at risk stays the
same. The multipliers only ever cut: a degraded, stressed or guarded strategy is always smaller
than it would be at full standing.

Orders that **reduce** risk skip every gate that could block them. An exit is never refused
because of a halt, a session, a spread or a stale bar. A request to move a stop further away from
price is refused (`STOP_WIDENING_REFUSED`): protection may only tighten.

An exception inside the risk engine is a rejection (`RISK_ENGINE_ERROR`), not an approval.

## 4. One bar, end to end

What happens when the 10:15 bar of EUR_USD closes and `trend_h1` wants to buy:

1. **Feed.** The feed delivers the closed M5 bar. It lands in the mailbox behind whatever was
   already queued. Quotes are conflated per symbol - only the newest matters - but bars and status
   changes never are.
2. **Integrity guard** (`data/guard.py`). The bar is checked for staleness, a future timestamp,
   malformed prices, a spike against the recent scale, and its place in the sequence. A duplicate
   or out-of-order bar is dropped; a gap is counted and, past `max_gap_bars`, halts new entries in
   that symbol until `gap_recovery_bars` clean bars have arrived. A bar that is merely late is
   kept as history but marked `late`, and no decision is taken on it.
3. **Aggregation** (`data/aggregator.py`). The M5 bar is folded into the forming M15 and H1 bars.
   Bars whose period ended are emitted as closed, in ascending timeframe order.
4. **Regime** (`regime/classifier.py`). Each closed bar updates the regime of its symbol and
   timeframe: ADX for trend strength, the percentile rank of ATR% for the volatility state, the
   spread against ATR for tradability. A change has to persist for `confirm_bars`. A change is
   journalled (`REGIME`).
5. **Strategy.** `trend_h1` receives the closed H1 bar, the H1 regime and its context. It returns
   one `TradeIntent`: `ENTRY`, `BUY`, `MARKET`, stop 2.5 ATR below. Its idempotency key is the hash
   of strategy, symbol, timeframe, bar close, side and intent type. The intent is journalled
   (`INTENT`). An exception in a strategy disables that strategy alone
   (`strategy_error:<id>`, manual clear) and the other strategies carry on.
6. **Risk decision.** The paper book's risk engine runs the gates above. Suppose the currency cap
   has room for only 60 % of the requested size: the decision is `RESIZED`, the check
   `MAX_CURRENCY_EXPOSURE` records value, limit and multiplier. Journalled (`DECISION`).
7. **Order** (`execution/oms.py`). The order id is derived from the idempotency key and becomes
   the venue's client order id. The order is written to the store and the journal in state
   `PENDING_SUBMIT` *before* the request is sent.
8. **Venue call** (`execution/gateway.py`). The call takes a token from the rate limiter and has a
   hard timeout. If the answer is lost, the order is **not** resent: the outcome is unknown, and
   it is resolved by looking the order up by its client id.
9. **Fill.** The fill is applied once (its id is a primary key): fill row, order row, position row
   and cash move in one transaction. Journalled (`FILL`).
10. **Protection.** Before the pipeline moves on, the order manager makes sure the new position
    has a working stop for exactly its quantity, and the take-profit if one was asked for. If the
    stop cannot be confirmed within `execution.stop_attempts`, the position is closed at market;
    if that fails too, the book goes into `EMERGENCY_HALT` and a critical incident is raised.
11. **Bookkeeping.** Equity is re-marked, the breakers are evaluated, the heartbeat is refreshed.

Later, when the stop or the target fills, the sibling order is cancelled, the closed trade is
written (`TRADE`) with its R multiple, slippage and signal-to-fill latency, and those numbers
feed the breakers and the strategy's health score.

## 5. Books: live, paper and shadow

A book is one isolated portfolio: its own venue adapter, ledger, order manager, risk engine,
breakers and reconciler (`engine/book.py`).

| Book | Venue | Purpose |
| --- | --- | --- |
| `shadow` | simulated, always | A new strategy is measured on live prices and modelled costs. The schema refuses any other venue: a shadow strategy can never send an order. |
| `paper` | simulated (default) | The full order life cycle, with a larger evidence requirement, before real orders. |
| `live` | a real venue | Exists only once it is configured. A real-money account additionally needs an explicit acknowledgement in the environment. |

A strategy under evaluation cannot consume the capital, the limits or the venue of one that is
trading. A drawdown in the paper book halts the paper book.

Inside the live book a strategy has a **stage**: `guarded` (a fraction of its size, its own daily
loss limit, an alert on every trade) or `full`.

## 6. Determinism and idempotency

| Thing | How its identity is fixed |
| --- | --- |
| Intent | `sha256("intent|strategy|symbol|timeframe|bar_close_ms|side|intent_type")[:32]` |
| Entry / exit order | derived from the intent's idempotency key; used as the venue's client order id |
| Protective order | derived from the position id and a persisted generation counter |
| Fill | the venue's execution id, primary key per book |
| Position, decision, trade | derived from the ids above |

Nothing is ever "remembered" in order to avoid repeating it. A duplicate market event, a
re-delivered fill and a retry after a crash all arrive at the same key and are refused by the
store.

The engine never reads the wall clock or a socket itself. Time comes from an injected clock and
data from whoever drives the engine, which is what lets the live runner, the replay feed and the
backtester share every line of strategy, regime, risk and execution logic, and what makes a
backtest reproducible to the last digit.

### Two stores, two questions

* `state.sqlite` (SQLite, WAL) answers *what is true now*: orders, positions, cash, halts, breaker
  baselines, strategy health. One business event is one transaction.
* `journal/journal-YYYYMMDD.jsonl` answers *what happened and why*. It is append-only; every
  record carries the SHA-256 of the previous one, so removing, reordering or editing a line breaks
  `tradesys verify-journal` from that point on. The chain continues across the daily files.

If the state database is lost, the journal plus a reconciliation against the venue is enough to
carry on. The same records can be mirrored into PostgreSQL for analysis; see
[project-structure.md](project-structure.md).

## 7. Concurrency model

One task, the core loop, owns the engine. Every other task - the feed pump, the timer, the
kill-file watcher, the control API, chat commands, signal handlers - only puts a message in the
mailbox. State is touched from one place and events are handled in one total order, so there is no
race between "a fill arrived" and "the operator pressed flatten".

Two deliberate exceptions:

* **The kill switch is applied synchronously**, the moment it is requested. It only raises a halt,
  which every entry checks, so it takes effect even while the core is waiting on a slow venue
  call. The core is then asked to act on it (cancel entries, flatten) ahead of all queued market
  data.
* **Status is read without queueing**, so it still answers when the core is busy.

## 8. Failure model

Failures are ordinary inputs. Each has a detector and a bounded reaction, and the default
reaction is always to stop opening risk.

| Condition | Detected by | Reaction |
| --- | --- | --- |
| Quote stale, from the future, malformed, or a spike | integrity guard | dropped; a spike must repeat `spike_confirm_ticks` times before it is believed |
| No quotes for `stale_feed_halt_s` while the market is open | engine timer | entries halted for that symbol; clears itself after `feed_recovery_s` of healthy data |
| Missing bars | integrity guard | entries halted for that symbol until `gap_recovery_bars` clean bars |
| Feed connection lost or the stream ended | runner | global entry halt, resubscription with back-off, halt clears when data flows again |
| Duplicate or replayed event | integrity guard, store primary keys | a repeated quote or bar is dropped; a repeated intent is refused, counted and logged - there is no second order |
| Rate limit | token bucket, HTTP 429 | the call waits for a token; a 429 is a request that never happened and is retried with back-off and full jitter |
| Timeout or dropped connection on a **read or cancel** | gateway | retried (idempotent) |
| Timeout or dropped connection on a **submission** | gateway | never retried: `UnknownOrderOutcome`, resolved by lookup; `PENDING_SUBMIT` past its timeout is resolved the same way |
| Partial fill | order manager | applied as it arrives; protection is resized to the filled quantity; the remainder is cancelled at its time limit |
| Fill on an order already written off | order state machine | applied anyway - an execution is a fact - and flagged as anomalous |
| Venue rejects an order | order manager | `REJECTED`, journalled, alerted; counted against the strategy's promotion gate |
| Venue unreachable | book | entries halted for the book while it lasts; exits keep being attempted |
| Credentials refused | book | `EMERGENCY_HALT` until an operator clears it |
| A stop cannot be placed | order manager | the position is closed at market; if that fails, `EMERGENCY_HALT` and a critical incident |
| Books and venue disagree | reconciler | settled in the exposure-reducing direction; entries stay halted until `clean_passes_to_clear` clean passes |
| Position at the venue nobody here opened | reconciler | adopted as an orphan and closed (or halt, by policy) |
| Daily loss limit | breakers, on every equity update | `HALT_ENTRIES_TODAY` for the book; clears at the next trading day |
| Drawdown limit | breakers | `EMERGENCY_HALT` or `FLATTEN_AND_HALT`; manual clear only |
| Strategy losing streak or drawdown | breakers | that strategy disabled; manual clear |
| Edge decay | health monitor | size reduced, then quarantine; return through probation |
| Correlations converge | correlation tracker | new trades shrunk; cluster and portfolio risk capped |
| Regime turns hostile | regime classifier | entries not allowed in that regime are refused; `CHOP_NO_TRADE` and `NEWS_BLACKOUT` refuse everyone |
| Strategy raises | engine | that strategy disabled; the rest continue |
| Anything else escapes the core loop | runner | fault journalled and alerted, exit status 70; the watchdog restarts the engine |
| Engine hung or dead | watchdog | restart with back-off; state is rebuilt and reconciled before data flows |
| Restarts keep failing | watchdog | kill switch engaged, resting entries cancelled, positions flattened (configurable), critical alert |
| Engine refuses its configuration | watchdog | no restart (exit status 78); entries an earlier engine left resting at a real venue are cancelled |
| Stop requested while no engine is up to shut down cleanly | watchdog | resting entries cancelled at a real venue (nothing would place a stop for their fills); the kill switch is left alone |
| An alert channel stops answering | alert dispatcher | that sink's own queue backs up and overflows; every other sink, and trading, carry on |
| Disk nearly full | watchdog | kill switch engaged: no disk means no audit trail |
| State stamped later than the clock | engine start-up | refuses to start (exit status 78) rather than trade on a clock it cannot trust |

### Safe modes

Every reason the system refuses to open risk is a named, persisted `Halt` with a level, a scope
(global, book, strategy or symbol) and a rule for how it clears. The effective mode of any scope
is the most severe halt that applies to it.

| Level | Meaning |
| --- | --- |
| `HALT_NEW_ENTRIES` | No entries in the scope; resting entry orders in it are cancelled. Positions stay, protected. |
| `HALT_ENTRIES_TODAY` | The same, clearing automatically at the next trading-day rollover. |
| `EMERGENCY_HALT` | The same, and only an operator can clear it. |
| `FLATTEN_AND_HALT` | Entries cancelled and every position in the scope closed. |

Halts only ever block entries. There is no state of the system in which an exit is refused.

## 9. Restart and recovery

Start-up is the same procedure whether the previous run ended cleanly, crashed or was killed:

1. Load and validate the configuration and the strategies (failure: exit status 78).
2. Take the single-instance lock on the data directory (a second engine exits with status 75),
   open the store and the journal, and check the credentials the configuration names.
3. Load halts, breaker baselines and strategy health from the store. Halts that an operator has
   to clear are still in force; condition halts are re-raised by their owners if the condition
   still holds.
4. For each book: connect, resolve every order left in `PENDING_SUBMIT` by looking it up, replay
   venue activity that was missed, reconcile positions, orders and cash, and re-assert that every
   position has its stop.
5. Apply the kill switch if the configuration flag or a kill file says so.
6. Replay history through indicators, regimes and strategies (warm-up). Strategies emit no entries
   until their own look-back is complete.
7. Only now subscribe to live data.

## 10. Backtest, replay and walk-forward

`tradesys backtest` drives the production `Engine` with a simulated clock and the simulated venue.
There is no second implementation of anything: the guard, the aggregator, the regime classifier,
the strategies, the risk engine, the breakers, the order manager and the ledger are the ones that
run live.

The simulated venue is conservative by construction. An order can only fill on a quote that
arrives after it was accepted, so a decision taken on a bar close is never filled at that bar's
prices. Market orders pay the far touch plus slippage, limits get no price improvement, a gap
through a stop costs the full gap, commission and daily financing are charged, and spreads widen
around the rollover. Inside a bar the path is assumed to be the one that hurts the open position
(stop before target).

`tradesys walk-forward` selects parameters on a training window and judges them on the next,
unseen window. Only the test windows count, and the report states how much of the in-sample
expectancy survived out of sample.

The reported metrics are net PnL, Sharpe, Sortino, Calmar, maximum drawdown, win rate, profit
factor, expectancy (in currency and in R), average win and loss, and the longest time under water.

## 11. The four hands-free layers

| Layer | Where | What it does |
| --- | --- | --- |
| Edge decay and health scoring | `risk/health.py` | Rolling expectancy, profit factor, slippage ratio and signal-to-fill latency per strategy: `HEALTHY -> DEGRADED -> QUARANTINED`, back only through `PROBATION`. |
| Correlation and stress budgeting | `risk/correlation.py`, gate 10 | Correlated symbols share one risk budget; correlation-adjusted portfolio risk is capped; new trades shrink when correlations converge. |
| Protective order integrity | `execution/oms.py`, `reconcile/reconciler.py` | Every position has a confirmed stop for its exact quantity after every change, and again on every reconciliation pass; exits of a flat position are cancelled. |
| Phased autonomy | `ops/promotion.py`, `rollout` | shadow -> paper -> guarded live -> full live. Each step is a configuration change made by a person, against evidence the system measures. |

## 12. Known limitations

These are properties of the system as built, not future plans.

* **The OANDA adapter and feed have not been run against OANDA.** They are written from the
  published v20 documentation and tested against a local fake of that API. The practice-account
  checklist in [deployment.md](deployment.md) has to be completed before they carry orders.
* **A new position is briefly unprotected.** The stop is a separate order placed when the entry
  fill is seen, not an order attached at the venue. For a market entry that is one request later;
  for a resting entry it is up to `execution.fills_poll_interval_s` later. The window is closed by
  the order manager and re-checked by the reconciler, but it exists.
* **Conversion rates can be stale.** Exposure in a currency that needs a conversion pair is priced
  with that pair's last accepted quote.
* **Deposits and withdrawals shift the breaker baselines by their amount.** They are recognised
  as cash movements, not as profit or loss; the day's starting equity and the high-water mark move
  with them.
* **One venue type is implemented.** The adapter contract is small, but equities, futures and
  crypto each bring rules (sessions, contract rolls, fees, lot sizes) that are not modelled.
* **No strategy has a demonstrated edge.** The synthetic market exercises the machinery; it says
  nothing about real markets.
