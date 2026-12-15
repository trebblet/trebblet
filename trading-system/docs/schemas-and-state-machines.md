# Core schemas and state machines

The objects that cross a boundary in `tradesys`, and the state machines that govern them. The
definitions live in `src/tradesys/core/types.py` and `src/tradesys/core/ids.py`; the examples
below are records from a backtest of `config/system.example.yaml`, shortened where marked.

## Conventions

* **Time** is timezone-aware UTC everywhere, serialised as ISO-8601 with microseconds and a `Z`.
* **Money, prices and quantities** that reach an order, a fill or the ledger are `Decimal`,
  serialised as strings. Indicator values and risk measurements are floats.
* Value objects are immutable. `Order` and `Position` are the two that change, and each change is
  persisted before anything depends on it.
* Enumerations are serialised by name.

## 1. Market data

```python
Quote(symbol, ts, bid, ask)

Bar(symbol, timeframe, open_ts, close_ts, open, high, low, close, volume,
    is_closed, partial)

MarketEvent(kind, symbol, ts, received_ts, quote, bar, source, late)
#   kind: QUOTE | BAR_FORMING | BAR_CLOSED
```

`is_closed` separates a finished bar from one that is still forming; strategies are only ever
called with `BAR_CLOSED` events of their own timeframe. `partial` marks a bar built from fewer
base bars than its period holds. `late` marks valid data that arrived too late to open risk on: it keeps indicators and
history continuous but triggers no decision.

Timeframes: `M1`, `M5`, `M15`, `M30`, `H1`, `H4`, `D1`. The feed delivers the base timeframe;
the others are aggregated from it.

## 2. Regime state

```python
RegimeState(symbol, timeframe, ts, regime, trend_direction, adx, atr, atr_pct,
            atr_percentile, realized_vol, spread_pips, spread_ok, bars_in_regime, reason)
```

| Regime | Condition | Who may open risk |
| --- | --- | --- |
| `TREND_HIGH_VOL` | ADX at or above `trend_adx_enter`, volatility rank at or above `high_vol_percentile` | strategies that allow it |
| `TREND_LOW_VOL` | ADX at or above `trend_adx_enter`, volatility rank below it | strategies that allow it |
| `RANGE_BOUND` | ADX at or below `trend_adx_exit` | strategies that allow it |
| `CHOP_NO_TRADE` | no trend and volatility in the dead or extreme tail, or the spread too wide for the ATR | nobody |
| `NEWS_BLACKOUT` | inside a calendar window for one of the symbol's currencies | nobody |
| `UNKNOWN` | not enough history yet | nobody |

Between the two ADX thresholds the previous regime is kept, and a new regime has to persist for
`confirm_bars` bars before it replaces the current one. `CHOP_NO_TRADE`, `NEWS_BLACKOUT` and
`UNKNOWN` cannot be put in a strategy's `allowed_regimes`: the configuration is refused.

```json
{"symbol": "EUR_USD", "timeframe": "H1", "ts": "2026-10-22T11:00:00.000000Z",
 "regime": "RANGE_BOUND", "trend_direction": -1, "adx": 18.60, "atr": 0.001403,
 "atr_pct": 0.001296, "atr_percentile": 0.176, "realized_vol": 0.0500,
 "spread_pips": 0.8, "spread_ok": true, "bars_in_regime": 1, "reason": "adx 18.6 <= 20"}
```

## 3. Trade intent

What a strategy is allowed to say. It has no quantity.

| Field | Type | Meaning |
| --- | --- | --- |
| `intent_id` | str | equals `idempotency_key` |
| `idempotency_key` | str | deterministic, see section 9 |
| `correlation_id` | str | ties everything that follows from one bar together, e.g. `bar:GBP_USD:M15:1792659600000` |
| `strategy_id`, `symbol`, `timeframe` | | who, what, on which bars |
| `bar_close_ts` | datetime | close of the bar the decision was taken on |
| `created_ts` | datetime | when the intent was created |
| `intent_type` | `ENTRY` \| `EXIT` \| `REDUCE` \| `MODIFY_PROTECTION` | |
| `side` | `BUY` \| `SELL` | side of the order this would create |
| `order_type` | `MARKET` \| `LIMIT` \| `STOP` | default `MARKET` |
| `entry_price` | float? | required for `LIMIT` and `STOP` entries |
| `stop_loss` | float? | required for every entry |
| `take_profit` | float? | optional |
| `reduce_fraction` | float? | for `REDUCE`: share of the position to close |
| `ttl_s` | int? | lifetime of a resting entry (default `execution.entry_ttl_s`) |
| `confidence` | float | in (0, 1]; can only reduce the size |
| `reason` | str | free text for the audit trail |
| `meta` | mapping | the numbers behind the signal |

```json
{"intent_id": "7f575c33b3103e0e0a4038821cca0307",
 "idempotency_key": "7f575c33b3103e0e0a4038821cca0307",
 "correlation_id": "bar:GBP_USD:M15:1792659600000",
 "strategy_id": "london_breakout", "symbol": "GBP_USD", "timeframe": "M15",
 "bar_close_ts": "2026-10-22T09:00:00.000000Z", "created_ts": "2026-10-22T09:00:00.000000Z",
 "intent_type": "ENTRY", "side": "BUY", "order_type": "MARKET", "entry_price": null,
 "stop_loss": 1.250175, "take_profit": 1.257135, "reduce_fraction": null, "ttl_s": null,
 "confidence": 1.0, "reason": "range breakout up",
 "meta": {"range_high": 1.25173, "range_low": 1.24862, "atr": 0.0011386}}
```

## 4. Risk decision

The answer of the book's risk engine. Every intent gets one, approved or not, and it is journalled
in full.

```python
RiskCheck(name, passed, code, detail, value, limit, multiplier)

RiskDecision(decision_id, intent_id, book, strategy_id, symbol, ts,
             action,            # APPROVED | RESIZED | REJECTED
             side, approved_qty, requested_qty, risk_amount,
             reference_price, stop_loss, take_profit,
             checks,            # one RiskCheck per gate, in evaluation order
             reject_code, reason, equity, policy_version)
```

`policy_version` is the fingerprint of the configuration in force, so a decision can always be
read against the limits that produced it. `requested_qty` is what sizing asked for;
`approved_qty` is what survived the caps.

A real `RESIZED` decision (checks that simply passed are left out):

```json
{"decision_id": "dea5f2cca1c0c588aa6148aa", "intent_id": "d64b610f76bc635d6d4ad8d6f4ab2c4f",
 "book": "shadow", "strategy_id": "london_breakout", "symbol": "EUR_USD",
 "ts": "2026-10-22T09:15:00.000000Z", "action": "RESIZED", "side": "SELL",
 "approved_qty": "156333", "requested_qty": "168695", "risk_amount": 231.37,
 "reference_price": "1.08439", "stop_loss": "1.08582", "take_profit": "1.08092",
 "checks": [
   {"name": "strategy_state", "passed": true, "code": "OK", "detail": "HEALTHY"},
   {"name": "data", "passed": true, "code": "OK", "value": 1000.0, "limit": 5000.0},
   {"name": "regime", "passed": true, "code": "OK", "detail": "RANGE_BOUND"},
   {"name": "execution", "passed": true, "code": "OK", "detail": "spread 0.80 pips",
    "value": 0.8, "limit": 2.5},
   {"name": "sizing_base", "passed": true, "code": "OK",
    "detail": "bucket 49933.99 x weight 1 x 0.5%", "value": 249.67},
   {"name": "sizing", "passed": true, "code": "OK", "detail": "risk 249.67 over 14.3 pips",
    "value": 168695.0},
   {"name": "group_exposure", "passed": false, "code": "MAX_GROUP_EXPOSURE",
    "detail": "cap is binding", "value": 168695.0, "limit": 156333.16}
 ],
 "reject_code": null, "reason": "resized to fit caps", "equity": 99867.98,
 "policy_version": "54fbbdfb4248950a"}
```

Check names, in order: `intent`, `system_state`, `strategy_state`, `positions`, `data`, `session`,
`regime`, `execution`, `sizing_base`, optional scalers (`risk_ceiling`, `confidence`, `health`,
`correlation_stress`, `guarded_stage`), `sizing`, then the caps `trade_leverage`,
`capital_bucket`, `symbol_exposure`, `group_exposure`, `currency_exposure`, `gross_exposure`,
`net_exposure`, `margin`, `instrument_max`, `portfolio_heat`, `correlated_cluster`,
`portfolio_risk`, and finally `throttle`.

## 5. Order

```python
Order(order_id, idempotency_key, book, strategy_id, symbol, side, order_type,
      role,                    # ENTRY | EXIT | STOP_LOSS | TAKE_PROFIT | FLATTEN
      qty, created_ts, updated_ts,
      tif,                     # GTC | IOC | FOK
      limit_price, stop_price, reduce_only,
      status, filled_qty, avg_fill_price, broker_order_id,
      intent_id, correlation_id, position_id,
      protect_stop, protect_take_profit,   # the protection an entry will need once it fills
      reference_price, signal_ts, submitted_ts, expire_ts,
      cancel_requested, submit_attempts, reason, version)
```

`order_id` is the venue's client order id. Every order except an entry is `reduce_only`: it can
shrink or close a position and can never open or reverse one. `version` increases with every
change.

```json
{"order_id": "ts-E-f377e91062e6c7458852fc", "idempotency_key": "7f575c33b3103e0e0a4038821cca0307",
 "book": "shadow", "strategy_id": "london_breakout", "symbol": "GBP_USD", "side": "BUY",
 "order_type": "MARKET", "role": "ENTRY", "qty": "103950", "tif": "FOK", "reduce_only": false,
 "status": "CREATED", "filled_qty": "0", "position_id": "p74dc53fcd4d05dc6655614b",
 "protect_stop": "1.25018", "protect_take_profit": "1.25714", "reference_price": "1.25253",
 "signal_ts": "2026-10-22T09:00:00.000000Z", "expire_ts": "2026-10-22T09:00:30.000000Z",
 "reason": "range breakout up", "version": 0}
```

### Order life cycle

```
CREATED --> PENDING_SUBMIT --> SUBMITTED --> PARTIALLY_FILLED --> FILLED
   |              |                |                 |
   |              +----------------+-----------------+--> CANCELED | REJECTED | EXPIRED | FAILED
   +--> CANCELED | REJECTED | FAILED                      (REJECTED only before any fill)
```

| From | Allowed next states |
| --- | --- |
| `CREATED` | `PENDING_SUBMIT`, `CANCELED`, `REJECTED`, `FAILED` |
| `PENDING_SUBMIT` | `SUBMITTED`, `PARTIALLY_FILLED`, `FILLED`, `CANCELED`, `REJECTED`, `EXPIRED`, `FAILED` |
| `SUBMITTED` | `PARTIALLY_FILLED`, `FILLED`, `CANCELED`, `REJECTED`, `EXPIRED`, `FAILED` |
| `PARTIALLY_FILLED` | `FILLED`, `CANCELED`, `EXPIRED`, `FAILED` |
| `FILLED`, `CANCELED`, `REJECTED`, `EXPIRED`, `FAILED` | terminal |

Any other move raises `InvalidTransition`. Three rules give the machine its meaning:

* **`CREATED` is durable.** The order is in the store and the journal before the request leaves.
* **`PENDING_SUBMIT` means "the request may have reached the venue".** An order in that state is
  never sent again. It is resolved by looking it up by its client id, immediately when the outcome
  is unknown and again after `execution.pending_submit_timeout_s` and at every start-up.
* **A fill is a fact.** An execution reported for an order already written off (a cancel that lost
  the race, a submission believed to have failed) is applied anyway and flagged as anomalous; an
  order that turns out to be completely filled is corrected to `FILLED`.

`EXPIRED` is a resting entry past its lifetime (ours or the venue's). `FAILED` is an order that
never came to exist at the venue: it could not be sent, or the venue has no record of it.
`REJECTED` is the venue's refusal, which is final - asking again changes nothing.

### Protective orders

An entry carries `protect_stop` and `protect_take_profit`. When it fills - fully or partly - the
order manager makes one `STOP_LOSS` order (and one `TAKE_PROFIT`, if asked for) exist for exactly
the filled quantity. The invariants, re-established after every change and on every
reconciliation pass:

1. every open position has a confirmed working stop for its full quantity;
2. a replacement is placed first and what it replaces is cancelled afterwards, so tightening a
   stop never leaves a gap;
3. if a stop cannot be confirmed in `execution.stop_attempts` tries the position is closed at
   market, and if that fails the book enters `EMERGENCY_HALT`;
4. if only an *amendment* is refused, the previous stop stays in force and the plan is reverted to
   it - a refused update is not turned into a realised loss;
5. when a position is flat, every order that belonged to it is cancelled.

## 6. Fill, position, closed trade

```python
Fill(fill_id, order_id, broker_order_id, book, strategy_id, symbol, side, qty, price,
     commission, ts, role)

Position(position_id, book, strategy_id, symbol, qty, avg_price, entry_side, opened_ts,
         updated_ts, stop_loss, take_profit, protection_generation, entry_intent_id,
         initial_risk, realized_pnl, fees, entry_qty, entry_notional, exit_qty, exit_notional,
         entry_slippage, signal_ts, first_fill_ts, mark_price, unrealized_pnl,
         max_favorable, max_adverse, exit_reason)

ClosedTrade(trade_id, book, strategy_id, symbol, side, qty, entry_price, exit_price,
            opened_ts, closed_ts, pnl, fees, initial_risk, r_multiple, slippage_pips,
            signal_to_fill_s, max_favorable, max_adverse, exit_reason)
```

A fill is applied once per `(book, fill_id)`. Positions are kept per `(book, strategy, symbol)`,
so two strategies holding the same symbol are accounted separately while the venue nets them.
`qty` is signed. `initial_risk` is the money at risk to the first stop, which is what turns a
trade's PnL into an R multiple.

```json
{"trade_id": "t7f6b658397d31a0db79dfc4", "book": "shadow", "strategy_id": "london_breakout",
 "symbol": "GBP_USD", "side": "BUY", "qty": "103950", "entry_price": "1.25256",
 "exit_price": "1.24993", "opened_ts": "2026-10-22T09:00:01.000000Z",
 "closed_ts": "2026-10-22T09:16:40.000000Z", "pnl": "-273.38850", "fees": "0.0000",
 "initial_risk": "247.40100", "r_multiple": -1.105, "slippage_pips": 0.3,
 "signal_to_fill_s": 1.0, "max_favorable": "6.23700", "max_adverse": "-147.60900",
 "exit_reason": "stop_loss"}
```

The trade above lost 1.105 R, not 1 R: the stop was at 1.25018 and filled at 1.24993, because a
stop fills at the worse of its price and the market, plus slippage.

## 7. Halts: the safe-mode state

```python
Halt(key, level, scope, target, reason, since, clear, source)
```

| | Values |
| --- | --- |
| `level` | `NONE` < `HALT_NEW_ENTRIES` < `HALT_ENTRIES_TODAY` < `EMERGENCY_HALT` < `FLATTEN_AND_HALT` |
| `scope` | `GLOBAL`, `BOOK`, `STRATEGY`, `SYMBOL` (`target` names the book, strategy or symbol) |
| `clear` | `MANUAL` (an operator), `NEXT_TRADING_DAY` (the rollover), `CONDITION` (whoever raised it, once the condition is healthy) |

The mode of a scope is the highest level among the halts that apply to it. Halts are persisted;
`MANUAL` and `NEXT_TRADING_DAY` halts survive a restart, `CONDITION` halts are re-raised by their
owners if the condition still holds.

| Key | Raised by | Level | Scope | Clears |
| --- | --- | --- | --- | --- |
| `kill_switch` | API, CLI, kill file, configuration flag, chat command | `EMERGENCY_HALT` or `FLATTEN_AND_HALT` | global | manual |
| `manual:<scope>:<target or all>` | `tradesys halt` | as requested | as requested | manual |
| `breaker:daily_loss:<book>` | daily loss limit | `HALT_ENTRIES_TODAY` | book | next trading day |
| `breaker:max_drawdown:<book>` | drawdown limit | `EMERGENCY_HALT` or `FLATTEN_AND_HALT` | book | manual |
| `breaker:strategy:<id>` | strategy drawdown or losing streak | `HALT_NEW_ENTRIES` | strategy | manual |
| `breaker:guarded_daily:<id>` | guarded-stage daily loss | `HALT_ENTRIES_TODAY` | strategy | next trading day |
| `strategy_error:<id>` | exception in a strategy | `HALT_NEW_ENTRIES` | strategy | manual |
| `feed_link` | feed connection lost | `HALT_NEW_ENTRIES` | global | condition |
| `feed:<symbol>` | no quotes while the market is open | `HALT_NEW_ENTRIES` | symbol | condition |
| `gap:<symbol>` | missing bars | `HALT_NEW_ENTRIES` | symbol | condition |
| `news_calendar` | calendar out of date, with `stale_policy: halt_entries` | `HALT_NEW_ENTRIES` | global | condition |
| `broker:<book>` | venue unreachable | `HALT_NEW_ENTRIES` | book | condition |
| `broker_auth:<book>` | credentials refused | `EMERGENCY_HALT` | book | manual |
| `recon:<book>` | books and venue disagreed | `HALT_NEW_ENTRIES` | book | condition (clean passes) |
| `recon_unreachable:<book>` | reconciliation could not reach the venue | `HALT_NEW_ENTRIES` | book | condition |
| `recon_manual:<book>` | a difference the policy does not allow to be settled automatically | `EMERGENCY_HALT` | book | manual |
| `unprotected:<book>` | a position could neither be protected nor closed | `EMERGENCY_HALT` | book | manual |

`tradesys status` lists the active halts with their keys; `tradesys resume --key KEY` clears one.

## 8. Strategy health and rollout

### Health

```
            metrics at or beyond a "degrade" threshold         a "quarantine" threshold
 HEALTHY ------------------------------------------> DEGRADED ------------------------> QUARANTINED
    ^   <------------------------------------------      |                                   |
    |              metrics recover                        +-----------------------------------+
    |                                                                                        |
    |          probation_trades fresh trades grade HEALTHY                                   |
    +------------------------------------------------------ PROBATION <----------------------+
                                                            |      operator `reinstate`, or
                                                            |      auto_probation_after_hours
                                                            +--> QUARANTINED  (probation failed)
```

| State | New entries | Size multiplier |
| --- | --- | --- |
| `HEALTHY` | yes | 1 |
| `DEGRADED` | yes | `degraded_multiplier` |
| `PROBATION` | yes | `probation_multiplier` |
| `QUARANTINED` | no | - |

The grade is computed on the last `window_trades` closed trades once there are `min_trades`:
rolling expectancy in R, profit factor, realised against modelled slippage, and the median
signal-to-fill latency. A strategy can go from `HEALTHY` straight to `QUARANTINED`. Open positions
of a quarantined strategy keep their stops and may be closed by the strategy.

### Rollout

| `mode` | `stage` | Book | Authority |
| --- | --- | --- | --- |
| `shadow` | - | shadow | none: simulated fills on live prices |
| `paper` | - | paper | none at a real venue: full simulated order life cycle |
| `live` | `guarded` | live | real orders at `rollout.guarded.risk_multiplier` of the size, optional absolute cap, own daily loss limit, an alert per trade |
| `live` | `full` | live | real orders within the risk policy |

The defaults are `shadow` and `guarded`: authority has to be granted on purpose. A promotion is an
edit of the configuration; `tradesys promotion-check` prints the strategy's record against the
gate for its next step (`shadow_to_paper`, `paper_to_guarded`, `guarded_to_full`).

## 9. Deterministic identifiers

| Id | Construction |
| --- | --- |
| Idempotency key | `sha256("intent|<strategy>|<symbol>|<timeframe>|<bar_close_ms>|<side>|<intent_type>")`, first 32 hex digits |
| Intent id | the idempotency key |
| Order id | `<prefix>-<E|X|S|T|F>-<22 hex>` from `sha256("order|<role>|<key>|<generation>")`; `key` is the idempotency key for entries and exits, the position id for protective and flatten orders |
| Position id | `p` + 23 hex of `sha256("position|<book>|<strategy>|<symbol>|<entry key>")` |
| Decision id | `d` + 23 hex of `sha256("decision|<book>|<intent id>")` |
| Trade id | `t` + 23 hex of `sha256("trade|<position id>")` |

An order id is at most 32 characters and carries the configured prefix, which is how the
reconciler tells the system's own orders from anything else on the account. The generation counter
of protective orders is persisted before the id is used, so ids never repeat across restarts.

A strategy can therefore emit at most one intent per symbol, bar, side and type - and the system
can produce at most one order from it, however often the bar is delivered.

## 10. Audit journal

One JSON object per line in `journal/journal-YYYYMMDD.jsonl`:

```json
{"seq": 3, "ts": "2026-10-22T09:00:00.000000Z", "type": "INTENT", "payload": {...},
 "prev": "0d3a8add4d84...", "hash": "83dcb29d8357..."}
```

`hash` is the SHA-256 over the sequence number, timestamp, type, payload and the previous record's
hash. `tradesys verify-journal` re-computes the chain and reports the first record that does not
fit.

A crash can leave one unfinished line at the very end of the newest file. The writer moves it
aside (`torn-records.log`) at the next start, and readers stop in front of it. A line cut short
anywhere else means records are missing, and is reported as corruption. The chain proves the
order and the content of what it holds; it cannot show that records were removed from its end,
which is what a copy elsewhere (a backup, the PostgreSQL mirror's cursor) is for.

| Type | Written when |
| --- | --- |
| `ENGINE_START`, `ENGINE_STOP`, `ENGINE_FAULT` | the process starts, stops, or dies of an internal error |
| `WARMUP` | history has been replayed |
| `CONFIG_RELOAD` | a reload was applied or refused, with the changes and anything loosened |
| `REGIME` | a symbol's regime changed |
| `INTENT` | a strategy emitted an intent |
| `DECISION` | the risk engine answered it |
| `ORDER` | an order was created or changed state |
| `FILL` | an execution was applied |
| `PROTECTION` | a position's stop or target plan changed |
| `TRADE` | a position was closed |
| `CASH_ADJUSTMENT` | financing, a deposit or withdrawal, or a reconciled cash difference |
| `POSITION_ADJUSTMENT` | the reconciler corrected a position |
| `RECONCILIATION` | a reconciliation pass found something |
| `HALT` | a safe mode was raised or cleared (`active`), or a breaker tripped (`kind`) |
| `KILL_SWITCH` | the kill switch was engaged or released, or positions were flattened (`action`) |
| `HEALTH` | a strategy's health state changed |
| `INCIDENT` | something needed attention: an anomalous fill, a failed stop update, an emergency close |
| `EOD` | the trading day closed, with its equity figures |

With `persistence.fsync: critical` the records an account cannot be reconstructed without -
`ORDER`, `FILL`, `HALT`, `KILL_SWITCH`, the adjustments and `RECONCILIATION` - are flushed to disk
before the engine continues.

## 11. State store

`state.sqlite` in the data directory, SQLite in WAL mode, one writer.

| Table | Key | Holds |
| --- | --- | --- |
| `intents` | `(book, intent_id)` | accepted intents - the dedupe key |
| `risk_decisions` | `decision_id` | every decision with its checks |
| `orders` | `order_id` | current state of every order |
| `order_events` | autoincrement | every status change of every order |
| `fills` | `(book, fill_id)` | executions - applied once |
| `positions` | `(book, strategy_id, symbol)` | open positions |
| `trades` | `trade_id` | closed trades |
| `cash_events` | `(book, event_id)` | financing and transfers - applied once |
| `equity_snapshots` | `(book, ts)` | equity curve |
| `heartbeats` | `ts` | engine heartbeat rows |
| `kv` | `key` | halts, breaker baselines, health, cool-downs, ledger totals, venue cursors |
| `meta` | `key` | schema version |

## 12. Process contract

| Exit status | Meaning | Watchdog reaction |
| --- | --- | --- |
| 0 | clean stop (operator, signal, or the end of a replay) | exits as well |
| 70 | internal fault: state can no longer be trusted | restart with back-off |
| 75 | another engine holds the data directory | wait and retry during the start-up grace, then give up |
| 78 | configuration or credentials refused, or no POSIX file locks on this operating system | do not restart; alert; cancel entries an earlier engine left resting at a real venue |

Files in `system.data_dir`:

| File | Purpose |
| --- | --- |
| `engine.lock` | single-instance lock |
| `heartbeat.json` | written by the core loop; a wedged loop goes stale even if the process lives |
| `KILL` | kill switch. First word `HALT` or `FLATTEN`, the rest is the reason; an empty file means halt. Written durably; a later halt never replaces a `FLATTEN` |
| `state.sqlite` | state store |
| `journal/` | audit journal |
| `logs/` | structured JSON log, rotated |
