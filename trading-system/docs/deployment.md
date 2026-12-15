# Deployment, testing and rollout

How to put the system on a host, prove it there, and hand it authority in steps. Every
command in this document was run while writing it, except where a line says otherwise;
[section 12](#12-what-was-and-was-not-verified) lists exactly what was and was not verified.

Three rules run through all of it:

1. **Nothing trades real money until it has been watched doing the same thing on a practice
   account.** The engine enforces part of this (a real-money account needs an explicit
   acknowledgement in the environment); the rest is the checklist in section 7.
2. **Authority is given by a person, in the configuration, one step at a time.** The system
   measures the evidence (`tradesys promotion-check`); it never promotes itself.
3. **When in doubt, halt.** `tradesys kill` is always safe, works with the engine down, and
   never removes a protective stop.

Contents: [1 Prerequisites](#1-prerequisites) ·
[2 Install](#2-install) ·
[3 Configure](#3-configure) ·
[4 Test before anything runs](#4-test-before-anything-runs) ·
[5 Run](#5-run) ·
[6 Operate](#6-operate) ·
[7 Phased rollout](#7-phased-rollout) ·
[8 Kill switch and emergencies](#8-kill-switch-and-emergencies) ·
[9 Alerts](#9-alerts-what-each-one-asks-of-you) ·
[10 Failure drills](#10-failure-drills) ·
[11 Routine care](#11-routine-care) ·
[12 Verified and not verified](#12-what-was-and-was-not-verified)

---

## 1. Prerequisites

| Need | Why |
|---|---|
| A Linux host that stays up, with outbound HTTPS to the venue | The engine is one process pair (watchdog and engine) per account. |
| **A disciplined clock** (chrony or systemd-timesyncd, in sync) | Bar boundaries, order expiry, the trading-day rollover and staleness checks all read the host clock. A clock that is minutes off trades on the wrong bars. |
| Python 3.11 or later, or Docker | The tests ran on Python 3.13; the image uses 3.13. |
| A dedicated service account and a data directory only it can read | The data directory holds the ledger, the audit journal and the kill-switch file. |
| Disk: a few GB free, monitored | Below `watchdog.min_free_disk_mb` the kill switch engages: without disk there is no audit trail. |
| An alert channel that reaches a person (Telegram, Discord, webhook or e-mail) | "Hands-free" means nobody has to watch it, not that nobody is told. |
| One venue account per engine, used by nothing else | The engine treats positions it did not open as a fault (`unknown_position_policy`). |

One engine owns one data directory (`engine.lock`); a second start on the same directory exits
with status 75. Two engines on one venue account need different `system.client_id_prefix`
values, and are best avoided.

Linux is where the system was built and tested. For a Mac there is the offline kit of
section 2C; it has not been run on a Mac (section 12). On Windows the engine runs inside WSL 2
or the container only: it relies on POSIX file locks and signals, and where there are none it
refuses to start (status 78) and says why.

## 2. Install

Pick one. All of them install the dependency versions pinned in `requirements.lock`, which
are the versions the test-suite ran against. A and B are for a host that trades; C is for
research, paper and shadow trading on a computer of your own.

### A. Host service (systemd)

```bash
# service account, directories
sudo useradd --system --user-group --home-dir /var/lib/tradesys --shell /usr/sbin/nologin tradesys
sudo install -d -o tradesys -g tradesys -m 0700 /var/lib/tradesys
sudo install -d -o root -g tradesys -m 0750 /etc/tradesys

# the package, in its own virtual environment (run from trading-system/;
# Debian and Ubuntu need the python3-venv package for this)
sudo python3 -m venv /opt/tradesys/venv
sudo /opt/tradesys/venv/bin/pip install -c requirements.lock ".[postgres]"

# configuration and secrets
sudo install -o root -g tradesys -m 0640 config/system.example.yaml   /etc/tradesys/system.yaml
sudo install -o root -g tradesys -m 0640 config/calendar.example.yaml /etc/tradesys/calendar.example.yaml
sudo install -o root -g tradesys -m 0640 .env.example                 /etc/tradesys/tradesys.env
sudo install -m 0644 deploy/systemd/tradesys.service /etc/systemd/system/tradesys.service
```

Then set `system.data_dir: /var/lib/tradesys` in `/etc/tradesys/system.yaml`, fill in
`/etc/tradesys/tradesys.env`, and continue with section 3. Do not start the unit yet.

Operator commands need the same environment as the service. A shell function keeps them short;
the rest of this document writes `ts` for it:

```bash
ts() {
  sudo -u tradesys sh -c \
    'set -a; . /etc/tradesys/tradesys.env; set +a; exec /opt/tradesys/venv/bin/tradesys "$@"' sh "$@"
}
ts validate-config -c /etc/tradesys/system.yaml
```

### B. Container (Docker Compose)

```bash
cp .env.example .env && chmod 600 .env          # then fill it in
cp config/system.example.yaml config/system.yaml
# in config/system.yaml:  system.data_dir: /var/lib/tradesys
docker compose --env-file .env -f deploy/docker-compose.yml build
```

The image runs as an unprivileged user (uid 10001), keeps all state in the `tradesys-data`
volume, publishes no port, and reports healthy while the engine's heartbeat is fresh. Operator
commands run inside the container, where the control API listens on loopback:

```bash
ts() { docker compose --env-file .env -f deploy/docker-compose.yml exec engine tradesys "$@"; }
ts status -c /etc/tradesys/system.yaml
```

Behind a TLS-inspecting proxy, pass its CA bundle to the build as a secret (it is used for the
downloads and not stored in the image):
`docker build --secret id=ca_bundle,src=/path/to/ca.crt -f deploy/Dockerfile -t tradesys:local .`

### C. Your own computer, with or without a network

No service account is needed for research, paper and shadow trading. The project folder
installs into itself and is operated from there; state goes to `var/` beside the code.

```bash
sh install.sh            # once
./ts start
```

**`install.sh`** works only inside the project folder and writes nothing outside it:

1. It picks a Python: the one named by `TRADESYS_PYTHON`; otherwise the one an offline kit
   brings, unpacked into `.python/`; otherwise a Python 3.11 to 3.14 found on the computer
   (not Apple's `/usr/bin/python3`, which is a placeholder for the developer tools).
2. It creates the virtual environment `.venv/` with it.
3. It installs the dependencies at the versions of `requirements.lock`, pytest, and the
   project itself in editable mode: from `wheelhouse/` when the folder has one, and then no
   network is used; from the package index otherwise.
4. It runs `./ts check`, unless told `--no-check`.

What the tools printed is in `install.log`. The installer refuses to run while tradesys is
running from the folder. The environment records where the folder is, so after moving or
renaming the folder, run the installer again (`./ts` says so when that is the case). To remove
everything: `./ts stop`, then delete the folder.

**`./ts`** is the `tradesys` command for this folder, with what a server gets from systemd or
Docker added:

| Command | What it does |
|---|---|
| `./ts start` | The first time, copies `config/system.example.yaml` to `config/system.yaml` and creates `.env` with a random control token, readable by its owner only. Starts the watchdog detached from the terminal (it survives closing the window; its output goes to `var/logs/watchdog.out`), waits for the engine's first heartbeat and prints the status. With `--awake`, on macOS, `caffeinate` holds off idle sleep for as long as the watchdog lives. |
| `./ts stop` | Asks the engine to stop and waits until the watchdog has gone. |
| `./ts status`, `kill`, `resume`, and every other `tradesys` command | Passed on with `-c config/system.yaml` and the token. `./ts resume` also removes the kill file (`--remove-kill-file`). |
| `./ts check` | The self-check, in a temporary folder with a data directory, control port and token of its own: the folder's configuration is valid; price data is generated; a backtest runs and its journal verifies; a watchdog and engine start, answer, are halted by the kill switch and released again, stop with status 0, and their journal verifies. It does not touch `var/` or a running engine. |
| `./ts logs [N]` | The last lines of `var/logs/engine.log`. |
| `./ts test` | The test-suite. |

Where sections 5 to 11 write `ts COMMAND -c /etc/tradesys/system.yaml`, here it is
`./ts COMMAND`. Nothing restarts tradesys after the computer itself was restarted: run
`./ts start` again (the kill switch and all halts are still in force then, as after any
restart). Logging out can end it as well, and on a Mac that is to be expected; `./ts start`
on an installation that is still running says so and changes nothing.

With the example configuration the system makes no connection to anything: the feed is the
built-in generator (`data.feed.type: synthetic`, or `replay` for bar files of your own), every
book is on the simulated venue, the only alert sink is the log, and the control API listens on
loopback. A connection is needed for a real venue (`books.live`, `data.feed.type: oanda`,
`tradesys fetch-history`), for the Telegram, Discord, webhook and e-mail sinks, and for a
PostgreSQL mirror that is not on the same machine. `install.sh` leaves the PostgreSQL driver
out; `.venv/bin/pip install -c requirements.lock -e ".[postgres]"` adds it.

**An offline kit** is one zip file that installs on a computer with no network at all. Build
it where there is one, on any system, with a Python 3.11 or later that has pip (this folder's
own `.venv/bin/python` will do):

```bash
python scripts/make_offline_kit.py --target macos-arm64       # a Mac with an Apple chip, macOS 11+
python scripts/make_offline_kit.py --target linux-x86_64      # Linux with glibc 2.28 or later
```

It writes `dist/tradesys-offline-TARGET.zip`, which unpacks to one folder, `tradesys-offline/`:

- the project: every file that git tracks;
- `wheelhouse/`: each dependency as a wheel for the target (what the engine needs, pytest, the
  build backend and pip), with the files `PLATFORM` and `PYTHONS` that tell the installer what
  the kit fits;
- `wheelhouse/python/`: CPython 3.13 for the target, the `install_only_stripped` build of the
  python-build-standalone project, unmodified, and pinned in the script by its SHA-256;
- `START-HERE.txt`, instructions for someone who has never opened a terminal, and `KIT.json`:
  the commit the kit was built from, its wheels and the checksum of its Python.

A kit is written only if it would install. The builder works out the dependency closure for
the *target* (its environment markers, wheel tags and Python version, not those of the machine
the builder runs on), has pip confirm it in a dry run that may use only the kit's wheels, and
for a Mac reads every compiled file in the wheels and in Python for its chip, its code
signature and the macOS version it needs. `--python 3.12 3.13` adds wheels for more Python
versions, and `--no-runtime` leaves Python out, for a computer that has one.

On the target: unzip, then `sh install.sh` in the folder.

**macOS and downloaded files.** macOS marks a downloaded file as quarantined. Archive Utility
passes the mark on to everything it unpacks, and so does the `tar` of macOS; a marked program
that Apple has not notarised is refused when it is first run. The Python in a kit is not
notarised, and neither is any wheel from the package index. So the installer is started as
`sh install.sh` (a script that is only read is not refused), it compares the Python archive
with its checksum and unpacks it as `gzip -dc ARCHIVE | tar -xf -` (reading from a pipe, tar
has no file to take the mark from), and it writes its own copy of `ts`. The effect is that
macOS is not asked about this Python, which is where a Python installed by Homebrew, pyenv or
uv stands as well: they download with their own tools, and nothing they unpack is ever marked.
To have a Python that Apple has checked, take `wheelhouse/python/` out of the kit (or build it
with `--no-runtime`), install Python 3.13 with the installer from python.org, and then run
`sh install.sh`. A kit has not been run on a Mac: see section 12.

**The container without a network.** Build the image while online; after that it needs nothing
from outside. One engine, with its state in a named volume:

```bash
cp config/system.example.yaml config/system.yaml    # then set system.data_dir: /var/lib/tradesys
docker build -f deploy/Dockerfile -t tradesys:local .
docker run -d --name tradesys --init --network none \
  -e TRADESYS_API_TOKEN="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')" \
  -v "$PWD/config:/etc/tradesys:ro" -v tradesys-data:/var/lib/tradesys tradesys:local
docker exec tradesys tradesys status -c /etc/tradesys/system.yaml
```

**Windows.** Use WSL 2 (`wsl --install` in an administrator PowerShell, restart, open Ubuntu,
check that `python3 --version` says 3.11 or later, then `sh install.sh` inside it, or the
`linux-x86_64` kit), or Docker Desktop with the commands above. Neither was tried while
building this.

## 3. Configure

`config/system.example.yaml` documents every setting next to its value. What to decide:

- [ ] **Instruments and their cost model** (`instruments[].sim`). Paper fills, shadow fills and
      every backtest are priced by it. Set spread, slippage, commission and swap at or above
      what your venue charges. The swap figures shipped are placeholders.
- [ ] **Risk policy** (`risk`). Read every limit; the defaults are conservative, not yours.
- [ ] **Strategies**: which ones, on which symbols, with what `capital_weight`. Start every
      strategy in `mode: shadow` or `mode: paper`.
- [ ] **News calendar** (`news.calendar_file`). The shipped file contains labelled placeholder
      events. Replace it with real events, and keep it current: past `valid_until` the engine
      halts new entries (`NEWS_CALENDAR_STALE`) rather than trade through news it cannot see.
- [ ] **Alert sinks** (`alerts.sinks`). At least one that reaches a person.
- [ ] **Secrets**, in the environment file only. The configuration names variables; it never
      contains a secret. `TRADESYS_API_TOKEN` must be at least 16 characters.

Validate after every edit. It checks the schema, builds a throw-away engine exactly as a real
start would, and reports the policy version (a hash of the effective configuration, which is
also written to the journal at every start):

```bash
ts validate-config -c /etc/tradesys/system.yaml       # exit 0 valid, 78 refused
```

YAML reads a bare `off` as `false`; write `risk.kill_switch: "off"` with quotes. Repeated keys
are refused rather than silently merged.

## 4. Test before anything runs

- [ ] **The test-suite passes on the deployment host's Python** (from a source checkout):

  ```bash
  python3 -m venv .venv && .venv/bin/pip install -c requirements.lock -e ".[dev,postgres]"
  .venv/bin/python -m pytest          # PostgreSQL tests are skipped unless TRADESYS_TEST_POSTGRES_DSN is set
  .venv/bin/ruff check src tests && .venv/bin/mypy
  ```

- [ ] **A backtest runs your configuration through the production engine.** The backtest is not
      a separate simulator: it drives the same engine, risk gate and order manager with a
      simulated clock. With real history from the venue (needs the OANDA variables):

  ```bash
  tradesys fetch-history -c config/system.yaml --out data --bars 20000
  tradesys backtest -c config/system.yaml --data data --out research/run1 --journal
  tradesys verify-journal --dir research/run1/journal
  ```

  Without an account, `tradesys gen-data -c config/system.yaml --out data --days 60` writes
  synthetic bars. They exercise the machinery; they say nothing about any strategy's edge.

  Bar files of your own are `<SYMBOL>_<TIMEFRAME>.csv` (for example `EUR_USD_M5.csv`) in UTF-8
  with the header `timestamp,open,high,low,close,volume`, where `timestamp` is the bar's
  opening time in ISO-8601 with a zone, and rows are in increasing time order. A file that is
  not so (another encoding, a missing column, a value that is not a number, rows out of
  order) is refused with the file and line named, not repaired. Implausible prices in a
  well-formed file are judged by the data guard at run time, exactly as live data is.
  `--start` and `--end` take a date (`2026-03-10`, midnight UTC) or a full timestamp with a
  zone.

- [ ] **Walk-forward, not in-sample tuning.** `tradesys walk-forward -c config/system.yaml
      --spec config/walk_forward.example.yaml --data data --out research/wf1` selects parameters
      on each training window and scores them only on the window that follows. Judge a strategy
      by the stitched out-of-sample result, and be suspicious of anything that needs a narrow
      parameter range to look good.
- [ ] **Read the report's cost lines.** A strategy whose expectancy disappears when
      `instruments[].sim` slippage is doubled does not have an edge you can collect.
- [ ] **Understand every halt in the backtest report** before going further. Halts are the
      system working; you should know why each one happened.

## 5. Run

Run the **watchdog**. It starts the engine as a child process, supervises it from outside, and
is the thing systemd or Docker should manage.

```bash
sudo systemctl enable --now tradesys            # host
docker compose --env-file .env -f deploy/docker-compose.yml up -d     # container
```

What a healthy start looks like, in order: configuration loaded and validated; data-directory
lock taken; state store and journal opened and checked; halts and strategy health restored; each
book connects to its venue, restores its ledger, resolves orders that were in flight
(`oms.recover`) and reconciles against the venue; kill-switch flag and kill file checked;
warm-up bars loaded; live subscription. Then `ENGINE_STARTED` is alerted and `ts health` exits 0.

```bash
ts health -c /etc/tradesys/system.yaml          # exit 0 while the heartbeat is fresh (no token needed)
ts status -c /etc/tradesys/system.yaml          # safe mode, halts, books, strategy health
```

### Exit statuses and what restarts

| Status | Meaning | Watchdog | systemd unit / compose |
|---|---|---|---|
| 0 | Clean stop (`ts stop`, SIGTERM) | exits 0 | stays stopped |
| 70 | Engine fault | restarts the engine with back-off; after `max_restarts` inside `restart_window_s` it engages the kill switch, secures the venue itself (cancels resting entries; closes positions if `flatten_on_recovery_failure`) and exits 70 | restarts the watchdog a few times; the engine then starts halted, because the kill file is still there |
| 75 | Another engine holds the data directory | waits `startup_grace_s`, then exits 75 | restarts |
| 78 | Configuration or credentials refused, or an operating system the engine cannot run on | exits 78 without restarting; with a real venue configured it first cancels the entry orders an earlier engine may have left resting (`ENTRIES_CANCELLED`) | **not restarted**: fix the configuration |

On a clean stop the engine cancels its resting entry orders at a real venue. Open positions
stay open and **keep their protective orders at the venue**; they are picked up again at the
next start.

If the watchdog is told to stop while there is no engine to shut down cleanly (it had
crashed and was waiting to be restarted, or it ignored SIGTERM and was killed), the watchdog
cancels those resting entries itself and says so (`STOPPED_WITHOUT_ENGINE`, then
`ENTRIES_CANCELLED`): an entry that fills while nothing is running would have no stop placed
for it. The kill switch is not touched, so the next start is an ordinary one. If the venue
cannot be reached for this, the alert is `EMERGENCY_INCOMPLETE`, the watchdog exits 70, and
the venue's own order list is the place to look.

### A machine that sleeps

A server never sleeps; a laptop does, and while it sleeps nothing runs: no decisions, no stop
updates, no reconciliation. Positions at a real venue are protected only by the stops resting
there. When the machine wakes, the heartbeat is as old as the sleep and so is the market data,
although nothing is wrong with the engine. The watchdog recognises this in its own clocks (the
wall clock is suddenly far ahead of the time the machine has been running), says so
(`CLOCK_JUMP`, with the length of the gap) and gives the engine `heartbeat_timeout_s` of running
time to write a new heartbeat and receive market data before it judges either again. An engine
that does not come back in that time is restarted as usual. A clock that is set forward by more
than half of `heartbeat_timeout_s` looks the same and is treated the same.

The engine itself carries on from where it was. Bars it missed are delivered late by the feed
and only extend the history: no position is opened on a bar that closed while the machine was
asleep. The journal simply has no records for that time; its hash chain shows that none are
missing. To keep a personal computer trading it has to be kept awake: on macOS
`./ts start --awake` (it runs `caffeinate -i -w` on the watchdog, which holds off idle sleep
but not the sleep of a closed lid), otherwise the energy settings of the system.

## 6. Operate

All of these act on the running engine through the control API on loopback, and need
`TRADESYS_API_TOKEN` in the environment (the `ts` function provides it).

| Command | Effect |
|---|---|
| `ts status -c CFG [--json]` | Safe mode, active halts with their keys, books, strategy health. |
| `ts halt -c CFG [--scope book\|strategy\|symbol --target X] [--level entries\|emergency\|flatten]` | Stop new entries for the system or part of it. Exits keep working. |
| `ts resume -c CFG [--key KEY]` | Clear the kill switch and operator halts, or one halt by key. Halts raised by a breaker clear by their own rule (next trading day, or the condition recovering). |
| `ts flatten -c CFG [--book B] [--strategy S]` | Close positions now, without halting. |
| `ts kill -c CFG [--flatten]` | Kill switch. See section 8. |
| `ts reload -c CFG` | Hot-reload `risk`, `alerts`, `news`, `rollout` and strategy tuning (`capital_weight`, `risk_per_trade_pct`, `max_positions`, `cooldown`, `allowed_regimes`, `allowed_sessions`, `params`). Anything else in the file changed: the reload is refused as a whole and the running policy is untouched. A change that loosens the policy is applied and reported as `LOOSENED` in a `CONFIG_RELOADED` warning. |
| `ts reinstate -c CFG --strategy S [--no-probation]` | Lift a health quarantine. Without the flag the strategy returns on probation at reduced size. |
| `ts stop -c CFG` | Clean stop; the watchdog does not restart it. |
| `ts promotion-check -c CFG [--strategy S]` | Measure recorded results against the next rollout gate. Reads the state store; needs no running engine. |
| `ts verify-journal -c CFG` | Verify the audit journal's hash chain from the first record. |

With `commands: true` on the Telegram sink, `/status`, `/halt`, `/resume`, `/kill`,
`/flatten`, `/reinstate` and `/reload` are accepted from the configured chat and from nowhere
else. Three things to know about that channel:

- **Everybody in the configured chat can command the system.** Make it a private chat with the
  bot, or a group that holds operators only.
- A command that waited more than two minutes for the engine (it was down, or restarting) is
  **not run** when the engine comes back; the chat is told which commands were ignored. The
  exceptions are `/kill` and `/halt`, which are honoured however late they are read, exactly
  like a kill file written while the engine was down.
- In a group with several bots, a command addressed to another bot (`/status@other_bot`) is
  ignored.

Changing a strategy's `mode` or `stage`, the strategy set, instruments, venues or timeframes
needs a restart, so that warm-up, subscriptions and reconciliation run against the new shape.

## 7. Phased rollout

Each strategy moves through the stages on its own. A stage is a line in the configuration
(`mode`, `stage`); moving on is an edit made by a person, followed by a restart. The gates
(`rollout.gates`) say what evidence that edit should wait for, and `promotion-check` measures
it from what the engine recorded: trades, days, expectancy in R, profit factor, drawdown,
realised slippage against the modelled slippage, and the order reject rate.

| Stage | Configuration | Orders go to | Purpose |
|---|---|---|---|
| 0 Crawl | (backtest, walk-forward) | nowhere | Is there anything worth measuring, after costs, out of sample? |
| 1 Shadow | `mode: shadow` | simulated venue, isolated shadow book | Measure on live prices with no way of sending an order: the schema refuses any real venue for the shadow book. |
| 2 Paper | `mode: paper` | simulated venue, paper book | The full pipeline at full size against the portfolio's shared limits. |
| 3 Guarded live | `mode: live`, `stage: guarded` | the real venue | Real fills at `rollout.guarded.risk_multiplier` of normal size (a tenth, as shipped), under a per-strategy daily loss limit, with an alert on every trade. |
| 4 Full | `mode: live`, `stage: full` | the real venue | Normal size. Health scoring and every portfolio limit still apply. |

### Stage 0 → 1: into shadow

- [ ] Section 4 done; walk-forward out-of-sample expectancy is positive after costs.
- [ ] The strategy is in the configuration with `mode: shadow`; `validate-config` passes.
- [ ] Alerts reach a person (send yourself a test by running the kill drill of section 10).

### Stage 1 → 2: shadow to paper

- [ ] `ts promotion-check -c CFG --strategy S` passes `shadow_to_paper` (exit 0).
- [ ] The shadow results resemble the walk-forward results. A strategy that behaves differently
      on live prices than on history is telling you about the history.
- [ ] Edit `mode: paper`, validate, restart.

### Stage 2 → 3: paper to guarded live

Do this **on a practice account first**, for the whole system, before any real-money account:

- [ ] `books.live.venue: {type: oanda, environment: practice, ...}`, `data.feed.type: oanda`,
      credentials in the environment file. `TRADESYS_ALLOW_LIVE_TRADING` stays unset: a practice
      account does not need it, and without it the engine refuses a real-money account.
- [ ] **The practice-account checklist below is complete.** The OANDA adapter was written from
      the published API documentation and tested only against a local fake; this checklist is
      where it meets the real API for the first time.
- [ ] `promotion-check` passes `paper_to_guarded`.
- [ ] Edit `mode: live`, `stage: guarded`, validate, restart.

#### Practice-account checklist (run once per venue account type, and after venue API changes)

- [ ] `fetch-history` returns bars for every instrument, and the engine warms up from them
      (candle shape: `complete`, `time`, `mid.o/h/l/c`, `volume`).
- [ ] An entry fills; its **stop appears at the venue as a separate order within seconds**, and
      `ts status` shows no `unprotected` halt (`ts status --json` lists an empty `unprotected`
      for the book). Note how long that took (see the limitation in section 12).
- [ ] The take-profit and the stop are both visible at the venue; when one fills, the other is
      cancelled and nothing is left resting (no orphaned exits).
- [ ] **A reduce-only order never opens or flips a position.** Close a position by hand at the
      venue, then let the system send its exit: the venue must refuse or cancel it, not open the
      opposite position.
- [ ] A filled or cancelled order can still be found (the adapter resolves it from the account's
      transaction log; confirm reconciliation stays clean after fills).
- [ ] Partial fills (use a size the venue will split, or a limit entry in a thin hour): the
      stop covers exactly the filled quantity at every step.
- [ ] Restart the engine with a position open: it reattaches to the same position and stop, and
      places nothing twice.
- [ ] Cut the network for two minutes with a position open: entries halt, the stop stays at the
      venue, and after reconnection reconciliation reports no difference.
- [ ] Place an order by hand on the account: it is reported (`foreign_orders: alert`) and not
      touched. Open a position by hand: it is handled as `unknown_position_policy` says.
- [ ] `ts kill`, `ts kill --flatten` and `tradesys emergency --flatten` (engine stopped) each do
      what section 8 says.
- [ ] Leave it running across a weekend: `weekend_flatten_min` closes positions before the
      weekly close if configured; stops are not amended while the market is closed
      (`STOP_UPDATE_DEFERRED`); Monday's open produces no duplicate orders.
- [ ] Realised slippage in `promotion-check` is within `max_slippage_ratio` of the modelled
      slippage. If it is not, the cost model was optimistic: fix `instruments[].sim` and go back
      to section 4.

#### Real money

- [ ] Every box above is ticked on the practice account, with the configuration you will run.
- [ ] `books.live.venue.environment: live`, `data.feed.environment: live`, real-account
      credentials, and `TRADESYS_ALLOW_LIVE_TRADING=I_ACCEPT_THE_RISK` in the environment file.
- [ ] Only the strategies that passed `paper_to_guarded` are `mode: live`, all `stage: guarded`.
- [ ] `risk.breakers.daily_loss_pct` and `risk.breakers.max_drawdown_pct` are amounts you accept
      losing.
- [ ] Someone is reachable for the first full trading week.

### Stage 3 → 4: guarded to full

- [ ] `promotion-check` passes `guarded_to_full` **on real fills**.
- [ ] No unexplained `RECONCILIATION`, `UNEXPECTED_FILL`, `FOREIGN_FILL` or `ORDER_OUTCOME_UNKNOWN`
      alert in the guarded period.
- [ ] Edit `stage: full`, validate, restart. Promote one strategy at a time.

Demotion needs no gate: set a strategy back to `paper` or `shadow` whenever you doubt it. The
system also demotes on its own, within the stage: a strategy whose health score decays is cut
to reduced size (`DEGRADED`) and then quarantined (`QUARANTINED`, no new entries) until a person
reinstates it.

## 8. Kill switch and emergencies

| Situation | Do | What happens |
|---|---|---|
| Something looks wrong | `ts kill -c CFG` | `EMERGENCY_HALT`: no new entries, resting entry orders cancelled. **Positions stay open with their stops.** |
| Get out now | `ts kill -c CFG --flatten` | `FLATTEN_AND_HALT`: as above, and every position is closed with reduce-only market orders. |
| The engine is down or unresponsive | `ts kill` still works | The kill file is written first, so an engine that starts later starts halted. |
| The engine is down and positions must be secured | `ts emergency -c CFG [--flatten]` | Talks to the venue directly, without the engine: kill file, cancel this system's resting entries, optionally close positions. Safe to run twice. Covers every book configured on a real venue, also one whose strategies are switched off. Exits 0 only if the kill file is in place and every venue was secured. |
| No shell | Telegram `/kill`, or create an empty file named `KILL` in the data directory | The engine watches for the file. |
| Planned freeze | `risk.kill_switch: halt` (or `flatten`) and `ts reload` | Engaged at every start and reload while the flag is set. To end it: set the flag back to `"off"`, `ts reload`, then `ts resume`. |

The four ways in (API, command line, file, configuration flag) all end in the same halt, and
the watchdog uses the same path when it gives up on restarting the engine.

About the kill file itself:

- Its first word decides: `FLATTEN` closes positions as well, anything else (or an empty file)
  halts and keeps them. The rest is the reason. `echo FLATTEN margin call > KILL` works.
- **A flatten is never withdrawn by a later, milder kill.** `ts kill` after `ts kill --flatten`
  leaves `FLATTEN` in the file: the first request may not have been carried out yet. The way to
  withdraw it is to remove the file (`ts resume --remove-kill-file`).
- `ts kill` exits 0 when the engine confirmed, or when the control API is disabled and the file
  was written. It exits 1 when the file is written but a configured engine did not confirm
  (it is down: the file takes effect at its next start), and says `KILL SWITCH NOT ENGAGED` if
  neither the file nor the engine could be reached.
- `ts emergency` does not need `TRADESYS_ALLOW_LIVE_TRADING`: cancelling entries and closing
  positions only ever reduces risk, and must not fail for want of an acknowledgement that
  exists to stop risk being *taken* by accident. It does need the venue credentials.

**Resuming** is deliberately a separate, explicit act:

```bash
ts status -c CFG                        # read why it halted, and what else is halted
ts resume -c CFG --remove-kill-file     # refused while risk.kill_switch is set in the configuration
```

Without a key, `resume` clears the kill switch and the halts an operator raised (`manual:...`).
Every other halt keeps its own rule, and `ts status` lists each one with its key:

- A daily-loss halt clears at the next trading-day rollover.
- Feed, broker-link, news-calendar and reconciliation halts clear when their condition has
  recovered.
- A drawdown breaker, a strategy breaker, and the `recon_manual`, `broker_auth` and `unprotected`
  halts wait for a person: `ts resume -c CFG --key KEY`, after deciding to continue. Clearing a
  drawdown or strategy breaker re-arms it from the current equity. An `unprotected` halt cannot
  be cleared while the position still has no stop, and a `strategy_error` halt needs a restart.

## 9. Alerts: what each one asks of you

| Severity | Meaning | Examples | Response |
|---|---|---|---|
| CRITICAL | The system has stopped taking risk, or cannot guarantee protection | `KILL_SWITCH`, `ENGINE_FAULT`, `ENGINE_REFUSED_TO_START`, `BROKER_AUTH_FAILED`, `RECOVERY_FAILED`, `EMERGENCY_DONE`, `EMERGENCY_INCOMPLETE`, `EMERGENCY_FAILED`, `FLATTEN_FAILED`, `FLATTEN_INCOMPLETE`, `DISK_LOW`, `STRATEGY_FAULT` | Look now. Check positions at the venue itself. `EMERGENCY_INCOMPLETE` and `EMERGENCY_FAILED` mean the venue could not be secured automatically: do it by hand. |
| ERROR | Degraded; entries are halted where the fault is | `FEED_STALE`, `FEED_DISCONNECTED`, `BROKER_LINK_DOWN`, `RECONCILIATION_UNREACHABLE`, `ENGINE_RESTART`, `ENGINE_UNHEALTHY`, `STOPPED_WITHOUT_ENGINE`, `NEWS_CALENDAR_STALE`, `STRATEGY_HEALTH`, `FOREIGN_FILL`, `CONFIG_RELOAD_REFUSED` | Look today. Most clear themselves; find out why it happened. |
| WARNING | Handled, worth knowing | `DATA_GAP`, `UNEXPECTED_FILL`, `ORDER_OUTCOME_UNKNOWN`, `STOP_UPDATE_FAILED`, `TAKE_PROFIT_NOT_PLACED`, `UNMANAGED_POSITION`, `ENTRIES_CANCELLED`, `CONFIG_RELOADED`, `MANUAL_HALT`, `RESUMED`, `PROBATION`, `WEEKEND_FLATTEN`, `CLOCK_JUMP` | Read at the next review. |
| INFO | Activity | `ENGINE_STARTED`, `FILL`, `TRADE_CLOSED`, `ENTRY_REJECTED`, `EOD_SUMMARY`, `FEED_RECOVERED` | None. |

The end-of-day summary (`EOD_SUMMARY`, at `system.rollover`) carries, for each book, the day's
result, equity, drawdown, open positions, every strategy's health and the active halts. A day
without one is itself a signal: alert on the absence in whatever receives your alerts.

Identical alerts inside `alerts.dedup_window_s` collapse into one, and `max_per_minute` bounds a
storm of everything below CRITICAL; critical alerts are never rate-limited. An unreachable sink
never blocks trading, and never another sink: every sink has its own queue (`queue_size`
alerts) and its own delivery task, so a chat server that stops answering delays only itself,
also in the last seconds of a shutdown. When a queue is full, ordinary alerts for that sink are
dropped and a critical alert pushes out the oldest ordinary one. What was collapsed, dropped
or could not be delivered is counted in `ts status --json` under `runner.alerts`.

## 10. Failure drills

Rehearse these on paper or a practice account before real money, and again after upgrades.
The first five are also exercised by the automated tests; the drill is for the operator and the
alert path.

- [ ] **Kill switch.** `ts kill`, see `EMERGENCY_HALT` in `ts status` and the `KILL_SWITCH`
      alert arrive; `ts resume` is refused; `ts resume --remove-kill-file` clears it.
- [ ] **Engine crash.** `sudo kill -9` the engine process (the pid in `ts health`), with a
      position open. Expect `ENGINE_RESTART`, a new pid, the position and its stop unchanged,
      and no duplicate order.
- [ ] **Bad configuration.** Break the file, `sudo systemctl restart tradesys`. Expect
      `ENGINE_REFUSED_TO_START`, exit status 78, and no restart loop (on a real venue also
      `ENTRIES_CANCELLED`). `validate-config` shows the reason.
- [ ] **Bad reload.** Change `instruments` and `ts reload`. Expect `CONFIG_RELOAD_REFUSED` and
      an unchanged policy version in `ts status`.
- [ ] **Feed loss.** Block the venue's hosts for a minute. Expect `FEED_STALE` or
      `FEED_DISCONNECTED`, entries halted for the affected symbols, stops untouched at the
      venue, and the halt clearing itself after recovery.
- [ ] **Operator absence.** Stop reading alerts for a day. The end-of-day summary should tell
      you everything you missed.
- [ ] **Host reboot.** Reboot with positions open. The unit starts the watchdog; the engine
      recovers as in section 5.

## 11. Routine care

**Daily** (two minutes): read the end-of-day summary; `ts status` shows safe mode `NONE` and no
halt you cannot explain.

**Weekly**: `ts verify-journal -c CFG` (exit 0); `ts promotion-check -c CFG`; update the news
calendar and `ts reload`; check free disk; compare the venue's own statement with the ledger.

**Backups.** Everything is in `system.data_dir`. The journal is append-only, one file per day:
finished days never change and can be copied at any time. The state store is SQLite in WAL
mode; copy it with SQLite's online backup rather than `cp`, as the service account, while the
engine runs:

```bash
sudo install -d -o tradesys -g tradesys -m 0700 /var/backups/tradesys
sudo -u tradesys sqlite3 /var/lib/tradesys/state.sqlite \
    ".backup '/var/backups/tradesys/state-$(date +%F).sqlite'"
sudo -u tradesys rsync -a /var/lib/tradesys/journal/ /var/backups/tradesys/journal/
ts verify-journal --dir /var/backups/tradesys/journal
```

Then ship `/var/backups/tradesys` off the host.

Keep the journal for ever, or for as long as your record-keeping rules say; `verify-journal`
checks the chain from the first record, so archive whole days and restore them to verify. A
lost state store can be accepted, because the venue is the source of truth for positions and
orders: at start the engine reconciles against it. Do not start an engine on a *stale* copy of
the state store without reading the reconciliation alerts that follow.

**Logs.** Structured JSON on stderr (journald or the container log driver) and in
`data_dir/logs/` (`engine.log`, `watchdog.log`, rotated at 50 MB, ten files kept). Lines written
while an intent is handled carry its `book`, `strategy_id`, `symbol`, `intent_id` and
`correlation_id`. The log is for diagnosis; the journal is the record.

**Upgrades.**

- [ ] Run the new version's test-suite, and a backtest of your configuration; compare the
      report with the previous version's on the same data.
- [ ] Prefer a moment with no open positions. `ts stop`, back up the data directory, install,
      `ts validate-config`, start. A state store written by a different schema version is
      refused at start rather than migrated silently.
- [ ] After a deliberate dependency upgrade, with the suite green, regenerate the pins:
      `python scripts/lock_requirements.py`.

**PostgreSQL mirror (optional).** Set `persistence.postgres_dsn_env`, give that variable a DSN,
and run `tradesys project -c CFG --follow` beside the engine (`tradesys-projector.service`, or
the `mirror` profile of the compose file). It copies the journal and equity snapshots into typed
tables, exactly once, continuing from its own cursor after any interruption; it refuses to
continue if the journal it is reading is not the one it has been mirroring. The engine never
connects to that database, so analytics can be down, slow or rebuilt without touching trading.
`docs/project-structure.md` has the table list, example queries and the TimescaleDB note.

## 12. What was and was not verified

Verified while building this (all in one Linux container, x86-64, Python 3.13 unless another
version is named):

On the final code:

- The automated test-suite, `ruff` and `mypy --strict` (counts in the README). The suite
  includes the operator cycle of section 8 against a real watchdog and engine process, and it
  also passed on Python 3.11, 3.12 and 3.14.
- The README quick start, verbatim, from a fresh copy and a fresh virtual environment:
  `validate-config`, `gen-data`, `backtest --journal`, `verify-journal`, `walk-forward`, then
  the watchdog with `status`, `kill`, a refused `resume`, `resume --remove-kill-file` and
  `stop`.
- The container image: built from `deploy/Dockerfile` with the pinned dependencies; the
  watchdog and engine ran in it as uid 10001 on the synthetic feed, `tradesys health`
  succeeded, a kill-switch drill behaved as section 8 says, `docker stop` ended it with status
  0, and the journal it wrote verified.
- The PostgreSQL mirror against PostgreSQL 16 (in the test-suite).
- Section 2C as an offline kit. `scripts/make_offline_kit.py --target linux-x86_64` built the
  kit. An ordinary user account unpacked it into a folder with a space in its name, with the
  network removed (a network namespace with only a loopback interface) and the limit on open
  files at 256, the default of macOS. `sh install.sh` unpacked the kit's Python, built the
  environment from the kit's wheels and passed its self-check, 11 steps of 11. `./ts test`
  passed the whole suite. `./ts start`, `kill`, `status`, `resume` and `stop` behaved as
  section 2C says, the journal verified, and a second install was refused while tradesys ran.
  The same was done with what a Mac has in place of the Linux tools (bash 3.2.57 in POSIX mode
  as `sh`, bsdtar as `tar`, the temporary folder behind a symbolic link), and with a kit built
  with `--no-runtime` on each of Python 3.11, 3.12, 3.13 and 3.14.
- Section 2C without a kit: `sh install.sh` in a fresh copy, installing from the package index.
- The container under `docker run --network none`: the operator cycle of section 8.
- A machine that sleeps (section 5). With libfaketime the wall clock of a running watchdog and
  engine was moved two hours and then eleven hours ahead while the monotonic clock ran on
  undisturbed. In 8 runs of 8 the watchdog alerted `CLOCK_JUMP` twice and kept its one engine;
  the journal verified. An engine stopped with SIGSTOP across the jump was declared unhealthy
  30 seconds after it, killed when it ignored SIGTERM, and restarted. Without the settling
  time, 5 runs of 8 had restarted a healthy engine.

On an earlier build, before the last round of fixes to the operations code (the packaging,
the units and the commands used have not changed since):

- The compose file: engine, PostgreSQL 16 and the projector ran together; journal records and
  equity snapshots arrived in PostgreSQL; a kill-switch drill behaved as section 8 says;
  `docker compose stop` ended all three with status 0.
- The host installation steps of section 2A, executed as written (service account,
  directories, virtual environment, pinned install, `ts` function; the one difference was
  handing pip this build environment's proxy CA). The watchdog then ran as the service
  account, and `validate-config`, `health`, `status`, `kill`, `resume`, `halt`, `reload`,
  `promotion-check`, `verify-journal` and `stop` behaved as described; the watchdog exited 0.
- The backup commands of section 11, against a running engine: the copy passed SQLite's
  integrity check and the copied journal verified.

Not verified, and to be treated accordingly:

- **No real venue.** The OANDA adapter and feed have never talked to OANDA. They are tested
  against a local fake built from the published documentation. The practice-account checklist
  in section 7 is not a formality.
- **No strategy edge.** The shipped strategies are reference implementations. Synthetic data
  exercises the machinery only.
- **systemd.** The units pass `systemd-analyze verify` for syntax and are checked against the
  code by tests, but were not run under systemd: this container has no systemd as init. The
  hardening options in particular should be watched on first start
  (`journalctl -u tradesys`).
- **TimescaleDB.** The hypertable statement in `docs/project-structure.md` was not run.
- **Telegram, Discord, e-mail and webhook delivery** are tested against local fakes, not the
  real services.
- **macOS.** Nothing has run on a Mac. For the `macos-arm64` kit the builder's checks passed:
  every requirement is met by a wheel that the kit's Python accepts on macOS 11 on an Apple
  chip, pip agrees in a dry run for that platform, and each of the compiled files in the wheels
  and in Python is built for that chip, carries a code signature and needs no macOS newer than
  11. `install.sh` and `./ts` are the files exercised on Linux, there also with what a Mac
  has in place of the Linux tools: bash 3.2.57 in POSIX mode as `sh`, bsdtar as `tar`, a
  temporary folder behind a symbolic link and 256 open files. Four things are particular to
  a Mac and rest on Apple's published behaviour and source, not on a run: that the `tar` of
  macOS takes the quarantine mark from the archive file it is given, and from nothing when it
  reads a pipe; that its `ps` cuts a command line at the width of the terminal window unless
  `-ww` asks for all of it (the launcher asks, and is tested against a `ps` that cuts); that
  the monotonic clock stands still during sleep, as on Linux; and `caffeinate -i -w` behind
  `./ts start --awake`. The self-check at the end of `install.sh` is what tells on the Mac
  itself.
- **Windows.** WSL 2 and Docker Desktop are Linux underneath, but neither was tried; the
  refusal on Windows itself is tested by taking the lock module away, not on Windows.

Limitations to keep in mind while operating:

- **A short window without a stop after an entry fills.** The stop is a separate order, placed
  when the engine sees the entry fill (immediately for market entries; within
  `execution.fills_poll_interval_s` for a resting limit or stop entry that fills between polls).
  The engine does not use the venue's attach-on-fill stop. During that window the position is
  covered by the reconciliation loop and the `unprotected` halt, not by an order at the venue.
  Measure the window on the practice account, and prefer market entries if it matters to you.
- **A power failure on a Mac.** The engine makes its records durable with `fsync`: the journal
  as `persistence.fsync` says, the state store at every commit. On Linux that includes the
  drive's own cache. On macOS it does not: there `fsync` hands the data to the drive and
  returns, and only `F_FULLFSYNC`, which the engine does not use, waits for the drive. After a
  power failure or a forced power-off on a Mac the last records can be missing although they
  were flushed. A crash of the engine alone loses nothing on either system. At the next start a
  torn last journal record is set aside, the hash chain shows where the journal ends, and the
  engine reconciles against the venue. Real orders belong on Linux.
- **Deposits and withdrawals** are recognised and move the breakers' reference levels by the
  same amount, so a transfer is neither a loss nor a gain. Check `ACCOUNT_TRANSFER` alerts
  against what you actually moved.
- **Cross-currency conversion** uses the latest quote of a configured instrument, or
  `system.static_fx_rates`. Keep the static rates current if you rely on them.
- **Accelerated runs** (`data.feed.speed` above 1) are for soak tests. A run with a fixed
  `start` needs a fresh `system.data_dir` each time.
- **One host.** There is no hot standby. The protection against a dead host is that every
  position has its stop at the venue, and that the engine recovers its state on restart.
- **What the hash chain proves.** Every journal record carries the hash of the one before it,
  so an edited, removed or reordered record inside the chain is found by `verify-journal`, and
  so is a line cut short anywhere but at the very end of the newest file. Records removed from
  the *end* leave a shorter chain that still verifies. What pins the end is a copy held
  somewhere else: the backups of section 11, or the PostgreSQL mirror, whose cursor remembers
  the last sequence number and hash it has seen.
