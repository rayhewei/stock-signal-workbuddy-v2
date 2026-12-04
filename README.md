# StockLab — US equity trend signal system

Autonomous research and monitoring for ten US equities: daily data collection,
walk-forward strategy validation, and Slack alerts one hour before and one hour after
the market close.

## Read this first

The brief asked for strategies that identify a ≥15% monthly move with **100% accuracy**.
This system does not claim that, because it is not achievable and any system claiming it
is overfitting. What it does instead:

- searches 15 strategy families × parameter grids, **plus agreement ensembles**
- validates everything with nested purged walk-forward (21-bar embargo)
- reports precision **with a Wilson 95% lower bound**, and the in-sample maximum beside it
- refuses to label a symbol "qualified" unless every gate is cleared out of sample

Current result on your ten symbols: **2 of 10 qualify.**

| Symbol | Rule | OOS precision | n | Wilson LB | Lift |
|---|---|---|---|---|---|
| AAOI | vol_regime_momentum | 75.0% | 16 | 50.5% | 1.79× |
| MARA | supertrend (Scout-promoted) | 67.9% | 28 | 49.3% | 1.50× |

The other eight are monitored as `watch`, with the specific failing gate recorded. The
reason is measurable: your ten symbols contain only **99 distinct 15%-month episodes in
five years**. That is the entire population of the event you asked to predict. See
[docs/METHODOLOGY.md](docs/METHODOLOGY.md) for the full evidence, including a live
example of a rule that scores **80% in-sample and 28.6% out-of-sample**.

## What is built

* **Data layer** — 1,470 bars per symbol, 2021-01-04 onwards, four sources reconciled
  with adjustment-factor continuity across the source seam.
* **Research engine** — 15 strategy families, ~94 parameter sets, nested walk-forward
  with purged embargo, pooled out-of-sample scoring.
* **Signal engine** — stance transitions only, so a trend is announced once.
* **Slack notifications** — 15:00 ET and 17:00 ET, DST-correct, holiday-aware.
* **Dashboard** — `dashboard.html` rebuilt by CI after every signal run, with a
  self-refreshing "daily new trends" table (`dashboard_trends.js`).
* **GitHub Actions** — upstream price mirror, two daily signal runs, a post-close replay, weekly evolution.
* **Self-evolution** — audits published signals against outcomes, demotes decaying
  rules, scouts new symbols with the same gates.

## Quickstart

```bash
pip install -r requirements.txt

python -m stocklab.cli sync-data              # mirror daily bars from upstream GitHub repo
python -m stocklab.cli verify                 # integrity checks
python -m stocklab.cli research               # walk-forward grid, writes registry
python -m stocklab.cli status                 # what qualified and why

python -m stocklab.cli signal --session preclose --dry-run
python -m stocklab.cli catch-up --dry-run    # plan a replay; writes nothing, sends nothing
python -m stocklab.cli evolve                 # audit + scout
```

## Automation

Price history is **not scraped** by this repo. `sync-data` mirrors the public
[stock-data-usa](https://github.com/water80email/stock-data-usa) repository at a
pinned commit SHA: `snapshot/daily_prices.zip` backfills history gaps, and
`data/daily/YYYY-MM-DD.csv` supplies each new session. The retired Ingest Agent
(multi-vendor HTTP scraping) is gone; `stocklab/sources.py` now holds only the
live quote / same-day bar lookups the signal run needs.

| Workflow | When (ET) | Purpose |
|---|---|---|
| `sync-data` | close + 8h (00:00 ET next day) | mirror upstream OHLCV, refresh earnings calendar, verify, commit |
| `signal-preclose` | 15:00 | alert 1h before close |
| `signal-postclose` | 17:00 | alert 1h after close |
| `signal-catchup` | ~19:50 | replay a postclose session the scheduler skipped before 16:30 ET |
| `evolve` | Sundays | audit, demote, scout, re-research |

Both signal workflows schedule two UTC crons (one per DST offset), at minutes off
the hour to avoid GitHub's top-of-hour queue. The guard no longer enforces a tight
clock window — GitHub `schedule` runs can land hours late. It attributes the run to
its trading day, and a `(trading day, session)` marker under
`StockData/signals/_runs/` stops the second cron from sending a duplicate DM.
Times above are planned ET times; `clock_et` in each signal payload records the
actual arrival.

A run that lands **before** its session lower bound is still refused — that is
correct, but it used to leave the trading day with no signal at all.
`signal-catchup` fires a couple of hours after the close and checks whether the
most recent closed trading day produced a postclose run. If neither its
`(day, session)` marker nor a committed postclose artifact exists, the session
is replayed with `python -m stocklab.cli catch-up` (the artifact carries
`catch_up: true` for audit). A marker found without an artifact is backfilled,
and an artifact found without a marker is trusted rather than announced twice.
Only postclose is replayed: preclose is a time-sensitive heads-up, and the
postclose run re-derives the day's stance from the settled bar on its own. The
three signal workflows share one `concurrency` group, so a replay can never
race a late normal run. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Dashboard

`python scripts/build_dashboard.py` regenerates `dashboard.html`,
`dashboard_snapshot.json` and the trend feed (`dashboard_trends.js` /
`dashboard_trends.json`), and mirrors them into `dashboard_site/` — the directory
that gets published. Both signal workflows run it after the signal step and commit
the result, so the page tracks the pipeline without a manual rebuild.

The **每日新趋势** table answers "what started, when, and how reliable is it":

| Column | Source |
|---|---|
| Symbol | `alerts[].symbol` |
| Direction | `alerts[].stance` (`bullish` / `bearish`) |
| Trend start date | `alerts[].trend_start` (first bar of the contiguous run) |
| Success rate | category hit rate when the stock earned a speed category, otherwise OOS precision — the cell names which |
| Identified on | first trading day an artifact recorded the trend |
| Speed category | `turbo` / `rapid` / `fast` / `slow`, or 未分类 |

Rows are qualified (`active`) stocks only, de-duplicated by
`(symbol, stance, trend_start)`, limited to trends that started inside the rolling
14-day lookback, and dropped once the stance flips to flat. The page reads the feed
on load, every 5 minutes, on tab focus, and via the **刷新** button in the header;
if the feed cannot be read it falls back to the build-time snapshot and says so.
`dashboard_trends.js` is a script tag rather than a `fetch` so the page still
auto-updates when opened straight from disk.

## Configuration

| File | Owner | Purpose |
|---|---|---|
| `config/universe.yaml` | human | core symbols + scout candidate pool |
| `config/universe_auto.yaml` | Scout | promoted symbols |
| `config/settings.yaml` | human | gates, thresholds, notification times |
| `config/strategy_registry.json` | research | active rules + OOS metrics |
| `config/agents.yaml` | human | agent roles, model assignment, guardrails |

Raising or lowering a gate is a one-line change in `settings.yaml`. Lowering
`min_oos_precision` below 0.60 will produce more "qualified" symbols and a worse system;
the registry records the gate values used, so the choice is always visible.

## Secrets

Set in **Settings → Secrets and variables → Actions**:

| Secret | Required | Value |
|---|---|---|
| `SLACK_BOT_TOKEN` | yes | bot token (`xoxb-…`) with `chat:write` |
| `SLACK_DM_USER_ID` | recommended | recipient's member ID (`U…`) for DM delivery |
| `SLACK_CHANNEL_ID` | optional | channel ID (`C…`) — opt-in channel delivery |
| `SLACK_CHANNEL_NAME` | optional | channel name — opt-in channel delivery |

### Direct-message delivery (default)

Alerts go to a DM: `chat.postMessage` accepts a raw user ID as the channel and
Slack opens the DM automatically — no channel invite, no scope beyond
`chat:write`. Two prerequisites:

1. **The app's Messages tab must be enabled** in the Slack app console
   (api.slack.com/apps → your app → *App Home* → *Show Tabs* → **Messages Tab**,
   plus "Allow users to send messages from the messages tab"). Without it every
   DM post fails with `messages_tab_disabled`.
2. The recipient's member ID goes in `SLACK_DM_USER_ID` (or
   `config/settings.yaml: slack.dm_user_id`). To capture it automatically, run
   `SLACK_APP_TOKEN=xapp-… python scripts/slack_pair.py` and DM the bot once.

### Message format

Every alert answers the same six questions on two lines, so a signal can be
acted on without scrolling:

```
🆕 RIOT  🟥 ▲ BULLISH
start 2026-11-09 · est. end 2026-11-16 · 5 trading days (day 4 of 5) · success 81.2% (FAST category) · target $20.31 (+15% from start)
```

| Field | Source |
|---|---|
| Symbol | registry key |
| Trend type | current stance (`bullish` / `bearish`) |
| Trend start date | first bar of the contiguous same-direction run |
| Expected end date | start + expected trading days, projected on the NYSE calendar (`timeguard`); historical dates are taken from the instrument's own bars |
| Number of trading days | category median time-to-target for a classified stock, otherwise the mean days-to-target across OOS hits; the elapsed day is shown alongside (`day 4 of 5`, `3d past estimate`, `(passed)`) |
| Success rate | the category's own hit rate when the stock earned a category, otherwise overall OOS precision (`17/23 OOS`); both use all resolved signals as the denominator |
| Target price | `trend_start_price × (1 ± category move)` — ±11% for TURBO, ±15% otherwise. Fixed for the life of the trend; the dashboard shows start price, current price, distance to target and a `已达标` marker |

Supporting lines below carry strategy, price, the **rolling** take-profit/stop pair
off today's price (`rolling target ... (from now)` — a different level from the
fixed trend target above), ATR, Wilson lower bound, lift and the upcoming
earnings date.

### Channel delivery (opt-in)
Set `SLACK_CHANNEL_ID` or `SLACK_CHANNEL_NAME` and the bot posts to that channel
instead. The bot must be a member of the channel — run
`/invite @stocksignalworkbuddyv` in it. A wrong or missing destination fails the
run with a message naming the fix, while the signal is still written to
`StockData/signals/` so nothing is lost.

## Repository layout

```
stocklab/          core package (14 modules)
  sources.py       multi-source adapters + reconciliation
  indicators.py    causal feature library
  labeling.py      forward 15%/21d first-touch labels
  backtest.py      purged walk-forward + ensembles + Wilson bounds
  research.py      grid search, gates, registry
  signals.py       live stance detection
  evolution.py     audit, demote, scout
  timeguard.py     exchange clock, DST and holiday logic
config/            universe, settings, registry, agent contracts
StockData/         dataset committed for other agents to consume
docs/              methodology, architecture, agent organisation
.github/workflows/ four scheduled pipelines
```

## Limits, stated plainly

* Daily bars only. Intraday and extended-hours prices are used for the alert reference
  level, not for intraday strategy logic.
* 21-day labels mean a signal resolves a month later; live precision needs months to
  accumulate before the audit has anything to say.
* Free data sources are best-effort and blocked from some networks by design.
* Not investment advice. Precision is measured, not guaranteed, and stops are heuristic.

## Next steps that would actually raise accuracy

1. Extend history to 10+ years (roughly doubles episodes) with a split-adjusted source.
2. Widen the candidate pool — the Scout already does this; each added symbol adds
   episodes, which is what statistical power is made of.
3. Replace grid search with mechanism-driven hypotheses (earnings drift, squeeze
   regimes) once the universe is broad enough to test them properly.
