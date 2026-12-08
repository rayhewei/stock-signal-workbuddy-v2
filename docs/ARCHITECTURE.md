# Architecture

## Component map

```
                    ┌──────────────── public data sources ────────────────┐
                    │ stockanalysis.com   api.nasdaq.com   stooq   yahoo  │
                    └──────────────────────┬──────────────────────────────┘
                                           │  (each independently fallible)
                                    ┌──────▼───────┐
                                    │  sources.py  │  adapters + reconciliation
                                    └──────┬───────┘
                                           │  one coherent OHLCV series
                                    ┌──────▼───────┐
                                    │   store.py   │  parquet + csv + manifest
                                    └──────┬───────┘
        ┌──────────────────────────────────┴──────────────────────────────────┐
        │                                                                     │
 ┌──────▼───────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────────┐
 │indicators.py │───▶│  labeling.py │───▶│ backtest.py  │───▶│  research.py  │
 │   features   │    │  fwd 15%/21d │    │ walk-forward │    │ gates+registry│
 └──────────────┘    └──────────────┘    └──────────────┘    └───────┬───────┘
                                                                      │
                                            config/strategy_registry.json
                                                                      │
                                                    ┌─────────────────▼───────┐
                                                    │      signals.py         │
                                                    │ stance + transitions    │
                                                    └─────────────────┬───────┘
                                                                      │
                                                              ┌───────▼───────┐
                                                              │   slack.py    │
                                                              └───────────────┘
```

## Storage contract

Other agents depend on these paths. Treat them as an API.

| Path | Content | Notes |
|---|---|---|
| `StockData/daily/<SYM>.parquet` | `date, open, high, low, close, volume, adj_close` | Adjusted prices. Primary machine format. |
| `StockData/daily/<SYM>.csv` | same rows | Human/diff friendly mirror. |
| `StockData/quotes/<SYM>.json` | last regular + extended quote | Overwritten each run. |
| `StockData/signals/<YYYY-MM-DD>.json` | every alert emitted that day | Append-only per day; audit input. |
| `StockData/manifest.json` | per-symbol freshness + provenance | Upstream repo, pinned SHA, snapshot-backfill flag. |
| `StockData/_sync/state.json` | data-mirror checkpoint | Snapshot blob SHA + last sessions read; keeps the mirror idempotent. |
| `config/strategy_registry.json` | rule + params + OOS metrics per symbol | The contract between research and signalling. |
| `config/universe_auto.yaml` | Scout-promoted symbols | Machine-written; humans never edit. |

`StockData/_cache` and `_reports` are local working areas and are gitignored except
for the latest research report.

## Upstream data mirror

The Ingest Agent (multi-vendor HTTP scraping of price history) was retired. Daily
OHLCV is now mirrored from the public repository
[water80email/stock-data-usa](https://github.com/water80email/stock-data-usa) by
`stocklab/external_data.py`. A run pins one upstream commit SHA so every file it
reads belongs to the same revision, and goes through `api.github.com` (reachable
both locally and in CI; raw.githubusercontent.com is proxy-blocked on some
networks).

| Upstream path | Role | Local mapping |
|---|---|---|
| `snapshot/daily_prices.zip` | one CSV per ticker, history through the snapshot date | backfills dates after the local last bar only; `adjusted_close` → `adj_close`, blank falls back to `close`, no volume |
| `data/daily/YYYY-MM-DD.csv` | incremental session bars | upsert by date, carries `volume` |
| `data/status.json` | latest closed session / partial sessions | drives the 8h-after-close guard |

Existing local bars are never overwritten by the snapshot: the historical
adjustment basis behind already-registered strategies stays intact. Incremental
bars do win on a same-date upsert, since they are the upstream's correction of a
partial session. `StockData/_sync/state.json` records the snapshot blob SHA and
the sessions read, so a repeated run is a no-op and a rebuilt archive triggers a
fresh backfill. `manifest.json` now records `source=external_sync`, the pinned
SHA and the backfill flag.

`stocklab/sources.py` retains only the two live lookups the signal run needs on
the trading day itself (`fetch_today_bar`, `fetch_nasdaq_quote`); those extend an
in-memory frame and never rewrite the versioned daily history.

## Scheduling, daylight saving and GitHub queue delays

GitHub Actions cron is fixed UTC and does not follow US DST, so a job at 19:00 UTC
fires at 15:00 ET in summer and 14:00 ET in winter. Worse, `schedule` is a queue,
not a real-time trigger: GitHub documents that jobs queued at the top of the hour
are delayed under high load, and in this repo they consistently landed **3–6 hours
late** (19:49–23:24 ET).

The original fix — schedule both DST offsets and gate on a tight 15:00/17:00
±30 min exchange-clock window — turned every delayed run into a silent green
no-op. `cmd_signal` returned normally, so CI reported `success` while no signal
file and no Slack DM were produced for six consecutive trading days.

Current design: **off-hour crons + trading-day attribution + (day, session)
idempotency.**

> **Current state (2026-12-08).** Every workflow in the table below except
> `vol-move-monitor` was deleted at the operator's request. The trend pipeline
> does not run on GitHub any more, so no signal is produced unattended and the
> data stops advancing at the last committed bar. The table is retained as the
> scheduling record for anyone replaying a session by hand.

| Workflow | Crons (UTC) | Gate |
|---|---|---|
| `vol-move-monitor` | `11 4`, `17 5` (`* * 2-6`) | 8h-after-close lower bound + pinned SHA |
| ~~`signal-preclose`~~ | `7 19`, `17 20` | trading day + run marker |
| ~~`signal-postclose`~~ | `27 21`, `37 22` | trading day + run marker |
| ~~`signal-catchup`~~ | `47 23`, `53 0` (`* * 2-6`) | last *closed* trading day + marker/artifact + 16:30 ET lower bound |
| ~~`sync-data`~~ | `11 4`, `17 5` (`* * 2-6`) | 8h-after-close lower bound + pinned SHA (folded into `vol-move-monitor`) |
| ~~`evolve`~~ | `0 23 * * 0` | none |

Minutes are deliberately off the hour to avoid GitHub's scheduling peak.
`timeguard.guard()` no longer enforces a clock window: it attributes the run to
its trading session (a delayed job landing after midnight or on a holiday still
belongs to the most recent session that traded) and refuses only pre-market or
badly stale arrivals. `stocklab/cli.py` then checks
`StockData/signals/_runs/<DAY>_<SESSION>.json`; the first run for a session
writes the marker and the second DST cron skips it instead of sending a duplicate
DM. Manual `workflow_dispatch` sets `STOCKLAB_SKIP_GUARD=1` to force a fresh run
and rewrite the marker. The signal payload records `clock_et` and
`schedule_lag_days` so a late run stays visible in the audit trail.

### Replaying a too-early run

Tolerating *late* arrivals does not help when GitHub queues a job **before** the
session's lower bound. On 2026-12-01 / 12-02 / 12-04 the postclose job landed at
05:00–12:48 ET, `guard()` printed `too early for postclose`, and the job exited
0 — green, empty, and never retried. Those trading days have no signal artifact
and no DM.

`signal-catchup.yml` closes that hole. Roughly two hours after the regular
postclose cron it asks `timeguard.last_closed_trading_day()` which session is
already *over* (a pre-market run on Friday points at Thursday, not at a Friday
session that has not opened yet). For that day, `stocklab/catchup.py` accepts
either of two independent witnesses: the `(day, session)` marker, or a committed
`signals/YYYY-MM-DD.json` whose `session` is `postclose`. When both are absent it
calls the very same `signals.run(..., day=..., catch_up=True)`, writes the marker
and flags the artifact for audit. An artifact without a marker merely backfills
the marker — replaying it would send a duplicate DM. A marker without an
artifact is a no-op. Lookback defaults to one day so a scheduled run never
replays a backlog of stale alerts; manual `catch-up --days N` (max 4) is the
deliberate backfill path.

Only postclose is replayed. Preclose is a one-hour-before-close heads-up with no
value after the close, and `signals.run` re-derives the stance from the settled
bar on every run, so a missed preclose cannot lose a trend. All three signal
workflows share the repo-wide `concurrency` group `stocklab-signal` with
`cancel-in-progress: false`, so a replay cannot race a late normal run over the
same artifact, git push or Slack DM.

## Trend-suspension gate

`stocklab/suspension.py` is the single choke point for risk-event windows. It
merges two sources into one boolean mask over a symbol's bars:

* `stocklab/earnings.py` — per-symbol report dates
  (`StockData/calendar/earnings.json` + `earnings_history.json`), window =
  1 trading day before + report day + 1 trading day after.
* `stocklab/circuit_breaker.py` — market-wide halts derived from committed SPY
  daily bars (`low / prev_close - 1` at `-7% / -13% / -20%` → Level 1/2/3,
  strictest first), window = halt day + `days_after` trading days, applied to
  **every** symbol. A daily bar cannot see the 15:25 ET cutoff, so a near-miss
  such as 2025-04-10 (SPY low `-7.16%`, close `-4.38%`) is flagged Level 1;
  false positives only shorten a trend, they never create one.

`config/settings.yaml` → `trend_suspension` holds `enabled`, `research_aware`,
the level table and the `days_before` / `days_after` legs.
`earnings_blackout.research_aware` remains as a legacy fallback used by
`scripts/research_ab.py`.

The mask is consumed in two places, and both must stay in sync:

| Consumer | Effect |
|---|---|
| `signals.evaluate_entry()` | `sig_arr[mask] = 0.0`; the contiguous run is traced on `sig_arr`, so a trend ends on the last pre-window bar and the first post-window directional bar is `is_new` with a fresh `trend_start` / `trend_target_price` |
| `research.py`, `discovery.py`, `batch.py` | `score_events()` drops in-window triggers; `labeling.forward_labels()` / `days_to_move(blocked=)` truncate any forward path at the next suspension bar |

Alerts carry `suspension` (type / relation / level) next to the legacy
`blackout` field; the run payload carries `trend_suspension` health. The
dashboard renders a 趋势暂停窗口 card with the detected halt count, most
recent halt date and level, window length and mirror state.

Degradation is open: a missing/stale calendar or missing SPY bars removes only
that source's window; when neither fires `mask()` returns `None` and the
default path is unchanged. See [docs/METHODOLOGY.md](METHODOLOGY.md) for the
semantics and the 2026-12-04 rerun results.

## Volatility agent (separate question, separate process)

`signals.py` answers "which way". `stocklab/volagent.py` answers "how much, how
soon", which is the easier question and a different pipeline:

```
store.read_daily ──▶ build_symbol(causal features + forward label)
                        │
                        ▼
                  build_panel  ──▶  walk_forward ──▶ rolling_evaluation (fixed rule)
                        │                                    │
                        └──────────▶ score_latest ──▶ decide ──▶ slack.build_vol_message
```

* **Universe** = `candidates_batch.yaml` (546 names) ∩ local bars. These frames
  are fetched by `sync-data` and deliberately **not** whitelisted in
  `.gitignore`: they are inputs, and re-deriving 46 MB of CSV from the upstream
  snapshot is cheaper than storing it. This is why the agent runs inside
  `vol-move-monitor.yml` rather than in its own job — a clean checkout would only
  contain the 43 committed names and would score a different model.
* **Alert scope** = `vol_agent.focus` (11 names as of 2026-12-08: the registry
  entries with `status in {active, watch}` and `oos.precision >= 0.70`). The
  whitelist lives *inside* the policy object so that `apply_policy` filters the
  calls and `rolling_evaluation` filters the measurement the same way. Two
  numbers come out: `tiers` ignores the scope and describes the rule (hundreds
  of calls, tight interval), `focus_tiers` describes what the operator actually
  receives and is suppressed as "unmeasured" below `FOCUS_MIN_N = 40` calls.
  Narrowing *training* to 11 names would be a different, much worse model.
* **`config/settings.yaml` → `vol_agent`** holds the horizon, threshold, target
  accuracy, alert floor, base-rate guard and universe selector.
* **Archives** go to `StockData/vol/<trading-day>.json` (kept out of
  `StockData/signals/` because `evolution` globs that directory expecting stance
  payloads) plus `StockData/_reports/vol_agent_latest.json` for the dashboard.
* **Idempotency** uses the shared `(trading day, "vol")` marker in
  `StockData/signals/_runs/`, attributed to `last_closed_trading_day()` — the
  agent runs the morning after the close, which `guard("postclose")` would
  reject as "too early".

Degradation: a too-small panel, a model that cannot fit, or an empty candidate
set each return `skipped` with a `reason`; the payload and the log line always
name which one.

## Pre-close vs post-close semantics

| | Pre-close (15:00 ET) | Post-close (17:00 ET) |
|---|---|---|
| Session state | open, one hour left | closed, extended live |
| Bar used | provisional, synthesised from live price | settled bar from the tape |
| Price used | regular session last | extended-hours last, else regular |
| Question answered | "if the session closed here, does a new stance trigger?" | "did today's settled bar trigger a new stance?" |

The provisional bar anchors its open at the prior close. A flat bar would zero out
range, gap and volatility features and blind roughly half the strategy library.

These are the *intended* times. A delayed `preclose` run may execute after the
close; the payload's `clock_et` records the real arrival, and the provisional-bar
interpretation should be read with that lag in mind.

## Failure modes and behaviour

| Failure | Behaviour |
|---|---|
| Upstream price repo unreachable | `sync-data` is pinned to a commit SHA + upsert; the next run resumes from `_sync/state.json` |
| Symbol missing from the upstream snapshot | Local frame keeps its last bar; the gap is recorded, not filled with a mismatched price scale |
| Quote endpoint stalls | 8-way concurrent fetch, 10s timeout, falls back to cached quote |
| Slack token/scope wrong | Signal still written to `StockData/signals/`; failure recorded in the run payload |
| GitHub schedule run arrives hours late | Attributed to the correct trading day; still one signal and one DM |
| GitHub schedules a run before its lower bound | Guard refuses (green no-op); `signal-catchup` replays the postclose session ~2h later |
| Marker lost but postclose artifact committed | Artifact is trusted; marker backfilled without a duplicate DM |
| No active symbols | Job exits cleanly with `reason: empty_registry` |
| Data integrity warning | `verify` reports, `sync-data` still commits, evolution does not promote |
| Earnings calendar missing or stale | Per-symbol window degrades to none; health note in the payload, pipeline continues |
| SPY bars missing | No circuit-breaker window; the market-wide gate degrades open |
| Circuit-breaker threshold crossed | All symbols forced flat on the halt day + 1 trading day; trends restart on the next bar with a new `trend_start` |
| Volatility agent: no calibrated probability above the floor | It sends nothing. Silence is the designed outcome, not a failure |
| Volatility agent: candidate pool not fetched (sync skipped) | Panel covers only committed symbols; the run logs the smaller universe and its DM quotes the accuracy measured on the full one, so the gap is visible |
| Volatility agent: Slack unreachable | Decision still archived to `StockData/vol/<day>.json`; delivery verdict in the payload |

A notification job that cannot reach Slack does **not** fail the pipeline — the signal
is persisted and auditable, and the next run can be reconciled against it.

## Secrets

All credentials live in GitHub Actions secrets and are read from the environment.
Nothing sensitive is committed; `.gitignore` blocks `.env` and key files.

| Secret | Used by |
|---|---|
| `SLACK_BOT_TOKEN` | `vol-move-monitor` (and the removed signal workflows) |
| `SLACK_CHANNEL_ID` | same |
| `SLACK_DM_USER_ID` | `vol-move-monitor` — the DM target |

`GITHUB_TOKEN` (provided by Actions) is used to commit data back; `permissions:
contents: write` is granted per workflow.

## Cost

Deterministic core only: GitHub Actions minutes on a public/private repo, no LLM cost.
The agent layer described in `docs/AGENT_ORG.md` adds roughly 150k tokens per weekly
cycle and under 10k per daily signal run, entirely for judgement and phrasing.
