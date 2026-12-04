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

| Workflow | Crons (UTC) | Gate |
|---|---|---|
| `signal-preclose` | `7 19`, `17 20` | trading day + run marker |
| `signal-postclose` | `27 21`, `37 22` | trading day + run marker |
| `sync-data` | `11 4`, `17 5` (`* * 2-6`) | 8h-after-close lower bound + pinned SHA |
| `evolve` | `0 23 * * 0` | none |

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
| One data source blocked | Reconcile the rest; benched for the process |
| All sources fail for a symbol | Symbol keeps last committed data; `source_health` records it |
| Quote endpoint stalls | 8-way concurrent fetch, 10s timeout, falls back to cached quote |
| Slack token/scope wrong | Signal still written to `StockData/signals/`; failure recorded in the run payload |
| GitHub schedule run arrives hours late | Attributed to the correct trading day; still one signal and one DM |
| No active symbols | Job exits cleanly with `reason: empty_registry` |
| Data integrity warning | `verify` reports, ingest still commits, evolution does not promote |

A notification job that cannot reach Slack does **not** fail the pipeline — the signal
is persisted and auditable, and the next run can be reconciled against it.

## Secrets

All credentials live in GitHub Actions secrets and are read from the environment.
Nothing sensitive is committed; `.gitignore` blocks `.env` and key files.

| Secret | Used by |
|---|---|
| `SLACK_BOT_TOKEN` | `signal-preclose`, `signal-postclose` |
| `SLACK_CHANNEL_ID` | same |

`GITHUB_TOKEN` (provided by Actions) is used to commit data back; `permissions:
contents: write` is granted per workflow.

## Cost

Deterministic core only: GitHub Actions minutes on a public/private repo, no LLM cost.
The agent layer described in `docs/AGENT_ORG.md` adds roughly 150k tokens per weekly
cycle and under 10k per daily signal run, entirely for judgement and phrasing.
