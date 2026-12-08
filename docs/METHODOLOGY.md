# Methodology

## The requirement, stated honestly

The brief asks for strategies that identify a ≥15% monthly move with **100% accuracy**.
That target is not met, and it cannot be met. This document explains why, what is
delivered instead, and how you can verify the difference for yourself in under a minute.

## Why 100% is not a tuning problem

A rule that predicts ≥15% monthly moves with certainty, out of sample, is a money
printer. It would be detected and arbitraged away. Every apparent 100% result in
practice comes from one of four defects:

1. **Lookahead** — a feature computed with data from the future.
2. **Label leakage** — training bars whose outcome window overlaps the test period.
3. **Selection bias** — testing 400 rules and reporting the one that happened to work.
4. **Tiny sample** — 2/2 is 100%, and means nothing.

The engine here is built to remove all four, which is exactly why it reports numbers
well below 100%. Those numbers are the honest ones.

## What "qualified" means instead

A symbol qualifies when its best rule clears **all** of these gates on out-of-sample
data only:

| Gate | Threshold | Purpose |
|---|---|---|
| Out-of-sample signals | ≥ 8 | A claim needs a sample, not an anecdote |
| Out-of-sample precision | ≥ 60% | Directional hit rate on resolved signals |
| Wilson 95% lower bound | ≥ 45% | Precision discounted for sample size |
| Lift over direction-matched null | ≥ 1.35× | Must beat a coin flip aimed the same way |
| Parameter stability | ≥ 40% | The same parameters must win across folds |

The Wilson lower bound is the important one. 3/3 hits is 100% precision but its lower
bound is ~44% — the data simply does not exclude a mediocre rule. Reporting only the
point estimate is how backtests lie.

## Labelling: what counts as a 15% move

For each bar, the next 21 trading days are examined:

* **Bullish** if price first touches **+15%** before **−15%**.
* **Bearish** if it first touches **−15%** first.
* **Neither** if no threshold is reached — a *miss* for any directional call.

First-touch, not endpoint, because a trader cares whether the move happened inside the
month, not where the price happened to be on day 21. The final 21 bars of every series
have no resolved outcome and are excluded everywhere. That exclusion is the single most
common source of leakage in retail-grade backtests.

## Validation protocol

Nested purged walk-forward, five folds:

```
fold k:  [-------- train --------][embargo][-- test --]
                                  21 bars
```

* Parameters are selected **inside** the fold, on training data only.
* The 21-bar embargo equals the label horizon: a training label at bar *t* consumes
  prices through *t+21*, so bars whose outcome touches the test window are purged.
* Test results are **pooled**, not averaged, so a fold with 2 signals cannot outvote
  one with 30.
* Only **stance transitions** are scored, so sitting bullish for 40 days counts once.

## Evidence from this dataset

Ten symbols, 1,470 bars each, 2021-01-04 → 2026-11-09.

**The 15% move is rare.** Distinct 15%/month episodes per symbol:

| Symbol | Base rate (any 15% month) | Distinct episodes | Character |
|---|---|---|---|
| AAOI | 84.0% | 4 | near-continuous trend, tiny float |
| ABAT | 82.5% | 3 | microcap, one long episode |
| AA | 52.7% | 7 | cyclical, commodity beta |
| AAL | 42.4% | 12 | high-beta cyclicals |
| ABNB | 34.0% | 15 | travel cyclical |
| AAP | 32.5% | 14 | turnaround, event-driven |
| ABR | 24.7% | 14 | rate-sensitive mREIT |
| AAPL | 6.8% | 13 | mega-cap, low dispersion |
| ABBV | 4.8% | 10 | defensive pharma |
| ABT | 3.3% | 7 | defensive medtech |

**99 distinct episodes across all ten symbols in five years.** That is the entire
observable population for the event you asked to predict. Any system claiming 100%
accuracy on ~10 episodes per symbol has memorised them, not learned them.

**The overfit gap, measured.** For AA, the best in-sample parameter set reaches
**80% precision**. The same pipeline, validated out of sample, delivers **28.6%**.
That 51-point collapse *is* the difference between a real edge and a backtest artefact.
The engine reports both numbers side by side (`overfit_gap` in every research report)
so the illusion is always visible next to the reality.

## Current verdicts

| Symbol | Status | Best rule | OOS precision | n | Wilson LB | Lift |
|---|---|---|---|---|---|---|
| AAOI | **active** | vol_regime_momentum | 75.0% | 16 | 50.5% | 1.79× |
| MARA | **active** | supertrend | 67.9% | 28 | 49.3% | 1.50× |
| ABAT | watch | gap_momentum | 50.0% | 48 | 36.4% | 1.29× |
| ABNB | watch | rsi_reversal | 50.0% | 12 | 25.4% | 2.82× |
| AAP | watch | vol_regime_momentum | 36.0% | 25 | 20.2% | 2.20× |
| AAL | watch | ema_cross | 33.3% | 21 | 17.2% | 1.58× |
| AA | watch | zscore_meanrev | 28.6% | 28 | 15.3% | 1.14× |
| ABR | watch | donchian_breakout | 28.0% | 25 | 14.3% | 2.26× |
| AAPL | watch | donchian_breakout | 20.0% | 10 | 5.7% | 5.35× |
| ABT | watch | zscore_meanrev | 6.3% | 32 | 1.7% | 3.45× |
| ABBV | watch | ema_cross | 4.3% | 46 | 1.2% | 1.91× |

`watch` means the rule is tracked as context but is **not** an actionable alert.

## How to reproduce the scepticism

```bash
python -m stocklab.cli research          # re-run the full grid
python -m stocklab.cli status            # current verdicts
cat StockData/_reports/research_latest.json | python -m json.tool | head -60
```

Every report contains `overfit_gap`, fold-level detail, and the gate that failed.

## What would actually improve accuracy

Ranked by expected effect:

1. **More episodes, not more rules.** Ten years of history roughly doubles the sample.
   A wider universe adds episodes faster still — the Scout exists for this reason.
2. **Fewer, more specific hypotheses.** Human-proposed mechanisms (post-earnings drift,
   short-squeeze regimes) beat exhaustive grid search on small samples.
3. **Conditional models.** Regime-switching (rate regime, volatility regime) explains
   why one rule works for MARA and fails for ABT.
4. **Execution realism.** Slippage, gaps and borrow costs dominate precision at the
   margin. A 60% hit rate with 2× ATR stops is not the same as 60% profit.

What does **not** help: more parameters, more grid points, or a lower bar for
"qualified". Those raise the reported number and lower the real one.

## Autonomous strategy discovery

The 15 hand-written families are not the whole hypothesis space. `discovery.py`
searches the *composition* space those families never enumerate: conjunctions of
causal predicates ("setup AND regime AND confirmation"), mirrored for both sides.
It does not invent new mathematics — it systematically tests combinations a human
would not bother to write, and then holds them to the same standard.

Four constraints keep "autonomous" honest:

1. **Deterministic generation.** Rules come from a seeded sample over a sorted
   catalogue (~80 two-way + ~160 three-way conjunctions). Same seed, same rules.
   Without this, every run would be a fresh lottery and nothing would be
   falsifiable.
2. **Identical validation.** Each rule runs through the same nested purged
   walk-forward, event scoring, and gate stack as the core library. A discovered
   rule gets no discount for being new.
3. **Multiplicity correction.** 120 rules x 12 symbols ≈ 1,400 tests per run.
   Raw precision at that scale is noise, so survivors must also pass
   Benjamini–Hochberg FDR control (q = 0.10) against a direction-matched null.
   This bounds the expected share of false discoveries among promoted rules.
4. **Shadow period.** A statistically significant rule **cannot alert**. It enters
   `config/discovery_shadow.yaml`, paper-trades silently, and is promoted to the
   live registry only after ≥8 resolved live signals with precision ≥ 60% and a
   Wilson lower bound ≥ 45%. Discovery proposes; reality promotes.

   Shadow symbols are a data tier of their own: `universe.shadow_symbols()` feeds
   the upstream mirror's target set and the git whitelist, because discovery can
   nominate a name outside the live universe. Without that, its rule would never receive a bar,
   never resolve, and sit in limbo looking like patience while actually starving.
   A rare rule (a few triggers a year) therefore takes years to serve its shadow
   period — that is the honest cost of asking reality rather than the backtest.

Two guards specifically stop the search from degenerating:

- **Degenerate predicates are rejected**: a condition true on >95% of bars (or
  false on >99.5%) silently reduces a rule to a rename of its neighbours while
  consuming an FDR slot.
- **Near-duplicates of hand-written families are reported, never shadowed**: the
  overlap check compares the stance series against every existing family's
  default parameters; ≥ 0.90 agreement means it is a rename, not a discovery.

Reproduce:

```bash
python -m stocklab.cli discover                      # full run, registers shadows
python -m stocklab.cli discover --no-register         # report only
python -m stocklab.cli discover --seed 999 --q 0.05   # different sample, stricter FDR
cat StockData/_reports/discovery/latest.json | python -m json.tool | head -80
```

The report carries the seed, the hypothesis count, the FDR level, every gate
verdict, and the overlap score — so a discovery can be re-derived, audited, or
rejected without trusting the run that produced it.

## Trend-suspension windows (2026-12-04)

The operator tightened the earnings rule and added a second, market-wide one:

> Skip the period of the U.S. stock market circuit breaker: end all trend
> analysis before the circuit breaker, and restart trend analysis after the
> circuit breaker. End all trend analysis before earnings announcements, and
> restart trend analysis after earnings announcements.

This **replaces** the asymmetric 2026-11-13 blackout. The old rule only
withheld the *announcement* of a new stance and let an existing trend end
normally; the new rule stops trend analysis altogether inside a window. Three
design choices were confirmed before implementation: detect market-wide halts
from SPY daily bars, force termination + reset (rather than freezing a trend
in place), and immediately re-run the full research layer.

### Semantics

Inside **any** suspension window all trend analysis stops:

* Every stance is forced flat, so a running trend ends on the last bar
  **before** the window. Nothing is carried across the event — a trend may
  not survive it, and no `trend_start`, target price or success rate is
  frozen in place.
* On the **first bar after** the window analysis restarts. Because the
  preceding bar was flat, a directional stance there is a genuine
  transition: `is_new = True`, `trend_start` is dated to that bar, and
  `trend_target_price` is re-anchored to that bar's close. The usual
  seven-element Slack DM goes out. It is a **fresh trend, not a resumed
  one**.

Two window sources are merged into one mask (`stocklab/suspension.py`):

| Source | Scope | Window |
|---|---|---|
| Earnings report | per symbol | day before + report day + day after (trading days) |
| Market-wide circuit breaker | all symbols | halt day + `days_after` (default 1) trading day |

`info()` reports the circuit breaker first: a market-wide halt is rarer and
outranks a same-name earnings event when both land on one bar.

### Circuit-breaker detection (`stocklab/circuit_breaker.py`)

NYSE rule: a Level 1 / 2 / 3 halt fires when the S&P 500 falls 7% / 13% / 20%
from the previous close during regular hours. This repo has no intraday feed,
so the **daily low of SPY vs the prior close** is the proxy. A daily bar cannot
say whether the decline happened before the 15:25 ET cutoff, so detection is
deliberately conservative: it can flag a near-miss (2025-04-10 SPY low
`-7.16%` but close `-4.38%` → Level 1). A false positive only *shortens* a
trend; it never invents one. Thresholds are strictest-first, so a `-21%` day
is Level 3.

Real market-wide halts last happened in March 2020, before this dataset begins
(2021-01-04), so today the detector mostly guards **future** bars: as
`sync-data` appends SPY bars a new halt is picked up automatically, with no
code change and no external dependency. The detected 2025-04-10 Level 1 day
plus 2025-04-11 is the concrete replay case used in the tests.

### Live implementation

`signals.evaluate_entry()` copies the raw stance series into `sig_arr` and
applies `suspension.mask()`:

```python
sig_arr = np.asarray(sig, dtype=float).copy()
smask = suspension.mask(df["date"], symbol)
if smask is not None and smask.any():
    sig_arr[smask] = 0.0
```

The contiguous same-direction run is then traced on `sig_arr`, not on `sig`.
The flat bars inside the window break the run, so an old trend ends on the
last pre-window bar; the first directional bar afterwards sees `prev == 0`
and becomes a new trend with its own start date and fixed target. Alerts
carry a `suspension` field (type, relation, level) alongside the legacy
`blackout` field, and the run payload carries a `trend_suspension` health
block.

### Research mirror

Live and research use the **same** mask. `research.py`, `discovery.py`,
`batch.py` and `scripts/research_ab.py` build `blocked` via
`suspension.mask()` and pass it to `score_events()` (triggers inside a
window are removed from walk-forward scoring) **and** to
`labeling.forward_labels()` / `labeling.days_to_move()` (`blocked=`). The
label functions truncate any forward path at the next suspension bar: a
threshold touched before the window still counts as a hit, but a touch
after the window is a miss or unresolved — a trend that live would have
ended cannot borrow post-event prices to qualify. With no `blocked` mask
the label functions reproduce legacy behaviour exactly, which is how the
A/B script measures the effect rather than asserting it.

### Configuration and failure contract

`config/settings.yaml` gains a `trend_suspension` block: `enabled`,
`research_aware`, `circuit_breaker` (`benchmark: SPY`, `levels`,
`days_after: 1`) and `earnings` (`days_before: 1`, `days_after: 1`).
`earnings_blackout.research_aware` is retained as a legacy fallback for the
A/B script. The mask is a pure function of committed calendar data and
committed SPY bars, so the same repository state reproduces the same
research output byte for byte.

Failure is **open, never fatal**: a missing/stale earnings calendar or
missing SPY bars yields no window for that source, `mask()` returns `None`
when neither source fires, and the caller's default path is preserved. The
dashboard's 趋势暂停窗口 card shows the detected halt count, the most recent
halt date and level, the window length, and whether the research mirror is
on.

### Measured effect of the full rerun (2026-12-04)

The full 43-symbol registry was re-researched and re-audited immediately
(`cli research` + `cli evolve`), then the dashboard rebuilt:

* Registry: **19 active / 22 watch / 2 unqualified → 10 active / 33 watch**.
  Active: `AAOI, AXTI, COHR, EOSE, KEEL, MSTU, RIOT, SBET, SOXL, TSLL`.
  Only `RIOT` keeps a speed category (FAST); its OOS precision drops from
  81.2% to 77.8% once paths crossing a window stop counting as hits.
* Dashboard: 10 qualified, `trends = 0` in the 14-day lookback, data as of
  2026-12-03, new 趋势暂停窗口 card with 2025-04-10 Level 1.
* Replay check on 2025-04-14: 42 symbols carried the circuit-breaker mask;
  all 19 then-active trends had `trend_start` on or after the restart bar —
  none spanned the window. A 2026-12-03 postclose dry-run showed `CHPT`
  forced flat on its report day.
* Tests: +19 cases in `tests/test_suspension.py` (thresholds, boundaries,
  weekend skip, merged masks, info priority, forced flat, restart re-anchor,
  forward-path truncation); suite baseline **134 passed**.

## Volatility: the 90% accuracy question (2026-12-08)

The operator asked for a second agent that predicts a **large move in the next
few sessions** — which ticker, how many trading days, how many percent — at
">90% accuracy". That request has two readings, and they are not equivalent:

| Reading | 50-symbol study, 5 sessions, ±15% | Verdict |
|---|---|---|
| Overall accuracy of a yes/no call | close-based label: always saying "no" scores **90.56%**; best model 90.76% (+0.20pp) | Met by a rule that contains no information |
| Precision of the calls actually issued | amplitude label: best single threshold 81.2%, high-volatility subpool 82.0% | Not reachable by threshold-hunting |

So the metric that matters is the second one, and the honest design is to make
the agent **abstain** rather than lower its own bar. What is measured is the hit
rate of the calls it chooses to make.

### What the agent predicts

Direction is dropped: pooled OOS precision for the trend engine is ~74% with
Wilson bounds hugging 50%, while the unconditional probability of a ±15% move in
33 sessions averages 66%. Magnitude is the predictable part (lag-1
autocorrelation of `|r|` ≈ +0.13 versus −0.01 for signed `r`), so the claim is
direction-agnostic: *"SYM moves ≥15% within 5 sessions"*.

### The three things that keep the number honest

1. **Calibration.** The raw logistic score is overconfident exactly where the
   decision is made — predicted 0.96, realised 0.83 above 0.5. An isotonic map
   is fitted on the last 35% of each training block, separated from the fit part
   by an embargo of one label window. The choice is not load-bearing: 25% of the
   block gives 86.9% on 289 calls, 35% gives 86.2% on 290, 45% gives 87.8% on
   311 — a plateau inside one standard error, so the shipped value is the middle
   of a range rather than a tuned optimum. (Shipping 45% for its extra 1.6 points
   would be selecting on the evaluation set, which is the mistake this file
   exists to avoid.)
2. **A fixed rule.** Speak only when the calibrated probability ≥
   `target_accuracy`, and never on a symbol whose own 5-session large-move rate
   is below 20%. Nothing is tuned on the data it is scored on — an earlier
   version searched a threshold grid per fold and *lost* 5 points doing it,
   because it kept selecting 11-sample slices with 100% precision.
3. **Abstention as a feature.** The shipped rule fires 0.19 times per trading day.
   In the 2024 low-volatility grind it fired zero times in fourteen months, and
   the calibration — not a hard-coded filter — is what closed the tap.

### Measured result

Expanding-window walk-forward, 5 folds, embargo = 5 sessions, 554 symbols,
164k symbol-days per fold (818k OOS rows, 1,503 OOS sessions,
2020-11 → 2026-11). The panel is rebuilt from the **upstream snapshot that
production syncs**, not from the local price directory, because the two have
different start dates and therefore different fold boundaries — that mismatch is
exactly what produced an earlier, wrong 93.1% headline.

| Fold | Period | Calls | Precision | Base rate |
|---|---|---|---|---|
| 1 | 2020-11 → 2022-02 | 192 | 89.1% | 10.3% |
| 2 | 2022-02 → 2023-04 | 60 | 73.3% | 13.4% |
| 3 | 2023-04 → 2024-07 | 0 | — | 8.8% |
| 4 | 2024-07 → 2025-09 | 0 | — | 12.2% |
| 5 | 2025-09 → 2026-11 | 38 | 92.1% | 12.4% |
| **Pooled** | | **290** | **86.2%** | **11.4%** |

Wilson 95% lower bound **81.8%**; lift 7.5× over the base rate. Coverage is
0.035% of symbol-days, which is the price of the claim.

### 90% is not reached, and the curve says why

The floor is not a knob that buys accuracy, because every step up also shrinks
the sample the estimate rests on:

| Alert floor | Calls | Precision | 95% lower bound |
|---|---|---|---|
| 0.85 | 1021 | 86.0% | 83.7% |
| 0.88 | 462 | 84.9% | 81.3% |
| **0.90 (shipped)** | **290** | **86.2%** | **81.8%** |
| 0.92 | 232 | 88.8% | 84.1% |
| 0.94 | 164 | 89.0% | 83.3% |
| 0.96 | 153 | 88.9% | 82.9% |
| 0.97 | 25 | 80.0% | 60.9% |
| 0.98 | 23 | 78.3% | 58.1% |

The curve is flat-topped at ~89% and then collapses: five points above the
shipped floor buys 2.8 points of precision and loses 126 of 290 calls; five more
loses 8.9 points. That is the signature of a ceiling, not of a badly placed
threshold. The ceiling belongs to the label: a ±15% excursion inside a fixed
five-session window is partly decided by news the features cannot contain, and
the two zero-call folds show the model correctly refusing to guess in regimes
where its evidence base is thin.

**So the honest statement of the contract is 86.2%, not 90%**, disclosed in the
DM itself (`target 90% → TARGET MISSED`) rather than quietly rounded up. What
the agent does deliver is a 7.5× lift over the 11.4% base rate, published
alongside its own measured precision, so the reader can judge the claim without
trusting it.

### The obvious missing feature, tested

The feature set is entirely price-derived, which means the agent is structurally
blind to the one thing that manufactures ±15% five-session moves: the earnings
report. `StockData/calendar/earnings_history.json` already covers 454 of the 554
names back to 2021-01 (10,334 events), so the gap was measurable rather than
theoretical.

**The label notices earnings, enormously.** Splitting the same 818k OOS rows by
whether an earnings date falls inside the five-session window:

| | rows | P(±15% move) |
|---|---|---|
| earnings inside the window | 41,112 | **27.8%** |
| no earnings in the window | 622,639 | 10.2% |

A 2.7× lift from a calendar field that costs nothing to know. And the shipped
model barely touches it: of 170 calls on symbols with a calendar, only **3** sit
inside an earnings window (all three hit); 127 sit more than 21 sessions away.
That is not a coincidence — pre-earnings price action is quiet by construction,
so a volatility-feature model sees nothing to speak about, then the report moves
the stock.

So the feature was added and the panel re-measured, same rule, same folds,
`d_ern` (sessions to the next report, clipped at 60) and `ern_in_win`:

| features | calls | precision | 95% LB | at floor 0.92 |
|---|---|---|---|---|
| 11 price features (shipped) | 290 | 86.2% | 81.8% | 88.8% (232) |
| + earnings proximity | 310 | **87.1%** | 82.9% | 89.8% (244) |

**One point, on twenty extra calls.** The mechanism is real and the direction is
right, but the gain is inside one standard error and does not move the ceiling.
The explanation is uncomfortable and worth stating: knowing that a report is due
tells you a large move is three times more likely, but not which way it goes —
and the sign is what a ±15% excursion measures. Within earnings windows the
outcome is close to a coin flip on direction, so the extra information raises the
base rate without raising the discriminability the 90% bar needs. Earnings
features are therefore *not* shipped: a one-point gain on 300 calls, selected on
the same rows that measure it, is exactly the trade this document argues against.

### What this does not say

* The lower bound is 81.8%: even the point estimate does not clear 90%, and the
  interval is wide because 290 calls is not a lot. Fold 2 (60 calls, 73.3%) is
  the evidence that the rule can have a long bad stretch — it is also the fold
  that a threshold search would have quietly deleted.
* A correct magnitude call is not a trade: it says a 20% move is likely, not
  which way. The DM says so explicitly.
* `estimate_move` is the median realised excursion of historical events in the
  same volatility regime, with quartiles attached — a base-rate analogue, not a
  path forecast.
* The prior 50-symbol study (`scripts/analyze_volatility_5d.py`,
  `reports/volatility_5d.html`) remains the audit trail for *why* threshold
  hunting failed; the two must agree, and they do: both put the honest ceiling
  for a bare threshold in the high 80s at best, and 90% out of reach on
  accuracy-of-calls while remaining trivially reachable, and worthless, on
  overall accuracy (always answering "no move" scores 88.6% at this base rate).

Reproduce with `python -m stocklab.cli vol-backtest`
(→ `StockData/_reports/vol_agent_backtest.json`).

## Earnings blackout — historical record (2026-11-13, superseded 2026-12-04)

> The three paragraphs below describe the **old asymmetric semantics** in
> force before 2026-12-04, kept as the record of why the research mirror was
> built and what it measured. The rule actually in force is the
> trend-suspension window in the section above. The mechanics, the mirror
> and the measured-effect tables that follow are unchanged historical results.

A stance transition was only *news* if it survived the one event that
manufactures ±15% moves without any strategy's help: the earnings report.
The blackout window was the trading day **before** the report, the report day
itself, and the trading day **after** it (the after-leg exists because most
releases land after the close and the market's first repricing bar is the
next session).

The asymmetry was deliberate at the time: an EXISTING trend could end on any
day, including the day before earnings — nothing was frozen. Only the
*announcement* of a NEW stance was withheld, and it returned automatically the
second trading day after the report. Alerts suppressed by the gate still
appeared as context rows (⏸ marker) with the report date named.

The same gate governed shadow-rule evidence: a shadow signal born on an
earnings bar never entered the live-precision log. Research (walk-forward,
discovery, FDR) originally ran on the full history including report bars — a
documented divergence between offline statistics and live announcements.
That divergence was closed by the research mirror described below, whose
measured effect is the historical record that motivated the stronger
2026-12-04 suspension rule.

Mechanics:

- **Source**: `api.nasdaq.com/api/calendar/earnings?date=YYYY-MM-DD`, scanned
  over [today − 7, today + 60] trading days by the `sync-data` workflow's
  calendar step (a report-date calendar, not price history;
  `python -m stocklab.cli calendar` refreshes standalone). Coverage forward
  is ~3-6 weeks — the calendar populates as companies confirm dates.
- **Cache**: `StockData/calendar/earnings.json`, committed with the dataset
  so signal runs never need the network for the gate.
- **Failure contract**: a missing, stale or unreadable calendar degrades to
  "no blackout" with a visible `earnings_calendar` health block in every
  signal artifact — the gate fails open, never silently, never fatally.
- **Trading-day math** uses the exchange-holiday rules from `timeguard.py`,
  so "one day before" a Monday report is Friday, and the after-leg of a
  Wednesday-before-Thanksgiving report is Friday.

### Research mirror: the same gate, applied offline

The live gate only decides what gets *announced*. It does not fix the
statistic that justifies a promotion — that statistic was computed on
history where events on earnings bars were scored like any other. A rule can
therefore clear the 60% precision gate partly on calendar luck and then go
quiet in production for reasons that look like decay but are actually the
gate doing its job.

The mirror closed that loop: when the research-aware switch is on (default),
an event whose trigger bar sits inside the blackout window is removed from
walk-forward scoring entirely — not a hit, not a miss, not a sample. The
exclusion applies to training folds, in-fold parameter selection, test folds,
the pooled OOS statistic, and the in-sample "overfit exhibit", because each of
those numbers is meant to describe the same rule the desk is allowed to trade.
Since 2026-12-04 the active switch is `trend_suspension.research_aware` and
the mask covers earnings **and** circuit breakers; `earnings_blackout.
research_aware` remains only as the legacy fallback used by
`scripts/research_ab.py` for the A/B comparison.

Implementation notes:

- The mask is a boolean array over the symbol's bars (`suspension.mask()`,
  historically `earnings.blackout_mask`), threaded through `score_events` -
  the single choke point every scoring path already goes through. There is no
  second code path that could quietly ignore it.
- It requires historical report dates. `python -m stocklab.cli
  calendar-history` scans the Nasdaq calendar forward from 2021-01-04
  (~1490 trading days, checkpointed every 25 days, resumable, failed days
  retried), keeping only symbols in the batch universe plus the live
  universe. Output: `StockData/calendar/earnings_history.json`, committed.
- Determinism holds: the mask is a pure function of committed calendar data,
  so the same repository state reproduces the same research output byte for
  byte.
- With no calendar for a symbol the mask is `None` and scoring is unchanged -
  the mirror degrades to the legacy statistic rather than failing.
- Turning the switch off reproduces the pre-mirror numbers, which is how the
  size of the earnings effect gets measured rather than asserted: run both,
  compare `qualified` sets.

#### Measured effect (12 live symbols, 2026-11-13)

Backfilled 1,473 trading days of report dates (2021-01-04 → 2026-11-13,
454 symbols, zero failed days). Masked bars run 4-5% of each symbol's
history; 9 of 12 symbols had at least one OOS event removed.

| Symbol | Gate off (pre-mirror) | Gate on (production) | Consequence |
|---|---|---|---|
| ANET | 80.0% (n=10), LB 49.0% | 70.0% (n=10), LB 39.7% | **active → watch**; the 10-point edge was earnings |
| AAOI | 75.0% (n=16), `vol_regime_momentum` | 70.8% (n=24), `donchian_breakout` | stays active, larger and cleaner sample |
| AA | 28.6% (n=28), `zscore_meanrev` | 31.8% (n=22), `range_expansion` | rule re-selected, still watch |
| MARA | 69.6% (n=23), `supertrend` | 71.4% (n=21), `supertrend` | stays active, slightly stronger |

The ANET case is the argument in miniature: a 2-of-10 difference flips a
status, because both numbers are tiny and the Wilson bound is ruthless.
That is the protocol working - the earlier "qualified" verdict was partly
a calendar artefact, and the desk is better off knowing it now than after
two quarters of watching a rule that never had the edge.

#### Batch-scale rerun (305 screened symbols, 2026-11-13)

The full batch was re-researched from zero with the mirror on (pre-mirror
checkpoints archived). The earnings effect is not a live-universe curiosity:

- 245 of 305 symbols changed OOS precision; 174 lost OOS events outright.
  Masked bars run ~4.8% of each symbol's history.
- **The qualified set inverted: ANET out, MU in.** ANET's 80%/n=10 fell to
  70% (LB 39.7%, below the 0.45 gate) exactly as in the live universe; MU
  (zscore_meanrev z=2.0) qualified at 71.4% n=14, LB 45.4%, lift 2.28 -
  a memory-sector name whose edge survives calendar honesty.
- Rule identity churned widely (e.g. AAOI vol_regime_momentum ->
  donchian_breakout on a larger sample): with earnings bars removed the
  in-fold selection simply picks different parameters, which is the
  selection process working on cleaner inputs, not noise.

#### Discovery-layer rerun (305 symbols, 2026-11-13)

Discovery was re-run over the same 305 screened symbols with the mirror on
(baseline snapshotted as `latest_premirror_20261113.json`, local):

- Tests 15,914 -> 13,725 (blackout bars remove evaluable events, so some
  (symbol, rule) pairs fall below the minimum sample and stop being
  hypotheses at all); FDR-significant 17 -> 20; gate-passing 4 -> 3.
- Novel survivors 2 -> 1. **The CIEN rule - 100% precision on n=10 - did not
  merely weaken, it stopped existing as a hypothesis**: after earnings bars
  are excluded the rule triggers fewer than the minimum 8 times. A perfect
  record built on ten trades, most of which sat on report days, was never
  evidence. The WDC rule survives honestly (84.2% n=19, LB 62.4%); the same
  rule fires on LITE at 83.3% n=18 but overlaps an existing registered rule
  at 0.90, so it is replication evidence, not a novel entry.
- Shadow registry audited under the same gates: of five registered rules,
  two survive on their own merits (AAOI 71.8% n=39, WDC 84.2% n=19) and
  three were **retired** (ANET x2, CIEN - each fell below n=8 once earnings
  bars were excluded; their live counters were zero, so nothing observable
  changes). CIEN's daily data leaves the tracked whitelist accordingly.

The pattern across all three layers is one finding in three costumes: the
loudest edges in the pre-mirror statistics were the ones the calendar was
manufacturing.

## Search-space expansion + cross-symbol replication (2026-11-13)

Two changes shipped together, because they offset each other's failure mode:

**1. The catalogue grew 4x (120 -> 400 sampled rules, 240 -> 1,080 in the full
catalogue).** Nine features joined the predicate vocabulary:

- risk-adjusted momentum (`atr_norm_roc5`: the 5d move measured in ATRs),
- streaks (`down_streak`, `up_streak`, capped at 6),
- short-horizon volatility regime (`rvol_pct63`: 63d percentile) and
  Bollinger-width percentile (`bb_width_rank252`: squeeze vs expansion),
- 20d volume trend (`vol_trend`),
- **cross-sectional relative strength** (`rs_spy21`, `rs_spy63`: return vs
  SPY over the same window) and market coupling (`corr_spy63`).

The cross-sectional features are why SPY became a *benchmark frame*: tracked
data mirrored daily like any symbol, but never registered for signals. The
feature set is stable across callers - without a benchmark frame the rs/corr
columns exist as NaN, and a rule whose predicates are NaN-everywhere is
rejected as degenerate rather than silently half-firing. Mirroring rules for
the new features are explicit (`down_streak` mirrors onto `up_streak`,
percentile features mirror across the scale, `coupled`/`vol_building` are
direction-agnostic confirmations) - no mechanical negation of level features,
the same discipline as the original catalogue.

The honest cost: 4x the rules means 4x the hypotheses under one BH-FDR
correction, so each individual rule needs a smaller p-value to clear the same
q=0.10. The expansion buys breadth of *ideas*, not breadth of *discoveries*;
the replication channel is what converts breadth into yield.

**2. Cross-symbol replication channel.** A rule that clears every gate
(FDR included) on TWO symbols whose daily returns correlate >= 0.5 has been
validated on independent samples of the same economic regime. This is the
strongest offline evidence the pipeline can produce - the WDC/LITE pair from
the batch rerun was the working proof before it became a mechanism.

Replicated rules may enter the shadow registry even when they duplicate a
hand-written family (overlap >= 0.90, which otherwise excludes them): the
replication *is* the new information. Each registered shadow entry records
`discovery.replicated: true` for audit. The report gains a `replicated` block
(grouped by rule with pair correlation and per-symbol stats) and the survivor
counts split into novel vs replicated-only.

Rationale for stopping here: frequency was evaluated and rejected (repeated
testing on one-new-bar-per-day inputs is optional stopping, not research);
broadening the hypothesis space and demanding independent replication are the
two levers that raise yield without lowering a single gate.

### Measured effect of the expansion (305 symbols, 2026-11-13, full catalogue)

| Run | Rules | Tests | FDR-sig | Gates | Survivors |
|---|---|---|---|---|---|
| pre-expansion (mirror on) | 120 | 13,725 | 20 | 3 | 1 (WDC) |
| expanded sample (200/200) | 400 | 37,848 | 39 | 3 | 1 (DAL) |
| full catalogue (216/864) | 1,080 | 71,474 | 96 | 18 | 6 |

Defaults now run the full catalogue: ~10 min for a 305-symbol sweep locally,
~1 min for the weekly CI sweep over the registry names.

Six survivors, four of them expressible only through the new vocabulary:

- **WDC `disc_52ce95314d`** (adx14>25, gap>0.015, **rvol_pct63<0.3**): the
  storage-cluster rule with the 63d volatility percentile replacing the 252d
  rank - 100% on n=16, LB 80.6%, p=1.4e-08 (survives Bonferroni, not just BH).
  Audit: 38% of its triggers sit inside a 21-day window that contains an
  earnings date - part of the edge is pre-earnings drift riding in the OUTCOME
  window (the trigger bars themselves are mirror-clean). The shadow period,
  where the then-live blackout suppressed earnings-week signals, was exactly the
  test of how much edge remains without the calendar's help.
- **LITE `disc_de7af1cc64`** - registered by the replication channel (pair corr
  0.527 with WDC, combined n=37), the mechanism's first production use.
- **DAL `disc_4a84aacd05`** (corr_spy63>0.5, obv_slope>0, **rs_spy63<-0.05**):
  a market-coupled laggard mean-reversion setup - a hypothesis the old
  catalogue could not state.
- **EL** (corr_spy63>0.5, gap>0.015, obv_slope>0) and **TWLO**
  (above200, gap>0.015, **rs_spy21>0**) - both cross-sectional.

Shadow registry: 7 rules (AAOI, WDC x2, LITE, DAL, EL, TWLO); tracked universe
19 names (13 live + SPY benchmark + 5 shadow symbols). Near-duplicates with
overlap=1.0 against already-registered strategies are correctly *not*
registered - replication is not a loophole for restating the same signal.
