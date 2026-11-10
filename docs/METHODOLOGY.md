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
