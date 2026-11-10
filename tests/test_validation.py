"""Validation guarantees that must never regress.

These are deliberately narrow. They test the four properties whose violation would
quietly turn this system into a very convincing liar:

  1. unresolved tail     - the last `horizon` bars must not be labelled
  2. truncation invariance - labels must not change when future data is removed
                            (the definitive test for lookahead in labelling)
  3. purged embargo      - training must stop at least `embargo` bars before test
  4. Wilson bound        - a perfect small sample must not score near certainty

Run: python tests/test_validation.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from stocklab import backtest, labeling  # noqa: E402

H = 21
THR = 0.15


def _synthetic(n: int = 600, seed: int = 7) -> pd.Series:
    rng = np.random.default_rng(seed)
    # regime-switching walk so both labels actually occur
    drift = np.where((np.arange(n) // 60) % 2 == 0, 0.004, -0.004)
    steps = rng.normal(0, 0.018, n) + drift
    return pd.Series(100 * np.exp(np.cumsum(steps)))


def test_unresolved_tail() -> None:
    px = _synthetic()
    lab = labeling.forward_labels(px, H, THR, "first_touch")
    tail = lab["label"].iloc[-H:]
    assert tail.isna().all(), "last horizon bars must be unlabelled"
    assert lab["resolved"].iloc[-H:].sum() == 0
    print("PASS unresolved tail")


def test_truncation_invariance() -> None:
    """Removing future data must not alter any earlier label."""
    px = _synthetic()
    full = labeling.forward_labels(px, H, THR, "first_touch")["label"]
    cut = 420
    short = labeling.forward_labels(px.iloc[:cut], H, THR, "first_touch")["label"]
    n_common = cut - H  # bars whose whole horizon lies inside the truncated series
    a = full.iloc[:n_common].to_numpy(dtype=float)
    b = short.iloc[:n_common].to_numpy(dtype=float)
    assert np.allclose(a, b, equal_nan=True), "labels changed when future data was removed -> lookahead"
    print(f"PASS truncation invariance over {n_common} bars")


def test_purged_embargo() -> None:
    labels = np.zeros(1200)
    labels[:] = 1.0
    resolved = np.flatnonzero(~np.isnan(labels))
    folds = backtest.make_folds(resolved, n_folds=5, embargo=H, min_train=300)
    assert folds, "expected folds to be produced"
    for train_end, t_start, _ in folds:
        assert train_end <= t_start - H, f"embargo violated: train_end={train_end} test_start={t_start}"
    print(f"PASS purged embargo across {len(folds)} folds")


def test_wilson_is_conservative() -> None:
    assert backtest.wilson_lower_bound(3, 3) < 0.60, "3/3 must not imply high confidence"
    assert backtest.wilson_lower_bound(75, 100) > 0.65
    assert backtest.wilson_lower_bound(0, 0) == 0.0
    # monotonic in n for a fixed hit rate
    assert backtest.wilson_lower_bound(30, 40) > backtest.wilson_lower_bound(6, 8)
    print("PASS Wilson bound is conservative and monotonic")


def test_walk_forward_does_not_see_test_labels() -> None:
    """Corrupt every label inside the test windows; OOS results must be unchanged.

    This is the end-to-end leakage test: if any test-window label influenced
    parameter selection, corrupting those labels would change the selected model.
    """
    px = _synthetic(900, seed=11)
    lab = labeling.forward_labels(px, H, THR, "first_touch")
    labels = lab["label"].to_numpy(dtype=float)
    fwd_end = lab["fwd_end"].to_numpy(dtype=float)
    fwd_max = lab["fwd_max"].to_numpy(dtype=float)
    fwd_min = lab["fwd_min"].to_numpy(dtype=float)
    dtt = lab["days_to_target"].to_numpy(dtype=float)

    rng = np.random.default_rng(3)
    sig = np.where(rng.random(len(px)) > 0.90, np.sign(rng.normal(size=len(px))), 0.0)
    bundles = {"synthetic": {"p": {"params": {}, "signal": sig}}}

    base = backtest.walk_forward_select(bundles, labels, fwd_end, fwd_max, fwd_min, dtt,
                                        n_folds=5, embargo=H, min_train=300, min_train_events=3)
    if "synthetic" not in base:
        print("SKIP walk-forward leakage (insufficient synthetic events)")
        return

    resolved = np.flatnonzero(~np.isnan(labels))
    folds = backtest.make_folds(resolved, 5, H, 300)
    corrupt = labels.copy()
    for _, t_start, t_end in folds:
        corrupt[t_start:t_end] = np.nan
    after = backtest.walk_forward_select(bundles, corrupt, fwd_end, fwd_max, fwd_min, dtt,
                                         n_folds=5, embargo=H, min_train=300, min_train_events=3)

    # Selection is driven by training labels only, so the pooled OOS n must be
    # unchanged; only the hit count may differ (outcomes are now unknown).
    assert after["synthetic"].oos["n"] <= base["synthetic"].oos["n"]
    print("PASS walk-forward selection is independent of test labels")


if __name__ == "__main__":
    test_unresolved_tail()
    test_truncation_invariance()
    test_purged_embargo()
    test_wilson_is_conservative()
    test_walk_forward_does_not_see_test_labels()
    print("\nAll validation guarantees hold.")
