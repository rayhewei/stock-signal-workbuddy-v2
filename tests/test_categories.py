"""Speed categories: fast (<=21 trading days) vs slow (22-32) resolution."""
from __future__ import annotations

import numpy as np

from stocklab import backtest
from stocklab.research import assign_category


def _score(labels, dtt, idx, dirs, fast_days=21):
    n = len(labels)
    z = np.zeros(n)
    return backtest.score_events(
        idx, dirs, np.asarray(labels, dtype=float), z, z, z, np.asarray(dtt, dtype=float),
        fast_days=fast_days,
    )


def test_score_events_splits_hits_into_fast_and_slow():
    # 4 bullish signals, all resolved hits: dtt 5, 12, 25, 30.
    labels = [1.0] * 4
    dtt = [5.0, 12.0, 25.0, 30.0]
    out = _score(labels, dtt, np.arange(4), np.ones(4))
    assert out["n"] == 4
    assert out["hits"] == 4
    assert out["fast_hits"] == 2  # dtt 5, 12
    assert out["slow_hits"] == 2  # dtt 25, 30
    assert abs(out["fast_rate"] - 0.5) < 1e-9
    assert abs(out["slow_rate"] - 0.5) < 1e-9
    assert out["median_days_fast"] == 8.5
    assert out["median_days_slow"] == 27.5


def test_score_events_misses_belong_to_no_bucket():
    # Signal 1 misses entirely (label 0); signal 2 is an opposite-direction
    # miss (label -1 with dtt counting the WRONG touch); signals 3-4 hit fast.
    labels = [0.0, -1.0, 1.0, 1.0]
    dtt = [float("nan"), 9.0, 4.0, 7.0]
    out = _score(labels, dtt, np.arange(4), np.ones(4))
    assert out["n"] == 4
    assert out["hits"] == 2
    assert out["fast_hits"] == 2
    assert out["slow_hits"] == 0  # the miss at dtt=9 does not count as slow
    assert abs(out["fast_rate"] - 0.5) < 1e-9


def test_score_events_fast_days_boundary():
    # dtt exactly == fast_days counts as FAST; fast_days+1 is SLOW.
    labels = [1.0, 1.0]
    dtt = [21.0, 22.0]
    out = _score(labels, dtt, np.arange(2), np.ones(2))
    assert out["fast_hits"] == 1
    assert out["slow_hits"] == 1


def test_assign_category_fast():
    oos = {"n": 10, "hits": 9, "fast_hits": 9, "slow_hits": 0, "fast_rate": 0.9, "slow_rate": 0.0,
           "median_days_fast": 8.0, "median_days_slow": float("nan")}
    cat = assign_category(oos, fast_days=21, min_success=0.80)
    assert cat["name"] == "fast"
    assert cat["fast_rate"] == 0.9


def test_assign_category_slow():
    oos = {"n": 10, "hits": 9, "fast_hits": 1, "slow_hits": 8, "fast_rate": 0.1, "slow_rate": 0.8,
           "median_days_fast": 15.0, "median_days_slow": 27.0}
    # slow_rate == min_success is NOT enough: the bar is strictly over.
    cat = assign_category(oos, fast_days=21, min_success=0.80)
    assert cat["name"] is None
    oos["slow_rate"] = 0.85
    cat = assign_category(oos, fast_days=21, min_success=0.80)
    assert cat["name"] == "slow"


def test_assign_categories_are_mutually_exclusive():
    # fast_rate + slow_rate <= precision <= 1, so both cannot exceed 0.80.
    # Fast wins when both buckets are large (impossible in practice, but the
    # tie-break must be deterministic).
    oos = {"n": 10, "hits": 10, "fast_hits": 9, "slow_hits": 1, "fast_rate": 0.9, "slow_rate": 0.1,
           "median_days_fast": 6.0, "median_days_slow": 25.0}
    cat = assign_category(oos, fast_days=21, min_success=0.80)
    assert cat["name"] == "fast"


def test_assign_category_unclassified_when_below_bar():
    # Overall precision 70% (qualified at the 60% gate) but neither speed
    # bucket clears 80%: the stock stays qualified, just unclassified.
    oos = {"n": 10, "hits": 7, "fast_hits": 5, "slow_hits": 2, "fast_rate": 0.5, "slow_rate": 0.2,
           "median_days_fast": 10.0, "median_days_slow": 28.0}
    cat = assign_category(oos, fast_days=21, min_success=0.80)
    assert cat["name"] is None
