"""Speed categories: configurable (threshold, day-window, success bar) splits.

turbo - +-11% within 5 trading days, success > 90%
rapid - +-15% within 15 trading days, success > 90%
fast  - +-15% within 21 trading days, success > 80%
slow  - +-15% in 22-33 trading days, success > 80%
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from stocklab import backtest, labeling
from stocklab.research import assign_category, category_specs


SPECS = [
    {"name": "turbo", "move_threshold": 0.11, "max_days": 5, "min_days": 1, "min_success": 0.90},
    {"name": "rapid", "move_threshold": 0.15, "max_days": 15, "min_days": 1, "min_success": 0.90},
    {"name": "fast", "move_threshold": 0.15, "max_days": 21, "min_days": 1, "min_success": 0.80},
    {"name": "slow", "move_threshold": 0.15, "max_days": 33, "min_days": 22, "min_success": 0.80},
]


def _score(labels, dtt, idx, dirs, fast_days=21, cat_specs=None, cat_dtt=None):
    n = len(labels)
    z = np.zeros(n)
    return backtest.score_events(
        idx, dirs, np.asarray(labels, dtype=float), z, z, z, np.asarray(dtt, dtype=float),
        fast_days=fast_days, cat_specs=cat_specs, cat_dtt=cat_dtt,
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


# --------------------------------------------------------------------------- #
# days_to_move: direction-specific time-to-threshold arrays
# --------------------------------------------------------------------------- #
def test_days_to_move_direction_specific():
    # From 100: +11% touched at bar 3 (111), -11% touched at bar 5 (88).
    # From 100 (bar 1): +11% at bar 3 (2 days on), -11% at bar 5 (4 days on).
    px = pd.Series([100.0, 100.0, 105.0, 111.0, 120.0, 88.0, 130.0])
    up, dn = labeling.days_to_move(px, threshold=0.11, horizon=5)
    assert up[0] == 3 and dn[0] == 5
    assert up[1] == 2 and dn[1] == 4
    # The unresolved tail (last `horizon` bars) stays NaN.
    assert np.isnan(up[2]) and np.isnan(dn[6])


def test_days_to_move_never_touched_is_nan():
    px = pd.Series([100.0] * 8)
    up, dn = labeling.days_to_move(px, threshold=0.11, horizon=5)
    assert np.isnan(up[:3]).all() and np.isnan(dn[:3]).all()


# --------------------------------------------------------------------------- #
# configured categories in score_events
# --------------------------------------------------------------------------- #
def _cat_dtt(up_turbo, dn_turbo, up_rapid, dn_rapid, n=4):
    arr = np.full((2, n, 2), np.nan)
    arr[0, :, 0], arr[0, :, 1] = up_turbo, dn_turbo
    arr[1, :, 0], arr[1, :, 1] = up_rapid, dn_rapid
    return arr


def test_score_events_categories_direction_aware():
    # 4 signals: bull, bear, bull, bull. All labels resolve as hits.
    labels = [1.0, -1.0, 1.0, 1.0]
    dirs = np.array([1.0, -1.0, 1.0, 1.0])
    idx = np.arange(4)
    cat_dtt = _cat_dtt(
        up_turbo=[2.0, np.nan, 4.0, 7.0],   # bull side, days to +11%
        dn_turbo=[np.nan, 3.0, np.nan, np.nan],  # bear side, days to -11%
        up_rapid=[12.0, np.nan, 16.0, 15.0],  # days to +15%
        dn_rapid=[np.nan, 20.0, np.nan, np.nan],
    )
    out = _score(labels, [10.0, 10.0, 10.0, 10.0], idx, dirs, cat_specs=SPECS[:2], cat_dtt=cat_dtt)
    # turbo (<=5 days): sig0 up=2, sig1 dn=3, sig2 up=4 hit; sig3 up=7 misses.
    t = out["categories"]["turbo"]
    assert t["hits"] == 3 and abs(t["rate"] - 0.75) < 1e-9
    assert t["median_days"] == 3.0 and t["move"] == 0.11 and t["max_days"] == 5
    # rapid (<=15 days): sig0 up=12, sig3 up=15 (boundary counts);
    # sig1 dn=20 and sig2 up=16 miss.
    r = out["categories"]["rapid"]
    assert r["hits"] == 2 and abs(r["rate"] - 0.5) < 1e-9
    assert r["median_days"] == 13.5


def test_score_events_category_min_days_window():
    # slow spec: only touches in [22, 33] count.
    labels = [1.0, 1.0, 1.0]
    cat_dtt = np.full((1, 3, 2), np.nan)
    cat_dtt[0, :, 0] = [25.0, 20.0, 33.0]  # 25 in-window, 20 too early, 33 boundary
    out = _score(labels, [25.0, 20.0, 33.0], np.arange(3), np.ones(3),
                 cat_specs=[SPECS[3]], cat_dtt=cat_dtt)
    s = out["categories"]["slow"]
    assert s["hits"] == 2  # 25 and 33; 20 is below min_days=22
    assert s["min_days"] == 22


def test_score_events_categories_absent_without_specs():
    out = _score([1.0, 1.0], [5.0, 6.0], np.arange(2), np.ones(2))
    assert out["categories"] == {}


# --------------------------------------------------------------------------- #
# assign_category: first configured match wins, strict inequality
# --------------------------------------------------------------------------- #
def test_assign_category_turbo_wins_over_rapid():
    oos = {
        "n": 10,
        "categories": {
            "turbo": {"hits": 10, "rate": 0.95, "median_days": 3.0, "move": 0.11, "max_days": 5},
            "rapid": {"hits": 10, "rate": 1.0, "median_days": 8.0, "move": 0.15, "max_days": 15},
        },
    }
    cat = assign_category(oos, SPECS)
    assert cat["name"] == "turbo"  # strictest first, not the highest rate


def test_assign_category_rapid_when_turbo_below_bar():
    oos = {
        "n": 10,
        "categories": {
            "turbo": {"hits": 5, "rate": 0.5, "median_days": 4.0, "move": 0.11, "max_days": 5},
            "rapid": {"hits": 9, "rate": 0.92, "median_days": 9.0, "move": 0.15, "max_days": 15},
        },
    }
    cat = assign_category(oos, SPECS)
    assert cat["name"] == "rapid"
    # per-category stats ride along for notifications
    assert cat["cats"]["rapid"]["rate"] == 0.92


def test_assign_category_strictly_over_the_bar():
    oos = {
        "n": 10,
        "categories": {
            "fast": {"hits": 8, "rate": 0.80, "median_days": 10.0, "move": 0.15, "max_days": 21},
        },
    }
    # rate == min_success is NOT enough: the bar is strictly over.
    cat = assign_category(oos, SPECS)
    assert cat["name"] is None
    oos["categories"]["fast"]["rate"] = 0.81
    cat = assign_category(oos, SPECS)
    assert cat["name"] == "fast"


def test_assign_category_unclassified_when_all_below_bar():
    oos = {
        "n": 10,
        "categories": {
            "turbo": {"hits": 4, "rate": 0.4, "median_days": 3.0, "move": 0.11, "max_days": 5},
            "rapid": {"hits": 6, "rate": 0.6, "median_days": 9.0, "move": 0.15, "max_days": 15},
            "fast": {"hits": 7, "rate": 0.7, "median_days": 12.0, "move": 0.15, "max_days": 21},
            "slow": {"hits": 2, "rate": 0.2, "median_days": 28.0, "move": 0.15, "max_days": 33},
        },
    }
    cat = assign_category(oos, SPECS)
    assert cat["name"] is None


def test_category_specs_from_settings():
    settings = {
        "labeling": {
            "categories": [
                {"name": "turbo", "move_threshold": 0.11, "max_days": 5, "min_success": 0.9},
                {"name": "slow", "move_threshold": 0.15, "min_days": 22, "max_days": 33, "min_success": 0.8},
            ]
        }
    }
    specs = category_specs(settings)
    assert specs[0] == {"name": "turbo", "move_threshold": 0.11, "max_days": 5, "min_days": 1, "min_success": 0.9}
    assert specs[1]["min_days"] == 22
    assert category_specs({"labeling": {}}) == []
