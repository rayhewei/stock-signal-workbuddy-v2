"""Tests for the offline candlestick-pattern study.

The invariants that matter here are the same ones the production stack cares
about: no look-ahead in the feature builders, and honest multiplicity control
on the pattern-level tests. This is a research script, not a live agent, so we
deliberately do NOT assert any particular lift or AUC value - those are
empirical results that legitimately change with the data.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_candlestick_5d as m


def _ohlc(n: int = 120, seed: int = 7):
    rng = np.random.default_rng(seed)
    px = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    op = px * (1 + rng.normal(0, 0.004, n))
    hi = np.maximum(op, px) * (1 + np.abs(rng.normal(0, 0.01, n)))
    lo = np.minimum(op, px) * (1 - np.abs(rng.normal(0, 0.01, n)))
    return op, hi, lo, px


def test_wilson_lower_bound_is_bounded_and_increasing():
    assert m.wilson_lower_bound(0, 0) == 0.0
    a = m.wilson_lower_bound(60, 100)
    b = m.wilson_lower_bound(90, 100)
    assert 0.0 <= a < b <= 1.0
    # Wilson stays below 1 even at 100/100 (finite-sample shrinkage).
    assert m.wilson_lower_bound(100, 100) == pytest.approx(0.9630, abs=0.001)


def test_benjamini_hochberg_matches_textbook_example():
    # BH is step-up: reject ranks 1..k where k is the LARGEST rank satisfying
    # p_(k) <= q*k/n. At q=0.10, n=10 that is k=6 (0.06 <= 0.06), so ranks
    # 3-4 failing their own thresholds does not stop the later ones.
    pvals = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    keep = m.benjamini_hochberg(pvals, q=0.10)
    assert keep == [True] * 6 + [False] * 4
    assert m.benjamini_hochberg([0.9] * 5) == [False] * 5
    assert m.benjamini_hochberg([0.0001] * 5) == [True] * 5


def test_patterns_are_binary_and_pattern_count_agrees():
    o, h, l, c = _ohlc()
    out = m.candle_patterns(o, h, l, c)
    for p in m.PATTERNS:
        assert set(np.unique(out[p])).issubset({0.0, 1.0})
    expected = sum(out[p] for p in m.PATTERNS)
    np.testing.assert_array_equal(out["pattern_count"], expected)


def test_patterns_are_causal_no_lookahead():
    """Changing a FUTURE bar must not change any pattern value at past bars."""
    o, h, l, c = _ohlc(120)
    base = m.candle_patterns(o, h, l, c)
    o2, h2, l2, c2 = (a.copy() for a in (o, h, l, c))
    shock = 90
    h2[shock:] *= 1.8
    l2[shock:] *= 0.6
    c2[shock:] *= 0.5
    o2[shock:] *= 0.5
    changed = m.candle_patterns(o2, h2, l2, c2)
    for p in m.PATTERNS + ["pattern_count"]:
        np.testing.assert_array_equal(base[p][:shock], changed[p][:shock],
                                      err_msg=f"{p} leaked future information")


def test_morning_star_uses_only_the_last_three_bars():
    n = 60
    c = np.full(n, 100.0)
    o = np.full(n, 100.0)
    h = np.full(n, 100.5)
    l = np.full(n, 99.5)
    i = 30
    o[i - 2], c[i - 2] = 104.0, 100.0          # long bearish
    h[i - 2], l[i - 2] = 104.2, 99.8
    o[i - 1], c[i - 1] = 100.2, 100.6          # small body
    h[i - 1], l[i - 1] = 100.8, 100.0
    o[i], c[i] = 100.4, 103.5                   # bullish close above midpoint
    h[i], l[i] = 103.7, 100.2
    out = m.candle_patterns(o, h, l, c)
    assert out["morning_star"][i] == 1.0
    assert out["evening_star"][i] == 0.0
    assert out["morning_star"][i + 5] == 0.0


def test_long_range_expansion_is_scale_free():
    """The same shape at 10x the price level must trigger identically."""
    o, h, l, c = _ohlc()
    out1 = m.candle_patterns(o, h, l, c)
    out2 = m.candle_patterns(o * 10, h * 10, l * 10, c * 10)
    for p in m.PATTERNS:
        np.testing.assert_array_equal(out1[p], out2[p], err_msg=f"{p} is not scale-free")


def test_build_symbol_drops_the_unresolved_label_tail(tmp_path):
    o, h, l, c = _ohlc(400)
    df = __import__("pandas").DataFrame({
        "date": [f"2024-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(400)],
        "open": o, "high": h, "low": l, "close": c, "adj_close": c,
        "volume": np.full(400, 1e6),
    })
    p = tmp_path / "TEST.csv"
    df.to_csv(p, index=False)
    out = m.build_symbol(p, "highlow")
    assert out is not None and len(out) > 0
    assert set(m.ALL_FEATURES).issubset(out.columns)
    assert out["y"].isin([0, 1]).all()
    assert np.isfinite(out[m.ALL_FEATURES].to_numpy(float)).all()
    assert out["date"].max() < df["date"].iloc[-1]
