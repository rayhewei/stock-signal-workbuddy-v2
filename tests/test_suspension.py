"""Trend-suspension windows (operator decision 2026-12-04).

Guarantees:
  * NYSE-style circuit breakers are detected from SPY daily bars at -7/-13/-20%
    vs the previous close (Level 1/2/3), window = halt day + 1 trading day,
    applied market-wide.
  * Earnings windows (per symbol) and circuit-breaker windows are merged into
    ONE mask used by both live signals and research.
  * Inside a window ALL trend analysis stops: stance is forced flat.
  * On the first bar AFTER the window analysis RESTARTS as a fresh trend:
    is_new=True, trend_start re-dated to that bar, trend_start_price from it.
  * Research must not let a trend borrow prices from inside/after a window:
    forward label paths are truncated at the first suspended bar.
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from stocklab import circuit_breaker as CB
from stocklab import earnings as E
from stocklab import labeling, signals, suspension


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _dates(n: int = 300, start: str = "2021-06-01") -> pd.Series:
    return pd.Series(pd.bdate_range(start, periods=n))


def _frame(n: int = 300, start: str = "2021-06-01", price: float = 100.0) -> pd.DataFrame:
    d = _dates(n, start)
    close = np.full(n, price)
    return pd.DataFrame(
        {
            "date": d,
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": 1e6,
            "adj_close": close,
        }
    )


def _settings(**overrides) -> dict:
    cfg = {
        "enabled": True,
        "research_aware": True,
        "circuit_breaker": {
            "benchmark": "SPY",
            "levels": [
                {"level": 3, "drop": -0.20},
                {"level": 2, "drop": -0.13},
                {"level": 1, "drop": -0.07},
            ],
            "days_after": 1,
        },
        "earnings": {"days_before": 1, "days_after": 1},
    }
    cfg.update(overrides)
    return {"trend_suspension": cfg}


def _bench(drops: dict[int, float], n: int = 30) -> pd.DataFrame:
    """SPY-like frame where `drops[i]` is the LOW vs previous close on bar i."""
    close = np.full(n, 100.0)
    low = close.copy()
    for i, drop in drops.items():
        low[i] = close[i - 1] * (1.0 + drop)
        close[i] = close[i - 1] * (1.0 + drop * 0.5)
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2025-03-01", periods=n),
            "open": np.full(n, 100.0),
            "high": np.full(n, 101.0),
            "low": low,
            "close": close,
        }
    )


@pytest.fixture(autouse=True)
def _isolate_calendar(monkeypatch, tmp_path):
    """Never let the real earnings calendar leak into these tests."""
    monkeypatch.setattr(E, "CALENDAR_PATH", tmp_path / "none_calendar.json")
    monkeypatch.setattr(E, "HISTORY_PATH", tmp_path / "none_history.json")


# --------------------------------------------------------------------------- #
# 1. circuit-breaker detection
# --------------------------------------------------------------------------- #
def test_detects_all_three_levels_strictest_first():
    bench = _bench({5: -0.071, 10: -0.135, 15: -0.21})
    ev = CB.detect(bench, _settings()["trend_suspension"]["circuit_breaker"])
    by_date = {e["date"]: e["level"] for e in ev}
    assert len(ev) == 3
    assert sorted(by_date.values()) == [1, 2, 3]
    assert by_date[str(bench["date"].iloc[5].date())] == 1
    assert by_date[str(bench["date"].iloc[10].date())] == 2
    assert by_date[str(bench["date"].iloc[15].date())] == 3


def test_threshold_is_inclusive_and_near_miss_ignored():
    bench = _bench({3: -0.0699, 4: -0.07, 5: -0.0701})
    ev = CB.detect(bench, _settings()["trend_suspension"]["circuit_breaker"])
    dates = [e["date"] for e in ev]
    assert str(bench["date"].iloc[3].date()) not in dates  # -6.99% is not a halt
    assert str(bench["date"].iloc[4].date()) in dates      # exactly -7%
    assert str(bench["date"].iloc[5].date()) in dates


def test_no_halt_returns_empty_and_mask_none():
    bench = _bench({}, n=20)
    cfg = _settings()["trend_suspension"]["circuit_breaker"]
    assert CB.detect(bench, cfg) == []
    assert CB.suspension_dates(bench, cfg) == {}
    assert CB.mask(pd.Series(pd.bdate_range("2025-03-01", periods=20)), bench, cfg) is None


def test_window_is_halt_day_plus_one_trading_day_skipping_weekend():
    # Fri 2025-04-11 halt -> window also covers Mon 2025-04-14 (not Sat/Sun).
    bench = pd.DataFrame(
        {
            "date": pd.bdate_range("2025-04-01", periods=15),
            "open": np.full(15, 100.0),
            "high": np.full(15, 101.0),
            "low": np.full(15, 100.0),
            "close": np.full(15, 100.0),
        }
    )
    i = list(bench["date"]).index(pd.Timestamp("2025-04-11"))
    bench.loc[i, "low"] = 100.0 * (1 - 0.072)
    cfg = _settings()["trend_suspension"]["circuit_breaker"]
    days = CB.suspension_dates(bench, cfg)
    assert set(days) == {"2025-04-11", "2025-04-14"}
    assert days["2025-04-14"]["relation"] == "day_after"
    assert CB.info("2025-04-14", bench, cfg)["type"] == "circuit_breaker"
    assert CB.info("2025-04-12", bench, cfg) is None  # Saturday


def test_days_after_zero_means_only_the_halt_day():
    cfg = {**_settings()["trend_suspension"]["circuit_breaker"], "days_after": 0}
    bench = _bench({5: -0.08})
    days = CB.suspension_dates(bench, cfg)
    assert len(days) == 1
    assert next(iter(days.values()))["relation"] == "circuit_breaker_day"


# --------------------------------------------------------------------------- #
# 2. unified mask (earnings + circuit breaker)
# --------------------------------------------------------------------------- #
def test_mask_merges_earnings_and_circuit_breaker(monkeypatch, tmp_path):
    bench = _bench({5: -0.075})
    cb_date = str(bench["date"].iloc[5].date())
    cb_after = str(bench["date"].iloc[6].date())
    cal = tmp_path / "earnings.json"
    report = str(bench["date"].iloc[10].date())
    cal.write_text(json.dumps({"earnings": {"RIOT": [{"date": report, "time": "", "fiscal": None}]}}), encoding="utf-8")
    monkeypatch.setattr(E, "CALENDAR_PATH", cal)

    dates = bench["date"].copy()
    # Inject the bench so the circuit-breaker side is deterministic.
    m = suspension.mask(dates, "RIOT", _settings(), bench)
    got = {str(d.date()) for d, v in zip(dates, m) if v}
    assert cb_date in got and cb_after in got
    # report day and its trading-day neighbours
    assert report in got
    assert str(bench["date"].iloc[9].date()) in got
    assert str(bench["date"].iloc[11].date()) in got


def test_circuit_breaker_window_is_market_wide(monkeypatch):
    bench = _bench({5: -0.075})
    m1 = suspension.mask(bench["date"], "RIOT", _settings(), bench)
    m2 = suspension.mask(bench["date"], "AAPL", _settings(), bench)
    assert np.array_equal(m1, m2)


def test_info_prefers_circuit_breaker_over_earnings(monkeypatch, tmp_path):
    bench = _bench({5: -0.075})
    day = str(bench["date"].iloc[5].date())
    cal = tmp_path / "earnings.json"
    cal.write_text(json.dumps({"earnings": {"RIOT": [{"date": day, "time": "", "fiscal": None}]}}), encoding="utf-8")
    monkeypatch.setattr(E, "CALENDAR_PATH", cal)
    hit = suspension.info("RIOT", day, _settings(), bench)
    assert hit["type"] == "circuit_breaker"
    assert hit["level"] == 1


def test_disabled_has_no_windows(monkeypatch):
    bench = _bench({5: -0.075})
    off = _settings(enabled=False)
    assert suspension.mask(bench["date"], "RIOT", off, bench) is None
    assert suspension.info("RIOT", str(bench["date"].iloc[5].date()), off, bench) is None


# --------------------------------------------------------------------------- #
# 3. live signal: terminate inside, restart after
# --------------------------------------------------------------------------- #
def _constant_signal(monkeypatch, direction: float = 1.0, from_i: int = -6):
    """A strategy that holds a stance for the last 6 bars (no natural flip)."""
    def fake(strategy_id, params, feats):
        s = np.zeros(len(feats))
        s[from_i:] = direction
        return pd.Series(s)
    monkeypatch.setattr(signals.strategies, "signal_for", fake)


def _entry() -> dict:
    return {
        "strategy": "faketest",
        "params": {},
        "status": "active",
        "oos": {"precision": 0.7, "n": 12, "wilson_lb": 0.5, "avg_days_to_target": 10},
        "lift": 1.5,
    }


def _patch_suspension(monkeypatch, mask_arr, hit=None):
    monkeypatch.setattr(suspension, "mask", lambda dates, symbol, settings=None, bench=None: mask_arr)
    monkeypatch.setattr(suspension, "info", lambda symbol, day, settings=None, bench=None: hit)
    # suspension.note is left real so the human-readable reason is exercised.


def test_window_forces_flat_and_drops_trend_fields(monkeypatch):
    """Last bar INSIDE the window: stance flat, no trend_start, no new signal."""
    n = 300
    df = _frame(n)
    _constant_signal(monkeypatch)
    mask = np.zeros(n, dtype=bool)
    mask[-3:] = True  # today is inside the window
    _patch_suspension(monkeypatch, mask, {"type": "earnings", "relation": "earnings_day", "earnings_date": "2022-07-25"})
    day = df["date"].iloc[-1].date()
    a = signals.evaluate_entry("AA", _entry(), df, 100.0, 0.0, day=day)
    assert a["direction"] == 0
    assert a["stance"] == "flat"
    assert a["is_new"] is False
    assert a["trend_start"] is None
    assert a["trend_start_price"] is None
    assert a["suspension"]["type"] == "earnings"


def test_first_bar_after_window_restarts_a_fresh_trend(monkeypatch):
    """The trend ENDS before the window and RESTARTS after it, re-anchored."""
    n = 300
    df = _frame(n)
    # Give each bar a distinct close so we can prove the anchor moved.
    df["close"] = np.arange(100.0, 100.0 + n)
    df["adj_close"] = df["close"]
    _constant_signal(monkeypatch, from_i=-6)
    mask = np.zeros(n, dtype=bool)
    mask[-3:-1] = True  # window = bars -3, -2; bar -1 is the restart
    _patch_suspension(monkeypatch, mask, None)
    day = df["date"].iloc[-1].date()
    a = signals.evaluate_entry("AA", _entry(), df, float(df["close"].iloc[-1]), 0.0, day=day)

    assert a["direction"] == 1
    assert a["is_new"] is True                      # prev bar was flat -> transition
    assert a["trend_start"] == str(day)             # re-dated to the restart bar
    assert a["trend_days"] == 0                    # fresh run, not a resumed one
    assert a["trend_start_price"] == round(float(df["close"].iloc[-1]), 4)
    # Target is anchored at the RESTART price, not the pre-window origin.
    assert a["trend_target_price"] == round(float(df["close"].iloc[-1]) * 1.15, 4)


def test_circuit_breaker_window_also_terminates_trend(monkeypatch):
    n = 300
    df = _frame(n)
    _constant_signal(monkeypatch, direction=-1.0)
    mask = np.zeros(n, dtype=bool)
    mask[-3:] = True
    hit = {
        "type": "circuit_breaker",
        "date": "2025-04-10",
        "level": 1,
        "drop_pct": -0.0716,
        "relation": "circuit_breaker_day",
    }
    _patch_suspension(monkeypatch, mask, hit)
    a = signals.evaluate_entry("RIOT", _entry(), df, 100.0, 0.0, day=df["date"].iloc[-1].date())
    assert a["direction"] == 0
    assert a["blackout"] is None                    # CB, not earnings
    assert a["suspension"]["type"] == "circuit_breaker"
    assert "circuit breaker" in (a["note"] or "")


def test_restart_only_when_strategy_is_still_directional(monkeypatch):
    """A flat strategy after the window must NOT invent a trend."""
    n = 300
    df = _frame(n)
    _constant_signal(monkeypatch, direction=0.0)
    mask = np.zeros(n, dtype=bool)
    mask[-3:-1] = True
    _patch_suspension(monkeypatch, mask, None)
    a = signals.evaluate_entry("AA", _entry(), df, 100.0, 0.0, day=df["date"].iloc[-1].date())
    assert a["direction"] == 0
    assert a["is_new"] is False


# --------------------------------------------------------------------------- #
# 4. research mirror: forward paths cannot cross a window
# --------------------------------------------------------------------------- #
def test_forward_labels_truncate_at_first_suspended_bar():
    px = pd.Series(np.full(20, 100.0))
    px.iloc[15:] = 120.0  # +20% available only AFTER the window
    blocked = np.zeros(20, dtype=bool)
    blocked[10] = True
    plain = labeling.forward_labels(px, horizon=12, threshold=0.15, mode="first_touch")
    masked = labeling.forward_labels(px, horizon=12, threshold=0.15, mode="first_touch", blocked=blocked)
    assert plain["label"].iloc[5] == 1.0          # borrows the post-window jump
    assert masked["label"].iloc[5] == 0.0         # trend closed before it -> miss
    assert np.isnan(masked["label"].iloc[9])      # window starts tomorrow -> no evidence
    assert masked["fwd_end"].iloc[5] == 0.0       # exit at the last pre-window bar


def test_hit_before_window_still_counts():
    px = pd.Series(np.full(20, 100.0))
    px.iloc[6] = 116.0
    blocked = np.zeros(20, dtype=bool)
    blocked[10] = True
    lab = labeling.forward_labels(px, horizon=12, threshold=0.15, mode="first_touch", blocked=blocked)
    assert lab["label"].iloc[5] == 1.0
    assert lab["days_to_target"].iloc[5] == 1.0


def test_days_to_move_truncates_at_window():
    px = pd.Series(np.full(20, 100.0))
    px.iloc[15:] = 112.0
    blocked = np.zeros(20, dtype=bool)
    blocked[10] = True
    up, dn = labeling.days_to_move(px, threshold=0.11, horizon=12, blocked=blocked)
    assert np.isnan(up[5])                        # +11% only after the window
    plain_up, _ = labeling.days_to_move(px, threshold=0.11, horizon=12)
    assert plain_up[5] == 10.0


def test_no_mask_preserves_legacy_labels():
    px = pd.Series(np.full(20, 100.0))
    px.iloc[15:] = 120.0
    a = labeling.forward_labels(px, horizon=12, threshold=0.15)
    b = labeling.forward_labels(px, horizon=12, threshold=0.15, blocked=None)
    pd.testing.assert_frame_equal(a, b)


def test_research_aware_switch_is_backward_compatible():
    assert suspension.research_aware(_settings()) is True
    assert suspension.research_aware({"trend_suspension": {"research_aware": False}}) is False
    # legacy key still honoured
    assert suspension.research_aware({"earnings_blackout": {"research_aware": True}}) is True
    assert suspension.research_aware({}) is False


def test_configurable_window_widens_earnings_blackout_dates(monkeypatch, tmp_path):
    cal = tmp_path / "earnings.json"
    cal.write_text(json.dumps({"earnings": {"AA": [{"date": "2026-11-16", "time": "", "fiscal": None}]}}), encoding="utf-8")
    monkeypatch.setattr(E, "CALENDAR_PATH", cal)
    base = E.blackout_dates("AA")
    wide = E.blackout_dates("AA", days_before=2, days_after=2)
    assert base == {"2026-11-13", "2026-11-16", "2026-11-17"}
    assert len(wide) == 5
    assert "2026-11-12" in wide and "2026-11-18" in wide
    assert E.blackout_info("AA", "2026-11-12", days_before=2)["relation"] == "day_before"
