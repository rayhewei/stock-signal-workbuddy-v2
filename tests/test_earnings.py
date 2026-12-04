"""Earnings window + trend-suspension guarantees.

Window (operator 2026-11-13): the trading day BEFORE the report, the report day
itself, and the trading day AFTER it.

Semantics CHANGED by the operator on 2026-12-04: the window is no longer an
asymmetric "mute new announcements" gate. It is now a full trend-suspension
window (unified with market-wide circuit breakers in `suspension.py`): ALL
trend analysis stops inside it, stances are forced flat, a running trend ends
on the last bar BEFORE the window, and analysis restarts on the first bar
AFTER it as a fresh trend. The tests below keep the calendar arithmetic and
cache guarantees, and assert the new flat-in-window behaviour.

What must hold, or the gate is theatre:
1.  Trading-day math skips weekends and exchange holidays in BOTH directions.
2.  blackout_info is a pure function of the on-disk cache: window edges hit,
    neighbours miss, unknown symbols and a missing calendar are no-ops.
3.  evaluate_entry forces a FLAT stance inside the window and annotates why.
4.  shadow_scan applies the same gate so live evidence is not polluted.
5.  refresh_calendar rewrites the cache atomically-ish and never erases
    symbols excluded from a filtered refresh.
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from stocklab import discovery as D
from stocklab import earnings as E
from stocklab import indicators, signals, store


def _frame(n: int = 300, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.02, n)
    close = 100 * np.exp(np.cumsum(ret))
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2021-06-01", periods=n),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": 1e6,
            "adj_close": close,
        }
    )


def _write_cal(monkeypatch, tmp_path, entries) -> None:
    path = tmp_path / "earnings.json"
    path.write_text(json.dumps({"earnings": entries}), encoding="utf-8")
    monkeypatch.setattr(E, "CALENDAR_PATH", path)


# --------------------------------------------------------------------------- #
# 1. trading-day arithmetic
# --------------------------------------------------------------------------- #
def test_next_trading_day_skips_weekend():
    # Fri 2026-11-13 -> Mon 2026-11-16
    assert E.next_trading_day(dt.date(2026, 11, 13)) == dt.date(2026, 11, 16)


def test_prev_trading_day_skips_weekend():
    # Mon 2026-11-16 -> Fri 2026-11-13
    assert E.prev_trading_day(dt.date(2026, 11, 16)) == dt.date(2026, 11, 13)


def test_next_trading_day_skips_thanksgiving():
    # Wed 2026-11-25 -> Fri 2026-11-27 (Thu Nov 26 is the holiday)
    assert E.next_trading_day(dt.date(2026, 11, 25)) == dt.date(2026, 11, 27)
    assert E.prev_trading_day(dt.date(2026, 11, 27)) == dt.date(2026, 11, 25)


# --------------------------------------------------------------------------- #
# 2. blackout window edges
# --------------------------------------------------------------------------- #
def test_blackout_hits_window_and_misses_neighbours(monkeypatch, tmp_path):
    # Monday 2026-11-16 report: Fri 13, Mon 16, Tue 17 are blacked out.
    _write_cal(monkeypatch, tmp_path, {"AA": [{"date": "2026-11-16", "time": "after-market", "fiscal": "Q4"}]})

    assert E.blackout_info("AA", dt.date(2026, 11, 13))["relation"] == "day_before"
    assert E.blackout_info("AA", dt.date(2026, 11, 16))["relation"] == "earnings_day"
    assert E.blackout_info("AA", dt.date(2026, 11, 17))["relation"] == "day_after"
    assert E.blackout_info("AA", dt.date(2026, 11, 12)) is None
    assert E.blackout_info("AA", dt.date(2026, 11, 18)) is None


def test_blackout_after_leg_skips_holiday(monkeypatch, tmp_path):
    # Wed 2026-11-25 report: the after-leg is Fri 11-27, not Thu 11-26.
    _write_cal(monkeypatch, tmp_path, {"AA": [{"date": "2026-11-25", "time": "pre-market", "fiscal": "Q3"}]})
    assert E.blackout_info("AA", dt.date(2026, 11, 27))["relation"] == "day_after"
    assert E.blackout_info("AA", dt.date(2026, 11, 26)) is None  # holiday itself: no bar anyway


def test_blackout_unknown_symbol_and_missing_calendar(monkeypatch, tmp_path):
    _write_cal(monkeypatch, tmp_path, {"AA": [{"date": "2026-11-16", "time": "", "fiscal": None}]})
    assert E.blackout_info("ZZZZ", dt.date(2026, 11, 16)) is None
    monkeypatch.setattr(E, "CALENDAR_PATH", tmp_path / "nope.json")
    assert E.read_calendar() == {}
    assert E.blackout_info("AA", dt.date(2026, 11, 16)) is None


def test_next_earnings_strictly_after(monkeypatch, tmp_path):
    _write_cal(
        monkeypatch,
        tmp_path,
        {"AA": [{"date": "2026-11-16"}, {"date": "2026-12-10"}]},
    )
    assert E.next_earnings("AA", dt.date(2026, 11, 13)) == "2026-11-16"
    assert E.next_earnings("AA", dt.date(2026, 11, 16)) == "2026-12-10"
    assert E.next_earnings("AA", dt.date(2026, 12, 30)) is None


# --------------------------------------------------------------------------- #
# 3. live suppression in evaluate_entry
# --------------------------------------------------------------------------- #
def _flip_signal_fn(monkeypatch):
    """A fake strategy that flips to bullish on the very last bar."""
    def fake(strategy_id, params, feats):
        s = np.zeros(len(feats))
        s[-1] = 1.0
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


def test_evaluate_entry_new_signal_without_blackout(monkeypatch, tmp_path):
    _flip_signal_fn(monkeypatch)
    monkeypatch.setattr(E, "CALENDAR_PATH", tmp_path / "none.json")
    df = _frame()
    day = df["date"].iloc[-1].date()
    alert = signals.evaluate_entry("AA", _entry(), df, 100.0, 0.0, day=day)
    assert alert["is_new"] is True
    assert alert["blackout"] is None
    assert alert["direction"] == 1


def test_evaluate_entry_forces_flat_inside_suspension_window(monkeypatch, tmp_path):
    """2026-12-04 semantics: the window ENDS the trend, it does not just mute it."""
    _flip_signal_fn(monkeypatch)
    df = _frame()
    day = df["date"].iloc[-1].date()
    # Earnings tomorrow: today is the day before the report, i.e. the first
    # bar of the suspension window.
    _write_cal(monkeypatch, tmp_path, {"AA": [{"date": E.next_trading_day(day).isoformat(), "time": "after-market", "fiscal": "Q4"}]})
    alert = signals.evaluate_entry("AA", _entry(), df, 100.0, 0.0, day=day)
    assert alert["is_new"] is False
    assert alert["blackout"]["relation"] == "day_before"
    assert "trend suspended" in (alert["note"] or "")
    assert alert["suspension"]["type"] == "earnings"
    # The stance is forced FLAT: all trend analysis stops inside the window.
    assert alert["direction"] == 0
    assert alert["stance"] == "flat"
    assert alert["trend_start"] is None
    assert alert["next_earnings"] == E.next_trading_day(day).isoformat()


def test_evaluate_entry_without_day_still_alerts(monkeypatch, tmp_path):
    """Old call sites that pass no day keep legacy behaviour (no gating)."""
    _flip_signal_fn(monkeypatch)
    _write_cal(monkeypatch, tmp_path, {"AA": [{"date": "2026-11-16"}]})
    df = _frame()
    alert = signals.evaluate_entry("AA", _entry(), df, 100.0, 0.0)
    assert alert["is_new"] is True
    assert alert["next_earnings"] is None


# --------------------------------------------------------------------------- #
# 4. shadow evidence is not polluted by earnings bars
# --------------------------------------------------------------------------- #
class _FakeRule:
    def __init__(self, flip: bool):
        self._flip = flip

    def signal(self, feats):
        s = np.zeros(len(feats))
        if self._flip:
            s[-1] = 1.0
        return pd.Series(s)

    @classmethod
    def from_dict(cls, doc):
        return cls(flip=doc.get("flip", True))


def _shadow_doc() -> dict:
    return {
        "rules": {
            "r1": {
                "status": "shadow",
                "symbol": "AA",
                "rule_id": "disc_x",
                "rule": {"flip": True},
            }
        }
    }


def _prep_shadow(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "read_shadow", lambda: _shadow_doc())
    monkeypatch.setattr(D, "SHADOW_LOG", tmp_path / "shadow.jsonl")
    monkeypatch.setattr(D, "Rule", _FakeRule)
    monkeypatch.setattr(store, "read_daily", lambda sym: _frame())
    monkeypatch.setattr(store, "log_line", lambda line: None)


def test_shadow_scan_records_when_clear(monkeypatch, tmp_path):
    _prep_shadow(monkeypatch, tmp_path)
    monkeypatch.setattr(E, "blackout_info", lambda sym, day: None)
    out = D.shadow_scan("2021-07-01")
    assert out["new_signals"] == 1
    assert out["blackout_skipped"] == 0
    lines = (tmp_path / "shadow.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1


def test_shadow_scan_withholds_in_blackout(monkeypatch, tmp_path):
    _prep_shadow(monkeypatch, tmp_path)
    monkeypatch.setattr(E, "blackout_info", lambda sym, day: {"earnings_date": "2021-07-01", "relation": "earnings_day"})
    out = D.shadow_scan("2021-07-01")
    assert out["new_signals"] == 0
    assert out["blackout_skipped"] == 1
    assert not (tmp_path / "shadow.jsonl").exists()


# --------------------------------------------------------------------------- #
# 5. calendar refresh writes the cache, filters safely, fails open
# --------------------------------------------------------------------------- #
def _prep_refresh(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "CALENDAR_PATH", tmp_path / "earnings.json")
    monkeypatch.setattr(E, "CALENDAR_DIR", tmp_path)


def test_refresh_calendar_filters_and_preserves_other_symbols(monkeypatch, tmp_path):
    _prep_refresh(monkeypatch, tmp_path)
    # An older cache already knows about ZZZ; a filtered refresh for AA only.
    E.CALENDAR_PATH.write_text(json.dumps({"earnings": {"ZZZ": [{"date": "2026-12-01", "time": "", "fiscal": None}]}}), encoding="utf-8")

    def fake_fetch(day):
        # Contract of _fetch_day: rows come back ALREADY parsed (time- prefix stripped).
        return [] if day.isoformat() != "2026-11-16" else [
            {"symbol": "AA", "time": "pre-market", "fiscal": "Q4"},
            {"symbol": "MSFT", "time": "after-market", "fiscal": "Q1"},
        ]

    monkeypatch.setattr(E, "_fetch_day", fake_fetch)
    out = E.refresh_calendar(["AA"], today=dt.date(2026, 11, 13))
    assert out["status"] == "ok"
    cal = E.read_calendar()
    assert cal["AA"] == [{"date": "2026-11-16", "time": "pre-market", "fiscal": "Q4"}]
    assert "MSFT" not in cal  # filter respected
    assert cal["ZZZ"] == [{"date": "2026-12-01", "time": "", "fiscal": None}]  # carried over


def test_refresh_calendar_all_days_failed_keeps_old_cache(monkeypatch, tmp_path):
    _prep_refresh(monkeypatch, tmp_path)
    E.CALENDAR_PATH.write_text(json.dumps({"earnings": {"AA": [{"date": "2026-11-16", "time": "", "fiscal": None}]}}), encoding="utf-8")

    def boom(day):
        raise RuntimeError("network down")

    monkeypatch.setattr(E, "_fetch_day", boom)
    out = E.refresh_calendar(["AA"], today=dt.date(2026, 11, 13))
    assert out["status"] == "failed_all_days"
    assert E.read_calendar()["AA"][0]["date"] == "2026-11-16"  # cache untouched


# --------------------------------------------------------------------------- #
# 6. research mirror: blocked events are not evidence
# --------------------------------------------------------------------------- #
def test_score_events_drops_blocked_triggers():
    from stocklab import backtest

    labels = np.array([1.0, 1.0, 1.0, 1.0])
    idx = np.array([0, 1, 2, 3])
    dirs = np.array([1.0, 1.0, 1.0, 1.0])
    z = np.zeros(4)
    blocked = np.array([False, True, False, False])

    plain = backtest.score_events(idx, dirs, labels, z, z, z, z)
    masked = backtest.score_events(idx, dirs, labels, z, z, z, z, blocked=blocked)
    assert plain["n"] == 4
    assert masked["n"] == 3  # the blocked trigger is neither a hit nor a sample


def test_walk_forward_never_scores_blocked_events():
    from stocklab import backtest

    n = 420
    sig = np.zeros(n)
    sig[100::40] = 1.0  # one-bar stances at 100, 140, 180, ... (each a transition)
    labels = np.ones(n)
    fwd = np.zeros(n)
    bundles = {"fam": {"p": {"params": {}, "signal": sig}}}
    blocked = np.zeros(n, dtype=bool)
    blocked[300] = True  # inside the second test fold's window [280, 350)

    plain = backtest.walk_forward_select(bundles, labels, fwd, fwd, fwd, fwd, min_train=120, min_train_events=1)
    masked = backtest.walk_forward_select(
        bundles, labels, fwd, fwd, fwd, fwd, min_train=120, min_train_events=1, blocked=blocked
    )
    assert plain["fam"].oos["n"] > 0
    # The blocked trigger disappears from the out-of-sample count, exactly once.
    assert masked["fam"].oos["n"] == plain["fam"].oos["n"] - 1


def test_blackout_mask_maps_the_window(monkeypatch, tmp_path):
    path = tmp_path / "earnings_history.json"
    path.write_text(
        json.dumps({"scanned_days": ["2021-07-01"], "days_failed": [],
                    "earnings": {"AA": [{"date": "2021-07-02", "time": "", "fiscal": None}]}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(E, "HISTORY_PATH", path)
    monkeypatch.setattr(E, "CALENDAR_PATH", tmp_path / "none.json")

    dates = pd.Series(pd.bdate_range("2021-06-28", periods=7))  # Mon 6/28 .. Tue 7/6
    mask = E.blackout_mask(dates, "AA")
    got = [d.date().isoformat() for d, m in zip(dates, mask) if m]
    # Fri 7/2 report -> Thu 7/1, Fri 7/2, and Tue 7/6: Mon 7/5 is the observed
    # Independence Day holiday, so the after-leg skips it.
    assert got == ["2021-07-01", "2021-07-02", "2021-07-06"], got


def test_blackout_mask_none_without_calendar(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "HISTORY_PATH", tmp_path / "none1.json")
    monkeypatch.setattr(E, "CALENDAR_PATH", tmp_path / "none2.json")
    assert E.blackout_mask(pd.Series(pd.bdate_range("2021-06-28", periods=5)), "ZZZ") is None


def test_research_aware_defaults_off():
    assert E.research_aware({}) is False
    assert E.research_aware({"earnings_blackout": {"research_aware": True}}) is True


def test_refresh_history_resumes_without_refetching(monkeypatch, tmp_path):
    monkeypatch.setattr(E, "HISTORY_PATH", tmp_path / "hist.json")
    monkeypatch.setattr(E, "CALENDAR_DIR", tmp_path)
    calls: list[str] = []

    def fake_fetch(day):
        calls.append(day.isoformat())
        return [{"symbol": "AA", "time": "", "fiscal": None}] if day.weekday() == 2 else []

    monkeypatch.setattr(E, "_fetch_day", fake_fetch)
    out1 = E.refresh_history(["AA"], start="2021-07-01", end="2021-07-09", today=dt.date(2021, 7, 9))
    # Thu 7/1, Fri 7/2, Tue 7/6..Fri 7/9 = 6 trading days: Mon 7/5 is the
    # observed Independence Day holiday.
    assert out1["days_new"] == 6
    first_round = len(calls)

    out2 = E.refresh_history(["AA"], start="2021-07-01", end="2021-07-09", today=dt.date(2021, 7, 9))
    assert out2["days_new"] == 0
    assert len(calls) == first_round  # resume fetched nothing again
    assert E.read_history()["AA"][0]["date"] == "2021-07-07"  # only the Wednesday
