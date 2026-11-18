"""Trading-calendar arithmetic and the Slack trend line built on top of it."""
from __future__ import annotations

import datetime as dt

from stocklab import slack, timeguard, tradingcal

D = dt.date


# --------------------------------------------------------------------------- #
# calendar
# --------------------------------------------------------------------------- #
def test_weekends_are_not_trading_days():
    assert not timeguard.is_trading_day(D(2026, 11, 21))  # Saturday
    assert not timeguard.is_trading_day(D(2026, 11, 22))  # Sunday
    assert timeguard.is_trading_day(D(2026, 11, 20))      # Friday


def test_thanksgiving_and_good_friday_are_closed():
    hol = timeguard.market_holidays(2026)
    assert D(2026, 11, 26) in hol       # 4th Thursday of November
    assert D(2026, 4, 3) in hol         # Good Friday before Easter (Apr 5)
    assert D(2026, 1, 19) in hol        # MLK, 3rd Monday of January
    assert D(2026, 9, 7) in hol         # Labor Day, 1st Monday of September


def test_saturday_holidays_roll_to_friday_except_new_year():
    # July 4 2026 is a Saturday -> the exchange closes Friday July 3.
    assert D(2026, 7, 3) in timeguard.market_holidays(2026)
    # Jan 1 2028 is a Saturday -> NYSE stays open on the preceding Friday.
    assert D(2027, 12, 31) not in timeguard.market_holidays(2028)
    assert D(2028, 1, 3) not in timeguard.market_holidays(2028)


def test_juneteenth_only_from_2022():
    assert D(2021, 6, 18) not in timeguard.market_holidays(2021)
    assert D(2026, 6, 19) in timeguard.market_holidays(2026)


def test_shift_uses_real_bars_when_they_cover_the_target():
    known = [D(2026, 11, 9), D(2026, 11, 10), D(2026, 11, 11), D(2026, 11, 12), D(2026, 11, 13)]
    assert tradingcal.shift(D(2026, 11, 13), 0, known) == D(2026, 11, 13)
    assert tradingcal.shift(D(2026, 11, 13), -2, known) == D(2026, 11, 11)
    # Landing outside the known window falls back to projection, not an error.
    assert tradingcal.shift(D(2026, 11, 13), 1, known) == D(2026, 11, 16)


def test_shift_projects_across_weekends_and_holidays():
    assert tradingcal.shift(D(2026, 11, 20), 1) == D(2026, 11, 23)   # Fri -> Mon
    # Wed before Thanksgiving: Thursday is closed, so +1 is Friday the 27th.
    assert tradingcal.shift(D(2026, 11, 25), 1) == D(2026, 11, 27)
    assert tradingcal.shift(D(2026, 11, 25), 2) == D(2026, 11, 30)


def test_shift_accepts_timestamps_from_a_bar_series():
    import pandas as pd

    known = [pd.Timestamp("2026-11-09"), pd.Timestamp("2026-11-10"), pd.Timestamp("2026-11-11")]
    assert tradingcal.shift(D(2026, 11, 10), 1, known) == D(2026, 11, 11)


# --------------------------------------------------------------------------- #
# slack trend line
# --------------------------------------------------------------------------- #
def _alert(**over):
    base = {
        "symbol": "AAOI",
        "direction": 1,
        "is_new": True,
        "trend_start": "2026-11-10",
        "trend_days": 6,
        "trend_start_price": 26.1,
        "trend_move_pct": 0.088,
        "price": 28.4,
        "change_pct": 0.021,
        "target_price": 32.66,
        "target_pct": 0.15,
        "stop_price": 26.9,
        "atr_pct": 0.052,
        "strategy": "donchian_breakout",
        "oos_precision": 0.739,
        "oos_n": 23,
        "oos_hits": 17,
        "wilson_lb": 0.508,
        "lift": 1.42,
        "roc21": 0.123,
        "expected_days": 6,
        "expected_end": "2026-11-18",
        "success_rate": 0.739,
        "success_rate_source": "oos",
        "category": None,
    }
    base.update(over)
    return base


def test_trend_line_carries_all_six_facts():
    line = slack._trend_line(_alert())
    assert "start *2026-11-10*" in line
    assert "est. end *2026-11-18*" in line
    assert "6 trading days" in line
    assert "73.9%" in line
    assert "17/23 OOS" in line


def test_trend_line_reports_progress_and_overrun():
    assert "started today" in slack._trend_line(_alert(trend_days=0))
    assert "day 3 of 6" in slack._trend_line(_alert(trend_days=3))
    overdue = slack._trend_line(_alert(trend_days=9))
    assert "day 9" in overdue and "3d past estimate" in overdue


def test_passed_expected_end_is_labelled():
    assert "(passed)" not in slack._trend_line(_alert())
    assert "(passed)" in slack._trend_line(_alert(expected_end_passed=True, trend_days=22))


def test_trend_line_prefers_the_category_rate():
    a = _alert(
        category="fast",
        category_success_rate=0.8125,
        category_median_days=5.0,
        category_window="\u2264 21 trading days",
        category_move=0.15,
        success_rate=0.8125,
        success_rate_source="fast",
        oos_precision=0.8125,
        expected_days=5,
        expected_end="2026-11-17",
        deadline_end="2026-12-09",
    )
    line = slack._trend_line(a)
    assert "81.2%" in line and "(FAST category)" in line
    assert "17/23 OOS" not in line
    text, blocks = slack.build_signal_message([a], "preclose", {"registry_version": 1})
    body = "\n".join(b["text"]["text"] for b in blocks if b.get("type") == "section")
    assert "AAOI" in body and "BULLISH" in body
    assert "2026-11-10" in body and "2026-11-17" in body
    assert "window closes 2026-12-09" in body
    # The rate is stated once; the OOS line contributes the sample instead.
    assert body.count("81.2%") == 1
    assert "OOS hits 17/23" in body


def test_flat_stance_has_no_trend_line():
    assert slack._trend_line(_alert(direction=0)) is None
