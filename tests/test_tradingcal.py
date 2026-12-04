"""Trading-calendar arithmetic, the Slack trend line and scheduling guards."""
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
        "trend_target_price": 30.015,
        "trend_target_pct": 0.15,
        "category_move": None,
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


def test_trend_line_carries_all_facts_including_target():
    line = slack._trend_line(_alert())
    assert "start *2026-11-10*" in line
    assert "est. end *2026-11-18*" in line
    assert "6 trading days" in line
    assert "73.9%" in line
    assert "17/23 OOS" in line
    assert "target *$30.02*" in line
    assert "+15% from start" in line


def test_trend_line_derives_target_for_older_artifacts():
    # Artifacts written before the field existed only carry the start price.
    line = slack._trend_line(_alert(trend_target_price=None, trend_target_pct=None))
    assert "target *$30.02*" in line


def test_bearish_target_is_lower_and_uses_a_minus_sign():
    bear = _alert(direction=-1, stance="bearish", trend_target_price=22.185)
    line = slack._trend_line(bear)
    assert "target *$22.18*" in line
    assert "\u221215% from start" in line


def test_signal_message_labels_the_rolling_target_separately():
    _, blocks = slack.build_signal_message([_alert()], "postclose", {})
    text = "\n".join(
        b.get("text", {}).get("text", "") for b in blocks if b.get("type") == "section"
    )
    assert "target *$30.02*" in text          # fixed trend target
    assert "rolling target +15.0%" in text   # off today's price
    assert "from now" in text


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


# --------------------------------------------------------------------------- #
# scheduling guard: GitHub delays top-of-hour crons by hours, so the guard must
# attribute a run to its trading day instead of gating on a tight clock window.
# --------------------------------------------------------------------------- #
def _et(y: int, m: int, d: int, hh: int, mm: int) -> dt.datetime:
    return dt.datetime(y, m, d, hh, mm, tzinfo=timeguard.ET)


def test_trading_day_for_run_keeps_late_evening_in_its_own_session():
    # Wed 2026-11-18, 19:49 ET: the exact delay that used to be a silent no-op.
    assert timeguard.trading_day_for_run(_et(2026, 11, 18, 19, 49)) == D(2026, 11, 18)
    assert timeguard.trading_day_for_run(_et(2026, 11, 17, 22, 31)) == D(2026, 11, 17)


def test_trading_day_for_run_rolls_weekend_and_holiday_back():
    # A delayed Friday job landing after midnight Saturday ET still belongs to Friday.
    assert timeguard.trading_day_for_run(_et(2026, 11, 21, 0, 30)) == D(2026, 11, 20)
    # Thanksgiving Thursday 2026-11-26 is closed -> Wednesday the 25th.
    assert timeguard.trading_day_for_run(_et(2026, 11, 26, 20, 0)) == D(2026, 11, 25)


def test_guard_accepts_multi_hour_schedule_delay(monkeypatch):
    monkeypatch.delenv("STOCKLAB_SKIP_GUARD", raising=False)
    monkeypatch.setattr(timeguard, "now_et", lambda: _et(2026, 11, 18, 19, 49))
    ok, reason = timeguard.guard("preclose")
    assert ok and "2026-11-18" in reason
    # The old +/-30 minute window would have refused this run.
    assert not timeguard.in_window("15:00", 30, now=_et(2026, 11, 18, 19, 49))

    monkeypatch.setattr(timeguard, "now_et", lambda: _et(2026, 11, 17, 22, 31))
    ok, reason = timeguard.guard("postclose")
    assert ok and "2026-11-17" in reason


def test_guard_still_refuses_premarket_arrival(monkeypatch):
    monkeypatch.delenv("STOCKLAB_SKIP_GUARD", raising=False)
    monkeypatch.setattr(timeguard, "now_et", lambda: _et(2026, 11, 18, 8, 0))
    ok, reason = timeguard.guard("preclose")
    assert not ok and "too early" in reason


def test_guard_filters_the_off_season_dst_cron_when_github_is_on_time(monkeypatch):
    monkeypatch.delenv("STOCKLAB_SKIP_GUARD", raising=False)
    # EST: the EDT cron (19:07 UTC) lands 14:07 ET, too early for preclose.
    monkeypatch.setattr(timeguard, "now_et", lambda: _et(2026, 11, 18, 14, 7))
    ok, reason = timeguard.guard("preclose")
    assert not ok and "too early" in reason
    # The EST cron (20:17 UTC) lands 15:17 ET and is allowed.
    monkeypatch.setattr(timeguard, "now_et", lambda: _et(2026, 11, 18, 15, 17))
    assert timeguard.guard("preclose")[0]
    # postclose: 16:27 ET (EDT cron in EST) is too early, 17:37 ET is fine.
    monkeypatch.setattr(timeguard, "now_et", lambda: _et(2026, 11, 18, 16, 27))
    assert not timeguard.guard("postclose")[0]
    monkeypatch.setattr(timeguard, "now_et", lambda: _et(2026, 11, 18, 17, 37))
    assert timeguard.guard("postclose")[0]


def test_guard_does_not_mistake_a_post_midnight_catchup_for_an_early_run(monkeypatch):
    monkeypatch.delenv("STOCKLAB_SKIP_GUARD", raising=False)
    # Sat 00:30 ET belongs to Friday's session; the anchor is Friday, so this
    # must not be rejected as "too early".
    monkeypatch.setattr(timeguard, "now_et", lambda: _et(2026, 11, 21, 0, 30))
    ok, reason = timeguard.guard("postclose")
    assert ok and "2026-11-20" in reason


def test_guard_bypass_is_explicit(monkeypatch):
    monkeypatch.setenv("STOCKLAB_SKIP_GUARD", "1")
    assert timeguard.bypassed()
    ok, reason = timeguard.guard("postclose")
    assert ok and "bypassed" in reason


def test_today_et_uses_the_delay_tolerant_calendar(monkeypatch):
    from stocklab import signals

    monkeypatch.setattr(timeguard, "now_et", lambda: _et(2026, 11, 18, 19, 49))
    assert signals._today_et() == D(2026, 11, 18)


# --------------------------------------------------------------------------- #
# (trading day, session) run markers de-duplicate the two DST crons
# --------------------------------------------------------------------------- #
def _isolate_signal_dirs(tmp_path, monkeypatch):
    from stocklab import evolution, paths

    sig = tmp_path / "signals"
    monkeypatch.setattr(paths, "SIGNAL_DIR", sig)
    monkeypatch.setattr(paths, "RUN_DIR", sig / "_runs")
    monkeypatch.setattr(evolution, "SIGNAL_DIR", sig)
    return sig


def test_run_marker_is_per_day_and_per_session(tmp_path, monkeypatch):
    from stocklab import evolution, store

    _isolate_signal_dirs(tmp_path, monkeypatch)
    assert not store.has_session_run("2026-11-18", "preclose")
    store.mark_session_run(
        "2026-11-18", "preclose",
        {"tracked": 30, "new_signals": 1, "slack": {"ok": True}},
    )
    assert store.has_session_run("2026-11-18", "preclose")
    assert not store.has_session_run("2026-11-18", "postclose")
    assert not store.has_session_run("2026-11-19", "preclose")
    # Markers live in a subdirectory and carry no `alerts`: the audit scan of
    # SIGNAL_DIR/*.json must not see them as published signal payloads.
    assert evolution._load_signal_logs() == []


def test_cli_skips_the_second_cron_but_manual_dispatch_forces_a_rerun(tmp_path, monkeypatch):
    import argparse

    from stocklab import cli, signals, store, timeguard

    _isolate_signal_dirs(tmp_path, monkeypatch)
    monkeypatch.setattr(timeguard, "now_et", lambda: _et(2026, 11, 18, 19, 49))
    monkeypatch.delenv("STOCKLAB_SKIP_GUARD", raising=False)
    calls: list[tuple] = []

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))
        return {"tracked": 30, "new_signals": 1, "alerts": [], "slack": {"ok": True}}

    monkeypatch.setattr(signals, "run", fake_run)
    args = argparse.Namespace(session="preclose", guard=True, dry_run=False, no_refresh=True)

    first = cli.cmd_signal(args)
    assert len(calls) == 1 and calls[0][1]["day"] == D(2026, 11, 18)
    assert first["tracked"] == 30
    assert store.has_session_run("2026-11-18", "preclose")

    second = cli.cmd_signal(args)
    assert second.get("skipped") and "already ran" in second["reason"]
    assert len(calls) == 1  # no second Slack DM

    monkeypatch.setenv("STOCKLAB_SKIP_GUARD", "1")
    third = cli.cmd_signal(args)
    assert len(calls) == 2 and not third.get("skipped")


# --------------------------------------------------------------------------- #
# replay attribution: which session is already over and recoverable
# --------------------------------------------------------------------------- #
def test_last_closed_trading_day_rolls_premarket_back():
    # Fri 12-04 07:32 ET: today has not traded yet, so the replayable session
    # is Thursday's - not a Friday session that has not happened.
    assert timeguard.last_closed_trading_day(_et(2026, 12, 4, 7, 32)) == D(2026, 12, 3)
    # Fri 19:47 ET: today's postclose has settled.
    assert timeguard.last_closed_trading_day(_et(2026, 12, 4, 19, 47)) == D(2026, 12, 4)
    # Sat 00:30 ET -> Friday.
    assert timeguard.last_closed_trading_day(_et(2026, 12, 5, 0, 30)) == D(2026, 12, 4)


def test_last_closed_trading_day_skips_holidays():
    # Thanksgiving Thu 11-26 is closed; Fri 11-27 premarket still points at Wed.
    assert timeguard.last_closed_trading_day(_et(2026, 11, 26, 20, 0)) == D(2026, 11, 25)
    assert timeguard.last_closed_trading_day(_et(2026, 11, 27, 8, 0)) == D(2026, 11, 25)
    assert timeguard.last_closed_trading_day(_et(2026, 11, 27, 19, 47)) == D(2026, 11, 27)


def test_session_lower_bound_matches_the_guard():
    assert timeguard.session_lower_bound("preclose") == dt.time(14, 30)
    assert timeguard.session_lower_bound("postclose") == dt.time(16, 30)
    assert timeguard.session_lower_bound("unknown") == dt.time(9, 30)
