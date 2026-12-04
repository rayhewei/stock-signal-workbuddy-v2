"""The replay job that recovers guard-skipped post-close sessions.

Everything network-facing is replaced: signals.run is mocked, markers and
artifacts live in a temp dir. The point of these tests is the decision logic -
when to replay, when to trust an existing artifact, and when to do nothing.
"""
from __future__ import annotations

import datetime as dt
import json

import pytest

from stocklab import catchup, store, timeguard


def _et(y: int, m: int, d: int, hh: int, mm: int) -> dt.datetime:
    return dt.datetime(y, m, d, hh, mm, tzinfo=timeguard.ET)


@pytest.fixture
def wired(tmp_path, monkeypatch):
    state = {"markers": {}, "runs": []}
    monkeypatch.setattr(catchup.paths, "SIGNAL_DIR", tmp_path)
    monkeypatch.setattr(
        catchup.store,
        "has_session_run",
        lambda day, session: (day, session) in state["markers"],
    )

    def mark(day, session, result, note=None):
        state["markers"][(day, session)] = {"result": result, "note": note}

    monkeypatch.setattr(catchup.store, "mark_session_run", mark)

    def fake_run(session, settings, refresh=True, dry_run=False, day=None, catch_up=False):
        state["runs"].append(
            {"session": session, "day": day, "catch_up": catch_up, "dry_run": dry_run}
        )
        (tmp_path / f"{day.isoformat()}.json").write_text(
            json.dumps(
                {"session": session, "trading_day_et": day.isoformat(), "catch_up": catch_up}
            ),
            encoding="utf-8",
        )
        return {"tracked": 41, "new_signals": 0, "slack": {"ok": True}}

    monkeypatch.setattr(catchup.signals, "run", fake_run)
    return state, tmp_path


def test_marker_present_is_a_no_op(wired):
    state, _ = wired
    state["markers"][("2026-12-04", "postclose")] = {"note": None}
    out = catchup.run(now=_et(2026, 12, 4, 19, 47))
    assert out["replayed"] == []
    assert out["skipped"] == [{"day": "2026-12-04", "reason": "marker_present"}]
    assert state["runs"] == []


def test_artifact_without_marker_backfills_without_replay(wired):
    state, tmp = wired
    (tmp / "2026-12-04.json").write_text(
        json.dumps({"session": "postclose", "trading_day_et": "2026-12-04"}),
        encoding="utf-8",
    )
    out = catchup.run(now=_et(2026, 12, 4, 19, 47))
    assert out["backfilled"] == ["2026-12-04"]
    assert out["replayed"] == []
    assert state["runs"] == []
    assert state["markers"][("2026-12-04", "postclose")]["note"] == "backfilled_from_artifact"


def test_preclose_only_artifact_does_not_count_as_coverage(wired):
    """A preclose artifact is not proof the settled postclose run happened."""
    state, tmp = wired
    (tmp / "2026-12-04.json").write_text(
        json.dumps({"session": "preclose", "trading_day_et": "2026-12-04"}),
        encoding="utf-8",
    )
    out = catchup.run(now=_et(2026, 12, 4, 19, 47))
    assert len(out["replayed"]) == 1
    assert state["runs"][0]["catch_up"] is True


def test_missing_session_is_replayed_once_then_idempotent(wired):
    state, _ = wired
    now = _et(2026, 12, 4, 19, 47)
    out = catchup.run(now=now)
    assert len(out["replayed"]) == 1
    assert out["replayed"][0]["day"] == "2026-12-04"
    assert state["runs"] == [
        {"session": "postclose", "day": dt.date(2026, 12, 4), "catch_up": True, "dry_run": False}
    ]
    assert state["markers"][("2026-12-04", "postclose")]["note"] == "catch_up"

    again = catchup.run(now=now)
    assert again["replayed"] == []
    assert len(state["runs"]) == 1  # no duplicate DM


def test_dry_run_writes_nothing(wired):
    state, tmp = wired
    out = catchup.run(now=_et(2026, 12, 4, 19, 47), dry_run=True)
    assert out["replayed"] == [{"day": "2026-12-04", "dry_run": True}]
    assert state["runs"] == []
    assert state["markers"] == {}
    assert list(tmp.glob("*.json")) == []


def test_not_due_yet_is_skipped(wired, monkeypatch):
    state, _ = wired
    monkeypatch.setattr(timeguard, "session_lower_bound", lambda session: dt.time(23, 59))
    out = catchup.run(now=_et(2026, 12, 4, 19, 47))
    assert out["replayed"] == []
    assert out["skipped"][0]["reason"] == "not_due_yet"


def test_days_lookback_walks_real_trading_days_and_is_capped(wired):
    _, _ = wired
    out = catchup.run(now=_et(2026, 12, 7, 19, 47), days=3, dry_run=True)
    # Mon 12-07 back over the weekend -> Fri 12-04, Thu 12-03.
    assert out["days_checked"] == ["2026-12-03", "2026-12-04", "2026-12-07"]
    capped = catchup.run(now=_et(2026, 12, 7, 19, 47), days=99, dry_run=True)
    assert capped["days_requested"] == catchup.MAX_REPLAY_DAYS
    assert len(capped["days_checked"]) == catchup.MAX_REPLAY_DAYS


def test_too_stale_session_is_not_replayed(wired, monkeypatch):
    state, _ = wired
    monkeypatch.setattr(
        catchup, "_recent_closed_days", lambda now, days: [dt.date(2026, 11, 20)]
    )
    out = catchup.run(now=_et(2026, 12, 4, 19, 47))
    assert out["replayed"] == []
    assert out["skipped"][0]["reason"].startswith("too_stale_")
    assert state["runs"] == []


def test_empty_registry_stays_retryable(wired, monkeypatch):
    state, _ = wired
    monkeypatch.setattr(
        catchup.signals, "run", lambda *a, **k: {"reason": "empty_registry"}
    )
    out = catchup.run(now=_et(2026, 12, 4, 19, 47))
    assert out["skipped"] == [{"day": "2026-12-04", "reason": "empty_registry"}]
    assert state["markers"] == {}


def test_marker_note_is_persisted(tmp_path, monkeypatch):
    monkeypatch.setattr(store.paths, "RUN_DIR", tmp_path)
    store.mark_session_run(
        "2026-12-04", "postclose", {"tracked": 41}, note="catch_up"
    )
    obj = json.loads((tmp_path / "2026-12-04_postclose.json").read_text(encoding="utf-8"))
    assert obj["note"] == "catch_up"
    assert store.has_session_run("2026-12-04", "postclose")


def test_replayed_artifact_is_flagged_but_normal_one_is_unchanged(monkeypatch):
    """The audit flag must land in the committed payload, not just the marker."""
    import pandas as pd

    from stocklab import discovery, earnings, signals

    captured: dict = {}
    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(["2026-12-02", "2026-12-03"]),
            "open": [10.0, 10.2],
            "high": [10.4, 10.5],
            "low": [9.8, 10.0],
            "close": [10.0, 10.2],
            "volume": [1000, 1100],
            "adj_close": [10.0, 10.2],
        }
    )
    monkeypatch.setattr(signals.store, "write_signals", lambda day, p: captured.update(day=day, payload=p))
    monkeypatch.setattr(signals.store, "read_registry", lambda: {"version": 1, "symbols": {"AAA": {"status": "active"}}})
    monkeypatch.setattr(signals.store, "read_daily", lambda sym: frame.copy())
    monkeypatch.setattr(signals.store, "read_quote", lambda sym: None)
    monkeypatch.setattr(signals.store, "log_line", lambda msg: None)
    monkeypatch.setattr(signals, "_fetch_quote_safe", lambda sym: (sym, None, "ok"))
    monkeypatch.setattr(signals.sources, "fetch_today_bar", lambda sym, day: None)
    monkeypatch.setattr(signals, "evaluate_entry", lambda *a, **k: None)
    monkeypatch.setattr(discovery, "shadow_scan", lambda day: {"scanned": 0})
    monkeypatch.setattr(earnings, "calendar_meta", lambda: {"status": "ok"})

    day = dt.date(2026, 12, 4)
    normal = signals.run("postclose", {"_": 1}, dry_run=True, day=day)
    assert "catch_up" not in normal
    replay = signals.run("postclose", {"_": 1}, dry_run=True, day=day, catch_up=True)
    assert replay["catch_up"] is True
    assert captured["payload"]["catch_up"] is True
    assert captured["day"] == "2026-12-04"
