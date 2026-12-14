"""Data-readiness / idempotency gates for the volatility agent.

Incident 2026-12-11: a scheduled run whose ``sync-data`` step was skipped
scored only the ~47 whitelisted frames, sent an unmeasured MSTU call, archived
it under the *data* day (12-10) but wrote the idempotency marker under the
*calendar* day (12-11). Once the real 12-11 bar landed, the marker blocked every
later run, so ``vol/2026-12-11.json`` was never produced. These tests pin the
three invariants that prevent a repeat:

  1. a degraded pool or a stale bar -> refuse BEFORE scoring,
  2. refusal writes no archive, sends no DM and takes no marker,
  3. idempotency is keyed on the data's own ``as_of`` (marker OR archive).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json

import pandas as pd
import pytest

from stocklab import cli, paths, slack, store, timeguard, volagent


def _panel(last: str = "2026-12-11", n: int = 3) -> pd.DataFrame:
    return pd.DataFrame({
        "sym": [f"S{i}" for i in range(n)],
        "date": [last] * n,
        "y": [1.0] * n,
        "p": [0.5] * n,
    })


def _cfg(**over):
    cfg = volagent.config({"vol_agent": {}})
    cfg.update(over)
    return cfg


# --------------------------------------------------------------------------- #
# pure gate
# --------------------------------------------------------------------------- #
def test_readiness_refuses_degraded_universe():
    assert volagent.data_readiness("2026-12-11", 47, _cfg(), dt.date(2026, 12, 11)) == "degraded_universe"


def test_readiness_refuses_stale_bar():
    assert volagent.data_readiness("2026-12-10", 556, _cfg(), dt.date(2026, 12, 11)) == "stale_data"


def test_readiness_accepts_settled_full_pool():
    assert volagent.data_readiness("2026-12-11", 556, _cfg(), dt.date(2026, 12, 11)) is None


def test_readiness_still_checks_pool_without_expect_day():
    # Local --no-send / backtest runs have no calendar attribution, but a
    # degraded pool is still a hard refusal.
    assert volagent.data_readiness("2026-12-11", 47, _cfg(), None) == "degraded_universe"
    assert volagent.data_readiness("2026-12-11", 556, _cfg(), None) is None


def test_readiness_floor_is_configurable():
    assert volagent.data_readiness("2026-12-11", 20, _cfg(min_universe=10), None) is None


# --------------------------------------------------------------------------- #
# run(): refusal has no side effects
# --------------------------------------------------------------------------- #
def _patch_run(monkeypatch, tmp_path, *, symbols, last, expect, guard=True):
    monkeypatch.setattr(volagent, "universe_symbols", lambda cfg: symbols)
    monkeypatch.setattr(volagent, "build_panel", lambda syms, cfg: _panel(last))
    monkeypatch.setattr(paths, "VOL_DIR", tmp_path / "vol")
    monkeypatch.setattr(paths, "REPORT_DIR", tmp_path / "reports")
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)
    monkeypatch.setattr(store, "has_session_run", lambda day, session: False)
    monkeypatch.setattr(store, "log_line", lambda msg: None)
    marked = []
    monkeypatch.setattr(store, "mark_session_run",
                        lambda day, session, result, note=None: marked.append(day))
    # Any of these firing means the agent scored/sent despite the refusal.
    def _forbidden(*a, **k):
        raise AssertionError("must not score or send on a refused run")
    monkeypatch.setattr(volagent, "walk_forward", _forbidden)
    monkeypatch.setattr(slack, "post_message", _forbidden)
    monkeypatch.setattr(slack, "ensure_dm", _forbidden)
    return marked


def test_run_refuses_degraded_pool_without_side_effects(monkeypatch, tmp_path):
    marked = _patch_run(monkeypatch, tmp_path,
                        symbols=[f"S{i}" for i in range(47)],
                        last="2026-12-10", expect=dt.date(2026, 12, 11))
    out = volagent.run(dry_run=False, settings={"vol_agent": {}},
                       expect_day=dt.date(2026, 12, 11), guard=True, send=True)
    assert out["skipped"] is True
    assert out["reason"] == "degraded_universe"
    assert out["as_of"] == "2026-12-10"
    assert out["universe_size"] == 47
    assert out["expected"] == "2026-12-11"
    assert out["alerts"] == []
    assert not any((tmp_path / "vol").glob("*.json"))
    assert marked == []


def test_run_refuses_stale_bar_without_side_effects(monkeypatch, tmp_path):
    marked = _patch_run(monkeypatch, tmp_path,
                        symbols=[f"S{i}" for i in range(556)],
                        last="2026-12-10", expect=dt.date(2026, 12, 11))
    out = volagent.run(dry_run=False, settings={"vol_agent": {}},
                       expect_day=dt.date(2026, 12, 11), guard=True, send=True)
    assert out["skipped"] is True
    assert out["reason"] == "stale_data"
    assert out["as_of"] == "2026-12-10"
    assert not any((tmp_path / "vol").glob("*.json"))
    assert marked == []


def test_refusal_does_not_overwrite_an_existing_archive(monkeypatch, tmp_path):
    """The degraded run once overwrote a GOOD 12-10 archive with 47-name stats."""
    marked = _patch_run(monkeypatch, tmp_path,
                        symbols=[f"S{i}" for i in range(47)],
                        last="2026-12-10", expect=dt.date(2026, 12, 11))
    archive = tmp_path / "vol" / "2026-12-10.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text(json.dumps({"scored": 546, "alerts": []}), encoding="utf-8")
    out = volagent.run(dry_run=False, settings={"vol_agent": {}},
                       expect_day=dt.date(2026, 12, 11), guard=True, send=True)
    assert out["skipped"] is True
    assert json.loads(archive.read_text(encoding="utf-8"))["scored"] == 546
    assert marked == []


# --------------------------------------------------------------------------- #
# run(): idempotency is keyed on as_of, with archive as hard evidence
# --------------------------------------------------------------------------- #
def test_run_skips_when_archive_for_as_of_already_committed(monkeypatch, tmp_path):
    _patch_run(monkeypatch, tmp_path,
               symbols=[f"S{i}" for i in range(556)],
               last="2026-12-11", expect=dt.date(2026, 12, 11))
    archive = tmp_path / "vol" / "2026-12-11.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text(json.dumps({"scored": 546}), encoding="utf-8")
    out = volagent.run(dry_run=False, settings={"vol_agent": {}},
                       expect_day=dt.date(2026, 12, 11), guard=True, send=True)
    assert out["skipped"] is True
    assert out["reason"] == "already_scored"
    assert out["archive"] is True


def test_run_skips_when_marker_for_as_of_exists(monkeypatch, tmp_path):
    _patch_run(monkeypatch, tmp_path,
               symbols=[f"S{i}" for i in range(556)],
               last="2026-12-11", expect=dt.date(2026, 12, 11))
    monkeypatch.setattr(store, "has_session_run", lambda day, session: day == "2026-12-11")
    out = volagent.run(dry_run=False, settings={"vol_agent": {}},
                       expect_day=dt.date(2026, 12, 11), guard=True, send=True)
    assert out["skipped"] is True
    assert out["reason"] == "already_scored"
    assert out["marker"] is True


def test_bypassed_dispatch_is_still_blocked_by_committed_archive(monkeypatch, tmp_path):
    """STOCKLAB_SKIP_GUARD=1 bypasses the marker, never the archive evidence."""
    _patch_run(monkeypatch, tmp_path,
               symbols=[f"S{i}" for i in range(556)],
               last="2026-12-11", expect=dt.date(2026, 12, 11))
    monkeypatch.setattr(timeguard, "bypassed", lambda: True)
    monkeypatch.setattr(store, "has_session_run", lambda day, session: True)
    archive = tmp_path / "vol" / "2026-12-11.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text(json.dumps({"scored": 546}), encoding="utf-8")
    out = volagent.run(dry_run=False, settings={"vol_agent": {}},
                       expect_day=dt.date(2026, 12, 11), guard=True, send=True)
    assert out["skipped"] is True
    assert out["reason"] == "already_scored"
    assert out["archive"] is True


def test_unguarded_local_run_is_not_blocked_by_idempotency(monkeypatch, tmp_path):
    """`--no-send` verification / backfill must still be able to score."""
    _patch_run(monkeypatch, tmp_path,
               symbols=[f"S{i}" for i in range(556)],
               last="2026-12-11", expect=None)
    archive = tmp_path / "vol" / "2026-12-11.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text(json.dumps({"scored": 546}), encoding="utf-8")
    monkeypatch.setattr(volagent, "walk_forward", lambda p, cfg: pd.DataFrame())
    monkeypatch.setattr(volagent, "score_latest",
                        lambda p, cfg, h: (pd.DataFrame(), {"status": "no_data"}))
    out = volagent.run(dry_run=True, settings={"vol_agent": {}},
                       expect_day=None, guard=False, send=False)
    assert "skipped" not in out
    assert out["as_of"] == "2026-12-11"


# --------------------------------------------------------------------------- #
# cli: marker bound to the DATA day, never the calendar attribution
# --------------------------------------------------------------------------- #
def test_vol_signal_marker_uses_as_of_not_calendar_day(monkeypatch):
    """This is the exact 2026-12-11 mismatch: day 12-11, as_of 12-10."""
    monkeypatch.setattr(cli.research, "load_settings", lambda: {"vol_agent": {}})
    monkeypatch.setattr(timeguard, "now_et", lambda: dt.datetime(2026, 12, 11, 16, 57))
    monkeypatch.setattr(timeguard, "last_closed_trading_day", lambda now: dt.date(2026, 12, 11))
    seen = {}

    def _fake_run(**kw):
        seen.update(kw)
        return {"as_of": "2026-12-10", "alerts": [], "skipped": False}

    monkeypatch.setattr(volagent, "run", _fake_run)
    marked = []
    monkeypatch.setattr(store, "mark_session_run",
                        lambda day, session, result, note=None: marked.append((day, session)))
    monkeypatch.setattr(store, "log_line", lambda msg: None)

    args = argparse.Namespace(guard=True, dry_run=False, no_send=True)
    out = cli.cmd_vol_signal(args)
    assert seen["expect_day"] == dt.date(2026, 12, 11)
    assert seen["guard"] is True
    assert marked == [("2026-12-10", "vol")]   # NOT 2026-12-11
    assert out["as_of"] == "2026-12-10"


def test_vol_signal_does_not_mark_a_refused_run(monkeypatch):
    monkeypatch.setattr(cli.research, "load_settings", lambda: {"vol_agent": {}})
    monkeypatch.setattr(timeguard, "now_et", lambda: dt.datetime(2026, 12, 11, 16, 57))
    monkeypatch.setattr(timeguard, "last_closed_trading_day", lambda now: dt.date(2026, 12, 11))
    monkeypatch.setattr(volagent, "run",
                        lambda **kw: {"skipped": True, "reason": "degraded_universe",
                                      "as_of": "2026-12-10", "alerts": []})
    marked = []
    monkeypatch.setattr(store, "mark_session_run",
                        lambda day, session, result, note=None: marked.append(day))
    monkeypatch.setattr(store, "log_line", lambda msg: None)

    out = cli.cmd_vol_signal(argparse.Namespace(guard=True, dry_run=False, no_send=True))
    assert out["skipped"] is True
    assert marked == []
