"""The upstream mirror: column mapping, guard, upsert and idempotency.

All network access is replaced with in-memory fixtures, and persistence is
redirected to a dict, so these tests never touch the real StockData tree.
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from stocklab import external_data as ext
from stocklab import paths, store


def _incremental(day: str, sym: str = "AAA", close: float = 10.0, volume: float = 1000.0):
    return pd.DataFrame(
        [
            {
                "ticker": sym,
                "date": day,
                "open": close - 0.5,
                "high": close + 0.5,
                "low": close - 1.0,
                "close": close,
                "adjusted_close": close,
                "volume": volume,
            }
        ]
    )


def _snapshot(rows):
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# column mapping
# --------------------------------------------------------------------------- #
def test_normalize_maps_incremental_columns():
    out = ext.normalize(_incremental("2026-12-03", close=12.5), with_volume=True)
    assert list(out.columns) == ext.STD_COLS
    assert out["adj_close"].iloc[0] == 12.5
    assert out["volume"].iloc[0] == 1000.0
    assert out["date"].iloc[0] == pd.Timestamp("2026-12-03")


def test_normalize_snapshot_falls_back_to_close_and_has_no_volume():
    raw = _snapshot(
        [
            {"date": "2026-11-18", "open": 9, "high": 11, "low": 8, "close": 10.0,
             "adjusted_close": 9.5},
            {"date": "2026-11-19", "open": 10, "high": 12, "low": 9, "close": 11.0,
             "adjusted_close": ""},  # blank "where available"
        ]
    )
    out = ext.normalize(raw, with_volume=False)
    assert out["adj_close"].tolist() == [9.5, 11.0]
    assert out["volume"].isna().all()
    assert "volume" in out.columns  # storage contract must stay intact


def test_normalize_drops_unusable_rows_and_dedupes():
    raw = _snapshot(
        [
            {"date": "2026-11-18", "open": 1, "high": 2, "low": 0.5, "close": 1.0,
             "adjusted_close": 1.0},
            {"date": "2026-11-18", "open": 1, "high": 2, "low": 0.5, "close": 1.5,
             "adjusted_close": 1.5},
            {"date": "2026-11-19", "open": 1, "high": 2, "low": 0.5, "close": 0.0,
             "adjusted_close": 0.0},
            {"date": "not-a-date", "open": 1, "high": 2, "low": 0.5, "close": 1.0,
             "adjusted_close": 1.0},
        ]
    )
    out = ext.normalize(raw, with_volume=False)
    assert len(out) == 1
    assert out["close"].iloc[0] == 1.5  # last duplicate wins


# --------------------------------------------------------------------------- #
# 8h-after-close guard
# --------------------------------------------------------------------------- #
def test_due_guard_est_lower_bound(monkeypatch):
    monkeypatch.delenv("STOCKLAB_SKIP_GUARD", raising=False)
    status = {"latest_closed_session": "2026-12-03"}  # EST: 16:00 ET = 21:00 UTC
    early = dt.datetime(2026, 12, 4, 3, 0, tzinfo=dt.timezone.utc)
    ok, reason = ext.due_guard(status, now=early)
    assert ok is False
    assert "too early" in reason
    late = dt.datetime(2026, 12, 4, 6, 0, tzinfo=dt.timezone.utc)
    ok, reason = ext.due_guard(status, now=late)
    assert ok is True


def test_due_guard_edt_lower_bound(monkeypatch):
    monkeypatch.delenv("STOCKLAB_SKIP_GUARD", raising=False)
    status = {"latest_closed_session": "2026-07-01"}  # EDT: 16:00 ET = 20:00 UTC
    ok, _ = ext.due_guard(status, now=dt.datetime(2026, 7, 2, 3, 0, tzinfo=dt.timezone.utc))
    assert ok is False
    ok, _ = ext.due_guard(status, now=dt.datetime(2026, 7, 2, 4, 30, tzinfo=dt.timezone.utc))
    assert ok is True


def test_due_guard_bypass(monkeypatch):
    monkeypatch.setenv("STOCKLAB_SKIP_GUARD", "1")
    ok, reason = ext.due_guard(
        {"latest_closed_session": "2026-12-03"},
        now=dt.datetime(2026, 12, 4, 1, 0, tzinfo=dt.timezone.utc),
    )
    assert ok is True and "bypassed" in reason


# --------------------------------------------------------------------------- #
# end-to-end sync against in-memory persistence
# --------------------------------------------------------------------------- #
@pytest.fixture
def wired(monkeypatch, tmp_path):
    frames: dict[str, pd.DataFrame] = {}

    monkeypatch.setattr(paths, "SYNC_DIR", tmp_path / "_sync")
    monkeypatch.setattr(paths, "SYNC_STATE", tmp_path / "_sync" / "state.json")
    monkeypatch.setattr(store, "read_daily", lambda sym: frames.get(sym, pd.DataFrame()).copy())
    monkeypatch.setattr(store, "write_daily", lambda sym, df, meta=None: frames.__setitem__(sym, df.copy()))
    monkeypatch.setattr(store, "update_manifest_many", lambda metas: None)
    monkeypatch.setattr(store, "log_line", lambda msg: None)
    monkeypatch.setattr(ext, "target_symbols", lambda: ["AAA"])

    sessions = {
        "2026-12-01": _incremental("2026-12-01", close=12.0),
        "2026-12-02": _incremental("2026-12-02", close=12.5),
        "2026-12-03": _incremental("2026-12-03", close=13.0),
    }
    snap = {
        "AAA": ext.normalize(
            _snapshot(
                [
                    # A same-date row must NOT overwrite the existing local bar.
                    {"date": "2026-11-17", "open": 1, "high": 2, "low": 0.5,
                     "close": 999.0, "adjusted_close": 999.0},
                    {"date": "2026-11-18", "open": 9, "high": 11, "low": 8,
                     "close": 10.0, "adjusted_close": 9.5},
                    {"date": "2026-11-19", "open": 10, "high": 12, "low": 9,
                     "close": 11.0, "adjusted_close": ""},
                ]
            ),
            with_volume=False,
        )
    }
    # Seed the local history: two bars WITH volume, ending 2026-11-17.
    frames["AAA"] = pd.DataFrame(
        [
            {"date": pd.Timestamp("2026-11-16"), "open": 8.0, "high": 9.0, "low": 7.5,
             "close": 8.5, "volume": 500.0, "adj_close": 8.5},
            {"date": pd.Timestamp("2026-11-17"), "open": 8.5, "high": 9.5, "low": 8.0,
             "close": 9.0, "volume": 600.0, "adj_close": 9.0},
        ]
    )

    monkeypatch.setattr(ext, "resolve_sha", lambda: "deadbeef")
    monkeypatch.setattr(ext, "read_status", lambda sha: {"latest_closed_session": "2026-12-03"})
    monkeypatch.setattr(ext, "list_sessions", lambda sha: sorted(sessions))
    monkeypatch.setattr(ext, "snapshot_blob_sha", lambda sha: "blob-1")
    monkeypatch.setattr(ext, "read_snapshot", lambda sha, symbols: snap)
    monkeypatch.setattr(ext, "read_session", lambda sha, day: sessions[day])
    return frames


def test_sync_backfills_gap_then_appends_sessions(wired):
    result = ext.sync(force=True)
    assert result["skipped"] is False
    assert result["bootstrap"] is True
    assert result["symbols_updated"] == 1
    assert result["bars_added"] == 5  # 2 snapshot + 3 incremental

    df = wired["AAA"]
    assert df["date"].dt.strftime("%Y-%m-%d").tolist() == [
        "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19",
        "2026-12-01", "2026-12-02", "2026-12-03",
    ]
    # Existing local bar survived the snapshot seam.
    assert df.loc[df["date"] == pd.Timestamp("2026-11-17"), "close"].iloc[0] == 9.0
    assert df.loc[df["date"] == pd.Timestamp("2026-11-17"), "volume"].iloc[0] == 600.0
    # Snapshot backfill: adjusted_close fallback + missing volume.
    assert df.loc[df["date"] == pd.Timestamp("2026-11-18"), "adj_close"].iloc[0] == 9.5
    assert df.loc[df["date"] == pd.Timestamp("2026-11-19"), "adj_close"].iloc[0] == 11.0
    assert np.isnan(df.loc[df["date"] == pd.Timestamp("2026-11-19"), "volume"].iloc[0])
    # Incremental bars carry volume.
    assert df.loc[df["date"] == pd.Timestamp("2026-12-03"), "volume"].iloc[0] == 1000.0


def test_sync_is_idempotent_on_a_second_run(wired):
    ext.sync(force=True)
    first = wired["AAA"].copy()
    second = ext.sync(force=True)
    assert second["bars_added"] == 0
    assert second["symbols_updated"] == 0
    pd.testing.assert_frame_equal(first, wired["AAA"])


def test_sync_skips_before_due(monkeypatch, wired):
    monkeypatch.delenv("STOCKLAB_SKIP_GUARD", raising=False)
    before = wired["AAA"].copy()
    result = ext.sync(force=False, now=dt.datetime(2026, 12, 4, 3, 0, tzinfo=dt.timezone.utc))
    assert result["skipped"] is True
    assert "too early" in result["reason"]
    pd.testing.assert_frame_equal(before, wired["AAA"])


def test_dry_run_does_not_write(wired):
    before = wired["AAA"].copy()
    result = ext.sync(force=True, dry_run=True)
    assert result["dry_run"] is True
    assert result["symbols_updated"] == 1
    pd.testing.assert_frame_equal(before, wired["AAA"])


def test_update_manifest_many_preserves_existing_entries(monkeypatch, tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"symbols": {"OLD": {"rows": 1}}}), encoding="utf-8")
    monkeypatch.setattr(paths, "MANIFEST", manifest)
    store.update_manifest_many(
        {
            "AAA": {"source": "external_sync", "rows": 5},
            "BBB": {"source": "external_sync", "rows": 7},
        }
    )
    m = json.loads(manifest.read_text(encoding="utf-8"))
    assert m["symbols"]["OLD"]["rows"] == 1
    assert m["symbols"]["AAA"]["rows"] == 5
    assert m["symbols"]["BBB"]["source"] == "external_sync"
    assert "updated_at_utc" in m["symbols"]["AAA"]
    assert "generated_at_utc" in m
