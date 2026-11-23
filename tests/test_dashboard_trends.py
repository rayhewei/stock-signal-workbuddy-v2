"""The daily new-trend feed that powers the dashboard's auto-refresh section.

The feed is rebuilt from whatever signal artifacts are committed, so these
tests pin the three rules that keep it meaningful: one row per live trend,
qualified stocks only, and nothing older than the rolling lookback.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import build_dashboard as bd  # noqa: E402


def _alert(
    symbol,
    stance,
    start,
    *,
    is_new=False,
    rate=0.75,
    src="oos",
    cat=None,
    end=None,
    start_price=20.0,
    price=21.0,
    target_price=None,
    target_pct=0.15,
    category_move=None,
):
    sign = 1 if stance == "bullish" else -1 if stance == "bearish" else 0
    return {
        "symbol": symbol,
        "direction": sign,
        "stance": stance,
        "is_new": is_new,
        "trend_start": start,
        "trend_days": 1,
        "success_rate": rate,
        "success_rate_source": src,
        "category": cat,
        "category_move": category_move,
        "expected_end": end,
        "trend_start_price": start_price,
        "price": price,
        "trend_target_price": target_price,
        "trend_target_pct": None if target_price is None else target_pct,
        "target_pct": target_pct,
    }


def _write(root: Path, day: str, alerts: list[dict]) -> None:
    d = root / "StockData" / "signals"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{day}.json").write_text(
        json.dumps({"trading_day_et": day, "alerts": alerts}), encoding="utf-8"
    )


@pytest.fixture()
def sandbox(tmp_path, monkeypatch):
    """Point the builder at a temp repo with a fixed registry."""
    monkeypatch.setattr(bd, "ROOT", tmp_path)
    statuses = {"AAA": "active", "BBB": "active", "NEW": "active", "WATCH": "watch"}
    monkeypatch.setattr(
        bd.store,
        "read_registry",
        lambda: {"symbols": {s: {"status": st} for s, st in statuses.items()}},
    )
    return tmp_path


def test_same_trend_across_artifacts_collapses_to_one_row(sandbox):
    _write(sandbox, "2026-11-10", [_alert("AAA", "bullish", "2026-11-10", is_new=True, rate=0.70)])
    _write(sandbox, "2026-11-11", [_alert("AAA", "bullish", "2026-11-10", rate=0.80)])

    feed = bd.collect_trends()

    assert feed["count"] == 1
    t = feed["trends"][0]
    assert (t["symbol"], t["stance"], t["trend_start"]) == ("AAA", "bullish", "2026-11-10")
    # Earliest artifact is the identification day; newest artifact owns the rate.
    assert t["identified_on"] == "2026-11-10"
    assert t["last_seen"] == "2026-11-11"
    assert t["success_rate"] == 0.80
    assert t["flagged_new"] is True


def test_watch_tier_is_never_a_new_trend(sandbox):
    _write(sandbox, "2026-11-18", [_alert("WATCH", "bullish", "2026-11-18", rate=0.35)])

    assert bd.collect_trends()["count"] == 0


def test_trend_flipped_to_flat_drops_out_of_the_feed(sandbox):
    _write(sandbox, "2026-11-10", [_alert("BBB", "bearish", "2026-11-09")])
    _write(sandbox, "2026-11-11", [_alert("BBB", "flat", None)])  # stance ended

    assert bd.collect_trends()["count"] == 0


def test_trends_older_than_the_lookback_are_excluded(sandbox):
    _write(
        sandbox,
        "2026-11-18",
        [
            _alert("AAA", "bullish", "2026-09-01"),  # ancient
            _alert("BBB", "bearish", "2026-11-12"),  # inside window
        ],
    )

    feed = bd.collect_trends()

    assert [t["symbol"] for t in feed["trends"]] == ["BBB"]
    assert feed["as_of"] == "2026-11-18"
    assert feed["lookback_days"] == bd.TREND_LOOKBACK_DAYS


def test_latest_run_count_only_counts_first_seen_today(sandbox):
    _write(sandbox, "2026-11-17", [_alert("AAA", "bullish", "2026-11-16")])
    _write(
        sandbox,
        "2026-11-18",
        [
            _alert("AAA", "bullish", "2026-11-16"),  # carried over
            _alert("NEW", "bearish", "2026-11-18"),  # first seen today
        ],
    )

    feed = bd.collect_trends()

    assert feed["latest_run_new_count"] == 1
    assert feed["count"] == 2


def test_empty_signal_dir_is_a_valid_empty_feed(sandbox):
    feed = bd.collect_trends()

    assert feed["count"] == 0
    assert feed["as_of"] is None
    assert feed["trends"] == []


def test_non_signal_json_in_the_directory_is_ignored(sandbox):
    d = sandbox / "StockData" / "signals"
    d.mkdir(parents=True, exist_ok=True)
    (d / "notes.json").write_text('{"alerts": []}', encoding="utf-8")
    _write(sandbox, "2026-11-18", [_alert("AAA", "bullish", "2026-11-18")])

    assert bd.collect_trends()["count"] == 1


def test_trend_row_marks_direction_and_new_badge():
    bull = bd.trend_row_html(
        {
            "symbol": "AAA",
            "stance": "bullish",
            "trend_start": "2026-11-18",
            "identified_on": "2026-11-18",
            "success_rate": 0.8,
            "success_rate_source": "fast",
            "category": "fast",
            "expected_end": "2026-12-01",
        },
        "2026-11-18",
    )
    assert "BULLISH" in bull and "tag bull" in bull
    assert "NEW" in bull
    assert "FAST" in bull and "80.0%" in bull
    # expected end is still in the future -> no overdue marker
    assert "已超预估" not in bull

    bear = bd.trend_row_html(
        {
            "symbol": "BBB",
            "stance": "bearish",
            "trend_start": "2026-11-01",
            "identified_on": "2026-11-10",
            "success_rate": 0.7,
            "success_rate_source": "oos",
            "category": None,
            "expected_end": "2026-11-05",
        },
        "2026-11-18",
    )
    assert "BEARISH" in bear and "tag bear" in bear
    assert "NEW" not in bear
    assert "未分类" in bear
    assert "已超预估" in bear


# --------------------------------------------------------------------------- #
# target price column
# --------------------------------------------------------------------------- #
def test_collect_trends_derives_fixed_target_from_start_price(sandbox):
    _write(sandbox, "2026-11-18", [_alert("AAA", "bullish", "2026-11-18")])

    t = bd.collect_trends()["trends"][0]

    assert t["trend_target_price"] == 23.0  # 20.00 * 1.15, anchored at the start
    assert t["price"] == 21.0


def test_collect_trends_uses_category_move_for_turbo(sandbox):
    _write(
        sandbox,
        "2026-11-18",
        [_alert("AAA", "bullish", "2026-11-18", cat="turbo", category_move=0.11)],
    )

    t = bd.collect_trends()["trends"][0]

    assert t["trend_target_price"] == 22.2  # 20.00 * 1.11, not the default 1.15


def test_collect_trends_bearish_target_sits_below_the_start(sandbox):
    _write(sandbox, "2026-11-18", [_alert("BBB", "bearish", "2026-11-18")])

    assert bd.collect_trends()["trends"][0]["trend_target_price"] == 17.0


def test_collect_trends_prefers_the_explicit_target_field(sandbox):
    _write(
        sandbox,
        "2026-11-18",
        [_alert("AAA", "bullish", "2026-11-18", target_price=29.99)],
    )

    assert bd.collect_trends()["trends"][0]["trend_target_price"] == 29.99


def test_trend_row_shows_target_price_and_distance():
    html = bd.trend_row_html(
        {
            "symbol": "AAA",
            "stance": "bullish",
            "trend_start": "2026-11-18",
            "identified_on": "2026-11-18",
            "success_rate": 0.8,
            "success_rate_source": "oos",
            "category": None,
            "trend_target_price": 23.0,
            "trend_start_price": 20.0,
            "price": 21.0,
        },
        "2026-11-18",
    )
    assert "$23.00" in html
    assert "起始 $20.00" in html and "现价 $21.00" in html
    assert "距现价 +9.5%" in html


def test_trend_row_marks_a_target_already_reached():
    html = bd.trend_row_html(
        {
            "symbol": "AAA",
            "stance": "bullish",
            "trend_start": "2026-11-18",
            "identified_on": "2026-11-18",
            "success_rate": 0.8,
            "success_rate_source": "oos",
            "category": None,
            "trend_target_price": 23.0,
            "trend_start_price": 20.0,
            "price": 24.0,
        },
        "2026-11-18",
    )
    assert "已达标" in html
    assert "距现价" not in html
