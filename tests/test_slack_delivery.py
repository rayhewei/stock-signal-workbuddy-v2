"""Slack kill switch: ``slack.enabled: false`` must stop every DM path.

Added 2026-12-30 at the user's request ("stop sending slack message"). The
switch lives in settings, not in the workflow, so it also covers local runs and
any future caller; the decision is still archived with a ``skipped`` reason so
the audit trail explains the missing delivery.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from stocklab import paths, slack, store, volagent


def test_delivery_defaults_to_enabled_unless_switched_off():
    assert slack.enabled(None) is True
    assert slack.enabled({}) is True
    assert slack.enabled({"slack": {"dm_user_id": "U1"}}) is True
    assert slack.enabled({"slack": {"enabled": True}}) is True
    assert slack.enabled({"slack": {"enabled": False}}) is False


def _run_with_alert(monkeypatch, tmp_path, settings):
    panel = pd.DataFrame({"sym": ["AAA"], "date": ["2026-12-30"],
                          "y": [np.nan], "p": [np.nan]})
    alert = {"symbol": "AAA", "p": 0.95, "direction": 0}
    monkeypatch.setattr(volagent, "universe_symbols", lambda cfg: ["AAA"])
    monkeypatch.setattr(volagent, "build_panel", lambda syms, cfg: panel)
    monkeypatch.setattr(volagent, "walk_forward", lambda p, cfg: pd.DataFrame())
    monkeypatch.setattr(volagent, "score_latest",
                        lambda p, cfg, h: (pd.DataFrame(), {"status": "ok"}))
    monkeypatch.setattr(volagent, "decide",
                        lambda scored, cfg, policy, hist: {"alerts": [alert], "watch": [],
                                                           "suppressed": [], "scored": 1})
    monkeypatch.setattr(paths, "VOL_DIR", tmp_path / "vol")
    monkeypatch.setattr(paths, "REPORT_DIR", tmp_path / "reports")
    (tmp_path / "vol").mkdir()
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(store, "log_line", lambda msg: None)
    sent = []
    monkeypatch.setattr(slack, "ensure_dm", lambda settings=None: "U1")
    monkeypatch.setattr(slack, "build_vol_message", lambda payload: ("text", []))
    monkeypatch.setattr(slack, "post_message",
                        lambda channel, text, blocks=None: sent.append((channel, text)) or {"ok": True})
    out = volagent.run(dry_run=False, settings=settings, guard=False, send=True)
    return out, sent, tmp_path / "vol" / "2026-12-30.json"


def test_disabled_setting_archives_the_alert_without_sending(monkeypatch, tmp_path):
    out, sent, archive = _run_with_alert(
        monkeypatch, tmp_path,
        settings={"vol_agent": {"min_universe": 1}, "slack": {"enabled": False}})
    assert sent == []
    assert out["slack"] == {"ok": None, "error": None, "skipped": "disabled_in_settings"}
    disk = json.loads(archive.read_text(encoding="utf-8"))
    assert disk["alerts"] == [{"symbol": "AAA", "p": 0.95, "direction": 0}]
    assert disk["slack"]["skipped"] == "disabled_in_settings"


def test_enabled_setting_still_delivers(monkeypatch, tmp_path):
    out, sent, _ = _run_with_alert(
        monkeypatch, tmp_path,
        settings={"vol_agent": {"min_universe": 1}})
    assert len(sent) == 1
    assert out["slack"]["ok"] is True
