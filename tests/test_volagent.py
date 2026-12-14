"""Volatility agent: causal features, fixed policy, honest reported accuracy."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from stocklab import paths, volagent
from stocklab import slack


def _frame(n: int = 700, seed: int = 3, jump_every: int = 40, jump: float = 0.22) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    r = rng.normal(0, 0.012, n)
    r[jump_every::jump_every] += jump * rng.choice([-1.0, 1.0], size=len(r[jump_every::jump_every]))
    px = 20 * np.exp(np.cumsum(r))
    hi = px * (1 + np.abs(rng.normal(0, 0.01, n)))
    lo = px * (1 - np.abs(rng.normal(0, 0.01, n)))
    op = lo + (hi - lo) * rng.random(n)
    dates = pd.bdate_range("2021-01-04", periods=n)
    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "open": op.round(4), "high": hi.round(4), "low": lo.round(4),
        "close": px.round(4), "volume": 1_000_000,
        "adj_close": px.round(4),
    })


@pytest.fixture()
def fake_daily(tmp_path, monkeypatch):
    def _install(sym: str, df: pd.DataFrame) -> None:
        p = tmp_path / f"{sym}.csv"
        df.to_csv(p, index=False)
        monkeypatch.setattr(paths, "daily_csv", lambda s: p if s == sym else tmp_path / f"{s}.csv")
    return _install


def _cfg(**over):
    cfg = volagent.config({"vol_agent": {}})
    cfg.update(over)
    return cfg


# --------------------------------------------------------------------------- #
# labels and causality
# --------------------------------------------------------------------------- #
def test_label_matches_forward_amplitude(fake_daily):
    df = _frame()
    fake_daily("TST", df)
    cfg = _cfg(min_bars=100)
    panel = volagent.build_symbol("TST", cfg)
    assert panel is not None and len(panel) == len(df)

    px = df["adj_close"].to_numpy(float)
    H, thr = cfg["horizon_days"], cfg["move_threshold"]
    for i in (300, 400, 500):
        win_hi = df["high"].to_numpy(float)[i + 1:i + H + 1] / px[i] - 1
        win_lo = df["low"].to_numpy(float)[i + 1:i + H + 1] / px[i] - 1
        expect = int(win_hi.max() >= thr or win_lo.min() <= -thr)
        assert int(panel["y"].iloc[i]) == expect


def test_tail_rows_are_unresolved_not_dropped(fake_daily):
    """The agent must be able to score TODAY, so the last H bars stay, label open."""
    df = _frame()
    fake_daily("TST", df)
    cfg = _cfg(min_bars=100)
    panel = volagent.build_symbol("TST", cfg)
    H = cfg["horizon_days"]
    assert panel["date"].iloc[-1] == df["date"].iloc[-1]
    assert panel["y"].tail(H).isna().all()
    assert panel["y"].iloc[:-H].notna().all()


def test_features_do_not_see_the_future(fake_daily, monkeypatch):
    """Change the last bar; every earlier feature row must be byte-identical."""
    df = _frame()
    cfg = _cfg(min_bars=100)
    fake_daily("TST", df)
    base = volagent.build_symbol("TST", cfg)

    shocked = df.copy()
    shocked.loc[len(shocked) - 1, ["close", "high", "low", "adj_close"]] *= 1.5
    monkeypatch.undo()
    fake_daily("TST", shocked)
    after = volagent.build_symbol("TST", cfg)

    feats = [c for c in volagent._features(cfg) if c != "sym_prior" and c in base.columns]
    a = base[feats].iloc[:-1].reset_index(drop=True)
    b = after[feats].iloc[:-1].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_short_history_is_refused(fake_daily):
    fake_daily("NEW", _frame(n=120))
    assert volagent.build_symbol("NEW", _cfg(min_bars=330)) is None


# --------------------------------------------------------------------------- #
# policy
# --------------------------------------------------------------------------- #
def test_policy_only_speaks_above_floor_and_base_rate():
    cfg = _cfg(alert_floor=0.90, min_symbol_base_rate=0.20)
    pol = volagent.policy_of(cfg)
    assert pol["tau"] == pytest.approx(0.90)
    df = pd.DataFrame({
        "p": [0.95, 0.95, 0.85, 0.99],
        "hist252": [0.5, 0.1, 0.9, 0.5],
        "y": [1, 1, 1, 1],
    })
    got = volagent.apply_policy(df, pol)
    assert got.index.tolist() == [0, 3]


def test_policy_defaults_floor_to_target():
    cfg = _cfg(target_accuracy=0.9, alert_floor=None)
    assert volagent.policy_of(cfg)["tau"] == pytest.approx(0.9)


def test_evaluation_counts_calls_not_rows():
    oos = pd.DataFrame({
        "sym": ["A"] * 4 + ["B"] * 4,
        "date": ["2024-01-02"] * 4 + ["2024-01-03"] * 4,
        "y": [1, 1, 0, 0, 1, 1, 0, 0],
        "p": [0.95, 0.93, 0.2, 0.1, 0.97, 0.91, 0.90, 0.6],
        "hist252": [0.5] * 8,
        "fold": [1, 1, 1, 1, 2, 2, 2, 2],
        "mag": [0.2] * 8,
        "touch": [2.0] * 8,
        "hist60": [0.4] * 8,
        "amp20": [0.05] * 8,
    })
    ev = volagent.rolling_evaluation(oos, _cfg(alert_floor=0.90, min_symbol_base_rate=0.2))
    t = ev["tiers"]
    assert t["n_called"] == 5          # 0.95, 0.93, 0.97, 0.91, 0.90
    assert t["precision"] == pytest.approx(4 / 5)
    assert t["target_met"] is False
    assert t["coverage"] == pytest.approx(5 / 8)


# --------------------------------------------------------------------------- #
# magnitude / horizon estimates
# --------------------------------------------------------------------------- #
def test_move_estimate_prefers_same_symbol_regime():
    hist = pd.DataFrame({
        "sym": ["AAA"] * 30 + ["BBB"] * 30,
        "y": [1] * 60,
        "mag": [0.30] * 30 + [0.90] * 30,
        "hist252": [0.5] * 60,
        "touch": [2.0] * 60,
    })
    row = pd.Series({"sym": "AAA", "hist252": 0.52})
    mv = volagent.estimate_move(row, hist)
    assert mv["basis"] == "symbol+regime"
    assert mv["median"] == pytest.approx(0.30)
    assert mv["p25"] <= mv["median"] <= mv["p75"]


def test_move_estimate_falls_back_to_pooled():
    hist = pd.DataFrame({"sym": ["ZZZ"] * 40, "y": [1] * 40, "mag": [0.4] * 40,
                         "hist252": [0.5] * 40, "touch": [3.0] * 40})
    mv = volagent.estimate_move(pd.Series({"sym": "AAA", "hist252": 0.5}), hist)
    assert mv["basis"] == "pooled"


def test_days_estimate_is_clipped_to_horizon():
    hist = pd.DataFrame({"sym": ["AAA"] * 40, "y": [1] * 40, "mag": [0.3] * 40,
                         "hist252": [0.5] * 40, "touch": [9.0] * 40})
    dy = volagent.estimate_days(pd.Series({"sym": "AAA"}), hist, _cfg(horizon_days=5))
    assert dy["median"] == 5 and dy["p75"] == 5


# --------------------------------------------------------------------------- #
# decision + slack
# --------------------------------------------------------------------------- #
def _payload():
    return {
        "agent": "volatility",
        "as_of": "2026-12-03",
        "config": {"horizon_days": 5, "move_threshold": 0.15},
        "policy": {"tau": 0.9, "min_symbol_base_rate": 0.2, "target_accuracy": 0.9},
        "tiers": {"n_called": 245, "precision": 0.9306, "wilson_lb": 0.8917,
                  "base_rate": 0.112, "lift_vs_base": 8.3,
                  "target_accuracy": 0.9, "target_met": True},
        "per_fold": [{"fold": 3, "n_called": 96, "precision": 0.9688}],
        "alerts": [{
            "symbol": "MSTU", "probability": 0.905, "threshold": 0.15,
            "horizon_days": 5, "window_start": "2026-12-04", "window_end": "2026-12-10",
            "expected_days": 2, "expected_days_p75": 3, "move_estimate": 0.2326,
            "move_p25": 0.1912, "move_p75": 0.2988, "hist_freq": 0.8333,
            "atr": 0.1748, "amp20": 0.1475, "vol_ratio": 1.043, "last5": 0.2419,
            "price": 9.34, "as_of": "2026-12-03",
        }],
        "watch": [{"symbol": "AMDL", "probability": 0.89, "hist_freq": 0.71}],
    }


def test_decide_builds_fetchable_call():
    scored = pd.DataFrame({
        "sym": ["MSTU", "SOXL"], "date": ["2026-12-03"] * 2, "px": [9.34, 32.0],
        "p": [0.93, 0.70], "hist252": [0.83, 0.1], "hist60": [0.7, 0.1],
        "atr14_rel": [0.17, 0.05], "amp20": [0.15, 0.03], "rv_ratio": [1.1, 0.9],
        "last5": [0.24, 0.01], "rv60": [0.05, 0.02], "rv20": [0.05, 0.02],
        "amp_ratio": [1.0, 1.0], "gap20": [0.02, 0.01], "rng5": [0.2, 0.05],
        "mag_hist": [0.2, 0.05],
    })
    hist = pd.DataFrame({"sym": ["MSTU"] * 30, "y": [1] * 30, "mag": [0.25] * 30,
                         "hist252": [0.83] * 30, "touch": [2.0] * 30})
    out = volagent.decide(scored, _cfg(), volagent.policy_of(_cfg()), hist)
    assert [a["symbol"] for a in out["alerts"]] == ["MSTU"]
    a = out["alerts"][0]
    assert a["horizon_days"] == 5
    assert 1 <= a["expected_days"] <= 5
    assert a["move_estimate"] >= a["threshold"]
    assert a["window_end"] > a["window_start"]
    assert [w["symbol"] for w in out["watch"]] == ["SOXL"]


def test_dedupe_collapses_a_mirror_pair(monkeypatch):
    rng = np.random.default_rng(11)
    base = rng.normal(0, 0.03, 60)
    series = {"BULL": base, "BEAR": -base, "OTHER": rng.normal(0, 0.03, 60)}
    monkeypatch.setattr(volagent, "_recent_returns", lambda s, n=60: series.get(s))
    calls = [{"symbol": "BULL"}, {"symbol": "BEAR"}, {"symbol": "OTHER"}]
    kept, dropped = volagent.dedupe_correlated(calls, threshold=0.90)
    assert [k["symbol"] for k in kept] == ["BULL", "OTHER"]
    assert dropped[0]["symbol"] == "BEAR"
    assert dropped[0]["corr"] < -0.9


def test_slack_message_states_when_and_how_big_and_the_real_accuracy():
    payload = _payload()
    text, blocks = slack.build_vol_message(payload)
    body = json.dumps(blocks, ensure_ascii=False)
    assert "MSTU" in body
    assert "5 sessions" in body
    assert "23.3%" in body or "23.2%" in body
    assert "2026-12-10" in body
    # The accuracy line must quote the numbers actually measured for this rule,
    # not a promise. Derive them from the payload so re-measuring the agent
    # never has to touch this test.
    tiers = payload["tiers"]
    assert f"{tiers['precision'] * 100:.1f}%" in body
    assert f"{tiers['wilson_lb'] * 100:.1f}%" in body
    assert "target met" in body
    assert "not a direction call" in body
    assert text


def test_slack_message_admits_a_missed_target():
    payload = _payload()
    payload["tiers"] = dict(payload["tiers"], precision=0.8621, wilson_lb=0.8176,
                            target_met=False)
    _, blocks = slack.build_vol_message(payload)
    body = json.dumps(blocks, ensure_ascii=False)
    assert "86.2%" in body
    assert "TARGET MISSED" in body
    assert "target met" not in body


# --------------------------------------------------------------------------- #
# end to end
# --------------------------------------------------------------------------- #
def test_run_is_dry_safe_on_synthetic_universe(monkeypatch, tmp_path):
    panel = pd.DataFrame({
        "sym": ["AAA", "AAA", "BBB", "BBB"],
        "date": ["2026-12-02", "2026-12-03"] * 2,
        "y": [1, np.nan, 1, np.nan],
        "p": [np.nan] * 4,
    })
    monkeypatch.setattr(volagent, "universe_symbols", lambda cfg: ["AAA", "BBB"])
    monkeypatch.setattr(volagent, "build_panel", lambda syms, cfg: panel)
    monkeypatch.setattr(volagent, "walk_forward", lambda p, cfg: pd.DataFrame())
    monkeypatch.setattr(volagent, "score_latest", lambda p, cfg, h: (pd.DataFrame(), {"status": "no_data"}))
    monkeypatch.setattr(paths, "VOL_DIR", tmp_path)
    monkeypatch.setattr(paths, "ensure_dirs", lambda: None)

    # Synthetic universe has 2 names; relax the production pool floor so this
    # still exercises the scoring path rather than the readiness refusal.
    out = volagent.run(dry_run=True, settings={"vol_agent": {"min_universe": 2}})
    assert out["agent"] == "volatility"
    assert out["alerts"] == []


# --------------------------------------------------------------------------- #
# alert scope (the focus whitelist)
# --------------------------------------------------------------------------- #
def _oos_three():
    return pd.DataFrame({
        "sym": ["A", "A", "B", "B", "C", "C"],
        "date": ["2024-01-02"] * 6,
        "y": [1, 1, 1, 1, 0, 0],
        "p": [0.95, 0.93, 0.96, 0.92, 0.97, 0.91],
        "hist252": [0.5] * 6,
        "fold": [1] * 6,
    })


def test_focus_narrows_the_calls_not_the_rule():
    """The headline precision must keep describing the rule, not the subset."""
    wide = volagent.rolling_evaluation(_oos_three(),
                                       _cfg(alert_floor=0.90, min_symbol_base_rate=0.20))
    assert wide["tiers"]["n_called"] == 6
    assert "focus_tiers" not in wide

    cfg = _cfg(alert_floor=0.90, min_symbol_base_rate=0.20, focus=["a", "b"])
    focused = volagent.rolling_evaluation(_oos_three(), cfg)
    assert focused["tiers"]["n_called"] == 6           # rule measurement unchanged
    assert focused["tiers"]["precision"] == pytest.approx(4 / 6, abs=1e-3)
    ft = focused["focus_tiers"]
    assert ft["n_called"] == 4                         # only A and B
    assert ft["precision"] == pytest.approx(1.0)
    assert ft["symbols"] == ["A", "B"]
    assert ft["reliable"] is False                     # 4 calls cannot support a rate
    assert ft["base_rate"] == pytest.approx(1.0)


def test_focus_is_case_insensitive_in_the_policy():
    cfg = _cfg(focus=["a"])
    assert volagent.policy_of(cfg)["focus"] == ("A",)


def test_decide_never_calls_or_watches_outside_the_focus_list():
    scored = pd.DataFrame({
        "sym": ["MSTU", "SOXL"], "date": ["2026-12-03"] * 2, "px": [9.34, 32.0],
        "p": [0.95, 0.93], "hist252": [0.83, 0.80], "hist60": [0.7, 0.7],
        "atr14_rel": [0.17, 0.11], "amp20": [0.15, 0.12], "rv_ratio": [1.1, 0.9],
        "last5": [0.24, 0.01], "rv60": [0.05, 0.02], "rv20": [0.05, 0.02],
        "amp_ratio": [1.0, 1.0], "gap20": [0.02, 0.01], "rng5": [0.2, 0.05],
        "mag_hist": [0.2, 0.05],
    })
    hist = pd.DataFrame({
        "sym": ["MSTU"] * 20 + ["SOXL"] * 20,
        "y": [1] * 40, "mag": [0.25] * 40,
        "hist252": [0.83] * 20 + [0.80] * 20,
        "touch": [2.0] * 40,
    })
    cfg = _cfg(focus=["SOXL"])
    out = volagent.decide(scored, cfg, volagent.policy_of(cfg), hist)
    assert [a["symbol"] for a in out["alerts"]] == ["SOXL"]
    assert [w["symbol"] for w in out["watch"]] == []


def test_slack_declares_the_scope_and_refuses_to_quote_it_below_the_floor():
    p = _payload()
    p["focus"] = ["MSTU", "SOXL"]
    p["focus_tiers"] = {"n_called": 12, "precision": 1.0, "wilson_lb": 0.75,
                        "base_rate": 0.5, "reliable": False}
    text, blocks = slack.build_vol_message(p)
    body = json.dumps(blocks, ensure_ascii=False)
    assert "scope: 2 names only" in body
    assert "MSTU, SOXL" in body
    assert "unmeasured" in body
    assert text


def test_slack_quotes_the_scope_rate_when_the_sample_can_carry_it():
    p = _payload()
    p["focus"] = ["MSTU", "SOXL"]
    p["focus_tiers"] = {"n_called": 88, "precision": 0.9205, "wilson_lb": 0.8459,
                        "base_rate": 0.312, "reliable": True}
    text, blocks = slack.build_vol_message(p)
    body = json.dumps(blocks, ensure_ascii=False)
    assert "92.0%" in body and "88 calls" in body
    assert "unmeasured" not in body
