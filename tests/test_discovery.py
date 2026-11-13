"""Discovery-layer guarantees.

Three things must hold or autonomous discovery becomes a random-number
generator with a launch button:

1.  Generation is reproducible from a seed (otherwise nothing is falsifiable).
2.  A rule's stance at bar i depends only on bars <= i (no lookahead).
3.  Degenerate conjunctions (always-true / never-true predicates) are rejected
    instead of silently consuming a multiplicity slot.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from stocklab import discovery as D


def _frame(n: int = 600, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.02, n)
    close = 100 * np.exp(np.cumsum(ret))
    return pd.DataFrame(
        {
            "date": pd.bdate_range("2021-01-04", periods=n),
            "open": close * (1 + rng.normal(0, 0.003, n)),
            "high": close * (1 + np.abs(rng.normal(0, 0.01, n))),
            "low": close * (1 - np.abs(rng.normal(0, 0.01, n))),
            "close": close,
            "volume": rng.integers(1e6, 5e6, n).astype(float),
        }
    )


# --------------------------------------------------------------------------- #
# 1. determinism
# --------------------------------------------------------------------------- #
def test_same_seed_reproduces_identical_rules():
    a = D.generate_rules(20, 8, seed=123)
    b = D.generate_rules(20, 8, seed=123)
    assert [r.id for r in a] == [r.id for r in b]
    assert [r.canonical() for r in a] == [r.canonical() for r in b]


def test_different_seed_changes_candidate_set():
    a = D.generate_rules(20, 8, seed=123)
    b = D.generate_rules(20, 8, seed=124)
    assert [r.id for r in a] != [r.id for r in b]


def test_rule_ids_are_content_addressed():
    r = D.generate_rules(4, 0, seed=5)[0]
    again = D.Rule.from_dict(r.to_dict())
    assert again.id == r.id
    assert again.canonical() == r.canonical()


# --------------------------------------------------------------------------- #
# 2. causality / no lookahead
# --------------------------------------------------------------------------- #
def test_rule_signal_is_truncation_invariant():
    from stocklab import indicators

    df = _frame()
    full_feats = indicators.build_features(df)
    rules = D.generate_rules(10, 4, seed=99)

    for rule in rules:
        full = rule.signal(full_feats).to_numpy()
        cut = 400
        part_feats = indicators.build_features(df.iloc[:cut].reset_index(drop=True))
        part = rule.signal(part_feats).to_numpy()
        # A stance computed on the prefix must match the prefix of the stance
        # computed on the whole series: no future bar may influence the past.
        np.testing.assert_allclose(part, full[:cut], err_msg=f"lookahead in {rule.id}")


# --------------------------------------------------------------------------- #
# 3. degenerate conjunctions
# --------------------------------------------------------------------------- #
def test_degenerate_rule_is_rejected():
    from stocklab import indicators

    df = _frame()
    feats = indicators.build_features(df)
    arrs = {
        "labels": np.zeros(len(df)),
        "fwd_end": np.zeros(len(df)),
        "fwd_max": np.zeros(len(df)),
        "fwd_min": np.zeros(len(df)),
        "dtt": np.zeros(len(df)),
    }
    settings = {
        "validation": {"n_folds": 5, "embargo_days": 21, "min_train_bars": 120, "min_oos_signals": 3},
        "labeling": {"horizon_days": 21, "move_threshold": 0.15},
    }
    # adx14 > -1e9 is true on essentially every bar: the rule is a rename of the
    # second predicate, so it must not consume a hypothesis slot.
    degenerate = D.Rule(1, (D.Pred("adx14", "gt", -1e9), D.Pred("close_z20", "lt", -1.5)))
    res = D.evaluate_rule(degenerate, feats, arrs, settings, {"bull": 0.3, "bear": 0.2})
    assert res is not None and res.get("rejected") == "degenerate_condition"


# --------------------------------------------------------------------------- #
# 4. multiplicity correction
# --------------------------------------------------------------------------- #
def test_bh_controls_the_expected_share():
    pvals = [0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216]
    mask = D.benjamini_hochberg(pvals, q=0.10)
    # Step-up walk with q*i/m = 0.01,0.02,...,0.10: the last rank that satisfies
    # p_i <= q*i/m is rank 6 (0.06 <= 0.06); rank 7 (0.074 > 0.07) fails. All
    # ranks up to the largest passing rank are rejected, so 6 survive - the same
    # answer as R's p.adjust(p, "BH").
    assert sum(mask) == 6
    assert all(mask[:6])
    assert not any(mask[6:])


def test_bh_is_monotone_in_pvalue():
    pvals = [0.5, 0.02, 0.3, 0.001]
    mask = D.benjamini_hochberg(pvals, q=0.10)
    assert mask[3] and mask[1]
    assert not mask[0]


def test_binom_sf_matches_known_values():
    # P(X>=8 | n=10, p=0.4) = 0.01229...
    assert abs(D.binom_sf(8, 10, 0.4) - 0.012294) < 1e-5
    assert D.binom_sf(0, 10, 0.4) == 1.0
    assert D.binom_sf(11, 10, 0.4) == 0.0


# --------------------------------------------------------------------------- #
# 5. shadow layer: statistics nominate, live evidence promotes
# --------------------------------------------------------------------------- #
def test_shadow_promotion_requires_live_evidence(tmp_path, monkeypatch):
    """A statistically significant rule must still earn its promotion.

    Fabricated shadow records are used deliberately: this test checks the
    promotion *mechanism* (8+ resolved, precision floor, Wilson floor), not the
    quality of any particular rule.
    """
    from stocklab import store

    symbol = "AAOI"
    df = store.read_daily(symbol)
    assert not df.empty

    rule = D.Rule(1, (D.Pred("close_z20", "lt", -1.5), D.Pred("vol_ratio", "gt", 1.8)))
    good_key = f"{symbol}::{rule.id}"
    bad_rule = D.Rule(-1, (D.Pred("close_z20", "gt", 1.5), D.Pred("vol_ratio", "gt", 1.8)))
    bad_key = f"{symbol}::{bad_rule.id}"

    shadow_doc = {
        "rules": {
            good_key: {"symbol": symbol, "rule_id": rule.id, "rule": rule.to_dict(), "status": "shadow",
                       "registered_at": "2026-01-01T00:00:00+00:00",
                       "discovery": {"precision": 0.7, "lift": 1.6, "fold_consistency": 0.8}, "live": {}},
            bad_key: {"symbol": symbol, "rule_id": bad_rule.id, "rule": bad_rule.to_dict(), "status": "shadow",
                      "registered_at": "2026-01-01T00:00:00+00:00",
                      "discovery": {"precision": 0.7, "lift": 1.6, "fold_consistency": 0.8}, "live": {}},
        }
    }
    shadow_path = tmp_path / "shadow.yaml"
    shadow_path.write_text(__import__("yaml").safe_dump(shadow_doc), encoding="utf-8")
    log_path = tmp_path / "signals.jsonl"

    # Eight records that certainly hit (price 20% under the forward high) and
    # eight that certainly miss (price 30% above it).
    dates = [d for d in df["date"].iloc[200:280:10]][:8]
    rows = []
    for d in dates:
        idx = int(df.index[df["date"] == d][0])
        fut = df.iloc[idx + 1 : idx + 22]
        if len(fut) < 21:
            continue
        hi = float(fut["high"].max())
        rows.append({"key": good_key, "date": str(d.date()), "symbol": symbol, "rule_id": rule.id,
                     "direction": 1, "price": hi / 1.20})
        rows.append({"key": bad_key, "date": str(d.date()), "symbol": symbol, "rule_id": bad_rule.id,
                     "direction": 1, "price": hi * 1.30})
    log_path.write_text("\n".join(__import__("json").dumps(r) for r in rows) + "\n", encoding="utf-8")

    captured = {}
    monkeypatch.setattr(D, "SHADOW_PATH", shadow_path)
    monkeypatch.setattr(D, "SHADOW_LOG", log_path)
    monkeypatch.setattr(store, "read_registry", lambda: {"version": 1, "symbols": {}})
    monkeypatch.setattr(store, "write_registry", lambda reg: captured.setdefault("reg", reg))

    result = D.audit_shadow(horizon=21, threshold=0.15, promote=True)

    assert good_key in result["promoted"], result
    assert bad_key in result["dropped"], result
    assert captured["reg"]["symbols"][symbol]["status"] == "active"
    assert captured["reg"]["symbols"][symbol]["strategy"] == rule.id
    # Promoted on live evidence, not on the discovery numbers.
    assert captured["reg"]["symbols"][symbol]["verdict"] == "promoted:discovery+shadow"


# --------------------------------------------------------------------------- #
# catalogue expansion (2026-11-13): new features, benchmark alignment, replication
# --------------------------------------------------------------------------- #
def test_streak_counts_consecutive_directions():
    from stocklab.indicators import streak
    import pandas as pd

    closes = pd.Series([10, 11, 12, 13, 12, 11, 10, 10, 11])
    up = streak(1, closes)
    dn = streak(-1, closes)
    assert up.tolist() == [0, 1, 2, 3, 0, 0, 0, 0, 1]
    assert dn.tolist() == [0, 0, 0, 0, 1, 2, 3, 0, 0]


def test_catalogue_expanded_with_new_features():
    from stocklab import discovery

    full = discovery.catalogue()
    feats = {p.feature for r in full for p in r.preds}
    for f in ("rs_spy21", "rs_spy63", "corr_spy63", "down_streak", "up_streak",
              "atr_norm_roc5", "rvol_pct63", "bb_width_rank252", "vol_trend"):
        assert f in feats, f
    assert len(full) > 600  # was 240 pre-expansion
    # seeded sampling is deterministic and bounded
    a = discovery.generate_rules(200, 200)
    b = discovery.generate_rules(200, 200)
    assert [r.id for r in a] == [r.id for r in b]
    assert len(a) == 400


def test_build_features_benchmark_alignment():
    import numpy as np
    import pandas as pd
    from stocklab.indicators import build_features

    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2024-01-01", periods=400)
    px = pd.Series(100 * np.cumprod(1 + rng.normal(0.001, 0.02, 400)), index=dates)
    df = pd.DataFrame({"date": dates, "open": px, "high": px * 1.01, "low": px * 0.99,
                       "close": px, "volume": 1e6, "adj_close": px})
    # benchmark tracks the same calendar exactly
    bpx = pd.Series(400 * np.cumprod(1 + rng.normal(0.0005, 0.01, 400)), index=dates)
    bench = pd.DataFrame({"date": dates, "close": bpx})

    f = build_features(df, bench)
    g = build_features(df)
    for col in ("rs_spy21", "rs_spy63", "corr_spy63"):
        assert col in f.columns and col in g.columns
        assert f[col].notna().sum() > 200          # aligned: real values
        assert g[col].isna().all()                 # no bench: stable NaN columns


def test_replication_channel_groups_correlated_gate_passers(monkeypatch):
    import numpy as np
    import pandas as pd
    from stocklab import discovery

    dates = pd.bdate_range("2024-01-01", periods=300)
    base = np.random.default_rng(3).normal(0, 0.02, 300)
    series = {
        "AAA": pd.Series(100 * np.cumprod(1 + base), index=dates),
        "BBB": pd.Series(100 * np.cumprod(1 + base * 0.98 + 0.0001), index=dates),  # highly correlated
        "CCC": pd.Series(100 * np.cumprod(1 + np.random.default_rng(9).normal(0, 0.02, 300)), index=dates),
    }
    monkeypatch.setattr(discovery, "_ret_series", lambda sym, cache: series.get(sym))

    def t(sym):
        return {"rule_id": "disc_x", "symbol": sym, "n": 12, "precision": 0.7, "wilson_lb": 0.5}

    groups = discovery._replication_channel([t("AAA"), t("BBB"), t("CCC")])
    assert len(groups) == 1
    assert set(groups[0]["symbols"]) == {"AAA", "BBB"}
    assert groups[0]["pair_corr"] >= 0.5
    assert groups[0]["combined_n"] == 24

    # a rule passing on two uncorrelated names does not replicate
    groups2 = discovery._replication_channel([t("AAA"), t("CCC")])
    assert groups2 == []
