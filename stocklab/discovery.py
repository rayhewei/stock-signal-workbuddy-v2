"""Autonomous strategy discovery.

The hand-written library in `strategies.py` explores 15 families. This module
explores the *composition space* those families never enumerate: conjunctions of
causal predicates ("setup AND regime AND confirmation"), mirrored for both sides.
Nothing here invents new mathematics - it systematically searches combinations a
human would not bother to write by hand, and then submits every candidate to the
same validation protocol as the core library.

Four constraints make "autonomous" safe rather than self-deceiving:

1.  **Deterministic generation.** Rules come from a seeded sample over a sorted
    catalogue, so the same seed reproduces the same candidate set. Without this,
    every run would be a fresh lottery and nothing would be falsifiable.
2.  **Identical validation.** Each rule goes through the same nested purged
    walk-forward, event scoring, and Wilson bound as the core library. A
    discovered rule gets no discount for being new.
3.  **Multiplicity correction.** H rules x S symbols = H*S tests per run. Raw
    precision at that scale is meaningless, so survivors must also pass
    Benjamini-Hochberg FDR control (q=0.10) against a direction-matched null.
    The expected share of false discoveries among promoted rules is bounded.
4.  **Shadow period.** A statistically significant rule is NOT allowed to alert.
    It enters a shadow registry, paper-trades silently for 21-day horizons, and
    only becomes live after accumulating independent live evidence. Discovery
    proposes; reality promotes.

The split matters: statistics can select, but only out-of-sample *time* can
confirm. That is why the shadow layer exists at all.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd
import yaml

from . import backtest, earnings as earnings_mod, indicators, labeling, paths, store
from .research import load_settings, null_precision

SHADOW_PATH = paths.CONFIG_DIR / "discovery_shadow.yaml"
DISCOVERY_DIR = paths.DATA_DIR / "_reports" / "discovery"
SHADOW_LOG = paths.DATA_DIR / "shadow" / "signals.jsonl"

DEFAULT_SEED = 20261111
FDR_Q = 0.10
MIN_FOLD_CONSISTENCY = 0.60
PROMOTE_MIN_SHADOW_N = 8
PROMOTE_SHADOW_PRECISION = 0.60
DROP_SHADOW_PRECISION = 0.45


# --------------------------------------------------------------------------- #
# predicate + rule DSL
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Pred:
    """A single causal test on a feature column: feature OP value."""

    feature: str
    op: str  # "gt" | "lt"
    value: float

    def mask(self, feats: pd.DataFrame) -> pd.Series:
        col = feats[self.feature]
        out = col > self.value if self.op == "gt" else col < self.value
        return out.fillna(False)

    def describe(self) -> str:
        sym = ">" if self.op == "gt" else "<"
        return f"{self.feature}{sym}{self.value + 0.0:g}"  # +0.0 folds -0.0 into 0

    def to_dict(self) -> dict:
        return {"f": self.feature, "op": self.op, "v": self.value + 0.0}


@dataclass(frozen=True)
class Rule:
    """Conjunction of predicates, held as a one-sided stance while all hold."""

    side: int  # +1 long, -1 short
    preds: tuple[Pred, ...]
    rationale: str = ""

    @property
    def id(self) -> str:
        return "disc_" + hashlib.sha1(self.canonical().encode()).hexdigest()[:10]

    def canonical(self) -> str:
        parts = ",".join(sorted(p.describe() for p in self.preds))
        return f"side={self.side}|{parts}"

    def signal(self, feats: pd.DataFrame) -> pd.Series:
        if not self.preds:
            return pd.Series(0.0, index=feats.index)
        m = self.preds[0].mask(feats)
        for p in self.preds[1:]:
            m &= p.mask(feats)
        return pd.Series(np.where(m.to_numpy(), float(self.side), 0.0), index=feats.index)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "side": self.side,
            "predicates": [p.to_dict() for p in self.preds],
            "rationale": self.rationale,
        }

    @staticmethod
    def from_dict(d: dict) -> "Rule":
        preds = tuple(Pred(p["f"], p["op"], float(p["v"])) for p in d.get("predicates", []))
        return Rule(int(d["side"]), preds, d.get("rationale", ""))


# --------------------------------------------------------------------------- #
# catalogue: direction-symmetric triggers and confirmations
# --------------------------------------------------------------------------- #
# Every entry is (name, Pred, one-line meaning). The bearish mirror is produced
# mechanically by flipping the operator and negating thresholds - a discovered
# short rule is never hand-tuned, which keeps the two sides comparable.
TRIGGERS_BULL: list[tuple[str, Pred, str]] = [
    ("oversold_z20", Pred("close_z20", "lt", -1.5), "20d z-score stretched below"),
    ("oversold_rsi", Pred("rsi14", "lt", 30.0), "RSI oversold"),
    ("bb_low", Pred("bb_pos", "lt", 0.05), "price at lower Bollinger band"),
    ("drop5", Pred("roc5", "lt", -0.06), "5d selloff"),
    ("near_low252", Pred("dist_lo252", "lt", 0.03), "within 3% of 52w low"),
    ("macd_up", Pred("macd_hist", "gt", 0.0), "MACD histogram positive"),
    ("st_up", Pred("st_dir", "gt", 0.0), "Supertrend up"),
    ("gap_up", Pred("gap", "gt", 0.015), "gap up on the open"),
    # 2026-11-13 catalogue expansion: risk-adjusted, streak and cross-sectional setups.
    ("rs_lag", Pred("rs_spy63", "lt", -0.05), "63d relative strength 5pp behind SPY"),
    ("streak_down", Pred("down_streak", "gt", 3.0), "4+ consecutive down closes"),
    ("riskadj_drop", Pred("atr_norm_roc5", "lt", -2.0), "5d selloff worth 2 ATRs, risk-adjusted"),
    ("squeeze_low", Pred("bb_width_rank252", "lt", 0.1), "Bollinger width in its bottom decile (squeeze)"),
]

CONFIRMS_BULL: list[tuple[str, Pred, str]] = [
    ("vol_spike", Pred("vol_ratio", "gt", 1.8), "volume 1.8x its 20d average"),
    ("trend_up", Pred("above200", "gt", 0.0), "above the 200d average"),
    ("adx_trend", Pred("adx14", "gt", 25.0), "directional trend strength"),
    ("calm", Pred("rvol_rank", "lt", 0.5), "realised vol in the lower half of the year"),
    ("obv_up", Pred("obv_slope", "gt", 0.0), "OBV slope positive"),
    # 2026-11-13 catalogue expansion.
    ("rs_turn", Pred("rs_spy21", "gt", 0.0), "21d relative strength ahead of SPY"),
    ("vol_building", Pred("vol_trend", "gt", 0.1), "20d average volume building"),
    ("coupled", Pred("corr_spy63", "gt", 0.5), "63d correlation with SPY above 0.5"),
    ("rvol_quiet", Pred("rvol_pct63", "lt", 0.3), "realised vol low vs the last quarter"),
]

# Confirmation context splits in two. ADX, volume expansion and volatility rank
# are direction-agnostic: a trending, high-volume tape confirms a short as much
# as a long, so mirroring them (`adx14 < 20`, `vol_ratio < 1.2`) would encode a
# claim nobody makes. Only the trend/flow confirmations have a sign to flip.
NEUTRAL_CONFIRMS = {"vol_spike", "adx_trend", "calm", "coupled", "vol_building"}

_MIRROR = {"gt": "lt", "lt": "gt"}

# Mirroring is explicit rather than mechanical. Negating a threshold is only
# correct for signed features; for levels (RSI, band position, binary regime
# flags, percentile ranks) the meaningful complement lives on a different scale,
# and a mechanical negation silently produces rules that are always true
# (`dist_lo252 > -0.03`) or never true (`above200 < 0`) - dead weight that
# inflates the multiplicity count without adding hypotheses.
_LEVEL_MIRROR: dict[str, Any] = {
    "rsi14": lambda p: Pred("rsi14", "gt", 70.0) if p.op == "lt" else Pred("rsi14", "lt", 30.0),
    "bb_pos": lambda p: Pred("bb_pos", "gt", 0.95) if p.op == "lt" else Pred("bb_pos", "lt", 0.05),
    "adx14": lambda p: Pred("adx14", "gt", 25.0) if p.op == "lt" else Pred("adx14", "lt", 20.0),
    "rvol_rank": lambda p: Pred("rvol_rank", "gt", 0.8) if p.op == "lt" else Pred("rvol_rank", "lt", 0.5),
    "vol_ratio": lambda p: Pred("vol_ratio", "gt", 1.8) if p.op == "lt" else Pred("vol_ratio", "lt", 1.2),
    "above200": lambda p: Pred("above200", "lt", 0.5) if p.op == "gt" else Pred("above200", "gt", 0.5),
    "st_dir": lambda p: Pred("st_dir", "lt", 0.0) if p.op == "gt" else Pred("st_dir", "gt", 0.0),
    # near the 52-week low mirrors to near the 52-week high - a different feature
    "dist_lo252": lambda p: Pred("dist_hi252", "gt", -0.03),
    "dist_hi252": lambda p: Pred("dist_lo252", "lt", 0.03),
    # streaks mirror onto each other: consecutive down closes <-> consecutive up closes
    "down_streak": lambda p: Pred("up_streak", "gt", 3.0),
    "up_streak": lambda p: Pred("down_streak", "gt", 3.0),
    # percentile-regime features mirror across the scale
    "bb_width_rank252": lambda p: Pred("bb_width_rank252", "gt", 0.9) if p.op == "lt" else Pred("bb_width_rank252", "lt", 0.1),
    "rvol_pct63": lambda p: Pred("rvol_pct63", "gt", 0.7) if p.op == "lt" else Pred("rvol_pct63", "lt", 0.3),
}


def _mirror(entries: list[tuple[str, Pred, str]]) -> list[tuple[str, Pred, str]]:
    out = []
    for name, p, meaning in entries:
        if name in NEUTRAL_CONFIRMS:
            # Direction-agnostic context: identical on both sides.
            out.append((name, p, meaning))
            continue
        if p.feature in _LEVEL_MIRROR:
            mirrored = _LEVEL_MIRROR[p.feature](p)
        else:
            mirrored = Pred(p.feature, _MIRROR[p.op], -p.value)
        out.append((f"{name}_short", mirrored, f"inverse of: {meaning}"))
    return out


TRIGGERS_BEAR = _mirror(TRIGGERS_BULL)
CONFIRMS_BEAR = _mirror(CONFIRMS_BULL)


def catalogue() -> list[Rule]:
    """Every 2-way and 3-way conjunction the DSL admits, sorted deterministically."""
    rules: list[Rule] = []
    for side, triggers, confirms in (
        (1, TRIGGERS_BULL, CONFIRMS_BULL),
        (-1, TRIGGERS_BEAR, CONFIRMS_BEAR),
    ):
        # 2-way: setup + one confirmation
        for t_name, t_pred, t_meaning in triggers:
            for c_name, c_pred, c_meaning in confirms:
                rules.append(
                    Rule(
                        side,
                        tuple(sorted([t_pred, c_pred], key=lambda p: p.describe())),
                        f"{t_meaning}, confirmed by {c_meaning}",
                    )
                )
        # 3-way: setup + two independent confirmations
        for t_name, t_pred, t_meaning in triggers:
            for i in range(len(confirms)):
                for j in range(i + 1, len(confirms)):
                    c1 = confirms[i][1]
                    c2 = confirms[j][1]
                    rules.append(
                        Rule(
                            side,
                            tuple(sorted([t_pred, c1, c2], key=lambda p: p.describe())),
                            f"{t_meaning}, with {confirms[i][2]} and {confirms[j][2]}",
                        )
                    )
    # The catalogue is built from sorted inputs, but sort by canonical form once
    # more so that seeded sampling never depends on construction order.
    rules.sort(key=lambda r: r.canonical())
    # Two rules can collapse to the same conjunction (e.g. mirrored threshold
    # coincidences); keep the first occurrence only.
    seen: set[str] = set()
    uniq: list[Rule] = []
    for r in rules:
        if r.canonical() in seen:
            continue
        seen.add(r.canonical())
        uniq.append(r)
    return uniq


def generate_rules(n_two_way: int = 216, n_three_way: int = 864, seed: int = DEFAULT_SEED) -> list[Rule]:
    """Seeded sample of the catalogue: reproducible, bounded, auditable.

    A random subset (not the full catalogue) keeps the multiplicity burden
    honest: H is exactly the number of rules we then correct for.
    """
    full = catalogue()
    two = [r for r in full if len(r.preds) == 2]
    three = [r for r in full if len(r.preds) == 3]
    rng = random.Random(seed)
    picked = rng.sample(two, min(n_two_way, len(two))) + rng.sample(three, min(n_three_way, len(three)))
    picked.sort(key=lambda r: r.canonical())
    return picked


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k) for X ~ Binomial(n, p). Exact, log-space, no scipy."""
    if n <= 0:
        return 1.0
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    p = min(max(p, 1e-9), 1 - 1e-9)
    logp, logq = math.log(p), math.log1p(-p)
    total = 0.0
    for i in range(k, n + 1):
        total += math.exp(
            math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * logp + (n - i) * logq
        )
    return float(min(1.0, total))


def benjamini_hochberg(pvals: list[float], q: float = FDR_Q) -> list[bool]:
    """BH step-up: returns a boolean 'significant' mask aligned to the input."""
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    cutoff_rank = 0
    for rank, idx in enumerate(order, start=1):
        if pvals[idx] <= q * rank / m:
            cutoff_rank = rank
    keep = [False] * m
    for rank, idx in enumerate(order, start=1):
        if rank <= cutoff_rank:
            keep[idx] = True
    return keep


# --------------------------------------------------------------------------- #
# cross-symbol replication: a rule validated on correlated names at once
# --------------------------------------------------------------------------- #
REPLICATION_MIN_SYMBOLS = 2
REPLICATION_MIN_CORR = 0.5


def _ret_series(symbol: str, cache: dict[str, pd.Series]) -> pd.Series | None:
    if symbol in cache:
        return cache[symbol]
    try:
        df = store.read_daily(symbol)
        s = pd.Series(df["close"].to_numpy(dtype=float), index=df["date"].to_numpy()) if len(df) else None
    except Exception:  # noqa: BLE001 - a missing bar file disqualifies, not kills
        s = None
    cache[symbol] = s
    return s


def _replication_channel(gate_passers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group gate-passing tests by rule; flag rules that pass on >=2 symbols
    whose daily returns correlate >= REPLICATION_MIN_CORR.

    Returns one row per (rule, cluster): the largest correlated clique found by
    greedy pairing, not all subsets - good enough for evidence, cheap to audit.
    """
    by_rule: dict[str, list[dict[str, Any]]] = {}
    for t in gate_passers:
        by_rule.setdefault(t["rule_id"], []).append(t)

    cache: dict[str, pd.Series | None] = {}
    groups: list[dict[str, Any]] = []
    for rule_id, ts in by_rule.items():
        if len(ts) < REPLICATION_MIN_SYMBOLS:
            continue
        best_syms: list[str] = []
        best_corr = -1.0
        syms = [t["symbol"] for t in ts]
        for i in range(len(syms)):
            a = _ret_series(syms[i], cache)
            if a is None:
                continue
            for j in range(i + 1, len(syms)):
                b = _ret_series(syms[j], cache)
                if b is None:
                    continue
                joined = pd.concat([a, b], axis=1, join="inner").pct_change().dropna()
                if len(joined) < 100:
                    continue
                corr = float(joined.iloc[:, 0].corr(joined.iloc[:, 1]))
                if corr > best_corr:
                    best_corr = corr
                    best_syms = [syms[i], syms[j]]
        if best_syms and best_corr >= REPLICATION_MIN_CORR:
            stats = {t["symbol"]: {"n": t["n"], "precision": round(t["precision"], 4), "wilson_lb": round(t["wilson_lb"], 4)}
                     for t in ts if t["symbol"] in best_syms}
            groups.append({
                "rule_id": rule_id,
                "symbols": best_syms,
                "pair_corr": round(best_corr, 3),
                "per_symbol": stats,
                "combined_n": sum(v["n"] for v in stats.values()),
            })
    groups.sort(key=lambda g: (-g["combined_n"], g["rule_id"]))
    return groups


# --------------------------------------------------------------------------- #
# per-symbol evaluation
# --------------------------------------------------------------------------- #
def _prepare(symbol: str, settings: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, float]] | None:
    df = store.read_daily(symbol)
    if df.empty or len(df) < 400:
        return None
    feats = indicators.build_features(df, store.read_benchmark())
    lab_cfg = settings["labeling"]
    # Same unified suspension mask as the core library: a discovered rule must
    # be scored on the bars where the desk would actually have been allowed to
    # act, and its forward path must not cross a risk-event window.
    from . import suspension

    blocked = None
    if suspension.research_aware(settings):
        try:
            blocked = suspension.mask(df["date"], symbol, settings)
        except Exception:  # noqa: BLE001
            blocked = None
    labels_df = labeling.forward_labels(
        feats["close"],
        horizon=int(lab_cfg["horizon_days"]),
        threshold=float(lab_cfg["move_threshold"]),
        mode=str(lab_cfg["direction_rule"]),
        blocked=blocked,
    )
    # Direction-matched base rates are per symbol, not per rule: compute once.
    summary = labeling.label_summary(labels_df)
    arrs = {
        "labels": labels_df["label"].to_numpy(dtype=float),
        "fwd_end": labels_df["fwd_end"].to_numpy(dtype=float),
        "fwd_max": labels_df["fwd_max"].to_numpy(dtype=float),
        "fwd_min": labels_df["fwd_min"].to_numpy(dtype=float),
        "dtt": labels_df["days_to_target"].to_numpy(dtype=float),
        "blocked": blocked,
    }
    rates = {
        "bull": float(summary.get("bull_rate", 0.0)),
        "bear": float(summary.get("bear_rate", 0.0)),
    }
    return feats, arrs, rates


def evaluate_rule(
    rule: Rule,
    feats: pd.DataFrame,
    arrs: dict[str, np.ndarray],
    settings: dict[str, Any],
    rates: dict[str, float],
) -> dict[str, Any] | None:
    """One rule, one symbol: identical walk-forward protocol to the core library."""
    val = settings["validation"]
    # Degenerate conjunctions carry no hypothesis: a predicate that is true on
    # >95% (or false on >99.5%) of bars silently reduces the rule to a rename of
    # its neighbours while still consuming an FDR slot.
    for p in rule.preds:
        rate = float(p.mask(feats).mean())
        if rate > 0.95 or rate < 0.005:
            return {"rule_id": rule.id, "rejected": "degenerate_condition", "coverage": round(rate, 4)}
    sig = rule.signal(feats).to_numpy(dtype=float)
    bundles = {rule.id: {"{}": {"params": rule.to_dict(), "signal": sig}}}
    res = backtest.walk_forward_select(
        bundles,
        arrs["labels"],
        arrs["fwd_end"],
        arrs["fwd_max"],
        arrs["fwd_min"],
        arrs["dtt"],
        n_folds=int(val["n_folds"]),
        embargo=int(val["embargo_days"]),
        min_train=int(val["min_train_bars"]),
        min_train_events=4,
        blocked=arrs.get("blocked"),
    )
    r = res.get(rule.id)
    if r is None:
        return None
    oos = r.oos
    if oos.get("n", 0) < int(val["min_oos_signals"]):
        return {"rule_id": rule.id, "n": int(oos.get("n", 0)), "rejected": "min_oos_signals"}

    p0 = null_precision(oos.get("bull_share", 0.5), rates["bull"], rates["bear"])
    p_value = binom_sf(int(oos["hits"]), int(oos["n"]), p0)
    # Fold consistency replaces param stability: a discovered rule has one
    # parameterisation, so "did it hold across folds" is the available stability
    # signal.
    fold_prec = [f.get("test_precision", 0.0) for f in r.folds if f.get("test_n", 0) > 0]
    consistency = float(np.mean([fp > p0 for fp in fold_prec])) if fold_prec else 0.0

    return {
        "rule_id": rule.id,
        "rule": rule.to_dict(),
        "sig_hash": hashlib.sha1(np.sign(sig).astype(np.int8).tobytes()).hexdigest()[:12],
        "n": int(oos["n"]),
        "hits": int(oos["hits"]),
        "precision": round(float(oos["precision"]), 4),
        "wilson_lb": round(float(oos["wilson_lb"]), 4),
        "lift": round(float(oos["precision"]) / p0, 3) if p0 > 0 else 0.0,
        "p_value": p_value,
        "null_precision": round(float(p0), 4),
        "fold_consistency": round(consistency, 3),
        "folds": r.folds,
        "folds_hit": len(fold_prec),
    }


def _overlaps_existing(rule: Rule, feats: pd.DataFrame, existing_sigs: list[np.ndarray]) -> float:
    """Max agreement with the core library's default rules.

    A discovered rule that is 98% the same stance series as an existing family is
    not a discovery - it is a rename. Agreement is measured on non-flat bars.
    """
    s = rule.signal(feats).to_numpy(dtype=float)
    best = 0.0
    for e in existing_sigs:
        m = (s != 0) & (e != 0)
        if m.sum() < 30:
            continue
        agree = float(np.mean(np.sign(s[m]) == np.sign(e[m])))
        best = max(best, agree)
    return round(best, 3)


def _existing_default_signals(feats: pd.DataFrame) -> list[np.ndarray]:
    """Default-parameter stance of every hand-written family (overlap baseline)."""
    from . import strategies

    out: list[np.ndarray] = []
    for spec in strategies.SPECS:
        try:
            params = spec.candidates()[0]
            out.append(np.nan_to_num(np.asarray(strategies.signal_for(spec.name, params, feats), dtype=float), nan=0.0))
        except Exception:  # noqa: BLE001
            continue
    return out


# --------------------------------------------------------------------------- #
# discovery run
# --------------------------------------------------------------------------- #
def discover(
    symbols: list[str] | None = None,
    seed: int = DEFAULT_SEED,
    n_two_way: int = 216,
    n_three_way: int = 864,
    q: float = FDR_Q,
    register: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    """Search the composition space, correct for multiplicity, register shadows.

    Symbols default to the live+watch registry: those are the only names with
    daily data coverage, and a discovery without daily data cannot be shadowed.
    """
    settings = load_settings()
    val = settings["validation"]
    if symbols is None:
        reg = store.read_registry()
        symbols = [s for s, e in (reg.get("symbols") or {}).items() if e.get("status") in {"active", "watch"}]

    rules = generate_rules(n_two_way, n_three_way, seed)
    tests: list[dict[str, Any]] = []
    prep: dict[str, tuple[pd.DataFrame, dict[str, np.ndarray], dict[str, float]]] = {}
    overlap_base: dict[str, list[np.ndarray]] = {}

    for sym in symbols:
        p = _prepare(sym, settings)
        if p is None:
            continue
        prep[sym] = p
        overlap_base[sym] = _existing_default_signals(p[0])
        for rule in rules:
            res = evaluate_rule(rule, p[0], p[1], settings, p[2])
            if res is None or res.get("rejected"):
                continue
            res["symbol"] = sym
            tests.append(res)

    # --- multiplicity: one FDR correction across every (symbol, rule) test ---
    passed_fdr = benjamini_hochberg([t["p_value"] for t in tests], q) if tests else []
    for t, ok in zip(tests, passed_fdr):
        t["fdr_significant"] = bool(ok)

    def _gates(t: dict) -> dict[str, dict]:
        return {
            "min_oos_signals": {"pass": t["n"] >= int(val["min_oos_signals"]), "value": t["n"]},
            "min_oos_precision": {"pass": t["precision"] >= float(val["min_oos_precision"]), "value": t["precision"]},
            "min_wilson_lower_bound": {
                "pass": t["wilson_lb"] >= float(val["min_wilson_lower_bound"]),
                "value": t["wilson_lb"],
            },
            "min_lift_vs_base_rate": {"pass": t["lift"] >= float(val["min_lift_vs_base_rate"]), "value": t["lift"]},
            "fold_consistency": {"pass": t["fold_consistency"] >= MIN_FOLD_CONSISTENCY, "value": t["fold_consistency"]},
            "fdr_significant": {"pass": bool(t.get("fdr_significant")), "value": round(t["p_value"], 6)},
        }

    survivors: list[dict[str, Any]] = []
    seen_signals: set[str] = set()
    for t in tests:
        g = _gates(t)
        t["gates"] = g
        t["passed_all"] = all(v["pass"] for v in g.values())
        if not t["passed_all"]:
            continue
        # Two different predicate sets can produce the identical stance series
        # (a confirmation that never binds adds nothing). Keep one, or a single
        # insight would occupy several shadow slots and inflate the survivor count.
        sig_key = f"{t['symbol']}::{t.get('sig_hash')}"
        if sig_key in seen_signals:
            t["duplicate_signal"] = True
            continue
        seen_signals.add(sig_key)
        rule = Rule.from_dict(t["rule"])
        t["overlap_existing"] = _overlaps_existing(rule, prep[t["symbol"]][0], overlap_base[t["symbol"]])
        # A near-duplicate of a hand-written family is reported but never shadowed.
        t["novel"] = t["overlap_existing"] < 0.90
        if t["novel"]:
            survivors.append(t)

    # --- cross-symbol replication channel (2026-11-13) ---
    # A rule that clears every gate on TWO symbols whose daily returns move
    # together (corr >= 0.5) has been validated on independent samples from the
    # same economic regime - the strongest evidence this pipeline can produce
    # without waiting for live time. Replicated rules may shadow even when they
    # duplicate a hand-written family (novel=False): the replication itself is
    # the new information.
    gate_passers = [t for t in tests if t.get("passed_all") and not t.get("duplicate_signal")]
    replicated_groups = _replication_channel(gate_passers)
    replicated_keys = {(g["rule_id"], s) for g in replicated_groups for s in g["symbols"]}
    for t in gate_passers:
        if (t["rule_id"], t["symbol"]) in replicated_keys:
            t["replicated"] = True
            if not t.get("novel"):
                survivors.append(t)

    survivors.sort(key=lambda t: (t["wilson_lb"], t["precision"], t["n"]), reverse=True)

    def _per_symbol_best() -> list[dict[str, Any]]:
        """Best hypothesis per symbol, so a zero-survivor run is still auditable.

        Without this a batch of 300+ names reports "0 discoveries" and the reader
        cannot tell whether the space was searched or simply not reached. Ranked
        by Wilson lower bound, which is the gate that actually decides.
        """
        floor = int(val["min_oos_signals"])
        best: dict[str, dict[str, Any]] = {}
        for t in tests:
            if t["n"] < floor:
                continue
            cur = best.get(t["symbol"])
            if cur is None or (t["wilson_lb"], t["precision"]) > (cur["wilson_lb"], cur["precision"]):
                best[t["symbol"]] = t
        rows = []
        for sym, t in sorted(best.items(), key=lambda kv: (-kv[1]["wilson_lb"], kv[0])):
            preds = []
            for p in t["rule"]["predicates"]:
                op = ">" if p["op"] == "gt" else "<"
                preds.append(f'{p["f"]}{op}{p["v"]:g}')
            rows.append(
                {
                    "symbol": sym,
                    "rule_id": t["rule_id"],
                    "side": t["rule"]["side"],
                    "predicates": preds,
                    "n": t["n"],
                    "precision": round(t["precision"], 4),
                    "wilson_lb": round(t["wilson_lb"], 4),
                    "lift": t["lift"],
                    "p_value": t["p_value"],
                    "fold_consistency": t["fold_consistency"],
                    "fdr_significant": bool(t.get("fdr_significant")),
                    "passed_all": bool(t.get("passed_all")),
                }
            )
        return rows

    DISCOVERY_DIR.mkdir(parents=True, exist_ok=True)
    run_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    report = {
        "generated_at": run_at,
        "seed": seed,
        "rules_tested": len(rules),
        "symbols_tested": len(prep),
        "hypotheses": len(tests),
        "fdr_q": q,
        "fdr_significant": int(sum(1 for t in tests if t.get("fdr_significant"))),
        "passed_all_gates": int(sum(1 for t in tests if t.get("passed_all"))),
        "novel_survivors": sum(1 for s in survivors if s.get("novel")),
        "replicated_survivors": sum(1 for s in survivors if s.get("replicated")),
        "survivors_total": len(survivors),
        "survivors": survivors,
        "per_symbol_best": _per_symbol_best(),
        "near_duplicates": [
            {k: t[k] for k in ("symbol", "rule_id", "precision", "n", "overlap_existing")}
            for t in tests
            if t.get("passed_all") and not t.get("novel")
        ],
        "replicated": replicated_groups,
        "top_rejected": sorted(
            [t for t in tests if not t.get("passed_all")],
            key=lambda t: t["wilson_lb"],
            reverse=True,
        )[:10],
        "catalogue_size": {"two_way": sum(1 for r in catalogue() if len(r.preds) == 2),
                           "three_way": sum(1 for r in catalogue() if len(r.preds) == 3)},
    }
    (DISCOVERY_DIR / "latest.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")

    if register and survivors:
        n_new = register_shadow(survivors, run_at)
        report["shadow_registered"] = n_new
    elif register:
        report["shadow_registered"] = 0

    store.log_line(
        f"discover: rules={len(rules)} symbols={len(prep)} tests={len(tests)} "
        f"fdr={report['fdr_significant']} gates={report['passed_all_gates']} "
        f"novel={report['novel_survivors']} replicated={report['replicated_survivors']}"
    )
    if verbose:
        print(
            f"discover: {len(rules)} rules x {len(prep)} symbols = {len(tests)} tests | "
            f"FDR-significant {report['fdr_significant']} | gates {report['passed_all_gates']} | "
            f"survivors {len(survivors)} (novel {report['novel_survivors']}, replicated-only {report['replicated_survivors']})"
        )
        for t in survivors[:5]:
            print(
                f"  {t['symbol']:5s} {t['rule_id']} prec={t['precision']:.1%} n={t['n']} "
                f"wilson={t['wilson_lb']:.1%} lift={t['lift']:.2f} p={t['p_value']:.2e} "
                f"overlap={t['overlap_existing']:.2f}"
            )
    return report


# --------------------------------------------------------------------------- #
# shadow registry: statistics can nominate, only live time can promote
# --------------------------------------------------------------------------- #
def read_shadow() -> dict[str, Any]:
    if not SHADOW_PATH.exists():
        return {"rules": {}}
    return yaml.safe_load(SHADOW_PATH.read_text(encoding="utf-8")) or {"rules": {}}


def _write_shadow(doc: dict[str, Any]) -> None:
    SHADOW_PATH.write_text(yaml.safe_dump(doc, sort_keys=False), encoding="utf-8")


def register_shadow(survivors: list[dict[str, Any]], run_at: str, max_new: int = 8) -> int:
    """Add at most `max_new` new shadow rules per run (top by lower bound)."""
    doc = read_shadow()
    rules = doc.setdefault("rules", {})
    added = 0
    for t in survivors:
        if added >= max_new:
            break
        key = f"{t['symbol']}::{t['rule_id']}"
        if key in rules:
            continue
        rules[key] = {
            "symbol": t["symbol"],
            "rule_id": t["rule_id"],
            "rule": t["rule"],
            "status": "shadow",
            "registered_at": run_at,
            "discovery": {
                "n": t["n"],
                "hits": t["hits"],
                "precision": t["precision"],
                "wilson_lb": t["wilson_lb"],
                "lift": t["lift"],
                "p_value": t["p_value"],
                "fold_consistency": t["fold_consistency"],
                "overlap_existing": t["overlap_existing"],
                "replicated": bool(t.get("replicated")),
            },
            "live": {"signals": 0, "resolved": 0, "hits": 0, "precision": None, "wilson_lb": None},
        }
        added += 1
    if added:
        _write_shadow(doc)
    return added


def shadow_scan(day: str | None = None) -> dict[str, Any]:
    """Silently record shadow signals. Nothing here can page the user."""
    doc = read_shadow()
    rules = {k: v for k, v in (doc.get("rules") or {}).items() if v.get("status") == "shadow"}
    if not rules:
        return {"scanned": 0, "new_signals": 0}

    SHADOW_LOG.parent.mkdir(parents=True, exist_ok=True)
    existing: set[str] = set()
    if SHADOW_LOG.exists():
        for line in SHADOW_LOG.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
                existing.add(f"{rec['key']}::{rec['date']}")
            except Exception:  # noqa: BLE001
                continue

    new_rows: list[dict[str, Any]] = []
    blackout_skipped = 0
    today = day or dt.date.today().isoformat()
    for key, entry in rules.items():
        sym = entry["symbol"]
        try:
            df = store.read_daily(sym)
        except Exception:  # noqa: BLE001
            continue
        if df.empty or len(df) < 260:
            continue
        feats = indicators.build_features(df, store.read_benchmark())
        sig = Rule.from_dict(entry["rule"]).signal(feats)
        if len(sig) < 2:
            continue
        last, prev = float(sig.iloc[-1]), float(sig.iloc[-2])
        if last == 0 or last == prev:
            continue
        bar_day = str(df["date"].iloc[-1].date())
        if f"{key}::{bar_day}" in existing:
            continue
        # Shadow evidence must survive the same standard as live alerts: a
        # signal born inside a risk-event window (earnings OR circuit breaker)
        # is calendar noise, not rule skill, and letting it into the log would
        # inflate live precision the same way it inflates research precision.
        try:
            from . import suspension

            if suspension.info(sym, bar_day) is not None:
                blackout_skipped += 1
                continue
        except Exception:  # noqa: BLE001 - gate failure must not kill the scan
            pass
        new_rows.append(
            {
                "key": key,
                "date": bar_day,
                "symbol": sym,
                "rule_id": entry["rule_id"],
                "direction": int(last),
                "price": float(df["close"].iloc[-1]),
                "recorded_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            }
        )

    if new_rows:
        with open(SHADOW_LOG, "a", encoding="utf-8") as fh:
            for row in new_rows:
                fh.write(json.dumps(row) + "\n")
        store.log_line(f"shadow_scan {today}: {len(new_rows)} new shadow signals")
    if blackout_skipped:
        store.log_line(f"shadow_scan {today}: {blackout_skipped} signals withheld (trend suspension window)")
    return {"scanned": len(rules), "new_signals": len(new_rows), "blackout_skipped": blackout_skipped}


def _resolve_shadow(rec: dict[str, Any], horizon: int, threshold: float) -> bool | None:
    """Did the shadow signal reach its target within the horizon? None = pending."""
    try:
        df = store.read_daily(rec["symbol"])
    except Exception:  # noqa: BLE001
        return None
    if df.empty:
        return None
    day = pd.Timestamp(rec["date"])
    hits = df.index[df["date"] == day]
    if len(hits) == 0:
        return None
    i0 = int(hits[0])
    future = df.iloc[i0 + 1 : i0 + 1 + horizon]
    if len(future) < horizon:
        return None
    entry = float(rec["price"])
    d = int(rec["direction"])
    rel_high = float(future["high"].max()) / entry - 1
    rel_low = float(future["low"].min()) / entry - 1
    return bool(rel_high >= threshold) if d > 0 else bool(rel_low <= -threshold)


def audit_shadow(horizon: int | None = None, threshold: float | None = None, promote: bool = True) -> dict[str, Any]:
    """Resolve shadow signals; promote or drop rules on live evidence."""
    settings = load_settings()
    horizon = int(horizon or settings["labeling"]["horizon_days"])
    threshold = float(threshold or settings["labeling"]["move_threshold"])
    doc = read_shadow()
    rules = doc.get("rules") or {}
    if not rules:
        return {"resolved": 0, "promoted": [], "dropped": []}

    outcomes: dict[str, list[bool]] = {}
    if SHADOW_LOG.exists():
        for line in SHADOW_LOG.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            key = rec.get("key")
            if key not in rules:
                continue
            if rec.get("resolved") is not None:
                outcomes.setdefault(key, []).append(bool(rec["resolved"]))
                continue
            verdict = _resolve_shadow(rec, horizon, threshold)
            if verdict is not None:
                outcomes.setdefault(key, []).append(verdict)

    promoted: list[str] = []
    dropped: list[str] = []
    for key, entry in rules.items():
        if entry.get("status") != "shadow":
            continue
        res = outcomes.get(key, [])
        n = len(res)
        hits = sum(res)
        entry["live"] = {
            "signals": int(n),
            "resolved": int(n),
            "hits": int(hits),
            "precision": round(hits / n, 4) if n else None,
            "wilson_lb": round(backtest.wilson_lower_bound(hits, n), 4) if n else None,
        }
        if n >= PROMOTE_MIN_SHADOW_N:
            prec = hits / n
            if prec >= PROMOTE_SHADOW_PRECISION and backtest.wilson_lower_bound(hits, n) >= 0.45:
                entry["status"] = "promoted"
                entry["promoted_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
                promoted.append(key)
            elif prec < DROP_SHADOW_PRECISION:
                entry["status"] = "dropped"
                entry["dropped_at"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
                dropped.append(key)

    _write_shadow(doc)

    if promote and promoted:
        reg = store.read_registry()
        reg.setdefault("symbols", {})
        for key in promoted:
            entry = rules[key]
            reg["symbols"][entry["symbol"]] = {
                "status": "active",
                "strategy": entry["rule_id"],
                "params": entry["rule"],
                "oos": {
                    "n": entry["live"]["resolved"],
                    "hits": entry["live"]["hits"],
                    "precision": entry["live"]["precision"],
                    "wilson_lb": entry["live"]["wilson_lb"],
                    "bull_share": 1.0 if entry["rule"]["side"] > 0 else 0.0,
                },
                "lift": entry["discovery"].get("lift"),
                "param_stability": entry["discovery"].get("fold_consistency"),
                "verdict": "promoted:discovery+shadow",
                "source": "discovery",
                "live_audit": {"signals": entry["live"]["resolved"], "hits": entry["live"]["hits"], "last_checked": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
            }
        store.write_registry(reg)
        store.log_line(f"shadow promoted to live: {promoted}")

    return {"resolved": sum(len(v) for v in outcomes.values()), "promoted": promoted, "dropped": dropped}


# --------------------------------------------------------------------------- #
# dispatch used by signals.py for promoted discovery rules
# --------------------------------------------------------------------------- #
def signal_from_params(params: dict[str, Any], features: pd.DataFrame) -> pd.Series:
    """Render a stored discovery rule. `params` is the rule definition itself."""
    rule = Rule.from_dict(params)
    s = rule.signal(features)
    return s.replace([np.inf, -np.inf], np.nan).fillna(0).clip(-1, 1)
