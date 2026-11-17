"""Backtest and validation engine.

The validation protocol is the part that matters. It is built to be *hard to fool*:

1.  **Event scoring, not bar scoring.** Only stance transitions are scored, so a
    strategy cannot farm precision by sitting in one direction for months.
2.  **Nested purged walk-forward.** Parameters are selected using only data before
    the test block, with an embargo of at least the label horizon. A label at bar
    *t* consumes prices up to *t+21*; if *t+21* reaches the test block, that bar is
    purged from training. Without this the model literally trains on the answer.
    Selection happens *inside* each fold - never across the whole sample.
3.  **Wilson lower bound.** Reported precision is paired with its 95% lower
    confidence bound. 3/3 looks like 100% but its lower bound is ~44%.
4.  **Lift over base rate.** A 60% hit rate means nothing if 60% of all months
    contain a 15% move anyway.
5.  **Overfit reference.** The engine also reports the best *in-sample* precision
    it found. The gap between that and out-of-sample performance is the honest
    measure of how much of a backtest is illusion - which is exactly the number a
    "100% accuracy" claim is built on.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def wilson_lower_bound(hits: int, n: int, z: float = 1.96) -> float:
    """95% Wilson score interval lower bound. Honest uncertainty for small n."""
    if n <= 0:
        return 0.0
    phat = hits / n
    denom = 1 + z * z / n
    centre = phat + z * z / (2 * n)
    margin = z * math.sqrt((phat * (1 - phat) + z * z / (4 * n)) / n)
    return max(0.0, (centre - margin) / denom)


def extract_events(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indices and directions where the stance flips into a non-zero state."""
    s = np.nan_to_num(np.asarray(signal, dtype=float), nan=0.0)
    if s.size == 0:
        return np.array([], dtype=int), np.array([], dtype=float)
    prev = np.concatenate([[0.0], s[:-1]])
    mask = (s != 0) & (s != prev)
    return np.flatnonzero(mask), s[mask]


def score_events(
    idx: np.ndarray,
    direction: np.ndarray,
    labels: np.ndarray,
    fwd_end: np.ndarray,
    fwd_max: np.ndarray,
    fwd_min: np.ndarray,
    days_to_target: np.ndarray,
    lo: int = 0,
    hi: int | None = None,
    blocked: np.ndarray | None = None,
    fast_days: int = 21,
    cat_specs: list[dict] | None = None,
    cat_dtt: np.ndarray | None = None,
) -> dict:
    """Score events restricted to bars in [lo, hi). Unresolved labels are dropped.

    `blocked` (boolean, one entry per bar) removes events whose trigger bar
    sits in a blackout window - offline mirror of the live rule that a new
    stance is never announced there. An excluded event is not evidence in
    either direction: not a hit, not a miss, not even a sample.

    `fast_days` splits HITS by resolution speed: days_to_target <= fast_days
    is FAST, (fast_days, horizon] is SLOW. Misses belong to neither bucket;
    rates are computed against all resolved signals so fast_rate + slow_rate
    <= precision.

    `cat_specs` / `cat_dtt` compute the CONFIGURED speed categories (e.g.
    +-11% within 5 days, +-15% within 15 days). cat_dtt has shape
    (n_specs, n_bars, 2): [spec, bar, 0] = days to +threshold,
    [spec, bar, 1] = days to -threshold. The hit test is direction-aware:
    a bullish event counts when +thr is touched within [min_days, max_days].
    """
    hi = len(labels) if hi is None else hi
    keep = (idx >= lo) & (idx < hi)
    if blocked is not None:
        keep &= ~blocked[idx]
    idx_k, dir_k = idx[keep], direction[keep]
    if idx_k.size == 0:
        return {"n": 0, "hits": 0, "precision": 0.0, "categories": {}}

    y = labels[idx_k]
    resolved = ~np.isnan(y)
    idx_k, dir_k, y = idx_k[resolved], dir_k[resolved], y[resolved]
    if idx_k.size == 0:
        return {"n": 0, "hits": 0, "precision": 0.0, "categories": {}}

    hits = int(np.sum(np.sign(y) == dir_k))
    n = int(idx_k.size)
    signed_end = dir_k * fwd_end[idx_k]
    # Favourable excursion is direction-dependent: for a bearish call the best
    # outcome is the lowest price in the window, not the highest.
    fav = np.where(dir_k > 0, fwd_max[idx_k], -fwd_min[idx_k])
    dtt = days_to_target[idx_k]
    hit_mask = np.sign(y) == dir_k
    non_none = y != 0

    # Speed buckets: how quickly did the winning trades reach +-15%?
    fast_mask = hit_mask & (dtt <= fast_days)
    slow_mask = hit_mask & (dtt > fast_days)
    fast_hits = int(np.sum(fast_mask))
    slow_hits = int(np.sum(slow_mask))

    # Configured speed categories: direction-aware favourable-side touch
    # inside the spec's day window. Rates use ALL resolved signals as the
    # denominator, exactly like fast/slow above.
    cat_out: dict[str, dict] = {}
    if cat_specs and cat_dtt is not None:
        for ci, spec in enumerate(cat_specs):
            d = np.where(dir_k > 0, cat_dtt[ci, idx_k, 0], cat_dtt[ci, idx_k, 1])
            lo_d = float(spec.get("min_days") or 1)
            hi_d = float(spec["max_days"])
            m = np.isfinite(d) & (d >= lo_d) & (d <= hi_d)
            c_hits = int(np.sum(m))
            cat_out[str(spec["name"])] = {
                "hits": c_hits,
                "rate": round(c_hits / n, 4),
                "median_days": round(float(np.median(d[m])), 1) if c_hits else float("nan"),
                "move": float(spec["move_threshold"]),
                "min_days": int(lo_d),
                "max_days": int(hi_d),
            }

    return {
        "n": n,
        "hits": hits,
        "precision": hits / n,
        "wilson_lb": wilson_lower_bound(hits, n),
        "avg_signed_return": float(np.nanmean(signed_end)) if n else 0.0,
        "avg_signed_excursion": float(np.nanmean(fav)) if n else 0.0,
        "avg_days_to_target": float(np.nanmean(dtt[hit_mask])) if hit_mask.any() else float("nan"),
        "bull_share": float(np.mean(dir_k > 0)),
        "direction_accuracy_excl_none": float(np.sum(np.sign(y[non_none]) == dir_k[non_none]) / max(1, int(non_none.sum()))),
        "fast_hits": fast_hits,
        "slow_hits": slow_hits,
        "fast_rate": fast_hits / n,
        "slow_rate": slow_hits / n,
        "median_days_fast": float(np.median(dtt[fast_mask])) if fast_hits else float("nan"),
        "median_days_slow": float(np.median(dtt[slow_mask])) if slow_hits else float("nan"),
        "categories": cat_out,
    }


# --------------------------------------------------------------------------- #
# folds
# --------------------------------------------------------------------------- #
@dataclass
class WalkForwardResult:
    strategy: str
    params: dict
    oos: dict
    folds: list[dict] = field(default_factory=list)
    param_stability: float = 0.0
    in_sample_best: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "strategy": self.strategy,
            "params": self.params,
            "oos": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in self.oos.items()},
            "param_stability": round(self.param_stability, 3),
            "in_sample_best": self.in_sample_best,
            "folds": self.folds,
        }


def make_folds(resolved_idx: np.ndarray, n_folds: int, embargo: int, min_train: int) -> list[tuple[int, int, int]]:
    """Return (train_end_exclusive, test_start, test_end_exclusive) in bar space."""
    n = len(resolved_idx)
    if n < min_train + n_folds * 20:
        return []
    block = n // (n_folds + 1)
    if block < 15:
        return []
    start = int(resolved_idx[0])
    folds = []
    for k in range(1, n_folds + 1):
        t_start = int(resolved_idx[k * block])
        if k < n_folds:
            t_end = int(resolved_idx[(k + 1) * block - 1]) + 1
        else:
            t_end = int(resolved_idx[-1]) + 1
        train_end = t_start - embargo
        if train_end - start < min_train:
            continue
        folds.append((train_end, t_start, t_end))
    return folds


# --------------------------------------------------------------------------- #
# nested walk-forward
# --------------------------------------------------------------------------- #
def walk_forward_select(
    bundles: dict[str, dict[str, dict]],
    labels: np.ndarray,
    fwd_end: np.ndarray,
    fwd_max: np.ndarray,
    fwd_min: np.ndarray,
    days_to_target: np.ndarray,
    n_folds: int = 5,
    embargo: int = 21,
    min_train: int = 300,
    min_train_events: int = 4,
    blocked: np.ndarray | None = None,
    fast_days: int = 21,
    cat_specs: list[dict] | None = None,
    cat_dtt: np.ndarray | None = None,
) -> dict[str, WalkForwardResult]:
    """Nested purged walk-forward with in-fold parameter selection.

    bundles: {strategy_name: {param_signature: {"params": dict, "signal": ndarray}}}
    """
    resolved_idx = np.flatnonzero(~np.isnan(labels))
    folds = make_folds(resolved_idx, n_folds, embargo, min_train)
    out: dict[str, WalkForwardResult] = {}

    for strat, combos in bundles.items():
        if not combos:
            continue
        # Precompute events once per parameter set.
        events = {}
        for sig_key, pack in combos.items():
            idx, dirs = extract_events(pack["signal"])
            events[sig_key] = (idx, dirs)

        pooled_idx: list[int] = []
        pooled_dir: list[float] = []
        fold_rows: list[dict] = []
        picks: list[str] = []

        for (train_end, t_start, t_end) in folds:
            best_key, best_score = None, None
            for sig_key, (idx, dirs) in events.items():
                tr = score_events(idx, dirs, labels, fwd_end, fwd_max, fwd_min, days_to_target, 0, train_end, blocked, fast_days, cat_specs, cat_dtt)
                if tr["n"] < min_train_events:
                    continue
                score = (tr["precision"], tr["n"])
                if best_score is None or score > best_score:
                    best_key, best_score = sig_key, score
            if best_key is None:
                continue
            idx, dirs = events[best_key]
            te = score_events(idx, dirs, labels, fwd_end, fwd_max, fwd_min, days_to_target, t_start, t_end, blocked, fast_days, cat_specs, cat_dtt)
            keep = (idx >= t_start) & (idx < t_end) & ~np.isnan(labels[idx])
            if blocked is not None:
                keep &= ~blocked[idx]
            pooled_idx.extend(idx[keep].tolist())
            pooled_dir.extend(dirs[keep].tolist())
            picks.append(best_key)
            fold_rows.append(
                {
                    "train_n": int(best_score[1]),
                    "train_precision": round(float(best_score[0]), 3),
                    "test_n": int(te["n"]),
                    "test_precision": round(float(te["precision"]), 3),
                    "chosen": best_key,
                }
            )

        if not pooled_idx:
            continue

        oi = np.array(pooled_idx, dtype=int)
        od = np.array(pooled_dir, dtype=float)
        pooled = score_events(oi, od, labels, fwd_end, fwd_max, fwd_min, days_to_target, blocked=blocked, fast_days=fast_days, cat_specs=cat_specs, cat_dtt=cat_dtt)

        # In-sample reference: best precision achievable on the FULL sample.
        is_best = {"precision": 0.0, "n": 0, "params": None}
        for sig_key, (idx, dirs) in events.items():
            full = score_events(idx, dirs, labels, fwd_end, fwd_max, fwd_min, days_to_target, blocked=blocked, fast_days=fast_days, cat_specs=cat_specs, cat_dtt=cat_dtt)
            if full["n"] >= min_train_events and full["precision"] > is_best["precision"]:
                is_best = {"precision": round(float(full["precision"]), 4), "n": int(full["n"]), "params": combos[sig_key]["params"]}

        modal = max(set(picks), key=picks.count) if picks else None
        stability = picks.count(modal) / len(picks) if picks and modal else 0.0
        chosen_params = combos[modal]["params"] if modal else {}

        out[strat] = WalkForwardResult(
            strategy=strat,
            params=chosen_params,
            oos=pooled,
            folds=fold_rows,
            param_stability=stability,
            in_sample_best=is_best,
        )
    return out


def rank_strategies(results: dict[str, WalkForwardResult], min_n: int = 8) -> list[WalkForwardResult]:
    """Rank by lower-confidence-bound precision, then precision, then sample size.

    Sorting by raw precision rewards flukes: 3/3=100% beats 40/60=67%. Sorting by
    Wilson LB forces a rule to earn its claim with evidence.
    """
    ok = [r for r in results.values() if r.oos["n"] >= min_n]
    return sorted(ok, key=lambda r: (r.oos["wilson_lb"], r.oos["precision"], r.oos["n"]), reverse=True)


def base_rate(labels: np.ndarray) -> float:
    """Share of resolved months that contain a >=15% move in either direction."""
    y = labels[~np.isnan(labels)]
    if y.size == 0:
        return 0.0
    return float(np.mean(y != 0))


# --------------------------------------------------------------------------- #
# ensemble: require agreement between independently-selected strategies
# --------------------------------------------------------------------------- #
def _combine(signals: list[np.ndarray]) -> np.ndarray:
    """Agreement vote: same non-zero direction from every member, else flat."""
    stack = np.vstack([np.nan_to_num(np.asarray(s, dtype=float), nan=0.0) for s in signals])
    up = np.all(stack > 0, axis=0)
    dn = np.all(stack < 0, axis=0)
    return np.where(up, 1.0, np.where(dn, -1.0, 0.0))


def walk_forward_ensemble(
    bundles: dict[str, dict[str, dict]],
    family_of: dict[str, str],
    labels: np.ndarray,
    fwd_end: np.ndarray,
    fwd_max: np.ndarray,
    fwd_min: np.ndarray,
    days_to_target: np.ndarray,
    ks: tuple[int, ...] = (2, 3),
    n_folds: int = 5,
    embargo: int = 21,
    min_train: int = 300,
    min_train_events: int = 4,
    blocked: np.ndarray | None = None,
    fast_days: int = 21,
    cat_specs: list[dict] | None = None,
    cat_dtt: np.ndarray | None = None,
) -> dict[str, WalkForwardResult]:
    """Ensemble selected *inside* each fold.

    For every fold, strategies are ranked on training data only; the top K from
    distinct families are kept and required to agree before a signal fires. The
    agreement rule is fixed (not tuned), so the ensemble cannot leak test data
    through the choice of members.
    """
    resolved_idx = np.flatnonzero(~np.isnan(labels))
    folds = make_folds(resolved_idx, n_folds, embargo, min_train)
    ev_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    sig_cache: dict[str, np.ndarray] = {}
    key_to_strat: dict[str, str] = {}
    for strat, combos in bundles.items():
        for sig_key, pack in combos.items():
            key_to_strat[sig_key] = strat
            arr = np.nan_to_num(np.asarray(pack["signal"], dtype=float), nan=0.0)
            sig_cache[sig_key] = arr
            ev_cache[sig_key] = extract_events(arr)

    out: dict[str, WalkForwardResult] = {}
    for K in ks:
        pooled_idx: list[int] = []
        pooled_dir: list[float] = []
        fold_rows: list[dict] = []
        picks: list[tuple[str, ...]] = []

        for (train_end, t_start, t_end) in folds:
            ranked: list[tuple[float, int, str]] = []
            for sig_key, (idx, dirs) in ev_cache.items():
                tr = score_events(idx, dirs, labels, fwd_end, fwd_max, fwd_min, days_to_target, 0, train_end, blocked, fast_days, cat_specs, cat_dtt)
                if tr["n"] >= min_train_events:
                    ranked.append((tr["precision"], tr["n"], sig_key))
            ranked.sort(reverse=True)

            chosen: list[str] = []
            used_families: set[str] = set()
            for prec, n, sig_key in ranked:
                strat = key_to_strat[sig_key]
                fam = family_of.get(strat, strat)
                if fam in used_families:
                    continue
                chosen.append(sig_key)
                used_families.add(fam)
                if len(chosen) == K:
                    break
            if len(chosen) < K:
                continue

            combined = _combine([sig_cache[c] for c in chosen])
            cidx, cdirs = extract_events(combined)
            te = score_events(cidx, cdirs, labels, fwd_end, fwd_max, fwd_min, days_to_target, t_start, t_end, blocked, fast_days, cat_specs, cat_dtt)
            keep = (cidx >= t_start) & (cidx < t_end) & ~np.isnan(labels[cidx])
            if blocked is not None:
                keep &= ~blocked[cidx]
            pooled_idx.extend(cidx[keep].tolist())
            pooled_dir.extend(cdirs[keep].tolist())
            key = tuple(sorted(chosen))
            picks.append(key)
            fold_rows.append(
                {
                    "members": [key_to_strat[c] for c in key],
                    "test_n": int(te["n"]),
                    "test_precision": round(float(te["precision"]), 3),
                }
            )

        if not pooled_idx:
            continue
        oi = np.array(pooled_idx, dtype=int)
        od = np.array(pooled_dir, dtype=float)
        pooled = score_events(oi, od, labels, fwd_end, fwd_max, fwd_min, days_to_target, blocked=blocked, fast_days=fast_days, cat_specs=cat_specs, cat_dtt=cat_dtt)
        modal = max(set(picks), key=picks.count) if picks else None
        stability = picks.count(modal) / len(picks) if picks else 0.0
        members = []
        if modal:
            for c in modal:
                members.append({"strategy": key_to_strat[c], "params": bundles[key_to_strat[c]][c]["params"]})
        out[f"ensemble_k{K}"] = WalkForwardResult(
            strategy=f"ensemble_k{K}",
            params={"k": K, "members": members},
            oos=pooled,
            folds=fold_rows,
            param_stability=stability,
            in_sample_best={},
        )
    return out


def _strategy_of(sig_key: str, bundles: dict[str, dict[str, dict]]) -> str:
    for strat, combos in bundles.items():
        if sig_key in combos:
            return strat
    return "unknown"
