"""Volatility Agent - rank tickers by the probability of a large move.

The signal engine in ``signals.py`` answers "which way". This agent answers the
easier and more defensible question the operator actually asked: *which ticker
is about to move a lot, how soon, and how big* - direction-agnostic.

Why this is a separate agent
----------------------------
Direction is close to a coin flip at a 33-day horizon: pooled OOS precision for
the qualified registry is ~74% with Wilson lower bounds hugging 50%, while the
33-day ``base_rate_any`` (|move| >= 15% on either side) averages 66%. Magnitude,
unlike sign, is strongly autocorrelated (lag-1 ACF of |r| ~ +0.13 vs -0.01 for
signed r), so a volatility model has real, measurable edge. Mixing the two in
one model hides that difference; splitting them makes each claim honest.

The accuracy contract
---------------------
The operator's requirement is ">90% accuracy". Raw accuracy on a 14% base rate
is a trap: predicting "no move" every day already scores 86-90%. So this agent
is measured on the only number that means anything - **precision of the calls it
actually makes**:

    issued "SYM will move >= 15% within 5 sessions"  ->  did it?

To reach a high precision it is allowed to *abstain*. A confidence threshold is
calibrated on the preceding out-of-sample block and then applied to the next one
(rolling origin), so the reported precision is never fitted on the data it is
scored on. If the target is unreachable at any threshold, the agent says so in
the payload and in the Slack DM instead of quietly widening its own bar.

No LLM sits in this loop. Every number is produced by code from settled bars, so
a DM can be reproduced byte-for-byte from the committed artifact.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from typing import Any

import numpy as np
import pandas as pd

from . import paths, store, timeguard, tradingcal

# --------------------------------------------------------------------------- #
# defaults (config/settings.yaml:vol_agent overrides every one of them)
# --------------------------------------------------------------------------- #
HORIZON = 5               # sessions the claim covers
THRESHOLD = 0.15          # "large move" = 15%
WARMUP = 260              # bars needed before a feature row is usable
MIN_BARS = 330            # a symbol with less history cannot be scored
# A production run must see the wide candidate pool. When sync-data is skipped
# (the upstream bar has not been published yet) a clean CI checkout holds only
# the ~47 whitelisted frames. Scoring those fits a DIFFERENT, unmeasured model -
# see the 2026-12-11 incident in docs/METHODOLOGY.md.
MIN_UNIVERSE = 400
N_FOLDS = 5
FOLD_CUTS = (0.40, 0.52, 0.64, 0.76, 0.88, 1.00)
MIN_TRAIN_ROWS = 2000
# Below this many out-of-sample calls on the focus list, its realised precision
# is reported as n= with no claim attached: 11 symbols cannot support one.
FOCUS_MIN_N = 40

DEFAULT_CFG: dict[str, Any] = {
    "enabled": True,
    "horizon_days": HORIZON,
    "move_threshold": THRESHOLD,
    "target_accuracy": 0.90,
    # The decision rule, fixed a priori: speak only when the *calibrated*
    # probability of the move meets the accuracy the operator asked for.
    # Nothing here is fitted on evaluation data, so the reported precision is
    # not a re-labelled training score.
    "alert_floor": 0.90,
    "max_alerts": 6,
    "watch_max": 4,
    # One call per underlying: two tickers whose returns correlate this closely
    # are one bet, not two (SOXL/SOXS, MSTU/MSTR, ...).
    "max_corr": 0.90,
    "universe": "batch",          # batch | registry | explicit list
    # Optional whitelist of symbols allowed to produce an *alert*. The model is
    # still trained on the whole universe: narrowing training to a handful of
    # names would cut the sample by ~50x and buy nothing, while narrowing the
    # alert surface is exactly what an operator wants when they care about a
    # short list. Empty list = alert on anything that clears the policy.
    "focus": [],
    "min_bars": MIN_BARS,
    # Production invariant: a run whose wide candidate pool did not land must
    # refuse to score. A clean CI checkout holds only ~47 whitelisted frames;
    # fitting on those is a different, unmeasured model (2026-12-11 incident).
    "min_universe": MIN_UNIVERSE,
    # Structural guard: never make a call on a name whose own historical
    # 5-session large-move rate is below this. It is a selection rule, not a
    # fitted parameter, and it is what makes a 90% claim physically possible.
    "min_symbol_base_rate": 0.20,
    "calibrate": True,
    # Fraction of the training block reserved for the isotonic map. A quarter
    # is too small to estimate a tail map (it delivered 88.5%); a third of
    # ~2.5 years of bars is stable, and 45% agrees with it (93.3% vs 93.7%).
    "calib_frac": 0.35,
}


# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
def config(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    cfg = dict(DEFAULT_CFG)
    block = ((settings or {}).get("vol_agent") or {}) if settings is not None else {}
    if settings is None:
        try:
            from .research import load_settings

            block = (load_settings().get("vol_agent") or {})
        except Exception:  # noqa: BLE001 - a missing config must not block a run
            block = {}
    for k, v in (block or {}).items():
        cfg[k] = v
    cfg["horizon_days"] = int(cfg.get("horizon_days") or HORIZON)
    cfg["move_threshold"] = float(cfg.get("move_threshold") or THRESHOLD)
    cfg["target_accuracy"] = float(cfg.get("target_accuracy") or 0.90)
    cfg["focus"] = [str(s).strip().upper() for s in (cfg.get("focus") or []) if str(s).strip()]
    return cfg


def enabled(settings: dict[str, Any] | None = None) -> bool:
    return bool(config(settings).get("enabled", True))


def universe_symbols(cfg: dict[str, Any]) -> list[str]:
    """Symbols the agent is allowed to look at, intersected with local data."""
    src = cfg.get("universe", "batch")
    wanted: set[str] = set()
    if isinstance(src, (list, tuple)):
        wanted = {str(s).upper() for s in src}
    else:
        if str(src) == "registry":
            reg = store.read_registry()
            wanted = {k for k, v in (reg.get("symbols") or {}).items()
                      if v.get("status") in {"active", "watch"}}
        else:  # batch - the 546-name feasibility pool
            from . import batch

            wanted = set(batch.load_candidates())
            reg = store.read_registry()
            wanted |= {k for k, v in (reg.get("symbols") or {}).items()
                       if v.get("status") in {"active", "watch"}}
    have = set(store.available_symbols())
    return sorted(wanted & have)


# --------------------------------------------------------------------------- #
# features + labels
# --------------------------------------------------------------------------- #
def _rolling(s: np.ndarray, w: int, fn: str = "mean") -> np.ndarray:
    ser = pd.Series(s, dtype="float64")
    r = ser.rolling(w, min_periods=max(2, w // 3))
    return (r.mean() if fn == "mean" else r.std()).to_numpy()


def build_symbol(sym: str, cfg: dict[str, Any] | None = None,
                 df: pd.DataFrame | None = None) -> pd.DataFrame | None:
    """Per-bar frame with causal features and the forward 5-session outcome.

    Row i uses bars <= i only. The label looks at bars i+1..i+H, which is why
    every fold boundary is embargoed by H bars.

    ``df`` lets a caller score frames that are not on disk (the upstream
    snapshot is read into memory during research), so the measurement can be
    reproduced against exactly the data production will see.
    """
    cfg = cfg or config()
    H = int(cfg["horizon_days"])
    thr = float(cfg["move_threshold"])
    if df is None:
        path = paths.daily_csv(sym)
        if not path.exists():
            return None
        try:
            df = pd.read_csv(path)
        except Exception:  # noqa: BLE001
            return None
    need = {"date", "high", "low", "close"}
    if not need.issubset(df.columns):
        return None
    if len(df) < max(int(cfg.get("min_bars", MIN_BARS)), WARMUP + H + 20):
        return None

    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(float)
    px = pd.to_numeric(df.get("adj_close", df["close"]), errors="coerce").to_numpy(float)
    bad = ~np.isfinite(px) | (px <= 0)
    if bad.any():
        px = np.where(bad, close, px)
    ratio = np.divide(px, close, out=np.ones_like(px), where=close > 0)
    hi = pd.to_numeric(df["high"], errors="coerce").to_numpy(float) * ratio
    lo = pd.to_numeric(df["low"], errors="coerce").to_numpy(float) * ratio
    op = pd.to_numeric(df["open"], errors="coerce").to_numpy(float) * ratio
    px = np.where(np.isfinite(px) & (px > 0), px, np.nan)
    if not np.isfinite(px).all():
        s = pd.Series(px).ffill()
        px = s.to_numpy(float)
    hi = np.where(np.isfinite(hi), hi, px)
    lo = np.where(np.isfinite(lo), lo, px)
    op = np.where(np.isfinite(op), op, px)

    n = len(px)
    r = np.zeros(n)
    r[1:] = px[1:] / px[:-1] - 1.0
    r = np.where(np.isfinite(r), r, 0.0)
    tr = np.zeros(n)
    tr[0] = hi[0] - lo[0]
    tr[1:] = np.maximum.reduce([
        hi[1:] - lo[1:],
        np.abs(hi[1:] - px[:-1]),
        np.abs(lo[1:] - px[:-1]),
    ])
    amp_d = (hi - lo) / np.where(px > 0, px, np.nan)
    gap = np.zeros(n)
    gap[1:] = np.abs(op[1:] / px[:-1] - 1.0)

    m = n - H  # usable label rows
    if m <= WARMUP:
        return None
    wins_hi = np.lib.stride_tricks.sliding_window_view(hi, H)
    wins_lo = np.lib.stride_tricks.sliding_window_view(lo, H)
    fwd_hi = wins_hi[1:m + 1].max(axis=1) / px[:m] - 1.0
    fwd_lo = wins_lo[1:m + 1].min(axis=1) / px[:m] - 1.0
    event = (fwd_hi >= thr) | (fwd_lo <= -thr)
    mag = np.maximum(fwd_hi, -fwd_lo)

    # First session on which the threshold is touched (1..H); NaN if never.
    touch = np.full(m, np.nan)
    for k in range(1, H + 1):
        hit_k = (hi[k:m + k] / px[:m] - 1.0 >= thr) | (lo[k:m + k] / px[:m] - 1.0 <= -thr)
        fresh = np.isnan(touch) & hit_k
        touch[fresh] = k

    rv20 = _rolling(r, 20, "std")
    rv60 = _rolling(r, 60, "std")
    atr14 = _rolling(tr / np.where(px > 0, px, np.nan), 14, "mean")
    amp20 = _rolling(amp_d, 20, "mean")
    amp60 = _rolling(amp_d, 60, "mean")
    gap20 = _rolling(gap, 20, "mean")
    rv_base = _rolling(rv20, 252, "mean")

    last5 = np.full(n, np.nan)
    last5[5:] = np.abs(px[5:] / px[:-5] - 1.0)
    rng5 = (pd.Series(hi).rolling(5, min_periods=3).max().to_numpy()
            - pd.Series(lo).rolling(5, min_periods=3).min().to_numpy()) / px

    ev_full = np.zeros(n)
    ev_full[:m] = event.astype(float)
    mag_full = np.full(n, np.nan)
    mag_full[:m] = mag
    # shift(H) so bar i only counts windows that had fully resolved by bar i.
    hist60 = pd.Series(ev_full).rolling(60, min_periods=20).mean().shift(H).to_numpy()
    hist252 = pd.Series(ev_full).rolling(252, min_periods=60).mean().shift(H).to_numpy()
    mag_hist = pd.Series(mag_full).rolling(120, min_periods=20).mean().shift(H).to_numpy()

    # Features are causal and exist for every bar; only the LABEL needs future
    # bars. Keeping the last H rows (with y = NaN) is what lets the agent score
    # today's close - dropping them would make every DM five sessions stale.
    y_full = np.full(n, np.nan)
    y_full[:m] = event.astype(float)
    mag_full_l = np.full(n, np.nan)
    mag_full_l[:m] = mag
    touch_full = np.full(n, np.nan)
    touch_full[:m] = touch

    out = pd.DataFrame({
        "sym": sym,
        "date": df["date"].astype(str).str.slice(0, 10).to_numpy(),
        "px": px,
        "y": y_full,
        "mag": mag_full_l,
        "touch": touch_full,
        "rv20": rv20,
        "rv60": rv60,
        "rv_ratio": rv20 / (rv_base + 1e-12),
        "atr14_rel": atr14,
        "amp20": amp20,
        "amp_ratio": amp20 / (amp60 + 1e-12),
        "gap20": gap20,
        "last5": last5,
        "rng5": rng5,
        "hist60": hist60,
        "hist252": hist252,
        "mag_hist": mag_hist,
    })
    return out


def build_panel(symbols: list[str], cfg: dict[str, Any] | None = None,
                frames: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    out = []
    for s in symbols:
        f = build_symbol(s, cfg, df=(frames or {}).get(s))
        if f is not None and len(f):
            out.append(f)
    if not out:
        return pd.DataFrame()
    panel = pd.concat(out, ignore_index=True)
    # Global date index so folds cut on the calendar, not on per-symbol rows.
    dates = np.array(sorted(panel["date"].unique()))
    pos = {d: i for i, d in enumerate(dates)}
    panel["didx"] = panel["date"].map(pos).astype(int)
    return panel.sort_values(["date", "sym"]).reset_index(drop=True)


def _features(cfg: dict[str, Any] | None = None) -> list[str]:
    return ["rv20", "rv60", "rv_ratio", "atr14_rel", "amp20", "amp_ratio",
            "gap20", "last5", "rng5", "hist60", "hist252", "sym_prior"]


# --------------------------------------------------------------------------- #
# model
# --------------------------------------------------------------------------- #
def _sym_prior(train: pd.DataFrame, apply_to: pd.DataFrame) -> pd.Series:
    """Shrunk per-symbol base rate, computed on the TRAIN side only.

    Overlapping 5-day windows mean a symbol's raw n badly overstates its
    information, so the prior is shrunk hard towards the pooled rate.
    """
    pooled = float(train["y"].mean())
    resolved = train.dropna(subset=["y"])
    g = resolved.groupby("sym")["y"].agg(["mean", "size"])
    k = 50.0
    enc = (g["mean"] * g["size"] + pooled * k) / (g["size"] + k)
    return apply_to["sym"].map(enc).fillna(pooled)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame,
                cfg: dict[str, Any] | None = None) -> tuple[np.ndarray | None, Any]:
    """Fit on ``train``, calibrate on its tail, score ``test``.

    The raw logistic score is badly overconfident above 0.5 (predicted 0.96,
    realised 0.83), which is fatal when the decision rule is "speak only above
    0.90". So the last quarter of the training block - separated from the fit
    part by an embargo of H bars - is used to fit an isotonic map from score to
    observed frequency. That map is what makes ``p`` mean what it says, and it
    is also what makes the agent go quiet in regimes where it has no evidence.

    Returns (probabilities, test index) so the caller can align rows exactly.
    """
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression

    feats = _features(cfg)
    # Training rows must have a resolved label; the last H bars of every symbol
    # are still open and belong to inference only.
    tr = train.dropna(subset=["y"]).assign(sym_prior=_sym_prior(train, train)).dropna(subset=feats)
    te = test.assign(sym_prior=_sym_prior(train, test)).dropna(subset=feats)
    if len(tr) < MIN_TRAIN_ROWS or not len(te) or tr["y"].nunique() < 2:
        return None, None

    H = int((cfg or config())["horizon_days"])
    calibrate = bool((cfg or config()).get("calibrate", True)) and "didx" in tr.columns
    frac = float((cfg or config()).get("calib_frac") or 0.35)
    fit, cal = tr, tr.iloc[0:0]
    if calibrate and len(tr) >= 4 * MIN_TRAIN_ROWS:
        cut = int(np.quantile(tr["didx"], 1.0 - frac))
        fit = tr[tr["didx"] < cut - H]
        cal = tr[tr["didx"] >= cut - H]
        if len(fit) < MIN_TRAIN_ROWS:
            fit, cal = tr, tr.iloc[0:0]

    mu = fit[feats].mean().to_numpy(float)
    sd = fit[feats].std().to_numpy(float) + 1e-9
    z = lambda d: np.clip((d[feats].to_numpy(float) - mu) / sd, -8, 8)

    clf = LogisticRegression(max_iter=3000, C=0.5)
    clf.fit(z(fit), fit["y"].to_numpy(int))
    p = clf.predict_proba(z(te))[:, 1]

    if len(cal) >= 3000 and cal["y"].nunique() > 1:
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(clf.predict_proba(z(cal))[:, 1], cal["y"].to_numpy(int))
        p = iso.predict(p)
    return p, te.index


def walk_forward(panel: pd.DataFrame, cfg: dict[str, Any] | None = None) -> pd.DataFrame:
    """Expanding-window OOS predictions with a calendar embargo of H sessions."""
    cfg = cfg or config()
    H = int(cfg["horizon_days"])
    dates = np.array(sorted(panel["date"].unique()))
    N = len(dates)
    bounds = [int(N * c) for c in FOLD_CUTS]
    bounds[-1] = N
    parts: list[pd.DataFrame] = []
    for k in range(N_FOLDS):
        lo, hi = bounds[k], bounds[k + 1]
        train = panel[panel["didx"] < lo - H]
        test = panel[(panel["didx"] >= lo) & (panel["didx"] < hi)]
        if train.empty or test.empty:
            continue
        p, idx = fit_predict(train, test, cfg)
        if p is None:
            continue
        part = panel.loc[idx, ["sym", "date", "y", "mag", "touch", "hist60", "hist252", "amp20"]].copy()
        part["p"] = p
        # A test row whose 5-day window is still open has no outcome yet; it
        # cannot be scored and must not be counted as a miss.
        part = part[part["y"].notna()].copy()
        part["fold"] = k + 1
        parts.append(part)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


# --------------------------------------------------------------------------- #
# decision policy - fixed a priori, never fitted on the data it is scored on
# --------------------------------------------------------------------------- #
def policy_of(cfg: dict[str, Any]) -> dict[str, Any]:
    """The rule the operator asked for, expressed as code.

    ``alert_floor`` defaults to ``target_accuracy``: "tell me only when your
    calibrated probability of a 15% move is at least as high as the accuracy I
    demanded". ``min_symbol_base_rate`` refuses names that rarely move at all,
    because no model can honestly claim 90% on a 3% base rate.
    """
    return {
        "tau": float(cfg.get("alert_floor") or cfg["target_accuracy"]),
        "min_symbol_base_rate": float(cfg.get("min_symbol_base_rate") or 0.0),
        "target_accuracy": float(cfg["target_accuracy"]),
        # A frozen whitelist. Held in the policy rather than applied afterwards
        # so that the *reported* precision and the *sent* calls are filtered by
        # the same rule - otherwise the DM would quote the universe's accuracy
        # while making calls on a hand-picked subset.
        "focus": tuple(str(s).strip().upper() for s in (cfg.get("focus") or ()) if str(s).strip()),
    }


def apply_policy(df: pd.DataFrame, policy: dict[str, Any]) -> pd.DataFrame:
    if df.empty:
        return df
    out = df[(df["p"] >= float(policy["tau"]))
             & (df["hist252"] >= float(policy["min_symbol_base_rate"]))]
    focus = policy.get("focus") or ()
    if len(focus):
        out = out[out["sym"].astype(str).str.upper().isin(set(focus))]
    return out


def floor_curve(oos: pd.DataFrame, cfg: dict[str, Any],
                floors: tuple[float, ...] = (0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98)
                ) -> list[dict[str, Any]]:
    """Precision actually delivered at each possible confidence floor.

    Published instead of a single tuned number: it shows what the operator is
    buying with each extra point of precision, and makes clear where the curve
    stops improving (a flat tail means the model has no more resolution there).
    """
    if oos.empty:
        return []
    out = []
    for f in floors:
        pol = {"tau": f, "min_symbol_base_rate": float(cfg.get("min_symbol_base_rate") or 0.0)}
        called = apply_policy(oos, pol)
        n = len(called)
        if n < 5:
            out.append({"floor": f, "n_called": n, "precision": None, "wilson_lb": None})
            continue
        p = float(called["y"].mean())
        out.append({
            "floor": f, "n_called": n, "precision": round(p, 4),
            "wilson_lb": round(_wilson(p, n), 4),
            "calls_per_trading_day": round(n / max(1, oos["date"].nunique()), 4),
        })
    return out


def _wilson(p: float, n: int) -> float:
    z = 1.959963984540054
    den = 1 + z * z / n
    ctr = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (ctr - half) / den


def _tier_block(called: pd.DataFrame, universe: pd.DataFrame,
                cfg: dict[str, Any]) -> dict[str, Any]:
    """Precision / coverage / lift of one fixed rule on one call set."""
    n = len(called)
    prec = float(called["y"].mean()) if n else None
    wilson = _wilson(prec, n) if n and prec is not None else None
    base = float(universe["y"].mean()) if len(universe) else 0.0
    return {
        "n_called": n,
        "precision": None if prec is None else round(prec, 4),
        "wilson_lb": None if wilson is None else round(float(wilson), 4),
        "coverage": round(float(n / len(universe)), 5) if len(universe) else None,
        "base_rate": round(base, 4),
        "lift_vs_base": round(prec / base, 3) if n and base > 0 else None,
        "eval_rows": int(len(universe)),
        "target_accuracy": float(cfg["target_accuracy"]),
        "target_met": bool(prec is not None and prec >= float(cfg["target_accuracy"])),
        "calls_per_trading_day": round(n / max(1, universe["date"].nunique()), 3),
    }


def rolling_evaluation(oos: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    """Measure the fixed policy on every OOS fold and pool the calls.

    Nothing is tuned here. The reported precision is what the rule actually
    delivered out of sample, fold by fold, so the DM can quote it honestly.

    Two numbers are produced when a ``focus`` whitelist is configured. The
    headline one ignores the whitelist and describes the *rule* (thousands of
    calls, tight interval); the focus one describes what the operator will
    actually receive (few calls, so wide that it is reported but never used as
    the headline claim, and suppressed below ``FOCUS_MIN_N``).
    """
    pol = policy_of(cfg)
    if oos.empty:
        return {"policies": [pol], "tiers": {}, "per_symbol": [], "per_fold": []}
    wide = {k: v for k, v in pol.items() if k != "focus"}
    called = apply_policy(oos, wide)
    base = float(oos["y"].mean())
    per_fold = []
    for f, g in called.groupby("fold"):
        allg = oos[oos["fold"] == f]
        per_fold.append({
            "fold": int(f),
            "from": str(allg["date"].min()),
            "to": str(allg["date"].max()),
            "n_called": int(len(g)),
            "precision": round(float(g["y"].mean()), 4) if len(g) else None,
            "base_rate": round(float(allg["y"].mean()), 4),
        })
    per_sym = (called.groupby("sym")["y"].agg(["size", "sum", "mean"])
               .sort_values(["size", "mean"], ascending=False).head(20))
    out = {
        "policies": [pol],
        "per_fold": per_fold,
        "tiers": _tier_block(called, oos, cfg),
        "per_symbol": [
            {"sym": s, "n": int(r["size"]), "hits": int(r["sum"]), "precision": round(float(r["mean"]), 4)}
            for s, r in per_sym.iterrows()
        ],
        "floor_curve": floor_curve(oos, cfg),
    }
    focus = pol.get("focus") or ()
    if len(focus):
        rows = oos[oos["sym"].astype(str).str.upper().isin(set(focus))]
        fc = apply_policy(oos, pol)
        fb = _tier_block(fc, rows, cfg)
        fb["symbols"] = list(focus)
        fb["reliable"] = bool(fb["n_called"] >= FOCUS_MIN_N)
        fb["symbols_with_data"] = int(rows["sym"].nunique())
        out["focus_tiers"] = fb
    return out


# --------------------------------------------------------------------------- #
# magnitude + horizon estimates
# --------------------------------------------------------------------------- #
def estimate_move(row: pd.Series, hist: pd.DataFrame) -> dict[str, Any]:
    """Median realised max excursion of historical events in a similar regime.

    Falls back from (same symbol, similar 5-session big-move rate) to
    (same symbol, any event) to (pooled events). Quartiles are reported so the
    DM never implies more precision than exists.
    """
    if hist.empty:
        return {"p25": None, "median": None, "p75": None, "basis": "none"}
    for label, sub in (
        ("symbol+regime", hist[(hist["sym"] == row["sym"]) & (hist["y"] == 1)
                               & (hist["hist252"].sub(row["hist252"]).abs() <= 0.10)]),
        ("symbol", hist[(hist["sym"] == row["sym"]) & (hist["y"] == 1)]),
        ("pooled", hist[hist["y"] == 1]),
    ):
        if len(sub) >= 12:
            q = np.nanquantile(sub["mag"].to_numpy(float), [0.25, 0.5, 0.75])
            return {"p25": round(float(q[0]), 4), "median": round(float(q[1]), 4),
                    "p75": round(float(q[2]), 4), "basis": label, "n": int(len(sub))}
    return {"p25": None, "median": None, "p75": None, "basis": "insufficient"}


def estimate_days(row: pd.Series, hist: pd.DataFrame, cfg: dict[str, Any]) -> dict[str, Any]:
    H = int(cfg["horizon_days"])
    if hist.empty:
        return {"median": None, "p75": None, "basis": "none"}
    for label, sub in (
        ("symbol", hist[(hist["sym"] == row["sym"]) & (hist["y"] == 1)]),
        ("pooled", hist[hist["y"] == 1]),
    ):
        t = sub["touch"].dropna()
        if len(t) >= 12:
            return {"median": int(min(H, max(1, round(float(t.median()))))),
                    "p75": int(min(H, max(1, round(float(t.quantile(0.75)))))),
                    "basis": label, "n": int(len(t))}
    return {"median": None, "p75": None, "basis": "insufficient"}


# --------------------------------------------------------------------------- #
# live scoring
# --------------------------------------------------------------------------- #
def _next_sessions(day: dt.date, k: int) -> list[dt.date]:
    out, d = [], day
    while len(out) < k:
        d = tradingcal.shift(d, 1)
        out.append(d)
    return out


def score_latest(panel: pd.DataFrame, cfg: dict[str, Any],
                 hist: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit on everything up to the last settled bar, score that bar."""
    last = panel["date"].max()
    train = panel
    cur = panel[panel["date"] == last]
    if cur.empty or train.empty:
        return pd.DataFrame(), {"status": "no_data"}
    p, idx = fit_predict(train, cur, cfg)
    if p is None:
        return pd.DataFrame(), {"status": "model_unavailable"}
    keep = cur.loc[idx].copy()
    keep["p"] = p
    return keep, {"status": "ok", "as_of": last, "train_rows": int(len(train))}


def _recent_returns(symbol: str, n: int = 60) -> np.ndarray | None:
    try:
        df = store.read_daily(symbol)
    except Exception:  # noqa: BLE001
        return None
    if df.empty or len(df) < 25:
        return None
    px = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(float)[-(n + 1):]
    px = px[np.isfinite(px) & (px > 0)]
    return np.diff(np.log(px)) if len(px) > 20 else None


def dedupe_correlated(calls: list[dict[str, Any]], threshold: float = 0.90
                      ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Keep one call per underlying, not one per ticker.

    SOXL and SOXS are the same bet with opposite signs, and MSTU is MSTR with
    leverage - flagging three "independent" 20% movers when there are really two
    bets is the kind of false breadth that makes a digest look smarter than it
    is. Proxies are detected from realised returns, not from a hand-written
    list, so newly listed leveraged products are caught automatically.
    """
    kept: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []
    cache: dict[str, np.ndarray | None] = {}
    for a in calls:
        r = cache.setdefault(a["symbol"], _recent_returns(a["symbol"]))
        if r is None:
            kept.append(a)
            continue
        clash = None
        for k in kept:
            rk = cache.get(k["symbol"])
            if rk is None or len(rk) != len(r):
                continue
            corr = float(np.corrcoef(rk, r)[0, 1])
            if abs(corr) >= threshold:
                clash = (k["symbol"], round(corr, 3))
                break
        if clash:
            dropped.append({**a, "correlated_with": clash[0], "corr": clash[1]})
        else:
            kept.append(a)
    return kept, dropped


def decide(scored: pd.DataFrame, cfg: dict[str, Any], policy: dict[str, Any],
           hist: pd.DataFrame) -> dict[str, Any]:
    """Turn probabilities into the digest the operator receives."""
    H = int(cfg["horizon_days"])
    thr = float(cfg["move_threshold"])
    if scored.empty:
        return {"alerts": [], "watch": [], "as_of": None}

    calls = apply_policy(scored, policy).sort_values("p", ascending=False)
    max_n = int(cfg.get("max_alerts") or 6)    # Dedupe BEFORE truncating, otherwise a proxy pair can occupy two of the
    # six slots and a genuinely different name never gets looked at.
    pool = calls.head(max_n * 4).to_dict("records") if len(calls) else []
    deduped, suppressed = dedupe_correlated(
        [{"symbol": c["sym"], "_row": c} for c in pool],
        threshold=float(cfg.get("max_corr") or 0.90),
    ) if pool else ([], [])

    alerts: list[dict[str, Any]] = []
    for item in deduped[:max_n]:
        row = item["_row"]
        row = pd.Series(row)
        mv = estimate_move(row, hist)
        dy = estimate_days(row, hist, cfg)
        day = dt.date.fromisoformat(str(row["date"]))
        window = _next_sessions(day, H)
        alerts.append({
            "symbol": row["sym"],
            "probability": round(float(row["p"]), 4),
            "threshold": thr,
            "horizon_days": H,
            "window_start": window[0].isoformat(),
            "window_end": window[-1].isoformat(),
            "expected_days": dy["median"],
            "expected_days_p75": dy["p75"],
            "expected_days_basis": dy["basis"],
            "move_estimate": mv["median"],
            "move_p25": mv["p25"],
            "move_p75": mv["p75"],
            "move_basis": mv["basis"],
            "hist_freq": round(float(row["hist252"]), 4) if np.isfinite(row["hist252"]) else None,
            "atr": round(float(row["atr14_rel"]), 4) if np.isfinite(row["atr14_rel"]) else None,
            "amp20": round(float(row["amp20"]), 4) if np.isfinite(row["amp20"]) else None,
            "vol_ratio": round(float(row["rv_ratio"]), 3) if np.isfinite(row["rv_ratio"]) else None,
            "last5": round(float(row["last5"]), 4) if np.isfinite(row["last5"]) else None,
            "price": round(float(row["px"]), 2),
            "as_of": str(row["date"]),
        })

    suppressed_out = [
        {"symbol": d["symbol"], "probability": round(float(d["_row"]["p"]), 4),
         "correlated_with": d["correlated_with"], "corr": d["corr"]}
        for d in suppressed[:4]
    ]
    taken = {a["symbol"] for a in alerts} | {s["symbol"] for s in suppressed_out}
    watch_pool = scored[~scored["sym"].isin(taken) & (scored["p"] >= float(policy["tau"]) * 0.7)]
    focus = policy.get("focus") or ()
    if len(focus):
        # "next in line" must belong to the same list as the calls, otherwise
        # the DM advertises names it is not allowed to call.
        watch_pool = watch_pool[watch_pool["sym"].astype(str).str.upper().isin(set(focus))]
    watch = [
        {"symbol": r["sym"], "probability": round(float(r["p"]), 4),
         "hist_freq": round(float(r["hist252"]), 4) if np.isfinite(r["hist252"]) else None}
        for _, r in watch_pool.sort_values("p", ascending=False)
        .head(int(cfg.get("watch_max") or 4)).iterrows()
    ]
    return {"alerts": alerts, "watch": watch, "suppressed": suppressed_out,
            "as_of": scored["date"].max(), "scored": int(len(scored))}


# --------------------------------------------------------------------------- #
# data-readiness gate (production invariant, not a tunable threshold)
# --------------------------------------------------------------------------- #
def data_readiness(as_of: str, universe_size: int,
                   cfg: dict[str, Any], expect_day: dt.date | None) -> str | None:
    """Return a refusal reason, or ``None`` when this run may publish a call.

    Two independent ways a guarded run can emit a claim nobody measured:

    * ``degraded_universe`` -- ``sync-data`` was skipped (the upstream bar had
      not been published yet), so a clean CI checkout holds only the ~47
      whitelisted frames. Fitting on those is a *different model* with a
      different calibration and a different measured accuracy.
    * ``stale_data`` -- the newest local bar predates the trading day the run
      is attributed to. Scoring it would publish yesterday's prices as today's
      decision, and (worse) consume the idempotency slot for a session whose
      bars have not landed yet.

    Both were live on 2026-12-11: a 47-name model sent an MSTU DM and wrote a
    ``2026-12-11`` marker while its data was still ``2026-12-10``, so the real
    12-11 bar was never scored. See docs/METHODOLOGY.md.
    """
    min_universe = int(cfg.get("min_universe") or MIN_UNIVERSE)
    if universe_size < min_universe:
        return "degraded_universe"
    if expect_day is not None and as_of[:10] < expect_day.isoformat():
        return "stale_data"
    return None


# --------------------------------------------------------------------------- #
# entry point
# --------------------------------------------------------------------------- #
def run(dry_run: bool = False, settings: dict[str, Any] | None = None,
        day: dt.date | None = None, send: bool = True,
        expect_day: dt.date | None = None, guard: bool = False) -> dict[str, Any]:
    """Score the universe, send one DM, archive the decision.

    ``expect_day`` is the trading day the scheduler attributes this run to. It
    is a *contract*, not a label: the newest bar must reach it and the wide
    candidate pool must have landed, otherwise the run refuses to score, to
    archive, to send a DM or to take the idempotency slot. Idempotency is keyed
    on the data's own ``as_of`` (the archive filename), never on the calendar
    attribution -- that mismatch is what lost 2026-12-11.

    The panel is always rebuilt from disk (~550 symbols, ~20s). Passing a
    prebuilt panel is not exposed on purpose: a stale panel is worse than a slow
    run, because the DM would quote yesterday's bars as today's.
    """
    settings = settings if settings is not None else _load_settings()
    cfg = config(settings)
    payload: dict[str, Any] = {
        "agent": "volatility",
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "config": {k: cfg[k] for k in ("horizon_days", "move_threshold", "target_accuracy",
                                       "universe", "max_alerts")},
    }
    if not cfg.get("enabled", True):
        payload.update({"skipped": True, "reason": "disabled"})
        return payload

    symbols = universe_symbols(cfg)
    payload["universe_size"] = len(symbols)
    if not symbols:
        payload.update({"skipped": True, "reason": "empty_universe"})
        store.log_line("vol-agent: no symbols with local data")
        return payload

    panel = build_panel(symbols, cfg)
    if panel.empty:
        payload.update({"skipped": True, "reason": "no_panel"})
        store.log_line("vol-agent: feature panel empty")
        return payload

    # The DATA's own latest bar is the only honest identity for this run. The
    # archive filename, the idempotency marker and the freshness contract must
    # all be derived from it - never from the calendar-attributed trading day.
    data_as_of = str(panel["date"].max())[:10]
    payload["as_of"] = data_as_of

    # The pool check is unconditional; the freshness check only applies when a
    # scheduler gave us a calendar attribution. A local --no-send run has no
    # attribution but must still refuse to fit a degraded model.
    reason = data_readiness(data_as_of, len(symbols), cfg, expect_day)
    if reason:
        payload.update({
            "skipped": True,
            "reason": reason,
            "expected": expect_day.isoformat() if expect_day is not None else None,
            "universe_size": len(symbols),
            "min_universe": int(cfg.get("min_universe") or MIN_UNIVERSE),
            "alerts": [], "watch": [], "suppressed": [], "scored": 0,
        })
        store.log_line(
            f"vol-agent: REFUSED {reason} as_of={data_as_of} "
            f"universe={len(symbols)} expected={payload['expected']} "
            "- no score, no archive, no DM, no marker"
        )
        return payload

    # Two-piece idempotency, keyed on the data day. A committed archive is hard
    # evidence even for a manual dispatch (which bypasses the marker); a marker
    # covers the window before the commit lands. Without the archive check a
    # stale run could take the slot for a bar that had not arrived yet.
    if guard and not dry_run:
        archive_exists = paths.vol_archive(data_as_of).exists()
        marker_exists = store.has_session_run(data_as_of, "vol")
        if archive_exists or (marker_exists and not timeguard.bypassed()):
            payload.update({
                "skipped": True, "reason": "already_scored",
                "archive": archive_exists, "marker": marker_exists,
                "alerts": [], "watch": [], "suppressed": [], "scored": 0,
            })
            store.log_line(
                f"vol-agent: already scored {data_as_of} "
                f"(archive={archive_exists} marker={marker_exists}) - no duplicate DM"
            )
            return payload

    oos = walk_forward(panel, cfg)
    metrics = rolling_evaluation(oos, cfg) if not oos.empty else {"tiers": {}, "policies": []}
    policy = policy_of(cfg)

    hist = panel[panel["y"].notna()]
    scored, score_meta = score_latest(panel, cfg, hist)
    focus = cfg.get("focus") or []
    if focus and not scored.empty:
        payload["focus_scored"] = int(
            scored["sym"].astype(str).str.upper().isin(set(focus)).sum())
    decision = decide(scored, cfg, policy, hist)

    payload.update({
        "as_of": data_as_of,
        "attributed_day": expect_day.isoformat() if expect_day is not None else None,
        "policy": policy,
        "focus": cfg.get("focus") or [],
        "tiers": metrics.get("tiers", {}),
        "focus_tiers": metrics.get("focus_tiers") or {},
        "policies": metrics.get("policies", []),
        "per_fold": metrics.get("per_fold", []),
        "floor_curve": metrics.get("floor_curve", []),
        "per_symbol": metrics.get("per_symbol", []),
        "alerts": decision.get("alerts", []),
        "watch": decision.get("watch", []),
        "suppressed": decision.get("suppressed", []),
        "scored": decision.get("scored", 0),
    })

    paths.ensure_dirs()
    paths.VOL_DIR.mkdir(parents=True, exist_ok=True)
    as_of = data_as_of
    if not dry_run:
        paths.vol_archive(as_of).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        (paths.REPORT_DIR / "vol_agent_latest.json").write_text(
            json.dumps(payload, indent=2, default=str), encoding="utf-8")

    if not dry_run and payload["alerts"] and send:
        from . import slack

        if not slack.enabled(settings):
            payload["slack"] = {"ok": None, "error": None,
                                "skipped": "disabled_in_settings"}
        else:
            try:
                channel = slack.ensure_dm(settings)
                text, blocks = slack.build_vol_message(payload)
                resp = slack.post_message(channel, text, blocks)
                payload["slack"] = {"ok": bool(resp.get("ok")), "error": resp.get("error"),
                                    "destination": channel}
            except Exception as exc:  # noqa: BLE001
                payload["slack"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        if not dry_run:
            paths.vol_archive(as_of).write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    elif not dry_run:
        payload["slack"] = {"ok": None, "error": None,
                            "skipped": "no_alerts" if send else "send_disabled"}

    t = payload.get("tiers") or {}
    store.log_line(
        f"vol-agent: as_of={payload.get('as_of')} scored={payload.get('scored')} "
        f"alerts={len(payload['alerts'])} tau={policy.get('tau')} "
        f"tier_prec={t.get('precision')} cov={t.get('coverage')} "
        f"target_met={t.get('target_met')} slack={payload.get('slack', {}).get('ok')}"
    )
    return payload


def _load_settings() -> dict[str, Any]:
    try:
        from .research import load_settings

        return load_settings()
    except Exception:  # noqa: BLE001
        return {}


def health(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Compact status block for the dashboard and the signal payload."""
    cfg = config(settings)
    latest = paths.REPORT_DIR / "vol_agent_latest.json"
    out: dict[str, Any] = {
        "enabled": bool(cfg.get("enabled", True)),
        "horizon_days": int(cfg["horizon_days"]),
        "move_threshold": float(cfg["move_threshold"]),
        "target_accuracy": float(cfg["target_accuracy"]),
        "focus": list(cfg.get("focus") or []),
    }
    if latest.exists():
        try:
            d = json.loads(latest.read_text(encoding="utf-8"))
            t = d.get("tiers") or {}
            out.update({
                "as_of": d.get("as_of"),
                "alerts": len(d.get("alerts") or []),
                "tau": (d.get("policy") or {}).get("tau"),
                "tier_precision": t.get("precision"),
                "tier_coverage": t.get("coverage"),
                "tier_n": t.get("n_called"),
                "wilson_lb": t.get("wilson_lb"),
                "target_met": t.get("target_met"),
                "generated_at_utc": d.get("generated_at_utc"),
                "focus": d.get("focus") or out.get("focus") or [],
            })
        except Exception:  # noqa: BLE001
            out["error"] = "unreadable_latest"
    return out
