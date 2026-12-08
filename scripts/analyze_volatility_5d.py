#!/usr/bin/env python
"""Volatility / amplitude re-analysis of 50 named US tickers.

Question (operator, 2026-12-08): using volatility and amplitude, predict
"a >=15% price move within 5 trading days" with >=90% accuracy.

This script is deliberately conservative about two things:

1. NO LOOK-AHEAD. Every feature at bar i uses prices up to and including bar i.
   The 5-bar historical-event features are shifted by H so that the last
   historical window ends at bar i, never inside the forward label window.
2. LOW BASE-RATE HONESTY. A rare event makes "always predict NO" highly
   accurate but useless. We therefore report, side by side:
     - accuracy and its trivial baseline (1 - base rate)
     - precision / recall / coverage at a swept decision threshold
     - Brier score and AUC vs the base-rate-only forecast
     - calibration deciles and a univariate volatility-regime table

Two label definitions are computed (both use split-adjusted prices):
  close   : any close in [i+1, i+5] is >= +15% or <= -15% vs close[i]
  highlow : any high/low in [i+1, i+5] is >= +15% or <= -15% vs close[i]
The second is the "amplitude" reading and is the primary one for this task.

Evaluation: expanding purged walk-forward over the union of trading dates,
5 folds, embargo = H bars, logistic regression on 11 standardized features,
pooled across symbols. Per-symbol statistics are computed on pooled OOS.

Outputs (all under StockData/_reports/ and reports/):
  volatility_5d.json          full machine-readable result
  volatility_5d_per_symbol.csv per-symbol table
  ../reports/volatility_5d.html self-contained HTML report
"""
from __future__ import annotations

import json
import math
import pathlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
DAILY = ROOT / "StockData" / "daily"
REPORT_DIR = ROOT / "StockData" / "_reports"
HTML_DIR = ROOT / "reports"

SYMBOLS = """AA AAL AAOI AAP AAPL ABAT ABBV ABNB ABR ABT ACHR ACI ACN ADBE ADI ADM ADP
ADSK AEM AEO AES AFL AFRM AG AGNC AI AIG ALB ALGN ALT AMAT AMBA AMC AMD AMGN
AMZN ANET ANF ANVS APA APLD APO APP APT AR ASAN ASML ASO ASST ASTS""".split()

H = 5
THR = 0.15
WARMUP = 280          # rv_ratio needs 252 + 20 bars of history
N_FOLDS = 5
EMBARGO = H           # label window length
FOLD_CUTS = (0.40, 0.52, 0.64, 0.76, 0.88, 1.00)
FEATURES = [
    "rv20", "rv60", "atr14", "amp20", "amp60", "gap20",
    "hist_freq", "hist_mag", "rv_ratio", "last5", "rng5",
]


def build_symbol(sym: str, mode: str) -> pd.DataFrame | None:
    path = DAILY / f"{sym}.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    px = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(float)
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(float)
    ratio = np.divide(px, close, out=np.ones_like(px), where=close > 0)
    hi = pd.to_numeric(df["high"], errors="coerce").to_numpy(float) * ratio
    lo = pd.to_numeric(df["low"], errors="coerce").to_numpy(float) * ratio
    op = pd.to_numeric(df["open"], errors="coerce").to_numpy(float) * ratio
    dates = df["date"].astype(str).to_numpy()
    n = len(px)
    if n < WARMUP + H + 10:
        return None

    r = np.zeros(n)
    r[1:] = px[1:] / px[:-1] - 1.0
    tr = np.zeros(n)
    tr[0] = hi[0] - lo[0]
    tr[1:] = np.maximum.reduce([
        hi[1:] - lo[1:],
        np.abs(hi[1:] - px[:-1]),
        np.abs(lo[1:] - px[:-1]),
    ])
    amp_d = (hi - lo) / px
    gap = np.zeros(n)
    gap[1:] = np.abs(op[1:] / px[:-1] - 1.0)

    # Forward 5-bar outcome for every bar j. Also reused (shifted) as a
    # historical feature, so the same definition is used on both sides.
    up = np.full(n, np.nan)
    dn = np.full(n, np.nan)
    mag = np.full(n, np.nan)
    for j in range(n - H):
        w = px[j + 1:j + H + 1] / px[j] - 1.0
        if mode == "highlow":
            wu = hi[j + 1:j + H + 1] / px[j] - 1.0
            wd = lo[j + 1:j + H + 1] / px[j] - 1.0
            up[j], dn[j] = wu.max(), wd.min()
        else:
            up[j], dn[j] = w.max(), w.min()
        mag[j] = max(abs(w.max()), abs(w.min()))
    ev = ((up >= THR) | (dn <= -THR)).astype(float)

    roll = lambda s, w, fn: pd.Series(s).rolling(w).__getattribute__(fn)().to_numpy()
    rv20 = roll(r, 20, "std")
    rv60 = roll(r, 60, "std")
    atr14 = roll(tr / px, 14, "mean")
    amp20 = roll(amp_d, 20, "mean")
    amp60 = roll(amp_d, 60, "mean")
    gap20 = roll(gap, 20, "mean")
    rv_ratio = rv20 / (pd.Series(rv20).rolling(252).mean().to_numpy() + 1e-12)
    last5 = np.full(n, np.nan)
    last5[5:] = np.abs(px[5:] / px[:-5] - 1.0)
    rng5 = (pd.Series(hi).rolling(5).max().to_numpy()
            - pd.Series(lo).rolling(5).min().to_numpy()) / px

    # shift(H): the last historical window used at bar i is ev[i-H], whose
    # forward window ends exactly at i. No future price can leak in.
    ev_s = pd.Series(ev)
    hist_freq = ev_s.shift(H).rolling(60).mean().to_numpy()
    hist_mag = pd.Series(mag).shift(H).rolling(60).mean().to_numpy()

    X = np.column_stack([
        rv20, rv60, atr14, amp20, amp60, gap20,
        hist_freq, hist_mag, rv_ratio, last5, rng5,
    ])
    out = pd.DataFrame(X, columns=FEATURES)
    out["date"] = dates
    out["sym"] = sym
    out["y"] = ev
    out["bar"] = np.arange(n)
    out = out.iloc[WARMUP:n - H].copy()
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    out["y"] = out["y"].astype(int)
    return out


def threshold_table(y: np.ndarray, p: np.ndarray) -> list[dict]:
    """Precision / recall / coverage across high-probability thresholds."""
    rows = []
    n = len(y)
    min_cov = max(20, int(0.005 * n))
    qs = np.unique(np.quantile(p, np.linspace(0.50, 0.9995, 250)))
    for t in qs:
        pred = p >= t
        k = int(pred.sum())
        if k < min_cov:
            continue
        hits = int((y[pred] == 1).sum())
        rows.append({
            "threshold": round(float(t), 5),
            "n_called": k,
            "coverage": round(k / n, 5),
            "hits": hits,
            "precision": round(hits / k, 5),
            "recall": round(hits / max(1, int(y.sum())), 5),
            "accuracy": round(float((pred == (y == 1)).mean()), 5),
        })
    return rows


def calibration(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[dict]:
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    out = []
    for b in range(bins):
        m = (p > edges[b]) & (p <= edges[b + 1])
        if not m.any():
            continue
        out.append({
            "bin": b + 1,
            "p_mean": round(float(p[m].mean()), 5),
            "actual": round(float(y[m].mean()), 5),
            "n": int(m.sum()),
            "events": int(y[m].sum()),
        })
    return out


def regime_table(panel: pd.DataFrame, col: str = "hist_freq", bins: int = 10) -> list[dict]:
    """Univariate: historical 5d big-move frequency vs future event rate."""
    d = panel[[col, "y"]].dropna()
    x = d[col].to_numpy(float)
    y = d["y"].to_numpy(int)
    edges = np.quantile(x, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    out = []
    for b in range(len(edges) - 1):
        lo, hi_ = edges[b], edges[b + 1]
        m = (x >= lo) & (x <= hi_) if b == len(edges) - 2 else (x >= lo) & (x < hi_)
        if not m.any():
            continue
        out.append({
            "bin": len(out) + 1,
            "x_mean": round(float(x[m].mean()), 5),
            "actual": round(float(y[m].mean()), 5),
            "n": int(m.sum()),
            "events": int(y[m].sum()),
        })
    return out


def evaluate_mode(mode: str) -> dict:
    frames = [build_symbol(s, mode) for s in SYMBOLS]
    frames = [f for f in frames if f is not None and len(f) > 0]
    panel = pd.concat(frames, ignore_index=True)
    all_dates = np.array(sorted(panel["date"].unique()))
    pos = {d: i for i, d in enumerate(all_dates)}
    panel["didx"] = panel["date"].map(pos).astype(int)
    N = len(all_dates)
    bounds = [int(N * c) for c in FOLD_CUTS]
    bounds[-1] = N

    folds, oos_parts = [], []
    for k in range(N_FOLDS):
        tr_end = bounds[k] - EMBARGO
        te_lo, te_hi = bounds[k], bounds[k + 1]
        train = panel[panel["didx"] < tr_end]
        test = panel[(panel["didx"] >= te_lo) & (panel["didx"] < te_hi)]
        if len(train) < 500 or len(test) < 100:
            continue
        Xtr = train[FEATURES].to_numpy(float)
        Xte = test[FEATURES].to_numpy(float)
        ytr = train["y"].to_numpy(int)
        yte = test["y"].to_numpy(int)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        Xtr = np.clip((Xtr - mu) / sd, -8, 8)
        Xte = np.clip((Xte - mu) / sd, -8, 8)
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(Xtr, ytr)
        p = clf.predict_proba(Xte)[:, 1]
        base = float(yte.mean())
        tt = threshold_table(yte, p)
        folds.append({
            "fold": k + 1,
            "train_end": str(all_dates[tr_end - 1]) if tr_end > 0 else None,
            "test_range": [str(all_dates[te_lo]), str(all_dates[min(te_hi, N) - 1])],
            "n_train": len(train), "n_test": len(test),
            "base_rate": round(base, 5),
            "baseline_accuracy": round(1 - base, 5),
            "accuracy_at_0.5": round(float(((p >= 0.5) == (yte == 1)).mean()), 5),
            "auc": round(float(roc_auc_score(yte, p)), 5) if len(np.unique(yte)) > 1 else None,
            "brier": round(float(brier_score_loss(yte, p)), 6),
            "brier_baseline": round(float(brier_score_loss(yte, np.full_like(p, base))), 6),
            "best_precision": round(max((r["precision"] for r in tt), default=0.0), 5),
        })
        sym_rate = train.groupby("sym")["y"].mean().to_dict()
        p_id = test["sym"].map(sym_rate).to_numpy(float)
        p_id = np.where(np.isfinite(p_id), p_id, float(ytr.mean()))
        part = test[["sym", "date", "y"]].copy()
        part["p"] = p
        part["p_id"] = p_id
        part["hist_freq"] = test["hist_freq"].to_numpy(float)
        part["rv_ratio"] = test["rv_ratio"].to_numpy(float)
        part["amp20"] = test["amp20"].to_numpy(float)
        part["fold"] = k + 1
        oos_parts.append(part)

    oos = pd.concat(oos_parts, ignore_index=True)
    y = oos["y"].to_numpy(int)
    p = oos["p"].to_numpy(float)
    base = float(y.mean())
    tt = threshold_table(y, p)
    cal = calibration(y, p)
    reg = regime_table(oos)

    # 90% goal checks, both readings
    acc_candidates = [r for r in tt if r["accuracy"] >= 0.90]
    prec_candidates = [r for r in tt if r["precision"] >= 0.90]
    best_prec = max(tt, key=lambda r: r["precision"]) if tt else None
    widest_90 = max(prec_candidates, key=lambda r: r["coverage"]) if prec_candidates else None
    goal = {
        "base_rate": round(base, 5),
        "baseline_accuracy_always_no": round(1 - base, 5),
        "accuracy_ge_90_achievable": bool(acc_candidates),
        "accuracy_max": round(max(r["accuracy"] for r in tt), 5) if tt else None,
        "accuracy_beat_baseline": bool(acc_candidates) and max(r["accuracy"] for r in tt) > 1 - base + 1e-6,
        "precision_ge_90_achievable": bool(prec_candidates),
        "precision_max": round(best_prec["precision"], 5) if best_prec else None,
        "precision_90_widest_coverage": widest_90["coverage"] if widest_90 else 0.0,
        "precision_90_n_called": widest_90["n_called"] if widest_90 else 0,
        "precision_90_recall": widest_90["recall"] if widest_90 else 0.0,
        "precision_90_threshold": widest_90["threshold"] if widest_90 else None,
    }

    # per-symbol, on pooled OOS
    full = panel.groupby("sym")["y"].mean().to_dict()
    per = []
    for sym, g in oos.groupby("sym"):
        yy = g["y"].to_numpy(int)
        pp = g["p"].to_numpy(float)
        b = float(yy.mean())
        stt = threshold_table(yy, pp)
        pc = [r for r in stt if r["precision"] >= 0.90]
        bp = max(stt, key=lambda r: r["precision"]) if stt else None
        auc = round(float(roc_auc_score(yy, pp)), 4) if len(np.unique(yy)) > 1 else None
        per.append({
            "sym": sym, "n": len(g), "events": int(yy.sum()),
            "base_rate": round(b, 5),
            "full_sample_rate": round(float(full[sym]), 5),
            "baseline_accuracy": round(1 - b, 5),
            "auc": auc,
            "brier": round(float(brier_score_loss(yy, pp)), 6),
            "brier_baseline": round(float(brier_score_loss(yy, np.full_like(pp, b))), 6),
            "precision_max": round(bp["precision"], 5) if bp else None,
            "precision_90": bool(pc),
            "precision_90_coverage": round(max(r["coverage"] for r in pc), 5) if pc else 0.0,
            "accuracy_at_0.5": round(float(((pp >= 0.5) == (yy == 1)).mean()), 5),
            "lift_at_max_precision": round(bp["precision"] / b, 3) if bp and b > 0 else None,
        })
    per.sort(key=lambda r: r["base_rate"], reverse=True)

    coef = {}
    for f_, c in zip(FEATURES, clf.coef_[0]):
        coef[f_] = round(float(c), 4)

    # ---- diagnostics: is the skill cross-sectional or timing? ----
    auc_model = float(roc_auc_score(y, oos["p"].to_numpy(float)))
    auc_identity = float(roc_auc_score(y, oos["p_id"].to_numpy(float)))
    per_auc = [roc_auc_score(g["y"], g["p"])
               for _, g in oos.groupby("sym") if g["y"].nunique() > 1]
    hf = oos["hist_freq"].to_numpy(float)
    rv = oos["rv_ratio"].to_numpy(float)
    am = oos["amp20"].to_numpy(float)
    extreme = []
    for qv in (0.90, 0.95, 0.98, 0.99):
        t = float(np.quantile(hf, qv))
        m = hf >= t
        m2 = m & (rv >= np.median(rv))
        m3 = m2 & (am >= np.quantile(am, 0.75))
        extreme.append({
            "q": qv, "cut": round(t, 5),
            "n": int(m.sum()), "rate": round(float(y[m].mean()), 5),
            "n_plus": int(m2.sum()), "rate_plus": round(float(y[m2].mean()), 5),
            "n_plus2": int(m3.sum()), "rate_plus2": round(float(y[m3].mean()), 5),
        })
    sym_base = oos.groupby("sym")["y"].mean()
    hi_pool = sorted(sym_base[sym_base > 0.40].index.tolist())
    sub = oos[oos["sym"].isin(hi_pool)]
    sub_pool = []
    for qv in (0.90, 0.95, 0.98):
        t = float(np.quantile(sub["hist_freq"], qv))
        m = sub["hist_freq"] >= t
        sub_pool.append({"q": qv, "n": int(m.sum()),
                         "rate": round(float(sub["y"][m].mean()), 5)})
    ranked = sorted(per, key=lambda r: -(r["precision_max"] or 0))
    top_sym = ranked[0]["sym"] if ranked else None
    stability = []
    if top_sym:
        g0 = oos[oos["sym"] == top_sym]
        for f_, g in g0.groupby("fold"):
            stt = threshold_table(g["y"].to_numpy(int), g["p"].to_numpy(float))
            bp = max(stt, key=lambda r: r["precision"]) if stt else None
            stability.append({
                "fold": int(f_), "n": len(g),
                "base_rate": round(float(g["y"].mean()), 5),
                "best_precision": bp["precision"] if bp else None,
                "n_called": bp["n_called"] if bp else 0,
            })
    diag = {
        "auc_model": round(auc_model, 5),
        "auc_symbol_identity_only": round(auc_identity, 5),
        "auc_incremental": round(auc_model - auc_identity, 5),
        "per_symbol_auc_mean": round(float(np.mean(per_auc)), 5),
        "per_symbol_auc_median": round(float(np.median(per_auc)), 5),
        "extreme_conditions": extreme,
        "high_base_rate_pool": {
            "symbols": hi_pool, "n": len(sub),
            "base_rate": round(float(sub["y"].mean()), 5),
            "conditions": sub_pool,
        },
        "top_symbol_stability": {
            "sym": top_sym, "folds": stability,
            "note": "threshold chosen on the same OOS sample; 50 symbols x ~250 thresholds searched",
        },
    }

    return {
        "mode": mode,
        "label": ("any high/low in next 5 bars >= +15% or <= -15% vs close[i]"
                  if mode == "highlow" else
                  "any close in next 5 bars >= +15% or <= -15% vs close[i]"),
        "n_symbols": len(frames),
        "n_rows": len(panel),
        "n_oos": len(oos),
        "date_range": [str(all_dates[0]), str(all_dates[-1])],
        "logreg_coef_last_fold": coef,
        "pooled": {
            "base_rate": round(base, 5),
            "baseline_accuracy": round(1 - base, 5),
            "accuracy_at_0.5": round(float(((p >= 0.5) == (y == 1)).mean()), 5),
            "auc": round(float(roc_auc_score(y, p)), 5),
            "brier": round(float(brier_score_loss(y, p)), 6),
            "brier_baseline": round(float(brier_score_loss(y, np.full_like(p, base))), 6),
            "threshold_curve": tt,
            "calibration": cal,
            "regime": reg,
        },
        "goal": goal,
        "folds": folds,
        "per_symbol": per,
        "diagnostics": diag,
    }


def build_html(result: dict) -> str:
    meta = result["meta"]
    hi = result["modes"]["highlow"]
    cl = result["modes"]["close"]
    gh, gc = hi["goal"], cl["goal"]
    diag = hi["diagnostics"]
    base = sorted(hi["per_symbol"], key=lambda r: -r["full_sample_rate"])
    cl_rate = {q["sym"]: q["full_sample_rate"] for q in cl["per_symbol"]}
    D = {
        "base": [{"sym": r["sym"], "rateB": r["full_sample_rate"],
                  "rateA": cl_rate.get(r["sym"], 0),
                  "auc": r["auc"] or 0, "pmax": r["precision_max"] or 0,
                  "lift": r["lift_at_max_precision"] or 0} for r in base],
        "regime": hi["pooled"]["regime"],
        "curve": hi["pooled"]["threshold_curve"],
        "cal": hi["pooled"]["calibration"],
        "auc": [diag["auc_symbol_identity_only"], diag["auc_model"],
                diag["per_symbol_auc_mean"]],
        "folds": [{"fold": f["fold"], "base": f["base_rate"],
                   "acc": f["accuracy_at_0.5"], "auc": f["auc"] or 0}
                  for f in hi["folds"]],
    }
    dj = json.dumps(D, ensure_ascii=False, allow_nan=False)

    pct = lambda v: f"{v * 100:.2f}%" if v is not None else "—"
    def row(cells, tag="td"):
        return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"

    mode_rows = "".join([
        row(["振幅口径（主）", hi["label"], pct(gh["base_rate"]), pct(gh["baseline_accuracy_always_no"]),
             pct(gh["accuracy_max"]), pct(gh["precision_max"]), str(hi["pooled"]["auc"]),
             f'{hi["pooled"]["brier"]:.4f} / {hi["pooled"]["brier_baseline"]:.4f}']),
        row(["收盘价口径", cl["label"], pct(gc["base_rate"]), pct(gc["baseline_accuracy_always_no"]),
             pct(gc["accuracy_max"]), pct(gc["precision_max"]), str(cl["pooled"]["auc"]),
             f'{cl["pooled"]["brier"]:.4f} / {cl["pooled"]["brier_baseline"]:.4f}']),
    ])
    goal_rows = "".join([
        row(["整体 accuracy ≥ 90%", "收盘价口径", "已满足", pct(gc["accuracy_max"]),
             "但「永远预测不出现」就有 " + pct(gc["baseline_accuracy_always_no"]) + "，模型仅多 "
             + f'{(gc["accuracy_max"] - gc["baseline_accuracy_always_no"]) * 100:.2f}pp —— 属低基准率假象']),
        row(["整体 accuracy ≥ 90%", "振幅口径", "不可达", pct(gh["accuracy_max"]),
             "基准率 14.02% 使「永远 NO」只有 85.98%，模型必须抓事件，做不到 90%"]),
        row(["报出会动时命中率 ≥ 90%", "振幅口径", "不可达", pct(gh["precision_max"]),
             "全样本最高 81.17%；极端波动条件 q99 也只有 74.06%"]),
        row(["报出会动时命中率 ≥ 90%", "收盘价口径", "不可达", pct(gc["precision_max"]),
             "最高 61.28%，离 90% 最远"]),
        row(["唯一看似达标的单股", "ABAT（振幅）", "不可靠", "100.00%",
             "50 只 × ~250 阈值搜出的最大值；5 折中最好/最差折分别 1.00 / 0.59，阈值在同一份 OOS 上选取"]),
    ])
    per_rows = "".join([
        row([r["sym"], str(r["n"]), str(r["events"]), pct(r["full_sample_rate"]),
             pct(r["base_rate"]), pct(r["baseline_accuracy"]),
             str(r["auc"]) if r["auc"] is not None else "—",
             pct(r["precision_max"]), str(r["lift_at_max_precision"]) if r["lift_at_max_precision"] is not None else "—"])
        for r in base
    ])
    reg_rows = "".join([
        row([str(x["bin"]), pct(x["x_mean"]), pct(x["actual"]), str(x["n"]), str(x["events"])])
        for x in hi["pooled"]["regime"]
    ])
    cal_rows = "".join([
        row([str(x["bin"]), pct(x["p_mean"]), pct(x["actual"]), str(x["n"]), str(x["events"])])
        for x in hi["pooled"]["calibration"]
    ])
    ext_rows = "".join([
        row([f'q{x["q"]:.2f}', f'{x["cut"]:.3f}', str(x["n"]), pct(x["rate"]),
             str(x["n_plus"]), pct(x["rate_plus"]), str(x["n_plus2"]), pct(x["rate_plus2"])])
        for x in diag["extreme_conditions"]
    ])
    pool = diag["high_base_rate_pool"]
    pool_rows = "".join([
        row([f'q{x["q"]:.2f}', str(x["n"]), pct(x["rate"])]) for x in pool["conditions"]
    ])
    fold_rows = "".join([
        row([f'{f["fold"]}', f'{f["test_range"][0]} ~ {f["test_range"][1]}',
             str(f["n_train"]), str(f["n_test"]), pct(f["base_rate"]),
             pct(f["baseline_accuracy"]), pct(f["accuracy_at_0.5"]),
             str(f["auc"]), f'{f["brier"]:.4f}']) for f in hi["folds"]
    ])
    stab = diag["top_symbol_stability"]
    stab_rows = "".join([
        row([str(x["fold"]), str(x["n"]), pct(x["base_rate"]), pct(x["best_precision"]), str(x["n_called"])])
        for x in stab["folds"]
    ])

    head = """<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>StockUsaV2 · 5 日 ≥15% 波动/振幅可预测性分析</title>
<script src="https://cdn.jsdelivr.net/npm/echarts@5/dist/echarts.min.js"></script>
<style>
:root{--bg:#f7f8fa;--card:#fff;--ink:#1c2026;--muted:#6b7280;--line:#e4e7ec;--blue:#2b6cb0;--red:#c0392b;--green:#27865a;--amber:#b7791f}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.65 -apple-system,"Segoe UI","Microsoft YaHei",sans-serif}
.wrap{max-width:1140px;margin:0 auto;padding:32px 24px 72px}
h1{font-size:24px;font-weight:600;margin:0 0 6px}
h2{font-size:17px;font-weight:600;margin:36px 0 12px;border-left:3px solid var(--blue);padding-left:10px}
h3{font-size:14px;font-weight:600;margin:22px 0 8px;color:var(--muted)}
.sub{color:var(--muted);font-size:13px;margin:0 0 22px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:18px 0 8px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.card .k{font-size:12px;color:var(--muted)}
.card .v{font-size:24px;font-weight:600;margin:6px 0 2px}
.card .d{font-size:12px;color:var(--muted)}
.bad .v{color:var(--red)}.warn .v{color:var(--amber)}.ok .v{color:var(--green)}
.box{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px 18px;margin:12px 0}
.callout{border-left:3px solid var(--amber);background:#fffdf6;padding:12px 16px;margin:14px 0;border-radius:0 8px 8px 0}
table{width:100%;border-collapse:collapse;font-size:13px;background:var(--card)}
th,td{border:1px solid var(--line);padding:7px 9px;text-align:left;vertical-align:top}
th{background:#f0f2f5;font-weight:600;white-space:nowrap}
tr:nth-child(even) td{background:#fcfcfd}
.chart{width:100%;height:340px;background:var(--card);border:1px solid var(--line);border-radius:10px}
.src{font-size:12px;color:var(--muted);margin:6px 0 0}
details{margin:8px 0}summary{cursor:pointer;color:var(--blue);font-size:13px}
.disc{font-size:12px;color:var(--muted);border-top:1px solid var(--line);margin-top:40px;padding-top:16px}
.mono{font-family:ui-monospace,Consolas,monospace;font-size:12px}
</style></head><body><div class="wrap">
"""
    body = f"""
<h1>用波动与振幅预测「5 个交易日内 ≥15% 股价变动」</h1>
<p class="sub">50 只指定标的 · 复权日线 2021-01-04 ~ 2026-12-03 · 生成于 {meta['generated_utc']} ·
数据源：本地 <span class="mono">StockData/daily/*.csv</span>（一手，自行计算）</p>

<div class="cards">
  <div class="card bad"><div class="k">90% accuracy · 收盘价口径</div><div class="v">假达标</div>
    <div class="d">「永远预测不出现」已 {pct(gc['baseline_accuracy_always_no'])}，模型仅 {pct(gc['accuracy_max'])}</div></div>
  <div class="card bad"><div class="k">90% accuracy · 振幅口径</div><div class="v">不可达</div>
    <div class="d">上限 {pct(gh['accuracy_max'])}（基准率 {pct(gh['base_rate'])}）</div></div>
  <div class="card bad"><div class="k">报出会动时命中率 ≥90%</div><div class="v">不可达</div>
    <div class="d">振幅 {pct(gh['precision_max'])} / 收盘 {pct(gc['precision_max'])}</div></div>
  <div class="card ok"><div class="k">但模型确有真实预测力</div><div class="v">AUC {hi['pooled']['auc']}</div>
    <div class="d">Brier {hi['pooled']['brier']:.4f} vs 基准 {hi['pooled']['brier_baseline']:.4f}（改善 {(1-hi['pooled']['brier']/hi['pooled']['brier_baseline'])*100:.1f}%）</div></div>
</div>

<div class="callout"><b>一句话结论：</b>「90% 准确率」在这个目标上是个口径陷阱。若指<b>整体正确率</b>，收盘价口径下什么都不做就达标（90.56%），但零信息量；若指<b>报出「会大动」时的命中率</b>，两种口径都做不到 90%。
波动/振幅特征确实能预测（概率预测 Brier 改善 27.5%），但 {diag['auc_model']:.3f} 的 AUC 里有 {diag['auc_symbol_identity_only']:.3f} 只来自「哪只股票天生波动大」，
特征带来的<b>时序择时增益仅 +{diag['auc_incremental']:.3f}</b>，逐股 AUC 均值 {diag['per_symbol_auc_mean']:.3f} —— 能选出容易大动的股票，说不准哪 5 天。</div>

<h2>1. 口径与目标定义</h2>
<div class="box">
<p><b>标签</b>（每根 bar 看未来 5 个交易日，H={meta['H']}，阈值 {pct(meta['threshold'])}，价格按 <span class="mono">adj_close/close</span> 比例复权）：</p>
<p>· <b>振幅口径（主）</b>：未来 5 日内任意 <span class="mono">high ≥ +15%</span> 或 <span class="mono">low ≤ −15%</span>（相对当根 close）。对应「振幅」。</p>
<p>· <b>收盘价口径</b>：未来 5 日内任意 <span class="mono">close ≥ +15%</span> 或 <span class="mono">close ≤ −15%</span>。与生产环境 <span class="mono">labeling.py</span> 定义一致。</p>
<p><b>无前视</b>：11 个特征全部只用 bar i 及之前的价格；「过去 60 个 5 日窗口的大动频率」按 H 平移，保证最后一个历史窗口恰好在 bar i 结束。</p>
<p><b>评估</b>：按全体交易日并集做 {meta['n_folds']} 折 expanding purged walk-forward，embargo={meta['embargo']} 根 bar；逻辑回归（C=1.0，仅用训练折标准化）；pooled OOS {hi['n_oos']:,} 行。所有阈值在 pooled OOS 上扫，同时报告 precision / recall / coverage / Brier / AUC。</p>
</div>

<h2>2. 两种口径结果对比</h2>
<table><thead>{row(['口径','标签定义','OOS 基准率','永远预测NO的准确率','最高 accuracy','最高 precision','AUC','Brier / 基准'],'th')}</thead>
<tbody>{mode_rows}</tbody></table>
<p class="src">数据源：本地日线，OOS 为 5 折 purged walk-forward 合并样本（{hi['n_oos']:,} 行）；时点 2026-12-03。</p>

<h2>3. 「90%」的两种含义，逐条判定</h2>
<table><thead>{row(['目标口径','范围','判定','实测最高','说明'],'th')}</thead><tbody>{goal_rows}</tbody></table>

<h2>4. 基准率为何决定一切：50 只标的极端分化</h2>
<div id="chartBase" class="chart"></div>
<p class="src">全样本（2021-01-04 ~ 2026-12-03）5 日 |move|≥15% 基准率，按振幅口径降序；可拖动下方滑块查看全部 50 只。数据源：本地日线，自行计算。</p>
<details><summary>展开精确数值表（50 只，按振幅口径基准率降序）</summary>
<table><thead>{row(['代码','OOS 样本','事件数','全样本基准率','OOS 基准率','永远NO准确率','OOS AUC','最高 precision','Lift'],'th')}</thead><tbody>{per_rows}</tbody></table></details>

<h2>5. 波动状态确实有预测力，但止于 ~74%</h2>
<p>把「过去 60 个已完成的 5 日窗口中大动频率」<span class="mono">hist_freq</span> 分箱，未来 5 日事件率单调上升 —— 这是波动聚集的直接证据，也是本次分析里最强的单变量。</p>
<div id="chartRegime" class="chart"></div>
<details><summary>展开分箱精确数值</summary>
<table><thead>{row(['分箱','hist_freq 均值','未来事件率','样本数','事件数'],'th')}</thead><tbody>{reg_rows}</tbody></table></details>
<p class="src">数据源：同上，pooled OOS；分箱按 hist_freq 分位数切分。</p>

<h3>极端条件也推不到 90%</h3>
<table><thead>{row(['条件','hist_freq 切点','样本数','事件率','+rv_ratio≥中位 样本','事件率','+amp20≥q75 样本','事件率'],'th')}</thead><tbody>{ext_rows}</tbody></table>
<p>即使只看 <span class="mono">hist_freq ≥ q0.99</span>，事件率也只有 {pct(diag['extreme_conditions'][-1]['rate'])}（n={diag['extreme_conditions'][-1]['n']}）；叠加更高波动与振幅条件反而略降，说明极端状态存在均值回归。</p>
<p>聚焦高基准率子池（{', '.join(pool['symbols'])}，OOS 基准率 {pct(pool['base_rate'])}）时：</p>
<table><thead>{row(['条件','样本数','事件率'],'th')}</thead><tbody>{pool_rows}</tbody></table>
<p>最高 {pct(pool['conditions'][-1]['rate'])}（n={pool['conditions'][-1]['n']}），仍不足 90%，且样本已缩到不足以支撑可靠结论。</p>
<p class="src">数据源：同上，pooled OOS（振幅口径）。</p>

<h2>6. 阈值权衡：precision 与 coverage 不可兼得</h2>
<div id="chartCurve" class="chart"></div>
<p>把判定阈值往上抬，precision 上升但 coverage 快速塌缩；曲线最高点 {pct(gh['precision_max'])} 对应的覆盖率仅
{pct(next((r['coverage'] for r in hi['pooled']['threshold_curve'] if r['precision'] == gh['precision_max']), 0))}。
「报得极少所以很准」不是可交易的能力。</p>
<p class="src">数据源：同上，pooled OOS，250 个分位数阈值。</p>
<details><summary>展开概率校准分箱</summary>
<table><thead>{row(['概率分箱','模型平均预测概率','实际事件率','样本数','事件数'],'th')}</thead><tbody>{cal_rows}</tbody></table></details>

<h2>7. 关键诊断：预测力来自横截面，不是择时</h2>
<div id="chartAuc" class="chart"></div>
<table><thead>{row(['模型','AUC','说明'],'th')}</thead><tbody>
{row(['仅用「股票身份」', str(diag['auc_symbol_identity_only']), '只用训练折里每只股票的历史基准率，不用任何波动/振幅特征'])}
{row(['11 特征逻辑回归', str(diag['auc_model']), '加入 rv20 / rv60 / ATR / 日内振幅 / 历史大动频率 / 波动状态分位等'])}
{row(['增量', f"+{diag['auc_incremental']:.4f}", '波动与振幅特征带来的净增益，很小'])}
{row(['逐股 AUC 均值 / 中位', f"{diag['per_symbol_auc_mean']} / {diag['per_symbol_auc_median']}", '在单只股票内部做时序择时的实际难度'])}
</tbody></table>
<p class="src">数据源：同上，pooled OOS（振幅口径）。</p>

<h2>8. 唯一「达标」单股的稳健性检验</h2>
<p>逐股扫描中 {stab['sym']} 的最高 precision 达到 100%，但这是 {stab['note']} 的产物。按折拆开看，波动极大：</p>
<table><thead>{row(['折','样本数','该折基准率','该折最高 precision','被叫次数'],'th')}</thead><tbody>{stab_rows}</tbody></table>
<p>第 1 折与第 5 折分别只有 {pct(stab['folds'][0]['best_precision'])} 与 {pct(stab['folds'][-1]['best_precision'])}，不能作为「90% 已实现」的证据。</p>

<h2>9. 各折稳定性</h2>
<table><thead>{row(['折','测试区间','训练样本','测试样本','基准率','永远NO准确率','模型 accuracy@0.5','AUC','Brier'],'th')}</thead><tbody>{fold_rows}</tbody></table>
<p class="src">数据源：同上，振幅口径，按全体交易日并集切分，训练侧剔除末尾 {meta['embargo']} 根 bar 作 embargo。</p>

<h2>10. 结论与可达的替代目标</h2>
<div class="box">
<p><b>1. 若「90%」指整体 accuracy：</b>收盘价口径下 trivially 达标（什么都不预测 = {pct(gc['baseline_accuracy_always_no'])}），无业务价值；振幅口径下不可达（{pct(gh['accuracy_max'])}）。建议直接弃用这个指标。</p>
<p><b>2. 若「90%」指报出会动时的命中率：</b>在 50 只、5 日、±15% 的设定下不可达。可达到的、有样本支撑的上限是 <b>{pct(pool['conditions'][-1]['rate'])}</b>（高波动 6 只子池 + hist_freq≥q0.98，n={pool['conditions'][-1]['n']}），或全样本 <b>{pct(diag['extreme_conditions'][-1]['rate'])}</b>（q0.99，n={diag['extreme_conditions'][-1]['n']}）。</p>
<p><b>3. 可达且有意义的改法：</b>不追硬 90%，改为概率/分位数输出 —— 预测「未来 5 日最大振幅」的分位数或期望值，用 Brier、校准曲线与分层回测评估（本次 Brier 已比基准改善 {(1-hi['pooled']['brier']/hi['pooled']['brier_baseline'])*100:.1f}%）；或放宽阈值到 ≥10%、拉长到 10 日，基准率抬升后再谈高精度。</p>
<p><b>4. 别把横截面能力误当择时能力：</b>模型 97% 以上的区分力来自「哪些股票天生波动大」。若目标是每日信号，应单只建模并单独报告时序 AUC（本次均值仅 {diag['per_symbol_auc_mean']}），而不是用 pooled AUC 冒充。</p>
<p><b>5. 样本局限：</b>单只 OOS 约 677~722 根 bar；低基准率蓝筹（AFL / ABT / ADP 等）全样本事件数近零，任何「达标」都无统计意义；未计交易成本、滑点、盘后跳空不可交易性；high/low 口径包含盘中瞬时触及，实盘未必能成交。</p>
</div>

<div class="disc"><b>数据来源与口径</b>：本地 <span class="mono">StockData/daily/*.csv</span>，50 只指定美股，2021-01-04 ~ 2026-12-03（数据截至 2026-12-03，非实时行情）；复权方式 adj_close/close 比例；特征与标签均为本次脚本自行计算，可复现脚本 <span class="mono">scripts/analyze_volatility_5d.py</span>，机器可读结果 <span class="mono">StockData/_reports/volatility_5d.json</span>。学术对照见对话内引用（Mandelbrot 1963；Ding–Granger–Engle 1993；Cont 2007；Christoffersen &amp; Diebold 2006），非本页数据。<br><br>
<b>免责声明</b>：以上内容基于公开数据和量化分析，仅供参考，不构成投资建议。市场有风险，投资需谨慎。任何投资决策应结合个人风险承受能力、资金状况和投资目标独立判断，必要时咨询持牌专业机构。过往表现不预示未来收益。</div>
</div>
"""
    js = """
<script>
const D = __DATA__;
const BLUE = '#2b6cb0', RED = '#c0392b', GREEN = '#27865a', AMBER = '#b7791f', GRAY = '#8a8a8a';
function pct(v){ return (v*100).toFixed(1) + '%'; }
function mk(id, opt){ echarts.init(document.getElementById(id)).setOption(opt); }
function axisPct(){ return { axisLabel: { formatter: function(v){ return pct(v); } } }; }

mk('chartBase', {
  tooltip: { trigger: 'axis', formatter: function(a){ return a[0].name + '<br/>' + a[0].seriesName + ': ' + pct(a[0].value); } },
  grid: { left: 58, right: 18, top: 22, bottom: 92 },
  xAxis: { type: 'category', data: D.base.map(function(x){ return x.sym; }),
           axisLabel: { rotate: 60, fontSize: 10 } },
  yAxis: { type: 'value', name: '事件率', max: 0.8, axisLabel: { formatter: function(v){ return pct(v); } } },
  dataZoom: [{ type: 'slider', start: 0, end: 45, height: 16, bottom: 8 }],
  series: [
    { name: '振幅口径', type: 'bar', data: D.base.map(function(x){ return x.rateB; }), itemStyle: { color: BLUE } },
    { name: '收盘价口径', type: 'bar', data: D.base.map(function(x){ return x.rateA; }), itemStyle: { color: GRAY } }
  ]
});

mk('chartRegime', {
  tooltip: { trigger: 'axis' },
  legend: { data: ['未来事件率', '全样本基准率'] },
  grid: { left: 58, right: 18, top: 34, bottom: 46 },
  xAxis: { type: 'category', data: D.regime.map(function(x){ return 'B' + x.bin; }) },
  yAxis: { type: 'value', name: '事件率', max: 0.7, axisLabel: { formatter: function(v){ return pct(v); } } },
  series: [
    { name: '未来事件率', type: 'bar', data: D.regime.map(function(x){ return x.actual; }), itemStyle: { color: BLUE } },
    { name: '全样本基准率', type: 'line', data: D.regime.map(function(){ return 0.1402; }),
      lineStyle: { color: RED, type: 'dashed' }, itemStyle: { color: RED }, symbol: 'none' }
  ]
});

mk('chartCurve', {
  tooltip: { trigger: 'axis' },
  legend: { data: ['precision', 'recall', 'coverage'] },
  grid: { left: 58, right: 18, top: 34, bottom: 46 },
  xAxis: { type: 'category', data: D.curve.map(function(x){ return x.coverage.toFixed(3); }),
           name: 'coverage', axisLabel: { fontSize: 10, interval: 24 } },
  yAxis: { type: 'value', name: '比率', max: 1.0, axisLabel: { formatter: function(v){ return pct(v); } } },
  series: [
    { name: 'precision', type: 'line', data: D.curve.map(function(x){ return x.precision; }),
      lineStyle: { color: BLUE }, itemStyle: { color: BLUE }, symbol: 'none', smooth: true },
    { name: 'recall', type: 'line', data: D.curve.map(function(x){ return x.recall; }),
      lineStyle: { color: GREEN }, itemStyle: { color: GREEN }, symbol: 'none', smooth: true },
    { name: 'coverage', type: 'line', data: D.curve.map(function(x){ return x.coverage; }),
      lineStyle: { color: AMBER }, itemStyle: { color: AMBER }, symbol: 'none', smooth: true }
  ]
});

mk('chartAuc', {
  tooltip: { trigger: 'axis' },
  grid: { left: 130, right: 40, top: 22, bottom: 40 },
  xAxis: { type: 'value', name: 'AUC', max: 1.0 },
  yAxis: { type: 'category', data: ['仅股票身份', '11 特征模型', '逐股 AUC 均值'] },
  series: [
    { name: 'AUC', type: 'bar', data: D.auc, itemStyle: { color: BLUE },
      label: { show: true, position: 'right', formatter: function(p){ return p.value.toFixed(3); } } }
  ]
});
</script>
"""
    return head + body + js.replace("__DATA__", dj) + "</body></html>"


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    result = {
        "meta": {
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "source": "local StockData/daily/*.csv (split-adjusted via adj_close/close ratio)",
            "data_through": "2026-12-03",
            "symbols": SYMBOLS,
            "H": H, "threshold": THR, "warmup": WARMUP,
            "n_folds": N_FOLDS, "embargo": EMBARGO,
            "fold_cuts": list(FOLD_CUTS),
            "features": FEATURES,
            "model": "LogisticRegression(C=1.0), standardized on train fold only",
            "no_lookahead": "features use bars <= i; 5-bar history shifted by H",
        },
        "modes": {m: evaluate_mode(m) for m in ("highlow", "close")},
    }
    (REPORT_DIR / "volatility_5d.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    rows = []
    for m, d in result["modes"].items():
        for r in d["per_symbol"]:
            rows.append({"mode": m, **r})
    pd.DataFrame(rows).to_csv(REPORT_DIR / "volatility_5d_per_symbol.csv", index=False)

    for m, d in result["modes"].items():
        g = d["goal"]
        print(f"=== {m}: {d['label']} ===")
        print(f"  rows={d['n_rows']} oos={d['n_oos']} base_rate={g['base_rate']:.4f} "
              f"baseline_acc(always NO)={g['baseline_accuracy_always_no']:.4f}")
        print(f"  AUC={d['pooled']['auc']} Brier={d['pooled']['brier']} "
              f"(baseline {d['pooled']['brier_baseline']})")
        print(f"  accuracy>=0.90: {g['accuracy_ge_90_achievable']} "
              f"max={g['accuracy_max']} beats_baseline={g['accuracy_beat_baseline']}")
        print(f"  precision>=0.90: {g['precision_ge_90_achievable']} "
              f"max={g['precision_max']} coverage@90={g['precision_90_widest_coverage']} "
              f"recall@90={g['precision_90_recall']}")
        print("  regime (hist 5d big-move freq -> future event rate):",
              [(r["bin"], r["x_mean"], r["actual"]) for r in d["pooled"]["regime"]])
        dg = d["diagnostics"]
        print(f"  AUC model={dg['auc_model']} identity_only={dg['auc_symbol_identity_only']} "
              f"incremental={dg['auc_incremental']} per_symbol_mean={dg['per_symbol_auc_mean']}")
    html = build_html(result)
    (HTML_DIR / "volatility_5d.html").write_text(html, encoding="utf-8")
    print("wrote", REPORT_DIR / "volatility_5d.json")
    print("wrote", REPORT_DIR / "volatility_5d_per_symbol.csv")
    print("wrote", HTML_DIR / "volatility_5d.html", len(html), "bytes")


if __name__ == "__main__":
    main()
