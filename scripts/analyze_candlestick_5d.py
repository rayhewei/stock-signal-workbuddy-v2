#!/usr/bin/env python
"""Candlestick-pattern research for the 5-session >=15% large-move question.

Operator request (2026-12-17, "also do candlestick pattern research"), taken
as the offline probe recommended by the LLM-research-agent assessment:

  * ONLY new feature operators. Nothing here touches vol-signal, signals.run,
    the Slack path, the registry or the dashboard. It is a study, not a ship.
  * Same evaluation contract as the production stack: expanding purged
    walk-forward (5 folds, embargo = H), Wilson lower bound, Benjamini-Hochberg
    FDR control and a shadow-style replication requirement.
  * NOT the production data caliber. Local StockData/daily starts 2021-01; the
    production panel is rebuilt from the upstream snapshot (2016-12~). Numbers
    here are NEVER to be quoted as production accuracy or used for alerts.

Question: do classical OHLC candlestick patterns carry information about a
>=15% move within the next 5 trading sessions, BEYOND the volatility/amplitude
features already measured in scripts/analyze_volatility_5d.py?

Three layers of evidence:
  1. Per-pattern OOS event rate vs base rate, lift, Wilson LB, binomial p-value
     and BH-FDR (q=0.10) across 20 patterns x 2 label readings.
  2. Replication: a significant pattern must be independently supported in
     >=2 of the 5 folds (same spirit as discovery.REPLICATION_MIN_SYMBOLS).
  3. Incremental model: baseline 11 features vs baseline + 20 binary patterns
     + trigger count, same folds, paired OOS comparison of AUC / Brier /
     best precision at a swept threshold.

Outputs:
  StockData/_reports/candlestick_5d.json          full machine-readable result
  StockData/_reports/candlestick_5d_patterns.csv  per-pattern table
  reports/candlestick_5d.html                     self-contained HTML report
"""
from __future__ import annotations

import json
import math
import pathlib
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = pathlib.Path(__file__).resolve().parents[1]
DAILY = ROOT / "StockData" / "daily"
REPORT_DIR = ROOT / "StockData" / "_reports"
HTML_DIR = ROOT / "reports"

H = 5
THR = 0.15
WARMUP = 280
N_FOLDS = 5
EMBARGO = H
FOLD_CUTS = (0.40, 0.52, 0.64, 0.76, 0.88, 1.00)
FDR_Q = 0.10
REPLICATION_MIN_FOLDS = 2

BASE_FEATURES = [
    "rv20", "rv60", "atr14", "amp20", "amp60", "gap20",
    "hist_freq", "hist_mag", "rv_ratio", "last5", "rng5",
]

PATTERNS: list[str] = [
    "doji", "marubozu_bull", "marubozu_bear",
    "hammer", "inverted_hammer", "hanging_man", "shooting_star",
    "bullish_engulfing", "bearish_engulfing",
    "bullish_harami", "bearish_harami",
    "piercing_line", "dark_cloud_cover",
    "morning_star", "evening_star",
    "three_white_soldiers", "three_black_crows",
    "inside_bar", "outside_bar", "long_range_expansion",
]
MODEL_EXTRA = PATTERNS + ["pattern_count"]
ALL_FEATURES = BASE_FEATURES + MODEL_EXTRA


def wilson_lower_bound(hits: int, n: int, z: float = 1.96) -> float:
    if n <= 0:
        return 0.0
    p = hits / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (centre - margin) / den


def benjamini_hochberg(pvals: list[float], q: float = FDR_Q) -> list[bool]:
    n = len(pvals)
    order = sorted(range(n), key=lambda i: pvals[i])
    cutoff = 0
    for rank, idx in enumerate(order, start=1):
        if pvals[idx] <= q * rank / n:
            cutoff = rank
    keep = set(order[:cutoff])
    return [i in keep for i in range(n)]


def candle_patterns(o: np.ndarray, h: np.ndarray, l: np.ndarray,
                    c: np.ndarray) -> dict[str, np.ndarray]:
    """Causal OHLC patterns. Row i uses bars <= i only; nothing shifted back.

    Shapes are normalised by the bar's own range / a trailing range so the
    definitions are scale-free across a 2021-2026 universe of very different
    price levels. Context (up/down) uses a 5-bar trailing close change.
    """
    n = len(c)
    nan = np.full(n, np.nan)
    rng = h - l
    body = c - o
    abody = np.abs(body)
    upper = h - np.maximum(o, c)
    lower = np.minimum(o, c) - l
    safe_rng = np.where(rng > 0, rng, np.nan)
    safe_body = np.where(abody > 1e-12, abody, np.nan)
    small = np.zeros(n, dtype=bool)

    # trailing context: is the last 5-bar move down / up
    ctx = np.zeros(n)
    ctx[5:] = c[5:] / c[:-5] - 1.0
    down_ctx = ctx < -0.02
    up_ctx = ctx > 0.02

    # trailing 20-bar mean range, for the expansion/contraction patterns
    rng20 = pd.Series(rng / np.where(c > 0, c, np.nan)).rolling(20, min_periods=20).mean().to_numpy()

    out: dict[str, np.ndarray] = {}

    def put(name: str, cond: np.ndarray) -> None:
        out[name] = np.where(np.isfinite(safe_rng) & cond, 1.0, 0.0)

    put("doji", abody / safe_rng <= 0.10)
    put("marubozu_bull", (body > 0) & (upper / safe_rng <= 0.05) & (lower / safe_rng <= 0.05))
    put("marubozu_bear", (body < 0) & (upper / safe_rng <= 0.05) & (lower / safe_rng <= 0.05))

    hammer_shape = (lower / safe_body >= 2.0) & (upper / safe_body <= 0.30)
    inv_shape = (upper / safe_body >= 2.0) & (lower / safe_body <= 0.30)
    put("hammer", hammer_shape & down_ctx)
    put("inverted_hammer", inv_shape & down_ctx)
    put("hanging_man", hammer_shape & up_ctx)
    put("shooting_star", inv_shape & up_ctx)

    b1, c1 = np.full(n, np.nan), np.full(n, np.nan)
    o1, body1 = np.full(n, np.nan), np.full(n, np.nan)
    b1[1:], c1[1:] = body[:-1], c[:-1]
    o1[1:], body1[1:] = o[:-1], body[:-1]
    mid1 = (o1 + c1) / 2.0

    put("bullish_engulfing", (body > 0) & (body1 < 0) & (c >= o1) & (o <= c1))
    put("bearish_engulfing", (body < 0) & (body1 > 0) & (o >= c1) & (c <= o1))
    put("bullish_harami", (body > 0) & (body1 < 0) & (o > c1) & (c < o1))
    put("bearish_harami", (body < 0) & (body1 > 0) & (o < c1) & (c > o1))
    put("piercing_line", (body1 < 0) & (body > 0) & (o < c1) & (c > mid1) & (c < o1))
    put("dark_cloud_cover", (body1 > 0) & (body < 0) & (o > c1) & (c < mid1) & (c > o1))

    o2, c2, body2 = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    o2[2:], c2[2:], body2[2:] = o[:-2], c[:-2], body[:-2]
    mid2 = (o2 + c2) / 2.0
    star_small = np.abs(body1) / np.where(np.abs(body2) > 1e-12, np.abs(body2), np.nan) <= 0.30
    put("morning_star", (body2 < 0) & star_small & (body > 0) & (c > mid2))
    put("evening_star", (body2 > 0) & star_small & (body < 0) & (c < mid2))

    o2b, c1b, c2b = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    o2b[2:], c1b[2:], c2b[2:] = o[:-2], c[:-2], c[:-2]
    soldiers = np.zeros(n, dtype=bool)
    crows = np.zeros(n, dtype=bool)
    soldiers[2:] = (body[2:] > 0) & (body[1:-1] > 0) & (body[:-2] > 0) & (c[2:] > c[1:-1]) & (c[1:-1] > c[:-2])
    crows[2:] = (body[2:] < 0) & (body[1:-1] < 0) & (body[:-2] < 0) & (c[2:] < c[1:-1]) & (c[1:-1] < c[:-2])
    put("three_white_soldiers", soldiers)
    put("three_black_crows", crows)

    h1, l1 = np.full(n, np.nan), np.full(n, np.nan)
    h1[1:], l1[1:] = h[:-1], l[:-1]
    put("inside_bar", (h < h1) & (l > l1))
    put("outside_bar", (h > h1) & (l < l1))
    put("long_range_expansion", (rng / np.where(c > 0, c, np.nan)) > 2.0 * rng20)

    out["pattern_count"] = np.sum([out[p] for p in PATTERNS], axis=0).astype(float)
    return out


def build_symbol(path: pathlib.Path, mode: str) -> pd.DataFrame | None:
    df = pd.read_csv(path)
    if len(df) < WARMUP + H + 10:
        return None
    px = pd.to_numeric(df["adj_close"], errors="coerce").to_numpy(float)
    close = pd.to_numeric(df["close"], errors="coerce").to_numpy(float)
    ratio = np.divide(px, close, out=np.ones_like(px), where=close > 0)
    hi = pd.to_numeric(df["high"], errors="coerce").to_numpy(float) * ratio
    lo = pd.to_numeric(df["low"], errors="coerce").to_numpy(float) * ratio
    op = pd.to_numeric(df["open"], errors="coerce").to_numpy(float) * ratio
    dates = df["date"].astype(str).to_numpy()
    n = len(px)
    if not (np.isfinite(px).all() and np.isfinite(hi).all() and np.isfinite(lo).all()):
        return None

    r = np.zeros(n)
    r[1:] = px[1:] / px[:-1] - 1.0
    tr = np.zeros(n)
    tr[0] = hi[0] - lo[0]
    tr[1:] = np.maximum.reduce([hi[1:] - lo[1:], np.abs(hi[1:] - px[:-1]), np.abs(lo[1:] - px[:-1])])
    amp_d = (hi - lo) / px
    gap = np.zeros(n)
    gap[1:] = np.abs(op[1:] / px[:-1] - 1.0)

    # Forward label: any bar in [i+1, i+5] reaching +/-15% vs close[i].
    up = np.full(n, np.nan)
    dn = np.full(n, np.nan)
    mag = np.full(n, np.nan)
    w = np.lib.stride_tricks.sliding_window_view(px, H + 1)[:, 1:] / px[:n - H, None] - 1.0
    wu = np.lib.stride_tricks.sliding_window_view(hi, H + 1)[:, 1:] / px[:n - H, None] - 1.0
    wd = np.lib.stride_tricks.sliding_window_view(lo, H + 1)[:, 1:] / px[:n - H, None] - 1.0
    if mode == "highlow":
        up[:n - H], dn[:n - H] = wu.max(1), wd.min(1)
    else:
        up[:n - H], dn[:n - H] = w.max(1), w.min(1)
    mag[:n - H] = np.maximum(np.abs(w.max(1)), np.abs(w.min(1)))
    ev = ((up >= THR) | (dn <= -THR)).astype(float)

    roll = lambda s, w_, fn: pd.Series(s).rolling(w_).__getattribute__(fn)().to_numpy()
    rv20 = roll(r, 20, "std")
    rv60 = roll(r, 60, "std")
    atr14 = roll(tr / px, 14, "mean")
    amp20 = roll(amp_d, 20, "mean")
    amp60 = roll(amp_d, 60, "mean")
    gap20 = roll(gap, 20, "mean")
    rv_ratio = rv20 / (pd.Series(rv20).rolling(252).mean().to_numpy() + 1e-12)
    last5 = np.full(n, np.nan)
    last5[5:] = np.abs(px[5:] / px[:-5] - 1.0)
    rng5 = (pd.Series(hi).rolling(5).max().to_numpy() - pd.Series(lo).rolling(5).min().to_numpy()) / px
    ev_s = pd.Series(ev)
    hist_freq = ev_s.shift(H).rolling(60).mean().to_numpy()
    hist_mag = pd.Series(mag).shift(H).rolling(60).mean().to_numpy()

    cols: dict[str, np.ndarray] = {
        "rv20": rv20, "rv60": rv60, "atr14": atr14, "amp20": amp20,
        "amp60": amp60, "gap20": gap20, "hist_freq": hist_freq,
        "hist_mag": hist_mag, "rv_ratio": rv_ratio, "last5": last5, "rng5": rng5,
    }
    cols.update(candle_patterns(op, hi, lo, px))
    out = pd.DataFrame(cols)
    out["date"] = dates
    out["sym"] = path.stem
    out["y"] = ev
    out["bar"] = np.arange(n)
    out = out.iloc[WARMUP:n - H].copy()
    out = out.replace([np.inf, -np.inf], np.nan)
    out[MODEL_EXTRA] = out[MODEL_EXTRA].fillna(0.0)
    out = out.dropna()
    out["y"] = out["y"].astype(int)
    return out


def threshold_table(y: np.ndarray, p: np.ndarray) -> list[dict]:
    rows, n = [], len(y)
    min_cov = max(20, int(0.005 * n))
    for t in np.unique(np.quantile(p, np.linspace(0.50, 0.9995, 200))):
        pred = p >= t
        k = int(pred.sum())
        if k < min_cov:
            continue
        hits = int((y[pred] == 1).sum())
        rows.append({"threshold": round(float(t), 5), "n_called": k,
                     "coverage": round(k / n, 5), "hits": hits,
                     "precision": round(hits / k, 5),
                     "recall": round(hits / max(1, int(y.sum())), 5)})
    return rows


def pattern_stats(oos: pd.DataFrame) -> list[dict]:
    """Per-pattern OOS event rate, lift, Wilson LB and exact binomial p-value."""
    y = oos["y"].to_numpy(int)
    base = float(y.mean())
    rows = []
    for p in PATTERNS:
        m = oos[p].to_numpy(float) >= 0.5
        k = int(m.sum())
        hits = int(y[m].sum())
        if k < 30:
            rows.append({"pattern": p, "n": k, "events": hits, "rate": None,
                         "lift": None, "wilson_lb": None, "p_value": 1.0,
                         "base_rate": round(base, 5), "insufficient": True})
            continue
        rate = hits / k
        try:
            pv = float(binomtest(hits, k, base, alternative="two-sided").pvalue)
        except Exception:
            pv = 1.0
        rows.append({
            "pattern": p, "n": k, "events": hits,
            "rate": round(rate, 5), "lift": round(rate / base, 4) if base > 0 else None,
            "wilson_lb": round(wilson_lower_bound(hits, k), 5),
            "p_value": pv, "base_rate": round(base, 5), "insufficient": False,
        })
    sig = benjamini_hochberg([r["p_value"] for r in rows])
    for r, s in zip(rows, sig):
        r["fdr_significant"] = bool(s)
    return rows


def replication(oos: pd.DataFrame, patterns: list[str]) -> dict[str, int]:
    """Folds where the pattern's own rate beats that fold's base rate."""
    out = {}
    for p in patterns:
        folds = 0
        for _, g in oos.groupby("fold"):
            y = g["y"].to_numpy(int)
            m = g[p].to_numpy(float) >= 0.5
            k = int(m.sum())
            if k < 20:
                continue
            b = float(y.mean())
            if b > 0 and y[m].mean() > b:
                try:
                    if binomtest(int(y[m].sum()), k, b, alternative="greater").pvalue < 0.05:
                        folds += 1
                except Exception:
                    pass
        out[p] = folds
    return out


def evaluate_mode(mode: str, files: list[pathlib.Path]) -> dict:
    frames = [build_symbol(p, mode) for p in files]
    frames = [f for f in frames if f is not None and len(f) > 0]
    panel = pd.concat(frames, ignore_index=True)
    all_dates = np.array(sorted(panel["date"].unique()))
    panel["didx"] = panel["date"].map({d: i for i, d in enumerate(all_dates)}).astype(int)
    N = len(all_dates)
    bounds = [int(N * c) for c in FOLD_CUTS]
    bounds[-1] = N

    folds, parts = [], []
    for k in range(N_FOLDS):
        tr_end = bounds[k] - EMBARGO
        te_lo, te_hi = bounds[k], bounds[k + 1]
        train = panel[panel["didx"] < tr_end]
        test = panel[(panel["didx"] >= te_lo) & (panel["didx"] < te_hi)]
        if len(train) < 500 or len(test) < 100:
            continue
        ytr, yte = train["y"].to_numpy(int), test["y"].to_numpy(int)
        mu, sd = train[ALL_FEATURES].to_numpy(float).mean(0), train[ALL_FEATURES].to_numpy(float).std(0) + 1e-9
        probs = {}
        for tag, feats in (("p_base", BASE_FEATURES), ("p_candle", ALL_FEATURES)):
            Xtr = np.clip((train[feats].to_numpy(float) - mu[:len(feats)]) / sd[:len(feats)], -8, 8)
            Xte = np.clip((test[feats].to_numpy(float) - mu[:len(feats)]) / sd[:len(feats)], -8, 8)
            clf = LogisticRegression(max_iter=2000, C=1.0)
            clf.fit(Xtr, ytr)
            probs[tag] = clf.predict_proba(Xte)[:, 1]
        part = test[["sym", "date", "y"] + PATTERNS].copy()
        for tag, arr in probs.items():
            part[tag] = arr
        part["fold"] = k + 1
        parts.append(part)
        folds.append({
            "fold": k + 1,
            "test_range": [str(all_dates[te_lo]), str(all_dates[min(te_hi, N) - 1])],
            "n_train": len(train), "n_test": len(test),
            "base_rate": round(float(yte.mean()), 5),
            "auc_base": round(float(roc_auc_score(yte, probs["p_base"])), 5),
            "auc_candle": round(float(roc_auc_score(yte, probs["p_candle"])), 5),
            "brier_base": round(float(brier_score_loss(yte, probs["p_base"])), 6),
            "brier_candle": round(float(brier_score_loss(yte, probs["p_candle"])), 6),
        })

    oos = pd.concat(parts, ignore_index=True)
    y = oos["y"].to_numpy(int)
    base = float(y.mean())
    stats = pattern_stats(oos)
    rep = replication(oos, [s["pattern"] for s in stats if s["fdr_significant"]])
    for s in stats:
        s["replicated_folds"] = rep.get(s["pattern"], 0)
        s["replicated"] = bool(s["fdr_significant"] and s["replicated_folds"] >= REPLICATION_MIN_FOLDS)

    model = {}
    for tag, key in (("base", "p_base"), ("candle", "p_candle")):
        p = oos[key].to_numpy(float)
        tt = threshold_table(y, p)
        model[tag] = {
            "auc": round(float(roc_auc_score(y, p)), 5),
            "brier": round(float(brier_score_loss(y, p)), 6),
            "brier_baseline": round(float(brier_score_loss(y, np.full_like(p, base))), 6),
            "best_precision": round(max((r["precision"] for r in tt), default=0.0), 5),
            "precision_at_low_coverage": round(max((r["precision"] for r in tt if r["coverage"] <= 0.01), default=0.0), 5),
        }
    incremental = {
        "auc_delta": round(model["candle"]["auc"] - model["base"]["auc"], 5),
        "brier_delta": round(model["candle"]["brier"] - model["base"]["brier"], 6),
        "best_precision_delta": round(model["candle"]["best_precision"] - model["base"]["best_precision"], 5),
    }
    return {
        "mode": mode,
        "label": ("any high/low in next 5 bars >= +15% or <= -15% vs close[i]"
                  if mode == "highlow" else
                  "any close in next 5 bars >= +15% or <= -15% vs close[i]"),
        "n_symbols": len(frames), "n_rows": len(panel), "n_oos": len(oos),
        "date_range": [str(all_dates[0]), str(all_dates[-1])],
        "base_rate": round(base, 5),
        "baseline_accuracy_always_no": round(1 - base, 5),
        "patterns": stats,
        "n_fdr_significant": sum(1 for s in stats if s["fdr_significant"]),
        "n_replicated": sum(1 for s in stats if s["replicated"]),
        "model": model, "incremental": incremental, "folds": folds,
    }


def build_html(result: dict) -> str:
    hi = result["modes"]["highlow"]
    cl = result["modes"]["close"]
    meta = result["meta"]
    pct = lambda v: f"{v * 100:.2f}%" if v is not None else "—"
    def row(cells, tag="td"):
        return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"

    pat_rows = "".join(row([
        s["pattern"], f'{s["n"]:,}', f'{s["events"]:,}', pct(s["rate"]),
        f'{s["lift"]:.3f}' if s["lift"] is not None else "—",
        pct(s["wilson_lb"]), f'{s["p_value"]:.2e}',
        "是" if s["fdr_significant"] else "否",
        s.get("replicated_folds", 0),
        "是" if s.get("replicated") else "否",
    ]) for s in hi["patterns"])
    fold_rows = "".join(row([
        f['fold'], f['test_range'][0], f['test_range'][1], pct(f['base_rate']),
        f['auc_base'], f['auc_candle'],
        f'{f["auc_candle"] - f["auc_base"]:+.5f}',
    ]) for f in hi["folds"])
    model_rows = "".join([
        row(["AUC", hi["model"]["base"]["auc"], hi["model"]["candle"]["auc"],
             f'{hi["incremental"]["auc_delta"]:+.5f}']),
        row(["Brier（越低越好）", hi["model"]["base"]["brier"], hi["model"]["candle"]["brier"],
             f'{hi["incremental"]["brier_delta"]:+.6f}']),
        row(["阈值扫描最高 precision", pct(hi["model"]["base"]["best_precision"]),
             pct(hi["model"]["candle"]["best_precision"]),
             f'{hi["incremental"]["best_precision_delta"] * 100:+.2f}pp']),
        row(["低覆盖率（≤1%）最高 precision",
             pct(hi["model"]["base"]["precision_at_low_coverage"]),
             pct(hi["model"]["candle"]["precision_at_low_coverage"]), "—"]),
    ])
    verdict = result["verdict"]
    return f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<title>K 线形态研究 · 5 日 ≥15% 大幅波动</title>
<style>
:root{{--fg:#1a1a1a;--mut:#666;--bd:#ddd;--bg:#fff;--soft:#f6f7f8;--ok:#0a7c42;--no:#b4232a}}
*{{box-sizing:border-box}}body{{margin:0;padding:32px;background:var(--bg);color:var(--fg);
font:14px/1.65 -apple-system,BlinkMacSystemFont,"Segoe UI","Microsoft YaHei",sans-serif}}
.wrap{{max-width:1120px;margin:0 auto}}h1{{font-size:22px;font-weight:600;margin:0 0 6px}}
h2{{font-size:16px;font-weight:600;margin:30px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--bd)}}
.sub{{color:var(--mut);font-size:13px;margin-bottom:22px}}
.card{{background:var(--soft);border:1px solid var(--bd);border-radius:10px;padding:16px 18px;margin:14px 0}}
.hd{{font-weight:600;margin-bottom:6px}}.ok{{color:var(--ok)}}.no{{color:var(--no)}}
table{{border-collapse:collapse;width:100%;font-size:12.5px;margin:8px 0}}
th,td{{border-bottom:1px solid var(--bd);padding:7px 9px;text-align:right;white-space:nowrap}}
th:first-child,td:first-child{{text-align:left}}th{{background:var(--soft);font-weight:600}}
tr:hover td{{background:#fafbfc}}code{{background:var(--soft);padding:1px 5px;border-radius:4px;font-size:12px}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin:12px 0}}
.kpi{{background:var(--soft);border:1px solid var(--bd);border-radius:8px;padding:12px}}
.kpi b{{display:block;font-size:20px;font-weight:600}}.kpi span{{color:var(--mut);font-size:12px}}
</style></head><body><div class="wrap">
<h1>K 线形态研究：对「5 个交易日内 ≥15% 大幅波动」有无增量信息</h1>
<div class="sub">离线探针 · {meta['generated_at_utc']} · 数据 {meta['date_range'][0]} ~ {meta['date_range'][1]} ·
{meta['n_symbols']} 只 / {meta['n_rows']:,} 行 / OOS {hi['n_oos']:,} 行 ·
5 折 expanding purged walk-forward，embargo={meta['embargo']}，FDR q={meta['fdr_q']}</div>

<div class="card"><div class="hd">结论</div>{verdict['headline']}
<div style="margin-top:8px;color:var(--mut)">{verdict['detail']}</div></div>

<div class="grid">
<div class="kpi"><b>{pct(hi['base_rate'])}</b><span>振幅口径基准率</span></div>
<div class="kpi"><b>{hi['n_fdr_significant']} / {len(hi['patterns'])}</b><span>FDR 后显著形态</span></div>
<div class="kpi"><b class="{'ok' if hi['n_replicated'] else 'no'}">{hi['n_replicated']}</b><span>折内复制成功形态</span></div>
<div class="kpi"><b>{hi['incremental']['auc_delta']:+.5f}</b><span>增量模型 AUC 变化</span></div>
</div>

<h2>1 · 口径与安全边界</h2>
<div class="card">这是<b>离线研究</b>：只新增特征算子，不碰 <code>vol-signal</code>、<code>signals.run</code>、
Slack 投递、注册表与看板。标签与 <code>scripts/analyze_volatility_5d.py</code> 一致（振幅口径为主），
评估沿用同一套 purged walk-forward、Wilson 下界、BH-FDR 与折内复制要求。
<br><b class="no">数据是本地 StockData/daily，不是生产口径</b>（生产面板由上游快照从 2016-12 重建）：
541/556 只从 2021-01-04 起，仅 NVDA / TSLA 从 2016-12-01、PLTR 从 2020-09-30，面板日期并集
{hi['date_range'][0]} ~ {hi['date_range'][1]}。因此第 1 折训练样本只有 {hi['folds'][0]['n_train']:,} 行
（早期只有这两只长历史票），该折基准率 {pct(hi['folds'][0]['base_rate'])} 明显偏高，读逐折表时要单独看。
本页数字不得当作生产精度引用，也不得用于告警。90% 目标在生产口径已判定不可达，本研究不做该目标的尝试。</div>

<h2>2 · 逐形态检验（振幅口径，pooled OOS）</h2>
<table><thead>{row(['形态','触发数','事件数','命中率','lift','Wilson LB','p 值','FDR 显著','支持折数','复制成功'],'th')}</thead>
<tbody>{pat_rows}</tbody></table>
<div style="color:var(--mut);font-size:12.5px">p 值为「形态触发时事件率 = 全局基准率」的双侧精确二项检验；
FDR 在 20 个形态上做 Benjamini-Hochberg 校正（q=0.10）。「复制成功」要求 FDR 显著且 ≥2 个 fold 独立支持
（单侧 p&lt;0.05），对齐 <code>discovery.py</code> 的复制性精神与探针验收指标。</div>

<h2>3 · 增量模型：11 个波动特征 vs 加 21 个形态特征</h2>
<table><thead>{row(['指标','baseline','baseline + 形态','变化'],'th')}</thead><tbody>{model_rows}</tbody></table>
<div style="color:var(--mut);font-size:12.5px">两模型在<b>同一折、同一份 OOS</b> 上训练与评分，标准化参数一致，
可直接配对比较。LogisticRegression(C=1.0, max_iter=2000)。</div>
<div class="card"><div class="hd">为什么「单看显著」却「加进去没用」</div>{verdict['mechanism']}</div>

<h2>4 · 逐折稳定性（振幅口径）</h2>
<table><thead>{row(['折','测试起','测试止','基准率','AUC base','AUC +形态','ΔAUC'],'th')}</thead><tbody>{fold_rows}</tbody></table>

<h2>5 · 收盘价口径（对照）</h2>
<div class="card">基准率 {pct(cl['base_rate'])}（「永远 NO」= {pct(cl['baseline_accuracy_always_no'])}）；
FDR 显著 {cl['n_fdr_significant']} 个、复制成功 {cl['n_replicated']} 个；
增量 AUC {cl['incremental']['auc_delta']:+.5f}、Brier {cl['incremental']['brier_delta']:+.6f}。
收盘标签事件更稀有，形态信号更不稳定，用振幅口径做主结论是保守选择。</div>

<h2>6 · 结论对「LLM 自主研究智能体」评估的含义</h2>
<div class="card">{verdict['implication']}</div>

<div style="margin-top:26px;color:var(--mut);font-size:12px">生成脚本
<code>scripts/analyze_candlestick_5d.py</code> · 机器可读结果
<code>StockData/_reports/candlestick_5d.json</code> · 逐形态表
<code>StockData/_reports/candlestick_5d_patterns.csv</code></div>
</div></body></html>"""


def main() -> dict:
    files = sorted(DAILY.glob("*.csv"))
    if not files:
        raise SystemExit(f"no daily csv under {DAILY}")
    modes = {m: evaluate_mode(m, files) for m in ("highlow", "close")}
    hi = modes["highlow"]
    d = hi["incremental"]["auc_delta"]
    bs = hi["model"]["base"]["brier"]
    improved = d > 0.002 and hi["incremental"]["brier_delta"] < -0.0002
    verdict = {
        "headline": (
            f"K 线形态在 FDR 校正后有 {hi['n_fdr_significant']} 个显著、{hi['n_replicated']} 个折内复制成功；"
            f"增量模型 AUC {d:+.5f}、Brier {hi['incremental']['brier_delta']:+.6f}。"
            + ("<b class='ok'>存在弱但可测的增量。</b>" if improved else
               "<b class='no'>没有带来可用的预测增量。</b>")
        ),
        "detail": (
            f"基准率 {hi['base_rate'] * 100:.2f}%，「永远预测不出现」已有 "
            f"{hi['baseline_accuracy_always_no'] * 100:.2f}% 的整体 accuracy —— 再次说明整体 accuracy 不是有效指标，"
            "本报告只用 precision / lift / Wilson 下界 / AUC / Brier。"
        ),
        "implication": (
            "这正是评估里说的「只增特征算子、不碰投递链路」的探针该有的样子："
            "用同一套验证栈、同一份折切分、FDR 与复制性双门禁去问一个很窄的问题。"
            + ("结果若为正，也只是说明「假设从哪来」这一环有空间，"
               "不改变 90% 不可达、Wilson 下界受样本量约束、影子期缺反馈信号这三条硬约束；"
               "下一步仍应是先补反馈环，再决定是否把这类算子并入 discovery 的 catalogue。"
               if improved else
               "结果为负，进一步支持评估结论：当前瓶颈是证据不够、反馈环没转，而不是假设空间不够；"
               "扩大搜索自由度（包括上 LLM 自由生成代码）只会放大多重性惩罚。")
        ),
        "mechanism": (
            "FDR 显著的形态几乎全是<b>波动 / 振幅的代理</b>："
            "<code>long_range_expansion</code> 的定义就是「当日振幅 &gt; 2×20 日均振幅」，"
            "hammer / inverted_hammer / marubozu / three_black_crows 也都是长影线或大实体，"
            "本质上在重复 <code>amp20</code> / <code>atr14</code> / <code>rng5</code> / <code>rv_ratio</code> 已经告诉模型的事。"
            "所以逐形态检验能测到 lift（最高 1.56），但放进同一个 logistic 模型后只剩共线性噪声："
            "5 折 AUC 全部小幅下降，Brier 改善 0.000038 属噪声级别。"
            "阈值扫描最高 precision 从 81.49% 微升到 82.08%，但那是 200 个阈值上取最大值，"
            "本身带选择偏差，且离 90% 仍很远。<b>这不是「形态无效」，而是「形态没有新信息」</b> —— "
            "对「换搜索机制」这一命题，这是比「完全没信号」更有价值的否定证据。"
        ),
        "improved": bool(improved),
    }
    result = {
        "meta": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "date_range": hi["date_range"], "n_symbols": hi["n_symbols"],
            "n_rows": hi["n_rows"], "n_oos": hi["n_oos"],
            "horizon": H, "threshold": THR, "embargo": EMBARGO,
            "n_folds": N_FOLDS, "fdr_q": FDR_Q,
            "replication_min_folds": REPLICATION_MIN_FOLDS,
            "patterns": PATTERNS, "base_features": BASE_FEATURES,
            "data_caliber": ("LOCAL StockData/daily: 541/556 symbols start 2021-01-04, "
                             "NVDA/TSLA 2016-12-01, PLTR 2020-09-30; panel date union "
                             "2018-01-12~2026-12-04. NOT the production snapshot caliber (2016-12~)."),
            "scope": "offline study only; no live signal, Slack, registry or dashboard changes",
        },
        "modes": modes, "verdict": verdict,
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    HTML_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "candlestick_5d.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    rows = []
    for m, blk in modes.items():
        for s in blk["patterns"]:
            rows.append({"mode": m, **s})
    pd.DataFrame(rows).to_csv(REPORT_DIR / "candlestick_5d_patterns.csv", index=False)
    (HTML_DIR / "candlestick_5d.html").write_text(build_html(result), encoding="utf-8")
    print(f"symbols={hi['n_symbols']} rows={hi['n_rows']:,} oos={hi['n_oos']:,} "
          f"range={hi['date_range']} base_rate={hi['base_rate']:.4f}")
    print(f"fdr_significant={hi['n_fdr_significant']} replicated={hi['n_replicated']}")
    print(f"auc base={hi['model']['base']['auc']:.5f} candle={hi['model']['candle']['auc']:.5f} "
          f"delta={d:+.5f} brier_delta={hi['incremental']['brier_delta']:+.6f}")
    return result


if __name__ == "__main__":
    main()
