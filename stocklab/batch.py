"""Batch expansion pipeline: ingest -> screen -> research -> promote.

Designed for a ~440-symbol universe expansion in three cheap-to-expensive stages:

  INGEST  - concurrent fetch from the primary source (stockanalysis covers both
            stocks and ETFs with adjusted closes), full multi-source failover
            only when the fast path fails. Checkpointed: already-ingested
            symbols are skipped, so a killed run resumes for free.
  SCREEN  - feasibility ranking from LOCAL data only (no network): how many
            distinct >=15%/21-day episodes exist, dispersion, dollar volume,
            history length. The episode count is the binding statistical
            constraint, so it dominates the ranking.
  RESEARCH- full walk-forward research in screened order, one checkpoint JSON per
            symbol. A multi-hour run can be killed and resumed without losing
            work. Qualified symbols are promoted through the same gates as the
            core universe - no shortcuts, because a bigger universe multiplies
            the multiple-testing problem, not the evidence.

Liquidity floor: dollar volume >= $5M median. Sub-$5M names are tradeable by
some desks but their extended-hours quotes are unreliable, and this system
alerts pre-close and post-close.
"""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from . import indicators, labeling, paths, research, sources, store, universe
from .research import load_settings

CANDIDATES_PATH = paths.CONFIG_DIR / "candidates_batch.yaml"
BATCH_DIR = paths.DATA_DIR / "_reports" / "batch"
RESEARCH_DIR = BATCH_DIR / "research"
INGEST_STATE = BATCH_DIR / "ingest_state.json"
SCREEN_REPORT = BATCH_DIR / "screen_report.json"

MIN_DOLLAR_VOLUME = 5_000_000
MIN_BARS_RESEARCH = 400


def load_candidates() -> list[str]:
    cfg = yaml.safe_load(CANDIDATES_PATH.read_text(encoding="utf-8")) or {}
    # YAML 1.1 parses bare ON/NO/YES/OFF as booleans - drop anything that
    # leaked through as a non-string instead of passing it to data sources.
    syms = [s for s in (cfg.get("symbols") or []) if isinstance(s, str)]
    dropped = len(cfg.get("symbols") or []) - len(syms)
    if dropped:
        print(f"warning: dropped {dropped} non-string candidate entries (YAML boolean trap?)", flush=True)
    return syms


# --------------------------------------------------------------------------- #
# stage 1: ingest
# --------------------------------------------------------------------------- #
def _ingest_one(sym: str, start: str) -> dict[str, Any]:
    """Fast path: primary source only. Full failover only if the fast path dies."""
    df: pd.DataFrame | None = None
    meta: dict[str, Any] = {}
    health = "fast"
    try:
        df = sources.fetch_stockanalysis_daily(sym)
        df = df[df["date"] >= pd.Timestamp(start)]
        if len(df) < 250:
            raise ValueError(f"short history ({len(df)})")
    except Exception:  # noqa: BLE001
        try:
            # per-symbol reset: renamed/delisted tickers must not bench the
            # sources for the rest of the batch (circuit-breaker cascade)
            sources.reset_breaker()
            df, meta = sources.fetch_daily(sym, start)
            health = "failover"
        except Exception as exc:  # noqa: BLE001
            return {"symbol": sym, "ok": False, "error": f"{type(exc).__name__}: {str(exc)[:80]}"}
    if df is None or df.empty:
        return {"symbol": sym, "ok": False, "error": "empty_after_filter"}
    store.write_daily(sym, df, meta or None)
    return {
        "symbol": sym,
        "ok": True,
        "rows": int(len(df)),
        "first": str(df["date"].iloc[0].date()),
        "last": str(df["date"].iloc[-1].date()),
        "health": health,
    }


def ingest_batch(
    symbols: list[str] | None = None,
    workers: int = 6,
    refresh_days: int = 3,
) -> dict[str, Any]:
    symbols = symbols if symbols is not None else load_candidates()
    settings = load_settings()
    start = settings.get("start_date", "2021-01-01")

    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    state = json.loads(INGEST_STATE.read_text(encoding="utf-8")) if INGEST_STATE.exists() else {}
    done: dict[str, Any] = state.get("done", {})

    cutoff = dt.date.today() - dt.timedelta(days=refresh_days)
    todo: list[str] = []
    for s in symbols:
        if s in done and done[s].get("ok") and not done[s].get("stale"):
            todo_skip = False
            try:
                df = store.read_daily(s)
                if not df.empty and df["date"].iloc[-1] >= pd.Timestamp(cutoff):
                    todo_skip = True
            except Exception:  # noqa: BLE001
                pass
            if todo_skip:
                continue
        todo.append(s)

    print(f"batch ingest: {len(symbols)} candidates, {len(done)} already done, {len(todo)} to fetch", flush=True)
    failures: list[dict[str, Any]] = []
    n = 0
    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        for rec in pool.map(lambda s: _ingest_one(s, start), todo):
            n += 1
            done[rec["symbol"]] = {**rec, "ingested_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
            if not rec.get("ok"):
                failures.append(rec)
            if n % 10 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} ingested, {len(failures)} failed", flush=True)
                _write_state(done)

    _write_state(done)
    store.log_line(f"batch_ingest: total={len(symbols)} fetched={len(todo)} failed={len(failures)}")
    return {"total": len(symbols), "fetched": len(todo), "failed": failures, "done": len(done)}


def _write_state(done: dict[str, Any]) -> None:
    INGEST_STATE.write_text(
        json.dumps({"updated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "done": done}, indent=1),
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- #
# stage 2: feasibility screen (local data only)
# --------------------------------------------------------------------------- #
def _screen_one(sym: str) -> dict[str, Any]:
    try:
        df = store.read_daily(sym)
    except Exception:  # noqa: BLE001
        return {"symbol": sym, "feasible": False, "reason": "no_local_data"}
    if df.empty or len(df) < MIN_BARS_RESEARCH:
        return {"symbol": sym, "feasible": False, "reason": f"short_history:{len(df)}"}

    feats = indicators.build_features(df, store.read_benchmark())
    thr = float(load_settings()["labeling"]["move_threshold"])
    horizon = int(load_settings()["labeling"]["horizon_days"])
    lab = labeling.forward_labels(feats["close"], horizon, thr, "first_touch")
    st = labeling.label_summary(lab)

    y = lab["label"].to_numpy(dtype=float)
    idx = np.flatnonzero(~np.isnan(y) & (y != 0))
    # An episode is a distinct directional move: a new one starts when the
    # label FLIPS sign or when labeled bars are separated by more than the
    # horizon. Sign matters - a +15% leg followed by a -15% leg is two
    # episodes, not one. Without the sign rule a long horizon with a high
    # base rate merges the whole series into a single "episode" and screens
    # out exactly the volatile names the lab hunts.
    episodes = 0
    last = -99
    last_sign = 0
    for i in idx:
        s = 1 if y[i] > 0 else -1
        if i - last > horizon or s != last_sign:
            episodes += 1
        last = i
        last_sign = s

    ret21 = feats["close"].pct_change(21).dropna()
    # dollar volume comes from the RAW frame: build_features output has only
    # derived indicators, not the original volume column.
    vol = df["volume"] if "volume" in df.columns else None
    dollar_vol = float((df["close"] * vol).tail(120).median()) if vol is not None and vol.notna().any() else np.nan

    return {
        "symbol": sym,
        "bars": int(len(df)),
        "episodes": episodes,
        "bull_rate": round(float(st.get("bull_rate", 0)), 4),
        "bear_rate": round(float(st.get("bear_rate", 0)), 4),
        "dispersion_21d": round(float(ret21.std()), 4),
        "dollar_volume_m": round(dollar_vol / 1e6, 1) if np.isfinite(dollar_vol) else None,
        "feasible": bool(episodes >= 8 and (not np.isfinite(dollar_vol) or dollar_vol >= MIN_DOLLAR_VOLUME)),
        "reason": None if episodes >= 8 else f"too_few_episodes:{episodes}",
    }


def screen() -> dict[str, Any]:
    symbols = load_candidates()
    BATCH_DIR.mkdir(parents=True, exist_ok=True)
    out: list[dict[str, Any]] = []
    for i, s in enumerate(symbols):
        out.append(_screen_one(s))
        if (i + 1) % 50 == 0:
            print(f"  screened {i + 1}/{len(symbols)}", flush=True)

    feasible = [r for r in out if r.get("feasible")]
    feasible.sort(key=lambda r: (-r["episodes"], -(r.get("dollar_volume_m") or 0), -r["bars"]))
    rejected = [r for r in out if not r.get("feasible")]

    report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "total": len(symbols),
        "feasible": len(feasible),
        "rejected": len(rejected),
        "ranked": feasible,
        "rejected_detail": rejected,
        "thresholds": {"min_episodes": 8, "min_dollar_volume": MIN_DOLLAR_VOLUME},
    }
    SCREEN_REPORT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    store.log_line(f"screen: total={len(symbols)} feasible={len(feasible)}")
    print(f"screen: {len(feasible)}/{len(symbols)} feasible (min 8 episodes, ${MIN_DOLLAR_VOLUME/1e6:.0f}M volume)")
    return report


def ranked_symbols() -> list[str]:
    if not SCREEN_REPORT.exists():
        screen()
    rep = json.loads(SCREEN_REPORT.read_text(encoding="utf-8"))
    return [r["symbol"] for r in rep.get("ranked", [])]


# --------------------------------------------------------------------------- #
# stage 3: checkpointed full research, in screened order
# --------------------------------------------------------------------------- #
def research_batch(limit: int | None = None, promote: bool = True) -> dict[str, Any]:
    RESEARCH_DIR.mkdir(parents=True, exist_ok=True)
    order = ranked_symbols() if SCREEN_REPORT.exists() else load_candidates()
    if limit:
        order = order[:limit]

    settings = load_settings()
    results: dict[str, Any] = {}
    newly_qualified: list[str] = []
    n = 0
    for sym in order:
        ckpt = RESEARCH_DIR / f"{sym}.json"
        if ckpt.exists():
            try:
                r = json.loads(ckpt.read_text(encoding="utf-8"))
                results[sym] = r
                if r.get("qualified"):
                    newly_qualified.append(sym)
                continue
            except json.JSONDecodeError:
                pass
        n += 1
        try:
            r = research.research_symbol(sym, settings=settings, verbose=False)
        except Exception as exc:  # noqa: BLE001
            r = {"symbol": sym, "qualified": False, "reason": f"error:{type(exc).__name__}:{str(exc)[:100]}"}
        ckpt.write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
        results[sym] = r
        if r.get("qualified"):
            newly_qualified.append(sym)
            b = r.get("best") or {}
            print(
                f"  QUALIFIED {sym}: {b.get('strategy')} "
                f"oos={((b.get('oos') or {}).get('precision') or 0)*100:.1f}% "
                f"(n={(b.get('oos') or {}).get('n', 0)})", flush=True)
        if n % 10 == 0:
            print(f"  researched {n} ({len(newly_qualified)} qualified so far)", flush=True)

    if promote and newly_qualified:
        reg = research.build_registry({s: results[s] for s in newly_qualified})
        store.write_registry(reg)
        for sym in newly_qualified:
            b = results[sym]["best"]
            universe.add_promoted(
                sym,
                {
                    "tier": "promoted",
                    "strategy": b["strategy"],
                    "params": b["params"],
                    "oos_precision": round(b["oos"]["precision"], 4),
                    "wilson_lb": round(b["oos"]["wilson_lb"], 4),
                    "lift": b["lift"],
                    "promoted_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                },
            )
        store.log_line(f"batch_research: promoted={newly_qualified}")

    store.log_line(f"batch_research: examined={len(results)} qualified={len(newly_qualified)}")
    return {"examined": len(results), "qualified": newly_qualified, "new_research": n}
