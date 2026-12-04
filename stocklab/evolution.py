"""Self-evolution loop.

Three jobs, run on a schedule:

  1. AUDIT   - take every signal actually emitted, wait until its 21-day horizon
               resolves, and score it against reality. This is paper-trading
               telemetry: it is the only measure that cannot be overfitted,
               because the signal was published before the outcome existed.
  2. DEMOTE  - a promoted strategy whose live precision falls below the floor is
               benched and sent back to research. Capital follows evidence.
  3. SCOUT   - screen the candidate pool with the exact same protocol used for the
               core names, and promote anything that clears every gate.

The loop is deliberately conservative: promotion requires the full gate stack,
while demotion only requires a small live sample to look bad. Asymmetry is
correct here - being slow to trust and quick to doubt is what keeps a live system
honest once the backtest stops being the source of truth.
"""
from __future__ import annotations

import datetime as dt
import json
from typing import Any

import numpy as np
import pandas as pd

from . import research, store, universe
from .paths import SIGNAL_DIR


# --------------------------------------------------------------------------- #
# 1. audit emitted signals
# --------------------------------------------------------------------------- #
def _load_signal_logs() -> list[dict[str, Any]]:
    out = []
    if not SIGNAL_DIR.exists():
        return out
    for p in sorted(SIGNAL_DIR.glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue
    return out


def resolve_alert(alert: dict[str, Any], daily: pd.DataFrame, horizon: int, threshold: float) -> dict[str, Any] | None:
    """Did the published signal reach its target before its stop, within horizon?"""
    if daily.empty:
        return None
    day = pd.Timestamp(alert.get("date") or alert.get("trading_day"))
    if day not in set(daily["date"]):
        return None
    i0 = int(daily.index[daily["date"] == day][0])
    future = daily.iloc[i0 + 1 : i0 + 1 + horizon]
    if len(future) < horizon:
        return None  # not resolved yet
    d = int(alert["direction"])
    entry = float(alert["price"])
    rel_high = float(future["high"].max()) / entry - 1
    rel_low = float(future["low"].min()) / entry - 1

    if d > 0:
        hit = rel_high >= threshold
        stopped = rel_low <= -threshold
    else:
        hit = rel_low <= -threshold
        stopped = rel_high >= threshold

    return {
        "resolved": True,
        "hit": bool(hit and not stopped),  # stop reached first would be worse; conservative
        "max_favourable": round(rel_high if d > 0 else rel_low, 4),
        "max_adverse": round(rel_low if d > 0 else rel_high, 4),
        "resolved_on": future["date"].iloc[-1].date().isoformat(),
    }


def audit(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    settings = settings or research.load_settings()
    horizon = int(settings["labeling"]["horizon_days"])
    thr = float(settings["labeling"]["move_threshold"])
    demote_floor = float(settings["evolution"]["demote_precision_floor"])
    min_live = int(settings["evolution"]["live_audit_min_signals"])

    registry = store.read_registry()
    stats: dict[str, dict[str, int]] = {}
    resolved_count = 0

    for log in _load_signal_logs():
        day = log.get("trading_day_et")
        for a in log.get("alerts", []):
            if not a.get("is_new"):
                continue
            sym = a["symbol"]
            daily = store.read_daily(sym)
            rec = resolve_alert({**a, "date": day}, daily, horizon, thr)
            if not rec:
                continue
            resolved_count += 1
            key = f"{sym}|{a['strategy']}|{json.dumps(a.get('params'), sort_keys=True)}"
            s = stats.setdefault(key, {"signals": 0, "hits": 0})
            s["signals"] += 1
            s["hits"] += int(rec["hit"])

    changes = []
    for key, s in stats.items():
        sym, strategy, _ = key.split("|", 2)
        entry = registry.get("symbols", {}).get(sym)
        if not entry:
            continue
        entry["live_audit"] = {
            "signals": s["signals"],
            "hits": s["hits"],
            "precision": round(s["hits"] / max(1, s["signals"]), 4),
            "last_checked": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        }
        if s["signals"] >= min_live and (s["hits"] / s["signals"]) < demote_floor and entry.get("status") == "active":
            entry["status"] = "watch"
            entry["demoted_reason"] = f"live precision {s['hits']}/{s['signals']} below floor {demote_floor}"
            changes.append({"symbol": sym, "action": "demoted", "detail": entry["demoted_reason"]})

    store.write_registry(registry)
    store.log_line(f"audit: resolved={resolved_count} strategies={len(stats)} changes={len(changes)}")
    return {"resolved": resolved_count, "strategies": len(stats), "changes": changes}


# --------------------------------------------------------------------------- #
# 2. scout new symbols
# --------------------------------------------------------------------------- #
def scout(settings: dict[str, Any] | None = None, limit: int | None = None) -> dict[str, Any]:
    settings = settings or research.load_settings()
    scout_cfg = (universe.load().get("scout") or {})
    max_new = int(scout_cfg.get("max_new_per_run", 3))
    limit = limit or max_new * 3

    known = set(universe.active_symbols())
    pool = [s for s in universe.candidate_pool() if s not in known][:limit]
    promoted, rejected = [], []

    for sym in pool:
        # Price history is mirrored by `stocklab.cli sync-data`; scouting reads
        # the local frame instead of fetching from a market-data vendor. A name
        # with no local bars simply waits for the next upstream sync.
        try:
            df = store.read_daily(sym)
            if df.empty:
                raise ValueError("no local bars")
        except Exception as exc:  # noqa: BLE001
            rejected.append({"symbol": sym, "reason": f"no_local_data:{type(exc).__name__}"})
            continue
        if len(df) < 500:
            rejected.append({"symbol": sym, "reason": f"short_history:{len(df)}"})
            continue
        r = research.research_symbol(sym, df, settings, verbose=True)
        if r.get("qualified") and len(promoted) < max_new:
            b = r["best"]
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
            promoted.append(sym)
        else:
            rejected.append({"symbol": sym, "reason": r.get("verdict", "unknown")})

    store.log_line(f"scout: examined={len(pool)} promoted={promoted} rejected={len(rejected)}")
    return {"examined": len(pool), "promoted": promoted, "rejected": rejected}


def run(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    a = audit(settings)
    s = scout(settings)
    # Shadow rules: resolve live evidence, promote what held, drop what did not.
    try:
        from . import discovery

        sh = discovery.audit_shadow()
    except Exception as exc:  # noqa: BLE001
        store.log_line(f"shadow audit skipped ({type(exc).__name__}: {exc})")
        sh = {"error": str(exc)}
    return {"audit": a, "scout": s, "shadow": sh}
