"""Persistence: parquet for machines, CSV for humans, manifest for observability.

Storage contract (other agents depend on this):
  StockData/daily/<SYM>.parquet   columns: date, open, high, low, close, volume, adj_close
  StockData/daily/<SYM>.csv       same rows, human/diff friendly
  StockData/quotes/<SYM>.json     latest snapshot incl. extended-hours price
  StockData/signals/YYYY-MM-DD.json  every signal emitted that day
  StockData/signals/_runs/<DAY>_<SESSION>.json  idempotency marker (not a signal)
  StockData/manifest.json         per-symbol freshness + provenance + health
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pandas as pd

from . import paths


def write_daily(symbol: str, df: pd.DataFrame, meta: dict[str, Any] | None = None) -> None:
    paths.ensure_dirs()
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df.to_parquet(paths.daily_parquet(symbol), index=False, compression="snappy")
    out = df.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(paths.daily_csv(symbol), index=False, float_format="%.4f")
    if meta is not None:
        update_manifest(symbol, meta)


def read_daily(symbol: str) -> pd.DataFrame:
    p = paths.daily_parquet(symbol)
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_parquet(p)
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    return df.sort_values("date").reset_index(drop=True)


def read_benchmark(symbol: str = "SPY") -> pd.DataFrame | None:
    """Benchmark frame for cross-sectional features, or None if unavailable.

    Callers pass this straight into indicators.build_features(df, bench=...);
    a missing benchmark degrades the relative-strength features to NaN rather
    than failing the run.
    """
    try:
        df = read_daily(symbol)
    except Exception:  # noqa: BLE001 - benchmark is an enhancement, not a dependency
        return None
    return df if len(df) else None


def available_symbols() -> list[str]:
    if not paths.DAILY_DIR.exists():
        return []
    return sorted(p.stem for p in paths.DAILY_DIR.glob("*.parquet"))


def _load_manifest() -> dict[str, Any]:
    if paths.MANIFEST.exists():
        try:
            return json.loads(paths.MANIFEST.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}
    return {}


def update_manifest(symbol: str, meta: dict[str, Any]) -> None:
    paths.ensure_dirs()
    m = _load_manifest()
    entry = dict(meta)
    entry["updated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    m.setdefault("symbols", {})[symbol] = entry
    m["generated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    paths.MANIFEST.write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")


def update_manifest_many(metas: dict[str, dict[str, Any]]) -> None:
    """Flush many per-symbol provenance entries in a single write.

    ``write_daily`` with meta still works for one-off callers, but a full sync
    over hundreds of symbols would otherwise read+rewrite manifest.json once
    per symbol.
    """
    if not metas:
        return
    paths.ensure_dirs()
    m = _load_manifest()
    ts = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    for symbol, meta in metas.items():
        entry = dict(meta)
        entry["updated_at_utc"] = ts
        m.setdefault("symbols", {})[symbol] = entry
    m["generated_at_utc"] = ts
    paths.MANIFEST.write_text(json.dumps(m, indent=2, default=str), encoding="utf-8")


def read_manifest() -> dict[str, Any]:
    return _load_manifest()


def write_quote(symbol: str, quote: dict[str, Any]) -> None:
    paths.ensure_dirs()
    paths.quote_path(symbol).write_text(json.dumps(quote, indent=2, default=str), encoding="utf-8")


def read_quote(symbol: str) -> dict[str, Any] | None:
    p = paths.quote_path(symbol)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def write_signals(day: str, payload: dict[str, Any]) -> None:
    paths.ensure_dirs()
    (paths.SIGNAL_DIR / f"{day}.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


# --------------------------------------------------------------------------- #
# Run markers: de-duplicate the two DST cron entries per session.
# --------------------------------------------------------------------------- #
def _run_marker_path(day: str, session: str) -> Path:
    return paths.RUN_DIR / f"{day}_{session}.json"


def has_session_run(day: str, session: str) -> bool:
    """True if this (trading day, session) already produced a signal run."""
    return _run_marker_path(day, session).exists()


def mark_session_run(
    day: str, session: str, result: dict[str, Any], note: str | None = None
) -> None:
    """Record a completed run so the second DST cron cannot send a duplicate DM.

    Deliberately stores no ``alerts``: even if a future consumer accidentally
    globs this directory, it cannot mistake a marker for a signal payload. A
    failed Slack delivery is recorded but not retried automatically, which
    avoids double-posting when a retry races a partial success. ``note`` marks
    markers written by the replay job (``catch_up``) or backfilled from an
    already-committed artifact (``backfilled_from_artifact``) - both are real
    idempotency state, not a signal that was sent twice.
    """
    paths.ensure_dirs()
    marker = {
        "trading_day_et": day,
        "session": session,
        "ran_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "tracked": result.get("tracked", 0),
        "new_signals": result.get("new_signals", 0),
        "slack": result.get("slack", {}),
    }
    if note:
        marker["note"] = note
    _run_marker_path(day, session).write_text(
        json.dumps(marker, indent=2, default=str), encoding="utf-8"
    )


def read_registry() -> dict[str, Any]:
    if not paths.REGISTRY.exists():
        return {"version": 1, "symbols": {}}
    try:
        return json.loads(paths.REGISTRY.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {"version": 1, "symbols": {}}


def write_registry(reg: dict[str, Any]) -> None:
    reg["updated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    paths.REGISTRY.write_text(json.dumps(reg, indent=2, default=str), encoding="utf-8")


def log_line(msg: str) -> None:
    """Structured-ish logging that survives in GitHub Actions output."""
    ts = dt.datetime.now(dt.timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)
