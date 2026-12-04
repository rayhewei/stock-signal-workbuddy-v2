"""Market-wide circuit-breaker suspension windows, derived from SPY daily bars.

NYSE rule (market-wide): a Level 1 / 2 / 3 halt fires when the S&P 500 falls
7% / 13% / 20% from the PREVIOUS close during regular hours. This repo has no
intraday feed, so the daily LOW of SPY versus the previous close is used as the
proxy for the index print. A daily bar cannot tell whether a Level 1/2 decline
happened before the 15:25 ET cutoff, so this is deliberately conservative: it
can flag a near-miss (e.g. 2025-04-10: SPY low -7.16% but close -4.38%) as a
Level 1 day. False positives only *shorten* a trend; they never invent one.

Real market-wide halts last happened in March 2020, before this dataset starts
(2021-01-04). Detection therefore mostly guards FUTURE bars: as `sync-data`
appends SPY bars, a new halt is picked up automatically with no code change and
no external dependency - the same deterministic-data principle as the rest of
the signal pipeline.

Window = halt day + the next `days_after` trading days, applied to EVERY symbol:
a market-wide halt is not a single-name event. Inside the window all trend
analysis is suspended (see `suspension.py`): stances are forced flat, a running
trend ends on the last bar before the window, and the first bar after it starts
a fresh trend with a new `trend_start`.
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from . import store
from .timeguard import is_trading_day

BENCHMARK = "SPY"
# Strictest first: the first threshold crossed wins, so a -21% day is Level 3.
DEFAULT_LEVELS: tuple[tuple[int, float], ...] = ((3, -0.20), (2, -0.13), (1, -0.07))
DEFAULT_DAYS_AFTER = 1


def _iso(value: Any) -> str:
    # pd.Timestamp subclasses datetime.date, so check it FIRST or isoformat()
    # returns "YYYY-MM-DDT00:00:00" instead of a plain date.
    return str(pd.Timestamp(value).date())


def _levels(cfg: dict[str, Any] | None) -> list[tuple[int, float]]:
    spec = (cfg or {}).get("levels")
    if not spec:
        return list(DEFAULT_LEVELS)
    out: list[tuple[int, float]] = []
    for row in spec:
        if isinstance(row, dict):
            out.append((int(row["level"]), float(row["drop"])))
    return sorted(out, key=lambda x: x[1]) or list(DEFAULT_LEVELS)


def _days_after(cfg: dict[str, Any] | None) -> int:
    return max(0, int((cfg or {}).get("days_after", DEFAULT_DAYS_AFTER)))


def _symbol(cfg: dict[str, Any] | None) -> str:
    return str((cfg or {}).get("benchmark") or BENCHMARK).upper()


def _next_trading_day(day: dt.date) -> dt.date:
    d = day + dt.timedelta(days=1)
    while not is_trading_day(d):
        d += dt.timedelta(days=1)
    return d


@lru_cache(maxsize=4)
def _benchmark_frame(symbol: str) -> pd.DataFrame | None:
    try:
        df = store.read_daily(symbol)
    except Exception:  # noqa: BLE001 - a missing benchmark must not kill signals
        return None
    return df if not df.empty else None


def reset_cache() -> None:
    """Drop the cached benchmark frame (tests / after a data sync)."""
    _benchmark_frame.cache_clear()


def detect(
    bench: pd.DataFrame | None = None,
    cfg: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Return halt events `[{date, level, drop_pct, proxy}]` from SPY bars.

    `bench` is injectable so tests never touch the network or the data dir.
    """
    df = bench if bench is not None else _benchmark_frame(_symbol(cfg))
    if df is None or df.empty or "low" not in df or "close" not in df:
        return []
    close = df["close"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    prev = np.r_[np.nan, close[:-1]]
    with np.errstate(divide="ignore", invalid="ignore"):
        drop = low / prev - 1.0
    levels = _levels(cfg)
    out: list[dict[str, Any]] = []
    for i in range(1, len(df)):
        if not np.isfinite(drop[i]) or not np.isfinite(close[i - 1]) or close[i - 1] <= 0:
            continue
        level = 0
        for lv, thr in levels:
            if drop[i] <= thr:
                level = lv
                break
        if level:
            out.append(
                {
                    "date": _iso(df["date"].iloc[i]),
                    "level": level,
                    "drop_pct": round(float(drop[i]), 4),
                    "proxy": "spy_low_vs_prev_close",
                }
            )
    return out


def suspension_dates(
    bench: pd.DataFrame | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """`{iso_date: info}` for the halt day and its `days_after` trading days."""
    out: dict[str, dict[str, Any]] = {}
    after = _days_after(cfg)
    for ev in detect(bench, cfg):
        day = dt.date.fromisoformat(ev["date"])
        out[ev["date"]] = {**ev, "relation": "circuit_breaker_day"}
        for _ in range(after):
            day = _next_trading_day(day)
            out.setdefault(day.isoformat(), {**ev, "relation": "day_after"})
    return out


def mask(
    dates: pd.Series,
    bench: pd.DataFrame | None = None,
    cfg: dict[str, Any] | None = None,
) -> "np.ndarray | None":
    """Boolean array over bars, or None when no halt windows exist."""
    days = suspension_dates(bench, cfg)
    if not days:
        return None
    return dates.dt.date.astype(str).isin(set(days)).to_numpy()


def info(
    day: str | dt.date,
    bench: pd.DataFrame | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Why is `day` inside a circuit-breaker window? Pure cache-backed lookup."""
    iso = _as_date(day).isoformat()
    hit = suspension_dates(bench, cfg).get(iso)
    if hit is None:
        return None
    return {"type": "circuit_breaker", **hit}


def _as_date(value: str | dt.date) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value)[:10])


def health(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Small audit block for the signal payload / dashboard."""
    frame = _benchmark_frame(_symbol(cfg))
    events = detect(frame, cfg)
    days = suspension_dates(frame, cfg)
    return {
        "enabled": True,
        "benchmark": _symbol(cfg),
        "halts_detected": len(events),
        "latest_halt": events[-1]["date"] if events else None,
        "levels_seen": sorted({e["level"] for e in events}),
        "window_days": len(days),
        "days_after": _days_after(cfg),
    }
