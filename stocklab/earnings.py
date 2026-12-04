"""Earnings dates and the per-symbol earnings leg of the trend-suspension window.

This module owns the Nasdaq earnings calendar (forward scan + historical
backfill) and the ±N-trading-day window around each report. It is a *component*
of the unified suspension mask in `suspension.py`; it no longer decides live
behaviour on its own.

Semantics (superseded 2026-12-04):
  * 2026-11-13 - 2026-12-04: an EXISTING trend could end on any day; only the
    *announcement* of a NEW stance was withheld inside the blackout window.
  * From 2026-12-04 (operator decision): inside ANY suspension window ALL
    trend analysis stops. Stances are forced flat, so a running trend ends on
    the last bar before the window; on the first bar after it a directional
    stance starts a FRESH trend (`is_new`, new `trend_start`, re-anchored
    target). See `suspension.py` / `circuit_breaker.py` for the merged rule.

Why the window exists at all: the move threshold this lab hunts (+15% in ~a
month) is exactly the magnitude that earnings gaps produce by themselves. A
rule that "calls" an earnings jump has not demonstrated skill; it has
demonstrated a calendar. Precision measured without the window is
systematically inflated for every strategy that trades through report dates.

Data source: api.nasdaq.com/api/calendar/earnings?date=YYYY-MM-DD returns
every company reporting on that date. Coverage is ~3-6 weeks forward (the
calendar populates as companies confirm dates), so a daily scan of
[today - 7,  t + 60] trading days keeps the cache fresh for both the
"day after" leg (recent past) and the "day before" leg (near future).

Degradation contract: if the calendar is missing or stale, the earnings leg
contributes no dates and the pipeline continues; a missing calendar must
never block the rest of the signal pipeline.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import http
from .paths import DATA_DIR
from .sources import NASDAQ_HEADERS
from .timeguard import is_trading_day

# --------------------------------------------------------------------------- #
# configuration
# --------------------------------------------------------------------------- #
# Blackout window around the earnings trading day, in *trading* days (weekends
# and exchange holidays are skipped, so "1 day before" a Monday report is the
# preceding Friday).
DAYS_BEFORE = 1
DAYS_AFTER = 1

# Calendar scan window, in calendar days. Backward coverage must exceed the
# after-leg so a yesterday report still gates today; forward coverage just
# needs to outrun the next scheduled refresh.
SCAN_BACK_DAYS = 7
SCAN_FORWARD_DAYS = 60

CALENDAR_DIR = DATA_DIR / "calendar"
CALENDAR_PATH = CALENDAR_DIR / "earnings.json"
HISTORY_PATH = CALENDAR_DIR / "earnings_history.json"

# Research backfill start. The lab's own daily history starts 2021-01-01, so
# earlier report dates can never influence an event score.
HISTORY_START = "2021-01-04"


# --------------------------------------------------------------------------- #
# trading-day arithmetic (calendar-independent, no history needed)
# --------------------------------------------------------------------------- #
def next_trading_day(day: dt.date) -> dt.date:
    d = day + dt.timedelta(days=1)
    while not is_trading_day(d):
        d += dt.timedelta(days=1)
    return d


def prev_trading_day(day: dt.date) -> dt.date:
    d = day - dt.timedelta(days=1)
    while not is_trading_day(d):
        d -= dt.timedelta(days=1)
    return d


def _as_date(value: str | dt.date) -> dt.date:
    return value if isinstance(value, dt.date) else dt.date.fromisoformat(str(value)[:10])


# --------------------------------------------------------------------------- #
# calendar storage
# --------------------------------------------------------------------------- #
def read_calendar() -> dict[str, list[dict[str, Any]]]:
    """Load {symbol: [{date, time, fiscal}, ...]} from the on-disk cache."""
    if not CALENDAR_PATH.exists():
        return {}
    try:
        doc = json.loads(CALENDAR_PATH.read_text(encoding="utf-8"))
        return doc.get("earnings") or {}
    except (json.JSONDecodeError, OSError):
        return {}


def calendar_meta() -> dict[str, Any]:
    """Freshness of the cache, for health reporting."""
    if not CALENDAR_PATH.exists():
        return {"status": "missing"}
    try:
        doc = json.loads(CALENDAR_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return {"status": "unreadable", "error": type(exc).__name__}
    return {
        "status": "ok",
        "updated_at_utc": doc.get("updated_at_utc"),
        "scan_window": doc.get("scan_window"),
        "days_failed": doc.get("days_failed") or [],
    }


def write_calendar(earnings: dict[str, list[dict[str, Any]]], scan_window: dict[str, str], days_failed: list[str]) -> None:
    CALENDAR_DIR.mkdir(parents=True, exist_ok=True)
    doc = {
        "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "scan_window": scan_window,
        "days_failed": days_failed,
        "earnings": earnings,
    }
    CALENDAR_PATH.write_text(json.dumps(doc, indent=1, sort_keys=True), encoding="utf-8")


# --------------------------------------------------------------------------- #
# calendar refresh (network)
# --------------------------------------------------------------------------- #
def _scan_dates(today: dt.date) -> list[dt.date]:
    """Weekdays in [today - back, today + fwd]; trading days only."""
    lo = today - dt.timedelta(days=SCAN_BACK_DAYS)
    hi = today + dt.timedelta(days=SCAN_FORWARD_DAYS)
    out = []
    d = lo
    while d <= hi:
        if is_trading_day(d):
            out.append(d)
        d += dt.timedelta(days=1)
    return out


def _fetch_day(day: dt.date) -> list[dict[str, Any]]:
    """One calendar day's rows. Raises on transport failure (caller decides)."""
    payload = http.get(
        "https://api.nasdaq.com/api/calendar/earnings",
        params={"date": day.isoformat()},
        headers=NASDAQ_HEADERS,
        retries=3,
        timeout=25,
    )
    rows = ((payload or {}).get("data") or {}).get("rows") or []
    if not isinstance(rows, list):
        return []
    out = []
    for r in rows:
        sym = (r or {}).get("symbol")
        if not sym:
            continue
        out.append(
            {
                "symbol": str(sym).upper(),
                "time": (r.get("time") or "").replace("time-", ""),
                "fiscal": r.get("fiscalQuarterEnding"),
            }
        )
    return out


def refresh_calendar(symbols: list[str] | None = None, today: dt.date | None = None) -> dict[str, Any]:
    """Scan the Nasdaq earnings calendar and rewrite the cache.

    `symbols` limits what is stored (the market-wide calendar is thousands of
    rows a week; only tracked names are worth keeping in git). None = keep all.
    """
    today = today or dt.date.today()
    want = {s.upper() for s in symbols} if symbols is not None else None
    earnings: dict[str, list[dict[str, Any]]] = {}
    days_ok, days_failed = 0, []
    for day in _scan_dates(today):
        try:
            rows = _fetch_day(day)
        except Exception:  # noqa: BLE001 - one bad day must not kill the scan
            days_failed.append(day.isoformat())
            continue
        days_ok += 1
        for r in rows:
            if want is not None and r["symbol"] not in want:
                continue
            bucket = earnings.setdefault(r["symbol"], [])
            entry = {"date": day.isoformat(), "time": r["time"], "fiscal": r["fiscal"]}
            if entry not in bucket:
                bucket.append(entry)
    # A filtered refresh (e.g. manual `ingest --symbols AAPL`) must not erase
    # the blackout calendar for every other tracked name: carry over whatever
    # the filter excluded from the rewrite.
    if want is not None:
        for sym, entries in read_calendar().items():
            if sym not in want:
                earnings[sym] = entries
    for sym in earnings:
        earnings[sym].sort(key=lambda e: e["date"])

    if days_ok == 0:
        # Nothing scanned - keep the previous cache untouched rather than
        # erasing a good file with an empty one.
        return {"status": "failed_all_days", "days_failed": days_failed}

    write_calendar(earnings, {"from": (today - dt.timedelta(days=SCAN_BACK_DAYS)).isoformat(),
                              "to": (today + dt.timedelta(days=SCAN_FORWARD_DAYS)).isoformat()}, days_failed)
    return {"status": "ok", "days_scanned": days_ok, "days_failed": days_failed, "symbols": sorted(earnings)}


# --------------------------------------------------------------------------- #
# blackout decision (pure, cache-backed)
# --------------------------------------------------------------------------- #
def blackout_info(
    symbol: str,
    day: str | dt.date,
    days_before: int = DAYS_BEFORE,
    days_after: int = DAYS_AFTER,
) -> dict[str, Any] | None:
    """Is `day` inside symbol's earnings blackout window?

    Returns {"earnings_date", "relation", "time"} or None. Pure function over
    the on-disk cache: no network, no clock. Missing calendar -> None.
    The window legs are configurable to match `blackout_dates` exactly.
    """
    cal = read_calendar()
    entries = cal.get(symbol.upper())
    if not entries:
        return None
    d = _as_date(day)
    for e in entries:
        ed = _as_date(e["date"])
        if ed == d:
            return {"earnings_date": e["date"], "relation": "earnings_day", "time": e.get("time")}
        cur = ed
        for _ in range(max(0, days_before)):
            cur = prev_trading_day(cur)
            if cur == d:
                return {"earnings_date": e["date"], "relation": "day_before", "time": e.get("time")}
        cur = ed
        for _ in range(max(0, days_after)):
            cur = next_trading_day(cur)
            if cur == d:
                return {"earnings_date": e["date"], "relation": "day_after", "time": e.get("time")}
    return None


def next_earnings(symbol: str, day: str | dt.date) -> str | None:
    """Next known earnings date strictly after `day` (context for alerts)."""
    cal = read_calendar()
    entries = cal.get(symbol.upper())
    if not entries:
        return None
    d = _as_date(day)
    for e in sorted(entries, key=lambda x: x["date"]):
        if _as_date(e["date"]) > d:
            return e["date"]
    return None


def suppress_note(info: dict[str, Any]) -> str:
    """Human-readable reason for a suppressed new signal."""
    rel = {"day_before": "day before earnings", "earnings_day": "earnings day", "day_after": "day after earnings"}.get(
        info.get("relation"), "near earnings"
    )
    return f"earnings blackout ({rel}, report {info.get('earnings_date')})"


# --------------------------------------------------------------------------- #
# historical backfill (research layer)
# --------------------------------------------------------------------------- #
# The live calendar only knows +/- 60 days. Research needs every report date
# since 2021 so that events triggered on a blackout bar can be excluded from
# walk-forward statistics - the offline mirror of "live never announces inside
# the window". The Nasdaq calendar answers past dates all the way back, so the
# backfill is a one-time scan (~1490 trading days, checkpointed, resumable).
def _read_history_doc() -> dict[str, Any]:
    if not HISTORY_PATH.exists():
        return {"scanned_days": [], "days_failed": [], "earnings": {}}
    try:
        doc = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"scanned_days": [], "days_failed": [], "earnings": {}}
    doc.setdefault("scanned_days", [])
    doc.setdefault("days_failed", [])
    doc.setdefault("earnings", {})
    return doc


def read_history() -> dict[str, list[dict[str, Any]]]:
    return _read_history_doc()["earnings"]


def refresh_history(
    symbols: list[str],
    start: str = HISTORY_START,
    end: str | None = None,
    checkpoint_every: int = 25,
    today: dt.date | None = None,
    workers: int = 3,
) -> dict[str, Any]:
    """Scan un-scanned trading days since `start`; merge; checkpoint in-file.

    Resumable by construction: completed days are recorded in the file and
    never re-fetched; failed days are retried on the next invocation. Each
    completed checkpoint is a valid, usable calendar, so an interrupted
    backfill degrades to a partial one instead of nothing.

    Parallelism is bounded (3 workers) because the endpoint rate-limits: the
    per-host throttle serialises to 0.35s, so more workers buy nothing but
    429s. Days are independent, which is what makes this safe.
    """
    from concurrent.futures import ThreadPoolExecutor

    today = today or dt.date.today()
    end_d = _as_date(end) if end else today
    want = {s.upper() for s in symbols}
    doc = _read_history_doc()
    scanned: set[str] = set(doc["scanned_days"])
    earnings: dict[str, list[dict[str, Any]]] = doc["earnings"]

    pending: list[dt.date] = []
    d = _as_date(start)
    while d <= end_d:
        if is_trading_day(d) and d.isoformat() not in scanned:
            pending.append(d)
        d += dt.timedelta(days=1)

    def _safe(day: dt.date) -> tuple[dt.date, list[dict[str, Any]] | None]:
        try:
            return day, _fetch_day(day)
        except Exception:  # noqa: BLE001 - one bad day must not kill the backfill
            return day, None

    # Failed days from a previous run are retried, not memorialised.
    failures: list[str] = []
    scanned_now: list[str] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, (day, rows) in enumerate(pool.map(_safe, pending), start=1):
            if rows is None:
                failures.append(day.isoformat())
            else:
                for r in rows:
                    if r["symbol"] not in want:
                        continue
                    entry = {"date": day.isoformat(), "time": r["time"], "fiscal": r["fiscal"]}
                    bucket = earnings.setdefault(r["symbol"], [])
                    if entry not in bucket:
                        bucket.append(entry)
                scanned_now.append(day.isoformat())
            if i % 100 == 0:
                try:
                    from .store import log_line

                    log_line(f"calendar-history: {i}/{len(pending)} days, {len(failures)} failed")
                except Exception:  # noqa: BLE001
                    pass
            if len(scanned_now) and len(scanned_now) % checkpoint_every == 0:
                _write_history(doc, earnings, scanned | set(scanned_now), failures)

    for sym in earnings:
        earnings[sym].sort(key=lambda e: e["date"])
    _write_history(doc, earnings, scanned | set(scanned_now), failures)
    return {
        "status": "ok",
        "days_new": len(scanned_now),
        "days_failed": failures,
        "symbols": sorted(earnings),
        "total_days_scanned": len(scanned) + len(scanned_now),
    }


def _write_history(
    doc: dict[str, Any],
    earnings: dict[str, list[dict[str, Any]]],
    scanned: set[str],
    failures: list[str],
) -> None:
    CALENDAR_DIR.mkdir(parents=True, exist_ok=True)
    out = {
        "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "scanned_days": sorted(scanned),
        "days_failed": failures,
        "earnings": earnings,
    }
    HISTORY_PATH.write_text(json.dumps(out, indent=1, sort_keys=True), encoding="utf-8")


# --------------------------------------------------------------------------- #
# research-facing mask
# --------------------------------------------------------------------------- #
def blackout_dates(
    symbol: str,
    days_before: int = DAYS_BEFORE,
    days_after: int = DAYS_AFTER,
) -> set[str]:
    """Every known blackout ISO date for `symbol`, historical + live cache.

    `days_before` / `days_after` are configurable so the unified suspension
    window (`suspension.py`) can widen the gate without duplicating calendar
    arithmetic. Defaults preserve the original -1/0/+1 window.
    """
    days: set[str] = set()
    for entry in read_history().get(symbol.upper(), []):
        days.add(_as_date(entry["date"]).isoformat())
    for entry in read_calendar().get(symbol.upper(), []):
        days.add(_as_date(entry["date"]).isoformat())
    out: set[str] = set()
    for iso in days:
        e = _as_date(iso)
        d = e
        for _ in range(max(0, days_before)):
            d = prev_trading_day(d)
            out.add(d.isoformat())
        out.add(e.isoformat())
        d = e
        for _ in range(max(0, days_after)):
            d = next_trading_day(d)
            out.add(d.isoformat())
    return out


def blackout_mask(
    dates: pd.Series,
    symbol: str,
    days_before: int = DAYS_BEFORE,
    days_after: int = DAYS_AFTER,
) -> "np.ndarray | None":
    """Boolean array over bars: True where the bar sits in a blackout window.

    None when the symbol has no known report dates (missing calendar), so the
    caller's default path - score everything - is preserved. Pure function of
    committed data: same calendar file, same research output, every time.
    """
    days = blackout_dates(symbol, days_before, days_after)
    if not days:
        return None
    return dates.dt.date.astype(str).isin(days).to_numpy()


def research_aware(settings: dict[str, Any]) -> bool:
    """Is blackout-aware event scoring enabled for research?

    Gated by config so the live announcement gate (always on, cheap) and the
    research statistic change (expensive: numbers move) are independently
    switchable. Tests build settings inline without this key -> hermetic.
    """
    return bool(((settings or {}).get("earnings_blackout") or {}).get("research_aware", False))
