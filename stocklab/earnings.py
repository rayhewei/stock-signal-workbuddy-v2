"""Earnings blackout: no NEW stance may begin around an earnings release.

Semantics (fixed by the operator, 2026-11-13):
  * An EXISTING trend may end any day - including the day before earnings.
    Stances may flip, targets expire, nothing is frozen.
  * A NEW trend may not be announced while the symbol sits inside the
    blackout window: the trading day BEFORE earnings, the earnings day
    itself, and the trading day AFTER earnings. The "day after" leg exists
    because most releases land after the close and the market's first
    reaction is the next session's bar - a stance born on that bar is
    earnings noise wearing a strategy's uniform.

Why this matters: the move threshold this lab hunts (+15% in ~a month) is
exactly the magnitude that earnings gaps produce by themselves. A rule that
"calls" an earnings jump has not demonstrated skill; it has demonstrated a
calendar. Precision measured without blackout is systematically inflated for
every strategy that trades through report dates.

Data source: api.nasdaq.com/api/calendar/earnings?date=YYYY-MM-DD returns
every company reporting on that date. Coverage is ~3-6 weeks forward (the
calendar populates as companies confirm dates), so a daily scan of
[today - 7,  t + 60] trading days keeps the cache fresh for both the
"day after" leg (recent past) and the "day before" leg (near future).

Degradation contract: if the calendar is missing or stale, blackout gating
silently becomes a no-op with a health note - a missing calendar must never
block the rest of the signal pipeline.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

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
def blackout_info(symbol: str, day: str | dt.date) -> dict[str, Any] | None:
    """Is `day` inside symbol's earnings blackout window?

    Returns {"earnings_date", "relation", "time"} or None. Pure function over
    the on-disk cache: no network, no clock. Missing calendar -> None.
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
        if d == prev_trading_day(ed):
            return {"earnings_date": e["date"], "relation": "day_before", "time": e.get("time")}
        if d == next_trading_day(ed):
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
