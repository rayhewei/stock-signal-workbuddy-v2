"""Market clock and scheduling guards.

GitHub Actions cron is fixed UTC and has no concept of US daylight saving. A job
scheduled at 19:00 UTC fires at 15:00 ET in summer and 14:00 ET in winter - so a
"one hour before the close" alert silently drifts an hour for half the year.

The fix used here: schedule each job twice (once for each UTC offset) and let the
guard exit unless the *exchange* clock is actually at the intended time. The cost
is one no-op run per day; the benefit is that the alert lands at the right time
year-round, including across DST transitions.
"""
from __future__ import annotations

import datetime as dt
import os
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")

# Algorithmic US market holidays - no hardcoded table to go stale.
# Values are (rule, observed_on_saturday). Saturday observance is NOT uniform:
# a Saturday New Year's Day leaves the market open on the preceding Friday,
# while every other Saturday holiday is observed on that Friday.
_US_HOLIDAY_RULES = {
    "new_year": (lambda y: dt.date(y, 1, 1), False),
    "mlk": (lambda y: _nth_weekday(y, 1, 0, 3), True),          # 3rd Monday of January
    "presidents": (lambda y: _nth_weekday(y, 2, 0, 3), True),   # 3rd Monday of February
    "memorial": (lambda y: _last_weekday(y, 5, 0), True),       # last Monday of May
    "juneteenth": (lambda y: dt.date(y, 6, 19), True),          # NYSE holiday from 2022
    "independence": (lambda y: dt.date(y, 7, 4), True),
    "labor": (lambda y: _nth_weekday(y, 9, 0, 1), True),        # 1st Monday of September
    "thanksgiving": (lambda y: _nth_weekday(y, 11, 3, 4), True),  # 4th Thursday of November
    "christmas": (lambda y: dt.date(y, 12, 25), True),
}


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    d = dt.date(year, month, 1)
    offset = (weekday - d.weekday()) % 7
    return d + dt.timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    if month == 12:
        d = dt.date(year, 12, 31)
    else:
        d = dt.date(year, month + 1, 1) - dt.timedelta(days=1)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: dt.date, saturday_friday: bool = True) -> dt.date | None:
    """Saturday holidays observed Friday; Sunday holidays observed Monday."""
    if d.weekday() == 5:
        return d - dt.timedelta(days=1) if saturday_friday else None
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def market_holidays(year: int) -> set[dt.date]:
    out: set[dt.date] = set()
    for name, (rule, sat_fri) in _US_HOLIDAY_RULES.items():
        try:
            day = rule(year)
        except Exception:  # noqa: BLE001
            continue
        # Juneteenth only became an exchange holiday in 2022.
        if name == "juneteenth" and year < 2022:
            continue
        observed = _observed(day, sat_fri)
        if observed:
            out.add(observed)
    # Good Friday: markets closed. Approximated via Easter computus.
    out.add(_good_friday(year))
    return out


def _good_friday(year: int) -> dt.date:
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month, day = divmod(h + l - 7 * m + 114, 31)
    easter = dt.date(year, month, day + 1)
    return easter - dt.timedelta(days=2)


def is_trading_day(day: dt.date | None = None) -> bool:
    day = day or now_et().date()
    if day.weekday() >= 5:
        return False
    return day not in market_holidays(day.year)


def now_et() -> dt.datetime:
    return dt.datetime.now(ET)


def in_window(hhmm: str, tolerance_min: int = 30, now: dt.datetime | None = None) -> bool:
    now = now or now_et()
    h, m = (int(x) for x in hhmm.split(":"))
    target = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return abs((now - target).total_seconds()) / 60.0 <= tolerance_min


def guard(session: str) -> tuple[bool, str]:
    """Return (should_run, reason). Bypass with STOCKLAB_SKIP_GUARD=1."""
    if os.environ.get("STOCKLAB_SKIP_GUARD", "").lower() in {"1", "true", "yes"}:
        return True, "guard bypassed by STOCKLAB_SKIP_GUARD"
    now = now_et()
    if not is_trading_day(now.date()):
        return False, f"{now.date()} is not a US trading day"
    target = {"preclose": "15:00", "postclose": "17:00"}.get(session)
    if not target:
        return True, "no guard for session"
    if in_window(target, tolerance_min=30, now=now):
        return True, f"within window around {target} ET (now {now:%H:%M})"
    return False, f"outside window {target} ET (now {now:%H:%M})"
