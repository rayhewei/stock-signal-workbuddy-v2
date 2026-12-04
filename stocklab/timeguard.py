"""Market clock, trading-day attribution and scheduling guards.

GitHub Actions cron is fixed UTC, has no notion of US daylight saving, and is
*not* a real-time scheduler: jobs queued at the top of the hour are routinely
delayed by several hours (GitHub documents this explicitly). We therefore
schedule each session twice - one UTC offset per DST half-year - and keep the
guard deliberately tolerant:

  * the guard attributes a run to the trading session it belongs to (a run that
    lands after midnight, on a weekend, or on a holiday still belongs to the
    session that most recently traded), and
  * the CLI layer refuses to run the same (trading day, session) twice, which is
    what actually de-duplicates the two DST crons.

The old +/-30 minute clock window was removed. Combined with multi-hour schedule
delays it made *every* scheduled run a silent no-op: ``cmd_signal`` returned a
normal exit code, so CI stayed green while no signal file and no Slack message
were produced for weeks. Timing now comes from cron; correctness comes from the
run marker.

One delay direction is still not self-healing: when GitHub queues a job *before*
the session lower bound, the guard correctly refuses it and that session is lost
for good (observed 2026-12-01 / 12-02 / 12-04). ``last_closed_trading_day`` and
``session_lower_bound`` exist so the separate ``signal-catchup`` workflow can
replay exactly those missing sessions after the close, using the same clock
semantics as the guard itself.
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


# A delayed run more than this far from its session is stale; refuse it rather
# than publishing signals against prices that are no longer actionable. NYSE
# never closes for 4+ consecutive weekdays, so this only fires on broken cron.
_MAX_CATCHUP_DAYS = 4

# Lower bound per session. It filters the *off-season* DST cron when GitHub is
# on time (in EST the EDT cron arrives ~14:07 / ~16:27 ET, too early). When a
# run is delayed past the bound both crons qualify, so the run marker - not the
# clock - decides which one actually delivers.
_EARLIEST = {
    "preclose": dt.time(14, 30),
    "postclose": dt.time(16, 30),
}

# A session is "settled" only once its lower bound has passed. The replay job
# uses this same instant, so attribution and eligibility can never disagree.
_SESSION_CLOSE_BOUND = _EARLIEST["postclose"]


def session_lower_bound(session: str) -> dt.time:
    """Earliest ET instant at which ``session`` may legitimately run."""
    return _EARLIEST.get(session, dt.time(9, 30))


def bypassed() -> bool:
    """True when a manual / workflow_dispatch run asked to skip the guard."""
    return os.environ.get("STOCKLAB_SKIP_GUARD", "").lower() in {"1", "true", "yes"}


def trading_day_for_run(now: dt.datetime | None = None) -> dt.date:
    """The trading session a run belongs to, tolerating multi-hour delays.

    A run normally lands in the evening ET of its own session. When GitHub
    delays a job past midnight, or into a weekend/holiday, the run still belongs
    to the most recent session that actually traded - not to the runner's
    calendar date. Both the signal payload and the idempotency marker use this
    day, so they cannot disagree.
    """
    now = now or now_et()
    day = now.date()
    for _ in range(10):
        if is_trading_day(day):
            return day
        day -= dt.timedelta(days=1)
    raise RuntimeError("no trading day found within 10 days")


def last_closed_trading_day(now: dt.datetime | None = None) -> dt.date:
    """The most recent trading day whose post-close session has settled.

    ``trading_day_for_run`` answers "which session does this *run* belong to";
    a replay job needs the complementary question: "which session is already
    *over* and can still be recovered". Before the post-close lower bound the
    current calendar day has not traded yet, so a run landing at 05:42 ET on
    Friday belongs to Thursday - attributing it to Friday would make the replay
    wait for a Friday session that has not happened. Weekends and holidays roll
    back exactly like ``trading_day_for_run``.
    """
    now = now or now_et()
    day = now.date()
    if now.time() < _SESSION_CLOSE_BOUND:
        day -= dt.timedelta(days=1)
    for _ in range(10):
        if is_trading_day(day):
            return day
        day -= dt.timedelta(days=1)
    raise RuntimeError("no closed trading day found within 10 days")


def in_window(hhmm: str, tolerance_min: int = 30, now: dt.datetime | None = None) -> bool:
    """Ad-hoc clock check. Kept for tooling/tests; the scheduled guard no longer
    uses it because GitHub schedule delays make any tight window unreliable."""
    now = now or now_et()
    h, m = (int(x) for x in hhmm.split(":"))
    target = now.replace(hour=h, minute=m, second=0, microsecond=0)
    return abs((now - target).total_seconds()) / 60.0 <= tolerance_min


def guard(session: str, now: dt.datetime | None = None) -> tuple[bool, str]:
    """Return (should_run, reason) for a scheduled signal session.

    Deliberately tolerant of clock drift: cron decides *when*, and the
    (trading day, session) run marker decides *whether*. Only a pre-session
    arrival or a session so stale that its prices are no longer actionable can
    refuse a run. The bound is anchored on the *attributed trading day*, so a
    delayed run landing after midnight is not mistaken for an early one.
    """
    if bypassed():
        return True, "guard bypassed by STOCKLAB_SKIP_GUARD"
    # Accept an explicit clock so the caller can derive the trading day from
    # the exact same instant (they must never disagree at a midnight boundary).
    now = now or now_et()
    day = trading_day_for_run(now)
    lag = (now.date() - day).days
    earliest = session_lower_bound(session)
    anchor = dt.datetime.combine(day, earliest, tzinfo=ET)
    if now < anchor:
        return False, f"too early for {session}: before {earliest:%H:%M} ET on {day} (now {now:%Y-%m-%d %H:%M} ET)"
    if lag > _MAX_CATCHUP_DAYS:
        return False, f"trading day {day} is {lag}d stale (now {now:%Y-%m-%d %H:%M} ET)"
    return True, (
        f"trading day {day} (now {now:%Y-%m-%d %H:%M} ET, lag {lag}d); "
        "schedule-driven, no clock window"
    )
