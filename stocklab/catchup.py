"""Replay post-close sessions that GitHub's scheduler silently skipped.

A scheduled signal run can land *before* its session lower bound (GitHub queues
cron jobs at unpredictable offsets - the 2026-12-02 postclose job arrived at
12:48 ET). ``timeguard.guard`` correctly refuses that run and returns a normal
exit code, so the job is green while that trading day never gets a signal file
or a Slack DM. Nothing in the original design retried it.

This module is the retry: a separate ``signal-catchup`` workflow fires a couple
of hours after the close and asks, for each recently closed trading day, whether
the postclose session actually happened. If it did not, the session is replayed
with the same ``signals.run`` used by the scheduled job, attributed to the day
it belongs to, and stamped with an idempotency marker so a late-arriving normal
job cannot send a duplicate DM.

Why postclose only: it is the authoritative settled-bar run that writes
``StockData/signals/YYYY-MM-DD.json`` (the dashboard trend feed's source) and
sends the daily DM. Preclose is a one-hour-before-close heads-up with no
decision value after the close; ``signals.run`` re-derives the day's stance from
the data on every run, so a missing preclose cannot lose a trend.

Idempotency has two independent witnesses: the ``(day, session)`` marker under
``signals/_runs/``, and the committed postclose artifact itself. A lost marker
must not cause a second DM, so an existing artifact is treated as proof and the
marker is merely backfilled.
"""
from __future__ import annotations

import datetime as dt
import json
from typing import Any

from . import paths, signals, store, timeguard

SESSION = "postclose"

# Same ceiling as timeguard._MAX_CATCHUP_DAYS. Beyond this the prices are no
# longer actionable and a replay would only deliver a stale DM.
MAX_REPLAY_DAYS = 4


def _prev_trading_day(day: dt.date) -> dt.date:
    d = day - dt.timedelta(days=1)
    for _ in range(10):
        if timeguard.is_trading_day(d):
            return d
        d -= dt.timedelta(days=1)
    raise RuntimeError("no trading day found within 10 days")


def _recent_closed_days(now: dt.datetime, days: int) -> list[dt.date]:
    """The last ``days`` settled sessions, oldest first."""
    out = [timeguard.last_closed_trading_day(now)]
    for _ in range(days - 1):
        out.append(_prev_trading_day(out[-1]))
    return list(reversed(out))


def _artifact_covers(day: dt.date) -> bool:
    """A committed postclose artifact is authoritative proof the session ran."""
    p = paths.SIGNAL_DIR / f"{day.isoformat()}.json"
    try:
        obj = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return obj.get("session") == SESSION and obj.get("trading_day_et") == day.isoformat()


def run(
    now: dt.datetime | None = None,
    days: int = 1,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Ensure recently closed trading days produced a postclose signal run.

    ``days`` defaults to 1: the workflow runs every trading evening, so a
    single day of lookback covers one skipped job without replaying a backlog
    of stale alerts. Raise it (up to ``MAX_REPLAY_DAYS``) only for a deliberate
    manual backfill. ``dry_run`` produces the plan without writing markers,
    artifacts or Slack messages.
    """
    now = now or timeguard.now_et()
    days = max(1, min(int(days), MAX_REPLAY_DAYS))
    due_time = timeguard.session_lower_bound(SESSION)

    checked: list[str] = []
    replayed: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    backfilled: list[str] = []

    for day in _recent_closed_days(now, days):
        ds = day.isoformat()
        checked.append(ds)
        has_marker = store.has_session_run(ds, SESSION)
        has_artifact = _artifact_covers(day)

        if has_marker or has_artifact:
            if has_artifact and not has_marker:
                if not dry_run:
                    store.mark_session_run(
                        ds,
                        SESSION,
                        {"tracked": 0, "new_signals": 0, "slack": {}},
                        note="backfilled_from_artifact",
                    )
                backfilled.append(ds)
            skipped.append(
                {"day": ds, "reason": "marker_present" if has_marker else "artifact_present"}
            )
            continue

        due = dt.datetime.combine(day, due_time, tzinfo=timeguard.ET)
        if now < due:
            skipped.append({"day": ds, "reason": "not_due_yet"})
            continue
        lag = (now.date() - day).days
        if lag > MAX_REPLAY_DAYS:
            skipped.append({"day": ds, "reason": f"too_stale_{lag}d"})
            continue

        if dry_run:
            replayed.append({"day": ds, "dry_run": True})
            continue

        result = signals.run(SESSION, None, day=day, catch_up=True)
        if result.get("reason") == "empty_registry":
            # Do not mark a run that never produced signals, so it stays retryable.
            skipped.append({"day": ds, "reason": "empty_registry"})
            continue
        store.mark_session_run(ds, SESSION, result, note="catch_up")
        replayed.append(
            {
                "day": ds,
                "tracked": result.get("tracked", 0),
                "new_signals": result.get("new_signals", 0),
                "slack": result.get("slack", {}),
            }
        )

    return {
        "session": SESSION,
        "as_of_et": now.isoformat(timespec="seconds"),
        "days_requested": days,
        "days_checked": checked,
        "replayed": replayed,
        "backfilled": backfilled,
        "skipped": skipped,
        "dry_run": dry_run,
    }
