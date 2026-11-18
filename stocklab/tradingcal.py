"""Trading-day arithmetic for forward-looking dates.

The exchange calendar itself lives in `timeguard` (one source of truth). This
module only answers "what date is N trading days after this one?", using two
inputs in priority order:

  1. the symbol's own bar dates - exact for anything in the past, because a
     date that has a bar *is* a trading day;
  2. the holiday rules in `timeguard` - used to project beyond the last bar,
     which is all an "expected end date" ever needs (a forecast, not a
     commitment).

Unscheduled closures (a hurricane, a national day of mourning) cannot be
predicted and do not matter for an estimate.
"""
from __future__ import annotations

import datetime as dt
from typing import Iterable

from . import timeguard


def _as_date(d) -> dt.date:
    """Accept date, datetime or pandas.Timestamp from a bar series."""
    if isinstance(d, dt.datetime):
        return d.date()
    if hasattr(d, "date"):
        return d.date()
    return d


def shift(start: dt.date, n: int, known: Iterable | None = None) -> dt.date:
    """Move `n` trading days from `start` (n may be negative).

    When `known` (the instrument's bar dates) covers the landing index the
    answer is exact; otherwise the move is projected from `start` with the
    exchange holiday rules.
    """
    start = _as_date(start)
    if n == 0:
        return start
    if known is not None:
        dates = sorted(_as_date(d) for d in known)
        try:
            i = dates.index(start)
        except ValueError:
            i = None
        if i is not None and 0 <= i + n < len(dates):
            return dates[i + n]

    step = 1 if n > 0 else -1
    d, counted = start, 0
    while counted < abs(n):
        d += dt.timedelta(days=step)
        if timeguard.is_trading_day(d):
            counted += 1
    return d
