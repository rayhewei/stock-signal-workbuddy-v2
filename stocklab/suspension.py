"""Unified trend-suspension windows: earnings + market-wide circuit breakers.

Semantics (fixed by the operator, 2026-12-04):

  * Inside ANY suspension window ALL trend analysis stops. Stances are forced
    flat, so a running trend ends on the last bar BEFORE the window. Nothing
    is frozen in place and carried across: a trend may not survive an event.
  * On the FIRST bar AFTER the window analysis restarts. Because the previous
    bar was forced flat, a directional stance there is a genuine transition:
    `is_new = True`, `trend_start` is dated to that bar, and the usual Slack
    seven-element DM goes out. This is a fresh trend, not a resumed one.
  * The two window sources are merged:
      - earnings (per symbol): report day, the trading day before and after;
      - circuit breaker (market-wide, all symbols): halt day + days_after.
  * Both live signals and research use the SAME mask. Research additionally
    truncates any forward label path that would cross a window, so a trend
    that live would have ended cannot be scored on post-event prices.

Degradation contract: a missing earnings calendar or missing SPY bars never
blocks the pipeline. If neither source yields a window, `mask()` returns None
and the caller's default path (score/act on everything) is preserved.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd

from . import circuit_breaker, earnings


def config(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    if settings is None:
        from .research import load_settings

        settings = load_settings()
    return (settings or {}).get("trend_suspension") or {}


def enabled(settings: dict[str, Any] | None = None) -> bool:
    """Master switch. Off => legacy behaviour (no suspension at all)."""
    return bool(config(settings).get("enabled", True))


def research_aware(settings: dict[str, Any] | None = None) -> bool:
    """Does research score on suspension-aware labels?

    Kept as its own switch so the live gate (always on) and the statistic
    change (expensive: OOS numbers move) stay independently switchable. Falls
    back to the legacy `earnings_blackout.research_aware` key so existing
    configs and A/B scripts keep working.
    """
    if settings is None:
        from .research import load_settings

        settings = load_settings()
    cfg = config(settings)
    if "research_aware" in cfg:
        return bool(cfg["research_aware"])
    return bool(((settings or {}).get("earnings_blackout") or {}).get("research_aware", False))


def _cfg(settings: dict[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    root = config(settings)
    return root.get("circuit_breaker") or {}, root.get("earnings") or {}


def _earnings_kwargs(earn_cfg: dict[str, Any]) -> dict[str, int]:
    """Only pass window overrides when they differ from earnings' defaults.

    Keeping the common case as a plain 2-arg `blackout_info(symbol, day)` call
    preserves compatibility with existing callers (and test doubles) that mock
    that signature.
    """
    before = int(earn_cfg.get("days_before", earnings.DAYS_BEFORE))
    after = int(earn_cfg.get("days_after", earnings.DAYS_AFTER))
    if before == earnings.DAYS_BEFORE and after == earnings.DAYS_AFTER:
        return {}
    return {"days_before": before, "days_after": after}


def suspension_dates(
    symbol: str,
    settings: dict[str, Any] | None = None,
    bench: pd.DataFrame | None = None,
) -> set[str]:
    """All ISO dates where trend analysis is suspended for `symbol`."""
    if not enabled(settings):
        return set()
    cb_cfg, earn_cfg = _cfg(settings)
    days: set[str] = set()
    try:
        days |= earnings.blackout_dates(symbol, **_earnings_kwargs(earn_cfg))
    except Exception:  # noqa: BLE001 - a broken calendar must not kill signals
        pass
    try:
        days |= set(circuit_breaker.suspension_dates(bench, cb_cfg))
    except Exception:  # noqa: BLE001 - a missing SPY frame must not kill signals
        pass
    return days


def mask(
    dates: pd.Series,
    symbol: str,
    settings: dict[str, Any] | None = None,
    bench: pd.DataFrame | None = None,
) -> "np.ndarray | None":
    """Boolean array over bars; True = suspend all trend analysis. None = no windows."""
    days = suspension_dates(symbol, settings, bench)
    if not days:
        return None
    return dates.dt.date.astype(str).isin(days).to_numpy()


def info(
    symbol: str,
    day: str | dt.date,
    settings: dict[str, Any] | None = None,
    bench: pd.DataFrame | None = None,
) -> dict[str, Any] | None:
    """Why is `day` suspended? Circuit breaker wins (market-wide, rarer)."""
    if not enabled(settings):
        return None
    cb_cfg, earn_cfg = _cfg(settings)
    try:
        cb = circuit_breaker.info(day, bench, cb_cfg)
    except Exception:  # noqa: BLE001
        cb = None
    if cb:
        return cb
    try:
        e = earnings.blackout_info(symbol, day, **_earnings_kwargs(earn_cfg))
    except Exception:  # noqa: BLE001
        e = None
    if e:
        return {"type": "earnings", **e}
    return None


def note(hit: dict[str, Any] | None) -> str | None:
    """Human-readable reason attached to a suppressed / restarted alert."""
    if not hit:
        return None
    if hit.get("type") == "circuit_breaker":
        rel = "circuit breaker day" if hit.get("relation") == "circuit_breaker_day" else "day after circuit breaker"
        return (
            f"trend suspended ({rel}, SPY {hit.get('drop_pct', 0) * 100:.1f}% low vs prior close, "
            f"level {hit.get('level')}, {hit.get('date')})"
        )
    rel = {
        "day_before": "day before earnings",
        "earnings_day": "earnings day",
        "day_after": "day after earnings",
    }.get(hit.get("relation"), "near earnings")
    return f"trend suspended ({rel}, report {hit.get('earnings_date')})"


def health(settings: dict[str, Any] | None = None) -> dict[str, Any]:
    """Audit block committed with each signal payload."""
    if not enabled(settings):
        return {"enabled": False}
    cb_cfg, _ = _cfg(settings)
    out: dict[str, Any] = {"enabled": True, "earnings_calendar": earnings.calendar_meta()}
    try:
        out["circuit_breaker"] = circuit_breaker.health(cb_cfg)
    except Exception as exc:  # noqa: BLE001
        out["circuit_breaker"] = {"status": "error", "error": type(exc).__name__}
    return out
