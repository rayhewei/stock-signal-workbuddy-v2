"""Live signal generation for the pre-close and post-close runs.

Semantics of each run:
  * preclose  - executed ~15:00 ET. The current session is still open, so the
                latest daily bar does not exist yet. We synthesise a provisional
                bar from the live quote and ask: "if the session closed here,
                would a new stance trigger?" This is precisely the decision a
                trader faces an hour before the bell.
  * postclose - executed ~17:00 ET. The regular session bar is final, and the
                extended session is live. We ingest the settled bar and prefer
                the after-hours price for the reference level.

A signal only fires on a *stance transition* on the latest bar, so the same trend
is not re-announced every day. Existing stances are still reported as context.
"""
from __future__ import annotations

import datetime as dt
from typing import Any

import numpy as np
import pandas as pd

from . import indicators, sources, store, strategies, timeguard
from .research import load_settings


def _today_et() -> dt.date:
    """Attribute this run to its trading session (DST-aware, delay-tolerant).

    ``timeguard`` is the single source of truth for the exchange calendar; the
    old fixed UTC-5 offset drifted by an hour every summer.
    """
    return timeguard.trading_day_for_run()


def _live_price(quote: dict[str, Any] | None, prefer_extended: bool) -> dict[str, Any]:
    """Pick the most relevant reference price from a Nasdaq quote payload."""
    out = {"price": np.nan, "change_pct": np.nan, "as_of": None, "session": "none", "status": None}
    if not quote:
        return out
    out["status"] = quote.get("market_status")
    reg = quote.get("regular") or {}
    ext = quote.get("extended") or {}
    use_ext = prefer_extended and ext.get("last")
    src = ext if use_ext else reg
    if src.get("last"):
        out.update(
            price=float(src["last"]),
            change_pct=float(src.get("change_pct", np.nan)),
            as_of=src.get("as_of"),
            session="extended" if use_ext else "regular",
        )
    return out


def live_frame(daily: pd.DataFrame, price: float, day: dt.date) -> pd.DataFrame:
    """Append today's provisional bar using the live price.

    A flat bar (open=high=low=close) would zero out range, gap and volatility
    features and blind half the strategy library. Instead we anchor the open at
    the prior close, which preserves the two quantities that actually matter
    intraday: today's return and the true range so far.
    """
    df = daily.copy()
    today = pd.Timestamp(day)
    if df.empty:
        return df
    if df["date"].iloc[-1] == today:
        prev_close = float(df["close"].iloc[-2]) if len(df) > 1 else price
        df.loc[df.index[-1], "close"] = price
        df.loc[df.index[-1], "adj_close"] = price
        df.loc[df.index[-1], "high"] = max(price, float(df.loc[df.index[-1], "open"]))
        df.loc[df.index[-1], "low"] = min(price, float(df.loc[df.index[-1], "low"]))
        return df
    prev_close = float(df["close"].iloc[-1])
    ref_open = prev_close if np.isfinite(prev_close) else price
    new_row = {
        "date": today,
        "open": ref_open,
        "high": max(ref_open, price),
        "low": min(ref_open, price),
        "close": price,
        "volume": np.nan,
        "adj_close": price,
    }
    return pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)


def _ensure_today_bar(df: pd.DataFrame, symbol: str, day: dt.date, session: str) -> pd.DataFrame:
    """Post-close: pull the settled bar. Pre-close: leave it to live_frame."""
    if session != "postclose" or df.empty:
        return df
    if df["date"].iloc[-1] == pd.Timestamp(day):
        return df
    bar = sources.fetch_today_bar(symbol, day)
    if not bar:
        return df
    return pd.concat([df, pd.DataFrame([bar])], ignore_index=True)


def evaluate_entry(
    symbol: str,
    entry: dict[str, Any],
    df: pd.DataFrame,
    price: float,
    change_pct: float,
    day: dt.date | None = None,
) -> dict[str, Any] | None:
    """Compute the current stance and whether it just flipped.

    `day` enables the unified trend-suspension window (earnings + market-wide
    circuit breaker). ALL trend analysis stops inside a window: the signal
    series is forced flat on those bars, so a running trend's contiguous run
    ends on the last bar BEFORE the window. On the first bar AFTER it, the
    previous bar is flat, so a directional stance is a genuine transition -
    `is_new = True`, `trend_start` is re-dated to that bar and a fresh Slack DM
    goes out. Analysis restarts; it does not resume the old trend.
    """
    if df.empty or len(df) < 260:
        return None
    feats = indicators.build_features(df, store.read_benchmark())
    try:
        sig = strategies.signal_for(entry["strategy"], entry["params"], feats)
    except Exception as exc:  # noqa: BLE001
        store.log_line(f"{symbol}: signal error {exc}")
        return None
    if len(sig) < 2:
        return None
    sig_arr = np.asarray(sig, dtype=float).copy()
    n_bars = len(sig_arr)

    # Unified risk-event suspension. The mask is over the WHOLE history, not
    # just today: that is what makes a trend terminate before the event and a
    # new one start after it, without any persistent position state.
    from . import suspension

    suspended = None
    blackout = None
    if day is not None:
        try:
            smask = suspension.mask(df["date"], symbol)
            if smask is not None and len(smask) == n_bars and smask.any():
                sig_arr[smask] = 0.0
            suspended = suspension.info(symbol, day)
        except Exception as exc:  # noqa: BLE001 - a gate crash must not kill alerts
            store.log_line(f"{symbol}: suspension gate error {type(exc).__name__}")
            suspended = None
        if suspended and suspended.get("type") == "earnings":
            blackout = {k: v for k, v in suspended.items() if k != "type"}

    last, prev = float(sig_arr[-1]), float(sig_arr[-2])
    direction = int(last)
    # Only VALIDATED rules may raise an alert. A watch-tier rule that has not
    # cleared the gates is still shown for context, but never as a new signal -
    # otherwise a 28%-precision rule would page you like a 75% one.
    validated = entry.get("status") == "active"
    is_new = validated and direction != 0 and direction != int(prev)

    # Keep the next report visible even while flat: inside a suspension window
    # the operator needs to know WHEN analysis is allowed to restart.
    upcoming_report = None
    if day is not None:
        from . import earnings as earnings_mod

        try:
            upcoming_report = earnings_mod.next_earnings(symbol, day)
        except Exception:  # noqa: BLE001
            upcoming_report = None

    atr_pct = float(feats["atr_pct"].iloc[-1]) if np.isfinite(feats["atr_pct"].iloc[-1]) else 0.03

    thr = float(load_settings()["labeling"]["move_threshold"])
    oos = entry.get("oos") or {}
    avg_days = oos.get("avg_days_to_target") or 15

    # Speed category: how quickly does this stock's edge typically pay out?
    # The registry carries the FIRST configured category the stock cleared -
    # turbo (+-11% within 5 trading days), rapid (+-15% within 15), fast
    # (+-15% within 21) or slow (22-33) - each with its own success bar.
    cat = entry.get("category") or {}
    category = cat.get("name")
    category_success_rate = None
    category_median_days = None
    category_window = None
    category_move = None
    if category:
        info = (cat.get("cats") or {}).get(category) or {}
        category_success_rate = info.get("rate")
        category_median_days = info.get("median_days")
        category_move = info.get("move")
        max_d = info.get("max_days")
        min_d = info.get("min_days")
        if max_d:
            if min_d and min_d > 1:
                category_window = f"{min_d}-{max_d} trading days"
            else:
                category_window = f"\u2264 {max_d} trading days"

    ref = price if np.isfinite(price) else float(feats["close"].iloc[-1])
    target = ref * (1 + direction * thr)
    stop = ref * (1 - direction * 2.0 * atr_pct)

    # Trend start: the first bar of the current contiguous same-direction run.
    # This answers "since when?" for every stance shown, not just the new ones.
    trend_start = trend_days = trend_start_price = trend_move_pct = None
    if direction != 0:
        i = n_bars - 1
        while i >= 0 and float(sig_arr[i]) == direction:
            i -= 1
        start_i = i + 1
        trend_days = n_bars - 1 - start_i  # bars elapsed since the run began
        trend_start = str(df["date"].iloc[start_i].date())
        sp = float(df["close"].iloc[start_i]) if np.isfinite(df["close"].iloc[start_i]) else None
        trend_start_price = round(sp, 4) if sp is not None else None
        if sp and ref and np.isfinite(ref):
            trend_move_pct = round((ref - sp) / sp, 4)

    # Trend target: a fixed price level anchored at the START of the run. The
    # successful-episode move (11% for TURBO, 15% otherwise) is measured from
    # the entry bar, so unlike the rolling target_price/stop pair - which are
    # recomputed off today's price every session - this level stays constant
    # for the life of the trend and can show real progress toward it.
    move = float(category_move) if category_move else thr
    trend_target_price = None
    trend_target_pct = None
    if direction != 0 and trend_start_price:
        trend_target_pct = round(move, 4)
        trend_target_price = round(trend_start_price * (1 + direction * move), 4)

    # ---- expected resolution -------------------------------------------------
    # "When should this trend be done?" Two estimates, best first:
    #   * classified stock -> the median time-to-target of its own category
    #     (only hits that resolved inside that category's window);
    #   * everything else  -> the mean days-to-target across all OOS hits.
    # Success rate follows the same precedence: a category's own hit rate when
    # the stock earned a category, otherwise the overall OOS precision. Both
    # rates use all resolved signals as the denominator, so they are directly
    # comparable - and the source is reported so the number is never ambiguous.
    expected_days = None
    expected_days_source = None
    success_rate = oos.get("precision")
    success_rate_source = "oos"
    if category and category_median_days is not None and category_median_days == category_median_days:
        expected_days = int(round(float(category_median_days)))
        expected_days_source = "category"
        success_rate = category_success_rate
        success_rate_source = category
    elif avg_days and avg_days == avg_days:
        expected_days = int(round(float(avg_days)))
        expected_days_source = "oos"

    expected_end = None
    expected_end_passed = False
    deadline_end = None
    if trend_start and expected_days:
        from . import tradingcal

        start_d = dt.date.fromisoformat(trend_start)
        known = df["date"].tolist()
        expected_end = str(tradingcal.shift(start_d, expected_days, known))
        # Older trends outlive the estimate routinely; the date is then a fact
        # about the past, and the notification must not read like a forecast.
        if day is not None:
            expected_end_passed = expected_end < day.isoformat()
        # A category promises the move *inside* a window; the window's far edge
        # is the date after which the claim is void, not merely late.
        if category:
            win = (cat.get("cats") or {}).get(category) or {}
            max_days = win.get("max_days")
            if max_days:
                deadline_end = str(tradingcal.shift(start_d, int(max_days), known))

    note = None if entry.get("status") == "active" else "unvalidated: research gates not fully met"
    if suspended is not None:
        why = suspension.note(suspended)
        note = f"{note}; {why}" if note else why

    return {
        "symbol": symbol,
        "direction": direction,
        "stance": {1: "bullish", -1: "bearish", 0: "flat"}[direction],
        "is_new": bool(is_new),
        "blackout": blackout,
        "suspension": suspended,
        "trend_start": trend_start,
        "trend_days": trend_days,
        "trend_start_price": trend_start_price,
        "trend_move_pct": trend_move_pct,
        "trend_target_price": trend_target_price,
        "trend_target_pct": trend_target_pct,
        "price": round(ref, 4),
        "change_pct": None if change_pct != change_pct else round(change_pct, 4),
        "target_price": round(target, 4),
        "target_pct": thr,
        "stop_price": round(stop, 4),
        "atr_pct": round(atr_pct, 4),
        "strategy": entry["strategy"],
        "params": entry.get("params"),
        "oos_precision": (oos.get("precision") or 0.0),
        "oos_n": oos.get("n", 0),
        "oos_hits": oos.get("hits", 0),
        "wilson_lb": (oos.get("wilson_lb") or 0.0),
        "lift": entry.get("lift", 0.0),
        "expected_days_to_target": avg_days,
        "expected_days": expected_days,
        "expected_days_source": expected_days_source,
        "expected_end": expected_end,
        "expected_end_passed": expected_end_passed,
        "deadline_end": deadline_end,
        "success_rate": success_rate,
        "success_rate_source": success_rate_source,
        "category": category,
        "category_success_rate": category_success_rate,
        "category_median_days": category_median_days,
        "category_window": category_window,
        "category_move": category_move,
        "roc21": round(float(feats["roc21"].iloc[-1]), 4) if np.isfinite(feats["roc21"].iloc[-1]) else None,
        "next_earnings": upcoming_report,
        "note": note,
    }


def _fetch_quote_safe(sym: str) -> tuple[str, dict[str, Any] | None, str]:
    """Concurrent worker: never raises, always reports."""
    try:
        q = sources.fetch_nasdaq_quote(sym)
        store.write_quote(sym, q)
        return sym, q, "ok"
    except Exception as exc:  # noqa: BLE001
        return sym, None, f"{type(exc).__name__}"


def run(
    session: str,
    settings: dict[str, Any] | None = None,
    refresh: bool = True,
    dry_run: bool = False,
    day: dt.date | None = None,
    catch_up: bool = False,
) -> dict[str, Any]:
    from concurrent.futures import ThreadPoolExecutor

    settings = settings or load_settings()
    health: dict[str, str] = {}
    alerts: list[dict[str, Any]] = []
    registry = store.read_registry()
    entries = {k: v for k, v in (registry.get("symbols") or {}).items() if v.get("status") in {"active", "watch"}}
    # CLI passes the guard-attributed day so the payload and the run marker can
    # never disagree about which session this run belongs to.
    today = day or _today_et()

    if not entries:
        store.log_line("signal: registry has no active/watch symbols - run `research` first")
        return {"session": session, "alerts": [], "new_signals": 0, "tracked": 0, "reason": "empty_registry"}

    # Quotes are fetched concurrently: the endpoint is intermittently slow and
    # serial fetching turns one bad minute into a six-minute job.
    quotes: dict[str, dict[str, Any] | None] = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for sym, quote, status in pool.map(_fetch_quote_safe, list(entries)):
            quotes[sym] = quote
            if status != "ok":
                health[sym] = f"quote:{status}"

    for sym, entry in entries.items():
        try:
            df = store.read_daily(sym)
            df = _ensure_today_bar(df, sym, today, session)
        except Exception as exc:  # noqa: BLE001
            health[sym] = health.get(sym, "") + f"|read:{type(exc).__name__}"
            df = store.read_daily(sym)

        quote = quotes.get(sym)
        if quote is None:
            quote = store.read_quote(sym)  # last known good snapshot
            if quote:
                health[sym] = health.get(sym, "") + "|cached_quote"

        lp = _live_price(quote, prefer_extended=(session == "postclose"))
        price = lp["price"]
        if not np.isfinite(price):
            price = float(df["close"].iloc[-1]) if not df.empty else np.nan
            health[sym] = health.get(sym, "") + "|price_from_history"

        frame = live_frame(df, price, today) if session == "preclose" else df
        alert = evaluate_entry(sym, entry, frame, price, lp["change_pct"] or np.nan, day=today)
        if alert is None:
            continue
        alert["session"] = session
        alert["quote_session"] = lp["session"]
        alert["market_status"] = lp["status"]
        alerts.append(alert)

    alerts.sort(key=lambda a: (not a["is_new"], -a["oos_precision"], -a["wilson_lb"], a["symbol"]))
    new_alerts = [a for a in alerts if a["is_new"]]

    # Shadow rules are recorded silently. A discovered rule must accumulate
    # live evidence before it may alert, so it never appears in `alerts`.
    shadow_stats: dict[str, Any] = {}
    try:
        from . import discovery

        shadow_stats = discovery.shadow_scan(today.isoformat())
    except Exception as exc:  # noqa: BLE001
        shadow_stats = {"error": f"{type(exc).__name__}: {exc}"}

    clock = timeguard.now_et()
    payload = {
        "session": session,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        # Record the real clock too: schedule delays of several hours are normal
        # on GitHub, and the audit trail should show when a run actually landed.
        "clock_et": clock.isoformat(timespec="seconds"),
        "schedule_lag_days": (clock.date() - today).days,
        "trading_day_et": today.isoformat(),
        "new_signals": len(new_alerts),
        "tracked": len(alerts),
        "alerts": alerts,
        "shadow": shadow_stats,
        "health": health,
    }
    # Suspension gating depends on the earnings cache and the SPY benchmark;
    # their absence must be visible in the committed artifact, not silently
    # discovered months later.
    try:
        from . import earnings as earnings_mod, suspension

        payload["earnings_calendar"] = earnings_mod.calendar_meta()
        payload["trend_suspension"] = suspension.health(settings)
    except Exception as exc:  # noqa: BLE001
        payload["trend_suspension"] = {"status": "error", "error": type(exc).__name__}
    # Only replayed sessions carry this flag, so a normal artifact is byte-for-
    # byte unchanged and the audit trail can still tell a late alert from an
    # on-time one. The Slack text itself is deliberately identical.
    if catch_up:
        payload["catch_up"] = True
    store.write_signals(today.isoformat(), payload)

    if not dry_run and alerts:
        from . import slack

        if not slack.enabled(settings):
            payload["slack"] = {"ok": None, "error": None,
                                "skipped": "disabled_in_settings"}
        else:
            try:
                # Direct message by default: a user ID needs no channel invite and
                # no scopes beyond chat:write. Channel delivery is opt-in via
                # SLACK_CHANNEL_ID / SLACK_CHANNEL_NAME.
                channel = slack.ensure_dm(settings)
                meta = {
                    "data_status": f"{len(alerts)}/{len(entries)} symbols priced",
                    "market_status": alerts[0].get("market_status") if alerts else "n/a",
                    "registry_version": registry.get("version", 1),
                }
                text, blocks = slack.build_signal_message(alerts, session, meta)
                resp = slack.post_message(channel, text, blocks)
                payload["slack"] = {"ok": bool(resp.get("ok")), "error": resp.get("error"), "destination": channel}
            except Exception as exc:  # noqa: BLE001
                payload["slack"] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        # Re-write so the committed audit artifact includes the delivery verdict.
        store.write_signals(today.isoformat(), payload)

    store.log_line(
        f"session={session} tracked={len(alerts)} new={len(new_alerts)} "
        f"slack={payload.get('slack', {}).get('ok')}"
    )
    return payload


if __name__ == "__main__":  # pragma: no cover
    import json

    print(json.dumps(run("preclose", dry_run=True), indent=2, default=str)[:4000])
