"""Multi-source US equity data adapters with reconciliation.

Source landscape (as measured, not assumed):
  * stockanalysis.com  - full daily OHLCV *with adjusted close*. Free, no key.
  * api.nasdaq.com     - full daily OHLCV back to any date, plus live quote and
                         extended-hours trade tape. No adjusted close.
  * stooq.com          - daily CSV, but sits behind a JS proof-of-work challenge,
                         so it usually fails from a datacenter IP. Kept as a
                         last-resort branch only.
  * Yahoo Finance      - richest intraday (1m, pre/post included) but hostile to
                         datacenter IPs. Used opportunistically, never depended on.

Because no single free endpoint is reliable, `fetch_daily()` attempts every source
and *reconciles* the survivors: union of dates, adjusted close preferred, and an
adjustment factor propagated from overlapping dates so split/dividend history
stays coherent across the seam.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from typing import Any

import numpy as np
import pandas as pd

from . import http

STD_COLS = ["date", "open", "high", "low", "close", "volume", "adj_close"]

NASDAQ_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}


# --------------------------------------------------------------------------- #
# parsing helpers
# --------------------------------------------------------------------------- #
def _num(value: Any) -> float:
    """Parse '$1,234.56', '+2.43%', 'N/A', '' -> float / nan."""
    if value is None:
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    s = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    if s in {"", "N/A", "NA", "--", "n/a", "None"}:
        return np.nan
    try:
        return float(s)
    except ValueError:
        return np.nan


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize schema, drop junk rows, sort, dedupe."""
    if df.empty:
        return pd.DataFrame(columns=STD_COLS)
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    for c in ("open", "high", "low", "close", "volume", "adj_close"):
        if c not in df.columns:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="coerce")
    # A bar without a usable close is unusable.
    df = df[df["close"].notna() & (df["close"] > 0)]
    df = df.drop_duplicates(subset="date", keep="last").sort_values("date")
    return df[STD_COLS].reset_index(drop=True)


# --------------------------------------------------------------------------- #
# daily sources
# --------------------------------------------------------------------------- #
def fetch_stockanalysis_daily(symbol: str, range_: str = "10Y") -> pd.DataFrame:
    """Daily OHLCV including adjusted close."""
    url = f"https://stockanalysis.com/api/symbol/s/{symbol.lower()}/history"
    payload = http.get(url, params={"range": range_, "period": "Daily"})
    rows = payload.get("data") or []
    if not rows:
        raise ValueError(f"stockanalysis: empty payload for {symbol}")
    recs = [
        {
            "date": r.get("t"),
            "open": r.get("o"),
            "high": r.get("h"),
            "low": r.get("l"),
            "close": r.get("c"),
            "volume": r.get("v"),
            "adj_close": r.get("a"),
        }
        for r in rows
    ]
    return _finalize(pd.DataFrame(recs))


def fetch_nasdaq_daily(symbol: str, start: str, end: str | None = None) -> pd.DataFrame:
    """Daily OHLCV from the Nasdaq quote API. No adjusted close.

    ETFs live in a different asset class on this API; try stocks, then etf.
    """
    end = end or dt.date.today().isoformat()
    url = f"https://api.nasdaq.com/api/quote/{symbol}/historical"
    payload = None
    for asset_class in ("stocks", "etf"):
        payload = http.get(
            url,
            params={
                "assetclass": asset_class,
                "fromdate": start,
                "todate": end,
                "limit": 9999,
            },
            headers=NASDAQ_HEADERS,
        )
        if ((payload or {}).get("data") or {}).get("tradesTable"):
            break
        payload = None
    table = (((payload or {}).get("data") or {}).get("tradesTable") or {})
    rows = table.get("rows") or []
    if not rows:
        raise ValueError(f"nasdaq: empty payload for {symbol}")
    recs = [
        {
            "date": pd.to_datetime(r.get("date"), format="%m/%d/%Y", errors="coerce"),
            "open": _num(r.get("open")),
            "high": _num(r.get("high")),
            "low": _num(r.get("low")),
            "close": _num(r.get("close")),
            "volume": _num(r.get("volume")),
            "adj_close": np.nan,
        }
        for r in rows
    ]
    return _finalize(pd.DataFrame(recs))


def fetch_stooq_daily(symbol: str) -> pd.DataFrame:
    """Daily CSV. Frequently gated by an anti-bot challenge; fails fast."""
    text = http.get(
        "https://stooq.com/q/d/l/",
        params={"s": f"{symbol.lower()}.us", "i": "d"},
        expect_json=False,
        retries=1,
    )
    if "Date,Open" not in text[:200]:
        raise ValueError("stooq: anti-bot challenge or empty body")
    from io import StringIO

    df = pd.read_csv(StringIO(text))
    df = df.rename(
        columns={"Date": "date", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
    )
    df["adj_close"] = df["close"]
    return _finalize(df)


def fetch_yahoo_daily(symbol: str, start: str) -> pd.DataFrame:
    """Direct chart API. Returns adjusted close. Often blocked from cloud IPs."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    period1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    period2 = int(pd.Timestamp.now(tz="UTC").timestamp()) + 86400
    payload = http.get(
        url,
        params={
            "period1": period1,
            "period2": period2,
            "interval": "1d",
            "events": "div,splits",
            "includeAdjustedClose": "true",
        },
        retries=2,
    )
    result = (payload.get("chart") or {}).get("result") or []
    if not result:
        raise ValueError(f"yahoo: empty payload for {symbol}")
    r = result[0]
    ts = r.get("timestamp") or []
    q = (r.get("indicators") or {}).get("quote") or [{}]
    adj = ((r.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose") or []
    if not ts or not q:
        raise ValueError(f"yahoo: no bars for {symbol}")
    q0 = q[0]
    df = pd.DataFrame(
        {
            "date": pd.to_datetime(ts, unit="s", utc=True).tz_convert("America/New_York").normalize().tz_localize(None),
            "open": q0.get("open"),
            "high": q0.get("high"),
            "low": q0.get("low"),
            "close": q0.get("close"),
            "volume": q0.get("volume"),
            "adj_close": adj if len(adj) == len(ts) else np.nan,
        }
    )
    return _finalize(df)


DAILY_SOURCES = [
    ("nasdaq", lambda s, start: fetch_nasdaq_daily(s, start)),
    ("stockanalysis", lambda s, start: fetch_stockanalysis_daily(s)),
    ("yahoo", lambda s, start: fetch_yahoo_daily(s, start)),
    ("stooq", lambda s, start: fetch_stooq_daily(s)),
]


# --------------------------------------------------------------------------- #
# reconciliation
# --------------------------------------------------------------------------- #
def reconcile(frames: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Merge multiple daily frames into one coherent series.

    Priority: the frame with the most bars that *has* an adjusted close becomes
    the price spine. Bars it lacks are filled from other sources at raw prices,
    then rescaled by the nearest known adj/close factor so the seam is invisible
    to indicators and backtests.
    """
    frames = {k: v for k, v in frames.items() if v is not None and not v.empty}
    if not frames:
        raise ValueError("reconcile: no usable frames")

    with_adj = {k: v for k, v in frames.items() if v["adj_close"].notna().sum() > 0.5 * len(v)}
    pool = with_adj or frames
    spine_name = max(pool, key=lambda k: len(pool[k]))
    spine = frames[spine_name].copy()

    factor_series = None
    if spine["adj_close"].notna().any():
        factor_series = (spine["adj_close"] / spine["close"]).replace([np.inf, -np.inf], np.nan)

    filled_from: dict[str, int] = {}
    for name, df in sorted(frames.items(), key=lambda kv: -len(kv[1])):
        if name == spine_name:
            continue
        missing = df[~df["date"].isin(spine["date"])]
        if missing.empty:
            continue
        missing = missing.copy()
        # Rescale raw closes into the spine's adjustment basis.
        if factor_series is not None and factor_series.notna().any():
            known = pd.DataFrame({"date": spine["date"], "f": factor_series.values}).dropna()
            if not known.empty:
                aligned = pd.merge_asof(
                    missing[["date"]].sort_values("date"),
                    known.sort_values("date"),
                    on="date",
                    direction="nearest",
                )
                f = aligned["f"].fillna(known["f"].iloc[-1])
                for c in ("open", "high", "low", "close"):
                    missing[c] = missing[c] * f.values
                missing["adj_close"] = missing["close"]
        spine = pd.concat([spine, missing], ignore_index=True)
        filled_from[name] = int(len(missing))

    spine = _finalize(spine)
    if spine["adj_close"].isna().all():
        spine["adj_close"] = spine["close"]

    meta = {
        "spine": spine_name,
        "rows": int(len(spine)),
        "first": spine["date"].iloc[0].date().isoformat() if len(spine) else None,
        "last": spine["date"].iloc[-1].date().isoformat() if len(spine) else None,
        "filled_from": filled_from,
        "sources_ok": {k: int(len(v)) for k, v in frames.items()},
    }
    return spine, meta


# Circuit breaker: a source that fails twice in a process is benched. Without
# this, two permanently blocked endpoints double the runtime of every ingest.
_FAILURES: dict[str, int] = {}
_BENCHED: set[str] = set()
_MAX_FAILURES = 2


def reset_breaker() -> None:
    """Clear failure counts and benches.

    The breaker exists to stop two permanently-blocked endpoints from doubling
    every ingest. In batch mode over hundreds of symbols, a run of genuinely
    renamed/delisted tickers would otherwise bench the sources for every
    innocent symbol that follows, so the batch path resets it per symbol.
    """
    _FAILURES.clear()
    _BENCHED.clear()


def fetch_daily(symbol: str, start: str = "2021-01-01") -> tuple[pd.DataFrame, dict[str, Any]]:
    """Try every source; reconcile whatever survives. Raises only if all fail."""
    frames: dict[str, pd.DataFrame] = {}
    health: dict[str, str] = {}
    for name, fn in DAILY_SOURCES:
        if name in _BENCHED:
            health[name] = "benched"
            continue
        try:
            df = fn(symbol, start)
            df = df[df["date"] >= pd.Timestamp(start)]
            if len(df) < 100:
                raise ValueError(f"only {len(df)} bars")
            frames[name] = df
            health[name] = f"ok:{len(df)}"
            _FAILURES[name] = 0
        except Exception as exc:  # noqa: BLE001
            health[name] = f"fail:{type(exc).__name__}:{str(exc)[:90]}"
            _FAILURES[name] = _FAILURES.get(name, 0) + 1
            if _FAILURES[name] >= _MAX_FAILURES:
                _BENCHED.add(name)
    if not frames:
        raise RuntimeError(f"all daily sources failed for {symbol}: {health}")
    df, meta = reconcile(frames)
    meta["source_health"] = health
    meta["benched_sources"] = sorted(_BENCHED)
    return df, meta


# --------------------------------------------------------------------------- #
# live quote + extended hours
# --------------------------------------------------------------------------- #
def _parse_quote_block(block: dict[str, Any] | None) -> dict[str, Any] | None:
    if not block:
        return None
    last = _num(block.get("lastSalePrice"))
    if np.isnan(last):
        return None
    return {
        "last": last,
        "net_change": _num(block.get("netChange")),
        "change_pct": _num(block.get("percentageChange")) / 100.0
        if not np.isnan(_num(block.get("percentageChange")))
        else np.nan,
        "volume": _num(block.get("volume")),
        "as_of": block.get("lastTradeTimestamp"),
        "real_time": bool(block.get("isRealTime")),
    }


def fetch_nasdaq_quote(symbol: str) -> dict[str, Any]:
    """Regular-session and extended-session quotes plus market status."""
    url = f"https://api.nasdaq.com/api/quote/{symbol}/info"
    # ETFs answer only with assetclass=etf; try stocks first, then etf.
    data: dict[str, Any] = {}
    for asset_class in ("stocks", "etf"):
        # This endpoint intermittently stalls for 30s+. Tight timeout, single attempt:
        # a stale-but-cached quote is better than a job that overruns its window.
        payload = http.get(
            url, params={"assetclass": asset_class}, headers=NASDAQ_HEADERS, retries=1, timeout=10
        )
        data = (payload or {}).get("data") or {}
        if data and (data.get("primaryData") or data.get("secondaryData")):
            break
    if not data:
        raise ValueError(f"nasdaq quote: empty for {symbol}")
    primary = _parse_quote_block(data.get("primaryData"))
    secondary = _parse_quote_block(data.get("secondaryData"))
    prev = np.nan
    if primary and not np.isnan(primary.get("net_change", np.nan)):
        prev = primary["last"] - primary["net_change"]
    return {
        "symbol": symbol,
        "market_status": data.get("marketStatus"),
        "regular": primary,
        "extended": secondary,
        "previous_close": prev,
        "fetched_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source": "nasdaq_info",
    }


def fetch_nasdaq_extended_trades(symbol: str, session: str = "post") -> list[dict[str, Any]]:
    """Time-and-sales for pre/post market. Empty outside those windows."""
    url = f"https://api.nasdaq.com/api/quote/{symbol}/extended-trading"
    payload = http.get(
        url,
        params={"assetclass": "stocks", "markettype": session},
        headers=NASDAQ_HEADERS,
        retries=2,
    )
    data = (payload or {}).get("data") or {}
    table = data.get("tradeDetailTable") or {}
    rows = table.get("rows") or []
    out: list[dict[str, Any]] = []
    for r in rows:
        price = _num(r.get("price") or r.get("lastSalePrice"))
        if np.isnan(price):
            continue
        out.append(
            {
                "time": r.get("time") or r.get("dateTime"),
                "price": price,
                "volume": _num(r.get("volume")),
                "session": session,
            }
        )
    return out


def fetch_intraday(symbol: str, interval: str = "5m", period: str = "5d") -> pd.DataFrame:
    """Intraday bars including pre/post market. Best effort - Yahoo only."""
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    payload = http.get(
        url,
        params={"range": period, "interval": interval, "includePrePost": "true"},
        retries=2,
    )
    result = (payload.get("chart") or {}).get("result") or []
    if not result:
        raise ValueError(f"intraday: no data for {symbol}")
    r = result[0]
    ts = r.get("timestamp") or []
    q0 = ((r.get("indicators") or {}).get("quote") or [{}])[0]
    if not ts:
        raise ValueError(f"intraday: no bars for {symbol}")
    return pd.DataFrame(
        {
            "ts_utc": pd.to_datetime(ts, unit="s", utc=True),
            "open": q0.get("open"),
            "high": q0.get("high"),
            "low": q0.get("low"),
            "close": q0.get("close"),
            "volume": q0.get("volume"),
        }
    ).dropna(subset=["close"])


def universe_symbols() -> dict[str, Any]:
    import yaml

    from .paths import CONFIG_DIR

    with open(CONFIG_DIR / "universe.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


if __name__ == "__main__":  # pragma: no cover - manual probe
    print(json.dumps(fetch_nasdaq_quote("AAPL"), indent=2, default=str))


def fetch_today_bar(symbol: str, day: dt.date | None = None) -> dict[str, Any] | None:
    """Single-day OHLCV from the Nasdaq tape. Used by the post-close run.

    One request instead of a full history refetch - the difference between a 40s
    and a 3s job per symbol.
    """
    day = day or dt.date.today()
    url = f"https://api.nasdaq.com/api/quote/{symbol}/historical"
    rows: list[dict[str, Any]] = []
    try:
        for asset_class in ("stocks", "etf"):
            payload = http.get(
                url,
                params={
                    "assetclass": asset_class,
                    "fromdate": day.isoformat(),
                    "todate": day.isoformat(),
                    "limit": 5,
                },
                headers=NASDAQ_HEADERS,
                retries=2,
            )
            rows = ((((payload or {}).get("data") or {}).get("tradesTable") or {}).get("rows")) or []
            if rows:
                break
    except Exception:  # noqa: BLE001
        return None
    for r in rows:
        d = pd.to_datetime(r.get("date"), format="%m/%d/%Y", errors="coerce")
        if pd.isna(d) or d.date() != day:
            continue
        bar = {
            "date": d,
            "open": _num(r.get("open")),
            "high": _num(r.get("high")),
            "low": _num(r.get("low")),
            "close": _num(r.get("close")),
            "volume": _num(r.get("volume")),
            "adj_close": np.nan,
        }
        if np.isnan(bar["close"]):
            return None
        bar["adj_close"] = bar["close"]
        return bar
    return None
