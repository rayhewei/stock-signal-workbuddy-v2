"""Runtime quote and same-day bar adapters.

Price *history* is no longer scraped here. The Ingest Agent (multi-source daily
OHLCV fetch + reconciliation + circuit breaker) was retired: daily bars are now
mirrored from the public upstream repository ``water80email/stock-data-usa`` at
a pinned commit SHA by ``stocklab.external_data``.

What remains are the two live lookups the signal job still needs on the trading
day itself, before the upstream publishes its settled session file:

  * ``fetch_today_bar``    - settled regular-session bar for the post-close run
  * ``fetch_nasdaq_quote`` - regular / extended-hours quote + market status

Both are best-effort. They extend an in-memory frame for the current run; they
never rewrite the versioned daily history.
"""
from __future__ import annotations

import datetime as dt
import json
from typing import Any

import numpy as np
import pandas as pd

from . import http

NASDAQ_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Origin": "https://www.nasdaq.com",
    "Referer": "https://www.nasdaq.com/",
}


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


if __name__ == "__main__":  # pragma: no cover - manual probe
    print(json.dumps(fetch_nasdaq_quote("AAPL"), indent=2, default=str))
